// Native ROCm QSA keys, scores, and radix top-k expand.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 RQ_SKIP = 0xffffffffu;
constexpr u32 RQ_MAX_TOPK = 2048u;
constexpr u32 RQ_MAX_KEY_DIM = 512u;

struct RqKept {
    u32 mode, param, shift, mask;
    const u32* table;

    TESSERA_FN u32 row(u32 slot, u32 pos) const {
        if (mode == 0u) return slot * param + pos;
        if (mode == 1u) return slot * param + (pos % param);
        return (table[u64(slot) * param + (pos >> shift)] << shift) | (pos & mask);
    }
};

TESSERA_FN float4 rq_load4_bf16(const u8* buf, u64 off) {
    uint2 w = *reinterpret_cast<const uint2*>(buf + (off << 1u));
    return make_float4(
        __uint_as_float(w.x << 16u), __uint_as_float(w.x & 0xffff0000u),
        __uint_as_float(w.y << 16u), __uint_as_float(w.y & 0xffff0000u));
}

TESSERA_FN float rq_ld(const void* p, u64 idx, u32 fmt) {
    if (fmt == 2u) return prim::from_e4m3(static_cast<const u8*>(p)[idx]);
    if (fmt == 1u) return prim::from_bf16(static_cast<const u16*>(p)[idx]);
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN void rq_st(void* p, u64 idx, float v, u32 is_bf16) {
    if (is_bf16 != 0u) {
        static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    } else {
        static_cast<float*>(p)[idx] = v;
    }
}

TESSERA_FN u32 rq_f32_ord(float v) {
    u32 b = __float_as_uint(v);
    u32 mag = b & 0x7fffffffu;
    if (mag > 0x7f800000u || b == 0xff800000u) return 0u;
    return (mag == 0u) ? 0x80000000u : ((b & 0x80000000u) ? ~b : (b ^ 0x80000000u));
}

// TwoSum scaled mean across `compress` rows for one dimension.
TESSERA_FN float rq_pool_dim(const void* k_buf, u32 k_fmt, const RqKept& kept, u32 slot,
                             u32 start, u32 dim, u32 compress, u32 d) {
    constexpr float UP = 1.8446744e19f;
    constexpr float DN = 5.4210109e-20f;
    float h0 = 0.0f, h1 = 0.0f, l0 = 0.0f, l1 = 0.0f;
    for (u32 o = 0u; o < compress; o++) {
        u64 row = u64(kept.row(slot, start + o));
        float v = rq_ld(k_buf, row * u64(dim) + u64(d), k_fmt);
        if (v > -1.0f && v < 1.0f) {
            float x = v * UP;
            float t = l0 + x;
            float bb = t - l0;
            l1 += (l0 - (t - bb)) + (x - bb);
            l0 = t;
        } else {
            float x = v * DN;
            float t = h0 + x;
            if ((__float_as_uint(t) & 0x7f800000u) != 0x7f800000u) {
                float bb = t - h0;
                h1 += (h0 - (t - bb)) + (x - bb);
            }
            h0 = t;
        }
    }
    float rf = float(compress);
    return (h0 / rf + h1 / rf) * UP + (l0 / rf + l1 / rf) * DN;
}

TESSERA_FN float rq_block_max(float v, float (&ws)[4], u32 warp, u32 lane) {
    #pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        float o = prim::wave_xor_f32(v, off);
        if (o > v || isnan(o)) v = o;
    }
    if (lane == 0u) ws[warp] = v;
    prim::block_sync();
    float m = ws[0];
    #pragma unroll
    for (u32 i = 1u; i < 4u; i++) {
        if (ws[i] > m || isnan(ws[i])) m = ws[i];
    }
    prim::block_sync();
    return m;
}

TESSERA_FN float rq_block_sum(float v, float (&ws)[4], u32 warp, u32 lane) {
    v = prim::wave_sum_f32(v);
    if (lane == 0u) ws[warp] = v;
    prim::block_sync();
    float s = (ws[0] + ws[1]) + (ws[2] + ws[3]);
    prim::block_sync();
    return s;
}

TESSERA_FN float rq_rot_angle(u32 j, u32 start, u32 rotary, float theta, u32 has_mrope,
                              u32 interleaved, u32 s0, u32 s1, u32 s2, const u32 mr[3]) {
    float pos = float(start);
    u32 local = j;
    u32 denom = rotary;
    if (has_mrope != 0u) {
        u32 axis = 0u;
        if (interleaved != 0u) {
            u32 rem = j % 3u;
            if (rem == 1u && j < s1 * 3u) axis = 1u;
            else if (rem == 2u && j < s2 * 3u) axis = 2u;
        } else if (j < s0) {
            denom = s0 << 1u;
        } else if (j < s0 + s1) {
            axis = 1u;
            local = j - s0;
            denom = s1 << 1u;
        } else {
            axis = 2u;
            local = j - s0 - s1;
            denom = s2 << 1u;
        }
        pos = float(mr[axis]);
    }
    return pos * powf(theta, -float(local << 1u) / float(denom));
}

struct RqKeyArgs {
    const void* k_buf;
    const void* kn_buf;
    const u32* mrope;
    void* out;
    RqKept kept;
    float theta, eps;
    u32 slot, start, dim, compress, rotary;
    u32 k_fmt, kn_bf16, out_bf16;
    u32 has_mrope, interleaved, axes, s0, s1, s2, mrope_stride;
    u64 dst_base;
    bool inc, contig;
};

// Parallel 128-thread block key pool, RMSNorm, and mRoPE rotation.
TESSERA_FN void rq_keys_body(const RqKeyArgs& a) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    __shared__ float s_pool[RQ_MAX_KEY_DIM];
    __shared__ float s_red[4];
    __shared__ u32 s_mr[3];

    float local_max = 0.0f;
    for (u32 d = tid; d < a.dim; d += RQ_KEY_THREADS) {
        float m = rq_pool_dim(a.k_buf, a.k_fmt, a.kept, a.slot, a.start, a.dim, a.compress, d);
        s_pool[d] = m;
        float av = fabsf(m);
        if (av > local_max || isnan(av)) local_max = av;
    }
    float max_abs = rq_block_max(local_max, s_red, warp, lane);
    bool fin = isfinite(max_abs);
    float norm_sc = (fin && (max_abs > 1e10f || (max_abs > 0.0f && max_abs < 1e-10f)))
        ? fmaxf(max_abs, (a.eps > 0.0f) ? sqrtf(a.eps) : 0.0f)
        : 1.0f;

    float local_sq = 0.0f;
    for (u32 d = tid; d < a.dim; d += RQ_KEY_THREADS) {
        float u = (norm_sc == 1.0f) ? s_pool[d] : (s_pool[d] / norm_sc);
        local_sq = fmaf(u, u, local_sq);
    }
    float sq = rq_block_sum(local_sq, s_red, warp, lane);
    float eps_s = (norm_sc == 1.0f) ? a.eps : ((a.eps / norm_sc) / norm_sc);
    float inv = rsqrtf(sq / float(a.dim) + eps_s);

    for (u32 d = tid; d < a.dim; d += RQ_KEY_THREADS) {
        float raw = s_pool[d];
        float u = (norm_sc == 1.0f) ? raw : (raw / norm_sc);
        s_pool[d] = u * inv * (1.0f + rq_ld(a.kn_buf, u64(d), a.kn_bf16));
    }
    if (a.has_mrope != 0u && tid < 3u && tid < a.axes) {
        u64 mr_row = (a.mrope_stride == 0u)
            ? u64(a.kept.row(a.slot, a.start))
            : (u64(a.slot) * u64(a.mrope_stride) + u64(a.start));
        s_mr[tid] = a.mrope[mr_row * u64(a.axes) + u64(tid)];
    }
    prim::block_sync();

    u32 row_w = a.dim / a.compress;
    auto dst_idx = [&](u32 d) -> u64 {
        if (!a.inc || a.contig) return a.dst_base + u64(d);
        u64 rr = u64(a.kept.row(a.slot, a.start + d / row_w));
        return rr * u64(row_w) + u64(d % row_w);
    };

    u32 pairs = a.rotary >> 1u;
    for (u32 j = tid; j < pairs; j += RQ_KEY_THREADS) {
        float ang = rq_rot_angle(j, a.start, a.rotary, a.theta, a.has_mrope, a.interleaved,
                                 a.s0, a.s1, a.s2, s_mr);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float va = s_pool[j];
        float vc = s_pool[j + pairs];
        rq_st(a.out, dst_idx(j), va * cs - vc * sn, a.out_bf16);
        rq_st(a.out, dst_idx(j + pairs), va * sn + vc * cs, a.out_bf16);
    }
    for (u32 d = a.rotary + tid; d < a.dim; d += RQ_KEY_THREADS) {
        rq_st(a.out, dst_idx(d), s_pool[d], a.out_bf16);
    }
}

TESSERA_FN u64 rq_bk_off(const RqKept& kept, u32 slot, u32 b, u32 max_blocks, u32 dim,
                         u32 compress, u32 cached) {
    if (cached != 0u) {
        return u64(kept.row(slot, b * compress)) * u64(dim / compress);
    }
    return (u64(slot) * u64(max_blocks) + u64(b)) * u64(dim);
}

// 4-bit radix step over `nbins` (4096 or 1024) descending histogram.
TESSERA_FN void rq_radix_pass(const float* sc, u32 complete, u32 shift, u32 mask, u32 match_mask,
                              u32 match_val, u32 tid, u32 warp, u32 lane, u32* hist, u32* scan,
                              u32& rem, u32& prefix, u32& total_fin, bool first) {
    u32 nbins = mask + 1u;
    u32 per_t = nbins >> 8u;
    for (u32 i = 0u; i < per_t; i++) hist[tid + i * RQ_TOP_THREADS] = 0u;
    prim::block_sync();

    for (u32 g = tid; g < complete; g += RQ_TOP_THREADS) {
        u32 ord = rq_f32_ord(sc[g]);
        if (ord != 0u && (first || (ord & match_mask) == match_val)) {
            atomicAdd(&hist[(ord >> shift) & mask], 1u);
        }
    }
    prim::block_sync();

    u32 b_start = tid * per_t;
    u32 my_sum = 0u;
    for (u32 i = 0u; i < per_t; i++) my_sum += hist[b_start + i];
    u32 wsum = my_sum;
    #pragma unroll
    for (u32 off = 1u; off < 32u; off <<= 1u) {
        u32 up = __shfl_down(wsum, off);
        if (lane + off < 32u) wsum += up;
    }
    if (lane == 0u) scan[warp] = wsum;
    u32 rem_val = rem;
    prim::block_sync();

    u32 above_warp = 0u;
    #pragma unroll
    for (u32 w = 7u; w > warp; w--) above_warp += scan[w];
    u32 grp_hi = above_warp + wsum;
    u32 grp_lo = grp_hi - my_sum;
    if (first && tid == 0u) {
        total_fin = grp_hi;
        if (grp_hi < rem_val || rem_val == 0u) {
            prefix = 0u;
        }
    }
    if (rem_val > 0u && grp_lo < rem_val && rem_val <= grp_hi) {
        u32 r = rem_val - grp_lo;
        for (int sub = int(per_t) - 1; sub >= 0; sub--) {
            u32 b = b_start + u32(sub);
            u32 c = hist[b];
            if (r <= c) {
                prefix |= (b << shift);
                rem = r;
                break;
            }
            r -= c;
        }
    }
    prim::block_sync();
}

}  // namespace

extern "C" __global__ __launch_bounds__(RQ_KEY_THREADS, RQ_KEY_MIN_GROUPS) void rocm_qsa_keys(
    const void* k_buf, const void* kn_buf, const u32* mrope, const u32* page_table, void* out,
    float theta, float eps, u32 seqs, u32 max_blocks, u32 live_keys, u32 dim, u32 compress,
    u32 rotary, u32 k_fmt, u32 kn_bf16, u32 has_mrope, u32 interleaved, u32 axes, u32 s0, u32 s1,
    u32 s2, u32 mrope_stride, u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask) {
    u32 b = blockIdx.x;
    u32 s = blockIdx.y;
    if (s >= seqs || b >= max_blocks) return;
    u64 dst = (u64(s) * u64(max_blocks) + u64(b)) * u64(dim);
    if (b >= live_keys / compress) {
        for (u32 d = threadIdx.x; d < dim; d += RQ_KEY_THREADS) {
            static_cast<float*>(out)[dst + u64(d)] = 0.0f;
        }
        return;
    }
    RqKeyArgs a{
        k_buf, kn_buf, mrope, out,
        RqKept{kept_mode, kept_param, page_shift, page_mask, page_table},
        theta, eps, s, b * compress, dim, compress, rotary,
        k_fmt, kn_bf16, 0u, has_mrope, interleaved, axes, s0, s1, s2, mrope_stride,
        dst, false, true,
    };
    rq_keys_body(a);
}

extern "C" __global__ __launch_bounds__(RQ_KEY_THREADS, RQ_KEY_MIN_GROUPS) void rocm_qsa_keys_inc(
    const void* k_buf, const void* kn_buf, const u32* slots, const u32* positions,
    const u32* mrope, const u32* page_table, void* bk_buf,
    float theta, float eps, u32 seqs, u32 max_blocks, u32 live_keys, u32 live_rows,
    u32 dim, u32 compress, u32 rotary, u32 k_fmt, u32 kn_bf16, u32 bk_bf16,
    u32 has_mrope, u32 interleaved, u32 axes, u32 s0, u32 s1, u32 s2, u32 mrope_stride,
    u32 contig, u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask) {
    u32 g = blockIdx.x;
    if (g >= live_rows) return;
    u32 pos = positions[g];
    u32 b = pos / compress;
    if (b >= live_keys / compress || b >= max_blocks) return;
    u32 s = slots[g];
    if (s >= seqs) return;
    for (u32 j = g + 1u; j < live_rows; j++) {
        if (slots[j] == s && (positions[j] / compress) == b) return;
    }
    RqKept kept{kept_mode, kept_param, page_shift, page_mask, page_table};
    u32 start = b * compress;
    u64 dst_base = (contig != 0u) ? (u64(kept.row(s, start)) * u64(dim / compress)) : 0ull;
    RqKeyArgs a{
        k_buf, kn_buf, mrope, bk_buf, kept,
        theta, eps, s, start, dim, compress, rotary,
        k_fmt, kn_bf16, bk_bf16, has_mrope, interleaved, axes, s0, s1, s2, mrope_stride,
        dst_base, true, contig != 0u,
    };
    rq_keys_body(a);
}

// Warp-per-block exact FP32 QSA scorer for decode and small batches.
extern "C" __global__ __launch_bounds__(RQ_SCORE_VEC_THREADS, RQ_KEY_MIN_GROUPS) void rocm_qsa_score_vec(
    const void* q_buf, const void* bk_buf, const u32* slots, const u32* positions,
    const u32* page_table, float* scores,
    u32 rows, u32 queries, u32 max_blocks, u32 heads, u32 dim, u32 compress,
    u32 ragged, u32 cached, u32 q_bf16, u32 bk_bf16,
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 b = blockIdx.x * 4u + warp;
    u32 row = blockIdx.y;
    if (row >= rows || b >= max_blocks) return;

    u32 slot = (ragged != 0u) ? slots[row] : (row / queries);
    u32 pos = (ragged != 0u) ? positions[row] : (row % queries);
    u64 out_i = u64(row) * u64(max_blocks) + u64(b);
    if (b >= (pos + 1u) / compress) {
        if (lane == 0u) scores[out_i] = -__builtin_huge_valf();
        return;
    }

    RqKept kept{kept_mode, kept_param, page_shift, page_mask, page_table};
    u64 kb = rq_bk_off(kept, slot, b, max_blocks, dim, compress, cached);
    float tot = 0.0f;
    for (u32 h = 0u; h < heads; h++) {
        u64 qb = (u64(row) * u64(heads) + u64(h)) * u64(dim);
        float dot = 0.0f;
        if ((dim & 3u) == 0u && q_bf16 == 0u) {
            u32 d4 = dim >> 2u;
            for (u32 i = lane; i < d4; i += 32u) {
                u32 c = i << 2u;
                float4 qv = *reinterpret_cast<const float4*>(
                    static_cast<const float*>(q_buf) + qb + u64(c));
                float4 kv = (bk_bf16 != 0u)
                    ? rq_load4_bf16(static_cast<const u8*>(bk_buf), kb + u64(c))
                    : *reinterpret_cast<const float4*>(
                          static_cast<const float*>(bk_buf) + kb + u64(c));
                dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, fmaf(qv.w, kv.w, dot))));
            }
        } else {
            for (u32 d = lane; d < dim; d += 32u) {
                dot = fmaf(rq_ld(q_buf, qb + u64(d), q_bf16),
                           rq_ld(bk_buf, kb + u64(d), bk_bf16), dot);
            }
        }
        dot = prim::wave_sum_f32(dot);
        if (dot > 0.0f) tot += dot;
    }
    if (lane == 0u) scores[out_i] = tot;
}

// Tiled 32x64 exact FP32 QSA scorer for prefill.
extern "C" __global__ __launch_bounds__(RQ_SCORE_TILE_THREADS, RQ_TOP_MIN_GROUPS) void rocm_qsa_score_tile(
    const void* q_buf, const void* bk_buf, const u32* slots, const u32* positions,
    const u32* page_table, float* scores,
    u32 rows, u32 queries, u32 max_blocks, u32 heads, u32 dim, u32 compress,
    u32 ragged, u32 cached, u32 q_bf16, u32 bk_bf16,
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask) {
    constexpr u32 RT = 32u;
    constexpr u32 BT = 64u;
    constexpr u32 DT = 16u;
    __shared__ float s_q[RT][DT + 1u];
    __shared__ float s_k[BT][DT + 1u];
    __shared__ u64 s_koff[BT];
    __shared__ u32 s_slot[RT];
    __shared__ u32 s_comp[RT];

    u32 r0 = blockIdx.y * RT;
    u32 b0 = blockIdx.x * BT;
    if (r0 >= rows || b0 >= max_blocks) return;
    u32 nr = (rows - r0 < RT) ? (rows - r0) : RT;
    u32 nb = (max_blocks - b0 < BT) ? (max_blocks - b0) : BT;
    u32 tid = threadIdx.x;

    if (tid < RT) {
        if (tid < nr) {
            u32 r = r0 + tid;
            s_slot[tid] = (ragged != 0u) ? slots[r] : (r / queries);
            u32 pos = (ragged != 0u) ? positions[r] : (r % queries);
            u32 cp = (pos + 1u) / compress;
            s_comp[tid] = (cp > max_blocks) ? max_blocks : cp;
        } else {
            s_slot[tid] = 0xffffffffu;
            s_comp[tid] = 0u;
        }
    }
    prim::block_sync();

    u32 ty = tid >> 3u;
    u32 tx = tid & 7u;
    u32 my_slot = s_slot[ty];
    u32 my_comp = s_comp[ty];
    if (ty < nr) {
        float* dst = scores + u64(r0 + ty) * u64(max_blocks);
        #pragma unroll
        for (u32 bi = 0u; bi < 8u; bi++) {
            u32 b = b0 + bi * 8u + tx;
            if (b < max_blocks && b >= my_comp) dst[b] = -__builtin_huge_valf();
        }
    }

    RqKept kept{kept_mode, kept_param, page_shift, page_mask, page_table};
    for (u32 p = 0u; p < nr; p++) {
        u32 cur_slot = s_slot[p];
        bool seen = false;
        for (u32 j = 0u; j < p; j++) {
            if (s_slot[j] == cur_slot) seen = true;
        }
        if (seen) continue;
        u32 slot_max = 0u;
        for (u32 j = p; j < nr; j++) {
            if (s_slot[j] == cur_slot && s_comp[j] > slot_max) slot_max = s_comp[j];
        }
        if (b0 >= slot_max) continue;

        if (tid < nb) {
            s_koff[tid] = (b0 + tid < slot_max)
                ? rq_bk_off(kept, cur_slot, b0 + tid, max_blocks, dim, compress, cached)
                : 0ull;
        }
        prim::block_sync();

        bool active = (ty < nr) && (my_slot == cur_slot) && (b0 < my_comp);
        float tot[8] = {};
        for (u32 h = 0u; h < heads; h++) {
            float acc[8] = {};
            for (u32 d0 = 0u; d0 < dim; d0 += DT) {
                for (u32 i = tid; i < RT * DT; i += 256u) {
                    u32 ri = i >> 4u;
                    u32 di = i & 15u;
                    float v = 0.0f;
                    if (ri < nr && s_slot[ri] == cur_slot && d0 + di < dim) {
                        u64 qo = (u64(r0 + ri) * u64(heads) + u64(h)) * u64(dim) + u64(d0 + di);
                        v = rq_ld(q_buf, qo, q_bf16);
                    }
                    s_q[ri][di] = v;
                }
                for (u32 i = tid; i < BT * DT; i += 256u) {
                    u32 ki = i >> 4u;
                    u32 di = i & 15u;
                    float v = 0.0f;
                    if (ki < nb && b0 + ki < slot_max && d0 + di < dim) {
                        v = rq_ld(bk_buf, s_koff[ki] + u64(d0 + di), bk_bf16);
                    }
                    s_k[ki][di] = v;
                }
                prim::block_sync();
                if (active) {
                    #pragma unroll
                    for (u32 kk = 0u; kk < DT; kk++) {
                        float qv = s_q[ty][kk];
                        #pragma unroll
                        for (u32 bi = 0u; bi < 8u; bi++) {
                            acc[bi] = fmaf(qv, s_k[bi * 8u + tx][kk], acc[bi]);
                        }
                    }
                }
                prim::block_sync();
            }
            if (active) {
                #pragma unroll
                for (u32 bi = 0u; bi < 8u; bi++) {
                    if (acc[bi] > 0.0f) tot[bi] += acc[bi];
                }
            }
        }
        if (active) {
            float* dst = scores + u64(r0 + ty) * u64(max_blocks);
            #pragma unroll
            for (u32 bi = 0u; bi < 8u; bi++) {
                u32 b = b0 + bi * 8u + tx;
                if (b < my_comp) dst[b] = tot[bi];
            }
        }
    }
}

// Fused 3-pass radix top-k, LDS bitonic sort, and token expansion.
extern "C" __global__ __launch_bounds__(RQ_TOP_THREADS, RQ_TOP_MIN_GROUPS) void rocm_qsa_top_expand(
    const float* scores, const u32* positions, u32* out,
    u32 rows, u32 queries, u32 max_blocks, u32 picks, u32 block_topk, u32 compress, u32 ragged) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;

    u32 pos = (ragged != 0u) ? positions[row] : (row % queries);
    u32 complete = (pos + 1u) / compress;
    if (complete > max_blocks) complete = max_blocks;
    u32* dst = out + u64(row) * u64(picks);

    if (complete <= block_topk) {
        for (u32 i = tid; i < picks; i += RQ_TOP_THREADS) {
            dst[i] = (i <= pos) ? i : RQ_SKIP;
        }
        return;
    }

    union alignas(16) TopSmem {
        u32 hist[4096];
        struct {
            u32 key[RQ_MAX_TOPK];
            u32 idx[RQ_MAX_TOPK];
        } sort;
    };
    __shared__ TopSmem sm;
    __shared__ u32 scan[8];
    __shared__ u32 s_prefix, s_rem, s_total_fin;

    if (tid == 0u) {
        s_prefix = 0u;
        s_rem = block_topk;
        s_total_fin = 0u;
    }
    prim::block_sync();

    const float* sc = scores + u64(row) * u64(max_blocks);
    rq_radix_pass(sc, complete, 20u, 0xfffu, 0u, 0u, tid, warp, lane,
                  sm.hist, scan, s_rem, s_prefix, s_total_fin, true);
    if (s_total_fin >= block_topk) {
        rq_radix_pass(sc, complete, 10u, 0x3ffu, 0xfff00000u, s_prefix, tid, warp, lane,
                      sm.hist, scan, s_rem, s_prefix, s_total_fin, false);
        rq_radix_pass(sc, complete, 0u, 0x3ffu, 0xfffffc00u, s_prefix, tid, warp, lane,
                      sm.hist, scan, s_rem, s_prefix, s_total_fin, false);
    }

    u32 thr = s_prefix;
    u32 total_fin = s_total_fin;
    u32 tie_take = (total_fin >= block_topk) ? s_rem : 0u;
    u32 gt_cnt = 0u;
    u32 eq_cnt = 0u;
    u32 gt_base = 0u;
    u32 eq_base = (total_fin >= block_topk) ? (block_topk - tie_take) : total_fin;
    prim::block_sync();

    for (u32 g0 = 0u; g0 < complete; g0 += RQ_TOP_THREADS) {
        u32 g = g0 + tid;
        u32 ord = (g < complete) ? rq_f32_ord(sc[g]) : 0u;
        bool is_gt = (g < complete) && (total_fin < block_topk ? (ord != 0u) : (ord > thr));
        bool is_eq = (g < complete) && (total_fin >= block_topk) && (ord == thr) && (eq_cnt < tie_take);

        u32 bm_gt = static_cast<u32>(__ballot(is_gt));
        u32 bm_eq = static_cast<u32>(__ballot(is_eq));
        u32 off_gt = __popc(bm_gt & ((1u << lane) - 1u));
        if (lane == 31u) scan[warp] = __popc(bm_gt);
        prim::block_sync();
        u32 wb_gt = 0u, tot_gt = 0u;
        #pragma unroll
        for (u32 w = 0u; w < 8u; w++) {
            if (w < warp) wb_gt += scan[w];
            tot_gt += scan[w];
        }
        if (is_gt) {
            u32 s_i = gt_base + gt_cnt + wb_gt + off_gt;
            if (s_i < block_topk) {
                sm.sort.key[s_i] = ord;
                sm.sort.idx[s_i] = g;
            }
        }
        gt_cnt += tot_gt;
        prim::block_sync();

        if (tie_take > eq_cnt) {
            u32 off_eq = __popc(bm_eq & ((1u << lane) - 1u));
            if (lane == 31u) scan[warp] = __popc(bm_eq);
            prim::block_sync();
            u32 wb_eq = 0u, tot_eq = 0u;
            #pragma unroll
            for (u32 w = 0u; w < 8u; w++) {
                if (w < warp) wb_eq += scan[w];
                tot_eq += scan[w];
            }
            if (is_eq) {
                u32 eq_i = eq_cnt + wb_eq + off_eq;
                if (eq_i < tie_take) {
                    u32 s_i = eq_base + eq_i;
                    sm.sort.key[s_i] = ord;
                    sm.sort.idx[s_i] = g;
                }
            }
            eq_cnt += tot_eq;
            prim::block_sync();
        }
    }

    u32 filled = (total_fin < block_topk) ? total_fin : block_topk;
    u32 np2 = 1u;
    while (np2 < block_topk) np2 <<= 1u;
    for (u32 i = filled + tid; i < np2; i += RQ_TOP_THREADS) {
        sm.sort.key[i] = 0u;
        sm.sort.idx[i] = 0xffffffffu;
    }
    prim::block_sync();

    for (u32 k = 2u; k <= np2; k <<= 1u) {
        for (u32 j = k >> 1u; j > 0u; j >>= 1u) {
            for (u32 i = tid; i < np2; i += RQ_TOP_THREADS) {
                u32 ixj = i ^ j;
                if (ixj > i) {
                    bool desc = ((i & k) == 0u);
                    u32 ka = sm.sort.key[i], ia = sm.sort.idx[i];
                    u32 kb = sm.sort.key[ixj], ib = sm.sort.idx[ixj];
                    bool a_wins = (ka > kb) || ((ka == kb) && (ia < ib));
                    if (desc != a_wins) {
                        sm.sort.key[i] = kb;
                        sm.sort.idx[i] = ib;
                        sm.sort.key[ixj] = ka;
                        sm.sort.idx[ixj] = ia;
                    }
                }
            }
            prim::block_sync();
        }
    }

    u32 block_tokens = block_topk * compress;
    u32 tail_len = (pos + 1u) % compress;
    for (u32 i = tid; i < picks; i += RQ_TOP_THREADS) {
        if (i < block_tokens) {
            u32 bi = i / compress;
            u32 blk = (bi < filled) ? sm.sort.idx[bi] : max_blocks;
            dst[i] = blk * compress + (i % compress);
        } else if (i < block_tokens + tail_len) {
            dst[i] = complete * compress + (i - block_tokens);
        } else {
            dst[i] = RQ_SKIP;
        }
    }
}

#endif  // defined(TESSERA_HIP)
