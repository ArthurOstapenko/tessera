#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

#define QSA_BATCH_THREADS 256
#define QSA_TC_MIN_BLOCKS 4

constexpr u32 QSA_SKIP = 0xFFFFFFFFu;
constexpr u32 QSA_MAX_TOPK = 2048u;
constexpr u32 QSA_KEY_SMEM = 512u;

static __device__ __forceinline__ float qsa_load_f(const void* p, u64 idx, u32 is_bf16) {
    if (is_bf16 != 0u) {
        u16 bits = static_cast<const u16*>(p)[idx];
        return __int_as_float(u32(bits) << 16u);
    }
    return static_cast<const float*>(p)[idx];
}

static __device__ __forceinline__ u16 qsa_f32_to_bf16_rn(float v) {
    u32 bits = __float_as_uint(v), mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return u16((bits >> 16u) | 0x0040u);
    if (mag == 0x7F800000u) return u16(bits >> 16u);
    return u16((bits + (0x7FFFu + ((bits >> 16u) & 1u))) >> 16u);
}

static __device__ __forceinline__ float qsa_load_k(const void* p, u64 idx, u32 fmt) {
    if (fmt == 0u) {
        u8 b = static_cast<const u8*>(p)[idx];
        u32 h = attn_e4m3_f16x2(u16(b));
        return attn_f16_to_f32(u16(h & 0xFFFFu));
    }
    if (fmt == 1u) {
        u16 bits = static_cast<const u16*>(p)[idx];
        return __int_as_float(u32(bits) << 16u);
    }
    return static_cast<const float*>(p)[idx];
}

static __device__ __forceinline__ u32 qsa_f32_order(float v) {
    u32 b = __float_as_uint(v);
    u32 mag = b & 0x7FFFFFFFu;
    bool valid = (mag <= 0x7F800000u) && (b != 0xFF800000u);
    u32 ord = (mag == 0u) ? 0x80000000u : ((b & 0x80000000u) ? ~b : (b ^ 0x80000000u));
    return valid ? ord : 0u;
}

static __device__ __forceinline__ u32 qsa_next_pow2(u32 n) {
    if (n <= 1u) return 1u;
    u32 p = 1u;
    while (p < n) p <<= 1u;
    return p;
}

static __device__ __forceinline__ void qsa_sincos(float ang, float &sn, float &cs) {
    float abs_a = fabsf(ang);
    int k;
    float z;
    if (abs_a < 105615.0f) {
        k = __float2int_rn(ang * __uint_as_float(0x3f22f983u));
        float kf = float(k);
        z = fmaf(kf, __uint_as_float(0xbfc90fdau), ang);
        z = fmaf(kf, __uint_as_float(0xb3a22168u), z);
        z = fmaf(kf, __uint_as_float(0xa7c234c5u), z);
    } else if (abs_a == __uint_as_float(0x7f800000u) || isnan(ang)) {
        k = 0;
        z = ang * 0.0f;
    } else {
        u32 bits = __float_as_uint(ang);
        u32 m = (bits << 8u) | 0x80000000u;
        u32 exp_bits = (bits >> 23u) & 0xffu;
        u32 sh = exp_bits & 31u;
        u32 q = ((exp_bits & 224u) - 128u) >> 5u;
        u32 need = 6u - ((q > 4u) ? 4u : q);
        u32 w0 = 0u, w1 = 0u, w2 = 0u;
        u64 c = 0ull;
        const u32 tab[6] = {
            0x3c439041u, 0xdb629599u, 0xf534ddc0u,
            0xfc2757d1u, 0x4e441529u, 0xa2f9836eu
        };
#pragma unroll
        for (u32 i = 0u; i < 6u; i++) {
            u64 t = u64(tab[i]) * u64(m) + c;
            c = t >> 32;
            if (i <= need) {
                w2 = w1;
                w1 = w0;
                w0 = u32(t);
            }
        }
        if (need == 6u) {
            w2 = w1;
            w1 = w0;
            w0 = u32(c);
        }
        if (sh != 0u) {
            w0 = __funnelshift_l(w1, w0, sh);
            w1 = __funnelshift_l(w2, w1, sh);
        }
        u32 hi = w0 >> 30u;
        u32 f0 = __funnelshift_l(w1, w0, 2u);
        u32 f1 = w1 << 2u;
        int ki = int(hi + (f0 >> 31u));
        k = (int(bits) < 0) ? -ki : ki;
        u32 sgn = f0 ^ bits;
        u32 mask = u32(int(f0) >> 31);
        u64 mag = (u64(f0 ^ mask) << 32) | u64(f1 ^ mask);
        float zr = float(double(static_cast<long long>(mag)) * __longlong_as_double(0x3bf921fb54442d19ll));
        z = (int(sgn) < 0) ? -zr : zr;
    }
    float z2 = z * z;
    bool odd = (k & 1) != 0;
    float pc = fmaf(z2, __uint_as_float(0x37cbac00u), __uint_as_float(0xbab607edu));
    pc = fmaf(pc, z2, __uint_as_float(0x3d2aaabbu));
    pc = fmaf(pc, z2, __uint_as_float(0xbeffffffu));
    float cv = fmaf(pc, fmaf(z2, 1.0f, 0.0f), 1.0f);
    float ps = fmaf(__uint_as_float(0xb94d4153u), z2, __uint_as_float(0x3c0885e4u));
    ps = fmaf(ps, z2, __uint_as_float(0xbe2aaaa8u));
    float sv = fmaf(ps, fmaf(z2, z, 0.0f), z);
    float co = odd ? sv : cv;
    float so = odd ? cv : sv;
    cs = ((k + 1) & 2) ? (0.0f - co) : co;
    sn = (k & 2) ? (0.0f - so) : so;
}

extern "C" __global__ __launch_bounds__(128) void tessera_qsa_keys(
    const void* k_ptr, const void* kn_ptr, float* out, const u32* page_table,
    const void* k_host, float theta, float eps, u32 seqs, u32 max_blocks,
    u32 live_keys, u32 dim, u32 compress, u32 rotary, u32 ctx_param, u32 page_shift,
    u32 k_fmt, u32 kn_bf16, const u32* mrope, const u32* mrope_host, u32 has_mrope,
    u32 interleaved, u32 axes, u32 s0, u32 s1, u32 s2, u32 mrope_stride) {
    u32 b = blockIdx.x;
    u32 s = blockIdx.y;
    if (s >= seqs || b >= max_blocks) return;
    u32 tid = threadIdx.x;
    u64 dst = (u64(s) * u64(max_blocks) + u64(b)) * u64(dim);
    u32 live_blocks = live_keys / compress;
    if (b >= live_blocks) {
        for (u32 d = tid; d < dim; d += 128u) out[dst + d] = 0.0f;
        return;
    }
    __shared__ float s_sq;
    __shared__ float s_pool[QSA_KEY_SMEM];
    __shared__ u32 s_mrope[3];
    float inv_r = 1.0f / float(compress);
    for (u32 d = tid; d < dim; d += 128u) {
        float sum = 0.0f;
        for (u32 o = 0u; o < compress; o++) {
            bool is_host = false;
            u64 row = kv_row_tier(page_table, s, b * compress + o, ctx_param, page_shift, is_host);
            sum += qsa_load_k(is_host ? k_host : k_ptr, row * u64(dim) + d, k_fmt);
        }
        float m = sum * inv_r;
        if (dim <= QSA_KEY_SMEM) s_pool[d] = m;
        else out[dst + d] = m;
    }
    prim::block_sync();
    if (tid == 0u) {
        const float* src = (dim <= QSA_KEY_SMEM) ? s_pool : (out + dst);
        float sq = 0.0f;
#pragma unroll 1
        for (u32 d = 0u; d < dim; d++) {
            float m = src[d];
            sq = fmaf(m, m, sq);
        }
        s_sq = sq;
    }
    prim::block_sync();
    float inv = rsqrtf(s_sq / float(dim) + eps);
    for (u32 d = tid; d < dim; d += 128u) {
        float base = (dim <= QSA_KEY_SMEM) ? s_pool[d] : out[dst + d];
        float v = base * inv * (1.0f + qsa_load_f(kn_ptr, d, kn_bf16));
        if (dim <= QSA_KEY_SMEM) s_pool[d] = v;
        else out[dst + d] = v;
    }
    u32 pairs = rotary >> 1u;
    u32 base_pos = b * compress;
    if (has_mrope != 0u && pairs > 0u && tid < 3u && tid < axes) {
        bool mr_host = false;
        u64 mr_row = (mrope_stride == 0u)
            ? kv_row_tier(page_table, s, base_pos, ctx_param, page_shift, mr_host)
            : (u64(s) * u64(mrope_stride) + u64(base_pos));
        const u32* mr_ptr = mr_host ? mrope_host : mrope;
        s_mrope[tid] = mr_ptr[mr_row * u64(axes) + u64(tid)];
    }
    prim::block_sync();
    for (u32 j = tid; j < pairs; j += 128u) {
        float pos = float(base_pos);
        u32 local = j;
        u32 denom = rotary;
        if (has_mrope != 0u) {
            u32 axis = 0u;
            if (interleaved != 0u) {
                u32 rem = j % 3u;
                if (rem == 1u && j < s1 * 3u) {
                    axis = 1u;
                } else if (rem == 2u && j < s2 * 3u) {
                    axis = 2u;
                }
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
            pos = float(s_mrope[axis]);
        }
        float ang = pos * powf(theta, -float(local << 1u) / float(denom));
        float sn, cs;
        qsa_sincos(ang, sn, cs);
        float a = (dim <= QSA_KEY_SMEM) ? s_pool[j] : out[dst + j];
        float c = (dim <= QSA_KEY_SMEM) ? s_pool[j + pairs] : out[dst + j + pairs];
        out[dst + j] = a * cs - c * sn;
        out[dst + j + pairs] = fmaf(c, cs, __fmul_rn(a, sn));
    }
    if (dim <= QSA_KEY_SMEM) {
        for (u32 d = rotary + tid; d < dim; d += 128u) out[dst + d] = s_pool[d];
    }
}

struct alignas(16) qsa_score_smem {
    float q[32][4][17];
    float k[64][17];
    u32 slot[32];
    u32 comp[32];
    u32 max_comp;
    u32 same_slot;
    u32 rem_mask;
    u32 cur_slot;
};

struct alignas(16) qsa_topk_smem {
    u32 hist[256];
    u32 scan[8];
    u32 keys[QSA_MAX_TOPK];
    u32 idxs[QSA_MAX_TOPK];
    u32 prefix;
    u32 rem;
    u32 total_fin;
};

struct alignas(16) qsa_score_tc_smem {
    u16 q[64][40], k[64][40];
    float tot[16][64];
    u32 slot[16], comp[16], max_comp, same_slot, rem_mask, cur_slot, cur_max;
};

union alignas(16) qsa_batch_smem { qsa_score_smem sc; qsa_topk_smem tk; };
union alignas(16) qsa_batch_tc_smem { qsa_score_tc_smem sc; qsa_topk_smem tk; };

template <u32 ROWS>
static __device__ __forceinline__ bool qsa_init_rows(
    const u32* slots, const u32* positions, u32 m0, u32 r0, u32 nr, u32 queries,
    u32 max_blocks, u32 compress, u32 block_topk, u32 ragged, u32 b0,
    u32* s_slot, u32* s_comp, u32& s_max_comp, u32& s_same_slot, u32& s_rem_mask) {
    u32 tid = threadIdx.x;
    if (tid < ROWS) {
        u32 sl = 0u, cp = 0u;
        if (tid < nr) {
            u32 m = m0 + r0 + tid;
            sl = (ragged != 0u) ? slots[m] : (m / queries);
            cp = (((ragged != 0u) ? positions[m] : (m % queries)) + 1u) / compress;
            if (cp > max_blocks) cp = max_blocks;
        }
        s_slot[tid] = sl;
        s_comp[tid] = cp;
        u32 mask = (ROWS == 32u) ? 0xFFFFFFFFu : ((1u << ROWS) - 1u);
        u32 sl0 = __shfl_sync(mask, sl, 0u);
        u32 same = (tid < nr) ? ((sl == sl0) ? 1u : 0u) : 1u;
        u32 mc = cp;
        for (u32 off = ROWS >> 1u; off > 0u; off >>= 1u) {
            u32 oc = __shfl_xor_sync(mask, mc, off);
            if (oc > mc) mc = oc;
            same &= __shfl_xor_sync(mask, same, off);
        }
        if (tid == 0u) {
            s_max_comp = mc;
            s_same_slot = same;
            s_rem_mask = (nr == 32u) ? 0xFFFFFFFFu : ((1u << nr) - 1u);
        }
    }
    prim::block_sync();
    return (s_max_comp > block_topk) && (b0 < s_max_comp);
}

static __device__ __forceinline__ bool qsa_next_slot(
    const u32* slot, const u32* comp, u32 nr, u32 max_comp, u32 same_slot,
    u32& rem_mask, u32& cur_slot, u32* cur_max) {
    if (threadIdx.x == 0u) {
        u32 rm = rem_mask;
        if (rm == 0u) {
            cur_slot = 0xFFFFFFFFu;
        } else {
            u32 lead = __ffs(rm) - 1u, cs = slot[lead];
            cur_slot = cs;
            if (same_slot != 0u) {
                rem_mask = 0u;
                if (cur_max != nullptr) *cur_max = max_comp;
            } else {
                u32 cm = 0u;
                for (u32 i = lead; i < nr; i++) {
                    if (slot[i] == cs) { rm &= ~(1u << i); if (comp[i] > cm) cm = comp[i]; }
                }
                rem_mask = rm;
                if (cur_max != nullptr) *cur_max = cm;
            }
        }
    }
    prim::block_sync();
    return cur_slot != 0xFFFFFFFFu;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ void qsa_load_bf16_8(
    const void* row_ptr, u32 d0, u32 di, u32 dim, u32 is_bf16, u16* dst) {
    u32 c = d0 + di;
    if (c + 8u <= dim) {
        if (is_bf16 != 0u) {
            const u16* p = static_cast<const u16*>(row_ptr) + c;
            if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p);
                return;
            }
            for (u32 i = 0u; i < 8u; i++) dst[i] = p[i];
            return;
        }
        const float* p = static_cast<const float*>(row_ptr) + c;
        if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
            float4 v0 = *reinterpret_cast<const float4*>(p), v1 = *reinterpret_cast<const float4*>(p + 4u);
            *reinterpret_cast<uint4*>(dst) = make_uint4(
                attn_pack2<true>(v0.x, v0.y), attn_pack2<true>(v0.z, v0.w),
                attn_pack2<true>(v1.x, v1.y), attn_pack2<true>(v1.z, v1.w));
            return;
        }
        for (u32 i = 0u; i < 8u; i++) dst[i] = qsa_f32_to_bf16_rn(p[i]);
        return;
    }
    for (u32 i = 0u; i < 8u; i++) {
        u32 col = c + i;
        dst[i] = (col < dim) ? ((is_bf16 != 0u) ? static_cast<const u16*>(row_ptr)[col]
            : qsa_f32_to_bf16_rn(static_cast<const float*>(row_ptr)[col])) : 0u;
    }
}

static __device__ __forceinline__ void qsa_tc_emit(
    const float a[4], u32 nt, bool h_ok, bool first_h, bool last_h,
    u32 hl, u32 t, u32 wn, u32 b0, u32 rl0, u32 rl1, bool active0, bool active1,
    u32 mc0, u32 mc1, float* dst0, float* dst1, float tot[16][64]) {
    float v[4];
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        float x = (h_ok && a[j] > 0.0f) ? a[j] : 0.0f;
        x += __shfl_xor_sync(0xFFFFFFFFu, x, 4u);
        x += __shfl_xor_sync(0xFFFFFFFFu, x, 8u);
        v[j] = x;
    }
    if (hl != 0u) return;
    u32 lb = (wn << 5u) + (nt << 3u) + (t << 1u), c0 = b0 + lb;
    const bool act[2] = {active0, active1};
    const u32 rls[2] = {rl0, rl1}, mcs[2] = {mc0, mc1};
    float* dsts[2] = {dst0, dst1};
#pragma unroll
    for (u32 r = 0u; r < 2u; r++) {
        if (!act[r]) continue;
        float s0 = first_h ? v[r * 2u] : (tot[rls[r]][lb] + v[r * 2u]);
        float s1 = first_h ? v[r * 2u + 1u] : (tot[rls[r]][lb + 1u] + v[r * 2u + 1u]);
        if (last_h) {
            if (c0 < mcs[r]) dsts[r][c0] = s0;
            if (c0 + 1u < mcs[r]) dsts[r][c0 + 1u] = s1;
        } else { tot[rls[r]][lb] = s0; tot[rls[r]][lb + 1u] = s1; }
    }
}

static __device__ __forceinline__ void qsa_score_tc_body(
    const void* q, const float* bk, const u32* slots, const u32* positions,
    float* scores, u32 m0, u32 nm, u32 queries, u32 max_blocks, u32 heads,
    u32 dim, u32 compress, u32 block_topk, u32 ragged, u32 q_bf16, qsa_score_tc_smem& sm) {
    u32 r0 = blockIdx.y * 16u, b0 = blockIdx.x * 64u;
    if (r0 >= nm || b0 >= max_blocks) return;
    u32 nr = (nm - r0 > 16u) ? 16u : (nm - r0), tid = threadIdx.x;
    if (!qsa_init_rows<16u>(slots, positions, m0, r0, nr, queries, max_blocks, compress,
            block_topk, ragged, b0, sm.slot, sm.comp, sm.max_comp, sm.same_slot, sm.rem_mask)) return;
    u32 warp = tid >> 5u, lane = tid & 31u, wm = warp >> 1u, wn = warp & 1u;
    u32 q_idx = tid >> 2u, ld_di = (tid & 3u) << 3u;
    while (qsa_next_slot(sm.slot, sm.comp, nr, sm.max_comp, sm.same_slot, sm.rem_mask, sm.cur_slot, &sm.cur_max)) {
        u32 cur_slot = sm.cur_slot, max_comp = sm.cur_max;
        if (max_comp <= block_topk || b0 >= max_comp) { prim::block_sync(); continue; }
        u32 wn_b0 = b0 + (wn << 5u), rl0 = (wm << 2u) + (lane >> 4u), rl1 = rl0 + 2u;
        bool active0 = (rl0 < nr) && (sm.slot[rl0] == cur_slot) && (sm.comp[rl0] > block_topk) && (wn_b0 < sm.comp[rl0]);
        bool active1 = (rl1 < nr) && (sm.slot[rl1] == cur_slot) && (sm.comp[rl1] > block_topk) && (wn_b0 < sm.comp[rl1]);
        bool warp_active = __any_sync(0xFFFFFFFFu, active0 || active1);
        const void* k_row = ((b0 + q_idx) < max_comp)
            ? static_cast<const void*>(bk + (u64(cur_slot) * u64(max_blocks) + u64(b0 + q_idx)) * u64(dim)) : nullptr;
#pragma unroll 1
        for (u32 h0 = 0u; h0 < heads; h0 += 4u) {
            float a[4][4] = {{0.0f}};
            const void* q_row = nullptr;
            if ((q_idx >> 2u) < nr && (h0 + (q_idx & 3u)) < heads) {
                u64 qoff = (u64(m0 + r0 + (q_idx >> 2u)) * u64(heads) + u64(h0 + (q_idx & 3u))) * u64(dim);
                q_row = static_cast<const u8*>(q) + qoff * ((q_bf16 != 0u) ? 2ull : 4ull);
            }
#pragma unroll 1
            for (u32 d0 = 0u; d0 < dim; d0 += 32u) {
                if (q_row != nullptr) qsa_load_bf16_8(q_row, d0, ld_di, dim, q_bf16, &sm.q[q_idx][ld_di]);
                else *reinterpret_cast<uint4*>(&sm.q[q_idx][ld_di]) = make_uint4(0u, 0u, 0u, 0u);
                if (k_row != nullptr) qsa_load_bf16_8(k_row, d0, ld_di, dim, 0u, &sm.k[q_idx][ld_di]);
                else *reinterpret_cast<uint4*>(&sm.k[q_idx][ld_di]) = make_uint4(0u, 0u, 0u, 0u);
                prim::block_sync();
                if (warp_active) {
                    u32 q_row_sm = (wm << 4u) + (lane & 15u), q_col_sm = (lane >> 4u) << 3u;
                    u32 k_row_sm = (wn << 5u) + ((lane >> 4u) << 3u) + (lane & 7u), k_col_sm = ((lane >> 3u) & 1u) << 3u;
#pragma unroll
                    for (u32 ks = 0u; ks < 2u; ks++) {
                        u32 k_off = ks << 4u, qa[4], kb[4];
                        attn_ldm_x4(qa, &sm.q[q_row_sm][k_off + q_col_sm]);
                        attn_ldm_x4(kb, &sm.k[k_row_sm][k_off + k_col_sm]);
                        attn_mma<true>(a[0], qa, kb); attn_mma<true>(a[1], qa, kb + 2u);
                        attn_ldm_x4(kb, &sm.k[k_row_sm + 16u][k_off + k_col_sm]);
                        attn_mma<true>(a[2], qa, kb); attn_mma<true>(a[3], qa, kb + 2u);
                    }
                }
                prim::block_sync();
            }
            if (warp_active) {
                u32 hl = (lane >> 2u) & 3u, t = lane & 3u;
                bool h_ok = (h0 + hl) < heads, first_h = (h0 == 0u), last_h = (h0 + 4u >= heads);
                float* dst0 = scores + u64(r0 + rl0) * u64(max_blocks);
                float* dst1 = scores + u64(r0 + rl1) * u64(max_blocks);
                u32 mc0 = active0 ? sm.comp[rl0] : 0u, mc1 = active1 ? sm.comp[rl1] : 0u;
#pragma unroll
                for (u32 nt = 0u; nt < 4u; nt++)
                    qsa_tc_emit(a[nt], nt, h_ok, first_h, last_h, hl, t, wn, b0, rl0, rl1, active0, active1, mc0, mc1, dst0, dst1, sm.tot);
            }
        }
        if (sm.same_slot != 0u) break;
    }
}

#endif

static __device__ __forceinline__ void qsa_score_body(
    const void* q, const float* bk, const u32* slots, const u32* positions,
    float* scores, u32 m0, u32 nm, u32 queries, u32 max_blocks, u32 heads,
    u32 dim, u32 compress, u32 block_topk, u32 ragged, u32 q_bf16,
    qsa_score_smem& sm) {
    u32 r0 = blockIdx.y * 32u;
    if (r0 >= nm) return;
    u32 b0 = blockIdx.x * 64u;
    if (b0 >= max_blocks) return;
    u32 nr = nm - r0;
    if (nr > 32u) nr = 32u;
    u32 tid = threadIdx.x;
    if (!qsa_init_rows<32u>(
            slots, positions, m0, r0, nr, queries, max_blocks, compress,
            block_topk, ragged, b0, sm.slot, sm.comp, sm.max_comp, sm.same_slot,
            sm.rem_mask)) {
        return;
    }
    u32 ty = tid >> 3u;
    u32 tx = tid & 7u;
    u32 my_slot = sm.slot[ty];
    u32 my_comp = sm.comp[ty];
    u32 same_slot = sm.same_slot;
    while (qsa_next_slot(sm.slot, sm.comp, nr, sm.max_comp, same_slot, sm.rem_mask, sm.cur_slot, nullptr)) {
        u32 cur_slot = sm.cur_slot;
        bool active = (ty < nr) && (my_slot == cur_slot) && (my_comp > block_topk) && (b0 < my_comp);
        float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        u64 bk_slot = u64(cur_slot) * u64(max_blocks);
        for (u32 h0 = 0u; h0 < heads; h0 += 4u) {
            float acc[4][8];
#pragma unroll
            for (u32 hi = 0u; hi < 4u; hi++) {
#pragma unroll
                for (u32 bi = 0u; bi < 8u; bi++) acc[hi][bi] = 0.0f;
            }
            for (u32 d0 = 0u; d0 < dim; d0 += 16u) {
#pragma unroll 1
                for (u32 p = 0u; p < 8u; p++) {
                    u32 idx = p * 256u + tid;
                    u32 ri = idx >> 6u;
                    u32 hi = (idx >> 4u) & 3u;
                    u32 di = idx & 15u;
                    float v = 0.0f;
                    if (ri < nr && (h0 + hi) < heads && (d0 + di) < dim) {
                        u64 qoff = (u64(m0 + r0 + ri) * u64(heads) + u64(h0 + hi)) * u64(dim) + u64(d0 + di);
                        v = qsa_load_f(q, qoff, q_bf16);
                    }
                    sm.q[ri][hi][di] = v;
                }
#pragma unroll 1
                for (u32 p = 0u; p < 4u; p++) {
                    u32 idx = p * 256u + tid;
                    u32 kb = idx >> 4u;
                    u32 kd = idx & 15u;
                    float v = 0.0f;
                    if ((b0 + kb) < sm.max_comp && (d0 + kd) < dim) {
                        v = bk[(bk_slot + u64(b0 + kb)) * u64(dim) + u64(d0 + kd)];
                    }
                    sm.k[kb][kd] = v;
                }
                prim::block_sync();
                if (active) {
#pragma unroll 1
                    for (u32 kk = 0u; kk < 16u; kk++) {
                        float q0 = sm.q[ty][0][kk];
                        float q1 = sm.q[ty][1][kk];
                        float q2 = sm.q[ty][2][kk];
                        float q3 = sm.q[ty][3][kk];
#pragma unroll
                        for (u32 bi = 0u; bi < 8u; bi++) {
                            float kv = sm.k[bi * 8u + tx][kk];
                            acc[0][bi] = fmaf(q0, kv, acc[0][bi]);
                            acc[1][bi] = fmaf(q1, kv, acc[1][bi]);
                            acc[2][bi] = fmaf(q2, kv, acc[2][bi]);
                            acc[3][bi] = fmaf(q3, kv, acc[3][bi]);
                        }
                    }
                }
                prim::block_sync();
            }
            if (active) {
#pragma unroll
                for (u32 bi = 0u; bi < 8u; bi++) {
                    float t = tot[bi];
                    if (acc[0][bi] > 0.0f) t += acc[0][bi];
                    if (acc[1][bi] > 0.0f) t += acc[1][bi];
                    if (acc[2][bi] > 0.0f) t += acc[2][bi];
                    if (acc[3][bi] > 0.0f) t += acc[3][bi];
                    tot[bi] = t;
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
        if (same_slot != 0u) break;
    }
}

static __device__ __forceinline__ bool qsa_better(u32 k0, u32 i0, u32 k1, u32 i1) {
    return (k0 > k1) || ((k0 == k1) && (i0 < i1));
}

template <bool EQ>
static __device__ __forceinline__ u32 qsa_gather_pass(
    const float* sc, u32 complete, u32 thr, u32 block_topk, u32 cnt,
    u32 tid, u32 warp, u32 lane, qsa_topk_smem& sm) {
    for (u32 g0 = 0u; g0 < complete && (!EQ || cnt < block_topk); g0 += 256u) {
        u32 g = g0 + tid;
        u32 k = (g < complete) ? qsa_f32_order(sc[g]) : 0u;
        u32 hit = EQ ? ((k != 0u && k == thr) ? 1u : 0u) : ((k > thr) ? 1u : 0u);
        u32 bmask = __ballot_sync(0xFFFFFFFFu, hit != 0u);
        u32 w_off = __popc(bmask & ((1u << lane) - 1u));
        if (lane == 31u) sm.scan[warp] = __popc(bmask);
        prim::block_sync();
        u32 w_base = 0u;
        for (u32 w = 0u; w < warp; w++) w_base += sm.scan[w];
        u32 tile_tot = 0u;
        for (u32 w = 0u; w < 8u; w++) tile_tot += sm.scan[w];
        if (hit != 0u) {
            u32 slot_i = cnt + w_base + w_off;
            if (slot_i < block_topk) {
                sm.keys[slot_i] = k;
                sm.idxs[slot_i] = g;
            }
        }
        cnt += tile_tot;
        prim::block_sync();
    }
    return cnt;
}

static __device__ __forceinline__ void qsa_topk_expand_body(
    const float* scores, const u32* positions, u32* out,
    u32 m0, u32 nm, u32 queries, u32 max_blocks, u32 picks,
    u32 block_topk, u32 compress, u32 ragged, qsa_topk_smem& sm) {
    u32 lm = blockIdx.x;
    if (lm >= nm) return;
    u32 m = m0 + lm;
    u32 tid = threadIdx.x;
    u32 pos = (ragged != 0u) ? positions[m] : (m % queries);
    u32 complete = (pos + 1u) / compress;
    if (complete > max_blocks) complete = max_blocks;
    u32* dst = out + u64(m) * u64(picks);
    if (complete <= block_topk) {
        for (u32 i = tid; i < picks; i += 256u) {
            dst[i] = (i <= pos) ? i : QSA_SKIP;
        }
        return;
    }
    const float* sc = scores + u64(lm) * u64(max_blocks);
    if (tid == 0u) {
        sm.prefix = 0u;
        sm.rem = block_topk;
        sm.total_fin = 0u;
    }
    prim::block_sync();
    for (u32 pass = 0u; pass < 4u; pass++) {
        u32 shift = 24u - pass * 8u;
        u32 mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        sm.hist[tid] = 0u;
        prim::block_sync();
        u32 pref = sm.prefix;
        for (u32 g = tid; g < complete; g += 256u) {
            u32 k = qsa_f32_order(sc[g]);
            if (k != 0u && (k & mask) == pref) atomicAdd(&sm.hist[(k >> shift) & 0xFFu], 1u);
        }
        prim::block_sync();
        if (tid == 0u) {
            if (pass == 0u) {
                u32 tot = 0u;
                for (u32 b = 0u; b < 256u; b++) tot += sm.hist[b];
                sm.total_fin = tot;
            }
            if (sm.total_fin >= block_topk) {
                u32 rem = sm.rem;
                for (int b = 255; b >= 0; b--) {
                    u32 c = sm.hist[b];
                    if (rem <= c) {
                        sm.prefix = pref | (u32(b) << shift);
                        sm.rem = rem;
                        break;
                    }
                    rem -= c;
                }
            }
        }
        prim::block_sync();
        if (sm.total_fin < block_topk) break;
    }
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 thr = (sm.total_fin >= block_topk) ? sm.prefix : 0u;
    u32 cnt = qsa_gather_pass<false>(sc, complete, thr, block_topk, 0u, tid, warp, lane, sm);
    if (sm.total_fin >= block_topk && cnt < block_topk) {
        cnt = qsa_gather_pass<true>(sc, complete, thr, block_topk, cnt, tid, warp, lane, sm);
    }
    if (cnt > block_topk) cnt = block_topk;
    u32 cap = qsa_next_pow2(block_topk);
    for (u32 i = tid; i < cap; i += 256u) {
        if (i >= cnt) {
            sm.keys[i] = 0u;
            sm.idxs[i] = (i < block_topk) ? max_blocks : QSA_SKIP;
        }
    }
    prim::block_sync();
    u32 half = cap >> 1u;
    for (u32 k_stage = 2u; k_stage <= cap; k_stage <<= 1u) {
        for (u32 j_step = k_stage >> 1u; j_step > 0u; j_step >>= 1u) {
            for (u32 p = tid; p < half; p += 256u) {
                u32 grp = p / j_step;
                u32 rem = p - grp * j_step;
                u32 i = grp * (j_step << 1u) + rem;
                u32 ixj = i + j_step;
                u32 ki = sm.keys[i], ii = sm.idxs[i];
                u32 kj = sm.keys[ixj], ij = sm.idxs[ixj];
                bool asc = (i & k_stage) == 0u;
                bool swap = asc ? qsa_better(kj, ij, ki, ii) : qsa_better(ki, ii, kj, ij);
                if (swap) {
                    sm.keys[i] = kj;
                    sm.idxs[i] = ij;
                    sm.keys[ixj] = ki;
                    sm.idxs[ixj] = ii;
                }
            }
            prim::block_sync();
        }
    }
    u32 block_tokens = block_topk * compress;
    u32 tail_len = (pos + 1u) % compress;
    for (u32 i = tid; i < picks; i += 256u) {
        if (i < block_tokens) {
            u32 b = sm.idxs[i / compress];
            dst[i] = b * compress + (i % compress);
        } else if (i < block_tokens + tail_len) {
            dst[i] = complete * compress + (i - block_tokens);
        } else {
            dst[i] = QSA_SKIP;
        }
    }
}

extern "C" __global__ __launch_bounds__(QSA_BATCH_THREADS) void tessera_qsa_batch(
    const void* q, float* scratch, const u32* slots, const u32* positions, u32* out,
    u32 mode, u32 m0, u32 nm, u32 queries, u32 max_blocks, u32 heads, u32 dim,
    u32 picks, u32 block_topk, u32 compress, u32 ragged, u32 q_bf16, u64 score_off) {
    __shared__ qsa_batch_smem sm;
    const float* bk = scratch;
    float* scores = scratch + score_off;
    if (mode == 0u) {
        qsa_score_body(
            q, bk, slots, positions, scores, m0, nm, queries, max_blocks, heads,
            dim, compress, block_topk, ragged, q_bf16, sm.sc);
    } else {
        qsa_topk_expand_body(
            scores, positions, out, m0, nm, queries, max_blocks, picks,
            block_topk, compress, ragged, sm.tk);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
extern "C" __global__ __launch_bounds__(QSA_BATCH_THREADS, QSA_TC_MIN_BLOCKS) void tessera_qsa_batch_tc(
    const void* q, float* scratch, const u32* slots, const u32* positions, u32* out,
    u32 mode, u32 m0, u32 nm, u32 queries, u32 max_blocks, u32 heads, u32 dim,
    u32 picks, u32 block_topk, u32 compress, u32 ragged, u32 q_bf16, u64 score_off) {
    __shared__ qsa_batch_tc_smem sm;
    const float* bk = scratch;
    float* scores = scratch + score_off;
    if (mode == 0u) qsa_score_tc_body(q, bk, slots, positions, scores, m0, nm, queries, max_blocks, heads, dim, compress, block_topk, ragged, q_bf16, sm.sc);
    else qsa_topk_expand_body(scores, positions, out, m0, nm, queries, max_blocks, picks, block_topk, compress, ragged, sm.tk);
}
#endif

#endif
