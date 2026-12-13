// Portable CUDA/HIP helpers for QSA kernels.

#if defined(TESSERA_HIP)
using namespace tessera;

static __device__ __forceinline__ u64 kv_row_tier(
    const u32* pt, u32 slot, u32 pos, u32 ctx, u32 sh, bool& is_host) {
    if (sh == 0u || sh == 32u) {
        is_host = false;
        return (sh == 0u) ? (u64(slot) * ctx + pos) : (u64(slot) * ctx + (pos % ctx));
    }
    u32 e = pt[u64(slot) * ctx + (pos >> sh)];
    is_host = (e >> 30) != 0u;
    return (u64(e & 0x3FFFFFFFu) << sh) | u64(pos & ((1u << sh) - 1u));
}

#define qsa_fshl(lo, hi, sh) (((hi) << (sh)) | ((lo) >> (32u - (sh))))
#define qsa_shfl(v, l) __shfl((v), int(l))
#define qsa_shfl_xor(v, o) __shfl_xor((v), int(o))
#define qsa_shfl_down(v, o) __shfl_down((v), int(o))
#define qsa_shfl_up(v, o) __shfl_up((v), int(o))
#define qsa_ballot(p) u32(__ballot(p))
#else
#define qsa_fshl(lo, hi, sh) __funnelshift_l((lo), (hi), (sh))
#define qsa_shfl(v, l) __shfl_sync(0xFFFFFFFFu, (v), (l))
#define qsa_shfl_xor(v, o) __shfl_xor_sync(0xFFFFFFFFu, (v), (o))
#define qsa_shfl_down(v, o) __shfl_down_sync(0xFFFFFFFFu, (v), (o))
#define qsa_shfl_up(v, o) __shfl_up_sync(0xFFFFFFFFu, (v), (o))
#define qsa_ballot(p) __ballot_sync(0xFFFFFFFFu, (p))
#endif

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)
#ifndef QSA_FAST_TOPK
#define QSA_FAST_TOPK 1
#endif

static __device__ __forceinline__ bool qsa_same_block(
    const u32* slots, const u32* positions, u32 j, u32 s, u32 b_lo, u32 compress) {
    if (slots[j] != s) return false;
    u32 pj = positions[j];
    return pj >= b_lo && pj - b_lo < compress;
}

static __device__ __forceinline__ float qsa_load_k(const void* p, u64 idx, u32 fmt) {
    if (fmt == 0u) return prim::from_e4m3(static_cast<const u8*>(p)[idx]);
    if (fmt == 1u) return __int_as_float(u32(static_cast<const u16*>(p)[idx]) << 16u);
    return static_cast<const float*>(p)[idx];
}

static __device__ __forceinline__ float qsa_load_f(const void* p, u64 idx, u32 is_bf16) {
    return (is_bf16 != 0u)
        ? __int_as_float(u32(static_cast<const u16*>(p)[idx]) << 16u)
        : static_cast<const float*>(p)[idx];
}

static __device__ __forceinline__ void qsa_load_f4(const void* p, u32 d, u32 is_bf16, float out[4]) {
    if (is_bf16 != 0u) {
        uint2 u = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + d);
        out[0] = __int_as_float((u.x & 0xFFFFu) << 16u);
        out[1] = __int_as_float(u.x & 0xFFFF0000u);
        out[2] = __int_as_float((u.y & 0xFFFFu) << 16u);
        out[3] = __int_as_float(u.y & 0xFFFF0000u);
    } else {
        float4 v = *reinterpret_cast<const float4*>(static_cast<const float*>(p) + d);
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    }
}

static __device__ __forceinline__ bool qsa_better(u32 k0, u32 i0, u32 k1, u32 i1) {
    return (k0 > k1) || ((k0 == k1) && (i0 < i1));
}

static __device__ __forceinline__ void qsa_cswap(u32& k0, u32& i0, u32& k1, u32& i1, bool asc) {
    if (asc ? qsa_better(k1, i1, k0, i0) : qsa_better(k0, i0, k1, i1)) {
        u32 tk = k0, ti = i0;
        k0 = k1; i0 = i1; k1 = tk; i1 = ti;
    }
}

static __device__ __forceinline__ void qsa_warp_bitonic_step(
    u32& k, u32& idx, u32 lane, u32 base, u32 k_stage, u32 j_step) {
    u32 pk = qsa_shfl_xor(k, j_step);
    u32 pi = qsa_shfl_xor(idx, j_step);
    bool asc = ((base + lane) & k_stage) == 0u;
    bool is_lo = (lane & j_step) == 0u;
    bool take = (asc == is_lo) ? qsa_better(pk, pi, k, idx) : qsa_better(k, idx, pk, pi);
    if (take) {
        k = pk;
        idx = pi;
    }
}

static __device__ __forceinline__ void qsa_smem_stage(
    u32* keys, u32* idxs, u32 half_n, u32 tid, u32 k_stage, u32 j_step) {
    for (u32 p = tid; p < half_n; p += 256u) {
        u32 grp = p / j_step, rem = p - grp * j_step;
        u32 i = grp * (j_step << 1u) + rem, ixj = i + j_step;
        u32 ki = keys[i], ii = idxs[i], kj = keys[ixj], ij = idxs[ixj];
        if (((i & k_stage) == 0u) ? qsa_better(kj, ij, ki, ii) : qsa_better(ki, ii, kj, ij)) {
            keys[i] = kj; idxs[i] = ij; keys[ixj] = ki; idxs[ixj] = ii;
        }
    }
    prim::block_sync();
}

static __device__ __forceinline__ void qsa_bitonic_sort(
    u32* keys, u32* idxs, u32 sort_n, u32 tid, u32 warp, u32 lane) {
    u32 half_n = sort_n >> 1u;
#if QSA_FAST_TOPK
    if (sort_n >= 64u) {
        for (u32 base = warp << 6u; base < sort_n; base += 512u) {
            u32 k0 = keys[base + lane], i0 = idxs[base + lane];
            u32 k1 = keys[base + 32u + lane], i1 = idxs[base + 32u + lane];
#pragma unroll
            for (u32 ks = 2u; ks <= 32u; ks <<= 1u) {
#pragma unroll
                for (u32 js = ks >> 1u; js > 0u; js >>= 1u) {
                    qsa_warp_bitonic_step(k0, i0, lane, base, ks, js);
                    qsa_warp_bitonic_step(k1, i1, lane, base + 32u, ks, js);
                }
            }
            qsa_cswap(k0, i0, k1, i1, (base & 64u) == 0u);
#pragma unroll
            for (u32 js = 16u; js > 0u; js >>= 1u) {
                qsa_warp_bitonic_step(k0, i0, lane, base, 64u, js);
                qsa_warp_bitonic_step(k1, i1, lane, base + 32u, 64u, js);
            }
            keys[base + lane] = k0; idxs[base + lane] = i0;
            keys[base + 32u + lane] = k1; idxs[base + 32u + lane] = i1;
        }
        prim::block_sync();
        for (u32 k_stage = 128u; k_stage <= sort_n; k_stage <<= 1u) {
            for (u32 j_step = k_stage >> 1u; j_step >= 64u; j_step >>= 1u) {
                qsa_smem_stage(keys, idxs, half_n, tid, k_stage, j_step);
            }
            for (u32 base = warp << 6u; base < sort_n; base += 512u) {
                u32 k0 = keys[base + lane], i0 = idxs[base + lane];
                u32 k1 = keys[base + 32u + lane], i1 = idxs[base + 32u + lane];
                qsa_cswap(k0, i0, k1, i1, (base & k_stage) == 0u);
#pragma unroll
                for (u32 js = 16u; js > 0u; js >>= 1u) {
                    qsa_warp_bitonic_step(k0, i0, lane, base, k_stage, js);
                    qsa_warp_bitonic_step(k1, i1, lane, base + 32u, k_stage, js);
                }
                keys[base + lane] = k0; idxs[base + lane] = i0;
                keys[base + 32u + lane] = k1; idxs[base + 32u + lane] = i1;
            }
            prim::block_sync();
        }
        return;
    }
    if (sort_n == 32u) {
        if (warp == 0u) {
            u32 k = keys[lane], idx = idxs[lane];
#pragma unroll
            for (u32 ks = 2u; ks <= 32u; ks <<= 1u) {
#pragma unroll
                for (u32 js = ks >> 1u; js > 0u; js >>= 1u) {
                    qsa_warp_bitonic_step(k, idx, lane, 0u, ks, js);
                }
            }
            keys[lane] = k; idxs[lane] = idx;
        }
        prim::block_sync();
        return;
    }
#endif
    for (u32 k_stage = 2u; k_stage <= sort_n; k_stage <<= 1u) {
        for (u32 j_step = k_stage >> 1u; j_step > 0u; j_step >>= 1u) {
            qsa_smem_stage(keys, idxs, half_n, tid, k_stage, j_step);
        }
    }
}

template <int MODE, u32 MAX_TOPK, typename OrderFn, typename Smem>
static __device__ __forceinline__ u32 qsa_gather_vec4(
    const float* sc, u32 complete, u32 thr, u32 limit, u32 cnt,
    u32 tid, u32 warp, u32 lane, OrderFn order_fn, Smem& sm) {
    for (u32 g0 = 0u, iter = 0u; g0 < complete && (MODE == 0 || cnt < limit); g0 += 1024u, iter++) {
        u32 base = g0 + (tid << 2u);
        u32 ks[4] = {0u, 0u, 0u, 0u};
        if (base + 4u <= complete) {
#if defined(TESSERA_CUDA)
            float x, y, z, w;
            asm("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                : "=f"(x), "=f"(y), "=f"(z), "=f"(w) : "l"(sc + base));
#else
            float4 v4 = *reinterpret_cast<const float4*>(sc + base);
            float x = v4.x, y = v4.y, z = v4.z, w = v4.w;
#endif
            ks[0] = order_fn(x); ks[1] = order_fn(y);
            ks[2] = order_fn(z); ks[3] = order_fn(w);
        } else {
            for (u32 s = 0u; s < 4u; s++) {
                if (base + s < complete) ks[s] = order_fn(sc[base + s]);
            }
        }
        u32 hm = 0u;
#pragma unroll
        for (u32 s = 0u; s < 4u; s++) {
            if (base + s < complete) {
                u32 k = ks[s];
                bool h = (MODE == 0) ? (k > thr) : (MODE == 1) ? (k != 0u && k == thr)
                       : (MODE == 2) ? (k == 0u) : (k != 0u && (k >> 20u) >= thr);
                if (h) hm |= (1u << s);
            }
        }
        u32 mc = __popc(hm), ws = mc;
#pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1u) {
            u32 up = qsa_shfl_up(ws, off);
            if (lane >= off) ws += up;
        }
        u32* sc_buf = &sm.hist[(iter & 1u) << 3u];
        if (lane == 31u) sc_buf[warp] = ws;
        prim::block_sync();
        u32 w_base = 0u, tile_tot = 0u;
#pragma unroll
        for (u32 w = 0u; w < 8u; w++) {
            if (w < warp) w_base += sc_buf[w];
            tile_tot += sc_buf[w];
        }
        if (hm != 0u) {
            u32 pos_i = cnt + w_base + (ws - mc);
#pragma unroll
            for (u32 s = 0u; s < 4u; s++) {
                if ((hm & (1u << s)) != 0u) {
                    if (pos_i < limit) {
                        sm.buf[pos_i] = (MODE == 2) ? 0u : ks[s];
                        sm.buf[MAX_TOPK + pos_i] = base + s;
                    }
                    pos_i++;
                }
            }
        }
        cnt += tile_tot;
    }
    prim::block_sync();
    return cnt;
}

// One-row QSA scorer: four lanes per block across 64 blocks.
static __device__ __forceinline__ void qsa_score_m1(
    const void* q, float* qs, const void* const* k_ptr, float* scores,
    u32 m0, u32 r0, u32 b0, u32 mc, u32 max_blocks, u32 heads, u32 dim,
    u32 q_bf16, u32 bk_bf16) {
    u32 tid = threadIdx.x;
    u32 q_elems = heads * dim;
    u64 q_base = u64(m0 + r0) * u64(q_elems);
    for (u32 idx = tid; idx < q_elems; idx += 256u) {
        qs[idx] = qsa_load_f(q, q_base + idx, q_bf16);
    }
    prim::block_sync();
    u32 kb = tid >> 2u, lane4 = tid & 3u, b = b0 + kb;
    bool live = b < mc;
    const void* kp = live ? k_ptr[kb] : nullptr;
    bool vec_ok = live && (reinterpret_cast<u64>(kp) & (bk_bf16 != 0u ? 7ull : 15ull)) == 0ull;
    u32 d_vec = vec_ok ? (dim & ~3u) : 0u;
    float tot = 0.0f;
    for (u32 h0 = 0u; h0 < heads; h0 += 4u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const float* q0 = qs + u64(h0) * dim;
        const float* q1 = (h0 + 1u < heads) ? (q0 + dim) : q0;
        const float* q2 = (h0 + 2u < heads) ? (q1 + dim) : q0;
        const float* q3 = (h0 + 3u < heads) ? (q2 + dim) : q0;
        if (live) {
            for (u32 d = lane4 * 4u; d < d_vec; d += 16u) {
                float kv[4];
                qsa_load_f4(kp, d, bk_bf16, kv);
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) {
                    a0 = fmaf(q0[d + j], kv[j], a0);
                    a1 = fmaf(q1[d + j], kv[j], a1);
                    a2 = fmaf(q2[d + j], kv[j], a2);
                    a3 = fmaf(q3[d + j], kv[j], a3);
                }
            }
            for (u32 d = d_vec + lane4; d < dim; d += 4u) {
                float kv = qsa_load_f(kp, u64(d), bk_bf16);
                a0 = fmaf(q0[d], kv, a0);
                a1 = fmaf(q1[d], kv, a1);
                a2 = fmaf(q2[d], kv, a2);
                a3 = fmaf(q3[d], kv, a3);
            }
        }
        a0 += qsa_shfl_xor(a0, 2u); a0 += qsa_shfl_xor(a0, 1u);
        a1 += qsa_shfl_xor(a1, 2u); a1 += qsa_shfl_xor(a1, 1u);
        a2 += qsa_shfl_xor(a2, 2u); a2 += qsa_shfl_xor(a2, 1u);
        a3 += qsa_shfl_xor(a3, 2u); a3 += qsa_shfl_xor(a3, 1u);
        if (a0 > 0.0f) tot += a0;
        if (h0 + 1u < heads && a1 > 0.0f) tot += a1;
        if (h0 + 2u < heads && a2 > 0.0f) tot += a2;
        if (h0 + 3u < heads && a3 > 0.0f) tot += a3;
    }
    if (live && lane4 == 0u) scores[u64(r0) * u64(max_blocks) + b] = tot;
}
#endif
