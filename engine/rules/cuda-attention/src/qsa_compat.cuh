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
#define qsa_ballot(p) u32(__ballot(p))
#else
#define qsa_fshl(lo, hi, sh) __funnelshift_l((lo), (hi), (sh))
#define qsa_shfl(v, l) __shfl_sync(0xFFFFFFFFu, (v), (l))
#define qsa_shfl_xor(v, o) __shfl_xor_sync(0xFFFFFFFFu, (v), (o))
#define qsa_shfl_down(v, o) __shfl_down_sync(0xFFFFFFFFu, (v), (o))
#define qsa_ballot(p) __ballot_sync(0xFFFFFFFFu, (p))
#endif

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)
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
        a0 += qsa_shfl_xor(a0, 2u);
        a0 += qsa_shfl_xor(a0, 1u);
        a1 += qsa_shfl_xor(a1, 2u);
        a1 += qsa_shfl_xor(a1, 1u);
        a2 += qsa_shfl_xor(a2, 2u);
        a2 += qsa_shfl_xor(a2, 1u);
        a3 += qsa_shfl_xor(a3, 2u);
        a3 += qsa_shfl_xor(a3, 1u);
        if (a0 > 0.0f) tot += a0;
        if (h0 + 1u < heads && a1 > 0.0f) tot += a1;
        if (h0 + 2u < heads && a2 > 0.0f) tot += a2;
        if (h0 + 3u < heads && a3 > 0.0f) tot += a3;
    }
    if (live && lane4 == 0u) scores[u64(r0) * u64(max_blocks) + b] = tot;
}
#endif
