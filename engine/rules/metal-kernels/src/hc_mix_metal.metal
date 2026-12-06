// tessera:safe_math
#include <metal_stdlib>

using namespace metal;

#ifndef MHCM_THREADS
#define MHCM_THREADS 128u
#endif
constant constexpr uint MHCM_HC = 4u;
constant constexpr uint MHCM_UP_SIMDS = MHCM_THREADS >> 5u;
constant constexpr uint MHCM_DI_THREADS = 256u;
constant constexpr uint MHCM_DI_SIMDS = MHCM_DI_THREADS >> 5u;
constant constexpr uint MHCM_MAX_M = 8u;

// Loads 8 bfloats in one 128-bit read as two float4s.
static inline void mhcm_load8(device const ushort *p, thread float4 &w0, thread float4 &w1) {
    ulong2 raw = *(device const ulong2 *)p;
    w0 = as_type<float4>(uint4(as_type<ushort4>(raw.x)) << 16u);
    w1 = as_type<float4>(uint4(as_type<ushort4>(raw.y)) << 16u);
}

// Fused `mean_hc(hn * sigmoid(down @ W_up))` for decode and small batches.
template <uint M>
static inline void mhcm_up_mix_body(
    device const float *down,
    device const ushort *w_up,
    device const float *hn,
    device float *out,
    uint rows,
    uint hidden,
    uint k,
    uint tg,
    uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint col = tg * MHCM_UP_SIMDS + sg;
    if (col >= hidden) return;
    constexpr uint CAP = (M == 0u) ? MHCM_MAX_M : M;
    uint mr = (M == 0u) ? rows : M;

    if (k <= 256u) {
        uint off = lane * 8u;
        bool active = off < k;
        float tot[CAP];
        #pragma unroll
        for (uint r = 0u; r < CAP; r++) tot[r] = 0.0f;
        #pragma unroll
        for (uint h = 0u; h < MHCM_HC; h++) {
            float4 w0 = float4(0.0f), w1 = float4(0.0f);
            if (active) {
                device const ushort *wp = w_up + (ulong(h) * hidden + col) * k + off;
                mhcm_load8(wp, w0, w1);
            }
            #pragma unroll
            for (uint r = 0u; r < CAP; r++) {
                if (M != 0u || r < mr) {
                    float p = 0.0f;
                    if (active) {
                        device const float *dp = down + ulong(r) * k + off;
                        float4 x0 = *(device const float4 *)dp;
                        float4 x1 = *(device const float4 *)(dp + 4u);
                        p = dot(x0, w0) + dot(x1, w1);
                    }
                    float s = simd_sum(p);
                    if (lane == 0u) {
                        float g = 1.0f / (1.0f + exp(-s));
                        ulong h_idx = (ulong(r) * MHCM_HC + h) * hidden + col;
                        tot[r] = fma(hn[h_idx], g, tot[r]);
                    }
                }
            }
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < CAP; r++) {
                if (M != 0u || r < mr) out[ulong(r) * hidden + col] = tot[r] * 0.25f;
            }
        }
        return;
    }

    float tot[CAP];
    #pragma unroll
    for (uint r = 0u; r < CAP; r++) tot[r] = 0.0f;
    #pragma unroll
    for (uint h = 0u; h < MHCM_HC; h++) {
        device const ushort *wp = w_up + (ulong(h) * hidden + col) * k;
        float acc[CAP];
        #pragma unroll
        for (uint r = 0u; r < CAP; r++) acc[r] = 0.0f;
        for (uint i = lane * 8u; i < k; i += 256u) {
            float4 w0, w1;
            mhcm_load8(wp + i, w0, w1);
            #pragma unroll
            for (uint r = 0u; r < CAP; r++) {
                if (M != 0u || r < mr) {
                    device const float *dp = down + ulong(r) * k + i;
                    float4 x0 = *(device const float4 *)dp;
                    float4 x1 = *(device const float4 *)(dp + 4u);
                    acc[r] += dot(x0, w0) + dot(x1, w1);
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < CAP; r++) {
            if (M != 0u || r < mr) {
                float s = simd_sum(acc[r]);
                if (lane == 0u) {
                    float g = 1.0f / (1.0f + exp(-s));
                    ulong h_idx = (ulong(r) * MHCM_HC + h) * hidden + col;
                    tot[r] = fma(hn[h_idx], g, tot[r]);
                }
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < CAP; r++) {
            if (M != 0u || r < mr) out[ulong(r) * hidden + col] = tot[r] * 0.25f;
        }
    }
}

#define MHCM_UP_KERNEL(NAME, M)                                                               \
    kernel void NAME(                                                                         \
        device const float *down [[buffer(0)]], device const ushort *w_up [[buffer(1)]],      \
        device const float *hn [[buffer(2)]], device float *out [[buffer(3)]],                \
        constant uint &rows [[buffer(4)]], constant uint &hidden [[buffer(5)]],               \
        constant uint &k [[buffer(6)]],                                                       \
        uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
        mhcm_up_mix_body<M>(down, w_up, hn, out, rows, hidden, k, tg, tid);                   \
    }

MHCM_UP_KERNEL(mhcm_up_mix_m1, 1u)
MHCM_UP_KERNEL(mhcm_up_mix_m2, 2u)
MHCM_UP_KERNEL(mhcm_up_mix_m4, 4u)
MHCM_UP_KERNEL(mhcm_up_mix_gen, 0u)

// Fused HyperConn down (scale+silu) and inject (scale+sigmoid+scale) GEMV.
template <uint M>
static inline void mhcm_down_inj_body(
    device const float *hn,
    device const ushort *w_dn,
    device const ushort *w_inj,
    device float *out_inj,
    device float *out_dn,
    uint rows,
    uint k,
    uint n_dn,
    uint n_inj,
    float s1_dn,
    float s1_inj,
    float s2_inj,
    uint tg,
    uint tid,
    threadgroup float *ws) {
    uint total_n = n_dn + n_inj;
    if (tg >= total_n) return;
    bool is_inj = tg >= n_dn;
    uint col = is_inj ? (tg - n_dn) : tg;
    device const ushort *wp = (is_inj ? w_inj : w_dn) + ulong(col) * k;
    constexpr uint CAP = (M == 0u) ? MHCM_MAX_M : M;
    uint mr = (M == 0u) ? rows : M;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;

    float acc[CAP];
    #pragma unroll
    for (uint r = 0u; r < CAP; r++) acc[r] = 0.0f;

    for (uint i = tid * 8u; i < k; i += MHCM_DI_THREADS * 8u) {
        float4 w0, w1;
        mhcm_load8(wp + i, w0, w1);
        #pragma unroll
        for (uint r = 0u; r < CAP; r++) {
            if (M != 0u || r < mr) {
                device const float *xp = hn + ulong(r) * k + i;
                float4 x0 = *(device const float4 *)xp;
                float4 x1 = *(device const float4 *)(xp + 4u);
                acc[r] += dot(x0, w0) + dot(x1, w1);
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < CAP; r++) {
        if (M != 0u || r < mr) {
            float v = simd_sum(acc[r]);
            if (lane == 0u) ws[r * MHCM_DI_SIMDS + sg] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < mr) {
        uint base = tid * MHCM_DI_SIMDS;
        float sum = ws[base] + ws[base + 1u] + ws[base + 2u] + ws[base + 3u]
                  + ws[base + 4u] + ws[base + 5u] + ws[base + 6u] + ws[base + 7u];
        if (is_inj) {
            float t = sum * s1_inj;
            out_inj[ulong(tid) * n_inj + col] = (1.0f / (1.0f + exp(-t))) * s2_inj;
        } else {
            float t = sum * s1_dn;
            out_dn[ulong(tid) * n_dn + col] = t / (1.0f + exp(-t));
        }
    }
}

#define MHCM_DI_KERNEL(NAME, M)                                                               \
    kernel void NAME(                                                                         \
        device const float *hn [[buffer(0)]], device const ushort *w_dn [[buffer(1)]],        \
        device const ushort *w_inj [[buffer(2)]], device float *out_inj [[buffer(3)]],        \
        device float *out_dn [[buffer(4)]], constant uint &rows [[buffer(5)]],                \
        constant uint &k [[buffer(6)]], constant uint &n_dn [[buffer(7)]],                    \
        constant uint &n_inj [[buffer(8)]], constant float &s1_dn [[buffer(9)]],              \
        constant float &s1_inj [[buffer(10)]], constant float &s2_inj [[buffer(11)]],         \
        uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
        threadgroup float ws[(M == 0u ? MHCM_MAX_M : M) * MHCM_DI_SIMDS];                     \
        mhcm_down_inj_body<M>(                                                                \
            hn, w_dn, w_inj, out_inj, out_dn, rows, k, n_dn, n_inj,                           \
            s1_dn, s1_inj, s2_inj, tg, tid, ws);                                              \
    }

MHCM_DI_KERNEL(mhcm_down_inj_m1, 1u)
MHCM_DI_KERNEL(mhcm_down_inj_m2, 2u)
MHCM_DI_KERNEL(mhcm_down_inj_m4, 4u)
MHCM_DI_KERNEL(mhcm_down_inj_gen, 0u)
