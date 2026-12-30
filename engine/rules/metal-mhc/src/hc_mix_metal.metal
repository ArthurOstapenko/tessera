// tessera:safe_math
#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

using namespace metal;

#include <tessera/1/num>

#ifndef MHCM_THREADS
#define MHCM_THREADS 128u
#endif
constant constexpr uint MHCM_HC = 4u;
constant constexpr uint MHCM_UP_SIMDS = MHCM_THREADS >> 5u;
constant constexpr uint MHCM_DI_THREADS = 256u;
constant constexpr uint MHCM_DI_SIMDS = MHCM_DI_THREADS >> 5u;
constant constexpr uint MHCM_RM = 4u;

static inline void mhcm_load8(device const ushort *p, thread float4 &w0, thread float4 &w1) {
    ulong2 raw = *(device const ulong2 *)p;
    w0 = as_type<float4>(uint4(as_type<ushort4>(raw.x)) << 16u); w1 = as_type<float4>(uint4(as_type<ushort4>(raw.y)) << 16u);
}
template <bool Q8>
static inline void mhcm_w8(device const uchar *w, ulong row, uint k, uint i, thread float4 &w0, thread float4 &w1) {
    if constexpr (Q8) {
        device const uchar *b = w + (row * ulong(k >> 5u) + ulong(i >> 5u)) * 34ull;
        float sc = float(*(device const half *)b); uint bo = 2u + (i & 31u);
        w0 = float4(char4(*(device const packed_char4 *)(b + bo))) * sc;
        w1 = float4(char4(*(device const packed_char4 *)(b + bo + 4u))) * sc;
    } else mhcm_load8((device const ushort *)(w + (row * ulong(k) + i) * 2ull), w0, w1);
}
// Fused `mean_hc(hn * sigmoid(down @ W_up))` tiled by 4 rows.
template <uint M, bool Q8>
static inline void mhcm_up_mix_body(
    device const float *down, device const uchar *w_up, device const float *hn,
    device float *out, uint rows, uint hidden, uint k, uint2 tg, uint tid) {
    uint sg = tid >> 5u, lane = tid & 31u, col = tg.x * MHCM_UP_SIMDS + sg, r0 = tg.y * MHCM_RM;
    if (col >= hidden || r0 >= rows) return;
    constexpr uint CAP = (M == 0u) ? MHCM_RM : M;
    uint mr = (M == 0u) ? min(MHCM_RM, rows - r0) : M;
    float tot[CAP];
    #pragma unroll
    for (uint r = 0u; r < CAP; r++) tot[r] = 0.0f;
    if (k <= 256u) {
        uint off = lane * 8u; bool active = off < k; float4 x0[CAP], x1[CAP];
        #pragma unroll
        for (uint r = 0u; r < CAP; r++) {
            x0[r] = float4(0.0f); x1[r] = float4(0.0f);
            if (active && (M != 0u || r < mr)) {
                device const float *dp = down + ulong(r0 + r) * k + off;
                x0[r] = *(device const float4 *)dp; x1[r] = *(device const float4 *)(dp + 4u);
            }
        }
        #pragma unroll
        for (uint h = 0u; h < MHCM_HC; h++) {
            float4 w0 = float4(0.0f), w1 = float4(0.0f);
            if (active) mhcm_w8<Q8>(w_up, ulong(h) * hidden + col, k, off, w0, w1);
            #pragma unroll
            for (uint r = 0u; r < CAP; r++) if (M != 0u || r < mr) {
                float s = simd_sum(active ? (dot(x0[r], w0) + dot(x1[r], w1)) : 0.0f);
                if (lane == 0u) tot[r] = fma(hn[(ulong(r0 + r) * MHCM_HC + h) * hidden + col], 1.0f / (1.0f + exp(-s)), tot[r]);
            }
        }
    } else {
        #pragma unroll
        for (uint h = 0u; h < MHCM_HC; h++) {
            float acc[CAP];
            #pragma unroll
            for (uint r = 0u; r < CAP; r++) acc[r] = 0.0f;
            for (uint i = lane * 8u; i < k; i += 256u) {
                float4 w0, w1; mhcm_w8<Q8>(w_up, ulong(h) * hidden + col, k, i, w0, w1);
                #pragma unroll
                for (uint r = 0u; r < CAP; r++) if (M != 0u || r < mr) {
                    device const float *dp = down + ulong(r0 + r) * k + i;
                    acc[r] += dot(*(device const float4 *)dp, w0) + dot(*(device const float4 *)(dp + 4u), w1);
                }
            }
            #pragma unroll
            for (uint r = 0u; r < CAP; r++) if (M != 0u || r < mr) {
                float s = simd_sum(acc[r]);
                if (lane == 0u) tot[r] = fma(hn[(ulong(r0 + r) * MHCM_HC + h) * hidden + col], 1.0f / (1.0f + exp(-s)), tot[r]);
            }
        }
    }
    if (lane == 0u) for (uint r = 0u; r < CAP; r++) if (M != 0u || r < mr) out[ulong(r0 + r) * hidden + col] = tot[r] * 0.25f;
}

#define MHCM_UP_KERNEL(NAME, M, Q8) kernel void NAME(device const float *d [[buffer(0)]], \
    device const uchar *w [[buffer(1)]], device const float *h [[buffer(2)]], device float *o [[buffer(3)]], \
    constant uint &r [[buffer(4)]], constant uint &hd [[buffer(5)]], constant uint &k [[buffer(6)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    mhcm_up_mix_body<M, Q8>(d, w, h, o, r, hd, k, tg, tid); }

MHCM_UP_KERNEL(mhcm_up_mix_m1, 1u, false)
MHCM_UP_KERNEL(mhcm_up_mix_m2, 2u, false)
MHCM_UP_KERNEL(mhcm_up_mix_m4, 4u, false)
MHCM_UP_KERNEL(mhcm_up_mix_gen, 0u, false)
MHCM_UP_KERNEL(mhcm_up_q8_m1, 1u, true)
MHCM_UP_KERNEL(mhcm_up_q8_m2, 2u, true)
MHCM_UP_KERNEL(mhcm_up_q8_m4, 4u, true)
MHCM_UP_KERNEL(mhcm_up_q8_gen, 0u, true)

// Fused HyperConn down and inject GEMV.
template <uint C, uint M>
static inline void mhcm_down_inj_body(
    device const float *hn, device const uchar *w_dn, device const uchar *w_inj,
    device float *out_inj, device float *out_dn, uint rows, uint k, uint n_dn, uint n_inj,
    float s1_dn, float s1_inj, float s2_inj, uint q8_mask, uint2 tg, uint tid, threadgroup float *ws) {
    uint r0 = tg.y * MHCM_RM, c0 = tg.x * C;
    if (c0 >= n_dn + n_inj || r0 >= rows) return;
    uint sg = tid >> 5u, lane = tid & 31u;
    constexpr uint CAP = (M == 0u) ? MHCM_RM : M;
    uint mr = (M == 0u) ? min(MHCM_RM, rows - r0) : M;
    bool dn_q8 = (q8_mask & 1u) != 0u, inj_q8 = (q8_mask & 2u) != 0u;
    float acc[C][CAP];
    #pragma unroll
    for (uint c = 0u; c < C; c++) for (uint r = 0u; r < CAP; r++) acc[c][r] = 0.0f;
    for (uint i = tid * 8u; i < k; i += MHCM_DI_THREADS * 8u) {
        float4 w0[C], w1[C];
        #pragma unroll
        for (uint c = 0u; c < C; c++) {
            uint gc = c0 + c;
            if (gc < n_dn + n_inj) {
                bool inj = gc >= n_dn, q8 = inj ? inj_q8 : dn_q8;
                device const uchar *w = inj ? w_inj : w_dn;
                ulong col = inj ? ulong(gc - n_dn) : ulong(gc);
                if (q8) mhcm_w8<true>(w, col, k, i, w0[c], w1[c]); else mhcm_w8<false>(w, col, k, i, w0[c], w1[c]);
            } else { w0[c] = float4(0.0f); w1[c] = float4(0.0f); }
        }
        #pragma unroll
        for (uint r = 0u; r < CAP; r++) if (M != 0u || r < mr) {
            device const float *xp = hn + ulong(r0 + r) * k + i;
            float4 x0 = *(device const float4 *)xp, x1 = *(device const float4 *)(xp + 4u);
            #pragma unroll
            for (uint c = 0u; c < C; c++) acc[c][r] += dot(x0, w0[c]) + dot(x1, w1[c]);
        }
    }
    #pragma unroll
    for (uint c = 0u; c < C; c++) for (uint r = 0u; r < CAP; r++) if (M != 0u || r < mr) {
        float v = simd_sum(acc[c][r]); if (lane == 0u) ws[(c * CAP + r) * MHCM_DI_SIMDS + sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < C * CAP) {
        uint ci = tid / CAP, rr = tid - ci * CAP, gc = c0 + ci;
        if ((M != 0u || rr < mr) && gc < n_dn + n_inj) {
            uint b = tid * MHCM_DI_SIMDS;
            float sum = ws[b] + ws[b + 1u] + ws[b + 2u] + ws[b + 3u] + ws[b + 4u] + ws[b + 5u] + ws[b + 6u] + ws[b + 7u];
            ulong row = ulong(r0 + rr);
            if (gc >= n_dn) out_inj[row * n_inj + (gc - n_dn)] = (1.0f / (1.0f + exp(-(sum * s1_inj)))) * s2_inj;
            else { float t = sum * s1_dn; out_dn[row * n_dn + gc] = t / (1.0f + exp(-t)); }
        }
    }
}

#define MHCM_DI_KERNEL(NAME, C, M) kernel void NAME(device const float *hn [[buffer(0)]], \
    device const uchar *wd [[buffer(1)]], device const uchar *wi [[buffer(2)]], device float *oi [[buffer(3)]], \
    device float *od [[buffer(4)]], constant uint &r [[buffer(5)]], constant uint &k [[buffer(6)]], \
    constant uint &nd [[buffer(7)]], constant uint &ni [[buffer(8)]], constant float &sd [[buffer(9)]], \
    constant float &si [[buffer(10)]], constant float &s2 [[buffer(11)]], constant uint &qm [[buffer(12)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float ws[C * (M == 0u ? MHCM_RM : M) * MHCM_DI_SIMDS]; \
    mhcm_down_inj_body<C, M>(hn, wd, wi, oi, od, r, k, nd, ni, sd, si, s2, qm, tg, tid, ws); }

MHCM_DI_KERNEL(mhcm_down_inj_m1, 1u, 1u)
MHCM_DI_KERNEL(mhcm_down_inj_m2, 1u, 2u)
MHCM_DI_KERNEL(mhcm_down_inj_m4, 1u, 4u)
MHCM_DI_KERNEL(mhcm_down_inj_gen, 1u, 0u)
MHCM_DI_KERNEL(mhcm_down_inj_2c4, 2u, 0u)

static inline ushort mhc_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    return ushort((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

static inline float mhc_load1(device const uchar *p, ulong off, uint bf16) {
    return bf16 ? as_type<float>(uint(*(device const ushort *)(p + (off << 1u))) << 16u)
                : *(device const float *)(p + (off << 2u));
}

static inline void mhc_store1(device uchar *p, ulong off, float v, uint bf16) {
    if (bf16) *(device ushort *)(p + (off << 1u)) = mhc_f32_to_bf16(v);
    else *(device float *)(p + (off << 2u)) = v;
}

static inline float4 mhc_load4(device const uchar *p, ulong off, uint bf16) {
    return bf16 ? as_type<float4>(uint4(*(device const ushort4 *)(p + (off << 1u))) << 16u)
                : *(device const float4 *)(p + (off << 2u));
}

static inline void mhc_load8(device const uchar *p, ulong off, uint bf16, thread float4 &v0, thread float4 &v1) {
    if (bf16) {
        mhcm_load8((device const ushort *)(p + (off << 1u)), v0, v1);
    } else {
        device const float *fp = (device const float *)(p + (off << 2u));
        v0 = *(device const float4 *)fp;
        v1 = *(device const float4 *)(fp + 4u);
    }
}

// Single-pass RMSNorm, 24-column bf16 projection, scale, and bias.
kernel void metal_mhc_rms_proj(
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device const uchar *scale [[buffer(2)]], device const uchar *base [[buffer(3)]],
    device uchar *out [[buffer(4)]], constant uint &rows [[buffer(5)]],
    constant uint &k [[buffer(6)]], constant float &eps [[buffer(7)]],
    constant uint &bf16_mask [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint col = tg.x, row = tg.y;
    if (col >= 24u || row >= rows) return;
    uint sg = tid >> 5u, lane = tid & 31u;
    uint x_bf16 = (bf16_mask >> 0u) & 1u, w_bf16 = (bf16_mask >> 4u) & 1u;
    ulong w_base = ulong(col) * ulong(k), x_base = ulong(row) * ulong(k);
    float dot_acc = 0.0f, sq_acc = 0.0f;
    for (uint i = tid * 8u; i < k; i += MHCM_DI_THREADS * 8u) {
        float4 w0, w1, x0, x1;
        mhc_load8(w, w_base + ulong(i), w_bf16, w0, w1);
        mhc_load8(x, x_base + ulong(i), x_bf16, x0, x1);
        dot_acc += dot(x0, w0) + dot(x1, w1);
        sq_acc += dot(x0, x0) + dot(x1, x1);
    }
    float ds = simd_sum(dot_acc), ss = simd_sum(sq_acc);
    threadgroup float ws_dot[MHCM_DI_SIMDS], ws_sq[MHCM_DI_SIMDS];
    if (lane == 0u) { ws_dot[sg] = ds; ws_sq[sg] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float d_tot = 0.0f, s_tot = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < MHCM_DI_SIMDS; i++) { d_tot += ws_dot[i]; s_tot += ws_sq[i]; }
        float inv_rms = rsqrt(s_tot / float(k) + eps);
        uint si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
        float sv = mhc_load1(scale, ulong(si), (bf16_mask >> 1u) & 1u);
        float bv = mhc_load1(base, ulong(col), (bf16_mask >> 2u) & 1u);
        mhc_store1(out, ulong(row) * 24ul + ulong(col), fma(d_tot * inv_rms, sv, bv), (bf16_mask >> 3u) & 1u);
    }
}

static inline void mhc_load_sb3(
    device const uchar *scale, device const uchar *base, uint c0, uint bf16_mask,
    thread float &sv0, thread float &sv1, thread float &sv2,
    thread float &bv0, thread float &bv1, thread float &bv2
) {
    uint s_bf16 = (bf16_mask >> 1u) & 1u, b_bf16 = (bf16_mask >> 2u) & 1u;
    sv0 = mhc_load1(scale, ulong((c0 < 4u) ? 0u : ((c0 < 8u) ? 1u : 2u)), s_bf16);
    sv1 = mhc_load1(scale, ulong((c0 + 1u < 4u) ? 0u : ((c0 + 1u < 8u) ? 1u : 2u)), s_bf16);
    sv2 = mhc_load1(scale, ulong((c0 + 2u < 4u) ? 0u : ((c0 + 2u < 8u) ? 1u : 2u)), s_bf16);
    bv0 = mhc_load1(base, ulong(c0), b_bf16);
    bv1 = mhc_load1(base, ulong(c0 + 1u), b_bf16);
    bv2 = mhc_load1(base, ulong(c0 + 2u), b_bf16);
}

// Row-tiled RMSNorm + 24-col projection + scale/bias.
template <uint RM, bool FULL = false>
static inline void metal_mhc_rms_wide_body(
    device const uchar *x, device const uchar *w, device const uchar *scale,
    device const uchar *base, device uchar *out, uint rows, uint k, float eps,
    uint bf16_mask, uint2 tg, uint tid
) {
    uint half_idx = FULL ? 0u : tg.x, row0 = tg.y * RM;
    if ((!FULL && half_idx >= 2u) || row0 >= rows) return;
    uint sg = tid >> 5u, lane = tid & 31u, c0 = half_idx * 12u + sg * 3u;
    uint x_bf16 = (bf16_mask >> 0u) & 1u, w_bf16 = (bf16_mask >> 4u) & 1u;
    ulong w_base = ulong(c0) * ulong(k);
    uint nr = min(RM, rows - row0);

    float d0[RM], d1[RM], d2[RM], sq[RM];
    #pragma unroll
    for (uint r = 0u; r < RM; r++) {
        d0[r] = 0.0f; d1[r] = 0.0f; d2[r] = 0.0f; sq[r] = 0.0f;
    }

    for (uint i = lane * 8u; i < k; i += 256u) {
        float4 wa0, wa1, wb0, wb1, wc0, wc1;
        mhc_load8(w, w_base + ulong(i), w_bf16, wa0, wa1);
        mhc_load8(w, w_base + ulong(k) + ulong(i), w_bf16, wb0, wb1);
        mhc_load8(w, w_base + 2ul * ulong(k) + ulong(i), w_bf16, wc0, wc1);
        #pragma unroll
        for (uint r = 0u; r < RM; r++) {
            if (RM == 1u || r < nr) {
                float4 x0, x1;
                mhc_load8(x, ulong(row0 + r) * ulong(k) + ulong(i), x_bf16, x0, x1);
                sq[r] += dot(x0, x0) + dot(x1, x1);
                d0[r] += dot(x0, wa0) + dot(x1, wa1);
                d1[r] += dot(x0, wb0) + dot(x1, wb1);
                d2[r] += dot(x0, wc0) + dot(x1, wc1);
            }
        }
    }

    float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f, bv0 = 0.0f, bv1 = 0.0f, bv2 = 0.0f;
    if (lane == 0u) mhc_load_sb3(scale, base, c0, bf16_mask, sv0, sv1, sv2, bv0, bv1, bv2);
    uint o_bf16 = (bf16_mask >> 3u) & 1u;
    #pragma unroll
    for (uint r = 0u; r < RM; r++) {
        if (RM == 1u || r < nr) {
            float inv_rms = rsqrt(simd_sum(sq[r]) / float(k) + eps);
            float s0 = simd_sum(d0[r]), s1 = simd_sum(d1[r]), s2 = simd_sum(d2[r]);
            if (lane == 0u) {
                ulong ob = ulong(row0 + r) * 24ul + ulong(c0);
                mhc_store1(out, ob + 0ul, fma(s0 * inv_rms, sv0, bv0), o_bf16);
                mhc_store1(out, ob + 1ul, fma(s1 * inv_rms, sv1, bv1), o_bf16);
                mhc_store1(out, ob + 2ul, fma(s2 * inv_rms, sv2, bv2), o_bf16);
            }
        }
    }
}

// Single-pass float4-staged row-tiled RMSNorm and 24-col projection.
template <uint RM>
static inline void metal_mhc_rms_wide_sp_body(
    device const uchar *x, device const uchar *w, device const uchar *scale,
    device const uchar *base, device uchar *out, uint rows, uint k, float eps,
    uint bf16_mask, uint2 tg, uint tid,
    threadgroup float4 sm_x[RM][64], threadgroup float *sm_sq
) {
    uint row0 = tg.y * RM;
    if (row0 >= rows) return;
    uint sg = tid >> 5u, lane = tid & 31u, c0 = sg * 3u, nr = min(RM, rows - row0);
    uint x_bf16 = (bf16_mask >> 0u) & 1u, w_bf16 = (bf16_mask >> 4u) & 1u;
    float d0[RM], d1[RM], d2[RM], sq = 0.0f;
    #pragma unroll
    for (uint r = 0u; r < RM; r++) { d0[r] = 0.0f; d1[r] = 0.0f; d2[r] = 0.0f; }

    for (uint k0 = 0u; k0 < k; k0 += 256u) {
        uint i = k0 + lane * 8u, rd = lane * 2u;
        if constexpr (RM == 8u) {
            float4 lx0 = float4(0.0f), lx1 = float4(0.0f);
            if (sg < nr && i < k) {
                mhc_load8(x, ulong(row0 + sg) * ulong(k) + ulong(i), x_bf16, lx0, lx1);
                sq += dot(lx0, lx0) + dot(lx1, lx1);
            }
            sm_x[sg][rd] = lx0;
            sm_x[sg][rd + 1u] = lx1;
        } else {
            uint lr = sg >> 1u, sm_wr = (sg & 1u) * 32u + lane, x_i = k0 + sm_wr * 4u;
            float4 lx = (lr < nr && x_i < k)
                ? mhc_load4(x, ulong(row0 + lr) * ulong(k) + ulong(x_i), x_bf16)
                : float4(0.0f);
            sq += dot(lx, lx);
            sm_x[lr][sm_wr] = lx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 wa0 = float4(0.0f), wa1 = float4(0.0f), wb0 = float4(0.0f), wb1 = float4(0.0f), wc0 = float4(0.0f), wc1 = float4(0.0f);
        if (i < k) {
            ulong wb = ulong(c0) * ulong(k) + ulong(i);
            mhc_load8(w, wb, w_bf16, wa0, wa1);
            mhc_load8(w, wb + ulong(k), w_bf16, wb0, wb1);
            mhc_load8(w, wb + 2ul * ulong(k), w_bf16, wc0, wc1);
        }
        #pragma unroll
        for (uint r = 0u; r < RM; r++) {
            float4 x0 = sm_x[r][rd], x1 = sm_x[r][rd + 1u];
            d0[r] += dot(x0, wa0) + dot(x1, wa1);
            d1[r] += dot(x0, wb0) + dot(x1, wb1);
            d2[r] += dot(x0, wc0) + dot(x1, wc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float ss = simd_sum(sq);
    if (lane == 0u) sm_sq[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f, bv0 = 0.0f, bv1 = 0.0f, bv2 = 0.0f;
    if (lane == 0u) mhc_load_sb3(scale, base, c0, bf16_mask, sv0, sv1, sv2, bv0, bv1, bv2);
    uint o_bf16 = (bf16_mask >> 3u) & 1u;
    #pragma unroll
    for (uint r = 0u; r < RM; r++) {
        if (r < nr) {
            float s0 = simd_sum(d0[r]), s1 = simd_sum(d1[r]), s2 = simd_sum(d2[r]);
            if (lane == 0u) {
                float sq_tot = (RM == 8u) ? sm_sq[r] : (sm_sq[r * 2u] + sm_sq[r * 2u + 1u]);
                float inv_rms = rsqrt(sq_tot / float(k) + eps);
                ulong ob = ulong(row0 + r) * 24ul + ulong(c0);
                mhc_store1(out, ob + 0ul, fma(s0 * inv_rms, sv0, bv0), o_bf16);
                mhc_store1(out, ob + 1ul, fma(s1 * inv_rms, sv1, bv1), o_bf16);
                mhc_store1(out, ob + 2ul, fma(s2 * inv_rms, sv2, bv2), o_bf16);
            }
        }
    }
}

// Coalesced row-and-column tiled RMSNorm + 24-col projection.
template <uint RM, uint NC, uint NT, bool X_BF, bool W_BF>
static inline void mhcm_rms_tile_loop(
    device const uchar *x, device const uchar *w, uint c0, uint row0, uint nr,
    uint k, uint tid, thread float (&d)[NC][RM], thread float (&sq)[RM]
) {
    for (uint i = tid * 8u; i < k; i += NT * 8u) {
        float4 w0[NC], w1[NC];
        #pragma unroll
        for (uint c = 0u; c < NC; c++)
            mhc_load8(w, ulong(c0 + c) * ulong(k) + ulong(i), uint(W_BF), w0[c], w1[c]);
        #pragma unroll
        for (uint r = 0u; r < RM; r++) {
            if (r < nr) {
                float4 x0, x1;
                mhc_load8(x, ulong(row0 + r) * ulong(k) + ulong(i), uint(X_BF), x0, x1);
                sq[r] += dot(x0, x0) + dot(x1, x1);
                #pragma unroll
                for (uint c = 0u; c < NC; c++)
                    d[c][r] += dot(x0, w0[c]) + dot(x1, w1[c]);
            }
        }
    }
}

template <uint RM, uint NC, uint NT>
static inline void mhcm_rms_tile_body(
    device const uchar *x, device const uchar *w, device const uchar *scale,
    device const uchar *base, device uchar *out, uint rows, uint k, float eps,
    uint bf16_mask, uint2 tg, uint tid, threadgroup float *ws
) {
    constexpr uint NSG = NT >> 5u;
    uint c0 = tg.x * NC, row0 = tg.y * RM;
    if (c0 >= 24u || row0 >= rows) return;
    uint sg = tid >> 5u, lane = tid & 31u, nr = min(RM, rows - row0);
    float d[NC][RM], sq[RM];
    #pragma unroll
    for (uint r = 0u; r < RM; r++) {
        sq[r] = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < NC; c++) d[c][r] = 0.0f;
    }
    uint fmt = (bf16_mask & 1u) | (((bf16_mask >> 4u) & 1u) << 1u);
    if (fmt == 0u) mhcm_rms_tile_loop<RM, NC, NT, false, false>(x, w, c0, row0, nr, k, tid, d, sq);
    else if (fmt == 2u) mhcm_rms_tile_loop<RM, NC, NT, false, true>(x, w, c0, row0, nr, k, tid, d, sq);
    else if (fmt == 1u) mhcm_rms_tile_loop<RM, NC, NT, true, false>(x, w, c0, row0, nr, k, tid, d, sq);
    else mhcm_rms_tile_loop<RM, NC, NT, true, true>(x, w, c0, row0, nr, k, tid, d, sq);
    #pragma unroll
    for (uint r = 0u; r < RM; r++) {
        float ss = simd_sum(sq[r]);
        if (lane == 0u) ws[r * NSG + sg] = ss;
        #pragma unroll
        for (uint c = 0u; c < NC; c++) {
            float ds = simd_sum(d[c][r]);
            if (lane == 0u) ws[((c + 1u) * RM + r) * NSG + sg] = ds;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RM * NC) {
        uint c = tid / RM, r = tid - c * RM;
        if (r < nr) {
            float s_tot = 0.0f, d_tot = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < NSG; s++) {
                s_tot += ws[r * NSG + s];
                d_tot += ws[((c + 1u) * RM + r) * NSG + s];
            }
            float inv_rms = rsqrt(s_tot / float(k) + eps);
            uint col = c0 + c, si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
            float sv = mhc_load1(scale, ulong(si), (bf16_mask >> 1u) & 1u);
            float bv = mhc_load1(base, ulong(col), (bf16_mask >> 2u) & 1u);
            mhc_store1(out, ulong(row0 + r) * 24ul + ulong(col),
                       fma(d_tot * inv_rms, sv, bv), (bf16_mask >> 3u) & 1u);
        }
    }
}

#define MHCM_RMS_WIDE_ARGS                                                                    \
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],                 \
    device const uchar *scale [[buffer(2)]], device const uchar *base [[buffer(3)]],          \
    device uchar *out [[buffer(4)]], constant uint &rows [[buffer(5)]],                       \
    constant uint &k [[buffer(6)]], constant float &eps [[buffer(7)]],                        \
    constant uint &bf16_mask [[buffer(8)]],                                                   \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
#define MHCM_RMS_WIDE_KERNEL(NAME, RM, FULL) \
    kernel void NAME(MHCM_RMS_WIDE_ARGS) { metal_mhc_rms_wide_body<RM, FULL>(x, w, scale, base, out, rows, k, eps, bf16_mask, tg, tid); }
#define MHCM_RMS_WIDE_SP_KERNEL(NAME, RM) \
    kernel void NAME(MHCM_RMS_WIDE_ARGS) { threadgroup float4 sm_x[RM][64]; threadgroup float sm_sq[8]; metal_mhc_rms_wide_sp_body<RM>(x, w, scale, base, out, rows, k, eps, bf16_mask, tg, tid, sm_x, sm_sq); }
#define MHCM_RMS_TILE_KERNEL(NAME, RM, NC, NT) \
    kernel void NAME(MHCM_RMS_WIDE_ARGS) { threadgroup float ws[((NC) + 1u) * (RM) * ((NT) >> 5u)]; mhcm_rms_tile_body<RM, NC, NT>(x, w, scale, base, out, rows, k, eps, bf16_mask, tg, tid, ws); }

MHCM_RMS_TILE_KERNEL(metal_mhc_rms_t2x1, 2u, 1u, 256u)
MHCM_RMS_TILE_KERNEL(metal_mhc_rms_t4x1, 4u, 1u, 256u)
MHCM_RMS_TILE_KERNEL(metal_mhc_rms_wide, 2u, 3u, 256u)
MHCM_RMS_TILE_KERNEL(metal_mhc_rms_t4x3, 4u, 3u, 256u)
MHCM_RMS_TILE_KERNEL(metal_mhc_rms_t8x2, 8u, 2u, 256u)
MHCM_RMS_WIDE_KERNEL(metal_mhc_rms_wide4, 4u, false)
MHCM_RMS_WIDE_KERNEL(metal_mhc_rms_wide_1p2, 2u, true)
MHCM_RMS_WIDE_SP_KERNEL(metal_mhc_rms_wide_sp4, 4u)
MHCM_RMS_WIDE_SP_KERNEL(metal_mhc_rms_wide_sp8, 8u)

#if __METAL_VERSION__ >= 400
kernel void mhcm_cast_bf16(
    device const float *x [[buffer(0)]], device bfloat *y [[buffer(1)]], constant uint &total [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    for (uint p = 0u; p < 4u; ++p) {
        ulong i = (ulong(tg) * 1024ul + ulong(p) * 256ul + tid) * 4ul;
        if (i + 4ul <= total) *(device bfloat4 *)(y + i) = bfloat4(*(device const float4 *)(x + i));
        else for (ulong j = i; j < total; ++j) y[j] = bfloat(x[j]);
    }
}

kernel void mhcm_deq_q8_bf16(
    device const uchar *w [[buffer(0)]], device bfloat4 *out [[buffer(1)]], constant uint &blocks [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    for (uint p = 0u; p < 16u; ++p) {
        ulong gid = ulong(tg) * 4096ul + ulong(p) * 256ul + tid, blk = gid >> 3u;
        if (blk >= blocks) return;
        device const uchar *b = w + blk * 34ull;
        float sc = float(*(device const half *)b);
        out[gid] = bfloat4(float4(char4(*(device const packed_char4 *)(b + 2u + (uint(gid) & 7u) * 4u))) * sc);
    }
}

template <uint BM, uint BN, bool FULL, typename Ta, typename Tb, typename Tc, typename Op>
static inline void mhcm_nax_tile(
    thread Op &op, Ta ta, device const bfloat *w, device const float *hn, Tc tc,
    uint row0, uint col0, uint rem_m, uint rem_n, uint hidden, uint k) {
    auto tot = op.template get_destination_cooperative_tensor<Ta, Tb, float>();
    auto acc = op.template get_destination_cooperative_tensor<Ta, Tb, float>();
    auto ht = op.template get_destination_cooperative_tensor<Ta, Tb, float>();
    #pragma unroll
    for (uint h = 0u; h < MHCM_HC; ++h) {
        device const bfloat *wp = w + (ulong(h) * hidden + col0) * k;
        device const float *hp = hn + (ulong(row0) * MHCM_HC + h) * hidden + col0;
        if constexpr (FULL) {
            Tb tb((device bfloat *)wp, extents<int32_t, dynamic_extent, int(BN)>(int(k)), array<int32_t, 2>({1, int(k)}));
            Tc th((device float *)hp, extents<int32_t, int(BN), int(BM)>(), array<int32_t, 2>({1, int(MHCM_HC * hidden)}));
            op.run(ta, tb, acc); ht.load(th);
        } else {
            Tb tb((device bfloat *)wp, dextents<int32_t, 2>(int(k), int(rem_n)), array<int32_t, 2>({1, int(k)}));
            Tc th((device float *)hp, dextents<int32_t, 2>(int(rem_n), int(rem_m)), array<int32_t, 2>({1, int(MHCM_HC * hidden)}));
            op.run(ta, tb, acc); ht.load(th);
        }
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
            float v = ht[i] / (1.0f + exp(-acc[i]));
            tot[i] = (h == 0u) ? v : (tot[i] + v);
        }
    }
    #pragma unroll
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) if (tot.is_valid_element(i)) tot[i] *= 0.25f;
    tot.store(tc);
}

template <typename XType, uint BM, uint BN, uint NSG, uint BAND>
static inline void mhcm_up_nax_body(
    device const XType *down, device const bfloat *w, device const float *hn,
    device float *out, uint rows, uint hidden, uint k, uint tg) {
    uint gm = (rows + BM - 1u) / BM, gn = (hidden + BN - 1u) / BN, band = min(BAND, gm);
    uint bs = band * gn, bid = tg / bs, rem = tg - bid * bs, rb = min(band, gm - bid * band), ct = rem / rb;
    uint row0 = (bid * band + rem - ct * rb) * BM, col0 = ct * BN;
    constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    if (row0 + BM <= rows && col0 + BN <= hidden) {
        using Ta = tensor<device XType, extents<int32_t, dynamic_extent, int(BM)>, tensor_inline>;
        using Tb = tensor<device bfloat, extents<int32_t, dynamic_extent, int(BN)>, tensor_inline>;
        using Tc = tensor<device float, extents<int32_t, int(BN), int(BM)>, tensor_inline>;
        mhcm_nax_tile<BM, BN, true, Ta, Tb, Tc>(op,
            Ta((device XType *)(down + ulong(row0) * k), extents<int32_t, dynamic_extent, int(BM)>(int(k)), array<int32_t, 2>({1, int(k)})),
            w, hn, Tc(out + ulong(row0) * hidden + col0, extents<int32_t, int(BN), int(BM)>(), array<int32_t, 2>({1, int(hidden)})),
            row0, col0, BM, BN, hidden, k);
        return;
    }
    uint rem_m = min(BM, rows - row0), rem_n = min(BN, hidden - col0);
    using Da = tensor<device XType, dextents<int32_t, 2>, tensor_inline>;
    using Db = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    using Dc = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
    mhcm_nax_tile<BM, BN, false, Da, Db, Dc>(op,
        Da((device XType *)(down + ulong(row0) * k), dextents<int32_t, 2>(int(k), int(rem_m)), array<int32_t, 2>({1, int(k)})),
        w, hn, Dc(out + ulong(row0) * hidden + col0, dextents<int32_t, 2>(int(rem_n), int(rem_m)), array<int32_t, 2>({1, int(hidden)})),
        row0, col0, rem_m, rem_n, hidden, k);
}

#define MHCM_NAX_KERNEL(NAME, XT, BM, BN, NSG, BAND) kernel void NAME(device const XT *d [[buffer(0)]], \
    device const bfloat *w [[buffer(1)]], device const float *h [[buffer(2)]], device float *o [[buffer(3)]], \
    constant uint &r [[buffer(4)]], constant uint &hd [[buffer(5)]], constant uint &k [[buffer(6)]], \
    uint tg [[threadgroup_position_in_grid]]) { mhcm_up_nax_body<XT, BM, BN, NSG, BAND>(d, w, h, o, r, hd, k, tg); }
MHCM_NAX_KERNEL(mhcm_up_nax_16x64, float, 16u, 64u, 2u, 1u)
MHCM_NAX_KERNEL(mhcm_up_nax_64x64, bfloat, 64u, 64u, 8u, 8u)

template <typename Acc>
static inline void mhcm_zero_acc(thread Acc &acc) {
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
}

// Stores scaled and biased NAX RMS projection accumulators.
template <typename Acc>
static inline void mhcm_nax_rms_store(
    thread Acc &acc, threadgroup const float *s_ir,
    device const uchar *scale, device const uchar *base, device uchar *out,
    uint row0, uint rows, uint bm) {
    uint sc_bf = (bm >> 1u) & 1u, bs_bf = (bm >> 2u) & 1u, out_bf = (bm >> 3u) & 1u;
    float sc0 = mhc_load1(scale, 0ul, sc_bf);
    float sc1 = mhc_load1(scale, 1ul, sc_bf);
    float sc2 = mhc_load1(scale, 2ul, sc_bf);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto at = acc.get_multidimensional_index(i);
        uint col = uint(at[0]), row = uint(at[1]);
        if (col < 24u && row0 + row < rows) {
            float sv = (col < 4u) ? sc0 : ((col < 8u) ? sc1 : sc2);
            float bv = mhc_load1(base, ulong(col), bs_bf);
            mhc_store1(out, ulong(row0 + row) * 24ul + col,
                       fma(acc[i] * s_ir[row], sv, bv), out_bf);
        }
    }
}

// Metal 4 NAX RMSNorm and 24-col bf16 projection.
kernel void metal_mhc_rms_nax(MHCM_RMS_WIDE_ARGS) {
    device const bfloat *wb = (device const bfloat *)w;
    uint row0 = tg.y * 32u;
    if (row0 >= rows) return;
    uint xb = bf16_mask & 1u;
    uint lr = tid >> 3u, lc = (tid & 7u) * 8u;
    uint r_a = row0 + lr, r_b = row0 + lr + 16u;
    bool ok_a = r_a < rows, ok_b = r_b < rows;
    ulong off_a = ulong(r_a) * k, off_b = ulong(r_b) * k;

    threadgroup bfloat xs[2][32u * 72u];
    threadgroup float s_ir[32u];

    using TgA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>;
    using DevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<TgA, DevB, float>();
    mhcm_zero_acc(acc);

    float sq_a = 0.0f, sq_b = 0.0f;
    uint step = 0u;
    for (uint k0 = 0u; k0 < k; k0 += 64u, ++step) {
        threadgroup bfloat *xb_s = xs[step & 1u];
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        if (ok_a) {
            mhc_load8(x, off_a + k0 + lc, xb, a0, a1);
            sq_a += dot(a0, a0) + dot(a1, a1);
        }
        *(threadgroup bfloat4 *)(xb_s + lr * 72u + lc) = bfloat4(a0);
        *(threadgroup bfloat4 *)(xb_s + lr * 72u + lc + 4u) = bfloat4(a1);

        float4 b0 = float4(0.0f), b1 = float4(0.0f);
        if (ok_b) {
            mhc_load8(x, off_b + k0 + lc, xb, b0, b1);
            sq_b += dot(b0, b0) + dot(b1, b1);
        }
        *(threadgroup bfloat4 *)(xb_s + (lr + 16u) * 72u + lc) = bfloat4(b0);
        *(threadgroup bfloat4 *)(xb_s + (lr + 16u) * 72u + lc + 4u) = bfloat4(b1);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        TgA ta(xb_s, extents<int32_t, 64, 32>(), array<int32_t, 2>({1, 72}));
        DevB tb((device bfloat *)(wb + k0), dextents<int32_t, 2>(64, 24),
                array<int32_t, 2>({1, int(k)}));
        op.run(ta, tb, acc);
    }

    sq_a += simd_shuffle_xor(sq_a, 1u);
    sq_a += simd_shuffle_xor(sq_a, 2u);
    sq_a += simd_shuffle_xor(sq_a, 4u);
    sq_b += simd_shuffle_xor(sq_b, 1u);
    sq_b += simd_shuffle_xor(sq_b, 2u);
    sq_b += simd_shuffle_xor(sq_b, 4u);
    if ((tid & 7u) == 0u) {
        s_ir[lr] = rsqrt(sq_a / float(k) + eps);
        s_ir[lr + 16u] = rsqrt(sq_b / float(k) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mhcm_nax_rms_store(acc, s_ir, scale, base, out, row0, rows, bf16_mask);
}

// Metal 4 NAX RMSNorm and 24-col f32 projection.
kernel void mhcm_rms_nax_f32w(MHCM_RMS_WIDE_ARGS) {
    device const float *wf = (device const float *)w;
    uint row0 = tg.y * 16u;
    if (row0 >= rows) return;
    uint xb = bf16_mask & 1u;
    uint lr = tid >> 3u, lc = (tid & 7u) * 8u, wr0 = tid >> 4u, wc = (tid & 15u) * 4u;
    uint r_a = row0 + lr;
    bool ok_a = r_a < rows;
    ulong off_a = ulong(r_a) * k, k8 = ulong(k) * 8ul;
    ulong w_off0 = ulong(wr0) * k + wc, w_off1 = w_off0 + k8, w_off2 = w_off1 + k8;

    constexpr uint XS = 136u, WS = 136u;
    threadgroup bfloat xs[2][16u * XS];
    threadgroup bfloat ws[2][24u * WS];
    threadgroup float s_ir[16u];

    using TgA = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>;
    using TgB = tensor<threadgroup bfloat, extents<int32_t, 128, 24>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<TgA, TgB, float>();
    mhcm_zero_acc(acc);

    float sq_a = 0.0f;
    {
        bool hi = 64u < k;
        float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
        if (ok_a) {
            mhc_load8(x, off_a + lc, xb, a0, a1);
            sq_a += dot(a0, a0) + dot(a1, a1);
            if (hi) { mhc_load8(x, off_a + 64u + lc, xb, a2, a3); sq_a += dot(a2, a2) + dot(a3, a3); }
        }
        float4 fw0 = *(device const float4 *)(wf + w_off0);
        float4 fw1 = *(device const float4 *)(wf + w_off1);
        float4 fw2 = *(device const float4 *)(wf + w_off2);
        float4 fw3 = hi ? *(device const float4 *)(wf + 64u + w_off0) : float4(0.0f);
        float4 fw4 = hi ? *(device const float4 *)(wf + 64u + w_off1) : float4(0.0f);
        float4 fw5 = hi ? *(device const float4 *)(wf + 64u + w_off2) : float4(0.0f);
        *(threadgroup bfloat4 *)(xs[0] + lr * XS + lc) = bfloat4(a0);
        *(threadgroup bfloat4 *)(xs[0] + lr * XS + lc + 4u) = bfloat4(a1);
        *(threadgroup bfloat4 *)(xs[0] + lr * XS + lc + 64u) = bfloat4(a2);
        *(threadgroup bfloat4 *)(xs[0] + lr * XS + lc + 68u) = bfloat4(a3);
        *(threadgroup bfloat4 *)(ws[0] + wr0 * WS + wc) = bfloat4(fw0);
        *(threadgroup bfloat4 *)(ws[0] + (wr0 + 8u) * WS + wc) = bfloat4(fw1);
        *(threadgroup bfloat4 *)(ws[0] + (wr0 + 16u) * WS + wc) = bfloat4(fw2);
        *(threadgroup bfloat4 *)(ws[0] + wr0 * WS + wc + 64u) = bfloat4(fw3);
        *(threadgroup bfloat4 *)(ws[0] + (wr0 + 8u) * WS + wc + 64u) = bfloat4(fw4);
        *(threadgroup bfloat4 *)(ws[0] + (wr0 + 16u) * WS + wc + 64u) = bfloat4(fw5);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint step = 0u;
    for (uint k0 = 0u; k0 < k; k0 += 128u, ++step) {
        uint cur = step & 1u, nxt = cur ^ 1u;
        bool more = (k0 + 128u) < k;
        float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
        float4 fw0 = float4(0.0f), fw1 = float4(0.0f), fw2 = float4(0.0f);
        float4 fw3 = float4(0.0f), fw4 = float4(0.0f), fw5 = float4(0.0f);
        if (more) {
            uint kn = k0 + 128u;
            bool hi = (kn + 64u) < k;
            if (ok_a) {
                mhc_load8(x, off_a + kn + lc, xb, a0, a1);
                if (hi) mhc_load8(x, off_a + kn + 64u + lc, xb, a2, a3);
            }
            device const float *wp = wf + kn;
            fw0 = *(device const float4 *)(wp + w_off0);
            fw1 = *(device const float4 *)(wp + w_off1);
            fw2 = *(device const float4 *)(wp + w_off2);
            if (hi) {
                fw3 = *(device const float4 *)(wp + 64u + w_off0);
                fw4 = *(device const float4 *)(wp + 64u + w_off1);
                fw5 = *(device const float4 *)(wp + 64u + w_off2);
            }
        }
        TgA ta(xs[cur], extents<int32_t, 128, 16>(), array<int32_t, 2>({1, int(XS)}));
        TgB tb(ws[cur], extents<int32_t, 128, 24>(), array<int32_t, 2>({1, int(WS)}));
        op.run(ta, tb, acc);
        if (more) {
            sq_a += dot(a0, a0) + dot(a1, a1) + dot(a2, a2) + dot(a3, a3);
            threadgroup bfloat *xb_n = xs[nxt];
            threadgroup bfloat *wb_n = ws[nxt];
            *(threadgroup bfloat4 *)(xb_n + lr * XS + lc) = bfloat4(a0);
            *(threadgroup bfloat4 *)(xb_n + lr * XS + lc + 4u) = bfloat4(a1);
            *(threadgroup bfloat4 *)(xb_n + lr * XS + lc + 64u) = bfloat4(a2);
            *(threadgroup bfloat4 *)(xb_n + lr * XS + lc + 68u) = bfloat4(a3);
            *(threadgroup bfloat4 *)(wb_n + wr0 * WS + wc) = bfloat4(fw0);
            *(threadgroup bfloat4 *)(wb_n + (wr0 + 8u) * WS + wc) = bfloat4(fw1);
            *(threadgroup bfloat4 *)(wb_n + (wr0 + 16u) * WS + wc) = bfloat4(fw2);
            *(threadgroup bfloat4 *)(wb_n + wr0 * WS + wc + 64u) = bfloat4(fw3);
            *(threadgroup bfloat4 *)(wb_n + (wr0 + 8u) * WS + wc + 64u) = bfloat4(fw4);
            *(threadgroup bfloat4 *)(wb_n + (wr0 + 16u) * WS + wc + 64u) = bfloat4(fw5);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint s = 1u; s < 8u; s <<= 1u) sq_a += simd_shuffle_xor(sq_a, s);
    if ((tid & 7u) == 0u) s_ir[lr] = rsqrt(sq_a / float(k) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mhcm_nax_rms_store(acc, s_ir, scale, base, out, row0, rows, bf16_mask);
}
#endif
