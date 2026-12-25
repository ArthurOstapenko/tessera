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

static inline void mhc_store1(device uchar *p, ulong off, float v, uint bf16) {
    if (bf16 != 0u) ((device ushort *)p)[off] = to_bf16(v); else ((device float *)p)[off] = v;
}
static inline void mhc_load8(device const uchar *p, ulong off, uint bf16, thread float4 &v0, thread float4 &v1) {
    if (bf16 != 0u) mhcm_load8((device const ushort *)(p + (off << 1u)), v0, v1);
    else { device const float *fp = (device const float *)(p + (off << 2u)); v0 = *(device const float4 *)fp; v1 = *(device const float4 *)(fp + 4u); }
}
static inline void mhc_store4(device uchar *p, ulong off, float4 v, uint bf16) {
    if (bf16 != 0u) *(device ushort4 *)(p + (off << 1u)) = ushort4(to_bf16(v.x), to_bf16(v.y), to_bf16(v.z), to_bf16(v.w));
    else *(device float4 *)(p + (off << 2u)) = v;
}

// Single-pass RMSNorm, 24-column bf16 projection, scale, and bias.
kernel void metal_mhc_rms_proj(
    device const uchar *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
    device const uchar *scale [[buffer(2)]], device const uchar *base [[buffer(3)]],
    device uchar *out [[buffer(4)]], constant uint &rows [[buffer(5)]], constant uint &k [[buffer(6)]],
    constant float &eps [[buffer(7)]], constant uint &bm [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint col = tg.x, row = tg.y;
    if (col >= 24u || row >= rows) return;
    uint sg = tid >> 5u, lane = tid & 31u, xb = bm & 1u;
    device const ushort *wp = w + ulong(col) * k;
    ulong xb0 = ulong(row) * k;
    float da = 0.0f, sa = 0.0f;
    for (uint i = tid * 8u; i < k; i += MHCM_DI_THREADS * 8u) {
        float4 w0, w1, x0, x1; mhcm_load8(wp + i, w0, w1); mhc_load8(x, xb0 + i, xb, x0, x1);
        da += dot(x0, w0) + dot(x1, w1); sa += dot(x0, x0) + dot(x1, x1);
    }
    float ds = simd_sum(da), ss = simd_sum(sa);
    threadgroup float wd[MHCM_DI_SIMDS], ws[MHCM_DI_SIMDS];
    if (lane == 0u) { wd[sg] = ds; ws[sg] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float dt = 0.0f, st = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < MHCM_DI_SIMDS; i++) { dt += wd[i]; st += ws[i]; }
        uint si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
        float sv = load1(scale, ulong(si), ((bm >> 1u) & 1u) != 0u), bv = load1(base, ulong(col), ((bm >> 2u) & 1u) != 0u);
        mhc_store1(out, ulong(row) * 24ul + col, fma(dt * rsqrt(st / float(k) + eps), sv, bv), (bm >> 3u) & 1u);
    }
}

// Wide-batch RMSNorm + 24-col bf16 projection + scale/bias.
kernel void metal_mhc_rms_wide(
    device const uchar *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
    device const uchar *scale [[buffer(2)]], device const uchar *base [[buffer(3)]],
    device uchar *out [[buffer(4)]], constant uint &rows [[buffer(5)]], constant uint &k [[buffer(6)]],
    constant float &eps [[buffer(7)]], constant uint &bm [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint hi = tg.x, row = tg.y;
    if (hi >= 2u || row >= rows) return;
    uint sg = tid >> 5u, lane = tid & 31u, c0 = hi * 12u + sg * 3u, xb = bm & 1u;
    ulong xb0 = ulong(row) * k;
    device const ushort *w0p = w + ulong(c0) * k, *w1p = w + ulong(c0 + 1u) * k, *w2p = w + ulong(c0 + 2u) * k;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, sq = 0.0f;
    for (uint i = lane * 8u; i < k; i += 256u) {
        float4 x0, x1, wa, wb; mhc_load8(x, xb0 + i, xb, x0, x1); sq += dot(x0, x0) + dot(x1, x1);
        mhcm_load8(w0p + i, wa, wb); d0 += dot(x0, wa) + dot(x1, wb);
        mhcm_load8(w1p + i, wa, wb); d1 += dot(x0, wa) + dot(x1, wb);
        mhcm_load8(w2p + i, wa, wb); d2 += dot(x0, wa) + dot(x1, wb);
    }
    float ir = rsqrt(simd_sum(sq) / float(k) + eps);
    float dots[3] = { simd_sum(d0), simd_sum(d1), simd_sum(d2) };
    if (lane == 0u) {
        ulong ob = ulong(row) * 24ul;
        #pragma unroll
        for (uint j = 0u; j < 3u; j++) {
            uint col = c0 + j, si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
            float sv = load1(scale, ulong(si), ((bm >> 1u) & 1u) != 0u), bv = load1(base, ulong(col), ((bm >> 2u) & 1u) != 0u);
            mhc_store1(out, ob + col, fma(dots[j] * ir, sv, bv), (bm >> 3u) & 1u);
        }
    }
}

// Fused sigmoid, shift, and 4-stream weighted sum collapse.
kernel void metal_mhc_pre_mix(
    device const uchar *hyper [[buffer(0)]], device const uchar *src [[buffer(1)]],
    device uchar *out [[buffer(2)]], constant uint &rows [[buffer(3)]], constant uint &dim [[buffer(4)]],
    constant uint &ss [[buffer(5)]], constant uint &so [[buffer(6)]], constant float &eps [[buffer(7)]],
    constant uint &bm [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint d4c = dim >> 2u; ulong idx = ulong(tg) * MHCM_DI_THREADS + tid;
    if (idx >= ulong(rows) * d4c) return;
    uint row = uint(idx / d4c), d4 = uint(idx - ulong(row) * d4c) << 2u;
    bool hb = (bm & 1u) != 0u, sb = ((bm >> 1u) & 1u) != 0u;
    ulong s0 = ulong(row) * ss + so, h0b = ulong(row) * 4ul * dim + d4;
    float p0 = 1.0f / (1.0f + exp(-load1(src, s0, sb))) + eps, p1 = 1.0f / (1.0f + exp(-load1(src, s0 + 1ul, sb))) + eps;
    float p2 = 1.0f / (1.0f + exp(-load1(src, s0 + 2ul, sb))) + eps, p3 = 1.0f / (1.0f + exp(-load1(src, s0 + 3ul, sb))) + eps;
    float4 r = fma(float4(p0), load4(hyper, h0b, hb), fma(float4(p1), load4(hyper, h0b + dim, hb),
        fma(float4(p2), load4(hyper, h0b + 2ul * dim, hb), float4(p3) * load4(hyper, h0b + 3ul * dim, hb))));
    mhc_store4(out, ulong(row) * dim + d4, r, (bm >> 2u) & 1u);
}

// 16 lanes per row, 8 rows per threadgroup.
kernel void metal_mhc_sinkhorn(
    device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]], constant uint &rows [[buffer(2)]],
    constant uint &iters [[buffer(3)]], constant float &eps [[buffer(4)]], constant uint &ib [[buffer(5)]],
    constant uint &ob [[buffer(6)]], constant uint &ss [[buffer(7)]], constant uint &so [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = tg * 8u + (tid >> 4u), loc = tid & 15u, r = loc >> 2u, c = loc & 3u;
    float v = (row < rows) ? load1(src, ulong(row) * ss + so + loc, ib != 0u) : 0.0f;
    float mx = max(v, simd_shuffle_xor(v, 1u)); mx = max(mx, simd_shuffle_xor(mx, 2u));
    float e = exp(v - mx), s = e + simd_shuffle_xor(e, 1u); v = (e / (s + simd_shuffle_xor(s, 2u))) + eps;
    float cs = v + simd_shuffle_xor(v, 4u); v /= (cs + simd_shuffle_xor(cs, 8u) + eps);
    for (uint it = 1u; it < iters; it++) {
        float rs = v + simd_shuffle_xor(v, 1u); v /= (rs + simd_shuffle_xor(rs, 2u) + eps);
        float c2 = v + simd_shuffle_xor(v, 4u); v /= (c2 + simd_shuffle_xor(c2, 8u) + eps);
    }
    if (row < rows) mhc_store1(dst, ulong(row) * 16ul + c * 4u + r, v, ob);
}

// Vectorized over four channels across four streams.
kernel void metal_mhc_post_mix(
    device const uchar *hyper [[buffer(0)]], device const uchar *y [[buffer(1)]],
    device const uchar *post [[buffer(2)]], device const uchar *ct [[buffer(3)]], device uchar *out [[buffer(4)]],
    constant uint &rows [[buffer(5)]], constant uint &dim [[buffer(6)]], constant uint &bm [[buffer(7)]],
    constant uint &ps [[buffer(8)]], constant uint &po [[buffer(9)]], constant float &psc [[buffer(10)]],
    constant uint &psig [[buffer(11)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint d4c = dim >> 2u; ulong idx = ulong(tg) * MHCM_DI_THREADS + tid;
    if (idx >= ulong(rows) * d4c) return;
    uint row = uint(idx / d4c), d4 = uint(idx - ulong(row) * d4c) << 2u;
    bool hb = (bm & 1u) != 0u, yb = ((bm >> 1u) & 1u) != 0u, pb = ((bm >> 2u) & 1u) != 0u, cb = ((bm >> 3u) & 1u) != 0u;
    float4 yv = load4(y, ulong(row) * dim + d4, yb);
    ulong hb0 = ulong(row) * 4ul * dim + d4, pb0 = ulong(row) * ps + po, cb0 = ulong(row) * 16ul;
    float4 h0 = load4(hyper, hb0, hb), h1 = load4(hyper, hb0 + dim, hb);
    float4 h2 = load4(hyper, hb0 + 2ul * dim, hb), h3 = load4(hyper, hb0 + 3ul * dim, hb);
    for (uint i = 0u; i < 4u; i++) {
        float pi = load1(post, pb0 + i, pb);
        if (psig != 0u) pi = (1.0f / (1.0f + exp(-pi))) * psc;
        float c0 = load1(ct, cb0 + i * 4u, cb), c1 = load1(ct, cb0 + i * 4u + 1u, cb);
        float c2 = load1(ct, cb0 + i * 4u + 2u, cb), c3 = load1(ct, cb0 + i * 4u + 3u, cb);
        float4 o = fma(float4(pi), yv, fma(float4(c0), h0, fma(float4(c1), h1, fma(float4(c2), h2, float4(c3) * h3))));
        mhc_store4(out, hb0 + ulong(i) * dim, o, (bm >> 4u) & 1u);
    }
}

// Fused mHC 24-column projection scale and bias.
kernel void metal_mhc_scale_bias(
    device const uchar *proj [[buffer(0)]], device const uchar *scale [[buffer(1)]],
    device const uchar *base [[buffer(2)]], device uchar *out [[buffer(3)]], constant uint &rows [[buffer(4)]],
    constant uint &bm [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    ulong idx = ulong(tg) * MHCM_DI_THREADS + tid;
    if (idx >= ulong(rows) * 24ul) return;
    uint col = uint(idx % 24ul), si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
    float pv = load1(proj, idx, (bm & 1u) != 0u), sv = load1(scale, ulong(si), ((bm >> 1u) & 1u) != 0u);
    mhc_store1(out, idx, fma(pv, sv, load1(base, ulong(col), ((bm >> 2u) & 1u) != 0u)), (bm >> 3u) & 1u);
}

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
#endif
