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

static inline ushort mhc_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    uint rnd = 0x7FFFu + ((u >> 16u) & 1u);
    return ushort((u + rnd) >> 16u);
}

static inline float mhc_load1(device const uchar *p, ulong off, uint bf16) {
    if (bf16 != 0u) {
        ushort bits = *(device const ushort *)(p + (off << 1u));
        return as_type<float>(uint(bits) << 16u);
    }
    return *(device const float *)(p + (off << 2u));
}

static inline void mhc_store1(device uchar *p, ulong off, float v, uint bf16) {
    if (bf16 != 0u) {
        *(device ushort *)(p + (off << 1u)) = mhc_f32_to_bf16(v);
    } else {
        *(device float *)(p + (off << 2u)) = v;
    }
}

static inline float4 mhc_load4(device const uchar *p, ulong off, uint bf16) {
    if (bf16 != 0u) {
        ushort4 raw = *(device const ushort4 *)(p + (off << 1u));
        return as_type<float4>(uint4(raw) << 16u);
    }
    return *(device const float4 *)(p + (off << 2u));
}

static inline void mhc_load8(
    device const uchar *p,
    ulong off,
    uint bf16,
    thread float4 &v0,
    thread float4 &v1
) {
    if (bf16 != 0u) {
        mhcm_load8((device const ushort *)(p + (off << 1u)), v0, v1);
    } else {
        device const float *fp = (device const float *)(p + (off << 2u));
        v0 = *(device const float4 *)fp;
        v1 = *(device const float4 *)(fp + 4u);
    }
}

static inline void mhc_store4(device uchar *p, ulong off, float4 v, uint bf16) {
    if (bf16 != 0u) {
        *(device ushort4 *)(p + (off << 1u)) = ushort4(
            mhc_f32_to_bf16(v.x), mhc_f32_to_bf16(v.y),
            mhc_f32_to_bf16(v.z), mhc_f32_to_bf16(v.w));
    } else {
        *(device float4 *)(p + (off << 2u)) = v;
    }
}

// Single-pass RMSNorm, 24-column bf16 projection, scale, and bias.
kernel void metal_mhc_rms_proj(
    device const uchar *x [[buffer(0)]],
    device const ushort *w [[buffer(1)]],
    device const uchar *scale [[buffer(2)]],
    device const uchar *base [[buffer(3)]],
    device uchar *out [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &k [[buffer(6)]],
    constant float &eps [[buffer(7)]],
    constant uint &bf16_mask [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint col = tg.x;
    uint row = tg.y;
    if (col >= 24u || row >= rows) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint x_bf16 = (bf16_mask >> 0u) & 1u;
    device const ushort *wp = w + ulong(col) * ulong(k);
    ulong x_base = ulong(row) * ulong(k);

    float dot_acc = 0.0f;
    float sq_acc = 0.0f;
    for (uint i = tid * 8u; i < k; i += MHCM_DI_THREADS * 8u) {
        float4 w0, w1, x0, x1;
        mhcm_load8(wp + i, w0, w1);
        mhc_load8(x, x_base + ulong(i), x_bf16, x0, x1);
        dot_acc += dot(x0, w0) + dot(x1, w1);
        sq_acc += dot(x0, x0) + dot(x1, x1);
    }

    float ds = simd_sum(dot_acc);
    float ss = simd_sum(sq_acc);
    threadgroup float ws_dot[MHCM_DI_SIMDS];
    threadgroup float ws_sq[MHCM_DI_SIMDS];
    if (lane == 0u) {
        ws_dot[sg] = ds;
        ws_sq[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float d_tot = 0.0f;
        float s_tot = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < MHCM_DI_SIMDS; i++) {
            d_tot += ws_dot[i];
            s_tot += ws_sq[i];
        }
        float inv_rms = rsqrt(s_tot / float(k) + eps);
        uint si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
        float sv = mhc_load1(scale, ulong(si), (bf16_mask >> 1u) & 1u);
        float bv = mhc_load1(base, ulong(col), (bf16_mask >> 2u) & 1u);
        mhc_store1(
            out,
            ulong(row) * 24ul + ulong(col),
            fma(d_tot * inv_rms, sv, bv),
            (bf16_mask >> 3u) & 1u);
    }
}

// Wide-batch RMSNorm + 24-col bf16 projection + scale/bias (12 cols/TG, zero SMEM/barriers).
kernel void metal_mhc_rms_wide(
    device const uchar *x [[buffer(0)]],
    device const ushort *w [[buffer(1)]],
    device const uchar *scale [[buffer(2)]],
    device const uchar *base [[buffer(3)]],
    device uchar *out [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &k [[buffer(6)]],
    constant float &eps [[buffer(7)]],
    constant uint &bf16_mask [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint half_idx = tg.x;
    uint row = tg.y;
    if (half_idx >= 2u || row >= rows) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint c0 = half_idx * 12u + sg * 3u;
    uint x_bf16 = (bf16_mask >> 0u) & 1u;
    ulong x_base = ulong(row) * ulong(k);
    device const ushort *wp0 = w + ulong(c0 + 0u) * ulong(k);
    device const ushort *wp1 = w + ulong(c0 + 1u) * ulong(k);
    device const ushort *wp2 = w + ulong(c0 + 2u) * ulong(k);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, sq = 0.0f;
    for (uint i = lane * 8u; i < k; i += 256u) {
        float4 x0, x1, w0, w1;
        mhc_load8(x, x_base + ulong(i), x_bf16, x0, x1);
        sq += dot(x0, x0) + dot(x1, x1);
        mhcm_load8(wp0 + i, w0, w1);
        d0 += dot(x0, w0) + dot(x1, w1);
        mhcm_load8(wp1 + i, w0, w1);
        d1 += dot(x0, w0) + dot(x1, w1);
        mhcm_load8(wp2 + i, w0, w1);
        d2 += dot(x0, w0) + dot(x1, w1);
    }

    float inv_rms = rsqrt(simd_sum(sq) / float(k) + eps);
    float dots[3] = { simd_sum(d0), simd_sum(d1), simd_sum(d2) };
    if (lane == 0u) {
        ulong ob = ulong(row) * 24ul;
        #pragma unroll
        for (uint j = 0u; j < 3u; j++) {
            uint col = c0 + j;
            uint si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
            float sv = mhc_load1(scale, ulong(si), (bf16_mask >> 1u) & 1u);
            float bv = mhc_load1(base, ulong(col), (bf16_mask >> 2u) & 1u);
            mhc_store1(
                out,
                ob + ulong(col),
                fma(dots[j] * inv_rms, sv, bv),
                (bf16_mask >> 3u) & 1u);
        }
    }
}

// Fused sigmoid, shift, and 4-stream weighted sum collapse.
kernel void metal_mhc_pre_mix(
    device const uchar *hyper [[buffer(0)]],
    device const uchar *src [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &dim [[buffer(4)]],
    constant uint &src_stride [[buffer(5)]],
    constant uint &src_off [[buffer(6)]],
    constant float &eps [[buffer(7)]],
    constant uint &bf16_mask [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint d4_count = dim >> 2u;
    ulong total = ulong(rows) * ulong(d4_count);
    ulong idx = ulong(tg) * ulong(MHCM_DI_THREADS) + ulong(tid);
    if (idx >= total) return;

    uint row = uint(idx / ulong(d4_count));
    uint d4 = uint(idx - ulong(row) * ulong(d4_count)) << 2u;
    uint h_bf16 = (bf16_mask >> 0u) & 1u;
    uint s_bf16 = (bf16_mask >> 1u) & 1u;
    uint o_bf16 = (bf16_mask >> 2u) & 1u;

    ulong sb = ulong(row) * ulong(src_stride) + ulong(src_off);
    float p0 = 1.0f / (1.0f + exp(-mhc_load1(src, sb + 0ul, s_bf16))) + eps;
    float p1 = 1.0f / (1.0f + exp(-mhc_load1(src, sb + 1ul, s_bf16))) + eps;
    float p2 = 1.0f / (1.0f + exp(-mhc_load1(src, sb + 2ul, s_bf16))) + eps;
    float p3 = 1.0f / (1.0f + exp(-mhc_load1(src, sb + 3ul, s_bf16))) + eps;

    ulong hb = ulong(row) * 4ul * ulong(dim) + ulong(d4);
    float4 h0 = mhc_load4(hyper, hb + 0ul * ulong(dim), h_bf16);
    float4 h1 = mhc_load4(hyper, hb + 1ul * ulong(dim), h_bf16);
    float4 h2 = mhc_load4(hyper, hb + 2ul * ulong(dim), h_bf16);
    float4 h3 = mhc_load4(hyper, hb + 3ul * ulong(dim), h_bf16);
    float4 res = fma(float4(p0), h0, fma(float4(p1), h1, fma(float4(p2), h2, float4(p3) * h3)));
    mhc_store4(out, ulong(row) * ulong(dim) + ulong(d4), res, o_bf16);
}

// 16 lanes per row, 8 rows per threadgroup.
kernel void metal_mhc_sinkhorn(
    device const uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant uint &rows [[buffer(2)]],
    constant uint &iters [[buffer(3)]],
    constant float &eps [[buffer(4)]],
    constant uint &in_bf16 [[buffer(5)]],
    constant uint &out_bf16 [[buffer(6)]],
    constant uint &src_stride [[buffer(7)]],
    constant uint &src_off [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tg_id * 8u + (tid >> 4u);
    uint local = tid & 15u;
    uint r = local >> 2u;
    uint c = local & 3u;
    ulong in_base = ulong(row) * ulong(src_stride) + ulong(src_off);
    ulong out_base = ulong(row) * 16ul;

    float v = (row < rows) ? mhc_load1(src, in_base + ulong(local), in_bf16) : 0.0f;

    // Row-wise softmax across c = 0..3.
    float mx = max(v, simd_shuffle_xor(v, 1u));
    mx = max(mx, simd_shuffle_xor(mx, 2u));
    float e = exp(v - mx);
    float s = e + simd_shuffle_xor(e, 1u);
    s += simd_shuffle_xor(s, 2u);
    v = (e / s) + eps;

    // Initial column normalization across four streams.
    float cs = v + simd_shuffle_xor(v, 4u);
    cs += simd_shuffle_xor(cs, 8u);
    v /= (cs + eps);

    // Remaining Sinkhorn row and column normalizations.
    for (uint it = 1u; it < iters; it++) {
        float rs = v + simd_shuffle_xor(v, 1u);
        rs += simd_shuffle_xor(rs, 2u);
        v /= (rs + eps);

        float cs2 = v + simd_shuffle_xor(v, 4u);
        cs2 += simd_shuffle_xor(cs2, 8u);
        v /= (cs2 + eps);
    }

    // Store transposed comb^T for downstream matmul.
    if (row < rows) {
        mhc_store1(dst, out_base + ulong(c * 4u + r), v, out_bf16);
    }
}

// Vectorized over four channels across four streams.
kernel void metal_mhc_post_mix(
    device const uchar *hyper [[buffer(0)]],
    device const uchar *y [[buffer(1)]],
    device const uchar *post [[buffer(2)]],
    device const uchar *comb_t [[buffer(3)]],
    device uchar *out [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &dim [[buffer(6)]],
    constant uint &bf16_mask [[buffer(7)]],
    constant uint &post_stride [[buffer(8)]],
    constant uint &post_off [[buffer(9)]],
    constant float &post_scale [[buffer(10)]],
    constant uint &post_sig [[buffer(11)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint d4_count = dim >> 2u;
    ulong total = ulong(rows) * ulong(d4_count);
    ulong idx = ulong(tg) * ulong(MHCM_DI_THREADS) + ulong(tid);
    if (idx >= total) return;

    uint row = uint(idx / ulong(d4_count));
    uint d4 = uint(idx - ulong(row) * ulong(d4_count)) << 2u;
    uint h_bf16 = (bf16_mask >> 0u) & 1u;
    uint y_bf16 = (bf16_mask >> 1u) & 1u;
    uint p_bf16 = (bf16_mask >> 2u) & 1u;
    uint c_bf16 = (bf16_mask >> 3u) & 1u;
    uint o_bf16 = (bf16_mask >> 4u) & 1u;

    float4 yv = mhc_load4(y, ulong(row) * ulong(dim) + ulong(d4), y_bf16);
    ulong h_base = ulong(row) * 4ul * ulong(dim) + ulong(d4);
    float4 h0 = mhc_load4(hyper, h_base + 0ul * ulong(dim), h_bf16);
    float4 h1 = mhc_load4(hyper, h_base + 1ul * ulong(dim), h_bf16);
    float4 h2 = mhc_load4(hyper, h_base + 2ul * ulong(dim), h_bf16);
    float4 h3 = mhc_load4(hyper, h_base + 3ul * ulong(dim), h_bf16);
    ulong p_base = ulong(row) * ulong(post_stride) + ulong(post_off);
    ulong c_base = ulong(row) * 16ul;

    for (uint i = 0u; i < 4u; i++) {
        float pi = mhc_load1(post, p_base + ulong(i), p_bf16);
        if (post_sig != 0u) {
            pi = (1.0f / (1.0f + exp(-pi))) * post_scale;
        }
        float c0 = mhc_load1(comb_t, c_base + ulong(i * 4u + 0u), c_bf16);
        float c1 = mhc_load1(comb_t, c_base + ulong(i * 4u + 1u), c_bf16);
        float c2 = mhc_load1(comb_t, c_base + ulong(i * 4u + 2u), c_bf16);
        float c3 = mhc_load1(comb_t, c_base + ulong(i * 4u + 3u), c_bf16);
        float4 o = fma(float4(pi), yv,
            fma(float4(c0), h0, fma(float4(c1), h1, fma(float4(c2), h2, float4(c3) * h3))));
        mhc_store4(out, h_base + ulong(i) * ulong(dim), o, o_bf16);
    }
}

// Fused mHC 24-column projection scale and bias.
kernel void metal_mhc_scale_bias(
    device const uchar *proj [[buffer(0)]],
    device const uchar *scale [[buffer(1)]],
    device const uchar *base [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &bf16_mask [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    ulong idx = ulong(tg) * ulong(MHCM_DI_THREADS) + ulong(tid);
    ulong total = ulong(rows) * 24ul;
    if (idx >= total) return;
    uint col = uint(idx % 24ul);
    uint si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
    float pv = mhc_load1(proj, idx, (bf16_mask >> 0u) & 1u);
    float sv = mhc_load1(scale, ulong(si), (bf16_mask >> 1u) & 1u);
    float bv = mhc_load1(base, ulong(col), (bf16_mask >> 2u) & 1u);
    mhc_store1(out, idx, fma(pv, sv, bv), (bf16_mask >> 3u) & 1u);
}
