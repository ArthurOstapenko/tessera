// tessera:safe_math
#include <metal_stdlib>

using namespace metal;

#ifndef MNG_LANES
#define MNG_LANES 32u
#endif

static inline float mng_load_1(device const uchar *w, uint idx, bool bf16) {
    if (bf16) {
        return as_type<float>(uint(((device const ushort *)w)[idx]) << 16u);
    }
    return ((device const float *)w)[idx];
}

static inline float4 mng_load_w4(device const uchar *w, uint col, bool bf16) {
    if (bf16) {
        ushort4 u = *(device const ushort4 *)((device const ushort *)w + col);
        return as_type<float4>(uint4(u) << 16u);
    }
    return *(device const float4 *)((device const float *)w + col);
}

static inline float4 mng_gate4(float4 z, bool silu) {
    float4 sig = 1.0f / (1.0f + exp(-z));
    return silu ? (z * sig) : sig;
}

static inline float mng_absmax4(float4 v) {
    float4 a = abs(v);
    return max(max(a.x, a.y), max(a.z, a.w));
}

template <uint SIMDS>
static inline void mng_body(
    device const float *x, device const uchar *w, device const float *z,
    device float *out, float eps, uint rows, uint width, uint flags,
    uint tg, uint tid) {
    uint row = tg * SIMDS + (tid >> 5u);
    if (row >= rows) return;
    uint lane = tid & 31u;
    ulong base = ulong(row) * width;
    float inv_w = 1.0f / float(width);
    bool silu = (flags & 1u) != 0u;
    bool w_bf16 = (flags & 2u) != 0u;

    if (width == MNG_LANES * 4u) {
        uint col = lane << 2u;
        float4 xv = *(device const float4 *)(x + base + col);
        float4 zv = *(device const float4 *)(z + base + col);
        float4 wv = mng_load_w4(w, col, w_bf16);
        float mean_sq = simd_sum(dot(xv, xv)) * inv_w + eps;
        float inv;
        if (isfinite(mean_sq) && mean_sq > 1e-30f) {
            inv = rsqrt(mean_sq);
        } else {
            float amax = simd_max(mng_absmax4(xv));
            if (amax > 0.0f && isfinite(amax)) {
                xv /= amax;
                inv = rsqrt(simd_sum(dot(xv, xv)) * inv_w + (eps / amax) / amax);
            } else {
                inv = rsqrt(mean_sq);
            }
        }
        *(device float4 *)(out + base + col) = ((xv * inv) * wv) * mng_gate4(zv, silu);
        return;
    }

    float ss = 0.0f;
    for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
        float4 xv = *(device const float4 *)(x + base + col);
        ss += dot(xv, xv);
    }
    float mean_sq = simd_sum(ss) * inv_w + eps;
    float inv;
    float pre = 0.0f;
    if (isfinite(mean_sq) && mean_sq > 1e-30f) {
        inv = rsqrt(mean_sq);
    } else {
        float am = 0.0f;
        for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
            am = max(am, mng_absmax4(*(device const float4 *)(x + base + col)));
        }
        float amax = simd_max(am);
        if (amax > 0.0f && isfinite(amax)) {
            float ss2 = 0.0f;
            for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
                float4 xv = *(device const float4 *)(x + base + col) / amax;
                ss2 += dot(xv, xv);
            }
            pre = amax;
            inv = rsqrt(simd_sum(ss2) * inv_w + (eps / amax) / amax);
        } else {
            inv = rsqrt(mean_sq);
        }
    }
    for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
        float4 xv = *(device const float4 *)(x + base + col);
        if (pre != 0.0f) xv /= pre;
        float4 zv = *(device const float4 *)(z + base + col);
        float4 wv = mng_load_w4(w, col, w_bf16);
        *(device float4 *)(out + base + col) = ((xv * inv) * wv) * mng_gate4(zv, silu);
    }
}

static inline float4 mng_post_elem(
    device const float *scan, device const float *x, device const uchar *d_vec,
    device const float *gate, ulong idx, uint g_off, uint col, uint head_dim,
    bool silu, bool has_d, bool d_bf16) {
    float4 sv = *(device const float4 *)(scan + idx);
    if (has_d) {
        float dv = mng_load_1(d_vec, (g_off + col) / head_dim, d_bf16);
        sv = fma(*(device const float4 *)(x + idx), dv, sv);
    }
    return sv * mng_gate4(*(device const float4 *)(gate + idx), silu);
}

// Single-pass register-resident grouped norm-after-gate for small widths.
template <uint ITERS>
static inline void mng_post_reg(
    device const float *scan, device const float *x, device const uchar *d_vec,
    device const float *gate, device const uchar *w, device float *out,
    ulong base, uint g_off, uint head_dim, float eps, float inv_w,
    uint lane, bool silu, bool w_bf16, bool has_d, bool d_bf16) {
    float4 v[ITERS];
    float ss = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < ITERS; i++) {
        uint col = i * (MNG_LANES * 4u) + (lane << 2u);
        float4 prod = mng_post_elem(
            scan, x, d_vec, gate, base + col, g_off, col, head_dim, silu, has_d, d_bf16);
        v[i] = prod;
        ss += dot(prod, prod);
    }
    float mean_sq = simd_sum(ss) * inv_w + eps;
    float inv;
    if (isfinite(mean_sq) && mean_sq > 1e-30f) {
        inv = rsqrt(mean_sq);
    } else {
        float am = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < ITERS; i++) am = max(am, mng_absmax4(v[i]));
        float amax = simd_max(am);
        if (amax > 0.0f && isfinite(amax)) {
            float ss2 = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < ITERS; i++) {
                v[i] /= amax;
                ss2 += dot(v[i], v[i]);
            }
            inv = rsqrt(simd_sum(ss2) * inv_w + (eps / amax) / amax);
        } else {
            inv = rsqrt(mean_sq);
        }
    }
    #pragma unroll
    for (uint i = 0u; i < ITERS; i++) {
        uint col = i * (MNG_LANES * 4u) + (lane << 2u);
        float4 wv = mng_load_w4(w, g_off + col, w_bf16);
        *(device float4 *)(out + base + col) = (v[i] * inv) * wv;
    }
}

// Fused grouped `rms((scan + x * D) * gate(z)) * w`.
template <uint SIMDS>
static inline void mng_post_body(
    device const float *scan, device const float *x, device const uchar *d_vec,
    device const float *gate, device const uchar *w, device float *out,
    float eps, uint rows, uint groups, uint width, uint head_dim, uint flags,
    uint tg, uint tid) {
    uint gid = tg * SIMDS + (tid >> 5u);
    if (gid >= rows * groups) return;
    uint lane = tid & 31u;
    uint row = gid / groups;
    uint g = gid - row * groups;
    uint g_off = g * width;
    ulong base = ulong(row) * (groups * width) + g_off;
    float inv_w = 1.0f / float(width);
    bool silu = (flags & 1u) != 0u;
    bool w_bf16 = (flags & 2u) != 0u;
    bool has_d = (flags & 4u) != 0u;
    bool d_bf16 = (flags & 8u) != 0u;

    if (width == MNG_LANES * 16u) {
        mng_post_reg<4u>(
            scan, x, d_vec, gate, w, out, base, g_off, head_dim, eps, inv_w,
            lane, silu, w_bf16, has_d, d_bf16);
        return;
    }
    if (width == MNG_LANES * 8u) {
        mng_post_reg<2u>(
            scan, x, d_vec, gate, w, out, base, g_off, head_dim, eps, inv_w,
            lane, silu, w_bf16, has_d, d_bf16);
        return;
    }
    if (width == MNG_LANES * 4u) {
        mng_post_reg<1u>(
            scan, x, d_vec, gate, w, out, base, g_off, head_dim, eps, inv_w,
            lane, silu, w_bf16, has_d, d_bf16);
        return;
    }

    float ss = 0.0f;
    for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
        float4 prod = mng_post_elem(
            scan, x, d_vec, gate, base + col, g_off, col, head_dim, silu, has_d, d_bf16);
        ss += dot(prod, prod);
    }
    float mean_sq = simd_sum(ss) * inv_w + eps;
    float inv;
    float pre = 0.0f;
    if (isfinite(mean_sq) && mean_sq > 1e-30f) {
        inv = rsqrt(mean_sq);
    } else {
        float am = 0.0f;
        for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
            float4 prod = mng_post_elem(
                scan, x, d_vec, gate, base + col, g_off, col, head_dim, silu, has_d, d_bf16);
            am = max(am, mng_absmax4(prod));
        }
        float amax = simd_max(am);
        if (amax > 0.0f && isfinite(amax)) {
            float ss2 = 0.0f;
            for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
                float4 p = mng_post_elem(
                    scan, x, d_vec, gate, base + col, g_off, col, head_dim, silu, has_d, d_bf16) / amax;
                ss2 += dot(p, p);
            }
            pre = amax;
            inv = rsqrt(simd_sum(ss2) * inv_w + (eps / amax) / amax);
        } else {
            inv = rsqrt(mean_sq);
        }
    }
    for (uint col = lane << 2u; col < width; col += MNG_LANES * 4u) {
        float4 prod = mng_post_elem(
            scan, x, d_vec, gate, base + col, g_off, col, head_dim, silu, has_d, d_bf16);
        if (pre != 0.0f) prod /= pre;
        float4 wv = mng_load_w4(w, g_off + col, w_bf16);
        *(device float4 *)(out + base + col) = (prod * inv) * wv;
    }
}

#define MNG_POST_ARGS                                                                        \
    device const float *scan [[buffer(0)]], device const float *x [[buffer(1)]],             \
    device const uchar *d_vec [[buffer(2)]], device const float *gate [[buffer(3)]],         \
    device const uchar *w [[buffer(4)]], device float *out [[buffer(5)]],                    \
    constant float &eps [[buffer(6)]], constant uint &rows [[buffer(7)]],                    \
    constant uint &groups [[buffer(8)]], constant uint &width [[buffer(9)]],                 \
    constant uint &head_dim [[buffer(10)]], constant uint &flags [[buffer(11)]],             \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

kernel void mng_post_w1(MNG_POST_ARGS) {
    mng_post_body<1u>(scan, x, d_vec, gate, w, out, eps, rows, groups, width, head_dim, flags, tg, tid);
}

kernel void mng_post_w4(MNG_POST_ARGS) {
    mng_post_body<4u>(scan, x, d_vec, gate, w, out, eps, rows, groups, width, head_dim, flags, tg, tid);
}

kernel void mng_w1(
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device const float *z [[buffer(2)]], device float *out [[buffer(3)]],
    constant float &eps [[buffer(4)]], constant uint &rows [[buffer(5)]],
    constant uint &width [[buffer(6)]], constant uint &flags [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    mng_body<1u>(x, w, z, out, eps, rows, width, flags, tg, tid);
}

kernel void mng_w4(
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device const float *z [[buffer(2)]], device float *out [[buffer(3)]],
    constant float &eps [[buffer(4)]], constant uint &rows [[buffer(5)]],
    constant uint &width [[buffer(6)]], constant uint &flags [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    mng_body<4u>(x, w, z, out, eps, rows, width, flags, tg, tid);
}
