// tessera:safe_math
#include <metal_stdlib>

using namespace metal;

#ifndef MNG_LANES
#define MNG_LANES 32u
#endif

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
