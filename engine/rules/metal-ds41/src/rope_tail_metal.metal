// tessera:safe_math
// Fused partial-RoPE tail kernels for DeepSeek-V4.1 on Metal.

#include <metal_stdlib>
using namespace metal;

#include <tessera/1/num>

#ifndef RT_THREADS
#define RT_THREADS 256u
#endif

static inline void rt_ld2(
    const device uchar *p, ulong off, uint bf16, thread float &e, thread float &o) {
    if (bf16 != 0u) {
        uint raw = *reinterpret_cast<const device uint *>(
            reinterpret_cast<const device ushort *>(p) + off);
        e = as_type<float>(raw << 16u);
        o = as_type<float>(raw & 0xffff0000u);
    } else {
        float2 v = *reinterpret_cast<const device float2 *>(
            reinterpret_cast<const device float *>(p) + off);
        e = v.x;
        o = v.y;
    }
}

static inline void rt_st2(device uchar *p, ulong off, uint bf16, float e, float o) {
    if (bf16 != 0u) {
        uint lo = uint(to_bf16(e)), hi = uint(to_bf16(o));
        *reinterpret_cast<device uint *>(
            reinterpret_cast<device ushort *>(p) + off) = lo | (hi << 16u);
    } else {
        *reinterpret_cast<device float2 *>(
            reinterpret_cast<device float *>(p) + off) = float2(e, o);
    }
}

static inline void rt_rotate(
    device uchar *dst, const device uchar *src, const device uchar *cos_buf,
    const device uchar *sin_buf, ulong off, ulong cs_off,
    uint x_bf16, uint c_bf16, uint s_bf16, uint out_bf16, float sign) {
    float e, o;
    rt_ld2(src, off, x_bf16, e, o);
    float c = load1(cos_buf, cs_off, c_bf16 != 0u);
    float s = load1(sin_buf, cs_off, s_bf16 != 0u);
    rt_st2(dst, off, out_bf16, fma(sign * s, o, e * c), fma(-sign * s, e, o * c));
}

// Rotates trailing pairs of `[rows, heads, dim]` in place.
kernel void rope_tail_inplace(
    device uchar *x [[buffer(0)]], const device uchar *cos_buf [[buffer(1)]],
    const device uchar *sin_buf [[buffer(2)]], constant uint &rows [[buffer(3)]],
    constant uint &heads [[buffer(4)]], constant uint &nope [[buffer(5)]],
    constant uint &hp [[buffer(6)]], constant uint &cos_off [[buffer(7)]],
    constant float &sign [[buffer(8)]], constant uint &x_bf16 [[buffer(9)]],
    constant uint &c_bf16 [[buffer(10)]], constant uint &s_bf16 [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= rows * heads * hp) return;
    uint p = gid % hp, rh = gid / hp, r = rh / heads, dim = nope + (hp << 1u);
    ulong off = ulong(rh) * ulong(dim) + ulong(nope) + ulong(p << 1u);
    ulong cs_off = ulong(cos_off + r) * ulong(hp) + ulong(p);
    rt_rotate(x, x, cos_buf, sin_buf, off, cs_off, x_bf16, c_bf16, s_bf16, x_bf16, sign);
}

// Copies leading `nope` and rotates trailing pairs into `out`.
kernel void rope_tail_copy(
    const device uchar *x [[buffer(0)]], const device uchar *cos_buf [[buffer(1)]],
    const device uchar *sin_buf [[buffer(2)]], device uchar *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &heads [[buffer(5)]],
    constant uint &nope [[buffer(6)]], constant uint &hp [[buffer(7)]],
    constant uint &cos_off [[buffer(8)]], constant float &sign [[buffer(9)]],
    constant uint &x_bf16 [[buffer(10)]], constant uint &c_bf16 [[buffer(11)]],
    constant uint &s_bf16 [[buffer(12)]], constant uint &out_bf16 [[buffer(13)]],
    uint gid [[thread_position_in_grid]]) {
    uint nope_half = nope >> 1u, dim_half = nope_half + hp;
    if (gid >= rows * heads * dim_half) return;
    uint p_all = gid % dim_half, rh = gid / dim_half;
    ulong off = ulong(rh) * ulong(dim_half << 1u) + ulong(p_all << 1u);
    if (p_all < nope_half) {
        if (x_bf16 == out_bf16) {
            if (x_bf16 != 0u) {
                *reinterpret_cast<device uint *>(
                    reinterpret_cast<device ushort *>(out) + off) =
                    *reinterpret_cast<const device uint *>(
                        reinterpret_cast<const device ushort *>(x) + off);
            } else {
                *reinterpret_cast<device float2 *>(
                    reinterpret_cast<device float *>(out) + off) =
                    *reinterpret_cast<const device float2 *>(
                        reinterpret_cast<const device float *>(x) + off);
            }
        } else {
            float e, o;
            rt_ld2(x, off, x_bf16, e, o);
            rt_st2(out, off, out_bf16, e, o);
        }
        return;
    }
    uint p = p_all - nope_half, r = rh / heads;
    ulong cs_off = ulong(cos_off + r) * ulong(hp) + ulong(p);
    rt_rotate(out, x, cos_buf, sin_buf, off, cs_off, x_bf16, c_bf16, s_bf16, out_bf16, sign);
}
