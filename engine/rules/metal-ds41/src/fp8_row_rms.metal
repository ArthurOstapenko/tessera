// tessera:safe_math
// Metal fused packed E4M3 + BF16-scale slice and RMSNorm.

#include <metal_stdlib>
using namespace metal;

#include <tessera/1/e4m3>
#include <tessera/1/num>

static inline void fp8_st1(device uchar *p, ulong idx, float v, uint bf16) {
    if (bf16 != 0u) {
        reinterpret_cast<device ushort *>(p)[idx] = to_bf16(v);
    } else {
        reinterpret_cast<device float *>(p)[idx] = v;
    }
}

static inline void fp8_norm_st2(
    const device uchar *w_raw, ulong w_off, uint w_bf16,
    device uchar *out_raw, ulong o_off, uint out_bf16,
    float v0, float v1) {
    float w0, w1;
    if (w_bf16 != 0u) {
        uint wp = *reinterpret_cast<const device uint *>(
            reinterpret_cast<const device ushort *>(w_raw) + w_off);
        w0 = as_type<float>((wp & 0xFFFFu) << 16u);
        w1 = as_type<float>(wp & 0xFFFF0000u);
    } else {
        float2 wf = *reinterpret_cast<const device float2 *>(
            reinterpret_cast<const device float *>(w_raw) + w_off);
        w0 = wf.x;
        w1 = wf.y;
    }
    float o0 = v0 * w0;
    float o1 = v1 * w1;
    if (out_bf16 != 0u) {
        uint packed = uint(to_bf16(o0)) | (uint(to_bf16(o1)) << 16u);
        *reinterpret_cast<device uint *>(
            reinterpret_cast<device ushort *>(out_raw) + o_off) = packed;
    } else {
        *reinterpret_cast<device float2 *>(
            reinterpret_cast<device float *>(out_raw) + o_off) = float2(o0, o1);
    }
}

kernel void metal_fp8_row96_rms(
    const device uchar *in_raw [[buffer(0)]],
    const device uchar *w_raw [[buffer(1)]],
    device uchar *out_raw [[buffer(2)]],
    constant float &eps [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &heads [[buffer(5)]],
    constant uint &head_dim [[buffer(6)]],
    constant uint &total_heads [[buffer(7)]],
    constant ulong &base_head_off [[buffer(8)]],
    constant uint &flags [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    (void)head_dim;
    if (row >= rows) return;
    uint pair_base = (tid >> 5u) * 2u;
    uint half_sg = (tid >> 4u) & 1u;
    uint lane16 = tid & 15u;
    uint w_bf16 = flags & 1u;
    uint out_bf16 = (flags >> 1u) & 1u;
    bool per_head = ((flags >> 2u) & 1u) != 0u;
    ulong d0 = ulong(lane16) * 2ul;
    ulong d1 = ulong(lane16 + 16u) * 2ul;
    ulong d2 = ulong(lane16 + 32u) * 2ul;

    for (uint h_pair = pair_base; h_pair < heads; h_pair += 16u) {
        uint h = h_pair + half_sg;
        bool active = h < heads;
        float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f, a2 = 0.0f, b2 = 0.0f;
        if (active) {
            ulong in_off = (ulong(row) * ulong(total_heads) + base_head_off + ulong(h)) * 98ul;
            const device ushort *hp = reinterpret_cast<const device ushort *>(in_raw + in_off);
            float sc = from_bf16(hp[48u]);
            ushort q0 = hp[lane16];
            ushort q1 = hp[lane16 + 16u];
            ushort q2 = hp[lane16 + 32u];
            a0 = FP8_LUT[q0 & 0xFFu] * sc;
            b0 = FP8_LUT[q0 >> 8u] * sc;
            a1 = FP8_LUT[q1 & 0xFFu] * sc;
            b1 = FP8_LUT[q1 >> 8u] * sc;
            a2 = FP8_LUT[q2 & 0xFFu] * sc;
            b2 = FP8_LUT[q2 >> 8u] * sc;
        }
        float ss = a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1 + a2 * a2 + b2 * b2;
        ss += simd_shuffle_xor(ss, 8u);
        ss += simd_shuffle_xor(ss, 4u);
        ss += simd_shuffle_xor(ss, 2u);
        ss += simd_shuffle_xor(ss, 1u);
        if (active) {
            float inv = rsqrt(ss * (1.0f / 96.0f) + eps);
            ulong w_base = per_head ? (ulong(h) * 96ul) : 0ul;
            ulong o_base = (ulong(row) * ulong(heads) + ulong(h)) * 96ul;
            fp8_norm_st2(w_raw, w_base + d0, w_bf16, out_raw, o_base + d0, out_bf16, a0 * inv, b0 * inv);
            fp8_norm_st2(w_raw, w_base + d1, w_bf16, out_raw, o_base + d1, out_bf16, a1 * inv, b1 * inv);
            fp8_norm_st2(w_raw, w_base + d2, w_bf16, out_raw, o_base + d2, out_bf16, a2 * inv, b2 * inv);
        }
    }
}

kernel void metal_fp8_rms_generic(
    const device uchar *in_raw [[buffer(0)]],
    const device uchar *w_raw [[buffer(1)]],
    device uchar *out_raw [[buffer(2)]],
    constant float &eps [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &heads [[buffer(5)]],
    constant uint &head_dim [[buffer(6)]],
    constant uint &total_heads [[buffer(7)]],
    constant ulong &base_head_off [[buffer(8)]],
    constant uint &flags [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (row >= rows) return;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint w_bf16 = flags & 1u;
    uint out_bf16 = (flags >> 1u) & 1u;
    bool per_head = ((flags >> 2u) & 1u) != 0u;
    ulong row_b = ulong(head_dim) + 2ul;
    float inv_d = 1.0f / float(head_dim);

    for (uint h = warp; h < heads; h += 8u) {
        const device uchar *hp =
            in_raw + (ulong(row) * ulong(total_heads) + base_head_off + ulong(h)) * row_b;
        ushort sb = ushort(hp[head_dim]) | (ushort(hp[head_dim + 1u]) << 8u);
        float sc = from_bf16(sb);
        float ss = 0.0f;
        for (uint d = lane; d < head_dim; d += 32u) {
            float x = FP8_LUT[hp[d]] * sc;
            ss += x * x;
        }
        ss = simd_sum(ss);
        float inv = rsqrt(ss * inv_d + eps);
        ulong w_base = per_head ? (ulong(h) * ulong(head_dim)) : 0ul;
        ulong o_base = (ulong(row) * ulong(heads) + ulong(h)) * ulong(head_dim);
        for (uint d = lane; d < head_dim; d += 32u) {
            float x = FP8_LUT[hp[d]] * sc;
            float w = load1(w_raw, w_base + ulong(d), w_bf16 != 0u);
            fp8_st1(out_raw, o_base + ulong(d), (x * inv) * w, out_bf16);
        }
    }
}
