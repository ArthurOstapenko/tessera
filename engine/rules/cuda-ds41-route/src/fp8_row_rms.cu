// CUDA fused packed E4M3 + BF16-scale slice and RMSNorm.
#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN float fp8_ld(const void* p, u64 idx, u32 bf16) {
    if (bf16 != 0u) return prim::from_bf16(static_cast<const u16*>(p)[idx]);
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN void fp8_st(void* p, u64 idx, float v, u32 bf16) {
    if (bf16 != 0u) static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

TESSERA_FN float fp8_warp_sum(float v) {
#pragma unroll
    for (u32 m = 16u; m > 0u; m >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

TESSERA_FN void fp8_unpack2(u32 p, float& a, float& b) {
    a = __uint_as_float((p & 0xFFFFu) << 16u);
    b = __uint_as_float(p & 0xFFFF0000u);
}

TESSERA_FN u32 fp8_pack2(float a, float b) {
    return u32(prim::to_bf16(a)) | (u32(prim::to_bf16(b)) << 16u);
}

// Decodes two packed OCP E4M3 bytes into two FP32 values.
TESSERA_FN void fp8_e4m3x2_f32(u16 pair, float& a, float& b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    a = prim::from_fp16(static_cast<u16>(h2));
    b = prim::from_fp16(static_cast<u16>(h2 >> 16u));
#else
    a = prim::from_e4m3(static_cast<u8>(pair));
    b = prim::from_e4m3(static_cast<u8>(pair >> 8u));
#endif
}

TESSERA_FN void fp8_norm_st2(
    const void* w_raw, u64 w_off, u32 w_bf16, void* out_raw, u64 o_off, u32 out_bf16,
    float v0, float v1) {
    float w0, w1;
    if (w_bf16 != 0u) {
        u32 wp = __ldg(reinterpret_cast<const u32*>(static_cast<const u16*>(w_raw) + w_off));
        fp8_unpack2(wp, w0, w1);
    } else {
        float2 wf = __ldg(reinterpret_cast<const float2*>(static_cast<const float*>(w_raw) + w_off));
        w0 = wf.x;
        w1 = wf.y;
    }
    float o0 = v0 * w0;
    float o1 = v1 * w1;
    if (out_bf16 != 0u) {
        *reinterpret_cast<u32*>(static_cast<u16*>(out_raw) + o_off) = fp8_pack2(o0, o1);
    } else {
        *reinterpret_cast<float2*>(static_cast<float*>(out_raw) + o_off) = make_float2(o0, o1);
    }
}

TESSERA_FN void fp8_run96(
    const u8* __restrict__ in_raw, const void* __restrict__ w_raw, void* __restrict__ out_raw,
    float eps, u32 rows, u32 heads, u32 total_heads, u32 head_off, u32 flags) {
    TESSERA_PDL();
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x, h0 = tid >> 4u, lane16 = tid & 15u;
    u32 hmask = ((tid & 16u) != 0u) ? 0xFFFF0000u : 0x0000FFFFu;
    u32 w_bf16 = flags & 1u, out_bf16 = (flags >> 1u) & 1u;
    bool per_head = ((flags >> 2u) & 1u) != 0u;
    u64 d0 = u64(lane16) * 2ull;
    u64 d1 = u64(lane16 + 16u) * 2ull;
    u64 d2 = u64(lane16 + 32u) * 2ull;

    for (u32 h = h0; h < heads; h += 16u) {
        u64 in_off = (u64(row) * u64(total_heads) + u64(head_off + h)) * 98ull;
        const u16* hp = reinterpret_cast<const u16*>(in_raw + in_off);
        float sc = prim::from_bf16(__ldg(hp + 48u));
        u16 q0 = __ldg(hp + lane16);
        u16 q1 = __ldg(hp + lane16 + 16u);
        u16 q2 = __ldg(hp + lane16 + 32u);
        float a0, b0, a1, b1, a2, b2;
        fp8_e4m3x2_f32(q0, a0, b0);
        fp8_e4m3x2_f32(q1, a1, b1);
        fp8_e4m3x2_f32(q2, a2, b2);
        a0 *= sc; b0 *= sc;
        a1 *= sc; b1 *= sc;
        a2 *= sc; b2 *= sc;
        float ss = a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1 + a2 * a2 + b2 * b2;
        ss += __shfl_xor_sync(hmask, ss, 8u);
        ss += __shfl_xor_sync(hmask, ss, 4u);
        ss += __shfl_xor_sync(hmask, ss, 2u);
        ss += __shfl_xor_sync(hmask, ss, 1u);
        float inv = rsqrtf(ss * (1.0f / 96.0f) + eps);
        u64 w_base = per_head ? (u64(h) * 96ull) : 0ull;
        u64 o_base = (u64(row) * u64(heads) + u64(h)) * 96ull;
        fp8_norm_st2(w_raw, w_base + d0, w_bf16, out_raw, o_base + d0, out_bf16, a0 * inv, b0 * inv);
        fp8_norm_st2(w_raw, w_base + d1, w_bf16, out_raw, o_base + d1, out_bf16, a1 * inv, b1 * inv);
        fp8_norm_st2(w_raw, w_base + d2, w_bf16, out_raw, o_base + d2, out_bf16, a2 * inv, b2 * inv);
    }
}

TESSERA_FN void fp8_run_gen(
    const u8* __restrict__ in_raw, const void* __restrict__ w_raw, void* __restrict__ out_raw,
    float eps, u32 rows, u32 heads, u32 head_dim, u32 total_heads, u32 head_off, u32 flags) {
    TESSERA_PDL();
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 w_bf16 = flags & 1u, out_bf16 = (flags >> 1u) & 1u;
    bool per_head = ((flags >> 2u) & 1u) != 0u;
    u64 row_b = u64(head_dim) + 2ull;
    float inv_d = 1.0f / static_cast<float>(head_dim);

    for (u32 h = warp; h < heads; h += 8u) {
        const u8* hp = in_raw + (u64(row) * u64(total_heads) + u64(head_off + h)) * row_b;
        u16 sb = u16(hp[head_dim]) | (u16(hp[head_dim + 1u]) << 8u);
        float sc = prim::from_bf16(sb);
        float ss = 0.0f;
        for (u32 d = lane; d < head_dim; d += 32u) {
            float x = prim::from_e4m3(hp[d]) * sc;
            ss += x * x;
        }
        ss = fp8_warp_sum(ss);
        float inv = rsqrtf(ss * inv_d + eps);
        u64 w_base = per_head ? (u64(h) * u64(head_dim)) : 0ull;
        u64 o_base = (u64(row) * u64(heads) + u64(h)) * u64(head_dim);
        for (u32 d = lane; d < head_dim; d += 32u) {
            float x = prim::from_e4m3(hp[d]) * sc;
            float w = fp8_ld(w_raw, w_base + u64(d), w_bf16);
            fp8_st(out_raw, o_base + u64(d), (x * inv) * w, out_bf16);
        }
    }
}

}  // namespace

#define FP8_RMS_ARGS \
    const u8* __restrict__ in_raw, const void* __restrict__ w_raw, void* __restrict__ out_raw, \
    float eps, u32 rows, u32 heads, u32 head_dim, u32 total_heads, u32 head_off, u32 flags

#define FP8_RMS_THREADS 256
#define FP8_RMS_MIN_BLK 4

extern "C" __global__ __launch_bounds__(FP8_RMS_THREADS, FP8_RMS_MIN_BLK)
void tessera_fp8_row96_rms(FP8_RMS_ARGS) {
    (void)head_dim;
    fp8_run96(in_raw, w_raw, out_raw, eps, rows, heads, total_heads, head_off, flags);
}

extern "C" __global__ __launch_bounds__(FP8_RMS_THREADS, FP8_RMS_MIN_BLK)
void tessera_fp8_row_rms_generic(FP8_RMS_ARGS) {
    fp8_run_gen(in_raw, w_raw, out_raw, eps, rows, heads, head_dim, total_heads, head_off, flags);
}

#undef FP8_RMS_ARGS
#endif
