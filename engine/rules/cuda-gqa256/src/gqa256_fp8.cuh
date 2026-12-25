// Shared FP8 math helpers for listed GQA-256 kernels.

#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
#define GQA_ARCH_FP8_MMA 1
#else
#define GQA_ARCH_FP8_MMA 0
#endif

static __device__ __forceinline__ float gqa_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ float gqa_fmax(float a, float b) {
    return (a >= b || isnan(a)) ? a : b;
}

static __device__ __forceinline__ u16 gqa_e4m3x2(float lo, float hi) {
#if GQA_ARCH_FP8_MMA
    u16 out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
#else
    (void)lo;
    (void)hi;
    return 0u;
#endif
}

static __device__ __forceinline__ float2 gqa_e4m3x2_f32(u16 x) {
#if GQA_ARCH_FP8_MMA
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(x));
    float lo, hi;
    asm("cvt.f32.f16 %0, %1;" : "=f"(lo) : "h"(u16(h2)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(hi) : "h"(u16(h2 >> 16u)));
    return make_float2(lo, hi);
#else
    (void)x;
    return make_float2(0.0f, 0.0f);
#endif
}

static __device__ __forceinline__ u32 gqa_pack_e4m3x4(float4 v, float inv) {
    return u32(gqa_e4m3x2(v.x * inv, v.y * inv)) |
           (u32(gqa_e4m3x2(v.z * inv, v.w * inv)) << 16u);
}

static __device__ __forceinline__ void gqa_mma_fp8(float d[4], const u32 a[4], const u32 b[2]) {
#if GQA_ARCH_FP8_MMA
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

static __device__ __forceinline__ float4 gqa_load_q4_f32(const mma::x_t* p) {
#if defined(X_BF16)
    uint2 h = *reinterpret_cast<const uint2*>(p);
    return make_float4(
        __uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
        __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

static __device__ __forceinline__ float gqa_max4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

static __device__ __forceinline__ void gqa_load_q_fp8(
    const mma::x_t* qp0, const mma::x_t* qp1, bool v0, bool v1,
    float sc_h, u32 wg, u32 wl, u32 g, u32 t,
    float q_scale[16][4], u32 qf[2][4]) {
    float4 f0[4], f1[4];
    float am0 = 0.0f, am1 = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 dc = i << 4u;
        f0[i] = v0 ? gqa_load_q4_f32(qp0 + dc) : make_float4(0.f, 0.f, 0.f, 0.f);
        f1[i] = v1 ? gqa_load_q4_f32(qp1 + dc) : make_float4(0.f, 0.f, 0.f, 0.f);
        am0 = fmaxf(am0, gqa_max4(f0[i]));
        am1 = fmaxf(am1, gqa_max4(f1[i]));
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1u));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2u));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1u));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2u));
    float iq0 = (am0 > 0.0f) ? (448.0f / am0) : 0.0f;
    float iq1 = (am1 > 0.0f) ? (448.0f / am1) : 0.0f;
    if (wg == 0u && t == 0u) {
        q_scale[g][wl] = ((am0 > 0.0f) ? (am0 * (1.0f / 448.0f)) : 1.0f) * sc_h;
        q_scale[g + 8u][wl] = ((am1 > 0.0f) ? (am1 * (1.0f / 448.0f)) : 1.0f) * sc_h;
    }
#pragma unroll
    for (u32 ks = 0u; ks < 2u; ks++) {
        qf[ks][0] = gqa_pack_e4m3x4(f0[ks << 1u], iq0);
        qf[ks][1] = gqa_pack_e4m3x4(f1[ks << 1u], iq1);
        qf[ks][2] = gqa_pack_e4m3x4(f0[(ks << 1u) + 1u], iq0);
        qf[ks][3] = gqa_pack_e4m3x4(f1[(ks << 1u) + 1u], iq1);
    }
}

#endif
