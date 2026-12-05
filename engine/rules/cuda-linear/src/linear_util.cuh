// Shared warp, scale, load and tile helpers.

#include <tessera/1/core>
#include <tessera/1/mma>

#ifndef TESSERA_LINEAR_UTIL_CUH
#define TESSERA_LINEAR_UTIL_CUH

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

// Callers read the sum on lane 0 only.
TESSERA_FN float lu_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// E8M0 scale: 0 -> 2^-127, 255 -> NaN.
TESSERA_FN float lu_e8m0(u32 eb) {
    u32 bits = (eb == 0u) ? 0x00400000u : ((eb == 0xFFu) ? 0x7fc00000u : (eb << 23u));
    return __uint_as_float(bits);
}

TESSERA_FN u64 lu_evict_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

TESSERA_FN uint4 lu_ld_nc4(const void* p) {
    u32 d[4];
    mma::ld_nc_v4(static_cast<const u8*>(p), d);
    return make_uint4(d[0], d[1], d[2], d[3]);
}

TESSERA_FN uint4 lu_ld_cs4(const void* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}

TESSERA_FN uint4 lu_ld_evict4(const void* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return lu_ld_nc4(p);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

TESSERA_FN u32 lu_swiz16(u32 r, u32 c16) {
    return (c16 ^ ((r >> 1u) & 3u)) << 2u;
}

TESSERA_FN void lu_ldm4(u32 (&r)[4], const void* p) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

TESSERA_FN u32 lu_bmax_nan(u32 a, u32 b) {
    u32 r;
    asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

TESSERA_FN u32 lu_bf4_e4m3(u32 a, u32 b, float inv) {
    u16 q0 = mma::f2_e4m3x2(__uint_as_float(a << 16u) * inv,
                            __uint_as_float(a & 0xFFFF0000u) * inv);
    u16 q1 = mma::f2_e4m3x2(__uint_as_float(b << 16u) * inv,
                            __uint_as_float(b & 0xFFFF0000u) * inv);
    return u32(q0) | (u32(q1) << 16u);
}

TESSERA_FN u32 lu_f4_e4m3(float4 v, float inv) {
    u16 q0 = mma::f2_e4m3x2(v.x * inv, v.y * inv);
    u16 q1 = mma::f2_e4m3x2(v.z * inv, v.w * inv);
    return u32(q0) | (u32(q1) << 16u);
}

TESSERA_FN u32 lu_f4_umax(float4 v) {
    u32 a = __float_as_uint(v.x) & 0x7FFFFFFFu;
    u32 b = __float_as_uint(v.y) & 0x7FFFFFFFu;
    u32 c = __float_as_uint(v.z) & 0x7FFFFFFFu;
    u32 d = __float_as_uint(v.w) & 0x7FFFFFFFu;
    return max(max(a, b), max(c, d));
}

#endif

}  // namespace

#endif
#endif  // TESSERA_LINEAR_UTIL_CUH
