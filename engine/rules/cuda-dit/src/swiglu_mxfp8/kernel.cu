// Fused SwiGLU activation and Blackwell MXFP8 TMA quantizer.

#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)
using namespace tessera;

#define SW_PREP_THREADS 256u
#ifndef SW_PREP_MIN_BLK
#define SW_PREP_MIN_BLK 4u
#endif
#ifndef SW_EVICT
#define SW_EVICT 1
#endif
#ifndef SW_K32
#define SW_K32 0
#endif

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define SW_BLACKWELL 1
#else
#define SW_BLACKWELL 0
#endif

#if SW_BLACKWELL

TESSERA_FN u32 sw_kp(u32 k) {
    return SW_K32 ? ((k + 127u) & ~127u) : k;
}

TESSERA_FN u32 sw_swiz16(u32 r, u32 c16) {
    return (c16 ^ ((r >> 1u) & 3u)) << 2u;
}

TESSERA_FN u32 sw_pack_sc4(u32 e) {
    return (e & 0xFFu)
         | ((__shfl_down_sync(0xFFFFFFFFu, e, 2u) & 0xFFu) << 8u)
         | ((__shfl_down_sync(0xFFFFFFFFu, e, 4u) & 0xFFu) << 16u)
         | ((__shfl_down_sync(0xFFFFFFFFu, e, 6u) & 0xFFu) << 24u);
}

TESSERA_FN u32 sw_f4_umax(float4 v) {
    u32 a = __float_as_uint(v.x) & 0x7FFFFFFFu;
    u32 b = __float_as_uint(v.y) & 0x7FFFFFFFu;
    u32 c = __float_as_uint(v.z) & 0x7FFFFFFFu;
    u32 d = __float_as_uint(v.w) & 0x7FFFFFFFu;
    return max(max(a, b), max(c, d));
}

TESSERA_FN u32 sw_f4_e4m3(float4 v, float inv) {
    u16 q0 = mma::f2_e4m3x2(v.x * inv, v.y * inv);
    u16 q1 = mma::f2_e4m3x2(v.z * inv, v.w * inv);
    return u32(q0) | (u32(q1) << 16u);
}

TESSERA_FN float sw_silu(float x) {
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
    return x * r;
}

TESSERA_FN float4 sw_swiglu4(float4 g, float4 u) {
    return make_float4(
        sw_silu(g.x) * u.x,
        sw_silu(g.y) * u.y,
        sw_silu(g.z) * u.z,
        sw_silu(g.w) * u.w);
}

template <bool BF16, bool EVICT>
TESSERA_FN void sw_load16(const void* base, u64 idx, bool ok, float4 (&out)[4]) {
    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    out[0] = z; out[1] = z; out[2] = z; out[3] = z;
    if (!ok) return;
    if constexpr (BF16) {
        const u16* p = static_cast<const u16*>(base) + idx;
        uint4 h0, h1;
        if constexpr (EVICT) {
            h0 = __ldcs(reinterpret_cast<const uint4*>(p));
            h1 = __ldcs(reinterpret_cast<const uint4*>(p + 8u));
        } else {
            h0 = *reinterpret_cast<const uint4*>(p);
            h1 = *reinterpret_cast<const uint4*>(p + 8u);
        }
        auto unpack = [](u32 a, u32 b) {
            return make_float4(
                __uint_as_float(a << 16u), __uint_as_float(a & 0xFFFF0000u),
                __uint_as_float(b << 16u), __uint_as_float(b & 0xFFFF0000u));
        };
        out[0] = unpack(h0.x, h0.y);
        out[1] = unpack(h0.z, h0.w);
        out[2] = unpack(h1.x, h1.y);
        out[3] = unpack(h1.z, h1.w);
    } else {
        const float* p = static_cast<const float*>(base) + idx;
        if constexpr (EVICT) {
            out[0] = __ldcs(reinterpret_cast<const float4*>(p));
            out[1] = __ldcs(reinterpret_cast<const float4*>(p + 4u));
            out[2] = __ldcs(reinterpret_cast<const float4*>(p + 8u));
            out[3] = __ldcs(reinterpret_cast<const float4*>(p + 12u));
        } else {
            out[0] = *reinterpret_cast<const float4*>(p);
            out[1] = *reinterpret_cast<const float4*>(p + 4u);
            out[2] = *reinterpret_cast<const float4*>(p + 8u);
            out[3] = *reinterpret_cast<const float4*>(p + 12u);
        }
    }
}

#endif  // SW_BLACKWELL

}  // namespace

extern "C" __global__ __launch_bounds__(SW_PREP_THREADS, SW_PREP_MIN_BLK)
void cuda_swiglu_mxfp8_prep(
    const void* __restrict__ gate,
    const void* __restrict__ up,
    float* __restrict__ out,
    u32 m,
    u32 k) {
#if SW_BLACKWELL
    TESSERA_PDL();
    alignas(16) __shared__ u32 sm_xs[32];
    u32 pair = blockIdx.x;
    u32 by = blockIdx.y >> 2u;
    u32 r32 = (blockIdx.y & 3u) << 5u;
    u32 tid = threadIdx.x;
    u32 row_in_32 = tid >> 3u;
    u32 sub8 = tid & 7u;
    u32 r_in_128 = r32 | row_in_32;
    u32 row = (by << 7u) | r_in_128;
    u32 col = (pair << 7u) + (sub8 << 4u);
    bool ok = (row < m) && (!SW_K32 || col < k);
    u64 idx = u64(row) * u64(k) + u64(col);

    float4 g[4], u[4];
#if defined(SW_G_BF16)
    sw_load16<true, SW_EVICT != 0>(gate, idx, ok, g);
#else
    sw_load16<false, SW_EVICT != 0>(gate, idx, ok, g);
#endif
#if defined(SW_U_BF16)
    sw_load16<true, SW_EVICT != 0>(up, idx, ok, u);
#else
    sw_load16<false, SW_EVICT != 0>(up, idx, ok, u);
#endif

    float4 v0 = sw_swiglu4(g[0], u[0]);
    float4 v1 = sw_swiglu4(g[1], u[1]);
    float4 v2 = sw_swiglu4(g[2], u[2]);
    float4 v3 = sw_swiglu4(g[3], u[3]);

    u32 uam = max(max(sw_f4_umax(v0), sw_f4_umax(v1)), max(sw_f4_umax(v2), sw_f4_umax(v3)));
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    u32 e = 127u;
    uint4 q = make_uint4(0u, 0u, 0u, 0u);
    if (ok) {
        float inv = 1.0f;
        e = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
        q = make_uint4(
            sw_f4_e4m3(v0, inv),
            sw_f4_e4m3(v1, inv),
            sw_f4_e4m3(v2, inv),
            sw_f4_e4m3(v3, inv));
    }

    u32 kp = sw_kp(k);
    u32 s = (pair << 1u) | (sub8 >> 2u);
    u32 c16 = sub8 & 3u;
    u32 ns = kp >> 6u;
    u32* dst_tile = reinterpret_cast<u32*>(out) + (u64(by) * ns + s) * 2048ull;
    *reinterpret_cast<uint4*>(&dst_tile[(r_in_128 << 4u) + sw_swiz16(r_in_128, c16)]) = q;
    u32 sc4 = sw_pack_sc4(e);
    if (sub8 == 0u) sm_xs[row_in_32] = sc4;
    prim::block_sync();
    if (tid < 8u) {
        u32* xs_t = reinterpret_cast<u32*>(
            reinterpret_cast<u8*>(out) + u64(((m + 127u) >> 7u) << 7u) * u64(kp));
        *reinterpret_cast<uint4*>(
            xs_t + (u64(by) * (kp >> 7u) + pair) * 128ull + r32 + (tid << 2u)) =
            *reinterpret_cast<const uint4*>(&sm_xs[tid << 2u]);
    }
#else
    (void)gate; (void)up; (void)out; (void)m; (void)k;
    __trap();
#endif
}

#endif  // TESSERA_CUDA
