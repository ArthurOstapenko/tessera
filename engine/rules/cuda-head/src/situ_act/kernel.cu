// Fused CUDA elementwise SiTU activation.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#if !defined(SITU_FAST_TANH)
#define SITU_FAST_TANH 1
#endif

namespace {

constexpr u32 SITU_ACT_THREADS = 256u;
constexpr u32 SITU_ACT_MIN_BLK = 2u;

TESSERA_FN float situ_ctanh(float v) {
    float c = fminf(fmaxf(v, -8.0f), 8.0f);
#if SITU_FAST_TANH && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(c));
    return y;
#else
    return tanhf(c);
#endif
}

TESSERA_FN float situ_eval(
    float g,
    float u,
    float g_inv,
    float g_half,
    float u_inv,
    float u_cap,
    u32 flags) {
    float t0 = situ_ctanh(g * g_inv);
    float half = ((flags & 32u) != 0u) ? ((t0 * g_half) * 0.5f) : (t0 * g_half);
    if ((flags & 16u) != 0u) half = prim::round_bf16(half);
    float ga = half + half * situ_ctanh(g * 0.5f);
    float ua = (u_cap > 0.0f) ? (situ_ctanh(u * u_inv) * u_cap) : u;
    if ((flags & 64u) != 0u) ua = prim::round_bf16(ua);
    return ga * ua;
}

TESSERA_FN u32 situ_pack2(
    u32 gp,
    u32 up,
    float g_inv,
    float g_half,
    float u_inv,
    float u_cap,
    u32 flags) {
    float y0 = situ_eval(
        prim::from_bf16(u16(gp)), prim::from_bf16(u16(up)), g_inv, g_half, u_inv, u_cap, flags);
    float y1 = situ_eval(
        prim::from_bf16(u16(gp >> 16u)), prim::from_bf16(u16(up >> 16u)),
        g_inv, g_half, u_inv, u_cap, flags);
    return prim::to_bf16x2(y0, y1);
}

TESSERA_FN float situ_ld1(const void* p, u64 idx, bool bf16) {
    if (bf16) return prim::from_bf16(__ldg(static_cast<const u16*>(p) + idx));
    return __ldg(static_cast<const float*>(p) + idx);
}

TESSERA_FN float4 situ_ld4(const void* p, u64 idx, bool bf16) {
    if (bf16) {
        uint2 h = __ldcs(reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + idx));
        return make_float4(
            __uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
            __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
    }
    return __ldcs(reinterpret_cast<const float4*>(static_cast<const float*>(p) + idx));
}

TESSERA_FN void situ_st1(void* p, u64 idx, float v, bool bf16) {
    if (bf16) static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

}  // namespace

extern "C" __global__ __launch_bounds__(SITU_ACT_THREADS, SITU_ACT_MIN_BLK) void situ_act_bf16(
    const void* __restrict__ gate,
    const void* __restrict__ up,
    void* __restrict__ out,
    u32 len,
    float g_inv,
    float g_half,
    float u_inv,
    float u_cap,
    u32 flags) {
    TESSERA_PDL_WAIT();
    u64 tid = u64(blockIdx.x) * u64(SITU_ACT_THREADS) + u64(threadIdx.x);
    u64 idx = tid << 3u;
    bool aligned = ((reinterpret_cast<u64>(gate) | reinterpret_cast<u64>(up) |
                     reinterpret_cast<u64>(out)) &
                    15ull) == 0ull;
    if (aligned && idx + 8ull <= u64(len)) {
        uint4 gv = __ldcs(reinterpret_cast<const uint4*>(static_cast<const u16*>(gate) + idx));
        uint4 uv = __ldcs(reinterpret_cast<const uint4*>(static_cast<const u16*>(up) + idx));
        uint4 ov = make_uint4(
            situ_pack2(gv.x, uv.x, g_inv, g_half, u_inv, u_cap, flags),
            situ_pack2(gv.y, uv.y, g_inv, g_half, u_inv, u_cap, flags),
            situ_pack2(gv.z, uv.z, g_inv, g_half, u_inv, u_cap, flags),
            situ_pack2(gv.w, uv.w, g_inv, g_half, u_inv, u_cap, flags));
        TESSERA_PDL_GO();
        *reinterpret_cast<uint4*>(static_cast<u16*>(out) + idx) = ov;
        return;
    }
    TESSERA_PDL_GO();
    const u16* gp = static_cast<const u16*>(gate);
    const u16* up_p = static_cast<const u16*>(up);
    u16* op = static_cast<u16*>(out);
    for (u64 i = idx; i < u64(len) && i < idx + 8ull; i++) {
        float y = situ_eval(
            prim::from_bf16(gp[i]), prim::from_bf16(up_p[i]),
            g_inv, g_half, u_inv, u_cap, flags);
        op[i] = prim::to_bf16(y);
    }
}

extern "C" __global__ __launch_bounds__(SITU_ACT_THREADS, SITU_ACT_MIN_BLK) void situ_act_gen(
    const void* __restrict__ gate,
    const void* __restrict__ up,
    void* __restrict__ out,
    u32 len,
    float g_inv,
    float g_half,
    float u_inv,
    float u_cap,
    u32 flags) {
    TESSERA_PDL_WAIT();
    u64 tid = u64(blockIdx.x) * u64(SITU_ACT_THREADS) + u64(threadIdx.x);
    u64 idx = tid << 2u;
    bool g_bf16 = (flags & 1u) != 0u;
    bool y_bf16 = (flags & 2u) != 0u;
    bool u_bf16 = (flags & 256u) != 0u;
    bool aligned = ((reinterpret_cast<u64>(gate) | reinterpret_cast<u64>(up) |
                     reinterpret_cast<u64>(out)) &
                    15ull) == 0ull;
    if (aligned && idx + 4ull <= u64(len)) {
        float4 gv = situ_ld4(gate, idx, g_bf16);
        float4 uv = situ_ld4(up, idx, u_bf16);
        float4 yv = make_float4(
            situ_eval(gv.x, uv.x, g_inv, g_half, u_inv, u_cap, flags),
            situ_eval(gv.y, uv.y, g_inv, g_half, u_inv, u_cap, flags),
            situ_eval(gv.z, uv.z, g_inv, g_half, u_inv, u_cap, flags),
            situ_eval(gv.w, uv.w, g_inv, g_half, u_inv, u_cap, flags));
        TESSERA_PDL_GO();
        if (y_bf16) {
            *reinterpret_cast<uint2*>(static_cast<u16*>(out) + idx) =
                make_uint2(prim::to_bf16x2(yv.x, yv.y), prim::to_bf16x2(yv.z, yv.w));
        } else {
            *reinterpret_cast<float4*>(static_cast<float*>(out) + idx) = yv;
        }
        return;
    }
    TESSERA_PDL_GO();
    for (u64 i = idx; i < u64(len) && i < idx + 4ull; i++) {
        float y = situ_eval(
            situ_ld1(gate, i, g_bf16), situ_ld1(up, i, u_bf16),
            g_inv, g_half, u_inv, u_cap, flags);
        situ_st1(out, i, y, y_bf16);
    }
}

#endif
