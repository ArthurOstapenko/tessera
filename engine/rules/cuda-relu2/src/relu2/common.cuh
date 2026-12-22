// ReLU^2 helpers shared by the decode and prefill kernels.

#include <tessera/1/core>
#include <tessera/1/trellis>

#ifndef TESSERA_RELU2_COMMON_CUH
#define TESSERA_RELU2_COMMON_CUH

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {
enum : u32 {
    R2_UP_Y_BF16 = 1u << 5u, R2_RELU_BF16 = 1u << 6u, R2_INNER_BF16 = 1u << 7u,
    R2_CAP_SCALE_BF16 = 1u << 9u, R2_CAP_TANH_BF16 = 1u << 10u,
};
}  // namespace

#ifdef R2_SCALES
#define R2_SCALE_NAME(m, name) r2s##m##_##name
#define R2_SCALE_ENTRY(m, name) R2_SCALE_NAME(m, name)
#define R2_ENTRY(name) R2_SCALE_ENTRY(R2_SCALES, name)
#else
#define R2_SCALES 0
#define R2_ENTRY(name) name
#endif

// Four adjacent scales within one 128-element block.
template <u32 I>
static __device__ __forceinline__ void r2_scale4(const void* src, u64 off, float v[4]) {
    constexpr u32 mode = (R2_SCALES >> (2u * I)) & 3u;
    if constexpr (mode == 0u) {
        trellis::load4(static_cast<const float*>(src) + off, v);
    } else if constexpr (mode == 1u) {
        uint2 h = *reinterpret_cast<const uint2*>(static_cast<const u16*>(src) + off);
        v[0] = prim::from_fp16(u16(h.x)); v[1] = prim::from_fp16(u16(h.x >> 16u));
        v[2] = prim::from_fp16(u16(h.y)); v[3] = prim::from_fp16(u16(h.y >> 16u));
    } else {
        float scale = prim::from_fp16(static_cast<const u16*>(src)[off >> 7u]);
        v[0] = v[1] = v[2] = v[3] = scale;
    }
}

// Squared ReLU with optional BF16 rounding between steps.
static __device__ __forceinline__ float r2_act(float v, u32 flags) {
    if ((flags & R2_UP_Y_BF16) != 0u) v = prim::round_bf16(v);
#if defined(R2_CLAMP_BITS)
    v = prim::softcap_bits(
        v, u32(R2_CLAMP_BITS), (flags & R2_CAP_SCALE_BF16) != 0u, (flags & R2_CAP_TANH_BF16) != 0u);
#endif
    float r = (v > 0.0f) ? v : 0.0f;
    if ((flags & R2_RELU_BF16) != 0u) r = prim::round_bf16(r);
    float sq = r * r;
    if ((flags & R2_INNER_BF16) != 0u) sq = prim::round_bf16(sq);
    return sq;
}

// Weights of expert `e`. Sets `ek` to its K2 width.
static __device__ __forceinline__ const u8* r2_mat(const u8* w, u32 n, u32 k, u32 k2, u32 e, u32& ek) {
    if (k2 == 0u) {
        const u8* row = w + trellis::MIX_TABLE + u64(e) * trellis::MIX_ROW;
        ek = (*reinterpret_cast<const u32*>(row + 8u)) << 1u;
        return w + *reinterpret_cast<const u64*>(row);
    }
    ek = k2;
    if (trellis::word(w, 8u) & trellis::PAGED) return w + *reinterpret_cast<const u64*>(w + trellis::TABLE + u64(e) * 8u);
    return w + trellis::HEAD + u64(e) * u64(k >> 4u) * u64(n >> 4u) * u64(16u * k2);
}

#endif  // TESSERA_CUDA

#endif  // TESSERA_RELU2_COMMON_CUH
