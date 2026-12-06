// Streaming CUDA/ROCm decode matmul for fp8_g128 weights.

#include <tessera/1/core>

using namespace tessera;

#ifndef FG128_WARPS
#define FG128_WARPS 4u
#endif

#ifndef FG128_RN
#define FG128_RN 4u
#endif

#define FG128_THREADS (FG128_WARPS * 32u)

namespace {

TESSERA_FN float warp_sum_32(float v) {
#if defined(TESSERA_HIP)
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
#else
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
#endif
    return v;
}

TESSERA_FN float4 load_x4(const u8* x, u64 idx, u32 flags) {
    if ((flags & 1u) != 0u) {
        uint2 raw = *reinterpret_cast<const uint2*>(x + idx * 2u);
        return make_float4(prim::from_bf16(static_cast<u16>(raw.x & 0xFFFFu)),
                           prim::from_bf16(static_cast<u16>(raw.x >> 16u)),
                           prim::from_bf16(static_cast<u16>(raw.y & 0xFFFFu)),
                           prim::from_bf16(static_cast<u16>(raw.y >> 16u)));
    }
    return *reinterpret_cast<const float4*>(x + idx * 4u);
}

TESSERA_FN void store_y(u8* y, u64 idx, float val, u32 flags) {
    if ((flags & 2u) != 0u) {
        *reinterpret_cast<u16*>(y + idx * 2u) = prim::to_bf16(val);
    } else {
        *reinterpret_cast<float*>(y + idx * 4u) = val;
    }
}

template <u32 M_TILE, u32 RN>
TESSERA_FN void fp8_g128_mv_run(const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    __shared__ float lut[256];
#pragma unroll
    for (u32 i = tid; i < 256u; i += FG128_THREADS) {
        lut[i] = prim::from_e4m3(static_cast<u8>(i));
    }
    prim::block_sync();
    u32 c0 = (blockIdx.x * FG128_WARPS + warp) * RN;
    if (c0 >= n) return;
    u32 cnt = (n - c0 > RN) ? RN : (n - c0);
    u32 ng = k >> 7u;
    float acc[M_TILE][RN] = {};
    for (u32 g = 0u; g < ng; g++) {
        u64 k_off = u64(g) * 128u + u64(lane) * 4u;
        float4 xv[M_TILE];
#pragma unroll
        for (u32 mi = 0u; mi < M_TILE; mi++) {
            xv[mi] = (mi < m) ? load_x4(x, u64(mi) * k + k_off, flags)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            if (r >= cnt) continue;
            const u8* bp = w + (u64(c0 + r) * ng + g) * 132u;
            float sc = *reinterpret_cast<const float*>(bp);
            u32 qw = reinterpret_cast<const u32*>(bp + 4u)[lane];
            float w0 = lut[qw & 0xFFu];
            float w1 = lut[(qw >> 8u) & 0xFFu];
            float w2 = lut[(qw >> 16u) & 0xFFu];
            float w3 = lut[qw >> 24u];
#pragma unroll
            for (u32 mi = 0u; mi < M_TILE; mi++) {
                float d = fmaf(w3, xv[mi].w, fmaf(w2, xv[mi].z, fmaf(w1, xv[mi].y, w0 * xv[mi].x)));
                acc[mi][r] = fmaf(sc, d, acc[mi][r]);
            }
        }
    }
#pragma unroll
    for (u32 r = 0u; r < RN; r++) {
        if (r >= cnt) continue;
        u32 col = c0 + r;
#pragma unroll
        for (u32 mi = 0u; mi < M_TILE; mi++) {
            if (mi >= m) continue;
            float v = warp_sum_32(acc[mi][r]);
            if (lane == 0u) store_y(y, u64(mi) * n + col, v, flags);
        }
    }
}

}  // namespace

#define FG128_DEF(NAME, M_TILE)                                                                  \
    extern "C" __global__ __launch_bounds__(FG128_THREADS) void NAME(                            \
        const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {                       \
        fp8_g128_mv_run<M_TILE, FG128_RN>(x, w, y, m, n, k, flags);                              \
    }

FG128_DEF(tessera_fp8_g128_r1, 1u)
FG128_DEF(tessera_fp8_g128_r2, 2u)
FG128_DEF(tessera_fp8_g128_r4, 4u)
FG128_DEF(tessera_fp8_g128_r8, 8u)
FG128_DEF(tessera_fp8_g128_r16, 16u)
#undef FG128_DEF
