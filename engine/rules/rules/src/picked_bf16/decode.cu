// Warp-cooperative CUDA BF16 picked decode kernels.
#include <tessera/1/core>

#if defined(TESSERA_CUDA)
using namespace tessera;

#ifndef PBF16_DEC_WARPS
#define PBF16_DEC_WARPS 4u
#endif
#ifndef PBF16_DEC_RN
#define PBF16_DEC_RN 1u
#endif
#ifndef PBF16_DEC_MIN_BLK
#define PBF16_DEC_MIN_BLK 4
#endif
#ifndef PBF16_DEC_X_BF16
#define PBF16_DEC_X_BF16 0
#endif
#ifndef PBF16_DEC_Y_BF16
#define PBF16_DEC_Y_BF16 0
#endif
#ifndef PBF16_DEC_G_BF16
#define PBF16_DEC_G_BF16 0
#endif

static constexpr u32 PBF16_DEC_THREADS = PBF16_DEC_WARPS * 32u;

namespace {

TESSERA_FN float pbf16_lo(u32 pair) {
    return __uint_as_float(pair << 16u);
}

TESSERA_FN float pbf16_hi(u32 pair) {
    return __uint_as_float(pair & 0xFFFF0000u);
}

TESSERA_FN float pbf16_silu(float v) {
    return v / (1.0f + expf(-v));
}

TESSERA_FN float pbf16_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

template <bool X_BF16>
TESSERA_FN void pbf16_load_x8(const u8* __restrict__ x, u64 off, float xv[8]) {
    if constexpr (X_BF16) {
        uint4 raw = *reinterpret_cast<const uint4*>(x + off * 2u);
        xv[0] = pbf16_lo(raw.x);
        xv[1] = pbf16_hi(raw.x);
        xv[2] = pbf16_lo(raw.y);
        xv[3] = pbf16_hi(raw.y);
        xv[4] = pbf16_lo(raw.z);
        xv[5] = pbf16_hi(raw.z);
        xv[6] = pbf16_lo(raw.w);
        xv[7] = pbf16_hi(raw.w);
    } else {
        float4 f0 = *reinterpret_cast<const float4*>(x + off * 4u);
        float4 f1 = *reinterpret_cast<const float4*>(x + (off + 4u) * 4u);
        xv[0] = f0.x;
        xv[1] = f0.y;
        xv[2] = f0.z;
        xv[3] = f0.w;
        xv[4] = f1.x;
        xv[5] = f1.y;
        xv[6] = f1.z;
        xv[7] = f1.w;
    }
}

TESSERA_FN void pbf16_fma8(float& a0, float& a1, const float xv[8], uint4 wv) {
    a0 = fmaf(xv[0], pbf16_lo(wv.x), a0);
    a1 = fmaf(xv[1], pbf16_hi(wv.x), a1);
    a0 = fmaf(xv[2], pbf16_lo(wv.y), a0);
    a1 = fmaf(xv[3], pbf16_hi(wv.y), a1);
    a0 = fmaf(xv[4], pbf16_lo(wv.z), a0);
    a1 = fmaf(xv[5], pbf16_hi(wv.z), a1);
    a0 = fmaf(xv[6], pbf16_lo(wv.w), a0);
    a1 = fmaf(xv[7], pbf16_hi(wv.w), a1);
}

template <bool Y_BF16>
TESSERA_FN void pbf16_store_y(u8* __restrict__ out, u64 off, float v) {
    if constexpr (Y_BF16) {
        *reinterpret_cast<u16*>(out + off * 2u) = prim::to_bf16(v);
    } else {
        *reinterpret_cast<float*>(out + off * 4u) = v;
    }
}

template <bool X_BF16, bool FUSED, u32 RN>
TESSERA_FN void pbf16_accum_k(const u8* __restrict__ x, u64 x_row, const u16* __restrict__ w0,
                              const u16* __restrict__ w1, u64 base_row, u32 c0, u32 n, u32 k,
                              u32 lane, float g0[RN], float g1[RN], float u0[RN], float u1[RN]) {
#pragma unroll
    for (u32 r = 0u; r < RN; r++) {
        g0[r] = 0.0f;
        g1[r] = 0.0f;
        if constexpr (FUSED) {
            u0[r] = 0.0f;
            u1[r] = 0.0f;
        }
    }
    for (u32 i = lane << 3u; i < k; i += 256u) {
        float xv[8];
        pbf16_load_x8<X_BF16>(x, x_row + i, xv);
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            if (c0 + r < n) {
                u64 w_off = (base_row + r) * u64(k) + i;
                uint4 wg = *reinterpret_cast<const uint4*>(w0 + w_off);
                pbf16_fma8(g0[r], g1[r], xv, wg);
                if constexpr (FUSED) {
                    uint4 wu = *reinterpret_cast<const uint4*>(w1 + w_off);
                    pbf16_fma8(u0[r], u1[r], xv, wu);
                }
            }
        }
    }
}

template <bool X_BF16, bool Y_BF16, bool FUSED, u32 RN>
TESSERA_FN void pbf16_dec_run(const u8* __restrict__ x, const u16* __restrict__ w0,
                              const u16* __restrict__ w1, const u32* __restrict__ ids,
                              u8* __restrict__ out, u32 n, u32 k, u32 count, u32 stride,
                              u32 offset, u32 repeat, u32 first) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 c0 = (blockIdx.x * PBF16_DEC_WARPS + warp) * RN;
    if (c0 >= n) return;
    u32 row = blockIdx.y;
    u32 raw = ids[row];
    if (raw < first || (raw - first) >= count) {
        if (lane == 0u) {
#pragma unroll
            for (u32 r = 0u; r < RN; r++) {
                u32 col = c0 + r;
                if (col < n) pbf16_store_y<Y_BF16>(out, u64(row) * n + col, 0.0f);
            }
        }
        return;
    }
    u32 id = raw - first;
    u64 base_row = u64(id) * u64(stride) + u64(offset) + u64(c0);
    u64 x_row = u64(repeat == 1u ? row : (row / repeat)) * u64(k);
    float g0[RN], g1[RN], u0[RN], u1[RN];
    pbf16_accum_k<X_BF16, FUSED, RN>(x, x_row, w0, w1, base_row, c0, n, k, lane, g0, g1, u0, u1);
#pragma unroll
    for (u32 r = 0u; r < RN; r++) {
        u32 col = c0 + r;
        if (col < n) {
            float gs = pbf16_warp_sum(g0[r] + g1[r]);
            if constexpr (FUSED) {
                float us = pbf16_warp_sum(u0[r] + u1[r]);
                if (lane == 0u) {
                    pbf16_store_y<Y_BF16>(out, u64(row) * n + col, pbf16_silu(gs) * us);
                }
            } else {
                if (lane == 0u) {
                    pbf16_store_y<Y_BF16>(out, u64(row) * n + col, gs);
                }
            }
        }
    }
}

template <bool X_BF16, bool Y_BF16, bool G_BF16, u32 RN>
TESSERA_FN void pbf16_mix_run(const u8* __restrict__ x, const u16* __restrict__ w,
                              const u32* __restrict__ ids, const u8* __restrict__ gates,
                              u8* __restrict__ out, u32 n, u32 k, u32 count, u32 stride,
                              u32 offset, u32 topk, u32 first) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 c0 = (blockIdx.x * PBF16_DEC_WARPS + warp) * RN;
    if (c0 >= n) return;
    u32 tok = blockIdx.y;
    float sum[RN];
#pragma unroll
    for (u32 r = 0u; r < RN; r++) sum[r] = 0.0f;
    for (u32 s = 0u; s < topk; s++) {
        u32 row = tok * topk + s;
        u32 raw = ids[row];
        if (raw < first || (raw - first) >= count) continue;
        float gate = G_BF16 ? prim::from_bf16(reinterpret_cast<const u16*>(gates)[row])
                            : reinterpret_cast<const float*>(gates)[row];
        u32 id = raw - first;
        u64 base_row = u64(id) * u64(stride) + u64(offset) + u64(c0);
        float a0[RN], a1[RN];
        pbf16_accum_k<X_BF16, false, RN>(x, u64(row) * u64(k), w, nullptr, base_row, c0, n, k, lane,
                                         a0, a1, a0, a1);
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            if (c0 + r < n) sum[r] = fmaf(gate, a0[r] + a1[r], sum[r]);
        }
    }
#pragma unroll
    for (u32 r = 0u; r < RN; r++) {
        u32 col = c0 + r;
        if (col < n) {
            float total = pbf16_warp_sum(sum[r]);
            if (lane == 0u) pbf16_store_y<Y_BF16>(out, u64(tok) * n + col, total);
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(PBF16_DEC_THREADS, PBF16_DEC_MIN_BLK) void
cuda_picked_bf16_dec(const u8* __restrict__ x, const u16* __restrict__ w,
                     const u32* __restrict__ ids, u8* __restrict__ out, u32 n, u32 k, u32 count,
                     u32 stride, u32 offset, u32 repeat, u32 first) {
    pbf16_dec_run<PBF16_DEC_X_BF16 != 0, PBF16_DEC_Y_BF16 != 0, false, PBF16_DEC_RN>(
        x, w, nullptr, ids, out, n, k, count, stride, offset, repeat, first);
}

extern "C" __global__ __launch_bounds__(PBF16_DEC_THREADS, PBF16_DEC_MIN_BLK) void
cuda_picked_bf16_gu(const u8* __restrict__ x, const u16* __restrict__ wg,
                    const u16* __restrict__ wu, const u32* __restrict__ ids, u8* __restrict__ out,
                    u32 n, u32 k, u32 count, u32 stride, u32 offset, u32 repeat, u32 first) {
    pbf16_dec_run<PBF16_DEC_X_BF16 != 0, PBF16_DEC_Y_BF16 != 0, true, PBF16_DEC_RN>(
        x, wg, wu, ids, out, n, k, count, stride, offset, repeat, first);
}

extern "C" __global__ __launch_bounds__(PBF16_DEC_THREADS, PBF16_DEC_MIN_BLK) void
cuda_picked_bf16_mix(const u8* __restrict__ x, const u16* __restrict__ w,
                     const u32* __restrict__ ids, const u8* __restrict__ gates,
                     u8* __restrict__ out, u32 n, u32 k, u32 count, u32 stride, u32 offset,
                     u32 topk, u32 first) {
    pbf16_mix_run<PBF16_DEC_X_BF16 != 0, PBF16_DEC_Y_BF16 != 0, PBF16_DEC_G_BF16 != 0,
                  PBF16_DEC_RN>(x, w, ids, gates, out, n, k, count, stride, offset, topk, first);
}

#endif
