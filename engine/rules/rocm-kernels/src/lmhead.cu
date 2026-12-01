// Wave32 HIP fused BF16 lm_head, softcap and argmax.

#include <tessera/1/core>
#include "peaks.cuh"

using namespace tessera;

namespace {

constexpr u32 LM_THREADS = LM_WARPS * 32u;
constexpr u32 LM_FIN_THREADS = LM_FIN_WARPS * 32u;

TESSERA_FN float lm_wave_sum(float v) {
    #pragma unroll
    for (u32 mask = 16u; mask > 0u; mask >>= 1u) {
        v += __builtin_bit_cast(float, argmax_xor(__builtin_bit_cast(int, v), mask));
    }
    return v;
}

// Dot of 8 BF16 weights with 8 inputs at `k_off`.
TESSERA_FN float lm_dot8(const u8* x_row, u32 k_off, uint4 wv, u32 x_bf16) {
    u32 ws[4] = {wv.x, wv.y, wv.z, wv.w};
    float xf[8];
    if (x_bf16 != 0u) {
        uint4 xv = *reinterpret_cast<const uint4*>(x_row + u64(k_off) * 2u);
        u32 xs[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            xf[2u * q] = __uint_as_float(xs[q] << 16u);
            xf[2u * q + 1u] = __uint_as_float(xs[q] & 0xffff0000u);
        }
    } else {
        const float4* xp = reinterpret_cast<const float4*>(x_row + u64(k_off) * 4u);
        float4 a = xp[0], b = xp[1];
        xf[0] = a.x, xf[1] = a.y, xf[2] = a.z, xf[3] = a.w;
        xf[4] = b.x, xf[5] = b.y, xf[6] = b.z, xf[7] = b.w;
    }
    float sum = 0.0f;
    #pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        sum = fmaf(xf[2u * q], __uint_as_float(ws[q] << 16u), sum);
        sum = fmaf(xf[2u * q + 1u], __uint_as_float(ws[q] & 0xffff0000u), sum);
    }
    return sum;
}

}  // namespace

// Stage 1 fused lm_head: BF16 matmul, softcap, and per-chunk peaks.
extern "C" __global__ __launch_bounds__(LM_THREADS) void rocm_lmhead_part(
    const u8* x,
    const u16* w,
    u32* pairs,
    u32 rows,
    u32 width,
    u32 k,
    u32 parts,
    u32 x_bf16,
    float cap) {
    u32 part = blockIdx.x;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u64 x_stride = u64(k) * (x_bf16 != 0u ? 2u : 4u);
    float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
    float best_v[LM_ROWS];
    u32 best_i[LM_ROWS];
    #pragma unroll
    for (u32 m = 0u; m < LM_ROWS; m++) {
        best_v[m] = argmax_neg_inf();
        best_i[m] = width;
    }
    for (u32 c = warp; c < LM_COLS; c += LM_WARPS) {
        u32 col = part * LM_COLS + c;
        if (col >= width) break;
        const uint4* w_row = reinterpret_cast<const uint4*>(w + u64(col) * k);
        float acc[LM_ROWS] = {};
        for (u32 j = lane; j < (k >> 3u); j += 32u) {
            uint4 wv = w_row[j];
            #pragma unroll
            for (u32 m = 0u; m < LM_ROWS; m++) {
                if (m < rows) acc[m] += lm_dot8(x + m * x_stride, j << 3u, wv, x_bf16);
            }
        }
        #pragma unroll
        for (u32 m = 0u; m < LM_ROWS; m++) {
            if (m >= rows) continue;
            float sum = lm_wave_sum(acc[m]);
            if (cap > 0.0f) sum = cap * tanhf(sum * inv_cap);
            argmax_update(sum, col, best_v[m], best_i[m]);
        }
    }
    __shared__ float sm_v[LM_ROWS * LM_WARPS];
    __shared__ u32 sm_i[LM_ROWS * LM_WARPS];
    if (lane == 0u) {
        #pragma unroll
        for (u32 m = 0u; m < LM_ROWS; m++) {
            sm_v[m * LM_WARPS + warp] = best_v[m];
            sm_i[m * LM_WARPS + warp] = best_i[m];
        }
    }
    __syncthreads();
    if (warp == 0u && lane < rows) {
        float bv = argmax_neg_inf();
        u32 bi = width;
        #pragma unroll
        for (u32 i = 0u; i < LM_WARPS; i++) {
            argmax_update(sm_v[lane * LM_WARPS + i], sm_i[lane * LM_WARPS + i], bv, bi);
        }
        u64 dst = (u64(lane) * parts + part) * 2u;
        pairs[dst] = __float_as_uint(bv);
        pairs[dst + 1u] = bi;
    }
}

// Stage 2 fused lm_head: reduces chunk peaks to token IDs.
extern "C" __global__ __launch_bounds__(LM_FIN_THREADS) void rocm_lmhead_fin(
    const u32* pairs,
    u32* out,
    u32 rows,
    u32 width,
    u32 parts,
    u32 first,
    u32 whole) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    const u32* row_p = pairs + u64(row) * parts * 2u;
    auto peak = [&](u32 p, float& v) {
        v = __uint_as_float(row_p[2u * p]);
        return row_p[2u * p + 1u];
    };
    argmax_peaks<LM_FIN_WARPS>(peak, out, row, width, parts, first, whole);
}
