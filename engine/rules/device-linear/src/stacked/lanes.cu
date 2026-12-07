#include <tessera/1/core>
#include <tessera/1/mma>
#include "common.cuh"

#ifndef TM_WARPS
#define TM_WARPS 8u
#endif
#ifndef ST_TC_BLK
#define ST_TC_BLK 4
#endif
#ifndef ST_LANES_BLK
#define ST_LANES_BLK 2
#endif

#if defined(TESSERA_CUDA)

constexpr u32 ST_TC_THREADS = 128u;
constexpr u32 ST_LANES_THREADS = 256u;

// Tensor-Core BF16 stacked matmul, 16x16 per block.
extern "C" __global__ __launch_bounds__(ST_TC_THREADS, ST_TC_BLK) void tessera_stacked_lanes_tc(
    const mma::x_t* x, const u16* w, mma::y_t* out, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 col_step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    __shared__ union {
        fg_bf16_smem<2u> base;
        fg_bf16_coal_smem coal;
    } sm;
    u32 rtiles = (rows + 15u) >> 4u;
    u32 batch = blockIdx.y / rtiles;
    u32 r0 = (blockIdx.y % rtiles) << 4u;
    const mma::x_t* xb = x + u64(batch) * x_bs + u64(r0) * x_rs;
    const u16* wb = w + u64(batch) * block + first;
    mma::y_t* ob = out + u64(batch) * o_bs + u64(r0) * o_rs;
    u32 nr = min(rows - r0, 16u);
    if ((k & 255u) == 0u && (col_step & 7u) == 0u && (reinterpret_cast<u64>(wb) & 15ull) == 0ull) {
        fg_bf16_coal16<false>(xb, wb, nullptr, ob, nr, n, k, col_step, x_rs, o_rs, 0u, 0u, 1u,
                              sm.coal);
    } else {
        fg_bf16_mm<2u, false>(xb, wb, nullptr, ob, nr, n, k, col_step, x_rs, o_rs, 0u, 0u, 1u,
                              sm.base);
    }
}

#if defined(ST_I8G) && ST_I8G > 0
using st_lw_t = u8;
#else
using st_lw_t = u16;
#endif

// Streaming 8-weight stacked matmul, up to 8 rows per warp.
extern "C" __global__ __launch_bounds__(ST_LANES_THREADS, ST_LANES_BLK) void tessera_stacked_lanes(
    const mma::x_t* x, const st_lw_t* w, mma::y_t* out, u32 len, u32 rows, u32 n, u32 k,
    u32 block, u32 first, u32 col_step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    u32 idx = blockIdx.x * TM_WARPS + (threadIdx.x >> 5);
    if (idx >= len) return;
    u32 lane = threadIdx.x & 31u;
    u32 batch = idx / n;
    u32 col = idx % n;
    u32 r0 = blockIdx.y * 8u;
    u32 nr = min(rows - r0, 8u);
    const st_lw_t* wr = w + u64(batch) * block + first + u64(col) * col_step;
    const mma::x_t* xb = x + u64(batch) * x_bs + u64(r0) * x_rs;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (u32 i = lane << 3; i < k; i += 256u) {
#if defined(ST_I8G) && ST_I8G > 0
        constexpr u32 G = ST_I8G, BLK = G + 2u;
        u32 g = i / G, off = i - g * G;
        const u8* blk = wr + u64(g) * BLK;
        float sc = mma::f16_to_f32(__ldg(reinterpret_cast<const u16*>(blk)));
        const u16* q = reinterpret_cast<const u16*>(blk + 2u + off);
        u32 q0 = __ldg(q), q1 = __ldg(q + 1u), q2 = __ldg(q + 2u), q3 = __ldg(q + 3u);
        float a0 = static_cast<float>(static_cast<signed char>(q0 & 0xFFu)) * sc;
        float a1 = static_cast<float>(static_cast<signed char>(q0 >> 8u)) * sc;
        float a2 = static_cast<float>(static_cast<signed char>(q1 & 0xFFu)) * sc;
        float a3 = static_cast<float>(static_cast<signed char>(q1 >> 8u)) * sc;
        float a4 = static_cast<float>(static_cast<signed char>(q2 & 0xFFu)) * sc;
        float a5 = static_cast<float>(static_cast<signed char>(q2 >> 8u)) * sc;
        float a6 = static_cast<float>(static_cast<signed char>(q3 & 0xFFu)) * sc;
        float a7 = static_cast<float>(static_cast<signed char>(q3 >> 8u)) * sc;
#else
        uint4 h = fg_ld_nc4(wr + i);
        float a0 = __uint_as_float(h.x << 16), a1 = __uint_as_float(h.x & 0xFFFF0000u);
        float a2 = __uint_as_float(h.y << 16), a3 = __uint_as_float(h.y & 0xFFFF0000u);
        float a4 = __uint_as_float(h.z << 16), a5 = __uint_as_float(h.z & 0xFFFF0000u);
        float a6 = __uint_as_float(h.w << 16), a7 = __uint_as_float(h.w & 0xFFFF0000u);
#endif
#pragma unroll
        for (u32 r = 0u; r < 8u; r++) {
            if (r >= nr) break;
            const mma::x_t* xp = xb + u64(r) * x_rs + i;
            float4 x0 = mma::load_x4(xp), x1 = mma::load_x4(xp + 4u);
            acc[r] = fmaf(a0, x0.x, fmaf(a1, x0.y, fmaf(a2, x0.z, fmaf(a3, x0.w, acc[r]))));
            acc[r] = fmaf(a4, x1.x, fmaf(a5, x1.y, fmaf(a6, x1.z, fmaf(a7, x1.w, acc[r]))));
        }
    }
#pragma unroll
    for (u32 r = 0u; r < 8u; r++) {
        if (r >= nr) break;
        float s = fg_warp_sum(acc[r]);
        if (lane == 0u) mma::store_y(out, u64(batch) * o_bs + u64(r0 + r) * o_rs + col, s);
    }
}

#endif
