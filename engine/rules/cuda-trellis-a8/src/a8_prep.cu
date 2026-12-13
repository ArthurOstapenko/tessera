#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/trellis>
#include "a8.cuh"
using namespace tessera;
#if defined(TESSERA_CUDA)
#define A8_PREP_THREADS 256
#ifndef A8_PREP_BLK
#define A8_PREP_BLK 4
#endif

// Phase 0 finds block maxima, phase 1 quantizes.
extern "C" __global__ __launch_bounds__(A8_PREP_THREADS, A8_PREP_BLK) void a8_prep(
    const trellis::x_t* x, const float* suh, u32* out, u32 m, u32 k, u32 phase) {
    u32 c0 = blockIdx.x, rt = blockIdx.y, r0 = rt << 6u, nblk = k >> 7u;
    u32 mt = (m + 63u) >> 6u, mpad = mt << 6u;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, col = (c0 << 7u) + (lane << 2u);
    __shared__ alignas(16) u32 tile[8u * a8::TILE];
    __shared__ alignas(16) float sxs[64];
    float* sx = reinterpret_cast<float*>(out + u64(mt) * nblk * 2048u);
    float* part = sx + mpad;
    float sc[4];
    trellis::load4(suh + col, sc);
#pragma unroll 2
    for (u32 ti = 0u; ti < 8u; ti++) {
        u32 r = r0 + (ti << 3u) + j;
        float v[4] = {};
        if (r < m) {
            trellis::load_x4(x + u64(r) * k + col, v);
            v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
            trellis::wht128(v, trellis::INV_SQRT128);
        }
        float amax = a8::row_max(v);
        if (phase == 0u) {
            if (lane == 0u && r < m) part[u64(r) * nblk + c0] = amax;
            continue;
        }
#if A8_GRAN == 1
        amax = 0.0f;
        if (r < m) for (u32 i = lane; i < nblk; i += 32u) amax = fmaxf(amax, part[u64(r) * nblk + i]);
        amax = a8::warp_max(amax);
#endif
        float s = a8::store_row(tile + ti * a8::TILE, j, lane, v, amax);
        if (lane == 0u) sxs[(ti << 3u) + j] = s;
    }
    if (phase == 0u) return;
    prim::block_sync();
    uint4* dst = reinterpret_cast<uint4*>(out + (u64(rt) * nblk + c0) * 2048u);
    for (u32 i = tid; i < 512u; i += 256u) trellis::store_cs_v4(dst + i, reinterpret_cast<const uint4*>(tile)[i]);
    float* sx_dst = sx + (A8_GRAN == 1 ? 0ull : u64(c0) * mpad) + r0;
    if (tid < 16u && (A8_GRAN != 1 || c0 == 0u)) reinterpret_cast<uint4*>(sx_dst)[tid] = reinterpret_cast<const uint4*>(sxs)[tid];
}
#endif
