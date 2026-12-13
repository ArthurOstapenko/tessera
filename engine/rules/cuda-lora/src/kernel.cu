// Matrix product for BF16 activations and MXFP8 tile weights.
#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include "linear_util.cuh"
#if defined(TESSERA_CUDA)
using namespace tessera;
namespace {
struct alignas(16) LoTile {
    u32 x[2][128][16];
    u32 w[2][128][16];
};

TESSERA_FN u32 expand_pair(u32 pair, float scale) {
    float2 vals = mma::e4m3x2_to_f32x2(pair);
    return mma::f32x2_to_bf16x2(vals.x * scale, vals.y * scale);
}

TESSERA_FN void unpack_row(u32* dst, u32 row, u32 half, uint4 code, float scale) {
    u32 q[4] = {code.x, code.y, code.z, code.w};
#pragma unroll
    for (u32 j = 0; j < 2; ++j) {
        u32 a = q[2*j], b = q[2*j+1];
        uint4 w = make_uint4(expand_pair(a, scale), expand_pair(a >> 16, scale),
                             expand_pair(b, scale), expand_pair(b >> 16, scale));
        *reinterpret_cast<uint4*>(dst + lu_swiz16(row, half*2+j)) = w;
    }
}

TESSERA_FN void load_x(u32* dst, const mma::x_t* x, u32 row, u32 m, u32 k, u32 offset) {
    const mma::x_t* src = x + (row < m ? u64(row)*k + offset : 0);
#if defined(X_BF16)
    matmul::cp16_bf16(dst, src, row < m);
#else
    const float4* vec = reinterpret_cast<const float4*>(src);
    *reinterpret_cast<uint4*>(dst) = row < m ? matmul::pk8_f32(vec[0], vec[1]) : make_uint4(0,0,0,0);
#endif
}
}

extern "C" __global__ __launch_bounds__(LORA_THREADS) void lora_base(
    const mma::x_t* __restrict__ x, const u8* __restrict__ w, mma::y_t* __restrict__ y,
    u32 m, u32 n, u32 k) {
    __shared__ LoTile sm;
    const u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const u32 wm = warp >> 1, nb = (warp & 1)*64;
    const u32 linear = blockIdx.y * gridDim.x + blockIdx.x;
    const u32 band = LORA_GROUP * gridDim.y;
    const u32 first = linear / band * LORA_GROUP;
    const u32 width = min(u32(LORA_GROUP), gridDim.x - first);
    const u32 r0 = (linear % band) / width * 128;
    const u32 c0 = (first + (linear % band) % width) * 128;
    const u8* tile = w + LORA_HEAD + u64(c0)*(k/64)*66;
    const u32 row = tid >> 1, half = tid & 1;
    const u32 xr = tid >> 2, xc = tid & 3;
    float acc[2][8][4] = {};
#if defined(MX_RS)
    float factor = reinterpret_cast<const float*>(w + LORA_HEAD + u64(n)*(k/64)*66)[c0 + row];
#endif
    // Each row carries four permuted chunks and two scales.
    auto stage = [&](u32 s) {
        u32 buf = s & 1;
        const u8* p = tile + (s >> 1)*8448ull;
        u32 chunk = (buf*2 + half) ^ ((row >> 1) & 3);
        uint4 code = lu_ld_nc4(p + row*64 + chunk*16);
#if !defined(MX_RS)
        float factor = lu_e8m0(p[8192 + row*2 + buf]);
#endif
        u32 col = lu_swiz16(xr, xc);
        load_x(&sm.x[buf][xr][col],x,r0+xr,m,k,s*32+xc*8);
        load_x(&sm.x[buf][xr+64][col],x,r0+xr+64,m,k,s*32+xc*8);
        matmul::cp_commit();
        unpack_row(sm.w[buf][row], row, half, code, factor);
    };
    stage(0);
#pragma unroll 1
    for (u32 s = 0; s < k/32; ++s) {
        matmul::cp_wait0();
        prim::block_sync();
        if (s+1 < k/32) stage(s+1);
        const u32 (*sx)[16] = sm.x[s&1];
        const u32 (*sw)[16] = sm.w[s&1];
#pragma unroll
        for (u32 p = 0; p < 2; ++p) {
            u32 a[2][4];
#pragma unroll
            for (u32 i = 0; i < 2; ++i) {
                u32 r = wm*32 + i*16 + (lane & 15);
                lu_ldm4(a[i], &sx[r][lu_swiz16(r, 2*p + lane/16)]);
            }
#pragma unroll
            for (u32 j = 0; j < 8; j += 2) {
                u32 r = nb + j*8 + (lane & 7) + (lane/16)*8;
                u32 b[4];
                lu_ldm4(b, &sw[r][lu_swiz16(r, 2*p + ((lane/8)&1))]);
#pragma unroll
                for (u32 i = 0; i < 2; ++i) {
                    matmul::mma_bf16(acc[i][j],a[i],b);
                    matmul::mma_bf16(acc[i][j+1],a[i],b+2);
                }
            }
        }
    }
#pragma unroll
    for (u32 i = 0; i < 2; ++i) {
#pragma unroll
        for (u32 p = 0; p < 2; ++p) {
            u32 r = r0 + wm*32 + i*16 + lane/4 + p*8;
            if (r >= m) continue;
#pragma unroll
            for (u32 j = 0; j < 8; ++j) {
                u32 col = c0 + nb + j*8 + (lane&3)*2;
                mma::store_y2(y + u64(r)*n + col, acc[i][j][2*p], acc[i][j][2*p+1]);
            }
        }
    }
}
#endif
