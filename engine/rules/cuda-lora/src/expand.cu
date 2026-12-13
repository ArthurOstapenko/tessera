// One warp adds a 16 by 64 tile.
#include <tessera/1/core>
#include <tessera/1/mma>
#if defined(TESSERA_CUDA)
using namespace tessera;
namespace {
TESSERA_FN u32 xpair(const mma::x_t* x, u32 row, u32 m, u32 k, u32 i) {
    if (row >= m) return 0;
    const auto* p = x + u64(row)*k + i;
#if defined(X_BF16)
    return *reinterpret_cast<const u32*>(p);
#else
    float2 pair = *reinterpret_cast<const float2*>(p);
    return mma::f32x2_to_bf16x2(pair.x, pair.y);
#endif
}
}

extern "C" __global__ __launch_bounds__(LORA_EXPAND_THREADS) void lora_expand(
    const mma::x_t* __restrict__ x, const u16* __restrict__ w, const mma::o_t* __restrict__ base,
    mma::y_t* __restrict__ out, u32 m, u32 n, u32 k) {
    u32 lane = threadIdx.x & 31, g = lane >> 2, t = (lane & 3)*2;
    u32 r = blockIdx.y*64 + (threadIdx.x/32)*16 + g, col = blockIdx.x*64;
    float acc[8][4] = {};
#pragma unroll 1
    for (u32 p = 0; p < k; p += 16) {
        u32 a[4] = {xpair(x,r,m,k,p+t),xpair(x,r+8,m,k,p+t),
                    xpair(x,r,m,k,p+t+8),xpair(x,r+8,m,k,p+t+8)};
#pragma unroll
        for (u32 j = 0; j < 8; ++j) {
            const u16* q = w + u64(col+j*8+g)*k + p+t;
            u32 b[2] = {*reinterpret_cast<const u32*>(q),*reinterpret_cast<const u32*>(q+8)};
            mma::mma_bf16_m16n8k16(acc[j],a,b);
        }
    }
#pragma unroll
    for (u32 i = 0; i < 2; ++i) {
        if (r+i*8 >= m) continue;
#pragma unroll
        for (u32 j = 0; j < 8; ++j) {
            u64 at = u64(r+i*8)*n + col+j*8+t;
            float2 add = mma::load_o2(base + at);
            mma::store_y2(out + at, acc[j][i*2] + add.x, acc[j][i*2+1] + add.y);
        }
    }
}
#endif
