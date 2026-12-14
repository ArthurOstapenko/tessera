// NVFP4 activation quantizer into 128-row MMA tiles.

#include <tessera/1/core>
#include <tessera/1/mma>
#include "nvfp4.cuh"

#if defined(TESSERA_CUDA)

#define NV4Q_THREADS 256
#define NV4Q_ROWS 8u
// Blocks of 16 per thread. Zero: a warp reads twice.
#ifndef NV4Q_NB
#define NV4Q_NB 0
#endif

namespace {

#if NV4_LIVE
// Eight inputs from `p` as floats.
TESSERA_FN void nv4q_load8(const mma::x_t* p, float* v) {
#if defined(X_BF16)
    uint4 h = *reinterpret_cast<const uint4*>(p);
    u32 w[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        v[2u * i] = __uint_as_float(w[i] << 16u);
        v[2u * i + 1u] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
#else
    float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
#endif
}

// One group per row, held in registers: one read.
template <u32 NB>
TESSERA_FN void nv4q_row(const mma::x_t* __restrict__ x, u8* __restrict__ out, u32 m, u32 k) {
    TESSERA_PDL();
    __shared__ float red[NV4Q_THREADS / 32];
    u32 r = blockIdx.x, tid = threadIdx.x, mb = (m + 127u) >> 7u, nb = k >> 4u;
    bool live = r < m;
    const mma::x_t* xr = x + u64(live ? r : 0u) * k;
    float v[NB][16], amax = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < NB; i++) {
        u32 b = tid + i * NV4Q_THREADS;
        if (live && b < nb) {
            nv4q_load8(xr + (b << 4u), v[i]);
            nv4q_load8(xr + (b << 4u) + 8u, v[i] + 8);
        } else {
#pragma unroll
            for (u32 e = 0u; e < 16u; e++) v[i][e] = 0.0f;
        }
#pragma unroll
        for (u32 e = 0u; e < 16u; e++) amax = fmaxf(amax, fabsf(v[i][e]));
    }
#pragma unroll
    for (u32 o = 16u; o; o >>= 1u) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    if ((tid & 31u) == 0u) red[tid >> 5u] = amax;
    __syncthreads();
#pragma unroll
    for (u32 w = 0u; w < NV4Q_THREADS / 32u; w++) amax = fmaxf(amax, red[w]);
    float rs = amax > 0.0f ? __fdiv_rn(amax, NV4_RANGE) : 0.0f, six_rs = __fmul_rn(6.0f, rs);
    u64 sc0 = u64(mb) * NV4_TILE_ROWS * (k >> 1u);
#pragma unroll
    for (u32 i = 0u; i < NB; i++) {
        u32 b = tid + i * NV4Q_THREADS;
        uint2 codes;
        u32 s = nv4_block(v[i], rs, six_rs, codes);
        if (b < nb) nv4_put(out, r, b, k >> 7u, sc0, codes, s);
    }
    if (tid == 0u) reinterpret_cast<float*>(out + sc0 + u64(mb) * NV4_TILE_ROWS * (k >> 4u))[r] = rs;
}

TESSERA_FN void nv4q_run(const mma::x_t* __restrict__ x, u8* __restrict__ out, u32 m, u32 k) {
    TESSERA_PDL();
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 r = blockIdx.x * NV4Q_ROWS + warp, mb = (m + 127u) >> 7u, ns = k >> 7u;
    if (r >= (mb << 7u)) return;
    bool live = r < m;
    const mma::x_t* xr = x + u64(live ? r : 0u) * k;
    float amax = 0.0f, v[16];
    if (live) {
        for (u32 c = lane << 3u; c < k; c += 256u) {
            nv4q_load8(xr + c, v);
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) amax = fmaxf(amax, fabsf(v[i]));
        }
    }
#pragma unroll
    for (u32 o = 16u; o; o >>= 1u) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    float rs = amax > 0.0f ? __fdiv_rn(amax, NV4_RANGE) : 0.0f;
    float six_rs = __fmul_rn(6.0f, rs);
    u64 sc0 = u64(mb) * NV4_TILE_ROWS * (k >> 1u);
    for (u32 b = lane; b < (k >> 4u); b += 32u) {
        if (live) {
            nv4q_load8(xr + (b << 4u), v);
            nv4q_load8(xr + (b << 4u) + 8u, v + 8);
        } else {
#pragma unroll
            for (u32 i = 0u; i < 16u; i++) v[i] = 0.0f;
        }
        uint2 codes;
        u32 s = nv4_block(v, rs, six_rs, codes);
        nv4_put(out, r, b, ns, sc0, codes, s);
    }
    if (lane == 0u) {
        reinterpret_cast<float*>(out + sc0 + u64(mb) * NV4_TILE_ROWS * (k >> 4u))[r] = rs;
    }
}

// Moves chunk scales onto the row's widest power of two.
TESSERA_FN void nv4q_fix(u8* __restrict__ buf, u32 m, u32 k) {
    TESSERA_PDL();
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 r = blockIdx.x * NV4Q_ROWS + warp, m_pad = (m + 127u) & ~127u, nc = k >> 6u, ns = k >> 7u;
    if (r >= m_pad) return;
    u64 sc0 = u64(m_pad) * (k >> 1u), rs0 = sc0 + u64(m_pad) * (k >> 4u);
    const u8* ex = buf + rs0 + u64(m_pad) * 4ull + u64(r) * nc;
    u32 top = 0u;
    for (u32 c = lane; c < nc; c += 32u) top = max(top, u32(ex[c]));
#pragma unroll
    for (u32 o = 16u; o; o >>= 1u) top = max(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
    u32 rt = r & 127u;
    for (u32 c = lane; c < nc; c += 32u) {
        u32 d = top - u32(ex[c]);
        if (d == 0u) continue;
        u32* word = reinterpret_cast<u32*>(buf + sc0 + (u64(r >> 7u) * ns + (c >> 1u)) * NV4_TILE_SCALES + (rt << 3u) + ((c & 1u) << 2u));
        float f = d < 127u ? __uint_as_float((127u - d) << 23u) : 0.0f;
        u32 w = *word, out = 0u;
#pragma unroll
        for (u32 i = 0u; i < 32u; i += 8u) {
            u32 b = (w >> i) & 0xFFu;
            out |= (b == NV4_NAN_SCALE ? b : nv4_to_e4m3(nv4_e4m3(b) * f)) << i;
        }
        *word = out;
    }
    if (lane == 0u) reinterpret_cast<float*>(buf + rs0)[r] = top ? __uint_as_float(top << 23u) : 0.0f;
}
#endif  // NV4_LIVE

}  // namespace

extern "C" __global__ __launch_bounds__(NV4Q_THREADS) void cuda_nvfp4_fix(float* __restrict__ buf, u32 m, u32 k) {
#if NV4_LIVE
    nv4q_fix(reinterpret_cast<u8*>(buf), m, k);
#else
    (void)buf, (void)m, (void)k;
    __trap();
#endif
}

extern "C" __global__ __launch_bounds__(NV4Q_THREADS) void cuda_nvfp4_quant(
    const mma::x_t* __restrict__ x, float* __restrict__ out, u32 m, u32 k) {
#if NV4_LIVE && NV4Q_NB
    nv4q_row<NV4Q_NB>(x, reinterpret_cast<u8*>(out), m, k);
#elif NV4_LIVE
    nv4q_run(x, reinterpret_cast<u8*>(out), m, k);
#else
    (void)x, (void)out, (void)m, (void)k;
    __trap();
#endif
}

#endif  // TESSERA_CUDA
