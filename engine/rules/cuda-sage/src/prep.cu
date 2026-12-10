// K means, then INT8 Q and K packs with V.

#include <tessera/1/core>
#include <tessera/1/mma>
#include "sage.cuh"

using namespace tessera;
#if defined(TESSERA_CUDA)

namespace {

union alignas(16) SagePrepSmem {
    u32 q[4][8][32][4];
    u16 v[SG_BK][SG_D];
};

// Loads tile rows `warp * 8 + i` and their absolute maxima.
TESSERA_FN void sage_rows(const SageIn* src, u32 stride, u32 m, u32 k0, u32 warp, u32 lane,
                          const float* mean, float x[8][8], float* s_amax) {
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 r = warp * 8u + i;
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) x[i][j] = 0.0f;
        if (k0 + r < m) {
            sage_ld8(src + u64(k0 + r) * stride + lane * 8u, x[i]);
            if (mean != nullptr) {
#pragma unroll
                for (u32 j = 0u; j < 8u; j++) x[i][j] -= mean[lane * 8u + j];
            }
        }
        float a = sage_wmax(sage_amax8(x[i]));
        if (lane == 0u) s_amax[r] = a;
    }
}

// The INT8 group maximum of Q row `r`.
TESSERA_FN float sage_qmax(const float* s_amax, u32 r) {
    u32 s0 = r & ~15u;
#ifdef SAGE_QK_WARP
    float a = 0.0f;
#pragma unroll
    for (u32 j = 0u; j < 16u; j++) a = fmaxf(a, s_amax[s0 + j]);
    return a;
#else
    return fmaxf(s_amax[s0 + (r & 7u)], s_amax[s0 + (r & 7u) + 8u]);
#endif
}

// The INT8 group maximum of K group `t`.
TESSERA_FN float sage_kmax(const float* s_amax, u32 t) {
    float a = 0.0f;
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
#ifdef SAGE_QK_WARP
        for (u32 u = 0u; u < 8u; u++) a = fmaxf(a, s_amax[j * 8u + u]);
#else
        a = fmaxf(a, fmaxf(s_amax[j * 8u + 2u * t], s_amax[j * 8u + 2u * t + 1u]));
#endif
    }
    return a;
}

TESSERA_FN float sage_inv(float amax) {
    return amax > 0.0f ? 127.0f / amax : 0.0f;
}

}  // namespace

// Column sums of K over row chunks, for K smoothing.
extern "C" __global__ __launch_bounds__(SG_THREADS) void sage_kmean(
    const SageIn* __restrict__ k,
    float* __restrict__ part,
    u32 m,
    u32 k_stride,
    u32 k_off,
    u32 chunks) {
    TESSERA_PDL();
    __shared__ __align__(16) float s_sum[SG_WARPS][SG_D];
    u32 ch = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 per = (m + chunks - 1u) / chunks;
    u32 r0 = min(m, ch * per), r1 = min(m, r0 + per);
    const SageIn* base = k + u64(k_off) + u64(h) * SG_D + lane * 8u;
    float acc[8] = {};
#pragma unroll 4
    for (u32 r = r0 + warp; r < r1; r += SG_WARPS) {
        float v[8];
        sage_ld8(base + u64(r) * k_stride, v);
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) acc[j] += v[j];
    }
    float4* dst = reinterpret_cast<float4*>(&s_sum[warp][lane * 8u]);
    dst[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    dst[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    prim::block_sync();
    float s = 0.0f;
#pragma unroll
    for (u32 w = 0u; w < SG_WARPS; w++) s += s_sum[w][tid];
    part[(u64(h) * chunks + ch) * SG_D + tid] = s;
}

// Packs one 64-row tile of a head.
extern "C" __global__ __launch_bounds__(SG_THREADS) void sage_prep(
    const SageIn* __restrict__ q,
    const SageIn* __restrict__ k,
    const SageIn* __restrict__ v,
    const float* __restrict__ part,
    u8* __restrict__ out,
    float scale,
    u32 m,
    u32 heads,
    u32 kv_heads,
    u32 q_stride,
    u32 q_off,
    u32 k_stride,
    u32 k_off,
    u32 v_stride,
    u32 v_off,
    u32 chunks) {
#if SAGE_ON
    TESSERA_PDL();
    __shared__ SagePrepSmem sm;
    __shared__ float s_amax[SG_BK];
    u32 tile = blockIdx.x, hq = blockIdx.y, tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 group = heads / kv_heads, hkv = hq / group, k0 = tile * SG_BK;
    SagePack pk = sage_pack(m, heads, kv_heads);
    float x[8][8];

    sage_rows(q + u64(q_off) + u64(hq) * SG_D, q_stride, m, k0, warp, lane, nullptr, x, s_amax);
    prim::block_sync();
    // The two words of a lane share one k-step.
    u32 ks = lane >> 2u, half = (lane & 3u) >> 1u, t0 = (lane & 1u) << 1u;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 r = warp * 8u + i, row = r & 15u;
        float inv = sage_inv(sage_qmax(s_amax, r));
        u32 reg = (half << 1u) | (row >> 3u), base = (row & 7u) << 2u;
        sm.q[r >> 4u][ks][base + t0][reg] = sage_i8x4(&x[i][0], inv);
        sm.q[r >> 4u][ks][base + t0 + 1u][reg] = sage_i8x4(&x[i][4], inv);
    }
    if (tid < 32u) {
        u32 slab = tile * 4u + (tid >> 3u);
        float* qs = reinterpret_cast<float*>(out + pk.qs) + u64(hq) * (pk.rows >> 4u) * 8u;
        qs[u64(slab) * 8u + (tid & 7u)] = sage_qmax(s_amax, ((tid >> 3u) << 4u) | (tid & 7u))
                                          * (scale * SG_LOG2E / 127.0f);
    }
    prim::block_sync();
    const uint4* q_src = reinterpret_cast<const uint4*>(&sm.q[0][0][0][0]);
    uint4* q_dst = reinterpret_cast<uint4*>(out + pk.q + (u64(hq) * pk.rows + k0) * SG_D);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) q_dst[tid + i * SG_THREADS] = q_src[tid + i * SG_THREADS];
    if (hq != hkv * group) return;

#ifdef SAGE_SMOOTH_K
    __shared__ float s_mean[SG_D];
    {
        float s = 0.0f;
        for (u32 c = 0u; c < chunks; c++) s += part[(u64(hkv) * chunks + c) * SG_D + tid];
        s_mean[tid] = s / float(m);
    }
#else
    (void)part; (void)chunks;
#endif
    prim::block_sync();
#ifdef SAGE_SMOOTH_K
    const float* mean = s_mean;
#else
    const float* mean = nullptr;
#endif
    sage_rows(k + u64(k_off) + u64(hkv) * SG_D, k_stride, m, k0, warp, lane, mean, x, s_amax);
    prim::block_sync();
    float kg[4];
#pragma unroll
    for (u32 t = 0u; t < 4u; t++) kg[t] = sage_kmax(s_amax, t);
    u8* k_dst = out + pk.k + (u64(hkv) * pk.rows + k0) * SG_D + lane * 8u;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 r = warp * 8u + i;
        float inv = sage_inv(kg[(r & 7u) >> 1u]);
        *reinterpret_cast<uint2*>(k_dst + r * SG_D) =
            make_uint2(sage_i8x4(&x[i][0], inv), sage_i8x4(&x[i][4], inv));
    }
    if (tid < 4u) {
        float* ks_dst = reinterpret_cast<float*>(out + pk.ks) + (u64(hkv) * pk.tiles + tile) * 4u;
        ks_dst[tid] = kg[tid] / 127.0f;
    }

    // V rows as BF16, staged or stored as they are.
    u64 vt = u64(hkv) * pk.tiles + tile;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 r = warp * 8u + i;
        float f[8] = {};
        if (k0 + r < m) sage_ld8(v + u64(v_off) + u64(hkv) * SG_D + u64(k0 + r) * v_stride + lane * 8u, f);
        uint4 w = make_uint4(mma::f32x2_to_bf16x2(f[0], f[1]), mma::f32x2_to_bf16x2(f[2], f[3]),
                             mma::f32x2_to_bf16x2(f[4], f[5]), mma::f32x2_to_bf16x2(f[6], f[7]));
#ifdef SAGE_PV_BF16
        *reinterpret_cast<uint4*>(out + pk.v + (vt * SG_BK + r) * SG_D * 2ull + lane * 16u) = w;
#else
        *reinterpret_cast<uint4*>(&sm.v[r][lane * 8u]) = w;
#endif
    }
#ifndef SAGE_PV_BF16
    prim::block_sync();
    // A channel per thread: MX scale per 32 keys.
    u32 c = tid, sc = 0u, words[16];
#pragma unroll
    for (u32 blk = 0u; blk < 2u; blk++) {
        float f[32], amax = 0.0f;
#pragma unroll
        for (u32 u = 0u; u < 32u; u++) {
            f[u] = __uint_as_float(u32(sm.v[blk * 32u + u][c]) << 16u);
            amax = fmaxf(amax, fabsf(f[u]));
        }
        float inv = 1.0f;
        sc |= mma::mx_scale(amax, inv) << (blk << 3u);
#pragma unroll
        for (u32 w = 0u; w < 8u; w++) {
            u32 b = ((w >> 2u) << 4u) + ((w & 3u) << 1u);
            words[blk * 8u + w] = u32(mma::f2_e4m3x2(f[b] * inv, f[b + 1u] * inv))
                                  | (u32(mma::f2_e4m3x2(f[b + 8u] * inv, f[b + 9u] * inv)) << 16u);
        }
    }
    uint4* v_dst = reinterpret_cast<uint4*>(out + pk.v + vt * (SG_BK * SG_D) + c * SG_BK);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        v_dst[i] = make_uint4(words[4u * i], words[4u * i + 1u], words[4u * i + 2u], words[4u * i + 3u]);
    }
    reinterpret_cast<u16*>(out + pk.vs)[vt * SG_D + c] = u16(sc);
#endif
#else
    (void)q; (void)k; (void)v; (void)part; (void)out; (void)scale; (void)m; (void)heads;
    (void)kv_heads; (void)q_stride; (void)q_off; (void)k_stride; (void)k_off; (void)v_stride;
    (void)v_off; (void)chunks;
#endif
}

#endif  // defined(TESSERA_CUDA)
