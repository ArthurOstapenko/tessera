// K means, then INT8 Q and K packs with V.

#include <tessera/1/core>
#include <tessera/1/mma>
#include "sage.cuh"

using namespace tessera;
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 SP_WQ_BF16 = 1u << 0u;
constexpr u32 SP_WK_BF16 = 1u << 1u;
constexpr u32 SP_INTERLEAVED = 1u << 2u;

// K means, or MRoPE frequencies and axes.
union SageTab {
    float mean[SG_D];
    struct {
        float invf[SG_D / 2u];
        u32 axis[SG_D / 2u];
    } rope;
};

// The prep block's shared storage: two blocks fit an SM.
struct alignas(16) SagePrepSmem {
    u32 q[4][8][32][4];
    SageTab tab;
#ifndef SAGE_PV_BF16
    u16 v[SG_BK][SG_D];
#endif
};

// 2 pi in three parts, the first exact times turns.
constexpr float SP_PI2_A = 6.28125f;
constexpr float SP_PI2_B = 1.93530717e-3f;
constexpr float SP_PI2_C = 1.02531317e-11f;

// RMSNorm and MRoPE inputs of a fused QKV row.
struct SageRope {
    const void* wq;
    const void* wk;
    const u32* coords;
    u32 axes, s0, s1, s2, flags;
    float theta, eps_q, eps_k;
};

TESSERA_FN float sage_inv(float amax) {
    return amax > 0.0f ? 127.0f / amax : 0.0f;
}

// Eight norm weights of the lane, as floats.
TESSERA_FN void sage_weights(const void* w, bool bf16, u32 lane, float out[8]) {
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        out[j] = bf16 ? __uint_as_float(u32(static_cast<const u16*>(w)[lane * 8u + j]) << 16u)
                      : static_cast<const float*>(w)[lane * 8u + j];
    }
}

// MRoPE axis and inverse frequency of rotation pair `p`.
TESSERA_FN void sage_pair(const SageRope& rp, u32 p, u32& axis, float& invf) {
    u32 sec = p, denom = SG_D;
    axis = 0u;
    if ((rp.flags & SP_INTERLEAVED) != 0u) {
        u32 rem = p % 3u;
        axis = (rem == 1u && p < rp.s1 * 3u) ? 1u : ((rem == 2u && p < rp.s2 * 3u) ? 2u : 0u);
    } else if (p < rp.s0) {
        denom = 2u * rp.s0;
    } else if (p < rp.s0 + rp.s1) {
        axis = 1u;
        sec = p - rp.s0;
        denom = 2u * rp.s1;
    } else {
        axis = 2u;
        sec = p - rp.s0 - rp.s1;
        denom = 2u * rp.s2;
    }
    invf = powf(rp.theta, -float(2u * sec) / float(denom));
}

// Cosines and sines of the lane's eight pairs.
TESSERA_FN void sage_angles(const SagePrepSmem& sm, const SageRope& rp, u32 row, bool live,
                            u32 lane, float cs[8], float sn[8]) {
    float c4[4], s4[4];
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        u32 p = lane * 4u + j, axis = sm.tab.rope.axis[p];
        float pos = (live && axis < rp.axes) ? float(rp.coords[u64(row) * rp.axes + axis]) : 0.0f;
        // Cody-Waite reduction in f32 of the f32 angle.
        float angle = pos * sm.tab.rope.invf[p], turns = rintf(angle * 0.159154943f);
        float red = fmaf(-turns, SP_PI2_A, angle);
        red = fmaf(-turns, SP_PI2_C, fmaf(-turns, SP_PI2_B, red));
        __sincosf(red, &s4[j], &c4[j]);
    }
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        u32 src = ((2u * lane) & 31u) + (j >> 2u);
        cs[j] = __shfl_sync(0xffffffffu, c4[j & 3u], src);
        sn[j] = __shfl_sync(0xffffffffu, s4[j & 3u], src);
    }
}

// RMSNorm, then rotation of channel pairs `c` and `c + 128`.
TESSERA_FN void sage_rotate(float x[8], const float w[8], const float cs[8], const float sn[8],
                            float eps, u32 lane) {
    float ss = 0.0f;
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) ss = fmaf(x[j], x[j], ss);
#pragma unroll
    for (u32 sh = 16u; sh > 0u; sh >>= 1u) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
    float inv = rsqrtf(ss / float(SG_D) + eps);
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        x[j] *= inv * w[j];
        float p = __shfl_xor_sync(0xffffffffu, x[j], 16u);
        x[j] = (lane < 16u) ? (x[j] * cs[j] - p * sn[j]) : (p * sn[j] + x[j] * cs[j]);
    }
}

// Row maximum and the eight INT8 codes of a lane.
TESSERA_FN uint2 sage_codes(const float x[8], float& amax) {
    u32 bad = 0u;
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) bad |= u32((__float_as_uint(x[j]) & 0x7f800000u) == 0x7f800000u);
    amax = sage_wmax(sage_amax8(x));
    // A NaN scale keeps Inf and NaN rows visible.
    amax = __any_sync(0xffffffffu, bad != 0u) ? __uint_as_float(0x7fffffffu) : amax;
    float inv = sage_inv(amax);
    return make_uint2(sage_i8x4(&x[0], inv), sage_i8x4(&x[4], inv));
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

#if SAGE_ON
// Packs one tile of 64 rows of a head.
template <bool ROPE>
TESSERA_FN void sage_tile(const SageIn* q, const SageIn* k, const SageIn* v, const float* part,
                          u8* out, float scale, u32 m, u32 heads, u32 kv_heads, const u32 io[6],
                          u32 chunks, const SageRope& rp) {
    extern __shared__ __align__(16) uint4 sage_dyn[];
    SagePrepSmem& sm = *reinterpret_cast<SagePrepSmem*>(sage_dyn);
    u32 tile = blockIdx.x, hq = blockIdx.y, tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 group = heads / kv_heads, hkv = hq / group, k0 = tile * SG_BK;
    bool kv = hq == hkv * group;
    SagePack pk = sage_pack(m, heads, kv_heads);
    if (ROPE && tid < SG_D / 2u) sage_pair(rp, tid, sm.tab.rope.axis[tid], sm.tab.rope.invf[tid]);
#ifdef SAGE_SMOOTH_K
    if (kv) {
        float s = 0.0f;
        for (u32 c = 0u; c < chunks; c++) s += part[(u64(hkv) * chunks + c) * SG_D + tid];
        sm.tab.mean[tid] = s / float(m);
    }
#else
    (void)part; (void)chunks;
#endif
    prim::block_sync();
    float wq[8] = {}, wk[8] = {}, cs[8] = {}, sn[8] = {};
    if (ROPE) {
        sage_weights(rp.wq, (rp.flags & SP_WQ_BF16) != 0u, lane, wq);
        sage_weights(rp.wk, (rp.flags & SP_WK_BF16) != 0u, lane, wk);
    }
    // The two words of a lane share one k-step.
    u32 ks = lane >> 2u, half = (lane & 3u) >> 1u, t0 = (lane & 1u) << 1u;
    float* qs = reinterpret_cast<float*>(out + pk.qs) + u64(hq) * pk.rows + k0;
    float* kss = reinterpret_cast<float*>(out + pk.ks) + u64(hkv) * pk.rows + k0;
    u8* k_dst = out + pk.k + (u64(hkv) * pk.rows + k0) * SG_D + lane * 8u;
    u64 vt = u64(hkv) * pk.tiles + tile;
#pragma unroll 1
    for (u32 i = 0u; i < 8u; i++) {
        u32 r = warp * 8u + i, row = k0 + r, sr = r & 15u;
        bool live = row < m;
        if (ROPE) sage_angles(sm, rp, row, live, lane, cs, sn);
        float x[8] = {}, amax;
        if (live) sage_ld8(q + u64(io[1]) + u64(hq) * SG_D + u64(row) * io[0] + lane * 8u, x);
        if (ROPE) sage_rotate(x, wq, cs, sn, rp.eps_q, lane);
        uint2 c = sage_codes(x, amax);
        u32 reg = (half << 1u) | (sr >> 3u), base = (sr & 7u) << 2u;
        sm.q[r >> 4u][ks][base + t0][reg] = c.x;
        sm.q[r >> 4u][ks][base + t0 + 1u][reg] = c.y;
        if (lane == 0u) qs[r] = amax * (scale * SG_LOG2E / 127.0f);
        if (!kv) continue;
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) x[j] = 0.0f;
        if (live) sage_ld8(k + u64(io[3]) + u64(hkv) * SG_D + u64(row) * io[2] + lane * 8u, x);
        if (ROPE) sage_rotate(x, wk, cs, sn, rp.eps_k, lane);
#ifdef SAGE_SMOOTH_K
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) x[j] -= live ? sm.tab.mean[lane * 8u + j] : 0.0f;
#endif
        *reinterpret_cast<uint2*>(k_dst + r * SG_D) = sage_codes(x, amax);
        if (lane == 0u) kss[r] = amax / 127.0f;
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) x[j] = 0.0f;
        if (live) sage_ld8(v + u64(io[5]) + u64(hkv) * SG_D + u64(row) * io[4] + lane * 8u, x);
        uint4 w = make_uint4(mma::f32x2_to_bf16x2(x[0], x[1]), mma::f32x2_to_bf16x2(x[2], x[3]),
                             mma::f32x2_to_bf16x2(x[4], x[5]), mma::f32x2_to_bf16x2(x[6], x[7]));
#ifdef SAGE_PV_BF16
        *reinterpret_cast<uint4*>(out + pk.v + (vt * SG_BK + r) * SG_D * 2ull + lane * 16u) = w;
#else
        *reinterpret_cast<uint4*>(&sm.v[r][lane * 8u]) = w;
#endif
    }
    prim::block_sync();
    const uint4* q_src = reinterpret_cast<const uint4*>(&sm.q[0][0][0][0]);
    uint4* q_dst = reinterpret_cast<uint4*>(out + pk.q + (u64(hq) * pk.rows + k0) * SG_D);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) q_dst[tid + i * SG_THREADS] = q_src[tid + i * SG_THREADS];
#ifndef SAGE_PV_BF16
    if (!kv) return;
    // A channel per thread: MX scale per 32 keys.
    u32 ch = tid, sc = 0u, words[16];
#pragma unroll
    for (u32 blk = 0u; blk < 2u; blk++) {
        float f[32], amax = 0.0f;
#pragma unroll
        for (u32 u = 0u; u < 32u; u++) {
            f[u] = __uint_as_float(u32(sm.v[blk * 32u + u][ch]) << 16u);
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
    uint4* v_dst = reinterpret_cast<uint4*>(out + pk.v + vt * (SG_BK * SG_D) + ch * SG_BK);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        v_dst[i] = make_uint4(words[4u * i], words[4u * i + 1u], words[4u * i + 2u], words[4u * i + 3u]);
    }
    reinterpret_cast<u16*>(out + pk.vs)[vt * SG_D + ch] = u16(sc);
#endif
}
#endif  // SAGE_ON

// Packs a tile from separate Q, K and V.
extern "C" __global__ __launch_bounds__(SG_THREADS, SG_PREP_BLOCKS) void sage_prep(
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
    const u32 io[6] = {q_stride, q_off, k_stride, k_off, v_stride, v_off};
    sage_tile<false>(q, k, v, part, out, scale, m, heads, kv_heads, io, chunks, SageRope{});
#else
    (void)q; (void)k; (void)v; (void)part; (void)out; (void)scale; (void)m; (void)heads;
    (void)kv_heads; (void)q_stride; (void)q_off; (void)k_stride; (void)k_off; (void)v_stride;
    (void)v_off; (void)chunks;
    __trap();
#endif
}

// Packs a tile from QKV rows with RMSNorm and MRoPE.
extern "C" __global__ __launch_bounds__(SG_THREADS, SG_PREP_BLOCKS) void sage_prep_rope(
    const SageIn* __restrict__ qkv,
    const void* __restrict__ wq,
    const void* __restrict__ wk,
    const u32* __restrict__ coords,
    u8* __restrict__ out,
    float scale,
    u32 m,
    u32 heads,
    u32 kv_heads,
    u32 stride,
    u32 q_off,
    u32 k_off,
    u32 v_off,
    u32 axes,
    u32 s0,
    u32 s1,
    u32 s2,
    float theta,
    float eps_q,
    float eps_k,
    u32 flags) {
#if SAGE_ON
    TESSERA_PDL();
    const u32 io[6] = {stride, q_off, stride, k_off, stride, v_off};
    SageRope rp{wq, wk, coords, axes, s0, s1, s2, flags, theta, eps_q, eps_k};
    sage_tile<true>(qkv, qkv, qkv, nullptr, out, scale, m, heads, kv_heads, io, 0u, rp);
#else
    (void)qkv; (void)wq; (void)wk; (void)coords; (void)out; (void)scale; (void)m; (void)heads;
    (void)kv_heads; (void)stride; (void)q_off; (void)k_off; (void)v_off; (void)axes; (void)s0;
    (void)s1; (void)s2; (void)theta; (void)eps_q; (void)eps_k; (void)flags;
    __trap();
#endif
}

#endif  // defined(TESSERA_CUDA)
