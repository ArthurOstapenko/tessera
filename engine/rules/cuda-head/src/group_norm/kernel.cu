// Fused NHWC CUDA GroupNorm with optional trailing SiLU activation.

#include <tessera/1/core>

#if defined(TESSERA_CUDA)
using namespace tessera;

namespace {

constexpr u32 GN_THREADS = 256u;
constexpr u32 GN_WARPS = 8u;
constexpr u32 GN_MAX_GROUPS = 64u;

constexpr u32 GN_X_BF16 = 1u << 0u;
constexpr u32 GN_W_BF16 = 1u << 1u;
constexpr u32 GN_B_BF16 = 1u << 2u;
constexpr u32 GN_Y_BF16 = 1u << 3u;
constexpr u32 GN_SILU = 1u << 4u;

#ifndef GN_UNROLL
#define GN_UNROLL 4
#endif

TESSERA_FN float gn_ld1(const void* p, u64 idx, bool bf16) {
    if (bf16) return prim::from_bf16(__ldg(static_cast<const u16*>(p) + idx));
    return __ldg(static_cast<const float*>(p) + idx);
}

TESSERA_FN void gn_st1(void* p, u64 idx, float v, bool bf16) {
    if (bf16) static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

TESSERA_FN void gn_st_cs_u4(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

TESSERA_FN void gn_unpack8(uint4 h, float v[8]) {
    v[0] = __uint_as_float(h.x << 16u);
    v[1] = __uint_as_float(h.x & 0xFFFF0000u);
    v[2] = __uint_as_float(h.y << 16u);
    v[3] = __uint_as_float(h.y & 0xFFFF0000u);
    v[4] = __uint_as_float(h.z << 16u);
    v[5] = __uint_as_float(h.z & 0xFFFF0000u);
    v[6] = __uint_as_float(h.w << 16u);
    v[7] = __uint_as_float(h.w & 0xFFFF0000u);
}

TESSERA_FN uint4 gn_pack8(const float v[8]) {
    return make_uint4(
        prim::to_bf16x2(v[0], v[1]),
        prim::to_bf16x2(v[2], v[3]),
        prim::to_bf16x2(v[4], v[5]),
        prim::to_bf16x2(v[6], v[7]));
}

TESSERA_FN float gn_silu(float x) {
    return x * __frcp_rn(1.0f + __expf(-x));
}

// Chan's parallel variance merge.
TESSERA_FN void gn_merge(float& na, float& ma, float& m2a, float nb, float mb, float m2b) {
    if (nb <= 0.0f) return;
    if (na <= 0.0f) {
        na = nb;
        ma = mb;
        m2a = m2b;
        return;
    }
    float n = na + nb;
    float d = mb - ma;
    float inv_n = __frcp_rn(n);
    ma += d * (nb * inv_n);
    m2a += m2b + d * d * (na * nb * inv_n);
    na = n;
}

TESSERA_FN void gn_finalize_shift(float cnt, float ref, float s1, float s2, float& mean, float& m2) {
    if (cnt <= 0.0f) {
        mean = 0.0f;
        m2 = 0.0f;
        return;
    }
    float inv = __frcp_rn(cnt);
    mean = ref + s1 * inv;
    m2 = fmaxf(0.0f, s2 - s1 * s1 * inv);
}

// Merges tile statistics into group means and inverse spreads.
TESSERA_FN void gn_groups(
    const float* stats, u32 seq, u32 groups, u32 tiles, float eps, float* sm_mean, float* sm_inv) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    const float* seq_stats = stats + u64(seq) * u64(tiles) * u64(groups) * 3ull;
    for (u32 g = warp; g < groups; g += GN_WARPS) {
        float n = 0.0f, mean = 0.0f, m2 = 0.0f;
        for (u32 t = lane; t < tiles; t += 32u) {
            const float* sp = seq_stats + (u64(t) * u64(groups) + u64(g)) * 3ull;
            gn_merge(n, mean, m2, sp[0], sp[1], sp[2]);
        }
#pragma unroll
        for (u32 sh = 16u; sh > 0u; sh >>= 1u) {
            float on = __shfl_down_sync(0xffffffffu, n, sh);
            float om = __shfl_down_sync(0xffffffffu, mean, sh);
            float om2 = __shfl_down_sync(0xffffffffu, m2, sh);
            if (lane < sh) gn_merge(n, mean, m2, on, om, om2);
        }
        if (lane == 0u) {
            sm_mean[g] = mean;
            sm_inv[g] = rsqrtf(((n > 0.0f) ? (m2 / n) : 0.0f) + eps);
        }
    }
    prim::block_sync();
}

}  // namespace

// Pass 1: per-(seq, tile, group) Chan statistics `(n, mean, m2)`.
#define GN_MIN_BLK 4
extern "C" __global__ __launch_bounds__(GN_THREADS, GN_MIN_BLK) void cuda_group_norm_stats_k(
    const void* __restrict__ x,
    float* __restrict__ stats,
    u32 seqs,
    u32 pixels,
    u32 width,
    u32 groups,
    u32 tiles,
    u32 flags) {
    TESSERA_PDL();
    u32 tile = blockIdx.x;
    u32 seq = blockIdx.y;
    if (tile >= tiles || seq >= seqs) return;

    __shared__ float sm_n[512];
    __shared__ float sm_m[512];
    __shared__ float sm_m2[512];

    u32 tid = threadIdx.x;
    u32 per = width / groups;
    u32 p0 = u32((u64(tile) * u64(pixels)) / u64(tiles));
    u32 p1 = u32((u64(tile + 1u) * u64(pixels)) / u64(tiles));
    u64 seq_pix = u64(seq) * u64(pixels);
    bool x_bf16 = (flags & GN_X_BF16) != 0u;
    float* dst = stats + (u64(seq) * u64(tiles) + u64(tile)) * u64(groups) * 3ull;

    u32 vecs8 = width >> 3u;
    bool fast_bf16 = x_bf16 && ((width & 7u) == 0u) && (per == 4u || (per & 7u) == 0u)
                     && (vecs8 <= GN_THREADS) && ((GN_THREADS % vecs8) == 0u);
    if (fast_bf16) {
        const uint4* xu4 = static_cast<const uint4*>(x);
        u32 rows_per_iter = GN_THREADS / vecs8;
        u32 lv = tid % vecs8;
        u32 lr = tid / vecs8;
        if (per == 4u) {
            float cnt0 = 0.0f, ref0 = 0.0f, s1_0 = 0.0f, s2_0 = 0.0f;
            float cnt1 = 0.0f, ref1 = 0.0f, s1_1 = 0.0f, s2_1 = 0.0f;
            for (u32 p = p0 + lr; p < p1; p += rows_per_iter) {
                uint4 h = __ldcs(xu4 + (seq_pix + u64(p)) * u64(vecs8) + u64(lv));
                float v[8];
                gn_unpack8(h, v);
                if (cnt0 == 0.0f) {
                    ref0 = v[0];
                    ref1 = v[4];
                }
                cnt0 += 4.0f;
                cnt1 += 4.0f;
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    float d0 = v[i] - ref0;
                    s1_0 += d0;
                    s2_0 = fmaf(d0, d0, s2_0);
                    float d1 = v[i + 4u] - ref1;
                    s1_1 += d1;
                    s2_1 = fmaf(d1, d1, s2_1);
                }
            }
            float m0, m2_0, m1, m2_1;
            gn_finalize_shift(cnt0, ref0, s1_0, s2_0, m0, m2_0);
            gn_finalize_shift(cnt1, ref1, s1_1, s2_1, m1, m2_1);
            sm_n[tid] = cnt0;
            sm_m[tid] = m0;
            sm_m2[tid] = m2_0;
            sm_n[GN_THREADS + tid] = cnt1;
            sm_m[GN_THREADS + tid] = m1;
            sm_m2[GN_THREADS + tid] = m2_1;
            prim::block_sync();
            if (tid < groups) {
                u32 g = tid;
                u32 glv = g >> 1u;
                u32 hi_off = (g & 1u) ? GN_THREADS : 0u;
                float n = 0.0f, mean = 0.0f, m2 = 0.0f;
                for (u32 r = 0u; r < rows_per_iter; r++) {
                    u32 idx = hi_off + r * vecs8 + glv;
                    gn_merge(n, mean, m2, sm_n[idx], sm_m[idx], sm_m2[idx]);
                }
                dst[g * 3u] = n;
                dst[g * 3u + 1u] = mean;
                dst[g * 3u + 2u] = m2;
            }
            return;
        }
        float cnt = 0.0f, ref = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (u32 p = p0 + lr; p < p1; p += rows_per_iter) {
            uint4 h = __ldcs(xu4 + (seq_pix + u64(p)) * u64(vecs8) + u64(lv));
            float v[8];
            gn_unpack8(h, v);
            if (cnt == 0.0f) ref = v[0];
            cnt += 8.0f;
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) {
                float d = v[i] - ref;
                s1 += d;
                s2 = fmaf(d, d, s2);
            }
        }
        float m0, m2_0;
        gn_finalize_shift(cnt, ref, s1, s2, m0, m2_0);
        sm_n[tid] = cnt;
        sm_m[tid] = m0;
        sm_m2[tid] = m2_0;
        prim::block_sync();
        if (tid < groups) {
            u32 g = tid;
            u32 v_per_g = per >> 3u;
            u32 v0 = g * v_per_g;
            float n = 0.0f, mean = 0.0f, m2 = 0.0f;
            for (u32 r = 0u; r < rows_per_iter; r++) {
                u32 base = r * vecs8 + v0;
                for (u32 dv = 0u; dv < v_per_g; dv++) {
                    u32 idx = base + dv;
                    gn_merge(n, mean, m2, sm_n[idx], sm_m[idx], sm_m2[idx]);
                }
            }
            dst[g * 3u] = n;
            dst[g * 3u + 1u] = mean;
            dst[g * 3u + 2u] = m2;
        }
        return;
    }

    // General F32/BF16 fallback for arbitrary width/per.
    if (tid < groups) {
        dst[tid * 3u] = 0.0f;
        dst[tid * 3u + 1u] = 0.0f;
        dst[tid * 3u + 2u] = 0.0f;
    }
    prim::block_sync();
    for (u32 c0 = 0u; c0 < width; c0 += GN_THREADS) {
        u32 c = c0 + tid;
        float cnt = 0.0f, ref = 0.0f, s1 = 0.0f, s2 = 0.0f;
        if (c < width) {
            for (u32 p = p0; p < p1; p++) {
                float xv = gn_ld1(x, (seq_pix + u64(p)) * u64(width) + u64(c), x_bf16);
                if (cnt == 0.0f) ref = xv;
                cnt += 1.0f;
                float d = xv - ref;
                s1 += d;
                s2 = fmaf(d, d, s2);
            }
        }
        float m0, m2_0;
        gn_finalize_shift(cnt, ref, s1, s2, m0, m2_0);
        sm_n[tid] = cnt;
        sm_m[tid] = m0;
        sm_m2[tid] = m2_0;
        prim::block_sync();
        if (tid < groups) {
            u32 g = tid;
            u32 g_lo = g * per;
            u32 g_hi = g_lo + per;
            u32 lo = (g_lo > c0) ? g_lo : c0;
            u32 hi = (g_hi < c0 + GN_THREADS) ? g_hi : (c0 + GN_THREADS);
            if (hi > width) hi = width;
            float n = dst[g * 3u];
            float mean = dst[g * 3u + 1u];
            float m2 = dst[g * 3u + 2u];
            for (u32 cc = lo; cc < hi; cc++) {
                u32 idx = cc - c0;
                gn_merge(n, mean, m2, sm_n[idx], sm_m[idx], sm_m2[idx]);
            }
            dst[g * 3u] = n;
            dst[g * 3u + 1u] = mean;
            dst[g * 3u + 2u] = m2;
        }
        prim::block_sync();
    }
}

// Pass 2: finalize group stats and apply affine (+ SiLU).
extern "C" __global__ __launch_bounds__(GN_THREADS, GN_MIN_BLK) void cuda_group_norm_apply_k(
    const void* __restrict__ x,
    const float* __restrict__ stats,
    const void* __restrict__ weight,
    const void* __restrict__ bias,
    void* __restrict__ out,
    u32 seqs,
    u32 pixels,
    u32 width,
    u32 groups,
    u32 tiles,
    float eps,
    u32 flags) {
    TESSERA_PDL();
    u32 tile = blockIdx.x;
    u32 seq = blockIdx.y;
    if (tile >= tiles || seq >= seqs) return;

    __shared__ float sm_mean[GN_MAX_GROUPS];
    __shared__ float sm_inv[GN_MAX_GROUPS];

    u32 tid = threadIdx.x;
    gn_groups(stats, seq, groups, tiles, eps, sm_mean, sm_inv);

    u32 per = width / groups;
    u32 p0 = u32((u64(tile) * u64(pixels)) / u64(tiles));
    u32 p1 = u32((u64(tile + 1u) * u64(pixels)) / u64(tiles));
    u64 seq_pix = u64(seq) * u64(pixels);
    bool x_bf16 = (flags & GN_X_BF16) != 0u;
    bool w_bf16 = (flags & GN_W_BF16) != 0u;
    bool b_bf16 = (flags & GN_B_BF16) != 0u;
    bool y_bf16 = (flags & GN_Y_BF16) != 0u;
    bool do_silu = (flags & GN_SILU) != 0u;

    u32 vecs8 = width >> 3u;
    bool fast_bf16 = x_bf16 && y_bf16 && ((width & 7u) == 0u) && (per == 4u || (per & 7u) == 0u)
                     && (vecs8 <= GN_THREADS) && ((GN_THREADS % vecs8) == 0u);
    if (fast_bf16) {
        const uint4* xu4 = static_cast<const uint4*>(x);
        uint4* yu4 = static_cast<uint4*>(out);
        u32 rows_per_iter = GN_THREADS / vecs8;
        u32 lv = tid % vecs8;
        u32 lr = tid / vecs8;
        u32 c_base = lv << 3u;
        float sc[8], off[8];
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            u32 c = c_base + i;
            u32 g = c / per;
            float s = sm_inv[g] * gn_ld1(weight, u64(c), w_bf16);
            sc[i] = s;
            off[i] = gn_ld1(bias, u64(c), b_bf16) - sm_mean[g] * s;
        }
        for (u32 p = p0 + lr; p < p1; p += rows_per_iter) {
            u64 idx = (seq_pix + u64(p)) * u64(vecs8) + u64(lv);
            uint4 h = __ldcs(xu4 + idx);
            float v[8];
            gn_unpack8(h, v);
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) {
                float y = fmaf(v[i], sc[i], off[i]);
                if (do_silu) y = gn_silu(y);
                v[i] = y;
            }
            gn_st_cs_u4(yu4 + idx, gn_pack8(v));
        }
        return;
    }

    for (u32 p = p0; p < p1; p++) {
        u64 row = (seq_pix + u64(p)) * u64(width);
        for (u32 c = tid; c < width; c += GN_THREADS) {
            u32 g = c / per;
            float xv = gn_ld1(x, row + u64(c), x_bf16);
            float y = (xv - sm_mean[g]) * sm_inv[g] * gn_ld1(weight, u64(c), w_bf16)
                      + gn_ld1(bias, u64(c), b_bf16);
            if (do_silu) y = gn_silu(y);
            gn_st1(out, row + u64(c), y, y_bf16);
        }
    }
}

// Per-channel `[scale, shift]` rows, one block per sequence.
extern "C" __global__ __launch_bounds__(GN_THREADS) void cuda_group_norm_coef_k(
    const float* __restrict__ stats,
    const void* __restrict__ weight,
    const void* __restrict__ bias,
    float* __restrict__ coef,
    u32 seqs,
    u32 width,
    u32 groups,
    u32 tiles,
    float eps,
    u32 flags) {
    TESSERA_PDL();
    u32 seq = blockIdx.x;
    if (seq >= seqs) return;
    __shared__ float sm_mean[GN_MAX_GROUPS];
    __shared__ float sm_inv[GN_MAX_GROUPS];
    gn_groups(stats, seq, groups, tiles, eps, sm_mean, sm_inv);
    u32 per = width / groups;
    bool w_bf16 = (flags & GN_W_BF16) != 0u;
    bool b_bf16 = (flags & GN_B_BF16) != 0u;
    float* dst = coef + u64(seq) * 2ull * u64(width);
    for (u32 c = threadIdx.x; c < width; c += GN_THREADS) {
        u32 g = c / per;
        float s = sm_inv[g] * gn_ld1(weight, u64(c), w_bf16);
        dst[c] = s;
        dst[width + c] = gn_ld1(bias, u64(c), b_bf16) - sm_mean[g] * s;
    }
}

// Streams BF16 rows through per-channel scale, shift and SiLU.
extern "C" __global__ __launch_bounds__(GN_THREADS) void cuda_group_norm_scale_k(
    const uint4* __restrict__ x,
    const float* __restrict__ coef,
    uint4* __restrict__ out,
    u32 pixels,
    u32 width,
    u32 flags) {
    TESSERA_PDL();
    u32 seq = blockIdx.y;
    u32 vecs8 = width >> 3u;
    u32 rows = GN_THREADS / vecs8;
    u32 lv = threadIdx.x % vecs8;
    u32 p0 = blockIdx.x * rows * u32(GN_UNROLL) + threadIdx.x / vecs8;
    const float* cf = coef + u64(seq) * 2ull * u64(width) + (lv << 3u);
    float sc[8], off[8];
#pragma unroll
    for (u32 h = 0u; h < 2u; h++) {
        float4 a = __ldg(reinterpret_cast<const float4*>(cf + 4u * h));
        float4 b = __ldg(reinterpret_cast<const float4*>(cf + width + 4u * h));
        sc[4u * h] = a.x; sc[4u * h + 1u] = a.y; sc[4u * h + 2u] = a.z; sc[4u * h + 3u] = a.w;
        off[4u * h] = b.x; off[4u * h + 1u] = b.y; off[4u * h + 2u] = b.z; off[4u * h + 3u] = b.w;
    }
    u64 base = u64(seq) * u64(pixels) * u64(vecs8) + lv;
    uint4 h[GN_UNROLL];
#pragma unroll
    for (u32 u = 0u; u < u32(GN_UNROLL); u++) {
        u32 p = p0 + u * rows;
        h[u] = (p < pixels) ? __ldcs(x + base + u64(p) * vecs8) : make_uint4(0u, 0u, 0u, 0u);
    }
    bool silu = (flags & GN_SILU) != 0u;
#pragma unroll
    for (u32 u = 0u; u < u32(GN_UNROLL); u++) {
        u32 p = p0 + u * rows;
        if (p >= pixels) continue;
        float v[8];
        gn_unpack8(h[u], v);
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            float y = fmaf(v[i], sc[i], off[i]);
            v[i] = silu ? gn_silu(y) : y;
        }
        gn_st_cs_u4(out + base + u64(p) * vecs8, gn_pack8(v));
    }
}

#endif  // defined(TESSERA_CUDA)
