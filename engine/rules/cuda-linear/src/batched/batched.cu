// Coalesced warp-dot batched matmul CUDA kernels.
#include <tessera/1/core>

#ifndef BM_WARPS
#define BM_WARPS 4u
#endif
#ifndef BM_COLS
#define BM_COLS 4u
#endif
#ifndef BM_MIN_BLK
#define BM_MIN_BLK 4u
#endif

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

constexpr u32 BM_STEP = 128u;

TESSERA_FN float bm_ld1(const void* p, u64 off, bool bf16) {
    return bf16 ? prim::from_bf16(static_cast<const u16*>(p)[off])
                : static_cast<const float*>(p)[off];
}

TESSERA_FN void bm_st1(void* p, u64 off, bool bf16, float v) {
    if (bf16) static_cast<u16*>(p)[off] = prim::to_bf16(v);
    else static_cast<float*>(p)[off] = v;
}

template <bool BF16>
TESSERA_FN float4 bm_ld4(const void* p, u64 off) {
    if constexpr (!BF16) {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + off);
    } else {
        uint2 u = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + off);
        return make_float4(prim::from_bf16(u16(u.x)), prim::from_bf16(u16(u.x >> 16u)),
                           prim::from_bf16(u16(u.y)), prim::from_bf16(u16(u.y >> 16u)));
    }
}

TESSERA_FN float bm_dot4(float4 a, float4 b, float acc) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc))));
}

template <u32 MT, u32 NC, bool X_BF16, bool W_BF16>
TESSERA_FN void bm_step4(
    const void* __restrict__ x, const u64 (&xrow)[MT], const void* __restrict__ w,
    const u64 (&wrow)[NC], u32 off, float (&acc)[NC][MT]) {
    float4 xv[MT];
#pragma unroll
    for (u32 r = 0u; r < MT; r++) xv[r] = bm_ld4<X_BF16>(x, xrow[r] + off);
#pragma unroll
    for (u32 c = 0u; c < NC; c++) {
        float4 wv = bm_ld4<W_BF16>(w, wrow[c] + off);
#pragma unroll
        for (u32 r = 0u; r < MT; r++) acc[c][r] = bm_dot4(xv[r], wv, acc[c][r]);
    }
}

template <u32 MT, u32 NC, bool X_BF16, bool W_BF16>
TESSERA_FN void bm_loop4(
    const void* __restrict__ x, const u64 (&xrow)[MT], const void* __restrict__ w,
    const u64 (&wrow)[NC], u32 k, u32 lane, float (&acc)[NC][MT]) {
    u32 off = lane << 2u;
    for (; off + BM_STEP < k; off += BM_STEP * 2u) {
        bm_step4<MT, NC, X_BF16, W_BF16>(x, xrow, w, wrow, off, acc);
        bm_step4<MT, NC, X_BF16, W_BF16>(x, xrow, w, wrow, off + BM_STEP, acc);
    }
    if (off < k) bm_step4<MT, NC, X_BF16, W_BF16>(x, xrow, w, wrow, off, acc);
}

template <u32 MT, u32 NC>
TESSERA_FN void bm_dot_body(
    const void* __restrict__ x, const void* __restrict__ w, void* __restrict__ out,
    u32 m, u32 n, u32 k, u32 x_div, u32 batches, u32 flags) {
    u32 rtiles = (m + MT - 1u) / MT;
    u32 b = blockIdx.x / rtiles, ty = blockIdx.x - b * rtiles;
    if (b >= batches) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 col0 = (blockIdx.y * BM_WARPS + warp) * NC, r0 = ty * MT;
    if (col0 >= n || r0 >= m) return;

    bool xb = (flags & 1u) != 0u, wb = (flags & 2u) != 0u, yb = (flags & 4u) != 0u;
    u64 wbase = u64(b) * u64(n) * u64(k);
    u64 wrow[NC];
    wrow[0] = wbase + u64(col0) * u64(k);
#pragma unroll
    for (u32 c = 1u; c < NC; c++) wrow[c] = (col0 + c < n) ? (wrow[0] + u64(c) * u64(k)) : wrow[0];

    u64 xrow[MT];
#pragma unroll
    for (u32 r = 0u; r < MT; r++) {
        u64 row = u64(b) * u64(m) + u64(min(r0 + r, m - 1u));
        xrow[r] = (row / u64(x_div)) * u64(k);
    }

    float acc[NC][MT];
#pragma unroll
    for (u32 c = 0u; c < NC; c++)
#pragma unroll
        for (u32 r = 0u; r < MT; r++) acc[c][r] = 0.0f;

    u64 x_al_mask = xb ? 7ull : 15ull;
    u64 w_al_mask = wb ? 7ull : 15ull;
    bool vec = ((k & 3u) == 0u) && ((reinterpret_cast<u64>(x) & x_al_mask) == 0ull) &&
               ((reinterpret_cast<u64>(w) & w_al_mask) == 0ull);
    if (vec) {
        if (!xb && !wb) bm_loop4<MT, NC, false, false>(x, xrow, w, wrow, k, lane, acc);
        else if (xb && wb) bm_loop4<MT, NC, true, true>(x, xrow, w, wrow, k, lane, acc);
        else if (xb) bm_loop4<MT, NC, true, false>(x, xrow, w, wrow, k, lane, acc);
        else bm_loop4<MT, NC, false, true>(x, xrow, w, wrow, k, lane, acc);
    } else {
        for (u32 off = lane; off < k; off += 32u) {
            float xv[MT];
#pragma unroll
            for (u32 r = 0u; r < MT; r++) xv[r] = bm_ld1(x, xrow[r] + off, xb);
#pragma unroll
            for (u32 c = 0u; c < NC; c++) {
                float wv = bm_ld1(w, wrow[c] + off, wb);
#pragma unroll
                for (u32 r = 0u; r < MT; r++) acc[c][r] = fmaf(xv[r], wv, acc[c][r]);
            }
        }
    }

    u64 obase = u64(b) * u64(m) * u64(n);
#pragma unroll
    for (u32 c = 0u; c < NC; c++) {
#pragma unroll
        for (u32 r = 0u; r < MT; r++) {
            float s = acc[c][r];
#pragma unroll
            for (u32 d = 16u; d > 0u; d >>= 1u) s += __shfl_xor_sync(0xffffffffu, s, int(d));
            if (lane == 0u && col0 + c < n && r0 + r < m) {
                bm_st1(out, obase + u64(r0 + r) * u64(n) + u64(col0 + c), yb, s);
            }
        }
    }
}

}  // namespace

#define BM_DOT_ENTRY(NAME, MT)                                                                   \
    extern "C" __global__ __launch_bounds__(BM_WARPS * 32u, BM_MIN_BLK) void NAME(               \
        const void* __restrict__ x, const void* __restrict__ w, void* __restrict__ out, u32 m,   \
        u32 n, u32 k, u32 x_div, u32 batches, u32 flags) {                                       \
        bm_dot_body<MT, BM_COLS>(x, w, out, m, n, k, x_div, batches, flags);                     \
    }

BM_DOT_ENTRY(cuda_batched_dot_m1, 1u)
BM_DOT_ENTRY(cuda_batched_dot_m2, 2u)
BM_DOT_ENTRY(cuda_batched_dot_m4, 4u)

#endif
