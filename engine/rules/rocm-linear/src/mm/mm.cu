// RDNA 3/3.5/4 HIP WMMA GEMM kernels.

#include <tessera/1/core>
#include "common.cuh"
#include <tessera/1/epilogue>
#include "mm_common.cuh"
#include "gfx12.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

// Branchless RNE f32 pair to packed bf16.
TESSERA_FN u32 pack2_bf16_fast(float a, float b) {
    u32 ba = __float_as_uint(a);
    u32 bb = __float_as_uint(b);
    ba += 0x7FFFu + ((ba >> 16u) & 1u);
    bb += 0x7FFFu + ((bb >> 16u) & 1u);
    return __builtin_amdgcn_perm(bb, ba, 0x07060302u);
}

// Clamps finite f32 to f16 range and converts.
TESSERA_FN _Float16 to_f16_safe(float x) {
    return static_cast<_Float16>(fminf(fmaxf(x, -65504.0f), 65504.0f));
}

// Loads FP16 activation tile into LDS.
template <u32 BM, u32 NT>
TESSERA_FN void load_x_tile(const float* x, _Float16 s_xh[BM][40], u32 r0, u32 kb, u32 m, u32 k,
                            u32 tid) {
    typedef _Float16 f16x4 __attribute__((ext_vector_type(4)));
    constexpr u32 RSTEP = NT / 8u;
    u32 tr = tid >> 3u, tc = (tid & 7u) << 2u;
#pragma unroll
    for (u32 s = 0u; s < BM / RSTEP; s++) {
        u32 rl = s * RSTEP + tr, row = r0 + rl, ck = kb + tc;
        float4 v = (row < m && ck < k) ? *reinterpret_cast<const float4*>(x + u64(row) * k + ck)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<f16x4*>(&s_xh[rl][tc]) =
            (f16x4){to_f16_safe(v.x), to_f16_safe(v.y), to_f16_safe(v.z), to_f16_safe(v.w)};
    }
}

// Prefetches FP32 activations for one K=BK BF16 WMMA tile.
template <u32 BM, u32 BK, u32 NT>
TESSERA_FN void fetch_x_bf16(const float* x, float4 rx[BM / (NT / (BK / 4u))], u32 r0, u32 kb,
                             u32 m, u32 k, u32 tid) {
    constexpr u32 XTP = BK / 4u;
    constexpr u32 RSTEP = NT / XTP;
    u32 tr = tid / XTP, tc = (tid & (XTP - 1u)) << 2u;
#pragma unroll
    for (u32 s = 0u; s < BM / RSTEP; s++) {
        u32 row = r0 + s * RSTEP + tr, ck = kb + tc;
        rx[s] = (row < m && ck < k) ? *reinterpret_cast<const float4*>(x + u64(row) * k + ck)
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// Converts prefetched activations to BF16 in XOR-swizzled LDS.
template <u32 BM, u32 BK, u32 NT>
TESSERA_FN void store_x_bf16(const float4 rx[BM / (NT / (BK / 4u))], short s_x[BM][BK], u32 tid) {
    constexpr u32 XTP = BK / 4u;
    constexpr u32 RSTEP = NT / XTP;
    u32 tr = tid / XTP, tc = (tid & (XTP - 1u)) << 2u;
#pragma unroll
    for (u32 s = 0u; s < BM / RSTEP; s++) {
        u32 rl = s * RSTEP + tr;
        u32 sw = bf16_swizzle<BK>(rl);
        *reinterpret_cast<uint2*>(&s_x[rl][tc ^ sw]) =
            make_uint2(pack2_bf16_fast(rx[s].x, rx[s].y), pack2_bf16_fast(rx[s].z, rx[s].w));
    }
}

// Prefetches raw BF16 weights for one K=BK tile.
template <u32 BN, u32 BK, u32 NT>
TESSERA_FN void fetch_w_bf16(const u16* w, uint4 rw[BN / (NT / (BK / 8u))], u32 c0, u32 kb, u32 n,
                             u32 k, u32 tid) {
    constexpr u32 WTP = BK / 8u;
    constexpr u32 CSTEP = NT / WTP;
    u32 wr = tid / WTP, wc = (tid & (WTP - 1u)) << 3u;
#pragma unroll
    for (u32 s = 0u; s < BN / CSTEP; s++) {
        u32 col = c0 + s * CSTEP + wr, ck = kb + wc;
        rw[s] = (col < n && ck < k) ? *reinterpret_cast<const uint4*>(w + u64(col) * k + ck)
                                    : make_uint4(0u, 0u, 0u, 0u);
    }
}

// Writes prefetched BF16 weights into XOR-swizzled LDS.
template <u32 BN, u32 BK, u32 NT>
TESSERA_FN void store_w_bf16(const uint4 rw[BN / (NT / (BK / 8u))], short s_w[BN][BK], u32 tid) {
    constexpr u32 WTP = BK / 8u;
    constexpr u32 CSTEP = NT / WTP;
    u32 wr = tid / WTP, wc = (tid & (WTP - 1u)) << 3u;
#pragma unroll
    for (u32 s = 0u; s < BN / CSTEP; s++) {
        u32 cl = s * CSTEP + wr;
        u32 sw = bf16_swizzle<BK>(cl);
        *reinterpret_cast<uint4*>(&s_w[cl][wc ^ sw]) = rw[s];
    }
}

template <u32 WM, u32 WN, u32 BM, u32 BN, u32 BK>
TESSERA_FN void wmma_bf16_k(const short s_x[BM][BK], const short s_w[BN][BK], u32 wm_id, u32 wn_id,
                            u32 lane, u32 sw, v8f (&acc)[WM][WN]) {
    u32 lane16 = lane & 15u;
#pragma clang loop unroll(disable)
    for (u32 kk = 0u; kk < BK; kk += 16u) {
        bf16_frag wf[WN];
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 lc = (wn_id * WN + ni) * 16u + lane16;
            wf[ni] = load_bf16_frag<BK>(s_w[lc], sw, kk, lane);
        }
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 lr = (wm_id * WM + mi) * 16u + lane16;
            bf16_frag xh = load_bf16_frag<BK>(s_x[lr], sw, kk, lane);
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) {
                acc[mi][ni] = prim::mma_bf16(acc[mi][ni], xh, wf[ni]);
            }
        }
    }
}

// Loads INT4_G32 or Q4_0 weights into FP16 LDS.
template <u32 BN, u32 NT, bool Q4_0>
TESSERA_FN void load_w_int4(const u8* w, _Float16 s_w[BN][40], u32 c0, u32 g, u32 ng, u32 n,
                            u32 tid) {
    constexpr u32 TPC = NT / BN, ELEMS = 32u / TPC;
    u32 cl = tid / TPC, part = tid % TPC, col = c0 + cl;
    _Float16* wd = &s_w[cl][part * ELEMS];
    if (col < n) {
        const u16* b16 = reinterpret_cast<const u16*>(w + (u64(col) * ng + g) * 18u);
        _Float16 hsc = __builtin_bit_cast(_Float16, b16[0]);
        const u16* qp = b16 + 1u + part * (ELEMS / 4u);
#pragma unroll
        for (u32 q = 0u; q < ELEMS / 4u; q++) {
            u32 w2 = qp[q], n0 = (part * (ELEMS / 4u) + q) * 4u;
#pragma unroll
            for (u32 s = 0u; s < 4u; s++) {
                s_w[cl][int4_elem<Q4_0>(n0 + s)] = hsc * static_cast<_Float16>(int4_nib(w2, s));
            }
        }
    } else {
#pragma unroll
        for (u32 i = 0u; i < ELEMS; i++) wd[i] = static_cast<_Float16>(0.0f);
    }
}

#if !defined(__GFX12__)
// Pipelined BK=64 BF16-WMMA GEMM for MXFP8 on RDNA 3/3.5.
template <u32 BM, u32 BN, u32 NT, bool SPLIT>
TESSERA_FN void mm_mxfp8_k64_g11_run(const float* __restrict__ x, const u8* __restrict__ w,
                                     const float* other, const u8* bias_p, float* __restrict__ y,
                                     u32 m, u32 n, u32 k, u32 mode, u32 ks) {
    static_assert(NT == BN * 2u);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, bm, bn, split;
    swizzle_cta<BM, SPLIT, 3u>(ks, bm, bn, split);
    u32 r0 = bm * BM, c0 = bn * BN, ng = k >> 5u;
    u32 g0 = SPLIT ? (split * ng) / ks : 0u, g1 = SPLIT ? ((split + 1u) * ng) / ks : ng;

    constexpr u32 WN_W = (BM == 16u || BN == 128u) ? 4u : 2u;
    constexpr u32 WM = BM / ((NT / 32u / WN_W) * 16u), WN = BN / (WN_W * 16u);
    u32 wm_id = warp / WN_W, wn_id = warp % WN_W, sw = bf16_swizzle<64u>(lane & 15u);
    u32 cl = tid >> 1u, part = tid & 1u, col = c0 + cl, k0 = part << 5u;
    u32 rsw = bf16_swizzle<64u>(cl);
    v8f acc[WM][WN] = {};
    alignas(16) __shared__ short s_x[BM][64];
    alignas(16) __shared__ short s_w[BN][64];

    if (g0 < g1) {
        bool full_m = (r0 + BM <= m), full_n = (c0 + BN <= n);
        float4 rx[BM / (NT / 16u)];
        uint4 rw0, rw1;
        u8 rw_sc = 0u;
        auto fetch = [&](u32 gb) {
            fetch_x_fast<BM, 64u, NT>(x, rx, r0, gb << 5u, m, k, tid, full_m);
            u32 g = gb + part;
            if ((full_n && gb + 2u <= g1) || (col < n && g < g1)) {
                const u8* bp = w + (u64(col) * ng + g) * 33u;
                rw_sc = bp[0];
                __builtin_memcpy(&rw0, bp + 1u, 16u);
                __builtin_memcpy(&rw1, bp + 17u, 16u);
            } else {
                rw_sc = 0u;
                rw0 = rw1 = make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto store = [&]() {
            store_x_bf16<BM, 64u, NT>(rx, s_x, tid);
            float sc = __uint_as_float(u32(rw_sc) << 23u);
            u32 ws[8] = {rw0.x, rw0.y, rw0.z, rw0.w, rw1.x, rw1.y, rw1.z, rw1.w};
#pragma unroll
            for (u32 q = 0u; q < 4u; q++) {
                float4 a = prim::from_e4m3x4(ws[q * 2u]);
                float4 b = prim::from_e4m3x4(ws[q * 2u + 1u]);
                u32 p0 = __builtin_amdgcn_perm(__float_as_uint(a.y * sc),
                                               __float_as_uint(a.x * sc), 0x07060302u);
                u32 p1 = __builtin_amdgcn_perm(__float_as_uint(a.w * sc),
                                               __float_as_uint(a.z * sc), 0x07060302u);
                u32 p2 = __builtin_amdgcn_perm(__float_as_uint(b.y * sc),
                                               __float_as_uint(b.x * sc), 0x07060302u);
                u32 p3 = __builtin_amdgcn_perm(__float_as_uint(b.w * sc),
                                               __float_as_uint(b.z * sc), 0x07060302u);
                *reinterpret_cast<uint4*>(&s_w[cl][(k0 + q * 8u) ^ rsw]) =
                    make_uint4(p0, p1, p2, p3);
            }
        };
        fetch(g0);
        store();
        lds_sync();
        for (u32 g = g0; g < g1; g += 2u) {
            if (g + 2u < g1) fetch(g + 2u);
            wmma_bf16_k<WM, WN, BM, BN, 64u>(s_x, s_w, wm_id, wn_id, lane, sw, acc);
            if (g + 2u < g1) {
                lds_sync();
                store();
                lds_sync();
            }
        }
    }
    store_wmma_grid<WM, WN, SPLIT>(acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n, mode, split,
                                   lane);
}
#endif

template <u32 BM, u32 BN, u32 BK, u32 NT, bool SPLIT, bool DBUF, u32 GRP>
TESSERA_FN void rocm_mm_bf16_run(const float* __restrict__ x, const u16* __restrict__ w,
                                 const float* __restrict__ other, const u8* __restrict__ bias_p,
                                 float* __restrict__ y, u32 m, u32 n, u32 k, u32 mode, u32 ks) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 bm, bn, split;
    swizzle_cta<BM, SPLIT, GRP, 2u>(ks, bm, bn, split);
    u32 r0 = bm * BM;
    u32 c0 = bn * BN;
    u32 k_chunks = (k + BK - 1u) / BK;
    u32 step0 = SPLIT ? (split * k_chunks) / ks : 0u;
    u32 step1 = SPLIT ? ((split + 1u) * k_chunks) / ks : k_chunks;

    constexpr u32 WARPS = NT / 32u;
    constexpr u32 WN_W = (BN == 256u) ? 8u : ((BM <= 32u || BN == 128u) ? 4u : 2u);
    constexpr u32 WM_W = WARPS / WN_W;
    constexpr u32 WM = BM / (WM_W * 16u);
    constexpr u32 WN = BN / (WN_W * 16u);
    u32 wm_id = warp / WN_W;
    u32 wn_id = warp % WN_W;

    v8f acc[WM][WN] = {};

    u32 lane16 = lane & 15u;
    u32 sw = bf16_swizzle<BK>(lane16);
    constexpr u32 BUFS = DBUF ? 2u : 1u;
    alignas(16) __shared__ short s_x[BUFS][BM][BK];
    alignas(16) __shared__ short s_w[BUFS][BN][BK];

    if (step0 < step1) {
        float4 rx[BM / (NT / (BK / 4u))];
        uint4 rw[BN / (NT / (BK / 8u))];
        u32 kb0 = step0 * BK;
        fetch_x_bf16<BM, BK, NT>(x, rx, r0, kb0, m, k, tid);
        fetch_w_bf16<BN, BK, NT>(w, rw, c0, kb0, n, k, tid);
        store_x_bf16<BM, BK, NT>(rx, s_x[0], tid);
        store_w_bf16<BN, BK, NT>(rw, s_w[0], tid);
        lds_sync();
        u32 cur = 0u;
        for (u32 st = step0; st < step1; st++) {
            u32 nxt = DBUF ? (cur ^ 1u) : 0u;
            if (st + 1u < step1) {
                u32 kb = (st + 1u) * BK;
                fetch_x_bf16<BM, BK, NT>(x, rx, r0, kb, m, k, tid);
                fetch_w_bf16<BN, BK, NT>(w, rw, c0, kb, n, k, tid);
            }
            wmma_bf16_k<WM, WN, BM, BN, BK>(s_x[cur], s_w[cur], wm_id, wn_id, lane, sw, acc);
            if (st + 1u < step1) {
                if constexpr (!DBUF) lds_sync();
                store_x_bf16<BM, BK, NT>(rx, s_x[nxt], tid);
                store_w_bf16<BN, BK, NT>(rw, s_w[nxt], tid);
                lds_sync();
            }
            cur = nxt;
        }
    }

    store_wmma_grid<WM, WN, SPLIT, (!SPLIT && BM >= 64u && BN >= 128u)>(
        acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n, mode, split, lane);
}

template <u32 WM, u32 WN, u32 BM, u32 BN>
TESSERA_FN void wmma_blk_k32(const _Float16 (&s_xh)[BM][40], const _Float16 (&s_w)[BN][40],
                             u32 wm_id, u32 wn_id, u32 lane, v8f (&dst)[WM][WN]) {
    u32 lane16 = lane & 15u, koff = prim::wmma_koff(lane);
#pragma unroll
    for (u32 kk = 0u; kk < 32u; kk += 16u) {
        f16_frag xh[WM], wf[WN];
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            xh[mi] = *reinterpret_cast<const f16_frag*>(&s_xh[(wm_id * WM + mi) * 16u + lane16][kk + koff]);
        }
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            wf[ni] = *reinterpret_cast<const f16_frag*>(&s_w[(wn_id * WN + ni) * 16u + lane16][kk + koff]);
        }
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) dst[mi][ni] = prim::mma_f16(dst[mi][ni], xh[mi], wf[ni]);
        }
    }
}

template <bool IS_MXFP8, u32 BM, u32 BN, u32 NT, bool SPLIT, bool Q4_0>
TESSERA_FN void rocm_mm_blk_run(const float* x, const u8* w, const float* other, const u8* bias_p,
                                float* y, u32 m, u32 n, u32 k, u32 mode, u32 ks) {
#if defined(__GFX12__)
    if constexpr (IS_MXFP8) {
        mm_mxfp8_g12_run<BM, BN, NT, SPLIT>(x, w, other, bias_p, y, m, n, k, mode, ks);
    } else {
        mm_int4_k64_run<BM, BN, NT, SPLIT, Q4_0>(x, w, other, bias_p, y, m, n, k, mode, ks);
    }
#else
    if constexpr (IS_MXFP8) {
        mm_mxfp8_k64_g11_run<BM, BN, NT, SPLIT>(x, w, other, bias_p, y, m, n, k, mode, ks);
    } else {
        u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, bx = blockIdx.x;
        u32 bn = SPLIT ? bx / ks : bx, split = SPLIT ? bx - bn * ks : 0u;
        u32 r0 = blockIdx.y * BM, c0 = bn * BN, ng = k >> 5u;
        u32 g0 = SPLIT ? (split * ng) / ks : 0u, g1 = SPLIT ? ((split + 1u) * ng) / ks : ng;

        alignas(16) __shared__ _Float16 s_xh[BM][40];
        alignas(16) __shared__ _Float16 s_w[BN][40];

        constexpr u32 WARPS_N = (BN == 128u) ? 4u : 2u;
        constexpr u32 WM = BM / ((NT / 32u / WARPS_N) * 16u), WN = BN / (WARPS_N * 16u);
        u32 wm_id = warp / WARPS_N, wn_id = warp % WARPS_N;
        v8f acc[WM][WN] = {};

        for (u32 g = g0; g < g1; g++) {
            load_x_tile<BM, NT>(x, s_xh, r0, g << 5u, m, k, tid);
            load_w_int4<BN, NT, Q4_0>(w, s_w, c0, g, ng, n, tid);
            prim::block_sync();
            wmma_blk_k32<WM, WN, BM, BN>(s_xh, s_w, wm_id, wn_id, lane, acc);
            prim::block_sync();
        }
        store_wmma_grid<WM, WN, SPLIT>(acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n, mode,
                                       split, lane);
    }
#endif
}

template <u32 RN>
TESSERA_FN void mv_load_w(const u16* __restrict__ w, u32 c0, u32 n, u32 k, u32 kk,
                          uint4 (&wv)[RN]) {
#pragma unroll
    for (u32 r = 0u; r < RN; r++) {
        wv[r] = (c0 + r < n) ? *reinterpret_cast<const uint4*>(w + u64(c0 + r) * k + kk)
                             : make_uint4(0u, 0u, 0u, 0u);
    }
}

template <u32 M_TILE, u32 RN>
TESSERA_FN void mv_fma(const float* __restrict__ x, u32 k, u32 kk, const uint4 (&wv)[RN],
                       float (&acc)[RN][M_TILE]) {
    float4 xa[M_TILE], xb[M_TILE];
#pragma unroll
    for (u32 mi = 0u; mi < M_TILE; mi++) {
        const float* xp = x + u64(mi) * k + kk;
        xa[mi] = *reinterpret_cast<const float4*>(xp);
        xb[mi] = *reinterpret_cast<const float4*>(xp + 4u);
    }
#pragma unroll
    for (u32 r = 0u; r < RN; r++) {
        float wf[8];
        unpack8_bf16(wv[r], wf);
#pragma unroll
        for (u32 mi = 0u; mi < M_TILE; mi++) {
            acc[r][mi] = fma8(acc[r][mi], wf, xa[mi], xb[mi]);
        }
    }
}

template <u32 M_TILE, u32 RN, u32 G, u32 NW, u32 U, bool SPLIT>
TESSERA_FN void rocm_mm_bf16_mv_run(const float* __restrict__ x, const u16* __restrict__ w,
                                    const float* __restrict__ other, const u8* __restrict__ bias_p,
                                    float* __restrict__ y, u32 m, u32 n, u32 k, u32 mode, u32 ks) {
    constexpr u32 STEP = NW * 32u;
    constexpr u32 RG = RN * G;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, bx = blockIdx.x;
    u32 bn0 = SPLIT ? bx / ks : bx, split = SPLIT ? bx - bn0 * ks : 0u;
    u32 bn_step = SPLIT ? (gridDim.x / ks) : gridDim.x;
    u32 g = warp / NW, w_in = warp % NW;
    u32 k8 = k >> 3u;
    u32 s0 = SPLIT ? (split * k8) / ks : 0u;
    u32 s1 = SPLIT ? ((split + 1u) * k8) / ks : k8;
    __shared__ float sm[NW > 1u ? G : 1u][RN][M_TILE][NW > 1u ? NW : 1u];
    for (u32 bn = bn0; bn * RG < n; bn += bn_step) {
        u32 c0 = bn * RG + g * RN;
        if (c0 < n) {
            float acc[RN][M_TILE] = {};
            u32 idx = s0 + w_in * 32u + lane;
            if constexpr (U > 1u) {
                for (; idx + (U - 1u) * STEP < s1; idx += U * STEP) {
                    uint4 wv[U][RN];
#pragma unroll
                    for (u32 u = 0u; u < U; u++) {
                        mv_load_w<RN>(w, c0, n, k, (idx + u * STEP) << 3u, wv[u]);
                    }
#pragma unroll
                    for (u32 u = 0u; u < U; u++) {
                        mv_fma<M_TILE, RN>(x, k, (idx + u * STEP) << 3u, wv[u], acc);
                    }
                }
            }
            for (; idx < s1; idx += STEP) {
                uint4 wv[RN];
                mv_load_w<RN>(w, c0, n, k, idx << 3u, wv);
                mv_fma<M_TILE, RN>(x, k, idx << 3u, wv, acc);
            }
            if constexpr (NW > 1u) {
#pragma unroll
                for (u32 r = 0u; r < RN; r++) {
                    if (c0 + r >= n) continue;
#pragma unroll
                    for (u32 mi = 0u; mi < M_TILE; mi++) {
                        if (mi >= m) continue;
                        float v = wave_sum(acc[r][mi]);
                        if (lane == 0u) sm[g][r][mi][w_in] = v;
                    }
                }
            } else {
                float v_my = 0.0f;
#pragma unroll
                for (u32 r = 0u; r < RN; r++) {
                    if (c0 + r >= n) continue;
#pragma unroll
                    for (u32 mi = 0u; mi < M_TILE; mi++) {
                        if (mi >= m) continue;
                        float v = wave_sum(acc[r][mi]);
                        if (lane == r * M_TILE + mi) v_my = v;
                    }
                }
                if (lane < RN * M_TILE) {
                    u32 r = lane / M_TILE, mi = lane % M_TILE;
                    u32 col = c0 + r;
                    if (col < n && mi < m) {
                        if constexpr (SPLIT) {
                            y[(u64(split) * m + mi) * n + col] = v_my;
                        } else {
                            float bv = (mode != 0u) ? load_mm_bias(mode, other, bias_p, col) : 0.0f;
                            u64 out_i = u64(mi) * n + col;
                            y[out_i] = (mode == 0u)
                                           ? v_my
                                           : mm_act_val(v_my, epi::code(mode), bv, other, out_i);
                        }
                    }
                }
            }
        }
        if constexpr (NW > 1u) {
            prim::block_sync();
            if (w_in == 0u && lane < RN * M_TILE) {
                u32 r = lane / M_TILE, mi = lane % M_TILE;
                u32 col = c0 + r;
                if (col < n && mi < m) {
                    float tot = 0.0f;
#pragma unroll
                    for (u32 i = 0u; i < NW; i++) tot += sm[g][r][mi][i];
                    if constexpr (SPLIT) {
                        y[(u64(split) * m + mi) * n + col] = tot;
                    } else {
                        float bv = (mode != 0u) ? load_mm_bias(mode, other, bias_p, col) : 0.0f;
                        u64 out_i = u64(mi) * n + col;
                        y[out_i] =
                            (mode == 0u) ? tot : mm_act_val(tot, epi::code(mode), bv, other, out_i);
                    }
                }
            }
            if ((bn + bn_step) * RG < n) prim::block_sync();
        }
    }
}

// Narrow-N BF16 matmul: one 256-thread WG per X row.
TESSERA_FN void rocm_mm_bf16_narrow_n_run(
    const float* __restrict__ x, const u16* __restrict__ w, const float* __restrict__ other,
    const u8* __restrict__ bias_p, float* __restrict__ y, u32 m, u32 n, u32 k, u32 mode) {
    constexpr u32 MAX_N = 4u, NW = 8u, STEP = NW * 32u * 8u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    __shared__ float sm[MAX_N][NW];
    for (u32 row = blockIdx.x; row < m; row += gridDim.x) {
        const float* xr = x + u64(row) * k;
        float acc[MAX_N] = {};
        for (u32 kk = (warp * 32u + lane) * 8u; kk < k; kk += STEP) {
            float4 x0 = *reinterpret_cast<const float4*>(xr + kk);
            float4 x1 = *reinterpret_cast<const float4*>(xr + kk + 4u);
#pragma unroll
            for (u32 col = 0u; col < MAX_N; col++) {
                if (col < n) {
                    float wf[8];
                    unpack8_bf16(*reinterpret_cast<const uint4*>(w + u64(col) * k + kk), wf);
                    acc[col] = fma8(acc[col], wf, x0, x1);
                }
            }
        }
#pragma unroll
        for (u32 col = 0u; col < MAX_N; col++) {
            if (col < n) {
                float v = wave_sum(acc[col]);
                if (lane == 0u) sm[col][warp] = v;
            }
        }
        prim::block_sync();
        if (warp == 0u && lane < n) {
            float tot = 0.0f;
#pragma unroll
            for (u32 i = 0u; i < NW; i++) tot += sm[lane][i];
            u64 out_i = u64(row) * n + lane;
            y[out_i] = (mode == 0u) ? tot : apply_mm_act(tot, mode, other, bias_p, out_i, lane);
        }
        if (row + gridDim.x < m) prim::block_sync();
    }
}

// K=128 FP16-WMMA GEMM for INT4_G32 or Q4_0, BN=64.
template <u32 BM, bool SPLIT, bool Q4_0>
TESSERA_FN void rocm_mm_int4_k128_run(const float* x, const u8* w, const float* other,
                                      const u8* bias_p, float* y, u32 m, u32 n, u32 k, u32 mode,
                                      u32 ks) {
#if defined(__GFX12__)
    mm_int4_k128_g12<BM, SPLIT, Q4_0>(x, w, other, bias_p, y, m, n, k, mode, ks);
    return;
#endif
    typedef _Float16 f16x4 __attribute__((ext_vector_type(4)));
    constexpr u32 BN = 64u, BK = 128u, WM = BM / 16u;
    // Nibble step per lane, and the second f16x4 start nibble.
    constexpr u32 STEP = Q4_0 ? 2u : 1u;
    constexpr u32 HI = Q4_0 ? 1u : 4u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, lane16 = lane & 15u;
    u32 bx = blockIdx.x, bn = SPLIT ? bx / ks : bx, split = SPLIT ? bx - bn * ks : 0u;
    u32 c0 = bn * BN, r0 = blockIdx.y * BM, ng = k >> 5u, k_chunks = (ng + 3u) >> 2u;
    u32 s0 = SPLIT ? (split * k_chunks) / ks : 0u;
    u32 s1 = SPLIT ? ((split + 1u) * k_chunks) / ks : k_chunks;
    alignas(16) __shared__ _Float16 s_x[BM][BK];
    alignas(16) __shared__ _Float16 s_w[BN][BK];
    v8f acc[WM][1] = {};
    u32 sw = bf16_swizzle<BK>(lane16);
    u32 tr = tid >> 5u, tc = (tid & 31u) << 2u;
    for (u32 ch = s0; ch < s1; ch++) {
        u32 g0 = ch * 4u, kb = g0 << 5u;
#pragma unroll
        for (u32 s = 0u; s < BM / 4u; s++) {
            u32 rl = s * 4u + tr, row = r0 + rl;
            float4 v = (row < m && kb + tc < k)
                           ? *reinterpret_cast<const float4*>(x + u64(row) * k + kb + tc)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<f16x4*>(&s_x[rl][tc ^ bf16_swizzle<BK>(rl)]) =
                (f16x4){to_f16_safe(v.x), to_f16_safe(v.y), to_f16_safe(v.z), to_f16_safe(v.w)};
        }
#pragma unroll
        for (u32 p = 0u; p < 2u; p++) {
            u32 gid = p * 128u + tid, cl = gid >> 2u, gi = gid & 3u, col = c0 + cl, g = g0 + gi;
            u32 rsw = bf16_swizzle<BK>(cl), k0 = gi << 5u;
            if (col < n && g < ng) {
                const u16* b16 = reinterpret_cast<const u16*>(w + (u64(col) * ng + g) * 18u);
                _Float16 hsc = __builtin_bit_cast(_Float16, b16[0]);
#pragma unroll
                for (u32 q = 0u; q < 4u; q++) {
                    u32 w4 = u32(b16[1u + q * 2u]) | (u32(b16[2u + q * 2u]) << 16u);
                    f16x4 lo = {hsc * _Float16(int4_nib(w4, 0u)),
                                hsc * _Float16(int4_nib(w4, STEP)),
                                hsc * _Float16(int4_nib(w4, 2u * STEP)),
                                hsc * _Float16(int4_nib(w4, 3u * STEP))};
                    f16x4 hi = {hsc * _Float16(int4_nib(w4, HI)),
                                hsc * _Float16(int4_nib(w4, HI + STEP)),
                                hsc * _Float16(int4_nib(w4, HI + 2u * STEP)),
                                hsc * _Float16(int4_nib(w4, HI + 3u * STEP))};
                    u32 at_lo = k0 + int4_elem<Q4_0>(q * 8u);
                    u32 at_hi = k0 + int4_elem<Q4_0>(q * 8u + HI);
                    *reinterpret_cast<f16x4*>(&s_w[cl][at_lo ^ rsw]) = lo;
                    *reinterpret_cast<f16x4*>(&s_w[cl][at_hi ^ rsw]) = hi;
                }
            } else {
#pragma unroll
                for (u32 q = 0u; q < 8u; q++) {
                    *reinterpret_cast<f16x4*>(&s_w[cl][(k0 + q * 4u) ^ rsw]) = (f16x4){0, 0, 0, 0};
                }
            }
        }
        lds_sync();
#pragma clang loop unroll(disable)
        for (u32 kk = 0u; kk < BK; kk += 16u) {
            f16_frag wf = load_bf16_frag<BK, f16_frag>(s_w[warp * 16u + lane16], sw, kk, lane);
#pragma unroll
            for (u32 mi = 0u; mi < WM; mi++) {
                f16_frag xh = load_bf16_frag<BK, f16_frag>(s_x[mi * 16u + lane16], sw, kk, lane);
                acc[mi][0] = prim::mma_f16(acc[mi][0], xh, wf);
            }
        }
        lds_sync();
    }
    store_wmma_grid<WM, 1u, SPLIT>(acc, other, bias_p, y, r0, c0, 0u, warp, m, n, mode, split, lane);
}

template <bool SPLIT>
TESSERA_FN void rocm_mm_f32_run(const float* x, const float* w, const float* other,
                                const u8* bias_p, float* y, u32 m, u32 n, u32 k, u32 mode,
                                u32 ks) {
    constexpr u32 BM = 32u, BN = 32u, BK = 32u;
    u32 tid = threadIdx.x, ty = tid >> 3u, tx = tid & 7u, tc = tx << 2u;
    u32 bx = blockIdx.x, bn = SPLIT ? bx / ks : bx, split = SPLIT ? bx - bn * ks : 0u;
    u32 c0 = bn * BN, r0 = blockIdx.y * BM;
    u32 k_tiles = (k + BK - 1u) >> 5u;
    u32 t0 = SPLIT ? (split * k_tiles) / ks : 0u;
    u32 t1 = SPLIT ? ((split + 1u) * k_tiles) / ks : k_tiles;

    __shared__ float s_x[BM][BK + 1u];
    __shared__ float s_w[BN][BK + 1u];
    float acc[2][4] = {};

    for (u32 t = t0; t < t1; t++) {
        u32 kb = t << 5u;
#pragma unroll
        for (u32 s = 0u; s < 2u; s++) {
            u32 rl = ty + s * 16u, row = r0 + rl;
            float4 xv = (row < m && kb + tc < k)
                            ? *reinterpret_cast<const float4*>(x + u64(row) * k + kb + tc)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_x[rl][tc] = xv.x;
            s_x[rl][tc + 1u] = xv.y;
            s_x[rl][tc + 2u] = xv.z;
            s_x[rl][tc + 3u] = xv.w;

            u32 cl = ty + s * 16u, col = c0 + cl;
            float4 wv = (col < n && kb + tc < k)
                            ? *reinterpret_cast<const float4*>(w + u64(col) * k + kb + tc)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_w[cl][tc] = wv.x;
            s_w[cl][tc + 1u] = wv.y;
            s_w[cl][tc + 2u] = wv.z;
            s_w[cl][tc + 3u] = wv.w;
        }
        prim::block_sync();
#pragma unroll 4
        for (u32 kk = 0u; kk < BK; kk++) {
            float x0 = s_x[ty][kk], x1 = s_x[ty + 16u][kk];
            float w0 = s_w[tc][kk], w1 = s_w[tc + 1u][kk];
            float w2 = s_w[tc + 2u][kk], w3 = s_w[tc + 3u][kk];
            acc[0][0] = fmaf(x0, w0, acc[0][0]);
            acc[0][1] = fmaf(x0, w1, acc[0][1]);
            acc[0][2] = fmaf(x0, w2, acc[0][2]);
            acc[0][3] = fmaf(x0, w3, acc[0][3]);
            acc[1][0] = fmaf(x1, w0, acc[1][0]);
            acc[1][1] = fmaf(x1, w1, acc[1][1]);
            acc[1][2] = fmaf(x1, w2, acc[1][2]);
            acc[1][3] = fmaf(x1, w3, acc[1][3]);
        }
        prim::block_sync();
    }

    u64 plane = u64(m) * n;
#pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        u32 row = r0 + ty + i * 16u;
        if (row >= m) continue;
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 col = c0 + tc + j;
            if (col >= n) continue;
            u64 idx = u64(row) * n + col;
            if (SPLIT) {
                y[u64(split) * plane + idx] = acc[i][j];
            } else {
                y[idx] = apply_mm_act(acc[i][j], mode, other, bias_p, idx, col);
            }
        }
    }
}

}  // namespace

#define ROCM_MM_K128_THREADS 128
#define ROCM_MM_F32_THREADS 128
#define ROCM_MM_RED_THREADS 256
#ifdef ROCM_MM_WAVES
#define ROCM_MM_BOUNDS(NT) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(ROCM_MM_WAVES, 16)))
#define ROCM_MM_BF16_BOUNDS(NT, MINW) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(ROCM_MM_WAVES, 16)))
#else
#define ROCM_MM_BOUNDS(NT) __launch_bounds__(NT)
#define ROCM_MM_BF16_BOUNDS(NT, MINW) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(MINW, 16)))
#endif
#ifdef ROCM_MM_RED_WAVES
#define ROCM_MM_RED_BOUNDS                                                                   \
    __launch_bounds__(ROCM_MM_RED_THREADS)                                                   \
        __attribute__((amdgpu_waves_per_eu(ROCM_MM_RED_WAVES, 16)))
#else
#define ROCM_MM_RED_BOUNDS __launch_bounds__(ROCM_MM_RED_THREADS)
#endif

#define ROCM_MM_BF16_MV_PAIR(NAME, SK_NAME, MT, RN, G, NW, U)                                \
    extern "C" __global__ ROCM_MM_BOUNDS((G) * (NW) * 32) void NAME(                         \
        const float* x, const u16* w, const float* other, const u8* bias_p, float* y, u32 m, \
        u32 n, u32 k, u32 mode, u32 ks) {                                                    \
        rocm_mm_bf16_mv_run<MT, RN, G, NW, U, false>(x, w, other, bias_p, y, m, n, k, mode,  \
                                                     ks);                                    \
    }                                                                                        \
    extern "C" __global__ ROCM_MM_BOUNDS((G) * (NW) * 32) void SK_NAME(                      \
        const float* x, const u16* w, const float* other, const u8* bias_p, float* y, u32 m, \
        u32 n, u32 k, u32 mode, u32 ks) {                                                    \
        rocm_mm_bf16_mv_run<MT, RN, G, NW, U, true>(x, w, other, bias_p, y, m, n, k, mode,   \
                                                    ks);                                     \
    }

#define ROCM_MM_BF16_MV_SET(PRE, MT)                                          \
    ROCM_MM_BF16_MV_PAIR(PRE##_w8r4, PRE##_w8r4_sk, MT, 4u, 1u, 8u, 1u)       \
    ROCM_MM_BF16_MV_PAIR(PRE##_w8, PRE##_w8_sk, MT, 1u, 1u, 8u, 2u)           \
    ROCM_MM_BF16_MV_PAIR(PRE##_w4, PRE##_w4_sk, MT, 1u, 1u, 4u, 1u)           \
    ROCM_MM_BF16_MV_PAIR(PRE##_w2, PRE##_w2_sk, MT, 1u, 2u, 2u, 1u)           \
    ROCM_MM_BF16_MV_PAIR(PRE##_w1, PRE##_w1_sk, MT, 1u, 4u, 1u, 1u)

ROCM_MM_BF16_MV_SET(rocm_mm_bf16_mv2, 2u)
ROCM_MM_BF16_MV_SET(rocm_mm_bf16_mv3, 3u)
ROCM_MM_BF16_MV_SET(rocm_mm_bf16_mv4, 4u)
#undef ROCM_MM_BF16_MV_SET
#undef ROCM_MM_BF16_MV_PAIR

extern "C" __global__ ROCM_MM_BOUNDS(256) void rocm_mm_bf16_narrow_n(
    const float* x, const u16* w, const float* other, const u8* bias_p, float* y, u32 m, u32 n,
    u32 k, u32 mode, u32) {
    rocm_mm_bf16_narrow_n_run(x, w, other, bias_p, y, m, n, k, mode);
}

#define ROCM_MM_BF16_DEF(NAME, BM, BN, BK, NT, SPLIT, DBUF, GRP, MINW)                         \
    extern "C" __global__ ROCM_MM_BF16_BOUNDS(NT, MINW) void NAME(                             \
        const float* x, const u16* w, const float* other, const u8* bias_p, float* y, u32 m,   \
        u32 n, u32 k, u32 mode, u32 ks) {                                                      \
        rocm_mm_bf16_run<BM, BN, BK, NT, SPLIT, DBUF, GRP>(x, w, other, bias_p, y, m, n, k,    \
                                                           mode, ks);                          \
    }

ROCM_MM_BF16_DEF(rocm_mm_bf16_r16, 16u, 64u, 128u, 128u, false, false, 0u, 3)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r16_sk, 16u, 64u, 128u, 128u, true, false, 0u, 3)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r32, 32u, 64u, 128u, 128u, false, false, 0u, 2)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r32_sk, 32u, 64u, 128u, 128u, true, false, 0u, 2)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r64, 64u, 64u, 64u, 128u, false, false, 3u, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r64_sk, 64u, 64u, 64u, 128u, true, false, 3u, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r64x128, 64u, 128u, 64u, 256u, false, false, 3u, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r64x128_sk, 64u, 128u, 64u, 256u, true, false, 3u, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r64x128_db, 64u, 128u, 64u, 256u, false, true, 1u, 2)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r64x128_db_sk, 64u, 128u, 64u, 256u, true, true, 1u, 2)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r128, 128u, 128u, 64u, 256u, false, false, 3u, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r128_sk, 128u, 128u, 64u, 256u, true, false, 3u, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r128_db, 128u, 128u, 64u, 256u, false, true, 3u, 2)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r128_db_sk, 128u, 128u, 64u, 256u, true, true, 3u, 2)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r128x256, 128u, 256u, 64u, 512u, false, false, 3u, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r128x256_sk, 128u, 256u, 64u, 512u, true, false, 3u, 4)
#undef ROCM_MM_BF16_DEF

#define ROCM_MM_BLK_DEF(NAME, MX8, BM, BN, NT, SPLIT, Q4_0, MINW)                         \
    extern "C" __global__ ROCM_MM_BF16_BOUNDS(NT, MINW) void NAME(                        \
        const float* x, const u8* w, const float* other, const u8* bias_p, float* y,      \
        u32 m, u32 n, u32 k, u32 mode, u32 ks) {                                          \
        rocm_mm_blk_run<MX8, BM, BN, NT, SPLIT, Q4_0>(x, w, other, bias_p, y, m, n, k,    \
                                                      mode, ks);                          \
    }

#define ROCM_MM_INT4_K128_DEF(NAME, BM, SPLIT, Q4_0)                                         \
    extern "C" __global__ ROCM_MM_BOUNDS(ROCM_MM_K128_THREADS) void NAME(                    \
        const float* x, const u8* w, const float* other, const u8* bias_p, float* y, u32 m,  \
        u32 n, u32 k, u32 mode, u32 ks) {                                                    \
        rocm_mm_int4_k128_run<BM, SPLIT, Q4_0>(x, w, other, bias_p, y, m, n, k, mode, ks);   \
    }

// One nibble form: K=128 tiles, then block tiles.
#define ROCM_MM_INT4_FORM(PRE, Q4_0)                                              \
    ROCM_MM_INT4_K128_DEF(PRE##_r16, 16u, false, Q4_0)                            \
    ROCM_MM_INT4_K128_DEF(PRE##_r16_sk, 16u, true, Q4_0)                          \
    ROCM_MM_INT4_K128_DEF(PRE##_r32, 32u, false, Q4_0)                            \
    ROCM_MM_INT4_K128_DEF(PRE##_r32_sk, 32u, true, Q4_0)                          \
    ROCM_MM_BLK_DEF(PRE##_r64, false, 64u, 64u, 128u, false, Q4_0, 4)             \
    ROCM_MM_BLK_DEF(PRE##_r64_sk, false, 64u, 64u, 128u, true, Q4_0, 4)           \
    ROCM_MM_BLK_DEF(PRE##_r64x128, false, 64u, 128u, 256u, false, Q4_0, 4)        \
    ROCM_MM_BLK_DEF(PRE##_r64x128_sk, false, 64u, 128u, 256u, true, Q4_0, 4)      \
    ROCM_MM_BLK_DEF(PRE##_r128, false, 128u, 128u, 256u, false, Q4_0, 2)          \
    ROCM_MM_BLK_DEF(PRE##_r128_sk, false, 128u, 128u, 256u, true, Q4_0, 2)

ROCM_MM_INT4_FORM(rocm_mm_int4, false)
ROCM_MM_INT4_FORM(rocm_mm_q4_0, true)
#undef ROCM_MM_INT4_FORM
#undef ROCM_MM_INT4_K128_DEF

ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r16, true, 16u, 64u, 128u, false, false, 4)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r16_sk, true, 16u, 64u, 128u, true, false, 4)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r64, true, 64u, 64u, 128u, false, false, 4)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r64_sk, true, 64u, 64u, 128u, true, false, 4)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r64x128, true, 64u, 128u, 256u, false, false, 4)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r64x128_sk, true, 64u, 128u, 256u, true, false, 4)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r128, true, 128u, 128u, 256u, false, false, 2)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r128_sk, true, 128u, 128u, 256u, true, false, 2)
#undef ROCM_MM_BLK_DEF

extern "C" __global__ ROCM_MM_BOUNDS(ROCM_MM_F32_THREADS) void rocm_mm_f32(
    const float* x, const float* w, const float* other, const u8* bias_p, float* y, u32 m, u32 n,
    u32 k, u32 mode, u32 ks) {
    rocm_mm_f32_run<false>(x, w, other, bias_p, y, m, n, k, mode, ks);
}

extern "C" __global__ ROCM_MM_BOUNDS(ROCM_MM_F32_THREADS) void rocm_mm_f32_sk(
    const float* x, const float* w, const float* other, const u8* bias_p, float* y, u32 m, u32 n,
    u32 k, u32 mode, u32 ks) {
    rocm_mm_f32_run<true>(x, w, other, bias_p, y, m, n, k, mode, ks);
}

extern "C" __global__ ROCM_MM_RED_BOUNDS void rocm_mm_reduce(
    const float* part, const float* other, const u8* bias_p, float* y, u32 m, u32 n, u32 ks,
    u32 mode) {
    u64 idx = u64(blockIdx.x) * 256u + threadIdx.x;
    u64 total = u64(m) * n;
    if (idx >= total) return;
    float sum = 0.0f;
    for (u32 s = 0u; s < ks; s++) sum += part[u64(s) * total + idx];
    u32 col = static_cast<u32>(idx % n);
    y[idx] = apply_mm_act(sum, mode, other, bias_p, idx, col);
}

#undef ROCM_MM_BOUNDS
#undef ROCM_MM_BF16_BOUNDS
#undef ROCM_MM_RED_BOUNDS
#undef ROCM_MM_K128_THREADS
#undef ROCM_MM_F32_THREADS
#undef ROCM_MM_RED_THREADS

#endif
