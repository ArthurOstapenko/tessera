// MXFP8 prefill tile helpers: TMA, mbarriers and k32 MMA steps.
#include "prefill_util.cuh"
#ifndef TESSERA_MXFP8_TILE_CUH
#define TESSERA_MXFP8_TILE_CUH
#if defined(TESSERA_CUDA)
#ifndef CMX_K32
#define CMX_K32 0
#endif
#ifndef CMX_K64
#define CMX_K64 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define CMX_BLACKWELL 1
#else
#define CMX_BLACKWELL 0
#endif
namespace {
#if CMX_BLACKWELL
#if CMX_K32 && !CMX_K64
constexpr u32 CMX_SW_W = 28u;
#elif defined(CMX_PLANAR)
constexpr u32 CMX_SW_W = 16u;
#else
constexpr u32 CMX_SW_W = 20u;
#endif
TESSERA_FN u32 cmx_kp(u32 k) { return CMX_K32 ? ((k + 127u) & ~127u) : k; }
TESSERA_FN u32 cmx_smem(const void* p) { return static_cast<u32>(__cvta_generic_to_shared(p)); }
TESSERA_FN void cmx_mbar_init(u64* bar, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(cmx_smem(bar)), "r"(n)); }
TESSERA_FN void cmx_fence_tma_init() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
TESSERA_FN void cmx_mbar_expect_tx(u64* bar, u32 bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(cmx_smem(bar)), "r"(bytes)); }
TESSERA_FN void cmx_mbar_wait(u64* bar, u32 phase) { asm volatile("{.reg .pred p; CMX_W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra CMX_W;}\n" :: "r"(cmx_smem(bar)), "r"(phase)); }
TESSERA_FN void cmx_tma_1d(void* smem, const void* gmem, u32 bytes, u64* bar) { asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(cmx_smem(smem)), "l"(gmem), "r"(bytes), "r"(cmx_smem(bar))); }
#if CMX_K32
template <u32 SH>
TESSERA_FN void cmx_load_fa(const u32* sw0, const u32* sw1, u32 w0, u32 w1, u32 sh, u32 t, u32 (&fa)[4]) {
    auto half = [&](const u32* sw, u32 w, u32& out0, u32& out2) {
        u32 v0 = sw[w], v4 = sw[w + 4u];
        u32 v1 = __shfl_down_sync(0xFFFFFFFFu, v0, 1u), v5 = __shfl_down_sync(0xFFFFFFFFu, v4, 1u);
        u32 v4_0 = __shfl_up_sync(0xFFFFFFFFu, v4, 3u);
        if (t == 3u) { v1 = v4_0; v5 = (sh != 0u) ? sw[w + 5u] : 0u; }
        out0 = __funnelshift_r(v0, v1, sh); out2 = __funnelshift_r(v4, v5, sh);
    };
    half(sw0, w0, fa[0], fa[2]); half(sw1, w1, fa[1], fa[3]);
}
#endif
struct CmxIdx { u32 tid, wm, g, t, n_base, m_base, odd_g, lb_row, lb_half; };
template <bool N16>
TESSERA_FN CmxIdx cmx_make_idx(u32 k) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = N16 ? (warp >> 3u) : (warp >> 2u), wn = N16 ? (warp & 7u) : (warp & 3u);
    return {tid, wm, g, t, N16 ? (wn << 4u) : (wn << 5u), N16 ? (wm << 7u) : (wm << 6u),
            (((k >> 8u) & 1u) & (g & 1u)) << 3u, ((lane >> 4u) << 3u) | (lane & 7u), (lane >> 3u) & 1u};
}
TESSERA_FN void cmx_cp16_full(void* smem, const void* gmem) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(cmx_smem(smem)), "l"(gmem)); }
TESSERA_FN void cmx_ldm4_off(u32 (&r)[4], u32 a) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a)); }
template <u32 NI, u32 QN, u32 SH, u32 C_BASE, u16 BB, u32 SXS_STRIDE = 1u, u16 BA = BB>
TESSERA_FN void cmx_run_k32(const u32 (*sw_st)[CMX_SW_W], const u32 (*sx_st)[16], const u32* sxs,
#if defined(CMX_PLANAR)
                            const u32* sws,
#endif
                            u32 w0, u32 b0,
#if CMX_K32
                            u32 w1, u32 b1, u32 sh,
#endif
                            const CmxIdx& idx, float acc[NI][QN * 2u][4]) {
    u32 fa[NI][4], sa[NI];
#if defined(CMX_PLANAR)
    (void)w0; (void)b0;
    u32 la_row = idx.tid & 15u, la_half = (idx.tid >> 4u) & 1u;
    u32 sw_base = cmx_smem(&sw_st[idx.n_base + la_row][lu_swiz16(la_row, C_BASE | la_half)]);
    u32 sa_r0 = idx.n_base + idx.g + ((idx.t & 1u) << 3u);
#pragma unroll
    for (u32 ni = 0u; ni < NI; ni++) {
        cmx_ldm4_off(fa[ni], sw_base + (ni << 10u));
        sa[ni] = sws[(sa_r0 + (ni << 4u)) << 2u];
    }
#else
#if CMX_K32
    u32 bo = (idx.t & 1u) ? b1 : b0;
#else
    u32 bo = b0;
#endif
#pragma unroll
    for (u32 ni = 0u; ni < NI; ni++) {
        u32 nr0 = idx.n_base + (ni << 4u) + idx.g, nr1 = nr0 + 8u;
        const u32 *sw0 = sw_st[nr0], *sw1 = sw_st[nr1];
        sa[ni] = u32(reinterpret_cast<const u8*>((idx.t & 1u) ? sw1 : sw0)[bo]);
#if CMX_K32
        cmx_load_fa<0u>(sw0, sw1, w0, w1, sh, idx.t, fa[ni]);
#else
        matmul::mx8_load_fa<SH>(sw0, sw1, w0 + idx.t, fa[ni]);
#endif
    }
#endif
    u32 sx_base = cmx_smem(&sx_st[idx.m_base + idx.lb_row][lu_swiz16(idx.lb_row, C_BASE | idx.lb_half)]), fb[4];
#pragma unroll
    for (u32 q = 0u; q < QN; q++) {
        cmx_ldm4_off(fb, sx_base + (q << 10u));
        u32 fb0[2] = {fb[0], fb[1]}, fb1[2] = {fb[2], fb[3]};
        u32 sb0 = sxs[(idx.m_base + (q << 4u) + idx.g) * SXS_STRIDE];
        u32 sb1 = sxs[(idx.m_base + (q << 4u) + 8u + idx.g) * SXS_STRIDE];
#pragma unroll
        for (u32 ni = 0u; ni < NI; ni++) {
#if defined(CMX_PLANAR)
            mma::mma_mx8(acc[ni][q << 1u], fa[ni], fb0, sa[ni], sb0, BA, BB);
            mma::mma_mx8(acc[ni][(q << 1u) + 1u], fa[ni], fb1, sa[ni], sb1, BA, BB);
#else
            mma::mma_mx8(acc[ni][q << 1u], fa[ni], fb0, sa[ni], sb0, 0u, BB);
            mma::mma_mx8(acc[ni][(q << 1u) + 1u], fa[ni], fb1, sa[ni], sb1, 0u, BB);
#endif
        }
    }
}
template <u32 NI, u32 QN, u32 PAR, u16 BB0, u16 BB1, u32 SXS_STRIDE = 1u, u16 BA0 = BB0, u16 BA1 = BB1>
TESSERA_FN void cmx_compute_k64(const u32 (*sw_st)[CMX_SW_W], const u32 (*sx_st)[16], const u32* sxs,
#if defined(CMX_PLANAR)
                                const u32* sws,
#endif
                                u32 s, u32 nblk, const CmxIdx& idx, float acc[NI][QN * 2u][4]) {
#if CMX_K32
    u32 rem0 = (idx.g * nblk + (s << 1u)) & 15u, rem1 = CMX_K64 ? rem0 : ((rem0 + ((nblk & 1u) << 3u)) & 15u);
    u32 q0 = rem0 + 1u, q1 = rem1 + 1u;
    cmx_run_k32<NI, QN, 0u, 0u, BB0, SXS_STRIDE>(sw_st, sx_st, sxs, (q0 >> 2u) + idx.t, rem0, (q1 >> 2u) + idx.t, rem1, (q0 & 3u) << 3u, idx, acc);
    if (CMX_K64 || ((s << 1u) + 1u) < nblk) {
        u32 p0 = rem0 + 34u, p1 = rem1 + 34u;
        cmx_run_k32<NI, QN, 0u, 2u, BB1, SXS_STRIDE>(sw_st, sx_st, sxs, (p0 >> 2u) + idx.t, rem0 + 33u, (p1 >> 2u) + idx.t, rem1 + 33u, (p0 & 3u) << 3u, idx, acc);
    }
#elif defined(CMX_PLANAR)
    (void)s; (void)nblk;
    cmx_run_k32<NI, QN, 0u, 0u, BB0, SXS_STRIDE, BA0>(sw_st, sx_st, sxs, sws, 0u, 0u, idx, acc);
    cmx_run_k32<NI, QN, 0u, 2u, BB1, SXS_STRIDE, BA1>(sw_st, sx_st, sxs, sws, 0u, 0u, idx, acc);
#else
    (void)nblk;
    u32 rem = (((s & 7u) << 1u) + idx.odd_g) & 15u, w0 = rem >> 2u;
    constexpr u32 SH0 = (PAR == 0u) ? 8u : 24u, SH1 = (PAR == 0u) ? 16u : 0u, W1_ADD = (PAR == 0u) ? 8u : 9u;
    cmx_run_k32<NI, QN, SH0, 0u, BB0, SXS_STRIDE>(sw_st, sx_st, sxs, w0, rem, idx, acc);
    cmx_run_k32<NI, QN, SH1, 2u, BB1, SXS_STRIDE>(sw_st, sx_st, sxs, w0 + W1_ADD, rem + 33u, idx, acc);
#endif
}
struct CmxSrc {
    const u8* __restrict__ xq;
    const u8* __restrict__ w;
#if defined(CMX_PLANAR)
    const u8* __restrict__ w_sc;
#endif
    u32 m, n, k, r0, n0, row_bytes;
};
TESSERA_FN CmxSrc cmx_make_src(const float* __restrict__ xpre, const u8* __restrict__ w, u32 m, u32 n, u32 k, u32 r0, u32 n0) {
#if defined(CMX_PLANAR)
    const u8* w_sc = w ? (w + 128ull + __ldg(reinterpret_cast<const unsigned long long*>(w))) : nullptr;
    return {reinterpret_cast<const u8*>(xpre), w, w_sc, m, n, k, r0, n0, (k >> 5u) * 33u};
#else
    return {reinterpret_cast<const u8*>(xpre), w, m, n, k, r0, n0, (k >> 5u) * 33u};
#endif
}
TESSERA_FN const u32* cmx_sc4_at(const u32 (*sc)[512], u32 pair, u32 k) {
    bool k512 = (k & 511u) == 0u;
    return &sc[(pair >> (k512 ? 2u : 1u)) & 1u][pair & (k512 ? 3u : 1u)];
}
#endif  // CMX_BLACKWELL
}  // namespace
#endif  // TESSERA_CUDA
#endif  // TESSERA_MXFP8_TILE_CUH
