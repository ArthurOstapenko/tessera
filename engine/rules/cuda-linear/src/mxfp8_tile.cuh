// MXFP8 prefill tile helpers: TMA, mbarriers and k32 MMA steps.
#include "prefill_util.cuh"
#ifndef TESSERA_MXFP8_TILE_CUH
#define TESSERA_MXFP8_TILE_CUH
#if defined(TESSERA_CUDA)
#ifndef CMX_K32
#define CMX_K32 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define CMX_BLACKWELL 1
#else
#define CMX_BLACKWELL 0
#endif
namespace {
#if CMX_BLACKWELL
#if CMX_K32
constexpr u32 CMX_SW_W = 28u;
#else
constexpr u32 CMX_SW_W = 20u;
#endif
TESSERA_FN u32 cmx_kp(u32 k) { return CMX_K32 ? ((k + 127u) & ~127u) : k; }
TESSERA_FN u32 cmx_pack_sc4(u32 e) {
    return (e & 0xFFu) | ((__shfl_down_sync(0xFFFFFFFFu, e, 2u) & 0xFFu) << 8u)
         | ((__shfl_down_sync(0xFFFFFFFFu, e, 4u) & 0xFFu) << 16u) | ((__shfl_down_sync(0xFFFFFFFFu, e, 6u) & 0xFFu) << 24u);
}
TESSERA_FN u32 cmx_smem(const void* p) { return static_cast<u32>(__cvta_generic_to_shared(p)); }
TESSERA_FN void cmx_mbar_init(u64* bar, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(cmx_smem(bar)), "r"(n)); }
TESSERA_FN void cmx_fence_tma_init() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
TESSERA_FN void cmx_mbar_expect_tx(u64* bar, u32 bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(cmx_smem(bar)), "r"(bytes)); }
TESSERA_FN void cmx_mbar_wait(u64* bar, u32 phase) { asm volatile("{.reg .pred p; CMX_W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra CMX_W;}\n" :: "r"(cmx_smem(bar)), "r"(phase)); }
TESSERA_FN void cmx_tma_1d(void* smem, const void* gmem, u32 bytes, u64* bar) { asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(cmx_smem(smem)), "l"(gmem), "r"(bytes), "r"(cmx_smem(bar))); }
#if CMX_K32
template <u32 SH>
TESSERA_FN void cmx_load_fa(const u32* sw0, const u32* sw1, u32 w0, u32 w1, u32 sh, u32 (&fa)[4]) {
    fa[0] = __funnelshift_r(sw0[w0], sw0[w0 + 1u], sh); fa[1] = __funnelshift_r(sw1[w1], sw1[w1 + 1u], sh);
    fa[2] = __funnelshift_r(sw0[w0 + 4u], sw0[w0 + 5u], sh); fa[3] = __funnelshift_r(sw1[w1 + 4u], sw1[w1 + 5u], sh);
}
#else
template <u32 SH>
TESSERA_FN void cmx_load_fa(const u32* sw0, const u32* sw1, u32 w_base, u32 t, u32 (&fa)[4]) {
    u32 w0 = w_base + t;
    if constexpr (SH == 0u) { fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u]; }
    else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(sw0[w0]), "r"(sw0[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(sw1[w0]), "r"(sw1[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[2]) : "r"(sw0[w0 + 4u]), "r"(sw0[w0 + 5u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[3]) : "r"(sw1[w0 + 4u]), "r"(sw1[w0 + 5u]), "n"(SH));
    }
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
TESSERA_FN void cmx_swizzle(u32 nb, u32 mb, u32 ob_in, u32 by_in, u32& bx, u32& by) {
    constexpr u32 sw = 8u;
    u32 lin = by_in * nb + ob_in, grp_sz = sw * mb;
    u32 gid = lin / grp_sz, rem = lin - gid * grp_sz;
    u32 first_n = gid * sw, width = min(sw, nb - first_n);
    by = rem / width;
    bx = first_n + (rem - by * width);
}
TESSERA_FN void cmx_cp16_full(void* smem, const void* gmem) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(cmx_smem(smem)), "l"(gmem)); }
TESSERA_FN void cmx_ldm4_off(u32 (&r)[4], u32 a) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a)); }
template <u32 NI, u32 QN, u32 SH, u32 C_BASE, u16 BB>
TESSERA_FN void cmx_run_k32(const u32 (*sw_st)[CMX_SW_W], const u32 (*sx_st)[16], const u32* sxs, u32 w0, u32 b0,
#if CMX_K32
                            u32 w1, u32 b1, u32 sh,
#endif
                            const CmxIdx& idx, float acc[NI][QN * 2u][4]) {
    u32 fa[NI][4], sa[NI];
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
        cmx_load_fa<0u>(sw0, sw1, w0, w1, sh, fa[ni]);
#else
        cmx_load_fa<SH>(sw0, sw1, w0, idx.t, fa[ni]);
#endif
    }
    u32 sx_base = cmx_smem(&sx_st[idx.m_base + idx.lb_row][lu_swiz16(idx.lb_row, C_BASE | idx.lb_half)]);
    u32 fb[4];
#pragma unroll
    for (u32 q = 0u; q < QN; q++) {
        cmx_ldm4_off(fb, sx_base + (q << 10u));
        u32 fb0[2] = {fb[0], fb[1]}, fb1[2] = {fb[2], fb[3]};
        u32 sb0 = sxs[idx.m_base + (q << 4u) + idx.g], sb1 = sxs[idx.m_base + (q << 4u) + 8u + idx.g];
#pragma unroll
        for (u32 ni = 0u; ni < NI; ni++) {
            prefill_mma_mx8<BB>(acc[ni][q << 1u], fa[ni], fb0, sa[ni], sb0);
            prefill_mma_mx8<BB>(acc[ni][(q << 1u) + 1u], fa[ni], fb1, sa[ni], sb1);
        }
    }
}
template <u32 NI, u32 QN, u32 PAR, u16 BB0, u16 BB1>
TESSERA_FN void cmx_compute_k64(const u32 (*sw_st)[CMX_SW_W], const u32 (*sx_st)[16], const u32* sxs, u32 s, u32 nblk, const CmxIdx& idx, float acc[NI][QN * 2u][4]) {
#if CMX_K32
    u32 rem0 = (idx.g * nblk + (s << 1u)) & 15u, rem1 = (rem0 + ((nblk & 1u) << 3u)) & 15u;
    u32 q0 = rem0 + 1u, q1 = rem1 + 1u;
    cmx_run_k32<NI, QN, 0u, 0u, BB0>(sw_st, sx_st, sxs, (q0 >> 2u) + idx.t, rem0, (q1 >> 2u) + idx.t, rem1, (q0 & 3u) << 3u, idx, acc);
    if (((s << 1u) + 1u) < nblk) {
        u32 p0 = rem0 + 34u, p1 = rem1 + 34u;
        cmx_run_k32<NI, QN, 0u, 2u, BB1>(sw_st, sx_st, sxs, (p0 >> 2u) + idx.t, rem0 + 33u, (p1 >> 2u) + idx.t, rem1 + 33u, (p0 & 3u) << 3u, idx, acc);
    }
#else
    (void)nblk;
    u32 rem = (((s & 7u) << 1u) + idx.odd_g) & 15u, w0 = rem >> 2u;
    constexpr u32 SH0 = (PAR == 0u) ? 8u : 24u, SH1 = (PAR == 0u) ? 16u : 0u, W1_ADD = (PAR == 0u) ? 8u : 9u;
    cmx_run_k32<NI, QN, SH0, 0u, BB0>(sw_st, sx_st, sxs, w0, rem, idx, acc);
    cmx_run_k32<NI, QN, SH1, 2u, BB1>(sw_st, sx_st, sxs, w0 + W1_ADD, rem + 33u, idx, acc);
#endif
}
struct CmxSrc { const u8* __restrict__ xq; const u8* __restrict__ w; u32 m, n, k, r0, n0, row_bytes; };
TESSERA_FN CmxSrc cmx_make_src(const float* __restrict__ xpre, const u8* __restrict__ w, u32 m, u32 n, u32 k, u32 r0, u32 n0) {
    return {reinterpret_cast<const u8*>(xpre), w, m, n, k, r0, n0, (k >> 5u) * 33u};
}
#endif  // CMX_BLACKWELL
}  // namespace
#endif  // TESSERA_CUDA
#endif  // TESSERA_MXFP8_TILE_CUH
