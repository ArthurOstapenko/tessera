// Blackwell M=5..16 fused MXFP8 verify matmul kernel (BN=16, K_STEP=512).
#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include "fma.cuh"
#include "bn32.cuh"
#define MV_THREADS 128
#ifndef MV_M8_BLK
#define MV_M8_BLK 5
#endif
#ifndef MV_M16_BLK
#define MV_M16_BLK 4
#endif
#ifndef MV_SK_M8_BLK
#define MV_SK_M8_BLK 5
#endif
#ifndef MV_SK_M16_BLK
#define MV_SK_M16_BLK 4
#endif
#if defined(TESSERA_CUDA)
namespace {
#if MV_BLACKWELL && MV_FMA_M == 0 && !MV_BN32
constexpr u32 MV_BN = 16u;
#if !MV_K512 && !MV_PLANAR && !MV_K256
TESSERA_FN uint4 mv_safe_tail4(const u8* w, u64 ptr_off, u64 w_total) {
    if (ptr_off + 16ull <= w_total) return mv_ld_nc4(w + ptr_off);
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (ptr_off < w_total) {
        u8* dst = reinterpret_cast<u8*>(&v); u32 rem = u32(w_total - ptr_off);
#pragma unroll
        for (u32 j = 0u; j < 16u; j++) if (j < rem) dst[j] = w[ptr_off + j];
    }
    return v;
}
TESSERA_FN uint4 mv_safe_evict4(const u8* w, u64 ptr_off, u64 w_total, u64 pol) {
    return (ptr_off + 16ull <= w_total) ? mv_ld_evict4(w + ptr_off, pol) : mv_safe_tail4(w, ptr_off, w_total);
}
#endif
template <u32 M_PAD, bool ONE_CH, bool SEPARATE = (ONE_CH || (MV_ONE_HALF != 0))>
struct alignas(16) MvSmem {
    union {
#if MV_PLANAR
        u32 sw[2][16][132];
#elif MV_K512
        u32 sw[2][16][140];
#elif MV_K256
        u32 sw[2][16][136];
#elif MV_SHORT_K
        struct {
            u32 sw[16][156];
            u8 w_ph[16];
        } s;
#else
        struct {
            u32 sw[2][16][140];
            u8 w_ph[2][16];
        } k;
#endif
        float red[4][M_PAD][17];
    };
};
template <u32 M_PAD, bool ONE_CH>
struct alignas(16) MvSmem<M_PAD, ONE_CH, true> {
#if MV_ONE_HALF
    u32 sw[16][68];
#elif MV_PLANAR
    u32 sw[1][16][132];
#else
    u32 sw[1][16][140];
#endif
    float red[4][M_PAD][17];
};
#if MV_PLANAR
TESSERA_FN uint4 mv_ld_wps(const u8* p, bool full, u64 pol) {
#if MV_K512
    (void)full; return mv_ld_evict4(p, pol);
#else
    (void)pol;
    auto ld2 = [&](const u8* q) -> uint2 {
#if defined(MV_EV_OP)
        uint2 v; asm(MV_EV_OP "v2.u32 {%0,%1}, [%2], %3;" : "=r"(v.x), "=r"(v.y) : "l"(q), "l"(pol)); return v;
#elif MV_EVICT == 2
        uint2 v; asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(q)); return v;
#else
        return __ldg(reinterpret_cast<const uint2*>(q));
#endif
    };
    uint2 lo = ld2(p), hi = full ? ld2(p + 8u) : make_uint2(0u, 0u);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
#endif
}
TESSERA_FN void mv_load_wp(const u8* __restrict__ wc, const u8* __restrict__ ws, u32 n0, u32 r_base,
                           u32 n, u32 k, u32 nblk, u32 ch, u32 nchunks, u32 lane, u64 pol, uint4 cur[5]) {
    (void)nchunks;
    u64 l16 = u64(lane) << 4u, coff = u64(ch) << 9u, soff = u64(ch) << 4u;
    bool full = (MV_K512 != 0) || (ch + 1u < nchunks);
    bool ok_c = full || (lane < 16u);
    if (n0 + 16u <= n && full) {
        const u8* cb = wc + u64(n0 + r_base) * u64(k) + coff;
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) cur[r] = mv_ld_evict4(cb + u64(r) * u64(k) + l16, pol);
        if (lane < 4u) cur[4] = mv_ld_wps(ws + u64(n0 + r_base + lane) * u64(nblk) + soff, true, pol);
    } else {
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            u32 gr = n0 + r_base + r;
            cur[r] = (gr < n && ok_c) ? mv_ld_evict4(wc + u64(gr) * u64(k) + coff + l16, pol)
                                      : make_uint4(0u, 0u, 0u, 0u);
        }
        if (lane < 4u) {
            u32 gr = n0 + r_base + lane;
            cur[4] = (gr < n) ? mv_ld_wps(ws + u64(gr) * u64(nblk) + soff, full, pol)
                              : make_uint4(0u, 0u, 0u, 0u);
        }
    }
}
#else
TESSERA_FN void mv_load_w(const u8* __restrict__ w, u32 n0, u32 r_base, u32 n, u32 nblk, u64 row_bytes,
                          u64 w_total, u32 ch, u32 nchunks, u32 lane, u64 pol, uint4 cur[5], u8& ph_out) {
#if MV_K512 || MV_K256
    (void)nblk; (void)w_total; (void)ph_out;
    u64 off = u64(ch) * 528ull, l16 = u64(lane) << 4u;
#if MV_K512
    (void)nchunks;
    if (n0 + 16u <= n) {
        const u8* wb = w + u64(n0 + r_base) * row_bytes + off;
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) cur[r] = mv_ld_evict4(wb + u64(r) * row_bytes + l16, pol);
        if (lane < 4u) cur[4] = mv_ld_evict4(wb + u64(lane) * row_bytes + 512ull, pol);
    } else {
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            u32 gr = n0 + r_base + r;
            cur[r] = (gr < n) ? mv_ld_evict4(w + u64(gr) * row_bytes + off + l16, pol) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (lane < 4u) {
            u32 gr = n0 + r_base + lane;
            cur[4] = (gr < n) ? mv_ld_evict4(w + u64(gr) * row_bytes + off + 512ull, pol) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
#else
    (void)nchunks;
#endif
#else
#if MV_SHORT_K
    (void)nblk; (void)ch; (void)nchunks;
    u32 bytes = u32(row_bytes);
    u64 l16 = u64(lane) << 4u;
#define MV_TAIL_LANES 28u
#define MV_ROW_BASE(GR) (u64(GR) * u64(bytes))
#define MV_FAST (n - n0 > 15u && u64(n - n0 - 15u) * u64(bytes) >= 624ull)
#else
    u32 b0 = ch << 4u, nb = min(16u, nblk - b0), bytes = nb * 33u;
    u64 b_off = u64(b0) * 33ull, l16 = u64(lane) << 4u;
#define MV_TAIL_LANES 8u
#define MV_ROW_BASE(GR) (u64(GR) * row_bytes + b_off)
#define MV_FAST (ch + 1u < nchunks && n0 + 16u <= n)
#endif
    if (MV_FAST) {
        if (lane < 4u) ph_out = u8(MV_ROW_BASE(n0 + r_base + lane) & 15ull);
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            u64 base = MV_ROW_BASE(n0 + r_base + r);
            cur[r] = mv_ld_evict4(w + (base & ~15ull) + l16, pol);
        }
        if (lane < MV_TAIL_LANES) {
            u64 base = MV_ROW_BASE(n0 + r_base + (lane & 3u));
            cur[4] = mv_ld_evict4(w + (base & ~15ull) + (u64(32u + (lane >> 2u)) << 4u), pol);
        }
    } else {
        if (lane < 4u) {
            u32 gr = n0 + r_base + lane;
            ph_out = (gr < n) ? u8(MV_ROW_BASE(gr) & 15ull) : 0u;
        }
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            u32 gr = n0 + r_base + r; uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gr < n) {
                u64 base = MV_ROW_BASE(gr);
                if (lane < ((u32(base & 15ull) + bytes + 15u) >> 4u))
                    v = mv_safe_evict4(w, (base & ~15ull) + l16, w_total, pol);
            }
            cur[r] = v;
        }
        uint4 tv = make_uint4(0u, 0u, 0u, 0u);
        if (lane < MV_TAIL_LANES) {
            u32 gr = n0 + r_base + (lane & 3u), tc = 32u + (lane >> 2u);
            if (gr < n) {
                u64 base = MV_ROW_BASE(gr);
                if (tc < ((u32(base & 15ull) + bytes + 15u) >> 4u))
#if MV_SHORT_K
                    tv = mv_safe_evict4(w, (base & ~15ull) + (u64(tc) << 4u), w_total, pol);
#else
                    tv = mv_safe_tail4(w, (base & ~15ull) + (u64(tc) << 4u), w_total);
#endif
            }
        }
        cur[4] = tv;
    }
#undef MV_FAST
#undef MV_ROW_BASE
#undef MV_TAIL_LANES
#endif
}
#endif
template <u32 NT>
TESSERA_FN void mv_mma_core(const u32 fa[4], u32 sa, const mma::x_t* __restrict__ x,
                            const mma::x_t* const x_row[NT], u32 m, u32 k, u32 k_blk, u32 g, u32 t,
                            float acc[NT][4]) {
    u32 fb[NT][2], sb[NT], uam32[NT]; bool any_inf;
    mv_quant_x<NT>(x_row, m, k_blk, g, fb, sb, uam32, any_inf);
    mv_mma_issue<NT>(fa, sa, fb, sb, uam32, any_inf, x, m, k, k_blk, g, t, acc);
}
template <u32 NT, u32 BLK>
TESSERA_FN void mv_mma_blk(const u32* sw0, const u32* sw1, u32 warp, u32 ph0, u32 ph1, u32 nb,
                           const mma::x_t* __restrict__ x, const mma::x_t* const x_row[NT], u32 m, u32 k, u32 ch_blk, u32 g, u32 t,
                           float acc[NT][4]) {
    u32 bidx = (MV_K512 || MV_K256) ? ((warp << 2u) + BLK) : (warp + (BLK << 2u));
    if (!MV_K512 && bidx >= nb) return;
    u32 fa[4], sa;
#if MV_PLANAR
    (void)ph0; (void)ph1; (void)nb;
    sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[512u + bidx]);
    u32 w0 = (bidx << 3u) + t;
    fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u];
#elif MV_K512 || MV_K256
    (void)ph0; (void)ph1; (void)nb;
    constexpr u32 OFF = BLK * 33u, SH = ((OFF + 1u) & 3u) << 3u, W_ADD = (OFF + 1u) >> 2u;
    u32 ph_w = MV_K256 ? ((g & 1u) << 1u) : 0u;
    u32 bo = warp * 132u + OFF + (ph_w << 2u);
    sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[bo]);
    mv_load_fa512<SH>(sw0, sw1, warp * 33u + W_ADD + ph_w + t, fa);
#else
    u32 bo0 = ph0 + bidx * 33u, bo1 = ph1 + bidx * 33u, q0 = bo0 + 1u, q1 = bo1 + 1u;
    u32 sbo = (t & 1u) ? bo1 : bo0;
    sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[sbo]);
    u32 w0 = (q0 >> 2u) + t, w1 = (q1 >> 2u) + t, sh0 = (q0 & 3u) << 3u, sh1 = (q1 & 3u) << 3u;
    fa[0] = __funnelshift_r(sw0[w0], sw0[w0 + 1u], sh0);
    fa[1] = __funnelshift_r(sw1[w1], sw1[w1 + 1u], sh1);
    fa[2] = __funnelshift_r(sw0[w0 + 4u], sw0[w0 + 5u], sh0);
    fa[3] = __funnelshift_r(sw1[w1 + 4u], sw1[w1 + 5u], sh1);
#endif
    mv_mma_core<NT>(fa, sa, x, x_row, m, k, (ch_blk + bidx) << 5u, g, t, acc);
}
template <u32 S>
TESSERA_FN void mv_stage4(u32 (*sw)[S], u32 r_base, u32 col, const uint4 cur[5]) {
#pragma unroll
    for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sw[r_base + r][col]) = cur[r];
}
template <u32 NT, typename F>
TESSERA_FN void mv_pipe4(const u32* sw0, const u32* sw1, u32 warp, u32 ph0, u32 ph1, u32 nb,
                         const mma::x_t* __restrict__ x, const mma::x_t* const x_row[NT], u32 m, u32 k,
                         u32 ch_blk, u32 g, u32 t, float acc[NT][4], F&& pref) {
    pref(0u);
    mv_mma_blk<NT, 0u>(sw0, sw1, warp, ph0, ph1, nb, x, x_row, m, k, ch_blk, g, t, acc);
    pref(1u);
    mv_mma_blk<NT, 1u>(sw0, sw1, warp, ph0, ph1, nb, x, x_row, m, k, ch_blk, g, t, acc);
    pref(2u);
    mv_mma_blk<NT, 2u>(sw0, sw1, warp, ph0, ph1, nb, x, x_row, m, k, ch_blk, g, t, acc);
    pref(3u);
    mv_mma_blk<NT, 3u>(sw0, sw1, warp, ph0, ph1, nb, x, x_row, m, k, ch_blk, g, t, acc);
}
template <u32 S>
TESSERA_FN void mv_half_stage(u32 (*sw)[S], u32 r_base, u32 lane, uint4 v0, uint4 v1, uint4 v2) {
    u32 sub = lane >> 4u, col = (lane & 15u) << 2u;
    *reinterpret_cast<uint4*>(&sw[r_base + sub][col]) = v0;
    *reinterpret_cast<uint4*>(&sw[r_base + 2u + sub][col]) = v1;
    if (lane < 4u) *reinterpret_cast<uint4*>(&sw[r_base + lane][64u]) = v2;
    prim::block_sync();
}
#if (MV_K512 || MV_K256) && !MV_PLANAR
TESSERA_FN void mv_half_fa(const u32* sw0, const u32* sw1, u32 warp, u32 blk, u32 ph_w, u32 t,
                           u32 (&fa)[4], u32& sa) {
    u32 off = ((warp << 1u) + blk) * 33u;
    sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[off + (ph_w << 2u)]);
    mv_load_fa256(sw0, sw1, warp, blk, ((off + 1u) >> 2u) + ph_w + t, fa);
}
#endif
template <u32 NT, bool ONE_CH>
TESSERA_FN void mv_accum_tile(MvSmem<NT * 8u, ONE_CH>& sm, const mma::x_t* __restrict__ x,
                              const u8* __restrict__ w, u32 n0, u32 n, u32 m, u32 k,
                              u32 ch0, u32 ch1, u32 p, u32 warp, u32 lane, u32 g, u32 t) {
    u32 r_base = warp << 2u, nblk = k >> 5u, nchunks = (nblk + 15u) >> 4u;
#if MV_PLANAR
    const u8 *wc = w + 128ull, *ws = mv_planar_scales(w);
#else
    u64 row_bytes = u64(nblk) * 33ull, w_total = u64(n) * row_bytes;
    u8 cur_ph = 0u;
#endif
    u64 pol = mv_evict_pol();
    const mma::x_t* x_row[NT];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) x_row[ti] = x + u64((ti << 3u) + g) * u64(k) + u64(t << 2u);
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    uint4 cur[5];
#if MV_ONE_HALF && MV_K512 && !MV_PLANAR
    (void)ch0; (void)ch1;
    if (!MV_EARLY) TESSERA_PDL();
    u64 h_off = u64(p) * 264ull;
    u32 ph_w = (p & 1u) << 1u, sub = lane >> 4u, l16 = (lane & 15u) << 4u;
    uint4 hc[3];
    if (n0 + 16u <= n) {
        const u8* hb = w + u64(n0 + r_base) * row_bytes + (h_off & ~15ull);
        hc[0] = mv_ld_evict4(hb + u64(sub) * row_bytes + l16, pol);
        hc[1] = mv_ld_evict4(hb + u64(2u + sub) * row_bytes + l16, pol);
        if (lane < 4u) hc[2] = mv_ld_evict4(hb + u64(lane) * row_bytes + 256ull, pol);
    } else {
        u32 g0 = n0 + r_base + sub, g1 = g0 + 2u, g2 = n0 + r_base + lane;
        u64 ab = h_off & ~15ull;
        hc[0] = (g0 < n) ? mv_ld_evict4(w + u64(g0) * row_bytes + ab + l16, pol) : make_uint4(0u, 0u, 0u, 0u);
        hc[1] = (g1 < n) ? mv_ld_evict4(w + u64(g1) * row_bytes + ab + l16, pol) : make_uint4(0u, 0u, 0u, 0u);
        if (lane < 4u)
            hc[2] = (g2 < n) ? mv_ld_evict4(w + u64(g2) * row_bytes + ab + 256ull, pol) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (MV_EARLY) TESSERA_PDL();
    u32 ch_blk = p << 3u, xfb[2][NT][2], xsb[2][NT], xuam[2][NT]; bool xinf[2];
#pragma unroll
    for (u32 blk = 0u; blk < 2u; blk++) {
        mv_quant_x<NT>(x_row, m, (ch_blk + (warp << 1u) + blk) << 5u, g, xfb[blk], xsb[blk], xuam[blk], xinf[blk]);
    }
    mv_half_stage(sm.sw, r_base, lane, hc[0], hc[1], hc[2]);
    const u32 *sw0 = sm.sw[g], *sw1 = sm.sw[g + 8u];
#pragma unroll
    for (u32 blk = 0u; blk < 2u; blk++) {
        u32 fa[4], sa, bidx = (warp << 1u) + blk;
        mv_half_fa(sw0, sw1, warp, blk, ph_w, t, fa, sa);
        mv_mma_issue<NT>(fa, sa, xfb[blk], xsb[blk], xuam[blk], xinf[blk], x, m, k, (ch_blk + bidx) << 5u, g, t, acc);
    }
#elif !MV_K512 && MV_SHORT_K && !MV_PLANAR
    (void)ch0; (void)ch1; (void)p;
    if (!MV_EARLY) TESSERA_PDL();
    mv_load_w(w, n0, r_base, n, nblk, row_bytes, u64(n) * row_bytes, 0u, nchunks, lane, pol, cur, cur_ph);
    if (MV_EARLY) TESSERA_PDL();
    if (lane < 4u) sm.s.w_ph[r_base + lane] = cur_ph;
#pragma unroll
    for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sm.s.sw[r_base + r][lane << 2u]) = cur[r];
    if (lane < 28u) *reinterpret_cast<uint4*>(&sm.s.sw[r_base + (lane & 3u)][(32u + (lane >> 2u)) << 2u]) = cur[4];
    prim::block_sync();
    const u32 *sw0 = sm.s.sw[g], *sw1 = sm.s.sw[g + 8u];
    u32 ph0 = u32(sm.s.w_ph[g]), ph1 = u32(sm.s.w_ph[g + 8u]);
    mv_mma_blk<NT, 0u>(sw0, sw1, warp, ph0, ph1, nblk, x, x_row, m, k, 0u, g, t, acc);
    mv_mma_blk<NT, 1u>(sw0, sw1, warp, ph0, ph1, nblk, x, x_row, m, k, 0u, g, t, acc);
    mv_mma_blk<NT, 2u>(sw0, sw1, warp, ph0, ph1, nblk, x, x_row, m, k, 0u, g, t, acc);
    mv_mma_blk<NT, 3u>(sw0, sw1, warp, ph0, ph1, nblk, x, x_row, m, k, 0u, g, t, acc);
    mv_mma_blk<NT, 4u>(sw0, sw1, warp, ph0, ph1, nblk, x, x_row, m, k, 0u, g, t, acc);
#else
    if constexpr (ONE_CH) {
#if MV_K512
        if (!MV_EARLY) TESSERA_PDL();
#if MV_PLANAR
        mv_load_wp(wc, ws, n0, r_base, n, k, nblk, p, nchunks, lane, pol, cur);
#else
        mv_load_w(w, n0, r_base, n, nblk, row_bytes, w_total, p, nchunks, lane, pol, cur, cur_ph);
#endif
        if (MV_EARLY) TESSERA_PDL();
#if MV_PRE_X
        u32 ch_blk = p << 4u, xfb[4][NT][2], xsb[4][NT], xuam[4][NT]; bool xinf[4];
#pragma unroll
        for (u32 blk = 0u; blk < 4u; blk++) {
            mv_quant_x<NT>(x_row, m, (ch_blk + (warp << 2u) + blk) << 5u, g, xfb[blk], xsb[blk], xuam[blk], xinf[blk]);
        }
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sm.sw[0][r_base + r][lane << 2u]) = cur[r];
        if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw[0][r_base + lane][128u]) = cur[4];
        prim::block_sync();
        const u32 *sw0 = sm.sw[0][g], *sw1 = sm.sw[0][g + 8u];
        auto run_pre_fa = [&](u32 blk, u32 (&fa)[4], u32& sa) {
            u32 bidx = (warp << 2u) + blk;
#if MV_PLANAR
            sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[512u + bidx]);
            u32 w0 = (bidx << 3u) + t;
            fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u];
#else
            u32 off = blk * 33u;
            sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[warp * 132u + off]);
            u32 w0 = warp * 33u + ((off + 1u) >> 2u) + t;
            if (blk == 0u) mv_load_fa512<8u>(sw0, sw1, w0, fa);
            else if (blk == 1u) mv_load_fa512<16u>(sw0, sw1, w0, fa);
            else if (blk == 2u) mv_load_fa512<24u>(sw0, sw1, w0, fa);
            else mv_load_fa512<0u>(sw0, sw1, w0, fa);
#endif
        };
#pragma unroll
        for (u32 blk = 0u; blk < 4u; blk++) {
            u32 fa[4], sa;
            run_pre_fa(blk, fa, sa);
            mv_mma_issue<NT>(fa, sa, xfb[blk], xsb[blk], xuam[blk], xinf[blk], x, m, k, (ch_blk + (warp << 2u) + blk) << 5u, g, t, acc);
        }
#else
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sm.sw[0][r_base + r][lane << 2u]) = cur[r];
        if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw[0][r_base + lane][128u]) = cur[4];
        prim::block_sync();
        const u32 *sw0 = sm.sw[0][g], *sw1 = sm.sw[0][g + 8u];
        u32 ch_blk = p << 4u;
        mv_mma_blk<NT, 0u>(sw0, sw1, warp, 0u, 0u, 16u, x, x_row, m, k, ch_blk, g, t, acc);
        mv_mma_blk<NT, 1u>(sw0, sw1, warp, 0u, 0u, 16u, x, x_row, m, k, ch_blk, g, t, acc);
        mv_mma_blk<NT, 2u>(sw0, sw1, warp, 0u, 0u, 16u, x, x_row, m, k, ch_blk, g, t, acc);
        mv_mma_blk<NT, 3u>(sw0, sw1, warp, 0u, 0u, 16u, x, x_row, m, k, ch_blk, g, t, acc);
#endif
#endif
    } else {
#if MV_K512_CO && MV_K512 && !MV_PLANAR
    u64 l16 = u64(lane) << 4u;
    bool full_n = (n0 + 16u <= n);
    auto load_co = [&](u32 ch, bool first_odd) {
        u32 odd = ch & 1u;
        u64 off = u64(ch) * 528ull + (odd ? 16ull : 0ull);
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            u32 gr = n0 + r_base + r;
            cur[r] = (full_n || gr < n) ? mv_ld_evict4(w + u64(gr) * row_bytes + off + l16, pol)
                                        : make_uint4(0u, 0u, 0u, 0u);
        }
        if (!odd) {
            if (lane < 8u && ((lane & 1u) == 0u || ch + 1u < ch1)) {
                u32 gr = n0 + r_base + (lane >> 1u);
                cur[4] = (full_n || gr < n)
                    ? mv_ld_evict4(w + u64(gr) * row_bytes + off + 512ull + (u64(lane & 1u) << 4u), pol)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        } else if (first_odd && lane < 4u) {
            u32 gr = n0 + r_base + lane;
            cur[4] = (full_n || gr < n) ? mv_ld_evict4(w + u64(gr) * row_bytes + off - 16ull, pol)
                                        : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    if (!MV_EARLY) TESSERA_PDL();
    if (ch0 < ch1) load_co(ch0, true);
    if (MV_EARLY) TESSERA_PDL();
#pragma unroll 1
    for (u32 ch = ch0; ch < ch1; ch++) {
        u32 buf = (ch - ch0) & 1u, odd = ch & 1u;
        mv_stage4(sm.sw[buf], r_base, (lane + odd) << 2u, cur);
        if (!odd) {
            if (lane < 8u && (lane & 1u) == 0u)
                *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + (lane >> 1u)][128u]) = cur[4];
        } else if (ch == ch0 && lane < 4u) {
            *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + lane][0u]) = cur[4];
        }
        prim::block_sync();
        if (!odd && ch + 1u < ch1 && lane < 8u && (lane & 1u) == 1u)
            *reinterpret_cast<uint4*>(&sm.sw[buf ^ 1u][r_base + (lane >> 1u)][0u]) = cur[4];
        bool has_n = (ch + 1u < ch1), fast_n = has_n && full_n;
        u32 odd_n = (ch + 1u) & 1u;
        const u8* wb_n = w + u64(n0 + r_base) * row_bytes + u64(ch + 1u) * 528ull + (odd_n ? 16ull : 0ull);
        mv_pipe4<NT>(sm.sw[buf][g], sm.sw[buf][g + 8u], warp, 0u, 0u, 16u, x, x_row, m, k, ch << 4u, g, t, acc,
                     [&](u32 st) {
                         if (st < 3u) {
                             if (fast_n) cur[st] = mv_ld_evict4(wb_n + u64(st) * row_bytes + l16, pol);
                         } else if (has_n) {
                             if (fast_n) {
                                 cur[3] = mv_ld_evict4(wb_n + 3ull * row_bytes + l16, pol);
                                 if (!odd_n && lane < 8u && ((lane & 1u) == 0u || ch + 2u < ch1))
                                     cur[4] = mv_ld_evict4(wb_n + u64(lane >> 1u) * row_bytes + 512ull + (u64(lane & 1u) << 4u), pol);
                             } else {
                                 load_co(ch + 1u, false);
                             }
                         }
                     });
    }
#elif MV_K256 && !MV_PLANAR
    u64 l16 = u64(lane) << 4u;
    u32 sub = lane >> 4u, l16_h = (lane & 15u) << 4u;
    bool full_n = (n0 + 16u <= n);
    bool has_half = (ch0 < ch1) && (ch1 == nchunks);
    u32 full_end = has_half ? (ch1 - 1u) : ch1;
    auto ld_full = [&](u32 ch) {
        u64 off = u64(ch) * 528ull;
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) {
            u32 gr = n0 + r_base + r;
            u64 base = u64(gr) * row_bytes + off;
            cur[r] = (full_n || gr < n) ? mv_ld_evict4(w + (base & ~15ull) + l16, pol) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (lane < 8u) {
            u32 r = lane & 3u, gr = n0 + r_base + r, tc = 32u + (lane >> 2u);
            u64 base = u64(gr) * row_bytes + off;
            cur[4] = ((full_n || gr < n) && (tc == 32u || (r & 1u) != 0u))
                ? mv_ld_evict4(w + (base & ~15ull) + (u64(tc) << 4u), pol)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto ld_half = [&](u32 ch, u32 st) {
        u64 off = u64(ch) * 528ull;
        if (st < 2u) {
            u32 gr = n0 + r_base + (st << 1u) + sub;
            u64 base = u64(gr) * row_bytes + off;
            cur[st] = (full_n || gr < n) ? mv_ld_evict4(w + (base & ~15ull) + l16_h, pol) : make_uint4(0u, 0u, 0u, 0u);
        } else if (lane < 4u) {
            u32 gr = n0 + r_base + lane;
            if (full_n || gr < n) {
                u64 base = u64(gr) * row_bytes + off;
                if ((lane & 1u) != 0u || gr + 1u < n) cur[4] = mv_ld_evict4(w + (base & ~15ull) + 256ull, pol);
                else {
                    uint2 lo = __ldg(reinterpret_cast<const uint2*>(w + base + 256ull));
                    cur[4] = make_uint4(lo.x, lo.y, 0u, 0u);
                }
            } else {
                cur[4] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    if (!MV_EARLY) TESSERA_PDL();
    if (ch0 < full_end) ld_full(ch0);
    else if (has_half) { ld_half(ch0, 0u); ld_half(ch0, 1u); ld_half(ch0, 2u); }
    if (MV_EARLY) TESSERA_PDL();
#pragma unroll 1
    for (u32 ch = ch0; ch < full_end; ch++) {
        u32 buf = (ch - ch0) & 1u;
        mv_stage4(sm.sw[buf], r_base, lane << 2u, cur);
        if (lane < 8u && (lane < 4u || (lane & 1u) != 0u))
            *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + (lane & 3u)][(32u + (lane >> 2u)) << 2u]) = cur[4];
        prim::block_sync();
        bool n_full = (ch + 1u < full_end), n_half = (ch + 1u == full_end) && has_half;
        u64 off_n = u64(ch + 1u) * 528ull;
        auto ld_r = [&](u32 r) -> uint4 {
            u32 gr = n0 + r_base + r;
            u64 base = u64(gr) * row_bytes + off_n;
            return (full_n || gr < n) ? mv_ld_evict4(w + (base & ~15ull) + l16, pol) : make_uint4(0u, 0u, 0u, 0u);
        };
        mv_pipe4<NT>(sm.sw[buf][g], sm.sw[buf][g + 8u], warp, 0u, 0u, 16u, x, x_row, m, k, ch << 4u, g, t, acc,
                     [&](u32 st) {
                         if (st < 3u) {
                             if (n_full) cur[st] = ld_r(st);
                             else if (n_half) ld_half(ch + 1u, st);
                         } else if (n_full) {
                             cur[3] = ld_r(3u);
                             if (lane < 8u) {
                                 u32 r = lane & 3u, gr = n0 + r_base + r, tc = 32u + (lane >> 2u);
                                 if ((full_n || gr < n) && (tc == 32u || (r & 1u) != 0u)) {
                                     u64 base = u64(gr) * row_bytes + off_n;
                                     cur[4] = mv_ld_evict4(w + (base & ~15ull) + (u64(tc) << 4u), pol);
                                 }
                             }
                         }
                     });
    }
    if (has_half) {
        u32 ch = full_end, buf = (ch - ch0) & 1u;
        mv_half_stage(sm.sw[buf], r_base, lane, cur[0], cur[1], cur[4]);
        const u32 *sw0 = sm.sw[buf][g], *sw1 = sm.sw[buf][g + 8u];
        u32 ch_blk = ch << 4u, ph_w = (g & 1u) << 1u;
#pragma unroll
        for (u32 blk = 0u; blk < 2u; blk++) {
            u32 fa[4], sa, bidx = (warp << 1u) + blk;
            mv_half_fa(sw0, sw1, warp, blk, ph_w, t, fa, sa);
            mv_mma_core<NT>(fa, sa, x, x_row, m, k, (ch_blk + bidx) << 5u, g, t, acc);
        }
    }
#else
    if (!MV_EARLY) TESSERA_PDL();
    if (ch0 < ch1) {
#if MV_PLANAR
        mv_load_wp(wc, ws, n0, r_base, n, k, nblk, ch0, nchunks, lane, pol, cur);
#else
        mv_load_w(w, n0, r_base, n, nblk, row_bytes, w_total, ch0, nchunks, lane, pol, cur, cur_ph);
#endif
    }
    if (MV_EARLY) TESSERA_PDL();
#pragma unroll 1
    for (u32 ch = ch0; ch < ch1; ch++) {
        u32 buf = (ch - ch0) & 1u;
#if MV_PLANAR || MV_K512
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + r][lane << 2u]) = cur[r];
        if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + lane][128u]) = cur[4];
#else
        if (lane < 4u) sm.k.w_ph[buf][r_base + lane] = cur_ph;
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sm.k.sw[buf][r_base + r][lane << 2u]) = cur[r];
        if (lane < 8u) *reinterpret_cast<uint4*>(&sm.k.sw[buf][r_base + (lane & 3u)][(32u + (lane >> 2u)) << 2u]) = cur[4];
#endif
        prim::block_sync();
        u32 nb = min(16u, nblk - (ch << 4u)), ch_blk = ch << 4u;
#if MV_PLANAR || MV_K512
        const u32 *sw0 = sm.sw[buf][g], *sw1 = sm.sw[buf][g + 8u];
        u32 ph0 = 0u, ph1 = 0u;
#else
        const u32 *sw0 = sm.k.sw[buf][g], *sw1 = sm.k.sw[buf][g + 8u];
        u32 ph0 = u32(sm.k.w_ph[buf][g]), ph1 = u32(sm.k.w_ph[buf][g + 8u]);
#endif
        bool has_n = (ch + 1u < ch1);
        bool fast_n = has_n && (n0 + 16u <= n) && (MV_K512 || (ch + 2u < nchunks));
        u64 l16 = u64(lane) << 4u;
#if MV_PLANAR
        const u8* cb_n = wc + u64(n0 + r_base) * u64(k) + (u64(ch + 1u) << 9u);
        auto ld_row = [&](u32 r) -> uint4 { return mv_ld_evict4(cb_n + u64(r) * u64(k) + l16, pol); };
        if (fast_n) cur[0] = ld_row(0u);
#else
        u64 b_off_n = u64((ch + 1u) << 4u) * 33ull;
        const u8* wb_n = w + u64(n0 + r_base) * row_bytes + b_off_n;
        auto ld_row = [&](u32 r) -> uint4 {
            if constexpr (MV_K512 != 0) return mv_ld_evict4(wb_n + u64(r) * row_bytes + l16, pol);
            u64 base = u64(n0 + r_base + r) * row_bytes + b_off_n;
            return mv_ld_evict4(w + (base & ~15ull) + l16, pol);
        };
        if (fast_n) {
            if constexpr (MV_K512 == 0) {
                if (lane < 4u) cur_ph = u8((u64(n0 + r_base + lane) * row_bytes + b_off_n) & 15ull);
            }
            cur[0] = ld_row(0u);
        }
#endif
        mv_mma_blk<NT, 0u>(sw0, sw1, warp, ph0, ph1, nb, x, x_row, m, k, ch_blk, g, t, acc);
        if (fast_n) cur[1] = ld_row(1u);
        mv_mma_blk<NT, 1u>(sw0, sw1, warp, ph0, ph1, nb, x, x_row, m, k, ch_blk, g, t, acc);
        if (fast_n) cur[2] = ld_row(2u);
        mv_mma_blk<NT, 2u>(sw0, sw1, warp, ph0, ph1, nb, x, x_row, m, k, ch_blk, g, t, acc);
        if (has_n) {
            if (fast_n) {
                cur[3] = ld_row(3u);
#if MV_PLANAR
                if (lane < 4u)
                    cur[4] = mv_ld_wps(ws + u64(n0 + r_base + lane) * u64(nblk) + (u64(ch + 1u) << 4u), true, pol);
#elif MV_K512
                if (lane < 4u) cur[4] = mv_ld_evict4(wb_n + u64(lane) * row_bytes + 512ull, pol);
#else
                if (lane < 8u) {
                    u64 base = u64(n0 + r_base + (lane & 3u)) * row_bytes + b_off_n;
                    cur[4] = mv_ld_evict4(w + (base & ~15ull) + (u64(32u + (lane >> 2u)) << 4u), pol);
                }
#endif
            } else {
#if MV_PLANAR
                mv_load_wp(wc, ws, n0, r_base, n, k, nblk, ch + 1u, nchunks, lane, pol, cur);
#else
                mv_load_w(w, n0, r_base, n, nblk, row_bytes, w_total, ch + 1u, nchunks, lane, pol, cur, cur_ph);
#endif
            }
        }
        mv_mma_blk<NT, 3u>(sw0, sw1, warp, ph0, ph1, nb, x, x_row, m, k, ch_blk, g, t, acc);
    }
#endif
    }
#endif
    if constexpr (!(ONE_CH || (MV_ONE_HALF != 0))) prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = (ti << 3u) + (t << 1u);
        sm.red[warp][tr][g] = acc[ti][0]; sm.red[warp][tr + 1u][g] = acc[ti][1];
        sm.red[warp][tr][g + 8u] = acc[ti][2]; sm.red[warp][tr + 1u][g + 8u] = acc[ti][3];
    }
    prim::block_sync();
}
template <typename SM>
TESSERA_FN float mv_red_sum(const SM& sm, u32 tr, u32 col) {
    return sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] + sm.red[3][tr][col];
}
TESSERA_FN float mv_part_sum(const float* pb, u32 ks, u64 tile_elems) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    u32 sp = 0u;
    for (; sp + 4u <= ks; sp += 4u) {
        s0 += __ldcg(pb + u64(sp) * tile_elems);
        s1 += __ldcg(pb + u64(sp + 1u) * tile_elems);
        s2 += __ldcg(pb + u64(sp + 2u) * tile_elems);
        s3 += __ldcg(pb + u64(sp + 3u) * tile_elems);
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; sp < ks; sp++) s += __ldcg(pb + u64(sp) * tile_elems);
    return s;
}
// Writes this split's tile partials, then counts the split.
template <u32 NT, typename SM>
TESSERA_FN bool mv_split_last(const SM& sm, float* __restrict__ part, u32* __restrict__ cnt,
                              u64 p_base, u32 ob, u32 total, u32 m, u32 tid, u32& is_last) {
    constexpr u32 GRP_T = NT * 32u;
    if (tid < GRP_T) {
        u32 tr = tid >> 2u, c4 = (tid & 3u) << 2u;
        if (tr < m) {
            float4 v = make_float4(mv_red_sum(sm, tr, c4), mv_red_sum(sm, tr, c4 + 1u),
                                   mv_red_sum(sm, tr, c4 + 2u), mv_red_sum(sm, tr, c4 + 3u));
            *reinterpret_cast<float4*>(part + p_base + (u64(tr) << 4u) + u64(c4)) = v;
        }
    }
    return mv_split_done(cnt, ob, total, tid, is_last);
}
template <u32 NT, bool SPLIT>
TESSERA_FN void mv_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                       const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out,
                       float* __restrict__ part, u32* __restrict__ cnt,
                       u32 m, u32 n, u32 k, u32 mode, u32 ks) {
    constexpr u32 M_PAD = NT * 8u;
    constexpr bool ONE_CH = (MV_K512 != 0) && (MV_ONE_CHUNK != 0);
    __shared__ MvSmem<M_PAD, ONE_CH> sm; __shared__ u32 is_last;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 nb_tiles = (n + MV_BN - 1u) >> 4u, ob = SPLIT ? (blockIdx.x % nb_tiles) : blockIdx.x;
    u32 p = SPLIT ? (blockIdx.x / nb_tiles) : 0u, n0 = ob << 4u;
    u32 nchunks = ((k >> 5u) + 15u) >> 4u;
#if defined(MV_SPLITS)
    if constexpr (SPLIT && NT == 1u) ks = MV_SPLITS;
#endif
    // check_bounds limits ks * nchunks to u32.
    u32 ch0 = SPLIT ? (p * nchunks) / ks : 0u;
    u32 ch1 = SPLIT ? ((p + 1u) * nchunks) / ks : nchunks;
    mv_accum_tile<NT, ONE_CH>(sm, x, w, n0, n, m, k, ch0, ch1, p, warp, lane, g, t);
    u32 col = tid & 15u, tr0 = tid >> 4u, gc = n0 + col;
    if constexpr (!SPLIT) {
        (void)part; (void)cnt; (void)is_last;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3u);
            if (tr < m && gc < n) {
                float v = mv_red_sum(sm, tr, col);
                mma::store_y(out, u64(tr) * u64(n) + u64(gc), mv_epi(v, mode, other, tr, gc, n));
            }
        }
    } else {
        u64 tile_elems = u64(m) << 4u, ob_base = u64(ob) * u64(ks) * tile_elems, p_base = ob_base + u64(p) * tile_elems;
        if (!mv_split_last<NT>(sm, part, cnt, p_base, ob, ks, m, tid, is_last)) return;
        constexpr u32 GRP_T = NT * 32u, NGRP = MV_THREADS / GRP_T;
        u32 grp = tid / GRP_T, ltid = tid % GRP_T, tr = ltid >> 2u, c4 = (ltid & 3u) << 2u;
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tr < m) {
            const float* pb = part + ob_base + (u64(tr) << 4u) + u64(c4);
            for (u32 sp = grp; sp < ks; sp += NGRP) {
                float4 v = mv_ld_cg4(pb + u64(sp) * tile_elems);
                s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
            }
            sm.red[grp][tr][c4] = s.x; sm.red[grp][tr][c4 + 1u] = s.y;
            sm.red[grp][tr][c4 + 2u] = s.z; sm.red[grp][tr][c4 + 3u] = s.w;
        }
        prim::block_sync();
        if (grp == 0u && tr < m) {
            float o4[4] = {sm.red[0][tr][c4], sm.red[0][tr][c4 + 1u], sm.red[0][tr][c4 + 2u], sm.red[0][tr][c4 + 3u]};
#pragma unroll
            for (u32 gi = 1u; gi < NGRP; gi++) {
                o4[0] += sm.red[gi][tr][c4]; o4[1] += sm.red[gi][tr][c4 + 1u];
                o4[2] += sm.red[gi][tr][c4 + 2u]; o4[3] += sm.red[gi][tr][c4 + 3u];
            }
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                u32 gcj = n0 + c4 + j;
                if (gcj < n)
                    mma::store_y(out, u64(tr) * u64(n) + u64(gcj), mv_epi(o4[j], mode, other, tr, gcj, n));
            }
        }
    }
}
#endif
}  // namespace
#if MV_BLACKWELL
#define MV_BODY(CALL, STUB) CALL
#else
#define MV_BODY(CALL, STUB) STUB
#endif
#define MV_CAT2(a, b) a##b
#define MV_CAT(a, b) MV_CAT2(a, b)
#if MV_PLANAR
#define MV_NAME(s) MV_CAT(cuda_mxfp8p_, s)
#define MV_HCDI_NAME(s) MV_CAT(cuda_hc_down_inject_mxfp8p_, s)
#else
#define MV_NAME(s) MV_CAT(cuda_mxfp8_, s)
#define MV_HCDI_NAME(s) MV_CAT(cuda_hc_down_inject_mxfp8_, s)
#endif
#ifndef MV_NO_ENTRIES
#if MV_FMA_M > 0
#if !defined(MV_MULTI)
extern "C" __global__ __launch_bounds__(MV_FMA_THREADS, MV_FMA_BLK) void MV_NAME(verify_m8)(
    const mma::x_t* __restrict__ x, const u8* __restrict__ w,
    const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out,
    u32 m, u32 n, u32 k, u32 mode) {
    MV_BODY((mv_fma_run<MV_FMA_M, MV_FMA_WARPS>(x, w, other, out, m, n, k, mode)),
            ((void)x, (void)w, (void)other, (void)out, (void)m, (void)n, (void)k, (void)mode));
}
#elif defined(MV_PLAIN)
#define MV_FMA_MDEF(NAME, C) extern "C" __global__ __launch_bounds__(MV_FMA_THREADS, MV_FMA_MBLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w0, const u8* __restrict__ w1, const u8* __restrict__ w2, const u8* __restrict__ w3, mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1, mma::y_t* __restrict__ y2, mma::y_t* __restrict__ y3, u32 m, u32 n0, u32 n1, u32 n2, u32 n3, u32 k) { MV_BODY((mv_fma_multi_run<MV_FMA_M, MV_FMA_WARPS, C>(x, w0, w1, w2, w3, y0, y1, y2, y3, m, n0, n1, n2, n3, k)), ((void)x, (void)w0, (void)w1, (void)w2, (void)w3, (void)y0, (void)y1, (void)y2, (void)y3, (void)m, (void)n0, (void)n1, (void)n2, (void)n3, (void)k)); }
#if MV_MULTI == 2
MV_FMA_MDEF(MV_NAME(verify_m8_c2), 2u)
#elif MV_MULTI == 3
MV_FMA_MDEF(MV_NAME(verify_m8_c3), 3u)
#elif MV_MULTI == 4
MV_FMA_MDEF(MV_NAME(verify_m8_c4), 4u)
#endif
#undef MV_FMA_MDEF
#endif
#else
#if MV_BN32
#define MV_RUN mv_bn32_run
#else
#define MV_RUN mv_run
#endif
#define MV_DEF(NAME, NT, BLK) extern "C" __global__ __launch_bounds__(MV_THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode) { MV_BODY((MV_RUN<NT, false>(x, w, other, out, nullptr, nullptr, m, n, k, mode, 1u)), ((void)x, (void)w, (void)other, (void)out, (void)m, (void)n, (void)k, (void)mode)); }
#define MV_SK_DEF(NAME, NT, BLK) extern "C" __global__ __launch_bounds__(MV_THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode, u32 ks, float* __restrict__ part, u32* __restrict__ cnt) { MV_BODY((MV_RUN<NT, true>(x, w, other, out, part, cnt, m, n, k, mode, ks)), ((void)x, (void)w, (void)other, (void)out, (void)m, (void)n, (void)k, (void)mode, (void)ks, (void)part, (void)cnt)); }
MV_DEF(MV_NAME(verify_m8), 1u, MV_M8_BLK)
MV_DEF(MV_NAME(verify_m16), 2u, MV_M16_BLK)
MV_SK_DEF(MV_NAME(verify_m8_sk), 1u, MV_SK_M8_BLK)
MV_SK_DEF(MV_NAME(verify_m16_sk), 2u, MV_SK_M16_BLK)
#undef MV_DEF
#undef MV_SK_DEF
#undef MV_RUN
#endif
#undef MV_BODY
#endif
#endif
