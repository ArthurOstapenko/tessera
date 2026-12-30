// Blackwell M=5..16 wide BN=32, K_STEP=256 MXFP8 verify engine.
#ifndef TESSERA_MV_BN32_CUH
#define TESSERA_MV_BN32_CUH

#if defined(TESSERA_CUDA) && MV_BLACKWELL && MV_FMA_M == 0 && MV_BN32
namespace {

#if MV_BN32_CPA
TESSERA_FN void mv_cpa16(void* smem, const void* gmem) {
    u32 sa = static_cast<u32>(__cvta_generic_to_shared(smem));
#if MV_PLANAR
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(sa), "l"(gmem));
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(gmem));
#endif
}
TESSERA_FN void mv_cpa_commit() { asm volatile("cp.async.commit_group;"); }
TESSERA_FN void mv_cpa_wait0() { asm volatile("cp.async.wait_group 0;"); }
#endif

constexpr u32 MV_BN32_BUFS = MV_BN32_CPA ? 2u : 1u;

template <u32 M_PAD>
union alignas(16) MvBn32Smem {
#if MV_PLANAR
    u32 sw[MV_BN32_BUFS][32][64];
#else
    u32 sw[MV_BN32_BUFS][32][68];
#endif
    float red[4][M_PAD][33];
};

#if MV_PLANAR
template <u32 NT>
TESSERA_FN void mv_bn32_pblk(const u32* s0a, const u32* s1a, const u32* s0b, const u32* s1b,
                             u32 warp, u32 blk, u32 b0, u32 sa0, u32 sa1, u32 g, u32 t,
                             const mma::x_t* __restrict__ x, const mma::x_t* const x_row[NT],
                             u32 m, u32 k, float acc0[NT][4], float acc1[NT][4]) {
    u32 kb = (b0 + blk) << 5u;
    u32 fb[NT][2], sb[NT], uam32[NT];
    bool any_inf;
    mv_quant_x<NT>(x_row, m, kb, g, fb, sb, uam32, any_inf);
    u32 w0 = (((warp << 1u) + blk) << 3u) + t;
    u32 fa0[4] = {s0a[w0], s1a[w0], s0a[w0 + 4u], s1a[w0 + 4u]};
    u32 fa1[4] = {s0b[w0], s1b[w0], s0b[w0 + 4u], s1b[w0 + 4u]};
    mv_mma_issue<NT>(fa0, sa0, fb, sb, uam32, any_inf, x, m, k, kb, g, t, acc0);
    mv_mma_issue<NT>(fa1, sa1, fb, sb, uam32, any_inf, x, m, k, kb, g, t, acc1);
}
#else
template <u32 NT>
TESSERA_FN void mv_bn32_blk(const u32* s0a, const u32* s1a, const u32* s0b, const u32* s1b,
                            u32 warp, u32 blk, u32 ch, u32 ph_w, u32 g, u32 t,
                            const mma::x_t* __restrict__ x, const mma::x_t* const x_row[NT],
                            u32 m, u32 k, float acc0[NT][4], float acc1[NT][4]) {
    u32 bidx = (warp << 1u) + blk, off = bidx * 33u;
    u32 kb = ((ch << 3u) + bidx) << 5u;
    u32 fb[NT][2], sb[NT], uam32[NT];
    bool any_inf;
    mv_quant_x<NT>(x_row, m, kb, g, fb, sb, uam32, any_inf);
    u32 sa0 = u32(reinterpret_cast<const u8*>((t & 1u) ? s1a : s0a)[off + (ph_w << 2u)]);
    u32 sa1 = u32(reinterpret_cast<const u8*>((t & 1u) ? s1b : s0b)[off + (ph_w << 2u)]);
    u32 w0 = ((off + 1u) >> 2u) + ph_w + t;
    u32 fa0[4], fa1[4];
    mv_load_fa256(s0a, s1a, warp, blk, w0, fa0);
    mv_load_fa256(s0b, s1b, warp, blk, w0, fa1);
    mv_mma_issue<NT>(fa0, sa0, fb, sb, uam32, any_inf, x, m, k, kb, g, t, acc0);
    mv_mma_issue<NT>(fa1, sa1, fb, sb, uam32, any_inf, x, m, k, kb, g, t, acc1);
}
#endif

template <u32 NT, bool SPLIT>
TESSERA_FN void mv_bn32_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                            const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out,
                            float* __restrict__ part, u32* __restrict__ cnt,
                            u32 m, u32 n, u32 k, u32 mode, u32 ks) {
    constexpr u32 M_PAD = NT * 8u;
    __shared__ MvBn32Smem<M_PAD> sm;
    __shared__ u32 is_last;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 nb_tiles = (n + 31u) >> 5u, ob = SPLIT ? (blockIdx.x % nb_tiles) : blockIdx.x;
    u32 p = SPLIT ? (blockIdx.x / nb_tiles) : 0u, n0 = ob << 5u;
    u32 r_base = warp << 3u, nblk = k >> 5u, nchunks = k >> 8u;
    u32 ch0 = SPLIT ? (p * nchunks) / ks : 0u;
    u32 ch1 = SPLIT ? ((p + 1u) * nchunks) / ks : nchunks;
    u64 row_bytes = u64(nblk) * 33ull;
    const mma::x_t* x_row[NT];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) x_row[ti] = x + u64((ti << 3u) + g) * u64(k) + u64(t << 2u);
    float acc0[NT][4], acc1[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        acc0[ti][0] = acc0[ti][1] = acc0[ti][2] = acc0[ti][3] = 0.0f;
        acc1[ti][0] = acc1[ti][1] = acc1[ti][2] = acc1[ti][3] = 0.0f;
    }
    u32 sub = lane >> 4u, l15 = lane & 15u;
    u64 l16 = u64(l15) << 4u;
    bool full_n = (n0 + 32u <= n);
#if MV_PLANAR
    (void)row_bytes;
    const u8 *wc = w + 128ull, *ws = mv_planar_scales(w);
    u32 sc_r0 = n0 + g + ((t & 1u) << 3u), sc_r1 = sc_r0 + 16u;
#else
    u32 odd_row = ((nchunks & 1u) != 0u) ? (g & 1u) : 0u;
#endif
    auto step_blk = [&](u32 buf, u32 ch, u32 blk, u32 sa0_p, u32 sa1_p) {
        const u32 *s0a = sm.sw[buf][g], *s1a = sm.sw[buf][g + 8u];
        const u32 *s0b = sm.sw[buf][g + 16u], *s1b = sm.sw[buf][g + 24u];
#if MV_PLANAR
        u32 b0 = (ch << 3u) + (warp << 1u);
        u32 sa0 = (blk == 0u) ? (sa0_p & 0xFFu) : (sa0_p >> 8u);
        u32 sa1 = (blk == 0u) ? (sa1_p & 0xFFu) : (sa1_p >> 8u);
        mv_bn32_pblk<NT>(s0a, s1a, s0b, s1b, warp, blk, b0, sa0, sa1, g, t, x, x_row, m, k, acc0, acc1);
#else
        (void)sa0_p;
        (void)sa1_p;
        u32 ph_w = (odd_row ^ (ch & 1u)) << 1u;
        mv_bn32_blk<NT>(s0a, s1a, s0b, s1b, warp, blk, ch, ph_w, g, t, x, x_row, m, k, acc0, acc1);
#endif
    };
    auto ld_scales = [&](u32 ch, u32& sa0_p, u32& sa1_p) {
#if MV_PLANAR
        u32 b0 = (ch << 3u) + (warp << 1u);
        sa0_p = (sc_r0 < n) ? u32(__ldg(reinterpret_cast<const u16*>(ws + u64(sc_r0) * u64(nblk) + b0))) : 0u;
        sa1_p = (sc_r1 < n) ? u32(__ldg(reinterpret_cast<const u16*>(ws + u64(sc_r1) * u64(nblk) + b0))) : 0u;
#else
        (void)ch;
        sa0_p = 0u;
        sa1_p = 0u;
#endif
    };

#if MV_BN32_CPA
    auto issue = [&](u32 ch, u32 buf) {
#if MV_PLANAR
        u64 off = u64(ch) << 8u;
#else
        u64 off = u64(ch) * 264ull;
#endif
#pragma unroll
        for (u32 rp = 0u; rp < 4u; rp++) {
            u32 r = r_base + (rp << 1u) + sub, gr = n0 + r;
            if (full_n || gr < n) {
#if MV_PLANAR
                mv_cpa16(&sm.sw[buf][r][l15 << 2u], wc + u64(gr) * u64(k) + off + l16);
#else
                u64 base = u64(gr) * row_bytes + off;
                mv_cpa16(&sm.sw[buf][r][l15 << 2u], w + (base & ~15ull) + l16);
#endif
            } else {
                *reinterpret_cast<uint4*>(&sm.sw[buf][r][l15 << 2u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#if !MV_PLANAR
        if (lane < 8u) {
            u32 r = r_base + lane, gr = n0 + r;
            if (full_n || gr < n) {
                u64 base = u64(gr) * row_bytes + off;
                if (((base & 15ull) != 0ull) || (gr + 1u < n) || (off + 264ull < row_bytes)) {
                    mv_cpa16(&sm.sw[buf][r][64u], w + (base & ~15ull) + 256ull);
                } else {
                    uint2 lo = __ldg(reinterpret_cast<const uint2*>(w + base + 256ull));
                    *reinterpret_cast<uint4*>(&sm.sw[buf][r][64u]) = make_uint4(lo.x, lo.y, 0u, 0u);
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.sw[buf][r][64u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#endif
        mv_cpa_commit();
    };
    if (!MV_EARLY) TESSERA_PDL();
    if (ch0 < ch1) issue(ch0, 0u);
    if (MV_EARLY) TESSERA_PDL();
#pragma unroll 1
    for (u32 ch = ch0; ch < ch1; ch++) {
        u32 buf = (ch - ch0) & 1u;
        mv_cpa_wait0();
        prim::block_sync();
        if (ch + 1u < ch1) issue(ch + 1u, buf ^ 1u);
        u32 sa0_p, sa1_p;
        ld_scales(ch, sa0_p, sa1_p);
        step_blk(buf, ch, 0u, sa0_p, sa1_p);
        step_blk(buf, ch, 1u, sa0_p, sa1_p);
    }
#else
    u64 pol = mv_evict_pol();
    uint4 cur[5];
    auto ch_off = [](u32 ch) -> u64 {
#if MV_PLANAR
        return u64(ch) << 8u;
#else
        return u64(ch) * 264ull;
#endif
    };
    auto ld_pair = [&](u32 rp, u64 off) -> uint4 {
        u32 gr = n0 + r_base + (rp << 1u) + sub;
        if (!full_n && gr >= n) return make_uint4(0u, 0u, 0u, 0u);
#if MV_PLANAR
        return mv_ld_evict4(wc + u64(gr) * u64(k) + off + l16, pol);
#else
        u64 base = u64(gr) * row_bytes + off;
        return mv_ld_evict4(w + (base & ~15ull) + l16, pol);
#endif
    };
    auto ld_tail = [&](u64 off) {
#if MV_PLANAR
        (void)off;
#else
        if (lane < 8u) {
            u32 gr = n0 + r_base + lane;
            if (full_n || gr < n) {
                u64 base = u64(gr) * row_bytes + off;
                if (((base & 15ull) != 0ull) || (gr + 1u < n) || (off + 264ull < row_bytes)) {
                    cur[4] = mv_ld_evict4(w + (base & ~15ull) + 256ull, pol);
                } else {
                    uint2 lo = __ldg(reinterpret_cast<const uint2*>(w + base + 256ull));
                    cur[4] = make_uint4(lo.x, lo.y, 0u, 0u);
                }
            } else {
                cur[4] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#endif
    };
    if (!MV_EARLY) TESSERA_PDL();
    if (ch0 < ch1) {
        u64 off = ch_off(ch0);
#pragma unroll
        for (u32 rp = 0u; rp < 4u; rp++) cur[rp] = ld_pair(rp, off);
        ld_tail(off);
    }
    if (MV_EARLY) TESSERA_PDL();
#pragma unroll 1
    for (u32 ch = ch0; ch < ch1; ch++) {
#pragma unroll
        for (u32 rp = 0u; rp < 4u; rp++) {
            *reinterpret_cast<uint4*>(&sm.sw[0][r_base + (rp << 1u) + sub][l15 << 2u]) = cur[rp];
        }
#if !MV_PLANAR
        if (lane < 8u) *reinterpret_cast<uint4*>(&sm.sw[0][r_base + lane][64u]) = cur[4];
#endif
        prim::block_sync();
        bool has_n = (ch + 1u < ch1);
        u64 off_n = ch_off(ch + 1u);
        if (has_n) {
            cur[0] = ld_pair(0u, off_n);
            cur[1] = ld_pair(1u, off_n);
        }
        u32 sa0_p, sa1_p;
        ld_scales(ch, sa0_p, sa1_p);
        step_blk(0u, ch, 0u, sa0_p, sa1_p);
        if (has_n) {
            cur[2] = ld_pair(2u, off_n);
            cur[3] = ld_pair(3u, off_n);
            ld_tail(off_n);
        }
        step_blk(0u, ch, 1u, sa0_p, sa1_p);
        if (has_n) prim::block_sync();
    }
#endif

    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = (ti << 3u) + (t << 1u);
        sm.red[warp][tr][g] = acc0[ti][0];
        sm.red[warp][tr + 1u][g] = acc0[ti][1];
        sm.red[warp][tr][g + 8u] = acc0[ti][2];
        sm.red[warp][tr + 1u][g + 8u] = acc0[ti][3];
        sm.red[warp][tr][g + 16u] = acc1[ti][0];
        sm.red[warp][tr + 1u][g + 16u] = acc1[ti][1];
        sm.red[warp][tr][g + 24u] = acc1[ti][2];
        sm.red[warp][tr + 1u][g + 24u] = acc1[ti][3];
    }
    prim::block_sync();
    if constexpr (!SPLIT) {
        (void)part;
        (void)cnt;
        (void)is_last;
        u32 col = tid & 31u, tr0 = tid >> 5u, gc = n0 + col;
#pragma unroll
        for (u32 it = 0u; it < NT * 2u; it++) {
            u32 tr = tr0 + (it << 2u);
            if (tr < m && gc < n) {
                float v = sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] + sm.red[3][tr][col];
                mma::store_y(out, u64(tr) * u64(n) + u64(gc), mv_epi(v, mode, other, tr, gc, n));
            }
        }
    } else {
        u64 tile_elems = u64(m) << 5u;
        u64 ob_base = u64(ob) * u64(ks) * tile_elems;
        u64 p_base = ob_base + u64(p) * tile_elems;
        u32 tr = tid >> 3u, c4 = (tid & 7u) << 2u;
        if (tr < m) {
            float4 v = make_float4(
                sm.red[0][tr][c4] + sm.red[1][tr][c4] + sm.red[2][tr][c4] + sm.red[3][tr][c4],
                sm.red[0][tr][c4 + 1u] + sm.red[1][tr][c4 + 1u] + sm.red[2][tr][c4 + 1u] + sm.red[3][tr][c4 + 1u],
                sm.red[0][tr][c4 + 2u] + sm.red[1][tr][c4 + 2u] + sm.red[2][tr][c4 + 2u] + sm.red[3][tr][c4 + 2u],
                sm.red[0][tr][c4 + 3u] + sm.red[1][tr][c4 + 3u] + sm.red[2][tr][c4 + 3u] + sm.red[3][tr][c4 + 3u]);
            *reinterpret_cast<float4*>(part + p_base + (u64(tr) << 5u) + u64(c4)) = v;
        }
        if (!mv_split_done(cnt, ob, ks, tid, is_last)) return;
        if (tr < m) {
            const float* pb = part + ob_base + (u64(tr) << 5u) + u64(c4);
            float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (u32 sp = 0u; sp < ks; sp++) {
                float4 v = mv_ld_cg4(pb + u64(sp) * tile_elems);
                s.x += v.x;
                s.y += v.y;
                s.z += v.z;
                s.w += v.w;
            }
            float o4[4] = {s.x, s.y, s.z, s.w};
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                u32 gcj = n0 + c4 + j;
                if (gcj < n)
                    mma::store_y(out, u64(tr) * u64(n) + u64(gcj), mv_epi(o4[j], mode, other, tr, gcj, n));
            }
        }
    }
}

}  // namespace
#endif  // defined(TESSERA_CUDA) && MV_BLACKWELL && MV_FMA_M == 0 && MV_BN32
#endif  // TESSERA_MV_BN32_CUH
