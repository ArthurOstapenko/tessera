#pragma once
// Half-M double-buffered btab helpers for BM=128 INT8 down prefill.
#if defined(TESSERA_CUDA) && defined(PF_INT8_F16) && PF_INT8_F16 != 0 && !PF_WG2 && PF_BM == 128u

namespace pf_s8 {

using namespace tessera;

template <u32 K2, u32 BOOK, u32 NT>
static __device__ __forceinline__ void blk_dec_half0(
    const u32* wtiles, const u32* btab0, u32 j, u32 lane,
    u32 wm_pk, u32 fa[4][4], float acc[NT][4], u32 ek = K2) {
    constexpr u32 BSB = TILE * 4u, SSB = TILE * 4u;
    constexpr u32 MAX_K2 = (K2 == 0u) ? (trellis::runtime_words / 256u) : K2;
    constexpr bool SINGLE = (K2 >= 8u) || (MAX_K2 > 8u);
    u32 w0, w1, w2, sh;
    w_addrs<K2, MAX_K2>(wtiles, j, lane, wm_pk, ek, w0, w1, w2, sh);
    u32 bt_a = smem_addr(btab0) + (lane << 3u);
    u32 sc_a = smem_addr(btab0 + 256u) + ((lane & 3u) << 3u);
    if constexpr (SINGLE) {
        dec_quad_any<K2, BOOK, MAX_K2, true>(w0, w1, w2, sh, ek, fa);
        mma_ti_run<NT, BSB, SSB, 4u, 0u, 8u, 0u, false>(fa, bt_a, sc_a, 8u, acc);
    } else {
        dec_mma_p01<K2, BOOK, MAX_K2, NT, BSB, SSB>(w0, w1, w2, sh, ek, bt_a, sc_a, fa, acc);
        mma_pair_tail<NT, BSB, SSB, 2u, 8u, 0u>(fa, bt_a, sc_a, acc);
    }
}

template <u32 NT, bool SINGLE = false>
static __device__ __forceinline__ void blk_mma_half1(
    const u32 fa[4][4], const u32* btab1, u32 lane, u32 hi_ti, float acc[NT][4]) {
    constexpr u32 BSB = TILE * 4u, SSB = TILE * 4u;
    u32 bt_a = smem_addr(btab1) + (lane << 3u);
    u32 sc_a = smem_addr(btab1 + 256u) + ((lane & 3u) << 3u);
    if constexpr (SINGLE) {
        if (hi_ti == 8u) mma_ti_run<NT, BSB, SSB, 4u, 8u, 16u, 8u, false>(fa, bt_a, sc_a, 16u, acc);
        else mma_ti_run<NT, BSB, SSB, 4u, 8u, 16u, 8u, true>(fa, bt_a, sc_a, 8u + hi_ti, acc);
    } else if (hi_ti == 8u) {
        mma_pair_tail<NT, BSB, SSB, 8u, 16u, 8u>(fa, bt_a, sc_a, acc);
    } else {
        mma_pair_part<NT, BSB, SSB, 8u, 16u, 8u>(fa, bt_a, sc_a, 8u + hi_ti, acc);
    }
}

template <u32 K2, u32 BOOK, u32 NT>
static __device__ __forceinline__ void blk_mma_lo(
    const u32* wtiles, const u32* btab_slot, u32 j, u32 lane,
    u32 active_ti, u32 wm_pk, float acc[NT][4], u32 ek = K2) {
    constexpr u32 BSB = TILE * 4u, SSB = TILE * 4u;
    constexpr u32 MAX_K2 = (K2 == 0u) ? (trellis::runtime_words / 256u) : K2;
    constexpr bool SINGLE = (K2 >= 8u) || (MAX_K2 > 8u);
    if constexpr (!SINGLE) {
        if (active_ti == 8u) {
            u32 fa[4][4];
            blk_dec_half0<K2, BOOK, NT>(wtiles, btab_slot, j, lane, wm_pk, fa, acc, ek);
            return;
        }
    }
    u32 w0, w1, w2, sh;
    w_addrs<K2, MAX_K2>(wtiles, j, lane, wm_pk, ek, w0, w1, w2, sh);
    u32 fa[4][4];
    dec_quad_any<K2, BOOK, MAX_K2, true>(w0, w1, w2, sh, ek, fa);
    u32 bt_a = smem_addr(btab_slot) + (lane << 3u);
    u32 sc_a = smem_addr(btab_slot + 256u) + ((lane & 3u) << 3u);
    if constexpr (SINGLE) mma_ti_run<NT, BSB, SSB, 4u, 0u, 8u, 0u, true>(fa, bt_a, sc_a, active_ti, acc);
    else mma_pair_part<NT, BSB, SSB, 0u, 8u, 0u>(fa, bt_a, sc_a, active_ti, acc);
}

template <u32 K2, u32 BOOK, u32 NT, u32 STRIDE, class LdW, class CpH>
static __device__ __forceinline__ void down_half_ld(
    const u8* base0, u32 stride, const u32* dslot, u32 chunks,
    u32 tid, u32 j, u32 lane, u32 active_ti, u32 wm_pk,
    u32 btab[2][8u * TILE], u32* wt0, u32* wt1, float acc0[NT][4],
    LdW ld_w, CpH cp_h, u32 ek = K2) {
    constexpr u32 MAX_K2 = (K2 == 0u) ? (trellis::runtime_words / 256u) : K2;
    constexpr bool SINGLE = (K2 >= 8u) || (MAX_K2 > 8u);
    u32 pref[trellis::blk_regs_b<MAX_K2, BOOK>];
    auto st_w = [&](u32* wt) {
        if constexpr (K2 == 0u) st_w_rt<MAX_K2>(ek, pref, tid, wt);
        else trellis::blk_store_b<K2, BOOK>(pref, tid, wt);
    };
    bool has_hi = active_ti > 8u;
    cp_h(btab[0], dslot, tid, has_hi ? 8u : active_ti);
    ld_w(base0, pref);
    st_w(wt0);
    matmul::cp_wait0();
    prim::block_sync();
    if (has_hi) {
        u32 hi_ti = active_ti - 8u;
        for (u32 c = 0u; c < chunks; c++) {
            u32 cur = c & 1u, nxt = cur ^ 1u;
            bool more = c + 1u < chunks;
            cp_h(btab[1], dslot + 8u * TILE, tid, hi_ti);
            if (more) {
                base0 += stride;
                ld_w(base0, pref);
                st_w(nxt ? wt1 : wt0);
            }
            u32 fa[4][4];
            blk_dec_half0<K2, BOOK, NT>(cur ? wt1 : wt0, btab[0], j, lane, wm_pk, fa, acc0, ek);
            matmul::cp_wait0();
            prim::block_sync();
            if (more) {
                dslot += STRIDE;
                cp_h(btab[0], dslot, tid, 8u);
            }
            blk_mma_half1<NT, SINGLE>(fa, btab[1], lane, hi_ti, acc0);
            if (more) {
                matmul::cp_wait0();
                prim::block_sync();
            }
        }
    } else {
        for (u32 c = 0u; c < chunks; c++) {
            u32 cur = c & 1u, nxt = cur ^ 1u;
            bool more = c + 1u < chunks;
            if (more) {
                cp_h(btab[nxt], dslot + u64(c + 1u) * STRIDE, tid, active_ti);
                base0 += stride;
                ld_w(base0, pref);
                st_w(nxt ? wt1 : wt0);
            }
            blk_mma_lo<K2, BOOK, NT>(cur ? wt1 : wt0, btab[cur], j, lane, active_ti, wm_pk, acc0, ek);
            if (more) {
                matmul::cp_wait0();
                prim::block_sync();
            }
        }
    }
}

template <u32 K2, u32 BOOK, u32 NT, u32 STRIDE, class GetPol, class LdW, class CpH>
static __device__ __forceinline__ void down_half_loop(
    const pf_down_tile& pt, u32 n, u32 ffn, u32 TB, const u32* dslot, u32 chunks,
    u32 tid, u32 j, u32 lane, GetPol get_pol, u64* mbar,
    u32 btab[2][8u * TILE], u32* wt0, u32* wt1, float acc0[NT][4],
    LdW ld_w, CpH cp_h) {
    constexpr u32 MAX_K2 = (K2 == 0u) ? (trellis::runtime_words / 256u) : K2;
    constexpr bool SINGLE = (K2 >= 8u) || (MAX_K2 > 8u);
    u32 active_ti = pt.active_ti;
    u32 ek = (K2 == 0u) ? pt.ek : K2;
    auto get_stride = [&]() -> u32 { return (pt.in_side ? (n >> 1u) : 64u) * TB; };
    auto get_base = [&]() -> const u8* {
        return pt.mat + u64(pt.ob0) * ((pt.in_side ? 64ull : u64(ffn >> 1u)) * u64(TB));
    };
    u32 wm_pk = 0u;
    if constexpr (K2 == 0u) wm_pk = pack_wm_rt<BOOK, MAX_K2>(ek, lane);
    else wm_pk = pack_wm<K2, BOOK>(lane);
#if PF_USE_TMA
    u32 w_bytes = (K2 == 0u) ? (ek << 10u) : (64u * trellis::tile_bytes_b<K2, BOOK>);
    bool aln = ((reinterpret_cast<u64>(get_base()) | u64(get_stride())) & 15ull) == 0ull;
    if (aln && chunks > 0u) {
        bool has_hi = active_ti > 8u;
        cp_h(btab[0], dslot, tid, has_hi ? 8u : active_ti);
        tma_pipe pipe;
        pipe.wt0 = wt0; pipe.wt1 = wt1; pipe.mbar = mbar;
        if (tid == 0u) {
            const u8* b0 = get_base();
            u32 st = get_stride();
            pipe.start(wt0, wt1, mbar, get_pol, true, b0, w_bytes, chunks > 1u ? (b0 + st) : nullptr, w_bytes);
        }
        matmul::cp_wait0();
        prim::block_sync();
        if (has_hi) {
            u32 hi_ti = active_ti - 8u;
            for (u32 c = 0u; c < chunks; c++) {
                u32 cur = c & 1u;
                bool more = c + 1u < chunks;
                cp_h(btab[1], dslot + 8u * TILE, tid, hi_ti);
                const u32* w_cur = pipe.wait(cur, (c >> 1u) & 1u);
                u32 fa[4][4];
                blk_dec_half0<K2, BOOK, NT>(w_cur, btab[0], j, lane, wm_pk, fa, acc0, ek);
                matmul::cp_wait0();
                prim::block_sync();
                if (more) {
                    dslot += STRIDE;
                    cp_h(btab[0], dslot, tid, 8u);
                    if (c + 2u < chunks && tid == 0u) {
                        pipe.refill(cur, get_base() + u64(c + 2u) * get_stride(), w_bytes, get_pol());
                    }
                }
                blk_mma_half1<NT, SINGLE>(fa, btab[1], lane, hi_ti, acc0);
                if (more) {
                    matmul::cp_wait0();
                    prim::block_sync();
                }
            }
            prim::block_sync();
            pipe.finish(tid == 0u);
        } else {
            const u8* b0 = get_base();
            u32 st = get_stride();
            tma_single_loop(
                pipe, get_pol, b0, st, w_bytes, chunks, true, tid == 0u,
                [&](u32 nxt, u32 idx) { cp_h(btab[nxt], dslot + u64(idx) * STRIDE, tid, active_ti); },
                [&](const u32* w, u32 cur) {
                    blk_mma_lo<K2, BOOK, NT>(w, btab[cur], j, lane, active_ti, wm_pk, acc0, ek);
                },
                []() { prim::block_sync(); });
        }
        return;
    }
#else
    (void)get_pol;
    (void)mbar;
#endif
    down_half_ld<K2, BOOK, NT, STRIDE>(
        get_base(), get_stride(), dslot, chunks, tid, j, lane, active_ti, wm_pk,
        btab, wt0, wt1, acc0, ld_w, cp_h, ek);
}

}  // namespace pf_s8

#endif
