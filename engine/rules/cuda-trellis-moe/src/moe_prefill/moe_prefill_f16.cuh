#pragma once
// Blackwell 1D TMA and interleaved MMA for non-MX8 prefill MoE.
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

namespace pf_f16 {

using namespace tessera;

#if PF_USE_TMA
struct tma_ctx {
    u32 tid, j, lane, active_ti;
    u64 wpol;
    u64* mbar;
    u32 (*btab)[PF_STRIDE];
    u32* wt0;
    u32* wt1;
};

struct tma_scope {
    u32 tid;
    u64* mbar;
    __device__ __forceinline__ ~tma_scope() {
        prim::block_sync();
        if (tid == 0u) pf_tma::tma_inval2(mbar);
    }
};

template <u32 K, u32 S>
static __device__ __forceinline__ u32 wide_st(u32 hi, u32 lo) {
    if constexpr (K * S <= 32u) return trellis::word_at<16u>(hi, lo, K * S);
    else return (lo >> (48u - K * S)) & 0xFFFFu;
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_hilo(
    u32 a, u32 b, u32 c, u32 sh, u32& hi, u32& lo) {
    if constexpr (K2 > 8u && BOOK == trellis::BOOK_MUL1_F16) {
        hi = trellis::shf_l(b, a, sh);
        lo = trellis::shf_l(c, b, sh);
    } else if constexpr (K2 == 8u) {
        (void)c; (void)sh;
        hi = trellis::shf_l(b, a, 20u);
        lo = b;
    } else if constexpr (trellis::e4m3_pair(BOOK) || BOOK == trellis::BOOK_PMUL1X_F16) {
        hi = trellis::shf_l(b, a, sh);
        lo = (K2 == 9u) ? trellis::shf_l(c, b, sh) : (b << sh);
    } else {
        hi = trellis::shf_l(b, a, sh);
        lo = b << sh;
    }
}

template <u32 K2, u32 BOOK, u32 P>
static __device__ __forceinline__ u32 dec_part(u32 hi, u32 lo) {
    if constexpr (K2 > 8u && BOOK == trellis::BOOK_MUL1_F16) {
        constexpr u32 K = K2 / 2u, S0 = 2u * P;
        return trellis::decode_pair<BOOK>(wide_st<K, S0>(hi, lo), wide_st<K, S0 + 1u>(hi, lo));
    } else if constexpr (trellis::e4m3_pair(BOOK) || BOOK == trellis::BOOK_PMUL1X_F16) {
        u32 w;
        if constexpr (K2 == 8u) {
            w = (P == 0u) ? (hi >> 12u)
                : (P == 1u) ? ((hi >> 4u) & 0xFFFFFu)
                : (P == 2u) ? ((lo >> 8u) & 0xFFFFFu)
                            : (lo & 0xFFFFFu);
        } else {
            w = trellis::word_at<12u>(hi, lo, P * K2);
        }
        return trellis::decode_pair_state<BOOK>(w);
    } else if constexpr (K2 == 8u) {
        if constexpr (P == 0u) {
            return trellis::decode_pair<BOOK, false>(hi >> 16u, (hi >> 12u) & 0xFFFFu);
        } else if constexpr (P == 1u) {
            return trellis::decode_pair<BOOK, false>(trellis::prmt(hi, 0u, 0x4421u), lo >> 16u);
        } else if constexpr (P == 2u) {
            return trellis::decode_pair<BOOK, false>(
                (lo >> 12u) & 0xFFFFu, trellis::prmt(lo, 0u, 0x4421u));
        } else {
            return trellis::decode_pair<BOOK, false>((lo >> 4u) & 0xFFFFu, lo & 0xFFFFu);
        }
    } else {
        constexpr u32 K = K2 / 2u, S0 = 2u * P;
        return trellis::decode_pair<BOOK, false>(
            trellis::word_at<16u>(hi, lo, K * S0),
            trellis::word_at<16u>(hi, lo, K * (S0 + 1u)));
    }
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_quad(u32 hi, u32 lo, u32 fa[4]) {
    fa[0] = dec_part<K2, BOOK, 0u>(hi, lo);
    fa[2] = dec_part<K2, BOOK, 1u>(hi, lo);
    fa[1] = dec_part<K2, BOOK, 2u>(hi, lo);
    fa[3] = dec_part<K2, BOOK, 3u>(hi, lo);
}

template <u32 K2, u32 OFF>
static __device__ __forceinline__ void ld_w3(
    u32 wa0, u32 wa1, u32 wa2, u32& a, u32& b, u32& c) {
    a = pf_tma::lds_u32<OFF>(wa0);
    b = pf_tma::lds_u32<OFF>(wa1);
    c = (K2 > 8u) ? pf_tma::lds_u32<OFF>(wa2) : 0u;
}

template <u32 OFF>
static __device__ __forceinline__ void mma_tile(u32 ba, const u32 fa[4], float acc[4]) {
    uint2 b2 = pf_tma::lds_v2_u32<OFF>(ba);
    u32 fb[2] = {b2.x, b2.y};
    trellis::mma_m16n8k16(acc, fa, fb);
}

template <u32 K2, u32 BOOK, u32 NT, u32 U0, u32 DU, u32 U_CNT>
static __device__ __forceinline__ void step_interleaved(
    u32 wa0, u32 wa1, u32 wa2, u32 ba, u32 sh, u32 fa[4], float (*acc)[4]) {
    constexpr u32 U_BYTES = 128u * K2, BO = (U0 + DU) * 256u;
    constexpr bool NEXT = (DU + 1u < U_CNT);
    u32 a = 0u, b = 0u, c = 0u, hi = 0u, lo = 0u, fn[4] = {};
    mma_tile<0u * 2048u + BO>(ba, fa, acc[0]);
    if constexpr (NEXT) ld_w3<K2, (DU + 1u) * U_BYTES>(wa0, wa1, wa2, a, b, c);
    mma_tile<1u * 2048u + BO>(ba, fa, acc[1]);
    if constexpr (NEXT) dec_hilo<K2, BOOK>(a, b, c, sh, hi, lo);
    if constexpr (NT == 4u) {
        if constexpr (NEXT) {
            fn[0] = dec_part<K2, BOOK, 0u>(hi, lo);
            fn[2] = dec_part<K2, BOOK, 1u>(hi, lo);
        }
        mma_tile<2u * 2048u + BO>(ba, fa, acc[2]);
        if constexpr (NEXT) {
            fn[1] = dec_part<K2, BOOK, 2u>(hi, lo);
            fn[3] = dec_part<K2, BOOK, 3u>(hi, lo);
        }
        mma_tile<3u * 2048u + BO>(ba, fa, acc[3]);
    } else {
        mma_tile<2u * 2048u + BO>(ba, fa, acc[2]);
        if constexpr (NEXT) fn[0] = dec_part<K2, BOOK, 0u>(hi, lo);
        mma_tile<3u * 2048u + BO>(ba, fa, acc[3]);
        if constexpr (NEXT) fn[2] = dec_part<K2, BOOK, 1u>(hi, lo);
        mma_tile<4u * 2048u + BO>(ba, fa, acc[4]);
        if constexpr (NEXT) fn[1] = dec_part<K2, BOOK, 2u>(hi, lo);
        mma_tile<5u * 2048u + BO>(ba, fa, acc[5]);
        if constexpr (NEXT) fn[3] = dec_part<K2, BOOK, 3u>(hi, lo);
        mma_tile<6u * 2048u + BO>(ba, fa, acc[6]);
        mma_tile<7u * 2048u + BO>(ba, fa, acc[7]);
    }
    if constexpr (NEXT) { fa[0] = fn[0]; fa[1] = fn[1]; fa[2] = fn[2]; fa[3] = fn[3]; }
}

template <u32 K2, u32 BOOK, u32 NT, u32 U0, u32 DU, u32 U_CNT>
static __device__ __forceinline__ void run_steps(
    u32 wa0, u32 wa1, u32 wa2, u32 ba, u32 sh, u32 fa[4], float (*acc)[4]) {
    step_interleaved<K2, BOOK, NT, U0, DU, U_CNT>(wa0, wa1, wa2, ba, sh, fa, acc);
    if constexpr (DU + 1u < U_CNT) run_steps<K2, BOOK, NT, U0, DU + 1u, U_CNT>(wa0, wa1, wa2, ba, sh, fa, acc);
}

template <u32 NT, u32 TI, u32 LIM>
static __device__ __forceinline__ void mma_tail_ti(
    u32 ba, const u32 fa[4], u32 active_ti, float (*acc)[4]) {
    if (TI < active_ti) {
        mma_tile<TI * 2048u>(ba, fa, acc[TI]);
        if constexpr (TI + 1u < LIM) mma_tail_ti<NT, TI + 1u, LIM>(ba, fa, active_ti, acc);
    }
}

template <u32 K2, u32 BOOK, u32 NT, u32 U0, u32 U_CNT, bool FULL2>
static __device__ __forceinline__ void run_tail(
    u32 wa0, u32 wa1, u32 wa2, u32 ba, u32 sh, u32 active_ti, float (*acc)[4]) {
    constexpr u32 U_BYTES = 128u * K2, LIM = (NT > 1u) ? (NT - 1u) : 1u;
    ba += U0 * 256u;
#pragma unroll 1
    for (u32 du = 0u; du < U_CNT; du++) {
        u32 a, b, c, hi, lo, fa[4];
        ld_w3<K2, 0u>(wa0, wa1, wa2, a, b, c);
        dec_hilo<K2, BOOK>(a, b, c, sh, hi, lo);
        dec_quad<K2, BOOK>(hi, lo, fa);
        if constexpr (FULL2) {
            mma_tile<0u>(ba, fa, acc[0]);
            mma_tile<2048u>(ba, fa, acc[1]);
        } else {
            mma_tail_ti<NT, 0u, LIM>(ba, fa, active_ti, acc);
        }
        wa0 += U_BYTES; wa1 += U_BYTES;
        if constexpr (K2 > 8u) wa2 += U_BYTES;
        ba += 256u;
    }
}

template <u32 K2, u32 BOOK, bool ACTIVE2, u32 U0, u32 DU, u32 U_CNT>
static __device__ __forceinline__ void step_nt2(
    u32 wa0, u32 wa1, u32 wa2, u32 ba, u32 sh, u32 fa[4], float (*acc)[4]) {
    constexpr u32 U_BYTES = 128u * K2, BO = (U0 + DU) * 256u;
    constexpr bool NEXT = (DU + 1u < U_CNT);
    u32 a = 0u, b = 0u, c = 0u, hi = 0u, lo = 0u;
    if constexpr (NEXT) ld_w3<K2, (DU + 1u) * U_BYTES>(wa0, wa1, wa2, a, b, c);
    mma_tile<0u * 2048u + BO>(ba, fa, acc[0]);
    if constexpr (ACTIVE2) {
        if constexpr (NEXT) dec_hilo<K2, BOOK>(a, b, c, sh, hi, lo);
        mma_tile<1u * 2048u + BO>(ba, fa, acc[1]);
        if constexpr (NEXT) dec_quad<K2, BOOK>(hi, lo, fa);
    } else if constexpr (NEXT) {
        dec_hilo<K2, BOOK>(a, b, c, sh, hi, lo);
        dec_quad<K2, BOOK>(hi, lo, fa);
    }
}

template <u32 K2, u32 BOOK, bool ACTIVE2, u32 U0, u32 DU, u32 U_CNT>
static __device__ __forceinline__ void run_nt2(
    u32 wa0, u32 wa1, u32 wa2, u32 ba, u32 sh, u32 fa[4], float (*acc)[4]) {
    step_nt2<K2, BOOK, ACTIVE2, U0, DU, U_CNT>(wa0, wa1, wa2, ba, sh, fa, acc);
    if constexpr (DU + 1u < U_CNT) run_nt2<K2, BOOK, ACTIVE2, U0, DU + 1u, U_CNT>(wa0, wa1, wa2, ba, sh, fa, acc);
}

// Overlaps trellis decode with FP16 MMA using 32-bit SMEM addrs.
template <u32 K2, u32 BOOK, bool CHECK_ACTIVE = true, u32 U0 = 0u, u32 U_CNT = 8u, u32 NT = PF_NT>
static __device__ __forceinline__ void blk_mma_f16(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, u32 active_ti,
    const trellis::word_map& wm, float (*acc)[4]) {
    constexpr u32 TW = 4u * K2, T_BYTES = TW * 4u;
    u32 wbase = pf_tma::smem_addr(wtiles) + j * T_BYTES;
    u32 i0 = (K2 == 8u) ? ((lane + 31u) & 31u) : wm.i0;
    u32 i1 = (K2 == 8u) ? lane : wm.i1;
    u32 sh = (K2 == 8u) ? 20u : wm.sh;
    if constexpr (K2 == 8u) (void)wm;
    u32 wa0 = wbase + (i0 << 2u), wa1 = wbase + (i1 << 2u), wa2 = 0u;
    if constexpr (K2 > 8u) {
        u32 i2 = (i1 + 1u == TW) ? 0u : (i1 + 1u);
        wa2 = wbase + (i2 << 2u);
    }
    u32 ba = pf_tma::smem_addr(btab) + (lane << 3u);
    if constexpr (NT == 2u) {
        u32 a, b, c, hi, lo, fa[4];
        ld_w3<K2, 0u>(wa0, wa1, wa2, a, b, c);
        dec_hilo<K2, BOOK>(a, b, c, sh, hi, lo);
        dec_quad<K2, BOOK>(hi, lo, fa);
        if constexpr (CHECK_ACTIVE) {
            if (active_ti < 2u) {
                run_nt2<K2, BOOK, false, U0, 0u, U_CNT>(wa0, wa1, wa2, ba, sh, fa, acc);
                return;
            }
        }
        run_nt2<K2, BOOK, true, U0, 0u, U_CNT>(wa0, wa1, wa2, ba, sh, fa, acc);
        return;
    }
    if constexpr (CHECK_ACTIVE) {
        if (active_ti < NT) {
            run_tail<K2, BOOK, NT, U0, U_CNT, false>(wa0, wa1, wa2, ba, sh, active_ti, acc);
            return;
        }
    }
    if constexpr (NT == 8u || NT == 4u) {
        u32 a, b, c, hi, lo, fa[4];
        ld_w3<K2, 0u>(wa0, wa1, wa2, a, b, c);
        dec_hilo<K2, BOOK>(a, b, c, sh, hi, lo);
        dec_quad<K2, BOOK>(hi, lo, fa);
        run_steps<K2, BOOK, NT, U0, 0u, U_CNT>(wa0, wa1, wa2, ba, sh, fa, acc);
    } else {
        run_tail<K2, BOOK, NT, U0, U_CNT, true>(wa0, wa1, wa2, ba, sh, NT, acc);
    }
}

static __device__ __forceinline__ void zero_btab_tail(const tma_ctx& c) {
    if (c.active_ti >= PF_NT) return;
    for (u32 i = c.active_ti * 128u + c.tid; i < PF_NT * 128u; i += 256u) {
        reinterpret_cast<uint4*>(c.btab[0])[i] = make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(c.btab[1])[i] = make_uint4(0u, 0u, 0u, 0u);
    }
}

template <u32 K2, u32 BOOK, bool CHECK_ACTIVE = true, bool LOAD_X = true>
static __device__ __forceinline__ void unaligned_step(
    const tma_ctx& c, const u8* w_ptr, const u32* x_ptr, u32* wt,
    const trellis::word_map& wm, float acc[PF_NT][4]) {
    constexpr u32 WORDS = 16u * trellis::tile_bytes_b<K2, BOOK>;
    for (u32 i = c.tid; i < WORDS; i += 256u) wt[i] = trellis::ld_nc_u32(w_ptr + (i << 2u));
    if constexpr (LOAD_X) {
        pf_cp_btab<CHECK_ACTIVE>(c.btab[0], x_ptr, c.tid, c.active_ti);
        matmul::cp_wait0();
    } else {
        (void)x_ptr;
    }
    prim::block_sync();
    blk_mma_f16<K2, BOOK, CHECK_ACTIVE>(wt, c.btab[0], c.j, c.lane, c.active_ti, wm, acc);
    prim::block_sync();
}

template <u32 K2A, u32 K2B, u32 BOOK, bool SHARED_X, bool HALF_W>
static __device__ __forceinline__ void unaligned_dual(
    const tma_ctx& c, const u8* a_base, const u8* b_base, u64 a_stride, u64 b_stride,
    const u32* x0, u32 nblk, const trellis::word_map& wma, const trellis::word_map& wmb,
    float acc_a[PF_NT][4], float acc_b[PF_NT][4]) {
    u32* wb = HALF_W ? c.wt0 : c.wt1;
    for (u32 blk = 0u; blk < nblk; blk++) {
        const u32* xa = x0 + u64(blk) * (SHARED_X ? 1ull : 2ull) * PF_STRIDE;
        unaligned_step<K2A, BOOK>(c, a_base + u64(blk) * a_stride, xa, c.wt0, wma, acc_a);
        unaligned_step<K2B, BOOK, true, !SHARED_X>(
            c, b_base + u64(blk) * b_stride, xa + PF_STRIDE, wb, wmb, acc_b);
    }
}

template <u32 K2, u32 BOOK, bool CHECK_ACTIVE, bool HALF_W>
static __device__ __forceinline__ void single_tma_loop(
    const tma_ctx& c, const u8* base, u64 stride, const u32* x0, u64 x_step, u32 nblk,
    const trellis::word_map& wm, float acc[PF_NT][4]) {
    if (nblk == 0u) return;
    constexpr u32 W_BYTES = (HALF_W ? 32u : 64u) * trellis::tile_bytes_b<K2, BOOK>;
    u32 b_bytes = c.active_ti * 2048u;
    if (((reinterpret_cast<u64>(base) | reinterpret_cast<u64>(x0) | stride) & 15ull) != 0ull) {
        for (u32 blk = 0u; blk < nblk; blk++) {
            unaligned_step<K2, BOOK, CHECK_ACTIVE>(
                c, base + u64(blk) * stride, x0 + u64(blk) * x_step, c.wt0, wm, acc);
        }
        return;
    }
    if constexpr (!CHECK_ACTIVE) zero_btab_tail(c);
    if (c.tid == 0u) {
        pf_tma::tma_init2(c.mbar);
        pf_tma::tma_issue_wb(c.wt0, base, W_BYTES, c.wpol, c.btab[0], x0, b_bytes, &c.mbar[0]);
        if constexpr (HALF_W) {
            pf_tma::tma_issue(c.wt1, base + W_BYTES, W_BYTES, &c.mbar[1], c.wpol);
        } else if (nblk > 1u) {
            pf_tma::tma_issue_wb(c.wt1, base + stride, W_BYTES, c.wpol, c.btab[1], x0 + x_step, b_bytes, &c.mbar[1]);
        }
    }
    tma_scope guard{c.tid, c.mbar};
    prim::block_sync();
    for (u32 blk = 0u; blk < nblk; blk++) {
        u32 cur = blk & 1u, nxt = cur ^ 1u;
        bool more = blk + 1u < nblk;
        if constexpr (HALF_W) {
            pf_tma::mbar_wait(&c.mbar[0], cur);
            blk_mma_f16<K2, BOOK, CHECK_ACTIVE, 0u, 4u>(c.wt0, c.btab[cur], c.j, c.lane, c.active_ti, wm, acc);
            if (more) {
                prim::block_sync();
                base += stride;
                if (c.tid == 0u) pf_tma::tma_issue_wb(c.wt0, base, W_BYTES, c.wpol, c.btab[nxt], x0 + u64(blk + 1u) * x_step, b_bytes, &c.mbar[0]);
            }
            pf_tma::mbar_wait(&c.mbar[1], cur);
            blk_mma_f16<K2, BOOK, CHECK_ACTIVE, 4u, 4u>(c.wt1, c.btab[cur], c.j, c.lane, c.active_ti, wm, acc);
            if (more) {
                prim::block_sync();
                if (c.tid == 0u) pf_tma::tma_issue(c.wt1, base + W_BYTES, W_BYTES, &c.mbar[1], c.wpol);
            }
        } else {
            pf_tma::mbar_wait(&c.mbar[cur], (blk >> 1u) & 1u);
            blk_mma_f16<K2, BOOK, CHECK_ACTIVE>(cur ? c.wt1 : c.wt0, c.btab[cur], c.j, c.lane, c.active_ti, wm, acc);
            if (more) {
                prim::block_sync();
                if (blk + 2u < nblk && c.tid == 0u) {
                    pf_tma::tma_issue_wb(cur ? c.wt1 : c.wt0, base + u64(blk + 2u) * stride, W_BYTES, c.wpol,
                                         c.btab[cur], x0 + u64(blk + 2u) * x_step, b_bytes, &c.mbar[cur]);
                }
            }
        }
    }
}

template <bool SHARED_X>
static __device__ __forceinline__ void issue_a(
    const tma_ctx& c, const u8* src, u32 bytes, const u32* x0, u32 blk, u32 nxt, u32 b_bytes) {
    if (c.tid != 0u) return;
    const u32* nx = x0 + u64(blk) * (SHARED_X ? 1ull : 2ull) * PF_STRIDE;
    pf_tma::tma_issue_wb(c.wt0, src, bytes, c.wpol, c.btab[nxt], nx, b_bytes, &c.mbar[0]);
}

template <bool SHARED_X>
static __device__ __forceinline__ void issue_b(
    const tma_ctx& c, u32* wt, const u8* src, u32 bytes, const u32* x0, u32 blk, u32 b_bytes,
    u64* bar) {
    if (c.tid != 0u) return;
    if constexpr (SHARED_X) pf_tma::tma_issue(wt, src, bytes, bar, c.wpol);
    else pf_tma::tma_issue_wb(wt, src, bytes, c.wpol, c.btab[1],
                              x0 + (u64(blk) * 2ull + 1ull) * PF_STRIDE, b_bytes, bar);
}

template <u32 K2A, u32 K2B, u32 BOOK, bool SHARED_X, bool HALF_W>
static __device__ __forceinline__ void dual_tma_loop(
    const tma_ctx& c, const u8* a_base, const u8* b_base, u64 a_stride, u64 b_stride,
    const u32* x0, u32 nblk, const trellis::word_map& wma, const trellis::word_map& wmb,
    float acc_a[PF_NT][4], float acc_b[PF_NT][4]) {
    if (nblk == 0u) return;
    constexpr u32 A_BYTES = (HALF_W ? 32u : 64u) * trellis::tile_bytes_b<K2A, BOOK>;
    constexpr u32 B_BYTES = (HALF_W ? 32u : 64u) * trellis::tile_bytes_b<K2B, BOOK>;
    u32 b_bytes = c.active_ti * 2048u;
    if (((reinterpret_cast<u64>(a_base) | reinterpret_cast<u64>(b_base) |
          reinterpret_cast<u64>(x0) | a_stride | b_stride) & 15ull) != 0ull) {
        unaligned_dual<K2A, K2B, BOOK, SHARED_X, HALF_W>(
            c, a_base, b_base, a_stride, b_stride, x0, nblk, wma, wmb, acc_a, acc_b);
        return;
    }
    if (c.tid == 0u) pf_tma::tma_init2(c.mbar);
    issue_a<SHARED_X>(c, a_base, A_BYTES, x0, 0u, 0u, b_bytes);
    if constexpr (HALF_W) {
        if (c.tid == 0u) pf_tma::tma_issue(c.wt1, a_base + A_BYTES, A_BYTES, &c.mbar[1], c.wpol);
    } else {
        issue_b<SHARED_X>(c, c.wt1, b_base, B_BYTES, x0, 0u, b_bytes, &c.mbar[1]);
    }
    tma_scope guard{c.tid, c.mbar};
    prim::block_sync();
    for (u32 blk = 0u; blk < nblk; blk++) {
        u32 cur = SHARED_X ? (blk & 1u) : 0u, nxt = SHARED_X ? (cur ^ 1u) : 0u;
        u32 bx = SHARED_X ? cur : 1u;
        bool more = blk + 1u < nblk;
        if constexpr (HALF_W) {
            pf_tma::mbar_wait(&c.mbar[0], 0u);
            blk_mma_f16<K2A, BOOK, true, 0u, 4u>(c.wt0, c.btab[cur], c.j, c.lane, c.active_ti, wma, acc_a);
            prim::block_sync();
            issue_b<SHARED_X>(c, c.wt0, b_base, B_BYTES, x0, blk, b_bytes, &c.mbar[0]);
            pf_tma::mbar_wait(&c.mbar[1], 0u);
            blk_mma_f16<K2A, BOOK, true, 4u, 4u>(c.wt1, c.btab[cur], c.j, c.lane, c.active_ti, wma, acc_a);
            prim::block_sync();
            if (c.tid == 0u) pf_tma::tma_issue(c.wt1, b_base + B_BYTES, B_BYTES, &c.mbar[1], c.wpol);
            pf_tma::mbar_wait(&c.mbar[0], 1u);
            blk_mma_f16<K2B, BOOK, true, 0u, 4u>(c.wt0, c.btab[bx], c.j, c.lane, c.active_ti, wmb, acc_b);
            if (more) {
                prim::block_sync();
                a_base += a_stride;
                issue_a<SHARED_X>(c, a_base, A_BYTES, x0, blk + 1u, nxt, b_bytes);
            }
            pf_tma::mbar_wait(&c.mbar[1], 1u);
            blk_mma_f16<K2B, BOOK, true, 4u, 4u>(c.wt1, c.btab[bx], c.j, c.lane, c.active_ti, wmb, acc_b);
            if (more) {
                prim::block_sync();
                b_base += b_stride;
                if (c.tid == 0u) pf_tma::tma_issue(c.wt1, a_base + A_BYTES, A_BYTES, &c.mbar[1], c.wpol);
            }
        } else {
            pf_tma::mbar_wait(&c.mbar[0], blk & 1u);
            blk_mma_f16<K2A, BOOK>(c.wt0, c.btab[cur], c.j, c.lane, c.active_ti, wma, acc_a);
            if (more) {
                prim::block_sync();
                a_base += a_stride;
                issue_a<SHARED_X>(c, a_base, A_BYTES, x0, blk + 1u, nxt, b_bytes);
            }
            pf_tma::mbar_wait(&c.mbar[1], blk & 1u);
            blk_mma_f16<K2B, BOOK>(c.wt1, c.btab[bx], c.j, c.lane, c.active_ti, wmb, acc_b);
            if (more) {
                prim::block_sync();
                b_base += b_stride;
                issue_b<SHARED_X>(c, c.wt1, b_base, B_BYTES, x0, blk + 1u, b_bytes, &c.mbar[1]);
            }
        }
    }
}

template <u32 K2, u32 UK2, u32 BOOK, bool HALF_W = false>
static __device__ __forceinline__ void fc1_tma_loop(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, const u32* xslot, u32 nblk,
    u32 tid, u32 j, u32 lane, u32 active_ti, const trellis::word_map& wm,
    const trellis::word_map& wmu, u64 wpol, u64* mbar, u32 btab[2][PF_STRIDE],
    u32* wt0, u32* wt1, float ag[PF_NT][4], float au[PF_NT][4]) {
    tma_ctx c{tid, j, lane, active_ti, wpol, mbar, btab, wt0, wt1};
    dual_tma_loop<K2, UK2, BOOK, false, HALF_W>(c, g_base, u_base, u64(g_stride), u64(u_stride), xslot, nblk, wm, wmu, ag, au);
}

template <u32 K2, u32 BOOK, bool HALF_W = false>
static __device__ __forceinline__ void half_tma_loop(
    const u8* base, u64 stride, const u32* xslot, u32 slot_id, u32 nblk,
    u32 tid, u32 j, u32 lane, u32 active_ti, const trellis::word_map& wm, u64 wpol, u64* mbar,
    u32 btab[2][PF_STRIDE], u32* wt0, u32* wt1, float acc[PF_NT][4]) {
    tma_ctx c{tid, j, lane, active_ti, wpol, mbar, btab, wt0, wt1};
    single_tma_loop<K2, BOOK, false, HALF_W>(c, base, stride, xslot + u64(slot_id) * PF_STRIDE, 2ull * PF_STRIDE, nblk, wm, acc);
}

template <u32 K2, u32 BOOK, bool HALF_W = false>
static __device__ __forceinline__ void down_tma_loop(
    const u8* base0, u64 stride, u64 ob_step, const u32* dslot, u32 chunks, bool two,
    u32 tid, u32 j, u32 lane, u32 active_ti, const trellis::word_map& wm, u64 wpol, u64* mbar,
    u32 btab[2][PF_STRIDE], u32* wt0, u32* wt1, float acc0[PF_NT][4], float acc1[PF_NT][4]) {
    tma_ctx c{tid, j, lane, active_ti, wpol, mbar, btab, wt0, wt1};
    if (!two) {
        single_tma_loop<K2, BOOK, true, HALF_W>(c, base0, stride, dslot, PF_STRIDE, chunks, wm, acc0);
        return;
    }
    dual_tma_loop<K2, K2, BOOK, true, HALF_W>(c, base0, base0 + ob_step, stride, stride, dslot, chunks, wm, wm, acc0, acc1);
}
#endif

}  // namespace pf_f16

#endif  // TESSERA_CUDA && __CUDA_ARCH__ >= 1200
