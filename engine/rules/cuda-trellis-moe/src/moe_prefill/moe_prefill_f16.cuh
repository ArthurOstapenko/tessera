#pragma once
// Blackwell 1D TMA double-buffered loops for non-MX8 prefill MoE.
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
    pf_run_mma<K2, BOOK, CHECK_ACTIVE>(wt, c.btab[0], c.j, c.lane, c.active_ti, wm, acc);
    prim::block_sync();
}

template <u32 K2, u32 BOOK, bool CHECK_ACTIVE>
static __device__ __forceinline__ void single_tma_loop(
    const tma_ctx& c, const u8* base, u64 stride, const u32* x0, u64 x_step, u32 nblk,
    const trellis::word_map& wm, float acc[PF_NT][4]) {
    if (nblk == 0u) return;
    constexpr u32 W_BYTES = 64u * trellis::tile_bytes_b<K2, BOOK>;
    u32 b_bytes = c.active_ti * 2048u;
    if (((reinterpret_cast<u64>(base) | reinterpret_cast<u64>(x0) | stride) & 15ull) != 0ull) {
        for (u32 blk = 0u; blk < nblk; blk++) {
            unaligned_step<K2, BOOK, CHECK_ACTIVE>(
                c, base + u64(blk) * stride, x0 + u64(blk) * x_step, c.wt0, wm, acc);
        }
        return;
    }
    if constexpr (!CHECK_ACTIVE) {
        if (c.active_ti < PF_NT) {
            for (u32 i = c.active_ti * 128u + c.tid; i < PF_NT * 128u; i += 256u) {
                reinterpret_cast<uint4*>(c.btab[0])[i] = make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4*>(c.btab[1])[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    if (c.tid == 0u) {
        pf_tma::tma_init2(c.mbar);
        pf_tma::tma_issue_wb(c.wt0, base, W_BYTES, c.wpol, c.btab[0], x0, b_bytes, &c.mbar[0]);
        if (nblk > 1u) {
            pf_tma::tma_issue_wb(c.wt1, base + stride, W_BYTES, c.wpol, c.btab[1], x0 + x_step, b_bytes, &c.mbar[1]);
        }
    }
    tma_scope guard{c.tid, c.mbar};
    prim::block_sync();
    for (u32 blk = 0u; blk < nblk; blk++) {
        u32 cur = blk & 1u;
        pf_tma::mbar_wait(&c.mbar[cur], (blk >> 1u) & 1u);
        pf_run_mma<K2, BOOK, CHECK_ACTIVE>(cur ? c.wt1 : c.wt0, c.btab[cur], c.j, c.lane, c.active_ti, wm, acc);
        if (blk + 1u < nblk) {
            prim::block_sync();
            if (blk + 2u < nblk && c.tid == 0u) {
                pf_tma::tma_issue_wb(cur ? c.wt1 : c.wt0, base + u64(blk + 2u) * stride, W_BYTES, c.wpol,
                                     c.btab[cur], x0 + u64(blk + 2u) * x_step, b_bytes, &c.mbar[cur]);
            }
        }
    }
}

template <u32 K2A, u32 K2B, u32 BOOK, bool SHARED_X>
static __device__ __forceinline__ void dual_tma_loop(
    const tma_ctx& c, const u8* a_base, const u8* b_base, u64 a_stride, u64 b_stride,
    const u32* x0, u32 nblk, const trellis::word_map& wma, const trellis::word_map& wmb,
    float acc_a[PF_NT][4], float acc_b[PF_NT][4]) {
    if (nblk == 0u) return;
    constexpr u32 A_BYTES = 64u * trellis::tile_bytes_b<K2A, BOOK>;
    constexpr u32 B_BYTES = 64u * trellis::tile_bytes_b<K2B, BOOK>;
    u32 b_bytes = c.active_ti * 2048u;
    if (((reinterpret_cast<u64>(a_base) | reinterpret_cast<u64>(b_base) |
          reinterpret_cast<u64>(x0) | a_stride | b_stride) & 15ull) != 0ull) {
        for (u32 blk = 0u; blk < nblk; blk++) {
            const u32* xa = x0 + u64(blk) * (SHARED_X ? 1ull : 2ull) * PF_STRIDE;
            unaligned_step<K2A, BOOK>(c, a_base + u64(blk) * a_stride, xa, c.wt0, wma, acc_a);
            unaligned_step<K2B, BOOK, true, !SHARED_X>(c, b_base + u64(blk) * b_stride, xa + PF_STRIDE, c.wt1, wmb, acc_b);
        }
        return;
    }
    if (c.tid == 0u) {
        pf_tma::tma_init2(c.mbar);
        pf_tma::tma_issue_wb(c.wt0, a_base, A_BYTES, c.wpol, c.btab[0], x0, b_bytes, &c.mbar[0]);
        if constexpr (SHARED_X) pf_tma::tma_issue(c.wt1, b_base, B_BYTES, &c.mbar[1], c.wpol);
        else pf_tma::tma_issue_wb(c.wt1, b_base, B_BYTES, c.wpol, c.btab[1], x0 + PF_STRIDE, b_bytes, &c.mbar[1]);
    }
    tma_scope guard{c.tid, c.mbar};
    prim::block_sync();
    for (u32 blk = 0u; blk < nblk; blk++) {
        u32 cur = SHARED_X ? (blk & 1u) : 0u, nxt = SHARED_X ? (cur ^ 1u) : 0u;
        bool more = blk + 1u < nblk;
        pf_tma::mbar_wait(&c.mbar[0], blk & 1u);
        pf_run_mma<K2A, BOOK>(c.wt0, c.btab[cur], c.j, c.lane, c.active_ti, wma, acc_a);
        if (more) {
            prim::block_sync();
            a_base += a_stride;
            if (c.tid == 0u) {
                const u32* nx = x0 + u64(blk + 1u) * (SHARED_X ? 1ull : 2ull) * PF_STRIDE;
                pf_tma::tma_issue_wb(c.wt0, a_base, A_BYTES, c.wpol, c.btab[nxt], nx, b_bytes, &c.mbar[0]);
            }
        }
        pf_tma::mbar_wait(&c.mbar[1], blk & 1u);
        pf_run_mma<K2B, BOOK>(c.wt1, c.btab[SHARED_X ? cur : 1u], c.j, c.lane, c.active_ti, wmb, acc_b);
        if (more) {
            prim::block_sync();
            b_base += b_stride;
            if (c.tid == 0u) {
                if constexpr (SHARED_X) pf_tma::tma_issue(c.wt1, b_base, B_BYTES, &c.mbar[1], c.wpol);
                else pf_tma::tma_issue_wb(c.wt1, b_base, B_BYTES, c.wpol, c.btab[1],
                                          x0 + (u64(blk + 1u) * 2ull + 1ull) * PF_STRIDE, b_bytes, &c.mbar[1]);
            }
        }
    }
}

template <u32 K2, u32 UK2, u32 BOOK>
static __device__ __forceinline__ void fc1_tma_loop(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, const u32* xslot, u32 nblk,
    u32 tid, u32 j, u32 lane, u32 active_ti, const trellis::word_map& wm,
    const trellis::word_map& wmu, u64 wpol, u64* mbar, u32 btab[2][PF_STRIDE],
    u32* wt0, u32* wt1, float ag[PF_NT][4], float au[PF_NT][4]) {
    tma_ctx c{tid, j, lane, active_ti, wpol, mbar, btab, wt0, wt1};
    dual_tma_loop<K2, UK2, BOOK, false>(c, g_base, u_base, u64(g_stride), u64(u_stride), xslot, nblk, wm, wmu, ag, au);
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void half_tma_loop(
    const u8* base, u64 stride, const u32* xslot, u32 slot_id, u32 nblk,
    u32 tid, u32 j, u32 lane, u32 active_ti, const trellis::word_map& wm, u64 wpol, u64* mbar,
    u32 btab[2][PF_STRIDE], u32* wt0, u32* wt1, float acc[PF_NT][4]) {
    tma_ctx c{tid, j, lane, active_ti, wpol, mbar, btab, wt0, wt1};
    single_tma_loop<K2, BOOK, false>(c, base, stride, xslot + u64(slot_id) * PF_STRIDE, 2ull * PF_STRIDE, nblk, wm, acc);
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void down_tma_loop(
    const u8* base0, u64 stride, u64 ob_step, const u32* dslot, u32 chunks, bool two,
    u32 tid, u32 j, u32 lane, u32 active_ti, const trellis::word_map& wm, u64 wpol, u64* mbar,
    u32 btab[2][PF_STRIDE], u32* wt0, u32* wt1, float acc0[PF_NT][4], float acc1[PF_NT][4]) {
    tma_ctx c{tid, j, lane, active_ti, wpol, mbar, btab, wt0, wt1};
    if (!two) {
        single_tma_loop<K2, BOOK, true>(c, base0, stride, dslot, PF_STRIDE, chunks, wm, acc0);
        return;
    }
    dual_tma_loop<K2, K2, BOOK, true>(c, base0, base0 + ob_step, stride, stride, dslot, chunks, wm, wm, acc0, acc1);
}
#endif

}  // namespace pf_f16

#endif  // TESSERA_CUDA && __CUDA_ARCH__ >= 1200
