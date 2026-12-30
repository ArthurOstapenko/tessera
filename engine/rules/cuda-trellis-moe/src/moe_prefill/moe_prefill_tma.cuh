#pragma once
// Shared SMEM loads and 1D TMA helpers for prefill MoE.
#if defined(TESSERA_CUDA)

namespace pf_tma {

using namespace tessera;

using matmul::smem_addr;
using matmul::lds_u32;
using matmul::lds_v2_u32;
using matmul::lds_v2_f32;

#if defined(PF_W_TMA) && PF_W_TMA != 0 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PF_USE_TMA 1
using matmul::mbar_init;
using matmul::tma_init2;
using matmul::tma_inval2;
using matmul::mbar_wait;
using matmul::tma_issue;
static __device__ __forceinline__ void tma_issue_wb(
    void* w_smem, const void* w_gmem, u32 w_bytes, u64 w_pol,
    void* b_smem, const void* b_gmem, u32 b_bytes, u64* bar) {
    u32 ba = smem_addr(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(ba), "r"(w_bytes + b_bytes) : "memory");
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1], %2, [%3], %4;\n"
        :: "r"(smem_addr(w_smem)), "l"(w_gmem), "r"(w_bytes), "r"(ba), "l"(w_pol)
        : "memory");
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];\n"
        :: "r"(smem_addr(b_smem)), "l"(b_gmem), "r"(b_bytes), "r"(ba)
        : "memory");
}
struct tma_pipe {
    u32* wt0;
    u32* wt1;
    u64* mbar;
    template <class GetPol>
    __device__ __forceinline__ void start(
        u32* w0, u32* w1, u64* mb, GetPol get_pol, bool lead,
        const u8* s0, u32 b0, const u8* s1, u32 b1) {
        wt0 = w0; wt1 = w1; mbar = mb;
        if (lead) {
            u64 p = get_pol();
            tma_init2(mb);
            tma_issue(w0, s0, b0, &mb[0], p);
            if (s1) tma_issue(w1, s1, b1, &mb[1], p);
        }
    }
    __device__ __forceinline__ u32* wait(u32 slot, u32 phase) const {
        mbar_wait(mbar + slot, phase);
        return slot ? wt1 : wt0;
    }
    __device__ __forceinline__ void refill(u32 slot, const u8* src, u32 bytes, u64 p) const {
        tma_issue(slot ? wt1 : wt0, src, bytes, mbar + slot, p);
    }
    __device__ __forceinline__ void finish(bool lead) const {
        if (lead) tma_inval2(mbar);
    }
};
template <class GetPol, class StageNext, class RunMma, class EndSync>
static __device__ __forceinline__ void tma_single_loop(
    const tma_pipe& pipe, GetPol get_pol, const u8* base, u64 stride, u32 bytes, u32 n,
    bool active, bool lead, StageNext stage_next, RunMma run_mma, EndSync end_sync) {
    for (u32 c = 0u; c < n; c++) {
        u32 cur = c & 1u, nxt = cur ^ 1u;
        bool more = c + 1u < n;
        if (more) stage_next(nxt, c + 1u);
        if (active) run_mma(pipe.wait(cur, (c >> 1u) & 1u), cur);
        if (more) {
            matmul::cp_wait0();
            prim::block_sync();
            if (c + 2u < n && active && lead) {
                pipe.refill(cur, base + u64(c + 2u) * stride, bytes, get_pol());
            }
        }
    }
    end_sync();
    pipe.finish(active && lead);
}
template <class GetPol, class StageNext, class RunMma>
static __device__ __forceinline__ void tma_single_b1_loop(
    u32* wt0, u32* wt1, u64* mbar, GetPol get_pol, const u8* base, u64 stride,
    u32 bytes, u32 n, StageNext stage_next, RunMma run_mma) {
    if (threadIdx.x == 0u) {
        u64 pol = get_pol();
        tma_init2(mbar);
        tma_issue(wt0, base, bytes, &mbar[0], pol);
        if (n > 1u) tma_issue(wt1, base + stride, bytes, &mbar[1], pol);
    }
    matmul::cp_wait0();
    prim::block_sync();
    const u8* w_nxt = base + 2ull * stride;
    for (u32 c = 0u; c < n; c++) {
        u32 cur = c & 1u;
        mbar_wait(mbar + cur, (c >> 1u) & 1u);
        run_mma(cur ? wt1 : wt0);
        if (c + 1u < n) {
            prim::block_sync();
            if (c + 2u < n) {
                if (threadIdx.x == 0u) tma_issue(cur ? wt1 : wt0, w_nxt, bytes, mbar + cur, get_pol());
                w_nxt += stride;
            }
            stage_next();
            matmul::cp_wait0();
            prim::block_sync();
        }
    }
    prim::block_sync();
    if (threadIdx.x == 0u) tma_inval2(mbar);
}
template <class GetPol, class StageNext, class Run0, class Run1>
static __device__ __forceinline__ void tma_pair_loop(
    const tma_pipe& pipe, GetPol get_pol, const u8* base0, const u8* base1,
    u64 stride0, u64 stride1, u32 bytes0, u32 bytes1, u32 n, bool lead,
    StageNext stage_next, Run0 run0, Run1 run1) {
    for (u32 c = 0u; c < n; c++) {
        u32 cur = c & 1u, nxt = cur ^ 1u;
        bool more = c + 1u < n;
        if (more) stage_next(nxt, c + 1u);
        run0(pipe.wait(0u, cur), cur);
        if (more) {
            prim::block_sync();
            if (lead) pipe.refill(0u, base0 + u64(c + 1u) * stride0, bytes0, get_pol());
        }
        run1(pipe.wait(1u, cur), cur);
        if (more) {
            matmul::cp_wait0();
            prim::block_sync();
            if (lead) pipe.refill(1u, base1 + u64(c + 1u) * stride1, bytes1, get_pol());
        }
    }
    prim::block_sync();
    pipe.finish(lead);
}
#else
#define PF_USE_TMA 0
#endif

}  // namespace pf_tma

#endif  // TESSERA_CUDA
