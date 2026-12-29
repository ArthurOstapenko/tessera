#pragma once
// Shared SMEM loads and 1D TMA helpers for prefill MoE.
#if defined(TESSERA_CUDA)

namespace pf_tma {

using namespace tessera;

static __device__ __forceinline__ u32 smem_addr(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

template <u32 OFF = 0u>
static __device__ __forceinline__ u32 lds_u32(u32 a) {
    u32 v;
    if constexpr (OFF == 0u) asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    else asm("ld.shared.u32 %0, [%1 + %2];" : "=r"(v) : "r"(a), "n"(OFF));
    return v;
}

template <u32 OFF = 0u>
static __device__ __forceinline__ uint2 lds_v2_u32(u32 a) {
    uint2 v;
    if constexpr (OFF == 0u) {
        asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    } else {
        asm("ld.shared.v2.u32 {%0,%1}, [%2 + %3];" : "=r"(v.x), "=r"(v.y) : "r"(a), "n"(OFF));
    }
    return v;
}

template <u32 OFF = 0u>
static __device__ __forceinline__ float2 lds_v2_f32(u32 a) {
    float2 v;
    if constexpr (OFF == 0u) {
        asm("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a));
    } else {
        asm("ld.shared.v2.f32 {%0,%1}, [%2 + %3];" : "=f"(v.x), "=f"(v.y) : "r"(a), "n"(OFF));
    }
    return v;
}

#if defined(PF_W_TMA) && PF_W_TMA != 0 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PF_USE_TMA 1
static __device__ __forceinline__ void mbar_init(u64* bar, u32 n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :: "r"(smem_addr(bar)), "r"(n) : "memory");
}
static __device__ __forceinline__ void tma_init2(u64* mbar) {
    mbar_init(&mbar[0], 1u);
    mbar_init(&mbar[1], 1u);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
static __device__ __forceinline__ void tma_inval2(u64* mbar) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(smem_addr(&mbar[0])) : "memory");
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(smem_addr(&mbar[1])) : "memory");
}
static __device__ __forceinline__ void mbar_wait(u64* bar, u32 phase) {
    asm volatile(
        "{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680; @!p bra W;}\n"
        :: "r"(smem_addr(bar)), "r"(phase) : "memory");
}
static __device__ __forceinline__ void tma_issue(
    void* smem, const void* gmem, u32 bytes, u64* bar, u64 pol) {
    u32 ba = smem_addr(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(ba), "r"(bytes) : "memory");
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1], %2, [%3], %4;\n"
        :: "r"(smem_addr(smem)), "l"(gmem), "r"(bytes), "r"(ba), "l"(pol)
        : "memory");
}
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
    u64 pol;
    u32 ph;
    __device__ __forceinline__ void start(
        u32* w0, u32* w1, u64* mb, u64 p, bool lead,
        const u8* s0, u32 b0, const u8* s1, u32 b1) {
        wt0 = w0; wt1 = w1; mbar = mb; pol = p; ph = 0u;
        if (lead) {
            tma_init2(mb);
            tma_issue(w0, s0, b0, &mb[0], p);
            if (s1) tma_issue(w1, s1, b1, &mb[1], p);
        }
    }
    __device__ __forceinline__ u32* wait(u32 slot) {
        mbar_wait(mbar + slot, (ph >> slot) & 1u);
        ph ^= (1u << slot);
        return slot ? wt1 : wt0;
    }
    __device__ __forceinline__ void refill(u32 slot, bool lead, const u8* src, u32 bytes) {
        if (lead) tma_issue(slot ? wt1 : wt0, src, bytes, mbar + slot, pol);
    }
    __device__ __forceinline__ void finish(bool lead) {
        if (lead) tma_inval2(mbar);
    }
};
template <class StageNext, class RunMma, class EndSync>
static __device__ __forceinline__ void tma_single_loop(
    tma_pipe& pipe, const u8* base, u64 stride, u32 bytes, u32 n, bool active, bool lead,
    StageNext stage_next, RunMma run_mma, EndSync end_sync) {
    for (u32 c = 0u; c < n; c++) {
        u32 cur = c & 1u, nxt = cur ^ 1u;
        bool more = c + 1u < n;
        if (more) stage_next(nxt, c + 1u);
        if (active) run_mma(pipe.wait(cur), cur);
        if (more) {
            matmul::cp_wait0();
            prim::block_sync();
            if (c + 2u < n) pipe.refill(cur, active && lead, base + u64(c + 2u) * stride, bytes);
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
template <class StageNext, class Run0, class Run1>
static __device__ __forceinline__ void tma_pair_loop(
    tma_pipe& pipe, const u8* base0, const u8* base1, u64 stride0, u64 stride1,
    u32 bytes0, u32 bytes1, u32 n, bool lead, StageNext stage_next, Run0 run0, Run1 run1) {
    for (u32 c = 0u; c < n; c++) {
        u32 cur = c & 1u, nxt = cur ^ 1u;
        bool more = c + 1u < n;
        if (more) stage_next(nxt, c + 1u);
        run0(pipe.wait(0u), cur);
        if (more) {
            prim::block_sync();
            pipe.refill(0u, lead, base0 + u64(c + 1u) * stride0, bytes0);
        }
        run1(pipe.wait(1u), cur);
        if (more) {
            matmul::cp_wait0();
            prim::block_sync();
            pipe.refill(1u, lead, base1 + u64(c + 1u) * stride1, bytes1);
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
