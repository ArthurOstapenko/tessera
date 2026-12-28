// Persistent Blackwell Stream-K MXFP8 128x128 prefill matmul (occ=2).

#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include "mx8_128_ops.cuh"
#include "prefill_util.cuh"

#if defined(TESSERA_CUDA)

using namespace tessera;

#define CMX_SK_THREADS 256
#ifndef CMX_SK_MIN_BLK
#define CMX_SK_MIN_BLK 2
#endif

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

TESSERA_FN u32 sk_smem(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}
TESSERA_FN void sk_mbar_init(u64* bar, u32 n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(sk_smem(bar)), "r"(n));
}
TESSERA_FN void sk_fence_tma_init() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
TESSERA_FN void sk_mbar_expect_tx(u64* bar, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(sk_smem(bar)), "r"(bytes));
}
TESSERA_FN void sk_mbar_wait(u64* bar, u32 phase) {
    asm volatile("{.reg .pred p; CMX_SKW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra CMX_SKW;}\n"
                 :: "r"(sk_smem(bar)), "r"(phase));
}
TESSERA_FN void sk_tma_1d(void* smem, const void* gmem, u32 bytes, u64* bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(sk_smem(smem)), "l"(gmem), "r"(bytes), "r"(sk_smem(bar)));
}
TESSERA_FN float4 sk_ld_cg4(const float* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
TESSERA_FN void sk_st_cg4(float* p, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

union alignas(16) SkSmem {
    struct {
        u32 sx[2][128][16];
        u32 sw[2][128][20];
        u32 sxs[2][128];
        u64 bar[2];
    } k;
    float out[64][132];
    u32 out_u32[128][68];
};

struct SkState {
    const u8* xq;
    const u8* w;
    mma::y_t* out;
    float* part;
    u32* cnt;
    u32 m, n, k, nb, mb, pairs, grid_w, cid, q, rem, it0, it1;
    u32 active, r0, n0, pair0, pair1, local_t, is_partial, c_first, c_last, my_slot, is_last;
};

TESSERA_FN u32 sk_owner(u32 it, u32 q, u32 rem) {
    u32 big_end = rem * (q + 1u);
    if (it < big_end) return it / (q + 1u);
    return rem + (it - big_end) / q;
}

TESSERA_FN void sk_next(SkState& st) {
    if (st.it0 >= st.it1) {
        st.active = 0u;
        return;
    }
    u32 local_t = st.it0 / st.pairs;
    u32 pair0 = st.it0 - local_t * st.pairs;
    u32 tile_end = (local_t + 1u) * st.pairs;
    u32 it_next = (st.it1 < tile_end) ? st.it1 : tile_end;
    u32 pair1 = it_next - local_t * st.pairs;
    st.it0 = it_next;

    u32 bx, by;
    matmul::swizzle(st.nb, st.mb, local_t % st.nb, local_t / st.nb, bx, by);
    st.r0 = by << 7u;
    st.n0 = bx << 7u;
    st.pair0 = pair0;
    st.pair1 = pair1;
    st.local_t = local_t;
    if (pair0 == 0u && pair1 == st.pairs) {
        st.is_partial = 0u;
    } else {
        st.is_partial = 1u;
        st.c_first = sk_owner(local_t * st.pairs, st.q, st.rem);
        st.c_last = sk_owner(tile_end - 1u, st.q, st.rem);
        st.my_slot = (pair0 == 0u) ? (st.grid_w + st.cid) : st.cid;
    }
    st.active = 1u;
}

template <bool LOAD_SXS, bool FULL_N, bool FIRST, bool ODD_S>
TESSERA_FN void sk_issue(
    u32 (*sx_st)[16], u32 (*sw_st)[20], u32* sxs_dst, u64* bar,
    const u8* xq, const u8* w, u32 m, u32 n, u32 k, u32 n0, u32 by0, u32 row_bytes, u32 tid, u32 s) {
    if (tid == 0u) {
        u32 ns = k >> 6u;
        sk_mbar_expect_tx(bar, LOAD_SXS ? 8704u : 8192u);
        sk_tma_1d(&sx_st[0][0], xq + (u64(by0) * ns + s) * 8192ull, 8192u, bar);
        if constexpr (LOAD_SXS) {
            const u32* xs = reinterpret_cast<const u32*>(xq + u64((m + 127u) & ~127u) * k);
            sk_tma_1d(sxs_dst, xs + (u64(by0) * (k >> 7u) + (s >> 1u)) * 128ull, 512u, bar);
        }
    }
    prefill_mx8_cp_carry<FULL_N, FIRST, ODD_S>(sw_st, w, n, k, n0, row_bytes, tid, s);
}

template <bool FULL_N>
TESSERA_FN void sk_k_loop(SkSmem& sm, const volatile SkState& st, float acc[2][8][4]) {
    u32 m = st.m, n = st.n, k = st.k, r0 = st.r0, n0 = st.n0;
    u32 pair0 = st.pair0, pair1 = st.pair1, by0 = r0 >> 7u;
    u32 row_bytes = (k >> 5u) * 33u;
    const u8 *xq = st.xq, *w = st.w;
    PrefillMx8Idx idx = prefill_mx8_make_idx<false>(k);
    if (idx.tid == 0u) {
        sk_mbar_init(&sm.k.bar[0], 1u);
        sk_mbar_init(&sm.k.bar[1], 1u);
        sk_fence_tma_init();
    }
    prim::block_sync();
    if (pair0 < pair1) {
        sk_issue<true, FULL_N, true, false>(
            sm.k.sx[0], sm.k.sw[0], sm.k.sxs[pair0 & 1u], &sm.k.bar[0],
            xq, w, m, n, k, n0, by0, row_bytes, idx.tid, pair0 << 1u);
    }
#pragma unroll 1
    for (u32 pair = pair0; pair < pair1; pair++) {
        u32 s0 = pair << 1u, pbuf = pair & 1u, ph = (pair - pair0) & 1u;
        bool has_nxt = (pair + 1u) < pair1;
        sk_issue<false, FULL_N, false, true>(
            sm.k.sx[1], sm.k.sw[1], sm.k.sxs[pbuf], &sm.k.bar[1],
            xq, w, m, n, k, n0, by0, row_bytes, idx.tid, s0 + 1u);
        matmul::cp_wait1();
        sk_mbar_wait(&sm.k.bar[0], ph);
        prim::block_sync();
        prefill_mx8_compute_k64_shfl<4u, 0u, 0u, 1u, 1u, true>(
            sm.k.sw[0], sm.k.sw[1], sm.k.sx[0], sm.k.sxs[pbuf], s0, idx, acc, idx.tid < 128u);
        prim::block_sync();
        if (has_nxt) {
            sk_issue<true, FULL_N, false, false>(
                sm.k.sx[0], sm.k.sw[0], sm.k.sxs[pbuf ^ 1u], &sm.k.bar[0],
                xq, w, m, n, k, n0, by0, row_bytes, idx.tid, s0 + 2u);
            matmul::cp_wait1();
        } else {
            matmul::cp_wait0();
        }
        sk_mbar_wait(&sm.k.bar[1], ph);
        prim::block_sync();
        prefill_mx8_compute_k64_shfl<4u, 1u, 2u, 3u, 1u, true>(
            sm.k.sw[1], sm.k.sw[0], sm.k.sx[1], sm.k.sxs[pbuf], s0 + 1u, idx, acc,
            has_nxt && idx.tid < 128u && prefill_mx8_need_carry_even(s0 + 2u, k, idx.tid));
        if (has_nxt) prim::block_sync();
    }
}

TESSERA_FN void sk_store_full(SkSmem& sm, const volatile SkState& st, const float acc[2][8][4]) {
    u32 tid = threadIdx.x;
    mma::y_t* out = st.out;
    u32 m = st.m, n = st.n, r0 = st.r0, n0 = st.n0;
#if defined(Y_BF16)
    matmul::store_1pass_bf16(sm.out_u32, acc, out, m, n, r0, n0, tid);
#else
    u32 ew = tid >> 5u, el = tid & 31u;
    prefill_store_2pass<2u, 8u, 132u, 64u, 8u, 0u, false>(
        sm.out, acc, nullptr, nullptr, out, m, n, r0, n0, 0u,
        (ew >> 2u) << 1u, (ew & 3u) << 5u, el >> 2u, el & 3u, ew, el << 2u, 0u);
#endif
}

TESSERA_FN void sk_store_partial(SkSmem& sm, volatile SkState& st, const float acc[2][8][4]) {
    u32 tid = threadIdx.x, ew = tid >> 5u, el = tid & 31u;
    u32 wm = ew >> 2u, n_base = (ew & 3u) << 5u;
    u32 sr = ew, sc4 = el << 2u;
    float* my_p = st.part + u64(st.my_slot) * 16384ull;
#pragma unroll 1
    for (u32 pass = 0u; pass < 2u; pass++) {
        prim::block_sync();
        if (wm == pass) matmul::stage_out_128<2u, 132u, 8u>(sm.out, acc, 0u, n_base, el);
        prim::block_sync();
#pragma unroll 1
        for (u32 dr = 0u; dr < 64u; dr += 8u) {
            u32 lr = sr + dr;
            float4 v = *reinterpret_cast<const float4*>(&sm.out[lr][sc4]);
            sk_st_cg4(my_p + u64((pass << 6u) + lr) * 128ull + sc4, v);
        }
    }
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    prim::block_sync();
    if (tid == 0u) {
        u32 n_splits = st.c_last - st.c_first + 1u;
        u32* cp = st.cnt + st.local_t;
        u32 done = prim::fetch_add_gpu(cp, 1u) + 1u;
        u32 last = (done == n_splits) ? 1u : 0u;
        st.is_last = last;
        if (last) prim::store_relaxed_gpu(cp, 0u);
    }
    prim::block_sync();
    if (!st.is_last) return;
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");

    mma::y_t* out = st.out;
    const float* part = st.part;
    u32 m = st.m, n = st.n, r0 = st.r0, n0 = st.n0;
    u32 c_first = st.c_first, c_last = st.c_last, grid_w = st.grid_w;
    u32 r_sr = tid >> 4u, c8 = (tid & 15u) << 3u, col = n0 + c8;
    if (col >= n) return;
    bool vec8 = ((n & 7u) == 0u) && (col + 7u < n);
#pragma unroll 1
    for (u32 dr = 0u; dr < 128u; dr += 16u) {
        u32 lr = r_sr + dr, row = r0 + lr;
        if (row >= m) break;
        u64 tile_off = u64(lr) * 128ull + c8;
        float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (u32 c = c_first; c <= c_last; c++) {
            u32 sl = (c == c_first) ? (grid_w + c) : c;
            const float* sp = part + u64(sl) * 16384ull + tile_off;
            float4 a = sk_ld_cg4(sp), b = sk_ld_cg4(sp + 4u);
            s0.x += a.x; s0.y += a.y; s0.z += a.z; s0.w += a.w;
            s1.x += b.x; s1.y += b.y; s1.z += b.z; s1.w += b.w;
        }
        u64 off = u64(row) * n + col;
        if (vec8) {
#if defined(Y_BF16)
            u32 p0 = mma::f32x2_to_bf16x2(s0.x, s0.y), p1 = mma::f32x2_to_bf16x2(s0.z, s0.w);
            u32 p2 = mma::f32x2_to_bf16x2(s1.x, s1.y), p3 = mma::f32x2_to_bf16x2(s1.z, s1.w);
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(out + off), "r"(p0), "r"(p1), "r"(p2), "r"(p3));
#else
            prefill_st_cs4(out + off, s0);
            prefill_st_cs4(out + off + 4u, s1);
#endif
        } else {
            float vals[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
            for (u32 j = 0u; j < 8u && col + j < n; j++) mma::store_y(out, off + j, vals[j]);
        }
    }
}

template <bool FULL_N>
TESSERA_FN void sk_run(
    const float* __restrict__ xpre, const u8* __restrict__ w, mma::y_t* __restrict__ out,
    float* __restrict__ part, u32* __restrict__ cnt, u32 m, u32 n, u32 k) {
    __shared__ SkSmem sm;
    __shared__ SkState st;
    if (threadIdx.x == 0u) {
        u32 nb = (n + 127u) >> 7u, mb = (m + 127u) >> 7u, pairs = k >> 7u;
        u32 grid_w = gridDim.x, cid = blockIdx.x;
        u32 total_iters = nb * mb * pairs;
        u32 q = total_iters / grid_w, rem = total_iters % grid_w;
        u32 it0 = cid * q + (cid < rem ? cid : rem);
        u32 it1 = it0 + q + (cid < rem ? 1u : 0u);
        st.xq = reinterpret_cast<const u8*>(xpre);
        st.w = w; st.out = out; st.part = part; st.cnt = cnt;
        st.m = m; st.n = n; st.k = k; st.nb = nb; st.mb = mb; st.pairs = pairs;
        st.grid_w = grid_w; st.cid = cid; st.q = q; st.rem = rem; st.it0 = it0; st.it1 = it1;
        sk_next(st);
    }
    prim::block_sync();
#pragma unroll 1
    while (static_cast<const volatile SkState&>(st).active) {
        float acc[2][8][4] = {};
        sk_k_loop<FULL_N>(sm, st, acc);
        if (static_cast<const volatile SkState&>(st).is_partial) sk_store_partial(sm, st, acc);
        else sk_store_full(sm, st, acc);
        prim::block_sync();
        if (threadIdx.x == 0u) sk_next(st);
        prim::block_sync();
    }
}

#endif

}  // namespace

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define SK_BODY(LIVE, STUB) LIVE
#else
#define SK_BODY(LIVE, STUB) STUB
#endif

extern "C" __global__ __launch_bounds__(CMX_SK_THREADS, CMX_SK_MIN_BLK) void cuda_mxfp8_128_streamk(
    const float* __restrict__ xpre, const u8* __restrict__ w, mma::y_t* __restrict__ out,
    float* __restrict__ part, u32* __restrict__ cnt, u32 m, u32 n, u32 k) {
    SK_BODY((sk_run<false>(xpre, w, out, part, cnt, m, n, k)),
            ((void)xpre, (void)w, (void)out, (void)part, (void)cnt, (void)m, (void)n, (void)k));
}

extern "C" __global__ __launch_bounds__(CMX_SK_THREADS, CMX_SK_MIN_BLK) void cuda_mxfp8_128_streamk_full(
    const float* __restrict__ xpre, const u8* __restrict__ w, mma::y_t* __restrict__ out,
    float* __restrict__ part, u32* __restrict__ cnt, u32 m, u32 n, u32 k) {
    SK_BODY((sk_run<true>(xpre, w, out, part, cnt, m, n, k)),
            ((void)xpre, (void)w, (void)out, (void)part, (void)cnt, (void)m, (void)n, (void)k));
}

#undef SK_BODY

#endif  // TESSERA_CUDA
