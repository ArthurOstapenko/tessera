#pragma once
// Token-level INT8 prefill prep and L2-gathered FC1 loop.
#if defined(TESSERA_CUDA) && defined(PF_INT8_F16) && PF_INT8_F16 != 0 && defined(PF_TOK_PREP)

namespace pf_s8 {

using namespace tessera;

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 2

static __device__ __forceinline__ void cp16_tok(void* dst, const void* src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 a = static_cast<u32>(__cvta_generic_to_shared(dst));
    if (pred) asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
    else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
#else
    if (pred) *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

template <u32 NT, u32 BM, u32 RSTEP = 32u>
static __device__ __forceinline__ void cp_btab_tok(
    u32* dst, float sc_g[BM], float sc_u[BM], const u32* x_tok, const u16* gsu, const u16* usu,
    const u32* rids, u32 raw, u32 tokens, u32 nblk, u32 blk, u32 tid, u32 nr, u32 active_ti) {
    const u32* q_blk = x_tok + u64(blk) * tokens * 32ull;
    const float* sc_blk = reinterpret_cast<const float*>(x_tok + u64(nblk) * tokens * 32ull)
        + u64(blk) * tokens;
    u32 v = tid & 7u, r0 = tid >> 3u;
    u32 ks32_off = (v >> 1u) * 64u + ((v & 1u) << 2u);
    if (nr == BM) {
#pragma unroll
        for (u32 base_r = 0u; base_r < BM; base_r += RSTEP) {
            u32 r = base_r + r0;
            if constexpr (BM < RSTEP) { if (r >= BM) break; }
            u32* d = dst + ((r >> 3u) << 8u) + ks32_off + ((r & 7u) << 3u);
            cp16_tok(d, q_blk + u64(rids[r]) * 32ull + (v << 2u), true);
        }
        if (tid < BM) {
            u64 su_off = u64(raw) * nblk + blk;
            float sc = sc_blk[rids[tid]];
            sc_g[tid] = sc * prim::from_fp16(gsu[su_off]);
            sc_u[tid] = sc * prim::from_fp16(usu[su_off]);
        }
    } else {
        u32 tot_ti = (NT <= 2u) ? active_ti
            : ((NT == 4u) ? ((active_ti + 1u) & ~1u) : ((active_ti + 3u) & ~3u));
        u32 tot_rows = tot_ti << 3u;
        for (u32 base_r = 0u; base_r < tot_rows; base_r += RSTEP) {
            u32 r = base_r + r0;
            if (r >= tot_rows) break;
            u32* d = dst + ((r >> 3u) << 8u) + ks32_off + ((r & 7u) << 3u);
            bool valid = r < nr;
            const u32* s = valid ? (q_blk + u64(rids[r]) * 32ull + (v << 2u)) : q_blk;
            cp16_tok(d, s, valid);
        }
        if (tid < tot_rows) {
            u64 su_off = u64(raw) * nblk + blk;
            float sc = (tid < nr) ? sc_blk[rids[tid]] : 0.0f;
            sc_g[tid] = sc * prim::from_fp16(gsu[su_off]);
            sc_u[tid] = sc * prim::from_fp16(usu[su_off]);
        }
    }
    matmul::cp_commit();
}

template <u32 K2, u32 BOOK, u32 NT, u32 BM, class WPol>
static __device__ __forceinline__ void fc1_tok_loop(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, const u32* x_tok,
    const u16* gsu, const u16* usu, u32 raw, u32 tokens, u32 nblk, u32 tid, u32 j, u32 lane,
    u32 nr, u32 active_ti, WPol wpol_or_l2, const trellis::word_map& wm,
    u32 btab[2][NT * 256u], float sc[2][2][BM], const u32 rids[BM],
    float ag[NT][4], float au[NT][4]) {
    const u8* wg_g = warp_w_ptr<K2>(g_base, j, lane);
    const u8* wg_u = warp_w_ptr<K2>(u_base, j, lane);
    cp_btab_tok<NT, BM>(btab[0], sc[0][0], sc[0][1], x_tok, gsu, usu, rids, raw, tokens, nblk, 0u, tid, nr, active_ti);
    w_reg<K2> raw0[4], raw1[4];
    load_w_blk<K2>(wg_g, lane, resolve_wpol(wpol_or_l2), raw0, raw1);
    auto step = [&](const u8* nxt, bool more, const u32* bt, const float* sc_p, float acc[NT][4]) {
        if constexpr (NT >= 8u) {
            run_mma_blk4_fn<K2, BOOK, NT, false, 256u, 8u>(
                [&]() { return nxt; }, more, wpol_or_l2, bt, sc_p, lane, active_ti, wm, raw0, raw1, acc);
        } else {
            run_mma_direct<K2, BOOK, NT, (K2 == 8u) ? 2u : 1u, K2 == 8u, false, false, 256u, 8u>(
                nxt, more, resolve_wpol(wpol_or_l2), bt, sc_p, lane, active_ti, wm, raw0, raw1, acc);
        }
    };
    for (u32 blk = 0u; blk < nblk; blk++) {
        u32 cur = blk & 1u;
        bool more = blk + 1u < nblk;
        matmul::cp_wait0();
        prim::block_sync();
        if (more) {
            cp_btab_tok<NT, BM>(
                btab[cur ^ 1u], sc[cur ^ 1u][0], sc[cur ^ 1u][1], x_tok, gsu, usu, rids,
                raw, tokens, nblk, blk + 1u, tid, nr, active_ti);
        }
        step(wg_u, true, btab[cur], sc[cur][0], ag);
        if (more) { wg_g += g_stride; wg_u += u_stride; }
        step(wg_g, more, btab[cur], sc[cur][1], au);
    }
}

template <u32 K2, u32 BOOK, u32 NT, u32 BM>
static __device__ __forceinline__ void fc1_tok_dispatch(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, const void* x_tok,
    const void* gate_su, const void* up_su, const u32* xslot, u32 raw, u32 tokens, u32 repeat,
    u32 nblk, u32 tid, u32 j, u32 lane, u32 nr, u32 active_ti, bool keep_l2, u64 wpol,
    const trellis::word_map& wm, u32 btab[2][NT * 256u], float sc[2][2][BM], u32 rids[BM],
    float ag[NT][4], float au[NT][4]) {
    if (tid < nr) rids[tid] = xslot[tid] / repeat;
    prim::block_sync();
    const u32* xt = reinterpret_cast<const u32*>(x_tok);
    const u16* gs = reinterpret_cast<const u16*>(gate_su);
    const u16* us = reinterpret_cast<const u16*>(up_su);
    if constexpr (K2 > 8u || NT >= 8u) {
        (void)wpol;
        fc1_tok_loop<K2, BOOK, NT, BM>(
            g_base, u_base, g_stride, u_stride, xt, gs, us, raw, tokens, nblk,
            tid, j, lane, nr, active_ti, keep_l2, wm, btab, sc, rids, ag, au);
    } else {
        fc1_tok_loop<K2, BOOK, NT, BM>(
            g_base, u_base, g_stride, u_stride, xt, gs, us, raw, tokens, nblk,
            tid, j, lane, nr, active_ti, wpol, wm, btab, sc, rids, ag, au);
    }
}

#endif  // PF_ONLY_KIND == 2

}  // namespace pf_s8

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 1
// Rotates unrouted tokens once into L2-resident INT8 B-fragment blocks.
extern "C" __global__ __launch_bounds__(PF_THREADS, PF_PREP_BLK) void pf_prept_s8(
    const void* x, const void* signs_in, float* out, u32 tokens, u32 hidden, u32 flags) {
    u32 nblk = hidden >> 7u;
    u32 c0 = blockIdx.x, tok = (blockIdx.y << 3u) + (threadIdx.x >> 5u);
    if (c0 >= nblk || tok >= tokens) return;
    u32 lane = threadIdx.x & 31u, col = (c0 << 7u) + (lane << 2u);
    bool x_bf16 = (flags & PF_X_BF16) != 0u;
    bool has_sg = (flags & PF_HAS_SIGNS_IN) != 0u;
    bool x_rnd = has_sg && ((flags & PF_X_ROUND_BF16) != 0u);
    float v[4];
    tessera::trellis::load_e4_as(x, u64(tok) * hidden + col, x_bf16, v);
    if (has_sg) {
        float sg[4];
        tessera::trellis::load_e4_as(signs_in, col, (flags & PF_SIGNS_IN_BF16) != 0u, sg);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            v[i] *= sg[i];
            if (x_rnd) v[i] = tessera::prim::round_bf16(v[i]);
        }
    }
    pf_s8::wht128_unscaled(v);
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float sc = amax * (tessera::trellis::INV_SQRT128 * (1.0f / 127.0f));
    float inv = (amax > 0.0f) ? (127.0f * pf_s8::rcp_approx(amax)) : 0.0f;
    u32 q0 = tessera::trellis::prmt(pf_s8::f32_to_s8(v[0] * inv), pf_s8::f32_to_s8(v[1] * inv), 0x0040u);
    u32 q1 = tessera::trellis::prmt(pf_s8::f32_to_s8(v[2] * inv), pf_s8::f32_to_s8(v[3] * inv), 0x0040u);
    u32 peer_q0 = __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
    u32 peer_q1 = __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
    u32 ks32 = lane >> 3u, sub = lane & 7u;
    u32 reg = sub >> 2u, hi_half = (sub >> 1u) & 1u, t0 = (sub & 1u) << 1u;
    u32 w = hi_half ? tessera::trellis::prmt(peer_q1, q1, 0x5410u) : tessera::trellis::prmt(q0, peer_q0, 0x5410u);
    u32 idx = ks32 * 8u + (t0 + hi_half) * 2u + reg;
    u32* q_dst = reinterpret_cast<u32*>(out) + (u64(c0) * tokens + tok) * 32ull;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;" :: "l"(q_dst + idx), "r"(w), "l"(pol) : "memory");
    if (lane == 0u) {
        float* s_dst = out + u64(nblk) * tokens * 32ull + u64(c0) * tokens + tok;
        asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(s_dst), "f"(sc), "l"(pol) : "memory");
    }
#else
    q_dst[idx] = w;
    if (lane == 0u) out[u64(nblk) * tokens * 32ull + u64(c0) * tokens + tok] = sc;
#endif
}
#endif

#endif  // TESSERA_CUDA && PF_INT8_F16 && PF_TOK_PREP
