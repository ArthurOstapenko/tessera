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
    u32* dst, float sc_g[BM], float sc_u[BM], const u32* x_tok, const float* sc_base,
    const u16* gsu_row, const u16* usu_row, const u32* rids, u32 tokens, u32 blk,
    u32 tid, u32 nr, u32 active_ti) {
    (void)NT;
    const u32* q_blk = x_tok + u64(blk) * tokens * 32ull;
    const float* sc_blk = sc_base + u64(blk) * tokens;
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
            float s = __ldg(sc_blk + rids[tid]);
            sc_g[tid] = s * prim::from_fp16(__ldg(gsu_row + blk));
            sc_u[tid] = s * prim::from_fp16(__ldg(usu_row + blk));
        }
    } else {
        u32 tot_rows = active_ti << 3u;
        for (u32 base_r = 0u; base_r < tot_rows; base_r += RSTEP) {
            u32 r = base_r + r0;
            if (r >= tot_rows) break;
            u32* d = dst + ((r >> 3u) << 8u) + ks32_off + ((r & 7u) << 3u);
            bool valid = r < nr;
            const u32* s = valid ? (q_blk + u64(rids[r]) * 32ull + (v << 2u)) : q_blk;
            cp16_tok(d, s, valid);
        }
        if (tid < tot_rows) {
            float s = (tid < nr) ? __ldg(sc_blk + rids[tid]) : 0.0f;
            sc_g[tid] = s * prim::from_fp16(__ldg(gsu_row + blk));
            sc_u[tid] = s * prim::from_fp16(__ldg(usu_row + blk));
        }
    }
    matmul::cp_commit();
}

template <u32 K2, u32 UK2, u32 BOOK, u32 NT, u32 BM>
static __device__ __forceinline__ void fc1_tok_loop_ld(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, bool g_aln, bool u_aln,
    const u32* x_tok, const float* sc_base, const u16* gsu_row, const u16* usu_row, u32 tokens,
    u32 nblk, u32 tid, u32 j, u32 lane, u32 nr, u32 active_ti, bool keep_l2, u64 wpol, u32 wm_pk, u32 wmu_pk,
    u32 btab[2][NT * 256u], float sc[2][2][BM], const u32 rids[BM], u32* wt0, u32* wt1,
    float ag[NT][4], float au[NT][4], u32 g_ek = K2, u32 u_ek = UK2) {
    constexpr u32 MAX_K2 = (K2 == 0u) ? (trellis::runtime_words / 256u) : (K2 > UK2 ? K2 : UK2);
    constexpr bool USE_PAIR = (NT >= 8u);
    u32 pref[trellis::blk_regs_b<MAX_K2, BOOK>];
    auto get_pol = [&]() {
#if PF_USE_TMA
        return wpol;
#else
        (void)wpol;
        return pf_wpol(keep_l2);
#endif
    };
    auto ld_g = [&](const u8* p) {
        if constexpr (K2 == 0u) ld_w_rt<MAX_K2>(g_ek, p, tid, g_aln, get_pol(), pref);
        else pf_ld_w<K2, BOOK>(p, tid, g_aln, keep_l2, get_pol(), pref);
    };
    auto ld_u = [&](const u8* p) {
        if constexpr (UK2 == 0u) ld_w_rt<MAX_K2>(u_ek, p, tid, u_aln, get_pol(), pref);
        else pf_ld_w<UK2, BOOK>(p, tid, u_aln, keep_l2, get_pol(), pref);
    };
    auto st_g = [&](u32* wt) {
        if constexpr (K2 == 0u) st_w_rt<MAX_K2>(g_ek, pref, tid, wt);
        else trellis::blk_store_b<K2, BOOK>(pref, tid, wt);
    };
    auto st_u = [&](u32* wt) {
        if constexpr (UK2 == 0u) st_w_rt<MAX_K2>(u_ek, pref, tid, wt);
        else trellis::blk_store_b<UK2, BOOK>(pref, tid, wt);
    };
    cp_btab_tok<NT, BM>(
        btab[0], sc[0][0], sc[0][1], x_tok, sc_base, gsu_row, usu_row, rids, tokens, 0u, tid, nr, active_ti);
    ld_g(g_base);
    st_g(wt0);
    matmul::cp_wait0();
    prim::block_sync();
    for (u32 blk = 0u; blk < nblk; blk++) {
        u32 cur = blk & 1u, nxt = cur ^ 1u;
        bool more = blk + 1u < nblk;
        if (more) {
            cp_btab_tok<NT, BM>(
                btab[nxt], sc[nxt][0], sc[nxt][1], x_tok, sc_base, gsu_row, usu_row, rids,
                tokens, blk + 1u, tid, nr, active_ti);
        }
        ld_u(u_base);
        blk_mma_smem<K2, BOOK, NT, USE_PAIR, 256u, 8u>(
            wt0, btab[cur], sc[cur][0], j, lane, active_ti, wm_pk, ag, g_ek);
        st_u(wt1);
        prim::block_sync();
        if (more) {
            g_base += g_stride;
            u_base += u_stride;
            ld_g(g_base);
        }
        blk_mma_smem<UK2, BOOK, NT, USE_PAIR, 256u, 8u>(
            wt1, btab[cur], sc[cur][1], j, lane, active_ti, wmu_pk, au, u_ek);
        if (more) {
            st_g(wt0);
            matmul::cp_wait0();
            prim::block_sync();
        }
    }
}

template <u32 K2, u32 UK2, u32 BOOK, u32 NT, u32 BM>
static __device__ __forceinline__ void fc1_tok_loop(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, bool g_aln, bool u_aln,
    const u32* x_tok, const float* sc_base, const u16* gsu_row, const u16* usu_row, u32 tokens,
    u32 nblk, u32 tid, u32 j, u32 lane, u32 nr, u32 active_ti, bool keep_l2, u32 wm_pk, u32 wmu_pk,
    u64* mbar, u32 btab[2][NT * 256u], float sc[2][2][BM], const u32 rids[BM], u32* wt0, u32* wt1,
    float ag[NT][4], float au[NT][4], u32 g_ek = K2, u32 u_ek = UK2) {
#if PF_USE_TMA
    constexpr u32 MAX_K2 = (K2 == 0u) ? (trellis::runtime_words / 256u) : (K2 > UK2 ? K2 : UK2);
    constexpr bool USE_PAIR = (NT >= 8u);
    u32 g_bytes = (K2 == 0u) ? (g_ek << 10u) : (64u * trellis::tile_bytes_b<K2, BOOK>);
    u32 u_bytes = (UK2 == 0u) ? (u_ek << 10u) : (64u * trellis::tile_bytes_b<UK2, BOOK>);
    if (g_aln && u_aln && ((u64(g_stride) | u64(u_stride)) & 15ull) == 0ull && nblk > 0u) {
        auto get_pol = [&]() { return pf_wpol(keep_l2); };
        auto stage = [&](u32 slot, u32 blk) {
            cp_btab_tok<NT, BM>(
                btab[slot], sc[slot][0], sc[slot][1], x_tok, sc_base, gsu_row, usu_row, rids,
                tokens, blk, tid, nr, active_ti);
        };
        stage(0u, 0u);
        tma_pipe pipe;
        pipe.start(wt0, wt1, mbar, get_pol, tid == 0u, g_base, g_bytes, u_base, u_bytes);
        matmul::cp_wait0();
        prim::block_sync();
        tma_pair_loop(
            pipe, get_pol, g_base, u_base, g_stride, u_stride, g_bytes, u_bytes, nblk, tid == 0u, stage,
            [&](const u32* w, u32 cur) {
                blk_mma_smem<K2, BOOK, NT, USE_PAIR, 256u, 8u>(
                    w, btab[cur], sc[cur][0], j, lane, active_ti, wm_pk, ag, g_ek);
            },
            [&](const u32* w, u32 cur) {
                blk_mma_smem<UK2, BOOK, NT, USE_PAIR, 256u, 8u>(
                    w, btab[cur], sc[cur][1], j, lane, active_ti, wmu_pk, au, u_ek);
            });
        return;
    }
    u64 wpol = pf_wpol(keep_l2);
#else
    (void)mbar;
    u64 wpol = 0ull;
#endif
    fc1_tok_loop_ld<K2, UK2, BOOK, NT, BM>(
        g_base, u_base, g_stride, u_stride, g_aln, u_aln, x_tok, sc_base, gsu_row, usu_row, tokens,
        nblk, tid, j, lane, nr, active_ti, keep_l2, wpol, wm_pk, wmu_pk, btab, sc, rids, wt0, wt1,
        ag, au, g_ek, u_ek);
}

template <u32 K2, u32 UK2, u32 BOOK, u32 NT, u32 BM>
static __device__ __forceinline__ void fc1_tok_dispatch(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, bool g_aln, bool u_aln,
    const void* x_tok, const void* gate_su, const void* up_su, const u32* xslot, u32 raw,
    u32 tokens, u32 repeat, u32 nblk, u32 tid, u32 j, u32 lane, u32 nr, u32 active_ti,
    bool keep_l2, u64* mbar, u32 btab[2][NT * 256u],
    float sc[2][2][BM], u32 rids[BM], u32* wt0, u32* wt1, float ag[NT][4], float au[NT][4],
    u32 g_ek = K2, u32 u_ek = UK2) {
    if (tid < nr) rids[tid] = xslot[tid] / repeat;
    prim::block_sync();
    constexpr u32 MAX_K2 = (K2 == 0u) ? (trellis::runtime_words / 256u) : (K2 > UK2 ? K2 : UK2);
    u32 wm_pk = 0u, wmu_pk = 0u;
    if constexpr (K2 == 0u) {
        wm_pk = pack_wm_rt<BOOK, MAX_K2>(g_ek, lane);
        wmu_pk = (g_ek == u_ek) ? wm_pk : pack_wm_rt<BOOK, MAX_K2>(u_ek, lane);
    } else {
        wm_pk = pack_wm<K2, BOOK>(lane);
        wmu_pk = (K2 != UK2) ? pack_wm<UK2, BOOK>(lane) : wm_pk;
    }
    const u32* xt = reinterpret_cast<const u32*>(x_tok);
    const float* sc_base = reinterpret_cast<const float*>(xt + u64(nblk) * tokens * 32ull);
    const u16* gsu_row = reinterpret_cast<const u16*>(gate_su) + u64(raw) * nblk;
    const u16* usu_row = reinterpret_cast<const u16*>(up_su) + u64(raw) * nblk;
    fc1_tok_loop<K2, UK2, BOOK, NT, BM>(
        g_base, u_base, g_stride, u_stride, g_aln, u_aln, xt, sc_base, gsu_row, usu_row, tokens,
        nblk, tid, j, lane, nr, active_ti, keep_l2, wm_pk, wmu_pk, mbar, btab, sc, rids, wt0, wt1,
        ag, au, g_ek, u_ek);
}

#endif  // PF_ONLY_KIND == 2

}  // namespace pf_s8

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 1
static __device__ __forceinline__ void pf_load_x_stream(
    const void* x, u64 off, bool x_bf16, float v[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if ((reinterpret_cast<u64>(x) & 15ull) == 0ull) {
        u64 pol;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        if (x_bf16) {
            uint2 b2;
            asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                         : "=r"(b2.x), "=r"(b2.y)
                         : "l"(reinterpret_cast<const u16*>(x) + off), "l"(pol));
            v[0] = tessera::prim::from_bf16(u16(b2.x));
            v[1] = tessera::prim::from_bf16(u16(b2.x >> 16u));
            v[2] = tessera::prim::from_bf16(u16(b2.y));
            v[3] = tessera::prim::from_bf16(u16(b2.y >> 16u));
            return;
        }
        float4 f4;
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=f"(f4.x), "=f"(f4.y), "=f"(f4.z), "=f"(f4.w)
                     : "l"(reinterpret_cast<const float*>(x) + off), "l"(pol));
        v[0] = f4.x; v[1] = f4.y; v[2] = f4.z; v[3] = f4.w;
        return;
    }
#endif
    tessera::trellis::load_e4_as(x, off, x_bf16, v);
}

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
    pf_load_x_stream(x, u64(tok) * hidden + col, x_bf16, v);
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
