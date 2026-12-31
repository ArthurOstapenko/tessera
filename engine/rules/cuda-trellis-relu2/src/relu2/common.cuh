// ReLU^2 helpers shared by the decode and prefill kernels.

#include <tessera/1/core>
#include <tessera/1/trellis>

#ifndef TESSERA_RELU2_COMMON_CUH
#define TESSERA_RELU2_COMMON_CUH

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {
enum : u32 {
    R2_UP_Y_BF16 = 1u << 5u, R2_RELU_BF16 = 1u << 6u, R2_INNER_BF16 = 1u << 7u,
    R2_CAP_SCALE_BF16 = 1u << 9u, R2_CAP_TANH_BF16 = 1u << 10u,
};
}  // namespace

#ifdef R2_SCALES
#define R2_SCALE_NAME(m, name) r2s##m##_##name
#define R2_SCALE_ENTRY(m, name) R2_SCALE_NAME(m, name)
#define R2_ENTRY(name) R2_SCALE_ENTRY(R2_SCALES, name)
#else
#define R2_SCALES 0
#define R2_ENTRY(name) name
#endif

// Four adjacent scales within one 128-element block.
template <u32 I>
static __device__ __forceinline__ void r2_scale4(const void* src, u64 off, float v[4]) {
    constexpr u32 mode = (R2_SCALES >> (2u * I)) & 3u;
    if constexpr (mode == 0u) {
        trellis::load4(static_cast<const float*>(src) + off, v);
    } else if constexpr (mode == 1u) {
        uint2 h = *reinterpret_cast<const uint2*>(static_cast<const u16*>(src) + off);
        v[0] = prim::from_fp16(u16(h.x)); v[1] = prim::from_fp16(u16(h.x >> 16u));
        v[2] = prim::from_fp16(u16(h.y)); v[3] = prim::from_fp16(u16(h.y >> 16u));
    } else {
        float scale = prim::from_fp16(static_cast<const u16*>(src)[off >> 7u]);
        v[0] = v[1] = v[2] = v[3] = scale;
    }
}

// Squared ReLU with optional BF16 rounding between steps.
static __device__ __forceinline__ float r2_act(float v, u32 flags) {
    if ((flags & R2_UP_Y_BF16) != 0u) v = prim::round_bf16(v);
#if defined(R2_CLAMP_BITS)
    v = prim::softcap_bits(
        v, u32(R2_CLAMP_BITS), (flags & R2_CAP_SCALE_BF16) != 0u, (flags & R2_CAP_TANH_BF16) != 0u);
#endif
    float r = (v > 0.0f) ? v : 0.0f;
    if ((flags & R2_RELU_BF16) != 0u) r = prim::round_bf16(r);
    float sq = r * r;
    if ((flags & R2_INNER_BF16) != 0u) sq = prim::round_bf16(sq);
    return sq;
}

// Weights of expert `e`. Sets `ek` to its K2 width.
static __device__ __forceinline__ const u8* r2_mat(const u8* w, u32 n, u32 k, u32 k2, u32 e, u32& ek) {
    if (k2 == 0u) {
        const u8* row = w + trellis::MIX_TABLE + u64(e) * trellis::MIX_ROW;
        ek = (*reinterpret_cast<const u32*>(row + 8u)) << 1u;
        return w + *reinterpret_cast<const u64*>(row);
    }
    ek = k2;
    if (trellis::word(w, 8u) & trellis::PAGED) return w + *reinterpret_cast<const u64*>(w + trellis::TABLE + u64(e) * 8u);
    return w + trellis::HEAD + u64(e) * u64(k >> 4u) * u64(n >> 4u) * u64(16u * k2);
}

#if defined(R2_PF_A8) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define R2A_SM120 1
#define R2A_UP_SXS float sxs[32];
#else
#define R2A_SM120 0
#define R2A_UP_SXS
#endif
static __host__ __device__ constexpr u32 r2a_ww(u32 k2, u32 book, bool dual, u32 nt) {
    return (R2A_SM120 && !dual && nt == 16u && k2 == 8u && book == trellis::BOOK_PMUL1X_F16) ? 0u : (256u * k2);
}
// Shuffle-packed 32-bit int8 tile row store, bit-exact.
static __device__ __forceinline__ float r2a_store_row(u32* tile, u32 row, u32 lane, const float v[4], float amax) {
    float s = amax > 0.0f ? 127.0f / amax : 0.0f;
    u32 q0 = (u32(trellis::clamp127(v[0] * s)) & 0xFFu) | ((u32(trellis::clamp127(v[1] * s)) & 0xFFu) << 8u);
    u32 q1 = (u32(trellis::clamp127(v[2] * s)) & 0xFFu) | ((u32(trellis::clamp127(v[3] * s)) & 0xFFu) << 8u);
    u32 pq0 = __shfl_xor_sync(0xFFFFFFFFu, q0, 2), pq1 = __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
    u32 sub = lane & 7u, hi = (sub >> 1u) & 1u;
    tile[((lane >> 3u) * 32u + row * 4u + ((sub & 1u) << 1u) + hi) * 2u + (sub >> 2u)] = hi ? trellis::prmt(pq1, q1, 0x5410u) : trellis::prmt(q0, pq0, 0x5410u);
    return amax / 127.0f;
}
template <u32 NT, u32 STEP>
static __device__ __forceinline__ void r2a_scatter(const float acc[NT][4], float dst[][132], u32 h, u32 active_ti, u32 col, u32 rc) {
#pragma unroll
    for (u32 c = 0u; c < NT; c += STEP) if (h == c) {
#pragma unroll
        for (u32 dt = 0u; dt < STEP; dt++) if (c + dt < active_ti) {
            u32 lr = (dt << 3u) + rc;
            dst[lr][col] = acc[c + dt][0]; dst[lr][col + 8u] = acc[c + dt][2];
            dst[lr + 1u][col] = acc[c + dt][1]; dst[lr + 1u][col + 8u] = acc[c + dt][3];
        }
    }
}
#if R2A_SM120
static __device__ __forceinline__ u32 r2a_sm(const void* p) { return static_cast<u32>(__cvta_generic_to_shared(p)); }
template <u32 OFF = 0u> static __device__ __forceinline__ u32 r2a_lds1(u32 a) {
    u32 v;
    if constexpr (OFF == 0u) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
    else asm volatile("ld.shared.u32 %0, [%1 + %2];" : "=r"(v) : "r"(a), "n"(OFF) : "memory");
    return v;
}
static __device__ __forceinline__ uint2 r2a_lds2(u32 a) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
    return v;
}
static __device__ __forceinline__ float2 r2a_ldsf2(u32 a) {
    float2 v;
    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory");
    return v;
}
// Zero-initialized s8 m16n8k32 MMA.
static __device__ __forceinline__ void r2a_mma_z(int d[4], const u32 a[4], uint2 b) {
    u32 z = 0u;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(z));
}
// Bit-exact pmul1x int8 pair decode, ties toward zero.
static __device__ __forceinline__ u32 r2a_pair2(u32 w) {
    u32 x1 = w * trellis::PMUL1X_1, x2 = w * trellis::PMUL1X_2, s0, s1;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s0) : "r"(trellis::prmt(x1, x2, 0x7610u)), "r"(0x40404040u), "r"(0xFFFF80C1u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s1) : "r"(trellis::prmt(x1, x2, 0x5432u)), "r"(0x40404040u), "r"(0xFFFF80C1u));
    return trellis::prmt(s0 + (s0 >> 26u), s1 + (s1 >> 26u), 0x0051u);
}
// Decodes two tile words into eight int8 weights.
template <u32 K2> static __device__ __forceinline__ void r2a_dec_ab(u32 a, u32 b, u32 sh, u32& lo8, u32& hi8) {
    u32 hi = trellis::shf_l(b, a, K2 == 8u ? 20u : sh), st0 = hi >> 12u, st1, st2, st3;
    if constexpr (K2 == 8u) { st1 = (hi >> 4u) & 0xFFFFFu; st2 = (b >> 8u) & 0xFFFFFu; st3 = b & 0xFFFFFu; }
    else if constexpr (K2 == 4u) { st1 = (hi >> 8u) & 0xFFFFFu; st2 = (hi >> 4u) & 0xFFFFFu; st3 = hi & 0xFFFFFu; }
    else if constexpr (K2 == 3u) { st1 = (hi >> 9u) & 0xFFFFFu; st2 = (hi >> 6u) & 0xFFFFFu; st3 = (hi >> 3u) & 0xFFFFFu; }
    else if constexpr (K2 == 5u) { st1 = (hi >> 7u) & 0xFFFFFu; st2 = (hi >> 2u) & 0xFFFFFu; st3 = trellis::shf_l(b << sh, hi, 15u) >> 12u; }
    else { st1 = (hi >> 6u) & 0xFFFFFu; st2 = hi & 0xFFFFFu; st3 = trellis::shf_l(b << sh, hi, 18u) >> 12u; }
    lo8 = trellis::prmt(r2a_pair2(st0), r2a_pair2(st1), 0x5410u); hi8 = trellis::prmt(r2a_pair2(st2), r2a_pair2(st3), 0x5410u);
}
static __device__ __forceinline__ void r2a_issue(u32* wd, const u8* wb, u32 wb_n, u64 pol, u32* bd, const u32* xs, u32 sc_off, bool contig, u32 bn, u32 sn, u32 tx, u64* bar, u32 nt, bool with_w) {
    u32 ba = r2a_sm(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(ba), "r"(tx) : "memory");
    if (with_w) asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(r2a_sm(wd)), "l"(wb), "r"(wb_n), "r"(ba), "l"(pol) : "memory");
    auto bk = [&](void* sm, const void* gm, u32 n) { asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(r2a_sm(sm)), "l"(gm), "r"(n), "r"(ba) : "memory"); };
    if (contig) bk(bd, xs, nt * 1056u); else { bk(bd, xs, bn); bk(bd + nt * 256u, xs + sc_off, sn); }
}
// Interleaved CH-tile int8 MMA with deferred chunk-0 decode.
template <u32 NT, u32 CH, typename DecK>
static __device__ __forceinline__ void r2a_mma_core(const u32* btab, u32 lane, u32 active_ti, float acc[NT][4], DecK dec_k) {
    u32 bt_a = r2a_sm(btab) + (lane << 3u), sc_a = r2a_sm(btab + NT * 256u) + ((lane & 3u) << 3u), fa[4][4];
#pragma unroll
    for (u32 t0 = 0u; t0 < NT; t0 += CH) {
        if (t0 > 0u && t0 >= active_ti) break;
        int t[CH][4];
#pragma unroll
        for (u32 kk = 0u; kk < 4u; kk++) {
            if (t0 == 0u) dec_k(kk, fa[kk]);
#pragma unroll
            for (u32 c = 0u; c < CH; c++) if (t0 + c < active_ti) {
                uint2 b = r2a_lds2(bt_a + (t0 + c) * 1024u + kk * 256u);
                if (kk == 0u) r2a_mma_z(t[c], fa[0], b); else trellis::mma_i8_m16n8k32<false>(t[c], fa[kk], b);
            }
        }
#pragma unroll
        for (u32 c = 0u; c < CH; c++) if (t0 + c < active_ti) {
            float2 s = r2a_ldsf2(sc_a + (t0 + c) * 32u);
            acc[t0 + c][0] += float(t[c][0]) * s.x; acc[t0 + c][1] += float(t[c][1]) * s.y; acc[t0 + c][2] += float(t[c][2]) * s.x; acc[t0 + c][3] += float(t[c][3]) * s.y;
        }
    }
}
// Double-buffered 1D TMA A8 K-loop (staged or register weights).
template <u32 K2, u32 NT, u32 CH, bool WREG, typename Ksm>
static __device__ __forceinline__ void r2a_loop(
    Ksm& ksm, const u32* xs, u64 xs_step, const u8* wb, u64 wb_step, u32 nblk,
    bool keep_l2, u32 tid, u32 j, u32 lane, u32 active_ti, const trellis::word_map& wm, float acc[NT][4], u32 sc_off = NT * 256u) {
    if (nblk == 0u) return;
    __shared__ alignas(16) u64 mbar[2];
    constexpr u32 TWB = 16u * K2, W_BYTES = 1024u * K2, W_WORDS = 256u * K2;
    u64 pol = trellis::w_cache_pol(keep_l2), am = reinterpret_cast<u64>(xs) | (xs_step << 2u) | (u64(sc_off) << 2u);
    if constexpr (!WREG) am |= reinterpret_cast<u64>(wb) | wb_step;
    bool aln = (am & 15ull) == 0ull, contig = (active_ti == NT) && (sc_off == NT * 256u);
    u32 bn = active_ti << 10u, sn = active_ti << 5u, tx = (WREG ? 0u : W_BYTES) + (contig ? NT * 1056u : bn + sn);
    const u8* wg = wb + (j << 7u) + (lane << 2u); u32 raw0[4], raw1[4];
    if constexpr (WREG) for (u32 p = 0u; p < 4u; p++) { raw0[p] = trellis::ld_w_u32(wg + (p << 11u), pol); raw1[p] = trellis::ld_w_u32(wg + (p << 11u) + 1024u, pol); }
    auto issue = [&](u32 s, const u8* wp, const u32* xp) {
        if constexpr (WREG) r2a_issue(nullptr, nullptr, 0u, pol, ksm.btab[s], xp, sc_off, contig, bn, sn, tx, &mbar[s], NT, false);
        else r2a_issue(ksm.wtiles[s], wp, W_BYTES, pol, ksm.btab[s], xp, sc_off, contig, bn, sn, tx, &mbar[s], NT, true);
    };
    if (aln) {
        if (tid == 0u) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], 1; fence.proxy.async.shared::cta;\n" :: "r"(r2a_sm(&mbar[0])), "r"(r2a_sm(&mbar[1])) : "memory");
            issue(0u, wb, xs); if (nblk > 1u) issue(1u, wb + wb_step, xs + xs_step);
        }
        prim::block_sync();
    }
    const u8* wb_pf = wb + 2ull * wb_step; const u32* xs_pf = xs + 2ull * xs_step;
    u32 sh = (K2 == 8u) ? 20u : wm.sh, w0_o = j * TWB + (wm.i0 << 2u), w1_o = j * TWB + (wm.i1 << 2u), i0 = (lane + 31u) & 31u;
    for (u32 b = 0u; b < nblk; b++) {
        u32 cur = aln ? (b & 1u) : 0u; bool has_nxt = (b + 1u < nblk);
        if (aln) asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680; @!p bra W;}\n" :: "r"(r2a_sm(&mbar[cur])), "r"((b >> 1u) & 1u) : "memory");
        else {
            const u8* wp = wb + u64(b) * wb_step; const u32* xp = xs + u64(b) * xs_step;
            if constexpr (!WREG) for (u32 i = tid; i < W_WORDS; i += 256u) ksm.wtiles[0][i] = trellis::ld_nc_u32(wp + (i << 2u));
            for (u32 i = tid; i < active_ti * 256u; i += 256u) ksm.btab[0][i] = xp[i];
            if (tid < active_ti * 8u) ksm.btab[0][NT * 256u + tid] = xp[sc_off + tid];
            prim::block_sync();
        }
        if constexpr (WREG) if (has_nxt) wg += wb_step;
        auto dec_k = [&](u32 kk, u32 fa[4]) {
            if constexpr (WREG) {
                u32 w0 = raw0[kk], w1 = raw1[kk];
                if (has_nxt) { raw0[kk] = trellis::ld_w_u32(wg + (kk << 11u), pol); raw1[kk] = trellis::ld_w_u32(wg + (kk << 11u) + 1024u, pol); }
                r2a_dec_ab<8u>(trellis::shfl_u32(w0, i0), w0, 20u, fa[0], fa[1]); r2a_dec_ab<8u>(trellis::shfl_u32(w1, i0), w1, 20u, fa[2], fa[3]);
            } else {
                u32 wt = r2a_sm(ksm.wtiles[cur]), o0 = (kk << 4u) * TWB, a0 = wt + w0_o + o0, a1 = wt + w1_o + o0;
                r2a_dec_ab<K2>(r2a_lds1<0u>(a0), r2a_lds1<0u>(a1), sh, fa[0], fa[1]); r2a_dec_ab<K2>(r2a_lds1<8u * TWB>(a0), r2a_lds1<8u * TWB>(a1), sh, fa[2], fa[3]);
            }
        };
        r2a_mma_core<NT, CH>(ksm.btab[cur], lane, active_ti, acc, dec_k);
        if (has_nxt) { prim::block_sync(); if (aln && b + 2u < nblk) { if (tid == 0u) issue(cur, wb_pf, xs_pf); wb_pf += wb_step; xs_pf += xs_step; } }
    }
    if (aln) { prim::block_sync(); if (tid == 0u) asm volatile("mbarrier.inval.shared::cta.b64 [%0]; mbarrier.inval.shared::cta.b64 [%1];\n" :: "r"(r2a_sm(&mbar[0])), "r"(r2a_sm(&mbar[1])) : "memory"); }
}
// Dispatches Blackwell A8 K-loop when supported.
template <u32 K2, u32 BOOK, u32 WW, u32 NT, typename Ksm>
static __device__ __forceinline__ bool r2a_kloop(Ksm& ksm, const u32* xs, u64 xs_step, const u8* wb, u64 wb_step, u32 nblk, bool keep_l2, u32 tid, u32 j, u32 lane, u32 active_ti, const trellis::word_map& wm, float acc[NT][4], u32 sc_off = NT * 256u) {
    if constexpr (BOOK == trellis::BOOK_PMUL1X_F16 && (K2 == 3u || K2 == 4u || K2 == 5u || K2 == 6u || K2 == 8u)) {
        if constexpr (WW == 0u && K2 == 8u) { r2a_loop<K2, NT, 2u, true>(ksm, xs, xs_step, wb, wb_step, nblk, keep_l2, tid, j, lane, active_ti, wm, acc, sc_off); return true; }
        else if constexpr (Ksm::WS == 2u) { r2a_loop<K2, NT, (NT >= 16u ? 4u : 2u), false>(ksm, xs, xs_step, wb, wb_step, nblk, keep_l2, tid, j, lane, active_ti, wm, acc, sc_off); return true; }
    }
    return false;
}
#endif  // R2A_SM120
#endif  // TESSERA_CUDA
#endif  // TESSERA_RELU2_COMMON_CUH
