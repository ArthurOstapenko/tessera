#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/trellis>
#include "moe_prefill_order.cuh"

#if defined(TESSERA_CUDA)

#ifdef TRELLIS_K4P5
#define pf_fc1_k2 pf_fc1_k4p5
#define pf_dn1_k2 pf_dn1_k4p5
#define pf_dn2_k2 pf_dn2_k4p5
#endif
using namespace tessera;

#if defined(PF_FORCE_FP16)
#define PF_FN(base) base##_f16
#else
#define PF_FN(base) base
#endif
// Names a hand entry from `PF_ONLY_K`, as `pf_fc1_k4_pmul1x`.
#define PF_CAT2(a, b) a##b
#define PF_NAME2(a, b) PF_CAT2(a, b)
#define PF_CAT3(a, b, c) a##b##c
#define PF_NAME3(a, b, c) PF_CAT3(a, b, c)
#define PF_XFN(base) PF_FN(base)
#define PF_DN_EMITX(S, K2, B, W) PF_DN_EMIT(S, K2, B, W)
#if defined(PF_FUSE_PREP) && defined(PF_FC1_DUAL)
#define PF_FC1_PFX pf_fc1f2_
#elif defined(PF_FUSE_PREP)
#define PF_FC1_PFX pf_fc1f1_
#else
#define PF_FC1_PFX pf_fc1_
#endif
#define PF_FC1_NAME(tail) PF_NAME2(PF_FC1_PFX, tail)
#if defined(PF_ONLY_BOOK) && PF_ONLY_BOOK == 3
#define PF_PMUL_SFX _pmul1xf
#define PF_PMUL_BK trellis::BOOK_PMUL1X_F16
#elif defined(PF_ONLY_BOOK) && PF_ONLY_BOOK == 4
#define PF_PMUL_SFX _pmul1x
#define PF_PMUL_BK trellis::BOOK_PMUL1X
#endif
#if defined(PF_ONLY_K2) && PF_ONLY_K2 == 3
#define PF_K_TAG k1p5
#elif defined(PF_ONLY_K)
#define PF_K_TAG PF_NAME2(k, PF_ONLY_K)
#endif
#if !defined(PF_FORCE_FP16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define PF_MX8 1
constexpr u32 PF_TILE = trellis::MX8_TILE;
#else
#define PF_MX8 0
constexpr u32 PF_TILE = 512u;
#endif
constexpr u32 PF_NT = PF_BM >> 3u, PF_STRIDE = PF_NT * PF_TILE;
template <u32 WW>
constexpr bool pf_wt_db = (PF_MX8 != 0) || (PF_NT <= 4u) || ((2u * PF_STRIDE + 2u * WW) * 4u + 1024u <= 40960u);
#define PF_K_SMEM(WW) struct { u32 btab[2][PF_STRIDE]; u32 wtiles[pf_wt_db<WW> ? 2u : 1u][WW]; } k;
#ifndef PF_PREP_BLK
#define PF_PREP_BLK (PF_MX8 ? 6 : 4)
#endif
#ifndef PF_FC1_BLK
#if __CUDA_ARCH__ == 750 && PF_K2_BITS == 9 && PF_K2_BOOK == 3
#define PF_FC1_BLK 1
#else
#define PF_FC1_BLK 2
#endif
#endif
#ifndef PF_DN1_BLK
#ifdef PF_DOWN_BLK
#define PF_DN1_BLK PF_DOWN_BLK
#else
#define PF_DN1_BLK (PF_MX8 ? 3 : 2)
#endif
#endif
#ifndef PF_DOWN_BLK
#define PF_DOWN_BLK 2
#endif
namespace {
constexpr u32 PF_X_BF16 = 1u << 0u, PF_HAS_SIGNS_IN = 1u << 1u, PF_SIGNS_IN_BF16 = 1u << 2u, PF_X_ROUND_BF16 = 1u << 3u;
constexpr u32 PF_UP_SOFTCAP = 1u << 0u, PF_UP_Y_BF16 = 1u << 1u, PF_GATE_SOFTCAP = 1u << 2u, PF_INNER_BF16 = 1u << 3u, PF_UP_CLAMP = 1u << 4u, PF_GATE_CLAMP = 1u << 5u;
constexpr u32 PF_HAS_SIGNS_OUT = 1u << 0u, PF_SIGNS_OUT_BF16 = 1u << 1u, PF_DOWN_Y_BF16 = 1u << 2u, PF_W_BF16 = 1u << 3u;
}
#define PF_W4_BOOKS(B, CALL) \
    if ((B) == trellis::BOOK_PMCGX) CALL(trellis::BOOK_PMCGX); else if ((B) == trellis::BOOK_PMUL1X) CALL(trellis::BOOK_PMUL1X); \
    else if ((B) == trellis::BOOK_MUL1) CALL(trellis::BOOK_MUL1); else CALL(trellis::BOOK_MCG)
static __device__ __forceinline__ void pf_store_frag(u32* tile, u32 row, u32 lane, bool valid, const float v[4]) {
#if PF_MX8
    (void)valid; trellis::store_bfrag_mx8(tile, row, lane, v);
#else
    if (valid) trellis::store_bfrag(tile, row, lane, v); else { float z[4] = {}; trellis::store_bfrag(tile, row, lane, z); }
#endif
}
static __device__ __forceinline__ const u8* pf_mat(const u8* w, u32 n, u32 k, u32 k2, u32 e, u32& ek) {
    if (k2 == 0u) { const u8* row = w + trellis::MIX_TABLE + u64(e) * trellis::MIX_ROW; ek = *reinterpret_cast<const u32*>(row + 8u) << 1u; return w + *reinterpret_cast<const u64*>(row); }
    ek = k2;
    return w + ((trellis::word(w, 8u) & trellis::PAGED) ? *reinterpret_cast<const u64*>(w + trellis::TABLE + u64(e) * 8u)
        : trellis::HEAD + u64(e) * u64(k >> 4u) * u64(n >> 4u) * u64(16u * k2));
}
template <bool SPLIT_TI = true> static __device__ __forceinline__ void pf_cp_btab(u32* dst, const u32* src, u32 tid, u32 active_ti) {
    u32 n_v4 = active_ti * (PF_TILE >> 2u);
#if PF_MX8
    if (active_ti == PF_NT) {
        constexpr u32 FULL_V4 = PF_NT * (PF_TILE >> 2u);
#pragma unroll
        for (u32 i = tid; i < FULL_V4; i += 256u) matmul::cp16(dst + (i << 2u), src + (i << 2u), true);
        matmul::cp_commit();
        return;
    }
    u32 tot_ti = (PF_NT <= 4u) ? active_ti : ((active_ti + 1u) & ~1u);
    for (u32 i = tid; i < tot_ti * (PF_TILE >> 2u); i += 256u) matmul::cp16(dst + (i << 2u), src + (i << 2u), i < n_v4);
    matmul::cp_commit();
#else
    for (u32 i = tid; i < n_v4; i += 256u) matmul::cp16(dst + (i << 2u), src + (i << 2u), true);
    matmul::cp_commit();
    if constexpr (!SPLIT_TI) for (u32 i = n_v4 + tid; i < PF_NT * (PF_TILE >> 2u); i += 256u) reinterpret_cast<uint4*>(dst)[i] = make_uint4(0u, 0u, 0u, 0u);
#endif
}

template <u32 K2, u32 BOOK, bool SPLIT_TI = true>
static __device__ __forceinline__ void pf_run_mma(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, u32 active_ti,
    const trellis::word_map& wm, float acc[PF_NT][4]) {
#if PF_MX8
    if constexpr ((K2 % 2u) == 0u || trellis::e4m3_pair(BOOK) || BOOK == trellis::BOOK_PMUL1X_F16) {
        #define PF_MM(N) \
            do { \
                if constexpr ((K2 % 2u) == 0u) { \
                    trellis::blk_mma_mx8<K2 / 2u, BOOK, N, false>(wtiles, btab, j, lane, wm, acc); \
                } else { \
                    trellis::blk_mma_mx8_k2<K2, BOOK, N, false>(wtiles, btab, j, lane, wm, acc); \
                } \
            } while (0)
        if constexpr (PF_NT == 2u) { if (active_ti <= 1u) PF_MM(1u); else PF_MM(2u); }
        else if constexpr (PF_NT == 4u) {
            if (active_ti <= 1u) PF_MM(1u); else if (active_ti == 2u) PF_MM(2u);
            else if (active_ti == 3u) PF_MM(3u); else PF_MM(4u);
        } else {
            if (active_ti <= 2u) PF_MM(2u); else if (active_ti <= 4u) PF_MM(4u);
            else if (active_ti <= 6u) PF_MM(6u); else PF_MM(8u);
        }
        #undef PF_MM
    }
#else
    const u32* xb = btab + (lane << 1u);
    #define PF_MK(N) trellis::blk_mma_k2<K2, BOOK, N>(wtiles, xb, 512u, j, wm, acc)
    if constexpr (!SPLIT_TI) { (void)active_ti; PF_MK(PF_NT); }
    else if (active_ti <= 1u) PF_MK(1u); else if (active_ti <= 2u) PF_MK(2u);
    else if constexpr (PF_NT == 4u) { if (active_ti == 3u) PF_MK(3u); else PF_MK(4u); }
    else if constexpr (PF_NT == 8u) {
        if (active_ti == 3u) PF_MK(3u); else if (active_ti == 4u) PF_MK(4u);
        else if (active_ti == 5u) PF_MK(5u); else if (active_ti == 6u) PF_MK(6u);
        else if (active_ti == 7u) PF_MK(7u); else PF_MK(8u);
    }
    #undef PF_MK
#endif
}

// Weight L2 evict: unset auto, 0 normal, 1 first.
#ifdef PF_W_EVICT
#define PF_HALF_EVICT (PF_W_EVICT != 0)
static __device__ __forceinline__ bool pf_keep_l2(bool) { return PF_W_EVICT == 0; }
#else
#define PF_HALF_EVICT true
static __device__ __forceinline__ bool pf_keep_l2(bool keep_l2) { return keep_l2; }
#endif
static __device__ __forceinline__ u64 pf_wpol(bool keep_l2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u64 pol;
    if (pf_keep_l2(keep_l2)) asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    else asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    (void)keep_l2; return 0ull;
#endif
}

template <u32 K2> static __device__ __forceinline__ void pf_ld_w(const u8* base, u32 tid, bool aligned, bool keep_l2, u64 pol, u32* pref) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (aligned) {
#pragma unroll
        for (u32 c = 0u; c < trellis::blk_regs<K2> / 4u; c++) {
            if (!trellis::blk_part<K2>(c, tid)) continue;
            u32* d = pref + 4u * c;
            asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                         : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "l"(base + 4096u * c + (tid << 4u)), "l"(pol));
        }
        return;
    }
#endif
    (void)pol;
    if (pf_keep_l2(keep_l2)) trellis::blk_load_k2<K2, false>(base, tid, aligned, pref);
    else trellis::blk_load_k2<K2, true>(base, tid, aligned, pref);
}

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 1 || defined(PF_FUSE_PREP)
static __device__ __forceinline__ void pf_load_su1(
    const float* su_p, const void* signs_in, u32 raw, u32 hidden, u32 col, u32 flags, bool has_sg, bool x_rnd, float su[4]) {
    trellis::load4(su_p + u64(raw) * hidden + col, su);
    if (has_sg && !x_rnd) {
        float sg[4]; trellis::load_e4_as(signs_in, col, (flags & PF_SIGNS_IN_BF16) != 0u, sg);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) su[i] *= sg[i];
    }
}
static __device__ __forceinline__ void pf_load_su(
    const float* gate_su, const float* up_su, const void* signs_in, u32 raw, u32 hidden, u32 col,
    u32 flags, bool has_sg, bool x_rnd, float gsu[4], float usu[4]) {
    pf_load_su1(gate_su, signs_in, raw, hidden, col, flags, has_sg, x_rnd, gsu);
    pf_load_su1(up_su, signs_in, raw, hidden, col, flags, has_sg, x_rnd, usu);
}
static __device__ __forceinline__ void pf_load_x(
    const void* x, const void* signs_in, u32 rid, u32 hidden, u32 col, u32 flags, bool x_bf16, bool x_rnd, float xv[4]) {
    trellis::load_e4_as(x, u64(rid) * hidden + col, x_bf16, xv);
    if (x_rnd) {
        float sg[4]; trellis::load_e4_as(signs_in, col, (flags & PF_SIGNS_IN_BF16) != 0u, sg);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) xv[i] = prim::round_bf16(xv[i] * sg[i]);
    }
}
static __device__ __forceinline__ void pf_scale_rot(const float xv[4], const float su[4], float v[4]) {
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] = xv[i] * su[i];
    trellis::wht128(v, trellis::INV_SQRT128);
}
#endif
#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 1
// Rotates routed MoE inputs into interleaved gate/up slots.
extern "C" __global__ __launch_bounds__(PF_THREADS, PF_PREP_BLK) void PF_FN(pf_prep2)(
    const void* x, const u32* meta, const float* gate_su, const float* up_su, const void* signs_in,
    float* out, u32 rows, u32 hidden, u32 count, u32 repeat, u32 first, u32 flags) {
    bool x_bf16 = (flags & PF_X_BF16) != 0u, tile_inner = u64(rows / repeat) * hidden * (x_bf16 ? 2u : 4u) >= (16ull << 20u);
    u32 c0 = tile_inner ? blockIdx.y : blockIdx.x, t = tile_inner ? blockIdx.x : blockIdx.y, nblk = hidden >> 7u;
    if (c0 >= nblk || t >= meta[0]) return;
    u32 max_t = min(rows, (rows / PF_BM) + count + 1u);
    const u32 *tiles = meta + 1u, *order = tiles + 3u * max_t;
    u32 b = tiles[3u * t], off = tiles[3u * t + 1u], nr = tiles[3u * t + 2u];
    if (b >= count || nr == 0u) return;
    constexpr u32 PREP_STEP = PF_MX8 ? ((PF_NT < 2u) ? PF_NT : 2u) : ((PF_NT < 4u) ? PF_NT : 4u);
    __shared__ u32 sm_rids[PF_BM]; __shared__ alignas(16) u32 btab[2][PREP_STEP * PF_TILE];
#if PF_MX8
    __shared__ alignas(16) float sm_su[2][128];
#endif
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, col = (c0 << 7u) + (lane << 2u);
    bool has_sg = (flags & PF_HAS_SIGNS_IN) != 0u, x_rnd = has_sg && ((flags & PF_X_ROUND_BF16) != 0u);
    if (tid < nr) sm_rids[tid] = order[off + tid] / repeat;
    (void)first;
#if PF_MX8
    if (j == 0u) {
        float gsu[4], usu[4]; pf_load_su(gate_su, up_su, signs_in, b, hidden, col, flags, has_sg, x_rnd, gsu, usu);
        *reinterpret_cast<float4*>(&sm_su[0][lane << 2u]) = make_float4(gsu[0], gsu[1], gsu[2], gsu[3]);
        *reinterpret_cast<float4*>(&sm_su[1][lane << 2u]) = make_float4(usu[0], usu[1], usu[2], usu[3]);
    }
    prim::block_sync();
#else
    prim::block_sync();
    float gsu[4], usu[4]; pf_load_su(gate_su, up_su, signs_in, b, hidden, col, flags, has_sg, x_rnd, gsu, usu);
#endif
    u32 *base_out = reinterpret_cast<u32*>(out) + (u64(t) * nblk + c0) * 2ull * PF_STRIDE, active_ti = (nr + 7u) >> 3u;
    for (u32 t0 = 0u; t0 < active_ti; t0 += PREP_STEP) {
        if (t0 > 0u) prim::block_sync();
        u32 cnt = min(PREP_STEP, active_ti - t0);
#pragma unroll
        for (u32 dt = 0u; dt < PREP_STEP; dt++) {
            if (dt >= cnt) break;
            u32 lr = ((t0 + dt) << 3u) + j; float xv[4] = {}, v[4] = {};
            if (lr < nr) {
                pf_load_x(x, signs_in, sm_rids[lr], hidden, col, flags, x_bf16, x_rnd, xv);
#if PF_MX8
                float su[4]; trellis::load4(&sm_su[0][lane << 2u], su); pf_scale_rot(xv, su, v);
#else
                pf_scale_rot(xv, gsu, v);
#endif
            }
            pf_store_frag(btab[0] + dt * PF_TILE, j, lane, lr < nr, v);
            if (lr < nr) {
#if PF_MX8
                float su[4]; trellis::load4(&sm_su[1][lane << 2u], su); pf_scale_rot(xv, su, v);
#else
                pf_scale_rot(xv, usu, v);
#endif
            }
            pf_store_frag(btab[1] + dt * PF_TILE, j, lane, lr < nr, v);
        }
        prim::block_sync();
        u32 n_v4 = cnt * (PF_TILE >> 2u), off_v4 = t0 * (PF_TILE >> 2u);
        uint4 *dst0 = reinterpret_cast<uint4*>(base_out) + off_v4, *dst1 = reinterpret_cast<uint4*>(base_out + PF_STRIDE) + off_v4;
        for (u32 i = tid; i < n_v4; i += 256u) {
            trellis::store_cs_v4(dst0 + i, reinterpret_cast<const uint4*>(btab[0])[i]);
            trellis::store_cs_v4(dst1 + i, reinterpret_cast<const uint4*>(btab[1])[i]);
        }
    }
}
#endif

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 2
constexpr u32 PF_FC1_EP_TI = (PF_NT <= 2u) ? 1u : 2u;
template <u32 WW> union alignas(16) pf_fc1_smem {
#if defined(PF_FUSE_PREP)
    struct { u32 btab[2][PF_STRIDE]; u32 wtiles[pf_wt_db<WW> ? 2u : 1u][WW]; u32 rids[PF_BM]; } k;
#else
    PF_K_SMEM(WW)
#endif
    struct { u32 prep_out[PF_STRIDE]; float g[8u * PF_FC1_EP_TI][132], u[8u * PF_FC1_EP_TI][132]; } ep;
};
struct pf_fc1_tile { u32 c, t, b, raw, g_ek, u_ek; u16 nr; u8 active_ti; bool keep_l2; const u8 *g_mat, *u_mat; const u32* xslot; };
static __device__ __forceinline__ bool pf_fc1_start(
    const void* xpre_f, const u32* meta, const u8* gate_w, const u8* up_w, u32 rows, u32 hidden, u32 ffn,
    u32 count, u32 first, u32 gk2, u32 uk2, pf_fc1_tile& pt) {
    u32 chunks = ffn >> 7u, num_t = meta[0]; pt.t = blockIdx.y;
#if defined(PF_FC1_DUAL)
    pt.c = blockIdx.x << 1u;
#else
    pt.c = blockIdx.x;
#endif
    if (pt.c >= chunks || pt.t >= num_t) return false;
    const u32* td = meta + 1u + 3u * pt.t; u32 nr = td[2]; pt.b = td[0];
    if (pt.b >= count || nr == 0u) return false;
    (void)first; pt.raw = pt.b; pt.nr = u16(nr); pt.active_ti = u8((nr + 7u) >> 3u);
    pt.keep_l2 = (pt.t + 1u < num_t && td[3] == pt.b) || (pt.t > 0u && td[-3] == pt.b);
    if (threadIdx.x == 0u && pt.c == 0u && (pt.t == 0u || td[-3] != pt.b)) {
        if (gk2 != 0u) trellis::note_hit(gate_w, pt.b);
        if (uk2 != 0u) trellis::note_hit(up_w, pt.b);
    }
    pt.g_mat = pf_mat(gate_w, ffn, hidden, gk2, pt.b, pt.g_ek);
    pt.u_mat = pf_mat(up_w, ffn, hidden, uk2, pt.b, pt.u_ek);
#if defined(PF_FUSE_PREP)
    (void)xpre_f; pt.xslot = meta + 1u + 3u * min(rows, (rows / PF_BM) + count + 1u) + td[1];
#else
    (void)rows; pt.xslot = reinterpret_cast<const u32*>(xpre_f) + u64(pt.t) * (hidden >> 7u) * 2ull * PF_STRIDE;
#endif
    return true;
}
template <u32 WW>
static __device__ __forceinline__ void pf_fc1_epilogue(
    const float ag[PF_NT][4], const float au[PF_NT][4], const float* gate_sv, const float* up_sv,
    const float* down_su, float* down_pre, const pf_fc1_tile& pt, u32 c, u32 ffn, u32 flags, float up_cap,
    float gate_cap, u32 tid, u32 j, u32 lane, pf_fc1_smem<WW>& sm) {
    prim::block_sync();
    u32 chunks = ffn >> 7u, off_c = (c << 7u) + (lane << 2u); u64 ev_off = u64(pt.raw) * ffn + off_c;
    float gsv[4], usv[4], dsu[4];
    trellis::load4(gate_sv + ev_off, gsv); trellis::load4(up_sv + ev_off, usv); trellis::load4(down_su + ev_off, dsu);
    bool up_soft = (flags & PF_UP_SOFTCAP) != 0u, up_clamp = (flags & PF_UP_CLAMP) != 0u, up_bf16 = (flags & PF_UP_Y_BF16) != 0u;
    bool gate_soft = (flags & PF_GATE_SOFTCAP) != 0u, gate_clamp = (flags & PF_GATE_CLAMP) != 0u, inner_bf16 = (flags & PF_INNER_BF16) != 0u;
    float inv_ucap = up_soft ? (1.0f / up_cap) : 0.0f, inv_gcap = gate_soft ? (1.0f / gate_cap) : 0.0f;
    u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;
#pragma unroll
    for (u32 ti0 = 0u; ti0 < PF_NT; ti0 += PF_FC1_EP_TI) {
        if (ti0 >= pt.active_ti) break;
        if (ti0 > 0u) prim::block_sync();
#pragma unroll
        for (u32 dt = 0u; dt < PF_FC1_EP_TI; dt++) {
            u32 ti = ti0 + dt, lr = (dt << 3u) + rc;
            if (ti < pt.active_ti) {
                sm.ep.g[lr][col] = ag[ti][0]; sm.ep.g[lr][col + 8u] = ag[ti][2]; sm.ep.g[lr + 1u][col] = ag[ti][1]; sm.ep.g[lr + 1u][col + 8u] = ag[ti][3];
                sm.ep.u[lr][col] = au[ti][0]; sm.ep.u[lr][col + 8u] = au[ti][2]; sm.ep.u[lr + 1u][col] = au[ti][1]; sm.ep.u[lr + 1u][col + 8u] = au[ti][3];
            }
        }
        prim::block_sync();
#pragma unroll
        for (u32 dt = 0u; dt < PF_FC1_EP_TI; dt++) {
            u32 ti = ti0 + dt; if (ti >= pt.active_ti) continue;
            u32 lr = (dt << 3u) + j, r = (ti << 3u) + j; float a[4] = {};
            if (r < pt.nr) {
                float gv[4], uv[4];
                trellis::load4(&sm.ep.g[lr][lane << 2u], gv); trellis::load4(&sm.ep.u[lr][lane << 2u], uv);
                trellis::wht128(gv, trellis::INV_SQRT128); trellis::wht128(uv, trellis::INV_SQRT128);
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    float gs = gv[i] * gsv[i], us = uv[i] * usv[i];
                    if (up_soft) us = up_cap * tanhf(us * inv_ucap); else if (up_clamp) us = fminf(fmaxf(us, -up_cap), up_cap);
                    if (up_bf16) us = prim::round_bf16(us);
                    float act;
                    if (gate_soft) { float half = (gate_cap * tanhf(gs * inv_gcap)) * 0.5f; act = (half + half * tanhf(0.5f * gs)) * us; }
                    else if (gate_clamp) { float t = fminf(gs, gate_cap); act = (t / (1.0f + expf(-t))) * us; }
                    else act = (gs * __frcp_rn(1.0f + __expf(-gs))) * us;
                    if (inner_bf16) act = prim::round_bf16(act);
                    a[i] = act * dsu[i];
                }
                trellis::wht128(a, trellis::INV_SQRT128);
            }
            pf_store_frag(sm.ep.prep_out + ti * PF_TILE, j, lane, r < pt.nr, a);
        }
    }
    prim::block_sync();
    uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<u32*>(down_pre) + (u64(pt.t) * chunks + c) * PF_STRIDE);
    const uint4* src = reinterpret_cast<const uint4*>(sm.ep.prep_out);
    for (u32 i = tid; i < pt.active_ti * (PF_TILE >> 2u); i += 256u) dst[i] = src[i];
}

#if defined(PF_FUSE_PREP)
static __device__ __forceinline__ void pf_prep_blk(
    const void* x, const float* gate_su, const float* up_su, const void* signs_in, const u32* rids,
    u32 raw, u32 hidden, u32 blk, u32 nr, u32 active_ti, u32 pflags, u32 j, u32 lane, u32* btab0, u32* btab1) {
    bool x_bf16 = (pflags & PF_X_BF16) != 0u, has_sg = (pflags & PF_HAS_SIGNS_IN) != 0u, x_rnd = has_sg && ((pflags & PF_X_ROUND_BF16) != 0u);
    u32 col = (blk << 7u) + (lane << 2u);
#if defined(PF_FC1_DUAL)
    float gsu[4], usu[4]; pf_load_su(gate_su, up_su, signs_in, raw, hidden, col, pflags, has_sg, x_rnd, gsu, usu);
#endif
    u32 tot_ti = (PF_MX8 && PF_NT > 4u) ? ((active_ti + 1u) & ~1u) : active_ti;
    for (u32 ti = 0u; ti < tot_ti; ti++) {
        u32 lr = (ti << 3u) + j; float xv[4] = {}, v[4] = {};
        if (lr < nr) {
            pf_load_x(x, signs_in, rids[lr], hidden, col, pflags, x_bf16, x_rnd, xv);
#if defined(PF_FC1_DUAL)
            pf_scale_rot(xv, gsu, v);
#else
            float su[4]; pf_load_su1(gate_su, signs_in, raw, hidden, col, pflags, has_sg, x_rnd, su); pf_scale_rot(xv, su, v);
#endif
        }
        pf_store_frag(btab0 + ti * PF_TILE, j, lane, lr < nr, v);
        if (lr < nr) {
#if defined(PF_FC1_DUAL)
            pf_scale_rot(xv, usu, v);
#else
            float su[4]; pf_load_su1(up_su, signs_in, raw, hidden, col, pflags, has_sg, x_rnd, su); pf_scale_rot(xv, su, v);
#endif
        }
        pf_store_frag(btab1 + ti * PF_TILE, j, lane, lr < nr, v);
    }
}
#define PF_FP_P , const void* x_in, const float* gate_su, const float* up_su, const void* signs_in, u32 repeat, u32 pflags
#define PF_FP_A , xpre_f, gate_su, up_su, signs_in, repeat, pflags
#define PF_FP_G , const float* gate_su, const float* up_su, const void* signs_in, u32 repeat, u32 pflags
#else
#define PF_FP_P
#define PF_FP_A
#define PF_FP_G
#endif

template <u32 K2, u32 BOOK, u32 WW>
static __device__ __forceinline__ void pf_fc1_interleaved(
    const u8* gate_w, const u8* up_w, const float* gate_sv, const float* up_sv,
    const float* down_su, float* down_pre, u32 hidden, u32 ffn, u32 flags, float up_cap,
    float gate_cap, const pf_fc1_tile& pt, pf_fc1_smem<WW>& sm PF_FP_P) {
    constexpr u32 TB = 16u * K2;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, nblk = hidden >> 7u;
    bool g_in = (trellis::word(gate_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    bool u_in = (trellis::word(up_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 g_stride = (g_in ? u64(ffn >> 1u) : 64ull) * u64(TB), u_stride = (u_in ? u64(ffn >> 1u) : 64ull) * u64(TB);
    const u8* g_base = pt.g_mat + (g_in ? (u64(pt.c) * 64u) : (u64(pt.c) * (hidden >> 1u))) * TB;
    const u8* u_base = pt.u_mat + (u_in ? (u64(pt.c) * 64u) : (u64(pt.c) * (hidden >> 1u))) * TB;
    bool g_aln = (reinterpret_cast<u64>(pt.g_mat) & 15ull) == 0ull, u_aln = (reinterpret_cast<u64>(pt.u_mat) & 15ull) == 0ull;
    trellis::word_map wm = trellis::book_map<K2, BOOK, PF_MX8 != 0>(lane);
    float ag[PF_NT][4] = {}, au[PF_NT][4] = {};
    u32 pref[trellis::blk_regs<K2>];
    u64 wpol = pf_wpol(pt.keep_l2);
#if defined(PF_FUSE_PREP)
#ifdef PF_FC1_DUAL
    static_assert(pf_wt_db<WW>, "PF_FC1_DUAL requires double-buffered wtiles");
    float ag1[PF_NT][4] = {}, au1[PF_NT][4] = {};
    bool has1 = (pt.c + 1u) < (ffn >> 7u);
    u64 g_cstep = (g_in ? 64ull : u64(hidden >> 1u)) * u64(TB), u_cstep = (u_in ? 64ull : u64(hidden >> 1u)) * u64(TB);
    u32 pref1[trellis::blk_regs<K2>];
#endif
    if (tid < pt.nr) sm.k.rids[tid] = pt.xslot[tid] / repeat;
    pf_ld_w<K2>(g_base, tid, g_aln, pt.keep_l2, wpol, pref);
#ifdef PF_FC1_DUAL
    if (has1) pf_ld_w<K2>(g_base + g_cstep, tid, g_aln, pt.keep_l2, wpol, pref1);
#endif
    prim::block_sync();
    pf_prep_blk(x_in, gate_su, up_su, signs_in, sm.k.rids, pt.raw, hidden, 0u, pt.nr, pt.active_ti, pflags, j, lane, sm.k.btab[0], sm.k.btab[1]);
    u32 *wg = sm.k.wtiles[0], *wu = sm.k.wtiles[pf_wt_db<WW> ? 1u : 0u];
    trellis::blk_store_k2<K2>(pref, tid, wg); prim::block_sync();
    for (u32 blk = 0u; blk < nblk; blk++) {
#ifdef PF_FC1_DUAL
        if (has1) {
            pf_ld_w<K2>(u_base, tid, u_aln, pt.keep_l2, wpol, pref); pf_run_mma<K2, BOOK>(wg, sm.k.btab[0], j, lane, pt.active_ti, wm, ag);
            trellis::blk_store_k2<K2>(pref1, tid, wu); prim::block_sync();
            pf_ld_w<K2>(u_base + u_cstep, tid, u_aln, pt.keep_l2, wpol, pref1); pf_run_mma<K2, BOOK>(wu, sm.k.btab[0], j, lane, pt.active_ti, wm, ag1);
            trellis::blk_store_k2<K2>(pref, tid, wg); prim::block_sync();
            if (blk + 1u < nblk) { g_base += g_stride; u_base += u_stride; pf_ld_w<K2>(g_base, tid, g_aln, pt.keep_l2, wpol, pref); }
            pf_run_mma<K2, BOOK>(wg, sm.k.btab[1], j, lane, pt.active_ti, wm, au);
            trellis::blk_store_k2<K2>(pref1, tid, wu); prim::block_sync();
            if (blk + 1u < nblk) pf_ld_w<K2>(g_base + g_cstep, tid, g_aln, pt.keep_l2, wpol, pref1);
            pf_run_mma<K2, BOOK>(wu, sm.k.btab[1], j, lane, pt.active_ti, wm, au1);
        } else
#endif
        {
            pf_ld_w<K2>(u_base, tid, u_aln, pt.keep_l2, wpol, pref);
            pf_run_mma<K2, BOOK>(wg, sm.k.btab[0], j, lane, pt.active_ti, wm, ag);
            if constexpr (!pf_wt_db<WW>) prim::block_sync();
            trellis::blk_store_k2<K2>(pref, tid, wu); prim::block_sync();
            if constexpr (pf_wt_db<WW>) {
                if (blk + 1u < nblk) { g_base += g_stride; u_base += u_stride; pf_ld_w<K2>(g_base, tid, g_aln, pt.keep_l2, wpol, pref); }
            }
            pf_run_mma<K2, BOOK>(wu, sm.k.btab[1], j, lane, pt.active_ti, wm, au);
        }
        if (blk + 1u < nblk) {
            prim::block_sync();
            pf_prep_blk(x_in, gate_su, up_su, signs_in, sm.k.rids, pt.raw, hidden, blk + 1u, pt.nr, pt.active_ti, pflags, j, lane, sm.k.btab[0], sm.k.btab[1]);
            if constexpr (pf_wt_db<WW>) trellis::blk_store_k2<K2>(pref, tid, wg);
            if constexpr (!pf_wt_db<WW>) { g_base += g_stride; u_base += u_stride; pf_ld_w<K2>(g_base, tid, g_aln, pt.keep_l2, wpol, pref); trellis::blk_store_k2<K2>(pref, tid, wg); }
            prim::block_sync();
        }
    }
#else
    pf_cp_btab(sm.k.btab[0], pt.xslot, tid, pt.active_ti); pf_ld_w<K2>(g_base, tid, g_aln, pt.keep_l2, wpol, pref);
    if constexpr (pf_wt_db<WW>) {
        trellis::blk_store_k2<K2>(pref, tid, sm.k.wtiles[0]); matmul::cp_wait0(); prim::block_sync();
        for (u32 blk = 0u; blk < nblk; blk++) {
            pf_cp_btab(sm.k.btab[1], pt.xslot + (u64(blk) * 2ull + 1ull) * PF_STRIDE, tid, pt.active_ti);
            pf_ld_w<K2>(u_base, tid, u_aln, pt.keep_l2, wpol, pref);
            pf_run_mma<K2, BOOK>(sm.k.wtiles[0], sm.k.btab[0], j, lane, pt.active_ti, wm, ag);
            trellis::blk_store_k2<K2>(pref, tid, sm.k.wtiles[1]); matmul::cp_wait0(); prim::block_sync();
            if (blk + 1u < nblk) {
                g_base += g_stride; u_base += u_stride;
                pf_cp_btab(sm.k.btab[0], pt.xslot + u64(blk + 1u) * 2ull * PF_STRIDE, tid, pt.active_ti);
                pf_ld_w<K2>(g_base, tid, g_aln, pt.keep_l2, wpol, pref);
            }
            pf_run_mma<K2, BOOK>(sm.k.wtiles[1], sm.k.btab[1], j, lane, pt.active_ti, wm, au);
            if (blk + 1u < nblk) { trellis::blk_store_k2<K2>(pref, tid, sm.k.wtiles[0]); matmul::cp_wait0(); prim::block_sync(); }
        }
    } else {
        for (u32 blk = 0u; blk < nblk; blk++) {
            u32* wg = sm.k.wtiles[0]; trellis::blk_store_k2<K2>(pref, tid, wg);
            pf_cp_btab(sm.k.btab[1], pt.xslot + (u64(blk) * 2ull + 1ull) * PF_STRIDE, tid, pt.active_ti);
            matmul::cp_wait1(); prim::block_sync();
            pf_ld_w<K2>(u_base, tid, u_aln, pt.keep_l2, wpol, pref); pf_run_mma<K2, BOOK>(wg, sm.k.btab[0], j, lane, pt.active_ti, wm, ag);
            prim::block_sync(); trellis::blk_store_k2<K2>(pref, tid, wg);
            if (blk + 1u < nblk) { pf_cp_btab(sm.k.btab[0], pt.xslot + u64(blk + 1u) * 2ull * PF_STRIDE, tid, pt.active_ti); matmul::cp_wait1(); }
            else matmul::cp_wait0();
            prim::block_sync();
            if (blk + 1u < nblk) { g_base += g_stride; u_base += u_stride; pf_ld_w<K2>(g_base, tid, g_aln, pt.keep_l2, wpol, pref); }
            pf_run_mma<K2, BOOK>(wg, sm.k.btab[1], j, lane, pt.active_ti, wm, au);
            if (blk + 1u < nblk) prim::block_sync();
        }
    }
#endif
    trellis::scale_acc<BOOK, PF_NT>(ag); trellis::scale_acc<BOOK, PF_NT>(au);
    pf_fc1_epilogue(ag, au, gate_sv, up_sv, down_su, down_pre, pt, pt.c, ffn, flags, up_cap, gate_cap, tid, j, lane, sm);
#if defined(PF_FUSE_PREP) && defined(PF_FC1_DUAL)
    if (has1) {
        trellis::scale_acc<BOOK, PF_NT>(ag1); trellis::scale_acc<BOOK, PF_NT>(au1);
        pf_fc1_epilogue(ag1, au1, gate_sv, up_sv, down_su, down_pre, pt, pt.c + 1u, ffn, flags, up_cap, gate_cap, tid, j, lane, sm);
    }
#endif
}

template <u32 K2, u32 BOOK, u32 WW> static __device__ __forceinline__ void pf_fc1_half(
    const u32* xslot, const u8* w, const u8* mat, u32 hidden, u32 ffn, u32 c, u32 slot_id,
    u32 active_ti, u32 tid, u32 j, u32 lane, pf_fc1_smem<WW>& sm, float acc[PF_NT][4]) {
    constexpr u32 TB = 16u * K2; u32 nblk = hidden >> 7u;
    bool in_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE, aln = (reinterpret_cast<u64>(mat) & 15ull) == 0ull;
    u64 stride = (in_side ? u64(ffn >> 1u) : 64ull) * u64(TB);
    const u8* base = mat + (in_side ? (u64(c) * 64u) : (u64(c) * (hidden >> 1u))) * TB;
    trellis::word_map wm = trellis::book_map<K2, BOOK, PF_MX8 != 0>(lane);
    u32 pref[trellis::blk_regs<K2>], *wt = sm.k.wtiles[0];
    pf_cp_btab<false>(sm.k.btab[0], xslot + u64(slot_id) * PF_STRIDE, tid, active_ti);
    trellis::blk_load_k2<K2, PF_HALF_EVICT>(base, tid, aln, pref);
    for (u32 blk = 0u; blk < nblk; blk++) {
        u32 cur = blk & 1u; trellis::blk_store_k2<K2>(pref, tid, wt);
        if (blk + 1u < nblk) { pf_cp_btab<false>(sm.k.btab[cur ^ 1u], xslot + (u64(blk + 1u) * 2ull + slot_id) * PF_STRIDE, tid, active_ti); matmul::cp_wait1(); }
        else matmul::cp_wait0();
        prim::block_sync();
        if (blk + 1u < nblk) { base += stride; trellis::blk_load_k2<K2, PF_HALF_EVICT>(base, tid, aln, pref); }
        pf_run_mma<K2, BOOK, false>(wt, sm.k.btab[cur], j, lane, active_ti, wm, acc);
        if (blk + 1u < nblk) prim::block_sync();
    }
    trellis::scale_acc<BOOK, PF_NT>(acc);
}
#define PF_HALF_P const u32* xslot, const u8* w, const u8* mat, u32 hidden, u32 ffn, u32 c, u32 slot_id, u32 k2, u32 active_ti, u32 tid, u32 j, u32 lane, pf_fc1_smem<trellis::runtime_words>& sm, float acc[PF_NT][4]
#define PF_HALF_A xslot, w, mat, hidden, ffn, c, slot_id, active_ti, tid, j, lane, sm, acc
template <u32 BOOK> static __device__ __forceinline__ void pf_fc1_bits(PF_HALF_P) {
    if (k2 == 4u) pf_fc1_half<4u, BOOK, trellis::runtime_words>(PF_HALF_A); else if (k2 == 6u) pf_fc1_half<6u, BOOK, trellis::runtime_words>(PF_HALF_A); else if (k2 == 8u) pf_fc1_half<8u, BOOK, trellis::runtime_words>(PF_HALF_A); else __trap();
}
#define PF_FC1_ARGS const void* xpre_f, const u32* meta, const u8* gate_w, const float* gate_sv, const u8* up_w, const float* up_sv, const float* down_su, float* down_pre, u32 rows, u32 hidden, u32 ffn, u32 count, u32 first, u32 gk2, u32 gbook, u32 uk2, u32 ubook, u32 flags, float up_cap, float gate_cap PF_FP_G
#define PF_FC1_FAST(NAME, K2, BOOK, WW) extern "C" __global__ __launch_bounds__(PF_THREADS, PF_FC1_BLK) void NAME(PF_FC1_ARGS) { (void)gk2; (void)gbook; (void)uk2; (void)ubook; pf_fc1_tile pt; if (!pf_fc1_start(xpre_f, meta, gate_w, up_w, rows, hidden, ffn, count, first, K2, K2, pt)) return; __shared__ pf_fc1_smem<WW> sm; pf_fc1_interleaved<K2, BOOK, WW>(gate_w, up_w, gate_sv, up_sv, down_su, down_pre, hidden, ffn, flags, up_cap, gate_cap, pt, sm PF_FP_A); }
#if !defined(PF_FUSE_PREP)
#define PF_PR_P const u8* gate_w, const u8* up_w, const float* gate_sv, const float* up_sv, const float* down_su, float* down_pre, u32 hidden, u32 ffn, u32 flags, float up_cap, float gate_cap, const pf_fc1_tile& pt, pf_fc1_smem<trellis::runtime_words>& sm
#define PF_PR_A gate_w, up_w, gate_sv, up_sv, down_su, down_pre, hidden, ffn, flags, up_cap, gate_cap, pt, sm
template <u32 K2, u32 BOOK = trellis::BOOK_PMCGX> static __device__ __noinline__ void pf_fc1_pair(PF_PR_P) { pf_fc1_interleaved<K2, BOOK, trellis::runtime_words>(PF_PR_A); }
template <u32 BOOK> static __device__ __forceinline__ void pf_fc1_pair_go(PF_PR_P) {
    #define PF_P(K2) pf_fc1_pair<K2, BOOK>(PF_PR_A)
    if constexpr (!PF_MX8 && (BOOK == trellis::BOOK_PMUL1X_F16 || trellis::e4m3_pair(BOOK))) { if (pt.g_ek == 3u) { PF_P(3u); return; } if (pt.g_ek == 5u) { PF_P(5u); return; } }
    if (pt.g_ek == 4u) PF_P(4u); else if (pt.g_ek == 6u) PF_P(6u); else if (pt.g_ek == 8u) PF_P(8u); else __trap();
    #undef PF_P
}
#if defined(PF_K2_BOOK)
#define PF_K2B_ATTR __forceinline__
#else
#define PF_K2B_ATTR __noinline__
#endif
template <u32 BOOK> static __device__ PF_K2B_ATTR void pf_fc1_k2b(PF_HALF_P) {
    if constexpr (BOOK == trellis::BOOK_PMUL1X_F16 || trellis::e4m3_pair(BOOK)) { if (k2 == 3u) { pf_fc1_half<3u, BOOK, trellis::runtime_words>(PF_HALF_A); return; } if (k2 == 5u) { pf_fc1_half<5u, BOOK, trellis::runtime_words>(PF_HALF_A); return; } }
    pf_fc1_bits<BOOK>(xslot, w, mat, hidden, ffn, c, slot_id, k2, active_ti, tid, j, lane, sm, acc);
}
template <u32 BOOK, bool K2B> static __device__ __forceinline__ void pf_fc1_same_book(PF_PR_P) {
    if (pt.g_ek == pt.u_ek) { pf_fc1_pair_go<BOOK>(PF_PR_A); return; }
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u; float ag[PF_NT][4] = {}, au[PF_NT][4] = {};
    if constexpr (K2B) {
        pf_fc1_k2b<BOOK>(pt.xslot, gate_w, pt.g_mat, hidden, ffn, pt.c, 0u, pt.g_ek, pt.active_ti, tid, j, lane, sm, ag); prim::block_sync();
        pf_fc1_k2b<BOOK>(pt.xslot, up_w, pt.u_mat, hidden, ffn, pt.c, 1u, pt.u_ek, pt.active_ti, tid, j, lane, sm, au);
    } else {
        pf_fc1_bits<BOOK>(pt.xslot, gate_w, pt.g_mat, hidden, ffn, pt.c, 0u, pt.g_ek, pt.active_ti, tid, j, lane, sm, ag); prim::block_sync();
        pf_fc1_bits<BOOK>(pt.xslot, up_w, pt.u_mat, hidden, ffn, pt.c, 1u, pt.u_ek, pt.active_ti, tid, j, lane, sm, au);
    }
    pf_fc1_epilogue(ag, au, gate_sv, up_sv, down_su, down_pre, pt, pt.c, ffn, flags, up_cap, gate_cap, tid, j, lane, sm);
}
#endif
#define PF_FC1_PROLOGUE(GK2, UK2) __shared__ pf_fc1_tile pt; __shared__ bool ok; if (threadIdx.x == 0u) ok = pf_fc1_start(xpre_f, meta, gate_w, up_w, rows, hidden, ffn, count, first, GK2, UK2, pt); prim::block_sync(); if (!ok) return; __shared__ pf_fc1_smem<trellis::runtime_words> sm;

#if !defined(PF_ONLY_K2_GEN)

#define PF_FC1_BOOK(NAME, BOOK) extern "C" __global__ __launch_bounds__(PF_THREADS, PF_FC1_BLK) void PF_FN(NAME)(PF_FC1_ARGS) { (void)rows; (void)gbook; (void)ubook; PF_FC1_PROLOGUE(gk2, uk2) pf_fc1_same_book<BOOK, false>(PF_PR_A); }
#if defined(PF_ONLY_BOOK) && PF_ONLY_BOOK == 0 && defined(PF_ONLY_K2)
PF_FC1_FAST(PF_XFN(PF_NAME3(PF_FC1_PFX, PF_NAME2(k, PF_ONLY_K), _mcg)), PF_ONLY_K2, trellis::BOOK_MCG, 256u * PF_ONLY_K2)
#endif
#if defined(PF_ONLY_BOOK) && PF_ONLY_BOOK == 2 && defined(PF_ONLY_K2)
PF_FC1_FAST(PF_XFN(PF_NAME2(PF_FC1_PFX, PF_NAME2(k, PF_ONLY_K))), PF_ONLY_K2, trellis::BOOK_PMCGX, 256u * PF_ONLY_K2)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 2 && !defined(PF_ONLY_K2))
#if defined(PF_FUSE_PREP)
#error "PF_FUSE_PREP requires a uniform PF_FC1_FAST entry"
#endif
PF_FC1_BOOK(pf_fc1_pmcgx, trellis::BOOK_PMCGX)
#endif
#if defined(PF_ONLY_BOOK) && PF_ONLY_BOOK == 1 && defined(PF_ONLY_K2)
PF_FC1_FAST(PF_XFN(PF_NAME3(PF_FC1_PFX, PF_NAME2(k, PF_ONLY_K), _mul1)), PF_ONLY_K2, trellis::BOOK_MUL1, 256u * PF_ONLY_K2)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 1 && !defined(PF_ONLY_K2))
#if defined(PF_FUSE_PREP)
#error "PF_FUSE_PREP requires a uniform PF_FC1_FAST entry"
#endif
PF_FC1_BOOK(pf_fc1_mul1, trellis::BOOK_MUL1)
#endif
#undef PF_FC1_BOOK
#ifdef PF_PMUL_BK
PF_FC1_FAST(PF_XFN(PF_NAME3(PF_FC1_PFX, PF_K_TAG, PF_PMUL_SFX)), PF_ONLY_K2, PF_PMUL_BK, 256u * PF_ONLY_K2)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 0 && !defined(PF_ONLY_K2))
#if defined(PF_FUSE_PREP)
#error "PF_FUSE_PREP requires a uniform PF_FC1_FAST entry"
#endif
// Fused gate+up+SwiGLU for generic integer-bit trellis codebooks.
extern "C" __global__ __launch_bounds__(PF_THREADS, PF_FC1_BLK) void PF_FN(pf_fc1_gen)(PF_FC1_ARGS) {
    (void)rows; PF_FC1_PROLOGUE(gk2, uk2)
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u; float ag[PF_NT][4] = {}, au[PF_NT][4] = {};
    #define PF_GB(B) pf_fc1_bits<B>(pt.xslot, gate_w, pt.g_mat, hidden, ffn, pt.c, 0u, pt.g_ek, pt.active_ti, tid, j, lane, sm, ag)
    #define PF_UB(B) pf_fc1_bits<B>(pt.xslot, up_w, pt.u_mat, hidden, ffn, pt.c, 1u, pt.u_ek, pt.active_ti, tid, j, lane, sm, au)
    PF_W4_BOOKS(gbook, PF_GB); prim::block_sync(); PF_W4_BOOKS(ubook, PF_UB);
    #undef PF_UB
    #undef PF_GB
    pf_fc1_epilogue(ag, au, gate_sv, up_sv, down_su, down_pre, pt, pt.c, ffn, flags, up_cap, gate_cap, tid, j, lane, sm);
}
#endif
#elif !PF_MX8
#if defined(PF_K2_BOOK) && defined(PF_K2_BITS)
PF_FC1_FAST(PF_FC1_NAME(k2), PF_K2_BITS, PF_K2_BOOK, 256u * PF_K2_BITS)
#else
#if defined(PF_FUSE_PREP)
#error "PF_FUSE_PREP requires a uniform PF_FC1_FAST entry"
#endif
// Fused gate+up+SwiGLU for half-bit and pmul1x_f16 codebooks.
extern "C" __global__ __launch_bounds__(PF_THREADS, PF_FC1_BLK) void pf_fc1_k2(PF_FC1_ARGS) {
    (void)rows; PF_FC1_PROLOGUE(gk2, uk2)
#if defined(PF_K2_BOOK)
    (void)gbook; (void)ubook; pf_fc1_same_book<PF_K2_BOOK, true>(PF_PR_A);
#else
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u; float ag[PF_NT][4] = {}, au[PF_NT][4] = {};
    #define PF_H(B, W, M, S, K, A) pf_fc1_k2b<B>(pt.xslot, W, M, hidden, ffn, pt.c, S, K, pt.active_ti, tid, j, lane, sm, A)
    #define PF_B(B, W, M, S, K, A) pf_fc1_bits<B>(pt.xslot, W, M, hidden, ffn, pt.c, S, K, pt.active_ti, tid, j, lane, sm, A)
    #define PF_RUN(BK, W, M, S, K, A) if ((BK) == trellis::BOOK_PMUL1X_F16) PF_H(trellis::BOOK_PMUL1X_F16, W, M, S, K, A); else if ((BK) == trellis::BOOK_PMCGX) PF_H(trellis::BOOK_PMCGX, W, M, S, K, A); else if ((BK) == trellis::BOOK_PMUL1X) PF_H(trellis::BOOK_PMUL1X, W, M, S, K, A); else if ((BK) == trellis::BOOK_MUL1) PF_B(trellis::BOOK_MUL1, W, M, S, K, A); else PF_B(trellis::BOOK_MCG, W, M, S, K, A)
    PF_RUN(gbook, gate_w, pt.g_mat, 0u, pt.g_ek, ag); prim::block_sync(); PF_RUN(ubook, up_w, pt.u_mat, 1u, pt.u_ek, au);
    #undef PF_RUN
    #undef PF_B
    #undef PF_H
    pf_fc1_epilogue(ag, au, gate_sv, up_sv, down_su, down_pre, pt, pt.c, ffn, flags, up_cap, gate_cap, tid, j, lane, sm);
#endif
}
#endif
#endif
#endif

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 3 || PF_ONLY_KIND == 4
constexpr u32 PF_DOWN_EP_ROWS = (PF_BM < 32u) ? PF_BM : 32u, PF_DOWN_EP_TI = PF_DOWN_EP_ROWS >> 3u;
template <u32 WW, bool DUAL = true>
constexpr bool pf_dn_wt_db = (PF_MX8 != 0 && !DUAL && (2u * PF_STRIDE + 2u * WW) * 4u > 32768u) ? false : pf_wt_db<WW>;
template <u32 WW, bool DUAL = true> union alignas(16) pf_down_smem { struct { u32 btab[2][PF_STRIDE]; u32 wtiles[pf_dn_wt_db<WW, DUAL> ? 2u : 1u][WW]; } k; struct { float out[PF_DOWN_EP_ROWS][132]; u32 rids[PF_BM]; float wts[PF_BM]; } e; };
struct pf_down_tile { u32 ob0, t, b, raw, nr, active_ti, ek, num_t; bool has1, keep_l2, off, in_grid; const u8* mat; const u32* rids; };
template <bool DUAL> static __device__ __forceinline__ bool pf_down_start(
    const u32* meta, const u8* down_w, u32 rows, u32 n, u32 ffn, u32 count, u32 first, u32 dk2, u32 flags, pf_down_tile& pt) {
    u32 n_ob = n >> 7u, across = DUAL ? ((n_ob + 1u) >> 1u) : n_ob, num_t = meta[0], bx;
    pt.off = false; pt.nr = 0u; pt.num_t = num_t; pt.in_grid = false;
    if (!pf_order_tile(across, num_t, flags, bx, pt.t)) return false;
    pt.in_grid = true;
    pt.ob0 = DUAL ? (bx << 1u) : bx; pt.has1 = DUAL && ((pt.ob0 + 1u) < n_ob);
    u32 max_t = min(rows, (rows / PF_BM) + count + 1u);
    const u32* td = meta + 1u + 3u * pt.t;
    pt.b = td[0]; pt.nr = td[2]; pt.rids = meta + 1u + 3u * max_t + td[1];
    if ((pt.off = pt.b >= count) || pt.nr == 0u) return false;
    (void)first; pt.raw = pt.b; pt.active_ti = (pt.nr + 7u) >> 3u; pt.keep_l2 = (pt.t + 1u < num_t && td[3] == pt.b);
    if (dk2 != 0u && threadIdx.x == 0u && pt.ob0 == 0u && (pt.t == 0u || td[-3] != pt.b)) trellis::note_hit(down_w, pt.b);
    pt.mat = pf_mat(down_w, n, ffn, dk2, pt.b, pt.ek);
    return true;
}
template <u32 WW, bool DUAL> static __device__ __forceinline__ void pf_down_epilogue(
    const float acc[PF_NT][4], const float* down_sv, const void* signs_out, float* out, u32 ob,
    u32 nr, u32 raw, u32 n, u32 flags, u32 j, u32 lane, pf_down_smem<WW, DUAL>& sm, const pf_order& o) {
    bool order = (flags & PF_ORDER) != 0u, down_bf16 = (flags & PF_DOWN_Y_BF16) != 0u, fcast = !order && (flags & PF_FCAST) != 0u;
    if (fcast) pf_cast_wait(o, ob, n);
    u32 base_col = (ob << 7u) + (lane << 2u), col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;
    u64 fcast_off = fcast ? (u64(ob) * (o.rows / o.k_top) * 128ull + (lane << 2u)) : 0ull;
    float sc[4]; trellis::load4(down_sv + u64(raw) * n + base_col, sc);
    if ((flags & PF_HAS_SIGNS_OUT) != 0u) {
        float sg[4]; trellis::load_e4_as(signs_out, base_col, (flags & PF_SIGNS_OUT_BF16) != 0u, sg);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) sc[i] *= sg[i];
    }
    constexpr u32 HALVES = (PF_NT > 4u) ? 2u : 1u;
    for (u32 half = 0u; half < HALVES; half++) {
        u32 r_off = half << 5u; if (r_off >= nr) break;
        u32 cnt = min(PF_DOWN_EP_ROWS, nr - r_off); prim::block_sync();
#pragma unroll
        for (u32 ti = 0u; ti < PF_DOWN_EP_TI; ti++) {
            u32 lr = (ti << 3u) + rc;
            sm.e.out[lr][col] = acc[(half << 2u) + ti][0]; sm.e.out[lr][col + 8u] = acc[(half << 2u) + ti][2];
            sm.e.out[lr + 1u][col] = acc[(half << 2u) + ti][1]; sm.e.out[lr + 1u][col + 8u] = acc[(half << 2u) + ti][3];
        }
        prim::block_sync();
        for (u32 r = j; r < cnt; r += 8u) {
            u32 sr = r_off + r, tok = sm.e.rids[sr]; float wt = sm.e.wts[sr], v[4];
            trellis::load4(&sm.e.out[r][lane << 2u], v); trellis::wht128(v, trellis::INV_SQRT128);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) { v[i] *= sc[i]; if (down_bf16) v[i] = prim::round_bf16(v[i]); }
            float r0 = v[0] * wt, r1 = v[1] * wt, r2 = v[2] * wt, r3 = v[3] * wt;
            if (order) { pf_order_st(o.pick + (u64(ob) * o.rows + tok) * 128u + (lane << 2u), make_float4(r0, r1, r2, r3)); continue; }
            float* dst = fcast ? (o.pick + fcast_off + u64(tok) * 128ull) : (out + u64(tok) * n + base_col);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "f"(r0), "f"(r1), "f"(r2), "f"(r3) : "memory");
#else
            atomicAdd(dst + 0u, r0); atomicAdd(dst + 1u, r1); atomicAdd(dst + 2u, r2); atomicAdd(dst + 3u, r3);
#endif
        }
    }
    if (order) pf_order_finish(o, ob, sm.e.rids, nr, out, n, (flags & PF_OUT_BF16) != 0u);
}

template <u32 K2, u32 BOOK, bool DUAL, u32 WW>
static __device__ __forceinline__ void pf_down_body(
    const float* down_pre_f, const u8* down_w, const float* down_sv, const void* wts,
    const void* signs_out, float* out, u32 n, u32 ffn, u32 k_top, u32 flags,
    const pf_down_tile& pt, pf_down_smem<WW, DUAL>& sm, const pf_order& o) {
    constexpr u32 TB = 16u * K2;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, chunks = ffn >> 7u;
    const u32* dslot = reinterpret_cast<const u32*>(down_pre_f) + u64(pt.t) * chunks * PF_STRIDE;
    bool in_side = (trellis::word(down_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 stride = (in_side ? u64(n >> 1u) : 64ull) * u64(TB);
    u64 ob_step = (in_side ? 64ull : u64(ffn >> 1u)) * u64(TB);
    const u8* base0 = pt.mat + u64(pt.ob0) * ob_step;
    bool aln = (reinterpret_cast<u64>(pt.mat) & 15ull) == 0ull;
    trellis::word_map wm = trellis::book_map<K2, BOOK, PF_MX8 != 0>(lane);

    float acc0[PF_NT][4] = {}, acc1[PF_NT][4] = {};
    u32 pref[trellis::blk_regs<K2>];
    u64 wpol = pf_wpol(pt.keep_l2);
    bool two = DUAL && pt.has1;
    pf_cp_btab(sm.k.btab[0], dslot, tid, pt.active_ti);
    pf_ld_w<K2>(base0, tid, aln, pt.keep_l2, wpol, pref);
    if constexpr (pf_dn_wt_db<WW, DUAL>) {
        trellis::blk_store_k2<K2>(pref, tid, sm.k.wtiles[0]); matmul::cp_wait0(); prim::block_sync();
        for (u32 c = 0u; c < chunks; c++) {
            u32 cur = c & 1u, nxt = cur ^ 1u; bool more = c + 1u < chunks;
            if (more) pf_cp_btab(sm.k.btab[nxt], dslot + u64(c + 1u) * PF_STRIDE, tid, pt.active_ti);
            if (!two) {
                if (more) { base0 += stride; pf_ld_w<K2>(base0, tid, aln, pt.keep_l2, wpol, pref); }
                pf_run_mma<K2, BOOK>(sm.k.wtiles[cur], sm.k.btab[cur], j, lane, pt.active_ti, wm, acc0);
                if (more) { trellis::blk_store_k2<K2>(pref, tid, sm.k.wtiles[nxt]); matmul::cp_wait0(); prim::block_sync(); }
            } else {
                pf_ld_w<K2>(base0 + ob_step, tid, aln, pt.keep_l2, wpol, pref);
                pf_run_mma<K2, BOOK>(sm.k.wtiles[0], sm.k.btab[cur], j, lane, pt.active_ti, wm, acc0);
                trellis::blk_store_k2<K2>(pref, tid, sm.k.wtiles[1]); prim::block_sync();
                if (more) { base0 += stride; pf_ld_w<K2>(base0, tid, aln, pt.keep_l2, wpol, pref); }
                pf_run_mma<K2, BOOK>(sm.k.wtiles[1], sm.k.btab[cur], j, lane, pt.active_ti, wm, acc1);
                if (more) { trellis::blk_store_k2<K2>(pref, tid, sm.k.wtiles[0]); matmul::cp_wait0(); prim::block_sync(); }
            }
        }
    } else {
        for (u32 c = 0u; c < chunks; c++) {
            u32 cur = c & 1u, *wt0 = sm.k.wtiles[0]; bool more = c + 1u < chunks;
            trellis::blk_store_k2<K2>(pref, tid, wt0);
            if (more) { pf_cp_btab(sm.k.btab[cur ^ 1u], dslot + u64(c + 1u) * PF_STRIDE, tid, pt.active_ti); matmul::cp_wait1(); }
            else matmul::cp_wait0();
            prim::block_sync();
            if (two) pf_ld_w<K2>(base0 + ob_step, tid, aln, pt.keep_l2, wpol, pref);
            else if (more) { base0 += stride; pf_ld_w<K2>(base0, tid, aln, pt.keep_l2, wpol, pref); }
            pf_run_mma<K2, BOOK>(wt0, sm.k.btab[cur], j, lane, pt.active_ti, wm, acc0);
            if (two) {
                prim::block_sync(); trellis::blk_store_k2<K2>(pref, tid, wt0); prim::block_sync();
                if (more) { base0 += stride; pf_ld_w<K2>(base0, tid, aln, pt.keep_l2, wpol, pref); }
                pf_run_mma<K2, BOOK>(wt0, sm.k.btab[cur], j, lane, pt.active_ti, wm, acc1);
            }
            if (more) prim::block_sync();
        }
    }
    trellis::scale_acc<BOOK, PF_NT>(acc0);
    if constexpr (DUAL) { if (pt.has1) trellis::scale_acc<BOOK, PF_NT>(acc1); }
    prim::block_sync();
    if (tid < pt.nr) {
        u32 rid = pt.rids[tid]; sm.e.rids[tid] = (flags & PF_ORDER) != 0u ? rid : rid / k_top;
        sm.e.wts[tid] = ((flags & PF_W_BF16) != 0u) ? prim::from_bf16(reinterpret_cast<const u16*>(wts)[rid]) : reinterpret_cast<const float*>(wts)[rid];
    }
    pf_down_epilogue(acc0, down_sv, signs_out, out, pt.ob0, pt.nr, pt.raw, n, flags, j, lane, sm, o);
    if constexpr (DUAL) { if (pt.has1) pf_down_epilogue(acc1, down_sv, signs_out, out, pt.ob0 + 1u, pt.nr, pt.raw, n, flags, j, lane, sm, o); }
}

#define PF_DOWN_ARGS const float* down_pre_f, const u32* meta, const u8* down_w, const float* down_sv, const void* wts, const void* signs_out, float* out, float* pick, u32* done, u32 rows, u32 n, u32 ffn, u32 count, u32 k_top, u32 first, u32 dk2, u32 dbook, u32 flags
#define PF_DN_P(D) const float* down_pre_f, const u8* down_w, const float* down_sv, const void* wts, const void* signs_out, float* out, u32 n, u32 ffn, u32 k_top, u32 flags, const pf_down_tile& pt, pf_down_smem<2048u, D>& sm, const pf_order& o
#define PF_DN_A down_pre_f, down_w, down_sv, wts, signs_out, out, n, ffn, k_top, flags, pt, sm, o
template <u32 K2, u32 BOOK, bool DUAL> static __device__ __noinline__ void pf_down_run(PF_DN_P(DUAL)) { pf_down_body<K2, BOOK, DUAL, 2048u>(PF_DN_A); }
template <u32 BOOK, bool DUAL> static __device__ __forceinline__ void pf_down_bits(PF_DN_P(DUAL)) {
    if (pt.ek == 4u) pf_down_run<4u, BOOK, DUAL>(PF_DN_A); else if (pt.ek == 6u) pf_down_run<6u, BOOK, DUAL>(PF_DN_A);
    else if (pt.ek == 8u) pf_down_run<8u, BOOK, DUAL>(PF_DN_A); else __trap();
}
#define PF_DOWN_FINISH(DUAL) \
    if ((flags & PF_ORDER) == 0u && (flags & PF_FCAST) != 0u) { \
        for (u32 d = 0u; d < ((DUAL && pt.has1) ? 2u : 1u); d++) { pf_cast_wait(o, pt.ob0 + d, n); pf_cast_finish(o, pt.ob0 + d, pt.num_t, out, n, (flags & PF_OUT_BF16) != 0u); } \
    }
#define PF_DOWN_PROLOGUE(DUAL, K2ARG) \
    if (pf_down_zero(((flags & PF_ORDER) == 0u && (flags & PF_FCAST) != 0u) ? pick : out, rows, k_top, n, flags)) return; \
    __shared__ pf_down_tile pt; __shared__ pf_order o; __shared__ bool ok; \
    if (threadIdx.x == 0u) { o = pf_order{pick, done, rows, k_top}; ok = pf_down_start<DUAL>(meta, down_w, rows, n, ffn, count, first, K2ARG, flags, pt); } \
    prim::block_sync(); \
    if ((flags & PF_ORDER) == 0u && (flags & PF_FCAST) != 0u) { \
        if (pt.in_grid) { for (u32 d = 0u; d < ((DUAL && pt.has1) ? 2u : 1u); d++) pf_cast_init(o, pt.ob0 + d, n); } \
        else if (pt.num_t == 0u) { pf_cast_empty(out, n, rows, k_top, DUAL, (flags & PF_OUT_BF16) != 0u); return; } \
    } \
    if (!ok && pt.off && pt.nr > 0u && (flags & PF_ORDER) != 0u) pf_order_off(o, pt.rids, pt.nr, pt.ob0, pt.has1, out, n, (flags & PF_OUT_BF16) != 0u); \
    if (!ok) { if (pt.in_grid) { PF_DOWN_FINISH(DUAL) } return; }
#define PF_DOWN_FAST(NAME, K2, BOOK, DUAL, WW) extern "C" __global__ __launch_bounds__(PF_THREADS, (DUAL) ? PF_DOWN_BLK : PF_DN1_BLK) void NAME(PF_DOWN_ARGS) { (void)dk2; (void)dbook; PF_DOWN_PROLOGUE(DUAL, K2) { __shared__ pf_down_smem<WW, DUAL> sm; pf_down_body<K2, BOOK, DUAL, WW>(PF_DN_A); } PF_DOWN_FINISH(DUAL) }
#if !defined(PF_ONLY_K2_GEN)
#define PF_DOWN_BOOK(NAME, BOOK, DUAL) extern "C" __global__ __launch_bounds__(PF_THREADS, PF_DOWN_BLK) void NAME(PF_DOWN_ARGS) { (void)dbook; PF_DOWN_PROLOGUE(DUAL, dk2) { __shared__ pf_down_smem<2048u, DUAL> sm; pf_down_bits<BOOK, DUAL>(PF_DN_A); } PF_DOWN_FINISH(DUAL) }
#define PF_DOWN_GEN(NAME, DUAL) extern "C" __global__ __launch_bounds__(PF_THREADS, PF_DOWN_BLK) void NAME(PF_DOWN_ARGS) { PF_DOWN_PROLOGUE(DUAL, dk2) { __shared__ pf_down_smem<2048u, DUAL> sm; PF_W4_BOOKS(dbook, PF_DB_##DUAL); } PF_DOWN_FINISH(DUAL) }
#define PF_DB_false(B) pf_down_bits<B, false>(PF_DN_A)
#define PF_DB_true(B) pf_down_bits<B, true>(PF_DN_A)

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 3 || PF_ONLY_KIND == 4
#if defined(PF_ONLY_KIND) && PF_ONLY_KIND == 3
#define PF_DN_EMIT(S, K2, B, W) PF_DOWN_FAST(PF_FN(pf_dn1_##S), K2, B, false, W)
#define PF_DN_EMIT_M PF_DOWN_BOOK(PF_FN(pf_dn1_mul1), trellis::BOOK_MUL1, false)
#define PF_DN_EMIT_P PF_DOWN_BOOK(PF_FN(pf_dn1_pmcgx), trellis::BOOK_PMCGX, false)
#define PF_DN_EMIT_G PF_DOWN_GEN(PF_FN(pf_dn1_gen), false)
#elif defined(PF_ONLY_KIND) && PF_ONLY_KIND == 4
#define PF_DN_EMIT(S, K2, B, W) PF_DOWN_FAST(PF_FN(pf_dn2_##S), K2, B, true, W)
#define PF_DN_EMIT_M PF_DOWN_BOOK(PF_FN(pf_dn2_mul1), trellis::BOOK_MUL1, true)
#define PF_DN_EMIT_P PF_DOWN_BOOK(PF_FN(pf_dn2_pmcgx), trellis::BOOK_PMCGX, true)
#define PF_DN_EMIT_G PF_DOWN_GEN(PF_FN(pf_dn2_gen), true)
#else
#define PF_DN_EMIT(S, K2, B, W) PF_DOWN_FAST(PF_FN(pf_dn1_##S), K2, B, false, W) PF_DOWN_FAST(PF_FN(pf_dn2_##S), K2, B, true, W)
#define PF_DN_EMIT_M PF_DOWN_BOOK(PF_FN(pf_dn1_mul1), trellis::BOOK_MUL1, false) PF_DOWN_BOOK(PF_FN(pf_dn2_mul1), trellis::BOOK_MUL1, true)
#define PF_DN_EMIT_P PF_DOWN_BOOK(PF_FN(pf_dn1_pmcgx), trellis::BOOK_PMCGX, false) PF_DOWN_BOOK(PF_FN(pf_dn2_pmcgx), trellis::BOOK_PMCGX, true)
#define PF_DN_EMIT_G PF_DOWN_GEN(PF_FN(pf_dn1_gen), false) PF_DOWN_GEN(PF_FN(pf_dn2_gen), true)
#endif
#if defined(PF_ONLY_BOOK) && PF_ONLY_BOOK == 0 && defined(PF_ONLY_K2)
PF_DN_EMITX(PF_NAME3(k, PF_ONLY_K, _mcg), PF_ONLY_K2, trellis::BOOK_MCG, 256u * PF_ONLY_K2)
#endif
#if defined(PF_ONLY_BOOK) && PF_ONLY_BOOK == 2 && defined(PF_ONLY_K2)
PF_DN_EMITX(PF_NAME2(k, PF_ONLY_K), PF_ONLY_K2, trellis::BOOK_PMCGX, 256u * PF_ONLY_K2)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 2 && !defined(PF_ONLY_K2))
PF_DN_EMIT_P
#endif
#if defined(PF_ONLY_BOOK) && PF_ONLY_BOOK == 1 && defined(PF_ONLY_K2)
PF_DN_EMITX(PF_NAME3(k, PF_ONLY_K, _mul1), PF_ONLY_K2, trellis::BOOK_MUL1, 256u * PF_ONLY_K2)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 1 && !defined(PF_ONLY_K2))
PF_DN_EMIT_M
#endif
#ifdef PF_PMUL_BK
PF_DN_EMITX(PF_NAME2(PF_K_TAG, PF_PMUL_SFX), PF_ONLY_K2, PF_PMUL_BK, 256u * PF_ONLY_K2)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 0 && !defined(PF_ONLY_K2))
PF_DN_EMIT_G
#endif
#endif

#elif !PF_MX8

#if defined(PF_K2_BOOK) && defined(PF_K2_BITS)
#define PF_DOWN_K2(NAME, DUAL) PF_DOWN_FAST(NAME, PF_K2_BITS, PF_K2_BOOK, DUAL, 256u * PF_K2_BITS)
#else
template <u32 BOOK, bool DUAL> static __device__ __forceinline__ void pf_down_k2(PF_DN_P(DUAL)) {
    if constexpr (BOOK == trellis::BOOK_PMUL1X_F16 || trellis::e4m3_pair(BOOK)) { if (pt.ek == 3u) { pf_down_run<3u, BOOK, DUAL>(PF_DN_A); return; } if (pt.ek == 5u) { pf_down_run<5u, BOOK, DUAL>(PF_DN_A); return; } }
    pf_down_bits<BOOK, DUAL>(PF_DN_A);
}
#define PF_DK_false(B) pf_down_k2<B, false>(PF_DN_A)
#define PF_DK_true(B) pf_down_k2<B, true>(PF_DN_A)
#define PF_DOWN_K2(NAME, DUAL) extern "C" __global__ __launch_bounds__(PF_THREADS, PF_DOWN_BLK) void NAME(PF_DOWN_ARGS) { PF_DOWN_PROLOGUE(DUAL, dk2) { __shared__ pf_down_smem<2048u, DUAL> sm; PF_DOWN_K2_BODY(DUAL) } PF_DOWN_FINISH(DUAL) }
#if defined(PF_K2_BOOK)
#define PF_DOWN_K2_BODY(DUAL) (void)dbook; pf_down_k2<PF_K2_BOOK, DUAL>(PF_DN_A);
#else
#define PF_DOWN_K2_BODY(DUAL) if (dbook == trellis::BOOK_PMUL1X_F16) PF_DK_##DUAL(trellis::BOOK_PMUL1X_F16); else PF_W4_BOOKS(dbook, PF_DK_##DUAL);
#endif
#endif

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 3
PF_DOWN_K2(pf_dn1_k2, false)
#endif
#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 4
PF_DOWN_K2(pf_dn2_k2, true)
#endif

#endif
#endif

#endif  // TESSERA_CUDA
