// Fused multi-output and SwiGLU rotated CUDA trellis decode kernels.
#include <tessera/1/core>
#include <tessera/1/trellis>

using namespace tessera;

#if defined(TESSERA_CUDA)

constexpr u32 TM_THREADS = 256u;

#ifndef TM_K2
#define TM_K2 8u
#endif
#ifndef TM_BOOK
#define TM_BOOK 0u
#endif
#ifndef TM_NT
#define TM_NT 1u
#endif
#ifndef TM_SPLIT
#define TM_SPLIT 0
#endif
#ifndef TM_DIRECT
#define TM_DIRECT 0
#endif
#ifndef TM_SWIGLU
#define TM_SWIGLU 0
#endif
#ifndef TM_TMA
#define TM_TMA 0
#endif
#if TM_TMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define TM_USE_TMA 1
#else
#define TM_USE_TMA 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#define TM_BLK_DEF 2
#elif TM_NT <= 2 && TM_K2 > 8u && TM_TMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define TM_BLK_DEF 3
#elif TM_NT > 1 || TM_K2 > 8u
#define TM_BLK_DEF 2
#else
#define TM_BLK_DEF 4
#endif
#ifndef TM_MIN_BLK
#define TM_MIN_BLK TM_BLK_DEF
#endif
#ifndef TM_EVICT
#define TM_EVICT 1
#endif
#ifndef TM_DB
#define TM_DB 0
#endif
#ifndef TM_CHUNK
#define TM_CHUNK ((TM_NT >= 4u) ? 1u : (4u / TM_NT))
#endif
#ifndef TM_DUAL_STAGE
#define TM_DUAL_STAGE 0
#endif

namespace {

#if TM_DIRECT && TM_K2 == 8u
union alignas(16) tm_smem {
    struct { u32 btab[2048]; } k;
    float out[8u * TM_NT][128];
    u32 is_last;
};
#else
#if TM_TMA
constexpr u32 TM_BTAB = TM_NT * TM_CHUNK * 512u;
#else
constexpr u32 TM_BTAB = ((TM_NT * TM_CHUNK) > 4u) ? (TM_NT * TM_CHUNK * 512u) : 2048u;
#endif
#if TM_TMA
union alignas(128) tm_smem {
    struct { u32 btab[TM_BTAB]; u32 wtiles[2][256u * TM_K2]; u64 mbar[2]; } k;
    float out[8u * TM_NT][128];
    u32 is_last;
};
#elif TM_DB
union alignas(16) tm_smem {
    struct { u32 btab[TM_BTAB]; u32 wtiles[2][256u * TM_K2]; } k;
    float out[8u * TM_NT][128];
    u32 is_last;
};
#else
union alignas(16) tm_smem {
    struct { u32 btab[TM_BTAB]; u32 wtiles[256u * TM_K2]; } k;
    float out[8u * TM_NT][128];
    u32 is_last;
};
#endif
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ u32 tm_saddr(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

template <u32 OFF = 0u>
static __device__ __forceinline__ uint2 tm_lds2(u32 a) {
    uint2 v;
    if constexpr (OFF == 0u) asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    else asm volatile("ld.shared.v2.u32 {%0,%1}, [%2 + %3];" : "=r"(v.x), "=r"(v.y) : "r"(a), "n"(OFF));
    return v;
}

template <u32 OFF = 0u>
static __device__ __forceinline__ u32 tm_lds1(u32 a) {
    u32 v;
    if constexpr (OFF == 0u) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    else asm volatile("ld.shared.u32 %0, [%1 + %2];" : "=r"(v) : "r"(a), "n"(OFF));
    return v;
}

struct tm_k6_map {
    u32 wp2, wp1, r, sh;
};

static __device__ __forceinline__ tm_k6_map tm_k6_make_map(const u32* wtiles, u32 j, u32 lane) {
    u32 r = lane & 3u, q4 = lane >> 2u, sh = (r & 1u) ? 6u : 22u;
    u32 p2 = q4 * 6u + (r >= 2u ? ((r - 1u) << 1u) : 0u);
    u32 p1 = (r == 0u) ? ((q4 == 0u) ? 47u : (q4 * 6u - 1u)) : (q4 * 6u + (r << 1u));
    u32 wb = tm_saddr(wtiles) + j * 192u;
    return {wb + (p2 << 2u), wb + (p1 << 2u), r, sh};
}

// Loads K2=12 words via aligned 64b and 32b SMEM ops.
template <u32 OFF = 0u>
static __device__ __forceinline__ void tm_k6_fetch(
    u32 wp2, u32 wp1, u32 r, u32& a, u32& b, u32& c) {
    uint2 v = tm_lds2<OFF>(wp2);
    u32 s = (r < 3u) ? tm_lds1<OFF>(wp1) : 0u;
    a = (r == 0u) ? s : ((r == 1u) ? v.y : v.x);
    b = (r == 0u) ? v.x : ((r == 1u) ? s : v.y);
    c = (r == 0u) ? v.y : s;
}

static __device__ __forceinline__ void tm_k6_unpack(
    u32 a, u32 b, u32 c, u32 sh, u32 fa[4]) {
    u32 hi = trellis::shf_l(b, a, sh), lo = trellis::shf_l(c, b, sh);
    u32 s0 = hi >> 16u, s1 = (hi >> 10u) & 0xFFFFu;
    u32 s2 = (hi >> 4u) & 0xFFFFu, s3 = trellis::shf_l(lo, hi, 18u) >> 16u;
    u32 s4 = trellis::shf_l(lo, hi, 24u) >> 16u, s5 = trellis::shf_l(lo, hi, 30u) >> 16u;
    u32 s6 = (lo >> 12u) & 0xFFFFu, s7 = (lo >> 6u) & 0xFFFFu;
    fa[0] = trellis::decode_mul1_f16_int_f16x2(s0, s1);
    fa[2] = trellis::decode_mul1_f16_int_f16x2(s2, s3);
    fa[1] = trellis::decode_mul1_f16_int_f16x2(s4, s5);
    fa[3] = trellis::decode_mul1_f16_int_f16x2(s6, s7);
}

template <u32 NT, u32 U>
static __device__ __forceinline__ void tm_k6_step(
    u32 wp2, u32 wp1, u32 r, u32 sh, u32 ba, u32 bstep,
    u32& a, u32& b, u32& c, float (*acc)[4]) {
    constexpr bool NEXT = (U < 7u);
    constexpr u32 NOFF = (U + 1u) * 1536u, BO = U * 256u;
    u32 an = 0u, bn = 0u, cn = 0u, fa[4];
    if constexpr (NEXT) tm_k6_fetch<NOFF>(wp2, wp1, r, an, bn, cn);
    tm_k6_unpack(a, b, c, sh, fa);
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        uint2 b2 = tm_lds2<BO>(ba + ti * bstep);
        u32 fb[2] = {b2.x, b2.y};
        trellis::mma_m16n8k16(acc[ti], fa, fb);
    }
    if constexpr (NEXT) tm_k6_step<NT, U + 1u>(wp2, wp1, r, sh, ba, bstep, an, bn, cn, acc);
}

// Pipelined K2=12 MMA with hoisted map and constant offsets.
template <u32 NT>
static __device__ __forceinline__ void tm_k6_mma_map(
    const tm_k6_map& m, u32 w_off, const u32* xb, u32 xts, float (*acc)[4]) {
    u32 wp2 = m.wp2 + w_off, wp1 = m.wp1 + w_off;
    u32 ba = tm_saddr(xb), bstep = xts << 2u;
    u32 a, b, c;
    tm_k6_fetch<0u>(wp2, wp1, m.r, a, b, c);
    tm_k6_step<NT, 0u>(wp2, wp1, m.r, m.sh, ba, bstep, a, b, c, acc);
}

template <u32 NT>
static __device__ __forceinline__ void tm_k6_mma(
    const u32* wtiles, const u32* xb, u32 xts, u32 j, u32 lane, float (*acc)[4]) {
    tm_k6_map m = tm_k6_make_map(wtiles, j, lane);
    tm_k6_mma_map<NT>(m, 0u, xb, xts, acc);
}

// Compact K2=12 MMA for cold unaligned fallback paths.
template <u32 NT>
static __device__ __forceinline__ void tm_k6_mma_compact(
    const u32* wtiles, const u32* xb, u32 xts, u32 j, u32 lane, float (*acc)[4]) {
    tm_k6_map m = tm_k6_make_map(wtiles, j, lane);
    u32 ba = tm_saddr(xb), bstep = xts << 2u;
#pragma unroll 1
    for (u32 u = 0u; u < 8u; u++) {
        u32 a, b, c, fa[4];
        tm_k6_fetch<0u>(m.wp2, m.wp1, m.r, a, b, c);
        tm_k6_unpack(a, b, c, m.sh, fa);
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            uint2 b2 = tm_lds2<0u>(ba + ti * bstep);
            u32 fb[2] = {b2.x, b2.y};
            trellis::mma_m16n8k16(acc[ti], fa, fb);
        }
        m.wp2 += 1536u; m.wp1 += 1536u; ba += 256u;
    }
}
#endif

#if TM_USE_TMA
static __device__ __forceinline__ u64 tm_tma_pol(bool evict) {
    u64 pol;
    if (evict) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    else asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ void tm_tma_init(u64* mbar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(tm_saddr(&mbar[0])) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(tm_saddr(&mbar[1])) : "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

static __device__ __forceinline__ void tm_tma_inval(u64* mbar) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(tm_saddr(&mbar[0])) : "memory");
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(tm_saddr(&mbar[1])) : "memory");
}

static __device__ __forceinline__ void tm_tma_load(
    void* smem, const void* gmem, u32 bytes, u64* bar, u64 pol) {
    u32 ba = tm_saddr(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(ba), "r"(bytes) : "memory");
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1], %2, [%3], %4;\n"
        :: "r"(tm_saddr(smem)), "l"(gmem), "r"(bytes), "r"(ba), "l"(pol) : "memory");
}

static __device__ __forceinline__ bool tm_elect_one() {
    u32 pred;
    asm volatile(
        "{.reg .pred p; elect.sync _|p, 0xFFFFFFFF; selp.b32 %0, 1, 0, p;}"
        : "=r"(pred));
    return pred != 0u;
}

static __device__ __forceinline__ void tm_tma_wait(u64* bar, u32 phase) {
    asm volatile(
        "{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680; @!p bra W;}\n"
        :: "r"(tm_saddr(bar)), "r"(phase) : "memory");
}
#endif

#if TM_SWIGLU && !TM_SPLIT && TM_DIRECT && TM_K2 == 8u
static __device__ __forceinline__ u64 tm_evict_pol() {
    u64 pol = 0ull;
#if TM_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

static __device__ __forceinline__ u32 tm_ld_k4(const u8* p, u64 pol) {
#if TM_EVICT
    return trellis::ld_k4_evict(p, pol);
#else
    (void)pol;
    return trellis::ld_nc_u32(p);
#endif
}
#endif

template <u32 K2>
static __device__ __forceinline__ const u8* tm_block_ptr(
    const u8* w, u32 ob, u32 ib0, u32 n, u32 k, u64& sG) {
    constexpr u32 TB = 16u * K2;
    u32 ek;
    const u8* mat = trellis::expert_mat(w, n, k, K2, 0u, ek);
    bool in_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = in_side ? (u64(ib0) * (n >> 1u) + u64(ob) * 64u)
                        : (u64(ob) * (k >> 1u) + u64(ib0) * 64u);
    sG = (in_side ? u64(n >> 1u) : 64ull) * u64(TB);
    return mat + local * u64(TB);
}

template <u32 NT>
static __device__ __forceinline__ void tm_stage_acc(
    const float acc[NT][4], u32 nr, u32 col, u32 c, float (*out)[128]) {
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 lr = (ti << 3u) + (c << 1u);
        if (lr < nr) { out[lr][col] = acc[ti][0]; out[lr][col + 8u] = acc[ti][2]; }
        if (lr + 1u < nr) { out[lr + 1u][col] = acc[ti][1]; out[lr + 1u][col + 8u] = acc[ti][3]; }
    }
    prim::block_sync();
}

template <u32 NT>
static __device__ __forceinline__ void tm_store_part(
    const float acc[NT][4], float* pp, u32 r0, u32 m, u32 col, u32 c) {
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 r = r0 + (ti << 3u) + (c << 1u);
        if (r < m) { pp[u64(r) * 128u + col] = acc[ti][0]; pp[u64(r) * 128u + col + 8u] = acc[ti][2]; }
        if (r + 1u < m) { pp[u64(r + 1u) * 128u + col] = acc[ti][1]; pp[u64(r + 1u) * 128u + col + 8u] = acc[ti][3]; }
    }
}

static __device__ __forceinline__ bool tm_split_arrive(
    u32* cnt, u32 cidx, u32 ks, u32 tid, u32& is_last) {
    prim::block_sync();
    if (tid == 0u) {
        u32 done = prim::fetch_add_gpu(cnt + cidx, 1u) + 1u;
        is_last = (done == ks) ? 1u : 0u;
        if (is_last) prim::store_relaxed_gpu(cnt + cidx, 0u);
    }
    prim::block_sync();
    return is_last != 0u;
}

static __device__ __forceinline__ void tm_stage_chunk(
    const trellis::x_t* x, const float* su, u32 ib0, u32 c0, u32 nb,
    u32 k, u32 r0, u32 nr, u32 j, u32 lane, u32* btab) {
    u32 wpb = 8u / nb, b = j / wpb, rb = j - b * wpb;
    if (b >= nb || rb >= nr) return;
    u32 col = ((ib0 + c0 + b) << 7u) + (lane << 2u);
    float sc[4];
    trellis::load4(su + col, sc);
    u32 r = rb;
#if TM_DUAL_STAGE
    for (; r + wpb < nr; r += 2u * wpb) {
        float v0[4], v1[4];
        u32 r2 = r + wpb;
        trellis::load_x4(x + u64(r0 + r) * k + col, v0);
        trellis::load_x4(x + u64(r0 + r2) * k + col, v1);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            v0[i] *= sc[i];
            v1[i] *= sc[i];
        }
        trellis::wht128(v0, trellis::INV_SQRT128);
        trellis::wht128(v1, trellis::INV_SQRT128);
        trellis::store_bfrag(btab + ((r >> 3u) * nb + b) * 512u, r & 7u, lane, v0);
        trellis::store_bfrag(btab + ((r2 >> 3u) * nb + b) * 512u, r2 & 7u, lane, v1);
    }
#endif
    for (; r < nr; r += wpb) {
        trellis::stage_row<true>(x + u64(r0 + r) * k + col, sc,
                                 btab + ((r >> 3u) * nb + b) * 512u, r & 7u, lane);
    }
}

template <u32 K2, u32 BOOK, u32 NT>
static __device__ __forceinline__ void tm_mma_tile(
    const trellis::x_t* x, const u8* w, const float* su, u32 ib0, u32 blk_per,
    u32 ob, u32 n, u32 k, u32 r0, u32 nr, tm_smem& sm, float acc[NT][4]) {
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u64 sG;
    const u8* gb = tm_block_ptr<K2>(w, ob, ib0, n, k, sG);
    trellis::with_acc<BOOK, NT>(acc, lane, [&](trellis::AccTile* dst_acc) {
#if TM_DIRECT && TM_K2 == 8u
        (void)blk_per;
        trellis::word_map wm = trellis::book_map<K2, BOOK>(lane);
        constexpr bool EV = (TM_EVICT != 0) || (TM_SWIGLU != 0 && TM_SPLIT == 0);
        trellis::blk_direct_k4<BOOK, NT, EV>(gb, j, lane, wm, sm.k.btab, [&]() {
            trellis::stage_direct<true>(x, su, ib0, k, nr, j, lane,
                                        [&](u32 r) { return r0 + r; }, sm.k.btab);
        }, dst_acc);
#else
        constexpr u32 CHUNK = TM_CHUNK;
        constexpr bool EVICT = TM_EVICT != 0;
        bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
#if TM_USE_TMA
        if (aligned && ((sG & 15ull) == 0ull)) {
            if (blk_per == 0u) return;
            constexpr u32 BLK_BYTES = 1024u * K2;
            static_assert((sizeof(sm.k.btab) & 127u) == 0u, "TMA wtiles[0] must be 128B-aligned");
            static_assert((sizeof(sm.k.wtiles[0]) & 127u) == 0u, "TMA wtiles[1] must be 128B-aligned");
            static_assert(BLK_BYTES == sizeof(sm.k.wtiles[0]), "TMA burst size mismatch");
            u64 pol = tm_tma_pol(EVICT);
            if (tid == 0u) {
                tm_tma_init(sm.k.mbar);
                tm_tma_load(sm.k.wtiles[0], gb, BLK_BYTES, &sm.k.mbar[0], pol);
                if (blk_per > 1u) tm_tma_load(sm.k.wtiles[1], gb + sG, BLK_BYTES, &sm.k.mbar[1], pol);
            }
            const u8* gb_next = gb + 2u * sG;
            tm_k6_map k6m{};
            trellis::word_map wm{};
            if constexpr (K2 == 12u && BOOK == trellis::BOOK_MUL1_F16) {
                k6m = tm_k6_make_map(sm.k.wtiles[0], j, lane);
            } else {
                wm = trellis::book_map<K2, BOOK>(lane);
            }
            for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
                u32 nb = min(CHUNK, blk_per - c0);
                if (c0 > 0u && c0 + 1u >= blk_per) prim::block_sync();
                tm_stage_chunk(x, su, ib0, c0, nb, k, r0, nr, j, lane, sm.k.btab);
                prim::block_sync();
                const u32* xb = sm.k.btab + (lane << 1u);
                u32 xts = nb * 512u;
                for (u32 g = 0u; g < nb; g++) {
                    u32 ki = c0 + g, slot = ki & 1u;
                    tm_tma_wait(&sm.k.mbar[slot], (ki >> 1u) & 1u);
                    const u32* xg = xb + g * 512u;
                    if constexpr (K2 == 12u && BOOK == trellis::BOOK_MUL1_F16) {
                        tm_k6_mma_map<NT>(k6m, slot * BLK_BYTES, xg, xts, dst_acc);
                    } else {
                        trellis::blk_mma_k2<K2, BOOK, NT>(sm.k.wtiles[slot], xg, xts, j, wm, dst_acc);
                    }
                    if (ki + 2u < blk_per) {
                        prim::block_sync();
                        if (j == 0u && tm_elect_one()) {
                            tm_tma_load(sm.k.wtiles[slot], gb_next, BLK_BYTES, &sm.k.mbar[slot], pol);
                        }
                        gb_next += sG;
                    }
                }
            }
            prim::block_sync();
            if (tid == 0u) tm_tma_inval(sm.k.mbar);
            return;
        }
        // Cold unaligned fallback without nw register bloat.
        for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
            u32 nb = min(CHUNK, blk_per - c0);
            if (c0 > 0u) prim::block_sync();
            tm_stage_chunk(x, su, ib0, c0, nb, k, r0, nr, j, lane, sm.k.btab);
            const u32* xb = sm.k.btab + (lane << 1u);
            u32 xts = nb * 512u;
            for (u32 g = 0u; g < nb; g++) {
                if (g > 0u) prim::block_sync();
                for (u32 i = tid; i < 256u * K2; i += 256u) {
                    sm.k.wtiles[0][i] = trellis::ld_nc_u32(gb + (i << 2u));
                }
                prim::block_sync();
                gb += sG;
                if constexpr (K2 == 12u && BOOK == trellis::BOOK_MUL1_F16) {
                    tm_k6_mma_compact<NT>(sm.k.wtiles[0], xb + g * 512u, xts, j, lane, dst_acc);
                } else {
                    trellis::word_map wm = trellis::book_map<K2, BOOK>(lane);
                    trellis::blk_mma_k2<K2, BOOK, NT>(sm.k.wtiles[0], xb + g * 512u, xts, j, wm, dst_acc);
                }
            }
        }
#else
        trellis::word_map wm = trellis::book_map<K2, BOOK>(lane);
        u32 nw[trellis::blk_regs<K2>];
        trellis::blk_load_k2<K2, EVICT>(gb, tid, aligned, nw);
#if TM_DB || TM_TMA
        u32 buf = 0u;
#endif
        for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
            u32 nb = min(CHUNK, blk_per - c0);
            if (c0 > 0u) prim::block_sync();
            tm_stage_chunk(x, su, ib0, c0, nb, k, r0, nr, j, lane, sm.k.btab);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (K2 == 12u && BOOK == trellis::BOOK_MUL1_F16) {
                const u32* xb = sm.k.btab + (lane << 1u);
                u32 xts = nb * 512u;
                for (u32 g = 0u; g < nb; g++) {
#if TM_DB || TM_TMA
                    u32* wt = sm.k.wtiles[buf];
#else
                    if (g > 0u) prim::block_sync();
                    u32* wt = sm.k.wtiles;
#endif
                    trellis::blk_store_k2<12u>(nw, tid, wt);
                    prim::block_sync();
                    if (c0 + g + 1u < blk_per) {
                        gb += sG;
                        trellis::blk_load_k2<12u, EVICT>(gb, tid, aligned, nw);
                    }
                    tm_k6_mma<NT>(wt, xb + g * 512u, xts, j, lane, dst_acc);
#if TM_DB || TM_TMA
                    buf ^= 1u;
#endif
                }
                continue;
            }
#endif
#if TM_DB || TM_TMA
            trellis::blk_stream_db_k2<K2, BOOK, NT, 256u * K2, EVICT>(
                gb, sG, c0, nb, blk_per, tid, j, aligned, wm, nw, sm.k.wtiles, buf,
                sm.k.btab + (lane << 1u), nb * 512u, dst_acc);
#else
            trellis::blk_stream_k2<K2, BOOK, NT, EVICT>(
                gb, sG, c0, nb, blk_per, tid, j, aligned, wm, nw, sm.k.wtiles,
                sm.k.btab + (lane << 1u), nb * 512u, dst_acc);
#endif
        }
#endif
#endif
    });
}

#if TM_SWIGLU && !TM_SPLIT && TM_DIRECT && TM_K2 == 8u
template <u32 BOOK, u32 NT>
static __device__ __forceinline__ void tm_direct_swiglu(
    const trellis::x_t* x, const u8* wg_w, const float* sug, const u8* wu_w, const float* suu,
    u32 ib0, u32 ob, u32 n, u32 k, u32 r0, u32 nr, tm_smem& sm, float ag[NT][4], float au[NT][4]) {
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u64 sg_s, su_s;
    const u8* pg = tm_block_ptr<8u>(wg_w, ob, ib0, n, k, sg_s) + (j << 7u) + (lane << 2u);
    const u8* pu = tm_block_ptr<8u>(wu_w, ob, ib0, n, k, su_s) + (j << 7u) + (lane << 2u);
    trellis::word_map wm = trellis::book_map<8u, BOOK>(lane);
    u64 pol = tm_evict_pol();
    u32 rg[4], ru[4];
#pragma unroll
    for (u32 u = 0u; u < 4u; u++) rg[u] = tm_ld_k4(pg + (u << 10u), pol);
    auto row_of = [&](u32 r) { return r0 + r; };
    trellis::stage_direct<true>(x, sug, ib0, k, nr, j, lane, row_of, sm.k.btab);
    prim::block_sync();
    const u32* xb = sm.k.btab + (lane << 1u);
    auto run_k4 = [&](u32 raw[4], const u8* pw, u32* nxt, const u8* pn, trellis::AccTile* dst) {
TESSERA_SM70_U1
        for (u32 u = 0u; u < 8u; u++) {
            u32 wv = raw[u & 3u], fa[4];
            if (u < 4u) raw[u] = tm_ld_k4(pw + ((u + 4u) << 10u), pol);
            else if (nxt != nullptr) nxt[u - 4u] = tm_ld_k4(pn + ((u - 4u) << 10u), pol);
            trellis::decode_word<4u, BOOK>(wv, wm, fa);
            trellis::btab_mma<NT>(fa, xb, u, lane, dst);
        }
    };
    trellis::with_acc<BOOK, NT>(ag, lane, [&](trellis::AccTile* dg) { run_k4(rg, pg, ru, pu, dg); });
    if (sug != suu) {
        prim::block_sync();
        trellis::stage_direct<true>(x, suu, ib0, k, nr, j, lane, row_of, sm.k.btab);
        prim::block_sync();
    }
    trellis::with_acc<BOOK, NT>(au, lane, [&](trellis::AccTile* du) { run_k4(ru, pu, nullptr, nullptr, du); });
}
#endif

#if TM_SPLIT
template <u32 PAIRS>
static __device__ __forceinline__ bool tm_split_step(
    const trellis::x_t* x, const u8* w, const float* su, u32 ib0, u32 blk_per,
    u32 ob_loc, u32 n_loc, u32 k, u32 r0, u32 nr, u32 m, u32 ob, u32 p, u32 pair,
    u32 tot, u32 ks, u32 tid, u32 col, u32 c, float* part, u32* cnt, tm_smem& sm) {
    float acc[TM_NT][4];
    tm_mma_tile<TM_K2, TM_BOOK, TM_NT>(x, w, su, ib0, blk_per, ob_loc, n_loc, k, r0, nr, sm, acc);
    u64 ps = u64(m) * 128u;
    tm_store_part<TM_NT>(acc, part + ((u64(ob) * ks + p) * PAIRS + pair) * ps, r0, m, col, c);
    return tm_split_arrive(cnt, blockIdx.y * tot + ob, PAIRS * ks, tid, sm.is_last);
}

static __device__ __forceinline__ void tm_sum_wht(
    const float* pb, u32 ks, u64 step, const float sc[4], float v[4]) {
    v[0] = v[1] = v[2] = v[3] = 0.0f;
    for (u32 sp = 0u; sp < ks; sp++) {
        float4 pw = trellis::ld_cg_f4(pb + u64(sp) * step);
        v[0] += pw.x; v[1] += pw.y; v[2] += pw.z; v[3] += pw.w;
    }
    trellis::wht128(v, trellis::INV_SQRT128);
    for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
}
#endif

}  // namespace

#if !TM_SWIGLU
// Multi-output rotated trellis decode matmul.
extern "C" __global__ __launch_bounds__(TM_THREADS, TM_MIN_BLK) void tm_multi(
    const trellis::x_t* x,
    const u8* w0, const float* su0, const float* sv0, trellis::y_t* y0, u32 n0,
    const u8* w1, const float* su1, const float* sv1, trellis::y_t* y1, u32 n1,
    const u8* w2, const float* su2, const float* sv2, trellis::y_t* y2, u32 n2,
    const u8* w3, const float* su3, const float* sv3, trellis::y_t* y3, u32 n3,
    float* part, u32* cnt, u32 m, u32 k, u32 ks) {
    TESSERA_PDL();
    __shared__ tm_smem sm;
    u32 b0 = n0 >> 7u, b1 = n1 >> 7u, b2 = n2 >> 7u, tot = b0 + b1 + b2 + (n3 >> 7u);
    u32 ob = blockIdx.x % tot, p = blockIdx.x / tot, r0 = blockIdx.y * (8u * TM_NT);
    if (ob >= tot || p >= ks || r0 >= m) return;
    const u8* w; const float* su; const float* sv; trellis::y_t* out; u32 ob_loc, n_loc;
    if (ob < b0) { w = w0; su = su0; sv = sv0; out = y0; ob_loc = ob; n_loc = n0; }
    else if (ob < b0 + b1) { w = w1; su = su1; sv = sv1; out = y1; ob_loc = ob - b0; n_loc = n1; }
    else if (ob < b0 + b1 + b2) { w = w2; su = su2; sv = sv2; out = y2; ob_loc = ob - b0 - b1; n_loc = n2; }
    else { w = w3; su = su3; sv = sv3; out = y3; ob_loc = ob - b0 - b1 - b2; n_loc = n3; }
    u32 nr = min(8u * TM_NT, m - r0), tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 blk_per = (k >> 7u) / ks, ib0 = p * blk_per;
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u, base = (ob_loc << 7u) + (lane << 2u);
#if TM_SPLIT
    if (!tm_split_step<1u>(x, w, su, ib0, blk_per, ob_loc, n_loc, k, r0, nr, m,
                           ob, p, 0u, tot, ks, tid, col, c, part, cnt, sm)) return;
    float sc[4]; trellis::load4(sv + base, sc);
    u64 ps = u64(m) * 128u, ob_base = u64(ob) * ks * ps + (lane << 2u);
    for (u32 dr = j; dr < nr; dr += 8u) {
        u32 r = r0 + dr;
        float v[4];
        tm_sum_wht(part + ob_base + u64(r) * 128u, ks, ps, sc, v);
        trellis::store_y4(out + u64(r) * n_loc + base, make_float4(v[0], v[1], v[2], v[3]));
    }
#else
    float acc[TM_NT][4];
    tm_mma_tile<TM_K2, TM_BOOK, TM_NT>(x, w, su, ib0, blk_per, ob_loc, n_loc, k, r0, nr, sm, acc);
    (void)part; (void)cnt;
    tm_stage_acc<TM_NT>(acc, nr, col, c, sm.out);
    float sc[4]; trellis::load4(sv + base, sc);
    for (u32 dr = j; dr < nr; dr += 8u) {
        float v[4]; trellis::load4(&sm.out[dr][lane << 2u], v);
        trellis::wht128(v, trellis::INV_SQRT128);
        for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
        trellis::store_y4(out + u64(r0 + dr) * n_loc + base, make_float4(v[0], v[1], v[2], v[3]));
    }
#endif
}
#else
static __device__ __forceinline__ float tm_swiglu_val(float g, float u, float clamp) {
    if (clamp > 0.0f) {
        g = fminf(g, clamp);
        u = fmaxf(fminf(u, clamp), -clamp);
    }
    return (g / (1.0f + expf(-g))) * u;
}

// Fused SwiGLU rotated trellis decode matmul.
extern "C" __global__ __launch_bounds__(TM_THREADS, TM_MIN_BLK) void tm_swiglu(
    const trellis::x_t* x,
    const u8* wg, const float* sug, const float* svg,
    const u8* wu, const float* suu, const float* svu,
    trellis::y_t* out, float* part, u32* cnt, u32 m, u32 n, u32 k, u32 ks, float clamp) {
    TESSERA_PDL();
    __shared__ tm_smem sm;
    u32 nblk = n >> 7u, r0 = blockIdx.y * (8u * TM_NT);
#if TM_SPLIT
    u32 pair = blockIdx.x & 1u, idx = blockIdx.x >> 1u, ob = idx % nblk, p = idx / nblk;
#else
    u32 ob = blockIdx.x % nblk, p = blockIdx.x / nblk;
#endif
    if (ob >= nblk || p >= ks || r0 >= m) return;
    u32 nr = min(8u * TM_NT, m - r0), tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 blk_per = (k >> 7u) / ks, ib0 = p * blk_per;
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u, base = (ob << 7u) + (lane << 2u);
#if TM_SPLIT
    if (!tm_split_step<2u>(x, pair ? wu : wg, pair ? suu : sug, ib0, blk_per, ob, n, k, r0, nr, m,
                           ob, p, pair, nblk, ks, tid, col, c, part, cnt, sm)) return;
    float sg[4], su[4]; trellis::load4(svg + base, sg); trellis::load4(svu + base, su);
    u64 ps = u64(m) * 128u, ob_base = u64(ob) * ks * ps * 2u + (lane << 2u);
    for (u32 dr = j; dr < nr; dr += 8u) {
        u32 r = r0 + dr;
        const float* pbg = part + ob_base + u64(r) * 128u;
        float vg[4], vu[4];
        tm_sum_wht(pbg, ks, ps * 2u, sg, vg);
        tm_sum_wht(pbg + ps, ks, ps * 2u, su, vu);
        for (u32 i = 0u; i < 4u; i++) vu[i] = tm_swiglu_val(vg[i], vu[i], clamp);
        trellis::store_y4(out + u64(r) * n + base, make_float4(vu[0], vu[1], vu[2], vu[3]));
    }
#else
    float ag[TM_NT][4], au[TM_NT][4];
#if TM_DIRECT && TM_K2 == 8u
    (void)blk_per;
    tm_direct_swiglu<TM_BOOK, TM_NT>(x, wg, sug, wu, suu, ib0, ob, n, k, r0, nr, sm, ag, au);
#else
    tm_mma_tile<TM_K2, TM_BOOK, TM_NT>(x, wg, sug, ib0, blk_per, ob, n, k, r0, nr, sm, ag);
    prim::block_sync();
    tm_mma_tile<TM_K2, TM_BOOK, TM_NT>(x, wu, suu, ib0, blk_per, ob, n, k, r0, nr, sm, au);
#endif
    (void)part; (void)cnt;
    float sg[4], su[4]; trellis::load4(svg + base, sg); trellis::load4(svu + base, su);
    tm_stage_acc<TM_NT>(ag, nr, col, c, sm.out);
    float vg[TM_NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < TM_NT; ti++) {
        u32 dr = (ti << 3u) + j;
        if (dr < nr) {
            trellis::load4(&sm.out[dr][lane << 2u], vg[ti]);
            trellis::wht128(vg[ti], trellis::INV_SQRT128);
            for (u32 i = 0u; i < 4u; i++) vg[ti][i] *= sg[i];
        }
    }
    tm_stage_acc<TM_NT>(au, nr, col, c, sm.out);
#pragma unroll
    for (u32 ti = 0u; ti < TM_NT; ti++) {
        u32 dr = (ti << 3u) + j;
        if (dr < nr) {
            float vu[4]; trellis::load4(&sm.out[dr][lane << 2u], vu);
            trellis::wht128(vu, trellis::INV_SQRT128);
            for (u32 i = 0u; i < 4u; i++) {
                vu[i] = tm_swiglu_val(vg[ti][i], vu[i] * su[i], clamp);
            }
            trellis::store_y4(out + u64(r0 + dr) * n + base, make_float4(vu[0], vu[1], vu[2], vu[3]));
        }
    }
#endif
}
#endif

#endif  // defined(TESSERA_CUDA)
