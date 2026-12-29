#pragma once
// K2=12 mul1-f16 bit-unpack, pipelined MMA, and 1D TMA helpers.
#if defined(TESSERA_CUDA)

namespace dtr_k6 {

using namespace tessera;

using matmul::smem_addr;

// Aligned uint2 plus residual u32 SMEM addresses for K2=12.
struct tile_map {
    u32 wp2, wp1, r, sh;
};

static __device__ __forceinline__ tile_map map_tile(const u32* wtiles, u32 j, u32 lane) {
    u32 wb = smem_addr(wtiles) + j * 192u;
    u32 r = lane & 3u, q4 = lane >> 2u;
    u32 p2 = q4 * 6u + ((r == 3u) ? 4u : ((r == 2u) ? 2u : 0u));
    u32 p1 = (r == 0u) ? ((q4 == 0u) ? 47u : (q4 * 6u - 1u))
                       : ((r == 1u) ? (q4 * 6u + 2u) : (q4 * 6u + 4u));
    return {wb + (p2 << 2u), wb + (p1 << 2u), r, (r & 1u) ? 6u : 22u};
}

template <u32 OFF>
static __device__ __forceinline__ void load_tile(
    const tile_map& m, u32& a, u32& b, u32& c) {
    uint2 v = matmul::lds_v2_u32<OFF>(m.wp2);
    u32 s = (m.r != 3u) ? matmul::lds_u32<OFF>(m.wp1) : 0u;
    a = (m.r == 0u) ? s : ((m.r == 1u) ? v.y : v.x);
    b = (m.r == 0u) ? v.x : ((m.r == 1u) ? s : v.y);
    c = (m.r == 0u) ? v.y : s;
}

template <u32 S>
static __device__ __forceinline__ u32 st_at(u32 hi, u32 lo) {
    if constexpr (6u * S <= 32u) return trellis::word_at<16u>(hi, lo, 6u * S);
    else return (lo >> (48u - 6u * S)) & 0xFFFFu;
}

template <u32 P>
static __device__ __forceinline__ u32 dec_pair(u32 hi, u32 lo) {
    return trellis::decode_mul1_f16_int_f16x2(st_at<2u * P>(hi, lo), st_at<2u * P + 1u>(hi, lo));
}

static __device__ __forceinline__ void dec_quad(u32 hi, u32 lo, u32 fa[4]) {
    fa[0] = dec_pair<0u>(hi, lo);
    fa[2] = dec_pair<1u>(hi, lo);
    fa[1] = dec_pair<2u>(hi, lo);
    fa[3] = dec_pair<3u>(hi, lo);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <u32 OFF>
static __device__ __forceinline__ void mma_tile(u32 ba, const u32 fa[4], float acc[4]) {
    uint2 b2 = matmul::lds_v2_u32<OFF>(ba);
    u32 fb[2] = {b2.x, b2.y};
    trellis::mma_m16n8k16(acc, fa, fb);
}

template <u32 NT, u32 U>
static __device__ __forceinline__ void dec_step(
    const tile_map& m, u32 ba0, u32 ba1, u32 ba_step,
    u32& a, u32& b, u32& c, u32 fa[4], float (*acc)[4]) {
    constexpr bool NEXT = (U < 7u);
    constexpr u32 NOFF = (U + 1u) * 1536u, BO = U * 256u;
    if constexpr (NT == 1u) {
        (void)ba1; (void)ba_step;
        u32 hi = trellis::shf_l(b, a, m.sh), lo = trellis::shf_l(c, b, m.sh);
        u32 an = 0u, bn = 0u, cn = 0u;
        if constexpr (NEXT) load_tile<NOFF>(m, an, bn, cn);
        dec_quad(hi, lo, fa);
        mma_tile<BO>(ba0, fa, acc[0]);
        if constexpr (NEXT) { a = an; b = bn; c = cn; }
    } else if constexpr (NT == 2u) {
        (void)ba_step; (void)a; (void)b; (void)c;
        mma_tile<BO>(ba0, fa, acc[0]);
        u32 an = 0u, bn = 0u, cn = 0u;
        if constexpr (NEXT) load_tile<NOFF>(m, an, bn, cn);
        mma_tile<BO>(ba1, fa, acc[1]);
        if constexpr (NEXT) {
            u32 hi = trellis::shf_l(bn, an, m.sh), lo = trellis::shf_l(cn, bn, m.sh);
            dec_quad(hi, lo, fa);
        }
    } else {
        (void)a; (void)b; (void)c;
        u32 an = 0u, bn = 0u, cn = 0u, hi = 0u, lo = 0u, fn[4] = {};
        mma_tile<BO>(ba0, fa, acc[0]);
        if constexpr (NEXT) load_tile<NOFF>(m, an, bn, cn);
        mma_tile<BO>(ba1, fa, acc[1]);
        if constexpr (NEXT) { hi = trellis::shf_l(bn, an, m.sh); lo = trellis::shf_l(cn, bn, m.sh); }
        if constexpr (NEXT) { fn[0] = dec_pair<0u>(hi, lo); fn[2] = dec_pair<1u>(hi, lo); }
        mma_tile<BO>(ba1 + ba_step, fa, acc[2]);
        if constexpr (NEXT) { fn[1] = dec_pair<2u>(hi, lo); fn[3] = dec_pair<3u>(hi, lo); }
        mma_tile<BO>(ba1 + 2u * ba_step, fa, acc[3]);
        if constexpr (NEXT) { fa[0] = fn[0]; fa[1] = fn[1]; fa[2] = fn[2]; fa[3] = fn[3]; }
    }
    if constexpr (NEXT) dec_step<NT, U + 1u>(m, ba0, ba1, ba_step, a, b, c, fa, acc);
}

// Pipelined K2=12 decode MMA for 1, 2, or 4 tiles.
template <u32 NT>
static __device__ __forceinline__ void dec_mma(
    const u32* wtiles, const u32* xb, u32 xts, u32 j, u32 lane, float (*acc)[4]) {
    tile_map m = map_tile(wtiles, j, lane);
    u32 ba0 = smem_addr(xb), ba_step = xts << 2u, ba1 = ba0 + ba_step;
    u32 a = 0u, b = 0u, c = 0u, fa[4] = {};
    load_tile<0u>(m, a, b, c);
    if constexpr (NT > 1u) {
        u32 hi = trellis::shf_l(b, a, m.sh), lo = trellis::shf_l(c, b, m.sh);
        dec_quad(hi, lo, fa);
    }
    dec_step<NT, 0u>(m, ba0, ba1, ba_step, a, b, c, fa, acc);
}

// Streams K2=12 decode blocks with pipelined MMA.
template <u32 NT, bool DB, bool EVICT>
static __device__ __forceinline__ void dec_stream(
    const u8*& gb, u64 sG, u32 c0, u32 nb, u32 total, u32 tid, u32 j, u32 lane, bool aligned,
    u32* nw, u32* w0, u32* w1, u32& buf, const u32* xb, u32 xts, float (*acc)[4]) {
    for (u32 g = 0u; g < nb; g++) {
        if constexpr (!DB) if (g > 0u) prim::block_sync();
        u32* wt = (DB && (buf != 0u)) ? w1 : w0;
        trellis::blk_store_k2<12u>(nw, tid, wt);
        prim::block_sync();
        if (c0 + g + 1u < total) {
            gb += sG;
            trellis::blk_load_k2<12u, EVICT>(gb, tid, aligned, nw);
        }
        dec_mma<NT>(wt, xb + g * 512u, xts, j, lane, acc);
        if constexpr (DB) buf ^= 1u;
    }
}

template <u32 NT, u32 XTS_B, u32 U, u32 U_MAX>
static __device__ __forceinline__ void pre_step(
    const tile_map& m, u32 ba, u32 fa[4], float (*acc)[4]) {
    constexpr bool NEXT = (U + 1u < U_MAX);
    constexpr u32 NOFF = (U + 1u) * 1536u, BO = U * 256u;
    constexpr u32 S0 = (NT == 16u) ? 1u : 0u;
    constexpr u32 S1 = (NT == 16u) ? 4u : ((NT == 12u) ? 3u : ((NT == 8u) ? 2u : 1u));
    constexpr u32 S2 = (NT == 16u) ? 6u : ((NT == 12u) ? 5u : ((NT == 8u) ? 3u : 2u));
    constexpr u32 S3 = (NT == 16u) ? 8u : ((NT == 12u) ? 6u : ((NT == 8u) ? 4u : 2u));
    constexpr u32 S4 = (NT == 16u) ? 10u : ((NT == 12u) ? 8u : ((NT == 8u) ? 5u : 3u));
    constexpr u32 S5 = (NT == 16u) ? 12u : ((NT == 12u) ? 9u : ((NT == 8u) ? 6u : 3u));
    u32 a = 0u, b = 0u, c = 0u, hi = 0u, lo = 0u, fn[4] = {};
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        uint2 b2 = matmul::lds_v2_u32<BO>(ba + ti * XTS_B);
        u32 fb[2] = {b2.x, b2.y};
        trellis::mma_m16n8k16(acc[ti], fa, fb);
        if constexpr (NEXT) {
            if (ti == S0) load_tile<NOFF>(m, a, b, c);
            if (ti == S1) { hi = trellis::shf_l(b, a, m.sh); lo = trellis::shf_l(c, b, m.sh); }
            if (ti == S2) fn[0] = dec_pair<0u>(hi, lo);
            if (ti == S3) fn[2] = dec_pair<1u>(hi, lo);
            if (ti == S4) fn[1] = dec_pair<2u>(hi, lo);
            if (ti == S5) fn[3] = dec_pair<3u>(hi, lo);
        }
    }
    if constexpr (NEXT) {
        fa[0] = fn[0]; fa[1] = fn[1]; fa[2] = fn[2]; fa[3] = fn[3];
        pre_step<NT, XTS_B, U + 1u, U_MAX>(m, ba, fa, acc);
    }
}

// Pipelined K2=12 prefill MMA for 4..16 tiles.
template <u32 NT, bool HALF>
static __device__ __forceinline__ void pre_mma(
    const u32* wtiles, const u32* xb, u32 j, u32 lane, float (*acc)[4]) {
    constexpr u32 U_MAX = HALF ? 4u : 8u, XTS_B = HALF ? 1024u : 2048u;
    tile_map m = map_tile(wtiles, j, lane);
    u32 ba = smem_addr(xb), a, b, c, fa[4];
    load_tile<0u>(m, a, b, c);
    u32 hi = trellis::shf_l(b, a, m.sh), lo = trellis::shf_l(c, b, m.sh);
    dec_quad(hi, lo, fa);
    pre_step<NT, XTS_B, 0u, U_MAX>(m, ba, fa, acc);
}

// Partial-tile K2=12 prefill MMA using aligned 2-load unpack.
template <u32 NT, bool HALF>
static __device__ __forceinline__ void pre_tail(
    const u32* wtiles, const u32* xb, u32 j, u32 lane, u32 active_ti, float (*acc)[4]) {
    constexpr u32 U_MAX = HALF ? 4u : 8u, XTS_B = HALF ? 1024u : 2048u;
    tile_map m = map_tile(wtiles, j, lane);
    u32 ba = smem_addr(xb);
#pragma unroll 1
    for (u32 u = 0u; u < U_MAX; u++) {
        u32 a, b, c, fa[4];
        load_tile<0u>(m, a, b, c);
        u32 hi = trellis::shf_l(b, a, m.sh), lo = trellis::shf_l(c, b, m.sh);
        dec_quad(hi, lo, fa);
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (ti < active_ti) {
                uint2 b2 = matmul::lds_v2_u32<0u>(ba + ti * XTS_B);
                u32 fb[2] = {b2.x, b2.y};
                trellis::mma_m16n8k16(acc[ti], fa, fb);
            }
        }
        m.wp2 += 1536u;
        m.wp1 += 1536u;
        ba += 256u;
    }
}
#endif

}  // namespace dtr_k6

namespace dtr_k3 {

using namespace tessera;
using matmul::smem_addr;

// Tile SMEM addresses and shift for K2=6 pmul1x-f16.
struct tile_map {
    u32 wp0, wp1, sh;
};

static __device__ __forceinline__ tile_map map_tile(
    const u32* wtiles, u32 j, const trellis::word_map& wm) {
    u32 wb = smem_addr(wtiles) + j * 96u;
    return {wb + (wm.i0 << 2u), wb + (wm.i1 << 2u), wm.sh};
}

template <u32 OFF>
static __device__ __forceinline__ void load_tile(const tile_map& m, u32& a, u32& b) {
    a = matmul::lds_u32<OFF>(m.wp0);
    b = matmul::lds_u32<OFF>(m.wp1);
}

static __device__ __forceinline__ void dec_hi(u32 hi, u32& f0, u32& f2) {
    f0 = trellis::decode_pmul1x_f16_int_f16x2(hi >> 12u);
    f2 = trellis::decode_pmul1x_f16_int_f16x2((hi >> 6u) & 0xFFFFFu);
}

static __device__ __forceinline__ void dec_lo(u32 hi, u32 lo, u32& f1, u32& f3) {
    f1 = trellis::decode_pmul1x_f16_int_f16x2(hi & 0xFFFFFu);
    f3 = trellis::decode_pmul1x_f16_int_f16x2(trellis::shf_l(lo, hi, 18u) >> 12u);
}

static __device__ __forceinline__ void dec_from(u32 a, u32 b, u32 sh, u32 fa[4]) {
    u32 hi = trellis::shf_l(b, a, sh), lo = b << sh;
    dec_hi(hi, fa[0], fa[2]);
    dec_lo(hi, lo, fa[1], fa[3]);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
using dtr_k6::mma_tile;

template <u32 U>
static __device__ __forceinline__ void step_nt1(
    const tile_map& m, u32 ba0, u32 a, u32 b, u32 fa[4], float (*acc)[4]) {
    u32 an = 0u, bn = 0u;
    if constexpr (U < 7u) load_tile<(U + 1u) * 768u>(m, an, bn);
    dec_from(a, b, m.sh, fa);
    mma_tile<U * 256u>(ba0, fa, acc[0]);
    if constexpr (U < 7u) step_nt1<U + 1u>(m, ba0, an, bn, fa, acc);
}

template <u32 U>
static __device__ __forceinline__ void step_nt2(
    const tile_map& m, u32 ba0, u32 ba1, u32 fa[4], float (*acc)[4]) {
    u32 an = 0u, bn = 0u;
    mma_tile<U * 256u>(ba0, fa, acc[0]);
    if constexpr (U < 7u) load_tile<(U + 1u) * 768u>(m, an, bn);
    mma_tile<U * 256u>(ba1, fa, acc[1]);
    if constexpr (U < 7u) {
        dec_from(an, bn, m.sh, fa);
        step_nt2<U + 1u>(m, ba0, ba1, fa, acc);
    }
}

template <u32 U>
static __device__ __forceinline__ void step_nt4(
    const tile_map& m, u32 ba0, u32 fa[4], float (*acc)[4], bool has_t3) {
    constexpr u32 BO = U * 256u;
    u32 an = 0u, bn = 0u, hi = 0u, lo = 0u, fn[4] = {};
    mma_tile<BO>(ba0, fa, acc[0]);
    if constexpr (U < 7u) load_tile<(U + 1u) * 768u>(m, an, bn);
    mma_tile<BO + 2048u>(ba0, fa, acc[1]);
    if constexpr (U < 7u) {
        hi = trellis::shf_l(bn, an, m.sh);
        lo = bn << m.sh;
        dec_hi(hi, fn[0], fn[2]);
    }
    mma_tile<BO + 4096u>(ba0, fa, acc[2]);
    if constexpr (U < 7u) dec_lo(hi, lo, fn[1], fn[3]);
    if (has_t3) mma_tile<BO + 6144u>(ba0, fa, acc[3]);
    if constexpr (U < 7u) step_nt4<U + 1u>(m, ba0, fn, acc, has_t3);
}

// Pipelined K2=6 pmul1x-f16 decode MMA (1, 2, 4 tiles).
template <u32 NT>
static __device__ __forceinline__ void dec_mma(
    const u32* wtiles, const u32* xb, u32 xts, u32 j, const trellis::word_map& wm,
    float (*acc)[4], bool has_t3 = true) {
    tile_map m = map_tile(wtiles, j, wm);
    u32 ba0 = smem_addr(xb), ba1 = ba0 + (xts << 2u);
    u32 a = 0u, b = 0u, fa[4] = {};
    load_tile<0u>(m, a, b);
    if constexpr (NT > 1u) dec_from(a, b, m.sh, fa);
    if constexpr (NT == 1u) step_nt1<0u>(m, ba0, a, b, fa, acc);
    else if constexpr (NT == 2u) step_nt2<0u>(m, ba0, ba1, fa, acc);
    else step_nt4<0u>(m, ba0, fa, acc, has_t3);
}

// Streams K2=6 pmul1x-f16 decode blocks with pipelined MMA.
template <u32 NT, bool DB, bool EVICT>
static __device__ __forceinline__ void dec_stream(
    const u8*& gb, u64 sG, u32 c0, u32 nb, u32 total, u32 tid, u32 j, bool aligned,
    const trellis::word_map& wm, u32* nw, u32* w0, u32* w1, u32& buf, const u32* xb, u32 xts,
    float (*acc)[4], bool has_t3 = true) {
    for (u32 g = 0u; g < nb; g++) {
        if constexpr (!DB) if (g > 0u) prim::block_sync();
        u32* wt = (DB && (buf != 0u)) ? w1 : w0;
        trellis::blk_store_k2<6u>(nw, tid, wt);
        prim::block_sync();
        if (c0 + g + 1u < total) {
            gb += sG;
            trellis::blk_load_k2<6u, EVICT>(gb, tid, aligned, nw);
        }
        dec_mma<NT>(wt, xb + g * 512u, xts, j, wm, acc, has_t3);
        if constexpr (DB) buf ^= 1u;
    }
}
#endif

}  // namespace dtr_k3

#if !defined(DTR_IN_MMA_CU)
using namespace tessera;

#ifndef DTR_PRE_TMA
#define DTR_PRE_TMA 0
#endif
#if DTR_PRE_TMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define DTR_PRE_USE_TMA 1
#else
#define DTR_PRE_USE_TMA 0
#endif
#if DTR_PRE_TMA
#define DTR_PRE_ALIGN 128
#else
#define DTR_PRE_ALIGN 16
#endif

#if defined(DTR_FORCE_FP16)
#define DTR_MX8 0
#else
#define DTR_MX8 TESSERA_TRELLIS_NATIVE_MX8
#endif
#if DTR_MX8
constexpr u32 DTR_TILE = trellis::MX8_TILE;
#else
constexpr u32 DTR_TILE = 512u;
#endif
constexpr u32 DTR_STRIDE = 8u * DTR_TILE;

#define DTR_THREADS 256
#ifndef DTR_PRE_SWIZZLE
#define DTR_PRE_SWIZZLE 16u
#endif
#ifndef DTR_OUT_STREAM_MB
#define DTR_OUT_STREAM_MB 8u
#endif
#ifndef DTR_T4_BLK
#define DTR_T4_BLK 2
#endif
#ifndef DTR_RED_BLK
#define DTR_RED_BLK 4
#endif
#ifndef DTR_PREP_BLK
#if defined(PTR_PREFILL) && DTR_MX8
#define DTR_PREP_BLK 6
#else
#define DTR_PREP_BLK 4
#endif
#endif
#if defined(DTR_PRE_ROT) && DTR_PRE_ROT
constexpr bool DTR_PREP_WHT = false;
#if defined(DTR_FORCE_FP16)
#define DTR_PREP_HEAD(...) extern "C" __global__ __launch_bounds__(DTR_THREADS, DTR_PREP_BLK) void dtr_prep_f16_pr(__VA_ARGS__)
#else
#define DTR_PREP_HEAD(...) extern "C" __global__ __launch_bounds__(DTR_THREADS, DTR_PREP_BLK) void dtr_prep_pr(__VA_ARGS__)
#endif
#else
constexpr bool DTR_PREP_WHT = true;
#if defined(DTR_FORCE_FP16)
#define DTR_PREP_HEAD(...) extern "C" __global__ __launch_bounds__(DTR_THREADS, DTR_PREP_BLK) void dtr_prep_f16(__VA_ARGS__)
#else
#define DTR_PREP_HEAD(...) extern "C" __global__ __launch_bounds__(DTR_THREADS, DTR_PREP_BLK) void dtr_prep(__VA_ARGS__)
#endif
#endif
#ifdef DTR_T8_BLK
#define DTR_T8_K2_BLK DTR_T8_BLK
#else
#define DTR_T8_BLK 2
#define DTR_T8_K2_BLK (DTR_MX8 ? 3 : 2)
#endif
#ifndef DTR_T12_BLK
#define DTR_T12_BLK 2
#endif
#ifndef DTR_T16_BLK
#define DTR_T16_BLK ((!DTR_MX8 && __CUDA_ARCH__ < 800) ? 1 : 2)
#endif
#ifndef DTR_GEN4_BLK
#define DTR_GEN4_BLK 2
#define DTR_GEN4_DEFAULT 1
#endif
#ifndef DTR_GEN8_BLK
#define DTR_GEN8_BLK 2
#define DTR_GEN8_DEFAULT 1
#endif
#ifndef DTR_GEN12_BLK
#define DTR_GEN12_BLK 2
#endif
#ifndef DTR_GEN16_BLK
#if __CUDA_ARCH__ == 750 && PRE_ONLY_K2 == 9 && PRE_ONLY_BOOK == 3
#define DTR_GEN16_BLK 1
#else
#define DTR_GEN16_BLK 2
#endif
#endif
template <u32 NT, u32 W = 2048u, bool SPLIT = false>
union alignas(DTR_PRE_ALIGN) dtr_pre_smem {
    static constexpr bool HALF = (!DTR_MX8 && ((NT >= 8u && W > 2048u) || (DTR_PRE_TMA && ((NT >= 4u && W > 2048u) || (NT >= 8u && W == 2048u))) || (NT >= 12u && W == 2048u && __CUDA_ARCH__ >= 1200)));
    static constexpr bool W_DIR = (W == 0u) || (DTR_MX8 && ((W > 2048u && NT >= 8u) || W == 2048u));
    static constexpr u32 BS = (HALF || (W_DIR && (DTR_MX8 || NT < 16u))) ? 2u : ((NT <= 4u || (NT <= 8u && W <= 2048u) || (DTR_MX8 && NT == 12u && W <= 2048u) || (DTR_MX8 && NT == 16u && W <= 1024u)) ? 2u : 1u);
    static constexpr u32 WS = (HALF || (DTR_MX8 && !W_DIR)) ? 2u : ((W_DIR || (NT == 16u && W > 2048u)) ? 1u : 2u);
    static constexpr u32 BW = NT * (HALF ? (DTR_TILE / 2u) : DTR_TILE), WW = W_DIR ? 4u : (HALF ? (W / 2u) : W);
    static constexpr u32 K_BYTES = (BS * BW + WS * WW) * 4u;
    static constexpr u32 EP_STEP = (NT % 8u == 0u && K_BYTES >= 64u * 132u * 4u) ? 8u : ((NT < 4u) ? NT : 4u);
    static constexpr u32 EP_STRIDE = (K_BYTES >= 32u * 132u * 4u) ? 132u : 128u;
    static constexpr u32 ROT_STEP = (NT < 4u) ? NT : 4u;
    struct {
        u32 btab[BS][BW];
        u32 wtiles[WS][WW];
#if DTR_PRE_TMA
        u64 mbar[2];
#endif
    } k;
    struct { float out[32][128]; u32 rot[4 * DTR_TILE]; } e;
    float ep[EP_STEP * 8u][EP_STRIDE];
};

template <u32 K2, u32 BOOK, bool HALF = false>
static __device__ __forceinline__ void dtr_load_w(
    u32* dst, const u8* gb, u32 half, bool aligned, u32 tid, u64 w_pol) {
    if constexpr (HALF) {
        constexpr u32 HW = trellis::blk_words_b<K2, BOOK> / 2u, CH = HW / 4u;
        const u8* src = gb + half * (HW * 4u);
        if (aligned) {
#pragma unroll
            for (u32 c = 0u; c < (CH + 255u) / 256u; c++) {
                u32 i = c * 256u + tid;
                if (i < CH) {
                    u32* p = dst + (i << 2u);
                    asm volatile("" : "+l"(p));
                    matmul::cp16_evict(p, src + (i << 4u), true, w_pol);
                }
            }
            return;
        }
        for (u32 i = tid; i < HW; i += 256u) dst[i] = trellis::ld_nc_u32(src + (i << 2u));
        return;
    }
    (void)half;
    if (aligned) {
#pragma unroll
        for (u32 c = 0u; c < trellis::blk_regs_b<K2, BOOK> / 4u; c++) {
            if (!trellis::blk_part_b<K2, BOOK>(c, tid)) continue;
            u32* p = dst + 1024u * c + (tid << 2u);
            // Keep sm_120 ptxas from folding smem base into LDGSTS.
            asm volatile("" : "+l"(p));
            matmul::cp16_evict(p, gb + 4096u * c + (tid << 4u), true, w_pol);
        }
        return;
    }
    u32 reg[trellis::blk_regs_b<K2, BOOK>];
    trellis::blk_load_b<K2, BOOK>(gb, tid, false, reg);
    trellis::blk_store_b<K2, BOOK>(reg, tid, dst);
}

#if !defined(PTR_PREFILL) && DTR_PRE_USE_TMA
template <u32 K2, u32 BOOK, u32 BS, u32 WW, bool HALF, u32 BW, typename LoadX, typename RunMma>
static __device__ __forceinline__ bool dtr_tma_kloop(
    const u8* gb, u64 sG, bool aligned, u32 blk_per, u32 tid, u32 (*wtiles)[WW],
    u32 (*btab)[BW], u64* mbar, bool keep_l2, LoadX load_x, RunMma run_mma) {
    if constexpr (!HALF && BS < 2u) return false;
    if (!aligned || (sG & 15ull) != 0ull) return false;
    constexpr u32 W_BYTES = (HALF ? (trellis::blk_words_b<K2, BOOK> / 2u) : trellis::blk_words_b<K2, BOOK>) * 4u;
    static_assert(W_BYTES <= WW * 4u && (W_BYTES & 15u) == 0u, "TMA weight bytes mismatch");
    u32 total = HALF ? (blk_per * 2u) : blk_per;
    if (total == 0u) return true;
    u64 w_pol = matmul::tma_pol(keep_l2);
    if (tid == 0u) {
        matmul::tma_init2(mbar);
        matmul::tma_issue(wtiles[0], gb, W_BYTES, &mbar[0], w_pol);
    }
    load_x(btab[0], 0u, 0u);
    matmul::cp_commit();
    prim::block_sync();
    u32 ph0 = 0u, ph1 = 0u;
    for (u32 step = 0u; step < total; step++) {
        u32 st = step & 1u, nxt = step + 1u;
        matmul::cp_wait0();
        matmul::mbar_wait(&mbar[st], (st == 0u) ? ph0 : ph1);
        if (st == 0u) ph0 ^= 1u; else ph1 ^= 1u;
        prim::block_sync();
        if (nxt < total) {
            u32 nh = HALF ? (nxt & 1u) : 0u;
            if (!HALF || nh == 0u) gb += sG;
            if (tid == 0u) {
                matmul::tma_issue(wtiles[st ^ 1u], gb + (HALF ? nh * W_BYTES : 0u), W_BYTES,
                                  &mbar[st ^ 1u], w_pol);
            }
            load_x(btab[st ^ 1u], HALF ? (nxt >> 1u) : nxt, nh);
            matmul::cp_commit();
        }
        run_mma(wtiles[st], btab[st]);
    }
    prim::block_sync();
    if (tid == 0u) matmul::tma_inval2(mbar);
    return true;
}
#endif

template <u32 K2, u32 BOOK, u32 NT, bool HALF, bool CHECK>
static __device__ __forceinline__ void dtr_mma_loop(
    const u32* wtiles, const u32* xb, u32 j, u32 active_ti, const trellis::word_map& wm,
    float acc[NT][4]) {
    constexpr u32 TW = trellis::tile_words_b<K2, BOOK>, U_MAX = HALF ? 4u : 8u, XTS = HALF ? 256u : 512u;
#pragma unroll
    for (u32 u = 0u; u < U_MAX; u++) {
        u32 fa[4];
        trellis::decode_tile_b<K2, BOOK>(wtiles + (u * 8u + j) * TW, wm, fa);
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) if (!CHECK || ti < active_ti) {
            uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * XTS + u * 64u);
            u32 fb[2] = {b2.x, b2.y}; trellis::mma_m16n8k16(acc[ti], fa, fb);
        }
    }
}

template <u32 K, u32 S>
static __device__ __forceinline__ u32 dtr_wide_st(u32 hi, u32 lo) {
    if constexpr (K * S <= 32u) return trellis::word_at<16u>(hi, lo, K * S);
    else return (lo >> (48u - K * S)) & 0xFFFFu;
}

template <u32 K2, u32 NT>
static __device__ __forceinline__ void dtr_mma_wide_pipe(
    const u32* wtiles, const u32* xb, u32 j, const trellis::word_map& wm, float acc[NT][4]) {
    constexpr u32 K = K2 / 2u, TW = 4u * K2;
    u32 i0 = wm.i0, i1 = wm.i1, i2 = (i1 + 1u == TW) ? 0u : (i1 + 1u), sh = wm.sh;
    auto dec = [&](const u32* tw, u32 out[4]) {
        u32 a = tw[i0], b = tw[i1], c = tw[i2];
        u32 hi = trellis::shf_l(b, a, sh), lo = trellis::shf_l(c, b, sh);
        out[0] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 0u>(hi, lo), dtr_wide_st<K, 1u>(hi, lo));
        out[1] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 4u>(hi, lo), dtr_wide_st<K, 5u>(hi, lo));
        out[2] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 2u>(hi, lo), dtr_wide_st<K, 3u>(hi, lo));
        out[3] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 6u>(hi, lo), dtr_wide_st<K, 7u>(hi, lo));
    };
    u32 fa[4];
    dec(wtiles + j * TW, fa);
#pragma unroll
    for (u32 u = 0u; u < 4u; u++) {
        u32 fa_n[4], a_n = 0u, b_n = 0u, c_n = 0u, hi_n = 0u, lo_n = 0u;
        const u32* tw_n = wtiles + ((u + 1u) * 8u + j) * TW;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * 256u + u * 64u);
            u32 fb[2] = {b2.x, b2.y}; trellis::mma_m16n8k16(acc[ti], fa, fb);
            if (u < 3u) {
                constexpr u32 S0 = (NT == 16u) ? 1u : 0u, S1 = (NT == 16u) ? 4u : 2u;
                constexpr u32 S2 = (NT == 16u) ? 6u : 3u, S3 = (NT == 16u) ? 8u : 4u;
                constexpr u32 S4 = (NT == 16u) ? 10u : 5u, S5 = (NT == 16u) ? 12u : 6u;
                if (ti == S0) { a_n = tw_n[i0]; b_n = tw_n[i1]; c_n = tw_n[i2]; }
                if (ti == S1) { hi_n = trellis::shf_l(b_n, a_n, sh); lo_n = trellis::shf_l(c_n, b_n, sh); }
                if (ti == S2) fa_n[0] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 0u>(hi_n, lo_n), dtr_wide_st<K, 1u>(hi_n, lo_n));
                if (ti == S3) fa_n[2] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 2u>(hi_n, lo_n), dtr_wide_st<K, 3u>(hi_n, lo_n));
                if (ti == S4) fa_n[1] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 4u>(hi_n, lo_n), dtr_wide_st<K, 5u>(hi_n, lo_n));
                if (ti == S5) fa_n[3] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 6u>(hi_n, lo_n), dtr_wide_st<K, 7u>(hi_n, lo_n));
            }
        }
        if (u < 3u) { fa[0] = fa_n[0]; fa[1] = fa_n[1]; fa[2] = fa_n[2]; fa[3] = fa_n[3]; }
    }
}

#if !defined(PTR_PREFILL)
template <u32 NT, bool HALF = false>
static __device__ __forceinline__ void dtr_load_x(
    u32* dst_base, const u32* xpre, u32 c0, u32 half, u32 blk_total, u32 rblk, u32 active_ti, u32 tid) {
    if constexpr (NT < 8u) {
        u32 r0 = rblk * (8u * NT), rt = r0 >> 6u, ti0 = (r0 >> 3u) & 7u;
        if constexpr (HALF) {
            const u32* src = xpre + (u64(rt) * blk_total + c0) * DTR_STRIDE + ti0 * 512u + half * 256u;
            for (u32 i = tid; i < active_ti * 64u; i += 256u) {
                u32 ti = i >> 6u, off = (i & 63u) << 2u;
                matmul::cp16(dst_base + ti * 256u + off, src + ti * 512u + off, true);
            }
            return;
        }
        u32 n_v4 = active_ti * (DTR_TILE >> 2u);
        const u32* src = xpre + (u64(rt) * blk_total + c0) * DTR_STRIDE + ti0 * DTR_TILE;
        for (u32 i = tid; i < n_v4; i += 256u) matmul::cp16(dst_base + (i << 2u), src + (i << 2u), true);
        return;
    }
    if constexpr (NT % 8u != 0u) {
        u32 g0 = rblk * NT;
        constexpr u32 TW = HALF ? (DTR_TILE / 2u) : DTR_TILE, TV4 = TW >> 2u;
        for (u32 i = tid; i < active_ti * TV4; i += 256u) {
            u32 s = i / TV4, off = (i % TV4) << 2u, g = g0 + s;
            const u32* src = xpre + (u64(g >> 3u) * blk_total + c0) * DTR_STRIDE + (g & 7u) * DTR_TILE + (HALF ? half * TW : 0u) + off;
            matmul::cp16(dst_base + s * TW + off, src, true);
        }
        return;
    }
    constexpr u32 SUBS = NT / 8u;
    if (active_ti == NT) {
#pragma unroll
        for (u32 s = 0u; s < SUBS; s++) {
            u32 rt = rblk * SUBS + s;
            if constexpr (HALF) {
                const u32* src = xpre + (u64(rt) * blk_total + c0) * DTR_STRIDE + half * 256u;
                u32* dst = dst_base + s * 2048u;
#pragma unroll
                for (u32 c = 0u; c < 2u; c++) { u32 i = c * 256u + tid, ti = i >> 6u, off = (i & 63u) << 2u; matmul::cp16(dst + ti * 256u + off, src + ti * 512u + off, true); }
            } else {
                const u32* src = xpre + (u64(rt) * blk_total + c0) * DTR_STRIDE;
                u32* dst = dst_base + s * DTR_STRIDE;
                constexpr u32 NV4 = 8u * (DTR_TILE >> 2u);
#pragma unroll
                for (u32 c = 0u; c < (NV4 + 255u) / 256u; c++) { u32 i = c * 256u + tid; if (i < NV4) matmul::cp16(dst + (i << 2u), src + (i << 2u), true); }
            }
        }
        return;
    }
#pragma unroll
    for (u32 s = 0u; s < SUBS; s++) {
        u32 want = (active_ti > s * 8u) ? min(active_ti - s * 8u, 8u) : 0u;
        if (want == 0u) continue;
        u32 rt = rblk * SUBS + s;
        if constexpr (HALF) {
            const u32* src = xpre + (u64(rt) * blk_total + c0) * DTR_STRIDE + half * 256u;
            u32* dst = dst_base + s * 2048u;
            for (u32 i = tid; i < want * 64u; i += 256u) { u32 ti = i >> 6u, off = (i & 63u) << 2u; matmul::cp16(dst + ti * 256u + off, src + ti * 512u + off, true); }
        } else {
            const u32* src = xpre + (u64(rt) * blk_total + c0) * DTR_STRIDE;
            u32* dst = dst_base + s * DTR_STRIDE;
            for (u32 i = tid; i < want * (DTR_TILE >> 2u); i += 256u) matmul::cp16(dst + (i << 2u), src + (i << 2u), true);
        }
    }
}
#endif

// Streaming load of four epilogue-other elements.
static __device__ __forceinline__ void dtr_load_o4_cs(const mma::o_t* p, float out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#if defined(O_BF16)
    uint2 b2;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(b2.x), "=r"(b2.y) : "l"(p));
    out[0] = __uint_as_float((b2.x & 0xFFFFu) << 16u);
    out[1] = __uint_as_float(b2.x & 0xFFFF0000u);
    out[2] = __uint_as_float((b2.y & 0xFFFFu) << 16u);
    out[3] = __uint_as_float(b2.y & 0xFFFF0000u);
#else
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(out[0]), "=f"(out[1]), "=f"(out[2]), "=f"(out[3]) : "l"(p));
#endif
#else
    mma::load_o4(p, out);
#endif
}

// Loads per-column or bias-add epilogue terms unless clamped ReLU^2 runs.
static __device__ __forceinline__ void dtr_load_bias4(
    const mma::o_t* other, const u8* bias_p, u32 base, u32 mode, bool rot_out, float bias[4]) {
#if defined(DTR_CLAMP_BITS)
    (void)other; (void)bias_p; (void)base; (void)mode; (void)rot_out; (void)bias;
#else
    u32 eb = epi::code(mode);
    if (epi::per_col(eb)) trellis::load_o4(other + base, bias);
    else if (!rot_out && eb == EPI_BIAS_ADD) matmul::load_b4(bias_p, base, epi::bias_bf16(mode), bias);
#endif
}

// Applies epilogue, or softcap-clamped ReLU^2 when `DTR_CLAMP_BITS` is set.
static __device__ __forceinline__ void dtr_epi_rot4(
    const mma::o_t* other, u64 off, const float b[4], float v[4], u32 mode) {
#if defined(DTR_CLAMP_BITS)
    (void)other; (void)off; (void)b; (void)mode;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        float r = fmaxf(prim::softcap_bits(v[i], u32(DTR_CLAMP_BITS)), 0.0f);
        v[i] = r * r;
    }
#else
    matmul::apply_epi4(other, off, b, v, mode);
#endif
}

// Applies epilogue with optional streaming load for per-output residual.
static __device__ __forceinline__ void dtr_apply_epi4(
    const mma::o_t* other, u64 off, const float b[4], float v[4], u32 mode, bool cs) {
#if defined(DTR_CLAMP_BITS)
    (void)cs;
    dtr_epi_rot4(other, off, b, v, mode);
#else
    u32 code = epi::code(mode);
    float o[4] = {b[0], b[1], b[2], b[3]};
    if (epi::per_out(code)) {
        if (cs) dtr_load_o4_cs(other + off, o);
        else mma::load_o4(other + off, o);
        if (code == EPI_BIAS_ADD) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) { if (epi::col_scale(mode)) v[i] *= b[i]; else o[i] += b[i]; }
        }
    }
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] = epi::apply(v[i], code, o[i]);
#endif
}

// Streaming store of four output elements.
static __device__ __forceinline__ void dtr_store_y4_cs(mma::y_t* p, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#if defined(Y_BF16)
    u32 b0 = mma::f32x2_to_bf16x2(v.x, v.y), b1 = mma::f32x2_to_bf16x2(v.z, v.w);
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(b0), "r"(b1) : "memory");
#else
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#endif
#else
    mma::store_y4(p, v);
#endif
}
#endif  // !DTR_IN_MMA_CU
#endif
