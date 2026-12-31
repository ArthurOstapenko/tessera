// K2=8 (4-bit) shift-free decode, 32-bit SMEM MMA, and register-direct helpers.

#ifndef TESSERA_MOE_DECODE_K4_CUH
#define TESSERA_MOE_DECODE_K4_CUH

#if defined(TESSERA_CUDA)
using namespace tessera;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_mma_sm70(
    const u32* wtiles, const u32* xb, u32 j, u32 lane, bool compact,
    const trellis::word_map& wm, float acc[1][4]) {
    constexpr u32 TW = trellis::tile_words_b<K2, BOOK>;
    u32 boff = (lane & 4u) | ((lane >> 3u) & 1u);
    trellis::Sm70Acc t;
    t.zero();
TESSERA_SM70_U1
    for (u32 u = 0u; u < 8u; u++) {
        u32 fa[4], qa[4], qb[2] = {0u, 0u};
        trellis::decode_tile_b<K2, BOOK>(wtiles + (u * 8u + j) * TW, wm, fa);
        trellis::sm70_prep_a(fa, qa, lane);
        if (compact) {
            if ((lane & 19u) == 0u) {
                const u32* bp = xb + u * 8u + boff;
                qb[0] = bp[0];
                qb[1] = bp[2];
            }
        } else {
            trellis::sm70_btab_b(xb, u * 64u, lane, qb);
        }
        t.mma_qp(qa, qb);
    }
    t.flush_add(acc[0], lane);
}
#endif

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_mma_compact(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, const trellis::word_map& wm,
    float acc[1][4]) {
    constexpr u32 TW = trellis::tile_words_b<K2, BOOK>;
    bool act = (lane < 4u);
    const u32* xb = btab + (lane << 1u);
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) {
        u32 fa[4];
        trellis::decode_tile_b<K2, BOOK>(wtiles + (u * 8u + j) * TW, wm, fa);
        uint2 b2 = act ? *reinterpret_cast<const uint2*>(xb + u * 8u) : make_uint2(0u, 0u);
        u32 fb[2] = {b2.x, b2.y};
        trellis::mma_m16n8k16(acc[0], fa, fb);
    }
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_mma_compact_pair(
    const u32* wg, const u32* wu, const u32* xbg, const u32* xbu, u32 j, u32 lane,
    const trellis::word_map& wm, float acc_g[1][4], float acc_u[1][4]) {
    constexpr u32 TW = trellis::tile_words_b<K2, BOOK>;
    bool act = (lane < 4u);
    const u32* pg = xbg + (lane << 1u);
    const u32* pu = xbu + (lane << 1u);
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) {
        u32 fg[4], fu[4];
        trellis::decode_tile_b<K2, BOOK>(wg + (u * 8u + j) * TW, wm, fg);
        uint2 bg = act ? *reinterpret_cast<const uint2*>(pg + u * 8u) : make_uint2(0u, 0u);
        u32 fbg[2] = {bg.x, bg.y};
        trellis::mma_m16n8k16(acc_g[0], fg, fbg);
        trellis::decode_tile_b<K2, BOOK>(wu + (u * 8u + j) * TW, wm, fu);
        uint2 bu = act ? *reinterpret_cast<const uint2*>(pu + u * 8u) : make_uint2(0u, 0u);
        u32 fbu[2] = {bu.x, bu.y};
        trellis::mma_m16n8k16(acc_u[0], fu, fbu);
    }
}

static __device__ __forceinline__ void dec_store_compact(u32* tab, u32 lane, const float v[4]) {
    u32 ks = lane >> 2u, q = lane & 3u, reg = q >> 1u, cl = (q & 1u) << 1u;
    u32* p = tab + (ks * 8u + cl * 2u + reg);
    p[0] = trellis::f32x2_to_f16x2(v[0], v[1]);
    p[2] = trellis::f32x2_to_f16x2(v[2], v[3]);
}

static __device__ __forceinline__ u32 dec_smem_addr(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

static __device__ __forceinline__ u32 dec_ld_w256(const u8* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u32 out;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(out) : "l"(p), "l"(pol));
    return out;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const u32*>(p));
#endif
}

template <u32 BOOK>
static __device__ __forceinline__ void dec_k4_decode_b(u32 b, u32 fa[4]) {
    if constexpr (trellis::e4m3_pair(BOOK) || BOOK == trellis::BOOK_PMUL1X_F16) {
        fa[1] = trellis::decode_pair_state<BOOK>((b >> 8u) & 0xFFFFFu);
        fa[3] = trellis::decode_pair_state<BOOK>(b & 0xFFFFFu);
    } else {
        fa[1] = trellis::decode_pair<BOOK, false>(
            (b >> 12u) & 0xFFFFu, trellis::prmt(b, 0u, 0x4421u));
        fa[3] = trellis::decode_pair<BOOK, false>((b >> 4u) & 0xFFFFu, b & 0xFFFFu);
    }
}

template <u32 BOOK>
static __device__ __forceinline__ void dec_k4_decode_hi(u32 hi, u32 fa[4]) {
    fa[0] = trellis::decode_pair_state<BOOK>(hi >> 12u);
    fa[2] = trellis::decode_pair_state<BOOK>((hi >> 4u) & 0xFFFFFu);
}

template <u32 BOOK>
static __device__ __forceinline__ void dec_k4_decode_a(u32 a, u32 b, u32 fa[4]) {
    u32 hi = trellis::shf_l(b, a, 20u);
    if constexpr (trellis::e4m3_pair(BOOK) || BOOK == trellis::BOOK_PMUL1X_F16) {
        dec_k4_decode_hi<BOOK>(hi, fa);
    } else {
        fa[0] = trellis::decode_pair<BOOK, false>(hi >> 16u, (hi >> 12u) & 0xFFFFu);
        fa[2] = trellis::decode_pair<BOOK, false>(trellis::prmt(hi, 0u, 0x4421u), b >> 16u);
    }
}

template <u32 BOOK>
static __device__ __forceinline__ void dec_k4_decode_ab(u32 a, u32 b, u32 fa[4]) {
    dec_k4_decode_a<BOOK>(a, b, fa);
    dec_k4_decode_b<BOOK>(b, fa);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <u32 OFF = 0u>
static __device__ __forceinline__ u32 dec_lds_u32(u32 a) {
    u32 v;
    if constexpr (OFF == 0u) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
    else asm volatile("ld.shared.u32 %0, [%1 + %2];" : "=r"(v) : "r"(a), "n"(OFF) : "memory");
    return v;
}

template <u32 OFF = 0u>
static __device__ __forceinline__ uint2 dec_lds_v2_u32(u32 a) {
    uint2 v;
    if constexpr (OFF == 0u) {
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
    } else {
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2 + %3];" : "=r"(v.x), "=r"(v.y) : "r"(a), "n"(OFF) : "memory");
    }
    return v;
}

template <u32 BOOK, u32 U>
static __device__ __forceinline__ void dec_mma_k4_step(
    u32 wa0, u32 wa1, u32 ba, u32 b_step, u32 a, u32 b, float acc[4]) {
    uint2 b2 = dec_lds_v2_u32<0u>(ba);
    u32 hi = trellis::shf_l(b, a, 20u);
    u32 na = 0u, nb = 0u;
    if constexpr (U + 1u < 8u) na = dec_lds_u32<(U + 1u) * 1024u>(wa0);
    u32 fa[4];
    if constexpr (trellis::e4m3_pair(BOOK) || BOOK == trellis::BOOK_PMUL1X_F16) {
        dec_k4_decode_b<BOOK>(b, fa);
        if constexpr (U + 1u < 8u) nb = dec_lds_u32<(U + 1u) * 1024u>(wa1);
        dec_k4_decode_hi<BOOK>(hi, fa);
    } else {
        fa[0] = trellis::decode_pair<BOOK, false>(hi >> 16u, (hi >> 12u) & 0xFFFFu);
        fa[2] = trellis::decode_pair<BOOK, false>(trellis::prmt(hi, 0u, 0x4421u), b >> 16u);
        dec_k4_decode_b<BOOK>(b, fa);
        if constexpr (U + 1u < 8u) nb = dec_lds_u32<(U + 1u) * 1024u>(wa1);
    }
    u32 fb[2] = {b2.x, b2.y};
    trellis::mma_m16n8k16(acc, fa, fb);
    if constexpr (U + 1u < 8u) {
        dec_mma_k4_step<BOOK, U + 1u>(wa0, wa1, ba + b_step, b_step, na, nb, acc);
    }
}

// Software-pipelined 32-bit SMEM MMA for K2=8 non-q7x tiles.
template <u32 BOOK>
static __device__ __forceinline__ void dec_mma_k4(
    const u32* wt, const u32* xb, u32 j, u32 lane, bool c_one, float acc[4]) {
    u32 wbase = dec_smem_addr(wt) + (j << 7u);
    u32 wa0 = wbase + (((lane + 31u) & 31u) << 2u);
    u32 wa1 = wbase + (lane << 2u);
    u32 ba = dec_smem_addr(xb) + (c_one ? ((lane & 3u) << 3u) : 0u);
    u32 b_step = c_one ? 32u : 256u;
    u32 a = dec_lds_u32<0u>(wa0), b = dec_lds_u32<0u>(wa1);
    dec_mma_k4_step<BOOK, 0u>(wa0, wa1, ba, b_step, a, b, acc);
}

// Compact rolled K2=8 SMEM MMA for cold unaligned fallback paths.
template <u32 BOOK>
static __device__ __forceinline__ void dec_mma_k4_cold(
    const u32* wt, const u32* xb, u32 j, u32 lane, bool c_one, float acc[4]) {
    u32 wbase = dec_smem_addr(wt) + (j << 7u);
    u32 wa0 = wbase + (((lane + 31u) & 31u) << 2u);
    u32 wa1 = wbase + (lane << 2u);
    u32 ba = dec_smem_addr(xb) + (c_one ? ((lane & 3u) << 3u) : 0u);
    u32 b_step = c_one ? 32u : 256u;
#pragma unroll 1
    for (u32 u = 0u; u < 8u; u++) {
        u32 a = dec_lds_u32<0u>(wa0), b = dec_lds_u32<0u>(wa1);
        uint2 b2 = dec_lds_v2_u32<0u>(ba);
        wa0 += 1024u; wa1 += 1024u; ba += b_step;
        u32 fa[4];
        dec_k4_decode_ab<BOOK>(a, b, fa);
        u32 fb[2] = {b2.x, b2.y};
        trellis::mma_m16n8k16(acc, fa, fb);
    }
}

// Warp-register-direct K2=8 chunk with SHFL latency hiding.
template <u32 BOOK>
static __device__ __forceinline__ void dec_reg_k4_chunk(
    const u8* wp, const u8* wp_nxt, bool has_nxt, u64 pol, const u32* btab, u32 lane,
    bool compact, u32 raw[4], float acc[4]) {
    u32 ba = dec_smem_addr(btab) + ((compact ? (lane & 3u) : lane) << 3u);
    u32 b_step = compact ? 32u : 256u;
    u32 src = (lane + 31u) & 31u;
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) {
        u32 cur = raw[u & 3u];
        if (u < 4u) raw[u] = dec_ld_w256(wp + (u + 4u) * 1024u, pol);
        else if (has_nxt) raw[u & 3u] = dec_ld_w256(wp_nxt + (u - 4u) * 1024u, pol);
        u32 a = trellis::shfl_u32(cur, src);
        uint2 b2 = dec_lds_v2_u32<0u>(ba);
        ba += b_step;
        u32 fa[4];
        dec_k4_decode_b<BOOK>(cur, fa);
        dec_k4_decode_a<BOOK>(a, cur, fa);
        u32 fb[2] = {b2.x, b2.y};
        trellis::mma_m16n8k16(acc, fa, fb);
    }
}
#endif

#endif  // TESSERA_CUDA
#endif  // TESSERA_MOE_DECODE_K4_CUH
