#pragma once
// Blackwell INT8 m16n8k32 prefill path for BOOK_PMUL1X_F16 and BOOK_MUL1_F16.
#if defined(TESSERA_CUDA) && defined(PF_INT8_F16) && PF_INT8_F16 != 0

namespace pf_s8 {

using namespace tessera;

constexpr u32 TILE = 264u;
constexpr float BOOK_SCALE = 4.0f * trellis::book_scale<trellis::BOOK_PMUL1X_F16>();
constexpr float BOOK_WHT_SCALE = BOOK_SCALE * trellis::INV_SQRT128;

static __device__ __forceinline__ void wht128_unscaled(float v[4]) {
    u32 lane = threadIdx.x & 31u;
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (u32 mask = 1u; mask < 32u; mask <<= 1u) {
        float sign = (lane & mask) ? -1.0f : 1.0f;
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            v[i] = trellis::shfl_xor_f32(v[i], mask) + sign * v[i];
        }
    }
}

static __device__ __forceinline__ u32 f32_to_s8(float x) {
    u32 r;
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ float rcp_approx(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ void store_bfrag_128(
    u32* tile, u32 row, u32 lane, const float v[4], float scale_mul) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float sc = amax * (scale_mul * (1.0f / 127.0f));
    float inv = (amax > 0.0f) ? (127.0f * rcp_approx(amax)) : 0.0f;
    u32 q0 = trellis::prmt(f32_to_s8(v[0] * inv), f32_to_s8(v[1] * inv), 0x0040u);
    u32 q1 = trellis::prmt(f32_to_s8(v[2] * inv), f32_to_s8(v[3] * inv), 0x0040u);
    u32 peer_q0 = __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
    u32 peer_q1 = __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
    u32 ks32 = lane >> 3u, sub = lane & 7u;
    u32 reg = sub >> 2u, hi_half = (sub >> 1u) & 1u, t0 = (sub & 1u) << 1u;
    u32 w = hi_half ? trellis::prmt(peer_q1, q1, 0x5410u) : trellis::prmt(q0, peer_q0, 0x5410u);
    tile[(ks32 * 32u + row * 4u + t0 + hi_half) * 2u + reg] = w;
    if (lane == 0u) reinterpret_cast<float*>(tile + 256u)[row] = sc;
}

static __device__ __forceinline__ void mma_s8_z(int d[4], const u32 a[4], const u32 b[2]) {
    u32 z = 0u;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(z));
}

static __device__ __forceinline__ u32 decode_pmul1x_x4(u32 w0, u32 w1) {
    u32 x1_0 = w0 * trellis::PMUL1X_1, x2_0 = w0 * trellis::PMUL1X_2;
    u32 b0 = trellis::prmt(x1_0, x2_0, 0x7610u), b1 = trellis::prmt(x1_0, x2_0, 0x5432u);
    u32 s0, s1;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s0) : "r"(b0), "r"(0x40404040u), "r"(0x80C0u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s1) : "r"(b1), "r"(0x40404040u), "r"(0x8100u));
    u32 x1_1 = w1 * trellis::PMUL1X_1, x2_1 = w1 * trellis::PMUL1X_2;
    u32 b2 = trellis::prmt(x1_1, x2_1, 0x7610u), b3 = trellis::prmt(x1_1, x2_1, 0x5432u);
    u32 s2, s3;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s2) : "r"(b2), "r"(0x40404040u), "r"(0x80C0u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s3) : "r"(b3), "r"(0x40404040u), "r"(0x8100u));
    u32 p01 = trellis::prmt(s0, s1, 0x0051u);
    u32 p23 = trellis::prmt(s2, s3, 0x0051u);
    return trellis::prmt(p01, p23, 0x5410u);
}

static __device__ __forceinline__ u32 decode_mul1_x2(u32 w0, u32 w1) {
    u32 s0, s1;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s0) : "r"(w0 * trellis::MUL1), "r"(0x40404040u), "r"(0x80C0u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s1) : "r"(w1 * trellis::MUL1), "r"(0x40404040u), "r"(0x8100u));
    return trellis::prmt(s0, s1, 0x0051u);
}

static __device__ __forceinline__ u32 decode_mul1_x4(u32 w0, u32 w1, u32 w2, u32 w3) {
    return trellis::prmt(decode_mul1_x2(w0, w1), decode_mul1_x2(w2, w3), 0x5410u);
}

// Decodes one staged 16x16 weight tile from shared memory.
template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void decode_tile_words(
    u32 a, u32 b, u32 c, u32 sh, u32& r_lo, u32& r_hi) {
    if constexpr (K2 > 8u) {
        u32 hi = trellis::shf_l(b, a, sh);
        u32 lo = trellis::shf_l(c, b, sh);
        if constexpr (BOOK == trellis::BOOK_MUL1_F16) {
            if constexpr (K2 == 12u) {
                u32 mid = trellis::prmt(lo, hi, 0x5432u);
                r_lo = decode_mul1_x4(
                    trellis::prmt(hi, 0u, 0x4432u), (hi >> 10u) & 0xFFFFu,
                    (hi >> 4u) & 0xFFFFu, (mid >> 14u) & 0xFFFFu);
                r_hi = decode_mul1_x4(
                    trellis::prmt(mid, 0u, 0x4421u), (mid >> 2u) & 0xFFFFu,
                    (lo >> 12u) & 0xFFFFu, (lo >> 6u) & 0xFFFFu);
            } else if constexpr (K2 == 10u) {
                u32 mid = trellis::prmt(lo, hi, 0x5432u);
                r_lo = decode_mul1_x4(
                    trellis::prmt(hi, 0u, 0x4432u), (hi >> 11u) & 0xFFFFu,
                    (hi >> 6u) & 0xFFFFu, (hi >> 1u) & 0xFFFFu);
                r_hi = decode_mul1_x4(
                    (mid >> 12u) & 0xFFFFu, (mid >> 7u) & 0xFFFFu,
                    (mid >> 2u) & 0xFFFFu, (lo >> 13u) & 0xFFFFu);
            } else {
                constexpr u32 K = K2 / 2u;
                auto s16 = [&](u32 off) -> u32 {
                    return (off <= 32u) ? trellis::word_at<16u>(hi, lo, off) : ((lo >> (48u - off)) & 0xFFFFu);
                };
                r_lo = decode_mul1_x4(s16(0u), s16(K), s16(2u * K), s16(3u * K));
                r_hi = decode_mul1_x4(s16(4u * K), s16(5u * K), s16(6u * K), s16(7u * K));
            }
        } else {
            r_lo = decode_pmul1x_x4(trellis::word_at<12u>(hi, 0u, 0u), trellis::word_at<12u>(hi, 0u, K2));
            r_hi = decode_pmul1x_x4(trellis::word_at<12u>(hi, lo, 2u * K2), trellis::word_at<12u>(hi, lo, 3u * K2));
        }
    } else if constexpr (K2 == 8u) {
        (void)c;
        (void)sh;
        u32 hi = trellis::shf_l(b, a, 20u);
        if constexpr (BOOK == trellis::BOOK_MUL1_F16) {
            r_lo = decode_mul1_x4(hi >> 16u, (hi >> 12u) & 0xFFFFu, trellis::prmt(hi, 0u, 0x4421u), b >> 16u);
            r_hi = decode_mul1_x4((b >> 12u) & 0xFFFFu, trellis::prmt(b, 0u, 0x4421u), (b >> 4u) & 0xFFFFu, b & 0xFFFFu);
        } else {
            r_lo = decode_pmul1x_x4(hi >> 12u, (hi >> 4u) & 0xFFFFFu);
            r_hi = decode_pmul1x_x4((b >> 8u) & 0xFFFFFu, b & 0xFFFFFu);
        }
    } else {
        (void)c;
        u32 hi = trellis::shf_l(b, a, sh), lo = b << sh;
        if constexpr (BOOK == trellis::BOOK_MUL1_F16) {
            constexpr u32 K = K2 / 2u;
            r_lo = decode_mul1_x4(
                trellis::word_at<16u>(hi, lo, 0u), trellis::word_at<16u>(hi, lo, K),
                trellis::word_at<16u>(hi, lo, 2u * K), trellis::word_at<16u>(hi, lo, 3u * K));
            r_hi = decode_mul1_x4(
                trellis::word_at<16u>(hi, lo, 4u * K), trellis::word_at<16u>(hi, lo, 5u * K),
                trellis::word_at<16u>(hi, lo, 6u * K), trellis::word_at<16u>(hi, lo, 7u * K));
        } else {
            r_lo = decode_pmul1x_x4(trellis::word_at<12u>(hi, lo, 0u), trellis::word_at<12u>(hi, lo, K2));
            r_hi = decode_pmul1x_x4(trellis::word_at<12u>(hi, lo, 2u * K2), trellis::word_at<12u>(hi, lo, 3u * K2));
        }
    }
}

using pf_tma::lds_u32;
using pf_tma::lds_v2_f32;
using pf_tma::lds_v2_u32;
using pf_tma::smem_addr;
#if PF_USE_TMA
using pf_tma::mbar_init;
using pf_tma::mbar_wait;
using pf_tma::tma_init2;
using pf_tma::tma_inval2;
using pf_tma::tma_issue;
using pf_tma::tma_pair_loop;
using pf_tma::tma_pipe;
using pf_tma::tma_single_b1_loop;
using pf_tma::tma_single_loop;
#endif

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ u32 pack_wm(u32 lane) {
    constexpr u32 TW = 4u * K2;
    trellis::word_map wm = trellis::book_map<K2, BOOK, false>(lane);
    u32 i2 = (wm.i1 + 1u == TW) ? 0u : (wm.i1 + 1u);
    return wm.i0 | (wm.i1 << 8u) | (i2 << 16u) | (wm.sh << 24u);
}

#define PF_S8_SWITCH_K2(BOOK, MAX_K2, EK, CALL) \
    do { \
        if ((EK) == 4u) { CALL(4u); } \
        else if ((EK) == 6u) { CALL(6u); } \
        else if ((EK) == 8u) { CALL(8u); } \
        else { \
            if constexpr ((BOOK) == trellis::BOOK_PMUL1X_F16) { \
                if ((EK) == 3u) { CALL(3u); } \
                else if ((EK) == 5u) { CALL(5u); } \
                else { \
                    if constexpr ((MAX_K2) >= 9u) { if ((EK) == 9u) { CALL(9u); } else { __trap(); } } \
                    else { __trap(); } \
                } \
            } else { \
                if constexpr ((MAX_K2) >= 12u) { \
                    if ((EK) == 10u) { CALL(10u); } else if ((EK) == 12u) { CALL(12u); } else { __trap(); } \
                } else if constexpr ((MAX_K2) >= 10u) { \
                    if ((EK) == 10u) { CALL(10u); } else { __trap(); } \
                } else { __trap(); } \
            } \
        } \
    } while (0)

template <u32 BOOK, u32 MAX_K2 = 8u>
static __device__ __forceinline__ u32 pack_wm_rt(u32 ek, u32 lane) {
    u32 r = 0u;
#define PF_WM_CALL(K) r = pack_wm<K, BOOK>(lane)
    PF_S8_SWITCH_K2(BOOK, MAX_K2, ek, PF_WM_CALL);
#undef PF_WM_CALL
    return r;
}

template <u32 MAX_K2>
static __device__ __forceinline__ void ld_w_rt(
    u32 ek, const u8* base, u32 tid, bool aligned, u64 pol, u32* pref) {
    constexpr u32 CHUNKS = (MAX_K2 + 3u) / 4u;
    u32 lim = ek << 6u;
#pragma unroll
    for (u32 c = 0u; c < CHUNKS; c++) {
        if (tid + (c << 8u) >= lim) continue;
        const u8* p = base + (c << 12u) + (tid << 4u);
        u32* d = pref + (c << 2u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (aligned) {
            asm volatile(
                "ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "l"(p), "l"(pol));
            continue;
        }
#else
        (void)pol;
#endif
        if (aligned) {
            trellis::ld_nc_v4<false>(p, d);
        } else {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) d[i] = trellis::ld_nc_u32(p + (i << 2u));
        }
    }
}

template <u32 MAX_K2>
static __device__ __forceinline__ void st_w_rt(u32 ek, const u32* pref, u32 tid, u32* smem) {
    constexpr u32 CHUNKS = (MAX_K2 + 3u) / 4u;
    u32 lim = ek << 6u;
    uint4* dst = reinterpret_cast<uint4*>(smem);
#pragma unroll
    for (u32 c = 0u; c < CHUNKS; c++) {
        if (tid + (c << 8u) >= lim) continue;
        const u32* r = pref + (c << 2u);
        dst[(c << 8u) + tid] = make_uint4(r[0], r[1], r[2], r[3]);
    }
}

static __device__ __forceinline__ void scale_accum_s(
    float acc[4], const int id[4], float2 s) {
    acc[0] = fmaf(float(id[0]), s.x, acc[0]);
    acc[1] = fmaf(float(id[1]), s.y, acc[1]);
    acc[2] = fmaf(float(id[2]), s.x, acc[2]);
    acc[3] = fmaf(float(id[3]), s.y, acc[3]);
}

template <u32 K2, u32 BOOK, u32 P>
static __device__ __forceinline__ void dec_p_tile(
    u32 w0, u32 w1, u32 w2, u32 sh, u32 fa[4]) {
    constexpr u32 TWB = 16u * K2, O0 = (P * 16u) * TWB, O1 = O0 + 8u * TWB;
    u32 c0 = 0u, c1 = 0u;
    if constexpr (K2 > 8u) c0 = lds_u32<O0>(w2);
    else (void)w2;
    decode_tile_words<K2, BOOK>(lds_u32<O0>(w0), lds_u32<O0>(w1), c0, sh, fa[0], fa[1]);
    if constexpr (K2 > 8u) c1 = lds_u32<O1>(w2);
    decode_tile_words<K2, BOOK>(lds_u32<O1>(w0), lds_u32<O1>(w1), c1, sh, fa[2], fa[3]);
}

template <u32 NT, u32 BSB, u32 SSB, u32 NP, u32 TI, u32 T_END = NT, u32 B_OFF = 0u, bool CHECK = true>
static __device__ __forceinline__ void mma_ti_run(
    const u32 fa[NP][4], u32 bt_a, u32 sc_a, u32 active_ti, float acc[NT][4]) {
    if constexpr (TI < T_END) {
        if constexpr (CHECK) {
            if ((TI > 0u || B_OFF > 0u) && TI >= active_ti) return;
        } else {
            (void)active_ti;
        }
        constexpr u32 BT = TI - B_OFF, BO = BT * BSB;
        int id[4];
        uint2 b0 = lds_v2_u32<BO>(bt_a);
        u32 fb0[2] = {b0.x, b0.y};
        mma_s8_z(id, fa[0], fb0);
        uint2 b1 = lds_v2_u32<BO + 256u>(bt_a);
        u32 fb1[2] = {b1.x, b1.y};
        trellis::mma_s8_k32(id, fa[1], fb1);
        if constexpr (NP == 4u) {
            uint2 b2 = lds_v2_u32<BO + 512u>(bt_a);
            u32 fb2[2] = {b2.x, b2.y};
            trellis::mma_s8_k32(id, fa[2], fb2);
            uint2 b3 = lds_v2_u32<BO + 768u>(bt_a);
            u32 fb3[2] = {b3.x, b3.y};
            trellis::mma_s8_k32(id, fa[3], fb3);
        }
        scale_accum_s(acc[TI], id, lds_v2_f32<BT * SSB>(sc_a));
        mma_ti_run<NT, BSB, SSB, NP, TI + 1u, T_END, B_OFF, CHECK>(fa, bt_a, sc_a, active_ti, acc);
    }
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_p_dyn(
    u32 p, u32 w0, u32 w1, u32 w2, u32 sh, u32 fa[4]) {
    constexpr u32 TWB = 16u * K2;
    u32 o0 = (p * 16u) * TWB;
    u32 c0 = 0u, c1 = 0u;
    if constexpr (K2 > 8u) {
        c0 = lds_u32<0u>(w2 + o0);
        c1 = lds_u32<8u * TWB>(w2 + o0);
    } else {
        (void)w2;
    }
    decode_tile_words<K2, BOOK>(lds_u32<0u>(w0 + o0), lds_u32<0u>(w1 + o0), c0, sh, fa[0], fa[1]);
    decode_tile_words<K2, BOOK>(
        lds_u32<8u * TWB>(w0 + o0), lds_u32<8u * TWB>(w1 + o0), c1, sh, fa[2], fa[3]);
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_quad(
    u32 w0, u32 w1, u32 w2, u32 sh, u32 fa[4][4]) {
    dec_p_tile<K2, BOOK, 0u>(w0, w1, w2, sh, fa[0]);
    dec_p_tile<K2, BOOK, 1u>(w0, w1, w2, sh, fa[1]);
    dec_p_tile<K2, BOOK, 2u>(w0, w1, w2, sh, fa[2]);
    dec_p_tile<K2, BOOK, 3u>(w0, w1, w2, sh, fa[3]);
}

template <u32 BOOK, bool PARALLEL = false>
static __device__ __forceinline__ void decode_tile_words_rt(
    u32 a, u32 b, u32 sh, u32 ek, u32& r_lo, u32& r_hi) {
    u32 hi = trellis::shf_l(b, a, sh), lo = b << sh;
    if constexpr (BOOK == trellis::BOOK_MUL1_F16) {
        if constexpr (PARALLEL) {
            u32 k = ek >> 1u, k2 = ek, k3 = ek + k, k4 = ek << 1u;
            u32 p0 = decode_mul1_x2(hi >> 16u, trellis::shf_l(lo, hi, k) >> 16u);
            u32 w2 = trellis::shf_l(lo, hi, k2) >> 16u;
            u32 w3 = trellis::shf_l(lo, hi, k3) >> 16u;
            r_lo = trellis::prmt(p0, decode_mul1_x2(w2, w3), 0x5410u);
            u32 w4 = trellis::shf_l(lo, hi, k4) >> 16u;
            u32 w5 = trellis::shf_l(lo, hi, k4 + k) >> 16u;
            u32 p1 = decode_mul1_x2(w4, w5);
            u32 w6 = trellis::shf_l(lo, hi, k4 + k2) >> 16u;
            u32 w7 = trellis::shf_l(lo, hi, k4 + k3) >> 16u;
            r_hi = trellis::prmt(p1, decode_mul1_x2(w6, w7), 0x5410u);
        } else {
            u32 k = ek >> 1u;
            auto step = [&]() -> u32 {
                u32 w = hi >> 16u;
                hi = trellis::shf_l(lo, hi, k);
                lo <<= k;
                return w;
            };
            u32 w0 = step(), w1 = step();
            u32 p0 = decode_mul1_x2(w0, w1);
            u32 w2 = step(), w3 = step();
            r_lo = trellis::prmt(p0, decode_mul1_x2(w2, w3), 0x5410u);
            u32 w4 = step(), w5 = step();
            u32 p1 = decode_mul1_x2(w4, w5);
            u32 w6 = step();
            r_hi = trellis::prmt(p1, decode_mul1_x2(w6, hi >> 16u), 0x5410u);
        }
    } else {
        if constexpr (PARALLEL) {
            u32 ek2 = ek << 1u, ek3 = ek2 + ek;
            u32 w0 = hi >> 12u;
            u32 w1 = trellis::shf_l(lo, hi, ek) >> 12u;
            r_lo = decode_pmul1x_x4(w0, w1);
            u32 w2 = trellis::shf_l(lo, hi, ek2) >> 12u;
            u32 w3 = trellis::shf_l(lo, hi, ek3) >> 12u;
            r_hi = decode_pmul1x_x4(w2, w3);
        } else {
            u32 w0 = hi >> 12u;
            hi = trellis::shf_l(lo, hi, ek);
            lo <<= ek;
            u32 w1 = hi >> 12u;
            r_lo = decode_pmul1x_x4(w0, w1);
            hi = trellis::shf_l(lo, hi, ek);
            lo <<= ek;
            u32 w2 = hi >> 12u;
            u32 w3 = trellis::shf_l(lo, hi, ek) >> 12u;
            r_hi = decode_pmul1x_x4(w2, w3);
        }
    }
}

template <u32 BOOK, bool PARALLEL = false>
static __device__ __forceinline__ void dec_p_rt_step(
    u32& w0, u32& w1, u32 step, u32 sh, u32 ek, u32 fa[4]) {
    decode_tile_words_rt<BOOK, PARALLEL>(lds_u32<0u>(w0), lds_u32<0u>(w1), sh, ek, fa[0], fa[1]);
    w0 += step;
    w1 += step;
    decode_tile_words_rt<BOOK, PARALLEL>(lds_u32<0u>(w0), lds_u32<0u>(w1), sh, ek, fa[2], fa[3]);
    w0 += step;
    w1 += step;
}

template <u32 BOOK, bool PARALLEL = false>
static __device__ __forceinline__ void dec_quad_rt(
    u32 w0, u32 w1, u32 sh, u32 ek, u32 fa[4][4]) {
    u32 step = ek << 7u;
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) dec_p_rt_step<BOOK, PARALLEL>(w0, w1, step, sh, ek, fa[p]);
}

#define PF_S8_WIDE_K2(BOOK, MAX_K2, EK, CALL) \
    do { \
        if constexpr ((BOOK) == trellis::BOOK_PMUL1X_F16 && (MAX_K2) >= 9u) { \
            if ((EK) == 9u) { CALL(9u); } else { __trap(); } \
        } else if constexpr ((BOOK) == trellis::BOOK_MUL1_F16 && (MAX_K2) >= 12u) { \
            if ((EK) == 10u) { CALL(10u); } else if ((EK) == 12u) { CALL(12u); } else { __trap(); } \
        } else if constexpr ((BOOK) == trellis::BOOK_MUL1_F16 && (MAX_K2) >= 10u) { \
            if ((EK) == 10u) { CALL(10u); } else { __trap(); } \
        } else { __trap(); } \
    } while (0)

template <u32 BSB, u32 T0, u32 P>
static __device__ __forceinline__ void mma_pair_p(
    const u32 fa[4], u32 bt_a, int id0[4], int id1[4]) {
    constexpr u32 O0 = T0 * BSB + P * 256u;
    constexpr u32 O1 = (T0 + 1u) * BSB + P * 256u;
    uint2 b0 = lds_v2_u32<O0>(bt_a);
    uint2 b1 = lds_v2_u32<O1>(bt_a);
    u32 fb0[2] = {b0.x, b0.y}, fb1[2] = {b1.x, b1.y};
    if constexpr (P == 0u) {
        mma_s8_z(id0, fa, fb0);
        mma_s8_z(id1, fa, fb1);
    } else {
        trellis::mma_s8_k32(id0, fa, fb0);
        trellis::mma_s8_k32(id1, fa, fb1);
    }
}

template <u32 NT, u32 BSB, u32 SSB, u32 T0, u32 T_END = NT, u32 B_OFF = 0u>
static __device__ __forceinline__ void mma_pair_tail(
    const u32 fa[4][4], u32 bt_a, u32 sc_a, float acc[NT][4]) {
    if constexpr (T0 < T_END) {
        constexpr u32 BT = T0 - B_OFF;
        int id0[4], id1[4];
        mma_pair_p<BSB, BT, 0u>(fa[0], bt_a, id0, id1);
        mma_pair_p<BSB, BT, 1u>(fa[1], bt_a, id0, id1);
        mma_pair_p<BSB, BT, 2u>(fa[2], bt_a, id0, id1);
        mma_pair_p<BSB, BT, 3u>(fa[3], bt_a, id0, id1);
        scale_accum_s(acc[T0], id0, lds_v2_f32<BT * SSB>(sc_a));
        scale_accum_s(acc[T0 + 1u], id1, lds_v2_f32<(BT + 1u) * SSB>(sc_a));
        mma_pair_tail<NT, BSB, SSB, T0 + 2u, T_END, B_OFF>(fa, bt_a, sc_a, acc);
    }
}

template <u32 NT, u32 BSB, u32 SSB, u32 T0, u32 T_END = NT, u32 B_OFF = 0u>
static __device__ __forceinline__ void mma_pair_part(
    const u32 fa[4][4], u32 bt_a, u32 sc_a, u32 active_ti, float acc[NT][4]) {
    if constexpr (T0 < T_END) {
        if (T0 >= active_ti) return;
        constexpr u32 BT = T0 - B_OFF;
        if (T0 + 1u < active_ti) {
            int id0[4], id1[4];
            mma_pair_p<BSB, BT, 0u>(fa[0], bt_a, id0, id1);
            mma_pair_p<BSB, BT, 1u>(fa[1], bt_a, id0, id1);
            mma_pair_p<BSB, BT, 2u>(fa[2], bt_a, id0, id1);
            mma_pair_p<BSB, BT, 3u>(fa[3], bt_a, id0, id1);
            scale_accum_s(acc[T0], id0, lds_v2_f32<BT * SSB>(sc_a));
            scale_accum_s(acc[T0 + 1u], id1, lds_v2_f32<(BT + 1u) * SSB>(sc_a));
            mma_pair_part<NT, BSB, SSB, T0 + 2u, T_END, B_OFF>(fa, bt_a, sc_a, active_ti, acc);
        } else {
            constexpr u32 BO = BT * BSB;
            int id[4];
            uint2 b0 = lds_v2_u32<BO>(bt_a), b1 = lds_v2_u32<BO + 256u>(bt_a);
            u32 fb0[2] = {b0.x, b0.y}, fb1[2] = {b1.x, b1.y};
            mma_s8_z(id, fa[0], fb0); trellis::mma_s8_k32(id, fa[1], fb1);
            uint2 b2 = lds_v2_u32<BO + 512u>(bt_a), b3 = lds_v2_u32<BO + 768u>(bt_a);
            u32 fb2[2] = {b2.x, b2.y}, fb3[2] = {b3.x, b3.y};
            trellis::mma_s8_k32(id, fa[2], fb2); trellis::mma_s8_k32(id, fa[3], fb3);
            scale_accum_s(acc[T0], id, lds_v2_f32<BT * SSB>(sc_a));
        }
    }
}

template <u32 NT, u32 BSB, u32 SSB, u32 TI>
static __device__ __forceinline__ void mma_ti2_full(
    const u32 fa[2][4], u32 bt_a, u32 sc_a, float acc[NT][4]) {
    if constexpr (TI < NT) {
        constexpr u32 BO = TI * BSB;
        int id[4];
        uint2 b0 = lds_v2_u32<BO>(bt_a);
        u32 fb0[2] = {b0.x, b0.y};
        mma_s8_z(id, fa[0], fb0);
        uint2 b1 = lds_v2_u32<BO + 256u>(bt_a);
        u32 fb1[2] = {b1.x, b1.y};
        trellis::mma_s8_k32(id, fa[1], fb1);
        scale_accum_s(acc[TI], id, lds_v2_f32<TI * SSB>(sc_a));
        mma_ti2_full<NT, BSB, SSB, TI + 1u>(fa, bt_a, sc_a, acc);
    }
}

template <u32 K2, u32 MAX_K2>
static __device__ __forceinline__ void w_addrs(
    const u32* wtiles, u32 j, u32 lane, u32 wm_pk, u32 ek,
    u32& w0, u32& w1, u32& w2, u32& sh) {
    u32 wt_a = smem_addr(wtiles) + ((K2 == 0u) ? ((j * ek) << 4u) : (j * (16u * K2)));
    u32 i0, i1;
    if constexpr (K2 == 8u) {
        (void)wm_pk;
        i0 = (lane + 31u) & 31u;
        i1 = lane;
        sh = 20u;
    } else {
        i0 = wm_pk & 0xFFu;
        i1 = (wm_pk >> 8u) & 0xFFu;
        sh = wm_pk >> 24u;
    }
    w0 = wt_a + (i0 << 2u);
    w1 = wt_a + (i1 << 2u);
    w2 = 0u;
    if constexpr (MAX_K2 > 8u) w2 = wt_a + (((wm_pk >> 16u) & 0xFFu) << 2u);
}

template <u32 K2, u32 BOOK, u32 MAX_K2, bool RT_PAR>
static __device__ __forceinline__ void dec_quad_any(
    u32 w0, u32 w1, u32 w2, u32 sh, u32 ek, u32 fa[4][4]) {
    if constexpr (K2 != 0u) {
        (void)ek;
        dec_quad<K2, BOOK>(w0, w1, w2, sh, fa);
    } else if constexpr (MAX_K2 > 8u) {
        if (ek > 8u) {
#define PF_DEC_Q(K) dec_quad<K, BOOK>(w0, w1, w2, sh, fa)
            PF_S8_WIDE_K2(BOOK, MAX_K2, ek, PF_DEC_Q);
#undef PF_DEC_Q
        } else {
            dec_quad_rt<BOOK, RT_PAR>(w0, w1, sh, ek, fa);
        }
    } else {
        dec_quad_rt<BOOK, RT_PAR>(w0, w1, sh, ek, fa);
    }
}

template <u32 K2, u32 BOOK, u32 MAX_K2, u32 NT, u32 BSB, u32 SSB>
static __device__ __forceinline__ void dec_mma_p01(
    u32 w0, u32 w1, u32 w2, u32 sh, u32 ek, u32 bt_a, u32 sc_a,
    u32 fa[4][4], float acc[NT][4]) {
    int id0[4], id1[4];
    if constexpr (K2 == 0u && MAX_K2 <= 8u) {
        u32 step = ek << 7u, ww0 = w0, ww1 = w1;
        dec_p_rt_step<BOOK, true>(ww0, ww1, step, sh, ek, fa[0]); mma_pair_p<BSB, 0u, 0u>(fa[0], bt_a, id0, id1);
        dec_p_rt_step<BOOK, true>(ww0, ww1, step, sh, ek, fa[1]); mma_pair_p<BSB, 0u, 1u>(fa[1], bt_a, id0, id1);
        dec_p_rt_step<BOOK, true>(ww0, ww1, step, sh, ek, fa[2]); mma_pair_p<BSB, 0u, 2u>(fa[2], bt_a, id0, id1);
        dec_p_rt_step<BOOK, true>(ww0, ww1, step, sh, ek, fa[3]); mma_pair_p<BSB, 0u, 3u>(fa[3], bt_a, id0, id1);
    } else if constexpr (K2 != 0u) {
        (void)ek;
        dec_p_tile<K2, BOOK, 0u>(w0, w1, w2, sh, fa[0]); mma_pair_p<BSB, 0u, 0u>(fa[0], bt_a, id0, id1);
        dec_p_tile<K2, BOOK, 1u>(w0, w1, w2, sh, fa[1]); mma_pair_p<BSB, 0u, 1u>(fa[1], bt_a, id0, id1);
        dec_p_tile<K2, BOOK, 2u>(w0, w1, w2, sh, fa[2]); mma_pair_p<BSB, 0u, 2u>(fa[2], bt_a, id0, id1);
        dec_p_tile<K2, BOOK, 3u>(w0, w1, w2, sh, fa[3]); mma_pair_p<BSB, 0u, 3u>(fa[3], bt_a, id0, id1);
    } else {
        dec_quad_any<0u, BOOK, MAX_K2, true>(w0, w1, w2, sh, ek, fa);
        mma_pair_p<BSB, 0u, 0u>(fa[0], bt_a, id0, id1);
        mma_pair_p<BSB, 0u, 1u>(fa[1], bt_a, id0, id1);
        mma_pair_p<BSB, 0u, 2u>(fa[2], bt_a, id0, id1);
        mma_pair_p<BSB, 0u, 3u>(fa[3], bt_a, id0, id1);
    }
    scale_accum_s(acc[0], id0, lds_v2_f32<0u>(sc_a));
    scale_accum_s(acc[1], id1, lds_v2_f32<SSB>(sc_a));
}

// Runs INT8 MMA over one staged shared-memory weight block.
template <u32 K2, u32 BOOK, u32 NT, bool PAIR, u32 BSTRIDE = TILE, u32 SSTRIDE = TILE>
static __device__ __forceinline__ void blk_mma_smem(
    const u32* wtiles, const u32* btab, const float* sc_base, u32 j, u32 lane,
    u32 active_ti, u32 wm_pk, float acc[NT][4], u32 ek = K2) {
    constexpr u32 BSB = BSTRIDE * 4u, SSB = SSTRIDE * 4u;
    constexpr u32 MAX_K2 = (K2 == 0u) ? (trellis::runtime_words / 256u) : K2;
    u32 w0, w1, w2, sh;
    w_addrs<K2, MAX_K2>(wtiles, j, lane, wm_pk, ek, w0, w1, w2, sh);
    u32 t = lane & 3u, bt_a = smem_addr(btab) + (lane << 3u);
    u32 sc_a = smem_addr(sc_base) + (t << 3u);
    if constexpr (PAIR) {
#pragma unroll 1
        for (u32 p0 = 0u; p0 < 4u; p0 += 2u) {
            u32 fa[2][4];
            if constexpr (K2 == 0u) {
                if constexpr (MAX_K2 > 8u) {
                    if (ek > 8u) {
#define PF_DEC_P(K) dec_p_dyn<K, BOOK>(p0, w0, w1, w2, sh, fa[0]); dec_p_dyn<K, BOOK>(p0 + 1u, w0, w1, w2, sh, fa[1])
                        PF_S8_WIDE_K2(BOOK, MAX_K2, ek, PF_DEC_P);
#undef PF_DEC_P
                    } else {
                        u32 sh_l = wm_pk >> 24u, step = ek << 7u;
                        dec_p_rt_step<BOOK>(w0, w1, step, sh_l, ek, fa[0]);
                        dec_p_rt_step<BOOK>(w0, w1, step, sh_l, ek, fa[1]);
                    }
                } else {
                    (void)sh;
                    u32 sh_l = wm_pk >> 24u, step = ek << 7u;
                    if constexpr (NT <= 8u) {
                        int id0[4];
                        dec_p_rt_step<BOOK, false>(w0, w1, step, sh_l, ek, fa[0]);
                        uint2 b0 = lds_v2_u32<0u>(bt_a);
                        u32 fb0[2] = {b0.x, b0.y};
                        mma_s8_z(id0, fa[0], fb0);
                        dec_p_rt_step<BOOK, false>(w0, w1, step, sh_l, ek, fa[1]);
                        uint2 b1 = lds_v2_u32<256u>(bt_a);
                        u32 fb1[2] = {b1.x, b1.y};
                        trellis::mma_s8_k32(id0, fa[1], fb1);
                        scale_accum_s(acc[0], id0, lds_v2_f32<0u>(sc_a));
                        if (active_ti == NT) {
                            mma_ti2_full<NT, BSB, SSB, 1u>(fa, bt_a, sc_a, acc);
                        } else {
                            mma_ti_run<NT, BSB, SSB, 2u, 1u>(fa, bt_a, sc_a, active_ti, acc);
                        }
                        bt_a += 512u;
                        continue;
                    }
                    dec_p_rt_step<BOOK, false>(w0, w1, step, sh_l, ek, fa[0]);
                    dec_p_rt_step<BOOK, false>(w0, w1, step, sh_l, ek, fa[1]);
                }
            } else {
                (void)ek;
                dec_p_dyn<K2, BOOK>(p0, w0, w1, w2, sh, fa[0]);
                dec_p_dyn<K2, BOOK>(p0 + 1u, w0, w1, w2, sh, fa[1]);
                if constexpr (NT <= 8u) {
                    if (active_ti == NT) {
                        mma_ti2_full<NT, BSB, SSB, 0u>(fa, bt_a, sc_a, acc);
                        bt_a += 512u;
                        continue;
                    }
                }
            }
            mma_ti_run<NT, BSB, SSB, 2u, 0u>(fa, bt_a, sc_a, active_ti, acc);
            bt_a += 512u;
        }
    } else {
        if constexpr (((K2 <= 8u && NT >= 4u) || NT >= 8u) && ((NT & 1u) == 0u)) {
            if (active_ti >= 2u) {
                u32 fa[4][4];
                dec_mma_p01<K2, BOOK, MAX_K2, NT, BSB, SSB>(w0, w1, w2, sh, ek, bt_a, sc_a, fa, acc);
                if (active_ti == NT) mma_pair_tail<NT, BSB, SSB, 2u>(fa, bt_a, sc_a, acc);
                else mma_pair_part<NT, BSB, SSB, 2u>(fa, bt_a, sc_a, active_ti, acc);
                return;
            }
        }
        constexpr bool RT_PAR = (NT >= 4u);
        u32 fa[4][4];
        dec_quad_any<K2, BOOK, MAX_K2, RT_PAR>(w0, w1, w2, sh, ek, fa);
        mma_ti_run<NT, BSB, SSB, 4u, 0u>(fa, bt_a, sc_a, active_ti, acc);
    }
}

template <u32 K2, u32 BOOK, u32 NT, bool PAIR>
static __device__ __forceinline__ void blk_mma_smem(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, u32 active_ti,
    u32 wm_pk, float acc[NT][4], u32 ek = K2) {
    blk_mma_smem<K2, BOOK, NT, PAIR, TILE, TILE>(
        wtiles, btab, reinterpret_cast<const float*>(btab + 256u), j, lane, active_ti, wm_pk, acc, ek);
}

template <u32 K2, u32 UK2, u32 BOOK, u32 NT, bool DUAL, class LdG, class LdU, class Prep>
static __device__ __forceinline__ void fc1_fused_loop(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, u32 g_cstep, u32 u_cstep,
    bool has1, u32 nblk, u32 tid, u32 j, u32 lane, u32 active_ti,
    u32* b0, u32* b1, u32* wt0, u32* wt1,
    float ag[NT][4], float au[NT][4], float ag1[NT][4], float au1[NT][4],
    LdG ld_g, LdU ld_u, Prep prep_blk) {
    constexpr bool USE_PAIR = DUAL || (NT >= 8u);
    constexpr u32 MAX_K2 = K2 > UK2 ? K2 : UK2;
    u32 wm_pk = pack_wm<K2, BOOK>(lane), wmu_pk = wm_pk;
    if constexpr (K2 != UK2) wmu_pk = pack_wm<UK2, BOOK>(lane);
    u32 pref[trellis::blk_regs_b<MAX_K2, BOOK>];
    ld_g(g_base, pref);
    prep_blk(0u);
    trellis::blk_store_b<K2, BOOK>(pref, tid, wt0);
    prim::block_sync();
    bool dual_on = DUAL && has1;
    for (u32 blk = 0u; blk < nblk; blk++) {
        bool more = (blk + 1u < nblk);
        if (dual_on) {
            ld_g(g_base + g_cstep, pref);
            blk_mma_smem<K2, BOOK, NT, USE_PAIR>(wt0, b0, j, lane, active_ti, wm_pk, ag);
            trellis::blk_store_b<K2, BOOK>(pref, tid, wt1);
            prim::block_sync();
            ld_u(u_base, pref);
            blk_mma_smem<K2, BOOK, NT, USE_PAIR>(wt1, b0, j, lane, active_ti, wm_pk, ag1);
            trellis::blk_store_b<UK2, BOOK>(pref, tid, wt0);
            prim::block_sync();
            ld_u(u_base + u_cstep, pref);
            blk_mma_smem<UK2, BOOK, NT, USE_PAIR>(wt0, b1, j, lane, active_ti, wmu_pk, au);
            trellis::blk_store_b<UK2, BOOK>(pref, tid, wt1);
            prim::block_sync();
            if (more) {
                g_base += g_stride; u_base += u_stride;
                ld_g(g_base, pref);
            }
            blk_mma_smem<UK2, BOOK, NT, USE_PAIR>(wt1, b1, j, lane, active_ti, wmu_pk, au1);
        } else {
            (void)g_cstep; (void)u_cstep; (void)ag1; (void)au1;
            ld_u(u_base, pref);
            blk_mma_smem<K2, BOOK, NT, USE_PAIR>(wt0, b0, j, lane, active_ti, wm_pk, ag);
            trellis::blk_store_b<UK2, BOOK>(pref, tid, wt1);
            prim::block_sync();
            if (more) {
                g_base += g_stride; u_base += u_stride;
                ld_g(g_base, pref);
            }
            blk_mma_smem<UK2, BOOK, NT, USE_PAIR>(wt1, b1, j, lane, active_ti, wmu_pk, au);
        }
        if (more) {
            prim::block_sync();
            prep_blk(blk + 1u);
            trellis::blk_store_b<K2, BOOK>(pref, tid, wt0);
            prim::block_sync();
        }
    }
}

template <u32 K2, u32 UK2, u32 BOOK, u32 NT, u32 STRIDE, class LdG, class LdU, class Cp>
static __device__ __forceinline__ void fc1_loop_ld(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, const u32* xslot, u32 nblk,
    u32 tid, u32 j, u32 lane, u32 active_ti, u32 wm_pk, u32 wmu_pk,
    u32 btab[2][STRIDE], u32* wt0, u32* wt1, float ag[NT][4], float au[NT][4],
    LdG ld_g, LdU ld_u, Cp cp_btab, u32 g_ek = K2, u32 u_ek = UK2) {
    constexpr bool USE_PAIR = (NT >= 8u);
    constexpr u32 MAX_K2 = (K2 == 0u) ? (trellis::runtime_words / 256u) : (K2 > UK2 ? K2 : UK2);
    u32 pref[trellis::blk_regs_b<MAX_K2, BOOK>];
    auto st_g = [&](u32* wt) {
        if constexpr (K2 == 0u) st_w_rt<MAX_K2>(g_ek, pref, tid, wt);
        else trellis::blk_store_b<K2, BOOK>(pref, tid, wt);
    };
    auto st_u = [&](u32* wt) {
        if constexpr (UK2 == 0u) st_w_rt<MAX_K2>(u_ek, pref, tid, wt);
        else trellis::blk_store_b<UK2, BOOK>(pref, tid, wt);
    };
    ld_g(g_base, pref);
    st_g(wt0);
    matmul::cp_wait0();
    prim::block_sync();
    for (u32 blk = 0u; blk < nblk; blk++) {
        cp_btab(btab[1], xslot + (u64(blk) * 2ull + 1ull) * STRIDE, tid, active_ti);
        ld_u(u_base, pref);
        blk_mma_smem<K2, BOOK, NT, USE_PAIR>(wt0, btab[0], j, lane, active_ti, wm_pk, ag, g_ek);
        st_u(wt1);
        matmul::cp_wait0();
        prim::block_sync();
        bool more = blk + 1u < nblk;
        if (more) {
            g_base += g_stride;
            u_base += u_stride;
            cp_btab(btab[0], xslot + u64(blk + 1u) * 2ull * STRIDE, tid, active_ti);
            ld_g(g_base, pref);
        }
        blk_mma_smem<UK2, BOOK, NT, USE_PAIR>(wt1, btab[1], j, lane, active_ti, wmu_pk, au, u_ek);
        if (more) {
            st_g(wt0);
            matmul::cp_wait0();
            prim::block_sync();
        }
    }
}

template <u32 K2, u32 UK2, u32 BOOK, u32 NT, u32 STRIDE, class LdG, class LdU, class Cp>
static __device__ __forceinline__ void fc1_loop(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, const u32* xslot, u32 nblk,
    u32 tid, u32 j, u32 lane, u32 active_ti, u64 wpol, u64* mbar,
    u32 btab[2][STRIDE], u32* wt0, u32* wt1, float ag[NT][4], float au[NT][4],
    LdG ld_g, LdU ld_u, Cp cp_btab, u32 g_ek = K2, u32 u_ek = UK2) {
    constexpr u32 MAX_K2 = (K2 == 0u) ? (trellis::runtime_words / 256u) : (K2 > UK2 ? K2 : UK2);
    u32 wm_pk = 0u, wmu_pk = 0u;
    if constexpr (K2 == 0u) {
        wm_pk = pack_wm_rt<BOOK, MAX_K2>(g_ek, lane);
        wmu_pk = (g_ek == u_ek) ? wm_pk : pack_wm_rt<BOOK, MAX_K2>(u_ek, lane);
    } else {
        wm_pk = pack_wm<K2, BOOK>(lane);
        wmu_pk = (K2 != UK2) ? pack_wm<UK2, BOOK>(lane) : wm_pk;
    }
#if PF_USE_TMA
    constexpr bool USE_PAIR = (NT >= 8u);
    u32 g_bytes = (K2 == 0u) ? (g_ek << 10u) : (64u * trellis::tile_bytes_b<K2, BOOK>);
    u32 u_bytes = (UK2 == 0u) ? (u_ek << 10u) : (64u * trellis::tile_bytes_b<UK2, BOOK>);
    if (((reinterpret_cast<u64>(g_base) | reinterpret_cast<u64>(u_base) |
          u64(g_stride) | u64(u_stride)) & 15ull) == 0ull) {
        tma_pipe pipe;
        pipe.start(wt0, wt1, mbar, wpol, tid == 0u, g_base, g_bytes, u_base, u_bytes);
        matmul::cp_wait0();
        prim::block_sync();
        for (u32 blk = 0u; blk < nblk; blk++) {
            bool more = blk + 1u < nblk;
            cp_btab(btab[1], xslot + (u64(blk) * 2ull + 1ull) * STRIDE, tid, active_ti);
            blk_mma_smem<K2, BOOK, NT, USE_PAIR>(pipe.wait(0u), btab[0], j, lane, active_ti, wm_pk, ag, g_ek);
            matmul::cp_wait0();
            prim::block_sync();
            if (more) {
                g_base += g_stride;
                pipe.refill(0u, tid == 0u, g_base, g_bytes);
                cp_btab(btab[0], xslot + u64(blk + 1u) * 2ull * STRIDE, tid, active_ti);
            }
            blk_mma_smem<UK2, BOOK, NT, USE_PAIR>(pipe.wait(1u), btab[1], j, lane, active_ti, wmu_pk, au, u_ek);
            if (more) {
                matmul::cp_wait0();
                prim::block_sync();
                u_base += u_stride;
                pipe.refill(1u, tid == 0u, u_base, u_bytes);
            }
        }
        prim::block_sync();
        pipe.finish(tid == 0u);
        return;
    }
#else
    (void)wpol;
    (void)mbar;
#endif
    fc1_loop_ld<K2, UK2, BOOK, NT, STRIDE>(
        g_base, u_base, g_stride, u_stride, xslot, nblk, tid, j, lane, active_ti, wm_pk, wmu_pk,
        btab, wt0, wt1, ag, au, ld_g, ld_u, cp_btab, g_ek, u_ek);
}

template <u32 K2, u32 BOOK, bool DUAL, u32 NT, u32 STRIDE, bool PAIR, bool WT_DB, u32 BTAB_N = 2u, class LdW, class Cp>
static __device__ __forceinline__ void down_loop_ld(
    const u8* base0, u64 stride, u64 ob_step, const u32* dslot, u32 chunks, bool two,
    u32 tid, u32 j, u32 lane, u32 active_ti, u32 wm_pk,
    u32 btab[BTAB_N][STRIDE], u32* wt0, u32* wt1, float acc0[NT][4], float acc1[NT][4],
    LdW ld_w, Cp cp_btab, u32 ek = K2) {
    constexpr u32 MAX_K2 = (K2 == 0u) ? (trellis::runtime_words / 256u) : K2;
    u32 pref[trellis::blk_regs_b<MAX_K2, BOOK>];
    auto st_w = [&](u32* wt) {
        if constexpr (K2 == 0u) st_w_rt<MAX_K2>(ek, pref, tid, wt);
        else trellis::blk_store_b<K2, BOOK>(pref, tid, wt);
    };
    ld_w(base0, pref);
    if constexpr (WT_DB) {
        st_w(wt0);
        matmul::cp_wait0();
        prim::block_sync();
    } else {
        (void)wt1;
    }
    if constexpr (BTAB_N == 1u) {
        (void)ob_step;
        (void)two;
        (void)acc1;
        (void)wt1;
        for (u32 c = 0u; c < chunks; c++) {
            blk_mma_smem<K2, BOOK, NT, PAIR>(wt0, btab[0], j, lane, active_ti, wm_pk, acc0, ek);
            if (c + 1u < chunks) {
                base0 += stride;
                ld_w(base0, pref);
                prim::block_sync();
                st_w(wt0);
                dslot += STRIDE;
                cp_btab(btab[0], dslot, tid, active_ti);
                matmul::cp_wait0();
                prim::block_sync();
            }
        }
        return;
    } else {
        for (u32 c = 0u; c < chunks; c++) {
            u32 cur = c & 1u, nxt = cur ^ 1u;
            bool more = c + 1u < chunks;
            if constexpr (!WT_DB) st_w(wt0);
            if (more) cp_btab(btab[nxt], dslot + u64(c + 1u) * STRIDE, tid, active_ti);
            if constexpr (!WT_DB) {
                if (more) matmul::cp_wait1();
                else matmul::cp_wait0();
                prim::block_sync();
            }
            u32* w_cur = (WT_DB && !two && cur) ? wt1 : wt0;
            if (two) ld_w(base0 + ob_step, pref);
            else if (more) {
                base0 += stride;
                ld_w(base0, pref);
            }
            blk_mma_smem<K2, BOOK, NT, PAIR>(w_cur, btab[cur], j, lane, active_ti, wm_pk, acc0, ek);
            if (two) {
                if constexpr (!WT_DB) prim::block_sync();
                u32* w_second = WT_DB ? wt1 : wt0;
                st_w(w_second);
                prim::block_sync();
                if (more) {
                    base0 += stride;
                    ld_w(base0, pref);
                }
                blk_mma_smem<K2, BOOK, NT, PAIR>(w_second, btab[cur], j, lane, active_ti, wm_pk, acc1, ek);
            } else {
                (void)ob_step;
                (void)acc1;
            }
            if (more) {
                if constexpr (WT_DB) {
                    st_w((!two && nxt) ? wt1 : wt0);
                    matmul::cp_wait0();
                }
                prim::block_sync();
            }
        }
    }
}

template <u32 K2, u32 BOOK, bool DUAL, u32 NT, u32 STRIDE, bool PAIR, bool WT_DB, u32 BTAB_N = 2u, class GetPol, class LdW, class Cp>
static __device__ __forceinline__ void down_loop(
    const u8* base0, u64 stride, u64 ob_step, const u32* dslot, u32 chunks, bool two,
    u32 tid, u32 j, u32 lane, u32 active_ti, GetPol get_pol, u64* mbar,
    u32 btab[BTAB_N][STRIDE], u32* wt0, u32* wt1, float acc0[NT][4], float acc1[NT][4],
    LdW ld_w, Cp cp_btab, u32 ek = K2) {
    constexpr u32 MAX_K2 = (K2 == 0u) ? (trellis::runtime_words / 256u) : K2;
    u32 wm_pk = 0u;
    if constexpr (K2 == 0u) wm_pk = pack_wm_rt<BOOK, MAX_K2>(ek, lane);
    else wm_pk = pack_wm<K2, BOOK>(lane);
#if PF_USE_TMA
    if constexpr (WT_DB) {
        u32 w_bytes = (K2 == 0u) ? (ek << 10u) : (64u * trellis::tile_bytes_b<K2, BOOK>);
        bool aln = ((reinterpret_cast<u64>(base0) | stride | (two ? ob_step : 0ull)) & 15ull) == 0ull;
        if (aln && chunks > 0u) {
            if constexpr (BTAB_N == 1u) {
                (void)ob_step;
                (void)two;
                (void)acc1;
                tma_single_b1_loop(
                    wt0, wt1, mbar, get_pol, base0, stride, w_bytes, chunks,
                    [&]() {
                        dslot += STRIDE;
                        cp_btab(btab[0], dslot, tid, active_ti);
                    },
                    [&](const u32* w) {
                        blk_mma_smem<K2, BOOK, NT, PAIR>(w, btab[0], j, lane, active_ti, wm_pk, acc0, ek);
                    });
            } else {
                tma_pipe pipe;
                const u8* s1 = two ? (base0 + ob_step) : (chunks > 1u ? (base0 + stride) : nullptr);
                pipe.start(wt0, wt1, mbar, get_pol(), tid == 0u, base0, w_bytes, s1, w_bytes);
                matmul::cp_wait0();
                prim::block_sync();
                auto stage_nxt = [&](u32 nxt, u32 idx) {
                    cp_btab(btab[nxt], dslot + u64(idx) * STRIDE, tid, active_ti);
                };
                auto mma0 = [&](const u32* w, u32 cur) {
                    blk_mma_smem<K2, BOOK, NT, PAIR>(w, btab[cur], j, lane, active_ti, wm_pk, acc0, ek);
                };
                if (two) {
                    tma_pair_loop(
                        pipe, base0, base0 + ob_step, stride, stride, w_bytes, w_bytes, chunks,
                        tid == 0u, stage_nxt, mma0,
                        [&](const u32* w, u32 cur) {
                            blk_mma_smem<K2, BOOK, NT, PAIR>(w, btab[cur], j, lane, active_ti, wm_pk, acc1, ek);
                        });
                } else {
                    tma_single_loop(
                        pipe, base0, stride, w_bytes, chunks, true, tid == 0u, stage_nxt, mma0,
                        []() { prim::block_sync(); });
                }
            }
            return;
        }
    }
#else
    (void)get_pol;
    (void)mbar;
#endif
    down_loop_ld<K2, BOOK, DUAL, NT, STRIDE, PAIR, WT_DB, BTAB_N>(
        base0, stride, ob_step, dslot, chunks, two, tid, j, lane, active_ti, wm_pk,
        btab, wt0, wt1, acc0, acc1, ld_w, cp_btab, ek);
}

template <u32 NT, u32 EP_TI>
static __device__ __forceinline__ void scatter_ep(
    const float a[NT][4], float dst[][132], u32 ti0, u32 active_ti, u32 col, u32 rc) {
    auto put = [&](u32 dt, const float v[4]) {
        u32 lr = (dt << 3u) + rc;
        dst[lr][col] = v[0]; dst[lr][col + 8u] = v[2];
        dst[lr + 1u][col] = v[1]; dst[lr + 1u][col + 8u] = v[3];
    };
#pragma unroll
    for (u32 c = 0u; c < NT; c += EP_TI) {
        if (ti0 == c) {
#pragma unroll
            for (u32 dt = 0u; dt < EP_TI; dt++) {
                if (c + dt < active_ti) put(dt, a[c + dt]);
            }
        }
    }
}

}  // namespace pf_s8

#endif  // TESSERA_CUDA && PF_INT8_F16
