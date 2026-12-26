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

static __device__ __forceinline__ u64 wpol_of(bool keep_l2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u64 pn, pf;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pn));
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pf));
    return keep_l2 ? pn : pf;
#else
    (void)keep_l2;
    return 0ull;
#endif
}

static __device__ __forceinline__ u32 ld_w_256(const u8* p, u64 pol) {
    u32 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(out) : "l"(p), "l"(pol));
#else
    (void)pol;
    out = __ldg(reinterpret_cast<const u32*>(p));
#endif
    return out;
}

static __device__ __forceinline__ uint2 ld_w_v2_256(const u8* p, u64 pol) {
    uint2 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(out.x), "=r"(out.y) : "l"(p), "l"(pol));
#else
    (void)pol;
    out = __ldg(reinterpret_cast<const uint2*>(p));
#endif
    return out;
}

template <bool WIDE> struct w_reg_s { using type = u32; };
template <> struct w_reg_s<true> { using type = uint2; };
template <u32 K2> using w_reg = typename w_reg_s<(K2 > 8u)>::type;

template <u32 K2>
static __device__ __forceinline__ bool w_lane_ok(u32 lane) {
    if constexpr (K2 > 8u) return lane < 2u * K2;
    else return (K2 == 8u) || (lane < 4u * K2);
}

template <u32 K2>
static __device__ __forceinline__ w_reg<K2> ld_w_raw(const u8* p, u64 pol) {
    if constexpr (K2 > 8u) return ld_w_v2_256(p, pol);
    else return ld_w_256(p, pol);
}

template <u32 K2>
static __device__ __forceinline__ w_reg<K2> zero_w_raw() {
    if constexpr (K2 > 8u) return make_uint2(0u, 0u);
    else return 0u;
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

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void decode_word(
    w_reg<K2> raw, u32 lane, const trellis::word_map& wm, u32& r_lo, u32& r_hi) {
    if constexpr (K2 > 8u) {
        static_assert(K2 <= 16u, "register-direct wide weights require 2*K2 <= 32 warp lanes");
        (void)lane;
        (void)wm;
        constexpr u32 HW = 2u * K2;
        u32 ln = threadIdx.x & 31u;
        u32 i0, sh;
        if constexpr (K2 == 12u && BOOK == trellis::BOOK_MUL1_F16) {
            i0 = (ln == 0u) ? 47u : ((ln * 3u - 1u) >> 1u);
            sh = (ln & 1u) ? 6u : 22u;
        } else if constexpr (K2 == 10u && BOOK == trellis::BOOK_MUL1_F16) {
            i0 = (ln == 0u) ? 39u : ((ln * 40u - 11u) >> 5u);
            sh = (ln * 40u + 21u) & 31u;
        } else if constexpr (K2 == 9u && BOOK == trellis::BOOK_PMUL1X_F16) {
            i0 = (ln == 0u) ? 35u : ((ln * 36u - 11u) >> 5u);
            sh = (ln * 36u + 21u) & 31u;
        } else {
            trellis::word_map wml = trellis::book_map<K2, BOOK, false>(ln);
            i0 = wml.i0;
            sh = wml.sh;
        }
        u32 q0 = i0 >> 1u, q2 = (q0 + 1u == HW) ? 0u : (q0 + 1u);
        bool odd = (i0 & 1u) != 0u;
        u32 e0 = __shfl_sync(0xFFFFFFFFu, raw.x, q0);
        u32 o0 = __shfl_sync(0xFFFFFFFFu, raw.y, q0);
        u32 e2 = __shfl_sync(0xFFFFFFFFu, raw.x, q2);
        u32 o2 = __shfl_sync(0xFFFFFFFFu, raw.y, q2);
        u32 a = odd ? o0 : e0, b = odd ? e2 : o0, c = odd ? o2 : e2;
        u32 hi = trellis::shf_l(b, a, sh), lo = trellis::shf_l(c, b, sh);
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
        (void)wm;
        u32 a = __shfl_sync(0xFFFFFFFFu, raw, (lane + 31u) & 31u);
        u32 hi = trellis::shf_l(raw, a, 20u);
        if constexpr (BOOK == trellis::BOOK_MUL1_F16) {
            r_lo = decode_mul1_x4(hi >> 16u, (hi >> 12u) & 0xFFFFu, (hi >> 8u) & 0xFFFFu, raw >> 16u);
            r_hi = decode_mul1_x4((raw >> 12u) & 0xFFFFu, (raw >> 8u) & 0xFFFFu, (raw >> 4u) & 0xFFFFu, raw & 0xFFFFu);
        } else {
            r_lo = decode_pmul1x_x4(hi >> 12u, (hi >> 4u) & 0xFFFFFu);
            r_hi = decode_pmul1x_x4((raw >> 8u) & 0xFFFFFu, raw & 0xFFFFFu);
        }
    } else {
        (void)lane;
        u32 a = __shfl_sync(0xFFFFFFFFu, raw, wm.i0);
        u32 b = __shfl_sync(0xFFFFFFFFu, raw, wm.i1);
        u32 hi = trellis::shf_l(b, a, wm.sh), lo = b << wm.sh;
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

template <u32 K2>
static __device__ __forceinline__ const u8* warp_w_ptr(const u8* base, u32 j, u32 lane) {
    if constexpr (K2 > 8u) return base + j * (16u * K2) + (lane << 3u);
    else return base + j * (16u * K2) + (lane << 2u);
}

template <u32 K2>
static __device__ __forceinline__ void load_w_blk(
    const u8* wg_p, u32 lane, u64 wpol, w_reg<K2> raw0[4], w_reg<K2> raw1[4]) {
    constexpr u32 HALF = 128u * K2, STEP = 256u * K2;
    bool w_ok = w_lane_ok<K2>(lane);
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        if (w_ok) {
            raw0[p] = ld_w_raw<K2>(wg_p + p * STEP, wpol);
            raw1[p] = ld_w_raw<K2>(wg_p + p * STEP + HALF, wpol);
        } else {
            raw0[p] = zero_w_raw<K2>();
            raw1[p] = zero_w_raw<K2>();
        }
    }
}

template <u32 K2>
static __device__ __forceinline__ void load_w_p0(
    const u8* wg_p, u32 lane, u64 wpol, w_reg<K2>& r0, w_reg<K2>& r1) {
    constexpr u32 HALF = 128u * K2;
    if (w_lane_ok<K2>(lane)) {
        r0 = ld_w_raw<K2>(wg_p, wpol);
        r1 = ld_w_raw<K2>(wg_p + HALF, wpol);
    } else {
        r0 = zero_w_raw<K2>();
        r1 = zero_w_raw<K2>();
    }
}

template <u32 K2>
static __device__ __forceinline__ void load_w_p01(
    const u8* wg_p, u32 lane, u64 wpol,
    w_reg<K2>& r0a, w_reg<K2>& r1a, w_reg<K2>& r0b, w_reg<K2>& r1b) {
    constexpr u32 STEP = 256u * K2;
    load_w_p0<K2>(wg_p, lane, wpol, r0a, r1a);
    load_w_p0<K2>(wg_p + STEP, lane, wpol, r0b, r1b);
}

template <u32 G, u32 NT_EFF, bool SC_HOIST, u32 BSTRIDE = TILE, u32 SSTRIDE = TILE>
static __device__ __forceinline__ void mma_group_p(
    u32 p, u32 ti0, const u32 fa[4], const u32* btab, const float* sc_base, u32 lane, u32 t,
    int id[G][4], float acc[][4]) {
    const u32* bp = btab + p * 64u + (lane << 1u);
    if constexpr (SC_HOIST) {
        float2 sc[G];
        if (p == 3u) {
#pragma unroll
            for (u32 dt = 0u; dt < G; dt++) {
                u32 ti = ti0 + dt;
                if (ti < NT_EFF) sc[dt] = reinterpret_cast<const float2*>(sc_base + ti * SSTRIDE)[t];
            }
        }
#pragma unroll
        for (u32 dt = 0u; dt < G; dt++) {
            u32 ti = ti0 + dt;
            if (ti >= NT_EFF) break;
            uint2 b2 = *reinterpret_cast<const uint2*>(bp + ti * BSTRIDE);
            u32 fb[2] = {b2.x, b2.y};
            if (p == 0u) mma_s8_z(id[dt], fa, fb);
            else trellis::mma_s8_k32(id[dt], fa, fb);
        }
        if (p == 3u) {
#pragma unroll
            for (u32 dt = 0u; dt < G; dt++) {
                u32 ti = ti0 + dt;
                if (ti >= NT_EFF) break;
                acc[ti][0] = fmaf(float(id[dt][0]), sc[dt].x, acc[ti][0]);
                acc[ti][1] = fmaf(float(id[dt][1]), sc[dt].y, acc[ti][1]);
                acc[ti][2] = fmaf(float(id[dt][2]), sc[dt].x, acc[ti][2]);
                acc[ti][3] = fmaf(float(id[dt][3]), sc[dt].y, acc[ti][3]);
            }
        }
    } else {
#pragma unroll
        for (u32 dt = 0u; dt < G; dt++) {
            u32 ti = ti0 + dt;
            if (ti >= NT_EFF) break;
            uint2 b2 = *reinterpret_cast<const uint2*>(bp + ti * BSTRIDE);
            u32 fb[2] = {b2.x, b2.y};
            if (p == 0u) mma_s8_z(id[dt], fa, fb);
            else trellis::mma_s8_k32(id[dt], fa, fb);
            if (p == 3u) {
                float2 s = reinterpret_cast<const float2*>(sc_base + ti * SSTRIDE)[t];
                acc[ti][0] = fmaf(float(id[dt][0]), s.x, acc[ti][0]);
                acc[ti][1] = fmaf(float(id[dt][1]), s.y, acc[ti][1]);
                acc[ti][2] = fmaf(float(id[dt][2]), s.x, acc[ti][2]);
                acc[ti][3] = fmaf(float(id[dt][3]), s.y, acc[ti][3]);
            }
        }
    }
}

template <u32 K2, u32 BOOK, u32 NT_EFF, u32 G, bool SC_HOIST, bool EARLY_LD = false, u32 BSTRIDE = TILE, u32 SSTRIDE = TILE, u32 NEXT = K2>
static __device__ __forceinline__ void blk_mma_core(
    const u8* wg_nxt, bool has_nxt, u64 wpol, const u32* btab, const float* sc_base, u32 lane,
    const trellis::word_map& wm, w_reg<K2> raw0[4], w_reg<K2> raw1[4], float acc[][4]) {
    constexpr u32 HALF = 128u * NEXT, STEP = 256u * NEXT;
    bool w_ok = w_lane_ok<NEXT>(lane);
    u32 t = lane & 3u;
    auto load_nxt_p = [&](u32 p) {
        if (has_nxt && w_ok) {
            raw0[p] = ld_w_raw<NEXT>(wg_nxt + p * STEP, wpol);
            raw1[p] = ld_w_raw<NEXT>(wg_nxt + p * STEP + HALF, wpol);
        }
    };
    if constexpr (G >= NT_EFF) {
        int id[NT_EFF][4];
#pragma unroll
        for (u32 p = 0u; p < 4u; p++) {
            u32 fa[4];
            decode_word<K2, BOOK>(raw0[p], lane, wm, fa[0], fa[1]);
            decode_word<K2, BOOK>(raw1[p], lane, wm, fa[2], fa[3]);
            load_nxt_p(p);
            mma_group_p<NT_EFF, NT_EFF, SC_HOIST, BSTRIDE, SSTRIDE>(p, 0u, fa, btab, sc_base, lane, t, id, acc);
        }
    } else {
        u32 fa_all[4][4];
        {
            int id[G][4];
#pragma unroll
            for (u32 p = 0u; p < 4u; p++) {
                decode_word<K2, BOOK>(raw0[p], lane, wm, fa_all[p][0], fa_all[p][1]);
                decode_word<K2, BOOK>(raw1[p], lane, wm, fa_all[p][2], fa_all[p][3]);
                if constexpr (EARLY_LD) load_nxt_p(p);
                mma_group_p<G, NT_EFF, SC_HOIST, BSTRIDE, SSTRIDE>(p, 0u, fa_all[p], btab, sc_base, lane, t, id, acc);
            }
        }
#pragma unroll
        for (u32 ti0 = G; ti0 < NT_EFF; ti0 += G) {
            int id[G][4];
#pragma unroll
            for (u32 p = 0u; p < 4u; p++) {
                mma_group_p<G, NT_EFF, SC_HOIST, BSTRIDE, SSTRIDE>(p, ti0, fa_all[p], btab, sc_base, lane, t, id, acc);
            }
        }
        if constexpr (!EARLY_LD) {
#pragma unroll
            for (u32 p = 0u; p < 4u; p++) load_nxt_p(p);
        }
    }
}

template <u32 SSTRIDE = TILE>
static __device__ __forceinline__ void scale_accum(
    float acc[4], const int id[4], const float* sc_base, u32 ti, u32 t) {
    float2 s = reinterpret_cast<const float2*>(sc_base + ti * SSTRIDE)[t];
    acc[0] = fmaf(float(id[0]), s.x, acc[0]);
    acc[1] = fmaf(float(id[1]), s.y, acc[1]);
    acc[2] = fmaf(float(id[2]), s.x, acc[2]);
    acc[3] = fmaf(float(id[3]), s.y, acc[3]);
}

static __device__ __forceinline__ u64 resolve_wpol(bool v) { return wpol_of(v); }
static __device__ __forceinline__ u64 resolve_wpol(u64 v) { return v; }

// Runs two K32 MMA steps with register weight prefetch.
template <u32 K2, u32 BOOK, u32 NT, u32 BSTRIDE = TILE, u32 SSTRIDE = TILE, u32 NEXT = K2, class WPol = bool>
static __device__ __forceinline__ void mma_pair_step(
    u32 p0, const u8* np, bool do_ld, WPol wpol_or_l2, const u32* btab, const float* sc_base, u32 lane,
    u32 active_ti, const trellis::word_map& wm, w_reg<K2>& r0a, w_reg<K2>& r1a,
    w_reg<K2>& r0b, w_reg<K2>& r1b, float acc[NT][4]) {
    u32 fa0[4], fa1[4];
    decode_word<K2, BOOK>(r0a, lane, wm, fa0[0], fa0[1]);
    decode_word<K2, BOOK>(r1a, lane, wm, fa0[2], fa0[3]);
    decode_word<K2, BOOK>(r0b, lane, wm, fa1[0], fa1[1]);
    decode_word<K2, BOOK>(r1b, lane, wm, fa1[2], fa1[3]);
    if (do_ld) load_w_p01<NEXT>(np, lane, resolve_wpol(wpol_or_l2), r0a, r1a, r0b, r1b);
    const u32* bbase = btab + p0 * 64u;
    u32 t = lane & 3u, loff = lane << 1u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        if (ti > 0u && ti >= active_ti) break;
        const u32* bti = bbase + ti * BSTRIDE + loff;
        uint2 b0 = *reinterpret_cast<const uint2*>(bti);
        u32 fb0[2] = {b0.x, b0.y};
        int id[4];
        mma_s8_z(id, fa0, fb0);
        uint2 b1 = *reinterpret_cast<const uint2*>(bti + 64u);
        u32 fb1[2] = {b1.x, b1.y};
        trellis::mma_s8_k32(id, fa1, fb1);
        scale_accum<SSTRIDE>(acc[ti], id, sc_base, ti, t);
    }
}

// Pipelined 4-step MMA with full-block register prefetch.
template <u32 K2, u32 BOOK, u32 NT, bool PAIR, u32 BSTRIDE = TILE, u32 SSTRIDE = TILE, u32 NEXT = K2, class WPol, class NxtFn>
static __device__ __forceinline__ void run_mma_blk4_fn(
    NxtFn wg_nxt, bool has_nxt, WPol wpol_or_l2, const u32* btab, const float* sc_base, u32 lane,
    u32 active_ti, const trellis::word_map& wm, w_reg<K2> raw0[4], w_reg<K2> raw1[4],
    float acc[NT][4]) {
    constexpr u32 STEP = 256u * NEXT;
    const u8* np = wg_nxt();
    if constexpr (PAIR) {
        mma_pair_step<K2, BOOK, NT, BSTRIDE, SSTRIDE, NEXT>(
            0u, np, has_nxt, wpol_or_l2, btab, sc_base, lane, active_ti, wm, raw0[0], raw1[0], raw0[1], raw1[1], acc);
        mma_pair_step<K2, BOOK, NT, BSTRIDE, SSTRIDE, NEXT>(
            2u, np + 2u * STEP, has_nxt, wpol_or_l2, btab, sc_base, lane, active_ti, wm, raw0[2], raw1[2], raw0[3], raw1[3], acc);
    } else {
        u32 fa[4][4];
#pragma unroll
        for (u32 p = 0u; p < 4u; p++) {
            decode_word<K2, BOOK>(raw0[p], lane, wm, fa[p][0], fa[p][1]);
            decode_word<K2, BOOK>(raw1[p], lane, wm, fa[p][2], fa[p][3]);
        }
        if (has_nxt) load_w_blk<NEXT>(np, lane, resolve_wpol(wpol_or_l2), raw0, raw1);
        u32 t = lane & 3u, loff = lane << 1u;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (ti > 0u && ti >= active_ti) break;
            const u32* bp = btab + ti * BSTRIDE + loff;
            int id[4];
#pragma unroll
            for (u32 p = 0u; p < 4u; p++) {
                uint2 b2 = *reinterpret_cast<const uint2*>(bp + p * 64u);
                u32 fb[2] = {b2.x, b2.y};
                if (p == 0u) mma_s8_z(id, fa[p], fb);
                else trellis::mma_s8_k32(id, fa[p], fb);
            }
            scale_accum<SSTRIDE>(acc[ti], id, sc_base, ti, t);
        }
    }
}

template <u32 K2, u32 BOOK, u32 NT, bool PAIR, class WPol, class NxtFn>
static __device__ __forceinline__ void run_mma_blk4_fn(
    NxtFn wg_nxt, bool has_nxt, WPol wpol_or_l2, const u32* btab, u32 lane,
    u32 active_ti, const trellis::word_map& wm, w_reg<K2> raw0[4], w_reg<K2> raw1[4],
    float acc[NT][4]) {
    run_mma_blk4_fn<K2, BOOK, NT, PAIR, TILE, TILE>(
        wg_nxt, has_nxt, wpol_or_l2, btab, reinterpret_cast<const float*>(btab + 256u),
        lane, active_ti, wm, raw0, raw1, acc);
}

// Pipelined 2-pair MMA for 80-reg down kernels.
template <u32 K2, u32 BOOK, u32 NT, class WPol, class NxtFn>
static __device__ __forceinline__ void run_mma_pipe2_fn(
    const u8* wg_cur, NxtFn wg_nxt, bool has_nxt, WPol wpol_or_l2, const u32* btab, u32 lane,
    u32 active_ti, const trellis::word_map& wm, w_reg<K2>& r0a, w_reg<K2>& r1a,
    w_reg<K2>& r0b, w_reg<K2>& r1b, float acc[NT][4]) {
    constexpr u32 STEP = 256u * K2;
    const float* sc_base = reinterpret_cast<const float*>(btab + 256u);
#pragma unroll 1
    for (u32 p0 = 0u; p0 < 4u; p0 += 2u) {
        const u8* np = (p0 == 0u) ? (wg_cur + 2u * STEP) : (has_nxt ? wg_nxt() : nullptr);
        mma_pair_step<K2, BOOK, NT>(
            p0, np, p0 == 0u || has_nxt, wpol_or_l2, btab, sc_base, lane, active_ti, wm, r0a, r1a, r0b, r1b, acc);
    }
}

// Low-register MMA for fused-prep and K2 <= 8 entries.
template <u32 K2, u32 BOOK, u32 NT_EFF, u32 ACC_STEP = 1u, u32 BSTRIDE = TILE, u32 SSTRIDE = TILE, u32 NEXT = K2, class WPol = u64>
static __device__ __forceinline__ void blk_mma_lowreg(
    const u8* wg_cur, const u8* wg_nxt, bool has_nxt, WPol wpol_or_l2, const u32* btab, const float* sc_base,
    u32 lane, const trellis::word_map& wm, w_reg<K2>& r0, w_reg<K2>& r1, float acc[][4]) {
    static_assert(ACC_STEP == 1u || ACC_STEP == 2u, "blk_mma_lowreg only supports ACC_STEP == 1 or 2");
    constexpr u32 HALF = 128u * K2, STEP = 256u * K2;
    bool w_ok = w_lane_ok<K2>(lane);
    u32 t = lane & 3u;
    auto decode_step = [&](u32 p, u32 fa[4]) {
        decode_word<K2, BOOK>(r0, lane, wm, fa[0], fa[1]);
        decode_word<K2, BOOK>(r1, lane, wm, fa[2], fa[3]);
        if (p == 3u && has_nxt) {
            load_w_p0<NEXT>(wg_nxt, lane, resolve_wpol(wpol_or_l2), r0, r1);
        } else if (w_ok && p < 3u) {
            const u8* np = wg_cur + (p + 1u) * STEP;
            u64 wpol = resolve_wpol(wpol_or_l2);
            r0 = ld_w_raw<K2>(np, wpol);
            r1 = ld_w_raw<K2>(np + HALF, wpol);
        }
    };
    if constexpr (ACC_STEP == 2u) {
#pragma unroll 1
        for (u32 p0 = 0u; p0 < 4u; p0 += 2u) {
            u32 fa0[4], fa1[4];
            decode_step(p0, fa0);
            decode_step(p0 + 1u, fa1);
            const u32* bp0 = btab + p0 * 64u + (lane << 1u);
            const u32* bp1 = btab + (p0 + 1u) * 64u + (lane << 1u);
#pragma unroll
            for (u32 ti = 0u; ti < NT_EFF; ti++) {
                uint2 b0 = *reinterpret_cast<const uint2*>(bp0 + ti * BSTRIDE);
                uint2 b1 = *reinterpret_cast<const uint2*>(bp1 + ti * BSTRIDE);
                u32 fb0[2] = {b0.x, b0.y}, fb1[2] = {b1.x, b1.y};
                int id[4];
                mma_s8_z(id, fa0, fb0);
                trellis::mma_s8_k32(id, fa1, fb1);
                scale_accum<SSTRIDE>(acc[ti], id, sc_base, ti, t);
            }
        }
        return;
    }
#pragma unroll 1
    for (u32 p = 0u; p < 4u; p++) {
        u32 fa[4];
        decode_step(p, fa);
        const u32* bp = btab + p * 64u + (lane << 1u);
#pragma unroll
        for (u32 ti = 0u; ti < NT_EFF; ti++) {
            uint2 b2 = *reinterpret_cast<const uint2*>(bp + ti * BSTRIDE);
            u32 fb[2] = {b2.x, b2.y};
            int id[4];
            mma_s8_z(id, fa, fb);
            scale_accum<SSTRIDE>(acc[ti], id, sc_base, ti, t);
        }
    }
}

#define PF_DISPATCH_NT(NT_VAL, SPEC4_VAL, ACT_TI, CALL) \
    do { \
        if constexpr ((NT_VAL) == 16u) { \
            if ((ACT_TI) <= 4u) { CALL(4u); } \
            else if ((ACT_TI) <= 8u) { CALL(8u); } \
            else if ((ACT_TI) <= 12u) { CALL(12u); } \
            else { CALL(16u); } \
        } else if constexpr ((NT_VAL) == 8u) { \
            if constexpr (SPEC4_VAL) { \
                if ((ACT_TI) <= 2u) { CALL(2u); } \
                else if ((ACT_TI) <= 4u) { CALL(4u); } \
                else if ((ACT_TI) <= 6u) { CALL(6u); } \
                else { CALL(8u); } \
            } else { \
                if ((ACT_TI) <= 4u) { CALL(4u); } \
                else { CALL(8u); } \
            } \
        } else if constexpr ((NT_VAL) == 4u) { \
            if ((ACT_TI) <= 2u) { CALL(2u); } \
            else { CALL(4u); } \
        } else { \
            if ((ACT_TI) <= 1u) { CALL(1u); } \
            else { CALL(2u); } \
        } \
    } while (0)

template <u32 K2, u32 BOOK, u32 NT, u32 G, bool SC_HOIST, bool SPEC4, bool EARLY_LD = false, u32 BSTRIDE = TILE, u32 SSTRIDE = TILE, u32 NEXT = K2>
static __device__ __forceinline__ void run_mma_direct(
    const u8* wg_nxt, bool has_nxt, u64 wpol, const u32* btab, const float* sc_base, u32 lane, u32 active_ti,
    const trellis::word_map& wm, w_reg<K2> raw0[4], w_reg<K2> raw1[4], float acc[NT][4]) {
#define PF_CALL_DIRECT(N) blk_mma_core<K2, BOOK, N, G, SC_HOIST, EARLY_LD, BSTRIDE, SSTRIDE, NEXT>(wg_nxt, has_nxt, wpol, btab, sc_base, lane, wm, raw0, raw1, acc)
    PF_DISPATCH_NT(NT, SPEC4, active_ti, PF_CALL_DIRECT);
#undef PF_CALL_DIRECT
}

template <u32 K2, u32 BOOK, u32 NT, u32 G, bool SC_HOIST, bool SPEC4, bool EARLY_LD = false>
static __device__ __forceinline__ void run_mma_direct(
    const u8* wg_nxt, bool has_nxt, u64 wpol, const u32* btab, u32 lane, u32 active_ti,
    const trellis::word_map& wm, w_reg<K2> raw0[4], w_reg<K2> raw1[4], float acc[NT][4]) {
    run_mma_direct<K2, BOOK, NT, G, SC_HOIST, SPEC4, EARLY_LD, TILE, TILE>(
        wg_nxt, has_nxt, wpol, btab, reinterpret_cast<const float*>(btab + 256u),
        lane, active_ti, wm, raw0, raw1, acc);
}

template <u32 K2, u32 BOOK, u32 NT, u32 ACC_STEP = 1u, u32 BSTRIDE = TILE, u32 SSTRIDE = TILE, u32 NEXT = K2, class WPol = u64>
static __device__ __forceinline__ void run_mma_lowreg(
    const u8* wg_cur, const u8* wg_nxt, bool has_nxt, WPol wpol_or_l2, const u32* btab, const float* sc_base, u32 lane,
    u32 active_ti, const trellis::word_map& wm, w_reg<K2>& r0, w_reg<K2>& r1, float acc[NT][4]) {
#define PF_CALL_LOWREG(N) blk_mma_lowreg<K2, BOOK, N, ACC_STEP, BSTRIDE, SSTRIDE, NEXT>(wg_cur, wg_nxt, has_nxt, wpol_or_l2, btab, sc_base, lane, wm, r0, r1, acc)
    PF_DISPATCH_NT(NT, false, active_ti, PF_CALL_LOWREG);
#undef PF_CALL_LOWREG
}

#undef PF_DISPATCH_NT

template <u32 K2, u32 BOOK, u32 NT, u32 ACC_STEP = 1u, u32 NEXT = K2, class WPol = u64>
static __device__ __forceinline__ void run_mma_lowreg(
    const u8* wg_cur, const u8* wg_nxt, bool has_nxt, WPol wpol_or_l2, const u32* btab, u32 lane,
    u32 active_ti, const trellis::word_map& wm, w_reg<K2>& r0, w_reg<K2>& r1, float acc[NT][4]) {
    run_mma_lowreg<K2, BOOK, NT, ACC_STEP, TILE, TILE, NEXT>(
        wg_cur, wg_nxt, has_nxt, wpol_or_l2, btab, reinterpret_cast<const float*>(btab + 256u),
        lane, active_ti, wm, r0, r1, acc);
}

template <u32 K2, u32 UK2, u32 BOOK, u32 NT, bool DUAL, class Prep>
static __device__ __forceinline__ void fc1_fused_loop(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, u32 g_cstep, u32 u_cstep,
    bool has1, u32 nblk, u32 j, u32 lane, u32 active_ti, u64 wpol, const trellis::word_map& wm, const trellis::word_map& wmu,
    u32* b0, u32* b1, float ag[NT][4], float au[NT][4], float ag1[NT][4], float au1[NT][4],
    Prep prep_blk) {
    const u8* wg_g = warp_w_ptr<K2>(g_base, j, lane);
    const u8* wg_u = warp_w_ptr<UK2>(u_base, j, lane);
    w_reg<(K2 > UK2 ? K2 : UK2)> r0, r1;
    load_w_p0<K2>(wg_g, lane, wpol, r0, r1);
    prep_blk(0u);
    prim::block_sync();
    for (u32 blk = 0u; blk < nblk; blk++) {
        bool more = (blk + 1u < nblk);
        if constexpr (DUAL) {
            if (has1) {
                run_mma_lowreg<K2, BOOK, NT>(wg_g, wg_g + g_cstep, true, wpol, b0, lane, active_ti, wm, r0, r1, ag);
                run_mma_lowreg<K2, BOOK, NT, 1u, UK2>(wg_g + g_cstep, wg_u, true, wpol, b0, lane, active_ti, wm, r0, r1, ag1);
                run_mma_lowreg<UK2, BOOK, NT>(wg_u, wg_u + u_cstep, true, wpol, b1, lane, active_ti, wmu, r0, r1, au);
                const u8* cur_u1 = wg_u + u_cstep;
                if (more) { wg_g += g_stride; wg_u += u_stride; }
                run_mma_lowreg<UK2, BOOK, NT, 1u, K2>(cur_u1, wg_g, more, wpol, b1, lane, active_ti, wmu, r0, r1, au1);
            } else {
                run_mma_lowreg<K2, BOOK, NT, 1u, UK2>(wg_g, wg_u, true, wpol, b0, lane, active_ti, wm, r0, r1, ag);
                const u8* cur_u = wg_u;
                if (more) { wg_g += g_stride; wg_u += u_stride; }
                run_mma_lowreg<UK2, BOOK, NT, 1u, K2>(cur_u, wg_g, more, wpol, b1, lane, active_ti, wmu, r0, r1, au);
            }
        } else {
            (void)g_cstep; (void)u_cstep; (void)has1; (void)ag1; (void)au1;
            run_mma_lowreg<K2, BOOK, NT, 1u, UK2>(wg_g, wg_u, true, wpol, b0, lane, active_ti, wm, r0, r1, ag);
            const u8* cur_u = wg_u;
            if (more) { wg_g += g_stride; wg_u += u_stride; }
            run_mma_lowreg<UK2, BOOK, NT, 1u, K2>(cur_u, wg_g, more, wpol, b1, lane, active_ti, wmu, r0, r1, au);
        }
        if (more) { prim::block_sync(); prep_blk(blk + 1u); prim::block_sync(); }
    }
}

// Decode the current projection while fetching the next projection's width.
template <u32 K2, u32 NEXT, u32 BOOK, u32 NT, bool TOK, class WPol>
static __device__ __forceinline__ void fc1_step(
    const u8* nxt, bool more, WPol pol, const u32* bt, const float* sc, u32 lane, u32 active_ti,
    const trellis::word_map& wm, w_reg<K2> raw0[4], w_reg<K2> raw1[4], float acc[NT][4]) {
    constexpr u32 BS = TOK ? 256u : TILE, SS = TOK ? 8u : TILE;
    if constexpr (NT >= 8u) {
        run_mma_blk4_fn<K2, BOOK, NT, !TOK && K2 < 8u, BS, SS, NEXT>(
            [&]() { return nxt; }, more, pol, bt, sc, lane, active_ti, wm, raw0, raw1, acc);
    } else {
        run_mma_direct<K2, BOOK, NT, K2 == 8u ? 2u : 1u, K2 == 8u, false, false, BS, SS, NEXT>(
            nxt, more, resolve_wpol(pol), bt, sc, lane, active_ti, wm, raw0, raw1, acc);
    }
}

template <u32 K2, u32 UK2, u32 BOOK, u32 NT, u32 STRIDE, bool TOK = false, class WPol, class Stage, class Sc>
static __device__ __forceinline__ void fc1_loop(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, u32 nblk,
    u32 j, u32 lane, u32 active_ti, WPol wpol_or_l2, const trellis::word_map& wm, const trellis::word_map& wmu,
    u32 btab[2][STRIDE], float ag[NT][4], float au[NT][4], Stage stage_next, Sc sc_of) {
    const u8* wg_g = warp_w_ptr<K2>(g_base, j, lane);
    const u8* wg_u = warp_w_ptr<UK2>(u_base, j, lane);
    w_reg<(K2 > UK2 ? K2 : UK2)> raw0[4], raw1[4];
    load_w_blk<K2>(wg_g, lane, resolve_wpol(wpol_or_l2), raw0, raw1);
    for (u32 blk = 0u; blk < nblk; blk++) {
        u32 cur = TOK ? (blk & 1u) : 0u;
        bool more = blk + 1u < nblk;
        matmul::cp_wait0();
        prim::block_sync();
        if constexpr (TOK) {
            if (more) stage_next(cur ^ 1u, blk + 1u);
        } else {
            stage_next(1u, blk * 2u + 1u);
        }
        fc1_step<K2, UK2, BOOK, NT, TOK>(wg_u, true, wpol_or_l2, btab[cur], sc_of(cur, 0u),
            lane, active_ti, wm, raw0, raw1, ag);
        if constexpr (!TOK) {
            matmul::cp_wait0();
            prim::block_sync();
            if (more) stage_next(0u, (blk + 1u) * 2u);
        }
        if (more) {
            wg_g += g_stride;
            wg_u += u_stride;
        }
        u32 ucur = TOK ? cur : 1u;
        fc1_step<UK2, K2, BOOK, NT, TOK>(wg_g, more, wpol_or_l2, btab[ucur], sc_of(ucur, 1u),
            lane, active_ti, wmu, raw0, raw1, au);
    }
}

template <u32 STRIDE, class Cp>
static __device__ __forceinline__ void down_stage_btab(
    const u32* dslot, u32 c, u32 cur, bool more, u32 tid, u32 active_ti, u32 btab[2][STRIDE], Cp cp_btab) {
    matmul::cp_wait0();
    prim::block_sync();
    if (more) cp_btab(btab[cur ^ 1u], dslot + u64(c + 1u) * STRIDE, tid, active_ti);
}

template <u32 K2, u32 BOOK, bool DUAL, u32 NT, u32 STRIDE, bool LOWREG = false, class WPol, class Cp>
static __device__ __forceinline__ void down_loop(
    const u8* base0, u64 stride, u64 ob_step, const u32* dslot, u32 chunks, bool two,
    u32 tid, u32 j, u32 lane, u32 active_ti, WPol wpol_or_l2, const trellis::word_map& wm,
    u32 btab[2][STRIDE], float acc0[NT][4], float acc1[NT][4], Cp cp_btab) {
    const u8* wg0 = warp_w_ptr<K2>(base0, j, lane);
    if constexpr (DUAL || (!LOWREG && K2 < 8u && NT >= 8u)) {
        w_reg<K2> raw0[4], raw1[4];
        load_w_blk<K2>(wg0, lane, resolve_wpol(wpol_or_l2), raw0, raw1);
        for (u32 c = 0u; c < chunks; c++) {
            u32 cur = c & 1u;
            bool more = c + 1u < chunks;
            down_stage_btab<STRIDE>(dslot, c, cur, more, tid, active_ti, btab, cp_btab);
            if constexpr (DUAL) {
                const u8* nxt0 = two ? (wg0 + ob_step) : (more ? (wg0 + stride) : nullptr);
                run_mma_blk4_fn<K2, BOOK, NT, (K2 == 9u)>(
                    [&]() { return nxt0; }, two || more, wpol_or_l2, btab[cur], lane, active_ti, wm, raw0, raw1, acc0);
                if (more) wg0 += stride;
                if (two) {
                    run_mma_blk4_fn<K2, BOOK, NT, (K2 == 9u)>(
                        [&]() { return wg0; }, more, wpol_or_l2, btab[cur], lane, active_ti, wm, raw0, raw1, acc1);
                }
            } else {
                (void)two; (void)ob_step; (void)acc1;
                if (more) wg0 += stride;
                run_mma_blk4_fn<K2, BOOK, NT, false>(
                    [&]() { return wg0; }, more, wpol_or_l2, btab[cur], lane, active_ti, wm, raw0, raw1, acc0);
            }
        }
    } else if constexpr (LOWREG) {
        (void)two; (void)ob_step; (void)acc1;
        w_reg<K2> r0a, r1a, r0b, r1b;
        load_w_p01<K2>(wg0, lane, resolve_wpol(wpol_or_l2), r0a, r1a, r0b, r1b);
        for (u32 c = 0u; c < chunks; c++) {
            u32 cur = c & 1u;
            bool more = c + 1u < chunks;
            down_stage_btab<STRIDE>(dslot, c, cur, more, tid, active_ti, btab, cp_btab);
            run_mma_pipe2_fn<K2, BOOK, NT>(
                wg0, [&]() { return wg0 + stride; }, more, wpol_or_l2, btab[cur], lane, active_ti, wm, r0a, r1a, r0b, r1b, acc0);
            if (more) wg0 += stride;
        }
    } else {
        (void)two; (void)ob_step; (void)acc1;
        u64 wpol = resolve_wpol(wpol_or_l2);
        constexpr bool HOIST = (K2 >= 8u);
        constexpr bool SPEC4 = (K2 >= 8u);
        w_reg<K2> raw0[4], raw1[4];
        load_w_blk<K2>(wg0, lane, wpol, raw0, raw1);
        for (u32 c = 0u; c < chunks; c++) {
            u32 cur = c & 1u;
            bool more = c + 1u < chunks;
            matmul::cp_wait0();
            prim::block_sync();
            if (more) {
                cp_btab(btab[cur ^ 1u], dslot + u64(c + 1u) * STRIDE, tid, active_ti);
                wg0 += stride;
            }
            run_mma_direct<K2, BOOK, NT, 1u, HOIST, SPEC4, (K2 > 8u)>(
                wg0, more, wpol, btab[cur], lane, active_ti, wm, raw0, raw1, acc0);
        }
    }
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

#if defined(PF_W_TMA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// Four steps, two halves, eight warps, 16*K2 bytes each.
template <u32 K2> struct alignas(16) weight_ring {
    u8 data[2][1024u * K2];
    u64 bar[2];

    __device__ void init() {
        if (threadIdx.x == 0u) {
#pragma unroll
            for (u32 s = 0; s < 2; ++s)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                    :: "r"(u32(__cvta_generic_to_shared(bar + s))) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
    }
    template <u32 W>
    __device__ void issue(u32 s, const u8* src, u64 pol) {
        static_assert(W <= K2);
        // Paged weights can lack 16-byte alignment.
        if (reinterpret_cast<u64>(src) & 15u) {
            for (u32 i = threadIdx.x; i < W * 256u; i += 256u)
                reinterpret_cast<u32*>(data[s])[i] = ld_w_256(src + i * 4u, pol);
            prim::block_sync();
            if (threadIdx.x == 0u)
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                    :: "r"(u32(__cvta_generic_to_shared(bar + s))) : "memory");
            return;
        }
        if (threadIdx.x == 0u) {
            u32 b = u32(__cvta_generic_to_shared(bar + s));
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                :: "r"(b), "r"(1024u * W) : "memory");
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                "[%0], [%1], %2, [%3], %4;"
                :: "r"(u32(__cvta_generic_to_shared(data[s]))), "l"(src),
                   "r"(1024u * W), "r"(b), "l"(pol) : "memory");
        }
    }
    __device__ void wait(u32 s, u32 phase) {
        asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680; @!p bra W;}"
            :: "r"(u32(__cvta_generic_to_shared(bar + s))), "r"(phase) : "memory");
    }
    __device__ void finish() {
        prim::block_sync();
        if (threadIdx.x == 0u) {
#pragma unroll
            for (u32 s = 0; s < 2; ++s)
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];"
                    :: "r"(u32(__cvta_generic_to_shared(bar + s))) : "memory");
        }
    }
};

template <u32 K2, u32 BOOK, u32 NT, bool TOK>
static __device__ __forceinline__ void weight_mma(
    const u8* data, const u32* bt, const float* sc, u32 j, u32 lane, u32 active,
    const trellis::word_map& wm, float acc[NT][4]) {
    const u8* ptr = warp_w_ptr<K2>(data, j, lane);
    auto read = [&](u32 half) {
        return w_lane_ok<K2>(lane) ? *reinterpret_cast<const w_reg<K2>*>(ptr + half * 128u * K2)
                                    : zero_w_raw<K2>();
    };
    if constexpr (!TOK && K2 == 9u) {
        // Wide DN1 scales each pair separately.
#pragma unroll 1
        for (u32 p = 0; p < 4; p += 2) {
            u32 h = 2u * p;
            uint2 a = read(h), b = read(h + 1), c = read(h + 2), d = read(h + 3);
            mma_pair_step<K2, BOOK, NT>(p, data, false, false, bt, sc, lane, active, wm, a, b, c, d, acc);
        }
    } else {
        w_reg<K2> lo[4], hi[4];
#pragma unroll
        for (u32 p = 0; p < 4; ++p) {
            lo[p] = read(2u * p);
            hi[p] = read(2u * p + 1u);
        }
        run_mma_blk4_fn<K2, BOOK, NT, false, TOK ? 256u : TILE, TOK ? 8u : TILE>(
            [&]() { return data; }, false, false, bt, sc, lane, active, wm, lo, hi, acc);
    }
}
#endif

}  // namespace pf_s8

#endif  // TESSERA_CUDA && PF_INT8_F16
