#pragma once
// Prefill smem and entry names, int8 or 16-bit.
#if defined(DTR_A8)
#define DTR_PK2_SM(NT) a8::smem<NT, PRE_ONLY_K2, DTR_A8 == 1>
#define DTR_PMUL_N2(K2) dtr_pre_pmul_i8_k##K2
#define DTR_M1F_N2(K2) dtr_pre_m1f_i8_k##K2
#else
#define DTR_A8 0
#define DTR_PK2_SM(NT) dtr_pre_smem<NT, DTR_PK2_W, DTR_PK2_SPLIT>
#define DTR_PMUL_N2(K2) dtr_pre_pmul_k##K2
#define DTR_M1F_N2(K2) dtr_pre_m1f
#endif
#if defined(TESSERA_CUDA)
namespace a8 {
using namespace tessera;
constexpr u32 TILE = 256u;
constexpr float W_SCALE = 4.0f * trellis::MUL1_SCALE;

// Int8 weights in byte 1 (64x), ties toward zero.
static __device__ __forceinline__ void pair_b1(u32 w, u32& q0, u32& q1) {
    u32 x1 = w * trellis::PMUL1X_1, x2 = w * trellis::PMUL1X_2;
    u32 b0 = trellis::prmt(x1, x2, 0x7610u), b1 = trellis::prmt(x1, x2, 0x5432u);
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(q0) : "r"(b0), "r"(0x40404040u), "r"(0xFFFF80C0u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(q1) : "r"(b1), "r"(0x40404040u), "r"(0xFFFF80C0u));
    q0 += q0 >> 25u; q1 += q1 >> 25u;
}

// Packs byte 1 of four pre-scaled codes, low first.
static __device__ __forceinline__ u32 pack4_b1(u32 v0, u32 v1, u32 v2, u32 v3) {
    u32 lo = trellis::prmt(v0, v1, 0x0051u), hi = trellis::prmt(v2, v3, 0x0051u);
    return trellis::prmt(lo, hi, 0x5410u);
}

// Packs the low bytes of four codes, low first.
static __device__ __forceinline__ u32 pack4(int v0, int v1, int v2, int v3) {
    u32 lo = trellis::prmt(u32(v0), u32(v1), 0x0040u), hi = trellis::prmt(u32(v2), u32(v3), 0x0040u);
    return trellis::prmt(lo, hi, 0x5410u);
}

// Decodes pair words to int8 A words, two rows.
template <u32 K2>
static __device__ __forceinline__ void tile_words(u32 a, u32 b, u32 sh, u32& lo8, u32& hi8) {
    u32 q[8];
    if constexpr (K2 == 6u) {
        u32 hi = trellis::shf_l(b, a, sh), w3;
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(w3) : "r"(b), "r"(a), "r"(26u - sh));
        pair_b1(hi >> 12u, q[0], q[1]);
        pair_b1((hi >> 6u) & 0xFFFFFu, q[2], q[3]);
        pair_b1(hi & 0xFFFFFu, q[4], q[5]);
        pair_b1(w3 & 0xFFFFFu, q[6], q[7]);
        lo8 = pack4_b1(q[0], q[1], q[2], q[3]);
        hi8 = pack4_b1(q[4], q[5], q[6], q[7]);
        return;
    }
    u32 hi = trellis::shf_l(b, a, (K2 == 8u) ? 20u : sh), lo = (K2 == 8u) ? 0u : (b << sh);
    auto st = [&](u32 n) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr bool DIRECT_REG_K8 = (K2 == 8u);
#else
    constexpr bool DIRECT_REG_K8 = false;
#endif
    if constexpr (DIRECT_REG_K8) {
            return (n == 0u) ? (hi >> 12u) : (n == 8u) ? ((hi >> 4u) & 0xFFFFFu)
                 : (n == 16u) ? ((b >> 8u) & 0xFFFFFu) : (b & 0xFFFFFu);
        }
        return trellis::word_at<12u>(hi, lo, n);
    };
    pair_b1(st(0u), q[0], q[1]);
    pair_b1(st(K2), q[2], q[3]);
    pair_b1(st(2u * K2), q[4], q[5]);
    pair_b1(st(3u * K2), q[6], q[7]);
    lo8 = pack4_b1(q[0], q[1], q[2], q[3]);
    hi8 = pack4_b1(q[4], q[5], q[6], q[7]);
}

// Decodes one tile to int8 A words, two rows.
template <u32 K2>
static __device__ __forceinline__ void tile(const u32* tw, const trellis::word_map& wm, u32& lo8, u32& hi8) {
    tile_words<K2>(tw[wm.i0], tw[wm.i1], wm.sh, lo8, hi8);
}

template <bool UNSIGNED_A = false>
static __device__ __forceinline__ void mma(int d[4], const u32 a[4], uint2 b) {
    tessera::trellis::mma_i8_m16n8k32<UNSIGNED_A>(d, a, b);
}

// Int8 m16n8k32 MMA with zero C accumulator.
template <bool UNSIGNED_A = false>
static __device__ __forceinline__ void mma_z(int d[4], const u32 a[4], uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 z = 0u;
    if constexpr (UNSIGNED_A) {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
            : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(z));
    } else {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
            : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(z));
    }
#else
    d[0] = d[1] = d[2] = d[3] = 0;
    mma<UNSIGNED_A>(d, a, b);
#endif
}

// Int8 weight of 16-bit mul1 state in byte 1.
static __device__ __forceinline__ u32 mul1_b1(u32 w) {
    u32 q;
    asm("dp4a.u32.u32 %0, %1, %2, %3;"
        : "=r"(q)
        : "r"(w * trellis::MUL1), "r"(0x40404040u), "r"(0xFFFF80C0u));
    return q + (q >> 25u);
}

// Right funnel shift of `(hi << 32) | lo`.
static __device__ __forceinline__ u32 shf_r(u32 lo, u32 hi, u32 shift) {
    u32 out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(shift));
    return out;
}

// L2 cache policy: normal when reused across row tiles.
static __device__ __forceinline__ u64 w_cache_pol(bool keep_l2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    if (keep_l2) asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    else asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    (void)keep_l2;
    return 0ull;
#endif
}

// Loads 16 bytes bypassing L1 with explicit L2 policy.
static __device__ __forceinline__ void ld_v4_pol(const u8* p, u32 dst[4], u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "l"(p), "l"(pol));
#else
    (void)pol;
    trellis::ld_nc_v4<false>(p, dst);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
static __device__ __forceinline__ u32 tma_smem_addr(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}
static __device__ __forceinline__ void tma_mbar_init(u64* bar, u32 n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :: "r"(tma_smem_addr(bar)), "r"(n) : "memory");
}
static __device__ __forceinline__ void tma_mbar_inval(u64* bar) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(tma_smem_addr(bar)) : "memory");
}
static __device__ __forceinline__ void tma_mbar_wait(u64* bar, u32 phase) {
    asm volatile(
        "{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680; @!p bra W;}\n"
        :: "r"(tma_smem_addr(bar)), "r"(phase) : "memory");
}
static __device__ __forceinline__ void tma_issue(
    void* smem, const void* gmem, u32 bytes, u64* bar, u64 pol) {
    u32 ba = tma_smem_addr(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(ba), "r"(bytes) : "memory");
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1], %2, [%3], %4;\n"
        :: "r"(tma_smem_addr(smem)), "l"(gmem), "r"(bytes), "r"(ba), "l"(pol) : "memory");
}
#endif

// Loads one 64-tile weight block with L2 policy.
template <u32 K2, bool FORCE_ALN>
static __device__ __forceinline__ void load_blk_pol(
    const u8* blk, u32 tid, bool aligned, u64 pol, u32* reg) {
    if (FORCE_ALN || aligned) {
#pragma unroll
        for (u32 c = 0u; c < trellis::blk_regs<K2> / 4u; c++) {
            if (trellis::blk_part<K2>(c, tid)) ld_v4_pol(blk + 4096u * c + (tid << 4u), reg + 4u * c, pol);
        }
    } else {
#pragma unroll
        for (u32 c = 0u; c < trellis::blk_regs<K2> / 4u; c++) {
            if (trellis::blk_part<K2>(c, tid)) {
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) reg[4u * c + i] = trellis::ld_nc_u32(blk + 4096u * c + (tid << 4u) + (i << 2u));
            }
        }
    }
}

// Extracts 16-bit state at offset `OFF` from `(hi, lo)`.
template <u32 OFF>
static __device__ __forceinline__ u32 s16_at(u32 hi, u32 lo) {
    if constexpr (OFF == 0u) return hi >> 16u;
    else if constexpr (OFF < 16u) return (hi >> (16u - OFF)) & 0xFFFFu;
    else if constexpr (OFF == 16u) return hi & 0xFFFFu;
    else if constexpr (OFF < 32u) return shf_r(lo, hi, 48u - OFF) & 0xFFFFu;
    else if constexpr (OFF == 32u) return lo >> 16u;
    else return (lo >> (48u - OFF)) & 0xFFFFu;
}

// Staged-B codebook policy for MUL1_F16 int8 weights.
template <u32 K2>
struct Mul1F16Book {
    static constexpr bool UNSIGNED_A = false;
    static constexpr u32 TILE_WORDS = 4u * K2;
    static constexpr float SCALE = W_SCALE;

    static __device__ __forceinline__ u32 decode_lo4(u32 hi, u32 lo) {
        constexpr u32 K = K2 / 2u;
        return pack4_b1(mul1_b1(s16_at<0u>(hi, lo)), mul1_b1(s16_at<K>(hi, lo)),
                        mul1_b1(s16_at<2u * K>(hi, lo)), mul1_b1(s16_at<3u * K>(hi, lo)));
    }

    static __device__ __forceinline__ u32 decode_hi4(u32 hi, u32 lo) {
        constexpr u32 K = K2 / 2u;
        return pack4_b1(mul1_b1(s16_at<4u * K>(hi, lo)), mul1_b1(s16_at<5u * K>(hi, lo)),
                        mul1_b1(s16_at<6u * K>(hi, lo)), mul1_b1(s16_at<7u * K>(hi, lo)));
    }

    static __device__ __forceinline__ void decode_pair(
        const u32* tw, const trellis::word_map& wm, u32& lo8, u32& hi8) {
        constexpr u32 TW = TILE_WORDS;
        u32 a = tw[wm.i0], b = tw[wm.i1];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        constexpr bool DIRECT_REG_K8 = (K2 == 8u);
#else
        constexpr bool DIRECT_REG_K8 = false;
#endif
        if constexpr (DIRECT_REG_K8) {
            u32 hi = trellis::shf_l(b, a, 20u);
            lo8 = pack4_b1(mul1_b1(hi >> 16u), mul1_b1((hi >> 12u) & 0xFFFFu),
                           mul1_b1((hi >> 8u) & 0xFFFFu), mul1_b1(b >> 16u));
            hi8 = pack4_b1(mul1_b1((b >> 12u) & 0xFFFFu), mul1_b1((b >> 8u) & 0xFFFFu),
                           mul1_b1((b >> 4u) & 0xFFFFu), mul1_b1(b & 0xFFFFu));
        } else {
            u32 hi = trellis::shf_l(b, a, wm.sh);
            u32 lo;
            if constexpr (K2 > 8u) {
                bool need_c = wm.sh > (48u - 7u * (K2 / 2u));
                u32 c = need_c ? tw[(wm.i1 + 1u == TW) ? 0u : (wm.i1 + 1u)] : 0u;
                lo = trellis::shf_l(c, b, wm.sh);
            } else {
                lo = b << wm.sh;
            }
            lo8 = decode_lo4(hi, lo);
            hi8 = decode_hi4(hi, lo);
        }
    }
    static __device__ __forceinline__ void decode_reg(u32 raw, u32 i0, u32& lo8, u32& hi8) {
        static_assert(K2 == 8u, "decode_reg requires K2 == 8");
        u32 a = __shfl_sync(0xFFFFFFFFu, raw, i0);
        u32 hi = trellis::shf_l(raw, a, 20u);
        lo8 = pack4_b1(mul1_b1(hi >> 16u), mul1_b1((hi >> 12u) & 0xFFFFu),
                       mul1_b1((hi >> 8u) & 0xFFFFu), mul1_b1(raw >> 16u));
        hi8 = pack4_b1(mul1_b1((raw >> 12u) & 0xFFFFu), mul1_b1((raw >> 8u) & 0xFFFFu),
                       mul1_b1((raw >> 4u) & 0xFFFFu), mul1_b1(raw & 0xFFFFu));
    }
};

// Staged-B codebook policy for PMUL1X int8 weights.
template <u32 K2>
struct Pmul1xBook {
    static constexpr bool UNSIGNED_A = false;
    static constexpr u32 TILE_WORDS = 4u * K2;
    static constexpr float SCALE = W_SCALE;

    static __device__ __forceinline__ void decode_pair(
        const u32* tw, const trellis::word_map& wm, u32& lo8, u32& hi8) {
        tile<K2>(tw, wm, lo8, hi8);
    }

    static __device__ __forceinline__ void decode_reg(u32 raw, u32 i0, u32& lo8, u32& hi8) {
        static_assert(K2 == 8u, "decode_reg requires K2 == 8");
        u32 a = __shfl_sync(0xFFFFFFFFu, raw, i0);
        tile_words<8u>(a, raw, 20u, lo8, hi8);
    }
};

template <u32 K2, u32 BOOK>
struct SelectBook { using type = Pmul1xBook<K2>; };
template <u32 K2>
struct SelectBook<K2, trellis::BOOK_MUL1_F16> { using type = Mul1F16Book<K2>; };

// One block's int8 sums, decoding ahead by one k32 slice.
template <typename Book, u32 NT, bool CHECK = true, bool ZERO_INIT = false>
static __device__ __forceinline__ void stream_book(const u32* wt, const u32* xb, u32 j, u32 active_ti,
                                                   const trellis::word_map& wm, int ia[NT][4]) {
    constexpr u32 TW = Book::TILE_WORDS;
    u32 fa[4], fn[4];
    Book::decode_pair(wt + j * TW, wm, fa[0], fa[1]);
    Book::decode_pair(wt + (8u + j) * TW, wm, fa[2], fa[3]);
#pragma unroll
    for (u32 kk = 0u; kk < 4u; kk++) {
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (!CHECK || ti < active_ti) {
                uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * TILE + (kk << 6u));
                if constexpr (ZERO_INIT) {
                    if (kk == 0u) mma_z<Book::UNSIGNED_A>(ia[ti], fa, b2);
                    else mma<Book::UNSIGNED_A>(ia[ti], fa, b2);
                } else {
                    mma<Book::UNSIGNED_A>(ia[ti], fa, b2);
                }
            }
            if (kk < 3u && ti == 0u) Book::decode_pair(wt + (((kk + 1u) << 4u) + j) * TW, wm, fn[0], fn[1]);
            if (kk < 3u && ti == NT / 2u) Book::decode_pair(wt + (((kk + 1u) << 4u) + 8u + j) * TW, wm, fn[2], fn[3]);
        }
        if (kk < 3u) { fa[0] = fn[0]; fa[1] = fn[1]; fa[2] = fn[2]; fa[3] = fn[3]; }
    }
}

// Runs one `CH`-tile MMA slice at `kk`.
template <u32 CH, bool CHECK, bool UNSIGNED_A>
static __device__ __forceinline__ void mma_chunk(
    int t[CH][4], const u32 fa_k[4], const u32* xb, u32 t0, u32 kk, u32 active_ti) {
#pragma unroll
    for (u32 c = 0u; c < CH; c++) {
        if (!CHECK || t0 + c < active_ti) {
            uint2 b2 = *reinterpret_cast<const uint2*>(xb + (t0 + c) * TILE + (kk << 6u));
            if (kk == 0u) mma_z<UNSIGNED_A>(t[c], fa_k, b2);
            else mma<UNSIGNED_A>(t[c], fa_k, b2);
        }
    }
}

// Scales and adds `CH` int8 tiles into `acc`.
template <u32 CH, bool CHECK>
static __device__ __forceinline__ void scale_chunk(
    float (*acc)[4], const int t[CH][4], const float* sx, u32 lane, u32 t0, u32 active_ti) {
#pragma unroll
    for (u32 c = 0u; c < CH; c++) {
        if (!CHECK || t0 + c < active_ti) {
            float2 s = *reinterpret_cast<const float2*>(sx + ((t0 + c) << 3u) + ((lane & 3u) << 1u));
            acc[t0 + c][0] += float(t[c][0]) * s.x; acc[t0 + c][1] += float(t[c][1]) * s.y;
            acc[t0 + c][2] += float(t[c][2]) * s.x; acc[t0 + c][3] += float(t[c][3]) * s.y;
        }
    }
}

// One staged block. `STREAM` holds NT more int sums.
template <typename Book, u32 NT, bool STREAM = (NT <= 8u), u32 CHUNK = 4u, bool CHECK = true>
static __device__ __forceinline__ void block_book(const u32* wtiles, const u32* btab, u32 j, u32 lane, u32 active_ti,
                                                  const trellis::word_map& wm, float acc[NT][4]) {
    const float* sx = reinterpret_cast<const float*>(btab + NT * TILE);
    if constexpr (STREAM) {
        int t[NT][4];
        stream_book<Book, NT, CHECK, true>(wtiles, btab + (lane << 1u), j, active_ti, wm, t);
        scale_chunk<NT, CHECK>(acc, t, sx, lane, 0u, active_ti);
    } else {
        constexpr u32 TW = Book::TILE_WORDS;
        constexpr u32 CH = NT < CHUNK ? NT : CHUNK;
        const u32* xb = btab + (lane << 1u);
        u32 fa[4][4];
#pragma unroll
        for (u32 t0 = 0u; t0 < NT; t0 += CH) {
            if (CHECK && t0 >= active_ti) break;
            int t[CH][4];
#pragma unroll
            for (u32 kk = 0u; kk < 4u; kk++) {
                if (t0 == 0u) {
                    Book::decode_pair(wtiles + ((kk << 4u) + j) * TW, wm, fa[kk][0], fa[kk][1]);
                    Book::decode_pair(wtiles + ((kk << 4u) + 8u + j) * TW, wm, fa[kk][2], fa[kk][3]);
                }
                mma_chunk<CH, CHECK, Book::UNSIGNED_A>(t, fa[kk], xb, t0, kk, active_ti);
            }
            scale_chunk<CH, CHECK>(acc, t, sx, lane, t0, active_ti);
        }
    }
}

template <u32 K2, u32 NT, bool STREAM = (NT <= 8u), u32 CHUNK = 4u, bool CHECK = true>
static __device__ __forceinline__ void block(const u32* wtiles, const u32* btab, u32 j, u32 lane, u32 active_ti,
                                             const trellis::word_map& wm, float acc[NT][4]) {
    block_book<Pmul1xBook<K2>, NT, STREAM, CHUNK, CHECK>(wtiles, btab, j, lane, active_ti, wm, acc);
}

static __device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) v = fmaxf(v, trellis::shfl_xor(v, static_cast<int>(o)));
    return v;
}

static __device__ __forceinline__ u32 q2(float a, float b, float s) {
    int qa = trellis::clamp127(a * s);
    int qb = trellis::clamp127(b * s);
    return (u32(qa) & 0xFFu) | ((u32(qb) & 0xFFu) << 8u);
}

// Loads four prep inputs, streaming past L2 when large.
static __device__ __forceinline__ void load_x4_prep(const trellis::x_t* p, float v[4]) {
#if defined(A8_PREP_EVICT_X) && A8_PREP_EVICT_X && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#if defined(X_BF16)
    uint2 w;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(w.x), "=r"(w.y) : "l"(p));
    v[0] = __uint_as_float(w.x << 16u);
    v[1] = __uint_as_float(w.x & 0xFFFF0000u);
    v[2] = __uint_as_float(w.y << 16u);
    v[3] = __uint_as_float(w.y & 0xFFFF0000u);
#else
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]) : "l"(p));
#endif
#else
    trellis::load_x4(p, v);
#endif
}

// Quantizes one warp-held row into a tile row.
static __device__ __forceinline__ float store_row(u32* tile, u32 row, u32 lane, const float v[4], float amax) {
    float s = amax > 0.0f ? 127.0f / amax : 0.0f;
    u32 p0 = q2(v[0], v[1], s), p1 = q2(v[2], v[3], s);
    u32 p0m = trellis::shfl_xor(p0, 2), p1m = trellis::shfl_xor(p1, 2);
    u32 q = lane & 3u, hi = q >> 1u;
    u32 w = ((((lane >> 3u) << 5u) + (row << 2u) + ((q & 1u) << 1u)) << 1u) + ((lane >> 2u) & 1u);
    tile[w + (hi << 1u)] = hi ? (p1m | (p1 << 16u)) : (p0 | (p0m << 16u));
    return amax / 127.0f;
}

static __device__ __forceinline__ float abs_max4(const float v[4]) {
    return fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
}

static __device__ __forceinline__ float row_max(const float v[4]) {
    return warp_max(abs_max4(v));
}

static __device__ __forceinline__ void store_v4(uint4* dst, uint4 val) {
#if defined(A8_PREP_STREAM) && A8_PREP_STREAM
    trellis::store_cs_v4(dst, val);
#else
    *dst = val;
#endif
}

// Quantizes one row with its own block scale.
static __device__ __forceinline__ void quant_row(u32* tile, float* sxs, u32 j, u32 lane, const float v[4]) {
    float s = store_row(tile, j, lane, v, row_max(v));
    if (lane == 0u) sxs[j] = s;
}

// Writes G shared tiles, 64 threads each.
template <u32 G>
static __device__ __forceinline__ void store_tiles(const u32* tile, u32* dst_s, u64 blk, u32 sub, u32 tid) {
    u32 b = tid >> 6u, idx = tid & 63u;
    if (b < G) {
        uint4* dst = reinterpret_cast<uint4*>(dst_s + (blk + b) * 2048u + (sub << 8u));
        store_v4(dst + idx, reinterpret_cast<const uint4*>(tile + b * TILE)[idx]);
    }
}

// Writes G block-scaled tiles and their scales.
template <u32 G>
static __device__ __forceinline__ void flush_block(const u32* tile, const float* sxs, u32* dst_s, float* sx_s,
                                                   u64 blk, u32 c0, u32 mpad, u32 r0, u32 sub, u32 tid) {
    store_tiles<G>(tile, dst_s, blk, sub, tid);
    if (tid < 2u * G) {
        u32 sb = tid >> 1u, half = tid & 1u;
        reinterpret_cast<uint4*>(sx_s + u64(c0 + sb) * mpad + r0)[half] =
            reinterpret_cast<const uint4*>(sxs + (sb << 3u))[half];
    }
}

// Quantizes and writes NB token-scaled tiles through G shared slots.
template <u32 NB, u32 G>
static __device__ __forceinline__ void flush_token(
    u32 tile[G][TILE], float sxs[8], u32* dst_s, float* sx_s, u32 tid, u32 j, u32 lane, u32 rt,
    u32 sub, u32 r0, const float v[NB][4], float amax, bool sync_before) {
    amax = warp_max(amax);
    if (sync_before) prim::block_sync();
    if (lane == 0u) sxs[j] = amax / 127.0f;
#pragma unroll
    for (u32 cb = 0u; cb < NB; cb += G) {
        if (cb > 0u) prim::block_sync();
#pragma unroll
        for (u32 b = 0u; b < G; b++) store_row(tile[b], j, lane, v[cb + b], amax);
        prim::block_sync();
        store_tiles<G>(tile[0], dst_s, u64(rt) * NB + cb, sub, tid);
        if (cb == 0u && tid < 2u) {
            reinterpret_cast<uint4*>(sx_s + r0)[tid] = reinterpret_cast<const uint4*>(sxs)[tid];
        }
    }
}

// Writes `n_ti` block-scaled rotated tiles and their scales.
static __device__ __forceinline__ void store_rot_block(
    u32* out_u, const u32* rot, const float* sxs, u32 m, u32 nblk, u32 ob, u32 r0, u32 h, u32 n_ti,
    u32 tid) {
    u32 mt = (m + 63u) >> 6u, mpad = mt << 6u;
    u32 g = (r0 >> 3u) + h, rt = g >> 3u, sub_ti = g & 7u;
    uint4* dst = reinterpret_cast<uint4*>(out_u + (u64(rt) * nblk + ob) * 2048u + (sub_ti << 8u));
    const uint4* src = reinterpret_cast<const uint4*>(rot);
    for (u32 i = tid; i < n_ti * 64u; i += 256u) trellis::store_cs_v4(dst + i, src[i]);
    if (tid < 2u * n_ti) {
        float* sx = reinterpret_cast<float*>(out_u + u64(mt) * nblk * 2048u);
        reinterpret_cast<uint4*>(sx + u64(ob) * mpad + r0 + (h << 3u))[tid] =
            reinterpret_cast<const uint4*>(sxs)[tid];
    }
}

// Quantizes and writes one block-scaled tile from split-K reduce.
static __device__ __forceinline__ void reduce_rot_block(
    const float v[4], u32* out_u, u32 m, u32 nblk, u32 ob, u32 by, u32 tid, u32 j, u32 lane) {
    __shared__ alignas(16) u32 sm_rot[TILE];
    __shared__ alignas(16) float sm_sxs[8];
    quant_row(sm_rot, sm_sxs, j, lane, v);
    prim::block_sync();
    u32 mt = (m + 63u) >> 6u, mpad = mt << 6u;
    float* sx = reinterpret_cast<float*>(out_u + u64(mt) * nblk * 2048u);
    flush_block<1u>(sm_rot, sm_sxs, out_u, sx, u64(by >> 3u) * nblk + ob, ob, mpad, by << 3u, by & 7u, tid);
}

// Direct-register K2=8 sums with decode and prefetch overlap.
template <typename Book, u32 NT, bool CHECK = true, bool ZERO_INIT = false>
static __device__ __forceinline__ void stream_reg_k8(
    u32 raw0[4], u32 raw1[4], const u8* wg_nxt, bool nxt, const u32* xb, u32 active_ti,
    u32 i0, int ia[NT][4]) {
    u32 fa[4], fn[4];
    Book::decode_reg(raw0[0], i0, fa[0], fa[1]);
    Book::decode_reg(raw1[0], i0, fa[2], fa[3]);
    if (nxt) {
        raw0[0] = trellis::ld_nc_u32(wg_nxt);
        raw1[0] = trellis::ld_nc_u32(wg_nxt + 1024u);
    }
#pragma unroll
    for (u32 kk = 0u; kk < 4u; kk++) {
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (!CHECK || ti < active_ti) {
                uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * TILE + (kk << 6u));
                if constexpr (ZERO_INIT) {
                    if (kk == 0u) mma_z<Book::UNSIGNED_A>(ia[ti], fa, b2);
                    else mma<Book::UNSIGNED_A>(ia[ti], fa, b2);
                } else {
                    mma<Book::UNSIGNED_A>(ia[ti], fa, b2);
                }
            }
            if (kk < 3u && ti == 0u) {
                Book::decode_reg(raw0[kk + 1u], i0, fn[0], fn[1]);
                if (nxt) raw0[kk + 1u] = trellis::ld_nc_u32(wg_nxt + ((kk + 1u) << 11u));
            }
            if (kk < 3u && ti == NT / 2u) {
                Book::decode_reg(raw1[kk + 1u], i0, fn[2], fn[3]);
                if (nxt) raw1[kk + 1u] = trellis::ld_nc_u32(wg_nxt + ((kk + 1u) << 11u) + 1024u);
            }
        }
        if (kk < 3u) { fa[0] = fn[0]; fa[1] = fn[1]; fa[2] = fn[2]; fa[3] = fn[3]; }
    }
}

// Direct-register K2=8 block-scaled step with chunked decode overlap.
template <typename Book, u32 NT, bool STREAM = (NT <= 8u), u32 CHUNK = 2u, bool CHECK = true>
static __device__ __forceinline__ void block_reg_k8(
    u32 raw0[4], u32 raw1[4], const u8* wg_nxt, bool nxt, const u32* btab, u32 lane,
    u32 active_ti, u32 i0, float acc[NT][4]) {
    const float* sx = reinterpret_cast<const float*>(btab + NT * TILE);
    const u32* xb = btab + (lane << 1u);
    if constexpr (STREAM) {
        int t[NT][4];
        stream_reg_k8<Book, NT, CHECK, true>(raw0, raw1, wg_nxt, nxt, xb, active_ti, i0, t);
        scale_chunk<NT, CHECK>(acc, t, sx, lane, 0u, active_ti);
    } else {
        u32 fa[4][4];
        constexpr u32 CH = NT < CHUNK ? NT : CHUNK;
#pragma unroll
        for (u32 t0 = 0u; t0 < NT; t0 += CH) {
            if (CHECK && t0 > 0u && t0 >= active_ti) break;
            int t[CH][4];
#pragma unroll
            for (u32 kk = 0u; kk < 4u; kk++) {
                if (t0 == 0u) {
                    Book::decode_reg(raw0[kk], i0, fa[kk][0], fa[kk][1]);
                    Book::decode_reg(raw1[kk], i0, fa[kk][2], fa[kk][3]);
                    if (nxt) {
                        raw0[kk] = trellis::ld_nc_u32(wg_nxt + (kk << 11u));
                        raw1[kk] = trellis::ld_nc_u32(wg_nxt + (kk << 11u) + 1024u);
                    }
                }
                mma_chunk<CH, CHECK, Book::UNSIGNED_A>(t, fa[kk], xb, t0, kk, active_ti);
            }
            scale_chunk<CH, CHECK>(acc, t, sx, lane, t0, active_ti);
        }
    }
}

template <u32 NT, u32 K2, bool TOKEN>
struct tma_cfg {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    static constexpr u32 SLOT = NT * TILE + (TOKEN ? 0u : 8u * NT), W = 256u * K2;
    static constexpr bool ON = (NT == 4u || NT == 8u) && K2 != 8u && ((2u * SLOT + 2u * W) * 4u + 128u <= 49152u);
#else
    static constexpr bool ON = false;
#endif
};

template <u32 NT, u32 K2, bool TOKEN, bool USE_TMA = tma_cfg<NT, K2, TOKEN>::ON>
union alignas(16) smem {
    static constexpr bool TMA = false;
    static constexpr u32 SLOT = NT * TILE + (TOKEN ? 0u : 8u * NT), W = 256u * K2;
    static constexpr u32 WS = (TOKEN && (2u * SLOT + 2u * W) * 4u <= 49152u) ? 2u : 1u;
    static constexpr u32 K_BYTES = (2u * SLOT + WS * W) * 4u;
    static constexpr u32 EP_STEP = (NT % 8u == 0u && K_BYTES >= 64u * 132u * 4u) ? 8u : ((NT < 4u) ? NT : 4u);
    static constexpr u32 EP_STRIDE = (K_BYTES >= 32u * 132u * 4u) ? 132u : 128u;
    static constexpr u32 ROT_STEP = (NT >= 4u && K_BYTES >= 20608u) ? 4u : ((NT < 2u) ? NT : 2u);
    struct { u32 btab[2][SLOT]; u32 wtiles[WS][W]; } k;
    struct { float out[ROT_STEP * 8u][128]; u32 rot[ROT_STEP * TILE]; float sxs[ROT_STEP * 8u]; } e;
    float ep[EP_STEP * 8u][EP_STRIDE];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
template <u32 NT, u32 K2, bool TOKEN>
union alignas(128) smem<NT, K2, TOKEN, true> {
    static constexpr bool TMA = true;
    static constexpr u32 SLOT = NT * TILE + (TOKEN ? 0u : 8u * NT), W = 256u * K2;
    static constexpr u32 WS = 2u;
    static constexpr u32 K_BYTES = (2u * SLOT + 2u * W) * 4u;
    static constexpr u32 EP_STEP = (NT % 8u == 0u && K_BYTES >= 64u * 132u * 4u) ? 8u : ((NT < 4u) ? NT : 4u);
    static constexpr u32 EP_STRIDE = (K_BYTES >= 32u * 132u * 4u) ? 132u : 128u;
    static constexpr u32 ROT_STEP = (NT >= 4u && K_BYTES >= 20608u) ? 4u : ((NT < 2u) ? NT : 2u);
    struct { u32 btab[2][SLOT]; u32 wtiles[2][W]; u64 mbar[2]; } k;
    struct { float out[ROT_STEP * 8u][128]; u32 rot[ROT_STEP * TILE]; float sxs[ROT_STEP * 8u]; } e;
    float ep[EP_STEP * 8u][EP_STRIDE];
};
#endif

// Direct-register K2=8 smem on sm_100+ omits wtiles.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
template <u32 NT, bool TOKEN>
union alignas(16) smem<NT, 8u, TOKEN, false> {
    static constexpr bool TMA = false;
    static constexpr u32 SLOT = NT * TILE + (TOKEN ? 0u : 8u * NT), W_ORIG = 256u * 8u;
    static constexpr u32 WS_ORIG = (TOKEN && (2u * SLOT + 2u * W_ORIG) * 4u <= 49152u) ? 2u : 1u;
    static constexpr u32 BUDGET = (2u * SLOT + WS_ORIG * W_ORIG) * 4u;
    static constexpr u32 WS = 1u;
    static constexpr u32 K_BYTES = (2u * SLOT) * 4u;
    static constexpr u32 EP_STEP = (NT % 8u == 0u && BUDGET >= 64u * 132u * 4u) ? 8u : ((NT < 4u) ? NT : 4u);
    static constexpr u32 EP_STRIDE = (BUDGET >= 32u * 132u * 4u) ? 132u : 128u;
    static constexpr u32 ROT_STEP = (NT >= 4u && BUDGET >= 20608u) ? 4u : ((NT < 2u) ? NT : 2u);
    struct { u32 btab[2][SLOT]; } k;
    struct { float out[ROT_STEP * 8u][128]; u32 rot[ROT_STEP * TILE]; float sxs[ROT_STEP * 8u]; } e;
    float ep[EP_STEP * 8u][EP_STRIDE];
};
#endif

// Loads one staged activation tile into shared memory.
template <u32 NT, bool TOKEN, bool FULL>
static __device__ __forceinline__ void load_x_tile(
    u32* dst, const u32* xq, const float* sx, u32 mpad, u32 g0, u32 blk_total, u32 r0, u32 c0,
    u32 active_ti, u32 tid, const u32* x_p0, const u32* x_p1, const float* sx_p) {
    if constexpr (NT == 8u || NT == 16u) {
        u32 t_ti = tid >> 6u;
#pragma unroll
        for (u32 c = 0u; c < NT / 4u; c++) {
            if (FULL || (c << 2u) + t_ti < active_ti) {
                const u32* base = (c < 2u) ? x_p0 : x_p1;
                matmul::cp16(dst + (c << 10u) + (tid << 2u), base + ((c & 1u) << 10u), true);
            }
        }
        if constexpr (!TOKEN) {
            if (tid < (FULL ? (2u * NT) : (2u * active_ti))) matmul::cp16(dst + NT * TILE + (tid << 2u), sx_p, true);
        }
    } else {
        u32 n64 = FULL ? (NT * 64u) : (active_ti * 64u);
        for (u32 i = tid; i < n64; i += 256u) {
            u32 s = i >> 6u, off = (i & 63u) << 2u, g = g0 + s;
            const u32* src = xq + (u64(g >> 3u) * blk_total + c0) * 2048u + ((g & 7u) << 8u) + off;
            matmul::cp16(dst + (s << 8u) + off, src, true);
        }
        if constexpr (!TOKEN) {
            if (tid < (FULL ? (2u * NT) : (2u * active_ti))) {
                matmul::cp16(dst + NT * TILE + (tid << 2u), sx + u64(c0) * mpad + r0 + (tid << 2u), true);
            }
        }
    }
}

// One dense K-loop specialization for `WS == 1`.
template <u32 K2, u32 NT, bool TOKEN, u32 BOOK, bool CHECK, bool FORCE_ALN, typename S>
static __device__ __forceinline__ void dense_kloop(
    const u8* gb, u64 sG, bool aligned, u64 w_pol, u32 blk_per, u32 active_ti, u32 tid, u32 j, u32 lane,
    const trellis::word_map& wm, S& sm, int ia[NT][4], float acc[NT][4], const u32* xq, const float* sx,
    u32 mpad, u32 g0, u32 blk_total, u32 r0, u32 ib0, const u32* x_p0, const u32* x_p1, const float* sx_p) {
    using Book = typename SelectBook<K2, BOOK>::type;
    constexpr bool FULL = !CHECK;
    constexpr bool DO_STREAM = (NT < 8u || K2 <= 8u);
    constexpr u32 BLK_CHUNK = (NT == 16u) ? 4u : 2u;
    auto load_x = [&](u32 b, u32 c0) {
        load_x_tile<NT, TOKEN, FULL>(sm.k.btab[b], xq, sx, mpad, g0, blk_total, r0, c0, active_ti, tid, x_p0, x_p1, sx_p);
    };
    auto adv_x = [&]() {
        if constexpr (NT == 8u || NT == 16u) {
            x_p0 += 2048u;
            if constexpr (NT == 16u) x_p1 += 2048u;
            if constexpr (!TOKEN) sx_p += mpad;
        }
    };
    u32 nw[trellis::blk_regs<K2>];
    load_blk_pol<K2, FORCE_ALN>(gb, tid, aligned, w_pol, nw);
    load_x(0u, ib0);
    matmul::cp_commit();
    for (u32 c0 = 0u; c0 < blk_per; c0++) {
        u32 b = c0 & 1u;
        bool nxt = c0 + 1u < blk_per;
        trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[0]);
        if (nxt) {
            gb += sG;
            adv_x();
            load_blk_pol<K2, FORCE_ALN>(gb, tid, aligned, w_pol, nw);
            load_x(b ^ 1u, ib0 + c0 + 1u);
            matmul::cp_commit(); matmul::cp_wait1();
        } else matmul::cp_wait0();
        prim::block_sync();
        if constexpr (TOKEN) {
            stream_book<Book, NT, CHECK>(sm.k.wtiles[0], sm.k.btab[b] + (lane << 1u), j, CHECK ? active_ti : NT, wm, ia);
        } else {
            block_book<Book, NT, DO_STREAM, BLK_CHUNK, CHECK>(sm.k.wtiles[0], sm.k.btab[b], j, lane, CHECK ? active_ti : NT, wm, acc);
        }
        if (nxt) prim::block_sync();
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
// Blackwell 1D TMA double-buffered dense K-loop (`NT=4,8`).
template <u32 K2, u32 NT, bool TOKEN, u32 BOOK, bool CHECK, typename S>
static __device__ __forceinline__ void dense_tma(
    const u8* gb, u64 sG, bool keep_l2, u32 blk_per, u32 active_ti, u32 tid, u32 j, u32 lane,
    const trellis::word_map& wm, S& sm, int ia[NT][4], float acc[NT][4], const u32* xq, const float* sx,
    u32 mpad, u32 g0, u32 blk_total, u32 r0, u32 ib0, const u32* x_p0, const u32* x_p1, const float* sx_p) {
    using Book = typename SelectBook<K2, BOOK>::type;
    constexpr bool FULL = !CHECK;
    constexpr bool DO_STREAM = (NT < 8u || K2 <= 8u);
    constexpr u32 BLK_BYTES = 64u * trellis::tile_bytes_b<K2, BOOK>;
    static_assert((sizeof(sm.k.btab) & 127u) == 0u, "TMA wtiles[0] must be 128B-aligned");
    static_assert((sizeof(sm.k.wtiles[0]) & 127u) == 0u, "TMA wtiles[1] must be 128B-aligned");
    static_assert(BLK_BYTES == sizeof(sm.k.wtiles[0]), "TMA burst size mismatch");
    auto load_x = [&](u32 b, u32 c0) {
        load_x_tile<NT, TOKEN, FULL>(sm.k.btab[b], xq, sx, mpad, g0, blk_total, r0, c0, active_ti, tid, x_p0, x_p1, sx_p);
    };
    auto adv_x = [&]() {
        if constexpr (NT == 8u) {
            x_p0 += 2048u;
            if constexpr (!TOKEN) sx_p += mpad;
        }
    };
    if (tid == 0u) {
        tma_mbar_init(&sm.k.mbar[0], 1u);
        tma_mbar_init(&sm.k.mbar[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        tma_issue(sm.k.wtiles[0], gb, BLK_BYTES, &sm.k.mbar[0], w_cache_pol(keep_l2));
    }
    load_x(0u, ib0);
    matmul::cp_commit();
    prim::block_sync();
    for (u32 c0 = 0u; c0 < blk_per; c0++) {
        u32 b = c0 & 1u, ph = (c0 >> 1u) & 1u;
        bool nxt = c0 + 1u < blk_per;
        matmul::cp_wait0();
        tma_mbar_wait(&sm.k.mbar[b], ph);
        prim::block_sync();
        if (nxt) {
            adv_x();
            load_x(b ^ 1u, ib0 + c0 + 1u);
            matmul::cp_commit();
            gb += sG;
            if (tid == 0u) {
                tma_issue(sm.k.wtiles[b ^ 1u], gb, BLK_BYTES, &sm.k.mbar[b ^ 1u], w_cache_pol(keep_l2));
            }
        }
        if constexpr (TOKEN) {
            stream_book<Book, NT, CHECK>(sm.k.wtiles[b], sm.k.btab[b] + (lane << 1u), j, CHECK ? active_ti : NT, wm, ia);
        } else {
            block_book<Book, NT, DO_STREAM, 2u, CHECK>(sm.k.wtiles[b], sm.k.btab[b], j, lane, CHECK ? active_ti : NT, wm, acc);
        }
    }
    prim::block_sync();
    if (tid == 0u) {
        tma_mbar_inval(&sm.k.mbar[0]);
        tma_mbar_inval(&sm.k.mbar[1]);
    }
}
#endif

// Dense int8 K loop with token or block scales.
template <u32 K2, u32 NT, bool TOKEN, u32 BOOK = trellis::BOOK_PMUL1X_F16, typename S>
static __device__ __forceinline__ void dense(
    const u8* gb, u64 sG, bool aligned, u32 blk_per, u32 active_ti, u32 tid, u32 j, u32 lane,
    const trellis::word_map& wm, S& sm, float acc[NT][4], const float* xpre, u32 m, u32 blk_total,
    u32 r0, u32 ib0) {
    using Book = typename SelectBook<K2, BOOK>::type;
    u32 mpad = ((m + 63u) >> 6u) << 6u, g0 = r0 >> 3u, sl = (lane & 3u) << 1u;
    const u32* xq = reinterpret_cast<const u32*>(xpre);
    const float* sx = xpre + u64(mpad >> 6u) * blk_total * 2048u;
    int ia[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        if constexpr (!TOKEN) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
        ia[ti][0] = ia[ti][1] = ia[ti][2] = ia[ti][3] = 0;
    }
    const u32* x_p0 = xq + (u64(g0 >> 3u) * blk_total + ib0) * 2048u + (tid << 2u);
    const u32* x_p1 = x_p0 + u64(blk_total) * 2048u;
    const float* sx_p = sx + u64(ib0) * mpad + r0 + (tid << 2u);
    auto load_x = [&](u32 b, u32 c0) {
        load_x_tile<NT, TOKEN, false>(sm.k.btab[b], xq, sx, mpad, g0, blk_total, r0, c0, active_ti, tid, x_p0, x_p1, sx_p);
    };
    auto adv_x = [&]() {
        if constexpr (NT == 8u || NT == 16u) {
            x_p0 += 2048u;
            if constexpr (NT == 16u) x_p1 += 2048u;
            if constexpr (!TOKEN) sx_p += mpad;
        }
    };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr bool DIRECT_REG_K8 = (K2 == 8u);
#else
    constexpr bool DIRECT_REG_K8 = false;
#endif
    if constexpr (DIRECT_REG_K8) {
        (void)aligned;
        const u8* wg = gb + (j << 7u) + (lane << 2u);
        u32 raw0[4], raw1[4];
#pragma unroll
        for (u32 kk = 0u; kk < 4u; kk++) {
            raw0[kk] = trellis::ld_nc_u32(wg + (kk << 11u));
            raw1[kk] = trellis::ld_nc_u32(wg + (kk << 11u) + 1024u);
        }
        load_x(0u, ib0);
        matmul::cp_commit();
        for (u32 c0 = 0u; c0 < blk_per; c0++) {
            u32 b = c0 & 1u;
            bool nxt = c0 + 1u < blk_per;
            matmul::cp_wait0();
            prim::block_sync();
            if (nxt) {
                adv_x();
                load_x(b ^ 1u, ib0 + c0 + 1u);
                matmul::cp_commit();
                wg += sG;
            }
            if constexpr (TOKEN) {
                stream_reg_k8<Book, NT, true>(raw0, raw1, wg, nxt, sm.k.btab[b] + (lane << 1u), active_ti, wm.i0, ia);
            } else {
                block_reg_k8<Book, NT, (NT <= 8u), 2u, true>(raw0, raw1, wg, nxt, sm.k.btab[b], lane, active_ti, wm.i0, acc);
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    } else if constexpr (S::TMA) {
        if (blk_per > 0u) {
#if defined(DTR_W_KEEP_L2) && DTR_W_KEEP_L2 == 2
            bool keep_l2 = true;
#elif defined(DTR_W_KEEP_L2) && DTR_W_KEEP_L2 == 1
            bool keep_l2 = (m > 8u * NT);
#else
            bool keep_l2 = false;
#endif
            if (aligned && ((sG & 15ull) == 0ull)) {
                if (active_ti == NT) {
                    dense_tma<K2, NT, TOKEN, BOOK, false>(
                        gb, sG, keep_l2, blk_per, NT, tid, j, lane, wm, sm, ia, acc, xq, sx, mpad, g0, blk_total, r0, ib0, x_p0, x_p1, sx_p);
                } else {
                    dense_tma<K2, NT, TOKEN, BOOK, true>(
                        gb, sG, keep_l2, blk_per, active_ti, tid, j, lane, wm, sm, ia, acc, xq, sx, mpad, g0, blk_total, r0, ib0, x_p0, x_p1, sx_p);
                }
            } else {
                dense_kloop<K2, NT, TOKEN, BOOK, true, false>(
                    gb, sG, aligned, w_cache_pol(keep_l2), blk_per, active_ti, tid, j, lane, wm, sm, ia, acc, xq, sx, mpad, g0, blk_total, r0, ib0, x_p0, x_p1, sx_p);
            }
        }
#endif
    } else if constexpr (S::WS == 2u) {
        u64 w_pol = matmul::evict_pol();
        auto load_w = [&](u32* dst, const u8* src) {
            if (aligned) {
#pragma unroll
                for (u32 c = 0u; c < trellis::blk_regs<K2> / 4u; c++) {
                    if (!trellis::blk_part<K2>(c, tid)) continue;
                    u32* p = dst + 1024u * c + (tid << 2u);
                    asm volatile("" : "+l"(p));
                    matmul::cp16_evict(p, src + 4096u * c + (tid << 4u), true, w_pol);
                }
            } else {
#pragma unroll
                for (u32 c = 0u; c < trellis::blk_regs<K2> / 4u; c++) {
                    if (!trellis::blk_part<K2>(c, tid)) continue;
                    u32* p = dst + 1024u * c + (tid << 2u);
                    for (u32 i = 0u; i < 4u; i++) p[i] = trellis::ld_nc_u32(src + 4096u * c + (tid << 4u) + (i << 2u));
                }
            }
        };
        load_w(sm.k.wtiles[0], gb);
        load_x(0u, ib0);
        matmul::cp_commit();
        for (u32 c0 = 0u; c0 < blk_per; c0++) {
            u32 b = c0 & 1u;
            matmul::cp_wait0();
            prim::block_sync();
            if (c0 + 1u < blk_per) {
                gb += sG;
                adv_x();
                load_w(sm.k.wtiles[b ^ 1u], gb);
                load_x(b ^ 1u, ib0 + c0 + 1u);
                matmul::cp_commit();
            }
            if (active_ti == NT) stream_book<Book, NT, false>(sm.k.wtiles[b], sm.k.btab[b] + (lane << 1u), j, NT, wm, ia);
            else stream_book<Book, NT, true>(sm.k.wtiles[b], sm.k.btab[b] + (lane << 1u), j, active_ti, wm, ia);
        }
    } else if (blk_per > 0u) {
#if defined(DTR_W_KEEP_L2) && DTR_W_KEEP_L2 == 2
        bool keep_l2 = true;
#elif defined(DTR_W_KEEP_L2) && DTR_W_KEEP_L2 == 1
        bool keep_l2 = (m > 8u * NT);
#else
        bool keep_l2 = false;
#endif
        u64 w_pol = w_cache_pol(keep_l2);
        if (aligned && active_ti == NT) {
            dense_kloop<K2, NT, TOKEN, BOOK, false, true>(
                gb, sG, true, w_pol, blk_per, NT, tid, j, lane, wm, sm, ia, acc, xq, sx, mpad, g0, blk_total, r0, ib0, x_p0, x_p1, sx_p);
        } else {
            dense_kloop<K2, NT, TOKEN, BOOK, true, false>(
                gb, sG, aligned, w_pol, blk_per, active_ti, tid, j, lane, wm, sm, ia, acc, xq, sx, mpad, g0, blk_total, r0, ib0, x_p0, x_p1, sx_p);
        }
    }
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        if (!TOKEN && ti >= active_ti) break;
        float2 s = make_float2(W_SCALE, W_SCALE);
        if constexpr (TOKEN) {
            s = ti < active_ti ? *reinterpret_cast<const float2*>(sx + r0 + (ti << 3u) + sl) : make_float2(0.0f, 0.0f);
            s.x *= W_SCALE; s.y *= W_SCALE;
            acc[ti][0] = float(ia[ti][0]); acc[ti][1] = float(ia[ti][1]);
            acc[ti][2] = float(ia[ti][2]); acc[ti][3] = float(ia[ti][3]);
        }
        acc[ti][0] *= s.x; acc[ti][1] *= s.y; acc[ti][2] *= s.x; acc[ti][3] *= s.y;
    }
}
}  // namespace a8
#endif
