// tessera:safe_math
#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant uint TM_HEAD = 16u;
constant uint TM_INPUT_SIDE = 2u;
constant uint TM_SIDE_MASK = 0xFFFFu;
constant uint TM_PAGED = 0x80000000u;
constant uint TM_TABLE = 24u;
constant uint TM_MIX_TABLE = 24u;
constant uint TM_MIX_ROW = 16u;
constant uint TM_MCG = 0xCBAC1FEDu;
constant uint TM_MUL1 = 0x83DCD12Du;
constant uint TM_PMCG2 = 0xBCA14C51u;
constant uint TM_PMUL1X_1 = 0x13755EC1u;
constant uint TM_PMUL1X_2 = 0xF8D9B559u;
constant float TM_INV_SQRT128 = 0.08838834764831844f;
constant uint TM_XS_STRIDE = 132u;
constant uint TM_WS_STRIDE = 20u;
constant uint TM_PF_WS_STRIDE = 18u;

enum TmBook : uint {
    TM_BOOK_MCG = 0u,
    TM_BOOK_MUL1 = 1u,
    TM_BOOK_PMCGX = 2u,
    TM_BOOK_PMUL1X_F16 = 3u,
    TM_BOOK_PMUL1X = 4u,
    TM_BOOK_MUL1_F16 = 5u,
    TM_BOOK_Q7X = 6u,
    TM_BOOK_PMUL1X_I8 = 7u,
    TM_BOOK_MUL1_I8 = 8u,
};

static inline constexpr bool tm_is_pair(uint book) {
    return book == TM_BOOK_PMCGX || book == TM_BOOK_PMUL1X_F16 || book == TM_BOOK_PMUL1X
        || book == TM_BOOK_PMUL1X_I8;
}

// Words in one 16x16 tile. Q7X widths count quarter bits.
template <uint K2, uint BOOK>
static inline constexpr uint tm_tile_words() {
    return (BOOK == TM_BOOK_Q7X) ? 2u * K2 : 4u * K2;
}

// Tile bytes for each unit of width.
static inline constexpr uint tm_width_bytes(uint book) {
    return book == TM_BOOK_Q7X ? 8u : 16u;
}

// The accumulator factor: pmul1x-f16 includes 4x for subnormal decode.
template <uint BOOK>
static inline constexpr float tm_book_scale() {
    return (BOOK == TM_BOOK_PMUL1X_F16) ? 3.46484375f : (BOOK == TM_BOOK_MUL1_F16) ? 0.8662109375f : 1.0f;
}

// Rounds four half values (|v| < 448) to E4M3.
static inline half4 tm_round_e4m3_4(half4 v) {
    uint2 m_bits = (as_type<uint2>(v) & 0x7C007C00u) + 0x1E001E00u;
    half4 m = max(as_type<half4>(m_bits), half4(3.0h));
    return (v + m) - m;
}

// Register 128-point Walsh-Hadamard transform across one SIMD group.
static inline float4 tm_wht128(float4 v, uint lane, float scale) {
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    for (uint mask = 1u; mask < 32u; mask <<= 1u) {
        float sign = (lane & mask) ? -1.0f : 1.0f;
        float4 peer = float4(
            simd_shuffle_xor(v.x, ushort(mask)),
            simd_shuffle_xor(v.y, ushort(mask)),
            simd_shuffle_xor(v.z, ushort(mask)),
            simd_shuffle_xor(v.w, ushort(mask)));
        v = peer + sign * v;
    }
    return v * scale;
}

// Decodes four mul1 E4M3 weights via half FMA.
static inline half4 tm_mul1_lut4(uint4 s) {
    half4 h = as_type<half4>(ushort4(s) | ushort4(0x6400u));
    return tm_round_e4m3_4(fma(h, half4(as_type<half>(ushort(0x1EEEu))),
                                  half4(as_type<half>(ushort(0xC931u)))));
}
static inline half4 tm_mul1_lut4_tg(uint4 s, threadgroup const ushort *lut) {
    return half4(as_type<half>(lut[s.x]), as_type<half>(lut[s.y]),
                 as_type<half>(lut[s.z]), as_type<half>(lut[s.w]));
}

static inline constexpr bool tm_uses_lut(uint book) {
    return book == TM_BOOK_MUL1 || book == TM_BOOK_PMUL1X;
}

// Fills the mul1 table: 256 threads, four sums each.
static inline void tm_load_mul1_lut(threadgroup ushort *lut, uint tid) {
    if (tid >= 256u) return;
    ushort4 v = as_type<ushort4>(tm_mul1_lut4(uint4(tid) + uint4(0u, 256u, 512u, 768u)));
    lut[tid] = v.x; lut[tid + 256u] = v.y; lut[tid + 512u] = v.z; lut[tid + 768u] = v.w;
}

// Packed sum pairs as int8, ties to zero.
static inline vec<int8_t, 4> tm_sums_to_i8_4(uint2 sums) {
    uint2 t = sums + 0x00030003u;
    uint2 u = (((t + ((~t >> 9u) & 0x00010001u)) >> 2u) & 0x00FF00FFu) ^ 0x00800080u;
    return as_type<vec<int8_t, 4>>(ushort2(u | (u >> 8u)));
}

template <uint BOOK>
static inline auto tm_decode_quad(
    uint a, uint b, uint c, uint d, threadgroup const ushort *lut = nullptr) {
    if constexpr (BOOK == TM_BOOK_MUL1 || BOOK == TM_BOOK_MUL1_F16 || BOOK == TM_BOOK_MUL1_I8) {
        uint4 z = uint4(a, b, c, d) * TM_MUL1;
        uint4 t = (z & 0x00FF00FFu) + ((z >> 8u) & 0x00FF00FFu);
        uint4 s = (t & 0xFFFFu) + (t >> 16u);
        if constexpr (BOOK == TM_BOOK_MUL1_I8) {
            return tm_sums_to_i8_4(as_type<uint2>(ushort4(s)));
        } else if constexpr (BOOK == TM_BOOK_MUL1_F16) {
            return as_type<half4>(ushort4(s) | ushort4(0x4800u)) - half4(11.984375h);
        } else {
            return lut ? tm_mul1_lut4_tg(s, lut) : tm_mul1_lut4(s);
        }
    } else {
        uint4 h = ((uint4(a, b, c, d) * TM_MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        half2 h0 = as_type<half2>(h.x), h1 = as_type<half2>(h.y);
        half2 h2 = as_type<half2>(h.z), h3 = as_type<half2>(h.w);
        half4 lo = half4(h0.x, h1.x, h2.x, h3.x);
        half4 hi = half4(h0.y, h1.y, h2.y, h3.y);
        return tm_round_e4m3_4(lo + hi);
    }
}

static inline half4 tm_decode_pmcgx2(uint w0, uint w1) {
    uint2 w = uint2(w0, w1);
    uint2 x = ((w * TM_MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint2 y = ((w * TM_PMCG2) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return tm_round_e4m3_4(as_type<half4>(x) + as_type<half4>(y).yxwz);
}

// Crossed byte sums of two pmul1x pairs, in pair order.
static inline uint4 tm_pmul1x_sums(uint w0, uint w1) {
    uint2 w = uint2(w0, w1);
    uint2 x1 = w * TM_PMUL1X_1;
    uint2 x2 = w * TM_PMUL1X_2;
    uint2 lo = (x1 & 0x00FF00FFu) + ((x1 >> 8u) & 0x00FF00FFu);
    uint2 hi = (x2 & 0x00FF00FFu) + ((x2 >> 8u) & 0x00FF00FFu);
    uint2 s0 = (lo & 0xFFFFu) + (hi >> 16u);
    uint2 s1 = (lo >> 16u) + (hi & 0xFFFFu);
    return uint4(s0.x, s1.x, s0.y, s1.y);
}

// The same sums, one pair per word.
static inline uint2 tm_pmul1x_f16_sums(uint w0, uint w1) {
    uint2 w = uint2(w0, w1);
    uint2 a = w * TM_PMUL1X_1;
    uint2 b = w * TM_PMUL1X_2;
    uint2 sa = (a & 0x00FF00FFu) + ((a >> 8u) & 0x00FF00FFu);
    uint2 sb = (b & 0x00FF00FFu) + ((b >> 8u) & 0x00FF00FFu);
    ushort2 pa0 = as_type<ushort2>(sa.x), pb0 = as_type<ushort2>(sb.x);
    ushort2 pa1 = as_type<ushort2>(sa.y), pb1 = as_type<ushort2>(sb.y);
    return uint2(as_type<uint>(pa0 + pb0.yx), as_type<uint>(pa1 + pb1.yx));
}

// Subnormal halves holding raw sums in `2^-24` units.
static inline half4 tm_pmul1x_f16_raw2(uint w0, uint w1) {
    return as_type<half4>(tm_pmul1x_f16_sums(w0, w1));
}

// Exact `(sum - 510) / 512` via subnormal half sum.
static inline half4 tm_decode_pmul1x_f16_2(uint w0, uint w1) {
    uint2 w = uint2(w0, w1), a = w * TM_PMUL1X_1, b = w * TM_PMUL1X_2;
    a -= ((a >> 8u) & 0x00FF00FFu) * 255u; b -= ((b >> 8u) & 0x00FF00FFu) * 255u;
    return fma(as_type<half4>(a) + as_type<half4>(b).yxwz, half4(32768.0h), half4(-0.99609375h));
}

// Two pairs as int8 `(S - 510) / 4`, ties to zero.
static inline vec<int8_t, 4> tm_decode_pmul1x_i8_2(uint w0, uint w1) {
    return tm_sums_to_i8_4(tm_pmul1x_f16_sums(w0, w1));
}

static inline half4 tm_decode_pmul1x2(uint w0, uint w1, threadgroup const ushort *lut = nullptr) {
    uint4 s = tm_pmul1x_sums(w0, w1);
    return lut ? tm_mul1_lut4_tg(s, lut) : tm_mul1_lut4(s);
}

// Bits 3..35 of `e * C`. `e8` is `e >> 3`.
template <uint C>
static inline uint2 tm_mul_mid(uint2 e, uint2 e8) {
    static_assert((C & 7u) == 1u, "the low term is `e >> 3`");
    return e * (C >> 3u) + e8;
}

// The two hashes of one window, packed low then high.
static inline uint tm_q7x_pack(uint p, uint q) {
    return as_type<uint>(ushort2(as_type<ushort2>(p).y, as_type<ushort2>(q).y));
}

// Hash bits from 3 up for two 20-bit windows.
template <uint K4>
static inline uint4 tm_q7x_hashes(uint hi) {
    uint2 e = uint2(hi >> 12u, extract_bits(hi, 12u - K4, 20u));
    uint2 e8 = uint2(hi >> 15u, extract_bits(hi, 15u - K4, 17u));
    return uint4(tm_mul_mid<TM_PMUL1X_1>(e, e8), tm_mul_mid<TM_PMUL1X_2>(e, e8)).xzyw;
}

// Counts of two hashes as subnormal halves, in `2^-24` units.
static inline half4 tm_q7x_counts(uint2 h) {
    constexpr uint lo = 0x3Fu << 17u, up = 0x3Fu << 25u;
    return as_type<half4>(ushort4(popcount(uint4(h.x & lo, h.x & up, h.y & lo, h.y & up))));
}

// Two q7x quads: hash byte popcounts, minus 3.
template <uint K4>
static inline void tm_decode_q7x(uint hi, thread half4 &wa, thread half4 &wb) {
    uint2 e = uint2(hi >> 12u, extract_bits(hi, 12u - K4, 20u));
    uint2 e8 = uint2(hi >> 15u, extract_bits(hi, 15u - K4, 17u));
    uint2 p = tm_mul_mid<TM_PMUL1X_1>(e, e8), q = tm_mul_mid<TM_PMUL1X_2>(e, e8);
    uint2 r = uint2(tm_q7x_pack(p.x, q.x), tm_q7x_pack(p.y, q.y));
    // Adds align the bits. Shifts cost more.
    uint2 r2 = r + r, r4 = r2 + r2;
    uint2 s = (r & 0x48484848u) + (r2 & 0x48484848u) + (r4 & 0x48484848u);
    uint2 c = s + (s >> 3u);
    // Each half holds `128 + count`, the count at bit 3.
    uint2 lo = (c & 0x00380038u) | 0x58005800u;
    uint2 up = ((c >> 8u) & 0x00380038u) | 0x58005800u;
    wa = half4(as_type<half2>(lo.x), as_type<half2>(up.x)).xzyw - 131.0h;
    wb = half4(as_type<half2>(lo.y), as_type<half2>(up.y)).xzyw - 131.0h;
}

template <uint BOOK>
static inline auto tm_decode_pair2(uint w0, uint w1, threadgroup const ushort *lut = nullptr) {
    if constexpr (BOOK == TM_BOOK_PMUL1X) return tm_decode_pmul1x2(w0, w1, lut);
    else if constexpr (BOOK == TM_BOOK_PMUL1X_F16) return tm_decode_pmul1x_f16_2(w0, w1);
    else if constexpr (BOOK == TM_BOOK_PMUL1X_I8) return tm_decode_pmul1x_i8_2(w0, w1);
    else return tm_decode_pmcgx2(w0, w1);
}

struct TmWordMap {
    ushort i0;
    ushort i1;
    ushort i2;
    uint sh;
};

template <uint K2, uint BOOK>
static inline TmWordMap tm_word_map(uint lane) {
    constexpr uint words = tm_tile_words<K2, BOOK>();
    constexpr uint ring = 32u * words;
    uint b0 = (BOOK == TM_BOOK_Q7X) ? (K2 * (2u * lane + 1u) + ring - 20u) % ring
        : tm_is_pair(BOOK) ? (K2 * (4u * lane + 1u) + ring - 20u) % ring
                               : ((8u * lane + 1u) * (K2 >> 1u) + ring - 16u) % ring;
    uint i0 = b0 >> 5u;
    uint i1 = (i0 + 1u) % words;
    return {ushort(i0), ushort(i1), ushort((i1 + 1u) % words), b0 & 31u};
}

template <uint BITS, uint OFF>
static inline uint tm_extract(uint hi, uint lo) {
    constexpr uint mask = (1u << BITS) - 1u;
    if constexpr (OFF == 0u) {
        return hi >> (32u - BITS);
    } else if constexpr (OFF <= 32u - BITS) {
        return extract_bits(hi, 32u - BITS - OFF, BITS);
    } else if constexpr (OFF >= 32u) {
        return extract_bits(lo, 64u - BITS - OFF, BITS);
    } else {
        return ((hi << (OFF - (32u - BITS))) | (lo >> (64u - BITS - OFF))) & mask;
    }
}

// Decodes a tile from ring words at offset `sh`.
template <uint K2, uint BOOK, typename V>
static inline void tm_decode_words(
    uint w0, uint w1, uint sh, uint rsh, uint rsh3, thread V &wa, thread V &wb,
    threadgroup const ushort *lut = nullptr, uint w2 = 0u) {
    if constexpr (BOOK == TM_BOOK_Q7X) {
        tm_decode_q7x<K2>((sh == 0u) ? w0 : ((w0 << sh) | (w1 >> rsh)), wa, wb);
    } else if constexpr (tm_is_pair(BOOK)) {
        // Four 20-bit fields, `K2` bits apart.
        uint e0, e1, e2, e3;
        if constexpr (K2 == 8u) {
            e0 = ((w0 << 8u) | (w1 >> 24u)) & 0xFFFFFu;
            e1 = ((w0 << 16u) | (w1 >> 16u)) & 0xFFFFFu;
            e2 = extract_bits(w1, 8u, 20u);
            e3 = w1 & 0xFFFFFu;
        } else if constexpr (K2 == 6u) {
            // This book's offsets here are 2, 10, 18 or 26.
            uint hi = (w0 << sh) | (w1 >> rsh);
            e0 = hi >> 12u;
            e1 = extract_bits(hi, 6u, 20u);
            e2 = hi & 0xFFFFFu;
            e3 = insert_bits(extract_bits(w1, rsh3, 6u), hi, 6u, 14u);
        } else if constexpr (K2 == 4u) {
            uint hi = (sh == 0u) ? w0 : ((w0 << 16u) | (w1 >> 16u));
            e0 = hi >> 12u;
            e1 = extract_bits(hi, 8u, 20u);
            e2 = extract_bits(hi, 4u, 20u);
            e3 = hi & 0xFFFFFu;
        } else {
            uint hi = (w0 << sh) | (w1 >> rsh);
            uint lo = (K2 == 9u) ? ((w1 << sh) | (w2 >> rsh)) : (w1 << sh);
            e0 = tm_extract<20u, 0u>(hi, lo);
            e1 = tm_extract<20u, K2>(hi, lo);
            e2 = tm_extract<20u, 2u * K2>(hi, lo);
            e3 = tm_extract<20u, 3u * K2>(hi, lo);
        }
        wa = tm_decode_pair2<BOOK>(e0, e1, lut);
        wb = tm_decode_pair2<BOOK>(e2, e3, lut);
    } else if constexpr (K2 == 8u) {
        uint hi = (w0 << 20u) | (w1 >> 12u);
        wa = tm_decode_quad<BOOK>(
            hi >> 16u, extract_bits(hi, 12u, 16u), extract_bits(hi, 8u, 16u), w1 >> 16u, lut);
        wb = tm_decode_quad<BOOK>(
            extract_bits(w1, 12u, 16u), extract_bits(w1, 8u, 16u),
            extract_bits(w1, 4u, 16u), w1 & 0xFFFFu, lut);
    } else if constexpr (K2 == 12u) {
        // Odd lanes stay in (w0, w1), even lanes need w2.
        uint hi = (sh == 6u) ? ((w0 << 6u) | (w1 >> 26u)) : ((w0 << 22u) | (w1 >> 10u));
        uint lo = (sh == 6u) ? (w1 << 6u) : ((w1 << 22u) | (w2 >> 10u));
        wa = tm_decode_quad<BOOK>(tm_extract<16u, 0u>(hi, lo), tm_extract<16u, 6u>(hi, lo),
            tm_extract<16u, 12u>(hi, lo), tm_extract<16u, 18u>(hi, lo), lut);
        wb = tm_decode_quad<BOOK>(tm_extract<16u, 24u>(hi, lo), tm_extract<16u, 30u>(hi, lo),
            tm_extract<16u, 36u>(hi, lo), tm_extract<16u, 42u>(hi, lo), lut);
    } else {
        constexpr uint K = K2 >> 1u;
        uint hi = (K2 != 12u && sh == 0u) ? w0 : ((w0 << sh) | (w1 >> rsh));
        uint lo;
        if constexpr (K > 4u) lo = (K2 != 12u && sh == 0u) ? w1 : ((w1 << sh) | (w2 >> rsh));
        else lo = w1 << sh;
        wa = tm_decode_quad<BOOK>(
            tm_extract<16u, 0u>(hi, lo), tm_extract<16u, K>(hi, lo),
            tm_extract<16u, 2u * K>(hi, lo), tm_extract<16u, 3u * K>(hi, lo), lut);
        wb = tm_decode_quad<BOOK>(
            tm_extract<16u, 4u * K>(hi, lo), tm_extract<16u, 5u * K>(hi, lo),
            tm_extract<16u, 6u * K>(hi, lo), tm_extract<16u, 7u * K>(hi, lo), lut);
    }
}

// Decodes one SIMD-held tile word.
template <uint K2, uint BOOK, typename V>
static inline void tm_decode_tile(
    uint raw, TmWordMap wm, thread V &wa, thread V &wb,
    const threadgroup ushort *lut = nullptr) {
    uint w0 = (K2 == 8u && BOOK != TM_BOOK_Q7X)
        ? simd_shuffle_rotate_up(raw, 1u)
        : simd_shuffle(raw, wm.i0);
    uint w1 = (K2 == 8u) ? raw : simd_shuffle(raw, wm.i1);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    tm_decode_words<K2, BOOK>(w0, w1, sh, 32u - sh, 26u - sh, wa, wb, lut);
}

// Loads direct L1 bit window for PMCGX K2=4 or K2=6.
template <uint K2>
static inline void tm_load_pmcgx_hilo(
    device const uchar *tp, TmWordMap wm, uint rsh, uint lswap, uint pswap,
    thread uint &hi, thread uint &lo) {
    if constexpr (K2 == 4u) {
        device const ushort *t16 = (device const ushort *)tp;
        hi = (uint(t16[pswap]) << 16u) | uint(t16[lswap]);
        lo = 0u;
    } else {
        device const uint *t32 = (device const uint *)tp;
        uint w0 = t32[wm.i0], w1 = t32[wm.i1];
        hi = (w0 << wm.sh) | (w1 >> rsh);
        lo = extract_bits(w1, 26u - wm.sh, 6u);
    }
}

// Extracts raw subnormal sums for one `pmul1x_f16` tile.
template <uint K2>
static inline void tm_pmul1x_f16_tile_raw(
    device const uchar *tp, uint raw, TmWordMap wm, uint rsh, uint lswap, uint pswap,
    thread half4 &wa, thread half4 &wb) {
    uint e0, e1, e2, e3;
    if constexpr (K2 == 8u) {
        uint w0 = simd_shuffle_rotate_up(raw, 1u);
        e0 = ((w0 << 8u) | (raw >> 24u)) & 0xFFFFFu;
        e1 = ((w0 << 16u) | (raw >> 16u)) & 0xFFFFFu;
        e2 = extract_bits(raw, 8u, 20u);
        e3 = raw & 0xFFFFFu;
    } else if constexpr (K2 == 4u || K2 == 6u) {
        uint hi, lo;
        tm_load_pmcgx_hilo<K2>(tp, wm, rsh, lswap, pswap, hi, lo);
        if constexpr (K2 == 4u) {
            e0 = hi >> 12u; e1 = extract_bits(hi, 8u, 20u);
            e2 = extract_bits(hi, 4u, 20u); e3 = hi & 0xFFFFFu;
        } else {
            e0 = hi >> 12u; e1 = extract_bits(hi, 6u, 20u);
            e2 = hi & 0xFFFFFu; e3 = insert_bits(lo, hi, 6u, 14u);
        }
    } else {
        device const uint *t32 = (device const uint *)tp;
        uint w0 = t32[wm.i0], w1 = t32[wm.i1];
        uint w2 = (K2 > 8u) ? t32[wm.i2] : 0u;
        uint hi = (w0 << wm.sh) | (w1 >> rsh);
        uint lo = (K2 == 9u) ? ((w1 << wm.sh) | (w2 >> rsh)) : (w1 << wm.sh);
        e0 = tm_extract<20u, 0u>(hi, lo); e1 = tm_extract<20u, K2>(hi, lo);
        e2 = tm_extract<20u, 2u * K2>(hi, lo); e3 = tm_extract<20u, 3u * K2>(hi, lo);
    }
    wa = tm_pmul1x_f16_raw2(e0, e1);
    wb = tm_pmul1x_f16_raw2(e2, e3);
}

// Decodes two pair-book quads from direct L1 bit window.
template <uint K2, uint BOOK>
static inline void tm_decode_pmcgx_hilo(uint hi, uint lo, thread half4 &wa, thread half4 &wb) {
    if constexpr (K2 == 4u) {
        wa = tm_decode_pair2<BOOK>(hi >> 12u, extract_bits(hi, 8u, 20u));
        wb = tm_decode_pair2<BOOK>(extract_bits(hi, 4u, 20u), hi & 0xFFFFFu);
    } else {
        wa = tm_decode_pair2<BOOK>(hi >> 12u, extract_bits(hi, 6u, 20u));
        wb = tm_decode_pair2<BOOK>(hi & 0xFFFFFu, insert_bits(lo, hi, 6u, 14u));
    }
}

// Direct L1 tile decoder without simd_shuffle.
template <uint K2, uint BOOK>
static inline void tm_decode_tile_direct(
    device const uchar *tp, TmWordMap wm, uint rsh, uint lswap, uint pswap,
    thread half4 &wa, thread half4 &wb, threadgroup const ushort *lut = nullptr) {
    if constexpr (tm_is_pair(BOOK) && (K2 == 4u || K2 == 6u)) {
        uint hi, lo;
        tm_load_pmcgx_hilo<K2>(tp, wm, rsh, lswap, pswap, hi, lo);
        tm_decode_pmcgx_hilo<K2, BOOK>(hi, lo, wa, wb);
    } else {
        device const uint *t32 = (device const uint *)tp;
        uint sh = (K2 == 8u) ? 20u : wm.sh;
        uint w2 = 0u;
        if constexpr (K2 > 8u) w2 = (K2 == 12u && sh == 6u) ? 0u : t32[wm.i2];
        tm_decode_words<K2, BOOK>(t32[wm.i0], t32[wm.i1], sh, 32u - sh, 26u - sh, wa, wb, lut, w2);
    }
}
