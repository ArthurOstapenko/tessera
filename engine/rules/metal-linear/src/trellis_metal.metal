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
constant uint TM_MAX_GROUP_EXPERTS = 1024u;

enum TmBook : uint {
    TM_BOOK_MCG = 0u,
    TM_BOOK_MUL1 = 1u,
    TM_BOOK_PMCGX = 2u,
    TM_BOOK_PMUL1X_F16 = 3u,
    TM_BOOK_PMUL1X = 4u,
};

static inline constexpr bool tm_is_pair(uint book) {
    return book == TM_BOOK_PMCGX || book == TM_BOOK_PMUL1X_F16 || book == TM_BOOK_PMUL1X;
}

// The accumulator factor: pmul1x-f16 is `128 * half(0x1EEE)`.
template <uint BOOK>
static inline constexpr float tm_book_scale() {
    return BOOK == TM_BOOK_PMUL1X_F16 ? 0.8662109375f : 1.0f;
}

// Rounds four half values (|v| < 448) to E4M3.
static inline half4 tm_round_e4m3_4(half4 v) {
    uint2 m_bits = (as_type<uint2>(v) & 0x7C007C00u) + 0x1E001E00u;
    half4 m = max(as_type<half4>(m_bits), half4(3.0h));
    return (v + m) - m;
}

// Register 128-point Walsh-Hadamard transform across one SIMD group.
static inline void tm_wht128(thread float v[4], uint lane, float scale) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    for (uint mask = 1u; mask < 32u; mask <<= 1u) {
        float sign = (lane & mask) ? -1.0f : 1.0f;
        for (uint i = 0u; i < 4u; i++) {
            float peer = simd_shuffle_xor(v[i], ushort(mask));
            v[i] = peer + sign * v[i];
        }
    }
    for (uint i = 0u; i < 4u; i++) v[i] *= scale;
}

// Precomputed E4M3 half weights for mul1 byte sums.
constant ushort TM_MUL1_LUT[1024] = {
    0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,
    0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,
    0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,
    0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,
    0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD00u,0xBD00u,0xBD00u,
    0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBB80u,0xBB80u,0xBB80u,0xBB80u,0xBB80u,0xBB80u,0xBB80u,0xBB80u,0xBB80u,0xBB00u,0xBB00u,0xBB00u,0xBB00u,0xBB00u,0xBB00u,0xBB00u,
    0xBB00u,0xBB00u,0xBA80u,0xBA80u,0xBA80u,0xBA80u,0xBA80u,0xBA80u,0xBA80u,0xBA80u,0xBA80u,0xBA00u,0xBA00u,0xBA00u,0xBA00u,0xBA00u,0xBA00u,0xBA00u,0xBA00u,0xBA00u,0xBA00u,0xB980u,0xB980u,0xB980u,0xB980u,0xB980u,0xB980u,0xB980u,0xB980u,0xB980u,0xB900u,0xB900u,0xB900u,0xB900u,0xB900u,0xB900u,0xB900u,0xB900u,0xB900u,0xB880u,0xB880u,0xB880u,0xB880u,0xB880u,0xB880u,0xB880u,0xB880u,0xB880u,0xB800u,0xB800u,0xB800u,0xB800u,0xB800u,0xB800u,0xB800u,0xB780u,0xB780u,0xB780u,0xB780u,0xB780u,0xB700u,0xB700u,0xB700u,0xB700u,
    0xB680u,0xB680u,0xB680u,0xB680u,0xB680u,0xB600u,0xB600u,0xB600u,0xB600u,0xB600u,0xB580u,0xB580u,0xB580u,0xB580u,0xB500u,0xB500u,0xB500u,0xB500u,0xB500u,0xB480u,0xB480u,0xB480u,0xB480u,0xB400u,0xB400u,0xB400u,0xB400u,0xB380u,0xB380u,0xB300u,0xB300u,0xB300u,0xB280u,0xB280u,0xB200u,0xB200u,0xB180u,0xB180u,0xB180u,0xB100u,0xB100u,0xB080u,0xB080u,0xB000u,0xB000u,0xAF80u,0xAF00u,0xAE80u,0xAE00u,0xAD80u,0xAD80u,0xAD00u,0xAC80u,0xAC00u,0xAB00u,0xAA80u,0xA980u,0xA880u,0xA780u,0xA580u,0xA400u,0xA000u,0x9800u,0x1E00u,
    0x2200u,0x2480u,0x2680u,0x2800u,0x2900u,0x2A00u,0x2A80u,0x2B80u,0x2C00u,0x2C80u,0x2D00u,0x2D80u,0x2E00u,0x2E80u,0x2F00u,0x2F00u,0x2F80u,0x3000u,0x3080u,0x3080u,0x3080u,0x3100u,0x3100u,0x3180u,0x3180u,0x3200u,0x3200u,0x3200u,0x3280u,0x3280u,0x3300u,0x3300u,0x3380u,0x3380u,0x3380u,0x3400u,0x3400u,0x3400u,0x3480u,0x3480u,0x3480u,0x3480u,0x3480u,0x3500u,0x3500u,0x3500u,0x3500u,0x3580u,0x3580u,0x3580u,0x3580u,0x3580u,0x3600u,0x3600u,0x3600u,0x3600u,0x3600u,0x3680u,0x3680u,0x3680u,0x3680u,0x3700u,0x3700u,0x3700u,
    0x3700u,0x3700u,0x3780u,0x3780u,0x3780u,0x3780u,0x3800u,0x3800u,0x3800u,0x3800u,0x3800u,0x3800u,0x3800u,0x3880u,0x3880u,0x3880u,0x3880u,0x3880u,0x3880u,0x3880u,0x3880u,0x3880u,0x3900u,0x3900u,0x3900u,0x3900u,0x3900u,0x3900u,0x3900u,0x3900u,0x3900u,0x3900u,0x3980u,0x3980u,0x3980u,0x3980u,0x3980u,0x3980u,0x3980u,0x3980u,0x3980u,0x3A00u,0x3A00u,0x3A00u,0x3A00u,0x3A00u,0x3A00u,0x3A00u,0x3A00u,0x3A00u,0x3A80u,0x3A80u,0x3A80u,0x3A80u,0x3A80u,0x3A80u,0x3A80u,0x3A80u,0x3A80u,0x3B00u,0x3B00u,0x3B00u,0x3B00u,0x3B00u,
    0x3B00u,0x3B00u,0x3B00u,0x3B00u,0x3B00u,0x3B80u,0x3B80u,0x3B80u,0x3B80u,0x3B80u,0x3B80u,0x3B80u,0x3B80u,0x3B80u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,
    0x3D00u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,
    0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,
    0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,
    0x4100u,0x4100u,0x4100u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,
    0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,
};

// Looks up four mul1 E4M3 codebook weights by byte sum.
static inline half4 tm_mul1_lut4(uint4 s) {
    return half4(
        as_type<half>(TM_MUL1_LUT[s.x]),
        as_type<half>(TM_MUL1_LUT[s.y]),
        as_type<half>(TM_MUL1_LUT[s.z]),
        as_type<half>(TM_MUL1_LUT[s.w]));
}

static inline half4 tm_mul1_lut4_tg(uint4 s, threadgroup const ushort *lut) {
    return half4(
        as_type<half>(lut[s.x]),
        as_type<half>(lut[s.y]),
        as_type<half>(lut[s.z]),
        as_type<half>(lut[s.w]));
}

template <uint BOOK>
static inline half4 tm_decode_quad(
    uint a, uint b, uint c, uint d, threadgroup const ushort *lut = nullptr) {
    if constexpr (BOOK == TM_BOOK_MUL1) {
        uint4 z = uint4(a, b, c, d) * TM_MUL1;
        uint4 t = (z & 0x00FF00FFu) + ((z >> 8u) & 0x00FF00FFu);
        uint4 s = (t & 0xFFFFu) + (t >> 16u);
        return lut ? tm_mul1_lut4_tg(s, lut) : tm_mul1_lut4(s);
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

// Two pmul1x-f16 pairs as `(sum - 510) / 128`, exact in half.
static inline half4 tm_decode_pmul1x_f16_2(uint w0, uint w1) {
    return (half4(tm_pmul1x_sums(w0, w1)) - 510.0h) * 0.0078125h;
}

static inline half4 tm_decode_pmul1x2(uint w0, uint w1) {
    return tm_mul1_lut4(tm_pmul1x_sums(w0, w1));
}

template <uint BOOK>
static inline half4 tm_decode_pair2(uint w0, uint w1) {
    if constexpr (BOOK == TM_BOOK_PMUL1X) return tm_decode_pmul1x2(w0, w1);
    if constexpr (BOOK == TM_BOOK_PMUL1X_F16) return tm_decode_pmul1x_f16_2(w0, w1);
    return tm_decode_pmcgx2(w0, w1);
}

struct TmWordMap {
    ushort i0;
    ushort i1;
    uint sh;
};

template <uint K, uint BOOK>
static inline TmWordMap tm_word_map(uint lane) {
    constexpr uint ring = 256u * K;
    constexpr uint words = 8u * K;
    uint b0 = tm_is_pair(BOOK) ? (2u * K * (4u * lane + 1u) + ring - 20u) % ring
                               : ((8u * lane + 1u) * K + ring - 16u) % ring;
    uint i0 = b0 >> 5u;
    return {ushort(i0), ushort((i0 + 1u) % words), b0 & 31u};
}

template <uint BITS, uint OFF>
static inline uint tm_extract(uint hi, uint lo) {
    constexpr uint mask = (1u << BITS) - 1u;
    if constexpr (OFF == 0u) {
        return hi >> (32u - BITS);
    } else if constexpr (OFF <= 32u - BITS) {
        return extract_bits(hi, 32u - BITS - OFF, BITS);
    } else {
        return ((hi << (OFF - (32u - BITS))) | (lo >> (64u - BITS - OFF))) & mask;
    }
}

// Decodes a tile from two ring words at offset `sh`.
template <uint K, uint BOOK>
static inline void tm_decode_words(
    uint w0, uint w1, uint sh, uint rsh, uint rsh3, thread half4 &wa, thread half4 &wb,
    threadgroup const ushort *lut = nullptr) {
    if constexpr (tm_is_pair(BOOK)) {
        // Four 20-bit fields, `2 * K` bits apart.
        uint e0, e1, e2, e3;
        if constexpr (K == 4u) {
            e0 = ((w0 << 8u) | (w1 >> 24u)) & 0xFFFFFu;
            e1 = ((w0 << 16u) | (w1 >> 16u)) & 0xFFFFFu;
            e2 = extract_bits(w1, 8u, 20u);
            e3 = w1 & 0xFFFFFu;
        } else if constexpr (K == 3u) {
            // This book's offsets here are 2, 10, 18 or 26.
            uint hi = (w0 << sh) | (w1 >> rsh);
            e0 = hi >> 12u;
            e1 = extract_bits(hi, 6u, 20u);
            e2 = hi & 0xFFFFFu;
            e3 = ((hi << 6u) & 0xFFFFFu) | ((w1 >> rsh3) & 0x3Fu);
        } else {
            uint hi = (sh == 0u) ? w0 : ((w0 << 16u) | (w1 >> 16u));
            e0 = hi >> 12u;
            e1 = extract_bits(hi, 8u, 20u);
            e2 = extract_bits(hi, 4u, 20u);
            e3 = hi & 0xFFFFFu;
        }
        wa = tm_decode_pair2<BOOK>(e0, e1);
        wb = tm_decode_pair2<BOOK>(e2, e3);
    } else if constexpr (K == 4u) {
        uint hi = (w0 << 20u) | (w1 >> 12u);
        wa = tm_decode_quad<BOOK>(
            hi >> 16u, extract_bits(hi, 12u, 16u), extract_bits(hi, 8u, 16u), w1 >> 16u, lut);
        wb = tm_decode_quad<BOOK>(
            extract_bits(w1, 12u, 16u), extract_bits(w1, 8u, 16u),
            extract_bits(w1, 4u, 16u), w1 & 0xFFFFu, lut);
    } else {
        uint hi = (sh == 0u) ? w0 : ((w0 << sh) | (w1 >> rsh));
        uint lo = w1 << sh;
        wa = tm_decode_quad<BOOK>(
            tm_extract<16u, 0u>(hi, lo), tm_extract<16u, K>(hi, lo),
            tm_extract<16u, 2u * K>(hi, lo), tm_extract<16u, 3u * K>(hi, lo), lut);
        wb = tm_decode_quad<BOOK>(
            tm_extract<16u, 4u * K>(hi, lo), tm_extract<16u, 5u * K>(hi, lo),
            tm_extract<16u, 6u * K>(hi, lo), tm_extract<16u, 7u * K>(hi, lo), lut);
    }
}

// Decodes one SIMD-held tile word.
template <uint K, uint BOOK>
static inline void tm_decode_tile(
    uint raw, TmWordMap wm, thread half4 &wa, thread half4 &wb,
    const threadgroup ushort *lut = nullptr) {
    uint w0 = simd_shuffle(raw, wm.i0);
    uint w1 = (K == 4u) ? raw : simd_shuffle(raw, wm.i1);
    uint sh = (K == 4u) ? 20u : wm.sh;
    tm_decode_words<K, BOOK>(w0, w1, sh, 32u - sh, 26u - sh, wa, wb, lut);
}

// Loads direct L1 bit window for PMCGX K=2 or K=3.
template <uint K>
static inline void tm_load_pmcgx_hilo(
    device const uchar *tp, TmWordMap wm, uint rsh, uint lswap, uint pswap,
    thread uint &hi, thread uint &lo) {
    if constexpr (K == 2u) {
        device const ushort *t16 = (device const ushort *)tp;
        hi = (uint(t16[pswap]) << 16u) | uint(t16[lswap]);
        lo = 0u;
    } else {
        device const uint *t32 = (device const uint *)tp;
        uint w0 = t32[wm.i0], w1 = t32[wm.i1];
        hi = (w0 << wm.sh) | (w1 >> rsh);
        lo = w1 << wm.sh;
    }
}

// Decodes two pair-book quads from direct L1 bit window.
template <uint K, uint BOOK>
static inline void tm_decode_pmcgx_hilo(uint hi, uint lo, thread half4 &wa, thread half4 &wb) {
    if constexpr (K == 2u) {
        wa = tm_decode_pair2<BOOK>(hi >> 12u, extract_bits(hi, 8u, 20u));
        wb = tm_decode_pair2<BOOK>(extract_bits(hi, 4u, 20u), hi & 0xFFFFFu);
    } else {
        wa = tm_decode_pair2<BOOK>(hi >> 12u, extract_bits(hi, 6u, 20u));
        wb = tm_decode_pair2<BOOK>(hi & 0xFFFFFu, ((hi << 6u) | (lo >> 26u)) & 0xFFFFFu);
    }
}

// Direct L1 tile decoder without simd_shuffle.
template <uint K, uint BOOK>
static inline void tm_decode_tile_direct(
    device const uchar *tp, TmWordMap wm, uint rsh, uint lswap, uint pswap,
    thread half4 &wa, thread half4 &wb, threadgroup const ushort *lut = nullptr) {
    if constexpr (tm_is_pair(BOOK) && (K == 2u || K == 3u)) {
        uint hi, lo;
        tm_load_pmcgx_hilo<K>(tp, wm, rsh, lswap, pswap, hi, lo);
        tm_decode_pmcgx_hilo<K, BOOK>(hi, lo, wa, wb);
    } else {
        device const uint *t32 = (device const uint *)tp;
        uint sh = (K == 4u) ? 20u : wm.sh;
        tm_decode_words<K, BOOK>(t32[wm.i0], t32[wm.i1], sh, 32u - sh, 26u - sh, wa, wb, lut);
    }
}

// Weight blocks split `p` of `ks` reads for output `ob`.
struct TmWalk {
    uint blocks;
    uint first;
    ulong stride;
    device const uchar *at;
};

template <uint K>
static inline TmWalk tm_walk(device const uchar *w, uint n, uint k, uint ks, uint ob, uint p) {
    uint total = k >> 7u;
    uint base_b = total / ks;
    uint rem_b = total % ks;
    uint blocks = base_b + (p < rem_b ? 1u : 0u);
    uint first = p * base_b + min(p, rem_b);
    uint side = *(device const uint *)(w + 8u);
    bool input_side = (side & TM_SIDE_MASK) == TM_INPUT_SIDE;
    device const uchar *base =
        (side & TM_PAGED) ? (w + *(device const ulong *)(w + TM_TABLE)) : (w + TM_HEAD);
    ulong local = input_side ? (ulong(first) * (n >> 1u) + ulong(ob) * 64u)
                             : (ulong(ob) * (k >> 1u) + ulong(first) * 64u);
    ulong stride = (input_side ? ulong(n >> 1u) : 64ull) * ulong(32u * K);
    return {blocks, first, stride, base + local * (32u * K)};
}

// Scales four inputs by `sc`, then rotates by Hadamard.
static inline float4 tm_turn_in(float4 x, float4 sc, uint lane) {
    float v[4] = {x.x * sc.x, x.y * sc.y, x.z * sc.z, x.w * sc.w};
    tm_wht128(v, lane, TM_INV_SQRT128);
    return float4(v[0], v[1], v[2], v[3]);
}

// Rotates four outputs by Hadamard, then scales by `sc`.
static inline float4 tm_turn_out(float4 y, float4 sc, uint lane) {
    float v[4] = {y.x, y.y, y.z, y.w};
    tm_wht128(v, lane, TM_INV_SQRT128);
    return float4(v[0] * sc.x, v[1] * sc.y, v[2] * sc.z, v[3] * sc.w);
}

static inline void tm_put4(threadgroup float *dst, float4 v) {
    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
}
static inline void tm_put4(threadgroup half *dst, float4 v) {
    half4 h = half4(v);
    dst[0] = h.x; dst[1] = h.y; dst[2] = h.z; dst[3] = h.w;
}

static inline float4 tm_get4(threadgroup const float *src) {
    return float4(src[0], src[1], src[2], src[3]);
}

static inline void tm_put_swiz(threadgroup half *dst, half4 v) {
    dst[0] = v.x; dst[1] = v.y; dst[4] = v.z; dst[5] = v.w;
}

// Stages four input blocks per barrier, then streams their tiles.
template <uint K, uint BOOK>
static inline void tm_dec1_run(
    device const float *x, device const float *scale, bool turned, TmWalk walk, TmWordMap wm,
    uint simd, uint lane, threadgroup half xs[4][128], thread float &acc0, thread float &acc1) {
    constexpr uint tw = 8u * K;
    uint rr = lane & 3u, put = ((lane >> 2u) << 4u) + ((lane & 1u) << 3u) + (lane & 2u);
    uint sh = (K == 4u) ? 20u : wm.sh, rsh = 32u - sh, rsh3 = 26u - sh;
    uint i0 = wm.i0, i1 = wm.i1;
    device const uchar *gb = walk.at;
    for (uint c0 = 0u; c0 < walk.blocks; c0 += 4u) {
        uint nb = min(4u, walk.blocks - c0);
        if (c0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd < nb) {
            uint col = ((c0 + simd) << 7u) + (lane << 2u);
            float4 v = *(device const float4 *)(x + col);
            if (turned) v = tm_turn_in(v, *(device const float4 *)(scale + col), lane);
            tm_put_swiz(&xs[simd][put], half4(v));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0u; b < nb; b++) {
            half2 h0 = half2(0.0h), h1 = half2(0.0h);
            device const uint *tiles = (device const uint *)gb;
            uint ra[8], rb[8];
            #pragma unroll
            for (uint u = 0u; u < 8u; u++) {
                uint at = (u * 8u + simd) * tw;
                if constexpr (K == 4u) ra[u] = tiles[at + lane];
                else { ra[u] = tiles[at + i0]; rb[u] = tiles[at + i1]; }
            }
            #pragma unroll
            for (uint u = 0u; u < 8u; u++) {
                half4 wa, wb;
                if constexpr (K == 4u) tm_decode_tile<4u, BOOK>(ra[u], wm, wa, wb);
                else tm_decode_words<K, BOOK>(ra[u], rb[u], sh, rsh, rsh3, wa, wb);
                half4 xv = *(threadgroup const half4 *)(&xs[b][u * 16u + (rr << 2u)]);
                h0 = fma(xv.xy, wa.xy, fma(xv.zw, wa.zw, h0));
                h1 = fma(xv.xy, wb.xy, fma(xv.zw, wb.zw, h1));
            }
            acc0 += float(h0.x) + float(h0.y);
            acc1 += float(h1.x) + float(h1.y);
            gb += walk.stride;
        }
    }
}

// Stages input block `b` for every `step`-th row.
template <uint TM, bool INDEXED, typename E, uint XS_S>
static inline void tm_pf_stage(
    device const float *x,
    device const float *su,
    uint k,
    uint b,
    uint r0,
    uint nr,
    uint repeat,
    bool turned,
    uint simd,
    uint step,
    uint lane,
    threadgroup E xs[TM * 8u][XS_S],
    threadgroup const uint *row_ids) {
    uint col = (b << 7u) + (lane << 2u);
    float4 sc = turned ? *(device const float4 *)(su + col) : float4(1.0f);
    for (uint r = simd; r < TM * 8u; r += step) {
        float4 v = float4(0.0f);
        if (r < nr) {
            uint xr = INDEXED ? (row_ids[r] / repeat) : (r0 + r);
            v = *(device const float4 *)(x + ulong(xr) * k + col);
            if (turned) v = tm_turn_in(v, sc, lane);
        }
        tm_put4(&xs[r][lane << 2u], v);
    }
}

// Accumulates a tile into `acc` via 8x8 MMA.
template <uint K, uint BOOK, uint TM, bool INDEXED, typename E, uint XS_S, uint WS_S>
static inline void tm_pf_accum(
    device const float *x,
    device const float *su,
    TmWalk walk,
    TmWordMap wm,
    uint k,
    uint r0,
    uint nr,
    uint repeat,
    bool turned,
    uint simd,
    uint lane,
    uint wr0,
    threadgroup E *wown,
    threadgroup E xs[TM * 8u][XS_S],
    threadgroup const uint *row_ids,
    thread simdgroup_float8x8 acc[TM][2]) {
    constexpr uint tw = 8u * K;
    uint wr1 = wr0 + WS_S;
    uint wr8 = wr0 + 8u * WS_S;
    uint wr9 = wr8 + WS_S;

    for (uint tm = 0u; tm < TM; tm++) {
        acc[tm][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[tm][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    device const uchar *gb = walk.at;
    for (uint b = 0u; b < walk.blocks; b++) {
        if (b > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        tm_pf_stage<TM, INDEXED, E, XS_S>(
            x, su, k, b, r0, nr, repeat, turned, simd, 8u, lane, xs, row_ids);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const uint *tiles = (device const uint *)gb;
        uint raw = (K == 4u || lane < tw) ? tiles[simd * tw + lane] : 0u;
        for (uint u = 0u; u < 8u; u++) {
            uint next = (u + 1u < 8u && (K == 4u || lane < tw))
                            ? tiles[((u + 1u) * 8u + simd) * tw + lane]
                            : 0u;
            half4 wa, wb;
            tm_decode_tile<K, BOOK>(raw, wm, wa, wb);
            raw = next;
            wown[wr0] = E(wa.x);
            wown[wr1] = E(wa.y);
            wown[wr8] = E(wa.z);
            wown[wr9] = E(wa.w);
            wown[wr0 + 8u] = E(wb.x);
            wown[wr1 + 8u] = E(wb.y);
            wown[wr8 + 8u] = E(wb.z);
            wown[wr9 + 8u] = E(wb.w);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k8 = 0u; k8 < 16u; k8 += 8u) {
                simdgroup_matrix<E, 8, 8> tb0, tb1;
                simdgroup_load(tb0, wown + k8 * WS_S, WS_S);
                simdgroup_load(tb1, wown + k8 * WS_S + 8u, WS_S);
                for (uint tm = 0u; tm < TM; tm++) {
                    simdgroup_matrix<E, 8, 8> ta;
                    simdgroup_load(ta, &xs[tm * 8u][u * 16u + k8], XS_S);
                    simdgroup_multiply_accumulate(acc[tm][0], ta, tb0, acc[tm][0]);
                    simdgroup_multiply_accumulate(acc[tm][1], ta, tb1, acc[tm][1]);
                }
            }
        }
        gb += walk.stride;
    }
}

// Accumulates contiguous or indexed rows via 8x8 MMA.
template <uint K, uint BOOK, uint TM, bool INDEXED>
static inline void tm_pf_tile(
    device const float *x,
    device const float *su,
    TmWalk walk,
    TmWordMap wm,
    uint k,
    uint r0,
    uint nr,
    uint repeat,
    bool turned,
    uint simd,
    uint lane,
    uint wr0,
    threadgroup float *wown,
    threadgroup float xs[TM * 8u][TM_XS_STRIDE],
    threadgroup const uint *row_ids) {
    simdgroup_float8x8 acc[TM][2];
    tm_pf_accum<K, BOOK, TM, INDEXED, float, TM_XS_STRIDE, TM_WS_STRIDE>(
        x, su, walk, wm, k, r0, nr, repeat, turned, simd, lane, wr0, wown, xs, row_ids, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint tm = 0u; tm < TM; tm++) {
        simdgroup_store(acc[tm][0], &xs[tm * 8u][simd * 16u], TM_XS_STRIDE);
        simdgroup_store(acc[tm][1], &xs[tm * 8u][simd * 16u + 8u], TM_XS_STRIDE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Hoisted half4 input transform for prefill.
kernel void tm_turn_in_pf(
    device const float *x [[buffer(0)]],
    device const float *suh [[buffer(1)]],
    device half4 *out [[buffer(2)]],
    constant uint &m [[buffer(3)]],
    constant uint &k [[buffer(4)]],
    constant uint &turned [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint row = tg.y * 8u + simd;
    uint blk = tg.x;
    if (blk >= (k >> 7u)) return;
    uint col = (blk << 7u) + (lane << 2u);
    if (row >= m) {
        if (turned & 2u) out[(ulong(row) * k + col) >> 2u] = half4(0.0h);
        return;
    }
    float4 xv = *(device const float4 *)(x + ulong(row) * k + col);
    if (turned & 1u) xv = tm_turn_in(xv, *(device const float4 *)(suh + col), lane);
    out[(ulong(row) * k + col) >> 2u] = half4(xv);
}

// Pre-swizzled half4 input transform for M <= 8 decode.
kernel void tm_turn_in_swiz(
    device const float *x [[buffer(0)]],
    device const float *suh [[buffer(1)]],
    device half4 *out [[buffer(2)]],
    constant uint &m [[buffer(3)]],
    constant uint &k [[buffer(4)]],
    constant uint &turned [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint row = tg.y * 8u + simd;
    uint blk = tg.x;
    if (row >= m || blk >= (k >> 7u)) return;
    uint col = (blk << 7u) + (lane << 2u);
    float4 xv = *(device const float4 *)(x + ulong(row) * k + col);
    if (turned) xv = tm_turn_in(xv, *(device const float4 *)(suh + col), lane);
    half2 a0 = half2(half(xv.x), half(xv.y));
    half2 a1 = half2(half(xv.z), half(xv.w));
    half2 b0 = as_type<half2>(simd_shuffle_xor(as_type<uint>(a0), ushort(2u)));
    half2 b1 = as_type<half2>(simd_shuffle_xor(as_type<uint>(a1), ushort(2u)));
    uint wu = lane >> 2u;
    uint whi = (lane >> 1u) & 1u;
    uint rr = ((lane & 1u) << 1u) | whi;
    half4 packed = whi ? half4(b1, a1) : half4(a0, b0);
    out[ulong(blk * m + row) * 32u + (wu << 2u) + rr] = packed;
}

// Accumulates one tile into half2 decode accumulators.
template <uint M>
static inline void tm_dec_fma(
    device const half4 *xb, uint u, half4 wa, half4 wb,
    thread half2 h0[M], thread half2 h1[M]) {
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        half4 xv = xb[r * 32u + (u << 2u)];
        h0[r] = fma(xv.xy, wa.xy, fma(xv.zw, wa.zw, h0[r]));
        h1[r] = fma(xv.xy, wb.xy, fma(xv.zw, wb.zw, h1[r]));
    }
}

// Barrier-free low-register decode for M in 1..=8.
template <uint K, uint BOOK, uint M>
static inline void tm_decM_swiz_body(
    device const half4 *xh4, device const uchar *w, device const float *svh, device float *out,
    uint n, uint k, uint ks, uint turned, uint tg_x, uint tid,
    threadgroup float os[M < 4u ? M : 4u][128],
    threadgroup ushort *mul1_lut = nullptr) {
    constexpr uint tb = 32u * K;
    uint nblk = n >> 7u, ob = tg_x % nblk, p = tg_x / nblk;
    if (ob >= nblk || p >= ks) return;
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = tm_walk<K>(w, n, k, ks, ob, p);
    bool turn_out = (turned & 2u) != 0u, scale_out = (turned & 4u) != 0u;
    device const uchar *gb = walk.at;
    TmWordMap wm = tm_word_map<K, BOOK>(lane);
    uint rsh = 32u - wm.sh, lswap = lane ^ 1u, pswap = ((lane + 31u) & 31u) ^ 1u;
    if constexpr (BOOK == TM_BOOK_MUL1 && M == 8u) {
        if (mul1_lut) {
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) mul1_lut[tid * 4u + j] = TM_MUL1_LUT[tid * 4u + j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float acc0[M], acc1[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

    for (uint b = 0u; b < walk.blocks; b++) {
        half2 h0[M], h1[M];
        #pragma unroll
        for (uint r = 0u; r < M; r++) { h0[r] = half2(0.0h); h1[r] = half2(0.0h); }
        device const half4 *xb = xh4 + ulong((walk.first + b) * M) * 32u + rr;
        if constexpr (tm_is_pair(BOOK) && (K == 2u || K == 3u) && M <= 2u) {
            #pragma unroll
            for (uint u = 0u; u < 8u; u++) {
                uint hi, lo;
                tm_load_pmcgx_hilo<K>(gb + (u * 8u + simd) * tb, wm, rsh, lswap, pswap, hi, lo);
                half4 wa, wb;
                tm_decode_pmcgx_hilo<K, BOOK>(hi, lo, wa, wb);
                tm_dec_fma<M>(xb, u, wa, wb, h0, h1);
            }
        } else if constexpr (tm_is_pair(BOOK) && K == 2u && M == 3u) {
            #pragma unroll(4)
            for (uint u = 0u; u < 8u; u++) {
                uint hi, lo;
                tm_load_pmcgx_hilo<2u>(gb + (u * 8u + simd) * tb, wm, rsh, lswap, pswap, hi, lo);
                half4 wa, wb;
                tm_decode_pmcgx_hilo<2u, BOOK>(hi, lo, wa, wb);
                tm_dec_fma<3u>(xb, u, wa, wb, h0, h1);
            }
        } else if constexpr (K == 4u) {
            device const uint *tiles = (device const uint *)gb;
            constexpr uint CHUNK = (M <= 4u) ? 8u : 4u;
            for (uint u0 = 0u; u0 < 8u; u0 += CHUNK) {
                uint rw[CHUNK];
                #pragma unroll
                for (uint j = 0u; j < CHUNK; j++) rw[j] = tiles[((u0 + j) * 8u + simd) * 32u + lane];
                #pragma unroll
                for (uint j = 0u; j < CHUNK; j++) {
                    half4 wa, wb;
                    tm_decode_tile<4u, BOOK>(rw[j], wm, wa, wb, mul1_lut);
                    tm_dec_fma<M>(xb, u0 + j, wa, wb, h0, h1);
                }
            }
        } else {
            for (uint u = 0u; u < 8u; u++) {
                half4 wa, wb;
                tm_decode_tile_direct<K, BOOK>(
                    gb + (u * 8u + simd) * tb, wm, rsh, lswap, pswap, wa, wb,
                    (BOOK == TM_BOOK_MUL1 && M == 8u) ? mul1_lut : nullptr);
                tm_dec_fma<M>(xb, u, wa, wb, h0, h1);
            }
        }
        #pragma unroll
        for (uint r = 0u; r < M; r++) {
            acc0[r] += float(h0[r].x) + float(h0[r].y);
            acc1[r] += float(h1[r].x) + float(h1[r].y);
        }
        gb += walk.stride;
    }

    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        acc0[r] += simd_shuffle_xor(acc0[r], ushort(1u));
        acc0[r] += simd_shuffle_xor(acc0[r], ushort(2u));
        acc1[r] += simd_shuffle_xor(acc1[r], ushort(1u));
        acc1[r] += simd_shuffle_xor(acc1[r], ushort(2u));
        acc0[r] *= tm_book_scale<BOOK>();
        acc1[r] *= tm_book_scale<BOOK>();
    }

    uint lcol = (simd << 4u) + cc;
    if (ks > 1u) {
        if (rr == 0u) {
            device float *pp = out + (ulong(ob) * ks + p) * M * 128u;
            #pragma unroll
            for (uint r = 0u; r < M; r++) {
                pp[ulong(r) * 128u + lcol] = acc0[r];
                pp[ulong(r) * 128u + lcol + 8u] = acc1[r];
            }
        }
    } else if (!turn_out) {
        if (rr == 0u) {
            uint ob0 = ob << 7u;
            #pragma unroll
            for (uint r = 0u; r < M; r++) {
                out[ulong(r) * n + ob0 + lcol] = acc0[r];
                out[ulong(r) * n + ob0 + lcol + 8u] = acc1[r];
            }
        }
    } else {
        constexpr uint OS_R = (M < 4u) ? M : 4u;
        uint base = (ob << 7u) + (lane << 2u);
        float4 sc = (scale_out && simd < OS_R) ? *(device const float4 *)(svh + base) : float4(1.0f);
        #pragma unroll
        for (uint r0 = 0u; r0 < M; r0 += OS_R) {
            if (r0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (rr == 0u) {
                #pragma unroll
                for (uint dr = 0u; dr < OS_R; dr++) {
                    if (r0 + dr < M) {
                        os[dr][lcol] = acc0[r0 + dr];
                        os[dr][lcol + 8u] = acc1[r0 + dr];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd < OS_R && r0 + simd < M) {
                float4 y = tm_turn_out(tm_get4(&os[simd][lane << 2u]), sc, lane);
                *(device float4 *)(out + ulong(r0 + simd) * n + base) = y;
            }
        }
    }
}

// Stages one tile and runs 8x8 MMA substeps.
template <uint TM, uint WS_STRIDE, uint XS_STRIDE>
static inline void tm_pf_mma_step(
    threadgroup half *wown, uint wt0, uint wt1, half4 wa, half4 wb,
    threadgroup const half *xs, uint u, thread simdgroup_float8x8 acc[TM][2]) {
    *(threadgroup half2 *)(wown + wt0) = wa.xy;
    *(threadgroup half2 *)(wown + wt0 + 8u) = wa.zw;
    *(threadgroup half2 *)(wown + wt1) = wb.xy;
    *(threadgroup half2 *)(wown + wt1 + 8u) = wb.zw;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint k8 = 0u; k8 < 16u; k8 += 8u) {
        simdgroup_half8x8 tb0, tb1;
        simdgroup_load(tb0, wown + k8, WS_STRIDE, ulong2(0ul), true);
        simdgroup_load(tb1, wown + 8u * WS_STRIDE + k8, WS_STRIDE, ulong2(0ul), true);
        #pragma unroll
        for (uint tm = 0u; tm < TM; tm++) {
            simdgroup_half8x8 ta;
            simdgroup_load(ta, xs + (tm * 8u) * XS_STRIDE + u * 16u + k8, XS_STRIDE);
            simdgroup_multiply_accumulate(acc[tm][0], ta, tb0, acc[tm][0]);
            simdgroup_multiply_accumulate(acc[tm][1], ta, tb1, acc[tm][1]);
        }
    }
}

// Dense prefill matmul with 8x8 half->f32 simdgroup MMA.
template <uint K, uint BOOK, uint TM, bool HALF_IN>
static inline void tm_pf_dense_body(
    device const float *x, device const uchar *w, device const float *suh, device const float *svh,
    device float *out, uint m, uint n, uint k, uint turned, uint tg_x, uint tg_y, uint tid,
    threadgroup half xs[TM * 8u][TM_XS_STRIDE],
    threadgroup half ws[8][16 * TM_PF_WS_STRIDE]) {
    constexpr uint bm = TM * 8u;
    constexpr uint tb = 32u * K;
    uint nblk = n >> 7u;
    uint ob = tg_x;
    uint r0 = tg_y * bm;
    if (ob >= nblk || r0 >= m) return;
    uint nr = min(bm, m - r0);
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint cc = lane >> 2u;
    uint rr = lane & 3u;
    TmWalk walk = tm_walk<K>(w, n, k, 1u, ob, 0u);
    bool turn_in = !HALF_IN && ((turned & 1u) != 0u);
    device const uchar *gb = walk.at;
    TmWordMap wm = tm_word_map<K, BOOK>(lane);
    uint rsh = 32u - wm.sh;

    simdgroup_float8x8 acc[TM][2];
    #pragma unroll
    for (uint tm = 0u; tm < TM; tm++) {
        acc[tm][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[tm][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint wt0 = cc * TM_PF_WS_STRIDE + (rr << 1u);
    uint wt1 = (cc + 8u) * TM_PF_WS_STRIDE + (rr << 1u);
    uint lswap = lane ^ 1u;
    uint pswap = ((lane + 31u) & 31u) ^ 1u;
    threadgroup half *wown = ws[simd];

    for (uint b = 0u; b < walk.blocks; b++) {
        if (b > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        uint col = (b << 7u) + (lane << 2u);
        if constexpr (HALF_IN) {
            device const half *xh = (device const half *)x;
            for (uint r = simd; r < bm; r += 8u) {
                uint dst = lane << 2u;
                *(threadgroup half4 *)(&xs[r][dst]) =
                    (r < nr) ? *(device const half4 *)(xh + ulong(r0 + r) * k + col) : half4(0.0h);
            }
        } else {
            tm_pf_stage<TM, false, half, TM_XS_STRIDE>(
                x, suh, k, b, r0, nr, 1u, turn_in, simd, 8u, lane, xs, nullptr);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = 0u; u < 8u; u++) {
            half4 wa, wb;
            if constexpr (K == 4u) {
                tm_decode_tile<4u, BOOK>(((device const uint *)gb)[(u * 8u + simd) * 32u + lane], wm, wa, wb);
            } else {
                tm_decode_tile_direct<K, BOOK>(
                    gb + (u * 8u + simd) * tb, wm, rsh, lswap, pswap, wa, wb);
            }
            tm_pf_mma_step<TM, TM_PF_WS_STRIDE, TM_XS_STRIDE>(
                wown, wt0, wt1, wa, wb, &xs[0][0], u, acc);
        }
        gb += walk.stride;
    }

    threadgroup float *os = (threadgroup float *)&xs[0][0];
    uint base = (ob << 7u) + (lane << 2u);
    bool turn_out = (turned & 2u) != 0u;
    float4 sc = ((turned & 4u) != 0u) ? *(device const float4 *)(svh + base) : float4(1.0f);
    for (uint tm = 0u; tm < TM; tm++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc[tm][0], os + simd * 16u, 128u);
        simdgroup_store(acc[tm][1], os + simd * 16u + 8u, 128u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r = tm * 8u + simd;
        if (r < nr) {
            float4 y = tm_get4(os + simd * 128u + (lane << 2u)) * tm_book_scale<BOOK>();
            if (turn_out) y = tm_turn_out(y, sc, lane);
            *(device float4 *)(out + ulong(r0 + r) * n + base) = y;
        }
    }
}

#define TM_ARGS                                                                              \
    device const float *x [[buffer(0)]],                                                     \
    device const uchar *w [[buffer(1)]],                                                     \
    device const float *suh [[buffer(2)]],                                                   \
    device const float *svh [[buffer(3)]],                                                   \
    device float *out [[buffer(4)]],                                                         \
    constant uint &m [[buffer(5)]],                                                          \
    constant uint &n [[buffer(6)]],                                                          \
    constant uint &k [[buffer(7)]],                                                          \
    constant uint &ks [[buffer(8)]],                                                         \
    constant uint &bits [[buffer(9)]],                                                       \
    constant uint &book [[buffer(10)]],                                                      \
    constant uint &turned [[buffer(11)]],                                                    \
    uint3 tg [[threadgroup_position_in_grid]],                                               \
    uint tid [[thread_index_in_threadgroup]]

#define TM_DEC_DEF(NAME, K, BOOK, M)                                                         \
    kernel void NAME(TM_ARGS) {                                                              \
        (void)m; (void)suh; (void)bits; (void)book;                                          \
        threadgroup float os[(M) < 4u ? (M) : 4u][128];                                      \
        threadgroup ushort lut[((BOOK) == TM_BOOK_MUL1 && (M) == 8u) ? 1024u : 1u];          \
        tm_decM_swiz_body<K, BOOK, M>(                                                       \
            (device const half4 *)x, w, svh, out, n, k, ks, turned, tg.x, tid, os,           \
            ((BOOK) == TM_BOOK_MUL1 && (M) == 8u) ? lut : nullptr);                          \
    }

TM_DEC_DEF(tm_k2_d1, 2u, TM_BOOK_MCG, 1u)
TM_DEC_DEF(tm_k3_d1, 3u, TM_BOOK_MCG, 1u)
TM_DEC_DEF(tm_k4_d1, 4u, TM_BOOK_MCG, 1u)

#define TM_BOOK_DM(PFX, BOOK, M)                                                             \
    TM_DEC_DEF(tm_##PFX##_k2_d##M, 2u, BOOK, M##u)                                           \
    TM_DEC_DEF(tm_##PFX##_k3_d##M, 3u, BOOK, M##u)                                           \
    TM_DEC_DEF(tm_##PFX##_k4_d##M, 4u, BOOK, M##u)

#define TM_BOOK_DM_ALL(PFX, BOOK)                                                            \
    TM_BOOK_DM(PFX, BOOK, 1) TM_BOOK_DM(PFX, BOOK, 2)                                        \
    TM_BOOK_DM(PFX, BOOK, 3) TM_BOOK_DM(PFX, BOOK, 4)                                        \
    TM_BOOK_DM(PFX, BOOK, 5) TM_BOOK_DM(PFX, BOOK, 6)                                        \
    TM_BOOK_DM(PFX, BOOK, 7) TM_BOOK_DM(PFX, BOOK, 8)

TM_BOOK_DM(mcg, TM_BOOK_MCG, 2) TM_BOOK_DM(mcg, TM_BOOK_MCG, 3)
TM_BOOK_DM(mcg, TM_BOOK_MCG, 4) TM_BOOK_DM(mcg, TM_BOOK_MCG, 5)
TM_BOOK_DM(mcg, TM_BOOK_MCG, 6) TM_BOOK_DM(mcg, TM_BOOK_MCG, 7)
TM_BOOK_DM(mcg, TM_BOOK_MCG, 8)
TM_BOOK_DM_ALL(pmcgx, TM_BOOK_PMCGX)
TM_BOOK_DM_ALL(mul1, TM_BOOK_MUL1)

#define TM_PF_DEF(NAME, K, BOOK, TM, HI)                                                     \
    kernel void NAME(TM_ARGS) {                                                              \
        (void)ks; (void)bits; (void)book;                                                    \
        threadgroup half xs[TM * 8u][TM_XS_STRIDE];                                          \
        threadgroup half ws[8][16 * TM_PF_WS_STRIDE];                                        \
        tm_pf_dense_body<K, BOOK, TM, HI>(                                                   \
            x, w, suh, svh, out, m, n, k, turned, tg.x, tg.y, tid, xs, ws);                  \
    }

#define TM_PF_BOOK(PFX, BOOK)                                                                \
    TM_PF_DEF(tm_##PFX##k2_pf16, 2u, BOOK, 2u, false)                                        \
    TM_PF_DEF(tm_##PFX##k3_pf16, 3u, BOOK, 2u, false)                                        \
    TM_PF_DEF(tm_##PFX##k4_pf16, 4u, BOOK, 2u, false)                                        \
    TM_PF_DEF(tm_##PFX##k2_pf32, 2u, BOOK, 4u, true)                                         \
    TM_PF_DEF(tm_##PFX##k3_pf32, 3u, BOOK, 4u, true)                                         \
    TM_PF_DEF(tm_##PFX##k4_pf32, 4u, BOOK, 4u, true)                                         \
    TM_PF_DEF(tm_##PFX##k2_pf64, 2u, BOOK, 8u, true)                                         \
    TM_PF_DEF(tm_##PFX##k3_pf64, 3u, BOOK, 8u, true)                                         \
    TM_PF_DEF(tm_##PFX##k4_pf64, 4u, BOOK, 8u, true)

TM_PF_BOOK(, TM_BOOK_MCG)
TM_PF_BOOK(pmcgx_, TM_BOOK_PMCGX)
TM_PF_BOOK(mul1_, TM_BOOK_MUL1)

#define TM_BOOK_SWITCH(CALL, ...)                                                            \
    if (book == TM_BOOK_PMCGX) { CALL(TM_BOOK_PMCGX, __VA_ARGS__) }                          \
    else if (book == TM_BOOK_PMUL1X) { CALL(TM_BOOK_PMUL1X, __VA_ARGS__) }                   \
    else if (book == TM_BOOK_PMUL1X_F16) { CALL(TM_BOOK_PMUL1X_F16, __VA_ARGS__) }           \
    else if (book == TM_BOOK_MUL1) { CALL(TM_BOOK_MUL1, __VA_ARGS__) }                       \
    else { CALL(TM_BOOK_MCG, __VA_ARGS__) }

#define TM_DISPATCH_K_DM(BOOK, M)                                                            \
    if (bits == 2u) tm_decM_swiz_body<2u, BOOK, M>((device const half4 *)x, w, svh, out, n, k, ks, turned, tg.x, tid, os); \
    else if (bits == 3u) tm_decM_swiz_body<3u, BOOK, M>((device const half4 *)x, w, svh, out, n, k, ks, turned, tg.x, tid, os); \
    else tm_decM_swiz_body<4u, BOOK, M>((device const half4 *)x, w, svh, out, n, k, ks, turned, tg.x, tid, os);

#define TM_GEN_DM(M)                                                                         \
    kernel void tm_gen_d##M(TM_ARGS) {                                                       \
        (void)m; (void)suh;                                                                  \
        threadgroup float os[(M##u) < 4u ? (M##u) : 4u][128];                                \
        TM_BOOK_SWITCH(TM_DISPATCH_K_DM, M##u)                                               \
    }

TM_GEN_DM(1) TM_GEN_DM(2) TM_GEN_DM(3) TM_GEN_DM(4)
TM_GEN_DM(5) TM_GEN_DM(6) TM_GEN_DM(7) TM_GEN_DM(8)

#define TM_DISPATCH_PF(BOOK, TM, HI)                                                         \
    if (bits == 2u) tm_pf_dense_body<2u, BOOK, TM, HI>(x, w, suh, svh, out, m, n, k, turned, tg.x, tg.y, tid, xs, ws); \
    else if (bits == 3u) tm_pf_dense_body<3u, BOOK, TM, HI>(x, w, suh, svh, out, m, n, k, turned, tg.x, tg.y, tid, xs, ws); \
    else tm_pf_dense_body<4u, BOOK, TM, HI>(x, w, suh, svh, out, m, n, k, turned, tg.x, tg.y, tid, xs, ws);

#define TM_GEN_PF(NAME, TM, HI)                                                              \
    kernel void NAME(TM_ARGS) {                                                              \
        (void)ks;                                                                            \
        threadgroup half xs[TM * 8u][TM_XS_STRIDE];                                          \
        threadgroup half ws[8][16 * TM_PF_WS_STRIDE];                                        \
        TM_BOOK_SWITCH(TM_DISPATCH_PF, TM, HI)                                               \
    }

TM_GEN_PF(tm_gen_pf16, 2u, false)
TM_GEN_PF(tm_gen_pf32, 4u, true)
TM_GEN_PF(tm_gen_pf64, 8u, true)

// Sums split-K partials in order and applies output rotation.
kernel void tm_reduce(
    device const float *part [[buffer(0)]],
    device const float *svh [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &m [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    constant uint &ks [[buffer(5)]],
    constant uint &turned [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint ob = tg.x;
    if (ob >= (n >> 7u)) return;
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint base = (ob << 7u) + (lane << 2u);
    bool turn_out = (turned & 1u) != 0u;
    bool scale_out = (turned & 2u) != 0u;
    float4 sc = scale_out ? *(device const float4 *)(svh + base) : float4(1.0f);
    for (uint r = simd; r < m; r += 8u) {
        device const float *pb = part + ulong(ob) * ks * m * 128u + ulong(r) * 128u + (lane << 2u);
        float4 sum = float4(0.0f);
        for (uint p = 0u; p < ks; p++) {
            sum += *(device const float4 *)(pb + ulong(p) * m * 128u);
        }
        if (turn_out) sum = tm_turn_out(sum, sc, lane);
        *(device float4 *)(out + ulong(r) * n + base) = sum;
    }
}
