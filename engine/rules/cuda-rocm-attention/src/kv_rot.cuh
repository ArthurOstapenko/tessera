// In-register KV Hadamard and Bent/Semi-Bent output epilogues.
#include <tessera/1/core>
#include <tessera/1/mma>
using namespace tessera;

#if defined(TESSERA_CUDA)
namespace {

constexpr float KV_INV_SQRT2 = 0.7071067811865475f;

template <u32 BLOCK>
TESSERA_FN float kv_bent_flip(float x, u32 idx) {
    u32 s;
    if constexpr (BLOCK == 256u) {
        u32 t = (idx >> 4u) & (idx & 15u);
        u32 p = (t ^ (t >> 2u)) & 3u;
        s = (p ^ (p >> 1u)) & 1u;
    } else {
        u32 t = (idx >> 4u) & (idx & 7u);
        u32 p = (t ^ (t >> 2u)) & 3u;
        s = ((p ^ (p >> 1u)) ^ ((idx >> 3u) & (idx >> 4u))) & 1u;
    }
    return __uint_as_float(__float_as_uint(x) ^ (s << 31u));
}

template <u32 NB, u32 U, u32 I, u32 BBLK, bool FULL>
TESSERA_FN void kv_rot_flip_tile(float v[NB][U][I], u32 l) {
#pragma unroll
    for (u32 b = 0u; b < NB; b++) {
        u32 bo = FULL ? (b * 128u) : 0u;
#pragma unroll
        for (u32 u = 0u; u < U; u++) {
            u32 idx = bo + u * (4u * I) + l * I;
#pragma unroll
            for (u32 i = 0u; i < I; i++) v[b][u][i] = kv_bent_flip<BBLK>(v[b][u][i], idx + i);
        }
    }
}

template <u32 D, u32 U, u32 I, u32 ROT>
TESSERA_FN void kv_rot_tile(float v[D / 128u][U][I], u32 l) {
    constexpr u32 NB = D / 128u;
    constexpr bool RAD = (ROT == 2u) || (ROT == 4u);
    constexpr bool FULL = (ROT >= 3u) && (D == 256u);
    constexpr u32 BBLK = FULL ? 256u : 128u;
    if constexpr (RAD) kv_rot_flip_tile<NB, U, I, BBLK, FULL>(v, l);
#pragma unroll
    for (u32 b = 0u; b < NB; b++) {
        if constexpr (I == 2u) {
            mma::wht128_q2(v[b], l);
        } else {
            mma::wht128_q4(v[b], l);
        }
    }
    if constexpr (FULL) {
#pragma unroll
        for (u32 u = 0u; u < U; u++) {
#pragma unroll
            for (u32 i = 0u; i < I; i++) {
                float a = v[0][u][i], c = v[1][u][i];
                v[0][u][i] = (a + c) * KV_INV_SQRT2;
                v[1][u][i] = (a - c) * KV_INV_SQRT2;
            }
        }
    }
    if constexpr (RAD) kv_rot_flip_tile<NB, U, I, BBLK, FULL>(v, l);
}

template <u32 NB, u32 ROT>
TESSERA_FN void kv_rot_red(float v[NB][4], u32 lane) {
    constexpr bool RAD = (ROT == 2u) || (ROT == 4u);
    constexpr bool FULL = (ROT >= 3u) && (NB == 2u);
    constexpr u32 BBLK = FULL ? 256u : 128u;
    if constexpr (RAD) {
#pragma unroll
        for (u32 b = 0u; b < NB; b++) {
            u32 idx = (FULL ? (b * 128u) : 0u) + (lane << 2u);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[b][i] = kv_bent_flip<BBLK>(v[b][i], idx + i);
        }
    }
#pragma unroll
    for (u32 b = 0u; b < NB; b++) mma::wht128_red(v[b]);
    if constexpr (FULL) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            float a = v[0][i], c = v[1][i];
            v[0][i] = (a + c) * KV_INV_SQRT2;
            v[1][i] = (a - c) * KV_INV_SQRT2;
        }
    }
    if constexpr (RAD) {
#pragma unroll
        for (u32 b = 0u; b < NB; b++) {
            u32 idx = (FULL ? (b * 128u) : 0u) + (lane << 2u);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[b][i] = kv_bent_flip<BBLK>(v[b][i], idx + i);
        }
    }
}

}  // namespace
#endif
