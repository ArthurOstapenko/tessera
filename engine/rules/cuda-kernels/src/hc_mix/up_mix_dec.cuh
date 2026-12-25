// Up-mix of few rows, straight from Q8_0 codes.

#include "hc_mix/up_mix_q8.cuh"

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

using namespace tessera;

#ifndef HCM_FLAGS
#define HCM_FLAGS 0
#endif
#ifndef HCM_DEC_ROWS
#define HCM_DEC_ROWS 8
#endif
#ifndef HCM_DEC_WARPS
#define HCM_DEC_WARPS 4
#endif

namespace {

// A lane multiplies 64 codes of a row: 17 words.
constexpr u32 HUD_K = 256u, HUD_BYTES = 272u, HUD_STEPS = 17u;
// 16-byte parts of a row, a warp and a lane.
constexpr u32 HUD_P = HUD_BYTES / 16u, HUD_WP = 16u * HUD_P, HUD_LP = (HUD_WP + 31u) / 32u;
// Words of half a warp's rows.
constexpr u32 HUD_WH = HUD_WP * 2u;
constexpr u32 HUD_R = HCM_DEC_ROWS, HUD_T = HCM_DEC_WARPS * 32u;
// Blocks of 8 rows, and how many one load brings.
constexpr u32 HUD_NB = HUD_R / 8u, HUD_NL = HUD_NB > 1u ? 2u : 1u;
constexpr u32 HUD_XN = HUD_R * 64u / HUD_T, HUD_ZN = (HUD_R * 8u + HUD_T - 1u) / HUD_T;
constexpr bool HUD_DB = (HCM_FLAGS & 1) != 0;
constexpr bool HUD_HB = (HCM_FLAGS & 2) != 0;
constexpr bool HUD_OB = (HCM_FLAGS & 4) != 0;
// Bytes of a `down` and an `hn` value.
constexpr u32 HUD_DW = HUD_DB ? 2u : 4u, HUD_HW = HUD_HB ? 2u : 4u;
static_assert(HUD_R == 8u || HUD_R == 16u || HUD_R == 32u, "a group takes 8, 16 or 32 rows");

// `down` in 40 half-steps, zero where words hold scales.
struct alignas(16) hud_stage { u32 x[HUD_R][160]; };

// Word of half-step `hs` for lane `t`, without bank conflicts.
TESSERA_FN u32 hud_word(u32 r, u32 hs, u32 t) { return ((hs ^ (r & 7u)) << 2u) + t; }

// Two offset codes times their scale, as FP16.
TESSERA_FN u32 hud_f16x2(u32 v, u32 sel, u32 s2) {
    u32 out;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(__byte_perm(v, 0x64646464u, sel)), "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(out), "r"(s2));
    return out;
}

// Weights never change, so the compiler may move their loads.
TESSERA_FN uint4 hud_codes(const u8* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

TESSERA_FN float hud_hn(const u8* p) {
    if constexpr (HUD_HB) return prim::from_bf16(__ldca(reinterpret_cast<const u16*>(p)));
    else return __ldca(reinterpret_cast<const float*>(p));
}

TESSERA_FN float4 hud_down(const u8* p) {
    if constexpr (HUD_DB) {
        uint2 u = __ldca(reinterpret_cast<const uint2*>(p));
        return make_float4(prim::from_bf16(u16(u.x)), prim::from_bf16(u16(u.x >> 16u)),
                           prim::from_bf16(u16(u.y)), prim::from_bf16(u16(u.y >> 16u)));
    } else {
        return __ldca(reinterpret_cast<const float4*>(p));
    }
}

}  // namespace

// A warp owns four columns of all streams.
extern "C" __global__ __launch_bounds__(HUD_T, 8 / HCM_DEC_WARPS) void cuda_hc_up_mix_q8_dec(
    const void* __restrict__ down_p, const u8* __restrict__ w_up, const void* __restrict__ hn_p,
    void* __restrict__ out_p, u32 m, u32 hidden, u32 k, u32 flags) {
    (void)flags;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 blocks = k / HUD_K, bytes = blocks * HUD_BYTES, r0 = blockIdx.y * HUD_R, s0 = g >> 2u;
    u32 c0 = (blockIdx.x * HCM_DEC_WARPS + warp) * 4u, col = c0 + (g & 3u);
    __shared__ hud_stage sm;
    __shared__ uint4 sw[HCM_DEC_WARPS][HUD_WP];

    // A warp loads whole lines, then lanes pick their words.
    uint4 in[HUD_LP];
    auto load_w = [&](u32 kb) {
#pragma unroll
        for (u32 i = 0u; i < HUD_LP; i++) {
            u32 p = lane + 32u * i, r = p / HUD_P;
            if (p < HUD_WP) {
                const u8* row = w_up + (u64(r >> 2u) * hidden + c0 + (r & 3u)) * bytes + kb * HUD_BYTES;
                in[i] = hud_codes(row + p % HUD_P * 16u);
            }
        }
    };
    auto land_w = [&]() {
#pragma unroll
        for (u32 i = 0u; i < HUD_LP; i++) {
            u32 p = lane + 32u * i;
            if (p < HUD_WP) sw[warp][p] = in[i];
        }
        __syncwarp();
    };
    // Words of row `g`. Row `g+8` is `HUD_WH` further.
    const u32* w = reinterpret_cast<const u32*>(&sw[warp][(s0 * 4u + (g & 3u)) * HUD_P]) + t * HUD_STEPS;
    // Addresses first, so loads follow the wait at once.
    const u8 *xp[HUD_XN], *hp[HUD_NB][2][2];
    auto x_row = [&](u32 i) { return r0 + ((tid + i * HUD_T) >> 6u); };
    auto hn_row = [&](u32 f, u32 e) { return r0 + (f << 3u) + (t << 1u) + e; };
#pragma unroll
    for (u32 i = 0u; i < HUD_XN; i++) {
        xp[i] = static_cast<const u8*>(down_p) + u64(x_row(i)) * (k * HUD_DW) + (tid & 63u) * 4u * HUD_DW;
    }
#pragma unroll
    for (u32 i = 0u; i < HUD_NB * 4u; i++) {
        u32 f = i >> 2u, e = (i >> 1u) & 1u, b = i & 1u;
        hp[f][e][b] = static_cast<const u8*>(hn_p) + u64(hn_row(f, e) * 4u + s0 + 2u * b) * (hidden * HUD_HW) + col * HUD_HW;
    }
    float4 x[HUD_XN];
    auto load_x = [&](u32 kb) {
#pragma unroll
        for (u32 i = 0u; i < HUD_XN; i++) {
            if (x_row(i) < m) x[i] = hud_down(xp[i] + kb * (HUD_K * HUD_DW));
        }
    };
    load_w(0u);
    TESSERA_PDL();
    load_x(0u);
    float hn[HUD_NB][2][2];
#pragma unroll
    for (u32 i = 0u; i < HUD_NB * 4u; i++) {
        u32 f = i >> 2u, e = (i >> 1u) & 1u, b = i & 1u;
        hn[f][e][b] = hn_row(f, e) < m ? hud_hn(hp[f][e][b]) : 0.0f;
    }
    float acc[HUD_NB][4] = {};
#pragma unroll 1
    for (u32 kb = 0u; kb < blocks; kb++) {
#pragma unroll
        for (u32 i = 0u; i < HUD_XN; i++) {
            u32 q = tid + i * HUD_T, r = q >> 6u, tx = (q >> 4u) & 3u, hs = ((q & 15u) << 1u) + ((q & 15u) >> 3u) + 1u;
            if (r0 + r < m) {
                sm.x[r][hud_word(r, hs, tx)] = mma::f32x2_to_f16x2(x[i].x, x[i].y);
                sm.x[r][hud_word(r, hs + 1u, tx)] = mma::f32x2_to_f16x2(x[i].z, x[i].w);
            }
        }
#pragma unroll
        for (u32 i = 0u; i < HUD_ZN; i++) {
            u32 q = tid + i * HUD_T, r = q >> 3u;
            if (r < HUD_R && r0 + r < m) sm.x[r][hud_word(r, (q & 1u) * 17u, (q >> 1u) & 3u)] = 0u;
        }
        prim::block_sync();
        land_w();

        u32 s2[2][2];
#pragma unroll
        for (u32 b = 0u; b < 2u; b++) {
            s2[b][0] = __byte_perm(w[b * HUD_WH], 0u, 0x1010u);
            s2[b][1] = __byte_perm(w[b * HUD_WH + 8u], 0u, 0x3232u);
        }
#pragma unroll
        for (u32 i = 0u; i < HUD_STEPS; i++) {
            u32 a[4], b8[HUD_NB / HUD_NL][HUD_NL][2];
#pragma unroll
            for (u32 l = 0u; l < HUD_NB / HUD_NL; l++) {
                u32 r = (l << 4u) + (lane & 7u) + (HUD_NL == 2u ? (lane >> 4u) << 3u : 0u);
                hc_ld_rows(b8[l], &sm.x[r][hud_word(r, (i << 1u) | ((lane >> 3u) & 1u), 0u)]);
            }
#pragma unroll
            for (u32 b = 0u; b < 2u; b++) {
                u32 v = w[b * HUD_WH + i] ^ 0x80808080u;
                a[b] = hud_f16x2(v, 0x4140u, s2[b][i / 9u]);
                a[b + 2u] = hud_f16x2(v, 0x4342u, s2[b][i / 9u]);
            }
#pragma unroll
            for (u32 f = 0u; f < HUD_NB; f++) mma::mma_m16n8k16(acc[f], a, b8[f / HUD_NL][f % HUD_NL]);
        }
        if (kb + 1u < blocks) {
            load_w(kb + 1u);
            load_x(kb + 1u);
            prim::block_sync();
        }
    }

    // A lane keeps one row and trades the other.
#pragma unroll
    for (u32 f = 0u; f < HUD_NB; f++) {
        float v[2];
#pragma unroll
        for (u32 e = 0u; e < 2u; e++) {
            v[e] = fmaf(hn[f][e][1], hc_sig(acc[f][2u + e]), hn[f][e][0] * hc_sig(acc[f][e]));
        }
        float sum = v[s0] + __shfl_xor_sync(0xffffffffu, v[s0 ^ 1u], 16);
        u32 row = hn_row(f, s0);
        if (row < m) hc_store1(out_p, u64(row) * hidden + col, sum * 0.25f, HUD_OB);
    }
}

#endif  // __CUDA_ARCH__ >= 800
