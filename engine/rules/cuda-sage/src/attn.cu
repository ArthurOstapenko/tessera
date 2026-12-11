// Packed head_dim 256 attention: INT8 QK, FP8 or BF16 PV.

#include <tessera/1/core>
#include <tessera/1/mma>
#include "sage.cuh"

using namespace tessera;
#if defined(TESSERA_CUDA)

#ifndef SAGE_Q_SMEM
#define SAGE_Q_SMEM 2
#endif
#ifndef SAGE_RESCALE
#define SAGE_RESCALE 0
#endif

#ifdef SAGE_Y_BF16
using SageOut = u16;
#else
using SageOut = float;
#endif

namespace {

constexpr u32 SA_QR = 8u - SAGE_Q_SMEM;
constexpr float SA_NEG = -1e30f;
constexpr float SA_CUT = -1e20f;
// The highest P: 448 for FP8 codes, 1 for BF16.
#ifdef SAGE_PV_BF16
constexpr float SA_PEXP = -float(SAGE_RESCALE);
#else
constexpr float SA_PEXP = 8.807354922057604f - float(SAGE_RESCALE);
#endif

// A K tile with its INT8 row scales.
struct alignas(16) SageK {
    u8 k[SG_BK][SG_D];
    float ksc[SG_BK];
};

// A V tile, with MX scales in FP8.
struct alignas(16) SageV {
#ifdef SAGE_PV_BF16
    u16 v[SG_BK][SG_D];
#else
    u8 v[SG_D][SG_BK];
    u16 vsc[SG_D];
#endif
};

// BF16 V needs room: one K tile, reloaded after QK.
#ifdef SAGE_PV_BF16
constexpr u32 SA_KS = 1u;
#else
constexpr u32 SA_KS = 2u;
#endif

#if SAGE_ON

TESSERA_FN float sa_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

TESSERA_FN float sa_quad(float v, bool sum) {
#pragma unroll
    for (u32 sh = 1u; sh <= 2u; sh <<= 1u) {
        float o = __shfl_xor_sync(0xffffffffu, v, sh);
        v = sum ? v + o : fmaxf(v, o);
    }
    return v;
}

TESSERA_FN void sa_mma_s8(int d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

#ifndef SAGE_PV_BF16
// FP8 MMA with unit A scale, B scale byte `BY`.
template <u16 BY>
TESSERA_FN void sa_mma_mx8(float d[4], const u32 a[4], const u32 b[2], u32 sb) {
    const u16 by = BY, z = 0u;
    const u32 sa = 127u;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(by), "h"(z));
}
#endif

// The head and query tile of this block.
TESSERA_FN void sa_tile(u32 m, u32 heads, u32 kv_heads, u32& hq, u32& qt) {
    u32 num_qt = (m + SG_BQ - 1u) / SG_BQ;
    hq = blockIdx.x;
    qt = blockIdx.y;
    if (heads == kv_heads) {
        u32 lin = blockIdx.y * heads + blockIdx.x;
        hq = lin / num_qt;
        qt = lin - hq * num_qt;
    }
}

// Starts async copies of K tile `kt` into `s`.
TESSERA_FN void sa_load_k(SageK& s, const u8* pack, const SagePack& pk, u64 kt, u32 tid) {
    const u8* k_src = pack + pk.k + kt * (SG_BK * SG_D);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 idx = tid + i * SG_THREADS, row = idx >> 4u, ch = idx & 15u;
        sage_cp16(&s.k[row][(ch ^ (row & 15u)) << 4u], k_src + idx * 16u);
    }
    if (tid < SG_BK / 4u) sage_cp16(&s.ksc[tid * 4u], pack + pk.ks + kt * (SG_BK * 4u) + tid * 16u);
}

// Starts async copies of V tile `kt` into `s`.
TESSERA_FN void sa_load_v(SageV& s, const u8* pack, const SagePack& pk, u64 kt, u32 tid) {
#ifdef SAGE_PV_BF16
    const u8* v_src = pack + pk.v + kt * (SG_BK * SG_D * 2u);
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 idx = tid + i * SG_THREADS, row = idx >> 5u, ch = idx & 31u;
        sage_cp16(&s.v[row][(ch ^ (row & 7u)) << 3u], v_src + idx * 16u);
    }
#else
    const u8* v_src = pack + pk.v + kt * (SG_BK * SG_D);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 idx = tid + i * SG_THREADS, row = idx >> 2u, ch = idx & 3u;
        sage_cp16(&s.v[row][(ch ^ ((row >> 1u) & 3u)) << 4u], v_src + idx * 16u);
    }
    if (tid < 32u) sage_cp16(&s.vsc[tid * 8u], pack + pk.vs + kt * (SG_D * 2u) + tid * 16u);
#endif
}

#ifdef SAGE_XPRE
// An output as the prep reads it, plus magnitude bits.
TESSERA_FN float sa_xval(float v, u32& mag) {
#ifdef SAGE_Y_BF16
    u32 b = mma::f32x2_to_bf16x2(v, v) & 0xffff0000u;
    mag = (b >> 16u) & 0x7fffu;
    return __uint_as_float(b);
#else
    mag = __float_as_uint(v) & 0x7fffffffu;
    return v;
#endif
}

// Block rows as the prep's MXFP8 tiles and scales.
TESSERA_FN void sa_xpre(const float o[32][4], float i0, float i1, bool ok0, bool ok1, u8* xbuf,
                        u32 m, u32 by, u32 hq, u32 heads) {
    extern __shared__ __align__(16) uint4 sage_dyn[];
    u8 (*stage)[SG_D] = reinterpret_cast<u8 (*)[SG_D]>(sage_dyn);
    u32* sc = reinterpret_cast<u32*>(stage + SG_BQ);
    u32 tid = threadIdx.x, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 r0 = (tid >> 5u) * 16u + g;
#ifdef SAGE_Y_BF16
    const u32 nan_mag = 0x7f80u;
#else
    const u32 nan_mag = 0x7f800000u;
#endif
    prim::block_sync();
    u32 sc0[2] = {}, sc1[2] = {};
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
#pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            // Two passes over `o`: the block maximum, then the codes.
            bool ok = h == 0u ? ok0 : ok1;
            float ii = h == 0u ? i0 : i1;
            u32 mg = 0u, a = 0u;
#pragma unroll
            for (u32 c = 0u; c < 8u; c++) {
                sa_xval(o[4u * j + (c >> 1u)][2u * h + (c & 1u)] * ii, a);
                mg = max(mg, a);
            }
            mg = ok ? mg : 0u;
#pragma unroll
            for (u32 sh = 1u; sh <= 2u; sh <<= 1u) mg = max(mg, __shfl_xor_sync(0xffffffffu, mg, sh));
            float inv = 1.0f;
#ifdef SAGE_Y_BF16
            float amax = __uint_as_float(mg << 16u);
#else
            float amax = __uint_as_float(mg);
#endif
            u32 e = !ok ? 127u : (mg > nan_mag ? 0xffu : mma::mx_scale(amax, inv));
            inv = ok ? inv : 0.0f;
            u32* dst = h == 0u ? sc0 : sc1;
            dst[j >> 2u] |= (e & 0xffu) << ((j & 3u) << 3u);
#pragma unroll
            for (u32 c = 0u; c < 4u; c++) {
                const float* oc = o[4u * j + c];
                float x0 = ok ? sa_xval(oc[2u * h] * ii, a) : 0.0f;
                float x1 = ok ? sa_xval(oc[2u * h + 1u] * ii, a) : 0.0f;
                *reinterpret_cast<u16*>(&stage[r0 + 8u * h][(4u * j + c) * 8u + 2u * t]) =
                    u16(mma::f2_e4m3x2(x0 * inv, x1 * inv));
            }
        }
    }
    if (t == 0u) {
        sc[r0 * 2u] = sc0[0]; sc[r0 * 2u + 1u] = sc0[1];
        sc[(r0 + 8u) * 2u] = sc1[0]; sc[(r0 + 8u) * 2u + 1u] = sc1[1];
    }
    prim::block_sync();
    // 128-row, 64-byte tiles, swizzled like the prep.
    u64 k = u64(heads) * SG_D, ns = k >> 6u, np = k >> 7u;
    u32* xq = reinterpret_cast<u32*>(xbuf);
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 idx = tid + i * SG_THREADS, row = idx >> 4u, sl = (idx >> 2u) & 3u, c16 = idx & 3u;
        u32* tile = xq + (u64(by) * ns + hq * 4u + sl) * 2048ull;
        *reinterpret_cast<uint4*>(&tile[(row << 4u) + ((c16 ^ ((row >> 1u) & 3u)) << 2u)]) =
            *reinterpret_cast<const uint4*>(&stage[row][sl * 64u + c16 * 16u]);
    }
    u32* xs = reinterpret_cast<u32*>(xbuf + u64((m + 127u) & ~127u) * k);
    if (tid < SG_BQ) {
        xs[(u64(by) * np + hq * 2u) * 128ull + tid] = sc[tid * 2u];
        xs[(u64(by) * np + hq * 2u + 1u) * 128ull + tid] = sc[tid * 2u + 1u];
    }
}
#endif

// INT8 scores of the warp's rows for one key tile.
TESSERA_FN void sa_qk(int acc[8][4], const u32 q_reg[SA_QR > 0u ? SA_QR : 1u][4], const uint4* s_q,
                      const SageK& s, u32 warp, u32 lane) {
    u32 krow = ((lane >> 4u) << 3u) + (lane & 7u), kch = (lane >> 3u) & 1u;
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) {
        u32 qa[4];
        if (ks < SA_QR) {
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) qa[j] = q_reg[ks < SA_QR ? ks : 0u][j];
        } else {
            uint4 v = s_q[((ks - SA_QR) * SG_WARPS + warp) * 32u + lane];
            qa[0] = v.x; qa[1] = v.y; qa[2] = v.z; qa[3] = v.w;
        }
#pragma unroll
        for (u32 np = 0u; np < 4u; np++) {
            u32 r = np * 16u + krow, b[4];
            mma::ldmatrix_x4(b, &s.k[r][((2u * ks + kch) ^ (r & 15u)) << 4u]);
            sa_mma_s8(acc[2u * np], qa, b);
            sa_mma_s8(acc[2u * np + 1u], qa, b + 2);
        }
    }
}

#ifdef SAGE_PV_BF16
// BF16 PV of one key tile, P in `p`.
TESSERA_FN void sa_pv(float o[32][4], const float p[8][4], const SageV& s, u32 lane) {
    u32 vr = lane & 15u, vch = lane >> 4u;
#pragma unroll
    for (u32 ks = 0u; ks < 4u; ks++) {
        u32 a[4] = {mma::f32x2_to_bf16x2(p[2u * ks][0], p[2u * ks][1]),
                    mma::f32x2_to_bf16x2(p[2u * ks][2], p[2u * ks][3]),
                    mma::f32x2_to_bf16x2(p[2u * ks + 1u][0], p[2u * ks + 1u][1]),
                    mma::f32x2_to_bf16x2(p[2u * ks + 1u][2], p[2u * ks + 1u][3])};
        u32 r = ks * 16u + vr;
#pragma unroll
        for (u32 dp = 0u; dp < 16u; dp++) {
            u32 b[4];
            mma::ldmatrix_x4_trans(b, &s.v[r][((2u * dp + vch) ^ (r & 7u)) << 3u]);
            mma::mma_bf16_m16n8k16(o[2u * dp], a, b);
            mma::mma_bf16_m16n8k16(o[2u * dp + 1u], a, b + 2);
        }
    }
}
#else
// FP8 PV of one 32-key step of the tile.
template <u32 KS>
TESSERA_FN void sa_pv(float o[32][4], const u32 a[4], const SageV& s, u32 lane) {
    u32 vrow = ((lane >> 4u) << 3u) + (lane & 7u), vch = 2u * KS + ((lane >> 3u) & 1u);
    u32 g = lane >> 2u;
#pragma unroll
    for (u32 dp = 0u; dp < 16u; dp++) {
        u32 r = dp * 16u + vrow, b[4];
        mma::ldmatrix_x4(b, &s.v[r][(vch ^ ((r >> 1u) & 3u)) << 4u]);
        sa_mma_mx8<u16(KS)>(o[2u * dp], a, b, u32(s.vsc[dp * 16u + g]));
        sa_mma_mx8<u16(KS)>(o[2u * dp + 1u], a, b + 2, u32(s.vsc[dp * 16u + 8u + g]));
    }
}

#ifdef SAGE_L_CODES
// The sum of two E4M3 codes.
TESSERA_FN float sa_e4m3_sum(u32 e) {
    float2 f = mma::e4m3x2_to_f32x2(e);
    return f.x + f.y;
}
#endif
#endif

#endif  // SAGE_ON

}  // namespace

// A block holds 128 query rows of one head.
extern "C" __global__ __launch_bounds__(SG_THREADS, SG_ATTN_BLOCKS) void sage_attn(
    const u8* __restrict__ pack,
    const u32* __restrict__ bounds,
    SageOut* __restrict__ out,
    u32 m,
    u32 heads,
    u32 kv_heads) {
#if SAGE_ON
    TESSERA_PDL();
    extern __shared__ __align__(16) uint4 sage_dyn[];
    SageK* sk = reinterpret_cast<SageK*>(sage_dyn);
    SageV* sv = reinterpret_cast<SageV*>(sk + SA_KS);
    uint4* s_q = reinterpret_cast<uint4*>(sv + 2);
    __shared__ u32 s_from[SG_BQ], s_to[SG_BQ], s_win[SG_WARPS][4];

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 hq, qt;
    sa_tile(m, heads, kv_heads, hq, qt);
    u32 q0 = qt * SG_BQ, hkv = hq / (heads / kv_heads);
    if (tid < SG_BQ) {
        u32 r = q0 + tid, f = 0u, e = 0u;
        if (r < m) {
            e = min(bounds[u64(r) * 2u + 1u], m);
            f = min(bounds[u64(r) * 2u], e);
        }
        s_from[tid] = f;
        s_to[tid] = e;
    }
    prim::block_sync();
    // Per warp: keys any row reads, keys all rows read.
    {
        u32 qi = warp * 16u + (lane & 15u), f = s_from[qi], e = s_to[qi];
        bool has = f < e, in_m = q0 + qi < m;
        u32 lo = has ? f : m, hi = has ? e : 0u;
        u32 all_lo = in_m ? f : 0u, all_hi = in_m ? e : 0xffffffffu;
#pragma unroll
        for (u32 sh = 8u; sh > 0u; sh >>= 1u) {
            lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, sh));
            hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, sh));
            all_lo = max(all_lo, __shfl_xor_sync(0xffffffffu, all_lo, sh));
            all_hi = min(all_hi, __shfl_xor_sync(0xffffffffu, all_hi, sh));
        }
        if (lane == 0u) {
            s_win[warp][0] = lo;
            s_win[warp][1] = all_lo;
            s_win[warp][2] = all_hi;
            s_win[warp][3] = hi;
        }
    }
    prim::block_sync();
    u32 kv_start = m, kv_end = 0u;
#pragma unroll
    for (u32 w = 0u; w < SG_WARPS; w++) {
        kv_start = min(kv_start, s_win[w][0]);
        kv_end = max(kv_end, s_win[w][3]);
    }
    kv_start &= ~(SG_BK - 1u);

    SagePack pk = sage_pack(m, heads, kv_heads);
    u32 slab = (q0 >> 4u) + warp, slabs = pk.rows >> 4u;
    u32 q_reg[SA_QR > 0u ? SA_QR : 1u][4] = {};
    float dq0 = 0.0f, dq1 = 0.0f;
    if (slab < slabs) {
        const uint4* qp = reinterpret_cast<const uint4*>(pack + pk.q)
                          + (u64(hq) * slabs + slab) * 256u + lane;
#pragma unroll
        for (u32 ks = 0u; ks < 8u; ks++) {
            uint4 v = qp[ks * 32u];
            if (ks < SA_QR) {
                u32* d = q_reg[ks < SA_QR ? ks : 0u];
                d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
            } else {
                s_q[((ks - SA_QR) * SG_WARPS + warp) * 32u + lane] = v;
            }
        }
        const float* qs = reinterpret_cast<const float*>(pack + pk.qs) + u64(hq) * pk.rows;
        dq0 = qs[slab * 16u + g];
        dq1 = qs[slab * 16u + g + 8u];
    }

    u64 kt0 = u64(hkv) * pk.tiles;
    if (kv_start < kv_end) {
        sa_load_k(sk[0], pack, pk, kt0 + kv_start / SG_BK, tid);
        sa_load_v(sv[0], pack, pk, kt0 + kv_start / SG_BK, tid);
        sage_commit();
    }
    float o[32][4] = {};
    float m0 = SA_NEG, m1 = SA_NEG, l0 = 0.0f, l1 = 0.0f;
    u32 buf = 0u;
    for (u32 k0 = kv_start; k0 < kv_end; k0 += SG_BK, buf ^= 1u) {
        sage_wait0();
        prim::block_sync();
        bool more = k0 + SG_BK < kv_end;
        u64 next = kt0 + k0 / SG_BK + 1u;
        if (more) {
            sa_load_v(sv[buf ^ 1u], pack, pk, next, tid);
            if constexpr (SA_KS == 2u) sa_load_k(sk[buf ^ 1u], pack, pk, next, tid);
            sage_commit();
        }
        u32 w_lo = s_win[warp][0], w_hi = s_win[warp][3];
        bool on = w_lo < w_hi && k0 + SG_BK > w_lo && k0 < w_hi;
        float sc[8][4];
        if (on) {
            const SageK& kt = sk[SA_KS == 2u ? buf : 0u];
            int acc[8][4] = {};
            sa_qk(acc, q_reg, s_q, kt, warp, lane);
#pragma unroll
            for (u32 nt = 0u; nt < 8u; nt++) {
                float2 dk = *reinterpret_cast<const float2*>(&kt.ksc[nt * 8u + 2u * t]);
                sc[nt][0] = float(acc[nt][0]) * (dq0 * dk.x);
                sc[nt][1] = float(acc[nt][1]) * (dq0 * dk.y);
                sc[nt][2] = float(acc[nt][2]) * (dq1 * dk.x);
                sc[nt][3] = float(acc[nt][3]) * (dq1 * dk.y);
            }
        }
        if constexpr (SA_KS == 1u) {
            // Every warp is done with the one K tile.
            prim::block_sync();
            if (more) {
                sa_load_k(sk[0], pack, pk, next, tid);
                sage_commit();
            }
        }
        if (!on) continue;
        const SageV& s = sv[buf];
        if (k0 < s_win[warp][1] || k0 + SG_BK > s_win[warp][2]) {
            u32 r0 = warp * 16u + g;
            u32 f0 = s_from[r0], e0 = s_to[r0], f1 = s_from[r0 + 8u], e1 = s_to[r0 + 8u];
#pragma unroll
            for (u32 nt = 0u; nt < 8u; nt++) {
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) {
                    u32 kp = k0 + nt * 8u + 2u * t + (j & 1u);
                    bool in = (j < 2u) ? (kp >= f0 && kp < e0) : (kp >= f1 && kp < e1);
                    sc[nt][j] = in ? sc[nt][j] : SA_NEG;
                }
            }
        }
        float x0 = SA_NEG, x1 = SA_NEG;
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) {
            x0 = fmaxf(x0, fmaxf(sc[nt][0], sc[nt][1]));
            x1 = fmaxf(x1, fmaxf(sc[nt][2], sc[nt][3]));
        }
        x0 = fmaxf(m0, sa_quad(x0, false));
        x1 = fmaxf(m1, sa_quad(x1, false));
        // Keep a stale max until scores pass it by 2^R.
        x0 = (x0 > m0 + float(SAGE_RESCALE)) ? x0 : m0;
        x1 = (x1 > m1 + float(SAGE_RESCALE)) ? x1 : m1;
        if (__any_sync(0xffffffffu, x0 > m0)) {
            float a = (m0 > SA_CUT) ? sa_exp2(m0 - x0) : 0.0f;
#pragma unroll
            for (u32 dt = 0u; dt < 32u; dt++) { o[dt][0] *= a; o[dt][1] *= a; }
            l0 *= a;
        }
        if (__any_sync(0xffffffffu, x1 > m1)) {
            float a = (m1 > SA_CUT) ? sa_exp2(m1 - x1) : 0.0f;
#pragma unroll
            for (u32 dt = 0u; dt < 32u; dt++) { o[dt][2] *= a; o[dt][3] *= a; }
            l1 *= a;
        }
        m0 = x0;
        m1 = x1;
        float b0 = (x0 > SA_CUT) ? x0 - SA_PEXP : 1e30f, b1 = (x1 > SA_CUT) ? x1 - SA_PEXP : 1e30f;
        float s0 = 0.0f, s1 = 0.0f;
#ifdef SAGE_PV_BF16
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) {
            sc[nt][0] = sa_exp2(sc[nt][0] - b0);
            sc[nt][1] = sa_exp2(sc[nt][1] - b0);
            sc[nt][2] = sa_exp2(sc[nt][2] - b1);
            sc[nt][3] = sa_exp2(sc[nt][3] - b1);
            s0 += sc[nt][0] + sc[nt][1];
            s1 += sc[nt][2] + sc[nt][3];
        }
        sa_pv(o, sc, s, lane);
#else
        // Tokens 2t, 2t+1, 2t+8, 2t+9 share one A register.
        u32 pa[2][4];
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) {
            float p0 = sa_exp2(sc[nt][0] - b0), p1 = sa_exp2(sc[nt][1] - b0);
            float p2 = sa_exp2(sc[nt][2] - b1), p3 = sa_exp2(sc[nt][3] - b1);
            u32 c0 = mma::f2_e4m3x2(p0, p1), c1 = mma::f2_e4m3x2(p2, p3);
#ifdef SAGE_L_CODES
            s0 += sa_e4m3_sum(c0);
            s1 += sa_e4m3_sum(c1);
#else
            s0 += p0 + p1;
            s1 += p2 + p3;
#endif
            u32 ri = nt & 2u, sh = (nt & 1u) << 4u, ks = nt >> 2u;
            pa[ks][ri] = (sh != 0u) ? (pa[ks][ri] | (c0 << sh)) : c0;
            pa[ks][ri + 1u] = (sh != 0u) ? (pa[ks][ri + 1u] | (c1 << sh)) : c1;
        }
        sa_pv<0u>(o, pa[0], s, lane);
        sa_pv<1u>(o, pa[1], s, lane);
#endif
        l0 += sa_quad(s0, true);
        l1 += sa_quad(s1, true);
    }

    sa_tile(m, heads, kv_heads, hq, qt);
    u32 r0 = qt * SG_BQ + warp * 16u + g, r1 = r0 + 8u;
    float i0 = (l0 > 0.0f) ? 1.0f / l0 : 0.0f, i1 = (l1 > 0.0f) ? 1.0f / l1 : 0.0f;
#ifdef SAGE_XPRE
    sa_xpre(o, i0, i1, r0 < m, r1 < m, reinterpret_cast<u8*>(out), m, qt, hq, heads);
    return;
#endif
    SageOut* p0 = out + (u64(r0) * heads + hq) * SG_D + 2u * t;
    SageOut* p1 = out + (u64(r1) * heads + hq) * SG_D + 2u * t;
#pragma unroll
    for (u32 dt = 0u; dt < 32u; dt++) {
        if (r0 < m) mma::store_e2(p0 + dt * 8u, o[dt][0] * i0, o[dt][1] * i0);
        if (r1 < m) mma::store_e2(p1 + dt * 8u, o[dt][2] * i1, o[dt][3] * i1);
    }
#else
    (void)pack; (void)bounds; (void)out; (void)m; (void)heads; (void)kv_heads;
    __trap();
#endif
}

#endif  // defined(TESSERA_CUDA)
