// Shared prefill MMA, async copy, and epilogue store helpers.

#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include "linear_util.cuh"

#ifndef TESSERA_PREFILL_UTIL_CUH
#define TESSERA_PREFILL_UTIL_CUH

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
TESSERA_FN void prefill_cp4(void* smem, const void* gmem, bool pred) {
#if __CUDA_ARCH__ >= 800
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    if (pred) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(gmem));
    else *reinterpret_cast<u32*>(smem) = 0u;
#else
    *reinterpret_cast<u32*>(smem) = pred ? *reinterpret_cast<const u32*>(gmem) : 0u;
#endif
}
TESSERA_FN void prefill_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
    mma::mma_staged_m16n8k16(d, a, b);
}

TESSERA_FN void prefill_st_l2_4(mma::y_t* p, float4 v) {
#if defined(Y_BF16)
    u32 lo = mma::f32x2_to_bf16x2(v.x, v.y);
    u32 hi = mma::f32x2_to_bf16x2(v.z, v.w);
    *reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);
#else
    *reinterpret_cast<float4*>(p) = v;
#endif
}
TESSERA_FN void prefill_st_cs4(mma::y_t* p, float4 v) {
#if defined(Y_BF16)
    u32 lo = mma::f32x2_to_bf16x2(v.x, v.y);
    u32 hi = mma::f32x2_to_bf16x2(v.z, v.w);
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(lo), "r"(hi));
#else
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#endif
}
TESSERA_FN void prefill_epi_st4(
    mma::y_t* out, const mma::o_t* other, u64 off, const float b[4], float4 v, u32 mode) {
    float vals[4] = {v.x, v.y, v.z, v.w};
    if (mode != 0u) matmul::apply_epi4(other, off, b, vals, mode);
    prefill_st_cs4(out + off, make_float4(vals[0], vals[1], vals[2], vals[3]));
}

template <u32 NI, u32 MI, u32 STRIDE, u32 PASS_ROWS, u32 DR_STEP, u32 OUT_MODE, bool SPLIT, u32 PASSES = 2u>
TESSERA_FN void prefill_store_2pass(
    float (*out_sm)[STRIDE],
    const float acc[NI][MI][4],
    const mma::o_t* other,
    const u8* bias_p,
    mma::y_t* out,
    u32 m,
    u32 n,
    u32 r0,
    u32 n0,
    u32 p,
    u32 wm,
    u32 n_base,
    u32 g,
    u32 t,
    u32 sr,
    u32 sc4,
    u32 mode) {
    u32 col = n0 + sc4;
    float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (OUT_MODE == 2u && !SPLIT) {
        if (col < n && mode != 0u) {
            u32 code = epi::code(mode);
            if (code == EPI_BIAS_ADD) matmul::load_b4(bias_p, col, epi::bias_bf16(mode), b);
            else if (epi::per_col(code)) mma::load_o4(other + col, b);
        }
    }
#pragma unroll 1
    for (u32 pass = 0u; pass < PASSES; pass++) {
        prim::block_sync();
        bool mine = (PASSES == 2u) ? ((wm >> 1u) == pass) : (wm == pass);
        if (mine) {
            u32 ro = (PASSES == 2u) ? ((wm & 1u) * (MI << 3u)) : 0u;
#pragma unroll
            for (u32 ni = 0u; ni < NI; ni++) {
                u32 c0 = n_base + (ni << 4u) + g, c1 = c0 + 8u;
#pragma unroll
                for (u32 mi = 0u; mi < MI; mi++) {
                    u32 lr = ro + (mi << 3u) + (t << 1u);
                    out_sm[lr][c0] = acc[ni][mi][0];
                    out_sm[lr][c1] = acc[ni][mi][2];
                    out_sm[lr + 1u][c0] = acc[ni][mi][1];
                    out_sm[lr + 1u][c1] = acc[ni][mi][3];
                }
            }
        }
        prim::block_sync();
#pragma unroll 1
        for (u32 dr = 0u; dr < PASS_ROWS; dr += DR_STEP) {
            u32 row = r0 + pass * PASS_ROWS + sr + dr;
            if (row < m && col < n) {
                float4 v = *reinterpret_cast<const float4*>(&out_sm[sr + dr][sc4]);
                u64 off = u64(SPLIT ? (p * m + row) : row) * n + col;
                if constexpr (SPLIT) {
                    prefill_st_l2_4(out + off, v);
                } else if constexpr (OUT_MODE == 0u) {
                    prefill_st_cs4(out + off, v);
                } else if constexpr (OUT_MODE == 1u) {
                    v.x = epi::apply(v.x, EPI_SIGMOID, 0.0f);
                    v.y = epi::apply(v.y, EPI_SIGMOID, 0.0f);
                    v.z = epi::apply(v.z, EPI_SIGMOID, 0.0f);
                    v.w = epi::apply(v.w, EPI_SIGMOID, 0.0f);
                    prefill_st_cs4(out + off, v);
                } else {
                    prefill_epi_st4(out, other, off, b, v, mode);
                }
            }
        }
    }
}

#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

TESSERA_FN void prefill_ldm4_off(u32 (&r)[4], u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

#if defined(TESSERA_MX8_128_OPS_CUH)

using PrefillMx8Idx = matmul::Mx8Idx;

template <bool N16>
TESSERA_FN PrefillMx8Idx prefill_mx8_make_idx(u32 k) {
    return matmul::mx8_make_idx<N16>(k);
}

constexpr bool PREFILL_W_CA = false;

template <bool FULL, bool FIRST, bool ODD_S, bool W_CA = PREFILL_W_CA>
TESSERA_FN void prefill_mx8_cp_carry(
    u32 (*sw_st)[20], const u8* w, u32 n, u32 k, u32 n0, u32 row_bytes, u32 tid, u32 s) {
    matmul::mx8_cp_carry<FULL, FIRST, ODD_S, W_CA>(sw_st, w, n, k, n0, row_bytes, tid, s);
}

TESSERA_FN bool prefill_mx8_need_carry_even(u32 nxt_s, u32 k, u32 tid) {
    return matmul::mx8_need_carry_even(nxt_s, k, tid);
}

TESSERA_FN void prefill_mx8_carry_u4(u32 (*dst)[20], const u32 (*src)[20], u32 tid, bool cond) {
    matmul::mx8_carry_u4(dst, src, tid, cond);
}

template <u32 QN, u32 PAR, u16 BB0, u16 BB1, u32 SXS_STRIDE = 1u, bool DO_CARRY = false>
TESSERA_FN void prefill_mx8_compute_k64_shfl(
    const u32 (*sw_st)[20], u32 (*sw_nxt)[20], const u32 (*sx_st)[16], const u32* sxs,
    u32 s, const PrefillMx8Idx& idx, float acc[2][QN * 2u][4], bool do_cy = false) {
    matmul::mx8_compute_k64_shfl<QN, PAR, BB0, BB1, SXS_STRIDE, DO_CARRY>(
        sw_st, sw_nxt, sx_st, sxs, s, idx, acc, do_cy);
}

#endif

template <bool X_EVICT>
TESSERA_FN void prefill_mx8_ld_bf16(const u16* p, bool ok, uint4& h0, uint4& h1) {
    h0 = make_uint4(0u, 0u, 0u, 0u); h1 = h0;
    if (ok) {
        if constexpr (X_EVICT) {
            h0 = __ldcs(reinterpret_cast<const uint4*>(p)); h1 = __ldcs(reinterpret_cast<const uint4*>(p + 8u));
        } else {
            h0 = *reinterpret_cast<const uint4*>(p); h1 = *reinterpret_cast<const uint4*>(p + 8u);
        }
    }
}

TESSERA_FN void prefill_mx8_cvt_bf16(uint4 h0, uint4 h1, bool ok, uint4& q, u32& e) {
    u32 m0 = lu_bmax_nan(lu_bmax_nan(h0.x & 0x7FFF7FFFu, h0.y & 0x7FFF7FFFu), lu_bmax_nan(h0.z & 0x7FFF7FFFu, h0.w & 0x7FFF7FFFu));
    u32 m1 = lu_bmax_nan(lu_bmax_nan(h1.x & 0x7FFF7FFFu, h1.y & 0x7FFF7FFFu), lu_bmax_nan(h1.z & 0x7FFF7FFFu, h1.w & 0x7FFF7FFFu));
    u32 m2 = lu_bmax_nan(m0, m1), uam = max(m2 & 0xFFFFu, m2 >> 16u);
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    e = 127u; q = make_uint4(0u, 0u, 0u, 0u);
    if (ok) {
        float inv = 1.0f;
        e = (uam > 0x7F80u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam << 16u), inv);
        q = make_uint4(lu_bf4_e4m3(h0.x, h0.y, inv), lu_bf4_e4m3(h0.z, h0.w, inv), lu_bf4_e4m3(h1.x, h1.y, inv), lu_bf4_e4m3(h1.z, h1.w, inv));
    }
}

template <bool X_EVICT>
TESSERA_FN void prefill_mx8_q_f32(const float* fp, bool ok, uint4& q, u32& e) {
    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), v1 = v0, v2 = v0, v3 = v0;
    if (ok) {
        if constexpr (X_EVICT) {
            v0 = __ldcs(reinterpret_cast<const float4*>(fp)); v1 = __ldcs(reinterpret_cast<const float4*>(fp + 4u));
            v2 = __ldcs(reinterpret_cast<const float4*>(fp + 8u)); v3 = __ldcs(reinterpret_cast<const float4*>(fp + 12u));
        } else {
            v0 = *reinterpret_cast<const float4*>(fp); v1 = *reinterpret_cast<const float4*>(fp + 4u);
            v2 = *reinterpret_cast<const float4*>(fp + 8u); v3 = *reinterpret_cast<const float4*>(fp + 12u);
        }
    }
    u32 uam = max(max(lu_f4_umax(v0), lu_f4_umax(v1)), max(lu_f4_umax(v2), lu_f4_umax(v3)));
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    e = 127u; q = make_uint4(0u, 0u, 0u, 0u);
    if (ok) {
        float inv = 1.0f;
        e = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
        q = make_uint4(lu_f4_e4m3(v0, inv), lu_f4_e4m3(v1, inv), lu_f4_e4m3(v2, inv), lu_f4_e4m3(v3, inv));
    }
}

#endif

}  // namespace

#endif
#endif  // TESSERA_PREFILL_UTIL_CUH
