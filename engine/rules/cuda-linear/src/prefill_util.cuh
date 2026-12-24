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

struct PrefillMx8Idx { u32 tid, wm, g, t, n_base, m_base, odd_g, lb_row, lb_half; };

template <bool N16>
TESSERA_FN PrefillMx8Idx prefill_mx8_make_idx(u32 k) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = N16 ? (warp >> 3u) : (warp >> 2u), wn = N16 ? (warp & 7u) : (warp & 3u);
    return {tid, wm, g, t, N16 ? (wn << 4u) : (wn << 5u), N16 ? (wm << 7u) : (wm << 6u),
            (((k >> 8u) & 1u) & (g & 1u)) << 3u, ((lane >> 4u) << 3u) | (lane & 7u), (lane >> 3u) & 1u};
}

TESSERA_FN void prefill_ldm4_off(u32 (&r)[4], u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

#if __CUDA_ARCH__ == 1200
constexpr bool PREFILL_W_CA = true;
#else
constexpr bool PREFILL_W_CA = false;
#endif

template <bool FULL, bool W_CA = PREFILL_W_CA>
TESSERA_FN void prefill_cp16_w(void* dst, const void* src, bool ok) {
    u32 a = static_cast<u32>(__cvta_generic_to_shared(dst));
    if constexpr (FULL) {
        if constexpr (W_CA) asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
        else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
    } else if (ok) {
        if constexpr (W_CA) asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
        else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}

// Coalesced 4.125-chunk carry-over weight load (K % 256 == 0).
template <bool FULL, bool FIRST, bool ODD_S, bool W_CA = PREFILL_W_CA>
TESSERA_FN void prefill_mx8_cp_carry(
    u32 (*sw_st)[20], const u8* w, u32 n, u32 k, u32 n0, u32 row_bytes, u32 tid, u32 s) {
    u64 s_off = u64(s) * 66ull;
    u32 wr = tid >> 2u, wc = tid & 3u, c_off = 4u + (wc << 2u);
    u64 c_add = u64(wc + 1u) << 4u;
    auto cp_new = [&](u32 r) {
        bool ok = FULL || (n0 + r < n);
        u32 row = ok ? (n0 + r) : 0u;
        u64 a = (u64(row) * row_bytes + s_off) & ~15ull;
        prefill_cp16_w<FULL, W_CA>(&sw_st[r][c_off], w + a + c_add, ok);
    };
    cp_new(wr);
    cp_new(wr + 64u);
    if constexpr (!ODD_S) {
        if constexpr (FIRST) {
            if (tid < 128u) {
                bool ok = FULL || (n0 + tid < n);
                u32 row = ok ? (n0 + tid) : 0u;
                u64 a = (u64(row) * row_bytes + s_off) & ~15ull;
                prefill_cp16_w<FULL, W_CA>(&sw_st[tid][0], w + a, ok);
            }
        } else if ((s & 3u) == 0u && tid < 128u) {
            u32 c0_sm = (((k >> 8u) & 1u) & (tid & 1u)) << 2u;
            if ((s & 7u) == c0_sm) {
                bool ok = FULL || (n0 + tid < n);
                u32 row = ok ? (n0 + tid) : 0u;
                u64 a = (u64(row) * row_bytes + s_off) & ~15ull;
                prefill_cp16_w<FULL, W_CA>(&sw_st[tid][0], w + a, ok);
            }
        }
    }
    matmul::cp_commit();
}

TESSERA_FN bool prefill_mx8_need_carry_even(u32 nxt_s, u32 k, u32 tid) {
    u32 c0_sm = (((k >> 8u) & 1u) & (tid & 1u)) << 2u;
    return (nxt_s & 7u) != c0_sm;
}

TESSERA_FN void prefill_mx8_carry_u4(u32 (*dst)[20], const u32 (*src)[20], u32 tid, bool cond) {
    if (cond) *reinterpret_cast<uint4*>(&dst[tid][0]) = *reinterpret_cast<const uint4*>(&src[tid][16]);
}

// Load MXFP8 A fragment and raw scale words.
template <u32 SH>
TESSERA_FN void prefill_mx8_load_fa_sc(
    const u32* sw0, const u32* sw1, u32 w, u32 (&fa)[4], u32& r0_lo, u32& r1_lo, u32& r0_hi, u32& r1_hi) {
    if constexpr (SH == 0u) {
        fa[0] = sw0[w]; fa[1] = sw1[w]; fa[2] = sw0[w + 4u]; fa[3] = sw1[w + 4u];
        r0_lo = 0u; r1_lo = 0u; r0_hi = 0u; r1_hi = 0u;
    } else {
        u32 a0 = sw0[w], a1 = sw0[w + 1u], b0 = sw1[w], b1 = sw1[w + 1u];
        u32 a4 = sw0[w + 4u], a5 = sw0[w + 5u], b4 = sw1[w + 4u], b5 = sw1[w + 5u];
        r0_lo = a0; r1_lo = b0; r0_hi = a5; r1_hi = b5;
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(a0), "r"(a1), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(b0), "r"(b1), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[2]) : "r"(a4), "r"(a5), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[3]) : "r"(b4), "r"(b5), "n"(SH));
    }
}

// Register-extracted scale broadcast and MMA (NI=2).
template <u32 QN, u32 SH, u32 C_BASE, u16 BB, u32 SXS_STRIDE = 1u, bool DO_CARRY = false>
TESSERA_FN void prefill_mx8_run_k32_shfl(
    const u32 (*sw_st)[20], u32 (*sw_nxt)[20], const u32 (*sx_st)[16], const u32* sxs,
    u32 w0, u32& sc_next, const PrefillMx8Idx& idx, float acc[2][QN * 2u][4], bool do_cy) {
    u32 fa[2][4], r0_lo[2], r1_lo[2], r0_hi[2], r1_hi[2];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 nr0 = idx.n_base + (ni << 4u) + idx.g, nr1 = nr0 + 8u;
        prefill_mx8_load_fa_sc<SH>(sw_st[nr0], sw_st[nr1], w0 + idx.t, fa[ni], r0_lo[ni], r1_lo[ni], r0_hi[ni], r1_hi[ni]);
    }
    uint4 cy;
    if constexpr (DO_CARRY) {
        if (do_cy) cy = *reinterpret_cast<const uint4*>(&sw_st[idx.tid][16]);
    }
    u32 sa_pack;
    if constexpr (SH == 0u) {
        u32 sc_all = __shfl_sync(0xFFFFFFFFu, sc_next, (idx.g << 2u) | 3u);
        sa_pack = (idx.t & 1u) ? (sc_all >> 16u) : sc_all;
    } else {
        constexpr u32 B = (SH == 8u) ? 0u : ((SH == 16u) ? 1u : 2u);
        constexpr u32 SEL = B | ((4u + B) << 4u);
        u32 sc_lo = __byte_perm(r0_lo[0], r0_lo[1], SEL);
        u32 sc_hi = __byte_perm(r1_lo[0], r1_lo[1], SEL);
        u32 sc_hi_u = __shfl_up_sync(0xFFFFFFFFu, sc_hi, 1u);
        sa_pack = (idx.t & 1u) ? sc_hi_u : sc_lo;
        if constexpr (SH == 24u) {
            u32 n_lo = __byte_perm(r0_hi[0], r0_hi[1], 0x0073u);
            u32 n_hi = __byte_perm(r1_hi[0], r1_hi[1], 0x0073u);
            sc_next = (n_lo & 0xFFFFu) | (n_hi << 16u);
        }
    }
    u32 sx_base = static_cast<u32>(__cvta_generic_to_shared(
        &sx_st[idx.m_base + idx.lb_row][lu_swiz16(idx.lb_row, C_BASE | idx.lb_half)]));
    u32 fb[4];
#pragma unroll
    for (u32 q = 0u; q < QN; q++) {
        prefill_ldm4_off(fb, sx_base + (q << 10u));
        u32 fb0[2] = {fb[0], fb[1]}, fb1[2] = {fb[2], fb[3]};
        u32 sb0 = sxs[(idx.m_base + (q << 4u) + idx.g) * SXS_STRIDE];
        u32 sb1 = sxs[(idx.m_base + (q << 4u) + 8u + idx.g) * SXS_STRIDE];
        mma::mma_mx8(acc[0][q << 1u], fa[0], fb0, sa_pack, sb0, 0u, BB);
        mma::mma_mx8(acc[0][(q << 1u) + 1u], fa[0], fb1, sa_pack, sb1, 0u, BB);
        mma::mma_mx8(acc[1][q << 1u], fa[1], fb0, sa_pack, sb0, 1u, BB);
        mma::mma_mx8(acc[1][(q << 1u) + 1u], fa[1], fb1, sa_pack, sb1, 1u, BB);
    }
    if constexpr (DO_CARRY) {
        if (do_cy) *reinterpret_cast<uint4*>(&sw_nxt[idx.tid][0]) = cy;
    }
}

template <u32 QN, u32 PAR, u16 BB0, u16 BB1, u32 SXS_STRIDE = 1u, bool DO_CARRY = false>
TESSERA_FN void prefill_mx8_compute_k64_shfl(
    const u32 (*sw_st)[20], u32 (*sw_nxt)[20], const u32 (*sx_st)[16], const u32* sxs,
    u32 s, const PrefillMx8Idx& idx, float acc[2][QN * 2u][4], bool do_cy = false) {
    u32 rem = (((s & 7u) << 1u) + idx.odd_g) & 15u, w0 = rem >> 2u;
    constexpr u32 SH0 = (PAR == 0u) ? 8u : 24u, SH1 = (PAR == 0u) ? 16u : 0u, W1_ADD = (PAR == 0u) ? 8u : 9u;
    u32 sc_next = 0u;
    prefill_mx8_run_k32_shfl<QN, SH0, 0u, BB0, SXS_STRIDE, false>(sw_st, sw_nxt, sx_st, sxs, w0, sc_next, idx, acc, false);
    prefill_mx8_run_k32_shfl<QN, SH1, 2u, BB1, SXS_STRIDE, DO_CARRY>(sw_st, sw_nxt, sx_st, sxs, w0 + W1_ADD, sc_next, idx, acc, do_cy);
}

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
