// Shared Blackwell 128x128 MXFP8 carry-over, MMA, and streaming epilogue helpers.

#include <tessera/1/core>
#include <tessera/1/mma>
#include <tessera/1/matmul>

#ifndef TESSERA_MX8_128_OPS_CUH
#define TESSERA_MX8_128_OPS_CUH

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

namespace tessera {
namespace matmul {

struct Mx8Idx { u32 tid, wm, g, t, n_base, m_base, odd_g, lb_row, lb_half; };

template <bool N16>
TESSERA_FN Mx8Idx mx8_make_idx(u32 k) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = N16 ? (warp >> 3u) : (warp >> 2u), wn = N16 ? (warp & 7u) : (warp & 3u);
    return {tid, wm, g, t, N16 ? (wn << 4u) : (wn << 5u), N16 ? (wm << 7u) : (wm << 6u),
            (((k >> 8u) & 1u) & (g & 1u)) << 3u, ((lane >> 4u) << 3u) | (lane & 7u), (lane >> 3u) & 1u};
}

TESSERA_FN void mx8_ldm4_off(u32 (&r)[4], u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

template <bool FULL, bool W_CA = false>
TESSERA_FN void mx8_cp16_w(void* dst, const void* src, bool ok) {
    u32 a = static_cast<u32>(__cvta_generic_to_shared(dst));
    if constexpr (FULL) {
        if constexpr (W_CA) asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
        else asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(a), "l"(src));
    } else if (ok) {
        if constexpr (W_CA) asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
        else asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(a), "l"(src));
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}

// Coalesced 4.125-chunk carry-over weight load (K % 256 == 0).
template <bool FULL, bool FIRST, bool ODD_S, bool W_CA = false>
TESSERA_FN void mx8_cp_carry(
    u32 (*sw_st)[20], const u8* w, u32 n, u32 k, u32 n0, u32 row_bytes, u32 tid, u32 s) {
    u64 s_off = u64(s) * 66ull;
    u32 wr = tid >> 2u, wc = tid & 3u, c_off = 4u + (wc << 2u);
    u64 c_add = u64(wc + 1u) << 4u;
    auto cp_new = [&](u32 r) {
        bool ok = FULL || (n0 + r < n);
        u32 row = ok ? (n0 + r) : 0u;
        u64 a = (u64(row) * row_bytes + s_off) & ~15ull;
        mx8_cp16_w<FULL, W_CA>(&sw_st[r][c_off], w + a + c_add, ok);
    };
    cp_new(wr);
    cp_new(wr + 64u);
    if constexpr (!ODD_S) {
        if constexpr (FIRST) {
            if (tid < 128u) {
                bool ok = FULL || (n0 + tid < n);
                u32 row = ok ? (n0 + tid) : 0u;
                u64 a = (u64(row) * row_bytes + s_off) & ~15ull;
                mx8_cp16_w<FULL, W_CA>(&sw_st[tid][0], w + a, ok);
            }
        } else if ((s & 3u) == 0u && tid < 128u) {
            u32 c0_sm = (((k >> 8u) & 1u) & (tid & 1u)) << 2u;
            if ((s & 7u) == c0_sm) {
                bool ok = FULL || (n0 + tid < n);
                u32 row = ok ? (n0 + tid) : 0u;
                u64 a = (u64(row) * row_bytes + s_off) & ~15ull;
                mx8_cp16_w<FULL, W_CA>(&sw_st[tid][0], w + a, ok);
            }
        }
    }
    cp_commit();
}

TESSERA_FN bool mx8_need_carry_even(u32 nxt_s, u32 k, u32 tid) {
    u32 c0_sm = (((k >> 8u) & 1u) & (tid & 1u)) << 2u;
    return (nxt_s & 7u) != c0_sm;
}

TESSERA_FN void mx8_carry_u4(u32 (*dst)[20], const u32 (*src)[20], u32 tid, bool cond) {
    if (cond) *reinterpret_cast<uint4*>(&dst[tid][0]) = *reinterpret_cast<const uint4*>(&src[tid][16]);
}

// Loads MXFP8 A fragment and raw scale words.
template <u32 SH>
TESSERA_FN void mx8_load_fa_sc(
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
TESSERA_FN void mx8_run_k32_shfl(
    const u32 (*sw_st)[20], u32 (*sw_nxt)[20], const u32 (*sx_st)[16], const u32* sxs,
    u32 w0, u32& sc_next, const Mx8Idx& idx, float acc[2][QN * 2u][4], bool do_cy) {
    u32 fa[2][4], r0_lo[2], r1_lo[2], r0_hi[2], r1_hi[2];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 nr0 = idx.n_base + (ni << 4u) + idx.g, nr1 = nr0 + 8u;
        mx8_load_fa_sc<SH>(sw_st[nr0], sw_st[nr1], w0 + idx.t, fa[ni], r0_lo[ni], r1_lo[ni], r0_hi[ni], r1_hi[ni]);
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
        &sx_st[idx.m_base + idx.lb_row][swiz<16u>(idx.lb_row, C_BASE | idx.lb_half)]));
    u32 fb[4];
#pragma unroll
    for (u32 q = 0u; q < QN; q++) {
        mx8_ldm4_off(fb, sx_base + (q << 10u));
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
TESSERA_FN void mx8_compute_k64_shfl(
    const u32 (*sw_st)[20], u32 (*sw_nxt)[20], const u32 (*sx_st)[16], const u32* sxs,
    u32 s, const Mx8Idx& idx, float acc[2][QN * 2u][4], bool do_cy = false) {
    u32 rem = (((s & 7u) << 1u) + idx.odd_g) & 15u, w0 = rem >> 2u;
    constexpr u32 SH0 = (PAR == 0u) ? 8u : 24u, SH1 = (PAR == 0u) ? 16u : 0u, W1_ADD = (PAR == 0u) ? 8u : 9u;
    u32 sc_next = 0u;
    mx8_run_k32_shfl<QN, SH0, 0u, BB0, SXS_STRIDE, false>(sw_st, sw_nxt, sx_st, sxs, w0, sc_next, idx, acc, false);
    mx8_run_k32_shfl<QN, SH1, 2u, BB1, SXS_STRIDE, DO_CARRY>(sw_st, sw_nxt, sx_st, sxs, w0 + W1_ADD, sc_next, idx, acc, do_cy);
}

// Stages NIxMI accumulator fragments into shared memory rows.
template <u32 NI, u32 OS, u32 MI>
TESSERA_FN void stage_out_128(
    float (*sm)[OS], const float acc[NI][MI][4], u32 ro, u32 nb, u32 lane) {
    u32 g = lane >> 2u, t = lane & 3u;
#pragma unroll
    for (u32 ni = 0u; ni < NI; ni++) {
        u32 c0 = nb + (ni << 4u) + g, c1 = c0 + 8u;
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) {
            u32 r = ro + (mi << 3u) + (t << 1u);
            sm[r][c0] = acc[ni][mi][0]; sm[r][c1] = acc[ni][mi][2];
            sm[r + 1u][c0] = acc[ni][mi][1]; sm[r + 1u][c1] = acc[ni][mi][3];
        }
    }
}

#if defined(Y_BF16)
// One-pass 128x128 BF16 epilogue with streaming 16B stores.
TESSERA_FN void store_1pass_bf16(
    u32 (*out_u32)[68], const float acc[2][8][4], mma::y_t* out,
    u32 m, u32 n, u32 r0, u32 n0, u32 tid) {
    prim::block_sync();
    u32 odd = (tid >> 2u) & 1u, sel = odd ? 0x7632u : 0x5410u;
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 hc0 = ((tid & 96u) >> 1u) + (ni << 3u) + ((tid & 24u) >> 3u);
#pragma unroll
        for (u32 mi = 0u; mi < 8u; mi++) {
            u32 lr = ((tid & 128u) >> 1u) + (mi << 3u) + ((tid & 3u) << 1u) + odd;
            u32 p0 = mma::f32x2_to_bf16x2(acc[ni][mi][0], acc[ni][mi][1]);
            u32 p1 = mma::f32x2_to_bf16x2(acc[ni][mi][2], acc[ni][mi][3]);
            u32 q0 = __shfl_xor_sync(0xFFFFFFFFu, p0, 4u);
            u32 q1 = __shfl_xor_sync(0xFFFFFFFFu, p1, 4u);
            out_u32[lr][hc0] = odd ? __byte_perm(q0, p0, sel) : __byte_perm(p0, q0, sel);
            out_u32[lr][hc0 + 4u] = odd ? __byte_perm(q1, p1, sel) : __byte_perm(p1, q1, sel);
        }
    }
    prim::block_sync();
    u32 sr = tid >> 4u, sc4 = (tid & 15u) << 2u, col = n0 + (sc4 << 1u);
    if (col < n) {
#pragma unroll 1
        for (u32 dr = 0u; dr < 128u; dr += 16u) {
            u32 row = r0 + sr + dr;
            if (row < m) {
                uint4 v = *reinterpret_cast<const uint4*>(&out_u32[sr + dr][sc4]);
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(out + u64(row) * n + col), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
            }
        }
    }
}
#endif

}  // namespace matmul
}  // namespace tessera

#endif
#endif  // TESSERA_MX8_128_OPS_CUH
