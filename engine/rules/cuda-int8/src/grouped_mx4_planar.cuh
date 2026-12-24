// Planar MXFP4 grouped gate+up+SwiGLU kernel (per-expert [codes, scales]).
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

#ifndef DS41_MX4_GU_BM
#define DS41_MX4_GU_BM 128u
#endif

#if DS41_MX4_GU_BM == 64u
#define DS41_MX4_PL_THR DS41_MX4_THREADS
#define DS41_MX4_PL_MB DS41_MX4_MIN_BLOCKS
#else
#define DS41_MX4_PL_THR DS41_MX4_THREADS_96
#define DS41_MX4_PL_MB DS41_MX4_MIN_BLK_96
#endif

struct alignas(16) mx4_smem_pl64 {
    union {
        struct {
            u32 a_q[2][2][64][16];
            u32 w_q[2][192][16];
            u32 w_s[2][192];
        };
        float ep[64][100];
    };
    u32 a_s[2][64];
    u32 rows[64];
    Mx4Epi epi;
};

struct alignas(16) mx4_smem_pl128 {
    union {
        struct {
            u32 a_q[3][2][128][16];
            u32 w_q[2][192][8][4];
        };
        float ep[64][100];
    };
    u32 rows[128];
    Mx4Epi epi;
};
static_assert(sizeof(mx4_smem_pl64) <= 43520u, "gu96_p64 smem");
static_assert(sizeof(mx4_smem_pl128) <= 99328u, "gu96_p smem");

static __device__ __forceinline__ void mx4_ldm_b4x16_x4(u32 dst[4], const void* ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b4x16_p64 {%0,%1,%2,%3}, [%4];"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "r"(addr));
}

static __device__ __forceinline__ void mx4_mma_bid(
    float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb, u16 bid) {
    const u16 z = 0u;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1"
        ".f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(bid), "h"(z), "r"(sb), "h"(bid), "h"(z));
}

static __device__ __forceinline__ const u8* mx4_pl64_scale(
    u32 tid, u32 n0, u64 s_rb, u32 k_blks, const u8* wg_s, const u8* wu_s, const u8* x_s,
    const u32 (&rows)[64], u32 (&a_s)[2][64]) {
    if (tid < 96u) return wg_s + u64(n0 + tid) * s_rb;
    if (tid < 192u) return wu_s + u64(n0 + tid - 96u) * s_rb;
    u32 xr = tid - 192u, sr = rows[xr];
    if (sr != 0xFFFFFFFFu) return x_s + u64(sr) * mx4_xs_stride(k_blks);
#pragma unroll
    for (u32 s = 0u; s < 2u; s++) a_s[s][xr] = 0x7F7F7F7Fu;
    return nullptr;
}

static __device__ __forceinline__ void mx4_pl64_scwr(
    u32 tid, u32 ks, u32 k_steps, const u8* sp, uint4& s_cur, uint4& s_nxt, u32* w_s, u32* a_s) {
    if (!sp) return;
    u32 sub = ks & 3u;
    u32 sv = (sub == 0u) ? s_cur.x
        : ((sub == 1u) ? s_cur.y : ((sub == 2u) ? s_cur.z : s_cur.w));
    if (tid < 192u) w_s[tid] = sv;
    else a_s[tid - 192u] = sv;
    if (sub == 0u && ks + 4u < k_steps) {
        s_nxt = __ldg(reinterpret_cast<const uint4*>(sp + ((ks + 4u) << 2u)));
    }
    if (sub == 3u) s_cur = s_nxt;
}

struct Mx4PlInit {
    u32 k_steps;
    u64 q_rb;
    const u8 *wg_q, *wu_q, *sp;
    uint4 s_cur, s_nxt;
};

static __device__ __forceinline__ Mx4PlInit mx4_pl64_init(
    u32 tid, u32 k, u32 stride, const Mx4GuTile& tile, const u8* wg, const u8* wu, const u8* x_s,
    const u32 (&rows)[64], u32 (&a_s)[2][64]) {
    u32 k_blks = k >> 5u, k_steps = k_blks >> 2u;
    u64 q_rb = u64(k) >> 1u, s_rb = u64(k_blks), q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(tile.e) * u64(stride) * (q_rb + s_rb);
    const u8 *wg_q = wg + exp_off, *wg_s = wg_q + q_exp;
    const u8 *wu_q = wu + exp_off, *wu_s = wu_q + q_exp;
    const u8* sp = mx4_pl64_scale(tid, tile.n0, s_rb, k_blks, wg_s, wu_s, x_s, rows, a_s);
    uint4 s_cur = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
    if (k_steps > 0u && sp) s_cur = __ldg(reinterpret_cast<const uint4*>(sp));
    return {k_steps, q_rb, wg_q, wu_q, sp, s_cur, s_cur};
}

static __device__ __forceinline__ u64 mx4_evict_last_pol() {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

template <u32 NM>
static __device__ __forceinline__ u32 mx4_pl_mmask(u32 warp_m0, u32 n_tok) {
    u32 m_mask = 0u;
#pragma unroll
    for (u32 mi = 0u; mi < NM; mi++) {
        if (warp_m0 + (mi << 4u) < n_tok) m_mask |= (1u << mi);
    }
    return m_mask;
}

struct Mx4PlA64 {
    const u8* ptr[2];
    u32 off[2];

    __device__ __forceinline__ void cp_hint(u32* aq_st, u32 aoff, u64 pol) const {
#pragma unroll
        for (u32 j = 0u; j < 2u; j++) {
            if (ptr[j]) mx4_dmr_cp16_hint(aq_st + off[j], ptr[j] + aoff, pol);
        }
    }
};

static __device__ __forceinline__ Mx4PlA64 mx4_pl64_init_a(
    u32 tid, u32 k, const u8* x_q, const u32 (&rows)[64], u32 (&a_q)[2][2][64][16]) {
    Mx4PlA64 out = {};
#pragma unroll
    for (u32 j = 0u; j < 2u; j++) {
        u32 u = tid + j * 256u;
        u32 r = u >> 3u, c16 = u & 7u, sr = rows[r];
        out.off[j] = ((c16 >> 2u) << 10u) | (r << 4u) | mx4_swiz16(r, c16 & 3u);
        if (sr != 0xFFFFFFFFu) {
            out.ptr[j] = x_q + u64(sr) * mx4_xq_stride(k) + (c16 << 4u);
        } else {
#pragma unroll
            for (u32 s = 0u; s < 2u; s++) {
                *reinterpret_cast<uint4*>(&a_q[s][0][0][0] + out.off[j]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    return out;
}

// Quantizes 16 floats to MXFP8 and writes with evict-first hint.
static __device__ __forceinline__ void mx4_pl_q16(
    const float4* src, u8* oq, u8* os, u64 s_row, u32 col, u32 n, u32 blk, u32 sub, bool ok,
    u64 ef) {
    float4 v[4] = {};
    u32 uam = 0u;
    if (ok) {
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            v[j] = src[j];
            uam = max(uam, mx4_u4(v[j]));
        }
    }
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    if (!ok) return;
    float inv = 1.0f;
    u32 sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
    uint4 pk = make_uint4(mx4_pack4(v[0], inv), mx4_pack4(v[1], inv),
                          mx4_pack4(v[2], inv), mx4_pack4(v[3], inv));
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(oq + s_row * u64(n) + u64(col)), "r"(pk.x), "r"(pk.y), "r"(pk.z),
                    "r"(pk.w), "l"(ef)
                 : "memory");
    if (sub == 0u) os[s_row * u64(n >> 5u) + u64(blk)] = static_cast<u8>(sc);
}

template <u32 NH>
static __device__ __forceinline__ void mx4_pl_st_swiglu(
    float* dst, const float acc[NH * 2u][4], u32 idx, float lim) {
#pragma unroll
    for (u32 ni = 0u; ni < NH; ni++) {
        float v0 = mx4_swiglu(acc[ni][idx], acc[ni + NH][idx], lim);
        float v1 = mx4_swiglu(acc[ni][idx + 1u], acc[ni + NH][idx + 1u], lim);
        *reinterpret_cast<float2*>(dst + (ni << 3u)) = make_float2(v0, v1);
    }
}

// SwiGLU and MXFP8 epilogue for BM=64/128 BN=96/128 kernels.
template <u32 NM, u32 NH, u32 BN = 96u>
static __device__ __forceinline__ void mx4_gu96_epi(
    float (&ep_sm)[64][BN + 4u], const float acc[NM][NH * 2u][4], const volatile Mx4Epi* ep,
    u32 m_mask) {
    constexpr u32 PASSES = NM >> 1u;
    u8 *oq = static_cast<u8*>(ep->out_ptr), *os = static_cast<u8*>(ep->out_s_ptr);
    u32 e_start = ep->start, e_ntok = ep->n_tok, e_m0 = ep->m0, e_n0 = ep->n0, e_n = ep->n;
    float e_lim = ep->swiglu_lim;
    u32 tid = mx4_fresh_tid(), warp = tid >> 5u, lane = tid & 31u;
    u32 wm = (BN == 128u) ? (warp >> 3u) : ((NH == 3u) ? (warp >> 2u) : ((warp >= 6u) ? 1u : 0u));
    u32 wn = (BN == 128u) ? (warp & 7u) : ((NH == 3u) ? (warp & 3u) : (warp - wm * 6u));
    u32 g = lane >> 2u, t4 = lane & 3u;
    u32 c_base = wn * (NH << 3u) + (t4 << 1u);
    u64 ef = mx4_evict_pol();
    prim::block_sync();
#pragma unroll
    for (u32 hp = 0u; hp < PASSES; hp++) {
#pragma unroll
        for (u32 d = 0u; d < 2u; d++) {
            u32 mi = (hp << 1u) | d;
            if ((m_mask >> mi) & 1u) {
                u32 lr0 = (wm << 5u) + (d << 4u) + g;
                u32 t_r0 = e_m0 + ((wm * NM + mi) << 4u) + g;
                if (t_r0 < e_ntok) mx4_pl_st_swiglu<NH>(&ep_sm[lr0][c_base], acc[mi], 0u, e_lim);
                if (t_r0 + 8u < e_ntok) {
                    mx4_pl_st_swiglu<NH>(&ep_sm[lr0 + 8u][c_base], acc[mi], 2u, e_lim);
                }
            }
        }
        prim::block_sync();
        if constexpr (BN == 128u) {
            u32 rr = tid >> 3u, u = tid & 7u, blk = u >> 1u, sub = u & 1u;
            u32 col0 = (blk << 5u) + (sub << 4u);
            u32 t_r = (PASSES == 1u)
                ? (e_m0 + rr)
                : (e_m0 + ((((rr >> 5u) << 2u) + (hp << 1u) + ((rr >> 4u) & 1u)) << 4u)
                   + (rr & 15u));
            mx4_pl_q16(reinterpret_cast<const float4*>(&ep_sm[rr][col0]), oq, os,
                       u64(e_start + t_r), e_n0 + col0, e_n, (e_n0 >> 5u) + blk, sub,
                       t_r < e_ntok, ef);
            if (PASSES > 1u && hp == 0u) prim::block_sync();
        } else if constexpr (PASSES == 1u) {
            if (tid < 192u) {
                u32 r0 = tid / 6u, u = tid - r0 * 6u, blk = u >> 1u, sub = u & 1u;
                u32 col0 = (blk << 5u) + (sub << 4u);
#pragma unroll
                for (u32 p = 0u; p < 2u; p++) {
                    u32 rr = r0 + (p << 5u), t_r = e_m0 + rr;
                    mx4_pl_q16(reinterpret_cast<const float4*>(&ep_sm[rr][col0]), oq, os,
                               u64(e_start + t_r), e_n0 + col0, e_n, (e_n0 >> 5u) + blk, sub,
                               t_r < e_ntok, ef);
                }
            }
        } else {
            u32 rr = tid / 6u, u = tid - rr * 6u, blk = u >> 1u, sub = u & 1u;
            u32 col0 = (blk << 5u) + (sub << 4u);
            u32 t_r = e_m0 + ((((rr >> 5u) << 2u) + (hp << 1u) + ((rr >> 4u) & 1u)) << 4u)
                + (rr & 15u);
            mx4_pl_q16(reinterpret_cast<const float4*>(&ep_sm[rr][col0]), oq, os,
                       u64(e_start + t_r), e_n0 + col0, e_n, (e_n0 >> 5u) + blk, sub,
                       t_r < e_ntok, ef);
            if (hp == 0u) prim::block_sync();
        }
    }
}

template <bool BOTH>
static __device__ __forceinline__ void mx4_gu64_comp(
    const mx4_smem_pl64& sm, u32 st, u32 wm, u32 wn24, u32 g, u32 a_ld_r, u32 half_c,
    u32 sa_off, u32 wr_ld0, u32 wr_ld1, float acc[2][6][4]) {
    u32 sa0 = sm.a_s[st][(wm << 5u) + sa_off];
    u32 sa1 = BOTH ? sm.a_s[st][(wm << 5u) + 16u + sa_off] : 0x7F7F7F7Fu;
    u32 swp[6];
#pragma unroll
    for (u32 i = 0u; i < 3u; i++) {
        swp[i] = sm.w_s[st][wn24 + (i << 3u) + g];
        swp[i + 3u] = sm.w_s[st][96u + wn24 + (i << 3u) + g];
    }
#pragma unroll
    for (u32 sb = 0u; sb < 4u; sb++) {
        u32 kh = sb >> 1u, cb = (sb & 1u) << 1u, af0[4], af1[4], wq0[4], wq1[2];
        u32 r0 = (wm << 5u) + a_ld_r;
        mma::ldmatrix_x4(af0, &sm.a_q[st][kh][r0][mx4_swiz16(r0, cb | half_c)]);
        if constexpr (BOTH) {
            u32 r1 = r0 + 16u;
            mma::ldmatrix_x4(af1, &sm.a_q[st][kh][r1][mx4_swiz16(r1, cb | half_c)]);
        }
        mma::ldmatrix_x4(wq0, &sm.w_q[st][wr_ld0][mx4_swiz16(wr_ld0, sb)]);
        mma::ldmatrix_x2(wq1, &sm.w_q[st][wr_ld1][mx4_swiz16(wr_ld1, sb)]);
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 bw[2];
            mx4_dmr_b_frag(wq0[ni], bw);
            mx4_mma_bid(acc[0][ni], af0, bw, sa0, swp[ni], u16(sb));
            if constexpr (BOTH) mx4_mma_bid(acc[1][ni], af1, bw, sa1, swp[ni], u16(sb));
        }
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            u32 bw[2];
            mx4_dmr_b_frag(wq1[ni], bw);
            mx4_mma_bid(acc[0][ni + 4u], af0, bw, sa0, swp[ni + 4u], u16(sb));
            if constexpr (BOTH) mx4_mma_bid(acc[1][ni + 4u], af1, bw, sa1, swp[ni + 4u], u16(sb));
        }
    }
}

// 2-stage BM=64 BN=96 planar gate+up+SwiGLU with L2::256B weights.
static __device__ __forceinline__ void mx4_guq_bn96p64_body(
    const u8* x_q, u32 k, const Mx4GuTile& tile, Mx4PlInit& p, mx4_smem_pl64& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = warp >> 2u, wn = warp & 3u;
    u32 m_mask = mx4_pl_mmask<2u>(tile.m0 + (wm << 5u), tile.n_tok);
    u32 wr0 = tid >> 2u, wc0 = tid & 3u, wsw = mx4_swiz16(wr0, wc0);
    const u8* wp[3] = {
        p.wg_q + u64(tile.n0 + wr0) * p.q_rb + (wc0 << 4u),
        (wr0 < 32u ? (p.wg_q + u64(tile.n0 + wr0 + 64u) * p.q_rb)
                   : (p.wu_q + u64(tile.n0 + wr0 - 32u) * p.q_rb)) + (wc0 << 4u),
        p.wu_q + u64(tile.n0 + wr0 + 32u) * p.q_rb + (wc0 << 4u),
    };
    auto a = mx4_pl64_init_a(tid, k, x_q, sm.rows, sm.a_q);
    bool ev_w = (tile.n_tok <= 64u);
    u64 w_norm = mx4_norm_pol(), w_ev = mx4_evict_pol();
    u64 a_pol = mx4_evict_last_pol();
    uint4 rw[3];
    auto issue = [&](u32 st, u32 ks) {
        u32 qoff = ks << 6u, aoff = ks << 7u;
        a.cp_hint(&sm.a_q[st][0][0][0], aoff, a_pol);
        matmul::cp_commit();
        u64 wp_cur = (ev_w && (ks & 3u) == 3u) ? w_ev : w_norm;
#pragma unroll
        for (u32 j = 0u; j < 3u; j++) rw[j] = mx4_ld_ev256_4(wp[j] + qoff, wp_cur);
        mx4_pl64_scwr(tid, ks, p.k_steps, p.sp, p.s_cur, p.s_nxt, sm.w_s[st], sm.a_s[st]);
    };
    auto commit = [&](u32 st) {
#pragma unroll
        for (u32 j = 0u; j < 3u; j++) {
            *reinterpret_cast<uint4*>(&sm.w_q[st][wr0 + (j << 6u)][wsw]) = mx4_dmr_pack_ldsm(rw[j]);
        }
        matmul::cp_wait0();
        prim::block_sync();
    };
    float acc[2][6][4] = {};
    u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t4 & 1u) << 3u), wn24 = wn * 24u;
    u32 wr_ld0 = (lane < 24u) ? (wn24 + lane) : (96u + wn24 + (lane - 24u));
    u32 wr_ld1 = 96u + wn24 + 8u + (lane & 15u);
    auto comp = [&](u32 st) {
        if (m_mask == 3u) {
            mx4_gu64_comp<true>(sm, st, wm, wn24, g, a_ld_r, half_c, sa_off, wr_ld0, wr_ld1, acc);
        } else if (m_mask != 0u) {
            mx4_gu64_comp<false>(sm, st, wm, wn24, g, a_ld_r, half_c, sa_off, wr_ld0, wr_ld1, acc);
        }
    };
    if (p.k_steps > 0u) {
        issue(0u, 0u);
        commit(0u);
    }
#pragma unroll 1
    for (u32 ks = 0u; ks < p.k_steps; ks++) {
        u32 st = ks & 1u, nxt = st ^ 1u;
        bool has_nxt = (ks + 1u) < p.k_steps;
        if (has_nxt) issue(nxt, ks + 1u);
        comp(st);
        if (has_nxt) commit(nxt);
    }
    mx4_gu96_epi<2u, 3u>(sm.ep, acc, &sm.epi, m_mask);
}

// BM=128 BN=96 planar gate+up+SwiGLU with b4x16_p64 ldmatrix.
static __device__ __forceinline__ void mx4_guq_bn96p128_body(
    const u8* x_q, const u8* x_s, const u8* wg, const u8* wu, u32 k, u32 stride,
    const Mx4GuTile& tile, mx4_smem_pl128& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 k_blks = k >> 5u, k_steps = k_blks >> 2u;
    u64 q_rb = u64(k) >> 1u, s_rb = u64(k_blks), q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(tile.e) * u64(stride) * (q_rb + s_rb);
    const u8 *wg_q = wg + exp_off, *wg_s = wg_q + q_exp;
    const u8 *wu_q = wu + exp_off, *wu_s = wu_q + q_exp;
    const u8* sp = nullptr;
    if (tid < 96u) sp = wg_s + u64(tile.n0 + tid) * s_rb;
    else if (tid < 192u) sp = wu_s + u64(tile.n0 + tid - 96u) * s_rb;
    else if (tid < 320u) {
        u32 xr = tid - 192u, sr = sm.rows[xr];
        if (sr != 0xFFFFFFFFu) {
            sp = x_s + u64(sr) * mx4_xs_stride(k_blks);
        } else {
#pragma unroll
            for (u32 s = 0u; s < 3u; s++) sm.w_q[1][xr][s ^ (xr & 7u)][2] = 0x7F7F7F7Fu;
        }
    }
    uint4 s_cur = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
    if (k_steps > 0u && sp) s_cur = __ldg(reinterpret_cast<const uint4*>(sp));
    u32 wm = (warp >= 6u) ? 1u : 0u, wn = warp - wm * 6u;
    u32 m_mask = mx4_pl_mmask<4u>(tile.m0 + (wm << 6u), tile.n_tok);
    u32 wr0 = tid >> 2u, wc0 = tid & 3u;
    u32 wsw0 = (wc0 << 1u) ^ (wr0 & 7u), wsw1 = wsw0 ^ 1u;
    const u8* wp0 = wg_q + u64(tile.n0 + wr0) * q_rb + (wc0 << 4u);
    const u8* wp1 = wu_q + u64(tile.n0 + wr0) * q_rb + (wc0 << 4u);
    u32 ar0 = tid >> 3u, ac16 = tid & 7u;
    u32 a_off0 = ((ac16 >> 2u) << 11u) | (ar0 << 4u) | mx4_swiz16(ar0, ac16 & 3u);
    const u8* a_ptr[3] = {};
#pragma unroll
    for (u32 j = 0u; j < 3u; j++) {
        u32 r = ar0 + j * 48u;
        if (r < 128u) {
            u32 sr = sm.rows[r];
            if (sr != 0xFFFFFFFFu) {
                a_ptr[j] = x_q + u64(sr) * mx4_xq_stride(k) + (ac16 << 4u);
            } else {
#pragma unroll
                for (u32 s = 0u; s < 3u; s++) {
                    *reinterpret_cast<uint4*>(&sm.a_q[s][0][0][0] + a_off0 + j * 768u) =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }
    u64 w_pol = mx4_norm_pol();
    u64 a_pol = mx4_evict_last_pol();
    uint4 rw0, rw1;
    auto issue_a = [&](u32 st, u32 ks) {
        u32 aoff = ks << 7u;
        u32* ab = &sm.a_q[st][0][0][0] + a_off0;
#pragma unroll
        for (u32 j = 0u; j < 3u; j++) {
            if (a_ptr[j]) mx4_dmr_cp16_hint(ab + j * 768u, a_ptr[j] + aoff, a_pol);
        }
        matmul::cp_commit();
        if (sp) {
            u32 sub = ks & 3u;
            u32 sv = (sub == 0u) ? s_cur.x
                : ((sub == 1u) ? s_cur.y : ((sub == 2u) ? s_cur.z : s_cur.w));
            if (tid < 192u) sm.w_q[0][tid][st ^ (tid & 7u)][2] = sv;
            else { u32 xr = tid - 192u; sm.w_q[1][xr][st ^ (xr & 7u)][2] = sv; }
            if (sub == 3u && ks + 1u < k_steps) {
                s_cur = __ldg(reinterpret_cast<const uint4*>(sp + ((ks + 1u) << 2u)));
            }
        }
    };
    auto ld_w = [&](u32 ks) {
        u32 qoff = ks << 6u;
        rw0 = mx4_ld_ev256_4(wp0 + qoff, w_pol);
        rw1 = mx4_ld_ev256_4(wp1 + qoff, w_pol);
    };
    auto st_w = [&](u32 ws) {
        *reinterpret_cast<uint2*>(&sm.w_q[ws][wr0][wsw0][0]) = make_uint2(rw0.x, rw0.y);
        *reinterpret_cast<uint2*>(&sm.w_q[ws][wr0][wsw1][0]) = make_uint2(rw0.z, rw0.w);
        *reinterpret_cast<uint2*>(&sm.w_q[ws][wr0 + 96u][wsw0][0]) = make_uint2(rw1.x, rw1.y);
        *reinterpret_cast<uint2*>(&sm.w_q[ws][wr0 + 96u][wsw1][0]) = make_uint2(rw1.z, rw1.w);
    };
    float acc[4][4][4] = {};
    u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t4 & 1u) << 3u);
    u32 wr_g = (wn << 4u) + ((lane >> 4u) << 3u) + (lane & 7u);
    u32 w_sw = ((lane >> 3u) & 1u) ^ (wr_g & 7u);
    auto comp = [&](u32 st, u32 ws) {
        if (m_mask == 0u) return;
        u32 sa[4], swp[4];
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            u32 ar = (((wm << 2u) + i) << 4u) + sa_off;
            u32 wr = (i >> 1u) * 96u + (wn << 4u) + ((i & 1u) << 3u) + g;
            sa[i] = sm.w_q[1][ar][st ^ (ar & 7u)][2];
            swp[i] = sm.w_q[0][wr][st ^ (wr & 7u)][2];
        }
#pragma unroll
        for (u32 sb = 0u; sb < 4u; sb++) {
            u32 kh = sb >> 1u, cb = (sb & 1u) << 1u, wh = (sb << 1u) ^ w_sw;
            u32 af[2][4], b0[4], b1[4];
            {
                u32 r0 = (wm << 6u) + a_ld_r;
                mma::ldmatrix_x4(af[0], &sm.a_q[st][kh][r0][mx4_swiz16(r0, cb | half_c)]);
            }
            mx4_ldm_b4x16_x4(b0, &sm.w_q[ws][wr_g][wh][0]);
            mx4_ldm_b4x16_x4(b1, &sm.w_q[ws][wr_g + 96u][wh][0]);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) { b0[i] <<= 2u; b1[i] <<= 2u; }
            u32 bw[4][2] = {{b0[0], b0[1]}, {b0[2], b0[3]}, {b1[0], b1[1]}, {b1[2], b1[3]}};
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) {
                if (mi + 1u < 4u) {
                    u32 rn = (((wm << 2u) + mi + 1u) << 4u) + a_ld_r;
                    mma::ldmatrix_x4(af[(mi + 1u) & 1u],
                                     &sm.a_q[st][kh][rn][mx4_swiz16(rn, cb | half_c)]);
                }
#pragma unroll
                for (u32 ni = 0u; ni < 4u; ni++) {
                    mx4_mma_bid(acc[mi][ni], af[mi & 1u], bw[ni], sa[mi], swp[ni], u16(sb));
                }
            }
        }
    };
    if (k_steps > 0u) {
        issue_a(0u, 0u);
        ld_w(0u);
        st_w(0u);
        if (k_steps > 1u) {
            issue_a(1u, 1u);
            ld_w(1u);
            matmul::cp_wait1();
        } else {
            matmul::cp_wait0();
        }
        prim::block_sync();
    }
    auto step = [&](u32 s, u32 s2, u32 ws, u32 ks) {
        if (ks + 2u < k_steps) issue_a(s2, ks + 2u);
        comp(s, ws);
        if (ks + 1u < k_steps) {
            st_w(ws ^ 1u);
            if (ks + 2u < k_steps) {
                ld_w(ks + 2u);
                matmul::cp_wait1();
            } else {
                matmul::cp_wait0();
            }
            prim::block_sync();
        }
    };
    u32 ks = 0u;
#pragma unroll 1
    for (; ks + 3u <= k_steps; ks += 3u) {
        u32 ws = ks & 1u;
        step(0u, 2u, ws, ks);
        step(1u, 0u, ws ^ 1u, ks + 1u);
        step(2u, 1u, ws, ks + 2u);
    }
    if (ks < k_steps) step(0u, 2u, ks & 1u, ks);
    if (ks + 1u < k_steps) step(1u, 0u, (ks + 1u) & 1u, ks + 1u);
    mx4_gu96_epi<4u, 2u>(sm.ep, acc, &sm.epi, m_mask);
}

#if !defined(DS41_MX4_ONLY_BN128) && !defined(DS41_MX4_ONLY_DMR_F32)
extern "C" __global__ __launch_bounds__(DS41_MX4_PL_THR, DS41_MX4_PL_MB) void
ds41_mx4_guq_bn96p(
    const u8* x_q, const u8* x_s, const u8* wg, const u8* wu, const u32* offsets, const u32* perm,
    const u32* tile_meta, u8* oq, u8* os, u32 n, u32 k, u32 stride, u32 repeat, float lim) {
    extern __shared__ u32 sm_raw[];
    Mx4GuTile tile;
#if DS41_MX4_GU_BM == 64u
    auto& sm = *reinterpret_cast<mx4_smem_pl64*>(sm_raw);
    if (!mx4_gu_q_setup<64u, 96u>(wg, wu, offsets, perm, tile_meta, oq, os, n, k,
                                  stride, repeat, lim, sm.rows, sm.epi, tile)) {
        return;
    }
    auto p = mx4_pl64_init(threadIdx.x, k, stride, tile, wg, wu, x_s, sm.rows, sm.a_s);
    mx4_guq_bn96p64_body(x_q, k, tile, p, sm);
#else
    auto& sm = *reinterpret_cast<mx4_smem_pl128*>(sm_raw);
    if (!mx4_gu_q_setup<128u, 96u>(wg, wu, offsets, perm, tile_meta, oq, os, n, k,
                                   stride, repeat, lim, sm.rows, sm.epi, tile)) {
        return;
    }
    mx4_guq_bn96p128_body(x_q, x_s, wg, wu, k, stride, tile, sm);
#endif
}
#endif

#elif defined(TESSERA_CUDA)
extern "C" __global__ void ds41_mx4_guq_bn96p(
    const u8*, const u8*, const u8*, const u8*, const u32*, const u32*, const u32*, u8*, u8*, u32,
    u32, u32, u32, float) {}
#endif
