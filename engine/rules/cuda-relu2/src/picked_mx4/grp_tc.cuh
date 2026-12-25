// Planar MXFP4 BF16 TC + SIMT gate+up+SwiGLU grouped decode helpers.
#if defined(TESSERA_CUDA) && defined(PMX4_PLANAR) && PMX4_PLANAR == 1 && \
    defined(PMX4_BF16_TC) && PMX4_BF16_TC == 1 && (!defined(PMX4_KIND) || PMX4_KIND == 3)

struct Pmx4GrpCtx {
    const mma::x_t* x;
    const u8 *wg, *wu;
    mma::y_t* out;
    const u32 *csg_p, *csu_p;
    u32 my_xrow, my_rid, n, k, e, count, stride, offset, col_cta, nr, tid, warp, lane;
    float lim;
};

#if defined(PMX4_K32) && PMX4_K32 == 1
// Sequential wg/wu on GB10, fused single pass elsewhere.
template <u32 NR, bool FUSED>
static __device__ __forceinline__ void pmx4_b16_simt_pass(
    u32* sm_g, u32* sm_u, const u16 (*sm_x)[5120], const u8* qg, const u8* qu, const u8* sg,
    const u8* su, u64 q_step, u64 s_step, u32 k_blks, u32 nc, float (*sm_g_out)[4],
    const u32 rid[NR], bool is_up, const Pmx4CsView& csg, const Pmx4CsView& csu, u32 row0,
    const Pmx4GrpCtx& c) {
    bool sc_act = FUSED ? (c.lane < 16u) : (c.lane < 8u);
    const u8* s_me = (FUSED && c.lane >= 8u) ? su : sg;
    Pmx4CsView cs_me = (FUSED && c.lane >= 8u) ? csu : csg;
    auto ld_pf = [&](const u8* qgp, const u8* qup, const u8* sp, u32 b0, u32 r_idx, u32 d_me,
                     uint4& pg, uint4& pu, u32& pt0, u32& pt1) {
        pg = pmx4_ld4(qgp + (u64(b0 + c.lane) << 4u));
        if constexpr (FUSED) pu = pmx4_ld4(qup + (u64(b0 + c.lane) << 4u));
        else { (void)qup; pu = make_uint4(0u, 0u, 0u, 0u); }
        pt0 = 0u; pt1 = 0u;
        if (sc_act) pmx4_cs_pf32(cs_me, d_me, sp, c.e, r_idx, c.stride, b0, k_blks, c.lane & 7u, pt0, pt1);
    };
    uint4 pg, pu;
    u32 pt0, pt1, lb = c.lane >> 2u;
    u32 d_all = (sc_act && (c.lane & 7u) < nc) ? pmx4_cs_desc(cs_me, c.e, row0 + ((c.lane & 7u) << 2u), c.stride) : 3u;
    u32 d_me = pmx4_cs_shfl(d_all, c.lane & 8u);
    ld_pf(qg, qu, s_me, 0u, row0, d_me, pg, pu, pt0, pt1);
#pragma unroll 1
    for (u32 ci = 0u; ci < nc; ci++) {
        float ag[NR] = {}, au[NR] = {};
        u32 r_cur = row0 + (ci << 2u);
#pragma unroll 1
        for (u32 b0 = 0u; b0 < k_blks; b0 += 32u) {
            *reinterpret_cast<uint4*>(sm_g + (c.lane << 2u)) = pg;
            if constexpr (FUSED) *reinterpret_cast<uint4*>(sm_u + (c.lane << 2u)) = pu;
            u32 cur_pt = sc_act ? pmx4_cs_fin32(d_me, pt0, pt1, c.lane & 7u) : 0u;
            __syncwarp();
            if (b0 + 32u < k_blks) ld_pf(qg, qu, s_me, b0 + 32u, r_cur, d_me, pg, pu, pt0, pt1);
            else if (ci + 1u < nc) {
                d_me = pmx4_cs_shfl(d_all, (c.lane & 8u) | (ci + 1u));
                ld_pf(qg + q_step, qu + q_step, s_me + s_step, 0u, r_cur + 4u, d_me, pg, pu, pt0, pt1);
            }
#pragma unroll
            for (u32 step = 0u; step < 4u; step++) {
                u32 bi = (step << 3u) + lb, sh = (bi & 3u) << 3u, xcol = ((b0 + (step << 3u)) << 5u) + (c.lane << 3u);
                float sc_g = pmx4_e8m0((__shfl_sync(0xFFFFFFFFu, cur_pt, bi >> 2u) >> sh) & 0xFFu);
                float4 xa[NR], xb[NR], w0, w1;
#pragma unroll
                for (u32 r = 0u; r < NR; r++) pmx4_ld_x8_sm_bf16(&sm_x[r][xcol], xa[r], xb[r]);
                pmx4_decode8_raw(sm_g[(step << 5u) + c.lane], w0, w1);
#pragma unroll
                for (u32 r = 0u; r < NR; r++) ag[r] = fmaf(sc_g, pmx4_dot8(w0, w1, xa[r], xb[r]), ag[r]);
                if constexpr (FUSED) {
                    float sc_u = pmx4_e8m0((__shfl_sync(0xFFFFFFFFu, cur_pt, 8u + (bi >> 2u)) >> sh) & 0xFFu);
                    pmx4_decode8_raw(sm_u[(step << 5u) + c.lane], w0, w1);
#pragma unroll
                    for (u32 r = 0u; r < NR; r++) au[r] = fmaf(sc_u, pmx4_dot8(w0, w1, xa[r], xb[r]), au[r]);
                }
            }
            __syncwarp();
        }
        qg += q_step; s_me += s_step;
        if constexpr (FUSED) qu += q_step;
        u32 col = c.col_cta + (ci << 2u) + c.warp;
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float vg = pmx4_warp_sum(ag[r]);
            if constexpr (FUSED) {
                float vu = pmx4_warp_sum(au[r]);
                if (c.lane == 0u) mma::store_y(c.out, u64(rid[r]) * u64(c.n) + u64(col), pmx4_swiglu(vg, vu, c.lim));
            } else if (c.lane == 0u) {
                if (!is_up) sm_g_out[r][ci] = vg;
                else mma::store_y(c.out, u64(rid[r]) * u64(c.n) + u64(col), pmx4_swiglu(sm_g_out[r][ci], vg, c.lim));
            }
        }
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_grp_simt_b16(
    u16 (*sm_x)[5120], u32* sm_g, u32* sm_u, const Pmx4GrpCtx& c) {
    u32 k_blks = c.k >> 5u, k8 = c.k >> 3u, rid[NR];
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        u64 x_off = u64(__shfl_sync(0xFFFFFFFFu, c.my_xrow, r)) * u64(c.k);
        rid[r] = __shfl_sync(0xFFFFFFFFu, c.my_rid, r);
        for (u32 idx = c.tid; idx < k8; idx += PMX4_THREADS) pmx4_cp_x8_bf16(&sm_x[r][idx << 3u], c.x + x_off + (idx << 3u));
    }
    prim::block_sync();
    u32 nc = 0u;
    for (u32 ci = 0u; ci < 4u; ci++) if (c.col_cta + (ci << 2u) + c.warp < c.n) nc++;
    if (nc == 0u) return;
    u32 row0 = c.offset + c.col_cta + c.warp;
    Pmx4PlanarBase bg = pmx4_planar_base(c.wg, c.e, row0, c.stride, k_blks);
    Pmx4PlanarBase bu = pmx4_planar_base(c.wu, c.e, row0, c.stride, k_blks);
    u64 q_step = bg.q_rb << 2u, s_step = bg.s_rb << 2u;
    Pmx4CsView csg = pmx4_cs_view(c.csg_p, c.count, c.stride, k_blks), csu = pmx4_cs_view(c.csu_p, c.count, c.stride, k_blks);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
    float (*sm_g_out)[4] = reinterpret_cast<float (*)[4]>(sm_u);
    pmx4_b16_simt_pass<NR, false>(sm_g, sm_u, sm_x, bg.q, nullptr, bg.s, nullptr, q_step, s_step, k_blks, nc, sm_g_out, rid, false, csg, csu, row0, c);
    pmx4_b16_simt_pass<NR, false>(sm_g, sm_u, sm_x, bu.q, nullptr, bu.s, nullptr, q_step, s_step, k_blks, nc, sm_g_out, rid, true, csu, csg, row0, c);
#else
    pmx4_b16_simt_pass<NR, true>(sm_g, sm_u, sm_x, bg.q, bu.q, bg.s, bu.s, q_step, s_step, k_blks, nc, nullptr, rid, false, csg, csu, row0, c);
#endif
}
#endif

struct Pmx4GrpTcW {
    const u8 *q_ld, *s_ld;
    u64 q_rb4;
    Pmx4CsView cs;
    u32 r_sc, d_sc;
};
static __device__ __forceinline__ Pmx4GrpTcW pmx4_grp_tc_w(const Pmx4GrpCtx& c, u32 r_q, uint4& sc4) {
    u32 k_blks = c.k >> 5u, is_up = c.warp & 1u, r_sc = c.offset + c.col_cta + (c.lane >> 1u);
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    const u8* w_base = (is_up ? c.wu : c.wg) + u64(c.e) * u64(c.stride) * (q_rb + s_rb);
    const u8 *q_ld = w_base + u64(c.offset + c.col_cta + r_q) * q_rb, *s_ld = w_base + u64(c.stride) * q_rb + u64(r_sc) * s_rb;
    Pmx4CsView cs = pmx4_cs_view(is_up ? c.csu_p : c.csg_p, c.count, c.stride, k_blks);
    u32 d_sc = pmx4_cs_desc(cs, c.e, r_sc, c.stride);
    sc4 = pmx4_cs_ld16_d(cs, d_sc, s_ld, c.e, r_sc, c.stride, 0u, c.lane & 1u, k_blks);
    return {q_ld, s_ld, q_rb << 2u, cs, r_sc, d_sc};
}
template <u32 X_STRIDE>
static __device__ __forceinline__ void pmx4_grp_ld_x(u16 (*sm_x)[X_STRIDE], const Pmx4GrpCtx& c, u32 k0, u32 sh) {
    u32 mask = (1u << sh) - 1u, n_chunks = c.nr << sh;
    for (u32 idx = c.tid; idx < n_chunks; idx += PMX4_THREADS) {
        u32 r = idx >> sh, c8 = (idx & mask) << 3u, xrow = __shfl_sync(0xFFFFFFFFu, c.my_xrow, r);
        pmx4_cp_x8_bf16(&sm_x[r][c8 ^ ((r & 7u) << 3u)], c.x + u64(xrow) * u64(c.k) + k0 + c8);
    }
}
template <u32 NT, u32 X_STRIDE, u32 STEP>
static __device__ __forceinline__ uint4 pmx4_grp_tc_step(
    const uint4 (*sm_q)[8], const u16 (*sm_x)[X_STRIDE], u32 x_k0, const Pmx4GrpTcW& w,
    const Pmx4GrpCtx& c, uint4 sc4, u32 b0, u32 q_idx, u32 g, u32 t, u32 nr, float acc[NT][4]) {
    u32 nxt = b0 + STEP, k_blks = c.k >> 5u;
    uint4 sc4_nxt = sc4;
    if ((nxt & 31u) == 0u && nxt < k_blks)
        sc4_nxt = pmx4_cs_ld16_d(w.cs, w.d_sc, w.s_ld, c.e, w.r_sc, c.stride, nxt, c.lane & 1u, k_blks);
    pmx4_run_k8_sc32<NT, X_STRIDE, true>(sm_q, sm_x, x_k0, sc4, q_idx, 8u, g, t, nr, acc);
    return sc4_nxt;
}
template <u32 NT, bool SPLIT_K>
static __device__ __forceinline__ void pmx4_grp_emit(
    float (*sm_out)[2][8][16], u32 is_up, u32 slot, u32 g, u32 t, const Pmx4GrpCtx& c, const float acc[NT][4]) {
    u32 t0 = t << 1u, rr = c.tid >> 4u, cc = c.tid & 15u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 base_r = ti << 3u, r_end = (c.nr > base_r) ? min(8u, c.nr - base_r) : 0u;
        if constexpr (SPLIT_K) { if (r_end == 0u) break; }
        sm_out[is_up][slot][t0][g] = acc[ti][0]; sm_out[is_up][slot][t0 + 1u][g] = acc[ti][1];
        sm_out[is_up][slot][t0][g + 8u] = acc[ti][2]; sm_out[is_up][slot][t0 + 1u][g + 8u] = acc[ti][3];
        prim::block_sync();
        if constexpr (SPLIT_K) {
            u32 rid = __shfl_sync(0xFFFFFFFFu, c.my_rid, base_r + min(rr, r_end - 1u));
            if (rr < r_end) {
                float gv = sm_out[0][0][rr][cc] + sm_out[0][1][rr][cc], uv = sm_out[1][0][rr][cc] + sm_out[1][1][rr][cc];
                mma::store_y(c.out, u64(rid) * u64(c.n) + u64(c.col_cta + cc), pmx4_swiglu(gv, uv, c.lim));
            }
            if (base_r + 8u < c.nr) prim::block_sync();
        } else {
            u32 r_lo = base_r + rr, r_hi = r_lo + 16u;
            u32 rid0 = __shfl_sync(0xFFFFFFFFu, c.my_rid, r_lo);
            mma::store_y(c.out, u64(rid0) * u64(c.n) + u64(c.col_cta + cc), pmx4_swiglu(sm_out[0][0][rr][cc], sm_out[1][0][rr][cc], c.lim));
            u32 rid1 = __shfl_sync(0xFFFFFFFFu, c.my_rid, min(r_hi, c.nr - 1u));
            if (r_hi < c.nr)
                mma::store_y(c.out, u64(rid1) * u64(c.n) + u64(c.col_cta + cc), pmx4_swiglu(sm_out[0][1][rr][cc], sm_out[1][1][rr][cc], c.lim));
            if (ti == 0u) prim::block_sync();
        }
    }
}

template <u32 NT>
static __device__ __forceinline__ void pmx4_b16_sk2_tc(
    u16 (*sm_x)[512], uint4 (*sm_q)[8], float (*sm_out)[2][8][16], const Pmx4GrpCtx& c) {
    u32 g = c.lane >> 2u, t = c.lane & 3u, r_ld = c.lane >> 3u, b_ld = c.lane & 7u;
    u32 k_half = c.warp >> 1u, is_up = c.warp & 1u, kh8 = k_half << 3u, k_blks = c.k >> 5u;
    uint4 sc4;
    Pmx4GrpTcW w = pmx4_grp_tc_w(c, r_ld, sc4);
    float acc[NT][4] = {};
    Pmx4Q8Pf pf{};
    if (kh8 < k_blks) pmx4_ld_q8(w.q_ld, w.q_rb4, kh8 + b_ld, pf);
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 16u) {
#if defined(PMX4_K32) && PMX4_K32 == 1
        constexpr u32 nb_iter = 16u; constexpr bool active_k = true;
#else
        u32 nb_iter = min(16u, k_blks - b0); bool active_k = (kh8 < nb_iter);
#endif
        pmx4_grp_ld_x(sm_x, c, b0 << 5u, (nb_iter == 16u) ? 6u : 5u);
        if (active_k) pmx4_st_q8_swiz(sm_q, r_ld, b_ld, pf);
        prim::block_sync();
        if (active_k) {
            if (b0 + 16u + kh8 < k_blks) pmx4_ld_q8(w.q_ld, w.q_rb4, b0 + 16u + kh8 + b_ld, pf);
            sc4 = pmx4_grp_tc_step<NT, 512u, 16u>(sm_q, sm_x, k_half << 8u, w, c, sc4, b0, ((b0 + kh8) >> 3u) & 3u, g, t, c.nr, acc);
        }
        prim::block_sync();
    }
    pmx4_grp_emit<NT, true>(sm_out, is_up, k_half, g, t, c, acc);
}

static __device__ __forceinline__ void pmx4_b16_msp_tc(
    u16 (*sm_x)[256], uint4 (*sm_q)[16][8], float (*sm_out)[2][8][16], const Pmx4GrpCtx& c) {
    u32 g = c.lane >> 2u, t = c.lane & 3u, m_half = c.warp >> 1u, is_up = c.warp & 1u, k_blks = c.k >> 5u;
    u32 r0 = (m_half << 3u) + (c.lane >> 3u), b_ld = c.lane & 7u, nr_m = m_half ? (c.nr - 16u) : 16u;
    uint4 sc4;
    Pmx4GrpTcW w = pmx4_grp_tc_w(c, r0, sc4);
    float acc[2][4] = {};
    uint4 pf0 = pmx4_planar_ld_q(w.q_ld, b_ld), pf1 = pmx4_planar_ld_q(w.q_ld + w.q_rb4, b_ld);
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 8u) {
        pmx4_grp_ld_x(sm_x, c, b0 << 5u, 5u);
        sm_q[is_up][r0][b_ld ^ (r0 & 7u)] = pf0; sm_q[is_up][r0 + 4u][b_ld ^ ((r0 + 4u) & 7u)] = pf1;
        prim::block_sync();
        if (b0 + 8u < k_blks) {
            pf0 = pmx4_planar_ld_q(w.q_ld, b0 + 8u + b_ld); pf1 = pmx4_planar_ld_q(w.q_ld + w.q_rb4, b0 + 8u + b_ld);
        }
        sc4 = pmx4_grp_tc_step<2u, 256u, 8u>(sm_q[is_up], &sm_x[m_half << 4u], 0u, w, c, sc4, b0, (b0 >> 3u) & 3u, g, t, nr_m, acc);
        prim::block_sync();
    }
    pmx4_grp_emit<2u, false>(sm_out, is_up, m_half, g, t, c, acc);
}

static __device__ __forceinline__ void pmx4_grp_bf16_tc_dispatch(
    u16 (*sm_x_tc)[512], uint4 (*sm_q)[8], u16 (*sm_x_msp)[256], uint4 (*sm_q_msp)[16][8],
    u16 (*sm_x_s)[5120], u32* sm_g, u32* sm_u, float (*sm_out)[2][8][16], const Pmx4GrpCtx& c) {
#if defined(PMX4_K32) && PMX4_K32 == 1
    if (c.nr <= 2u && (c.k >> 5u) <= 160u) {
        if (c.nr == 1u) pmx4_grp_simt_b16<1u>(sm_x_s, sm_g, sm_u, c);
        else pmx4_grp_simt_b16<2u>(sm_x_s, sm_g, sm_u, c);
        return;
    }
#else
    (void)sm_x_s; (void)sm_g; (void)sm_u;
#endif
    if (c.nr <= 8u) pmx4_b16_sk2_tc<1u>(sm_x_tc, sm_q, sm_out, c);
    else if (c.nr <= 16u) pmx4_b16_sk2_tc<2u>(sm_x_tc, sm_q, sm_out, c);
    else pmx4_b16_msp_tc(sm_x_msp, sm_q_msp, sm_out, c);
}
#endif
