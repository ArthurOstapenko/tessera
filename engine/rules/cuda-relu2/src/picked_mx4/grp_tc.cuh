// Planar MXFP4 BF16 TC + SIMT gate+up+SwiGLU grouped decode helpers.
#if defined(TESSERA_CUDA) && defined(PMX4_PLANAR) && PMX4_PLANAR == 1 && \
    defined(PMX4_BF16_TC) && PMX4_BF16_TC == 1 && (!defined(PMX4_KIND) || PMX4_KIND == 3)

static __device__ __forceinline__ void pmx4_st_q8_swiz(
    uint4 (*sm_q)[8], u32 r_ld, u32 b_ld, const Pmx4Q8Pf& pf) {
    u32 r0 = r_ld, r1 = r_ld + 4u, r2 = r_ld + 8u, r3 = r_ld + 12u;
    sm_q[r0][b_ld ^ (r0 & 7u)] = pf.r0;
    sm_q[r1][b_ld ^ (r1 & 7u)] = pf.r1;
    sm_q[r2][b_ld ^ (r2 & 7u)] = pf.r2;
    sm_q[r3][b_ld ^ (r3 & 7u)] = pf.r3;
}

static __device__ __forceinline__ uint4 pmx4_ld_sc16(const u8* s_ld, u32 off, u32 k_blks) {
#if defined(PMX4_K32) && PMX4_K32 == 1
    (void)k_blks;
    return pmx4_ld4(s_ld + u64(off));
#else
    const u8* p = s_ld + u64(off);
    if (off + 16u <= k_blks) {
        if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) return pmx4_ld4(p);
        return make_uint4(pmx4_ld_u32_ua(p), pmx4_ld_u32_ua(p + 4u), pmx4_ld_u32_ua(p + 8u),
                          pmx4_ld_u32_ua(p + 12u));
    }
    if (off + 8u <= k_blks) return make_uint4(pmx4_ld_u32_ua(p), pmx4_ld_u32_ua(p + 4u), 0u, 0u);
    return make_uint4(0u, 0u, 0u, 0u);
#endif
}

template <u32 NT>
static __device__ __forceinline__ void pmx4_run_k8_sc32(
    const uint4 (*sm_q)[8], const u16 (*sm_x)[512], u32 x_base_k, uint4 sc4, u32 q_idx, u32 g,
    u32 t, u32 nr, float acc[NT][4]) {
    u32 hbit = q_idx >> 1u;
    u32 sw_pair[2] = {(q_idx & 1u) ? sc4.z : sc4.x, (q_idx & 1u) ? sc4.w : sc4.y};
    u32 src0 = (g << 1u) | hbit, src8 = ((g + 8u) << 1u) | hbit;
#pragma unroll
    for (u32 wi = 0u; wi < 2u; wi++) {
        u32 sc0_w = __shfl_sync(0xFFFFFFFFu, sw_pair[wi], src0);
        u32 sc8_w = __shfl_sync(0xFFFFFFFFu, sw_pair[wi], src8);
#pragma unroll 1
        for (u32 s = 0u; s < 4u; s++) {
            u32 k4 = (wi << 2u) + s, c_sw = k4 ^ (g & 7u);
            float sc0 = pmx4_e8m0((sc0_w >> (s << 3u)) & 0xFFu);
            float sc8 = pmx4_e8m0((sc8_w >> (s << 3u)) & 0xFFu);
            pmx4_bf16_mma_words<NT, 512u, true>(
                sm_q[g][c_sw], sm_q[g + 8u][c_sw], sc0, sc8, sm_x, x_base_k + (k4 << 5u), g, t, nr,
                acc);
        }
    }
}

#if defined(PMX4_K32) && PMX4_K32 == 1
// Sequential wg/wu on GB10, fused single pass elsewhere.
template <u32 NR, bool FUSED>
static __device__ __forceinline__ void pmx4_b16_simt_pass(
    u32* sm_g, u32* sm_u, const u16 (*sm_x)[5120], const u8* qg, const u8* qu, const u8* sg,
    const u8* su, u64 q_step, u64 s_step, u32 k_blks, u32 n, u32 col_cta, u32 nc, u32 warp,
    u32 lane, bool is_up, float (*sm_g_out)[4], const u32 rid[NR], mma::y_t* out, float lim) {
    auto ld_pf = [&](const u8* qgp, const u8* qup, const u8* sgp, const u8* sup, u32 b0, uint4& pg,
                     uint4& pu, u32& pt) {
        pg = pmx4_ld4(qgp + (u64(b0 + lane) << 4u));
        if constexpr (FUSED) {
            pu = pmx4_ld4(qup + (u64(b0 + lane) << 4u));
            pt = (lane < 16u)
                ? pmx4_ld1(((lane < 8u) ? sgp : sup) + u64(b0) + (u64(lane & 7u) << 2u))
                : 0u;
        } else {
            (void)qup; (void)sup;
            pu = make_uint4(0u, 0u, 0u, 0u);
            pt = (lane < 8u) ? pmx4_ld1(sgp + u64(b0) + (u64(lane) << 2u)) : 0u;
        }
    };
    uint4 pg, pu;
    u32 pt, lb = lane >> 2u;
    ld_pf(qg, qu, sg, su, 0u, pg, pu, pt);
#pragma unroll 1
    for (u32 c = 0u; c < nc; c++) {
        float ag[NR] = {}, au[NR] = {};
#pragma unroll 1
        for (u32 b0 = 0u; b0 < k_blks; b0 += 32u) {
            *reinterpret_cast<uint4*>(sm_g + (lane << 2u)) = pg;
            if constexpr (FUSED) *reinterpret_cast<uint4*>(sm_u + (lane << 2u)) = pu;
            u32 cur_pt = pt;
            __syncwarp();
            if (b0 + 32u < k_blks) ld_pf(qg, qu, sg, su, b0 + 32u, pg, pu, pt);
            else if (c + 1u < nc)
                ld_pf(qg + q_step, qu + q_step, sg + s_step, su + s_step, 0u, pg, pu, pt);
#pragma unroll
            for (u32 step = 0u; step < 4u; step++) {
                u32 bi = (step << 3u) + lb, sh = (bi & 3u) << 3u;
                float sc_g = pmx4_e8m0((__shfl_sync(0xFFFFFFFFu, cur_pt, bi >> 2u) >> sh) & 0xFFu);
                u32 xcol = ((b0 + (step << 3u)) << 5u) + (lane << 3u);
                float4 xa[NR], xb[NR], w0, w1;
#pragma unroll
                for (u32 r = 0u; r < NR; r++) pmx4_ld_x8_sm_bf16(&sm_x[r][xcol], xa[r], xb[r]);
                pmx4_decode8_raw(sm_g[(step << 5u) + lane], w0, w1);
#pragma unroll
                for (u32 r = 0u; r < NR; r++) ag[r] = fmaf(sc_g, pmx4_dot8(w0, w1, xa[r], xb[r]), ag[r]);
                if constexpr (FUSED) {
                    float sc_u =
                        pmx4_e8m0((__shfl_sync(0xFFFFFFFFu, cur_pt, 8u + (bi >> 2u)) >> sh) & 0xFFu);
                    pmx4_decode8_raw(sm_u[(step << 5u) + lane], w0, w1);
#pragma unroll
                    for (u32 r = 0u; r < NR; r++) {
                        au[r] = fmaf(sc_u, pmx4_dot8(w0, w1, xa[r], xb[r]), au[r]);
                    }
                }
            }
            __syncwarp();
        }
        qg += q_step; sg += s_step;
        if constexpr (FUSED) { qu += q_step; su += s_step; }
        u32 col = col_cta + (c << 2u) + warp;
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float vg = pmx4_warp_sum(ag[r]);
            if constexpr (FUSED) {
                float vu = pmx4_warp_sum(au[r]);
                if (lane == 0u) mma::store_y(out, u64(rid[r]) * u64(n) + u64(col), pmx4_swiglu(vg, vu, lim));
            } else if (lane == 0u) {
                if (!is_up) sm_g_out[r][c] = vg;
                else mma::store_y(out, u64(rid[r]) * u64(n) + u64(col),
                                  pmx4_swiglu(sm_g_out[r][c], vg, lim));
            }
        }
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_grp_simt_b16(
    u16 (*sm_x)[5120], u32* sm_g, u32* sm_u, u32 my_xrow, u32 my_rid, const mma::x_t* x,
    const u8* wg, const u8* wu, mma::y_t* out, u32 n, u32 k, u32 e, u32 stride, u32 offset,
    u32 col_cta, float lim, u32 tid, u32 warp, u32 lane) {
    u32 k_blks = k >> 5u, k8 = k >> 3u;
    u64 x_off[NR];
    u32 rid[NR];
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        x_off[r] = u64(__shfl_sync(0xFFFFFFFFu, my_xrow, r)) * u64(k);
        rid[r] = __shfl_sync(0xFFFFFFFFu, my_rid, r);
        for (u32 idx = tid; idx < k8; idx += PMX4_THREADS) {
            u32 c8 = idx << 3u;
            pmx4_cp_x8_bf16(&sm_x[r][c8], x + x_off[r] + c8);
        }
    }
    prim::block_sync();
    u32 nc = 0u;
    for (u32 c = 0u; c < 4u; c++) {
        if (col_cta + (c << 2u) + warp < n) nc++;
    }
    if (nc == 0u) return;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks), q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    u64 c_q = u64(offset + col_cta + warp) * q_rb, c_s = u64(offset + col_cta + warp) * s_rb;
    u64 q_step = q_rb << 2u, s_step = s_rb << 2u;
    const u8 *qg = wg + exp_off + c_q, *qu = wu + exp_off + c_q;
    const u8 *sg = wg + exp_off + q_exp + c_s, *su = wu + exp_off + q_exp + c_s;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
    float (*sm_g_out)[4] = reinterpret_cast<float (*)[4]>(sm_u);
    pmx4_b16_simt_pass<NR, false>(sm_g, sm_u, sm_x, qg, nullptr, sg, nullptr, q_step, s_step,
                                  k_blks, n, col_cta, nc, warp, lane, false, sm_g_out, rid, out,
                                  lim);
    pmx4_b16_simt_pass<NR, false>(sm_g, sm_u, sm_x, qu, nullptr, su, nullptr, q_step, s_step,
                                  k_blks, n, col_cta, nc, warp, lane, true, sm_g_out, rid, out,
                                  lim);
#else
    pmx4_b16_simt_pass<NR, true>(sm_g, sm_u, sm_x, qg, qu, sg, su, q_step, s_step, k_blks, n,
                                 col_cta, nc, warp, lane, false, nullptr, rid, out, lim);
#endif
}
#endif

template <u32 NT>
static __device__ __forceinline__ void pmx4_b16_sk2_tc(
    u16 (*sm_x)[512], uint4 (*sm_q)[8], float (*sm_out)[2][8][16], u32 my_xrow, u32 my_rid,
    const mma::x_t* x, const u8* wg, const u8* wu, mma::y_t* out, u32 n, u32 k, u32 e, u32 stride,
    u32 offset, u32 col_cta, u32 nr, float lim, u32 tid, u32 warp, u32 lane) {
    u32 g = lane >> 2u, t = lane & 3u, r_ld = lane >> 3u, b_ld = lane & 7u;
    u32 k_half = warp >> 1u, is_up = warp & 1u, kh8 = k_half << 3u, k_blks = k >> 5u;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks), q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    const u8* w_base = (is_up ? wu : wg) + exp_off;
    const u8* q_ld = w_base + u64(offset + col_cta + r_ld) * q_rb;
    u32 s_row = lane >> 1u, s_half = lane & 1u;
    const u8* s_ld = w_base + q_exp + u64(offset + col_cta + s_row) * s_rb;
    u64 q_rb4 = q_rb << 2u;

    constexpr u32 TILES_R = (NT <= 2u) ? NT : 4u;
    float acc[TILES_R][4];
#pragma unroll
    for (u32 ti = 0u; ti < TILES_R; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;

    auto ld_x = [&](u32 base_r, u32 nri, u32 k0, u32 nb_iter) {
        u32 sh = (nb_iter == 16u) ? 6u : 5u, mask = (1u << sh) - 1u, n_chunks = nri << sh;
        for (u32 idx = tid; idx < n_chunks; idx += PMX4_THREADS) {
            u32 r = idx >> sh, c8 = (idx & mask) << 3u;
            u32 xrow = __shfl_sync(0xFFFFFFFFu, my_xrow, base_r + r);
            pmx4_cp_x8_bf16(&sm_x[r][c8 ^ ((r & 7u) << 3u)], x + u64(xrow) * u64(k) + k0 + c8);
        }
    };

    Pmx4Q8Pf pf{};
    uint4 sc4 = make_uint4(0u, 0u, 0u, 0u);
    if (kh8 < k_blks) pmx4_ld_q8(q_ld, q_rb4, kh8 + b_ld, pf);
    if ((s_half << 4u) < k_blks) sc4 = pmx4_ld_sc16(s_ld, s_half << 4u, k_blks);

#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 16u) {
        u32 k0 = b0 << 5u, q_idx = ((b0 + kh8) >> 3u) & 3u;
#if defined(PMX4_K32) && PMX4_K32 == 1
        constexpr u32 nb_iter = 16u;
        constexpr bool active_k = true;
#else
        u32 nb_iter = min(16u, k_blks - b0);
        bool active_k = (kh8 < nb_iter);
#endif
        ld_x(0u, (NT <= 2u) ? nr : 16u, k0, nb_iter);
        if (active_k) pmx4_st_q8_swiz(sm_q, r_ld, b_ld, pf);
        prim::block_sync();
        auto pf_next = [&](uint4& sc4_nxt) {
            if (b0 + 16u + kh8 < k_blks) pmx4_ld_q8(q_ld, q_rb4, b0 + 16u + kh8 + b_ld, pf);
            if ((b0 & 16u) != 0u && b0 + 16u + (s_half << 4u) < k_blks) {
                sc4_nxt = pmx4_ld_sc16(s_ld, b0 + 16u + (s_half << 4u), k_blks);
            }
        };
        if constexpr (NT <= 2u) {
            if (active_k) {
                uint4 sc4_nxt = sc4;
                pf_next(sc4_nxt);
                pmx4_run_k8_sc32<NT>(sm_q, sm_x, k_half << 8u, sc4, q_idx, g, t, nr, acc);
                if ((b0 & 16u) != 0u) sc4 = sc4_nxt;
            }
        } else {
            auto run2 = [&](u32 base_t, u32 nri) {
                float a2[2][4] = {{acc[base_t][0], acc[base_t][1], acc[base_t][2], acc[base_t][3]},
                                  {acc[base_t + 1u][0], acc[base_t + 1u][1], acc[base_t + 1u][2],
                                   acc[base_t + 1u][3]}};
                pmx4_run_k8_sc32<2u>(sm_q, sm_x, k_half << 8u, sc4, q_idx, g, t, nri, a2);
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    acc[base_t][i] = a2[0][i];
                    acc[base_t + 1u][i] = a2[1][i];
                }
            };
            if (active_k) run2(0u, 16u);
            prim::block_sync();
            u32 nr1 = nr - 16u;
            ld_x(16u, nr1, k0, nb_iter);
            prim::block_sync();
            if (active_k) {
                uint4 sc4_nxt = sc4;
                pf_next(sc4_nxt);
                run2(2u, nr1);
                if ((b0 & 16u) != 0u) sc4 = sc4_nxt;
            }
        }
        prim::block_sync();
    }
    u32 t0 = t << 1u;
#pragma unroll
    for (u32 ti = 0u; ti < TILES_R; ti++) {
        u32 base_r = ti << 3u, r_end = (nr > base_r) ? min(8u, nr - base_r) : 0u;
        if (r_end == 0u) break;
        sm_out[is_up][k_half][t0][g] = acc[ti][0];
        sm_out[is_up][k_half][t0 + 1u][g] = acc[ti][1];
        sm_out[is_up][k_half][t0][g + 8u] = acc[ti][2];
        sm_out[is_up][k_half][t0 + 1u][g + 8u] = acc[ti][3];
        prim::block_sync();
        u32 rr = tid >> 4u, cc = tid & 15u;
        u32 rid = __shfl_sync(0xFFFFFFFFu, my_rid, base_r + min(rr, r_end - 1u));
        if (rr < r_end) {
            float gv = sm_out[0][0][rr][cc] + sm_out[0][1][rr][cc];
            float uv = sm_out[1][0][rr][cc] + sm_out[1][1][rr][cc];
            mma::store_y(out, u64(rid) * u64(n) + u64(col_cta + cc), pmx4_swiglu(gv, uv, lim));
        }
        if (base_r + 8u < nr) prim::block_sync();
    }
}

static __device__ __forceinline__ void pmx4_grp_bf16_tc_dispatch(
    u16 (*sm_x_tc)[512], uint4 (*sm_q)[8], u16 (*sm_x_s)[5120], u32* sm_g, u32* sm_u,
    float (*sm_out)[2][8][16], u32 my_xrow, u32 my_rid, const mma::x_t* x, const u8* wg,
    const u8* wu, mma::y_t* out, u32 n, u32 k, u32 e, u32 stride, u32 offset, u32 col_cta, u32 nr,
    float lim, u32 tid, u32 warp, u32 lane) {
#if defined(PMX4_K32) && PMX4_K32 == 1
    if (nr <= 2u && (k >> 5u) <= 160u) {
        if (nr == 1u) {
            pmx4_grp_simt_b16<1u>(sm_x_s, sm_g, sm_u, my_xrow, my_rid, x, wg, wu, out, n, k, e,
                                  stride, offset, col_cta, lim, tid, warp, lane);
        } else {
            pmx4_grp_simt_b16<2u>(sm_x_s, sm_g, sm_u, my_xrow, my_rid, x, wg, wu, out, n, k, e,
                                  stride, offset, col_cta, lim, tid, warp, lane);
        }
        return;
    }
#else
    (void)sm_x_s; (void)sm_g; (void)sm_u;
#endif
    if (nr <= 8u) {
        pmx4_b16_sk2_tc<1u>(sm_x_tc, sm_q, sm_out, my_xrow, my_rid, x, wg, wu, out, n, k, e, stride,
                            offset, col_cta, nr, lim, tid, warp, lane);
    } else if (nr <= 16u) {
        pmx4_b16_sk2_tc<2u>(sm_x_tc, sm_q, sm_out, my_xrow, my_rid, x, wg, wu, out, n, k, e, stride,
                            offset, col_cta, nr, lim, tid, warp, lane);
    } else {
        pmx4_b16_sk2_tc<4u>(sm_x_tc, sm_q, sm_out, my_xrow, my_rid, x, wg, wu, out, n, k, e, stride,
                            offset, col_cta, nr, lim, tid, warp, lane);
    }
}
#endif
