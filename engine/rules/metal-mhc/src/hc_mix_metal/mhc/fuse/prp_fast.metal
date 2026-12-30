// Opt-in low-M fused post-mix, RMS-proj, and pre-norm Metal kernels.

template <bool V4> struct MhcVec { using type = float4; };
template <> struct MhcVec<false> { using type = float2; };

template <bool V4>
static inline typename MhcVec<V4>::type mhc_load_v(device const uchar *p, ulong off, uint bf16) {
    if constexpr (V4) return mhc_load4(p, off, bf16);
    else return mhc_load2(p, off, bf16);
}

template <bool V4>
static inline void mhc_store_v(
    device uchar *p, ulong off, typename MhcVec<V4>::type v, uint bf16
) {
    if constexpr (V4) mhc_store4(p, off, v, bf16);
    else mhc_store2(p, off, v, bf16);
}

template <bool V4>
static inline void mhc_store_rtv(
    device uchar *p, ulong off, thread typename MhcVec<V4>::type &v, uint bf16
) {
    if constexpr (V4) mhc_store4_rt(p, off, v, bf16);
    else mhc_store2_rt(p, off, v, bf16);
}

template <bool V4>
static inline typename MhcVec<V4>::type mhc_rt_v(typename MhcVec<V4>::type v) {
    if constexpr (V4) return as_type<float4>(uint4(mhc_pack_bf16_4(v)) << 16u);
    else return as_type<float2>(uint2(mhc_pack_bf16_2(v)) << 16u);
}

static inline void mhc_load_gates(
    device const uchar *post, device const uchar *comb, device const uchar *pre,
    uint row0, uint nr, uint tid, uint tpg, bool load_pre, constant MhcFuseCfg &cfg,
    threadgroup float *sm_c, threadgroup float *sm_p, threadgroup float *sm_q
) {
    uint pb = (cfg.bm >> 2u) & 1u, cb = (cfg.bm >> 3u) & 1u, qb = (cfg.bm >> 7u) & 1u;
    uint rows_pass = tpg >> 4u, gid = tid >> 4u, local = tid & 15u;
    for (uint b = 0u; b < nr; b += rows_pass) {
        uint rl = b + gid, gr = row0 + rl;
        if (cfg.sh_iters > 0u) {
            float v = (rl < nr)
                ? mhc_load1(comb, ulong(gr) * ulong(cfg.sh_stride) + ulong(cfg.sh_off) + local, cb)
                : 0.0f;
            v = mhc_sinkhorn_16(v, cfg.sh_iters, cfg.sh_eps);
            if (rl < nr) sm_c[rl * 16u + (local & 3u) * 4u + (local >> 2u)] = v;
        } else if (rl < nr) {
            sm_c[rl * 16u + local] = mhc_load1(comb, ulong(gr) * 16ul + local, cb);
        }
    }
    uint p_tot = nr * 4u;
    for (uint idx = tid; idx < p_tot; idx += tpg) {
        uint rl = idx >> 2u, pi = idx & 3u, gr = row0 + rl;
        float pv = mhc_load1(post, ulong(gr) * ulong(cfg.post_stride) + ulong(cfg.post_off) + pi, pb);
        sm_p[rl * 4u + pi] = (cfg.post_sig != 0u) ? ((1.0f / (1.0f + exp(-pv))) * cfg.post_scale) : pv;
        if (load_pre) {
            float qv = mhc_load1(pre, ulong(gr) * ulong(cfg.pre_stride) + ulong(cfg.pre_off) + pi, qb);
            sm_q[rl * 4u + pi] = 1.0f / (1.0f + exp(-qv)) + cfg.pre_eps;
        }
    }
}

template <uint RM, bool V4>
static inline void mhc_1l_proj(
    device const uchar *hyper, device const uchar *y, device const uchar *fn_w,
    device const uchar *scale, device const uchar *base, device uchar *out_proj,
    uint col, uint row0, uint nr, uint tid, constant MhcFuseCfg &cfg,
    threadgroup const float *sm_c, threadgroup const float *sm_p,
    threadgroup float *sm_d, threadgroup float *sm_sq
) {
    using Vec = typename MhcVec<V4>::type;
    constexpr uint SH = V4 ? 2u : 1u;
    uint hb = (cfg.bm >> 0u) & 1u, yb = (cfg.bm >> 1u) & 1u, wb = (cfg.bm >> 4u) & 1u;
    uint oh_bf = (cfg.bm >> 11u) & 1u;
    ulong k = ulong(cfg.dim) * 4ul, w_col = ulong(col) * k;
    float d[RM], sq[RM];
    #pragma unroll
    for (uint r = 0u; r < RM; r++) { d[r] = 0.0f; sq[r] = 0.0f; }

    uint nvec = cfg.dim >> SH;
    for (uint j = tid; j < nvec; j += 256u) {
        ulong off = ulong(j) << SH;
        Vec w0 = mhc_load_v<V4>(fn_w, w_col + off, wb);
        Vec w1 = mhc_load_v<V4>(fn_w, w_col + ulong(cfg.dim) + off, wb);
        Vec w2 = mhc_load_v<V4>(fn_w, w_col + 2ul * ulong(cfg.dim) + off, wb);
        Vec w3 = mhc_load_v<V4>(fn_w, w_col + 3ul * ulong(cfg.dim) + off, wb);
        #pragma unroll
        for (uint r = 0u; r < RM; r++) {
            if (RM == 1u || r < nr) {
                ulong gr = ulong(row0 + r), hb0 = gr * k + off;
                Vec yv = mhc_load_v<V4>(y, gr * ulong(cfg.dim) + off, yb);
                Vec h0 = mhc_load_v<V4>(hyper, hb0, hb);
                Vec h1 = mhc_load_v<V4>(hyper, hb0 + cfg.dim, hb);
                Vec h2 = mhc_load_v<V4>(hyper, hb0 + 2ul * cfg.dim, hb);
                Vec h3 = mhc_load_v<V4>(hyper, hb0 + 3ul * cfg.dim, hb);
                #pragma unroll
                for (uint s = 0u; s < 4u; s++) {
                    float ps = sm_p[r * 4u + s];
                    uint cb_i = r * 16u + s * 4u;
                    float c0 = sm_c[cb_i], c1 = sm_c[cb_i + 1u];
                    float c2 = sm_c[cb_i + 2u], c3 = sm_c[cb_i + 3u];
                    Vec ov = fma(ps, yv, fma(c0, h0, fma(c1, h1, fma(c2, h2, c3 * h3))));
                    if (oh_bf != 0u) ov = mhc_rt_v<V4>(ov);
                    Vec ws = (s == 0u) ? w0 : ((s == 1u) ? w1 : ((s == 2u) ? w2 : w3));
                    sq[r] += dot(ov, ov);
                    d[r] += dot(ov, ws);
                }
            }
        }
    }

    uint sg = tid >> 5u, lane = tid & 31u;
    #pragma unroll
    for (uint r = 0u; r < RM; r++) {
        if (RM == 1u || r < nr) {
            float ds = simd_sum(d[r]), ss = simd_sum(sq[r]);
            if (lane == 0u) { sm_d[r * 8u + sg] = ds; sm_sq[r * 8u + sg] = ss; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nr) {
        float d_tot = 0.0f, s_tot = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < 8u; g++) {
            d_tot += sm_d[tid * 8u + g];
            s_tot += sm_sq[tid * 8u + g];
        }
        float inv_mid = rsqrt(s_tot / float(k) + cfg.rms_eps);
        mhc_store_proj_col(scale, base, out_proj, row0 + tid, col, d_tot, inv_mid, cfg);
    }
}

// Single-launch role-split fused post-mix, RMS-proj, and pre-norm.
kernel void mhcm_prp_1l(MHCM_PRP_ARGS) {
    threadgroup float sm_c[256], sm_p[64], sm_q[4], sm_d[128], sm_sq[128];
    if (tg.x < cfg.rows) {
        uint row = tg.x;
        uint hb = (cfg.bm >> 0u) & 1u, yb = (cfg.bm >> 1u) & 1u, pb = (cfg.bm >> 2u) & 1u;
        uint cb = (cfg.bm >> 3u) & 1u, qb = (cfg.bm >> 7u) & 1u, nw_bf = (cfg.bm >> 8u) & 1u;
        uint on_bf = (cfg.bm >> 9u) & 1u, oh_bf = (cfg.bm >> 11u) & 1u;
        mhc_load_row_gates(
            post, comb, pre, row, tid, pb, cb, qb,
            cfg.post_stride, cfg.post_off, cfg.post_scale, cfg.post_sig,
            cfg.sh_iters, cfg.sh_eps, cfg.sh_stride, cfg.sh_off,
            true, cfg.pre_stride, cfg.pre_off, cfg.pre_eps, sm_c, sm_p, sm_q);
        uint sg = tid >> 5u, lane = tid & 31u, nsg = tpg.x >> 5u, d8 = cfg.dim >> 3u;
        ulong ybase = ulong(row) * ulong(cfg.dim), hbase = ybase * 4ul;
        if (d8 <= tpg.x) {
            mhcm_post_pre_v8<1u>(hyper, y, norm_w, out_norm, out_hyper, hbase, ybase, cfg.dim, d8, 1u, cfg.norm_eps, hb, yb, nw_bf, on_bf, oh_bf, sm_c, sm_p, sm_q, sm_d, tid, tpg.x, sg, lane, nsg);
            return;
        }
        if (d8 <= tpg.x * 2u) {
            mhcm_post_pre_v8<2u>(hyper, y, norm_w, out_norm, out_hyper, hbase, ybase, cfg.dim, d8, 1u, cfg.norm_eps, hb, yb, nw_bf, on_bf, oh_bf, sm_c, sm_p, sm_q, sm_d, tid, tpg.x, sg, lane, nsg);
            return;
        }
        if (d8 <= tpg.x * 3u) {
            mhcm_post_pre_v8<3u>(hyper, y, norm_w, out_norm, out_hyper, hbase, ybase, cfg.dim, d8, 1u, cfg.norm_eps, hb, yb, nw_bf, on_bf, oh_bf, sm_c, sm_p, sm_q, sm_d, tid, tpg.x, sg, lane, nsg);
            return;
        }
        float acc = 0.0f;
        for (uint j = tid; j < d8; j += tpg.x) {
            ulong off = ulong(j) << 3u;
            float4 vp0, vp1;
            mhc_post_step8(hyper, y, out_hyper, hbase + off, ybase + off, cfg.dim, hb, yb, oh_bf, 1u, sm_c, sm_p, sm_q, true, vp0, vp1);
            acc += dot(vp0, vp0) + dot(vp1, vp1);
            mhc_store8(out_norm, ybase + off, vp0, vp1, on_bf);
        }
        float inv = rsqrt(mhc_group_sum(acc, sm_d, sg, lane, nsg) / float(cfg.dim) + cfg.norm_eps);
        for (uint j = tid; j < d8; j += tpg.x) {
            ulong off = ulong(j) << 3u;
            float4 v0, v1, g0, g1;
            mhc_load8(out_norm, ybase + off, on_bf, v0, v1);
            mhc_load8(norm_w, off, nw_bf, g0, g1);
            mhc_store8(out_norm, ybase + off, v0 * inv * g0, v1 * inv * g1, on_bf);
        }
        return;
    }

    uint idx = tg.x - cfg.rows, col = idx % 24u, rt = idx / 24u, rm = cfg.ks, row0 = rt * rm;
    if (row0 >= cfg.rows) return;
    uint nr = min(rm, cfg.rows - row0);
    mhc_load_gates(post, comb, pre, row0, nr, tid, 256u, false, cfg, sm_c, sm_p, sm_p);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rm == 1u) {
        mhc_1l_proj<1u, true>(hyper, y, fn_w, scale, base, out_proj, col, row0, nr, tid, cfg, sm_c, sm_p, sm_d, sm_sq);
    } else if (rm == 4u) {
        mhc_1l_proj<4u, true>(hyper, y, fn_w, scale, base, out_proj, col, row0, nr, tid, cfg, sm_c, sm_p, sm_d, sm_sq);
    } else if (rm == 8u) {
        mhc_1l_proj<8u, true>(hyper, y, fn_w, scale, base, out_proj, col, row0, nr, tid, cfg, sm_c, sm_p, sm_d, sm_sq);
    } else {
        mhc_1l_proj<16u, false>(hyper, y, fn_w, scale, base, out_proj, col, row0, nr, tid, cfg, sm_c, sm_p, sm_d, sm_sq);
    }
}

static inline void mhc_skf_proj_reduce(
    device const uchar *scale, device const uchar *base, device uchar *out_proj,
    device const float *scratch, constant MhcFuseCfg &cfg,
    uint row, uint stride, uint sg, uint lane
) {
    ulong row_off = ulong(row) * 8ul;
    float sm_acc = 0.0f;
    for (uint s = lane; s < cfg.ks; s += 32u) {
        sm_acc += scratch[ulong(s) * ulong(stride) + row_off + 4u];
    }
    float inv_mid = rsqrt(simd_sum(sm_acc) / float(4u * cfg.dim) + cfg.rms_eps);
    for (uint cg = sg; cg < 6u; cg += 4u) {
        float4 d4 = float4(0.0f);
        ulong cg_base = ulong(cg) * ulong(cfg.ks) * ulong(stride) + row_off;
        for (uint s = lane; s < cfg.ks; s += 32u) {
            d4 += *(device const float4 *)(scratch + cg_base + ulong(s) * ulong(stride));
        }
        float v0 = simd_sum(d4.x), v1 = simd_sum(d4.y);
        float v2 = simd_sum(d4.z), v3 = simd_sum(d4.w);
        if (lane < 4u) {
            float dt = (lane == 0u) ? v0 : ((lane == 1u) ? v1 : ((lane == 2u) ? v2 : v3));
            mhc_store_proj_col(scale, base, out_proj, row, cg * 4u + lane, dt, inv_mid, cfg);
        }
    }
}

template <bool V4>
static inline void mhc_skf_rows(
    device const uchar *hyper, device const uchar *y,
    device uchar *out_norm, device uchar *out_hyper, device float *scratch,
    ulong off, ulong sc_base, uint cg, uint sg, uint lane, bool first,
    typename MhcVec<V4>::type w0, typename MhcVec<V4>::type w1,
    typename MhcVec<V4>::type w2, typename MhcVec<V4>::type w3,
    constant MhcFuseCfg &cfg, threadgroup const float *sm_c,
    threadgroup const float *sm_p, threadgroup const float *sm_q
) {
    using Vec = typename MhcVec<V4>::type;
    uint hb = (cfg.bm >> 0u) & 1u, yb = (cfg.bm >> 1u) & 1u;
    uint on_bf = (cfg.bm >> 9u) & 1u, oh_bf = (cfg.bm >> 11u) & 1u;
    ulong k = ulong(cfg.dim) * 4ul;
    bool writer = (cg == 0u && sg == 0u);
    for (uint r = 0u; r < cfg.rows; r++) {
        ulong hb0 = ulong(r) * k + off;
        Vec yv = mhc_load_v<V4>(y, ulong(r) * ulong(cfg.dim) + off, yb);
        Vec h0 = mhc_load_v<V4>(hyper, hb0, hb);
        Vec h1 = mhc_load_v<V4>(hyper, hb0 + cfg.dim, hb);
        Vec h2 = mhc_load_v<V4>(hyper, hb0 + 2ul * cfg.dim, hb);
        Vec h3 = mhc_load_v<V4>(hyper, hb0 + 3ul * cfg.dim, hb);
        Vec vp = Vec(0.0f);
        float d = 0.0f, sq_mid = 0.0f, sq_pre = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; s++) {
            float ps = sm_p[r * 4u + s];
            uint cb_i = r * 16u + s * 4u;
            float c0 = sm_c[cb_i], c1 = sm_c[cb_i + 1u];
            float c2 = sm_c[cb_i + 2u], c3 = sm_c[cb_i + 3u];
            Vec ov = fma(ps, yv, fma(c0, h0, fma(c1, h1, fma(c2, h2, c3 * h3))));
            if (writer) {
                mhc_store_rtv<V4>(out_hyper, (ulong(r) * 4ul + s) * ulong(cfg.dim) + off, ov, oh_bf);
                sq_mid += dot(ov, ov);
                vp = fma(sm_q[r * 4u + s], ov, vp);
            } else if (oh_bf != 0u) {
                ov = mhc_rt_v<V4>(ov);
            }
            Vec ws = (s == 0u) ? w0 : ((s == 1u) ? w1 : ((s == 2u) ? w2 : w3));
            d += dot(ov, ws);
        }
        if (writer) {
            sq_pre = dot(vp, vp);
            mhc_store_v<V4>(out_norm, ulong(r) * ulong(cfg.dim) + off, vp, on_bf);
        }
        float ds = simd_sum(d);
        if (lane == 0u) {
            ulong slot = sc_base + ulong(r) * 8ul;
            if (first) scratch[slot + sg] = ds;
            else scratch[slot + sg] += ds;
        }
        if (writer) {
            float sm_s = simd_sum(sq_mid), sp_s = simd_sum(sq_pre);
            if (lane == 0u) {
                ulong slot = sc_base + ulong(r) * 8ul;
                if (first) { scratch[slot + 4u] = sm_s; scratch[slot + 5u] = sp_s; }
                else { scratch[slot + 4u] += sm_s; scratch[slot + 5u] += sp_s; }
            }
        }
    }
}

template <bool V4>
static inline void mhc_skf_body(
    device const uchar *hyper, device const uchar *y, device const uchar *post,
    device const uchar *comb, device const uchar *fn_w, device const uchar *pre,
    device uchar *out_norm, device uchar *out_hyper, device float *scratch,
    constant MhcFuseCfg &cfg, threadgroup float *sm_c, threadgroup float *sm_p,
    threadgroup float *sm_q, uint bx, uint cg, uint tid
) {
    using Vec = typename MhcVec<V4>::type;
    constexpr uint CW = V4 ? 128u : 64u;
    constexpr ulong VS = V4 ? 4ul : 2ul;
    if (bx * CW >= cfg.dim) return;
    uint sg = tid >> 5u, lane = tid & 31u;
    uint wb = (cfg.bm >> 4u) & 1u, col = cg * 4u + sg;
    uint stride = (cfg.rows * 8u + 31u) & ~31u;
    ulong k = ulong(cfg.dim) * 4ul, w_col = ulong(col) * k;
    ulong sc_base = (ulong(cg) * ulong(cfg.ks) + ulong(bx)) * ulong(stride);

    bool one_trip = (ulong(cfg.ks) * ulong(CW) >= ulong(cfg.dim));
    Vec w0 = Vec(0.0f), w1 = Vec(0.0f), w2 = Vec(0.0f), w3 = Vec(0.0f);
    if (one_trip) {
        ulong off = ulong(bx * CW) + ulong(lane) * VS;
        w0 = mhc_load_v<V4>(fn_w, w_col + off, wb);
        w1 = mhc_load_v<V4>(fn_w, w_col + ulong(cfg.dim) + off, wb);
        w2 = mhc_load_v<V4>(fn_w, w_col + 2ul * ulong(cfg.dim) + off, wb);
        w3 = mhc_load_v<V4>(fn_w, w_col + 3ul * ulong(cfg.dim) + off, wb);
    }
    mhc_load_gates(post, comb, pre, 0u, cfg.rows, tid, 128u, cg == 0u, cfg, sm_c, sm_p, sm_q);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (one_trip) {
        ulong off = ulong(bx * CW) + ulong(lane) * VS;
        mhc_skf_rows<V4>(hyper, y, out_norm, out_hyper, scratch, off, sc_base, cg, sg, lane, true, w0, w1, w2, w3, cfg, sm_c, sm_p, sm_q);
        return;
    }
    for (uint d0 = bx * CW; d0 < cfg.dim; d0 += cfg.ks * CW) {
        bool first = (d0 == bx * CW);
        ulong off = ulong(d0) + ulong(lane) * VS;
        w0 = mhc_load_v<V4>(fn_w, w_col + off, wb);
        w1 = mhc_load_v<V4>(fn_w, w_col + ulong(cfg.dim) + off, wb);
        w2 = mhc_load_v<V4>(fn_w, w_col + 2ul * ulong(cfg.dim) + off, wb);
        w3 = mhc_load_v<V4>(fn_w, w_col + 3ul * ulong(cfg.dim) + off, wb);
        mhc_skf_rows<V4>(hyper, y, out_norm, out_hyper, scratch, off, sc_base, cg, sg, lane, first, w0, w1, w2, w3, cfg, sm_c, sm_p, sm_q);
    }
}

// High-occupancy barrier-free split-K SIMT fused post-mix, RMS-proj, pre-norm.
kernel void mhcm_prp_skf(MHCM_PRP_ARGS) {
    threadgroup float sm_c[1024], sm_p[256], sm_q[256];
    if (cfg.phase != 0u) {
        uint row = tg.y;
        if (row >= cfg.rows) return;
        uint sg = tid >> 5u, lane = tid & 31u;
        uint stride = (cfg.rows * 8u + 31u) & ~31u;
        ulong row_off = ulong(row) * 8ul;
        float sp_acc = 0.0f;
        for (uint s = lane; s < cfg.ks; s += 32u) {
            sp_acc += scratch[ulong(s) * ulong(stride) + row_off + 5u];
        }
        float inv_pre = rsqrt(simd_sum(sp_acc) / float(cfg.dim) + cfg.norm_eps);
        if (tg.x == 0u) mhc_skf_proj_reduce(scale, base, out_proj, scratch, cfg, row, stride, sg, lane);
        mhc_scale_norm(norm_w, out_norm, row, inv_pre, cfg, tg, tid, tpg, grid);
        return;
    }
    if (tg.y >= 6u || cfg.rows == 0u) return;
    if ((cfg.dim & 127u) == 0u) {
        mhc_skf_body<true>(hyper, y, post, comb, fn_w, pre, out_norm, out_hyper, scratch, cfg, sm_c, sm_p, sm_q, tg.x, tg.y, tid);
    } else {
        mhc_skf_body<false>(hyper, y, post, comb, fn_w, pre, out_norm, out_hyper, scratch, cfg, sm_c, sm_p, sm_q, tg.x, tg.y, tid);
    }
}

static inline void mhc_v4_load_gates(
    device const uchar *post, device const uchar *comb, device const uchar *pre,
    uint row0, uint tid, constant MhcFuseCfg &cfg,
    threadgroup float sm_c[8][16], threadgroup float sm_p[8][4], threadgroup float sm_q[8][4]
) {
    uint pb = (cfg.bm >> 2u) & 1u, cb = (cfg.bm >> 3u) & 1u, qb = (cfg.bm >> 7u) & 1u;
    if (tid < 128u) {
        uint gid = tid >> 4u, local = tid & 15u, gr = row0 + gid;
        if (cfg.sh_iters > 0u) {
            float v = (gr < cfg.rows)
                ? mhc_load1(comb, ulong(gr) * ulong(cfg.sh_stride) + ulong(cfg.sh_off) + local, cb)
                : 0.0f;
            v = mhc_sinkhorn_16(v, cfg.sh_iters, cfg.sh_eps);
            sm_c[gid][(local & 3u) * 4u + (local >> 2u)] = v;
        } else {
            sm_c[gid][local] = (gr < cfg.rows) ? mhc_load1(comb, ulong(gr) * 16ul + local, cb) : 0.0f;
        }
    } else if (tid < 160u) {
        uint rl = (tid - 128u) >> 2u, pi = tid & 3u, gr = row0 + rl;
        float pv = (gr < cfg.rows)
            ? mhc_load1(post, ulong(gr) * ulong(cfg.post_stride) + ulong(cfg.post_off) + pi, pb)
            : 0.0f;
        sm_p[rl][pi] = (cfg.post_sig != 0u) ? ((1.0f / (1.0f + exp(-pv))) * cfg.post_scale) : pv;
    } else if (tid < 192u) {
        uint rl = (tid - 160u) >> 2u, qi = tid & 3u, gr = row0 + rl;
        float qv = (gr < cfg.rows)
            ? mhc_load1(pre, ulong(gr) * ulong(cfg.pre_stride) + ulong(cfg.pre_off) + qi, qb)
            : 0.0f;
        sm_q[rl][qi] = 1.0f / (1.0f + exp(-qv)) + cfg.pre_eps;
    }
}

template <uint NSG>
static inline void mhc_row_finish(
    device const uchar *scale, device const uchar *base,
    device const uchar *norm_w, device uchar *out_norm,
    device uchar *out_proj, device const float *scratch,
    constant MhcFuseCfg &cfg, threadgroup float *sm_red,
    uint2 tg, uint tid, uint2 tpg, uint2 grid
) {
    uint row = tg.y;
    if (row >= cfg.rows) return;
    uint sg = tid >> 5u, lane = tid & 31u;
    ulong row_base = ulong(row) * ulong(cfg.ks) * 32ul;
    float sp_acc = 0.0f;
    for (uint s = lane; s < cfg.ks; s += 32u) {
        sp_acc += scratch[row_base + ulong(s) * 32ul + 25u];
    }
    float inv_pre = rsqrt(simd_sum(sp_acc) / float(cfg.dim) + cfg.norm_eps);

    if (tg.x == 0u) {
        float acc_c = 0.0f;
        if (lane < 25u) {
            for (uint s = sg; s < cfg.ks; s += NSG) {
                acc_c += scratch[row_base + ulong(s) * 32ul + lane];
            }
        }
        sm_red[sg * 32u + lane] = acc_c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < NSG; ++g) v += sm_red[g * 32u + lane];
            float sm_tot = simd_broadcast(v, ushort(24u));
            float inv_mid = rsqrt(sm_tot / float(4u * cfg.dim) + cfg.rms_eps);
            if (lane < 24u) mhc_store_proj_col(scale, base, out_proj, row, lane, v, inv_mid, cfg);
        }
    }
    mhc_scale_norm(norm_w, out_norm, row, inv_pre, cfg, tg, tid, tpg, grid);
}

template <bool FULL>
static inline void mhc_v4_accum(
    threadgroup const float2 *sm_s, uint nr, uint lane,
    float2 wa, float2 wb, float2 wc,
    thread float (&d0a)[8], thread float (&d1a)[8], thread float (&d2a)[8]
) {
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        if (FULL || r < nr) {
            float2 xv = sm_s[r * 32u + lane];
            d0a[r] += dot(xv, wa);
            d1a[r] += dot(xv, wb);
            d2a[r] += dot(xv, wc);
        }
    }
}

template <bool FULL>
static inline void mhc_v4_body(
    device const uchar *hyper, device const uchar *y, device const uchar *post,
    device const uchar *comb, device const uchar *fn_w, device const uchar *pre,
    device uchar *out_norm, device uchar *out_hyper, device float *scratch,
    constant MhcFuseCfg &cfg, threadgroup float sm_c[8][16], threadgroup float sm_p[8][4],
    threadgroup float sm_q[8][4], threadgroup float2 sm_o[4][8][32],
    uint bx, uint row0, uint nr, uint tid
) {
    uint sg = tid >> 5u, lane = tid & 31u, lc = lane * 2u, c0 = sg * 3u;
    uint gr_s = row0 + sg;
    bool ok_s = FULL || (sg < nr);
    uint hb = (cfg.bm >> 0u) & 1u, yb = (cfg.bm >> 1u) & 1u, wb = (cfg.bm >> 4u) & 1u;
    uint on_bf = (cfg.bm >> 9u) & 1u, oh_bf = (cfg.bm >> 11u) & 1u;
    ulong d_step = ulong(cfg.dim), k = d_step * 4ul;
    ulong w_c0 = ulong(c0) * k, w_c1 = w_c0 + k, w_c2 = w_c1 + k;

    uint d0 = bx * 64u, step_d = cfg.ks * 64u;
    ulong off = ulong(d0 + lc);
    float2 wa0 = mhc_load2(fn_w, w_c0 + off, wb);
    float2 wb0 = mhc_load2(fn_w, w_c1 + off, wb);
    float2 wc0 = mhc_load2(fn_w, w_c2 + off, wb);
    float2 wa1 = mhc_load2(fn_w, w_c0 + d_step + off, wb);
    float2 wb1 = mhc_load2(fn_w, w_c1 + d_step + off, wb);
    float2 wc1 = mhc_load2(fn_w, w_c2 + d_step + off, wb);

    float2 yv = float2(0.0f), h0 = float2(0.0f), h1 = float2(0.0f), h2 = float2(0.0f), h3 = float2(0.0f);
    if (ok_s) {
        ulong hbase = ulong(gr_s) * k + off;
        yv = mhc_load2(y, ulong(gr_s) * d_step + off, yb);
        h0 = mhc_load2(hyper, hbase, hb);
        h1 = mhc_load2(hyper, hbase + d_step, hb);
        h2 = mhc_load2(hyper, hbase + 2ul * d_step, hb);
        h3 = mhc_load2(hyper, hbase + 3ul * d_step, hb);
    }
    mhc_v4_load_gates(post, comb, pre, row0, tid, cfg, sm_c, sm_p, sm_q);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float d0a[8], d1a[8], d2a[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) { d0a[r] = 0.0f; d1a[r] = 0.0f; d2a[r] = 0.0f; }
    float sq_mid = 0.0f, sq_pre = 0.0f;

    for (; d0 < cfg.dim; d0 += step_d) {
        if (ok_s) {
            float2 vp = float2(0.0f);
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                float ps = sm_p[sg][s];
                float c00 = sm_c[sg][s * 4u], c01 = sm_c[sg][s * 4u + 1u];
                float c02 = sm_c[sg][s * 4u + 2u], c03 = sm_c[sg][s * 4u + 3u];
                float2 ov = fma(ps, yv, fma(c00, h0, fma(c01, h1, fma(c02, h2, c03 * h3))));
                mhc_store2_rt(out_hyper, (ulong(gr_s) * 4ul + s) * d_step + off, ov, oh_bf);
                sq_mid += dot(ov, ov);
                vp = fma(sm_q[sg][s], ov, vp);
                sm_o[s][sg][lane] = ov;
            }
            sq_pre += dot(vp, vp);
            mhc_store2(out_norm, ulong(gr_s) * d_step + off, vp, on_bf);
        }
        float2 wa2 = mhc_load2(fn_w, w_c0 + 2ul * d_step + off, wb);
        float2 wb2 = mhc_load2(fn_w, w_c1 + 2ul * d_step + off, wb);
        float2 wc2 = mhc_load2(fn_w, w_c2 + 2ul * d_step + off, wb);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 wa3 = mhc_load2(fn_w, w_c0 + 3ul * d_step + off, wb);
        float2 wb3 = mhc_load2(fn_w, w_c1 + 3ul * d_step + off, wb);
        float2 wc3 = mhc_load2(fn_w, w_c2 + 3ul * d_step + off, wb);
        mhc_v4_accum<FULL>(&sm_o[0][0][0], nr, lane, wa0, wb0, wc0, d0a, d1a, d2a);

        uint d_next = d0 + step_d;
        bool more = (d_next < cfg.dim);
        if (more) {
            ulong noff = ulong(d_next + lc);
            wa0 = mhc_load2(fn_w, w_c0 + noff, wb);
            wb0 = mhc_load2(fn_w, w_c1 + noff, wb);
            wc0 = mhc_load2(fn_w, w_c2 + noff, wb);
        }
        mhc_v4_accum<FULL>(&sm_o[1][0][0], nr, lane, wa1, wb1, wc1, d0a, d1a, d2a);

        if (more) {
            ulong noff = ulong(d_next + lc);
            wa1 = mhc_load2(fn_w, w_c0 + d_step + noff, wb);
            wb1 = mhc_load2(fn_w, w_c1 + d_step + noff, wb);
            wc1 = mhc_load2(fn_w, w_c2 + d_step + noff, wb);
            if (ok_s) {
                ulong nhb = ulong(gr_s) * k + noff;
                yv = mhc_load2(y, ulong(gr_s) * d_step + noff, yb);
                h0 = mhc_load2(hyper, nhb, hb);
                h1 = mhc_load2(hyper, nhb + d_step, hb);
                h2 = mhc_load2(hyper, nhb + 2ul * d_step, hb);
                h3 = mhc_load2(hyper, nhb + 3ul * d_step, hb);
            }
        }
        mhc_v4_accum<FULL>(&sm_o[2][0][0], nr, lane, wa2, wb2, wc2, d0a, d1a, d2a);
        mhc_v4_accum<FULL>(&sm_o[3][0][0], nr, lane, wa3, wb3, wc3, d0a, d1a, d2a);

        if (more) {
            off = ulong(d_next + lc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        if (FULL || r < nr) {
            float s0 = simd_sum(d0a[r]), s1 = simd_sum(d1a[r]), s2 = simd_sum(d2a[r]);
            if (lane == 0u) {
                ulong dst = (ulong(row0 + r) * ulong(cfg.ks) + ulong(bx)) * 32ul + ulong(c0);
                scratch[dst] = s0;
                scratch[dst + 1ul] = s1;
                scratch[dst + 2ul] = s2;
            }
        }
    }
    float sm_tot = simd_sum(sq_mid), sp_tot = simd_sum(sq_pre);
    if (lane == 0u && ok_s) {
        ulong sb = (ulong(gr_s) * ulong(cfg.ks) + ulong(bx)) * 32ul;
        scratch[sb + 24ul] = sm_tot;
        scratch[sb + 25ul] = sp_tot;
    }
}

// Pipelined 4-stream shared-activation SIMT fused post-mix, RMS-proj, pre-norm.
kernel void mhcm_prp_v4(MHCM_PRP_ARGS) {
    threadgroup float sm_c[8][16], sm_p[8][4], sm_q[8][4];
    threadgroup float2 sm_o[4][8][32];
    if (cfg.phase != 0u) {
        mhc_row_finish<8u>(
            scale, base, norm_w, out_norm, out_proj, scratch, cfg,
            (threadgroup float *)&sm_o[0][0][0], tg, tid, tpg, grid);
        return;
    }
    uint row0 = tg.y * 8u;
    if (tg.x >= cfg.ks || tg.x * 64u >= cfg.dim || row0 >= cfg.rows) return;
    uint nr = min(8u, cfg.rows - row0);
    if (nr == 8u) {
        mhc_v4_body<true>(
            hyper, y, post, comb, fn_w, pre, out_norm, out_hyper, scratch, cfg,
            sm_c, sm_p, sm_q, sm_o, tg.x, row0, 8u, tid);
    } else {
        mhc_v4_body<false>(
            hyper, y, post, comb, fn_w, pre, out_norm, out_hyper, scratch, cfg,
            sm_c, sm_p, sm_q, sm_o, tg.x, row0, nr, tid);
    }
}

#if __METAL_VERSION__ >= 400
using MhcNax32A16 = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>;
using MhcNax32A32 = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>;
using MhcNax32B = tensor<threadgroup bfloat, extents<int32_t, 32, 24>, tensor_inline>;

static inline void mhc_naxf_wload(
    device const uchar *fn_w, uint dim, uint d0, uint s, uint wr, uint wc, uint tid,
    thread float4 &fw0, thread float4 &fw1
) {
    ulong k = ulong(dim) * 4ul;
    device const float *wp = (device const float *)fn_w + ulong(s) * ulong(dim) + d0 + wc;
    fw0 = *(device const float4 *)(wp + ulong(wr) * k);
    fw1 = (tid < 64u) ? *(device const float4 *)(wp + ulong(wr + 16u) * k) : float4(0.0f);
}

static inline void mhc_naxf_wput(
    threadgroup bfloat *wb_s, uint wr, uint wc, uint tid, float4 fw0, float4 fw1
) {
    *(threadgroup bfloat4 *)(wb_s + wr * 40u + wc) = bfloat4(fw0);
    if (tid < 64u) *(threadgroup bfloat4 *)(wb_s + (wr + 16u) * 40u + wc) = bfloat4(fw1);
}

static inline void mhc_naxf_row(
    device const uchar *hyper, device const uchar *y, device uchar *out_hyper,
    uint r, uint rl, uint d0, uint s, uint lc, constant MhcFuseCfg &cfg,
    threadgroup const float *sm_c, threadgroup const float *sm_p,
    threadgroup const float *sm_q, threadgroup bfloat *xs_s,
    thread float &sq_mid, thread float4 &vp
) {
    float4 ov = float4(0.0f);
    if (r < cfg.rows) {
        uint hb = (cfg.bm >> 0u) & 1u, yb = (cfg.bm >> 1u) & 1u, oh_bf = (cfg.bm >> 11u) & 1u;
        ulong k = ulong(cfg.dim) * 4ul, off = ulong(d0 + lc), hb0 = ulong(r) * k + off;
        float4 yv = mhc_load4(y, ulong(r) * ulong(cfg.dim) + off, yb);
        float4 h0 = mhc_load4(hyper, hb0, hb);
        float4 h1 = mhc_load4(hyper, hb0 + cfg.dim, hb);
        float4 h2 = mhc_load4(hyper, hb0 + 2ul * cfg.dim, hb);
        float4 h3 = mhc_load4(hyper, hb0 + 3ul * cfg.dim, hb);
        float ps = sm_p[r * 4u + s], qs = sm_q[r * 4u + s];
        uint cb_i = r * 16u + s * 4u;
        float c0 = sm_c[cb_i], c1 = sm_c[cb_i + 1u];
        float c2 = sm_c[cb_i + 2u], c3 = sm_c[cb_i + 3u];
        ov = fma(ps, yv, fma(c0, h0, fma(c1, h1, fma(c2, h2, c3 * h3))));
        mhc_store4_rt(out_hyper, (ulong(r) * 4ul + s) * ulong(cfg.dim) + off, ov, oh_bf);
        sq_mid += dot(ov, ov);
        vp = fma(qs, ov, vp);
    }
    *(threadgroup bfloat4 *)(xs_s + rl * 40u + lc) = bfloat4(ov);
}

static inline void mhc_naxf_sq(
    device float *scratch, uint r, uint bx, uint tid, uint ks, uint rows, float sq_mid, float sq_pre
) {
    for (uint sh = 1u; sh < 8u; sh <<= 1u) {
        sq_mid += simd_shuffle_xor(sq_mid, sh);
        sq_pre += simd_shuffle_xor(sq_pre, sh);
    }
    if ((tid & 7u) == 0u && r < rows) {
        ulong sb = (ulong(r) * ulong(ks) + ulong(bx)) * 32ul;
        scratch[sb + 24u] = sq_mid;
        scratch[sb + 25u] = sq_pre;
    }
}

template <bool W_BF16, uint BM, typename TgA, typename Op, typename Acc>
static inline void mhc_naxf_run(
    thread Op &op, thread Acc &acc, threadgroup bfloat *xs_s,
    threadgroup bfloat *wb_s, device const uchar *fn_w, uint dim, uint d0, uint s
) {
    TgA ta(xs_s, extents<int32_t, 32, int(BM)>(), array<int32_t, 2>({1, 40}));
    if constexpr (W_BF16) {
        ulong k = ulong(dim) * 4ul;
        MhcNaxDevB tb((device bfloat *)fn_w + ulong(s) * ulong(dim) + d0,
                      dextents<int32_t, 2>(32, 24), array<int32_t, 2>({1, int(k)}));
        op.run(ta, tb, acc);
    } else {
        MhcNax32B tb(wb_s, extents<int32_t, 32, 24>(), array<int32_t, 2>({1, 40}));
        op.run(ta, tb, acc);
    }
}

template <typename Acc>
static inline void mhc_naxf_store(
    thread Acc &acc, device float *scratch, uint row_off, uint bx, uint ks, uint rows
) {
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto at = acc.get_multidimensional_index(i);
        uint col = uint(at[0]), row = row_off + uint(at[1]);
        if (col < 24u && row < rows) {
            scratch[(ulong(row) * ulong(ks) + ulong(bx)) * 32ul + col] = acc[i];
        }
    }
}

static inline void mhc_naxf_flush_norm(
    device uchar *out_norm, uint r, uint d0, uint lc, uint on_bf,
    constant MhcFuseCfg &cfg, float4 vp, thread float &sq_p
) {
    if (r < cfg.rows) {
        sq_p += dot(vp, vp);
        mhc_store4(out_norm, ulong(r) * ulong(cfg.dim) + ulong(d0 + lc), vp, on_bf);
    }
}

template <bool W_BF16>
static inline void mhc_naxf_prefetch_w(
    device const uchar *fn_w, uint d0, uint s, uint wr, uint wc, uint tid,
    constant MhcFuseCfg &cfg, thread float4 &fw0, thread float4 &fw1
) {
    if constexpr (!W_BF16) {
        uint d0_n = (s < 3u) ? d0 : (d0 + cfg.ks * 32u);
        uint s_n = (s < 3u) ? (s + 1u) : 0u;
        if (d0_n < cfg.dim) mhc_naxf_wload(fn_w, cfg.dim, d0_n, s_n, wr, wc, tid, fw0, fw1);
    }
}

template <bool W_BF16, uint BM, typename TgA, typename MatB>
static inline void mhc_naxf_body(
    device const uchar *hyper, device const uchar *y, device const uchar *post,
    device const uchar *comb, device const uchar *fn_w, device const uchar *pre,
    device uchar *out_norm, device uchar *out_hyper, device float *scratch,
    constant MhcFuseCfg &cfg, threadgroup float *sm_c, threadgroup float *sm_p,
    threadgroup float *sm_q, threadgroup bfloat *xs, threadgroup bfloat *ws_buf,
    uint bx, uint tid
) {
    if (bx * 32u >= cfg.dim || cfg.rows == 0u) return;
    uint on_bf = (cfg.bm >> 9u) & 1u;
    uint lr = tid >> 3u, lc = (tid & 7u) * 4u, wr = tid >> 3u, wc = (tid & 7u) * 4u;

    float4 fw0 = float4(0.0f), fw1 = float4(0.0f);
    if constexpr (!W_BF16) mhc_naxf_wload(fn_w, cfg.dim, bx * 32u, 0u, wr, wc, tid, fw0, fw1);
    mhc_load_gates(post, comb, pre, 0u, cfg.rows, tid, 128u, true, cfg, sm_c, sm_p, sm_q);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int TILE_M = (BM == 64u) ? 32 : int(BM);
    constexpr uint NH = BM / 16u;
    constexpr auto desc = matmul2d_descriptor(
        TILE_M, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc0 = op.template get_destination_cooperative_tensor<TgA, MatB, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<TgA, MatB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) acc0[i] = 0.0f;
    if constexpr (BM == 64u) {
        #pragma unroll
        for (uint16_t i = 0; i < acc1.get_capacity(); ++i) acc1[i] = 0.0f;
    }

    float sq_m[NH], sq_p[NH];
    #pragma unroll
    for (uint h = 0u; h < NH; ++h) { sq_m[h] = 0.0f; sq_p[h] = 0.0f; }

    uint step = 0u;
    for (uint d0 = bx * 32u; d0 < cfg.dim; d0 += cfg.ks * 32u) {
        float4 vp[NH];
        #pragma unroll
        for (uint h = 0u; h < NH; ++h) vp[h] = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s, ++step) {
            uint cur = step & 1u;
            threadgroup bfloat *xs0 = (BM == 64u) ? xs : (xs + cur * (BM * 40u));
            threadgroup bfloat *wb_c = ws_buf + cur * (24u * 40u);
            mhc_naxf_row(hyper, y, out_hyper, lr, lr, d0, s, lc, cfg, sm_c, sm_p, sm_q, xs0, sq_m[0], vp[0]);
            if constexpr (NH >= 2u) {
                mhc_naxf_row(hyper, y, out_hyper, lr + 16u, lr + 16u, d0, s, lc, cfg, sm_c, sm_p, sm_q, xs0, sq_m[1], vp[1]);
            }
            if constexpr (!W_BF16) mhc_naxf_wput(wb_c, wr, wc, tid, fw0, fw1);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if constexpr (BM == 64u) {
                threadgroup bfloat *xs1 = xs + 32u * 40u;
                mhc_naxf_row(hyper, y, out_hyper, lr + 32u, lr, d0, s, lc, cfg, sm_c, sm_p, sm_q, xs1, sq_m[2], vp[2]);
                mhc_naxf_row(hyper, y, out_hyper, lr + 48u, lr + 16u, d0, s, lc, cfg, sm_c, sm_p, sm_q, xs1, sq_m[3], vp[3]);
                mhc_naxf_run<W_BF16, 32u, TgA>(op, acc0, xs0, wb_c, fn_w, cfg.dim, d0, s);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                mhc_naxf_prefetch_w<W_BF16>(fn_w, d0, s, wr, wc, tid, cfg, fw0, fw1);
                mhc_naxf_run<W_BF16, 32u, TgA>(op, acc1, xs1, wb_c, fn_w, cfg.dim, d0, s);
            } else {
                mhc_naxf_prefetch_w<W_BF16>(fn_w, d0, s, wr, wc, tid, cfg, fw0, fw1);
                mhc_naxf_run<W_BF16, BM, TgA>(op, acc0, xs0, wb_c, fn_w, cfg.dim, d0, s);
            }
        }
        #pragma unroll
        for (uint h = 0u; h < NH; ++h) {
            mhc_naxf_flush_norm(out_norm, lr + h * 16u, d0, lc, on_bf, cfg, vp[h], sq_p[h]);
        }
    }
    mhc_naxf_store(acc0, scratch, 0u, bx, cfg.ks, cfg.rows);
    if constexpr (BM == 64u) mhc_naxf_store(acc1, scratch, 32u, bx, cfg.ks, cfg.rows);
    #pragma unroll
    for (uint h = 0u; h < NH; ++h) {
        mhc_naxf_sq(scratch, lr + h * 16u, bx, tid, cfg.ks, cfg.rows, sq_m[h], sq_p[h]);
    }
}

#define MHC_NAXF_KERNEL(NAME, WBF, BM, TGA, MATB, XS_LEN, WBUF_LEN) \
    kernel void NAME(MHCM_PRP_ARGS) { \
        threadgroup float sm_c[(BM) * 16u], sm_p[(BM) * 4u], sm_q[(BM) * 4u]; \
        threadgroup bfloat xs[XS_LEN], ws_buf[WBUF_LEN]; \
        if (cfg.phase != 0u) { \
            mhc_row_finish<4u>(scale, base, norm_w, out_norm, out_proj, scratch, cfg, sm_c, tg, tid, tpg, grid); \
            return; \
        } \
        mhc_naxf_body<WBF, BM, TGA, MATB>(hyper, y, post, comb, fn_w, pre, out_norm, out_hyper, scratch, cfg, sm_c, sm_p, sm_q, xs, ws_buf, tg.x, tid); \
    }

MHC_NAXF_KERNEL(mhcm_prp_n16f, false, 16u, MhcNax32A16, MhcNax32B, 2u * 16u * 40u, 2u * 24u * 40u)
MHC_NAXF_KERNEL(mhcm_prp_n16b, true, 16u, MhcNax32A16, MhcNaxDevB, 2u * 16u * 40u, 1u)
MHC_NAXF_KERNEL(mhcm_prp_n32f, false, 32u, MhcNax32A32, MhcNax32B, 2u * 32u * 40u, 2u * 24u * 40u)
MHC_NAXF_KERNEL(mhcm_prp_n32b, true, 32u, MhcNax32A32, MhcNaxDevB, 2u * 32u * 40u, 1u)
MHC_NAXF_KERNEL(mhcm_prp_n64f, false, 64u, MhcNax32A32, MhcNax32B, 2u * 32u * 40u, 2u * 24u * 40u)
MHC_NAXF_KERNEL(mhcm_prp_n64b, true, 64u, MhcNax32A32, MhcNaxDevB, 2u * 32u * 40u, 1u)
#endif
