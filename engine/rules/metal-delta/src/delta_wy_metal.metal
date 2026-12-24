#if __METAL_VERSION__ >= 400

constant uint DM_WY_THREADS = 256u;
constant float DM_WY_LIMIT = 1.0e6f;

template <uint C, uint DK>
struct DmWyPrepSmem {
    static constexpr constant uint QH = (C > 32u) ? 32u : C;
    uint row_idx[C];
    float g_cum[C];
    float exp_g[C];
    float exp_last[C];
    float beta[C];
    atomic_uint bad;
    union {
        struct {
            alignas(16) bfloat k_buf[C * DK];
            alignas(16) bfloat q_buf[QH * DK];
        } kq;
        alignas(16) float l_mat[C * C];
        struct {
            alignas(16) bfloat t_buf[C * C];
            alignas(16) bfloat b_buf[C * DK];
        } tb;
    } u;
};
static_assert(sizeof(DmWyPrepSmem<64u, 128u>) <= 26624u, "DmWyPrepSmem<64,128>");
static_assert(sizeof(DmWyPrepSmem<32u, 128u>) <= 17408u, "DmWyPrepSmem<32,128>");
static_assert(sizeof(DmWyPrepSmem<64u, 64u>) <= 18432u, "DmWyPrepSmem<64,64>");
static_assert(sizeof(DmWyPrepSmem<32u, 64u>) <= 9216u, "DmWyPrepSmem<32,64>");

template <uint C, uint DK, uint VTILE>
struct DmWyRecSmem {
    static constexpr constant uint HALF = VTILE / 2u;
    uint row_idx[C];
    float last_out[VTILE];
    atomic_uint bad;
    union {
        struct {
            alignas(16) bfloat s_plane[DK * VTILE];
            alignas(16) bfloat u_eff[C * VTILE];
        } wy;
        alignas(16) float seq_s[DK * HALF];
    } u;
};
static_assert(sizeof(DmWyRecSmem<64u, 128u, 32u>) <= 13312u, "DmWyRecSmem<64,128,32>");
static_assert(sizeof(DmWyRecSmem<64u, 128u, 16u>) <= 7168u, "DmWyRecSmem<64,128,16>");
static_assert(sizeof(DmWyRecSmem<32u, 128u, 32u>) <= 11264u, "DmWyRecSmem<32,128,32>");
static_assert(sizeof(DmWyRecSmem<32u, 128u, 16u>) <= 6144u, "DmWyRecSmem<32,128,16>");
static_assert(sizeof(DmWyRecSmem<64u, 64u, 32u>) <= 9216u, "DmWyRecSmem<64,64,32>");
static_assert(sizeof(DmWyRecSmem<32u, 64u, 32u>) <= 7168u, "DmWyRecSmem<32,64,32>");

static inline ulong dm_prep_stride(uint c_sz, uint dk, uint dv_pad) {
    return ulong(3u * c_sz * dk + c_sz * c_sz + c_sz * dv_pad + 8u);
}

template <uint ROWS, uint DK, uint THREADS>
static inline void dm_stage_qk(
    device const uchar *src,
    threadgroup const uint *row_idx,
    uint row_off,
    uint cnt,
    uint kv_heads,
    uint kh,
    uint is_bf16,
    uint tid,
    threadgroup bfloat *dst) {
    constexpr uint DK4 = DK / 4u;
    for (uint idx = tid; idx < ROWS * DK4; idx += THREADS) {
        uint lt = idx / DK4;
        uint d4 = (idx % DK4) * 4u;
        uint tk = row_off + lt;
        if (tk < cnt) {
            ulong off = (ulong(row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * ulong(DK) + ulong(d4);
            if (is_bf16) {
                *(threadgroup ushort4 *)(&dst[lt * DK + d4]) =
                    *(device const ushort4 *)(src + (off << 1u));
            } else {
                *(threadgroup bfloat4 *)(&dst[lt * DK + d4]) =
                    bfloat4(*(device const float4 *)(src + (off << 2u)));
            }
        } else {
            *(threadgroup bfloat4 *)(&dst[lt * DK + d4]) = bfloat4(bfloat(0.0f));
        }
    }
}

template <uint ROWS, uint DK>
static inline void dm_emit_scaled(
    threadgroup const bfloat *src,
    threadgroup const float *row_s,
    device bfloat *dst,
    uint row_off,
    uint cnt,
    uint tid) {
    constexpr uint DK4 = DK / 4u;
    for (uint idx = tid; idx < ROWS * DK4; idx += DM_WY_THREADS) {
        uint lt = idx / DK4;
        uint d4 = (idx % DK4) * 4u;
        uint tk = row_off + lt;
        bfloat4 out4 = bfloat4(bfloat(0.0f));
        if (tk < cnt) {
            float4 v = float4(*(threadgroup const bfloat4 *)(&src[lt * DK + d4]));
            out4 = bfloat4(v * row_s[tk]);
        }
        *(device bfloat4 *)(&dst[tk * DK + d4]) = out4;
    }
}

template <uint C, typename CT>
static inline bool dm_emit_cq(
    thread const CT &qk,
    threadgroup const float *g_cum,
    device bfloat *cq_hi,
    uint r_off,
    uint cnt) {
    bool bad = false;
    for (uint16_t i = 0; i < qk.get_capacity(); ++i) {
        if (qk.is_valid_element(i)) {
            auto at = qk.get_multidimensional_index(i);
            uint c = uint(at[0]), r = r_off + uint(at[1]);
            float cq = 0.0f;
            if (r < cnt && c <= r) {
                float ratio = (r == c) ? 1.0f : exp(g_cum[r] - g_cum[c]);
                cq = ratio * qk[i];
                if (!isfinite(cq) || fabs(cq) > DM_WY_LIMIT) bad = true;
            }
            cq_hi[r * C + c] = bfloat(cq);
        }
    }
    return bad;
}

template <uint C, typename CT>
static inline bool dm_store_tile(
    thread const CT &ct,
    device bfloat *dst,
    uint dst_stride,
    uint col_off,
    uint col_lim,
    uint cnt) {
    bool bad = false;
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto at = ct.get_multidimensional_index(i);
            uint col = col_off + uint(at[0]), row = uint(at[1]);
            float v = (row < cnt && col < col_lim) ? ct[i] : 0.0f;
            if (!isfinite(v) || fabs(v) > DM_WY_LIMIT) bad = true;
            dst[row * dst_stride + col] = bfloat(v);
        }
    }
    return bad;
}

template <uint C, uint DK>
static inline void dm_prep_body(
    device const uchar *q,
    device const uchar *k,
    device const uchar *v,
    device const uchar *decay,
    device const uchar *rate,
    device const uint *scan_buf,
    device bfloat *preps,
    float scale,
    uint seqs,
    uint heads,
    uint kv_heads,
    uint width,
    uint io,
    uint2 tg,
    uint tid,
    threadgroup DmWyPrepSmem<C, DK> &sm) {
    uint cid = tg.x, head = tg.y;
    uint n_chunks = scan_buf[0];
    if (cid >= n_chunks || head >= heads) return;
    device const WyChunkDescT<C> *descs =
        (device const WyChunkDescT<C> *)(scan_buf + wy_descs_off(seqs));
    uint cnt = descs[cid].cnt;
    if (descs[cid].dup_r != 0xFFFFFFFFu || cnt <= 1u) return;

    uint qb = io & 1u, kb = (io >> 1u) & 1u, vb = (io >> 2u) & 1u;
    uint db = (io >> 3u) & 1u, bb = (io >> 4u) & 1u;
    uint kh = head / (heads / kv_heads);
    uint dv_pad = (width + 31u) & ~31u;
    device bfloat *p_w =
        preps + (ulong(head) * ulong(n_chunks) + ulong(cid)) * dm_prep_stride(C, DK, dv_pad);
    device bfloat *p_qg = p_w + C * DK;
    device bfloat *p_kupd = p_qg + C * DK;
    device bfloat *p_cq = p_kupd + C * DK;
    device bfloat *p_u0 = p_cq + C * C;
    device float *p_meta_f = (device float *)(p_u0 + C * dv_pad);
    device uint *p_meta_u = (device uint *)p_meta_f;

    if (tid < cnt) sm.row_idx[tid] = descs[cid].row_idx[tid];
    if (tid == 0u) atomic_store_explicit(&sm.bad, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float acc_g = 0.0f, pos_g = 0.0f;
        bool bad_g = !isfinite(scale) || fabs(scale) > 64.0f;
        for (uint t = 0u; t < cnt; t++) {
            float g = slot_load1(decay, ulong(sm.row_idx[t]) * ulong(heads) + ulong(head), db);
            if (!isfinite(g) || g > 1.0f) bad_g = true;
            if (g > 0.0f) pos_g += g;
            acc_g += max(g, -104.0f);
            sm.g_cum[t] = acc_g;
        }
        if (pos_g > 8.0f) bad_g = true;
        if (bad_g) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    }
    if (tid < C) {
        float bv = (tid < cnt)
            ? slot_load1(rate, ulong(sm.row_idx[tid]) * ulong(heads) + ulong(head), bb)
            : 0.0f;
        if (!isfinite(bv) || fabs(bv) > 16.0f) {
            atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
        }
        sm.beta[tid] = bv;
    }

    constexpr uint QH = DmWyPrepSmem<C, DK>::QH;
    dm_stage_qk<C, DK, DM_WY_THREADS>(k, sm.row_idx, 0u, cnt, kv_heads, kh, kb, tid, sm.u.kq.k_buf);
    dm_stage_qk<QH, DK, DM_WY_THREADS>(q, sm.row_idx, 0u, cnt, kv_heads, kh, qb, tid, sm.u.kq.q_buf);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
        if (tid == 0u) p_meta_u[1] = 1u;
        return;
    }
    if (tid < C) {
        float gc = (tid < cnt) ? sm.g_cum[tid] : 0.0f;
        sm.exp_g[tid] = (tid < cnt) ? exp(gc) : 0.0f;
        sm.exp_last[tid] = (tid < cnt) ? exp(sm.g_cum[cnt - 1u] - gc) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    dm_emit_scaled<C, DK>(sm.u.kq.k_buf, sm.exp_last, p_kupd, 0u, cnt, tid);
    dm_emit_scaled<QH, DK>(sm.u.kq.q_buf, sm.exp_g, p_qg, 0u, cnt, tid);

    WyMul<C, C, DK, false, true, 8u> kk_mul;
    WyTgB tk_t = wy_tg_view(sm.u.kq.k_buf, DK, C);

    bool local_bad = false;
    if constexpr (C == 64u) {
        WyMul<32u, 32u, DK, false, true, 8u> qk0_mul;
        WyMul<32u, 64u, DK, false, true, 8u> qk1_mul;
        WyTgB tq_h = wy_tg_view(sm.u.kq.q_buf, DK, 32u);
        WyTgB tk0 = wy_tg_view(sm.u.kq.k_buf, DK, 32u);
        {
            auto qk0 = qk0_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
            qk0_mul.run(tq_h, tk0, qk0);
            local_bad |= dm_emit_cq<64u>(qk0, sm.g_cum, p_cq, 0u, cnt);
        }
        for (uint idx = tid; idx < 1024u; idx += DM_WY_THREADS) {
            p_cq[(idx >> 5u) * 64u + 32u + (idx & 31u)] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dm_stage_qk<32u, DK, DM_WY_THREADS>(
            q, sm.row_idx, 32u, cnt, kv_heads, kh, qb, tid, sm.u.kq.q_buf);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dm_emit_scaled<32u, DK>(sm.u.kq.q_buf, sm.exp_g, p_qg, 32u, cnt, tid);
        {
            auto qk1 = qk1_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
            qk1_mul.run(tq_h, tk_t, qk1);
            local_bad |= dm_emit_cq<64u>(qk1, sm.g_cum, p_cq, 32u, cnt);
        }
    } else {
        WyTgB tq_t = wy_tg_view(sm.u.kq.q_buf, DK, C);
        auto qk = kk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
        kk_mul.run(tq_t, tk_t, qk);
        local_bad |= dm_emit_cq<C>(qk, sm.g_cum, p_cq, 0u, cnt);
    }

    auto kk = kk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    kk_mul.run(tk_t, tk_t, kk);

    for (uint16_t i = 0; i < kk.get_capacity(); ++i) {
        if (kk.is_valid_element(i)) {
            auto at = kk.get_multidimensional_index(i);
            uint c = uint(at[0]), r = uint(at[1]);
            float mval = (r < cnt && c < r) ? (sm.beta[r] * exp(sm.g_cum[r] - sm.g_cum[c]) * kk[i]) : 0.0f;
            if (!isfinite(mval) || fabs(mval) > 64.0f) local_bad = true;
            kk[i] = mval;
        }
    }
    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
        if (tid == 0u) p_meta_u[1] = 1u;
        return;
    }

    wy_ct_smem<C>(kk, sm.u.l_mat);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    wy_invert<C>(sm.u.l_mat, cnt, tid, tid >> 5u, tid & 31u);

    constexpr uint T_PER = (C * C) / DM_WY_THREADS;
    bfloat t_reg[T_PER];
    #pragma unroll
    for (uint u = 0u; u < T_PER; u++) {
        uint idx = tid + u * DM_WY_THREADS;
        uint r = idx / C, c = idx % C;
        float tv = (r < cnt && c <= r) ? sm.u.l_mat[idx] : 0.0f;
        if (!isfinite(tv) || fabs(tv) > 256.0f) local_bad = true;
        t_reg[u] = bfloat(tv);
    }
    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
        if (tid == 0u) p_meta_u[1] = 1u;
        return;
    }
    #pragma unroll
    for (uint u = 0u; u < T_PER; u++) {
        sm.u.tb.t_buf[tid + u * DM_WY_THREADS] = t_reg[u];
    }

    // Stage K_bg = diag(beta * exp_g) * K and compute W = T @ K_bg.
    constexpr uint DK4 = DK / 4u;
    for (uint idx = tid; idx < C * DK4; idx += DM_WY_THREADS) {
        uint r = idx / DK4, d4 = (idx % DK4) * 4u;
        bfloat4 kb4 = bfloat4(bfloat(0.0f));
        if (r < cnt) {
            ulong off = (ulong(sm.row_idx[r]) * ulong(kv_heads) + ulong(kh)) * ulong(DK) + ulong(d4);
            float4 kf = slot_load4(k, off, kb);
            kb4 = bfloat4(kf * (sm.beta[r] * sm.exp_g[r]));
        }
        *(threadgroup bfloat4 *)(&sm.u.tb.b_buf[r * DK + d4]) = kb4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    WyMul<C, 32u, C, false, false, 8u> tri_mul;
    WyTgB tt = wy_tg_view(sm.u.tb.t_buf, C, C);
    for (uint d0 = 0u; d0 < DK; d0 += 32u) {
        WyTgB tb = wy_tg_view_s(sm.u.tb.b_buf + d0, 32u, C, DK);
        auto w_ct = tri_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
        tri_mul.run(tt, tb, w_ct);
        local_bad |= dm_store_tile<C>(w_ct, p_w, DK, d0, DK, cnt);
    }

    // Stage V_b = diag(beta) * V and compute U_0 = T @ V_b.
    for (uint v0 = 0u; v0 < dv_pad; v0 += DK) {
        uint v_tile = min(DK, dv_pad - v0);
        uint vt4 = v_tile >> 2u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < C * vt4; idx += DM_WY_THREADS) {
            uint r = idx / vt4, vc = (idx % vt4) << 2u;
            uint j_col = v0 + vc;
            bfloat4 vb4 = bfloat4(bfloat(0.0f));
            if (r < cnt && j_col < width) {
                ulong off = (ulong(sm.row_idx[r]) * ulong(heads) + ulong(head)) * ulong(width)
                    + ulong(j_col);
                vb4 = bfloat4(slot_load4(v, off, vb) * sm.beta[r]);
            }
            *(threadgroup bfloat4 *)(&sm.u.tb.b_buf[r * v_tile + vc]) = vb4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s0 = 0u; s0 < v_tile; s0 += 32u) {
            WyTgB tv_b = wy_tg_view_s(sm.u.tb.b_buf + s0, 32u, C, v_tile);
            auto u_ct = tri_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
            tri_mul.run(tt, tv_b, u_ct);
            local_bad |= dm_store_tile<C>(u_ct, p_u0, dv_pad, v0 + s0, width, cnt);
        }
    }

    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        p_meta_f[0] = sm.exp_g[cnt - 1u];
        p_meta_u[1] = atomic_load_explicit(&sm.bad, memory_order_relaxed) ? 1u : 0u;
    }
}

template <uint DK, uint VTILE, uint NSG>
static inline void dm_seq_chunk(
    threadgroup float *seq_s,
    threadgroup const uint *row_idx,
    threadgroup float *last_out,
    device const uchar *q,
    device const uchar *k,
    device const uchar *v,
    device const uchar *decay,
    device const uchar *rate,
    device uchar *out,
    float scale,
    uint heads,
    uint kv_heads,
    uint width,
    uint h,
    uint kh,
    uint j_base,
    uint io,
    uint cnt,
    uint sg,
    uint lane) {
    uint qb = io & 1u, kb = (io >> 1u) & 1u, vb = (io >> 2u) & 1u;
    uint db = (io >> 3u) & 1u, bb = (io >> 4u) & 1u, ob = (io >> 5u) & 1u;
    constexpr uint I_PER = DK / 32u;
    uint i_base = lane * I_PER;
    for (uint j_loc = sg; j_loc < VTILE; j_loc += NSG) {
        uint j_col = j_base + j_loc;
        if (j_col >= width) continue;
        float sv[I_PER];
        #pragma unroll
        for (uint u = 0u; u < I_PER; u++) {
            sv[u] = seq_s[(i_base + u) * VTILE + j_loc];
        }
        for (uint c = 0u; c < cnt; c++) {
            uint r = row_idx[c];
            ulong rh = ulong(r) * ulong(heads) + ulong(h);
            ulong qk_off = (ulong(r) * ulong(kv_heads) + ulong(kh)) * ulong(DK) + ulong(i_base);
            float fade = exp(slot_load1(decay, rh, db));
            float beta = slot_load1(rate, rh, bb);
            float v_in = slot_load1(v, rh * ulong(width) + ulong(j_col), vb);
            float p = 0.0f;
            float kv[I_PER];
            if constexpr (I_PER == 4u) {
                float4 k4 = slot_load4(k, qk_off, kb);
                kv[0] = k4.x; kv[1] = k4.y; kv[2] = k4.z; kv[3] = k4.w;
            } else {
                float2 k2 = slot_load2(k, qk_off, kb);
                kv[0] = k2.x; kv[1] = k2.y;
            }
            #pragma unroll
            for (uint u = 0u; u < I_PER; u++) {
                sv[u] *= fade;
                p = fma(sv[u], kv[u], p);
            }
            float chg = (v_in - simd_sum(p)) * beta;
            float qv[I_PER];
            if constexpr (I_PER == 4u) {
                float4 q4 = slot_load4(q, qk_off, qb);
                qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
            } else {
                float2 q2 = slot_load2(q, qk_off, qb);
                qv[0] = q2.x; qv[1] = q2.y;
            }
            float o = 0.0f;
            #pragma unroll
            for (uint u = 0u; u < I_PER; u++) {
                sv[u] = fma(kv[u], chg, sv[u]);
                o = fma(sv[u], qv[u], o);
            }
            float y = simd_sum(o) * scale;
            if (lane == 0u) {
                slot_store1(out, rh * ulong(width) + ulong(j_col), y, ob);
                if (c + 1u == cnt) last_out[j_loc] = y;
            }
        }
        #pragma unroll
        for (uint u = 0u; u < I_PER; u++) {
            seq_s[(i_base + u) * VTILE + j_loc] = sv[u];
        }
    }
}

template <uint C, uint DK, uint VTILE, uint NSG, typename ST>
static inline bool dm_chunk_wy(
    thread ST &S,
    device const bfloat *p_w,
    uint dv_pad,
    device uchar *out,
    float scale,
    uint heads,
    uint width,
    uint head,
    uint j_base,
    uint ob,
    uint cnt,
    threadgroup DmWyRecSmem<C, DK, VTILE> &sm) {
    device const bfloat *p_qg = p_w + C * DK;
    device const bfloat *p_kupd = p_qg + C * DK;
    device const bfloat *p_cq = p_kupd + C * DK;
    device const bfloat *p_u0 = p_cq + C * C;
    device const float *p_meta = (device const float *)(p_u0 + C * dv_pad);
    float exp_g_last = p_meta[0];

    wy_pack_s<VTILE>(S, sm.u.wy.s_plane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    WyMul<C, VTILE, DK, false, false, NSG> qk_mul;
    WyTgB ts_p = wy_tg_view(sm.u.wy.s_plane, VTILE, DK);

    {
        WyDevB tw = wy_dev_view(p_w, DK, C, DK);
        auto ws = qk_mul.template get_destination_cooperative_tensor<WyDevB, WyTgB, float>();
        qk_mul.run(tw, ts_p, ws);
        bool local_bad = false;
        for (uint16_t i = 0; i < ws.get_capacity(); ++i) {
            if (ws.is_valid_element(i)) {
                auto at = ws.get_multidimensional_index(i);
                uint col = uint(at[0]), row = uint(at[1]);
                float ue = 0.0f;
                if (row < cnt && j_base + col < width) {
                    ue = float(p_u0[row * dv_pad + j_base + col]) - ws[i];
                    if (!isfinite(ue) || fabs(ue) > DM_WY_LIMIT) local_bad = true;
                }
                sm.u.wy.u_eff[row * VTILE + col] = bfloat(ue);
            }
        }
        if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    }

    {
        WyDevB tqg = wy_dev_view(p_qg, DK, C, DK);
        auto pq = qk_mul.template get_destination_cooperative_tensor<WyDevB, WyTgB, float>();
        qk_mul.run(tqg, ts_p, pq);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) return false;

        WyAcc<C, VTILE, C, false, false, NSG> o_acc;
        WyDevB tcq = wy_dev_view(p_cq, C, C, C);
        WyTgB tu = wy_tg_view(sm.u.wy.u_eff, VTILE, C);
        o_acc.run(tcq, tu, pq);
        wy_emit_pq(pq, sm.row_idx, sm.last_out, out, scale, cnt, heads, head, width, j_base, ob);
    }

    wy_scale_ct(S, exp_g_last);
    WyAcc<DK, VTILE, C, true, false, NSG> upd_acc;
    WyDevB tkupd = wy_dev_view(p_kupd, DK, C, DK);
    WyTgB tu = wy_tg_view(sm.u.wy.u_eff, VTILE, C);
    upd_acc.run(tkupd, tu, S);
    return true;
}

template <uint HALF, typename CT>
static inline void dm_ct_smem_half(thread const CT &ct, threadgroup float *dst, uint col0) {
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto at = ct.get_multidimensional_index(i);
            uint c = uint(at[0]);
            if (c >= col0 && c < col0 + HALF) {
                dst[uint(at[1]) * HALF + (c - col0)] = ct[i];
            }
        }
    }
}

template <uint HALF, typename CT>
static inline void dm_smem_ct_half(threadgroup const float *src, thread CT &ct, uint col0) {
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto at = ct.get_multidimensional_index(i);
            uint c = uint(at[0]);
            if (c >= col0 && c < col0 + HALF) {
                ct[i] = src[uint(at[1]) * HALF + (c - col0)];
            }
        }
    }
}

template <uint C, uint DK, uint VTILE, uint NSG>
static inline void dm_rec_body(
    device const uchar *q,
    device const uchar *k,
    device const uchar *v,
    device const uchar *decay,
    device const uchar *rate,
    device const uint *slots,
    device const uint *positions,
    device const float *state,
    device const uint *scan_buf,
    device const bfloat *preps,
    device uchar *out,
    device float *keep,
    float scale,
    uint seqs,
    uint heads,
    uint kv_heads,
    uint width,
    uint rows,
    uint io,
    uint2 tg,
    uint tid,
    threadgroup DmWyRecSmem<C, DK, VTILE> &sm) {
    constexpr uint THREADS = NSG * 32u;
    constexpr uint HALF = VTILE / 2u;
    uint sh = tg.y, seq = sh / heads, head = sh % heads;
    if (seq >= seqs || rows == 0u) return;

    uint j_base = tg.x * VTILE, sg = tid >> 5u, lane = tid & 31u;
    uint ob = (io >> 5u) & 1u, kh = head / (heads / kv_heads);
    ulong st_base = ulong(sh) * ulong(DK) * ulong(width);
    uint dv_pad = (width + 31u) & ~31u;
    ulong p_stride = dm_prep_stride(C, DK, dv_pad);
    uint n_chunks = scan_buf[0];

    if (scan_buf[1] != 0u) {
        for (uint hi = 0u; hi < 2u; hi++) {
            uint j_base = tg.x * VTILE + hi * HALF;
            if (j_base >= width) break;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            WY_OVF_LOOP(
                DK,
                HALF,
                THREADS,
                true,
                false,
                dm_seq_chunk<DK, HALF, NSG>(
                    sm.u.seq_s, sm.row_idx, sm.last_out, q, k, v, decay, rate, out, scale,
                    heads, kv_heads, width, head, kh, j_base, io, 1u, sg, lane));
        }
        return;
    }

    device const WyChunkDescT<C> *descs =
        (device const WyChunkDescT<C> *)(scan_buf + wy_descs_off(seqs));
    uint cid = (scan_buf + 4u)[seq];
    if (cid == 0xFFFFFFFFu) return;

    auto S = wy_make_state<DK, VTILE, C, NSG>(descs[cid], state, st_base, width, j_base);
    bool loaded = false;
    uint prev_row = 0xFFFFFFFFu;
    while (cid != 0xFFFFFFFFu) {
        device const WyChunkDescT<C> &desc = descs[cid];
        uint next_cid = desc.next_cid;
        uint cnt = wy_begin_chunk(
            desc, S, sm.row_idx, sm.bad, sm.last_out, out, heads, head, width, j_base,
            ob, 0u, tid, VTILE, prev_row, loaded);
        if (cnt == 0xFFFFFFFFu) { cid = next_cid; continue; }
        if (cnt == 0u) break;

        device const bfloat *p_w =
            preps + (ulong(head) * ulong(n_chunks) + ulong(cid)) * p_stride;
        device const uint *p_meta_u = (device const uint *)(p_w + (p_stride - 8ull));
        bool ok = (cnt > 1u) && (p_meta_u[1] == 0u) && dm_chunk_wy<C, DK, VTILE, NSG>(
            S, p_w, dv_pad, out, scale, heads, width, head, j_base, ob, cnt, sm);
        if (!ok) {
            for (uint hi = 0u; hi < 2u; hi++) {
                uint col0 = hi * HALF;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                dm_ct_smem_half<HALF>(S, sm.u.seq_s, col0);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                dm_seq_chunk<DK, HALF, NSG>(
                    sm.u.seq_s, sm.row_idx, sm.last_out + col0, q, k, v, decay, rate, out, scale,
                    heads, kv_heads, width, head, kh, j_base + col0, io, cnt, sg, lane);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                dm_smem_ct_half<HALF>(sm.u.seq_s, S, col0);
            }
        }
        prev_row = sm.row_idx[cnt - 1u];
        cid = next_cid;
        if (cid != 0xFFFFFFFFu) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (loaded) wy_store_state(S, keep, st_base, width, j_base);
}

#define DM_WY_SCAN_ENTRY(NAME, MAX_C)                                             \
kernel void NAME(                                                                 \
    device const uint *slots [[buffer(0)]],                                       \
    device const uint *positions [[buffer(1)]],                                   \
    device uint *scan_buf [[buffer(2)]],                                          \
    constant uint &seqs [[buffer(3)]],                                            \
    constant uint &rows [[buffer(4)]],                                            \
    constant uint &max_toks [[buffer(5)]],                                        \
    constant uint &max_chunks [[buffer(6)]],                                      \
    uint tid [[thread_index_in_threadgroup]]) {                                   \
    threadgroup WyScanSmem<MAX_C> sm;                                             \
    wy_scan_body<MAX_C>(slots, positions, scan_buf, seqs, rows, max_toks, max_chunks, tid, sm); \
}

DM_WY_SCAN_ENTRY(dm_wy_scan_c64, 64u)
DM_WY_SCAN_ENTRY(dm_wy_scan_c32, 32u)

#define DM_WY_PREP_ENTRY(NAME, C, DK)                                             \
kernel void NAME(                                                                 \
    device const uchar *q [[buffer(0)]],                                          \
    device const uchar *k [[buffer(1)]],                                          \
    device const uchar *v [[buffer(2)]],                                          \
    device const uchar *decay [[buffer(3)]],                                      \
    device const uchar *rate [[buffer(4)]],                                       \
    device const uint *scan_buf [[buffer(5)]],                                    \
    device bfloat *preps [[buffer(6)]],                                           \
    constant float &scale [[buffer(7)]],                                          \
    constant uint &seqs [[buffer(8)]],                                            \
    constant uint &heads [[buffer(9)]],                                           \
    constant uint &kv_heads [[buffer(10)]],                                       \
    constant uint &width [[buffer(11)]],                                          \
    constant uint &io [[buffer(12)]],                                             \
    uint2 tg [[threadgroup_position_in_grid]],                                    \
    uint tid [[thread_index_in_threadgroup]]) {                                   \
    threadgroup DmWyPrepSmem<C, DK> sm;                                           \
    dm_prep_body<C, DK>(                                                          \
        q, k, v, decay, rate, scan_buf, preps, scale, seqs, heads, kv_heads,      \
        width, io, tg, tid, sm);                                                  \
}

DM_WY_PREP_ENTRY(dm_wy_prep_c64_128, 64u, 128u)
DM_WY_PREP_ENTRY(dm_wy_prep_c64_64, 64u, 64u)
DM_WY_PREP_ENTRY(dm_wy_prep_c32_128, 32u, 128u)
DM_WY_PREP_ENTRY(dm_wy_prep_c32_64, 32u, 64u)

#define DM_WY_REC_ENTRY(NAME, C, DK, VTILE, NSG)                                  \
kernel void NAME(                                                                 \
    device const uchar *q [[buffer(0)]],                                          \
    device const uchar *k [[buffer(1)]],                                          \
    device const uchar *v [[buffer(2)]],                                          \
    device const uchar *decay [[buffer(3)]],                                      \
    device const uchar *rate [[buffer(4)]],                                       \
    device const uint *slots [[buffer(5)]],                                       \
    device const uint *positions [[buffer(6)]],                                   \
    device const float *state [[buffer(7)]],                                      \
    device const uint *scan_buf [[buffer(8)]],                                    \
    device const bfloat *preps [[buffer(9)]],                                     \
    device uchar *out [[buffer(10)]],                                             \
    device float *keep [[buffer(11)]],                                            \
    constant float &scale [[buffer(12)]],                                         \
    constant uint &seqs [[buffer(13)]],                                           \
    constant uint &heads [[buffer(14)]],                                          \
    constant uint &kv_heads [[buffer(15)]],                                       \
    constant uint &width [[buffer(16)]],                                          \
    constant uint &rows [[buffer(17)]],                                           \
    constant uint &io [[buffer(18)]],                                             \
    uint2 tg [[threadgroup_position_in_grid]],                                    \
    uint tid [[thread_index_in_threadgroup]]) {                                   \
    threadgroup DmWyRecSmem<C, DK, VTILE> sm;                                     \
    dm_rec_body<C, DK, VTILE, NSG>(                                               \
        q, k, v, decay, rate, slots, positions, state, scan_buf, preps, out, keep,\
        scale, seqs, heads, kv_heads, width, rows, io, tg, tid, sm);              \
}

DM_WY_REC_ENTRY(dm_wy_rec_c64_128_v32, 64u, 128u, 32u, 8u)
DM_WY_REC_ENTRY(dm_wy_rec_c64_128_v16, 64u, 128u, 16u, 4u)
DM_WY_REC_ENTRY(dm_wy_rec_c32_128_v32, 32u, 128u, 32u, 8u)
DM_WY_REC_ENTRY(dm_wy_rec_c32_128_v16, 32u, 128u, 16u, 4u)
DM_WY_REC_ENTRY(dm_wy_rec_c64_64_v32, 64u, 64u, 32u, 8u)
DM_WY_REC_ENTRY(dm_wy_rec_c32_64_v32, 32u, 64u, 32u, 8u)

#endif
