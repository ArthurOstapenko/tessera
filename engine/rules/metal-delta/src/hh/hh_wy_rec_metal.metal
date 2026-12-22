#if __METAL_VERSION__ >= 400
template <bool F32_KQ>
struct WyRecSmem {
    uint row_idx[MDH_WY_C];
    float exp_g[MDH_WY_C];
    float exp_last[MDH_WY_C];
    float beta[MDH_WY_L];
    float last_out[MDH_WY_VTILE];
    uchar st_tk[MDH_WY_L];
    uchar st_m[MDH_WY_L];
    atomic_uint bad;
    union {
        struct {
            alignas(16) bfloat k_buf[MDH_WY_L * MDH_WY_DK];
            alignas(16) union {
                bfloat s_plane[MDH_WY_DK * MDH_WY_VTILE];
                struct {
                    bfloat hi[MDH_WY_L * MDH_WY_VTILE];
                    bfloat lo[MDH_WY_L * MDH_WY_VTILE];
                } plane_v;
            } work;
            alignas(16) bfloat q_half[F32_KQ ? (16u * MDH_WY_DK) : 8u];
        } wy;
        alignas(16) float seq_s[MDH_WY_DK * MDH_WY_VTILE];
    } u;
};
static_assert(sizeof(WyRecSmem<false>) <= 26624u, "WyRecSmem<false> fits 26 KB");
static_assert(sizeof(WyRecSmem<true>) <= 30720u, "WyRecSmem<true> fits 30 KB");

static inline void wy_rec_seq_chunk(
    threadgroup float *seq_s,
    threadgroup const uint *row_idx,
    threadgroup float *last_out,
    device const uchar *q, device const uchar *k, device const uchar *v,
    device const uchar *decay, device const uchar *rate, device uchar *out,
    float scale, uint heads, uint kv_heads, uint width, uint hh,
    uint h, uint kh, uint j_base, uint io, uint skip_out, uint cnt,
    uint sg, uint lane) {
    uint qb = io & 1u, kb = (io >> 1u) & 1u, vb = (io >> 2u) & 1u;
    uint db = (io >> 3u) & 1u, bb = (io >> 4u) & 1u, ob = (io >> 5u) & 1u;
    uint i_base = lane * 4u;
    for (uint j_loc = sg; j_loc < MDH_WY_VTILE; j_loc += 8u) {
        uint j_col = j_base + j_loc;
        if (j_col >= width) continue;
        float S0 = seq_s[(i_base + 0u) * MDH_WY_VTILE + j_loc];
        float S1 = seq_s[(i_base + 1u) * MDH_WY_VTILE + j_loc];
        float S2 = seq_s[(i_base + 2u) * MDH_WY_VTILE + j_loc];
        float S3 = seq_s[(i_base + 3u) * MDH_WY_VTILE + j_loc];
        for (uint c = 0u; c < cnt; c++) {
            uint r = row_idx[c];
            float fade = exp(slot_load1(decay, ulong(r) * ulong(heads) + ulong(h), db));
            S0 *= fade; S1 *= fade; S2 *= fade; S3 *= fade;
            ulong k_base = (ulong(r) * ulong(kv_heads) + ulong(kh)) * ulong(hh);
            ulong h_base = (ulong(r) * ulong(heads) + ulong(h)) * ulong(hh);
            for (uint step = 0u; step < hh; step++) {
                float4 k4 = slot_load4(k, (k_base + ulong(step)) * 128ull + ulong(i_base), kb);
                float v_in = slot_load1(v, (h_base + ulong(step)) * ulong(width) + ulong(j_col), vb);
                float beta = slot_load1(rate, h_base + ulong(step), bb);
                float p = fma(S0, k4.x, fma(S1, k4.y, fma(S2, k4.z, S3 * k4.w)));
                float chg = (v_in - simd_sum(p)) * beta;
                S0 = fma(k4.x, chg, S0);
                S1 = fma(k4.y, chg, S1);
                S2 = fma(k4.z, chg, S2);
                S3 = fma(k4.w, chg, S3);
            }
            if (!skip_out) {
                float4 q4 = slot_load4(
                    q, (ulong(r) * ulong(kv_heads) + ulong(kh)) * 128ull + ulong(i_base), qb);
                float o = fma(S0, q4.x, fma(S1, q4.y, fma(S2, q4.z, S3 * q4.w)));
                float y = simd_sum(o) * scale;
                if (lane == 0u) {
                    slot_store1(out, (ulong(r) * ulong(heads) + ulong(h)) * ulong(width) + ulong(j_col), y, ob);
                    if (c + 1u == cnt) last_out[j_loc] = y;
                }
            }
        }
        seq_s[(i_base + 0u) * MDH_WY_VTILE + j_loc] = S0;
        seq_s[(i_base + 1u) * MDH_WY_VTILE + j_loc] = S1;
        seq_s[(i_base + 2u) * MDH_WY_VTILE + j_loc] = S2;
        seq_s[(i_base + 3u) * MDH_WY_VTILE + j_loc] = S3;
    }
}

template <bool F32_KQ, typename PkT>
static inline void wy_pack_rhs(
    thread const PkT &pk,
    threadgroup WyRecSmem<F32_KQ> &sm,
    device const uchar *v,
    uint L,
    uint j_base,
    uint heads,
    uint head,
    uint hh,
    uint width,
    uint vb) {
    bool local_bad = false;
    for (uint16_t i = 0; i < pk.get_capacity(); ++i) {
        if (pk.is_valid_element(i)) {
            auto at = pk.get_multidimensional_index(i);
            uint col = uint(at[0]), row = uint(at[1]);
            uint j_col = j_base + col;
            float rhs = 0.0f;
            if (row < L && j_col < width) {
                uint tk = sm.st_tk[row], mm = sm.st_m[row];
                ulong v_off = ((ulong(sm.row_idx[tk]) * ulong(heads) + ulong(head)) * ulong(hh)
                    + ulong(mm)) * ulong(width) + ulong(j_col);
                float vv = slot_load1(v, v_off, vb);
                float br = sm.beta[row], eg = sm.exp_g[tk];
                rhs = fma(-br * eg, pk[i], br * vv);
                if (!isfinite(rhs) || fabs(rhs) > MDH_WY_LIMIT) local_bad = true;
            }
            uint idx = row * MDH_WY_VTILE + col;
            if constexpr (!F32_KQ) {
                sm.u.wy.work.plane_v.hi[idx] = bfloat(rhs);
            } else {
                bfloat rhi, rlo;
                wy_split2(rhs, rhi, rlo);
                sm.u.wy.work.plane_v.hi[idx] = rhi;
                sm.u.wy.work.plane_v.lo[idx] = rlo;
            }
        }
    }
    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
}

template <bool F32_KQ, typename PrepT>
static inline void wy_rec_body(
    device const uchar *q, device const uchar *k, device const uchar *v,
    device const uchar *decay, device const uchar *rate,
    device const uint *slots, device const uint *positions,
    device const float *state, device const uint *scan_buf, device const PrepT *preps,
    device uchar *out, device float *keep,
    float scale, uint seqs, uint heads, uint kv_heads, uint width, uint rows, uint store,
    uint2 tg, uint tid, threadgroup WyRecSmem<F32_KQ> &sm) {
    uint sh = tg.y;
    uint seq = sh / heads, head = sh % heads;
    if (seq >= seqs || rows == 0u) return;

    uint j_base = tg.x * MDH_WY_VTILE;
    uint sg = tid >> 5u, lane = tid & 31u;
    uint commit = store & 1u, io = (store >> 1u) & 63u;
    uint skip_out = (store >> 7u) & 1u, hh = store >> 9u;
    uint qb = io & 1u, kb = (io >> 1u) & 1u, vb = (io >> 2u) & 1u, ob = (io >> 5u) & 1u;
    uint kh = head / (heads / kv_heads);
    ulong st_base = ulong(sh) * ulong(MDH_WY_DK) * ulong(width);

    // Overflow fallback runs sequential scan over rows.
    if (scan_buf[1] != 0u) {
        bool loaded = false;
        uint prev_pos = 0xFFFFFFFFu, prev_row = 0xFFFFFFFFu;
        for (uint r = 0u; r < rows; r++) {
            if (slots[r] != seq) continue;
            uint po = positions[r];
            if (!loaded) {
                loaded = true;
                for (uint idx = tid; idx < MDH_WY_DK * MDH_WY_VTILE; idx += MDH_WY_THREADS) {
                    uint d = idx >> 5u, vc = idx & 31u;
                    sm.u.seq_s[idx] = (po != 0u && j_base + vc < width)
                        ? state[st_base + ulong(d) * ulong(width) + ulong(j_base + vc)]
                        : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else if (po == prev_pos) {
                if (!skip_out && prev_row != 0xFFFFFFFFu && tid < MDH_WY_VTILE && j_base + tid < width) {
                    ulong dst_o = (ulong(r) * ulong(heads) + ulong(head)) * ulong(width) + ulong(j_base + tid);
                    slot_store1(out, dst_o, sm.last_out[tid], ob);
                }
                continue;
            } else if (po == 0u) {
                for (uint idx = tid; idx < MDH_WY_DK * MDH_WY_VTILE; idx += MDH_WY_THREADS) sm.u.seq_s[idx] = 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) sm.row_idx[0] = r;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            wy_rec_seq_chunk(
                sm.u.seq_s, sm.row_idx, sm.last_out, q, k, v, decay, rate, out, scale,
                heads, kv_heads, width, hh, head, kh, j_base, io, skip_out, 1u, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prev_pos = po;
            prev_row = r;
        }
        if (commit && loaded) {
            for (uint idx = tid; idx < MDH_WY_DK * MDH_WY_VTILE; idx += MDH_WY_THREADS) {
                uint d = idx >> 5u, vc = idx & 31u;
                if (j_base + vc < width) {
                    keep[st_base + ulong(d) * ulong(width) + ulong(j_base + vc)] = sm.u.seq_s[idx];
                }
            }
        }
        return;
    }

    device const uint *seq_head = scan_buf + 4u;
    device const WyChunkDesc *descs = (device const WyChunkDesc *)(scan_buf + wy_descs_off(seqs));
    uint cid = seq_head[seq];
    if (cid == 0xFFFFFFFFu) return;

    if (tid < MDH_WY_L) {
        sm.st_tk[tid] = uchar(tid / hh);
        sm.st_m[tid] = uchar(tid % hh);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto pk_mul_d = matmul2d_descriptor(
        MDH_WY_L, MDH_WY_VTILE, MDH_WY_DK, false, false, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pk_acc_d = matmul2d_descriptor(
        MDH_WY_L, MDH_WY_VTILE, MDH_WY_DK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pq_mul_d = matmul2d_descriptor(
        MDH_WY_C, MDH_WY_VTILE, MDH_WY_DK, false, false, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pq16_mul_d = matmul2d_descriptor(
        16u, MDH_WY_VTILE, MDH_WY_DK, false, false, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pq16_acc_d = matmul2d_descriptor(
        16u, MDH_WY_VTILE, MDH_WY_DK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto u_mul_d = matmul2d_descriptor(
        MDH_WY_L, MDH_WY_VTILE, MDH_WY_L, false, false, true, matmul2d_descriptor::mode::multiply);
    constexpr auto u_acc_d = matmul2d_descriptor(
        MDH_WY_L, MDH_WY_VTILE, MDH_WY_L, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto o_acc_d = matmul2d_descriptor(
        MDH_WY_C, MDH_WY_VTILE, MDH_WY_L, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto o_mul_d = matmul2d_descriptor(
        MDH_WY_C, MDH_WY_VTILE, MDH_WY_L, false, false, true, matmul2d_descriptor::mode::multiply);
    constexpr auto upd_acc_d = matmul2d_descriptor(
        MDH_WY_DK, MDH_WY_VTILE, MDH_WY_L, true, false, true, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<pk_mul_d, execution_simdgroups<8>> pk_mul;
    matmul2d<pk_acc_d, execution_simdgroups<8>> pk_acc;
    matmul2d<pq_mul_d, execution_simdgroups<8>> pq_mul;
    matmul2d<pq16_mul_d, execution_simdgroups<8>> pq16_mul;
    matmul2d<pq16_acc_d, execution_simdgroups<8>> pq16_acc;
    matmul2d<u_mul_d, execution_simdgroups<8>> u_mul;
    matmul2d<u_acc_d, execution_simdgroups<8>> u_acc;
    matmul2d<o_acc_d, execution_simdgroups<8>> o_acc;
    matmul2d<o_mul_d, execution_simdgroups<8>> o_mul;
    matmul2d<upd_acc_d, execution_simdgroups<8>> upd_acc;

    auto S = upd_acc.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    for (uint16_t i = 0; i < S.get_capacity(); ++i) {
        if (S.is_valid_element(i)) S[i] = 0.0f;
    }

    bool loaded = false;
    uint prev_row = 0xFFFFFFFFu;
    if (descs[cid].dup_r == 0xFFFFFFFFu && descs[cid].cnt > 0u && descs[cid].action == 1u) {
        for (uint16_t i = 0; i < S.get_capacity(); ++i) {
            if (S.is_valid_element(i)) {
                auto at = S.get_multidimensional_index(i);
                uint j_col = j_base + uint(at[0]), d_row = uint(at[1]);
                S[i] = (j_col < width) ? state[st_base + ulong(d_row) * ulong(width) + ulong(j_col)] : 0.0f;
            }
        }
    }

    while (cid != 0xFFFFFFFFu) {
        device const WyChunkDesc &desc = descs[cid];
        uint cnt = desc.cnt, action = desc.action, dup_r = desc.dup_r, next_cid = desc.next_cid;
        if (dup_r != 0xFFFFFFFFu) {
            if (!skip_out && prev_row != 0xFFFFFFFFu && tid < MDH_WY_VTILE && j_base + tid < width) {
                ulong dst_o = (ulong(dup_r) * ulong(heads) + ulong(head)) * ulong(width) + ulong(j_base + tid);
                slot_store1(out, dst_o, sm.last_out[tid], ob);
            }
            cid = next_cid;
            continue;
        }
        if (cnt == 0u) break;

        loaded = true;
        if (tid < cnt) sm.row_idx[tid] = desc.row_idx[tid];
        if (tid == 0u) atomic_store_explicit(&sm.bad, 0u, memory_order_relaxed);
        if (action == 2u) {
            for (uint16_t i = 0; i < S.get_capacity(); ++i) {
                if (S.is_valid_element(i)) S[i] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const PrepT &prep = preps[ulong(cid) * ulong(heads) + ulong(head)];
        uint L = cnt * hh;
        bool contig_bf_q = (!F32_KQ) && (sm.row_idx[cnt - 1u] == sm.row_idx[0] + cnt - 1u);
        bool use_seq = (cnt <= 1u) || (prep.bad != 0u);

        if (!use_seq) {
            if (tid < MDH_WY_C) {
                sm.exp_g[tid] = prep.exp_g[tid];
                sm.exp_last[tid] = prep.exp_last[tid];
            }
            if (tid < MDH_WY_L) sm.beta[tid] = prep.beta[tid];
            // Stage K_hi [64, 128] and S_hi [128, 32] concurrently.
            for (uint idx = tid; idx < (MDH_WY_L * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
                uint st = idx >> 5u, d4 = (idx & 31u) << 2u;
                if (st < L) {
                    uint tk = sm.st_tk[st], mm = sm.st_m[st];
                    ulong k_off = ((ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * ulong(hh)
                        + ulong(mm)) * 128ull + ulong(d4);
                    if constexpr (!F32_KQ) {
                        *(threadgroup ushort4 *)(&sm.u.wy.k_buf[st * MDH_WY_DK + d4]) =
                            *(device const ushort4 *)(k + (k_off << 1u));
                    } else {
                        *(threadgroup bfloat4 *)(&sm.u.wy.k_buf[st * MDH_WY_DK + d4]) =
                            bfloat4(slot_load4(k, k_off, kb));
                    }
                } else {
                    *(threadgroup bfloat4 *)(&sm.u.wy.k_buf[st * MDH_WY_DK + d4]) = bfloat4(bfloat(0.0f));
                }
            }
            for (uint16_t i = 0; i < S.get_capacity(); ++i) {
                if (S.is_valid_element(i)) {
                    auto at = S.get_multidimensional_index(i);
                    sm.u.wy.work.s_plane[uint(at[1]) * MDH_WY_VTILE + uint(at[0])] = bfloat(S[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            WyTgB tk_t(sm.u.wy.k_buf, dextents<int32_t, 2>(int(MDH_WY_DK), int(MDH_WY_L)),
                       array<int32_t, 2>({1, int(MDH_WY_DK)}));
            WyTgB ts_p(sm.u.wy.work.s_plane, dextents<int32_t, 2>(int(MDH_WY_VTILE), int(MDH_WY_DK)),
                       array<int32_t, 2>({1, int(MDH_WY_VTILE)}));

            if constexpr (!F32_KQ) {
                auto pq = pq_mul.template get_destination_cooperative_tensor<WyDevB, WyTgB, float>();
                {
                    auto pk = pk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
                    pk_mul.run(tk_t, ts_p, pk);
                    if (!skip_out) {
                        if (contig_bf_q) {
                            ulong q_base = (ulong(sm.row_idx[0]) * ulong(kv_heads) + ulong(kh)) * 128ull;
                            WyDevB tq_dev((device bfloat *)(q + (q_base << 1u)),
                                          dextents<int32_t, 2>(int(MDH_WY_DK), int(cnt)),
                                          array<int32_t, 2>({1, int(kv_heads * MDH_WY_DK)}));
                            pq_mul.run(tq_dev, ts_p, pq);
                        } else {
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            for (uint idx = tid; idx < (MDH_WY_C * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
                                uint tk = idx >> 5u, d4 = (idx & 31u) << 2u;
                                if (tk < cnt) {
                                    ulong q_off = (ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * 128ull + ulong(d4);
                                    *(threadgroup ushort4 *)(&sm.u.wy.k_buf[tk * MDH_WY_DK + d4]) =
                                        *(device const ushort4 *)(q + (q_off << 1u));
                                } else {
                                    *(threadgroup bfloat4 *)(&sm.u.wy.k_buf[tk * MDH_WY_DK + d4]) = bfloat4(bfloat(0.0f));
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            WyTgB tq_tg(sm.u.wy.k_buf, dextents<int32_t, 2>(int(MDH_WY_DK), int(MDH_WY_C)),
                                        array<int32_t, 2>({1, int(MDH_WY_DK)}));
                            pq_mul.run(tq_tg, ts_p, pq);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    wy_pack_rhs<false>(pk, sm, v, L, j_base, heads, head, hh, width, vb);
                    if (!skip_out && !contig_bf_q) {
                        for (uint idx = tid; idx < (MDH_WY_L * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
                            uint st = idx >> 5u, d4 = (idx & 31u) << 2u;
                            if (st < L) {
                                uint tk = sm.st_tk[st], mm = sm.st_m[st];
                                ulong k_off = ((ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * ulong(hh)
                                    + ulong(mm)) * 128ull + ulong(d4);
                                *(threadgroup ushort4 *)(&sm.u.wy.k_buf[st * MDH_WY_DK + d4]) =
                                    *(device const ushort4 *)(k + (k_off << 1u));
                            } else {
                                *(threadgroup bfloat4 *)(&sm.u.wy.k_buf[st * MDH_WY_DK + d4]) = bfloat4(bfloat(0.0f));
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
                    use_seq = true;
                } else {
                    WyDevB tt_hi((device bfloat *)prep.t_hi, dextents<int32_t, 2>(int(MDH_WY_L), int(MDH_WY_L)),
                                 array<int32_t, 2>({1, int(MDH_WY_L)}));
                    WyTgB tr_hi(sm.u.wy.work.plane_v.hi, dextents<int32_t, 2>(int(MDH_WY_VTILE), int(MDH_WY_L)),
                                array<int32_t, 2>({1, int(MDH_WY_VTILE)}));
                    auto U = u_mul.template get_destination_cooperative_tensor<WyDevB, WyTgB, float>();
                    u_mul.run(tt_hi, tr_hi, U);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    // Pack U -> plane_v.hi and U*exp_last -> plane_v.lo together.
                    for (uint16_t i = 0; i < U.get_capacity(); ++i) {
                        if (U.is_valid_element(i)) {
                            auto at = U.get_multidimensional_index(i);
                            uint col = uint(at[0]), row = uint(at[1]);
                            float uv = (row < L && j_base + col < width) ? U[i] : 0.0f;
                            uint idx = row * MDH_WY_VTILE + col;
                            sm.u.wy.work.plane_v.hi[idx] = bfloat(uv);
                            sm.u.wy.work.plane_v.lo[idx] = bfloat(uv * sm.exp_last[sm.st_tk[row]]);
                        }
                    }
                    if (!skip_out) {
                        for (uint16_t i = 0; i < pq.get_capacity(); ++i) {
                            if (pq.is_valid_element(i)) {
                                auto at = pq.get_multidimensional_index(i);
                                uint tk = uint(at[1]);
                                pq[i] = (tk < cnt) ? (pq[i] * sm.exp_g[tk]) : 0.0f;
                            }
                        }
                    }
                    float g_end = sm.exp_g[cnt - 1u];
                    for (uint16_t i = 0; i < S.get_capacity(); ++i) {
                        if (S.is_valid_element(i)) S[i] *= g_end;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    WyTgB tus_hi(sm.u.wy.work.plane_v.lo, dextents<int32_t, 2>(int(MDH_WY_VTILE), int(MDH_WY_L)),
                                 array<int32_t, 2>({1, int(MDH_WY_VTILE)}));
                    upd_acc.run(tk_t, tus_hi, S);

                    if (!skip_out) {
                        WyDevB tcq_hi((device bfloat *)prep.cq_hi, dextents<int32_t, 2>(int(MDH_WY_L), int(MDH_WY_C)),
                                      array<int32_t, 2>({1, int(MDH_WY_L)}));
                        WyTgB tu_hi(sm.u.wy.work.plane_v.hi, dextents<int32_t, 2>(int(MDH_WY_VTILE), int(MDH_WY_L)),
                                    array<int32_t, 2>({1, int(MDH_WY_VTILE)}));
                        o_acc.run(tcq_hi, tu_hi, pq);
                        for (uint16_t i = 0; i < pq.get_capacity(); ++i) {
                            if (pq.is_valid_element(i)) {
                                auto at = pq.get_multidimensional_index(i);
                                uint j_col = j_base + uint(at[0]), tk = uint(at[1]);
                                if (tk < cnt && j_col < width) {
                                    float y = pq[i] * scale;
                                    ulong o_off = (ulong(sm.row_idx[tk]) * ulong(heads) + ulong(head)) * ulong(width)
                                        + ulong(j_col);
                                    slot_store1(out, o_off, y, ob);
                                    if (tk + 1u == cnt) sm.last_out[uint(at[0])] = y;
                                }
                            }
                        }
                    }
                }
            } else {
            auto pk = pk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
            auto pq0 = pq16_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
            auto pq1 = pq16_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();

            pk_mul.run(tk_t, ts_p, pk);
            if (!skip_out) {
                {
                    WyTgB tqh(sm.u.wy.q_half, dextents<int32_t, 2>(int(MDH_WY_DK), 16),
                              array<int32_t, 2>({1, int(MDH_WY_DK)}));
                    for (uint half_q = 0u; half_q < 2u; half_q++) {
                        uint t0 = half_q * 16u;
                        for (uint idx = tid; idx < (16u * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
                            uint lt = idx >> 5u, d4 = (idx & 31u) << 2u;
                            uint tk = t0 + lt;
                            bfloat4 qv = bfloat4(bfloat(0.0f));
                            if (tk < cnt) {
                                ulong q_off = (ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * 128ull + ulong(d4);
                                qv = bfloat4(slot_load4(q, q_off, qb));
                            }
                            *(threadgroup bfloat4 *)(&sm.u.wy.q_half[lt * MDH_WY_DK + d4]) = qv;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (half_q == 0u) pq16_mul.run(tqh, ts_p, pq0);
                        else pq16_mul.run(tqh, ts_p, pq1);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint idx = tid; idx < (16u * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
                            uint lt = idx >> 5u, d4 = (idx & 31u) << 2u;
                            uint tk = t0 + lt;
                            bfloat4 qlo = bfloat4(bfloat(0.0f));
                            if (tk < cnt) {
                                ulong q_off = (ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * 128ull + ulong(d4);
                                float4 f4 = slot_load4(q, q_off, qb);
                                qlo = bfloat4(f4 - float4(bfloat4(f4)));
                            }
                            *(threadgroup bfloat4 *)(&sm.u.wy.q_half[lt * MDH_WY_DK + d4]) = qlo;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (half_q == 0u) pq16_acc.run(tqh, ts_p, pq0);
                        else pq16_acc.run(tqh, ts_p, pq1);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }

            // S_lo and S_rem planes for F32 accuracy.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint plane = 1u; plane <= 2u; plane++) {
                for (uint16_t i = 0; i < S.get_capacity(); ++i) {
                    if (S.is_valid_element(i)) {
                        auto at = S.get_multidimensional_index(i);
                        bfloat hi, lo, rem;
                        wy_split3(S[i], hi, lo, rem);
                        sm.u.wy.work.s_plane[uint(at[1]) * MDH_WY_VTILE + uint(at[0])] = (plane == 1u) ? lo : rem;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                pk_acc.run(tk_t, ts_p, pk);
                if (!skip_out) {
                    WyTgB tqh(sm.u.wy.q_half, dextents<int32_t, 2>(int(MDH_WY_DK), 16),
                              array<int32_t, 2>({1, int(MDH_WY_DK)}));
                    for (uint half_q = 0u; half_q < 2u; half_q++) {
                        uint t0 = half_q * 16u;
                        for (uint idx = tid; idx < (16u * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
                            uint lt = idx >> 5u, d4 = (idx & 31u) << 2u;
                            uint tk = t0 + lt;
                            bfloat4 qv = bfloat4(bfloat(0.0f));
                            if (tk < cnt) {
                                ulong q_off = (ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * 128ull + ulong(d4);
                                qv = bfloat4(slot_load4(q, q_off, qb));
                            }
                            *(threadgroup bfloat4 *)(&sm.u.wy.q_half[lt * MDH_WY_DK + d4]) = qv;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (half_q == 0u) pq16_acc.run(tqh, ts_p, pq0);
                        else pq16_acc.run(tqh, ts_p, pq1);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint16_t i = 0; i < S.get_capacity(); ++i) {
                if (S.is_valid_element(i)) {
                    auto at = S.get_multidimensional_index(i);
                    sm.u.wy.work.s_plane[uint(at[1]) * MDH_WY_VTILE + uint(at[0])] = bfloat(S[i]);
                }
            }
            for (uint idx = tid; idx < (MDH_WY_L * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
                uint st = idx >> 5u, d4 = (idx & 31u) << 2u;
                bfloat4 klo = bfloat4(bfloat(0.0f));
                if (st < L) {
                    uint tk = sm.st_tk[st], mm = sm.st_m[st];
                    ulong k_off = ((ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * ulong(hh)
                        + ulong(mm)) * 128ull + ulong(d4);
                    float4 kv = slot_load4(k, k_off, kb);
                    klo = bfloat4(kv - float4(bfloat4(kv)));
                }
                *(threadgroup bfloat4 *)(&sm.u.wy.k_buf[st * MDH_WY_DK + d4]) = klo;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            pk_acc.run(tk_t, ts_p, pk);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < (MDH_WY_L * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
                uint st = idx >> 5u, d4 = (idx & 31u) << 2u;
                bfloat4 khi = bfloat4(bfloat(0.0f));
                if (st < L) {
                    uint tk = sm.st_tk[st], mm = sm.st_m[st];
                    ulong k_off = ((ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * ulong(hh)
                        + ulong(mm)) * 128ull + ulong(d4);
                    khi = bfloat4(slot_load4(k, k_off, kb));
                }
                *(threadgroup bfloat4 *)(&sm.u.wy.k_buf[st * MDH_WY_DK + d4]) = khi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            wy_pack_rhs<true>(pk, sm, v, L, j_base, heads, head, hh, width, vb);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
                use_seq = true;
            } else {
                WyDevB tt_hi((device bfloat *)prep.t_hi, dextents<int32_t, 2>(int(MDH_WY_L), int(MDH_WY_L)),
                             array<int32_t, 2>({1, int(MDH_WY_L)}));
                WyDevB tt_lo((device bfloat *)prep.t_lo, dextents<int32_t, 2>(int(MDH_WY_L), int(MDH_WY_L)),
                             array<int32_t, 2>({1, int(MDH_WY_L)}));
                WyTgB tr_hi(sm.u.wy.work.plane_v.hi, dextents<int32_t, 2>(int(MDH_WY_VTILE), int(MDH_WY_L)),
                            array<int32_t, 2>({1, int(MDH_WY_VTILE)}));
                WyTgB tr_lo(sm.u.wy.work.plane_v.lo, dextents<int32_t, 2>(int(MDH_WY_VTILE), int(MDH_WY_L)),
                            array<int32_t, 2>({1, int(MDH_WY_VTILE)}));
                auto U = u_mul.template get_destination_cooperative_tensor<WyDevB, WyTgB, float>();
                u_mul.run(tt_hi, tr_hi, U);
                u_acc.run(tt_hi, tr_lo, U);
                u_acc.run(tt_lo, tr_hi, U);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (!skip_out) {
                    for (uint16_t i = 0; i < U.get_capacity(); ++i) {
                        if (U.is_valid_element(i)) {
                            auto at = U.get_multidimensional_index(i);
                            uint col = uint(at[0]), row = uint(at[1]);
                            float uv = (row < L && j_base + col < width) ? U[i] : 0.0f;
                            uint idx = row * MDH_WY_VTILE + col;
                            bfloat uhi, ulo;
                            wy_split2(uv, uhi, ulo);
                            sm.u.wy.work.plane_v.hi[idx] = uhi;
                            sm.u.wy.work.plane_v.lo[idx] = ulo;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    WyDevB tcq_hi((device bfloat *)prep.cq_hi, dextents<int32_t, 2>(int(MDH_WY_L), int(MDH_WY_C)),
                                  array<int32_t, 2>({1, int(MDH_WY_L)}));
                    WyDevB tcq_lo((device bfloat *)prep.cq_lo, dextents<int32_t, 2>(int(MDH_WY_L), int(MDH_WY_C)),
                                  array<int32_t, 2>({1, int(MDH_WY_L)}));
                    WyTgB tu_hi(sm.u.wy.work.plane_v.hi, dextents<int32_t, 2>(int(MDH_WY_VTILE), int(MDH_WY_L)),
                                array<int32_t, 2>({1, int(MDH_WY_VTILE)}));
                    WyTgB tu_lo(sm.u.wy.work.plane_v.lo, dextents<int32_t, 2>(int(MDH_WY_VTILE), int(MDH_WY_L)),
                                array<int32_t, 2>({1, int(MDH_WY_VTILE)}));
                    auto oc = o_mul.template get_destination_cooperative_tensor<WyDevB, WyTgB, float>();
                    o_mul.run(tcq_hi, tu_hi, oc);
                    o_acc.run(tcq_hi, tu_lo, oc);
                    o_acc.run(tcq_lo, tu_hi, oc);
                    threadgroup float *o_tmp = (threadgroup float *)sm.u.wy.q_half;
                    for (uint16_t i = 0; i < oc.get_capacity(); ++i) {
                        if (oc.is_valid_element(i)) {
                            auto at = oc.get_multidimensional_index(i);
                            o_tmp[uint(at[1]) * MDH_WY_VTILE + uint(at[0])] = oc[i];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint16_t i = 0; i < pq0.get_capacity(); ++i) {
                        if (pq0.is_valid_element(i)) {
                            auto at = pq0.get_multidimensional_index(i);
                            uint col = uint(at[0]), tk = uint(at[1]);
                            if (tk < cnt && j_base + col < width) {
                                float y = fma(pq0[i], prep.exp_g[tk], o_tmp[tk * MDH_WY_VTILE + col]) * scale;
                                ulong o_off = (ulong(sm.row_idx[tk]) * ulong(heads) + ulong(head)) * ulong(width)
                                    + ulong(j_base + col);
                                slot_store1(out, o_off, y, ob);
                                if (tk + 1u == cnt) sm.last_out[col] = y;
                            }
                        }
                    }
                    for (uint16_t i = 0; i < pq1.get_capacity(); ++i) {
                        if (pq1.is_valid_element(i)) {
                            auto at = pq1.get_multidimensional_index(i);
                            uint col = uint(at[0]), tk = 16u + uint(at[1]);
                            if (tk < cnt && j_base + col < width) {
                                float y = fma(pq1[i], prep.exp_g[tk], o_tmp[tk * MDH_WY_VTILE + col]) * scale;
                                ulong o_off = (ulong(sm.row_idx[tk]) * ulong(heads) + ulong(head)) * ulong(width)
                                    + ulong(j_base + col);
                                slot_store1(out, o_off, y, ob);
                                if (tk + 1u == cnt) sm.last_out[col] = y;
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                float g_end = prep.exp_g[cnt - 1u];
                for (uint16_t i = 0; i < S.get_capacity(); ++i) {
                    if (S.is_valid_element(i)) S[i] *= g_end;
                }
                for (uint16_t i = 0; i < U.get_capacity(); ++i) {
                    if (U.is_valid_element(i)) {
                        auto at = U.get_multidimensional_index(i);
                        uint col = uint(at[0]), row = uint(at[1]);
                        float us = (row < L && j_base + col < width)
                            ? (U[i] * prep.exp_last[sm.st_tk[row]])
                            : 0.0f;
                        uint idx = row * MDH_WY_VTILE + col;
                        bfloat hi, lo;
                        wy_split2(us, hi, lo);
                        sm.u.wy.work.plane_v.hi[idx] = hi;
                        sm.u.wy.work.plane_v.lo[idx] = lo;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                WyTgB tus_hi(sm.u.wy.work.plane_v.hi, dextents<int32_t, 2>(int(MDH_WY_VTILE), int(MDH_WY_L)),
                             array<int32_t, 2>({1, int(MDH_WY_VTILE)}));
                WyTgB tus_lo(sm.u.wy.work.plane_v.lo, dextents<int32_t, 2>(int(MDH_WY_VTILE), int(MDH_WY_L)),
                             array<int32_t, 2>({1, int(MDH_WY_VTILE)}));
                upd_acc.run(tk_t, tus_hi, S);
                upd_acc.run(tk_t, tus_lo, S);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < (MDH_WY_L * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
                    uint st = idx >> 5u, d4 = (idx & 31u) << 2u;
                    bfloat4 klo = bfloat4(bfloat(0.0f));
                    if (st < L) {
                        uint tk = sm.st_tk[st], mm = sm.st_m[st];
                        ulong k_off = ((ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * ulong(hh)
                            + ulong(mm)) * 128ull + ulong(d4);
                        float4 kv = slot_load4(k, k_off, kb);
                        klo = bfloat4(kv - float4(bfloat4(kv)));
                    }
                    *(threadgroup bfloat4 *)(&sm.u.wy.k_buf[st * MDH_WY_DK + d4]) = klo;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                upd_acc.run(tk_t, tus_hi, S);
            }
            }
        }

        if (use_seq) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint16_t i = 0; i < S.get_capacity(); ++i) {
                if (S.is_valid_element(i)) {
                    auto at = S.get_multidimensional_index(i);
                    sm.u.seq_s[uint(at[1]) * MDH_WY_VTILE + uint(at[0])] = S[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            wy_rec_seq_chunk(
                sm.u.seq_s, sm.row_idx, sm.last_out, q, k, v, decay, rate, out, scale,
                heads, kv_heads, width, hh, head, kh, j_base, io, skip_out, cnt, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint16_t i = 0; i < S.get_capacity(); ++i) {
                if (S.is_valid_element(i)) {
                    auto at = S.get_multidimensional_index(i);
                    S[i] = sm.u.seq_s[uint(at[1]) * MDH_WY_VTILE + uint(at[0])];
                }
            }
        }

        prev_row = sm.row_idx[cnt - 1u];
        cid = next_cid;
        if (cid != 0xFFFFFFFFu) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (commit && loaded) {
        for (uint16_t i = 0; i < S.get_capacity(); ++i) {
            if (S.is_valid_element(i)) {
                auto at = S.get_multidimensional_index(i);
                uint j_col = j_base + uint(at[0]), d_row = uint(at[1]);
                if (j_col < width) {
                    keep[st_base + ulong(d_row) * ulong(width) + ulong(j_col)] = S[i];
                }
            }
        }
    }
}

kernel void mdh_wy_rec_bf16(
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
    device const uchar *v [[buffer(2)]], device const uchar *decay [[buffer(3)]],
    device const uchar *rate [[buffer(4)]], device const uint *slots [[buffer(5)]],
    device const uint *positions [[buffer(6)]], device const float *state [[buffer(7)]],
    device const uint *scan_buf [[buffer(8)]], device const WyChunkPrepBf16 *preps [[buffer(9)]],
    device uchar *out [[buffer(10)]], device float *keep [[buffer(11)]],
    constant float &scale [[buffer(12)]], constant uint &seqs [[buffer(13)]],
    constant uint &heads [[buffer(14)]], constant uint &kv_heads [[buffer(15)]],
    constant uint &width [[buffer(16)]], constant uint &rows [[buffer(17)]],
    constant uint &store [[buffer(18)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup WyRecSmem<false> sm;
    wy_rec_body<false>(
        q, k, v, decay, rate, slots, positions, state, scan_buf, preps, out, keep,
        scale, seqs, heads, kv_heads, width, rows, store, tg, tid, sm);
}

kernel void mdh_wy_rec_f32(
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
    device const uchar *v [[buffer(2)]], device const uchar *decay [[buffer(3)]],
    device const uchar *rate [[buffer(4)]], device const uint *slots [[buffer(5)]],
    device const uint *positions [[buffer(6)]], device const float *state [[buffer(7)]],
    device const uint *scan_buf [[buffer(8)]], device const WyChunkPrepF32 *preps [[buffer(9)]],
    device uchar *out [[buffer(10)]], device float *keep [[buffer(11)]],
    constant float &scale [[buffer(12)]], constant uint &seqs [[buffer(13)]],
    constant uint &heads [[buffer(14)]], constant uint &kv_heads [[buffer(15)]],
    constant uint &width [[buffer(16)]], constant uint &rows [[buffer(17)]],
    constant uint &store [[buffer(18)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup WyRecSmem<true> sm;
    wy_rec_body<true>(
        q, k, v, decay, rate, slots, positions, state, scan_buf, preps, out, keep,
        scale, seqs, heads, kv_heads, width, rows, store, tg, tid, sm);
}
#endif
