#if __METAL_VERSION__ >= 400

constant uint MDH_WY_L = 64u;
constant uint MDH_WY_C = 32u;
constant uint MDH_WY_DK = 128u;
constant uint MDH_WY_VTILE = 32u;
constant uint MDH_WY_THREADS = 256u;
constant float MDH_WY_LIMIT = 2048.0f;

using WyChunkDesc = WyChunkDescT<MDH_WY_C>;
static_assert(sizeof(WyChunkDesc) == 144u, "WyChunkDesc size");

static inline void wy_split2(float x, thread bfloat &hi, thread bfloat &lo) {
    hi = bfloat(x);
    lo = bfloat(x - float(hi));
}

struct alignas(16) WyChunkPrepBf16 {
    bfloat t_hi[MDH_WY_L * MDH_WY_L];
    bfloat cq_hi[MDH_WY_C * MDH_WY_L];
    float exp_g[MDH_WY_C];
    float exp_last[MDH_WY_C];
    float beta[MDH_WY_L];
    uint bad;
    uint pad[3];
};
static_assert(sizeof(WyChunkPrepBf16) == 12816u, "WyChunkPrepBf16 size");

struct alignas(16) WyChunkPrepF32 {
    bfloat t_hi[MDH_WY_L * MDH_WY_L];
    bfloat t_lo[MDH_WY_L * MDH_WY_L];
    bfloat cq_hi[MDH_WY_C * MDH_WY_L];
    bfloat cq_lo[MDH_WY_C * MDH_WY_L];
    float exp_g[MDH_WY_C];
    float exp_last[MDH_WY_C];
    float beta[MDH_WY_L];
    uint bad;
    uint pad[3];
};
static_assert(sizeof(WyChunkPrepF32) == 25104u, "WyChunkPrepF32 size");

// Single-TG chunk scan emitting descriptors and overflow flag.
kernel void mdh_wy_scan(
    device const uint *slots [[buffer(0)]],
    device const uint *positions [[buffer(1)]],
    device uint *scan_buf [[buffer(2)]],
    constant uint &seqs [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &max_toks [[buffer(5)]],
    constant uint &max_chunks [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup WyScanSmem<MDH_WY_C> sm;
    wy_scan_body<MDH_WY_C>(slots, positions, scan_buf, seqs, rows, max_toks, max_chunks, tid, sm);
}

struct WyPrepSmem {
    uint row_idx[MDH_WY_C];
    float g_cum[MDH_WY_C];
    float exp_g[MDH_WY_C];
    float inv_exp_g[MDH_WY_C];
    float exp_last[MDH_WY_C];
    float beta[MDH_WY_L];
    uchar st_tk[MDH_WY_L];
    uchar st_m[MDH_WY_L];
    atomic_uint bad;
    union {
        struct {
            alignas(16) bfloat k_buf[MDH_WY_L * MDH_WY_DK];
            alignas(16) bfloat q_buf[MDH_WY_C * MDH_WY_DK];
        } kq;
        alignas(16) float l_mat[MDH_WY_L * MDH_WY_L];
    } u;
};
static_assert(sizeof(WyPrepSmem) <= 26624u, "WyPrepSmem fits 26 KB");

template <bool F32_KQ, typename PrepT>
static inline void wy_prep_body(
    device const uchar *q, device const uchar *k,
    device const uchar *decay, device const uchar *rate,
    device const uint *scan_buf, device PrepT *preps,
    float scale, uint seqs, uint heads, uint kv_heads, uint store,
    uint2 tg, uint tid, threadgroup WyPrepSmem &sm) {
    uint cid = tg.x, head = tg.y;
    if (cid >= scan_buf[0] || head >= heads) return;
    device const WyChunkDesc *descs = (device const WyChunkDesc *)(scan_buf + wy_descs_off(seqs));
    uint cnt = descs[cid].cnt;
    if (descs[cid].dup_r != 0xFFFFFFFFu || cnt <= 1u) return;

    uint io = (store >> 1u) & 63u, hh = store >> 9u;
    uint qb = io & 1u, kb = (io >> 1u) & 1u, db = (io >> 3u) & 1u, bb = (io >> 4u) & 1u;
    uint kh = head / (heads / kv_heads);
    uint L = cnt * hh;
    uint sg = tid >> 5u, lane = tid & 31u;
    device PrepT &prep = preps[ulong(cid) * ulong(heads) + ulong(head)];

    if (tid < MDH_WY_L) {
        sm.st_tk[tid] = uchar(tid / hh);
        sm.st_m[tid] = uchar(tid % hh);
    }
    if (tid < cnt) sm.row_idx[tid] = descs[cid].row_idx[tid];
    if (tid == 0u) atomic_store_explicit(&sm.bad, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float acc_g = 0.0f;
        bool bad_g = !isfinite(scale) || fabs(scale) > 64.0f;
        for (uint t = 0u; t < cnt; t++) {
            float g = slot_load1(decay, ulong(sm.row_idx[t]) * ulong(heads) + ulong(head), db);
            if (!isfinite(g) || g > 1.0f || g < -40.0f) bad_g = true;
            acc_g += g;
            sm.g_cum[t] = acc_g;
        }
        if (acc_g < -80.0f || acc_g > 8.0f) bad_g = true;
        if (bad_g) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    }
    if (tid < MDH_WY_L) {
        float bv = 0.0f;
        if (tid < L) {
            uint tk = sm.st_tk[tid], mm = sm.st_m[tid];
            bv = slot_load1(
                rate,
                (ulong(sm.row_idx[tk]) * ulong(heads) + ulong(head)) * ulong(hh) + ulong(mm),
                bb);
            if (!isfinite(bv) || fabs(bv) > 16.0f) {
                atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
            }
        }
        sm.beta[tid] = bv;
    }
    // Stage K_hi and Q_hi.
    for (uint idx = tid; idx < (MDH_WY_L * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
        uint st = idx >> 5u, d4 = (idx & 31u) << 2u;
        if (st < L) {
            uint tk = sm.st_tk[st], mm = sm.st_m[st];
            ulong k_off = ((ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * ulong(hh)
                + ulong(mm)) * 128ull + ulong(d4);
            if constexpr (!F32_KQ) {
                *(threadgroup ushort4 *)(&sm.u.kq.k_buf[st * MDH_WY_DK + d4]) =
                    *(device const ushort4 *)(k + (k_off << 1u));
            } else {
                *(threadgroup bfloat4 *)(&sm.u.kq.k_buf[st * MDH_WY_DK + d4]) =
                    bfloat4(slot_load4(k, k_off, kb));
            }
        } else {
            *(threadgroup bfloat4 *)(&sm.u.kq.k_buf[st * MDH_WY_DK + d4]) = bfloat4(bfloat(0.0f));
        }
    }
    for (uint idx = tid; idx < (MDH_WY_C * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
        uint tk = idx >> 5u, d4 = (idx & 31u) << 2u;
        if (tk < cnt) {
            ulong q_off = (ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * 128ull + ulong(d4);
            if constexpr (!F32_KQ) {
                *(threadgroup ushort4 *)(&sm.u.kq.q_buf[tk * MDH_WY_DK + d4]) =
                    *(device const ushort4 *)(q + (q_off << 1u));
            } else {
                *(threadgroup bfloat4 *)(&sm.u.kq.q_buf[tk * MDH_WY_DK + d4]) =
                    bfloat4(slot_load4(q, q_off, qb));
            }
        } else {
            *(threadgroup bfloat4 *)(&sm.u.kq.q_buf[tk * MDH_WY_DK + d4]) = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
        if (tid == 0u) prep.bad = 1u;
        return;
    }
    if (tid < cnt) {
        float gc = sm.g_cum[tid];
        float eg = exp(gc);
        sm.exp_g[tid] = eg;
        sm.inv_exp_g[tid] = (eg > 0.0f) ? (1.0f / eg) : 0.0f;
        sm.exp_last[tid] = exp(sm.g_cum[cnt - 1u] - gc);
    }

    constexpr auto qk_mul_d = matmul2d_descriptor(
        MDH_WY_C, MDH_WY_L, MDH_WY_DK, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto qk_acc_d = matmul2d_descriptor(
        MDH_WY_C, MDH_WY_L, MDH_WY_DK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto kk_mul_d = matmul2d_descriptor(
        MDH_WY_L, MDH_WY_L, MDH_WY_DK, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto kk_acc_d = matmul2d_descriptor(
        MDH_WY_L, MDH_WY_L, MDH_WY_DK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_mul_d, execution_simdgroups<8>> qk_mul;
    matmul2d<qk_acc_d, execution_simdgroups<8>> qk_acc;
    matmul2d<kk_mul_d, execution_simdgroups<8>> kk_mul;
    matmul2d<kk_acc_d, execution_simdgroups<8>> kk_acc;

    WyTgB tk_t(sm.u.kq.k_buf, dextents<int32_t, 2>(int(MDH_WY_DK), int(MDH_WY_L)),
               array<int32_t, 2>({1, int(MDH_WY_DK)}));
    WyTgB tq_t(sm.u.kq.q_buf, dextents<int32_t, 2>(int(MDH_WY_DK), int(MDH_WY_C)),
               array<int32_t, 2>({1, int(MDH_WY_DK)}));

    auto qk = qk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    auto kk = kk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    qk_mul.run(tq_t, tk_t, qk);
    kk_mul.run(tk_t, tk_t, kk);

    if constexpr (F32_KQ) {
        // Add q_lo * k_hi term.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < (MDH_WY_C * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
            uint tk = idx >> 5u, d4 = (idx & 31u) << 2u;
            bfloat4 qlo = bfloat4(bfloat(0.0f));
            if (tk < cnt) {
                ulong q_off = (ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * 128ull + ulong(d4);
                float4 qv = slot_load4(q, q_off, qb);
                qlo = bfloat4(qv - float4(bfloat4(qv)));
            }
            *(threadgroup bfloat4 *)(&sm.u.kq.q_buf[tk * MDH_WY_DK + d4]) = qlo;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qk_acc.run(tq_t, tk_t, qk);
        // Add k_lo terms into qk and kk.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < (MDH_WY_C * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
            uint tk = idx >> 5u, d4 = (idx & 31u) << 2u;
            bfloat4 qhi = bfloat4(bfloat(0.0f));
            if (tk < cnt) {
                ulong q_off = (ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * 128ull + ulong(d4);
                qhi = bfloat4(slot_load4(q, q_off, qb));
            }
            *(threadgroup bfloat4 *)(&sm.u.kq.q_buf[tk * MDH_WY_DK + d4]) = qhi;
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
            *(threadgroup bfloat4 *)(&sm.u.kq.k_buf[st * MDH_WY_DK + d4]) = klo;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qk_acc.run(tq_t, tk_t, qk);
        // Compute k_hi*k_lo^T in two halves, then symmetrize in l_mat.
        auto dk0 = qk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
        auto dk1 = qk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
        for (uint half_r = 0u; half_r < 2u; half_r++) {
            uint r0 = half_r * 32u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < (MDH_WY_C * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
                uint st = r0 + (idx >> 5u), d4 = (idx & 31u) << 2u;
                bfloat4 khi = bfloat4(bfloat(0.0f));
                if (st < L) {
                    uint tk = sm.st_tk[st], mm = sm.st_m[st];
                    ulong k_off = ((ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * ulong(hh)
                        + ulong(mm)) * 128ull + ulong(d4);
                    khi = bfloat4(slot_load4(k, k_off, kb));
                }
                *(threadgroup bfloat4 *)(&sm.u.kq.q_buf[(idx >> 5u) * MDH_WY_DK + d4]) = khi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (half_r == 0u) qk_mul.run(tq_t, tk_t, dk0);
            else qk_mul.run(tq_t, tk_t, dk1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < dk0.get_capacity(); ++i) {
            if (dk0.is_valid_element(i)) {
                auto at = dk0.get_multidimensional_index(i);
                sm.u.l_mat[uint(at[1]) * MDH_WY_L + uint(at[0])] = dk0[i];
            }
        }
        for (uint16_t i = 0; i < dk1.get_capacity(); ++i) {
            if (dk1.is_valid_element(i)) {
                auto at = dk1.get_multidimensional_index(i);
                sm.u.l_mat[(32u + uint(at[1])) * MDH_WY_L + uint(at[0])] = dk1[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Write C_q directly to prep and M to sm.u.l_mat.
    bool local_bad = false;
    for (uint16_t i = 0; i < qk.get_capacity(); ++i) {
        if (qk.is_valid_element(i)) {
            auto at = qk.get_multidimensional_index(i);
            uint c = uint(at[0]), r = uint(at[1]);
            float cq = 0.0f;
            if (r < cnt && c < L && uint(sm.st_tk[c]) <= r) {
                uint tc = sm.st_tk[c];
                float ratio = (r == tc) ? 1.0f : (sm.exp_g[r] * sm.inv_exp_g[tc]);
                cq = ratio * qk[i];
                if (!isfinite(cq) || fabs(cq) > 32.0f) local_bad = true;
            }
            uint idx = r * MDH_WY_L + c;
            if constexpr (!F32_KQ) {
                prep.cq_hi[idx] = bfloat(cq);
            } else {
                bfloat chi, clo;
                wy_split2(cq, chi, clo);
                prep.cq_hi[idx] = chi;
                prep.cq_lo[idx] = clo;
            }
        }
    }
    for (uint16_t i = 0; i < kk.get_capacity(); ++i) {
        if (kk.is_valid_element(i)) {
            auto at = kk.get_multidimensional_index(i);
            uint c = uint(at[0]), r = uint(at[1]);
            float mval = 0.0f;
            if (r < L && c < r) {
                float dot = kk[i];
                if constexpr (F32_KQ) {
                    dot += sm.u.l_mat[r * MDH_WY_L + c] + sm.u.l_mat[c * MDH_WY_L + r];
                }
                uint tr = sm.st_tk[r], tc = sm.st_tk[c];
                float ratio = (tr == tc) ? 1.0f : (sm.exp_g[tr] * sm.inv_exp_g[tc]);
                mval = sm.beta[r] * ratio * dot;
                if (!isfinite(mval) || fabs(mval) > 8.0f) local_bad = true;
            }
            kk[i] = mval;
        }
    }
    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
        if (tid == 0u) prep.bad = 1u;
        return;
    }
    wy_ct_smem<MDH_WY_L>(kk, sm.u.l_mat);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    wy_invert<MDH_WY_L>(sm.u.l_mat, L, tid, sg, lane);

    for (uint idx = tid; idx < MDH_WY_L * MDH_WY_L; idx += MDH_WY_THREADS) {
        uint r = idx >> 6u, c = idx & 63u;
        float tv = (r < L && c <= r) ? sm.u.l_mat[idx] : 0.0f;
        if (!isfinite(tv) || fabs(tv) > 32.0f) local_bad = true;
        if constexpr (!F32_KQ) {
            prep.t_hi[idx] = bfloat(tv);
        } else {
            bfloat thi, tlo;
            wy_split2(tv, thi, tlo);
            prep.t_hi[idx] = thi;
            prep.t_lo[idx] = tlo;
        }
    }
    if (tid < MDH_WY_C) {
        prep.exp_g[tid] = (tid < cnt) ? sm.exp_g[tid] : 1.0f;
        prep.exp_last[tid] = (tid < cnt) ? sm.exp_last[tid] : 0.0f;
    }
    if (tid < MDH_WY_L) prep.beta[tid] = sm.beta[tid];
    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) prep.bad = atomic_load_explicit(&sm.bad, memory_order_relaxed) ? 1u : 0u;
}

kernel void mdh_wy_prep_bf16(
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
    device const uchar *decay [[buffer(2)]], device const uchar *rate [[buffer(3)]],
    device const uint *scan_buf [[buffer(4)]], device WyChunkPrepBf16 *preps [[buffer(5)]],
    constant float &scale [[buffer(6)]], constant uint &seqs [[buffer(7)]],
    constant uint &heads [[buffer(8)]], constant uint &kv_heads [[buffer(9)]],
    constant uint &store [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup WyPrepSmem sm;
    wy_prep_body<false>(q, k, decay, rate, scan_buf, preps, scale, seqs, heads, kv_heads, store, tg, tid, sm);
}

kernel void mdh_wy_prep_f32(
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
    device const uchar *decay [[buffer(2)]], device const uchar *rate [[buffer(3)]],
    device const uint *scan_buf [[buffer(4)]], device WyChunkPrepF32 *preps [[buffer(5)]],
    constant float &scale [[buffer(6)]], constant uint &seqs [[buffer(7)]],
    constant uint &heads [[buffer(8)]], constant uint &kv_heads [[buffer(9)]],
    constant uint &store [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup WyPrepSmem sm;
    wy_prep_body<true>(q, k, decay, rate, scan_buf, preps, scale, seqs, heads, kv_heads, store, tg, tid, sm);
}

#endif
