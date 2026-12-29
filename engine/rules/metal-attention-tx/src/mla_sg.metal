#if __METAL_VERSION__ >= 400
static inline float4 mla_unpack4_int4(ushort v, float sc) {
    ushort2 lo = ushort2(v & 0xFu, (v >> 4u) & 0xFu) | ushort2(0x6400u);
    ushort2 hi = ushort2((v >> 8u) & 0xFu, v >> 12u) | ushort2(0x6400u);
    return float4(half4(as_type<half2>(lo), as_type<half2>(hi)) - half4(1032.0h)) * sc;
}

template <uint FMT>
static inline float4 mla_sg_load4_f32(device const uchar *base, uint kv_row, uint elem) {
    if constexpr (FMT == KV_INT4) {
        device const uchar *rp = base + ulong(kv_row) * 288ul;
        float sc = float(*(device const half *)(rp + 256u + ((elem >> 5u) << 1u)));
        return mla_unpack4_int4(*(device const ushort *)(rp + (elem >> 1u)), sc);
    } else {
        return kv_load4_f32<FMT>(base, ulong(kv_row) * 512ul + elem);
    }
}

template <uint FMT>
static inline bfloat4 mla_load4_bf16(device const uchar *base, ulong off) {
    if constexpr (FMT == KV_BF16) {
        return *(device const bfloat4 *)(base + (off << 1u));
    } else {
        return bfloat4(kv_load4_f32<FMT>(base, off));
    }
}

constant uint MLA_SG_PS = 136u;

struct MlaSgSmem {
    alignas(16) bfloat p_s[64u * MLA_SG_PS];
    float4 tmp_s[16u * 8u];
    float4 psum_s[16u * 8u];
    uint4 kv_s[8u * 8u];
    float4 m_s[2u * 8u];
    float4 l_s[2u * 8u];
    float4 corr_s[2u * 8u];
    uint tile_ok[8u];
    uint stop_s;
    uint odd_s;
};

static inline constexpr uint16_t mla_sg_run(uint16_t j, uint16_t e) {
    return ((j >> 1) * 4 + e * 2 + (j & 1)) * 4;
}

template <typename K, typename V, typename S, typename O>
static inline bool mla_sg_tiles_known(
    thread const K &kb, thread const V &vb, thread const S &s, thread const O &o, uint x0, uint h) {
    bool ok = true;
    for (uint16_t i = 0; i < 32; i++) {
        uint16_t j = i >> 3, e = (i >> 2) & 1, n = i & 3;
        uint16_t at = mla_sg_run(j, e) + n, kt = (e * 4 + j) * 4 + n;
        int x = int(x0 + e * 16u + n), y = int(h + j * 8u);
        auto a = kb.get_multidimensional_index(kt), b = vb.get_multidimensional_index(at);
        auto f = s.get_multidimensional_index(at), g = o.get_multidimensional_index(at);
        ok = ok && a[0] == x && a[1] == y && b[0] == x && b[1] == y
            && f[0] == x && f[1] == y && g[0] == x && g[1] == y;
    }
    return simd_all(ok);
}

// Scalar fallback for unknown 32x32 cooperative tensor layouts.
template <uint KV_FMT>
static inline void mla_sg_slow(
    thread const MlaCtx &c, thread const MlaRange &r, uint split, uint tid, float qscale) {
    uint simd = tid >> 5u, lane = tid & 31u;
    for (uint hh = 0u; hh < 4u; hh++) {
        uint h = hh * 16u + simd;
        if (h >= r.nh) continue;
        float m, l;
        mla_init_state(m, l, c.sinks, r.has_sinks, r.sinks_fmt, split, r.h0 + h);
        ulong qb = (ulong(r.row) * c.heads + r.h0 + h) * 512ul;
        float4 qr[4], acc[4];
        #pragma unroll
        for (uint s = 0u; s < 4u; s++) {
            uint d = s * 128u + lane * 4u;
            qr[s] = kv_load4_plain(c.q_buf, qb + d, r.q_fmt) * qscale;
            acc[s] = float4(0.0f);
        }
        for (uint p = r.p_begin; p < r.p_end; p++) {
            uint j_id = mla_pick_id(c.ids, r.row, c.picks, r.from_list, r.from, r.to, p, r.p_end);
            if (j_id == 0xFFFFFFFFu) continue;
            uint kv_row = kv_kept_row(r.slot, j_id, r.kept_mode, c.kept_param, c.page_shift, c.page_mask, c.page_table);
            float dsum = 0.0f;
            float4 kv[4];
            #pragma unroll
            for (uint s = 0u; s < 4u; s++) {
                kv[s] = mla_sg_load4_f32<KV_FMT>(c.kv_buf, kv_row, s * 128u + lane * 4u);
                dsum += dot(qr[s], kv[s]);
            }
            float score = simd_sum(dsum);
            float next = max(m, score);
            float safe = (next == -INFINITY) ? 0.0f : next;
            float corr = (l > 0.0f) ? exp2(m - safe) : 0.0f;
            float wt = exp2(score - safe);
            m = next; l = l * corr + wt;
            #pragma unroll
            for (uint s = 0u; s < 4u; s++) acc[s] = fma(kv[s], float4(wt), acc[s] * corr);
        }
        ulong list = ulong(r.row) * c.heads + r.h0 + h;
        if (c.splits == 1u) {
            float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 4u; s++) mla_store4(c.out_buf, list * 512ul + s * 128u + lane * 4u, acc[s] * inv, r.out_fmt);
        } else {
            device float *part = (device float *)c.out_buf;
            ulong ob = (list * c.splits + split) * 514ul;
            if (lane == 0u) { part[ob] = m; part[ob + 1u] = l; }
            #pragma unroll
            for (uint s = 0u; s < 4u; s++) {
                uint d = s * 128u + lane * 4u;
                *(device float2 *)(part + ob + 2ul + d) = float2(acc[s].x, acc[s].y);
                *(device float2 *)(part + ob + 4ul + d) = float2(acc[s].z, acc[s].w);
            }
        }
    }
}

// Single-simdgroup 32x32x32 NAX NoPE 512 MLA kernel.
template <uint KV_FMT>
static inline void mla_sg_body(
    thread const MlaCtx &c, uint3 tg, uint tid, threadgroup MlaSgSmem &sm) {
    constexpr uint NTH = 512u, OUT_W = 512u;
    constexpr ulong EB = (KV_FMT == KV_FP8) ? 1ul : 2ul;
    MlaRange r;
    r.kept_mode = c.flags & 3u;
    r.from_list = (c.flags >> 2u) & 1u;
    r.has_sinks = (c.flags >> 3u) & 1u;
    r.q_fmt = (c.flags >> 4u) & 3u;
    r.out_fmt = (c.flags >> 6u) & 3u;
    r.sinks_fmt = (c.flags >> 8u) & 3u;
    uint hgroups = (c.heads + 63u) >> 6u, split = tg.x;
    r.row = tg.y / hgroups;
    uint hg = tg.y - r.row * hgroups;
    if (r.row >= c.rows || split >= c.splits) return;
    r.h0 = hg << 6u; r.nh = min(64u, c.heads - r.h0); r.slot = c.slots[r.row];
    uint pos = c.positions[r.row];
    r.from = (pos > c.before) ? (pos - c.before) : 0u;
    r.to = (pos + c.after < c.keys) ? (pos + c.after + 1u) : c.keys;
    uint start = (r.from_list == 0u) ? r.from : 0u;
    if (tid == 0u) {
        sm.stop_s = mla_find_stop(c.ids, r.row, c.keys, c.picks, r.from_list, r.to);
        sm.odd_s = 0u;
    }
    uint simd = tid >> 5u, lane = tid & 31u;
    uint h = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    uint x0 = ((lane & 1u) << 2u) | (lane & 8u);
    if (simd < 2u && (lane & 9u) == 0u) {
        float4 m0, l0;
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            float mv = -INFINITY, lv = 0.0f;
            uint head_local = simd * 32u + h + j * 8u;
            if (head_local < r.nh) mla_init_state(mv, lv, c.sinks, r.has_sinks, r.sinks_fmt, split, r.h0 + head_local);
            m0[j] = mv; l0[j] = lv;
        }
        sm.m_s[simd * 8u + h] = m0;
        sm.l_s[simd * 8u + h] = l0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint stop = sm.stop_s, total_p = (stop > start) ? (stop - start) : 0u;
    uint per_tiles = ((total_p + 31u) / 32u + c.splits - 1u) / c.splits;
    r.p_begin = min(start + split * per_tiles * 32u, stop);
    r.p_end = min(r.p_begin + per_tiles * 32u, stop);
    if (r.p_begin >= r.p_end) {
        mla_store_empty<NTH>(
            c.out_buf, c.sinks, r.has_sinks, r.sinks_fmt, r.out_fmt, r.row, c.heads, r.h0, r.nh,
            OUT_W, split, c.splits, tid);
        return;
    }

    using ET = extents<int32_t, 32, 32>;
    using DevT = tensor<device bfloat, ET, tensor_inline>;
    using TgT = tensor<threadgroup bfloat, ET, tensor_inline>;
    constexpr auto qk_desc = matmul2d_descriptor(32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(32, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto vb = pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<TgT, decltype(vb), float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<TgT, decltype(vb), float>();
    float qscale = c.scale * MLA_LOG2E;
    if (simd == 0u) {
        auto qk_chk = qk_op.template get_destination_cooperative_tensor<DevT, decltype(kb), float>();
        bool bad = (r.nh < 64u) || (r.q_fmt != KV_BF16) || !mla_sg_tiles_known(kb, vb, qk_chk, o0, x0, h);
        if (lane == 0u && bad) sm.odd_s = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm.odd_s != 0u) {
        mla_sg_slow<KV_FMT>(c, r, split, tid, qscale);
        return;
    }
    #pragma unroll
    for (uint16_t i = 0; i < 32; i++) { o0[i] = 0.0f; o1[i] = 0.0f; }

    uint kg = simd >> 1u, hh = simd & 1u;
    device bfloat *q_half = (device bfloat *)(c.q_buf + ((ulong(r.row) * c.heads + r.h0 + hh * 32u) * 512ul) * 2ul);

    for (uint p0 = r.p_begin; p0 < r.p_end; p0 += 256u) {
        uint k_base = p0 + kg * 32u;
        uint4 kv = uint4(0u);
        uint my_ok = 0u, my_safe = 0u;
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            uint j_id = mla_pick_id(c.ids, r.row, c.picks, r.from_list, r.from, r.to, k_base + h + j * 8u, r.p_end);
            if (j_id != 0xFFFFFFFFu) {
                uint rk = kv_kept_row(r.slot, j_id, r.kept_mode, c.kept_param, c.page_shift, c.page_mask, c.page_table);
                kv[j] = rk;
                my_ok |= (1u << (h + j * 8u));
                my_safe = max(my_safe, rk);
            }
        }
        uint ok_mask = simd_or(my_ok);
        uint safe_row = simd_max(my_safe);
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            if (((ok_mask >> (h + j * 8u)) & 1u) == 0u) kv[j] = safe_row;
        }
        if (hh == 0u && (lane & 9u) == 0u) sm.kv_s[kg * 8u + h] = kv;
        if (hh == 0u && lane == 0u) sm.tile_ok[kg] = ok_mask;

        auto qk = qk_op.template get_destination_cooperative_tensor<DevT, decltype(kb), float>();
        float4 tmax = float4(-INFINITY);
        if (ok_mask != 0u) {
            #pragma unroll
            for (uint16_t i = 0; i < 32; i++) qk[i] = 0.0f;
            device const uchar *kp[4];
            #pragma unroll
            for (uint16_t j = 0; j < 4; j++) {
                if constexpr (KV_FMT == KV_INT4) {
                    kp[j] = c.kv_buf + ulong(kv[j]) * 288ul;
                } else {
                    kp[j] = c.kv_buf + (ulong(kv[j]) * 512ul + x0) * EB;
                }
            }
            #pragma unroll
            for (uint d = 0u; d < 512u; d += 32u) {
                if constexpr (KV_FMT == KV_INT4) {
                    float sc[4];
                    #pragma unroll
                    for (uint16_t j = 0; j < 4; j++) {
                        sc[j] = float(*(device const half *)(kp[j] + 256u + (d >> 4u)));
                    }
                    #pragma unroll
                    for (uint16_t i = 0; i < 32; i += 4) {
                        uint16_t j = (i >> 2) & 3;
                        uint elem = d + (i & 16) + x0;
                        bfloat4 w = bfloat4(mla_unpack4_int4(*(device const ushort *)(kp[j] + (elem >> 1u)), sc[j]));
                        kb[i] = w.x; kb[i + 1] = w.y; kb[i + 2] = w.z; kb[i + 3] = w.w;
                    }
                } else {
                    #pragma unroll
                    for (uint16_t i = 0; i < 32; i += 4) {
                        bfloat4 w = mla_load4_bf16<KV_FMT>(kp[(i >> 2) & 3], d + (i & 16));
                        kb[i] = w.x; kb[i + 1] = w.y; kb[i + 2] = w.z; kb[i + 3] = w.w;
                    }
                }
                DevT tq(q_half + d, ET(), array<int32_t, 2>({1, 512}));
                qk_op.run(tq, kb, qk);
            }
            #pragma unroll
            for (uint16_t j = 0; j < 4; j++) {
                #pragma unroll
                for (uint16_t e = 0; e < 2; e++) {
                    uint16_t at = mla_sg_run(j, e);
                    #pragma unroll
                    for (uint16_t n = 0; n < 4; n++) {
                        bool ok = ((ok_mask >> (x0 + e * 16u + n)) & 1u) != 0u;
                        float v = ok ? (qk[at + n] * qscale) : -INFINITY;
                        qk[at + n] = v;
                        tmax[j] = max(tmax[j], v);
                    }
                }
            }
            tmax = max(tmax, simd_shuffle_xor(tmax, 1));
            tmax = max(tmax, simd_shuffle_xor(tmax, 8));
        }
        if ((lane & 9u) == 0u) sm.tmp_s[simd * 8u + h] = tmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 old_m = sm.m_s[hh * 8u + h], old_l = sm.l_s[hh * 8u + h], next = old_m;
        #pragma unroll
        for (uint t = 0u; t < 8u; t++) next = max(next, sm.tmp_s[((t << 1u) | hh) * 8u + h]);
        float4 safe = select(next, float4(0.0f), next == -INFINITY);
        float4 corr = select(float4(0.0f), exp2(old_m - safe), old_l > 0.0f);
        bfloat4 p_reg[8];
        float4 psum = float4(0.0f);
        if (ok_mask != 0u) {
            #pragma unroll
            for (uint16_t j = 0; j < 4; j++) {
                #pragma unroll
                for (uint16_t e = 0; e < 2; e++) {
                    uint16_t at = mla_sg_run(j, e);
                    float4 sv = float4(qk[at], qk[at + 1], qk[at + 2], qk[at + 3]);
                    bfloat4 w = bfloat4(exp2(sv - safe[j]));
                    p_reg[j * 2 + e] = w;
                    float4 pw = float4(w);
                    psum[j] += pw.x + pw.y + pw.z + pw.w;
                }
            }
            psum += simd_shuffle_xor(psum, 1);
            psum += simd_shuffle_xor(psum, 8);
        } else {
            #pragma unroll
            for (uint16_t i = 0; i < 8; i++) p_reg[i] = bfloat4(0.0bf);
        }
        if ((lane & 9u) == 0u) sm.psum_s[simd * 8u + h] = psum;
        if (kg == 0u && (lane & 9u) == 0u) {
            sm.corr_s[hh * 8u + h] = corr;
        }
        if (kg < 4u) {
            #pragma unroll
            for (uint16_t j = 0; j < 4; j++) {
                #pragma unroll
                for (uint16_t e = 0; e < 2; e++) {
                    *(threadgroup bfloat4 *)(sm.p_s + (hh * 32u + j * 8u + h) * MLA_SG_PS + kg * 32u + x0 + e * 16u) = p_reg[j * 2 + e];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kg == 0u && (lane & 9u) == 0u) {
            sm.m_s[hh * 8u + h] = next;
            float4 nl = sm.l_s[hh * 8u + h] * corr;
            #pragma unroll
            for (uint t = 0u; t < 8u; t++) nl += sm.psum_s[((t << 1u) | hh) * 8u + h];
            sm.l_s[hh * 8u + h] = nl;
        }
        if (p0 > r.p_begin) {
            float4 c0 = sm.corr_s[h], c1 = sm.corr_s[8u + h];
            if (any(c0 != 1.0f)) {
                #pragma unroll
                for (uint16_t i = 0; i < 32; i++) o0[i] *= c0[(i >> 4) * 2 + ((i >> 2) & 1)];
            }
            if (any(c1 != 1.0f)) {
                #pragma unroll
                for (uint16_t i = 0; i < 32; i++) o1[i] *= c1[(i >> 4) * 2 + ((i >> 2) & 1)];
            }
        }
        #define MLA_SG_PV(T_IDX, P_COL)                                                                  \
            if (sm.tile_ok[(T_IDX)] != 0u) {                                                             \
                uint4 vr = sm.kv_s[(T_IDX) * 8u + h];                                                    \
                device const uchar *vp[4];                                                               \
                if constexpr (KV_FMT == KV_INT4) {                                                       \
                    float sc[4];                                                                         \
                    _Pragma("unroll")                                                                    \
                    for (uint16_t j = 0; j < 4; j++) {                                                   \
                        vp[j] = c.kv_buf + ulong(vr[j]) * 288ul;                                         \
                        sc[j] = float(*(device const half *)(vp[j] + 256u + simd * 2u));                 \
                    }                                                                                    \
                    _Pragma("unroll")                                                                    \
                    for (uint16_t i = 0; i < 32; i += 4) {                                               \
                        uint16_t j = (i >> 4) * 2 + ((i >> 2) & 1);                                      \
                        uint elem = simd * 32u + x0 + (i & 8) * 2;                                       \
                        bfloat4 w = bfloat4(mla_unpack4_int4(*(device const ushort *)(vp[j] + (elem >> 1u)), sc[j])); \
                        vb[i] = w.x; vb[i + 1] = w.y; vb[i + 2] = w.z; vb[i + 3] = w.w;                  \
                    }                                                                                    \
                } else {                                                                                 \
                    _Pragma("unroll")                                                                    \
                    for (uint16_t j = 0; j < 4; j++) vp[j] = c.kv_buf + (ulong(vr[j]) * 512ul + simd * 32u + x0) * EB; \
                    _Pragma("unroll")                                                                    \
                    for (uint16_t i = 0; i < 32; i += 4) {                                               \
                        bfloat4 w = mla_load4_bf16<KV_FMT>(vp[(i >> 4) * 2 + ((i >> 2) & 1)], (i & 8) * 2); \
                        vb[i] = w.x; vb[i + 1] = w.y; vb[i + 2] = w.z; vb[i + 3] = w.w;                  \
                    }                                                                                    \
                }                                                                                        \
                TgT tp0(sm.p_s + (P_COL), ET(), array<int32_t, 2>({1, int(MLA_SG_PS)}));                 \
                TgT tp1(sm.p_s + 32u * MLA_SG_PS + (P_COL), ET(), array<int32_t, 2>({1, int(MLA_SG_PS)})); \
                pv_op.run(tp0, vb, o0);                                                                  \
                pv_op.run(tp1, vb, o1);                                                                  \
            }
        for (uint t = 0u; t < 4u; t++) { MLA_SG_PV(t, t * 32u); }
        if (p0 + 128u < r.p_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kg >= 4u) {
                #pragma unroll
                for (uint16_t j = 0; j < 4; j++) {
                    #pragma unroll
                    for (uint16_t e = 0; e < 2; e++) {
                        *(threadgroup bfloat4 *)(sm.p_s + (hh * 32u + j * 8u + h) * MLA_SG_PS + (kg - 4u) * 32u + x0 + e * 16u) = p_reg[j * 2 + e];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t = 4u; t < 8u; t++) { MLA_SG_PV(t, (t - 4u) * 32u); }
        }
        #undef MLA_SG_PV
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool whole = (c.splits == 1u);
    float4 inv0 = whole ? select(float4(0.0f), 1.0f / sm.l_s[h], sm.l_s[h] > 0.0f) : float4(1.0f);
    float4 inv1 = whole ? select(float4(0.0f), 1.0f / sm.l_s[8u + h], sm.l_s[8u + h] > 0.0f) : float4(1.0f);
    #define MLA_SG_STORE(O, HH_OUT, INV)                                                                 \
        _Pragma("unroll")                                                                                \
        for (uint16_t j = 0; j < 4; j++) {                                                               \
            ulong list = ulong(r.row) * c.heads + r.h0 + (HH_OUT) * 32u + h + j * 8u;                    \
            if (whole) {                                                                                 \
                ulong ob = list * 512ul + simd * 32u + x0;                                               \
                _Pragma("unroll")                                                                        \
                for (uint16_t e = 0; e < 2; e++) {                                                       \
                    uint16_t idx = mla_sg_run(j, e);                                                     \
                    float4 v = float4((O)[idx], (O)[idx + 1], (O)[idx + 2], (O)[idx + 3]) * (INV)[j];    \
                    mla_store4(c.out_buf, ob + e * 16u, v, r.out_fmt);                                   \
                }                                                                                        \
            } else {                                                                                     \
                device float *part = (device float *)c.out_buf;                                          \
                ulong ob = (list * c.splits + split) * 514ul;                                            \
                if (simd == 0u && (lane & 9u) == 0u) {                                                   \
                    part[ob] = sm.m_s[(HH_OUT) * 8u + h][j];                                             \
                    part[ob + 1u] = sm.l_s[(HH_OUT) * 8u + h][j];                                        \
                }                                                                                        \
                _Pragma("unroll")                                                                        \
                for (uint16_t e = 0; e < 2; e++) {                                                       \
                    uint16_t idx = mla_sg_run(j, e);                                                     \
                    ulong off = ob + 2ul + simd * 32u + x0 + e * 16u;                                    \
                    *(device float2 *)(part + off) = float2((O)[idx], (O)[idx + 1]);                     \
                    *(device float2 *)(part + off + 2u) = float2((O)[idx + 2], (O)[idx + 3]);            \
                }                                                                                        \
            }                                                                                            \
        }
    MLA_SG_STORE(o0, 0u, inv0);
    MLA_SG_STORE(o1, 1u, inv1);
    #undef MLA_SG_STORE
}

#define MLA_SG_ENTRY(NAME, FMT)                                                                      \
    kernel void NAME(MLA_ARGS) {                                                                     \
        MLA_BUILD_CTX; threadgroup MlaSgSmem sm;                                                     \
        mla_sg_body<FMT>(c, tg, tid, sm);                                                            \
    }

MLA_SG_ENTRY(mla_sg_nope_512_bf16, KV_BF16)
MLA_SG_ENTRY(mla_sg_nope_512_f16, KV_F16)
MLA_SG_ENTRY(mla_sg_nope_512_fp8, KV_FP8)
MLA_SG_ENTRY(mla_sg_nope_512_int4, KV_INT4)
#endif
