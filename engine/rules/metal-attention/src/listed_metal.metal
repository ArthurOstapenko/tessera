// Listed-key attention on simdgroup and Metal 4 tensor ops.

constant uint LM_THREADS = 256u;
constant uint LM_BK = 8u;
constant uint LM_TX_BK = 32u;

struct LmCtx {
    device const uchar *q_buf, *k_buf, *v_buf;
    device const uint *ids, *slots, *positions, *page_table;
    device uchar *out_buf;
    float scale;
    uint rows, keys, heads, kv_heads, picks, before, after, splits;
    uint kept_param, page_shift, page_mask, flags;
};

template <uint D>
struct LmSmem {
    float k_s[LM_BK * (D + 4u)], v_s[LM_BK * (D + 4u)];
    float s_red[8][8][LM_BK], p_s[8u * LM_BK];
    float m_s[8], l_s[8], corr_s[8];
    uint valid_s[LM_BK], stop_s;
};

// Base-2 online softmax for legacy 8-head tiles.
template <uint D>
static inline void lm_softmax(threadgroup LmSmem<D> &sm, float qscale, float lg_f, uint tid) {
    if (tid >= 8u * LM_BK) return;
    uint sh = tid >> 3u, sk = tid & 7u;
    bool ok = sm.valid_s[sk] != 0u;
    float score = -INFINITY;
    if (ok) {
        score = (sm.s_red[0][sh][sk] + sm.s_red[1][sh][sk] + sm.s_red[2][sh][sk] +
                 sm.s_red[3][sh][sk] + sm.s_red[4][sh][sk] + sm.s_red[5][sh][sk] +
                 sm.s_red[6][sh][sk] + sm.s_red[7][sh][sk]) * qscale;
    }
    float tmax = score;
    for (uint off = 1u; off <= 4u; off <<= 1u) tmax = max(tmax, simd_shuffle_xor(tmax, off));
    float old_m = sm.m_s[sh], old_l = sm.l_s[sh];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float next_m = max(old_m, tmax), safe = (next_m == -INFINITY) ? 0.0f : next_m;
    float corr = (old_l > 0.0f) ? exp2(old_m - safe) : 0.0f;
    float pv = ok ? exp2(score - safe - lg_f) : 0.0f, psum = pv;
    for (uint off = 1u; off <= 4u; off <<= 1u) psum += simd_shuffle_xor(psum, off);
    sm.p_s[sh * LM_BK + sk] = pv;
    if (sk == 0u) { sm.m_s[sh] = next_m; sm.l_s[sh] = old_l * corr + psum; sm.corr_s[sh] = corr; }
}

template <uint D, uint FMT>
static inline void lm_body(thread const LmCtx &c, uint3 tg, uint tid, threadgroup LmSmem<D> &sm) {
    constexpr uint STRIDE = D + 4u, DS = D / 8u, NT = DS / 8u, QUADS = D / 4u;
    uint kept_mode = c.flags & 3u, from_list = (c.flags >> 2u) & 1u;
    uint q_fmt = (c.flags >> 4u) & 3u, out_fmt = (c.flags >> 6u) & 3u;
    uint group = c.heads / c.kv_heads, hgroups = (group + 7u) >> 3u, split = tg.y;
    uint row = tg.x / (c.kv_heads * hgroups), rest = tg.x - row * (c.kv_heads * hgroups);
    uint kvh = rest / hgroups, hg = rest - kvh * hgroups;
    if (row >= c.rows || split >= c.splits) return;
    uint h0 = kvh * group + hg * 8u, nh = min(8u, group - hg * 8u);
    uint slot = c.slots[row], pos = c.positions[row];
    uint from = (pos > c.before) ? (pos - c.before) : 0u;
    uint to = uint(min(ulong(pos) + ulong(c.after) + 1ul, ulong(c.keys)));
    uint start = (from_list == 0u) ? from : 0u;
    float qscale = c.scale * MLA_LOG2E;
    float lg_f = float(32u - clz(max(c.picks, 1u) - 1u));
    if (tid == 0u) sm.stop_s = mla_find_stop(c.ids, row, c.keys, c.picks, from_list, to);
    if (tid < 8u) { sm.m_s[tid] = -INFINITY; sm.l_s[tid] = 0.0f; }
    for (uint i = tid; i < 8u * QUADS; i += LM_THREADS) {
        uint h = i / QUADS, d = (i - h * QUADS) * 4u;
        float4 qv = (h < nh) ? kv_load4_plain(c.q_buf, (ulong(row) * c.heads + h0 + h) * D + d, q_fmt)
                             : float4(0.0f);
        *(threadgroup float4 *)(sm.k_s + h * STRIDE + d) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint stop = sm.stop_s, total = (stop > start) ? (stop - start) : 0u;
    uint tiles = total / LM_BK + ((total % LM_BK) != 0u ? 1u : 0u);
    uint per = (tiles + c.splits - 1u) / c.splits;
    ulong span = ulong(per) * LM_BK;
    uint p_begin = uint(min(ulong(start) + ulong(split) * span, ulong(stop)));
    uint p_end = uint(min(ulong(p_begin) + span, ulong(stop)));

    uint simd = tid >> 5u, lane = tid & 31u, col_base = simd * DS;
    uint tile_row = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint tile_col = (((lane >> 2u) & 2u) << 1u) + ((lane & 1u) << 1u);
    simdgroup_float8x8 q_mat[NT], o_acc[NT];
    for (uint s = 0u; s < NT; s++) {
        simdgroup_load(q_mat[s], sm.k_s + col_base + s * 8u, STRIDE);
        o_acc[s] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p0 = p_begin; p0 < p_end; p0 += LM_BK) {
        uint j_id = mla_pick_id(c.ids, row, c.picks, from_list, from, to, p0 + simd, p_end);
        if (lane == 0u) sm.valid_s[simd] = (j_id != 0xFFFFFFFFu) ? 1u : 0u;
        if (j_id != 0xFFFFFFFFu) {
            uint kv_row = kv_kept_row(slot, j_id, kept_mode, c.kept_param, c.page_shift, c.page_mask, c.page_table);
            ulong base = (ulong(kv_row) * c.kv_heads + kvh) * D;
            for (uint q4 = lane; q4 < QUADS; q4 += 32u) {
                *(threadgroup float4 *)(sm.k_s + simd * STRIDE + q4 * 4u) = kv_load4_f32<FMT>(c.k_buf, base + q4 * 4u);
                *(threadgroup float4 *)(sm.v_s + simd * STRIDE + q4 * 4u) = kv_load4_f32<FMT>(c.v_buf, base + q4 * 4u);
            }
        } else {
            for (uint q4 = lane; q4 < QUADS; q4 += 32u) {
                *(threadgroup float4 *)(sm.k_s + simd * STRIDE + q4 * 4u) = float4(0.0f);
                *(threadgroup float4 *)(sm.v_s + simd * STRIDE + q4 * 4u) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint s = 0u; s < NT; s++) {
            simdgroup_float8x8 kb;
            simdgroup_load(kb, sm.k_s + col_base + s * 8u, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s_acc, q_mat[s], kb, s_acc);
        }
        simdgroup_store(s_acc, &sm.s_red[simd][0][0], LM_BK);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        lm_softmax<D>(sm, qscale, lg_f, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_corr = sm.corr_s[tile_row];
        simdgroup_float8x8 pm;
        simdgroup_load(pm, sm.p_s, LM_BK);
        for (uint j = 0u; j < NT; j++) {
            simdgroup_float8x8 vb, part;
            simdgroup_load(vb, sm.v_s + col_base + j * 8u, STRIDE);
            simdgroup_multiply(part, pm, vb);
            for (uint e = 0u; e < 2u; e++) {
                o_acc[j].thread_elements()[e] = o_acc[j].thread_elements()[e] * row_corr + part.thread_elements()[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint h = tile_row;
    bool whole = c.splits == 1u;
    ulong stride = whole ? ulong(D) : ulong(D + 2u);
    ulong lead = ((ulong(row) * c.heads + h0 + h) * c.splits + split) * stride;
    if (!whole && tid < nh) {
        ulong at = ((ulong(row) * c.heads + h0 + tid) * c.splits + split) * stride;
        ((device float *)c.out_buf)[at] = sm.m_s[tid];
        ((device float *)c.out_buf)[at + 1u] = sm.l_s[tid];
    }
    if (h >= nh) return;
    float l = sm.l_s[h], norm = whole ? ((l > 0.0f) ? (1.0f / l) : 0.0f) : 1.0f;
    ulong at = lead + (whole ? 0ul : 2ul) + col_base + tile_col;
    for (uint j = 0u; j < NT; j++)
        mla_store2(c.out_buf, at + j * 8u, float2(o_acc[j].thread_elements()[0], o_acc[j].thread_elements()[1]) * norm, whole ? out_fmt : uint(KV_F32));
}

#define LM_ARGS device const uchar *q_buf [[buffer(0)]], device const uchar *k_buf [[buffer(1)]], \
    device const uchar *v_buf [[buffer(2)]], device const uint *ids [[buffer(3)]], \
    device const uint *slots [[buffer(4)]], device const uint *positions [[buffer(5)]], \
    device const uint *page_table [[buffer(6)]], device uchar *out_buf [[buffer(7)]], \
    constant float &scale [[buffer(8)]], constant uint &rows [[buffer(9)]], constant uint &keys [[buffer(10)]], \
    constant uint &heads [[buffer(11)]], constant uint &kv_heads [[buffer(12)]], constant uint &picks [[buffer(13)]], \
    constant uint &before [[buffer(14)]], constant uint &after [[buffer(15)]], constant uint &splits [[buffer(16)]], \
    constant uint &kept_param [[buffer(17)]], constant uint &page_shift [[buffer(18)]], \
    constant uint &page_mask [[buffer(19)]], constant uint &flags [[buffer(20)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define LM_CTX_INIT LmCtx c = {q_buf, k_buf, v_buf, ids, slots, positions, page_table, out_buf, scale, rows, keys, heads, kv_heads, picks, before, after, splits, kept_param, page_shift, page_mask, flags}

#define LM_ENTRY(NAME, D, FMT) kernel void NAME(LM_ARGS) { \
    LM_CTX_INIT; threadgroup LmSmem<D> sm; lm_body<D, FMT>(c, tg, tid, sm); }

#define LM_DIM(D) LM_ENTRY(lm_##D##_f32, D##u, KV_F32) LM_ENTRY(lm_##D##_bf16, D##u, KV_BF16) \
    LM_ENTRY(lm_##D##_f16, D##u, KV_F16) LM_ENTRY(lm_##D##_fp8, D##u, KV_FP8)

LM_DIM(64) LM_DIM(128) LM_DIM(192) LM_DIM(256)

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
using LmDevF = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
using LmDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using LmTgB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;
using LmTgF = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

template <uint D, uint GH, bool STAGE_Q>
struct LmTxSmem {
    alignas(16) bfloat kv_s[LM_TX_BK * (D + 8u)];
    alignas(16) bfloat q_s[STAGE_Q ? (GH * (D + 8u)) : 8u];
    float s_s[GH * LM_TX_BK];
    bfloat p_s[GH * LM_TX_BK];
    float m_s[GH], l_s[GH], corr_s[GH];
    uint valid_s[LM_TX_BK], stop_s;
    atomic_uint any_corr;
};

template <uint FMT>
static inline ulong2 lm_load8_bf16(device const uchar *buf, ulong off) {
    if constexpr (FMT == KV_BF16) {
        return *(device const ulong2 *)(buf + (off << 1u));
    } else if constexpr (FMT == KV_F16) {
        half4 h0 = *(device const half4 *)(buf + (off << 1u));
        half4 h1 = *(device const half4 *)(buf + ((off + 4ul) << 1u));
        return ulong2(as_type<ulong>(bfloat4(float4(h0))), as_type<ulong>(bfloat4(float4(h1))));
    } else {
        float4 f0 = float4(kv_fp8_h4(*(device const uchar4 *)(buf + off)));
        float4 f1 = float4(kv_fp8_h4(*(device const uchar4 *)(buf + off + 4ul)));
        return ulong2(as_type<ulong>(bfloat4(f0)), as_type<ulong>(bfloat4(f1)));
    }
}

template <uint D, uint FMT, uint LPR, uint VSTEP, bool CHECK_BAD>
static inline void lm_stage_kv(
    device const uchar *buf, ulong kv_base, bool ok, threadgroup bfloat *kv_s,
    uint kr, uint kt, threadgroup atomic_uint *flags) {
    constexpr uint STRIDE = D + 8u;
    bool bad = false;
    #pragma unroll
    for (uint s = 0u; s < VSTEP; s++) {
        uint q8 = kt + s * LPR;
        ulong2 v = ok ? lm_load8_bf16<FMT>(buf, kv_base + q8 * 8u) : ulong2(0ul);
        if constexpr (CHECK_BAD) {
            ushort4 e = ushort4(0x7F80u);
            bad = bad || any((as_type<ushort4>(v.x) & e) == e) || any((as_type<ushort4>(v.y) & e) == e);
        }
        *(threadgroup ulong2 *)(kv_s + kr * STRIDE + q8 * 8u) = v;
    }
    if constexpr (CHECK_BAD) if (bad) atomic_fetch_or_explicit(flags, 2u, memory_order_relaxed);
}

static inline void lm_soft_row(
    float score, bool ok, uint sh, uint lane, float lg_f, threadgroup float *m_s,
    threadgroup float *l_s, threadgroup float *corr_s, threadgroup bfloat *p_s,
    threadgroup atomic_uint *any_corr) {
    float tmax = simd_max(score), old_m = m_s[sh], old_l = l_s[sh];
    float next_m = max(old_m, tmax), safe = (next_m == -INFINITY) ? 0.0f : next_m;
    float corr = (old_l > 0.0f) ? exp2(old_m - safe) : 0.0f;
    float pv = ok ? exp2(score - safe - lg_f) : 0.0f, psum = simd_sum(pv);
    p_s[sh * LM_TX_BK + lane] = bfloat(pv);
    if (lane == 0u) {
        m_s[sh] = next_m; l_s[sh] = old_l * corr + psum; corr_s[sh] = corr;
        if (old_l > 0.0f && corr != 1.0f) atomic_fetch_or_explicit(any_corr, 1u, memory_order_relaxed);
    }
}

template <typename CoOp>
static inline void lm_tx_zero(thread CoOp &o) {
    for (uint16_t i = 0; i < o.get_capacity(); ++i) if (o.is_valid_element(i)) o[i] = 0.0f;
}

template <uint NC, typename CoOp>
static inline void lm_tx_rescale(
    threadgroup const float *corr_s, thread CoOp &o0, thread CoOp &o1, thread CoOp &o2) {
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (!o0.is_valid_element(i)) continue;
        float rc = corr_s[uint(o0.get_multidimensional_index(i)[1])];
        if (rc != 1.0f) {
            o0[i] *= rc; if constexpr (NC >= 2u) o1[i] *= rc; if constexpr (NC >= 3u) o2[i] *= rc;
        }
    }
}

template <uint D, uint NC, uint VD, typename PvOp, typename CoOp>
static inline void lm_tx_pv(
    thread PvOp &pv_op, thread LmTgB &tp, threadgroup bfloat *kv_s,
    thread CoOp &o0, thread CoOp &o1, thread CoOp &o2) {
    constexpr uint STRIDE = D + 8u;
    LmTgB tv0(kv_s, dextents<int32_t, 2>(int(VD), int(LM_TX_BK)), array<int32_t, 2>({1, int(STRIDE)}));
    pv_op.run(tp, tv0, o0);
    if constexpr (NC >= 2u) {
        LmTgB tv1(kv_s + VD, dextents<int32_t, 2>(int(VD), int(LM_TX_BK)), array<int32_t, 2>({1, int(STRIDE)}));
        pv_op.run(tp, tv1, o1);
    }
    if constexpr (NC >= 3u) {
        LmTgB tv2(kv_s + 2u * VD, dextents<int32_t, 2>(int(VD), int(LM_TX_BK)), array<int32_t, 2>({1, int(STRIDE)}));
        pv_op.run(tp, tv2, o2);
    }
}

template <uint D, uint NC, uint VD, typename CoOp>
static inline void lm_tx_pv_safe(
    threadgroup const bfloat *p_s, threadgroup const bfloat *kv_s,
    threadgroup const uint *valid_s, thread CoOp &o0, thread CoOp &o1, thread CoOp &o2) {
    constexpr uint STRIDE = D + 8u;
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (!o0.is_valid_element(i)) continue;
        auto at = o0.get_multidimensional_index(i);
        uint col = uint(at[0]), sh = uint(at[1]), mask = valid_s[sh >> 3u];
        while (mask != 0u) {
            uint k = ctz(mask); mask &= mask - 1u;
            float pw = float(p_s[sh * LM_TX_BK + k]);
            o0[i] += pw * float(kv_s[k * STRIDE + col]);
            if constexpr (NC >= 2u) o1[i] += pw * float(kv_s[k * STRIDE + VD + col]);
            if constexpr (NC >= 3u) o2[i] += pw * float(kv_s[k * STRIDE + 2u * VD + col]);
        }
    }
}

template <bool SHARE, typename CoOp>
static inline void lm_tx_write(
    thread const CoOp &o, uint col0, device uchar *out_buf, threadgroup const float *l_s,
    uint r_base, uint rows, uint heads, uint h0, uint nh, uint split, uint splits, uint out_fmt, uint d_width) {
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (!o.is_valid_element(i)) continue;
        auto at = o.get_multidimensional_index(i);
        uint col = col0 + uint(at[0]), sh = uint(at[1]);
        uint row = SHARE ? (r_base + (sh >> 3u)) : r_base, h = SHARE ? (sh & 7u) : sh;
        if (row >= rows || h >= nh) continue;
        if (splits == 1u) {
            float inv = (l_s[sh] > 0.0f) ? (1.0f / l_s[sh]) : 0.0f;
            kv_store1(out_buf, (ulong(row) * heads + h0 + h) * d_width + col, o[i] * inv, out_fmt);
        } else {
            ulong ob = ((ulong(row) * heads + h0 + h) * splits + split) * ulong(d_width + 2u);
            ((device float *)out_buf)[ob + 2ull + col] = o[i];
        }
    }
}

template <bool SHARE, uint D, uint NC, uint VD, uint GH, typename CoOp>
static inline void lm_tx_epilogue(
    thread const CoOp &o0, thread const CoOp &o1, thread const CoOp &o2,
    device uchar *out_buf, threadgroup const float *m_s, threadgroup const float *l_s,
    uint r_base, uint rows, uint heads, uint h0, uint nh, uint split, uint splits, uint out_fmt, uint tid) {
    lm_tx_write<SHARE>(o0, 0u, out_buf, l_s, r_base, rows, heads, h0, nh, split, splits, out_fmt, D);
    if constexpr (NC >= 2u) lm_tx_write<SHARE>(o1, VD, out_buf, l_s, r_base, rows, heads, h0, nh, split, splits, out_fmt, D);
    if constexpr (NC >= 3u) lm_tx_write<SHARE>(o2, 2u * VD, out_buf, l_s, r_base, rows, heads, h0, nh, split, splits, out_fmt, D);
    if (splits > 1u && tid < GH) {
        uint row = SHARE ? (r_base + (tid >> 3u)) : r_base, h = SHARE ? (tid & 7u) : tid;
        if (row < rows && h < nh) {
            ulong ob = ((ulong(row) * heads + h0 + h) * splits + split) * ulong(D + 2u);
            ((device float *)out_buf)[ob] = m_s[tid]; ((device float *)out_buf)[ob + 1u] = l_s[tid];
        }
    }
}

// Metal 4 matmul2d listed attention, single-row or 2-row shared KV.
template <uint D, uint FMT, uint GH, uint SGS, bool STAGE_Q, bool SHARE>
static inline void lm_tx_body(
    thread const LmCtx &c, uint entries_off, uint group_cap,
    uint3 tg, uint tid, threadgroup LmTxSmem<D, GH, STAGE_Q> &sm) {
    constexpr uint NTH = SGS * 32u, STRIDE = D + 8u, VD = (D == 128u || D == 256u) ? 128u : 64u, NC = D / VD;
    constexpr uint LPR = NTH / LM_TX_BK, VSTEP = (D / 8u) / LPR, Q4 = D / 4u;
    uint kept_mode = c.flags & 3u, from_list = (c.flags >> 2u) & 1u;
    uint q_fmt = (c.flags >> 4u) & 3u, out_fmt = (c.flags >> 6u) & 3u;
    uint group = c.heads / c.kv_heads, hgroups = SHARE ? 1u : ((group + GH - 1u) / GH), split = tg.y;
    uint row, kvh, h0, nh, grp = 0u, n_blks = 0u, slot = 0u, from = 0u, to = 0u;
    uint p_begin, p_end, p_step = SHARE ? 1u : LM_TX_BK;
    if constexpr (SHARE) {
        uint n_groups = (c.rows + 1u) >> 1u, gb = tg.x / c.kv_heads;
        kvh = tg.x - gb * c.kv_heads;
        if (gb >= n_groups || split >= c.splits) return;
        grp = (n_groups - 1u) - gb; row = grp << 1u; h0 = kvh * group; nh = group;
        n_blks = c.ids[grp];
        uint total_tiles = (n_blks + 7u) >> 3u, per = (total_tiles + c.splits - 1u) / c.splits;
        p_begin = min(split * per, total_tiles); p_end = min(p_begin + per, total_tiles);
        if (p_begin >= p_end) {
            for (uint ri = 0u; ri < 2u; ri++) if (row + ri < c.rows)
                mla_store_empty<NTH>(c.out_buf, c.k_buf, 0u, 0u, out_fmt, row + ri, c.heads, h0, nh, D, split, c.splits, tid);
            return;
        }
        if (tid == 0u) {
            uint s0 = c.slots[row];
            sm.valid_s[2] = s0; sm.valid_s[3] = (row + 1u < c.rows) ? c.slots[row + 1u] : s0;
        }
    } else {
        row = tg.x / (c.kv_heads * hgroups);
        uint rest = tg.x - row * (c.kv_heads * hgroups), hg = rest % hgroups;
        kvh = rest / hgroups;
        if (row >= c.rows || split >= c.splits) return;
        h0 = kvh * group + hg * GH; nh = min(GH, group - hg * GH);
        slot = c.slots[row];
        uint pos = c.positions[row];
        from = (pos > c.before) ? (pos - c.before) : 0u;
        to = uint(min(ulong(pos) + ulong(c.after) + 1ul, ulong(c.keys)));
        uint start = (from_list == 0u) ? from : 0u;
        if (tid == 0u) sm.stop_s = mla_find_stop(c.ids, row, c.keys, c.picks, from_list, to);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint stop = sm.stop_s, total = (stop > start) ? (stop - start) : 0u;
        uint tiles = (total + LM_TX_BK - 1u) / LM_TX_BK, per = (tiles + c.splits - 1u) / c.splits;
        ulong span = ulong(per) * LM_TX_BK;
        p_begin = uint(min(ulong(start) + ulong(split) * span, ulong(stop)));
        p_end = uint(min(ulong(p_begin) + span, ulong(stop)));
        if (p_begin >= p_end) {
            mla_store_empty<NTH>(c.out_buf, c.q_buf, 0u, 0u, out_fmt, row, c.heads, h0, nh, D, split, c.splits, tid);
            return;
        }
    }
    if (tid < GH) { sm.m_s[tid] = -INFINITY; sm.l_s[tid] = 0.0f; }
    if constexpr (STAGE_Q) {
        for (uint idx = tid; idx < GH * Q4; idx += NTH) {
            uint sh = idx / Q4, d = (idx - sh * Q4) * 4u;
            uint r = SHARE ? (row + (sh >> 3u)) : row, lh = SHARE ? (sh & 7u) : sh;
            *(threadgroup bfloat4 *)(sm.q_s + sh * STRIDE + d) = (r < c.rows && lh < nh)
                ? bfloat4(kv_load4_plain(c.q_buf, (ulong(r) * c.heads + h0 + lh) * D + d, q_fmt)) : bfloat4(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(GH, LM_TX_BK, int(D), false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(GH, int(VD), LM_TX_BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<SGS>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<SGS>> pv_op;
    auto o0 = pv_op.template get_destination_cooperative_tensor<LmTgB, LmTgB, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<LmTgB, LmTgB, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<LmTgB, LmTgB, float>();
    lm_tx_zero(o0);
    if constexpr (NC >= 2u) lm_tx_zero(o1);
    if constexpr (NC >= 3u) lm_tx_zero(o2);

    ulong q_off = (ulong(row) * c.heads + h0) * D;
    LmTgB tk(sm.kv_s, dextents<int32_t, 2>(int(D), int(LM_TX_BK)), array<int32_t, 2>({1, int(STRIDE)}));
    LmTgF ts(sm.s_s, dextents<int32_t, 2>(int(LM_TX_BK), int(STAGE_Q ? GH : nh)), array<int32_t, 2>({1, int(LM_TX_BK)}));
    LmTgB tp(sm.p_s, dextents<int32_t, 2>(int(LM_TX_BK), int(GH)), array<int32_t, 2>({1, int(LM_TX_BK)}));
    device const uint2 *entries = SHARE ? ((device const uint2 *)(c.ids + entries_off) + ulong(grp) * ulong(group_cap)) : nullptr;
    uint kr = tid / LPR, kt = tid - kr * LPR, bi = kr >> 2u, sub = kr & 3u, simd = tid >> 5u, lane = tid & 31u;
    float qscale = c.scale * MLA_LOG2E, lg_f = float(32u - clz(max(c.picks, 1u) - 1u));

    for (uint p0 = p_begin; p0 < p_end; p0 += p_step) {
        if (tid == 0u) atomic_store_explicit(&sm.any_corr, 0u, memory_order_relaxed);
        bool ok = false;
        ulong kv_base = 0ul;
        if constexpr (SHARE) {
            if (simd == 0u) {
                uint idx = (p0 << 3u) + lane, m = (lane < 8u && idx < n_blks) ? entries[idx].y : 0u;
                uint rm0 = simd_or((lane < 8u) ? ((m & 0xFu) << (lane << 2u)) : 0u);
                uint rm1 = simd_or((lane < 8u) ? (((m >> 4u) & 0xFu) << (lane << 2u)) : 0u);
                if (lane == 0u) { sm.valid_s[0] = rm0; sm.valid_s[1] = rm1; }
            }
            uint b_idx = (p0 << 3u) + bi;
            if (b_idx < n_blks) {
                uint2 e = entries[b_idx];
                ok = (e.y & (0x11u << sub)) != 0u;
                if (ok) {
                    uint kv_row = kv_kept_row(sm.valid_s[2u + (e.x >> 31u)], ((e.x & 0x7FFFFFFFu) << 2u) | sub, kept_mode, c.kept_param, c.page_shift, c.page_mask, c.page_table);
                    kv_base = (ulong(kv_row) * c.kv_heads + kvh) * D;
                }
            }
        } else {
            uint j_id = mla_pick_id(c.ids, row, c.picks, from_list, from, to, p0 + kr, p_end);
            ok = (j_id != 0xFFFFFFFFu);
            if (kt == 0u) sm.valid_s[kr] = ok ? 1u : 0u;
            if (ok) {
                uint kv_row = kv_kept_row(slot, j_id, kept_mode, c.kept_param, c.page_shift, c.page_mask, c.page_table);
                kv_base = (ulong(kv_row) * c.kv_heads + kvh) * D;
            }
        }
        lm_stage_kv<D, FMT, LPR, VSTEP, false>(c.k_buf, kv_base, ok, sm.kv_s, kr, kt, nullptr);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (STAGE_Q) {
            LmTgB tqs(sm.q_s, dextents<int32_t, 2>(int(D), int(GH)), array<int32_t, 2>({1, int(STRIDE)}));
            qk_op.run(tqs, tk, ts);
        } else if (q_fmt == KV_BF16) {
            LmDevB tqb((device bfloat *)(c.q_buf + q_off * 2ull), dextents<int32_t, 2>(int(D), int(nh)), array<int32_t, 2>({1, int(D)}));
            qk_op.run(tqb, tk, ts);
        } else {
            LmDevF tqf((device float *)(c.q_buf + q_off * 4ull), dextents<int32_t, 2>(int(D), int(nh)), array<int32_t, 2>({1, int(D)}));
            qk_op.run(tqf, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lm_stage_kv<D, FMT, LPR, VSTEP, SHARE>(c.v_buf, kv_base, ok, sm.kv_s, kr, kt, &sm.any_corr);
        for (uint sh = simd; sh < GH; sh += SGS) {
            bool rok = SHARE
                ? ((row + (sh >> 3u) < c.rows) && ((sh & 7u) < nh) && (((sm.valid_s[sh >> 3u] >> lane) & 1u) != 0u))
                : ((sh < nh) && (sm.valid_s[lane] != 0u));
            lm_soft_row(rok ? (sm.s_s[sh * LM_TX_BK + lane] * qscale) : -INFINITY, rok, sh, lane, lg_f, sm.m_s, sm.l_s, sm.corr_s, sm.p_s, &sm.any_corr);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tf = atomic_load_explicit(&sm.any_corr, memory_order_relaxed);
        if (p0 > p_begin && (tf & 1u) != 0u) lm_tx_rescale<NC>(sm.corr_s, o0, o1, o2);
        if constexpr (SHARE) {
            if ((tf & 2u) != 0u) lm_tx_pv_safe<D, NC, VD>(sm.p_s, sm.kv_s, sm.valid_s, o0, o1, o2);
            else lm_tx_pv<D, NC, VD>(pv_op, tp, sm.kv_s, o0, o1, o2);
        } else { lm_tx_pv<D, NC, VD>(pv_op, tp, sm.kv_s, o0, o1, o2); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    lm_tx_epilogue<SHARE, D, NC, VD, GH>(o0, o1, o2, c.out_buf, sm.m_s, sm.l_s, row, c.rows, c.heads, h0, nh, split, c.splits, out_fmt, tid);
}

#define LM_TX_ENTRY(NAME, D, FMT, GH, SGS, STAGE_Q) kernel void NAME(LM_ARGS) { \
    LM_CTX_INIT; threadgroup LmTxSmem<D, GH, STAGE_Q> sm; lm_tx_body<D, FMT, GH, SGS, STAGE_Q, false>(c, 0u, 0u, tg, tid, sm); }
#define LM_S2_ENTRY(NAME, D, FMT) kernel void NAME( \
    device const uchar *q_buf [[buffer(0)]], device const uchar *k_buf [[buffer(1)]], \
    device const uchar *v_buf [[buffer(2)]], device const uint *prep_buf [[buffer(3)]], \
    device const uint *slots [[buffer(4)]], device const uint *page_table [[buffer(5)]], \
    device uchar *out_buf [[buffer(6)]], constant float &scale [[buffer(7)]], \
    constant uint &rows [[buffer(8)]], constant uint &heads [[buffer(9)]], \
    constant uint &kv_heads [[buffer(10)]], constant uint &picks [[buffer(11)]], \
    constant uint &splits [[buffer(12)]], constant uint &entries_off [[buffer(13)]], \
    constant uint &group_cap [[buffer(14)]], constant uint &kept_param [[buffer(15)]], \
    constant uint &page_shift [[buffer(16)]], constant uint &page_mask [[buffer(17)]], \
    constant uint &flags [[buffer(18)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    LmCtx c = {q_buf, k_buf, v_buf, prep_buf, slots, nullptr, page_table, out_buf, scale, rows, 0u, heads, kv_heads, picks, 0u, 0u, splits, kept_param, page_shift, page_mask, flags}; \
    threadgroup LmTxSmem<D, 16u, true> sm; lm_tx_body<D, FMT, 16u, 8u, true, true>(c, entries_off, group_cap, tg, tid, sm); \
}
#define LM_TX_DIM(D) LM_TX_ENTRY(lm_tx_##D##_bf16, D##u, KV_BF16, 16u, 8u, false) \
    LM_TX_ENTRY(lm_tx_##D##_f16, D##u, KV_F16, 16u, 8u, false) LM_TX_ENTRY(lm_tx_##D##_fp8, D##u, KV_FP8, 16u, 8u, false) \
    LM_TX_ENTRY(lm_tx8_##D##_bf16, D##u, KV_BF16, 8u, 4u, true) \
    LM_TX_ENTRY(lm_tx8_##D##_f16, D##u, KV_F16, 8u, 4u, true) LM_TX_ENTRY(lm_tx8_##D##_fp8, D##u, KV_FP8, 8u, 4u, true) \
    LM_S2_ENTRY(lm_s2_##D##_bf16, D##u, KV_BF16) LM_S2_ENTRY(lm_s2_##D##_f16, D##u, KV_F16) \
    LM_S2_ENTRY(lm_s2_##D##_fp8, D##u, KV_FP8)
LM_TX_DIM(64) LM_TX_DIM(128) LM_TX_DIM(192) LM_TX_DIM(256)

// Two-row shared-KV 4-token block union prep.
constant uint LM_PREP_WORDS = 4096u;
constant uint LM_PREP_WIN = 16384u;

struct LmPrepSmem {
    atomic_uint masks[LM_PREP_WORDS];
    uint wcnt[2][8], lslot[2], from[2], to[2], stop[2], n_lslots;
    atomic_uint occ_lo, occ_hi, max_blk;
};

static inline void lm_prep_occ(uint b, uint win_lo, thread uint &mx, thread uint &lo, thread uint &hi) {
    mx = max(mx, b + 1u);
    uint wi = (b - win_lo) >> 14u;
    if (wi < 32u) lo |= (1u << wi);
    else if (wi < 64u) hi |= (1u << (wi - 32u));
}

static inline void lm_prep_one(
    uint c, bool ok, uint w0, uint wb, uint win_lo, bool rec, uint rs,
    threadgroup atomic_uint *masks, thread uint &mx, thread uint &lo, thread uint &hi) {
    if (!ok) return;
    uint b = c >> 2u;
    if (rec) lm_prep_occ(b, win_lo, mx, lo, hi);
    if (b >= w0 && b < w0 + wb) {
        uint rel = b - w0;
        atomic_fetch_or_explicit(&masks[rel >> 2u], (1u << (rs | (c & 3u))) << ((rel & 3u) << 3u), memory_order_relaxed);
    }
}

kernel void lm_prep_r2(
    device const uint *ids [[buffer(0)]], device const uint *slots [[buffer(1)]],
    device const uint *positions [[buffer(2)]], device uint *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &keys [[buffer(5)]],
    constant uint &picks [[buffer(6)]], constant uint &before [[buffer(7)]],
    constant uint &after [[buffer(8)]], constant uint &entries_off [[buffer(9)]],
    constant uint &group_cap [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup LmPrepSmem sm;
    uint group = tg.x, n_groups = (rows + 1u) >> 1u;
    if (group >= n_groups) return;
    uint simd = tid >> 5u, lane = tid & 31u, r_base = group << 1u;
    if (tid == 0u) {
        bool diff = (r_base + 1u < rows) && (slots[r_base + 1u] != slots[r_base]);
        sm.lslot[0] = 0u; sm.lslot[1] = (r_base + 1u < rows) ? (diff ? 1u : 0u) : 2u;
        sm.n_lslots = diff ? 2u : 1u;
    }
    if (tid < 2u) {
        uint r = r_base + tid;
        if (r < rows) {
            uint pos = positions[r], t_end = uint(min(ulong(pos) + ulong(after) + 1ul, ulong(keys)));
            sm.from[tid] = (pos > before) ? (pos - before) : 0u; sm.to[tid] = t_end;
            sm.stop[tid] = mla_find_stop(ids, r, keys, picks, 1u, t_end);
        } else { sm.from[tid] = 0u; sm.to[tid] = 0u; sm.stop[tid] = 0u; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint2 *dst = (device uint2 *)(out + entries_off) + ulong(group) * ulong(group_cap);
    uint out_cnt = 0u, n_ls = sm.n_lslots;
    for (uint ls = 0u; ls < n_ls; ls++) {
        uint win_lo = 0xFFFFFFFFu, win_hi = 0u;
        for (uint ri = 0u; ri < 2u; ri++) if (sm.lslot[ri] == ls && sm.from[ri] < sm.to[ri]) {
            win_lo = min(win_lo, sm.from[ri] >> 2u);
            win_hi = max(win_hi, ((sm.to[ri] - 1u) >> 2u) + 1u);
        }
        if (win_lo >= win_hi) continue;
        bool multi_win = (win_hi - win_lo) > LM_PREP_WIN;
        if (multi_win) {
            if (ls > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { atomic_store_explicit(&sm.occ_lo, 0u, memory_order_relaxed); atomic_store_explicit(&sm.occ_hi, 0u, memory_order_relaxed); atomic_store_explicit(&sm.max_blk, win_lo, memory_order_relaxed); }
        }
        uint win_hi_eff = win_hi, slot_tag = ls << 31u;
        for (uint w0 = win_lo; w0 < win_hi_eff; w0 += LM_PREP_WIN) {
            bool first_win = (w0 == win_lo);
            if (multi_win && !first_win) {
                uint wi = (w0 - win_lo) >> 14u;
                if (wi < 32u && ((atomic_load_explicit(&sm.occ_lo, memory_order_relaxed) >> wi) & 1u) == 0u) continue;
                if (wi >= 32u && wi < 64u && ((atomic_load_explicit(&sm.occ_hi, memory_order_relaxed) >> (wi - 32u)) & 1u) == 0u) continue;
            }
            uint wb = min(win_hi_eff - w0, LM_PREP_WIN), ww = (wb + 3u) >> 2u;
            for (uint i = tid; i < ww; i += LM_THREADS) atomic_store_explicit(&sm.masks[i], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint t_lo = 0u, t_hi = 0u, t_mx = win_lo;
            bool rec = multi_win && first_win;
            for (uint ri = 0u; ri < 2u; ri++) {
                if (sm.lslot[ri] != ls) continue;
                uint fr = sm.from[ri], te = sm.to[ri], st = sm.stop[ri];
                if (fr >= te || st == 0u) continue;
                device const uint *rp = ids + ulong(r_base + ri) * picks;
                uint rs = ri << 2u, p_vec = st & ~3u;
                for (uint p = tid << 2u; p < p_vec; p += LM_THREADS << 2u) {
                    uint c0 = rp[p], c1 = rp[p + 1u], c2 = rp[p + 2u], c3 = rp[p + 3u];
                    bool k0 = (c0 >= fr && c0 < te), k1 = (c1 >= fr && c1 < te);
                    bool k2 = (c2 >= fr && c2 < te), k3 = (c3 >= fr && c3 < te);
                    uint b0 = c0 >> 2u;
                    if (k0 && k1 && k2 && k3 && (c1 >> 2u) == b0 && (c2 >> 2u) == b0 && (c3 >> 2u) == b0) {
                        if (rec) lm_prep_occ(b0, win_lo, t_mx, t_lo, t_hi);
                        if (b0 >= w0 && b0 < w0 + wb) {
                            uint rel = b0 - w0, sub = (1u << (c0 & 3u)) | (1u << (c1 & 3u)) | (1u << (c2 & 3u)) | (1u << (c3 & 3u));
                            atomic_fetch_or_explicit(&sm.masks[rel >> 2u], (sub << rs) << ((rel & 3u) << 3u), memory_order_relaxed);
                        }
                    } else {
                        lm_prep_one(c0, k0, w0, wb, win_lo, rec, rs, sm.masks, t_mx, t_lo, t_hi);
                        lm_prep_one(c1, k1, w0, wb, win_lo, rec, rs, sm.masks, t_mx, t_lo, t_hi);
                        lm_prep_one(c2, k2, w0, wb, win_lo, rec, rs, sm.masks, t_mx, t_lo, t_hi);
                        lm_prep_one(c3, k3, w0, wb, win_lo, rec, rs, sm.masks, t_mx, t_lo, t_hi);
                    }
                }
                if (tid < (st & 3u)) {
                    uint c = rp[p_vec + tid];
                    lm_prep_one(c, c >= fr && c < te, w0, wb, win_lo, rec, rs, sm.masks, t_mx, t_lo, t_hi);
                }
            }
            if (rec) {
                t_lo = simd_or(t_lo); t_hi = simd_or(t_hi); t_mx = simd_max(t_mx);
                if (lane == 0u) {
                    if (t_lo != 0u) atomic_fetch_or_explicit(&sm.occ_lo, t_lo, memory_order_relaxed);
                    if (t_hi != 0u) atomic_fetch_or_explicit(&sm.occ_hi, t_hi, memory_order_relaxed);
                    if (t_mx > win_lo) atomic_fetch_max_explicit(&sm.max_blk, t_mx, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (rec) {
                win_hi_eff = min(win_hi_eff, atomic_load_explicit(&sm.max_blk, memory_order_relaxed));
                if ((atomic_load_explicit(&sm.occ_lo, memory_order_relaxed) & 1u) == 0u) continue;
            }
            uint buf_idx = 0u;
            for (uint b = 0u; b < wb; b += LM_THREADS) {
                uint rel = b + tid;
                uint m = (rel < wb) ? ((atomic_load_explicit(&sm.masks[rel >> 2u], memory_order_relaxed) >> ((rel & 3u) << 3u)) & 0xFFu) : 0u;
                uint hit = (m != 0u) ? 1u : 0u, loff = simd_prefix_exclusive_sum(hit), wsum = simd_sum(hit);
                if (lane == 0u) sm.wcnt[buf_idx][simd] = wsum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint w_off = 0u, blk_tot = 0u;
                #pragma unroll
                for (uint w = 0u; w < 8u; w++) { uint cnt = sm.wcnt[buf_idx][w]; if (w < simd) w_off += cnt; blk_tot += cnt; }
                if (hit != 0u) dst[out_cnt + w_off + loff] = uint2(slot_tag | (w0 + rel), m);
                out_cnt += blk_tot;
                buf_idx ^= 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid == 0u) out[group] = out_cnt;
}
#endif
