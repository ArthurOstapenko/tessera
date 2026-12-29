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
static inline bfloat4 lm_load4_bf16(device const uchar *buf, ulong off) {
    if constexpr (FMT == KV_BF16) return *(device const bfloat4 *)(buf + (off << 1u));
    else return bfloat4(kv_load4_f32<FMT>(buf, off));
}

template <uint FMT>
static inline ulong2 lm_load8_bf16(device const uchar *buf, ulong off) {
    if constexpr (FMT == KV_BF16) return *(device const ulong2 *)(buf + (off << 1u));
    else return ulong2(as_type<ulong>(lm_load4_bf16<FMT>(buf, off)), as_type<ulong>(lm_load4_bf16<FMT>(buf, off + 4ul)));
}

template <uint D, uint FMT, uint LPR, uint VSTEP>
static inline void lm_stage_kv(
    device const uchar *buf, ulong kv_base, bool ok, threadgroup bfloat *kv_s, uint kr, uint kt) {
    #pragma unroll
    for (uint s = 0u; s < VSTEP; s++) {
        uint q8 = kt + s * LPR;
        *(threadgroup ulong2 *)(kv_s + kr * (D + 8u) + q8 * 8u) = ok ? lm_load8_bf16<FMT>(buf, kv_base + q8 * 8u) : ulong2(0ul);
    }
}

static inline void lm_soft_row(
    float score, bool ok, uint sh, uint lane, float lg_f, threadgroup float *m_s,
    threadgroup float *l_s, threadgroup float *corr_s, threadgroup bfloat *p_s,
    threadgroup atomic_uint *any_corr) {
    float tmax = simd_max(score), old_m = m_s[sh], old_l = l_s[sh];
    float next_m = max(old_m, tmax), safe = (next_m == -INFINITY) ? 0.0f : next_m;
    float corr = (old_l > 0.0f) ? exp2(old_m - safe) : 0.0f;
    bfloat pb = bfloat(ok ? exp2(score - safe - lg_f) : 0.0f);
    float psum = simd_sum(float(pb));
    p_s[sh * LM_TX_BK + lane] = pb;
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

template <typename CoOp>
static inline void lm_tx_write(
    thread const CoOp &o, uint col0, thread const LmCtx &c, threadgroup const float *l_s,
    uint row, uint h0, uint nh, uint split, uint out_fmt, uint d_width) {
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (!o.is_valid_element(i)) continue;
        auto at = o.get_multidimensional_index(i);
        uint col = col0 + uint(at[0]), h = uint(at[1]);
        if (h >= nh) continue;
        ulong list = ulong(row) * c.heads + h0 + h;
        if (c.splits == 1u) {
            float inv = (l_s[h] > 0.0f) ? (1.0f / l_s[h]) : 0.0f;
            kv_store1(c.out_buf, list * d_width + col, o[i] * inv, out_fmt);
        } else {
            ((device float *)c.out_buf)[(list * c.splits + split) * ulong(d_width + 2u) + 2ull + col] = o[i];
        }
    }
}

// Metal 4 matmul2d listed attention of one row.
template <uint D, uint FMT, uint GH, uint SGS, bool STAGE_Q>
static inline void lm_tx_body(
    thread const LmCtx &c, uint3 tg, uint tid, threadgroup LmTxSmem<D, GH, STAGE_Q> &sm) {
    constexpr uint NTH = SGS * 32u, STRIDE = D + 8u, VD = (D == 128u || D == 256u) ? 128u : 64u, NC = D / VD;
    constexpr uint LPR = NTH / LM_TX_BK, VSTEP = (D / 8u) / LPR, Q4 = D / 4u;
    uint kept_mode = c.flags & 3u, from_list = (c.flags >> 2u) & 1u;
    uint q_fmt = (c.flags >> 4u) & 3u, out_fmt = (c.flags >> 6u) & 3u;
    uint group = c.heads / c.kv_heads, hgroups = (group + GH - 1u) / GH, split = tg.y;
    uint row = tg.x / (c.kv_heads * hgroups), rest = tg.x - row * (c.kv_heads * hgroups);
    uint kvh = rest / hgroups, hg = rest % hgroups;
    if (row >= c.rows || split >= c.splits) return;
    uint h0 = kvh * group + hg * GH, nh = min(GH, group - hg * GH), slot = c.slots[row], pos = c.positions[row];
    uint from = (pos > c.before) ? (pos - c.before) : 0u;
    uint to = uint(min(ulong(pos) + ulong(c.after) + 1ul, ulong(c.keys)));
    uint start = (from_list == 0u) ? from : 0u;
    if (tid == 0u) sm.stop_s = mla_find_stop(c.ids, row, c.keys, c.picks, from_list, to);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint stop = sm.stop_s, total = (stop > start) ? (stop - start) : 0u;
    uint tiles = (total + LM_TX_BK - 1u) / LM_TX_BK, per = (tiles + c.splits - 1u) / c.splits;
    ulong span = ulong(per) * LM_TX_BK;
    uint p_begin = uint(min(ulong(start) + ulong(split) * span, ulong(stop)));
    uint p_end = uint(min(ulong(p_begin) + span, ulong(stop)));
    if (p_begin >= p_end) {
        mla_store_empty<NTH>(c.out_buf, c.q_buf, 0u, 0u, out_fmt, row, c.heads, h0, nh, D, split, c.splits, tid);
        return;
    }
    if (tid < GH) { sm.m_s[tid] = -INFINITY; sm.l_s[tid] = 0.0f; }
    ulong q_off = (ulong(row) * c.heads + h0) * D;
    if constexpr (STAGE_Q) {
        for (uint idx = tid; idx < GH * Q4; idx += NTH) {
            uint sh = idx / Q4, d = (idx - sh * Q4) * 4u;
            *(threadgroup bfloat4 *)(sm.q_s + sh * STRIDE + d) = (sh < nh)
                ? bfloat4(kv_load4_plain(c.q_buf, q_off + sh * D + d, q_fmt)) : bfloat4(0.0bf);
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

    LmTgB tk(sm.kv_s, dextents<int32_t, 2>(int(D), int(LM_TX_BK)), array<int32_t, 2>({1, int(STRIDE)}));
    LmTgF ts(sm.s_s, dextents<int32_t, 2>(int(LM_TX_BK), int(STAGE_Q ? GH : nh)), array<int32_t, 2>({1, int(LM_TX_BK)}));
    LmTgB tp(sm.p_s, dextents<int32_t, 2>(int(LM_TX_BK), int(GH)), array<int32_t, 2>({1, int(LM_TX_BK)}));
    uint kr = tid / LPR, kt = tid - kr * LPR, simd = tid >> 5u, lane = tid & 31u;
    float qscale = c.scale * MLA_LOG2E, lg_f = float(32u - clz(max(c.picks, 1u) - 1u));

    for (uint p0 = p_begin; p0 < p_end; p0 += LM_TX_BK) {
        if (tid == 0u) atomic_store_explicit(&sm.any_corr, 0u, memory_order_relaxed);
        uint j_id = mla_pick_id(c.ids, row, c.picks, from_list, from, to, p0 + kr, p_end);
        bool ok = (j_id != 0xFFFFFFFFu);
        ulong kv_base = 0ul;
        if (kt == 0u) sm.valid_s[kr] = ok ? 1u : 0u;
        if (ok) {
            uint kv_row = kv_kept_row(slot, j_id, kept_mode, c.kept_param, c.page_shift, c.page_mask, c.page_table);
            kv_base = (ulong(kv_row) * c.kv_heads + kvh) * D;
        }
        lm_stage_kv<D, FMT, LPR, VSTEP>(c.k_buf, kv_base, ok, sm.kv_s, kr, kt);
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
        lm_stage_kv<D, FMT, LPR, VSTEP>(c.v_buf, kv_base, ok, sm.kv_s, kr, kt);
        for (uint sh = simd; sh < GH; sh += SGS) {
            bool rok = (sh < nh) && (sm.valid_s[lane] != 0u);
            lm_soft_row(rok ? (sm.s_s[sh * LM_TX_BK + lane] * qscale) : -INFINITY, rok, sh, lane, lg_f, sm.m_s, sm.l_s, sm.corr_s, sm.p_s, &sm.any_corr);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p0 > p_begin && atomic_load_explicit(&sm.any_corr, memory_order_relaxed) != 0u) lm_tx_rescale<NC>(sm.corr_s, o0, o1, o2);
        lm_tx_pv<D, NC, VD>(pv_op, tp, sm.kv_s, o0, o1, o2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    lm_tx_write(o0, 0u, c, sm.l_s, row, h0, nh, split, out_fmt, D);
    if constexpr (NC >= 2u) lm_tx_write(o1, VD, c, sm.l_s, row, h0, nh, split, out_fmt, D);
    if constexpr (NC >= 3u) lm_tx_write(o2, 2u * VD, c, sm.l_s, row, h0, nh, split, out_fmt, D);
    if (c.splits > 1u && tid < nh) {
        ulong ob = ((ulong(row) * c.heads + h0 + tid) * c.splits + split) * ulong(D + 2u);
        ((device float *)c.out_buf)[ob] = sm.m_s[tid]; ((device float *)c.out_buf)[ob + 1u] = sm.l_s[tid];
    }
}
template <uint D>
struct LmShareSmem {
    alignas(16) bfloat p_s[32u * (D / 2u + 8u)];
    float4 m_s[D / 8u], l_s[D / 8u];
    uint4 kv_s[D / 8u];
};

struct LmShare {
    device const uint *prep;
    device const uchar *k_buf, *v_buf;
    device uchar *out_buf;
    float scale;
    uint rows, heads, kv_heads, picks, splits, group_cap, out_fmt;
};

// First element of a run of four in a tile.
static inline constexpr uint16_t lm_run(uint16_t j, uint16_t e) { return ((j >> 1) * 4 + e * 2 + (j & 1)) * 4; }

// Tests that tiles lie as the shared kernel assumes.
template <typename K, typename V, typename S, typename O>
static inline bool lm_tiles_known(thread const K &kb, thread const V &vb, thread const S &s, thread const O &o, uint x0, uint h) {
    bool ok = true;
    for (uint16_t i = 0; i < 32; i++) {
        uint16_t j = i >> 3, e = (i >> 2) & 1, n = i & 3, at = lm_run(j, e) + n, kt = (e * 4 + j) * 4 + n;
        int x = int(x0 + e * 16u + n), y = int(h + j * 8u);
        auto a = kb.get_multidimensional_index(kt), b = vb.get_multidimensional_index(at);
        auto f = s.get_multidimensional_index(at), g = o.get_multidimensional_index(at);
        ok = ok && a[0] == x && a[1] == y && b[0] == x && b[1] == y && f[0] == x && f[1] == y && g[0] == x && g[1] == y;
    }
    return simd_all(ok);
}

// Scalar attention of one list a lane, for odd cases.
template <uint D, uint FMT>
static inline void lm_share_slow(
    thread const LmShare &c, device const uint2 *entries, device const bfloat *q, uint blks, uint2 span,
    uint kvh, uint r, uint split, uint tid, float qscale, float lg_f) {
    uint simd = tid >> 5u, lane = tid & 31u, nh = c.heads / c.kv_heads;
    float m = -INFINITY, l = 0.0f;
    float4 acc[16] = {};
    for (uint i = span.x * 4u; i < min(span.y, blks) * 4u; i++) {
        uint2 e = entries[i >> 2u];
        if (((e.y >> ((lane >> 3u) * 4u + (i & 3u))) & 1u) == 0u) continue;
        ulong at = (ulong(e.x + (i & 3u)) * c.kv_heads + kvh) * D;
        float s = 0.0f;
        for (uint d = 0u; d < D; d += 4u)
            s += dot(float4(*(device const bfloat4 *)(q + lane * D + d)), float4(lm_load4_bf16<FMT>(c.k_buf, at + d)));
        s *= qscale;
        float next = max(m, s), safe = next == -INFINITY ? 0.0f : next;
        float corr = l > 0.0f ? exp2(m - safe) : 0.0f, p = exp2(s - safe - lg_f);
        m = next; l = l * corr + p;
        for (uint x = 0u; x < 16u; x++) acc[x] = acc[x] * corr + p * float4(lm_load4_bf16<FMT>(c.v_buf, at + simd * 64u + x * 4u));
    }
    uint row = r + (lane >> 3u), h = lane & 7u;
    if (row >= c.rows || h >= nh) return;
    bool whole = c.splits == 1u;
    ulong list = ulong(row) * c.heads + kvh * nh + h, at = whole ? list * D : (list * c.splits + split) * (D + 2u) + 2ul;
    if (!whole && simd == 0u) *(device packed_float2 *)((device float *)c.out_buf + (at - 2ul)) = float2(m, l);
    float f = !whole ? 1.0f : l > 0.0f ? 1.0f / l : 0.0f;
    for (uint x = 0u; x < 16u; x++) mla_store4(c.out_buf, at + simd * 64u + x * 4u, acc[x] * f, whole ? c.out_fmt : uint(KV_F32));
}

// Four rows share K/V. Each SIMD group scores 32 keys.
template <uint D, uint FMT>
static inline void lm_share_body(thread const LmShare &c, uint3 tg, uint tid, threadgroup LmShareSmem<D> &sm) {
    constexpr uint SGS = D / 64u, NTH = SGS * 32u, PS = NTH + 8u, NB = SGS * 8u;
    constexpr ulong EB = FMT == KV_FP8 ? 1ul : 2ul;
    uint n_groups = max((c.rows + 3u) >> 2u, 1u), kvh = tg.x / n_groups, split = tg.y;
    if (kvh >= c.kv_heads || split >= c.splits || c.rows == 0u) return;
    uint grp = (n_groups - 1u) - (tg.x - kvh * n_groups), row = grp << 2u, nh = c.heads / c.kv_heads, h0 = kvh * nh;
    uint blks = c.prep[grp], rounds = (blks + NB - 1u) / NB, per = (rounds + c.splits - 1u) / c.splits;
    uint r_begin = min(split * per, rounds), r_end = min(r_begin + per, rounds);
    if (r_begin >= r_end) {
        for (uint r = row; r < min(row + 4u, c.rows); r++)
            mla_store_empty<NTH>(c.out_buf, c.k_buf, 0u, 0u, c.out_fmt, r, c.heads, h0, nh, D, split, c.splits, tid);
        return;
    }
    device const uint2 *entries = (device const uint2 *)(c.prep + ((n_groups + 1u) & ~1u));
    device bfloat *q = (device bfloat *)(entries + ulong(n_groups) * c.group_cap) + (ulong(kvh) * n_groups + grp) * (32u * D);
    entries += ulong(grp) * c.group_cap;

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
    #pragma unroll
    for (uint16_t i = 0; i < 32; i++) { o0[i] = 0.0f; o1[i] = 0.0f; }

    uint simd = tid >> 5u, lane = tid & 31u;
    uint h = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u), x0 = ((lane & 1u) << 2u) | (lane & 8u);
    float qscale = c.scale * MLA_LOG2E, lg_f = float(32u - clz(max(c.picks, 1u) - 1u));
    float4 m = -INFINITY, l = 0.0f;
    bool odd = !lm_tiles_known(kb, vb, qk_op.template get_destination_cooperative_tensor<DevT, decltype(kb), float>(), o0, x0, h);
    for (uint r = odd ? r_end : r_begin; r < r_end; r++) {
        uint b0 = (r * SGS + simd) * 8u, blk = 0u;
        uint4 hit = 0u;
        if (lane < 8u && b0 + lane < blks) {
            uint2 e = entries[b0 + lane];
            blk = e.x; hit = ((uint4(e.y) >> uint4(0u, 4u, 8u, 12u)) & 0xFu) << (lane << 2u);
        }
        hit = simd_or(hit);
        uint any_hit = hit.x | hit.y | hit.z | hit.w;
        ushort b = ushort(h >> 2u);
        // Keys no row picked read their block's first row.
        uint4 kv = uint4(simd_shuffle(blk, b), simd_shuffle(blk, ushort(b + 2u)), simd_shuffle(blk, ushort(b + 4u)), simd_shuffle(blk, ushort(b + 6u)));
        kv += select(uint4(0u), uint4(h & 3u), ((uint4(any_hit >> h) >> uint4(0u, 8u, 16u, 24u)) & 1u) != 0u);
        auto qk = qk_op.template get_destination_cooperative_tensor<DevT, decltype(kb), float>();
        if (any_hit != 0u) {
            #pragma unroll
            for (uint16_t i = 0; i < 32; i++) qk[i] = 0.0f;
            device const uchar *kp[4];
            #pragma unroll
            for (uint16_t j = 0; j < 4; j++) kp[j] = c.k_buf + ((ulong(kv[j]) * c.kv_heads + kvh) * D + x0) * EB;
            #pragma unroll
            for (uint d = 0u; d < D; d += 32u) {
                #pragma unroll
                for (uint16_t i = 0; i < 32; i += 4) {
                    bfloat4 w = lm_load4_bf16<FMT>(kp[(i >> 2) & 3], d + (i & 16));
                    kb[i] = w.x; kb[i + 1] = w.y; kb[i + 2] = w.z; kb[i + 3] = w.w;
                }
                DevT tq(q + d, ET(), array<int32_t, 2>({1, int(D)}));
                qk_op.run(tq, kb, qk);
            }
        }
        float4 s[4][2], tmax = -INFINITY;
        #pragma unroll
        for (uint16_t j = 0; j < 4; j++) {
            #pragma unroll
            for (uint16_t i = 0; i < 8; i++) {
                bool ok = ((hit[j] >> (x0 + (i & 4) * 4 + (i & 3))) & 1u) != 0u;
                float v = ok ? qk[lm_run(j, i >> 2) + (i & 3)] * qscale : -INFINITY;
                s[j][i >> 2][i & 3] = v; tmax[j] = max(tmax[j], v);
            }
        }
        tmax = max(tmax, simd_shuffle_xor(tmax, 1));
        tmax = max(tmax, simd_shuffle_xor(tmax, 8));
        if ((lane & 9u) == 0u) sm.m_s[simd * 8u + h] = tmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Other SIMD groups read kv_s until the barrier above.
        if ((lane & 9u) == 0u) sm.kv_s[simd * 8u + h] = kv;
        float4 next = m, psum = 0.0f;
        #pragma unroll
        for (uint t = 0u; t < SGS; t++) next = max(next, sm.m_s[t * 8u + h]);
        float4 safe = select(next, float4(0.0f), next == -INFINITY), corr = select(float4(0.0f), exp2(m - safe), l > 0.0f);
        m = next;
        #pragma unroll
        for (uint16_t i = 0; i < 8; i++) {
            bfloat4 w = bfloat4(exp2(s[i >> 1][i & 1] - safe[i >> 1] - lg_f));
            // The sum takes the rounded weights, as the multiply does.
            float4 p = float4(w);
            psum[i >> 1] += p.x + p.y + p.z + p.w;
            *(threadgroup bfloat4 *)(sm.p_s + ((i >> 1) * 8u + h) * PS + simd * 32u + x0 + (i & 1) * 16u) = w;
        }
        psum += simd_shuffle_xor(psum, 1);
        psum += simd_shuffle_xor(psum, 8);
        if ((lane & 9u) == 0u) sm.l_s[simd * 8u + h] = psum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        l *= corr;
        #pragma unroll
        for (uint t = 0u; t < SGS; t++) l += sm.l_s[t * 8u + h];
        if (any(corr != 1.0f)) {
            #pragma unroll
            for (uint16_t i = 0; i < 32; i++) { float f = corr[(i >> 4) * 2 + ((i >> 2) & 1)]; o0[i] *= f; o1[i] *= f; }
        }
        uint tiles = min(SGS, (blks - r * NB + 7u) >> 3u);
        #pragma unroll
        for (uint x = 0u; x < 64u; x += 32u) for (uint t = 0u; t < tiles; t++) {
            uint4 vr = sm.kv_s[t * 8u + h];
            device const uchar *vp[4];
            #pragma unroll
            for (uint16_t j = 0; j < 4; j++) vp[j] = c.v_buf + ((ulong(vr[j]) * c.kv_heads + kvh) * D + simd * 64u + x0) * EB;
            #pragma unroll
            for (uint16_t i = 0; i < 32; i += 4) {
                bfloat4 w = lm_load4_bf16<FMT>(vp[(i >> 4) * 2 + ((i >> 2) & 1)], x + (i & 8) * 2);
                vb[i] = w.x; vb[i + 1] = w.y; vb[i + 2] = w.z; vb[i + 3] = w.w;
            }
            TgT tp(sm.p_s + t * 32u, ET(), array<int32_t, 2>({1, int(PS)}));
            if (x == 0u) pv_op.run(tp, vb, o0); else pv_op.run(tp, vb, o1);
        }
    }

    #pragma unroll
    for (uint16_t i = 0; i < 32; i++) odd = odd || !isfinite(o0[i]) || !isfinite(o1[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    odd = simd_any(odd);
    if (lane == 0u) sm.m_s[simd].x = float(odd);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0u; t < SGS; t++) odd = odd || sm.m_s[t].x != 0.0f;
    if (odd) {
        lm_share_slow<D, FMT>(c, entries, q, blks, uint2(r_begin, r_end) * NB, kvh, row, split, tid, qscale, lg_f);
        return;
    }
    bool whole = c.splits == 1u;
    float4 inv = whole ? select(float4(0.0f), 1.0f / l, l > 0.0f) : float4(1.0f);
    #pragma unroll
    for (uint16_t j = 0; j < 4; j++) {
        if (row + j >= c.rows || h >= nh) continue;
        ulong list = ulong(row + j) * c.heads + h0 + h, at = whole ? list * D : (list * c.splits + split) * (D + 2u) + 2ul;
        if (!whole && simd == 0u && (lane & 9u) == 0u) *(device packed_float2 *)((device float *)c.out_buf + (at - 2ul)) = float2(m[j], l[j]);
        #pragma unroll
        for (uint16_t e = 0; e < 4; e++) {
            uint16_t i = lm_run(j, e & 1);
            float4 v = e < 2 ? float4(o0[i], o0[i + 1], o0[i + 2], o0[i + 3]) : float4(o1[i], o1[i + 1], o1[i + 2], o1[i + 3]);
            mla_store4(c.out_buf, at + simd * 64u + x0 + e * 16u, v * inv[j], whole ? c.out_fmt : uint(KV_F32));
        }
    }
}

#define LM_TX_ENTRY(NAME, D, FMT, GH, SGS, STAGE_Q) kernel void NAME(LM_ARGS) { \
    LM_CTX_INIT; threadgroup LmTxSmem<D, GH, STAGE_Q> sm; lm_tx_body<D, FMT, GH, SGS, STAGE_Q>(c, tg, tid, sm); }
#define LM_S2_ENTRY(NAME, D, FMT) kernel void NAME( \
    device const uint *prep [[buffer(0)]], device const uchar *k_buf [[buffer(1)]], \
    device const uchar *v_buf [[buffer(2)]], device uchar *out_buf [[buffer(3)]], \
    constant float &scale [[buffer(4)]], constant uint &rows [[buffer(5)]], constant uint &heads [[buffer(6)]], \
    constant uint &kv_heads [[buffer(7)]], constant uint &picks [[buffer(8)]], constant uint &splits [[buffer(9)]], \
    constant uint &group_cap [[buffer(10)]], constant uint &out_fmt [[buffer(11)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    LmShare c = {prep, k_buf, v_buf, out_buf, scale, rows, heads, kv_heads, picks, splits, group_cap, out_fmt}; \
    threadgroup LmShareSmem<D> sm; lm_share_body<D, FMT>(c, tg, tid, sm); }
#define LM_TX_DIM(D) LM_TX_ENTRY(lm_tx_##D##_bf16, D##u, KV_BF16, 16u, 8u, false) \
    LM_TX_ENTRY(lm_tx_##D##_f16, D##u, KV_F16, 16u, 8u, false) LM_TX_ENTRY(lm_tx_##D##_fp8, D##u, KV_FP8, 16u, 8u, false) \
    LM_TX_ENTRY(lm_tx8_##D##_bf16, D##u, KV_BF16, 8u, 4u, true) \
    LM_TX_ENTRY(lm_tx8_##D##_f16, D##u, KV_F16, 8u, 4u, true) LM_TX_ENTRY(lm_tx8_##D##_fp8, D##u, KV_FP8, 8u, 4u, true) \
    LM_S2_ENTRY(lm_s2_##D##_bf16, D##u, KV_BF16) LM_S2_ENTRY(lm_s2_##D##_f16, D##u, KV_F16) \
    LM_S2_ENTRY(lm_s2_##D##_fp8, D##u, KV_FP8)
LM_TX_DIM(64) LM_TX_DIM(128) LM_TX_DIM(192) LM_TX_DIM(256)

constant uint LM_PREP_WORDS = 4096u;

struct LmPrepSmem {
    atomic_uint masks[LM_PREP_WORDS];
    uint slot[4], from[4], to[4], cnt[8];
};

// For four rows: unions their blocks, or rounds their Q.
kernel void lm_prep(
    device const uint *ids [[buffer(0)]], device const uint *slots [[buffer(1)]],
    device const uint *positions [[buffer(2)]], device const uchar *q_buf [[buffer(3)]],
    device const uint *page_table [[buffer(4)]], device uint *out [[buffer(5)]],
    constant uint &rows [[buffer(6)]], constant uint &keys [[buffer(7)]], constant uint &heads [[buffer(8)]],
    constant uint &kv_heads [[buffer(9)]], constant uint &picks [[buffer(10)]], constant uint &before [[buffer(11)]],
    constant uint &after [[buffer(12)]], constant uint &width [[buffer(13)]], constant uint &group_cap [[buffer(14)]],
    constant uint &kept_param [[buffer(15)]], constant uint &page_shift [[buffer(16)]],
    constant uint &page_mask [[buffer(17)]], constant uint &flags [[buffer(18)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup LmPrepSmem sm;
    uint group = tg.x, n_groups = (rows + 3u) >> 2u, r_base = group << 2u, simd = tid >> 5u, lane = tid & 31u;
    if (group >= n_groups) return;
    device uint2 *dst = (device uint2 *)(out + ((n_groups + 1u) & ~1u));
    if (tg.y != 0u) {
        device bfloat *q_out = (device bfloat *)(dst + ulong(n_groups) * group_cap);
        uint nh = heads / kv_heads, q4s = width >> 2u;
        for (uint i = tid; i < kv_heads * 32u * q4s; i += LM_THREADS) {
            uint list = i / q4s, d = (i - list * q4s) << 2u, kvh = list >> 5u, sh = list & 31u, r = r_base + (sh >> 3u);
            bool live = r < rows && (sh & 7u) < nh;
            *(device bfloat4 *)(q_out + ((ulong(kvh) * n_groups + group) * 32u + sh) * width + d) = live
                ? bfloat4(kv_load4_plain(q_buf, (ulong(r) * heads + kvh * nh + (sh & 7u)) * width + d, (flags >> 4u) & 3u)) : bfloat4(0.0bf);
        }
        return;
    }
    dst += ulong(group) * group_cap;
    if (tid < 4u) {
        uint r = r_base + tid, pos = r < rows ? positions[r] : 0u;
        sm.slot[tid] = r < rows ? slots[r] : 0u;
        sm.from[tid] = (pos > before) ? (pos - before) : 0u;
        sm.to[tid] = r < rows ? uint(min(ulong(pos) + ulong(after) + 1ul, ulong(keys))) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Windows of distinct slots line up end to end.
    uint base[4], lo[4], hi[4], end = 0u, total = 0u, quads = (picks + 3u) >> 2u;
    for (uint r = 0u; r < 4u; r++) {
        lo[r] = 0xFFFFFFFFu; hi[r] = 0u; base[r] = end;
        bool first = sm.from[r] < sm.to[r];
        for (uint s = 0u; s < 4u; s++) {
            if (sm.slot[s] != sm.slot[r] || sm.from[s] >= sm.to[s]) continue;
            lo[r] = min(lo[r], sm.from[s] >> 2u); hi[r] = max(hi[r], (sm.to[s] + 3u) >> 2u);
            if (s < r) { first = false; base[r] = base[s]; }
        }
        if (first) end += hi[r] - lo[r]; else hi[r] = lo[r];
    }
    for (uint w0 = 0u; w0 < end; w0 += 2u * LM_PREP_WORDS) {
        uint wb = min(end - w0, 2u * LM_PREP_WORDS), words = (wb + 1u) >> 1u;
        for (uint i = tid; i < words; i += LM_THREADS) atomic_store_explicit(&sm.masks[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 4u * quads; i += LM_THREADS) {
            uint ri = i / quads, p = (i - ri * quads) << 2u, from = sm.from[ri], to = sm.to[ri];
            if (from >= to) continue;
            device const uint *rp = ids + ulong(r_base + ri) * picks;
            uint4 at = min(p + uint4(0u, 1u, 2u, 3u), picks - 1u), id = uint4(rp[at.x], rp[at.y], rp[at.z], rp[at.w]);
            uint4 bits = select(uint4(0u), uint4(1u) << (id & 3u), id >= from && id < to);
            // One atomic marks all picks of a block.
            for (uint k = 0u; k < 4u; k++) {
                bool4 same = (id >> 2u) == (id[k] >> 2u);
                uint4 hit = select(uint4(0u), bits, same);
                uint m = hit.x | hit.y | hit.z | hit.w, v = (id[k] >> 2u) - lo[ri] + base[ri] - w0;
                bits = select(bits, uint4(0u), same);
                if (m != 0u && v < wb) atomic_fetch_or_explicit(&sm.masks[v >> 1u], m << (ri * 4u + (v & 1u) * 16u), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint per = (words + 7u) >> 3u, w_lo = min(per * simd, words), w_hi = min(w_lo + per, words), n = 0u, at = total;
        for (uint i = w_lo + lane; i < w_hi; i += 32u) {
            uint m = atomic_load_explicit(&sm.masks[i], memory_order_relaxed);
            n += uint((m & 0xFFFFu) != 0u) + uint((m >> 16u) != 0u);
        }
        n = simd_sum(n);
        if (lane == 0u) sm.cnt[simd] = n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0u; g < 8u; g++) { at += (g < simd) ? sm.cnt[g] : 0u; total += sm.cnt[g]; }
        for (uint w = w_lo; w < w_hi; w += 32u) {
            uint i = w + lane, m = i < w_hi ? atomic_load_explicit(&sm.masks[i], memory_order_relaxed) : 0u;
            uint2 half_m = uint2(m & 0xFFFFu, m >> 16u), one = uint2(half_m != 0u);
            uint off = at + simd_prefix_exclusive_sum(one.x + one.y);
            at += simd_sum(one.x + one.y);
            for (uint b = 0u; b < 2u; b++) if (one[b] != 0u) {
                uint v = w0 + i * 2u + b, r = 0u;
                while (v - base[r] >= hi[r] - lo[r]) r++;
                dst[off + b * one.x] = uint2(kv_kept_row(sm.slot[r], (v - base[r] + lo[r]) << 2u, flags & 3u, kept_param, page_shift, page_mask, page_table), half_m[b]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out[group] = total;
}
#endif
