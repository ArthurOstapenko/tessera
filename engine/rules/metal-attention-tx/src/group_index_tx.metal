// Metal 4 single-simdgroup register-resident compressed group indexer scorer.
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;
using GiTgB32 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>;

constant uint GI_TX_BQ = 16u;
constant uint GI_TX_BK = 32u;
constant uint GI_TX_K_STRIDE = 128u;
constant uint GI_TX_THREADS = 256u;

struct GiTxHdr {
    uint n_groups;
    uint max_comp;
    uint q_comp[GI_TX_BQ];
    uint grp_slot[GI_TX_BQ];
    uint grp_mask[GI_TX_BQ];
    uint grp_comp[GI_TX_BQ];
};

struct GiTxSmem {
    alignas(16) bfloat k_s[GI_TX_BK * GI_TX_K_STRIDE];
    GiTxHdr h;
    uint odd_s;
};

static inline constexpr uint16_t gi_sg_run(uint16_t j, uint16_t e) {
    return ((j >> 1) * 4 + e * 2 + (j & 1)) * 4;
}

template <typename S>
static inline bool gi_tx_tile_known(thread const S &s, uint x0, uint h) {
    bool ok = true;
    for (uint16_t i = 0; i < 32; i++) {
        uint16_t j = i >> 3, e = (i >> 2) & 1, n = i & 3;
        uint16_t at = gi_sg_run(j, e) + n;
        auto idx = s.get_multidimensional_index(at);
        ok = ok && idx[0] == int(x0 + e * 16u + n) && idx[1] == int(h + j * 8u);
    }
    return simd_all(ok);
}

static inline ulong2 gi_tx_load8_bf16(device const uchar *buf, ulong off, uint fmt) {
    if (fmt == KV_BF16) return *(device const ulong2 *)(buf + (off << 1u));
    if (fmt == KV_F16) {
        half4 h0 = *(device const half4 *)(buf + (off << 1u));
        half4 h1 = *(device const half4 *)(buf + ((off + 4ul) << 1u));
        return ulong2(as_type<ulong>(bfloat4(float4(h0))), as_type<ulong>(bfloat4(float4(h1))));
    }
    float4 f0 = float4(kv_fp8_h4(*(device const uchar4 *)(buf + off)));
    float4 f1 = float4(kv_fp8_h4(*(device const uchar4 *)(buf + off + 4ul)));
    return ulong2(as_type<ulong>(bfloat4(f0)), as_type<ulong>(bfloat4(f1)));
}

static inline void gi_tx_load_k(
    device const uchar *grp, threadgroup bfloat *dst, uint slot, uint ratio, uint kept_mode,
    uint kept_param, uint page_shift, uint page_mask, device const uint *page_table,
    uint j0, uint j_lim, uint tid, uint g_fmt) {
    uint row_w = 128u / ratio;
    uint kr = tid >> 3u;
    uint kt = tid & 7u;
    uint g = j0 + kr;
    threadgroup bfloat *rd = dst + kr * GI_TX_K_STRIDE;
    ulong2 v0 = ulong2(0ul);
    ulong2 v1 = ulong2(0ul);
    if (g < j_lim) {
        uint row = kv_kept_row(slot, g * ratio, kept_mode, kept_param, page_shift, page_mask, page_table);
        ulong base = ulong(row) * ulong(row_w);
        v0 = gi_tx_load8_bf16(grp, base + ulong(kt) * 8ul, g_fmt);
        v1 = gi_tx_load8_bf16(grp, base + ulong(kt + 8u) * 8ul, g_fmt);
    }
    *(threadgroup ulong2 *)(rd + kt * 8u) = v0;
    *(threadgroup ulong2 *)(rd + (kt + 8u) * 8u) = v1;
}

static inline void gi_tx_init_hdr(
    device const uint *slots, device const uint *positions,
    GiBatchCfg c, uint r0, uint nr, uint j_begin, threadgroup GiTxHdr &hdr) {
    uint ng = 0u;
    uint max_comp = 0u;
    for (uint i = 0u; i < nr; i++) {
        uint m = c.m0 + r0 + i;
        uint cg = min(positions[m] / c.ratio, c.max_groups);
        uint comp = (cg >= c.group_topk) ? cg : 0u;
        hdr.q_comp[i] = comp;
        if (comp <= j_begin) continue;
        max_comp = max(max_comp, comp);
        uint slot = slots[m];
        uint g = 0u;
        for (; g < ng && hdr.grp_slot[g] != slot; g++) {}
        if (g == ng) {
            hdr.grp_slot[ng] = slot;
            hdr.grp_mask[ng] = 1u << i;
            hdr.grp_comp[ng++] = comp;
        } else {
            hdr.grp_mask[g] |= 1u << i;
            hdr.grp_comp[g] = max(hdr.grp_comp[g], comp);
        }
    }
    hdr.n_groups = ng;
    hdr.max_comp = max_comp;
}

static inline void gi_tx_reduce_and_store(
    float4 acc0, float4 acc1, device float *scores, uint max_groups,
    uint row_out, uint j0, uint qlim, uint x0, uint h) {
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc0 += simd_shuffle_xor(acc0, 4u);
    acc0 += simd_shuffle_xor(acc0, 16u);
    acc1 += simd_shuffle_xor(acc1, 2u);
    acc1 += simd_shuffle_xor(acc1, 4u);
    acc1 += simd_shuffle_xor(acc1, 16u);
    if (h == 0u) {
        ulong row_base = ulong(row_out) * max_groups + j0;
        if (j0 + 32u <= qlim && (max_groups & 3u) == 0u) {
            *(device float4 *)(scores + row_base + x0) = acc0;
            *(device float4 *)(scores + row_base + x0 + 16u) = acc1;
        } else {
            #pragma unroll
            for (uint n = 0u; n < 4u; n++) {
                if (j0 + x0 + n < qlim) scores[row_base + x0 + n] = acc0[n];
                if (j0 + x0 + 16u + n < qlim) scores[row_base + x0 + 16u + n] = acc1[n];
            }
        }
    }
}

template <typename QType, typename Op>
static inline void gi_tx_accum32(
    thread Op &op, device const QType *qp, GiTgB32 tk,
    float4 w_reg, thread float4 &acc0, thread float4 &acc1) {
    using QT = tensor<device QType, extents<int32_t, 128, 32>, tensor_inline>;
    QT tq((device QType *)qp, extents<int32_t, 128, 32>(), array<int32_t, 2>({1, 128}));
    auto s = op.template get_destination_cooperative_tensor<QT, GiTgB32, float>();
    op.run(tq, tk, s);
    #pragma unroll
    for (uint16_t j = 0; j < 4; j++) {
        uint16_t a0 = gi_sg_run(j, 0), a1 = gi_sg_run(j, 1);
        float wj = w_reg[j];
        acc0 = fma(max(float4(s[a0], s[a0 + 1], s[a0 + 2], s[a0 + 3]), 0.0f), float4(wj), acc0);
        acc1 = fma(max(float4(s[a1], s[a1 + 1], s[a1 + 2], s[a1 + 3]), 0.0f), float4(wj), acc1);
    }
}

template <typename QType, typename Op>
static inline void gi_tx_run_h16(
    thread Op &op, device const QType *qp, GiTgB32 tk, bool two_rows,
    float4 w_reg, thread float4 &a0, thread float4 &a1, thread float4 &b0, thread float4 &b1) {
    using QT = tensor<device QType, extents<int32_t, 128, 32>, tensor_inline>;
    using DQT = tensor<device QType, dextents<int32_t, 2>, tensor_inline>;
    auto s = op.template get_destination_cooperative_tensor<QT, GiTgB32, float>();
    if (two_rows) {
        QT tq((device QType *)qp, extents<int32_t, 128, 32>(), array<int32_t, 2>({1, 128}));
        op.run(tq, tk, s);
    } else {
        DQT tq((device QType *)qp, dextents<int32_t, 2>(128, 16), array<int32_t, 2>({1, 128}));
        op.run(tq, tk, s);
    }
    #pragma unroll
    for (uint16_t j = 0; j < 2; j++) {
        uint16_t i0 = gi_sg_run(j, 0), i1 = gi_sg_run(j, 1);
        float wj = w_reg[j];
        a0 = fma(max(float4(s[i0], s[i0 + 1], s[i0 + 2], s[i0 + 3]), 0.0f), float4(wj), a0);
        a1 = fma(max(float4(s[i1], s[i1 + 1], s[i1 + 2], s[i1 + 3]), 0.0f), float4(wj), a1);
    }
    if (two_rows) {
        #pragma unroll
        for (uint16_t j = 2; j < 4; j++) {
            uint16_t i0 = gi_sg_run(j, 0), i1 = gi_sg_run(j, 1);
            float wj = w_reg[j];
            b0 = fma(max(float4(s[i0], s[i0 + 1], s[i0 + 2], s[i0 + 3]), 0.0f), float4(wj), b0);
            b1 = fma(max(float4(s[i1], s[i1 + 1], s[i1 + 2], s[i1 + 3]), 0.0f), float4(wj), b1);
        }
    }
}

// Scalar fallback for unknown 32x32 cooperative tensor layouts.
static inline void gi_tx_slow(
    device const uchar *q, device const uchar *hw, device const uchar *grp,
    device float *scores, device const uint *page_table, GiBatchCfg c,
    uint r0, uint nr, uint j_begin, uint j_end, uint tid, threadgroup GiTxSmem &sm) {
    uint kept_mode = c.flags & 3u;
    uint q_fmt = (c.flags >> 2u) & 3u;
    uint hw_fmt = (c.flags >> 4u) & 3u;
    uint g_fmt = (c.flags >> 6u) & 3u;
    uint sg = tid >> 5u, lane = tid & 31u;
    for (uint pass = 0u; pass < sm.h.n_groups; pass++) {
        uint cur_slot = sm.h.grp_slot[pass];
        uint g_mask = sm.h.grp_mask[pass];
        uint j_lim_pass = min(sm.h.grp_comp[pass], j_end);
        for (uint j0 = j_begin; j0 < j_lim_pass; j0 += GI_TX_BK) {
            uint j_lim = min(j0 + GI_TX_BK, j_lim_pass);
            gi_tx_load_k(
                grp, sm.k_s, cur_slot, c.ratio, kept_mode, c.kept_param, c.page_shift,
                c.page_mask, page_table, j0, j_lim, tid, g_fmt);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0u; sub < 2u; sub++) {
                uint qi = sg * 2u + sub;
                if (qi >= nr || ((g_mask >> qi) & 1u) == 0u) continue;
                uint qlim = min(j_lim, sm.h.q_comp[qi]);
                uint g = j0 + lane;
                if (g < qlim) {
                    ulong qbase = ulong(c.m0 + r0 + qi) * ulong(c.heads) * 128ull;
                    ulong wb = ulong(c.m0 + r0 + qi) * ulong(c.heads);
                    threadgroup const bfloat *kp = sm.k_s + lane * GI_TX_K_STRIDE;
                    float tot = 0.0f;
                    for (uint hd = 0u; hd < c.heads; hd++) {
                        float dp = 0.0f;
                        ulong qh = qbase + ulong(hd) * 128ull;
                        for (uint d = 0u; d < 128u; d++) dp += gi_load_f(q, qh + d, q_fmt) * float(kp[d]);
                        tot += max(dp, 0.0f) * gi_load_f(hw, wb + hd, hw_fmt);
                    }
                    scores[ulong(r0 + qi) * c.max_groups + g] = tot;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <typename QType, uint Q_SHIFT>
static inline void gi_score_tx_typed(
    device const uchar *q, device const uchar *hw, device const uchar *grp,
    device float *scores, device const uint *page_table, GiBatchCfg c,
    uint r0, uint nr, uint j_begin, uint j_end, uint tid, threadgroup GiTxSmem &sm) {
    uint kept_mode = c.flags & 3u;
    uint hw_fmt = (c.flags >> 4u) & 3u;
    uint g_fmt = (c.flags >> 6u) & 3u;
    uint sg = tid >> 5u, lane = tid & 31u;
    uint h = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    uint x0 = ((lane & 1u) << 2u) | (lane & 8u);

    using QT = tensor<device QType, extents<int32_t, 128, 32>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        32, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    if (sg == 0u) {
        auto chk = op.template get_destination_cooperative_tensor<QT, GiTgB32, float>();
        bool known = gi_tx_tile_known(chk, x0, h);
        if (lane == 0u && !known) sm.odd_s = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm.odd_s != 0u) {
        gi_tx_slow(q, hw, grp, scores, page_table, c, r0, nr, j_begin, j_end, tid, sm);
        return;
    }

    uint q0 = sg * 2u;
    uint q1 = q0 + 1u;
    float4 w0a = float4(0.0f), w0b = float4(0.0f);
    float4 w1a = float4(0.0f), w1b = float4(0.0f);
    if (c.heads == 16u) {
        if (q0 < nr) {
            ulong wb0 = ulong(c.m0 + r0 + q0) * 16ull;
            w0a.x = gi_load_f(hw, wb0 + h, hw_fmt);
            w0a.y = gi_load_f(hw, wb0 + h + 8u, hw_fmt);
        }
        if (q1 < nr) {
            ulong wb1 = ulong(c.m0 + r0 + q1) * 16ull;
            w0a.z = gi_load_f(hw, wb1 + h, hw_fmt);
            w0a.w = gi_load_f(hw, wb1 + h + 8u, hw_fmt);
        }
    } else {
        if (q0 < nr) {
            ulong wb0 = ulong(c.m0 + r0 + q0) * ulong(c.heads);
            w0a = float4(
                gi_load_f(hw, wb0 + h, hw_fmt), gi_load_f(hw, wb0 + h + 8u, hw_fmt),
                gi_load_f(hw, wb0 + h + 16u, hw_fmt), gi_load_f(hw, wb0 + h + 24u, hw_fmt));
            if (c.heads == 64u) {
                w0b = float4(
                    gi_load_f(hw, wb0 + h + 32u, hw_fmt), gi_load_f(hw, wb0 + h + 40u, hw_fmt),
                    gi_load_f(hw, wb0 + h + 48u, hw_fmt), gi_load_f(hw, wb0 + h + 56u, hw_fmt));
            }
        }
        if (q1 < nr) {
            ulong wb1 = ulong(c.m0 + r0 + q1) * ulong(c.heads);
            w1a = float4(
                gi_load_f(hw, wb1 + h, hw_fmt), gi_load_f(hw, wb1 + h + 8u, hw_fmt),
                gi_load_f(hw, wb1 + h + 16u, hw_fmt), gi_load_f(hw, wb1 + h + 24u, hw_fmt));
            if (c.heads == 64u) {
                w1b = float4(
                    gi_load_f(hw, wb1 + h + 32u, hw_fmt), gi_load_f(hw, wb1 + h + 40u, hw_fmt),
                    gi_load_f(hw, wb1 + h + 48u, hw_fmt), gi_load_f(hw, wb1 + h + 56u, hw_fmt));
            }
        }
    }

    GiTgB32 tk(sm.k_s, extents<int32_t, 128, 32>(), array<int32_t, 2>({1, int(GI_TX_K_STRIDE)}));
    for (uint pass = 0u; pass < sm.h.n_groups; pass++) {
        uint cur_slot = sm.h.grp_slot[pass];
        uint g_mask = sm.h.grp_mask[pass];
        uint j_lim_pass = min(sm.h.grp_comp[pass], j_end);
        bool p0_ok = (q0 < nr) && (((g_mask >> q0) & 1u) != 0u);
        bool p1_ok = (q1 < nr) && (((g_mask >> q1) & 1u) != 0u);
        uint c0 = p0_ok ? min(sm.h.q_comp[q0], j_end) : 0u;
        uint c1 = p1_ok ? min(sm.h.q_comp[q1], j_end) : 0u;
        for (uint j0 = j_begin; j0 < j_lim_pass; j0 += GI_TX_BK) {
            uint j_lim = min(j0 + GI_TX_BK, j_lim_pass);
            gi_tx_load_k(
                grp, sm.k_s, cur_slot, c.ratio, kept_mode, c.kept_param, c.page_shift,
                c.page_mask, page_table, j0, j_lim, tid, g_fmt);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (c.heads == 16u) {
                bool a_act = p0_ok && (j0 < c0);
                bool b_act = p1_ok && (j0 < c1);
                if (a_act || b_act) {
                    ulong qe = ulong(c.m0 + r0 + q0) * 16ull * 128ull;
                    device const QType *qp = (device const QType *)(q + (qe << Q_SHIFT));
                    float4 a0 = float4(0.0f), a1 = float4(0.0f);
                    float4 b0 = float4(0.0f), b1 = float4(0.0f);
                    gi_tx_run_h16<QType>(op, qp, tk, (q1 < nr), w0a, a0, a1, b0, b1);
                    if (a_act) gi_tx_reduce_and_store(a0, a1, scores, c.max_groups, r0 + q0, j0, min(j_lim, c0), x0, h);
                    if (b_act) gi_tx_reduce_and_store(b0, b1, scores, c.max_groups, r0 + q1, j0, min(j_lim, c1), x0, h);
                }
            } else {
                if (p0_ok && j0 < c0) {
                    ulong qe = ulong(c.m0 + r0 + q0) * ulong(c.heads) * 128ull;
                    device const QType *qp = (device const QType *)(q + (qe << Q_SHIFT));
                    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
                    gi_tx_accum32<QType>(op, qp, tk, w0a, acc0, acc1);
                    if (c.heads == 64u) gi_tx_accum32<QType>(op, qp + 32u * 128u, tk, w0b, acc0, acc1);
                    gi_tx_reduce_and_store(acc0, acc1, scores, c.max_groups, r0 + q0, j0, min(j_lim, c0), x0, h);
                }
                if (p1_ok && j0 < c1) {
                    ulong qe = ulong(c.m0 + r0 + q1) * ulong(c.heads) * 128ull;
                    device const QType *qp = (device const QType *)(q + (qe << Q_SHIFT));
                    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
                    gi_tx_accum32<QType>(op, qp, tk, w1a, acc0, acc1);
                    if (c.heads == 64u) gi_tx_accum32<QType>(op, qp + 32u * 128u, tk, w1b, acc0, acc1);
                    gi_tx_reduce_and_store(acc0, acc1, scores, c.max_groups, r0 + q1, j0, min(j_lim, c1), x0, h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

static inline void gi_score_tx_body(
    device const uchar *q, device const uchar *hw, device const uchar *grp,
    device const uint *slots, device const uint *positions, device float *scores,
    device const uint *page_table, GiBatchCfg c, uint3 tg, uint tid, threadgroup GiTxSmem &sm) {
    uint q_fmt = (c.flags >> 2u) & 3u;
    uint r0 = tg.y * GI_TX_BQ;
    uint j_begin = tg.x * c.tile_groups;
    uint j_end = min(j_begin + c.tile_groups, c.max_groups);
    if (r0 >= c.nm || j_begin >= j_end) return;
    uint nr = min(c.nm - r0, GI_TX_BQ);
    if (tid == 0u) {
        gi_tx_init_hdr(slots, positions, c, r0, nr, j_begin, sm.h);
        sm.odd_s = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm.h.n_groups == 0u) return;

    if (q_fmt == KV_BF16) {
        gi_score_tx_typed<bfloat, 1u>(q, hw, grp, scores, page_table, c, r0, nr, j_begin, j_end, tid, sm);
    } else if (q_fmt == KV_F16) {
        gi_score_tx_typed<half, 1u>(q, hw, grp, scores, page_table, c, r0, nr, j_begin, j_end, tid, sm);
    } else {
        gi_score_tx_typed<float, 2u>(q, hw, grp, scores, page_table, c, r0, nr, j_begin, j_end, tid, sm);
    }
}

GI_BATCH_KERNEL(gi_batch_metal_tx, GiTxSmem, gi_score_tx_body)
#endif
