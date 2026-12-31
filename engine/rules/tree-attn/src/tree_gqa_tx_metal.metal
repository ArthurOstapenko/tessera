#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

constant uint MTT_BQ = 128u;
constant uint MTT_BK = 32u;
constant uint MTT_D = 128u;
constant uint MTT_STRIDE = 136u;
constant uint MTT_NSG = 8u;
constant uint MTT_THREADS = 256u;

using MttDevQb = tensor<device bfloat, extents<int32_t, 128, 16>, tensor_inline>;
using MttDevQf = tensor<device float, extents<int32_t, 128, 16>, tensor_inline>;
using MttTgK = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>;
using MttTgP = tensor<threadgroup float, extents<int32_t, 32, 16>, tensor_inline>;
using MttTgW = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>;
using MttTgV = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>;

union MttPw {
    alignas(16) float p[16][MTT_BK];
    alignas(16) bfloat w[16][MTT_BK];
};

struct MttSmem {
    alignas(16) bfloat kv_s[MTT_BK][MTT_STRIDE];
    alignas(16) MttPw pw[MTT_NSG];
    float m_s[MTT_NSG][16];
    float l_s[MTT_NSG][16];
    float alpha_s[MTT_NSG][16];
    uint slot_s[MTT_NSG];
    uint from_s[MTT_NSG];
    uint base_s[MTT_NSG];
    uint hi_s[MTT_NSG];
    uint anc_lo_s[MTT_NSG];
    uint anc_hi_s[MTT_NSG];
};

template <uint KV_FMT>
static inline void mtt_body(
    threadgroup MttSmem &sm,
    device const uchar *q_ptr, device const uchar *k_ptr, device const uchar *v_ptr,
    device const uint *slots, device const uint *positions,
    device const uchar *sinks_ptr, device const uint *tree_meta, device uchar *out_ptr,
    float scale, uint rows, uint keys, uint context, uint heads, uint kv_heads,
    uint back_win, uint splits, device const uint *page_table, uint page_shift,
    uint sink_mode, uint q_bf16, uint sink_bf16, uint y_bf16, uint3 tg, uint tid) {
    uint group = heads / kv_heads;
    uint sp = tg.y;
    if (sp >= splits || rows == 0u) return;

    uint total_q = rows * group;
    uint q_blks = (total_q + MTT_BQ - 1u) / MTT_BQ;
    uint kvh = tg.x / q_blks;
    uint qb = tg.x % q_blks;
    if (kvh >= kv_heads) return;

    uint q0 = qb * MTT_BQ;
    uint live_q = (q0 < total_q) ? min(MTT_BQ, total_q - q0) : 0u;
    uint live_sgs = live_q >> 4u;
    if (live_sgs == 0u) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    bool sg_live = sg < live_sgs;
    uint q_sg = q0 + (sg << 4u);
    uint sg_row = sg_live ? (q_sg / group) : 0u;
    uint sg_h0 = sg_live ? (kvh * group + (q_sg % group)) : 0u;
    float qscale = scale * MTM_LOG2E;

    if (tid < MTT_NSG) {
        if (tid < live_sgs) {
            mtm_load_row_meta(
                slots, positions, tree_meta, (q0 + (tid << 4u)) / group, keys, back_win,
                sm.slot_s[tid], sm.from_s[tid], sm.base_s[tid], sm.hi_s[tid],
                sm.anc_lo_s[tid], sm.anc_hi_s[tid]);
        } else {
            sm.slot_s[tid] = MTM_NONE;
            sm.from_s[tid] = 0u;
            sm.base_s[tid] = 0u;
            sm.hi_s[tid] = 0u;
            sm.anc_lo_s[tid] = 0u;
            sm.anc_hi_s[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint slot0 = sm.slot_s[0];
    bool same_slot = true;
    for (uint j = 1u; j < live_sgs; j++) {
        if (sm.slot_s[j] != slot0) same_slot = false;
    }
    uint max_passes = same_slot ? 1u : live_sgs;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    ulong q_off = (ulong(sg_row) * ulong(heads) + ulong(sg_h0)) * ulong(MTT_D);
    array<int32_t, 2> q_stride({1, int(MTT_D)});
    array<int32_t, 2> kv_stride({1, int(MTT_STRIDE)});
    array<int32_t, 2> pw_stride({1, int(MTT_BK)});
    MttTgK tk(&sm.kv_s[0][0], extents<int32_t, 128, 32>(), kv_stride);
    MttTgP tp(&sm.pw[sg].p[0][0], extents<int32_t, 32, 16>(), pw_stride);
    MttTgW tw(&sm.pw[sg].w[0][0], extents<int32_t, 32, 16>(), pw_stride);
    MttTgV tv0(&sm.kv_s[0][0], extents<int32_t, 32, 32>(), kv_stride);
    MttTgV tv1(&sm.kv_s[0][32], extents<int32_t, 32, 32>(), kv_stride);
    MttTgV tv2(&sm.kv_s[0][64], extents<int32_t, 32, 32>(), kv_stride);
    MttTgV tv3(&sm.kv_s[0][96], extents<int32_t, 32, 32>(), kv_stride);

    uint sg_from = sm.from_s[sg];
    uint sg_base = sm.base_s[sg];
    ulong sg_anc = ulong(sm.anc_lo_s[sg]) | (ulong(sm.anc_hi_s[sg]) << 32u);

    for (uint pass = 0u; pass < max_passes; pass++) {
        uint slot = sm.slot_s[pass];
        if (slot != MTM_NONE) {
            for (uint j = 0u; j < pass; j++) {
                if (sm.slot_s[j] == slot) slot = MTM_NONE;
            }
        }
        if (slot == MTM_NONE) continue;

        bool sg_active = sg_live && (sm.slot_s[sg] == slot);
        if (lane < 16u) {
            float m_init = mtm_neg_inf();
            float l_init = 0.0f;
            if (sg_active && sink_mode != 0u && sp == 0u) {
                uint h_g = sg_h0 + lane;
                ulong s_idx = (sink_mode == 2u) ? (ulong(sg_row) * ulong(heads) + ulong(h_g))
                                                : ulong(h_g);
                float sv = mtm_load_scalar(sinks_ptr, s_idx, sink_bf16);
                if (sv > mtm_neg_inf()) {
                    m_init = sv * MTM_LOG2E;
                    l_init = 1.0f;
                }
            }
            sm.m_s[sg][lane] = m_init;
            sm.l_s[sg][lane] = l_init;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint lo = keys;
        uint hi = 0u;
        for (uint j = 0u; j < live_sgs; j++) {
            if (sm.slot_s[j] == slot && sm.hi_s[j] > sm.from_s[j]) {
                lo = min(lo, sm.from_s[j]);
                hi = max(hi, sm.hi_s[j]);
            }
        }
        uint n_tiles = (hi > lo) ? ((hi - lo + MTT_BK - 1u) / MTT_BK) : 0u;
        uint tiles_per_sp = (n_tiles + splits - 1u) / splits;
        uint t_start = sp * tiles_per_sp;
        uint t_end = min(t_start + tiles_per_sp, n_tiles);

        auto o0 = pv_op.template get_destination_cooperative_tensor<MttTgW, MttTgV, float>();
        auto o1 = pv_op.template get_destination_cooperative_tensor<MttTgW, MttTgV, float>();
        auto o2 = pv_op.template get_destination_cooperative_tensor<MttTgW, MttTgV, float>();
        auto o3 = pv_op.template get_destination_cooperative_tensor<MttTgW, MttTgV, float>();
        #define MTT_ZERO(O) \
            for (uint16_t i = 0; i < O.get_capacity(); ++i) if (O.is_valid_element(i)) O[i] = 0.0f
        MTT_ZERO(o0); MTT_ZERO(o1); MTT_ZERO(o2); MTT_ZERO(o3);
        #undef MTT_ZERO

        for (uint ti = t_start; ti < t_end; ti++) {
            uint k0 = lo + ti * MTT_BK;
            uint live = min(MTT_BK, hi - k0);

            mtm_stage_dense<MTT_D, MTT_NSG, KV_FMT, MTT_STRIDE>(
                sm.kv_s, k_ptr, slot, kvh, kv_heads, context, page_shift, page_table, k0, live,
                tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                if (q_bf16 != 0u) {
                    MttDevQb tqb((device bfloat *)q_ptr + q_off, extents<int32_t, 128, 16>(), q_stride);
                    qk_op.run(tqb, tk, tp);
                } else {
                    MttDevQf tqf((device float *)q_ptr + q_off, extents<int32_t, 128, 16>(), q_stride);
                    qk_op.run(tqf, tk, tp);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            mtm_stage_dense<MTT_D, MTT_NSG, KV_FMT, MTT_STRIDE>(
                sm.kv_s, v_ptr, slot, kvh, kv_heads, context, page_shift, page_table, k0, live,
                tid);

            if (sg_active) {
                bool seen = (lane < live) && mtm_key_vis(k0 + lane, sg_from, keys, sg_base, sg_anc);
                bool need_rescale = false;
                #pragma unroll
                for (uint r = 0u; r < 16u; r++) {
                    float score = seen ? (sm.pw[sg].p[r][lane] * qscale) : mtm_neg_inf();
                    float top = simd_max(score);
                    if (top == mtm_neg_inf()) {
                        sm.pw[sg].w[r][lane] = bfloat(0.0bf);
                        if (lane == 0u) sm.alpha_s[sg][r] = 1.0f;
                        continue;
                    }
                    float m_old = sm.m_s[sg][r];
                    float l_old = sm.l_s[sg][r];
                    float m_new = max(m_old, top);
                    float alpha = (m_old > mtm_neg_inf()) ? mtm_exp2_diff(m_old, m_new) : 0.0f;
                    float w = (seen && score > mtm_neg_inf()) ? mtm_exp2_diff(score, m_new) : 0.0f;
                    float psum = simd_sum(w);
                    sm.pw[sg].w[r][lane] = bfloat(w);
                    if (alpha != 1.0f) need_rescale = true;
                    if (lane == 0u) {
                        sm.m_s[sg][r] = m_new;
                        sm.l_s[sg][r] = fma(l_old, alpha, psum);
                        sm.alpha_s[sg][r] = alpha;
                    }
                }
                if (ti > t_start && need_rescale) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                        if (o0.is_valid_element(i)) {
                            float a = sm.alpha_s[sg][uint(o0.get_multidimensional_index(i)[1])];
                            if (a != 1.0f) { o0[i] *= a; o1[i] *= a; o2[i] *= a; o3[i] *= a; }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                pv_op.run(tw, tv0, o0);
                pv_op.run(tw, tv1, o1);
                pv_op.run(tw, tv2, o2);
                pv_op.run(tw, tv3, o3);
            }
            if (ti + 1u < t_end) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_active) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #define MTT_STORE(O, VC)                                                              \
                for (uint16_t i = 0; i < O.get_capacity(); ++i) if (O.is_valid_element(i)) {      \
                    auto at = O.get_multidimensional_index(i);                                    \
                    uint col = (VC) * 32u + uint(at[0]);                                          \
                    uint r = uint(at[1]);                                                         \
                    uint lst = sg_row * heads + sg_h0 + r;                                        \
                    if (splits == 1u) {                                                           \
                        float l_val = sm.l_s[sg][r];                                              \
                        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;                     \
                        ulong o_off = ulong(lst) * ulong(MTT_D) + ulong(col);                     \
                        float val = O[i] * inv_l;                                                 \
                        if (y_bf16 != 0u) {                                                       \
                            ((device ushort *)out_ptr)[o_off] = mtm_f32_bf16(val);                \
                        } else {                                                                  \
                            ((device float *)out_ptr)[o_off] = val;                               \
                        }                                                                         \
                    } else {                                                                      \
                        ulong p_base =                                                            \
                            (ulong(lst) * ulong(splits) + ulong(sp)) * ulong(MTT_D + 2u);         \
                        ((device float *)out_ptr)[p_base + ulong(col)] = O[i];                    \
                    }                                                                             \
                }
            MTT_STORE(o0, 0u); MTT_STORE(o1, 1u); MTT_STORE(o2, 2u); MTT_STORE(o3, 3u);
            #undef MTT_STORE
            if (splits > 1u && lane < 16u) {
                uint lst = sg_row * heads + sg_h0 + lane;
                ulong p_base = (ulong(lst) * ulong(splits) + ulong(sp)) * ulong(MTT_D + 2u);
                float l_val = sm.l_s[sg][lane];
                ((device float *)out_ptr)[p_base + ulong(MTT_D)] =
                    (l_val > 0.0f) ? (sm.m_s[sg][lane] * MTM_LN2) : mtm_neg_inf();
                ((device float *)out_ptr)[p_base + ulong(MTT_D) + 1ul] = l_val;
            }
        }
        if (pass + 1u < max_passes) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define MTT_ENTRY(NAME, FMT)                                                                      \
    kernel void NAME(MTM_ARGS) {                                                                  \
        (void)ids; (void)picks; (void)from_list;                                                  \
        threadgroup MttSmem sm;                                                                   \
        mtt_body<FMT>(                                                                            \
            sm, q_ptr, k_ptr, v_ptr, slots, positions, sinks_ptr, tree_meta, out_ptr, scale,      \
            rows, keys, context, heads, kv_heads, back_win, splits, page_table, page_shift,       \
            sink_mode, q_bf16, sink_bf16, y_bf16, tg, tid);                                       \
    }

MTT_ENTRY(mt_tx_fp8_d128, 0u)
MTT_ENTRY(mt_tx_bf16_d128, 1u)
#endif
