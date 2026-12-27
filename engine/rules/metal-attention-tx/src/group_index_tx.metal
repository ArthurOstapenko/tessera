// Metal 4 matmul2d multi-query compressed group indexer scorer.
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;
using GiDevF = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
using GiDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using GiDevH = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using GiTgB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;
using GiTgF = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

constant uint GI_TX_BQ = 8u;
constant uint GI_TX_BK = 32u;
constant uint GI_TX_K_STRIDE = 128u;
constant uint GI_TX_SGS = 4u;
constant uint GI_TX_THREADS = 128u;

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
    float s_s[64u * GI_TX_BK];
    float w_s[GI_TX_BQ * 64u];
    GiTxHdr h;
};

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
    uint kr0 = tid >> 3u;
    uint kt = tid & 7u;
    for (uint kr = kr0; kr < GI_TX_BK; kr += 16u) {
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

static inline void gi_tx_reduce_store(
    threadgroup const float *s_s, threadgroup const float *w_s, threadgroup const GiTxHdr &hdr,
    device float *scores, uint max_groups, uint heads, uint r0, uint q_off, uint nr_sub,
    uint active_sub, uint j0, uint j_lim, uint tid) {
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint shift = (heads == 16u) ? 5u : ((heads == 32u) ? 4u : 3u);
    uint qi = (heads == 16u) ? simd : ((heads == 32u) ? (simd >> 1u) : 0u);
    uint k = (heads == 16u)
        ? lane
        : ((heads == 32u) ? (((simd & 1u) << 4u) | (lane & 15u)) : ((simd << 3u) | (lane & 7u)));
    uint gi = q_off + qi;
    uint j = j0 + k;
    uint h0 = (lane >> shift) << 4u;
    bool valid = (qi < nr_sub) && (((active_sub >> gi) & 1u) != 0u) && (j < j_lim) && (j < hdr.q_comp[gi]);
    float val = 0.0f;
    if (valid) {
        uint rb = qi * heads + h0;
        uint wb = gi * heads + h0;
        #pragma unroll
        for (uint h = 0u; h < 16u; h++) val += max(s_s[(rb + h) * GI_TX_BK + k], 0.0f) * w_s[wb + h];
    }
    if (heads == 64u) val += simd_shuffle_xor(val, 8u);
    if (heads >= 32u) val += simd_shuffle_xor(val, 16u);
    if ((lane < (1u << shift)) && valid) scores[ulong(r0 + gi) * max_groups + j] = val;
}

static inline void gi_score_tx_body(
    device const uchar *q, device const uchar *hw, device const uchar *grp,
    device const uint *slots, device const uint *positions, device float *scores,
    device const uint *page_table, GiBatchCfg c, uint3 tg, uint tid, threadgroup GiTxSmem &sm) {
    uint kept_mode = c.flags & 3u;
    uint q_fmt = (c.flags >> 2u) & 3u;
    uint hw_fmt = (c.flags >> 4u) & 3u;
    uint g_fmt = (c.flags >> 6u) & 3u;
    uint r0 = tg.y * GI_TX_BQ;
    uint j_begin = tg.x * c.tile_groups;
    uint j_end = min(j_begin + c.tile_groups, c.max_groups);
    if (r0 >= c.nm || j_begin >= j_end) return;
    uint nr = min(c.nm - r0, GI_TX_BQ);
    if (tid == 0u) gi_tx_init_hdr(slots, positions, c, r0, nr, j_begin, sm.h);
    for (uint i = tid; i < nr * c.heads; i += GI_TX_THREADS) {
        sm.w_s[i] = gi_load_f(hw, ulong(c.m0 + r0) * c.heads + i, hw_fmt);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm.h.n_groups == 0u) return;

    constexpr auto desc128 = matmul2d_descriptor(
        64u, GI_TX_BK, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc128, execution_simdgroups<GI_TX_SGS>> op128;
    uint q_per_mm = 64u / c.heads;
    uint n_sub = (nr + q_per_mm - 1u) / q_per_mm;

    for (uint pass = 0u; pass < sm.h.n_groups; pass++) {
        uint cur_slot = sm.h.grp_slot[pass];
        uint g_mask = sm.h.grp_mask[pass];
        uint j_lim_pass = min(sm.h.grp_comp[pass], j_end);
        for (uint j0 = j_begin; j0 < j_lim_pass; j0 += GI_TX_BK) {
            uint j_lim = min(j0 + GI_TX_BK, j_lim_pass);
            uint span = j_lim - j0;
            gi_tx_load_k(
                grp, sm.k_s, cur_slot, c.ratio, kept_mode, c.kept_param, c.page_shift,
                c.page_mask, page_table, j0, j_lim, tid, g_fmt);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GiTgB tk(sm.k_s, dextents<int32_t, 2>(128, int(span)), array<int32_t, 2>({1, int(GI_TX_K_STRIDE)}));
            bool need_s_barrier = false;
            for (uint sub = 0u; sub < n_sub; sub++) {
                uint q_off = sub * q_per_mm;
                uint nr_sub = min(q_per_mm, nr - q_off);
                uint active_sub = g_mask & (((1u << nr_sub) - 1u) << q_off);
                if (active_sub == 0u) continue;
                uint sub_max_comp = 0u;
                for (uint qi = 0u; qi < nr_sub; qi++) {
                    if (((active_sub >> (q_off + qi)) & 1u) != 0u) {
                        sub_max_comp = max(sub_max_comp, sm.h.q_comp[q_off + qi]);
                    }
                }
                if (j0 >= sub_max_comp) continue;
                if (need_s_barrier) threadgroup_barrier(mem_flags::mem_threadgroup);
                int m_sub = int(nr_sub * c.heads);
                ulong q_elem = ulong(c.m0 + r0 + q_off) * ulong(c.heads) * 128ull;
                GiTgF ts(sm.s_s, dextents<int32_t, 2>(int(span), m_sub), array<int32_t, 2>({1, int(GI_TX_BK)}));
                dextents<int32_t, 2> qext(128, m_sub);
                array<int32_t, 2> qstr({1, 128});
                if (q_fmt == KV_BF16) {
                    GiDevB tq((device bfloat *)(q + (q_elem << 1u)), qext, qstr);
                    op128.run(tq, tk, ts);
                } else if (q_fmt == KV_F16) {
                    GiDevH tq((device half *)(q + (q_elem << 1u)), qext, qstr);
                    op128.run(tq, tk, ts);
                } else {
                    GiDevF tq((device float *)(q + (q_elem << 2u)), qext, qstr);
                    op128.run(tq, tk, ts);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                gi_tx_reduce_store(
                    sm.s_s, sm.w_s, sm.h, scores, c.max_groups, c.heads, r0, q_off, nr_sub,
                    active_sub, j0, j_lim, tid);
                need_s_barrier = true;
            }
        }
    }
}

GI_BATCH_KERNEL(gi_batch_metal_tx, GiTxSmem, gi_score_tx_body)
#endif
