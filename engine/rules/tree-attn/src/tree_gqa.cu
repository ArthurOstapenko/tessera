// Exact tree-topology GQA/MHA attention (head_dim <= 256, sinks, split-K, F32/BF16/FP8).

#include "tree_common.cuh"

#if defined(TESSERA_CUDA)

namespace {

template <u32 KV_FMT>
TESSERA_FN void tree_gqa_body(
    const void* q_ptr, const void* k_ptr, const void* v_ptr, const void* k_host,
    const void* v_host, const u32* ids, const u32* slots, const u32* positions,
    const void* sinks_ptr, const u32* tree_meta, void* out_ptr, float scale, u32 rows,
    u32 keys, u32 context, u32 heads, u32 kv_heads, u32 k_dim, u32 v_dim, u32 picks,
    u32 from_list, u32 back_win, u32 splits, const u32* page_table, u32 page_shift,
    u32 sink_mode, u32 q_bf16, u32 sink_bf16, u32 y_bf16) {
    u32 h_blocks = (heads + 3u) >> 2u;
    u32 row = blockIdx.x / h_blocks;
    u32 h0 = (blockIdx.x % h_blocks) << 2u;
    u32 split = blockIdx.y;
    if (row >= rows || split >= splits) return;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 h = h0 + warp;
    if (h >= heads) return;

    u32 group = heads / kv_heads;
    u32 kvh = h / group;
    u32 slot = slots[row];
    u32 pos = positions[row];
    u32 from = (back_win < 0xFFFFFFFFu && pos > back_win) ? (pos - back_win) : 0u;
    u32 base = 0u;
    u64 anc_mask = 0ull;
    tree_meta_load(tree_meta, row, base, anc_mask);

    u32 total = 0u;
    u32 range_lo = 0u;
    if (from_list != 0u) {
        total = picks;
    } else {
        u32 hi = base + 64u;
        if (hi < base || hi > keys) hi = keys;
        range_lo = from;
        total = (hi > from) ? (hi - from) : 0u;
    }
    u32 p_begin = 0u, p_end = 0u;
    tree_split_bounds(total, splits, split, p_begin, p_end);

    float q_reg[8];
    float acc[8];
    u64 q_base = (u64(row) * u64(heads) + u64(h)) * u64(k_dim);
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 d = lane + i * 32u;
        q_reg[i] = (d < k_dim) ? tree_load_f32_or_bf16(q_ptr, q_base + u64(d), q_bf16) : 0.0f;
        acc[i] = 0.0f;
    }

    float m = tree_neg_inf();
    float l = 0.0f;
    if (sink_mode != 0u && split == 0u) {
        u64 s_idx = (sink_mode == 2u) ? (u64(row) * u64(heads) + u64(h)) : u64(h);
        float sv = tree_load_f32_or_bf16(sinks_ptr, s_idx, sink_bf16);
        if (sv > tree_neg_inf()) {
            m = sv;
            l = 1.0f;
        }
    }

    for (u32 p = p_begin; p < p_end; p++) {
        u32 cand = (from_list != 0u) ? ids[u64(row) * u64(picks) + u64(p)] : (range_lo + p);
        if (!tree_key_visible(cand, from, keys, base, anc_mask)) continue;

        bool is_host = false;
        u64 kv_row = tree_kv_row_tier(page_table, slot, cand, context, page_shift, is_host);
        const void* k_src = tree_tier_ptr(k_ptr, k_host, is_host);
        const void* v_src = tree_tier_ptr(v_ptr, v_host, is_host);
        u64 k_base = (kv_row * u64(kv_heads) + u64(kvh)) * u64(k_dim);
        float dot = 0.0f;
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            u32 d = lane + i * 32u;
            if (d < k_dim) {
                dot = fmaf(q_reg[i], tree_load_kv<KV_FMT>(k_src, k_base + u64(d)), dot);
            }
        }
        float score = tree_warp_sum(dot) * scale;
        float alpha = 0.0f, w = 0.0f;
        if (!tree_softmax_step(score, m, l, alpha, w)) continue;

        u64 v_base = (kv_row * u64(kv_heads) + u64(kvh)) * u64(v_dim);
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            u32 d = lane + i * 32u;
            if (d < v_dim) {
                float vv = tree_load_kv<KV_FMT>(v_src, v_base + u64(d));
                acc[i] = fmaf(acc[i], alpha, w * vv);
            }
        }
    }

    if (splits == 1u) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        u64 o_base = (u64(row) * u64(heads) + u64(h)) * u64(v_dim);
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            u32 d = lane + i * 32u;
            if (d < v_dim) {
                tree_store_f32_or_bf16(out_ptr, o_base + u64(d), acc[i] * inv_l, y_bf16);
            }
        }
    } else {
        float* part = static_cast<float*>(out_ptr);
        u32 part_stride = v_dim + 2u;
        u64 p_base =
            ((u64(row) * u64(heads) + u64(h)) * u64(splits) + u64(split)) * u64(part_stride);
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            u32 d = lane + i * 32u;
            if (d < v_dim) part[p_base + u64(d)] = acc[i];
        }
        if (lane == 0u) {
            part[p_base + u64(v_dim)] = m;
            part[p_base + u64(v_dim) + 1ull] = l;
        }
    }
}

}  // namespace

#define DEFINE_TREE_GQA(NAME, FMT)                                                        \
    extern "C" __global__ __launch_bounds__(TREE_GQA_THREADS, TREE_GQA_MIN_BLOCKS) void   \
    NAME(const void* q, const void* k, const void* v, const void* k_host,                 \
         const void* v_host, const u32* ids, const u32* slots, const u32* positions,      \
         const void* sinks, const u32* tree_meta, void* out, float scale, u32 rows,       \
         u32 keys, u32 context, u32 heads, u32 kv_heads, u32 k_dim, u32 v_dim,            \
         u32 picks, u32 from_list, u32 back_win, u32 splits, const u32* page_table,       \
         u32 page_shift, u32 sink_mode, u32 q_bf16, u32 sink_bf16, u32 y_bf16) {          \
        tree_gqa_body<FMT>(                                                               \
            q, k, v, k_host, v_host, ids, slots, positions, sinks, tree_meta, out, scale, \
            rows, keys, context, heads, kv_heads, k_dim, v_dim, picks, from_list,         \
            back_win, splits, page_table, page_shift, sink_mode, q_bf16, sink_bf16,       \
            y_bf16);                                                                      \
    }

DEFINE_TREE_GQA(tree_gqa_attend_fp8, 0u)
DEFINE_TREE_GQA(tree_gqa_attend_bf16, 1u)
DEFINE_TREE_GQA(tree_gqa_attend_f32, 2u)

#endif
