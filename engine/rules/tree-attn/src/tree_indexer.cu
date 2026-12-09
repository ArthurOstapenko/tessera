// Fused tree-masked DSA Lightning Indexer and standalone tree-causal mask kernels.

#include "tree_common.cuh"

#if defined(TESSERA_CUDA)

namespace {

constexpr u32 TREE_IDX_MAX_Q = 8192u;
constexpr u32 TREE_IDX_MAX_W = 128u;

template <u32 KV_FMT>
TESSERA_FN void tree_indexer_body(
    const void* q_ptr, const void* k_ptr, const void* k_host, const void* w_ptr,
    const u32* slots, const u32* tree_meta, void* out_ptr, u32 rows, u32 out_keys,
    u32 live_keys, u32 context, u32 heads, u32 dim, u32 tile_keys, const u32* page_table,
    u32 page_shift, u32 q_bf16, u32 w_bf16, u32 y_bf16) {
    u32 row = blockIdx.y;
    u32 j_begin = blockIdx.x * tile_keys;
    u32 j_end = j_begin + tile_keys;
    if (j_end > out_keys) j_end = out_keys;
    if (row >= rows || j_begin >= j_end) return;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;

    u32 slot = slots[row];
    u32 base = 0u;
    u64 anc_mask = 0ull;
    tree_meta_load(tree_meta, row, base, anc_mask);

    u32 max_vis = base + 64u;
    if (max_vis < base || max_vis > live_keys) max_vis = live_keys;
    u64 out_row = u64(row) * u64(out_keys);
    float neg = tree_neg_inf();

    if (j_begin >= max_vis) {
        for (u32 j = j_begin + tid; j < j_end; j += TREE_IDX_THREADS) {
            tree_store_f32_or_bf16(out_ptr, out_row + u64(j), neg, y_bf16);
        }
        return;
    }

    __shared__ float s_q[TREE_IDX_MAX_Q];
    __shared__ float s_w[TREE_IDX_MAX_W];

    u64 q_total = u64(heads) * u64(dim);
    if (q_total > u64(TREE_IDX_MAX_Q) || heads > TREE_IDX_MAX_W) return;
    u64 q_row_base = u64(row) * q_total;
    u64 w_row_base = u64(row) * u64(heads);

    for (u64 idx = u64(tid); idx < q_total; idx += u64(TREE_IDX_THREADS)) {
        s_q[idx] = tree_load_f32_or_bf16(q_ptr, q_row_base + idx, q_bf16);
    }
    for (u32 h = tid; h < heads; h += TREE_IDX_THREADS) {
        s_w[h] = tree_load_f32_or_bf16(w_ptr, w_row_base + u64(h), w_bf16);
    }
    __syncthreads();

    for (u32 j = j_begin + warp; j < j_end; j += 4u) {
        if (!tree_key_visible(j, 0u, live_keys, base, anc_mask)) {
            if (lane == 0u) tree_store_f32_or_bf16(out_ptr, out_row + u64(j), neg, y_bf16);
            continue;
        }
        bool is_host = false;
        u64 k_row = tree_kv_row_tier(page_table, slot, j, context, page_shift, is_host);
        const void* k_src = tree_tier_ptr(k_ptr, k_host, is_host);
        u64 k_base = k_row * u64(dim);
        float score = 0.0f;
        if (dim <= 128u) {
            float kv[4];
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                u32 d = lane + i * 32u;
                kv[i] = (d < dim) ? tree_load_kv<KV_FMT>(k_src, k_base + u64(d)) : 0.0f;
            }
            for (u32 h = 0u; h < heads; h++) {
                const float* qh = s_q + u64(h) * u64(dim);
                float dot = 0.0f;
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    u32 d = lane + i * 32u;
                    if (d < dim) dot = fmaf(qh[d], kv[i], dot);
                }
                score = fmaf(fmaxf(tree_warp_sum(dot), 0.0f), s_w[h], score);
            }
        } else {
            for (u32 h = 0u; h < heads; h++) {
                const float* qh = s_q + u64(h) * u64(dim);
                float dot = 0.0f;
                for (u32 d = lane; d < dim; d += 32u) {
                    dot = fmaf(qh[d], tree_load_kv<KV_FMT>(k_src, k_base + u64(d)), dot);
                }
                score = fmaf(fmaxf(tree_warp_sum(dot), 0.0f), s_w[h], score);
            }
        }
        if (lane == 0u) tree_store_f32_or_bf16(out_ptr, out_row + u64(j), score, y_bf16);
    }
}

}  // namespace

#define DEFINE_TREE_IDX(NAME, FMT)                                                        \
    extern "C" __global__ __launch_bounds__(TREE_IDX_THREADS, TREE_IDX_MIN_BLOCKS) void   \
    NAME(const void* q, const void* k, const void* k_host, const void* w,                 \
         const u32* slots, const u32* tree_meta, void* out, u32 rows, u32 out_keys,       \
         u32 live_keys, u32 context, u32 heads, u32 dim, u32 tile_keys,                   \
         const u32* page_table, u32 page_shift, u32 q_bf16, u32 w_bf16, u32 y_bf16) {     \
        tree_indexer_body<FMT>(                                                           \
            q, k, k_host, w, slots, tree_meta, out, rows, out_keys, live_keys, context,   \
            heads, dim, tile_keys, page_table, page_shift, q_bf16, w_bf16, y_bf16);       \
    }

DEFINE_TREE_IDX(tree_indexer_fp8, 0u)
DEFINE_TREE_IDX(tree_indexer_bf16, 1u)
DEFINE_TREE_IDX(tree_indexer_f32, 2u)

extern "C" __global__ __launch_bounds__(TREE_CAUSAL_THREADS, TREE_CAUSAL_MIN_BLOCKS) void
tree_causal_mask(const void* x_ptr, const u32* tree_meta, void* out_ptr, u64 len,
                 u32 width, u32 x_bf16, u32 y_bf16) {
    u64 idx = u64(blockIdx.x) * u64(blockDim.x) + u64(threadIdx.x);
    u64 step = u64(gridDim.x) * u64(blockDim.x);
    float neg = tree_neg_inf();
    for (u64 i = idx; i < len; i += step) {
        u32 row = u32(i / u64(width));
        u32 col = u32(i - u64(row) * u64(width));
        u32 base = 0u;
        u64 anc_mask = 0ull;
        tree_meta_load(tree_meta, row, base, anc_mask);
        float v = tree_key_visible(col, 0u, width, base, anc_mask)
                      ? tree_load_f32_or_bf16(x_ptr, i, x_bf16)
                      : neg;
        tree_store_f32_or_bf16(out_ptr, i, v, y_bf16);
    }
}

#endif
