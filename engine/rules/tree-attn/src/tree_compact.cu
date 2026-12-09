// Snapshot KV compaction for accepted tree paths.

#include "tree_common.cuh"

#if defined(TESSERA_CUDA)

extern "C" __global__ __launch_bounds__(TREE_COMPACT_THREADS, TREE_COMPACT_MIN_BLOCKS) void
tree_kv_compact(const u32* slots, const u32* src_pos, const u32* dst_pos, u8* kept,
                u8* kept_host, u32* out_dst, u32 rows, u32 context, u32 row_bytes,
                const u32* page_table, u32 page_shift) {
    u32 tid = threadIdx.x;
    if (blockIdx.x == 0u) {
        for (u32 r = tid; r < rows; r += TREE_COMPACT_THREADS) {
            out_dst[r] = dst_pos[r];
        }
    }
    if (rows == 0u || rows > TREE_COMPACT_MAX_ROWS) return;

    __shared__ alignas(16) u8 s_buf[TREE_COMPACT_MAX_ROWS][256];

    u32 col_base = blockIdx.x * 256u + tid * 4u;
    bool full_word = (col_base + 4u <= row_bytes) && ((row_bytes & 3u) == 0u);

    // Phase 1: snapshot every source row before writing destinations.
    for (u32 r = 0u; r < rows; r++) {
        u32 slot = slots[r];
        if (slot == 0xFFFFFFFFu) continue;
        bool is_host = false;
        u64 src_row = tree_kv_row_tier(page_table, slot, src_pos[r], context, page_shift, is_host);
        const u8* src_base = tree_tier_ptr_mut(kept, kept_host, is_host);
        u64 src_off = src_row * u64(row_bytes) + u64(col_base);
        if (full_word) {
            u32 word = *reinterpret_cast<const u32*>(src_base + src_off);
            *reinterpret_cast<u32*>(&s_buf[r][tid * 4u]) = word;
        } else {
#pragma unroll
            for (u32 b = 0u; b < 4u; b++) {
                if (col_base + b < row_bytes) {
                    s_buf[r][tid * 4u + b] = src_base[src_off + u64(b)];
                }
            }
        }
    }
    __syncthreads();

    // Phase 2: commit snapshot rows to their destination slots.
    for (u32 r = 0u; r < rows; r++) {
        u32 slot = slots[r];
        if (slot == 0xFFFFFFFFu) continue;
        bool is_host = false;
        u64 dst_row = tree_kv_row_tier(page_table, slot, dst_pos[r], context, page_shift, is_host);
        u8* dst_base = tree_tier_ptr_mut(kept, kept_host, is_host);
        u64 dst_off = dst_row * u64(row_bytes) + u64(col_base);
        if (full_word) {
            u32 word = *reinterpret_cast<const u32*>(&s_buf[r][tid * 4u]);
            *reinterpret_cast<u32*>(dst_base + dst_off) = word;
        } else {
#pragma unroll
            for (u32 b = 0u; b < 4u; b++) {
                if (col_base + b < row_bytes) {
                    dst_base[dst_off + u64(b)] = s_buf[r][tid * 4u + b];
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(TREE_COMPACT_THREADS, TREE_COMPACT_MIN_BLOCKS) void
tree_kv_compact_read(const u32* slots, const u32* src_pos, const u8* kept,
                     const u8* kept_host, u8* scratch, u32 rows, u32 context,
                     u32 row_bytes, const u32* page_table, u32 page_shift) {
    u32 col = blockIdx.x * TREE_COMPACT_THREADS + threadIdx.x;
    if (col >= row_bytes) return;
    for (u32 r = 0u; r < rows; r++) {
        u32 slot = slots[r];
        if (slot == 0xFFFFFFFFu) continue;
        bool is_host = false;
        u64 src_row = tree_kv_row_tier(page_table, slot, src_pos[r], context, page_shift, is_host);
        const u8* src_base = static_cast<const u8*>(tree_tier_ptr(kept, kept_host, is_host));
        scratch[u64(r) * u64(row_bytes) + u64(col)] = src_base[src_row * u64(row_bytes) + u64(col)];
    }
}

extern "C" __global__ __launch_bounds__(TREE_COMPACT_THREADS, TREE_COMPACT_MIN_BLOCKS) void
tree_kv_compact_write(const u32* slots, const u32* dst_pos, const u8* scratch, u8* kept,
                      u8* kept_host, u32* out_dst, u32 rows, u32 context, u32 row_bytes,
                      const u32* page_table, u32 page_shift) {
    u32 tid = threadIdx.x;
    if (blockIdx.x == 0u) {
        for (u32 r = tid; r < rows; r += TREE_COMPACT_THREADS) {
            out_dst[r] = dst_pos[r];
        }
    }
    u32 col = blockIdx.x * TREE_COMPACT_THREADS + tid;
    if (col >= row_bytes) return;
    for (u32 r = 0u; r < rows; r++) {
        u32 slot = slots[r];
        if (slot == 0xFFFFFFFFu) continue;
        bool is_host = false;
        u64 dst_row = tree_kv_row_tier(page_table, slot, dst_pos[r], context, page_shift, is_host);
        u8* dst_base = tree_tier_ptr_mut(kept, kept_host, is_host);
        dst_base[dst_row * u64(row_bytes) + u64(col)] = scratch[u64(r) * u64(row_bytes) + u64(col)];
    }
}

#endif
