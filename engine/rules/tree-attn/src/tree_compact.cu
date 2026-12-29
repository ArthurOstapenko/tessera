// Snapshot KV compaction for accepted tree paths.

#include "tree_common.cuh"

#if defined(TESSERA_CUDA)

#ifndef TREE_COMPACT_VEC
#define TREE_COMPACT_VEC 1
#endif
#ifndef TREE_COMPACT_TILE
#define TREE_COMPACT_TILE 32
#endif
#ifndef TREE_COMPACT_WARPS
#define TREE_COMPACT_WARPS 4
#endif

#if TREE_COMPACT_VEC

#define TC_THREADS (TREE_COMPACT_WARPS * 32)
#define TC_V16 (TREE_COMPACT_TILE / 16)
#define TC_R_STRIDE (TC_THREADS / TC_V16)

namespace {

TESSERA_FN u8* tc_bcast_ptr(u8* ptr, u32 lane) {
    u64 v = (lane == 0u) ? reinterpret_cast<u64>(ptr) : 0ull;
    u32 lo = __shfl_sync(0xFFFFFFFFu, u32(v), 0);
    u32 hi = __shfl_sync(0xFFFFFFFFu, u32(v >> 32u), 0);
    return reinterpret_cast<u8*>(u64(lo) | (u64(hi) << 32u));
}

TESSERA_FN void tc_copy_chunk(u8* dst, const u8* src, u32 col0, u32 row_bytes, u32 lane) {
    bool fast16 = ((row_bytes & 15u) == 0u) &&
                  (((reinterpret_cast<u64>(src) | reinterpret_cast<u64>(dst)) & 15ull) == 0ull);
    if (fast16) {
        u32 col = col0 + (lane << 4u);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (col < row_bytes) v = *reinterpret_cast<const uint4*>(src + col);
        TESSERA_PDL_GO();
        if (col < row_bytes) *reinterpret_cast<uint4*>(dst + col) = v;
    } else {
        for (u32 off = lane; off < 512u; off += 32u) {
            u32 col = col0 + off;
            u8 b = (col < row_bytes) ? src[col] : 0u;
            if (off + 32u >= 512u) TESSERA_PDL_GO();
            if (col < row_bytes) dst[col] = b;
        }
    }
}

TESSERA_FN u8* tc_resolve_row_ptr(
    const u32* slots, const u32* pos, u8* kept, u8* kept_host, u32 r, u32 context, u32 row_bytes,
    const u32* page_table, u32 page_shift, u32 lane) {
    u8* p = nullptr;
    if (lane == 0u) {
        u32 slot = slots[r];
        if (slot != 0xFFFFFFFFu) {
            bool is_host = false;
            u64 row = tree_kv_row_tier(page_table, slot, pos[r], context, page_shift, is_host);
            p = tree_tier_ptr_mut(kept, kept_host, is_host) + row * u64(row_bytes);
        }
    }
    return tc_bcast_ptr(p, lane);
}

}  // namespace

extern "C" __global__ __launch_bounds__(TC_THREADS, TREE_COMPACT_MIN_BLOCKS) void
tree_kv_compact(const u32* slots, const u32* src_pos, const u32* dst_pos, u8* kept,
                u8* kept_host, u32* out_dst, u32 rows, u32 context, u32 row_bytes,
                const u32* page_table, u32 page_shift) {
    u32 tid = threadIdx.x;
    TESSERA_PDL_WAIT();
    if (blockIdx.x == 0u) {
        for (u32 r = tid; r < rows; r += TC_THREADS) out_dst[r] = dst_pos[r];
    }
    if (rows == 0u || rows > TREE_COMPACT_MAX_ROWS) { TESSERA_PDL_GO(); return; }

    __shared__ alignas(16) u8 s_buf[TREE_COMPACT_MAX_ROWS][TREE_COMPACT_TILE];
    __shared__ u8* s_src[TREE_COMPACT_MAX_ROWS];
    __shared__ u8* s_dst[TREE_COMPACT_MAX_ROWS];

    for (u32 r = tid; r < rows; r += TC_THREADS) {
        u32 slot = slots[r];
        u32 sp = src_pos[r];
        u32 dp = dst_pos[r];
        if (slot == 0xFFFFFFFFu || sp == dp) {
            s_src[r] = nullptr;
            s_dst[r] = nullptr;
        } else {
            bool hs = false, hd = false;
            u64 sr = tree_kv_row_tier(page_table, slot, sp, context, page_shift, hs);
            u64 dr = tree_kv_row_tier(page_table, slot, dp, context, page_shift, hd);
            if (sr == dr && hs == hd) {
                s_src[r] = nullptr;
                s_dst[r] = nullptr;
            } else {
                s_src[r] = tree_tier_ptr_mut(kept, kept_host, hs) + sr * u64(row_bytes);
                s_dst[r] = tree_tier_ptr_mut(kept, kept_host, hd) + dr * u64(row_bytes);
            }
        }
    }
    __syncthreads();

    u32 col0 = blockIdx.x * u32(TREE_COMPACT_TILE);
    bool fast16 = ((row_bytes & 15u) == 0u) && ((reinterpret_cast<u64>(kept) & 15ull) == 0ull) &&
                  (kept_host == nullptr || (reinterpret_cast<u64>(kept_host) & 15ull) == 0ull);

    if (fast16) {
        u32 c16 = tid & u32(TC_V16 - 1);
        u32 r_lane = tid / u32(TC_V16);
        u32 col = col0 + (c16 << 4u);
        if (col < row_bytes) {
            for (u32 r = r_lane; r < rows; r += u32(TC_R_STRIDE)) {
                u8* sp = s_src[r];
                if (sp != nullptr) {
                    *reinterpret_cast<uint4*>(&s_buf[r][c16 << 4u]) =
                        *reinterpret_cast<const uint4*>(sp + col);
                }
            }
        }
        __syncthreads();
        TESSERA_PDL_GO();
        if (col < row_bytes) {
            for (u32 r = r_lane; r < rows; r += u32(TC_R_STRIDE)) {
                u8* dp = s_dst[r];
                if (dp != nullptr) {
                    *reinterpret_cast<uint4*>(dp + col) =
                        *reinterpret_cast<const uint4*>(&s_buf[r][c16 << 4u]);
                }
            }
        }
        return;
    }

    for (u32 r = 0u; r < rows; r++) {
        u8* sp = s_src[r];
        if (sp == nullptr) continue;
        for (u32 c = tid; c < u32(TREE_COMPACT_TILE); c += TC_THREADS) {
            if (col0 + c < row_bytes) s_buf[r][c] = sp[col0 + c];
        }
    }
    __syncthreads();
    TESSERA_PDL_GO();
    for (u32 r = 0u; r < rows; r++) {
        u8* dp = s_dst[r];
        if (dp == nullptr) continue;
        for (u32 c = tid; c < u32(TREE_COMPACT_TILE); c += TC_THREADS) {
            if (col0 + c < row_bytes) dp[col0 + c] = s_buf[r][c];
        }
    }
}

extern "C" __global__ __launch_bounds__(TC_THREADS, TREE_COMPACT_MIN_BLOCKS) void
tree_kv_compact_read(const u32* slots, const u32* src_pos, const u8* kept,
                     const u8* kept_host, u8* scratch, u32 rows, u32 context,
                     u32 row_bytes, const u32* page_table, u32 page_shift) {
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 r = blockIdx.y * u32(TREE_COMPACT_WARPS) + warp;
    if (r >= rows) { TESSERA_PDL_GO(); return; }
    TESSERA_PDL_WAIT();
    u8* src_p = tc_resolve_row_ptr(
        slots, src_pos, const_cast<u8*>(kept), const_cast<u8*>(kept_host), r, context, row_bytes,
        page_table, page_shift, lane);
    if (src_p == nullptr) { TESSERA_PDL_GO(); return; }
    tc_copy_chunk(scratch + u64(r) * u64(row_bytes), src_p, blockIdx.x * 512u, row_bytes, lane);
}

extern "C" __global__ __launch_bounds__(TC_THREADS, TREE_COMPACT_MIN_BLOCKS) void
tree_kv_compact_write(const u32* slots, const u32* dst_pos, const u8* scratch, u8* kept,
                      u8* kept_host, u32* out_dst, u32 rows, u32 context, u32 row_bytes,
                      const u32* page_table, u32 page_shift) {
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 r = blockIdx.y * u32(TREE_COMPACT_WARPS) + warp;
    if (r >= rows) { TESSERA_PDL_GO(); return; }
    TESSERA_PDL_WAIT();
    if (blockIdx.x == 0u && lane == 0u) out_dst[r] = dst_pos[r];
    u8* dst_p = tc_resolve_row_ptr(
        slots, dst_pos, kept, kept_host, r, context, row_bytes, page_table, page_shift, lane);
    if (dst_p == nullptr) { TESSERA_PDL_GO(); return; }
    tc_copy_chunk(dst_p, scratch + u64(r) * u64(row_bytes), blockIdx.x * 512u, row_bytes, lane);
}

#else

extern "C" __global__ __launch_bounds__(TREE_COMPACT_THREADS, TREE_COMPACT_MIN_BLOCKS) void
tree_kv_compact(const u32* slots, const u32* src_pos, const u32* dst_pos, u8* kept,
                u8* kept_host, u32* out_dst, u32 rows, u32 context, u32 row_bytes,
                const u32* page_table, u32 page_shift) {
    u32 tid = threadIdx.x;
    TESSERA_PDL_WAIT();
    if (blockIdx.x == 0u) {
        for (u32 r = tid; r < rows; r += TREE_COMPACT_THREADS) out_dst[r] = dst_pos[r];
    }
    if (rows == 0u || rows > TREE_COMPACT_MAX_ROWS) { TESSERA_PDL_GO(); return; }

    __shared__ alignas(16) u8 s_buf[TREE_COMPACT_MAX_ROWS][256];
    u32 col_base = blockIdx.x * 256u + tid * 4u;
    bool full_word = (col_base + 4u <= row_bytes) && ((row_bytes & 3u) == 0u);

    for (u32 r = 0u; r < rows; r++) {
        u32 slot = slots[r];
        if (slot == 0xFFFFFFFFu) continue;
        bool is_host = false;
        u64 src_row = tree_kv_row_tier(page_table, slot, src_pos[r], context, page_shift, is_host);
        const u8* src_base = tree_tier_ptr_mut(kept, kept_host, is_host);
        u64 src_off = src_row * u64(row_bytes) + u64(col_base);
        if (full_word) {
            *reinterpret_cast<u32*>(&s_buf[r][tid * 4u]) = *reinterpret_cast<const u32*>(src_base + src_off);
        } else {
#pragma unroll
            for (u32 b = 0u; b < 4u; b++) {
                if (col_base + b < row_bytes) s_buf[r][tid * 4u + b] = src_base[src_off + u64(b)];
            }
        }
    }
    __syncthreads();
    TESSERA_PDL_GO();

    for (u32 r = 0u; r < rows; r++) {
        u32 slot = slots[r];
        if (slot == 0xFFFFFFFFu) continue;
        bool is_host = false;
        u64 dst_row = tree_kv_row_tier(page_table, slot, dst_pos[r], context, page_shift, is_host);
        u8* dst_base = tree_tier_ptr_mut(kept, kept_host, is_host);
        u64 dst_off = dst_row * u64(row_bytes) + u64(col_base);
        if (full_word) {
            *reinterpret_cast<u32*>(dst_base + dst_off) = *reinterpret_cast<const u32*>(&s_buf[r][tid * 4u]);
        } else {
#pragma unroll
            for (u32 b = 0u; b < 4u; b++) {
                if (col_base + b < row_bytes) dst_base[dst_off + u64(b)] = s_buf[r][tid * 4u + b];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(TREE_COMPACT_THREADS, TREE_COMPACT_MIN_BLOCKS) void
tree_kv_compact_read(const u32* slots, const u32* src_pos, const u8* kept,
                     const u8* kept_host, u8* scratch, u32 rows, u32 context,
                     u32 row_bytes, const u32* page_table, u32 page_shift) {
    u32 col = blockIdx.x * TREE_COMPACT_THREADS + threadIdx.x;
    if (col >= row_bytes) { TESSERA_PDL_GO(); return; }
    TESSERA_PDL_WAIT();
    for (u32 r = 0u; r < rows; r++) {
        u32 slot = slots[r];
        if (slot == 0xFFFFFFFFu) { if (r + 1u == rows) TESSERA_PDL_GO(); continue; }
        bool is_host = false;
        u64 src_row = tree_kv_row_tier(page_table, slot, src_pos[r], context, page_shift, is_host);
        const u8* src_base = static_cast<const u8*>(tree_tier_ptr(kept, kept_host, is_host));
        u8 v = src_base[src_row * u64(row_bytes) + u64(col)];
        if (r + 1u == rows) TESSERA_PDL_GO();
        scratch[u64(r) * u64(row_bytes) + u64(col)] = v;
    }
    if (rows == 0u) TESSERA_PDL_GO();
}

extern "C" __global__ __launch_bounds__(TREE_COMPACT_THREADS, TREE_COMPACT_MIN_BLOCKS) void
tree_kv_compact_write(const u32* slots, const u32* dst_pos, const u8* scratch, u8* kept,
                      u8* kept_host, u32* out_dst, u32 rows, u32 context, u32 row_bytes,
                      const u32* page_table, u32 page_shift) {
    u32 tid = threadIdx.x;
    TESSERA_PDL_WAIT();
    if (blockIdx.x == 0u) {
        for (u32 r = tid; r < rows; r += TREE_COMPACT_THREADS) out_dst[r] = dst_pos[r];
    }
    u32 col = blockIdx.x * TREE_COMPACT_THREADS + tid;
    if (col >= row_bytes) { TESSERA_PDL_GO(); return; }
    for (u32 r = 0u; r < rows; r++) {
        u32 slot = slots[r];
        if (slot == 0xFFFFFFFFu) { if (r + 1u == rows) TESSERA_PDL_GO(); continue; }
        bool is_host = false;
        u64 dst_row = tree_kv_row_tier(page_table, slot, dst_pos[r], context, page_shift, is_host);
        u8* dst_base = tree_tier_ptr_mut(kept, kept_host, is_host);
        u8 v = scratch[u64(r) * u64(row_bytes) + u64(col)];
        if (r + 1u == rows) TESSERA_PDL_GO();
        dst_base[dst_row * u64(row_bytes) + u64(col)] = v;
    }
    if (rows == 0u) TESSERA_PDL_GO();
}

#endif

#endif
