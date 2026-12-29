// Row groups of the shared attends.

#include "gqa256_fp8.cuh"

#if defined(TESSERA_CUDA)

template <u32 R>
static __device__ __forceinline__ u32 share_init_slots(
    const u32* slots, u32 r_base, u32 rows, u32 queries, u32 ragged, u32 out_slot[R],
    u32* out_lslot = nullptr) {
    u32 n_ls = 0u;
#pragma unroll
    for (u32 ri = 0u; ri < R; ri++) {
        u32 r = r_base + ri;
        if (r < rows) {
            u32 sl = (ragged != 0u) ? slots[r] : (r / queries);
            u32 found = n_ls;
            for (u32 j = 0u; j < n_ls; j++) {
                if (out_slot[j] == sl) { found = j; break; }
            }
            if (found == n_ls) out_slot[n_ls++] = sl;
            if (out_lslot != nullptr) out_lslot[ri] = found;
        } else if (out_lslot != nullptr) {
            out_lslot[ri] = 0xFFFFFFFFu;
        }
    }
    return n_ls;
}

// Places this block. Returns false when it has no keys.
template <u32 R, u32 THREADS, typename Smem>
static __device__ __forceinline__ bool gqa_share_place(
    const u32* prep_buf, const u32* slots, mma::y_t* out, u32 rows, u32 queries,
    u32 keys, u32 heads, u32 kv_heads, u32 ragged, u32 splits, u32 tid, Smem& sm) {
    u32 split = blockIdx.x;
    if (rows == 0u || split >= splits) return false;
    u32 gqa = heads / kv_heads, per_kv = (gqa + 7u) >> 3u;
    u32 n_groups = (rows + R - 1u) / R;
    u32 kv_head, gb, h_sub;
    // Group by KV head above 16 MB.
    if (u64(kv_heads) * u64(keys) > 32768ull) {
        u32 per_kv_blk = n_groups * per_kv;
        kv_head = blockIdx.y / per_kv_blk;
        if (kv_head >= kv_heads) return false;
        u32 rem = blockIdx.y - kv_head * per_kv_blk;
        gb = rem / per_kv;
        h_sub = (rem - gb * per_kv) << 3u;
    } else {
        u32 kg_groups = kv_heads * per_kv;
        gb = blockIdx.y / kg_groups;
        if (gb >= n_groups) return false;
        u32 kg = blockIdx.y - gb * kg_groups;
        kv_head = kg / per_kv;
        h_sub = (kg - kv_head * per_kv) << 3u;
    }
    u32 group = (n_groups - 1u) - gb;
    u32 r_base = group * R;
    u32 h0 = kv_head * gqa + h_sub;
    u32 nh = (gqa - h_sub < 8u) ? (gqa - h_sub) : 8u;
    TESSERA_PDL_WAIT();
    u32 n_blks = prep_buf[group];
    u32 total_tiles = (n_blks + 7u) >> 3u;
    u32 per_split = (total_tiles + splits - 1u) / splits;
    u32 t_begin = split * per_split;
    u32 split_tiles = (t_begin < total_tiles)
        ? ((total_tiles - t_begin < per_split) ? (total_tiles - t_begin) : per_split)
        : 0u;
    if (split_tiles == 0u) {
        TESSERA_PDL_GO();
#pragma unroll
        for (u32 ri = 0u; ri < R; ri++) {
            u32 r = r_base + ri;
            if (r < rows) {
                attn_store_empty<256u, 260u, THREADS>(
                    out, nullptr, 0u, r, heads, h0, nh, split, splits, tid);
            }
        }
        return false;
    }
    if (tid == 0u) {
        share_init_slots<R>(slots, r_base, rows, queries, ragged, sm.slot);
        sm.r_base = r_base; sm.h0 = h0; sm.nh = nh; sm.kv_head = kv_head;
        sm.n_blks = n_blks; sm.t_begin = t_begin; sm.split_tiles = split_tiles;
    }
    return true;
}

#endif
