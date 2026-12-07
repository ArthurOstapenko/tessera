#include <tessera/1/core>
#if defined(TESSERA_CUDA)
using namespace tessera;
namespace {
static __device__ __forceinline__ u32 r2_bucket_of(u32 raw, u32 first, u32 count) {
    return (raw >= first && raw - first < count) ? (raw - first) : count;
}

static __device__ __forceinline__ u32 r2_warp_scan(u32 v, u32 lane) {
#pragma unroll
    for (u32 step = 1u; step < 32u; step <<= 1u) {
        u32 prev = __shfl_up_sync(0xFFFFFFFFu, v, step);
        if (lane >= step) v += prev;
    }
    return v;
}

static __device__ __forceinline__ void r2_block_excl_pair(
    u32 c, u32 nt, u32 warp, u32 lane, u32* w_c, u32* w_t,
    u32& c_pre, u32& t_pre, u32& c_sum, u32& t_sum) {
    u32 c_in = r2_warp_scan(c, lane), t_in = r2_warp_scan(nt, lane);
    if (lane == 31u) { w_c[warp] = c_in; w_t[warp] = t_in; }
    prim::block_sync();
    if (warp == 0u) {
        u32 vc = (lane < 8u) ? w_c[lane] : 0u, vt = (lane < 8u) ? w_t[lane] : 0u;
#pragma unroll
        for (u32 step = 1u; step < 8u; step <<= 1u) {
            u32 pc = __shfl_up_sync(0xFFFFFFFFu, vc, step), pt = __shfl_up_sync(0xFFFFFFFFu, vt, step);
            if (lane >= step) { vc += pc; vt += pt; }
        }
        if (lane < 8u) { w_c[lane] = vc; w_t[lane] = vt; }
    }
    prim::block_sync();
    c_pre = ((warp > 0u) ? w_c[warp - 1u] : 0u) + c_in - c;
    t_pre = ((warp > 0u) ? w_t[warp - 1u] : 0u) + t_in - nt;
    c_sum = w_c[7]; t_sum = w_t[7];
}

}  // namespace

// Groups routed expert picks into fixed-height row tiles.
template <bool SMEM>
static __device__ __forceinline__ void r2_pf_group_run(
    const u32* ids, u32* meta, u32* tiles, u32* order, u32* smem_buf, u32* warp_c, u32* warp_t,
    u32 rows, u32 count, u32 first, u32 bm, u32 buckets, u32 tid, u32 warp, u32 lane) {
    u32 *hist = SMEM ? smem_buf : (order + rows), *write_pos = hist + buckets;
    for (u32 b = tid; b < buckets; b += 256u) hist[b] = 0u;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += 256u) atomicAdd(hist + r2_bucket_of(ids[r], first, count), 1u);
    prim::block_sync();
    u32 row_base = 0u, tile_base = 0u;
    for (u32 chunk = 0u; chunk < buckets; chunk += 256u) {
        u32 b = chunk + tid, n_rows = (b < buckets) ? hist[b] : 0u;
        u32 n_tiles = (n_rows > 0u) ? ((n_rows + bm - 1u) / bm) : 0u, c_pre, t_pre, c_sum, t_sum;
        r2_block_excl_pair(n_rows, n_tiles, warp, lane, warp_c, warp_t, c_pre, t_pre, c_sum, t_sum);
        if (b < buckets) {
            u32 start = row_base + c_pre; write_pos[b] = start;
            for (u32 i = 0u; i < n_tiles; i++) {
                u32 off = i * bm, *dst = tiles + 3u * (tile_base + t_pre + i);
                dst[0] = b; dst[1] = start + off; dst[2] = min(bm, n_rows - off);
            }
        }
        row_base += c_sum; tile_base += t_sum;
        if (chunk + 256u < buckets) prim::block_sync();
    }
    if (tid == 0u) meta[0] = tile_base;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += 256u) order[atomicAdd(write_pos + r2_bucket_of(ids[r], first, count), 1u)] = r;
}

#define R2_GROUP_THREADS 256
#ifdef R2_PF_GROUP_BLK
#define R2_PF_GROUP_BOUNDS __launch_bounds__(R2_GROUP_THREADS, R2_PF_GROUP_BLK)
#else
#define R2_PF_GROUP_BOUNDS __launch_bounds__(R2_GROUP_THREADS)
#endif
extern "C" __global__ R2_PF_GROUP_BOUNDS void r2_pf_group(
    const u32* ids, u32* meta, u32 rows, u32 count, u32 first, u32 bm) {
    TESSERA_PDL();
    __shared__ u32 smem_buf[2048], warp_c[8], warp_t[8];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, buckets = count + 1u;
    u32 max_t = min(rows, (rows / bm) + buckets), *tiles = meta + 1u, *order = tiles + 3u * max_t;
    if (buckets <= 1024u) r2_pf_group_run<true>(ids, meta, tiles, order, smem_buf, warp_c, warp_t, rows, count, first, bm, buckets, tid, warp, lane);
    else r2_pf_group_run<false>(ids, meta, tiles, order, smem_buf, warp_c, warp_t, rows, count, first, bm, buckets, tid, warp, lane);
}

#endif
