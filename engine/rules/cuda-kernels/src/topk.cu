// Split-width CUDA radix top-k for wide rows.
#include <tessera/1/core>

using namespace tessera;

// The rule defines each TOPK_ name this text reads.
#if defined(TESSERA_CUDA)

constexpr u32 TOPK_WARPS = TOPK_THREADS / 32u;
constexpr u32 TOPK_HDR = 4u + 2u * TOPK_MAX_SPLITS;
constexpr u32 TOPK_ROW_EQ_MAX = TOPK_ROW_BUF / 2u;

static __device__ __forceinline__ u32 topk_float_key(float v) {
    u32 b = __float_as_uint(v);
    u32 mag = b & 0x7fffffffu;
    bool valid = (mag <= 0x7f800000u) && (b != 0xff800000u);
    u32 ord = (mag == 0u) ? 0x80000000u : ((b & 0x80000000u) ? ~b : (b ^ 0x80000000u));
    return valid ? ord : 0u;
}

static __device__ __forceinline__ void topk_split_bounds(u32 width, u32 splits, u32 s, u32& lo, u32& hi) {
    u32 per = (((width + splits - 1u) / splits) + 3u) & ~3u;
    lo = s * per;
    if (lo > width) lo = width;
    hi = lo + per;
    if (hi > width) hi = width;
}

static __device__ __forceinline__ u32 topk_cand_stride(u32 k) {
    return TOPK_HDR + 2u * k + 2u * TOPK_CAND_CAP;
}

static __device__ __forceinline__ void topk_hist_bin(u32* sm_hist, u32 d, u32& run_b, u32& run_c) {
    if (d == run_b) {
        run_c += 1u;
    } else {
        if (run_c > 0u) atomicAdd(sm_hist + run_b, run_c);
        run_b = d;
        run_c = 1u;
    }
}

static __device__ __forceinline__ void topk_hist_emit(u32* sm_hist, u32 key, u32& run_b, u32& run_c) {
    if (key == 0u) return;
    topk_hist_bin(sm_hist, key >> 21u, run_b, run_c);
}

static __device__ __forceinline__ void topk_hist_span(
    const float* xr, u32 lo, u32 hi, u32* sm_hist, u32 tid) {
    u32 run_b = TOPK_BINS, run_c = 0u;
    if ((reinterpret_cast<u64>(xr) & 15ull) == 0ull) {
        u32 lo4 = lo >> 2u, hi4 = hi >> 2u;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        for (u32 q = lo4 + tid; q < hi4; q += TOPK_THREADS) {
            float4 v = __ldg(xr4 + q);
            topk_hist_emit(sm_hist, topk_float_key(v.x), run_b, run_c);
            topk_hist_emit(sm_hist, topk_float_key(v.y), run_b, run_c);
            topk_hist_emit(sm_hist, topk_float_key(v.z), run_b, run_c);
            topk_hist_emit(sm_hist, topk_float_key(v.w), run_b, run_c);
        }
        u32 tail = hi4 << 2u;
        if (tail + tid < hi) {
            topk_hist_emit(sm_hist, topk_float_key(__ldg(xr + tail + tid)), run_b, run_c);
        }
    } else {
        for (u32 i = lo + tid; i < hi; i += TOPK_THREADS) {
            topk_hist_emit(sm_hist, topk_float_key(__ldg(xr + i)), run_b, run_c);
        }
    }
    if (run_c > 0u) atomicAdd(sm_hist + run_b, run_c);
}

static __device__ __forceinline__ void topk_masked_key(
    u32* sm_hist, u32 key, u32 pfx, u32 msk, u32 shift, u32 bmask,
    u32& run_b, u32& run_c, u32& bmin, u32& bmax) {
    if (key != 0u && (key & msk) == pfx) {
        if (key < bmin) bmin = key;
        if (key > bmax) bmax = key;
        topk_hist_bin(sm_hist, (key >> shift) & bmask, run_b, run_c);
    }
}

static __device__ __forceinline__ void topk_hist_masked(
    const float* xr, u32 width, bool aligned, u32* sm_hist, u32 pfx, u32 msk,
    u32 shift, u32 bmask, u32 tid, u32& bmin, u32& bmax) {
    u32 run_b = TOPK_BINS, run_c = 0u;
    if (aligned) {
        u32 w4 = width >> 2u;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        for (u32 q = tid; q < w4; q += TOPK_THREADS) {
            float4 v = __ldg(xr4 + q);
            topk_masked_key(sm_hist, topk_float_key(v.x), pfx, msk, shift, bmask, run_b, run_c, bmin, bmax);
            topk_masked_key(sm_hist, topk_float_key(v.y), pfx, msk, shift, bmask, run_b, run_c, bmin, bmax);
            topk_masked_key(sm_hist, topk_float_key(v.z), pfx, msk, shift, bmask, run_b, run_c, bmin, bmax);
            topk_masked_key(sm_hist, topk_float_key(v.w), pfx, msk, shift, bmask, run_b, run_c, bmin, bmax);
        }
        u32 tail = w4 << 2u;
        if (tail + tid < width) {
            topk_masked_key(
                sm_hist, topk_float_key(__ldg(xr + tail + tid)), pfx, msk, shift, bmask, run_b, run_c, bmin, bmax);
        }
    } else {
        for (u32 i = tid; i < width; i += TOPK_THREADS) {
            topk_masked_key(
                sm_hist, topk_float_key(__ldg(xr + i)), pfx, msk, shift, bmask, run_b, run_c, bmin, bmax);
        }
    }
    if (run_c > 0u) atomicAdd(sm_hist + run_b, run_c);
}

static __device__ __forceinline__ void topk_load_tile4(
    const float* xr, u32 t_base, u32 hi, bool aligned, u32 keys[4]) {
    if (aligned && t_base + 4u <= hi) {
        float4 v = __ldg(reinterpret_cast<const float4*>(xr + t_base));
        keys[0] = topk_float_key(v.x);
        keys[1] = topk_float_key(v.y);
        keys[2] = topk_float_key(v.z);
        keys[3] = topk_float_key(v.w);
    } else {
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 idx = t_base + j;
            keys[j] = (idx < hi) ? topk_float_key(__ldg(xr + idx)) : 0u;
        }
    }
}

static __device__ __forceinline__ void topk_minmax_block(
    u32 wmin, u32 wmax, u32 tid, u32 w_min[TOPK_WARPS], u32 w_max[TOPK_WARPS],
    u32& g_min, u32& g_max) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        u32 omin = __shfl_xor_sync(0xffffffffu, wmin, off);
        u32 omax = __shfl_xor_sync(0xffffffffu, wmax, off);
        if (omin < wmin) wmin = omin;
        if (omax > wmax) wmax = omax;
    }
    if ((tid & 31u) == 0u) {
        w_min[tid >> 5u] = wmin;
        w_max[tid >> 5u] = wmax;
    }
    prim::block_sync();
    if (tid == 0u) {
        u32 bmin = 0xffffffffu, bmax = 0u;
#pragma unroll
        for (u32 w = 0u; w < TOPK_WARPS; w++) {
            if (w_min[w] < bmin) bmin = w_min[w];
            if (w_max[w] > bmax) bmax = w_max[w];
        }
        g_min = bmin;
        g_max = bmax;
    }
}

// Sums `v` over each lane group into `w_sum`.
static __device__ __forceinline__ void topk_group_sums(u32 v, u32* w_sum, u32 tid) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_xor_sync(0xffffffffu, v, off);
    if ((tid & 31u) == 0u) w_sum[tid >> 5u] = v;
    prim::block_sync();
}

// The sum of each lane group's sum.
static __device__ __forceinline__ u32 topk_block_sum(const u32* w_sum) {
    u32 sum = 0u;
#pragma unroll
    for (u32 w = 0u; w < TOPK_WARPS; w++) sum += w_sum[w];
    return sum;
}

static __device__ __forceinline__ bool topk_hist_find(
    const u32* hist, u32* t_sum, u32* w_sum, u32 tid, u32 need_in,
    u32& out_fin, u32& out_b, u32& out_c, u32& out_need, u32& out_above) {
    u32 base = tid << 3u;
    u32 sum = 0u;
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) sum += hist[base + j];
    t_sum[tid] = sum;
    topk_group_sums(sum, w_sum, tid);
    if (tid != 0u) return false;
    u32 fin = topk_block_sum(w_sum);
    out_fin = fin;
    if (fin < need_in || need_in == 0u) return false;
    u32 need = need_in, above = 0u, win_w = 0u;
    for (u32 rev = 0u; rev < TOPK_WARPS; rev++) {
        u32 w = TOPK_WARPS - 1u - rev;
        u32 c = w_sum[w];
        if (need > c) { need -= c; above += c; }
        else { win_w = w; break; }
    }
    u32 wt = win_w << 5u, win_t = wt;
    for (u32 rev = 0u; rev < 32u; rev++) {
        u32 t = wt + 31u - rev;
        u32 c = t_sum[t];
        if (need > c) { need -= c; above += c; }
        else { win_t = t; break; }
    }
    u32 b_base = win_t << 3u;
    for (u32 rev = 0u; rev < 8u; rev++) {
        u32 b = b_base + 7u - rev;
        u32 c = hist[b];
        if (need > c) { need -= c; above += c; }
        else {
            out_b = b;
            out_c = c;
            out_need = need;
            out_above = above;
            return true;
        }
    }
    return false;
}

// Warp-level exclusive prefix sum for packed 16-bit counters.
static __device__ __forceinline__ u32 topk_block_scan_packed(u32 val, u32 tid, u32 sm_w[TOPK_WARPS], u32& total) {
    u32 lane = tid & 31u, warp = tid >> 5u;
    u32 x = val;
#pragma unroll
    for (u32 off = 1u; off < 32u; off <<= 1u) {
        u32 n = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += n;
    }
    if (lane == 31u) sm_w[warp] = x;
    prim::block_sync();
    u32 w_pre = 0u, tot = 0u;
#pragma unroll
    for (u32 w = 0u; w < TOPK_WARPS; w++) {
        u32 wt = sm_w[w];
        if (w < warp) w_pre += wt;
        tot += wt;
    }
    total = tot;
    return w_pre + (x - val);
}

// Stage 1: per-split 11-bit top histogram via vectorized loads.
extern "C" __global__ __launch_bounds__(TOPK_THREADS, TOPK_HIST_GROUPS) void tessera_topk_hist(
    const float* x, u32* hist_out, u32 rows, u32 width, u32 splits) {
    u32 s = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    if (row >= rows || s >= splits) return;
    __shared__ u32 sm_hist[TOPK_BINS];
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) sm_hist[j * TOPK_THREADS + tid] = 0u;
    prim::block_sync();

    u32 lo, hi;
    topk_split_bounds(width, splits, s, lo, hi);
    const float* xr = x + u64(row) * width;
    topk_hist_span(xr, lo, hi, sm_hist, tid);
    prim::block_sync();

    uint4* dst = reinterpret_cast<uint4*>(hist_out + (u64(row) * splits + s) * TOPK_BINS);
    const uint4* src = reinterpret_cast<const uint4*>(sm_hist);
    dst[tid] = src[tid];
    dst[tid + TOPK_THREADS] = src[tid + TOPK_THREADS];
}

struct TopkFilterSmem {
    u32 t_tot[TOPK_THREADS];
    u32 w_tot[TOPK_WARPS];
    u32 w_scan[TOPK_WARPS];
    u32 finite, win_t, need_at_t, b0, total_b0, my_b0_off, gt_count, my_gt_off;
};

// Stage 2: reduce histograms and filter candidates per split.
extern "C" __global__ __launch_bounds__(TOPK_THREADS, TOPK_FILTER_GROUPS) void tessera_topk_filter(
    const float* x, const u32* hist_in, u32* cand_out, u32 rows, u32 width, u32 k, u32 splits) {
    u32 s = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    if (row >= rows || s >= splits) return;
    __shared__ TopkFilterSmem sm;

    u32 b_base = tid << 3u;
    u32 tot[8] = {}, pre[8] = {};
    const u32* hrow = hist_in + u64(row) * splits * TOPK_BINS + b_base;
    for (u32 sp = 0u; sp < splits; sp++) {
        const uint4* hp = reinterpret_cast<const uint4*>(hrow + u64(sp) * TOPK_BINS);
        uint4 v0 = __ldg(hp), v1 = __ldg(hp + 1u);
        u32 c[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            tot[j] += c[j];
            if (sp < s) pre[j] += c[j];
        }
    }
    u32 sum8 = tot[0] + tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6] + tot[7];
    sm.t_tot[tid] = sum8;
    topk_group_sums(sum8, sm.w_tot, tid);

    if (tid == 0u) {
        u32 fin = topk_block_sum(sm.w_tot);
        sm.finite = fin;
        if (fin <= k) {
            sm.win_t = TOPK_THREADS;
            sm.b0 = 0u;
            sm.total_b0 = 0u;
            sm.my_b0_off = 0u;
            sm.gt_count = fin;
        } else {
            u32 need = k, win_w = 0u;
            for (u32 rev = 0u; rev < TOPK_WARPS; rev++) {
                u32 w = TOPK_WARPS - 1u - rev;
                u32 c = sm.w_tot[w];
                if (need > c) need -= c;
                else { win_w = w; break; }
            }
            u32 wt = win_w << 5u, win_t = wt;
            for (u32 rev = 0u; rev < 32u; rev++) {
                u32 t = wt + 31u - rev;
                u32 c = sm.t_tot[t];
                if (need > c) need -= c;
                else { win_t = t; break; }
            }
            sm.win_t = win_t;
            sm.need_at_t = need;
        }
    }
    prim::block_sync();

    if (tid == sm.win_t) {
        u32 need = sm.need_at_t;
        for (u32 rev = 0u; rev < 8u; rev++) {
            u32 j = 7u - rev;
            u32 c = tot[j];
            if (need > c) need -= c;
            else {
                sm.b0 = b_base + j;
                sm.total_b0 = c;
                sm.my_b0_off = pre[j];
                sm.gt_count = k - need;
                break;
            }
        }
    }
    prim::block_sync();

    u32 finite = sm.finite, b0 = sm.b0, total_b0 = sm.total_b0, gt_count = sm.gt_count;
    bool take_all = (finite <= k);
    bool keep_eq = !take_all && (total_b0 <= TOPK_CAND_CAP);
    u32 my_gt_part = 0u;
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        if (take_all || (b_base + j) > b0) my_gt_part += pre[j];
    }
    topk_group_sums(my_gt_part, sm.w_scan, tid);
    if (tid == 0u) sm.my_gt_off = topk_block_sum(sm.w_scan);
    prim::block_sync();

    u32 stride = topk_cand_stride(k);
    u32* crow = cand_out + u64(row) * stride;
    if (s == 0u && tid == 0u) {
        crow[0] = gt_count;
        crow[1] = b0;
        crow[2] = total_b0;
        crow[3] = finite;
    }
    u32* gt_idx = crow + TOPK_HDR;
    u32* gt_key = gt_idx + k;
    u32* eq_idx = gt_key + k;
    u32* eq_key = eq_idx + TOPK_CAND_CAP;

    u32 lo, hi;
    topk_split_bounds(width, splits, s, lo, hi);
    const float* xr = x + u64(row) * width;
    bool aligned = (reinterpret_cast<u64>(xr) & 15ull) == 0ull;
    u32 run_gt = sm.my_gt_off, run_eq = sm.my_b0_off;
    u32 my_b0_min = 0xffffffffu, my_b0_max = 0u;
    constexpr u32 TILE = TOPK_THREADS * 4u;
    for (u32 base = lo; base < hi; base += TILE) {
        u32 t_base = base + (tid << 2u);
        u32 keys[4];
        topk_load_tile4(xr, t_base, hi, aligned, keys);
        bool save_eq = keep_eq || (run_eq < k);
        u32 c_gt = 0u, c_eq = 0u;
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 key = keys[j];
            if (key == 0u) continue;
            if (take_all || (key >> 21u) > b0) c_gt += 1u;
            else if ((key >> 21u) == b0) {
                if (key < my_b0_min) my_b0_min = key;
                if (key > my_b0_max) my_b0_max = key;
                if (save_eq) c_eq += 1u;
            }
        }
        if (!__syncthreads_or(c_gt | c_eq)) continue;
        u32 tile_tot = 0u;
        u32 pre_p = topk_block_scan_packed(c_gt | (c_eq << 16u), tid, sm.w_scan, tile_tot);
        u32 pos_gt = run_gt + (pre_p & 0xffffu);
        u32 pos_eq = run_eq + (pre_p >> 16u);
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 key = keys[j];
            if (key == 0u) continue;
            u32 idx = t_base + j;
            if (take_all || (key >> 21u) > b0) {
                if (pos_gt < k) { gt_idx[pos_gt] = idx; gt_key[pos_gt] = key; }
                pos_gt += 1u;
            } else if (save_eq && (key >> 21u) == b0) {
                if (pos_eq < TOPK_CAND_CAP) { eq_idx[pos_eq] = idx; eq_key[pos_eq] = key; }
                pos_eq += 1u;
            }
        }
        run_gt += tile_tot & 0xffffu;
        run_eq += tile_tot >> 16u;
        prim::block_sync();
    }

    u32 bmin = 0xffffffffu, bmax = 0u;
    topk_minmax_block(my_b0_min, my_b0_max, tid, sm.w_tot, sm.w_scan, bmin, bmax);
    if (tid == 0u) {
        crow[4u + 2u * s] = bmin;
        crow[5u + 2u * s] = bmax;
    }
}

struct TopkFinishSmem {
    u32 pool_idx[TOPK_MAX_K];
    u32 pool_key[TOPK_MAX_K];
    u32 hist[TOPK_BINS];
    u32 t_sum[TOPK_THREADS];
    u32 w_sum[TOPK_WARPS];
    u32 prefix, mask, need, strict_min, thresh, need_eq, done;
};

static __device__ __forceinline__ void topk_hist_reduce(TopkFinishSmem& sm, u32 tid, u32 shift, u32 bmask) {
    u32 fin = 0u, b = 0u, c = 0u, rem = 0u, above = 0u;
    if (topk_hist_find(sm.hist, sm.t_sum, sm.w_sum, tid, sm.need, fin, b, c, rem, above)) {
        sm.prefix |= (b << shift);
        sm.mask |= (bmask << shift);
        sm.need = rem;
        if (c == rem) {
            sm.strict_min = (sm.prefix > 0u) ? sm.prefix : 1u;
            sm.need_eq = 0u;
            sm.done = 1u;
        }
    }
    prim::block_sync();
}

static __device__ __forceinline__ void topk_warp_merge(
    u32& key, u32& idx, u32 lane, u32 max_st, bool dir) {
#pragma unroll
    for (u32 st = max_st; st > 0u; st >>= 1u) {
        u32 o_key = __shfl_xor_sync(0xffffffffu, key, st);
        u32 o_idx = __shfl_xor_sync(0xffffffffu, idx, st);
        bool want_best = dir ^ ((lane & st) != 0u);
        bool o_better = (o_key > key) || (o_key == key && o_idx < idx);
        bool me_better = (key > o_key) || (key == o_key && idx < o_idx);
        if (want_best ? o_better : me_better) {
            key = o_key;
            idx = o_idx;
        }
    }
}

static __device__ __forceinline__ void topk_cswap(u32& k0, u32& i0, u32& k1, u32& i1, bool desc) {
    bool b1 = (k1 > k0) || (k1 == k0 && i1 < i0);
    if (desc ? b1 : !b1) { u32 tk = k0; k0 = k1; k1 = tk; u32 ti = i0; i0 = i1; i1 = ti; }
}

static __device__ __forceinline__ void topk_warp_merge128(u32 k[4], u32 idx[4], u32 lane, bool desc) {
    topk_cswap(k[0], idx[0], k[2], idx[2], desc); topk_cswap(k[1], idx[1], k[3], idx[3], desc);
    topk_cswap(k[0], idx[0], k[1], idx[1], desc); topk_cswap(k[2], idx[2], k[3], idx[3], desc);
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) topk_warp_merge(k[q], idx[q], lane, 16u, desc);
}

static __device__ __forceinline__ void topk_warp_step128(
    u32* pi, u32* pk, u32 cap, u32 warp, u32 lane, u32 size, bool init) {
    for (u32 base = warp * 128u; base < cap; base += TOPK_WARPS * 128u) {
        u32 k[4], idx[4];
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) { u32 p = base + q * 32u + lane; k[q] = pk[p]; idx[q] = pi[p]; }
        if (init) {
#pragma unroll
            for (u32 q = 0u; q < 4u; q++) {
#pragma unroll
                for (u32 sz = 2u; sz <= 16u; sz <<= 1u) topk_warp_merge(k[q], idx[q], lane, sz >> 1u, (lane & sz) == 0u);
                topk_warp_merge(k[q], idx[q], lane, 16u, (q & 1u) == 0u);
            }
            topk_cswap(k[0], idx[0], k[1], idx[1], true); topk_cswap(k[2], idx[2], k[3], idx[3], false);
            topk_warp_merge(k[0], idx[0], lane, 16u, true); topk_warp_merge(k[1], idx[1], lane, 16u, true);
            topk_warp_merge(k[2], idx[2], lane, 16u, false); topk_warp_merge(k[3], idx[3], lane, 16u, false);
        }
        topk_warp_merge128(k, idx, lane, (base & size) == 0u);
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) { u32 p = base + q * 32u + lane; pk[p] = k[q]; pi[p] = idx[q]; }
    }
    prim::block_sync();
}

static __device__ __forceinline__ void topk_bitonic_sort(
    u32* pool_idx, u32* pool_key, u32 count, u32 width, u32 tid) {
    if (count == 0u) return;
    u32 cap = 32u;
    while (cap < count) cap <<= 1u;
    for (u32 p = count + tid; p < cap; p += TOPK_THREADS) { pool_idx[p] = width; pool_key[p] = 0u; }
    prim::block_sync();

    u32 lane = tid & 31u, warp = tid >> 5u;
    if (cap >= 128u) {
        topk_warp_step128(pool_idx, pool_key, cap, warp, lane, 128u, true);
        u32 pairs = cap >> 1u;
        for (u32 size = 256u; size <= cap; size <<= 1u) {
            for (u32 stride = size >> 1u; stride >= 128u; stride >>= 1u) {
                u32 mask = stride - 1u;
                for (u32 pair = tid; pair < pairs; pair += TOPK_THREADS) {
                    u32 p = ((pair & ~mask) << 1u) | (pair & mask), q = p + stride;
                    u32 ip = pool_idx[p], iq = pool_idx[q], kp = pool_key[p], kq = pool_key[q];
                    if (((p & size) == 0u) ? ((kq > kp) || (kq == kp && iq < ip)) : !((kq > kp) || (kq == kp && iq < ip))) {
                        pool_idx[p] = iq; pool_idx[q] = ip; pool_key[p] = kq; pool_key[q] = kp;
                    }
                }
                prim::block_sync();
            }
            topk_warp_step128(pool_idx, pool_key, cap, warp, lane, size, false);
        }
        return;
    }

    for (u32 base = (tid & ~31u); base < cap; base += TOPK_THREADS) {
        u32 p = base + lane, key = pool_key[p], idx = pool_idx[p];
#pragma unroll
        for (u32 sz = 2u; sz <= 32u; sz <<= 1u) topk_warp_merge(key, idx, lane, sz >> 1u, (p & sz) == 0u);
        pool_key[p] = key; pool_idx[p] = idx;
    }
    prim::block_sync();
    if (cap == 64u) {
        if (tid < 32u) {
            u32 kp = pool_key[tid], ip = pool_idx[tid], kq = pool_key[tid + 32u], iq = pool_idx[tid + 32u];
            topk_cswap(kp, ip, kq, iq, true);
            pool_key[tid] = kp; pool_idx[tid] = ip; pool_key[tid + 32u] = kq; pool_idx[tid + 32u] = iq;
        }
        prim::block_sync();
        if (tid < 64u) {
            u32 key = pool_key[tid], idx = pool_idx[tid];
            topk_warp_merge(key, idx, lane, 16u, true);
            pool_key[tid] = key; pool_idx[tid] = idx;
        }
        prim::block_sync();
    }
}

// Keeps `key` when digit `b0` holds it.
#define TOPK_TAKE(J, IDX)                                                                         \
    if (key != 0u && (key >> 21u) == b0) {                                                        \
        keys[J] = key;                                                                            \
        idxs[J] = IDX;                                                                            \
        if (key >= smin) c_gt += 1u;                                                              \
        else if (need_eq > 0u && key == th) c_eq += 1u;                                           \
    }

// Stage 3: select tie-bucket winners and bitonic-sort top k.
extern "C" __global__ __launch_bounds__(TOPK_THREADS, TOPK_FINISH_GROUPS) void tessera_topk_finish(
    const float* x, const u32* cand_in, u32* out, u32 rows, u32 width, u32 k, u32 splits, u32 first, u32 whole) {
    u32 row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    __shared__ TopkFinishSmem sm;

    const u32* crow = cand_in + u64(row) * topk_cand_stride(k);
    u32 gt_count = crow[0], b0 = crow[1], total_b0 = crow[2], finite = crow[3];
    const u32* gt_idx = crow + TOPK_HDR;
    const u32* gt_key = gt_idx + k;
    const u32* eq_idx = gt_key + k;
    const u32* eq_key = eq_idx + TOPK_CAND_CAP;
    u32* out_row = out + u64(row) * k;

    for (u32 p = tid; p < gt_count; p += TOPK_THREADS) {
        sm.pool_idx[p] = gt_idx[p];
        sm.pool_key[p] = gt_key[p];
    }
    prim::block_sync();

    u32 above = gt_count, need_eq = 0u;
    if (finite > k) {
        u32 want = k - gt_count;
        u32 g_min = 0xffffffffu, g_max = 0u;
        for (u32 sp = 0u; sp < splits; sp++) {
            u32 smin = crow[4u + 2u * sp];
            u32 smax = crow[5u + 2u * sp];
            if (smin < g_min) g_min = smin;
            if (smax > g_max) g_max = smax;
        }
        bool all_b0_tied = (g_min == g_max) && (g_min != 0xffffffffu);
        if (total_b0 <= want && total_b0 <= TOPK_CAND_CAP) {
            for (u32 p = tid; p < total_b0; p += TOPK_THREADS) {
                sm.pool_idx[gt_count + p] = eq_idx[p];
                sm.pool_key[gt_count + p] = eq_key[p];
            }
            above = gt_count + total_b0;
            prim::block_sync();
        } else if (all_b0_tied) {
            for (u32 p = tid; p < want; p += TOPK_THREADS) {
                out_row[gt_count + p] = first + eq_idx[p];
            }
            need_eq = want;
        } else {
            bool from_cand = (total_b0 <= TOPK_CAND_CAP);
            const float* xr = x + u64(row) * width;
            bool aligned = (reinterpret_cast<u64>(xr) & 15ull) == 0ull;
            if (tid == 0u) {
                sm.prefix = b0 << 21u;
                sm.mask = 0xffe00000u;
                sm.need = want;
                sm.strict_min = 1u;
                sm.thresh = 0u;
                sm.need_eq = 0u;
                sm.done = 0u;
            }
            prim::block_sync();
            for (u32 pass = 0u; pass < 2u; pass++) {
                if (sm.done) break;
                u32 shift = (pass == 0u) ? 10u : 0u;
                u32 bmask = (pass == 0u) ? 2047u : 1023u;
#pragma unroll
                for (u32 j = 0u; j < 8u; j++) sm.hist[j * TOPK_THREADS + tid] = 0u;
                prim::block_sync();
                u32 pfx = sm.prefix, msk = sm.mask;
                if (from_cand) {
                    for (u32 i = tid; i < total_b0; i += TOPK_THREADS) {
                        u32 key = eq_key[i];
                        if ((key & msk) == pfx) atomicAdd(sm.hist + ((key >> shift) & bmask), 1u);
                    }
                } else {
                    u32 dmin = 0xffffffffu, dmax = 0u;
                    topk_hist_masked(xr, width, aligned, sm.hist, pfx, msk, shift, bmask, tid, dmin, dmax);
                }
                prim::block_sync();
                topk_hist_reduce(sm, tid, shift, bmask);
            }
            if (tid == 0u && !sm.done) {
                sm.strict_min = sm.prefix + 1u;
                sm.thresh = sm.prefix;
                sm.need_eq = sm.need;
            }
            prim::block_sync();
            u32 smin = sm.strict_min, th = sm.thresh;
            need_eq = sm.need_eq;
            u32 eq_base = k - need_eq;
            u32 run_gt = gt_count, run_eq = 0u;
            u32 span = from_cand ? total_b0 : width;
            constexpr u32 TILE = TOPK_THREADS * 4u;
            for (u32 base = 0u; base < span; base += TILE) {
                if (run_gt >= eq_base && run_eq >= need_eq) break;
                u32 t_base = base + (tid << 2u);
                u32 keys[4] = {0u, 0u, 0u, 0u};
                u32 idxs[4] = {0u, 0u, 0u, 0u};
                u32 c_gt = 0u, c_eq = 0u;
                if (!from_cand) {
                    u32 ks[4];
                    topk_load_tile4(xr, t_base, span, aligned, ks);
#pragma unroll
                    for (u32 j = 0u; j < 4u; j++) {
                        u32 key = ks[j];
                        TOPK_TAKE(j, t_base + j)
                    }
                } else {
#pragma unroll
                    for (u32 j = 0u; j < 4u; j++) {
                        u32 p = t_base + j;
                        if (p < span) {
                            u32 key = eq_key[p];
                            TOPK_TAKE(j, eq_idx[p])
                        }
                    }
                }
                if (!__syncthreads_or(c_gt | c_eq)) continue;
                u32 tile_tot = 0u;
                u32 pre_p = topk_block_scan_packed(c_gt | (c_eq << 16u), tid, sm.w_sum, tile_tot);
                u32 pos_gt = run_gt + (pre_p & 0xffffu);
                u32 pos_eq = run_eq + (pre_p >> 16u);
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) {
                    u32 key = keys[j];
                    if (key == 0u) continue;
                    if (key >= smin) {
                        if (pos_gt < k) { sm.pool_idx[pos_gt] = idxs[j]; sm.pool_key[pos_gt] = key; }
                        pos_gt += 1u;
                    } else if (need_eq > 0u && key == th) {
                        if (pos_eq < need_eq) out_row[eq_base + pos_eq] = first + idxs[j];
                        pos_eq += 1u;
                    }
                }
                run_gt += tile_tot & 0xffffu;
                run_eq += tile_tot >> 16u;
                prim::block_sync();
            }
            above = run_gt;
        }
    }

    topk_bitonic_sort(sm.pool_idx, sm.pool_key, above, width, tid);
    for (u32 p = tid; p < above; p += TOPK_THREADS) out_row[p] = first + sm.pool_idx[p];
    if (need_eq == 0u) {
        for (u32 p = above + tid; p < k; p += TOPK_THREADS) out_row[p] = whole;
    }
}

#undef TOPK_TAKE

struct TopkRowSmem {
    union {
        struct {
            u32 idx[TOPK_ROW_BUF];
            u32 key[TOPK_ROW_BUF];
        } buf;
        u32 hist[TOPK_BINS];
    };
    u32 t_sum[TOPK_THREADS];
    u32 w_sum[TOPK_WARPS];
    u32 w_aux[TOPK_WARPS];
    u32 prefix, mask, need, gt_count, eq_shift, eq_count, strict_min, thresh, need_eq, mode;
};

// Single-launch 1-CTA-per-row vectorized radix top-k without global scratch.
extern "C" __global__ __launch_bounds__(TOPK_THREADS, TOPK_ROW_GROUPS) void tessera_topk_row(
    const float* x, u32* out, u32 rows, u32 width, u32 k, u32 first, u32 whole) {
    u32 row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    __shared__ TopkRowSmem sm;

    const float* xr = x + u64(row) * width;
    bool aligned = (reinterpret_cast<u64>(xr) & 15ull) == 0ull;
    u32* out_row = out + u64(row) * k;

    if (tid == 0u) {
        sm.prefix = sm.mask = sm.gt_count = sm.eq_shift = sm.eq_count = sm.thresh = sm.need_eq = sm.mode = 0u;
        sm.need = k; sm.strict_min = 1u;
    }
    prim::block_sync();

    for (u32 pass = 0u; pass < 3u; pass++) {
        if (sm.mode != 0u) break;
        u32 shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u), bmask = (pass < 2u) ? 2047u : 1023u;
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) sm.hist[j * TOPK_THREADS + tid] = 0u;
        prim::block_sync();

        u32 g_min = 0xffffffffu, g_max = 0u;
        if (pass == 0u) { topk_hist_span(xr, 0u, width, sm.hist, tid); prim::block_sync(); }
        else {
            u32 bmin = 0xffffffffu, bmax = 0u;
            topk_hist_masked(xr, width, aligned, sm.hist, sm.prefix, sm.mask, shift, bmask, tid, bmin, bmax);
            prim::block_sync();
            if (pass == 1u) { topk_minmax_block(bmin, bmax, tid, sm.w_sum, sm.w_aux, g_min, g_max); prim::block_sync(); }
        }

        u32 fin = 0u, b = 0u, cnt = 0u, rem = 0u, above = 0u;
        bool found = topk_hist_find(sm.hist, sm.t_sum, sm.w_sum, tid, sm.need, fin, b, cnt, rem, above);
        if (tid == 0u) {
            if (pass == 0u && fin <= k) { sm.mode = 1u; sm.gt_count = fin; sm.strict_min = 1u; sm.need_eq = 0u; }
            else if (found) {
                sm.prefix |= (b << shift); sm.mask |= (bmask << shift); sm.gt_count += above; sm.need = rem;
                if (cnt == rem) { sm.mode = 2u; sm.strict_min = (sm.prefix > 0u) ? sm.prefix : 1u; sm.need_eq = 0u; }
                else if (pass == 2u) { sm.mode = 4u; sm.strict_min = sm.prefix + 1u; sm.thresh = sm.prefix; sm.need_eq = rem; }
                else if (pass == 1u && g_min == g_max && g_min != 0xffffffffu) {
                    sm.mode = 4u; sm.strict_min = g_min + 1u; sm.thresh = g_min; sm.need_eq = rem;
                } else {
                    u32 gt_cap = 0u;
                    if (sm.gt_count > 0u) { gt_cap = 32u; while (gt_cap < sm.gt_count) gt_cap <<= 1u; }
                    if (cnt <= TOPK_ROW_EQ_MAX && gt_cap + cnt <= TOPK_ROW_BUF) {
                        sm.mode = 3u; sm.eq_shift = shift; sm.eq_count = cnt;
                    }
                }
            }
        }
        prim::block_sync();
    }

    u32 mode = sm.mode;
    u32 smin = sm.strict_min, th = sm.thresh, need_eq = sm.need_eq;
    u32 eq_shift = sm.eq_shift, eq_count = sm.eq_count;
    u32 pfx_hi = sm.prefix >> eq_shift;
    u32 eq_off = TOPK_ROW_BUF - eq_count;
    u32 eq_base = k - need_eq;
    u32 want_gt = (mode == 2u) ? k : ((mode == 4u) ? eq_base : sm.gt_count);
    u32 want_eq = (mode == 3u) ? eq_count : need_eq;
    u32 run_gt = 0u, run_eq = 0u;
    constexpr u32 TILE = TOPK_THREADS * 4u;
    for (u32 base = 0u; base < width; base += TILE) {
        if (run_gt >= want_gt && run_eq >= want_eq) break;
        u32 t_base = base + (tid << 2u);
        u32 keys[4];
        topk_load_tile4(xr, t_base, width, aligned, keys);
        u32 c_gt = 0u, c_eq = 0u;
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 key = keys[j];
            if (key == 0u) continue;
            if (mode == 3u) {
                u32 kh = key >> eq_shift;
                if (kh > pfx_hi) c_gt += 1u;
                else if (kh == pfx_hi) c_eq += 1u;
            } else {
                if (key >= smin) c_gt += 1u;
                else if (need_eq > 0u && key == th) c_eq += 1u;
            }
        }
        if (!__syncthreads_or(c_gt | c_eq)) continue;
        u32 tile_tot = 0u;
        u32 pre_p = topk_block_scan_packed(c_gt | (c_eq << 16u), tid, sm.w_sum, tile_tot);
        u32 pos_gt = run_gt + (pre_p & 0xffffu);
        u32 pos_eq = run_eq + (pre_p >> 16u);
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 key = keys[j];
            if (key == 0u) continue;
            u32 idx = t_base + j;
            if (mode == 3u) {
                u32 kh = key >> eq_shift;
                if (kh > pfx_hi) {
                    if (pos_gt < k) { sm.buf.idx[pos_gt] = idx; sm.buf.key[pos_gt] = key; }
                    pos_gt += 1u;
                } else if (kh == pfx_hi) {
                    if (pos_eq < eq_count) { sm.buf.idx[eq_off + pos_eq] = idx; sm.buf.key[eq_off + pos_eq] = key; }
                    pos_eq += 1u;
                }
            } else {
                if (key >= smin) {
                    if (pos_gt < k) { sm.buf.idx[pos_gt] = idx; sm.buf.key[pos_gt] = key; }
                    pos_gt += 1u;
                } else if (need_eq > 0u && key == th) {
                    if (pos_eq < need_eq) out_row[eq_base + pos_eq] = first + idx;
                    pos_eq += 1u;
                }
            }
        }
        run_gt += tile_tot & 0xffffu;
        run_eq += tile_tot >> 16u;
        prim::block_sync();
    }

    u32 above = run_gt;
    if (above > 0u) {
        topk_bitonic_sort(sm.buf.idx, sm.buf.key, above, width, tid);
        for (u32 p = tid; p < above; p += TOPK_THREADS) out_row[p] = first + sm.buf.idx[p];
        if (mode == 3u) prim::block_sync();
    }
    if (mode == 3u) {
        for (u32 p = tid; p < eq_count; p += TOPK_THREADS) {
            sm.buf.idx[p] = sm.buf.idx[eq_off + p];
            sm.buf.key[p] = sm.buf.key[eq_off + p];
        }
        prim::block_sync();
        topk_bitonic_sort(sm.buf.idx, sm.buf.key, eq_count, width, tid);
        u32 want = k - above;
        for (u32 p = tid; p < want; p += TOPK_THREADS) out_row[above + p] = first + sm.buf.idx[p];
    } else if (mode == 1u) {
        for (u32 p = above + tid; p < k; p += TOPK_THREADS) out_row[p] = whole;
    }
}

#endif
