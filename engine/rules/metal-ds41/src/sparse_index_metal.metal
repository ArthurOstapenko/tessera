// Native Metal top-k select for sparse index.

#include <metal_stdlib>
using namespace metal;

constant uint SI_THREADS = 256u;
constant uint SI_WARPS = 8u;
constant uint SI_IPT = 4u;
constant uint SI_MAX_PICK = 2048u;

struct SiSmem {
    atomic_uint hist[256];
    uint warp[SI_WARPS];
    uint s_prefix;
    uint s_rem;
    uint s_all;
    uint s_nvalid;
    uint s_eqcnt;
    uint s_thr;
    uint s_rem_save;
    uint s_idthr;
    uint s_idrem;
    atomic_uint s_take;
    atomic_uint s_idcnt;
    uint pick[SI_MAX_PICK];
};

static inline bool si_valid(float v) {
    uint b = as_type<uint>(v);
    bool finite = (b & 0x7F800000u) != 0x7F800000u;
    return finite || (b == 0x7F800000u);
}

static inline uint si_key(float v) {
    uint b = as_type<uint>(v == 0.0f ? 0.0f : v);
    uint mask = ((b >> 31u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return b ^ mask;
}

static inline uint si_tg_scan(uint v, threadgroup uint *warp, uint tid, thread uint &total) {
    uint lane = tid & 31u;
    uint w = tid >> 5u;
    uint excl = simd_prefix_exclusive_sum(v);
    uint wsum = simd_sum(v);
    if (lane == 0u) warp[w] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0u;
    for (uint i = 0u; i < w; i++) base += warp[i];
    uint all = 0u;
    for (uint i = 0u; i < SI_WARPS; i++) all += warp[i];
    total = all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return base + excl;
}

static inline void si_pick_bin(threadgroup SiSmem &sm, uint shift, bool asc, bool last) {
    uint rem = sm.s_rem;
    uint pref = sm.s_prefix;
    if (asc) {
        for (uint b = 0u; b < 256u; b++) {
            uint c = atomic_load_explicit(&sm.hist[b], memory_order_relaxed);
            if (rem <= c) {
                sm.s_prefix = pref | (b << shift);
                sm.s_rem = rem;
                if (last) sm.s_eqcnt = c;
                break;
            }
            rem -= c;
        }
    } else {
        for (int b = 255; b >= 0; b--) {
            uint c = atomic_load_explicit(&sm.hist[uint(b)], memory_order_relaxed);
            if (rem <= c) {
                sm.s_prefix = pref | (uint(b) << shift);
                sm.s_rem = rem;
                if (last) sm.s_eqcnt = c;
                break;
            }
            rem -= c;
        }
    }
}

static inline uint si_item_key(
    device const float *sr,
    uint n_cols,
    uint i,
    uint bs,
    uint nblk,
    bool blocks) {
    if (!blocks) {
        float v = sr[i];
        return si_valid(v) ? si_key(v) : 0u;
    }
    if (i + 1u == nblk) return 0xFF800000u;
    ulong j0_u64 = ulong(i) * ulong(bs);
    if (j0_u64 >= ulong(n_cols)) return 0u;
    uint lim = uint(min(ulong(bs), ulong(n_cols) - j0_u64));
    uint m = 0u;
    for (uint o = 0u; o < lim; o++) {
        float v = sr[j0_u64 + ulong(o)];
        if (si_valid(v)) {
            uint key = si_key(v);
            if (key > m) m = key;
        }
    }
    return m;
}

static inline void si_radix_items(
    device const float *sr,
    uint n_items,
    uint n_cols,
    uint bs,
    uint nblk,
    bool blocks,
    uint k,
    threadgroup SiSmem &sm,
    uint tid) {
    if (tid == 0u) {
        sm.s_prefix = 0u;
        sm.s_rem = k;
        sm.s_all = 0u;
        sm.s_eqcnt = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0u; pass < 4u; pass++) {
        uint shift = 24u - 8u * pass;
        uint mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        if (tid < 256u) atomic_store_explicit(&sm.hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pref = sm.s_prefix;
        for (uint i = tid; i < n_items; i += SI_THREADS) {
            uint key = si_item_key(sr, n_cols, i, bs, nblk, blocks);
            if (key == 0u) continue;
            if ((key & mask) == pref) {
                atomic_fetch_add_explicit(&sm.hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            if (pass == 0u) {
                uint tot = 0u;
                for (uint b = 0u; b < 256u; b++) {
                    tot += atomic_load_explicit(&sm.hist[b], memory_order_relaxed);
                }
                sm.s_nvalid = tot;
                if (tot <= k) sm.s_all = 1u;
            }
            if (sm.s_all == 0u) si_pick_bin(sm, shift, false, pass == 3u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm.s_all != 0u) break;
    }
}

static inline void si_emit_items(
    device const float *sr,
    device uint *out,
    uint n_items,
    uint n_cols,
    uint bs,
    uint nblk,
    bool blocks,
    uint limit_k,
    threadgroup SiSmem &sm,
    uint tid) {
    uint thr = sm.s_thr;
    uint rem = sm.s_rem_save;
    bool all = sm.s_all != 0u;
    uint base = 0u;
    uint tie_base = 0u;
    uint chunk = SI_THREADS * SI_IPT;
    for (uint c0 = 0u; c0 < n_items; c0 += chunk) {
        uint i0 = c0 + tid * SI_IPT;
        uint is_gt[SI_IPT];
        uint is_eq[SI_IPT];
        uint eq_pre[SI_IPT];
        uint local_eq = 0u;
        #pragma unroll
        for (uint j = 0u; j < SI_IPT; j++) {
            uint i = i0 + j;
            uint gt = 0u;
            uint eq = 0u;
            if (i < n_items) {
                uint key = si_item_key(sr, n_cols, i, bs, nblk, blocks);
                if (key != 0u) {
                    if (all) {
                        gt = 1u;
                    } else if (key > thr) {
                        gt = 1u;
                    } else if (key == thr) {
                        eq = 1u;
                    }
                }
            }
            is_gt[j] = gt;
            is_eq[j] = eq;
            eq_pre[j] = local_eq;
            local_eq += eq;
        }
        uint eq_total;
        uint eq_base = si_tg_scan(local_eq, sm.warp, tid, eq_total);
        uint emit[SI_IPT];
        uint emit_pre[SI_IPT];
        uint local_emit = 0u;
        #pragma unroll
        for (uint j = 0u; j < SI_IPT; j++) {
            uint e = is_gt[j];
            if (is_eq[j] && (tie_base + eq_base + eq_pre[j] < rem)) e = 1u;
            emit[j] = e;
            emit_pre[j] = local_emit;
            local_emit += e;
        }
        uint emit_total;
        uint emit_base = si_tg_scan(local_emit, sm.warp, tid, emit_total);
        #pragma unroll
        for (uint j = 0u; j < SI_IPT; j++) {
            if (emit[j]) out[base + emit_base + emit_pre[j]] = i0 + j;
        }
        base += emit_total;
        tie_base += eq_total;
    }
    for (uint i = base + tid; i < limit_k; i += SI_THREADS) out[i] = 0xFFFFFFFFu;
}

static inline void si_radix_cand(
    device const float *sr,
    device const uint *cr,
    uint cand_len,
    uint bs,
    uint klen,
    uint k,
    uint thr,
    bool by_id,
    threadgroup SiSmem &sm,
    uint tid) {
    if (tid == 0u) {
        sm.s_prefix = 0u;
        sm.s_rem = k;
        sm.s_all = 0u;
        sm.s_eqcnt = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0u; pass < 4u; pass++) {
        uint shift = 24u - 8u * pass;
        uint mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        if (tid < 256u) atomic_store_explicit(&sm.hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pref = sm.s_prefix;
        for (uint cb = tid; cb < cand_len; cb += SI_THREADS) {
            uint b = cr[cb];
            if (b == 0xFFFFFFFFu) continue;
            ulong j0_u64 = ulong(b) * ulong(bs);
            if (j0_u64 >= ulong(klen)) continue;
            uint lim = uint(min(ulong(bs), ulong(klen) - j0_u64));
            uint j0 = uint(j0_u64);
            ulong base = ulong(cb) * ulong(bs);
            for (uint o = 0u; o < lim; o++) {
                float v = sr[base + ulong(o)];
                if (!si_valid(v)) continue;
                uint key = si_key(v);
                if (by_id && key != thr) continue;
                uint id = by_id ? (j0 + o) : key;
                if ((id & mask) == pref) {
                    atomic_fetch_add_explicit(&sm.hist[(id >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            if (!by_id && pass == 0u) {
                uint tot = 0u;
                for (uint b = 0u; b < 256u; b++) {
                    tot += atomic_load_explicit(&sm.hist[b], memory_order_relaxed);
                }
                sm.s_nvalid = tot;
                if (tot <= k) sm.s_all = 1u;
            }
            if (by_id || sm.s_all == 0u) si_pick_bin(sm, shift, by_id, !by_id && pass == 3u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!by_id && sm.s_all != 0u) break;
    }
}

static inline void si_emit_cand(
    device const float *sr,
    device const uint *cr,
    device uint *out,
    uint cand_len,
    uint bs,
    uint klen,
    uint topk,
    threadgroup SiSmem &sm,
    uint tid) {
    uint all = sm.s_all;
    uint thr = sm.s_thr;
    uint id_thr = sm.s_idthr;
    uint id_rem = sm.s_idrem;
    if (tid == 0u) {
        atomic_store_explicit(&sm.s_take, 0u, memory_order_relaxed);
        atomic_store_explicit(&sm.s_idcnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint cb = tid; cb < cand_len; cb += SI_THREADS) {
        uint b = cr[cb];
        if (b == 0xFFFFFFFFu) continue;
        uint j0 = b * bs;
        if (j0 >= klen) continue;
        uint lim = min(bs, klen - j0);
        uint base = cb * bs;
        for (uint o = 0u; o < lim; o++) {
            float v = sr[base + o];
            if (!si_valid(v)) continue;
            uint id = j0 + o;
            bool emit = false;
            if (all != 0u) {
                emit = true;
            } else {
                uint key = si_key(v);
                if (key > thr) {
                    emit = true;
                } else if (key == thr) {
                    if (id < id_thr) {
                        emit = true;
                    } else if (id == id_thr) {
                        uint c = atomic_fetch_add_explicit(&sm.s_idcnt, 1u, memory_order_relaxed);
                        if (c < id_rem) emit = true;
                    }
                }
            }
            if (emit) {
                uint pos = atomic_fetch_add_explicit(&sm.s_take, 1u, memory_order_relaxed);
                if (pos < SI_MAX_PICK) sm.pick[pos] = id;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint take = atomic_load_explicit(&sm.s_take, memory_order_relaxed);
    if (take > topk) take = topk;
    uint p = 1u;
    while (p < take) p <<= 1u;
    for (uint i = take + tid; i < p; i += SI_THREADS) sm.pick[i] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2u; k <= p; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint i = tid; i < p; i += SI_THREADS) {
                uint l = i ^ j;
                if (l > i) {
                    bool asc = ((i & k) == 0u);
                    uint a = sm.pick[i];
                    uint b2 = sm.pick[l];
                    if ((asc && a > b2) || (!asc && a < b2)) {
                        sm.pick[i] = b2;
                        sm.pick[l] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = tid; i < take; i += SI_THREADS) out[i] = sm.pick[i];
    for (uint i = take + tid; i < topk; i += SI_THREADS) out[i] = 0xFFFFFFFFu;
}

kernel void ds_sel_metal(
    device const float *scores [[buffer(0)]],
    device const uint *cand [[buffer(1)]],
    device const uint *slots [[buffer(2)]],
    device const uint *positions [[buffer(3)]],
    device uint *out [[buffer(4)]],
    constant uint &seqs [[buffer(5)]],
    constant uint &total_rows [[buffer(6)]],
    constant uint &ctx [[buffer(7)]],
    constant uint &max_cols [[buffer(8)]],
    constant uint &ratio [[buffer(9)]],
    constant uint &topk [[buffer(10)]],
    constant uint &ctopk [[buffer(11)]],
    constant uint &cand_stride [[buffer(12)]],
    constant uint &cand_off [[buffer(13)]],
    constant uint &bs [[buffer(14)]],
    constant uint &flags [[buffer(15)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup SiSmem sm;
    uint row = tg.x;
    if (row >= total_rows) return;
    uint out_w = topk + ctopk;
    device uint *orow = out + ulong(row) * ulong(out_w);
    bool ragged = (flags & 1u) != 0u;
    bool has_cand = (flags & 2u) != 0u;
    uint s = ragged ? slots[row] : row / ctx;
    uint p = ragged ? positions[row] : row % ctx;
    if (s >= seqs || p >= ctx) {
        for (uint i = tid; i < out_w; i += SI_THREADS) orow[i] = 0xFFFFFFFFu;
        return;
    }
    uint klen = (p + 1u) / ratio;
    if (klen == 0u) {
        for (uint i = tid; i < out_w; i += SI_THREADS) orow[i] = 0xFFFFFFFFu;
        return;
    }
    device const float *sr = scores + ulong(row) * ulong(max_cols);
    if (has_cand) {
        if (topk == 0u) {
            for (uint i = tid; i < out_w; i += SI_THREADS) orow[i] = 0xFFFFFFFFu;
            return;
        }
        uint cand_len = cand_stride - cand_off;
        device const uint *cr = cand + ulong(row) * ulong(cand_stride) + ulong(cand_off);
        si_radix_cand(sr, cr, cand_len, bs, klen, topk, 0u, false, sm, tid);
        if (tid == 0u) {
            sm.s_thr = sm.s_prefix;
            sm.s_rem_save = sm.s_rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm.s_all == 0u) {
            uint thr = sm.s_thr;
            uint rem = sm.s_rem_save;
            if (sm.s_eqcnt > rem) {
                si_radix_cand(sr, cr, cand_len, bs, klen, rem, thr, true, sm, tid);
                if (tid == 0u) {
                    sm.s_idthr = sm.s_prefix;
                    sm.s_idrem = sm.s_rem;
                }
            } else if (tid == 0u) {
                sm.s_idthr = 0xFFFFFFFFu;
                sm.s_idrem = 0u;
            }
        } else if (tid == 0u) {
            sm.s_idthr = 0u;
            sm.s_idrem = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        si_emit_cand(sr, cr, orow, cand_len, bs, klen, topk, sm, tid);
        for (uint i = topk + tid; i < out_w; i += SI_THREADS) orow[i] = 0xFFFFFFFFu;
        return;
    }
    uint n_cols = min(klen, max_cols);
    if (topk > 0u) {
        si_radix_items(sr, n_cols, n_cols, bs, 0u, false, topk, sm, tid);
        if (tid == 0u) {
            sm.s_thr = sm.s_prefix;
            sm.s_rem_save = sm.s_rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        si_emit_items(sr, orow, n_cols, n_cols, bs, 0u, false, topk, sm, tid);
    }
    if (ctopk > 0u) {
        uint nblk = (klen + bs - 1u) / bs;
        si_radix_items(sr, nblk, n_cols, bs, nblk, true, ctopk, sm, tid);
        if (tid == 0u) {
            sm.s_thr = sm.s_prefix;
            sm.s_rem_save = sm.s_rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        si_emit_items(sr, orow + topk, nblk, n_cols, bs, nblk, true, ctopk, sm, tid);
    }
}
