// QSA block scores in generic order, then stable top-k.
#include <metal_stdlib>
using namespace metal;
// Sums keep the printed order, as in generated kernels.
#pragma clang fp reassociate(off)

constant uint QS_THREADS = 256u;
constant uint QS_SKIP = 0xFFFFFFFFu;

struct QsCtx {
    device const uchar *q_buf;
    device const uchar *bk_buf;
    device const uint *slots;
    device const uint *positions;
    device const uint *page_table;
    device float *scores;
    uint rows, queries, blocks, heads, dim, compress, block_topk;
    uint kept_param, page_shift, page_mask, flags;
};

struct QsRow {
    uint slot, complete;
};

static inline QsRow qs_row(thread const QsCtx &c, uint row) {
    uint ragged = (c.flags >> 4u) & 1u;
    uint slot = (ragged != 0u) ? c.slots[row] : (row / c.queries);
    uint pos = (ragged != 0u) ? c.positions[row] : (row % c.queries);
    QsRow r = {slot, min((pos + 1u) / c.compress, c.blocks)};
    return r;
}

static inline float qs_load(device const uchar *base, ulong idx, uint bf16) {
    if (bf16 != 0u) {
        return as_type<float>(uint(((device const ushort *)base)[idx]) << 16u);
    }
    return ((device const float *)base)[idx];
}

// First key element of block `b`: scratch or kept rows.
static inline ulong qs_block_base(thread const QsCtx &c, uint slot, uint b) {
    uint cached = (c.flags >> 5u) & 1u;
    if (cached == 0u) {
        return (ulong(slot) * c.blocks + b) * c.dim;
    }
    uint pos = b * c.compress;
    uint mode = c.flags & 3u;
    uint row = slot * c.kept_param + ((mode == 2u) ? (pos % c.kept_param) : pos);
    if (mode == 1u) {
        uint page = c.page_table[slot * c.kept_param + (pos >> c.page_shift)];
        row = (page << c.page_shift) | (pos & c.page_mask);
    }
    return ulong(row) * (c.dim / c.compress);
}

static inline float4 qs_load4(device const uchar *base, ulong idx, uint bf16) {
    if (bf16 != 0u) {
        ushort4 raw = *(device const ushort4 *)((device const ushort *)base + idx);
        return as_type<float4>(uint4(raw) << 16u);
    }
    return *(device const float4 *)((device const float *)base + idx);
}

// One thread per row and block. Heads share key reads.
static inline void qs_score_wide(thread const QsCtx &c, uint3 tg, uint tid) {
    uint row = tg.y;
    uint b = tg.x * QS_THREADS + tid;
    if (row >= c.rows) return;
    uint q_bf16 = (c.flags >> 2u) & 1u;
    uint b_bf16 = (c.flags >> 3u) & 1u;
    QsRow r = qs_row(c, row);
    if (r.complete <= c.block_topk || b >= r.complete) return;
    ulong kb = qs_block_base(c, r.slot, b);
    ulong qb = ulong(row) * c.heads * c.dim;
    float sum = 0.0f;
    for (uint h0 = 0u; h0 < c.heads; h0 += 4u) {
        uint nh = min(4u, c.heads - h0);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint d = 0u; d < c.dim; d += 4u) {
            float4 k4 = qs_load4(c.bk_buf, kb + d, b_bf16);
            for (uint hi = 0u; hi < 4u; hi++) {
                if (hi < nh) {
                    float4 q4 = qs_load4(c.q_buf, qb + ulong(h0 + hi) * c.dim + d, q_bf16);
                    float a = acc[hi];
                    a += q4.x * k4.x;
                    a += q4.y * k4.y;
                    a += q4.z * k4.z;
                    a += q4.w * k4.w;
                    acc[hi] = a;
                }
            }
        }
        for (uint hi = 0u; hi < nh; hi++) {
            if (acc[hi] > 0.0f) sum += acc[hi];
        }
    }
    c.scores[ulong(row) * c.blocks + b] = sum;
}

struct QsTileSmem {
    float q[32][4][17];
    float k[64][17];
    ulong base[64];
    uint slot[32];
    uint comp[32];
    uint lead;
};

// 32 rows by 64 blocks share their slot's block keys.
static inline void qs_score_tile(
    thread const QsCtx &c, uint3 tg, uint tid, threadgroup QsTileSmem &sm) {
    uint r0 = tg.y * 32u;
    uint b0 = tg.x * 64u;
    if (r0 >= c.rows) return;
    uint nr = min(32u, c.rows - r0);
    uint q_bf16 = (c.flags >> 2u) & 1u;
    uint b_bf16 = (c.flags >> 3u) & 1u;
    if (tid < 32u) {
        QsRow r = (tid < nr) ? qs_row(c, r0 + tid) : QsRow{0xFFFFFFFFu, 0u};
        sm.slot[tid] = r.slot;
        sm.comp[tid] = r.complete;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ty = tid >> 3u;
    uint tx = tid & 7u;
    uint my_slot = sm.slot[ty];
    uint my_comp = sm.comp[ty];
    bool mine = (ty < nr) && (my_comp > c.block_topk) && (b0 < my_comp);
    // Each pass serves one slot: the first open row's.
    uint done = 0u;
    while (true) {
        if (tid == 0u) {
            uint lead = 0xFFFFFFFFu;
            for (uint i = 0u; i < nr; i++) {
                bool open = ((done >> i) & 1u) == 0u;
                if (open && sm.comp[i] > c.block_topk && b0 < sm.comp[i]) {
                    lead = i;
                    break;
                }
            }
            sm.lead = lead;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint lead = sm.lead;
        if (lead == 0xFFFFFFFFu) return;
        uint cur = sm.slot[lead];
        uint cur_max = 0u;
        for (uint i = 0u; i < nr; i++) {
            if (sm.slot[i] == cur) {
                done |= 1u << i;
                cur_max = max(cur_max, sm.comp[i]);
            }
        }
        bool active = mine && (my_slot == cur);
        if (tid < 64u) {
            sm.base[tid] = (b0 + tid < cur_max) ? qs_block_base(c, cur, b0 + tid) : 0ul;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint h0 = 0u; h0 < c.heads; h0 += 4u) {
            float acc[4][8];
            for (uint hi = 0u; hi < 4u; hi++) {
                for (uint bi = 0u; bi < 8u; bi++) acc[hi][bi] = 0.0f;
            }
            for (uint d0 = 0u; d0 < c.dim; d0 += 16u) {
                for (uint p = 0u; p < 8u; p++) {
                    uint idx = p * QS_THREADS + tid;
                    uint ri = idx >> 6u;
                    uint hi = (idx >> 4u) & 3u;
                    uint di = idx & 15u;
                    float v = 0.0f;
                    if (ri < nr && h0 + hi < c.heads && d0 + di < c.dim) {
                        ulong qo = (ulong(r0 + ri) * c.heads + h0 + hi) * c.dim + d0 + di;
                        v = qs_load(c.q_buf, qo, q_bf16);
                    }
                    sm.q[ri][hi][di] = v;
                }
                for (uint p = 0u; p < 4u; p++) {
                    uint idx = p * QS_THREADS + tid;
                    uint kb = idx >> 4u;
                    uint kd = idx & 15u;
                    float v = 0.0f;
                    if (b0 + kb < cur_max && d0 + kd < c.dim) {
                        v = qs_load(c.bk_buf, sm.base[kb] + d0 + kd, b_bf16);
                    }
                    sm.k[kb][kd] = v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active) {
                    for (uint kk = 0u; kk < 16u; kk++) {
                        float q0 = sm.q[ty][0][kk];
                        float q1 = sm.q[ty][1][kk];
                        float q2 = sm.q[ty][2][kk];
                        float q3 = sm.q[ty][3][kk];
                        for (uint bi = 0u; bi < 8u; bi++) {
                            float kv = sm.k[bi * 8u + tx][kk];
                            acc[0][bi] += q0 * kv;
                            acc[1][bi] += q1 * kv;
                            acc[2][bi] += q2 * kv;
                            acc[3][bi] += q3 * kv;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (active) {
                for (uint bi = 0u; bi < 8u; bi++) {
                    float t = tot[bi];
                    if (acc[0][bi] > 0.0f) t += acc[0][bi];
                    if (acc[1][bi] > 0.0f) t += acc[1][bi];
                    if (acc[2][bi] > 0.0f) t += acc[2][bi];
                    if (acc[3][bi] > 0.0f) t += acc[3][bi];
                    tot[bi] = t;
                }
            }
        }
        if (active) {
            device float *dst = c.scores + ulong(r0 + ty) * c.blocks;
            for (uint bi = 0u; bi < 8u; bi++) {
                uint b = b0 + bi * 8u + tx;
                if (b < my_comp) dst[b] = tot[bi];
            }
        }
    }
}

// Order-preserving key of a score: 0 marks NaN and -inf.
static inline uint qs_order(float v) {
    uint b = as_type<uint>(v);
    uint mag = b & 0x7FFFFFFFu;
    bool valid = (mag <= 0x7F800000u) && (b != 0xFF800000u);
    uint ord = (mag == 0u) ? 0x80000000u : (((b & 0x80000000u) != 0u) ? ~b : (b ^ 0x80000000u));
    return valid ? ord : 0u;
}

static inline bool qs_better(uint k0, uint i0, uint k1, uint i1) {
    return (k0 > k1) || ((k0 == k1) && (i0 < i1));
}

template <uint CAP>
struct QsSelectSmem {
    atomic_uint hist[256];
    uint scan[32];
    uint keys[CAP];
    uint idxs[CAP];
    uint prefix;
    uint rem;
    uint total;
};

// Appends hits above, or equal to, `thr` in index order.
template <uint CAP, bool EQ>
static inline uint qs_gather(
    device const float *sc,
    uint complete,
    uint thr,
    uint block_topk,
    uint cnt,
    uint tid,
    uint warp,
    uint warps,
    threadgroup QsSelectSmem<CAP> &sm) {
    for (ulong g0 = 0ul; g0 < complete && (!EQ || cnt < block_topk); g0 += QS_THREADS) {
        uint g = uint(g0) + tid;
        uint k = (g < complete) ? qs_order(sc[g]) : 0u;
        bool hit = EQ ? (k != 0u && k == thr) : (k > thr);
        uint off = simd_prefix_exclusive_sum(hit ? 1u : 0u);
        uint wsum = simd_sum(hit ? 1u : 0u);
        if (simd_is_first()) sm.scan[warp] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint base = 0u;
        uint tile = 0u;
        for (uint w = 0u; w < warps; w++) {
            base += (w < warp) ? sm.scan[w] : 0u;
            tile += sm.scan[w];
        }
        if (hit && cnt + base + off < block_topk) {
            sm.keys[cnt + base + off] = k;
            sm.idxs[cnt + base + off] = g;
        }
        cnt += tile;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return cnt;
}

// Per row: radix select, then a bitonic sort.
template <uint CAP>
static inline void qs_select_body(
    device const float *scores,
    device const uint *slots,
    device const uint *positions,
    device uint *out,
    uint rows,
    uint queries,
    uint blocks,
    uint picks,
    uint block_topk,
    uint compress,
    uint ragged,
    uint row,
    uint tid,
    uint warp,
    uint warps,
    threadgroup QsSelectSmem<CAP> &sm) {
    if (row >= rows) return;
    uint pos = (ragged != 0u) ? positions[row] : (row % queries);
    uint complete = min((pos + 1u) / compress, blocks);
    device uint *dst = out + ulong(row) * picks;
    if (complete <= block_topk) {
        for (uint i = tid; i < picks; i += QS_THREADS) {
            dst[i] = (i <= pos) ? i : QS_SKIP;
        }
        return;
    }
    device const float *sc = scores + ulong(row) * blocks;
    if (tid == 0u) {
        sm.prefix = 0u;
        sm.rem = block_topk;
        sm.total = 0u;
    }
    for (uint pass = 0u; pass < 4u; pass++) {
        uint shift = 24u - pass * 8u;
        uint mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        atomic_store_explicit(&sm.hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pref = sm.prefix;
        for (ulong g = tid; g < complete; g += QS_THREADS) {
            uint k = qs_order(sc[g]);
            if (k != 0u && (k & mask) == pref) {
                atomic_fetch_add_explicit(&sm.hist[(k >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            if (pass == 0u) {
                uint tot = 0u;
                for (uint b = 0u; b < 256u; b++) {
                    tot += atomic_load_explicit(&sm.hist[b], memory_order_relaxed);
                }
                sm.total = tot;
            }
            if (sm.total >= block_topk) {
                uint rem = sm.rem;
                for (int b = 255; b >= 0; b--) {
                    uint n = atomic_load_explicit(&sm.hist[b], memory_order_relaxed);
                    if (rem <= n) {
                        sm.prefix = pref | (uint(b) << shift);
                        sm.rem = rem;
                        break;
                    }
                    rem -= n;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm.total < block_topk) break;
    }
    bool full = sm.total >= block_topk;
    uint thr = full ? sm.prefix : 0u;
    uint cnt = qs_gather<CAP, false>(sc, complete, thr, block_topk, 0u, tid, warp, warps, sm);
    if (full && cnt < block_topk) {
        cnt = qs_gather<CAP, true>(sc, complete, thr, block_topk, cnt, tid, warp, warps, sm);
    }
    cnt = min(cnt, block_topk);
    for (uint i = tid; i < CAP; i += QS_THREADS) {
        if (i >= cnt) {
            sm.keys[i] = 0u;
            sm.idxs[i] = (i < block_topk) ? blocks : QS_SKIP;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stage = 2u; stage <= CAP; stage <<= 1u) {
        for (uint step = stage >> 1u; step > 0u; step >>= 1u) {
            for (uint p = tid; p < CAP / 2u; p += QS_THREADS) {
                uint i = (p / step) * (step << 1u) + (p % step);
                uint j = i + step;
                uint ki = sm.keys[i];
                uint ii = sm.idxs[i];
                uint kj = sm.keys[j];
                uint ij = sm.idxs[j];
                bool asc = (i & stage) == 0u;
                bool swap = asc ? qs_better(kj, ij, ki, ii) : qs_better(ki, ii, kj, ij);
                if (swap) {
                    sm.keys[i] = kj;
                    sm.idxs[i] = ij;
                    sm.keys[j] = ki;
                    sm.idxs[j] = ii;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    uint block_tokens = block_topk * compress;
    uint tail = (pos + 1u) % compress;
    for (uint i = tid; i < picks; i += QS_THREADS) {
        if (i < block_tokens) {
            dst[i] = sm.idxs[i / compress] * compress + (i % compress);
        } else if (i < block_tokens + tail) {
            dst[i] = complete * compress + (i - block_tokens);
        } else {
            dst[i] = QS_SKIP;
        }
    }
}

#define QS_SCORE_ARGS                                                                        \
    device const uchar *q_buf [[buffer(0)]],                                                 \
    device const uchar *bk_buf [[buffer(1)]],                                                \
    device const uint *slots [[buffer(2)]],                                                  \
    device const uint *positions [[buffer(3)]],                                              \
    device const uint *page_table [[buffer(4)]],                                             \
    device float *scores [[buffer(5)]],                                                      \
    constant uint &rows [[buffer(6)]],                                                       \
    constant uint &queries [[buffer(7)]],                                                    \
    constant uint &blocks [[buffer(8)]],                                                     \
    constant uint &heads [[buffer(9)]],                                                      \
    constant uint &dim [[buffer(10)]],                                                       \
    constant uint &compress [[buffer(11)]],                                                  \
    constant uint &block_topk [[buffer(12)]],                                                \
    constant uint &kept_param [[buffer(13)]],                                                \
    constant uint &page_shift [[buffer(14)]],                                                \
    constant uint &page_mask [[buffer(15)]],                                                 \
    constant uint &flags [[buffer(16)]],                                                     \
    uint3 tg [[threadgroup_position_in_grid]],                                               \
    uint tid [[thread_index_in_threadgroup]]

#define QS_CTX                                                                               \
    QsCtx c = {                                                                              \
        q_buf, bk_buf, slots, positions, page_table, scores, rows, queries, blocks, heads,   \
        dim, compress, block_topk, kept_param, page_shift, page_mask, flags                  \
    }

kernel void qs_score_w(QS_SCORE_ARGS) {
    QS_CTX;
    qs_score_wide(c, tg, tid);
}

kernel void qs_score_t(QS_SCORE_ARGS) {
    QS_CTX;
    threadgroup QsTileSmem sm;
    qs_score_tile(c, tg, tid, sm);
}

#define QS_SELECT_ENTRY(NAME, CAP)                                                           \
    kernel void NAME(                                                                        \
        device const float *scores [[buffer(0)]],                                            \
        device const uint *slots [[buffer(1)]],                                              \
        device const uint *positions [[buffer(2)]],                                          \
        device uint *out [[buffer(3)]],                                                      \
        constant uint &rows [[buffer(4)]],                                                   \
        constant uint &queries [[buffer(5)]],                                                \
        constant uint &blocks [[buffer(6)]],                                                 \
        constant uint &picks [[buffer(7)]],                                                  \
        constant uint &block_topk [[buffer(8)]],                                             \
        constant uint &compress [[buffer(9)]],                                               \
        constant uint &ragged [[buffer(10)]],                                                \
        uint3 tg [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]],                                            \
        uint warp [[simdgroup_index_in_threadgroup]],                                        \
        uint width [[threads_per_simdgroup]]) {                                              \
        threadgroup QsSelectSmem<CAP> sm;                                                    \
        qs_select_body<CAP>(                                                                 \
            scores, slots, positions, out, rows, queries, blocks, picks, block_topk,         \
            compress, ragged, tg.x, tid, warp, (QS_THREADS + width - 1u) / width, sm);       \
    }

QS_SELECT_ENTRY(qs_select_256, 256u)
QS_SELECT_ENTRY(qs_select_512, 512u)
QS_SELECT_ENTRY(qs_select_1024, 1024u)
QS_SELECT_ENTRY(qs_select_2048, 2048u)
