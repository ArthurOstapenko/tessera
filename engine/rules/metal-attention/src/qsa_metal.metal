// QSA block scores in generic order, then stable top-k.

// Sums keep the printed order, as in generated kernels.
#pragma clang fp reassociate(off)

constant uint QS_THREADS = 256u;
constant uint QS_SKIP = 0xFFFFFFFFu;

struct QsCtx {
    device const uchar *q_buf, *bk_buf;
    device const uint *slots, *positions, *page_table;
    device float *scores;
    uint rows, queries, blocks, heads, dim, compress, block_topk;
    uint kept_param, page_shift, page_mask, flags;
};

struct QsRow {
    uint slot, complete;
};

// A row's slot and visible blocks, none when unscored.
static inline QsRow qs_row(thread const QsCtx &c, uint row) {
    if (row >= c.rows) return QsRow{QS_SKIP, 0u};
    bool ragged = ((c.flags >> 4u) & 1u) != 0u;
    uint slot = ragged ? c.slots[row] : (row / c.queries), pos = ragged ? c.positions[row] : (row % c.queries);
    uint complete = min((pos + 1u) / c.compress, c.blocks);
    return QsRow{slot, complete > c.block_topk ? complete : 0u};
}

// Finds row `i`'s slot and most blocks. Lanes hold rows.
static inline QsRow qs_next_slot(QsRow row, uint i, uint lane, thread uint &held, thread uint &done) {
    uint slot = simd_shuffle(row.slot, i);
    held = row.slot == slot ? row.complete : 0u;
    done |= simd_or(uint(row.slot == slot) << lane);
    return QsRow{slot, simd_max(held)};
}

static inline float qs_load(device const uchar *base, ulong idx, uint bf16) {
    if (bf16 != 0u) {
        return as_type<float>(uint(((device const ushort *)base)[idx]) << 16u);
    }
    return ((device const float *)base)[idx];
}

// First key element of block `b`: scratch or kept rows.
static inline ulong qs_block_base(thread const QsCtx &c, uint slot, uint b) {
    if (((c.flags >> 5u) & 1u) == 0u) return (ulong(slot) * c.blocks + b) * c.dim;
    uint row = kv_kept_row(slot, b * c.compress, c.flags & 3u, c.kept_param, c.page_shift, c.page_mask, c.page_table);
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
};

// 32 rows by 64 blocks share their slot's block keys.
static inline void qs_score_tile(thread const QsCtx &c, uint3 tg, uint tid, threadgroup QsTileSmem &sm) {
    uint r0 = tg.y * 32u, b0 = tg.x * 64u, ty = tid >> 3u, tx = tid & 7u, done = 0u, held;
    if (r0 >= c.rows) return;
    uint q_bf16 = (c.flags >> 2u) & 1u, b_bf16 = (c.flags >> 3u) & 1u;
    QsRow row = qs_row(c, r0 + (tid & 31u));
    // Each pass serves one slot: the first open row's.
    for (uint i = 0u; i < 32u; i = ctz(~done)) {
        QsRow cur = qs_next_slot(row, i, tid & 31u, held, done);
        if (cur.complete <= b0) continue;
        uint seen = simd_shuffle(held, ty), most = cur.complete;
        bool active = b0 < seen;
        if (tid < 64u) sm.base[tid] = (b0 + tid < most) ? qs_block_base(c, cur.slot, b0 + tid) : 0ul;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot[8] = {};
        for (uint h0 = 0u; h0 < c.heads; h0 += 4u) {
            float4 acc[8] = {};
            for (uint d0 = 0u; d0 < c.dim; d0 += 16u) {
                for (uint idx = tid; idx < 2048u; idx += QS_THREADS) {
                    uint ri = idx >> 6u, hi = (idx >> 4u) & 3u, di = idx & 15u;
                    bool ok = r0 + ri < c.rows && h0 + hi < c.heads && d0 + di < c.dim;
                    ulong at = (ulong(r0 + ri) * c.heads + h0 + hi) * c.dim + d0 + di;
                    sm.q[ri][hi][di] = ok ? qs_load(c.q_buf, at, q_bf16) : 0.0f;
                }
                for (uint idx = tid; idx < 1024u; idx += QS_THREADS) {
                    uint kb = idx >> 4u, kd = idx & 15u;
                    bool ok = b0 + kb < most && d0 + kd < c.dim;
                    sm.k[kb][kd] = ok ? qs_load(c.bk_buf, sm.base[kb] + d0 + kd, b_bf16) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint kk = 0u; kk < 16u && active; kk++) {
                    float4 qv = float4(sm.q[ty][0][kk], sm.q[ty][1][kk], sm.q[ty][2][kk], sm.q[ty][3][kk]);
                    for (uint bi = 0u; bi < 8u; bi++) acc[bi] += qv * sm.k[bi * 8u + tx][kk];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint bi = 0u; bi < 8u; bi++) {
                for (uint hi = 0u; hi < 4u; hi++) tot[bi] += (acc[bi][hi] > 0.0f) ? acc[bi][hi] : 0.0f;
            }
        }
        device float *dst = c.scores + ulong(r0 + ty) * c.blocks + b0 + tx;
        for (uint bi = 0u; bi < 8u && active; bi++) {
            if (b0 + bi * 8u + tx < seen) dst[bi * 8u] = tot[bi];
        }
    }
}

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// A SIMD group multiplies 8 four-head rows by 16 blocks.
static inline void qs_score_tensor(thread const QsCtx &c, uint3 tg, uint lane, threadgroup float (&s)[32][16]) {
    using namespace mpp::tensor_ops;
    using Dyn = dextents<int32_t, 2>;
    using Tile = extents<int32_t, 16, 32>;
    uint parts = (c.flags >> 8u) & 255u, span = c.flags >> 16u, r0 = tg.y / parts * 8u, done = 0u, held;
    if (r0 >= c.rows) return;
    QsRow row = qs_row(c, r0 + (lane & 7u));
    // Strict precision returns the bits of the ordered sum.
    constexpr auto desc = matmul2d_descriptor(32, 16, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    int lists = int(min(8u, c.rows - r0) * 4u);
    tensor<device float, Dyn, tensor_inline> tq((device float *)c.q_buf + ulong(r0) * 4u * c.dim, Dyn(int(c.dim), lists));
    tensor<threadgroup float, Tile, tensor_inline> ts(&s[0][0], Tile());
    // A tile's threadgroups take turns at its slots.
    for (uint i = 0u, pass = 0u; i < 8u; i = ctz(~done), pass++) {
        QsRow cur = qs_next_slot(row, i, lane & 7u, held, done);
        if (pass % parts != tg.y % parts) continue;
        uint seen = simd_shuffle(held, lane >> 2u);
        for (uint b0 = tg.x * span; b0 < min((tg.x + 1u) * span, cur.complete); b0 += 16u) {
            // The keys of 16 blocks lie together in device memory.
            device bfloat *k = (device bfloat *)c.bk_buf + qs_block_base(c, cur.slot, b0);
            tensor<device bfloat, Dyn, tensor_inline> tk(k, Dyn(int(c.dim), int(min(16u, cur.complete - b0))));
            op.run(tq, tk, ts);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint b = b0 + (lane & 3u) * 4u;
            float4 sum = 0.0f;
            for (uint h = 0u; h < 4u; h++) {
                float4 v = *(threadgroup float4 *)(&s[(lane & 28u) + h][b - b0]);
                sum = select(sum, sum + v, v > 0.0f);
            }
            device float *dst = c.scores + ulong(r0 + (lane >> 2u)) * c.blocks + b;
            for (uint n = 0u; n < 4u; n++) if (b + n < seen) dst[n] = sum[n];
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
#endif

#define QS_SCORE_ARGS \
    device const uchar *q_buf [[buffer(0)]], device const uchar *bk_buf [[buffer(1)]], \
    device const uint *slots [[buffer(2)]], device const uint *positions [[buffer(3)]], \
    device const uint *page_table [[buffer(4)]], device float *scores [[buffer(5)]], constant uint &rows [[buffer(6)]], \
    constant uint &queries [[buffer(7)]], constant uint &blocks [[buffer(8)]], constant uint &heads [[buffer(9)]], \
    constant uint &dim [[buffer(10)]], constant uint &compress [[buffer(11)]], constant uint &block_topk [[buffer(12)]], \
    constant uint &kept_param [[buffer(13)]], constant uint &page_shift [[buffer(14)]], \
    constant uint &page_mask [[buffer(15)]], constant uint &flags [[buffer(16)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
#define QS_CTX QsCtx c = { \
    q_buf, bk_buf, slots, positions, page_table, scores, rows, queries, blocks, heads, \
    dim, compress, block_topk, kept_param, page_shift, page_mask, flags}

kernel void qs_score_w(QS_SCORE_ARGS) {
    QS_CTX;
    qs_score_wide(c, tg, tid);
}

kernel void qs_score_t(QS_SCORE_ARGS) {
    QS_CTX;
    threadgroup QsTileSmem sm;
    qs_score_tile(c, tg, tid, sm);
}

#if __METAL_VERSION__ >= 400
kernel void qs_score_m(QS_SCORE_ARGS) {
    QS_CTX;
    threadgroup float s[32][16];
    qs_score_tensor(c, tg, tid, s);
}
#endif

// Order-preserving keys of scores: 0 marks NaN and -inf.
template <typename V, typename F>
static inline V qs_order(F v) {
    V b = as_type<V>(v), mag = b & 0x7FFFFFFFu;
    V ord = select(select(b ^ 0x80000000u, ~b, (b >> 31u) != 0u), V(0x80000000u), mag == 0u);
    return select(V(0u), ord, mag <= 0x7F800000u && b != 0xFF800000u);
}

// Ranks of keys, or of the ties of one key.
template <typename V>
static inline V qs_rank(V k, V at, uint blocks, uint tie) {
    return tie == 0u ? k : select(select(V(0u), blocks - at, k == tie), V(QS_SKIP), k > tie);
}

constant uint QS_BINS = 1024u;

template <uint CAP>
struct QsSelectSmem {
    uint keys[CAP], idxs[CAP];
    ushort order[CAP];
    atomic_uint bins[QS_BINS], count;
    uint2 part[8];
    uint sums[8];
};

// Ranks from `lo` pass. Too few reach `above`.
struct QsCut {
    uint lo, above, tie;
};

// Guesses the cut `want` scores pass, from 1,024 samples.
template <uint CAP>
static inline uint2 qs_guess_cut(device const float *sc, uint n, uint want, uint tid, threadgroup QsSelectSmem<CAP> &sm) {
    uint simd = tid >> 5u, lane = tid & 31u, rank = max((128u * want + n / 2u) / n, 1u);
    uint4 i = uint4((ulong4((lane * 4u + uint4(0u, 1u, 2u, 3u)) * 8u + simd) * n) >> 10ul);
    float4 s = float4(sc[i.x], sc[i.y], sc[i.z], sc[i.w]);
    float lo = simd_min(min(min(s.x, s.y), min(s.z, s.w))), top = simd_max(max(max(s.x, s.y), max(s.z, s.w))), hi = top;
    // Each SIMD group halves its range to its own quantile.
    for (uint t = 0u; t < 10u; t++) {
        float mid = 0.5f * (lo + hi);
        uint4 c = select(uint4(0u), uint4(1u), s >= mid);
        bool up = simd_sum(c.x + c.y + c.z + c.w) >= rank;
        lo = up ? mid : lo;
        hi = up ? hi : mid;
    }
    if (lane == 0u) sm.part[simd] = as_type<uint2>(float2(lo, top));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint g = 0u; g < 8u; g++) {
        float2 p = as_type<float2>(sm.part[g]);
        sum += p.x;
        top = max(top, p.y);
    }
    return max(qs_order<uint2>(float2(sum * 0.125f, top)), 1u);
}

template <uint CAP>
static inline void qs_clear(uint tid, threadgroup QsSelectSmem<CAP> &sm) {
    for (uint i = tid; i < QS_BINS; i += QS_THREADS) atomic_store_explicit(&sm.bins[i], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&sm.count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Stores entries past the cut unordered, and counts them.
template <uint CAP>
static inline uint qs_gather(
    device const float *sc, uint n, uint blocks, thread const QsCut &cut, uint tid, threadgroup QsSelectSmem<CAP> &sm) {
    qs_clear<CAP>(tid, sm);
    for (uint g = tid * 4u; g < n; g += 4u * QS_THREADS) {
        uint4 at = g + uint4(0u, 1u, 2u, 3u), i = min(at, n - 1u);
        uint4 k = qs_order<uint4>(float4(sc[i.x], sc[i.y], sc[i.z], sc[i.w]));
        uint4 hit = select(uint4(0u), uint4(1u), qs_rank(k, at, blocks, cut.tie) >= cut.lo && at < n);
        uint mine = hit.x + hit.y + hit.z + hit.w, all = simd_sum(mine);
        if (all == 0u) continue;
        uint off = simd_prefix_exclusive_sum(mine);
        off += simd_broadcast_first(simd_is_first() ? atomic_fetch_add_explicit(&sm.count, all, memory_order_relaxed) : 0u);
        for (uint j = 0u; j < 4u; j++) {
            if (hit[j] != 0u && off < CAP) {
                sm.keys[off] = k[j];
                sm.idxs[off] = at[j];
            }
            off += hit[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return atomic_load_explicit(&sm.count, memory_order_relaxed);
}

// Shift that spreads `span` ranks over the buckets.
static inline uint qs_spread(uint span) {
    return 32u - clz((span - 1u) / (QS_BINS - 1u));
}

// Bucket of a rank, best first.
static inline uint qs_bucket(uint v, uint above, uint shift) {
    return v < above ? min((above - 1u - v) >> shift, QS_BINS - 1u) : 0u;
}

// Counts become starts. Returns buckets before `topk` and their most.
template <uint CAP>
static inline uint2 qs_scan(uint topk, uint tid, threadgroup QsSelectSmem<CAP> &sm) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint held[4], simd = tid >> 5u, sum = 0u;
    for (uint j = 0u; j < 4u; j++) {
        held[j] = atomic_load_explicit(&sm.bins[tid * 4u + j], memory_order_relaxed);
        sum += held[j];
    }
    uint at = simd_prefix_exclusive_sum(sum);
    sum = simd_sum(sum);
    if ((tid & 31u) == 0u) sm.sums[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0u; g < simd; g++) at += sm.sums[g];
    uint2 got = 0u;
    for (uint j = 0u; j < 4u; j++) {
        atomic_store_explicit(&sm.bins[tid * 4u + j], at, memory_order_relaxed);
        if (at < topk) got = uint2(got.x + 1u, max(got.y, held[j]));
        at += held[j];
    }
    got = uint2(simd_sum(got.x), simd_max(got.y));
    if ((tid & 31u) == 0u) sm.part[simd] = got;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    got = 0u;
    for (uint g = 0u; g < 8u; g++) got = uint2(got.x + sm.part[g].x, max(got.y, sm.part[g].y));
    return got;
}

// Bitonic sort of `total` entries, each swap toward the front.
template <uint CAP>
static inline void qs_sort(uint total, uint tid, threadgroup QsSelectSmem<CAP> &sm) {
    uint pairs = 1u << (31u - clz(total - 1u));
    for (uint span = 2u; span <= 2u * pairs; span <<= 1u) {
        for (uint step = span >> 1u; step > 0u; step >>= 1u) {
            for (uint p = tid; p < pairs; p += QS_THREADS) {
                uint i = 2u * p - (p & (step - 1u)), j = (2u * step == span) ? (i ^ (span - 1u)) : i + step;
                if (j >= total) continue;
                uint2 a = uint2(sm.keys[i], sm.idxs[i]), b = uint2(sm.keys[j], sm.idxs[j]);
                if (a.x > b.x || (a.x == b.x && a.y < b.y)) continue;
                sm.keys[i] = b.x;
                sm.idxs[i] = b.y;
                sm.keys[j] = a.x;
                sm.idxs[j] = a.y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Cuts at the bucket holding `topk`. Returns how many pass.
template <uint CAP>
static inline uint qs_narrow(
    device const float *sc, uint n, uint blocks, uint topk, thread QsCut &cut, uint tid, threadgroup QsSelectSmem<CAP> &sm) {
    uint span = cut.above - cut.lo, shift = qs_spread(span);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qs_clear<CAP>(tid, sm);
    for (uint g = tid; g < n; g += QS_THREADS) {
        uint v = qs_rank(qs_order<uint>(sc[g]), g, blocks, cut.tie);
        if (v >= cut.lo) atomic_fetch_add_explicit(&sm.bins[qs_bucket(v, cut.above, shift)], 1u, memory_order_relaxed);
    }
    uint next = qs_scan<CAP>(topk, tid, sm).x;
    uint pass = next < QS_BINS ? atomic_load_explicit(&sm.bins[next], memory_order_relaxed) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cut.lo = next <= ((span - 1u) >> shift) ? cut.above - (next << shift) : cut.lo;
    cut.above -= (next - 1u) << shift;
    return pass;
}

// Per row: gather past a guessed cut, then bucket sort.
template <uint CAP>
static inline void qs_select_body(
    device const float *scores, device const uint *positions, device uint *out, uint rows, uint queries, uint blocks,
    uint picks, uint block_topk, uint compress, uint ragged, uint row, uint tid, threadgroup QsSelectSmem<CAP> &sm) {
    if (row >= rows) return;
    uint pos = (ragged != 0u) ? positions[row] : (row % queries);
    uint n = min((pos + 1u) / compress, blocks), block_tokens = block_topk * compress, tail = (pos + 1u) % compress;
    device uint *dst = out + ulong(row) * picks;
    if (n <= block_topk) {
        for (uint i = tid; i < picks; i += QS_THREADS) dst[i] = (i <= pos) ? i : QS_SKIP;
        return;
    }
    device const float *sc = scores + ulong(row) * blocks;
    uint want = min(uint(sqrt(float(block_topk) * float(CAP))), (n + block_topk) >> 1u), total;
    uint2 guess = qs_guess_cut<CAP>(sc, n, want, tid, sm);
    // All scores of a small row fit the store.
    QsCut cut = {n <= CAP ? 1u : guess.x, max(guess.x, guess.y) + 1u, 0u};
    uint least = guess.x;
    while (true) {
        total = qs_gather<CAP>(sc, n, blocks, cut, tid, sm);
        bool few = total < block_topk && cut.lo > 1u;
        if (!few && total <= CAP) break;
        cut.above = few ? cut.lo : QS_SKIP;
        cut.lo = few ? 1u : cut.lo;
        do {
            // One key overfills the store: its ties go by index.
            if (cut.above - cut.lo == 1u) cut = QsCut{1u, blocks + 1u, cut.lo};
        } while (qs_narrow<CAP>(sc, n, blocks, block_topk, cut, tid, sm) > CAP);
        least = max(cut.lo, cut.tie);
    }

    // `bins` counts, then holds bucket starts, then ends.
    uint above = max(guess.y, least) + 1u, shift = qs_spread(above - least);
#define QS_BIN(I) sm.bins[qs_bucket(sm.keys[I], above, shift)]
    for (uint i = tid; i < total; i += QS_THREADS) atomic_fetch_add_explicit(&QS_BIN(i), 1u, memory_order_relaxed);
    bool even = qs_scan<CAP>(block_topk, tid, sm).y <= QS_THREADS;
    if (!even) qs_sort<CAP>(total, tid, sm);
    for (uint i = tid; i < total && even; i += QS_THREADS)
        sm.order[atomic_fetch_add_explicit(&QS_BIN(i), 1u, memory_order_relaxed)] = ushort(i);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < max(total, block_topk); i += QS_THREADS) {
        uint rank = i, idx = i < total ? sm.idxs[i] : blocks;
        if (i < total && even) {
            uint k = sm.keys[i], b = qs_bucket(k, above, shift), end = atomic_load_explicit(&sm.bins[b], memory_order_relaxed);
            rank = b > 0u ? atomic_load_explicit(&sm.bins[b - 1u], memory_order_relaxed) : 0u;
            for (uint q = rank; q < end && rank < block_topk; q++) {
                uint o = sm.order[q], ko = sm.keys[o];
                rank += uint(ko > k || (ko == k && sm.idxs[o] < idx));
            }
        }
        for (uint j = 0u; j < compress && rank < block_topk; j++) dst[rank * compress + j] = idx * compress + j;
    }
    for (uint i = block_tokens + tid; i < picks; i += QS_THREADS)
        dst[i] = (i < block_tokens + tail) ? n * compress + (i - block_tokens) : QS_SKIP;
}

#define QS_SELECT_ENTRY(NAME, CAP) kernel void NAME( \
    device const float *scores [[buffer(0)]], device const uint *slots [[buffer(1)]], \
    device const uint *positions [[buffer(2)]], device uint *out [[buffer(3)]], constant uint &rows [[buffer(4)]], \
    constant uint &queries [[buffer(5)]], constant uint &blocks [[buffer(6)]], constant uint &picks [[buffer(7)]], \
    constant uint &block_topk [[buffer(8)]], constant uint &compress [[buffer(9)]], constant uint &ragged [[buffer(10)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup QsSelectSmem<CAP> sm; \
    qs_select_body<CAP>( \
        scores, positions, out, rows, queries, blocks, picks, block_topk, compress, ragged, tg.x, tid, sm); }
QS_SELECT_ENTRY(qs_select_512, 1024u)
QS_SELECT_ENTRY(qs_select_1024, 2048u)
QS_SELECT_ENTRY(qs_select_2048, 2560u)
