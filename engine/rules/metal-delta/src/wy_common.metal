#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

constant uint WY_SCAN_THREADS = 256u;

using WyDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using WyTgB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;

template <uint M, uint N, uint K, bool TL, bool TR, uint NSG>
using WyMul = matmul2d<
    matmul2d_descriptor(int(M), int(N), int(K), TL, TR, true, matmul2d_descriptor::mode::multiply),
    execution_simdgroups<NSG>>;

template <uint M, uint N, uint K, bool TL, bool TR, uint NSG>
using WyAcc = matmul2d<
    matmul2d_descriptor(int(M), int(N), int(K), TL, TR, true, matmul2d_descriptor::mode::multiply_accumulate),
    execution_simdgroups<NSG>>;

static inline WyTgB wy_tg_view_s(threadgroup bfloat *p, uint cols, uint rows, uint stride) {
    return WyTgB(p, dextents<int32_t, 2>(int(cols), int(rows)), array<int32_t, 2>({1, int(stride)}));
}

static inline WyTgB wy_tg_view(threadgroup bfloat *p, uint cols, uint rows) {
    return wy_tg_view_s(p, cols, rows, cols);
}

static inline WyDevB wy_dev_view(device const bfloat *p, uint cols, uint rows, uint stride) {
    return WyDevB((device bfloat *)p, dextents<int32_t, 2>(int(cols), int(rows)), array<int32_t, 2>({1, int(stride)}));
}

template <uint MAX_C>
struct alignas(16) WyChunkDescT {
    uint row_idx[MAX_C];
    uint cnt;
    uint action;
    uint dup_r;
    uint next_cid;
};

static inline uint wy_descs_off(uint seqs) {
    return 4u + ((seqs + 3u) & ~3u);
}

template <uint MAX_C>
struct WyScanSmem {
    atomic_uint total;
    atomic_uint overflow;
    atomic_uint mixed;
    uint rows[8][MAX_C];
};

// Parallel descriptors for one slot without repeated positions.
template <uint MAX_C>
static inline bool wy_scan_run(
    device const uint *slots,
    device const uint *positions,
    device uint *scan_buf,
    uint seqs,
    uint rows,
    uint max_toks,
    uint max_chunks,
    uint tid,
    threadgroup atomic_uint &mixed) {
    uint chunks = (rows + max_toks - 1u) / max_toks;
    uint slot = (rows > 0u) ? slots[0] : seqs;
    bool odd = slot >= seqs || chunks > max_chunks;
    for (uint r = tid; r < rows; r += WY_SCAN_THREADS) {
        uint po = positions[r];
        odd |= slots[r] != slot || (r > 0u && (po == 0u || po == positions[r - 1u]));
    }
    if (odd) atomic_store_explicit(&mixed, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&mixed, memory_order_relaxed) != 0u) return false;

    device WyChunkDescT<MAX_C> *descs =
        (device WyChunkDescT<MAX_C> *)(scan_buf + wy_descs_off(seqs));
    for (uint r = tid; r < rows; r += WY_SCAN_THREADS) descs[r / max_toks].row_idx[r % max_toks] = r;
    for (uint c = tid; c < chunks; c += WY_SCAN_THREADS) {
        descs[c].cnt = min(max_toks, rows - c * max_toks);
        descs[c].action = (c > 0u) ? 0u : ((positions[0] == 0u) ? 2u : 1u);
        descs[c].dup_r = 0xFFFFFFFFu;
        descs[c].next_cid = (c + 1u < chunks) ? c + 1u : 0xFFFFFFFFu;
    }
    for (uint s = tid; s < seqs; s += WY_SCAN_THREADS) {
        scan_buf[4u + s] = (s == slot) ? 0u : 0xFFFFFFFFu;
    }
    if (tid < 4u) scan_buf[tid] = (tid == 0u) ? chunks : 0u;
    return true;
}

// Single-TG chunk scan emitting descriptors and overflow flag.
template <uint MAX_C>
static inline void wy_scan_body(
    device const uint *slots, device const uint *positions, device uint *scan_buf,
    uint seqs, uint rows, uint max_toks, uint max_chunks, uint tid,
    threadgroup WyScanSmem<MAX_C> &sm) {
    uint sg = tid >> 5u, lane = tid & 31u;
    if (tid == 0u) {
        atomic_store_explicit(&sm.total, 0u, memory_order_relaxed);
        atomic_store_explicit(&sm.overflow, 0u, memory_order_relaxed);
        atomic_store_explicit(&sm.mixed, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wy_scan_run<MAX_C>(slots, positions, scan_buf, seqs, rows, max_toks, max_chunks, tid, sm.mixed)) {
        return;
    }

    device uint *seq_head = scan_buf + 4u;
    device WyChunkDescT<MAX_C> *descs =
        (device WyChunkDescT<MAX_C> *)(scan_buf + wy_descs_off(seqs));

    for (uint seq = sg; seq < seqs; seq += 8u) {
        bool hit = false;
        for (uint r = lane; r < rows; r += 32u) {
            if (slots[r] == seq) { hit = true; break; }
        }
        if (!simd_any(hit)) {
            if (lane == 0u) seq_head[seq] = 0xFFFFFFFFu;
            continue;
        }
        uint loaded = 0u, prev_pos = 0xFFFFFFFFu, cursor = 0u;
        uint first_cid = 0xFFFFFFFFu, tail_cid = 0xFFFFFFFFu;
        while (cursor < rows) {
            uint cnt = 0u, next_cur = rows, action = 0u, dup_r = 0xFFFFFFFFu, new_prev = prev_pos;
            bool fast = false;
            if (max_toks <= rows - cursor) {
                uint lim0 = min(max_toks, 32u);
                uint sl0 = (lane < lim0) ? slots[cursor + lane] : seq;
                uint po0 = (lane < lim0) ? positions[cursor + lane] : 0u;
                uint ppo0 = simd_shuffle_up(po0, ushort(1u));
                bool ok0 = (lane >= lim0) ||
                    ((sl0 == seq) &&
                     (lane == 0u ? (loaded == 0u || (po0 != 0u && po0 != prev_pos))
                                 : (po0 != 0u && po0 != ppo0)));
                bool ok = simd_all(ok0);
                uint po_first = simd_shuffle(po0, ushort(0u));
                uint po_last = simd_shuffle(po0, ushort(lim0 - 1u));
                if constexpr (MAX_C > 32u) {
                    if (ok && max_toks > 32u) {
                        uint lim1 = max_toks - 32u;
                        uint sl1 = (lane < lim1) ? slots[cursor + 32u + lane] : seq;
                        uint po1 = (lane < lim1) ? positions[cursor + 32u + lane] : 0u;
                        uint ppo1 = (lane == 0u) ? po_last : simd_shuffle_up(po1, ushort(1u));
                        bool ok1 = (lane >= lim1) ||
                            ((sl1 == seq) && (po1 != 0u) && (po1 != ppo1));
                        ok = simd_all(ok1);
                        po_last = simd_shuffle(po1, ushort(lim1 - 1u));
                    }
                }
                if (ok) {
                    if (lane < lim0) sm.rows[sg][lane] = cursor + lane;
                    if constexpr (MAX_C > 32u) {
                        if (max_toks > 32u && lane < max_toks - 32u) {
                            sm.rows[sg][32u + lane] = cursor + 32u + lane;
                        }
                    }
                    cnt = max_toks; next_cur = cursor + max_toks;
                    action = (loaded == 0u) ? ((po_first == 0u) ? 2u : 1u) : 0u;
                    new_prev = po_last; fast = true;
                }
            }
            if (!fast) {
                if (lane == 0u) {
                    uint c = 0u, cur = cursor, act = 0u, ld = loaded, pv = prev_pos, dr = 0xFFFFFFFFu;
                    while (cur < rows && c < max_toks) {
                        if (slots[cur] != seq) { cur++; continue; }
                        uint po = positions[cur];
                        if (ld == 0u) { ld = 1u; act = (po == 0u) ? 2u : 1u; }
                        else if (po == pv) {
                            if (c > 0u && dr == 0xFFFFFFFFu) break;
                            if (dr == 0xFFFFFFFFu) dr = cur;
                            sm.rows[sg][c++] = cur++;
                            continue;
                        }
                        else if (po == 0u) { if (c > 0u) break; act = 2u; }
                        if (dr != 0xFFFFFFFFu) break;
                        sm.rows[sg][c++] = cur++; pv = po;
                    }
                    cnt = c; next_cur = cur; action = act; dup_r = dr; new_prev = pv;
                }
                cnt = simd_shuffle(cnt, ushort(0u)); next_cur = simd_shuffle(next_cur, ushort(0u));
                action = simd_shuffle(action, ushort(0u)); dup_r = simd_shuffle(dup_r, ushort(0u));
                new_prev = simd_shuffle(new_prev, ushort(0u));
            }
            if (dup_r == 0xFFFFFFFFu && cnt == 0u) break;

            uint cid = 0xFFFFFFFFu;
            if (lane == 0u) {
                cid = atomic_fetch_add_explicit(&sm.total, 1u, memory_order_relaxed);
                if (cid < max_chunks) {
                    if (first_cid == 0xFFFFFFFFu) { first_cid = cid; seq_head[seq] = cid; }
                    else { descs[tail_cid].next_cid = cid; }
                    tail_cid = cid;
                    descs[cid].cnt = cnt; descs[cid].action = action;
                    descs[cid].dup_r = dup_r; descs[cid].next_cid = 0xFFFFFFFFu;
                } else {
                    atomic_store_explicit(&sm.overflow, 1u, memory_order_relaxed);
                }
            }
            cid = simd_shuffle(cid, ushort(0u));
            if (cid >= max_chunks) break;
            for (uint k = lane; k < cnt; k += 32u) descs[cid].row_idx[k] = sm.rows[sg][k];
            cursor = next_cur;
            if (dup_r == 0xFFFFFFFFu) { loaded = 1u; prev_pos = new_prev; }
        }
        if (lane == 0u && first_cid == 0xFFFFFFFFu) seq_head[seq] = 0xFFFFFFFFu;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint ov = atomic_load_explicit(&sm.overflow, memory_order_relaxed);
        scan_buf[0] = ov ? 0u : atomic_load_explicit(&sm.total, memory_order_relaxed);
        scan_buf[1] = ov; scan_buf[2] = 0u; scan_buf[3] = 0u;
    }
}

template <uint B, uint TOTAL, uint L_STRIDE>
static inline void wy_invert_merge(threadgroup float *L, uint L_len, uint tid) {
    constexpr uint SHIFT = (B == 8u) ? 3u : ((B == 16u) ? 4u : 5u);
    constexpr uint BLK_SHIFT = SHIFT * 2u;
    for (uint idx = tid; idx < TOTAL; idx += WY_SCAN_THREADS) {
        uint blk = idx >> BLK_SHIFT;
        uint rb = blk * (2u * B) + B, cb = blk * (2u * B);
        if (rb < L_len) {
            uint lr = (idx >> SHIFT) & (B - 1u), lc = idx & (B - 1u);
            float z = 0.0f;
            for (uint kk = 0u; kk <= lr; kk++) {
                z = fma(L[(rb + lr) * L_STRIDE + (rb + kk)],
                        L[(rb + kk) * L_STRIDE + (cb + lc)], z);
            }
            L[(cb + lr) * L_STRIDE + (rb + lc)] = -z;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < TOTAL; idx += WY_SCAN_THREADS) {
        uint blk = idx >> BLK_SHIFT;
        uint rb = blk * (2u * B) + B, cb = blk * (2u * B);
        if (rb < L_len) {
            uint lr = (idx >> SHIFT) & (B - 1u), lc = idx & (B - 1u);
            float tv = 0.0f;
            for (uint kk = lc; kk < B; kk++) {
                tv = fma(L[(cb + lr) * L_STRIDE + (rb + kk)],
                         L[(cb + kk) * L_STRIDE + (cb + lc)], tv);
            }
            L[(rb + lr) * L_STRIDE + (cb + lc)] = tv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Invert unit lower-triangular (I + M) in FP32 matrix.
template <uint L_STRIDE>
static inline void wy_invert(threadgroup float *L, uint L_len, uint tid, uint sg, uint lane) {
    uint base = sg * 8u;
    if (base < L_len) {
        uint col = base + lane;
        for (uint row = base; row < base + 8u; row++) {
            float a = (lane < 8u) ? L[row * L_STRIDE + col] : 0.0f, sum = a;
            for (uint kk = base + 1u; kk < row; kk++) {
                float coef = simd_shuffle(a, ushort(kk - base));
                if (lane < 8u && kk > col) sum = fma(coef, L[kk * L_STRIDE + col], sum);
            }
            if (lane < 8u && col <= row) L[row * L_STRIDE + col] = (col == row) ? 1.0f : -sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (L_len <= 8u) return;
    wy_invert_merge<8u, (L_STRIDE / 16u) * 64u, L_STRIDE>(L, L_len, tid);
    if (L_len <= 16u) return;
    wy_invert_merge<16u, (L_STRIDE / 32u) * 256u, L_STRIDE>(L, L_len, tid);
    if constexpr (L_STRIDE > 32u) {
        if (L_len <= 32u) return;
        wy_invert_merge<32u, 1024u, L_STRIDE>(L, L_len, tid);
    }
}

template <typename CT>
static inline void wy_zero_ct(thread CT &ct) {
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) if (ct.is_valid_element(i)) ct[i] = 0.0f;
}

template <typename CT>
static inline void wy_scale_ct(thread CT &ct, float s) {
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) if (ct.is_valid_element(i)) ct[i] *= s;
}

template <typename CT>
static inline void wy_load_state(
    thread CT &S, device const float *state, ulong st_base, uint width, uint j_base) {
    for (uint16_t i = 0; i < S.get_capacity(); ++i) {
        if (!S.is_valid_element(i)) continue;
        auto at = S.get_multidimensional_index(i);
        uint j_col = j_base + uint(at[0]), d_row = uint(at[1]);
        S[i] = (j_col < width) ? state[st_base + ulong(d_row) * ulong(width) + ulong(j_col)] : 0.0f;
    }
}

template <typename CT>
static inline void wy_store_state(
    thread const CT &S, device float *keep, ulong st_base, uint width, uint j_base) {
    for (uint16_t i = 0; i < S.get_capacity(); ++i) {
        if (S.is_valid_element(i)) {
            auto at = S.get_multidimensional_index(i);
            uint j_col = j_base + uint(at[0]), d_row = uint(at[1]);
            if (j_col < width) {
                keep[st_base + ulong(d_row) * ulong(width) + ulong(j_col)] = S[i];
            }
        }
    }
}

template <uint VTILE, typename CT>
static inline void wy_pack_s(thread const CT &S, threadgroup bfloat *dst) {
    for (uint16_t i = 0; i < S.get_capacity(); ++i) {
        if (S.is_valid_element(i)) {
            auto at = S.get_multidimensional_index(i);
            dst[uint(at[1]) * VTILE + uint(at[0])] = bfloat(S[i]);
        }
    }
}

template <uint STRIDE, typename CT>
static inline void wy_ct_smem(thread const CT &ct, threadgroup float *dst) {
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto at = ct.get_multidimensional_index(i);
            dst[uint(at[1]) * STRIDE + uint(at[0])] = ct[i];
        }
    }
}

template <typename CT>
static inline void wy_emit_pq(
    thread const CT &pq, threadgroup const uint *row_idx, threadgroup float *last_out,
    device uchar *out, float scale, uint cnt, uint heads, uint head, uint width,
    uint j_base, uint ob) {
    for (uint16_t i = 0; i < pq.get_capacity(); ++i) {
        if (pq.is_valid_element(i)) {
            auto at = pq.get_multidimensional_index(i);
            uint j_col = j_base + uint(at[0]), tk = uint(at[1]);
            if (tk < cnt && j_col < width) {
                float y = pq[i] * scale;
                ulong o_off = (ulong(row_idx[tk]) * ulong(heads) + ulong(head)) * ulong(width)
                    + ulong(j_col);
                slot_store1(out, o_off, y, ob);
                if (tk + 1u == cnt) last_out[uint(at[0])] = y;
            }
        }
    }
}

static inline void wy_copy_dup(
    uint dup_r,
    uint prev_row,
    threadgroup const float *last_out,
    device uchar *out,
    uint heads,
    uint head,
    uint width,
    uint j_base,
    uint ob,
    uint tid,
    uint vtile) {
    if (prev_row != 0xFFFFFFFFu && tid < vtile && j_base + tid < width) {
        ulong dst_o = (ulong(dup_r) * ulong(heads) + ulong(head)) * ulong(width)
            + ulong(j_base + tid);
        slot_store1(out, dst_o, last_out[tid], ob);
    }
}

static inline void wy_ovf_load(
    device const float *state,
    ulong st_base,
    uint width,
    uint j_base,
    uint po,
    uint dk,
    uint vtile,
    uint tid,
    uint threads,
    threadgroup float *seq_s) {
    for (uint idx = tid; idx < dk * vtile; idx += threads) {
        uint d = idx / vtile, vc = idx % vtile;
        seq_s[idx] = (po != 0u && j_base + vc < width)
            ? state[st_base + ulong(d) * ulong(width) + ulong(j_base + vc)]
            : 0.0f;
    }
}

static inline void wy_ovf_store(
    threadgroup const float *seq_s,
    device float *keep,
    ulong st_base,
    uint width,
    uint j_base,
    uint dk,
    uint vtile,
    uint tid,
    uint threads) {
    for (uint idx = tid; idx < dk * vtile; idx += threads) {
        uint d = idx / vtile, vc = idx % vtile;
        if (j_base + vc < width) {
            keep[st_base + ulong(d) * ulong(width) + ulong(j_base + vc)] = seq_s[idx];
        }
    }
}

template <uint DK, uint VTILE, uint L, uint NSG, typename DescT>
static inline auto wy_make_state(
    device const DescT &first_desc,
    device const float *state,
    ulong st_base,
    uint width,
    uint j_base) {
    WyAcc<DK, VTILE, L, true, false, NSG> upd_acc;
    auto S = upd_acc.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    wy_zero_ct(S);
    if (first_desc.dup_r == 0xFFFFFFFFu && first_desc.cnt > 0u && first_desc.action == 1u) {
        wy_load_state(S, state, st_base, width, j_base);
    }
    return S;
}

template <typename DescT, typename ST>
static inline uint wy_begin_chunk(
    device const DescT &desc,
    thread ST &S,
    threadgroup uint *row_idx,
    threadgroup atomic_uint &bad,
    threadgroup const float *last_out,
    device uchar *out,
    uint heads,
    uint head,
    uint width,
    uint j_base,
    uint ob,
    uint skip_out,
    uint tid,
    uint vtile,
    uint prev_row,
    thread bool &loaded) {
    if (desc.dup_r != 0xFFFFFFFFu) {
        if (!skip_out) {
            for (uint di = 0u; di < desc.cnt; di++) {
                wy_copy_dup(desc.row_idx[di], prev_row, last_out, out, heads, head, width, j_base, ob, tid, vtile);
            }
        }
        return 0xFFFFFFFFu;
    }
    uint cnt = desc.cnt;
    if (cnt == 0u) return 0u;
    loaded = true;
    if (tid < cnt) row_idx[tid] = desc.row_idx[tid];
    if (tid == 0u) atomic_store_explicit(&bad, 0u, memory_order_relaxed);
    if (desc.action == 2u) wy_zero_ct(S);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return cnt;
}

#define WY_OVF_LOOP(DK, VTILE, THREADS, COMMIT, SKIP_OUT, ...)                                     \
    do {                                                                                           \
        bool loaded = false;                                                                       \
        uint prev_pos = 0xFFFFFFFFu, prev_row = 0xFFFFFFFFu;                                       \
        for (uint r = 0u; r < rows; r++) {                                                         \
            if (slots[r] != seq) continue;                                                         \
            uint po = positions[r];                                                                \
            if (!loaded) {                                                                         \
                loaded = true;                                                                     \
                wy_ovf_load(state, st_base, width, j_base, po, (DK), (VTILE), tid, (THREADS), sm.u.seq_s); \
                threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
            } else if (po == prev_pos) {                                                           \
                if (!(SKIP_OUT)) {                                                                 \
                    wy_copy_dup(r, prev_row, sm.last_out, out, heads, head, width, j_base, ob, tid, (VTILE)); \
                }                                                                                  \
                continue;                                                                          \
            } else if (po == 0u) {                                                                 \
                for (uint idx = tid; idx < (DK) * (VTILE); idx += (THREADS)) sm.u.seq_s[idx] = 0.0f; \
                threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
            }                                                                                      \
            if (tid == 0u) sm.row_idx[0] = r;                                                      \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                       \
            __VA_ARGS__;                                                                           \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                       \
            prev_pos = po;                                                                         \
            prev_row = r;                                                                          \
        }                                                                                          \
        if ((COMMIT) && loaded) {                                                                  \
            wy_ovf_store(sm.u.seq_s, keep, st_base, width, j_base, (DK), (VTILE), tid, (THREADS)); \
        }                                                                                          \
    } while (false)

constant ushort DM_NO_RUN = 0xFFFFu;

// Finds this thread's runs of four columns.
template <uint RUNS, uint STRIDE, typename CT>
static inline bool dm_runs(thread const CT &ct, thread ushort (&at)[RUNS]) {
    uint cap = ct.get_capacity();
    bool ok = cap == RUNS * 4u;
    #pragma unroll
    for (uint r = 0u; r < RUNS; r++) {
        ushort4 a = ushort4(DM_NO_RUN);
        #pragma unroll
        for (uint u = 0u; u < 4u; u++) {
            uint16_t i = uint16_t(r * 4u + u);
            if (i < cap && ct.is_valid_element(i)) {
                auto x = ct.get_multidimensional_index(i);
                a[u] = ushort(uint(x[1]) * STRIDE + uint(x[0]));
            }
        }
        bool none = all(a == ushort4(DM_NO_RUN));
        bool run = (a.x & 3u) == 0u && all(a == a.x + ushort4(0, 1, 2, 3));
        ok = ok && (none || run);
        at[r] = (none || !run) ? DM_NO_RUN : a.x;
    }
    return ok;
}

template <typename CT>
static inline float4 dm_run4(thread const CT &ct, uint r) {
    uint16_t i = uint16_t(r * 4u);
    return float4(ct[i], ct[i + 1], ct[i + 2], ct[i + 3]);
}

// Loads N vectors at once so their latencies overlap.
template <uint N>
static inline void dm_load_vecs(
    device const uchar *src, thread const ulong (&off)[N], uint bf, thread float4 (&dst)[N]) {
    if (bf) {
        ushort4 raw[N];
        #pragma unroll
        for (uint i = 0u; i < N; i++) raw[i] = *(device const ushort4 *)(src + (off[i] << 1u));
        #pragma unroll
        for (uint i = 0u; i < N; i++) dst[i] = as_type<float4>(uint4(raw[i]) << 16u);
    } else {
        #pragma unroll
        for (uint i = 0u; i < N; i++) dst[i] = *(device const float4 *)(src + (off[i] << 2u));
    }
}

// Inverts a unit lower-triangular 32x32 block, one row per lane.
static inline void dm_invert32(threadgroup float *m, uint lane) {
    uint hi = lane & 16u;
    float4 a[8], d[4], x[4], y[4], z[4];
    #pragma unroll
    for (uint g = 0u; g < 8u; g++) a[g] = *(threadgroup const float4 *)(m + lane * 32u + g * 4u);
    #pragma unroll
    for (uint g = 0u; g < 4u; g++) {
        d[g] = hi ? a[g + 4u] : a[g];
        x[g] = float4(uint4(g * 4u) + uint4(0u, 1u, 2u, 3u) == uint4(lane & 15u));
        y[g] = z[g] = float4(0.0f);
    }
    // Both halves first invert their own diagonal block.
    #pragma unroll
    for (uint c = 0u; c < 15u; c++) {
        float f = -d[c >> 2u][c & 3u];
        #pragma unroll
        for (uint g = 0u; g * 4u <= c; g++) {
            x[g] = fma(float4(f), simd_shuffle(x[g], ushort(hi + c)), x[g]);
        }
    }
    // Then y = M21 T11 and T21 = -T22 y.
    #pragma unroll
    for (uint c = 0u; c < 16u; c++) {
        float f = a[c >> 2u][c & 3u];
        #pragma unroll
        for (uint g = 0u; g * 4u <= c; g++) {
            y[g] = fma(float4(f), simd_broadcast(x[g], ushort(c)), y[g]);
        }
    }
    #pragma unroll
    for (uint c = 0u; c < 16u; c++) {
        float f = -x[c >> 2u][c & 3u];
        #pragma unroll
        for (uint g = 0u; g < 4u; g++) {
            z[g] = fma(float4(f), simd_broadcast(y[g], ushort(16u + c)), z[g]);
        }
    }
    #pragma unroll
    for (uint g = 0u; g < 4u; g++) {
        *(threadgroup float4 *)(m + lane * 32u + g * 4u) = hi ? z[g] : x[g];
        *(threadgroup float4 *)(m + lane * 32u + 16u + g * 4u) = hi ? x[g] : float4(0.0f);
    }
}

// Loads one 64-column value tile, scaled by the row rates.
template <uint YR>
static inline void dm_load_vtile(
    device const uchar *v, thread const ulong (&vo)[YR], thread const ushort (&ya)[YR],
    thread const float (&br)[YR], uint col0, uint width, uint bf, thread bfloat4 (&dst)[YR]) {
    ulong off[YR];
    float4 vf[YR];
    #pragma unroll
    for (uint r = 0u; r < YR; r++) off[r] = vo[r] + ulong(min(col0 + (ya[r] & 60u), width - 4u));
    dm_load_vecs<YR>(v, off, bf, vf);
    #pragma unroll
    for (uint r = 0u; r < YR; r++) {
        dst[r] = (col0 + (ya[r] & 60u) < width) ? bfloat4(vf[r] * br[r]) : bfloat4(bfloat(0.0f));
    }
}

// Moves one tile half between registers and the sequential state.
template <uint RUNS, uint DK, uint VTILE>
static inline void dm_half_out(
    thread const float4 (&s)[RUNS], thread const ushort (&at)[RUNS], threadgroup float *dst, uint col0) {
    constexpr uint HALF = VTILE / 2u;
    #pragma unroll
    for (uint r = 0u; r < RUNS; r++) {
        uint row = at[r] / VTILE, col = at[r] % VTILE;
        if (row < DK && col - col0 < HALF) *(threadgroup float4 *)(dst + row * HALF + col - col0) = s[r];
    }
}

template <uint RUNS, uint DK, uint VTILE>
static inline void dm_half_in(
    threadgroup const float *src, thread const ushort (&at)[RUNS], thread float4 (&s)[RUNS], uint col0) {
    constexpr uint HALF = VTILE / 2u;
    #pragma unroll
    for (uint r = 0u; r < RUNS; r++) {
        uint row = at[r] / VTILE, col = at[r] % VTILE;
        if (row < DK && col - col0 < HALF) s[r] = *(threadgroup const float4 *)(src + row * HALF + col - col0);
    }
}

constant uint WY_REC_SG = 4u;
constant float WY_STATE_LIMIT = 1.0e6f;

template <bool IS_KDA, uint DK, uint VTILE>
static inline void wy_seq_chunk(
    threadgroup float *seq_s, threadgroup const uint *row_idx, threadgroup float *last_out,
    device const uchar *q, device const uchar *k, device const uchar *v,
    device const uchar *decay, device const uchar *rate, device uchar *out,
    float scale, uint heads, uint kv_heads, uint width, uint h, uint kh,
    uint j_base, uint io, uint cnt, uint sg, uint lane) {
    uint qb = io & 1u, kb = (io >> 1u) & 1u, vb = (io >> 2u) & 1u;
    uint db = (io >> 3u) & 1u, bb = (io >> 4u) & 1u, ob = (io >> 5u) & 1u;
    constexpr uint I_PER = DK / 32u;
    uint i_base = lane * I_PER;
    for (uint j_loc = sg; j_loc < VTILE; j_loc += WY_REC_SG) {
        uint j_col = j_base + j_loc;
        if (j_col >= width) continue;
        float sv[I_PER];
        #pragma unroll
        for (uint u = 0u; u < I_PER; u++) sv[u] = seq_s[(i_base + u) * VTILE + j_loc];
        for (uint c = 0u; c < cnt; c++) {
            uint r = row_idx[c];
            ulong rh = ulong(r) * ulong(heads) + ulong(h);
            ulong qk_off = (ulong(r) * ulong(kv_heads) + ulong(kh)) * ulong(DK) + ulong(i_base);
            float beta = slot_load1(rate, rh, bb);
            float v_in = slot_load1(v, rh * ulong(width) + ulong(j_col), vb);
            float p = 0.0f, kv[I_PER], gv[I_PER];
            if constexpr (I_PER == 4u) {
                float4 k4 = slot_load4(k, qk_off, kb);
                kv[0] = k4.x; kv[1] = k4.y; kv[2] = k4.z; kv[3] = k4.w;
            } else {
                float2 k2 = slot_load2(k, qk_off, kb);
                kv[0] = k2.x; kv[1] = k2.y;
            }
            if constexpr (IS_KDA) {
                ulong d_off = rh * ulong(DK) + ulong(i_base);
                if constexpr (I_PER == 4u) {
                    float4 g4 = exp(slot_load4(decay, d_off, db));
                    gv[0] = g4.x; gv[1] = g4.y; gv[2] = g4.z; gv[3] = g4.w;
                } else {
                    float2 g2 = exp(slot_load2(decay, d_off, db));
                    gv[0] = g2.x; gv[1] = g2.y;
                }
            } else {
                float fade = exp(slot_load1(decay, rh, db));
                #pragma unroll
                for (uint u = 0u; u < I_PER; u++) gv[u] = fade;
            }
            #pragma unroll
            for (uint u = 0u; u < I_PER; u++) { sv[u] *= gv[u]; p = fma(sv[u], kv[u], p); }
            float chg = (v_in - simd_sum(p)) * beta;
            float qv[I_PER];
            if constexpr (I_PER == 4u) {
                float4 q4 = slot_load4(q, qk_off, qb);
                qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
            } else {
                float2 q2 = slot_load2(q, qk_off, qb);
                qv[0] = q2.x; qv[1] = q2.y;
            }
            float o = 0.0f;
            #pragma unroll
            for (uint u = 0u; u < I_PER; u++) { sv[u] = fma(kv[u], chg, sv[u]); o = fma(sv[u], qv[u], o); }
            float y = simd_sum(o) * scale;
            if (lane == 0u) {
                slot_store1(out, rh * ulong(width) + ulong(j_col), y, ob);
                if (c + 1u == cnt) last_out[j_loc] = y;
            }
        }
        #pragma unroll
        for (uint u = 0u; u < I_PER; u++) seq_s[(i_base + u) * VTILE + j_loc] = sv[u];
    }
}

template <uint MAX_C, uint DK, uint VTILE>
struct WyChunkRecSmem {
    uint row_idx[MAX_C];
    float last_out[VTILE];
    atomic_uint bad;
    union {
        alignas(16) bfloat s_plane[DK * VTILE];
        alignas(16) float seq_s[DK * VTILE / 2u];
    } u;
};
static_assert(sizeof(WyChunkRecSmem<64u, 128u, 16u>) <= 5120u, "WyChunkRecSmem<64,128,16>");
static_assert(sizeof(WyChunkRecSmem<64u, 64u, 32u>) <= 5120u, "WyChunkRecSmem<64,64,32>");

template <bool IS_KDA, uint C, uint DK, uint VTILE>
static inline void wy_rec_body(
    device const uchar *q, device const uchar *k, device const uchar *v,
    device const uchar *decay, device const uchar *rate, device const uint *slots,
    device const uint *positions, device const float *state, device const uint *scan_buf,
    device const bfloat *preps, device uchar *out, device float *keep,
    float scale, uint seqs, uint heads, uint kv_heads, uint width, uint rows, uint io,
    uint2 tg, uint tid, threadgroup WyChunkRecSmem<C, DK, VTILE> &sm) {
    constexpr uint HALF = VTILE / 2u, ROWS = DK + C;
    constexpr uint RUNS = (VTILE == 16u) ? 2u * ((ROWS + 63u) / 64u) : ROWS / 16u;
    constexpr uint NONE = 0xFFFFFFFFu;
    uint sh = tg.y, seq = sh / heads, head = sh % heads;
    uint j_base = tg.x * VTILE, sg = tid >> 5u, lane = tid & 31u;
    if (seq >= seqs || rows == 0u || j_base >= width) return;

    uint ob = (io >> 5u) & 1u, kh = head / (heads / kv_heads);
    ulong st_base = ulong(sh) * ulong(DK) * ulong(width);
    uint dv_pad = (width + 31u) & ~31u;
    ulong p_stride = ulong(ROWS) * ulong(DK + dv_pad) + (IS_KDA ? ulong((DK + 4u) * 2u) : 8ull);
    uint n_chunks = scan_buf[0];

    WyMul<ROWS, VTILE, DK, false, false, WY_REC_SG> mul;
    auto y = mul.template get_destination_cooperative_tensor<WyDevB, WyTgB, float>();
    ushort at[RUNS];
    bool runs_ok = dm_runs<RUNS, VTILE>(y, at);
    if (tid == 0u) atomic_store_explicit(&sm.bad, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!runs_ok) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The exact path also serves layouts without runs.
    if (scan_buf[1] != 0u || atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
        for (uint hi = 0u; hi < 2u; hi++) {
            uint j_base = tg.x * VTILE + hi * HALF;
            if (j_base >= width) break;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            WY_OVF_LOOP(
                DK, HALF, WY_REC_SG * 32u, true, false,
                wy_seq_chunk<IS_KDA, DK, HALF>(
                    sm.u.seq_s, sm.row_idx, sm.last_out, q, k, v, decay, rate, out, scale,
                    heads, kv_heads, width, head, kh, j_base, io, 1u, sg, lane));
        }
        return;
    }

    device const WyChunkDescT<C> *descs = (device const WyChunkDescT<C> *)(scan_buf + wy_descs_off(seqs));
    uint cid = (scan_buf + 4u)[seq];
    if (cid == NONE) return;

    // Fields: cnt, action, dup_r, next_cid.
    uint4 desc = *(device const uint4 *)&descs[cid].cnt;
    float4 s[RUNS];
    bool warm = desc.z == NONE && desc.x > 0u && desc.y == 1u;
    #pragma unroll
    for (uint r = 0u; r < RUNS; r++) {
        uint row = at[r] / VTILE, col = j_base + at[r] % VTILE;
        s[r] = (warm && row < DK && col < width)
            ? *(device const float4 *)(state + st_base + ulong(row * width + col)) : float4(0.0f);
    }

    bool loaded = false, dup_ok = false;
    while (cid != NONE) {
        uint cnt = desc.x, next = desc.w;
        uint4 ahead = (next != NONE) ? *(device const uint4 *)&descs[next].cnt : uint4(0u);
        if (desc.z != NONE) {
            for (uint di = 0u; di < cnt; di++) {
                wy_copy_dup(descs[cid].row_idx[di], dup_ok ? 0u : NONE, sm.last_out, out, heads, head, width, j_base, ob, tid, VTILE);
            }
            cid = next; desc = ahead;
            continue;
        }
        if (cnt == 0u) break;
        loaded = true;

        device const bfloat *p_a = preps + (ulong(head) * ulong(n_chunks) + ulong(cid)) * p_stride;
        device const bfloat *p_r = p_a + ROWS * DK;
        device const float *p_meta_f = (device const float *)(p_a + ROWS * (DK + dv_pad));
        uint prep_bad = ((device const uint *)p_meta_f)[IS_KDA ? DK : 1u];
        bfloat4 add[RUNS];
        float g_row[RUNS];
        uint src[RUNS];
        #pragma unroll
        for (uint r = 0u; r < RUNS; r++) {
            uint row = (at[r] == DM_NO_RUN) ? 0u : at[r] / VTILE;
            uint col = (at[r] == DM_NO_RUN) ? 0u : at[r] % VTILE;
            add[r] = *(device const bfloat4 *)(p_r + row * dv_pad + j_base + col);
            g_row[r] = (row < DK) ? p_meta_f[IS_KDA ? row : 0u] : 0.0f;
            src[r] = descs[cid].row_idx[(row >= DK) ? row - DK : 0u];
        }

        bool big = false;
        #pragma unroll
        for (uint r = 0u; r < RUNS; r++) {
            if (desc.y == 2u) s[r] = float4(0.0f);
            if (at[r] < DK * VTILE) {
                *(threadgroup bfloat4 *)(sm.u.s_plane + at[r]) = bfloat4(s[r]);
                big |= !all(fabs(s[r]) <= WY_STATE_LIMIT);
            }
        }
        if (big) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cnt > 1u && prep_bad == 0u && atomic_load_explicit(&sm.bad, memory_order_relaxed) == 0u) {
            WyDevB ta = wy_dev_view(p_a, DK, ROWS, DK);
            WyTgB ts = wy_tg_view(sm.u.s_plane, VTILE, DK);
            mul.run(ta, ts, y);
            #pragma unroll
            for (uint r = 0u; r < RUNS; r++) {
                uint16_t i = uint16_t(r * 4u);
                float4 z = float4(y[i], y[i + 1], y[i + 2], y[i + 3]) + float4(add[r]);
                uint row = at[r] / VTILE, col = at[r] % VTILE;
                if (row < DK) {
                    s[r] = fma(s[r], float4(g_row[r]), z);
                } else if (row - DK < cnt && j_base + col < width) {
                    z *= scale;
                    slot_store4(out, (ulong(src[r]) * ulong(heads) + ulong(head)) * ulong(width) + ulong(j_base + col), z, ob);
                    if (row - DK + 1u == cnt) *(threadgroup packed_float4 *)(sm.last_out + col) = z;
                }
            }
        } else {
            if (tid < cnt) sm.row_idx[tid] = descs[cid].row_idx[tid];
            for (uint hi = 0u; hi < 2u; hi++) {
                uint col0 = hi * HALF;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                dm_half_out<RUNS, DK, VTILE>(s, at, sm.u.seq_s, col0);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                wy_seq_chunk<IS_KDA, DK, HALF>(
                    sm.u.seq_s, sm.row_idx, sm.last_out + col0, q, k, v, decay, rate, out, scale,
                    heads, kv_heads, width, head, kh, j_base + col0, io, cnt, sg, lane);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                dm_half_in<RUNS, DK, VTILE>(sm.u.seq_s, at, s, col0);
            }
            if (tid == 0u) atomic_store_explicit(&sm.bad, 0u, memory_order_relaxed);
        }
        dup_ok = true; cid = next; desc = ahead;
        if (cid != NONE) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!loaded) return;
    #pragma unroll
    for (uint r = 0u; r < RUNS; r++) {
        uint row = at[r] / VTILE, col = j_base + at[r] % VTILE;
        if (row < DK && col < width) *(device float4 *)(keep + st_base + ulong(row * width + col)) = s[r];
    }
}

struct WyPrepArgs {
    device const uchar *q, *k, *v, *decay, *rate;
    device const uint *scan_buf;
    device bfloat *preps;
    float scale;
    uint seqs, heads, kv_heads, width, io;
};

template <uint C>
struct WyPrepCtx {
    uint cid, head, sg, lane, n_chunks, cnt, kh, dv_pad, qb, kb, vb, db, bb;
    device const WyChunkDescT<C> *desc;
    device bfloat *p_a, *p_r;
    device float *p_meta_f;
    device uint *p_meta_u;
};

template <bool IS_KDA, uint C, uint DK>
static inline bool wy_prep_init(
    thread const WyPrepArgs &a, uint2 tg, uint tid, thread WyPrepCtx<C> &ctx) {
    ctx.cid = tg.x; ctx.head = tg.y; ctx.sg = tid >> 5u; ctx.lane = tid & 31u;
    ctx.n_chunks = a.scan_buf[0];
    if (ctx.cid >= ctx.n_chunks || ctx.head >= a.heads) return false;
    ctx.desc = ((device const WyChunkDescT<C> *)(a.scan_buf + wy_descs_off(a.seqs))) + ctx.cid;
    ctx.cnt = ctx.desc->cnt;
    if (ctx.desc->dup_r != 0xFFFFFFFFu || ctx.cnt <= 1u) return false;
    ctx.qb = a.io & 1u; ctx.kb = (a.io >> 1u) & 1u; ctx.vb = (a.io >> 2u) & 1u;
    ctx.db = (a.io >> 3u) & 1u; ctx.bb = (a.io >> 4u) & 1u;
    ctx.kh = ctx.head / (a.heads / a.kv_heads);
    ctx.dv_pad = (a.width + 31u) & ~31u;
    ulong base_sz = ulong((DK + C) * (DK + ctx.dv_pad));
    ulong stride = base_sz + (IS_KDA ? ulong(2u * (DK + 4u)) : 8ull);
    ctx.p_a = a.preps + (ulong(ctx.head) * ulong(ctx.n_chunks) + ulong(ctx.cid)) * stride;
    ctx.p_r = ctx.p_a + (DK + C) * DK;
    ctx.p_meta_f = (device float *)(ctx.p_a + base_sz);
    ctx.p_meta_u = (device uint *)ctx.p_meta_f;
    return true;
}

template <uint YR>
static inline void wy_prep_stage_v(
    device const uchar *v, thread const ulong (&vo)[YR], thread const ushort (&y_at)[YR],
    thread const float (&br)[YR], thread const bfloat4 (&vn)[2][YR], uint jv,
    uint col0, uint width, uint vb, threadgroup bfloat *tg_buf) {
    bfloat4 rn[YR];
    if (jv >= 2u) {
        dm_load_vtile<YR>(v, vo, y_at, br, col0, width, vb, rn);
    } else {
        #pragma unroll
        for (uint r = 0u; r < YR; r++) rn[r] = vn[jv & 1u][r];
    }
    #pragma unroll
    for (uint r = 0u; r < YR; r++) {
        if (y_at[r] != DM_NO_RUN) *(threadgroup bfloat4 *)(tg_buf + y_at[r]) = rn[r];
    }
}

template <bool IS_KDA, uint DK, uint XR, uint YR, typename XM, typename YM, typename XT, typename YT>
static inline void wy_prep_emit_tile(
    uint part, bool keys, uint col0, uint dv_pad, uint j, uint J,
    device bfloat *p_a, device bfloat *p_r, thread WyTgB &tf1, thread WyTgB &tf2, thread WyTgB &tr,
    thread XM &x_mul, thread YM &y_mul, thread XT &x, thread YT &y,
    thread const ushort *x_at, thread const ushort *y_at, thread const uint *row,
    thread const bfloat4 *qn, thread const float *eg, thread bool &local_bad) {
    device bfloat *dst = keys ? p_a + col0 : p_r + col0;
    uint ds = keys ? DK : dv_pad, lim = keys ? 64u : dv_pad - col0;
    if (part == 0u) {
        x_mul.run(tf1, tr, x);
        #pragma unroll
        for (uint r = 0u; r < XR; r++) {
            uint c = x_at[r] & 63u;
            if (x_at[r] == DM_NO_RUN || c >= lim) continue;
            float4 o = dm_run4(x, r);
            local_bad |= !all(fabs(o) <= WY_STATE_LIMIT);
            *(device bfloat4 *)(dst + (x_at[r] / 64u) * ds + c) = bfloat4(o);
        }
    } else {
        y_mul.run(tf2, tr, y);
        #pragma unroll
        for (uint r = 0u; r < YR; r++) {
            uint c = y_at[r] & 63u;
            if (y_at[r] == DM_NO_RUN || c >= lim) continue;
            float4 o = dm_run4(y, r);
            device bfloat4 *outp = (device bfloat4 *)(dst + (DK + row[r]) * ds + c);
            if constexpr (IS_KDA) { if (keys) o += float4(*outp); }
            else { if (keys) o = fma(float4(qn[r * J + min(j, J - 1u)]), float4(eg[r]), o); }
            local_bad |= !all(fabs(o) <= WY_STATE_LIMIT);
            *outp = bfloat4(o);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define WY_PREP_ENTRY(NAME, IS_KDA, C, DK, SMEM_DECL, ...)                                        \
kernel void NAME(                                                                                 \
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],                     \
    device const uchar *v [[buffer(2)]], device const uchar *decay [[buffer(3)]],                 \
    device const uchar *rate [[buffer(4)]], device const uint *scan_buf [[buffer(5)]],            \
    device bfloat *preps [[buffer(6)]], constant float &scale [[buffer(7)]],                      \
    constant uint &seqs [[buffer(8)]], constant uint &heads [[buffer(9)]],                        \
    constant uint &kv_heads [[buffer(10)]], constant uint &width [[buffer(11)]],                  \
    constant uint &io [[buffer(12)]],                                                             \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {        \
    WyPrepArgs a = {q, k, v, decay, rate, scan_buf, preps, scale, seqs, heads, kv_heads, width, io}; \
    WyPrepCtx<C> ctx; if (!wy_prep_init<IS_KDA, C, DK>(a, tg, tid, ctx)) return;                  \
    threadgroup SMEM_DECL sm; __VA_ARGS__;                                                        \
}

#define WY_SCAN_ENTRY(NAME, MAX_C)                                                                \
kernel void NAME(                                                                                 \
    device const uint *slots [[buffer(0)]], device const uint *positions [[buffer(1)]],           \
    device uint *scan_buf [[buffer(2)]], constant uint &seqs [[buffer(3)]],                       \
    constant uint &rows [[buffer(4)]], constant uint &max_toks [[buffer(5)]],                     \
    constant uint &max_chunks [[buffer(6)]], uint tid [[thread_index_in_threadgroup]]) {          \
    threadgroup WyScanSmem<MAX_C> sm;                                                             \
    wy_scan_body<MAX_C>(slots, positions, scan_buf, seqs, rows, max_toks, max_chunks, tid, sm);   \
}

#define WY_REC_ENTRY(NAME, IS_KDA, C, DK, VTILE, TILES)                                           \
kernel void NAME(                                                                                 \
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],                     \
    device const uchar *v [[buffer(2)]], device const uchar *decay [[buffer(3)]],                 \
    device const uchar *rate [[buffer(4)]], device const uint *slots [[buffer(5)]],               \
    device const uint *positions [[buffer(6)]], device const float *state [[buffer(7)]],          \
    device const uint *scan_buf [[buffer(8)]], device const bfloat *preps [[buffer(9)]],          \
    device uchar *out [[buffer(10)]], device float *keep [[buffer(11)]],                          \
    constant float &scale [[buffer(12)]], constant uint &seqs [[buffer(13)]],                     \
    constant uint &heads [[buffer(14)]], constant uint &kv_heads [[buffer(15)]],                  \
    constant uint &width [[buffer(16)]], constant uint &rows [[buffer(17)]],                      \
    constant uint &io [[buffer(18)]],                                                             \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {        \
    threadgroup WyChunkRecSmem<C, DK, VTILE> sm;                                                  \
    for (uint i = 0u; i < TILES; i++) {                                                           \
        if (i > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);                              \
        wy_rec_body<IS_KDA, C, DK, VTILE>(                                                        \
            q, k, v, decay, rate, slots, positions, state, scan_buf, preps, out, keep, scale,     \
            seqs, heads, kv_heads, width, rows, io, uint2(tg.x * TILES + i, tg.y), tid, sm);      \
    }                                                                                             \
}
#endif
