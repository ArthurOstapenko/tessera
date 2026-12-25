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
    matmul2d_descriptor(
        int(M), int(N), int(K), TL, TR, true, matmul2d_descriptor::mode::multiply_accumulate),
    execution_simdgroups<NSG>>;

static inline WyTgB wy_tg_view_s(threadgroup bfloat *p, uint cols, uint rows, uint stride) {
    return WyTgB(p, dextents<int32_t, 2>(int(cols), int(rows)), array<int32_t, 2>({1, int(stride)}));
}

static inline WyTgB wy_tg_view(threadgroup bfloat *p, uint cols, uint rows) {
    return wy_tg_view_s(p, cols, rows, cols);
}

static inline WyDevB wy_dev_view(device const bfloat *p, uint cols, uint rows, uint stride) {
    return WyDevB(
        (device bfloat *)p,
        dextents<int32_t, 2>(int(cols), int(rows)),
        array<int32_t, 2>({1, int(stride)}));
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
    device const uint *slots,
    device const uint *positions,
    device uint *scan_buf,
    uint seqs,
    uint rows,
    uint max_toks,
    uint max_chunks,
    uint tid,
    threadgroup WyScanSmem<MAX_C> &sm) {
    uint sg = tid >> 5u, lane = tid & 31u;
    if (tid == 0u) {
        atomic_store_explicit(&sm.total, 0u, memory_order_relaxed);
        atomic_store_explicit(&sm.overflow, 0u, memory_order_relaxed);
        atomic_store_explicit(&sm.mixed, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wy_scan_run<MAX_C>(
            slots, positions, scan_buf, seqs, rows, max_toks, max_chunks, tid, sm.mixed)) {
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
                    cnt = max_toks;
                    next_cur = cursor + max_toks;
                    action = (loaded == 0u) ? ((po_first == 0u) ? 2u : 1u) : 0u;
                    new_prev = po_last;
                    fast = true;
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
                        sm.rows[sg][c++] = cur++;
                        pv = po;
                    }
                    cnt = c; next_cur = cur; action = act; dup_r = dr; new_prev = pv;
                }
                cnt = simd_shuffle(cnt, ushort(0u));
                next_cur = simd_shuffle(next_cur, ushort(0u));
                action = simd_shuffle(action, ushort(0u));
                dup_r = simd_shuffle(dup_r, ushort(0u));
                new_prev = simd_shuffle(new_prev, ushort(0u));
            }
            if (dup_r == 0xFFFFFFFFu && cnt == 0u) break;

            uint cid = 0xFFFFFFFFu;
            if (lane == 0u) {
                cid = atomic_fetch_add_explicit(&sm.total, 1u, memory_order_relaxed);
                if (cid < max_chunks) {
                    if (first_cid == 0xFFFFFFFFu) {
                        first_cid = cid;
                        seq_head[seq] = cid;
                    } else {
                        descs[tail_cid].next_cid = cid;
                    }
                    tail_cid = cid;
                    descs[cid].cnt = cnt;
                    descs[cid].action = action;
                    descs[cid].dup_r = dup_r;
                    descs[cid].next_cid = 0xFFFFFFFFu;
                } else {
                    atomic_store_explicit(&sm.overflow, 1u, memory_order_relaxed);
                }
            }
            cid = simd_shuffle(cid, ushort(0u));
            if (cid >= max_chunks) break;
            for (uint k = lane; k < cnt; k += 32u) {
                descs[cid].row_idx[k] = sm.rows[sg][k];
            }

            cursor = next_cur;
            if (dup_r == 0xFFFFFFFFu) {
                loaded = 1u;
                prev_pos = new_prev;
            }
        }
        if (lane == 0u && first_cid == 0xFFFFFFFFu) seq_head[seq] = 0xFFFFFFFFu;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint ov = atomic_load_explicit(&sm.overflow, memory_order_relaxed);
        scan_buf[0] = ov ? 0u : atomic_load_explicit(&sm.total, memory_order_relaxed);
        scan_buf[1] = ov;
        scan_buf[2] = 0u;
        scan_buf[3] = 0u;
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
static inline void wy_invert(
    threadgroup float *L,
    uint L_len,
    uint tid,
    uint sg,
    uint lane) {
    uint base = sg * 8u;
    if (base < L_len) {
        uint col = base + lane;
        for (uint row = base; row < base + 8u; row++) {
            float a = (lane < 8u) ? L[row * L_STRIDE + col] : 0.0f;
            float sum = a;
            for (uint kk = base + 1u; kk < row; kk++) {
                float coef = simd_shuffle(a, ushort(kk - base));
                if (lane < 8u && kk > col) sum = fma(coef, L[kk * L_STRIDE + col], sum);
            }
            if (lane < 8u && col <= row) {
                L[row * L_STRIDE + col] = (col == row) ? 1.0f : -sum;
            }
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
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }
}

template <typename CT>
static inline void wy_scale_ct(thread CT &ct, float s) {
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] *= s;
    }
}

template <typename CT>
static inline void wy_load_state(
    thread CT &S, device const float *state, ulong st_base, uint width, uint j_base) {
    for (uint16_t i = 0; i < S.get_capacity(); ++i) {
        if (S.is_valid_element(i)) {
            auto at = S.get_multidimensional_index(i);
            uint j_col = j_base + uint(at[0]), d_row = uint(at[1]);
            S[i] = (j_col < width)
                ? state[st_base + ulong(d_row) * ulong(width) + ulong(j_col)]
                : 0.0f;
        }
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
    thread const CT &pq,
    threadgroup const uint *row_idx,
    threadgroup float *last_out,
    device uchar *out,
    float scale,
    uint cnt,
    uint heads,
    uint head,
    uint width,
    uint j_base,
    uint ob) {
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
#endif
