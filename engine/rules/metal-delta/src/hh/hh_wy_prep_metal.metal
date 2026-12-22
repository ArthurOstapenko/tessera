#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

constant uint MDH_WY_L = 64u;
constant uint MDH_WY_C = 32u;
constant uint MDH_WY_DK = 128u;
constant uint MDH_WY_VTILE = 32u;
constant uint MDH_WY_THREADS = 256u;
constant float MDH_WY_LIMIT = 2048.0f;

using WyDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using WyTgB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;
using WyTgF = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

struct alignas(16) WyChunkDesc {
    uint row_idx[MDH_WY_C];
    uint cnt;
    uint action;
    uint dup_r;
    uint next_cid;
};
static_assert(sizeof(WyChunkDesc) == 144u, "WyChunkDesc size");

struct alignas(16) WyChunkPrepBf16 {
    bfloat t_hi[MDH_WY_L * MDH_WY_L];
    bfloat cq_hi[MDH_WY_C * MDH_WY_L];
    float exp_g[MDH_WY_C];
    float exp_last[MDH_WY_C];
    float beta[MDH_WY_L];
    uint bad;
    uint pad[3];
};
static_assert(sizeof(WyChunkPrepBf16) == 12816u, "WyChunkPrepBf16 size");

struct alignas(16) WyChunkPrepF32 {
    bfloat t_hi[MDH_WY_L * MDH_WY_L];
    bfloat t_lo[MDH_WY_L * MDH_WY_L];
    bfloat cq_hi[MDH_WY_C * MDH_WY_L];
    bfloat cq_lo[MDH_WY_C * MDH_WY_L];
    float exp_g[MDH_WY_C];
    float exp_last[MDH_WY_C];
    float beta[MDH_WY_L];
    uint bad;
    uint pad[3];
};
static_assert(sizeof(WyChunkPrepF32) == 25104u, "WyChunkPrepF32 size");

static inline uint wy_descs_off(uint seqs) {
    return 4u + ((seqs + 3u) & ~3u);
}

static inline void wy_split2(float x, thread bfloat &hi, thread bfloat &lo) {
    hi = bfloat(x);
    lo = bfloat(x - float(hi));
}

static inline void wy_split3(
    float x, thread bfloat &hi, thread bfloat &lo, thread bfloat &rem) {
    hi = bfloat(x);
    float r1 = x - float(hi);
    lo = bfloat(r1);
    rem = bfloat(r1 - float(lo));
}

// Single-TG chunk scan emitting descriptors and overflow flag.
kernel void mdh_wy_scan(
    device const uint *slots [[buffer(0)]],
    device const uint *positions [[buffer(1)]],
    device uint *scan_buf [[buffer(2)]],
    constant uint &seqs [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &max_toks [[buffer(5)]],
    constant uint &max_chunks [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u, lane = tid & 31u;
    threadgroup atomic_uint sm_total;
    threadgroup atomic_uint sm_overflow;
    threadgroup uint sm_rows[8][MDH_WY_C];
    if (tid == 0u) {
        atomic_store_explicit(&sm_total, 0u, memory_order_relaxed);
        atomic_store_explicit(&sm_overflow, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint *seq_head = scan_buf + 4u;
    device WyChunkDesc *descs = (device WyChunkDesc *)(scan_buf + wy_descs_off(seqs));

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
                uint sl = (lane < max_toks) ? slots[cursor + lane] : seq;
                uint po = (lane < max_toks) ? positions[cursor + lane] : 0u;
                uint ppo = simd_shuffle_up(po, ushort(1u));
                bool ok = (lane >= max_toks) ||
                    ((sl == seq) &&
                     (lane == 0u ? (loaded == 0u || (po != 0u && po != prev_pos))
                                 : (po != 0u && po != ppo)));
                if (simd_all(ok)) {
                    uint po0 = simd_shuffle(po, ushort(0u));
                    uint po_last = simd_shuffle(po, ushort(max_toks - 1u));
                    if (lane < max_toks) sm_rows[sg][lane] = cursor + lane;
                    cnt = max_toks;
                    next_cur = cursor + max_toks;
                    action = (loaded == 0u) ? ((po0 == 0u) ? 2u : 1u) : 0u;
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
                        else if (po == pv) { if (c > 0u) break; dr = cur; cur++; break; }
                        else if (po == 0u) { if (c > 0u) break; act = 2u; }
                        sm_rows[sg][c++] = cur++;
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
                cid = atomic_fetch_add_explicit(&sm_total, 1u, memory_order_relaxed);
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
                    atomic_store_explicit(&sm_overflow, 1u, memory_order_relaxed);
                }
            }
            cid = simd_shuffle(cid, ushort(0u));
            if (cid >= max_chunks) break;
            if (lane < cnt) descs[cid].row_idx[lane] = sm_rows[sg][lane];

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
        uint ov = atomic_load_explicit(&sm_overflow, memory_order_relaxed);
        scan_buf[0] = ov ? 0u : atomic_load_explicit(&sm_total, memory_order_relaxed);
        scan_buf[1] = ov;
        scan_buf[2] = 0u;
        scan_buf[3] = 0u;
    }
}

template <uint B, uint TOTAL>
static inline void wy_invert_merge(threadgroup float *L, uint L_len, uint tid) {
    constexpr uint SHIFT = (B == 8u) ? 3u : ((B == 16u) ? 4u : 5u);
    constexpr uint BLK_SHIFT = SHIFT * 2u;
    for (uint idx = tid; idx < TOTAL; idx += MDH_WY_THREADS) {
        uint blk = idx >> BLK_SHIFT;
        uint rb = blk * (2u * B) + B, cb = blk * (2u * B);
        if (rb < L_len) {
            uint lr = (idx >> SHIFT) & (B - 1u), lc = idx & (B - 1u);
            float z = 0.0f;
            for (uint kk = 0u; kk <= lr; kk++) {
                z = fma(L[(rb + lr) * MDH_WY_L + (rb + kk)],
                        L[(rb + kk) * MDH_WY_L + (cb + lc)], z);
            }
            L[(cb + lr) * MDH_WY_L + (rb + lc)] = -z;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < TOTAL; idx += MDH_WY_THREADS) {
        uint blk = idx >> BLK_SHIFT;
        uint rb = blk * (2u * B) + B, cb = blk * (2u * B);
        if (rb < L_len) {
            uint lr = (idx >> SHIFT) & (B - 1u), lc = idx & (B - 1u);
            float tv = 0.0f;
            for (uint kk = lc; kk < B; kk++) {
                tv = fma(L[(cb + lr) * MDH_WY_L + (rb + kk)],
                         L[(cb + kk) * MDH_WY_L + (cb + lc)], tv);
            }
            L[(rb + lr) * MDH_WY_L + (cb + lc)] = tv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Invert unit lower-triangular (I + M) in 64x64 FP32 matrix.
static inline void wy_invert_64x64(
    threadgroup float *L,
    uint L_len,
    uint tid,
    uint sg,
    uint lane) {
    // Invert eight 8x8 diagonal blocks in parallel.
    uint base = sg * 8u;
    if (base < L_len) {
        uint col = base + lane;
        for (uint row = base; row < base + 8u; row++) {
            float a = (lane < 8u) ? L[row * MDH_WY_L + col] : 0.0f;
            float sum = a;
            for (uint kk = base + 1u; kk < row; kk++) {
                float coef = simd_shuffle(a, ushort(kk - base));
                if (lane < 8u && kk > col) sum = fma(coef, L[kk * MDH_WY_L + col], sum);
            }
            if (lane < 8u && col <= row) {
                L[row * MDH_WY_L + col] = (col == row) ? 1.0f : -sum;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (L_len <= 8u) return;
    wy_invert_merge<8u, 256u>(L, L_len, tid);
    if (L_len <= 16u) return;
    wy_invert_merge<16u, 512u>(L, L_len, tid);
    if (L_len <= 32u) return;
    wy_invert_merge<32u, 1024u>(L, L_len, tid);
}

struct WyPrepSmem {
    uint row_idx[MDH_WY_C];
    float g_cum[MDH_WY_C];
    float exp_g[MDH_WY_C];
    float inv_exp_g[MDH_WY_C];
    float exp_last[MDH_WY_C];
    float beta[MDH_WY_L];
    uchar st_tk[MDH_WY_L];
    uchar st_m[MDH_WY_L];
    atomic_uint bad;
    union {
        struct {
            alignas(16) bfloat k_buf[MDH_WY_L * MDH_WY_DK];
            alignas(16) bfloat q_buf[MDH_WY_C * MDH_WY_DK];
        } kq;
        alignas(16) float l_mat[MDH_WY_L * MDH_WY_L];
    } u;
};
static_assert(sizeof(WyPrepSmem) <= 26624u, "WyPrepSmem fits 26 KB");

template <bool F32_KQ, typename PrepT>
static inline void wy_prep_body(
    device const uchar *q, device const uchar *k,
    device const uchar *decay, device const uchar *rate,
    device const uint *scan_buf, device PrepT *preps,
    float scale, uint seqs, uint heads, uint kv_heads, uint store,
    uint2 tg, uint tid, threadgroup WyPrepSmem &sm) {
    uint cid = tg.x, head = tg.y;
    if (cid >= scan_buf[0] || head >= heads) return;
    device const WyChunkDesc *descs = (device const WyChunkDesc *)(scan_buf + wy_descs_off(seqs));
    uint cnt = descs[cid].cnt;
    if (descs[cid].dup_r != 0xFFFFFFFFu || cnt <= 1u) return;

    uint io = (store >> 1u) & 63u, hh = store >> 9u;
    uint qb = io & 1u, kb = (io >> 1u) & 1u, db = (io >> 3u) & 1u, bb = (io >> 4u) & 1u;
    uint kh = head / (heads / kv_heads);
    uint L = cnt * hh;
    uint sg = tid >> 5u, lane = tid & 31u;
    device PrepT &prep = preps[ulong(cid) * ulong(heads) + ulong(head)];

    if (tid < MDH_WY_L) {
        sm.st_tk[tid] = uchar(tid / hh);
        sm.st_m[tid] = uchar(tid % hh);
    }
    if (tid < cnt) sm.row_idx[tid] = descs[cid].row_idx[tid];
    if (tid == 0u) atomic_store_explicit(&sm.bad, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float acc_g = 0.0f;
        bool bad_g = !isfinite(scale) || fabs(scale) > 64.0f;
        for (uint t = 0u; t < cnt; t++) {
            float g = slot_load1(decay, ulong(sm.row_idx[t]) * ulong(heads) + ulong(head), db);
            if (!isfinite(g) || g > 1.0f || g < -40.0f) bad_g = true;
            acc_g += g;
            sm.g_cum[t] = acc_g;
        }
        if (acc_g < -80.0f || acc_g > 8.0f) bad_g = true;
        if (bad_g) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    }
    if (tid < MDH_WY_L) {
        float bv = 0.0f;
        if (tid < L) {
            uint tk = sm.st_tk[tid], mm = sm.st_m[tid];
            bv = slot_load1(
                rate,
                (ulong(sm.row_idx[tk]) * ulong(heads) + ulong(head)) * ulong(hh) + ulong(mm),
                bb);
            if (!isfinite(bv) || fabs(bv) > 16.0f) {
                atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
            }
        }
        sm.beta[tid] = bv;
    }
    // Stage K_hi and Q_hi.
    for (uint idx = tid; idx < (MDH_WY_L * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
        uint st = idx >> 5u, d4 = (idx & 31u) << 2u;
        if (st < L) {
            uint tk = sm.st_tk[st], mm = sm.st_m[st];
            ulong k_off = ((ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * ulong(hh)
                + ulong(mm)) * 128ull + ulong(d4);
            if constexpr (!F32_KQ) {
                *(threadgroup ushort4 *)(&sm.u.kq.k_buf[st * MDH_WY_DK + d4]) =
                    *(device const ushort4 *)(k + (k_off << 1u));
            } else {
                *(threadgroup bfloat4 *)(&sm.u.kq.k_buf[st * MDH_WY_DK + d4]) =
                    bfloat4(slot_load4(k, k_off, kb));
            }
        } else {
            *(threadgroup bfloat4 *)(&sm.u.kq.k_buf[st * MDH_WY_DK + d4]) = bfloat4(bfloat(0.0f));
        }
    }
    for (uint idx = tid; idx < (MDH_WY_C * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
        uint tk = idx >> 5u, d4 = (idx & 31u) << 2u;
        if (tk < cnt) {
            ulong q_off = (ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * 128ull + ulong(d4);
            if constexpr (!F32_KQ) {
                *(threadgroup ushort4 *)(&sm.u.kq.q_buf[tk * MDH_WY_DK + d4]) =
                    *(device const ushort4 *)(q + (q_off << 1u));
            } else {
                *(threadgroup bfloat4 *)(&sm.u.kq.q_buf[tk * MDH_WY_DK + d4]) =
                    bfloat4(slot_load4(q, q_off, qb));
            }
        } else {
            *(threadgroup bfloat4 *)(&sm.u.kq.q_buf[tk * MDH_WY_DK + d4]) = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
        if (tid == 0u) prep.bad = 1u;
        return;
    }
    if (tid < cnt) {
        float gc = sm.g_cum[tid];
        float eg = exp(gc);
        sm.exp_g[tid] = eg;
        sm.inv_exp_g[tid] = (eg > 0.0f) ? (1.0f / eg) : 0.0f;
        sm.exp_last[tid] = exp(sm.g_cum[cnt - 1u] - gc);
    }

    constexpr auto qk_mul_d = matmul2d_descriptor(
        MDH_WY_C, MDH_WY_L, MDH_WY_DK, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto qk_acc_d = matmul2d_descriptor(
        MDH_WY_C, MDH_WY_L, MDH_WY_DK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto kk_mul_d = matmul2d_descriptor(
        MDH_WY_L, MDH_WY_L, MDH_WY_DK, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto kk_acc_d = matmul2d_descriptor(
        MDH_WY_L, MDH_WY_L, MDH_WY_DK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_mul_d, execution_simdgroups<8>> qk_mul;
    matmul2d<qk_acc_d, execution_simdgroups<8>> qk_acc;
    matmul2d<kk_mul_d, execution_simdgroups<8>> kk_mul;
    matmul2d<kk_acc_d, execution_simdgroups<8>> kk_acc;

    WyTgB tk_t(sm.u.kq.k_buf, dextents<int32_t, 2>(int(MDH_WY_DK), int(MDH_WY_L)),
               array<int32_t, 2>({1, int(MDH_WY_DK)}));
    WyTgB tq_t(sm.u.kq.q_buf, dextents<int32_t, 2>(int(MDH_WY_DK), int(MDH_WY_C)),
               array<int32_t, 2>({1, int(MDH_WY_DK)}));

    auto qk = qk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    auto kk = kk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    qk_mul.run(tq_t, tk_t, qk);
    kk_mul.run(tk_t, tk_t, kk);

    if constexpr (F32_KQ) {
        // Add q_lo * k_hi term.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < (MDH_WY_C * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
            uint tk = idx >> 5u, d4 = (idx & 31u) << 2u;
            bfloat4 qlo = bfloat4(bfloat(0.0f));
            if (tk < cnt) {
                ulong q_off = (ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * 128ull + ulong(d4);
                float4 qv = slot_load4(q, q_off, qb);
                qlo = bfloat4(qv - float4(bfloat4(qv)));
            }
            *(threadgroup bfloat4 *)(&sm.u.kq.q_buf[tk * MDH_WY_DK + d4]) = qlo;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qk_acc.run(tq_t, tk_t, qk);
        // Add k_lo terms into qk and kk.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < (MDH_WY_C * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
            uint tk = idx >> 5u, d4 = (idx & 31u) << 2u;
            bfloat4 qhi = bfloat4(bfloat(0.0f));
            if (tk < cnt) {
                ulong q_off = (ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * 128ull + ulong(d4);
                qhi = bfloat4(slot_load4(q, q_off, qb));
            }
            *(threadgroup bfloat4 *)(&sm.u.kq.q_buf[tk * MDH_WY_DK + d4]) = qhi;
        }
        for (uint idx = tid; idx < (MDH_WY_L * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
            uint st = idx >> 5u, d4 = (idx & 31u) << 2u;
            bfloat4 klo = bfloat4(bfloat(0.0f));
            if (st < L) {
                uint tk = sm.st_tk[st], mm = sm.st_m[st];
                ulong k_off = ((ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * ulong(hh)
                    + ulong(mm)) * 128ull + ulong(d4);
                float4 kv = slot_load4(k, k_off, kb);
                klo = bfloat4(kv - float4(bfloat4(kv)));
            }
            *(threadgroup bfloat4 *)(&sm.u.kq.k_buf[st * MDH_WY_DK + d4]) = klo;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qk_acc.run(tq_t, tk_t, qk);
        // Compute k_hi*k_lo^T in two halves, then symmetrize in l_mat.
        auto dk0 = qk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
        auto dk1 = qk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
        for (uint half_r = 0u; half_r < 2u; half_r++) {
            uint r0 = half_r * 32u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < (MDH_WY_C * MDH_WY_DK) / 4u; idx += MDH_WY_THREADS) {
                uint st = r0 + (idx >> 5u), d4 = (idx & 31u) << 2u;
                bfloat4 khi = bfloat4(bfloat(0.0f));
                if (st < L) {
                    uint tk = sm.st_tk[st], mm = sm.st_m[st];
                    ulong k_off = ((ulong(sm.row_idx[tk]) * ulong(kv_heads) + ulong(kh)) * ulong(hh)
                        + ulong(mm)) * 128ull + ulong(d4);
                    khi = bfloat4(slot_load4(k, k_off, kb));
                }
                *(threadgroup bfloat4 *)(&sm.u.kq.q_buf[(idx >> 5u) * MDH_WY_DK + d4]) = khi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (half_r == 0u) qk_mul.run(tq_t, tk_t, dk0);
            else qk_mul.run(tq_t, tk_t, dk1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < dk0.get_capacity(); ++i) {
            if (dk0.is_valid_element(i)) {
                auto at = dk0.get_multidimensional_index(i);
                sm.u.l_mat[uint(at[1]) * MDH_WY_L + uint(at[0])] = dk0[i];
            }
        }
        for (uint16_t i = 0; i < dk1.get_capacity(); ++i) {
            if (dk1.is_valid_element(i)) {
                auto at = dk1.get_multidimensional_index(i);
                sm.u.l_mat[(32u + uint(at[1])) * MDH_WY_L + uint(at[0])] = dk1[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Write C_q directly to prep and M to sm.u.l_mat.
    bool local_bad = false;
    for (uint16_t i = 0; i < qk.get_capacity(); ++i) {
        if (qk.is_valid_element(i)) {
            auto at = qk.get_multidimensional_index(i);
            uint c = uint(at[0]), r = uint(at[1]);
            float cq = 0.0f;
            if (r < cnt && c < L && uint(sm.st_tk[c]) <= r) {
                uint tc = sm.st_tk[c];
                float ratio = (r == tc) ? 1.0f : (sm.exp_g[r] * sm.inv_exp_g[tc]);
                cq = ratio * qk[i];
                if (!isfinite(cq) || fabs(cq) > 32.0f) local_bad = true;
            }
            uint idx = r * MDH_WY_L + c;
            if constexpr (!F32_KQ) {
                prep.cq_hi[idx] = bfloat(cq);
            } else {
                bfloat chi, clo;
                wy_split2(cq, chi, clo);
                prep.cq_hi[idx] = chi;
                prep.cq_lo[idx] = clo;
            }
        }
    }
    for (uint16_t i = 0; i < kk.get_capacity(); ++i) {
        if (kk.is_valid_element(i)) {
            auto at = kk.get_multidimensional_index(i);
            uint c = uint(at[0]), r = uint(at[1]);
            float mval = 0.0f;
            if (r < L && c < r) {
                float dot = kk[i];
                if constexpr (F32_KQ) {
                    dot += sm.u.l_mat[r * MDH_WY_L + c] + sm.u.l_mat[c * MDH_WY_L + r];
                }
                uint tr = sm.st_tk[r], tc = sm.st_tk[c];
                float ratio = (tr == tc) ? 1.0f : (sm.exp_g[tr] * sm.inv_exp_g[tc]);
                mval = sm.beta[r] * ratio * dot;
                if (!isfinite(mval) || fabs(mval) > 8.0f) local_bad = true;
            }
            kk[i] = mval;
        }
    }
    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
        if (tid == 0u) prep.bad = 1u;
        return;
    }
    for (uint16_t i = 0; i < kk.get_capacity(); ++i) {
        if (kk.is_valid_element(i)) {
            auto at = kk.get_multidimensional_index(i);
            sm.u.l_mat[uint(at[1]) * MDH_WY_L + uint(at[0])] = kk[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    wy_invert_64x64(sm.u.l_mat, L, tid, sg, lane);

    for (uint idx = tid; idx < MDH_WY_L * MDH_WY_L; idx += MDH_WY_THREADS) {
        uint r = idx >> 6u, c = idx & 63u;
        float tv = (r < L && c <= r) ? sm.u.l_mat[idx] : 0.0f;
        if (!isfinite(tv) || fabs(tv) > 32.0f) local_bad = true;
        if constexpr (!F32_KQ) {
            prep.t_hi[idx] = bfloat(tv);
        } else {
            bfloat thi, tlo;
            wy_split2(tv, thi, tlo);
            prep.t_hi[idx] = thi;
            prep.t_lo[idx] = tlo;
        }
    }
    if (tid < MDH_WY_C) {
        prep.exp_g[tid] = (tid < cnt) ? sm.exp_g[tid] : 1.0f;
        prep.exp_last[tid] = (tid < cnt) ? sm.exp_last[tid] : 0.0f;
    }
    if (tid < MDH_WY_L) prep.beta[tid] = sm.beta[tid];
    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) prep.bad = atomic_load_explicit(&sm.bad, memory_order_relaxed) ? 1u : 0u;
}

kernel void mdh_wy_prep_bf16(
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
    device const uchar *decay [[buffer(2)]], device const uchar *rate [[buffer(3)]],
    device const uint *scan_buf [[buffer(4)]], device WyChunkPrepBf16 *preps [[buffer(5)]],
    constant float &scale [[buffer(6)]], constant uint &seqs [[buffer(7)]],
    constant uint &heads [[buffer(8)]], constant uint &kv_heads [[buffer(9)]],
    constant uint &store [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup WyPrepSmem sm;
    wy_prep_body<false>(q, k, decay, rate, scan_buf, preps, scale, seqs, heads, kv_heads, store, tg, tid, sm);
}

kernel void mdh_wy_prep_f32(
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
    device const uchar *decay [[buffer(2)]], device const uchar *rate [[buffer(3)]],
    device const uint *scan_buf [[buffer(4)]], device WyChunkPrepF32 *preps [[buffer(5)]],
    constant float &scale [[buffer(6)]], constant uint &seqs [[buffer(7)]],
    constant uint &heads [[buffer(8)]], constant uint &kv_heads [[buffer(9)]],
    constant uint &store [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup WyPrepSmem sm;
    wy_prep_body<true>(q, k, decay, rate, scan_buf, preps, scale, seqs, heads, kv_heads, store, tg, tid, sm);
}

#endif
