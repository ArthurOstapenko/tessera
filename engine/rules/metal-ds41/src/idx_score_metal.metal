// tessera:safe_math
// tessera:metal4
// Metal 4 tensor-op sparse index scorer.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#include <tessera/1/e4m3>

constant constexpr uint IS_THREADS = 256u;
constant constexpr uint IS_SGS = 8u;
constant constexpr uint IS_GH = 32u;
constant constexpr uint IS_BK = 64u;
constant constexpr uint IS_D = 128u;
constant constexpr uint IS_STRIDE = 136u;
constant constexpr uint IS_S_STRIDE = 33u;

using IsDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using IsTgB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;

struct alignas(16) IsSmem {
    bfloat q_s[IS_GH * IS_STRIDE];
    union {
        bfloat k_s[IS_BK * IS_STRIDE];
        float s_s[IS_GH * IS_BK];
    } u;
    float part_s[4u * IS_BK];
    float w_s[IS_GH];
    uint valid_s[IS_BK];
    uint red_s[IS_SGS];
    uint c_lim_s;
};

constant float IS_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline float4 is_fp8_f4(uchar4 r) {
    return float4(FP8_LUT[r.x], FP8_LUT[r.y], FP8_LUT[r.z], FP8_LUT[r.w]);
}

static inline float is_load_w(device const uchar *buf, ulong off, bool bf16) {
    if (bf16) return float(((device const bfloat *)buf)[off]);
    return ((device const float *)buf)[off];
}

static inline void is_load8_bf16(
    device const uchar *buf, ulong off, uint fmt, threadgroup bfloat *dst) {
    if (fmt == 1u) {
        *(threadgroup ulong2 *)dst = *(device const ulong2 *)((device const bfloat *)buf + off);
        return;
    }
    if (fmt == 2u) {
        device const uchar *p = buf + off;
        uchar4 r0 = *(device const uchar4 *)p;
        uchar4 r1 = *(device const uchar4 *)(p + 4u);
        *(threadgroup bfloat4 *)dst = bfloat4(is_fp8_f4(r0));
        *(threadgroup bfloat4 *)(dst + 4u) = bfloat4(is_fp8_f4(r1));
        return;
    }
    if (fmt == 3u) {
        device const uchar *p = buf + (off >> 4ul) * 9ul;
        float sc = FP8_LUT[p[0]];
        uint bo = 1u + (uint(off & 15ul) >> 1u);
        uchar b0 = p[bo];
        uchar b1 = p[bo + 1u];
        uchar b2 = p[bo + 2u];
        uchar b3 = p[bo + 3u];
        float4 f0 = float4(
            IS_E2M1_LUT[b0 & 0xFu], IS_E2M1_LUT[b0 >> 4u],
            IS_E2M1_LUT[b1 & 0xFu], IS_E2M1_LUT[b1 >> 4u]) * sc;
        float4 f1 = float4(
            IS_E2M1_LUT[b2 & 0xFu], IS_E2M1_LUT[b2 >> 4u],
            IS_E2M1_LUT[b3 & 0xFu], IS_E2M1_LUT[b3 >> 4u]) * sc;
        *(threadgroup bfloat4 *)dst = bfloat4(f0);
        *(threadgroup bfloat4 *)(dst + 4u) = bfloat4(f1);
        return;
    }
    device const float *p = (device const float *)buf + off;
    *(threadgroup bfloat4 *)dst = bfloat4(*(device const float4 *)p);
    *(threadgroup bfloat4 *)(dst + 4u) = bfloat4(*(device const float4 *)(p + 4u));
}

static inline ulong is_kept_row(
    uint slot,
    uint pos,
    uint kept_mode,
    uint kept_param,
    uint page_shift,
    uint page_mask,
    device const uint *page_table) {
    if (kept_mode == 0u) return ulong(slot) * ulong(kept_param) + ulong(pos);
    if (kept_mode == 2u) return ulong(slot) * ulong(kept_param) + ulong(pos % kept_param);
    uint pg = page_table[ulong(slot) * ulong(kept_param) + ulong(pos >> page_shift)];
    return (ulong(pg) << page_shift) | ulong(pos & page_mask);
}

static inline bool is_resolve_col(
    uint c,
    uint klen,
    bool has_cand,
    device const uint *cand,
    ulong c_row,
    uint cand_len,
    uint bs,
    bool bs_pow2,
    uint bs_shift,
    thread uint &tok) {
    if (!has_cand) {
        tok = c;
        return c < klen;
    }
    uint cb = bs_pow2 ? (c >> bs_shift) : (c / bs);
    uint rem = bs_pow2 ? (c & (bs - 1u)) : (c % bs);
    if (cb >= cand_len) return false;
    uint b = cand[c_row + ulong(cb)];
    if (b == 0xFFFFFFFFu) return false;
    ulong t = ulong(b) * ulong(bs) + ulong(rem);
    if (t >= ulong(klen)) return false;
    tok = uint(t);
    return true;
}

kernel void ds_score_metal(
    device const uchar *q_buf [[buffer(0)]], device const uchar *w_buf [[buffer(1)]],
    device const uchar *k_buf [[buffer(2)]], device float *scores [[buffer(3)]],
    device const uint *cand [[buffer(4)]], device const uint *slots [[buffer(5)]],
    device const uint *positions [[buffer(6)]], device const uint *page_table [[buffer(7)]],
    constant uint &seqs [[buffer(8)]], constant uint &total_rows [[buffer(9)]],
    constant uint &live_ctx [[buffer(10)]], constant uint &max_cols [[buffer(11)]],
    constant uint &tile_cols [[buffer(12)]], constant uint &ih [[buffer(13)]],
    constant uint &ratio [[buffer(14)]], constant uint &kd [[buffer(15)]],
    constant uint &cand_stride [[buffer(16)]], constant uint &cand_off [[buffer(17)]],
    constant uint &cand_len [[buffer(18)]], constant uint &bs [[buffer(19)]],
    constant uint &kept_param [[buffer(20)]], constant uint &flags [[buffer(21)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup IsSmem sm;
    uint row = tg.x;
    uint c_begin = tg.y * tile_cols;
    uint c_end = min(c_begin + tile_cols, max_cols);
    if (row >= total_rows || c_begin >= c_end) return;

    bool ragged = (flags & 1u) != 0u;
    bool has_cand = (flags & 2u) != 0u;
    uint kept_mode = (flags >> 2u) & 3u;
    bool q_bf16 = ((flags >> 4u) & 1u) != 0u;
    bool w_bf16 = ((flags >> 5u) & 1u) != 0u;
    uint k_fmt = (flags >> 6u) & 3u;
    uint page_shift = (flags >> 8u) & 31u;
    uint page_mask = (1u << page_shift) - 1u;

    ulong row_off = ulong(row) * ulong(max_cols);
    if (!ragged && live_ctx == 0u) return;
    uint s = ragged ? slots[row] : (row / live_ctx);
    uint p = ragged ? positions[row] : (row % live_ctx);
    if (s >= seqs || p >= live_ctx) return;
    uint klen = (p + 1u) / ratio;
    if (klen == 0u || (!has_cand && c_begin >= klen)) return;

    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    bool bs_pow2 = (bs & (bs - 1u)) == 0u;
    uint bs_shift = ctz(bs);
    ulong c_row = ulong(row) * ulong(cand_stride) + ulong(cand_off);
    uint c_lim = has_cand ? c_end : min(c_end, klen);

    if (has_cand) {
        uint cb0 = bs_pow2 ? (c_begin >> bs_shift) : (c_begin / bs);
        uint cb1_raw = bs_pow2 ? ((c_end + bs - 1u) >> bs_shift) : ((c_end + bs - 1u) / bs);
        uint cb1 = min(cb1_raw, cand_len);
        uint last = c_begin;
        for (uint cb = cb0 + tid; cb < cb1; cb += IS_THREADS) {
            uint b = cand[c_row + ulong(cb)];
            if (b != 0xFFFFFFFFu && ulong(b) * ulong(bs) < ulong(klen)) {
                uint hi = min((cb + 1u) * bs, c_end);
                if (hi > last) last = hi;
            }
        }
        last = simd_max(last);
        if (lane == 0u) sm.red_s[simd] = last;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint best = c_begin;
            #pragma unroll
            for (uint w = 0u; w < IS_SGS; w++) best = max(best, sm.red_s[w]);
            sm.c_lim_s = best;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c_lim = sm.c_lim_s;
    }
    // ds_sel_metal only reads valid active columns.
    if (c_lim <= c_begin) return;

    constexpr auto qk_desc = matmul2d_descriptor(
        int(IS_GH), int(IS_BK), int(IS_D), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<IS_SGS>> qk_op;
    auto s_ct = qk_op.get_destination_cooperative_tensor<IsTgB, IsTgB, float>();

    IsTgB tq(sm.q_s, dextents<int32_t, 2>(int(IS_D), int(IS_GH)), array<int32_t, 2>({1, int(IS_STRIDE)}));
    IsTgB tk(sm.u.k_s, dextents<int32_t, 2>(int(IS_D), int(IS_BK)), array<int32_t, 2>({1, int(IS_STRIDE)}));

    uint kr = tid >> 2u;
    uint kt = tid & 3u;
    uint half_k = simd & 1u;
    uint h_grp = simd >> 1u;
    uint rcol = (half_k << 5u) + lane;

    for (uint h0 = 0u; h0 < ih; h0 += IS_GH) {
        uint nh = min(IS_GH, ih - h0);
        if (tid < IS_GH) {
            sm.w_s[tid] = (tid < nh)
                ? is_load_w(w_buf, ulong(row) * ulong(ih) + ulong(h0 + tid), w_bf16)
                : 0.0f;
        }
        for (uint idx = tid; idx < IS_GH * 16u; idx += IS_THREADS) {
            uint h = idx >> 4u;
            uint q8 = idx & 15u;
            threadgroup bfloat *dst = sm.q_s + h * IS_STRIDE + q8 * 8u;
            if (h < nh) {
                ulong qoff = (ulong(row) * ulong(ih) + ulong(h0 + h)) * ulong(IS_D) + ulong(q8 * 8u);
                is_load8_bf16(q_buf, qoff, q_bf16 ? 1u : 0u, dst);
            } else {
                *(threadgroup ulong2 *)dst = ulong2(0ul);
            }
        }

        for (uint c0 = c_begin; c0 < c_lim; c0 += IS_BK) {
            uint cc = c0 + kr;
            uint tok = 0u;
            bool ok = (cc < c_lim) && is_resolve_col(
                cc, klen, has_cand, cand, c_row, cand_len, bs, bs_pow2, bs_shift, tok);
            if (kt == 0u) sm.valid_s[kr] = ok ? 1u : 0u;
            if (ok) {
                ulong k_base = ragged
                    ? is_kept_row(s, tok * ratio, kept_mode, kept_param, page_shift, page_mask, page_table) * ulong(kd)
                    : (ulong(s) * ulong(kept_param) + ulong(tok * ratio + ratio - 1u)) * ulong(IS_D);
                #pragma unroll
                for (uint step = 0u; step < 4u; step++) {
                    uint q8 = kt + step * 4u;
                    is_load8_bf16(
                        k_buf, k_base + ulong(q8 * 8u), k_fmt,
                        sm.u.k_s + kr * IS_STRIDE + q8 * 8u);
                }
            } else {
                #pragma unroll
                for (uint step = 0u; step < 4u; step++) {
                    uint q8 = kt + step * 4u;
                    *(threadgroup ulong2 *)(sm.u.k_s + kr * IS_STRIDE + q8 * 8u) = ulong2(0ul);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            qk_op.run(tq, tk, s_ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
                if (s_ct.is_valid_element(i)) {
                    auto at = s_ct.get_multidimensional_index(i);
                    uint col = uint(at[0]);
                    uint h = uint(at[1]);
                    float v = s_ct[i];
                    sm.u.s_s[h * IS_BK + col] = (h < nh && v > 0.0f) ? (v * sm.w_s[h]) : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bool col_ok = (sm.valid_s[rcol] != 0u);
            float acc = 0.0f;
            uint hb = h_grp * 8u;
            #pragma unroll
            for (uint dh = 0u; dh < 8u; dh++) {
                acc += sm.u.s_s[(hb + dh) * IS_BK + rcol];
            }
            sm.part_s[h_grp * IS_BK + rcol] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < IS_BK) {
                uint c = c0 + tid;
                if (c < c_lim) {
                    if (col_ok) {
                        float tot = sm.part_s[tid]
                            + sm.part_s[IS_BK + tid]
                            + sm.part_s[2u * IS_BK + tid]
                            + sm.part_s[3u * IS_BK + tid];
                        if (h0 == 0u) {
                            scores[row_off + ulong(c)] = tot;
                        } else {
                            scores[row_off + ulong(c)] += tot;
                        }
                    } else if (h0 == 0u) {
                        scores[row_off + ulong(c)] = -INFINITY;
                    }
                }
            }
        }
        if (h0 + IS_GH < ih) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <uint BQ, uint BK>
struct alignas(16) IsSmemBq {
    union {
        bfloat k_s[BK * IS_STRIDE];
        float s_s[(BQ / 2u) * BK * IS_S_STRIDE];
    } u;
    float w_s[BQ * IS_GH];
};

template <uint BK>
static inline void is_load_k_tile(
    device const uchar *k_buf,
    device const uint *page_table,
    threadgroup bfloat *k_s,
    uint s0,
    uint c0,
    uint c_lim,
    bool ragged,
    uint k_fmt,
    uint ratio,
    uint kd,
    uint kept_mode,
    uint kept_param,
    uint page_shift,
    uint page_mask,
    uint tid) {
    constexpr uint K_TPROW = IS_THREADS / BK;
    constexpr uint K_STEPS = 16u / K_TPROW;
    uint kr = tid / K_TPROW;
    uint kt = tid & (K_TPROW - 1u);
    uint cc = c0 + kr;
    if (cc < c_lim) {
        ulong k_base = ragged
            ? is_kept_row(s0, cc * ratio, kept_mode, kept_param, page_shift, page_mask, page_table) * ulong(kd)
            : (ulong(s0) * ulong(kept_param) + ulong(cc * ratio + ratio - 1u)) * ulong(IS_D);
        #pragma unroll
        for (uint step = 0u; step < K_STEPS; step++) {
            uint q8 = kt + step * K_TPROW;
            is_load8_bf16(k_buf, k_base + ulong(q8 * 8u), k_fmt, k_s + kr * IS_STRIDE + q8 * 8u);
        }
    } else {
        #pragma unroll
        for (uint step = 0u; step < K_STEPS; step++) {
            uint q8 = kt + step * K_TPROW;
            *(threadgroup ulong2 *)(k_s + kr * IS_STRIDE + q8 * 8u) = ulong2(0ul);
        }
    }
}

template <uint BK, typename CoOp>
static inline void is_scatter_ct(
    thread CoOp &s_ct,
    threadgroup float *s_s,
    threadgroup const float *w_s,
    uint r_lo,
    uint r_hi) {
    #pragma unroll
    for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
        if (s_ct.is_valid_element(i)) {
            auto at = s_ct.get_multidimensional_index(i);
            uint m_idx = uint(at[1]);
            uint r = m_idx >> 5u;
            if (r >= r_lo && r < r_hi) {
                uint col = uint(at[0]);
                uint h = m_idx & 31u;
                float v = s_ct[i];
                s_s[((r - r_lo) * BK + col) * IS_S_STRIDE + h] =
                    (v > 0.0f) ? (v * w_s[m_idx]) : 0.0f;
            }
        }
    }
}

static inline float is_reduce_pair_16(threadgroup const float *s_s, uint red_base) {
    float acc = 0.0f;
    #pragma unroll
    for (uint dh = 0u; dh < 16u; dh++) {
        acc += s_s[red_base + dh];
    }
    return acc + simd_shuffle_down(acc, 1u);
}

static inline IsDevB is_dev_q(device const uchar *q_buf, uint row, uint nrows) {
    return IsDevB(
        (device bfloat *)q_buf + ulong(row) * ulong(IS_GH) * ulong(IS_D),
        dextents<int32_t, 2>(int(IS_D), int(nrows * IS_GH)),
        array<int32_t, 2>({1, int(IS_D)}));
}

template <uint BK>
static inline IsTgB is_tg_k(threadgroup bfloat *k_s) {
    return IsTgB(
        k_s,
        dextents<int32_t, 2>(int(IS_D), int(BK)),
        array<int32_t, 2>({1, int(IS_STRIDE)}));
}

template <uint BQ, uint BK>
static inline void is_score_single_devq(
    device const uchar *q_buf,
    device const uchar *w_buf,
    device const uchar *k_buf,
    device float *scores,
    device const uint *slots,
    device const uint *positions,
    device const uint *page_table,
    threadgroup IsSmemBq<BQ, BK> &sm,
    uint row,
    uint c_begin,
    uint c_end,
    uint seqs,
    uint live_ctx,
    uint max_cols,
    uint ih,
    uint ratio,
    uint kd,
    uint kept_param,
    bool ragged,
    bool w_bf16,
    uint k_fmt,
    uint kept_mode,
    uint page_shift,
    uint page_mask,
    uint tid) {
    ulong row_off = ulong(row) * ulong(max_cols);
    if (!ragged && live_ctx == 0u) return;
    uint s = ragged ? slots[row] : (row / live_ctx);
    uint p = ragged ? positions[row] : (row % live_ctx);
    if (s >= seqs || p >= live_ctx) return;
    uint klen = (p + 1u) / ratio;
    if (klen == 0u || c_begin >= klen) return;
    uint c_lim = min(c_end, klen);

    if (tid < IS_GH) {
        sm.w_s[tid] = is_load_w(w_buf, ulong(row) * ulong(ih) + ulong(tid), w_bf16);
    }

    constexpr auto qk1_desc = matmul2d_descriptor(
        int(IS_GH), int(BK), int(IS_D), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<qk1_desc, execution_simdgroups<IS_SGS>> qk1_op;
    auto s1_ct = qk1_op.template get_destination_cooperative_tensor<IsDevB, IsTgB, float>();
    auto tq1 = is_dev_q(q_buf, row, 1u);
    auto tk = is_tg_k<BK>(sm.u.k_s);

    uint pair = tid >> 1u;
    uint half_h = tid & 1u;
    uint red_base = pair * IS_S_STRIDE + half_h * 16u;

    for (uint c0 = c_begin; c0 < c_lim; c0 += BK) {
        is_load_k_tile<BK>(
            k_buf, page_table, sm.u.k_s, s, c0, c_lim, ragged, k_fmt,
            ratio, kd, kept_mode, kept_param, page_shift, page_mask, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        qk1_op.run(tq1, tk, s1_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        is_scatter_ct<BK>(s1_ct, sm.u.s_s, sm.w_s, 0u, 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pair < BK) {
            float tot = is_reduce_pair_16(sm.u.s_s, red_base);
            if (half_h == 0u) {
                uint c = c0 + pair;
                if (c < c_lim) scores[row_off + ulong(c)] = tot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint BQ, uint BK>
static inline void ds_score_metal_bq_body(
    device const uchar *q_buf,
    device const uchar *w_buf,
    device const uchar *k_buf,
    device float *scores,
    device const uint *slots,
    device const uint *positions,
    device const uint *page_table,
    threadgroup IsSmemBq<BQ, BK> &sm,
    uint seqs,
    uint total_rows,
    uint live_ctx,
    uint max_cols,
    uint tile_cols,
    uint ih,
    uint ratio,
    uint kd,
    uint kept_param,
    uint flags,
    uint3 tg,
    uint tid) {
    constexpr uint HALF_BQ = BQ / 2u;

    uint row0 = tg.x * BQ;
    uint c_begin = tg.y * tile_cols;
    uint c_end = min(c_begin + tile_cols, max_cols);
    if (row0 >= total_rows || c_begin >= c_end) return;

    uint nq = min(BQ, total_rows - row0);
    bool ragged = (flags & 1u) != 0u;
    bool has_cand = (flags & 2u) != 0u;
    uint kept_mode = (flags >> 2u) & 3u;
    bool q_bf16 = ((flags >> 4u) & 1u) != 0u;
    bool w_bf16 = ((flags >> 5u) & 1u) != 0u;
    uint k_fmt = (flags >> 6u) & 3u;
    uint page_shift = (flags >> 8u) & 31u;
    uint page_mask = (1u << page_shift) - 1u;

    if (!ragged && live_ctx == 0u) return;

    uint s0 = 0u;
    uint klen_max = 0u;
    bool all_fast = (nq == BQ) && !has_cand && q_bf16 && (ih == IS_GH);
    if (all_fast) {
        #pragma unroll
        for (uint r = 0u; r < BQ; r++) {
            uint row = row0 + r;
            uint s = ragged ? slots[row] : (row / live_ctx);
            uint p = ragged ? positions[row] : (row % live_ctx);
            if (r == 0u) s0 = s;
            if (s >= seqs || p >= live_ctx || s != s0) {
                all_fast = false;
            }
            uint kl = (p + 1u) / ratio;
            if (kl > klen_max) klen_max = kl;
        }
    }

    if (!all_fast) {
        for (uint r = 0u; r < nq; r++) {
            is_score_single_devq<BQ, BK>(
                q_buf, w_buf, k_buf, scores, slots, positions, page_table, sm,
                row0 + r, c_begin, c_end, seqs, live_ctx, max_cols, ih, ratio, kd,
                kept_param, ragged, w_bf16, k_fmt, kept_mode, page_shift, page_mask, tid);
        }
        return;
    }

    uint c_lim_max = min(c_end, klen_max);
    if (c_lim_max <= c_begin) return;

    if (tid < BQ * IS_GH) {
        uint r = tid >> 5u;
        uint h = tid & 31u;
        sm.w_s[tid] = is_load_w(w_buf, ulong(row0 + r) * ulong(ih) + ulong(h), w_bf16);
    }

    constexpr auto qk_desc = matmul2d_descriptor(
        int(BQ * IS_GH), int(BK), int(IS_D), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<IS_SGS>> qk_op;
    auto s_ct = qk_op.template get_destination_cooperative_tensor<IsDevB, IsTgB, float>();
    auto tq = is_dev_q(q_buf, row0, BQ);
    auto tk = is_tg_k<BK>(sm.u.k_s);

    uint pair = tid >> 1u;
    uint r_sub = pair / BK;
    uint col_red = pair & (BK - 1u);
    uint half_h = tid & 1u;
    uint red_base = pair * IS_S_STRIDE + half_h * 16u;

    uint row_p0 = row0 + r_sub;
    uint pos_p0 = ragged ? positions[row_p0] : (row_p0 % live_ctx);
    uint klen_p0 = (pos_p0 + 1u) / ratio;
    uint row_p1 = row0 + HALF_BQ + r_sub;
    uint pos_p1 = ragged ? positions[row_p1] : (row_p1 % live_ctx);
    uint klen_p1 = (pos_p1 + 1u) / ratio;

    for (uint c0 = c_begin; c0 < c_lim_max; c0 += BK) {
        is_load_k_tile<BK>(
            k_buf, page_table, sm.u.k_s, s0, c0, c_lim_max, ragged, k_fmt,
            ratio, kd, kept_mode, kept_param, page_shift, page_mask, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        qk_op.run(tq, tk, s_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint pass = 0u; pass < 2u; pass++) {
            uint r_base = pass * HALF_BQ;
            is_scatter_ct<BK>(s_ct, sm.u.s_s, sm.w_s, r_base, r_base + HALF_BQ);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float tot = is_reduce_pair_16(sm.u.s_s, red_base);
            if (half_h == 0u) {
                uint c = c0 + col_red;
                if (c < c_lim_max) {
                    uint row_p = (pass == 0u) ? row_p0 : row_p1;
                    uint klen_p = (pass == 0u) ? klen_p0 : klen_p1;
                    if (c < klen_p) {
                        ulong row_off = ulong(row_p) * ulong(max_cols);
                        scores[row_off + ulong(c)] = tot;
                    }
                }
            }
            if (pass == 0u || c0 + BK < c_lim_max) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

#define DS_SCORE_BQ_KERNEL(NAME, BQ, BK)                                                      \
    kernel void NAME(                                                                         \
        device const uchar *q_buf [[buffer(0)]], device const uchar *w_buf [[buffer(1)]],     \
        device const uchar *k_buf [[buffer(2)]], device float *scores [[buffer(3)]],          \
        device const uint *cand [[buffer(4)]], device const uint *slots [[buffer(5)]],        \
        device const uint *positions [[buffer(6)]], device const uint *page_table [[buffer(7)]], \
        constant uint &seqs [[buffer(8)]], constant uint &total_rows [[buffer(9)]],           \
        constant uint &live_ctx [[buffer(10)]], constant uint &max_cols [[buffer(11)]],       \
        constant uint &tile_cols [[buffer(12)]], constant uint &ih [[buffer(13)]],            \
        constant uint &ratio [[buffer(14)]], constant uint &kd [[buffer(15)]],                \
        constant uint &cand_stride [[buffer(16)]], constant uint &cand_off [[buffer(17)]],    \
        constant uint &cand_len [[buffer(18)]], constant uint &bs [[buffer(19)]],             \
        constant uint &kept_param [[buffer(20)]], constant uint &flags [[buffer(21)]],        \
        uint3 tg [[threadgroup_position_in_grid]],                                            \
        uint tid [[thread_index_in_threadgroup]]) {                                           \
        (void)cand;                                                                           \
        (void)cand_stride;                                                                    \
        (void)cand_off;                                                                       \
        (void)cand_len;                                                                       \
        (void)bs;                                                                             \
        threadgroup IsSmemBq<BQ, BK> sm;                                                      \
        ds_score_metal_bq_body<BQ, BK>(                                                       \
            q_buf, w_buf, k_buf, scores, slots, positions, page_table, sm,                    \
            seqs, total_rows, live_ctx, max_cols, tile_cols, ih, ratio, kd,                   \
            kept_param, flags, tg, tid);                                                      \
    }

DS_SCORE_BQ_KERNEL(ds_score_metal_bq4, 4u, 64u)
DS_SCORE_BQ_KERNEL(ds_score_metal_bq8, 8u, 32u)
