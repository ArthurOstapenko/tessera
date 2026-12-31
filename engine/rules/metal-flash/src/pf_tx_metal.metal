// tessera:metal4
#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant uint ATX_THREADS = 128u;
constant uint ATX_BQ = 64u;
constant uint ATX_BK = 64u;
constant uint ATX_WS = 72u;
constant float ATX_LOG2E = 1.4426950408889634f;

#ifdef X_BF16
typedef bfloat atx_q_t;
#else
typedef float atx_q_t;
#endif

#ifdef Y_BF16
typedef bfloat atx_out_t;
typedef bfloat4 atx_out4_t;
#else
typedef float atx_out_t;
typedef float4 atx_out4_t;
#endif

enum AtxFmt : uint { ATX_F32 = 0u, ATX_BF16 = 1u, ATX_F16 = 2u, ATX_FP8 = 3u, ATX_NVFP4 = 4u };

constant float ATX_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline uint atx_kept_row(
    uint slot, uint pos, uint kept_mode, uint kept_param,
    uint page_shift, uint page_mask, device const uint *page_table) {
    if (kept_mode == 0u) return slot * kept_param + pos;
    if (kept_mode == 2u) return slot * kept_param + (pos % kept_param);
    return (page_table[slot * kept_param + (pos >> page_shift)] << page_shift) | (pos & page_mask);
}

static inline float atx_slot_bias(
    device const float *sb, uint stride, uint slot, uint pos, uint kv_heads, uint kvh) {
    return (stride > 0u && pos < stride)
        ? sb[(ulong(slot) * stride + pos) * kv_heads + kvh] * ATX_LOG2E
        : 0.0f;
}

static inline half2 atx_fp8_pair(uchar2 raw) {
    uint bits = uint(raw.x) | (uint(raw.y) << 16u);
    uint shifted = ((bits & 0x00800080u) << 8u) | ((bits & 0x007F007Fu) << 7u);
    return as_type<half2>(shifted) * half2(256.0h);
}

template <uint FMT>
static inline bfloat4 atx_load4_bf16(device const uchar *base, ulong off) {
    if constexpr (FMT == ATX_BF16) {
        return *(device const bfloat4 *)(base + (off << 1u));
    } else if constexpr (FMT == ATX_F32) {
        return bfloat4(*(device const float4 *)(base + (off << 2u)));
    } else if constexpr (FMT == ATX_F16) {
        return bfloat4(float4(*(device const half4 *)(base + (off << 1u))));
    } else if constexpr (FMT == ATX_FP8) {
        uchar4 raw = *(device const uchar4 *)(base + off);
        return bfloat4(float4(half4(atx_fp8_pair(raw.xy), atx_fp8_pair(raw.zw))));
    } else {
        device const uchar *p = base + (off >> 4ul) * 9ul;
        float sc = float(atx_fp8_pair(uchar2(p[0], 0u)).x);
        uint bo = 1u + (uint(off & 15ul) >> 1u);
        uint b0 = p[bo], b1 = p[bo + 1u];
        return bfloat4(float4(
            ATX_E2M1_LUT[b0 & 0xFu], ATX_E2M1_LUT[b0 >> 4u],
            ATX_E2M1_LUT[b1 & 0xFu], ATX_E2M1_LUT[b1 >> 4u]) * sc);
    }
}

template <uint D, uint FMT>
static inline void atx_stage_kv(
    device const uchar *buf, device const uint *page_table, uint slot, uint k0, uint hi,
    uint kvh, uint kv_heads, uint kept_mode, uint kept_param, uint page_shift, uint page_mask,
    uint tid, threadgroup bfloat *dst) {
    constexpr uint STRIDE = D + 8u;
    if constexpr (FMT == ATX_BF16) {
        constexpr uint VECS = D / 8u, STEP = ATX_THREADS / VECS;
        uint d8 = (tid & (VECS - 1u)) << 3u, r0 = tid / VECS;
        #pragma unroll
        for (uint r = r0; r < ATX_BK; r += STEP) {
            ulong2 v = ulong2(0ul);
            if (k0 + r < hi) {
                uint kr = atx_kept_row(slot, k0 + r, kept_mode, kept_param, page_shift, page_mask, page_table);
                v = *(device const ulong2 *)(buf + (((ulong(kr) * kv_heads + kvh) * D + d8) << 1u));
            }
            *(threadgroup ulong2 *)(dst + r * STRIDE + d8) = v;
        }
    } else {
        constexpr uint VECS = D / 4u, STEP = ATX_THREADS / VECS;
        uint d4 = (tid & (VECS - 1u)) << 2u, r0 = tid / VECS;
        #pragma unroll
        for (uint r = r0; r < ATX_BK; r += STEP) {
            bfloat4 v = bfloat4(0.0bf);
            if (k0 + r < hi) {
                uint kr = atx_kept_row(slot, k0 + r, kept_mode, kept_param, page_shift, page_mask, page_table);
                v = atx_load4_bf16<FMT>(buf, (ulong(kr) * kv_heads + kvh) * D + d4);
            }
            *(threadgroup bfloat4 *)(dst + r * STRIDE + d4) = v;
        }
    }
}

static inline constexpr uint16_t atx_sg_run(uint16_t j, uint16_t e) {
    return ((j >> 1) * 4 + e * 2 + (j & 1)) * 4;
}

template <typename S, typename O>
static inline bool atx_sg_tiles_known(thread const S &s, thread const O &o, uint x0, uint h) {
    bool ok = true;
    for (uint16_t i = 0; i < 32; i++) {
        uint16_t j = i >> 3, e = (i >> 2) & 1, n = i & 3;
        uint16_t at = atx_sg_run(j, e) + n;
        int x = int(x0 + e * 16u + n), y = int(h + j * 8u);
        auto a = s.get_multidimensional_index(at), b = o.get_multidimensional_index(at);
        ok = ok && a[0] == x && a[1] == y && b[0] == x && b[1] == y;
    }
    return simd_all(ok);
}

static inline uint atx_live_span(
    threadgroup const uint *from_s, threadgroup const uint *to_s, uint n,
    thread uint &lo, thread uint &max_from, thread uint &min_to) {
    uint hi = 0u;
    lo = 0xFFFFFFFFu; max_from = 0u; min_to = 0xFFFFFFFFu;
    for (uint i = 0u; i < n; i++) {
        uint f = from_s[i], t = to_s[i];
        if (t > f) { lo = min(lo, f); hi = max(hi, t); max_from = max(max_from, f); min_to = min(min_to, t); }
    }
    if (hi == 0u) { lo = 0u; min_to = 0u; }
    return hi;
}

#define ATX_ARGS                                                                              \
    device const atx_q_t *q [[buffer(0)]], device const uchar *k_buf [[buffer(1)]],           \
    device const uchar *v_buf [[buffer(2)]], device const uint *slots [[buffer(3)]],          \
    device const uint *positions [[buffer(4)]], device const uint *page_table [[buffer(5)]],  \
    device atx_out_t *out [[buffer(6)]], constant float &scale [[buffer(7)]],                 \
    constant uint &rows [[buffer(8)]], constant uint &keys [[buffer(9)]],                     \
    constant uint &heads [[buffer(10)]], constant uint &kv_heads [[buffer(11)]],              \
    constant uint &splits [[buffer(12)]], constant uint &kept_mode [[buffer(13)]],            \
    constant uint &kept_param [[buffer(14)]], constant uint &page_shift [[buffer(15)]],       \
    constant uint &page_mask [[buffer(16)]], constant uint &seqs [[buffer(17)]],              \
    device const float *slot_bias [[buffer(18)]], constant uint &bias_stride [[buffer(19)]],  \
    constant uint &back [[buffer(20)]],                                                       \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

template <uint D, uint FMT>
static inline void atx_slow_row(
    device const atx_q_t *q, device const uchar *k_buf, device const uchar *v_buf,
    device const uint *page_table, device const float *slot_bias, device atx_out_t *out,
    float qscale, uint row, uint head, uint kvh, uint heads, uint kv_heads, uint slot,
    uint k_lo, uint k_hi, uint kept_mode, uint kept_param, uint page_shift, uint page_mask,
    uint bias_stride) {
    float m = -INFINITY, l = 0.0f;
    float acc[D];
    for (uint d = 0u; d < D; d++) acc[d] = 0.0f;
    ulong qb = (ulong(row) * heads + head) * D;
    for (uint kp = k_lo; kp < k_hi; kp++) {
        uint kr = atx_kept_row(slot, kp, kept_mode, kept_param, page_shift, page_mask, page_table);
        ulong kb = (ulong(kr) * kv_heads + kvh) * D;
        float dot = 0.0f;
        for (uint d = 0u; d < D; d += 4u) {
            float4 qv = float4(*(device const vec<atx_q_t, 4> *)(q + qb + d));
            float4 kv = float4(atx_load4_bf16<FMT>(k_buf, kb + d));
            dot += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        }
        float s = dot * qscale + atx_slot_bias(slot_bias, bias_stride, slot, kp, kv_heads, kvh);
        float mn = max(m, s), sf = (mn == -INFINITY) ? 0.0f : mn;
        float a = (l > 0.0f) ? exp2(m - sf) : 0.0f, w = exp2(s - sf);
        m = mn; l = l * a + w;
        for (uint d = 0u; d < D; d += 4u) {
            float4 vv = float4(atx_load4_bf16<FMT>(v_buf, kb + d));
            acc[d] = acc[d] * a + w * vv.x; acc[d + 1] = acc[d + 1] * a + w * vv.y;
            acc[d + 2] = acc[d + 2] * a + w * vv.z; acc[d + 3] = acc[d + 3] * a + w * vv.w;
        }
    }
    float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint d = 0u; d < D; d++) out[qb + d] = atx_out_t(acc[d] * inv);
}

template <uint D, uint FMT>
static inline void atx_pf_slow(
    device const atx_q_t *q, device const uchar *k_buf, device const uchar *v_buf,
    device const uint *page_table, device const float *slot_bias, device atx_out_t *out,
    float qscale, uint q0, uint live_q, uint head, uint kvh, uint heads, uint kv_heads,
    uint slot, uint lo, uint hi, uint kept_mode, uint kept_param, uint page_shift,
    uint page_mask, uint bias_stride, uint tid, threadgroup const uint *from_s,
    threadgroup const uint *to_s) {
    for (uint r = tid; r < live_q; r += ATX_THREADS) {
        uint fl = from_s[r], tl = to_s[r];
        if (tl <= fl) continue;
        atx_slow_row<D, FMT>(
            q, k_buf, v_buf, page_table, slot_bias, out, qscale, q0 + r, head, kvh, heads,
            kv_heads, slot, max(lo, fl), min(hi, tl), kept_mode, kept_param, page_shift,
            page_mask, bias_stride);
    }
}

// Single-simdgroup 32x32 Metal 4 matmul2d FlashAttention-2 prefill (BQ=64, BK=64).
template <uint D, uint FMT>
kernel void am_pf_tx(ATX_ARGS) {
    (void)splits; (void)seqs;
    constexpr uint STRIDE = D + 8u;
    constexpr uint OTILES = D / 64u;
    alignas(16) threadgroup bfloat kv_s[ATX_BK * STRIDE];
    alignas(16) threadgroup bfloat w_s[ATX_BQ * ATX_WS];
    threadgroup float4 sm_max[4u * 8u], sm_psum[4u * 8u];
    threadgroup uint from_s[ATX_BQ], to_s[ATX_BQ], slot_s[ATX_BQ], bad_s;

    uint n_qblk = (rows + ATX_BQ - 1u) / ATX_BQ;
    uint gqa = heads / kv_heads;
    uint kvh = tg.x / (n_qblk * gqa);
    uint rem = tg.x % (n_qblk * gqa);
    uint q_ord = rem / gqa;
    uint qb = (q_ord == 0u) ? 0u : (n_qblk - q_ord);
    uint head = kvh * gqa + (rem % gqa);
    uint q0 = qb * ATX_BQ;
    if (q0 >= rows) return;

    uint live_q = min(ATX_BQ, rows - q0);
    uint sg = tid >> 5u, lane = tid & 31u;
    uint sg_q = sg >> 1u, sg_k = sg & 1u;
    uint h = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    uint x0 = ((lane & 1u) << 2u) | (lane & 8u);
    float qscale = scale * ATX_LOG2E;

    if (tid < ATX_BQ) slot_s[tid] = (tid < live_q) ? slots[q0 + tid] : 0xFFFFFFFFu;
    if (tid == 0u) bad_s = 0u;

    using DevQ = tensor<device atx_q_t, extents<int32_t, D, 32>, tensor_inline>;
    using DynQ = tensor<device atx_q_t, dextents<int32_t, 2>, tensor_inline>;
    using TgK = tensor<threadgroup bfloat, extents<int32_t, D, 32>, tensor_inline>;
    using TgW = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>;
    using TgV = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>;
    constexpr auto qk_d = matmul2d_descriptor(
        32, 32, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_d = matmul2d_descriptor(
        32, 32, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_d, execution_simdgroup> qk_op;
    matmul2d<pv_d, execution_simdgroup> pv_op;
    if (sg == 0u) {
        auto sc = qk_op.template get_destination_cooperative_tensor<DevQ, TgK, float>();
        auto oc = pv_op.template get_destination_cooperative_tensor<TgW, TgV, float>();
        if (!atx_sg_tiles_known(sc, oc, x0, h) && lane == 0u) bad_s = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool same_slot = true;
    for (uint j = 1u; j < live_q; j++) {
        if (slot_s[j] != slot_s[0]) same_slot = false;
    }
    uint max_passes = same_slot ? 1u : live_q;
    uint qr0 = sg_q * 32u;
    uint rem_q = (live_q > qr0) ? min(32u, live_q - qr0) : 0u;
    device atx_q_t *q_ptr = (device atx_q_t *)(q + (ulong(q0 + qr0) * heads + head) * D);
    array<int32_t, 2> q_stride({1, int(heads * D)});
    array<int32_t, 2> kv_stride({1, int(STRIDE)});
    array<int32_t, 2> w_stride({1, int(ATX_WS)});

    for (uint pass = 0u; pass < max_passes; pass++) {
        uint slot = slot_s[pass];
        if (slot != 0xFFFFFFFFu) {
            for (uint j = 0u; j < pass; j++) {
                if (slot_s[j] == slot) slot = 0xFFFFFFFFu;
            }
        }
        if (slot == 0xFFFFFFFFu) continue;
        if (tid < ATX_BQ) {
            bool mine = (tid < live_q && slot_s[tid] == slot);
            uint p = mine ? positions[q0 + tid] : 0u;
            uint to = (p < keys) ? (p + 1u) : keys;
            uint from = (p > back) ? (p - back) : 0u;
            from_s[tid] = mine ? min(from, to) : 0u;
            to_s[tid] = mine ? to : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint lo, max_from, min_to;
        uint hi = atx_live_span(from_s, to_s, ATX_BQ, lo, max_from, min_to);
        if (bad_s != 0u) {
            atx_pf_slow<D, FMT>(
                q, k_buf, v_buf, page_table, slot_bias, out, qscale, q0, live_q, head, kvh, heads,
                kv_heads, slot, lo, hi, kept_mode, kept_param, page_shift, page_mask, bias_stride,
                tid, from_s, to_s);
            if (pass + 1u < max_passes) threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        uint4 from_v, to_v;
        uint row_lo = 0xFFFFFFFFu, row_hi = 0u;
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            uint r = qr0 + h + j * 8u;
            uint fl = from_s[r], tl = to_s[r];
            from_v[j] = fl;
            to_v[j] = tl;
            if (tl > fl) {
                row_lo = min(row_lo, fl);
                row_hi = max(row_hi, tl);
            }
        }
        uint sg_lo = simd_min(row_lo);
        uint sg_hi = simd_max(row_hi);
        bool sg_has_q = (rem_q > 0u) && (sg_hi > sg_lo);
        float4 m_cur = float4(-INFINITY), l_cur = float4(0.0f);
        auto o0 = pv_op.template get_destination_cooperative_tensor<TgW, TgV, float>();
        auto o1 = pv_op.template get_destination_cooperative_tensor<TgW, TgV, float>();
        #pragma unroll
        for (uint16_t i = 0; i < 32; i++) { o0[i] = 0.0f; o1[i] = 0.0f; }

        for (uint k0 = lo; k0 < hi; k0 += ATX_BK) {
            atx_stage_kv<D, FMT>(
                k_buf, page_table, slot, k0, hi, kvh, kv_heads, kept_mode, kept_param,
                page_shift, page_mask, tid, kv_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bool blk_live = sg_has_q && (k0 < sg_hi) && (k0 + ATX_BK > sg_lo);
            uint k_base = k0 + sg_k * 32u;
            bool k_live = blk_live && (k_base < sg_hi) && (k_base + 32u > sg_lo);
            auto qk = qk_op.template get_destination_cooperative_tensor<DevQ, TgK, float>();
            float4 tmax = float4(-INFINITY);
            if (k_live) {
                TgK tk(kv_s + (sg_k * 32u) * STRIDE, extents<int32_t, D, 32>(), kv_stride);
                if (rem_q == 32u) {
                    DevQ tq(q_ptr, extents<int32_t, D, 32>(), q_stride);
                    qk_op.run(tq, tk, qk);
                } else {
                    DynQ tq(q_ptr, dextents<int32_t, 2>(int(D), int(rem_q)), q_stride);
                    qk_op.run(tq, tk, qk);
                }
                bool full_int = (k_base >= max_from) && (k_base + 32u <= min_to) && (k_base + 32u <= hi);
                float4 sb0 = float4(0.0f), sb1 = float4(0.0f);
                if (bias_stride > 0u) {
                    #pragma unroll
                    for (uint n = 0u; n < 4u; n++) {
                        sb0[n] = atx_slot_bias(slot_bias, bias_stride, slot, k_base + x0 + n, kv_heads, kvh);
                        sb1[n] = atx_slot_bias(slot_bias, bias_stride, slot, k_base + x0 + 16u + n, kv_heads, kvh);
                    }
                }
                #pragma unroll
                for (uint16_t j = 0; j < 4; j++) {
                    uint fl = from_v[j], tl = to_v[j];
                    #pragma unroll
                    for (uint16_t e = 0; e < 2; e++) {
                        uint16_t at = atx_sg_run(j, e);
                        float4 sbv = (e == 0) ? sb0 : sb1;
                        #pragma unroll
                        for (uint16_t n = 0; n < 4; n++) {
                            uint kp = k_base + x0 + e * 16u + n;
                            bool seen = (full_int && tl > fl) || (kp >= fl && kp < tl);
                            float v = seen ? (qk[at + n] * qscale + sbv[n]) : -INFINITY;
                            qk[at + n] = v;
                            tmax[j] = max(tmax[j], v);
                        }
                    }
                }
                tmax = max(tmax, simd_shuffle_xor(tmax, 1));
                tmax = max(tmax, simd_shuffle_xor(tmax, 8));
            }
            if ((lane & 9u) == 0u) sm_max[sg * 8u + h] = tmax;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            atx_stage_kv<D, FMT>(
                v_buf, page_table, slot, k0, hi, kvh, kv_heads, kept_mode, kept_param,
                page_shift, page_mask, tid, kv_s);

            float4 rmax = max(sm_max[(sg_q * 2u) * 8u + h], sm_max[(sg_q * 2u + 1u) * 8u + h]);
            float4 next = max(m_cur, rmax);
            float4 safe = select(next, float4(0.0f), next == -INFINITY);
            float4 corr = select(float4(0.0f), exp2(m_cur - safe), l_cur > 0.0f);
            float4 psum = float4(0.0f);
            if (k_live) {
                #pragma unroll
                for (uint16_t j = 0; j < 4; j++) {
                    #pragma unroll
                    for (uint16_t e = 0; e < 2; e++) {
                        uint16_t at = atx_sg_run(j, e);
                        float4 sv = float4(qk[at], qk[at + 1], qk[at + 2], qk[at + 3]);
                        float4 pw = exp2(sv - safe[j]);
                        *(threadgroup bfloat4 *)(w_s + (qr0 + h + j * 8u) * ATX_WS + sg_k * 32u + x0 + e * 16u) = bfloat4(pw);
                        psum[j] += pw.x + pw.y + pw.z + pw.w;
                    }
                }
                psum += simd_shuffle_xor(psum, 1);
                psum += simd_shuffle_xor(psum, 8);
            } else {
                #pragma unroll
                for (uint16_t j = 0; j < 4; j++) {
                    #pragma unroll
                    for (uint16_t e = 0; e < 2; e++) {
                        *(threadgroup bfloat4 *)(w_s + (qr0 + h + j * 8u) * ATX_WS + sg_k * 32u + x0 + e * 16u) = bfloat4(0.0bf);
                    }
                }
            }
            if ((lane & 9u) == 0u) sm_psum[sg * 8u + h] = psum;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (blk_live) {
                m_cur = next;
                l_cur = l_cur * corr + sm_psum[(sg_q * 2u) * 8u + h] + sm_psum[(sg_q * 2u + 1u) * 8u + h];
                if (k0 > lo && any(corr != 1.0f)) {
                    #pragma unroll
                    for (uint16_t i = 0; i < 32; i++) {
                        float c = corr[(i >> 4) * 2 + ((i >> 2) & 1)];
                        o0[i] *= c;
                        if constexpr (OTILES == 2u) o1[i] *= c;
                    }
                }
                uint d_off = sg_k * (D / 2u);
                TgW tw(w_s + qr0 * ATX_WS, extents<int32_t, 64, 32>(), w_stride);
                TgV tv0(kv_s + d_off, extents<int32_t, 32, 64>(), kv_stride);
                pv_op.run(tw, tv0, o0);
                if constexpr (OTILES == 2u) {
                    TgV tv1(kv_s + d_off + 32u, extents<int32_t, 32, 64>(), kv_stride);
                    pv_op.run(tw, tv1, o1);
                }
            }
            if (k0 + ATX_BK < hi) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_has_q) {
            float4 inv = select(float4(0.0f), 1.0f / l_cur, l_cur > 0.0f);
            uint d_off = sg_k * (D / 2u);
            #pragma unroll
            for (uint16_t j = 0; j < 4; j++) {
                if (to_v[j] > from_v[j]) {
                    ulong ob = (ulong(q0 + qr0 + h + j * 8u) * heads + head) * D + d_off + x0;
                    #pragma unroll
                    for (uint16_t e = 0; e < 2; e++) {
                        uint16_t at = atx_sg_run(j, e);
                        float4 v0 = float4(o0[at], o0[at + 1], o0[at + 2], o0[at + 3]) * inv[j];
                        *(device atx_out4_t *)(out + ob + e * 16u) = atx_out4_t(v0);
                        if constexpr (OTILES == 2u) {
                            float4 v1 = float4(o1[at], o1[at + 1], o1[at + 2], o1[at + 3]) * inv[j];
                            *(device atx_out4_t *)(out + ob + 32u + e * 16u) = atx_out4_t(v1);
                        }
                    }
                }
            }
        }
        if (pass + 1u < max_passes) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define ATX_ENTRY(NAME, D, FMT) \
    template [[host_name(#NAME)]] kernel void am_pf_tx<D, FMT>(ATX_ARGS);

#define ATX_DIM(D) \
    ATX_ENTRY(am_pf_tx_##D##_f32, D##u, ATX_F32) \
    ATX_ENTRY(am_pf_tx_##D##_bf16, D##u, ATX_BF16) \
    ATX_ENTRY(am_pf_tx_##D##_f16, D##u, ATX_F16) \
    ATX_ENTRY(am_pf_tx_##D##_fp8, D##u, ATX_FP8) \
    ATX_ENTRY(am_pf_tx_##D##_nvfp4, D##u, ATX_NVFP4)

ATX_DIM(64)
ATX_DIM(128)

// Verifies 16x16 QK, WL, and 16x128 O tensor layouts.
template <typename QK, typename WL, typename O>
static inline bool atx_g16_known(
    thread const QK &qk, thread const WL &wl, thread const O &o, uint x0, uint h) {
    bool ok = (qk.get_capacity() == 8) && (wl.get_capacity() == 8) && (o.get_capacity() == 64);
    if (!ok) return false;
    for (uint16_t j = 0; j < 2; j++) {
        for (uint16_t n = 0; n < 4; n++) {
            uint16_t at = j * 4 + n;
            int x = int(x0 + n), y = int(h + j * 8u);
            auto a = qk.get_multidimensional_index(at);
            auto b = wl.get_multidimensional_index(at);
            ok = ok && a[0] == x && a[1] == y && b[0] == x && b[1] == y;
        }
    }
    for (uint16_t c = 0; c < 8; c++) {
        for (uint16_t j = 0; j < 2; j++) {
            for (uint16_t n = 0; n < 4; n++) {
                uint16_t at = (c * 2 + j) * 4 + n;
                int x = int(c * 16u + x0 + n), y = int(h + j * 8u);
                auto d = o.get_multidimensional_index(at);
                ok = ok && d[0] == x && d[1] == y;
            }
        }
    }
    return simd_all(ok);
}

// Zero-smem Metal 4 GQA-16 BF16 prefill (4 rows/TG, BK=16).
kernel void am_pf_g16_bf16(ATX_ARGS) {
    (void)splits; (void)seqs;
    constexpr uint D = 128u, BK = 16u;
    uint n_qblk = (rows + 3u) >> 2u;
    uint gqa = heads / kv_heads;
    uint g_sub = gqa >> 4u;
    uint kvh = tg.x / (n_qblk * g_sub);
    uint rem = tg.x % (n_qblk * g_sub);
    uint q_ord = rem / g_sub;
    uint hg = rem % g_sub;
    uint qb = (q_ord == 0u) ? 0u : (n_qblk - q_ord);
    uint sg = tid >> 5u, lane = tid & 31u;
    uint q_row = qb * 4u + sg;
    if (q_row >= rows) return;

    uint head0 = kvh * gqa + (hg << 4u);
    uint slot = slots[q_row];
    uint pos = positions[q_row];
    uint sg_to = (pos < keys) ? (pos + 1u) : keys;
    uint sg_from = min((pos > back) ? (pos - back) : 0u, sg_to);
    uint h = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    uint x0 = ((lane & 1u) << 2u) | (lane & 8u);
    float qscale = scale * ATX_LOG2E;

    using DevQ = tensor<device atx_q_t, extents<int32_t, 128, 16>, tensor_inline>;
    using DevKV = tensor<device bfloat, extents<int32_t, 128, 16>, tensor_inline>;
    using DevW = tensor<device bfloat, extents<int32_t, 16, 16>, tensor_inline>;
    using DynKV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    constexpr auto qk_d = matmul2d_descriptor(
        16, 16, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_d = matmul2d_descriptor(
        16, 128, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_d, execution_simdgroup> qk_op;
    matmul2d<pv_d, execution_simdgroup> pv_op;

    auto ql = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto wl = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<DevW, DevKV, float>();
    auto chk = qk_op.template get_destination_cooperative_tensor<DevKV, DevKV, float>();
    if (!atx_g16_known(chk, wl, o0, x0, h)) {
        if (lane < 16u) {
            atx_slow_row<128u, ATX_BF16>(
                q, k_buf, v_buf, page_table, slot_bias, out, qscale, q_row, head0 + lane, kvh,
                heads, kv_heads, slot, sg_from, sg_to, kept_mode, kept_param, page_shift,
                page_mask, bias_stride);
        }
        return;
    }

    device atx_q_t *q_ptr = (device atx_q_t *)(q + (ulong(q_row) * heads + head0) * D);
#ifdef X_BF16
    DevQ tq(q_ptr, extents<int32_t, 128, 16>(), array<int32_t, 2>({1, int(D)}));
    ql.load(tq);
#else
    for (uint16_t i = 0; i < ql.get_capacity(); i++) {
        auto at = ql.get_multidimensional_index(i);
        ql[i] = bfloat(q_ptr[uint(at[1]) * D + uint(at[0])]);
    }
#endif
    #pragma unroll
    for (uint16_t i = 0; i < 64; i++) o0[i] = 0.0f;

    device const bfloat *kb = (device const bfloat *)k_buf;
    device const bfloat *vb = (device const bfloat *)v_buf;
    array<int32_t, 2> kv_stride({1, int(kv_heads * D)});
    float2 m_cur = float2(-INFINITY), l_cur = float2(0.0f);
    uint k_start = sg_from & ~15u;

    for (uint k0 = k_start; k0 < sg_to; k0 += BK) {
        uint kr = atx_kept_row(slot, k0, kept_mode, kept_param, page_shift, page_mask, page_table);
        ulong kv_off = (ulong(kr) * kv_heads + kvh) * D;
        device bfloat *kp = (device bfloat *)(kb + kv_off);
        device bfloat *vp = (device bfloat *)(vb + kv_off);
        uint rem_k = min(BK, sg_to - k0);

        auto qk = qk_op.template get_destination_cooperative_tensor<DevKV, DevKV, float>();
        if (rem_k == BK) {
            DevKV tk(kp, extents<int32_t, 128, 16>(), kv_stride);
            qk_op.run(ql, tk, qk);
        } else {
            DynKV tk(kp, dextents<int32_t, 2>(int(D), int(rem_k)), kv_stride);
            qk_op.run(ql, tk, qk);
        }

        bool full_int = (k0 >= sg_from) && (rem_k == BK);
        float4 sbv = float4(0.0f);
        if (bias_stride > 0u) {
            #pragma unroll
            for (uint n = 0u; n < 4u; n++) {
                sbv[n] = atx_slot_bias(slot_bias, bias_stride, slot, k0 + x0 + n, kv_heads, kvh);
            }
        }
        float2 tmax = float2(-INFINITY);
        #pragma unroll
        for (uint16_t j = 0; j < 2; j++) {
            uint16_t at = j * 4;
            #pragma unroll
            for (uint16_t n = 0; n < 4; n++) {
                uint kp_idx = k0 + x0 + n;
                bool seen = full_int || (kp_idx >= sg_from && kp_idx < sg_to);
                float v = seen ? (qk[at + n] * qscale + sbv[n]) : -INFINITY;
                qk[at + n] = v;
                tmax[j] = max(tmax[j], v);
            }
        }
        tmax = max(tmax, simd_shuffle_xor(tmax, 1));
        tmax = max(tmax, simd_shuffle_xor(tmax, 8));
        float2 next = max(m_cur, tmax);
        float2 safe = select(next, float2(0.0f), next == -INFINITY);
        float2 corr = select(float2(0.0f), exp2(m_cur - safe), l_cur > 0.0f);
        float2 psum = float2(0.0f);
        #pragma unroll
        for (uint16_t j = 0; j < 2; j++) {
            uint16_t at = j * 4;
            float4 sv = float4(qk[at], qk[at + 1], qk[at + 2], qk[at + 3]);
            float4 pw = exp2(sv - safe[j]);
            bfloat4 bw = bfloat4(pw);
            wl[at] = bw.x; wl[at + 1] = bw.y; wl[at + 2] = bw.z; wl[at + 3] = bw.w;
            psum[j] += pw.x + pw.y + pw.z + pw.w;
        }
        psum += simd_shuffle_xor(psum, 1);
        psum += simd_shuffle_xor(psum, 8);
        m_cur = next;
        l_cur = l_cur * corr + psum;
        if (k0 > k_start && any(corr != 1.0f)) {
            #pragma unroll
            for (uint16_t i = 0; i < 64; i += 4) {
                float c = corr[(i >> 2) & 1];
                o0[i] *= c; o0[i + 1] *= c; o0[i + 2] *= c; o0[i + 3] *= c;
            }
        }
        if (rem_k == BK) {
            DevKV tv(vp, extents<int32_t, 128, 16>(), kv_stride);
            pv_op.run(wl, tv, o0);
        } else {
            DynKV tv(vp, dextents<int32_t, 2>(int(D), int(rem_k)), kv_stride);
            pv_op.run(wl, tv, o0);
        }
    }

    float2 inv = select(float2(0.0f), 1.0f / l_cur, l_cur > 0.0f);
    ulong ob_row0 = (ulong(q_row) * heads + head0 + h) * D + x0;
    ulong ob_row1 = (ulong(q_row) * heads + head0 + h + 8u) * D + x0;
    #pragma unroll
    for (uint16_t c = 0; c < 8; c++) {
        uint16_t i0 = c * 8, i1 = c * 8 + 4;
        *(device atx_out4_t *)(out + ob_row0 + c * 16u) =
            atx_out4_t(float4(o0[i0], o0[i0 + 1], o0[i0 + 2], o0[i0 + 3]) * inv[0]);
        *(device atx_out4_t *)(out + ob_row1 + c * 16u) =
            atx_out4_t(float4(o0[i1], o0[i1 + 1], o0[i1 + 2], o0[i1 + 3]) * inv[1]);
    }
}
#endif
