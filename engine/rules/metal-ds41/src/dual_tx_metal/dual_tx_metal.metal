// tessera:safe_math
// tessera:metal4
#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant float DUAL_LOG2E = 1.4426950408889634f;
constant uint DUAL_DIM = 512u;
constant uint DUAL_MERGE_THREADS = 256u;

using DualDevF = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
using DualDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using DualTgB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;
using DualTgF = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
using DualTgB128x64 = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>;
using DualTgB64x32 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>;

struct DualCtx {
    device const uchar *q_buf;
    device const uchar *swa_buf;
    device const uchar *comp_buf;
    device const uint *ids;
    device const uchar *sinks;
    device const uint *slots;
    device const uint *positions;
    device const uint *swa_pt;
    device const uint *comp_pt;
    device uchar *out_buf;
    float scale;
    uint seqs, rows, live_ctx, heads, splits;
    uint window, ratio, id_stride, topk, cd;
    uint swa_param, swa_pshift, comp_param, comp_pshift, flags;
};

template <uint GH, uint BK, uint STRIDE>
struct DualTxSmem {
    bfloat kv_s[BK * STRIDE];
    union {
        float s_s[GH * BK];
        bfloat p_s[GH * BK];
    } sp;
    float m_s[GH];
    float l_s[GH];
    float corr_s[GH];
    ulong koff_s[BK];
    uint ksrc_s[BK];
    atomic_uint any_corr;
    uint any_key;
};

template <uint GH, uint BK, uint STRIDE>
struct DualTxSplitSmem {
    bfloat kv_s[BK * STRIDE];
    float s_s[GH * BK];
    bfloat p_s[GH * BK];
    float m_s[GH];
    float l_s[GH];
    float corr_s[GH];
    ulong koff_s[BK];
    uint ksrc_s[BK];
    atomic_uint any_corr;
    uint any_key;
};

constant float DUAL_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline half4 dual_fp8_h4(uchar4 raw) {
    uint2 u = uint2(uint(raw.x) | (uint(raw.y) << 16u), uint(raw.z) | (uint(raw.w) << 16u));
    uint2 s = (u & 0x00800080u) << 8u;
    uint2 m = u & 0x007F007Fu;
    half4 norm = as_type<half4>(s | ((m << 7u) + 0x20002000u));
    half4 sub = as_type<half4>(s | 0x40004000u | m) - as_type<half4>(s | 0x40004000u);
    return select(norm, sub, abs(norm) < half4(0.015625h));
}

static inline float4 dual_fp8_f4(uchar4 raw) {
    bool4 is_nan = (raw & uchar4(0x7Fu)) == uchar4(0x7Fu);
    return select(float4(dual_fp8_h4(raw)), float4(NAN), is_nan);
}

static inline float dual_e4m3_to_f32(uchar x) {
    uint u = uint(x);
    if ((u & 0x7Fu) == 0x7Fu) return NAN;
    uint s = (u & 0x80u) << 8u;
    uint m = u & 0x7Fu;
    half norm = as_type<half>(ushort(s | ((m << 7u) + 0x2000u)));
    half sub = as_type<half>(ushort(s | 0x1800u)) * half(m);
    return float(select(norm, sub, m < 8u));
}

static inline float4 dual_nvfp4_f4(device const uchar *buf, ulong off) {
    device const uchar *p = buf + (off >> 4ull) * 9ull;
    float sc = dual_e4m3_to_f32(p[0]);
    uint bo = 1u + (uint(off & 15ull) >> 1u);
    uchar b0 = p[bo], b1 = p[bo + 1u];
    return float4(
        DUAL_E2M1_LUT[b0 & 0xFu], DUAL_E2M1_LUT[b0 >> 4u],
        DUAL_E2M1_LUT[b1 & 0xFu], DUAL_E2M1_LUT[b1 >> 4u]) * sc;
}

static inline float dual_load_sink(device const uchar *sinks, uint h, uint is_bf16) {
    return (is_bf16 != 0u) ? float(*(device const bfloat *)(sinks + (ulong(h) << 1u)))
                           : *(device const float *)(sinks + (ulong(h) << 2u));
}

static inline ulong2 dual_load8(device const uchar *buf, ulong off, uint fmt) {
    if (fmt == 1u) return *(device const ulong2 *)(buf + (off << 1u));
    if (fmt == 2u) {
        uchar4 r0 = *(device const uchar4 *)(buf + off);
        uchar4 r1 = *(device const uchar4 *)(buf + off + 4ull);
        return ulong2(
            as_type<ulong>(bfloat4(dual_fp8_f4(r0))),
            as_type<ulong>(bfloat4(dual_fp8_f4(r1))));
    }
    if (fmt == 3u) {
        device const uchar *p = buf + (off >> 4ull) * 9ull;
        float sc = dual_e4m3_to_f32(p[0]);
        uint bo = 1u + (uint(off & 15ull) >> 1u);
        uchar b0 = p[bo], b1 = p[bo + 1u], b2 = p[bo + 2u], b3 = p[bo + 3u];
        float4 a = float4(
            DUAL_E2M1_LUT[b0 & 0xFu], DUAL_E2M1_LUT[b0 >> 4u],
            DUAL_E2M1_LUT[b1 & 0xFu], DUAL_E2M1_LUT[b1 >> 4u]) * sc;
        float4 b = float4(
            DUAL_E2M1_LUT[b2 & 0xFu], DUAL_E2M1_LUT[b2 >> 4u],
            DUAL_E2M1_LUT[b3 & 0xFu], DUAL_E2M1_LUT[b3 >> 4u]) * sc;
        return ulong2(as_type<ulong>(bfloat4(a)), as_type<ulong>(bfloat4(b)));
    }
    float4 a = *(device const float4 *)(buf + (off << 2u));
    float4 b = *(device const float4 *)(buf + ((off + 4ull) << 2u));
    return ulong2(as_type<ulong>(bfloat4(a)), as_type<ulong>(bfloat4(b)));
}

static inline void dual_store1(device uchar *buf, ulong off, float val, uint is_bf16) {
    if (is_bf16 != 0u) *(device bfloat *)(buf + (off << 1u)) = bfloat(val);
    else *(device float *)(buf + (off << 2u)) = val;
}

static inline void dual_store2(device uchar *buf, ulong off, float2 val, uint is_bf16) {
    if (is_bf16 != 0u) *(device bfloat2 *)(buf + (off << 1u)) = bfloat2(val);
    else *(device float2 *)(buf + (off << 2u)) = val;
}

static inline void dual_store4(device uchar *buf, ulong off, float4 val, uint is_bf16) {
    if (is_bf16 != 0u) *(device bfloat4 *)(buf + (off << 1u)) = bfloat4(val);
    else *(device float4 *)(buf + (off << 2u)) = val;
}

template <typename CoOp>
static inline void dual_zero_ct(thread CoOp &o) {
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (o.is_valid_element(i)) o[i] = 0.0f;
    }
}

template <uint NTH>
static inline void dual_write_empty(
    thread const DualCtx &c, uint row, uint h0, uint nh, uint split,
    uint out_bf16, uint sinks_bf16, bool add_sink, uint tid) {
    if (c.splits == 1u) {
        for (uint idx = tid; idx < nh * 128u; idx += NTH) {
            uint h = idx >> 7u;
            uint q4 = idx & 127u;
            ulong off = (ulong(row) * c.heads + h0 + h) * DUAL_DIM + ulong(q4) * 4ull;
            dual_store4(c.out_buf, off, float4(0.0f), out_bf16);
        }
        return;
    }
    device float *part = (device float *)c.out_buf;
    ulong stride = ulong(DUAL_DIM + 2u);
    if (tid < nh) {
        float m = -INFINITY;
        float l = 0.0f;
        if (add_sink) {
            float sv = dual_load_sink(c.sinks, h0 + tid, sinks_bf16);
            if (sv > -INFINITY) {
                m = sv * DUAL_LOG2E;
                l = 1.0f;
            }
        }
        ulong ob = ((ulong(row) * c.heads + h0 + tid) * c.splits + split) * stride;
        part[ob] = m;
        part[ob + 1u] = l;
    }
    if (add_sink) {
        for (uint idx = tid; idx < nh * 128u; idx += NTH) {
            uint h = idx >> 7u;
            uint q4 = idx & 127u;
            ulong ob = ((ulong(row) * c.heads + h0 + h) * c.splits + split) * stride + 2ull;
            *(device float2 *)(part + ob + ulong(q4) * 4ull) = float2(0.0f);
            *(device float2 *)(part + ob + ulong(q4) * 4ull + 2ull) = float2(0.0f);
        }
    }
}

static inline uint dual_resolve_key(
    thread const DualCtx &c, uint s, uint lo, uint n_swa, uint klen,
    ulong id_base, uint idx, uint k_end, thread ulong &off) {
    off = 0ull;
    if (idx >= k_end) return 0u;
    uint swa_mode = c.flags & 3u;
    uint comp_mode = (c.flags >> 2u) & 3u;
    uint ragged = (c.flags >> 4u) & 1u;
    if (idx < n_swa) {
        uint t = lo + idx;
        ulong sr;
        if (ragged == 0u) {
            sr = ulong(s) * c.live_ctx + t;
        } else if (swa_mode == 0u) {
            sr = ulong(s) * c.swa_param + (t % c.swa_param);
        } else if (swa_mode == 1u) {
            sr = ulong(t) * c.seqs + s;
        } else {
            uint pmask = (1u << c.swa_pshift) - 1u;
            uint pg = c.swa_pt[ulong(s) * c.swa_param + (t >> c.swa_pshift)];
            sr = (ulong(pg) << c.swa_pshift) | (t & pmask);
        }
        off = sr * DUAL_DIM;
        return 1u;
    }
    uint j = c.ids[id_base + ulong(idx - n_swa)];
    if (j >= klen) return 0u;
    ulong cr;
    if (ragged == 0u) {
        cr = ulong(s) * c.live_ctx + ulong(j) * c.ratio + (c.ratio - 1u);
    } else {
        uint tp = j * c.ratio;
        if (comp_mode == 0u) {
            cr = ulong(s) * c.comp_param + tp;
        } else if (comp_mode == 1u) {
            cr = ulong(tp) * c.seqs + s;
        } else if (comp_mode == 2u) {
            cr = ulong(s) * c.comp_param + (tp % c.comp_param);
        } else {
            uint pmask = (1u << c.comp_pshift) - 1u;
            uint pg = c.comp_pt[ulong(s) * c.comp_param + (tp >> c.comp_pshift)];
            cr = (ulong(pg) << c.comp_pshift) | (tp & pmask);
        }
    }
    off = cr * ulong(c.cd);
    return 2u;
}

template <uint BK, uint WIDTH, uint STRIDE, uint NTH, uint DIM_OFF, bool SAVE = false>
static inline void dual_stage_kv(
    thread const DualCtx &c, uint tid, uint swa_fmt, uint comp_fmt,
    threadgroup bfloat *kv_s, threadgroup const uint *ksrc_s, threadgroup const ulong *koff_s,
    thread ulong2 *saved = nullptr) {
    constexpr uint E8 = WIDTH / 8u;
    constexpr uint E8_SHIFT = (WIDTH == 512u) ? 6u : 5u;
    constexpr uint TOTAL = BK * E8;
    constexpr uint ITERS = (TOTAL + NTH - 1u) / NTH;
    #pragma unroll
    for (uint it = 0u; it < ITERS; ++it) {
        uint idx = tid + it * NTH;
        if constexpr ((TOTAL % NTH) != 0u) {
            if (idx >= TOTAL) break;
        }
        uint kr = idx >> E8_SHIFT, q8 = idx & (E8 - 1u);
        uint src = ksrc_s[kr];
        ulong2 val = ulong2(0ul);
        if (src != 0u) {
            device const uchar *buf = (src == 1u) ? c.swa_buf : c.comp_buf;
            uint fmt = (src == 1u) ? swa_fmt : comp_fmt;
            val = dual_load8(buf, koff_s[kr] + DIM_OFF + ulong(q8) * 8ull, fmt);
        }
        if constexpr (SAVE) saved[it] = val;
        *(threadgroup ulong2 *)(kv_s + kr * STRIDE + q8 * 8u) = val;
    }
}

template <uint BK, uint WIDTH, uint STRIDE, uint NTH>
static inline void dual_restore_kv(uint tid, threadgroup bfloat *kv_s, thread const ulong2 *saved) {
    constexpr uint E8 = WIDTH / 8u;
    constexpr uint E8_SHIFT = (WIDTH == 512u) ? 6u : ((WIDTH == 256u) ? 5u : 4u);
    constexpr uint ITERS = (BK * E8) / NTH;
    static_assert((BK * E8) % NTH == 0u, "dual_restore_kv requires exact tile division");
    #pragma unroll
    for (uint it = 0u; it < ITERS; ++it) {
        uint idx = tid + it * NTH, kr = idx >> E8_SHIFT, q8 = idx & (E8 - 1u);
        *(threadgroup ulong2 *)(kv_s + kr * STRIDE + q8 * 8u) = saved[it];
    }
}


template <typename Smem>
static inline void dual_softmax_commit(
    threadgroup Smem &sm, uint head, float cur_m, float prev_l, float scale_prev, float row_sum) {
    sm.corr_s[head] = scale_prev;
    sm.m_s[head] = cur_m;
    sm.l_s[head] = fma(prev_l, scale_prev, row_sum);
    if (prev_l > 0.0f && scale_prev != 1.0f) {
        atomic_store_explicit(&sm.any_corr, 1u, memory_order_relaxed);
    }
}

template <uint GH, uint BK, uint NTH, bool SPLIT_SP, typename Smem>
static inline void dual_online_softmax(
    threadgroup Smem &sm,
    uint nh,
    float qscale,
    uint tid) {
    if constexpr (BK == 16u) {
        constexpr uint ITERS = (GH * BK) / NTH;
        bfloat probs[ITERS];
        #pragma unroll
        for (uint it = 0u; it < ITERS; ++it) {
            uint flat = tid + it * NTH;
            uint head = flat >> 4u;
            uint key = flat & 15u;
            bool active = (head < nh) && (sm.ksrc_s[key] != 0u);
            float raw_s;
            if constexpr (SPLIT_SP) { raw_s = sm.s_s[flat]; }
            else { raw_s = sm.sp.s_s[flat]; }
            float logit = active ? (raw_s * qscale) : -INFINITY;
            float row_max = max(logit, simd_shuffle_xor(logit, 1u));
            row_max = max(row_max, simd_shuffle_xor(row_max, 2u));
            row_max = max(row_max, simd_shuffle_xor(row_max, 4u));
            row_max = max(row_max, simd_shuffle_xor(row_max, 8u));
            float prev_m = sm.m_s[head], prev_l = sm.l_s[head];
            float cur_m = max(prev_m, row_max);
            float anchor = (cur_m > -INFINITY) ? cur_m : 0.0f;
            float prob = active ? exp2(logit - anchor) : 0.0f;
            float row_sum = prob + simd_shuffle_xor(prob, 1u);
            row_sum += simd_shuffle_xor(row_sum, 2u);
            row_sum += simd_shuffle_xor(row_sum, 4u);
            row_sum += simd_shuffle_xor(row_sum, 8u);
            if constexpr (SPLIT_SP) { sm.p_s[flat] = bfloat(prob); }
            else { probs[it] = bfloat(prob); }
            if (key == 0u) {
                float scale_prev = (prev_l > 0.0f) ? ((cur_m > prev_m) ? exp2(prev_m - anchor) : 1.0f) : 0.0f;
                dual_softmax_commit(sm, head, cur_m, prev_l, scale_prev, row_sum);
            }
        }
        if constexpr (!SPLIT_SP) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint it = 0u; it < ITERS; ++it) sm.sp.p_s[tid + it * NTH] = probs[it];
        }
    } else if constexpr (BK == 64u) {
        constexpr uint SGS = NTH / 32u, HEADS_PER_SG = GH / SGS;
        uint sg = tid >> 5u, lane = tid & 31u;
        bool k0_ok = (sm.ksrc_s[lane] != 0u), k1_ok = (sm.ksrc_s[lane + 32u] != 0u);
        #pragma unroll
        for (uint it = 0u; it < HEADS_PER_SG; ++it) {
            uint head = sg + it * SGS;
            bool a0 = (head < nh) && k0_ok, a1 = (head < nh) && k1_ok;
            float l0 = a0 ? (sm.s_s[head * 64u + lane] * qscale) : -INFINITY;
            float l1 = a1 ? (sm.s_s[head * 64u + lane + 32u] * qscale) : -INFINITY;
            float row_max = simd_max(max(l0, l1));
            float prev_m = sm.m_s[head], prev_l = sm.l_s[head];
            float cur_m = max(prev_m, row_max);
            float anchor = (cur_m > -INFINITY) ? cur_m : 0.0f;
            float p0 = a0 ? exp2(l0 - anchor) : 0.0f, p1 = a1 ? exp2(l1 - anchor) : 0.0f;
            float row_sum = simd_sum(p0 + p1);
            sm.p_s[head * 64u + lane] = bfloat(p0);
            sm.p_s[head * 64u + lane + 32u] = bfloat(p1);
            if (lane == 0u) {
                float scale_prev = (prev_l > 0.0f) ? ((cur_m > prev_m) ? exp2(prev_m - anchor) : 1.0f) : 0.0f;
                dual_softmax_commit(sm, head, cur_m, prev_l, scale_prev, row_sum);
            }
        }
    } else {
        constexpr uint SGS = NTH / 32u, HEADS_PER_SG = GH / SGS;
        static_assert(GH % SGS == 0u, "dual_online_softmax requires GH divisible by SGS");
        uint sg = tid >> 5u, lane = tid & 31u;
        bfloat probs[HEADS_PER_SG];
        #pragma unroll
        for (uint it = 0u; it < HEADS_PER_SG; ++it) {
            uint head = sg + it * SGS;
            bool in_bk = (BK == 32u) || (lane < BK);
            bool active = in_bk && (head < nh) && (sm.ksrc_s[lane] != 0u);
            float raw_s = 0.0f;
            if (in_bk) {
                if constexpr (SPLIT_SP) { raw_s = sm.s_s[head * BK + lane]; }
                else { raw_s = sm.sp.s_s[head * BK + lane]; }
            }
            float logit = active ? (raw_s * qscale) : -INFINITY;
            float row_max = simd_max(logit);
            float prev_m = sm.m_s[head], prev_l = sm.l_s[head];
            float cur_m = max(prev_m, row_max);
            float anchor = (cur_m > -INFINITY) ? cur_m : 0.0f;
            float prob = active ? exp2(logit - anchor) : 0.0f;
            float row_sum = simd_sum(prob);
            if constexpr (SPLIT_SP) {
                if (in_bk) sm.p_s[head * BK + lane] = bfloat(prob);
            } else {
                probs[it] = bfloat(prob);
            }
            if (lane == 0u) {
                float scale_prev = (prev_l > 0.0f) ? ((cur_m > prev_m) ? exp2(prev_m - anchor) : 1.0f) : 0.0f;
                dual_softmax_commit(sm, head, cur_m, prev_l, scale_prev, row_sum);
            }
        }
        if constexpr (!SPLIT_SP) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (BK == 32u || lane < BK) {
                #pragma unroll
                for (uint it = 0u; it < HEADS_PER_SG; ++it) {
                    sm.sp.p_s[(sg + it * SGS) * BK + lane] = probs[it];
                }
            }
        }
    }
}


template <typename CoOp>
static inline void dual_emit_slice(
    thread const CoOp &acc, uint dim_base, thread const DualCtx &c, threadgroup const float *denom,
    uint row, uint head_base, uint head_cnt, uint split, uint out_bf16) {
    ulong row_head_base = ulong(row) * c.heads + head_base;
    ulong part_stride = ulong(DUAL_DIM + 2u);
    for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto coord = acc.get_multidimensional_index(e);
        uint h = uint(coord[1]);
        if (h >= head_cnt) continue;
        uint d = dim_base + uint(coord[0]);
        ulong list = row_head_base + h;
        if (c.splits > 1u) {
            if (denom[h] > 0.0f) {
                ulong slot = (list * c.splits + split) * part_stride + 2ull + d;
                ((device float *)c.out_buf)[slot] = acc[e];
            }
        } else {
            float l = denom[h];
            float val = (l > 0.0f) ? (acc[e] / l) : 0.0f;
            dual_store1(c.out_buf, list * DUAL_DIM + d, val, out_bf16);
        }
    }
}

struct DualTile {
    uint row, split, h0, nh, s, lo, n_swa, klen, k_begin, k_end;
    uint q_bf16, swa_fmt, comp_fmt, out_bf16;
    ulong id_base, q_off;
};

template <uint BK, typename Smem>
static inline void dual_resolve_tile(
    thread const DualCtx &c, thread const DualTile &t, uint k_base, uint tid, threadgroup Smem &sm) {
    if (tid < 32u) {
        uint src = 0u;
        if (tid < BK) {
            ulong off;
            src = dual_resolve_key(c, t.s, t.lo, t.n_swa, t.klen, t.id_base, k_base + tid, t.k_end, off);
            sm.ksrc_s[tid] = src;
            sm.koff_s[tid] = off;
        }
        if constexpr (BK == 64u) {
            ulong off2;
            uint src2 = dual_resolve_key(c, t.s, t.lo, t.n_swa, t.klen, t.id_base, k_base + tid + 32u, t.k_end, off2);
            sm.ksrc_s[tid + 32u] = src2;
            sm.koff_s[tid + 32u] = off2;
            src |= src2;
        }
        uint any_k = simd_or(src);
        if (tid == 0u) sm.any_key = any_k;
    }
}

template <uint GH, uint BK, uint NTH>
static inline bool dual_init_tile_range(
    thread const DualCtx &c, uint3 tg, uint tid, thread DualTile &t, thread uint &sinks_bf16) {
    uint ragged = (c.flags >> 4u) & 1u;
    t.q_bf16 = (c.flags >> 5u) & 1u;
    t.swa_fmt = (c.flags >> 6u) & 3u;
    t.comp_fmt = (c.flags >> 8u) & 3u;
    t.out_bf16 = (c.flags >> 10u) & 1u;
    sinks_bf16 = (c.flags >> 11u) & 1u;

    uint hgroups = (c.heads + GH - 1u) / GH;
    t.split = tg.y;
    t.row = tg.x / hgroups;
    uint hg = tg.x - t.row * hgroups;
    uint limit = (ragged != 0u) ? c.rows : (c.seqs * c.live_ctx);
    if (t.row >= limit || t.split >= c.splits) return false;

    t.h0 = hg * GH;
    t.nh = min(GH, c.heads - t.h0);
    t.s = (ragged != 0u) ? c.slots[t.row] : (t.row / c.live_ctx);
    uint p = (ragged != 0u) ? c.positions[t.row] : (t.row % c.live_ctx);
    bool valid_row = (ragged == 0u) || (t.s < c.seqs && p < c.live_ctx);
    if (!valid_row) {
        dual_write_empty<NTH>(c, t.row, t.h0, t.nh, t.split, t.out_bf16, sinks_bf16, false, tid);
        return false;
    }

    t.lo = (p + 1u > c.window) ? (p + 1u - c.window) : 0u;
    t.n_swa = p + 1u - t.lo;
    t.klen = (p + 1u) / c.ratio;
    uint total_k = t.n_swa + ((t.klen == 0u) ? 0u : c.topk);
    uint tiles = (total_k + BK - 1u) / BK;
    uint per_tiles = (tiles + c.splits - 1u) / c.splits;
    t.k_begin = min(t.split * per_tiles * BK, total_k);
    t.k_end = min(t.k_begin + per_tiles * BK, total_k);
    if (t.k_begin >= t.k_end) {
        dual_write_empty<NTH>(c, t.row, t.h0, t.nh, t.split, t.out_bf16, sinks_bf16, t.split == 0u, tid);
        return false;
    }

    t.id_base = ulong(t.row) * ulong(c.id_stride);
    t.q_off = (ulong(t.row) * c.heads + t.h0) * DUAL_DIM;
    return true;
}

template <uint GH, uint BK, uint NTH, typename Smem>
static inline bool dual_init_tile(
    thread const DualCtx &c, uint3 tg, uint tid, threadgroup Smem &sm, thread DualTile &t) {
    uint sinks_bf16 = 0u;
    if (!dual_init_tile_range<GH, BK, NTH>(c, tg, tid, t, sinks_bf16)) return false;

    if (tid < GH) {
        float m = -INFINITY, l = 0.0f;
        if (tid < t.nh && t.split == 0u) {
            float sv = dual_load_sink(c.sinks, t.h0 + tid, sinks_bf16);
            if (sv > -INFINITY) { m = sv * DUAL_LOG2E; l = 1.0f; }
        }
        sm.m_s[tid] = m; sm.l_s[tid] = l;
    }
    dual_resolve_tile<BK>(c, t, t.k_begin, tid, sm);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
}

// Prefetches a WIDTH-wide KV slice into registers.
template <uint BK, uint NTH, uint DIM_OFF, uint WIDTH = 256u>
static inline void dual_prefetch_kv(
    thread const DualCtx &c, uint tid, uint swa_fmt, uint comp_fmt,
    threadgroup const uint *ksrc_s, threadgroup const ulong *koff_s,
    thread ulong2 *dst) {
    constexpr uint E8 = WIDTH / 8u;
    constexpr uint E8_SHIFT = (WIDTH == 256u) ? 5u : 4u;
    constexpr uint ITERS = (BK * E8) / NTH;
    #pragma unroll
    for (uint it = 0u; it < ITERS; ++it) {
        uint idx = tid + it * NTH;
        uint kr = idx >> E8_SHIFT, q8 = idx & (E8 - 1u);
        uint src = ksrc_s[kr];
        ulong2 val = ulong2(0ul);
        if (src != 0u) {
            device const uchar *buf = (src == 1u) ? c.swa_buf : c.comp_buf;
            uint fmt = (src == 1u) ? swa_fmt : comp_fmt;
            val = dual_load8(buf, koff_s[kr] + DIM_OFF + ulong(q8) * 8ull, fmt);
        }
        dst[it] = val;
    }
}

template <typename CoOp>
static inline void dual_emit_inv(
    thread const CoOp &acc, uint dim_base, thread const DualCtx &c,
    threadgroup const float *inv_l, uint row, uint head_base, uint head_cnt,
    uint split, uint out_bf16) {
    ulong row_head_base = ulong(row) * c.heads + head_base;
    ulong part_stride = ulong(DUAL_DIM + 2u);
    for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto coord = acc.get_multidimensional_index(e);
        uint h = uint(coord[1]);
        if (h >= head_cnt) continue;
        uint d = dim_base + uint(coord[0]);
        ulong list = row_head_base + h;
        if (c.splits > 1u) {
            if (inv_l[h] > 0.0f) {
                ulong slot = (list * c.splits + split) * part_stride + 2ull + d;
                ((device float *)c.out_buf)[slot] = acc[e];
            }
        } else {
            dual_store1(c.out_buf, list * DUAL_DIM + d, acc[e] * inv_l[h], out_bf16);
        }
    }
}

template <uint NTH, uint WIDTH = 256u, uint CHUNK_H = 16u, typename CoOp>
static inline void dual_emit_coal(
    thread const CoOp &acc, uint dim_base, thread const DualCtx &c,
    threadgroup float *stage, threadgroup const float *inv_l,
    uint row, uint head_base, uint head_cnt, uint out_bf16, uint tid) {
    constexpr uint V4_PER_H = WIDTH / 4u;
    constexpr uint V4_SHIFT = (WIDTH == 256u) ? 6u : 5u;
    for (uint h_off = 0u; h_off < head_cnt; h_off += CHUNK_H) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            auto coord = acc.get_multidimensional_index(e);
            uint h = uint(coord[1]);
            if (h >= h_off && h < h_off + CHUNK_H) {
                stage[(h - h_off) * WIDTH + uint(coord[0])] = acc[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_end = min(CHUNK_H, head_cnt - h_off);
        uint total_v4 = h_end * V4_PER_H;
        for (uint idx = tid; idx < total_v4; idx += NTH) {
            uint lh = idx >> V4_SHIFT;
            uint q4 = idx & (V4_PER_H - 1u);
            uint h = h_off + lh;
            float4 v = *(threadgroup const float4 *)(stage + lh * WIDTH + q4 * 4u) * inv_l[h];
            ulong off = (ulong(row) * c.heads + head_base + h) * DUAL_DIM + dim_base + q4 * 4u;
            dual_store4(c.out_buf, off, v, out_bf16);
        }
    }
}

static inline void dual_write_part_ml(
    thread const DualCtx &c, thread const DualTile &t,
    threadgroup const float *m_s, threadgroup const float *l_s, uint tid) {
    if (c.splits > 1u && tid < t.nh) {
        ulong ob = ((ulong(t.row) * c.heads + t.h0 + tid) * c.splits + t.split) * ulong(DUAL_DIM + 2u);
        ((device float *)c.out_buf)[ob] = m_s[tid];
        ((device float *)c.out_buf)[ob + 1u] = l_s[tid];
    }
}

// Metal 4 matmul2d dual attention over SWA and compressed keys.
template <uint GH, uint BK, uint SGS, bool REG_CACHE, bool SPLIT_SP = REG_CACHE, bool REG_Q = false, bool WIDE_PV = (REG_CACHE || BK == 24u || SPLIT_SP), typename Smem>
static inline void dual_tx_body(
    thread const DualCtx &c, uint3 tg, uint tid, threadgroup Smem &sm) {
    constexpr uint NTH = SGS * 32u;
    constexpr uint STRIDE = (BK == 32u) ? 264u : 520u;
    constexpr uint QK_K = (BK == 32u) ? 256u : DUAL_DIM;
    constexpr uint PV_N = WIDE_PV ? 256u : 128u;
    constexpr uint K_ITERS = REG_CACHE ? ((BK * 32u) / NTH) : 1u;

    DualTile t;
    if (!dual_init_tile<GH, BK, NTH>(c, tg, tid, sm, t)) return;

    constexpr auto qk_desc = matmul2d_descriptor(
        GH, BK, int(QK_K), false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        GH, int(PV_N), (BK % 16u == 0u) ? int(BK) : dynamic_length_v<int>,
        false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<SGS>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<SGS>> pv_op;
    auto o0 = pv_op.template get_destination_cooperative_tensor<DualTgB, DualTgB, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<DualTgB, DualTgB, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<DualTgB, DualTgB, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<DualTgB, DualTgB, float>();
    dual_zero_ct(o0); dual_zero_ct(o1);
    if constexpr (!WIDE_PV) { dual_zero_ct(o2); dual_zero_ct(o3); }

    DualDevF tqf((device float *)(c.q_buf + (t.q_off << 2u)), dextents<int32_t, 2>(int(QK_K), int(t.nh)), array<int32_t, 2>({1, int(DUAL_DIM)}));
    DualDevB tqb((device bfloat *)(c.q_buf + (t.q_off << 1u)), dextents<int32_t, 2>(int(QK_K), int(t.nh)), array<int32_t, 2>({1, int(DUAL_DIM)}));
    DualTgB tk(sm.kv_s, dextents<int32_t, 2>(int(QK_K), int(BK)), array<int32_t, 2>({1, int(STRIDE)}));
    threadgroup float *s_ptr; threadgroup bfloat *p_ptr;
    if constexpr (SPLIT_SP) { s_ptr = sm.s_s; p_ptr = sm.p_s; }
    else { s_ptr = sm.sp.s_s; p_ptr = sm.sp.p_s; }
    DualTgF ts(s_ptr, dextents<int32_t, 2>(int(BK), int(t.nh)), array<int32_t, 2>({1, int(BK)}));
    DualTgB tp(p_ptr, dextents<int32_t, 2>(int(BK), int(GH)), array<int32_t, 2>({1, int(BK)}));

    float qscale = c.scale * DUAL_LOG2E;
    ulong2 k0_reg[K_ITERS];
    ulong2 k1_reg[K_ITERS];

    for (uint k0 = t.k_begin; k0 < t.k_end; k0 += BK) {
        if (sm.any_key == 0u) {
            if (k0 + BK < t.k_end) {
                dual_resolve_tile<BK>(c, t, k0 + BK, tid, sm);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            continue;
        }
        if constexpr (BK == 32u) {
            constexpr auto qk_acc_desc = matmul2d_descriptor(
                GH, 32, 256, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<qk_acc_desc, execution_simdgroups<SGS>> qk_acc_op;
            DualDevF tqf1((device float *)(c.q_buf + ((t.q_off + 256ull) << 2u)), dextents<int32_t, 2>(256, int(t.nh)), array<int32_t, 2>({1, int(DUAL_DIM)}));
            DualDevB tqb1((device bfloat *)(c.q_buf + ((t.q_off + 256ull) << 1u)), dextents<int32_t, 2>(256, int(t.nh)), array<int32_t, 2>({1, int(DUAL_DIM)}));
            dual_stage_kv<32u, 256u, STRIDE, NTH, 0u, REG_CACHE>(
                c, tid, t.swa_fmt, t.comp_fmt, sm.kv_s, sm.ksrc_s, sm.koff_s, k0_reg);
            if constexpr (REG_CACHE) {
                dual_prefetch_kv<32u, NTH, 256u>(
                    c, tid, t.swa_fmt, t.comp_fmt, sm.ksrc_s, sm.koff_s, k1_reg);
            }
            if (tid == 0u) atomic_store_explicit(&sm.any_corr, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if constexpr (REG_Q) {
                if (t.q_bf16 != 0u) {
                    auto s_ct = qk_op.template get_destination_cooperative_tensor<DualDevB, DualTgB, float>();
                    qk_op.run(tqb, tk, s_ct);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if constexpr (REG_CACHE) dual_restore_kv<32u, 256u, STRIDE, NTH>(tid, sm.kv_s, k1_reg);
                    else dual_stage_kv<32u, 256u, STRIDE, NTH, 256u>(c, tid, t.swa_fmt, t.comp_fmt, sm.kv_s, sm.ksrc_s, sm.koff_s);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    qk_acc_op.run(tqb1, tk, s_ct);
                    s_ct.store(ts);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    qk_op.run(tqf, tk, ts);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if constexpr (REG_CACHE) dual_restore_kv<32u, 256u, STRIDE, NTH>(tid, sm.kv_s, k1_reg);
                    else dual_stage_kv<32u, 256u, STRIDE, NTH, 256u>(c, tid, t.swa_fmt, t.comp_fmt, sm.kv_s, sm.ksrc_s, sm.koff_s);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    qk_acc_op.run(tqf1, tk, ts);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                if (t.q_bf16 != 0u) { qk_op.run(tqb, tk, ts); } else { qk_op.run(tqf, tk, ts); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if constexpr (REG_CACHE) dual_restore_kv<32u, 256u, STRIDE, NTH>(tid, sm.kv_s, k1_reg);
                else dual_stage_kv<32u, 256u, STRIDE, NTH, 256u>(c, tid, t.swa_fmt, t.comp_fmt, sm.kv_s, sm.ksrc_s, sm.koff_s);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (t.q_bf16 != 0u) { qk_acc_op.run(tqb1, tk, ts); } else { qk_acc_op.run(tqf1, tk, ts); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            dual_stage_kv<BK, DUAL_DIM, STRIDE, NTH, 0u>(c, tid, t.swa_fmt, t.comp_fmt, sm.kv_s, sm.ksrc_s, sm.koff_s);
            if (tid == 0u) atomic_store_explicit(&sm.any_corr, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t.q_bf16 != 0u) { qk_op.run(tqb, tk, ts); } else { qk_op.run(tqf, tk, ts); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        dual_online_softmax<GH, BK, NTH, SPLIT_SP>(sm, t.nh, qscale, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > t.k_begin && atomic_load_explicit(&sm.any_corr, memory_order_relaxed) != 0u) {
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    float rc = sm.corr_s[uint(o0.get_multidimensional_index(i)[1])];
                    if (rc != 1.0f) {
                        o0[i] *= rc;
                        o1[i] *= rc;
                        if constexpr (!WIDE_PV) {
                            o2[i] *= rc;
                            o3[i] *= rc;
                        }
                    }
                }
            }
        }

        if constexpr (REG_CACHE) {
            DualTgB tv(sm.kv_s, dextents<int32_t, 2>(256, int(BK)), array<int32_t, 2>({1, int(STRIDE)}));
            pv_op.run(tp, tv, o1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dual_restore_kv<BK, 256u, STRIDE, NTH>(tid, sm.kv_s, k0_reg);
            if (k0 + BK < t.k_end) dual_resolve_tile<BK>(c, t, k0 + BK, tid, sm);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            pv_op.run(tp, tv, o0);
            if (k0 + BK < t.k_end) threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if constexpr (BK == 32u) {
                DualTgB tv0(sm.kv_s, dextents<int32_t, 2>(128, int(BK)), array<int32_t, 2>({1, int(STRIDE)}));
                DualTgB tv1(sm.kv_s + 128u, dextents<int32_t, 2>(128, int(BK)), array<int32_t, 2>({1, int(STRIDE)}));
                pv_op.run(tp, tv0, o2);
                pv_op.run(tp, tv1, o3);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                dual_stage_kv<32u, 256u, STRIDE, NTH, 0u>(c, tid, t.swa_fmt, t.comp_fmt, sm.kv_s, sm.ksrc_s, sm.koff_s);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                pv_op.run(tp, tv0, o0);
                pv_op.run(tp, tv1, o1);
            } else if constexpr (WIDE_PV) {
                DualTgB tv0(sm.kv_s, dextents<int32_t, 2>(256, int(BK)), array<int32_t, 2>({1, int(STRIDE)}));
                DualTgB tv1(sm.kv_s + 256u, dextents<int32_t, 2>(256, int(BK)), array<int32_t, 2>({1, int(STRIDE)}));
                pv_op.run(tp, tv0, o0);
                pv_op.run(tp, tv1, o1);
            } else {
                DualTgB tv0(sm.kv_s, dextents<int32_t, 2>(128, int(BK)), array<int32_t, 2>({1, int(STRIDE)}));
                DualTgB tv1(sm.kv_s + 128u, dextents<int32_t, 2>(128, int(BK)), array<int32_t, 2>({1, int(STRIDE)}));
                DualTgB tv2(sm.kv_s + 256u, dextents<int32_t, 2>(128, int(BK)), array<int32_t, 2>({1, int(STRIDE)}));
                DualTgB tv3(sm.kv_s + 384u, dextents<int32_t, 2>(128, int(BK)), array<int32_t, 2>({1, int(STRIDE)}));
                pv_op.run(tp, tv0, o0);
                pv_op.run(tp, tv1, o1);
                pv_op.run(tp, tv2, o2);
                pv_op.run(tp, tv3, o3);
            }
            if (k0 + BK < t.k_end) {
                dual_resolve_tile<BK>(c, t, k0 + BK, tid, sm);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if constexpr (REG_CACHE) {
        if (tid < GH) {
            float l = sm.l_s[tid];
            sm.corr_s[tid] = (l > 0.0f) ? (1.0f / l) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c.splits == 1u) {
            threadgroup float *stage = (threadgroup float *)sm.kv_s;
            dual_emit_coal<NTH>(o0, 0u, c, stage, sm.corr_s, t.row, t.h0, t.nh, t.out_bf16, tid);
            dual_emit_coal<NTH>(o1, 256u, c, stage, sm.corr_s, t.row, t.h0, t.nh, t.out_bf16, tid);
            return;
        }
        dual_emit_inv(o0, 0u, c, sm.corr_s, t.row, t.h0, t.nh, t.split, t.out_bf16);
        dual_emit_inv(o1, 256u, c, sm.corr_s, t.row, t.h0, t.nh, t.split, t.out_bf16);
    } else if constexpr (WIDE_PV) {
        dual_emit_slice(o0, 0u, c, sm.l_s, t.row, t.h0, t.nh, t.split, t.out_bf16);
        dual_emit_slice(o1, 256u, c, sm.l_s, t.row, t.h0, t.nh, t.split, t.out_bf16);
    } else {
        dual_emit_slice(o0, 0u, c, sm.l_s, t.row, t.h0, t.nh, t.split, t.out_bf16);
        dual_emit_slice(o1, 128u, c, sm.l_s, t.row, t.h0, t.nh, t.split, t.out_bf16);
        dual_emit_slice(o2, 256u, c, sm.l_s, t.row, t.h0, t.nh, t.split, t.out_bf16);
        dual_emit_slice(o3, 384u, c, sm.l_s, t.row, t.h0, t.nh, t.split, t.out_bf16);
    }
    dual_write_part_ml(c, t, sm.m_s, sm.l_s, tid);
}

#define DUAL_TX_ARGS                                                        \
    device const uchar *q_buf [[buffer(0)]],                                \
    device const uchar *swa_buf [[buffer(1)]],                              \
    device const uchar *comp_buf [[buffer(2)]],                             \
    device const uint *ids [[buffer(3)]],                                   \
    device const uchar *sinks [[buffer(4)]],                                \
    device const uint *slots [[buffer(5)]],                                 \
    device const uint *positions [[buffer(6)]],                             \
    device const uint *swa_pt [[buffer(7)]],                                \
    device const uint *comp_pt [[buffer(8)]],                               \
    device uchar *out_buf [[buffer(9)]],                                    \
    constant float &scale [[buffer(10)]],                                   \
    constant uint &seqs [[buffer(11)]],                                     \
    constant uint &rows [[buffer(12)]],                                     \
    constant uint &live_ctx [[buffer(13)]],                                 \
    constant uint &heads [[buffer(14)]],                                    \
    constant uint &splits [[buffer(15)]],                                   \
    constant uint &window [[buffer(16)]],                                   \
    constant uint &ratio [[buffer(17)]],                                    \
    constant uint &id_stride [[buffer(18)]],                                \
    constant uint &topk [[buffer(19)]],                                     \
    constant uint &cd [[buffer(20)]],                                       \
    constant uint &swa_param [[buffer(21)]],                                \
    constant uint &swa_pshift [[buffer(22)]],                               \
    constant uint &comp_param [[buffer(23)]],                               \
    constant uint &comp_pshift [[buffer(24)]],                              \
    constant uint &flags [[buffer(25)]],                                    \
    uint3 tg [[threadgroup_position_in_grid]],                              \
    uint tid [[thread_index_in_threadgroup]]

#define DUAL_TX_CTX                                                         \
    DualCtx c = {                                                           \
        q_buf, swa_buf, comp_buf, ids, sinks, slots, positions,             \
        swa_pt, comp_pt, out_buf, scale, seqs, rows, live_ctx, heads,       \
        splits, window, ratio, id_stride, topk, cd, swa_param,              \
        swa_pshift, comp_param, comp_pshift, flags                          \
    }

#define DUAL_TX_KERNEL(NAME, SMEM, GH, BK, STRIDE, SGS, RC, SP, RQ, WPV)               \
    kernel void NAME(DUAL_TX_ARGS) {                                                   \
        DUAL_TX_CTX;                                                                   \
        static_assert(sizeof(SMEM<GH, BK, STRIDE>) <= 32768u, #NAME " smem > 32 KB");  \
        threadgroup SMEM<GH, BK, STRIDE> sm;                                           \
        dual_tx_body<GH, BK, SGS, RC, SP, RQ, WPV>(c, tg, tid, sm);                    \
    }

DUAL_TX_KERNEL(dual_tx_64_bk16,  DualTxSmem,      64u, 16u, 520u,  8u, false, false, false, false)
DUAL_TX_KERNEL(dual_tx_64_bk16w, DualTxSmem,      64u, 16u, 520u, 16u, false, false, false, false)
DUAL_TX_KERNEL(dual_tx_64_bk32,  DualTxSmem,      64u, 32u, 264u, 16u, false, false, false, false)
DUAL_TX_KERNEL(dual_tx_32_bk16,  DualTxSmem,      32u, 16u, 520u,  8u, false, false, false, false)
DUAL_TX_KERNEL(dual_tx_64_bk32w, DualTxSplitSmem, 64u, 32u, 264u, 32u,  true,  true, false,  true)
DUAL_TX_KERNEL(dual_tx_64_bk32r, DualTxSplitSmem, 64u, 32u, 264u, 32u,  true,  true,  true,  true)

// Casts FP32 Q into out_buf scratch when splits is 1.
template <uint NTH>
static inline device bfloat *dual_prepare_q(
    thread const DualCtx &c, ulong q_off, uint nh, uint q_bf16, uint out_bf16, uint tid) {
    if (q_bf16 != 0u) return (device bfloat *)(c.q_buf + (q_off << 1u));
    device const float4 *src = (device const float4 *)(c.q_buf + (q_off << 2u));
    ulong out_byte_off = (out_bf16 != 0u) ? (q_off << 1u) : (q_off << 2u);
    device bfloat4 *dst = (device bfloat4 *)(c.out_buf + out_byte_off);
    for (uint idx = tid; idx < nh * 128u; idx += NTH) dst[idx] = bfloat4(src[idx]);
    threadgroup_barrier(mem_flags::mem_device);
    return (device bfloat *)(c.out_buf + out_byte_off);
}

// Combines split-K partial outputs into final attention output.
kernel void dual_tx_merge(
    device const float *part [[buffer(0)]],
    device uchar *out_buf [[buffer(1)]],
    constant uint &lists [[buffer(2)]],
    constant uint &splits [[buffer(3)]],
    constant uint &out_bf16 [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint list = tg.x;
    if (list >= lists) return;
    ulong stride = ulong(DUAL_DIM + 2u);
    ulong base = ulong(list) * splits * stride;

    threadgroup float wt_s[32];
    threadgroup uchar idx_s[32];
    threadgroup float inv_s;
    threadgroup uint nact_s;
    if (tid < 32u) {
        float l = (tid < splits) ? part[base + ulong(tid) * stride + 1u] : 0.0f;
        float m = (l > 0.0f) ? part[base + ulong(tid) * stride] : -INFINITY;
        float best = simd_max(m);
        float sc = (l > 0.0f) ? exp2(m - best) : 0.0f;
        float denom = simd_sum(l * sc);
        uint active = (sc > 0.0f) ? 1u : 0u;
        uint pos = simd_prefix_exclusive_sum(active);
        uint nact = simd_sum(active);
        if (active != 0u) {
            wt_s[pos] = sc;
            idx_s[pos] = uchar(tid);
        }
        if (tid == 0u) {
            inv_s = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            nact_s = (denom > 0.0f) ? nact : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong ob = ulong(list) * DUAL_DIM;
    uint d = tid * 2u;
    uint nact = nact_s;
    if (nact == 0u) {
        dual_store2(out_buf, ob + d, float2(0.0f), out_bf16);
        return;
    }
    float inv = inv_s;
    float2 acc = float2(0.0f);
    for (uint k = 0u; k < nact; ++k) {
        uint s = uint(idx_s[k]);
        float2 v = *(device const float2 *)(part + base + ulong(s) * stride + 2u + d);
        acc = fma(v, float2(wt_s[k]), acc);
    }
    dual_store2(out_buf, ob + d, acc * inv, out_bf16);
}

// Casts FP32 queries to BF16 before tensor matmul.
kernel void dual_tx_cast(
    device const float4 *src [[buffer(0)]],
    device bfloat4 *dst [[buffer(1)]],
    constant uint &rows [[buffer(2)]],
    constant uint &heads [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    ulong n4 = ulong(rows) * heads * 128ull;
    if (ulong(gid) < n4) dst[gid] = bfloat4(src[gid]);
}
#endif
