// tessera:safe_math
// tessera:metal4
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint TMM_BAND = 8u;
constant constexpr uint TMM_BK = 64u;
constant constexpr uint TMM_CAST_THREADS = 128u;
constant constexpr uint TMM_CAST_PASSES = 8u;

using TmmDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TmmDevF = tensor<device float, dextents<int32_t, 2>, tensor_inline>;

template <typename T, uint R>
static inline auto tmm_stat_span(device const T *p, uint span, uint stride) {
    return tensor<device T, extents<int32_t, dynamic_extent, int(R)>, tensor_inline>(
        (device T *)p, extents<int32_t, dynamic_extent, int(R)>(int(span)),
        array<int32_t, 2>({1, int(stride)}));
}

template <typename T, uint R>
static inline auto tmm_stat_k(device const T *p, uint k) {
    return tmm_stat_span<T, R>(p, k, k);
}

template <typename T, uint BN, uint BM>
static inline auto tmm_stat_c(device const T *p, uint stride) {
    return tensor<device T, extents<int32_t, int(BN), int(BM)>, tensor_inline>(
        (device T *)p, extents<int32_t, int(BN), int(BM)>(),
        array<int32_t, 2>({1, int(stride)}));
}

template <typename T>
static inline auto tmm_dyn(device const T *p, uint cols, uint rows, uint stride) {
    return tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        (device T *)p, dextents<int32_t, 2>(int(cols), int(rows)),
        array<int32_t, 2>({1, int(stride)}));
}

kernel void tmm_cast_bf16(
    device const float *x [[buffer(0)]],
    device bfloat *y [[buffer(1)]],
    constant uint &total [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    ulong lim = ulong(total);
    ml_cast_bf16<false, TMM_CAST_THREADS, TMM_CAST_PASSES>(x, y, lim, lim, tgid, tid);
}

kernel void tmm_cast_bf16_pad(
    device const float *x [[buffer(0)]],
    device bfloat *y [[buffer(1)]],
    constant uint &valid [[buffer(2)]],
    constant uint &total [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    ml_cast_bf16<true, TMM_CAST_THREADS, TMM_CAST_PASSES>(
        x, y, ulong(valid), ulong(total), tgid, tid);
}

template <uint P, typename Acc>
static inline void tmm_unary_fixed(thread Acc &acc, float s0, float s1) {
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = ml_post<float>(acc[i], P, s0, s1, 0.0f);
        }
    }
}

template <typename Acc>
static inline void tmm_unary(thread Acc &acc, uint post, float s0, float s1) {
    switch (post) {
        case 1u:  tmm_unary_fixed<1u>(acc, s0, s1); break;
        case 2u:  tmm_unary_fixed<2u>(acc, s0, s1); break;
        case 5u:  tmm_unary_fixed<5u>(acc, s0, s1); break;
        case 6u:  tmm_unary_fixed<6u>(acc, s0, s1); break;
        case 10u: tmm_unary_fixed<10u>(acc, s0, s1); break;
        case 11u: tmm_unary_fixed<11u>(acc, s0, s1); break;
        default: break;
    }
}

template <uint P, typename Acc, typename Ot>
static inline void tmm_bin_coop_fixed(thread Acc &acc, thread const Ot &ot, float s0, float s1) {
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = ml_post<float>(acc[i], P, s0, s1, ot[i]);
        }
    }
}

template <typename Acc, typename Ot>
static inline void tmm_bin_coop(
    thread Acc &acc, thread const Ot &ot, uint post, float s0, float s1) {
    switch (post) {
        case 3u: tmm_bin_coop_fixed<3u>(acc, ot, s0, s1); break;
        case 4u: tmm_bin_coop_fixed<4u>(acc, ot, s0, s1); break;
        case 7u: tmm_bin_coop_fixed<7u>(acc, ot, s0, s1); break;
        case 8u: tmm_bin_coop_fixed<8u>(acc, ot, s0, s1); break;
        case 9u: tmm_bin_coop_fixed<9u>(acc, ot, s0, s1); break;
        default: break;
    }
}

template <uint P, bool FULL_TILE, typename Acc>
static inline void tmm_bin_idx_fixed(
    thread Acc &acc,
    device const float *other,
    uint row0,
    uint col0,
    uint rem_m,
    uint rem_n,
    uint n,
    float s0,
    float s1) {
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto at = acc.get_multidimensional_index(i);
            uint col = uint(at[0]);
            uint row = uint(at[1]);
            float ov = 0.0f;
            if constexpr (FULL_TILE) {
                ov = other[ulong(row0 + row) * n + col0 + col];
            } else if (row < rem_m && col < rem_n) {
                ov = other[ulong(row0 + row) * n + col0 + col];
            }
            acc[i] = ml_post<float>(acc[i], P, s0, s1, ov);
        }
    }
}

template <bool FULL_TILE, typename Acc>
static inline void tmm_bin_idx(
    thread Acc &acc,
    device const float *other,
    uint row0,
    uint col0,
    uint rem_m,
    uint rem_n,
    uint n,
    uint post,
    float s0,
    float s1) {
    switch (post) {
        case 3u: tmm_bin_idx_fixed<3u, FULL_TILE>(acc, other, row0, col0, rem_m, rem_n, n, s0, s1); break;
        case 4u: tmm_bin_idx_fixed<4u, FULL_TILE>(acc, other, row0, col0, rem_m, rem_n, n, s0, s1); break;
        case 7u: tmm_bin_idx_fixed<7u, FULL_TILE>(acc, other, row0, col0, rem_m, rem_n, n, s0, s1); break;
        case 8u: tmm_bin_idx_fixed<8u, FULL_TILE>(acc, other, row0, col0, rem_m, rem_n, n, s0, s1); break;
        case 9u: tmm_bin_idx_fixed<9u, FULL_TILE>(acc, other, row0, col0, rem_m, rem_n, n, s0, s1); break;
        default: break;
    }
}

template <
    uint BM, uint BN, uint NSG, bool FULL_TILE,
    typename TensorA, typename TensorB, typename TensorC, typename Op>
static inline void tmm_run_tile(
    thread Op &op,
    TensorA ta,
    TensorB tb,
    TensorC tc,
    device const float *other,
    uint row0,
    uint col0,
    uint rem_m,
    uint rem_n,
    uint n,
    uint post,
    float s0,
    float s1) {
    if (post == 0u) {
        op.run(ta, tb, tc);
        return;
    }
    auto acc = op.template get_destination_cooperative_tensor<TensorA, TensorB, float>();
    op.run(ta, tb, acc);
    if (ml_has_other(post)) {
        // Cooperative `other` load when acc+ot fits 64 regs/thread.
        if constexpr (BM * BN / NSG <= 1024u) {
            auto ot = op.template get_destination_cooperative_tensor<TensorA, TensorB, float>();
            if constexpr (FULL_TILE) {
                TensorC to(
                    (device float *)(other + ulong(row0) * n + col0),
                    extents<int32_t, int(BN), int(BM)>(),
                    array<int32_t, 2>({1, int(n)}));
                ot.load(to);
            } else {
                TmmDevF to(
                    (device float *)(other + ulong(row0) * n + col0),
                    dextents<int32_t, 2>(int(rem_n), int(rem_m)),
                    array<int32_t, 2>({1, int(n)}));
                ot.load(to);
            }
            tmm_bin_coop(acc, ot, post, s0, s1);
        } else {
            tmm_bin_idx<FULL_TILE>(acc, other, row0, col0, rem_m, rem_n, n, post, s0, s1);
        }
    } else {
        tmm_unary(acc, post, s0, s1);
    }
    acc.store(tc);
}

// Runs static-M padded tile and clamps store to `tc`.
template <typename TensorA, typename TensorB, typename TensorC, typename Op>
static inline void tmm_run_pad(thread Op &op, TensorA ta, TensorB tb, TensorC tc) {
    auto acc = op.template get_destination_cooperative_tensor<TensorA, TensorB, float>();
    op.run(ta, tb, acc);
    acc.store(tc);
}

// Rows stride by `k`, and each tile reads `span` elements.
template <typename XType, bool F32_X, uint BM, uint BN, uint NSG, bool PAD_M = false>
static inline void tmm_body(
    device const XType *x,
    device const bfloat *w,
    device const float *other,
    device float *out,
    uint m,
    uint n,
    uint k,
    uint span,
    uint post,
    float s0,
    float s1,
    uint group) {
    uint band = ((ml_has_other(post) && k <= 512u) || (F32_X && n <= 512u))
        ? 1u
        : ((n >= 2u * m) ? m : TMM_BAND);
    uint2 origin = ml_tile_origin(group, m, n, BM, BN, band);
    uint row0 = origin.x;
    uint col0 = origin.y;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    if (row0 + BM <= m && col0 + BN <= n) {
        auto ta = tmm_stat_span<XType, BM>(x + ulong(row0) * k, span, k);
        auto tb = tmm_stat_span<bfloat, BN>(w + ulong(col0) * k, span, k);
        auto tc = tmm_stat_c<float, BN, BM>(out + ulong(row0) * n + col0, n);
        tmm_run_tile<BM, BN, NSG, true>(op, ta, tb, tc, other, row0, col0, BM, BN, n, post, s0, s1);
        return;
    }

    uint rem_m = min(BM, m - row0);
    uint rem_n = min(BN, n - col0);
    auto tc = tmm_dyn<float>(out + ulong(row0) * n + col0, rem_n, rem_m, n);
    if constexpr (PAD_M) {
        auto ta = tmm_stat_span<XType, BM>(x + ulong(row0) * k, span, k);
        if (col0 + BN <= n) {
            auto tb = tmm_stat_span<bfloat, BN>(w + ulong(col0) * k, span, k);
            tmm_run_pad(op, ta, tb, tc);
            return;
        }
        auto tb = tmm_dyn<bfloat>(w + ulong(col0) * k, span, rem_n, k);
        tmm_run_pad(op, ta, tb, tc);
        return;
    }
    auto ta = tmm_dyn<XType>(x + ulong(row0) * k, span, rem_m, k);
    if (col0 + BN <= n) {
        auto tb = tmm_stat_span<bfloat, BN>(w + ulong(col0) * k, span, k);
        tmm_run_tile<BM, BN, NSG, false>(op, ta, tb, tc, other, row0, col0, rem_m, BN, n, post, s0, s1);
        return;
    }
    auto tb = tmm_dyn<bfloat>(w + ulong(col0) * k, span, rem_n, k);
    tmm_run_tile<BM, BN, NSG, false>(op, ta, tb, tc, other, row0, col0, rem_m, rem_n, n, post, s0, s1);
}

#define TMM_KERNEL(NAME, XTYPE, F32_X, BM, BN, NSG)                                        \
    kernel void NAME(                                                                      \
        device const XTYPE *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],         \
        device const float *other [[buffer(2)]], device float *out [[buffer(3)]],          \
        constant uint &m [[buffer(4)]], constant uint &n [[buffer(5)]],                    \
        constant uint &k [[buffer(6)]], constant uint &post [[buffer(7)]],                 \
        constant float &s0 [[buffer(8)]], constant float &s1 [[buffer(9)]],                \
        uint group [[threadgroup_position_in_grid]]) {                                     \
        tmm_body<XTYPE, F32_X, BM, BN, NSG, false>(x, w, other, out, m, n, k, k, post, s0, s1, group); \
    }

#define TMM_KERNEL_PAD(NAME, XTYPE, F32_X, BM, BN, NSG)                                    \
    kernel void NAME(                                                                      \
        device const XTYPE *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],         \
        device const float *other [[buffer(2)]], device float *out [[buffer(3)]],          \
        constant uint &m [[buffer(4)]], constant uint &n [[buffer(5)]],                    \
        constant uint &k [[buffer(6)]], constant uint &post [[buffer(7)]],                 \
        constant float &s0 [[buffer(8)]], constant float &s1 [[buffer(9)]],                \
        uint group [[threadgroup_position_in_grid]]) {                                     \
        tmm_body<XTYPE, F32_X, BM, BN, NSG, true>(x, w, other, out, m, n, k, k, post, s0, s1, group); \
    }

TMM_KERNEL(tmm_bf16_64x128, bfloat, false, 64u, 128u, 4u)
TMM_KERNEL(tmm_bf16_64x64,  bfloat, false, 64u,  64u, 4u)
TMM_KERNEL(tmm_bf16_32x64,  bfloat, false, 32u,  64u, 2u)
TMM_KERNEL_PAD(tmm_bf16_32x64_pad, bfloat, false, 32u, 64u, 2u)
TMM_KERNEL(tmm_f32x_64x128, float,  true,  64u, 128u, 4u)
TMM_KERNEL(tmm_f32x_64x64,  float,  true,  64u,  64u, 4u)
TMM_KERNEL(tmm_f32x_32x64,  float,  true,  32u,  64u, 2u)

// Each grid row multiplies one `k` slice for `bm_reduce`.
kernel void tmm_bf16_64x64_sk(
    device const bfloat *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],
    device float *out [[buffer(2)]], constant uint &m [[buffer(3)]],
    constant uint &n [[buffer(4)]], constant uint &k [[buffer(5)]],
    constant uint &splits [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]]) {
    uint steps = k / TMM_BK;
    uint k0 = group.y * steps / splits * TMM_BK;
    uint k1 = (group.y + 1u) * steps / splits * TMM_BK;
    tmm_body<bfloat, false, 64u, 64u, 4u>(
        x + k0, w + k0, nullptr, out + ulong(group.y) * m * n, m, n, k, k1 - k0, 0u, 1.0f, 1.0f, group.x);
}

// --- Opt-in W8A8 INT8 tensor-op path (`--act-dtype dense=int8` / `a8=1`) ---

static inline half4 tmm_e4m3_4h(uchar4 raw) {
    uint2 u = uint2(uint(raw.x) | (uint(raw.y) << 16u), uint(raw.z) | (uint(raw.w) << 16u));
    uint2 s = (u & 0x00800080u) << 8u;
    uint2 m = u & 0x007F007Fu;
    half4 norm = as_type<half4>(s | ((m << 7u) + 0x20002000u));
    half4 sub = as_type<half4>(s | 0x40004000u | m) - as_type<half4>(s | 0x40004000u);
    return select(norm, sub, abs(norm) < half4(0.015625h));
}

static inline float tmm_amax4(float4 v) {
    float4 a = abs(v);
    return max(max(a.x, a.y), max(a.z, a.w));
}

static inline float tmm_row_max_256(float a, uint sg, uint lane, threadgroup float *part) {
    float w = simd_max(a);
    if (lane == 0u) part[sg] = w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) m = max(m, part[s]);
    return m;
}

static inline float4 tmm_load_mxfp8_4(
    device const uchar *w, ulong row_blk, uint q_idx, threadgroup const half *lut) {
    uint blk = q_idx >> 3u, sub = q_idx & 7u;
    device const uchar *b = w + (row_blk + blk) * 33ull;
    float sc = as_type<float>(uint(b[0]) << 23u);
    uchar4 q = uchar4(*(device const packed_uchar4 *)(b + 1u + sub * 4u));
    return float4(half4(lut[q.x], lut[q.y], lut[q.z], lut[q.w])) * sc;
}

template <uint SRC_MODE, typename SrcT>
static inline float4 tmm_load4_q(
    device const SrcT *src, ulong row_base, uint q_idx, threadgroup const half *lut) {
    if constexpr (SRC_MODE == 0u) return *(device const float4 *)(src + row_base + (q_idx << 2u));
    else if constexpr (SRC_MODE == 1u) return float4(*(device const bfloat4 *)(src + row_base + (q_idx << 2u)));
    else return tmm_load_mxfp8_4((device const uchar *)src, row_base, q_idx, lut);
}

template <uint PASSES, uint SRC_MODE, typename SrcT>
static inline void tmm_quant_row_1pass(
    device const SrcT *src, device int8_t *yr, device float *sc, ulong row_base, uint row,
    uint quads, uint tid, uint sg, uint lane, threadgroup float *part, threadgroup const half *lut) {
    float4 r[PASSES];
    float a = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < PASSES; ++p) {
        uint q_idx = p * 256u + tid;
        r[p] = (q_idx < quads) ? tmm_load4_q<SRC_MODE>(src, row_base, q_idx, lut) : float4(0.0f);
        a = max(a, tmm_amax4(r[p]));
    }
    float amax = tmm_row_max_256(a, sg, lane, part);
    float inv = (amax > 0.0f) ? precise::divide(127.0f, amax) : 0.0f;
    #pragma unroll
    for (uint p = 0u; p < PASSES; ++p) {
        uint q_idx = p * 256u + tid;
        if (q_idx < quads) {
            *(device char4 *)(yr + (q_idx << 2u)) =
                char4(clamp(rint(r[p] * inv), -127.0f, 127.0f));
        }
    }
    if (tid == 0u) sc[row] = precise::divide(amax, 127.0f);
}

template <uint SRC_MODE, typename SrcT>
static inline void tmm_quant_row_i8(
    device const SrcT *src, device int8_t *out, uint rows, uint k, uint row, uint tid,
    threadgroup float *part, threadgroup const half *lut) {
    if (row >= rows) return;
    uint sg = tid >> 5u, lane = tid & 31u;
    uint quads = k >> 2u;
    ulong row_base = (SRC_MODE == 2u) ? (ulong(row) * ulong(k >> 5u)) : (ulong(row) * k);
    device int8_t *yr = out + ulong(row) * k;
    device float *sc = (device float *)(out + ulong(rows) * k);
    if (k <= 4096u) {
        tmm_quant_row_1pass<4u, SRC_MODE>(src, yr, sc, row_base, row, quads, tid, sg, lane, part, lut);
        return;
    }
    if (k <= 8192u) {
        tmm_quant_row_1pass<8u, SRC_MODE>(src, yr, sc, row_base, row, quads, tid, sg, lane, part, lut);
        return;
    }
    float a = 0.0f;
    for (uint q_idx = tid; q_idx < quads; q_idx += 256u) {
        a = max(a, tmm_amax4(tmm_load4_q<SRC_MODE>(src, row_base, q_idx, lut)));
    }
    float amax = tmm_row_max_256(a, sg, lane, part);
    float inv = (amax > 0.0f) ? precise::divide(127.0f, amax) : 0.0f;
    for (uint q_idx = tid; q_idx < quads; q_idx += 256u) {
        float4 v = tmm_load4_q<SRC_MODE>(src, row_base, q_idx, lut);
        *(device char4 *)(yr + (q_idx << 2u)) = char4(clamp(rint(v * inv), -127.0f, 127.0f));
    }
    if (tid == 0u) sc[row] = precise::divide(amax, 127.0f);
}

kernel void tmm_quant_x_i8(
    device const float *x [[buffer(0)]], device int8_t *out [[buffer(1)]],
    constant uint &m [[buffer(2)]], constant uint &k [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    tmm_quant_row_i8<0u>(x, out, m, k, tg.y, tid, part, nullptr);
}

kernel void tmm_quant_bf16_i8(
    device const bfloat *w [[buffer(0)]], device int8_t *out [[buffer(1)]],
    constant uint &n [[buffer(2)]], constant uint &k [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    tmm_quant_row_i8<1u>(w, out, n, k, tg.y, tid, part, nullptr);
}

kernel void tmm_deq_mxfp8_i8(
    device const uchar *w [[buffer(0)]], device int8_t *out [[buffer(1)]],
    constant uint &n [[buffer(2)]], constant uint &k [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half lut[256];
    threadgroup float part[8];
    if (tid < 64u) {
        uint b = tid << 2u;
        *(threadgroup half4 *)(&lut[b]) = tmm_e4m3_4h(uchar4(b, b + 1u, b + 2u, b + 3u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tmm_quant_row_i8<2u>(w, out, n, k, tg.y, tid, part, lut);
}

template <
    uint BM, uint BN, uint NSG, bool FULL_TILE,
    typename TensorA, typename TensorB, typename TensorC, typename Op>
static inline void tmm_i8_run_tile(
    thread Op &op, TensorA ta, TensorB tb, TensorC tc,
    device const float *other, threadgroup const float *sx, threadgroup const float *sw,
    uint row0, uint col0, uint rem_m, uint rem_n, uint n, uint post, float s0, float s1) {
    auto acc = op.template get_destination_cooperative_tensor<TensorA, TensorB, int>();
    op.run(ta, tb, acc);
    if (post == 0u) {
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto at = acc.get_multidimensional_index(i);
                acc[i] = as_type<int>(float(acc[i]) * sx[uint(at[1])] * sw[uint(at[0])]);
            }
        }
    } else if (ml_has_other(post)) {
        if constexpr (BM * BN / NSG <= 1024u) {
            auto ot = op.template get_destination_cooperative_tensor<TensorA, TensorB, int>();
            device const int *optr = (device const int *)(other + ulong(row0) * n + col0);
            if constexpr (FULL_TILE) {
                ot.load(tmm_stat_c<int, BN, BM>(optr, n));
            } else {
                ot.load(tmm_dyn<int>(optr, rem_n, rem_m, n));
            }
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    auto at = acc.get_multidimensional_index(i);
                    float v = float(acc[i]) * sx[uint(at[1])] * sw[uint(at[0])];
                    acc[i] = as_type<int>(ml_post<float>(v, post, s0, s1, as_type<float>(ot[i])));
                }
            }
        } else {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    auto at = acc.get_multidimensional_index(i);
                    uint col = uint(at[0]), row = uint(at[1]);
                    float ov = 0.0f;
                    if constexpr (FULL_TILE) {
                        ov = other[ulong(row0 + row) * n + col0 + col];
                    } else if (row < rem_m && col < rem_n) {
                        ov = other[ulong(row0 + row) * n + col0 + col];
                    }
                    float v = float(acc[i]) * sx[row] * sw[col];
                    acc[i] = as_type<int>(ml_post<float>(v, post, s0, s1, ov));
                }
            }
        }
    } else {
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto at = acc.get_multidimensional_index(i);
                float v = float(acc[i]) * sx[uint(at[1])] * sw[uint(at[0])];
                acc[i] = as_type<int>(ml_post<float>(v, post, s0, s1, 0.0f));
            }
        }
    }
    acc.store(tc);
}

template <uint BM, uint BN, uint NSG>
static inline void tmm_i8_body(
    device const int8_t *x, device const int8_t *w, device const float *other, device float *out,
    uint m, uint n, uint k, uint post, float s0, float s1, uint group, uint tid,
    threadgroup float *sx, threadgroup float *sw) {
    uint band = (ml_has_other(post) && k <= 512u) ? 1u : ((n >= 2u * m) ? m : TMM_BAND);
    uint2 origin = ml_tile_origin(group, m, n, BM, BN, band);
    uint row0 = origin.x, col0 = origin.y;
    uint rem_m = min(BM, m - row0), rem_n = min(BN, n - col0);
    device const float *x_sc = (device const float *)(x + ulong(m) * k);
    device const float *w_sc = (device const float *)(w + ulong(n) * k);
    if (tid < BM) sx[tid] = (tid < rem_m) ? x_sc[row0 + tid] : 0.0f;
    if (tid < BN) sw[tid] = (tid < rem_n) ? w_sc[col0 + tid] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    device const int8_t *xp = x + ulong(row0) * k;
    device const int8_t *wp = w + ulong(col0) * k;
    device const int *out_i = (device const int *)(out + ulong(row0) * n + col0);
    if (row0 + BM <= m && col0 + BN <= n) {
        tmm_i8_run_tile<BM, BN, NSG, true>(
            op, tmm_stat_k<int8_t, BM>(xp, k), tmm_stat_k<int8_t, BN>(wp, k),
            tmm_stat_c<int, BN, BM>(out_i, n), other, sx, sw, row0, col0, BM, BN, n, post, s0, s1);
    } else {
        tmm_i8_run_tile<BM, BN, NSG, false>(
            op, tmm_dyn<int8_t>(xp, k, rem_m, k), tmm_dyn<int8_t>(wp, k, rem_n, k),
            tmm_dyn<int>(out_i, rem_n, rem_m, n), other, sx, sw, row0, col0, rem_m, rem_n, n,
            post, s0, s1);
    }
}

#define TMM_I8_KERNEL(NAME, BM, BN, NSG)                                                     \
    kernel void NAME(                                                                        \
        device const int8_t *x [[buffer(0)]], device const int8_t *w [[buffer(1)]],          \
        device const float *other [[buffer(2)]], device float *out [[buffer(3)]],            \
        constant uint &m [[buffer(4)]], constant uint &n [[buffer(5)]],                      \
        constant uint &k [[buffer(6)]], constant uint &post [[buffer(7)]],                   \
        constant float &s0 [[buffer(8)]], constant float &s1 [[buffer(9)]],                  \
        uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
        threadgroup float sx[BM], sw[BN];                                                    \
        tmm_i8_body<BM, BN, NSG>(x, w, other, out, m, n, k, post, s0, s1, group, tid, sx, sw); \
    }

TMM_I8_KERNEL(tmm_i8_64x128, 64u, 128u, 4u)
TMM_I8_KERNEL(tmm_i8_128x64, 128u, 64u, 4u)
TMM_I8_KERNEL(tmm_i8_64x64, 64u, 64u, 4u)
TMM_I8_KERNEL(tmm_i8_32x64, 32u, 64u, 2u)
