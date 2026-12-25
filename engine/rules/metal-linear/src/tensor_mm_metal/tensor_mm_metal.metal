// tessera:safe_math
// tessera:metal4
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint TMM_BAND = 8u;
constant constexpr uint TMM_CAST_THREADS = 128u;
constant constexpr uint TMM_CAST_PASSES = 8u;
constant constexpr uint TMM_CAST_GROUP_ELEMS = TMM_CAST_THREADS * TMM_CAST_PASSES * 4u;

using TmmDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TmmDevF = tensor<device float, dextents<int32_t, 2>, tensor_inline>;

kernel void tmm_cast_bf16(
    device const float *x [[buffer(0)]],
    device bfloat *y [[buffer(1)]],
    constant uint &total [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    ulong lim = ulong(total);
    ulong base = ulong(tgid) * ulong(TMM_CAST_GROUP_ELEMS);
    if (base + ulong(TMM_CAST_GROUP_ELEMS) <= lim) {
        #pragma unroll
        for (uint p = 0u; p < TMM_CAST_PASSES; ++p) {
            ulong i = base + ulong(p * TMM_CAST_THREADS + tid) * 4ul;
            *(device bfloat4 *)(y + i) = bfloat4(*(device const float4 *)(x + i));
        }
        return;
    }
    #pragma unroll
    for (uint p = 0u; p < TMM_CAST_PASSES; ++p) {
        ulong i = base + ulong(p * TMM_CAST_THREADS + tid) * 4ul;
        if (i + 4ul <= lim) {
            *(device bfloat4 *)(y + i) = bfloat4(*(device const float4 *)(x + i));
        } else if (i < lim) {
            for (ulong j = i; j < lim; ++j) {
                y[j] = bfloat(x[j]);
            }
        }
    }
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

template <typename XType, bool F32_X, uint BM, uint BN, uint NSG>
static inline void tmm_body(
    device const XType *x,
    device const bfloat *w,
    device const float *other,
    device float *out,
    uint m,
    uint n,
    uint k,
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
        using StatA = tensor<device XType, extents<int32_t, dynamic_extent, int(BM)>, tensor_inline>;
        using StatB = tensor<device bfloat, extents<int32_t, dynamic_extent, int(BN)>, tensor_inline>;
        using StatC = tensor<device float, extents<int32_t, int(BN), int(BM)>, tensor_inline>;
        StatA ta(
            (device XType *)(x + ulong(row0) * k),
            extents<int32_t, dynamic_extent, int(BM)>(int(k)),
            array<int32_t, 2>({1, int(k)}));
        StatB tb(
            (device bfloat *)(w + ulong(col0) * k),
            extents<int32_t, dynamic_extent, int(BN)>(int(k)),
            array<int32_t, 2>({1, int(k)}));
        StatC tc(
            out + ulong(row0) * n + col0,
            extents<int32_t, int(BN), int(BM)>(),
            array<int32_t, 2>({1, int(n)}));
        tmm_run_tile<BM, BN, NSG, true>(op, ta, tb, tc, other, row0, col0, BM, BN, n, post, s0, s1);
        return;
    }

    uint rem_m = min(BM, m - row0);
    uint rem_n = min(BN, n - col0);
    using DynA = tensor<device XType, dextents<int32_t, 2>, tensor_inline>;
    DynA ta(
        (device XType *)(x + ulong(row0) * k),
        dextents<int32_t, 2>(int(k), int(rem_m)),
        array<int32_t, 2>({1, int(k)}));
    TmmDevB tb(
        (device bfloat *)(w + ulong(col0) * k),
        dextents<int32_t, 2>(int(k), int(rem_n)),
        array<int32_t, 2>({1, int(k)}));
    TmmDevF tc(
        out + ulong(row0) * n + col0,
        dextents<int32_t, 2>(int(rem_n), int(rem_m)),
        array<int32_t, 2>({1, int(n)}));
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
        tmm_body<XTYPE, F32_X, BM, BN, NSG>(x, w, other, out, m, n, k, post, s0, s1, group); \
    }

TMM_KERNEL(tmm_bf16_64x128, bfloat, false, 64u, 128u, 4u)
TMM_KERNEL(tmm_bf16_64x64,  bfloat, false, 64u,  64u, 4u)
TMM_KERNEL(tmm_bf16_32x64,  bfloat, false, 32u,  64u, 2u)
TMM_KERNEL(tmm_f32x_64x128, float,  true,  64u, 128u, 4u)
TMM_KERNEL(tmm_f32x_64x64,  float,  true,  64u,  64u, 4u)
TMM_KERNEL(tmm_f32x_32x64,  float,  true,  32u,  64u, 2u)
