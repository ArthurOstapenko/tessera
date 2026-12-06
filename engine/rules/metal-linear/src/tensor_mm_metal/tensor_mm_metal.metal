// tessera:safe_math
// tessera:metal4
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint TMM_BK = 64u;
constant constexpr uint TMM_STRIDE = 72u;
constant constexpr uint TMM_BAND = 8u;
constant constexpr uint TMM_OUT_ROWS = 16u;

using TmmDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TmmGrpB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;
using TmmDevF = tensor<device float, dextents<int32_t, 2>, tensor_inline>;

static inline float tmm_tanh1(float v) {
    return tanh(clamp(v, -10.0f, 10.0f));
}

static inline float4 tmm_tanh4(float4 v) {
    return tanh(clamp(v, float4(-10.0f), float4(10.0f)));
}

static inline float tmm_post1(float v, uint post, float scale) {
    if (post == 1u) return tmm_tanh1(v);
    if (post == 2u) return 1.0f / (1.0f + exp(-v));
    if (post == 5u) {
        float s = v * scale;
        return s / (1.0f + exp(-s));
    }
    return v;
}

// Band-swizzled tile origin for L2 weight reuse.
static inline uint2 tmm_tile_origin(uint group, uint m, uint n, uint bm, uint bn) {
    uint tiles_m = (m + bm - 1u) / bm;
    uint band = (n >= 2u * m) ? tiles_m : min(TMM_BAND, tiles_m);
    uint per_band = band * ((n + bn - 1u) / bn);
    uint first = (group / per_band) * band;
    uint height = min(band, tiles_m - first);
    uint row0 = (first + (group % per_band) % height) * bm;
    uint col0 = ((group % per_band) / height) * bn;
    return uint2(row0, col0);
}

// Stages one full BMx64 F32 activation tile as BF16.
template <uint BM>
static inline void tmm_stage_a_full(
    threadgroup bfloat *a_s,
    device const float *x,
    uint row0,
    uint k0,
    uint k,
    uint tid) {
    uint r0 = tid >> 4u;
    uint c0 = (tid & 15u) << 2u;
    #pragma unroll
    for (uint dr = 0u; dr < BM; dr += 8u) {
        device const float *xp = x + ulong(row0 + r0 + dr) * k + k0 + c0;
        *(threadgroup bfloat4 *)(a_s + (r0 + dr) * TMM_STRIDE + c0) =
            bfloat4(*(device const float4 *)xp);
    }
}

// Stages one edge BMx64 F32 activation tile as BF16.
template <uint BM>
static inline void tmm_stage_a_edge(
    threadgroup bfloat *a_s,
    device const float *x,
    uint row0,
    uint k0,
    uint m,
    uint k,
    uint tid) {
    uint r0 = tid >> 4u;
    uint c0 = (tid & 15u) << 2u;
    #pragma unroll
    for (uint dr = 0u; dr < BM; dr += 8u) {
        uint rr = row0 + r0 + dr;
        uint cc = k0 + c0;
        bfloat4 v = bfloat4(0.0bf);
        if (rr < m && cc + 4u <= k) {
            v = bfloat4(*(device const float4 *)(x + ulong(rr) * k + cc));
        } else if (rr < m && cc < k) {
            device const float *xp = x + ulong(rr) * k + cc;
            v.x = bfloat(xp[0]);
            if (cc + 1u < k) v.y = bfloat(xp[1]);
            if (cc + 2u < k) v.z = bfloat(xp[2]);
            if (cc + 3u < k) v.w = bfloat(xp[3]);
        }
        *(threadgroup bfloat4 *)(a_s + (r0 + dr) * TMM_STRIDE + c0) = v;
    }
}

template <uint BM, uint BN, bool HAS_OTHER>
static inline void tmm_body(
    device const float *x,
    device const bfloat *w,
    device const float *other,
    device float *out,
    uint m,
    uint n,
    uint k,
    uint post,
    float scale,
    uint group,
    uint tid,
    threadgroup bfloat *a_s,
    threadgroup float *os) {
    uint2 origin = tmm_tile_origin(group, m, n, BM, BN);
    uint row0 = origin.x;
    uint col0 = origin.y;
    bool full_m = row0 + BM <= m;
    bool full_n = col0 + BN <= n;
    uint rem_m = min(BM, m - row0);
    uint rem_n = min(BN, n - col0);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, TMM_BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<TmmGrpB, TmmDevB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    TmmGrpB ta(a_s, dextents<int32_t, 2>(TMM_BK, BM), array<int32_t, 2>({1, int(TMM_STRIDE)}));

    uint k_full = k & ~(TMM_BK - 1u);
    if (full_m && full_n) {
        for (uint k0 = 0u; k0 < k_full; k0 += TMM_BK) {
            tmm_stage_a_full<BM>(a_s, x, row0, k0, k, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            TmmDevB tb(
                (device bfloat *)(w + ulong(col0) * k + k0),
                dextents<int32_t, 2>(TMM_BK, BN),
                array<int32_t, 2>({1, int(k)}));
            op.run(ta, tb, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint k0 = 0u; k0 < k_full; k0 += TMM_BK) {
            if (full_m) {
                tmm_stage_a_full<BM>(a_s, x, row0, k0, k, tid);
            } else {
                tmm_stage_a_edge<BM>(a_s, x, row0, k0, m, k, tid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            TmmDevB tb(
                (device bfloat *)(w + ulong(col0) * k + k0),
                dextents<int32_t, 2>(TMM_BK, int(rem_n)),
                array<int32_t, 2>({1, int(k)}));
            op.run(ta, tb, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (k_full < k) {
        tmm_stage_a_edge<BM>(a_s, x, row0, k_full, m, k, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TmmDevB tb(
            (device bfloat *)(w + ulong(col0) * k + k_full),
            dextents<int32_t, 2>(int(k - k_full), int(rem_n)),
            array<int32_t, 2>({1, int(k)}));
        op.run(ta, tb, acc);
    }

    if constexpr (!HAS_OTHER) {
        if (post != 0u) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    acc[i] = tmm_post1(acc[i], post, scale);
                }
            }
        }
        TmmDevF tc(
            out + ulong(row0) * n + col0,
            dextents<int32_t, 2>(int(rem_n), int(rem_m)),
            array<int32_t, 2>({1, int(n)}));
        acc.store(tc);
        return;
    }

    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    for (uint r_off = 0u; r_off < rem_m; r_off += TMM_OUT_ROWS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto at = acc.get_multidimensional_index(i);
                uint col = uint(at[0]);
                uint row = uint(at[1]);
                if (row >= r_off && row < r_off + TMM_OUT_ROWS) {
                    os[(row - r_off) * BN + col] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r_end = min(TMM_OUT_ROWS, rem_m - r_off);
        if constexpr (BN == 128u) {
            uint c = lane << 2u;
            for (uint r = simd; r < r_end; r += 4u) {
                uint rr = row0 + r_off + r;
                if (c + 4u <= rem_n) {
                    float4 v = *(threadgroup float4 *)(os + r * BN + c);
                    float4 ov = *(device const float4 *)(other + ulong(rr) * n + col0 + c);
                    v = (post == 4u ? tmm_tanh4(v) : (1.0f / (1.0f + exp(-v)))) * ov;
                    *(device float4 *)(out + ulong(rr) * n + col0 + c) = v;
                } else {
                    for (uint j = 0u; j < 4u && c + j < rem_n; j++) {
                        float v = os[r * BN + c + j];
                        float ov = other[ulong(rr) * n + col0 + c + j];
                        v = (post == 4u ? tmm_tanh1(v) : (1.0f / (1.0f + exp(-v)))) * ov;
                        out[ulong(rr) * n + col0 + c + j] = v;
                    }
                }
            }
        } else {
            uint r_sub = lane >> 4u;
            uint c = (lane & 15u) << 2u;
            for (uint r = simd * 2u + r_sub; r < r_end; r += 8u) {
                uint rr = row0 + r_off + r;
                if (c + 4u <= rem_n) {
                    float4 v = *(threadgroup float4 *)(os + r * BN + c);
                    float4 ov = *(device const float4 *)(other + ulong(rr) * n + col0 + c);
                    v = (post == 4u ? tmm_tanh4(v) : (1.0f / (1.0f + exp(-v)))) * ov;
                    *(device float4 *)(out + ulong(rr) * n + col0 + c) = v;
                } else {
                    for (uint j = 0u; j < 4u && c + j < rem_n; j++) {
                        float v = os[r * BN + c + j];
                        float ov = other[ulong(rr) * n + col0 + c + j];
                        v = (post == 4u ? tmm_tanh1(v) : (1.0f / (1.0f + exp(-v)))) * ov;
                        out[ulong(rr) * n + col0 + c + j] = v;
                    }
                }
            }
        }
    }
}

#define TMM_KERNEL(NAME, BM, BN)                                                           \
    kernel void NAME(                                                                      \
        device const float *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],         \
        device float *out [[buffer(2)]],                                                   \
        constant uint &m [[buffer(3)]], constant uint &n [[buffer(4)]],                    \
        constant uint &k [[buffer(5)]], constant uint &post [[buffer(6)]],                 \
        constant float &scale [[buffer(7)]],                                               \
        uint group [[threadgroup_position_in_grid]],                                       \
        uint tid [[thread_index_in_threadgroup]]) {                                        \
        threadgroup bfloat a_s[(BM) * TMM_STRIDE];                                         \
        tmm_body<BM, BN, false>(                                                           \
            x, w, nullptr, out, m, n, k, post, scale, group, tid, a_s, nullptr);           \
    }

#define TMM_GATE_KERNEL(NAME, BM, BN)                                                      \
    kernel void NAME(                                                                      \
        device const float *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],         \
        device const float *other [[buffer(2)]], device float *out [[buffer(3)]],          \
        constant uint &m [[buffer(4)]], constant uint &n [[buffer(5)]],                    \
        constant uint &k [[buffer(6)]], constant uint &post [[buffer(7)]],                 \
        constant float &scale [[buffer(8)]],                                               \
        uint group [[threadgroup_position_in_grid]],                                       \
        uint tid [[thread_index_in_threadgroup]]) {                                        \
        threadgroup union {                                                                \
            bfloat a_s[(BM) * TMM_STRIDE];                                                 \
            float os[TMM_OUT_ROWS * (BN)];                                                 \
        } smem;                                                                            \
        tmm_body<BM, BN, true>(                                                            \
            x, w, other, out, m, n, k, post, scale, group, tid, smem.a_s, smem.os);        \
    }

TMM_KERNEL(tmm_bf16_64x128, 64u, 128u)
TMM_GATE_KERNEL(tmm_bf16_64x128_gate, 64u, 128u)
TMM_KERNEL(tmm_bf16_32x64, 32u, 64u)
TMM_GATE_KERNEL(tmm_bf16_32x64_gate, 32u, 64u)
