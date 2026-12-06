// tessera:safe_math
// tessera:metal4
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint PM_TX_BM = 64u;
constant constexpr uint PM_TX_BN = 128u;
constant constexpr uint PM_TX_BK = 64u;
constant constexpr uint PM_TX_STRIDE = 72u;
constant constexpr uint PM_TX_OUT_ROWS = 16u;

using PmDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using PmGrpB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;

// Gathers routed F32 activation rows as BF16 into SMEM.
static inline void pm_tx_stage_a(
    threadgroup bfloat *a_s,
    device const float *x,
    threadgroup const uint *row_ids,
    uint nr,
    uint k0,
    uint k,
    uint repeat,
    uint tid) {
    uint r0 = tid >> 4u;
    uint c0 = (tid & 15u) << 2u;
    uint cc = k0 + c0;
    bool full_k = cc + 4u <= k;
    #pragma unroll
    for (uint dr = 0u; dr < PM_TX_BM; dr += 8u) {
        uint r = r0 + dr;
        bfloat4 v = bfloat4(0.0bf);
        if (r < nr) {
            uint xr = row_ids[r] / repeat;
            device const float *xp = x + ulong(xr) * k + cc;
            if (full_k) {
                v = bfloat4(*(device const float4 *)xp);
            } else if (cc < k) {
                v.x = bfloat(xp[0]);
                if (cc + 1u < k) v.y = bfloat(xp[1]);
                if (cc + 2u < k) v.z = bfloat(xp[2]);
                if (cc + 3u < k) v.w = bfloat(xp[3]);
            }
        }
        *(threadgroup bfloat4 *)(a_s + r * PM_TX_STRIDE + c0) = v;
    }
}

// Grouped Metal 4 matmul2d prefill for BF16 MoE experts.
kernel void pm_bf16_tx(
    device const float *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],
    device const uint *ids [[buffer(2)]], device float *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &n [[buffer(5)]],
    constant uint &k [[buffer(6)]], constant uint &count [[buffer(7)]],
    constant uint &stride [[buffer(8)]], constant uint &offset [[buffer(9)]],
    constant uint &repeat [[buffer(10)]], constant uint &first [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    (void)first;
    threadgroup union {
        bfloat a_s[PM_TX_BM * PM_TX_STRIDE];
        float os[PM_TX_OUT_ROWS * PM_TX_BN];
    } smem;
    threadgroup uint row_ids[PM_TX_BM];

    uint ob = tg.x;
    uint t = tg.y;
    if (t >= ids[0]) return;
    uint e = ids[1u + 3u * t];
    uint start = ids[2u + 3u * t];
    uint nr = ids[3u + 3u * t];
    uint max_tiles = min(rows, rows / PM_TX_BM + count + 1u);
    device const uint *order = ids + 1u + 3u * max_tiles;
    if (tid < nr) row_ids[tid] = order[start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col0 = ob * PM_TX_BN;
    if (col0 >= n) return;
    uint rem_n = min(PM_TX_BN, n - col0);
    uint simd = tid >> 5u;
    uint lane = tid & 31u;

    if (e == count) {
        uint c = lane << 2u;
        for (uint r = simd; r < nr; r += 4u) {
            uint rr = row_ids[r];
            if (c + 4u <= rem_n) {
                *(device float4 *)(out + ulong(rr) * n + col0 + c) = float4(0.0f);
            } else {
                for (uint j = 0u; j < 4u && c + j < rem_n; j++) {
                    out[ulong(rr) * n + col0 + c + j] = 0.0f;
                }
            }
        }
        return;
    }

    constexpr auto desc = matmul2d_descriptor(
        PM_TX_BM, PM_TX_BN, PM_TX_BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<PmGrpB, PmDevB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    PmGrpB ta(
        smem.a_s,
        dextents<int32_t, 2>(PM_TX_BK, PM_TX_BM),
        array<int32_t, 2>({1, int(PM_TX_STRIDE)}));
    ulong base_row = ulong(e) * stride + offset + col0;

    for (uint k0 = 0u; k0 < k; k0 += PM_TX_BK) {
        pm_tx_stage_a(smem.a_s, x, row_ids, nr, k0, k, repeat, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rem_k = min(PM_TX_BK, k - k0);
        PmDevB tb(
            (device bfloat *)(w + base_row * k + k0),
            dextents<int32_t, 2>(int(rem_k), int(rem_n)),
            array<int32_t, 2>({1, int(k)}));
        op.run(ta, tb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint c = lane << 2u;
    for (uint r_off = 0u; r_off < nr; r_off += PM_TX_OUT_ROWS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto at = acc.get_multidimensional_index(i);
                uint col = uint(at[0]);
                uint row = uint(at[1]);
                if (row >= r_off && row < r_off + PM_TX_OUT_ROWS) {
                    smem.os[(row - r_off) * PM_TX_BN + col] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r_end = min(PM_TX_OUT_ROWS, nr - r_off);
        for (uint r = simd; r < r_end; r += 4u) {
            uint rr = row_ids[r_off + r];
            if (c + 4u <= rem_n) {
                *(device float4 *)(out + ulong(rr) * n + col0 + c) =
                    *(threadgroup float4 *)(smem.os + r * PM_TX_BN + c);
            } else {
                for (uint j = 0u; j < 4u && c + j < rem_n; j++) {
                    out[ulong(rr) * n + col0 + c + j] = smem.os[r * PM_TX_BN + c + j];
                }
            }
        }
    }
}
