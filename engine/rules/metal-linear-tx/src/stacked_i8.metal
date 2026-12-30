// Opt-in W8A8 INT8 Metal 4 stacked matmul kernels.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

static inline float st_i8_row_max(float a, uint sg, uint lane, threadgroup float *part) {
    float w = simd_max(a);
    if (lane == 0u) part[sg] = w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) m = max(m, part[s]);
    return m;
}

template <uint SRC_MODE>
static inline float4 st_i8_load4(
    device const uchar *src, ulong row_off, uint q, threadgroup const half *lut) {
    if constexpr (SRC_MODE == 0u) {
        device const float *p = reinterpret_cast<device const float *>(src) + row_off + (q << 2u);
        return float4(*reinterpret_cast<device const packed_float4 *>(p));
    } else if constexpr (SRC_MODE == 1u) {
        device const ushort *p = reinterpret_cast<device const ushort *>(src) + row_off + (q << 2u);
        ushort4 v = ushort4(*reinterpret_cast<device const packed_ushort4 *>(p));
        return as_type<float4>(uint4(v) << 16u);
    } else {
        uint blk = q >> 3u, sub = q & 7u;
        device const uchar *b = src + (row_off + blk) * 33ull;
        float sc = as_type<float>(uint(b[0]) << 23u);
        uchar4 c = uchar4(*reinterpret_cast<device const packed_uchar4 *>(b + 1u + sub * 4u));
        return float4(half4(lut[c.x], lut[c.y], lut[c.z], lut[c.w])) * sc;
    }
}

template <uint SRC_MODE>
static inline void st_i8_quant_row(
    device const uchar *src, device int8_t *out, uint total, uint k, uint idx, ulong row_off,
    uint tid, threadgroup float *part, threadgroup const half *lut) {
    uint sg = tid >> 5u, lane = tid & 31u;
    uint quads = k >> 2u;
    device int8_t *yr = out + ulong(idx) * ulong(k);
    device float *sc = reinterpret_cast<device float *>(out + ulong(total) * ulong(k));
    if (k <= 4096u) {
        float4 reg[4];
        float a = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint q = p * 256u + tid;
            reg[p] = (q < quads) ? st_i8_load4<SRC_MODE>(src, row_off, q, lut) : float4(0.0f);
            float4 av = abs(reg[p]);
            a = max(a, max(max(av.x, av.y), max(av.z, av.w)));
        }
        float amax = st_i8_row_max(a, sg, lane, part);
        float inv = (amax > 0.0f) ? precise::divide(127.0f, amax) : 0.0f;
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint q = p * 256u + tid;
            if (q < quads) {
                *reinterpret_cast<device char4 *>(yr + (q << 2u)) =
                    char4(clamp(rint(reg[p] * inv), -127.0f, 127.0f));
            }
        }
        if (tid == 0u) sc[idx] = precise::divide(amax, 127.0f);
        return;
    }
    float a = 0.0f;
    for (uint q = tid; q < quads; q += 256u) {
        float4 av = abs(st_i8_load4<SRC_MODE>(src, row_off, q, lut));
        a = max(a, max(max(av.x, av.y), max(av.z, av.w)));
    }
    float amax = st_i8_row_max(a, sg, lane, part);
    float inv = (amax > 0.0f) ? precise::divide(127.0f, amax) : 0.0f;
    for (uint q = tid; q < quads; q += 256u) {
        float4 v = st_i8_load4<SRC_MODE>(src, row_off, q, lut);
        *reinterpret_cast<device char4 *>(yr + (q << 2u)) =
            char4(clamp(rint(v * inv), -127.0f, 127.0f));
    }
    if (tid == 0u) sc[idx] = precise::divide(amax, 127.0f);
}

kernel void st_quant_x_i8(
    device const uchar *x [[buffer(0)]],
    device int8_t *out [[buffer(1)]],
    constant uint &batches [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &k [[buffer(4)]],
    constant uint &x_b_stride [[buffer(5)]],
    constant uint &x_r_stride [[buffer(6)]],
    constant uint &x_fmt [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    uint total = batches * rows;
    uint idx = tg.y;
    if (idx >= total) return;
    uint b = idx / rows;
    uint r = idx - b * rows;
    ulong row_off = ulong(b) * ulong(x_b_stride) + ulong(r) * ulong(x_r_stride);
    if (x_fmt == 1u) {
        st_i8_quant_row<1u>(x, out, total, k, idx, row_off, tid, part, nullptr);
    } else {
        st_i8_quant_row<0u>(x, out, total, k, idx, row_off, tid, part, nullptr);
    }
}

kernel void st_deq_mxfp8_i8(
    device const uchar *w [[buffer(0)]],
    device int8_t *out [[buffer(1)]],
    constant uint &total [[buffer(2)]],
    constant uint &k [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half lut[256];
    threadgroup float part[8];
    bm_e4m3_lut(lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint idx = tg.y;
    if (idx >= total) return;
    ulong row_blk = ulong(idx) * ulong(k >> 5u);
    st_i8_quant_row<2u>(w, out, total, k, idx, row_blk, tid, part, lut);
}

kernel void st_quant_bf16_i8(
    device const uchar *w [[buffer(0)]],
    device int8_t *out [[buffer(1)]],
    constant uint &batches [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant uint &k [[buffer(4)]],
    constant uint &block [[buffer(5)]],
    constant uint &first [[buffer(6)]],
    constant uint &step [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    uint total = batches * n;
    uint idx = tg.y;
    if (idx >= total) return;
    uint b = idx / n;
    uint c = idx - b * n;
    ulong row_off = ulong(b) * ulong(block) + ulong(first) + ulong(c) * ulong(step);
    st_i8_quant_row<1u>(w, out, total, k, idx, row_off, tid, part, nullptr);
}

template <uint R>
static inline auto st_i8_stat_k(device const int8_t *p, uint k) {
    return tensor<device int8_t, extents<int32_t, dynamic_extent, int(R)>, tensor_inline>(
        (device int8_t *)p, extents<int32_t, dynamic_extent, int(R)>(int(k)),
        array<int32_t, 2>({1, int(k)}));
}

template <uint BN, uint BM>
static inline auto st_i8_stat_c(device int *p, uint stride) {
    return tensor<device int, extents<int32_t, int(BN), int(BM)>, tensor_inline>(
        p, extents<int32_t, int(BN), int(BM)>(), array<int32_t, 2>({1, int(stride)}));
}

static inline auto st_i8_dyn_k(device const int8_t *p, uint k, uint rem) {
    return tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t *)p, dextents<int32_t, 2>(int(k), int(rem)),
        array<int32_t, 2>({1, int(k)}));
}

static inline auto st_i8_dyn_c(device int *p, uint rem_n, uint rem_m, uint stride) {
    return tensor<device int, dextents<int32_t, 2>, tensor_inline>(
        p, dextents<int32_t, 2>(int(rem_n), int(rem_m)), array<int32_t, 2>({1, int(stride)}));
}

template <typename TensorA, typename TensorB, typename TensorC, typename Op>
static inline void st_i8_run(
    thread Op &op, TensorA ta, TensorB tb, TensorC tc,
    threadgroup const float *sx, threadgroup const float *sw) {
    auto acc = op.template get_destination_cooperative_tensor<TensorA, TensorB, int>();
    op.run(ta, tb, acc);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto at = acc.get_multidimensional_index(i);
            uint col = uint(at[0]), row = uint(at[1]);
            acc[i] = as_type<int>(float(acc[i]) * sx[row] * sw[col]);
        }
    }
    acc.store(tc);
}

#define ST_I8_PARAMS                                          \
    device const int8_t *x [[buffer(0)]],                     \
    device const int8_t *w [[buffer(1)]],                     \
    device float *out [[buffer(2)]],                          \
    constant uint &batches [[buffer(3)]],                     \
    constant uint &rows [[buffer(4)]],                        \
    constant uint &n [[buffer(5)]],                           \
    constant uint &k [[buffer(6)]],                           \
    constant uint &o_b_stride [[buffer(7)]],                  \
    constant uint &o_r_stride [[buffer(8)]],                  \
    uint2 tg [[threadgroup_position_in_grid]],                \
    uint tid [[thread_index_in_threadgroup]]

template <uint BM, uint BN, uint NSG>
static inline void st_i8_body(ST_I8_PARAMS, threadgroup float *sx, threadgroup float *sw) {
    uint r_tiles = (rows + BM - 1u) / BM;
    uint b = tg.y / r_tiles;
    uint row0 = (tg.y - b * r_tiles) * BM;
    uint col0 = tg.x * BN;
    if (b >= batches || row0 >= rows || col0 >= n) return;

    uint rem_m = min(BM, rows - row0);
    uint rem_n = min(BN, n - col0);
    ulong x_rows = ulong(batches) * ulong(rows);
    ulong w_rows = ulong(batches) * ulong(n);
    device const float *x_sc =
        reinterpret_cast<device const float *>(x + x_rows * ulong(k)) + ulong(b) * ulong(rows);
    device const float *w_sc =
        reinterpret_cast<device const float *>(w + w_rows * ulong(k)) + ulong(b) * ulong(n);
    if (tid < BM) sx[tid] = (tid < rem_m) ? x_sc[row0 + tid] : 0.0f;
    if (tid < BN) sw[tid] = (tid < rem_n) ? w_sc[col0 + tid] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    device const int8_t *xp = x + (ulong(b) * ulong(rows) + ulong(row0)) * ulong(k);
    device const int8_t *wp = w + (ulong(b) * ulong(n) + ulong(col0)) * ulong(k);
    device int *out_i = reinterpret_cast<device int *>(
        out + ulong(b) * ulong(o_b_stride) + ulong(row0) * ulong(o_r_stride) + ulong(col0));
    if (row0 + BM <= rows && col0 + BN <= n) {
        st_i8_run(
            op,
            st_i8_stat_k<BM>(xp, k),
            st_i8_stat_k<BN>(wp, k),
            st_i8_stat_c<BN, BM>(out_i, o_r_stride),
            sx, sw);
    } else {
        st_i8_run(
            op,
            st_i8_dyn_k(xp, k, rem_m),
            st_i8_dyn_k(wp, k, rem_n),
            st_i8_dyn_c(out_i, rem_n, rem_m, o_r_stride),
            sx, sw);
    }
}

#define DEFINE_ST_I8(NAME, BM, BN, NSG)                                                   \
    kernel void NAME(ST_I8_PARAMS) {                                                      \
        threadgroup float sx[BM], sw[BN];                                                 \
        st_i8_body<BM, BN, NSG>(                                                          \
            x, w, out, batches, rows, n, k, o_b_stride, o_r_stride, tg, tid, sx, sw);     \
    }

DEFINE_ST_I8(st_tx_nt_i8_64x64, 64u, 64u, 4u)
DEFINE_ST_I8(st_tx_nt_i8_64x128, 64u, 128u, 4u)
DEFINE_ST_I8(st_tx_nt_i8_128x128, 128u, 128u, 8u)
