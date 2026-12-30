// Metal 4 MXFP8 and wide BF16 stacked matmul kernels.

#define ST_MX_PARAMS                                                \
    const device uchar* x [[buffer(0)]],                            \
        const device uchar* w [[buffer(1)]],                        \
        device uchar* out [[buffer(2)]],                            \
        constant uint& batches [[buffer(3)]],                       \
        constant uint& rows [[buffer(4)]],                          \
        constant uint& n [[buffer(5)]],                             \
        constant uint& k [[buffer(6)]],                             \
        constant uint& block [[buffer(7)]],                         \
        constant uint& first [[buffer(8)]],                         \
        constant uint& step [[buffer(9)]],                          \
        constant uint& flags [[buffer(10)]],                        \
        constant uint& x_b_stride [[buffer(11)]],                   \
        constant uint& x_r_stride [[buffer(12)]],                   \
        constant uint& o_b_stride [[buffer(13)]],                   \
        constant uint& o_r_stride [[buffer(14)]],                   \
        uint2 tgid [[threadgroup_position_in_grid]],                \
        uint tid [[thread_index_in_threadgroup]]

#define ST_MX_ARGS                                                  \
    x, w, out, batches, rows, n, k, block, first, step, flags,      \
        x_b_stride, x_r_stride, o_b_stride, o_r_stride, tgid, tid

// Depth-split FP32 simdgroup MMA streaming MXFP8 matmul.
template <uint MT_TILES, uint NB, uint S, bool SPLIT_K>
static inline void bm_mx_mma_body(
    device const float *x, device const uchar *w, device float *out,
    uint m, uint n, uint k, uint ks, uint tgx, uint tgy, uint tid,
    ulong w_row_base, uint w_stride_blks, ulong x_rs, ulong o_rs, uint r0,
    threadgroup float *shm) {
    constexpr uint NB8 = NB / 8u;
    constexpr uint SG_FLOATS = (MT_TILES * 8u + NB) * 32u;
    uint col0 = tgx * NB;
    if (col0 >= n || r0 >= m) return;

    uint sg = tid >> 5u, lane = tid & 31u;
    uint qr = lane >> 2u, sub = lane & 3u, elem_sub = sub * 8u;
    uint w_sub_off = 1u + elem_sub;
    ushort quad_base = ushort(lane & ~3u);

    uint nblk = k >> 5u, blk_start, blk_end;
    bm_split_bounds<SPLIT_K>(nblk, ks, tgy, blk_start, blk_end);
    ulong row_bytes = ulong(w_stride_blks) * 33ul;

    uint sg_total = (blk_end > blk_start) ? (blk_end - blk_start) : 0u;
    uint sg_base = sg_total / S, sg_rem = sg_total % S;
    uint sg_b0 = blk_start + sg * sg_base + min(sg, sg_rem);
    uint sg_b1 = sg_b0 + sg_base + uint(sg < sg_rem);

    threadgroup float *xs = shm + sg * SG_FLOATS;
    threadgroup float *ws = xs + (MT_TILES * 8u * 32u);
    simdgroup_float8x8 acc[MT_TILES][NB8];
    #pragma unroll
    for (uint i = 0u; i < MT_TILES; i++) {
        #pragma unroll
        for (uint j = 0u; j < NB8; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    if (sg_b0 < sg_b1) {
        bool x_ok[MT_TILES];
        device const float *xp[MT_TILES];
        ulong x_off0 = (ulong(sg_b0) << 5u) + ulong(elem_sub);
        #pragma unroll
        for (uint i = 0u; i < MT_TILES; i++) {
            uint xr = r0 + i * 8u + qr;
            x_ok[i] = (xr < m);
            xp[i] = x + ulong(x_ok[i] ? xr : r0) * x_rs + x_off0;
        }
        bool w_ok[NB8];
        device const uchar *wp[NB8];
        ulong w_off0 = ulong(sg_b0) * 33ul;
        #pragma unroll
        for (uint j = 0u; j < NB8; j++) {
            uint wc = col0 + j * 8u + qr;
            w_ok[j] = (wc < n);
            wp[j] = w + ulong(w_row_base + (w_ok[j] ? wc : (n - 1u))) * row_bytes + w_off0;
        }

        float4 xa[MT_TILES], xb[MT_TILES];
        uint ew[NB8];
        uchar4 q0[NB8], q1[NB8];
        #pragma unroll
        for (uint i = 0u; i < MT_TILES; i++) {
            if (x_ok[i]) {
                xa[i] = float4(*(device const packed_float4 *)(xp[i]));
                xb[i] = float4(*(device const packed_float4 *)(xp[i] + 4u));
            } else {
                xa[i] = float4(0.0f);
                xb[i] = float4(0.0f);
            }
        }
        #pragma unroll
        for (uint j = 0u; j < NB8; j++) {
            if (w_ok[j]) {
                ew[j] = (sub == 0u) ? uint(wp[j][0]) : 0u;
                q0[j] = uchar4(*(device const packed_uchar4 *)(wp[j] + w_sub_off));
                q1[j] = uchar4(*(device const packed_uchar4 *)(wp[j] + w_sub_off + 4u));
            } else {
                ew[j] = 0u;
                q0[j] = uchar4(0);
                q1[j] = uchar4(0);
            }
        }

        for (uint c = sg_b0; c < sg_b1; c++) {
            #pragma unroll
            for (uint i = 0u; i < MT_TILES; i++) {
                uint xo = (i * 8u + qr) * 32u + elem_sub;
                *(threadgroup float4 *)(xs + xo) = xa[i];
                *(threadgroup float4 *)(xs + xo + 4u) = xb[i];
            }
            #pragma unroll
            for (uint j = 0u; j < NB8; j++) {
                float sc = as_type<float>(simd_shuffle(ew[j], quad_base) << 23u) * 256.0f;
                uint wo = (j * 8u + qr) * 32u + elem_sub;
                *(threadgroup float4 *)(ws + wo) = float4(bm_e4m3_4_scaled(q0[j])) * sc;
                *(threadgroup float4 *)(ws + wo + 4u) = float4(bm_e4m3_4_scaled(q1[j])) * sc;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint cn = c + 1u;
            if (cn < sg_b1) {
                #pragma unroll
                for (uint i = 0u; i < MT_TILES; i++) {
                    xp[i] += 32ul;
                    if (x_ok[i]) {
                        xa[i] = float4(*(device const packed_float4 *)(xp[i]));
                        xb[i] = float4(*(device const packed_float4 *)(xp[i] + 4u));
                    }
                }
                #pragma unroll
                for (uint j = 0u; j < NB8; j++) {
                    wp[j] += 33ul;
                    if (w_ok[j]) {
                        ew[j] = (sub == 0u) ? uint(wp[j][0]) : 0u;
                        q0[j] = uchar4(*(device const packed_uchar4 *)(wp[j] + w_sub_off));
                        q1[j] = uchar4(*(device const packed_uchar4 *)(wp[j] + w_sub_off + 4u));
                    }
                }
            }

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 ta[MT_TILES];
                #pragma unroll
                for (uint i = 0u; i < MT_TILES; i++) {
                    simdgroup_load(ta[i], xs + (i * 8u) * 32u + kk, 32u);
                }
                #pragma unroll
                for (uint j = 0u; j < NB8; j++) {
                    simdgroup_float8x8 tb;
                    simdgroup_load(tb, ws + (j * 8u) * 32u + kk, 32u, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint i = 0u; i < MT_TILES; i++) {
                        simdgroup_multiply_accumulate(acc[i][j], ta[i], tb, acc[i][j]);
                    }
                }
            }
            if (cn < sg_b1) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = 0u; i < MT_TILES; i++) {
        #pragma unroll
        for (uint j = 0u; j < NB8; j++) {
            simdgroup_store(acc[i][j], xs + (i * 8u) * NB + j * 8u, NB);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *dst = SPLIT_K ? (out + ulong(tgy) * ulong(m) * ulong(n)) : out;
    constexpr uint OUT_ELEMS = MT_TILES * 8u * NB;
    for (uint e = tid; e < OUT_ELEMS; e += S * 32u) {
        uint r = e / NB, col = e % NB;
        if (r0 + r < m && col0 + col < n) {
            float sum = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < S; q++) sum += shm[q * SG_FLOATS + e];
            dst[ulong(r0 + r) * o_rs + ulong(col0 + col)] = sum;
        }
    }
}

// Batched MXFP8 stacked decode over shared block_metal helpers.
template <uint MT, uint NC>
static inline void st_mx_body(ST_MX_PARAMS) {
    (void)batches;
    (void)flags;
    uint r_tiles = (rows + MT - 1u) / MT;
    uint batch = tgid.y / r_tiles;
    uint r0 = (tgid.y - batch * r_tiles) * MT;
    ulong w_row_base = ulong(batch) * ulong(block / step) + ulong(first / step);
    bm_mx_body<BM_MXFP8, MT, NC, false>(
        reinterpret_cast<const device float*>(x) + ulong(batch) * ulong(x_b_stride),
        w,
        reinterpret_cast<device float*>(out) + ulong(batch) * ulong(o_b_stride),
        rows, n, k, 1u, tgid, tid,
        w_row_base, ulong(x_r_stride), ulong(o_r_stride), r0);
}

#define DEFINE_ST_MX(NAME, MT, NC) \
    kernel void NAME(ST_MX_PARAMS) { st_mx_body<MT, NC>(ST_MX_ARGS); }
DEFINE_ST_MX(st_mx_m1_c1, 1u, 1u) DEFINE_ST_MX(st_mx_m1_c2, 1u, 2u) DEFINE_ST_MX(st_mx_m2_c2, 2u, 2u)
DEFINE_ST_MX(st_mx_m3_c2, 3u, 2u) DEFINE_ST_MX(st_mx_m4_c2, 4u, 2u) DEFINE_ST_MX(st_mx_m5_c2, 5u, 2u)
DEFINE_ST_MX(st_mx_m6_c2, 6u, 2u) DEFINE_ST_MX(st_mx_m7_c2, 7u, 2u) DEFINE_ST_MX(st_mx_m8_c2, 8u, 2u)

// Depth-split FP32 simdgroup MMA stacked MXFP8 decode.
template <uint NB>
static inline void st_mx_mma_body(ST_MX_PARAMS, threadgroup float *shm) {
    (void)flags;
    uint r_tiles = (rows + 7u) / 8u, batch = tgid.y / r_tiles;
    if (batch >= batches) return;
    uint r0 = (tgid.y - batch * r_tiles) * 8u;
    ulong w_row_base = ulong(batch) * ulong(block / step) + ulong(first / step);
    bm_mx_mma_body<1u, NB, 4u, false>(
        reinterpret_cast<const device float*>(x) + ulong(batch) * ulong(x_b_stride),
        w,
        reinterpret_cast<device float*>(out) + ulong(batch) * ulong(o_b_stride),
        rows, n, k, 1u, tgid.x, 0u, tid,
        w_row_base, step >> 5u, ulong(x_r_stride), ulong(o_r_stride), r0, shm);
}

#define DEFINE_ST_MX_MMA(NAME, NB) \
    kernel void NAME(ST_MX_PARAMS) { \
        threadgroup float shm[4u * (8u + NB) * 32u]; \
        st_mx_mma_body<NB>(ST_MX_ARGS, shm); \
    }
DEFINE_ST_MX_MMA(st_mx_mma_n8, 8u)
DEFINE_ST_MX_MMA(st_mx_mma_n16, 16u)

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
using StMxDevF = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
using StMxDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;

template <bool SWAPPED, uint BM, uint BN, uint NSG, typename Ta>
static inline void st_mx_tx_run(
    thread Ta& ta, const device bfloat* wb, thread StMxDevF& tc,
    uint k, uint rem_n, uint col0, uint step) {
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, !SWAPPED, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    if constexpr (SWAPPED) {
        StMxDevB tb((device bfloat*)(wb + col0), dextents<int32_t, 2>(int(rem_n), int(k)), array<int32_t, 2>({1, int(step)}));
        op.run(ta, tb, tc);
    } else {
        StMxDevB tb((device bfloat*)(wb + ulong(col0) * step), dextents<int32_t, 2>(int(k), int(rem_n)), array<int32_t, 2>({1, int(step)}));
        op.run(ta, tb, tc);
    }
}

template <bool SWAPPED, bool X_BF16_ONLY, uint BM, uint BN, uint NSG>
static inline void st_mx_tx_body(ST_MX_PARAMS) {
    (void)flags; (void)tid;
    uint r_tiles = (rows + BM - 1u) / BM, b = tgid.y / r_tiles;
    uint row0 = (tgid.y - b * r_tiles) * BM, col0 = tgid.x * BN;
    if (b >= batches || row0 >= rows || col0 >= n) return;
    uint rem_m = min(BM, rows - row0), rem_n = min(BN, n - col0);
    const device bfloat* wb = reinterpret_cast<const device bfloat*>(w) + ulong(b) * block + first;
    StMxDevF tc(
        reinterpret_cast<device float*>(out) + ulong(b) * o_b_stride + ulong(row0) * o_r_stride + col0,
        dextents<int32_t, 2>(int(rem_n), int(rem_m)), array<int32_t, 2>({1, int(o_r_stride)}));
    ulong x_off = ulong(b) * x_b_stride + ulong(row0) * x_r_stride;
    if constexpr (X_BF16_ONLY) {
        StMxDevB ta(
            (device bfloat*)(reinterpret_cast<const device bfloat*>(x) + x_off),
            dextents<int32_t, 2>(int(k), int(rem_m)), array<int32_t, 2>({1, int(x_r_stride)}));
        st_mx_tx_run<SWAPPED, BM, BN, NSG>(ta, wb, tc, k, rem_n, col0, step);
    } else if ((flags & 3u) == 1u) {
        StMxDevB ta(
            (device bfloat*)(reinterpret_cast<const device bfloat*>(x) + x_off),
            dextents<int32_t, 2>(int(k), int(rem_m)), array<int32_t, 2>({1, int(x_r_stride)}));
        st_mx_tx_run<SWAPPED, BM, BN, NSG>(ta, wb, tc, k, rem_n, col0, step);
    } else {
        StMxDevF ta(
            (device float*)(reinterpret_cast<const device float*>(x) + x_off),
            dextents<int32_t, 2>(int(k), int(rem_m)), array<int32_t, 2>({1, int(x_r_stride)}));
        st_mx_tx_run<SWAPPED, BM, BN, NSG>(ta, wb, tc, k, rem_n, col0, step);
    }
}

#define DEFINE_ST_MX_TX(NAME, SW, BF_ONLY, BM, BN, NSG) \
    kernel void NAME(ST_MX_PARAMS) { st_mx_tx_body<SW, BF_ONLY, BM, BN, NSG>(ST_MX_ARGS); }
DEFINE_ST_MX_TX(st_tx_nt_bf16_32x64, false, false, 32u, 64u, 4u)
DEFINE_ST_MX_TX(st_tx_t_bf16_32x64, true, false, 32u, 64u, 4u)
DEFINE_ST_MX_TX(st_tx_nt_bf16, false, false, 64u, 64u, 4u)
DEFINE_ST_MX_TX(st_tx_t_bf16, true, false, 64u, 64u, 4u)
DEFINE_ST_MX_TX(st_tx_nt_bf16_64x128, false, true, 64u, 128u, 4u)
DEFINE_ST_MX_TX(st_tx_t_bf16_64x128, true, true, 64u, 128u, 4u)
DEFINE_ST_MX_TX(st_tx_nt_bf16_128x128_8sg, false, true, 128u, 128u, 8u)
DEFINE_ST_MX_TX(st_tx_t_bf16_128x128_8sg, true, true, 128u, 128u, 8u)

// Builds one stacked MXFP8 tile descriptor for `tgid`.
template <uint BM, uint BN, uint BK, uint KS, typename Xa>
static inline bool st_mx8_init(ST_MX_PARAMS, uint2 ntg, thread BmTxTile &t) {
    (void)flags;
    uint r_tiles = (rows + BM - 1u) / BM, per_split = batches * r_tiles;
    uint ks = KS ? KS : (ntg.y / per_split);
    uint split = tgid.y / per_split, by = tgid.y - split * per_split;
    uint b = by / r_tiles, row0 = (by - b * r_tiles) * BM, col0 = tgid.x * BN;
    if (split >= ks || b >= batches || row0 >= rows || col0 >= n) return false;
    uint nsteps = k / BK, chunk = (nsteps + ks - 1u) / ks;
    ulong w_row = ulong(b) * (block / step) + first / step + col0;
    t = {(device float*)(reinterpret_cast<const device Xa*>(x) + ulong(b) * x_b_stride + ulong(row0) * x_r_stride),
         w + w_row * (step >> 5u) * 33ull,
         reinterpret_cast<device float*>(out) + ulong(split) * batches * rows * n
             + ulong(b) * o_b_stride + ulong(row0) * o_r_stride + col0,
         x_r_stride, step >> 5u, o_r_stride, min(BM, rows - row0), min(BN, n - col0),
         split * chunk, min(nsteps, (split + 1u) * chunk), tid};
    return true;
}

template <
    uint BM, uint BN, uint BK, uint STRIDE, uint KS,
    typename Xa = float, bool PAD_M = false, bool STAGE_A = false, uint NBUF = 2u>
static inline void st_mx8_se(
    ST_MX_PARAMS, uint2 ntg, threadgroup bfloat sb[NBUF][BN][STRIDE],
    threadgroup bfloat *sa = nullptr) {
    BmTxTile t;
    if (st_mx8_init<BM, BN, BK, KS, Xa>(ST_MX_ARGS, ntg, t))
        bm_tx_tile<BM, BN, BK, STRIDE, 4u, NBUF, Xa, PAD_M, STAGE_A>(t, sb, sa);
}

#define DEFINE_ST_MX8_SE(NAME, BM, BN, KS) \
    kernel void NAME(ST_MX_PARAMS, uint2 ntg [[threadgroups_per_grid]]) { \
        threadgroup bfloat sb[2][BN][64]; \
        st_mx8_se<BM, BN, 64u, 64u, KS>(ST_MX_ARGS, ntg, sb); \
    }
DEFINE_ST_MX8_SE(st_tx_nt_mx8_32x64, 32u, 64u, 1u)
DEFINE_ST_MX8_SE(st_tx_nt_mx8_64x64, 64u, 64u, 1u)
DEFINE_ST_MX8_SE(st_tx_nt_mx8_32x64_ks2, 32u, 64u, 2u)
DEFINE_ST_MX8_SE(st_tx_nt_mx8_48x64_ks2_se, 48u, 64u, 2u)
DEFINE_ST_MX8_SE(st_tx_nt_mx8_64x64_ks2, 64u, 64u, 2u)

// Casts strided F32 stacked rows to padded contiguous BF16.
kernel void st_cast_bf16_pad(
    const device float* x [[buffer(0)]], device bfloat* y [[buffer(1)]],
    constant uint& batches [[buffer(2)]], constant uint& rows [[buffer(3)]],
    constant uint& pad_m [[buffer(4)]], constant uint& k [[buffer(5)]],
    constant uint& x_b_stride [[buffer(6)]], constant uint& x_r_stride [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint b = tg.y / pad_m, r = tg.y - b * pad_m;
    if (b >= batches) return;
    device bfloat* yd = y + ulong(tg.y) * k;
    const device float* xs = x + ulong(b) * x_b_stride + ulong(r) * x_r_stride;
    uint base = tg.x * 1024u;
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        uint c = base + (p * 128u + tid) * 4u;
        if (c + 4u <= k) {
            *reinterpret_cast<device bfloat4*>(yd + c) = (r < rows)
                ? bfloat4(float4(*reinterpret_cast<const device packed_float4*>(xs + c)))
                : bfloat4(0.0bf);
        }
    }
}

#define DEFINE_ST_MX8_BF(NAME, BM) \
    kernel void NAME(ST_MX_PARAMS, uint2 ntg [[threadgroups_per_grid]]) { \
        threadgroup bfloat sb[2][64][40]; \
        st_mx8_se<BM, 64u, 32u, 40u, 0u, bfloat, true>(ST_MX_ARGS, ntg, sb); \
    }
#define DEFINE_ST_MX8_SG(NAME, BM) \
    kernel void NAME(ST_MX_PARAMS, uint2 ntg [[threadgroups_per_grid]]) { \
        threadgroup bfloat sb[4][2][16][32]; BmTxTile t; \
        if (st_mx8_init<BM, 64u, 32u, 0u, bfloat>(ST_MX_ARGS, ntg, t)) \
            bm_tx_sg_tile<BM>(t, sb[tid >> 5u]); \
    }
DEFINE_ST_MX8_BF(st_tx_nt_mx8_32x64_b32, 32u)
DEFINE_ST_MX8_SG(st_tx_nt_mx8_40x64_b32, 40u) DEFINE_ST_MX8_BF(st_tx_nt_mx8_40x64_b32_4sg, 40u)
DEFINE_ST_MX8_SG(st_tx_nt_mx8_48x64_b32, 48u) DEFINE_ST_MX8_BF(st_tx_nt_mx8_48x64_b32_4sg, 48u)
DEFINE_ST_MX8_BF(st_tx_nt_mx8_64x64_b32, 64u) DEFINE_ST_MX8_BF(st_tx_nt_mx8_72x64_b32, 72u)
DEFINE_ST_MX8_BF(st_tx_nt_mx8_80x64_b32, 80u) DEFINE_ST_MX8_BF(st_tx_nt_mx8_96x64_b32, 96u)

#define DEFINE_ST_MX8_F32S(NAME, BM, BN, BK, ST) \
    kernel void NAME(ST_MX_PARAMS, uint2 ntg [[threadgroups_per_grid]]) { \
        threadgroup bfloat sa[2][BM][ST], sb[2][BN][ST]; \
        st_mx8_se<BM, BN, BK, ST, 0u, float, false, true>(ST_MX_ARGS, ntg, sb, &sa[0][0][0]); \
    }
DEFINE_ST_MX8_F32S(st_tx_nt_mx8_8x64_b32s, 8u, 64u, 32u, 40u)
DEFINE_ST_MX8_F32S(st_tx_nt_mx8_16x64_b32s, 16u, 64u, 32u, 32u)
DEFINE_ST_MX8_F32S(st_tx_nt_mx8_24x64_b32s, 24u, 64u, 32u, 32u)
DEFINE_ST_MX8_F32S(st_tx_nt_mx8_8x32_b64s, 8u, 32u, 64u, 64u)
DEFINE_ST_MX8_F32S(st_tx_nt_mx8_16x32_b64s, 16u, 32u, 64u, 64u)
DEFINE_ST_MX8_F32S(st_tx_nt_mx8_24x32_b64s, 24u, 32u, 64u, 64u)
DEFINE_ST_MX8_F32S(st_tx_nt_mx8_32x32_b64s, 32u, 32u, 64u, 64u)

#define DEFINE_ST_MX8_SG2_B64(NAME, BM) \
    kernel void NAME(ST_MX_PARAMS, uint2 ntg [[threadgroups_per_grid]]) { \
        threadgroup bfloat sb[2][2][16][64]; BmTxTile t; \
        if (st_mx8_init<BM, 32u, 64u, 0u, bfloat>(ST_MX_ARGS, ntg, t)) \
            bm_tx_sg_tile_b64<BM>(t, sb[tid >> 5u]); \
    }
DEFINE_ST_MX8_SG2_B64(st_tx_nt_mx8_40x32_b64, 40u)
DEFINE_ST_MX8_SG2_B64(st_tx_nt_mx8_48x32_b64, 48u)
DEFINE_ST_MX8_SG2_B64(st_tx_nt_mx8_64x32_b64, 64u)
DEFINE_ST_MX8_SG2_B64(st_tx_nt_mx8_72x32_b64, 72u)
DEFINE_ST_MX8_SG2_B64(st_tx_nt_mx8_80x32_b64, 80u)
DEFINE_ST_MX8_SG2_B64(st_tx_nt_mx8_96x32_b64, 96u)

// Full F32-input tiles with static extents.
template <uint BM, uint BN, uint NSG>
static inline void st_tx_full(ST_MX_PARAMS) {
    (void)flags; (void)tid;
    uint r_tiles = rows / BM, b = tgid.y / r_tiles;
    uint row0 = (tgid.y - b * r_tiles) * BM, col0 = tgid.x * BN;
    if (b >= batches || row0 + BM > rows || col0 + BN > n) return;
    using Ea = extents<int32_t, dynamic_extent, int32_t(BM)>;
    using Eb = extents<int32_t, dynamic_extent, int32_t(BN)>;
    using Ec = extents<int32_t, int32_t(BN), int32_t(BM)>;
    tensor<device float, Ea, tensor_inline> ta(
        (device float*)(reinterpret_cast<const device float*>(x) + ulong(b) * x_b_stride + ulong(row0) * x_r_stride),
        Ea(int(k)), array<int32_t, 2>({1, int(x_r_stride)}));
    tensor<device bfloat, Eb, tensor_inline> tb(
        (device bfloat*)(reinterpret_cast<const device bfloat*>(w) + ulong(b) * block + first + ulong(col0) * step),
        Eb(int(k)), array<int32_t, 2>({1, int(step)}));
    tensor<device float, Ec, tensor_inline> tc(
        reinterpret_cast<device float*>(out) + ulong(b) * o_b_stride + ulong(row0) * o_r_stride + col0,
        Ec(), array<int32_t, 2>({1, int(o_r_stride)}));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    op.run(ta, tb, tc);
}

#define DEFINE_ST_TX_FULL(NAME, BM, BN, NSG) \
    kernel void NAME(ST_MX_PARAMS) { st_tx_full<BM, BN, NSG>(ST_MX_ARGS); }
DEFINE_ST_TX_FULL(st_tx_nt_f32x_128x256, 128u, 256u, 16u)
#endif
