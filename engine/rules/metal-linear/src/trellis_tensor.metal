// tessera:metal4
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// Tensor-op picked trellis prefill: 64 rows, 128 outputs.
constant constexpr uint TM_TX_ROWS = 64u;
constant constexpr uint TM_TX_KC = 64u;
constant constexpr uint TM_TX_WS = TM_TX_KC + 8u;
constant constexpr uint TM_TX_OUT_ROWS = 16u;

using TmTxDev = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TmTxGroup = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

// Stores two decoded quads into stride-72 scratch.
static inline void tm_tx_put(threadgroup half *d, half4 wa, half4 wb) {
    *(threadgroup half2 *)(d) = wa.xy;
    *(threadgroup half2 *)(d + 8u) = wa.zw;
    *(threadgroup half2 *)(d + 8u * TM_TX_WS) = wb.xy;
    *(threadgroup half2 *)(d + 8u * TM_TX_WS + 8u) = wb.zw;
}

// Decodes one chunk of group `cg` into shared weights.
template <uint K, uint BOOK>
static inline void tm_tx_decode(
    device const uint *tiles, uint c, uint cg, uint lane, threadgroup half *ws, uint wrt0,
    TmWordMap wm, uint sh, uint rsh, uint rsh3) {
    constexpr uint tw = 8u * K;
    constexpr uint steps = TM_TX_KC / 16u;
    #pragma unroll
    for (uint s = 0u; s < steps; s++) {
        uint at = ((c * steps + s) * 8u + cg * 2u) * tw;
        half4 wa0, wb0, wa1, wb1;
        if constexpr (K == 4u) {
            tm_decode_tile<4u, BOOK>(tiles[at + lane], wm, wa0, wb0);
            tm_decode_tile<4u, BOOK>(tiles[at + tw + lane], wm, wa1, wb1);
        } else {
            tm_decode_words<K, BOOK>(tiles[at + wm.i0], tiles[at + wm.i1], sh, rsh, rsh3, wa0, wb0);
            tm_decode_words<K, BOOK>(
                tiles[at + tw + wm.i0], tiles[at + tw + wm.i1], sh, rsh, rsh3, wa1, wb1);
        }
        tm_tx_put(ws + s * 16u + wrt0, wa0, wb0);
        tm_tx_put(ws + 16u * TM_TX_WS + s * 16u + wrt0, wa1, wb1);
    }
}

// Each group decodes its 32 columns, then one shared matmul2d.
template <uint K, uint BOOK>
static inline void tm_pickmix_tx_body(
    device const half *xh, device const uchar *w, device const uchar *mat,
    device const float *sv, device const float *extra, device float *out,
    uint n, uint k, uint post, uint e, uint ob, uint nr, uint t, uint tid,
    threadgroup half *ws, threadgroup float *os, threadgroup const uint *row_ids) {
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = tm_picked_walk<K>(w, mat, n, k, ob);
    TmWordMap wm = tm_word_map<K, BOOK>(lane);
    uint wrt0 = (simd * 32u + cc) * TM_TX_WS + (rr << 1u);
    uint sh = (K == 4u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;

    constexpr auto desc = matmul2d_descriptor(
        TM_TX_ROWS, 128, TM_TX_KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<TmTxDev, TmTxGroup, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    device const half *xt = xh + ulong(t) * TM_TX_ROWS * k;
    TmTxGroup tb(ws, dextents<int32_t, 2>(TM_TX_KC, 128), array<int32_t, 2>({1, int(TM_TX_WS)}));
    device const uchar *gb = walk.at;
    for (uint b = 0u; b < walk.blocks; b++) {
        for (uint c = 0u; c < 128u / TM_TX_KC; c++) {
            tm_tx_decode<K, BOOK>(
                (device const uint *)gb, c, simd, lane, ws, wrt0, wm, sh, rsh, rsh3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            TmTxDev ta((device half *)(xt + (b << 7u) + c * TM_TX_KC),
                       dextents<int32_t, 2>(TM_TX_KC, TM_TX_ROWS), array<int32_t, 2>({1, int(k)}));
            op.run(ta, tb, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        gb += walk.stride;
    }

    uint base = (ob << 7u) + (lane << 2u);
    float4 sv_sc = *(device const float4 *)(sv + ulong(e) * n + base);
    for (uint r_off = 0u; r_off < nr; r_off += TM_TX_OUT_ROWS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto at = acc.get_multidimensional_index(i);
                uint col = uint(at[0]), row = uint(at[1]);
                if (row >= r_off && row < r_off + TM_TX_OUT_ROWS) {
                    os[(row - r_off) * 128u + col] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r_end = min(TM_TX_OUT_ROWS, nr - r_off);
        for (uint r = simd; r < r_end; r += 4u) {
            uint rr_idx = row_ids[r_off + r];
            ulong off = ulong(rr_idx) * n + base;
            float4 y = tm_get4(os + r * 128u + (lane << 2u)) * tm_book_scale<BOOK>();
            y = tm_pick_post(tm_turn_out(y, sv_sc, lane), post, extra, base, off);
            *(device float4 *)(out + off) = y;
        }
    }
}

#define TM_PICKTX_KERNEL(NAME, BOOK)                                                             \
    kernel void NAME(TM_PICKED_ARGS, device const half *xh [[buffer(17)]]) {                     \
        (void)x; (void)su; (void)repeat; (void)book; (void)turned;                               \
        threadgroup union {                                                                      \
            half ws[128u * TM_TX_WS];                                                            \
            float os[TM_TX_OUT_ROWS * 128u];                                                     \
        } scratch;                                                                               \
        TM_PICK_TILE_START(TM_TX_ROWS)                                                           \
        if (ek == 2u)                                                                            \
            tm_pickmix_tx_body<2u, BOOK>(                                                        \
                xh, w, mat, sv, extra, out, n, k, post, e, ob, nr, t, tid,                       \
                scratch.ws, scratch.os, row_ids);                                                \
        else if (ek == 3u)                                                                       \
            tm_pickmix_tx_body<3u, BOOK>(                                                        \
                xh, w, mat, sv, extra, out, n, k, post, e, ob, nr, t, tid,                       \
                scratch.ws, scratch.os, row_ids);                                                \
        else                                                                                     \
            tm_pickmix_tx_body<4u, BOOK>(                                                        \
                xh, w, mat, sv, extra, out, n, k, post, e, ob, nr, t, tid,                       \
                scratch.ws, scratch.os, row_ids);                                                \
    }

TM_PICKTX_KERNEL(tm_picktx_mcg_t, TM_BOOK_MCG)
TM_PICKTX_KERNEL(tm_picktx_mul1_t, TM_BOOK_MUL1)
TM_PICKTX_KERNEL(tm_picktx_pmcgx_t, TM_BOOK_PMCGX)
TM_PICKTX_KERNEL(tm_picktx_pmul1x_t, TM_BOOK_PMUL1X)
TM_PICKTX_KERNEL(tm_picktx_pmul1xf16_t, TM_BOOK_PMUL1X_F16)
