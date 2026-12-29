// tessera:metal4
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// Tensor-op picked trellis prefill: 64 rows, 128 outputs.
constant constexpr uint TM_TX_ROWS = 64u;
constant constexpr uint TM_TX_KC = 64u;
constant constexpr uint TM_TX_WS = TM_TX_KC + 8u;
constant constexpr uint TM_TX_OUT_ROWS = 32u;

using TmTxDev = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TmTxGroup = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

// Stores two decoded quads into stride-WS scratch.
template <uint WS, typename E>
static inline void tm_tx_put_s(threadgroup E *d, vec<E, 4> wa, vec<E, 4> wb) {
    *(threadgroup vec<E, 2> *)(d) = wa.xy;
    *(threadgroup vec<E, 2> *)(d + 8u) = wa.zw;
    *(threadgroup vec<E, 2> *)(d + 8u * WS) = wb.xy;
    *(threadgroup vec<E, 2> *)(d + 8u * WS + 8u) = wb.zw;
}

// Stores two decoded quads into stride-72 scratch.
template <typename E>
static inline void tm_tx_put(threadgroup E *d, vec<E, 4> wa, vec<E, 4> wb) {
    tm_tx_put_s<TM_TX_WS>(d, wa, wb);
}

// Decodes one chunk of 16 columns into shared weights.
template <uint K2, uint BOOK, typename E>
static inline void tm_tx_decode(
    device const uint *tiles, uint c, uint cg, uint lane, threadgroup E *ws, uint wrt0,
    TmWordMap wm, uint sh, uint rsh, uint rsh3, threadgroup const ushort *lut = nullptr) {
    constexpr uint tw = tm_tile_words<K2, BOOK>();
    constexpr uint steps = TM_TX_KC / 16u;
    uint ra[steps], rb[steps];
    uint rc[K2 > 8u ? steps : 1u];
    #pragma unroll
    for (uint s = 0u; s < steps; s++) {
        uint at = ((c * steps + s) * 8u + cg) * tw;
        tm_fetch_tile<K2>(tiles, at, lane, wm, ra[s], rb[s], rc[K2 > 8u ? s : 0u]);
    }
    #pragma unroll
    for (uint s = 0u; s < steps; s++) {
        vec<E, 4> wa, wb;
        tm_decode_fetched<K2, BOOK>(ra[s], rb[s], rc[K2 > 8u ? s : 0u], wm, sh, rsh, rsh3, wa, wb, lut);
        tm_tx_put(ws + s * 16u + wrt0, wa, wb);
    }
}

// Writes `vals` in `OUT_ROWS`-row slices, scaled and rotated.
template <bool PICKED, uint OUT_ROWS, typename A, typename V>
static inline void tm_tx_store_ex(
    thread A &acc, thread V &vals, float scale, device const float *sv, ulong sv_off,
    device const float *extra, device float *out, uint n, uint post, float cap, uint turned,
    uint ob, uint r0, uint nr, uint tid, uint col_off, threadgroup float *os,
    threadgroup const uint *row_ids, uint m = 0u, uint ks = 1u, uint p = 0u) {
    uint simd = tid >> 5u, lane = tid & 31u;
    uint base = (ob << 7u) + (lane << 2u);
    bool turn_out = PICKED || ((turned & 2u) != 0u);
    uint sv_mode = PICKED ? ((turned >> 3u) & 3u) : 0u;
    float4 sv_sc = (PICKED || ((turned & 4u) != 0u))
        ? tm_load_scale4(sv, sv_off + base, sv_mode)
        : float4(1.0f);
    for (uint r_off = 0u; r_off < nr; r_off += OUT_ROWS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto at = acc.get_multidimensional_index(i);
                uint col = col_off + uint(at[0]), row = uint(at[1]);
                if (row >= r_off && row < r_off + OUT_ROWS) {
                    os[(row - r_off) * 128u + col] = vals[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r_end = min(OUT_ROWS, nr - r_off);
        for (uint r = simd; r < r_end; r += 8u) {
            uint rr_idx = PICKED ? row_ids[r_off + r] : (r0 + r_off + r);
            ulong off = (!PICKED && ks > 1u)
                ? ((ulong(ob) * ks + p) * m + ulong(rr_idx)) * 128ull + (lane << 2u)
                : ulong(rr_idx) * n + base;
            float4 y = tm_get4(os + r * 128u + (lane << 2u)) * scale;
            if (turn_out) y = tm_turn_out(y, sv_sc, lane);
            if constexpr (PICKED) y = tm_pick_post_cap(y, post, cap, extra, base, off);
            *(device float4 *)(out + off) = y;
        }
    }
}

// Writes `vals` in 32-row slices, scaled and rotated.
template <bool PICKED, typename A, typename V>
static inline void tm_tx_store(
    thread A &acc, thread V &vals, float scale, device const float *sv, ulong sv_off,
    device const float *extra, device float *out, uint n, uint post, float cap, uint turned,
    uint ob, uint r0, uint nr, uint tid, threadgroup float *os, threadgroup const uint *row_ids,
    uint m = 0u, uint ks = 1u, uint p = 0u) {
    tm_tx_store_ex<PICKED, TM_TX_OUT_ROWS>(
        acc, vals, scale, sv, sv_off, extra, out, n, post, cap, turned,
        ob, r0, nr, tid, 0u, os, row_ids, m, ks, p);
}

// Eight groups decode 16 columns each, then one matmul2d.
template <uint K2, uint BOOK, bool PICKED, uint BM = TM_TX_ROWS>
static inline void tm_tx_body(
    device const half *xt, TmWalk walk, device const float *sv, ulong sv_off,
    device const float *extra, device float *out, uint n, uint k, uint post, float cap, uint turned,
    uint ob, uint r0, uint nr, uint tid, threadgroup half *ws, threadgroup float *os,
    threadgroup const uint *row_ids, threadgroup const ushort *lut = nullptr,
    uint m = 0u, uint ks = 1u, uint p = 0u) {
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint wrt0 = (simd * 16u + cc) * TM_TX_WS + (rr << 1u);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;

    constexpr auto desc = matmul2d_descriptor(
        BM, 128, TM_TX_KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<TmTxDev, TmTxGroup, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    TmTxGroup tb(ws, dextents<int32_t, 2>(TM_TX_KC, 128), array<int32_t, 2>({1, int(TM_TX_WS)}));
    device const uchar *gb = walk.at;
    for (uint b = 0u; b < walk.blocks; b++) {
        for (uint c = 0u; c < 128u / TM_TX_KC; c++) {
            tm_tx_decode<K2, BOOK, half>(
                (device const uint *)gb, c, simd, lane, ws, wrt0, wm, sh, rsh, rsh3, lut);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            TmTxDev ta((device half *)(xt + ((walk.first + b) << 7u) + c * TM_TX_KC),
                       dextents<int32_t, 2>(TM_TX_KC, BM), array<int32_t, 2>({1, int(k)}));
            op.run(ta, tb, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        gb += walk.stride;
    }

    tm_tx_store<PICKED>(acc, acc, tm_book_scale<BOOK>(), sv, sv_off, extra, out, n, post, cap,
        turned, ob, r0, nr, tid, os, row_ids, m, ks, p);
}

#define TM_PICKTX_CALL(K2, BOOK, BM, H, LUT)                                                     \
    tm_tx_body<K2, BOOK, true, H>(                                                               \
        xh + ulong(t) * uint(BM) * k, tm_picked_walk<K2, BOOK>(w, mat, n, k, ob),                \
        sv, ulong(e) * n, extra, out, n, k, post, cap, turned, ob, 0u, nr, tid,                  \
        scratch.ws, scratch.os, row_ids, LUT)

#define TM_PICKTX_KERNEL(NAME, BOOK, BM, BODY)                                                   \
    kernel void NAME(TM_PICKED_PF_ARGS, device const half *xh [[buffer(18)]]) {                  \
        (void)x; (void)su; (void)repeat; (void)book;                                             \
        threadgroup union {                                                                      \
            half ws[128u * TM_TX_WS];                                                            \
            float os[TM_TX_OUT_ROWS * 128u];                                                     \
        } scratch;                                                                               \
        threadgroup ushort mul1_lut[tm_uses_lut(BOOK) ? 1024u : 1u];                             \
        TM_PICK_TILE_START(BM)                                                                   \
        if constexpr (tm_uses_lut(BOOK)) {                                                       \
            tm_load_mul1_lut(mul1_lut, tid);                                                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        }                                                                                        \
        threadgroup const ushort *lut_p = tm_uses_lut(BOOK) ? mul1_lut : nullptr;                \
        BODY                                                                                     \
    }

#define TM_PICKTX_LADDER(CALL, A, B, BM, LUT)                                                    \
    if constexpr ((BM) >= 64u) {                                                                 \
        if (nr > 48u) { CALL(A, B, BM, 64u, LUT); }                                              \
        else if (nr > 32u) { CALL(A, B, BM, 48u, LUT); }                                         \
        else if (nr > 16u) { CALL(A, B, BM, 32u, LUT); }                                         \
        else { CALL(A, B, BM, 16u, LUT); }                                                       \
    } else if constexpr ((BM) >= 32u) {                                                          \
        if (nr > 16u) { CALL(A, B, BM, 32u, LUT); }                                              \
        else { CALL(A, B, BM, 16u, LUT); }                                                       \
    } else {                                                                                     \
        CALL(A, B, BM, 16u, LUT);                                                                \
    }

#define TM_PICKTX_DYN_CALL(BOOK, ek, BM, H, LUT)                                                 \
    TM_DISPATCH_K2(BOOK, ek, TM_PICKTX_CALL, BM, H, LUT)

#define TM_PICKTX_FIXED_BODY(K2, BOOK, BM, LUT)                                                  \
    TM_PICKTX_LADDER(TM_PICKTX_CALL, K2, BOOK, BM, LUT)

#define TM_PICKTX_FIXED(NAME, K2, BOOK, BM)                                                      \
    TM_PICKTX_KERNEL(NAME, BOOK, BM, TM_PICKTX_FIXED_BODY(K2, BOOK, BM, lut_p))

TM_PICKTX_FIXED(tm_picktx_mul1_k2_t, 4u, TM_BOOK_MUL1, 64u)
TM_PICKTX_FIXED(tm_picktx_mul1_k3_t, 6u, TM_BOOK_MUL1, 64u)
TM_PICKTX_FIXED(tm_picktx_mul1_k4_t, 8u, TM_BOOK_MUL1, 64u)

#define TM_DENSETX_CALL(K2, BOOK, BM)                                                            \
    tm_tx_body<K2, BOOK, false, BM>(                                                             \
        (device const half *)x + ulong(r0) * k, tm_walk<K2, BOOK>(w, n, k, ks, ob, p), svh, 0ull, \
        nullptr, out, n, k, 0u, 0.0f, turned, ob, r0, min(uint(BM), m - r0), tid,                \
        scratch.ws, scratch.os, nullptr, nullptr, m, ks, p)

// Pipelined sub-16KB static-extents single-simdgroup matmul2d K-loop (1x8).
constant constexpr uint TM_TX32_KC = 32u;
constant constexpr uint TM_TX32_WS = 40u;

template <uint K2, uint BOOK, uint KC, uint WS, uint BM, bool DBUF, typename E, typename AccT>
static inline auto tm_tx_fast_accum_pipe(
    device const E *xrow, uint x_first, TmWalk walk, uint k, uint tid, threadgroup E *ws) {
    constexpr uint BN_SG = 16u;
    constexpr uint CHUNKS = 128u / KC;
    constexpr uint LOG_CH = (CHUNKS == 8u) ? 3u : ((CHUNKS == 4u) ? 2u : 1u);
    constexpr uint STEPS = KC / 16u;
    constexpr uint tw = tm_tile_words<K2, BOOK>();
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;
    uint col_off = simd * BN_SG;
    uint wrt0 = cc * WS + (rr << 1u);
    using StatDev = tensor<device E, extents<int32_t, int(KC), int(BM)>, tensor_inline>;
    using StatGrp = tensor<threadgroup E, extents<int32_t, int(KC), int(BN_SG)>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN_SG, KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<StatDev, StatGrp, AccT>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = AccT(0);
    uint total = walk.blocks * CHUNKS;
    if (total == 0u) return acc;

    uint ra[STEPS], rb[STEPS];
    uint rc[K2 > 8u ? STEPS : 1u];
    device const uint *tp0 = (device const uint *)walk.at;
    #pragma unroll
    for (uint s = 0u; s < STEPS; ++s) {
        tm_fetch_tile<K2>(tp0, (s * 8u + simd) * tw, lane, wm, ra[s], rb[s], rc[K2 > 8u ? s : 0u]);
    }

    for (uint idx = 0u; idx < total; ++idx) {
        uint b = idx >> LOG_CH;
        uint c = idx & (CHUNKS - 1u);
        uint buf_i = DBUF ? (idx & 1u) : 0u;
        threadgroup E *cur_ws = ws + (DBUF ? (buf_i * 128u * WS) : 0u);
        threadgroup E *dst = cur_ws + col_off * WS;
        #pragma unroll
        for (uint s = 0u; s < STEPS; ++s) {
            vec<E, 4> wa, wb;
            tm_decode_fetched<K2, BOOK>(
                ra[s], rb[s], rc[K2 > 8u ? s : 0u], wm, sh, rsh, rsh3, wa, wb);
            tm_tx_put_s<WS>(dst + s * 16u + wrt0, wa, wb);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (idx + 1u < total) {
            uint nb = (idx + 1u) >> LOG_CH;
            uint nc = (idx + 1u) & (CHUNKS - 1u);
            device const uint *tp = (device const uint *)(walk.at + ulong(nb) * walk.stride);
            #pragma unroll
            for (uint s = 0u; s < STEPS; ++s) {
                uint at0 = ((nc * STEPS + s) * 8u + simd) * tw;
                tm_fetch_tile<K2>(tp, at0, lane, wm, ra[s], rb[s], rc[K2 > 8u ? s : 0u]);
            }
        }

        StatGrp tb(dst, extents<int32_t, int(KC), int(BN_SG)>(),
                   array<int32_t, 2>({1, int(WS)}));
        StatDev ta((device E *)(xrow + ((x_first + b) << 7u) + c * KC),
                   extents<int32_t, int(KC), int(BM)>(),
                   array<int32_t, 2>({1, int(k)}));
        op.run(ta, tb, acc);
        if constexpr (!DBUF) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    return acc;
}

template <uint K2, uint BOOK, uint BM>
static inline void tm_tx_dense_pipe(
    device const half *xt, TmWalk walk, device const float *sv, device float *out,
    uint n, uint k, uint turned, uint ob, uint r0, uint nr, uint tid,
    threadgroup half *ws, threadgroup float *os, uint m, uint ks, uint p) {
    uint simd = tid >> 5u;
    auto acc = tm_tx_fast_accum_pipe<K2, BOOK, TM_TX32_KC, TM_TX32_WS, BM, false, half, float>(
        xt, walk.first, walk, k, tid, ws);
    tm_tx_store_ex<false, 16u>(
        acc, acc, tm_book_scale<BOOK>(), sv, 0ull, nullptr, out, n, 0u, 0.0f,
        turned, ob, r0, nr, tid, simd * 16u, os, nullptr, m, ks, p);
}

#define TM_DENSETX_PIPE_CALL(K2, BOOK, BM)                                                       \
    tm_tx_dense_pipe<K2, BOOK, BM>(                                                              \
        (device const half *)x + ulong(r0) * k, tm_walk<K2, BOOK>(w, n, k, ks, ob, p),           \
        svh, out, n, k, turned, ob, r0, min(uint(BM), m - r0), tid,                              \
        scratch.ws, scratch.os, m, ks, p)

#define TM_DENSETX_ONE(NAME, BOOK, BM)                                                           \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)suh; (void)book; (void)bias;                                                       \
        uint nblk = n >> 7u, ob = tg.x % nblk, p = tg.x / nblk, r0 = tg.y * uint(BM);            \
        if (ob >= nblk || p >= ks || r0 >= m) return;                                            \
        threadgroup union { half ws[128u * TM_TX_WS]; float os[TM_TX_OUT_ROWS * 128u]; } scratch;\
        TM_DISPATCH_K2(BOOK, bits, TM_DENSETX_CALL, BM)                                          \
    }

#define TM_DENSETX_SET(TAG, BOOK)                                                                \
    TM_DENSETX_ONE(tm_densetx16_##TAG, BOOK, 16u)                                                \
    TM_DENSETX_ONE(tm_densetx32_##TAG, BOOK, 32u)                                                \
    TM_DENSETX_ONE(tm_densetx_##TAG, BOOK, 64u)

TM_EACH_BOOK(TM_DENSETX_SET)
TM_DENSETX_SET(mul1f16, TM_BOOK_MUL1_F16)

#define TM_DENSETX_PIPE(NAME, K2, BOOK, BM)                                                      \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)suh; (void)book; (void)bias; (void)bits;                                           \
        uint nblk = n >> 7u, ob = tg.x % nblk, p = tg.x / nblk, r0 = tg.y * uint(BM);            \
        if (ob >= nblk || p >= ks || r0 >= m) return;                                            \
        threadgroup union { half ws[128u * TM_TX32_WS]; float os[16u * 128u]; } scratch;         \
        TM_DENSETX_PIPE_CALL(K2, BOOK, BM);                                                      \
    }

#define TM_DENSETX_PIPE_SET(TAG, KN, K2, BOOK)                                                   \
    TM_DENSETX_PIPE(tm_densetx16_##TAG##_##KN, K2, BOOK, 16u)                                    \
    TM_DENSETX_PIPE(tm_densetx32_##TAG##_##KN, K2, BOOK, 32u)                                    \
    TM_DENSETX_PIPE(tm_densetx_##TAG##_##KN, K2, BOOK, 64u)                                      \
    TM_DENSETX_PIPE(tm_densetx128_##TAG##_##KN, K2, BOOK, 128u)

TM_DENSETX_PIPE_SET(mul1f16, k5, 10u, TM_BOOK_MUL1_F16)
TM_DENSETX_PIPE_SET(mul1f16, k6, 12u, TM_BOOK_MUL1_F16)
TM_DENSETX_PIPE_SET(pmcgx, k4, 8u, TM_BOOK_PMCGX)
TM_DENSETX_PIPE_SET(pmul1xf16, k2, 4u, TM_BOOK_PMUL1X_F16)
TM_DENSETX_PIPE_SET(pmul1xf16, k2p5, 5u, TM_BOOK_PMUL1X_F16)
TM_DENSETX_PIPE_SET(pmul1xf16, k3, 6u, TM_BOOK_PMUL1X_F16)
TM_DENSETX_PIPE_SET(pmul1xf16, k4, 8u, TM_BOOK_PMUL1X_F16)
TM_DENSETX_PIPE_SET(pmul1xf16, k4p5, 9u, TM_BOOK_PMUL1X_F16)

template <uint K2, uint BOOK, uint BM>
static inline void tm_tx_pick_pipe(
    device const half *xt, TmWalk walk, device const float *sv, ulong sv_off,
    device const float *extra, device float *out, uint n, uint k, uint post, float cap,
    uint turned, uint ob, uint nr, uint tid, threadgroup half *ws, threadgroup float *os,
    threadgroup const uint *row_ids) {
    uint simd = tid >> 5u;
    auto acc = tm_tx_fast_accum_pipe<K2, BOOK, TM_TX32_KC, TM_TX32_WS, BM, false, half, float>(
        xt, 0u, walk, k, tid, ws);
    tm_tx_store_ex<true, 16u>(
        acc, acc, tm_book_scale<BOOK>(), sv, sv_off, extra, out, n, post, cap,
        turned, ob, 0u, nr, tid, simd * 16u, os, row_ids);
}

#define TM_PICKTX_BODY(BOOK, BM, LUT)                                                            \
    TM_PICKTX_LADDER(TM_PICKTX_DYN_CALL, BOOK, ek, BM, LUT)

#define TM_PICKTX_ONE(NAME, BOOK, BM)                                                            \
    TM_PICKTX_KERNEL(NAME, BOOK, BM, TM_PICKTX_BODY(BOOK, BM, lut_p))

#define TM_PICKTX_SET(TAG, BOOK)                                                                 \
    TM_PICKTX_ONE(tm_picktx16_##TAG##_t, BOOK, 16u)                                              \
    TM_PICKTX_ONE(tm_picktx32_##TAG##_t, BOOK, 32u)                                              \
    TM_PICKTX_ONE(tm_picktx_##TAG##_t, BOOK, 64u)

TM_EACH_PICKED_BOOK(TM_PICKTX_SET)

#define TM_PICKTX_PIPE_CALL(K2, BOOK, BM, H, UNUSED)                                             \
    tm_tx_pick_pipe<K2, BOOK, H>(                                                                \
        xh + ulong(t) * uint(BM) * k, tm_picked_walk<K2, BOOK>(w, mat, n, k, ob),                \
        sv, ulong(e) * n, extra, out, n, k, post, cap, turned, ob, nr, tid,                      \
        scratch.ws, scratch.os, row_ids)

#define TM_PICKTX_PIPE(NAME, K2, BOOK, BM)                                                       \
    kernel void NAME(TM_PICKED_PF_ARGS, device const half *xh [[buffer(18)]]) {                  \
        (void)x; (void)su; (void)repeat; (void)book;                                             \
        threadgroup union { half ws[128u * TM_TX32_WS]; float os[16u * 128u]; } scratch;         \
        TM_PICK_TILE_START(BM)                                                                   \
        TM_PICKTX_LADDER(TM_PICKTX_PIPE_CALL, K2, BOOK, BM, nullptr)                             \
    }

#define TM_PICKTX_PIPE_SET(TAG, KN, K2, BOOK)                                                    \
    TM_PICKTX_PIPE(tm_picktx16_##TAG##_##KN##_t, K2, BOOK, 16u)                                  \
    TM_PICKTX_PIPE(tm_picktx32_##TAG##_##KN##_t, K2, BOOK, 32u)                                  \
    TM_PICKTX_PIPE(tm_picktx_##TAG##_##KN##_t, K2, BOOK, 64u)

TM_PICKTX_PIPE_SET(pmul1xf16, k2, 4u, TM_BOOK_PMUL1X_F16)
TM_PICKTX_PIPE_SET(pmul1xf16, k2p5, 5u, TM_BOOK_PMUL1X_F16)
TM_PICKTX_PIPE_SET(pmul1xf16, k3, 6u, TM_BOOK_PMUL1X_F16)
TM_PICKTX_PIPE_SET(pmul1xf16, k4, 8u, TM_BOOK_PMUL1X_F16)
TM_PICKTX_PIPE_SET(mul1f16, k6, 12u, TM_BOOK_MUL1_F16)
TM_PICKTX_PIPE_SET(q7x, k1, 4u, TM_BOOK_Q7X)
TM_PICKTX_PIPE_SET(q7x, k1p25, 5u, TM_BOOK_Q7X)
