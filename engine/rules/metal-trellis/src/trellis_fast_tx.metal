// Sub-16KB static-extents dense tensor-op kernels.

constant constexpr uint TM_TX32_KC = 32u;
constant constexpr uint TM_TX32_WS = 40u;

template <bool B, typename T, typename F> struct TmCond { using type = T; };
template <typename T, typename F> struct TmCond<false, T, F> { using type = F; };

template <uint K2, uint BOOK, uint KC, uint WS, uint BM, uint MODE, typename E, typename AccT>
static inline auto tm_tx_fast_accum(
    device const E *xrow, uint x_first, TmWalk walk, uint k, uint tid, threadgroup E *ws) {
    constexpr uint M_SG = (MODE == 3u) ? (BM >> 1u) : BM;
    constexpr uint BN_SG = (MODE == 4u) ? 128u : ((MODE == 2u) ? 16u : 32u);
    constexpr bool TWO_T = (MODE == 1u || MODE == 4u);
    constexpr bool SG_BAR = (MODE == 1u || MODE == 2u);
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;
    uint row_off = (MODE == 3u) ? ((simd >> 2u) * M_SG) : 0u;
    uint col_off = (MODE == 4u) ? 0u : ((MODE == 3u) ? ((simd & 3u) * 32u) : (simd * BN_SG));
    threadgroup E *dst = SG_BAR ? (ws + col_off * WS) : ws;
    uint dec_col = SG_BAR ? 0u : (TWO_T ? (simd * 32u) : (simd * 16u));
    uint wrt0 = (dec_col + cc) * WS + (rr << 1u);
    uint wrt1 = (dec_col + 16u + cc) * WS + (rr << 1u);
    using StatDev = tensor<device E, extents<int32_t, int(KC), int(M_SG)>, tensor_inline>;
    using StatGrp = tensor<threadgroup E, extents<int32_t, int(KC), int(BN_SG)>, tensor_inline>;
    using Exec = typename TmCond<MODE == 4u, execution_simdgroups<4>, execution_simdgroup>::type;
    constexpr auto desc = matmul2d_descriptor(
        M_SG, BN_SG, KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, Exec> op;
    auto acc = op.template get_destination_cooperative_tensor<StatDev, StatGrp, AccT>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = AccT(0);
    StatGrp tb(ws + col_off * WS, extents<int32_t, int(KC), int(BN_SG)>(),
               array<int32_t, 2>({1, int(WS)}));
    device const E *xsub = xrow + ulong(row_off) * k;
    device const uchar *gb = walk.at;
    for (uint b = 0u; b < walk.blocks; b++) {
        #pragma unroll
        for (uint c = 0u; c < 128u / KC; c++) {
            if constexpr (!SG_BAR) {
                if (b > 0u || c > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            tm_tx_decode_ex<K2, BOOK, KC, WS, E>(
                (device const uint *)gb, c, TWO_T ? (simd * 2u) : simd, lane, dst, wrt0, wm, sh, rsh, rsh3);
            if constexpr (TWO_T) {
                tm_tx_decode_ex<K2, BOOK, KC, WS, E>(
                    (device const uint *)gb, c, simd * 2u + 1u, lane, dst, wrt1, wm, sh, rsh, rsh3);
            }
            if constexpr (SG_BAR) simdgroup_barrier(mem_flags::mem_threadgroup);
            else threadgroup_barrier(mem_flags::mem_threadgroup);
            StatDev ta((device E *)(xsub + ((x_first + b) << 7u) + c * KC),
                       extents<int32_t, int(KC), int(M_SG)>(),
                       array<int32_t, 2>({1, int(k)}));
            op.run(ta, tb, acc);
            if constexpr (SG_BAR) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        gb += walk.stride;
    }
    return acc;
}

// Pipelined sub-16KB static-extents matmul2d K-loop (single-simdgroup).
template <uint K2, uint BOOK, uint KC, uint WS, uint BM, bool DBUF, typename E, typename AccT, bool TWO_T = false>
static inline auto tm_tx_fast_accum_pipe(
    device const E *xrow, uint x_first, TmWalk walk, uint k, uint tid, threadgroup E *ws) {
    constexpr uint BN_SG = TWO_T ? 32u : 16u;
    constexpr uint CHUNKS = 128u / KC;
    constexpr uint LOG_CH = (CHUNKS == 8u) ? 3u : ((CHUNKS == 4u) ? 2u : 1u);
    constexpr uint STEPS = KC / 16u;
    constexpr uint NT = TWO_T ? (2u * STEPS) : STEPS;
    constexpr uint tw = tm_tile_words<K2, BOOK>();
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;
    uint col_off = simd * BN_SG;
    uint cg0 = TWO_T ? (simd * 2u) : simd;
    uint wrt0 = cc * WS + (rr << 1u);
    uint wrt1 = (16u + cc) * WS + (rr << 1u);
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

    uint ra[NT], rb[NT];
    uint rc[K2 > 8u ? NT : 1u];
    device const uint *tp0 = (device const uint *)walk.at;
    #pragma unroll
    for (uint s = 0u; s < STEPS; ++s) {
        tm_fetch_tile<K2>(tp0, (s * 8u + cg0) * tw, lane, wm, ra[s], rb[s], rc[K2 > 8u ? s : 0u]);
        if constexpr (TWO_T) {
            tm_fetch_tile<K2>(
                tp0, (s * 8u + cg0 + 1u) * tw, lane, wm,
                ra[STEPS + s], rb[STEPS + s], rc[K2 > 8u ? (STEPS + s) : 0u]);
        }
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
            if constexpr (TWO_T) {
                tm_decode_fetched<K2, BOOK>(
                    ra[STEPS + s], rb[STEPS + s], rc[K2 > 8u ? (STEPS + s) : 0u],
                    wm, sh, rsh, rsh3, wa, wb);
                tm_tx_put_s<WS>(dst + s * 16u + wrt1, wa, wb);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (idx + 1u < total) {
            uint nb = (idx + 1u) >> LOG_CH;
            uint nc = (idx + 1u) & (CHUNKS - 1u);
            device const uint *tp = (device const uint *)(walk.at + ulong(nb) * walk.stride);
            #pragma unroll
            for (uint s = 0u; s < STEPS; ++s) {
                uint at0 = ((nc * STEPS + s) * 8u + cg0) * tw;
                tm_fetch_tile<K2>(tp, at0, lane, wm, ra[s], rb[s], rc[K2 > 8u ? s : 0u]);
                if constexpr (TWO_T) {
                    uint at1 = ((nc * STEPS + s) * 8u + cg0 + 1u) * tw;
                    tm_fetch_tile<K2>(
                        tp, at1, lane, wm,
                        ra[STEPS + s], rb[STEPS + s], rc[K2 > 8u ? (STEPS + s) : 0u]);
                }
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

template <uint K2, uint BOOK, uint BM, uint MODE>
static inline void tm_tx_dense_fast(
    device const half *xt, TmWalk walk, device const float *sv, device float *out,
    uint n, uint k, uint turned, uint ob, uint r0, uint nr, uint tid,
    threadgroup half *ws, threadgroup float *os, uint m, uint ks, uint p) {
    if constexpr (MODE == 3u && BM < 32u) {
        tm_tx_dense_fast<K2, BOOK, BM, 2u>(
            xt, walk, sv, out, n, k, turned, ob, r0, nr, tid, ws, os, m, ks, p);
        return;
    } else if constexpr (MODE >= 4u) {
        constexpr bool TWO_T = (MODE == 4u || MODE == 5u);
        constexpr bool DBUF = (MODE == 5u || MODE == 6u);
        constexpr uint KC = (MODE == 6u) ? 16u : TM_TX32_KC;
        constexpr uint WS = (MODE == 6u) ? 24u : ((MODE == 5u) ? 32u : TM_TX32_WS);
        constexpr uint NSG = TWO_T ? 4u : 8u;
        uint simd = tid >> 5u;
        uint col_off = simd * (TWO_T ? 32u : 16u);
        auto acc = tm_tx_fast_accum_pipe<K2, BOOK, KC, WS, BM, DBUF, half, float, TWO_T>(
            xt, walk.first, walk, k, tid, ws);
        tm_tx_store_ex<false, 16u, NSG>(
            acc, acc, tm_book_scale<BOOK>(), sv, 0ull, nullptr, out, n, 0u, 0.0f,
            turned, ob, r0, nr, tid, 0u, col_off, os, nullptr, m, ks, p);
    } else {
        constexpr uint NSG = (MODE == 1u || MODE == 4u) ? 4u : 8u;
        uint simd = tid >> 5u;
        uint row_off = (MODE == 3u) ? ((simd >> 2u) * (BM >> 1u)) : 0u;
        uint col_off = (MODE == 4u) ? 0u : ((MODE == 3u) ? ((simd & 3u) * 32u) : (simd * ((MODE == 1u) ? 32u : 16u)));
        auto acc = tm_tx_fast_accum<K2, BOOK, TM_TX32_KC, TM_TX32_WS, BM, MODE, half, float>(
            xt, walk.first, walk, k, tid, ws);
        tm_tx_store_ex<false, 16u, NSG>(
            acc, acc, tm_book_scale<BOOK>(), sv, 0ull, nullptr, out, n, 0u, 0.0f,
            turned, ob, r0, nr, tid, row_off, col_off, os, nullptr, m, ks, p);
    }
}

#define TM_DENSETX_FAST_WS(NAME, K2, BOOK, BM, MODE, WS_ELEMS)                                   \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)suh; (void)book; (void)bias; (void)bits;                                           \
        uint nblk = n >> 7u, ob = tg.x % nblk, p = tg.x / nblk, r0 = tg.y * uint(BM);            \
        if (ob >= nblk || p >= ks || r0 >= m) return;                                            \
        threadgroup union { half ws[WS_ELEMS]; float os[16u * 128u]; } scratch;                  \
        tm_tx_dense_fast<K2, BOOK, BM, MODE>(                                                    \
            (device const half *)x + ulong(r0) * k, tm_walk<K2, BOOK>(w, n, k, ks, ob, p),       \
            svh, out, n, k, turned, ob, r0, min(uint(BM), m - r0), tid,                          \
            scratch.ws, scratch.os, m, ks, p);                                                   \
    }

#define TM_DENSETX_FAST_MODE(TAG, KN, K2, BOOK, MTAG, MODE, WS_ELEMS)                            \
    TM_DENSETX_FAST_WS(tm_densetx16_##MTAG##_##TAG##_##KN, K2, BOOK, 16u, MODE, WS_ELEMS)        \
    TM_DENSETX_FAST_WS(tm_densetx32_##MTAG##_##TAG##_##KN, K2, BOOK, 32u, MODE, WS_ELEMS)        \
    TM_DENSETX_FAST_WS(tm_densetx_##MTAG##_##TAG##_##KN, K2, BOOK, 64u, MODE, WS_ELEMS)

#define TM_DENSETX_FAST_SET(TAG, KN, K2, BOOK)                                                   \
    TM_DENSETX_FAST_MODE(TAG, KN, K2, BOOK, m1, 1u, 128u * TM_TX32_WS)                           \
    TM_DENSETX_FAST_MODE(TAG, KN, K2, BOOK, m2, 2u, 128u * TM_TX32_WS)                           \
    TM_DENSETX_FAST_MODE(TAG, KN, K2, BOOK, m3, 3u, 128u * TM_TX32_WS)                           \
    TM_DENSETX_FAST_MODE(TAG, KN, K2, BOOK, m4, 4u, 128u * TM_TX32_WS)                           \
    TM_DENSETX_FAST_MODE(TAG, KN, K2, BOOK, m5, 5u, 2u * 128u * 32u)                             \
    TM_DENSETX_FAST_MODE(TAG, KN, K2, BOOK, m6, 6u, 2u * 128u * 24u)

TM_DENSETX_FAST_SET(mul1f16, k6, 12u, TM_BOOK_MUL1_F16)

// Pipelined sub-16KB 1x8 single-simdgroup dense tensor-op prefill.
template <uint K2, uint BOOK, uint BM>
static inline void tm_tx_dense_pipe(
    device const half *xt, TmWalk walk, device const float *sv, device float *out,
    uint n, uint k, uint turned, uint ob, uint r0, uint nr, uint tid,
    threadgroup half *ws, threadgroup float *os, uint m, uint ks, uint p) {
    uint simd = tid >> 5u;
    auto acc = tm_tx_fast_accum_pipe<K2, BOOK, TM_TX32_KC, TM_TX32_WS, BM, false, half, float>(
        xt, walk.first, walk, k, tid, ws);
    tm_tx_store_ex<false, 16u, 8u>(
        acc, acc, tm_book_scale<BOOK>(), sv, 0ull, nullptr, out, n, 0u, 0.0f,
        turned, ob, r0, nr, tid, 0u, simd * 16u, os, nullptr, m, ks, p);
}

#define TM_DENSETX_PIPE(NAME, K2, BOOK, BM)                                                      \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)suh; (void)book; (void)bias; (void)bits;                                           \
        uint nblk = n >> 7u, ob = tg.x % nblk, p = tg.x / nblk, r0 = tg.y * uint(BM);            \
        if (ob >= nblk || p >= ks || r0 >= m) return;                                            \
        threadgroup union { half ws[128u * TM_TX32_WS]; float os[16u * 128u]; } scratch;         \
        tm_tx_dense_pipe<K2, BOOK, BM>(                                                          \
            (device const half *)x + ulong(r0) * k, tm_walk<K2, BOOK>(w, n, k, ks, ob, p),       \
            svh, out, n, k, turned, ob, r0, min(uint(BM), m - r0), tid,                          \
            scratch.ws, scratch.os, m, ks, p);                                                   \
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

// Pipelined sub-16KB 1x8 single-simdgroup picked tensor-op prefill.
template <uint K2, uint BOOK, uint BM>
static inline void tm_tx_pick_pipe(
    device const half *xt, TmWalk walk, device const float *sv, ulong sv_off,
    device const float *extra, device float *out, uint n, uint k, uint post, float cap,
    uint turned, uint ob, uint nr, uint tid, threadgroup half *ws, threadgroup float *os,
    threadgroup const uint *row_ids) {
    uint simd = tid >> 5u;
    auto acc = tm_tx_fast_accum_pipe<K2, BOOK, TM_TX32_KC, TM_TX32_WS, BM, false, half, float>(
        xt, 0u, walk, k, tid, ws);
    tm_tx_store_ex<true, 16u, 8u>(
        acc, acc, tm_book_scale<BOOK>(), sv, sv_off, extra, out, n, post, cap,
        turned, ob, 0u, nr, tid, 0u, simd * 16u, os, row_ids);
}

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

// Decodes two k4 pmul1x-f16 tiles into stride-32 half scratch.
static inline void tm_k4_sg_dec2(
    uint raw0, uint raw1, TmWordMap wm, threadgroup half *dst, uint wrt0) {
    half4 wa, wb;
    tm_decode_tile<8u, TM_BOOK_PMUL1X_F16>(raw0, wm, wa, wb);
    tm_tx_put<half, 32u>(dst + wrt0, wa, wb);
    tm_decode_tile<8u, TM_BOOK_PMUL1X_F16>(raw1, wm, wa, wb);
    tm_tx_put<half, 32u>(dst + 16u + wrt0, wa, wb);
}

// Emits split-K partials or rotated full output from scratch.
template <uint H, bool SPLIT, typename Acc>
static inline void tm_densetx_sg_emit(
    thread Acc &acc, device const float *svh, device float *out, uint m, uint n, uint turned,
    uint ob, uint p, uint ks, uint r0, uint nr, uint r_base, uint simd, uint lane,
    threadgroup float *os) {
    using TgF = tensor<threadgroup float, extents<int32_t, 16, int32_t(H)>, tensor_inline>;
    constexpr int32_t STRIDE = SPLIT ? 16 : 128;
    threadgroup float *dst = SPLIT ? (os + simd * (32u * 16u)) : (os + simd * 16u);
    if constexpr (SPLIT) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    TgF to(dst, extents<int32_t, 16, int32_t(H)>(), array<int32_t, 2>({1, STRIDE}));
    acc.store(to);
    if constexpr (SPLIT) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    float bscale = tm_book_scale<TM_BOOK_PMUL1X_F16>();
    if constexpr (SPLIT) {
        uint lr = lane >> 2u, lc4 = (lane & 3u) << 2u;
        device float *pbase =
            out + (ulong(ob) * ks + p) * ulong(m) * 128ull + (simd << 4u) + lc4;
        #pragma unroll
        for (uint r = 0u; r < H; r += 8u) {
            uint row = r + lr;
            if (r_base + row < nr) {
                float4 y = *(threadgroup const float4 *)(dst + row * 16u + lc4) * bscale;
                *(device float4 *)(pbase + ulong(r0 + r_base + row) * 128ull) = y;
            }
        }
    } else {
        uint base = (ob << 7u) + (lane << 2u);
        bool turn_out = (turned & 2u) != 0u, scale_out = (turned & 4u) != 0u;
        float4 sc = scale_out ? *(device const float4 *)(svh + base) : float4(1.0f);
        #pragma unroll
        for (uint ri = 0u; ri < H / 8u; ri++) {
            uint row = simd + ri * 8u;
            if (r_base + row < nr) {
                float4 y =
                    float4(*(threadgroup const packed_float4 *)(os + row * 128u + (lane << 2u)))
                    * bscale;
                if (turn_out) y = tm_turn_out(y, sc, lane);
                *(device float4 *)(out + ulong(r0 + r_base + row) * n + base) = y;
            }
        }
    }
}

// Runs one k4 chunk across one or two row halves.
template <uint H1, uint H2, typename Tb, typename Op1, typename Acc1, typename Op2, typename Acc2>
static inline void tm_k4_sg_run_chunk(
    device const half *xp, uint k, thread Tb &tb,
    thread Op1 &op1, thread Acc1 &acc1, thread Op2 &op2, thread Acc2 &acc2) {
    using Ta1 = tensor<device half, extents<int32_t, 32, int32_t(H1)>, tensor_inline>;
    Ta1 ta1((device half *)(xp), extents<int32_t, 32, int32_t(H1)>(), array<int32_t, 2>({1, int(k)}));
    op1.run(ta1, tb, acc1);
    if constexpr (H2 > 0u) {
        using Ta2 = tensor<device half, extents<int32_t, 32, int32_t(H2)>, tensor_inline>;
        Ta2 ta2((device half *)(xp + 32ull * k), extents<int32_t, 32, int32_t(H2)>(),
                array<int32_t, 2>({1, int(k)}));
        op2.run(ta2, tb, acc2);
    }
}

// Double-buffered 16KB single-simdgroup k4 K-loop with 4-tile prefetch.
template <uint H1, uint H2, typename Op1, typename Acc1, typename Op2, typename Acc2>
static inline void tm_k4_sg_loop(
    device const half *xt, TmWalk walk, uint k, uint simd, uint lane,
    threadgroup half *ws, thread Op1 &op1, thread Acc1 &acc1, thread Op2 &op2, thread Acc2 &acc2) {
    if (walk.blocks == 0u) return;
    constexpr uint WS = 32u;
    using TbS = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    TmWordMap wm = tm_word_map<8u, TM_BOOK_PMUL1X_F16>(lane);
    uint wrt0 = (lane >> 2u) * WS + ((lane & 3u) << 1u);
    // Per-simdgroup 2 KB scratch avoids cross-warp split-K barriers.
    threadgroup half *ws0 = ws + simd * (2u * 16u * WS);
    threadgroup half *ws1 = ws0 + (16u * WS);
    auto tb_e = extents<int32_t, 32, 16>();
    TbS tb0(ws0, tb_e, array<int32_t, 2>({1, int(WS)}));
    TbS tb1(ws1, tb_e, array<int32_t, 2>({1, int(WS)}));
    device const uint *tp = (device const uint *)walk.at + simd * 32u + lane;
    ulong wstride = walk.stride >> 2u;
    device const half *xp = xt + (ulong(walk.first) << 7u);
    uint r0w = tp[0u], r1w = tp[256u], r2w = tp[512u], r3w = tp[768u];
    tm_k4_sg_dec2(r0w, r1w, wm, ws0, wrt0);
    r0w = tp[1024u]; r1w = tp[1280u];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0u; b < walk.blocks; b++) {
        bool has_nxt = (b + 1u) < walk.blocks;
        tm_k4_sg_run_chunk<H1, H2>(xp, k, tb0, op1, acc1, op2, acc2);
        tm_k4_sg_dec2(r2w, r3w, wm, ws1, wrt0);
        r2w = tp[1536u]; r3w = tp[1792u];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        tm_k4_sg_run_chunk<H1, H2>(xp + 32u, k, tb1, op1, acc1, op2, acc2);
        tm_k4_sg_dec2(r0w, r1w, wm, ws0, wrt0);
        if (has_nxt) { tp += wstride; r0w = tp[0u]; r1w = tp[256u]; }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        tm_k4_sg_run_chunk<H1, H2>(xp + 64u, k, tb0, op1, acc1, op2, acc2);
        tm_k4_sg_dec2(r2w, r3w, wm, ws1, wrt0);
        if (has_nxt) { r2w = tp[512u]; r3w = tp[768u]; }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        tm_k4_sg_run_chunk<H1, H2>(xp + 96u, k, tb1, op1, acc1, op2, acc2);
        if (has_nxt) {
            tm_k4_sg_dec2(r0w, r1w, wm, ws0, wrt0);
            r0w = tp[1024u]; r1w = tp[1280u];
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        xp += 128u;
    }
}

// Single-simdgroup double-buffered 16KB dense k4 matmul body.
template <uint BM, bool FORCE_SK = false>
static inline void tm_densetx_sg_k4_body(
    device const half *xt, device const uchar *w, device const float *svh,
    device float *out, uint m, uint n, uint k, uint ks, uint turned,
    uint ob, uint p, uint r0, uint nr, uint tid,
    threadgroup half *ws, threadgroup float *os) {
    constexpr uint H1 = (BM > 32u) ? 32u : BM;
    constexpr uint H2 = (BM > 32u) ? (BM - 32u) : 0u;
    using Ta1 = tensor<device half, extents<int32_t, 32, int32_t(H1)>, tensor_inline>;
    using TbS = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    uint simd = tid >> 5u, lane = tid & 31u;
    TmWalk walk = tm_walk<8u, TM_BOOK_PMUL1X_F16>(w, n, k, ks, ob, p);
    constexpr auto desc1 = matmul2d_descriptor(
        H1, 16, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc1, execution_simdgroup> op1;
    auto acc1 = op1.template get_destination_cooperative_tensor<Ta1, TbS, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc1.get_capacity(); ++i) {
        if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
    }
    if constexpr (H2 > 0u) {
        using Ta2 = tensor<device half, extents<int32_t, 32, int32_t(H2)>, tensor_inline>;
        constexpr auto desc2 = matmul2d_descriptor(
            H2, 16, 32, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc2, execution_simdgroup> op2;
        auto acc2 = op2.template get_destination_cooperative_tensor<Ta2, TbS, float>();
        #pragma unroll
        for (uint16_t i = 0; i < acc2.get_capacity(); ++i) {
            if (acc2.is_valid_element(i)) acc2[i] = 0.0f;
        }
        tm_k4_sg_loop<H1, H2>(xt, walk, k, simd, lane, ws, op1, acc1, op2, acc2);
        if (FORCE_SK || ks > 1u) {
            tm_densetx_sg_emit<H1, true>(
                acc1, svh, out, m, n, turned, ob, p, ks, r0, nr, 0u, simd, lane, os);
            if (nr > 32u) {
                tm_densetx_sg_emit<H2, true>(
                    acc2, svh, out, m, n, turned, ob, p, ks, r0, nr, 32u, simd, lane, os);
            }
        } else {
            tm_densetx_sg_emit<H1, false>(
                acc1, svh, out, m, n, turned, ob, p, ks, r0, nr, 0u, simd, lane, os);
            if (nr > 32u) {
                tm_densetx_sg_emit<H2, false>(
                    acc2, svh, out, m, n, turned, ob, p, ks, r0, nr, 32u, simd, lane, os);
            }
        }
    } else {
        tm_k4_sg_loop<H1, 0u>(xt, walk, k, simd, lane, ws, op1, acc1, op1, acc1);
        if (FORCE_SK || ks > 1u) {
            tm_densetx_sg_emit<H1, true>(
                acc1, svh, out, m, n, turned, ob, p, ks, r0, nr, 0u, simd, lane, os);
        } else {
            tm_densetx_sg_emit<H1, false>(
                acc1, svh, out, m, n, turned, ob, p, ks, r0, nr, 0u, simd, lane, os);
        }
    }
}

// Dispatches k4 tile to tightest row height for nr.
template <uint BM, bool FORCE_SK>
static inline void tm_densetx_sg_k4_dispatch(
    device const half *xt, device const uchar *w, device const float *svh,
    device float *out, uint m, uint n, uint k, uint ks, uint turned,
    uint ob, uint p, uint r0, uint nr, uint tid,
    threadgroup half *ws, threadgroup float *os) {
    if constexpr (BM <= 32u) {
        tm_densetx_sg_k4_body<BM, FORCE_SK>(
            xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
    } else if constexpr (BM == 48u) {
        if (nr > 32u) {
            tm_densetx_sg_k4_body<48u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        } else if (nr > 16u) {
            tm_densetx_sg_k4_body<32u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        } else if (nr > 8u) {
            tm_densetx_sg_k4_body<16u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        } else {
            tm_densetx_sg_k4_body<8u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        }
    } else {
        if (nr > 48u) {
            tm_densetx_sg_k4_body<64u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        } else if (nr > 32u) {
            tm_densetx_sg_k4_body<48u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        } else if (nr > 16u) {
            tm_densetx_sg_k4_body<32u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        } else if (nr > 8u) {
            tm_densetx_sg_k4_body<16u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        } else {
            tm_densetx_sg_k4_body<8u, FORCE_SK>(
                xt, w, svh, out, m, n, k, ks, turned, ob, p, r0, nr, tid, ws, os);
        }
    }
}

#define TM_DENSETX_SG_K4(NAME, BM)                                                               \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)suh; (void)book; (void)bias; (void)bits;                                           \
        uint nblk = n >> 7u, ob = tg.x % nblk, p = tg.x / nblk, r0 = tg.y * uint(BM);            \
        if (ob >= nblk || p >= ks || r0 >= m) return;                                            \
        threadgroup union {                                                                      \
            half ws[2u * 128u * 32u];                                                            \
            float os[32u * 128u];                                                                \
        } scratch;                                                                               \
        tm_densetx_sg_k4_dispatch<BM, false>(                                                    \
            (device const half *)x + ulong(r0) * k, w, svh, out, m, n, k, ks, turned,            \
            ob, p, r0, min(uint(BM), m - r0), tid, scratch.ws, scratch.os);                      \
    }

TM_DENSETX_SG_K4(tm_densetx8_sg_pmul1xf16_k4, 8u)
TM_DENSETX_SG_K4(tm_densetx16_sg_pmul1xf16_k4, 16u)
TM_DENSETX_SG_K4(tm_densetx32_sg_pmul1xf16_k4, 32u)
TM_DENSETX_SG_K4(tm_densetx48_sg_pmul1xf16_k4, 48u)
TM_DENSETX_SG_K4(tm_densetx64_sg_pmul1xf16_k4, 64u)

// Fused dual gate+up single-simdgroup 16KB dense k4 partial matmul.
#define TM_DENSETX_GU_SG_K4(NAME, BM)                                                            \
    kernel void NAME(                                                                            \
        device const half *xh [[buffer(0)]], device const uchar *g_w [[buffer(1)]],              \
        device const uchar *u_w [[buffer(2)]], device float *out [[buffer(3)]],                  \
        constant uint &m [[buffer(4)]], constant uint &n [[buffer(5)]],                          \
        constant uint &k [[buffer(6)]], constant uint &ks [[buffer(7)]],                         \
        constant uint &u_xh_off [[buffer(8)]],                                                   \
        uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {   \
        uint nblk = n >> 7u, half_x = nblk * ks;                                                 \
        uint r0 = tg.y * uint(BM);                                                               \
        if (tg.x >= 2u * half_x || r0 >= m) return;                                              \
        uint proj = uint(tg.x >= half_x);                                                        \
        uint lx = tg.x - proj * half_x, ob = lx % nblk, p = lx / nblk;                           \
        threadgroup union {                                                                      \
            half ws[2u * 128u * 32u];                                                            \
            float os[32u * 128u];                                                                \
        } scratch;                                                                               \
        device const half *xs = xh + (proj ? ulong(u_xh_off) : 0ull) + ulong(r0) * k;            \
        device const uchar *ws_dev = proj ? u_w : g_w;                                           \
        device float *os_dev = out + (proj ? (ulong(ks) * ulong(m) * ulong(n)) : 0ull);          \
        tm_densetx_sg_k4_dispatch<BM, true>(                                                     \
            xs, ws_dev, nullptr, os_dev, m, n, k, ks, 0u,                                        \
            ob, p, r0, min(uint(BM), m - r0), tid, scratch.ws, scratch.os);                      \
    }

TM_DENSETX_GU_SG_K4(tm_densetx8_gu_sg_pmul1xf16_k4, 8u)
TM_DENSETX_GU_SG_K4(tm_densetx16_gu_sg_pmul1xf16_k4, 16u)
TM_DENSETX_GU_SG_K4(tm_densetx32_gu_sg_pmul1xf16_k4, 32u)
TM_DENSETX_GU_SG_K4(tm_densetx48_gu_sg_pmul1xf16_k4, 48u)
TM_DENSETX_GU_SG_K4(tm_densetx64_gu_sg_pmul1xf16_k4, 64u)
