// Int8 activation prefill for rotated f16 books on tensor ops.

using TmA8Dev = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
using TmA8Group = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;

// Dequant factor of one weight code: `4 * MUL1_SCALE`.
constant float TM_A8_STEP = 0.027069091796875f;
// Block mode uses 32 rows to halve accumulator registers.
constant constexpr uint TM_A8_BLK_ROWS = 32u;

// One rotated block of row `row`, zero past `m`.
static inline float4 tm_a8_rot(
    device const float *x, device const float *suh, uint row, uint m, uint k, uint b, uint lane) {
    uint col = (b << 7u) + (lane << 2u);
    if (row >= m) return float4(0.0f);
    return tm_turn_in(*(device const float4 *)(x + ulong(row) * k + col),
                      *(device const float4 *)(suh + col), lane);
}

static inline float tm_a8_amax(float4 v) {
    return simd_max(max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
}

static inline void tm_a8_store(
    device int8_t *out, uint row, uint k, uint b, uint lane, float4 v, float inv) {
    *(device char4 *)(out + ulong(row) * k + (b << 7u) + (lane << 2u)) =
        char4(clamp(rint(v * inv), -127.0f, 127.0f));
}

static inline float tm_a8_row_max(
    float amax, uint simd, uint lane, uint base, uint wpr, threadgroup float *part) {
    if (lane == 0u) part[simd] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = 0.0f;
    for (uint s = 0u; s < wpr; s++) m = max(m, part[base + s]);
    return m;
}

#define TM_A8_PREP_ARGS \
    device const float *x [[buffer(0)]], device const float *suh [[buffer(1)]], \
    device int8_t *out [[buffer(2)]], constant uint &m [[buffer(3)]], \
    constant uint &k [[buffer(4)]], constant uint &pad [[buffer(5)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

// Block-scale A8 prep: one warp per `(row, block)`.
kernel void tm_a8_prep_blk(TM_A8_PREP_ARGS) {
    uint simd = tid >> 5u, lane = tid & 31u, kb = k >> 7u;
    uint rows = (m + pad - 1u) / pad * pad;
    uint row = tg.y * 8u + simd, b = tg.x;
    if (row >= rows || b >= kb) return;
    float4 v = tm_a8_rot(x, suh, row, m, k, b, lane);
    float a = tm_a8_amax(v);
    float inv = a > 0.0f ? precise::divide(127.0f, a) : 0.0f;
    tm_a8_store(out, row, k, b, lane, v, inv);
    if (lane == 0u) {
        ((device float *)(out + ulong(rows) * k))[row * kb + b] = precise::divide(a, 127.0f);
    }
}

// Single-pass token-scale A8 prep for `k <= 1024`.
kernel void tm_a8_prep_tok8(TM_A8_PREP_ARGS) {
    uint simd = tid >> 5u, lane = tid & 31u, kb = k >> 7u;
    uint rows = (m + pad - 1u) / pad * pad;
    uint sh = (kb <= 1u) ? 0u : ((kb <= 2u) ? 1u : ((kb <= 4u) ? 2u : 3u));
    uint wpr = 1u << sh, lrow = simd >> sh, lsimd = simd & (wpr - 1u);
    uint row = tg.y * (8u >> sh) + lrow;
    if (row >= rows) return;
    float4 v0 = (lsimd < kb) ? tm_a8_rot(x, suh, row, m, k, lsimd, lane) : float4(0.0f);
    float amax = tm_a8_amax(v0);
    threadgroup float part[8];
    if (wpr > 1u) amax = tm_a8_row_max(amax, simd, lane, lrow << sh, wpr, part);
    float inv = amax > 0.0f ? precise::divide(127.0f, amax) : 0.0f;
    if (lsimd < kb) tm_a8_store(out, row, k, lsimd, lane, v0, inv);
    if (lane == 0u && lsimd == 0u) {
        ((device float *)(out + ulong(rows) * k))[row] = precise::divide(amax, 127.0f);
    }
}

// Single-pass token-scale A8 prep keeping rotated blocks in registers.
template <uint PASSES>
static inline void tm_a8_prep_reg(
    device const float *x, device const float *suh, device int8_t *out,
    device float *sc, uint row, uint m, uint k, uint kb,
    uint simd, uint lane, threadgroup float *part) {
    float4 v[PASSES];
    float amax = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < PASSES; ++p) {
        uint b = simd + p * 8u;
        if (b < kb) {
            v[p] = tm_a8_rot(x, suh, row, m, k, b, lane);
            amax = max(amax, tm_a8_amax(v[p]));
        }
    }
    amax = tm_a8_row_max(amax, simd, lane, 0u, 8u, part);
    float inv = amax > 0.0f ? precise::divide(127.0f, amax) : 0.0f;
    #pragma unroll
    for (uint p = 0u; p < PASSES; ++p) {
        uint b = simd + p * 8u;
        if (b < kb) tm_a8_store(out, row, k, b, lane, v[p], inv);
    }
    if (lane == 0u && simd == 0u) sc[row] = precise::divide(amax, 127.0f);
}

// Token-scale A8 prep for `k > 1024`.
kernel void tm_a8_prep(TM_A8_PREP_ARGS) {
    uint simd = tid >> 5u, lane = tid & 31u, row = tg.y, kb = k >> 7u;
    uint rows = (m + pad - 1u) / pad * pad;
    if (row >= rows) return;
    device float *sc = (device float *)(out + ulong(rows) * k);
    threadgroup float part[8];
    if (kb <= 16u) {
        tm_a8_prep_reg<2u>(x, suh, out, sc, row, m, k, kb, simd, lane, part);
        return;
    }
    if (kb <= 32u) {
        tm_a8_prep_reg<4u>(x, suh, out, sc, row, m, k, kb, simd, lane, part);
        return;
    }
    if (kb <= 48u) {
        tm_a8_prep_reg<6u>(x, suh, out, sc, row, m, k, kb, simd, lane, part);
        return;
    }
    if (kb <= 56u) {
        tm_a8_prep_reg<7u>(x, suh, out, sc, row, m, k, kb, simd, lane, part);
        return;
    }
    float amax = 0.0f;
    for (uint b = simd; b < kb; b += 8u) {
        amax = max(amax, tm_a8_amax(tm_a8_rot(x, suh, row, m, k, b, lane)));
    }
    amax = tm_a8_row_max(amax, simd, lane, 0u, 8u, part);
    float inv = amax > 0.0f ? precise::divide(127.0f, amax) : 0.0f;
    for (uint b = simd; b < kb; b += 8u) {
        tm_a8_store(out, row, k, b, lane, tm_a8_rot(x, suh, row, m, k, b, lane), inv);
    }
    if (lane == 0u && simd == 0u) sc[row] = precise::divide(amax, 127.0f);
}

// Block sums: float bits kept in an int32 tensor.
template <typename A>
struct TmA8Bits {
    thread A *acc;
    float operator[](uint16_t i) thread { return as_type<float>((*acc)[i]); }
};

// Row sums times each row's staged scale.
template <typename A>
struct TmA8Rows {
    thread A *acc;
    threadgroup const float *rs;
    float operator[](uint16_t i) thread {
        return float((*acc)[i]) * rs[uint(acc->get_multidimensional_index(i)[1])];
    }
};

// Overlapped 8KB single-simdgroup int8 K-loop via `tm_sg_loop_ex`.
template <uint K2, uint BM>
static inline auto tm_a8_ovl_accum(
    device const int8_t *xt, TmWalk walk, uint k, uint tid, threadgroup int8_t *ws) {
    using Ta = tensor<device int8_t, extents<int32_t, 32, int32_t(BM)>, tensor_inline>;
    using Tb = tensor<threadgroup int8_t, extents<int32_t, 32, 16>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<Ta, Tb, int>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
    uint simd = tid >> 5u, lane = tid & 31u;
    tm_sg_loop_ex<K2, BM, 0u, 32u, false, TM_BOOK_PMUL1X_I8, int8_t>(
        xt, walk, k, simd, simd, lane, ws, op, acc, op, acc);
    return acc;
}

// Sub-16KB pipelined double-buffered single-simdgroup token-scale A8 matmul.
template <uint K2, uint BOOK, bool PICKED, uint BM>
static inline void tm_a8_tok_pipe(
    device const int8_t *xq, device const float *xs, TmWalk walk, device const float *sv,
    ulong sv_off, device const float *extra, device float *out, uint m, uint n, uint k,
    uint post, float cap, uint turned, uint ob, uint r0, uint nr, uint tid,
    threadgroup int8_t *ws, threadgroup float *os,
    threadgroup float *rs, threadgroup const uint *row_ids, uint ks = 1u, uint p = 0u) {
    uint simd = tid >> 5u;
    device const int8_t *xrow = PICKED ? xq : (xq + ulong(r0) * k);
    uint x_first = PICKED ? 0u : walk.first;
    auto acc = [&]() {
        if constexpr ((K2 == 6u || K2 == 8u) && BOOK == TM_BOOK_PMUL1X_I8 && BM <= 64u) {
            return tm_a8_ovl_accum<K2, BM>(xrow, walk, k, tid, ws);
        } else {
            return tm_tx_fast_accum_pipe<K2, BOOK, TM_TX32_KC, 32u, BM, false, true, int8_t, int>(
                xrow, x_first, walk, k, tid, ws);
        }
    }();
    if (tid < nr) rs[tid] = xs[PICKED ? tid : (r0 + tid)];
    else if (tid < BM) rs[tid] = 0.0f;
    TmA8Rows<decltype(acc)> vals{&acc, rs};
    tm_tx_store_ex<PICKED, 16u>(
        acc, vals, TM_A8_STEP, sv, sv_off, extra, out, n, post, cap, turned,
        ob, r0, nr, tid, simd * 16u, os, row_ids, m, ks, p);
}

// The block sums tensor, in block mode only.
template <bool BLOCKED, typename Op>
static inline auto tm_a8_sums(thread Op &op) {
    if constexpr (BLOCKED) {
        return op.template get_destination_cooperative_tensor<TmA8Dev, TmA8Group, int>();
    } else {
        return 0;
    }
}

// Int8 rows by int8 codes, scaled per row or block.
template <uint K2, uint BOOK, bool BLOCKED, bool PICKED, uint BM>
static inline void tm_a8_body(
    device const int8_t *xq, device const float *xs, TmWalk walk, device const float *sv,
    ulong sv_off, device const float *extra, device float *out, uint m, uint n, uint k,
    uint post, float cap, uint turned, uint ob, uint r0, uint nr, uint tid,
    threadgroup int8_t (*ws)[128u * TM_TX_WS], threadgroup float *os,
    threadgroup float *rs, threadgroup const uint *row_ids) {
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u, kb = k >> 7u;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint wrt0 = (simd * 16u + cc) * TM_TX_WS + (rr << 1u);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    constexpr auto desc = matmul2d_descriptor(
        BM, 128, TM_TX_KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_mul = matmul2d_descriptor(
        BM, 128, TM_TX_KC, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    matmul2d<desc_mul, execution_simdgroups<8>> op0;
    auto acc = op.template get_destination_cooperative_tensor<TmA8Dev, TmA8Group, int>();
    auto sum = tm_a8_sums<BLOCKED>(op);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if constexpr (BLOCKED) {
            sum[i] = 0;
        } else {
            acc[i] = 0;
        }
    }
    device const int8_t *xrow = PICKED ? xq : (xq + ulong(r0) * k);
    device const uchar *gb = walk.at;
    uint step = 0u;
    for (uint b = 0u; b < walk.blocks; b++) {
        if (BLOCKED && tid < BM) {
            rs[(b & 1u) * BM + tid] = xs[ulong(PICKED ? tid : (r0 + tid)) * kb + b];
        }
        #pragma unroll
        for (uint c = 0u; c < 128u / TM_TX_KC; c++, step++) {
            // Two tiles, so one barrier per chunk suffices.
            threadgroup int8_t *buf = ws[step & 1u];
            tm_tx_decode<K2, BOOK, int8_t>(
                (device const uint *)gb, c, simd, lane, buf, wrt0, wm, sh, 32u - sh, 26u - sh);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            TmA8Group tb(buf, dextents<int32_t, 2>(TM_TX_KC, 128),
                         array<int32_t, 2>({1, int(TM_TX_WS)}));
            TmA8Dev ta((device int8_t *)(xrow + (b << 7u) + c * TM_TX_KC),
                       dextents<int32_t, 2>(TM_TX_KC, BM), array<int32_t, 2>({1, int(k)}));
            if (BLOCKED && c == 0u) {
                op0.run(ta, tb, acc);
            } else {
                op.run(ta, tb, acc);
            }
        }
        if constexpr (BLOCKED) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                float s = rs[(b & 1u) * BM + uint(acc.get_multidimensional_index(i)[1])];
                sum[i] = as_type<int>(fma(float(acc[i]), s, as_type<float>(sum[i])));
            }
        }
        gb += walk.stride;
    }
    if constexpr (BLOCKED) {
        TmA8Bits<decltype(sum)> vals{&sum};
        tm_tx_store<PICKED>(acc, vals, TM_A8_STEP, sv, sv_off, extra, out, n, post, cap, turned,
            ob, r0, nr, tid, os, row_ids, m);
    } else {
        // The store's first barrier publishes the staged scales.
        if (tid < BM) rs[tid] = xs[PICKED ? tid : (r0 + tid)];
        TmA8Rows<decltype(acc)> vals{&acc, rs};
        tm_tx_store<PICKED>(acc, vals, TM_A8_STEP, sv, sv_off, extra, out, n, post, cap, turned,
            ob, r0, nr, tid, os, row_ids, m);
    }
}

#define TM_A8_XS_DENSE(PAD)                                                                      \
    ((device const float *)((device const int8_t *)x                                             \
        + ulong((m + uint(PAD) - 1u) / uint(PAD) * uint(PAD)) * k))

#define TM_A8_TOK_CALL(K2, BOOK, PAD, H)                                                         \
    tm_a8_tok_pipe<K2, BOOK, false, H>(                                                          \
        (device const int8_t *)x, TM_A8_XS_DENSE(PAD), tm_walk<K2, BOOK>(w, n, k, ks, ob, p),    \
        svh, 0ull, nullptr, out, m, n, k, 0u, 0.0f, turned, ob, r0, nr, tid,                     \
        scratch.ws, scratch.os, rs, nullptr, ks, p)

#define TM_A8_TOK_DISPATCH(K2, BOOK, BM_TILE)                                                    \
    if constexpr ((BM_TILE) == 128u) {                                                           \
        if (nr > 64u) { TM_A8_TOK_CALL(K2, BOOK, 128u, 128u); }                                  \
        else if (nr > 48u) { TM_A8_TOK_CALL(K2, BOOK, 128u, 64u); }                              \
        else if (nr > 32u) { TM_A8_TOK_CALL(K2, BOOK, 128u, 48u); }                              \
        else if (nr > 16u) { TM_A8_TOK_CALL(K2, BOOK, 128u, 32u); }                              \
        else { TM_A8_TOK_CALL(K2, BOOK, 128u, 16u); }                                            \
    } else if constexpr ((BM_TILE) == 64u) {                                                     \
        if (nr > 48u) { TM_A8_TOK_CALL(K2, BOOK, 64u, 64u); }                                    \
        else if (nr > 32u) { TM_A8_TOK_CALL(K2, BOOK, 64u, 48u); }                               \
        else if (nr > 16u) { TM_A8_TOK_CALL(K2, BOOK, 64u, 32u); }                               \
        else { TM_A8_TOK_CALL(K2, BOOK, 64u, 16u); }                                             \
    } else if constexpr ((BM_TILE) == 48u) {                                                     \
        if (nr > 32u) { TM_A8_TOK_CALL(K2, BOOK, 48u, 48u); }                                    \
        else if (nr > 16u) { TM_A8_TOK_CALL(K2, BOOK, 48u, 32u); }                               \
        else { TM_A8_TOK_CALL(K2, BOOK, 48u, 16u); }                                             \
    } else {                                                                                     \
        TM_A8_TOK_CALL(K2, BOOK, BM_TILE, BM_TILE);                                              \
    }

#define TM_A8_TOK_KERNEL(NAME, BM_TILE, BODY)                                                    \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)suh; (void)book; (void)bias; (void)bits;                                           \
        uint nblk = n >> 7u, ob = tg.x % nblk, p = tg.x / nblk, r0 = tg.y * uint(BM_TILE);       \
        if (ob >= nblk || p >= ks || r0 >= m) return;                                            \
        uint nr = min(uint(BM_TILE), m - r0);                                                    \
        threadgroup union {                                                                      \
            int8_t ws[2u * 128u * 32u];                                                          \
            float os[16u * 128u];                                                                \
        } scratch;                                                                               \
        threadgroup float rs[BM_TILE];                                                           \
        BODY                                                                                     \
    }

#define TM_A8_TOK_FIXED(KN, K2, BOOK)                                                            \
    TM_A8_TOK_KERNEL(tm_densetx16_a8tok_##KN, 16u, TM_A8_TOK_DISPATCH(K2, BOOK, 16u))            \
    TM_A8_TOK_KERNEL(tm_densetx32_a8tok_##KN, 32u, TM_A8_TOK_DISPATCH(K2, BOOK, 32u))            \
    TM_A8_TOK_KERNEL(tm_densetx48_a8tok_##KN, 48u, TM_A8_TOK_DISPATCH(K2, BOOK, 48u))            \
    TM_A8_TOK_KERNEL(tm_densetx_a8tok_##KN, 64u, TM_A8_TOK_DISPATCH(K2, BOOK, 64u))              \
    TM_A8_TOK_KERNEL(tm_densetx128_a8tok_##KN, 128u, TM_A8_TOK_DISPATCH(K2, BOOK, 128u))

#define TM_A8_TOK_DYN_SET(TAG, BOOK)                                                             \
    TM_A8_TOK_KERNEL(tm_densetx16_a8##TAG##_tok, 16u,                                            \
        TM_DISPATCH_K2(BOOK, bits, TM_A8_TOK_DISPATCH, 16u))                                     \
    TM_A8_TOK_KERNEL(tm_densetx32_a8##TAG##_tok, 32u,                                            \
        TM_DISPATCH_K2(BOOK, bits, TM_A8_TOK_DISPATCH, 32u))                                     \
    TM_A8_TOK_KERNEL(tm_densetx48_a8##TAG##_tok, 48u,                                            \
        TM_DISPATCH_K2(BOOK, bits, TM_A8_TOK_DISPATCH, 48u))                                     \
    TM_A8_TOK_KERNEL(tm_densetx_a8##TAG##_tok, 64u,                                              \
        TM_DISPATCH_K2(BOOK, bits, TM_A8_TOK_DISPATCH, 64u))                                     \
    TM_A8_TOK_KERNEL(tm_densetx128_a8##TAG##_tok, 128u,                                          \
        TM_DISPATCH_K2(BOOK, bits, TM_A8_TOK_DISPATCH, 128u))

#define TM_A8_FIXED_BOOKS(M)                                                                     \
    M(k2, 4u, TM_BOOK_PMUL1X_I8)                                                                 \
    M(k2p5, 5u, TM_BOOK_PMUL1X_I8)                                                               \
    M(k3, 6u, TM_BOOK_PMUL1X_I8)                                                                 \
    M(k4, 8u, TM_BOOK_PMUL1X_I8)                                                                 \
    M(k4p5, 9u, TM_BOOK_PMUL1X_I8)                                                               \
    M(m1f_k5, 10u, TM_BOOK_MUL1_I8)                                                              \
    M(m1f_k6, 12u, TM_BOOK_MUL1_I8)

TM_A8_FIXED_BOOKS(TM_A8_TOK_FIXED)
TM_A8_TOK_DYN_SET(, TM_BOOK_PMUL1X_I8)
TM_A8_TOK_DYN_SET(_m1f, TM_BOOK_MUL1_I8)

#define TM_A8_BLK_CALL(K2, BOOK, UNUSED)                                                         \
    tm_a8_body<K2, BOOK, true, false, TM_A8_BLK_ROWS>(                                           \
        (device const int8_t *)x, TM_A8_XS_DENSE(TM_A8_BLK_ROWS),                                \
        tm_walk<K2, BOOK>(w, n, k, 1u, ob, 0u),                                                  \
        svh, 0ull, nullptr, out, m, n, k, 0u, 0.0f, turned, ob, r0,                              \
        min(TM_A8_BLK_ROWS, m - r0), tid, scratch.ws, scratch.os, rs, nullptr)

#define TM_A8_BLK_KERNEL(NAME, BOOK)                                                             \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)suh; (void)ks; (void)book; (void)bias;                                             \
        uint ob = tg.x, r0 = tg.y * TM_A8_BLK_ROWS;                                              \
        if (ob >= (n >> 7u) || r0 >= m) return;                                                  \
        threadgroup union {                                                                      \
            int8_t ws[2][128u * TM_TX_WS];                                                       \
            float os[TM_TX_OUT_ROWS * 128u];                                                     \
        } scratch;                                                                               \
        threadgroup float rs[2u * TM_A8_BLK_ROWS];                                               \
        TM_DISPATCH_K2(BOOK, bits, TM_A8_BLK_CALL, 0u)                                           \
    }

TM_A8_BLK_KERNEL(tm_densetx_a8_blk, TM_BOOK_PMUL1X_I8)
TM_A8_BLK_KERNEL(tm_densetx_a8_m1f_blk, TM_BOOK_MUL1_I8)

// Barrier-free Metal 4 int8 matmul2d over dequantized int8 weights.
kernel void tm_densetx_deq128_a8(TM_ARGS) {
    (void)suh; (void)book; (void)bias; (void)bits;
    TmDeqTile dt = tm_deq128_tile(m, n, k, ks, tg);
    if (!dt.valid) return;
    threadgroup float os[16u * 128u];
    threadgroup float rs[128u];
    auto acc = tm_deq128_mul<int8_t, int>(
        (device const int8_t *)x, (device const int8_t *)w, k, dt);
    uint nr = min(128u, m - dt.r0);
    device const float *xs = TM_A8_XS_DENSE(128u);
    if (tid < nr) rs[tid] = xs[dt.r0 + tid];
    else if (tid < 128u) rs[tid] = 0.0f;
    TmA8Rows<decltype(acc)> vals{&acc, rs};
    tm_tx_store<false, 16u>(
        acc, vals, TM_A8_STEP, svh, 0ull, nullptr, out,
        n, 0u, 0.0f, turned, dt.ob, dt.r0, nr, tid, os, nullptr, m, ks, tg.y);
}

// Rotates one picked block for row `xr` and expert `b`.
static inline float4 tm_pick_a8_rot(
    device const float *x, device const float *su, ulong xoff, ulong suoff, uint blk,
    uint su_mode, uint lane) {
    uint col = (blk << 7u) + (lane << 2u);
    return tm_turn_in(*(device const float4 *)(x + xoff + col),
                      tm_load_scale4(su, suoff + col, su_mode), lane);
}

static inline void tm_pick_a8_put(
    device int8_t *out, ulong dst_row, uint k, uint blk, uint lane, float4 v, float inv) {
    *(device char4 *)(out + dst_row * k + (blk << 7u) + (lane << 2u)) =
        char4(clamp(rint(v * inv), -127.0f, 127.0f));
}

#define TM_PICK_A8_PREP_ARGS \
    device const float *x [[buffer(0)]], device const uint *ids [[buffer(1)]], \
    device const float *su [[buffer(2)]], device int8_t *out [[buffer(3)]], \
    constant uint &rows [[buffer(4)]], constant uint &k [[buffer(5)]], \
    constant uint &count [[buffer(6)]], constant uint &repeat [[buffer(7)]], \
    constant uint &bm [[buffer(8)]], constant uint &su_mode [[buffer(9)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

// Block-scale A8 prep for picked tiles.
kernel void tm_picka8_prep_blk(TM_PICK_A8_PREP_ARGS) {
    uint blk = tg.x, t = tg.y, kb = k >> 7u;
    if (t >= ids[0] || blk >= kb) return;
    uint b = ids[1u + 3u * t], start = ids[2u + 3u * t], nr = ids[3u + 3u * t];
    if (b == count) return;
    uint max_tiles = min(rows, rows / bm + count + 1u);
    device const uint *order = ids + 1u + 3u * max_tiles;
    device float *scales = (device float *)(out + ulong(max_tiles) * bm * k);
    uint simd = tid >> 5u, lane = tid & 31u, col = (blk << 7u) + (lane << 2u);
    float4 sc = tm_load_scale4(su, ulong(b) * k + col, su_mode);
    uint h = min((nr + 15u) & ~15u, bm);
    for (uint r = simd; r < h; r += 8u) {
        ulong dst_row = ulong(t) * bm + r;
        float4 v = float4(0.0f);
        if (r < nr) {
            uint xr = order[start + r] / repeat;
            v = tm_turn_in(*(device const float4 *)(x + ulong(xr) * k + col), sc, lane);
        }
        float a = tm_a8_amax(v);
        float inv = a > 0.0f ? precise::divide(127.0f, a) : 0.0f;
        tm_pick_a8_put(out, dst_row, k, blk, lane, v, inv);
        if (lane == 0u) scales[dst_row * kb + blk] = precise::divide(a, 127.0f);
    }
}

// Multi-row tile prep keeping `su` scales resident in registers.
template <uint PASSES>
static inline void tm_pick_a8_rows_reg(
    device const float *x, device const uint *order, device const float *su,
    device int8_t *out, device float *scales, uint start, uint nr, uint r0, uint r_end,
    uint t, uint bm, uint k, uint kb, uint repeat, uint su_mode, ulong suoff,
    uint simd, uint lane, uint tid, threadgroup float (*part)[8]) {
    float4 sc[PASSES];
    #pragma unroll
    for (uint p = 0u; p < PASSES; ++p) {
        uint blk = simd + p * 8u;
        sc[p] = (blk < kb)
            ? tm_load_scale4(su, suoff + (blk << 7u) + (lane << 2u), su_mode)
            : float4(0.0f);
    }
    for (uint r = r0; r < r_end; ++r) {
        ulong dst_row = ulong(t) * bm + r;
        if (r >= nr) {
            #pragma unroll
            for (uint p = 0u; p < PASSES; ++p) {
                uint blk = simd + p * 8u;
                if (blk < kb) {
                    *(device char4 *)(out + dst_row * k + (blk << 7u) + (lane << 2u)) = char4(0);
                }
            }
            if (tid == 0u) scales[dst_row] = 0.0f;
            continue;
        }
        uint xr = order[start + r] / repeat;
        ulong xoff = ulong(xr) * k;
        float4 v[PASSES];
        float amax = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < PASSES; ++p) {
            uint blk = simd + p * 8u;
            if (blk < kb) {
                uint col = (blk << 7u) + (lane << 2u);
                v[p] = tm_turn_in(*(device const float4 *)(x + xoff + col), sc[p], lane);
                amax = max(amax, tm_a8_amax(v[p]));
            }
        }
        amax = tm_a8_row_max(amax, simd, lane, 0u, 8u, part[r & 1u]);
        float inv = amax > 0.0f ? precise::divide(127.0f, amax) : 0.0f;
        #pragma unroll
        for (uint p = 0u; p < PASSES; ++p) {
            uint blk = simd + p * 8u;
            if (blk < kb) tm_pick_a8_put(out, dst_row, k, blk, lane, v[p], inv);
        }
        if (tid == 0u) scales[dst_row] = precise::divide(amax, 127.0f);
    }
}

// Row-scale A8 prep for picked tiles: four groups per tile.
kernel void tm_picka8_prep_tok(TM_PICK_A8_PREP_ARGS) {
    uint t = tg.y, kb = k >> 7u;
    if (t >= ids[0]) return;
    uint b = ids[1u + 3u * t], start = ids[2u + 3u * t], nr = ids[3u + 3u * t];
    uint h = min((nr + 15u) & ~15u, bm);
    uint rpt = max(1u, bm >> 2u);
    uint r0 = tg.x * rpt;
    if (b == count || r0 >= h) return;
    uint r_end = min(r0 + rpt, h);
    uint max_tiles = min(rows, rows / bm + count + 1u);
    device const uint *order = ids + 1u + 3u * max_tiles;
    device float *scales = (device float *)(out + ulong(max_tiles) * bm * k);
    uint simd = tid >> 5u, lane = tid & 31u;
    ulong suoff = ulong(b) * k;
    threadgroup float part[2][8];
    if (kb <= 16u) {
        tm_pick_a8_rows_reg<2u>(
            x, order, su, out, scales, start, nr, r0, r_end, t, bm, k, kb, repeat, su_mode,
            suoff, simd, lane, tid, part);
        return;
    }
    if (kb <= 32u) {
        tm_pick_a8_rows_reg<4u>(
            x, order, su, out, scales, start, nr, r0, r_end, t, bm, k, kb, repeat, su_mode,
            suoff, simd, lane, tid, part);
        return;
    }
    if (kb <= 48u) {
        tm_pick_a8_rows_reg<6u>(
            x, order, su, out, scales, start, nr, r0, r_end, t, bm, k, kb, repeat, su_mode,
            suoff, simd, lane, tid, part);
        return;
    }
    for (uint r = r0; r < r_end; ++r) {
        ulong dst_row = ulong(t) * bm + r;
        if (r >= nr) {
            for (uint blk = simd; blk < kb; blk += 8u) {
                *(device char4 *)(out + dst_row * k + (blk << 7u) + (lane << 2u)) = char4(0);
            }
            if (tid == 0u) scales[dst_row] = 0.0f;
            continue;
        }
        uint xr = order[start + r] / repeat;
        ulong xoff = ulong(xr) * k;
        float amax = 0.0f;
        for (uint blk = simd; blk < kb; blk += 8u) {
            amax = max(amax, tm_a8_amax(tm_pick_a8_rot(x, su, xoff, suoff, blk, su_mode, lane)));
        }
        amax = tm_a8_row_max(amax, simd, lane, 0u, 8u, part[r & 1u]);
        float inv = amax > 0.0f ? precise::divide(127.0f, amax) : 0.0f;
        for (uint blk = simd; blk < kb; blk += 8u) {
            tm_pick_a8_put(
                out, dst_row, k, blk, lane, tm_pick_a8_rot(x, su, xoff, suoff, blk, su_mode, lane), inv);
        }
        if (tid == 0u) scales[dst_row] = precise::divide(amax, 127.0f);
    }
}

#define TM_PICKTX_A8_BLK_CALL(K2, BOOK, BM_TILE, H)                                              \
    {                                                                                            \
        device const float *xs = (device const float *)(xh + ulong(max_tiles) * uint(BM_TILE) * k)\
            + ulong(t) * uint(BM_TILE) * (k >> 7u);                                              \
        tm_a8_body<K2, BOOK, true, true, H>(                                                     \
            xh + ulong(t) * uint(BM_TILE) * k, xs,                                               \
            tm_picked_walk<K2, BOOK>(w, mat, n, k, ob), sv, ulong(e) * n, extra,                 \
            out, 0u, n, k, post, cap, turned, ob, 0u, nr, tid,                                   \
            scratch.ws, scratch.os, rs, row_ids);                                                \
    }

#define TM_PICKTX_A8_TOK_CALL(K2, BOOK, BM_TILE, H)                                              \
    {                                                                                            \
        device const float *xs = (device const float *)(xh + ulong(max_tiles) * uint(BM_TILE) * k)\
            + ulong(t) * uint(BM_TILE);                                                          \
        tm_a8_tok_pipe<K2, BOOK, true, H>(                                                       \
            xh + ulong(t) * uint(BM_TILE) * k, xs,                                               \
            tm_picked_walk<K2, BOOK>(w, mat, n, k, ob), sv, ulong(e) * n, extra,                 \
            out, 0u, n, k, post, cap, turned, ob, 0u, nr, tid,                                   \
            scratch.ws, scratch.os, rs, row_ids);                                                \
    }

#define TM_PICKTX_A8_DYN_TOK_WRAP(UNUSED, BOOK, BM_TILE, H)                                      \
    TM_DISPATCH_K2(BOOK, ek, TM_PICKTX_A8_TOK_CALL, BM_TILE, H)

#define TM_PICKTX_A8_DYN_BLK_WRAP(UNUSED, BOOK, BM_TILE, H)                                      \
    TM_DISPATCH_K2(BOOK, ek, TM_PICKTX_A8_BLK_CALL, BM_TILE, H)

#define TM_PICKTX_A8_LADDER(CALL, A, B, BM_TILE)                                                 \
    if constexpr ((BM_TILE) >= 128u) {                                                           \
        if (nr > 96u) { CALL(A, B, BM_TILE, 128u); }                                             \
        else if (nr > 64u) { CALL(A, B, BM_TILE, 96u); }                                         \
        else if (nr > 48u) { CALL(A, B, BM_TILE, 64u); }                                         \
        else if (nr > 32u) { CALL(A, B, BM_TILE, 48u); }                                         \
        else if (nr > 16u) { CALL(A, B, BM_TILE, 32u); }                                         \
        else { CALL(A, B, BM_TILE, 16u); }                                                       \
    } else if constexpr ((BM_TILE) >= 64u) {                                                     \
        if (nr > 48u) { CALL(A, B, BM_TILE, 64u); }                                              \
        else if (nr > 32u) { CALL(A, B, BM_TILE, 48u); }                                         \
        else if (nr > 16u) { CALL(A, B, BM_TILE, 32u); }                                         \
        else { CALL(A, B, BM_TILE, 16u); }                                                       \
    } else if constexpr ((BM_TILE) >= 32u) {                                                     \
        if (nr > 16u) { CALL(A, B, BM_TILE, 32u); }                                              \
        else { CALL(A, B, BM_TILE, 16u); }                                                       \
    } else {                                                                                     \
        CALL(A, B, BM_TILE, 16u);                                                                \
    }

#define TM_PICKTX_A8_TOK_KERNEL(NAME, BM_TILE, BODY)                                             \
    kernel void NAME(TM_PICKED_PF_ARGS, device const int8_t *xh [[buffer(18)]]) {                \
        (void)x; (void)su; (void)repeat; (void)book;                                             \
        threadgroup union {                                                                      \
            int8_t ws[2u * 128u * 32u];                                                          \
            float os[16u * 128u];                                                                \
        } scratch;                                                                               \
        threadgroup float rs[BM_TILE];                                                           \
        TM_PICK_TILE_START(BM_TILE)                                                              \
        BODY                                                                                     \
    }

#define TM_PICKTX_A8_BLK_KERNEL(NAME, BM_TILE, BODY)                                             \
    kernel void NAME(TM_PICKED_PF_ARGS, device const int8_t *xh [[buffer(18)]]) {                \
        (void)x; (void)su; (void)repeat; (void)book;                                             \
        threadgroup union {                                                                      \
            int8_t ws[2][128u * TM_TX_WS];                                                       \
            float os[TM_TX_OUT_ROWS * 128u];                                                     \
        } scratch;                                                                               \
        threadgroup float rs[2u * (BM_TILE)];                                                    \
        TM_PICK_TILE_START(BM_TILE)                                                              \
        BODY                                                                                     \
    }

#define TM_PICKTX_A8_FIXED(KN, K2, BOOK)                                                         \
    TM_PICKTX_A8_TOK_KERNEL(tm_picktx16_a8tok_##KN, 16u,                                         \
        TM_PICKTX_A8_LADDER(TM_PICKTX_A8_TOK_CALL, K2, BOOK, 16u))                               \
    TM_PICKTX_A8_TOK_KERNEL(tm_picktx32_a8tok_##KN, 32u,                                         \
        TM_PICKTX_A8_LADDER(TM_PICKTX_A8_TOK_CALL, K2, BOOK, 32u))                               \
    TM_PICKTX_A8_TOK_KERNEL(tm_picktx_a8tok_##KN, 64u,                                           \
        TM_PICKTX_A8_LADDER(TM_PICKTX_A8_TOK_CALL, K2, BOOK, 64u))                               \
    TM_PICKTX_A8_TOK_KERNEL(tm_picktx128_a8tok_##KN, 128u,                                       \
        TM_PICKTX_A8_LADDER(TM_PICKTX_A8_TOK_CALL, K2, BOOK, 128u))                              \
    TM_PICKTX_A8_BLK_KERNEL(tm_picktx16_a8blk_##KN, 16u,                                         \
        TM_PICKTX_A8_LADDER(TM_PICKTX_A8_BLK_CALL, K2, BOOK, 16u))                               \
    TM_PICKTX_A8_BLK_KERNEL(tm_picktx32_a8blk_##KN, 32u,                                         \
        TM_PICKTX_A8_LADDER(TM_PICKTX_A8_BLK_CALL, K2, BOOK, 32u))

TM_A8_FIXED_BOOKS(TM_PICKTX_A8_FIXED)

#define TM_PICKTX_A8_TOK_DYN(NAME, BOOK, BM_TILE)                                                \
    TM_PICKTX_A8_TOK_KERNEL(NAME, BM_TILE,                                                       \
        TM_PICKTX_A8_LADDER(TM_PICKTX_A8_DYN_TOK_WRAP, 0u, BOOK, BM_TILE))

#define TM_PICKTX_A8_BLK_DYN(NAME, BOOK, BM_TILE)                                                \
    TM_PICKTX_A8_BLK_KERNEL(NAME, BM_TILE,                                                       \
        TM_PICKTX_A8_LADDER(TM_PICKTX_A8_DYN_BLK_WRAP, 0u, BOOK, BM_TILE))

#define TM_PICKTX_A8_DYN_SET(TAG, BOOK)                                                          \
    TM_PICKTX_A8_TOK_DYN(tm_picktx16_a8##TAG##_tok, BOOK, 16u)                                   \
    TM_PICKTX_A8_TOK_DYN(tm_picktx32_a8##TAG##_tok, BOOK, 32u)                                   \
    TM_PICKTX_A8_TOK_DYN(tm_picktx_a8##TAG##_tok, BOOK, 64u)                                     \
    TM_PICKTX_A8_TOK_DYN(tm_picktx128_a8##TAG##_tok, BOOK, 128u)                                 \
    TM_PICKTX_A8_BLK_DYN(tm_picktx16_a8##TAG##_blk, BOOK, 16u)                                   \
    TM_PICKTX_A8_BLK_DYN(tm_picktx32_a8##TAG##_blk, BOOK, 32u)

TM_PICKTX_A8_DYN_SET(, TM_BOOK_PMUL1X_I8)
TM_PICKTX_A8_DYN_SET(_m1f, TM_BOOK_MUL1_I8)
