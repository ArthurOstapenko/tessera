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
template <typename E, uint WS = TM_TX_WS>
static inline void tm_tx_put(threadgroup E *d, vec<E, 4> wa, vec<E, 4> wb) {
    *(threadgroup vec<E, 2> *)(d) = wa.xy;
    *(threadgroup vec<E, 2> *)(d + 8u) = wa.zw;
    *(threadgroup vec<E, 2> *)(d + 8u * WS) = wb.xy;
    *(threadgroup vec<E, 2> *)(d + 8u * WS + 8u) = wb.zw;
}

template <uint WS, typename E>
static inline void tm_tx_put_s(threadgroup E *d, vec<E, 4> wa, vec<E, 4> wb) {
    tm_tx_put<E, WS>(d, wa, wb);
}

// Fetches one KC-column chunk of packed tiles into registers.
template <uint K2, uint BOOK, uint KC = TM_TX_KC, bool SHUF = false>
static inline void tm_tx_fetch_chunk(
    device const uint *tiles, uint c, uint cg, uint lane, TmWordMap wm,
    thread uint *ra, thread uint *rb, thread uint *rc) {
    constexpr uint tw = tm_tile_words<K2, BOOK>();
    constexpr uint steps = KC / 16u;
    if constexpr (SHUF && K2 == 6u) {
        #pragma unroll
        for (uint s = 0u; s < steps; s++) {
            uint at = ((c * steps + s) * 8u + cg) * tw;
            ra[s] = (lane < tw) ? tiles[at + lane] : 0u;
        }
    } else {
        #pragma unroll
        for (uint s = 0u; s < steps; s++) {
            uint at = ((c * steps + s) * 8u + cg) * tw;
            tm_fetch_tile<K2>(tiles, at, lane, wm, ra[s], rb[s], rc[K2 > 8u ? s : 0u]);
        }
    }
}

// Decodes fetched tile registers into shared weights with stride WS.
template <uint K2, uint BOOK, typename E, uint KC = TM_TX_KC, uint WS = TM_TX_WS, bool SHUF = false>
static inline void tm_tx_decode_chunk(
    thread const uint *ra, thread const uint *rb, thread const uint *rc,
    TmWordMap wm, uint sh, uint rsh, uint rsh3, threadgroup E *ws, uint wrt0,
    threadgroup const ushort *lut = nullptr) {
    constexpr uint steps = KC / 16u;
    #pragma unroll
    for (uint s = 0u; s < steps; s++) {
        vec<E, 4> wa, wb;
        if constexpr (SHUF && K2 == 6u) {
            tm_decode_tile<6u, BOOK>(ra[s], wm, wa, wb, lut);
        } else {
            tm_decode_fetched<K2, BOOK>(
                ra[s], rb[s], rc[K2 > 8u ? s : 0u], wm, sh, rsh, rsh3, wa, wb, lut);
        }
        tm_tx_put<E, WS>(ws + s * 16u + wrt0, wa, wb);
    }
}

// Decodes one KC-column chunk into shared weights.
template <uint K2, uint BOOK, typename E, uint KC = TM_TX_KC, uint WS = TM_TX_WS, bool SHUF = false>
static inline void tm_tx_decode(
    device const uint *tiles, uint c, uint cg, uint lane, threadgroup E *ws, uint wrt0,
    TmWordMap wm, uint sh, uint rsh, uint rsh3, threadgroup const ushort *lut = nullptr) {
    constexpr uint steps = KC / 16u;
    uint ra[steps], rb[SHUF && K2 == 6u ? 1u : steps];
    uint rc[K2 > 8u ? steps : 1u];
    tm_tx_fetch_chunk<K2, BOOK, KC, SHUF>(tiles, c, cg, lane, wm, ra, rb, rc);
    tm_tx_decode_chunk<K2, BOOK, E, KC, WS, SHUF>(ra, rb, rc, wm, sh, rsh, rsh3, ws, wrt0, lut);
}

// Decodes one chunk of `KC` columns into stride-`WS` shared weights.
template <uint K2, uint BOOK, uint KC, uint WS, typename E>
static inline void tm_tx_decode_ex(
    device const uint *tiles, uint c, uint cg, uint lane, threadgroup E *ws, uint wrt0,
    TmWordMap wm, uint sh, uint rsh, uint rsh3, threadgroup const ushort *lut = nullptr) {
    tm_tx_decode<K2, BOOK, E, KC, WS, false>(tiles, c, cg, lane, ws, wrt0, wm, sh, rsh, rsh3, lut);
}

// Scatters one `OUT_ROWS` slice of `vals` into `os`.
template <uint OUT_ROWS, typename A, typename V>
static inline void tm_tx_slice(thread A &acc, thread V &vals, uint r_off, threadgroup float *os) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto at = acc.get_multidimensional_index(i);
            uint col = uint(at[0]), row = uint(at[1]);
            if (row >= r_off && row < r_off + OUT_ROWS) {
                os[(row - r_off) * 128u + col] = vals[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Emits one slice of staged output rows.
template <bool PICKED, uint NSG = 8u>
static inline void tm_tx_emit(
    threadgroup const float *os, float scale, float4 sv_sc, bool turn_out,
    device const float *extra, device float *out, uint n, uint post, float cap,
    uint ob, uint r0, uint r_off, uint r_end, uint simd, uint lane, uint base,
    threadgroup const uint *row_ids, device const uint *row_ids_dev,
    uint m, uint ks, uint p) {
    for (uint r = simd; r < r_end; r += NSG) {
        uint rr_idx = PICKED ? (row_ids ? row_ids[r_off + r] : row_ids_dev[r_off + r])
                             : (r0 + r_off + r);
        ulong off = (!PICKED && ks > 1u)
            ? ((ulong(ob) * ks + p) * m + ulong(rr_idx)) * 128ull + (lane << 2u)
            : ulong(rr_idx) * n + base;
        float4 y = tm_get4(os + r * 128u + (lane << 2u)) * scale;
        if (turn_out) y = tm_turn_out(y, sv_sc, lane);
        if constexpr (PICKED) y = tm_pick_post_cap(y, post, cap, extra, base, off);
        *(device float4 *)(out + off) = y;
    }
}

// Writes `vals` in `OUT_ROWS`-row slices with per-SG row/col offsets.
template <bool PICKED, uint OUT_ROWS, uint NSG, typename A, typename V>
static inline void tm_tx_store_ex(
    thread A &acc, thread V &vals, float scale, device const float *sv, ulong sv_off,
    device const float *extra, device float *out, uint n, uint post, float cap, uint turned,
    uint ob, uint r0, uint nr, uint tid, uint row_off, uint col_off, threadgroup float *os,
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
                uint col = col_off + uint(at[0]), row = row_off + uint(at[1]);
                if (row >= r_off && row < r_off + OUT_ROWS) {
                    os[(row - r_off) * 128u + col] = vals[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r_end = min(OUT_ROWS, nr - r_off);
        tm_tx_emit<PICKED, NSG>(
            os, scale, sv_sc, turn_out, extra, out, n, post, cap, ob, r0, r_off, r_end,
            simd, lane, base, row_ids, nullptr, m, ks, p);
    }
}

// Writes `vals` in `OUT_ROWS` slices across 8 simdgroups.
template <bool PICKED, uint OUT_ROWS, typename A, typename V>
static inline void tm_tx_store_ex(
    thread A &acc, thread V &vals, float scale, device const float *sv, ulong sv_off,
    device const float *extra, device float *out, uint n, uint post, float cap, uint turned,
    uint ob, uint r0, uint nr, uint tid, uint col_off, threadgroup float *os,
    threadgroup const uint *row_ids, uint m = 0u, uint ks = 1u, uint p = 0u) {
    tm_tx_store_ex<PICKED, OUT_ROWS, 8u>(
        acc, vals, scale, sv, sv_off, extra, out, n, post, cap, turned,
        ob, r0, nr, tid, 0u, col_off, os, row_ids, m, ks, p);
}

// Writes `vals` in OUT_ROWS-row slices, scaled and rotated.
template <bool PICKED, uint OUT_ROWS = TM_TX_OUT_ROWS, typename A, typename V>
static inline void tm_tx_store(
    thread A &acc, thread V &vals, float scale, device const float *sv, ulong sv_off,
    device const float *extra, device float *out, uint n, uint post, float cap, uint turned,
    uint ob, uint r0, uint nr, uint tid, threadgroup float *os, threadgroup const uint *row_ids,
    uint m = 0u, uint ks = 1u, uint p = 0u, device const uint *row_ids_dev = nullptr) {
    uint simd = tid >> 5u, lane = tid & 31u;
    uint base = (ob << 7u) + (lane << 2u);
    bool turn_out = PICKED || ((turned & 2u) != 0u);
    uint sv_mode = PICKED ? ((turned >> 3u) & 3u) : 0u;
    float4 sv_sc = (PICKED || ((turned & 4u) != 0u))
        ? tm_load_scale4(sv, sv_off + base, sv_mode)
        : float4(1.0f);
    for (uint r_off = 0u; r_off < nr; r_off += OUT_ROWS) {
        tm_tx_slice<OUT_ROWS>(acc, vals, r_off, os);
        uint r_end = min(OUT_ROWS, nr - r_off);
        tm_tx_emit<PICKED>(os, scale, sv_sc, turn_out, extra, out, n, post, cap, ob, r0, r_off,
                           r_end, simd, lane, base, row_ids, row_ids_dev, m, ks, p);
    }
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

#define TM_PICKTX_BODY(BOOK, BM, LUT)                                                            \
    TM_PICKTX_LADDER(TM_PICKTX_DYN_CALL, BOOK, ek, BM, LUT)

#define TM_PICKTX_ONE(NAME, BOOK, BM)                                                            \
    TM_PICKTX_KERNEL(NAME, BOOK, BM, TM_PICKTX_BODY(BOOK, BM, lut_p))

#define TM_PICKTX_SET(TAG, BOOK)                                                                 \
    TM_PICKTX_ONE(tm_picktx16_##TAG##_t, BOOK, 16u)                                              \
    TM_PICKTX_ONE(tm_picktx32_##TAG##_t, BOOK, 32u)                                              \
    TM_PICKTX_ONE(tm_picktx_##TAG##_t, BOOK, 64u)

TM_EACH_PICKED_BOOK(TM_PICKTX_SET)

// Decodes one 64x128 pmul1xf16 trellis block to half or int8.
template <uint K2, uint BOOK, typename E, uint WS>
static inline void tm_deq_body(
    device const uchar *w, device E *out, uint n, uint k, uint2 tg, uint tid,
    threadgroup E *sw_base) {
    uint ob = tg.x >> 1u, half_ob = tg.x & 1u, kb = tg.y;
    if (ob >= (n >> 7u) || kb >= (k >> 7u)) return;
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    uint cg = (half_ob << 2u) + simd;
    uint side = *(device const uint *)(w + 8u);
    device const uchar *base =
        (side & TM_PAGED) ? (w + *(device const ulong *)(w + TM_TABLE)) : (w + TM_HEAD);
    bool input_side = (side & TM_SIDE_MASK) == TM_INPUT_SIDE;
    ulong local = input_side ? (ulong(kb) * (n >> 1u) + ulong(ob) * 64u)
                             : (ulong(ob) * (k >> 1u) + ulong(kb) * 64u);
    device const uint *tiles = (device const uint *)(base + local * ulong(16u * K2));
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint sh = (K2 == 8u) ? 20u : wm.sh, rsh = 32u - sh, rsh3 = 26u - sh;
    uint wrt0 = cc * WS + (rr << 1u);
    uint r_base = (ob << 7u) + (cg << 4u);
    constexpr uint e_per_u4 = 16u / sizeof(E);
    constexpr uint lpr = 64u / e_per_u4;
    constexpr uint r_step = 32u / lpr;
    uint r_off = lane / lpr, c_off = (lane % lpr) * e_per_u4;
    uint ra[4], rb[4], rc[1];
    tm_tx_fetch_chunk<K2, BOOK, 64u, false>(tiles, 0u, cg, lane, wm, ra, rb, rc);
    for (uint c = 0u; c < 2u; c++) {
        tm_tx_decode_chunk<K2, BOOK, E, 64u, WS, false>(
            ra, rb, rc, wm, sh, rsh, rsh3, sw_base, wrt0);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (c == 0u) {
            tm_tx_fetch_chunk<K2, BOOK, 64u, false>(tiles, 1u, cg, lane, wm, ra, rb, rc);
        }
        uint c_base = (kb << 7u) + (c << 6u);
        #pragma unroll
        for (uint ri = 0u; ri < 16u; ri += r_step) {
            uint r = ri + r_off;
            *(device uint4 *)(out + ulong(r_base + r) * k + c_base + c_off) =
                *(threadgroup const uint4 *)(sw_base + r * WS + c_off);
        }
        if (c == 0u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Coalesced k4/k3 pmul1xf16 weight dequantizer to half.
kernel void tm_dequant_f16(
    device const uchar *w [[buffer(0)]], device half *out [[buffer(1)]],
    constant uint &n [[buffer(2)]], constant uint &k [[buffer(3)]],
    constant uint &bits [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup half sw[4][16u * 72u];
    threadgroup half *sw_base = sw[tid >> 5u];
    if (bits == 8u) {
        tm_deq_body<8u, TM_BOOK_PMUL1X_F16, half, 72u>(w, out, n, k, tg, tid, sw_base);
    } else {
        tm_deq_body<6u, TM_BOOK_PMUL1X_F16, half, 72u>(w, out, n, k, tg, tid, sw_base);
    }
}

// Coalesced k4/k3 pmul1xf16 weight dequantizer to int8.
kernel void tm_dequant_i8(
    device const uchar *w [[buffer(0)]], device int8_t *out [[buffer(1)]],
    constant uint &n [[buffer(2)]], constant uint &k [[buffer(3)]],
    constant uint &bits [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup int8_t sw[4][16u * 80u];
    threadgroup int8_t *sw_base = sw[tid >> 5u];
    if (bits == 8u) {
        tm_deq_body<8u, TM_BOOK_PMUL1X_I8, int8_t, 80u>(w, out, n, k, tg, tid, sw_base);
    } else {
        tm_deq_body<6u, TM_BOOK_PMUL1X_I8, int8_t, 80u>(w, out, n, k, tg, tid, sw_base);
    }
}

struct TmDeqTile {
    uint r0;
    uint ob;
    uint k0;
    uint rem_k;
    bool valid;
};

static inline TmDeqTile tm_deq128_tile(uint m, uint n, uint k, uint ks, uint3 tg) {
    uint tiles_m = (m + 127u) >> 7u;
    uint nblk = n >> 7u;
    uint p = tg.y;
    if (tg.x >= tiles_m * nblk || p >= ks) return {0u, 0u, 0u, 0u, false};
    uint band = min((n >= 2u * m) ? tiles_m : 8u, tiles_m);
    uint per_band = band * nblk;
    uint first_m = (tg.x / per_band) * band;
    uint height = min(band, tiles_m - first_m);
    uint in_band = tg.x % per_band;
    uint r0 = (first_m + (in_band % height)) << 7u;
    uint ob = in_band / height;
    uint total = k >> 7u;
    uint base_b = total / ks, rem_b = total % ks;
    uint blocks = base_b + (p < rem_b ? 1u : 0u);
    uint first_b = p * base_b + min(p, rem_b);
    return {r0, ob, first_b << 7u, blocks << 7u, true};
}

template <typename E, typename AccT>
static inline auto tm_deq128_mul(device const E *x, device const E *w, uint k, TmDeqTile dt) {
    using DevT = tensor<device E, dextents<int32_t, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        128, 128, dynamic_length_v<int>, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<DevT, DevT, AccT>();
    DevT ta((device E *)x + ulong(dt.r0) * k + dt.k0,
            dextents<int32_t, 2>(int(dt.rem_k), 128), array<int32_t, 2>({1, int(k)}));
    DevT tb((device E *)w + ulong(dt.ob) * 128ull * k + dt.k0,
            dextents<int32_t, 2>(int(dt.rem_k), 128), array<int32_t, 2>({1, int(k)}));
    op.run(ta, tb, acc);
    return acc;
}

// Barrier-free Metal 4 matmul2d over dequantized half weights.
kernel void tm_densetx_deq128(TM_ARGS) {
    (void)suh; (void)book; (void)bias; (void)bits;
    TmDeqTile dt = tm_deq128_tile(m, n, k, ks, tg);
    if (!dt.valid) return;
    threadgroup float os[16u * 128u];
    auto acc = tm_deq128_mul<half, float>((device const half *)x, (device const half *)w, k, dt);
    tm_tx_store<false, 16u>(
        acc, acc, tm_book_scale<TM_BOOK_PMUL1X_F16>(), svh, 0ull, nullptr, out,
        n, 0u, 0.0f, turned, dt.ob, dt.r0, min(128u, m - dt.r0), tid, os, nullptr, m, ks, tg.y);
}
