// Weight blocks split `p` of `ks` reads for output `ob`.
struct TmWalk {
    uint blocks;
    uint first;
    ulong stride;
    device const uchar *at;
};

// Blocks of matrix `mat` for split `p` and output `ob`.
template <uint K2, uint BOOK>
static inline TmWalk tm_walk_at(
    device const uchar *w, device const uchar *mat, uint n, uint k, uint ks, uint ob, uint p) {
    constexpr ulong tb = 4u * tm_tile_words<K2, BOOK>();
    uint total = k >> 7u;
    uint base_b = total / ks;
    uint rem_b = total % ks;
    uint blocks = base_b + (p < rem_b ? 1u : 0u);
    uint first = p * base_b + min(p, rem_b);
    uint side = *(device const uint *)(w + 8u);
    bool input_side = (side & TM_SIDE_MASK) == TM_INPUT_SIDE;
    ulong local = input_side ? (ulong(first) * (n >> 1u) + ulong(ob) * 64u)
                             : (ulong(ob) * (k >> 1u) + ulong(first) * 64u);
    ulong stride = (input_side ? ulong(n >> 1u) : 64ull) * tb;
    return {blocks, first, stride, mat + local * tb};
}

// Finds the dense matrix after the header or page table.
template <uint K2, uint BOOK>
static inline TmWalk tm_walk(device const uchar *w, uint n, uint k, uint ks, uint ob, uint p) {
    uint side = *(device const uint *)(w + 8u);
    device const uchar *base =
        (side & TM_PAGED) ? (w + *(device const ulong *)(w + TM_TABLE)) : (w + TM_HEAD);
    return tm_walk_at<K2, BOOK>(w, base, n, k, ks, ob, p);
}

// Scales four inputs by `sc`, then rotates by Hadamard.
static inline float4 tm_turn_in(float4 x, float4 sc, uint lane) {
    return tm_wht128(x * sc, lane, TM_INV_SQRT128);
}

// Rotates four outputs by Hadamard, then scales by `sc`.
static inline float4 tm_turn_out(float4 y, float4 sc, uint lane) {
    return tm_wht128(y, lane, TM_INV_SQRT128) * sc;
}

static inline void tm_put4(threadgroup float *dst, float4 v) {
    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
}
static inline void tm_put4(threadgroup half *dst, float4 v) {
    half4 h = half4(v);
    dst[0] = h.x; dst[1] = h.y; dst[2] = h.z; dst[3] = h.w;
}

static inline float4 tm_get4(threadgroup const float *src) {
    return float4(src[0], src[1], src[2], src[3]);
}

static inline void tm_put_swiz(threadgroup half *dst, half4 v) {
    dst[0] = v.x; dst[1] = v.y; dst[4] = v.z; dst[5] = v.w;
}

// Loads packed tile words for lane `lane`.
template <uint K2>
static inline void tm_fetch_tile(
    device const uint *tiles, uint at, uint lane, TmWordMap wm,
    thread uint &a, thread uint &b, thread uint &c) {
    if constexpr (K2 == 8u) {
        a = tiles[at + lane];
    } else {
        a = tiles[at + wm.i0];
        b = tiles[at + wm.i1];
        if constexpr (K2 > 8u) c = (K2 == 12u && (lane & 1u) != 0u) ? 0u : tiles[at + wm.i2];
    }
}

// Decodes fetched tile words into two weight quads.
template <uint K2, uint BOOK, typename V>
static inline void tm_decode_fetched(
    uint a, uint b, uint c, TmWordMap wm, uint sh, uint rsh, uint rsh3,
    thread V &wa, thread V &wb, threadgroup const ushort *lut = nullptr) {
    if constexpr (K2 == 8u) tm_decode_tile<8u, BOOK>(a, wm, wa, wb, lut);
    else tm_decode_words<K2, BOOK>(a, b, sh, rsh, rsh3, wa, wb, lut, (K2 > 8u) ? c : 0u);
}

// Stages four input blocks per barrier, then streams their tiles.
template <uint K2, uint BOOK>
static inline void tm_dec1_run(
    device const float *x, device const float *scale, bool turned, TmWalk walk, TmWordMap wm,
    uint simd, uint lane, threadgroup half xs[4][128], thread float &acc0, thread float &acc1,
    threadgroup const ushort *lut = nullptr) {
    constexpr uint tw = tm_tile_words<K2, BOOK>();
    uint rr = lane & 3u, put = ((lane >> 2u) << 4u) + ((lane & 1u) << 3u) + (lane & 2u);
    uint sh = (K2 == 8u) ? 20u : wm.sh, rsh = 32u - sh, rsh3 = 26u - sh;
    device const uchar *gb = walk.at;
    for (uint c0 = 0u; c0 < walk.blocks; c0 += 4u) {
        uint nb = min(4u, walk.blocks - c0);
        if (c0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd < nb) {
            uint col = ((c0 + simd) << 7u) + (lane << 2u);
            float4 v = *(device const float4 *)(x + col);
            if (turned) v = tm_turn_in(v, *(device const float4 *)(scale + col), lane);
            tm_put_swiz(&xs[simd][put], half4(v));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0u; b < nb; b++) {
            half2 h0 = half2(0.0h), h1 = half2(0.0h);
            device const uint *tiles = (device const uint *)gb;
            uint ra[8], rb[8], rc[K2 > 8u ? 8u : 1u];
            #pragma unroll
            for (uint u = 0u; u < 8u; u++) {
                tm_fetch_tile<K2>(tiles, (u * 8u + simd) * tw, lane, wm, ra[u], rb[u], rc[K2 > 8u ? u : 0u]);
            }
            #pragma unroll
            for (uint u = 0u; u < 8u; u++) {
                half4 wa, wb;
                tm_decode_fetched<K2, BOOK>(ra[u], rb[u], rc[K2 > 8u ? u : 0u], wm, sh, rsh, rsh3, wa, wb, lut);
                half4 xv = *(threadgroup const half4 *)(&xs[b][u * 16u + (rr << 2u)]);
                h0 = fma(xv.xy, wa.xy, fma(xv.zw, wa.zw, h0));
                h1 = fma(xv.xy, wb.xy, fma(xv.zw, wb.zw, h1));
            }
            acc0 += float(h0.x) + float(h0.y);
            acc1 += float(h1.x) + float(h1.y);
            gb += walk.stride;
        }
    }
}

static inline float4 tm_from_bf16_4(ushort4 q) {
    return as_type<float4>(uint4(q) << 16u);
}

static inline ushort4 tm_to_bf16_4(float4 v) {
    uint4 b = as_type<uint4>(v);
    return ushort4((b + 0x7FFFu + ((b >> 16u) & 1u)) >> 16u);
}

static inline ushort tm_to_bf16_1(float v) {
    uint b = as_type<uint>(v);
    return ushort((b + 0x7FFFu + ((b >> 16u) & 1u)) >> 16u);
}

static inline float4 tm_load_x4(device const float *x, ulong off, bool bf16) {
    if (bf16) return tm_from_bf16_4(*(device const ushort4 *)((device const ushort *)x + off));
    return *(device const float4 *)(x + off);
}

static inline void tm_store_y4(device float *out, ulong off, float4 v, bool bf16) {
    if (bf16) *(device ushort4 *)((device ushort *)out + off) = tm_to_bf16_4(v);
    else *(device float4 *)(out + off) = v;
}

// Stages input block `b` for every `step`-th row.
template <uint TM, bool INDEXED, typename E, uint XS_S>
static inline void tm_pf_stage(
    device const float *x, device const float *su, uint k, uint b, uint r0, uint nr,
    uint repeat, bool turned, uint simd, uint step, uint lane,
    threadgroup E xs[TM * 8u][XS_S], threadgroup const uint *row_ids, bool x_bf16 = false) {
    uint col = (b << 7u) + (lane << 2u);
    float4 sc = turned ? *(device const float4 *)(su + col) : float4(1.0f);
    for (uint r = simd; r < TM * 8u; r += step) {
        float4 v = float4(0.0f);
        if (r < nr) {
            uint xr = INDEXED ? (row_ids[r] / repeat) : (r0 + r);
            v = tm_load_x4(x, ulong(xr) * k + col, x_bf16);
            if (turned) v = tm_turn_in(v, sc, lane);
        }
        tm_put4(&xs[r][lane << 2u], v);
    }
}

// Exact erf-GELU matching codegen f_erf_val.
static inline float4 tm_gelu4(float4 x) {
    float4 z = x * 0.7071067811865475f;
    float4 a = abs(z);
    float4 t = 1.0f / (1.0f + 0.3275911f * a);
    float4 p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t
        + 0.254829592f) * t;
    float4 m = 1.0f - p * exp(-(a * a));
    return 0.5f * x * (1.0f + select(m, -m, z < 0.0f));
}

static inline float4 tm_epi_act4(float4 y, uint epi) {
    if (epi & 2u) return tm_gelu4(y);
    if (epi & 4u) {
        float4 u = clamp(0.7978846f * (y + 0.044715f * y * y * y), -8.0f, 8.0f);
        return 0.5f * y * (1.0f + tanh(u));
    }
    return y;
}

// Applies GeGLU, SiLU, or clamped SiLU gated activation.
static inline float4 tm_gated_act(float4 gv, float4 uv, uint act, float cap) {
    if (act == 0u) return tm_epi_act4(gv, 4u) * uv;
    if (act == 2u) {
        float4 g = min(gv, float4(cap));
        return (g / (1.0f + exp(-g))) * clamp(uv, float4(-cap), float4(cap));
    }
    return (gv / (1.0f + exp(-gv))) * uv;
}

// Deterministic left-to-right 4x-unrolled split-K partial sum.
static inline float4 tm_sum_p4(device const float *part, ulong stride, ulong off, uint ks) {
    if (ks == 1u) return *(device const float4 *)(part + off);
    if (ks == 2u) {
        float4 a0 = *(device const float4 *)(part + off);
        float4 a1 = *(device const float4 *)(part + stride + off);
        return a0 + a1;
    }
    if (ks == 3u) {
        float4 a0 = *(device const float4 *)(part + off);
        float4 a1 = *(device const float4 *)(part + stride + off);
        float4 a2 = *(device const float4 *)(part + 2ul * stride + off);
        return (a0 + a1) + a2;
    }
    float4 sum = float4(0.0f);
    uint p = 0u;
    for (; p + 4u <= ks; p += 4u) {
        float4 a0 = *(device const float4 *)(part + ulong(p) * stride + off);
        float4 a1 = *(device const float4 *)(part + ulong(p + 1u) * stride + off);
        float4 a2 = *(device const float4 *)(part + ulong(p + 2u) * stride + off);
        float4 a3 = *(device const float4 *)(part + ulong(p + 3u) * stride + off);
        sum = (((sum + a0) + a1) + a2) + a3;
    }
    for (; p < ks; p++) {
        sum += *(device const float4 *)(part + ulong(p) * stride + off);
    }
    return sum;
}

// Hoisted half4 input transform for prefill.
kernel void tm_turn_in_pf(
    device const float *x [[buffer(0)]], device const float *suh [[buffer(1)]],
    device half4 *out [[buffer(2)]], constant uint &m [[buffer(3)]],
    constant uint &k [[buffer(4)]], constant uint &turned [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint simd = tid >> 5u, lane = tid & 31u, row = tg.y * 8u + simd, blk = tg.x;
    if (blk >= (k >> 7u)) return;
    uint col = (blk << 7u) + (lane << 2u);
    if (row >= m) {
        if (turned & 2u) out[(ulong(row) * k + col) >> 2u] = half4(0.0h);
        return;
    }
    float4 xv = tm_load_x4(x, ulong(row) * k + col, (turned & 4u) != 0u);
    if (turned & 1u) xv = tm_turn_in(xv, *(device const float4 *)(suh + col), lane);
    out[(ulong(row) * k + col) >> 2u] = half4(xv);
}

static inline uint tm_swiz_off(uint lane) {
    return (lane & ~3u) | ((lane & 1u) << 1u) | ((lane >> 1u) & 1u);
}

static inline half4 tm_swiz_half4(float4 xv, uint lane) {
    half2 a0 = half2(half(xv.x), half(xv.y)), a1 = half2(half(xv.z), half(xv.w));
    half2 b0 = as_type<half2>(simd_shuffle_xor(as_type<uint>(a0), ushort(2u)));
    half2 b1 = as_type<half2>(simd_shuffle_xor(as_type<uint>(a1), ushort(2u)));
    return (lane & 2u) ? half4(b1, a1) : half4(a0, b0);
}

// Pre-swizzled half4 input transform for M <= 8 decode.
kernel void tm_turn_in_swiz(
    device const float *x [[buffer(0)]], device const float *suh [[buffer(1)]],
    device half4 *out [[buffer(2)]], constant uint &m [[buffer(3)]],
    constant uint &k [[buffer(4)]], constant uint &turned [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint simd = tid >> 5u, lane = tid & 31u, row = tg.y * 8u + simd, blk = tg.x;
    if (row >= m || blk >= (k >> 7u)) return;
    uint col = (blk << 7u) + (lane << 2u);
    float4 xv = tm_load_x4(x, ulong(row) * k + col, (turned & 4u) != 0u);
    if (turned & 1u) xv = tm_turn_in(xv, *(device const float4 *)(suh + col), lane);
    out[ulong(blk * m + row) * 32u + tm_swiz_off(lane)] = tm_swiz_half4(xv, lane);
}

// Accumulates one tile into half2 decode accumulators.
template <uint M, typename Ptr>
static inline void tm_dec_fma(
    Ptr xb, uint u, half4 wa, half4 wb,
    thread half2 h0[M], thread half2 h1[M]) {
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        half4 xv = xb[r * 32u + (u << 2u)];
        h0[r] = fma(xv.xy, wa.xy, fma(xv.zw, wa.zw, h0[r]));
        h1[r] = fma(xv.xy, wb.xy, fma(xv.zw, wb.zw, h1[r]));
    }
}

// Sums one block of counts, then removes the shared offset.
template <uint K2, uint M, typename Ptr>
static inline void tm_q7x_block(
    device const uchar *gb, Ptr xb, uint simd, uint lane, TmWordMap wm, uint rsh,
    thread float acc0[M], thread float acc1[M]) {
    constexpr uint words = tm_tile_words<K2, TM_BOOK_Q7X>();
    float2 h0[M], h1[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) { h0[r] = float2(0.0f); h1[r] = float2(0.0f); }
    #pragma unroll
    for (uint u = 0u; u < 8u; u++) {
        device const uint *tile = (device const uint *)gb + (u * 8u + simd) * words;
        uint w0 = tile[wm.i0], w1;
        // Four K1 lanes share each word.
        if constexpr (K2 == 4u) w1 = simd_shuffle_rotate_down(w0, ushort(4u));
        else w1 = tile[wm.i1];
        uint4 h = tm_q7x_hashes<K2>(uint(((ulong(w0) << 32u) | ulong(w1)) >> rsh));
        half4 wa = tm_q7x_counts(h.xy), wb = tm_q7x_counts(h.zw);
        #pragma unroll
        for (uint r = 0u; r < M; r++) {
            float4 xv = float4(xb[r * 32u + (u << 2u)]);
            h0[r] = fma(xv.xy, float2(wa.xy), fma(xv.zw, float2(wa.zw), h0[r]));
            h1[r] = fma(xv.xy, float2(wb.xy), fma(xv.zw, float2(wb.zw), h1[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        // Each count is 3 high. Four lanes share the sum.
        float4 xv = float4(xb[r * 32u + (lane & ~3u)]);
        float offset = 0.75f * simd_sum(xv.x + xv.y + xv.z + xv.w);
        acc0[r] += (h0[r].x + h0[r].y) * 0x1p24f - offset;
        acc1[r] += (h1[r].x + h1[r].y) * 0x1p24f - offset;
    }
}

// Extracts raw subnormal sums for K2=6 from two tile words.
__attribute__((always_inline)) static inline void tm_pmul1x_f16_k3_words(
    uint w0, uint w1, uint sh, uint rsh, thread half4 &wa, thread half4 &wb) {
    uint hi = (w0 << sh) | (w1 >> rsh), lo = w1 << sh;
    wa = tm_pmul1x_f16_raw2(hi >> 12u, extract_bits(hi, 6u, 20u));
    wb = tm_pmul1x_f16_raw2(hi & 0xFFFFFu, ((hi << 6u) | (lo >> 26u)) & 0xFFFFFu);
}

template <uint M, typename Ptr>
__attribute__((always_inline)) static inline void tm_pmul1xf16_acc(
    Ptr xb, uint u, half4 wa, half4 wb,
    thread float2 h0[M], thread float2 h1[M], thread float2 sx[M]) {
    float4 fa = float4(wa), fb = float4(wb);
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        float4 fx = float4(xb[r * 32u + (u << 2u)]);
        sx[r] += fx.xy + fx.zw;
        h0[r] = fma(fx.xy, fa.xy, fma(fx.zw, fa.zw, h0[r]));
        h1[r] = fma(fx.xy, fb.xy, fma(fx.zw, fb.zw, h1[r]));
    }
}

// Hoisted-offset subnormal f32 decode block for `pmul1x_f16`.
template <uint K2, uint M, bool INLINE_IN, typename Ptr>
__attribute__((always_inline)) static inline void tm_pmul1xf16_block(
    device const uchar *gb, Ptr xb, uint simd, uint lane, TmWordMap wm,
    uint rsh, uint lswap, uint pswap, thread float acc0[M], thread float acc1[M]) {
    constexpr uint tb = 4u * tm_tile_words<K2, TM_BOOK_PMUL1X_F16>();
    device const uint *tiles = (device const uint *)gb;
    float2 h0[M], h1[M], sx[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        h0[r] = float2(0.0f); h1[r] = float2(0.0f); sx[r] = float2(0.0f);
    }
    if constexpr (K2 == 6u && M <= 2u) {
        uint sh = wm.sh, o0 = simd * 24u + wm.i0, o1 = simd * 24u + wm.i1;
        for (uint u = 0u; u < 8u; u += 2u) {
            uint off = u * 192u;
            uint a0 = tiles[off + o0], a1 = tiles[off + o1];
            uint b0 = tiles[off + 192u + o0], b1 = tiles[off + 192u + o1];
            half4 wa, wb;
            tm_pmul1x_f16_k3_words(a0, a1, sh, rsh, wa, wb);
            tm_pmul1xf16_acc<M>(xb, u, wa, wb, h0, h1, sx);
            tm_pmul1x_f16_k3_words(b0, b1, sh, rsh, wa, wb);
            tm_pmul1xf16_acc<M>(xb, u + 1u, wa, wb, h0, h1, sx);
        }
    } else {
        constexpr uint BATCH = (K2 == 8u && M <= 2u) ? 4u
                             : (K2 == 8u && M <= 4u) ? 2u : 1u;
        for (uint u = 0u; u < 8u; u += BATCH) {
            uint raw[BATCH];
            #pragma unroll
            for (uint b = 0u; b < BATCH; b++) {
                raw[b] = (K2 == 8u) ? tiles[((u + b) * 8u + simd) * 32u + lane] : 0u;
            }
            #pragma unroll
            for (uint b = 0u; b < BATCH; b++) {
                half4 wa, wb;
                tm_pmul1x_f16_tile_raw<K2>(
                    gb + ((u + b) * 8u + simd) * tb, raw[b], wm, rsh, lswap, pswap, wa, wb);
                tm_pmul1xf16_acc<M>(xb, u + b, wa, wb, h0, h1, sx);
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        float off = (sx[r].x + sx[r].y) * 0.99609375f;
        acc0[r] += (h0[r].x + h0[r].y) * 0x1p15f - off;
        acc1[r] += (h1[r].x + h1[r].y) * 0x1p15f - off;
    }
}

template <uint K2, uint BOOK, uint M, uint PREFETCH = 0u, bool INLINE_IN = false, typename Ptr = threadgroup const half4 *>
__attribute__((always_inline)) static inline void tm_dec_block(
    device const uchar *gb, Ptr xb, uint simd, uint lane, TmWordMap wm,
    uint rsh, uint lswap, uint pswap, threadgroup ushort *mul1_lut,
    thread float acc0[M], thread float acc1[M]) {
    if constexpr (BOOK == TM_BOOK_Q7X) {
        tm_q7x_block<K2, M>(gb, xb, simd, lane, wm, rsh, acc0, acc1);
        return;
    }
    if constexpr (BOOK == TM_BOOK_PMUL1X_F16 && M <= 4u) {
        tm_pmul1xf16_block<K2, M, INLINE_IN>(gb, xb, simd, lane, wm, rsh, lswap, pswap, acc0, acc1);
        return;
    }
    constexpr uint tb = 4u * tm_tile_words<K2, BOOK>();
    half2 h0[M], h1[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) { h0[r] = half2(0.0h); h1[r] = half2(0.0h); }
    if constexpr (tm_is_pair(BOOK) && K2 == 6u && (PREFETCH != 0u || M <= 2u)) {
        constexpr uint CHUNK = (PREFETCH == 4u || (PREFETCH == 48u && M >= 3u)) ? 4u : 8u;
        uint rsh3 = 26u - wm.sh;
        for (uint u0 = 0u; u0 < 8u; u0 += CHUNK) {
            uint w0[CHUNK], w1[CHUNK];
            #pragma unroll
            for (uint j = 0u; j < CHUNK; j++) {
                device const uint *t32 = (device const uint *)(gb + ((u0 + j) * 8u + simd) * tb);
                w0[j] = t32[wm.i0]; w1[j] = t32[wm.i1];
            }
            #pragma unroll
            for (uint j = 0u; j < CHUNK; j++) {
                uint hi = (w0[j] << wm.sh) | (w1[j] >> rsh), lo = extract_bits(w1[j], rsh3, 6u);
                half4 wa, wb; tm_decode_pmcgx_hilo<6u, BOOK>(hi, lo, wa, wb);
                tm_dec_fma<M>(xb, u0 + j, wa, wb, h0, h1);
            }
        }
    } else if constexpr (tm_is_pair(BOOK) && K2 == 4u && M <= 2u) {
        #pragma unroll
        for (uint u = 0u; u < 8u; u++) {
            uint hi, lo; half4 wa, wb;
            tm_load_pmcgx_hilo<4u>(gb + (u * 8u + simd) * tb, wm, rsh, lswap, pswap, hi, lo);
            tm_decode_pmcgx_hilo<4u, BOOK>(hi, lo, wa, wb);
            tm_dec_fma<M>(xb, u, wa, wb, h0, h1);
        }
    } else if constexpr (tm_is_pair(BOOK) && K2 == 4u && M == 3u) {
        #pragma unroll(4)
        for (uint u = 0u; u < 8u; u++) {
            uint hi, lo; half4 wa, wb;
            tm_load_pmcgx_hilo<4u>(gb + (u * 8u + simd) * tb, wm, rsh, lswap, pswap, hi, lo);
            tm_decode_pmcgx_hilo<4u, BOOK>(hi, lo, wa, wb);
            tm_dec_fma<3u>(xb, u, wa, wb, h0, h1);
        }
    } else if constexpr (K2 == 8u) {
        device const uint *tiles = (device const uint *)gb;
        constexpr uint CHUNK = (M <= 4u) ? 8u : 4u;
        for (uint u0 = 0u; u0 < 8u; u0 += CHUNK) {
            uint rw[CHUNK];
            #pragma unroll
            for (uint j = 0u; j < CHUNK; j++) rw[j] = tiles[((u0 + j) * 8u + simd) * 32u + lane];
            #pragma unroll
            for (uint j = 0u; j < CHUNK; j++) {
                half4 wa, wb; tm_decode_tile<8u, BOOK>(rw[j], wm, wa, wb, mul1_lut);
                tm_dec_fma<M>(xb, u0 + j, wa, wb, h0, h1);
            }
        }
    } else {
        #pragma unroll(4)
        for (uint u = 0u; u < 8u; u++) {
            half4 wa, wb;
            tm_decode_tile_direct<K2, BOOK>(gb + (u * 8u + simd) * tb, wm, rsh, lswap, pswap, wa, wb,
                (BOOK == TM_BOOK_MUL1) ? mul1_lut : nullptr);
            tm_dec_fma<M>(xb, u, wa, wb, h0, h1);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < M; r++) { acc0[r] += float(h0[r].x) + float(h0[r].y); acc1[r] += float(h1[r].x) + float(h1[r].y); }
}

// Low-register decode for M in 1..=8.
template <uint K2, uint BOOK, uint M, bool INLINE_IN = false, bool SPLIT_ONLY = false, uint OS_ROWS = 4u>
static inline void tm_decM_swiz_body(
    device const half4 *xh4, device const uchar *w, device const float *svh,
    device const float *bias, device float *out,
    uint n, uint k, uint ks, uint turned, uint tg_x, uint tid,
    threadgroup float (*os)[128],
    threadgroup ushort *mul1_lut = nullptr, device const float *suh = nullptr) {
    uint nblk = n >> 7u, ob = tg_x % nblk, p = tg_x / nblk;
    if (ob >= nblk || p >= ks) return;
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = tm_walk<K2, BOOK>(w, n, k, ks, ob, p);
    bool turn_out = (turned & 2u) != 0u, scale_out = (turned & 4u) != 0u;
    device const uchar *gb = walk.at;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint rsh = 32u - wm.sh, lswap = lane ^ 1u, pswap = ((lane + 31u) & 31u) ^ 1u;
    if constexpr (BOOK == TM_BOOK_MUL1 && M == 8u) {
        if (mul1_lut) { tm_load_mul1_lut(mul1_lut, tid); threadgroup_barrier(mem_flags::mem_threadgroup); }
    }
    float acc0[M], acc1[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    if constexpr (INLINE_IN) {
        threadgroup half4 *xs = (threadgroup half4 *)&os[0][0];
        constexpr uint CB = (OS_ROWS == 8u)
            ? ((M == 1u) ? 16u : ((M == 2u) ? 8u : ((M <= 4u) ? 4u : 2u)))
            : ((M == 1u) ? 8u : ((M == 2u) ? 4u : ((M <= 4u) ? 2u : 1u)));
        bool turn_in = (turned & 1u) != 0u, x_bf16 = (turned & 256u) != 0u;
        uint sw_off = tm_swiz_off(lane);
        for (uint c0 = 0u; c0 < walk.blocks; c0 += CB) {
            uint nb = min(CB, walk.blocks - c0);
            if (c0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = simd; s < nb * M; s += 8u) {
                uint db = s / M, r = s - db * M, col = ((walk.first + c0 + db) << 7u) + (lane << 2u);
                float4 xv = tm_load_x4((device const float *)xh4, ulong(r) * k + col, x_bf16);
                if (turn_in) xv = tm_turn_in(xv, *(device const float4 *)(suh + col), lane);
                xs[s * 32u + sw_off] = tm_swiz_half4(xv, lane);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint db = 0u; db < nb; db++) {
                tm_dec_block<K2, BOOK, M, 0u, true>(gb, xs + db * M * 32u + rr, simd, lane, wm, rsh, lswap, pswap, mul1_lut, acc0, acc1);
                gb += walk.stride;
            }
        }
    } else {
        for (uint b = 0u; b < walk.blocks; b++) {
            tm_dec_block<K2, BOOK, M, 0u, false>(gb, xh4 + ulong((walk.first + b) * M) * 32u + rr, simd, lane, wm, rsh, lswap, pswap, mul1_lut, acc0, acc1);
            gb += walk.stride;
        }
    }

    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        acc0[r] += simd_shuffle_xor(acc0[r], ushort(1u)); acc0[r] += simd_shuffle_xor(acc0[r], ushort(2u));
        acc1[r] += simd_shuffle_xor(acc1[r], ushort(1u)); acc1[r] += simd_shuffle_xor(acc1[r], ushort(2u));
        acc0[r] *= tm_book_scale<BOOK>(); acc1[r] *= tm_book_scale<BOOK>();
    }
    uint lcol = (simd << 4u) + cc;
    if constexpr (SPLIT_ONLY) {
        (void)svh; (void)bias; (void)turn_out; (void)scale_out;
        if (rr == 0u) {
            device float *pp = out + (ulong(ob) * ks + p) * M * 128u;
            #pragma unroll
            for (uint r = 0u; r < M; r++) {
                pp[ulong(r) * 128u + lcol] = acc0[r];
                pp[ulong(r) * 128u + lcol + 8u] = acc1[r];
            }
        }
        return;
    }
    uint epi = (turned >> 4u) & 7u;
    bool y_bf16 = (turned & 512u) != 0u;
    bool bias_bf16 = (turned & 1024u) != 0u;
    if (ks > 1u) {
        if (rr == 0u) {
            device float *pp = out + (ulong(ob) * ks + p) * M * 128u;
            #pragma unroll
            for (uint r = 0u; r < M; r++) { pp[ulong(r) * 128u + lcol] = acc0[r]; pp[ulong(r) * 128u + lcol + 8u] = acc1[r]; }
        }
    } else if (!turn_out) {
        if (rr == 0u) {
            uint c0 = (ob << 7u) + lcol, c1 = c0 + 8u;
            float b0 = (epi & 1u) ? (bias_bf16 ? as_type<float>(uint(((device const ushort *)bias)[c0]) << 16u) : bias[c0]) : 0.0f;
            float b1 = (epi & 1u) ? (bias_bf16 ? as_type<float>(uint(((device const ushort *)bias)[c1]) << 16u) : bias[c1]) : 0.0f;
            #pragma unroll
            for (uint r = 0u; r < M; r++) {
                float4 v = tm_epi_act4(float4(acc0[r] + b0, acc1[r] + b1, 0.0f, 0.0f), epi);
                if (y_bf16) {
                    device ushort *obuf = (device ushort *)out;
                    obuf[ulong(r) * n + c0] = tm_to_bf16_1(v.x); obuf[ulong(r) * n + c1] = tm_to_bf16_1(v.y);
                } else { out[ulong(r) * n + c0] = v.x; out[ulong(r) * n + c1] = v.y; }
            }
        }
    } else {
        if constexpr (INLINE_IN) threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint OS_R = (M < 4u) ? M : 4u;
        uint base = (ob << 7u) + (lane << 2u);
        float4 sc = (scale_out && simd < OS_R) ? *(device const float4 *)(svh + base) : float4(1.0f);
        float4 b4 = ((epi & 1u) && simd < OS_R) ? tm_load_x4(bias, base, bias_bf16) : float4(0.0f);
        #pragma unroll
        for (uint r0 = 0u; r0 < M; r0 += OS_R) {
            if (r0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (rr == 0u) {
                #pragma unroll
                for (uint dr = 0u; dr < OS_R; dr++) if (r0 + dr < M) {
                    os[dr][lcol] = acc0[r0 + dr]; os[dr][lcol + 8u] = acc1[r0 + dr];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd < OS_R && r0 + simd < M) {
                float4 y = tm_turn_out(tm_get4(&os[simd][lane << 2u]), sc, lane);
                tm_store_y4(out, ulong(r0 + simd) * n + base, tm_epi_act4(y + b4, epi), y_bf16);
            }
        }
    }
}

// Stages one tile and runs 8x8 MMA substeps.
template <uint TM, uint WS_STRIDE, uint XS_STRIDE>
static inline void tm_pf_mma_step(
    threadgroup half *wown, uint wt0, uint wt1, half4 wa, half4 wb,
    threadgroup const half *xs, uint u, thread simdgroup_float8x8 acc[TM][2]) {
    *(threadgroup half2 *)(wown + wt0) = wa.xy;
    *(threadgroup half2 *)(wown + wt0 + 8u) = wa.zw;
    *(threadgroup half2 *)(wown + wt1) = wb.xy;
    *(threadgroup half2 *)(wown + wt1 + 8u) = wb.zw;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint k8 = 0u; k8 < 16u; k8 += 8u) {
        simdgroup_half8x8 tb0, tb1, ta_cur, ta_nxt;
        simdgroup_load(tb0, wown + k8, WS_STRIDE, ulong2(0ul), true);
        simdgroup_load(tb1, wown + 8u * WS_STRIDE + k8, WS_STRIDE, ulong2(0ul), true);
        threadgroup const half *xp = xs + u * 16u + k8;
        simdgroup_load(ta_cur, xp, XS_STRIDE);
        #pragma unroll
        for (uint tm = 0u; tm < TM; tm++) {
            if (tm + 1u < TM) simdgroup_load(ta_nxt, xp + ((tm + 1u) * 8u) * XS_STRIDE, XS_STRIDE);
            simdgroup_multiply_accumulate(acc[tm][0], ta_cur, tb0, acc[tm][0]);
            simdgroup_multiply_accumulate(acc[tm][1], ta_cur, tb1, acc[tm][1]);
            ta_cur = ta_nxt;
        }
    }
}

// Runs `NU` decoded weight tiles against staged `xs`.
template <uint K2, uint BOOK, uint TM, uint XS_S, uint NU>
static inline void tm_pf_kchunk(
    device const uchar *gb, uint u0, uint simd, uint lane, TmWordMap wm,
    uint rsh, uint lswap, uint pswap, threadgroup half *wown, uint wt0, uint wt1,
    threadgroup const half *xs, thread simdgroup_float8x8 acc[TM][2]) {
    constexpr uint tb = 4u * tm_tile_words<K2, BOOK>();
    if constexpr (K2 == 8u && TM <= 2u) {
        device const uint *tiles = (device const uint *)gb;
        uint rw[NU];
        #pragma unroll
        for (uint j = 0u; j < NU; j++) rw[j] = tiles[((u0 + j) * 8u + simd) * 32u + lane];
        #pragma unroll
        for (uint j = 0u; j < NU; j++) {
            half4 wa, wb;
            tm_decode_tile<8u, BOOK>(rw[j], wm, wa, wb);
            tm_pf_mma_step<TM, TM_PF_WS_STRIDE, XS_S>(wown, wt0, wt1, wa, wb, xs, j, acc);
        }
    } else if constexpr (K2 == 8u) {
        device const uint *tiles = (device const uint *)gb;
        uint rw = tiles[(u0 * 8u + simd) * 32u + lane];
        for (uint j = 0u; j < NU; j++) {
            uint rw_nxt = (j + 1u < NU) ? tiles[((u0 + j + 1u) * 8u + simd) * 32u + lane] : 0u;
            half4 wa, wb;
            tm_decode_tile<8u, BOOK>(rw, wm, wa, wb);
            tm_pf_mma_step<TM, TM_PF_WS_STRIDE, XS_S>(wown, wt0, wt1, wa, wb, xs, j, acc);
            rw = rw_nxt;
        }
    } else {
        for (uint j = 0u; j < NU; j++) {
            half4 wa, wb;
            tm_decode_tile_direct<K2, BOOK>(gb + ((u0 + j) * 8u + simd) * tb, wm, rsh, lswap, pswap, wa, wb);
            tm_pf_mma_step<TM, TM_PF_WS_STRIDE, XS_S>(wown, wt0, wt1, wa, wb, xs, j, acc);
        }
    }
}

template <uint TM> static inline void tm_zero_acc(thread simdgroup_float8x8 acc[TM][2]) {
    for (uint tm = 0u; tm < TM; tm++) acc[tm][0] = acc[tm][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
}
// Accumulates the K-loop for dense prefill matmul.
template <uint K2, uint BOOK, uint TM, bool HALF_IN, uint XS_S>
static inline void tm_pf_dense_loop(
    device const float *x, device const uchar *w, device const float *suh,
    uint n, uint k, uint ks, uint turned, uint ob, uint p, uint r0, uint nr,
    uint simd, uint lane, threadgroup half xs[TM * 8u][XS_S],
    threadgroup half ws[8][16 * TM_PF_WS_STRIDE], thread simdgroup_float8x8 acc[TM][2]) {
    constexpr uint bm = TM * 8u;
    uint cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = tm_walk<K2, BOOK>(w, n, k, ks, ob, p);
    bool turn_in = !HALF_IN && ((turned & 1u) != 0u);
    device const uchar *gb = walk.at;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint rsh = 32u - wm.sh, lswap = lane ^ 1u, pswap = ((lane + 31u) & 31u) ^ 1u;
    tm_zero_acc<TM>(acc);
    uint wt0 = cc * TM_PF_WS_STRIDE + (rr << 1u), wt1 = (cc + 8u) * TM_PF_WS_STRIDE + (rr << 1u);
    threadgroup half *wown = ws[simd];

    for (uint b = 0u; b < walk.blocks; b++) {
        uint kb = walk.first + b;
        if constexpr (HALF_IN && XS_S < 128u) {
            device const half *xh = (device const half *)x;
            uint r_off = lane >> 3u, c_off = (lane & 7u) << 3u;
            for (uint kh = 0u; kh < 2u; kh++) {
                if (b > 0u || kh > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                uint col = (kb << 7u) + (kh << 6u) + c_off;
                for (uint r = simd * 4u + r_off; r < bm; r += 32u)
                    *(threadgroup uint4 *)(&xs[r][c_off]) =
                        (r < nr) ? *(device const uint4 *)(xh + ulong(r0 + r) * k + col) : uint4(0u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                tm_pf_kchunk<K2, BOOK, TM, XS_S, 4u>(
                    gb, kh * 4u, simd, lane, wm, rsh, lswap, pswap, wown, wt0, wt1, &xs[0][0], acc);
            }
        } else {
            if (b > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if constexpr (HALF_IN) {
                device const half *xh = (device const half *)x;
                uint col = (kb << 7u) + (lane << 2u);
                for (uint r = simd; r < bm; r += 8u)
                    *(threadgroup half4 *)(&xs[r][lane << 2u]) =
                        (r < nr) ? *(device const half4 *)(xh + ulong(r0 + r) * k + col) : half4(0.0h);
            } else {
                tm_pf_stage<TM, false, half, XS_S>(
                    x, suh, k, kb, r0, nr, 1u, turn_in, simd, 8u, lane, xs, nullptr, (turned & 256u) != 0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tm_pf_kchunk<K2, BOOK, TM, XS_S, 8u>(
                gb, 0u, simd, lane, wm, rsh, lswap, pswap, wown, wt0, wt1, &xs[0][0], acc);
        }
        gb += walk.stride;
    }
}
// Stores dense prefill accumulators (`MODE`: 0=full, 1=plain, 2=geglu_rot).
template <uint BOOK, uint TM, bool HALF_IN, uint MODE>
static inline void tm_pf_store(
    threadgroup float *os, thread simdgroup_float8x8 acc[TM][2], device const float *suh,
    device const float *svh, device const float *bias, device float *out,
    uint m, uint n, uint ks, uint ob, uint p, uint r0, uint nr,
    uint simd, uint lane, uint turned) {
    uint base = (ob << 7u) + (lane << 2u);
    bool turn_out = (turned & 2u) != 0u, y_bf16 = (turned & 512u) != 0u;
    float4 sc = ((turned & 4u) != 0u) ? *(device const float4 *)(svh + base) : float4(1.0f);
    constexpr uint STEP = (HALF_IN && TM == 8u) ? 2u : 1u;
    bool rot_out = (MODE == 0u) && HALF_IN && ((turned & 128u) != 0u);
    bool mul_other = (MODE == 0u) && ((turned & 2048u) != 0u);
    uint epi = (MODE == 0u) ? ((turned >> 4u) & 7u) : 0u;
    float4 b4 = (MODE == 0u && (epi & 1u)) ? tm_load_x4(bias, base, (turned & 1024u) != 0u) : float4(0.0f);
    float4 sn = (MODE == 2u || rot_out) ? *(device const float4 *)(suh + base) : float4(1.0f);
    for (uint tm = 0u; tm < TM; tm += STEP) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint d = 0u; d < STEP; d++) {
            simdgroup_store(acc[tm + d][0], os + (d * 8u) * 128u + simd * 16u, 128u);
            simdgroup_store(acc[tm + d][1], os + (d * 8u) * 128u + simd * 16u + 8u, 128u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint d = 0u; d < STEP; d++) {
            uint r = (tm + d) * 8u + simd;
            if (r < nr) {
                float4 y = tm_get4(os + (d * 8u + simd) * 128u + (lane << 2u)) * tm_book_scale<BOOK>();
                if constexpr (MODE == 2u) {
                    if (turn_out) y = tm_turn_out(y, sc, lane);
                    ulong off = ulong(r0 + r) * n + base;
                    float4 uv = tm_load_x4(bias, off, (turned & 1024u) != 0u);
                    float4 u = clamp(0.7978846f * (y + 0.044715f * y * y * y), -8.0f, 8.0f);
                    float4 v = tm_turn_in((0.5f * y * (1.0f + tanh(u))) * uv, sn, lane);
                    *(device half4 *)((device half *)out + off) = half4(v);
                } else if (ks > 1u) {
                    *(device float4 *)(out + (ulong(ob) * ks + p) * m * 128u
                        + ulong(r0 + r) * 128u + (lane << 2u)) = y;
                } else {
                    if (turn_out) y = tm_turn_out(y, sc, lane);
                    if constexpr (MODE == 1u) {
                        tm_store_y4(out, ulong(r0 + r) * n + base, y, y_bf16);
                    } else {
                        float4 v = tm_epi_act4(y + b4, epi);
                        if (mul_other) v *= tm_load_x4(bias, ulong(r0 + r) * n + base, (turned & 1024u) != 0u);
                        if (rot_out) {
                            v = tm_turn_in(v, sn, lane);
                            *(device half4 *)((device half *)out + ulong(r0 + r) * n + base) = half4(v);
                        } else {
                            tm_store_y4(out, ulong(r0 + r) * n + base, v, y_bf16);
                        }
                    }
                }
            }
        }
    }
}
#define TM_PF_RUN(K2, BOOK, TM, HI, MODE) { \
        constexpr uint bm = (TM) * 8u; \
        uint nblk = n >> 7u, ob = tg.x % nblk, p = tg.x / nblk, r0 = tg.y * bm; \
        if (ob >= nblk || p >= ks || r0 >= m) return; \
        uint nr = min(bm, m - r0), simd = tid >> 5u, lane = tid & 31u; \
        tm_pf_dense_loop<K2, BOOK, TM, HI, xs_s>( \
            x, w, suh, n, k, ks, turned, ob, p, r0, nr, simd, lane, sh.mm.xs, sh.mm.ws, acc); \
        tm_pf_store<BOOK, TM, HI, MODE>( \
            &sh.os[0][0], acc, suh, svh, bias, out, m, n, ks, ob, p, r0, nr, simd, lane, turned); \
    }

#define TM_ARGS \
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]], \
    device const float *suh [[buffer(2)]], device const float *svh [[buffer(3)]], \
    device float *out [[buffer(4)]], constant uint &m [[buffer(5)]], \
    constant uint &n [[buffer(6)]], constant uint &k [[buffer(7)]], \
    constant uint &ks [[buffer(8)]], constant uint &bits [[buffer(9)]], \
    constant uint &book [[buffer(10)]], constant uint &turned [[buffer(11)]], \
    device const float *bias [[buffer(12)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]

#define TM_DEC_DEF(NAME, K, BOOK, M) \
    kernel void NAME(TM_ARGS) { \
        (void)m; (void)bits; (void)book; \
        threadgroup float os[4][128]; \
        threadgroup ushort lut[((BOOK) == TM_BOOK_MUL1 && (M) == 8u) ? 1024u : 1u]; \
        tm_decM_swiz_body<K, BOOK, M, true>((device const half4 *)x, w, svh, bias, out, n, k, ks, turned, tg.x, tid, os, \
            ((BOOK) == TM_BOOK_MUL1 && (M) == 8u) ? lut : nullptr, suh); \
    }

#define TM_DEC_SK(NAME, K, BOOK, M) \
    kernel void NAME(TM_ARGS) { \
        (void)m; (void)bits; (void)book; (void)svh; (void)bias; \
        constexpr uint OSR = ((M) >= 5u) ? 8u : 4u; \
        threadgroup float os[OSR][128]; \
        tm_decM_swiz_body<K, BOOK, M, true, true, OSR>((device const half4 *)x, w, svh, bias, out, n, k, ks, turned, tg.x, tid, os, nullptr, suh); \
    }
#define TM_DEC_NI(NAME, K, BOOK, M) \
    kernel void NAME(TM_ARGS) { \
        (void)m; (void)bits; (void)book; (void)svh; (void)bias; \
        tm_decM_swiz_body<K, BOOK, M, false, true>((device const half4 *)x, w, svh, bias, out, n, k, ks, turned, tg.x, tid, nullptr, nullptr, suh); \
    }
#define TM_DEC_SK_SET(PFX, KN, K2, BOOK) \
    TM_DEC_SK(tm_##PFX##_##KN##_d1_sk, K2, BOOK, 1u) \
    TM_DEC_SK(tm_##PFX##_##KN##_d2_sk, K2, BOOK, 2u) \
    TM_DEC_SK(tm_##PFX##_##KN##_d3_sk, K2, BOOK, 3u) \
    TM_DEC_SK(tm_##PFX##_##KN##_d4_sk, K2, BOOK, 4u) \
    TM_DEC_NI(tm_##PFX##_##KN##_d1_ni, K2, BOOK, 1u) \
    TM_DEC_NI(tm_##PFX##_##KN##_d2_ni, K2, BOOK, 2u) \
    TM_DEC_NI(tm_##PFX##_##KN##_d3_ni, K2, BOOK, 3u) \
    TM_DEC_NI(tm_##PFX##_##KN##_d4_ni, K2, BOOK, 4u)
#define TM_DEC_SK_HI(PFX, KN, K2, BOOK) \
    TM_DEC_SK(tm_##PFX##_##KN##_d5_sk, K2, BOOK, 5u) \
    TM_DEC_SK(tm_##PFX##_##KN##_d6_sk, K2, BOOK, 6u) \
    TM_DEC_SK(tm_##PFX##_##KN##_d7_sk, K2, BOOK, 7u) \
    TM_DEC_SK(tm_##PFX##_##KN##_d8_sk, K2, BOOK, 8u) \
    TM_DEC_NI(tm_##PFX##_##KN##_d5_ni, K2, BOOK, 5u) \
    TM_DEC_NI(tm_##PFX##_##KN##_d6_ni, K2, BOOK, 6u) \
    TM_DEC_NI(tm_##PFX##_##KN##_d7_ni, K2, BOOK, 7u) \
    TM_DEC_NI(tm_##PFX##_##KN##_d8_ni, K2, BOOK, 8u)

TM_DEC_SK_SET(pmul1xf16, k3, 6u, TM_BOOK_PMUL1X_F16)
TM_DEC_SK_SET(pmul1xf16, k4, 8u, TM_BOOK_PMUL1X_F16)
TM_DEC_SK_HI(pmul1xf16, k4, 8u, TM_BOOK_PMUL1X_F16)

#define TM_PF_SH(TM, HI) \
    constexpr uint xs_s = ((HI) && ((TM) == 8u || (TM) == 3u)) ? 72u : TM_XS_STRIDE; \
    simdgroup_float8x8 acc[TM][2]; \
    threadgroup union { \
        struct { half xs[(TM) * 8u][xs_s]; half ws[8][16 * TM_PF_WS_STRIDE]; } mm; \
        float os[((HI) && (TM) == 8u) ? 16u : 8u][128]; \
    } sh;

#define TM_PF_MODE(NAME, K2, BOOK, TM, HI, MODE) \
    kernel void NAME(TM_ARGS) { (void)bits; (void)book; TM_PF_SH(TM, HI) TM_PF_RUN(K2, BOOK, TM, HI, MODE) }
#define TM_PF_DEF(NAME, K2, BOOK, TM, HI) TM_PF_MODE(NAME, K2, BOOK, TM, HI, 0u)
#define TM_PF_PLAIN(NAME, K2, BOOK, TM, HI) TM_PF_MODE(NAME, K2, BOOK, TM, HI, 1u)

TM_PF_PLAIN(tm_pmul1xf16_k3_pf24, 6u, TM_BOOK_PMUL1X_F16, 3u, true)
TM_PF_PLAIN(tm_pmul1xf16_k4_pf24, 8u, TM_BOOK_PMUL1X_F16, 3u, true)

// One book and width: decode `d1..d8`, prefill `pf16..pf64`.
#define TM_DENSE_SET(PFX, KN, K2, BOOK) \
    TM_DEC_DEF(tm_##PFX##_##KN##_d1, K2, BOOK, 1u) TM_DEC_DEF(tm_##PFX##_##KN##_d2, K2, BOOK, 2u) \
    TM_DEC_DEF(tm_##PFX##_##KN##_d3, K2, BOOK, 3u) TM_DEC_DEF(tm_##PFX##_##KN##_d4, K2, BOOK, 4u) \
    TM_DEC_DEF(tm_##PFX##_##KN##_d5, K2, BOOK, 5u) TM_DEC_DEF(tm_##PFX##_##KN##_d6, K2, BOOK, 6u) \
    TM_DEC_DEF(tm_##PFX##_##KN##_d7, K2, BOOK, 7u) TM_DEC_DEF(tm_##PFX##_##KN##_d8, K2, BOOK, 8u) \
    TM_PF_DEF(tm_##PFX##_##KN##_pf16, K2, BOOK, 2u, false) \
    TM_PF_DEF(tm_##PFX##_##KN##_pf32, K2, BOOK, 4u, true) \
    TM_PF_PLAIN(tm_##PFX##_##KN##_pf64, K2, BOOK, 8u, true)
#define TM_DENSE_BOOK(PFX, BOOK) \
    TM_DENSE_SET(PFX, k2, 4u, BOOK) TM_DENSE_SET(PFX, k3, 6u, BOOK) TM_DENSE_SET(PFX, k4, 8u, BOOK)
TM_DENSE_BOOK(mcg, TM_BOOK_MCG) TM_DENSE_BOOK(mul1, TM_BOOK_MUL1)
TM_DENSE_BOOK(pmcgx, TM_BOOK_PMCGX) TM_DENSE_BOOK(pmul1xf16, TM_BOOK_PMUL1X_F16)
TM_DENSE_SET(pmul1xf16, k2p5, 5u, TM_BOOK_PMUL1X_F16)
TM_DENSE_SET(m1f, k6, 12u, TM_BOOK_MUL1_F16)

#define TM_DISPATCH_K2(BOOK, VAL, CALL, ...) \
    if constexpr ((BOOK) == TM_BOOK_Q7X) { \
        if ((VAL) == 3u) { CALL(3u, BOOK, __VA_ARGS__); } \
        else if ((VAL) == 4u) { CALL(4u, BOOK, __VA_ARGS__); } \
        else { CALL(5u, BOOK, __VA_ARGS__); } \
    } else if ((VAL) == 4u) { CALL(4u, BOOK, __VA_ARGS__); } \
    else if ((VAL) == 6u) { CALL(6u, BOOK, __VA_ARGS__); } \
    else if ((VAL) == 8u) { CALL(8u, BOOK, __VA_ARGS__); } \
    else { \
        if constexpr (tm_is_pair(BOOK)) { \
            if ((VAL) == 3u) { CALL(3u, BOOK, __VA_ARGS__); } \
            else if ((VAL) == 5u) { CALL(5u, BOOK, __VA_ARGS__); } \
            else { if constexpr ((BOOK) == TM_BOOK_PMUL1X_F16 || (BOOK) == TM_BOOK_PMUL1X_I8) { CALL(9u, BOOK, __VA_ARGS__); } } \
        } else if constexpr ((BOOK) == TM_BOOK_MUL1_F16 || (BOOK) == TM_BOOK_MUL1_I8) { \
            if ((VAL) == 10u) { CALL(10u, BOOK, __VA_ARGS__); } \
            else { CALL(12u, BOOK, __VA_ARGS__); } \
        } \
    }

// Calls `X(tag, book)` for each book of the rotated kernels.
#define TM_EACH_BOOK(X) \
    X(mcg, TM_BOOK_MCG) X(mul1, TM_BOOK_MUL1) X(pmcgx, TM_BOOK_PMCGX) \
    X(pmul1x, TM_BOOK_PMUL1X) X(pmul1xf16, TM_BOOK_PMUL1X_F16)

// The same, plus the books that only experts use.
#define TM_EACH_PICKED_BOOK(X) TM_EACH_BOOK(X) X(mul1f16, TM_BOOK_MUL1_F16) X(q7x, TM_BOOK_Q7X)

#define TM_BOOK_SWITCH(CALL, ...) \
    if (book == TM_BOOK_PMCGX) { CALL(TM_BOOK_PMCGX, __VA_ARGS__) } \
    else if (book == TM_BOOK_PMUL1X) { CALL(TM_BOOK_PMUL1X, __VA_ARGS__) } \
    else if (book == TM_BOOK_PMUL1X_F16) { CALL(TM_BOOK_PMUL1X_F16, __VA_ARGS__) } \
    else if (book == TM_BOOK_MUL1) { CALL(TM_BOOK_MUL1, __VA_ARGS__) } \
    else { CALL(TM_BOOK_MCG, __VA_ARGS__) }

#define TM_PICK_BOOK_SWITCH(CALL, ...) \
    if (book == TM_BOOK_MUL1_F16) { CALL(TM_BOOK_MUL1_F16, __VA_ARGS__) } \
    else TM_BOOK_SWITCH(CALL, __VA_ARGS__)
