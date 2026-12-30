// Fused auxiliary kernels for dense trellis chains.

// Interleaved dual split-K sum with ks == 1 fast path.
static inline void tm_sum_p4_dual(
    device const float *a, device const float *b, ulong stride, ulong off, uint ks,
    thread float4 &sa, thread float4 &sb) {
    if (ks == 1u) {
        sa = *(device const float4 *)(a + off);
        sb = *(device const float4 *)(b + off);
        return;
    }
    if (ks == 2u) {
        ulong o1 = stride + off;
        float4 a0 = *(device const float4 *)(a + off);
        float4 b0 = *(device const float4 *)(b + off);
        float4 a1 = *(device const float4 *)(a + o1);
        float4 b1 = *(device const float4 *)(b + o1);
        sa = a0 + a1;
        sb = b0 + b1;
        return;
    }
    if (ks == 3u) {
        ulong o1 = stride + off, o2 = o1 + stride;
        float4 a0 = *(device const float4 *)(a + off);
        float4 b0 = *(device const float4 *)(b + off);
        float4 a1 = *(device const float4 *)(a + o1);
        float4 b1 = *(device const float4 *)(b + o1);
        float4 a2 = *(device const float4 *)(a + o2);
        float4 b2 = *(device const float4 *)(b + o2);
        sa = (a0 + a1) + a2;
        sb = (b0 + b1) + b2;
        return;
    }
    sa = float4(0.0f);
    sb = float4(0.0f);
    uint p = 0u;
    for (; p + 4u <= ks; p += 4u) {
        ulong o0 = ulong(p) * stride + off;
        ulong o1 = o0 + stride;
        ulong o2 = o1 + stride;
        ulong o3 = o2 + stride;
        float4 a0 = *(device const float4 *)(a + o0);
        float4 b0 = *(device const float4 *)(b + o0);
        float4 a1 = *(device const float4 *)(a + o1);
        float4 b1 = *(device const float4 *)(b + o1);
        float4 a2 = *(device const float4 *)(a + o2);
        float4 b2 = *(device const float4 *)(b + o2);
        float4 a3 = *(device const float4 *)(a + o3);
        float4 b3 = *(device const float4 *)(b + o3);
        sa = (((sa + a0) + a1) + a2) + a3;
        sb = (((sb + b0) + b1) + b2) + b3;
    }
    for (; p < ks; p++) {
        ulong op = ulong(p) * stride + off;
        sa += *(device const float4 *)(a + op);
        sb += *(device const float4 *)(b + op);
    }
}

// Shared dual half4 input transform for padded or swizzled layout.
template <bool SWIZ>
static inline void tm_turn2_body(
    device const float *x, device const float *su0, device const float *su1,
    device half4 *out, uint m, uint m_out, uint k, uint flags, uint2 tg, uint tid) {
    uint simd = tid >> 5u, lane = tid & 31u, row = tg.y * 8u + simd, blk = tg.x;
    if (blk >= (k >> 7u) || row >= m_out) return;
    uint col = (blk << 7u) + (lane << 2u);
    ulong stride = (ulong(m_out) * k) >> 2u;
    ulong dst = SWIZ
        ? (ulong(blk * m + row) * 32u + tm_swiz_off(lane))
        : ((ulong(row) * k + col) >> 2u);
    if (!SWIZ && row >= m) {
        out[dst] = half4(0.0h);
        out[stride + dst] = half4(0.0h);
        return;
    }
    float4 xv = tm_load_x4(x, ulong(row) * k + col, (flags & 4u) != 0u);
    if (flags & 1u) {
        float4 v0 = tm_turn_in(xv, *(device const float4 *)(su0 + col), lane);
        float4 v1 = tm_turn_in(xv, *(device const float4 *)(su1 + col), lane);
        out[dst] = SWIZ ? tm_swiz_half4(v0, lane) : half4(v0);
        out[stride + dst] = SWIZ ? tm_swiz_half4(v1, lane) : half4(v1);
    } else {
        half4 h = SWIZ ? tm_swiz_half4(xv, lane) : half4(xv);
        out[dst] = h;
        out[stride + dst] = h;
    }
}

// Hoisted dual half4 input transform for gate and up.
kernel void tm_turn_in_pf2(
    device const float *x [[buffer(0)]], device const float *su0 [[buffer(1)]],
    device const float *su1 [[buffer(2)]], device half4 *out [[buffer(3)]],
    constant uint &m [[buffer(4)]], constant uint &m_out [[buffer(5)]],
    constant uint &k [[buffer(6)]], constant uint &flags [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    tm_turn2_body<false>(x, su0, su1, out, m, m_out, k, flags, tg, tid);
}

// Hoisted dual pre-swizzled half4 input transform for gate and up.
kernel void tm_turn_in_swiz2(
    device const float *x [[buffer(0)]], device const float *su0 [[buffer(1)]],
    device const float *su1 [[buffer(2)]], device half4 *out [[buffer(3)]],
    constant uint &m [[buffer(4)]], constant uint &k [[buffer(5)]],
    constant uint &flags [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    tm_turn2_body<true>(x, su0, su1, out, m, m, k, flags, tg, tid);
}

// Fused dual gate+up scalar decode k4 split-K partial matmuls.
#define TM_GU_SK(NAME, K, BOOK, M)                                                               \
    kernel void NAME(                                                                            \
        device const float *x [[buffer(0)]], device const uchar *g_w [[buffer(1)]],              \
        device const uchar *u_w [[buffer(2)]], device const float *g_suh [[buffer(3)]],          \
        device const float *u_suh [[buffer(4)]], device float *out [[buffer(5)]],                \
        constant uint &n [[buffer(6)]], constant uint &k [[buffer(7)]],                          \
        constant uint &ks [[buffer(8)]], constant uint &turned [[buffer(9)]],                    \
        uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {   \
        uint nblk = n >> 7u, half_x = nblk * ks;                                                 \
        if (tg.x >= 2u * half_x) return;                                                         \
        uint proj = uint(tg.x >= half_x), lx = tg.x - proj * half_x;                             \
        constexpr uint OSR = ((M) >= 3u) ? 8u : 4u;                                              \
        threadgroup float os[OSR][128];                                                          \
        tm_decM_swiz_body<K, BOOK, M, true, true, OSR>(                                          \
            (device const half4 *)x, proj ? u_w : g_w, nullptr, nullptr,                         \
            out + (proj ? ulong(ks) * ulong(M) * ulong(n) : 0ull),                               \
            n, k, ks, turned, lx, tid, os, nullptr, proj ? u_suh : g_suh);                       \
    }

#define TM_GU_NI(NAME, K, BOOK, M)                                                               \
    kernel void NAME(                                                                            \
        device const half4 *xh4 [[buffer(0)]], device const uchar *g_w [[buffer(1)]],            \
        device const uchar *u_w [[buffer(2)]], device float *out [[buffer(3)]],                  \
        constant uint &n [[buffer(4)]], constant uint &k [[buffer(5)]],                          \
        constant uint &ks [[buffer(6)]], constant uint &u_xh_off [[buffer(7)]],                  \
        uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {   \
        uint nblk = n >> 7u, half_x = nblk * ks;                                                 \
        if (tg.x >= 2u * half_x) return;                                                         \
        uint proj = uint(tg.x >= half_x), lx = tg.x - proj * half_x;                             \
        tm_decM_swiz_body<K, BOOK, M, false, true>(                                              \
            xh4 + (proj ? ulong(u_xh_off) : 0ull), proj ? u_w : g_w, nullptr, nullptr,           \
            out + (proj ? ulong(ks) * ulong(M) * ulong(n) : 0ull),                               \
            n, k, ks, 0u, lx, tid, nullptr, nullptr, nullptr);                                   \
    }

#define TM_GU_SET(PFX, KN, K2, BOOK)                                                             \
    TM_GU_SK(tm_##PFX##_##KN##_gu_d1_sk, K2, BOOK, 1u)                                           \
    TM_GU_SK(tm_##PFX##_##KN##_gu_d2_sk, K2, BOOK, 2u)                                           \
    TM_GU_SK(tm_##PFX##_##KN##_gu_d3_sk, K2, BOOK, 3u)                                           \
    TM_GU_SK(tm_##PFX##_##KN##_gu_d4_sk, K2, BOOK, 4u)                                           \
    TM_GU_SK(tm_##PFX##_##KN##_gu_d5_sk, K2, BOOK, 5u)                                           \
    TM_GU_SK(tm_##PFX##_##KN##_gu_d6_sk, K2, BOOK, 6u)                                           \
    TM_GU_SK(tm_##PFX##_##KN##_gu_d7_sk, K2, BOOK, 7u)                                           \
    TM_GU_SK(tm_##PFX##_##KN##_gu_d8_sk, K2, BOOK, 8u)                                           \
    TM_GU_NI(tm_##PFX##_##KN##_gu_d1_ni, K2, BOOK, 1u)                                           \
    TM_GU_NI(tm_##PFX##_##KN##_gu_d2_ni, K2, BOOK, 2u)                                           \
    TM_GU_NI(tm_##PFX##_##KN##_gu_d3_ni, K2, BOOK, 3u)                                           \
    TM_GU_NI(tm_##PFX##_##KN##_gu_d4_ni, K2, BOOK, 4u)                                           \
    TM_GU_NI(tm_##PFX##_##KN##_gu_d5_ni, K2, BOOK, 5u)                                           \
    TM_GU_NI(tm_##PFX##_##KN##_gu_d6_ni, K2, BOOK, 6u)                                           \
    TM_GU_NI(tm_##PFX##_##KN##_gu_d7_ni, K2, BOOK, 7u)                                           \
    TM_GU_NI(tm_##PFX##_##KN##_gu_d8_ni, K2, BOOK, 8u)

TM_GU_SET(pmul1xf16, k4, 8u, TM_BOOK_PMUL1X_F16)

// Pipelined zero-SMEM sub-128 BN scalar k4 split-K partial matmul.
template <uint M, uint BN>
static inline void tm_k4_sc_pipe_body(
    device const half4 *xh4_base, device const uchar *w, device float *out,
    uint n, uint k, uint ks, uint lx, uint tid) {
    constexpr uint NSG = BN >> 4u, SUB = 128u / BN;
    uint nblk_sub = n / BN, ob_raw = lx % nblk_sub, p = lx / nblk_sub;
    if (ob_raw >= nblk_sub || p >= ks) return;
    uint ob = ob_raw / SUB, sg_off = (ob_raw % SUB) * NSG;
    uint simd = tid >> 5u, cg = sg_off + simd, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = tm_walk<8u, TM_BOOK_PMUL1X_F16>(w, n, k, ks, ob, p);
    TmWordMap wm = tm_word_map<8u, TM_BOOK_PMUL1X_F16>(lane);
    float acc0[M], acc1[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    if (walk.blocks > 0u) {
        device const uint *tp = (device const uint *)walk.at + cg * 32u + lane;
        ulong wstride = walk.stride >> 2u;
        device const half4 *xh4 = xh4_base + ulong(walk.first * M) * 32ull + rr;
        if constexpr (M <= 3u) {
            uint ra[4], rb[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) ra[j] = tp[j * 256u];
            for (uint b = 0u; b < walk.blocks; b++) {
                bool has_nxt = (b + 1u) < walk.blocks;
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) rb[j] = tp[(4u + j) * 256u];
                float2 h0[M], h1[M], sx[M];
                #pragma unroll
                for (uint r = 0u; r < M; r++) {
                    h0[r] = float2(0.0f); h1[r] = float2(0.0f); sx[r] = float2(0.0f);
                }
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) {
                    half4 wa, wb;
                    tm_pmul1x_f16_tile_raw<8u>(nullptr, ra[j], wm, 0u, 0u, 0u, wa, wb);
                    tm_pmul1xf16_acc<M>(xh4, j, wa, wb, h0, h1, sx);
                }
                if (has_nxt) {
                    tp += wstride;
                    #pragma unroll
                    for (uint j = 0u; j < 4u; j++) ra[j] = tp[j * 256u];
                }
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) {
                    half4 wa, wb;
                    tm_pmul1x_f16_tile_raw<8u>(nullptr, rb[j], wm, 0u, 0u, 0u, wa, wb);
                    tm_pmul1xf16_acc<M>(xh4, 4u + j, wa, wb, h0, h1, sx);
                }
                #pragma unroll
                for (uint r = 0u; r < M; r++) {
                    float off = (sx[r].x + sx[r].y) * 0.99609375f;
                    acc0[r] += (h0[r].x + h0[r].y) * 0x1p15f - off;
                    acc1[r] += (h1[r].x + h1[r].y) * 0x1p15f - off;
                }
                xh4 += M * 32u;
            }
        } else {
            uint r0 = tp[0u], r1 = tp[256u];
            for (uint b = 0u; b < walk.blocks; b++) {
                bool has_nxt = (b + 1u) < walk.blocks;
                half2 h0[M], h1[M];
                #pragma unroll
                for (uint r = 0u; r < M; r++) { h0[r] = half2(0.0h); h1[r] = half2(0.0h); }
                #pragma unroll(1)
                for (uint j0 = 0u; j0 < 8u; j0 += 2u) {
                    uint n0 = 0u, n1 = 0u;
                    if (j0 < 6u) {
                        n0 = tp[(j0 + 2u) * 256u];
                        n1 = tp[(j0 + 3u) * 256u];
                    } else if (has_nxt) {
                        tp += wstride;
                        n0 = tp[0u];
                        n1 = tp[256u];
                    }
                    half4 wa, wb;
                    tm_decode_tile<8u, TM_BOOK_PMUL1X_F16>(r0, wm, wa, wb);
                    tm_dec_fma<M>(xh4, j0, wa, wb, h0, h1);
                    tm_decode_tile<8u, TM_BOOK_PMUL1X_F16>(r1, wm, wa, wb);
                    tm_dec_fma<M>(xh4, j0 + 1u, wa, wb, h0, h1);
                    r0 = n0;
                    r1 = n1;
                }
                #pragma unroll
                for (uint r = 0u; r < M; r++) {
                    acc0[r] += float(h0[r].x) + float(h0[r].y);
                    acc1[r] += float(h1[r].x) + float(h1[r].y);
                }
                xh4 += M * 32u;
            }
        }
    }
    float bscale = tm_book_scale<TM_BOOK_PMUL1X_F16>();
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        acc0[r] += simd_shuffle_xor(acc0[r], ushort(1u));
        acc0[r] += simd_shuffle_xor(acc0[r], ushort(2u));
        acc1[r] += simd_shuffle_xor(acc1[r], ushort(1u));
        acc1[r] += simd_shuffle_xor(acc1[r], ushort(2u));
        acc0[r] *= bscale;
        acc1[r] *= bscale;
    }
    if (rr == 0u) {
        uint lcol = (cg << 4u) + cc;
        device float *pp = out + (ulong(ob) * ks + p) * ulong(M) * 128ull;
        #pragma unroll
        for (uint r = 0u; r < M; r++) {
            pp[ulong(r) * 128ull + lcol] = acc0[r];
            pp[ulong(r) * 128ull + lcol + 8u] = acc1[r];
        }
    }
}

#define TM_K4_SC_PIPE(NAME, BN, M)                                                               \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)m; (void)suh; (void)svh; (void)bits; (void)book; (void)turned; (void)bias;         \
        tm_k4_sc_pipe_body<M, BN>((device const half4 *)x, w, out, n, k, ks, tg.x, tid);         \
    }

#define TM_K4_GU_PIPE(NAME, BN, M)                                                               \
    kernel void NAME(                                                                            \
        device const half4 *xh4 [[buffer(0)]], device const uchar *g_w [[buffer(1)]],            \
        device const uchar *u_w [[buffer(2)]], device float *out [[buffer(3)]],                  \
        constant uint &n [[buffer(4)]], constant uint &k [[buffer(5)]],                          \
        constant uint &ks [[buffer(6)]], constant uint &u_xh_off [[buffer(7)]],                  \
        uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {   \
        uint nblk_sub = n / (BN), half_x = nblk_sub * ks;                                        \
        if (tg.x >= 2u * half_x) return;                                                         \
        uint proj = uint(tg.x >= half_x), lx = tg.x - proj * half_x;                             \
        tm_k4_sc_pipe_body<M, BN>(                                                               \
            xh4 + (proj ? ulong(u_xh_off) : 0ull), proj ? u_w : g_w,                             \
            out + (proj ? ulong(ks) * ulong(M) * ulong(n) : 0ull), n, k, ks, lx, tid);           \
    }

#define TM_K4_PIPE_SET(TAG, BN)                                                                  \
    TM_K4_SC_PIPE(tm_pmul1xf16_k4_p##TAG##_d1, BN, 1u)                                           \
    TM_K4_SC_PIPE(tm_pmul1xf16_k4_p##TAG##_d2, BN, 2u)                                           \
    TM_K4_SC_PIPE(tm_pmul1xf16_k4_p##TAG##_d3, BN, 3u)                                           \
    TM_K4_SC_PIPE(tm_pmul1xf16_k4_p##TAG##_d4, BN, 4u)                                           \
    TM_K4_SC_PIPE(tm_pmul1xf16_k4_p##TAG##_d5, BN, 5u)                                           \
    TM_K4_SC_PIPE(tm_pmul1xf16_k4_p##TAG##_d6, BN, 6u)                                           \
    TM_K4_SC_PIPE(tm_pmul1xf16_k4_p##TAG##_d7, BN, 7u)                                           \
    TM_K4_SC_PIPE(tm_pmul1xf16_k4_p##TAG##_d8, BN, 8u)                                           \
    TM_K4_GU_PIPE(tm_pmul1xf16_k4_gu_p##TAG##_d1, BN, 1u)                                        \
    TM_K4_GU_PIPE(tm_pmul1xf16_k4_gu_p##TAG##_d2, BN, 2u)                                        \
    TM_K4_GU_PIPE(tm_pmul1xf16_k4_gu_p##TAG##_d3, BN, 3u)                                        \
    TM_K4_GU_PIPE(tm_pmul1xf16_k4_gu_p##TAG##_d4, BN, 4u)                                        \
    TM_K4_GU_PIPE(tm_pmul1xf16_k4_gu_p##TAG##_d5, BN, 5u)                                        \
    TM_K4_GU_PIPE(tm_pmul1xf16_k4_gu_p##TAG##_d6, BN, 6u)                                        \
    TM_K4_GU_PIPE(tm_pmul1xf16_k4_gu_p##TAG##_d7, BN, 7u)                                        \
    TM_K4_GU_PIPE(tm_pmul1xf16_k4_gu_p##TAG##_d8, BN, 8u)

TM_K4_PIPE_SET(64, 64u)
TM_K4_PIPE_SET(32, 32u)
TM_K4_PIPE_SET(16, 16u)

// Fused SwiGLU or clamped SwiGLU and half4 input transform.
kernel void tm_turn_in_swiglu(
    device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
    device const float *suh [[buffer(2)]], device half4 *out [[buffer(3)]],
    constant uint &m [[buffer(4)]], constant uint &k [[buffer(5)]],
    constant uint &flags [[buffer(6)]], constant float &cap [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint simd = tid >> 5u, lane = tid & 31u, row = tg.y * 8u + simd, blk = tg.x;
    if (blk >= (k >> 7u)) return;
    uint col = (blk << 7u) + (lane << 2u);
    if (row >= m) {
        if (flags & 2u) out[(ulong(row) * k + col) >> 2u] = half4(0.0h);
        return;
    }
    ulong off = ulong(row) * k + col;
    float4 gv = tm_load_x4(gate, off, (flags & 4u) != 0u);
    float4 uv = tm_load_x4(up, off, (flags & 8u) != 0u);
    float4 xv = tm_gated_act(gv, uv, (flags >> 4u) & 3u, cap);
    if (flags & 1u) xv = tm_turn_in(xv, *(device const float4 *)(suh + col), lane);
    out[off >> 2u] = half4(xv);
}

// Fused dual dense split-K reduce, gated activation, and optional turn-in.
kernel void tm_reduce_gated(
    device const float *g_part [[buffer(0)]], device const float *u_part [[buffer(1)]],
    device const float *g_svh [[buffer(2)]], device const float *u_svh [[buffer(3)]],
    device const float *d_suh [[buffer(4)]], device float *out [[buffer(5)]],
    constant uint &m [[buffer(6)]], constant uint &m_out [[buffer(7)]],
    constant uint &k [[buffer(8)]], constant uint &g_ks [[buffer(9)]],
    constant uint &u_ks [[buffer(10)]], constant uint &flags [[buffer(11)]],
    constant float &cap [[buffer(12)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint nwarps [[simdgroups_per_threadgroup]]) {
    uint ob = tg.x;
    if (ob >= (k >> 7u)) return;
    uint simd = tid >> 5u, lane = tid & 31u, base = (ob << 7u) + (lane << 2u);
    bool g_turn = (flags & 1u) != 0u, g_sc_on = (flags & 2u) != 0u;
    bool u_turn = (flags & 4u) != 0u, u_sc_on = (flags & 8u) != 0u;
    bool d_turn = (flags & 16u) != 0u, emit_h = (flags & 32u) != 0u, emit_swiz = (flags & 64u) != 0u;
    uint act = (flags >> 8u) & 3u, rpt = (flags >> 12u) & 255u;
    float4 gsc = g_sc_on ? *(device const float4 *)(g_svh + base) : float4(1.0f);
    float4 usc = u_sc_on ? *(device const float4 *)(u_svh + base) : float4(1.0f);
    float4 dsu = (emit_h && d_turn) ? *(device const float4 *)(d_suh + base) : float4(1.0f);
    uint r0 = tg.y * rpt, r1 = min(m_out, r0 + rpt);
    ulong p_stride = ulong(m) * 128u;
    ulong g_ob = ulong(ob) * g_ks * p_stride + (lane << 2u);
    ulong u_ob = ulong(ob) * u_ks * p_stride + (lane << 2u);
    for (uint r = r0 + simd; r < r1; r += nwarps) {
        ulong out_off = ulong(r) * k + base;
        if (r >= m) {
            if (emit_h && !emit_swiz) ((device half4 *)out)[out_off >> 2u] = half4(0.0h);
            continue;
        }
        ulong row_off = ulong(r) * 128u;
        float4 gv, uv;
        if (g_ks == u_ks) {
            tm_sum_p4_dual(g_part + g_ob + row_off, u_part + u_ob + row_off, p_stride, 0ull, g_ks, gv, uv);
        } else {
            gv = tm_sum_p4(g_part + g_ob + row_off, p_stride, 0ull, g_ks);
            uv = tm_sum_p4(u_part + u_ob + row_off, p_stride, 0ull, u_ks);
        }
        if (g_turn) gv = tm_turn_out(gv, gsc, lane);
        if (u_turn) uv = tm_turn_out(uv, usc, lane);
        float4 xv = tm_gated_act(gv, uv, act, cap);
        if (emit_h) {
            if (d_turn) xv = tm_turn_in(xv, dsu, lane);
            if (emit_swiz) {
                ((device half4 *)out)[ulong(ob * m + r) * 32u + tm_swiz_off(lane)] = tm_swiz_half4(xv, lane);
            } else {
                ((device half4 *)out)[out_off >> 2u] = half4(xv);
            }
        } else {
            *(device float4 *)(out + out_off) = xv;
        }
    }
}
