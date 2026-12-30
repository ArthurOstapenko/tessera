// Zero-SMEM grouped streaming MXFP4 MoE kernels.

// Clamped or plain SwiGLU on scalar gate and up values.
static inline float pm_mx4_swiglu(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = min(g, lim);
        u = clamp(u, -lim, lim);
    }
    return (g / (1.0f + exp(clamp(-g, -80.0f, 80.0f)))) * u;
}

// Reduces and stores one row of grouped streaming accumulators.
template <bool FUSED_GU>
static inline void pm_mx4_grp_put(
    device float *out, uint row, uint col0, uint n, uint lane,
    uint post, float cap, thread float acc[4]) {
    float s[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; c++) s[c] = simd_sum(acc[c]);
    if (lane != 0u) return;
    ulong ob = ulong(row) * n + col0;
    if constexpr (FUSED_GU) {
        if (col0 < n) out[ob] = pm_mx4_swiglu(s[0], s[2], cap);
        if (col0 + 1u < n) out[ob + 1u] = pm_mx4_swiglu(s[1], s[3], cap);
    } else {
        #pragma unroll
        for (uint c = 0u; c < 4u; c++) {
            if (col0 + c < n) out[ob + c] = mx4_post(s[c], post, cap);
        }
    }
}

// Four weight row pointers owned by one SIMD group.
struct PmMx4Wp {
    device const uchar *p[4];
};

// Hoisted activation pointers for static-unrolled tile rows.
template <uint NR>
struct PmMx4Xp {
    device const float *p[NR];
};

// Static-unrolled grouped MXFP4 streaming loop with zero spills.
template <bool FUSED_GU, uint NR>
static inline void pm_mx4_stream_nr(
    PmMx4Xp<NR> xp, PmMx4Wp wp, threadgroup const uint *row_ids,
    device float *out, uint n, uint col0, uint b0, uint b1,
    uint lane, uint post, float cap) {
    uint b_lane = lane >> 2u, sub = lane & 3u;
    float acc[NR][4];
    #pragma unroll
    for (uint r = 0u; r < NR; r++) {
        #pragma unroll
        for (uint c = 0u; c < 4u; c++) acc[r][c] = 0.0f;
    }
    for (uint blk = b0 + b_lane; blk < b1; blk += 8u) {
        ulong boff = ulong(blk) * 17ull, xoff = ulong(blk) << 5u;
        if constexpr (NR <= 2u) {
            float4 xa[NR], xb[NR];
            #pragma unroll
            for (uint r = 0u; r < NR; r++) {
                device const float *xr = xp.p[r] + xoff;
                xa[r] = *(device const float4 *)(xr);
                xb[r] = *(device const float4 *)(xr + 4u);
            }
            #pragma unroll
            for (uint c = 0u; c < 4u; c++) {
                float sc;
                float4 w0, w1;
                mx4_decode8<float4>(wp.p[c] + boff, sub, sc, w0, w1);
                #pragma unroll
                for (uint r = 0u; r < NR; r++) {
                    acc[r][c] = fma(sc, dot(xa[r], w0) + dot(xb[r], w1), acc[r][c]);
                }
            }
        } else {
            #pragma unroll
            for (uint c = 0u; c < 4u; c++) {
                float sc;
                float4 w0, w1;
                mx4_decode8<float4>(wp.p[c] + boff, sub, sc, w0, w1);
                #pragma unroll
                for (uint r = 0u; r < NR; r++) {
                    device const float *xr = xp.p[r] + xoff;
                    float4 xa = *(device const float4 *)(xr);
                    float4 xb = *(device const float4 *)(xr + 4u);
                    acc[r][c] = fma(sc, dot(xa, w0) + dot(xb, w1), acc[r][c]);
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < NR; r++) {
        pm_mx4_grp_put<FUSED_GU>(out, row_ids[r], col0, n, lane, post, cap, acc[r]);
    }
}

// Dispatches grouped streaming for one weight group by `NR`.
template <bool FUSED_GU, uint NR>
static inline void pm_mx4_stream_one(
    device const float *x, PmMx4Wp wp,
    threadgroup const uint *row_ids, threadgroup const uint *x_rows,
    device float *out, uint n, uint k, uint nblk, uint col0,
    uint lane, uint post, float cap) {
    uint esub = (lane & 3u) * 8u;
    PmMx4Xp<NR> xp;
    #pragma unroll
    for (uint r = 0u; r < NR; r++) xp.p[r] = x + ulong(x_rows[r]) * k + esub;
    pm_mx4_stream_nr<FUSED_GU, NR>(xp, wp, row_ids, out, n, col0, 0u, nblk, lane, post, cap);
}

// Expert id and active row count.
struct PmMx4Tile {
    uint e;
    uint nr;
};

// Stages tile row maps into threadgroup memory.
template <uint BM>
static inline PmMx4Tile pm_mx4_load_tile(
    device const uint *ids, uint t, uint rows, uint count, uint repeat,
    uint tid, threadgroup uint *row_ids, threadgroup uint *x_rows) {
    uint e = ids[1u + 3u * t];
    uint start = ids[2u + 3u * t];
    uint nr = ids[3u + 3u * t];
    uint max_tiles = min(rows, rows / BM + count + 1u);
    device const uint *order = ids + 1u + 3u * max_tiles;
    if (tid < nr) {
        uint rr = order[start + tid];
        row_ids[tid] = rr;
        x_rows[tid] = rr / repeat;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    PmMx4Tile tile;
    tile.e = e;
    tile.nr = nr;
    return tile;
}

// Zeroes one out-of-range grouped expert tile.
template <uint NC_OUT>
static inline void pm_mx4_grp_zero(
    device float *out, threadgroup const uint *row_ids,
    uint nr, uint n, uint col0, uint lane) {
    if (lane != 0u) return;
    for (uint r = 0u; r < nr; r++) {
        ulong ob = ulong(row_ids[r]) * n + col0;
        #pragma unroll
        for (uint c = 0u; c < NC_OUT; c++) {
            if (col0 + c < n) out[ob + c] = 0.0f;
        }
    }
}

// Zero-SMEM grouped streaming MXFP4 matmul for single or SwiGLU.
template <bool FUSED_GU>
static inline void pm_mx4_stream4(
    device const float *x, device const uchar *wg, device const uchar *wu,
    device const uint *ids, device float *out,
    uint rows, uint n, uint k, uint count, uint stride,
    uint off_g, uint off_u, uint repeat, uint post, float cap,
    uint2 tg, uint tid, threadgroup uint *row_ids, threadgroup uint *x_rows) {
    constexpr uint BM = 4u;
    constexpr uint NC_OUT = FUSED_GU ? 2u : 4u;
    uint t = tg.y;
    if (t >= ids[0]) return;
    PmMx4Tile tile = pm_mx4_load_tile<BM>(ids, t, rows, count, repeat, tid, row_ids, x_rows);
    uint sg = tid >> 5u, lane = tid & 31u;
    uint col0 = (tg.x * 4u + sg) * NC_OUT;
    if (col0 >= n) return;
    if (tile.e == count) {
        pm_mx4_grp_zero<NC_OUT>(out, row_ids, tile.nr, n, col0, lane);
        return;
    }

    uint e = tile.e, nr = tile.nr;
    uint nblk = k >> 5u;
    ulong row_bytes = ulong(nblk) * 17ull;
    ulong base_g = ulong(e) * stride + off_g;
    PmMx4Wp wp;
    if constexpr (FUSED_GU) {
        ulong base_u = ulong(e) * stride + off_u;
        uint c0 = col0, c1 = min(col0 + 1u, n - 1u);
        wp.p[0] = wg + (base_g + c0) * row_bytes;
        wp.p[1] = wg + (base_g + c1) * row_bytes;
        wp.p[2] = wu + (base_u + c0) * row_bytes;
        wp.p[3] = wu + (base_u + c1) * row_bytes;
    } else {
        #pragma unroll
        for (uint c = 0u; c < 4u; c++) {
            wp.p[c] = wg + (base_g + min(col0 + c, n - 1u)) * row_bytes;
        }
    }

    if (nr == 1u) {
        pm_mx4_stream_one<FUSED_GU, 1u>(x, wp, row_ids, x_rows, out, n, k, nblk, col0, lane, post, cap);
    } else if (nr == 2u) {
        pm_mx4_stream_one<FUSED_GU, 2u>(x, wp, row_ids, x_rows, out, n, k, nblk, col0, lane, post, cap);
    } else if (nr == 3u) {
        pm_mx4_stream_one<FUSED_GU, 3u>(x, wp, row_ids, x_rows, out, n, k, nblk, col0, lane, post, cap);
    } else {
        pm_mx4_stream_one<FUSED_GU, 4u>(x, wp, row_ids, x_rows, out, n, k, nblk, col0, lane, post, cap);
    }
}

#define PM_MX4_GRP_HEAD(B0, B1, B2, B3, B4) \
    constant uint &rows [[buffer(B0)]], constant uint &n [[buffer(B1)]], \
    constant uint &k [[buffer(B2)]], constant uint &count [[buffer(B3)]], \
    constant uint &stride [[buffer(B4)]]

#define PM_MX4_GRP_CALL(FUSED, WG, WU, OG, OU, REP, POST, CAP) \
    threadgroup uint row_ids[4]; \
    threadgroup uint x_rows[4]; \
    pm_mx4_stream4<FUSED>( \
        x, WG, WU, ids, out, rows, n, k, count, stride, OG, OU, \
        REP, POST, CAP, tg, tid, row_ids, x_rows);

kernel void pm_mxfp4_grp(
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device const uint *ids [[buffer(2)]], device float *out [[buffer(3)]],
    PM_MX4_GRP_HEAD(4, 5, 6, 7, 8),
    constant uint &offset [[buffer(9)]], constant uint &repeat [[buffer(10)]],
    constant uint &first [[buffer(11)]], constant uint &post [[buffer(12)]],
    constant float &cap [[buffer(13)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    (void)first;
    PM_MX4_GRP_CALL(false, w, w, offset, offset, repeat, post, cap)
}

kernel void pm_mxfp4_gu_grp(
    device const float *x [[buffer(0)]], device const uchar *wg [[buffer(1)]],
    device const uchar *wu [[buffer(2)]], device const uint *ids [[buffer(3)]],
    device float *out [[buffer(4)]], PM_MX4_GRP_HEAD(5, 6, 7, 8, 9),
    constant uint &off_g [[buffer(10)]], constant uint &off_u [[buffer(11)]],
    constant uint &repeat [[buffer(12)]], constant float &lim [[buffer(13)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    PM_MX4_GRP_CALL(true, wg, wu, off_g, off_u, repeat, 0u, lim)
}
