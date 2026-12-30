// Metal 4 double-buffered MXFP4 and fused SwiGLU MoE kernels.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

constant constexpr uint PM_MX4_BK = 32u;
constant constexpr uint PM_MX4_STRIDE = 40u;

// Zeroes one out-of-range expert tile in `out`.
template <uint BN, uint NSG>
static inline void pm_mx4_zero_oob(
    device float *out, threadgroup const uint *row_ids,
    uint nr, uint n, uint col0, uint rem_n, uint tid) {
    uint simd = tid >> 5u, lane = tid & 31u;
    uint c = (BN == 32u) ? ((lane & 7u) << 2u) : ((BN == 64u) ? ((lane & 15u) << 2u) : (lane << 2u));
    uint r_start = (BN == 32u) ? (simd * 4u + (lane >> 3u)) : ((BN == 64u) ? (simd * 2u + (lane >> 4u)) : simd);
    uint r_step = (BN == 32u) ? (NSG * 4u) : ((BN == 64u) ? (NSG * 2u) : NSG);
    for (uint r = r_start; r < nr; r += r_step) {
        uint rr = row_ids[r];
        if (c + 4u <= rem_n) *(device packed_float4 *)(out + ulong(rr) * n + col0 + c) = packed_float4(float4(0.0f));
        else for (uint j = 0u; j < 4u && c + j < rem_n; j++) out[ulong(rr) * n + col0 + c + j] = 0.0f;
    }
}

// Writes one row slice of cooperative `acc` into `os`.
template <uint BN, uint OUT_ROWS, typename A>
static inline void pm_mx4_dump_tile(thread A &acc, threadgroup float *os, uint r_off) {
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        uint row = uint(idx[1]);
        if (row >= r_off && row < r_off + OUT_ROWS) {
            os[(row - r_off) * BN + uint(idx[0])] = acc[i];
        }
    }
}

// Writes one staged `os` slice to `out` with epilogue.
template <bool FUSED_GU, uint BN, uint NSG>
static inline void pm_mx4_flush_slice(
    threadgroup const float *os, threadgroup const uint *row_ids,
    device float *out, uint r_off, uint r_end, uint n, uint col0,
    uint rem_n, uint post, float cap, uint tid) {
    constexpr uint LANE_MASK = FUSED_GU ? 7u : ((BN == 64u) ? 15u : 31u);
    constexpr uint ROWS_PER_SG = FUSED_GU ? 4u : ((BN == 64u) ? 2u : 1u);
    constexpr uint SHIFT = FUSED_GU ? 3u : ((BN == 64u) ? 4u : 5u);
    uint simd = tid >> 5u, lane = tid & 31u;
    uint c = (lane & LANE_MASK) << 2u;
    uint r_step = NSG * ROWS_PER_SG;
    for (uint r = simd * ROWS_PER_SG + (lane >> SHIFT); r < r_end; r += r_step) {
        ulong dst = ulong(row_ids[r_off + r]) * n + col0 + c;
        threadgroup const float *src = os + r * BN + c;
        if (c + 4u <= rem_n) {
            if constexpr (FUSED_GU) {
                float4 g = *(threadgroup const float4 *)src;
                float4 u = *(threadgroup const float4 *)(src + 32u);
                *(device packed_float4 *)(out + dst) = packed_float4(float4(
                    pm_mx4_swiglu(g.x, u.x, cap), pm_mx4_swiglu(g.y, u.y, cap),
                    pm_mx4_swiglu(g.z, u.z, cap), pm_mx4_swiglu(g.w, u.w, cap)));
            } else {
                float4 v = *(threadgroup const float4 *)src;
                if (post != 0u) {
                    v = float4(
                        mx4_post(v.x, post, cap), mx4_post(v.y, post, cap),
                        mx4_post(v.z, post, cap), mx4_post(v.w, post, cap));
                }
                *(device packed_float4 *)(out + dst) = packed_float4(v);
            }
        } else {
            for (uint j = 0u; j < 4u && c + j < rem_n; j++) {
                out[dst + j] = FUSED_GU
                    ? pm_mx4_swiglu(src[j], src[32u + j], cap)
                    : mx4_post(src[j], post, cap);
            }
        }
    }
}

// Scatters cooperative accumulator through `os`, applying post-op or SwiGLU.
template <bool FUSED_GU, uint BN, uint NSG, uint OUT_ROWS, typename A>
static inline void pm_mx4_store(
    thread A &acc, threadgroup float *os, threadgroup const uint *row_ids,
    device float *out, uint nr, uint n, uint col0, uint rem_n,
    uint post, float cap, uint tid) {
    for (uint r_off = 0u; r_off < nr; r_off += OUT_ROWS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pm_mx4_dump_tile<BN, OUT_ROWS>(acc, os, r_off);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pm_mx4_flush_slice<FUSED_GU, BN, NSG>(
            os, row_ids, out, r_off, min(OUT_ROWS, nr - r_off), n, col0, rem_n, post, cap, tid);
    }
}

// Stages one MXFP4 activation slice using hoisted pointers.
template <uint BM, uint NTH>
static inline void pm_mx4_stage_a(
    threadgroup bfloat *a_s, uint ar0, uint ac0, uint k0,
    device const float *xp0, device const float *xp1) {
    constexpr uint RSTEP = NTH >> 3u;
    if (ar0 < BM) {
        bfloat4 v0 = xp0 ? bfloat4(*(device const float4 *)(xp0 + k0)) : bfloat4(0.0bf);
        *(threadgroup bfloat4 *)(a_s + ar0 * PM_MX4_STRIDE + ac0) = v0;
    }
    if constexpr (BM > RSTEP) {
        if (ar0 + RSTEP < BM) {
            bfloat4 v1 = xp1 ? bfloat4(*(device const float4 *)(xp1 + k0)) : bfloat4(0.0bf);
            *(threadgroup bfloat4 *)(a_s + (ar0 + RSTEP) * PM_MX4_STRIDE + ac0) = v1;
        }
    }
}

// Decodes one MXFP4 weight row pair into `b_s`.
template <uint RSTEP>
static inline void pm_mx4_stage_b2(
    threadgroup bfloat *b_s, uint r0, uint sub, uint blk,
    device const uchar *wp0, device const uchar *wp1) {
    ulong boff = ulong(blk) * 17ull;
    bfloat4 v0 = bfloat4(0.0bf), v1 = bfloat4(0.0bf);
    if (wp0) {
        float sc;
        float4 w0, w1;
        mx4_decode8<float4>(wp0 + boff, sub, sc, w0, w1);
        v0 = bfloat4(w0 * sc);
        v1 = bfloat4(w1 * sc);
    }
    *(threadgroup bfloat4 *)(b_s + r0 * PM_MX4_STRIDE + sub * 8u) = v0;
    *(threadgroup bfloat4 *)(b_s + r0 * PM_MX4_STRIDE + sub * 8u + 4u) = v1;

    bfloat4 u0 = bfloat4(0.0bf), u1 = bfloat4(0.0bf);
    if (wp1) {
        float sc;
        float4 w0, w1;
        mx4_decode8<float4>(wp1 + boff, sub, sc, w0, w1);
        u0 = bfloat4(w0 * sc);
        u1 = bfloat4(w1 * sc);
    }
    *(threadgroup bfloat4 *)(b_s + (r0 + RSTEP) * PM_MX4_STRIDE + sub * 8u) = u0;
    *(threadgroup bfloat4 *)(b_s + (r0 + RSTEP) * PM_MX4_STRIDE + sub * 8u + 4u) = u1;
}

// Static-unrolled streaming GEMV for low-row tiles with zero spills.
template <bool FUSED_GU, uint NR>
static inline void pm_mx4_fast_nr(
    device const float *x, device const uchar *wg, device const uchar *wu,
    device float *out_p, threadgroup const uint *row_ids, threadgroup const uint *x_rows,
    uint n, uint k, uint nblk, uint stride, uint off_g, uint off_u,
    uint e, uint col0, uint b0, uint b1, uint post_eff, float cap, uint tid) {
    constexpr uint NC = FUSED_GU ? 2u : 4u;
    constexpr uint SPAN = FUSED_GU ? 8u : 16u;
    uint sg = tid >> 5u, lane = tid & 31u;
    uint esub = (lane & 3u) * 8u;
    ulong row_bytes = ulong(nblk) * 17ull;
    ulong base_g = ulong(e) * stride + off_g;
    ulong base_u = ulong(e) * stride + off_u;
    uint sg_col0 = col0 + sg * SPAN;
    if (sg_col0 >= n) return;

    PmMx4Xp<NR> xp;
    #pragma unroll
    for (uint r = 0u; r < NR; r++) xp.p[r] = x + ulong(x_rows[r]) * k + esub;

    for (uint cg = 0u; cg < SPAN; cg += NC) {
        uint c0 = sg_col0 + cg;
        if (c0 >= n) break;
        PmMx4Wp wp;
        if constexpr (FUSED_GU) {
            uint c1 = min(c0 + 1u, n - 1u);
            wp.p[0] = wg + (base_g + c0) * row_bytes;
            wp.p[1] = wg + (base_g + c1) * row_bytes;
            wp.p[2] = wu + (base_u + c0) * row_bytes;
            wp.p[3] = wu + (base_u + c1) * row_bytes;
        } else {
            #pragma unroll
            for (uint c = 0u; c < 4u; c++) {
                wp.p[c] = wg + (base_g + min(c0 + c, n - 1u)) * row_bytes;
            }
        }
        pm_mx4_stream_nr<FUSED_GU, NR>(xp, wp, row_ids, out_p, n, c0, b0, b1, lane, post_eff, cap);
    }
}

// Dispatches low-row streaming GEMV by exact tile row count.
template <bool FUSED_GU>
static inline void pm_mx4_fast_gemv(
    device const float *x, device const uchar *wg, device const uchar *wu,
    device float *out_p, threadgroup const uint *row_ids, threadgroup const uint *x_rows,
    uint nr, uint n, uint k, uint nblk, uint stride, uint off_g, uint off_u,
    uint e, uint col0, uint b0, uint b1, uint post_eff, float cap, uint tid) {
    if (nr == 1u) {
        pm_mx4_fast_nr<FUSED_GU, 1u>(x, wg, wu, out_p, row_ids, x_rows, n, k, nblk, stride, off_g, off_u, e, col0, b0, b1, post_eff, cap, tid);
    } else if (nr == 2u) {
        pm_mx4_fast_nr<FUSED_GU, 2u>(x, wg, wu, out_p, row_ids, x_rows, n, k, nblk, stride, off_g, off_u, e, col0, b0, b1, post_eff, cap, tid);
    } else if (nr == 3u) {
        pm_mx4_fast_nr<FUSED_GU, 3u>(x, wg, wu, out_p, row_ids, x_rows, n, k, nblk, stride, off_g, off_u, e, col0, b0, b1, post_eff, cap, tid);
    } else {
        pm_mx4_fast_nr<FUSED_GU, 4u>(x, wg, wu, out_p, row_ids, x_rows, n, k, nblk, stride, off_g, off_u, e, col0, b0, b1, post_eff, cap, tid);
    }
}

struct PmMx4Raw { uchar4 p; uchar e; };

static inline PmMx4Raw pm_mx4_fetch_b(device const uchar *wp, uint blk, uint sub) {
    PmMx4Raw r = {uchar4(0u), 0u};
    if (wp) {
        device const uchar *bp = wp + ulong(blk) * 17ull;
        r.e = bp[0];
        r.p = uchar4(*(device const packed_uchar4 *)(bp + 1u + sub * 4u));
    }
    return r;
}

static inline void pm_mx4_put_b(PmMx4Raw r, threadgroup bfloat *dst) {
    float sc = as_type<float>(uint(r.e) << 23u);
    *(threadgroup bfloat4 *)(dst) = bfloat4(float4(mx4_e2m1_2b(r.p.x, r.p.y)) * sc);
    *(threadgroup bfloat4 *)(dst + 4u) = bfloat4(float4(mx4_e2m1_2b(r.p.z, r.p.w)) * sc);
}

// Grouped double-buffered MXFP4 matmul2d: single or fused SwiGLU.
template <bool FUSED_GU, bool FAST_GEMV, uint BM, uint BN, uint NSG, uint NBUF>
static inline void pm_mx4_body(
    device const float *x, device const uchar *wg, device const uchar *wu,
    device const uint *ids, device float *out,
    uint rows, uint n, uint k, uint count, uint stride, uint off_g, uint off_u, uint repeat,
    uint post, float cap, uint ks, uint fast_nr, uint2 tg, uint tid,
    threadgroup bfloat a_s[NBUF][BM * PM_MX4_STRIDE],
    threadgroup bfloat b_s[NBUF][BN * PM_MX4_STRIDE],
    threadgroup float *os, threadgroup uint *row_ids, threadgroup uint *x_rows) {
    constexpr uint BK = PM_MX4_BK, STRIDE = PM_MX4_STRIDE;
    constexpr uint NTH = NSG * 32u, RSTEP_A = NTH >> 3u, RSTEP_B = NTH >> 2u;
    constexpr uint BN_OUT = FUSED_GU ? 32u : BN;
    constexpr uint OUT_ROWS = (BM < 16u) ? BM : 16u;

    uint t = tg.y;
    if (t >= ids[0]) return;
    uint n_tiles = (n + BN_OUT - 1u) / BN_OUT;
    uint ob = (!FUSED_GU && ks > 1u) ? (tg.x % n_tiles) : tg.x;
    uint p = (!FUSED_GU && ks > 1u) ? (tg.x / n_tiles) : 0u;
    if (p >= ks) return;
    uint col0 = ob * BN_OUT;
    if (col0 >= n) return;

    PmMx4Tile tile = pm_mx4_load_tile<BM>(ids, t, rows, count, repeat, tid, row_ids, x_rows);
    uint e = tile.e, nr = tile.nr;

    device float *out_p = (!FUSED_GU && ks > 1u) ? (out + ulong(p) * ulong(rows) * ulong(n)) : out;
    uint rem_n = min(BN_OUT, n - col0);
    uint nblk = k >> 5u;
    uint chunk = (!FUSED_GU && ks > 1u) ? ((nblk + ks - 1u) / ks) : nblk;
    uint b0 = p * chunk;
    uint b1 = min(nblk, b0 + chunk);
    if (e == count || b0 >= b1) {
        pm_mx4_zero_oob<BN_OUT, NSG>(out_p, row_ids, nr, n, col0, rem_n, tid);
        return;
    }

    (void)fast_nr;
    uint post_eff = (!FUSED_GU && ks > 1u) ? 0u : post;
    if constexpr (FAST_GEMV && BN == 64u && NSG == 4u) {
        if (fast_nr > 0u && nr <= min(fast_nr, 4u)) {
            pm_mx4_fast_gemv<FUSED_GU>(
                x, wg, wu, out_p, row_ids, x_rows, nr, n, k, nblk,
                stride, off_g, off_u, e, col0, b0, b1, post_eff, cap, tid);
            return;
        }
    }

    uint ar0 = tid >> 3u, ac0 = (tid & 7u) << 2u;
    device const float *xp0 = (ar0 < nr) ? (x + ulong(x_rows[ar0]) * k + ac0) : nullptr;
    device const float *xp1 = (BM > RSTEP_A && ar0 + RSTEP_A < nr)
        ? (x + ulong(x_rows[ar0 + RSTEP_A]) * k + ac0) : nullptr;

    uint sub = tid & 3u, r0 = tid >> 2u;
    ulong row_bytes = ulong(nblk) * 17ull;
    ulong base_g = ulong(e) * stride + off_g + col0;
    device const uchar *wp0 = (r0 < rem_n) ? (wg + (base_g + r0) * row_bytes) : nullptr;
    device const uchar *wp1 = nullptr;
    if constexpr (FUSED_GU) {
        ulong base_u = ulong(e) * stride + off_u + col0;
        wp1 = (r0 < rem_n) ? (wu + (base_u + r0) * row_bytes) : nullptr;
    } else {
        wp1 = (r0 + RSTEP_B < rem_n) ? (wg + (base_g + r0 + RSTEP_B) * row_bytes) : nullptr;
    }

    using StatA = tensor<threadgroup bfloat, extents<int32_t, int(BK), int(BM)>, tensor_inline>;
    using StatB = tensor<threadgroup bfloat, extents<int32_t, int(BK), int(BN)>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto acc = op.template get_destination_cooperative_tensor<StatA, StatB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    if constexpr (NBUF == 2u) {
        pm_mx4_stage_a<BM, NTH>(a_s[0], ar0, ac0, b0 << 5u, xp0, xp1);
        pm_mx4_stage_b2<RSTEP_B>(b_s[0], r0, sub, b0, wp0, wp1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint buf = 0u;
        for (uint blk = b0; blk < b1; blk++) {
            uint nxt = buf ^ 1u;
            bool more = (blk + 1u < b1);
            float4 na0 = float4(0.0f), na1 = float4(0.0f);
            PmMx4Raw nb0 = {uchar4(0u), 0u}, nb1 = {uchar4(0u), 0u};
            if (more) {
                uint nk0 = (blk + 1u) << 5u;
                if (ar0 < BM && xp0) na0 = *(device const float4 *)(xp0 + nk0);
                if constexpr (BM > RSTEP_A) {
                    if (ar0 + RSTEP_A < BM && xp1) na1 = *(device const float4 *)(xp1 + nk0);
                }
                nb0 = pm_mx4_fetch_b(wp0, blk + 1u, sub);
                nb1 = pm_mx4_fetch_b(wp1, blk + 1u, sub);
            }
            StatA ta(a_s[buf], extents<int32_t, int(BK), int(BM)>(), array<int32_t, 2>({1, int(STRIDE)}));
            StatB tb(b_s[buf], extents<int32_t, int(BK), int(BN)>(), array<int32_t, 2>({1, int(STRIDE)}));
            op.run(ta, tb, acc);
            if (more) {
                if (ar0 < BM) *(threadgroup bfloat4 *)(a_s[nxt] + ar0 * PM_MX4_STRIDE + ac0) = bfloat4(na0);
                if constexpr (BM > RSTEP_A) {
                    if (ar0 + RSTEP_A < BM) {
                        *(threadgroup bfloat4 *)(a_s[nxt] + (ar0 + RSTEP_A) * PM_MX4_STRIDE + ac0) = bfloat4(na1);
                    }
                }
                pm_mx4_put_b(nb0, b_s[nxt] + r0 * PM_MX4_STRIDE + sub * 8u);
                pm_mx4_put_b(nb1, b_s[nxt] + (r0 + RSTEP_B) * PM_MX4_STRIDE + sub * 8u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            buf = nxt;
        }
    } else {
        StatA ta(a_s[0], extents<int32_t, int(BK), int(BM)>(), array<int32_t, 2>({1, int(STRIDE)}));
        StatB tb(b_s[0], extents<int32_t, int(BK), int(BN)>(), array<int32_t, 2>({1, int(STRIDE)}));
        for (uint blk = b0; blk < b1; blk++) {
            pm_mx4_stage_a<BM, NTH>(a_s[0], ar0, ac0, blk << 5u, xp0, xp1);
            pm_mx4_stage_b2<RSTEP_B>(b_s[0], r0, sub, blk, wp0, wp1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(ta, tb, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    pm_mx4_store<FUSED_GU, BN, NSG, OUT_ROWS>(
        acc, os, row_ids, out_p, nr, n, col0, rem_n, post_eff, cap, tid);
}

#define PM_MX4_TX_ARGS \
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]], \
    device const uint *ids [[buffer(2)]], device float *out [[buffer(3)]], \
    constant uint &rows [[buffer(4)]], constant uint &n [[buffer(5)]], \
    constant uint &k [[buffer(6)]], constant uint &count [[buffer(7)]], \
    constant uint &stride [[buffer(8)]], constant uint &offset [[buffer(9)]], \
    constant uint &repeat [[buffer(10)]], constant uint &first [[buffer(11)]], \
    constant uint &post [[buffer(12)]], constant float &cap [[buffer(13)]], \
    constant uint &ks [[buffer(14)]], constant uint &fast_nr [[buffer(15)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define PM_MX4_GU_ARGS \
    device const float *x [[buffer(0)]], device const uchar *wg [[buffer(1)]], \
    device const uchar *wu [[buffer(2)]], device const uint *ids [[buffer(3)]], \
    device float *out [[buffer(4)]], \
    constant uint &rows [[buffer(5)]], constant uint &n [[buffer(6)]], \
    constant uint &k [[buffer(7)]], constant uint &count [[buffer(8)]], \
    constant uint &stride [[buffer(9)]], constant uint &off_g [[buffer(10)]], \
    constant uint &off_u [[buffer(11)]], constant uint &repeat [[buffer(12)]], \
    constant float &lim [[buffer(13)]], constant uint &fast_nr [[buffer(14)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define PM_MX4_TX(NAME, FAST, BM, BN, NSG, NBUF) \
kernel void NAME(PM_MX4_TX_ARGS) { \
    (void)first; \
    threadgroup union { \
        struct { bfloat a[NBUF][BM * PM_MX4_STRIDE]; bfloat b[NBUF][BN * PM_MX4_STRIDE]; } ab; \
        float os[((BM < 16u) ? BM : 16u) * BN]; \
    } sm; \
    threadgroup uint row_ids[BM]; \
    threadgroup uint x_rows[BM]; \
    pm_mx4_body<false, FAST, BM, BN, NSG, NBUF>(x, w, w, ids, out, rows, n, k, count, stride, offset, offset, repeat, post, cap, ks, fast_nr, tg, tid, sm.ab.a, sm.ab.b, sm.os, row_ids, x_rows); \
}

#define PM_MX4_GU(NAME, FAST, BM) \
kernel void NAME(PM_MX4_GU_ARGS) { \
    threadgroup union { \
        struct { bfloat a[2][BM * PM_MX4_STRIDE]; bfloat b[2][64u * PM_MX4_STRIDE]; } ab; \
        float os[((BM < 16u) ? BM : 16u) * 64u]; \
    } sm; \
    threadgroup uint row_ids[BM]; \
    threadgroup uint x_rows[BM]; \
    pm_mx4_body<true, FAST, BM, 64u, 4u, 2u>(x, wg, wu, ids, out, rows, n, k, count, stride, off_g, off_u, repeat, 0u, lim, 1u, fast_nr, tg, tid, sm.ab.a, sm.ab.b, sm.os, row_ids, x_rows); \
}

PM_MX4_TX(pm_mxfp4_tx8, false, 8u, 64u, 4u, 2u)
PM_MX4_TX(pm_mxfp4_tx16, false, 16u, 64u, 4u, 2u)
PM_MX4_TX(pm_mxfp4_tx32, false, 32u, 64u, 4u, 2u)
PM_MX4_TX(pm_mxfp4_tx64, false, 64u, 128u, 8u, 1u)
PM_MX4_TX(pm_mx4_tx8_f, true, 8u, 64u, 4u, 2u)
PM_MX4_TX(pm_mx4_tx16_f, true, 16u, 64u, 4u, 2u)
PM_MX4_TX(pm_mx4_tx32_f, true, 32u, 64u, 4u, 2u)
PM_MX4_GU(pm_mxfp4_gu_tx8, false, 8u)
PM_MX4_GU(pm_mxfp4_gu_tx16, false, 16u)
PM_MX4_GU(pm_mxfp4_gu_tx32, false, 32u)
PM_MX4_GU(pm_mx4_gu8_f, true, 8u)
PM_MX4_GU(pm_mx4_gu16_f, true, 16u)
PM_MX4_GU(pm_mx4_gu32_f, true, 32u)
