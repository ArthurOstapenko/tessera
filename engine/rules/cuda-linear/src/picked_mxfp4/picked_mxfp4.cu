// Warp-cooperative direct and expert-grouped MXFP4 picked matmul kernels.

#include <tessera/1/core>
#include <tessera/1/mma>

#define MX4_WIDE_THREADS 128
#ifndef MX4_WIDE_BLK
#define MX4_WIDE_BLK 6
#endif
#define MX4_NAR4_THREADS 128
#ifndef MX4_NAR4_BLK
#define MX4_NAR4_BLK 6
#endif
#define MX4_NAR8_THREADS 256
#ifndef MX4_NAR8_BLK
#define MX4_NAR8_BLK 3
#endif
#define MX4_GRP_THREADS 128
#ifndef MX4_GRP_BLK
#define MX4_GRP_BLK 4
#endif
#define MX4_SORT_THREADS 256
#define MX4_SORT_BLK 2

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

TESSERA_FN float mx4_warp_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16u);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8u);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4u);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2u);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1u);
    return v;
}

// E8M0 scale: raw exponent byte << 23 (0 -> 0.0, 255 -> +inf).
TESSERA_FN float mx4_e8m0(u32 eb) { return __uint_as_float(eb << 23u); }

TESSERA_FN float mx4_e2m1_one(u32 nib) {
    u32 h = ((nib & 8u) << 12u) | ((nib & 7u) << 9u);
    u32 out;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(h), "r"(0x74007400u));
    return mma::f16_to_f32(out & 0xFFFFu);
}

// Decodes 8 E2M1 nibbles and applies E8M0 scale.
TESSERA_FN void mx4_decode8_scaled(u32 q, float sc, float4& w0, float4& w1) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200) && !defined(MX4_FORCE_ALU)
    u32 h0, h1, h2, h3;
    asm("{.reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; "
        "cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3;}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(q));
    w0 = make_float4(mma::f16_to_f32(h0 & 0xFFFFu) * sc, mma::f16_to_f32(h0 >> 16u) * sc,
                     mma::f16_to_f32(h1 & 0xFFFFu) * sc, mma::f16_to_f32(h1 >> 16u) * sc);
    w1 = make_float4(mma::f16_to_f32(h2 & 0xFFFFu) * sc, mma::f16_to_f32(h2 >> 16u) * sc,
                     mma::f16_to_f32(h3 & 0xFFFFu) * sc, mma::f16_to_f32(h3 >> 16u) * sc);
#else
    u32 h04 = ((q & 0x00080008u) << 12u) | ((q & 0x00070007u) << 9u);
    u32 q1 = q >> 4u;
    u32 h15 = ((q1 & 0x00080008u) << 12u) | ((q1 & 0x00070007u) << 9u);
    u32 q2 = q >> 8u;
    u32 h26 = ((q2 & 0x00080008u) << 12u) | ((q2 & 0x00070007u) << 9u);
    u32 q3 = q >> 12u;
    u32 h37 = ((q3 & 0x00080008u) << 12u) | ((q3 & 0x00070007u) << 9u);
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h04) : "r"(h04), "r"(0x74007400u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h15) : "r"(h15), "r"(0x74007400u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h26) : "r"(h26), "r"(0x74007400u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h37) : "r"(h37), "r"(0x74007400u));
    w0 = make_float4(mma::f16_to_f32(h04 & 0xFFFFu) * sc, mma::f16_to_f32(h15 & 0xFFFFu) * sc,
                     mma::f16_to_f32(h26 & 0xFFFFu) * sc, mma::f16_to_f32(h37 & 0xFFFFu) * sc);
    w1 = make_float4(mma::f16_to_f32(h04 >> 16u) * sc, mma::f16_to_f32(h15 >> 16u) * sc,
                     mma::f16_to_f32(h26 >> 16u) * sc, mma::f16_to_f32(h37 >> 16u) * sc);
#endif
}

TESSERA_FN u64 mx4_l2_policy() {
    u64 pol = 0ull;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

TESSERA_FN uint4 mx4_ld4_stream(const void* ptr, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 out;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr), "l"(pol));
    return out;
#else
    (void)pol;
    u32 d[4];
    mma::ld_nc_v4(static_cast<const u8*>(ptr), d);
    return make_uint4(d[0], d[1], d[2], d[3]);
#endif
}

TESSERA_FN void mx4_load_x8(const mma::x_t* __restrict__ p, float4& a, float4& b) {
#if defined(X_BF16)
    uint4 h = *reinterpret_cast<const uint4*>(p);
    a = make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                    __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
    b = make_float4(__uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
                    __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u));
#else
    a = *reinterpret_cast<const float4*>(p);
    b = *reinterpret_cast<const float4*>(p + 4u);
#endif
}

TESSERA_FN float mx4_dot8(float4 w0, float4 w1, float4 xa, float4 xb, float acc) {
    acc = fmaf(w0.x, xa.x, fmaf(w0.y, xa.y, fmaf(w0.z, xa.z, fmaf(w0.w, xa.w, acc))));
    return fmaf(w1.x, xb.x, fmaf(w1.y, xb.y, fmaf(w1.z, xb.z, fmaf(w1.w, xb.w, acc))));
}

TESSERA_FN float mx4_finish(float s) {
#if defined(MX4_RELU2)
#if defined(MID_BF16)
    s = __uint_as_float(u32(mma::f32_to_bf16(s)) << 16u);
#endif
    float r = fmaxf(s, 0.0f);
    return r * r;
#else
    return s;
#endif
}

TESSERA_FN u32 mx4_ld_sm1(const u32* s, u32 wi, u32 sh) {
    if (sh == 0u) return s[wi];
    u32 out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(s[wi]), "r"(s[wi + 1u]), "r"(sh));
    return out;
}

// 8 elements/lane x STEPS for M rows sharing weights.
template <u32 M, u32 STEPS, u32 UNROLL = STEPS>
TESSERA_FN void mx4_accum8(float acc[M], const u32* sm_u32, const u8* sm_u8, u32 align_rem,
                           const mma::x_t* __restrict__ x, const u64 x_off[M], u64 k_off, u32 lane) {
    u32 b_base = align_rem + (lane >> 2u) * 17u;
    u32 sub_off = 1u + ((lane & 3u) << 2u);
    u64 col0 = k_off + u64(lane << 3u);

#pragma unroll UNROLL
    for (u32 step = 0u; step < STEPS; step++) {
        u32 b_off = b_base + step * 136u;
        float sc = mx4_e8m0(sm_u8[b_off]);
        u32 q_off = b_off + sub_off;
        u32 q = mx4_ld_sm1(sm_u32, q_off >> 2u, (q_off & 3u) << 3u);
        float4 w0, w1;
        mx4_decode8_scaled(q, sc, w0, w1);
        u64 col = col0 + u64(step << 8u);
#pragma unroll
        for (u32 r = 0u; r < M; r++) {
            float4 xa, xb;
            mx4_load_x8(x + x_off[r] + col, xa, xb);
            acc[r] = mx4_dot8(w0, w1, xa, xb, acc[r]);
        }
    }
}

#if !defined(MX4_K1024)
template <u32 M>
TESSERA_FN void mx4_tail_blocks(float acc[M], u32* sm_u32, const mma::x_t* __restrict__ x,
                                const u64 x_off[M], const u8* __restrict__ w, u64 row_off, u32 k,
                                u32 lane, u64 pol) {
    u32 chunks = k >> 10u;
    u64 base_k = u64(chunks) << 10u;
#if defined(MX4_K512)
    if ((k & 512u) != 0u) {
        const u8* p = w + row_off + u64(chunks) * 544ull;
        if (lane < 17u) {
            *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) = mx4_ld4_stream(p + (lane << 4u), pol);
        }
        __syncwarp();
        mx4_accum8<M, 2u, 2u>(acc, sm_u32, reinterpret_cast<const u8*>(sm_u32), 0u, x, x_off,
                              base_k, lane);
        __syncwarp();
    }
#else
    (void)sm_u32;
    (void)pol;
    u64 base_blk = u64(chunks) << 5u;
    u32 rem_blks = (k & 1023u) >> 5u;
#pragma unroll 1
    for (u32 b = 0u; b < rem_blks; b++) {
        const u8* bp = w + row_off + (base_blk + u64(b)) * 17ull;
        float sc = mx4_e8m0(u32(bp[0]));
        u32 byte = u32(bp[1u + (lane >> 1u)]);
        u32 nib = (lane & 1u) ? (byte >> 4u) : (byte & 0xFu);
        float wv = mx4_e2m1_one(nib) * sc;
        u64 col = base_k + (u64(b) << 5u) + u64(lane);
#pragma unroll
        for (u32 r = 0u; r < M; r++) {
            acc[r] = fmaf(wv, mma::load_e(x, x_off[r] + col), acc[r]);
        }
    }
#endif
}
#endif

TESSERA_FN void mx4_prefetch_544(const u8* w0_a, u32 ch, u32 lane, u32 tail_lanes, u64 pol,
                                 uint4& lo, uint4& hi) {
    const u8* p = w0_a + u64(ch) * 544ull;
    lo = mx4_ld4_stream(p + (lane << 4u), pol);
    if (lane < tail_lanes) hi = mx4_ld4_stream(p + 512u + (lane << 4u), pol);
}

// Streams strided 1024-elem (544B) MXFP4 weight chunks with software prefetch.
template <u32 M, u32 STRIDE>
TESSERA_FN void mx4_row_accum(float acc[M], u32* sm_u32, const mma::x_t* __restrict__ x,
                              const u64 x_off[M], const u8* __restrict__ w, u64 w_row, u32 k,
                              u32 start_ch, u32 lane, bool do_tail) {
#pragma unroll
    for (u32 r = 0u; r < M; r++) acc[r] = 0.0f;
    u32 chunks = k >> 10u;
    u64 row_off = w_row * (u64(k >> 5u) * 17ull);
#if defined(MX4_K512)
    constexpr u32 align_rem = 0u;
    constexpr u32 tail_lanes = 2u;
    const u8* w0_a = w + row_off;
#else
    u32 align_rem = static_cast<u32>(row_off & 15ull);
    u32 tail_lanes = (align_rem == 0u) ? 2u : 3u;
    const u8* w0_a = w + (row_off - u64(align_rem));
#endif
    u64 pol = mx4_l2_policy();
    uint4 cur0, cur1;
    if (start_ch < chunks) mx4_prefetch_544(w0_a, start_ch, lane, tail_lanes, pol, cur0, cur1);
#pragma unroll 1
    for (u32 ch = start_ch; ch < chunks; ch += STRIDE) {
        *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) = cur0;
        if (lane < tail_lanes) *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2u)) = cur1;
        __syncwarp();
        if (ch + STRIDE < chunks) {
            mx4_prefetch_544(w0_a, ch + STRIDE, lane, tail_lanes, pol, cur0, cur1);
        }
        mx4_accum8<M, 4u, (M <= 2u ? 4u : 1u)>(acc, sm_u32, reinterpret_cast<const u8*>(sm_u32),
                                               align_rem, x, x_off, u64(ch) << 10u, lane);
        __syncwarp();
    }

#if !defined(MX4_K1024)
    if (do_tail) mx4_tail_blocks<M>(acc, sm_u32, x, x_off, w, row_off, k, lane, pol);
#else
    (void)do_tail;
#endif
}

template <u32 WARPS>
TESSERA_FN void mx4_dec_nar_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                                const u32* __restrict__ ids, mma::y_t* __restrict__ out, u32 n,
                                u32 k, u32 count, u32 stride, u32 offset, u32 repeat, u32 first) {
    __shared__ __align__(16) u32 sm_buf[WARPS][140];
    __shared__ float sm_red[WARPS];
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 col = blockIdx.x;
    u32 row = blockIdx.y;
    if (col >= n) return;
    u32 raw = ids[row];
    if (raw < first || (raw - first) >= count) {
        if (threadIdx.x == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), 0.0f);
        return;
    }
    u32 id = raw - first;
    u64 w_row = u64(id) * u64(stride) + u64(offset) + u64(col);
    u64 x_off[1] = {u64(row / repeat) * u64(k)};
    float acc[1];
    mx4_row_accum<1u, WARPS>(acc, sm_buf[warp], x, x_off, w, w_row, k, warp, lane, warp == 0u);
    float s = mx4_warp_sum(acc[0]);
    if (lane == 0u) sm_red[warp] = s;
    prim::block_sync();
    if (warp == 0u) {
        float v = (lane < WARPS) ? sm_red[lane] : 0.0f;
#pragma unroll
        for (u32 off = WARPS >> 1u; off > 0u; off >>= 1u) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), mx4_finish(v));
    }
}

template <u32 NR>
TESSERA_FN void mx4_grp_finish(u32* sm_u32, const mma::x_t* __restrict__ x,
                               const u8* __restrict__ w, mma::y_t* __restrict__ out,
                               const u32* __restrict__ order, u32 start, u32 n, u32 k, u64 w_row,
                               u32 repeat, u32 col, u32 lane) {
    u32 rids[NR];
    u64 x_off[NR];
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        u32 row = order[start + r];
        rids[r] = row;
        x_off[r] = u64(row / repeat) * u64(k);
    }
    float acc[NR];
    mx4_row_accum<NR, 1u>(acc, sm_u32, x, x_off, w, w_row, k, 0u, lane, true);
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        float s = mx4_warp_sum(acc[r]);
        if (lane == 0u) mma::store_y(out, u64(rids[r]) * u64(n) + u64(col), mx4_finish(s));
    }
}

TESSERA_FN u32 mx4_bucket_of(u32 raw, u32 first, u32 count) {
    return (raw >= first && raw - first < count) ? (raw - first) : count;
}

template <u32 W>
TESSERA_FN void mx4_scan_pair(u32& a, u32& b, u32 lane) {
#pragma unroll
    for (u32 off = 1u; off < W; off <<= 1u) {
        u32 pa = __shfl_up_sync(0xFFFFFFFFu, a, off);
        u32 pb = __shfl_up_sync(0xFFFFFFFFu, b, off);
        if (lane >= off) {
            a += pa;
            b += pb;
        }
    }
}

TESSERA_FN void mx4_emit_tiles(u32* tiles, u32 b, u32 c, u32 tbm, u32 nt_b, u32 c_pre, u32 t_pre) {
    for (u32 i = 0u; i < nt_b; i++) {
        u32 off = i * tbm;
        u32* dst = tiles + 3u * (t_pre + i);
        dst[0] = b;
        dst[1] = c_pre + off;
        dst[2] = min(tbm, c - off);
    }
}

}  // namespace

#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 1
// 4-warp direct MXFP4 picked decode with EP fast exit.
extern "C" __global__ __launch_bounds__(MX4_WIDE_THREADS, MX4_WIDE_BLK) void
cuda_picked_mxfp4_dec_wide(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                           const u32* __restrict__ ids, mma::y_t* __restrict__ out, u32 n, u32 k,
                           u32 count, u32 stride, u32 offset, u32 repeat, u32 first) {
    __shared__ __align__(16) u32 sm_buf[4][140];
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 col = (blockIdx.x << 2u) + warp;
    if (col >= n) return;
    u32 row = blockIdx.y;
    u32 raw = ids[row];
    if (raw < first || (raw - first) >= count) {
        if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), 0.0f);
        return;
    }
    u32 id = raw - first;
    u64 w_row = u64(id) * u64(stride) + u64(offset) + u64(col);
    u64 x_off[1] = {u64(row / repeat) * u64(k)};
    float acc[1];
    mx4_row_accum<1u, 1u>(acc, sm_buf[warp], x, x_off, w, w_row, k, 0u, lane, true);
    float s = mx4_warp_sum(acc[0]);
    if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), mx4_finish(s));
}
#endif

#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 2
// 4-warp split-K narrow-N direct MXFP4 picked decode.
extern "C" __global__ __launch_bounds__(MX4_NAR4_THREADS, MX4_NAR4_BLK) void
cuda_picked_mxfp4_dec_nar4(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                           const u32* __restrict__ ids, mma::y_t* __restrict__ out, u32 n, u32 k,
                           u32 count, u32 stride, u32 offset, u32 repeat, u32 first) {
    mx4_dec_nar_run<4u>(x, w, ids, out, n, k, count, stride, offset, repeat, first);
}
#endif

#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 3
// 8-warp split-K narrow-N direct MXFP4 picked decode.
extern "C" __global__ __launch_bounds__(MX4_NAR8_THREADS, MX4_NAR8_BLK) void
cuda_picked_mxfp4_dec_nar8(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                           const u32* __restrict__ ids, mma::y_t* __restrict__ out, u32 n, u32 k,
                           u32 count, u32 stride, u32 offset, u32 repeat, u32 first) {
    mx4_dec_nar_run<8u>(x, w, ids, out, n, k, count, stride, offset, repeat, first);
}
#endif

#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 4
// Single-CTA expert grouper with bucket `count` for OOB rows.
extern "C" __global__ __launch_bounds__(MX4_SORT_THREADS, MX4_SORT_BLK) void
cuda_picked_mxfp4_group(const u32* __restrict__ ids, u32* __restrict__ meta, u32 rows, u32 count,
                        u32 first, u32 bm) {
    __shared__ u32 sh[2048];
    __shared__ u32 wc_tot[8], wt_tot[8];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 buckets = count + 1u;
    u32 max_tiles = min(rows, (rows / bm) + buckets);
    u32* tiles = meta + 1u;
    u32* order = tiles + 3u * max_tiles;
    u32* counts = (buckets <= 1024u) ? sh : (order + rows);
    u32* cursor = (buckets <= 1024u) ? (sh + buckets) : (counts + buckets);
    for (u32 b = tid; b < buckets; b += MX4_SORT_THREADS) counts[b] = 0u;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += MX4_SORT_THREADS) {
        atomicAdd(counts + mx4_bucket_of(ids[r], first, count), 1u);
    }
    prim::block_sync();
    u32 c_carry = 0u, t_carry = 0u;
    for (u32 base = 0u; base < buckets; base += MX4_SORT_THREADS) {
        u32 b = base + tid;
        u32 c = (b < buckets) ? counts[b] : 0u;
        u32 tbm = (b == count) ? 32u : bm;
        u32 nt_b = (c > 0u) ? ((c + tbm - 1u) / tbm) : 0u;
        u32 c_sc = c, t_sc = nt_b;
        mx4_scan_pair<32u>(c_sc, t_sc, lane);
        if (lane == 31u) {
            wc_tot[warp] = c_sc;
            wt_tot[warp] = t_sc;
        }
        prim::block_sync();
        if (warp == 0u) {
            u32 vc = (lane < 8u) ? wc_tot[lane] : 0u;
            u32 vt = (lane < 8u) ? wt_tot[lane] : 0u;
            mx4_scan_pair<8u>(vc, vt, lane);
            if (lane < 8u) {
                wc_tot[lane] = vc;
                wt_tot[lane] = vt;
            }
        }
        prim::block_sync();
        u32 c_pre = c_carry + c_sc - c + (warp > 0u ? wc_tot[warp - 1u] : 0u);
        u32 t_pre = t_carry + t_sc - nt_b + (warp > 0u ? wt_tot[warp - 1u] : 0u);
        if (b < buckets) {
            cursor[b] = c_pre;
            mx4_emit_tiles(tiles, b, c, tbm, nt_b, c_pre, t_pre);
        }
        c_carry += wc_tot[7];
        t_carry += wt_tot[7];
        if (base + MX4_SORT_THREADS < buckets) prim::block_sync();
    }
    if (tid == 0u) meta[0] = t_carry;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += MX4_SORT_THREADS) {
        u32 b = mx4_bucket_of(ids[r], first, count);
        order[atomicAdd(cursor + b, 1u)] = r;
    }
}
#endif

#if !defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 5
// Expert-grouped BM=4 warp-cooperative MXFP4 picked matmul with EP OOB zero-fill.
extern "C" __global__ __launch_bounds__(MX4_GRP_THREADS, MX4_GRP_BLK) void
cuda_picked_mxfp4_grp4(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                       const u32* __restrict__ meta, mma::y_t* __restrict__ out, u32 n, u32 k,
                       u32 count, u32 stride, u32 offset, u32 repeat, u32 max_tiles) {
    __shared__ __align__(16) u32 sm_buf[4][140];
    u32 tile_idx = blockIdx.y;
    if (tile_idx >= meta[0]) return;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 col = (blockIdx.x << 2u) + warp;
    if (col >= n) return;
    u32 e = meta[1u + 3u * tile_idx];
    u32 start = meta[2u + 3u * tile_idx];
    u32 nr = meta[3u + 3u * tile_idx];
    const u32* order = meta + 1u + 3u * max_tiles;
    if (e == count) {
        if (lane < nr) {
            u32 row = order[start + lane];
            mma::store_y(out, u64(row) * u64(n) + u64(col), 0.0f);
        }
        return;
    }
    u64 w_row = u64(e) * u64(stride) + u64(offset) + u64(col);
    if (nr == 1u) {
        mx4_grp_finish<1u>(sm_buf[warp], x, w, out, order, start, n, k, w_row, repeat, col, lane);
    } else if (nr == 2u) {
        mx4_grp_finish<2u>(sm_buf[warp], x, w, out, order, start, n, k, w_row, repeat, col, lane);
    } else if (nr == 3u) {
        mx4_grp_finish<3u>(sm_buf[warp], x, w, out, order, start, n, k, w_row, repeat, col, lane);
    } else {
        mx4_grp_finish<4u>(sm_buf[warp], x, w, out, order, start, n, k, w_row, repeat, col, lane);
    }
}
#endif

#endif
