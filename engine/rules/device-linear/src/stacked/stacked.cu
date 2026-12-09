#include <tessera/1/core>
#include <tessera/1/mma>
#include "common.cuh"

#if defined(TESSERA_CUDA)

#ifndef ST_WIDE_BLK
#define ST_WIDE_BLK 6
#endif
#ifndef ST_LANES64_BLK
#define ST_LANES64_BLK 4
#endif
#ifndef ST_WIDE64_BLK
#define ST_WIDE64_BLK 4
#endif

static __device__ __forceinline__ u32 st_ld_cs_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 v;
    asm("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg(reinterpret_cast<const u32*>(p));
#endif
}

static __device__ __forceinline__ void st_store_y4_cs(float* p, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z),
                 "f"(v.w) : "memory");
#else
    mma::store_y4(p, v);
#endif
}

static __device__ __forceinline__ void st_store_y4_cs(u16* p, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 lo = mma::f32x2_to_bf16x2(v.x, v.y), hi = mma::f32x2_to_bf16x2(v.z, v.w);
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(lo), "r"(hi) : "memory");
#else
    mma::store_y4(p, v);
#endif
}

template <bool EVICT = false>
static __device__ __forceinline__ uint4 st_ld_nc4(const void* p) {
    if constexpr (EVICT) {
        u32 d[4];
        mma::ld_nc_v4<true>(static_cast<const u8*>(p), d);
        return make_uint4(d[0], d[1], d[2], d[3]);
    }
    return __ldg(reinterpret_cast<const uint4*>(p));
}

#if defined(ST_I8G) && ST_I8G > 0
using st_w_t = u8;
static __device__ __forceinline__ u32 st_i8_pair(u32 p, u32 s2, float s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void)s;
    u32 v = __byte_perm(p ^ 0x8080u, 0x64646464u, 0x4140u), out;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(v), "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(out), "r"(s2));
    return mma::f32x2_to_bf16x2(mma::f16_to_f32(u16(out)), mma::f16_to_f32(u16(out >> 16u)));
#else
    (void)s2;
    float a = static_cast<float>(static_cast<signed char>(p & 0xFFu)) * s;
    float b = static_cast<float>(static_cast<signed char>(p >> 8u)) * s;
    return prim::to_fp16x2(a, b);
#endif
}
template <bool EVICT = false>
static __device__ __forceinline__ uint4 st_ld_row8(const u8* wb, u32 row, u32 col, u32 step) {
    constexpr u32 G = ST_I8G, BLK = G + 2u;
    u32 g = col / G, off = col - g * G;
    const u8* blk = wb + u64(row) * step + u64(g) * BLK;
    u32 sh = __ldg(reinterpret_cast<const u16*>(blk));
    u32 s2 = sh | (sh << 16u);
    float s = mma::f16_to_f32(u16(sh));
    const u8* p = blk + 2u + off;
    u32 w0, w1;
    if ((reinterpret_cast<u64>(p) & 3ull) == 0ull) {
        w0 = EVICT ? st_ld_cs_u32(p) : __ldg(reinterpret_cast<const u32*>(p));
        w1 = EVICT ? st_ld_cs_u32(p + 4u) : __ldg(reinterpret_cast<const u32*>(p + 4u));
    } else {
        u32 h0 = __ldg(reinterpret_cast<const u16*>(p));
        u32 mid = EVICT ? st_ld_cs_u32(p + 2u) : __ldg(reinterpret_cast<const u32*>(p + 2u));
        u32 h3 = __ldg(reinterpret_cast<const u16*>(p + 6u));
        w0 = h0 | (mid << 16u);
        w1 = (mid >> 16u) | (h3 << 16u);
    }
    return make_uint4(st_i8_pair(w0 & 0xFFFFu, s2, s), st_i8_pair(w0 >> 16u, s2, s),
                      st_i8_pair(w1 & 0xFFFFu, s2, s), st_i8_pair(w1 >> 16u, s2, s));
}
#else
using st_w_t = u16;
template <bool EVICT = false>
static __device__ __forceinline__ uint4 st_ld_row8(const u16* wb, u32 row, u32 col, u32 step) {
    return dl_bf16_u4(st_ld_nc4<EVICT>(wb + u64(row) * step + col));
}
#endif

static __device__ __forceinline__ void st_stacked_x_bf16(
    const mma::x_t* xb, u32 r0, u32 rows, u32 x_rs, u32 k0, u32 r, u32 xc, u32 xw,
    u32 (*sxh)[18], u32 (*sxl)[18]) {
    const mma::x_t* xp = xb + u64(r0 + r) * x_rs + k0 + xc;
#if defined(X_BF16)
    (void)sxl;
    dl_stage_bf16_x4(xp, r0 + r < rows, &sxh[r][xw]);
#else
    dl_stage_bf16_x4(xp, r0 + r < rows, &sxh[r][xw], &sxl[r][xw]);
#endif
}

template <u32 SW_STRIDE, u32 XOR_MASK>
static __device__ __forceinline__ void st_stacked_w_t(u16 (*sw)[SW_STRIDE], u32 wc, u32 wk,
                                                      uint4 cur) {
    bool hi = (wk & 1u) != 0u;
    u32 s0 = hi ? cur.x : cur.z, s1 = hi ? cur.y : cur.w;
    u32 p0 = __shfl_xor_sync(0xFFFFFFFFu, s0, XOR_MASK);
    u32 p1 = __shfl_xor_sync(0xFFFFFFFFu, s1, XOR_MASK);
    u32 a0 = hi ? p0 : cur.x, a1 = hi ? p1 : cur.y;
    u32 b0 = hi ? cur.z : p0, b1 = hi ? cur.w : p1;
    u32 row = wc + (hi ? 4u : 0u), col = wk & ~1u;
    *reinterpret_cast<u32*>(&sw[row + 0u][col]) = __byte_perm(a0, b0, 0x5410u);
    *reinterpret_cast<u32*>(&sw[row + 1u][col]) = __byte_perm(a0, b0, 0x7632u);
    *reinterpret_cast<u32*>(&sw[row + 2u][col]) = __byte_perm(a1, b1, 0x5410u);
    *reinterpret_cast<u32*>(&sw[row + 3u][col]) = __byte_perm(a1, b1, 0x7632u);
}

static __device__ __forceinline__ void st_stacked_a(const u32 (*sxh)[18], const u32 (*sxl)[18],
                                                    u32 row, u32 off, u32 ah[4], u32 al[4]) {
    ah[0] = sxh[row][off]; ah[1] = sxh[row + 8u][off];
    ah[2] = sxh[row][off + 4u]; ah[3] = sxh[row + 8u][off + 4u];
#if !defined(X_BF16)
    al[0] = sxl[row][off]; al[1] = sxl[row + 8u][off];
    al[2] = sxl[row][off + 4u]; al[3] = sxl[row + 8u][off + 4u];
#else
    (void)sxl; (void)al;
#endif
}

template <u32 BM, u32 BN, u32 SW_STRIDE>
struct alignas(16) st_tile_smem {
#if defined(X_BF16)
    u32 sxh[2][BM][18];
    u16 sw[2][BN][SW_STRIDE];
#else
    u32 sxh[BM][18], sxl[BM][18];
    u16 sw[BN][SW_STRIDE];
#endif
};

template <u32 SW_STRIDE>
static __device__ __forceinline__ void st_mma_tile(
    float acc[4], const u32 ah[4], const u32 al[4], const u16 (*sw)[SW_STRIDE], u32 col, u32 wk0) {
    u32 b[2] = {*reinterpret_cast<const u32*>(&sw[col][wk0]),
                *reinterpret_cast<const u32*>(&sw[col][wk0 + 8u])};
    dl_mma_bf16(acc, ah, b);
#if !defined(X_BF16)
    dl_mma_bf16(acc, al, b);
#else
    (void)al;
#endif
}

template <u32 NI, u32 SW_STRIDE>
static __device__ __forceinline__ void st_mma_step(
    const u32 (*sxh)[18], const u32 (*sxl)[18], const u16 (*sw)[SW_STRIDE], float (&acc)[NI][4],
    u32 m_base, u32 n_base, u32 g, u32 t) {
#pragma unroll
    for (u32 ks = 0u; ks < 2u; ks++) {
        u32 ah[4], al[4];
        st_stacked_a(sxh, sxl, m_base + g, (ks << 3u) + t, ah, al);
        u32 wk0 = (ks << 4u) + (t << 1u);
#pragma unroll
        for (u32 ni = 0u; ni < NI; ni++) {
            st_mma_tile(acc[ni], ah, al, sw, n_base + (ni << 3u) + g, wk0);
        }
    }
}

static __device__ __forceinline__ void st_rope_tail(
    const mma::o_t* rot, const u32* pos, mma::y_t* ob, u32 batch, u32 batches, u32 r0,
    u32 tile_rows, u32 rows, u32 o_rs, u32 rope_w, u32 rot_stride, u32 rot_off, u32 rope_out_off,
    u32 turned, u32 adjacent, float theta, u32 tid, u32 nthreads) {
    u32 nr = min(rows - r0, tile_rows);
    u32 pairs = rope_w >> 1u;
    u32 total = nr * pairs;
    float log_theta = __logf(theta);
    float inv_rw = -2.0f / float(rope_w);
    for (u32 i = tid; i < total; i += nthreads) {
        u32 r = i / pairs;
        u32 pair = i - r * pairs;
        u32 row = r0 + r;
        float angle = (pair < turned)
            ? float(pos[row]) * __expf(float(pair) * inv_rw * log_theta)
            : 0.0f;
        float sn = __sinf(angle), c = __cosf(angle);
        u32 a = adjacent ? (2u * pair) : pair;
        u32 b = adjacent ? (a + 1u) : (pairs + pair);
        const mma::o_t* src = rot + (u64(row) * batches + batch) * rot_stride + rot_off;
        mma::y_t* dst = ob + u64(row) * o_rs + rope_out_off;
        float x0 = mma::load_o(src, a), x1 = mma::load_o(src, b);
        mma::store_y(dst, a, x0 * c - x1 * sn);
        mma::store_y(dst, b, x0 * sn + x1 * c);
    }
}

constexpr u32 ST_WIDE_THREADS = 128u;
constexpr u32 ST_64_THREADS = 256u;

template <bool TRANSPOSED, bool EVICT = false>
static __device__ __forceinline__ uint4 st_fetch_w(
    const st_w_t* wb, u32 k0, u32 n0, u32 wk, u32 wc, u32 wr_r, u32 wr_c, u32 step) {
    return TRANSPOSED ? st_ld_row8<EVICT>(wb, k0 + wk, n0 + wc, step)
                      : st_ld_row8<EVICT>(wb, n0 + wr_r, k0 + wr_c, step);
}

template <bool TRANSPOSED, u32 SW_STRIDE, u32 XOR_MASK>
static __device__ __forceinline__ void st_put_w(
    u16 (*sw)[SW_STRIDE], u32 wc, u32 wk, u32 wr_r, u32 wr_c, uint4 cur) {
    if constexpr (TRANSPOSED) {
        st_stacked_w_t<SW_STRIDE, XOR_MASK>(sw, wc, wk, cur);
    } else {
        *reinterpret_cast<uint4*>(&sw[wr_r][wr_c]) = cur;
    }
}

template <u32 BM, u32 BN, u32 X_STEP, u32 NI, bool TRANSPOSED, bool EVICT, u32 SW_STRIDE>
static __device__ __forceinline__ void st_kloop(
    st_tile_smem<BM, BN, SW_STRIDE>& sm, float (&acc)[NI][4], const mma::x_t* xb,
    const st_w_t* wb, u32 r0, u32 rows, u32 n0, u32 k, u32 step, u32 x_rs, u32 m_base, u32 n_base) {
    constexpr u32 BN_SH = (BN == 32u) ? 2u : 3u, XOR_MASK = 1u << BN_SH;
    u32 tid = threadIdx.x, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 xr0 = tid >> 3u, xc = (tid & 7u) << 2u, xw = (tid & 7u) << 1u;
    u32 wr_r = tid >> 2u, wr_c = (tid & 3u) << 3u;
    u32 wk = tid >> BN_SH, wc = (tid & (XOR_MASK - 1u)) << 3u;
    uint4 cur = st_fetch_w<TRANSPOSED, EVICT>(wb, 0u, n0, wk, wc, wr_r, wr_c, step);
#if defined(X_BF16)
    constexpr u32 NX = BM / X_STEP;
    uint2 xr[NX];
    auto fetch_x = [&](u32 ko) {
#pragma unroll
        for (u32 i = 0u; i < NX; i++) {
            u32 r = xr0 + i * X_STEP;
            xr[i] = (r0 + r < rows)
                ? *reinterpret_cast<const uint2*>(xb + u64(r0 + r) * x_rs + ko + xc)
                : make_uint2(0u, 0u);
        }
    };
    auto put_x = [&](u32 st) {
#pragma unroll
        for (u32 i = 0u; i < NX; i++) {
            u32 r = xr0 + i * X_STEP;
            sm.sxh[st][r][xw] = xr[i].x;
            sm.sxh[st][r][xw + 1u] = xr[i].y;
        }
    };
    fetch_x(0u);
    put_x(0u);
    st_put_w<TRANSPOSED, SW_STRIDE, XOR_MASK>(sm.sw[0], wc, wk, wr_r, wr_c, cur);
    prim::block_sync();
    for (u32 k0 = 0u, st = 0u; k0 < k; k0 += 32u, st ^= 1u) {
        bool has_next = (k0 + 32u < k);
        if (has_next) {
            cur = st_fetch_w<TRANSPOSED, EVICT>(wb, k0 + 32u, n0, wk, wc, wr_r, wr_c, step);
            fetch_x(k0 + 32u);
        }
        st_mma_step<NI, SW_STRIDE>(sm.sxh[st], nullptr, sm.sw[st], acc, m_base, n_base, g, t);
        if (has_next) {
            put_x(st ^ 1u);
            st_put_w<TRANSPOSED, SW_STRIDE, XOR_MASK>(sm.sw[st ^ 1u], wc, wk, wr_r, wr_c, cur);
            prim::block_sync();
        }
    }
#else
    for (u32 k0 = 0u; k0 < k; k0 += 32u) {
#pragma unroll
        for (u32 dr = 0u; dr < BM; dr += X_STEP) {
            st_stacked_x_bf16(xb, r0, rows, x_rs, k0, xr0 + dr, xc, xw, sm.sxh, sm.sxl);
        }
        st_put_w<TRANSPOSED, SW_STRIDE, XOR_MASK>(sm.sw, wc, wk, wr_r, wr_c, cur);
        prim::block_sync();
        if (k0 + 32u < k) {
            cur = st_fetch_w<TRANSPOSED, EVICT>(wb, k0 + 32u, n0, wk, wc, wr_r, wr_c, step);
        }
        st_mma_step<NI, SW_STRIDE>(sm.sxh, sm.sxl, sm.sw, acc, m_base, n_base, g, t);
        prim::block_sync();
    }
#endif
}

// Tensor-Core BF16 stacked matmul, 16x32 per CTA (non-transposed or transposed).
template <bool TRANSPOSED>
static __device__ __forceinline__ void st_stacked_16(
    const mma::x_t* x, const st_w_t* w, const mma::o_t* rot, const u32* pos,
    mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block, u32 first, u32 step,
    u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs, u32 mat_off, u32 rope_w, u32 rot_stride, u32 rot_off,
    u32 rope_out_off, u32 turned, u32 adjacent, float theta) {
    constexpr u32 SW_STRIDE = TRANSPOSED ? 34u : 40u;
    __shared__ st_tile_smem<16u, 32u, SW_STRIDE> sm;
    u32 tile = blockIdx.x, rtiles = (rows + 15u) >> 4u;
    u32 batch = blockIdx.y / rtiles, r0 = (blockIdx.y % rtiles) * 16u, n0 = tile << 5u;
    u32 tid = threadIdx.x, wt = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    const mma::x_t* xb = x + u64(batch) * x_bs;
    const st_w_t* wb = w + u64(batch) * block + first;
    mma::y_t* ob = out + u64(batch) * o_bs;
    float acc[1][4] = {};
    st_kloop<16u, 32u, 16u, 1u, TRANSPOSED, true>(sm, acc, xb, wb, r0, rows, n0, k, step, x_rs, 0u,
                                                  wt << 3u);
    u32 col = n0 + (wt << 3u) + (t << 1u);
    if (r0 + g < rows) {
        mma::store_y2(ob + u64(r0 + g) * o_rs + mat_off + col, acc[0][0], acc[0][1]);
    }
    if (r0 + g + 8u < rows) {
        mma::store_y2(ob + u64(r0 + g + 8u) * o_rs + mat_off + col, acc[0][2], acc[0][3]);
    }
    if constexpr (TRANSPOSED) {
        if (tile == 0u && rope_w > 0u) {
            st_rope_tail(rot, pos, ob, batch, batches, r0, 16u, rows, o_rs, rope_w, rot_stride,
                         rot_off, rope_out_off, turned, adjacent, theta, tid, 128u);
        }
    }
}

extern "C" __global__ __launch_bounds__(ST_WIDE_THREADS, ST_WIDE_BLK) void tessera_stacked_wide(
    const mma::x_t* x, const st_w_t* w, const mma::o_t* rot, const u32* pos,
    mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block, u32 first, u32 k_step,
    u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs, u32 mat_off, u32 rope_w, u32 rot_stride, u32 rot_off,
    u32 rope_out_off, u32 turned, u32 adjacent, float theta) {
    st_stacked_16<true>(x, w, rot, pos, out, batches, rows, n, k, block, first, k_step, x_bs, x_rs,
                        o_bs, o_rs, mat_off, rope_w, rot_stride, rot_off, rope_out_off, turned,
                        adjacent, theta);
}

extern "C" __global__ __launch_bounds__(ST_WIDE_THREADS, ST_WIDE_BLK) void tessera_stacked_lanes_16(
    const mma::x_t* x, const st_w_t* w, mma::y_t* out, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 col_step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    st_stacked_16<false>(x, w, nullptr, nullptr, out, 1u, rows, n, k, block, first, col_step, x_bs,
                         x_rs, o_bs, o_rs, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f);
}

// Widened 64x64 BF16 Tensor-Core stacked matmul (non-transposed or transposed).
template <bool TRANSPOSED>
static __device__ __forceinline__ void st_stacked_64(
    const mma::x_t* x, const st_w_t* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k,
    u32 block, u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs, u32 mat_off,
    const mma::o_t* rot, const u32* pos, u32 rope_w, u32 rot_stride, u32 rot_off,
    u32 rope_out_off, u32 turned, u32 adjacent, float theta) {
    constexpr u32 SW_STRIDE = TRANSPOSED ? 34u : 40u;
    union alignas(16) st64_smem {
        st_tile_smem<64u, 64u, SW_STRIDE> k;
        float out[32][68];
    };
    __shared__ st64_smem sm;
    u32 tile = blockIdx.x, rtiles = (rows + 63u) >> 6u;
    bool row_outer =
        (x_rs > x_bs || o_rs > o_bs) && u64(rows) * x_rs * sizeof(mma::x_t) >= (12ull << 20u);
    u32 batch = row_outer ? (blockIdx.y % batches) : (blockIdx.y / rtiles);
    u32 r0 = (row_outer ? (blockIdx.y / batches) : (blockIdx.y % rtiles)) << 6u;
    u32 n0 = tile << 6u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = warp >> 1u, wn = warp & 1u, m_base = wm << 4u, n_base = wn << 5u;
    const mma::x_t* xb = x + u64(batch) * x_bs;
    const st_w_t* wb = w + u64(batch) * block + first;
    mma::y_t* ob = out + u64(batch) * o_bs;
    float acc[4][4] = {};
    st_kloop<64u, 64u, 32u, 4u, TRANSPOSED, false>(sm.k, acc, xb, wb, r0, rows, n0, k, step, x_rs,
                                                   m_base, n_base);
    prim::block_sync();
    bool cs_out = u64(rows) * batches * n * sizeof(mma::y_t) >= (8ull << 20u);
    u32 sr = tid >> 4u, sc4 = (tid & 15u) << 2u;
#pragma unroll
    for (u32 half = 0u; half < 2u; half++) {
        if ((wm >> 1u) == half) {
            u32 lr = ((wm & 1u) << 4u) + g;
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 lc = n_base + (ni << 3u) + (t << 1u);
                *reinterpret_cast<float2*>(&sm.out[lr][lc]) = make_float2(acc[ni][0], acc[ni][1]);
                *reinterpret_cast<float2*>(&sm.out[lr + 8u][lc]) = make_float2(acc[ni][2], acc[ni][3]);
            }
        }
        prim::block_sync();
#pragma unroll
        for (u32 dr = 0u; dr < 32u; dr += 16u) {
            u32 r = r0 + (half << 5u) + sr + dr;
            if (r < rows) {
                float4 v = *reinterpret_cast<const float4*>(&sm.out[sr + dr][sc4]);
                mma::y_t* d = ob + u64(r) * o_rs + mat_off + n0 + sc4;
                if (((o_rs | o_bs | mat_off) & 3u) == 0u) {
                    if (cs_out) st_store_y4_cs(d, v);
                    else mma::store_y4(d, v);
                } else {
                    mma::store_y(d, 0u, v.x); mma::store_y(d, 1u, v.y);
                    mma::store_y(d, 2u, v.z); mma::store_y(d, 3u, v.w);
                }
            }
        }
        if (half == 0u) prim::block_sync();
    }
    if constexpr (TRANSPOSED) {
        if (tile == 0u && rope_w > 0u) {
            st_rope_tail(rot, pos, ob, batch, batches, r0, 64u, rows, o_rs, rope_w, rot_stride,
                         rot_off, rope_out_off, turned, adjacent, theta, tid, 256u);
        }
    }
}

extern "C" __global__ __launch_bounds__(ST_64_THREADS, ST_LANES64_BLK) void tessera_stacked_lanes_64(
    const mma::x_t* x, const st_w_t* w, mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 col_step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    st_stacked_64<false>(x, w, out, batches, rows, n, k, block, first, col_step, x_bs, x_rs, o_bs, o_rs,
                         0u, nullptr, nullptr, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f);
}

extern "C" __global__ __launch_bounds__(ST_64_THREADS, ST_WIDE64_BLK) void tessera_stacked_wide_64(
    const mma::x_t* x, const st_w_t* w, const mma::o_t* rot, const u32* pos,
    mma::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block, u32 first, u32 k_step,
    u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs, u32 mat_off, u32 rope_w, u32 rot_stride, u32 rot_off,
    u32 rope_out_off, u32 turned, u32 adjacent, float theta) {
    st_stacked_64<true>(x, w, out, batches, rows, n, k, block, first, k_step, x_bs, x_rs, o_bs,
                        o_rs, mat_off, rot, pos, rope_w, rot_stride, rot_off, rope_out_off, turned,
                        adjacent, theta);
}

#endif
