#include <tessera/1/core>
#include <tessera/1/trellis>

using namespace tessera;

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

template <bool EVICT = false>
static __device__ __forceinline__ uint4 st_ld_nc4(const void* p) {
    if constexpr (EVICT) {
        u32 d[4];
        trellis::ld_nc_v4<true>(static_cast<const u8*>(p), d);
        return make_uint4(d[0], d[1], d[2], d[3]);
    }
    return __ldg(reinterpret_cast<const uint4*>(p));
}

static __device__ __forceinline__ u32 st_bf16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

static __device__ __forceinline__ void st_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

static __device__ __forceinline__ void st_stacked_x_bf16(
    const trellis::x_t* xb, u32 r0, u32 rows, u32 x_rs, u32 k0, u32 r, u32 xc, u32 xw,
    u32 (*sxh)[18], u32 (*sxl)[18]) {
#if defined(X_BF16)
    (void)sxl;
    *reinterpret_cast<uint2*>(&sxh[r][xw]) = (r0 + r < rows)
        ? *reinterpret_cast<const uint2*>(xb + u64(r0 + r) * x_rs + k0 + xc)
        : make_uint2(0u, 0u);
#else
    if (r0 + r < rows) {
        float4 xv = *reinterpret_cast<const float4*>(xb + u64(r0 + r) * x_rs + k0 + xc);
        u32 h0 = st_bf16x2(xv.x, xv.y), h1 = st_bf16x2(xv.z, xv.w);
        u32 l0 = st_bf16x2(xv.x - __uint_as_float(h0 << 16u),
                           xv.y - __uint_as_float(h0 & 0xFFFF0000u));
        u32 l1 = st_bf16x2(xv.z - __uint_as_float(h1 << 16u),
                           xv.w - __uint_as_float(h1 & 0xFFFF0000u));
        *reinterpret_cast<uint2*>(&sxh[r][xw]) = make_uint2(h0, h1);
        *reinterpret_cast<uint2*>(&sxl[r][xw]) = make_uint2(l0, l1);
    } else {
        *reinterpret_cast<uint2*>(&sxh[r][xw]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&sxl[r][xw]) = make_uint2(0u, 0u);
    }
#endif
}

template <u32 SW_STRIDE>
static __device__ __forceinline__ void st_stacked_w_t(u16 (*sw)[SW_STRIDE], u32 wc, u32 wk,
                                                      uint4 cur) {
    sw[wc + 0u][wk] = static_cast<u16>(cur.x);
    sw[wc + 1u][wk] = static_cast<u16>(cur.x >> 16u);
    sw[wc + 2u][wk] = static_cast<u16>(cur.y);
    sw[wc + 3u][wk] = static_cast<u16>(cur.y >> 16u);
    sw[wc + 4u][wk] = static_cast<u16>(cur.z);
    sw[wc + 5u][wk] = static_cast<u16>(cur.z >> 16u);
    sw[wc + 6u][wk] = static_cast<u16>(cur.w);
    sw[wc + 7u][wk] = static_cast<u16>(cur.w >> 16u);
}

static __device__ __forceinline__ void st_stacked_a(const u32 (*sxh)[18], const u32 (*sxl)[18],
                                                    u32 row, u32 off, u32 ah[4], u32 al[4]) {
    ah[0] = sxh[row][off];
    ah[1] = sxh[row + 8u][off];
    ah[2] = sxh[row][off + 4u];
    ah[3] = sxh[row + 8u][off + 4u];
#if !defined(X_BF16)
    al[0] = sxl[row][off];
    al[1] = sxl[row + 8u][off];
    al[2] = sxl[row][off + 4u];
    al[3] = sxl[row + 8u][off + 4u];
#else
    (void)sxl;
    (void)al;
#endif
}

struct alignas(16) st_stacked_smem {
    u32 sxh[16][18];
#if !defined(X_BF16)
    u32 sxl[16][18];
#endif
    u16 sw[32][34];
};

template <typename S>
static __device__ __forceinline__ u32 (*st_sxl(S& sm))[18] {
#if defined(X_BF16)
    (void)sm;
    return nullptr;
#else
    return sm.sxl;
#endif
}

template <u32 SW_STRIDE>
static __device__ __forceinline__ void st_mma_tile(
    float acc[4], const u32 ah[4], const u32 al[4], const u16 (*sw)[SW_STRIDE], u32 col, u32 wk0) {
    u32 b[2] = {*reinterpret_cast<const u32*>(&sw[col][wk0]),
                *reinterpret_cast<const u32*>(&sw[col][wk0 + 8u])};
    st_mma_bf16(acc, ah, b);
#if !defined(X_BF16)
    st_mma_bf16(acc, al, b);
#else
    (void)al;
#endif
}

static __device__ __forceinline__ void st_rope_tail(
    const trellis::o_t* rot, const u32* pos, trellis::y_t* ob, u32 batch, u32 batches, u32 r0,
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
        const trellis::o_t* src = rot + (u64(row) * batches + batch) * rot_stride + rot_off;
        trellis::y_t* dst = ob + u64(row) * o_rs + rope_out_off;
        float x0 = trellis::load_o(src, a), x1 = trellis::load_o(src, b);
        trellis::store_y(dst, a, x0 * c - x1 * sn);
        trellis::store_y(dst, b, x0 * sn + x1 * c);
    }
}

// Tensor-Core BF16 transposed stacked matmul, 16x32 per CTA.
extern "C" __global__ __launch_bounds__(128, ST_WIDE_BLK) void tessera_stacked_wide(
    const trellis::x_t* x, const u16* w, const trellis::o_t* rot, const u32* pos,
    trellis::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block, u32 first, u32 k_step,
    u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs, u32 mat_off, u32 rope_w, u32 rot_stride, u32 rot_off,
    u32 rope_out_off, u32 turned, u32 adjacent, float theta) {
    __shared__ st_stacked_smem sm;
    u32 tile = blockIdx.x, rtiles = (rows + 15u) >> 4u;
    u32 batch = blockIdx.y / rtiles, r0 = (blockIdx.y % rtiles) * 16u;
    u32 tid = threadIdx.x, wt = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 xr = tid >> 3u, xc = (tid & 7u) << 2u, xw = (tid & 7u) << 1u;
    u32 wk = tid >> 2u, wc = (tid & 3u) << 3u;
    const trellis::x_t* xb = x + u64(batch) * x_bs;
    const u16* wb = w + u64(batch) * block + first + (tile << 5u) + wc;
    trellis::y_t* ob = out + u64(batch) * o_bs;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 cur = st_ld_nc4<true>(wb + u64(wk) * k_step);
    for (u32 k0 = 0u; k0 < k; k0 += 32u) {
        st_stacked_x_bf16(xb, r0, rows, x_rs, k0, xr, xc, xw, sm.sxh, st_sxl(sm));
        st_stacked_w_t(sm.sw, wc, wk, cur);
        prim::block_sync();
        if (k0 + 32u < k) {
            cur = st_ld_nc4<true>(wb + u64(k0 + 32u + wk) * k_step);
        }
#pragma unroll
        for (u32 ks = 0u; ks < 2u; ks++) {
            u32 ah[4], al[4];
            st_stacked_a(sm.sxh, st_sxl(sm), g, (ks << 3u) + t, ah, al);
            st_mma_tile(acc, ah, al, sm.sw, (wt << 3u) + g, (ks << 4u) + (t << 1u));
        }
        prim::block_sync();
    }
    u32 col = (tile << 5u) + (wt << 3u) + (t << 1u);
    if (r0 + g < rows) {
        trellis::store_y2(ob + u64(r0 + g) * o_rs + mat_off + col, acc[0], acc[1]);
    }
    if (r0 + g + 8u < rows) {
        trellis::store_y2(ob + u64(r0 + g + 8u) * o_rs + mat_off + col, acc[2], acc[3]);
    }
    if (tile == 0u && rope_w > 0u) {
        st_rope_tail(rot, pos, ob, batch, batches, r0, 16u, rows, o_rs, rope_w, rot_stride,
                     rot_off, rope_out_off, turned, adjacent, theta, tid, 128u);
    }
}

template <u32 SW_STRIDE>
struct alignas(16) st64_k {
    u32 sxh[64][18];
#if !defined(X_BF16)
    u32 sxl[64][18];
#endif
    u16 sw[64][SW_STRIDE];
};

// Widened 64x64 BF16 Tensor-Core stacked matmul (non-transposed or transposed).
template <bool TRANSPOSED>
static __device__ __forceinline__ void st_stacked_64(
    const trellis::x_t* x, const u16* w, trellis::y_t* out, u32 batches, u32 rows, u32 n, u32 k,
    u32 block, u32 first, u32 step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs, u32 mat_off,
    const trellis::o_t* rot, const u32* pos, u32 rope_w, u32 rot_stride, u32 rot_off,
    u32 rope_out_off, u32 turned, u32 adjacent, float theta) {
    constexpr u32 SW_STRIDE = TRANSPOSED ? 34u : 40u;
    union alignas(16) st64_smem {
        st64_k<SW_STRIDE> k;
        float out[32][68];
    };
    __shared__ st64_smem sm;
    u32 tile = blockIdx.x, rtiles = (rows + 63u) >> 6u;
    u32 batch = blockIdx.y / rtiles, r0 = (blockIdx.y % rtiles) << 6u, n0 = tile << 6u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = warp >> 1u, wn = warp & 1u, m_base = wm << 4u, n_base = wn << 5u;
    u32 xr0 = tid >> 3u, xc = (tid & 7u) << 2u, xw = (tid & 7u) << 1u;
    const trellis::x_t* xb = x + u64(batch) * x_bs;
    const u16* wb = w + u64(batch) * block + first;
    trellis::y_t* ob = out + u64(batch) * o_bs;
    u32 wr_r = tid >> 2u, wr_c = (tid & 3u) << 3u;
    u32 wk = tid >> 3u, wc = (tid & 7u) << 3u;
    uint4 cur = TRANSPOSED ? st_ld_nc4(wb + u64(wk) * step + n0 + wc)
                           : st_ld_nc4(wb + u64(n0 + wr_r) * step + wr_c);
    float acc[4][4] = {};
    for (u32 k0 = 0u; k0 < k; k0 += 32u) {
#pragma unroll
        for (u32 dr = 0u; dr < 64u; dr += 32u) {
            st_stacked_x_bf16(xb, r0, rows, x_rs, k0, xr0 + dr, xc, xw, sm.k.sxh, st_sxl(sm.k));
        }
        if constexpr (TRANSPOSED) {
            st_stacked_w_t(sm.k.sw, wc, wk, cur);
        } else {
            *reinterpret_cast<uint4*>(&sm.k.sw[wr_r][wr_c]) = cur;
        }
        prim::block_sync();
        if (k0 + 32u < k) {
            cur = TRANSPOSED ? st_ld_nc4(wb + u64(k0 + 32u + wk) * step + n0 + wc)
                             : st_ld_nc4(wb + u64(n0 + wr_r) * step + k0 + 32u + wr_c);
        }
#pragma unroll
        for (u32 ks = 0u; ks < 2u; ks++) {
            u32 ah[4], al[4];
            st_stacked_a(sm.k.sxh, st_sxl(sm.k), m_base + g, (ks << 3u) + t, ah, al);
            u32 wk0 = (ks << 4u) + (t << 1u);
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                st_mma_tile(acc[ni], ah, al, sm.k.sw, n_base + (ni << 3u) + g, wk0);
            }
        }
        prim::block_sync();
    }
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
                trellis::y_t* d = ob + u64(r) * o_rs + mat_off + n0 + sc4;
                if (((o_rs | o_bs | mat_off) & 3u) == 0u) {
                    trellis::store_y4(d, v);
                } else {
                    trellis::store_y(d, 0u, v.x); trellis::store_y(d, 1u, v.y);
                    trellis::store_y(d, 2u, v.z); trellis::store_y(d, 3u, v.w);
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

extern "C" __global__ __launch_bounds__(256, ST_LANES64_BLK) void tessera_stacked_lanes_64(
    const trellis::x_t* x, const u16* w, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 block,
    u32 first, u32 col_step, u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs) {
    st_stacked_64<false>(x, w, out, 1u, rows, n, k, block, first, col_step, x_bs, x_rs, o_bs, o_rs,
                         0u, nullptr, nullptr, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, ST_WIDE64_BLK) void tessera_stacked_wide_64(
    const trellis::x_t* x, const u16* w, const trellis::o_t* rot, const u32* pos,
    trellis::y_t* out, u32 batches, u32 rows, u32 n, u32 k, u32 block, u32 first, u32 k_step,
    u32 x_bs, u32 x_rs, u32 o_bs, u32 o_rs, u32 mat_off, u32 rope_w, u32 rot_stride, u32 rot_off,
    u32 rope_out_off, u32 turned, u32 adjacent, float theta) {
    st_stacked_64<true>(x, w, out, batches, rows, n, k, block, first, k_step, x_bs, x_rs, o_bs,
                        o_rs, mat_off, rot, pos, rope_w, rot_stride, rot_off, rope_out_off, turned,
                        adjacent, theta);
}

#endif
