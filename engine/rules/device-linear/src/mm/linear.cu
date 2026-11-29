#include <tessera/1/core>
#include <tessera/1/trellis>
#include "common.cuh"

#ifndef MM_BF16_BLK
#define MM_BF16_BLK 6
#endif
#ifndef MM_BF16_KS2_BLK
#define MM_BF16_KS2_BLK 4
#endif
#ifndef MM_BF16_SK_BLK
#define MM_BF16_SK_BLK 4
#endif
#ifndef MM_MX_R8_BLK
#define MM_MX_R8_BLK 4
#endif
#ifndef MM_MX_R8_SK_BLK
#define MM_MX_R8_SK_BLK 4
#endif
#ifndef MM_MX_R16_BLK
#define MM_MX_R16_BLK 4
#endif
#ifndef MM_MX_R16_SK_BLK
#define MM_MX_R16_SK_BLK 4
#endif
#ifndef MM_MX_R64_BLK
#define MM_MX_R64_BLK 2
#endif
#ifndef MM_MX_R64_SK_BLK
#define MM_MX_R64_SK_BLK 2
#endif
#ifndef MM_RED_BLK
#define MM_RED_BLK 4
#endif

#if defined(TESSERA_CUDA)

static __device__ __forceinline__ u64 fg_evict_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

static __device__ __forceinline__ uint4 fg_ld_evict4(const void* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return fg_ld_nc4(p);
#endif
}


static __device__ __forceinline__ u16 fg_u16_at(const u32* s, u32 byte_off) {
    u32 w = byte_off >> 2;
    u32 sh = (byte_off & 3u) << 3;
    if (sh <= 16u) return static_cast<u16>(s[w] >> sh);
    u32 out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(s[w]), "r"(s[w + 1u]), "r"(sh));
    return static_cast<u16>(out);
}

static __device__ __forceinline__ u32 fg_e4m3_f16(u16 q) {
    u32 h;
    asm("{.reg .b16 t; mov.b16 t, %1; cvt.rn.f16x2.e4m3x2 %0, t;}" : "=r"(h) : "h"(q));
    return h;
}

union alignas(16) fg_bf16_coal_smem {
    u32 sw[16][132];
    float red[4][16][17];
};

static __device__ __forceinline__ void fg_bf16_load_row(
    const trellis::x_t* xp, u32& ah0, u32& ah2, u32& al0, u32& al2) {
#if defined(X_BF16)
    ah0 = *reinterpret_cast<const u32*>(xp);
    ah2 = *reinterpret_cast<const u32*>(xp + 8u);
    (void)al0;
    (void)al2;
#else
    float2 v0 = trellis::load_x2(xp), v1 = trellis::load_x2(xp + 8u);
    ah0 = trellis::f32x2_to_bf16x2(v0.x, v0.y);
    ah2 = trellis::f32x2_to_bf16x2(v1.x, v1.y);
    al0 = trellis::f32x2_to_bf16x2(v0.x - __uint_as_float(ah0 << 16u),
                                   v0.y - __uint_as_float(ah0 & 0xFFFF0000u));
    al2 = trellis::f32x2_to_bf16x2(v1.x - __uint_as_float(ah2 << 16u),
                                   v1.y - __uint_as_float(ah2 & 0xFFFF0000u));
#endif
}

template <bool SPLIT>
static __device__ __forceinline__ void fg_bf16_coal16(
    const trellis::x_t* x, const u16* w, const trellis::o_t* other, trellis::y_t* out, u32 m,
    u32 n, u32 k, u32 r0, u32 mode, u32 ks, fg_bf16_coal_smem& sm) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    u32 nb = n >> 4;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    u32 n0 = ob << 4, chunks = k >> 8, ch_per = SPLIT ? (chunks / ks) : chunks;
    u32 k_begin = SPLIT ? (p * ch_per * 256u) : 0u, k_end = k_begin + ch_per * 256u;
    u32 r_base = warp << 2, w_off = warp << 5;
    const u16* wr = w + u64(n0 + r_base) * k + (lane << 3);
    u64 pol = fg_evict_pol();
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 cur0 = fg_ld_evict4(wr + k_begin, pol);
    uint4 cur1 = fg_ld_evict4(wr + k + k_begin, pol);
    uint4 cur2 = fg_ld_evict4(wr + 2ull * k + k_begin, pol);
    uint4 cur3 = fg_ld_evict4(wr + 3ull * k + k_begin, pol);
    u32 row0 = r0 + g, row1 = r0 + g + 8u;
    for (u32 k0 = k_begin; k0 < k_end; k0 += 256u) {
        if (k0 > k_begin) prim::block_sync();
        *reinterpret_cast<uint4*>(&sm.sw[r_base][lane << 2]) = cur0;
        *reinterpret_cast<uint4*>(&sm.sw[r_base + 1u][lane << 2]) = cur1;
        *reinterpret_cast<uint4*>(&sm.sw[r_base + 2u][lane << 2]) = cur2;
        *reinterpret_cast<uint4*>(&sm.sw[r_base + 3u][lane << 2]) = cur3;
        prim::block_sync();
        if (k0 + 256u < k_end) {
            const u16* wn = wr + k0 + 256u;
            cur0 = fg_ld_evict4(wn, pol);
            cur1 = fg_ld_evict4(wn + k, pol);
            cur2 = fg_ld_evict4(wn + 2ull * k, pol);
            cur3 = fg_ld_evict4(wn + 3ull * k, pol);
        }
#pragma unroll
        for (u32 ki = 0u; ki < 4u; ki++) {
            u32 off = (ki << 3) + t, k_col = k0 + (warp << 6) + (ki << 4) + (t << 1);
            u32 ah[4] = {0u, 0u, 0u, 0u}, al[4] = {0u, 0u, 0u, 0u};
            if (row0 < m) fg_bf16_load_row(x + u64(row0) * k + k_col, ah[0], ah[2], al[0], al[2]);
            if (row1 < m) fg_bf16_load_row(x + u64(row1) * k + k_col, ah[1], ah[3], al[1], al[3]);
            u32 b0[2] = {sm.sw[g][w_off + off], sm.sw[g][w_off + off + 4u]};
            u32 b1[2] = {sm.sw[g + 8u][w_off + off], sm.sw[g + 8u][w_off + off + 4u]};
            dl_mma_bf16(acc0, ah, b0);
            dl_mma_bf16(acc1, ah, b1);
#if !defined(X_BF16)
            dl_mma_bf16(acc0, al, b0);
            dl_mma_bf16(acc1, al, b1);
#endif
        }
    }
    prim::block_sync();
    u32 c0 = t << 1;
    sm.red[warp][g][c0] = acc0[0];
    sm.red[warp][g][c0 + 1u] = acc0[1];
    sm.red[warp][g][c0 + 8u] = acc1[0];
    sm.red[warp][g][c0 + 9u] = acc1[1];
    if (r0 + 8u < m) {
        sm.red[warp][g + 8u][c0] = acc0[2];
        sm.red[warp][g + 8u][c0 + 1u] = acc0[3];
        sm.red[warp][g + 8u][c0 + 8u] = acc1[2];
        sm.red[warp][g + 8u][c0 + 9u] = acc1[3];
    }
    prim::block_sync();
    u32 col = threadIdx.x & 15u, tr0 = threadIdx.x >> 4;
#pragma unroll
    for (u32 hi = 0u; hi < 2u; hi++) {
        u32 tr = tr0 + (hi << 3);
        if (r0 + tr < m) {
            float v = sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] +
                      sm.red[3][tr][col];
            u64 off = u64(SPLIT ? (p * m + r0 + tr) : (r0 + tr)) * n + n0 + col;
            trellis::store_y(out, off, SPLIT ? v : dl_epilogue(v, other, off, n0 + col, mode));
        }
    }
}

// Streaming BF16 Tensor-Core small-batch matmul.
extern "C" __global__ __launch_bounds__(128, MM_BF16_BLK) void tessera_mm_bf16(
    const trellis::x_t* x, const u16* w, const trellis::o_t* other, trellis::y_t* out, u32 m,
    u32 n, u32 k, u32 mode) {
    __shared__ union {
        fg_bf16_smem<1u> base;
        fg_bf16_coal_smem coal;
    } sm;
    if ((k & 255u) == 0u) {
        fg_bf16_coal16<false>(x, w, other, out, m, n, k, blockIdx.y << 4, mode, 1u, sm.coal);
    } else {
        fg_bf16_mm<1u, false>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, 1u, sm.base);
    }
}

// Split-K BF16 Tensor-Core small-batch matmul, 16x16 per block.
extern "C" __global__ __launch_bounds__(128, MM_BF16_KS2_BLK) void tessera_mm_bf16_ks2(
    const trellis::x_t* x, const u16* w, const trellis::o_t* other, trellis::y_t* out, u32 m,
    u32 n, u32 k, u32 mode) {
    __shared__ union {
        fg_bf16_smem<2u> base;
        fg_bf16_coal_smem coal;
    } sm;
    if ((k & 255u) == 0u) {
        fg_bf16_coal16<false>(x, w, other, out, m, n, k, blockIdx.y << 4, mode, 1u, sm.coal);
    } else {
        fg_bf16_mm<2u, false>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, 1u, sm.base);
    }
}

// Cross-CTA split-K BF16 Tensor-Core matmul, 16x16 per block.
extern "C" __global__ __launch_bounds__(128, MM_BF16_SK_BLK) void tessera_mm_bf16_sk(
    const trellis::x_t* x, const u16* w, const trellis::o_t* other, trellis::y_t* out, u32 m,
    u32 n, u32 k, u32 mode, u32 ks) {
    __shared__ union {
        fg_bf16_smem<2u> base;
        fg_bf16_coal_smem coal;
    } sm;
    if ((k & 255u) == 0u && ((k >> 8) % ks) == 0u) {
        fg_bf16_coal16<true>(x, w, other, out, m, n, k, blockIdx.y << 4, mode, ks, sm.coal);
    } else {
        fg_bf16_mm<2u, true>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, ks, sm.base);
    }
}

union alignas(16) fg_mx_smem {
    u32 sw[16][132];
    float red[4][32][17];
};

template <u32 NT, bool SPLIT>
static __device__ __forceinline__ void fg_mxfp8_mm(const trellis::x_t* x, const u8* w,
                                                   const trellis::o_t* other, trellis::y_t* out,
                                                   u32 m, u32 n, u32 k, u32 mode, u32 ks,
                                                   fg_mx_smem& sm) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    u32 r0 = blockIdx.y * (NT << 3), nb = n >> 4;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    u32 n0 = ob << 4, chunks = k >> 9, ch_per = SPLIT ? (chunks / ks) : chunks;
    u64 row_bytes = u64(k >> 5) * 33ull;
    u32 ch0 = SPLIT ? (p * ch_per) : 0u, ch1 = ch0 + ch_per;
    u32 r_base = warp << 2, x_off = warp << 7;
    const u8* wr = w + u64(n0 + r_base) * row_bytes + (lane << 4);
    u32 tail_row = r_base + lane;
    const u8* wt = w + u64(n0 + tail_row) * row_bytes + 512u;
    u64 ev_pol = fg_evict_pol();
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    u64 off0 = u64(ch0) * 528ull;
    uint4 cur0 = fg_ld_evict4(wr + off0, ev_pol);
    uint4 cur1 = fg_ld_evict4(wr + row_bytes + off0, ev_pol);
    uint4 cur2 = fg_ld_evict4(wr + 2ull * row_bytes + off0, ev_pol);
    uint4 cur3 = fg_ld_evict4(wr + 3ull * row_bytes + off0, ev_pol);
    uint4 cur4;
    // Boundary tail shares an L2 line with next chunk.
    if (lane < 4u) cur4 = fg_ld_nc4(wt + off0);
    const u32* sw0 = sm.sw[g];
    const u32* sw1 = sm.sw[g + 8u];
    const u8* sb0 = reinterpret_cast<const u8*>(sw0);
    const u8* sb1 = reinterpret_cast<const u8*>(sw1);
    u32 warp_off = warp * 132u;
    for (u32 ch = ch0; ch < ch1; ch++) {
        if (ch > ch0) prim::block_sync();
        *reinterpret_cast<uint4*>(&sm.sw[r_base][lane << 2]) = cur0;
        *reinterpret_cast<uint4*>(&sm.sw[r_base + 1u][lane << 2]) = cur1;
        *reinterpret_cast<uint4*>(&sm.sw[r_base + 2u][lane << 2]) = cur2;
        *reinterpret_cast<uint4*>(&sm.sw[r_base + 3u][lane << 2]) = cur3;
        if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw[tail_row][128u]) = cur4;
        prim::block_sync();
        if (ch + 1u < ch1) {
            u64 next_off = u64(ch + 1u) * 528ull;
            cur0 = fg_ld_evict4(wr + next_off, ev_pol);
            cur1 = fg_ld_evict4(wr + row_bytes + next_off, ev_pol);
            cur2 = fg_ld_evict4(wr + 2ull * row_bytes + next_off, ev_pol);
            cur3 = fg_ld_evict4(wr + 3ull * row_bytes + next_off, ev_pol);
            if (lane < 4u) cur4 = fg_ld_nc4(wt + next_off);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#pragma unroll
        for (u32 blk = 0u; blk < 4u; blk++) {
            u32 b_off = warp_off + blk * 33u;
            u32 e0 = sb0[b_off], e1 = sb1[b_off];
            u32 sa = (lane & 1u) ? e1 : e0;
            u32 q_off = b_off + 1u + (t << 2);
            u32 a[4] = {fg_unaligned_u32(sw0, q_off), fg_unaligned_u32(sw1, q_off),
                        fg_unaligned_u32(sw0, q_off + 16u), fg_unaligned_u32(sw1, q_off + 16u)};
            u32 k_col = (ch << 9) + x_off + (blk << 5) + (t << 2);
#pragma unroll
            for (u32 ti = 0u; ti < NT; ti++) {
                u32 tok = r0 + (ti << 3) + g;
                float v0[4] = {0.f, 0.f, 0.f, 0.f}, v1[4] = {0.f, 0.f, 0.f, 0.f};
                if (tok < m) {
                    const trellis::x_t* xp = x + u64(tok) * k + k_col;
                    trellis::load_x4(xp, v0);
                    trellis::load_x4(xp + 16u, v1);
                }
                float amax = fmaxf(
                    fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3]))),
                    fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1u, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2u, 4));
                float inv;
                u32 sb = trellis::mx_scale(amax, inv);
                u32 b[2] = {u32(trellis::f2_e4m3x2(v0[0] * inv, v0[1] * inv)) |
                                (u32(trellis::f2_e4m3x2(v0[2] * inv, v0[3] * inv)) << 16u),
                            u32(trellis::f2_e4m3x2(v1[0] * inv, v1[1] * inv)) |
                                (u32(trellis::f2_e4m3x2(v1[2] * inv, v1[3] * inv)) << 16u)};
                trellis::mma_mx8(acc[ti], a, b, sa, sb);
            }
        }
#else
#pragma unroll
        for (u32 blk = 0u; blk < 4u; blk++) {
            u32 b_off = warp_off + blk * 33u;
            u32 e0 = sb0[b_off], e1 = sb1[b_off];
            float sc0 = __uint_as_float(e0 == 0u ? 0x00400000u : (e0 << 23));
            float sc1 = __uint_as_float(e1 == 0u ? 0x00400000u : (e1 << 23));
            float tmp[NT][4];
#pragma unroll
            for (u32 ti = 0u; ti < NT; ti++) tmp[ti][0] = tmp[ti][1] = tmp[ti][2] = tmp[ti][3] = 0.0f;
#pragma unroll
            for (u32 ks = 0u; ks < 2u; ks++) {
                u32 q_off = b_off + 1u + (ks << 4) + (t << 1);
                u32 a[4] = {fg_e4m3_f16(fg_u16_at(sw0, q_off)),
                            fg_e4m3_f16(fg_u16_at(sw1, q_off)),
                            fg_e4m3_f16(fg_u16_at(sw0, q_off + 8u)),
                            fg_e4m3_f16(fg_u16_at(sw1, q_off + 8u))};
                u32 k_col = (ch << 9) + x_off + (blk << 5) + (ks << 4) + (t << 1);
#pragma unroll
                for (u32 ti = 0u; ti < NT; ti++) {
                    u32 tok = r0 + (ti << 3) + g;
                    u32 bh[2] = {0u, 0u}, bl[2] = {0u, 0u};
                    if (tok < m) {
                        const trellis::x_t* xp = x + u64(tok) * k + k_col;
                        float2 v0 = trellis::load_x2(xp), v1 = trellis::load_x2(xp + 8u);
                        bh[0] = trellis::f32x2_to_f16x2(v0.x, v0.y);
                        bh[1] = trellis::f32x2_to_f16x2(v1.x, v1.y);
                        bl[0] = trellis::f32x2_to_f16x2(
                            v0.x - trellis::f16_to_f32(bh[0] & 0xFFFFu),
                            v0.y - trellis::f16_to_f32(bh[0] >> 16));
                        bl[1] = trellis::f32x2_to_f16x2(
                            v1.x - trellis::f16_to_f32(bh[1] & 0xFFFFu),
                            v1.y - trellis::f16_to_f32(bh[1] >> 16));
                    }
                    trellis::mma_m16n8k16(tmp[ti], a, bh);
                    trellis::mma_m16n8k16(tmp[ti], a, bl);
                }
            }
#pragma unroll
            for (u32 ti = 0u; ti < NT; ti++) {
                acc[ti][0] = fmaf(sc0, tmp[ti][0], acc[ti][0]);
                acc[ti][1] = fmaf(sc0, tmp[ti][1], acc[ti][1]);
                acc[ti][2] = fmaf(sc1, tmp[ti][2], acc[ti][2]);
                acc[ti][3] = fmaf(sc1, tmp[ti][3], acc[ti][3]);
            }
        }
#endif
    }
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = (ti << 3) + (t << 1);
        sm.red[warp][tr][g] = acc[ti][0]; sm.red[warp][tr + 1u][g] = acc[ti][1];
        sm.red[warp][tr][g + 8u] = acc[ti][2]; sm.red[warp][tr + 1u][g + 8u] = acc[ti][3];
    }
    prim::block_sync();
    u32 col = threadIdx.x & 15u, tr0 = threadIdx.x >> 4;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = tr0 + (ti << 3);
        if (r0 + tr < m) {
            float v = sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] +
                      sm.red[3][tr][col];
            u64 off = u64(SPLIT ? (p * m + r0 + tr) : (r0 + tr)) * n + n0 + col;
            trellis::store_y(out, off, SPLIT ? v : dl_epilogue<false>(v, other, off, n0 + col, mode));
        }
    }
}

struct alignas(16) fg_mx64_smem {
    u32 sw[64][136];
    u32 sxh[64][36];
};

static __device__ __forceinline__ u16 fg_u16_odd(const u32* s, u32 byte_off) {
    u32 w = byte_off >> 2, out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(s[w]), "r"(s[w + 1u]), "r"((byte_off & 3u) << 3));
    return static_cast<u16>(out);
}

template <bool SPLIT>
static __device__ __forceinline__ void fg_mxfp8_r64(const trellis::x_t* x, const u8* w,
                                                    const trellis::o_t* other, trellis::y_t* out,
                                                    u32 m, u32 n, u32 k, u32 mode, u32 ks,
                                                    fg_mx64_smem& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    u32 wm = warp >> 2, wn = warp & 3u, nb = (n + 63u) >> 6;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    u32 n0 = ob << 6, r0 = blockIdx.y << 6, chunks = k >> 9, ch_per = SPLIT ? (chunks / ks) : chunks;
    u32 ch0 = SPLIT ? (p * ch_per) : 0u, ch1 = ch0 + ch_per, wr_row = tid >> 5, wr_col = tid & 31u;
    u32 xr0 = tid >> 4, xc = (tid & 15u) << 2, xw = (tid & 15u) << 1, n_base = wn << 4, m_base = wm << 5;
    u64 row_bytes = u64(k >> 5) * 33ull;
    const u32 *sw0 = sm.sw[n_base + g], *sw1 = sm.sw[n_base + g + 8u];
    const u8 *sb0 = reinterpret_cast<const u8*>(sw0), *sb1 = reinterpret_cast<const u8*>(sw1);
    float acc[4][4];
#pragma unroll
    for (u32 ti = 0u; ti < 4u; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    for (u32 ch = ch0; ch < ch1; ch++) {
        u64 ch_off = u64(ch) * 528ull;
#pragma unroll
        for (u32 dr = 0u; dr < 64u; dr += 8u) {
            u32 nr = wr_row + dr;
            *reinterpret_cast<uint4*>(&sm.sw[nr][wr_col << 2]) =
                (n0 + nr < n) ? fg_ld_nc4(w + u64(n0 + nr) * row_bytes + ch_off + (wr_col << 4)) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64u) *reinterpret_cast<uint4*>(&sm.sw[tid][128u]) =
            (n0 + tid < n) ? fg_ld_nc4(w + u64(n0 + tid) * row_bytes + ch_off + 512u) : make_uint4(0u, 0u, 0u, 0u);
        for (u32 sub = 0u; sub < 8u; sub++) {
            u32 k_sub = (ch << 9) + (sub << 6);
#pragma unroll
            for (u32 dr = 0u; dr < 64u; dr += 16u) {
                u32 r = xr0 + dr;
                uint2 hi = make_uint2(0u, 0u);
                if (r0 + r < m) {
                    float4 xv = trellis::load_x4(x + u64(r0 + r) * k + k_sub + xc);
                    hi = make_uint2(trellis::f32x2_to_f16x2(xv.x, xv.y), trellis::f32x2_to_f16x2(xv.z, xv.w));
                }
                *reinterpret_cast<uint2*>(&sm.sxh[r][xw]) = hi;
            }
            prim::block_sync();
#pragma unroll
            for (u32 blk = 0u; blk < 2u; blk++) {
                u32 b_off = ((sub << 1) + blk) * 33u, e0 = sb0[b_off], e1 = sb1[b_off];
                float sc0 = __uint_as_float(e0 == 0u ? 0x00400000u : (e0 << 23));
                float sc1 = __uint_as_float(e1 == 0u ? 0x00400000u : (e1 << 23)), tmp[4][4];
#pragma unroll
                for (u32 ti = 0u; ti < 4u; ti++) tmp[ti][0] = tmp[ti][1] = tmp[ti][2] = tmp[ti][3] = 0.0f;
#pragma unroll
                for (u32 ks_i = 0u; ks_i < 2u; ks_i++) {
                    u32 q_off = b_off + 1u + (ks_i << 4) + (t << 1), a[4];
                    if (blk == 0u) {
                        a[0] = fg_e4m3_f16(fg_u16_odd(sw0, q_off)); a[1] = fg_e4m3_f16(fg_u16_odd(sw1, q_off));
                        a[2] = fg_e4m3_f16(fg_u16_odd(sw0, q_off + 8u)); a[3] = fg_e4m3_f16(fg_u16_odd(sw1, q_off + 8u));
                    } else {
                        a[0] = fg_e4m3_f16(*reinterpret_cast<const u16*>(sb0 + q_off)); a[1] = fg_e4m3_f16(*reinterpret_cast<const u16*>(sb1 + q_off));
                        a[2] = fg_e4m3_f16(*reinterpret_cast<const u16*>(sb0 + q_off + 8u)); a[3] = fg_e4m3_f16(*reinterpret_cast<const u16*>(sb1 + q_off + 8u));
                    }
                    u32 xu = (blk << 4) + (ks_i << 3) + t;
#pragma unroll
                    for (u32 ti = 0u; ti < 4u; ti++) {
                        u32 xr = m_base + (ti << 3) + g, bh[2] = {sm.sxh[xr][xu], sm.sxh[xr][xu + 4u]};
                        trellis::mma_m16n8k16(tmp[ti], a, bh);
                    }
                }
#pragma unroll
                for (u32 ti = 0u; ti < 4u; ti++) {
                    acc[ti][0] = fmaf(sc0, tmp[ti][0], acc[ti][0]); acc[ti][1] = fmaf(sc0, tmp[ti][1], acc[ti][1]);
                    acc[ti][2] = fmaf(sc1, tmp[ti][2], acc[ti][2]); acc[ti][3] = fmaf(sc1, tmp[ti][3], acc[ti][3]);
                }
            }
            prim::block_sync();
        }
    }
    u32 col0 = n0 + n_base + g, col1 = col0 + 8u;
#pragma unroll
    for (u32 ti = 0u; ti < 4u; ti++) {
        u32 row0 = r0 + m_base + (ti << 3) + (t << 1);
        if (row0 < m) {
            u64 off0 = u64(SPLIT ? (p * m + row0) : row0) * n;
            if (col0 < n) trellis::store_y(out, off0 + col0, SPLIT ? acc[ti][0] : dl_epilogue(acc[ti][0], other, off0 + col0, col0, mode));
            if (col1 < n) trellis::store_y(out, off0 + col1, SPLIT ? acc[ti][2] : dl_epilogue(acc[ti][2], other, off0 + col1, col1, mode));
        }
        if (row0 + 1u < m) {
            u64 off1 = u64(SPLIT ? (p * m + row0 + 1u) : (row0 + 1u)) * n;
            if (col0 < n) trellis::store_y(out, off1 + col0, SPLIT ? acc[ti][1] : dl_epilogue(acc[ti][1], other, off1 + col0, col0, mode));
            if (col1 < n) trellis::store_y(out, off1 + col1, SPLIT ? acc[ti][3] : dl_epilogue(acc[ti][3], other, off1 + col1, col1, mode));
        }
    }
}

// Sums split-K partials in order and applies matmul epilogue.
extern "C" __global__ __launch_bounds__(256, MM_RED_BLK) void tessera_mm_reduce(
    const float* part, const trellis::o_t* other, const u8* bias_p, trellis::y_t* out, u32 m,
    u32 n, u32 ks, u32 mode) {
    u64 idx = u64(blockIdx.x) * 256u + threadIdx.x;
    u64 mn = u64(m) * n;
    if (idx >= mn) return;
    float v = 0.0f;
    for (u32 p = 0u; p < ks; p++) {
        v += part[u64(p) * mn + idx];
    }
    trellis::store_y(out, idx, dl_epilogue(v, other, idx, u32(idx % n), mode, bias_p));
}

#define FG_MX_DEF(NAME, TH, BLK, SMEM, RUN)                                                  \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                              \
        const trellis::x_t* x, const u8* w, const trellis::o_t* other, trellis::y_t* out,    \
        u32 m, u32 n, u32 k, u32 mode) {                                                     \
        __shared__ SMEM sm;                                                                  \
        RUN(x, w, other, out, m, n, k, mode, 1u, sm);                                        \
    }

#define FG_MX_SK_DEF(NAME, TH, BLK, SMEM, RUN)                                               \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                              \
        const trellis::x_t* x, const u8* w, const trellis::o_t* other, trellis::y_t* out,    \
        u32 m, u32 n, u32 k, u32 mode, u32 ks) {                                             \
        __shared__ SMEM sm;                                                                  \
        RUN(x, w, other, out, m, n, k, mode, ks, sm);                                        \
    }

// Streaming MXFP8 Tensor-Core matmul, up to 8 rows per block.
FG_MX_DEF(tessera_mm_mxfp8_r8, 128, MM_MX_R8_BLK, fg_mx_smem, (fg_mxfp8_mm<1u, false>))
// Split-K MXFP8 Tensor-Core matmul, up to 8 rows per block.
FG_MX_SK_DEF(tessera_mm_mxfp8_r8_sk, 128, MM_MX_R8_SK_BLK, fg_mx_smem, (fg_mxfp8_mm<1u, true>))
// Streaming MXFP8 Tensor-Core matmul, up to 16 rows per block.
FG_MX_DEF(tessera_mm_mxfp8_r16, 128, MM_MX_R16_BLK, fg_mx_smem, (fg_mxfp8_mm<2u, false>))
// Split-K MXFP8 Tensor-Core matmul, up to 16 rows per block.
FG_MX_SK_DEF(tessera_mm_mxfp8_r16_sk, 128, MM_MX_R16_SK_BLK, fg_mx_smem, (fg_mxfp8_mm<2u, true>))
// Staged-X MXFP8 Tensor-Core matmul, 64x64 per block.
FG_MX_DEF(tessera_mm_mxfp8_r64, 256, MM_MX_R64_BLK, fg_mx64_smem, (fg_mxfp8_r64<false>))
// Split-K staged-X MXFP8 Tensor-Core matmul, 64x64 per block.
FG_MX_SK_DEF(tessera_mm_mxfp8_r64_sk, 256, MM_MX_R64_SK_BLK, fg_mx64_smem, (fg_mxfp8_r64<true>))

#undef FG_MX_DEF
#undef FG_MX_SK_DEF

#endif
