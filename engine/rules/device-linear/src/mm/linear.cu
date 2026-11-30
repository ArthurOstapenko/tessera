#include <tessera/1/core>
#include <tessera/1/mma>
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
#define MM_MX_R8_BLK 6
#endif
#ifndef MM_MX_R8_SK_BLK
#define MM_MX_R8_SK_BLK 5
#endif
#ifndef MM_MX_R16_BLK
#define MM_MX_R16_BLK 4
#endif
#ifndef MM_MX_R16_SK_BLK
#define MM_MX_R16_SK_BLK 4
#endif
#ifndef MM_MX_R32_BLK
#define MM_MX_R32_BLK 4
#endif
#ifndef MM_MX_R32_SK_BLK
#define MM_MX_R32_SK_BLK 4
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

// Streaming BF16 Tensor-Core small-batch matmul.
extern "C" __global__ __launch_bounds__(128, MM_BF16_BLK) void tessera_mm_bf16(
    const mma::x_t* x, const u16* w, const mma::o_t* other, mma::y_t* out, u32 m,
    u32 n, u32 k, u32 mode) {
    __shared__ union {
        fg_bf16_smem<1u> base;
        fg_bf16_coal_smem coal;
    } sm;
    if ((k & 255u) == 0u) {
        fg_bf16_coal16<false>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, 1u,
                              sm.coal);
    } else {
        fg_bf16_mm<1u, false>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, 1u, sm.base);
    }
}

// Split-K BF16 Tensor-Core small-batch matmul, 16x16 per block.
extern "C" __global__ __launch_bounds__(128, MM_BF16_KS2_BLK) void tessera_mm_bf16_ks2(
    const mma::x_t* x, const u16* w, const mma::o_t* other, mma::y_t* out, u32 m,
    u32 n, u32 k, u32 mode) {
    __shared__ union {
        fg_bf16_smem<2u> base;
        fg_bf16_coal_smem coal;
    } sm;
    if ((k & 255u) == 0u) {
        fg_bf16_coal16<false>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, 1u,
                              sm.coal);
    } else {
        fg_bf16_mm<2u, false>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, 1u, sm.base);
    }
}

// Cross-CTA split-K BF16 Tensor-Core matmul, 16x16 per block.
extern "C" __global__ __launch_bounds__(128, MM_BF16_SK_BLK) void tessera_mm_bf16_sk(
    const mma::x_t* x, const u16* w, const mma::o_t* other, mma::y_t* out, u32 m,
    u32 n, u32 k, u32 mode, u32 ks) {
    __shared__ union {
        fg_bf16_smem<2u> base;
        fg_bf16_coal_smem coal;
    } sm;
    if ((k & 255u) == 0u && ((k >> 8) % ks) == 0u) {
        fg_bf16_coal16<true>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, ks,
                             sm.coal);
    } else {
        fg_bf16_mm<2u, true>(x, w, other, out, m, n, k, k, k, n, blockIdx.y << 4, mode, ks, sm.base);
    }
}

union alignas(16) fg_mx_smem {
    u32 sw[2][16][68];
    u32 sw5[16][140];
    float red[4][32][17];
};

template <u32 NT>
static __device__ __forceinline__ void fg_mx_mma_blk(
    const u32* sw0, const u32* sw1, u32 b_off, const mma::x_t* x, u32 m, u32 k, u32 r0,
    u32 k_col, u32 g, u32 t, u32 lane, float acc[NT][4]) {
    const u8* sb0 = reinterpret_cast<const u8*>(sw0);
    const u8* sb1 = reinterpret_cast<const u8*>(sw1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    u32 e0 = sb0[b_off], e1 = sb1[b_off];
    u32 sa = (lane & 1u) ? e1 : e0;
    u32 q_off = b_off + 1u + (t << 2);
    u32 a[4] = {fg_unaligned_u32(sw0, q_off), fg_unaligned_u32(sw1, q_off),
                fg_unaligned_u32(sw0, q_off + 16u), fg_unaligned_u32(sw1, q_off + 16u)};
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tok = r0 + (ti << 3) + g;
        float v0[4] = {0.f, 0.f, 0.f, 0.f}, v1[4] = {0.f, 0.f, 0.f, 0.f};
        if (tok < m) {
            const mma::x_t* xp = x + u64(tok) * k + k_col;
            mma::load_x4(xp, v0);
            mma::load_x4(xp + 16u, v1);
        }
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3]))),
            fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1u, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2u, 4));
        float inv;
        u32 sb = mma::mx_scale(amax, inv);
        u32 b[2] = {u32(mma::f2_e4m3x2(v0[0] * inv, v0[1] * inv)) |
                        (u32(mma::f2_e4m3x2(v0[2] * inv, v0[3] * inv)) << 16u),
                    u32(mma::f2_e4m3x2(v1[0] * inv, v1[1] * inv)) |
                        (u32(mma::f2_e4m3x2(v1[2] * inv, v1[3] * inv)) << 16u)};
        mma::mma_mx8(acc[ti], a, b, sa, sb);
    }
#else
    (void)lane;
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
        u32 k_sub = k_col - (t << 2) + (ks << 4) + (t << 1);
        fg_f16_dual_mma_step<NT>(x, a, m, k, r0, k_sub, g, tmp);
    }
    fg_scale_acc<NT>(acc, tmp, sc0, sc1);
#endif
}

template <u32 SH, u32 TH, bool HAS_BIAS>
static __device__ __forceinline__ void fg_splitk_reduce_tile(
    const float* part, u32* cnt, const mma::o_t* other, mma::y_t* out, u64 ob_base, u32 ob, u32 nb,
    u32 ks, u32 m, u32 n, u32 n0, u32 r0, u32 max_r, u32 mode, u32& is_last) {
    __threadfence();
    prim::block_sync();
    u32 cidx = blockIdx.y * nb + ob;
    if (threadIdx.x == 0u) {
        u32 done = prim::fetch_add_gpu(cnt + cidx, 1u) + 1u;
        is_last = (done == ks) ? 1u : 0u;
        if (is_last) prim::store_relaxed_gpu(cnt + cidx, 0u);
    }
    prim::block_sync();
    if (!is_last) return;
    u32 rows_t = (r0 < m) ? min(m - r0, max_r) : 0u;
    u64 p_stride = u64(m) << SH;
    constexpr u32 MASK = (1u << SH) - 1u;
    for (u32 idx = threadIdx.x; idx < (rows_t << SH); idx += TH) {
        u32 lr = idx >> SH, lc = idx & MASK;
        if (n0 + lc < n) {
            float v = 0.0f;
            const float* pb = part + ob_base + (u64(r0 + lr) << SH) + lc;
            for (u32 sp = 0u; sp < ks; sp++) v += __ldcg(pb + u64(sp) * p_stride);
            u64 off = u64(r0 + lr) * n + n0 + lc;
            mma::store_y(out, off, matmul::epilogue<HAS_BIAS>(v, other, off, n0 + lc, mode));
        }
    }
}

struct fg_mx_tile {
    u32 ob, p, n0, ch0, ch1;
    u64 row_bytes;
    bool k512;
};

template <u32 SH, bool SPLIT>
static __device__ __forceinline__ fg_mx_tile fg_mx_tile_init(u32 bx, u32 nb, u32 k, u32 ks) {
    u32 ob = SPLIT ? (bx % nb) : bx, p = SPLIT ? (bx / nb) : 0u;
    u32 chunks = k >> 8, ch_per = SPLIT ? (chunks / ks) : chunks;
    u32 ch0 = SPLIT ? (p * ch_per) : 0u;
    return {ob, p, ob << SH, ch0, ch0 + ch_per, u64(k >> 5) * 33ull,
            (k & 511u) == 0u && (ch_per & 1u) == 0u && (ch0 & 1u) == 0u};
}

template <u32 NT, bool SPLIT>
static __device__ __forceinline__ void fg_mxfp8_mm(const mma::x_t* x, const u8* w,
                                                   const mma::o_t* other, mma::y_t* out,
                                                   float* part, u32* cnt, u32 m, u32 n, u32 k,
                                                   u32 mode, u32 ks, fg_mx_smem& sm,
                                                   u32& is_last, u32 bx = blockIdx.x) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    u32 r0 = blockIdx.y * (NT << 3), nb = n >> 4, r_base = warp << 2;
    fg_mx_tile tl = fg_mx_tile_init<4u, SPLIT>(bx, nb, k, ks);
    u32 ob = tl.ob, p = tl.p, n0 = tl.n0, ch0 = tl.ch0, ch1 = tl.ch1;
    u64 row_bytes = tl.row_bytes;
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    if (tl.k512) {
        const u8* w0 = w + u64(n0 + r_base) * row_bytes;
        u64 off = u64(ch0 >> 1) * 528ull;
        u64 l16 = u64(lane) << 4;
        uint4 cur0 = fg_ld_nc4(w0 + off + l16);
        uint4 cur1 = fg_ld_nc4(w0 + row_bytes + off + l16);
        uint4 cur2 = fg_ld_nc4(w0 + 2ull * row_bytes + off + l16);
        uint4 cur3 = fg_ld_nc4(w0 + 3ull * row_bytes + off + l16);
        uint4 cur4;
        if (lane < 4u) cur4 = fg_ld_nc4(w0 + u64(lane) * row_bytes + off + 512u);
        u32 warp_off = warp * 132u, x_off = warp << 7;
        for (u32 ch = ch0; ch < ch1; ch += 2u) {
            if (ch > ch0) prim::block_sync();
            *reinterpret_cast<uint4*>(&sm.sw5[r_base][lane << 2]) = cur0;
            *reinterpret_cast<uint4*>(&sm.sw5[r_base + 1u][lane << 2]) = cur1;
            *reinterpret_cast<uint4*>(&sm.sw5[r_base + 2u][lane << 2]) = cur2;
            *reinterpret_cast<uint4*>(&sm.sw5[r_base + 3u][lane << 2]) = cur3;
            if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw5[r_base + lane][128u]) = cur4;
            prim::block_sync();
            if (ch + 2u < ch1) {
                off += 528ull;
                cur0 = fg_ld_nc4(w0 + off + l16);
                cur1 = fg_ld_nc4(w0 + row_bytes + off + l16);
                cur2 = fg_ld_nc4(w0 + 2ull * row_bytes + off + l16);
                cur3 = fg_ld_nc4(w0 + 3ull * row_bytes + off + l16);
                if (lane < 4u) cur4 = fg_ld_nc4(w0 + u64(lane) * row_bytes + off + 512u);
            }
            const u32* sw0 = sm.sw5[g];
            const u32* sw1 = sm.sw5[g + 8u];
#pragma unroll
            for (u32 blk = 0u; blk < 4u; blk++) {
                u32 b_off = warp_off + blk * 33u;
                u32 k_col = (ch << 8) + x_off + (blk << 5) + (t << 2);
                fg_mx_mma_blk<NT>(sw0, sw1, b_off, x, m, k, r0, k_col, g, t, lane, acc);
            }
        }
    } else {
        u32 x_off = warp << 6;
        u32 h_row = lane >> 4, col16 = lane & 15u;
        u64 base01 = u64(n0 + r_base + h_row) * row_bytes;
        u64 base23 = u64(n0 + r_base + 2u + h_row) * row_bytes;
        u64 base_t = u64(n0 + r_base + (lane & 3u)) * row_bytes;
        u32 warp_off = warp * 66u;
        u32 odd_g = ((k >> 8) & 1u) & (g & 1u);
        u64 off0 = u64(ch0) * 264ull;
        uint4 cur0 = fg_ld_nc4(w + ((base01 + off0) & ~15ull) + (col16 << 4));
        uint4 cur1 = fg_ld_nc4(w + ((base23 + off0) & ~15ull) + (col16 << 4));
        uint4 cur2;
        if (lane < 4u) cur2 = fg_ld_nc4(w + ((base_t + off0) & ~15ull) + 256u);
        for (u32 ch = ch0; ch < ch1; ch++) {
            u32 buf = (ch - ch0) & 1u;
            *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + h_row][col16 << 2]) = cur0;
            *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + 2u + h_row][col16 << 2]) = cur1;
            if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + lane][64u]) = cur2;
            prim::block_sync();
            if (ch + 1u < ch1) {
                u64 next_off = u64(ch + 1u) * 264ull;
                cur0 = fg_ld_nc4(w + ((base01 + next_off) & ~15ull) + (col16 << 4));
                cur1 = fg_ld_nc4(w + ((base23 + next_off) & ~15ull) + (col16 << 4));
                if (lane < 4u) cur2 = fg_ld_nc4(w + ((base_t + next_off) & ~15ull) + 256u);
            }
            const u32* sw0 = sm.sw[buf][g];
            const u32* sw1 = sm.sw[buf][g + 8u];
            u32 row_shift = (odd_g ^ (ch & 1u)) << 3u;
#pragma unroll
            for (u32 blk = 0u; blk < 2u; blk++) {
                u32 b_off = row_shift + warp_off + blk * 33u;
                u32 k_col = (ch << 8) + x_off + (blk << 5) + (t << 2);
                fg_mx_mma_blk<NT>(sw0, sw1, b_off, x, m, k, r0, k_col, g, t, lane, acc);
            }
        }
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
    if constexpr (SPLIT) {
        u64 ob_base = u64(ob) * ks * (u64(m) << 4);
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3);
            if (r0 + tr < m) {
                float v = sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] +
                          sm.red[3][tr][col];
                part[ob_base + (u64(p) * m + r0 + tr) * 16ull + col] = v;
            }
        }
        fg_splitk_reduce_tile<4u, 128u, false>(part, cnt, other, out, ob_base, ob, nb, ks, m, n, n0,
                                               r0, NT << 3, mode, is_last);
    } else {
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3);
            if (r0 + tr < m) {
                float v = sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] +
                          sm.red[3][tr][col];
                u64 off = u64(r0 + tr) * n + n0 + col;
                mma::store_y(out, off, matmul::epilogue<false>(v, other, off, n0 + col, mode));
            }
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
static __device__ __forceinline__ void fg_mx64_mma_sub(
    const u32* sw0, const u32* sw1, const u32 (*sx)[36], const u32* sxs,
    u32 base_off, u32 m_base, u32 g, u32 t, u32 lane, float acc[4][4]) {
    const u8 *sb0 = reinterpret_cast<const u8*>(sw0), *sb1 = reinterpret_cast<const u8*>(sw1);
    u32 sxs_v[4];
#pragma unroll
    for (u32 ti = 0u; ti < 4u; ti++) sxs_v[ti] = sxs[m_base + (ti << 3u) + g];
#pragma unroll
    for (u32 blk = 0u; blk < 4u; blk++) {
        u32 b_off = base_off + blk * 33u;
        u32 sa = (lane & 1u) ? u32(sb1[b_off]) : u32(sb0[b_off]);
        u32 q_off = b_off + 1u + (t << 2u);
        u32 a[4] = {fg_unaligned_u32(sw0, q_off), fg_unaligned_u32(sw1, q_off),
                    fg_unaligned_u32(sw0, q_off + 16u), fg_unaligned_u32(sw1, q_off + 16u)};
        u32 xu = (blk << 3u) + t, s_sh = blk << 3u;
#pragma unroll
        for (u32 ti = 0u; ti < 4u; ti++) {
            u32 xr = m_base + (ti << 3u) + g;
            u32 b[2] = {sx[xr][xu], sx[xr][xu + 4u]};
            mma::mma_mx8(acc[ti], a, b, sa, (sxs_v[ti] >> s_sh) & 0xFFu);
        }
    }
}
#else
static __device__ __forceinline__ u16 fg_u16_odd(const u32* s, u32 byte_off) {
    u32 w = byte_off >> 2, out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(s[w]), "r"(s[w + 1u]), "r"((byte_off & 3u) << 3));
    return static_cast<u16>(out);
}
#endif

template <bool SPLIT, bool FUSED = false>
static __device__ __forceinline__ void fg_mxfp8_r64(const mma::x_t* x, const u8* w,
                                                    const mma::o_t* other, mma::y_t* out,
                                                    float* part, u32* cnt, u32 m, u32 n, u32 k,
                                                    u32 mode, u32 ks, fg_mx64_smem& sm,
                                                    u32& is_last, u32 bx = blockIdx.x) {
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    u32 wm = warp >> 2, wn = warp & 3u, nb = (n + 63u) >> 6, r0 = blockIdx.y << 6;
    fg_mx_tile tl = fg_mx_tile_init<6u, SPLIT>(bx, nb, k, ks);
    u32 ob = tl.ob, p = tl.p, n0 = tl.n0, ch0 = tl.ch0, ch1 = tl.ch1;
    u32 n_base = wn << 4, m_base = wm << 5, odd_g = ((k >> 8) & 1u) & (g & 1u);
    u64 row_bytes = tl.row_bytes;
    float acc[4][4];
#pragma unroll
    for (u32 ti = 0u; ti < 4u; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if (tl.k512) {
        u64 off = u64(ch0 >> 1u) * 528ull, l16 = u64(lane) << 4u;
        uint4 cur[8];
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            u32 nr = warp + (i << 3u);
            cur[i] = (n0 + nr < n) ? fg_ld_nc4(w + u64(n0 + nr) * row_bytes + off + l16)
                                   : make_uint4(0u, 0u, 0u, 0u);
        }
        uint4 tail = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 64u && n0 + tid < n) tail = fg_ld_nc4(w + u64(n0 + tid) * row_bytes + off + 512ull);
        const u32 *sw0 = sm.s512.sw[n_base + g], *sw1 = sm.s512.sw[n_base + g + 8u];
        for (u32 ch = ch0; ch < ch1; ch += 2u) {
            if (ch > ch0) prim::block_sync();
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) {
                u32 nr = warp + (i << 3u);
                *reinterpret_cast<uint4*>(&sm.s512.sw[nr][lane << 2u]) = cur[i];
            }
            if (tid < 64u) *reinterpret_cast<uint4*>(&sm.s512.sw[tid][128u]) = tail;
            fg_mx64_quant_x(sm.s512.sx, sm.s512.sxs, x, m, k, r0, ch << 8u, tid);
            prim::block_sync();
            if (ch + 2u < ch1) {
                off += 528ull;
#pragma unroll
                for (u32 i = 0u; i < 8u; i++) {
                    u32 nr = warp + (i << 3u);
                    cur[i] = (n0 + nr < n) ? fg_ld_nc4(w + u64(n0 + nr) * row_bytes + off + l16)
                                           : make_uint4(0u, 0u, 0u, 0u);
                }
                if (tid < 64u && n0 + tid < n) {
                    tail = fg_ld_nc4(w + u64(n0 + tid) * row_bytes + off + 512ull);
                }
            }
#pragma unroll
            for (u32 sub = 0u; sub < 4u; sub++) {
                if (sub > 0u) {
                    prim::block_sync();
                    fg_mx64_quant_x(sm.s512.sx, sm.s512.sxs, x, m, k, r0,
                                    (ch << 8u) + (sub << 7u), tid);
                    prim::block_sync();
                }
                if (r0 + m_base < m) {
                    fg_mx64_mma_sub(sw0, sw1, sm.s512.sx, sm.s512.sxs, sub * 132u, m_base, g, t,
                                    lane, acc);
                }
            }
        }
    } else {
        u32 st0 = ch0 << 1u, st1 = ch1 << 1u, wr_row = tid >> 3u, wr_col = tid & 7u;
        u64 w_total = u64(n) * row_bytes;
        fg_mx64_load_sw(sm.s128.sw[0], w, n, n0, row_bytes, w_total, st0, tid, wr_row, wr_col);
        for (u32 s = st0; s < st1; s++) {
            u32 buf = (s - st0) & 1u;
            bool has_nxt = s + 1u < st1;
            fg_mx64_quant_x(sm.s128.sx, sm.s128.sxs, x, m, k, r0, s << 7u, tid);
            if (has_nxt) {
                fg_mx64_load_sw(sm.s128.sw[buf ^ 1u], w, n, n0, row_bytes, w_total, s + 1u, tid,
                                wr_row, wr_col);
                matmul::cp_wait1();
            } else {
                matmul::cp_wait0();
            }
            prim::block_sync();
            if (r0 + m_base < m) {
                fg_mx64_mma_sub(sm.s128.sw[buf][n_base + g], sm.s128.sw[buf][n_base + g + 8u],
                                sm.s128.sx, sm.s128.sxs, ((s & 3u) << 2u) ^ (odd_g << 3u), m_base,
                                g, t, lane, acc);
            }
            if (has_nxt) prim::block_sync();
        }
    }
#else
    u32 wr_row = tid >> 4, wr_col = tid & 15u, xr0 = tid >> 4, xc = (tid & 15u) << 2, xw = (tid & 15u) << 1;
    const u32 *sw0 = sm.sw[n_base + g], *sw1 = sm.sw[n_base + g + 8u];
    const u8 *sb0 = reinterpret_cast<const u8*>(sw0), *sb1 = reinterpret_cast<const u8*>(sw1);
    for (u32 ch = ch0; ch < ch1; ch++) {
        u64 ch_off = u64(ch) * 264ull;
#pragma unroll
        for (u32 dr = 0u; dr < 64u; dr += 16u) {
            u32 nr = wr_row + dr;
            u64 aligned = (u64(n0 + nr) * row_bytes + ch_off) & ~15ull;
            *reinterpret_cast<uint4*>(&sm.sw[nr][wr_col << 2]) =
                (n0 + nr < n) ? fg_ld_nc4(w + aligned + (wr_col << 4)) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64u) {
            u64 aligned = (u64(n0 + tid) * row_bytes + ch_off) & ~15ull;
            *reinterpret_cast<uint4*>(&sm.sw[tid][64u]) =
                (n0 + tid < n) ? fg_ld_nc4(w + aligned + 256u) : make_uint4(0u, 0u, 0u, 0u);
        }
        u32 row_shift = (odd_g ^ (ch & 1u)) << 3u;
        for (u32 sub = 0u; sub < 4u; sub++) {
            u32 k_sub = (ch << 8) + (sub << 6);
#pragma unroll
            for (u32 dr = 0u; dr < 64u; dr += 16u) {
                u32 r = xr0 + dr;
                uint2 hi = make_uint2(0u, 0u);
                if (r0 + r < m) {
                    float4 xv = mma::load_x4(x + u64(r0 + r) * k + k_sub + xc);
                    hi = make_uint2(mma::f32x2_to_f16x2(xv.x, xv.y), mma::f32x2_to_f16x2(xv.z, xv.w));
                }
                *reinterpret_cast<uint2*>(&sm.sxh[r][xw]) = hi;
            }
            prim::block_sync();
#pragma unroll
            for (u32 blk = 0u; blk < 2u; blk++) {
                u32 b_off = row_shift + ((sub << 1) + blk) * 33u, e0 = sb0[b_off], e1 = sb1[b_off];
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
                        mma::mma_m16n8k16(tmp[ti], a, bh);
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
#endif
    u32 col0 = n0 + n_base + g, col1 = col0 + 8u;
    if constexpr (SPLIT && FUSED) {
        u64 ob_base = u64(ob) * ks * (u64(m) << 6);
        u32 lc0 = n_base + g, lc1 = lc0 + 8u;
#pragma unroll
        for (u32 ti = 0u; ti < 4u; ti++) {
            u32 row0 = r0 + m_base + (ti << 3) + (t << 1);
            if (row0 < m) {
                u64 po0 = ob_base + (u64(p) * m + row0) * 64ull;
                if (col0 < n) part[po0 + lc0] = acc[ti][0];
                if (col1 < n) part[po0 + lc1] = acc[ti][2];
            }
            if (row0 + 1u < m) {
                u64 po1 = ob_base + (u64(p) * m + row0 + 1u) * 64ull;
                if (col0 < n) part[po1 + lc0] = acc[ti][1];
                if (col1 < n) part[po1 + lc1] = acc[ti][3];
            }
        }
        fg_splitk_reduce_tile<6u, 256u, true>(part, cnt, other, out, ob_base, ob, nb, ks, m, n, n0,
                                              r0, 64u, mode, is_last);
    } else {
#pragma unroll
        for (u32 ti = 0u; ti < 4u; ti++) {
            u32 row0 = r0 + m_base + (ti << 3) + (t << 1);
            if (row0 < m) {
                u64 off0 = u64(SPLIT ? (p * m + row0) : row0) * n;
                if (col0 < n) mma::store_y(out, off0 + col0, SPLIT ? acc[ti][0] : matmul::epilogue(acc[ti][0], other, off0 + col0, col0, mode));
                if (col1 < n) mma::store_y(out, off0 + col1, SPLIT ? acc[ti][2] : matmul::epilogue(acc[ti][2], other, off0 + col1, col1, mode));
            }
            if (row0 + 1u < m) {
                u64 off1 = u64(SPLIT ? (p * m + row0 + 1u) : (row0 + 1u)) * n;
                if (col0 < n) mma::store_y(out, off1 + col0, SPLIT ? acc[ti][1] : matmul::epilogue(acc[ti][1], other, off1 + col0, col0, mode));
                if (col1 < n) mma::store_y(out, off1 + col1, SPLIT ? acc[ti][3] : matmul::epilogue(acc[ti][3], other, off1 + col1, col1, mode));
            }
        }
    }
}

// Sums split-K partials in order and applies matmul epilogue.
extern "C" __global__ __launch_bounds__(256, MM_RED_BLK) void tessera_mm_reduce(
    const float* part, const mma::o_t* other, const u8* bias_p, mma::y_t* out, u32 m,
    u32 n, u32 ks, u32 mode) {
    u64 idx = u64(blockIdx.x) * 256u + threadIdx.x;
    u64 mn = u64(m) * n;
    if (idx >= mn) return;
    float v = 0.0f;
    for (u32 p = 0u; p < ks; p++) {
        v += part[u64(p) * mn + idx];
    }
    mma::store_y(out, idx, matmul::epilogue(v, other, idx, u32(idx % n), mode, bias_p));
}

#define FG_MX_R_DEF(NAME, TH, BLK, SMEM, RUN)                                                \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                              \
        const mma::x_t* x, const u8* w, const mma::o_t* other, mma::y_t* out,    \
        u32 m, u32 n, u32 k, u32 mode) {                                                     \
        __shared__ SMEM sm;                                                                  \
        __shared__ u32 is_last;                                                              \
        RUN(x, w, other, out, nullptr, nullptr, m, n, k, mode, 1u, sm, is_last);             \
    }

#define FG_MX_FSK_DEF(NAME, TH, BLK, SMEM, RUN)                                              \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                              \
        const mma::x_t* x, const u8* w, const mma::o_t* other, mma::y_t* out,    \
        u32 m, u32 n, u32 k, u32 mode, u32 ks, float* part, u32* cnt) {                      \
        __shared__ SMEM sm;                                                                  \
        __shared__ u32 is_last;                                                              \
        RUN(x, w, other, out, part, cnt, m, n, k, mode, ks, sm, is_last);                    \
    }

#define FG_MX_DEF(NAME, TH, BLK, SMEM, RUN)                                                  \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                              \
        const mma::x_t* x, const u8* w, const mma::o_t* other, mma::y_t* out,    \
        u32 m, u32 n, u32 k, u32 mode) {                                                     \
        __shared__ SMEM sm;                                                                  \
        u32 is_last = 0u;                                                                    \
        RUN(x, w, other, out, nullptr, nullptr, m, n, k, mode, 1u, sm, is_last);             \
    }

#define FG_MX_SK_DEF(NAME, TH, BLK, SMEM, RUN)                                               \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                              \
        const mma::x_t* x, const u8* w, const mma::o_t* other, mma::y_t* out,    \
        u32 m, u32 n, u32 k, u32 mode, u32 ks) {                                             \
        __shared__ SMEM sm;                                                                  \
        u32 is_last = 0u;                                                                    \
        RUN(x, w, other, out, nullptr, nullptr, m, n, k, mode, ks, sm, is_last);             \
    }

template <bool R64> struct fg_mx_multi_smem { using type = fg_mx_smem; };
template <> struct fg_mx_multi_smem<true> { using type = fg_mx64_smem; };

template <u32 NT, bool SPLIT, bool R64>
static __device__ __forceinline__ void fg_mxfp8_multi_run(
    const mma::x_t* x, const u8* w, mma::y_t* y, float* part, u32* cnt, u32 m, u32 n, u32 k,
    u32 ks, u32 p, u32 ob_base, u32 ob_l) {
    constexpr u32 SH = R64 ? 6u : 4u;
    __shared__ typename fg_mx_multi_smem<R64>::type sm;
    __shared__ u32 is_last;
    float* p_ptr = SPLIT ? (part + u64(ob_base) * ks * (u64(m) << SH)) : nullptr;
    u32* c_ptr = SPLIT ? (cnt + ob_base) : nullptr;
    u32 bx_l = SPLIT ? (p * (n >> SH) + ob_l) : ob_l;
    if constexpr (R64) {
        fg_mxfp8_r64<SPLIT, SPLIT>(x, w, nullptr, y, p_ptr, c_ptr, m, n, k, 0u, ks, sm, is_last,
                                   bx_l);
    } else {
        fg_mxfp8_mm<NT, SPLIT>(x, w, nullptr, y, p_ptr, c_ptr, m, n, k, 0u, ks, sm, is_last, bx_l);
    }
}

template <u32 NT, bool SPLIT, bool R64 = false>
static __device__ __forceinline__ void fg_mxfp8_m2(
    const mma::x_t* x, const u8* w0, const u8* w1, mma::y_t* y0, mma::y_t* y1,
    float* part, u32* cnt, u32 m, u32 n0, u32 n1, u32 k, u32 ks) {
    constexpr u32 SH = R64 ? 6u : 4u;
    u32 nb0 = n0 >> SH, tot = nb0 + (n1 >> SH);
    u32 p = SPLIT ? (blockIdx.x / tot) : 0u, bx = SPLIT ? (blockIdx.x % tot) : blockIdx.x;
    bool s1 = bx >= nb0;
    u32 n = s1 ? n1 : n0, ob_base = s1 ? nb0 : 0u;
    fg_mxfp8_multi_run<NT, SPLIT, R64>(x, s1 ? w1 : w0, s1 ? y1 : y0, part, cnt, m, n, k, ks, p,
                                       ob_base, bx - ob_base);
}

template <u32 NT, bool SPLIT, bool R64 = false>
static __device__ __forceinline__ void fg_mxfp8_m3(
    const mma::x_t* x, const u8* w0, const u8* w1, const u8* w2, mma::y_t* y0,
    mma::y_t* y1, mma::y_t* y2, float* part, u32* cnt, u32 m, u32 n0, u32 n1, u32 n2,
    u32 k, u32 ks) {
    constexpr u32 SH = R64 ? 6u : 4u;
    u32 nb0 = n0 >> SH, nb01 = nb0 + (n1 >> SH), tot = nb01 + (n2 >> SH);
    u32 p = SPLIT ? (blockIdx.x / tot) : 0u, bx = SPLIT ? (blockIdx.x % tot) : blockIdx.x;
    const u8* w = (bx < nb0) ? w0 : (bx < nb01 ? w1 : w2);
    mma::y_t* y = (bx < nb0) ? y0 : (bx < nb01 ? y1 : y2);
    u32 n = (bx < nb0) ? n0 : (bx < nb01 ? n1 : n2);
    u32 ob_base = (bx < nb0) ? 0u : (bx < nb01 ? nb0 : nb01);
    fg_mxfp8_multi_run<NT, SPLIT, R64>(x, w, y, part, cnt, m, n, k, ks, p, ob_base, bx - ob_base);
}

#define FG_MX_M2_DEF(NAME, TH, BLK, RUN)                                                           \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                                    \
        const mma::x_t* x, const u8* w0, const u8* w1, mma::y_t* y0, mma::y_t* y1,                 \
        u32 m, u32 n0, u32 n1, u32 k) {                                                            \
        RUN(x, w0, w1, y0, y1, nullptr, nullptr, m, n0, n1, k, 1u);                                \
    }

#define FG_MX_M3_DEF(NAME, TH, BLK, RUN)                                                           \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                                    \
        const mma::x_t* x, const u8* w0, const u8* w1, const u8* w2, mma::y_t* y0,                 \
        mma::y_t* y1, mma::y_t* y2, u32 m, u32 n0, u32 n1, u32 n2, u32 k) {                        \
        RUN(x, w0, w1, w2, y0, y1, y2, nullptr, nullptr, m, n0, n1, n2, k, 1u);                    \
    }

#define FG_MX_M2_SK_DEF(NAME, TH, BLK, RUN)                                                        \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                                    \
        const mma::x_t* x, const u8* w0, const u8* w1, mma::y_t* y0, mma::y_t* y1,                 \
        u32 m, u32 n0, u32 n1, u32 k, u32 ks, float* part, u32* cnt) {                             \
        RUN(x, w0, w1, y0, y1, part, cnt, m, n0, n1, k, ks);                                       \
    }

#define FG_MX_M3_SK_DEF(NAME, TH, BLK, RUN)                                                        \
    extern "C" __global__ __launch_bounds__(TH, BLK) void NAME(                                    \
        const mma::x_t* x, const u8* w0, const u8* w1, const u8* w2, mma::y_t* y0,                 \
        mma::y_t* y1, mma::y_t* y2, u32 m, u32 n0, u32 n1, u32 n2, u32 k, u32 ks,                  \
        float* part, u32* cnt) {                                                                   \
        RUN(x, w0, w1, w2, y0, y1, y2, part, cnt, m, n0, n1, n2, k, ks);                           \
    }

// Streaming MXFP8 Tensor-Core matmul, up to 8 rows per block.
FG_MX_R_DEF(tessera_mm_mxfp8_r8, 128, MM_MX_R8_BLK, fg_mx_smem, (fg_mxfp8_mm<1u, false>))
// Split-K MXFP8 Tensor-Core matmul, up to 8 rows per block.
FG_MX_FSK_DEF(tessera_mm_mxfp8_r8_sk, 128, MM_MX_R8_SK_BLK, fg_mx_smem, (fg_mxfp8_mm<1u, true>))
// Streaming MXFP8 Tensor-Core matmul, up to 16 rows per block.
FG_MX_R_DEF(tessera_mm_mxfp8_r16, 128, MM_MX_R16_BLK, fg_mx_smem, (fg_mxfp8_mm<2u, false>))
// Split-K MXFP8 Tensor-Core matmul, up to 16 rows per block.
FG_MX_FSK_DEF(tessera_mm_mxfp8_r16_sk, 128, MM_MX_R16_SK_BLK, fg_mx_smem, (fg_mxfp8_mm<2u, true>))
// Streaming MXFP8 Tensor-Core matmul, up to 32 rows per block.
FG_MX_R_DEF(tessera_mm_mxfp8_r32, 128, MM_MX_R32_BLK, fg_mx_smem, (fg_mxfp8_mm<4u, false>))
// Split-K MXFP8 Tensor-Core matmul, up to 32 rows per block.
FG_MX_FSK_DEF(tessera_mm_mxfp8_r32_sk, 128, MM_MX_R32_SK_BLK, fg_mx_smem, (fg_mxfp8_mm<4u, true>))
// Multi-output streaming MXFP8 matmul sharing one input activation.
FG_MX_M2_DEF(tessera_mm_mxfp8_r8_m2, 128, MM_MX_R8_BLK, (fg_mxfp8_m2<1u, false>))
FG_MX_M3_DEF(tessera_mm_mxfp8_r8_m3, 128, MM_MX_R8_BLK, (fg_mxfp8_m3<1u, false>))
FG_MX_M2_DEF(tessera_mm_mxfp8_r16_m2, 128, MM_MX_R16_BLK, (fg_mxfp8_m2<2u, false>))
FG_MX_M3_DEF(tessera_mm_mxfp8_r16_m3, 128, MM_MX_R16_BLK, (fg_mxfp8_m3<2u, false>))
FG_MX_M2_DEF(tessera_mm_mxfp8_r32_m2, 128, MM_MX_R32_BLK, (fg_mxfp8_m2<4u, false>))
FG_MX_M3_DEF(tessera_mm_mxfp8_r32_m3, 128, MM_MX_R32_BLK, (fg_mxfp8_m3<4u, false>))
FG_MX_M2_DEF(tessera_mm_mxfp8_r64_m2, 256, MM_MX_R64_BLK, (fg_mxfp8_m2<1u, false, true>))
FG_MX_M3_DEF(tessera_mm_mxfp8_r64_m3, 256, MM_MX_R64_BLK, (fg_mxfp8_m3<1u, false, true>))
// Split-K multi-output streaming MXFP8 matmul sharing one input activation.
FG_MX_M2_SK_DEF(tessera_mm_mxfp8_r8_m2_sk, 128, MM_MX_R8_SK_BLK, (fg_mxfp8_m2<1u, true>))
FG_MX_M3_SK_DEF(tessera_mm_mxfp8_r8_m3_sk, 128, MM_MX_R8_SK_BLK, (fg_mxfp8_m3<1u, true>))
FG_MX_M2_SK_DEF(tessera_mm_mxfp8_r16_m2_sk, 128, MM_MX_R16_SK_BLK, (fg_mxfp8_m2<2u, true>))
FG_MX_M3_SK_DEF(tessera_mm_mxfp8_r16_m3_sk, 128, MM_MX_R16_SK_BLK, (fg_mxfp8_m3<2u, true>))
FG_MX_M2_SK_DEF(tessera_mm_mxfp8_r32_m2_sk, 128, MM_MX_R32_SK_BLK, (fg_mxfp8_m2<4u, true>))
FG_MX_M3_SK_DEF(tessera_mm_mxfp8_r32_m3_sk, 128, MM_MX_R32_SK_BLK, (fg_mxfp8_m3<4u, true>))
FG_MX_M2_SK_DEF(tessera_mm_mxfp8_r64_m2_sk, 256, MM_MX_R64_SK_BLK, (fg_mxfp8_m2<1u, true, true>))
FG_MX_M3_SK_DEF(tessera_mm_mxfp8_r64_m3_sk, 256, MM_MX_R64_SK_BLK, (fg_mxfp8_m3<1u, true, true>))
// Staged-X MXFP8 Tensor-Core matmul, 64x64 per block.
FG_MX_DEF(tessera_mm_mxfp8_r64, 256, MM_MX_R64_BLK, fg_mx64_smem, (fg_mxfp8_r64<false>))
// Split-K staged-X MXFP8 Tensor-Core matmul, 64x64 per block.
FG_MX_SK_DEF(tessera_mm_mxfp8_r64_sk, 256, MM_MX_R64_SK_BLK, fg_mx64_smem, (fg_mxfp8_r64<true>))

#undef FG_MX_R_DEF
#undef FG_MX_FSK_DEF
#undef FG_MX_DEF
#undef FG_MX_SK_DEF
#undef FG_MX_M2_DEF
#undef FG_MX_M3_DEF
#undef FG_MX_M2_SK_DEF
#undef FG_MX_M3_SK_DEF

#endif
