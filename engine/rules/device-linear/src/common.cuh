#include <tessera/1/epilogue>

using namespace tessera;

#if defined(TESSERA_CUDA)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void dl_cp16(void* smem, const void* gmem, bool pred) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    if (pred) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem));
    else *reinterpret_cast<uint4*>(smem) = make_uint4(0u, 0u, 0u, 0u);
}
static __device__ __forceinline__ void dl_cp8(void* smem, const void* gmem, bool pred) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    if (pred) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(dst), "l"(gmem));
    else *reinterpret_cast<uint2*>(smem) = make_uint2(0u, 0u);
}
static __device__ __forceinline__ void dl_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
static __device__ __forceinline__ void dl_cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
static __device__ __forceinline__ void dl_cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
#else
static __device__ __forceinline__ void dl_cp16(void* smem, const void* gmem, bool pred) {
    *reinterpret_cast<uint4*>(smem) = pred ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0u, 0u, 0u, 0u);
}
static __device__ __forceinline__ void dl_cp8(void* smem, const void* gmem, bool pred) {
    *reinterpret_cast<uint2*>(smem) = pred ? *reinterpret_cast<const uint2*>(gmem) : make_uint2(0u, 0u);
}
static __device__ __forceinline__ void dl_cp_commit() {}
static __device__ __forceinline__ void dl_cp_wait1() {}
static __device__ __forceinline__ void dl_cp_wait0() {}
#endif

static __device__ __forceinline__ float dl_load_b1(const u8* p, u32 col, bool bf16) {
    return bf16 ? __uint_as_float(u32(reinterpret_cast<const u16*>(p)[col]) << 16u)
                : reinterpret_cast<const float*>(p)[col];
}
static __device__ __forceinline__ void dl_load_b4(const u8* p, u32 col, bool bf16, float b[4]) {
    if (bf16) {
        uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + col);
        b[0] = __uint_as_float(w.x << 16u); b[1] = __uint_as_float(w.x & 0xFFFF0000u);
        b[2] = __uint_as_float(w.y << 16u); b[3] = __uint_as_float(w.y & 0xFFFF0000u);
    } else {
        trellis::load4(reinterpret_cast<const float*>(p) + col, b);
    }
}

template <bool VIT = true>
static __device__ __forceinline__ float dl_epilogue(float v, const trellis::o_t* other, u64 off,
                                                    u32 col, u32 mode, const u8* bias_p = nullptr) {
    u32 code = VIT ? epi::code(mode) : mode;
    if (!VIT && code >= EPI_GELU_TANH && code <= EPI_BIAS_ADD) return v;
    if (code == EPI_BIAS_ADD) v = v + dl_load_b1(bias_p, col, epi::bias_bf16(mode));
    float o = 0.0f;
    if (epi::per_out(code)) o = trellis::load_o(other, off);
    else if (epi::per_col(code)) o = trellis::load_o(other, col);
    return epi::apply(v, code, o);
}

// Bias and residual add before `v` for EPI_BIAS_ADD.
static __device__ __forceinline__ void dl_apply_epi4(const trellis::o_t* other, u64 off,
                                                     const float b[4], float v[4], u32 mode) {
    u32 code = epi::code(mode);
    float o[4] = {b[0], b[1], b[2], b[3]};
    if (epi::per_out(code)) {
        trellis::load_o4(other + off, o);
        if (code == EPI_BIAS_ADD) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) o[i] = b[i] + o[i];
        }
    }
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] = epi::apply(v[i], code, o[i]);
}

static __device__ __forceinline__ void dl_swizzle(u32 nb, u32 mb, u32 ob_in, u32 by_in, u32& bx,
                                                  u32& by, u32 sw = 8u) {
    u32 lin = by_in * nb + ob_in, grp_sz = sw * mb;
    u32 gid = lin / grp_sz, rem = lin - gid * grp_sz;
    u32 first_n = gid * sw, width = min(sw, nb - first_n);
    by = rem / width;
    bx = first_n + (rem - by * width);
}

static __device__ __forceinline__ void dl_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)d; (void)a; (void)b;
#endif
}

#if defined(X_BF16)
static __device__ __forceinline__ void dl_stage_bf16_x4(const u16* xp, bool ok, u32* dst_h) {
    *reinterpret_cast<uint2*>(dst_h) = ok ? *reinterpret_cast<const uint2*>(xp) : make_uint2(0u, 0u);
}
#else
static __device__ __forceinline__ void dl_stage_bf16_x4(const float* xp, bool ok, u32* dst_h,
                                                        u32* dst_l) {
    uint2 hi = make_uint2(0u, 0u), lo = make_uint2(0u, 0u);
    if (ok) {
        float4 xv = *reinterpret_cast<const float4*>(xp);
        u32 h0 = trellis::f32x2_to_bf16x2(xv.x, xv.y);
        u32 h1 = trellis::f32x2_to_bf16x2(xv.z, xv.w);
        hi = make_uint2(h0, h1);
        lo = make_uint2(
            trellis::f32x2_to_bf16x2(xv.x - __uint_as_float(h0 << 16u),
                                     xv.y - __uint_as_float(h0 & 0xFFFF0000u)),
            trellis::f32x2_to_bf16x2(xv.z - __uint_as_float(h1 << 16u),
                                     xv.w - __uint_as_float(h1 & 0xFFFF0000u)));
    }
    *reinterpret_cast<uint2*>(dst_h) = hi;
    *reinterpret_cast<uint2*>(dst_l) = lo;
}
#endif

static __device__ __forceinline__ float fg_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

static __device__ __forceinline__ uint4 fg_ld_nc4(const void* p) {
    u32 d[4];
    trellis::ld_nc_v4(static_cast<const u8*>(p), d);
    return make_uint4(d[0], d[1], d[2], d[3]);
}

static __device__ __forceinline__ uint2 fg_ld_nc2(const void* p) {
    uint2 v;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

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

static __device__ __forceinline__ u32 fg_unaligned_u32(const u32* s, u32 byte_off) {
    u32 w = byte_off >> 2;
    u32 sh = (byte_off & 3u) << 3;
    if (sh == 0u) return s[w];
    u32 out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(s[w]), "r"(s[w + 1u]), "r"(sh));
    return out;
}

static __device__ __forceinline__ float2 fg_epilogue2(float v0, float v1, const trellis::o_t* other,
                                                      u64 off, u32 col, u32 mode) {
    if (mode == EPI_NONE) return make_float2(v0, v1);
    float2 o = make_float2(0.0f, 0.0f);
    if (epi::per_out(mode) || epi::per_col(mode)) {
        o = trellis::load_o2(other + (epi::per_col(mode) ? u64(col) : off));
    }
    return make_float2(epi::apply(v0, mode, o.x), epi::apply(v1, mode, o.y));
}

template <u32 KS>
struct alignas(16) fg_bf16_smem {
    u32 sxh[KS][16][36];
#if !defined(X_BF16)
    u32 sxl[KS][16][36];
#endif
    union {
        u32 sw[4][8][36];
        float4 red[2][32];
    } u;
};

template <u32 KS, bool SPLIT>
static __device__ __forceinline__ void fg_bf16_mm(const trellis::x_t* x, const u16* w,
                                                  const trellis::o_t* other, trellis::y_t* out,
                                                  u32 m, u32 n, u32 k, u32 w_stride, u32 x_rs,
                                                  u32 o_rs, u32 r0, u32 mode, u32 ks,
                                                  fg_bf16_smem<KS>& sm) {
    constexpr u32 NTILES = 4u / KS;
    constexpr u32 BN = 8u * NTILES;
    constexpr u32 BK = 64u * KS;
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    u32 wt = warp % NTILES, kp = warp / NTILES, nb = n / BN;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    u32 n0 = ob * BN + (wt << 3), chunks = k / BK, ch_per = SPLIT ? (chunks / ks) : chunks;
    u32 k_begin = SPLIT ? (p * ch_per * BK) : 0u, k_end = SPLIT ? (k_begin + ch_per * BK) : k;
    const u16* wr = w + u64(n0 + g) * w_stride + (kp << 6);
    u32 xr = threadIdx.x >> 4, xc = (threadIdx.x & 15u) << 2, xw = (threadIdx.x & 15u) << 1;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 cur0 = fg_ld_nc4(wr + k_begin + (t << 3));
    uint4 cur1 = fg_ld_nc4(wr + k_begin + 32u + (t << 3));
    for (u32 k0 = k_begin; k0 < k_end; k0 += BK) {
#pragma unroll
        for (u32 s = 0u; s < KS; s++) {
#pragma unroll
            for (u32 dr = 0u; dr < 16u; dr += 8u) {
                u32 r = xr + dr;
                const trellis::x_t* xp = x + u64(r0 + r) * x_rs + k0 + (s << 6) + xc;
#if defined(X_BF16)
                dl_stage_bf16_x4(xp, r0 + r < m, &sm.sxh[s][r][xw]);
#else
                dl_stage_bf16_x4(xp, r0 + r < m, &sm.sxh[s][r][xw], &sm.sxl[s][r][xw]);
#endif
            }
        }
        *reinterpret_cast<uint4*>(&sm.u.sw[warp][g][t << 2]) = cur0;
        *reinterpret_cast<uint4*>(&sm.u.sw[warp][g][16u + (t << 2)]) = cur1;
        prim::block_sync();
        if (k0 + BK < k_end) {
            cur0 = fg_ld_nc4(wr + k0 + BK + (t << 3));
            cur1 = fg_ld_nc4(wr + k0 + BK + 32u + (t << 3));
        }
#pragma unroll
        for (u32 ks_i = 0u; ks_i < 4u; ks_i++) {
            u32 off = (ks_i << 3) + t;
            u32 ah[4] = {sm.sxh[kp][g][off], sm.sxh[kp][g + 8u][off], sm.sxh[kp][g][off + 4u],
                         sm.sxh[kp][g + 8u][off + 4u]};
            u32 b[2] = {sm.u.sw[warp][g][off], sm.u.sw[warp][g][off + 4u]};
            dl_mma_bf16(acc, ah, b);
#if !defined(X_BF16)
            u32 al[4] = {sm.sxl[kp][g][off], sm.sxl[kp][g + 8u][off], sm.sxl[kp][g][off + 4u],
                         sm.sxl[kp][g + 8u][off + 4u]};
            dl_mma_bf16(acc, al, b);
#endif
        }
        prim::block_sync();
    }
    if constexpr (KS == 2u) {
        if (kp == 1u) sm.u.red[wt][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        prim::block_sync();
        if (kp != 0u) return;
        float4 pr = sm.u.red[wt][lane];
        acc[0] += pr.x; acc[1] += pr.y; acc[2] += pr.z; acc[3] += pr.w;
    }
    u32 col = n0 + (t << 1);
    if constexpr (SPLIT) {
        if (r0 + g < m) trellis::store_y2(out + (u64(p) * m + r0 + g) * n + col, acc[0], acc[1]);
        if (r0 + g + 8u < m) trellis::store_y2(out + (u64(p) * m + r0 + g + 8u) * n + col, acc[2], acc[3]);
    } else {
        if (r0 + g < m) {
            u64 off = u64(r0 + g) * o_rs + col;
            float2 v = fg_epilogue2(acc[0], acc[1], other, off, col, mode);
            trellis::store_y2(out + off, v.x, v.y);
        }
        if (r0 + g + 8u < m) {
            u64 off = u64(r0 + g + 8u) * o_rs + col;
            float2 v = fg_epilogue2(acc[2], acc[3], other, off, col, mode);
            trellis::store_y2(out + off, v.x, v.y);
        }
    }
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
    u32 n, u32 k, u32 w_stride, u32 x_rs, u32 o_rs, u32 r0, u32 mode, u32 ks,
    fg_bf16_coal_smem& sm) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    u32 nb = n >> 4;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    u32 n0 = ob << 4, chunks = k >> 8, ch_per = SPLIT ? (chunks / ks) : chunks;
    u32 k_begin = SPLIT ? (p * ch_per * 256u) : 0u, k_end = k_begin + ch_per * 256u;
    u32 r_base = warp << 2, w_off = warp << 5;
    const u16* wr = w + u64(n0 + r_base) * w_stride + (lane << 3);
    u64 pol = fg_evict_pol();
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 cur0 = fg_ld_evict4(wr + k_begin, pol);
    uint4 cur1 = fg_ld_evict4(wr + w_stride + k_begin, pol);
    uint4 cur2 = fg_ld_evict4(wr + 2ull * w_stride + k_begin, pol);
    uint4 cur3 = fg_ld_evict4(wr + 3ull * w_stride + k_begin, pol);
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
            cur1 = fg_ld_evict4(wn + w_stride, pol);
            cur2 = fg_ld_evict4(wn + 2ull * w_stride, pol);
            cur3 = fg_ld_evict4(wn + 3ull * w_stride, pol);
        }
#pragma unroll
        for (u32 ki = 0u; ki < 4u; ki++) {
            u32 off = (ki << 3) + t, k_col = k0 + (warp << 6) + (ki << 4) + (t << 1);
            u32 ah[4] = {0u, 0u, 0u, 0u}, al[4] = {0u, 0u, 0u, 0u};
            if (row0 < m) fg_bf16_load_row(x + u64(row0) * x_rs + k_col, ah[0], ah[2], al[0], al[2]);
            if (row1 < m) fg_bf16_load_row(x + u64(row1) * x_rs + k_col, ah[1], ah[3], al[1], al[3]);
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
            u64 off = u64(SPLIT ? (p * m + r0 + tr) : (r0 + tr)) * (SPLIT ? n : o_rs) + n0 + col;
            trellis::store_y(out, off, SPLIT ? v : dl_epilogue(v, other, off, n0 + col, mode));
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
struct alignas(16) fg_mx64_smem {
    u32 sw[2][64][36];
    u32 sx[64][36];
    u32 sxs[64];
};

static __device__ __forceinline__ void fg_mx64_load_sw(
    u32 (*sw_buf)[36], const u8* w, u32 n, u32 n0, u64 row_bytes, u64 w_total,
    u32 st, u32 tid, u32 wr_row, u32 wr_col) {
    u64 st_off = u64(st) * 132ull;
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += 32u) {
        u32 nr = wr_row + dr;
        u64 aligned = (u64(n0 + nr) * row_bytes + st_off) & ~15ull;
        dl_cp16(&sw_buf[nr][wr_col << 2u], w + aligned + (wr_col << 4u), n0 + nr < n);
    }
    if (tid < 64u) {
        bool ok = n0 + tid < n;
        u64 aligned = (u64(n0 + tid) * row_bytes + st_off) & ~15ull;
        if (ok && aligned + 144ull > w_total) dl_cp8(&sw_buf[tid][32u], w + aligned + 128u, true);
        else dl_cp16(&sw_buf[tid][32u], w + aligned + 128u, ok);
    }
    dl_cp_commit();
}

static __device__ __forceinline__ void fg_mx64_quant_x(
    fg_mx64_smem& sm, const trellis::x_t* x, u32 m, u32 k, u32 r0, u32 k_st, u32 tid) {
    u32 xr = tid >> 5u, qb = (tid >> 3u) & 3u, sub = tid & 7u;
    u32 xcol = (qb << 3u) + sub, k_col = k_st + (xcol << 2u);
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += 8u) {
        u32 r = dr + xr;
        if (r0 + r < m) {
            float4 v = trellis::load_x4(x + u64(r0 + r) * k + k_col);
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4u));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2u));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1u));
            float inv;
            u32 e = trellis::mx_scale(amax, inv);
            u16 p0 = trellis::f2_e4m3x2(v.x * inv, v.y * inv);
            u16 p1 = trellis::f2_e4m3x2(v.z * inv, v.w * inv);
            sm.sx[r][xcol] = u32(p0) | (u32(p1) << 16u);
            if (sub == 0u) reinterpret_cast<u8*>(&sm.sxs[r])[qb] = u8(e);
        } else {
            sm.sx[r][xcol] = 0u;
            if (sub == 0u) reinterpret_cast<u8*>(&sm.sxs[r])[qb] = 0u;
        }
    }
}
#else
struct alignas(16) fg_mx64_smem {
    u32 sw[64][72];
    u32 sxh[64][36];
};
#endif

#endif

#if defined(TESSERA_HIP)

// Wave32 sum and BF16 dot helpers for HIP GEMV.
TESSERA_FN float wave_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
    return v;
}

TESSERA_FN void unpack8_bf16(uint4 wv, float (&w)[8]) {
    w[0] = __uint_as_float(wv.x << 16u);
    w[1] = __uint_as_float(wv.x & 0xFFFF0000u);
    w[2] = __uint_as_float(wv.y << 16u);
    w[3] = __uint_as_float(wv.y & 0xFFFF0000u);
    w[4] = __uint_as_float(wv.z << 16u);
    w[5] = __uint_as_float(wv.z & 0xFFFF0000u);
    w[6] = __uint_as_float(wv.w << 16u);
    w[7] = __uint_as_float(wv.w & 0xFFFF0000u);
}

TESSERA_FN float fma8(float s, const float (&w)[8], float4 x0, float4 x1) {
    s = fmaf(w[0], x0.x, s);
    s = fmaf(w[1], x0.y, s);
    s = fmaf(w[2], x0.z, s);
    s = fmaf(w[3], x0.w, s);
    s = fmaf(w[4], x1.x, s);
    s = fmaf(w[5], x1.y, s);
    s = fmaf(w[6], x1.z, s);
    return fmaf(w[7], x1.w, s);
}

#endif
#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

// Scalar activation or gated multiply epilogue for GEMV.
TESSERA_FN float dl_gemv_act(float v, u32 mode, float a, float b, const float* other, u32 row) {
    if (mode == 1u) return epi::silu(a * v);
    if (mode == 2u) return b / (1.0f + expf(-(a * v)));
    if (mode == 3u) return tanhf(a * v);
    if (mode == 4u) return (1.0f / (1.0f + expf(-v))) * other[row];
    if (mode == 5u) return tanhf(v) * other[row];
    return v;
}

#endif
