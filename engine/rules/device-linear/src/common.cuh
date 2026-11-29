using namespace tessera;

#if defined(TESSERA_CUDA)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void dl_cp16(void* smem, const void* gmem, bool pred) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    if (pred) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem));
    else *reinterpret_cast<uint4*>(smem) = make_uint4(0u, 0u, 0u, 0u);
}
static __device__ __forceinline__ void dl_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
static __device__ __forceinline__ void dl_cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
static __device__ __forceinline__ void dl_cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
#else
static __device__ __forceinline__ void dl_cp16(void* smem, const void* gmem, bool pred) {
    *reinterpret_cast<uint4*>(smem) = pred ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0u, 0u, 0u, 0u);
}
static __device__ __forceinline__ void dl_cp_commit() {}
static __device__ __forceinline__ void dl_cp_wait1() {}
static __device__ __forceinline__ void dl_cp_wait0() {}
#endif

static __device__ __forceinline__ float dl_silu(float v) { return v / (1.0f + expf(-v)); }
static __device__ __forceinline__ float dl_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
static __device__ __forceinline__ float dl_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}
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
    u32 base = VIT ? (mode & 15u) : mode;
    if (base == 1u) return v + trellis::load_o(other, off);
    if (base == 2u) return v + trellis::load_o(other, col);
    if (base == 3u) return dl_silu(v) * trellis::load_o(other, off);
    if (base == 4u) return v * trellis::load_o(other, off);
    if (base == 5u) return dl_silu(v);
    if constexpr (VIT) {
        if (base == 6u) return dl_gelu_tanh(v + trellis::load_o(other, col));
        if (base == 7u) return dl_gelu(v + trellis::load_o(other, col));
        if (base == 8u) {
            return v + dl_load_b1(bias_p, col, (mode & 16u) != 0u) + trellis::load_o(other, off);
        }
    }
    return v;
}

static __device__ __forceinline__ void dl_apply_epi4(const trellis::o_t* other, u64 off,
                                                     const float b[4], float v[4], u32 mode) {
    u32 base = mode & 15u;
    if (base == 1u || base == 3u || base == 4u || base == 8u) {
        float o[4];
        trellis::load_o4(other + off, o);
        if (base == 1u) { v[0] += o[0]; v[1] += o[1]; v[2] += o[2]; v[3] += o[3]; }
        else if (base == 8u) { v[0] += b[0] + o[0]; v[1] += b[1] + o[1]; v[2] += b[2] + o[2]; v[3] += b[3] + o[3]; }
        else if (base == 3u) { v[0] = dl_silu(v[0]) * o[0]; v[1] = dl_silu(v[1]) * o[1]; v[2] = dl_silu(v[2]) * o[2]; v[3] = dl_silu(v[3]) * o[3]; }
        else { v[0] *= o[0]; v[1] *= o[1]; v[2] *= o[2]; v[3] *= o[3]; }
    } else if (base == 2u) { v[0] += b[0]; v[1] += b[1]; v[2] += b[2]; v[3] += b[3]; }
    else if (base == 5u) { v[0] = dl_silu(v[0]); v[1] = dl_silu(v[1]); v[2] = dl_silu(v[2]); v[3] = dl_silu(v[3]); }
    else if (base == 6u) { v[0] = dl_gelu_tanh(v[0] + b[0]); v[1] = dl_gelu_tanh(v[1] + b[1]); v[2] = dl_gelu_tanh(v[2] + b[2]); v[3] = dl_gelu_tanh(v[3] + b[3]); }
    else if (base == 7u) { v[0] = dl_gelu(v[0] + b[0]); v[1] = dl_gelu(v[1] + b[1]); v[2] = dl_gelu(v[2] + b[2]); v[3] = dl_gelu(v[3] + b[3]); }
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
    if (mode == 0u) return make_float2(v0, v1);
    if (mode == 5u) return make_float2(dl_silu(v0), dl_silu(v1));
    bool is_bias = (mode == 2u || mode == 6u || mode == 7u);
    float2 b = trellis::load_o2(other + (is_bias ? u64(col) : off));
    if (mode == 1u || mode == 2u) return make_float2(v0 + b.x, v1 + b.y);
    if (mode == 3u) return make_float2(dl_silu(v0) * b.x, dl_silu(v1) * b.y);
    if (mode == 6u) return make_float2(dl_gelu_tanh(v0 + b.x), dl_gelu_tanh(v1 + b.y));
    if (mode == 7u) return make_float2(dl_gelu(v0 + b.x), dl_gelu(v1 + b.y));
    return make_float2(v0 * b.x, v1 * b.y);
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

#endif
