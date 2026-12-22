// W8A8 int8 Tensor-Core prep and MMA helpers for cuda_int8_g.

#ifndef TESSERA_INT8_G_A8_CUH
#define TESSERA_INT8_G_A8_CUH

#if defined(TESSERA_CUDA)

#ifndef I8G_G
#define I8G_G 64u
#endif
#ifndef I8G_TAIL
#define I8G_TAIL 0
#endif
#ifndef I8G_A8_PREP_THREADS
#define I8G_A8_PREP_THREADS 256u
#endif
#ifndef I8G_A8_PREP_BLK
#define I8G_A8_PREP_BLK 4u
#endif

namespace {

TESSERA_FN float i8g_a8_rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

TESSERA_FN u32 i8g_a8_pack4(float a, float b, float c, float d, float inv) {
    u32 q0 = __float_as_uint(fmaf(a, inv, 12582912.0f));
    u32 q1 = __float_as_uint(fmaf(b, inv, 12582912.0f));
    u32 q2 = __float_as_uint(fmaf(c, inv, 12582912.0f));
    u32 q3 = __float_as_uint(fmaf(d, inv, 12582912.0f));
    u32 lo = __byte_perm(q0, q1, 0x0040u);
    u32 hi = __byte_perm(q2, q3, 0x0040u);
    return __byte_perm(lo, hi, 0x5410u);
}

TESSERA_FN float i8g_a8_load1(const mma::x_t* p) {
#if defined(X_BF16)
    return __uint_as_float(u32(*reinterpret_cast<const u16*>(p)) << 16u);
#else
    return __ldg(p);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(I8G_A8) && I8G_A8 != 0

constexpr u32 A8_BLK = I8G_G + 2u;
constexpr u32 A8_CB = 128u + 256u / I8G_G;

TESSERA_FN float i8g_a8_scale_smem(u32 addr) {
    u32 h;
    asm volatile("ld.shared.u16 %0, [%1];" : "=r"(h) : "r"(addr));
    return mma::f16_to_f32(static_cast<u16>(h));
}

TESSERA_FN void i8g_mma_s8_k32_zero(int (&d)[4], const u32 (&a)[4], const u32 (&b)[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0), "r"(0), "r"(0),
          "r"(0));
}

TESSERA_FN void i8g_mma_s8_k32(int (&d)[4], const u32 (&a)[4], const u32 (&b)[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

TESSERA_FN u32 i8g_a8_ld_s8x4_u16(u32 addr) {
    u32 lo, hi;
    asm volatile("ld.shared.u16 %0, [%1];" : "=r"(lo) : "r"(addr));
    asm volatile("ld.shared.u16 %0, [%1 + 2];" : "=r"(hi) : "r"(addr));
    return __byte_perm(lo, hi, 0x5410u);
}

TESSERA_FN u32 i8g_a8_ld_s8x4_u32(u32 addr) {
    u32 v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
    return v;
}

TESSERA_FN void i8g_a8_accum(float (&acc)[4], const int (&id)[4], float w_lo, float w_hi,
                             float2 s) {
    acc[0] = fmaf(float(id[0]), w_lo * s.x, acc[0]);
    acc[1] = fmaf(float(id[1]), w_lo * s.y, acc[1]);
    acc[2] = fmaf(float(id[2]), w_hi * s.x, acc[2]);
    acc[3] = fmaf(float(id[3]), w_hi * s.y, acc[3]);
}

// Prefetches pre-quantized int8 x slice (128 K) via L1-cached __ldg.
TESSERA_FN void i8g_a8_fetch_x(uint4 (&xr)[4], const u8* xq, u32 r0, u32 m, u32 k_pad, u32 at,
                               u32 tid) {
    u32 r = tid >> 1u;
    const uint4* p =
        reinterpret_cast<const uint4*>(xq + u64(r0 + r) * k_pad + at + ((tid & 1u) ? 64u : 0u));
    bool ok = r0 + r < m;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        xr[i] = ok ? __ldg(p + i) : make_uint4(0u, 0u, 0u, 0u);
    }
}

// Stores prefetched int8 x slice into swizzled SMEM.
TESSERA_FN void i8g_a8_store_x(u32 (*sx)[32u], const uint4 (&xr)[4], u32 tid) {
    u32 r = tid >> 1u;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 chunk = ((tid & 1u) ? 4u : 0u) + i;
        *reinterpret_cast<uint4*>(&sx[r][(chunk ^ (r & 7u)) << 2u]) = xr[i];
    }
}

// Loads pre-quantized int8 x rows into swizzled SMEM.
template <u32 MT, u32 THREADS>
TESSERA_FN void i8g_a8_load_xs(u32 (*sx)[32u], const u8* xq, u32 r0, u32 m, u32 k_pad, u32 at,
                               u32 tid) {
    for (u32 i = tid; i < MT * 8u; i += THREADS) {
        u32 r = i >> 3u, chunk = i & 7u;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r0 + r < m) {
            v = __ldg(reinterpret_cast<const uint4*>(xq + u64(r0 + r) * k_pad + at + (chunk << 4u)));
        }
        *reinterpret_cast<uint4*>(&sx[r][(chunk ^ (r & 7u)) << 2u]) = v;
    }
}

template <u32 S>
TESSERA_FN void i8g_a8_ld_w(u32 lo, u32 hi, u32 sb, u32 t, bool aligned_u32, u32 (&a)[S][4]) {
#pragma unroll
    for (u32 s = 0u; s < S; s++) {
        u32 b0 = sb + 2u + (s << 5u) + (t << 2u), b1 = b0 + 16u;
        if (aligned_u32) {
            a[s][0] = i8g_a8_ld_s8x4_u32(lo + b0); a[s][1] = i8g_a8_ld_s8x4_u32(hi + b0);
            a[s][2] = i8g_a8_ld_s8x4_u32(lo + b1); a[s][3] = i8g_a8_ld_s8x4_u32(hi + b1);
        } else {
            a[s][0] = i8g_a8_ld_s8x4_u16(lo + b0); a[s][1] = i8g_a8_ld_s8x4_u16(hi + b0);
            a[s][2] = i8g_a8_ld_s8x4_u16(lo + b1); a[s][3] = i8g_a8_ld_s8x4_u16(hi + b1);
        }
    }
}

template <u32 S>
TESSERA_FN void i8g_a8_ld_x(const u32 (*sx)[32u], u32 mr, u32 kk0, u32 lb_half, u32 (&f)[S][4]) {
#pragma unroll
    for (u32 s = 0u; s < S; s++) {
        lu_ldm4(f[s], &sx[mr][((((kk0 + s) << 1u) | lb_half) ^ (mr & 7u)) << 2u]);
    }
}

// Tall-M W8A8 stage: 32 outputs x 64 rows, 128 K.
template <u32 SW_S>
TESSERA_FN void i8g_a8_stage_mm(const u8 (*sw)[SW_S], u32 sw_off, const u32 (*sx)[32u],
                                const float* sxs, const u32 (&sh)[2][2], u32 n_base, u32 m_base,
                                u32 lane, float (&acc)[2][8][4]) {
    constexpr u32 S = I8G_G / 32u, NG = 4u / S;
    constexpr bool ALIGNED_ROW = (!I8G_TAIL && A8_CB % 8u == 0u);
    u32 g = lane >> 2u, t = lane & 3u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    u32 lo0 = static_cast<u32>(__cvta_generic_to_shared(sw[n_base + g])) + sw_off;
    u32 lo1 = lo0 + 16u * SW_S;
    u32 lo[2], hi[2];
    if constexpr (ALIGNED_ROW) {
        lo[0] = lo0;
        hi[0] = lo0 + 8u * SW_S;
        lo[1] = lo1;
        hi[1] = lo1 + 8u * SW_S;
    } else {
        lo[0] = lo0 + sh[0][0];
        hi[0] = lo0 + 8u * SW_S + sh[0][1];
        lo[1] = lo1 + sh[1][0];
        hi[1] = lo1 + 8u * SW_S + sh[1][1];
    }
    constexpr bool HOIST_S = (S == 1u);
    float2 s0[4], s1[4];
    if constexpr (HOIST_S) {
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) {
            u32 sr0 = m_base + (h << 4u) + (t << 1u);
            s0[h] = *reinterpret_cast<const float2*>(&sxs[sr0]);
            s1[h] = *reinterpret_cast<const float2*>(&sxs[sr0 + 8u]);
        }
    }
#if I8G_G == 32u
#pragma unroll
#else
#pragma unroll 1
#endif
    for (u32 grp = 0u; grp < NG; grp++) {
        u32 sb = grp * A8_BLK, kk0 = grp * S;
        bool aligned_u32 = ALIGNED_ROW && ((grp & 1u) != 0u);
        float w_lo[2], w_hi[2];
        u32 a[2][S][4];
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            w_lo[ni] = i8g_a8_scale_smem(lo[ni] + sb);
            w_hi[ni] = i8g_a8_scale_smem(hi[ni] + sb);
            i8g_a8_ld_w<S>(lo[ni], hi[ni], sb, t, aligned_u32, a[ni]);
        }
#pragma unroll
        for (u32 h = 0u; h < 4u; h++) {
            u32 f[S][4];
            i8g_a8_ld_x<S>(sx, m_base + (h << 4u) + lb_row, kk0, lb_half, f);
            float2 sh0, sh1;
            if constexpr (HOIST_S) {
                sh0 = s0[h];
                sh1 = s1[h];
            } else {
                u32 sr0 = m_base + (h << 4u) + (t << 1u);
                sh0 = *reinterpret_cast<const float2*>(&sxs[sr0]);
                sh1 = *reinterpret_cast<const float2*>(&sxs[sr0 + 8u]);
            }
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                int id0[4], id1[4];
                u32 fb0_0[2] = {f[0][0], f[0][1]}, fb1_0[2] = {f[0][2], f[0][3]};
                i8g_mma_s8_k32_zero(id0, a[ni][0], fb0_0);
                i8g_mma_s8_k32_zero(id1, a[ni][0], fb1_0);
#pragma unroll
                for (u32 s = 1u; s < S; s++) {
                    u32 fb0[2] = {f[s][0], f[s][1]}, fb1[2] = {f[s][2], f[s][3]};
                    i8g_mma_s8_k32(id0, a[ni][s], fb0);
                    i8g_mma_s8_k32(id1, a[ni][s], fb1);
                }
                i8g_a8_accum(acc[ni][h * 2u], id0, w_lo[ni], w_hi[ni], sh0);
                i8g_a8_accum(acc[ni][h * 2u + 1u], id1, w_lo[ni], w_hi[ni], sh1);
            }
        }
    }
}

// Small-M W8A8 stage: 16 outputs x (MI*8) rows, zero spill.
template <u32 K0, u32 NK, u32 MI, u32 SW_S>
TESSERA_FN void i8g_a8_stage_s(const u8 (*sw)[SW_S], u32 sw_off, const u32 (*sx)[32u],
                               const float* sxs, const u32 (&sh)[2], u32 n_base, u32 m_base,
                               u32 lane, float (&acc)[MI][4]) {
    constexpr u32 S = I8G_G / 32u, NG = NK / S;
    constexpr bool ALIGNED_ROW = (!I8G_TAIL && A8_CB % 8u == 0u);
    u32 g = lane >> 2u, t = lane & 3u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    u32 base = static_cast<u32>(__cvta_generic_to_shared(sw[n_base + g])) + sw_off;
    u32 lo = ALIGNED_ROW ? base : (base + sh[0]);
    u32 hi = ALIGNED_ROW ? (base + 8u * SW_S) : (base + 8u * SW_S + sh[1]);
#pragma unroll 1
    for (u32 gl = 0u; gl < NG; gl++) {
        u32 grp = (K0 / S) + gl, kk0 = K0 + gl * S, sb = grp * A8_BLK;
        bool aligned_u32 = ALIGNED_ROW && ((grp & 1u) != 0u);
        float w_lo = i8g_a8_scale_smem(lo + sb), w_hi = i8g_a8_scale_smem(hi + sb);
        u32 a[S][4];
        i8g_a8_ld_w<S>(lo, hi, sb, t, aligned_u32, a);
#pragma unroll
        for (u32 h = 0u; h < MI / 2u; h++) {
            u32 f[S][4];
            i8g_a8_ld_x<S>(sx, m_base + (h << 4u) + lb_row, kk0, lb_half, f);
            u32 sr0 = m_base + (h << 4u) + (t << 1u);
            float2 s0 = *reinterpret_cast<const float2*>(&sxs[sr0]);
            float2 s1 = *reinterpret_cast<const float2*>(&sxs[sr0 + 8u]);
            int id[4];
            u32 fb0_0[2] = {f[0][0], f[0][1]};
            i8g_mma_s8_k32_zero(id, a[0], fb0_0);
#pragma unroll
            for (u32 s = 1u; s < S; s++) {
                u32 fb0[2] = {f[s][0], f[s][1]};
                i8g_mma_s8_k32(id, a[s], fb0);
            }
            i8g_a8_accum(acc[h * 2u], id, w_lo, w_hi, s0);
            u32 fb1_0[2] = {f[0][2], f[0][3]};
            i8g_mma_s8_k32_zero(id, a[0], fb1_0);
#pragma unroll
            for (u32 s = 1u; s < S; s++) {
                u32 fb1[2] = {f[s][2], f[s][3]};
                i8g_mma_s8_k32(id, a[s], fb1);
            }
            i8g_a8_accum(acc[h * 2u + 1u], id, w_lo, w_hi, s1);
        }
        if constexpr ((MI & 1u) != 0u) {
            u32 mr = m_base + ((MI - 1u) << 3u) + (lane & 7u);
            float2 sl = *reinterpret_cast<const float2*>(&sxs[m_base + ((MI - 1u) << 3u) + (t << 1u)]);
            int id[4];
            u32 f2_0[2];
            mma::ldmatrix_x2(f2_0, &sx[mr][(((kk0 << 1u) | lb_half) ^ (mr & 7u)) << 2u]);
            i8g_mma_s8_k32_zero(id, a[0], f2_0);
#pragma unroll
            for (u32 s = 1u; s < S; s++) {
                u32 f2[2];
                mma::ldmatrix_x2(f2, &sx[mr][((((kk0 + s) << 1u) | lb_half) ^ (mr & 7u)) << 2u]);
                i8g_mma_s8_k32(id, a[s], f2);
            }
            i8g_a8_accum(acc[MI - 1u], id, w_lo, w_hi, sl);
        }
    }
}

#endif

}  // namespace

// Quantizes activation rows per 128-col block (stage-major scales).
extern "C" __global__ __launch_bounds__(I8G_A8_PREP_THREADS, I8G_A8_PREP_BLK) void tessera_i8g_a8_prep(
    const mma::x_t* x, u32* out, u32 m, u32 k) {
    u32 qw = threadIdx.x >> 3u, lane = threadIdx.x & 7u;
    u32 row = (blockIdx.x << 5u) + qw;
    u32 blk = blockIdx.y;
    if (row >= m) return;
    u32 k_pad = (k + 127u) & ~127u;
    u32 col0 = (blk << 7u) + (lane << 4u);
    const mma::x_t* xr = x + u64(row) * k;
    u8* dst = reinterpret_cast<u8*>(out) + u64(row) * k_pad;
    float* xs = reinterpret_cast<float*>(out + ((u64(m) * k_pad) >> 2u));

    float f[16] = {};
    if (col0 + 16u <= k) {
#if defined(X_BF16)
        uint4 h0 = __ldg(reinterpret_cast<const uint4*>(xr + col0));
        uint4 h1 = __ldg(reinterpret_cast<const uint4*>(xr + col0 + 8u));
        f[0] = __uint_as_float(h0.x << 16u);  f[1] = __uint_as_float(h0.x & 0xFFFF0000u);
        f[2] = __uint_as_float(h0.y << 16u);  f[3] = __uint_as_float(h0.y & 0xFFFF0000u);
        f[4] = __uint_as_float(h0.z << 16u);  f[5] = __uint_as_float(h0.z & 0xFFFF0000u);
        f[6] = __uint_as_float(h0.w << 16u);  f[7] = __uint_as_float(h0.w & 0xFFFF0000u);
        f[8] = __uint_as_float(h1.x << 16u);  f[9] = __uint_as_float(h1.x & 0xFFFF0000u);
        f[10] = __uint_as_float(h1.y << 16u); f[11] = __uint_as_float(h1.y & 0xFFFF0000u);
        f[12] = __uint_as_float(h1.z << 16u); f[13] = __uint_as_float(h1.z & 0xFFFF0000u);
        f[14] = __uint_as_float(h1.w << 16u); f[15] = __uint_as_float(h1.w & 0xFFFF0000u);
#else
        float4 v0 = mma::load_x4(xr + col0);
        float4 v1 = mma::load_x4(xr + col0 + 4u);
        float4 v2 = mma::load_x4(xr + col0 + 8u);
        float4 v3 = mma::load_x4(xr + col0 + 12u);
        f[0] = v0.x;  f[1] = v0.y;  f[2] = v0.z;  f[3] = v0.w;
        f[4] = v1.x;  f[5] = v1.y;  f[6] = v1.z;  f[7] = v1.w;
        f[8] = v2.x;  f[9] = v2.y;  f[10] = v2.z; f[11] = v2.w;
        f[12] = v3.x; f[13] = v3.y; f[14] = v3.z; f[15] = v3.w;
#endif
    } else if (col0 < k) {
#pragma unroll
        for (u32 i = 0u; i < 16u; i++) {
            if (col0 + i < k) f[i] = i8g_a8_load1(xr + col0 + i);
        }
    }
    float amax = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 16u; i++) amax = fmaxf(amax, fabsf(f[i]));
    u32 qmask = 0xFFu << (threadIdx.x & 24u);
#pragma unroll
    for (u32 off = 4u; off > 0u; off >>= 1u) {
        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, off, 8));
    }
    if (lane == 0u) {
        xs[u64(blk) * m + row] = amax * (1.0f / 127.0f);
    }
    // Guard 127 * rcp(amax) against f32 overflow (127 / FLT_MAX ~= 3.7e-37).
    constexpr float A8_AMAX_FLOOR = 1e-30f;
    float inv = (amax > A8_AMAX_FLOOR) ? (127.0f * i8g_a8_rcp(amax)) : 0.0f;
    *reinterpret_cast<uint4*>(dst + col0) = make_uint4(
        i8g_a8_pack4(f[0], f[1], f[2], f[3], inv),
        i8g_a8_pack4(f[4], f[5], f[6], f[7], inv),
        i8g_a8_pack4(f[8], f[9], f[10], f[11], inv),
        i8g_a8_pack4(f[12], f[13], f[14], f[15], inv));
}

#endif
#endif  // TESSERA_INT8_G_A8_CUH
