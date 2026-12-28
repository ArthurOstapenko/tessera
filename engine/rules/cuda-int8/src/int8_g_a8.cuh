// W8A8 int8 Tensor-Core prep and MMA helpers for cuda_int8_g.

#ifndef TESSERA_INT8_G_A8_CUH
#define TESSERA_INT8_G_A8_CUH

#ifndef I8G_PREFETCH
#define I8G_PREFETCH 0u
#endif

#ifndef I8G_EARLY
#define I8G_EARLY 0
#endif

#ifndef I8G_DISCARD
#define I8G_DISCARD 0
#endif

// Weights load first, then x waits for the previous kernel.
#if I8G_EARLY
#define I8G_EARLY_WAIT() ((void)0)
#define I8G_LATE_WAIT() TESSERA_PDL()
#else
#define I8G_EARLY_WAIT() TESSERA_PDL()
#define I8G_LATE_WAIT() ((void)0)
#endif

#if defined(TESSERA_CUDA)
// Asks L2 for lines that start in stage `ch`.
template <u32 ROWS, u32 STEP>
TESSERA_FN void i8g_prefetch(const u8* w, u32 n0, u32 n, u64 row_bytes, u32 ch, bool ok, u32 tid) {
    constexpr u32 LINES = STEP / 128u + 1u;
    u32 r = tid / LINES;
    if (!ok || r >= ROWS || n0 + r >= n) return;
    u64 row = reinterpret_cast<u64>(w) + u64(n0 + r) * row_bytes + u64(ch) * STEP;
    u64 line = ((row + 127ull) & ~127ull) + u64(tid % LINES) * 128ull;
    if (line < row + STEP) asm volatile("prefetch.global.L2 [%0];" :: "l"(line));
}

TESSERA_FN void i8g_st_cg4(float* p, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

// Leaves `v` as it is unless `ok`.
TESSERA_FN void i8g_ld_g4(float (&v)[4], const float* at, bool ok) {
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %5, 0;\n\t"
                 "@p ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n\t}"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]) : "l"(at), "r"(u32(ok)));
}

// Sums the splits of a tile. True for the last.
template <u32 P>
TESSERA_FN bool i8g_gather(float (&v)[P][4], const bool (&ok)[P], float* part, u32* cnt, u32 sp, u32 ks,
                           u32* last) {
    // Splits in flight at once, and their pieces.
    constexpr u32 G = P < 8u ? 8u / P : 1u, Q = G * P;
    u32 tid = threadIdx.x, span = blockDim.x * 4u;
    float *at = part + tid * 4u, got[Q][4], sum[P][4] = {};
#pragma unroll
    for (u32 p = 0u; p < P; p++) {
        if (ok[p]) i8g_st_cg4(at + (sp * P + p) * span, make_float4(v[p][0], v[p][1], v[p][2], v[p][3]));
    }
    prim::block_sync();
    if (tid == 0u) {
        *last = u32(prim::fetch_add_gpu(cnt, 1u) + 1u == ks);
        if (*last != 0u) prim::store_relaxed_gpu(cnt, 0u);
    }
    prim::block_sync();
    if (*last == 0u) return false;
    auto load = [&](u32 s, u32 q) {
        u32 p = q % P, at_s = s + q / P;
#pragma unroll
        for (u32 c = 0u; c < 4u; c++) got[q][c] = at_s == sp ? v[p][c] : 0.0f;
        i8g_ld_g4(got[q], at + (at_s * P + p) * span, at_s != sp && at_s < ks && ok[p]);
    };
#pragma unroll
    for (u32 q = 0u; q < Q; q++) load(0u, q);
#pragma unroll 1
    for (u32 s = 0u; s < ks; s += G) {
#pragma unroll
        for (u32 q = 0u; q < Q; q++) {
#pragma unroll
            for (u32 c = 0u; c < 4u; c++) sum[q % P][c] += got[q][c];
            load(s + G, q);
        }
    }
#if I8G_DISCARD
    // Nobody reads the parts again: no write-back to DRAM.
    __syncwarp();
#pragma unroll 1
    for (u32 s = 0u; s < ks && (tid & 7u) == 0u; s++) {
#pragma unroll
        for (u32 p = 0u; p < P; p++) {
            if (ok[p]) asm volatile("discard.global.L2 [%0], 128;" :: "l"(at + (s * P + p) * span) : "memory");
        }
    }
#endif
#pragma unroll
    for (u32 i = 0u; i < 4u * P; i++) v[i >> 2u][i & 3u] = sum[i >> 2u][i & 3u];
    return true;
}

#endif

#if defined(TESSERA_CUDA)

#ifndef I8G_G
#define I8G_G 64u
#endif
#ifndef I8G_TAIL
#define I8G_TAIL 0
#endif
#ifndef I8G_AHEAD
#define I8G_AHEAD 0
#endif
#ifndef I8G_AHEAD_PART
#define I8G_AHEAD_PART 0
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

#if I8G_AHEAD

// Byte offsets: scales, stage bias, x, x ratios, raw weights.
constexpr u32 AH_WS = 32768u, AH_C = 36864u, AH_X = 37888u, AH_R = 70656u, AH_RAW = 71680u;
// Seeded sums read as the float AH_BIAS plus sum.
constexpr u32 AH_SEED = 0x4B080000u;
constexpr float AH_BIAS = 8912896.0f;

TESSERA_FN void i8g_mma_seed(int (&d)[4], const u32 (&a)[4], u32 b0, u32 b1, const u32 (&c)[4]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]),
          "r"(c[2]), "r"(c[3]));
}

TESSERA_FN void i8g_ld_f4(float* v, u32 at) {
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]) : "r"(at));
}

TESSERA_FN void i8g_ld_w4(u32* v, u32 at) {
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(at));
}

TESSERA_FN void i8g_st_w4(u32 at, const u32* v) {
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                 :: "r"(at), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]));
}

TESSERA_FN void i8g_st_f1(u32 at, float v, bool ok) {
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %2, 0;\n\t@p st.shared.f32 [%0], %1;\n\t}"
                 :: "r"(at), "f"(v), "r"(u32(ok)));
}

// Leaves `v` as it is unless `ok`.
TESSERA_FN void i8g_ld_g1(float& v, const float* at, bool ok) {
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %2, 0;\n\t@p ld.global.nc.f32 %0, [%1];\n\t}"
                 : "+f"(v) : "l"(at), "r"(u32(ok)));
}

TESSERA_FN void i8g_cp16(u32 dst, const u8* src, bool ok) {
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %2, 0;\n\t"
                 "@p cp.async.cg.shared.global [%0], [%1], 16;\n\t}"
                 :: "r"(dst), "l"(src), "r"(u32(ok)));
}

// Volatile, so the compiler keeps it in its slot.
TESSERA_FN float i8g_max(float a, float b) {
    float r;
    asm volatile("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// Stores one split-K partial tile into L2 as FP32.
TESSERA_FN void i8g_ahead_store_part(
    float (*out_sm)[132], const float acc[2][8][4], float* __restrict__ part, u32 m, u32 n, u32 r0,
    u32 n0, u32 sp, u32 wm, u32 wn, u32 lane, u32 warp) {
    u32 g = lane >> 2u, t = lane & 3u, col = n0 + (lane << 2u);
    for (u32 pass = 0u; pass < 2u; pass++) {
        prim::block_sync();
        if (wm == pass) {
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 c0 = (wn << 5u) + (ni << 4u) + g, c1 = c0 + 8u;
                for (u32 mi = 0u; mi < 8u; mi++) {
                    u32 lr = (mi << 3u) + (t << 1u);
                    out_sm[lr][c0] = acc[ni][mi][0]; out_sm[lr][c1] = acc[ni][mi][2];
                    out_sm[lr + 1u][c0] = acc[ni][mi][1]; out_sm[lr + 1u][c1] = acc[ni][mi][3];
                }
            }
        }
        prim::block_sync();
        for (u32 dr = 0u; dr < 64u; dr += 8u) {
            u32 row = r0 + (pass << 6u) + warp + dr;
            if (row < m && col < n) i8g_st_cg4(part + (u64(sp) * m + row) * n + col, *reinterpret_cast<const float4*>(&out_sm[warp + dr][lane << 2u]));
        }
    }
}

// Reduces split-K partials and discards dead L2 lines.
TESSERA_FN void i8g_ahead_reduce_part(
    const float* __restrict__ part, mma::y_t* __restrict__ y, const u8* __restrict__ xq, u32 m,
    u32 n, u32 ks, u32 xq_bytes) {
    TESSERA_PDL();
    u64 mn4 = (u64(m) * n) >> 2u, gstr = u64(gridDim.x) * blockDim.x;
    u64 base = u64(blockIdx.x) * blockDim.x + (threadIdx.x & ~31u);
    u32 lane = threadIdx.x & 31u;
    for (; base < mn4; base += gstr) {
        u64 idx4 = base + lane;
        if (idx4 < mn4) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 2
            for (u32 sp = 0u; sp < ks; sp++) {
                float4 s;
                asm("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(s.x), "=f"(s.y), "=f"(s.z), "=f"(s.w) : "l"(part + ((u64(sp) * mn4 + idx4) << 2u)));
                acc.x += s.x; acc.y += s.y; acc.z += s.z; acc.w += s.w;
            }
            prefill_st_l2_4(y + (idx4 << 2u), acc);
        }
#if I8G_DISCARD
        asm volatile("" ::: "memory");
        __syncwarp();
        for (u32 sp = 0u; sp < ks && (lane & 7u) == 0u && idx4 + 8u <= mn4; sp++) {
            const float* p = part + ((u64(sp) * mn4 + idx4) << 2u);
            if ((reinterpret_cast<u64>(p) & 127ull) == 0ull) asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory");
        }
#endif
    }
#if I8G_DISCARD
    u64 gtid = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 x_lo = (reinterpret_cast<u64>(xq) + 127ull) & ~127ull, x_hi = (reinterpret_cast<u64>(xq) + u64(xq_bytes)) & ~127ull;
    for (u64 a = x_lo + gtid * 128ull; xq_bytes > 0u && a < x_hi; a += gstr * 128ull) asm volatile("discard.global.L2 [%0], 128;" :: "l"(a) : "memory");
#endif
}

// Tall tile: 16 slots of four MMAs, loads run ahead.
template <bool SPLIT, bool PART = false>
TESSERA_FN void i8g_ahead(const mma::x_t* x, const u8* w, mma::y_t* y, u32 m, u32 n, u32 k, u32 sw,
                          u8* raw_smem, u32 ks, float* part, u32* cnt) {
    I8G_EARLY_WAIT();
    u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u, wn = warp & 3u, wm = warp >> 2u;
    u32 chunks = k >> 7u, sb = static_cast<u32>(__cvta_generic_to_shared(raw_smem)), bx, by;
    u32 nblk = (n + 127u) >> 7u, sp = SPLIT ? blockIdx.x / nblk : 0u;
    if constexpr (SPLIT) {
        bx = blockIdx.x % nblk;
        by = blockIdx.y;
    } else {
        matmul::swizzle(nblk, (m + 127u) >> 7u, blockIdx.x, blockIdx.y, bx, by, sw);
    }
    // Splits start at an even stage.
    u32 ch0 = SPLIT ? (chunks >> 1u) * sp / ks * 2u : 0u;
    u32 ch1 = SPLIT ? (chunks >> 1u) * (sp + 1u) / ks * 2u : chunks;
    u32 n0 = bx << 7u, r0 = by << 7u;
    const u8* xq = reinterpret_cast<const u8*>(x);

    // A warp copies 16 raw rows, nine pieces each.
    u32 row_bytes = chunks * A8_CB, wd = sb + AH_RAW + 2304u * warp + 16u * lane, wo[5];
    const u8* wt = w + u64(n0 + 16u * warp) * row_bytes;
    int wl = 9 * (int(n - n0) - int(16u * warp)) - int(lane);
#pragma unroll
    for (u32 j = 0u; j < 5u; j++) {
        u32 at = 32u * j + lane;
        wo[j] = at / 9u * row_bytes + at % 9u * 16u;
    }
    auto copy_w = [&](u32 ch, u32 j, bool ok) {
        bool mine = int(32u * j) < wl && (j < 4u || lane < 16u);
        i8g_cp16(wd + 512u * j, wt + ((ch * A8_CB) & ~15u) + u64(wo[j]), ok && mine);
    };
    u32 lr = tid >> 3u, lc = (tid & 7u) << 4u;
    u32 xd = sb + AH_X + lr * 128u + (lc ^ ((lr & 7u) << 4u));
    const u8* xt = xq + u64(r0 + lr) * k + lc;
    int xl = int(m - r0) - int(lr);
    auto copy_x = [&](u32 ch, u32 b, u32 j, bool ok) {
        i8g_cp16(xd + b * 16384u + 4096u * j, xt + u64(32u * j) * k + (ch << 7u),
                 ok && int(32u * j) < xl);
    };

    // Two threads realign a weight row, two groups each.
    u32 wr = tid >> 1u, wh = tid & 1u, col = (wr & 7u) * 16u + ((wr >> 3u) & 3u) * 4u, raw[20];
    u32 rs = sb + AH_RAW + wr * 144u + wh * 64u, pd = sb + wr * 128u;
    u32 sd = sb + AH_WS + (wr >> 5u) * 512u + wh * 256u + col, cd = sb + AH_C + (wr >> 5u) * 128u + col;
    float ws_sum = 0.0f;
    auto take_w = [&](u32 i) { i8g_ld_w4(raw + 4u * i, rs + 16u * i); };
    auto put_w = [&](u32 b, u32 half) {
        u32 u[10], q[9], v[8];
#pragma unroll
        for (u32 i = 0u; i < 10u; i++) u[i] = raw[8u * half + i + (b != 0u ? 2u : 0u)];
#pragma unroll
        for (u32 i = 0u; i < 9u; i++) q[i] = wh != 0u ? u[i + 1u] : u[i];
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) v[i] = half == 0u ? __byte_perm(q[i], q[i + 1u], 0x5432u) : q[i + 1u];
#pragma unroll
        for (u32 c = 0u; c < 2u; c++) {
            u32 piece = (4u * wh + 2u * half + c) ^ (wr & 7u);
            i8g_st_w4(pd + b * 16384u + piece * 16u, v + 4u * c);
        }
        float s = mma::f16_to_f32(static_cast<u16>(half == 0u ? q[0] : q[0] >> 16u));
        i8g_st_f1(sd + b * 2048u + half * 128u, s, true);
        ws_sum = half == 0u ? s : ws_sum + s;
    };
    // The seed bias of a whole stage, per output.
    auto put_c = [&](u32 b) {
        float all = ws_sum + __shfl_xor_sync(0xFFFFFFFFu, ws_sum, 1u);
        i8g_st_f1(cd + b * 512u, all * -AH_BIAS, wh == 0u);
    };

    // Running x scale: never 2^-24 below the row's largest.
    bool mine = tid < 128u && r0 + tid < m;
    const float* xs = reinterpret_cast<const float*>(xq + u64(m) * k) + r0 + tid;
    float run = 0.0f, top = 7.8886e-31f, nxt = 0.0f;
    u32 rd = sb + AH_R + (tid >> 6u) * 256u + ((tid >> 1u) & 3u) * 64u + ((tid >> 3u) & 7u) * 8u + (tid & 1u) * 4u;
    auto ratio = [&](u32 ch, u32 b) {
        top = i8g_max(top, nxt);
        float now = i8g_max(nxt, top * 5.9604645e-8f);
        i8g_st_f1(rd + b * 512u, ch < ch1 ? run * i8g_a8_rcp(now) : run, tid < 128u);
        run = now;
        i8g_ld_g1(nxt, xs + u64(ch + 1u) * m, mine && ch + 1u < ch1);
    };

    // Loads for slot `s` of the stage in buffer `b`.
    u32 wa[4], xa[4], wz = ((lane >> 4u) ^ (lane & 7u)) << 4u, xz = (((lane >> 3u) & 1u) ^ (lane & 7u)) << 4u;
#pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
        wa[g] = sb + ((wn << 5u) + (lane & 15u)) * 128u + ((g << 5u) ^ wz);
        xa[g] = sb + AH_X + ((wm << 6u) + ((lane >> 4u) << 3u) + (lane & 7u)) * 128u + ((g << 5u) ^ xz);
    }
    u32 sa = sb + AH_WS + wn * 512u + (lane >> 2u) * 16u, ca = sb + AH_C + wn * 128u + (lane >> 2u) * 16u;
    u32 ra = sb + AH_R + wm * 256u + (lane & 3u) * 64u;
    u32 a[2][2][4], f[4][4];
    float ws[2][4], c[4], r[4][4];
    auto ahead = [&](u32 b, u32 s) {
        u32 g = s >> 2u, h = s & 3u;
        prefill_ldm4_off(f[h], xa[g] + b * 16384u + h * 2048u);
        if (h == 0u) {
            prefill_ldm4_off(a[g & 1u][0], wa[g] + b * 16384u);
            prefill_ldm4_off(a[g & 1u][1], wa[g] + b * 16384u + 2048u);
        }
        if (h == 1u) i8g_ld_f4(ws[g & 1u], sa + b * 2048u + g * 128u);
        if (s == 0u) i8g_ld_f4(c, ca + b * 512u);
        if (g == 0u) i8g_ld_f4(r[h], ra + b * 512u + h * 16u);
    };

    // Opaque constants stop the compiler from peeling stage 0.
    u32 seed[4], ticks = 0u;
    int d[4][4];
    float acc[2][8][4], zero;
    asm volatile("mov.f32 %0, 0f00000000;" : "=f"(zero));
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        asm volatile("mov.u32 %0, %1;" : "=r"(seed[i]) : "n"(AH_SEED));
        ws[1][i] = zero;
    }
#pragma unroll
    for (u32 i = 0u; i < 16u; i++) d[i >> 2u][i & 3u] = 0;
#pragma unroll
    for (u32 i = 0u; i < 64u; i++) acc[i >> 5u][(i >> 2u) & 7u][i & 3u] = zero;
    // Live clock reads keep each slot in order.
    auto fence = [&]() {
        u32 now;
        asm volatile("mov.u32 %0, %%clock;" : "=r"(now));
        ticks ^= now;
    };
    auto add = [&](u32 q, u32 g, u32 h) {
        u32 ni = q >> 1u;
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            float& v = acc[ni][2u * h + (q & 1u)][i];
            v = fmaf(__int_as_float(d[q][i]), ws[g & 1u][2u * ni + (i >> 1u)], v);
        }
    };
    auto prefetch = [&](u32 ch) {
        i8g_prefetch<128u, A8_CB>(w, n0, n, row_bytes, ch, r0 == 0u && ch < ch1, tid);
    };
    auto slot = [&](u32 ch, u32 b, u32 s) {
        u32 g = s >> 2u, h = s & 3u, o = b ^ 1u, gp = ((s + 15u) >> 2u) & 3u, hp = (h + 3u) & 3u;
        bool more = b == 0u || ch + 1u < ch1, more2 = ch + 2u < ch1;
        fence();
        if (s == 13u) ratio(ch + 1u, o);
        if (s == 14u) {
            matmul::cp_wait<1u>();
            prim::block_sync();
        }
        ahead(s < 14u ? b : o, (s + 2u) & 15u);
        switch (s) {
            case 0u: copy_x(ch + 1u, o, 0u, more); copy_x(ch + 1u, o, 1u, more); break;
            case 1u: copy_x(ch + 1u, o, 2u, more); copy_x(ch + 1u, o, 3u, more); matmul::cp_commit(); break;
            case 4u: matmul::cp_wait<1u>(); __syncwarp(); take_w(0u); take_w(1u); break;
            case 3u: if (I8G_PREFETCH > 0u) prefetch(ch + I8G_PREFETCH); break;
            case 5u: take_w(2u); break;
            case 6u: put_w(o, 0u); break;
            case 7u: take_w(3u); take_w(4u); break;
            case 8u: put_w(o, 1u); break;
            case 9u: copy_w(ch + 2u, 0u, more2); copy_w(ch + 2u, 1u, more2); break;
            case 10u: copy_w(ch + 2u, 2u, more2); copy_w(ch + 2u, 3u, more2); break;
            case 11u: copy_w(ch + 2u, 4u, more2); matmul::cp_commit(); break;
            case 12u: put_c(o); break;
            default: break;
        }
        if (g == 0u) {
#pragma unroll
            for (u32 i = 0u; i < 16u; i++) {
                float& v = acc[i >> 3u][2u * h + ((i >> 2u) & 1u)][i & 3u];
                v = fmaf(v, r[h][2u * ((i >> 2u) & 1u) + (i & 1u)], c[2u * (i >> 3u) + ((i >> 1u) & 1u)]);
            }
        }
        i8g_mma_seed(d[0], a[g & 1u][0], f[h][0], f[h][1], seed);
        add(2u, gp, hp);
        i8g_mma_seed(d[1], a[g & 1u][0], f[h][2], f[h][3], seed);
        add(3u, gp, hp);
        i8g_mma_seed(d[2], a[g & 1u][1], f[h][0], f[h][1], seed);
        add(0u, g, h);
        i8g_mma_seed(d[3], a[g & 1u][1], f[h][2], f[h][3], seed);
        add(1u, g, h);
    };

    // From here on commits alternate: x, then w.
#pragma unroll
    for (u32 j = 0u; j < 5u; j++) copy_w(ch0, j, true);
#pragma unroll
    for (u32 d = 1u; d < I8G_PREFETCH; d++) prefetch(ch0 + d);
    I8G_LATE_WAIT();
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) copy_x(ch0, 0u, j, true);
    matmul::cp_commit();
    i8g_ld_g1(nxt, xs + u64(ch0) * m, mine);
    matmul::cp_wait0();
    __syncwarp();
#pragma unroll
    for (u32 i = 0u; i < 5u; i++) take_w(i);
    __syncwarp();
#pragma unroll
    for (u32 j = 0u; j < 5u; j++) copy_w(ch0 + 1u, j, true);
    matmul::cp_commit();
    put_w(0u, 0u);
    put_w(0u, 1u);
    put_c(0u);
    ratio(ch0, 0u);
    prim::block_sync();
    ahead(0u, 0u);
    ahead(0u, 1u);
#pragma unroll 1
    for (u32 ch = ch0; ch < ch1; ch += 2u) {
#pragma unroll
        for (u32 s = 0u; s < 32u; s++) slot(ch + (s >> 4u), s >> 4u, s & 15u);
    }
    add(2u, 3u, 3u);
    add(3u, 3u, 3u);
    i8g_st_f1(sb, __uint_as_float(ticks), true);
    // The last ratio is the running scale itself.
#pragma unroll
    for (u32 h = 0u; h < 4u; h++) {
        if (h >= 2u) i8g_ld_f4(r[h], ra + h * 16u);
#pragma unroll
        for (u32 i = 0u; i < 16u; i++) {
            acc[i >> 3u][2u * h + ((i >> 2u) & 1u)][i & 3u] *= r[h][2u * ((i >> 2u) & 1u) + (i & 1u)];
        }
    }
    if constexpr (PART) {
        i8g_ahead_store_part(reinterpret_cast<float (*)[132]>(raw_smem), acc, part, m, n, r0, n0,
                             sp, wm, wn, lane, warp);
        return;
    }
    if constexpr (SPLIT) {
        u32 tile = by * nblk + bx;
        bool ok[16];
#pragma unroll
        for (u32 i = 0u; i < 16u; i++) ok[i] = r0 + (wm << 6u) + ((i & 7u) << 3u) < m;
        if (!i8g_gather(reinterpret_cast<float (&)[16][4]>(acc), ok, part + u64(tile * ks) * 16384u, cnt + tile,
                        sp, ks, reinterpret_cast<u32*>(raw_smem))) return;
    }
    prefill_store_2pass<2u, 8u, 132u, 64u, 8u, 0u, false>(
        reinterpret_cast<float (*)[132]>(raw_smem), acc, nullptr, nullptr, y, m, n, r0, n0, 0u, wm << 1u,
        wn << 5u, lane >> 2u, lane & 3u, warp, lane << 2u, 0u);
}

#endif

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
    TESSERA_PDL();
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
