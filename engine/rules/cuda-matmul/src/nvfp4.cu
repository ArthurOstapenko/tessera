// Blackwell-tuned NVFP4 decode, prefill, and pack kernels.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "linear_util.cuh"

#ifndef NV4_MULTI
#define NV4_MULTI 0
#endif
#ifndef NV4_A4
#define NV4_A4 1
#endif
#ifndef NV4_WARPS
#define NV4_WARPS 8
#endif
#ifndef NV4_ROWS
#define NV4_ROWS 4
#endif
#ifndef NV4_TILES
#define NV4_TILES 4
#endif
#ifndef NV4_NTILES
#define NV4_NTILES 2
#endif
#ifndef NV4_KWARPS
#define NV4_KWARPS 4
#endif
#ifndef NV4_EVICT
#define NV4_EVICT 1
#endif

#define NV4_THREADS (NV4_WARPS * 32)

#if defined(TESSERA_CUDA)
using namespace tessera;

// No output tile straddles a matrix boundary.
#if NV4_MULTI
#define NV4_SLOT(i) , const u8* w##i, u8* y##i, u32 n##i
#define NV4_MORE NV4_SLOT(1) NV4_SLOT(2) NV4_SLOT(3)
#define NV4_NEXT(i) if (col >= n) { col -= n; w = w##i; y = y##i; n = n##i; }
#define NV4_SELECT NV4_NEXT(1) NV4_NEXT(2) NV4_NEXT(3)
#else
#define NV4_MORE
#define NV4_SELECT
#endif

namespace {
constexpr u32 NV4_KW = (NV4_WARPS % NV4_KWARPS == 0) ? NV4_KWARPS : 1u;
constexpr u32 NV4_COLS_CTA = NV4_WARPS / NV4_KW;
constexpr u32 NV4_BM = 16u * NV4_TILES;

TESSERA_FN u64 nv4_pol() {
#if NV4_EVICT == 1
    return lu_evict_pol();
#else
    return 0ull;
#endif
}

TESSERA_FN u32 nv4_ld32(const u32* p, u64 pol) {
#if NV4_EVICT == 2
    (void)pol;
    u32 v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#elif NV4_EVICT == 1 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 v;
    asm("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(p);
#endif
}

TESSERA_FN float nv4_e4m3(u32 byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return mma::e4m3_to_f32(byte);
#else
    return prim::from_e4m3(static_cast<u8>(byte));
#endif
}

TESSERA_FN float2 nv4_pair(u8 code) {
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH__ >= 1000
    u32 pair;
    asm("{.reg .b8 p; cvt.u8.u16 p,%1; cvt.rn.f16x2.e2m1x2 %0,p;}"
        : "=r"(pair) : "h"(u16(code)));
    return make_float2(mma::f16_to_f32(pair), mma::f16_to_f32(pair >> 16));
#else
    return make_float2(prim::from_e2m1(code & 15u), prim::from_e2m1(code >> 4));
#endif
}

TESSERA_FN void nv4_pre_scale(float head, u32& pre_b2, float& post) {
    u32 bits = __float_as_uint(head);
    u32 mag = bits & 0x7FFFFFFFu;
    u32 exp = mag >> 23u;
    if (mag == 0u) {
        pre_b2 = 0u;
        post = head;
    } else if (exp >= 127u) {
        pre_b2 = 0x3F803F80u;
        post = head;
    } else {
        u32 pe = exp < 13u ? 13u : exp;
        u32 bf = pe << 7u;
        pre_b2 = bf | (bf << 16u);
        post = head * __uint_as_float((254u - pe) << 23u);
    }
}

TESSERA_FN u32 nv4_b2(u32 code, u32 sc_h2, u32 pre_b2) {
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH__ >= 1000
    u32 pair, prod, bf;
    asm("{.reg .b8 p; cvt.u8.u16 p,%1; cvt.rn.f16x2.e2m1x2 %0,p;}"
        : "=r"(pair) : "h"(u16(code)));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(prod) : "r"(pair), "r"(sc_h2));
    bf = prim::to_bf16x2(mma::f16_to_f32(prod), mma::f16_to_f32(prod >> 16));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf) : "r"(bf), "r"(pre_b2));
    return bf;
#else
    float s = __uint_as_float(sc_h2) * __uint_as_float((pre_b2 & 0xFFFFu) << 16u);
    float2 v = nv4_pair(static_cast<u8>(code));
    return prim::to_bf16x2(v.x * s, v.y * s);
#endif
}

TESSERA_FN u32 nv4_sc_pack(u32 sc_byte) {
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH__ >= 1000
    u32 h = mma::e4m3x2_to_f16x2(static_cast<u16>(sc_byte & 0xFFu));
    u32 h2;
    asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(h2) : "r"(h));
    return h2;
#else
    return __float_as_uint(nv4_e4m3(sc_byte));
#endif
}

// Four lanes load nine words with zero redundant reads.
TESSERA_FN void nv4_chunk_raw(const u8* p, u32 q, u64 pol, u32& l, u32& m, u32& h) {
    const u32* u = reinterpret_cast<const u32*>(p);
    l = nv4_ld32(u + q * 2u, pol);
    m = nv4_ld32(u + q * 2u + 1u, pol);
    h = (q == 3u) ? nv4_ld32(u + 8u, pol) : 0u;
}

TESSERA_FN void nv4_chunk_unpack(
    u32 l, u32 m, u32 h, u32 q, u32& xw, u32& yw, u32& sc) {
    u32 nxt = __shfl_down_sync(0xffffffffu, l, 1, 4);
    u32 hi = (q == 3u) ? h : nxt;
    xw = (q == 3u) ? m : __funnelshift_r(l, m, 8u * (q + 1u));
    yw = (q == 3u) ? hi : __funnelshift_r(m, hi, 8u * (q + 1u));
    sc = (l >> (8u * q)) & 0xFFu;
}

TESSERA_FN void nv4_unpack8(u32 w4, float scale, float out[8]) {
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH__ >= 1000
    u32 h0, h1, h2, h3;
    asm("{.reg .b8 b0,b1,b2,b3; mov.b32 {b0,b1,b2,b3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; "
        "cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3;}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(w4));
    out[0] = mma::f16_to_f32(h0) * scale; out[1] = mma::f16_to_f32(h0 >> 16) * scale;
    out[2] = mma::f16_to_f32(h1) * scale; out[3] = mma::f16_to_f32(h1 >> 16) * scale;
    out[4] = mma::f16_to_f32(h2) * scale; out[5] = mma::f16_to_f32(h2 >> 16) * scale;
    out[6] = mma::f16_to_f32(h3) * scale; out[7] = mma::f16_to_f32(h3 >> 16) * scale;
#else
    float2 a = nv4_pair(static_cast<u8>(w4));
    float2 b = nv4_pair(static_cast<u8>(w4 >> 8));
    float2 c = nv4_pair(static_cast<u8>(w4 >> 16));
    float2 e = nv4_pair(static_cast<u8>(w4 >> 24));
    out[0] = a.x * scale; out[1] = a.y * scale; out[2] = b.x * scale; out[3] = b.y * scale;
    out[4] = c.x * scale; out[5] = c.y * scale; out[6] = e.x * scale; out[7] = e.y * scale;
#endif
}

TESSERA_FN float nv4_fma8_bf16(float d, const float w[8], uint4 xv) {
    d = fmaf(w[0], __uint_as_float(xv.x << 16u), d);
    d = fmaf(w[1], __uint_as_float(xv.x & 0xFFFF0000u), d);
    d = fmaf(w[2], __uint_as_float(xv.y << 16u), d);
    d = fmaf(w[3], __uint_as_float(xv.y & 0xFFFF0000u), d);
    d = fmaf(w[4], __uint_as_float(xv.z << 16u), d);
    d = fmaf(w[5], __uint_as_float(xv.z & 0xFFFF0000u), d);
    d = fmaf(w[6], __uint_as_float(xv.w << 16u), d);
    d = fmaf(w[7], __uint_as_float(xv.w & 0xFFFF0000u), d);
    return d;
}

TESSERA_FN float nv4_fma8_f32(float d, const float w[8], float4 xa, float4 xb) {
    d = fmaf(w[0], xa.x, d); d = fmaf(w[1], xa.y, d);
    d = fmaf(w[2], xa.z, d); d = fmaf(w[3], xa.w, d);
    d = fmaf(w[4], xb.x, d); d = fmaf(w[5], xb.y, d);
    d = fmaf(w[6], xb.z, d); d = fmaf(w[7], xb.w, d);
    return d;
}

TESSERA_FN float4 nv4_load_f32x4(const float* p) {
    if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
        return __ldg(reinterpret_cast<const float4*>(p));
    }
    return make_float4(__ldg(p), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
}

TESSERA_FN uint4 nv4_load_u16x8(const u8* p) {
    if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
        return __ldg(reinterpret_cast<const uint4*>(p));
    }
    const u16* h = reinterpret_cast<const u16*>(p);
    return make_uint4(
        u32(__ldg(h)) | (u32(__ldg(h + 1)) << 16u),
        u32(__ldg(h + 2)) | (u32(__ldg(h + 3)) << 16u),
        u32(__ldg(h + 4)) | (u32(__ldg(h + 5)) << 16u),
        u32(__ldg(h + 6)) | (u32(__ldg(h + 7)) << 16u));
}

TESSERA_FN void nv4_accum8(
    float acc[NV4_ROWS], const u8* x, u64 first, u32 m, u32 k, u32 flags,
    u64 k_off, u32 w4, float scale) {
    float w[8];
    nv4_unpack8(w4, scale, w);
    if (flags & 1u) {
#pragma unroll
        for (u32 r = 0; r < NV4_ROWS; r++) {
            if (first + r >= m) continue;
            uint4 xv = nv4_load_u16x8(x + ((first + r) * k + k_off) * 2ull);
            acc[r] = nv4_fma8_bf16(acc[r], w, xv);
        }
    } else {
#pragma unroll
        for (u32 r = 0; r < NV4_ROWS; r++) {
            if (first + r >= m) continue;
            const float* xp = reinterpret_cast<const float*>(x) + (first + r) * k + k_off;
            float4 xa = nv4_load_f32x4(xp);
            float4 xb = nv4_load_f32x4(xp + 4);
            acc[r] = nv4_fma8_f32(acc[r], w, xa, xb);
        }
    }
}

TESSERA_FN void nv4_accum16(
    float acc[NV4_ROWS], const u8* x, u64 first, u32 m, u32 k, u32 flags,
    u64 k_off, u32 xw, u32 yw, float sc) {
    nv4_accum8(acc, x, first, m, k, flags, k_off, xw, sc);
    nv4_accum8(acc, x, first, m, k, flags, k_off + 8ull, yw, sc);
}

// Accumulates chunk range `[c0, c1)` for `k % 64 == 0`.
TESSERA_FN void nv4_mm_fast(
    float acc[NV4_ROWS], const u8* x, const u8* row, u64 first,
    u32 m, u32 k, u32 flags, float head, u32 c0, u32 c1, u32 kw, u32 lane) {
    u32 quad = lane >> 2u, q = lane & 3u;
    u64 pol = nv4_pol();
    u32 stride = NV4_KW * 8u;
    u32 c = c0 + kw * 8u + quad;
    u32 l0 = 0u, m0 = 0u, h0 = 0u;
    if (c < c1) nv4_chunk_raw(row + u64(c) * 36ull, q, pol, l0, m0, h0);
#pragma unroll 1
    for (u32 step = c0 + kw * 8u; step < c1; step += stride) {
        u32 cl = l0, cm = m0, ch = h0;
        u32 cn = c + stride;
        if (cn < c1) nv4_chunk_raw(row + u64(cn) * 36ull, q, pol, l0, m0, h0);
        u32 xw, yw, sb;
        nv4_chunk_unpack(cl, cm, ch, q, xw, yw, sb);
        if (c < c1) {
            nv4_accum16(acc, x, first, m, k, flags, u64(c) * 64ull + u64(q) * 16ull,
                        xw, yw, nv4_e4m3(sb) * head);
        }
        c = cn;
    }
}

// Byte-safe fallback when `k % 64 != 0`.
TESSERA_FN void nv4_mm_tail(
    float acc[NV4_ROWS], const u8* x, const u8* row, u64 first,
    u32 m, u32 k, u32 flags, float head, u32 kw, u32 lane) {
    u32 groups = k >> 4u;
#pragma unroll 1
    for (u32 g = kw * 32u + lane; g < groups; g += NV4_KW * 32u) {
        const u8* gp = row + u64(g) * 9ull;
        float sc = nv4_e4m3(__ldg(gp)) * head;
        u32 xw = u32(__ldg(gp + 1)) | (u32(__ldg(gp + 2)) << 8u)
               | (u32(__ldg(gp + 3)) << 16u) | (u32(__ldg(gp + 4)) << 24u);
        u32 yw = u32(__ldg(gp + 5)) | (u32(__ldg(gp + 6)) << 8u)
               | (u32(__ldg(gp + 7)) << 16u) | (u32(__ldg(gp + 8)) << 24u);
        nv4_accum16(acc, x, first, m, k, flags, u64(g) * 16ull, xw, yw, sc);
    }
}

TESSERA_FN void nv4_store_one(u8* y, u64 idx, float val, u32 flags) {
    if (flags & 2u) reinterpret_cast<u16*>(y)[idx] = mma::f32_to_bf16(val);
    else reinterpret_cast<float*>(y)[idx] = val;
}

TESSERA_FN void nv4_cp16(void* dst, const void* src, bool ok) {
    if (!ok) {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    if ((reinterpret_cast<u64>(src) & 15ull) != 0ull) {
        *reinterpret_cast<uint4*>(dst) = nv4_load_u16x8(reinterpret_cast<const u8*>(src));
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 sm = static_cast<u32>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#endif
}

TESSERA_FN void nv4_cp4(void* dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 sm = static_cast<u32>(__cvta_generic_to_shared(dst));
    if (ok) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sm), "l"(src));
    else *reinterpret_cast<u32*>(dst) = 0u;
#else
    *reinterpret_cast<u32*>(dst) = ok ? __ldg(reinterpret_cast<const u32*>(src)) : 0u;
#endif
}

TESSERA_FN void nv4_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

TESSERA_FN void nv4_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

TESSERA_FN u32 nv4_x2(const u8* x, u64 index, u32 flags) {
    if (flags & 1u) {
        const u8* p = x + index * 2ull;
        if ((reinterpret_cast<u64>(p) & 3ull) == 0ull) {
            return __ldg(reinterpret_cast<const u32*>(p));
        }
        const u16* h = reinterpret_cast<const u16*>(p);
        return u32(__ldg(h)) | (u32(__ldg(h + 1)) << 16u);
    }
    const float* fp = reinterpret_cast<const float*>(x) + index;
    float2 v = ((reinterpret_cast<u64>(fp) & 7ull) == 0ull)
                   ? __ldg(reinterpret_cast<const float2*>(fp))
                   : make_float2(__ldg(fp), __ldg(fp + 1));
    return prim::to_bf16x2(v.x, v.y);
}

// Loads a 64-wide BF16 A tile into swizzled shared memory.
TESSERA_FN void nv4_load_a(
    u32 (*sm)[32], const u8* x, u64 base, u32 m, u32 k, u32 flags, u32 c) {
    if (flags & 1u) {
        for (u32 idx = threadIdx.x; idx < NV4_BM * 8u; idx += NV4_THREADS) {
            u32 rm = idx >> 3u, c16 = idx & 7u;
            u64 gr = base + rm;
            u32 sw = (c16 ^ (rm & 7u)) << 2u;
            const u8* p = x + (gr * k + u64(c) * 64ull + u64(c16) * 8ull) * 2ull;
            nv4_cp16(&sm[rm][sw], p, gr < m);
        }
        nv4_cp_commit();
    } else {
        for (u32 idx = threadIdx.x; idx < NV4_BM * 8u; idx += NV4_THREADS) {
            u32 rm = idx >> 3u, c16 = idx & 7u;
            u64 gr = base + rm;
            u32 sw = (c16 ^ (rm & 7u)) << 2u;
            uint4 pk = make_uint4(0u, 0u, 0u, 0u);
            if (gr < m) {
                const float* p = reinterpret_cast<const float*>(x)
                               + gr * k + u64(c) * 64ull + u64(c16) * 8ull;
                float4 a = nv4_load_f32x4(p);
                float4 b = nv4_load_f32x4(p + 4);
                pk = make_uint4(prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
                                prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
            }
            *reinterpret_cast<uint4*>(&sm[rm][sw]) = pk;
        }
    }
}

TESSERA_FN const u8* nv4_wrow(
    const u8* w, u64 col, u32 nt, u32 r, u32 n, u64 row_bytes) {
    u64 cc = col + nt * 8u + r;
    return w + 4 + (cc < n ? cc : col) * row_bytes;
}

TESSERA_FN void nv4_mma_step(
    float acc[NV4_TILES][NV4_NTILES][4], const u32 (*sm)[32], const u8* w,
    u64 col, u32 n, u64 row_bytes, u32 c, u64 pol, u32 pre_b2, u32 lane, u32 r, u32 q) {
    u32 wx[NV4_NTILES], wy[NV4_NTILES], wsc[NV4_NTILES];
#pragma unroll
    for (u32 nt = 0; nt < NV4_NTILES; nt++) {
        const u8* wr = nv4_wrow(w, col, nt, r, n, row_bytes);
        u32 l, mid, hi;
        nv4_chunk_raw(wr + u64(c) * 36ull, q, pol, l, mid, hi);
        nv4_chunk_unpack(l, mid, hi, q, wx[nt], wy[nt], wsc[nt]);
    }
    u32 lr = lane & 15u;
#pragma unroll
    for (u32 g = 0; g < 4u; g++) {
        u32 b[NV4_NTILES][2];
#pragma unroll
        for (u32 nt = 0; nt < NV4_NTILES; nt++) {
            u32 gx = __shfl_sync(0xffffffffu, wx[nt], g, 4);
            u32 gy = __shfl_sync(0xffffffffu, wy[nt], g, 4);
            u32 gs = __shfl_sync(0xffffffffu, wsc[nt], g, 4);
            u32 sc_h = nv4_sc_pack(gs);
            b[nt][0] = nv4_b2((gx >> (8u * q)) & 0xFFu, sc_h, pre_b2);
            b[nt][1] = nv4_b2((gy >> (8u * q)) & 0xFFu, sc_h, pre_b2);
        }
        u32 lc = (g << 1u) | (lane >> 4u);
#pragma unroll
        for (u32 j = 0; j < NV4_TILES; j++) {
            u32 rm = (j << 4u) + lr;
            u32 a[4];
            mma::ldmatrix_x4(a, &sm[rm][(lc ^ (rm & 7u)) << 2u]);
#pragma unroll
            for (u32 nt = 0; nt < NV4_NTILES; nt++) {
                mma::mma_bf16_m16n8k16(acc[j][nt], a, b[nt]);
            }
        }
    }
}

TESSERA_FN void nv4_store_mma(
    const float acc[NV4_TILES][NV4_NTILES][4], u8* y, u64 base, u64 col,
    u32 m, u32 n, u32 flags, float head, u32 r, u32 q) {
#pragma unroll
    for (u32 j = 0; j < NV4_TILES; j++) {
#pragma unroll
        for (u32 nt = 0; nt < NV4_NTILES; nt++) {
            u64 cc = col + nt * 8u + q * 2u;
            if (cc >= n) continue;
#pragma unroll
            for (u32 half = 0; half < 2u; half++) {
                u64 rr = base + j * 16u + r + half * 8u;
                if (rr >= m) continue;
                float v0 = acc[j][nt][half * 2u] * head;
                float v1 = acc[j][nt][half * 2u + 1u] * head;
                u64 off = rr * n + cc;
                if (cc + 1u < n) {
                    if (flags & 2u) {
                        u16* yp = reinterpret_cast<u16*>(y) + off;
                        if ((reinterpret_cast<u64>(yp) & 3ull) == 0ull) {
                            *reinterpret_cast<u32*>(yp) = prim::to_bf16x2(v0, v1);
                        } else {
                            nv4_store_one(y, off, v0, flags);
                            nv4_store_one(y, off + 1u, v1, flags);
                        }
                    } else {
                        float* yp = reinterpret_cast<float*>(y) + off;
                        if ((reinterpret_cast<u64>(yp) & 7ull) == 0ull) {
                            *reinterpret_cast<float2*>(yp) = make_float2(v0, v1);
                        } else {
                            nv4_store_one(y, off, v0, flags);
                            nv4_store_one(y, off + 1u, v1, flags);
                        }
                    }
                } else {
                    nv4_store_one(y, off, v0, flags);
                }
            }
        }
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_mm(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE) {
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col_local = warp / NV4_KW, kw = warp % NV4_KW;
    u64 col = u64(blockIdx.x) * NV4_COLS_CTA + col_local;
    NV4_SELECT
    bool active = col < n;
    if constexpr (NV4_KW == 1u) {
        if (!active) return;
    }
    u64 first = u64(blockIdx.y) * NV4_ROWS;
    float acc[NV4_ROWS] = {};
    if (active) {
        float head = *reinterpret_cast<const float*>(w);
        const u8* row = w + 4 + col * u64(k >> 4u) * 9ull;
        if ((k & 63u) == 0u) {
            nv4_mm_fast(acc, x, row, first, m, k, flags, head, 0u, k >> 6u, kw, lane);
        } else {
            nv4_mm_tail(acc, x, row, first, m, k, flags, head, kw, lane);
        }
    }
    if constexpr (NV4_KW == 1u) {
#pragma unroll
        for (u32 r = 0; r < NV4_ROWS; r++) {
            float sum = lu_warp_sum(acc[r]);
            if (lane == 0u && first + r < m) {
                nv4_store_one(y, (first + r) * n + col, sum, flags);
            }
        }
    } else {
        __shared__ float part[NV4_COLS_CTA][NV4_ROWS][NV4_KW];
#pragma unroll
        for (u32 r = 0; r < NV4_ROWS; r++) {
            float sum = lu_warp_sum(acc[r]);
            if (lane == 0u) part[col_local][r][kw] = sum;
        }
        prim::block_sync();
        if (!active || kw != 0u || lane >= NV4_ROWS || first + lane >= m) return;
        float total = 0.0f;
#pragma unroll
        for (u32 s = 0; s < NV4_KW; s++) total += part[col_local][lane][s];
        nv4_store_one(y, (first + lane) * n + col, total, flags);
    }
}

// Stage 1 deterministic split-K decode for narrow N.
extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_sk(
    const u8* x, const u8* w, float* out, u32 m, u32 n, u32 k, u32 flags, u32 sk) {
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 col_local = warp / NV4_KW, kw = warp % NV4_KW;
    u64 col = u64(blockIdx.x) * NV4_COLS_CTA + col_local;
    bool active = col < n;
    if constexpr (NV4_KW == 1u) {
        if (!active) return;
    }
    u32 split = blockIdx.y % sk;
    u64 first = u64(blockIdx.y / sk) * NV4_ROWS;
    u32 chunks = k >> 6u;
    u32 per = (chunks + sk - 1u) / sk;
    u32 c0 = split * per;
    u32 c1 = c0 + per;
    if (c1 > chunks) c1 = chunks;
    float acc[NV4_ROWS] = {};
    if (active && c0 < c1) {
        float head = *reinterpret_cast<const float*>(w);
        const u8* row = w + 4 + col * u64(k >> 4u) * 9ull;
        nv4_mm_fast(acc, x, row, first, m, k, flags, head, c0, c1, kw, lane);
    }
    u64 base_out = u64(split) * m * n;
    if constexpr (NV4_KW == 1u) {
#pragma unroll
        for (u32 r = 0; r < NV4_ROWS; r++) {
            float sum = lu_warp_sum(acc[r]);
            if (lane == 0u && first + r < m) {
                out[base_out + (first + r) * n + col] = sum;
            }
        }
    } else {
        __shared__ float part[NV4_COLS_CTA][NV4_ROWS][NV4_KW];
#pragma unroll
        for (u32 r = 0; r < NV4_ROWS; r++) {
            float sum = lu_warp_sum(acc[r]);
            if (lane == 0u) part[col_local][r][kw] = sum;
        }
        prim::block_sync();
        if (!active || kw != 0u || lane >= NV4_ROWS || first + lane >= m) return;
        float total = 0.0f;
#pragma unroll
        for (u32 s = 0; s < NV4_KW; s++) total += part[col_local][lane][s];
        out[base_out + (first + lane) * n + col] = total;
    }
}

// Stage 2 deterministic split-K reduction.
extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_red(
    const float* part, const u8* w, u8* y, u32 mn, u32 sk, u32 flags) {
    (void)w;
    u64 idx = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= mn) return;
    float total = 0.0f;
#pragma unroll 1
    for (u32 s = 0; s < sk; s++) total += part[u64(s) * mn + idx];
    nv4_store_one(y, idx, total, flags);
}

// Group products fit BF16. Power-of-two head folds before MMA.
extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_mma(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE) {
    u32 lane = threadIdx.x & 31u, r = lane >> 2u, q = lane & 3u;
    u64 col = (u64(blockIdx.x) * NV4_WARPS + (threadIdx.x >> 5u)) * (8u * NV4_NTILES);
    NV4_SELECT
    bool active = col < n;
    u64 base = u64(blockIdx.y) * NV4_BM;
    float acc[NV4_TILES][NV4_NTILES][4] = {};
    u64 row_bytes = u64(k >> 4u) * 9ull;
    u32 pre_b2 = 0x3F803F80u;
    float head_post = 0.0f;
    if (active) nv4_pre_scale(*reinterpret_cast<const float*>(w), pre_b2, head_post);
    if ((k & 63u) == 0u) {
        __shared__ __align__(16) u32 sm_a[2][NV4_BM][32];
        u32 chunks = k >> 6u;
        u64 pol = nv4_pol();
        nv4_load_a(sm_a[0], x, base, m, k, flags, 0u);
        if (flags & 1u) nv4_cp_wait();
        prim::block_sync();
#pragma unroll 1
        for (u32 c = 0; c < chunks; c++) {
            u32 st = c & 1u, nxt = st ^ 1u;
            if (c + 1u < chunks && (flags & 1u)) {
                nv4_load_a(sm_a[nxt], x, base, m, k, flags, c + 1u);
            }
            if (active) {
                nv4_mma_step(acc, sm_a[st], w, col, n, row_bytes, c, pol, pre_b2, lane, r, q);
            }
            if (c + 1u < chunks) {
                if (flags & 1u) nv4_cp_wait();
                else nv4_load_a(sm_a[nxt], x, base, m, k, flags, c + 1u);
                prim::block_sync();
            }
        }
    } else if (active) {
        u32 groups = k >> 4u;
#pragma unroll 1
        for (u32 i = 0; i < groups; i++) {
            u32 b[NV4_NTILES][2];
#pragma unroll
            for (u32 nt = 0; nt < NV4_NTILES; nt++) {
                const u8* g = nv4_wrow(w, col, nt, r, n, row_bytes) + u64(i) * 9ull;
                u32 sc_h = nv4_sc_pack(__ldg(g));
                b[nt][0] = nv4_b2(__ldg(g + 1u + q), sc_h, pre_b2);
                b[nt][1] = nv4_b2(__ldg(g + 5u + q), sc_h, pre_b2);
            }
#pragma unroll
            for (u32 j = 0; j < NV4_TILES; j++) {
                u64 rr = base + 16u * j + r;
                u64 pos = u64(i) * 16u + u64(q) * 2u;
                u64 a0 = (rr < m ? rr : base) * k + pos;
                u64 a1 = (rr + 8u < m ? rr + 8u : base) * k + pos;
                u32 a[4] = {nv4_x2(x, a0, flags), nv4_x2(x, a1, flags),
                            nv4_x2(x, a0 + 8u, flags), nv4_x2(x, a1 + 8u, flags)};
#pragma unroll
                for (u32 nt = 0; nt < NV4_NTILES; nt++) {
                    mma::mma_bf16_m16n8k16(acc[j][nt], a, b[nt]);
                }
            }
        }
    }
    if (!active) return;
    nv4_store_mma(acc, y, base, col, m, n, flags, head_post, r, q);
}
#endif

#if defined(TESSERA_CUDA) && NV4_A4 && defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
namespace {
struct Nv4Block {
    u32 p[8];
    u32 scales;
};

TESSERA_FN u32 nv4_encode4(float v0, float v1, float v2, float v3) {
    u16 out;
    asm("{.reg .b8 q0, q1;"
        " cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;"
        " cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3;"
        " mov.b16 %0, {q0, q1};}"
        : "=h"(out) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return out;
}

TESSERA_FN u32 nv4_encode8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7) {
    u32 out;
    asm("{.reg .b8 q0, q1, q2, q3;"
        " cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;"
        " cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3;"
        " cvt.rn.satfinite.e2m1x2.f32 q2, %6, %5;"
        " cvt.rn.satfinite.e2m1x2.f32 q3, %8, %7;"
        " mov.b32 %0, {q0, q1, q2, q3};}"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3),
          "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
}

TESSERA_FN u32 nv4_scales(u32 mask, u32 s) {
    s |= __shfl_xor_sync(mask, s, 1, 4) << 8;
    return s | (__shfl_xor_sync(mask, s, 2, 4) << 16);
}

// Four lanes unpack nine words into B fragments and scales.
TESSERA_FN u32 nv4_weight(const u8* w, u32 q, u64 pol, u32& b0, u32& b1) {
    u32 l, m, h, x, y, sc;
    nv4_chunk_raw(w, q, pol, l, m, h);
    nv4_chunk_unpack(l, m, h, q, x, y, sc);
    u32 p0 = __shfl_sync(0xffffffffu, x, q / 2u, 4);
    u32 p1 = __shfl_sync(0xffffffffu, y, q / 2u, 4);
    u32 p2 = __shfl_sync(0xffffffffu, x, 2u + q / 2u, 4);
    u32 p3 = __shfl_sync(0xffffffffu, y, 2u + q / 2u, 4);
    b0 = (q & 1u) ? p1 : p0;
    b1 = (q & 1u) ? p3 : p2;
    return nv4_scales(0xffffffffu, sc);
}

TESSERA_FN void nv4_load_a4(
    u32 (*sm_lo)[4], u32 (*sm_hi)[4], u32* sm_sc,
    const Nv4Block* x, u64 base, u32 m, u32 chunks, u32 c) {
    for (u32 idx = threadIdx.x; idx < NV4_BM * 8u; idx += NV4_THREADS) {
        u32 rm = idx >> 3u, wo = idx & 7u;
        u64 gr = base + rm;
        const u32* src = &x[(gr < m ? gr : 0ull) * chunks + c].p[wo];
        u32* dst = (wo < 4u) ? &sm_lo[rm][wo] : &sm_hi[rm][wo - 4u];
        nv4_cp4(dst, src, gr < m);
    }
    for (u32 rm = threadIdx.x; rm < NV4_BM; rm += NV4_THREADS) {
        u64 gr = base + rm;
        const u32* src = &x[(gr < m ? gr : 0ull) * chunks + c].scales;
        nv4_cp4(&sm_sc[rm], src, gr < m);
    }
    nv4_cp_commit();
}
TESSERA_FN void nv4_a4_step(
    float acc[NV4_TILES][NV4_NTILES][4], const u32 (*sm_lo)[4],
    const u32 (*sm_hi)[4], const u32* sm_sc, const u8* w,
    u64 col, u32 n, u64 row_bytes, u32 c, u64 pol, u32 r, u32 q) {
    if constexpr (NV4_TILES == 1u) {
        u32 a0 = sm_lo[r][q], a1 = sm_lo[r + 8u][q];
        u32 a2 = sm_hi[r][q], a3 = sm_hi[r + 8u][q];
        u32 sa = (q & 1u) ? sm_sc[r + 8u] : sm_sc[r];
#pragma unroll
        for (u32 nt = 0; nt < NV4_NTILES; nt++) {
            const u8* wr = nv4_wrow(w, col, nt, r, n, row_bytes);
            u32 b0, b1;
            u32 sb = nv4_weight(wr + u64(c) * 36ull, q, pol, b0, b1);
            asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                : "+f"(acc[0][nt][0]), "+f"(acc[0][nt][1]), "+f"(acc[0][nt][2]), "+f"(acc[0][nt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                  "r"(b0), "r"(b1), "r"(sa), "r"(sb));
        }
    } else {
        u32 b0[NV4_NTILES], b1[NV4_NTILES], sb[NV4_NTILES];
#pragma unroll
        for (u32 nt = 0; nt < NV4_NTILES; nt++) {
            const u8* wr = nv4_wrow(w, col, nt, r, n, row_bytes);
            sb[nt] = nv4_weight(wr + u64(c) * 36ull, q, pol, b0[nt], b1[nt]);
        }
#pragma unroll
        for (u32 j = 0; j < NV4_TILES; j++) {
            u32 rm0 = j * 16u + r, rm1 = rm0 + 8u;
            u32 a0 = sm_lo[rm0][q], a1 = sm_lo[rm1][q];
            u32 a2 = sm_hi[rm0][q], a3 = sm_hi[rm1][q];
            u32 sa = (q & 1u) ? sm_sc[rm1] : sm_sc[rm0];
#pragma unroll
            for (u32 nt = 0; nt < NV4_NTILES; nt++) {
                asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                    : "+f"(acc[j][nt][0]), "+f"(acc[j][nt][1]), "+f"(acc[j][nt][2]), "+f"(acc[j][nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0[nt]), "r"(b1[nt]), "r"(sa), "r"(sb[nt]));
            }
        }
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_pack(
    const u8* x, Nv4Block* out, u32 groups, u32 bf, float scale) {
    u64 warp_id = (u64(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    u64 g_warp = warp_id * 32ull;
    if (g_warp >= groups) return;
    float inv6s = (1.0f / 6.0f) / scale;
    if (bf) {
        u32 blk = lane / 9u, off = lane - blk * 9u;
        u32 src_p = blk * 8u + (off & 7u), src_s = blk * 8u;
#pragma unroll
        for (u32 pass = 0u; pass < 2u; pass++) {
            u64 g0 = g_warp + pass * 16u;
            if (g0 >= groups) break;
            u32 rem = static_cast<u32>((groups - g0 < 16ull) ? (groups - g0) : 16ull);
            u32 half_g = lane >> 1u;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
            if (half_g < rem) {
                uint4 a = nv4_load_u16x8(x + (g0 * 2ull + lane) * 16ull);
                v0 = __uint_as_float(a.x << 16u); v1 = __uint_as_float(a.x & 0xFFFF0000u);
                v2 = __uint_as_float(a.y << 16u); v3 = __uint_as_float(a.y & 0xFFFF0000u);
                v4 = __uint_as_float(a.z << 16u); v5 = __uint_as_float(a.z & 0xFFFF0000u);
                v6 = __uint_as_float(a.w << 16u); v7 = __uint_as_float(a.w & 0xFFFF0000u);
            }
            float m0 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            float m1 = fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)));
            float mx = fmaxf(0.0f, fmaxf(m0, m1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1u));
            u32 s = (half_g < rem && mx > 0.0f)
                ? (mma::f2_e4m3x2(fminf(448.0f, mx * inv6s), 0.0f) & 0xFFu)
                : 0u;
            float den = scale * mma::e4m3_to_f32(s);
            u32 p = 0u;
            if (s && den > 0.0f) {
                float inv = 1.0f / den;
                p = nv4_encode8(v0 * inv, v1 * inv, v2 * inv, v3 * inv,
                                v4 * inv, v5 * inv, v6 * inv, v7 * inv);
            }
            u32 sc = s;
            sc |= __shfl_xor_sync(0xffffffffu, sc, 2u, 8) << 8u;
            sc |= __shfl_xor_sync(0xffffffffu, sc, 4u, 8) << 16u;
            u32 n_words = ((rem + 3u) >> 2u) * 9u;
            u32* out_w = reinterpret_cast<u32*>(out + (g0 >> 2u));
            u32 vp = __shfl_sync(0xffffffffu, p, src_p);
            u32 vs = __shfl_sync(0xffffffffu, sc, src_s);
            if (lane < n_words) out_w[lane] = (off == 8u) ? vs : vp;
            u32 tp = __shfl_sync(0xffffffffu, p, 29u + (lane & 3u));
            u32 ts = __shfl_sync(0xffffffffu, sc, 24u);
            if (n_words == 36u && lane < 4u) out_w[32u + lane] = (lane == 3u) ? ts : tp;
        }
    } else {
        u32 blk = (lane >= 9u) ? 1u : 0u, off = lane - blk * 9u;
        u32 src_p = (blk * 8u + (off & 7u)) * 2u, src_s = blk * 16u;
#pragma unroll
        for (u32 pass = 0u; pass < 4u; pass++) {
            u64 g0 = g_warp + pass * 8u;
            if (g0 >= groups) break;
            u32 rem = static_cast<u32>((groups - g0 < 8ull) ? (groups - g0) : 8ull);
            u32 grp = lane >> 2u;
            float4 a = (grp < rem)
                ? nv4_load_f32x4(reinterpret_cast<const float*>(x) + g0 * 16ull + lane * 4ull)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float mx = fmaxf(0.0f, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)),
                                         fmaxf(fabsf(a.z), fabsf(a.w))));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1u, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2u, 4));
            u32 s = (grp < rem && mx > 0.0f)
                ? (mma::f2_e4m3x2(fminf(448.0f, mx * inv6s), 0.0f) & 0xFFu)
                : 0u;
            float den = scale * mma::e4m3_to_f32(s);
            u32 q16 = 0u;
            if (s && den > 0.0f) {
                float inv = 1.0f / den;
                q16 = nv4_encode4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
            }
            u32 p32 = q16 | (__shfl_down_sync(0xffffffffu, q16, 1u) << 16u);
            u32 sc = s
                   | (__shfl_down_sync(0xffffffffu, s, 4u) << 8u)
                   | (__shfl_down_sync(0xffffffffu, s, 8u) << 16u)
                   | (__shfl_down_sync(0xffffffffu, s, 12u) << 24u);
            u32 n_words = ((rem + 3u) >> 2u) * 9u;
            u32* out_w = reinterpret_cast<u32*>(out + (g0 >> 2u));
            u32 vp = __shfl_sync(0xffffffffu, p32, src_p);
            u32 vs = __shfl_sync(0xffffffffu, sc, src_s);
            if (lane < n_words) out_w[lane] = (off == 8u) ? vs : vp;
        }
    }
}

extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_a4(
    const Nv4Block* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE, float scale) {
    __shared__ u32 sm_lo[2][NV4_BM][4];
    __shared__ u32 sm_hi[2][NV4_BM][4];
    __shared__ u32 sm_sc[2][NV4_BM];
    u32 chunks = k >> 6u;
    u64 base = u64(blockIdx.y) * NV4_BM;
    nv4_load_a4(sm_lo[0], sm_hi[0], sm_sc[0], x, base, m, chunks, 0u);
    nv4_cp_wait();
    prim::block_sync();
    u32 lane = threadIdx.x & 31u, r = lane >> 2u, q = lane & 3u;
    u64 col = (u64(blockIdx.x) * NV4_WARPS + (threadIdx.x >> 5u)) * (8u * NV4_NTILES);
    NV4_SELECT
    bool active = col < n;
    u64 row_bytes = u64(k >> 4u) * 9ull;
    u64 pol = nv4_pol();
    float acc[NV4_TILES][NV4_NTILES][4] = {};
#pragma unroll 1
    for (u32 c = 0; c < chunks; c++) {
        u32 st = c & 1u, nxt = st ^ 1u;
        if (c + 1u < chunks) {
            nv4_load_a4(sm_lo[nxt], sm_hi[nxt], sm_sc[nxt], x, base, m, chunks, c + 1u);
        }
        if (active) {
            nv4_a4_step(acc, sm_lo[st], sm_hi[st], sm_sc[st], w, col, n, row_bytes, c, pol, r, q);
        }
        if (c + 1u < chunks) {
            nv4_cp_wait();
            prim::block_sync();
        }
    }
    if (!active) return;
    float head = *reinterpret_cast<const float*>(w) * scale;
    nv4_store_mma(acc, y, base, col, m, n, flags, head, r, q);
}
#endif
