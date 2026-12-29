// Core NVFP4 macros, scale helpers, async copies, and tile stores.
#ifndef TESSERA_NVFP4_CORE_CUH
#define TESSERA_NVFP4_CORE_CUH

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
#ifndef NV4_MODE
#define NV4_MODE 0
#endif

#define NV4_THREADS (NV4_WARPS * 32)
#define NV4_T4 128
#define NV4_T8 256
#define NV4_ONE 1
#define NV4_TWO 2
#define NV4_THREE 3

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

// Fast BF16 weight scale rebias on sm_121a.
TESSERA_FN u32 nv4_sc_bf2_fast(u32 sc_byte, u32 pe_bias, u32 pre_mask) {
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH__ >= 1000
    u32 h = mma::e4m3x2_to_f16x2(static_cast<u16>(sc_byte & 0xFFu)) & pre_mask;
    u32 bf = h ? ((h >> 3u) + pe_bias) : 0u;
    u32 bf2;
    asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(bf2) : "r"(bf));
    return bf2;
#else
    u32 pe = (pe_bias - (97u << 7u)) & 0x7F80u;
    float s = pre_mask ? (nv4_e4m3(sc_byte) * __uint_as_float(pe << 16u)) : 0.0f;
    return __float_as_uint(s);
#endif
}

TESSERA_FN u32 nv4_b2_fast(u32 code, u32 sc_bf2) {
#if defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH__ >= 1000
    u32 pair, bf;
    asm("{.reg .b8 p; cvt.u8.u16 p,%1; cvt.rn.f16x2.e2m1x2 %0,p;}"
        : "=r"(pair) : "h"(u16(code)));
    bf = (pair & 0x80008000u) | ((pair >> 3u) & 0x0FFF0FFFu);
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf) : "r"(bf), "r"(sc_bf2));
    return bf;
#else
    float s = __uint_as_float(sc_bf2);
    float2 v = nv4_pair(static_cast<u8>(code));
    return prim::to_bf16x2(v.x * s, v.y * s);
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
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(nv4_sm_ptr(dst)), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#endif
}

TESSERA_FN void nv4_cp16_cg_z(void* dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 sz = ok ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(nv4_sm_ptr(dst)), "l"(src), "r"(sz));
#else
    *reinterpret_cast<uint4*>(dst) = ok ? __ldg(reinterpret_cast<const uint4*>(src)) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

TESSERA_FN void nv4_cp4(void* dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 sm = nv4_sm_ptr(dst);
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

TESSERA_FN const u8* nv4_wrow(
    const u8* w, u64 col, u32 nt, u32 r, u32 n, u64 row_bytes) {
    u64 cc = col + nt * 8u + r;
    return w + 4 + (cc < n ? cc : col) * row_bytes;
}

template <u32 MI, u32 NI, bool USE_CS>
TESSERA_FN void nv4_store_tile(
    const float acc[MI][NI][4], u8* y, u64 base, u64 col,
    u32 m, u32 n, u32 flags, float head, u32 r, u32 q) {
#pragma unroll
    for (u32 j = 0u; j < MI; j++) {
#pragma unroll
        for (u32 nt = 0u; nt < NI; nt++) {
            u64 cc = col + nt * 8u + q * 2u;
            if (cc >= n) continue;
#pragma unroll
            for (u32 half = 0u; half < 2u; half++) {
                u64 rr = base + j * 16u + r + half * 8u;
                if (rr >= m) continue;
                float v0 = acc[j][nt][half * 2u] * head;
                float v1 = acc[j][nt][half * 2u + 1u] * head;
                nv4_store_pair<USE_CS>(y, rr * n + cc, v0, v1, cc + 1u < n, flags);
            }
        }
    }
}
} // namespace

#endif
#endif
