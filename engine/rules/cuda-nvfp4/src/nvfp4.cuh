// NVFP4 helpers: barriers, bulk copies, conversions and the FP4 MMA.

#include <tessera/1/core>
#include <tessera/1/mma>

#ifndef TESSERA_NVFP4_CUH
#define TESSERA_NVFP4_CUH

#if defined(TESSERA_CUDA)

using namespace tessera;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define NV4_LIVE 1
#else
#define NV4_LIVE 0
#endif

// Rows of an activation tile, and code bytes per row.
#define NV4_TILE_ROWS 128u
#define NV4_ROW_BYTES 64u
// Bytes of one tile: codes, then e4m3 scales.
#define NV4_TILE_CODES 8192u
#define NV4_TILE_SCALES 1024u
// Weight tiles: a 16-byte head, then rows of codes.
#define NV4_HEAD 16u
// The largest e2m1 code times the largest e4m3 scale.
#define NV4_RANGE 2688.0f
// Whether each block searches its scale for least squared error.
#ifndef NV4_SEARCH
#define NV4_SEARCH 1
#endif

namespace {

// The stored 16-byte chunk of chunk `c` in row `r`.
TESSERA_FN u32 nv4_swz(u32 r, u32 c) { return c ^ ((r >> 1u) & 3u); }

// The e4m3 byte `b` as a float, exactly.
TESSERA_FN float nv4_e4m3(u32 b) {
    u32 e = (b >> 3u) & 15u, m = b & 7u;
    return e ? __uint_as_float(((e + 120u) << 23u) | (m << 20u)) : float(m) * 0.001953125f;
}

#if NV4_LIVE
TESSERA_FN u32 nv4_smem(const void* p) { return static_cast<u32>(__cvta_generic_to_shared(p)); }

TESSERA_FN void nv4_bar_init(u64* bar, u32 n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(nv4_smem(bar)), "r"(n));
}

TESSERA_FN void nv4_fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

TESSERA_FN void nv4_expect(u64* bar, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(nv4_smem(bar)), "r"(bytes) : "memory");
}

TESSERA_FN void nv4_wait(u64* bar, u32 ph) {
    asm volatile("{.reg .pred p; NV4_W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra NV4_W;}\n"
                 :: "r"(nv4_smem(bar)), "r"(ph) : "memory");
}

TESSERA_FN void nv4_arrive(u64* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(nv4_smem(bar)) : "memory");
}

TESSERA_FN void nv4_tma(void* dst, const void* src, u32 bytes, u64* bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(nv4_smem(dst)), "l"(src), "r"(bytes), "r"(nv4_smem(bar)) : "memory");
}

TESSERA_FN void nv4_ldm4(u32 (&r)[4], u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

// One m16n8k64 FP4 MMA. `TA` and `TB` pick scale lanes.
template <u16 TA, u16 TB>
TESSERA_FN void nv4_mma(float d[4], const u32 a[4], const u32 b0, const u32 b1, u32 sa, u32 sb) {
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sa), "h"(u16(0)), "h"(TA), "r"(sb), "h"(u16(0)), "h"(TB));
}

// Eight values as e2m1 nibbles, the first one lowest.
TESSERA_FN u32 nv4_e2m1x8(const float* v) {
    u32 out;
    asm("{.reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};}\n"
        : "=r"(out)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return out;
}

// The nearest e4m3 byte of a value at least zero.
TESSERA_FN u32 nv4_to_e4m3(float v) {
    u16 h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h) : "f"(0.0f), "f"(v));
    return u32(h) & 0xFFu;
}

// The e2m1 grid value nearest `a`, ties to even codes.
TESSERA_FN float nv4_round(float a) {
    float m = fabsf(a);
    float q = m < 2.0f ? rintf(m * 2.0f) * 0.5f : (m < 4.0f ? rintf(m) : (m <= 5.0f ? 4.0f : 6.0f));
    return copysignf(q, a);
}

// Squared error of 16 values on step `d`.
TESSERA_FN float nv4_err(const float (&v)[16], float d) {
    float inv = __fdiv_rn(1.0f, d), err = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 16u; i++) {
        float e = __fsub_rn(v[i], __fmul_rn(nv4_round(__fmul_rn(v[i], inv)), d));
        err = __fadd_rn(err, __fmul_rn(e, e));
    }
    return err;
}

// e4m3 NaN: blocks with Inf or NaN decode as NaN.
#define NV4_NAN_SCALE 0x7Fu

// Quantizes 16 values on row scale `rs` into `codes`.
TESSERA_FN u32 nv4_block(const float (&v)[16], float rs, float six_rs, uint2& codes) {
    float bm = 0.0f;
    u32 bad = 0u;
#pragma unroll
    for (u32 i = 0u; i < 16u; i++) {
        bm = fmaxf(bm, fabsf(v[i]));
        bad |= u32((__float_as_uint(v[i]) & 0x7f800000u) == 0x7f800000u);
    }
    u32 s = 0u;
    float inv = 0.0f;
    if (bm > 0.0f && rs > 0.0f) {
        s = nv4_to_e4m3(__fdiv_rn(bm, six_rs));
#if NV4_SEARCH
        // Scales that map the top to 4 through 6 compete.
        u32 hi = min(nv4_to_e4m3(__fdiv_rn(bm, __fmul_rn(4.0f, rs))), 0x7Eu);
        float best = __int_as_float(0x7F800000);
        for (u32 c = s > 1u ? s - 1u : 1u, top = s; c <= hi; c++) {
            float err = nv4_err(v, __fmul_rn(nv4_e4m3(c), rs));
            if (err < best) { best = err; top = c; }
            s = (c == hi) ? top : s;
        }
#endif
        float d = __fmul_rn(nv4_e4m3(s), rs);
        inv = d > 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
    }
    float q[16];
#pragma unroll
    for (u32 i = 0u; i < 16u; i++) q[i] = __fmul_rn(v[i], inv);
    codes = bad ? make_uint2(0u, 0u) : make_uint2(nv4_e2m1x8(q), nv4_e2m1x8(q + 8));
    return bad ? NV4_NAN_SCALE : s;
}

// Writes codes and scale of block `b` in row `r`.
TESSERA_FN void nv4_put(u8* out, u32 r, u32 b, u32 ns, u64 sc0, uint2 codes, u32 s) {
    u32 rt = r & 127u, j = b & 7u;
    u64 tile = u64(r >> 7u) * ns + (b >> 3u);
    u64 at = tile * NV4_TILE_CODES + rt * NV4_ROW_BYTES + (nv4_swz(rt, j >> 1u) << 4u) + ((j & 1u) << 3u);
    *reinterpret_cast<uint2*>(out + at) = codes;
    out[sc0 + tile * NV4_TILE_SCALES + (rt << 3u) + j] = u8(s);
}
#endif  // NV4_LIVE

}  // namespace

#endif  // TESSERA_CUDA
#endif  // TESSERA_NVFP4_CUH
