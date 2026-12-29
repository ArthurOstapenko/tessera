// Exact BF16 head argmax, screened by an INT4_G32 copy.

#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include <tessera/1/matmul>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef DH_EARLY_PDL
#define DH_EARLY_PDL 0
#endif

namespace {

constexpr u32 DH_THREADS = DH_WARPS * 32u, DH_FIN_THREADS = DH_FIN_WARPS * 32u, DH_MASK = 32u;
constexpr u32 DH_S_BN = 64u, DH_MMA_BN = 64u, DH_HEAD = 16u;
constexpr u32 DH_RESCORE_WARPS = 4u, DH_RESCORE_THREADS = DH_RESCORE_WARPS * 32u;
constexpr u32 DH_RESCORE_BLK = 4u, DH_RESCORE_TILE = 128u, DH_RESCORE_MASK = 128u;
#define DH_MMA_BLK(W) ((DH_WARPS == 8u) ? (W) : 1u)
constexpr float DH_MIN_SCALE = 1.0f / 4194304.0f;

TESSERA_FN float dh_neg_inf() { return __uint_as_float(0xff800000u); }
TESSERA_FN u64 dh_bounds_u32(u32 rows, u32 n) { return (((u64(rows) * n + 1ull) >> 1ull) + 3ull) & ~3ull; }
TESSERA_FN float dh_bf16_load(u16 h) { return __uint_as_float(u32(h) << 16u); }

TESSERA_FN u64 dh_evict_pol() {
    u64 pol = 0ull;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}
TESSERA_FN u32 dh_ld_u32(const void* p, u64 pol) {
    u32 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
#else
    (void)pol; v = __ldg(reinterpret_cast<const u32*>(p));
#endif
    return v;
}
TESSERA_FN u16 dh_ld_u16(const void* p, u64 pol) {
    u16 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
#else
    (void)pol; v = __ldg(reinterpret_cast<const u16*>(p));
#endif
    return v;
}
TESSERA_FN uint2 dh_ld2(const void* p) { uint2 v; asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
TESSERA_FN uint4 dh_ld4(const void* p, u64 pol) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
#else
    (void)pol; asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
    return v;
}

// Transposes 8 rows x 8 word-groups in warp registers.
TESSERA_FN void dh_transpose8(u32 (&c)[8], u32 g) {
    bool b0 = (g & 1u) != 0u, b1 = (g & 2u) != 0u, b2 = (g & 4u) != 0u;
#pragma unroll
    for (u32 i = 0u; i < 8u; i += 2u) { u32 r = __shfl_xor_sync(0xffffffffu, b0 ? c[i] : c[i + 1u], 4u); (b0 ? c[i] : c[i + 1u]) = r; }
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) if ((i & 2u) == 0u) { u32 r = __shfl_xor_sync(0xffffffffu, b1 ? c[i] : c[i + 2u], 8u); (b1 ? c[i] : c[i + 2u]) = r; }
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) { u32 r = __shfl_xor_sync(0xffffffffu, b2 ? c[i] : c[i + 4u], 16u); (b2 ? c[i] : c[i + 4u]) = r; }
}

// Rounds strictly upward to IEEE FP16 (NaN/+Inf/>65504 -> +Inf).
TESSERA_FN u16 dh_f16_ceil(float v) {
    if (!(v <= 65504.0f)) return 0x7C00u;
    if (v == dh_neg_inf()) return 0xFC00u;
    if (v < -65504.0f) return 0xFBFFu;
    u16 h;
    asm("{.reg .b16 tmp; cvt.rp.f16.f32 tmp, %1; mov.b16 %0, tmp;}" : "=h"(h) : "f"(v));
    return h;
}

TESSERA_FN float dh_warp_sum(float v) {
    for (u32 d = 16u; d > 0u; d >>= 1u) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

// NaN and -inf never win, matching plain argmax.
TESSERA_FN void dh_better(float v, u32 i, float& bv, u32& bi) {
    if (v > dh_neg_inf() && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
}

// Monotone post-matmul scaling and clamped softcap.
TESSERA_FN float dh_post(float v, float s0, float s1, u32 use_tanh, float s2) {
    if (s0 != 1.0f) v *= s0;
    if (s1 != 1.0f) v *= s1;
    if (use_tanh != 0u) v = tanhf(fminf(fmaxf(v, -8.0f), 8.0f));
    return s2 != 1.0f ? v * s2 : v;
}

template <u32 WARPS>
TESSERA_FN void dh_block_best(float& bv, u32& bi, float* sv, u32* si) {
    for (u32 d = 16u; d > 0u; d >>= 1u) {
        dh_better(__shfl_xor_sync(0xffffffffu, bv, d), __shfl_xor_sync(0xffffffffu, bi, d), bv, bi);
    }
    u32 warp = threadIdx.x >> 5u;
    if ((threadIdx.x & 31u) == 0u) sv[warp] = bv, si[warp] = bi;
    prim::block_sync();
    for (u32 j = 0u; j < WARPS; j++) dh_better(sv[j], si[j], bv, bi);
}

// Eight inputs from element `at`.
TESSERA_FN void dh_x8(const u8* x, u32 x_bf16, u64 at, float (&v)[8]) {
    if (x_bf16 != 0u) {
        uint4 q = __ldg(reinterpret_cast<const uint4*>(x + at * 2u));
        u32 w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) { v[2u * j] = __uint_as_float(w[j] << 16u); v[2u * j + 1u] = __uint_as_float(w[j] & 0xffff0000u); }
    } else {
        float4 a = __ldg(reinterpret_cast<const float4*>(x + at * 4u));
        float4 b = __ldg(reinterpret_cast<const float4*>(x + at * 4u + 16u));
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    }
}

TESSERA_FN void dh_dot8_rev4(const float (&wv)[8], const float (&xv)[8], float& acc) {
#pragma unroll
    for (u32 q4 = 0u; q4 < 8u; q4 += 4u)
#pragma unroll
        for (u32 j = 4u; j-- > 0u;) acc = fmaf(wv[q4 + j], xv[q4 + j], acc);
}

TESSERA_FN void dh_unpack_bf16x8(const u32 ws[4], float (&wv)[8]) {
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) { u32 h = ws[j >> 1u]; wv[j] = __uint_as_float((j & 1u) ? (h & 0xffff0000u) : (h << 16u)); }
}

// Single row exact BF16 dot in fast_gemv order.
TESSERA_FN float dh_exact_one(const u16* w, const u8* x, u32 x_bf16, u32 k, u32 i) {
    const u8* wr = reinterpret_cast<const u8*>(w + u64(i) * k);
    u64 pol = dh_evict_pol();
    float acc = 0.0f;
    for (u32 c0 = (threadIdx.x & 31u) * 8u; c0 < k; c0 += 256u * DH_UNROLL) {
        uint4 q[DH_UNROLL];
#pragma unroll
        for (u32 c = 0u; c < DH_UNROLL; c++) { if (c0 + c * 256u < k) q[c] = dh_ld4(wr + u64(c0 + c * 256u) * 2u, pol); }
#pragma unroll
        for (u32 c = 0u; c < DH_UNROLL; c++) {
            u32 e = c0 + c * 256u; if (e >= k) break;
            u32 ws[4] = {q[c].x, q[c].y, q[c].z, q[c].w};
            float wv[8], xv[8]; dh_unpack_bf16x8(ws, wv); dh_x8(x, x_bf16, e, xv); dh_dot8_rev4(wv, xv, acc);
        }
    }
    return dh_warp_sum(acc);
}

// Up to 4 arbitrary rows sharing one BF16 weight stream.
TESSERA_FN void dh_exact_list4(
    const u16* w, const u8* x, u32 x_bf16, u32 r0, u32 r1, u32 r2, u32 r3, u32 cnt, u32 k, u32 i,
    u64 pol, float& a0, float& a1, float& a2, float& a3) {
    const u8* wr = reinterpret_cast<const u8*>(w + u64(i) * k);
    a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
#pragma unroll 1
    for (u32 c0 = (threadIdx.x & 31u) * 8u; c0 < k; c0 += 512u) {
        uint4 q0 = dh_ld4(wr + u64(c0) * 2u, pol);
        bool has1 = (c0 + 256u < k);
        uint4 q1 = has1 ? dh_ld4(wr + u64(c0 + 256u) * 2u, pol) : make_uint4(0u, 0u, 0u, 0u);
        u32 ws[2][4] = {{q0.x, q0.y, q0.z, q0.w}, {q1.x, q1.y, q1.z, q1.w}};
#pragma unroll
        for (u32 u = 0u; u < 2u; u++) {
            if (u == 1u && !has1) break;
            u32 e = c0 + u * 256u;
            float wv[8], xv[8];
            dh_unpack_bf16x8(ws[u], wv);
            dh_x8(x, x_bf16, u64(r0) * k + e, xv); dh_dot8_rev4(wv, xv, a0);
            if (cnt > 1u) { dh_x8(x, x_bf16, u64(r1) * k + e, xv); dh_dot8_rev4(wv, xv, a1); }
            if (cnt > 2u) { dh_x8(x, x_bf16, u64(r2) * k + e, xv); dh_dot8_rev4(wv, xv, a2); }
            if (cnt > 3u) { dh_x8(x, x_bf16, u64(r3) * k + e, xv); dh_dot8_rev4(wv, xv, a3); }
        }
    }
    a0 = dh_warp_sum(a0);
    if (cnt > 1u) a1 = dh_warp_sum(a1);
    if (cnt > 2u) a2 = dh_warp_sum(a2);
    if (cnt > 3u) a3 = dh_warp_sum(a3);
}

// Rounds a non-negative float strictly up to BF16.
TESSERA_FN u16 dh_bf16_ceil(float v) {
    u32 b = __float_as_uint(v);
    if ((b & 0x7fffffffu) == 0u) return 0u;
    if ((b & 0x7f800000u) == 0x7f800000u) return 0x7f80u;
    u32 hi = (b + 0xffffu) >> 16u;
    return u16(hi > 0x7f80u ? 0x7f80u : hi);
}

TESSERA_FN float dh_row_floor(const u32* floors, u32 r, u32 floor_ranks) {
    u64 base = u64(r) * floor_ranks;
    float f = __uint_as_float(floors[base]);
    bool ok = isfinite(f);
    for (u32 rk = 1u; rk < floor_ranks; rk++) {
        float fk = __uint_as_float(floors[base + rk]);
        if (!isfinite(fk)) ok = false; else if (ok) f = fmaxf(f, fk);
    }
    return ok ? f : dh_neg_inf();
}

// Copies split-screen input rows into `out[0..rows*k]`.
TESSERA_FN void dh_copy_split_x(const u8* x, u32 x_bf16, u32* out, u32 r_base, u32 r_cnt, u32 k) {
    for (u32 r = 0u; r < r_cnt; r++) {
        u32 gr = r_base + r;
        for (u32 j = threadIdx.x * 8u; j < k; j += DH_THREADS * 8u) {
            float xv[8];
            dh_x8(x, x_bf16, u64(gr) * k + j, xv);
#pragma unroll
            for (u32 c = 0u; c < 8u; c++) out[u64(gr) * k + j + c] = __float_as_uint(xv[c]);
        }
    }
}

// Computes per-group input norms and initializes tile floors.
template <u32 MAX_R>
TESSERA_FN void dh_screen_norms(
    const u8* x, u32 x_bf16, u32 r_base, u32 r_cnt, u32 n, u32 k, u32 groups, bool cert, u16* xn,
    float* l1, float* floors, u32* floor_at) {
    for (u32 t = threadIdx.x; t < MAX_R; t += DH_THREADS) l1[t] = 0.0f;
    if (floors != nullptr) {
        for (u32 t = threadIdx.x; t < MAX_R * DH_WARPS; t += DH_THREADS) floors[t] = dh_neg_inf(), floor_at[t] = n;
    }
    prim::block_sync();
    if (!cert) return;
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u, g_chunks = groups >> 3u, total = r_cnt * g_chunks;
    for (u32 wg = warp; wg < total; wg += DH_WARPS) {
        u32 r = wg / g_chunks, grp = ((wg - r * g_chunks) << 3u) + (lane >> 2u), q = lane & 3u;
        float xv[8], m = 0.0f, ss = 0.0f, a1 = 0.0f;
        dh_x8(x, x_bf16, u64(r_base + r) * k + u64(grp) * 32u + q * 8u, xv);
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) { float ax = fabsf(xv[j]); m = fmaxf(m, ax); a1 += ax; }
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1u));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2u));
        if (m > 0.0f) {
#pragma unroll
            for (u32 j = 0u; j < 8u; j++) { float y = xv[j] / m; ss = fmaf(y, y, ss); }
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1u);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2u);
        if (q == 0u) {
            bool tiny = m < 0x1p-100f;
            xn[r * groups + grp] = dh_bf16_ceil(m > 0.0f ? (tiny ? -dh_neg_inf() : m * sqrtf(ss) * 1.0001f) : 0.0f);
        }
        float row_a1 = dh_warp_sum(a1);
        if (lane == 0u) atomicAdd(l1 + r, row_a1);
    }
    prim::block_sync();
}

// Writes one screened output element and updates a floor.
template <bool SPLIT_AB>
TESSERA_FN void dh_emit_screen(
    u32* out, u32 rows, u32 n, u32 k, u32 r, u32 vi, float a, float b, bool cert, bool wide,
    u32 pairs, float s0, float s1, u32 use_tanh, float s2, float& bv, u32& bi) {
    u64 idx = u64(r) * n + vi;
    if constexpr (SPLIT_AB) {
        u64 a_off = u64(rows) * k;
        out[a_off + idx] = __float_as_uint(a);
        out[a_off + u64(rows) * n + idx] = __float_as_uint(wide ? -dh_neg_inf() : b);
    } else {
        float hi = a + b;
        bool bad_hi = wide || (cert && !isfinite(hi));
        float u = dh_post(hi, s0, s1, use_tanh, s2);
        if (cert && use_tanh != 0u) u += fmaf(fabsf(u), 1e-6f, 0x1p-126f);
        float out_v = bad_hi ? -dh_neg_inf() : u;
        if (pairs != 0u) reinterpret_cast<u16*>(out)[idx] = dh_f16_ceil(out_v);
        else out[idx] = __float_as_uint(out_v);
    }
    if (pairs != 0u) dh_better((SPLIT_AB || cert) ? a : dh_post(a, s0, s1, use_tanh, s2), vi, bv, bi);
}

template <bool SPLIT_AB, u32 MAX_R>
TESSERA_FN void dh_screen_finish(
    const u8* x, u32 x_bf16, u32* out, u32 r_base, u32 r_cnt, u32 rows, u32 n, u32 k, u32 pairs,
    const float* floors, const u32* floor_at) {
    prim::block_sync();
    for (u32 r = threadIdx.x; r < r_cnt && pairs != 0u; r += DH_THREADS) {
        float f = dh_neg_inf(); u32 fi = n;
        for (u32 j = r; j < DH_WARPS * MAX_R; j += MAX_R) dh_better(floors[j], floor_at[j], f, fi);
        u64 base = SPLIT_AB ? (u64(rows) * k + u64(2u) * rows * n) : dh_bounds_u32(rows, n);
        u64 at = base + (u64(r_base + r) * gridDim.x + blockIdx.x) * 2u;
        out[at] = __float_as_uint(f); out[at + 1u] = fi;
    }
    if (SPLIT_AB && blockIdx.x == 0u) dh_copy_split_x(x, x_bf16, out, r_base, r_cnt, k);
}

// Unpacks two biased int4 nibbles to packed bf16x2.
TESSERA_FN u32 dh_nib_bf16(u32 byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u32 p = ((byte & 0x0Fu) | ((byte & 0xF0u) << 12u)) | 0x43004300u, out;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(p), "r"(0x43084308u));
    return out;
#else
    u32 lo = __float_as_uint(float(int(byte & 0x0Fu) - 8)) >> 16u;
    u32 hi = __float_as_uint(float(int((byte >> 4u) & 0x0Fu) - 8)) & 0xFFFF0000u;
    return lo | hi;
#endif
}

// Dots eight biased int4 nibbles against eight floats.
TESSERA_FN void dh_dot_nibs8(u32 w, const float (&xv)[8], float& d) {
    u32 p0 = dh_nib_bf16(w & 0xFFu), p1 = dh_nib_bf16((w >> 8u) & 0xFFu);
    u32 p2 = dh_nib_bf16((w >> 16u) & 0xFFu), p3 = dh_nib_bf16(w >> 24u);
    d = fmaf(__uint_as_float(p0 << 16u), xv[0], d); d = fmaf(__uint_as_float(p0 & 0xFFFF0000u), xv[1], d);
    d = fmaf(__uint_as_float(p1 << 16u), xv[2], d); d = fmaf(__uint_as_float(p1 & 0xFFFF0000u), xv[3], d);
    d = fmaf(__uint_as_float(p2 << 16u), xv[4], d); d = fmaf(__uint_as_float(p2 & 0xFFFF0000u), xv[5], d);
    d = fmaf(__uint_as_float(p3 << 16u), xv[6], d); d = fmaf(__uint_as_float(p3 & 0xFFFF0000u), xv[7], d);
}

// Computes per-group L2 norms from staged BF16 SMEM.
template <u32 BM, u32 X_PASS>
TESSERA_FN void dh_mma_stage_norms(
    const u32 (&sx)[BM][32], u32 r_cnt, u32 tid, u32 xr0, u32 xsw, u32 sub_n, u32 q_n,
    float (&my_a1)[X_PASS], float* xn_s) {
    if (BM == 16u && tid >= 128u) return;
#pragma unroll
    for (u32 p = 0u; p < X_PASS; p++) {
        u32 r = xr0 + p * 32u;
        if (r >= BM) continue;
        uint4 q = *reinterpret_cast<const uint4*>(&sx[r][xsw]);
        u32 ws[4] = {q.x, q.y, q.z, q.w};
        float m = 0.0f, ss = 0.0f, a1 = 0.0f;
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            float v0 = __uint_as_float(ws[j] << 16u), v1 = __uint_as_float(ws[j] & 0xffff0000u);
            float ax0 = fabsf(v0), ax1 = fabsf(v1);
            m = fmaxf(m, fmaxf(ax0, ax1)); a1 += ax0 + ax1; ss = fmaf(v0, v0, fmaf(v1, v1, ss));
        }
        my_a1[p] += a1;
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1u));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2u));
        bool fast = (m >= 0x1p-50f && m <= 0x1p50f), scaled = (!fast && m >= 0x1p-100f && m <= 0x1p100f);
        if (scaled) {
            ss = 0.0f; float inv_m = 1.0f / m;
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                float y0 = __uint_as_float(ws[j] << 16u) * inv_m, y1 = __uint_as_float(ws[j] & 0xffff0000u) * inv_m;
                ss = fmaf(y0, y0, fmaf(y1, y1, ss));
            }
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1u); ss += __shfl_xor_sync(0xffffffffu, ss, 2u);
        if (q_n == 0u) {
            xn_s[r * 2u + sub_n] = (r >= r_cnt) ? 0.0f : fast ? (sqrtf(ss) * 1.0001f)
                : scaled ? (m * sqrtf(ss) * 1.0001f)
                : ((m > 0.0f || !isfinite(m)) ? -dh_neg_inf() : 0.0f);
        }
    }
}

// Async-copies one BF16 input stage into swizzled SMEM.
template <u32 BM, u32 X_PASS>
TESSERA_FN void dh_mma_cp_x(
    u32 (&sx)[BM][32], const u8* x, u32 r_base, u32 r_cnt, u32 k, u32 s_abs, u32 tid, u32 xr0,
    u32 xc, u32 xsw) {
    if (!(BM == 16u && tid >= 128u)) {
#pragma unroll
        for (u32 p = 0u; p < X_PASS; p++) {
            u32 r = xr0 + p * 32u;
            if (r >= BM) continue;
            const u16* xsrc = reinterpret_cast<const u16*>(x) + u64(r_base + r) * k + u64(s_abs) * 64u + (xc << 3u);
            matmul::cp16(&sx[r][xsw], xsrc, r < r_cnt);
        }
    }
    matmul::cp_commit();
}

// Reduces per-row L1 sums across stage lanes.
template <u32 BM, u32 X_PASS>
TESSERA_FN void dh_mma_reduce_l1(
    u32 tid, u32 xr0, u32 xc, const float (&my_a1)[X_PASS], float* l1) {
    if (BM == 16u && tid >= 128u) return;
#pragma unroll
    for (u32 p = 0u; p < X_PASS; p++) {
        u32 r = xr0 + p * 32u;
        if (r >= BM) continue;
        float a = my_a1[p];
        for (u32 d = 4u; d > 0u; d >>= 1u) a += __shfl_xor_sync(0xffffffffu, a, d);
        if (xc == 0u) l1[r] = a;
    }
}

// Decodes INT4 group scales and error bounds.
TESSERA_FN void dh_scale_err(
    u32 sw0, u32 sw1, u32 ew0, u32 ew1, u32 s, u32 sub, bool cert, float step, float slack,
    float& sc0, float& sc1, float& u0, float& u1) {
    u32 s_sh = sub * 16u;
    sc0 = mma::f16_to_f32((sw0 >> s_sh) & 0xFFFFu);
    sc1 = mma::f16_to_f32((sw1 >> s_sh) & 0xFFFFu);
    u0 = 0.0f; u1 = 0.0f;
    if (cert) {
        u32 e_sh = ((s & 1u) * 2u + sub) * 8u;
        u0 = fmaxf(fabsf(sc0), DH_MIN_SCALE) * fmaf(float((ew0 >> e_sh) & 0xFFu), step, slack);
        u1 = fmaxf(fabsf(sc1), DH_MIN_SCALE) * fmaf(float((ew1 >> e_sh) & 0xFFu), step, slack);
    }
}

// Runs one 32-K BF16 MMA step for one N-tile.
template <u32 BM, u32 MR>
TESSERA_FN void dh_mma_k32(
    const u32 (&sx)[BM][32], const float* xn_s, u32 r_cnt, u32 lar, u32 lah, u32 g, u32 sub,
    bool cert, const u32 (&blo)[2], const u32 (&bhi)[2], float sc0, float sc1, float u0, float u1,
    float (&acc)[MR][4], float (&bnd)[MR][4]) {
    u32 cb = sub << 2u;
#pragma unroll
    for (u32 mi = 0u; mi < MR; mi++) {
        u32 r_m0 = mi * 16u;
        if (r_m0 >= r_cnt) break;
        u32 xr_ld = r_m0 + lar;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        { u32 a[4]; mma::ldmatrix_x4(a, &sx[xr_ld][matmul::swiz<32u>(xr_ld, cb | lah)]); mma::mma_bf16_m16n8k16(d, a, blo); }
        { u32 a[4]; mma::ldmatrix_x4(a, &sx[xr_ld][matmul::swiz<32u>(xr_ld, cb | 2u | lah)]); mma::mma_bf16_m16n8k16(d, a, bhi); }
        acc[mi][0] = fmaf(sc0, d[0], acc[mi][0]); acc[mi][1] = fmaf(sc1, d[1], acc[mi][1]);
        acc[mi][2] = fmaf(sc0, d[2], acc[mi][2]); acc[mi][3] = fmaf(sc1, d[3], acc[mi][3]);
        if (cert) {
            u32 ra = r_m0 + g, rb = ra + 8u;
            float n0 = xn_s[ra * 2u + sub], n1 = xn_s[rb * 2u + sub];
            bnd[mi][0] = fmaf(u0, n0, bnd[mi][0]); bnd[mi][1] = fmaf(u1, n0, bnd[mi][1]);
            bnd[mi][2] = fmaf(u0, n1, bnd[mi][2]); bnd[mi][3] = fmaf(u1, n1, bnd[mi][3]);
        }
    }
}

    struct DhMmaArgs { const u8 *x, *w; u32* out; u32 r_base, r_cnt, rows, n, k, x_bf16, pairs, use_tanh; float step, slack, s0, s1, s2; };
    template <bool SPLIT_AB> struct DhMmaEp { u32 buf[SPLIT_AB ? 2 : 1][16][68]; float floors[16 * 8]; u32 floor_at[16 * 8]; };

// Coalesced epilogue for BN=64 MMA screens.
template <bool SPLIT_AB, u32 MR>
TESSERA_FN void dh_mma_epi(
    const DhMmaArgs& a, u32 i_base, u32 last, bool cert, float wmax, float sub_term,
    const float (&acc)[MR][4], const float (&bnd)[MR][4], const float* l1, DhMmaEp<SPLIT_AB>& ep) {
    u32 tid = threadIdx.x, wn = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t4 = lane & 3u;
    bool compact = !SPLIT_AB && a.pairs != 0u;
    bool aligned = (((a.n & (compact ? 7u : 3u)) == 0u) && (i_base + 64u <= a.n));
    u64 a_off = u64(a.rows) * a.k, b_off = a_off + u64(a.rows) * a.n;
    u64 p_base = SPLIT_AB ? (b_off + u64(a.rows) * a.n) : dh_bounds_u32(a.rows, a.n);
    u16* out16 = reinterpret_cast<u16*>(a.out);
#pragma unroll
    for (u32 mi = 0u; mi < MR; mi++) {
        u32 r_w0 = mi * 16u;
#pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            u32 r_ep = g + h * 8u, r = r_w0 + r_ep;
            float fv = dh_neg_inf(); u32 fi = a.n;
            if (r < a.r_cnt) {
                bool wide = cert && !(l1[r] * wmax * 1.01f <= 0x1p126f);
#pragma unroll
                for (u32 c = 0u; c < 2u; c++) {
                    u32 col = wn * 8u + t4 * 2u + c, vi = i_base + col;
                    if (vi >= last) continue;
                    float av = acc[mi][h * 2u + c], bv = bnd[mi][h * 2u + c] + sub_term;
                    if constexpr (SPLIT_AB) {
                        ep.buf[0][r_ep][col] = __float_as_uint(av);
                        ep.buf[1][r_ep][col] = __float_as_uint(wide ? -dh_neg_inf() : bv);
                    } else {
                        float hi = av + bv, u = dh_post(hi, a.s0, a.s1, a.use_tanh, a.s2);
                        bool bad_hi = wide || (cert && !isfinite(hi));
                        if (cert && a.use_tanh != 0u) u += fmaf(fabsf(u), 1e-6f, 0x1p-126f);
                        float ov = bad_hi ? -dh_neg_inf() : u;
                        if (compact) reinterpret_cast<u16*>(&ep.buf[0][r_ep][0])[col] = dh_f16_ceil(ov);
                        else ep.buf[0][r_ep][col] = __float_as_uint(ov);
                    }
                    if (a.pairs != 0u) dh_better((SPLIT_AB || cert) ? av : dh_post(av, a.s0, a.s1, a.use_tanh, a.s2), vi, fv, fi);
                }
            }
            if (a.pairs != 0u) {
                for (u32 d = 2u; d > 0u; d >>= 1u)
                    dh_better(__shfl_xor_sync(0xffffffffu, fv, d), __shfl_xor_sync(0xffffffffu, fi, d), fv, fi);
                if (t4 == 0u) ep.floors[r_ep * 8u + wn] = fv, ep.floor_at[r_ep * 8u + wn] = fi;
            }
        }
        prim::block_sync();
        if (aligned) {
            if (compact) {
                if (tid < 128u) {
                    u32 r_ep = tid >> 3u, c8 = (tid & 7u) << 3u, r = r_w0 + r_ep;
                    if (r < a.r_cnt) {
                        *reinterpret_cast<uint4*>(out16 + u64(a.r_base + r) * a.n + i_base + c8) =
                            *reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(&ep.buf[0][r_ep][0]) + c8);
                    }
                }
            } else {
                u32 r_ep = tid >> 4u, c4 = (tid & 15u) << 2u, r = r_w0 + r_ep;
                if (r < a.r_cnt) {
                    u64 off = u64(a.r_base + r) * a.n + i_base + c4;
                    if constexpr (SPLIT_AB) {
                        *reinterpret_cast<uint4*>(a.out + a_off + off) = *reinterpret_cast<const uint4*>(&ep.buf[0][r_ep][c4]);
                        *reinterpret_cast<uint4*>(a.out + b_off + off) = *reinterpret_cast<const uint4*>(&ep.buf[1][r_ep][c4]);
                    } else {
                        *reinterpret_cast<uint4*>(a.out + off) = *reinterpret_cast<const uint4*>(&ep.buf[0][r_ep][c4]);
                    }
                }
            }
        } else {
            u32 col = tid & 63u;
            if (i_base + col < a.n) {
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) {
                    u32 r_ep = (tid >> 6u) + j * 4u, r = r_w0 + r_ep;
                    if (r >= a.r_cnt) continue;
                    u64 off = u64(a.r_base + r) * a.n + i_base + col;
                    if constexpr (SPLIT_AB) a.out[a_off + off] = ep.buf[0][r_ep][col], a.out[b_off + off] = ep.buf[1][r_ep][col];
                    else if (compact) out16[off] = reinterpret_cast<const u16*>(&ep.buf[0][r_ep][0])[col];
                    else a.out[off] = ep.buf[0][r_ep][col];
                }
            }
        }
        if (a.pairs != 0u && tid < 16u && r_w0 + tid < a.r_cnt) {
            float f = dh_neg_inf(); u32 fi_b = a.n;
#pragma unroll
            for (u32 w = 0u; w < 8u; w++) dh_better(ep.floors[tid * 8u + w], ep.floor_at[tid * 8u + w], f, fi_b);
            u64 at = p_base + (u64(a.r_base + r_w0 + tid) * gridDim.x + blockIdx.x) * 2u;
            a.out[at] = __float_as_uint(f); a.out[at + 1u] = fi_b;
        }
        if (mi + 1u < MR) prim::block_sync();
    }
    if (SPLIT_AB && blockIdx.x == 0u) dh_copy_split_x(a.x, a.x_bf16, a.out, a.r_base, a.r_cnt, a.k);
}

}  // namespace

// Evaluates one staged 152-byte chunk for a vocab row.
template <u32 MR_S>
TESSERA_FN void dh_s_chunk1(
    const u32* sw, const u8* x, u32 x_bf16, const u16* xn, u32 r_cnt, u32 k, u32 groups, u32 ch,
    u32 lane, u32 s_lane, u32 s_sh, u32 e_lane, u32 e_sh, bool own, float step, float slack,
    float (&acc)[MR_S], float (&bnd)[MR_S]) {
    u32 w0 = sw[lane];
    float sc0 = mma::f16_to_f32((sw[32u + s_lane] >> s_sh) & 0xFFFFu);
    float u0 = own ? (fmaxf(fabsf(sc0), DH_MIN_SCALE) * fmaf(float((sw[32u + e_lane] >> e_sh) & 0xFFu), step, slack)) : 0.0f;
    u32 e = ch * 256u + lane * 8u;
#pragma unroll
    for (u32 r = 0u; r < MR_S; r++) {
        if (r >= r_cnt) break;
        float xv[8], d0 = 0.0f;
        dh_x8(x, x_bf16, u64(r) * k + e, xv);
        dh_dot_nibs8(w0, xv, d0);
        acc[r] = fmaf(sc0, d0, acc[r]);
        if (own) bnd[r] = fmaf(u0, dh_bf16_load(xn[r * groups + (e >> 5u)]), bnd[r]);
    }
}

// Fast specialized scalar screen for M = 1, 2, 4.
template <bool SPLIT_AB, u32 MR_S>
TESSERA_FN void dh_screen_s_body(
    const u8* x, const u8* w, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16, float step, float slack,
    u32 pairs, float s0, float s1, u32 use_tanh, float s2) {
    constexpr bool EARLY = (DH_EARLY_PDL != 0);
    if constexpr (!EARLY) TESSERA_PDL_WAIT();
    u32 r_cnt = min(MR_S, rows), groups = k >> 5u;
    extern __shared__ u16 xn[];
    __shared__ alignas(16) u32 sm_w[DH_WARPS][152];
    __shared__ float floors[MR_S * DH_WARPS], l1[MR_S];
    __shared__ u32 floor_at[MR_S * DH_WARPS];
    bool cert = step > 0.0f;
    const u8* recs = w + DH_HEAD;
    float wmax = reinterpret_cast<const float*>(w)[2];
    u32 chunks = k >> 8u, warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 last = min((blockIdx.x + 1u) * DH_S_BN, n), wstride = chunks * 152u;
    u32 s_lane = lane >> 3u, s_sh = (lane & 4u) << 2u, e_lane = 4u + (lane >> 4u), e_sh = ((lane >> 2u) & 3u) << 3u;
    bool own = cert && (lane & 3u) == 0u;
    u32 i_base = blockIdx.x * DH_S_BN + warp * 8u, cnt = i_base < last ? min(8u, last - i_base) : 0u;
    u64 pol = dh_evict_pol();
    auto prefetch4 = [&](const u8* p, uint4& q0, uint4& q1) {
        q0 = dh_ld4(p + (lane << 4u), pol); if (lane < 6u) q1 = dh_ld4(p + 512u + (lane << 4u), pol);
    };
    bool fast4 = ((chunks & 3u) == 0u) && (chunks >= 4u);
    if constexpr (EARLY) {
        if (cnt > 0u && fast4) {
            uint4 p0, p1; prefetch4(recs + u64(i_base) * wstride, p0, p1);
            *reinterpret_cast<uint4*>(&sm_w[warp][lane << 2u]) = p0;
            if (lane < 6u) *reinterpret_cast<uint4*>(&sm_w[warp][128u + (lane << 2u)]) = p1;
        }
        TESSERA_PDL_WAIT();
    }
    dh_screen_norms<MR_S>(x, x_bf16, 0u, r_cnt, n, k, groups, cert, xn, l1, floors, floor_at);
    if (cnt > 0u) {
        uint4 q0, q1;
        if constexpr (!EARLY) { if (fast4) prefetch4(recs + u64(i_base) * wstride, q0, q1); }
        for (u32 v = 0u; v < cnt; v++) {
            const u8* rp = recs + u64(i_base + v) * wstride;
            float acc[MR_S] = {}, bnd[MR_S] = {};
            if (fast4) {
#pragma unroll 1
                for (u32 ch = 0u; ch < chunks; ch += 4u) {
                    if (!EARLY || v > 0u || ch > 0u) {
                        *reinterpret_cast<uint4*>(&sm_w[warp][lane << 2u]) = q0;
                        if (lane < 6u) *reinterpret_cast<uint4*>(&sm_w[warp][128u + (lane << 2u)]) = q1;
                        __syncwarp();
                    }
                    rp += 608u;
                    if (ch + 4u < chunks) prefetch4(rp, q0, q1);
                    else if (v + 1u < cnt) prefetch4(recs + u64(i_base + v + 1u) * wstride, q0, q1);
#pragma unroll
                    for (u32 sub = 0u; sub < 4u; sub++)
                        dh_s_chunk1<MR_S>(sm_w[warp] + sub * 38u, x, x_bf16, xn, r_cnt, k, groups, ch + sub, lane, s_lane, s_sh, e_lane, e_sh, own, step, slack, acc, bnd);
                    __syncwarp();
                }
            } else {
                for (u32 ch = 0u; ch < chunks; ch++, rp += 152u) {
                    if (lane < 19u) *reinterpret_cast<uint2*>(&sm_w[warp][lane * 2u]) = dh_ld2(rp + lane * 8u);
                    __syncwarp();
                    dh_s_chunk1<MR_S>(sm_w[warp], x, x_bf16, xn, r_cnt, k, groups, ch, lane, s_lane, s_sh, e_lane, e_sh, own, step, slack, acc, bnd);
                    __syncwarp();
                }
            }
#pragma unroll
            for (u32 r = 0u; r < MR_S; r++) {
                if (r >= r_cnt) break;
                float b = dh_warp_sum(bnd[r]) + (cert ? ldexpf(k, -140) : 0.0f), a = dh_warp_sum(acc[r]);
                if (lane == 0u) dh_emit_screen<SPLIT_AB>(
                    out, rows, n, k, r, i_base + v, a, b, cert, cert && !(l1[r] * wmax * 1.01f <= 0x1p126f),
                    pairs, s0, s1, use_tanh, s2, floors[warp * MR_S + r], floor_at[warp * MR_S + r]);
            }
        }
    }
    TESSERA_PDL_GO();
    dh_screen_finish<SPLIT_AB, MR_S>(x, x_bf16, out, 0u, r_cnt, rows, n, k, pairs, floors, floor_at);
}

// Generic scalar screen for F32 inputs or custom warps.
template <bool SPLIT_AB>
TESSERA_FN void dh_screen_body(
    const u8* x, const u8* w, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16, float step, float slack,
    u32 pairs, float s0, float s1, u32 use_tanh, float s2) {
    TESSERA_PDL_WAIT();
    u32 r_base = blockIdx.y * DH_MASK;
    if (r_base >= rows) return;
    u32 r_cnt = min(DH_MASK, rows - r_base), groups = k >> 5u;
    extern __shared__ u16 xn[];
    __shared__ float floors[DH_MASK * DH_WARPS];
    __shared__ u32 floor_at[DH_MASK * DH_WARPS];
    __shared__ float l1[DH_MASK];
    bool cert = step > 0.0f;
    dh_screen_norms<DH_MASK>(x, x_bf16, r_base, r_cnt, n, k, groups, cert, xn, l1, floors, floor_at);
    const u8* recs = w + DH_HEAD;
    float wmax = reinterpret_cast<const float*>(w)[2];
    u32 chunks = k >> 8u, warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 last = min((blockIdx.x + 1u) * u32(DH_TILE), n);
    for (u32 i0 = blockIdx.x * u32(DH_TILE) + warp * DH_VROWS; i0 < last; i0 += DH_WARPS * DH_VROWS) {
        for (u32 r0 = 0u; r0 < r_cnt; r0 += DH_ROWS) {
            float acc[DH_VROWS][DH_ROWS] = {}, bnd[DH_VROWS][DH_ROWS] = {};
            for (u32 c0 = lane * 8u; c0 < k; c0 += 256u * DH_UNROLL) {
                u32 word[DH_VROWS][DH_UNROLL], half[DH_VROWS][DH_UNROLL], err[DH_VROWS][DH_UNROLL];
#pragma unroll
                for (u32 v = 0u; v < DH_VROWS; v++) {
#pragma unroll
                    for (u32 c = 0u; c < DH_UNROLL; c++) {
                        u32 ch = (c0 >> 8u) + c;
                        if (ch >= chunks) break;
                        const u8* rec = recs + (u64(min(i0 + v, last - 1u)) * chunks + ch) * 152u;
                        word[v][c] = mma::ld_nc_u32(rec + lane * 4u);
                        half[v][c] = __ldg(reinterpret_cast<const u16*>(rec + 128u) + (lane >> 2u));
                        err[v][c] = (lane & 3u) == 0u ? __ldg(rec + 144u + (lane >> 2u)) : 0u;
                    }
                }
#pragma unroll
                for (u32 c = 0u; c < DH_UNROLL; c++) {
                    u32 e = c0 + c * 256u;
                    if (e >= k) break;
#pragma unroll
                    for (u32 r = 0u; r < DH_ROWS; r++) {
                        if (r0 + r >= r_cnt) break;
                        float xv[8];
                        dh_x8(x, x_bf16, u64(r_base + r0 + r) * k + e, xv);
                        float norm = (cert && (lane & 3u) == 0u) ? dh_bf16_load(xn[(r0 + r) * groups + (e >> 5u)]) : 0.0f;
#pragma unroll
                        for (u32 v = 0u; v < DH_VROWS; v++) {
                            float s = mma::f16_to_f32(half[v][c]), d = 0.0f;
                            float unit = fmaxf(fabsf(s), DH_MIN_SCALE) * fmaf(float(err[v][c]), step, slack);
#pragma unroll
                            for (u32 j = 0u; j < 8u; j++) d = fmaf(float(int((word[v][c] >> (4u * j)) & 15u) - 8), xv[j], d);
                            acc[v][r] = fmaf(s, d, acc[v][r]); bnd[v][r] = fmaf(unit, norm, bnd[v][r]);
                        }
                    }
                }
            }
#pragma unroll
            for (u32 v = 0u; v < DH_VROWS; v++) {
#pragma unroll
                for (u32 r = 0u; r < DH_ROWS; r++) {
                    if (r0 + r >= r_cnt || i0 + v >= last) break;
                    float b = dh_warp_sum(bnd[v][r]) + (cert ? ldexpf(k, -140) : 0.0f), a = dh_warp_sum(acc[v][r]);
                    if (lane != 0u) continue;
                    u32 at = warp * DH_MASK + r0 + r;
                    dh_emit_screen<SPLIT_AB>(
                        out, rows, n, k, r_base + r0 + r, i0 + v, a, b, cert,
                        cert && !(l1[r0 + r] * wmax * 1.01f <= 0x1p126f), pairs, s0, s1, use_tanh,
                        s2, floors[at], floor_at[at]);
                }
            }
        }
    }
    TESSERA_PDL_GO();
    dh_screen_finish<SPLIT_AB, DH_MASK>(x, x_bf16, out, r_base, r_cnt, rows, n, k, pairs, floors, floor_at);
}

// Block-tiled BN=64 BF16 MMA screen with warp-resident weights.
template <bool SPLIT_AB, u32 MR>
TESSERA_FN void dh_mma_run(const DhMmaArgs& a) {
    constexpr bool EARLY = (DH_EARLY_PDL != 0);
    if constexpr (!EARLY) TESSERA_PDL_WAIT();
    constexpr u32 BM = MR * 16u, X_PASS = (BM + 31u) >> 5u;
    __shared__ union alignas(16) { u32 sx[2][BM][32]; DhMmaEp<SPLIT_AB> ep; } sm;
    __shared__ float xn_s[2][BM * 2u], l1[BM];
    bool cert = a.step > 0.0f;
    u32 tid = threadIdx.x, wn = tid >> 5u, lane = tid & 31u, chunks = a.k >> 8u, total_s = chunks * 4u;
    u32 g = lane >> 2u, t4 = lane & 3u, sh = t4 << 3u, mr_m = lane >> 3u, mo = lane & 7u;
    u32 lar = lane & 15u, lah = lane >> 4u, xr0 = tid >> 3u, xc = tid & 7u;
    u32 xsw = matmul::swiz<32u>(xr0, xc), sub_n = xc >> 2u, q_n = xc & 3u;
    u32 i_base = blockIdx.x * DH_MMA_BN, last = min(i_base + DH_MMA_BN, a.n);
    u32 i0 = i_base + wn * 8u, vr_lim = last > i0 ? (last - 1u - i0) : 0u, wstride = chunks * 152u;
    const u8* w0_ptr = a.w + DH_HEAD + u64(min(i0, last - 1u)) * wstride;
    u64 pol = dh_evict_pol();
    float acc[MR][4] = {}, bnd[MR][4] = {}, my_a1[X_PASS] = {};
    u32 c[8];
#pragma unroll
    for (u32 vr = 0u; vr < 8u; vr++) c[vr] = dh_ld_u32(w0_ptr + u64(min(vr, vr_lim)) * wstride + lane * 4u, pol);
    u32 m0 = (mo < 6u) ? dh_ld_u32(w0_ptr + u64(min(mr_m * 2u, vr_lim)) * wstride + 128u + mo * 4u, pol) : 0u;
    u32 m1 = (mo < 6u) ? dh_ld_u32(w0_ptr + u64(min(mr_m * 2u + 1u, vr_lim)) * wstride + 128u + mo * 4u, pol) : 0u;
    if constexpr (EARLY) TESSERA_PDL_WAIT();
    dh_mma_cp_x<BM, X_PASS>(sm.sx[0], a.x, a.r_base, a.r_cnt, a.k, 0u, tid, xr0, xc, xsw);
    matmul::cp_wait0();
    if (cert) dh_mma_stage_norms<BM, X_PASS>(sm.sx[0], a.r_cnt, tid, xr0, xsw, sub_n, q_n, my_a1, xn_s[0]);
    prim::block_sync();
#pragma unroll 1
    for (u32 ch = 0u; ch < chunks; ch++) {
        dh_transpose8(c, g);
        bool has_next = (ch + 1u < chunks);
        const u8* wn_ptr = w0_ptr + 152u;
#pragma unroll
        for (u32 s = 0u; s < 4u; s++) {
            u32 s_abs = ch * 4u + s, st = s & 1u, nxt = st ^ 1u;
            if (s_abs + 1u < total_s) dh_mma_cp_x<BM, X_PASS>(sm.sx[nxt], a.x, a.r_base, a.r_cnt, a.k, s_abs + 1u, tid, xr0, xc, xsw);
            u32 sw0 = __shfl_sync(0xffffffffu, m0, (t4 << 3u) | s);
            u32 sw1 = __shfl_sync(0xffffffffu, m1, (t4 << 3u) | s);
            u32 ew0 = cert ? __shfl_sync(0xffffffffu, m0, (t4 << 3u) | (4u + (s >> 1u))) : 0u;
            u32 ew1 = cert ? __shfl_sync(0xffffffffu, m1, (t4 << 3u) | (4u + (s >> 1u))) : 0u;
            if (s == 3u && has_next && mo < 6u) {
                m0 = dh_ld_u32(wn_ptr + u64(min(mr_m * 2u, vr_lim)) * wstride + 128u + mo * 4u, pol);
                m1 = dh_ld_u32(wn_ptr + u64(min(mr_m * 2u + 1u, vr_lim)) * wstride + 128u + mo * 4u, pol);
            }
#pragma unroll
            for (u32 sub = 0u; sub < 2u; sub++) {
                u32 sg = s * 2u + sub, base_l = g << 2u;
                u32 blo[2] = {
                    dh_nib_bf16((__shfl_sync(0xffffffffu, c[sg], base_l) >> sh) & 0xFFu),
                    dh_nib_bf16((__shfl_sync(0xffffffffu, c[sg], base_l | 1u) >> sh) & 0xFFu),
                };
                u32 bhi[2] = {
                    dh_nib_bf16((__shfl_sync(0xffffffffu, c[sg], base_l | 2u) >> sh) & 0xFFu),
                    dh_nib_bf16((__shfl_sync(0xffffffffu, c[sg], base_l | 3u) >> sh) & 0xFFu),
                };
                if (has_next) c[sg] = dh_ld_u32(wn_ptr + u64(min(sg, vr_lim)) * wstride + lane * 4u, pol);
                float sc0, sc1, u0, u1;
                dh_scale_err(sw0, sw1, ew0, ew1, s, sub, cert, a.step, a.slack, sc0, sc1, u0, u1);
                dh_mma_k32<BM, MR>(sm.sx[st], xn_s[st], a.r_cnt, lar, lah, g, sub, cert, blo, bhi, sc0, sc1, u0, u1, acc, bnd);
            }
            if (s_abs + 1u < total_s) {
                matmul::cp_wait0();
                if (cert) dh_mma_stage_norms<BM, X_PASS>(sm.sx[nxt], a.r_cnt, tid, xr0, xsw, sub_n, q_n, my_a1, xn_s[nxt]);
                prim::block_sync();
            }
        }
        w0_ptr = wn_ptr;
    }
    if (cert) dh_mma_reduce_l1<BM, X_PASS>(tid, xr0, xc, my_a1, l1);
    prim::block_sync();
    TESSERA_PDL_GO();
    dh_mma_epi<SPLIT_AB, MR>(a, i_base, last, cert, reinterpret_cast<const float*>(a.w)[2], cert ? ldexpf(a.k, -140) : 0.0f, acc, bnd, l1, sm.ep);
}

// Dispatches BN=64 BF16 MMA screen.
template <bool SPLIT_AB, u32 MR>
TESSERA_FN void dh_mma_body(
    const u8* x, const u8* w, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16, float step, float slack,
    u32 pairs, float s0, float s1, u32 use_tanh, float s2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && DH_WARPS == 8
    u32 r_base = blockIdx.y * (MR * 16u);
    if (r_base >= rows) return;
    u32 r_cnt = min(MR * 16u, rows - r_base);
    dh_mma_run<SPLIT_AB, MR>(DhMmaArgs{x, w, out, r_base, r_cnt, rows, n, k, x_bf16, pairs, use_tanh, step, slack, s0, s1, s2});
#else
    dh_screen_body<SPLIT_AB>(x, w, out, rows, n, k, x_bf16, step, slack, pairs, s0, s1, use_tanh, s2);
#endif
}

#ifndef DH_ONLY
#define DH_ONLY 0
#endif

// Plain and split-bound screen entry macros.
#define DH_SCREEN_PLAIN(NAME, BODY, ...)                                                           \
    extern "C" __global__ __launch_bounds__(__VA_ARGS__) void NAME(                                \
        const u8* x, const u8* w, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16, float step,        \
        float slack, u32 pairs, float s0, float s1, u32 use_tanh, float s2) {                      \
        BODY(false, x, w, out, rows, n, k, x_bf16, step, slack, pairs, s0, s1, use_tanh, s2);      \
    }
#define DH_SCREEN_AB(AB_NAME, BODY, ...)                                                           \
    extern "C" __global__ __launch_bounds__(__VA_ARGS__) void AB_NAME(                             \
        const u8* x, const u8* w, const u16* /*bf16*/, u32* out, u32 rows, u32 n, u32 k,           \
        u32 x_bf16, float step, float slack, u32 pairs) {                                          \
        BODY(true, x, w, out, rows, n, k, x_bf16, step, slack, pairs, 1.0f, 1.0f, 0u, 1.0f);       \
    }
#define DH_SCREEN_PAIR(N, A, B, ...) DH_SCREEN_PLAIN(N, B, __VA_ARGS__) DH_SCREEN_AB(A, B, __VA_ARGS__)

#define DH_CALL_SCALAR(S, ...) dh_screen_body<S>(__VA_ARGS__)
#define DH_CALL_S1(S, ...) dh_screen_s_body<S, 1u>(__VA_ARGS__)
#define DH_CALL_S2(S, ...) dh_screen_s_body<S, 2u>(__VA_ARGS__)
#define DH_CALL_S4(S, ...) dh_screen_s_body<S, 4u>(__VA_ARGS__)
#define DH_CALL_MMA1(S, ...) dh_mma_body<S, 1u>(__VA_ARGS__)
#define DH_CALL_MMA2(S, ...) dh_mma_body<S, 2u>(__VA_ARGS__)
#define DH_CALL_MMA4(S, ...) dh_mma_body<S, 4u>(__VA_ARGS__)
#define DH_CALL_MMA6(S, ...) dh_mma_body<S, 6u>(__VA_ARGS__)
#define DH_CALL_MMA8(S, ...) dh_mma_body<S, 8u>(__VA_ARGS__)

#if !DH_ONLY || DH_ONLY == 1
DH_SCREEN_PAIR(dh_screen, dh_screen_ab, DH_CALL_SCALAR, DH_THREADS)
#endif
#if !DH_ONLY || DH_ONLY == 2
DH_SCREEN_PAIR(dh_screen_s1, dh_screen_ab_s1, DH_CALL_S1, DH_THREADS, DH_MMA_BLK(4))
#endif
#if !DH_ONLY || DH_ONLY == 3
DH_SCREEN_PAIR(dh_screen_s2, dh_screen_ab_s2, DH_CALL_S2, DH_THREADS, DH_MMA_BLK(3))
#endif
#if !DH_ONLY || DH_ONLY == 4
DH_SCREEN_PAIR(dh_screen_s4, dh_screen_ab_s4, DH_CALL_S4, DH_THREADS, DH_MMA_BLK(2))
#endif
#if !DH_ONLY || DH_ONLY == 5
DH_SCREEN_PLAIN(dh_screen_mma, DH_CALL_MMA1, DH_THREADS, DH_MMA_BLK(3))
#endif
#if !DH_ONLY || DH_ONLY == 6
DH_SCREEN_PLAIN(dh_screen_mma2, DH_CALL_MMA2, DH_THREADS, DH_MMA_BLK(3))
#endif
#if !DH_ONLY || DH_ONLY == 7
DH_SCREEN_PLAIN(dh_screen_mma4, DH_CALL_MMA4, DH_THREADS, DH_MMA_BLK(2))
#endif
#if !DH_ONLY || DH_ONLY == 8
DH_SCREEN_PLAIN(dh_screen_mma6, DH_CALL_MMA6, DH_THREADS, DH_MMA_BLK(2))
#endif
#if !DH_ONLY || DH_ONLY == 9
DH_SCREEN_PLAIN(dh_screen_mma8, DH_CALL_MMA8, DH_THREADS, DH_MMA_BLK(1))
#endif
#if !DH_ONLY || DH_ONLY == 10
DH_SCREEN_AB(dh_screen_ab_mma, DH_CALL_MMA1, DH_THREADS, DH_MMA_BLK(3))
#endif
#if !DH_ONLY || DH_ONLY == 11
DH_SCREEN_AB(dh_screen_ab_mma2, DH_CALL_MMA2, DH_THREADS, DH_MMA_BLK(3))
#endif
#if !DH_ONLY || DH_ONLY == 12
DH_SCREEN_AB(dh_screen_ab_mma4, DH_CALL_MMA4, DH_THREADS, DH_MMA_BLK(2))
#endif
#if !DH_ONLY || DH_ONLY == 13
DH_SCREEN_AB(dh_screen_ab_mma6, DH_CALL_MMA6, DH_THREADS, DH_MMA_BLK(2))
#endif
#if !DH_ONLY || DH_ONLY == 14
DH_SCREEN_AB(dh_screen_ab_mma8, DH_CALL_MMA8, DH_THREADS, DH_MMA_BLK(1))
#endif

// Rescore: exact BF16 logits over F16-ceil bounds.
#if !DH_ONLY || DH_ONLY == 15
extern "C" __global__ __launch_bounds__(DH_RESCORE_THREADS, DH_RESCORE_BLK) void dh_rescore(
    const u8* x, const u16* w, const u32* screen, const u32* floors, u32* pairs, u32 rows, u32 n,
    u32 k, u32 x_bf16, float s0, float s1, u32 use_tanh, float s2, u32 floor_ranks) {
    u32 r_base = blockIdx.y * DH_RESCORE_MASK;
    if (r_base >= rows) return;
    u32 r_cnt = min(DH_RESCORE_MASK, rows - r_base), warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    __shared__ float sv[DH_RESCORE_WARPS * DH_RESCORE_MASK], row_f[DH_RESCORE_MASK];
    __shared__ u32 si[DH_RESCORE_WARPS * DH_RESCORE_MASK];
    float* bv = sv + warp * DH_RESCORE_MASK; u32* bi = si + warp * DH_RESCORE_MASK;
    for (u32 r = lane; r < r_cnt; r += 32u) bv[r] = dh_neg_inf(), bi[r] = n;
    u64 pol = dh_evict_pol();
    TESSERA_PDL_WAIT();
    if (threadIdx.x < r_cnt) row_f[threadIdx.x] = dh_row_floor(floors, r_base + threadIdx.x, floor_ranks);
    prim::block_sync();
    u32 last = min((blockIdx.x + 1u) * DH_RESCORE_TILE, n), g = blockIdx.x * DH_RESCORE_TILE + warp * 32u;
    const u16* scr16 = reinterpret_cast<const u16*>(screen);
    u64 xr = u64(k) * (x_bf16 != 0u ? 2u : 4u);
    if (g < last) {
        bool in_n = g + lane < last;
        auto scan32 = [&](u32 lo, u32 hi) -> u32 {
            u32 mask = 0u;
            for (u32 r = lo; r < hi; r++) {
                float u = mma::f16_to_f32(dh_ld_u16(scr16 + u64(r_base + r) * n + g + lane, pol)), f = row_f[r];
                mask |= u32(!(u < f) || !isfinite(u) || !isfinite(f)) << (r - lo);
            }
            return mask;
        };
        u32 w0 = in_n ? scan32(0u, min(r_cnt, 32u)) : 0u;
        u32 w1 = (in_n && r_cnt > 32u) ? scan32(32u, min(r_cnt, 64u)) : 0u;
        u32 w2 = (in_n && r_cnt > 64u) ? scan32(64u, min(r_cnt, 96u)) : 0u;
        u32 w3 = (in_n && r_cnt > 96u) ? scan32(96u, r_cnt) : 0u;
        for (u32 any = __ballot_sync(0xffffffffu, (w0 | w1 | w2 | w3) != 0u); any != 0u; any &= any - 1u) {
            u32 j = __ffs(any) - 1u;
            u32 m0 = __shfl_sync(0xffffffffu, w0, j), m1 = __shfl_sync(0xffffffffu, w1, j);
            u32 m2 = __shfl_sync(0xffffffffu, w2, j), m3 = __shfl_sync(0xffffffffu, w3, j);
            auto pop1 = [&]() -> u32 {
                if (m0) { u32 r = __ffs(m0) - 1u; m0 &= m0 - 1u; return r; }
                if (m1) { u32 r = 32u + __ffs(m1) - 1u; m1 &= m1 - 1u; return r; }
                if (m2) { u32 r = 64u + __ffs(m2) - 1u; m2 &= m2 - 1u; return r; }
                u32 r = 96u + __ffs(m3) - 1u; m3 &= m3 - 1u; return r;
            };
#pragma unroll 1
            while ((m0 | m1 | m2 | m3) != 0u) {
                u32 a0 = pop1(), a1 = 0u, a2 = 0u, a3 = 0u, na = 1u;
                if (m0 | m1 | m2 | m3) { a1 = pop1(); na = 2u; }
                if (m0 | m1 | m2 | m3) { a2 = pop1(); na = 3u; }
                if (m0 | m1 | m2 | m3) { a3 = pop1(); na = 4u; }
                float d0, d1, d2, d3;
                dh_exact_list4(w, x + u64(r_base) * xr, x_bf16, a0, a1, a2, a3, na, k, g + j, pol, d0, d1, d2, d3);
                if (lane == 0u) {
                    dh_better(dh_post(d0, s0, s1, use_tanh, s2), g + j, bv[a0], bi[a0]);
                    if (na > 1u) dh_better(dh_post(d1, s0, s1, use_tanh, s2), g + j, bv[a1], bi[a1]);
                    if (na > 2u) dh_better(dh_post(d2, s0, s1, use_tanh, s2), g + j, bv[a2], bi[a2]);
                    if (na > 3u) dh_better(dh_post(d3, s0, s1, use_tanh, s2), g + j, bv[a3], bi[a3]);
                }
            }
        }
    }
    prim::block_sync();
    TESSERA_PDL_GO();
    for (u32 r = threadIdx.x; r < r_cnt; r += DH_RESCORE_THREADS) {
        float v = dh_neg_inf(); u32 b = n;
#pragma unroll
        for (u32 wi = 0u; wi < DH_RESCORE_WARPS; wi++) dh_better(sv[wi * DH_RESCORE_MASK + r], si[wi * DH_RESCORE_MASK + r], v, b);
        u64 at = (u64(r_base + r) * gridDim.x + blockIdx.x) * 2u;
        pairs[at] = __float_as_uint(v); pairs[at + 1u] = b;
    }
}
#endif

// Reduces a row's tile pairs to its block best.
TESSERA_FN void dh_fin_best(
    const u32* pairs, u32 rows, u32 n, u32 tiles, u32 skip_logits, float& bv, u32& bi) {
    __shared__ float sv[DH_FIN_WARPS];
    __shared__ u32 si[DH_FIN_WARPS];
    bv = dh_neg_inf(); bi = n;
    const u32* p = pairs + u64(skip_logits) * dh_bounds_u32(rows, n) + u64(blockIdx.x) * tiles * 2u;
    for (u32 t = threadIdx.x; t < tiles; t += DH_FIN_THREADS) dh_better(__uint_as_float(p[2u * t]), p[2u * t + 1u], bv, bi);
    dh_block_best<DH_FIN_WARPS>(bv, bi, sv, si);
}

// Seed: exact BF16 floor from the best INT4 row.
#if !DH_ONLY || DH_ONLY == 16
extern "C" __global__ __launch_bounds__(DH_FIN_THREADS) void dh_seed(
    const u8* x, const u16* w, const u32* pairs, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16,
    u32 tiles, u32 skip_logits, float s0, float s1, u32 use_tanh, float s2) {
    TESSERA_PDL_WAIT();
    float bv; u32 bi, r = blockIdx.x;
    dh_fin_best(pairs, rows, n, tiles, skip_logits, bv, bi);
    float floor = dh_neg_inf();
    if (bi < n && (threadIdx.x >> 5u) == 0u) {
        u64 xr = u64(k) * (x_bf16 != 0u ? 2u : 4u);
        floor = dh_post(dh_exact_one(w, x + u64(r) * xr, x_bf16, k, bi), s0, s1, use_tanh, s2);
    }
    TESSERA_PDL_GO();
    if (threadIdx.x == 0u) out[r] = __float_as_uint(floor);
}
#endif

// Fold: row best as value, global id, or pair.
#if !DH_ONLY || DH_ONLY == 17
extern "C" __global__ __launch_bounds__(DH_FIN_THREADS) void dh_fold(
    const u32* pairs, u32* out, u32 rows, u32 n, u32 tiles, u32 skip_logits, u32 values, u32 first,
    u32 whole) {
    TESSERA_PDL_WAIT();
    float bv; u32 bi, r = blockIdx.x;
    dh_fin_best(pairs, rows, n, tiles, skip_logits, bv, bi);
    TESSERA_PDL_GO();
    if (threadIdx.x == 0u) {
        u32 id = bi < n ? first + bi : whole;
        if (values == 2u) { out[2u * r] = __float_as_uint(bv); out[2u * r + 1u] = id; }
        else out[r] = values != 0u ? __float_as_uint(bv) : id;
    }
}
#endif
#endif
