// Shared MXFP8 verify load/epilogue primitives and direct-FMA M=5..8 engine.
#ifndef TESSERA_MV_FMA_CUH
#define TESSERA_MV_FMA_CUH

#ifndef MV_EVICT
#define MV_EVICT 1
#endif
#ifndef MV_EARLY
#define MV_EARLY 0
#endif
#ifndef MV_K512
#define MV_K512 0
#endif
#ifndef MV_K256
#define MV_K256 0
#endif
#ifndef MV_ONE_CHUNK
#define MV_ONE_CHUNK 0
#endif
#ifndef MV_ONE_HALF
#define MV_ONE_HALF 0
#endif
#ifndef MV_PRE_X
#define MV_PRE_X 0
#endif
#ifndef MV_SHORT_K
#define MV_SHORT_K 0
#endif
#ifndef MV_PLANAR
#define MV_PLANAR 0
#endif
#ifndef MV_FMA_M
#define MV_FMA_M 0
#endif
#ifndef MV_FMA_WARPS
#define MV_FMA_WARPS 4
#endif
#define MV_FMA_THREADS (MV_FMA_WARPS * 32)
#ifndef MV_FMA_BLK
#if defined(X_BF16) && (MV_PLANAR || MV_FMA_M <= 6)
#define MV_FMA_BLK (25 / MV_FMA_WARPS)
#elif defined(X_BF16)
#define MV_FMA_BLK ((20 / MV_FMA_WARPS) < 3 ? 3 : (20 / MV_FMA_WARPS))
#else
#define MV_FMA_BLK ((24 / MV_FMA_WARPS) < 4 ? (24 / MV_FMA_WARPS) : 4)
#endif
#endif

#if defined(TESSERA_CUDA)
using namespace tessera;
namespace {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define MV_BLACKWELL 1
#else
#define MV_BLACKWELL 0
#endif

#if MV_BLACKWELL
TESSERA_FN u64 mv_evict_pol() {
#if MV_EVICT == 1 || MV_EVICT == 3
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}
TESSERA_FN uint4 mv_ld_nc4(const void* p) {
    u32 d[4];
    mma::ld_nc_v4(static_cast<const u8*>(p), d);
    return make_uint4(d[0], d[1], d[2], d[3]);
}
#if MV_EVICT == 3
#define MV_EV_OP "ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint."
#elif MV_EVICT == 1
#define MV_EV_OP "ld.global.L1::no_allocate.L2::cache_hint."
#endif
TESSERA_FN uint4 mv_ld_evict4(const void* p, u64 pol) {
#if defined(MV_EV_OP)
    uint4 v;
    asm(MV_EV_OP "v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
    return v;
#elif MV_EVICT == 2
    (void)pol;
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
#else
    (void)pol;
    return mv_ld_nc4(p);
#endif
}
TESSERA_FN float mv_load_x1(const mma::x_t* p, u64 idx) {
#if defined(X_BF16)
    return __uint_as_float(u32(p[idx]) << 16u);
#else
    return p[idx];
#endif
}
TESSERA_FN float mv_e8m0_f32(u32 e) {
    return __uint_as_float(e == 0u ? 0x00400000u : (e == 0xFFu ? 0x7FC00000u : (e << 23u)));
}
#if MV_PLANAR
TESSERA_FN const u8* mv_planar_scales(const u8* w) {
    return w + 128ull + __ldg(reinterpret_cast<const unsigned long long*>(w));
}
#endif
TESSERA_FN float mv_epi(float v, u32 mode, const mma::o_t* __restrict__ other, u32 r, u32 gc, u32 n) {
#if defined(MV_PLAIN)
    (void)mode;
    (void)other;
    (void)r;
    (void)gc;
    (void)n;
    return v;
#else
    if (mode == 0u) return v;
#if defined(MV_MID_BF16)
    v = __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
#endif
    u32 c = epi::code(mode);
    float o = epi::per_out(c) ? mma::load_o(other, u64(r) * u64(n) + u64(gc))
                              : (epi::per_col(c) ? mma::load_o(other, u64(gc)) : 0.0f);
    return epi::apply(v, c, o);
#endif
}

#if MV_FMA_M > 0
TESSERA_FN float mv_fma_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
TESSERA_FN float2 mv_fma_sc2(float2 v, float sc) { return make_float2(v.x * sc, v.y * sc); }
TESSERA_FN float mv_fma4(float2 a, float2 b, u32 x0, u32 x1, float acc) {
    return fmaf(a.x, __uint_as_float(x0 << 16u), fmaf(a.y, __uint_as_float(x0 & 0xFFFF0000u),
                fmaf(b.x, __uint_as_float(x1 << 16u), fmaf(b.y, __uint_as_float(x1 & 0xFFFF0000u), acc))));
}
TESSERA_FN uint2 mv_fma_ld_sm2(const u32* s, u32 w, u32 sh) {
    if (sh == 0u) return make_uint2(s[w], s[w + 1u]);
    u32 a = s[w], b = s[w + 1u], c = s[w + 2u], o0, o1;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(o0) : "r"(a), "r"(b), "r"(sh));
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(o1) : "r"(b), "r"(c), "r"(sh));
    return make_uint2(o0, o1);
}
template <u32 M>
TESSERA_FN void mv_fma_accum8(float acc[M], const mma::x_t* __restrict__ x, u64 col, u32 k,
                              u32 w0, u32 w1, float sc) {
    float2 wa0 = mv_fma_sc2(mma::e4m3x2_to_f32x2(w0), sc);
    float2 wa1 = mv_fma_sc2(mma::e4m3x2_to_f32x2(w0 >> 16u), sc);
#if defined(X_BF16)
    float2 wb0 = mv_fma_sc2(mma::e4m3x2_to_f32x2(w1), sc);
    float2 wb1 = mv_fma_sc2(mma::e4m3x2_to_f32x2(w1 >> 16u), sc);
    uint4 xh0[4];
#pragma unroll
    for (u32 r = 0u; r < 4u; r++) xh0[r] = __ldg(reinterpret_cast<const uint4*>(x + u64(r) * u64(k) + col));
#pragma unroll
    for (u32 r = 0u; r < 4u; r++) {
        acc[r] = mv_fma4(wa0, wa1, xh0[r].x, xh0[r].y, acc[r]);
        acc[r] = mv_fma4(wb0, wb1, xh0[r].z, xh0[r].w, acc[r]);
    }
    if constexpr (M > 4u) {
        constexpr u32 REM = M - 4u;
        uint4 xh1[REM];
#pragma unroll
        for (u32 r = 0u; r < REM; r++) {
            xh1[r] = __ldg(reinterpret_cast<const uint4*>(x + u64(4u + r) * u64(k) + col));
        }
#pragma unroll
        for (u32 r = 0u; r < REM; r++) {
            acc[4u + r] = mv_fma4(wa0, wa1, xh1[r].x, xh1[r].y, acc[4u + r]);
            acc[4u + r] = mv_fma4(wb0, wb1, xh1[r].z, xh1[r].w, acc[4u + r]);
        }
    }
#else
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        float4 xa = __ldg(reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col));
        acc[r] = fmaf(wa0.x, xa.x, fmaf(wa0.y, xa.y, fmaf(wa1.x, xa.z, fmaf(wa1.y, xa.w, acc[r]))));
    }
    float2 wb0 = mv_fma_sc2(mma::e4m3x2_to_f32x2(w1), sc);
    float2 wb1 = mv_fma_sc2(mma::e4m3x2_to_f32x2(w1 >> 16u), sc);
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        float4 xb = __ldg(reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col + 4u));
        acc[r] = fmaf(wb0.x, xb.x, fmaf(wb0.y, xb.y, fmaf(wb1.x, xb.z, fmaf(wb1.y, xb.w, acc[r]))));
    }
#endif
}
#if defined(X_BF16)
template <u32 R0, u32 RN>
TESSERA_FN void mv_fma_gu_rows(float* ag, float* au, const u16* __restrict__ x, u64 col, u32 k,
                               u32 g0, u32 g1, float sg, u32 u0, u32 u1, float su) {
    uint4 xh[RN];
#pragma unroll
    for (u32 r = 0u; r < RN; r++) xh[r] = __ldg(reinterpret_cast<const uint4*>(x + u64(R0 + r) * u64(k) + col));
    {
        float2 ga0 = mv_fma_sc2(mma::e4m3x2_to_f32x2(g0), sg);
        float2 ga1 = mv_fma_sc2(mma::e4m3x2_to_f32x2(g0 >> 16u), sg);
        float2 ua0 = mv_fma_sc2(mma::e4m3x2_to_f32x2(u0), su);
        float2 ua1 = mv_fma_sc2(mma::e4m3x2_to_f32x2(u0 >> 16u), su);
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            ag[R0 + r] = mv_fma4(ga0, ga1, xh[r].x, xh[r].y, ag[R0 + r]);
            au[R0 + r] = mv_fma4(ua0, ua1, xh[r].x, xh[r].y, au[R0 + r]);
        }
    }
    {
        float2 gb0 = mv_fma_sc2(mma::e4m3x2_to_f32x2(g1), sg);
        float2 gb1 = mv_fma_sc2(mma::e4m3x2_to_f32x2(g1 >> 16u), sg);
        float2 ub0 = mv_fma_sc2(mma::e4m3x2_to_f32x2(u1), su);
        float2 ub1 = mv_fma_sc2(mma::e4m3x2_to_f32x2(u1 >> 16u), su);
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            ag[R0 + r] = mv_fma4(gb0, gb1, xh[r].z, xh[r].w, ag[R0 + r]);
            au[R0 + r] = mv_fma4(ub0, ub1, xh[r].z, xh[r].w, au[R0 + r]);
        }
    }
}
#endif
template <u32 M>
TESSERA_FN void mv_fma_accum8_gu(float ag[M], float au[M], const mma::x_t* __restrict__ x,
                                 u64 col, u32 k, u32 g0, u32 g1, float sg, u32 u0, u32 u1, float su) {
#if defined(X_BF16)
    mv_fma_gu_rows<0u, 4u>(ag, au, x, col, k, g0, g1, sg, u0, u1, su);
    if constexpr (M > 4u) mv_fma_gu_rows<4u, M - 4u>(ag, au, x, col, k, g0, g1, sg, u0, u1, su);
#else
    mv_fma_accum8<M>(ag, x, col, k, g0, g1, sg);
    mv_fma_accum8<M>(au, x, col, k, u0, u1, su);
#endif
}

// Cold FP64 fallback on cross-warp FP32 overflow.
static __device__ __noinline__ float mv_fma_row_dot_f64(const mma::x_t* __restrict__ x,
                                                        const u8* __restrict__ w,
                                                        u32 r, u32 row, u32 k) {
    u32 groups = k >> 5u;
    const mma::x_t* xr = x + u64(r) * u64(k);
#if MV_PLANAR
    const u8* cp = w + 128ull + u64(row) * u64(k);
    const u8* sp = mv_planar_scales(w) + u64(row) * u64(groups);
#else
    const u8* wr = w + u64(row) * (u64(groups) * 33ull);
#endif
    double sum = 0.0;
#pragma unroll 1
    for (u32 g = 0u; g < groups; g++) {
#if MV_PLANAR
        double sc = double(mv_e8m0_f32(__ldg(sp + g)));
        const u8* qp = cp + (u64(g) << 5u);
#else
        const u8* bp = wr + u64(g) * 33ull;
        double sc = double(mv_e8m0_f32(__ldg(bp)));
        const u8* qp = bp + 1u;
#endif
        u64 col0 = u64(g) << 5u;
#pragma unroll 1
        for (u32 j = 0u; j < 32u; j += 2u) {
            u32 w2 = u32(__ldg(qp + j)) | (u32(__ldg(qp + j + 1u)) << 8u);
            float2 fv = mma::e4m3x2_to_f32x2(w2);
            float x0 = mv_load_x1(xr, col0 + j), x1 = mv_load_x1(xr, col0 + j + 1u);
            sum += double(fv.x) * sc * double(x0) + double(fv.y) * sc * double(x1);
        }
    }
    return float(sum);
}

template <u32 M, u32 W>
TESSERA_FN void mv_fma_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                           const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out,
                           u32 m, u32 n, u32 k, u32 mode) {
    (void)m;
    __shared__ float part[M][W];
    u32 row = blockIdx.x, warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    if (row >= n) return;
    u32 chunks = k >> 9u;
    u64 pol = mv_evict_pol();
    float acc[M];
#pragma unroll
    for (u32 r = 0u; r < M; r++) acc[r] = 0.0f;
#if MV_PLANAR
    const u8* cp = w + 128ull + u64(row) * u64(k) + u64(lane << 4u);
    const u8* sp = mv_planar_scales(w) + u64(row) * u64(k >> 5u) + u64(lane >> 1u);
    uint4 q0;
    u32 e0;
    auto load = [&](u32 ch) {
        q0 = mv_ld_evict4(cp + (u64(ch) << 9u), pol);
        e0 = __ldg(sp + (u64(ch) << 4u));
    };
    if (MV_EARLY && warp < chunks) load(warp);
    TESSERA_PDL();
    if (!MV_EARLY && warp < chunks) load(warp);
    for (u32 ch = warp; ch < chunks; ch += W) {
        uint4 c0 = q0;
        u32 s0 = e0;
        if (ch + W < chunks) load(ch + W);
        u64 col = (u64(ch) << 9u) + u64(lane << 4u);
        float sc = mv_e8m0_f32(s0);
#if defined(X_BF16)
        mv_fma_accum8<M>(acc, x, col, k, c0.x, c0.y, sc);
        mv_fma_accum8<M>(acc, x, col + 8u, k, c0.z, c0.w, sc);
#else
#pragma unroll 1
        for (u32 h = 0u; h < 2u; h++) {
            u32 w0 = (h == 0u) ? c0.x : c0.z;
            u32 w1 = (h == 0u) ? c0.y : c0.w;
            mv_fma_accum8<M>(acc, x, col + u64(h << 3u), k, w0, w1, sc);
        }
#endif
    }
#else
    __shared__ __align__(16) u32 sm_buf[W][136];
    const u8* w0_a = w + u64(row) * (u64(k >> 5u) * 33ull);
    u32 b_off0 = (lane >> 2u) * 33u, q_off0 = b_off0 + 1u + ((lane & 3u) << 3u);
    u32 w0_idx = q_off0 >> 2u, sh = (q_off0 & 3u) << 3u;
    uint4 cur0, cur1;
    auto pref = [&](u32 ch) {
        const u8* p = w0_a + u64(ch) * 528ull;
        cur0 = mv_ld_evict4(p + (lane << 4u), pol);
        if (lane == 0u) cur1 = mv_ld_evict4(p + 512u, pol);
    };
    if (MV_EARLY && warp < chunks) pref(warp);
    TESSERA_PDL();
    if (!MV_EARLY && warp < chunks) pref(warp);
    for (u32 ch = warp; ch < chunks; ch += W) {
        *reinterpret_cast<uint4*>(sm_buf[warp] + (lane << 2u)) = cur0;
        if (lane == 0u) *reinterpret_cast<uint4*>(sm_buf[warp] + 128u) = cur1;
        __syncwarp();
        if (ch + W < chunks) pref(ch + W);
        const u8* sm8 = reinterpret_cast<const u8*>(sm_buf[warp]);
        u64 col0 = (u64(ch) << 9u) + u64(lane << 3u);
#pragma unroll 1
        for (u32 step = 0u; step < 2u; step++) {
            float sc = mv_e8m0_f32(sm8[b_off0 + step * 264u]);
            uint2 qw = mv_fma_ld_sm2(sm_buf[warp], w0_idx + step * 66u, sh);
            mv_fma_accum8<M>(acc, x, col0 + u64(step << 8u), k, qw.x, qw.y, sc);
        }
        __syncwarp();
    }
#endif
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        float ws = mv_fma_warp_sum(acc[r]);
        if (lane == 0u) part[r][warp] = ws;
    }
    prim::block_sync();
    if (threadIdx.x >= M) return;
    u32 r = threadIdx.x;
    float s = 0.0f;
#pragma unroll
    for (u32 wi = 0u; wi < W; wi++) s += part[r][wi];
    if (!isfinite(s)) s = mv_fma_row_dot_f64(x, w, r, row, k);
    mma::store_y(out, u64(r) * u64(n) + u64(row), mv_epi(s, mode, other, r, row, n));
}
#endif  // MV_FMA_M > 0
#endif  // MV_BLACKWELL
}  // namespace
#endif  // TESSERA_CUDA
#endif  // TESSERA_MV_FMA_CUH
