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
#ifndef MV_K512_CO
#define MV_K512_CO 0
#endif
#ifndef MV_BN32
#define MV_BN32 0
#endif
#ifndef MV_BN32_CPA
#define MV_BN32_CPA 0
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
#ifndef MV_FMA_MBLK
#if defined(X_BF16) && MV_FMA_M <= 6
#define MV_FMA_MBLK MV_FMA_BLK
#elif defined(X_BF16)
#define MV_FMA_MBLK (20 / MV_FMA_WARPS)
#else
#define MV_FMA_MBLK (16 / MV_FMA_WARPS)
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
#if MV_EVICT == 1 || MV_EVICT == 3 || MV_EVICT == 4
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
#elif MV_EVICT == 4
#define MV_EV_OP "ld.global.nc.L1::no_allocate.L2::cache_hint."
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
template <u32 M, bool SCALED = true>
TESSERA_FN void mv_fma_accum8(float acc[M], const mma::x_t* __restrict__ x, u64 col, u32 k,
                              u32 w0, u32 w1, float sc) {
    auto dec = [&](u32 w) {
        float2 v = mma::e4m3x2_to_f32x2(w);
        return SCALED ? mv_fma_sc2(v, sc) : v;
    };
    float2 wa0 = dec(w0), wa1 = dec(w0 >> 16u);
#if defined(X_BF16)
    float2 wb0 = dec(w1), wb1 = dec(w1 >> 16u);
    const u16* xp = x + col;
    auto ld = [&](u32 r) { return __ldg(reinterpret_cast<const uint4*>(xp + u64(r) * u64(k))); };
    auto mac = [&](u32 r, uint4 v) {
        acc[r] = mv_fma4(wa0, wa1, v.x, v.y, acc[r]);
        acc[r] = mv_fma4(wb0, wb1, v.z, v.w, acc[r]);
    };
    uint4 c0 = ld(0u), c1 = ld(1u), n0 = ld(2u), n1 = ld(3u);
    mac(0u, c0);
    mac(1u, c1);
    if constexpr (M > 4u) {
        c0 = ld(4u);
        if constexpr (M > 5u) c1 = ld(5u);
    }
    mac(2u, n0);
    mac(3u, n1);
    if constexpr (M > 6u) {
        n0 = ld(6u);
        if constexpr (M > 7u) n1 = ld(7u);
    }
    if constexpr (M > 4u) {
        mac(4u, c0);
        if constexpr (M > 5u) mac(5u, c1);
    }
    if constexpr (M > 6u) {
        mac(6u, n0);
        if constexpr (M > 7u) mac(7u, n1);
    }
#else
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        float4 xa = __ldg(reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col));
        acc[r] = fmaf(wa0.x, xa.x, fmaf(wa0.y, xa.y, fmaf(wa1.x, xa.z, fmaf(wa1.y, xa.w, acc[r]))));
    }
    float2 wb0 = dec(w1), wb1 = dec(w1 >> 16u);
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        float4 xb = __ldg(reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col + 4u));
        acc[r] = fmaf(wb0.x, xb.x, fmaf(wb0.y, xb.y, fmaf(wb1.x, xb.z, fmaf(wb1.y, xb.w, acc[r]))));
    }
#endif
}
template <u32 M, bool SCALED = true>
TESSERA_FN void mv_fma_accum16(float acc[M], const mma::x_t* __restrict__ x, u64 col, u32 k,
                               uint4 q, float sc) {
#if defined(X_BF16)
    mv_fma_accum8<M, SCALED>(acc, x, col, k, q.x, q.y, sc);
    mv_fma_accum8<M, SCALED>(acc, x, col + 8u, k, q.z, q.w, sc);
#else
#pragma unroll 1
    for (u32 h = 0u; h < 2u; h++) {
        u32 w0 = (h == 0u) ? q.x : q.z, w1 = (h == 0u) ? q.y : q.w;
        mv_fma_accum8<M, SCALED>(acc, x, col + u64(h << 3u), k, w0, w1, sc);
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
TESSERA_FN void mv_fma_row(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                           const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out,
                           u32 row, u32 m, u32 n, u32 k, u32 mode) {
    (void)m;
    __shared__ float part[M][W];
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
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
    if (chunks <= W) {
        if (warp < chunks) {
            mv_fma_accum16<M, false>(acc, x, (u64(warp) << 9u) + u64(lane << 4u), k, q0, 1.0f);
            float sc = mv_e8m0_f32(e0);
#pragma unroll
            for (u32 r = 0u; r < M; r++) acc[r] *= sc;
        }
    } else {
        for (u32 ch = warp; ch < chunks; ch += W) {
            uint4 c0 = q0;
            u32 s0 = e0;
            if (ch + W < chunks) load(ch + W);
            mv_fma_accum16<M>(acc, x, (u64(ch) << 9u) + u64(lane << 4u), k, c0, mv_e8m0_f32(s0));
        }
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
template <u32 M, u32 W>
TESSERA_FN void mv_fma_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                           const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out,
                           u32 m, u32 n, u32 k, u32 mode) {
    mv_fma_row<M, W>(x, w, other, out, blockIdx.x, m, n, k, mode);
}
template <u32 C>
TESSERA_FN void mv_pick_multi(
    u32 row0, const u8* w0, const u8* w1, const u8* w2, const u8* w3,
    mma::y_t* y0, mma::y_t* y1, mma::y_t* y2, mma::y_t* y3,
    u32 n0, u32 n1, u32 n2, u32 n3, const u8*& w, mma::y_t*& out, u32& row, u32& n) {
    w = w0; out = y0; row = row0; n = n0;
    if (row0 >= n0) {
        u32 r = row0 - n0;
        if constexpr (C == 2u) { w = w1; out = y1; row = r; n = n1; }
        else if (r < n1) { w = w1; out = y1; row = r; n = n1; }
        else if constexpr (C == 3u) { w = w2; out = y2; row = r - n1; n = n2; }
        else if (r - n1 < n2) { w = w2; out = y2; row = r - n1; n = n2; }
        else { w = w3; out = y3; row = r - n1 - n2; n = n3; }
    }
}
template <u32 M, u32 W, u32 C>
TESSERA_FN void mv_fma_multi_run(
    const mma::x_t* __restrict__ x,
    const u8* __restrict__ w0, const u8* __restrict__ w1,
    const u8* __restrict__ w2, const u8* __restrict__ w3,
    mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1,
    mma::y_t* __restrict__ y2, mma::y_t* __restrict__ y3,
    u32 m, u32 n0, u32 n1, u32 n2, u32 n3, u32 k) {
    const u8* w;
    mma::y_t* out;
    u32 row, n;
    mv_pick_multi<C>(blockIdx.x, w0, w1, w2, w3, y0, y1, y2, y3, n0, n1, n2, n3, w, out, row, n);
    mv_fma_row<M, W>(x, w, nullptr, out, row, m, n, k, 0u);
}
#else  // MV_FMA_M == 0
TESSERA_FN u32 mv_mx_scale(u32 uam, float& inv) {
    u32 u = __float_as_uint(__fmul_rn(__uint_as_float(uam), 0.002232142857f));
    u32 sc = (u >> 23u) + ((u & 0x7FFFFFu) != 0u ? 1u : 0u);
    bool is_sub = (u <= 0x00400000u);
    bool is_big = (sc >= 254u);
    sc = is_sub ? 0u : (is_big ? 254u : sc);
    u32 inv_bits = is_sub ? (254u << 23u) : (is_big ? 0x00400000u : ((254u - sc) << 23u));
    bool is_z = (uam == 0u);
    bool is_nan = (uam > 0x7F800000u);
    sc = is_nan ? 0xFFu : (is_z ? 127u : sc);
    inv = __uint_as_float((is_nan || is_z) ? 0x3F800000u : inv_bits);
    return sc;
}
#if defined(X_BF16)
TESSERA_FN u32 mv_bmax_nan(u32 a, u32 b) { u32 r; asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
TESSERA_FN u32 mv_bf4_e4m3(u32 a, u32 b, float inv) {
    u16 q0 = mma::f2_e4m3x2(__fmul_rn(__uint_as_float(a << 16u), inv), __fmul_rn(__uint_as_float(a & 0xFFFF0000u), inv));
    u16 q1 = mma::f2_e4m3x2(__fmul_rn(__uint_as_float(b << 16u), inv), __fmul_rn(__uint_as_float(b & 0xFFFF0000u), inv));
    return u32(q0) | (u32(q1) << 16u);
}
#else
TESSERA_FN u32 mv_f4_umax(float4 v) {
    return max(max(__float_as_uint(v.x) & 0x7FFFFFFFu, __float_as_uint(v.y) & 0x7FFFFFFFu),
               max(__float_as_uint(v.z) & 0x7FFFFFFFu, __float_as_uint(v.w) & 0x7FFFFFFFu));
}
TESSERA_FN u32 mv_f4_e4m3(float4 v, float inv) {
    return u32(mma::f2_e4m3x2(__fmul_rn(v.x, inv), __fmul_rn(v.y, inv))) |
           (u32(mma::f2_e4m3x2(__fmul_rn(v.z, inv), __fmul_rn(v.w, inv))) << 16u);
}
#endif
#if (MV_K512 || MV_K256 || MV_BN32) && !MV_PLANAR
template <u32 SH>
TESSERA_FN void mv_load_fa512(const u32* sw0, const u32* sw1, u32 w0, u32 (&fa)[4]) {
    if constexpr (SH == 0u) { fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u]; }
    else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(sw0[w0]), "r"(sw0[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(sw1[w0]), "r"(sw1[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[2]) : "r"(sw0[w0 + 4u]), "r"(sw0[w0 + 5u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[3]) : "r"(sw1[w0 + 4u]), "r"(sw1[w0 + 5u]), "n"(SH));
    }
}
TESSERA_FN void mv_load_fa256(const u32* sw0, const u32* sw1, u32 warp, u32 blk, u32 w0, u32 (&fa)[4]) {
    if (blk == 0u) {
        if ((warp & 1u) == 0u) mv_load_fa512<8u>(sw0, sw1, w0, fa);
        else mv_load_fa512<24u>(sw0, sw1, w0, fa);
    } else {
        if ((warp & 1u) == 0u) mv_load_fa512<16u>(sw0, sw1, w0, fa);
        else mv_load_fa512<0u>(sw0, sw1, w0, fa);
    }
}
#endif
TESSERA_FN float4 mv_inf_delta(u32 fa0, u32 fa1, u32 fa2, u32 fa3, u32 sa,
                               const mma::x_t* __restrict__ x, u32 m, u32 k,
                               u32 k0, u32 m0, u32 g, u32 t) {
    float sc0 = mv_e8m0_f32(__shfl_sync(0xFFFFFFFFu, sa, g << 2u));
    float sc1 = mv_e8m0_f32(__shfl_sync(0xFFFFFFFFu, sa, (g << 2u) | 1u));
    u32 r0 = m0 + (t << 1u);
    float4 d = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
    for (u32 ro = 0u; ro < 2u; ro++) {
        u32 mr = r0 + ro;
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll 1
        for (u32 st = 0u; st < 4u; st++) {
            u32 src = (g << 2u) | st;
            u32 w0l = __shfl_sync(0xFFFFFFFFu, fa0, src), w1l = __shfl_sync(0xFFFFFFFFu, fa1, src);
            u32 w0h = __shfl_sync(0xFFFFFFFFu, fa2, src), w1h = __shfl_sync(0xFFFFFFFFu, fa3, src);
            if (mr < m) {
                u64 xb = u64(mr) * u64(k) + u64(k0 + (st << 2u));
#pragma unroll 1
                for (u32 j = 0u; j < 4u; j++) {
                    float xl = mv_load_x1(x, xb + j), xh = mv_load_x1(x, xb + 16ull + j);
                    s0 += xl * (mma::e4m3_to_f32((w0l >> (j << 3u)) & 0xFFu) * sc0)
                        + xh * (mma::e4m3_to_f32((w0h >> (j << 3u)) & 0xFFu) * sc0);
                    s1 += xl * (mma::e4m3_to_f32((w1l >> (j << 3u)) & 0xFFu) * sc1)
                        + xh * (mma::e4m3_to_f32((w1h >> (j << 3u)) & 0xFFu) * sc1);
                }
            }
        }
        if (mr < m) {
            if (ro == 0u) { d.x = s0; d.z = s1; }
            else { d.y = s0; d.w = s1; }
        }
    }
    return d;
}
template <u32 NT>
TESSERA_FN void mv_quant_x(const mma::x_t* const x_row[NT], u32 m, u32 k_blk, u32 g,
                           u32 fb[NT][2], u32 sb[NT], u32 uam32[NT], bool& any_inf) {
#if defined(X_BF16)
    uint2 h0[NT], h1[NT];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 mr = (ti << 3u) + g;
        if (mr < m) {
            const u16* xp = x_row[ti] + k_blk;
            h0[ti] = __ldg(reinterpret_cast<const uint2*>(xp));
            h1[ti] = __ldg(reinterpret_cast<const uint2*>(xp + 16u));
        } else {
            h0[ti] = make_uint2(0u, 0u);
            h1[ti] = make_uint2(0u, 0u);
        }
    }
    any_inf = false;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 mx = mv_bmax_nan(mv_bmax_nan(h0[ti].x & 0x7FFF7FFFu, h0[ti].y & 0x7FFF7FFFu),
                             mv_bmax_nan(h1[ti].x & 0x7FFF7FFFu, h1[ti].y & 0x7FFF7FFFu));
        u32 uam = max(mx & 0xFFFFu, mx >> 16u);
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u, 4));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 2u, 4));
        uam32[ti] = uam << 16u;
        any_inf = any_inf || (uam32[ti] == 0x7F800000u);
    }
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        float inv = 1.0f;
        sb[ti] = mv_mx_scale(uam32[ti], inv);
        fb[ti][0] = mv_bf4_e4m3(h0[ti].x, h0[ti].y, inv);
        fb[ti][1] = mv_bf4_e4m3(h1[ti].x, h1[ti].y, inv);
    }
#else
    float4 v0[NT], v1[NT];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 mr = (ti << 3u) + g;
        if (mr < m) {
            const float* xp = x_row[ti] + k_blk;
            v0[ti] = __ldg(reinterpret_cast<const float4*>(xp));
            v1[ti] = __ldg(reinterpret_cast<const float4*>(xp + 16u));
        } else {
            v0[ti] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            v1[ti] = v0[ti];
        }
    }
    any_inf = false;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 u = max(mv_f4_umax(v0[ti]), mv_f4_umax(v1[ti]));
        u = max(u, __shfl_xor_sync(0xFFFFFFFFu, u, 1u, 4));
        u = max(u, __shfl_xor_sync(0xFFFFFFFFu, u, 2u, 4));
        uam32[ti] = u;
        any_inf = any_inf || (u == 0x7F800000u);
    }
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        float inv = 1.0f;
        sb[ti] = mv_mx_scale(uam32[ti], inv);
        fb[ti][0] = mv_f4_e4m3(v0[ti], inv);
        fb[ti][1] = mv_f4_e4m3(v1[ti], inv);
    }
#endif
}
template <u32 NT>
TESSERA_FN void mv_mma_issue(const u32 fa[4], u32 sa, const u32 fb[NT][2], const u32 sb[NT],
                             const u32 uam32[NT], bool any_inf, const mma::x_t* __restrict__ x,
                             u32 m, u32 k, u32 k_blk, u32 g, u32 t, float acc[NT][4]) {
    if (__any_sync(0xFFFFFFFFu, any_inf)) {
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (__any_sync(0xFFFFFFFFu, uam32[ti] == 0x7F800000u)) {
                float4 d = mv_inf_delta(fa[0], fa[1], fa[2], fa[3], sa, x, m, k, k_blk, ti << 3u, g, t);
                acc[ti][0] += d.x; acc[ti][1] += d.y; acc[ti][2] += d.z; acc[ti][3] += d.w;
            } else {
                mma::mma_mx8(acc[ti], fa, fb[ti], sa, sb[ti]);
            }
        }
    } else {
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) mma::mma_mx8(acc[ti], fa, fb[ti], sa, sb[ti]);
    }
}
TESSERA_FN float4 mv_ld_cg4(const float* p) {
    float4 v;
    asm("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
// Counts a finished split. True in the last block.
TESSERA_FN bool mv_split_done(u32* __restrict__ cnt, u32 ob, u32 total, u32 tid, u32& is_last) {
    prim::block_sync();
    if (tid == 0u) {
        u32 done = prim::fetch_add_gpu(cnt + ob, 1u) + 1u;
        is_last = (done == total) ? 1u : 0u;
        if (is_last) prim::store_relaxed_gpu(cnt + ob, 0u);
    }
    prim::block_sync();
    return is_last != 0u;
}
#endif  // MV_FMA_M > 0
#endif  // MV_BLACKWELL
}  // namespace
#endif  // TESSERA_CUDA
#endif  // TESSERA_MV_FMA_CUH
