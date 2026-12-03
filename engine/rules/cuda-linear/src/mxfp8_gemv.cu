#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

TESSERA_FN float mxg_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

TESSERA_FN u64 mxg_evict_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

template <int LOAD_HINT>
TESSERA_FN uint4 mxg_ld4(const void* p, u64 pol) {
    if constexpr (LOAD_HINT == 1) {
        (void)pol;
        uint4 v;
        asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(p));
        return v;
    } else if constexpr (LOAD_HINT == 2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint4 v;
        asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(p), "l"(pol));
        return v;
#else
        (void)pol;
        u32 d[4];
        mma::ld_nc_v4(static_cast<const u8*>(p), d);
        return make_uint4(d[0], d[1], d[2], d[3]);
#endif
    } else {
        (void)pol;
        u32 d[4];
        mma::ld_nc_v4(static_cast<const u8*>(p), d);
        return make_uint4(d[0], d[1], d[2], d[3]);
    }
}

TESSERA_FN float2 mxg_scale2(float2 v, float sc) {
    return make_float2(v.x * sc, v.y * sc);
}

TESSERA_FN float mxg_dot4(float2 w0, float2 w1, float4 x, float init) {
    return fmaf(w0.x, x.x, fmaf(w0.y, x.y, fmaf(w1.x, x.z, fmaf(w1.y, x.w, init))));
}

// 8 elements/lane (256 elements per step).
template <u32 STEPS, u32 UNROLL = STEPS>
TESSERA_FN float mxg_accum8_l1(float acc, const u32* sm_u32, const u8* sm_u8,
                               const mma::x_t* __restrict__ x_ch, u32 lane) {
    u32 b_off = (lane >> 2) * 33u;
    u32 q_off = b_off + 1u + ((lane & 3u) << 3);
    u32 w_idx = q_off >> 2;
    u32 sh = (q_off & 3u) << 3;
    const mma::x_t* xp = x_ch + (lane << 3);

#pragma unroll UNROLL
    for (u32 step = 0u; step < STEPS; step++) {
        u32 eb = sm_u8[b_off + step * 264u];
        float sc = __uint_as_float(eb == 0u ? 0x00400000u : (eb == 0xFFu ? 0x7fc00000u : (eb << 23u)));
        u32 wi = w_idx + step * 66u;
        u32 q0 = sm_u32[wi];
        u32 q1 = sm_u32[wi + 1u];
        if (sh != 0u) {
            u32 q2 = sm_u32[wi + 2u];
            q0 = __funnelshift_rc(q0, q1, sh);
            q1 = __funnelshift_rc(q1, q2, sh);
        }
        float2 wa0 = mxg_scale2(mma::e4m3x2_to_f32x2(q0), sc);
        float2 wa1 = mxg_scale2(mma::e4m3x2_to_f32x2(q0 >> 16u), sc);
        float2 wb0 = mxg_scale2(mma::e4m3x2_to_f32x2(q1), sc);
        float2 wb1 = mxg_scale2(mma::e4m3x2_to_f32x2(q1 >> 16u), sc);
        const mma::x_t* xs = xp + (step << 8);
#if defined(X_BF16)
        uint4 h = *reinterpret_cast<const uint4*>(xs);
        float4 xa = make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                                __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
        float4 xb = make_float4(__uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
                                __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u));
#else
        float4 xa = *reinterpret_cast<const float4*>(xs);
        float4 xb = *reinterpret_cast<const float4*>(xs + 4);
#endif
        acc = mxg_dot4(wb0, wb1, xb, mxg_dot4(wa0, wa1, xa, acc));
    }
    return acc;
}

#if !defined(GEMV_MXFP8_NO_T256)
// Cold tail for odd 256-elem multiples (k % 512 == 256).
TESSERA_FN float mxg_tail256(float acc, const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                             u32 row, u32 k, u32 lane) {
    u32 base = k & ~256u;
    const u8* blk =
        w + (u64(row) * u64(k >> 5) + u64(base >> 5) + u64(lane >> 2)) * 33ull;
    u32 eb = u32(blk[0]);
    float sc = __uint_as_float(eb == 0u ? 0x00400000u : (eb == 0xFFu ? 0x7fc00000u : (eb << 23u)));
    const u8* qp = blk + 1u + ((lane & 3u) << 3);
    u64 col = u64(base) + u64(lane << 3);
#pragma unroll 1
    for (u32 i = 0u; i < 8u; i++) {
        acc = fmaf(mma::e4m3_to_f32(qp[i]) * sc, mma::load_e(x, col + u64(i)), acc);
    }
    return acc;
}
#endif

TESSERA_FN float mxg_round_mid(float v) {
#if defined(MID_BF16)
    return __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
#else
    return v;
#endif
}

template <int LOAD_HINT, u32 UNROLL>
TESSERA_FN float mxg_row_accum(u32* sm_u32, const mma::x_t* __restrict__ x,
                               const u8* __restrict__ w, u32 row, u32 k, u32 lane) {
    u32 chunks = k >> 9;
    u64 row_off = u64(row) * (u64(k >> 5) * 33ull);
    bool align16 = (row_off & 15ull) == 0ull;
    const u8* w0_a = w + (align16 ? row_off : (row_off - 8ull));
    u32* sm_m_u32 = align16 ? sm_u32 : (sm_u32 + 2u);
    const u8* sm_m_u8 = reinterpret_cast<const u8*>(sm_m_u32);
    u32 tail_lanes = align16 ? 1u : 2u;
    u64 pol = (LOAD_HINT == 2) ? mxg_evict_pol() : 0ull;

    float acc = 0.0f;
    uint4 cur0, cur1;
    auto fetch = [&](u32 ch) {
        const u8* p = w0_a + u64(ch) * 528ull;
        cur0 = mxg_ld4<LOAD_HINT>(p + (lane << 4), pol);
        if (lane < tail_lanes) cur1 = mxg_ld4<LOAD_HINT>(p + 512u + (lane << 4), pol);
    };
    if (chunks > 0u) fetch(0u);
    for (u32 ch = 0u; ch < chunks; ch++) {
        *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = cur0;
        if (lane < tail_lanes) *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2)) = cur1;
        __syncwarp();
        if (ch + 1u < chunks) fetch(ch + 1u);
        acc = mxg_accum8_l1<2u, UNROLL>(acc, sm_m_u32, sm_m_u8, x + (u64(ch) << 9), lane);
        __syncwarp();
    }
#if !defined(GEMV_MXFP8_NO_T256)
    if ((k & 256u) != 0u) acc = mxg_tail256(acc, x, w, row, k, lane);
#endif
    return acc;
}

}  // namespace

// 8-warp direct-L1 MXFP8 decode GEMV with fused ReLU^2.
#define GEMV_MXFP8_RELU2_THREADS 256
#if !defined(GEMV_MXFP8_RELU2_BLK)
#define GEMV_MXFP8_RELU2_BLK 4
#endif
#if !defined(GEMV_MXFP8_RELU2_LOAD)
#define GEMV_MXFP8_RELU2_LOAD 2
#endif
#if !defined(GEMV_MXFP8_RELU2_UNROLL)
#define GEMV_MXFP8_RELU2_UNROLL 2
#endif
extern "C" __global__ __launch_bounds__(GEMV_MXFP8_RELU2_THREADS, GEMV_MXFP8_RELU2_BLK) void
tessera_gemv_mxfp8_relu2(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                         mma::y_t* __restrict__ out, u32 n, u32 k) {
    __shared__ __align__(16) u32 sm_buf[8][136];
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row0 = blockIdx.x * 8u + warp;
    if (row0 >= n) return;
    constexpr u32 UNROLL = (GEMV_MXFP8_RELU2_UNROLL < 2) ? 1u : 2u;
    float acc = mxg_row_accum<GEMV_MXFP8_RELU2_LOAD, UNROLL>(sm_buf[warp], x, w, row0, k, lane);
    float s0 = mxg_warp_sum(acc);
    if (lane == 0u) {
        float r = fmaxf(mxg_round_mid(s0), 0.0f);
        mma::store_y(out, row0, r * r);
    }
}

#endif
