// Warp-cooperative CUDA BF16 and MXFP8 picked decode kernels.
#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)
using namespace tessera;

#ifndef PBF16_DEC_WARPS
#define PBF16_DEC_WARPS 4u
#endif
#ifndef PBF16_DEC_RN
#define PBF16_DEC_RN 1u
#endif
#ifndef PBF16_DEC_MIN_BLK
#define PBF16_DEC_MIN_BLK 4
#endif
#ifndef PBF16_DEC_X_BF16
#define PBF16_DEC_X_BF16 0
#endif
#ifndef PBF16_DEC_Y_BF16
#define PBF16_DEC_Y_BF16 0
#endif
#ifndef PBF16_DEC_G_BF16
#define PBF16_DEC_G_BF16 0
#endif
#ifndef PBF16_DEC_W_MXFP8
#define PBF16_DEC_W_MXFP8 0
#endif
#ifndef PBF16_DEC_EVICT
#define PBF16_DEC_EVICT 0
#endif

static constexpr u32 PBF16_DEC_THREADS = PBF16_DEC_WARPS * 32u;

namespace {

TESSERA_FN float pbf16_lo(u32 pair) {
    return __uint_as_float(pair << 16u);
}

TESSERA_FN float pbf16_hi(u32 pair) {
    return __uint_as_float(pair & 0xFFFF0000u);
}

TESSERA_FN float pbf16_silu(float v) {
    return v / (1.0f + expf(-v));
}

TESSERA_FN float pbf16_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

template <bool X_BF16>
TESSERA_FN void pbf16_load_x8(const u8* __restrict__ x, u64 off, float xv[8]) {
    if constexpr (X_BF16) {
        uint4 raw = *reinterpret_cast<const uint4*>(x + off * 2u);
        xv[0] = pbf16_lo(raw.x);
        xv[1] = pbf16_hi(raw.x);
        xv[2] = pbf16_lo(raw.y);
        xv[3] = pbf16_hi(raw.y);
        xv[4] = pbf16_lo(raw.z);
        xv[5] = pbf16_hi(raw.z);
        xv[6] = pbf16_lo(raw.w);
        xv[7] = pbf16_hi(raw.w);
    } else {
        float4 f0 = *reinterpret_cast<const float4*>(x + off * 4u);
        float4 f1 = *reinterpret_cast<const float4*>(x + (off + 4u) * 4u);
        xv[0] = f0.x;
        xv[1] = f0.y;
        xv[2] = f0.z;
        xv[3] = f0.w;
        xv[4] = f1.x;
        xv[5] = f1.y;
        xv[6] = f1.z;
        xv[7] = f1.w;
    }
}

TESSERA_FN void pbf16_fma8(float& a0, float& a1, const float xv[8], uint4 wv) {
    a0 = fmaf(xv[0], pbf16_lo(wv.x), a0);
    a1 = fmaf(xv[1], pbf16_hi(wv.x), a1);
    a0 = fmaf(xv[2], pbf16_lo(wv.y), a0);
    a1 = fmaf(xv[3], pbf16_hi(wv.y), a1);
    a0 = fmaf(xv[4], pbf16_lo(wv.z), a0);
    a1 = fmaf(xv[5], pbf16_hi(wv.z), a1);
    a0 = fmaf(xv[6], pbf16_lo(wv.w), a0);
    a1 = fmaf(xv[7], pbf16_hi(wv.w), a1);
}

TESSERA_FN float pbf16_e8m0(u32 eb) {
    return __uint_as_float(eb == 0u ? 0x00400000u : (eb == 0xFFu ? 0x7fc00000u : (eb << 23u)));
}

TESSERA_FN u64 pbf16_evict_pol() {
    u64 pol = 0ull;
#if PBF16_DEC_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

TESSERA_FN uint4 pbf16_ld4(const u8* ptr, u64 pol) {
#if PBF16_DEC_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 out;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr), "l"(pol));
    return out;
#else
    (void)pol;
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

TESSERA_FN uint2 pbf16_sm_u64(const u32* sm, u32 idx, u32 sh) {
    u32 a = sm[idx];
    u32 b = sm[idx + 1u];
    if (sh == 0u) return make_uint2(a, b);
    u32 c = sm[idx + 2u];
    return make_uint2(__funnelshift_r(a, b, sh), __funnelshift_r(b, c, sh));
}

TESSERA_FN void pbf16_mx8_step(float& a0, float& a1, const float xv[8],
                               const u8* __restrict__ ptr, u32 n_bytes, u32 lane, bool active,
                               u32* sm, u64 pol) {
    u64 addr = reinterpret_cast<u64>(ptr);
    u64 aligned = addr & ~15ull;
    u32 rem = static_cast<u32>(addr - aligned);
    u32 chunks = (rem + n_bytes + 15u) >> 4u;
    if (lane < chunks) {
        *reinterpret_cast<uint4*>(sm + (lane << 2u)) =
            pbf16_ld4(reinterpret_cast<const u8*>(aligned) + u64(lane) * 16ull, pol);
    }
    __syncwarp();
    if (active) {
        const u8* sm_u8 = reinterpret_cast<const u8*>(sm);
        u32 b_off = rem + (lane >> 2u) * 33u;
        float sc = pbf16_e8m0(sm_u8[b_off]);
        u32 q_off = b_off + 1u + ((lane & 3u) << 3u);
        uint2 qw = pbf16_sm_u64(sm, q_off >> 2u, (q_off & 3u) << 3u);
        float2 w0 = mma::e4m3x2_to_f32x2(qw.x);
        float2 w1 = mma::e4m3x2_to_f32x2(qw.x >> 16u);
        float2 w2 = mma::e4m3x2_to_f32x2(qw.y);
        float2 w3 = mma::e4m3x2_to_f32x2(qw.y >> 16u);
        float d0 = fmaf(xv[0], w0.x, fmaf(xv[2], w1.x, fmaf(xv[4], w2.x, xv[6] * w3.x)));
        float d1 = fmaf(xv[1], w0.y, fmaf(xv[3], w1.y, fmaf(xv[5], w2.y, xv[7] * w3.y)));
        a0 = fmaf(d0, sc, a0);
        a1 = fmaf(d1, sc, a1);
    }
    __syncwarp();
}

template <bool Y_BF16>
TESSERA_FN void pbf16_store_y(u8* __restrict__ out, u64 off, float v) {
    if constexpr (Y_BF16) {
        *reinterpret_cast<u16*>(out + off * 2u) = prim::to_bf16(v);
    } else {
        *reinterpret_cast<float*>(out + off * 4u) = v;
    }
}

template <bool X_BF16, bool W_MXFP8, bool FUSED, u32 RN>
TESSERA_FN void pbf16_accum_k(const u8* __restrict__ x, u64 x_row, const u8* __restrict__ w0,
                              const u8* __restrict__ w1, u64 base_row, u32 c0, u32 n, u32 k,
                              u32 lane, u32* sm_w, float g0[RN], float g1[RN], float u0[RN],
                              float u1[RN]) {
#pragma unroll
    for (u32 r = 0u; r < RN; r++) {
        g0[r] = 0.0f;
        g1[r] = 0.0f;
        if constexpr (FUSED) {
            u0[r] = 0.0f;
            u1[r] = 0.0f;
        }
    }
    if constexpr (W_MXFP8) {
        u64 pol = pbf16_evict_pol();
        u64 row_bytes = u64(k >> 5u) * 33ull;
        for (u32 i0 = 0u; i0 < k; i0 += 256u) {
            u32 i = i0 + (lane << 3u);
            bool active = i < k;
            float xv[8];
            if (active) pbf16_load_x8<X_BF16>(x, x_row + i, xv);
            u32 n_elems = (k - i0 < 256u) ? (k - i0) : 256u;
            u32 n_bytes = (n_elems >> 5u) * 33u;
            u64 blk_off = u64(i0 >> 5u) * 33ull;
#pragma unroll
            for (u32 r = 0u; r < RN; r++) {
                if (c0 + r < n) {
                    u64 w_off = (base_row + r) * row_bytes + blk_off;
                    pbf16_mx8_step(g0[r], g1[r], xv, w0 + w_off, n_bytes, lane, active, sm_w, pol);
                    if constexpr (FUSED) {
                        pbf16_mx8_step(u0[r], u1[r], xv, w1 + w_off, n_bytes, lane, active, sm_w,
                                       pol);
                    }
                }
            }
        }
    } else {
        (void)sm_w;
        u64 row_bytes = u64(k) * 2ull;
        for (u32 i = lane << 3u; i < k; i += 256u) {
            float xv[8];
            pbf16_load_x8<X_BF16>(x, x_row + i, xv);
            u64 blk_off = u64(i) * 2ull;
#pragma unroll
            for (u32 r = 0u; r < RN; r++) {
                if (c0 + r < n) {
                    u64 w_off = (base_row + r) * row_bytes + blk_off;
                    uint4 wg = *reinterpret_cast<const uint4*>(w0 + w_off);
                    pbf16_fma8(g0[r], g1[r], xv, wg);
                    if constexpr (FUSED) {
                        uint4 wu = *reinterpret_cast<const uint4*>(w1 + w_off);
                        pbf16_fma8(u0[r], u1[r], xv, wu);
                    }
                }
            }
        }
    }
}

template <bool X_BF16, bool Y_BF16, bool W_MXFP8, bool FUSED, u32 RN>
TESSERA_FN void pbf16_dec_run(const u8* __restrict__ x, const u8* __restrict__ w0,
                              const u8* __restrict__ w1, const u32* __restrict__ ids,
                              u8* __restrict__ out, u32 n, u32 k, u32 count, u32 stride,
                              u32 offset, u32 repeat, u32 first) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
#if PBF16_DEC_W_MXFP8
    __shared__ alignas(16) u32 sm_buf[PBF16_DEC_WARPS][72];
    u32* sm_w = sm_buf[warp];
#else
    u32* sm_w = nullptr;
#endif
    u32 c0 = (blockIdx.x * PBF16_DEC_WARPS + warp) * RN;
    if (c0 >= n) return;
    u32 row = blockIdx.y;
    u32 raw = ids[row];
    if (raw < first || (raw - first) >= count) {
        if (lane == 0u) {
#pragma unroll
            for (u32 r = 0u; r < RN; r++) {
                u32 col = c0 + r;
                if (col < n) pbf16_store_y<Y_BF16>(out, u64(row) * n + col, 0.0f);
            }
        }
        return;
    }
    u32 id = raw - first;
    u64 base_row = u64(id) * u64(stride) + u64(offset) + u64(c0);
    u64 x_row = u64(repeat == 1u ? row : (row / repeat)) * u64(k);
    float g0[RN], g1[RN], u0[RN], u1[RN];
    pbf16_accum_k<X_BF16, W_MXFP8, FUSED, RN>(x, x_row, w0, w1, base_row, c0, n, k, lane, sm_w, g0,
                                              g1, u0, u1);
#pragma unroll
    for (u32 r = 0u; r < RN; r++) {
        u32 col = c0 + r;
        if (col < n) {
            float gs = pbf16_warp_sum(g0[r] + g1[r]);
            if constexpr (FUSED) {
                float us = pbf16_warp_sum(u0[r] + u1[r]);
                if (lane == 0u) {
                    pbf16_store_y<Y_BF16>(out, u64(row) * n + col, pbf16_silu(gs) * us);
                }
            } else {
                if (lane == 0u) {
                    pbf16_store_y<Y_BF16>(out, u64(row) * n + col, gs);
                }
            }
        }
    }
}

template <bool X_BF16, bool Y_BF16, bool G_BF16, bool W_MXFP8, u32 RN>
TESSERA_FN void pbf16_mix_run(const u8* __restrict__ x, const u8* __restrict__ w,
                              const u32* __restrict__ ids, const u8* __restrict__ gates,
                              u8* __restrict__ out, u32 n, u32 k, u32 count, u32 stride,
                              u32 offset, u32 topk, u32 first) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
#if PBF16_DEC_W_MXFP8
    __shared__ alignas(16) u32 sm_buf[PBF16_DEC_WARPS][72];
    u32* sm_w = sm_buf[warp];
#else
    u32* sm_w = nullptr;
#endif
    u32 c0 = (blockIdx.x * PBF16_DEC_WARPS + warp) * RN;
    if (c0 >= n) return;
    u32 tok = blockIdx.y;
    float sum[RN];
#pragma unroll
    for (u32 r = 0u; r < RN; r++) sum[r] = 0.0f;
    for (u32 s = 0u; s < topk; s++) {
        u32 row = tok * topk + s;
        u32 raw = ids[row];
        if (raw < first || (raw - first) >= count) continue;
        float gate = G_BF16 ? prim::from_bf16(reinterpret_cast<const u16*>(gates)[row])
                            : reinterpret_cast<const float*>(gates)[row];
        u32 id = raw - first;
        u64 base_row = u64(id) * u64(stride) + u64(offset) + u64(c0);
        float a0[RN], a1[RN];
        pbf16_accum_k<X_BF16, W_MXFP8, false, RN>(x, u64(row) * u64(k), w, nullptr, base_row, c0, n,
                                                  k, lane, sm_w, a0, a1, a0, a1);
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            if (c0 + r < n) sum[r] = fmaf(gate, a0[r] + a1[r], sum[r]);
        }
    }
#pragma unroll
    for (u32 r = 0u; r < RN; r++) {
        u32 col = c0 + r;
        if (col < n) {
            float total = pbf16_warp_sum(sum[r]);
            if (lane == 0u) pbf16_store_y<Y_BF16>(out, u64(tok) * n + col, total);
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(PBF16_DEC_THREADS, PBF16_DEC_MIN_BLK) void
cuda_picked_bf16_dec(const u8* __restrict__ x, const u8* __restrict__ w,
                     const u32* __restrict__ ids, u8* __restrict__ out, u32 n, u32 k, u32 count,
                     u32 stride, u32 offset, u32 repeat, u32 first) {
    pbf16_dec_run<PBF16_DEC_X_BF16 != 0, PBF16_DEC_Y_BF16 != 0, PBF16_DEC_W_MXFP8 != 0, false,
                  PBF16_DEC_RN>(x, w, nullptr, ids, out, n, k, count, stride, offset, repeat,
                                first);
}

extern "C" __global__ __launch_bounds__(PBF16_DEC_THREADS, PBF16_DEC_MIN_BLK) void
cuda_picked_bf16_gu(const u8* __restrict__ x, const u8* __restrict__ wg,
                    const u8* __restrict__ wu, const u32* __restrict__ ids, u8* __restrict__ out,
                    u32 n, u32 k, u32 count, u32 stride, u32 offset, u32 repeat, u32 first) {
    pbf16_dec_run<PBF16_DEC_X_BF16 != 0, PBF16_DEC_Y_BF16 != 0, PBF16_DEC_W_MXFP8 != 0, true,
                  PBF16_DEC_RN>(x, wg, wu, ids, out, n, k, count, stride, offset, repeat, first);
}

extern "C" __global__ __launch_bounds__(PBF16_DEC_THREADS, PBF16_DEC_MIN_BLK) void
cuda_picked_bf16_mix(const u8* __restrict__ x, const u8* __restrict__ w,
                     const u32* __restrict__ ids, const u8* __restrict__ gates,
                     u8* __restrict__ out, u32 n, u32 k, u32 count, u32 stride, u32 offset,
                     u32 topk, u32 first) {
    pbf16_mix_run<PBF16_DEC_X_BF16 != 0, PBF16_DEC_Y_BF16 != 0, PBF16_DEC_G_BF16 != 0,
                  PBF16_DEC_W_MXFP8 != 0, PBF16_DEC_RN>(x, w, ids, gates, out, n, k, count, stride,
                                                        offset, topk, first);
}

#endif
