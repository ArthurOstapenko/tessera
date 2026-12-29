#include <tessera/1/core>
#include <tessera/1/mma>
#include "common.cuh"

#ifndef MM_F32_NARROW_W8_BLK
#define MM_F32_NARROW_W8_BLK 4
#endif

#if defined(TESSERA_CUDA)

constexpr u32 MM_F32_W8_THREADS = 256u;

static __device__ __forceinline__ float fg_nw_dot4(float a, const float* wp, float4 x) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(wp));
    float w0, w1, w2, w3;
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(w0), "=f"(w1), "=f"(w2), "=f"(w3) : "r"(addr));
    return fmaf(w0, x.x, fmaf(w1, x.y, fmaf(w2, x.z, fmaf(w3, x.w, a))));
}

// Eight-row warp-per-row narrow F32 matmul with staged weights.
extern "C" __global__ __launch_bounds__(MM_F32_W8_THREADS, MM_F32_NARROW_W8_BLK) void tessera_mm_f32_w8(
    const mma::x_t* x, const float* w, const mma::o_t* other, mma::y_t* out, u32 m, u32 n, u32 k, u32 mode) {
    __shared__ alignas(16) float sm_w[2][8][256];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 row0 = (blockIdx.x << 3u) + warp;
    bool row_ok = row0 < m;
    const mma::x_t* xr = x + u64(row0) * k;
    u32 steps = (k + 255u) >> 8u;
    float my_v = 0.0f;
#pragma unroll 1
    for (u32 c0 = 0u; c0 < n; c0 += 8u) {
        if (c0 > 0u) prim::block_sync();
        bool jok = c0 + warp < n;
        const float* wr = w + u64(c0 + warp) * k;
        auto issue = [&](u32 st, u32 k0) {
            u32 ka = k0 + (lane << 2u), kb = ka + 128u;
            float* ws = &sm_w[st][warp][lane << 2u];
            matmul::cp16(ws, wr + ka, jok && ka < k);
            matmul::cp16(ws + 128u, wr + kb, jok && kb < k);
            matmul::cp_commit();
        };
        issue(0u, 0u);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f, ss = 0.f;
#pragma unroll 1
        for (u32 s = 0u; s < steps; s++) {
            u32 st = s & 1u, k0 = s << 8u;
            bool more = s + 1u < steps;
            if (more) { issue(st ^ 1u, k0 + 256u); matmul::cp_wait1(); } else matmul::cp_wait0();
            prim::block_sync();
#pragma unroll 1
            for (u32 hf = 0u; hf < 2u; hf++) {
                float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
                u32 xk = k0 + (hf << 7u) + (lane << 2u);
                if (row_ok && xk < k) {
#if defined(X_BF16)
                    u32 lo, hi;
                    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                                 : "=r"(lo), "=r"(hi) : "l"(xr + xk));
                    xv = make_float4(__uint_as_float(lo << 16u), __uint_as_float(lo & 0xFFFF0000u),
                                     __uint_as_float(hi << 16u), __uint_as_float(hi & 0xFFFF0000u));
#else
                    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                                 : "=f"(xv.x), "=f"(xv.y), "=f"(xv.z), "=f"(xv.w) : "l"(xr + xk));
#endif
                }
                u32 off = (lane << 2u) + (hf << 7u);
#ifdef RMS_EPS_BITS
                if (c0 == 0u) ss = fg_ss4(ss, xv);
#endif
                a0 = fg_nw_dot4(a0, &sm_w[st][0][off], xv);
                a1 = fg_nw_dot4(a1, &sm_w[st][1][off], xv);
                asm volatile("" : "+r"(off) : "f"(a0), "f"(a1));
                a2 = fg_nw_dot4(a2, &sm_w[st][2][off], xv);
                a3 = fg_nw_dot4(a3, &sm_w[st][3][off], xv);
                asm volatile("" : "+r"(off) : "f"(a2), "f"(a3));
                a4 = fg_nw_dot4(a4, &sm_w[st][4][off], xv);
                a5 = fg_nw_dot4(a5, &sm_w[st][5][off], xv);
                asm volatile("" : "+r"(off) : "f"(a4), "f"(a5));
                a6 = fg_nw_dot4(a6, &sm_w[st][6][off], xv);
                a7 = fg_nw_dot4(a7, &sm_w[st][7][off], xv);
            }
            if (more) prim::block_sync();
        }
#ifdef RMS_EPS_BITS
        if (c0 == 0u) {
            float iv = rsqrtf(matmul::warp_sum(ss) / float(k) + __uint_as_float(u32(RMS_EPS_BITS)));
            if (lane == 31u) my_v = iv;
        }
#else
        (void)ss;
#endif
        auto pick = [&](u32 j, float a) { if (c0 + j < n) { float v = matmul::warp_sum(a); if (lane == c0 + j) my_v = v; } };
        pick(0u, a0); pick(1u, a1); pick(2u, a2); pick(3u, a3);
        pick(4u, a4); pick(5u, a5); pick(6u, a6); pick(7u, a7);
    }
#ifdef RMS_EPS_BITS
    float inv = __shfl_sync(0xFFFFFFFFu, my_v, 31);
#endif
    u32 row = (blockIdx.x << 3u) + warp;
    if (row < m && lane < n) {
#ifdef RMS_EPS_BITS
        my_v *= inv;
#endif
        u64 idx = u64(row) * n + lane;
        mma::store_y(out, idx, matmul::epilogue<false>(my_v, other, idx, lane, mode));
    }
}

#endif
