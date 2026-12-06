// Pipelined 128x128 BF16 Tensor-Core 3x3 near convolution.
#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/mma>
#if defined(TESSERA_CUDA)
using namespace tessera;

union alignas(16) near_smem {
    struct { u32 sw[3][128][16]; u32 sx[3][128][16]; } k;
    float out[64][132];
};

static __device__ __forceinline__ void near_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)d; (void)a; (void)b;
#endif
}

static __device__ __forceinline__ void near_ldm4(u32 (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<u32>(__cvta_generic_to_shared(p))));
#else
    (void)p; r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

static __device__ __forceinline__ u32 near_swiz(u32 r, u32 c) { return (c ^ ((r >> 1u) & 3u)) << 2u; }

static __device__ __forceinline__ void near_mma_stage(
    const u32 (*sx)[16], const u32 (*sw)[16], u32 mb, u32 nb, u32 lane, float acc[4][4][4]) {
    u32 lar = lane & 15u, lah = lane >> 4u, lbr = (lah << 3u) | (lane & 7u), lbh = (lane >> 3u) & 1u;
#pragma unroll
    for (u32 k = 0u; k < 2u; k++) {
        u32 b[4][2];
#pragma unroll
        for (u32 q = 0u; q < 2u; q++) {
            u32 br = mb + (q << 4u) + lbr, t[4];
            near_ldm4(t, &sx[br][near_swiz(br, (k << 1u) | lbh)]);
            b[q << 1u][0] = t[0]; b[q << 1u][1] = t[1]; b[(q << 1u) + 1u][0] = t[2]; b[(q << 1u) + 1u][1] = t[3];
        }
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 ar = nb + (ni << 4u) + lar, a[4];
            near_ldm4(a, &sw[ar][near_swiz(ar, (k << 1u) | lah)]);
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) near_mma_bf16(acc[ni][mi], a, b[mi]);
        }
    }
}

#ifndef MM_NEAR_STORE_CS
#define MM_NEAR_STORE_CS 1
#endif
static __device__ __forceinline__ void near_drain(
    const float (&sm)[64][132], const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 br, u32 n0, u32 m, u32 n, u32 mode, u32 tid) {
    u32 sr = tid >> 5u, sc4 = (tid & 31u) << 2u, col = n0 + sc4;
    bool vec4 = (n & 3u) == 0u;
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += 8u) {
        u32 row = br + sr + dr;
        if (row >= m || col >= n) continue;
        float4 v = *reinterpret_cast<const float4*>(&sm[sr + dr][sc4]);
        float vals[4] = {v.x, v.y, v.z, v.w};
        u64 off = u64(row) * n + col;
        if (vec4 && col + 3u < n) {
            if (mode != 0u) {
                u32 code = epi::code(mode);
                float b[4] = {0, 0, 0, 0};
                if (code == EPI_BIAS_ADD) matmul::load_b4(bias_p, col, epi::bias_bf16(mode), b);
                else if (epi::per_col(code)) mma::load_o4(other + col, b);
                matmul::apply_epi4(other, off, b, vals, mode);
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && MM_NEAR_STORE_CS
#if defined(Y_BF16)
            u32 lo = mma::f32x2_to_bf16x2(vals[0], vals[1]), hi = mma::f32x2_to_bf16x2(vals[2], vals[3]);
            asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(out + off), "r"(lo), "r"(hi));
#else
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(out + off), "f"(vals[0]), "f"(vals[1]), "f"(vals[2]), "f"(vals[3]));
#endif
#else
            mma::store_y4(out + off, make_float4(vals[0], vals[1], vals[2], vals[3]));
#endif
        } else {
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                if (col + j < n) mma::store_y(out, off + j, matmul::epilogue(vals[j], other, off + j, col + j, mode, bias_p));
            }
        }
    }
}

#define MM_NEAR_THREADS 256
#ifndef MM_NEAR_BLK
#define MM_NEAR_BLK 2
#endif
#ifndef MM_NEAR_SWIZZLE
#define MM_NEAR_SWIZZLE 8u
#endif
// 3-stage pipelined BF16 Tensor-Core 3x3 conv, 128x128 per block.
extern "C" __global__ __launch_bounds__(MM_NEAR_THREADS, MM_NEAR_BLK) void tessera_mm_bf128x128_near(
    const u16* x, const u16* w, const u32* ids, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 pixels, u32 cin, u32 mode) {
    __shared__ near_smem sm;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, wm = warp >> 1u;
    u32 nb = (n + 127u) >> 7u, mb = (m + 127u) >> 7u;
    if (blockIdx.x >= nb || blockIdx.y >= mb) return;
    u32 bx = blockIdx.x, by = blockIdx.y;
    matmul::swizzle(nb, mb, blockIdx.x, blockIdx.y, bx, by, u32(MM_NEAR_SWIZZLE));
    u32 n0 = bx << 7u, r0 = by << 7u, m_base = wm << 5u, n_base = (warp & 1u) << 6u;
    u32 steps = (k + 31u) >> 5u, c_steps = cin >> 5u, tr = tid >> 2u, tc = tid & 3u, tsw = near_swiz(tr, tc);
    u32 okm = u32(n0 + tr < n) | (u32(n0 + tr + 64u < n) << 1u) | (u32(r0 + tr < m) << 2u) | (u32(r0 + tr + 64u < m) << 3u);
    u32 row0 = r0 + tr, row1 = r0 + tr + 64u, p0 = row0 % pixels, p1 = row1 % pixels, b0 = row0 - p0, b1 = row1 - p1;
    const u32 *id0_p = ids + u64(p0) * 9u, *id1_p = ids + u64(p1) * 9u;
    const u16* wp0 = w + u64(n0 + tr) * k + (tc << 3u);
    float acc[4][4][4] = {};
    u64 wp = matmul::evict_pol();
    auto issue = [&](u32 st, u32 si) {
        u32 off = si << 5u;
        bool kok = off + (tc << 3u) < k;
        const u16* wpi = wp0 + off;
        matmul::cp16_evict(&sm.k.sw[st][tr][tsw], wpi, (okm & 1u) && kok, wp);
        matmul::cp16_evict(&sm.k.sw[st][tr + 64u][tsw], wpi + (u64(k) << 6u), (okm & 2u) && kok, wp);
        u32 tap = si / c_steps, coff = ((si - tap * c_steps) << 5u) + (tc << 3u);
        u32 id0 = (okm & 4u) ? id0_p[tap] : pixels, id1 = (okm & 8u) ? id1_p[tap] : pixels;
        matmul::cp16(&sm.k.sx[st][tr][tsw], x + u64(b0 + id0) * cin + coff, id0 < pixels);
        matmul::cp16(&sm.k.sx[st][tr + 64u][tsw], x + u64(b1 + id1) * cin + coff, id1 < pixels);
        matmul::cp_commit();
    };
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) { if (p < steps) issue(p, p); else matmul::cp_commit(); }
    auto step_s = [&](u32 st, u32 ns, u32 s) {
        matmul::cp_wait1(); prim::block_sync();
        if (s + 2u < steps) issue(ns, s + 2u); else matmul::cp_commit();
        near_mma_stage(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc);
    };
    u32 s = 0u;
#pragma unroll 1
    for (; s + 2u < steps; s += 3u) { step_s(0u, 2u, s); step_s(1u, 0u, s + 1u); step_s(2u, 1u, s + 2u); }
    if (s < steps) { step_s(0u, 2u, s); s++; }
    if (s < steps) step_s(1u, 0u, s);
    matmul::cp_wait0();
    u32 g = lane >> 2u, t = lane & 3u;
#pragma unroll 1
    for (u32 pass = 0u; pass < 2u; pass++) {
        prim::block_sync();
        if ((wm >> 1u) == pass) {
            u32 ro = (wm & 1u) << 5u;
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 c0 = n_base + (ni << 4u) + g, c1 = c0 + 8u;
#pragma unroll
                for (u32 mi = 0u; mi < 4u; mi++) {
                    u32 r = ro + (mi << 3u) + (t << 1u);
                    sm.out[r][c0] = acc[ni][mi][0]; sm.out[r][c1] = acc[ni][mi][2];
                    sm.out[r + 1u][c0] = acc[ni][mi][1]; sm.out[r + 1u][c1] = acc[ni][mi][3];
                }
            }
        }
        prim::block_sync();
        near_drain(sm.out, other, bias_p, out, r0 + (pass << 6u), n0, m, n, mode, tid);
    }
}
#endif
