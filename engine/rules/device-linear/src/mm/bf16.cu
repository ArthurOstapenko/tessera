#include <tessera/1/core>
#include <tessera/1/mma>
#include "common.cuh"

#if defined(TESSERA_CUDA)

#ifndef MM_BF64_BLK
#define MM_BF64_BLK 3
#endif
#ifndef MM_BF64_SK_BLK
#define MM_BF64_SK_BLK 3
#endif
#ifndef MM_BF128_BLK
#define MM_BF128_BLK 2
#endif

static __device__ __forceinline__ void bf_ldm4(u32 (&r)[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
#else
    (void)smem_ptr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

static __device__ __forceinline__ u32 bf_swiz_col(u32 row, u32 c8) {
    return (c8 ^ (row & 7u)) << 2u;
}

#if !defined(X_BF16)
static __device__ __forceinline__ uint4 bf_pack_x8(float4 v0, float4 v1) {
    return make_uint4(
        mma::f32x2_to_bf16x2(v0.x, v0.y), mma::f32x2_to_bf16x2(v0.z, v0.w),
        mma::f32x2_to_bf16x2(v1.x, v1.y), mma::f32x2_to_bf16x2(v1.z, v1.w));
}
#endif

template <bool SPLIT>
static __device__ __forceinline__ void bf_store_vec4(float4 v, const mma::o_t* other,
                                                     const u8* bias_p, mma::y_t* out, u64 off,
                                                     u32 col, u32 n, u32 mode, bool vec4) {
    if (vec4 && col + 3u < n) {
        if (!SPLIT && mode != 0u) {
            v.x = matmul::epilogue(v.x, other, off, col, mode, bias_p);
            v.y = matmul::epilogue(v.y, other, off + 1u, col + 1u, mode, bias_p);
            v.z = matmul::epilogue(v.z, other, off + 2u, col + 2u, mode, bias_p);
            v.w = matmul::epilogue(v.w, other, off + 3u, col + 3u, mode, bias_p);
        }
        mma::store_y4(out + off, v);
    } else {
        float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            if (col + j < n) {
                mma::store_y(
                    out, off + j,
                    SPLIT ? vals[j] : matmul::epilogue(vals[j], other, off + j, col + j, mode, bias_p));
            }
        }
    }
}

template <u32 BN>
union alignas(16) bf_smem {
    struct {
        u32 sw[2][BN][32];
        u32 sx[2][64][32];
    } k;
    float out[64][BN + 4u];
};

template <u32 BN, bool SPLIT>
static __device__ __forceinline__ void fg_bf16_tile(const mma::x_t* x, const u16* w,
                                                    const mma::o_t* other, const u8* bias_p,
                                                    mma::y_t* out, u32 m, u32 n, u32 k,
                                                    u32 mode, u32 ks, bf_smem<BN>& sm) {
    constexpr u32 NI = BN >> 6u;
    constexpr u32 N_SHIFT = (BN == 128u) ? 7u : 6u;
    constexpr u32 W_NSHIFT = (BN == 128u) ? 5u : 4u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = warp >> 2u, wn = warp & 3u, nb = (n + BN - 1u) >> N_SHIFT, mb = (m + 63u) >> 6u;
    u32 ob_in = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    if (ob_in >= nb || p >= ks || blockIdx.y >= mb) return;
    u32 bx = ob_in, by = blockIdx.y;
    if constexpr (!SPLIT) matmul::swizzle(nb, mb, ob_in, blockIdx.y, bx, by);
    u32 n0 = bx << N_SHIFT, r0 = by << 6u, n_base = wn << W_NSHIFT, m_base = wm << 5u;
    u32 steps = (k + 63u) >> 6u, st_per = SPLIT ? ((steps + ks - 1u) / ks) : steps;
    u32 s0 = SPLIT ? (p * st_per) : 0u, s1 = SPLIT ? min(steps, s0 + st_per) : steps;
    u32 tr = tid >> 3u, tc = tid & 7u, tsw = bf_swiz_col(tr, tc);
    u32 la_row = lane & 15u, la_half = lane >> 4u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    bool w_ok0 = (n0 + tr < n), w_ok1 = (n0 + tr + 32u < n);
    bool w_ok2 = (BN == 128u) && (n0 + tr + 64u < n);
    bool w_ok3 = (BN == 128u) && (n0 + tr + 96u < n);
    bool x_ok0 = (r0 + tr < m), x_ok1 = (r0 + tr + 32u < m);
    float acc[NI][4][4];
#pragma unroll
    for (u32 ni = 0u; ni < NI; ni++)
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++)
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.0f;

    u64 w_pol = matmul::evict_pol();
    auto issue_w = [&](u32 st, u32 s_idx) {
        u32 kk = (s_idx << 6u) + (tc << 3u);
        bool k_ok = kk < k;
        matmul::cp16_evict(&sm.k.sw[st][tr][tsw], w + u64(n0 + tr) * k + kk, w_ok0 && k_ok, w_pol);
        matmul::cp16_evict(&sm.k.sw[st][tr + 32u][tsw], w + u64(n0 + tr + 32u) * k + kk, w_ok1 && k_ok,
                           w_pol);
        if constexpr (BN == 128u) {
            matmul::cp16_evict(&sm.k.sw[st][tr + 64u][tsw], w + u64(n0 + tr + 64u) * k + kk,
                               w_ok2 && k_ok, w_pol);
            matmul::cp16_evict(&sm.k.sw[st][tr + 96u][tsw], w + u64(n0 + tr + 96u) * k + kk,
                               w_ok3 && k_ok, w_pol);
        }
    };
    if (s0 < s1) {
        issue_w(0u, s0);
        u32 kk = (s0 << 6u) + (tc << 3u);
        bool k_ok = kk < k;
#if defined(X_BF16)
        matmul::cp16(&sm.k.sx[0][tr][tsw], x + u64(r0 + tr) * k + kk, x_ok0 && k_ok);
        matmul::cp16(&sm.k.sx[0][tr + 32u][tsw], x + u64(r0 + tr + 32u) * k + kk, x_ok1 && k_ok);
        matmul::cp_commit();
#else
        matmul::cp_commit();
        for (u32 h = 0u; h < 2u; h++) {
            u32 rr = tr + (h << 5u);
            if ((h == 0u ? x_ok0 : x_ok1) && k_ok) {
                const float* xp = x + u64(r0 + rr) * k + kk;
                *reinterpret_cast<uint4*>(&sm.k.sx[0][rr][tsw]) =
                    bf_pack_x8(*reinterpret_cast<const float4*>(xp),
                               *reinterpret_cast<const float4*>(xp + 4u));
            } else {
                *reinterpret_cast<uint4*>(&sm.k.sx[0][rr][tsw]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#endif
    }
    for (u32 s = s0; s < s1; s++) {
        u32 st = (s - s0) & 1u, nxt = st ^ 1u;
        bool has_nxt = (s + 1u < s1);
        if (has_nxt) {
            issue_w(nxt, s + 1u);
#if defined(X_BF16)
            u32 kk = ((s + 1u) << 6u) + (tc << 3u);
            bool k_ok = kk < k;
            matmul::cp16(&sm.k.sx[nxt][tr][tsw], x + u64(r0 + tr) * k + kk, x_ok0 && k_ok);
            matmul::cp16(&sm.k.sx[nxt][tr + 32u][tsw], x + u64(r0 + tr + 32u) * k + kk, x_ok1 && k_ok);
#endif
            matmul::cp_commit();
            matmul::cp_wait1();
        } else {
            matmul::cp_wait0();
        }
        prim::block_sync();
#if !defined(X_BF16)
        float4 xv00 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), xv01 = xv00, xv10 = xv00, xv11 = xv00;
        u32 kn = ((s + 1u) << 6u) + (tc << 3u);
        bool kn_ok = has_nxt && (kn < k);
        if (kn_ok && x_ok0) {
            const float* xp = x + u64(r0 + tr) * k + kn;
            xv00 = *reinterpret_cast<const float4*>(xp);
            xv01 = *reinterpret_cast<const float4*>(xp + 4u);
        }
        if (kn_ok && x_ok1) {
            const float* xp = x + u64(r0 + tr + 32u) * k + kn;
            xv10 = *reinterpret_cast<const float4*>(xp);
            xv11 = *reinterpret_cast<const float4*>(xp + 4u);
        }
#endif
#pragma unroll
        for (u32 ks_i = 0u; ks_i < 4u; ks_i++) {
            u32 b[4][2];
#pragma unroll
            for (u32 q = 0u; q < 2u; q++) {
                u32 br = m_base + (q << 4u) + lb_row, tmp[4];
                bf_ldm4(tmp, &sm.k.sx[st][br][bf_swiz_col(br, (ks_i << 1u) | lb_half)]);
                b[q << 1u][0] = tmp[0]; b[q << 1u][1] = tmp[1];
                b[(q << 1u) + 1u][0] = tmp[2]; b[(q << 1u) + 1u][1] = tmp[3];
            }
#pragma unroll
            for (u32 ni = 0u; ni < NI; ni++) {
                u32 ar = n_base + (ni << 4u) + la_row, a[4];
                bf_ldm4(a, &sm.k.sw[st][ar][bf_swiz_col(ar, (ks_i << 1u) | la_half)]);
#pragma unroll
                for (u32 mi = 0u; mi < 4u; mi++) dl_mma_bf16(acc[ni][mi], a, b[mi]);
            }
        }
#if !defined(X_BF16)
        if (has_nxt) {
            *reinterpret_cast<uint4*>(&sm.k.sx[nxt][tr][tsw]) =
                (kn_ok && x_ok0) ? bf_pack_x8(xv00, xv01) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.k.sx[nxt][tr + 32u][tsw]) =
                (kn_ok && x_ok1) ? bf_pack_x8(xv10, xv11) : make_uint4(0u, 0u, 0u, 0u);
        }
#endif
        if (has_nxt) prim::block_sync();
    }

    prim::block_sync();
#pragma unroll
    for (u32 ni = 0u; ni < NI; ni++) {
        u32 lc0 = n_base + (ni << 4u) + g, lc1 = lc0 + 8u;
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            u32 lr = m_base + (mi << 3u) + (t << 1u);
            sm.out[lr][lc0] = acc[ni][mi][0];
            sm.out[lr][lc1] = acc[ni][mi][2];
            sm.out[lr + 1u][lc0] = acc[ni][mi][1];
            sm.out[lr + 1u][lc1] = acc[ni][mi][3];
        }
    }
    prim::block_sync();
    constexpr u32 S_SHIFT = (BN == 128u) ? 5u : 4u;
    constexpr u32 S_MASK = (1u << S_SHIFT) - 1u;
    constexpr u32 S_STRIDE = 256u >> S_SHIFT;
    u32 sr = tid >> S_SHIFT, sc4 = (tid & S_MASK) << 2u, col = n0 + sc4;
    bool vec4 = (n & 3u) == 0u;
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += S_STRIDE) {
        u32 row = r0 + sr + dr;
        if (row < m && col < n) {
            float4 v = *reinterpret_cast<const float4*>(&sm.out[sr + dr][sc4]);
            u64 off = u64(SPLIT ? (p * m + row) : row) * n + col;
            bf_store_vec4<SPLIT>(v, other, bias_p, out, off, col, n, mode, vec4);
        }
    }
}

// Pipelined native BF16 Tensor-Core matmul, 64x128 per block.
extern "C" __global__ __launch_bounds__(256, MM_BF128_BLK) void tessera_mm_bf128(
    const mma::x_t* x, const u16* w, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 mode) {
    __shared__ bf_smem<128u> sm;
    fg_bf16_tile<128u, false>(x, w, other, bias_p, out, m, n, k, mode, 1u, sm);
}

// Pipelined native BF16 Tensor-Core matmul, 64x64 per block.
extern "C" __global__ __launch_bounds__(256, MM_BF64_BLK) void tessera_mm_bf64(
    const mma::x_t* x, const u16* w, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 mode) {
    __shared__ bf_smem<64u> sm;
    fg_bf16_tile<64u, false>(x, w, other, bias_p, out, m, n, k, mode, 1u, sm);
}

// Split-K pipelined native BF16 Tensor-Core matmul, 64x64 per block.
extern "C" __global__ __launch_bounds__(256, MM_BF64_SK_BLK) void tessera_mm_bf64_sk(
    const mma::x_t* x, const u16* w, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks) {
    __shared__ bf_smem<64u> sm;
    fg_bf16_tile<64u, true>(x, w, other, bias_p, out, m, n, k, mode, ks, sm);
}

#endif
