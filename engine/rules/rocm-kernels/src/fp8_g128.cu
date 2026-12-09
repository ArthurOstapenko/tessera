// Streaming ROCm decode matmul for fp8_g128 weights.
#include <tessera/1/core>

#if defined(TESSERA_HIP)
using namespace tessera;

#ifndef ROCM_FG128_WARPS
#define ROCM_FG128_WARPS 4u
#endif
#ifndef ROCM_FG128_RN
#define ROCM_FG128_RN 4u
#endif
#ifndef ROCM_FG128_NT_MIB
#define ROCM_FG128_NT_MIB 32u
#endif
#define ROCM_FG128_THREADS (ROCM_FG128_WARPS * 32u)
#ifndef ROCM_FG128_WMMA_THREADS
#define ROCM_FG128_WMMA_THREADS 128u
#endif
static constexpr u32 FG128_RN = (ROCM_FG128_RN > 0u) ? ROCM_FG128_RN : 4u;

namespace {

TESSERA_FN float warp_sum_32(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    return v + __shfl_xor(v, 1);
}

TESSERA_FN float4 load_x4(const u8* x, u64 idx, u32 flags) {
    if ((flags & 1u) == 0u) return *reinterpret_cast<const float4*>(x + idx * 4u);
    uint2 r = *reinterpret_cast<const uint2*>(x + idx * 2u);
    return make_float4(prim::from_bf16(u16(r.x)), prim::from_bf16(u16(r.x >> 16u)),
                       prim::from_bf16(u16(r.y)), prim::from_bf16(u16(r.y >> 16u)));
}

TESSERA_FN void store_y(u8* y, u64 idx, float val, u32 flags) {
    if ((flags & 2u) != 0u) *reinterpret_cast<u16*>(y + idx * 2u) = prim::to_bf16(val);
    else *reinterpret_cast<float*>(y + idx * 4u) = val;
}

template <bool NT>
TESSERA_FN uint4 ld_w4(const void* p) {
    if constexpr (NT) {
        typedef u32 u32x4 __attribute__((ext_vector_type(4)));
        u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
    return *reinterpret_cast<const uint4*>(p);
}

TESSERA_FN float4 unpack_lut4(const float lut[256], u32 qw) {
    return make_float4(lut[qw & 0xFFu], lut[(qw >> 8u) & 0xFFu], lut[(qw >> 16u) & 0xFFu],
                       lut[qw >> 24u]);
}

TESSERA_FN float dot4_acc(float acc, float sc, float4 wv, float4 xv) {
    return fmaf(sc, fmaf(wv.w, xv.w, fmaf(wv.z, xv.z, fmaf(wv.y, xv.y, wv.x * xv.x))), acc);
}

// Exact E4M3x2 to F16x2 scaled by 2^-8.
TESSERA_FN u32 e4m3x2_to_f16x2_unscaled(u32 q16) {
    u32 p = __builtin_amdgcn_perm(0u, q16, 0x04010400u);
    return ((p << 8u) & 0x80008000u) | ((p << 7u) & 0x3F803F80u);
}

template <bool NT>
TESSERA_FN void wmma_prefetch_w(const u8* w, u32 c0, u32 warp, u32 lane, u32 n, u32 ng, u32 g0,
                                uint4 rw[4], uint4& rw_tail) {
#pragma unroll
    for (u32 ri = 0u; ri < 4u; ri++) {
        u32 col = c0 + warp * 4u + ri;
        rw[ri] = (col < n) ? ld_w4<NT>(w + (u64(col) * ng + g0) * 132u + u64(lane) * 16u)
                           : make_uint4(0u, 0u, 0u, 0u);
    }
    if (lane < 4u) {
        u32 col = c0 + warp * 4u + lane;
        rw_tail = (col < n) ? ld_w4<NT>(w + (u64(col) * ng + g0) * 132u + 512u)
                            : make_uint4(0u, 0u, 0u, 0u);
    }
}

template <u32 M_TILE, u32 RN>
TESSERA_FN void rocm_fp8_g128_mv_run(const u8* __restrict__ x, const u8* __restrict__ w,
                                     u8* __restrict__ y, u32 m, u32 n, u32 k, u32 flags) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    __shared__ float lut[256];
#pragma unroll
    for (u32 i = tid; i < 256u; i += ROCM_FG128_THREADS) {
        lut[i] = prim::from_e4m3(static_cast<u8>(i));
    }
    prim::lds_barrier();

    u32 c0 = (blockIdx.x * ROCM_FG128_WARPS + warp) * RN;
    if (c0 >= n) return;
    u32 cnt = (n - c0 > RN) ? RN : (n - c0), ng = k >> 7u;
    float acc[RN][M_TILE] = {};

    if constexpr (M_TILE == 1u) {
        alignas(16) __shared__ u32 sm[ROCM_FG128_WARPS][264];
        bool nt = (ROCM_FG128_NT_MIB > 0u) &&
                  (u64(n) * u64(ng) * 132ull >= (u64(ROCM_FG128_NT_MIB) << 20u));
        if (nt && ng >= 8u && (ng & 7u) == 0u && (reinterpret_cast<u64>(w) & 15u) == 0u) {
            u32* wsm = sm[warp];
            uint4* wsm4 = reinterpret_cast<uint4*>(wsm);
            auto fetch_row = [&](u32 r, u32 g0, uint4& v0, uint4& v1, uint4& v2) {
                const u8* cp = w + (u64(c0 + r) * ng + g0) * 132u;
                v0 = ld_w4<true>(cp + u64(lane) * 16u);
                v1 = ld_w4<true>(cp + 512u + u64(lane) * 16u);
                if (lane < 2u) v2 = ld_w4<true>(cp + 1024u + u64(lane) * 16u);
            };
            for (u32 g0 = 0u; g0 < ng; g0 += 8u) {
                uint4 v0, v1, v2;
                fetch_row(0u, g0, v0, v1, v2);
#pragma unroll
                for (u32 r = 0u; r < RN; r++) {
                    if (r >= cnt) break;
                    wsm4[lane] = v0;
                    wsm4[32u + lane] = v1;
                    if (lane < 2u) wsm4[64u + lane] = v2;
                    prim::lds_wait();
                    uint4 n0, n1, n2;
                    if (r + 1u < cnt) fetch_row(r + 1u, g0, n0, n1, n2);
#pragma clang loop unroll(disable)
                    for (u32 j = 0u; j < 8u; j++) {
                        float sc = __uint_as_float(wsm[j * 33u]);
                        float4 wv = unpack_lut4(lut, wsm[j * 33u + 1u + lane]);
                        u64 k_off = u64(g0 + j) * 128u + u64(lane) * 4u;
                        acc[r][0] = dot4_acc(acc[r][0], sc, wv, load_x4(x, k_off, flags));
                    }
                    if (r + 1u < cnt) {
                        v0 = n0;
                        v1 = n1;
                        v2 = n2;
                        prim::lds_wait();
                    }
                }
            }
            goto reduce;
        }
    }

    for (u32 g = 0u; g < ng; g++) {
        u64 k_off = u64(g) * 128u + u64(lane) * 4u;
        float4 xv[M_TILE <= 4u ? M_TILE : 1u];
        if constexpr (M_TILE <= 4u) {
#pragma unroll
            for (u32 mi = 0u; mi < M_TILE; mi++) {
                xv[mi] = (mi < m) ? load_x4(x, u64(mi) * k + k_off, flags)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            if (r >= cnt) break;
            const u8* bp = w + (u64(c0 + r) * ng + g) * 132u;
            float sc = __uint_as_float(*reinterpret_cast<const u32*>(bp));
            float4 wv = unpack_lut4(lut, *reinterpret_cast<const u32*>(bp + 4u + u64(lane) * 4u));
            if constexpr (M_TILE <= 4u) {
#pragma unroll
                for (u32 mi = 0u; mi < M_TILE; mi++) {
                    acc[r][mi] = dot4_acc(acc[r][mi], sc, wv, xv[mi]);
                }
            } else {
                for (u32 mi = 0u; mi < M_TILE; mi++) {
                    if (mi >= m) break;
                    acc[r][mi] =
                        dot4_acc(acc[r][mi], sc, wv, load_x4(x, u64(mi) * k + k_off, flags));
                }
            }
        }
    }

reduce:

#pragma unroll
    for (u32 r = 0u; r < RN; r++) {
        if (r >= cnt) break;
        for (u32 mi = 0u; mi < M_TILE; mi++) {
            if (mi >= m) break;
            float v = warp_sum_32(acc[r][mi]);
            if (lane == 0u) store_y(y, u64(mi) * n + c0 + r, v, flags);
        }
    }
}

#if defined(__GFX11__) || defined(__GFX12__)
// Pipelined 4-warp K-split RDNA FP16-WMMA decode for M=5..16.
TESSERA_FN void rocm_fp8_g128_wmma_run(const u8* __restrict__ x, const u8* __restrict__ w,
                                       u8* __restrict__ y, u32 m, u32 n, u32 k, u32 flags) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 lane16 = lane & 15u, half_r = lane >> 4u;
    u32 c0 = blockIdx.x * 16u;
    alignas(16) __shared__ u16 sx[4][16][128];
    alignas(16) __shared__ u32 wsm[16][132];

    u32 ng = k >> 7u;
    bool nt = (ROCM_FG128_NT_MIB > 0u) &&
              (u64(n) * u64(ng) * 132ull >= (u64(ROCM_FG128_NT_MIB) << 20u));
    prim::wmma_f32 acc = {};
    u32 lsw = (lane16 & 7u) << 3u;

    auto prefetch_w = [&](u32 g0, uint4 rw[4], uint4& rw_tail) {
        if (nt) wmma_prefetch_w<true>(w, c0, warp, lane, n, ng, g0, rw, rw_tail);
        else wmma_prefetch_w<false>(w, c0, warp, lane, n, ng, g0, rw, rw_tail);
    };
    auto store_w = [&](const uint4 rw[4], const uint4& rw_tail) {
#pragma unroll
        for (u32 ri = 0u; ri < 4u; ri++) {
            reinterpret_cast<uint4*>(wsm[warp * 4u + ri])[lane] = rw[ri];
        }
        if (lane < 4u) reinterpret_cast<uint4*>(wsm[warp * 4u + lane])[32] = rw_tail;
    };
    auto load_x = [&](u32 g) {
        u32 xr = lane >> 1u, xc = (lane & 1u) * 64u, xsw = (xr & 7u) << 3u;
        u64 xoff = u64(xr) * k + u64(g) * 128u + xc;
        if (xr < m) {
            if ((flags & 1u) == 0u) {
                const float4* xp = reinterpret_cast<const float4*>(x + xoff * 4u);
#pragma unroll 2
                for (u32 p = 0u; p < 8u; p++) {
                    float4 a = xp[p * 2u], b = xp[p * 2u + 1u];
                    *reinterpret_cast<uint4*>(&sx[warp][xr][(xc + p * 8u) ^ xsw]) = make_uint4(
                        prim::to_fp16x2(a.x, a.y), prim::to_fp16x2(a.z, a.w),
                        prim::to_fp16x2(b.x, b.y), prim::to_fp16x2(b.z, b.w));
                }
            } else {
                const uint4* xp = reinterpret_cast<const uint4*>(x + xoff * 2u);
#pragma unroll 2
                for (u32 p = 0u; p < 8u; p++) {
                    uint4 a = xp[p];
                    *reinterpret_cast<uint4*>(&sx[warp][xr][(xc + p * 8u) ^ xsw]) = make_uint4(
                        prim::to_fp16x2(prim::from_bf16(u16(a.x)), prim::from_bf16(u16(a.x >> 16u))),
                        prim::to_fp16x2(prim::from_bf16(u16(a.y)), prim::from_bf16(u16(a.y >> 16u))),
                        prim::to_fp16x2(prim::from_bf16(u16(a.z)), prim::from_bf16(u16(a.z >> 16u))),
                        prim::to_fp16x2(prim::from_bf16(u16(a.w)), prim::from_bf16(u16(a.w >> 16u))));
                }
            }
        } else {
#pragma unroll
            for (u32 p = 0u; p < 8u; p++) {
                *reinterpret_cast<uint4*>(&sx[warp][xr][(xc + p * 8u) ^ xsw]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    uint4 rw[4], rw_tail = make_uint4(0u, 0u, 0u, 0u);
    if (ng > 0u) {
        prefetch_w(0u, rw, rw_tail);
        load_x(warp);
        store_w(rw, rw_tail);
        prim::lds_barrier();
    }
    for (u32 g0 = 0u; g0 < ng; g0 += 4u) {
        if (g0 + 4u < ng) prefetch_w(g0 + 4u, rw, rw_tail);
        prim::wmma_f32 grp = {};
        const u32* gp = &wsm[lane16][warp * 33u];
        float sc = __uint_as_float(gp[0]) * 256.0f;
        const u32* qrow = gp + 1u;
#pragma clang loop unroll(disable)
        for (u32 qi = 0u; qi < 8u; qi++) {
            u32 kk = qi * 16u;
#if defined(__GFX12__)
            u32 k0 = kk + prim::wmma_koff(lane);
            uint4 xv = *reinterpret_cast<const uint4*>(&sx[warp][lane16][k0 ^ lsw]);
            prim::wmma_f16 xf = __builtin_bit_cast(prim::wmma_f16, xv);
            u32 q0 = qrow[k0 >> 2u], q1 = qrow[(k0 >> 2u) + 1u];
            u32 wv[4] = {e4m3x2_to_f16x2_unscaled(q0), e4m3x2_to_f16x2_unscaled(q0 >> 16u),
                         e4m3x2_to_f16x2_unscaled(q1), e4m3x2_to_f16x2_unscaled(q1 >> 16u)};
            prim::wmma_f16 wf = __builtin_bit_cast(prim::wmma_f16, wv);
#else
            uint4 lo = *reinterpret_cast<const uint4*>(&sx[warp][lane16][kk ^ lsw]);
            uint4 hi = *reinterpret_cast<const uint4*>(&sx[warp][lane16][(kk + 8u) ^ lsw]);
            u32 xv[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            prim::wmma_f16 xf = __builtin_bit_cast(prim::wmma_f16, xv);
            u32 q0 = qrow[qi * 4u], q1 = qrow[qi * 4u + 1u];
            u32 q2 = qrow[qi * 4u + 2u], q3 = qrow[qi * 4u + 3u];
            u32 wv[8] = {e4m3x2_to_f16x2_unscaled(q0), e4m3x2_to_f16x2_unscaled(q0 >> 16u),
                         e4m3x2_to_f16x2_unscaled(q1), e4m3x2_to_f16x2_unscaled(q1 >> 16u),
                         e4m3x2_to_f16x2_unscaled(q2), e4m3x2_to_f16x2_unscaled(q2 >> 16u),
                         e4m3x2_to_f16x2_unscaled(q3), e4m3x2_to_f16x2_unscaled(q3 >> 16u)};
            prim::wmma_f16 wf = __builtin_bit_cast(prim::wmma_f16, wv);
#endif
            grp = prim::mma_f16(grp, xf, wf);
        }
#pragma unroll
        for (u32 e = 0u; e < 8u; e++) acc[e] = fmaf(sc, grp[e], acc[e]);
        if (g0 + 4u < ng) {
            prim::lds_barrier();
            load_x(g0 + 4u + warp);
            store_w(rw, rw_tail);
            prim::lds_barrier();
        }
    }

    prim::lds_barrier();
    float* red = reinterpret_cast<float*>(wsm);
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) red[(warp * 32u + lane) * 8u + e] = acc[e];
    prim::lds_barrier();
    if (warp == 0u) {
        u32 col = c0 + lane16;
        if (col < n) {
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                u32 row = prim::wmma_row(half_r, e);
                if (row < m) {
                    float v = red[lane * 8u + e] + red[(32u + lane) * 8u + e] +
                              red[(64u + lane) * 8u + e] + red[(96u + lane) * 8u + e];
                    store_y(y, u64(row) * n + col, v, flags);
                }
            }
        }
    }
}
#endif

}  // namespace

#define ROCM_FG128_DEF(NAME, M_TILE, RN)                                                       \
    extern "C" __global__ __launch_bounds__(ROCM_FG128_THREADS) void NAME(                     \
        const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {                     \
        rocm_fp8_g128_mv_run<M_TILE, RN>(x, w, y, m, n, k, flags);                             \
    }
ROCM_FG128_DEF(rocm_fp8_g128_r1, 1u, FG128_RN)
ROCM_FG128_DEF(rocm_fp8_g128_r2, 2u, FG128_RN)
ROCM_FG128_DEF(rocm_fp8_g128_r4, 4u, FG128_RN)
ROCM_FG128_DEF(rocm_fp8_g128_r8, 8u, 1u)
ROCM_FG128_DEF(rocm_fp8_g128_r16, 16u, 1u)
#undef ROCM_FG128_DEF

extern "C" __global__ __launch_bounds__(ROCM_FG128_WMMA_THREADS) void rocm_fp8_g128_wmma(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
#if defined(__GFX11__) || defined(__GFX12__)
    rocm_fp8_g128_wmma_run(x, w, y, m, n, k, flags);
#else
    (void)x;
    (void)w;
    (void)y;
    (void)m;
    (void)n;
    (void)k;
    (void)flags;
#endif
}
#endif
