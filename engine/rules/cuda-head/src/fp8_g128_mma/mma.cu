// Warp-cooperative FP16 MMA kernel for `fp8_g128` (`m = 5..=16`).
#include <tessera/1/core>
#include <tessera/1/mma>
#ifndef FG128_MMA_THREADS
#define FG128_MMA_THREADS 128u
#endif
#ifndef FG128_MMA8_BLK
#define FG128_MMA8_BLK 3u
#endif
#ifndef FG128_MMA16_BLK
#define FG128_MMA16_BLK 2u
#endif
using namespace tessera;

namespace {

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

TESSERA_FN uint4 ld_w4(const u8* p, bool aln) {
    if (!aln) {
        const u32* q = reinterpret_cast<const u32*>(p);
        return make_uint4(q[0], q[1], q[2], q[3]);
    }
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

TESSERA_FN void store_b(u32* tab, u32 row, u32 lane, const float v[4]) {
    u32 ks = lane >> 2u, q = lane & 3u, reg = q >> 1u, cl = (q & 1u) << 1u;
    u32* p = tab + ks * 64u + ((row * 4u + cl) * 2u + reg);
    p[0] = mma::f32x2_to_f16x2(v[0], v[1]);
    p[2] = mma::f32x2_to_f16x2(v[2], v[3]);
}

TESSERA_FN void fetch_tile(const u8* w, u32 n0, u32 n, u32 ng, u32 g0, u32 warp, u32 lane,
                           bool aln, uint4 r4[4], uint4& t4) {
    u32 lim = (n > n0) ? min(16u, n - n0) : 0u;
#pragma unroll
    for (u32 dr = 0u; dr < 4u; dr++) {
        u32 r = warp * 4u + dr;
        if (r < lim) r4[dr] = ld_w4(w + (u64(n0 + r) * ng + g0) * 132u + u64(lane) * 16u, aln);
        else r4[dr] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (lane < 4u) {
        u32 r = warp * 4u + lane;
        if (r < lim) t4 = ld_w4(w + (u64(n0 + r) * ng + g0) * 132u + 512u, aln);
        else t4 = make_uint4(0u, 0u, 0u, 0u);
    }
}

TESSERA_FN void store_tile(const uint4 r4[4], uint4 t4, u32 warp, u32 lane, u32 wsm[16][132]) {
#pragma unroll
    for (u32 dr = 0u; dr < 4u; dr++) reinterpret_cast<uint4*>(wsm[warp * 4u + dr])[lane] = r4[dr];
    if (lane < 4u) reinterpret_cast<uint4*>(wsm[warp * 4u + lane])[32u] = t4;
}

template <u32 MT>
TESSERA_FN void stage_x(const u8* x, u32 m, u32 k, u32 g, u32 flags, u32 lane,
                        u32 xsm[MT * 512u], float sx_sm[MT * 8u]) {
    for (u32 r = 0u; r < MT * 8u; r++) {
        if (r < m) {
            float4 xv = load_x4(x, u64(r) * k + u64(g) * 128u + u64(lane) * 4u, flags);
            float v[4] = {xv.x, xv.y, xv.z, xv.w};
            float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
            for (u32 off = 16u; off > 0u; off >>= 1u) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            float sx = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
            float inv = (amax > 32768.0f) ? (32768.0f / amax) : 1.0f;
            v[0] *= inv; v[1] *= inv; v[2] *= inv; v[3] *= inv;
            store_b(xsm + (r >> 3u) * 512u, r & 7u, lane, v);
            if (lane == 0u) sx_sm[r] = sx;
        } else {
            float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            store_b(xsm + (r >> 3u) * 512u, r & 7u, lane, z);
            if (lane == 0u) sx_sm[r] = 0.0f;
        }
    }
}

template <u32 MT>
TESSERA_FN void mma_tile(const u32 wsm[16][132], const u32* xsm, const float* sx, u32 warp,
                         u32 lane, u32 m, float acc[MT][4]) {
    u32 gid = lane >> 2u, tid4 = lane & 3u;
    float gacc[MT][4] = {};
    const u32* xb = xsm + (lane << 1u);
    u32 sh = (tid4 & 1u) << 4u, sub = tid4 >> 1u, base = warp * 33u;
    float sc0 = __uint_as_float(wsm[gid][base]);
    float sc8 = __uint_as_float(wsm[gid + 8u][base]);
#pragma unroll
    for (u32 k16 = 0u; k16 < 8u; k16++) {
        u32 o = base + 1u + k16 * 4u + sub;
        u32 fa[4] = {
            mma::e4m3x2_to_f16x2(u16(wsm[gid][o] >> sh)),
            mma::e4m3x2_to_f16x2(u16(wsm[gid + 8u][o] >> sh)),
            mma::e4m3x2_to_f16x2(u16(wsm[gid][o + 2u] >> sh)),
            mma::e4m3x2_to_f16x2(u16(wsm[gid + 8u][o + 2u] >> sh)),
        };
#pragma unroll
        for (u32 ti = 0u; ti < MT; ti++) {
            uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * 512u + k16 * 64u);
            u32 fb[2] = {b2.x, b2.y};
            mma::mma_m16n8k16(gacc[ti], fa, fb);
        }
    }
#pragma unroll
    for (u32 ti = 0u; ti < MT; ti++) {
        u32 r0 = ti * 8u + tid4 * 2u;
        float sx0 = (r0 < m) ? sx[r0] : 0.0f;
        float sx1 = (r0 + 1u < m) ? sx[r0 + 1u] : 0.0f;
        acc[ti][0] = fmaf(sc0 * sx0, gacc[ti][0], acc[ti][0]);
        acc[ti][1] = fmaf(sc0 * sx1, gacc[ti][1], acc[ti][1]);
        acc[ti][2] = fmaf(sc8 * sx0, gacc[ti][2], acc[ti][2]);
        acc[ti][3] = fmaf(sc8 * sx1, gacc[ti][3], acc[ti][3]);
    }
}

template <u32 MT>
TESSERA_FN void fp8_mma_run(const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 gid = lane >> 2u, tid4 = lane & 3u;
    alignas(16) __shared__ union {
        struct {
            u32 w[16u][132u];
            u32 x[4u][MT * 512u];
            float sx[4u][MT * 8u];
        } k;
        float red[4u][MT * 8u][16u];
    } sm;

    u32 ng = k >> 7u, nbase = blockIdx.x * 32u;
    if (nbase >= n) return;
    bool has1 = (nbase + 16u < n);
    bool aln = (reinterpret_cast<u64>(w) & 15ull) == 0ull;
    float acc[2][MT][4] = {};
    uint4 r4[4], t4 = make_uint4(0u, 0u, 0u, 0u);
    fetch_tile(w, nbase, n, ng, 0u, warp, lane, aln, r4, t4);

    for (u32 g0 = 0u; g0 < ng; g0 += 4u) {
        stage_x<MT>(x, m, k, g0 + warp, flags, lane, sm.k.x[warp], sm.k.sx[warp]);
        store_tile(r4, t4, warp, lane, sm.k.w);
        prim::block_sync();
        if (has1) fetch_tile(w, nbase + 16u, n, ng, g0, warp, lane, aln, r4, t4);
        else if (g0 + 4u < ng) fetch_tile(w, nbase, n, ng, g0 + 4u, warp, lane, aln, r4, t4);
        mma_tile<MT>(sm.k.w, sm.k.x[warp], sm.k.sx[warp], warp, lane, m, acc[0]);
        if (has1) {
            prim::block_sync();
            store_tile(r4, t4, warp, lane, sm.k.w);
            prim::block_sync();
            if (g0 + 4u < ng) fetch_tile(w, nbase, n, ng, g0 + 4u, warp, lane, aln, r4, t4);
            mma_tile<MT>(sm.k.w, sm.k.x[warp], sm.k.sx[warp], warp, lane, m, acc[1]);
        }
        if (g0 + 4u < ng) prim::block_sync();
    }

#pragma unroll
    for (u32 nt = 0u; nt < 2u; nt++) {
        u32 n0 = nbase + nt * 16u;
        if (n0 >= n) break;
        u32 lim = min(16u, n - n0);
        prim::block_sync();
#pragma unroll
        for (u32 ti = 0u; ti < MT; ti++) {
            u32 r0 = ti * 8u + tid4 * 2u;
            sm.red[warp][r0][gid] = acc[nt][ti][0];
            sm.red[warp][r0 + 1u][gid] = acc[nt][ti][1];
            sm.red[warp][r0][gid + 8u] = acc[nt][ti][2];
            sm.red[warp][r0 + 1u][gid + 8u] = acc[nt][ti][3];
        }
        prim::block_sync();
        for (u32 idx = tid; idx < m * 16u; idx += 128u) {
            u32 r = idx >> 4u, c = idx & 15u;
            if (c < lim) {
                float v = sm.red[0][r][c] + sm.red[1][r][c] + sm.red[2][r][c] + sm.red[3][r][c];
                store_y(y, u64(r) * n + n0 + c, v, flags);
            }
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(FG128_MMA_THREADS, FG128_MMA8_BLK) void tessera_fp8_g128_mma8(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    fp8_mma_run<1u>(x, w, y, m, n, k, flags);
}

extern "C" __global__ __launch_bounds__(FG128_MMA_THREADS, FG128_MMA16_BLK) void tessera_fp8_g128_mma16(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags) {
    fp8_mma_run<2u>(x, w, y, m, n, k, flags);
}
