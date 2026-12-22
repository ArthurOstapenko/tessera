// Warp-specialized NVFP4 GEMM: 128 weight rows by 256 activation rows.

#include <tessera/1/core>
#include <tessera/1/mma>
#include "nvfp4.cuh"

#if defined(TESSERA_CUDA)

#define NV4M_THREADS 384
#define NV4M_MINB 1
#ifndef NV4M_STAGES
#define NV4M_STAGES 3
#endif
#ifndef NV4M_GROUP
#define NV4M_GROUP 8
#endif
// Registers of producer warps, then of MMA warps.
#define NV4M_PREGS 40
#define NV4M_CREGS ((168 * NV4M_THREADS - 128 * NV4M_PREGS) / 256 / 8 * 8)

namespace {

#if NV4_LIVE

template <u32 ST>
union alignas(16) Nv4Smem {
    struct {
        u8 x[ST][256][NV4_ROW_BYTES];
        u8 w[ST][128][NV4_ROW_BYTES];
        u8 xs[ST][256][8];
        u8 ws[ST][128][8];
        u64 full[ST];
        u64 empty[ST];
    } k;
    float out[128][132];
    float dout[256][68];
};

// `NV4M_GROUP` column tiles per group. Odd groups walk rows backwards.
TESSERA_FN void nv4m_swizzle(u32 nb, u32 mb, u32& bx, u32& by) {
    u32 lin = blockIdx.y * nb + blockIdx.x, grp = NV4M_GROUP * mb;
    u32 gid = lin / grp, rem = lin - gid * grp, first = gid * NV4M_GROUP, width = min(u32(NV4M_GROUP), nb - first);
    by = rem / width;
    bx = first + (rem - by * width);
    if (gid & 1u) by = mb - 1u - by;
}

// Sends `rows` rows of `tile`, from `r`, to row `at`.
template <u32 ST>
TESSERA_FN void nv4m_wrows(Nv4Smem<ST>& sm, u32 slot, const u8* tile, u32 g, u32 r, u32 at, u32 rows, u64* bar) {
    nv4_tma(&sm.k.w[slot][at][0], tile + r * NV4_ROW_BYTES, rows * NV4_ROW_BYTES, bar);
    nv4_tma(&sm.k.ws[slot][at][0], tile + g * NV4_ROW_BYTES + r * 8u, rows * 8u, bar);
}

// One thread sends activation and weight tiles by bulk copy.
template <u32 ST, bool DUAL>
TESSERA_FN void nv4m_produce(Nv4Smem<ST>& sm, const u8* xq, const u8* w, const u8* w3, u32 m, u32 n, u32 k, u32 r0, u32 n0) {
    u32 ns = k >> 7u, mb = (m + 127u) >> 7u, by = r0 >> 7u, slot = 0u, ph = 0u;
    u32 g0 = n0 & ~127u, g = min(128u, n - g0), rows = DUAL ? 128u : g;
    bool hi = r0 + 128u < m;
    const u8* xt = xq + u64(by) * ns * NV4_TILE_CODES;
    const u8* xs = xq + u64(mb) * NV4_TILE_ROWS * (k >> 1u) + u64(by) * ns * NV4_TILE_SCALES;
    u64 group = NV4_HEAD + u64(g0) * (k >> 7u) * (NV4_ROW_BYTES + 8u);
    u32 act = hi ? 2u * (NV4_TILE_CODES + NV4_TILE_SCALES) : NV4_TILE_CODES + NV4_TILE_SCALES;
#pragma unroll 1
    for (u32 s = 0u; s < ns; s++) {
        u64* bar = &sm.k.full[slot];
        nv4_wait(&sm.k.empty[slot], ph ^ 1u);
        nv4_expect(bar, act + rows * (NV4_ROW_BYTES + 8u));
        nv4_tma(&sm.k.x[slot][0][0], xt + u64(s) * NV4_TILE_CODES, NV4_TILE_CODES, bar);
        nv4_tma(&sm.k.xs[slot][0][0], xs + u64(s) * NV4_TILE_SCALES, NV4_TILE_SCALES, bar);
        if (hi) {
            nv4_tma(&sm.k.x[slot][128][0], xt + u64(ns + s) * NV4_TILE_CODES, NV4_TILE_CODES, bar);
            nv4_tma(&sm.k.xs[slot][128][0], xs + u64(ns + s) * NV4_TILE_SCALES, NV4_TILE_SCALES, bar);
        }
        u64 tile = group + u64(s) * g * (NV4_ROW_BYTES + 8u);
        if constexpr (DUAL) {
            // Each half: 32 gate rows, then the same up rows.
            u32 r = n0 & 127u;
            nv4m_wrows(sm, slot, w + tile, g, r, 0u, 32u, bar);
            nv4m_wrows(sm, slot, w3 + tile, g, r, 32u, 32u, bar);
            nv4m_wrows(sm, slot, w + tile, g, r + 32u, 64u, 32u, bar);
            nv4m_wrows(sm, slot, w3 + tile, g, r + 32u, 96u, 32u, bar);
        } else {
            nv4m_wrows(sm, slot, w + tile, g, 0u, 0u, g, bar);
        }
        if (++slot == ST) { slot = 0u; ph ^= 1u; }
    }
}

// One k64 step: A from weight rows, B from activations.
template <u16 KK>
TESSERA_FN void nv4m_k64(u32 wb, u32 xb, u32 a_off, u32 b_off, const u32 (&sa)[4], const u32 (&sb)[8], float (&acc)[4][8][4]) {
    u32 fa[4][4], fb[4];
#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++) nv4_ldm4(fa[ni], wb + a_off + (ni << 10u));
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        nv4_ldm4(fb, xb + b_off + (q << 10u));
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            nv4_mma<KK, KK>(acc[ni][q << 1u], fa[ni], fb[0], fb[1], sa[ni], sb[q << 1u]);
            nv4_mma<KK, KK>(acc[ni][(q << 1u) + 1u], fa[ni], fb[2], fb[3], sa[ni], sb[(q << 1u) + 1u]);
        }
    }
}

// Stages `acc` through shared memory, then stores scaled rows.
template <u32 ST>
TESSERA_FN void nv4m_store(Nv4Smem<ST>& sm, const float (&acc)[4][8][4], const float* rsc, float tw, mma::y_t* y,
                           u32 m, u32 n, u32 r0, u32 n0, u32 warp, u32 lane, u32 nb, u32 mbase) {
    u32 g = lane >> 2u, t = lane & 3u, c = lane << 2u;
#pragma unroll 1
    for (u32 p = 0u; p < 2u; p++) {
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if ((mbase >> 7u) == p) {
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
#pragma unroll
                for (u32 j = 0u; j < 8u; j++) {
                    u32 col = nb + (ni << 4u) + g, row = (mbase & 127u) + (j << 3u) + (t << 1u);
                    sm.out[row][col] = acc[ni][j][0];
                    sm.out[row + 1u][col] = acc[ni][j][1];
                    sm.out[row][col + 8u] = acc[ni][j][2];
                    sm.out[row + 1u][col + 8u] = acc[ni][j][3];
                }
            }
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll 4
        for (u32 i = 0u; i < 16u; i++) {
            u32 lr = (warp << 4u) + i, gr = r0 + (p << 7u) + lr;
            if (gr < m && n0 + c < n) {
                float4 v = *reinterpret_cast<const float4*>(&sm.out[lr][c]);
                float sc = rsc[gr] * tw;
                v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
                mma::store_y4(y + u64(gr) * n + n0 + c, v);
            }
        }
    }
}

TESSERA_FN float nv4m_silu(float x) { return __fdividef(x, 1.0f + __expf(-x)); }

// SwiGLU of 64 FFN columns, quantized as `w2` input tiles.
template <u32 ST>
TESSERA_FN void nv4m_dual_store(Nv4Smem<ST>& sm, const float (&acc)[4][8][4], const float* rsc, float tw1, float tw3, u8* out,
                                u32 m, u32 nf, u32 r0, u32 bx, u32 tid, u32 nb, u32 mbase) {
    u32 lane = tid & 31u, g = lane >> 2u, t = lane & 3u, last = ((m + 127u) & ~127u) - 1u;
    asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        u32 row = mbase + (j << 3u) + (t << 1u);
        float s0 = rsc[min(r0 + row, last)], s1 = rsc[min(r0 + row + 1u, last)];
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            u32 col = (nb >> 1u) + (ni << 4u) + g;
            const float* a = acc[ni][j];
            const float* b = acc[ni + 2u][j];
            sm.dout[row][col] = nv4m_silu(a[0] * s0 * tw1) * (b[0] * s0 * tw3);
            sm.dout[row + 1u][col] = nv4m_silu(a[1] * s1 * tw1) * (b[1] * s1 * tw3);
            sm.dout[row][col + 8u] = nv4m_silu(a[2] * s0 * tw1) * (b[2] * s0 * tw3);
            sm.dout[row + 1u][col + 8u] = nv4m_silu(a[3] * s1 * tw1) * (b[3] * s1 * tw3);
        }
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    u32 m_pad = (m + 127u) & ~127u, ns = nf >> 7u, blk = tid & 3u;
    u64 sc0 = u64(m_pad) * (nf >> 1u), ex0 = sc0 + u64(m_pad) * (nf >> 4u) + u64(m_pad) * 4ull;
#pragma unroll 1
    for (u32 r = tid >> 2u; r < 256u; r += 64u) {
        u32 gr = r0 + r;
        float v[16];
        const float4* rp = reinterpret_cast<const float4*>(&sm.dout[r][blk << 4u]);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            float4 f = rp[i];
            v[4u * i] = f.x; v[4u * i + 1u] = f.y; v[4u * i + 2u] = f.z; v[4u * i + 3u] = f.w;
        }
        float amax = 0.0f;
#pragma unroll
        for (u32 i = 0u; i < 16u; i++) amax = fmaxf(amax, fabsf(v[i]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1u));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2u));
        // A power-of-two exponent at least `amax / NV4_RANGE`.
        u32 bits = __float_as_uint(__fdiv_rn(amax, NV4_RANGE)), e = min((bits >> 23u) + u32((bits & 0x7FFFFFu) != 0u), 254u);
        float ls = amax > 0.0f ? __uint_as_float(e << 23u) : 0.0f;
        uint2 codes;
        u32 s = nv4_block(v, ls, 6.0f * ls, codes);
        if (gr < m_pad) {
            u32 rt = gr & 127u, c = ((bx & 1u) << 1u) + (blk >> 1u);
            u64 tile = u64(gr >> 7u) * ns + (bx >> 1u);
            *reinterpret_cast<uint2*>(out + tile * NV4_TILE_CODES + rt * NV4_ROW_BYTES + (nv4_swz(rt, c) << 4u) + ((blk & 1u) << 3u)) = codes;
            out[sc0 + tile * NV4_TILE_SCALES + (rt << 3u) + ((bx & 1u) << 2u) + blk] = u8(s);
            if (blk == 0u) out[ex0 + u64(gr) * (nf >> 6u) + bx] = u8(amax > 0.0f ? e : 0u);
        }
    }
}

// Runs the pipeline. `DUAL` stores SwiGLU of gate and up.
template <u32 ST, bool DUAL>
TESSERA_FN void nv4m_run(const u8* __restrict__ xq, const u8* __restrict__ w, const u8* __restrict__ w3, mma::y_t* __restrict__ y,
                         u32 m, u32 n, u32 k) {
    TESSERA_PDL();
    extern __shared__ uint4 raw_smem[];
    Nv4Smem<ST>& sm = *reinterpret_cast<Nv4Smem<ST>*>(raw_smem);
    u32 nbk = DUAL ? n >> 6u : (n + 127u) >> 7u, mbk = (m + 255u) >> 8u, bx, by;
    if (blockIdx.x >= nbk || blockIdx.y >= mbk) return;
    nv4m_swizzle(nbk, mbk, bx, by);
    u32 r0 = by << 8u, n0 = DUAL ? bx << 6u : bx << 7u, tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (tid == 0u) {
        for (u32 s = 0u; s < ST; s++) {
            nv4_bar_init(&sm.k.full[s], 1u);
            nv4_bar_init(&sm.k.empty[s], 8u);
        }
        nv4_fence_async();
    }
    __syncthreads();
    if (warp >= 8u) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(NV4M_PREGS) : "memory");
        if (tid == 256u) nv4m_produce<ST, DUAL>(sm, xq, w, w3, m, n, k, r0, n0);
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(NV4M_CREGS) : "memory");
    u32 g = lane >> 2u, t = lane & 3u, mi = lane >> 3u, lr = lane & 7u, swz = (lr >> 1u) & 3u;
    u32 nb = (warp & 1u) << 6u, mbase = (warp >> 1u) << 6u;
    u32 a_row = (nb + lr + ((mi & 1u) << 3u)) * NV4_ROW_BYTES, b_row = (mbase + lr + ((mi >> 1u) << 3u)) * NV4_ROW_BYTES;
    u32 a_off0 = a_row + (((mi >> 1u) ^ swz) << 4u), a_off1 = a_row + (((2u + (mi >> 1u)) ^ swz) << 4u);
    u32 b_off0 = b_row + (((mi & 1u) ^ swz) << 4u), b_off1 = b_row + (((2u + (mi & 1u)) ^ swz) << 4u);
    u32 wb0 = nv4_smem(&sm.k.w[0][0][0]), xb0 = nv4_smem(&sm.k.x[0][0][0]);
    float acc[4][8][4] = {};
    u32 slot = 0u, ph = 0u;
#pragma unroll 1
    for (u32 s = 0u; s < (k >> 7u); s++) {
        nv4_wait(&sm.k.full[slot], ph);
        u32 sa[4], sb[8];
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            sa[ni] = reinterpret_cast<const u32*>(&sm.k.ws[slot][nb + (ni << 4u) + g + ((t & 1u) << 3u)][0])[t >> 1u];
        }
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            sb[j] = reinterpret_cast<const u32*>(&sm.k.xs[slot][mbase + (j << 3u) + g][0])[t & 1u];
        }
        u32 wb = wb0 + slot * u32(sizeof(sm.k.w[0])), xb = xb0 + slot * u32(sizeof(sm.k.x[0]));
        nv4m_k64<0>(wb, xb, a_off0, b_off0, sa, sb, acc);
        nv4m_k64<1>(wb, xb, a_off1, b_off1, sa, sb, acc);
        // The producer refills the slot: order these reads first.
        nv4_fence_async();
        __syncwarp();
        if (lane == 0u) nv4_arrive(&sm.k.empty[slot]);
        if (++slot == ST) { slot = 0u; ph ^= 1u; }
    }
    u32 mbt = (m + 127u) >> 7u;
    const float* rsc = reinterpret_cast<const float*>(xq + u64(mbt) * NV4_TILE_ROWS * ((k >> 1u) + (k >> 4u)));
    float tw = *reinterpret_cast<const float*>(w);
    if constexpr (DUAL) {
        float tw3 = *reinterpret_cast<const float*>(w3);
        nv4m_dual_store<ST>(sm, acc, rsc, tw, tw3, reinterpret_cast<u8*>(y), m, n, r0, bx, tid, nb, mbase);
    } else {
        nv4m_store<ST>(sm, acc, rsc, tw, y, m, n, r0, n0, warp, lane, nb, mbase);
    }
}

#endif  // NV4_LIVE

}  // namespace

extern "C" __global__ __launch_bounds__(NV4M_THREADS, NV4M_MINB) void cuda_nvfp4_tiled(
    const float* __restrict__ xq, const u8* __restrict__ w, mma::y_t* __restrict__ y, u32 m, u32 n, u32 k) {
#if NV4_LIVE
    nv4m_run<NV4M_STAGES, false>(reinterpret_cast<const u8*>(xq), w, w, y, m, n, k);
#else
    (void)xq, (void)w, (void)y, (void)m, (void)n, (void)k;
    __trap();
#endif
}

extern "C" __global__ __launch_bounds__(NV4M_THREADS, NV4M_MINB) void cuda_nvfp4_dual(
    const float* __restrict__ xq, const u8* __restrict__ w1, const u8* __restrict__ w3, float* __restrict__ out, u32 m, u32 nf, u32 k) {
#if NV4_LIVE
    nv4m_run<NV4M_STAGES, true>(reinterpret_cast<const u8*>(xq), w1, w3, reinterpret_cast<mma::y_t*>(out), m, nf, k);
#else
    (void)xq, (void)w1, (void)w3, (void)out, (void)m, (void)nf, (void)k;
    __trap();
#endif
}

#endif  // TESSERA_CUDA
