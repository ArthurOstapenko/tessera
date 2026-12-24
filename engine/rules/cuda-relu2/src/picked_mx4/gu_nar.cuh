#if !defined(PMX4_KIND) || PMX4_KIND == 8
#ifndef PMX4_NAR_WARPS
#define PMX4_NAR_WARPS 8u
#endif
#define PMX4_NAR_THREADS (PMX4_NAR_WARPS * 32u)
#if defined(PMX4_BLK_SET)
#define PMX4_NAR_BLK PMX4_BLK
#elif PMX4_NAR_WARPS >= 8u
#define PMX4_NAR_BLK 3
#elif PMX4_NAR_WARPS >= 6u
#define PMX4_NAR_BLK 4
#else
#define PMX4_NAR_BLK 6
#endif

#if defined(PMX4_K32) && PMX4_K32 == 1
static __device__ __forceinline__ float pmx4_nar_dot_k32(
    u32* sm, const mma::x_t* x, u64 x_base, const u8* w, const u8* w_next, u64 row_off,
    u32 k_blks, u32 warp, u32 lane, uint4& p, uint4& t) {
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u);
    const u8* s8 = reinterpret_cast<const u8*>(sm);
    float acc = 0.0f;
    u32 aligned_sh = ((lb + 1u) & 3u) << 3u;
    u32 b0 = warp << 5u;
    if (b0 < k_blks) {
        constexpr u32 STEP = PMX4_NAR_WARPS << 5u;
#pragma unroll 1
        for (; b0 < k_blks; b0 += STEP) {
            *reinterpret_cast<uint4*>(sm + (lane << 2u)) = p;
            if (lane < 2u) *reinterpret_cast<uint4*>(sm + 128u + (lane << 2u)) = t;
            __syncwarp();
            if (b0 + STEP < k_blks) {
                u64 noff = row_off + u64(b0 + STEP) * 17ull;
                p = pmx4_ld4(w + noff + (u64(lane) << 4u));
                if (lane < 2u) t = pmx4_ld4(w + noff + 512ull + (u64(lane) << 4u));
            } else if (w_next) {
                u64 uoff = row_off + u64(warp << 5u) * 17ull;
                p = pmx4_ld4(w_next + uoff + (u64(lane) << 4u));
                if (lane < 2u) t = pmx4_ld4(w_next + uoff + 512ull + (u64(lane) << 4u));
            }
#pragma unroll
            for (u32 step = 0u; step < 4u; step++) {
                u32 bi = step * 8u + lb;
                u32 o0 = bi * 17u;
                float sc = pmx4_e8m0(s8[o0]);
                u32 qo = o0 + sub_off;
                u32 q = pmx4_sm_u32(sm, qo >> 2u, aligned_sh);
                u32 col = ((b0 + step * 8u) << 5u) + (lane << 3u);
                float4 xa, xb, w0, w1;
                pmx4_ldg_x8(x + x_base + col, xa, xb);
                pmx4_decode8_raw(q, w0, w1);
                acc = fmaf(sc, pmx4_dot8(w0, w1, xa, xb), acc);
            }
            if (b0 + STEP < k_blks || w_next) __syncwarp();
        }
    }
    return pmx4_warp_sum(acc);
}
#else
static __device__ __forceinline__ float pmx4_nar_dot_one(
    u32* sm, const mma::x_t* x, u64 x_base, const u8* w, u64 row_off, u64 w_total,
    u32 k_blks, u32 warp, u32 lane) {
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u);
    const u8* s8 = reinterpret_cast<const u8*>(sm);
    float acc = 0.0f;
    u32 b0 = warp * 24u;
    if (b0 < k_blks) {
        u32 nb = min(24u, k_blks - b0), rem = 0u, nrem = 0u;
        uint4 p = pmx4_ld_chunk(w, row_off + u64(b0) * 17ull, w_total, nb, lane, rem);
        constexpr u32 STEP = PMX4_NAR_WARPS * 24u;
#pragma unroll 1
        for (; b0 < k_blks; b0 += STEP) {
            nb = min(24u, k_blks - b0);
            if (lane < 27u) *reinterpret_cast<uint4*>(sm + (lane << 2u)) = p;
            __syncwarp();
            if (b0 + STEP < k_blks) {
                u32 nnb = min(24u, k_blks - (b0 + STEP));
                p = pmx4_ld_chunk(w, row_off + u64(b0 + STEP) * 17ull, w_total, nnb, lane, nrem);
            }
#pragma unroll
            for (u32 step = 0u; step < 3u; step++) {
                u32 bi = step * 8u + lb;
                if (bi < nb) {
                    u32 o0 = rem + bi * 17u;
                    float sc = pmx4_e8m0(s8[o0]);
                    u32 qo = o0 + sub_off;
                    u32 q = pmx4_sm_u32(sm, qo >> 2u, (qo & 3u) << 3u);
                    u32 col = ((b0 + step * 8u) << 5u) + (lane << 3u);
                    float4 xa, xb, w0, w1;
                    pmx4_ldg_x8(x + x_base + col, xa, xb);
                    pmx4_decode8_raw(q, w0, w1);
                    acc = fmaf(sc, pmx4_dot8(w0, w1, xa, xb), acc);
                }
            }
            rem = nrem;
            if (b0 + STEP < k_blks) __syncwarp();
        }
    }
    return pmx4_warp_sum(acc);
}
#endif

// Warp-split-K fused MXFP4 gate+up+SwiGLU kernel for narrow N.
extern "C" __global__ __launch_bounds__(PMX4_NAR_THREADS, PMX4_NAR_BLK) void ds41_pmx4_gu_nar(
    const mma::x_t* x, const u8* wg, const u8* wu, const u32* ids, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 repeat, u32 first, float lim) {
    TESSERA_PDL();
    __shared__ __align__(16) u32 sm_w[PMX4_NAR_WARPS][136];
    __shared__ float sm_red[2][PMX4_NAR_WARPS];
    u32 col = blockIdx.x, row = blockIdx.y;
    if (col >= n) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 raw = __ldg(ids + row);
    if (raw < first || (raw - first) >= count) {
        if (tid == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), 0.0f);
        return;
    }
    u32 e = raw - first, k_blks = k >> 5u;
    u64 row_bytes = u64(k_blks) * 17ull;
    u64 row_off = (u64(e) * u64(stride) + u64(offset + col)) * row_bytes;
    u64 x_base = u64(row / repeat) * u64(k);
#if defined(PMX4_K32) && PMX4_K32 == 1
    uint4 p = make_uint4(0u, 0u, 0u, 0u), t = make_uint4(0u, 0u, 0u, 0u);
    if ((warp << 5u) < k_blks) {
        u64 off0 = row_off + u64(warp << 5u) * 17ull;
        p = pmx4_ld4(wg + off0 + (u64(lane) << 4u));
        if (lane < 2u) t = pmx4_ld4(wg + off0 + 512ull + (u64(lane) << 4u));
    }
    float g = pmx4_nar_dot_k32(sm_w[warp], x, x_base, wg, wu, row_off, k_blks, warp, lane, p, t);
    float u =
        pmx4_nar_dot_k32(sm_w[warp], x, x_base, wu, nullptr, row_off, k_blks, warp, lane, p, t);
#else
    u64 w_total = u64(count) * u64(stride) * row_bytes;
    float g = pmx4_nar_dot_one(sm_w[warp], x, x_base, wg, row_off, w_total, k_blks, warp, lane);
    __syncwarp();
    float u = pmx4_nar_dot_one(sm_w[warp], x, x_base, wu, row_off, w_total, k_blks, warp, lane);
#endif
    if (lane == 0u) {
        sm_red[0][warp] = g;
        sm_red[1][warp] = u;
    }
    prim::block_sync();
    if (warp == 0u) {
        float vg = (lane < PMX4_NAR_WARPS) ? sm_red[0][lane] : 0.0f;
        float vu = (lane < PMX4_NAR_WARPS) ? sm_red[1][lane] : 0.0f;
#pragma unroll
        for (u32 off = 4u; off > 0u; off >>= 1u) {
            vg += __shfl_down_sync(0xFFFFFFFFu, vg, off);
            vu += __shfl_down_sync(0xFFFFFFFFu, vu, off);
        }
        if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), pmx4_swiglu(vg, vu, lim));
    }
}
#endif
