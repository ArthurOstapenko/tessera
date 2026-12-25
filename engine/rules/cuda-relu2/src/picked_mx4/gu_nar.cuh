#if !defined(PMX4_KIND) || PMX4_KIND == 8 || PMX4_KIND == 9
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

#if !defined(PMX4_KIND) || PMX4_KIND == 8
static __device__ __forceinline__ float pmx4_nar_mac(
    const mma::x_t* xp, u32 qv, float sc, float acc) {
    float4 xa, xb, w0, w1;
    pmx4_ldg_x8(xp, xa, xb);
    pmx4_decode8_raw(qv, w0, w1);
    return fmaf(sc, pmx4_dot8(w0, w1, xa, xb), acc);
}

template <typename StageFn, typename PfFn, typename StepFn>
static __device__ __forceinline__ float pmx4_nar_loop(
    u32 k_blks, u32 warp, StageFn&& stage, PfFn&& prefetch, StepFn&& step_fn) {
    float acc = 0.0f;
    u32 b0 = warp << 5u;
    if (b0 < k_blks) {
        constexpr u32 STEP = PMX4_NAR_WARPS << 5u;
#pragma unroll 1
        for (; b0 < k_blks; b0 += STEP) {
            stage();
            __syncwarp();
            bool sync = prefetch(b0 + STEP < k_blks, b0 + STEP);
            acc = step_fn(b0, acc);
            if (sync) __syncwarp();
        }
    }
    return pmx4_warp_sum(acc);
}

#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1
template <bool ALIGNED>
static __device__ __forceinline__ void pmx4_nar_ld_p(
    const u8* q, const u8* s, u32 b0, u32 k_blks, u32 lane, uint4& pq, u32& ps,
    const Pmx4CsView& cs, u32 d, u32 e, u32 row, u32 stride) {
    if constexpr (ALIGNED) {
        pq = pmx4_ld4(q + (u64(b0 + lane) << 4u));
    } else {
        u32 b = b0 + lane;
        pq = (b < k_blks) ? pmx4_planar_ld_q(q, b) : make_uint4(0u, 0u, 0u, 0u);
    }
    ps = pmx4_cs_ld32(cs, d, s, e, row, stride, b0, k_blks, lane);
}

static __device__ __forceinline__ float pmx4_nar_dot_planar(
    u32* sm, const mma::x_t* x, u64 x_base, const u8* q, const u8* s, const u8* q_next,
    const u8* s_next, u32 k_blks, u32 warp, u32 lane, uint4& pq, u32& ps, const Pmx4CsView& cs,
    u32 d, const Pmx4CsView& cs_next, u32 d_next, u32 e, u32 row, u32 stride) {
    const u8* s8 = reinterpret_cast<const u8*>(sm + 128u);
    u32 lb = lane >> 2u;
#if defined(PMX4_K32) && PMX4_K32 == 1
    constexpr bool ALIGNED = true;
#else
    constexpr bool ALIGNED = false;
#endif
    return pmx4_nar_loop(
        k_blks, warp,
        [&]() {
            *reinterpret_cast<uint4*>(sm + (lane << 2u)) = pq;
            if (lane < 8u) sm[128u + lane] = ps;
        },
        [&](bool more, u32 nb0) {
            if (more) pmx4_nar_ld_p<ALIGNED>(q, s, nb0, k_blks, lane, pq, ps, cs, d, e, row, stride);
            else if (q_next)
                pmx4_nar_ld_p<ALIGNED>(q_next, s_next, warp << 5u, k_blks, lane, pq, ps, cs_next,
                                       d_next, e, row, stride);
            return more || q_next;
        },
        [&](u32 b0, float acc) {
            u32 nb = ALIGNED ? 32u : min(32u, k_blks - b0);
#pragma unroll
            for (u32 step = 0u; step < 4u; step++) {
                u32 bi = (step << 3u) + lb;
                if constexpr (!ALIGNED) {
                    if (bi >= nb) break;
                }
                u32 col = ((b0 + (step << 3u)) << 5u) + (lane << 3u);
                acc = pmx4_nar_mac(x + x_base + col, sm[(step << 5u) + lane], pmx4_e8m0(s8[bi]), acc);
            }
            return acc;
        });
}
#elif defined(PMX4_K32) && PMX4_K32 == 1
static __device__ __forceinline__ float pmx4_nar_dot_k32(
    u32* sm, const mma::x_t* x, u64 x_base, const u8* w, const u8* w_next, u64 row_off,
    u32 k_blks, u32 warp, u32 lane, uint4& p, uint4& t) {
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u);
    const u8* s8 = reinterpret_cast<const u8*>(sm);
    u32 aligned_sh = ((lb + 1u) & 3u) << 3u;
    return pmx4_nar_loop(
        k_blks, warp,
        [&]() {
            *reinterpret_cast<uint4*>(sm + (lane << 2u)) = p;
            if (lane < 2u) *reinterpret_cast<uint4*>(sm + 128u + (lane << 2u)) = t;
        },
        [&](bool more, u32 nb0) {
            if (more || w_next) {
                const u8* src = more ? w : w_next;
                u64 off = row_off + u64(more ? nb0 : (warp << 5u)) * 17ull;
                p = pmx4_ld4(src + off + (u64(lane) << 4u));
                if (lane < 2u) t = pmx4_ld4(src + off + 512ull + (u64(lane) << 4u));
            }
            return more || w_next;
        },
        [&](u32 b0, float acc) {
#pragma unroll
            for (u32 step = 0u; step < 4u; step++) {
                u32 o0 = (step * 8u + lb) * 17u, qo = o0 + sub_off;
                u32 q = pmx4_sm_u32(sm, qo >> 2u, aligned_sh);
                u32 col = ((b0 + step * 8u) << 5u) + (lane << 3u);
                acc = pmx4_nar_mac(x + x_base + col, q, pmx4_e8m0(s8[o0]), acc);
            }
            return acc;
        });
}
#else
static __device__ __forceinline__ float pmx4_nar_dot_one(
    u32* sm, const mma::x_t* x, u64 x_base, const u8* w, u64 row_off, u64 w_total,
    u32 k_blks, u32 warp, u32 lane) {
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u), b0 = warp * 24u;
    const u8* s8 = reinterpret_cast<const u8*>(sm);
    float acc = 0.0f;
    if (b0 < k_blks) {
        u32 nb = min(24u, k_blks - b0), rem = 0u, nrem = 0u;
        uint4 p = pmx4_ld_chunk(w, row_off + u64(b0) * 17ull, w_total, nb, lane, rem);
        constexpr u32 STEP = PMX4_NAR_WARPS * 24u;
#pragma unroll 1
        for (; b0 < k_blks; b0 += STEP) {
            nb = min(24u, k_blks - b0);
            if (lane < 27u) *reinterpret_cast<uint4*>(sm + (lane << 2u)) = p;
            __syncwarp();
            if (b0 + STEP < k_blks)
                p = pmx4_ld_chunk(w, row_off + u64(b0 + STEP) * 17ull, w_total, min(24u, k_blks - (b0 + STEP)), lane, nrem);
#pragma unroll
            for (u32 step = 0u; step < 3u; step++) {
                u32 bi = step * 8u + lb;
                if (bi < nb) {
                    u32 o0 = rem + bi * 17u, qo = o0 + sub_off;
                    acc = pmx4_nar_mac(x + x_base + ((b0 + step * 8u) << 5u) + (lane << 3u),
                                       pmx4_sm_u32(sm, qo >> 2u, (qo & 3u) << 3u), pmx4_e8m0(s8[o0]), acc);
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
    u32 count, u32 stride, u32 offset, u32 repeat, u32 first, float lim PMX4_CS_P2) {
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
    u64 x_base = u64(row / repeat) * u64(k);
#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks), q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    u32 wrow = offset + col;
    u64 col_q = u64(wrow) * q_rb, col_s = u64(wrow) * s_rb;
    const u8 *qg = wg + exp_off + col_q, *sg = wg + exp_off + q_exp + col_s;
    const u8 *qu = wu + exp_off + col_q, *su = wu + exp_off + q_exp + col_s;
    uint4 pq = make_uint4(0u, 0u, 0u, 0u);
    u32 ps = 0u;
    Pmx4CsView csg = pmx4_cs_view(PMX4_CS_G, count, stride, k_blks);
    Pmx4CsView csu = pmx4_cs_view(PMX4_CS_U, count, stride, k_blks);
    u32 dg = pmx4_cs_desc(csg, e, wrow, stride), du = pmx4_cs_desc(csu, e, wrow, stride);
    if ((warp << 5u) < k_blks) {
#if defined(PMX4_K32) && PMX4_K32 == 1
        pmx4_nar_ld_p<true>(qg, sg, warp << 5u, k_blks, lane, pq, ps, csg, dg, e, wrow, stride);
#else
        pmx4_nar_ld_p<false>(qg, sg, warp << 5u, k_blks, lane, pq, ps, csg, dg, e, wrow, stride);
#endif
    }
    float g = pmx4_nar_dot_planar(sm_w[warp], x, x_base, qg, sg, qu, su, k_blks, warp, lane, pq,
                                  ps, csg, dg, csu, du, e, wrow, stride);
    float u = pmx4_nar_dot_planar(sm_w[warp], x, x_base, qu, su, nullptr, nullptr, k_blks, warp,
                                  lane, pq, ps, csu, du, csu, du, e, wrow, stride);
#else
    u64 row_bytes = u64(k_blks) * 17ull;
    u64 row_off = (u64(e) * u64(stride) + u64(offset + col)) * row_bytes;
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
#endif
    if (lane == 0u) { sm_red[0][warp] = g; sm_red[1][warp] = u; }
    prim::block_sync();
    if (warp == 0u) {
        float vg = (lane < PMX4_NAR_WARPS) ? sm_red[0][lane] : 0.0f;
        float vu = (lane < PMX4_NAR_WARPS) ? sm_red[1][lane] : 0.0f;
#pragma unroll
        for (u32 off = 4u; off > 0u; off >>= 1u) {
            vg += __shfl_down_sync(0xFFFFFFFFu, vg, off); vu += __shfl_down_sync(0xFFFFFFFFu, vu, off);
        }
        if (lane == 0u) mma::store_y(out, u64(row) * u64(n) + u64(col), pmx4_swiglu(vg, vu, lim));
    }
}
#endif

#if (!defined(PMX4_KIND) || PMX4_KIND == 9) && defined(PMX4_PLANAR) && PMX4_PLANAR == 1
template <u32 NR>
static __device__ __forceinline__ void pmx4_grp_nar_half(
    const u32* sm, float (*sm_red)[2][PMX4_NAR_WARPS], const u64* sm_xoff, const mma::x_t* x,
    u32 b0, u32 slot, u32 r0, u32 warp, u32 lane) {
    const u8* s8 = reinterpret_cast<const u8*>(sm + 128u);
    u32 lb = lane >> 2u;
    float acc[NR] = {};
    auto do_step = [&](u32 step) {
        u32 bi = (step << 3u) + lb;
        float sc = pmx4_e8m0(s8[bi]);
        u32 qv = sm[(step << 5u) + lane];
        u32 col_k = ((b0 + (step << 3u)) << 5u) + (lane << 3u);
        float4 w0, w1;
        pmx4_decode8_raw(qv, w0, w1);
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float4 xa, xb;
            pmx4_ldg_x8(x + sm_xoff[r0 + r] + col_k, xa, xb);
            acc[r] = fmaf(sc, pmx4_dot8(w0, w1, xa, xb), acc[r]);
        }
    };
    if constexpr (NR <= 2u) {
#pragma unroll
        for (u32 step = 0u; step < 4u; step++) do_step(step);
    } else {
#pragma unroll 1
        for (u32 step = 0u; step < 4u; step++) do_step(step);
    }
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        float v = pmx4_warp_sum(acc[r]);
        if (lane == 0u) sm_red[r0 + r][slot][warp] = v;
    }
}

static __device__ __forceinline__ void pmx4_grp_nar_rows(
    const u32* sm, float (*sm_red)[2][PMX4_NAR_WARPS], const u64* sm_xoff, const mma::x_t* x,
    u32 b0, u32 slot, u32 nr, u32 warp, u32 lane) {
    u32 r0 = 0u;
#pragma unroll 1
    for (; r0 + 4u <= nr; r0 += 4u) {
        pmx4_grp_nar_half<4u>(sm, sm_red, sm_xoff, x, b0, slot, r0, warp, lane);
    }
    u32 rem = nr - r0;
    if (rem == 1u) pmx4_grp_nar_half<1u>(sm, sm_red, sm_xoff, x, b0, slot, r0, warp, lane);
    else if (rem == 2u) pmx4_grp_nar_half<2u>(sm, sm_red, sm_xoff, x, b0, slot, r0, warp, lane);
    else if (rem == 3u) pmx4_grp_nar_half<3u>(sm, sm_red, sm_xoff, x, b0, slot, r0, warp, lane);
}

static __device__ __forceinline__ bool pmx4_grp_setup(
    const u32* meta, mma::y_t* out, u64* sm_xoff, u32* sm_rid, u32 n, u32 k, u32 count, u32 repeat,
    u32 max_tiles, u32 col, u32 tid, u32& e, u32& nr) {
    u32 tile = blockIdx.y;
    if (col >= n || tile >= meta[0]) return false;
    const u32* td = meta + 1u + 3u * tile;
    e = td[0]; u32 start = td[1]; nr = td[2];
    const u32* order = meta + 1u + 3u * max_tiles;
    if (e == count) {
        if (tid < nr) mma::store_y(out, u64(order[start + tid]) * u64(n) + u64(col), 0.0f);
        return false;
    }
    if (tid < nr) { u32 row = order[start + tid]; sm_rid[tid] = row; sm_xoff[tid] = u64(row / repeat) * u64(k); }
    prim::block_sync();
    return true;
}

// Grouped warp-split-K planar MXFP4 gate+up+SwiGLU kernel.
extern "C" __global__ __launch_bounds__(PMX4_NAR_THREADS, PMX4_NAR_BLK) void ds41_pmx4_grp_nar(
    const mma::x_t* x, const u8* wg, const u8* wu, const u32* meta, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 repeat, u32 max_tiles, float lim PMX4_CS_P2) {
    TESSERA_PDL();
    __shared__ __align__(16) u32 sm_w[PMX4_NAR_WARPS][136];
    __shared__ float sm_red[32][2][PMX4_NAR_WARPS];
    __shared__ __align__(8) u64 sm_xoff[32];
    __shared__ u32 sm_rid[32];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, col = blockIdx.x, e = 0u, nr = 0u;
    if (!pmx4_grp_setup(meta, out, sm_xoff, sm_rid, n, k, count, repeat, max_tiles, col, tid, e, nr)) {
        return;
    }
    u32 k_blks = k >> 5u, b0 = warp << 5u, wrow = offset + col;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks), q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    u64 q_off = exp_off + u64(wrow) * q_rb, s_off = exp_off + q_exp + u64(wrow) * s_rb;
    Pmx4CsView csg = pmx4_cs_view(PMX4_CS_G, count, stride, k_blks);
    Pmx4CsView csu = pmx4_cs_view(PMX4_CS_U, count, stride, k_blks);
    u32 dg = pmx4_cs_desc(csg, e, wrow, stride), du = pmx4_cs_desc(csu, e, wrow, stride);
    uint4 pq = pmx4_ld4(wg + q_off + (u64(b0 + lane) << 4u));
    u32 ps = pmx4_cs_ld32(csg, dg, wg + s_off, e, wrow, stride, b0, k_blks, lane);
    *reinterpret_cast<uint4*>(sm_w[warp] + (lane << 2u)) = pq;
    if (lane < 8u) sm_w[warp][128u + lane] = ps;
    __syncwarp();
    pq = pmx4_ld4(wu + q_off + (u64(b0 + lane) << 4u));
    ps = pmx4_cs_ld32(csu, du, wu + s_off, e, wrow, stride, b0, k_blks, lane);
    pmx4_grp_nar_rows(sm_w[warp], sm_red, sm_xoff, x, b0, 0u, nr, warp, lane);
    __syncwarp();
    *reinterpret_cast<uint4*>(sm_w[warp] + (lane << 2u)) = pq;
    if (lane < 8u) sm_w[warp][128u + lane] = ps;
    __syncwarp();
    pmx4_grp_nar_rows(sm_w[warp], sm_red, sm_xoff, x, b0, 1u, nr, warp, lane);
    prim::block_sync();
    if (warp == 0u && lane < nr) {
        float vg = 0.0f, vu = 0.0f;
#pragma unroll
        for (u32 w = 0u; w < PMX4_NAR_WARPS; w++) { vg += sm_red[lane][0][w]; vu += sm_red[lane][1][w]; }
        mma::store_y(out, u64(sm_rid[lane]) * u64(n) + u64(col), pmx4_swiglu(vg, vu, lim));
    }
}
#endif
#endif

#if (!defined(PMX4_KIND) || PMX4_KIND == 4) && defined(PMX4_PLANAR) && PMX4_PLANAR == 1 && \
    defined(PMX4_DMIX_WARPS) && PMX4_DMIX_WARPS > 0
#define PMX4_DMIX_THREADS (PMX4_DMIX_WARPS * 32u)
#if defined(PMX4_BLK_SET)
#define PMX4_DMIX_BLK PMX4_BLK
#elif PMX4_DMIX_WARPS >= 7u
#define PMX4_DMIX_BLK 4
#elif PMX4_DMIX_WARPS >= 5u
#define PMX4_DMIX_BLK 6
#else
#define PMX4_DMIX_BLK 8
#endif

// Expert-parallel planar MXFP4 down_proj + mix, 4 cols/CTA.
extern "C" __global__ __launch_bounds__(PMX4_DMIX_THREADS, PMX4_DMIX_BLK) void ds41_pmx4_dmix(
    const mma::x_t* x, const u8* w, const u32* ids, const void* gates, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 top_k, u32 first, u32 g_bf16 PMX4_CS_P1) {
    TESSERA_PDL();
    __shared__ __align__(16) u32 sm_w[PMX4_DMIX_WARPS][164];
    __shared__ float sm_red[PMX4_DMIX_WARPS][4];
    u32 col0 = blockIdx.x << 2u;
    if (col0 >= n) return;
    u32 tok = blockIdx.y, tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, k_blks = k >> 5u;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks), q_exp = u64(stride) * q_rb, eb = u64(stride) * (q_rb + s_rb);
    Pmx4CsView cs = pmx4_cs_view(PMX4_CS_W, count, stride, k_blks);
    float tot[4] = {};
    u32* sm = sm_w[warp];
#pragma unroll 1
    for (u32 ki = warp; ki < top_k; ki += PMX4_DMIX_WARPS) {
        u32 p_idx = tok * top_k + ki, raw = __ldg(ids + p_idx);
        if (raw < first || (raw - first) >= count) continue;
        u32 e = raw - first;
        u64 eo = u64(e) * eb;
        float gw = pmx4_ld_gate(gates, p_idx, g_bf16);
        const mma::x_t* xp = x + u64(p_idx) * u64(k);
#pragma unroll
        for (u32 p = 0u; p < 2u; p++) {
            u32 rc32 = offset + col0 + (p << 1u);
            u64 rc = u64(rc32);
            Pmx4PairPf pf{};
            pmx4_planar_ld_pair(w + eo + rc * q_rb, w + eo + q_exp + rc * s_rb, k_blks, lane, pf,
                                cs, e, rc32, stride);
            pmx4_planar_st_pair(sm, k_blks, lane, pf, pmx4_cs_on(cs));
            __syncwarp();
            float a0[1] = {}, a1[1] = {};
            pmx4_planar_dot_pair<1u, true>(
                a0, a1, sm, k_blks, lane, [&](u32, u32 col, float4& xa, float4& xb) { pmx4_ldg_x8(xp + col, xa, xb); });
            tot[p << 1u] = fmaf(gw, a0[0], tot[p << 1u]);
            tot[(p << 1u) + 1u] = fmaf(gw, a1[0], tot[(p << 1u) + 1u]);
            __syncwarp();
        }
    }
#pragma unroll
    for (u32 c = 0u; c < 4u; c++) { float s = pmx4_warp_sum(tot[c]); if (lane == 0u) sm_red[warp][c] = s; }
    prim::block_sync();
    if (warp == 0u && lane < 4u && col0 + lane < n) {
        float sum = 0.0f;
#pragma unroll
        for (u32 w = 0u; w < PMX4_DMIX_WARPS; w++) sum += sm_red[w][lane];
        mma::store_y(out, u64(tok) * u64(n) + u64(col0 + lane), sum);
    }
}
#endif
