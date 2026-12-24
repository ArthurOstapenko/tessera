// Per-expert planar MXFP4 decode helpers for Pmx4Gu.
#if defined(TESSERA_CUDA) && defined(PMX4_PLANAR) && PMX4_PLANAR == 1

namespace {
static __device__ __forceinline__ void pmx4_decode8_raw(u32 q, float4& w0, float4& w1);
static __device__ __forceinline__ void pmx4_ld_x8(const mma::x_t* p, float4& a, float4& b);
static __device__ __forceinline__ void pmx4_ldg_x8(const mma::x_t* p, float4& a, float4& b);
static __device__ __forceinline__ float pmx4_dot8(float4 w0, float4 w1, float4 xa, float4 xb);
static __device__ __forceinline__ float pmx4_warp_sum(float v);
}

static __device__ __forceinline__ uint4 pmx4_planar_ld_q(const u8* q_row, u32 b) {
    const u8* p = q_row + (u64(b) << 4u);
#if defined(PMX4_ALIGN16) && PMX4_ALIGN16 == 1
    return pmx4_ld4(p);
#else
    if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) return pmx4_ld4(p);
    u32 d0 = u32(p[0]) | (u32(p[1]) << 8u) | (u32(p[2]) << 16u) | (u32(p[3]) << 24u);
    u32 d1 = u32(p[4]) | (u32(p[5]) << 8u) | (u32(p[6]) << 16u) | (u32(p[7]) << 24u);
    u32 d2 = u32(p[8]) | (u32(p[9]) << 8u) | (u32(p[10]) << 16u) | (u32(p[11]) << 24u);
    u32 d3 = u32(p[12]) | (u32(p[13]) << 8u) | (u32(p[14]) << 16u) | (u32(p[15]) << 24u);
    return make_uint4(d0, d1, d2, d3);
#endif
}

struct Pmx4PlanarPf {
    uint4 pg, pu;
#if defined(PMX4_K32) && PMX4_K32 == 1
    u32 pt;
#else
    u8 sg, su;
#endif
};

static __device__ __forceinline__ void pmx4_planar_prefetch(
    const u8* qg, const u8* qu, const u8* sg, const u8* su, u32 b0, u32 k_blks, u32 lane,
    Pmx4PlanarPf& pf) {
#if defined(PMX4_K32) && PMX4_K32 == 1
    (void)k_blks;
    pf.pg = pmx4_ld4(qg + (u64(b0 + lane) << 4u));
    pf.pu = pmx4_ld4(qu + (u64(b0 + lane) << 4u));
    pf.pt = 0u;
    if (lane < 16u) {
        const u8* sp = (lane < 8u) ? sg : su;
        pf.pt = pmx4_ld1(sp + u64(b0) + (u64(lane & 7u) << 2u));
    }
#else
    u32 b = b0 + lane;
    if (b < k_blks) {
        pf.pg = pmx4_planar_ld_q(qg, b);
        pf.pu = pmx4_planar_ld_q(qu, b);
        pf.sg = __ldg(sg + b);
        pf.su = __ldg(su + b);
    } else {
        pf.pg = make_uint4(0u, 0u, 0u, 0u);
        pf.pu = make_uint4(0u, 0u, 0u, 0u);
        pf.sg = 0x7Fu;
        pf.su = 0x7Fu;
    }
#endif
}

static __device__ __forceinline__ void pmx4_planar_stage(
    u32* sm_g, u32* sm_u, u32 lane, const Pmx4PlanarPf& pf) {
    *reinterpret_cast<uint4*>(sm_g + (lane << 2u)) = pf.pg;
    *reinterpret_cast<uint4*>(sm_u + (lane << 2u)) = pf.pu;
#if defined(PMX4_K32) && PMX4_K32 == 1
    if (lane < 8u) sm_g[128u + lane] = pf.pt;
    else if (lane < 16u) sm_u[120u + lane] = pf.pt;
#else
    reinterpret_cast<u8*>(sm_g + 128u)[lane] = pf.sg;
    reinterpret_cast<u8*>(sm_u + 128u)[lane] = pf.su;
#endif
}

template <u32 NR, typename LoadXFn>
static __device__ __forceinline__ void pmx4_planar_accum_pair(
    float acc0[NR], float acc1[NR], u32 q0, u32 q1, float sc0, float sc1, u32 col,
    LoadXFn&& load_x) {
    float4 w0, w1;
    if constexpr (NR == 1u) {
        float4 xa, xb;
        load_x(0u, col, xa, xb);
        pmx4_decode8_raw(q0, w0, w1);
        acc0[0] = fmaf(sc0, pmx4_dot8(w0, w1, xa, xb), acc0[0]);
        pmx4_decode8_raw(q1, w0, w1);
        acc1[0] = fmaf(sc1, pmx4_dot8(w0, w1, xa, xb), acc1[0]);
    } else {
        pmx4_decode8_raw(q0, w0, w1);
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float4 xa, xb;
            load_x(r, col, xa, xb);
            acc0[r] = fmaf(sc0, pmx4_dot8(w0, w1, xa, xb), acc0[r]);
        }
        pmx4_decode8_raw(q1, w0, w1);
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float4 xa, xb;
            load_x(r, col, xa, xb);
            acc1[r] = fmaf(sc1, pmx4_dot8(w0, w1, xa, xb), acc1[r]);
        }
    }
}

template <u32 NR, bool ALIGNED, bool UNROLL>
static __device__ __forceinline__ void pmx4_planar_steps(
    float acc_g[NR], float acc_u[NR], const u32* sm_g, const u32* sm_u, const mma::x_t* x,
    const u64* x_off, u32 b0, u32 nb, u32 lane) {
    const u8* s8_g = reinterpret_cast<const u8*>(sm_g + 128u);
    const u8* s8_u = reinterpret_cast<const u8*>(sm_u + 128u);
    u32 lb = lane >> 2u;
    if constexpr (ALIGNED) (void)nb;
    auto run_step = [&](u32 step) {
        u32 bi = (step << 3u) + lb;
        if constexpr (!ALIGNED) {
            if (bi >= nb) return;
        }
        float sc_g = pmx4_e8m0(s8_g[bi]), sc_u = pmx4_e8m0(s8_u[bi]);
        u32 q0 = sm_g[(step << 5u) + lane], q1 = sm_u[(step << 5u) + lane];
        u32 col = ((b0 + (step << 3u)) << 5u) + (lane << 3u);
        pmx4_planar_accum_pair<NR>(
            acc_g, acc_u, q0, q1, sc_g, sc_u, col, [&](u32 r, u32 c, float4& xa, float4& xb) {
                pmx4_ldg_x8(x + x_off[r] + c, xa, xb);
            });
    };
    if constexpr (UNROLL) {
#pragma unroll
        for (u32 step = 0u; step < 4u; step++) run_step(step);
    } else {
#pragma unroll 1
        for (u32 step = 0u; step < 4u; step++) run_step(step);
    }
}

template <u32 NR, bool GROUPED>
static __device__ __forceinline__ void pmx4_planar_row(
    float acc_g[NR], float acc_u[NR], u32* sm_g, u32* sm_u, const mma::x_t* x, const u64* x_off,
    const u8* qg, const u8* qu, const u8* sg, const u8* su, u64 q_rb, u64 s_rb, bool has_next,
    u32 k_blks, u32 lane, Pmx4PlanarPf& pf) {
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }
#if defined(PMX4_K32) && PMX4_K32 == 1
    constexpr bool ALIGNED = true;
#else
    constexpr bool ALIGNED = false;
#endif
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 32u) {
        pmx4_planar_stage(sm_g, sm_u, lane, pf);
        __syncwarp();
        if (b0 + 32u < k_blks) {
            pmx4_planar_prefetch(qg, qu, sg, su, b0 + 32u, k_blks, lane, pf);
        } else if (has_next) {
            pmx4_planar_prefetch(qg + q_rb, qu + q_rb, sg + s_rb, su + s_rb, 0u, k_blks, lane, pf);
        }
        u32 nb = ALIGNED ? 32u : min(32u, k_blks - b0);
        pmx4_planar_steps<NR, ALIGNED, (!GROUPED || NR == 1u)>(
            acc_g, acc_u, sm_g, sm_u, x, x_off, b0, nb, lane);
        __syncwarp();
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_gu_accum_planar(
    float acc_g[NR], float acc_u[NR], u32* sm_g, u32* sm_u, const mma::x_t* x, const u64 x_off[NR],
    const u8* wg, const u8* wu, u32 e, u32 row, u32 stride, u32 k, u32 lane) {
    u32 k_blks = k >> 5u;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    u64 q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    const u8* qg = wg + exp_off + u64(row) * q_rb;
    const u8* sg = wg + exp_off + q_exp + u64(row) * s_rb;
    const u8* qu = wu + exp_off + u64(row) * q_rb;
    const u8* su = wu + exp_off + q_exp + u64(row) * s_rb;
    Pmx4PlanarPf pf{};
    pmx4_planar_prefetch(qg, qu, sg, su, 0u, k_blks, lane, pf);
    pmx4_planar_row<NR, false>(acc_g, acc_u, sm_g, sm_u, x, x_off, qg, qu, sg, su, q_rb, s_rb,
                               false, k_blks, lane, pf);
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_grp_finish_planar(
    u32* sm_g, u32* sm_u, float (*sm_out)[16], const u64* sm_xoff, const mma::x_t* x, const u8* wg,
    const u8* wu, u32 k, u32 e, u32 row0, u32 stride, float lim, u32 nc, u32 warp, u32 lane) {
    u32 k_blks = k >> 5u;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    u64 q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    const u8* qg = wg + exp_off + u64(row0) * q_rb;
    const u8* sg = wg + exp_off + q_exp + u64(row0) * s_rb;
    const u8* qu = wu + exp_off + u64(row0) * q_rb;
    const u8* su = wu + exp_off + q_exp + u64(row0) * s_rb;
    Pmx4PlanarPf pf{};
    pmx4_planar_prefetch(qg, qu, sg, su, 0u, k_blks, lane, pf);
#pragma unroll 1
    for (u32 c = 0u; c < nc; c++) {
        float acc_g[NR], acc_u[NR];
        pmx4_planar_row<NR, true>(acc_g, acc_u, sm_g, sm_u, x, sm_xoff, qg, qu, sg, su, q_rb, s_rb,
                                  c + 1u < nc, k_blks, lane, pf);
        qg += q_rb;
        qu += q_rb;
        sg += s_rb;
        su += s_rb;
        u32 oc = (warp << 2u) + c;
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float g = pmx4_warp_sum(acc_g[r]);
            float u = pmx4_warp_sum(acc_u[r]);
            if (lane == 0u) sm_out[r][oc] = pmx4_swiglu(g, u, lim);
        }
    }
}

struct Pmx4PairPf {
    uint4 q0, q1;
    u32 sc;
};

static __device__ __forceinline__ void pmx4_planar_ld_pair(
    const u8* q_ptr, const u8* s_ptr, u32 k_blks, u32 lane, Pmx4PairPf& pf) {
    u32 n_q = k_blks << 1u, n_s = k_blks >> 1u;
    pf.q0 = (lane < n_q) ? pmx4_ld4(q_ptr + (u64(lane) << 4u)) : make_uint4(0u, 0u, 0u, 0u);
    pf.q1 = (lane + 32u < n_q) ? pmx4_ld4(q_ptr + (u64(lane + 32u) << 4u))
                               : make_uint4(0u, 0u, 0u, 0u);
    pf.sc = (lane < n_s) ? pmx4_ld1(s_ptr + (u64(lane) << 2u)) : 0u;
}

static __device__ __forceinline__ void pmx4_planar_st_pair(
    u32* sm, u32 k_blks, u32 lane, const Pmx4PairPf& pf) {
    *reinterpret_cast<uint4*>(sm + (lane << 2u)) = pf.q0;
    if (lane + 32u < (k_blks << 1u)) *reinterpret_cast<uint4*>(sm + ((lane + 32u) << 2u)) = pf.q1;
    if (lane < (k_blks >> 1u)) sm[144u + lane] = pf.sc;
}

template <u32 NR, bool UNROLL, typename LoadXFn>
static __device__ __forceinline__ void pmx4_planar_dot_pair(
    float acc0[NR], float acc1[NR], const u32* sm, u32 k_blks, u32 lane, LoadXFn&& load_x) {
    const u8* s8 = reinterpret_cast<const u8*>(sm + 144u);
    u32 lb = lane >> 2u, q_str = k_blks << 2u;
    auto run = [&](u32 step) {
        u32 bi = (step << 3u) + lb;
        if (bi >= k_blks) return;
        float sc0 = pmx4_e8m0(s8[bi]), sc1 = pmx4_e8m0(s8[k_blks + bi]);
        u32 qi = (step << 5u) + lane, col = (step << 8u) + (lane << 3u);
        u32 q0 = sm[qi], q1 = sm[q_str + qi];
        pmx4_planar_accum_pair<NR>(acc0, acc1, q0, q1, sc0, sc1, col, load_x);
    };
    if constexpr (UNROLL) {
#pragma unroll
        for (u32 step = 0u; step < 2u; step++) run(step);
    } else {
#pragma unroll 1
        for (u32 step = 0u; step < 2u; step++) run(step);
    }
    if (k_blks > 16u && lane < 16u) {
        u32 is_r1 = lane >> 3u, bi = 16u + ((lane & 7u) >> 2u), sub = lane & 3u;
        float sc = pmx4_e8m0(s8[(is_r1 ? k_blks : 0u) + bi]);
        u32 q = sm[(is_r1 ? q_str : 0u) + (bi << 2u) + sub];
        float4 wa, wb;
        pmx4_decode8_raw(q, wa, wb);
        u32 col = (bi << 5u) + (sub << 3u);
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float4 xa, xb;
            load_x(r, col, xa, xb);
            float d = sc * pmx4_dot8(wa, wb, xa, xb);
            if (is_r1) acc1[r] += d;
            else acc0[r] += d;
        }
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_dgrp_planar(
    u32* sm, const mma::x_t (*sm_x)[576], float (*sm_out)[64], const float* sm_gw, const u8* w,
    u32 e, u32 row0, u32 stride, u32 k_blks, u32 np, u32 warp, u32 lane) {
    if (np == 0u) return;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    const u8* qp = w + exp_off + u64(row0) * q_rb;
    const u8* sp = w + exp_off + u64(stride) * q_rb + u64(row0) * s_rb;
    Pmx4PairPf pf{};
    pmx4_planar_ld_pair(qp, sp, k_blks, lane, pf);
#pragma unroll 1
    for (u32 p = 0u; p < np; p++) {
        pmx4_planar_st_pair(sm, k_blks, lane, pf);
        __syncwarp();
        if (p + 1u < np) pmx4_planar_ld_pair(qp + (q_rb << 1u), sp + (s_rb << 1u), k_blks, lane, pf);
        qp += q_rb << 1u;
        sp += s_rb << 1u;
        float acc0[NR] = {}, acc1[NR] = {};
        pmx4_planar_dot_pair<NR, (NR == 1u)>(
            acc0, acc1, sm, k_blks, lane, [&](u32 r, u32 col, float4& xa, float4& xb) {
                pmx4_ld_x8(&sm_x[r][col], xa, xb);
            });
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float s0 = pmx4_warp_sum(acc0[r]), s1 = pmx4_warp_sum(acc1[r]);
            if (lane == 0u) {
                u32 oc = (warp << 4u) + (p << 1u);
                sm_out[r][oc] = s0 * sm_gw[r];
                sm_out[r][oc + 1u] = s1 * sm_gw[r];
            }
        }
        __syncwarp();
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
static __device__ __forceinline__ void pmx4_red_bf16_v4(u16* dst, u32 p0, u32 p1, u32 p2, u32 p3) {
    if ((reinterpret_cast<u64>(dst) & 15ull) == 0ull) {
        asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
    } else {
        asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst), "r"(p0) : "memory");
        asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + 2u), "r"(p1) : "memory");
        asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + 4u), "r"(p2) : "memory");
        asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + 6u), "r"(p3) : "memory");
    }
}

static __device__ __forceinline__ void pmx4_red_f32_v4(
    float* dst, float v0, float v1, float v2, float v3) {
    if ((reinterpret_cast<u64>(dst) & 15ull) == 0ull) {
        asm volatile("red.global.v4.f32.add [%0], {%1,%2,%3,%4};"
                     :: "l"(dst), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
    } else {
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst), "f"(v0) : "memory");
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 1u), "f"(v1) : "memory");
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 2u), "f"(v2) : "memory");
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst + 3u), "f"(v3) : "memory");
    }
}
#endif

static __device__ __forceinline__ void pmx4_red16(
    mma::y_t* out, u64 base, float v, u32 nc, u32 lane) {
#if defined(Y_BF16)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float v1 = __shfl_down_sync(0xFFFFFFFFu, v, 2u);
    u32 p0 = mma::f32x2_to_bf16x2(v, v1);
    u32 p1 = __shfl_down_sync(0xFFFFFFFFu, p0, 4u);
    u32 p2 = __shfl_down_sync(0xFFFFFFFFu, p0, 8u);
    u32 p3 = __shfl_down_sync(0xFFFFFFFFu, p1, 8u);
    u32 c = lane >> 1u;
    if ((lane & 15u) == 0u && c < nc) {
        pmx4_red_bf16_v4(reinterpret_cast<u16*>(out) + base + u64(c), p0, p1, p2, p3);
    }
#else
    u32 c = lane >> 1u;
    if ((lane & 1u) == 0u && c < nc) mma::store_y(out, base + u64(c), v);
#endif
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float v1 = __shfl_down_sync(0xFFFFFFFFu, v, 2u);
    float v2 = __shfl_down_sync(0xFFFFFFFFu, v, 4u);
    float v3 = __shfl_down_sync(0xFFFFFFFFu, v, 6u);
    u32 c = lane >> 1u;
    if ((lane & 7u) == 0u && c < nc) {
        pmx4_red_f32_v4(reinterpret_cast<float*>(out) + base + u64(c), v, v1, v2, v3);
    }
#else
    u32 c = lane >> 1u;
    if ((lane & 1u) == 0u && c < nc) {
        float* dst = reinterpret_cast<float*>(out) + base + u64(c);
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst), "f"(v) : "memory");
    }
#endif
#endif
}

static __device__ __forceinline__ void pmx4_dgrp_ld_w(
    uint4* sm_q, u8* sm_s, const u8* w, u32 k_blks, u32 e, u32 row0, u32 stride, u32 nc,
    u32 lane) {
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    const u8* qp = w + exp_off + u64(row0) * q_rb;
    const u8* sp = w + exp_off + u64(stride) * q_rb + u64(row0) * s_rb;
    u32 n_qv4 = nc * k_blks, n_sv4 = n_qv4 >> 4u;
    uint4 sv = (lane < n_sv4) ? pmx4_planar_ld_q(sp, lane) : make_uint4(0u, 0u, 0u, 0u);
    u32 i = lane;
#pragma unroll 1
    for (; i + 64u < n_qv4; i += 96u) {
        uint4 v0 = pmx4_planar_ld_q(qp, i);
        uint4 v1 = pmx4_planar_ld_q(qp, i + 32u);
        uint4 v2 = pmx4_planar_ld_q(qp, i + 64u);
        sm_q[i] = v0; sm_q[i + 32u] = v1; sm_q[i + 64u] = v2;
    }
    for (; i < n_qv4; i += 32u) sm_q[i] = pmx4_planar_ld_q(qp, i);
    if (lane < n_sv4) *reinterpret_cast<uint4*>(sm_s + (lane << 4u)) = sv;
    __syncwarp();
}

template <u32 NR, typename LoadXFn>
static __device__ __forceinline__ void pmx4_dgrp_simt(
    const uint4* sm_q, const u8* sm_s, const u32* sm_tok, const float* sm_gw, mma::y_t* out, u32 n,
    u32 k_blks, u32 col_w, u32 nc, u32 lane, LoadXFn&& load_x) {
    u32 c = lane >> 1u, half = lane & 1u;
    u32 row_blk = ((c < nc) ? c : 0u) * k_blks;
    float acc[NR];
#pragma unroll
    for (u32 r = 0u; r < NR; r++) acc[r] = 0.0f;
    u32 n_steps = k_blks >> 1u;
#pragma unroll 1
    for (u32 step = 0u; step < n_steps; step++) {
        u32 bi = (step << 1u) + half;
        u32 bidx = row_blk + bi;
        float sc = pmx4_e8m0(sm_s[bidx]);
        uint4 qv = sm_q[bidx];
        if (half) {
            u32 t0 = qv.x; qv.x = qv.z; qv.z = t0;
            u32 t1 = qv.y; qv.y = qv.w; qv.w = t1;
        }
        float bsum[NR];
#pragma unroll
        for (u32 r = 0u; r < NR; r++) bsum[r] = 0.0f;
        auto do_sub = [&](u32 q, u32 sub) {
            float4 w0, w1;
            pmx4_decode8_raw(q, w0, w1);
            u32 col = (bi << 5u) + ((sub ^ (half << 1u)) << 3u);
#pragma unroll
            for (u32 r = 0u; r < NR; r++) {
                float4 xa, xb;
                load_x(r, col, xa, xb);
                bsum[r] += pmx4_dot8(w0, w1, xa, xb);
            }
        };
        do_sub(qv.x, 0u); do_sub(qv.y, 1u);
        do_sub(qv.z, 2u); do_sub(qv.w, 3u);
#pragma unroll
        for (u32 r = 0u; r < NR; r++) acc[r] = fmaf(sc, bsum[r], acc[r]);
    }
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        float v = (acc[r] + __shfl_xor_sync(0xFFFFFFFFu, acc[r], 1u)) * sm_gw[r];
        pmx4_red16(out, u64(sm_tok[r]) * u64(n) + u64(col_w), v, nc, lane);
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_dgrp_bn128(
    u32* sm_q, u8* sm_s, const mma::x_t (*sm_x)[576], const u32* sm_tok, const float* sm_gw,
    const u8* w, mma::y_t* out, u32 n, u32 k_blks, u32 e, u32 row0, u32 stride, u32 col_w,
    u32 lane) {
    if (col_w >= n) return;
    u32 nc = min(16u, n - col_w);
    uint4* q4 = reinterpret_cast<uint4*>(sm_q);
    pmx4_dgrp_ld_w(q4, sm_s, w, k_blks, e, row0, stride, nc, lane);
    pmx4_dgrp_simt<NR>(q4, sm_s, sm_tok, sm_gw, out, n, k_blks, col_w, nc, lane,
                       [&](u32 r, u32 col, float4& xa, float4& xb) {
                           pmx4_ld_x8(&sm_x[r][col], xa, xb);
                       });
}

static __device__ __forceinline__ void pmx4_dmix_planar(
    u32* sm, const mma::x_t* x, const u8* w, const u32* ids, const void* gates, u32 tok, u32 k,
    u32 count, u32 stride, u32 row0, u32 top_k, u32 first, u32 g_bf16, u32 lane, float& tot0,
    float& tot1) {
    auto next_k = [&](u32 from) -> u32 {
        for (u32 j = from; j < top_k; j++) {
            u32 r = __ldg(ids + tok * top_k + j);
            if (r >= first && (r - first) < count) return j;
        }
        return top_k;
    };
    u32 ki = next_k(0u);
    if (ki >= top_k) return;
    u32 k_blks = k >> 5u;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    u64 q_exp = u64(stride) * q_rb, eb = u64(stride) * (q_rb + s_rb);
    u64 rq = u64(row0) * q_rb, rs = q_exp + u64(row0) * s_rb;
    auto ld_pick = [&](u32 p_idx, Pmx4PairPf& pf) {
        u64 eo = u64(__ldg(ids + p_idx) - first) * eb;
        pmx4_planar_ld_pair(w + eo + rq, w + eo + rs, k_blks, lane, pf);
    };
    u32 p_idx = tok * top_k + ki;
    Pmx4PairPf pf{};
    ld_pick(p_idx, pf);
#pragma unroll 1
    while (ki < top_k) {
        pmx4_planar_st_pair(sm, k_blks, lane, pf);
        __syncwarp();
        u32 nki = next_k(ki + 1u);
        if (nki < top_k) ld_pick(tok * top_k + nki, pf);
        float gw = g_bf16
            ? __uint_as_float(u32(__ldg(static_cast<const u16*>(gates) + p_idx)) << 16u)
            : __ldg(static_cast<const float*>(gates) + p_idx);
        const mma::x_t* xp = x + u64(p_idx) * u64(k);
        float acc0[1] = {}, acc1[1] = {};
        pmx4_planar_dot_pair<1u, true>(
            acc0, acc1, sm, k_blks, lane, [&](u32, u32 col, float4& xa, float4& xb) {
                pmx4_ldg_x8(xp + col, xa, xb);
            });
        tot0 = fmaf(gw, acc0[0], tot0);
        tot1 = fmaf(gw, acc1[0], tot1);
        __syncwarp();
        ki = nki;
        p_idx = tok * top_k + ki;
    }
}

#if defined(PMX4_BF16_TC) && PMX4_BF16_TC == 1

static __device__ __forceinline__ u32 pmx4_f16x2_to_bf16x2_e2m1(u32 h) {
    u32 nz = ((h >> 1u) | h) & 0x20002000u;
    return (h & 0x80008000u) | (((h & 0x7E007E00u) >> 3u) + ((nz << 1u) - (nz >> 2u)));
}

static __device__ __forceinline__ void pmx4_e2m1x8_bf16(
    u32 q, u32& b0, u32& b1, u32& b2, u32& b3) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    u32 h0, h1, h2, h3;
    asm("{.reg .b8 x0, x1, x2, x3; mov.b32 {x0, x1, x2, x3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, x0; cvt.rn.f16x2.e2m1x2 %1, x1; "
        "cvt.rn.f16x2.e2m1x2 %2, x2; cvt.rn.f16x2.e2m1x2 %3, x3;}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(q));
    b0 = pmx4_f16x2_to_bf16x2_e2m1(h0);
    b1 = pmx4_f16x2_to_bf16x2_e2m1(h1);
    b2 = pmx4_f16x2_to_bf16x2_e2m1(h2);
    b3 = pmx4_f16x2_to_bf16x2_e2m1(h3);
#else
    auto cvt2 = [](u32 byte) -> u32 {
        return mma::f32x2_to_bf16x2(prim::from_e2m1(byte & 0xFu),
                                    prim::from_e2m1((byte >> 4u) & 0xFu));
    };
    b0 = cvt2(q & 0xFFu);
    b1 = cvt2((q >> 8u) & 0xFFu);
    b2 = cvt2((q >> 16u) & 0xFFu);
    b3 = cvt2(q >> 24u);
#endif
}

static __device__ __forceinline__ void pmx4_cp_x8_bf16(u16* dst, const mma::x_t* src) {
#if defined(X_BF16)
    *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#else
    float4 a = __ldg(reinterpret_cast<const float4*>(src));
    float4 b = __ldg(reinterpret_cast<const float4*>(src + 4u));
    *reinterpret_cast<uint4*>(dst) = make_uint4(
        mma::f32x2_to_bf16x2(a.x, a.y), mma::f32x2_to_bf16x2(a.z, a.w),
        mma::f32x2_to_bf16x2(b.x, b.y), mma::f32x2_to_bf16x2(b.z, b.w));
#endif
}

struct Pmx4Q8Pf {
    uint4 r0, r1, r2, r3;
};

static __device__ __forceinline__ void pmx4_ld_q8(
    const u8* q_ld, u64 q_rb4, u32 b, Pmx4Q8Pf& pf) {
    pf.r0 = pmx4_planar_ld_q(q_ld, b);
    pf.r1 = pmx4_planar_ld_q(q_ld + q_rb4, b);
    pf.r2 = pmx4_planar_ld_q(q_ld + (q_rb4 << 1u), b);
    pf.r3 = pmx4_planar_ld_q(q_ld + q_rb4 * 3ull, b);
}

static __device__ __forceinline__ void pmx4_st_q8(
    uint4 (*sm_q)[9], u32 r_ld, u32 b_ld, const Pmx4Q8Pf& pf) {
    sm_q[r_ld][b_ld] = pf.r0;
    sm_q[r_ld + 4u][b_ld] = pf.r1;
    sm_q[r_ld + 8u][b_ld] = pf.r2;
    sm_q[r_ld + 12u][b_ld] = pf.r3;
}

template <u32 NT, u32 X_STRIDE>
static __device__ __forceinline__ void pmx4_bf16_mma_words(
    uint4 w0, uint4 w8, float sc0, float sc8, const u16 (*sm_x)[X_STRIDE], u32 x_k0, u32 g, u32 t,
    u32 nr, float acc[NT][4]) {
    u32 sel = t | ((t + 4u) << 4u);
    u32 p0 = __byte_perm(w0.x, w8.x, sel), p1 = __byte_perm(w0.y, w8.y, sel);
    u32 p2 = __byte_perm(w0.z, w8.z, sel), p3 = __byte_perm(w0.w, w8.w, sel);
    u32 a0[4], a1[4];
    pmx4_e2m1x8_bf16(__byte_perm(p0, p1, 0x5410u), a0[0], a0[1], a0[2], a0[3]);
    pmx4_e2m1x8_bf16(__byte_perm(p2, p3, 0x5410u), a1[0], a1[1], a1[2], a1[3]);
    u32 x_t = x_k0 + (t << 1u);
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        u32 tr = (ti << 3u) + g;
        if (tr >= nr) tr = 0u;
        u32 b0[2] = {
            *reinterpret_cast<const u32*>(&sm_x[tr][x_t]),
            *reinterpret_cast<const u32*>(&sm_x[tr][x_t + 8u]),
        };
        mma::mma_bf16_m16n8k16(p, a0, b0);
        u32 b1[2] = {
            *reinterpret_cast<const u32*>(&sm_x[tr][x_t + 16u]),
            *reinterpret_cast<const u32*>(&sm_x[tr][x_t + 24u]),
        };
        mma::mma_bf16_m16n8k16(p, a1, b1);
        acc[ti][0] = fmaf(sc0, p[0], acc[ti][0]);
        acc[ti][1] = fmaf(sc0, p[1], acc[ti][1]);
        acc[ti][2] = fmaf(sc8, p[2], acc[ti][2]);
        acc[ti][3] = fmaf(sc8, p[3], acc[ti][3]);
    }
}

template <u32 NT>
static __device__ __forceinline__ void pmx4_bf16_tc_epilogue(
    float (*sm_out)[8][16], const u32* sm_rid, mma::y_t* out, const float ag[NT][4],
    const float au[NT][4], u32 n, u32 col_w, u32 nr, float lim, u32 warp, u32 lane, u32 g, u32 t) {
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 base_r = ti << 3u;
        u32 r_end = (nr > base_r) ? min(8u, nr - base_r) : 0u;
        if (r_end == 0u) break;
        u32 t0 = t << 1u;
        sm_out[warp][t0][g] = pmx4_swiglu(ag[ti][0], au[ti][0], lim);
        sm_out[warp][t0 + 1u][g] = pmx4_swiglu(ag[ti][1], au[ti][1], lim);
        sm_out[warp][t0][g + 8u] = pmx4_swiglu(ag[ti][2], au[ti][2], lim);
        sm_out[warp][t0 + 1u][g + 8u] = pmx4_swiglu(ag[ti][3], au[ti][3], lim);
        __syncwarp();
        for (u32 idx = lane; idx < r_end * 16u; idx += 32u) {
            u32 rr = idx >> 4u, cc = idx & 15u;
            mma::store_y(out, u64(sm_rid[base_r + rr]) * u64(n) + u64(col_w + cc),
                         sm_out[warp][rr][cc]);
        }
        __syncwarp();
    }
}

struct Pmx4TcPtrs {
    const u8 *qg, *qu, *sc;
    u64 q_rb;
    u32 k_blks, col_w;
    bool active;
};

static __device__ __forceinline__ Pmx4TcPtrs pmx4_tc_ptrs(
    const u8* wg, const u8* wu, u32 n, u32 k, u32 e, u32 stride, u32 offset, u32 col_cta, u32 warp,
    u32 r_ld, u32 g, u32 t) {
    u32 k_blks = k >> 5u;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks), q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    u32 col_w = col_cta + (warp << 4u);
    u64 row_q = u64(offset + col_w + r_ld) * q_rb;
    u64 row_s = u64(offset + col_w + g + ((t & 1u) << 3u)) * s_rb;
    const u8* sc_w = (t & 2u) ? wu : wg;
    return {wg + exp_off + row_q, wu + exp_off + row_q, sc_w + exp_off + q_exp + row_s,
            q_rb, k_blks, col_w, col_w < n};
}

template <u32 NT>
static __device__ __forceinline__ void pmx4_grp_bf16_tc_run(
    u16 (*sm_x)[264], uint4 (*sm_q)[9], float (*sm_out)[8][16], const u64* sm_xoff,
    const u32* sm_rid, const mma::x_t* x, const u8* wg, const u8* wu, mma::y_t* out, u32 n, u32 k,
    u32 e, u32 stride, u32 offset, u32 col_cta, u32 nr, float lim, u32 tid, u32 warp, u32 lane) {
    u32 g = lane >> 2u, t = lane & 3u, r_ld = lane >> 3u, b_ld = lane & 7u;
    Pmx4TcPtrs pt = pmx4_tc_ptrs(wg, wu, n, k, e, stride, offset, col_cta, warp, r_ld, g, t);
    u64 q_rb4 = pt.q_rb << 2u;
    float ag[NT][4], au[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        ag[ti][0] = ag[ti][1] = ag[ti][2] = ag[ti][3] = 0.0f;
        au[ti][0] = au[ti][1] = au[ti][2] = au[ti][3] = 0.0f;
    }
    Pmx4Q8Pf pf{};
    uint2 sc2 = make_uint2(0u, 0u);
    if (pt.active) {
        pmx4_ld_q8(pt.qg, q_rb4, b_ld, pf);
        sc2 = __ldg(reinterpret_cast<const uint2*>(pt.sc));
    }
    auto run_8 = [&](u32 sc_lo, u32 sc_hi, u32 base_t, float acc[NT][4]) {
        u32 sc_pair[2] = {sc_lo, sc_hi};
#pragma unroll
        for (u32 hi = 0u; hi < 2u; hi++) {
            u32 sc0_w = __shfl_sync(0xFFFFFFFFu, sc_pair[hi], (g << 2u) | base_t);
            u32 sc8_w = __shfl_sync(0xFFFFFFFFu, sc_pair[hi], (g << 2u) | (base_t + 1u));
#pragma unroll 1
            for (u32 s = 0u; s < 4u; s++) {
                u32 k4 = (hi << 2u) + s;
                float sc0 = pmx4_e8m0((sc0_w >> (s << 3u)) & 0xFFu);
                float sc8 = pmx4_e8m0((sc8_w >> (s << 3u)) & 0xFFu);
                pmx4_bf16_mma_words<NT, 264u>(
                    sm_q[g][k4], sm_q[g + 8u][k4], sc0, sc8, sm_x, k4 << 5u, g, t, nr, acc);
            }
        }
    };
#pragma unroll 1
    for (u32 b0 = 0u; b0 < pt.k_blks; b0 += 8u) {
        u32 k0 = b0 << 5u;
        for (u32 idx = tid; idx < nr * 32u; idx += PMX4_THREADS) {
            u32 r = idx >> 5u, c8 = (idx & 31u) << 3u;
            pmx4_cp_x8_bf16(&sm_x[r][c8], x + sm_xoff[r] + k0 + c8);
        }
        if (pt.active) pmx4_st_q8(sm_q, r_ld, b_ld, pf);
        prim::block_sync();
        if (pt.active) {
            pmx4_ld_q8(pt.qu, q_rb4, b0 + b_ld, pf);
            run_8(sc2.x, sc2.y, 0u, ag);
            __syncwarp();
            pmx4_st_q8(sm_q, r_ld, b_ld, pf);
            __syncwarp();
            uint2 nsc2 = sc2;
            if (b0 + 8u < pt.k_blks) {
                pmx4_ld_q8(pt.qg, q_rb4, b0 + 8u + b_ld, pf);
                nsc2 = __ldg(reinterpret_cast<const uint2*>(pt.sc + b0 + 8u));
            }
            run_8(sc2.x, sc2.y, 2u, au);
            sc2 = nsc2;
        }
        prim::block_sync();
    }
    if (!pt.active) return;
    pmx4_bf16_tc_epilogue<NT>(sm_out, sm_rid, out, ag, au, n, pt.col_w, nr, lim, warp, lane, g, t);
}

#if defined(PMX4_K16) && PMX4_K16 == 1
static __device__ __forceinline__ void pmx4_ld_q16_8rows(
    const u8* q_ld, u64 q_rb2, u32 b, Pmx4Q8Pf& pf) {
    pf.r0 = pmx4_planar_ld_q(q_ld, b);
    pf.r1 = pmx4_planar_ld_q(q_ld + q_rb2, b);
    pf.r2 = pmx4_planar_ld_q(q_ld + (q_rb2 << 1u), b);
    pf.r3 = pmx4_planar_ld_q(q_ld + q_rb2 * 3ull, b);
}

static __device__ __forceinline__ void pmx4_st_q16_8rows(
    uint4 (*sm_q)[16], u32 r_base, u32 r_ld, u32 b_ld, const Pmx4Q8Pf& pf) {
    u32 r0 = r_base + r_ld, r1 = r0 + 2u, r2 = r0 + 4u, r3 = r0 + 6u;
    sm_q[r0][b_ld ^ (r0 & 7u)] = pf.r0;
    sm_q[r1][b_ld ^ (r1 & 7u)] = pf.r1;
    sm_q[r2][b_ld ^ (r2 & 7u)] = pf.r2;
    sm_q[r3][b_ld ^ (r3 & 7u)] = pf.r3;
}

static __device__ __forceinline__ void pmx4_ld_st_q16_16rows(
    uint4 (*sm_q)[16], const u8* q_ld, u64 q_rb2, u64 q_rb8, u32 b, u32 r_ld, u32 b_ld) {
    Pmx4Q8Pf p0, p1;
    pmx4_ld_q16_8rows(q_ld, q_rb2, b, p0);
    pmx4_ld_q16_8rows(q_ld + q_rb8, q_rb2, b, p1);
    pmx4_st_q16_8rows(sm_q, 0u, r_ld, b_ld, p0);
    pmx4_st_q16_8rows(sm_q, 8u, r_ld, b_ld, p1);
}

template <u32 X_STRIDE>
static __device__ __forceinline__ void pmx4_run_k16_1t(
    const uint4 (*sm_q)[16], const u16 (*sm_x)[X_STRIDE], uint4 sc4, u32 base_t, u32 g, u32 t,
    u32 nr, float acc[1][4]) {
    u32 sc_words[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
#pragma unroll
    for (u32 wi = 0u; wi < 4u; wi++) {
        u32 sc0_w = __shfl_sync(0xFFFFFFFFu, sc_words[wi], (g << 2u) | base_t);
        u32 sc8_w = __shfl_sync(0xFFFFFFFFu, sc_words[wi], (g << 2u) | (base_t + 1u));
#pragma unroll 1
        for (u32 s = 0u; s < 4u; s++) {
            u32 k4 = (wi << 2u) + s, c_sw = k4 ^ (g & 7u);
            float sc0 = pmx4_e8m0((sc0_w >> (s << 3u)) & 0xFFu);
            float sc8 = pmx4_e8m0((sc8_w >> (s << 3u)) & 0xFFu);
            pmx4_bf16_mma_words<1u, X_STRIDE>(
                sm_q[g][c_sw], sm_q[g + 8u][c_sw], sc0, sc8, sm_x, k4 << 5u, g, t, nr, acc);
        }
    }
}

template <u32 NT>
static __device__ __forceinline__ void pmx4_grp_bf16_tc_k16(
    u16 (*sm_x)[520], uint4 (*sm_q)[16], float (*sm_out)[8][16], const u64* sm_xoff,
    const u32* sm_rid, const mma::x_t* x, const u8* wg, const u8* wu, mma::y_t* out, u32 n, u32 k,
    u32 e, u32 stride, u32 offset, u32 col_cta, u32 nr, float lim, u32 tid, u32 warp, u32 lane) {
    u32 g = lane >> 2u, t = lane & 3u, r_ld = lane >> 4u, b_ld = lane & 15u;
    Pmx4TcPtrs pt = pmx4_tc_ptrs(wg, wu, n, k, e, stride, offset, col_cta, warp, r_ld, g, t);
    u64 q_rb2 = pt.q_rb << 1u, q_rb8 = pt.q_rb << 3u;
    float ag[NT][4], au[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        ag[ti][0] = ag[ti][1] = ag[ti][2] = ag[ti][3] = 0.0f;
        au[ti][0] = au[ti][1] = au[ti][2] = au[ti][3] = 0.0f;
    }
    auto ld_x = [&](u32 base_r, u32 nri, u32 k0) {
        for (u32 idx = tid; idx < nri * 64u; idx += PMX4_THREADS) {
            u32 r = idx >> 6u, c8 = (idx & 63u) << 3u;
            pmx4_cp_x8_bf16(&sm_x[r][c8], x + sm_xoff[base_r + r] + k0 + c8);
        }
    };
    auto stage_q = [&](const u8* q_ld, u32 b, const Pmx4Q8Pf& pf0) {
        Pmx4Q8Pf pf1;
        pmx4_ld_q16_8rows(q_ld + q_rb8, q_rb2, b, pf1);
        pmx4_st_q16_8rows(sm_q, 0u, r_ld, b_ld, pf0);
        pmx4_st_q16_8rows(sm_q, 8u, r_ld, b_ld, pf1);
    };
    auto accum_tile = [&](float dst[4], uint4 sc4, u32 base_t, u32 nri) {
        float a1[1][4] = {{dst[0], dst[1], dst[2], dst[3]}};
        pmx4_run_k16_1t<520u>(sm_q, sm_x, sc4, base_t, g, t, nri, a1);
        dst[0] = a1[0][0]; dst[1] = a1[0][1]; dst[2] = a1[0][2]; dst[3] = a1[0][3];
    };
    if constexpr (NT <= 2u) {
        Pmx4Q8Pf pf0{};
        uint4 sc4 = make_uint4(0u, 0u, 0u, 0u);
        if (pt.active) {
            pmx4_ld_q16_8rows(pt.qg, q_rb2, b_ld, pf0);
            sc4 = __ldg(reinterpret_cast<const uint4*>(pt.sc));
        }
#pragma unroll 1
        for (u32 b0 = 0u; b0 < pt.k_blks; b0 += 16u) {
            u32 k0 = b0 << 5u;
            u32 n0 = (NT == 1u) ? nr : 8u;
            ld_x(0u, n0, k0);
            if (pt.active) stage_q(pt.qg, b0 + b_ld, pf0);
            prim::block_sync();
            if constexpr (NT == 1u) {
                if (pt.active) {
                    pmx4_ld_q16_8rows(pt.qu, q_rb2, b0 + b_ld, pf0);
                    pmx4_run_k16_1t<520u>(sm_q, sm_x, sc4, 0u, g, t, nr, ag);
                    __syncwarp();
                    stage_q(pt.qu, b0 + b_ld, pf0);
                    __syncwarp();
                    uint4 nsc4 = sc4;
                    if (b0 + 16u < pt.k_blks) {
                        pmx4_ld_q16_8rows(pt.qg, q_rb2, b0 + 16u + b_ld, pf0);
                        nsc4 = __ldg(reinterpret_cast<const uint4*>(pt.sc + b0 + 16u));
                    }
                    pmx4_run_k16_1t<520u>(sm_q, sm_x, sc4, 2u, g, t, nr, au);
                    sc4 = nsc4;
                }
            } else {
                u32 nr1 = nr - 8u;
                if (pt.active) accum_tile(ag[0], sc4, 0u, 8u);
                prim::block_sync();
                ld_x(8u, nr1, k0);
                prim::block_sync();
                if (pt.active) {
                    pmx4_ld_q16_8rows(pt.qu, q_rb2, b0 + b_ld, pf0);
                    accum_tile(ag[1], sc4, 0u, nr1);
                    __syncwarp();
                    stage_q(pt.qu, b0 + b_ld, pf0);
                    __syncwarp();
                    accum_tile(au[1], sc4, 2u, nr1);
                }
                prim::block_sync();
                ld_x(0u, 8u, k0);
                prim::block_sync();
                if (pt.active) {
                    uint4 nsc4 = sc4;
                    if (b0 + 16u < pt.k_blks) {
                        pmx4_ld_q16_8rows(pt.qg, q_rb2, b0 + 16u + b_ld, pf0);
                        nsc4 = __ldg(reinterpret_cast<const uint4*>(pt.sc + b0 + 16u));
                    }
                    accum_tile(au[0], sc4, 2u, 8u);
                    sc4 = nsc4;
                }
            }
            prim::block_sync();
        }
    } else {
#pragma unroll 1
        for (u32 b0 = 0u; b0 < pt.k_blks; b0 += 16u) {
            u32 k0 = b0 << 5u, last_ti = 0u;
            uint4 sc4 = pt.active ? __ldg(reinterpret_cast<const uint4*>(pt.sc + b0))
                                  : make_uint4(0u, 0u, 0u, 0u);
            if (pt.active) pmx4_ld_st_q16_16rows(sm_q, pt.qg, q_rb2, q_rb8, b0 + b_ld, r_ld, b_ld);
#pragma unroll
            for (u32 ti = 0u; ti < NT; ti++) {
                u32 base_r = ti << 3u, nri = (nr > base_r) ? min(8u, nr - base_r) : 0u;
                if (nri == 0u) break;
                last_ti = ti;
                ld_x(base_r, nri, k0);
                prim::block_sync();
                if (pt.active) accum_tile(ag[ti], sc4, 0u, nri);
                if (base_r + 8u < nr) prim::block_sync();
            }
            if (pt.active) {
                __syncwarp();
                pmx4_ld_st_q16_16rows(sm_q, pt.qu, q_rb2, q_rb8, b0 + b_ld, r_ld, b_ld);
                __syncwarp();
            }
#pragma unroll
            for (u32 step = 0u; step < NT; step++) {
                u32 ti = NT - 1u - step, base_r = ti << 3u;
                if (base_r >= nr) continue;
                u32 nri = min(8u, nr - base_r);
                if (ti != last_ti) {
                    prim::block_sync();
                    ld_x(base_r, nri, k0);
                    prim::block_sync();
                }
                if (pt.active) accum_tile(au[ti], sc4, 2u, nri);
            }
            prim::block_sync();
        }
    }
    if (!pt.active) return;
    pmx4_bf16_tc_epilogue<NT>(sm_out, sm_rid, out, ag, au, n, pt.col_w, nr, lim, warp, lane, g, t);
}

static __device__ __forceinline__ void pmx4_grp_bf16_tc_dispatch(
    u16 (*sm_x)[520], uint4 (*sm_q)[16], float (*sm_out)[8][16], const u64* sm_xoff,
    const u32* sm_rid, const mma::x_t* x, const u8* wg, const u8* wu, mma::y_t* out, u32 n, u32 k,
    u32 e, u32 stride, u32 offset, u32 col_cta, u32 nr, float lim, u32 tid, u32 warp, u32 lane) {
    if (nr <= 8u) {
        pmx4_grp_bf16_tc_k16<1u>(sm_x, sm_q, sm_out, sm_xoff, sm_rid, x, wg, wu, out, n, k, e,
                                 stride, offset, col_cta, nr, lim, tid, warp, lane);
    } else if (nr <= 16u) {
        pmx4_grp_bf16_tc_k16<2u>(sm_x, sm_q, sm_out, sm_xoff, sm_rid, x, wg, wu, out, n, k, e,
                                 stride, offset, col_cta, nr, lim, tid, warp, lane);
    } else {
        pmx4_grp_bf16_tc_k16<4u>(sm_x, sm_q, sm_out, sm_xoff, sm_rid, x, wg, wu, out, n, k, e,
                                 stride, offset, col_cta, nr, lim, tid, warp, lane);
    }
}
#else
static __device__ __forceinline__ void pmx4_grp_bf16_tc_dispatch(
    u16 (*sm_x)[264], uint4 (*sm_q)[9], float (*sm_out)[8][16], const u64* sm_xoff,
    const u32* sm_rid, const mma::x_t* x, const u8* wg, const u8* wu, mma::y_t* out, u32 n, u32 k,
    u32 e, u32 stride, u32 offset, u32 col_cta, u32 nr, float lim, u32 tid, u32 warp, u32 lane) {
#pragma unroll 1
    for (u32 r0 = 0u; r0 < nr; r0 += 16u) {
        u32 nri = min(16u, nr - r0);
        if (nri <= 8u) {
            pmx4_grp_bf16_tc_run<1u>(sm_x, sm_q, sm_out, sm_xoff + r0, sm_rid + r0, x, wg, wu, out,
                                     n, k, e, stride, offset, col_cta, nri, lim, tid, warp, lane);
        } else {
            pmx4_grp_bf16_tc_run<2u>(sm_x, sm_q, sm_out, sm_xoff + r0, sm_rid + r0, x, wg, wu, out,
                                     n, k, e, stride, offset, col_cta, nri, lim, tid, warp, lane);
        }
        if (r0 + 16u < nr) prim::block_sync();
    }
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 5
static __device__ __forceinline__ void pmx4_tc_red8(
    mma::y_t* out, u64 base, float v, u32 g, bool active) {
#if defined(Y_BF16)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float v1 = __shfl_down_sync(0xFFFFFFFFu, v, 4u);
    u32 p0 = mma::f32x2_to_bf16x2(v, v1);
    u32 p1 = __shfl_down_sync(0xFFFFFFFFu, p0, 8u);
    u32 p2 = __shfl_down_sync(0xFFFFFFFFu, p0, 16u);
    u32 p3 = __shfl_down_sync(0xFFFFFFFFu, p1, 16u);
    if (g == 0u && active) pmx4_red_bf16_v4(reinterpret_cast<u16*>(out) + base, p0, p1, p2, p3);
#else
#error "pmx4_tc_red8 with Y_BF16 requires sm_90+"
#endif
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float v1 = __shfl_down_sync(0xFFFFFFFFu, v, 4u);
    float v2 = __shfl_down_sync(0xFFFFFFFFu, v, 8u);
    float v3 = __shfl_down_sync(0xFFFFFFFFu, v, 12u);
    if ((g == 0u || g == 4u) && active) {
        pmx4_red_f32_v4(reinterpret_cast<float*>(out) + base + u64(g), v, v1, v2, v3);
    }
#else
    if (active) {
        float* dst = reinterpret_cast<float*>(out) + base + u64(g);
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(dst), "f"(v) : "memory");
    }
#endif
#endif
}

static __device__ __forceinline__ void pmx4_dgrp_bf16_tc_run(
    const uint4* sm_q, const u8* sm_s, const u16 (*sm_x)[584], const u32* sm_tok,
    const float* sm_gw, mma::y_t* out, u32 n, u32 k_blks, u32 col_w, u32 nr, u32 lane) {
    if (nr <= 2u) {
        auto ld_bf16 = [&](u32 r, u32 col, float4& xa, float4& xb) {
            uint4 h = *reinterpret_cast<const uint4*>(&sm_x[r][col]);
            xa = make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                             __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
            xb = make_float4(__uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
                             __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u));
        };
        if (nr == 1u) {
            pmx4_dgrp_simt<1u>(sm_q, sm_s, sm_tok, sm_gw, out, n, k_blks, col_w, 16u, lane, ld_bf16);
        } else {
            pmx4_dgrp_simt<2u>(sm_q, sm_s, sm_tok, sm_gw, out, n, k_blks, col_w, 16u, lane, ld_bf16);
        }
        return;
    }
    u32 g = lane >> 2u, t = lane & 3u;
    u32 row_g = g * k_blks, row_g8 = (g + 8u) * k_blks;
    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll 1
    for (u32 kb = 0u; kb < k_blks; kb++) {
        float sc0 = pmx4_e8m0(sm_s[row_g + kb]);
        float sc8 = pmx4_e8m0(sm_s[row_g8 + kb]);
        pmx4_bf16_mma_words<1u, 584u>(
            sm_q[row_g + kb], sm_q[row_g8 + kb], sc0, sc8, sm_x, kb << 5u, g, t, nr, acc);
    }
    u32 tok0 = t << 1u, tok1 = tok0 + 1u;
    bool a0 = tok0 < nr, a1 = tok1 < nr;
    float gw0 = a0 ? sm_gw[tok0] : 0.0f, gw1 = a1 ? sm_gw[tok1] : 0.0f;
    u64 b0 = a0 ? (u64(sm_tok[tok0]) * u64(n) + u64(col_w)) : 0ull;
    u64 b1 = a1 ? (u64(sm_tok[tok1]) * u64(n) + u64(col_w)) : 0ull;
    pmx4_tc_red8(out, b0, acc[0][0] * gw0, g, a0);
    pmx4_tc_red8(out, b0 + 8ull, acc[0][2] * gw0, g, a0);
    pmx4_tc_red8(out, b1, acc[0][1] * gw1, g, a1);
    pmx4_tc_red8(out, b1 + 8ull, acc[0][3] * gw1, g, a1);
}
#endif

#endif

#endif
