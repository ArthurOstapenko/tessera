// Blackwell M=5..16 fused MXFP8 SwiGLU verify matmul kernel.
#include "verify.cu"
#if defined(TESSERA_CUDA)
#ifndef MV_SG_MID_BF16
#define MV_SG_MID_BF16 0
#endif
#ifndef MV_SG_FUSED
#define MV_SG_FUSED 0
#endif
#ifndef MV_SG_FMA_BLK
#if defined(X_BF16)
#define MV_SG_FMA_BLK ((20 / MV_FMA_WARPS) < 2 ? 2 : (20 / MV_FMA_WARPS))
#elif MV_FMA_M >= 7 && MV_FMA_WARPS >= 5
#define MV_SG_FMA_BLK (MV_FMA_WARPS == 5 ? 3 : 2)
#else
#define MV_SG_FMA_BLK ((20 / MV_FMA_WARPS) < 2 ? 2 : ((20 / MV_FMA_WARPS) > 4 ? 4 : (20 / MV_FMA_WARPS)))
#endif
#endif
namespace {
#if MV_BLACKWELL
TESSERA_FN float mv_r_bf16(float v) {
    return __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
}
TESSERA_FN float mv_swiglu_apply(float gv, float uv, float clamp_lim) {
#if (MV_SG_MID_BF16 & 1)
    gv = mv_r_bf16(gv);
#endif
    if (clamp_lim > 0.0f) {
        gv = fminf(gv, clamp_lim);
#if (MV_SG_MID_BF16 & 8)
        gv = mv_r_bf16(gv);
#endif
    }
    float sg = gv / (1.0f + expf(-gv));
#if (MV_SG_MID_BF16 & 2)
    sg = mv_r_bf16(sg);
#endif
#if (MV_SG_MID_BF16 & 4)
    uv = mv_r_bf16(uv);
#endif
    if (clamp_lim > 0.0f) {
        uv = fmaxf(fminf(uv, clamp_lim), -clamp_lim);
#if (MV_SG_MID_BF16 & 16)
        uv = mv_r_bf16(uv);
#endif
    }
    return sg * uv;
}
#if MV_FMA_M > 0
template <u32 M, u32 W>
TESSERA_FN void mv_fma_swiglu_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w_gate,
                                  const u8* __restrict__ w_up, mma::y_t* __restrict__ out,
                                  u32 m, u32 n, u32 k, float clamp_lim) {
    (void)m;
    __shared__ float pg[M][W], pu[M][W];
    u32 row = blockIdx.x, warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    if (row >= n) return;
    u32 chunks = k >> 9u;
    u64 pol = mv_evict_pol();
    float ag[M], au[M];
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }
#if MV_PLANAR
    u64 c_off = 128ull + u64(row) * u64(k) + u64(lane << 4u);
    u64 s_off = u64(row) * u64(k >> 5u) + u64(lane >> 1u);
    const u8 *cg = w_gate + c_off, *sg = mv_planar_scales(w_gate) + s_off;
    const u8 *cu = w_up + c_off, *su = mv_planar_scales(w_up) + s_off;
    uint4 qg, qu;
    u32 eg, eu;
    auto load = [&](u32 ch) {
        qg = mv_ld_evict4(cg + (u64(ch) << 9u), pol);
        eg = __ldg(sg + (u64(ch) << 4u));
        qu = mv_ld_evict4(cu + (u64(ch) << 9u), pol);
        eu = __ldg(su + (u64(ch) << 4u));
    };
    if (MV_EARLY && warp < chunks) load(warp);
    TESSERA_PDL();
    if (!MV_EARLY && warp < chunks) load(warp);
    for (u32 ch = warp; ch < chunks; ch += W) {
        uint4 cqg = qg, cqu = qu;
        u32 ceg = eg, ceu = eu;
        if (ch + W < chunks) load(ch + W);
        u64 col = (u64(ch) << 9u) + u64(lane << 4u);
        float fg = mv_e8m0_f32(ceg), fu = mv_e8m0_f32(ceu);
#if defined(X_BF16)
        mv_fma_accum8_gu<M>(ag, au, x, col, k, cqg.x, cqg.y, fg, cqu.x, cqu.y, fu);
        mv_fma_accum8_gu<M>(ag, au, x, col + 8u, k, cqg.z, cqg.w, fg, cqu.z, cqu.w, fu);
#else
#pragma unroll 1
        for (u32 h = 0u; h < 2u; h++) {
            u32 g0 = (h == 0u) ? cqg.x : cqg.z, g1 = (h == 0u) ? cqg.y : cqg.w;
            u32 u0 = (h == 0u) ? cqu.x : cqu.z, u1 = (h == 0u) ? cqu.y : cqu.w;
            mv_fma_accum8_gu<M>(ag, au, x, col + u64(h << 3u), k, g0, g1, fg, u0, u1, fu);
        }
#endif
    }
#else
    __shared__ __align__(16) u32 sm_buf[W][136];
    u64 row_off = u64(row) * (u64(k >> 5u) * 33ull);
    const u8 *wg_a = w_gate + row_off, *wu_a = w_up + row_off;
    u32 b_off0 = (lane >> 2u) * 33u, q_off0 = b_off0 + 1u + ((lane & 3u) << 3u);
    u32 w0_idx = q_off0 >> 2u, sh = (q_off0 & 3u) << 3u;
    uint4 cur0, cur1;
    auto pref = [&](const u8* base, u32 ch) {
        const u8* p = base + u64(ch) * 528ull;
        cur0 = mv_ld_evict4(p + (lane << 4u), pol);
        if (lane == 0u) cur1 = mv_ld_evict4(p + 512u, pol);
    };
    if (MV_EARLY && warp < chunks) pref(wg_a, warp);
    TESSERA_PDL();
    if (!MV_EARLY && warp < chunks) pref(wg_a, warp);
    for (u32 ch = warp; ch < chunks; ch += W) {
        *reinterpret_cast<uint4*>(sm_buf[warp] + (lane << 2u)) = cur0;
        if (lane == 0u) *reinterpret_cast<uint4*>(sm_buf[warp] + 128u) = cur1;
        __syncwarp();
        pref(wu_a, ch);
        const u8* sm8 = reinterpret_cast<const u8*>(sm_buf[warp]);
        u64 col0 = (u64(ch) << 9u) + u64(lane << 3u);
#pragma unroll 1
        for (u32 step = 0u; step < 2u; step++) {
            float sc = mv_e8m0_f32(sm8[b_off0 + step * 264u]);
            uint2 qw = mv_fma_ld_sm2(sm_buf[warp], w0_idx + step * 66u, sh);
            mv_fma_accum8<M>(ag, x, col0 + u64(step << 8u), k, qw.x, qw.y, sc);
        }
        __syncwarp();
        *reinterpret_cast<uint4*>(sm_buf[warp] + (lane << 2u)) = cur0;
        if (lane == 0u) *reinterpret_cast<uint4*>(sm_buf[warp] + 128u) = cur1;
        __syncwarp();
        if (ch + W < chunks) pref(wg_a, ch + W);
#pragma unroll 1
        for (u32 step = 0u; step < 2u; step++) {
            float sc = mv_e8m0_f32(sm8[b_off0 + step * 264u]);
            uint2 qw = mv_fma_ld_sm2(sm_buf[warp], w0_idx + step * 66u, sh);
            mv_fma_accum8<M>(au, x, col0 + u64(step << 8u), k, qw.x, qw.y, sc);
        }
        __syncwarp();
    }
#endif
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        float wsg = mv_fma_warp_sum(ag[r]), wsu = mv_fma_warp_sum(au[r]);
        if (lane == 0u) {
            pg[r][warp] = wsg;
            pu[r][warp] = wsu;
        }
    }
    prim::block_sync();
    if (threadIdx.x >= M) return;
    u32 r = threadIdx.x;
    float gv = 0.0f, uv = 0.0f;
#pragma unroll
    for (u32 wi = 0u; wi < W; wi++) {
        gv += pg[r][wi];
        uv += pu[r][wi];
    }
    if (!isfinite(gv)) gv = mv_fma_row_dot_f64(x, w_gate, r, row, k);
    if (!isfinite(uv)) uv = mv_fma_row_dot_f64(x, w_up, r, row, k);
    mma::store_y(out, u64(r) * u64(n) + u64(row), mv_swiglu_apply(gv, uv, clamp_lim));
}
#elif MV_SG_FUSED && MV_K512
template <u32 NT>
TESSERA_FN void mv_swiglu_fused_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w_gate,
                                    const u8* __restrict__ w_up, mma::y_t* __restrict__ out,
                                    u32 m, u32 n, u32 k, float clamp_lim) {
    constexpr u32 M_PAD = NT * 8u;
    __shared__ MvSmem<M_PAD, false> sm;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 r_base = warp << 2u, nblk = k >> 5u, nchunks = k >> 9u, n0 = blockIdx.x << 4u;
#if MV_PLANAR
    const u8 *wgc = w_gate + 128ull, *wgs = mv_planar_scales(w_gate);
    const u8 *wuc = w_up + 128ull, *wus = mv_planar_scales(w_up);
#else
    u64 row_bytes = u64(nblk) * 33ull, w_total = u64(n) * row_bytes;
    u8 ph_dummy = 0u;
#endif
    u64 pol = mv_evict_pol();
    const mma::x_t* x_row[NT];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) x_row[ti] = x + u64((ti << 3u) + g) * u64(k) + u64(t << 2u);
    float acc_g[NT][4], acc_u[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        acc_g[ti][0] = acc_g[ti][1] = acc_g[ti][2] = acc_g[ti][3] = 0.0f;
        acc_u[ti][0] = acc_u[ti][1] = acc_u[ti][2] = acc_u[ti][3] = 0.0f;
    }
    uint4 cur_g[5], cur_u[5];
    auto load_pair = [&](u32 ch) {
#if MV_PLANAR
        mv_load_wp(wgc, wgs, n0, r_base, n, k, nblk, ch, nchunks, lane, pol, cur_g);
        mv_load_wp(wuc, wus, n0, r_base, n, k, nblk, ch, nchunks, lane, pol, cur_u);
#else
        mv_load_w(w_gate, n0, r_base, n, nblk, row_bytes, w_total, ch, nchunks, lane, pol, cur_g, ph_dummy);
        mv_load_w(w_up, n0, r_base, n, nblk, row_bytes, w_total, ch, nchunks, lane, pol, cur_u, ph_dummy);
#endif
    };
    auto st_w = [&](u32 buf, const uint4 cur[5]) {
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + r][lane << 2u]) = cur[r];
        if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw[buf][r_base + lane][128u]) = cur[4];
    };
    auto get_fa = [&](const u32* sw0, const u32* sw1, u32 blk, u32 (&fa)[4], u32& sa) {
        u32 bidx = (warp << 2u) + blk;
#if MV_PLANAR
        sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[512u + bidx]);
        u32 w0 = (bidx << 3u) + t;
        fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u];
#else
        u32 off = blk * 33u;
        sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[warp * 132u + off]);
        u32 w0 = warp * 33u + ((off + 1u) >> 2u) + t;
        if (blk == 0u) mv_load_fa512<8u>(sw0, sw1, w0, fa);
        else if (blk == 1u) mv_load_fa512<16u>(sw0, sw1, w0, fa);
        else if (blk == 2u) mv_load_fa512<24u>(sw0, sw1, w0, fa);
        else mv_load_fa512<0u>(sw0, sw1, w0, fa);
#endif
    };
    if (MV_EARLY && nchunks > 0u) load_pair(0u);
    TESSERA_PDL();
    if (!MV_EARLY && nchunks > 0u) load_pair(0u);
#pragma unroll 1
    for (u32 ch = 0u; ch < nchunks; ch++) {
        st_w(0u, cur_g);
        st_w(1u, cur_u);
        prim::block_sync();
        if (ch + 1u < nchunks) load_pair(ch + 1u);
        const u32 *sg0 = sm.sw[0][g], *sg1 = sm.sw[0][g + 8u];
        const u32 *su0 = sm.sw[1][g], *su1 = sm.sw[1][g + 8u];
        u32 ch_blk = ch << 4u;
#pragma unroll
        for (u32 blk = 0u; blk < 4u; blk++) {
            u32 kb = (ch_blk + (warp << 2u) + blk) << 5u;
            u32 fb[NT][2], sb[NT], uam32[NT];
            bool any_inf;
            mv_quant_x<NT>(x_row, m, kb, g, fb, sb, uam32, any_inf);
            u32 fag[4], sag, fau[4], sau;
            get_fa(sg0, sg1, blk, fag, sag);
            get_fa(su0, su1, blk, fau, sau);
            mv_mma_issue<NT>(fag, sag, fb, sb, uam32, any_inf, x, m, k, kb, g, t, acc_g);
            mv_mma_issue<NT>(fau, sau, fb, sb, uam32, any_inf, x, m, k, kb, g, t, acc_u);
        }
        if (ch + 1u < nchunks) prim::block_sync();
    }
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = (ti << 3u) + (t << 1u);
        sm.red[warp][tr][g] = acc_g[ti][0]; sm.red[warp][tr + 1u][g] = acc_g[ti][1];
        sm.red[warp][tr][g + 8u] = acc_g[ti][2]; sm.red[warp][tr + 1u][g + 8u] = acc_g[ti][3];
    }
    prim::block_sync();
    u32 col = tid & 15u, tr0 = tid >> 4u, gc = n0 + col;
    float gv[NT];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = tr0 + (ti << 3u);
        gv[ti] = (tr < m && gc < n) ? mv_red_sum(sm, tr, col) : 0.0f;
    }
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = (ti << 3u) + (t << 1u);
        sm.red[warp][tr][g] = acc_u[ti][0]; sm.red[warp][tr + 1u][g] = acc_u[ti][1];
        sm.red[warp][tr][g + 8u] = acc_u[ti][2]; sm.red[warp][tr + 1u][g + 8u] = acc_u[ti][3];
    }
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = tr0 + (ti << 3u);
        if (tr < m && gc < n) {
            float uv = mv_red_sum(sm, tr, col);
            mma::store_y(out, u64(tr) * u64(n) + u64(gc), mv_swiglu_apply(gv[ti], uv, clamp_lim));
        }
    }
}
#else
template <u32 NT>
TESSERA_FN void mv_swiglu_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w_gate,
                              const u8* __restrict__ w_up, mma::y_t* __restrict__ out,
                              float* __restrict__ part, u32* __restrict__ cnt,
                              u32 m, u32 n, u32 k, u32 ks, float clamp_lim) {
    constexpr u32 M_PAD = NT * 8u;
    constexpr bool ONE_CH = (MV_K512 != 0) && (MV_ONE_CHUNK != 0);
    __shared__ MvSmem<M_PAD, ONE_CH> sm; __shared__ u32 is_last;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 nb_tiles = (n + MV_BN - 1u) >> 4u;
    u32 half_blocks = nb_tiles * ks;
    u32 half = blockIdx.x / half_blocks;
    u32 rem = blockIdx.x - half * half_blocks;
    u32 ob = rem % nb_tiles, p = rem / nb_tiles, n0 = ob << 4u;
    const u8* w = (half == 0u) ? w_gate : w_up;
    u32 nchunks = ((k >> 5u) + 15u) >> 4u;
    u32 ch0 = (ks > 1u) ? u32((u64(p) * u64(nchunks)) / u64(ks)) : 0u;
    u32 ch1 = (ks > 1u) ? u32((u64(p + 1u) * u64(nchunks)) / u64(ks)) : nchunks;
    mv_accum_tile<NT, ONE_CH>(sm, x, w, n0, n, m, k, ch0, ch1, p, warp, lane, g, t);
    u64 tile_elems = u64(m) << 4u;
    u64 ob_base = u64(ob) * u64(2u * ks) * tile_elems;
    u64 p_base = ob_base + u64(half * ks + p) * tile_elems;
    if (!mv_split_last<NT>(sm, part, cnt, p_base, ob, 2u * ks, m, tid, is_last)) return;
    constexpr u32 GRP_T = NT * 32u, NGRP = MV_THREADS / GRP_T;
    u32 grp = tid / GRP_T, ltid = tid % GRP_T, tr = ltid >> 2u, c4 = (ltid & 3u) << 2u;
    float4 gs = make_float4(0.0f, 0.0f, 0.0f, 0.0f), us = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tr < m) {
        const float* pb_g = part + ob_base + (u64(tr) << 4u) + u64(c4);
        const float* pb_u = pb_g + u64(ks) * tile_elems;
        for (u32 sp = grp; sp < ks; sp += NGRP) {
            float4 vg = mv_ld_cg4(pb_g + u64(sp) * tile_elems);
            float4 vu = mv_ld_cg4(pb_u + u64(sp) * tile_elems);
            gs.x += vg.x; gs.y += vg.y; gs.z += vg.z; gs.w += vg.w;
            us.x += vu.x; us.y += vu.y; us.z += vu.z; us.w += vu.w;
        }
    }
    auto st_red = [&](u32 slot, float4 v) {
        if (tr < m) {
            sm.red[slot][tr][c4] = v.x;
            sm.red[slot][tr][c4 + 1u] = v.y;
            sm.red[slot][tr][c4 + 2u] = v.z;
            sm.red[slot][tr][c4 + 3u] = v.w;
        }
    };
    auto sum_red = [&](u32 base, float dst[4]) {
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            float acc = sm.red[base][tr][c4 + j];
#pragma unroll
            for (u32 gi = 1u; gi < NGRP; gi++) acc += sm.red[base + gi][tr][c4 + j];
            dst[j] = acc;
        }
    };
    st_red(grp, gs);
    float g4[4], u4[4];
    if constexpr (NGRP == 2u) {
        st_red(grp + 2u, us);
        prim::block_sync();
        if (grp == 0u && tr < m) {
            sum_red(0u, g4);
            sum_red(2u, u4);
        }
    } else {
        prim::block_sync();
        if (grp == 0u && tr < m) sum_red(0u, g4);
        prim::block_sync();
        st_red(grp, us);
        prim::block_sync();
        if (grp == 0u && tr < m) sum_red(0u, u4);
    }
    if (grp == 0u && tr < m) {
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 gcj = n0 + c4 + j;
            if (gcj < n) {
                mma::store_y(out, u64(tr) * u64(n) + u64(gcj), mv_swiglu_apply(g4[j], u4[j], clamp_lim));
            }
        }
    }
}
#endif
#endif
}  // namespace
#if MV_FMA_M > 0
extern "C" __global__ __launch_bounds__(MV_FMA_THREADS, MV_SG_FMA_BLK) void MV_NAME(verify_swiglu_m8_fused)(
    const mma::x_t* __restrict__ x, const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up, mma::y_t* __restrict__ out,
    u32 m, u32 n, u32 k, float clamp_lim) {
    MV_BODY((mv_fma_swiglu_run<MV_FMA_M, MV_FMA_WARPS>(x, w_gate, w_up, out, m, n, k, clamp_lim)),
            ((void)x, (void)w_gate, (void)w_up, (void)out, (void)m, (void)n, (void)k, (void)clamp_lim));
}
#elif MV_SG_FUSED && MV_K512
#define MV_SGF_DEF(NAME, NT, BLK) extern "C" __global__ __launch_bounds__(MV_THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w_gate, const u8* __restrict__ w_up, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, float clamp_lim) { MV_BODY((mv_swiglu_fused_run<NT>(x, w_gate, w_up, out, m, n, k, clamp_lim)), ((void)x, (void)w_gate, (void)w_up, (void)out, (void)m, (void)n, (void)k, (void)clamp_lim)); }
MV_SGF_DEF(MV_NAME(verify_swiglu_m8_fused), 1u, MV_M8_BLK)
MV_SGF_DEF(MV_NAME(verify_swiglu_m16_fused), 2u, MV_M16_BLK)
#undef MV_SGF_DEF
#else
#define MV_SG_DEF(NAME, NT, BLK) extern "C" __global__ __launch_bounds__(MV_THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w_gate, const u8* __restrict__ w_up, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 ks, float* __restrict__ part, u32* __restrict__ cnt, float clamp_lim) { MV_BODY((mv_swiglu_run<NT>(x, w_gate, w_up, out, part, cnt, m, n, k, ks, clamp_lim)), ((void)x, (void)w_gate, (void)w_up, (void)out, (void)m, (void)n, (void)k, (void)ks, (void)part, (void)cnt, (void)clamp_lim)); }
MV_SG_DEF(MV_NAME(verify_swiglu_m8), 1u, MV_SK_M8_BLK)
MV_SG_DEF(MV_NAME(verify_swiglu_m16), 2u, MV_SK_M16_BLK)
#undef MV_SG_DEF
#endif
#undef MV_BODY
#endif
