// 256-thread BK=128 mHC post-rms and post-rms-pre CUDA kernels.

#include <tessera/1/core>
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include "mhc_common.cuh"

#if defined(TESSERA_CUDA)

using namespace tessera;

#define MHC_PRE_BK128_THREADS 256u
#if defined(MHC_POST_RMS_MIN_BLOCKS)
#define MHC_PRE_BK128_BOUNDS __launch_bounds__(MHC_PRE_BK128_THREADS, MHC_POST_RMS_MIN_BLOCKS)
#else
#define MHC_PRE_BK128_BOUNDS __launch_bounds__(MHC_PRE_BK128_THREADS)
#endif

namespace {
TESSERA_FN u64 bk128_keep_pol() {
#if defined(MHC_STREAM) && MHC_STREAM >= 2 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}
TESSERA_FN uint4 bk128_ld_pre(const void* p) {
#if defined(MHC_STREAM) && MHC_STREAM >= 2
    return __ldcs(reinterpret_cast<const uint4*>(p));
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}
TESSERA_FN void bk128_st_p1(void* p, uint4 v, u64 keep_pol) {
#if defined(MHC_STREAM) && MHC_STREAM >= 2 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(keep_pol) : "memory");
#else
    (void)keep_pol;
    *reinterpret_cast<uint4*>(p) = v;
#endif
}
TESSERA_FN void bk128_st_p2(void* p, uint4 v) {
#if defined(MHC_STREAM) && MHC_STREAM >= 2
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}
template <bool Stream2 = true>
TESSERA_FN void bk128_norm_wr(u16* p, uint4 vu, float4 gl, float4 gh, float inv) {
    float4 vl = mhc_u2_f4(vu.x, vu.y), vh = mhc_u2_f4(vu.z, vu.w);
    uint2 lo = mhc_f4_u2(make_float4(vl.x * inv * gl.x, vl.y * inv * gl.y, vl.z * inv * gl.z, vl.w * inv * gl.w));
    uint2 hi = mhc_f4_u2(make_float4(vh.x * inv * gh.x, vh.y * inv * gh.y, vh.z * inv * gh.z, vh.w * inv * gh.w));
    uint4 ov = make_uint4(lo.x, lo.y, hi.x, hi.y);
    if constexpr (Stream2) bk128_st_p2(p, ov);
    else *reinterpret_cast<uint4*>(p) = ov;
}
template <bool PreMix>
TESSERA_FN void bk128_mix8(
    uint4 yu, uint4 h0, uint4 h1, uint4 h2, uint4 h3,
    u16* op, u64 dim, const float* sc, const float* sp,
    u32* sx_slot, const float* sp_pre, u16* opp,
    u64 keep_pol, float& hss_out, float& pss_out) {
    float4 yl = mhc_u2_f4(yu.x, yu.y);
    float4 h0l = mhc_u2_f4(h0.x, h0.y), h1l = mhc_u2_f4(h1.x, h1.y);
    float4 h2l = mhc_u2_f4(h2.x, h2.y), h3l = mhc_u2_f4(h3.x, h3.y);
    float4 pl = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint2 lo_s[4];
#pragma unroll
    for (u32 s = 0u; s < 4u; s++) {
        float pi = sp[s], c0 = sc[s * 4u], c1 = sc[s * 4u + 1u], c2 = sc[s * 4u + 2u], c3 = sc[s * 4u + 3u];
        float4 ol = mhc_lin4(h0l, h1l, h2l, h3l, c0, c1, c2, c3);
        ol = make_float4(fmaf(pi, yl.x, ol.x), fmaf(pi, yl.y, ol.y), fmaf(pi, yl.z, ol.z), fmaf(pi, yl.w, ol.w));
        uint2 lo = mhc_f4_u2(ol);
        lo_s[s] = lo;
        float4 ml = mhc_u2_f4(lo.x, lo.y);
        hss_out = fmaf(ml.x, ml.x, fmaf(ml.y, ml.y, fmaf(ml.z, ml.z, fmaf(ml.w, ml.w, hss_out))));
        if constexpr (PreMix) {
            float pw = sp_pre[s];
            pl = make_float4(fmaf(pw, ml.x, pl.x), fmaf(pw, ml.y, pl.y), fmaf(pw, ml.z, pl.z), fmaf(pw, ml.w, pl.w));
        }
    }
    float4 yh = mhc_u2_f4(yu.z, yu.w);
    float4 h0h = mhc_u2_f4(h0.z, h0.w), h1h = mhc_u2_f4(h1.z, h1.w);
    float4 h2h = mhc_u2_f4(h2.z, h2.w), h3h = mhc_u2_f4(h3.z, h3.w);
    float4 ph = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (u32 s = 0u; s < 4u; s++) {
        float pi = sp[s], c0 = sc[s * 4u], c1 = sc[s * 4u + 1u], c2 = sc[s * 4u + 2u], c3 = sc[s * 4u + 3u];
        float4 oh = mhc_lin4(h0h, h1h, h2h, h3h, c0, c1, c2, c3);
        oh = make_float4(fmaf(pi, yh.x, oh.x), fmaf(pi, yh.y, oh.y), fmaf(pi, yh.z, oh.z), fmaf(pi, yh.w, oh.w));
        uint2 hi = mhc_f4_u2(oh);
        uint4 ov = make_uint4(lo_s[s].x, lo_s[s].y, hi.x, hi.y);
        mhc_st_u4(op + u64(s) * dim, ov);
        *reinterpret_cast<uint4*>(sx_slot + s * 1024u) = ov;
        float4 mh = mhc_u2_f4(hi.x, hi.y);
        hss_out = fmaf(mh.x, mh.x, fmaf(mh.y, mh.y, fmaf(mh.z, mh.z, fmaf(mh.w, mh.w, hss_out))));
        if constexpr (PreMix) {
            float pw = sp_pre[s];
            ph = make_float4(fmaf(pw, mh.x, ph.x), fmaf(pw, mh.y, ph.y), fmaf(pw, mh.z, ph.z), fmaf(pw, mh.w, ph.w));
        }
    }
    if constexpr (PreMix) {
        uint2 plo = mhc_f4_u2(pl), phi = mhc_f4_u2(ph);
        bk128_st_p1(opp, make_uint4(plo.x, plo.y, phi.x, phi.y), keep_pol);
        pss_out = fmaf(pl.x, pl.x, fmaf(pl.y, pl.y, fmaf(pl.z, pl.z, fmaf(pl.w, pl.w,
                  fmaf(ph.x, ph.x, fmaf(ph.y, ph.y, fmaf(ph.z, ph.z, fmaf(ph.w, ph.w, pss_out))))))));
    }
}
TESSERA_FN void bk128_sw8(u32 (&sw)[8][24][32], const void* wp, u32 k, u32 dim, u32 kb, u32 tid) {
    u32 sl = tid >> 5u, st = sl >> 1u, half = sl & 1u, t_l = tid & 31u;
    u64 col_base = u64(st) * u64(dim) + u64(kb) + u64(half << 6u);
#pragma unroll
    for (u32 i = 0u; i < 6u; i++) {
        u32 idx = t_l + (i << 5u), wr = idx >> 3u, wc4 = idx & 7u;
        u32 swz = (wc4 ^ (wr & 7u)) << 2u;
        u64 off = u64(wr) * u64(k) + col_base + u64(wc4 << 3u);
#if defined(MHC_W_F32)
        const float* fp = static_cast<const float*>(wp) + off;
        uint2 lo = mhc_f4_u2(mhc_ld_nc4(fp));
        uint2 hi = mhc_f4_u2(mhc_ld_nc4(fp + 4u));
        *reinterpret_cast<uint4*>(&sw[sl][wr][swz]) = make_uint4(lo.x, lo.y, hi.x, hi.y);
#else
        matmul::cp16(&sw[sl][wr][swz], static_cast<const u16*>(wp) + off, true);
#endif
    }
#if !defined(MHC_W_F32)
    matmul::cp_commit();
#endif
}
TESSERA_FN void bk128_pf(
    const u16* hyper, const u16* y, u32 gr, u32 rows, u32 dim, u32 col,
    uint4& yu, uint4& h0, uint4& h1, uint4& h2, uint4& h3) {
    if (gr < rows) {
        const u16* hp = hyper + u64(gr) * 4ull * u64(dim) + u64(col);
        yu = mhc_ld_u4(y + u64(gr) * u64(dim) + u64(col));
        h0 = mhc_ld_u4(hp);
        h1 = mhc_ld_u4(hp + dim);
        h2 = mhc_ld_u4(hp + 2ull * dim);
        h3 = mhc_ld_u4(hp + 3ull * dim);
    }
}
TESSERA_FN void bk128_p2_row(
    u16* opp, const void* pre_gain, u32 gr, u32 rows, u32 dim, u32 total,
    u32 c_lane, u32 pre_gb, float inv0) {
    bool ok0 = gr < rows;
    u32 ci = total;
    for (; ci >= 2u; ci -= 2u) {
        u32 col0 = ((ci - 1u) << 7u) + (c_lane << 3u), col1 = ((ci - 2u) << 7u) + (c_lane << 3u);
        u16 *pa = opp + u64(gr) * u64(dim) + u64(col0), *pb_p = opp + u64(gr) * u64(dim) + u64(col1);
        if (ok0) {
            uint4 ua = bk128_ld_pre(pa), ub = bk128_ld_pre(pb_p);
            float4 gla, gha, glb, ghb;
            pr_load_gain8(pre_gain, col0, pre_gb, gla, gha);
            pr_load_gain8(pre_gain, col1, pre_gb, glb, ghb);
            bk128_norm_wr(pa, ua, gla, gha, inv0);
            bk128_norm_wr(pb_p, ub, glb, ghb, inv0);
        }
    }
    for (; ci-- > 0u;) {
        u32 col = (ci << 7u) + (c_lane << 3u);
        float4 gl, gh;
        pr_load_gain8(pre_gain, col, pre_gb, gl, gh);
        if (ok0) {
            u16* pa = opp + u64(gr) * u64(dim) + u64(col);
            bk128_norm_wr(pa, bk128_ld_pre(pa), gl, gh, inv0);
        }
    }
}
TESSERA_FN void bk128_p2_grid(
    u16* opp, const void* pre_gain, const float* inv_p, u32 rows, u32 dim, u32 pre_gb) {
    u32 d8 = dim >> 3u;
    u64 idx = u64(blockIdx.x) * u64(blockDim.x) + u64(threadIdx.x);
    if (idx >= u64(rows) * u64(d8)) return;
    u32 r = u32(idx / d8), col = u32(idx - u64(r) * d8) << 3u;
    float inv = inv_p[r];
    u16* pa = opp + u64(r) * u64(dim) + u64(col);
    uint4 vu = *reinterpret_cast<const uint4*>(pa);
    float4 gl, gh;
    pr_load_gain8(pre_gain, col, pre_gb, gl, gh);
    bk128_norm_wr<false>(pa, vu, gl, gh, inv);
}
template <bool PreMix, bool SK, bool SplitPass2>
TESSERA_FN void bk128_body(
    const void* hyper, const void* y, const void* post, const void* comb_t,
    const void* w, const void* scale, const void* base, const void* pre_sc, const void* pre_gain,
    void* out_pre, void* out_proj, void* out_hyper, float* part, u32* cnt,
    u32 rows, u32 dim, u32 ks, float scale_post, u32 fused, u32 sh_iters, float sh_eps,
    u32 sh_stride, u32 sh_off, float rms_eps, float pre_hc_eps, float pre_norm_eps,
    u32 pre_stride, u32 mask) {
    TESSERA_PDL();
    if constexpr (PreMix && SplitPass2) {
        if (ks == 0u) {
            bk128_p2_grid(static_cast<u16*>(out_pre), pre_gain, part, rows, dim, (mask >> 8u) & 1u);
            return;
        }
    }
    u32 n_tiles = (rows + 15u) >> 4u;
    u32 sp = SK ? blockIdx.x : 0u;
    u32 tile0 = SK ? blockIdx.y : blockIdx.x;
    u32 r_step = SK ? n_tiles : gridDim.x;
    if ((SK && sp >= ks) || tile0 >= n_tiles) return;
    __shared__ alignas(16) float sm_c[16][16], sm_p[16][4];
    __shared__ alignas(16) float sm_pre[PreMix ? 16 : 1][4];
    __shared__ alignas(16) float sm_inv_h[16], sm_inv_p[(PreMix && !SplitPass2) ? 16 : 1];
    __shared__ alignas(16) u32 sx[8][16][32], sw[8][24][32];
    __shared__ u32 is_last;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, tg = lane & 3u;
    u32 pb = (mask >> 2u) & 1u, cb = (mask >> 3u) & 1u;
    u32 sc_b = (mask >> 4u) & 1u, bs_b = (mask >> 5u) & 1u, ob = (mask >> 6u) & 1u;
    const u16 *hp = static_cast<const u16*>(hyper), *yp = static_cast<const u16*>(y);
    u16 *ohp = static_cast<u16*>(out_hyper), *opp = static_cast<u16*>(out_pre);
    u32 k = dim << 2u, total = dim >> 7u;
    u32 c0 = SK ? ((total * sp) / ks) : 0u, c1 = SK ? ((total * (sp + 1u)) / ks) : total;
    u64 keep_pol = bk128_keep_pol();
    u32 r_l = tid >> 4u, c_lane = tid & 15u, half = c_lane >> 3u, c4 = c_lane & 7u;
    u32 swz_x = (c4 ^ (r_l & 7u)) << 2u;
    for (u32 r_tile = tile0; r_tile < n_tiles; r_tile += r_step) {
        u32 r0 = r_tile << 4u, gr = r0 + r_l;
        pr_init_tables<16u, 256u>(post, comb_t, r0, rows, scale_post, fused, sh_iters, sh_eps,
                                  sh_stride, sh_off, pb, cb, tid, sm_c, sm_p);
        if constexpr (PreMix) {
            pr_init_pre_sm<16u>(pre_sc, r0, rows, pre_stride, pre_hc_eps, (mask >> 7u) & 1u, tid, sm_pre);
        }
        uint4 yu, h0, h1, h2, h3;
        if (c0 < c1) bk128_pf(hp, yp, gr, rows, dim, (c0 << 7u) + (c_lane << 3u), yu, h0, h1, h2, h3);
        __syncthreads();
        float acc[3][4] = {};
        float pss0 = 0.0f, hss0 = 0.0f;
        for (u32 ci = c0; ci < c1; ci++) {
            u32 kb = ci << 7u;
            bk128_sw8(sw, w, k, dim, kb, tid);
            if (gr < rows) {
                u32 col = kb + (c_lane << 3u);
                bk128_mix8<PreMix>(
                    yu, h0, h1, h2, h3, ohp + u64(gr) * 4ull * u64(dim) + u64(col), u64(dim),
                    sm_c[r_l], sm_p[r_l], &sx[half][r_l][swz_x],
                    PreMix ? sm_pre[PreMix ? r_l : 0u] : nullptr,
                    PreMix ? (opp + u64(gr) * u64(dim) + u64(col)) : nullptr, keep_pol, hss0, pss0);
            } else {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (u32 s = 0u; s < 4u; s++) *reinterpret_cast<uint4*>(&sx[(s << 1u) | half][r_l][swz_x]) = z;
            }
#if !defined(MHC_W_F32)
            matmul::cp_wait0();
#endif
            __syncthreads();
            if (ci + 1u < c1) bk128_pf(hp, yp, gr, rows, dim, ((ci + 1u) << 7u) + (c_lane << 3u), yu, h0, h1, h2, h3);
            mhc_mma_ldm(sx[warp], 0u, sw[warp], lane, acc);
            if (ci + 1u < c1) __syncthreads();
        }
        for (u32 o = 1u; o < 16u; o <<= 1u) {
            if constexpr (PreMix) pss0 += __shfl_xor_sync(0xFFFFFFFFu, pss0, o);
            hss0 += __shfl_xor_sync(0xFFFFFFFFu, hss0, o);
        }
        if (warp != 0u) mhc_stash_a12(reinterpret_cast<float*>(&sx[warp][0][0]), lane, acc);
        __syncthreads();
        if constexpr (!SK) {
            if (c_lane == 0u) {
                sm_inv_h[r_l] = rsqrtf(hss0 / float(k) + rms_eps);
                if constexpr (PreMix) sm_inv_p[r_l] = rsqrtf(pss0 / float(dim) + pre_norm_eps);
            }
            __syncthreads();
            if (warp == 0u) {
#pragma unroll
                for (u32 w_i = 1u; w_i < 8u; w_i++) mhc_add_a12(reinterpret_cast<const float*>(&sx[w_i][0][0]), lane, acc);
                u32 gr_lo = r0 + g, gr_hi = r0 + g + 8u;
                float inv_lo = sm_inv_h[g], inv_hi = sm_inv_h[g + 8u];
#pragma unroll
                for (u32 nt = 0u; nt < 3u; nt++) {
                    u32 cc0 = nt * 8u + (tg << 1u), cc1 = cc0 + 1u;
                    u32 si = (cc0 < 4u) ? 0u : ((cc0 < 8u) ? 1u : 2u);
                    float sv = mhc_load_f(scale, u64(si), sc_b);
                    float b0 = mhc_load_f(base, u64(cc0), bs_b), b1 = mhc_load_f(base, u64(cc1), bs_b);
                    if (gr_lo < rows) {
                        mhc_store_f(out_proj, u64(gr_lo) * 24ull + u64(cc0), fmaf(acc[nt][0] * inv_lo, sv, b0), ob);
                        mhc_store_f(out_proj, u64(gr_lo) * 24ull + u64(cc1), fmaf(acc[nt][1] * inv_lo, sv, b1), ob);
                    }
                    if (gr_hi < rows) {
                        mhc_store_f(out_proj, u64(gr_hi) * 24ull + u64(cc0), fmaf(acc[nt][2] * inv_hi, sv, b0), ob);
                        mhc_store_f(out_proj, u64(gr_hi) * 24ull + u64(cc1), fmaf(acc[nt][3] * inv_hi, sv, b1), ob);
                    }
                }
            }
            if constexpr (PreMix) {
                bk128_p2_row(opp, pre_gain, gr, rows, dim, total, c_lane, (mask >> 8u) & 1u, sm_inv_p[r_l]);
            }
            if (r_tile + r_step < n_tiles) __syncthreads();
            continue;
        }
        u64 tile_base = u64(r_tile) * u64(ks) * 448ull;
        u64 bp = tile_base + u64(sp) * 448ull;
        if (warp == 0u) {
#pragma unroll
            for (u32 w_i = 1u; w_i < 8u; w_i++) mhc_add_a12(reinterpret_cast<const float*>(&sx[w_i][0][0]), lane, acc);
            u32 rl_lo = g, rl_hi = g + 8u;
#pragma unroll
            for (u32 nt = 0u; nt < 3u; nt++) {
                u32 cc0 = nt * 8u + (tg << 1u);
                part[bp + u64(rl_lo * 28u + cc0)] = acc[nt][0];
                part[bp + u64(rl_lo * 28u + cc0 + 1u)] = acc[nt][1];
                part[bp + u64(rl_hi * 28u + cc0)] = acc[nt][2];
                part[bp + u64(rl_hi * 28u + cc0 + 1u)] = acc[nt][3];
            }
        }
        if (c_lane == 0u) {
            part[bp + u64(r_l * 28u + 24u)] = pss0;
            part[bp + u64(r_l * 28u + 25u)] = hss0;
            part[bp + u64(r_l * 28u + 26u)] = 0.0f;
            part[bp + u64(r_l * 28u + 27u)] = 0.0f;
        }
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            u32 done = prim::fetch_add_gpu(cnt + r_tile, 1u) + 1u;
            is_last = (done == ks) ? 1u : 0u;
            if (is_last) prim::store_relaxed_gpu(cnt + r_tile, 0u);
        }
        __syncthreads();
        if (!is_last) return;
        u32 tile_rows = min(16u, rows - r0);
        float4* sm_red = reinterpret_cast<float4*>(&sx[0][0][0]);
        mhc_red_f4<256u>(part + tile_base, ks, 112u, tile_rows * 7u, tid, sm_red);
        const float* tot = reinterpret_cast<const float*>(sm_red);
        if (tid < tile_rows) {
            if constexpr (PreMix) {
                float inv_p = rsqrtf(tot[tid * 28u + 24u] / float(dim) + pre_norm_eps);
                if constexpr (SplitPass2) part[u64(n_tiles) * u64(ks) * 448ull + u64(r0 + tid)] = inv_p;
                else sm_inv_p[tid] = inv_p;
            }
            sm_inv_h[tid] = rsqrtf(tot[tid * 28u + 25u] / float(k) + rms_eps);
        }
        __syncthreads();
        for (u32 idx = tid; idx < tile_rows * 24u; idx += 256u) {
            u32 rl = idx / 24u, col = idx - rl * 24u;
            u32 si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
            float sv = mhc_load_f(scale, u64(si), sc_b), bv = mhc_load_f(base, u64(col), bs_b);
            mhc_store_f(out_proj, u64(r0 + rl) * 24ull + u64(col),
                        fmaf(tot[rl * 28u + col] * sm_inv_h[rl], sv, bv), ob);
        }
        if constexpr (PreMix && !SplitPass2) {
            float inv0 = (r_l < tile_rows) ? sm_inv_p[r_l] : 0.0f;
            bk128_p2_row(opp, pre_gain, gr, rows, dim, total, c_lane, (mask >> 8u) & 1u, inv0);
        }
    }
}
}  // namespace

#define MHC_BK128_BASE_P \
    const void* hyper, const void* y, const void* post, const void* comb_t, \
    const void* w, const void* scale, const void* base
#define MHC_BK128_TAIL_P \
    float scale_post, u32 fused, u32 sh_iters, float sh_eps, \
    u32 sh_stride, u32 sh_off, float rms_eps
#define MHC_BK128_PRE_TAIL_P \
    float pre_hc_eps, float pre_norm_eps, u32 pre_stride, u32 mask
#define MHC_BK128_RUN(PM, SK, P2, PS, PG, OP, PR, CN, KS, HCE, PNE, PST) \
    bk128_body<PM, SK, P2>(hyper, y, post, comb_t, w, scale, base, PS, PG, OP, out_proj, \
        out_hyper, PR, CN, rows, dim, KS, scale_post, fused, sh_iters, sh_eps, \
        sh_stride, sh_off, rms_eps, HCE, PNE, PST, mask)

// Fused post-mix, RMSNorm projection, and pre-mix RMSNorm (BK=128).
extern "C" __global__ MHC_PRE_BK128_BOUNDS void tessera_mhc_prms_pre(
    MHC_BK128_BASE_P, const void* pre_sc, const void* pre_gain, void* out_pre,
    void* out_proj, void* out_hyper, u32 rows, u32 dim, MHC_BK128_TAIL_P, MHC_BK128_PRE_TAIL_P) {
    MHC_BK128_RUN(true, false, false, pre_sc, pre_gain, out_pre, nullptr, nullptr, 1u, pre_hc_eps, pre_norm_eps, pre_stride);
}

// Split-K fused post-rms-pre with inline pass-2 (BK=128).
extern "C" __global__ MHC_PRE_BK128_BOUNDS void tessera_mhc_pre_sk(
    MHC_BK128_BASE_P, const void* pre_sc, const void* pre_gain, void* out_pre, void* out_proj,
    void* out_hyper, float* part, u32* cnt, u32 rows, u32 dim, u32 ks, MHC_BK128_TAIL_P, MHC_BK128_PRE_TAIL_P) {
    MHC_BK128_RUN(true, true, false, pre_sc, pre_gain, out_pre, part, cnt, ks, pre_hc_eps, pre_norm_eps, pre_stride);
}

// Split-K fused post-rms-pre with two-launch parallel pass-2 (BK=128).
extern "C" __global__ MHC_PRE_BK128_BOUNDS void tessera_mhc_pre_2l(
    MHC_BK128_BASE_P, const void* pre_sc, const void* pre_gain, void* out_pre, void* out_proj,
    void* out_hyper, float* part, u32* cnt, u32 rows, u32 dim, u32 ks, MHC_BK128_TAIL_P, MHC_BK128_PRE_TAIL_P) {
    MHC_BK128_RUN(true, true, true, pre_sc, pre_gain, out_pre, part, cnt, ks, pre_hc_eps, pre_norm_eps, pre_stride);
}

// Fused post-mix and RMSNorm 24-col projection (BK=128).
extern "C" __global__ MHC_PRE_BK128_BOUNDS void tessera_mhc_p128(
    MHC_BK128_BASE_P, void* out_proj, void* out_hyper, u32 rows, u32 dim, MHC_BK128_TAIL_P, u32 mask) {
    MHC_BK128_RUN(false, false, false, nullptr, nullptr, nullptr, nullptr, nullptr, 1u, 0.0f, 0.0f, 0u);
}

// Split-K fused post-mix and RMSNorm 24-col projection (BK=128).
extern "C" __global__ MHC_PRE_BK128_BOUNDS void tessera_mhc_p128_sk(
    MHC_BK128_BASE_P, void* out_proj, void* out_hyper, float* part, u32* cnt,
    u32 rows, u32 dim, u32 ks, MHC_BK128_TAIL_P, u32 mask) {
    MHC_BK128_RUN(false, true, false, nullptr, nullptr, nullptr, part, cnt, ks, 0.0f, 0.0f, 0u);
}

#endif
