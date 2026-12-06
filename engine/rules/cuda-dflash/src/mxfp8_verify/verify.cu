// Blackwell M=5..16 fused MXFP8 verify matmul kernel (BN=16, K_STEP=512).
#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#define MV_THREADS 128
#ifndef MV_M8_BLK
#define MV_M8_BLK 6
#endif
#ifndef MV_M16_BLK
#define MV_M16_BLK 4
#endif
#ifndef MV_SK_M8_BLK
#define MV_SK_M8_BLK 6
#endif
#ifndef MV_SK_M16_BLK
#define MV_SK_M16_BLK 4
#endif
#ifndef MV_EVICT
#define MV_EVICT 1
#endif
#ifndef MV_K512
#define MV_K512 0
#endif
#if defined(TESSERA_CUDA)
using namespace tessera;
namespace {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define MV_BLACKWELL 1
#else
#define MV_BLACKWELL 0
#endif
#if MV_BLACKWELL
constexpr u32 MV_BN = 16u;
TESSERA_FN u64 mv_evict_pol() {
#if MV_EVICT
    u64 pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol;
#else
    return 0ull;
#endif
}
TESSERA_FN uint4 mv_ld_nc4(const void* p) {
    u32 d[4]; mma::ld_nc_v4(static_cast<const u8*>(p), d); return make_uint4(d[0], d[1], d[2], d[3]);
}
TESSERA_FN uint4 mv_ld_evict4(const void* p, u64 pol) {
#if MV_EVICT
    uint4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
#else
    (void)pol; return mv_ld_nc4(p);
#endif
}
#if !MV_K512
TESSERA_FN uint4 mv_safe_tail4(const u8* w, u64 ptr_off, u64 w_total) {
    if (ptr_off + 16ull <= w_total) return mv_ld_nc4(w + ptr_off);
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (ptr_off < w_total) {
        u8* dst = reinterpret_cast<u8*>(&v); u32 rem = u32(w_total - ptr_off);
#pragma unroll
        for (u32 j = 0u; j < 16u; j++) if (j < rem) dst[j] = w[ptr_off + j];
    }
    return v;
}
TESSERA_FN uint4 mv_safe_evict4(const u8* w, u64 ptr_off, u64 w_total, u64 pol) {
    return (ptr_off + 16ull <= w_total) ? mv_ld_evict4(w + ptr_off, pol) : mv_safe_tail4(w, ptr_off, w_total);
}
TESSERA_FN u32 mv_sw_idx(u32 w) { return ((w & ~3u) << 4u) | (w & 3u); }
#endif
TESSERA_FN u32 mv_mx_scale(u32 uam, float& inv) {
    if (uam > 0x7F800000u) { inv = 1.0f; return 0xFFu; }
    if (uam == 0u) { inv = 1.0f; return 127u; }
    u32 u = __float_as_uint(__fmul_rn(__uint_as_float(uam), 0.002232142857f));
    if (u <= 0x00400000u) { inv = __uint_as_float(254u << 23u); return 0u; }
    u32 sc = (u >> 23u) + ((u & 0x7FFFFFu) != 0u ? 1u : 0u);
    if (sc >= 254u) { inv = __uint_as_float(0x00400000u); return 254u; }
    inv = __uint_as_float((254u - sc) << 23u);
    return sc;
}
#if defined(X_BF16)
TESSERA_FN u32 mv_bmax_nan(u32 a, u32 b) { u32 r; asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
TESSERA_FN u32 mv_bf4_e4m3(u32 a, u32 b, float inv) {
    u16 q0 = mma::f2_e4m3x2(__fmul_rn(__uint_as_float(a << 16u), inv), __fmul_rn(__uint_as_float(a & 0xFFFF0000u), inv));
    u16 q1 = mma::f2_e4m3x2(__fmul_rn(__uint_as_float(b << 16u), inv), __fmul_rn(__uint_as_float(b & 0xFFFF0000u), inv));
    return u32(q0) | (u32(q1) << 16u);
}
#else
TESSERA_FN u32 mv_f4_umax(float4 v) {
    return max(max(__float_as_uint(v.x) & 0x7FFFFFFFu, __float_as_uint(v.y) & 0x7FFFFFFFu),
               max(__float_as_uint(v.z) & 0x7FFFFFFFu, __float_as_uint(v.w) & 0x7FFFFFFFu));
}
TESSERA_FN u32 mv_f4_e4m3(float4 v, float inv) {
    return u32(mma::f2_e4m3x2(__fmul_rn(v.x, inv), __fmul_rn(v.y, inv))) |
           (u32(mma::f2_e4m3x2(__fmul_rn(v.z, inv), __fmul_rn(v.w, inv))) << 16u);
}
#endif
template <u32 M_PAD>
union alignas(16) MvSmem {
#if MV_K512
    u32 sw[16][132];
#else
    struct {
        u32 sw[34u * 64u];
        u8 w_ph[16];
    } k;
#endif
    float red[4][M_PAD][17];
};
TESSERA_FN void mv_load_w(const u8* __restrict__ w, u32 n0, u32 r_base, u32 n, u32 nblk, u64 row_bytes,
                          u64 w_total, u32 ch, u32 lane, u64 pol, uint4 cur[5], u8& ph_out) {
#if MV_K512
    (void)nblk; (void)w_total; (void)ph_out;
    u64 off = u64(ch) * 528ull, l16 = u64(lane) << 4u;
#pragma unroll
    for (u32 r = 0u; r < 4u; r++) {
        u32 gr = n0 + r_base + r;
        cur[r] = (gr < n) ? mv_ld_evict4(w + u64(gr) * row_bytes + off + l16, pol) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (lane < 4u) {
        u32 gr = n0 + r_base + lane;
        cur[4] = (gr < n) ? mv_ld_nc4(w + u64(gr) * row_bytes + off + 512ull) : make_uint4(0u, 0u, 0u, 0u);
    }
#else
    u32 b0 = ch << 4u, nb = min(16u, nblk - b0), bytes = nb * 33u;
    u64 b_off = u64(b0) * 33ull, l16 = u64(lane) << 4u;
    if (lane < 4u) {
        u32 gr = n0 + r_base + lane;
        ph_out = (gr < n) ? u8((u64(gr) * row_bytes + b_off) & 15ull) : 0u;
    }
#pragma unroll
    for (u32 r = 0u; r < 4u; r++) {
        u32 gr = n0 + r_base + r; uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gr < n) {
            u64 base = u64(gr) * row_bytes + b_off;
            if (lane < ((u32(base & 15ull) + bytes + 15u) >> 4u))
                v = mv_safe_evict4(w, (base & ~15ull) + l16, w_total, pol);
        }
        cur[r] = v;
    }
    uint4 tv = make_uint4(0u, 0u, 0u, 0u);
    if (lane < 8u) {
        u32 gr = n0 + r_base + (lane & 3u), tc = 32u + (lane >> 2u);
        if (gr < n) {
            u64 base = u64(gr) * row_bytes + b_off;
            if (tc < ((u32(base & 15ull) + bytes + 15u) >> 4u))
                tv = mv_safe_tail4(w, (base & ~15ull) + (u64(tc) << 4u), w_total);
        }
    }
    cur[4] = tv;
#endif
}
#if MV_K512
template <u32 SH>
TESSERA_FN void mv_load_fa512(const u32* sw0, const u32* sw1, u32 w0, u32 (&fa)[4]) {
    if constexpr (SH == 0u) { fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u]; }
    else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(sw0[w0]), "r"(sw0[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(sw1[w0]), "r"(sw1[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[2]) : "r"(sw0[w0 + 4u]), "r"(sw0[w0 + 5u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[3]) : "r"(sw1[w0 + 4u]), "r"(sw1[w0 + 5u]), "n"(SH));
    }
}
#endif
TESSERA_FN float mv_load_x1(const mma::x_t* p, u64 idx) {
#if defined(X_BF16)
    return __uint_as_float(u32(p[idx]) << 16u);
#else
    return p[idx];
#endif
}
TESSERA_FN float mv_e8m0_f32(u32 e) {
    return __uint_as_float(e == 0u ? 0x00400000u : (e == 0xFFu ? 0x7FC00000u : (e << 23u)));
}
TESSERA_FN void mv_inf_acc(float acc[4], const u32 fa[4], u32 sa,
                           const mma::x_t* __restrict__ x, u32 m, u32 k,
                           u32 k0, u32 m0, u32 g, u32 t) {
    float sc0 = mv_e8m0_f32(__shfl_sync(0xFFFFFFFFu, sa, g << 2u));
    float sc1 = mv_e8m0_f32(__shfl_sync(0xFFFFFFFFu, sa, (g << 2u) | 1u));
    u32 r0 = m0 + (t << 1u);
#pragma unroll 1
    for (u32 ro = 0u; ro < 2u; ro++) {
        u32 mr = r0 + ro;
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll 1
        for (u32 st = 0u; st < 4u; st++) {
            u32 src = (g << 2u) | st;
            u32 w0l = __shfl_sync(0xFFFFFFFFu, fa[0], src), w1l = __shfl_sync(0xFFFFFFFFu, fa[1], src);
            u32 w0h = __shfl_sync(0xFFFFFFFFu, fa[2], src), w1h = __shfl_sync(0xFFFFFFFFu, fa[3], src);
            if (mr < m) {
                u64 xb = u64(mr) * u64(k) + u64(k0 + (st << 2u));
#pragma unroll 1
                for (u32 j = 0u; j < 4u; j++) {
                    float xl = mv_load_x1(x, xb + j), xh = mv_load_x1(x, xb + 16ull + j);
                    s0 += xl * (mma::e4m3_to_f32((w0l >> (j << 3u)) & 0xFFu) * sc0)
                        + xh * (mma::e4m3_to_f32((w0h >> (j << 3u)) & 0xFFu) * sc0);
                    s1 += xl * (mma::e4m3_to_f32((w1l >> (j << 3u)) & 0xFFu) * sc1)
                        + xh * (mma::e4m3_to_f32((w1h >> (j << 3u)) & 0xFFu) * sc1);
                }
            }
        }
        if (mr < m) {
            if (ro == 0u) { acc[0] += s0; acc[2] += s1; }
            else { acc[1] += s0; acc[3] += s1; }
        }
    }
}
template <u32 NT, u32 BLK>
TESSERA_FN void mv_mma_blk(const u32* sw0, const u32* sw1, u32 warp, u32 ph0, u32 ph1, u32 nb,
                           const mma::x_t* __restrict__ x, u32 m, u32 k, u32 ch_blk, u32 g, u32 t,
                           float acc[NT][4]) {
    u32 bidx = MV_K512 ? ((warp << 2u) + BLK) : (warp + (BLK << 2u));
    if (!MV_K512 && bidx >= nb) return;
    u32 fa[4], sa;
#if MV_K512
    (void)ph0; (void)ph1; (void)nb;
    constexpr u32 OFF = BLK * 33u, SH = ((OFF + 1u) & 3u) << 3u, W_ADD = (OFF + 1u) >> 2u;
    u32 bo = warp * 132u + OFF;
    sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[bo]);
    mv_load_fa512<SH>(sw0, sw1, warp * 33u + W_ADD + t, fa);
#else
    u32 bo0 = ph0 + bidx * 33u, bo1 = ph1 + bidx * 33u, q0 = bo0 + 1u, q1 = bo1 + 1u;
    u32 sbo = (t & 1u) ? bo1 : bo0;
    sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[(mv_sw_idx(sbo >> 2u) << 2u) | (sbo & 3u)]);
    u32 w0 = (q0 >> 2u) + t, w1 = (q1 >> 2u) + t, sh0 = (q0 & 3u) << 3u, sh1 = (q1 & 3u) << 3u;
    u32 i0 = mv_sw_idx(w0), i1 = mv_sw_idx(w1);
    fa[0] = sh0 ? __funnelshift_r(sw0[i0], sw0[mv_sw_idx(w0 + 1u)], sh0) : sw0[i0];
    fa[1] = sh1 ? __funnelshift_r(sw1[i1], sw1[mv_sw_idx(w1 + 1u)], sh1) : sw1[i1];
    fa[2] = sh0 ? __funnelshift_r(sw0[i0 + 64u], sw0[mv_sw_idx(w0 + 1u) + 64u], sh0) : sw0[i0 + 64u];
    fa[3] = sh1 ? __funnelshift_r(sw1[i1 + 64u], sw1[mv_sw_idx(w1 + 1u) + 64u], sh1) : sw1[i1 + 64u];
#endif
    u32 k_col = ((ch_blk + bidx) << 5u) + (t << 2u);
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 mr = (ti << 3u) + g, fb[2] = {0u, 0u}, sb = 127u;
        bool ok = mr < m;
#if defined(X_BF16)
        uint2 h0 = make_uint2(0u, 0u), h1 = h0;
        if (ok) {
            const u16* xp = x + u64(mr) * u64(k) + u64(k_col);
            h0 = __ldg(reinterpret_cast<const uint2*>(xp));
            h1 = __ldg(reinterpret_cast<const uint2*>(xp + 16u));
        }
        u32 mx = mv_bmax_nan(mv_bmax_nan(h0.x & 0x7FFF7FFFu, h0.y & 0x7FFF7FFFu),
                             mv_bmax_nan(h1.x & 0x7FFF7FFFu, h1.y & 0x7FFF7FFFu));
        u32 uam = max(mx & 0xFFFFu, mx >> 16u);
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u, 4));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 2u, 4));
        u32 uam32 = uam << 16u;
        if (ok) {
            float inv = 1.0f;
            sb = mv_mx_scale(uam32, inv);
            fb[0] = mv_bf4_e4m3(h0.x, h0.y, inv);
            fb[1] = mv_bf4_e4m3(h1.x, h1.y, inv);
        }
#else
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), v1 = v0;
        if (ok) {
            const float* xp = x + u64(mr) * u64(k) + u64(k_col);
            v0 = __ldg(reinterpret_cast<const float4*>(xp));
            v1 = __ldg(reinterpret_cast<const float4*>(xp + 16u));
        }
        u32 uam32 = max(mv_f4_umax(v0), mv_f4_umax(v1));
        uam32 = max(uam32, __shfl_xor_sync(0xFFFFFFFFu, uam32, 1u, 4));
        uam32 = max(uam32, __shfl_xor_sync(0xFFFFFFFFu, uam32, 2u, 4));
        if (ok) {
            float inv = 1.0f;
            sb = mv_mx_scale(uam32, inv);
            fb[0] = mv_f4_e4m3(v0, inv);
            fb[1] = mv_f4_e4m3(v1, inv);
        }
#endif
        if (__any_sync(0xFFFFFFFFu, ok && uam32 == 0x7F800000u)) {
            mv_inf_acc(acc[ti], fa, sa, x, m, k, (ch_blk + bidx) << 5u, ti << 3u, g, t);
        } else {
            mma::mma_mx8(acc[ti], fa, fb, sa, sb);
        }
    }
}
TESSERA_FN float mv_epi(float v, u32 mode, const mma::o_t* __restrict__ other, u32 r, u32 gc, u32 n) {
#if defined(MV_PLAIN)
    (void)mode; (void)other; (void)r; (void)gc; (void)n; return v;
#else
    if (mode == 0u) return v;
#if defined(MV_MID_BF16)
    v = __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
#endif
    u32 c = epi::code(mode);
    float o = epi::per_out(c) ? mma::load_o(other, u64(r) * u64(n) + u64(gc))
                              : (epi::per_col(c) ? mma::load_o(other, u64(gc)) : 0.0f);
    return epi::apply(v, c, o);
#endif
}
template <u32 NT, bool SPLIT>
TESSERA_FN void mv_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                       const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out,
                       float* __restrict__ part, u32* __restrict__ cnt,
                       u32 m, u32 n, u32 k, u32 mode, u32 ks) {
    constexpr u32 M_PAD = NT * 8u;
    __shared__ MvSmem<M_PAD> sm; __shared__ u32 is_last;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 nb_tiles = (n + MV_BN - 1u) >> 4u, ob = SPLIT ? (blockIdx.x % nb_tiles) : blockIdx.x;
    u32 p = SPLIT ? (blockIdx.x / nb_tiles) : 0u, n0 = ob << 4u, r_base = warp << 2u;
    u32 nblk = k >> 5u, nchunks = (nblk + 15u) >> 4u;
    u64 row_bytes = u64(nblk) * 33ull, w_total = u64(n) * row_bytes;
    u32 ch0 = SPLIT ? u32((u64(p) * u64(nchunks)) / u64(ks)) : 0u;
    u32 ch1 = SPLIT ? u32((u64(p + 1u) * u64(nchunks)) / u64(ks)) : nchunks;
    u64 pol = mv_evict_pol();
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    uint4 cur[5]; u8 cur_ph = 0u;
    if (ch0 < ch1) mv_load_w(w, n0, r_base, n, nblk, row_bytes, w_total, ch0, lane, pol, cur, cur_ph);
#pragma unroll 1
    for (u32 ch = ch0; ch < ch1; ch++) {
        if (ch > ch0) prim::block_sync();
#if MV_K512
#pragma unroll
        for (u32 r = 0u; r < 4u; r++) *reinterpret_cast<uint4*>(&sm.sw[r_base + r][lane << 2u]) = cur[r];
        if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw[r_base + lane][128u]) = cur[4];
#else
        if (lane < 4u) sm.k.w_ph[r_base + lane] = cur_ph;
#pragma unroll
        for (u32 r = 0u; r < 4u; r++)
            *reinterpret_cast<uint4*>(&sm.k.sw[(lane << 6u) | ((r_base + r) << 2u)]) = cur[r];
        if (lane < 8u)
            *reinterpret_cast<uint4*>(&sm.k.sw[((32u + (lane >> 2u)) << 6u) | ((r_base + (lane & 3u)) << 2u)]) = cur[4];
#endif
        prim::block_sync();
        if (ch + 1u < ch1) mv_load_w(w, n0, r_base, n, nblk, row_bytes, w_total, ch + 1u, lane, pol, cur, cur_ph);
        u32 nb = min(16u, nblk - (ch << 4u)), ch_blk = ch << 4u;
#if MV_K512
        const u32 *sw0 = sm.sw[g], *sw1 = sm.sw[g + 8u];
        u32 ph0 = 0u, ph1 = 0u;
#else
        const u32 *sw0 = &sm.k.sw[g << 2u], *sw1 = &sm.k.sw[(g + 8u) << 2u];
        u32 ph0 = u32(sm.k.w_ph[g]), ph1 = u32(sm.k.w_ph[g + 8u]);
#endif
        mv_mma_blk<NT, 0u>(sw0, sw1, warp, ph0, ph1, nb, x, m, k, ch_blk, g, t, acc);
        mv_mma_blk<NT, 1u>(sw0, sw1, warp, ph0, ph1, nb, x, m, k, ch_blk, g, t, acc);
        mv_mma_blk<NT, 2u>(sw0, sw1, warp, ph0, ph1, nb, x, m, k, ch_blk, g, t, acc);
        mv_mma_blk<NT, 3u>(sw0, sw1, warp, ph0, ph1, nb, x, m, k, ch_blk, g, t, acc);
    }
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = (ti << 3u) + (t << 1u);
        sm.red[warp][tr][g] = acc[ti][0]; sm.red[warp][tr + 1u][g] = acc[ti][1];
        sm.red[warp][tr][g + 8u] = acc[ti][2]; sm.red[warp][tr + 1u][g + 8u] = acc[ti][3];
    }
    prim::block_sync();
    u32 col = tid & 15u, tr0 = tid >> 4u, gc = n0 + col;
    if constexpr (!SPLIT) {
        (void)part; (void)cnt; (void)is_last;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3u);
            if (tr < m && gc < n) {
                float v = sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] + sm.red[3][tr][col];
                mma::store_y(out, u64(tr) * u64(n) + u64(gc), mv_epi(v, mode, other, tr, gc, n));
            }
        }
    } else {
        u64 tile_elems = u64(m) << 4u, ob_base = u64(ob) * u64(ks) * tile_elems, p_base = ob_base + u64(p) * tile_elems;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3u);
            if (tr < m) {
                float v = sm.red[0][tr][col] + sm.red[1][tr][col] + sm.red[2][tr][col] + sm.red[3][tr][col];
                part[p_base + (u64(tr) << 4u) + u64(col)] = v;
            }
        }
        __threadfence(); prim::block_sync();
        if (tid == 0u) {
            u32 done = prim::fetch_add_gpu(cnt + ob, 1u) + 1u;
            is_last = (done == ks) ? 1u : 0u;
            if (is_last) prim::store_relaxed_gpu(cnt + ob, 0u);
        }
        prim::block_sync();
        if (!is_last) return;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 tr = tr0 + (ti << 3u);
            if (tr < m && gc < n) {
                float s = 0.0f; const float* pb = part + ob_base + (u64(tr) << 4u) + u64(col);
                for (u32 sp = 0u; sp < ks; sp++) s += __ldcg(pb + u64(sp) * tile_elems);
                mma::store_y(out, u64(tr) * u64(n) + u64(gc), mv_epi(s, mode, other, tr, gc, n));
            }
        }
    }
}
#endif
}  // namespace
#if MV_BLACKWELL
#define MV_BODY(CALL, STUB) CALL
#else
#define MV_BODY(CALL, STUB) STUB
#endif
#define MV_DEF(NAME, NT, BLK) extern "C" __global__ __launch_bounds__(MV_THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode) { MV_BODY((mv_run<NT, false>(x, w, other, out, nullptr, nullptr, m, n, k, mode, 1u)), ((void)x, (void)w, (void)other, (void)out, (void)m, (void)n, (void)k, (void)mode)); }
#define MV_SK_DEF(NAME, NT, BLK) extern "C" __global__ __launch_bounds__(MV_THREADS, BLK) void NAME(const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode, u32 ks, float* __restrict__ part, u32* __restrict__ cnt) { MV_BODY((mv_run<NT, true>(x, w, other, out, part, cnt, m, n, k, mode, ks)), ((void)x, (void)w, (void)other, (void)out, (void)m, (void)n, (void)k, (void)mode, (void)ks, (void)part, (void)cnt)); }
MV_DEF(cuda_mxfp8_verify_m8, 1u, MV_M8_BLK)
MV_DEF(cuda_mxfp8_verify_m16, 2u, MV_M16_BLK)
MV_SK_DEF(cuda_mxfp8_verify_m8_sk, 1u, MV_SK_M8_BLK)
MV_SK_DEF(cuda_mxfp8_verify_m16_sk, 2u, MV_SK_M16_BLK)
#undef MV_DEF
#undef MV_SK_DEF
#undef MV_BODY
#endif
