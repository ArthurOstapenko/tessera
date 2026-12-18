// Fused Blackwell dual-weight SwiGLU MXFP8 GEMM to TMA xpre.

#include <tessera/1/core>
#include <tessera/1/mma>
#include <tessera/1/matmul>

#if defined(TESSERA_CUDA)
using namespace tessera;

#define DSW_THREADS 256u
#ifndef DSW_MIN_BLK
#define DSW_MIN_BLK 2u
#endif

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define DSW_BLACKWELL 1
#else
#define DSW_BLACKWELL 0
#endif

#if DSW_BLACKWELL

constexpr u32 DSW_SW_W = 20u;

#if defined(MX_RS)
// `mxfp8_rs` row scales follow a 256-byte head and blocks.
TESSERA_FN const float* dsw_rs(const u8* w, u32 n, u32 k) {
    return reinterpret_cast<const float*>(w + 256ull + ((u64(n) * ((k >> 5u) * 33u) + 15ull) & ~15ull));
}
#define DSW_W(w) ((w) + 256)
#define DSW_RS(v, s) ((v) * (s))
#else
#define DSW_W(w) (w)
#define DSW_RS(v, s) (v)
#endif

TESSERA_FN u32 dsw_smem(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

TESSERA_FN u32 dsw_swiz16(u32 r, u32 c16) {
    return (c16 ^ ((r >> 1u) & 3u)) << 2u;
}

TESSERA_FN void dsw_mbar_init(u64* bar, u32 n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(dsw_smem(bar)), "r"(n));
}

TESSERA_FN void dsw_fence_tma_init() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

TESSERA_FN void dsw_mbar_expect_tx(u64* bar, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(dsw_smem(bar)), "r"(bytes));
}

TESSERA_FN void dsw_mbar_wait(u64* bar, u32 phase) {
    asm volatile(
        "{.reg .pred p; DSW_W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra DSW_W;}\n"
        :: "r"(dsw_smem(bar)), "r"(phase));
}

TESSERA_FN void dsw_tma_1d(void* smem, const void* gmem, u32 bytes, u64* bar) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(dsw_smem(smem)), "l"(gmem), "r"(bytes), "r"(dsw_smem(bar)));
}

TESSERA_FN void dsw_cp16_full(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dsw_smem(smem)), "l"(gmem));
}

TESSERA_FN void dsw_ldm4_off(u32 (&r)[4], u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

template <u16 BB>
TESSERA_FN void dsw_mma_mx8(float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb) {
    const u16 z = 0u, bb = BB;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(bb), "h"(z));
}

template <u32 SH>
TESSERA_FN void dsw_load_fa(const u32* sw0, const u32* sw1, u32 w_base, u32 t, u32 (&fa)[4]) {
    u32 w0 = w_base + t;
    if constexpr (SH == 0u) {
        fa[0] = sw0[w0]; fa[1] = sw1[w0]; fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u];
    } else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(sw0[w0]), "r"(sw0[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(sw1[w0]), "r"(sw1[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[2]) : "r"(sw0[w0 + 4u]), "r"(sw0[w0 + 5u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[3]) : "r"(sw1[w0 + 4u]), "r"(sw1[w0 + 5u]), "n"(SH));
    }
}

TESSERA_FN void dsw_swizzle(u32 nb, u32 mb, u32 ob_in, u32 by_in, u32& bx, u32& by) {
    u32 sw = (nb % 12u == 0u) ? 12u : 8u;
    u32 lin = by_in * nb + ob_in, grp_sz = sw * mb;
    u32 gid = lin / grp_sz, rem = lin - gid * grp_sz;
    u32 first_n = gid * sw, width = min(sw, nb - first_n);
    by = rem / width;
    bx = first_n + (rem - by * width);
    if (gid & 1u) by = mb - 1u - by;
}

TESSERA_FN float dsw_silu(float x) {
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
    return x * r;
}

TESSERA_FN u32 dsw_f4_umax(float4 v) {
    u32 a = __float_as_uint(v.x) & 0x7FFFFFFFu;
    u32 b = __float_as_uint(v.y) & 0x7FFFFFFFu;
    u32 c = __float_as_uint(v.z) & 0x7FFFFFFFu;
    u32 d = __float_as_uint(v.w) & 0x7FFFFFFFu;
    return max(max(a, b), max(c, d));
}

TESSERA_FN u32 dsw_f4_e4m3(float4 v, float inv) {
    u16 q0 = mma::f2_e4m3x2(v.x * inv, v.y * inv);
    u16 q1 = mma::f2_e4m3x2(v.z * inv, v.w * inv);
    return u32(q0) | (u32(q1) << 16u);
}

struct DswIdx {
    u32 tid, wm, g, t, n_base, m_base, odd_g, lb_row, lb_half;
};

TESSERA_FN DswIdx dsw_make_idx(u32 k) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = warp >> 2u, wn = warp & 3u;
    return {
        tid, wm, g, t,
        wn << 4u,
        wm << 6u,
        (((k >> 8u) & 1u) & (g & 1u)) << 3u,
        ((lane >> 4u) << 3u) | (lane & 7u),
        (lane >> 3u) & 1u,
    };
}

struct DswEpi {
    const u8* xq;
    const u8* w1;
    const u8* w3;
    float* out;
    u32 m, n_ffn, k, n0, row_bytes, bx, by, pairs;
};

union alignas(16) DswSmem {
    struct {
        u32 sx[2][128][16];
        u32 sw[2][128][DSW_SW_W];
        u32 sxs[2][128];
        u64 bar[2];
    } k;
    struct {
        float out[128][68];
        u16 xs16[128];
    } e;
};

TESSERA_FN u32 dsw_make_wrc(u32 tid) {
    u32 wr0 = tid / 5u, wc0 = tid - wr0 * 5u;
    u32 i1 = tid + 256u, wr1 = i1 / 5u, wc1 = i1 - wr1 * 5u;
    u32 i2 = tid + 512u, wr2 = i2 / 5u, wc2 = i2 - wr2 * 5u;
    return wr0 | (wc0 << 7u) | (wr1 << 10u) | (wc1 << 17u) | (wr2 << 20u) | (wc2 << 27u);
}

TESSERA_FN void dsw_cp_w_row(
    u32 (*sw_st)[DSW_SW_W], const u8* base, u32 n0, u32 row_bytes, u32 wr, u32 wc, u64 s_off) {
    u32 row = n0 + (wr & 63u);
    u64 a = (u64(row) * row_bytes + s_off) & ~15ull;
    dsw_cp16_full(&sw_st[wr][wc << 2u], base + a + (wc << 4u));
}

template <bool LOAD_SXS>
TESSERA_FN void dsw_issue(
    u32 (*sx_st)[16], u32 (*sw_st)[DSW_SW_W], u32* sxs_dst, u64* bar,
    const volatile DswEpi* ep, u32 wrc, u32 tid, u32 s) {
    if (tid == 0u) {
        const u8* xq = ep->xq;
        u32 ek = ep->k, em = ep->m, eby = ep->by;
        u32 ns = ek >> 6u;
        dsw_mbar_expect_tx(bar, LOAD_SXS ? 8704u : 8192u);
        dsw_tma_1d(&sx_st[0][0], xq + (u64(eby) * ns + s) * 8192ull, 8192u, bar);
        if constexpr (LOAD_SXS) {
            u32 np = ek >> 7u, pair = s >> 1u;
            const u32* xs = reinterpret_cast<const u32*>(
                xq + u64((em + 127u) & ~127u) * ek);
            dsw_tma_1d(sxs_dst, xs + (u64(eby) * np + pair) * 128ull, 512u, bar);
        }
    }
    const u8* ew1 = ep->w1;
    const u8* ew3 = ep->w3;
    u32 en0 = ep->n0, erb = ep->row_bytes;
    u64 s_off = u64(s) * 66ull;
    u32 wr0 = wrc & 127u, wc0 = (wrc >> 7u) & 7u;
    dsw_cp_w_row(sw_st, ew1, en0, erb, wr0, wc0, s_off);
    u32 wr1 = (wrc >> 10u) & 127u, wc1 = (wrc >> 17u) & 7u;
    dsw_cp_w_row(sw_st, (wr1 < 64u) ? ew1 : ew3, en0, erb, wr1, wc1, s_off);
    if (tid < 128u) {
        u32 wr2 = (wrc >> 20u) & 127u, wc2 = (wrc >> 27u) & 7u;
        dsw_cp_w_row(sw_st, ew3, en0, erb, wr2, wc2, s_off);
    }
    matmul::cp_commit();
}

template <u32 SH, u32 C_BASE, u16 BB>
TESSERA_FN void dsw_run_k32(
    const u32 (*sw_st)[DSW_SW_W], const u32 (*sx_st)[16], const u32* sxs,
    u32 w0, u32 b0, const DswIdx& idx, float acc[2][8][4]) {
    u32 fa[2][4], sa[2];
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        // Gate (`w1`, rows 0..63) and up (`w3`, rows 64..127).
        u32 nr0 = idx.n_base + (ni << 6u) + idx.g, nr1 = nr0 + 8u;
        const u32* sw0 = sw_st[nr0];
        const u32* sw1 = sw_st[nr1];
        sa[ni] = u32(reinterpret_cast<const u8*>((idx.t & 1u) ? sw1 : sw0)[b0]);
        dsw_load_fa<SH>(sw0, sw1, w0, idx.t, fa[ni]);
    }
    u32 sx_base = dsw_smem(&sx_st[idx.m_base + idx.lb_row][dsw_swiz16(idx.lb_row, C_BASE | idx.lb_half)]);
    u32 fb_cur[4], fb_nxt[4];
    dsw_ldm4_off(fb_cur, sx_base);
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        if (q + 1u < 4u) dsw_ldm4_off(fb_nxt, sx_base + ((q + 1u) << 10u));
        u32 fb0[2] = {fb_cur[0], fb_cur[1]}, fb1[2] = {fb_cur[2], fb_cur[3]};
        u32 sb0 = sxs[idx.m_base + (q << 4u) + idx.g];
        u32 sb1 = sxs[idx.m_base + (q << 4u) + 8u + idx.g];
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            dsw_mma_mx8<BB>(acc[ni][q << 1u], fa[ni], fb0, sa[ni], sb0);
            dsw_mma_mx8<BB>(acc[ni][(q << 1u) + 1u], fa[ni], fb1, sa[ni], sb1);
        }
        if (q + 1u < 4u) {
            fb_cur[0] = fb_nxt[0]; fb_cur[1] = fb_nxt[1];
            fb_cur[2] = fb_nxt[2]; fb_cur[3] = fb_nxt[3];
        }
    }
}

template <u32 PAR, u16 BB0, u16 BB1>
TESSERA_FN void dsw_compute_k64(
    const u32 (*sw_st)[DSW_SW_W], const u32 (*sx_st)[16], const u32* sxs,
    u32 s, const DswIdx& idx, float acc[2][8][4]) {
    u32 rem = (((s & 7u) << 1u) + idx.odd_g) & 15u, w0 = rem >> 2u;
    constexpr u32 SH0 = (PAR == 0u) ? 8u : 24u;
    constexpr u32 SH1 = (PAR == 0u) ? 16u : 0u;
    constexpr u32 W1_ADD = (PAR == 0u) ? 8u : 9u;
    dsw_run_k32<SH0, 0u, BB0>(sw_st, sx_st, sxs, w0, rem, idx, acc);
    dsw_run_k32<SH1, 2u, BB1>(sw_st, sx_st, sxs, w0 + W1_ADD, rem + 33u, idx, acc);
}

#endif  // DSW_BLACKWELL

}  // namespace

extern "C" __global__ __launch_bounds__(DSW_THREADS, DSW_MIN_BLK)
void cuda_mxfp8_dual_swiglu_prep(
    const float* __restrict__ xpre,
    const u8* __restrict__ w1,
    const u8* __restrict__ w3,
    float* __restrict__ out,
    u32 m,
    u32 n_ffn,
    u32 k) {
#if DSW_BLACKWELL
    TESSERA_PDL();
    __shared__ DswSmem sm;
    __shared__ DswEpi epi;

    u32 nb = n_ffn >> 6u;
    u32 mb = (m + 127u) >> 7u;
    if (blockIdx.x >= nb || blockIdx.y >= mb) return;
    u32 bx = blockIdx.x, by = blockIdx.y;
    dsw_swizzle(nb, mb, blockIdx.x, blockIdx.y, bx, by);

    if (threadIdx.x == 0u) {
        epi = {
            reinterpret_cast<const u8*>(xpre),
            DSW_W(w1),
            DSW_W(w3),
            out,
            m,
            n_ffn,
            k,
            bx << 6u,
            (k >> 5u) * 33u,
            bx,
            by,
            k >> 7u,
        };
        dsw_mbar_init(&sm.k.bar[0], 1u);
        dsw_mbar_init(&sm.k.bar[1], 1u);
        dsw_fence_tma_init();
    }
    prim::block_sync();

    const volatile DswEpi* ep = &epi;
    float acc[2][8][4] = {};
    {
        u32 wrc = dsw_make_wrc(threadIdx.x);
        dsw_issue<true>(sm.k.sx[0], sm.k.sw[0], sm.k.sxs[0], &sm.k.bar[0], ep, wrc, threadIdx.x, 0u);
#pragma unroll 1
        for (u32 pair = 0u; pair < ep->pairs; pair++) {
            u32 s0 = pair << 1u, pbuf = pair & 1u, ph = pair & 1u;
            bool has_nxt = (pair + 1u) < ep->pairs;
            dsw_issue<false>(sm.k.sx[1], sm.k.sw[1], sm.k.sxs[pbuf], &sm.k.bar[1], ep, wrc, threadIdx.x, s0 + 1u);
            matmul::cp_wait1();
            dsw_mbar_wait(&sm.k.bar[0], ph);
            prim::block_sync();
            dsw_compute_k64<0u, 0u, 1u>(sm.k.sw[0], sm.k.sx[0], sm.k.sxs[pbuf], s0, dsw_make_idx(ep->k), acc);
            prim::block_sync();
            if (has_nxt) {
                dsw_issue<true>(sm.k.sx[0], sm.k.sw[0], sm.k.sxs[pbuf ^ 1u], &sm.k.bar[0], ep, wrc, threadIdx.x, s0 + 2u);
                matmul::cp_wait1();
            } else {
                matmul::cp_wait0();
            }
            dsw_mbar_wait(&sm.k.bar[1], ph);
            prim::block_sync();
            dsw_compute_k64<1u, 2u, 3u>(sm.k.sw[1], sm.k.sx[1], sm.k.sxs[pbuf], s0 + 1u, dsw_make_idx(ep->k), acc);
            if (has_nxt) prim::block_sync();
        }
    }

    // Fuse SwiGLU in registers and scatter into `sm.e.out`.
    prim::block_sync();
    {
        u32 et = threadIdx.x, ew = et >> 5u, el = et & 31u;
        u32 c0 = ((ew & 3u) << 4u) + (el >> 2u), c1 = c0 + 8u;
        u32 mb0 = (ew >> 2u) << 6u, lt2 = (el & 3u) << 1u;
#if defined(MX_RS)
        const float* sg = dsw_rs(w1, n_ffn, k);
        const float* su = dsw_rs(w3, n_ffn, k);
        u32 f0 = (ep->bx << 6u) + c0;
        float g0 = sg[f0], g1 = sg[f0 + 8u], u0 = su[f0], u1 = su[f0 + 8u];
#endif
#pragma unroll
        for (u32 mi = 0u; mi < 8u; mi++) {
            u32 lr = mb0 + (mi << 3u) + lt2;
            sm.e.out[lr][c0] = dsw_silu(DSW_RS(acc[0][mi][0], g0)) * DSW_RS(acc[1][mi][0], u0);
            sm.e.out[lr][c1] = dsw_silu(DSW_RS(acc[0][mi][2], g1)) * DSW_RS(acc[1][mi][2], u1);
            sm.e.out[lr + 1u][c0] = dsw_silu(DSW_RS(acc[0][mi][1], g0)) * DSW_RS(acc[1][mi][1], u0);
            sm.e.out[lr + 1u][c1] = dsw_silu(DSW_RS(acc[0][mi][3], g1)) * DSW_RS(acc[1][mi][3], u1);
        }
    }
    prim::block_sync();

    // Quantize sm.e.out[128][64] directly into TMA-swizzled MXFP8 xpre for w2.
    float* eo = ep->out;
    u32 em = ep->m, en = ep->n_ffn, ebx = ep->bx, eby = ep->by;
    u32 r0 = eby << 7u;
    u32 ns = en >> 6u;
    u32 tid = threadIdx.x;
    u32 rl = tid >> 2u;
    u32 sub4 = tid & 3u;
    u32* dst_tile = reinterpret_cast<u32*>(eo) + (u64(eby) * ns + ebx) * 2048ull;

#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        u32 r_in_128 = rl + (p << 6u);
        bool ok = (r0 + r_in_128) < em;
        const float4* rp = reinterpret_cast<const float4*>(&sm.e.out[r_in_128][sub4 << 4u]);
        float4 v0 = rp[0], v1 = rp[1], v2 = rp[2], v3 = rp[3];
        u32 uam = max(max(dsw_f4_umax(v0), dsw_f4_umax(v1)), max(dsw_f4_umax(v2), dsw_f4_umax(v3)));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
        u32 e = 127u;
        uint4 q = make_uint4(0u, 0u, 0u, 0u);
        if (ok) {
            float inv = 1.0f;
            e = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
            q = make_uint4(
                dsw_f4_e4m3(v0, inv),
                dsw_f4_e4m3(v1, inv),
                dsw_f4_e4m3(v2, inv),
                dsw_f4_e4m3(v3, inv));
        }
        *reinterpret_cast<uint4*>(&dst_tile[(r_in_128 << 4u) + dsw_swiz16(r_in_128, sub4)]) = q;
        u32 e_hi = __shfl_down_sync(0xFFFFFFFFu, e, 2u);
        if (sub4 == 0u) {
            sm.e.xs16[r_in_128] = u16((e & 0xFFu) | ((e_hi & 0xFFu) << 8u));
        }
    }
    prim::block_sync();

    if (tid < 128u) {
        u32 m_pad = ((em + 127u) >> 7u) << 7u;
        u16* xs_u16 = reinterpret_cast<u16*>(reinterpret_cast<u8*>(eo) + u64(m_pad) * u64(en));
        u32 pair = ebx >> 1u;
        u32 half = ebx & 1u;
        xs_u16[((u64(eby) * (en >> 7u) + pair) * 128ull + tid) * 2ull + half] = sm.e.xs16[tid];
    }
#else
    (void)xpre; (void)w1; (void)w3; (void)out; (void)m; (void)n_ffn; (void)k;
    __trap();
#endif
}

#endif  // TESSERA_CUDA
