// Warp-specialized 2D TMA MXFP8 prefill GEMM (128x128x128).
#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include "prefill_util.cuh"

#if defined(TESSERA_CUDA)

using namespace tessera;

#define WS128_THREADS 288
#define WS128_MIN_BLK 1
#define WS128_STAGES 2u
#ifndef WS128_W_STAGES
#define WS128_W_STAGES 2
#endif

struct alignas(64) WsTmaDesc {
    unsigned long long opaque[16];
};

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define WS128_BLACKWELL 1
#else
#define WS128_BLACKWELL 0
#endif

#if WS128_BLACKWELL

TESSERA_FN u32 ws_smem(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

TESSERA_FN void ws_mbar_init(u64* bar, u32 n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(ws_smem(bar)), "r"(n));
}

TESSERA_FN void ws_mbar_expect_tx(u64* bar, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(ws_smem(bar)), "r"(bytes) : "memory");
}

TESSERA_FN void ws_mbar_arrive(u64* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(ws_smem(bar)) : "memory");
}

TESSERA_FN void ws_mbar_wait(u64* bar, u32 phase) {
    asm volatile(
        "{.reg .pred p; WS_MW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra WS_MW;}\n"
        :: "r"(ws_smem(bar)), "r"(phase) : "memory");
}

TESSERA_FN void ws_tma_1d(void* smem, const void* gmem, u32 bytes, u64* bar) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(ws_smem(smem)), "l"(gmem), "r"(bytes), "r"(ws_smem(bar)) : "memory");
}

TESSERA_FN void ws_tma_2d(void* smem, const WsTmaDesc* desc, u32 c0, u32 c1, u64* bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(ws_smem(smem)), "l"(desc), "r"(c0), "r"(c1), "r"(ws_smem(bar)) : "memory");
}

#if WS128_W_STAGES > 2
constexpr u32 WDepth = WS128_W_STAGES;
constexpr u32 XHalves = WDepth == 4 ? 2u : 1u;

// Rings span tiles. Full starts at zero, empty at one.
template <u32 Depth>
struct WsRing {
    u32 slot = 0u, phase = 0u;
    TESSERA_FN void next() {
        if (++slot == Depth) {
            slot = 0u;
            phase ^= 1u;
        }
    }
};

TESSERA_FN bool ws_ready(u64* bar, u32 phase) {
    u32 ready;
    asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 1;"
                 " selp.u32 %0, 1, 0, p;}\n"
                 : "=r"(ready) : "r"(ws_smem(bar)), "r"(phase) : "memory");
    return ready != 0u;
}

struct alignas(128) WsSmem {
    u32 sw[WDepth][128][32];
    u32 sx[2][2 / XHalves][128][16];
    u32 sxs[WDepth == 4 ? 4 : 2][128];
    u32 sws[3][512];
    u64 w_full[WDepth], w_empty[WDepth], x_full[2], x_empty[2], sws_empty[3];
};
// Epilogue follows: 4096 bytes for plain BF16, otherwise 9216.
static_assert(sizeof(WsSmem) == (WDepth == 4 ? 90240u : 89216u), "WsSmem ring size");
#else
struct alignas(128) WsSmem {
    u32 sw[WS128_STAGES][128][32];
    u32 sx[WS128_STAGES][2][128][16];
    u32 sxs[WS128_STAGES][128];
    u32 sws[2][512];
    u64 full[WS128_STAGES];
    u64 empty[WS128_STAGES];
    u64 pad[12];
    union {
        u32 bf16[8][8][16];
        float f32[8][8][36];
    } epi;
};
static_assert(sizeof(WsSmem) == 80000u, "WsSmem size mismatch");
#endif

struct WsTile {
    const WsTmaDesc* w_map;
    const WsTmaDesc* ws_map;
    mma::y_t* out;
    u32 n, r0, n0, sp, pair0, pair1;
};

TESSERA_FN void ws_swizzle(u32 nb, u32 mb, u32 lin, bool do_swiz, u32& bx, u32& by) {
    if (!do_swiz) {
        by = lin / nb;
        bx = lin - by * nb;
        return;
    }
    u32 band_by0 = 0u;
    u32 band_mb = mb;
#ifdef WS128_BAND
    if (mb > WS128_BAND) {
        u32 band_tiles = u32(WS128_BAND) * nb;
        u32 bid = lin / band_tiles;
        lin -= bid * band_tiles;
        band_by0 = bid * u32(WS128_BAND);
        band_mb = min(u32(WS128_BAND), mb - band_by0);
    }
#endif
#ifdef WS128_SWIZ
    constexpr u32 sw = WS128_SWIZ;
#else
    constexpr u32 sw = 8u;
#endif
    u32 grp = band_mb * sw, gid = lin / grp, rem = lin - gid * grp;
    u32 first_n = gid * sw, width = min(sw, nb - first_n);
    u32 local_by = rem / width;
    by = band_by0 + local_by;
    bx = first_n + (rem - local_by * width);
}

template <u32 COUNT, bool SPLIT, bool PROD>
TESSERA_FN WsTile ws_decode_tile(
    u32 tile, u32 m, u32 n0, u32 n1, u32 n2, u32 pairs, u32 ks,
    mma::y_t* y0, mma::y_t* y1, mma::y_t* y2,
    const WsTmaDesc* w0m, const WsTmaDesc* ws0m,
    const WsTmaDesc* w1m, const WsTmaDesc* ws1m,
    const WsTmaDesc* w2m, const WsTmaDesc* ws2m) {
    u32 nb0 = (n0 + 127u) >> 7u;
    u32 nb1 = (COUNT >= 2u) ? ((n1 + 127u) >> 7u) : 0u;
    u32 nb2 = (COUNT == 3u) ? ((n2 + 127u) >> 7u) : 0u;
    u32 nb = nb0 + nb1 + nb2, mb = (m + 127u) >> 7u;
    u32 per_p = nb * mb;
    u32 sp = SPLIT ? (tile / per_p) : 0u;
    u32 lin = SPLIT ? (tile - sp * per_p) : tile;
    u32 bx = 0u, by = 0u;
#ifdef WS128_SWIZ
    ws_swizzle(nb, mb, lin, mb > 1u && nb > WS128_SWIZ, bx, by);
#else
    ws_swizzle(nb, mb, lin, mb > 1u && nb > ((COUNT == 1u) ? 8u : 16u), bx, by);
#endif
    u32 pair0 = 0u, pair1 = 0u;
    if constexpr (PROD) {
        pair0 = SPLIT ? ((sp * pairs) / ks) : 0u;
        pair1 = SPLIT ? (((sp + 1u) * pairs) / ks) : pairs;
    }
    if constexpr (COUNT == 1u) {
        return {PROD ? w0m : nullptr, PROD ? ws0m : nullptr, PROD ? nullptr : y0, n0, by << 7u, bx << 7u, sp, pair0, pair1};
    } else if (bx < nb0) {
        return {PROD ? w0m : nullptr, PROD ? ws0m : nullptr, PROD ? nullptr : y0, n0, by << 7u, bx << 7u, sp, pair0, pair1};
    } else if (COUNT == 2u || bx < nb0 + nb1) {
        mma::y_t* o = PROD ? nullptr : (SPLIT ? (y0 + u64(ks) * m * n0) : y1);
        return {PROD ? w1m : nullptr, PROD ? ws1m : nullptr, o, n1, by << 7u, (bx - nb0) << 7u, sp, pair0, pair1};
    } else {
        mma::y_t* o = PROD ? nullptr : (SPLIT ? (y0 + u64(ks) * m * (u64(n0) + n1)) : y2);
        return {PROD ? w2m : nullptr, PROD ? ws2m : nullptr, o, n2, by << 7u, (bx - nb0 - nb1) << 7u, sp, pair0, pair1};
    }
}

template <u16 KS>
TESSERA_FN void ws_mma_k32(
    u32 sw_base, u32 sx_base, u32 sa0, u32 sa1, const u32 sb[8], float acc[2][8][4]) {
    u32 fa0[4], fa1[4];
    u32 sw_k = sw_base ^ (u32(KS) << 5u);
    prefill_ldm4_off(fa0, sw_k);
    prefill_ldm4_off(fa1, sw_k + 2048u);
#if WS128_W_STAGES == 4
    u32 sx_k = sx_base ^ ((u32(KS) & 1u) << 5u);
#else
    u32 sx_k = (sx_base + ((u32(KS) & 2u) << 12u)) ^ ((u32(KS) & 1u) << 5u);
#endif
    u32 fb[4];
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        prefill_ldm4_off(fb, sx_k + (q << 10u));
        u32 fb0[2] = {fb[0], fb[1]}, fb1[2] = {fb[2], fb[3]};
        mma::mma_mx8(acc[0][q << 1u], fa0, fb0, sa0, sb[q << 1u], KS, KS);
        mma::mma_mx8(acc[0][(q << 1u) + 1u], fa0, fb1, sa0, sb[(q << 1u) + 1u], KS, KS);
        mma::mma_mx8(acc[1][q << 1u], fa1, fb0, sa1, sb[q << 1u], KS, KS);
        mma::mma_mx8(acc[1][(q << 1u) + 1u], fa1, fb1, sa1, sb[(q << 1u) + 1u], KS, KS);
    }
}

TESSERA_FN void ws_compute_k128(
#if WS128_W_STAGES > 2
    WsSmem& sm, u32 st, u32 sws_slot, u32 sp_in4, WsRing<2>& x, u32 lane,
#else
    const WsSmem& sm, u32 st, u32 sws_slot, u32 sp_in4,
#endif
    u32 sw_off, u32 sx_off, u32 sa_r0, u32 sb_r0, float acc[2][8][4]) {
    u32 sa0 = sm.sws[sws_slot][(sa_r0 << 2u) + sp_in4];
    u32 sa1 = sm.sws[sws_slot][((sa_r0 + 16u) << 2u) + sp_in4];
#if WS128_W_STAGES > 2
    ws_mbar_wait(&sm.x_full[x.slot], x.phase);
    u32 xs = WDepth == 4 ? st : x.slot;
#else
    u32 xs = st;
#endif
    u32 sb[8];
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        sb[q << 1u] = sm.sxs[xs][sb_r0 + (q << 4u)];
        sb[(q << 1u) + 1u] = sm.sxs[xs][sb_r0 + (q << 4u) + 8u];
    }
    u32 sw_base = ws_smem(&sm.sw[st][0][0]) + sw_off;
#if WS128_W_STAGES > 2
    u32 sx_base = ws_smem(&sm.sx[x.slot][0][0][0]) + sx_off;
#else
    u32 sx_base = ws_smem(&sm.sx[st][0][0][0]) + sx_off;
#endif
    ws_mma_k32<0u>(sw_base, sx_base, sa0, sa1, sb, acc);
    ws_mma_k32<1u>(sw_base, sx_base, sa0, sa1, sb, acc);
#if WS128_W_STAGES == 4
    __syncwarp();
    if (lane == 0u) ws_mbar_arrive(&sm.x_empty[x.slot]);
    x.next();
    ws_mbar_wait(&sm.x_full[x.slot], x.phase);
    sx_base = ws_smem(&sm.sx[x.slot][0][0][0]) + sx_off;
#endif
    ws_mma_k32<2u>(sw_base, sx_base, sa0, sa1, sb, acc);
    ws_mma_k32<3u>(sw_base, sx_base, sa0, sa1, sb, acc);
}

TESSERA_FN void ws_f32_stage(
    float (*fbuf)[36], u32 lr, u32 g, const float a0[4], const float a1[4]) {
    fbuf[lr][g] = a0[0];
    fbuf[lr][g + 8u] = a0[2];
    fbuf[lr + 1u][g] = a0[1];
    fbuf[lr + 1u][g + 8u] = a0[3];
    fbuf[lr][g + 16u] = a1[0];
    fbuf[lr][g + 24u] = a1[2];
    fbuf[lr + 1u][g + 16u] = a1[1];
    fbuf[lr + 1u][g + 24u] = a1[3];
}

TESSERA_FN void ws_pick_acc(const float acc[8][4], u32 mi, float out[4]) {
    u32 b0 = mi & 1u, b1 = (mi >> 1u) & 1u, b2 = mi >> 2u;
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        float a01 = b0 ? acc[1][j] : acc[0][j];
        float a23 = b0 ? acc[3][j] : acc[2][j];
        float a45 = b0 ? acc[5][j] : acc[4][j];
        float a67 = b0 ? acc[7][j] : acc[6][j];
        float lo = b1 ? a23 : a01;
        float hi = b1 ? a67 : a45;
        out[j] = b2 ? hi : lo;
    }
}

template <bool EPI, bool SPLIT>
TESSERA_FN void ws_epilogue(
    WsSmem& sm, const float acc[2][8][4], const WsTile& tile,
    const mma::o_t* other, const u8* bias_p, u32 m, u32 mode, u32 tid) {
    u32 warp = tid >> 5u, lane = tid & 31u, wm = warp >> 2u, wn = warp & 3u;
    u32 g = lane >> 2u, t = lane & 3u;
    u32 n = tile.n, r0 = tile.r0, n0 = tile.n0;
    mma::y_t* out = tile.out;
#if defined(Y_BF16)
    if constexpr (!EPI && !SPLIT) {
#if WS128_W_STAGES > 2
        auto bbuf = reinterpret_cast<u32 (*)[16]>(&sm + 1) + warp * 8u;
#else
        u32 (*bbuf)[16] = sm.epi.bf16[warp];
#endif
        u32 odd = g & 1u, sel = odd ? 0x7632u : 0x5410u;
        u32 gh = g >> 1u, lr = (t << 1u) + odd;
        u32 c0 = (t << 2u) + gh;
        u32 sr = lane >> 2u, sc = lane & 3u;
        u32 swiz_sc = (sc ^ (sr >> 1u)) << 2u;
        u32 col = n0 + (wn << 5u) + (sc << 3u), r_warp = r0 + (wm << 6u);
#pragma unroll
        for (u32 mi = 0u; mi < 8u; mi++) {
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 p0 = mma::f32x2_to_bf16x2(acc[ni][mi][0], acc[ni][mi][1]);
                u32 p1 = mma::f32x2_to_bf16x2(acc[ni][mi][2], acc[ni][mi][3]);
                u32 q0 = __shfl_xor_sync(0xFFFFFFFFu, p0, 4u);
                u32 q1 = __shfl_xor_sync(0xFFFFFFFFu, p1, 4u);
                u32 hc = c0 ^ (ni << 3u);
                bbuf[lr][hc] = odd ? __byte_perm(q0, p0, sel) : __byte_perm(p0, q0, sel);
                bbuf[lr][hc ^ 4u] = odd ? __byte_perm(q1, p1, sel) : __byte_perm(p1, q1, sel);
            }
            __syncwarp();
            if (col < n) {
                u32 row = r_warp + (mi << 3u) + sr;
                if (row < m) {
                    uint4 v = *reinterpret_cast<const uint4*>(&bbuf[sr][swiz_sc]);
                    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(out + u64(row) * n + col), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
                }
            }
            if (mi < 7u) __syncwarp();
        }
        return;
    }
#endif
#if WS128_W_STAGES > 2
    auto fbuf = reinterpret_cast<float (*)[36]>(&sm + 1) + warp * 8u;
#else
    float (*fbuf)[36] = sm.epi.f32[warp];
#endif
    u32 sr = lane >> 3u, sc4 = (lane & 7u) << 2u;
    u32 col = n0 + (wn << 5u) + sc4, r_warp = r0 + (wm << 6u), lr = t << 1u;
    float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (EPI && !SPLIT) {
        if (col < n && mode != 0u) {
            u32 code = epi::code(mode);
            if (code == EPI_BIAS_ADD) matmul::load_b4(bias_p, col, epi::bias_bf16(mode), b);
            else if (epi::per_col(code)) mma::load_o4(other + col, b);
        }
    }
    if constexpr (EPI) {
#pragma unroll 1
        for (u32 mi = 0u; mi < 8u; mi++) {
            float a0[4], a1[4];
            ws_pick_acc(acc[0], mi, a0);
            ws_pick_acc(acc[1], mi, a1);
            ws_f32_stage(fbuf, lr, g, a0, a1);
            __syncwarp();
            if (col < n) {
#pragma unroll 1
                for (u32 dr = 0u; dr < 8u; dr += 4u) {
                    u32 row = r_warp + (mi << 3u) + sr + dr;
                    if (row < m) {
                        float4 v = *reinterpret_cast<const float4*>(&fbuf[sr + dr][sc4]);
                        prefill_epi_st4(out, other, u64(row) * n + col, b, v, mode);
                    }
                }
            }
            if (mi < 7u) __syncwarp();
        }
        return;
    }
#pragma unroll
    for (u32 mi = 0u; mi < 8u; mi++) {
        ws_f32_stage(fbuf, lr, g, acc[0][mi], acc[1][mi]);
        __syncwarp();
        if (col < n) {
            u32 row0 = r_warp + (mi << 3u) + sr;
            if (row0 < m) {
                float4 v0 = *reinterpret_cast<const float4*>(&fbuf[sr][sc4]);
                u64 off0 = u64(SPLIT ? (tile.sp * m + row0) : row0) * n + col;
                if constexpr (SPLIT) prefill_st_l2_4(out + off0, v0);
                else prefill_st_cs4(out + off0, v0);
            }
            u32 row1 = row0 + 4u;
            if (row1 < m) {
                float4 v1 = *reinterpret_cast<const float4*>(&fbuf[sr + 4u][sc4]);
                u64 off1 = u64(SPLIT ? (tile.sp * m + row1) : row1) * n + col;
                if constexpr (SPLIT) prefill_st_l2_4(out + off1, v1);
                else prefill_st_cs4(out + off1, v1);
            }
        }
        if (mi < 7u) __syncwarp();
    }
}

template <u32 COUNT, bool EPI, bool SPLIT>
TESSERA_FN void ws128_run(
    const float* __restrict__ xpre,
    const mma::o_t* __restrict__ other, const u8* __restrict__ bias_p,
    mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1, mma::y_t* __restrict__ y2,
    u32 m, u32 n0, u32 n1, u32 n2, u32 k, u32 ks, u32 mode,
    const WsTmaDesc* w0m, const WsTmaDesc* ws0m,
    const WsTmaDesc* w1m, const WsTmaDesc* ws1m,
    const WsTmaDesc* w2m, const WsTmaDesc* ws2m) {
    extern __shared__ __align__(128) u8 raw_smem[];
    WsSmem& sm = *reinterpret_cast<WsSmem*>(raw_smem);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (tid == 0u) {
#if WS128_W_STAGES > 2
#pragma unroll
        for (u32 s = 0; s < WDepth; ++s) {
            ws_mbar_init(&sm.w_full[s], 1u);
            ws_mbar_init(&sm.w_empty[s], 8u);
        }
#pragma unroll
        for (u32 s = 0; s < 2; ++s) {
            ws_mbar_init(&sm.x_full[s], 1u);
            ws_mbar_init(&sm.x_empty[s], 8u);
        }
#pragma unroll
        for (u32 s = 0; s < 3; ++s) ws_mbar_init(&sm.sws_empty[s], 8u);
#else
#pragma unroll
        for (u32 s = 0u; s < WS128_STAGES; s++) {
            ws_mbar_init(&sm.full[s], 1u);
            ws_mbar_init(&sm.empty[s], 8u);
        }
#endif
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    prim::block_sync();

    u32 nb = ((n0 + 127u) >> 7u)
           + ((COUNT >= 2u) ? ((n1 + 127u) >> 7u) : 0u)
           + ((COUNT == 3u) ? ((n2 + 127u) >> 7u) : 0u);
    u32 mb = (m + 127u) >> 7u;
    u32 total_tiles = nb * mb * (SPLIT ? ks : 1u);
    u32 cta_id = blockIdx.y * gridDim.x + blockIdx.x;
    u32 cta_stride = gridDim.x * gridDim.y;
    u32 pairs = k >> 7u;

    if (warp == 8u) {
        if (lane != 0u) return;
        const u8* xq = reinterpret_cast<const u8*>(xpre);
        const u8* xs = xq + u64((m + 127u) & ~127u) * u64(k);
#if WS128_W_STAGES > 2
        WsRing<WDepth> w;
        WsRing<2> x;
        WsRing<3> scales;
        // Independent cursors let W cross tiles before X.
        auto decode = [&](u32 id) {
            return ws_decode_tile<COUNT, SPLIT, true>(
                id, m, n0, n1, n2, pairs, ks, nullptr, nullptr, nullptr,
                w0m, ws0m, w1m, ws1m, w2m, ws2m);
        };
        u32 wi = cta_id, xi = cta_id, half = 0u;
        WsTile wt = decode(wi), xt = wt;
        u32 wp = wt.pair0, xp = xt.pair0;
#pragma unroll 1
        while (wi < total_tiles || xi < total_tiles) {
            if (wi < total_tiles && wp == wt.pair1) {
                wi += cta_stride;
                if (wi < total_tiles) { wt = decode(wi); wp = wt.pair0; }
            }
            bool group = wp == wt.pair0 || (wp & 3u) == 0u;
            if (wi < total_tiles && wp < wt.pair1 && ws_ready(&sm.w_empty[w.slot], w.phase ^ 1u)
                && (!group || ws_ready(&sm.sws_empty[scales.slot], scales.phase ^ 1u))) {
                u64* bar = &sm.w_full[w.slot];
                ws_mbar_expect_tx(bar, 16384u + (group ? 2048u : 0u) + (WDepth == 4 ? 512u : 0u));
                ws_tma_2d(sm.sw[w.slot], wt.w_map, wp << 7u, wt.n0, bar);
                if (group) {
                    ws_tma_2d(sm.sws[scales.slot], wt.ws_map, (wp & ~3u) << 2u, wt.n0, bar);
                    scales.next();
                }
                if constexpr (WDepth == 4) {
                    u64 idx = u64(wt.r0 >> 7u) * pairs + wp;
                    ws_tma_1d(sm.sxs[w.slot], xs + (idx << 9u), 512u, bar);
                }
                ++wp;
                w.next();
            }
            if (xi < total_tiles && xp == xt.pair1) {
                xi += cta_stride;
                if (xi < total_tiles) { xt = decode(xi); xp = xt.pair0; }
            }
            if (xi < total_tiles && xp < xt.pair1 && ws_ready(&sm.x_empty[x.slot], x.phase ^ 1u)) {
                u64 idx = u64(xt.r0 >> 7u) * pairs + xp;
                u64* bar = &sm.x_full[x.slot];
                ws_mbar_expect_tx(bar, WDepth == 4 ? 8192u : 16896u);
                ws_tma_1d(sm.sx[x.slot], xq + (idx << 14u) + half * 8192u, 16384u / XHalves, bar);
                if constexpr (WDepth == 3) ws_tma_1d(sm.sxs[x.slot], xs + (idx << 9u), 512u, bar);
                if (++half == XHalves) { half = 0u; ++xp; }
                x.next();
            }
        }
#else
        u32 p_state = 2u, p_sws = 1u;
        for (u32 tile_id = cta_id; tile_id < total_tiles; tile_id += cta_stride) {
            WsTile tile = ws_decode_tile<COUNT, SPLIT, true>(
                tile_id, m, n0, n1, n2, pairs, ks, nullptr, nullptr, nullptr,
                w0m, ws0m, w1m, ws1m, w2m, ws2m);
            u32 by = tile.r0 >> 7u;
#pragma unroll 1
            for (u32 pair = tile.pair0; pair < tile.pair1; pair++) {
                u32 p_st = p_state & 1u, p_ph = (p_state >> 1u) & 1u;
                ws_mbar_wait(&sm.empty[p_st], p_ph);
                bool load_ws = (pair == tile.pair0) || ((pair & 3u) == 0u);
                if (load_ws) p_sws ^= 1u;
                ws_mbar_expect_tx(&sm.full[p_st], 33280u + (load_ws ? 2048u : 0u));
                ws_tma_2d(&sm.sw[p_st][0][0], tile.w_map, pair << 7u, tile.n0, &sm.full[p_st]);
                u64 x_idx = u64(by) * u64(pairs) + u64(pair);
                ws_tma_1d(&sm.sx[p_st][0][0][0], xq + (x_idx << 14u), 16384u, &sm.full[p_st]);
                ws_tma_1d(&sm.sxs[p_st][0], xs + (x_idx << 9u), 512u, &sm.full[p_st]);
                if (load_ws) {
                    ws_tma_2d(&sm.sws[p_sws][0], tile.ws_map, (pair & ~3u) << 2u, tile.n0, &sm.full[p_st]);
                }
                p_state++;
            }
        }
#endif
        return;
    }

    u32 wm = warp >> 2u, wn = warp & 3u, g = lane >> 2u, t = lane & 3u;
    u32 n_base = wn << 5u, m_base = wm << 6u;
    u32 la_row = lane & 15u, la_half = lane >> 4u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u), lb_half = (lane >> 3u) & 1u;
    u32 sm_off = (((n_base + la_row) << 7u) + ((la_half ^ (la_row & 7u)) << 4u))
               | ((((m_base + lb_row) << 6u) + (lu_swiz16(lb_row, lb_half) << 2u)) << 16u);
    u32 sc_idx = (n_base + g + ((t & 1u) << 3u)) | ((m_base + g) << 8u);

#if WS128_W_STAGES > 2
    WsRing<WDepth> w;
    WsRing<2> x;
    WsRing<3> scales;
#else
    u32 c_state = 4u;
#endif
    for (u32 tile_id = cta_id; tile_id < total_tiles; tile_id += cta_stride) {
        u32 pair = 0u, pair1 = pairs;
        if constexpr (SPLIT) {
            u32 sp = tile_id / (nb * mb);
            pair = (sp * pairs) / ks;
            pair1 = ((sp + 1u) * pairs) / ks;
#if WS128_W_STAGES == 2
            if (pair < pair1 && (pair & 3u) != 0u) c_state ^= 4u;
#endif
        }
        float acc[2][8][4] = {};
#pragma unroll 1
        for (; pair < pair1; pair++) {
#if WS128_W_STAGES > 2
            ws_mbar_wait(&sm.w_full[w.slot], w.phase);
            ws_compute_k128(sm, w.slot, scales.slot, pair & 3u, x, lane,
                sm_off & 0xFFFFu, sm_off >> 16u, sc_idx & 0xFFu, sc_idx >> 8u, acc);
            __syncwarp();
            bool last = (pair & 3u) == 3u || pair + 1u == pair1;
            if (lane == 0u) {
                ws_mbar_arrive(&sm.x_empty[x.slot]);
                ws_mbar_arrive(&sm.w_empty[w.slot]);
                if (last) ws_mbar_arrive(&sm.sws_empty[scales.slot]);
            }
            if (last) scales.next();
            w.next();
            x.next();
#else
            if ((pair & 3u) == 0u) c_state ^= 4u;
            u32 c_st = c_state & 1u, c_ph = (c_state >> 1u) & 1u;
            ws_mbar_wait(&sm.full[c_st], c_ph);
            ws_compute_k128(
                sm, c_st, (c_state >> 2u) & 1u, pair & 3u,
                sm_off & 0xFFFFu, sm_off >> 16u, sc_idx & 0xFFu, sc_idx >> 8u, acc);
            __syncwarp();
            if (lane == 0u) ws_mbar_arrive(&sm.empty[c_st]);
            c_state = (c_state & 4u) | ((c_state + 1u) & 3u);
#endif
        }
        WsTile tile = ws_decode_tile<COUNT, SPLIT, false>(
            tile_id, m, n0, n1, n2, 0u, ks, y0, y1, y2,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        ws_epilogue<EPI, SPLIT>(sm, acc, tile, other, bias_p, m, mode, tid);
    }
}

#endif  // WS128_BLACKWELL

}  // namespace

#if WS128_BLACKWELL
#define WS128_BODY(...) __VA_ARGS__
#else
#define WS128_BODY(...)
#endif

#define WS128_TMA_PAIR(I) const __grid_constant__ WsTmaDesc w##I##m, const __grid_constant__ WsTmaDesc ws##I##m
#define WS128_ENTRY(NAME, PARAMS, ...) \
    extern "C" __global__ __launch_bounds__(WS128_THREADS, WS128_MIN_BLK) void NAME PARAMS { WS128_BODY(__VA_ARGS__); }
#define WS128_M1(E, S, O, B, M, K, KS, MD) ws128_run<1u, E, S>(xpre, O, B, out, nullptr, nullptr, M, n, 0u, 0u, K, KS, MD, &w0m, &ws0m, nullptr, nullptr, nullptr, nullptr)
#define WS128_M2(S, Y0, Y1, KS) ws128_run<2u, false, S>(xpre, nullptr, nullptr, Y0, Y1, nullptr, m, n0, n1, 0u, k, KS, 0u, &w0m, &ws0m, &w1m, &ws1m, nullptr, nullptr)
#define WS128_M3(S, Y0, Y1, Y2, KS) ws128_run<3u, false, S>(xpre, nullptr, nullptr, Y0, Y1, Y2, m, n0, n1, n2, k, KS, 0u, &w0m, &ws0m, &w1m, &ws1m, &w2m, &ws2m)

WS128_ENTRY(cuda_mxfp8p_ws128_plain, (const float* __restrict__ xpre, const u8* __restrict__, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, WS128_TMA_PAIR(0)), WS128_M1(false, false, nullptr, nullptr, m, k, 1u, 0u))
WS128_ENTRY(cuda_mxfp8p_ws128_epi, (const float* __restrict__ xpre, const u8* __restrict__, const mma::o_t* __restrict__ other, const u8* __restrict__ bias_p, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode, WS128_TMA_PAIR(0)), WS128_M1(true, false, other, bias_p, m, k, 1u, mode))
WS128_ENTRY(cuda_mxfp8p_ws128_sk, (const float* __restrict__ xpre, const u8* __restrict__, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 ks, WS128_TMA_PAIR(0)), WS128_M1(false, true, nullptr, nullptr, m, k, ks, 0u))
WS128_ENTRY(cuda_mxfp8p_ws128_m2, (const float* __restrict__ xpre, const u8* __restrict__, const u8* __restrict__, mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1, u32 m, u32 n0, u32 n1, u32 k, WS128_TMA_PAIR(0), WS128_TMA_PAIR(1)), WS128_M2(false, y0, y1, 1u))
WS128_ENTRY(cuda_mxfp8p_ws128_m3, (const float* __restrict__ xpre, const u8* __restrict__, const u8* __restrict__, const u8* __restrict__, mma::y_t* __restrict__ y0, mma::y_t* __restrict__ y1, mma::y_t* __restrict__ y2, u32 m, u32 n0, u32 n1, u32 n2, u32 k, WS128_TMA_PAIR(0), WS128_TMA_PAIR(1), WS128_TMA_PAIR(2)), WS128_M3(false, y0, y1, y2, 1u))
WS128_ENTRY(cuda_mxfp8p_ws128_m2_sk, (const float* __restrict__ xpre, const u8* __restrict__, const u8* __restrict__, mma::y_t* __restrict__ part, u32 m, u32 n0, u32 n1, u32 k, u32 ks, WS128_TMA_PAIR(0), WS128_TMA_PAIR(1)), WS128_M2(true, part, nullptr, ks))
WS128_ENTRY(cuda_mxfp8p_ws128_m3_sk, (const float* __restrict__ xpre, const u8* __restrict__, const u8* __restrict__, const u8* __restrict__, mma::y_t* __restrict__ part, u32 m, u32 n0, u32 n1, u32 n2, u32 k, u32 ks, WS128_TMA_PAIR(0), WS128_TMA_PAIR(1), WS128_TMA_PAIR(2)), WS128_M3(true, part, nullptr, nullptr, ks))

#undef WS128_M3
#undef WS128_M2
#undef WS128_M1
#undef WS128_TMA_PAIR
#undef WS128_ENTRY
#undef WS128_BODY
#endif  // TESSERA_CUDA
