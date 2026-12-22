// Warp-specialized MXFP8 prefill GEMM: 128 weight rows, 256 xpre rows.

#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include "mxfp8_tile.cuh"

#if defined(TESSERA_CUDA)
using namespace tessera;

#define CWS_THREADS 384
#ifndef CWS_STAGES
#define CWS_STAGES 3
#endif
#ifndef CWS_GROUP
#define CWS_GROUP 6
#endif
#ifndef CWS_DENSE
#define CWS_DENSE 0
#endif
// Weights in `mxfp8_tile` steps: one bulk copy per stage.
#ifndef CWS_TILE
#define CWS_TILE 0
#endif
#ifndef CWS_PAIRS
#define CWS_PAIRS 0
#endif
// Producer registers: packing weight rows needs three loaded stages.
#ifndef CWS_PREGS
#define CWS_PREGS ((CWS_DENSE && !CWS_TILE) ? 96 : 56)
#endif
// Packed weight rows feed `ldmatrix`.
#define CWS_LDM (CWS_DENSE || CWS_TILE)
// Registers per thread at launch, rounded down to 8.
#define CWS_POOL ((65536 / CWS_THREADS) / 8 * 8)
#define CWS_CREGS ((CWS_POOL * CWS_THREADS - 128 * CWS_PREGS) / 256 / 8 * 8)

namespace {

static_assert(128 * CWS_PREGS + 256 * CWS_CREGS <= CWS_POOL * CWS_THREADS, "setmaxnreg would wait forever");
static_assert(CWS_CREGS >= CWS_PREGS && CWS_CREGS <= 256, "MMA warps need the larger share");

#if CMX_BLACKWELL && !CMX_K32

template <u32 ST>
union alignas(16) CwsSmem {
    struct {
        u32 sx[ST][256][16];
#if CWS_TILE
        // Codes of 128 rows, then their u16 scale pairs.
        u32 swt[ST][2112];
#elif CWS_DENSE
        u32 swd[ST][128][16];
        u16 sws[ST][128];
#else
        u32 sw[ST][128][CMX_SW_W];
#endif
        u32 sxs[ST][256];
        u64 full[ST];
        u64 empty[ST];
    } k;
    float out[128][132];
    float dout[256][68];
};

// Weight rows and activation tiles of one CTA.
struct CwsSrc {
    const u8* xq;
    const u8* w0;
    const u8* w1;
    u32 m, k, r0, n0, rows, row_bytes;
    // Tail CTAs: column tiles taken, 0 elsewhere.
    u32 tail, rows1;
};

TESSERA_FN void cws_wait(u64* bar, u32 ph) {
    asm volatile("{.reg .pred p; CWS_W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra CWS_W;}\n"
                 :: "r"(cmx_smem(bar)), "r"(ph) : "memory");
}

TESSERA_FN void cws_arrive(u64* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(cmx_smem(bar)) : "memory");
}

TESSERA_FN void cws_cp_arrive(u64* bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(cmx_smem(bar)) : "memory");
}

// `CWS_GROUP` column tiles per group. Odd groups walk rows backwards.
TESSERA_FN void cws_swizzle(u32 nb, u32 mb, u32& bx, u32& by) {
    u32 lin = blockIdx.y * nb + blockIdx.x, grp = CWS_GROUP * mb;
    u32 gid = lin / grp, rem = lin - gid * grp, first = gid * CWS_GROUP, width = min(u32(CWS_GROUP), nb - first);
    by = rem / width;
    bx = first + (rem - by * width);
    if (gid & 1u) by = mb - 1u - by;
}

#if CWS_LDM
#if CWS_TILE
// A weight step: codes to `img`, scales to `sc`.
template <bool DUAL>
TESSERA_FN void cws_wstep(u8* img, u8* sc, const u8* w0, const u8* w1, u32 rr, u32 g, u64* bar) {
    if (DUAL) {
        // Per 64 tile rows: 32 gate, then 32 up rows.
#pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            u32 r = rr + (h << 5u);
            cmx_tma_1d(img + (h << 12u), w0 + r * 64u, 2048u, bar);
            cmx_tma_1d(img + (h << 12u) + 2048u, w1 + r * 64u, 2048u, bar);
            cmx_tma_1d(sc + (h << 7u), w0 + 8192u + r * 2u, 64u, bar);
            cmx_tma_1d(sc + (h << 7u) + 64u, w1 + 8192u + r * 2u, 64u, bar);
        }
    } else if (g == 128u && sc == img + 8192u) {
        cmx_tma_1d(img, w0, 8448u, bar);
    } else {
        cmx_tma_1d(img, w0, g * 64u, bar);
        cmx_tma_1d(sc, w0 + g * 64u, g * 2u, bar);
    }
}

// Thread 0 bulk-copies xpre tiles and weight steps.
template <u32 ST, bool DUAL>
TESSERA_FN void cws_produce(CwsSmem<ST>& sm, const CwsSrc& src, u32 pt) {
    if (pt != 0u) return;
    u32 ns = src.k >> 6u, np = src.k >> 7u, by0 = src.r0 >> 7u, slot = 0u, ph = 0u;
    bool hi = src.r0 + 128u < src.m;
    const u32* xs = reinterpret_cast<const u32*>(src.xq + u64((src.m + 127u) & ~127u) * src.k) + u64(by0) * np * 128ull;
    const u8* xt = src.xq + u64(by0) * ns * 8192ull;
    // A step of `g` rows: codes, then scale pairs.
    u32 g = DUAL ? 128u : src.rows, rr = src.n0 & 127u, rb = g * 66u;
    u64 skip = CWS_TILE_HEAD + u64(src.n0 & ~127u) * ns * 66ull;
    // A tail CTA's second column tile follows the first.
    u32 n1 = src.n0 + (DUAL ? 64u : 128u), g1 = DUAL ? 128u : src.rows1, rr1 = n1 & 127u, rb1 = g1 * 66u;
    u64 skip1 = CWS_TILE_HEAD + u64(n1 & ~127u) * ns * 66ull;
    u32 wbytes = rb + (src.tail == 2u ? rb1 : 0u);
#pragma unroll 1
    for (u32 s = 0u; s < ns; s++) {
        u64* bar = &sm.k.full[slot];
        cws_wait(&sm.k.empty[slot], ph ^ 1u);
        u8* img = reinterpret_cast<u8*>(sm.k.swt[slot]);
        cmx_mbar_expect_tx(bar, (hi ? 17408u : 8704u) + wbytes);
        cmx_tma_1d(&sm.k.sx[slot][0][0], xt + u64(s) * 8192ull, 8192u, bar);
        cmx_tma_1d(&sm.k.sxs[slot][0], xs + (s >> 1u) * 128u, 512u, bar);
        if (hi) {
            cmx_tma_1d(&sm.k.sx[slot][128][0], xt + (u64(ns) + s) * 8192ull, 8192u, bar);
            cmx_tma_1d(&sm.k.sxs[slot][128], xs + (np + (s >> 1u)) * 128u, 512u, bar);
        }
        cws_wstep<DUAL>(img, img + 8192u, src.w0 + skip + u64(s) * rb, src.w1 + skip + u64(s) * rb, rr, g, bar);
        if (src.tail == 2u) {
            // Into the activation stage's high half, unused here.
            u8* img1 = reinterpret_cast<u8*>(&sm.k.sx[slot][128][0]);
            u8* sc1 = reinterpret_cast<u8*>(&sm.k.sxs[slot][128]);
            cws_wstep<DUAL>(img1, sc1, src.w0 + skip1 + u64(s) * rb1, src.w1 + skip1 + u64(s) * rb1, rr1, g1, bar);
        }
        if (++slot == ST) { slot = 0u; ph ^= 1u; }
    }
}

#else
// Thread 0 sends xpre tiles. Threads pack weight rows.
template <u32 O>
TESSERA_FN void cws_pack(const u32 (&r)[20], u32 (&d)[16], u32& sc) {
    constexpr u32 W0 = (O + 1u) >> 2u, S0 = ((O + 1u) & 3u) * 8u, W1 = (O + 34u) >> 2u, S1 = ((O + 34u) & 3u) * 8u;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        d[i] = S0 ? __funnelshift_r(r[W0 + i], r[W0 + i + 1u], S0) : r[W0 + i];
        d[8u + i] = S1 ? __funnelshift_r(r[W1 + i], r[W1 + i + 1u], S1) : r[W1 + i];
    }
    sc = ((r[O >> 2u] >> ((O & 3u) * 8u)) & 0xFFu) | (((r[(O + 33u) >> 2u] >> (((O + 33u) & 3u) * 8u)) & 0xFFu) << 8u);
}

TESSERA_FN void cws_ldg(u64 a, u32 (&r)[20]) {
    const uint4* p = reinterpret_cast<const uint4*>(a & ~15ull);
#pragma unroll
    for (u32 i = 0u; i < 5u; i++) {
        uint4 v = __ldg(p + i);
        r[4u * i] = v.x; r[4u * i + 1u] = v.y; r[4u * i + 2u] = v.z; r[4u * i + 3u] = v.w;
    }
}

// Packs stage `s` from `raw`, then loads stage `s + 3`.
template <u32 ST>
TESSERA_FN void cws_put(CwsSmem<ST>& sm, u32 slot, u32 r, u64 wrow, u32 s, u32 ns, u32 (&raw)[20]) {
    u32 d[16], sc = 0u;
    switch (u32(wrow + u64(s) * 66ull) & 14u) {
    case 0u: cws_pack<0u>(raw, d, sc); break;
    case 2u: cws_pack<2u>(raw, d, sc); break;
    case 4u: cws_pack<4u>(raw, d, sc); break;
    case 6u: cws_pack<6u>(raw, d, sc); break;
    case 8u: cws_pack<8u>(raw, d, sc); break;
    case 10u: cws_pack<10u>(raw, d, sc); break;
    case 12u: cws_pack<12u>(raw, d, sc); break;
    default: cws_pack<14u>(raw, d, sc); break;
    }
#pragma unroll
    for (u32 c = 0u; c < 4u; c++) {
        *reinterpret_cast<uint4*>(&sm.k.swd[slot][r][lu_swiz16(r, c)]) = make_uint4(d[4u * c], d[4u * c + 1u], d[4u * c + 2u], d[4u * c + 3u]);
    }
    sm.k.sws[slot][r] = u16(sc);
    if (s + 3u < ns) cws_ldg(wrow + u64(s + 3u) * 66ull, raw);
}

template <u32 ST, bool DUAL>
TESSERA_FN void cws_produce(CwsSmem<ST>& sm, const CwsSrc& src, u32 pt) {
    u32 ns = src.k >> 6u, np = src.k >> 7u, by0 = src.r0 >> 7u, slot = 0u, ph = 0u, r = pt;
    bool hi = src.r0 + 128u < src.m, ok = r < src.rows;
    const u32* xs = reinterpret_cast<const u32*>(src.xq + u64((src.m + 127u) & ~127u) * src.k) + u64(by0) * np * 128ull;
    const u8* xt = src.xq + u64(by0) * ns * 8192ull;
    // Dual halves: 32 gate rows, then the same up rows.
    u32 row = DUAL ? (src.n0 + ((r >> 6u) << 5u) + (r & 31u)) : (src.n0 + (ok ? r : 0u));
    u64 wrow = reinterpret_cast<u64>((DUAL && (r & 32u)) ? src.w1 : src.w0) + u64(row) * src.row_bytes;
    u32 raw0[20], raw1[20], raw2[20];
    if (ok) {
        cws_ldg(wrow, raw0);
        cws_ldg(wrow + 66ull, raw1);
        cws_ldg(wrow + 132ull, raw2);
    }
    u32 rb = 0u;
#pragma unroll 1
    for (u32 s = 0u; s < ns; s++) {
        u64* bar = &sm.k.full[slot];
        if ((pt & 31u) == 0u) cws_wait(&sm.k.empty[slot], ph ^ 1u);
        __syncwarp();
        if (pt == 0u) {
            cmx_mbar_expect_tx(bar, hi ? 17408u : 8704u);
            cmx_tma_1d(&sm.k.sx[slot][0][0], xt + u64(s) * 8192ull, 8192u, bar);
            cmx_tma_1d(&sm.k.sxs[slot][0], xs + (s >> 1u) * 128u, 512u, bar);
            if (hi) {
                cmx_tma_1d(&sm.k.sx[slot][128][0], xt + (u64(ns) + s) * 8192ull, 8192u, bar);
                cmx_tma_1d(&sm.k.sxs[slot][128], xs + (np + (s >> 1u)) * 128u, 512u, bar);
            }
        }
        if (ok) {
            if (rb == 0u) cws_put(sm, slot, r, wrow, s, ns, raw0);
            else if (rb == 1u) cws_put(sm, slot, r, wrow, s, ns, raw1);
            else cws_put(sm, slot, r, wrow, s, ns, raw2);
        }
        rb = (rb == 2u) ? 0u : rb + 1u;
        cws_arrive(bar);
        if (++slot == ST) { slot = 0u; ph ^= 1u; }
    }
}
#endif

// One k32 step on packed weight rows.
template <u16 BB>
TESSERA_FN void cws_k32(const u32 (*swd)[16], const u16* sws, const u32 (*sx)[16], const u32* sxs, const CmxIdx& idx, u32 j, float acc[4][8][4]) {
    u32 lane = idx.tid & 31u, fa[4][4], sa[4], fb[4];
    u32 arow = idx.n_base + (((lane >> 3u) & 1u) << 3u) + (lane & 7u), achunk = (j << 1u) + (lane >> 4u);
#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++) {
        u32 rr = arow + (ni << 4u);
        cmx_ldm4_off(fa[ni], cmx_smem(&swd[rr][lu_swiz16(rr, achunk)]));
        u32 sr = idx.n_base + (ni << 4u) + idx.g + ((idx.t & 1u) << 3u);
        sa[ni] = u32(reinterpret_cast<const u8*>(sws)[(sr << 1u) + j]);
    }
    u32 sx_base = cmx_smem(&sx[idx.m_base + idx.lb_row][lu_swiz16(idx.lb_row, (j << 1u) | idx.lb_half)]);
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        cmx_ldm4_off(fb, sx_base + (q << 10u));
        u32 fb0[2] = {fb[0], fb[1]}, fb1[2] = {fb[2], fb[3]};
        u32 sb0 = sxs[idx.m_base + (q << 4u) + idx.g], sb1 = sxs[idx.m_base + (q << 4u) + 8u + idx.g];
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            mma::mma_mx8(acc[ni][q << 1u], fa[ni], fb0, sa[ni], sb0, 0u, BB);
            mma::mma_mx8(acc[ni][(q << 1u) + 1u], fa[ni], fb1, sa[ni], sb1, 0u, BB);
        }
    }
}

#if CWS_TILE
// Second-tile tail warps read the high activation half.
#define CWS_SWD(slot, wt) ((wt) ? reinterpret_cast<const u32(*)[16]>(&sm.k.sx[slot][128][0]) : reinterpret_cast<const u32(*)[16]>(sm.k.swt[slot]))
#define CWS_SWS(slot, wt) ((wt) ? reinterpret_cast<const u16*>(&sm.k.sxs[slot][128]) : reinterpret_cast<const u16*>(&sm.k.swt[slot][2048]))
#else
#define CWS_SWD(slot, wt) sm.k.swd[slot]
#define CWS_SWS(slot, wt) sm.k.sws[slot]
#endif

template <u32 ST, u32 P>
TESSERA_FN void cws_step(CwsSmem<ST>& sm, const CmxIdx& idx, u32 s, u32& slot, u32& ph, float acc[4][8][4], u32 wt) {
    (void)s;
    (void)wt;
    cws_wait(&sm.k.full[slot], ph);
    const u32 (*swd)[16] = CWS_SWD(slot, wt);
    const u16* sws = CWS_SWS(slot, wt);
    cws_k32<u16(2u * P)>(swd, sws, sm.k.sx[slot], sm.k.sxs[slot], idx, 0u, acc);
    cws_k32<u16(2u * P + 1u)>(swd, sws, sm.k.sx[slot], sm.k.sxs[slot], idx, 1u, acc);
    // TMA refills the slot: order this warp's reads before it.
    cmx_fence_tma_init();
    __syncwarp();
    if ((idx.tid & 31u) == 0u) cws_arrive(&sm.k.empty[slot]);
    if (++slot == ST) { slot = 0u; ph ^= 1u; }
}

#else
// Thread 0 sends xpre tiles. All threads copy weight chunks.
template <u32 ST, bool DUAL>
TESSERA_FN void cws_produce(CwsSmem<ST>& sm, const CwsSrc& src, u32 pt) {
    u32 ns = src.k >> 6u, np = src.k >> 7u, by0 = src.r0 >> 7u, slot = 0u, ph = 0u, ok = 0u, dst[5];
    bool hi = src.r0 + 128u < src.m;
    const u32* xs = reinterpret_cast<const u32*>(src.xq + u64((src.m + 127u) & ~127u) * src.k) + u64(by0) * np * 128ull;
    const u8* xt = src.xq + u64(by0) * ns * 8192ull;
    u64 wrow[5];
#pragma unroll
    for (u32 j = 0u; j < 5u; j++) {
        u32 i = pt + (j << 7u), r = i / 5u, c = i - r * 5u;
        // Dual halves: 32 gate rows, then the same up rows.
        u32 row = DUAL ? (src.n0 + ((r >> 6u) << 5u) + (r & 31u)) : (src.n0 + (r < src.rows ? r : 0u));
        const u8* w = (DUAL && (r & 32u)) ? src.w1 : src.w0;
        ok |= u32(r < src.rows) << j;
        wrow[j] = reinterpret_cast<u64>(w) + u64(row) * src.row_bytes;
        dst[j] = cmx_smem(&sm.k.sw[0][r][c << 2u]) | (c << 28u);
    }
#pragma unroll 1
    for (u32 s = 0u; s < ns; s++) {
        u64* bar = &sm.k.full[slot];
        if ((pt & 31u) == 0u) cws_wait(&sm.k.empty[slot], ph ^ 1u);
        __syncwarp();
        if (pt == 0u) {
            cmx_mbar_expect_tx(bar, hi ? 17408u : 8704u);
            cmx_tma_1d(&sm.k.sx[slot][0][0], xt + u64(s) * 8192ull, 8192u, bar);
            cmx_tma_1d(&sm.k.sxs[slot][0], xs + (s >> 1u) * 128u, 512u, bar);
            if (hi) {
                cmx_tma_1d(&sm.k.sx[slot][128][0], xt + (u64(ns) + s) * 8192ull, 8192u, bar);
                cmx_tma_1d(&sm.k.sxs[slot][128], xs + (np + (s >> 1u)) * 128u, 512u, bar);
            }
        }
        u64 s_off = u64(s) * 66ull;
        u32 so = slot * u32(sizeof(sm.k.sw[0]));
#pragma unroll
        for (u32 j = 0u; j < 5u; j++) {
            u64 g = ((wrow[j] + s_off) & ~15ull) + ((dst[j] >> 28u) << 4u);
            if (ok & (1u << j)) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((dst[j] & 0x0FFFFFFFu) + so), "l"(g));
            }
        }
        cws_cp_arrive(bar);
        if (++slot == ST) { slot = 0u; ph ^= 1u; }
    }
}

template <u32 ST, u32 P>
TESSERA_FN void cws_step(CwsSmem<ST>& sm, const CmxIdx& idx, u32 s, u32& slot, u32& ph, float acc[4][8][4], u32 wt) {
    (void)wt;
    cws_wait(&sm.k.full[slot], ph);
    cmx_compute_k64<4u, 4u, P, u16(2u * P), u16(2u * P + 1u)>(sm.k.sw[slot], sm.k.sx[slot], sm.k.sxs[slot], s, 0u, idx, acc);
    // TMA refills the slot: order this warp's reads before it.
    cmx_fence_tma_init();
    __syncwarp();
    if ((idx.tid & 31u) == 0u) cws_arrive(&sm.k.empty[slot]);
    if (++slot == ST) { slot = 0u; ph ^= 1u; }
}

#endif

// Producer and MMA warps. `epi` stores the MMA warps' tile.
template <u32 ST, bool DUAL, typename Epi>
TESSERA_FN void cws_tile(CwsSmem<ST>& sm, const CwsSrc& src, Epi&& epi) {
    u32 tid = threadIdx.x, warp = tid >> 5u;
    if (tid == 0u) {
        for (u32 s = 0u; s < ST; s++) {
            cmx_mbar_init(&sm.k.full[s], CWS_TILE ? 1u : 129u);
            cmx_mbar_init(&sm.k.empty[s], 8u);
        }
        cmx_fence_tma_init();
    }
    prim::block_sync();
    if (warp >= 8u) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(CWS_PREGS) : "memory");
        cws_produce<ST, DUAL>(sm, src, tid - 256u);
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(CWS_CREGS) : "memory");
    u32 lane = threadIdx.x & 31u, g = lane >> 2u, t = lane & 3u;
    CmxIdx idx = {tid, warp >> 1u, g, t, (warp & 1u) << 6u, (warp >> 1u) << 6u,
           (((src.k >> 8u) & 1u) & (g & 1u)) << 3u, ((lane >> 4u) << 3u) | (lane & 7u), (lane >> 3u) & 1u};
    u32 slot = 0u, ph = 0u;
    float acc[4][8][4] = {};
    // Tail CTAs: warps 0-3 take 64 rows each.
    u32 wt = src.tail ? (warp >> 1u) & 1u : 0u;
    bool live = src.tail ? warp < (src.tail << 1u) : src.r0 + idx.m_base < src.m;
    if (src.tail) idx.m_base = 0u;
    if (live) {
#pragma unroll 1
        for (u32 s = 0u; s < (src.k >> 6u); s += 2u) {
            cws_step<ST, 0u>(sm, idx, s, slot, ph, acc, wt);
            cws_step<ST, 1u>(sm, idx, s + 1u, slot, ph, acc, wt);
        }
    } else {
        // Rows all past `m`: keep only the stage handshakes.
#pragma unroll 1
        for (u32 s = 0u; s < (src.k >> 6u); s++) {
            cws_wait(&sm.k.full[slot], ph);
            __syncwarp();
            if ((idx.tid & 31u) == 0u) cws_arrive(&sm.k.empty[slot]);
            if (++slot == ST) { slot = 0u; ph ^= 1u; }
        }
    }
    epi(acc, idx);
}

// Tail: 64 rows of two column tiles, a pass each.
TESSERA_FN void cws_tail_store(CwsSmem<CWS_STAGES>& sm, const float (&acc)[4][8][4], const CmxIdx& idx, mma::y_t* out, u32 m, u32 n, u32 r0, u32 n0, u32 tiles) {
    u32 warp = idx.tid >> 5u, wt = (warp >> 1u) & 1u, sc4 = (idx.tid & 31u) << 2u;
#pragma unroll 1
    for (u32 pass = 0u; pass < 2u; pass++) {
        prefill_sync<256u>();
        if (warp < (tiles << 1u) && wt == pass) {
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 c0 = idx.n_base + (ni << 4u) + idx.g, c1 = c0 + 8u;
#pragma unroll
                for (u32 mi = 0u; mi < 8u; mi++) {
                    u32 lr = (mi << 3u) + (idx.t << 1u);
                    sm.out[lr][c0] = acc[ni][mi][0];
                    sm.out[lr][c1] = acc[ni][mi][2];
                    sm.out[lr + 1u][c0] = acc[ni][mi][1];
                    sm.out[lr + 1u][c1] = acc[ni][mi][3];
                }
            }
        }
        prefill_sync<256u>();
        u32 col = n0 + (pass << 7u) + sc4;
#pragma unroll 1
        for (u32 dr = warp; dr < 64u; dr += 8u) {
            if (r0 + dr < m && col < n && pass < tiles) {
                prefill_st_cs4(out + u64(r0 + dr) * n + col, *reinterpret_cast<const float4*>(&sm.out[dr][sc4]));
            }
        }
    }
}

// Even last-row CTAs of at most 64 rows: two tiles.
TESSERA_FN bool cws_tail(u32 m, u32 mb, u32 nb, u32 bx, u32 by, u32& tail) {
    tail = 0u;
#if CWS_TILE && CWS_PAIRS && !defined(MX_RS)
    if (by + 1u == mb && m - (by << 8u) <= 64u) {
        if (bx & 1u) return false;
        tail = bx + 1u < nb ? 2u : 1u;
    }
#else
    (void)m; (void)mb; (void)nb; (void)bx; (void)by;
#endif
    return true;
}

template <bool EPI>
TESSERA_FN void cws_mm_run(
    const float* __restrict__ xpre, const u8* __restrict__ w, const mma::o_t* __restrict__ other,
    const u8* __restrict__ bias_p, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode) {
    TESSERA_PDL();
    extern __shared__ uint4 raw_smem[];
    CwsSmem<CWS_STAGES>& sm = *reinterpret_cast<CwsSmem<CWS_STAGES>*>(raw_smem);
    u32 nb = (n + 127u) >> 7u, mb = (m + 255u) >> 8u, bx, by;
    if (blockIdx.x >= nb || blockIdx.y >= mb) return;
    cws_swizzle(nb, mb, bx, by);
    u32 tail = 0u, n1 = (bx + 1u) << 7u;
    if (!EPI && !cws_tail(m, mb, nb, bx, by, tail)) return;
    CwsSrc src = {reinterpret_cast<const u8*>(xpre), MX_RS_W(w), MX_RS_W(w), m, k, by << 8u, bx << 7u, min(128u, n - (bx << 7u)), (k >> 5u) * 33u,
                  tail, tail == 2u ? min(128u, n - n1) : 0u};
    cws_tile<CWS_STAGES, false>(sm, src, [&](const float (&acc)[4][8][4], const CmxIdx& idx) {
        if (src.tail) {
            cws_tail_store(sm, acc, idx, out, m, n, src.r0, src.n0, src.tail);
            return;
        }
        prefill_store_2pass<4u, 8u, 132u, 128u, 8u, EPI ? 2u : 0u, false, 2u, 256u>(
            sm.out, acc, other, bias_p, out, m, n, src.r0, src.n0, 0u, idx.wm, idx.n_base, idx.g, idx.t,
            idx.tid >> 5u, (idx.tid & 31u) << 2u, mode MX_RS_CS(w, n, k));
    });
}

TESSERA_FN float cws_silu(float x) {
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
    return x * r;
}

#if defined(MX_RS)
#define CWS_RS(v, s) ((v) * (s))
#define CWS_RS_DUAL , const float* __restrict__ sg, const float* __restrict__ su
#else
#define CWS_RS(v, s) (v)
#define CWS_RS_DUAL
#endif

// SwiGLU of 64 FFN columns, quantized as `w2` xpre.
TESSERA_FN void cws_dual_store(CwsSmem<CWS_STAGES>& sm, const float acc[4][8][4], const CmxIdx& idx, float* out, u32 m, u32 n_ffn, u32 r0, u32 bx, u32 tail CWS_RS_DUAL) {
    asm volatile("bar.sync 1, 256;" ::: "memory");
    // Tail CTAs stage the second column tile in rows 64-127.
    u32 warp = idx.tid >> 5u, wt = tail ? (warp >> 1u) & 1u : 0u, drow = wt << 6u;
    bool put = !tail || warp < (tail << 1u);
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 c0 = (idx.n_base >> 1u) + (ni << 4u) + idx.g;
#if defined(MX_RS)
        u32 f0 = (bx << 6u) + c0;
        float g0 = sg[f0], g1 = sg[f0 + 8u], u0 = su[f0], u1 = su[f0 + 8u];
#endif
#pragma unroll
        for (u32 mi = 0u; mi < 8u && put; mi++) {
            u32 lr = idx.m_base + drow + (mi << 3u) + (idx.t << 1u);
            sm.dout[lr][c0] = cws_silu(CWS_RS(acc[ni][mi][0], g0)) * CWS_RS(acc[ni + 2u][mi][0], u0);
            sm.dout[lr + 1u][c0] = cws_silu(CWS_RS(acc[ni][mi][1], g0)) * CWS_RS(acc[ni + 2u][mi][1], u0);
            sm.dout[lr][c0 + 8u] = cws_silu(CWS_RS(acc[ni][mi][2], g1)) * CWS_RS(acc[ni + 2u][mi][2], u1);
            sm.dout[lr + 1u][c0 + 8u] = cws_silu(CWS_RS(acc[ni][mi][3], g1)) * CWS_RS(acc[ni + 2u][mi][3], u1);
        }
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    u32 sub4 = idx.tid & 3u, ns = n_ffn >> 6u, np = n_ffn >> 7u, mb128 = (m + 127u) >> 7u;
    u16* xs16 = reinterpret_cast<u16*>(reinterpret_cast<u8*>(out) + u64(mb128 << 7u) * n_ffn);
#pragma unroll 1
    for (u32 r = idx.tid >> 2u; r < 256u; r += 64u) {
        // Tail rows: 64 per column tile, then padding.
        u32 xr = tail ? (r & 63u) | ((r >> 7u) << 6u) : r, bt = tail ? bx + ((r >> 6u) & 1u) : bx;
        u32 by128 = (r0 + xr) >> 7u, rt = xr & 127u;
        const float4* rp = reinterpret_cast<const float4*>(&sm.dout[tail ? r & 127u : r][sub4 << 4u]);
        float4 v0 = rp[0], v1 = rp[1], v2 = rp[2], v3 = rp[3];
        u32 uam = max(max(lu_f4_umax(v0), lu_f4_umax(v1)), max(lu_f4_umax(v2), lu_f4_umax(v3)));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
        u32 e = 127u;
        uint4 q = make_uint4(0u, 0u, 0u, 0u);
        if (r0 + xr < m) {
            float inv = 1.0f;
            e = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
            q = make_uint4(lu_f4_e4m3(v0, inv), lu_f4_e4m3(v1, inv), lu_f4_e4m3(v2, inv), lu_f4_e4m3(v3, inv));
        }
        u32 e_hi = __shfl_down_sync(0xFFFFFFFFu, e, 2u);
        if (by128 < mb128 && bt < ns) {
            u32* tile = reinterpret_cast<u32*>(out) + (u64(by128) * ns + bt) * 2048ull;
            *reinterpret_cast<uint4*>(&tile[(rt << 4u) + lu_swiz16(rt, sub4)]) = q;
            if (sub4 == 0u) xs16[((u64(by128) * np + (bt >> 1u)) * 128ull + rt) * 2ull + (bt & 1u)] = u16((e & 0xFFu) | ((e_hi & 0xFFu) << 8u));
        }
    }
}

TESSERA_FN void cws_dual_run(const float* __restrict__ xpre, const u8* __restrict__ w1, const u8* __restrict__ w3, float* __restrict__ out, u32 m, u32 n_ffn, u32 k) {
    TESSERA_PDL();
    extern __shared__ uint4 raw_smem[];
    CwsSmem<CWS_STAGES>& sm = *reinterpret_cast<CwsSmem<CWS_STAGES>*>(raw_smem);
    u32 nb = n_ffn >> 6u, mb = (m + 255u) >> 8u, bx, by;
    if (blockIdx.x >= nb || blockIdx.y >= mb) return;
    cws_swizzle(nb, mb, bx, by);
    u32 tail = 0u;
    if (!cws_tail(m, mb, nb, bx, by, tail)) return;
    CwsSrc src = {reinterpret_cast<const u8*>(xpre), MX_RS_W(w1), MX_RS_W(w3), m, k, by << 8u, bx << 6u, 128u, (k >> 5u) * 33u, tail, 128u};
    cws_tile<CWS_STAGES, true>(sm, src, [&](const float (&acc)[4][8][4], const CmxIdx& idx) {
        cws_dual_store(sm, acc, idx, out, m, n_ffn, src.r0, bx, src.tail MX_RS_CS(w1, n_ffn, k) MX_RS_CS(w3, n_ffn, k));
    });
}

#endif  // CMX_BLACKWELL && !CMX_K32

}  // namespace

#if CMX_BLACKWELL && !CMX_K32
#define CWS_BODY(LIVE, STUB) LIVE
#else
#define CWS_BODY(LIVE, STUB) STUB; __trap()
#endif
#define CWS_MIN_BLK 1
#define CWS_KERNEL(NAME, PARAMS, LIVE, STUB) \
    extern "C" __global__ __launch_bounds__(CWS_THREADS, CWS_MIN_BLK) void NAME PARAMS { CWS_BODY(LIVE, STUB); }
#if !defined(CWS_ENTRY) || CWS_ENTRY == 1
CWS_KERNEL(cuda_mxfp8_ws_plain, (const float* __restrict__ xpre, const u8* __restrict__ w, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k), (cws_mm_run<false>(xpre, w, nullptr, nullptr, out, m, n, k, 0u)), ((void)xpre, (void)w, (void)out, (void)m, (void)n, (void)k))
#endif
#if !defined(CWS_ENTRY) || CWS_ENTRY == 2
CWS_KERNEL(cuda_mxfp8_ws_epi, (const float* __restrict__ xpre, const u8* __restrict__ w, const mma::o_t* __restrict__ other, const u8* __restrict__ bias_p, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode), (cws_mm_run<true>(xpre, w, other, bias_p, out, m, n, k, mode)), ((void)xpre, (void)w, (void)other, (void)bias_p, (void)out, (void)m, (void)n, (void)k, (void)mode))
#endif
#if !defined(CWS_ENTRY) || CWS_ENTRY == 3
CWS_KERNEL(cuda_mxfp8_ws_dual, (const float* __restrict__ xpre, const u8* __restrict__ w1, const u8* __restrict__ w3, float* __restrict__ out, u32 m, u32 n_ffn, u32 k), (cws_dual_run(xpre, w1, w3, out, m, n_ffn, k)), ((void)xpre, (void)w1, (void)w3, (void)out, (void)m, (void)n_ffn, (void)k))
#endif
#undef CWS_KERNEL
#undef CWS_BODY

#endif  // TESSERA_CUDA
