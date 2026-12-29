// Blackwell FP4-activation (A4) NVFP4 GEMM kernels across M regimes.
#ifndef TESSERA_NVFP4_A4_CUH
#define TESSERA_NVFP4_A4_CUH

#if defined(TESSERA_CUDA) && NV4_A4 && defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)

#if NV4_MODE == 0
namespace {
// Four lanes unpack nine words into B fragments and scales.
TESSERA_FN u32 nv4_weight(const u8* w, u32 q, u64 pol, u32& b0, u32& b1) {
    u32 l, m, h, x, y, sc;
    nv4_chunk_raw(w, q, pol, l, m, h);
    nv4_chunk_unpack(l, m, h, q, x, y, sc);
    u32 p0 = __shfl_sync(0xffffffffu, x, q / 2u, 4);
    u32 p1 = __shfl_sync(0xffffffffu, y, q / 2u, 4);
    u32 p2 = __shfl_sync(0xffffffffu, x, 2u + q / 2u, 4);
    u32 p3 = __shfl_sync(0xffffffffu, y, 2u + q / 2u, 4);
    b0 = (q & 1u) ? p1 : p0;
    b1 = (q & 1u) ? p3 : p2;
    return nv4_scales(0xffffffffu, sc);
}

TESSERA_FN void nv4_load_a4(
    u32 (*sm_lo)[4], u32 (*sm_hi)[4], u32* sm_sc,
    const Nv4Block* x, u64 base, u32 m, u32 chunks, u32 c) {
    for (u32 idx = threadIdx.x; idx < NV4_BM * 8u; idx += NV4_THREADS) {
        u32 rm = idx >> 3u, wo = idx & 7u;
        u64 gr = base + rm;
        const u32* src = &x[(gr < m ? gr : 0ull) * chunks + c].p[wo];
        u32* dst = (wo < 4u) ? &sm_lo[rm][wo] : &sm_hi[rm][wo - 4u];
        nv4_cp4(dst, src, gr < m);
    }
    for (u32 rm = threadIdx.x; rm < NV4_BM; rm += NV4_THREADS) {
        u64 gr = base + rm;
        const u32* src = &x[(gr < m ? gr : 0ull) * chunks + c].scales;
        nv4_cp4(&sm_sc[rm], src, gr < m);
    }
    nv4_cp_commit();
}

TESSERA_FN void nv4_a4_step(
    float acc[NV4_TILES][NV4_NTILES][4], const u32 (*sm_lo)[4],
    const u32 (*sm_hi)[4], const u32* sm_sc, const u8* w,
    u64 col, u32 n, u64 row_bytes, u32 c, u64 pol, u32 r, u32 q) {
    if constexpr (NV4_TILES == 1u) {
        u32 a0 = sm_lo[r][q], a1 = sm_lo[r + 8u][q];
        u32 a2 = sm_hi[r][q], a3 = sm_hi[r + 8u][q];
        u32 sa = (q & 1u) ? sm_sc[r + 8u] : sm_sc[r];
#pragma unroll
        for (u32 nt = 0; nt < NV4_NTILES; nt++) {
            const u8* wr = nv4_wrow(w, col, nt, r, n, row_bytes);
            u32 b0, b1;
            u32 sb = nv4_weight(wr + u64(c) * 36ull, q, pol, b0, b1);
            u32 a[4] = {a0, a1, a2, a3};
            nv4_mma_nvf4(acc[0][nt], a, b0, b1, sa, sb);
        }
    } else {
        u32 b0[NV4_NTILES], b1[NV4_NTILES], sb[NV4_NTILES];
#pragma unroll
        for (u32 nt = 0; nt < NV4_NTILES; nt++) {
            const u8* wr = nv4_wrow(w, col, nt, r, n, row_bytes);
            sb[nt] = nv4_weight(wr + u64(c) * 36ull, q, pol, b0[nt], b1[nt]);
        }
#pragma unroll
        for (u32 j = 0; j < NV4_TILES; j++) {
            u32 rm0 = j * 16u + r, rm1 = rm0 + 8u;
            u32 a[4] = {sm_lo[rm0][q], sm_lo[rm1][q], sm_hi[rm0][q], sm_hi[rm1][q]};
            u32 sa = (q & 1u) ? sm_sc[rm1] : sm_sc[rm0];
#pragma unroll
            for (u32 nt = 0; nt < NV4_NTILES; nt++) {
                nv4_mma_nvf4(acc[j][nt], a, b0[nt], b1[nt], sa, sb[nt]);
            }
        }
    }
}
} // namespace
#endif

#if NV4_MODE == 1 || NV4_MODE == 2
namespace {
template <bool M32>
union Nv4A4SmallSmem {
    struct {
        u32 sm_b[2][16][148];
        u32 sm_a[M32 ? 32 : 16][M32 ? 64 : 128];
        u32 sm_sa[M32 ? 32 : 16][M32 ? 8 : 16];
    } p;
    float red[2][4][1][32][4];
};

// A4 M <= 32: 2x4 warps, BN=16, KCHUNKS=16, 3 CTAs/SM.
template <bool M32>
TESSERA_FN void nv4_a4_small_body(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags, u64 n0, float scale) {
    __shared__ __align__(16) Nv4A4SmallSmem<M32> sm;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 nw = warp >> 2u, kw = warp & 3u;
    u32 r = lane >> 2u, q = lane & 3u;
    u64 r0 = u64(blockIdx.y) * (M32 ? 32ull : 16ull);

    u32 chunks = k >> 6u;
    u32 n_stages = (chunks + 15u) >> 4u;
    u64 x_row_bytes = u64(k >> 1u);
    u64 x_sc_stride = u64(chunks);
    const u32* x_sc = reinterpret_cast<const u32*>(x + u64(m) * x_row_bytes);
    u64 w_row_bytes = u64(k >> 4u) * 9ull;
    const u8* w_end = w + 4ull + u64(n) * w_row_bytes;
    Nv4BStage576 bs;
    bs.init(w, w_end, n, n0, w_row_bytes, n_stages, lu_evict_pol(), warp, lane);

    u32 n_base = nw * 8u;
    u64 gnc = n0 + n_base + r;
    u32 w_off = static_cast<u32>(
        reinterpret_cast<u64>(w + 4ull + (gnc < n ? gnc : 0ull) * w_row_bytes) & 15ull) >> 2u;

    auto load_a = [&](u32 s, u32 pass) {
        if constexpr (!M32) {
            (void)pass;
            u32 c0 = s << 4u;
            u32 rm = tid >> 4u, vc = tid & 15u;
            u64 gr = r0 + rm;
            bool row_ok = (gr < m);
            uint4 va0 = (row_ok && c0 + (vc >> 1u) < chunks)
                            ? __ldg(reinterpret_cast<const uint4*>(x + gr * x_row_bytes + u64(c0) * 32ull + (u64(vc) << 4u)))
                            : make_uint4(0u, 0u, 0u, 0u);
            uint4 va1 = (row_ok && c0 + 8u + (vc >> 1u) < chunks)
                            ? __ldg(reinterpret_cast<const uint4*>(x + gr * x_row_bytes + u64(c0) * 32ull + (u64(16u + vc) << 4u)))
                            : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.p.sm_a[rm][vc << 2u]) = va0;
            *reinterpret_cast<uint4*>(&sm.p.sm_a[rm][(16u + vc) << 2u]) = va1;
            sm.p.sm_sa[rm][vc] = (row_ok && c0 + vc < chunks) ? __ldg(x_sc + gr * x_sc_stride + c0 + vc) : 0u;
        } else {
            u32 c0 = (s << 4u) + (pass << 3u);
            u32 rm = tid >> 3u, vc = tid & 7u;
            u64 gr = r0 + rm;
            u32 c = c0 + vc;
            if (gr < m && c < chunks) {
                const u8* xp = x + gr * x_row_bytes + u64(c) * 32ull;
                *reinterpret_cast<uint4*>(&sm.p.sm_a[rm][vc << 3u]) = __ldg(reinterpret_cast<const uint4*>(xp));
                *reinterpret_cast<uint4*>(&sm.p.sm_a[rm][(vc << 3u) + 4u]) = __ldg(reinterpret_cast<const uint4*>(xp + 16ull));
                sm.p.sm_sa[rm][vc] = __ldg(x_sc + gr * x_sc_stride + c);
            } else {
                *reinterpret_cast<uint4*>(&sm.p.sm_a[rm][vc << 3u]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm.p.sm_a[rm][(vc << 3u) + 4u]) = make_uint4(0u, 0u, 0u, 0u);
                sm.p.sm_sa[rm][vc] = 0u;
            }
        }
    };

    uint4 v0 = {}, v1 = {}, v2 = {};
    if (n_stages > 0u) {
        bs.prefetch(0u, v0, v1, v2);
        load_a(0u, 0u);
        bs.store(sm.p.sm_b[0], v0, v1, v2);
        prim::block_sync();
    }
    constexpr u32 MT = M32 ? 2u : 1u;
    float acc[MT][1][4] = {};

    auto run_m32_pass = [&](u32 st, u32 s, u32 pass_off) {
        if constexpr (M32) {
#pragma unroll
            for (u32 sub = 0u; sub < 2u; sub++) {
                u32 gc = (kw << 1u) + sub;
                u32 loc = pass_off + gc;
                u32 c = (s << 4u) + loc;
                if (c >= chunks) break;
                u32 b0, b1, sb;
                nv4_unpack_b_bl(sm.p.sm_b[st][n_base + r] + w_off + loc * 9u, q, b0, b1, sb);
                u32 sw = (gc << 3u) + q;
#pragma unroll
                for (u32 j = 0u; j < 2u; j++) {
                    if (r0 + j * 16u >= m) continue;
                    u32 rm0 = j * 16u + r, rm1 = rm0 + 8u;
                    u32 a[4] = {sm.p.sm_a[rm0][sw], sm.p.sm_a[rm1][sw],
                                sm.p.sm_a[rm0][sw + 4u], sm.p.sm_a[rm1][sw + 4u]};
                    u32 sa = sm.p.sm_sa[(q & 1u) ? rm1 : rm0][gc];
                    nv4_mma_nvf4(acc[j][0], a, b0, b1, sa, sb);
                }
            }
        }
    };

#pragma unroll 1
    for (u32 s = 0u; s < n_stages; s++) {
        u32 st = s & 1u, nxt = st ^ 1u;
        bool has_nxt = (s + 1u) < n_stages;
        if (has_nxt) bs.prefetch(s + 1u, v0, v1, v2);
        if constexpr (!M32) {
#pragma unroll
            for (u32 sub = 0u; sub < 4u; sub++) {
                u32 loc = ((sub & 2u) << 2u) + (kw << 1u) + (sub & 1u);
                u32 c = (s << 4u) + loc;
                if (c >= chunks) break;
                u32 b0, b1, sb;
                nv4_unpack_b_bl(sm.p.sm_b[st][n_base + r] + w_off + loc * 9u, q, b0, b1, sb);
                u32 sw = (loc << 3u) + q;
                u32 a[4] = {sm.p.sm_a[r][sw], sm.p.sm_a[r + 8u][sw],
                            sm.p.sm_a[r][sw + 4u], sm.p.sm_a[r + 8u][sw + 4u]};
                u32 sa = sm.p.sm_sa[(q & 1u) ? (r + 8u) : r][loc];
                nv4_mma_nvf4(acc[0][0], a, b0, b1, sa, sb);
            }
        } else {
            run_m32_pass(st, s, 0u);
            if ((s << 4u) + 8u < chunks) {
                prim::block_sync();
                load_a(s, 1u);
                prim::block_sync();
                run_m32_pass(st, s, 8u);
            }
        }
        if (has_nxt) {
            prim::block_sync();
            bs.store(sm.p.sm_b[nxt], v0, v1, v2);
            load_a(s + 1u, 0u);
            prim::block_sync();
        }
    }

    float head = *reinterpret_cast<const float*>(w) * scale;
#pragma unroll
    for (u32 j = 0u; j < MT; j++) {
        if (M32 && r0 + j * 16u >= m) break;
        prim::block_sync();
#pragma unroll
        for (u32 v = 0u; v < 4u; v++) sm.red[nw][kw][0][lane][v] = acc[j][0][v];
        prim::block_sync();
        if (kw == 0u) {
#pragma unroll
            for (u32 v = 0u; v < 4u; v++)
                acc[j][0][v] = sm.red[nw][0][0][lane][v] + sm.red[nw][1][0][lane][v]
                             + sm.red[nw][2][0][lane][v] + sm.red[nw][3][0][lane][v];
            nv4_store_tile<1u, 1u, false>(&acc[j], y, r0 + j * 16u, n0 + n_base, m, n, flags, head, r, q);
        }
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(NV4_T8, NV4_THREE) void tessera_nvfp4_a4(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE, float scale) {
    u64 col = u64(blockIdx.x) * 16ull;
    NV4_SELECT
    if (col >= n) return;
    nv4_a4_small_body<(NV4_MODE == 2)>(x, w, y, m, n, k, flags, col, scale);
}
#elif NV4_MODE == 6
// A4 M = 33..64: 2x4 warps, BN=32, double-buffered sm_a, 2 CTAs/SM.
extern "C" __global__ __launch_bounds__(NV4_T8, NV4_TWO) void tessera_nvfp4_a4(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE, float scale) {
    constexpr u32 MI = 4u, BM = 64u;
    union SmemUnion {
        struct {
            u32 sm_b[2][32][76];
            u32 sm_a[2][4][BM][8];
            u32 sm_sa[2][4][BM];
        } p;
        float red[2][4][2][32][4];
    };
    __shared__ __align__(16) SmemUnion sm;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 nw = warp >> 2u, kw = warp & 3u;
    u32 r = lane >> 2u, q = lane & 3u;
    u64 col = u64(blockIdx.x) * 32ull;
    NV4_SELECT
    if (col >= n) return;
    u64 n0 = col;
    u64 r0 = u64(blockIdx.y) * BM;

    u32 chunks = k >> 6u;
    u32 n_stages = (chunks + 7u) >> 3u;
    u64 x_row_bytes = u64(k >> 1u);
    u64 x_sc_stride = u64(chunks);
    const u32* x_sc = reinterpret_cast<const u32*>(x + u64(m) * x_row_bytes);
    u64 w_row_bytes = u64(k >> 4u) * 9ull;
    const u8* w_end = w + 4ull + u64(n) * w_row_bytes;
    Nv4BStage288 bs;
    bs.init(w, w_end, n, n0, w_row_bytes, n_stages, lu_evict_pol(), warp, lane);

    u32 n_base = nw * 16u;
    u32 w_off[2];
#pragma unroll
    for (u32 nt = 0u; nt < 2u; nt++) {
        u64 gnc = n0 + n_base + nt * 8u + r;
        w_off[nt] = static_cast<u32>(
            reinterpret_cast<u64>(w + 4ull + (gnc < n ? gnc : 0ull) * w_row_bytes) & 15ull) >> 2u;
    }

    auto load_a_quad = [&](u32 ast, u32 s, u32 sub) {
        u32 g_kw = tid >> 6u, g_tid = tid & 63u;
        u32 c = (s << 3u) + (g_kw << 1u) + sub;
        u32 rm = g_tid >> 1u, half = g_tid & 1u;
#pragma unroll
        for (u32 rep = 0u; rep < 2u; rep++) {
            u32 rr = rm + rep * 32u;
            u64 gr = r0 + rr;
            uint4 v = (gr < m && c < chunks)
                          ? __ldg(reinterpret_cast<const uint4*>(x + gr * x_row_bytes + u64(c) * 32ull + u64(half) * 16ull))
                          : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.p.sm_a[ast][g_kw][rr][half << 2u]) = v;
        }
        u64 gr = r0 + g_tid;
        sm.p.sm_sa[ast][g_kw][g_tid] = (gr < m && c < chunks) ? __ldg(x_sc + gr * x_sc_stride + c) : 0u;
    };

    uint4 v0 = {}, v1 = {}, v2 = {};
    if (n_stages > 0u) {
        bs.prefetch(0u, v0, v1, v2);
        load_a_quad(0u, 0u, 0u);
        bs.store(sm.p.sm_b[0], v0, v1, v2);
        prim::block_sync();
    }
    float acc[MI][2][4] = {};

    auto run_sub = [&](u32 st, u32 ast, u32 s, u32 sub) {
        u32 c = (s << 3u) + (kw << 1u) + sub;
        if (c >= chunks) return;
        u32 sm_w = ((kw << 1u) + sub) * 9u;
        u32 b0[2], b1[2], sb[2];
        nv4_unpack_b_bl(sm.p.sm_b[st][n_base + r] + w_off[0] + sm_w, q, b0[0], b1[0], sb[0]);
        nv4_unpack_b_bl(sm.p.sm_b[st][n_base + 8u + r] + w_off[1] + sm_w, q, b0[1], b1[1], sb[1]);
#pragma unroll
        for (u32 j = 0u; j < MI; j++) {
            if (r0 + j * 16u >= m) continue;
            u32 rm0 = j * 16u + r, rm1 = rm0 + 8u;
            u32 a[4] = {sm.p.sm_a[ast][kw][rm0][q], sm.p.sm_a[ast][kw][rm1][q],
                        sm.p.sm_a[ast][kw][rm0][q + 4u], sm.p.sm_a[ast][kw][rm1][q + 4u]};
            u32 sa = sm.p.sm_sa[ast][kw][(q & 1u) ? rm1 : rm0];
            nv4_mma_nvf4(acc[j][0], a, b0[0], b1[0], sa, sb[0]);
            nv4_mma_nvf4(acc[j][1], a, b0[1], b1[1], sa, sb[1]);
        }
    };

#pragma unroll 1
    for (u32 s = 0u; s < n_stages; s++) {
        u32 st = s & 1u, nxt = st ^ 1u;
        bool has_nxt = (s + 1u) < n_stages;
        if (has_nxt) bs.prefetch(s + 1u, v0, v1, v2);
        load_a_quad(1u, s, 1u);
        run_sub(st, 0u, s, 0u);
        prim::block_sync();
        if (has_nxt) load_a_quad(0u, s + 1u, 0u);
        run_sub(st, 1u, s, 1u);
        if (has_nxt) {
            bs.store(sm.p.sm_b[nxt], v0, v1, v2);
            prim::block_sync();
        }
    }

    float head = *reinterpret_cast<const float*>(w) * scale;
#pragma unroll
    for (u32 j = 0u; j < MI; j++) {
        if (r0 + j * 16u >= m) break;
        prim::block_sync();
#pragma unroll
        for (u32 nt = 0u; nt < 2u; nt++)
#pragma unroll
            for (u32 v = 0u; v < 4u; v++) sm.red[nw][kw][nt][lane][v] = acc[j][nt][v];
        prim::block_sync();
        if (kw == 0u) {
#pragma unroll
            for (u32 nt = 0u; nt < 2u; nt++)
#pragma unroll
                for (u32 v = 0u; v < 4u; v++)
                    acc[j][nt][v] = sm.red[nw][0][nt][lane][v] + sm.red[nw][1][nt][lane][v]
                                  + sm.red[nw][2][nt][lane][v] + sm.red[nw][3][nt][lane][v];
            nv4_store_tile<1u, 2u, false>(&acc[j], y, r0 + j * 16u, n0 + n_base, m, n, flags, head, r, q);
        }
    }
}
#elif NV4_MODE == 3
// A4 prefill 256x128x128 TMA-A static or dynamic scales.
struct alignas(128) Nv4A4PfSmem {
    union {
        struct {
            u32 a[3][256][16];
            u32 sa[3][256][2];
            u32 b[2][128][28];
        } pipe;
        u32 epi[8][16][20];
    };
    u64 bar[3];
};
static_assert(sizeof(Nv4A4PfSmem) == 84096u, "Nv4A4PfSmem size mismatch");

extern "C" __global__ __launch_bounds__(NV4_T8, NV4_ONE) void tessera_nvfp4_a4(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE, float scale) {
    extern __shared__ __align__(128) u8 raw_smem[];
    Nv4A4PfSmem& sm = *reinterpret_cast<Nv4A4PfSmem*>(raw_smem);

    u32 sw = (k >= 12288u) ? 4u : 8u;
    u32 bx = blockIdx.x, by = blockIdx.y;
    nv4_swizzle(gridDim.x, gridDim.y, blockIdx.x, blockIdx.y, bx, by, sw);
    u64 col = u64(bx) * 128ull;
    NV4_SELECT
    if (col >= n) return;
    u64 n0 = col;
    u64 r0 = u64(by) * 256ull;

    u32 tid = threadIdx.x;
    if (tid == 0u) {
        Nv4Bar::init(&sm.bar[0], 1u);
        Nv4Bar::init(&sm.bar[1], 1u);
        Nv4Bar::init(&sm.bar[2], 1u);
        Nv4Bar::fence_init();
    }
    prim::block_sync();

    u32 warp = tid >> 5u, lane = tid & 31u, r = lane >> 2u, q = lane & 3u;
    u32 m_base = (warp >> 2u) * 128u, n_base = (warp & 3u) * 32u;
    u32 lr = lane & 15u, lhalf = lane >> 4u;

    u32 ns = (k + 127u) >> 7u;
    u32 m_blk = ((m + 255u) >> 8u) << 1u;
    const u8* x_sc = x + u64(m_blk) * ns * 8192ull;
    const float* row_scales = reinterpret_cast<const float*>(x_sc + u64(m_blk) * ns * 1024ull);
    u64 w_row_bytes = u64(k >> 4u) * 9ull;
    const u8* w_end = w + 4ull + u64(n) * w_row_bytes;

    u32 br0 = tid >> 2u, bc = tid & 3u;
    u64 max_rp = reinterpret_cast<u64>(w + 4ull) + (n0 + 127ull) * w_row_bytes
               + u64(ns > 0u ? ns - 1u : 0u) * 72ull;
    u64 max_end = (max_rp & ~15ull) + 96ull;
    bool full_b = (n0 + 128ull <= n)
               && ((n0 > 0ull) || ((reinterpret_cast<u64>(w) & 15ull) == 0ull))
               && (max_end <= reinterpret_cast<u64>(w_end));
    u64 gn0 = n0 + br0, gn1 = n0 + br0 + 64u;
    u64 base0 = reinterpret_cast<u64>(w + 4ull) + (gn0 < n ? gn0 : 0ull) * w_row_bytes;
    u64 base1 = reinterpret_cast<u64>(w + 4ull) + (gn1 < n ? gn1 : 0ull) * w_row_bytes;

    u32 w_off_pack = 0u;
#pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++) {
        u64 gnc = n0 + n_base + nt * 8u + r;
        u64 addr = reinterpret_cast<u64>(w + 4ull) + (gnc < n ? gnc : 0ull) * w_row_bytes;
        w_off_pack |= (((static_cast<u32>(addr) & 15u) >> 2u) << (nt * 2u));
    }

    auto issue_a = [&](u32 st, u32 s) {
        if (tid == 0u) {
            u64 t0 = u64(by * 2u) * ns + s;
            u64 t1 = u64(by * 2u + 1u) * ns + s;
            Nv4Bar::expect_tx(&sm.bar[st], 16384u + 2048u);
            Nv4Bar::tma_1d(&sm.pipe.a[st][0][0], x + t0 * 8192ull, 8192u, &sm.bar[st]);
            Nv4Bar::tma_1d(&sm.pipe.a[st][128][0], x + t1 * 8192ull, 8192u, &sm.bar[st]);
            Nv4Bar::tma_1d(&sm.pipe.sa[st][0][0], x_sc + t0 * 1024ull, 1024u, &sm.bar[st]);
            Nv4Bar::tma_1d(&sm.pipe.sa[st][128][0], x_sc + t1 * 1024ull, 1024u, &sm.bar[st]);
        }
    };

    uint4 rb0 = {}, rb1 = {}, rb2 = {}, rb3 = {};
    auto ldg_b = [&](u32 s) {
        u64 rp0 = base0 + u64(s) * 72ull;
        u64 rp1 = base1 + u64(s) * 72ull;
        u32 o0 = static_cast<u32>(rp0) & 15u;
        u32 o1 = static_cast<u32>(rp1) & 15u;
        const u8* a0 = reinterpret_cast<const u8*>(rp0 & ~15ull);
        const u8* a1 = reinterpret_cast<const u8*>(rp1 & ~15ull);
        if (full_b) {
            rb0 = __ldg(reinterpret_cast<const uint4*>(a0 + (u64(bc) << 4u)));
            if (bc == 0u || (bc == 1u && o0 == 12u)) rb1 = __ldg(reinterpret_cast<const uint4*>(a0 + (u64(4u + bc) << 4u)));
            rb2 = __ldg(reinterpret_cast<const uint4*>(a1 + (u64(bc) << 4u)));
            if (bc == 0u || (bc == 1u && o1 == 12u)) rb3 = __ldg(reinterpret_cast<const uint4*>(a1 + (u64(4u + bc) << 4u)));
        } else {
            if (gn0 < n) {
                rb0 = nv4_ld_u4_safe(a0 + (u64(bc) << 4u), w, w_end);
                if (bc == 0u || (bc == 1u && o0 == 12u)) rb1 = nv4_ld_u4_safe(a0 + (u64(4u + bc) << 4u), w, w_end);
            } else {
                rb0 = make_uint4(0u, 0u, 0u, 0u); rb1 = make_uint4(0u, 0u, 0u, 0u);
            }
            if (gn1 < n) {
                rb2 = nv4_ld_u4_safe(a1 + (u64(bc) << 4u), w, w_end);
                if (bc == 0u || (bc == 1u && o1 == 12u)) rb3 = nv4_ld_u4_safe(a1 + (u64(4u + bc) << 4u), w, w_end);
            } else {
                rb2 = make_uint4(0u, 0u, 0u, 0u); rb3 = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto sts_b = [&](u32 st) {
        *reinterpret_cast<uint4*>(&sm.pipe.b[st][br0][bc << 2u]) = rb0;
        if (bc < 2u) *reinterpret_cast<uint4*>(&sm.pipe.b[st][br0][(4u + bc) << 2u]) = rb1;
        *reinterpret_cast<uint4*>(&sm.pipe.b[st][br0 + 64u][bc << 2u]) = rb2;
        if (bc < 2u) *reinterpret_cast<uint4*>(&sm.pipe.b[st][br0 + 64u][(4u + bc) << 2u]) = rb3;
    };

    if (ns > 0u) issue_a(0u, 0u);
    if (ns > 1u) issue_a(1u, 1u);
    if (ns > 0u) {
        ldg_b(0u);
        sts_b(0u);
        if (ns > 1u) ldg_b(1u);
        if (tid == 0u) Nv4Bar::wait(&sm.bar[0], 0u);
    }
    u32 a_slot = 0u, a_pf = (ns > 1u) ? 2u : 1u, a_ph = 0u;
    prim::block_sync();

    float acc[8][4][4] = {};
#pragma unroll 1
    for (u32 s = 0u; s < ns; s++) {
        bool has_nxt = (s + 1u) < ns;
        if (s + 2u < ns) { issue_a(a_pf, s + 2u); if (++a_pf == 3u) a_pf = 0u; }
        u32 bst = s & 1u, bnxt = bst ^ 1u;
        u32 s_w = (s & 1u) ? 2u : 0u;

#pragma unroll
        for (u32 sub = 0u; sub < 2u; sub++) {
            if (sub == 1u && !has_nxt && (k & 64u)) break;
            u32 b0[4], b1[4], sb[4];
#pragma unroll
            for (u32 nt = 0u; nt < 4u; nt++) {
                u32 wb = ((((w_off_pack >> (nt * 2u)) & 3u) + s_w) & 3u) + sub * 9u;
                nv4_unpack_b_bl(sm.pipe.b[bst][n_base + nt * 8u + r] + wb, q, b0[nt], b1[nt], sb[nt]);
            }
            u32 lc16 = (sub << 1u) | lhalf;
#pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                u32 rm = m_base + j * 16u + lr;
                u32 a[4];
                mma::ldmatrix_x4(a, &sm.pipe.a[a_slot][rm][nv4_swiz16(rm, lc16)]);
                u32 sa = sm.pipe.sa[a_slot][m_base + j * 16u + r + ((q & 1u) ? 8u : 0u)][sub];
#pragma unroll
                for (u32 nt = 0u; nt < 4u; nt++) nv4_mma_nvf4(acc[j][nt], a, b0[nt], b1[nt], sa, sb[nt]);
            }
        }
        if (++a_slot == 3u) { a_slot = 0u; a_ph ^= 1u; }
        if (has_nxt) {
            sts_b(bnxt);
            if (s + 2u < ns) ldg_b(s + 2u);
            if (tid == 0u) Nv4Bar::wait(&sm.bar[a_slot], a_ph);
            prim::block_sync();
        }
    }
    prim::block_sync();

    float w_head = *reinterpret_cast<const float*>(w);
    bool dyn_sc = (scale == 0.0f);
    float static_head = w_head * scale;

    if ((flags & 2u) != 0u && (n & 7u) == 0u && (reinterpret_cast<u64>(y) & 15ull) == 0ull) {
        nv4_epi_bf16_vec<8u, 20u, false, 2u, true>(
            acc, reinterpret_cast<u16*>(y), sm.epi[warp], r0 + m_base, n0 + n_base,
            m, n, w_head, static_head, dyn_sc, row_scales, r, q, lane);
    } else if (!dyn_sc) {
        nv4_store_tile<8u, 4u, true>(acc, y, r0 + m_base, n0 + n_base, m, n, flags, static_head, r, q);
    } else {
        nv4_epi_scalar<8u>(
            acc, y, r0 + m_base, n0 + n_base, m, n, flags,
            w_head, static_head, true, row_scales, r, q);
    }
}
#elif NV4_MODE == 0
extern "C" __global__ __launch_bounds__(NV4_THREADS) void tessera_nvfp4_a4(
    const Nv4Block* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags NV4_MORE, float scale) {
    __shared__ u32 sm_lo[2][NV4_BM][4];
    __shared__ u32 sm_hi[2][NV4_BM][4];
    __shared__ u32 sm_sc[2][NV4_BM];
    u32 chunks = k >> 6u;
    u64 base = u64(blockIdx.y) * NV4_BM;
    nv4_load_a4(sm_lo[0], sm_hi[0], sm_sc[0], x, base, m, chunks, 0u);
    nv4_cp_wait();
    prim::block_sync();
    u32 lane = threadIdx.x & 31u, r = lane >> 2u, q = lane & 3u;
    u64 col = (u64(blockIdx.x) * NV4_WARPS + (threadIdx.x >> 5u)) * (8u * NV4_NTILES);
    NV4_SELECT
    bool active = col < n;
    u64 row_bytes = u64(k >> 4u) * 9ull;
    u64 pol = nv4_pol();
    float acc[NV4_TILES][NV4_NTILES][4] = {};
#pragma unroll 1
    for (u32 c = 0; c < chunks; c++) {
        u32 st = c & 1u, nxt = st ^ 1u;
        if (c + 1u < chunks) {
            nv4_load_a4(sm_lo[nxt], sm_hi[nxt], sm_sc[nxt], x, base, m, chunks, c + 1u);
        }
        if (active) {
            nv4_a4_step(acc, sm_lo[st], sm_hi[st], sm_sc[st], w, col, n, row_bytes, c, pol, r, q);
        }
        if (c + 1u < chunks) {
            nv4_cp_wait();
            prim::block_sync();
        }
    }
    if (!active) return;
    float head = *reinterpret_cast<const float*>(w) * scale;
    nv4_store_tile<NV4_TILES, NV4_NTILES, false>(acc, y, base, col, m, n, flags, head, r, q);
}
#endif

#endif
#endif
