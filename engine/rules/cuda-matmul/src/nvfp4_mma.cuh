// Blackwell small-M and prefill BF16-TC NVFP4 MMA bodies.
#ifndef TESSERA_NVFP4_MMA_CUH
#define TESSERA_NVFP4_MMA_CUH

#if defined(TESSERA_CUDA)

namespace {

#if NV4_MODE == 1 || NV4_MODE == 2 || NV4_MODE == 3
// Loads BF16 or F32-to-BF16 activation vector for sm_121a MMA.
TESSERA_FN uint4 nv4_load_a_vec(
    const u8* x, u64 gr, u32 m, u32 k, u32 c, u32 c16, u32 chunks, u32 flags) {
    if (gr >= m || c >= chunks) return make_uint4(0u, 0u, 0u, 0u);
    if (flags & 1u) {
        return nv4_load_u16x8(x + (gr * k + u64(c) * 64ull + u64(c16) * 8ull) * 2ull);
    }
    const float* xp = reinterpret_cast<const float*>(x) + gr * k + u64(c) * 64ull + u64(c16) * 8ull;
    float4 a = nv4_load_f32x4(xp);
    float4 b = nv4_load_f32x4(xp + 4u);
    return make_uint4(prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
                      prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
}

struct Nv4MmaSmallCtx {
    Nv4BStage288 bs;
    float head_post;
    u64 w_row_bytes;
    u32 pre_mask;
    u32 pe_bias;
    u32 chunks;
    u32 n_stages;

    TESSERA_FN void init(const u8* w, u32 n, u32 k, u64 n0, u32 warp, u32 lane) {
        u32 pre_b2 = 0x3F803F80u;
        head_post = 0.0f;
        nv4_pre_scale(*reinterpret_cast<const float*>(w), pre_b2, head_post);
        pre_mask = (pre_b2 != 0u) ? 0xFFFFu : 0u;
        pe_bias = (pre_b2 & 0x7F80u) + (97u << 7u);
        chunks = k >> 6u;
        n_stages = (chunks + 7u) >> 3u;
        w_row_bytes = u64(k >> 4u) * 9ull;
        const u8* w_end = w + 4ull + u64(n) * w_row_bytes;
        bs.init(w, w_end, n, n0, w_row_bytes, n_stages, lu_evict_pol(), warp, lane);
    }
};

template <bool M32>
union Nv4MmaSmallSmem;

template <>
union Nv4MmaSmallSmem<false> {
    struct {
        u32 sm_b[2][32][76];
        u32 sm_a[2][4][16][32];
    } p;
    float red[2][4][2][32][4];
};

template <>
union Nv4MmaSmallSmem<true> {
    struct {
        u32 sm_b[2][32][76];
        u32 sm_a[2][2][32][32];
    } p;
    float red[4][2][32][4];
};

#if NV4_MODE == 1 || NV4_MODE == 2
// M <= 32 BF16-TC MMA: BN=32, KCHUNKS=8, 2 CTAs/SM.
template <bool M32>
TESSERA_FN void nv4_mma_small_body(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags, u64 n0) {
    __shared__ __align__(16) Nv4MmaSmallSmem<M32> sm;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 nw = M32 ? (warp >> 1u) : (warp >> 2u);
    u32 kw = M32 ? (warp & 1u) : (warp & 3u);
    u32 r = lane >> 2u, q = lane & 3u;
    u32 lr = lane & 15u, lhalf = lane >> 4u;
    u64 r0 = u64(blockIdx.y) * (M32 ? 32ull : 16ull);

    Nv4MmaSmallCtx ctx;
    ctx.init(w, n, k, n0, warp, lane);

    u32 n_base = nw * (M32 ? 8u : 16u);
    u32 w_off_b[2] = {};
#pragma unroll
    for (u32 nt = 0u; nt < (M32 ? 1u : 2u); nt++) {
        u64 gnc = n0 + n_base + nt * 8u + r;
        w_off_b[nt] = static_cast<u32>(
            reinterpret_cast<u64>(w + 4ull + (gnc < n ? gnc : 0ull) * ctx.w_row_bytes) & 15ull);
    }

    auto load_a = [&](u32 ast, u32 s_or_c0, u32 sub) {
        if constexpr (!M32) {
            u32 g_tid = tid & 63u;
            u32 g_kw = tid >> 6u;
            u32 c = (s_or_c0 << 3u) + (g_kw << 1u) + sub;
#pragma unroll
            for (u32 idx = g_tid; idx < 128u; idx += 64u) {
                u32 rm = idx >> 3u, c16 = idx & 7u;
                u32 sw = (c16 ^ (rm & 7u)) << 2u;
                *reinterpret_cast<uint4*>(&sm.p.sm_a[ast][g_kw][rm][sw]) =
                    nv4_load_a_vec(x, r0 + rm, m, k, c, c16, ctx.chunks, flags);
            }
        } else {
            (void)sub;
            u32 sub_tid = tid & 127u;
            u32 side = tid >> 7u;
            u32 c = s_or_c0 + (side << 2u);
#pragma unroll
            for (u32 idx = sub_tid; idx < 256u; idx += 128u) {
                u32 rm = idx >> 3u, c16 = idx & 7u;
                u32 sw = (c16 ^ (rm & 7u)) << 2u;
                *reinterpret_cast<uint4*>(&sm.p.sm_a[ast][side][rm][sw]) =
                    nv4_load_a_vec(x, r0 + rm, m, k, c, c16, ctx.chunks, flags);
            }
        }
    };

    uint4 v0 = {}, v1 = {}, v2 = {};
    if (ctx.n_stages > 0u) {
        ctx.bs.prefetch(0u, v0, v1, v2);
        load_a(0u, 0u, 0u);
        ctx.bs.store(sm.p.sm_b[0], v0, v1, v2);
        prim::block_sync();
    }
    constexpr u32 MT = M32 ? 2u : 1u;
    constexpr u32 NT = M32 ? 1u : 2u;
    float acc[MT][NT][4] = {};

#pragma unroll 1
    for (u32 s = 0u; s < ctx.n_stages; s++) {
        u32 st = s & 1u, nxt = st ^ 1u;
        bool has_nxt = (s + 1u) < ctx.n_stages;
        if (has_nxt) ctx.bs.prefetch(s + 1u, v0, v1, v2);
        if constexpr (!M32) {
            load_a(1u, s, 1u);
#pragma unroll 1
            for (u32 sub = 0u; sub < 2u; sub++) {
                u32 c = (s << 3u) + (kw << 1u) + sub;
                if (c < ctx.chunks) {
                    u32 sm_c_off = ((kw << 1u) + sub) * 36u;
#pragma unroll
                    for (u32 g = 0u; g < 4u; g++) {
                        u32 b[2][2];
#pragma unroll
                        for (u32 nt = 0u; nt < 2u; nt++) {
                            const u8* gp = reinterpret_cast<const u8*>(sm.p.sm_b[st][n_base + nt * 8u + r])
                                         + w_off_b[nt] + sm_c_off + g * 9u;
                            u32 sc_bf2 = nv4_sc_bf2_fast(gp[0], ctx.pe_bias, ctx.pre_mask);
                            b[nt][0] = nv4_b2_fast(gp[1u + q], sc_bf2);
                            b[nt][1] = nv4_b2_fast(gp[5u + q], sc_bf2);
                        }
                        u32 lc = (g << 1u) | lhalf;
                        u32 a[4];
                        mma::ldmatrix_x4(a, &sm.p.sm_a[sub][kw][lr][(lc ^ (lr & 7u)) << 2u]);
                        mma::mma_bf16_m16n8k16(acc[0][0], a, b[0]);
                        mma::mma_bf16_m16n8k16(acc[0][1], a, b[1]);
                    }
                }
                if (sub == 0u) {
                    prim::block_sync();
                    if (has_nxt) load_a(0u, s + 1u, 0u);
                }
            }
        } else {
#pragma unroll 1
            for (u32 sub = 0u; sub < 4u; sub++) {
                u32 ast = sub & 1u, anxt = ast ^ 1u;
                if (sub < 3u) load_a(anxt, (s << 3u) + sub + 1u, 0u);
                else if (has_nxt) load_a(anxt, (s + 1u) << 3u, 0u);
                u32 c = (s << 3u) + (kw << 2u) + sub;
                if (c < ctx.chunks) {
                    const u8* bp = reinterpret_cast<const u8*>(sm.p.sm_b[st][n_base + r])
                                 + w_off_b[0] + ((kw << 2u) + sub) * 36u;
#pragma unroll
                    for (u32 g = 0u; g < 4u; g++) {
                        const u8* gp = bp + g * 9u;
                        u32 sc_bf2 = nv4_sc_bf2_fast(gp[0], ctx.pe_bias, ctx.pre_mask);
                        u32 b[2] = {nv4_b2_fast(gp[1u + q], sc_bf2), nv4_b2_fast(gp[5u + q], sc_bf2)};
                        u32 lc = (g << 1u) | lhalf;
#pragma unroll
                        for (u32 j = 0u; j < 2u; j++) {
                            u32 rm = (j << 4u) + lr;
                            u32 a[4];
                            mma::ldmatrix_x4(a, &sm.p.sm_a[ast][kw][rm][(lc ^ (rm & 7u)) << 2u]);
                            mma::mma_bf16_m16n8k16(acc[j][0], a, b);
                        }
                    }
                }
                if (sub < 3u) prim::block_sync();
            }
        }
        if (has_nxt) {
            ctx.bs.store(sm.p.sm_b[nxt], v0, v1, v2);
            prim::block_sync();
        }
    }

    if constexpr (!M32) {
        prim::block_sync();
#pragma unroll
        for (u32 nt = 0u; nt < 2u; nt++)
#pragma unroll
            for (u32 v = 0u; v < 4u; v++) sm.red[nw][kw][nt][lane][v] = acc[0][nt][v];
        prim::block_sync();
        if (kw == 0u) {
#pragma unroll
            for (u32 nt = 0u; nt < 2u; nt++)
#pragma unroll
                for (u32 v = 0u; v < 4u; v++)
                    acc[0][nt][v] = sm.red[nw][0][nt][lane][v] + sm.red[nw][1][nt][lane][v]
                                  + sm.red[nw][2][nt][lane][v] + sm.red[nw][3][nt][lane][v];
            nv4_store_tile<1u, 2u, false>(&acc[0], y, r0, n0 + n_base, m, n, flags, ctx.head_post, r, q);
        }
    } else {
#pragma unroll
        for (u32 j = 0u; j < 2u; j++) {
            if (r0 + j * 16u >= m) break;
            prim::block_sync();
#pragma unroll
            for (u32 v = 0u; v < 4u; v++) sm.red[nw][kw][lane][v] = acc[j][0][v];
            prim::block_sync();
            if (kw == 0u) {
#pragma unroll
                for (u32 v = 0u; v < 4u; v++)
                    acc[j][0][v] = sm.red[nw][0][lane][v] + sm.red[nw][1][lane][v];
                nv4_store_tile<1u, 1u, false>(&acc[j], y, r0 + j * 16u, n0 + n_base, m, n, flags, ctx.head_post, r, q);
            }
        }
    }
}
#elif NV4_MODE == 3
// M = 33..64: 8x1 warps, BN=64, KCHUNKS=4, 2 CTAs/SM.
TESSERA_FN void nv4_mma_m64_body(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags, u64 n0) {
    __shared__ __align__(16) u32 sm_b[2][64][40];
    __shared__ __align__(16) u32 sm_a[2][64][32];

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 r = lane >> 2u, q = lane & 3u;
    u32 lr = lane & 15u, lhalf = lane >> 4u;
    u64 r0 = u64(blockIdx.y) * 64ull;

    u32 pre_b2 = 0x3F803F80u;
    float head_post = 0.0f;
    nv4_pre_scale(*reinterpret_cast<const float*>(w), pre_b2, head_post);
    u32 pre_mask = (pre_b2 != 0u) ? 0xFFFFu : 0u;
    u32 pe_bias = (pre_b2 & 0x7F80u) + (97u << 7u);

    u32 chunks = k >> 6u;
    u32 n_stages = (chunks + 3u) >> 2u;
    u64 w_row_bytes = u64(k >> 4u) * 9ull;
    const u8* w_end = w + 4ull + u64(n) * w_row_bytes;
    u64 pol = lu_evict_pol();
    u64 max_rp = reinterpret_cast<u64>(w + 4ull) + (n0 + 63ull) * w_row_bytes
               + u64(n_stages > 0u ? n_stages - 1u : 0u) * 144ull;
    bool safe_b = (n0 + 64ull <= n)
               && (((reinterpret_cast<u64>(w + 4ull) + n0 * w_row_bytes) & ~15ull) >= reinterpret_cast<u64>(w))
               && (((max_rp & ~15ull) + 160ull) <= reinterpret_cast<u64>(w_end));

    u32 rb = warp * 8u;
    u32 ql = lane >> 3u, qc = lane & 7u;
    u32 tr = lane >> 1u, tc = lane & 1u;
    u64 gn0 = n0 + rb + ql, gn1 = n0 + rb + 4u + ql;
    u64 gnt = n0 + rb + (tr < 8u ? tr : 0u);
    u64 rp0 = reinterpret_cast<u64>(w + 4ull + (gn0 < n ? gn0 : 0ull) * w_row_bytes);
    u64 rp1 = reinterpret_cast<u64>(w + 4ull + (gn1 < n ? gn1 : 0ull) * w_row_bytes);
    u64 rpt = reinterpret_cast<u64>(w + 4ull + (gnt < n ? gnt : 0ull) * w_row_bytes);
    const u8* aln0 = reinterpret_cast<const u8*>(rp0 & ~15ull);
    const u8* aln1 = reinterpret_cast<const u8*>(rp1 & ~15ull);
    const u8* alnt = reinterpret_cast<const u8*>(rpt & ~15ull);
    u32 need_t = 9u + ((rpt & 15ull) ? 1u : 0u);
    u64 gnc = n0 + rb + r;
    u32 w_off_b = static_cast<u32>(
        reinterpret_cast<u64>(w + 4ull + (gnc < n ? gnc : 0ull) * w_row_bytes) & 15ull);

    auto prefetch_b = [&](u32 s, uint4& v0, uint4& v1, uint4& v2) {
        u64 s_off = u64(s) * 144ull;
        if (safe_b) {
            v0 = nv4_ld_evict4(aln0 + s_off + (u64(qc) << 4u), pol);
            v1 = nv4_ld_evict4(aln1 + s_off + (u64(qc) << 4u), pol);
            if (tr < 8u && 8u + tc < need_t)
                v2 = nv4_ld_evict4(alnt + s_off + (u64(8u + tc) << 4u), pol);
        } else {
            v0 = (gn0 < n) ? nv4_ld_evict4_safe(aln0 + s_off + (u64(qc) << 4u), w, w_end, pol)
                           : make_uint4(0u, 0u, 0u, 0u);
            v1 = (gn1 < n) ? nv4_ld_evict4_safe(aln1 + s_off + (u64(qc) << 4u), w, w_end, pol)
                           : make_uint4(0u, 0u, 0u, 0u);
            v2 = (tr < 8u && gnt < n && 8u + tc < need_t)
                     ? nv4_ld_evict4_safe(alnt + s_off + (u64(8u + tc) << 4u), w, w_end, pol)
                     : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_b = [&](u32 st, const uint4& v0, const uint4& v1, const uint4& v2) {
        *reinterpret_cast<uint4*>(&sm_b[st][rb + ql][qc << 2u]) = v0;
        *reinterpret_cast<uint4*>(&sm_b[st][rb + 4u + ql][qc << 2u]) = v1;
        if (tr < 8u) *reinterpret_cast<uint4*>(&sm_b[st][rb + tr][(8u + tc) << 2u]) = v2;
    };
    auto load_a = [&](u32 ast, u32 c) {
        if (c >= chunks) return;
#pragma unroll
        for (u32 idx = tid; idx < 512u; idx += 256u) {
            u32 rm = idx >> 3u, c16 = idx & 7u;
            u32 sw = (c16 ^ (rm & 7u)) << 2u;
            *reinterpret_cast<uint4*>(&sm_a[ast][rm][sw]) =
                nv4_load_a_vec(x, r0 + rm, m, k, c, c16, chunks, flags);
        }
    };

    uint4 v0 = {}, v1 = {}, v2 = {};
    if (n_stages > 0u) {
        prefetch_b(0u, v0, v1, v2);
        load_a(0u, 0u);
        store_b(0u, v0, v1, v2);
        prim::block_sync();
    }
    float acc[4][1][4] = {};

#pragma unroll 1
    for (u32 s = 0u; s < n_stages; s++) {
        u32 st = s & 1u, nxt = st ^ 1u;
        bool has_nxt = (s + 1u) < n_stages;
        if (has_nxt) prefetch_b(s + 1u, v0, v1, v2);
        u32 c_base = s << 2u;
#pragma unroll 1
        for (u32 sub = 0u; sub < 4u; sub++) {
            u32 c = c_base + sub;
            if (c >= chunks) break;
            u32 ast = c & 1u, anxt = ast ^ 1u;
            if (c + 1u < chunks) load_a(anxt, c + 1u);
            const u8* bp = reinterpret_cast<const u8*>(sm_b[st][rb + r]) + w_off_b + sub * 36u;
#pragma unroll
            for (u32 g = 0u; g < 4u; g++) {
                const u8* gp = bp + g * 9u;
                u32 sc_bf2 = nv4_sc_bf2_fast(gp[0], pe_bias, pre_mask);
                u32 b[2] = {nv4_b2_fast(gp[1u + q], sc_bf2), nv4_b2_fast(gp[5u + q], sc_bf2)};
                u32 lc = (g << 1u) | lhalf;
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) {
                    u32 rm = (j << 4u) + lr;
                    u32 a[4];
                    mma::ldmatrix_x4(a, &sm_a[ast][rm][(lc ^ (rm & 7u)) << 2u]);
                    mma::mma_bf16_m16n8k16(acc[j][0], a, b);
                }
            }
            if (sub < 3u && c + 1u < chunks) prim::block_sync();
        }
        if (has_nxt) {
            store_b(nxt, v0, v1, v2);
            prim::block_sync();
        }
    }
    nv4_store_tile<4u, 1u, false>(acc, y, r0, n0 + rb, m, n, flags, head_post, r, q);
}
#endif
#endif

#if NV4_MODE == 4 || NV4_MODE == 5
// Prefill BF16-TC 128x128x64 s2 with direct or TMA-tiled A.
template <bool TILED_A>
TESSERA_FN void nv4_mma_pf128_body(
    const u8* x, const u8* w, u8* y, u32 m, u32 n, u32 k, u32 flags, u64 n0, u64 r0, u32 by) {
    union Smem {
        struct {
            u32 a[2][128][32];
            u32 b[2][128][12];
        } pipe;
        u32 epi[8][16][20];
    };
    __shared__ __align__(128) Smem sm;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ __align__(8) u64 bar[2];
#endif

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 r = lane >> 2u, q = lane & 3u;
    u32 lr = lane & 15u, lhalf = lane >> 4u;
    u32 m_base = (warp >> 2u) * 64u;
    u32 n_base = (warp & 3u) * 32u;

    if constexpr (TILED_A) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (tid == 0u) {
            Nv4Bar::init(&bar[0], 1u);
            Nv4Bar::init(&bar[1], 1u);
            Nv4Bar::fence_init();
        }
        prim::block_sync();
#endif
    }

    u32 pre_b2 = 0x3F803F80u;
    float head_post = 0.0f;
    nv4_pre_scale(*reinterpret_cast<const float*>(w), pre_b2, head_post);
    u32 pre_mask = (pre_b2 != 0u) ? 0xFFFFu : 0u;
    u32 pe_bias = (pre_b2 & 0x7F80u) + (97u << 7u);

    u32 chunks = k >> 6u;
    u64 w_row_bytes = u64(k >> 4u) * 9ull;
    const u8* w_end = w + 4ull + u64(n) * w_row_bytes;

    u32 br = tid >> 1u, bh = tid & 1u;
    u64 gn_b = n0 + br;
    u64 max_rp = reinterpret_cast<u64>(w + 4ull) + (n0 + 127ull) * w_row_bytes
               + u64(chunks > 0u ? chunks - 1u : 0u) * 36ull;
    u64 max_end = (max_rp & ~15ull) + 48ull;
    bool safe_b = (n0 + 128ull <= n)
               && ((n0 > 0ull) || ((reinterpret_cast<u64>(w) & 15ull) == 0ull))
               && (max_end <= reinterpret_cast<u64>(w_end));
    u64 base_b = reinterpret_cast<u64>(w + 4ull + (gn_b < n ? gn_b : 0ull) * w_row_bytes);

    u32 w_off_pack = 0u;
#pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++) {
        u64 gnc = n0 + n_base + nt * 8u + r;
        u64 addr = reinterpret_cast<u64>(w + 4ull + (gnc < n ? gnc : 0ull) * w_row_bytes);
        w_off_pack |= (((static_cast<u32>(addr) & 15u) >> 2u) << (nt * 2u));
    }

    auto issue_a = [&](u32 st, u32 c) {
        if constexpr (TILED_A) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            if (tid == 0u) {
                u64 t0 = u64(by) * chunks + c;
                Nv4Bar::expect_tx(&bar[st], 16384u);
                Nv4Bar::tma_1d(&sm.pipe.a[st][0][0], x + t0 * 16384ull, 16384u, &bar[st]);
            }
#endif
        } else {
            if (flags & 1u) {
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    u32 idx = i * 256u + tid;
                    u32 rm = idx >> 3u, c16 = idx & 7u;
                    u64 gr = r0 + rm;
                    u32 sw = (c16 ^ (rm & 7u)) << 2u;
                    const u8* p = x + ((gr < m ? gr : 0ull) * k + u64(c) * 64ull + u64(c16) * 8ull) * 2ull;
                    nv4_cp16_cg_z(&sm.pipe.a[st][rm][sw], p, gr < m);
                }
                nv4_cp_commit();
            } else {
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    u32 idx = i * 256u + tid;
                    u32 rm = idx >> 3u, c16 = idx & 7u;
                    u64 gr = r0 + rm;
                    u32 sw = (c16 ^ (rm & 7u)) << 2u;
                    uint4 pk = make_uint4(0u, 0u, 0u, 0u);
                    if (gr < m) {
                        const float* p = reinterpret_cast<const float*>(x)
                                       + gr * k + u64(c) * 64ull + u64(c16) * 8ull;
                        float4 a = nv4_load_f32x4(p);
                        float4 b = nv4_load_f32x4(p + 4);
                        pk = make_uint4(prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
                                        prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
                    }
                    *reinterpret_cast<uint4*>(&sm.pipe.a[st][rm][sw]) = pk;
                }
            }
        }
    };

    uint4 rb0 = {}, rb1 = {};
    auto ldg_b = [&](u32 c) {
        u64 rp = base_b + u64(c) * 36ull;
        const u8* aln = reinterpret_cast<const u8*>(rp & ~15ull);
        if (safe_b) {
            rb0 = __ldg(reinterpret_cast<const uint4*>(aln + (u64(bh) << 4u)));
            if (bh == 0u) rb1 = __ldg(reinterpret_cast<const uint4*>(aln + 32ull));
        } else if (gn_b < n) {
            rb0 = nv4_ld_u4_safe(aln + (u64(bh) << 4u), w, w_end);
            if (bh == 0u) rb1 = nv4_ld_u4_safe(aln + 32ull, w, w_end);
        } else {
            rb0 = make_uint4(0u, 0u, 0u, 0u);
            rb1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto sts_b = [&](u32 st) {
        *reinterpret_cast<uint4*>(&sm.pipe.b[st][br][bh << 2u]) = rb0;
        if (bh == 0u) *reinterpret_cast<uint4*>(&sm.pipe.b[st][br][8u]) = rb1;
    };

    float acc[4][4][4] = {};
    u32 ph = 0u;
    if (chunks > 0u) {
        issue_a(0u, 0u);
        ldg_b(0u);
        sts_b(0u);
        if (chunks > 1u) ldg_b(1u);
        if constexpr (TILED_A) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            if (tid == 0u) Nv4Bar::wait(&bar[0], 0u);
            ph ^= 1u;
#endif
        } else if (flags & 1u) {
            nv4_cp_wait();
        }
        prim::block_sync();
    }

#pragma unroll 1
    for (u32 c = 0u; c < chunks; c++) {
        u32 st = c & 1u, nxt = st ^ 1u;
        bool has_nxt = (c + 1u) < chunks;
        if (has_nxt) { issue_a(nxt, c + 1u); __syncwarp(); }

        u32 c_w = c & 3u;
#pragma unroll
        for (u32 g = 0u; g < 4u; g++) {
            u32 b[4][2];
#pragma unroll
            for (u32 nt = 0u; nt < 4u; nt++) {
                u32 wb = (((w_off_pack >> (nt * 2u)) & 3u) + c_w) & 3u;
                const u8* gp = reinterpret_cast<const u8*>(sm.pipe.b[st][n_base + nt * 8u + r] + wb) + g * 9u;
                u32 sc_bf2 = nv4_sc_bf2_fast(gp[0], pe_bias, pre_mask);
                b[nt][0] = nv4_b2_fast(gp[1u + q], sc_bf2);
                b[nt][1] = nv4_b2_fast(gp[5u + q], sc_bf2);
            }
            u32 lc = (g << 1u) | lhalf;
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                u32 rm = m_base + (j << 4u) + lr;
                u32 a[4];
                mma::ldmatrix_x4(a, &sm.pipe.a[st][rm][(lc ^ (rm & 7u)) << 2u]);
#pragma unroll
                for (u32 nt = 0u; nt < 4u; nt++) mma::mma_bf16_m16n8k16(acc[j][nt], a, b[nt]);
            }
        }
        if (has_nxt) {
            sts_b(nxt);
            if (c + 2u < chunks) ldg_b(c + 2u);
            if constexpr (TILED_A) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                if (tid == 0u) Nv4Bar::wait(&bar[nxt], (ph >> nxt) & 1u);
                ph ^= (1u << nxt);
#endif
            } else if (flags & 1u) {
                nv4_cp_wait();
            }
            prim::block_sync();
        }
    }
    prim::block_sync();
    if ((flags & 2u) != 0u && (n & 7u) == 0u && (reinterpret_cast<u64>(y) & 15ull) == 0ull) {
        nv4_epi_bf16_vec<4u, 20u, false, 0u, true>(
            acc, reinterpret_cast<u16*>(y), sm.epi[warp], r0 + m_base, n0 + n_base,
            m, n, 0.0f, head_post, false, nullptr, r, q, lane);
    } else {
        nv4_store_tile<4u, 4u, true>(acc, y, r0 + m_base, n0 + n_base, m, n, flags, head_post, r, q);
    }
}
#endif

} // namespace

#endif
#endif
