// BN=128 BK=128 MXFP4 gate+up+SwiGLU+MXFP8 kernel with b4x16_p64 ldmatrix.
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && !defined(DS41_MX4_NO_BN128)

constexpr u32 DS41_MX4_THR_128 = 512u;

template <u32 BM>
struct alignas(16) mx4_smem_bn128 {
    union {
        struct {
            u32 a_q[2][2][BM][16];
            u32 w_q[2][256][8][4];
        };
        float ep[64][132];
    };
    u32 rows[BM];
    Mx4Epi epi;
};
static_assert(sizeof(mx4_smem_bn128<64u>) <= 82432u, "gu128_64 smem");
static_assert(sizeof(mx4_smem_bn128<128u>) <= 99328u, "gu128 smem");

// Unpacks 2 packed MXFP4 blocks at phase P into w_q.
template <u32 P>
static __device__ __forceinline__ void mx4_bn128_st_packed(
    u32 (&w_q)[256][8][4], u32 wr, u32 half, uint4 v0, uint4 v1, uint4 v2) {
    u32 w[12] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w};
    uint4 qa, qb;
    u32 s_lo;
    if (half == 0u) {
        u32 sa = w[P] & 0xFFu;
        qa = make_uint4(__funnelshift_r(w[P], w[P + 1u], 8u),
                        __funnelshift_r(w[P + 1u], w[P + 2u], 8u),
                        __funnelshift_r(w[P + 2u], w[P + 3u], 8u),
                        __funnelshift_r(w[P + 3u], w[P + 4u], 8u));
        u32 sb = (w[P + 4u] >> 8u) & 0xFFu;
        qb = make_uint4(__funnelshift_r(w[P + 4u], w[P + 5u], 16u),
                        __funnelshift_r(w[P + 5u], w[P + 6u], 16u),
                        __funnelshift_r(w[P + 6u], w[P + 7u], 16u),
                        __funnelshift_r(w[P + 7u], w[P + 8u], 16u));
        s_lo = sa | (sb << 8u);
    } else {
        u32 sa = (w[P] >> 16u) & 0xFFu;
        qa = make_uint4(__funnelshift_r(w[P], w[P + 1u], 24u),
                        __funnelshift_r(w[P + 1u], w[P + 2u], 24u),
                        __funnelshift_r(w[P + 2u], w[P + 3u], 24u),
                        __funnelshift_r(w[P + 3u], w[P + 4u], 24u));
        u32 sb = (w[P + 4u] >> 24u) & 0xFFu;
        qb = make_uint4(w[P + 5u], w[P + 6u], w[P + 7u], w[P + 8u]);
        s_lo = sa | (sb << 8u);
    }
    u32 s_hi = __shfl_xor_sync(0xFFFFFFFFu, s_lo, 1u);
    u32 sw = (half << 2u) ^ (wr & 7u);
    *reinterpret_cast<uint2*>(&w_q[wr][sw][0]) = make_uint2(qa.x, qa.y);
    *reinterpret_cast<uint2*>(&w_q[wr][sw ^ 1u][0]) = make_uint2(qa.z, qa.w);
    *reinterpret_cast<uint2*>(&w_q[wr][sw ^ 2u][0]) = make_uint2(qb.x, qb.y);
    *reinterpret_cast<uint2*>(&w_q[wr][sw ^ 3u][0]) = make_uint2(qb.z, qb.w);
    if (half == 0u) w_q[wr][wr & 7u][2] = s_lo | (s_hi << 16u);
}

static __device__ __forceinline__ void mx4_bn128_st_packed_p(
    u32 (&w_q)[256][8][4], u32 wr, u32 half, u32 p, uint4 v0, uint4 v1, uint4 v2) {
    if (p == 0u) mx4_bn128_st_packed<0u>(w_q, wr, half, v0, v1, v2);
    else if (p == 1u) mx4_bn128_st_packed<1u>(w_q, wr, half, v0, v1, v2);
    else if (p == 2u) mx4_bn128_st_packed<2u>(w_q, wr, half, v0, v1, v2);
    else mx4_bn128_st_packed<3u>(w_q, wr, half, v0, v1, v2);
}

static __device__ __forceinline__ u32 mx4_bn128_sc_lane(uint4 v, u32 sub) {
    return (sub == 0u) ? v.x : ((sub == 1u) ? v.y : ((sub == 2u) ? v.z : v.w));
}

static __device__ __forceinline__ void mx4_bn128_st_planar(
    u32 (&w_q)[256][8][4], u32 wr, u32 half, uint4 qa, uint4 qb, u32 sc_val, bool write_sc) {
    u32 sw = (half << 2u) ^ (wr & 7u);
    *reinterpret_cast<uint2*>(&w_q[wr][sw][0]) = make_uint2(qa.x, qa.y);
    *reinterpret_cast<uint2*>(&w_q[wr][sw ^ 1u][0]) = make_uint2(qa.z, qa.w);
    *reinterpret_cast<uint2*>(&w_q[wr][sw ^ 2u][0]) = make_uint2(qb.x, qb.y);
    *reinterpret_cast<uint2*>(&w_q[wr][sw ^ 3u][0]) = make_uint2(qb.z, qb.w);
    if (write_sc) w_q[wr][(half ^ (wr & 7u))][2] = sc_val;
}

template <u32 BM, u32 NM, bool FULL, bool HOIST_SA>
static __device__ __forceinline__ void mx4_bn128_comp(
    const mx4_smem_bn128<BM>& sm, u32 st, u32 m_mask, float acc[NM][4][4]) {
    u32 t = threadIdx.x, warp = t >> 5u, lane = t & 31u;
    u32 wm = warp >> 3u, wn = warp & 7u;
    u32 g = lane >> 2u, t4 = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t4 & 1u) << 3u);
    u32 wr_g = (wn << 4u) + ((lane >> 4u) << 3u) + (lane & 7u);
    u32 w_sw = ((lane >> 3u) & 1u) ^ (wr_g & 7u);
    u32 sa[HOIST_SA ? NM : 1u], swp[4];
    if constexpr (HOIST_SA) {
#pragma unroll
        for (u32 i = 0u; i < NM; i++) {
            u32 ar = ((wm * NM + i) << 4u) + sa_off;
            sa[i] = (FULL || ((m_mask >> i) & 1u)) ? sm.w_q[st][ar][1u ^ (ar & 7u)][2] : 0x7F7F7F7Fu;
        }
    }
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 wr_s = ((i >> 1u) << 7u) + (wn << 4u) + ((i & 1u) << 3u) + g;
        swp[i] = sm.w_q[st][wr_s][wr_s & 7u][2];
    }
#pragma unroll
    for (u32 sb = 0u; sb < 4u; sb++) {
        u32 kh = sb >> 1u, cb = (sb & 1u) << 1u, wh = (sb << 1u) ^ w_sw;
        u32 af[4], b0[4], b1[4];
        mx4_ldm_b4x16_x4(b0, &sm.w_q[st][wr_g][wh][0]);
        mx4_ldm_b4x16_x4(b1, &sm.w_q[st][wr_g + 128u][wh][0]);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) { b0[i] <<= 2u; b1[i] <<= 2u; }
        u32 bw[4][2] = {{b0[0], b0[1]}, {b0[2], b0[3]}, {b1[0], b1[1]}, {b1[2], b1[3]}};
#pragma unroll
        for (u32 mi = 0u; mi < NM; mi++) {
            if (FULL || ((m_mask >> mi) & 1u)) {
                u32 rm = ((wm * NM + mi) << 4u) + a_ld_r;
                u32 sa_m;
                if constexpr (HOIST_SA) {
                    sa_m = sa[mi];
                } else {
                    u32 ar = ((wm * NM + mi) << 4u) + sa_off;
                    sa_m = sm.w_q[st][ar][1u ^ (ar & 7u)][2];
                }
                mma::ldmatrix_x4(af, &sm.a_q[st][kh][rm][mx4_swiz16(rm, cb | half_c)]);
#pragma unroll
                for (u32 ni = 0u; ni < 4u; ni++) {
                    mx4_mma_bid(acc[mi][ni], af, bw[ni], sa_m, swp[ni], u16(sb));
                }
            }
        }
    }
}

template <u32 BM, bool PLANAR>
static __device__ __forceinline__ void mx4_guq_bn128_body(
    const u8* x_q, const u8* x_s, const u8* wg, const u8* wu, const u32* offsets, const u32* perm,
    const u32* tile_meta, void* oq, void* os, u32 n, u32 k, u32 stride, u32 repeat, float lim,
    mx4_smem_bn128<BM>& sm) {
    Mx4GuTile tile;
    if (!mx4_gu_q_setup<BM, 128u>(wg, wu, offsets, perm, tile_meta, oq, os, n, k,
                                  stride, repeat, lim, sm.rows, sm.epi, tile)) {
        return;
    }
    constexpr u32 NM = BM >> 5u;
    constexpr u32 A_J = BM >> 6u;
    u32 tid = threadIdx.x;
    u32 m_mask = mx4_pl_mmask<NM>(tile.m0 + (((tid >> 8u) * NM) << 4u), tile.n_tok);
    u32 k_steps = k >> 7u;

    const u8* wrow = nullptr;
    const u8* sp = nullptr;
    {
        u32 wr = tid >> 1u, half = tid & 1u, k_blks = k >> 5u;
        if constexpr (PLANAR) {
            u64 q_rb = u64(k) >> 1u, s_rb = u64(k_blks), q_exp = u64(stride) * q_rb;
            u64 exp_off = u64(tile.e) * u64(stride) * (q_rb + s_rb);
            const u8* base = (wr < 128u ? wg : wu) + exp_off;
            u64 r_in = u64(tile.n0 + (wr & 127u));
            wrow = base + r_in * q_rb + (u64(half) << 5u);
            if (half == 0u) {
                sp = base + q_exp + r_in * s_rb;
            } else if (wr < BM) {
                u32 sr = sm.rows[wr];
                if (sr != 0xFFFFFFFFu) {
#if DS41_MX4_TILED_X != 0u
                    sp = x_s + (u64(sr >> 7u) * u64(k >> 7u) * 128ull + u64(sr & 127u)) * 4ull;
#else
                    sp = x_s + u64(sr) * mx4_xs_stride(k_blks);
#endif
                }
            }
        } else {
            wrow = (wr < 128u ? (tile.wb0 + u64(wr) * tile.rb)
                              : (tile.wb1 + u64(wr - 128u) * tile.rb)) + (u64(half) << 5u);
        }
        u32 ar0 = tid >> 3u, ac16 = tid & 7u;
        u32 a_kh = ac16 >> 2u, a_sw = mx4_swiz16(ar0, ac16 & 3u);
#pragma unroll
        for (u32 j = 0u; j < A_J; j++) {
            u32 r = ar0 + (j << 6u);
            if (sm.rows[r] == 0xFFFFFFFFu) {
#pragma unroll
                for (u32 s = 0u; s < 2u; s++) {
                    *reinterpret_cast<uint4*>(&sm.a_q[s][a_kh][r][a_sw]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        if (tid < BM && sm.rows[tid] == 0xFFFFFFFFu) {
            sm.w_q[0][tid][1u ^ (tid & 7u)][2] = 0x7F7F7F7Fu;
            sm.w_q[1][tid][1u ^ (tid & 7u)][2] = 0x7F7F7F7Fu;
        }
    }

    uint4 rw0, rw1, rw2;

    auto issue_a = [&](u32 st, u32 ks) {
        u32 t = threadIdx.x, ar0 = t >> 3u, ac16 = t & 7u;
        u32 a_kh = ac16 >> 2u, a_sw = mx4_swiz16(ar0, ac16 & 3u);
        u64 a_pol = mx4_evict_last_pol();
        u32 a_off = (DS41_MX4_TILED_X != 0u) ? (ks << 14u) : (ks << 7u);
#pragma unroll
        for (u32 j = 0u; j < A_J; j++) {
            u32 r = ar0 + (j << 6u), sr = sm.rows[r];
            if (sr != 0xFFFFFFFFu) {
                mx4_dmr_cp16_hint(&sm.a_q[st][a_kh][r][a_sw],
                                  mx4_x_q_ptr(x_q, sr, 0u, ac16, k) + a_off, a_pol);
            }
        }
        matmul::cp_commit();
        if constexpr (!PLANAR) {
            if (t < BM) {
                u32 sr = sm.rows[t];
                if (sr != 0xFFFFFFFFu) {
#if DS41_MX4_TILED_X != 0u
                    u32 sv = __ldg(reinterpret_cast<const u32*>(
                        x_s + (u64(sr >> 7u) * u64(k >> 7u) * 128ull + u64(sr & 127u)) * 4ull
                        + (u64(ks) << 9u)));
#else
                    u32 sv = __ldg(reinterpret_cast<const u32*>(
                        x_s + u64(sr) * mx4_xs_stride(k >> 5u) + (ks << 2u)));
#endif
                    sm.w_q[st][t][1u ^ (t & 7u)][2] = sv;
                }
            }
        }
    };
    auto ld_w = [&](u32 ks, bool ev_now) {
        u64 w_pol = ev_now ? mx4_evict_pol() : mx4_norm_pol();
        if constexpr (PLANAR) {
            const u8* wp = wrow + (u64(ks) << 6u);
            rw0 = mx4_ld_ev256_4(wp, w_pol);
            rw1 = mx4_ld_ev256_4(wp + 16u, w_pol);
            if (sp) {
#if DS41_MX4_TILED_X != 0u
                if ((threadIdx.x & 1u) != 0u) {
                    rw2.x = __ldg(reinterpret_cast<const u32*>(sp + (u64(ks) << 9u)));
                } else if ((ks & 3u) == 0u) {
                    rw2 = __ldg(reinterpret_cast<const uint4*>(sp + (u64(ks) << 2u)));
                }
#else
                if ((ks & 3u) == 0u) {
                    rw2 = __ldg(reinterpret_cast<const uint4*>(sp + (u64(ks) << 2u)));
                }
#endif
            }
        } else {
            const u8* wp = wrow + ((ks * 68u) & ~15u);
            rw0 = mx4_ld_ev256_4(wp, w_pol);
            rw1 = mx4_ld_ev256_4(wp + 16u, w_pol);
            rw2 = mx4_ld_ev256_4(wp + 32u, w_pol);
        }
    };
    auto st_w_planar = [&](u32 st, u32 ks) {
        u32 tw = threadIdx.x, wr = tw >> 1u, half = tw & 1u;
#if DS41_MX4_TILED_X != 0u
        u32 sc_val = (half != 0u) ? rw2.x : mx4_bn128_sc_lane(rw2, ks & 3u);
#else
        u32 sc_val = mx4_bn128_sc_lane(rw2, ks & 3u);
#endif
        mx4_bn128_st_planar(sm.w_q[st], wr, half, rw0, rw1, sc_val, sp != nullptr);
    };

    float acc[NM][4][4] = {};

    auto comp = [&](u32 st) {
        constexpr u32 FULL_M = (1u << NM) - 1u;
        if (m_mask == FULL_M) mx4_bn128_comp<BM, NM, true, PLANAR>(sm, st, m_mask, acc);
        else if (m_mask != 0u) mx4_bn128_comp<BM, NM, false, PLANAR>(sm, st, m_mask, acc);
    };

    if (k_steps > 0u) {
        issue_a(0u, 0u);
        ld_w(0u, false);
        u32 tw = threadIdx.x;
        if constexpr (PLANAR) {
            st_w_planar(0u, 0u);
        } else {
            mx4_bn128_st_packed<0u>(sm.w_q[0], tw >> 1u, tw & 1u, rw0, rw1, rw2);
        }
        matmul::cp_wait0();
        prim::block_sync();
    }
#pragma unroll 1
    for (u32 ks = 0u; ks < k_steps; ks++) {
        u32 st = ks & 1u, nxt = st ^ 1u;
        bool has_nxt = (ks + 1u) < k_steps;
        if (has_nxt) {
            issue_a(nxt, ks + 1u);
            ld_w(ks + 1u, (sm.epi.n_tok <= BM) && (((ks + 1u) & 3u) == 3u));
        }
        comp(st);
        if (has_nxt) {
            if constexpr (PLANAR) {
                st_w_planar(nxt, ks + 1u);
            } else {
                u32 tw = threadIdx.x;
                mx4_bn128_st_packed_p(sm.w_q[nxt], tw >> 1u, tw & 1u, (ks + 1u) & 3u, rw0, rw1,
                                      rw2);
            }
            matmul::cp_wait0();
            prim::block_sync();
        }
    }
    mx4_gu96_epi<NM, 2u, 128u>(sm.ep, acc, &sm.epi, m_mask);
}

#define DS41_MX4_GU128_DEF(NAME, BM, PLANAR)                                                       \
    extern "C" __global__ __launch_bounds__(DS41_MX4_THR_128, DS41_MX4_MIN_BLK_96) void NAME(                        \
        const u8* xq, const u8* xs, const u8* wg, const u8* wu, const u32* o, const u32* p,        \
        const u32* tm, void* oq, void* os, u32 n, u32 k, u32 s, u32 r, float lim) {                \
        extern __shared__ u32 sm_raw[];                                                            \
        auto& sm = *reinterpret_cast<mx4_smem_bn128<BM>*>(sm_raw);                                 \
        mx4_guq_bn128_body<BM, PLANAR>(xq, xs, wg, wu, o, p, tm, oq, os, n, k, s, r, lim, sm);     \
    }

#if !defined(DS41_MX4_BN128_PLANAR) || DS41_MX4_BN128_PLANAR == 0
DS41_MX4_GU128_DEF(ds41_mx4_guq_bn128, u32(DS41_MX4_GU_BM), false)
#endif
#if !defined(DS41_MX4_BN128_PLANAR) || DS41_MX4_BN128_PLANAR != 0
DS41_MX4_GU128_DEF(ds41_mx4_guq_bn128p, u32(DS41_MX4_GU_BM), true)
#endif

#elif defined(TESSERA_CUDA) && !defined(DS41_MX4_NO_BN128)
#define DS41_MX4_GU128_STUB(NAME)                                                                  \
    extern "C" __global__ void NAME(const u8*, const u8*, const u8*, const u8*, const u32*,        \
                                    const u32*, const u32*, void*, void*, u32, u32, u32, u32,      \
                                    float) {}
DS41_MX4_GU128_STUB(ds41_mx4_guq_bn128)
DS41_MX4_GU128_STUB(ds41_mx4_guq_bn128p)
#endif
