// Wide BK=128 W4A8 (MXFP8xMXFP4) grouped MoE prefill kernels.
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

constexpr u32 DS41_MX4_THR_WIDE = DS41_MX4_THR_R256;
constexpr u32 DS41_MX4_SLAB4 = 4u;
constexpr u32 DS41_MX4_ROW_U32_K128 = 24u;
constexpr u32 DS41_MX4_SLAB4_B = DS41_MX4_SLAB4 * DS41_MX4_BLK_B;

template <u32 BM, u32 BN>
struct alignas(16) mx4_smem_wide {
    static constexpr u32 W_STRIDE = (BN == 256u) ? 28u : DS41_MX4_ROW_U32_K128;
    union {
        struct {
            u32 a_q[2][2][BM][16];
            u32 w_raw[2][BN][W_STRIDE];
        };
        float ep_f32[32][BN + 8u];
        u16 ep_bf16[32][BN + 8u];
        struct {
            u32 ep_q[BM][BN >> 3u];
            u8 ep_s[BM][BN >> 5u];
        };
    };
    u32 a_s[2][BM];
    u32 rows[BM];
    Mx4Epi epi;
};

static_assert(sizeof(mx4_smem_wide<64u, 256u>) <= 74560u, "wide m64 n256 smem");
static_assert(sizeof(mx4_smem_wide<128u, 256u>) <= 91712u, "wide m128 n256 smem");
static_assert(sizeof(mx4_smem_wide<64u, 384u>) <= 90944u, "wide m64 n384 smem");

// Copies packed MXFP4 weight rows via 4-thread coalesced `cp.async`.
template <u32 BN, u32 THR, u32 W_STRIDE, u32 SPLIT = 0u>
static __device__ __forceinline__ void mx4_copy_w128(
    const u8* wb0, u64 rb, u32 kb, u32 nb64, u32 (&raw)[BN][W_STRIDE],
    bool evict_w = false, const u8* wb1 = nullptr) {
    u32 slab_b = nb64 * 34u;
    u32 r0 = threadIdx.x >> 2u, c = threadIdx.x & 3u;
#pragma unroll
    for (u32 r = r0; r < BN; r += (THR >> 2u)) {
        const u8* base = (SPLIT > 0u && r >= SPLIT) ? wb1 : wb0;
        u32 r_in = (SPLIT > 0u && r >= SPLIT) ? (r - SPLIT) : r;
        const u8* bp = base + u64(r_in) * rb + u64(kb) * DS41_MX4_BLK_B;
        u32 rem = static_cast<u32>(reinterpret_cast<u64>(bp) & 15ull);
        const u8* src = bp - rem;
        u32 tot = rem + slab_b;
        u32 n_full = tot >> 4u, tail = tot & 15u;
#pragma unroll
        for (u32 i = c; i < 6u; i += 4u) {
            if (i < n_full) {
#if DS41_MX4_DMIX_EVICT >= 1u
                if (evict_w) mx4_dmr_cp16_hint(&raw[r][i << 2u], src + (i << 4u), mx4_evict_pol());
                else mx4_dmr_cp16_hint(&raw[r][i << 2u], src + (i << 4u), mx4_norm_pol());
#else
                (void)evict_w;
                matmul::cp16(&raw[r][i << 2u], src + (i << 4u), true);
#endif
            } else if (i == n_full && tail > 0u) {
                u32 dst = static_cast<u32>(__cvta_generic_to_shared(&raw[r][i << 2u]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(dst), "l"(src + (i << 4u)), "r"(tail) : "memory");
            } else if (i == 5u) {
                raw[r][20] = 0u;
            }
        }
    }
}

// Packs one 32-element MXFP4 block across four warp lanes.
template <bool ZERO_SKIP>
static __device__ __forceinline__ void mx4_pack_q4(
    float4 lo, float4 hi, u32 t4, u32& out_w, u32& sc_out, bool& is_zero) {
    u32 uam = max(mx4_u4(lo), mx4_u4(hi));
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 2u));
    if constexpr (ZERO_SKIP) {
        if (!__any_sync(0xFFFFFFFFu, uam != 0u)) {
            out_w = 0u;
            sc_out = 0u;
            is_zero = true;
            return;
        }
    }
    bool z = ZERO_SKIP && (uam == 0u);
    float inv = 1.0f;
    sc_out = z ? 0u : ((uam > 0x7F800000u) ? 0xFFu : mma::mx4_scale(__uint_as_float(uam), inv));
    u32 w = z ? 0u : mma::e2m1x8(lo, hi, inv);
    u32 p1 = __shfl_xor_sync(0xFFFFFFFFu, w, 1u);
    bool odd = (t4 & 1u) != 0u;
    u32 v1 = __byte_perm(odd ? p1 : w, odd ? w : p1, odd ? 0x7351u : 0x6240u);
    u32 p2 = __shfl_xor_sync(0xFFFFFFFFu, v1, 2u);
    bool hi2 = (t4 & 2u) != 0u;
    out_w = __byte_perm(hi2 ? p2 : v1, hi2 ? v1 : p2, hi2 ? 0x7632u : 0x5410u);
    is_zero = z;
}

// Loads 4 packed UE8M0 activation scales for a BK=128 slab.
template <u32 BM>
static __device__ __forceinline__ u32 mx4_xs_k128(
    const u8* x_s, const u32 rows[BM], u32 kb, u32 k_blks) {
    u32 tid = threadIdx.x;
    if (tid >= BM) return 0u;
    u32 sr = rows[tid];
    if (sr == 0xFFFFFFFFu) return 0x7F7F7F7Fu;
#if DS41_MX4_TILED_X != 0u
    return __ldg(reinterpret_cast<const u32*>(x_s)
                 + (u64(sr >> 7u) * u64(k_blks >> 2u) + u64(kb >> 2u)) * 128ull
                 + u64(sr & 127u));
#else
    return __ldg(reinterpret_cast<const u32*>(x_s + u64(sr) * mx4_xs_stride(k_blks) + u64(kb)));
#endif
}

// Loads BK=128 activation slab via L2-hinted LDG or cp.async.
template <u32 BM, bool REG_X>
static __device__ __forceinline__ void mx4_ld_a128(
    const u8* x_q, const u32 rows[BM], u32 kb, u32 k, u64 x_pol,
    u32 (&a_q)[2][BM][16], uint4 rx[BM >> 6u]) {
    u32 tid = threadIdx.x, r0 = tid >> 3u, c16 = tid & 7u, kh = c16 >> 2u, s4 = c16 & 3u;
#pragma unroll
    for (u32 h = 0u; h < (BM >> 6u); h++) {
        u32 r = r0 + (h << 6u), sr = rows[r];
        bool ok = (sr != 0xFFFFFFFFu);
        const u8* src = ok ? mx4_x_q_ptr(x_q, sr, kb, c16, k) : x_q;
        if constexpr (REG_X) {
            rx[h] = ok ? mx4_ld_evict4(src, x_pol) : make_uint4(0u, 0u, 0u, 0u);
        } else {
            matmul::cp16(&a_q[kh][r][mx4_swiz16(r, s4)], src, ok);
        }
    }
    matmul::cp_commit();
}

template <u32 BM, bool REG_X>
static __device__ __forceinline__ void mx4_st_a128(
    u32 (&a_q)[2][BM][16], const uint4 rx[BM >> 6u]) {
    if constexpr (REG_X) {
        u32 tid = threadIdx.x, r0 = tid >> 3u, c16 = tid & 7u, kh = c16 >> 2u, s4 = c16 & 3u;
#pragma unroll
        for (u32 h = 0u; h < (BM >> 6u); h++) {
            u32 r = r0 + (h << 6u);
            *reinterpret_cast<uint4*>(&a_q[kh][r][mx4_swiz16(r, s4)]) = rx[h];
        }
    }
    matmul::cp_wait0();
}

// Runs 4-block (BK=128) m16n8k32 W4A8 MMA over one slab.
template <u32 BM, u32 BN, u32 MI, u32 NI, u32 W_STRIDE>
static __device__ __forceinline__ void mx4_tc_w128(
    const u32 a_q[2][BM][16], const u32 a_s[BM],
    const u32 w_raw[BN][W_STRIDE], u32 kt_slab, u32 rem_pack,
    u32 wm, u32 wn, u32 lane, u32 m_mask, float acc[MI][NI][4]) {
    u32 g = lane >> 2u, t = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t & 1u) << 3u), rem0 = rem_pack & 15u, rb16 = rem_pack >> 16u;
    constexpr u32 W_COLS = BN >> 3u;
#pragma unroll
    for (u32 sb = 0u; sb < DS41_MX4_SLAB4; sb++) {
        u32 kh = sb >> 1u, c_base = (sb & 1u) << 1u, sb_off = sb * DS41_MX4_BLK_B;
        if constexpr (MI == 2u) {
            u32 a_frag[2][4], sa[2];
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) {
                if ((m_mask >> mi) & 1u) {
                    u32 base = (wm * 2u + mi) << 4u;
                    u32 r0 = base + a_ld_r;
                    sa[mi] = a_s[base + sa_off];
                    mma::ldmatrix_x4(a_frag[mi], &a_q[kh][r0][mx4_swiz16(r0, c_base | half_c)]);
                }
            }
#pragma unroll
            for (u32 ni = 0u; ni < NI; ni++) {
                u32 wr = wn * W_COLS + (ni << 3u) + g;
                u32 bo = ((rem0 + wr * rb16 + kt_slab) & 15u) + sb_off;
                u32 sb_w = u32(reinterpret_cast<const u8*>(w_raw[wr])[bo]);
                u32 p0 = bo + 1u + (t << 1u), w0 = p0 >> 2u, sh = (p0 & 3u) << 3u;
                u32 r0 = sh ? __funnelshift_r(w_raw[wr][w0], w_raw[wr][w0 + 1u], sh) : w_raw[wr][w0];
                u32 r1 = sh ? __funnelshift_r(w_raw[wr][w0 + 2u], w_raw[wr][w0 + 3u], sh)
                            : w_raw[wr][w0 + 2u];
                u32 b_w[2] = {mma::e2m1x4_b8(r0), mma::e2m1x4_b8(r1)};
#pragma unroll
                for (u32 mi = 0u; mi < 2u; mi++) {
                    if ((m_mask >> mi) & 1u) {
                        mma::mma_mx8_mx4(acc[mi][ni], a_frag[mi], b_w, sa[mi], sb_w, u16(sb));
                    }
                }
            }
        } else {
            u32 b_w[NI][2], sb_w[NI];
#pragma unroll
            for (u32 ni = 0u; ni < NI; ni++) {
                u32 wr = wn * W_COLS + (ni << 3u) + g;
                u32 bo = ((rem0 + wr * rb16 + kt_slab) & 15u) + sb_off;
                sb_w[ni] = u32(reinterpret_cast<const u8*>(w_raw[wr])[bo]);
                u32 p0 = bo + 1u + (t << 1u), w0 = p0 >> 2u, sh = (p0 & 3u) << 3u;
                u32 r0 = sh ? __funnelshift_r(w_raw[wr][w0], w_raw[wr][w0 + 1u], sh) : w_raw[wr][w0];
                u32 r1 = sh ? __funnelshift_r(w_raw[wr][w0 + 2u], w_raw[wr][w0 + 3u], sh)
                            : w_raw[wr][w0 + 2u];
                b_w[ni][0] = mma::e2m1x4_b8(r0);
                b_w[ni][1] = mma::e2m1x4_b8(r1);
            }
#pragma unroll
            for (u32 mi = 0u; mi < MI; mi++) {
                if ((m_mask >> mi) & 1u) {
                    u32 base = (wm * MI + mi) << 4u;
                    u32 r0 = base + a_ld_r;
                    u32 scale = a_s[base + sa_off];
                    u32 a_frag[4];
                    mma::ldmatrix_x4(a_frag, &a_q[kh][r0][mx4_swiz16(r0, c_base | half_c)]);
#pragma unroll
                    for (u32 ni = 0u; ni < NI; ni++) {
                        mma::mma_mx8_mx4(acc[mi][ni], a_frag, b_w[ni], scale, sb_w[ni], u16(sb));
                    }
                }
            }
        }
    }
}

// Double-buffered BK=128 K-loop shared by wide r2q and dmix.
template <u32 BM, u32 BN, u32 MI, u32 NI, bool REG_X>
static __device__ __forceinline__ void mx4_wide_kloop(
    mx4_smem_wide<BM, BN>& sm, const u8* x_q, const u8* x_s, const u8* wb0,
    u32 k, u64 rb, u32 rem_pack, u64 x_pol,
    u32 wm, u32 wn, u32 lane, u32 m_mask, float acc[MI][NI][4],
    bool rev_k = false, bool evict_w = false) {
    constexpr u32 W_STRIDE = mx4_smem_wide<BM, BN>::W_STRIDE;
    u32 k_blks = k >> 5u, n_slabs = k_blks >> 2u, stage = 0u;
    if (n_slabs == 0u) return;
    uint4 rx[BM >> 6u];
    auto kb_at = [&](u32 si) { return (rev_k ? (n_slabs - 1u - si) : si) << 2u; };
    auto load = [&](u32 kb, u32 st) -> u32 {
        mx4_copy_w128<BN, DS41_MX4_THR_WIDE, W_STRIDE>(wb0, rb, kb, 2u, sm.w_raw[st], evict_w);
        mx4_ld_a128<BM, REG_X>(x_q, sm.rows, kb, k, x_pol, sm.a_q[st], rx);
        return mx4_xs_k128<BM>(x_s, sm.rows, kb, k_blks);
    };
    auto commit = [&](u32 st, u32 sx) {
        mx4_st_a128<BM, REG_X>(sm.a_q[st], rx);
        if (threadIdx.x < BM) sm.a_s[st][threadIdx.x] = sx;
        prim::block_sync();
    };
    u32 sx = load(kb_at(0u), 0u);
    commit(0u, sx);
    for (u32 si = 0u; si < n_slabs; si++) {
        u32 next = stage ^ 1u;
        bool has_next = (si + 1u < n_slabs);
        u32 sx_next = has_next ? load(kb_at(si + 1u), next) : 0u;
        if (m_mask != 0u) {
            mx4_tc_w128<BM, BN, MI, NI, W_STRIDE>(sm.a_q[stage], sm.a_s[stage], sm.w_raw[stage],
                                                  kb_at(si) & 15u, rem_pack, wm, wn, lane, m_mask, acc);
        }
        if (has_next) commit(next, sx_next);
        stage = next;
    }
}

// Wide BN=256 BK=128 clamped ReLU^2 + sorted MXFP8 quant up_proj.
template <u32 MI>
static __device__ __forceinline__ u32 mx4_wide_mask(u32 wm, u32 m0, u32 n_tok) {
    u32 warp_m0 = m0 + ((wm * MI) << 4u), m_mask = 0u;
#pragma unroll
    for (u32 mi = 0u; mi < MI; mi++) {
        if (warp_m0 + (mi << 4u) < n_tok) m_mask |= (1u << mi);
    }
    return m_mask;
}

struct mx4_wide_tile { u32 m, n; bool reuse_x; };

template <u32 GroupN>
static __device__ __forceinline__ bool mx4_wide_map(u32 total_m, mx4_wide_tile& tile) {
    if (blockIdx.y >= total_m) return false;
    u32 n_tiles = gridDim.x, linear = blockIdx.y * n_tiles + blockIdx.x;
    if constexpr (GroupN == 0u) {
        u32 gm = DS41_MX4_GM;
        u32 mg = linear / (gm * n_tiles), rem = linear - mg * (gm * n_tiles);
        u32 size = min(total_m - mg * gm, gm);
        u32 n = rem / size;
        tile = {mg * gm + (rem - n * size), n, false};
    } else {
        u32 gn = DS41_MX4_DMIX_GN > 0u ? u32(DS41_MX4_DMIX_GN) : min(n_tiles, GroupN);
        u32 ng = linear / (gn * total_m), rem = linear - ng * (gn * total_m);
        u32 size = min(n_tiles - ng * gn, gn);
        u32 m = rem / size, pos = rem - m * size;
        tile = {m, ng * gn + pos, pos + 1u < size};
    }
    return true;
}

template <u32 BM, bool OUT_MX4 = false, bool MLOOP = false>
static __device__ __forceinline__ void mx4_r2q_wide(
    const u8* x_q, const u8* x_s, const u8* w0, const u32* offsets, const u32* perm,
    const u32* tile_meta, void* out_ptr, void* out_s_ptr, u32 n, u32 k, u32 stride,
    u32 w_off, u32 repeat, float cap, u32 flags, mx4_smem_wide<BM, 256u>& sm) {
    mx4_wide_tile tile;
    if (!mx4_wide_map<0u>(tile_meta[0], tile)) return;
    u32 m_tile = tile.m, n_tile = tile.n;
    u32 e = tile_meta[1u + 2u * m_tile], m_base = tile_meta[2u + 2u * m_tile];
    u32 start = offsets[e], e_tok = offsets[e + 1u] - start, n0 = n_tile << 8u;
    if (m_base >= e_tok) return;
    u32 m_limit = MLOOP ? min(e_tok, m_base + DS41_MX4_DMR_CAP) : min(e_tok, m_base + BM);
    u64 rb = u64(k >> 5u) * u64(DS41_MX4_BLK_B);
    const u8* wb0 = w0 + (u64(e) * stride + w_off + n0) * rb;
    u32 shift = (repeat > 0u && (repeat & (repeat - 1u)) == 0u)
        ? static_cast<u32>(__ffs(repeat) - 1) : 32u;
    if (threadIdx.x == 0u) {
        sm.epi = {out_ptr, out_s_ptr, nullptr, perm, start, m_limit, m_base, n0, n, 1u, flags, cap};
    }
    constexpr u32 MI = BM >> 5u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = warp >> 3u, wn = warp & 7u;
    u32 rem_pack = static_cast<u32>(reinterpret_cast<u64>(wb0) & 15ull)
        | (static_cast<u32>(rb & 15ull) << 16u);
    for (u32 m0 = m_base, m_idx = 0u; m0 < m_limit; m0 += BM, m_idx++) {
        bool last_m = (m0 + BM >= m_limit);
        bool rev_k = MLOOP && ((m_idx & 1u) != 0u);
        mx4_fill_rows<BM, false>(sm.rows, perm, start, m_limit, m0, repeat, shift);
        u32 m_mask = mx4_wide_mask<MI>(wm, m0, m_limit);
        float acc[MI][4][4] = {};
        mx4_wide_kloop<BM, 256u, MI, 4u, false>(
            sm, x_q, x_s, wb0, k, rb, rem_pack, 0ull, wm, wn, lane, m_mask, acc, rev_k, last_m);
        const volatile Mx4Epi* ep = &sm.epi;
        u8 *oq = static_cast<u8*>(ep->out_ptr), *os = static_cast<u8*>(ep->out_s_ptr);
        u32 e_start = ep->start, e_ntok = ep->n_tok, e_n0 = ep->n0, e_n = ep->n;
        u32 e_flags = ep->g_bf16, n_blks = e_n >> 5u;
        float e_cap = ep->swiglu_lim;
        u32 g = lane >> 2u, t4 = lane & 3u;
        if constexpr (OUT_MX4) {
            prim::block_sync();
#pragma unroll
            for (u32 mi = 0u; mi < MI; mi++) {
                if ((m_mask >> mi) & 1u) {
                    u32 lr0 = ((wm * MI + mi) << 4u) + g;
                    auto stg = [&](u32 idx, u32 lr) {
                        float4 lo = make_float4(
                            mx4_relu2(acc[mi][0][idx], e_cap, e_flags),
                            mx4_relu2(acc[mi][0][idx + 1u], e_cap, e_flags),
                            mx4_relu2(acc[mi][1][idx], e_cap, e_flags),
                            mx4_relu2(acc[mi][1][idx + 1u], e_cap, e_flags));
                        float4 hi = make_float4(
                            mx4_relu2(acc[mi][2][idx], e_cap, e_flags),
                            mx4_relu2(acc[mi][2][idx + 1u], e_cap, e_flags),
                            mx4_relu2(acc[mi][3][idx], e_cap, e_flags),
                            mx4_relu2(acc[mi][3][idx + 1u], e_cap, e_flags));
                        u32 out_w = 0u, sc = 0u;
                        bool z = false;
                        mx4_pack_q4<true>(lo, hi, t4, out_w, sc, z);
                        if (m0 + lr < e_ntok) {
                            sm.ep_q[lr][(wn << 2u) + t4] = out_w;
                            if (t4 == 0u) sm.ep_s[lr][wn] = static_cast<u8>(sc);
                        }
                    };
                    stg(0u, lr0);
                    stg(2u, lr0 + 8u);
                }
            }
            prim::block_sync();
            u64 ef = mx4_evict_pol();
#pragma unroll
            for (u32 p = 0u; p < (BM >> 6u); p++) {
                u32 u = tid + (p << 9u), r = u >> 3u, blk = u & 7u, t_r = m0 + r;
                if (t_r < e_ntok) {
                    u8 sc = sm.ep_s[r][blk];
                    u64 s_row = u64(e_start + t_r);
                    if (sc != 0u) {
                        uint4 v = *reinterpret_cast<const uint4*>(&sm.ep_q[r][blk << 2u]);
                        u64 off = s_row * u64(e_n >> 1u) + u64(e_n0 >> 1u) + (u64(blk) << 4u);
                        asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                                     :: "l"(oq + off), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ef)
                                     : "memory");
                    }
                    if (blk == 0u) {
                        *reinterpret_cast<uint2*>(os + s_row * u64(n_blks) + u64(e_n0 >> 5u)) =
                            *reinterpret_cast<const uint2*>(&sm.ep_s[r][0]);
                    }
                }
            }
            if constexpr (MLOOP) {
                if (!last_m) prim::block_sync();
            }
            continue;
        }
        u32 rr = tid >> 4u, blk = (tid >> 1u) & 7u, sub = tid & 1u, col0 = (blk << 5u) + (sub << 4u);
        prim::block_sync();
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) {
            if ((m_mask >> mi) & 1u) {
                u32 lr0 = (wm << 4u) + g, t_r0 = m0 + ((wm * MI + mi) << 4u) + g;
                bool ok0 = t_r0 < e_ntok, ok1 = t_r0 + 8u < e_ntok;
#pragma unroll
                for (u32 ni = 0u; ni < 4u; ni++) {
                    u32 c = (wn << 5u) + (ni << 3u) + (t4 << 1u);
                    if (ok0) {
                        *reinterpret_cast<float2*>(&sm.ep_f32[lr0][c]) = make_float2(
                            mx4_relu2(acc[mi][ni][0], e_cap, e_flags),
                            mx4_relu2(acc[mi][ni][1], e_cap, e_flags));
                    }
                    if (ok1) {
                        *reinterpret_cast<float2*>(&sm.ep_f32[lr0 + 8u][c]) = make_float2(
                            mx4_relu2(acc[mi][ni][2], e_cap, e_flags),
                            mx4_relu2(acc[mi][ni][3], e_cap, e_flags));
                    }
                }
            }
            prim::block_sync();
            u32 t_r = m0 + (((rr >> 4u) * MI + mi) << 4u) + (rr & 15u);
            bool ok = (t_r < e_ntok) && (e_n0 + col0 < e_n);
            float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
            if (ok) {
                const float* src = &sm.ep_f32[rr][col0];
                v0 = *reinterpret_cast<const float4*>(src);
                v1 = *reinterpret_cast<const float4*>(src + 4u);
                v2 = *reinterpret_cast<const float4*>(src + 8u);
                v3 = *reinterpret_cast<const float4*>(src + 12u);
            }
            u32 uam = max(max(mx4_u4(v0), mx4_u4(v1)), max(mx4_u4(v2), mx4_u4(v3)));
            uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
            if (ok) {
                u64 s_row = u64(e_start + t_r);
                u8* s_dst = os + s_row * u64(n_blks) + u64((e_n0 >> 5u) + blk);
                uint4* dst_q = reinterpret_cast<uint4*>(oq + s_row * u64(e_n) + u64(e_n0 + col0));
                if (uam == 0u) {
                    *dst_q = make_uint4(0u, 0u, 0u, 0u);
                    if (sub == 0u) *s_dst = 127u;
                } else {
                    float inv = 1.0f;
                    u32 sc = (uam > 0x7F800000u)
                        ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
                    *dst_q = make_uint4(mx4_pack4(v0, inv), mx4_pack4(v1, inv),
                                        mx4_pack4(v2, inv), mx4_pack4(v3, inv));
                    if (sub == 0u) *s_dst = static_cast<u8>(sc);
                }
            }
            prim::block_sync();
        }
    }
}

// Emits wide BN=256 or BN=384 gated down_mix global reductions.
template <bool OUT_F32, u32 BN, u32 MI>
static __device__ __forceinline__ void mx4_wide_red(
    const mx4_smem_wide<(MI << 5u), BN>& sm, void* e_out, const u32* e_perm,
    u32 e_start, u32 e_ntok, u32 e_m0, u32 e_n0, u32 e_n, u32 e_topk,
    u32 warp, u32 lane, u32 mi) {
    bool v4_ok = !OUT_F32 && (reinterpret_cast<u64>(e_out) & 15ull) == 0ull;
    if constexpr (!OUT_F32) {
        if (v4_ok) {
            u16* out16 = static_cast<u16*>(e_out);
#pragma unroll
            for (u32 rr = warp; rr < 32u; rr += 16u) {
                u32 t_r = e_m0 + (((rr >> 4u) * MI + mi) << 4u) + (rr & 15u);
                if (t_r < e_ntok) {
                    u32 c8 = lane << 3u;
                    u64 rb = u64(e_perm[e_start + t_r] / e_topk) * u64(e_n) + u64(e_n0 + c8);
                    uint4 pk = *reinterpret_cast<const uint4*>(&sm.ep_bf16[rr][c8]);
                    asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                                 :: "l"(out16 + rb), "r"(pk.x), "r"(pk.y), "r"(pk.z), "r"(pk.w)
                                 : "memory");
                }
            }
            if constexpr (BN == 384u) {
                u32 rr = warp + ((lane >> 4u) << 4u);
                u32 t_r = e_m0 + (((rr >> 4u) * MI + mi) << 4u) + (rr & 15u);
                if (t_r < e_ntok) {
                    u32 c8 = 256u + ((lane & 15u) << 3u);
                    u64 rb = u64(e_perm[e_start + t_r] / e_topk) * u64(e_n) + u64(e_n0 + c8);
                    uint4 pk = *reinterpret_cast<const uint4*>(&sm.ep_bf16[rr][c8]);
                    asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                                 :: "l"(out16 + rb), "r"(pk.x), "r"(pk.y), "r"(pk.z), "r"(pk.w)
                                 : "memory");
                }
            }
            return;
        }
        u16* out16 = static_cast<u16*>(e_out);
#pragma unroll
        for (u32 rr = warp; rr < 32u; rr += 16u) {
            u32 t_r = e_m0 + (((rr >> 4u) * MI + mi) << 4u) + (rr & 15u);
            if (t_r >= e_ntok) continue;
            u64 rb = u64(e_perm[e_start + t_r] / e_topk) * u64(e_n) + u64(e_n0);
#pragma unroll
            for (u32 h = 0u; h < (BN >> 6u); h++) {
                u32 c2 = (h << 6u) + (lane << 1u);
                u32 pk = *reinterpret_cast<const u32*>(&sm.ep_bf16[rr][c2]);
                asm volatile("red.global.add.noftz.bf16x2 [%0], %1;"
                             :: "l"(out16 + rb + c2), "r"(pk) : "memory");
            }
        }
    } else {
        float* out32 = static_cast<float*>(e_out);
#pragma unroll
        for (u32 rr = warp; rr < 32u; rr += 16u) {
            u32 t_r = e_m0 + (((rr >> 4u) * MI + mi) << 4u) + (rr & 15u);
            if (t_r >= e_ntok) continue;
            u64 rb = u64(e_perm[e_start + t_r] / e_topk) * u64(e_n) + u64(e_n0);
#pragma unroll
            for (u32 h = 0u; h < (BN >> 7u); h++) {
                u32 c4 = (h << 7u) + (lane << 2u);
                float4 v = *reinterpret_cast<const float4*>(&sm.ep_f32[rr][c4]);
                asm volatile("red.global.v4.f32.add [%0], {%1,%2,%3,%4};"
                             :: "l"(out32 + rb + c4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                             : "memory");
            }
        }
    }
}

// Wide BN=256 or BN=384 BK=128 gated down_mix kernel body.
template <bool OUT_F32, bool SORTED_X, u32 BM, u32 BN>
static __device__ __forceinline__ void mx4_dm_wide(
    const u8* x_q, const u8* x_s, const u8* w0, const void* gates, const u32* offsets,
    const u32* perm, const u32* tile_meta, void* out_ptr, u32 n, u32 k, u32 stride,
    u32 w_off, u32 repeat, u32 g_bf16, u32 top_k,
    mx4_smem_wide<BM, BN>& sm) {
    constexpr u32 group_n = OUT_F32 ? 2u : (BN == 384u ? 4u : 3u);
    mx4_wide_tile tile;
    if (!mx4_wide_map<group_n>(tile_meta[0], tile)) return;
    u32 m_tile = tile.m, n_tile = tile.n;
    u32 e = tile_meta[1u + 2u * m_tile], m0 = tile_meta[2u + 2u * m_tile];
    u32 start = offsets[e], n_tok = offsets[e + 1u] - start, n0 = n_tile * BN;
    u64 rb = u64(k >> 5u) * u64(DS41_MX4_BLK_B);
    const u8* wb0 = w0 + (u64(e) * stride + w_off + n0) * rb;
    u32 shift = (repeat > 0u && (repeat & (repeat - 1u)) == 0u)
        ? static_cast<u32>(__ffs(repeat) - 1) : 32u;
    if (threadIdx.x == 0u) {
        sm.epi = {out_ptr, nullptr, gates, perm, start, n_tok, m0, n0, n, top_k, g_bf16, 0.0f};
    }
    mx4_fill_rows<BM, SORTED_X>(sm.rows, perm, start, n_tok, m0, repeat, shift);
    constexpr u32 MI = BM >> 5u, NI = BN >> 6u, W_COLS = BN >> 3u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = warp >> 3u, wn = warp & 7u;
    u32 m_mask = mx4_wide_mask<MI>(wm, m0, n_tok);
    u32 rem_pack = static_cast<u32>(reinterpret_cast<u64>(wb0) & 15ull)
        | (static_cast<u32>(rb & 15ull) << 16u);
    u64 ef = mx4_evict_pol(), en = mx4_norm_pol();
    u64 x_pol = tile.reuse_x ? en : ef;
    constexpr bool REG_X = (BM == 64u);
    float acc[MI][NI][4] = {};
    mx4_wide_kloop<BM, BN, MI, NI, REG_X>(
        sm, x_q, x_s, wb0, k, rb, rem_pack, x_pol, wm, wn, lane, m_mask, acc);
    const volatile Mx4Epi* ep = &sm.epi;
    void* e_out = ep->out_ptr;
    const void* e_gates = ep->gates;
    const u32* e_perm = ep->perm;
    u32 e_start = ep->start, e_ntok = ep->n_tok, e_m0 = ep->m0, e_n0 = ep->n0;
    u32 e_n = ep->n, e_topk = ep->top_k, e_gbf16 = ep->g_bf16;
    u32 g = lane >> 2u, t4 = lane & 3u;
    prim::block_sync();
#pragma unroll
    for (u32 mi = 0u; mi < MI; mi++) {
        if ((m_mask >> mi) & 1u) {
            u32 lr0 = (wm << 4u) + g, t_r0 = e_m0 + ((wm * MI + mi) << 4u) + g;
            bool ok0 = t_r0 < e_ntok, ok1 = t_r0 + 8u < e_ntok;
            float g0 = ok0 ? mx4_ld_g(e_gates, e_perm[e_start + t_r0], e_gbf16) : 0.0f;
            float g1 = ok1 ? mx4_ld_g(e_gates, e_perm[e_start + t_r0 + 8u], e_gbf16) : 0.0f;
#pragma unroll
            for (u32 ni = 0u; ni < NI; ni++) {
                u32 c = wn * W_COLS + (ni << 3u) + (t4 << 1u);
                if constexpr (!OUT_F32) {
                    if (ok0) {
                        *reinterpret_cast<u32*>(&sm.ep_bf16[lr0][c]) =
                            mma::f32x2_to_bf16x2(acc[mi][ni][0] * g0, acc[mi][ni][1] * g0);
                    }
                    if (ok1) {
                        *reinterpret_cast<u32*>(&sm.ep_bf16[lr0 + 8u][c]) =
                            mma::f32x2_to_bf16x2(acc[mi][ni][2] * g1, acc[mi][ni][3] * g1);
                    }
                } else {
                    if (ok0) {
                        *reinterpret_cast<float2*>(&sm.ep_f32[lr0][c]) =
                            make_float2(acc[mi][ni][0] * g0, acc[mi][ni][1] * g0);
                    }
                    if (ok1) {
                        *reinterpret_cast<float2*>(&sm.ep_f32[lr0 + 8u][c]) =
                            make_float2(acc[mi][ni][2] * g1, acc[mi][ni][3] * g1);
                    }
                }
            }
        }
        prim::block_sync();
        mx4_wide_red<OUT_F32, BN, MI>(
            sm, e_out, e_perm, e_start, e_ntok, e_m0, e_n0, e_n, e_topk, warp, lane, mi);
        prim::block_sync();
    }
}

#endif
