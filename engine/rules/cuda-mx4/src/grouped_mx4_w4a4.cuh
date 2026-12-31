// Blackwell W4A4 MXFP4 grouped MoE prefill kernels.
#if defined(TESSERA_CUDA) && !defined(DS41_MX4_NO_W4A4)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

#ifndef DS41_MX4_W4A4_BM
#define DS41_MX4_W4A4_BM 128u
#endif
#ifndef DS41_MX4_W4A4_KIND
#define DS41_MX4_W4A4_KIND 0u
#endif
#ifndef DS41_MX4_W4A4_PLANAR
#define DS41_MX4_W4A4_PLANAR 0u
#endif
#ifndef DS41_MX4_W4A4_OUT4
#define DS41_MX4_W4A4_OUT4 1u
#endif
#ifndef DS41_MX4_W4A4_F32
#define DS41_MX4_W4A4_F32 0u
#endif
#ifndef DS41_MX4_W4A4_SQ
#define DS41_MX4_W4A4_SQ 0u
#endif
#ifndef DS41_MX4_W4A4_CP
#define DS41_MX4_W4A4_CP 0u
#endif
#ifndef DS41_MX4_W4A4_ML
#define DS41_MX4_W4A4_ML 0u
#endif

// Unpacks two packed 17-byte MXFP4 blocks from any alignment.
static __device__ __forceinline__ void mx4_w4_pack34(
    const u8* bp, u64 pol, uint4& qa, uint4& qb, u32& s_pair) {
    u32 rem = static_cast<u32>(reinterpret_cast<u64>(bp) & 15ull);
    const u8* a = bp - rem;
    uint4 v0 = mx4_ld_ev256_4(a, pol), v1 = mx4_ld_ev256_4(a + 16u, pol);
    uint4 v2 = mx4_ld_ev256_4(a + 32u, pol);
    u32 r0 = v0.x, r1 = v0.y, r2 = v0.z, r3 = v0.w;
    u32 r4 = v1.x, r5 = v1.y, r6 = v1.z, r7 = v1.w;
    u32 r8 = v2.x, r9 = v2.y, r10 = v2.z, r11 = v2.w;
    u32 r12 = (rem == 15u) ? u32(__ldg(a + 48u)) : 0u;
    if (rem & 8u) {
        r0 = r2; r1 = r3; r2 = r4; r3 = r5; r4 = r6; r5 = r7;
        r6 = r8; r7 = r9; r8 = r10; r9 = r11; r10 = r12;
    }
    if (rem & 4u) {
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5;
        r5 = r6; r6 = r7; r7 = r8; r8 = r9; r9 = r10;
    }
    u32 sh = (rem & 3u) << 3u;
    if (sh != 0u) {
        r0 = __funnelshift_r(r0, r1, sh); r1 = __funnelshift_r(r1, r2, sh);
        r2 = __funnelshift_r(r2, r3, sh); r3 = __funnelshift_r(r3, r4, sh);
        r4 = __funnelshift_r(r4, r5, sh); r5 = __funnelshift_r(r5, r6, sh);
        r6 = __funnelshift_r(r6, r7, sh); r7 = __funnelshift_r(r7, r8, sh);
        r8 = __funnelshift_r(r8, r9, sh);
    }
    s_pair = (r0 & 0xFFu) | (r4 & 0xFF00u);
    qa = make_uint4(__funnelshift_r(r0, r1, 8u), __funnelshift_r(r1, r2, 8u),
                    __funnelshift_r(r2, r3, 8u), __funnelshift_r(r3, r4, 8u));
    qb = make_uint4(__funnelshift_r(r4, r5, 16u), __funnelshift_r(r5, r6, 16u),
                    __funnelshift_r(r6, r7, 16u), __funnelshift_r(r7, r8, 16u));
}

// Loads four activation scales for one BK=128 stage.
template <u32 PAD = 0x7F7F7F7Fu>
static __device__ __forceinline__ u32 mx4_w4_ld_as(
    const u8* x_s, u32 sr, u32 ks, u32 nb64, u32 k_blks) {
    if (sr == 0xFFFFFFFFu) return PAD;
    const u8* sp = x_s + u64(sr) * u64(k_blks) + (u64(ks) << 2u);
    if (nb64 > 1u) {
        if (((k_blks & 3u) == 0u) && ((reinterpret_cast<u64>(x_s) & 3ull) == 0ull)) {
            return __ldg(reinterpret_cast<const u32*>(sp));
        }
        u32 lo = u32(__ldg(reinterpret_cast<const u16*>(sp)));
        u32 hi = u32(__ldg(reinterpret_cast<const u16*>(sp + 2u)));
        return lo | (hi << 16u);
    }
    return u32(__ldg(reinterpret_cast<const u16*>(sp))) | (PAD & 0xFFFF0000u);
}

// Copies one BK=128 activation slab into swizzled SMEM.
template <u32 BM, u32 THR, typename RowFn>
static __device__ __forceinline__ void mx4_w4_load_a(
    u32 (&a_q)[BM][16], u32 (&a_s)[BM], const u8* x_q, const u8* x_s,
    u32 k, u32 k_blks, u32 ks, u32 nb64, u32 tid, RowFn src_row) {
    u64 x_rb = u64(k) >> 1u, k_byte = u64(ks) << 6u;
#pragma unroll
    for (u32 u = tid; u < BM * 4u; u += THR) {
        u32 r = u >> 2u, c16 = u & 3u, sr = src_row(r);
        bool ok = (sr != 0xFFFFFFFFu) && (c16 < (nb64 << 1u));
        const u8* src = ok ? (x_q + u64(sr) * x_rb + k_byte + (c16 << 4u)) : x_q;
        matmul::cp16(&a_q[r][mx4_swiz16(r, c16)], src, ok);
    }
    if (tid < BM) a_s[tid] = mx4_w4_ld_as(x_s, src_row(tid), ks, nb64, k_blks);
}

// Quantizes and writes one 32-element register block.
template <bool OUT_MX4, bool ZERO_SKIP>
static __device__ __forceinline__ void mx4_w4_store32(
    float4 lo, float4 hi, u8* oq, u8* os, u64 s_row, u32 col_blk, u32 n,
    u32 t4, bool ok, u64 ef) {
    if constexpr (OUT_MX4) {
        u32 out_w = 0u, sc = 0u;
        bool z = false;
        mx4_pack_q4<ZERO_SKIP>(lo, hi, t4, out_w, sc, z);
        if (ok) {
            if (!z) {
                u64 off = s_row * u64(n >> 1u) + (u64(col_blk) << 4u) + (u64(t4) << 2u);
                asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;"
                             :: "l"(oq + off), "r"(out_w), "l"(ef) : "memory");
            }
            if (t4 == 0u) os[s_row * u64(n >> 5u) + u64(col_blk)] = static_cast<u8>(sc);
        }
    } else {
        u32 uam = max(mx4_u4(lo), mx4_u4(hi));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 2u));
        float inv = 1.0f;
        bool z = ZERO_SKIP && (uam == 0u);
        u32 sc = z ? 127u : ((uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv));
        u32 w0 = z ? 0u : (u32(mma::f2_e4m3x2(lo.x * inv, lo.y * inv))
                           | (u32(mma::f2_e4m3x2(lo.z * inv, lo.w * inv)) << 16u));
        u32 w1 = z ? 0u : (u32(mma::f2_e4m3x2(hi.x * inv, hi.y * inv))
                           | (u32(mma::f2_e4m3x2(hi.z * inv, hi.w * inv)) << 16u));
        u32 x0 = __shfl_xor_sync(0xFFFFFFFFu, w0, 1u);
        u32 x1 = __shfl_xor_sync(0xFFFFFFFFu, w1, 1u);
        bool odd = (t4 & 1u) != 0u;
        u32 sel = odd ? 0x7632u : 0x5410u;
        u32 v_lo = __byte_perm(odd ? x0 : w0, odd ? w0 : x0, sel);
        u32 v_hi = __byte_perm(odd ? x1 : w1, odd ? w1 : x1, sel);
        bool hi2 = (t4 & 2u) != 0u;
        u32 mine = hi2 ? v_hi : v_lo;
        u32 peer = __shfl_xor_sync(0xFFFFFFFFu, hi2 ? v_lo : v_hi, 2u);
        u32 out_lo = hi2 ? peer : mine, out_hi = hi2 ? mine : peer;
        if (ok) {
            u64 off = s_row * u64(n) + (u64(col_blk) << 5u) + (u64(t4) << 3u);
            asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                         :: "l"(oq + off), "r"(out_lo), "r"(out_hi), "l"(ef) : "memory");
            if (t4 == 0u) os[s_row * u64(n >> 5u) + u64(col_blk)] = static_cast<u8>(sc);
        }
    }
}

// Register-only SwiGLU epilogue emitting MXFP4 or MXFP8.
template <bool OUT_MX4, u32 IDX>
static __device__ __forceinline__ void mx4_w4_epi(
    const float acc[8][4], float lim, u8* oq, u8* os,
    u64 s_row, u32 col_blk, u32 n, u32 t4, bool ok, u64 ef) {
    float4 lo = make_float4(
        mx4_swiglu(acc[0][IDX], acc[4][IDX], lim),
        mx4_swiglu(acc[0][IDX + 1u], acc[4][IDX + 1u], lim),
        mx4_swiglu(acc[1][IDX], acc[5][IDX], lim),
        mx4_swiglu(acc[1][IDX + 1u], acc[5][IDX + 1u], lim));
    float4 hi = make_float4(
        mx4_swiglu(acc[2][IDX], acc[6][IDX], lim),
        mx4_swiglu(acc[2][IDX + 1u], acc[6][IDX + 1u], lim),
        mx4_swiglu(acc[3][IDX], acc[7][IDX], lim),
        mx4_swiglu(acc[3][IDX + 1u], acc[7][IDX + 1u], lim));
    mx4_w4_store32<OUT_MX4, false>(lo, hi, oq, os, s_row, col_blk, n, t4, ok, ef);
}

// Register-only clamped ReLU^2 epilogue emitting MXFP4 or MXFP8.
template <bool OUT_MX4, u32 BASE, u32 IDX>
static __device__ __forceinline__ void mx4_r24_epi(
    const float acc[8][4], float cap, u32 flags, u8* oq, u8* os,
    u64 s_row, u32 col_blk, u32 n, u32 t4, bool ok, u64 ef) {
    float4 lo = make_float4(
        mx4_relu2(acc[BASE][IDX], cap, flags),
        mx4_relu2(acc[BASE][IDX + 1u], cap, flags),
        mx4_relu2(acc[BASE + 1u][IDX], cap, flags),
        mx4_relu2(acc[BASE + 1u][IDX + 1u], cap, flags));
    float4 hi = make_float4(
        mx4_relu2(acc[BASE + 2u][IDX], cap, flags),
        mx4_relu2(acc[BASE + 2u][IDX + 1u], cap, flags),
        mx4_relu2(acc[BASE + 3u][IDX], cap, flags),
        mx4_relu2(acc[BASE + 3u][IDX + 1u], cap, flags));
    mx4_w4_store32<OUT_MX4, true>(lo, hi, oq, os, s_row, col_blk, n, t4, ok, ef);
}

template <u32 ROWS, u32 STAGES, u32 W_STRIDE>
struct mx4_w4_w {
    u32 w_raw[STAGES][ROWS][W_STRIDE];
};
template <u32 ROWS, u32 STAGES>
struct mx4_w4_w<ROWS, STAGES, 16u> {
    u32 w_q[STAGES][ROWS][16];
    u32 w_s[STAGES][ROWS];
};

// Reads one unaligned `u32` from a shared packed row.
static __device__ __forceinline__ u32 mx4_ld_u32(const u32* row, u32 pos) {
    u32 w = pos >> 2u, sh = (pos & 3u) << 3u;
    return sh ? __funnelshift_r(row[w], row[w + 1u], sh) : row[w];
}

template <u32 BM, u32 BN, u32 STAGES, u32 W_STRIDE = 16u, u32 BN_OUT = BN>
struct alignas(16) mx4_smem_gu4 {
    union {
        struct {
            u32 a_q[STAGES][BM][16];
            mx4_w4_w<BN * 2u, STAGES, W_STRIDE> w;
            u32 a_s[STAGES][BM];
        };
        struct {
            u32 ep_q[BM][BN_OUT >> 3u];
            u8 ep_s[BM][BN_OUT >> 5u];
        };
    };
    u32 rows[BM];
    Mx4Epi epi;
};
static_assert(sizeof(mx4_smem_gu4<128u, 96u, 3u>) <= 66048u, "gu4_128_96 smem");
static_assert(sizeof(mx4_smem_gu4<64u, 96u, 2u>) <= 35328u, "gu4_64_96 smem");
static_assert(sizeof(mx4_smem_gu4<128u, 128u, 3u>) <= 79104u, "gu4_128_128 smem");
static_assert(sizeof(mx4_smem_gu4<64u, 128u, 2u>) <= 44032u, "gu4_64_128 smem");
static_assert(sizeof(mx4_smem_gu4<128u, 64u, 2u>) <= 35584u, "gu4_128_64 smem");
static_assert(sizeof(mx4_smem_gu4<64u, 64u, 2u>) <= 26624u, "gu4_64_64 smem");
static_assert(sizeof(mx4_smem_gu4<128u, 128u, 2u, 28u, 256u>) <= 75776u, "gu4cp_128_128 smem");
static_assert(sizeof(mx4_smem_gu4<64u, 128u, 2u, 28u, 256u>) <= 66560u, "gu4cp_64_128 smem");
static_assert(sizeof(mx4_smem_gu4<128u, 96u, 2u, 24u, 192u>) <= 55296u, "gu4cp_128_96 smem");
static_assert(sizeof(mx4_smem_gu4<64u, 96u, 2u, 24u, 192u>) <= 46080u, "gu4cp_64_96 smem");
static_assert(sizeof(mx4_smem_gu4<128u, 64u, 2u, 24u, 128u>) <= 43008u, "gu4cp_128_64 smem");
static_assert(sizeof(mx4_smem_gu4<64u, 64u, 2u, 24u, 128u>) <= 33792u, "gu4cp_64_64 smem");

// Runs W4A4 gate+up MMA directly from raw packed SMEM.
template <u32 BM, u32 BN, u32 W_STRIDE, bool RELU2>
static __device__ __forceinline__ void mx4_gu4cp_comp(
    const u32 a_q[BM][16], const u32 w_raw[BN * 2u][W_STRIDE], const u32 a_s[BM],
    u32 kt_slab, u32 rem_pack, u32 wm, u32 wn, u32 lane, u32 m_mask, u32 nb64,
    float acc[2][8][4]) {
    u32 g = lane >> 2u, t = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t & 1u) << 3u), m_base = wm << 5u, wn_base = wn << 5u;
    u32 rem0 = rem_pack & 15u, rem1 = RELU2 ? rem0 : ((rem_pack >> 8u) & 15u);
    u32 rb16 = rem_pack >> 16u;
    u32 sa0 = (m_mask & 1u) ? a_s[m_base + sa_off] : 0x7F7F7F7Fu;
    u32 sa1 = (m_mask & 2u) ? a_s[m_base + 16u + sa_off] : 0x7F7F7F7Fu;
    auto ld_sw = [&](u32 wr, u32 r_mat, u32 rm) -> u32 {
        u32 bo = (rm + r_mat * rb16 + kt_slab) & 15u;
        const u8* w8 = reinterpret_cast<const u8*>(w_raw[wr]);
        u32 sw = u32(w8[bo]) | (u32(w8[bo + 17u]) << 8u);
        if (nb64 > 1u) sw |= (u32(w8[bo + 34u]) << 16u) | (u32(w8[bo + 51u]) << 24u);
        else sw |= 0x7F7F0000u;
        return sw;
    };
    u32 wr_s0 = wn_base + (t << 3u) + g;
    u32 sw_g = ld_sw(wr_s0, wr_s0, rem0);
    u32 sw_u = ld_sw(BN + wr_s0, RELU2 ? (BN + wr_s0) : wr_s0, rem1);
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        if (p >= nb64) break;
        u32 af0[4], af1[4], ac = (p << 1u) | half_c;
        u32 r0 = m_base + a_ld_r, r1 = r0 + 16u;
        if (m_mask & 1u) mma::ldmatrix_x4(af0, &a_q[r0][mx4_swiz16(r0, ac)]);
        if (m_mask & 2u) mma::ldmatrix_x4(af1, &a_q[r1][mx4_swiz16(r1, ac)]);
        u32 b_off = p * 34u;
        u16 bid = u16(p << 1u);
#pragma unroll
        for (u32 half = 0u; half < 2u; half++) {
            u32 sw = (half == 0u) ? sw_g : sw_u;
            u32 rm = (half == 0u) ? rem0 : rem1;
            u32 n_off = half << 2u;
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                u32 wl = wn_base + (ni << 3u) + g;
                u32 wr = (half == 0u) ? wl : (BN + wl);
                u32 r_mat = (half != 0u && RELU2) ? wr : wl;
                u32 bo = ((rm + r_mat * rb16 + kt_slab) & 15u) + b_off;
                u32 bw[2] = {
                    mx4_ld_u32(w_raw[wr], bo + 1u + (t << 2u)),
                    mx4_ld_u32(w_raw[wr], bo + 18u + (t << 2u)),
                };
                if (m_mask & 1u) mma::mma_mxf4_k64(acc[0][n_off + ni], af0, bw, sa0, sw, bid, 0u, bid, u16(ni));
                if (m_mask & 2u) mma::mma_mxf4_k64(acc[1][n_off + ni], af1, bw, sa1, sw, bid, 0u, bid, u16(ni));
            }
        }
    }
}

// Issues planar weight async copy with optional L2 eviction.
static __device__ __forceinline__ void mx4_w4_cpw(
    void* dst, const u8* src, const u8* safe, bool ok, u64 w_pol) {
#if DS41_MX4_DMIX_EVICT >= 1u
    if (ok) mx4_dmr_cp16_hint(dst, src, w_pol);
    else matmul::cp16(dst, safe, false);
#else
    (void)w_pol;
    matmul::cp16(dst, ok ? src : safe, ok);
#endif
}

// Stages MXFP4 outputs to SMEM for coalesced global writes.
template <u32 BM, u32 BN, u32 STAGES, u32 W_STRIDE, bool RELU2>
static __device__ __forceinline__ void mx4_gu4_epi4(
    mx4_smem_gu4<BM, BN, STAGES, W_STRIDE, RELU2 ? (BN * 2u) : BN>& sm,
    const float acc[2][8][4], u32 m0, u32 wm, u32 wn, u32 lane, u32 m_mask) {
    constexpr u32 WARPS_N = BN >> 5u, BN_OUT = RELU2 ? (BN * 2u) : BN;
    constexpr u32 N_BLKS = BN_OUT >> 5u, THR = (BM >> 5u) * WARPS_N * 32u;
    const volatile Mx4Epi* ep = &sm.epi;
    u8 *eoq = static_cast<u8*>(ep->out_ptr), *eos = static_cast<u8*>(ep->out_s_ptr);
    u32 e_start = ep->start, e_ntok = ep->n_tok, e_n0 = ep->n0, e_n = ep->n;
    u32 e_flags = ep->g_bf16, n_blks = e_n >> 5u;
    float e_lim = ep->swiglu_lim;
    u32 tid = threadIdx.x, g = lane >> 2u, t4 = lane & 3u;
    auto stg = [&](float4 lo, float4 hi, u32 lr, u32 lb) {
        u32 out_w = 0u, sc = 0u;
        bool z = false;
        mx4_pack_q4<RELU2>(lo, hi, t4, out_w, sc, z);
        if (m0 + lr < e_ntok) {
            sm.ep_q[lr][(lb << 2u) + t4] = out_w;
            if (t4 == 0u) sm.ep_s[lr][lb] = static_cast<u8>(sc);
        }
    };
    prim::block_sync();
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        if (!((m_mask >> mi) & 1u)) continue;
        u32 lr0 = ((wm * 2u + mi) << 4u) + g;
#pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            u32 idx = h << 1u, lr = lr0 + (h << 3u);
            if constexpr (RELU2) {
#pragma unroll
                for (u32 b = 0u; b < 2u; b++) {
                    u32 k0 = b << 2u;
                    float4 lo = make_float4(
                        mx4_relu2(acc[mi][k0][idx], e_lim, e_flags),
                        mx4_relu2(acc[mi][k0][idx + 1u], e_lim, e_flags),
                        mx4_relu2(acc[mi][k0 + 1u][idx], e_lim, e_flags),
                        mx4_relu2(acc[mi][k0 + 1u][idx + 1u], e_lim, e_flags));
                    float4 hi = make_float4(
                        mx4_relu2(acc[mi][k0 + 2u][idx], e_lim, e_flags),
                        mx4_relu2(acc[mi][k0 + 2u][idx + 1u], e_lim, e_flags),
                        mx4_relu2(acc[mi][k0 + 3u][idx], e_lim, e_flags),
                        mx4_relu2(acc[mi][k0 + 3u][idx + 1u], e_lim, e_flags));
                    stg(lo, hi, lr, wn + b * WARPS_N);
                }
            } else {
                float4 lo = make_float4(
                    mx4_swiglu(acc[mi][0][idx], acc[mi][4][idx], e_lim),
                    mx4_swiglu(acc[mi][0][idx + 1u], acc[mi][4][idx + 1u], e_lim),
                    mx4_swiglu(acc[mi][1][idx], acc[mi][5][idx], e_lim),
                    mx4_swiglu(acc[mi][1][idx + 1u], acc[mi][5][idx + 1u], e_lim));
                float4 hi = make_float4(
                    mx4_swiglu(acc[mi][2][idx], acc[mi][6][idx], e_lim),
                    mx4_swiglu(acc[mi][2][idx + 1u], acc[mi][6][idx + 1u], e_lim),
                    mx4_swiglu(acc[mi][3][idx], acc[mi][7][idx], e_lim),
                    mx4_swiglu(acc[mi][3][idx + 1u], acc[mi][7][idx + 1u], e_lim));
                stg(lo, hi, lr, wn);
            }
        }
    }
    prim::block_sync();
    u64 ef = mx4_evict_pol();
    constexpr u32 TOT = BM * N_BLKS;
#pragma unroll
    for (u32 u = tid; u < TOT; u += THR) {
        constexpr bool POW2 = (N_BLKS & (N_BLKS - 1u)) == 0u;
        constexpr u32 SH = (N_BLKS == 8u) ? 3u : ((N_BLKS == 4u) ? 2u : 1u);
        u32 r = POW2 ? (u >> SH) : (u / N_BLKS);
        u32 blk = POW2 ? (u & (N_BLKS - 1u)) : (u - r * N_BLKS);
        u32 t_r = m0 + r;
        if (t_r >= e_ntok) continue;
        u8 sc = sm.ep_s[r][blk];
        u64 s_row = u64(e_start + t_r);
        if (!RELU2 || sc != 0u) {
            uint4 v = *reinterpret_cast<const uint4*>(&sm.ep_q[r][blk << 2u]);
            u64 off = s_row * u64(e_n >> 1u) + u64(e_n0 >> 1u) + (u64(blk) << 4u);
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                         :: "l"(eoq + off), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ef)
                         : "memory");
        }
        if constexpr (N_BLKS == 8u) {
            if (blk == 0u) *reinterpret_cast<uint2*>(eos + s_row * u64(n_blks) + u64(e_n0 >> 5u)) =
                *reinterpret_cast<const uint2*>(&sm.ep_s[r][0]);
        } else if constexpr (N_BLKS == 4u) {
            if (blk == 0u) *reinterpret_cast<u32*>(eos + s_row * u64(n_blks) + u64(e_n0 >> 5u)) =
                *reinterpret_cast<const u32*>(&sm.ep_s[r][0]);
        } else {
            eos[s_row * u64(n_blks) + u64((e_n0 >> 5u) + blk)] = sc;
        }
    }
}

// Runs W4A4 m16n8k64 gate+up MMA over one BK=128 stage.
template <u32 BM, u32 BN>
static __device__ __forceinline__ void mx4_gu4_comp(
    const u32 a_q[BM][16], const u32 w_q[BN * 2u][16],
    const u32 a_s[BM], const u32 w_s[BN * 2u],
    u32 wm, u32 wn, u32 lane, u32 m_mask, u32 nb64, float acc[2][8][4]) {
    u32 g = lane >> 2u, t = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t & 1u) << 3u), m_base = wm << 5u, wn_base = wn << 5u;
    u32 sa0 = (m_mask & 1u) ? a_s[m_base + sa_off] : 0x7F7F7F7Fu;
    u32 sa1 = (m_mask & 2u) ? a_s[m_base + 16u + sa_off] : 0x7F7F7F7Fu;
    u32 sw_g = w_s[wn_base + (t << 3u) + g];
    u32 sw_u = w_s[BN + wn_base + (t << 3u) + g];
    u32 wr_d = ((lane >> 4u) << 3u) + (lane & 7u), wc_h = (lane >> 3u) & 1u;
    u32 rg0 = wn_base + wr_d, rg1 = rg0 + 16u, ru0 = BN + rg0, ru1 = BN + rg1;
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        if (p >= nb64) break;
        u32 af0[4], af1[4], b0[4], b1[4];
        u32 ac = (p << 1u) | half_c, wc = (p << 1u) | wc_h;
        u32 r0 = m_base + a_ld_r, r1 = r0 + 16u;
        if (m_mask & 1u) mma::ldmatrix_x4(af0, &a_q[r0][mx4_swiz16(r0, ac)]);
        if (m_mask & 2u) mma::ldmatrix_x4(af1, &a_q[r1][mx4_swiz16(r1, ac)]);
        mma::ldmatrix_x4(b0, &w_q[rg0][mx4_swiz16(rg0, wc)]);
        mma::ldmatrix_x4(b1, &w_q[rg1][mx4_swiz16(rg1, wc)]);
        u16 bid = u16(p << 1u);
        auto fire = [&](const u32 bf[4], u32 sw, u32 n0, u16 tb0) {
            u32 bl[2] = {bf[0], bf[1]}, bh[2] = {bf[2], bf[3]};
            if (m_mask & 1u) {
                mma::mma_mxf4_k64(acc[0][n0], af0, bl, sa0, sw, bid, 0u, bid, tb0);
                mma::mma_mxf4_k64(acc[0][n0 + 1u], af0, bh, sa0, sw, bid, 0u, bid, u16(tb0 + 1u));
            }
            if (m_mask & 2u) {
                mma::mma_mxf4_k64(acc[1][n0], af1, bl, sa1, sw, bid, 0u, bid, tb0);
                mma::mma_mxf4_k64(acc[1][n0 + 1u], af1, bh, sa1, sw, bid, 0u, bid, u16(tb0 + 1u));
            }
        };
        fire(b0, sw_g, 0u, 0u);
        mma::ldmatrix_x4(b0, &w_q[ru0][mx4_swiz16(ru0, wc)]);
        fire(b1, sw_g, 2u, 2u);
        mma::ldmatrix_x4(b1, &w_q[ru1][mx4_swiz16(ru1, wc)]);
        fire(b0, sw_u, 4u, 0u);
        fire(b1, sw_u, 6u, 2u);
    }
}

// Multi-stage async K-loop shared by gu4 and dm4.
template <u32 STAGES, typename IssueFn, typename CompFn>
static __device__ __forceinline__ void mx4_w4_kloop(u32 n_iters, IssueFn&& issue, CompFn&& comp) {
    if constexpr (STAGES == 3u) {
        if (n_iters > 0u) issue(0u, 0u);
        if (n_iters > 1u) issue(1u, 1u);
        u32 cur = 0u, nxt = 2u;
#pragma unroll 1
        for (u32 it = 0u; it < n_iters; it++) {
            if (it + 1u < n_iters) matmul::cp_wait1();
            else matmul::cp_wait0();
            prim::block_sync();
            if (it + 2u < n_iters) {
                issue(nxt, it + 2u);
                nxt = (nxt == 2u) ? 0u : (nxt + 1u);
            }
            comp(cur, it);
            cur = (cur == 2u) ? 0u : (cur + 1u);
        }
    } else {
        if (n_iters > 0u) issue(0u, 0u);
#pragma unroll 1
        for (u32 it = 0u; it < n_iters; it++) {
            u32 cur = it & 1u, nxt = cur ^ 1u;
            matmul::cp_wait0();
            prim::block_sync();
            if (it + 1u < n_iters) issue(nxt, it + 1u);
            comp(cur, it);
        }
    }
}

// W4A4 grouped SwiGLU or clamped ReLU^2 up kernel body.
template <u32 BM, u32 BN, bool PLANAR, bool OUT_MX4, bool RELU2 = false,
          bool CP_W = false, bool MLOOP = false>
static __device__ __forceinline__ void mx4_gu4_body(
    const u8* x_q, const u8* x_s, const u8* wg, const u8* wu, const u32* offsets, const u32* perm,
    const u32* tile_meta, void* oq, void* os, u32 n, u32 k, u32 stride, u32 w_off, u32 repeat,
    float lim, u32 flags) {
    constexpr u32 WARPS_M = BM >> 5u, WARPS_N = BN >> 5u;
    constexpr u32 THR = WARPS_M * WARPS_N * 32u;
    constexpr bool USE_CP = CP_W && !PLANAR;
    constexpr u32 W_STRIDE = USE_CP ? ((BN == 128u) ? 28u : 24u) : 16u;
    constexpr u32 STAGES = USE_CP ? 2u : ((BM == 128u && BN >= 96u) ? 3u : 2u);
    constexpr u32 BN_OUT = RELU2 ? (BN * 2u) : BN;
    extern __shared__ u32 sm_raw[];
    auto& sm = *reinterpret_cast<mx4_smem_gu4<BM, BN, STAGES, W_STRIDE, BN_OUT>*>(sm_raw);
    Mx4GuTile tile;
    if (!mx4_gu_q_setup<BM, BN_OUT>(wg, wu, offsets, perm, tile_meta, oq, os, n, k,
                                    stride, repeat, lim, sm.rows, sm.epi, tile, w_off, flags)) {
        return;
    }
    if (tile.m0 >= tile.n_tok) return;
    u32 m_limit = MLOOP ? min(tile.n_tok, tile.m0 + DS41_MX4_DMR_CAP) : min(tile.n_tok, tile.m0 + BM);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if constexpr (MLOOP) {
        if (tid == 0u) sm.epi.n_tok = m_limit;
    }
    u32 wm = warp / WARPS_N, wn = warp - wm * WARPS_N;
    u32 k_blks = k >> 5u, k64_tot = k >> 6u, n_iters = (k64_tot + 1u) >> 1u;
    u64 q_rb = u64(k) >> 1u, s_rb = u64(k_blks), q_exp = u64(stride) * q_rb;
    u64 exp_off = u64(tile.e) * u64(stride) * (q_rb + s_rb);
    const u8 *wg_q = wg + exp_off, *wg_s = wg_q + q_exp;
    const u8 *wu_q = RELU2 ? wg_q : (wu + exp_off), *wu_s = RELU2 ? wg_s : (wu_q + q_exp);
    u32 start = offsets[tile.e];
    for (u32 m0 = tile.m0, m_idx = 0u; m0 < m_limit; m0 += BM, m_idx++) {
        if constexpr (MLOOP) {
            if (m_idx > 0u) {
                if (tid < BM) {
                    u32 t_r = m0 + tid;
                    sm.rows[tid] = (t_r < m_limit)
                        ? mx4_div_tk(__ldg(perm + start + t_r), repeat) : 0xFFFFFFFFu;
                }
                prim::block_sync();
            }
        }
        bool last_m = (m0 + BM >= m_limit);
        bool rev_k = MLOOP && ((m_idx & 1u) != 0u);
        u32 m_mask = mx4_pl_mmask<2u>(m0 + (wm << 5u), m_limit);
        u64 w_pol = (last_m && (!MLOOP ? (tile.n_tok <= BM) : true))
            ? mx4_evict_pol() : mx4_norm_pol();
        auto issue = [&](u32 st, u32 it) {
            u32 k_it = rev_k ? (n_iters - 1u - it) : it;
            u32 nb64 = min(2u, k64_tot - (k_it << 1u));
            mx4_w4_load_a<BM, THR>(sm.a_q[st], sm.a_s[st], x_q, x_s, k, k_blks, k_it, nb64, tid,
                                   [&](u32 r) { return sm.rows[r]; });
            if constexpr (USE_CP) {
                constexpr u32 SPLIT = RELU2 ? 0u : BN;
                mx4_copy_w128<BN * 2u, THR, W_STRIDE, SPLIT>(
                    tile.wb0, tile.rb, k_it << 2u, nb64, sm.w.w_raw[st], last_m, tile.wb1);
            } else {
#pragma unroll
                for (u32 h = tid; h < BN * 4u; h += THR) {
                    u32 wr = h >> 1u, kh = h & 1u;
                    u32 c0 = kh << 1u, c1 = c0 | 1u;
                    bool ok = kh < nb64;
                    if constexpr (PLANAR) {
                        u32 r_in = w_off + tile.n0 + (RELU2 ? wr : (wr < BN ? wr : (wr - BN)));
                        const u8* wq_r = ((RELU2 || wr < BN) ? wg_q : wu_q) + u64(r_in) * q_rb;
                        const u8* ws_r = ((RELU2 || wr < BN) ? wg_s : wu_s) + u64(r_in) * s_rb;
                        u64 bo = (u64(k_it) << 6u) + (u64(kh) << 5u);
                        mx4_w4_cpw(&sm.w.w_q[st][wr][mx4_swiz16(wr, c0)], wq_r + bo, wg_q, ok, w_pol);
                        mx4_w4_cpw(&sm.w.w_q[st][wr][mx4_swiz16(wr, c1)], wq_r + bo + 16u, wg_q, ok, w_pol);
                        u16 sv = ok ? __ldg(reinterpret_cast<const u16*>(ws_r + (k_it << 2u) + c0))
                                    : u16(0x7F7Fu);
                        reinterpret_cast<u16*>(&sm.w.w_s[st][wr])[kh] = sv;
                    } else {
                        uint4 qa = make_uint4(0u, 0u, 0u, 0u), qb = qa;
                        u32 sp = 0x7F7Fu;
                        if (ok) {
                            const u8* wrow = (RELU2 || wr < BN)
                                ? (tile.wb0 + u64(wr) * tile.rb)
                                : (tile.wb1 + u64(wr - BN) * tile.rb);
                            mx4_w4_pack34(wrow + u64((k_it << 2u) + c0) * 17ull, w_pol, qa, qb, sp);
                        }
                        *reinterpret_cast<uint4*>(&sm.w.w_q[st][wr][mx4_swiz16(wr, c0)]) = qa;
                        *reinterpret_cast<uint4*>(&sm.w.w_q[st][wr][mx4_swiz16(wr, c1)]) = qb;
                        reinterpret_cast<u16*>(&sm.w.w_s[st][wr])[kh] = static_cast<u16>(sp);
                    }
                }
            }
            matmul::cp_commit();
        };
        float acc[2][8][4] = {};
        mx4_w4_kloop<STAGES>(n_iters, issue, [&](u32 st, u32 it) {
            if (m_mask != 0u) {
                u32 k_it = rev_k ? (n_iters - 1u - it) : it;
                u32 nb64 = min(2u, k64_tot - (k_it << 1u));
                if constexpr (USE_CP) {
                    mx4_gu4cp_comp<BM, BN, W_STRIDE, RELU2>(
                        sm.a_q[st], sm.w.w_raw[st], sm.a_s[st], (k_it << 2u) & 15u,
                        tile.rem_pack, wm, wn, lane, m_mask, nb64, acc);
                } else {
                    mx4_gu4_comp<BM, BN>(sm.a_q[st], sm.w.w_q[st], sm.a_s[st], sm.w.w_s[st],
                                         wm, wn, lane, m_mask, nb64, acc);
                }
            }
        });
        if constexpr (USE_CP && OUT_MX4) {
            mx4_gu4_epi4<BM, BN, STAGES, W_STRIDE, RELU2>(sm, acc, m0, wm, wn, lane, m_mask);
        } else {
            const volatile Mx4Epi* ep = &sm.epi;
            u8 *eoq = static_cast<u8*>(ep->out_ptr), *eos = static_cast<u8*>(ep->out_s_ptr);
            u32 e_start = ep->start, e_ntok = ep->n_tok, e_n0 = ep->n0, e_n = ep->n;
            u32 e_flags = ep->g_bf16;
            float e_lim = ep->swiglu_lim;
            u32 g = lane >> 2u, t4 = lane & 3u, col_blk = (e_n0 >> 5u) + wn;
            u64 ef = mx4_evict_pol();
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) {
                if (!((m_mask >> mi) & 1u)) continue;
                u32 t_r0 = m0 + ((wm * 2u + mi) << 4u) + g;
                u64 sr0 = u64(e_start + t_r0), sr1 = sr0 + 8ull;
                bool ok0 = t_r0 < e_ntok, ok1 = t_r0 + 8u < e_ntok;
                if constexpr (RELU2) {
                    u32 col_blk1 = col_blk + (BN >> 5u);
                    mx4_r24_epi<OUT_MX4, 0u, 0u>(acc[mi], e_lim, e_flags, eoq, eos, sr0, col_blk, e_n, t4, ok0, ef);
                    mx4_r24_epi<OUT_MX4, 0u, 2u>(acc[mi], e_lim, e_flags, eoq, eos, sr1, col_blk, e_n, t4, ok1, ef);
                    mx4_r24_epi<OUT_MX4, 4u, 0u>(acc[mi], e_lim, e_flags, eoq, eos, sr0, col_blk1, e_n, t4, ok0, ef);
                    mx4_r24_epi<OUT_MX4, 4u, 2u>(acc[mi], e_lim, e_flags, eoq, eos, sr1, col_blk1, e_n, t4, ok1, ef);
                } else {
                    mx4_w4_epi<OUT_MX4, 0u>(acc[mi], e_lim, eoq, eos, sr0, col_blk, e_n, t4, ok0, ef);
                    mx4_w4_epi<OUT_MX4, 2u>(acc[mi], e_lim, eoq, eos, sr1, col_blk, e_n, t4, ok1, ef);
                }
            }
        }
        if constexpr (MLOOP) {
            if (!last_m) prim::block_sync();
        }
    }
}

template <u32 BM, u32 BN, u32 STAGES, u32 W_STRIDE = 16u>
struct alignas(16) mx4_smem_dm4 {
    union {
        struct {
            u32 a_q[STAGES][BM][16];
            mx4_w4_w<BN, STAGES, W_STRIDE> w;
            u32 a_s[STAGES][BM];
        };
        u16 ep_bf16[32][BN + 8u];
        float ep_f32[16][BN + 4u];
    };
    u32 rows[BM];
    float ep_g[BM];
};
static_assert(sizeof(mx4_smem_dm4<128u, 256u, 3u>) <= 79872u, "dm4_128_256 smem");
static_assert(sizeof(mx4_smem_dm4<64u, 256u, 2u>) <= 44544u, "dm4_64_256 smem");
static_assert(sizeof(mx4_smem_dm4<128u, 128u, 2u>) <= 36352u, "dm4_128_128 smem");
static_assert(sizeof(mx4_smem_dm4<64u, 128u, 3u>) <= 40192u, "dm4_64_128 smem");
static_assert(sizeof(mx4_smem_dm4<128u, 256u, 2u, 28u>) <= 75776u, "dm4cp_128_256 smem");
static_assert(sizeof(mx4_smem_dm4<64u, 256u, 2u, 28u>) <= 66560u, "dm4cp_64_256 smem");
static_assert(sizeof(mx4_smem_dm4<128u, 128u, 2u, 24u>) <= 43008u, "dm4cp_128_128 smem");
static_assert(sizeof(mx4_smem_dm4<64u, 128u, 2u, 24u>) <= 33792u, "dm4cp_64_128 smem");

// Runs W4A4 down_proj MMA directly from raw packed SMEM.
template <u32 BM, u32 BN, u32 MI, u32 W_STRIDE>
static __device__ __forceinline__ void mx4_dm4cp_comp(
    const u32 a_q[BM][16], const u32 w_raw[BN][W_STRIDE], const u32 a_s[BM],
    u32 kt_slab, u32 rem_pack, u32 wm, u32 wn, u32 lane, u32 m_mask, u32 nb64,
    float acc[MI][4][4]) {
    u32 g = lane >> 2u, t = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t & 1u) << 3u), m_base = (wm * MI) << 4u, wn_base = wn << 5u;
    u32 rem0 = rem_pack & 15u, rb16 = rem_pack >> 16u;
    u32 sa[MI], any_sa = 0u;
#pragma unroll
    for (u32 mi = 0u; mi < MI; mi++) {
        sa[mi] = ((m_mask >> mi) & 1u) ? a_s[m_base + (mi << 4u) + sa_off] : 0u;
        any_sa |= sa[mi];
    }
    if (!__any_sync(0xFFFFFFFFu, any_sa != 0u)) return;
    u32 wr_s = wn_base + (t << 3u) + g;
    u32 bo_s = (rem0 + wr_s * rb16 + kt_slab) & 15u;
    const u8* w8 = reinterpret_cast<const u8*>(w_raw[wr_s]);
    u32 sw = u32(w8[bo_s]) | (u32(w8[bo_s + 17u]) << 8u);
    if (nb64 > 1u) sw |= (u32(w8[bo_s + 34u]) << 16u) | (u32(w8[bo_s + 51u]) << 24u);
    else sw |= 0x7F7F0000u;
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        if (p >= nb64) break;
        u32 any_p = (p == 0u) ? (any_sa & 0xFFFFu) : (any_sa >> 16u);
        if (!__any_sync(0xFFFFFFFFu, any_p != 0u)) continue;
        u32 b_off = p * 34u, ac = (p << 1u) | half_c;
        u32 bw[4][2];
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 wr = wn_base + (ni << 3u) + g;
            u32 bo = ((rem0 + wr * rb16 + kt_slab) & 15u) + b_off;
            bw[ni][0] = mx4_ld_u32(w_raw[wr], bo + 1u + (t << 2u));
            bw[ni][1] = mx4_ld_u32(w_raw[wr], bo + 18u + (t << 2u));
        }
        u16 bid = u16(p << 1u);
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) {
            if ((m_mask >> mi) & 1u) {
                u32 sp = (p == 0u) ? (sa[mi] & 0xFFFFu) : (sa[mi] >> 16u);
                if (__any_sync(0xFFFFFFFFu, sp != 0u)) {
                    u32 af[4], r0 = m_base + (mi << 4u) + a_ld_r;
                    mma::ldmatrix_x4(af, &a_q[r0][mx4_swiz16(r0, ac)]);
                    mma::mma_mxf4_k64(acc[mi][0], af, bw[0], sa[mi], sw, bid, 0u, bid, 0u);
                    mma::mma_mxf4_k64(acc[mi][1], af, bw[1], sa[mi], sw, bid, 0u, bid, 1u);
                    mma::mma_mxf4_k64(acc[mi][2], af, bw[2], sa[mi], sw, bid, 0u, bid, 2u);
                    mma::mma_mxf4_k64(acc[mi][3], af, bw[3], sa[mi], sw, bid, 0u, bid, 3u);
                }
            }
        }
    }
}

// Runs W4A4 m16n8k64 down_proj MMA over one BK=128 stage.
template <u32 BM, u32 BN, u32 MI>
static __device__ __forceinline__ void mx4_dm4_comp(
    const u32 a_q[BM][16], const u32 w_q[BN][16],
    const u32 a_s[BM], const u32 w_s[BN],
    u32 wm, u32 wn, u32 lane, u32 m_mask, u32 nb64, float acc[MI][4][4]) {
    u32 g = lane >> 2u, t = lane & 3u, a_ld_r = lane & 15u, half_c = lane >> 4u;
    u32 sa_off = g + ((t & 1u) << 3u), m_base = (wm * MI) << 4u, wn_base = wn << 5u;
    u32 sa[MI];
#pragma unroll
    for (u32 mi = 0u; mi < MI; mi++) {
        sa[mi] = ((m_mask >> mi) & 1u) ? a_s[m_base + (mi << 4u) + sa_off] : 0u;
    }
    u32 sw = w_s[wn_base + (t << 3u) + g];
    u32 wr_d = ((lane >> 4u) << 3u) + (lane & 7u), wc_h = (lane >> 3u) & 1u;
    u32 rw0 = wn_base + wr_d, rw1 = rw0 + 16u;
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        if (p >= nb64) break;
        u32 b0[4], b1[4], ac = (p << 1u) | half_c, wc = (p << 1u) | wc_h;
        mma::ldmatrix_x4(b0, &w_q[rw0][mx4_swiz16(rw0, wc)]);
        mma::ldmatrix_x4(b1, &w_q[rw1][mx4_swiz16(rw1, wc)]);
        u32 bl0[2] = {b0[0], b0[1]}, bl1[2] = {b0[2], b0[3]};
        u32 bh0[2] = {b1[0], b1[1]}, bh1[2] = {b1[2], b1[3]};
        u16 bid = u16(p << 1u);
#pragma unroll
        for (u32 mi = 0u; mi < MI; mi++) {
            if ((m_mask >> mi) & 1u) {
                u32 sp = (p == 0u) ? (sa[mi] & 0xFFFFu) : (sa[mi] >> 16u);
                if (__any_sync(0xFFFFFFFFu, sp != 0u)) {
                    u32 af[4], r0 = m_base + (mi << 4u) + a_ld_r;
                    mma::ldmatrix_x4(af, &a_q[r0][mx4_swiz16(r0, ac)]);
                    mma::mma_mxf4_k64(acc[mi][0], af, bl0, sa[mi], sw, bid, 0u, bid, 0u);
                    mma::mma_mxf4_k64(acc[mi][1], af, bl1, sa[mi], sw, bid, 0u, bid, 1u);
                    mma::mma_mxf4_k64(acc[mi][2], af, bh0, sa[mi], sw, bid, 0u, bid, 2u);
                    mma::mma_mxf4_k64(acc[mi][3], af, bh1, sa[mi], sw, bid, 0u, bid, 3u);
                }
            }
        }
    }
}

struct Mx4Dm4Cfg {
    u32 n, k, stride, w_off, repeat, g_bf16, top_k, bias_mode;
    const void* bias;
};

// W4A4 grouped down_proj + gated mix reduction kernel body.
template <u32 BM, u32 BN, bool SORTED_X, bool PLANAR, bool OUT_F32, bool MLOOP = false>
static __device__ __forceinline__ void mx4_dm4_body(
    const u8* x_q, const u8* x_s, const u8* w0, const void* gates,
    const u32* offsets, const u32* perm, const u32* tile_meta, void* out_ptr, Mx4Dm4Cfg c) {
    u32 n = c.n, k = c.k, stride = c.stride, w_off = c.w_off, repeat = c.repeat;
    u32 g_bf16 = c.g_bf16, top_k = c.top_k, bias_mode = c.bias_mode;
    const void* bias = c.bias;
    if (repeat == 0u) {
        mx4_init_out<OUT_F32>(out_ptr, bias, bias_mode, k, n);
        return;
    }
    constexpr u32 MI = BM >> 5u, THR = (BN == 256u) ? 512u : 256u;
    constexpr u32 WN_SH = (BN == 256u) ? 3u : 2u, WN_MSK = (1u << WN_SH) - 1u;
    constexpr u32 W_STRIDE = PLANAR ? 16u : ((BN == 256u) ? 28u : 24u);
    constexpr u32 STAGES = PLANAR
        ? ((BM == 128u && BN == 256u) ? 3u : ((BM == 64u && BN == 128u) ? 3u : 2u))
        : 2u;
    u32 total_m = tile_meta[0];
    if (blockIdx.y >= total_m) return;
    u32 n_tiles = gridDim.x, linear = blockIdx.y * n_tiles + blockIdx.x;
    u32 gn_def = OUT_F32
        ? ((total_m <= 512u) ? 2u : 1u)
        : (PLANAR ? ((total_m <= 512u) ? 4u : 2u) : ((BN == 256u) ? 4u : 6u));
    u32 gn = min(n_tiles, (DS41_MX4_DMIX_GN > 0u) ? u32(DS41_MX4_DMIX_GN) : gn_def);
    u32 ng = linear / (gn * total_m), rem = linear - ng * (gn * total_m);
    u32 gn_size = min(n_tiles - ng * gn, gn);
    u32 m_tile = rem / gn_size, n_tile = ng * gn + (rem - m_tile * gn_size);
    u32 e = tile_meta[1u + 2u * m_tile], m_base = tile_meta[2u + 2u * m_tile];
    u32 start = offsets[e], e_tok = offsets[e + 1u] - start;
    if (m_base >= e_tok) return;
    u32 m_limit = MLOOP ? min(e_tok, m_base + DS41_MX4_DMR_CAP) : min(e_tok, m_base + BM);
    u32 n0 = n_tile << ((BN == 256u) ? 8u : 7u);
    extern __shared__ u32 sm_raw[];
    auto& sm = *reinterpret_cast<mx4_smem_dm4<BM, BN, STAGES, W_STRIDE>*>(sm_raw);
    u32 shift = (repeat > 0u && (repeat & (repeat - 1u)) == 0u)
        ? static_cast<u32>(__ffs(repeat) - 1) : 32u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = warp >> WN_SH, wn = warp & WN_MSK;
    u32 k_blks = k >> 5u, k64_tot = k >> 6u, n_iters = (k64_tot + 1u) >> 1u;
    u64 q_rb = u64(k) >> 1u, s_rb = u64(k_blks), rb = u64(k_blks) * 17ull;
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    const u8* wq_e = w0 + exp_off + u64(w_off + n0) * q_rb;
    const u8* ws_e = w0 + exp_off + u64(stride) * q_rb + u64(w_off + n0) * s_rb;
    const u8* wb0 = w0 + (u64(e) * stride + w_off + n0) * rb;
    u32 rem_pack = static_cast<u32>(reinterpret_cast<u64>(wb0) & 15ull)
        | (static_cast<u32>(rb & 15ull) << 16u);
    constexpr u32 A_ITERS = (BM * 4u + THR - 1u) / THR;
    for (u32 m0 = m_base, m_idx = 0u; m0 < m_limit; m0 += BM, m_idx++) {
        bool last_m = (m0 + BM >= m_limit);
        bool rev_k = MLOOP && ((m_idx & 1u) != 0u);
        if constexpr (!SORTED_X) {
            mx4_fill_rows<BM, false>(sm.rows, perm, start, m_limit, m0, repeat, shift);
        }
        u32 m_mask = mx4_pl_mmask<MI>(m0 + ((wm * MI) << 4u), m_limit);
        auto src_row = [&](u32 r) -> u32 {
            if constexpr (SORTED_X) return (m0 + r < m_limit) ? (start + m0 + r) : 0xFFFFFFFFu;
            else return sm.rows[r];
        };
        auto issue = [&](u32 st, u32 it) {
            u32 k_it = rev_k ? (n_iters - 1u - it) : it;
            u32 nb64 = min(2u, k64_tot - (k_it << 1u));
            u64 k_byte = u64(k_it) << 6u;
            auto cp_a = [&](u32 u, u32 sv_in) {
                u32 r = u >> 2u, c16 = u & 3u, sr = src_row(r);
                u32 s4 = __shfl_sync(0xFFFFFFFFu, sv_in, lane & ~3u);
                if (c16 == 0u) sm.a_s[st][r] = s4;
                u32 sc = (s4 >> (c16 << 3u)) & 0xFFu;
                bool a_ok = (sr != 0xFFFFFFFFu) && (c16 < (nb64 << 1u)) && (sc != 0u);
                const u8* src = a_ok ? (x_q + u64(sr) * q_rb + k_byte + (c16 << 4u)) : x_q;
                matmul::cp16(&sm.a_q[st][r][mx4_swiz16(r, c16)], src, a_ok);
            };
            if constexpr (PLANAR) {
                u32 sv[A_ITERS];
#pragma unroll
                for (u32 j = 0u; j < A_ITERS; j++) {
                    u32 u = tid + j * THR;
                    sv[j] = (u < BM * 4u && (u & 3u) == 0u)
                        ? mx4_w4_ld_as<0u>(x_s, src_row(u >> 2u), k_it, nb64, k_blks) : 0u;
                }
                u32 wr = tid >> 1u, kh = tid & 1u, c0 = kh << 1u, c1 = c0 | 1u;
                bool ok = kh < nb64;
                const u8* wq_r = wq_e + u64(wr) * q_rb;
                const u8* ws_r = ws_e + u64(wr) * s_rb;
                u64 bo = (u64(k_it) << 6u) + (u64(kh) << 5u);
                u64 wp = last_m ? mx4_evict_pol() : mx4_norm_pol();
                mx4_w4_cpw(&sm.w.w_q[st][wr][mx4_swiz16(wr, c0)], wq_r + bo, wq_e, ok, wp);
                mx4_w4_cpw(&sm.w.w_q[st][wr][mx4_swiz16(wr, c1)], wq_r + bo + 16u, wq_e, ok, wp);
                u16 wsv = ok ? __ldg(reinterpret_cast<const u16*>(ws_r + (k_it << 2u) + c0))
                             : u16(0x7F7Fu);
                reinterpret_cast<u16*>(&sm.w.w_s[st][wr])[kh] = wsv;
#pragma unroll
                for (u32 j = 0u; j < A_ITERS; j++) {
                    u32 u = tid + j * THR;
                    if (u < BM * 4u) cp_a(u, sv[j]);
                }
            } else {
                mx4_copy_w128<BN, THR, W_STRIDE>(wb0, rb, k_it << 2u, nb64, sm.w.w_raw[st], last_m);
#pragma unroll
                for (u32 j = 0u; j < A_ITERS; j++) {
                    u32 u = tid + j * THR;
                    if (u < BM * 4u) {
                        u32 sv = ((u & 3u) == 0u)
                            ? mx4_w4_ld_as<0u>(x_s, src_row(u >> 2u), k_it, nb64, k_blks) : 0u;
                        cp_a(u, sv);
                    }
                }
            }
            matmul::cp_commit();
        };
        float acc[MI][4][4] = {};
        mx4_w4_kloop<STAGES>(n_iters, issue, [&](u32 st, u32 it) {
            if (m_mask != 0u) {
                u32 k_it = rev_k ? (n_iters - 1u - it) : it;
                u32 nb64 = min(2u, k64_tot - (k_it << 1u));
                if constexpr (PLANAR) {
                    mx4_dm4_comp<BM, BN, MI>(sm.a_q[st], sm.w.w_q[st], sm.a_s[st], sm.w.w_s[st],
                                             wm, wn, lane, m_mask, nb64, acc);
                } else {
                    mx4_dm4cp_comp<BM, BN, MI, W_STRIDE>(
                        sm.a_q[st], sm.w.w_raw[st], sm.a_s[st], (k_it << 2u) & 15u, rem_pack,
                        wm, wn, lane, m_mask, nb64, acc);
                }
            }
        });
        prim::block_sync();
        mx4_dmr_load_ep_meta<BM>(sm.rows, sm.ep_g, perm, gates, start, m0, m_limit, top_k, g_bf16, tid);
        prim::block_sync();
        if constexpr (OUT_F32) {
            mx4_dmr_emit_ep_f32<BN, BM, MI>(sm.ep_f32, sm.rows, sm.ep_g, acc,
                static_cast<float*>(out_ptr), m0, n0, n, m_limit, m_mask, !last_m);
        } else {
            mx4_dmr_emit_ep<BN, BM, MI>(sm.ep_bf16, sm.rows, sm.ep_g, acc,
                static_cast<u16*>(out_ptr), m0, n0, n, m_limit, m_mask, !last_m);
        }
    }
}

#define DS41_MX4_GU4_DEF(NAME, BN, THR, MB)                                                        \
    extern "C" __global__ __launch_bounds__(THR, MB) void NAME(                                    \
        const u8* xq, const u8* xs, const u8* wg, const u8* wu, const u32* o, const u32* p,        \
        const u32* tm, void* oq, void* os, u32 n, u32 k, u32 s, u32 r, float lim) {                \
        mx4_gu4_body<u32(DS41_MX4_W4A4_BM), BN, (u32(DS41_MX4_W4A4_PLANAR) != 0u),                 \
                     (u32(DS41_MX4_W4A4_OUT4) != 0u), false,                                       \
                     (u32(DS41_MX4_W4A4_CP) != 0u), (u32(DS41_MX4_W4A4_ML) != 0u)>(                \
            xq, xs, wg, wu, o, p, tm, oq, os, n, k, s, 0u, r, lim, 0u);                            \
    }
#define DS41_MX4_R24_DEF(NAME, BN, THR, MB)                                                        \
    extern "C" __global__ __launch_bounds__(THR, MB) void NAME(                                    \
        const u8* xq, const u8* xs, const u8* w, const u32* o, const u32* p, const u32* tm,        \
        void* oq, void* os, u32 n, u32 k, u32 s, u32 wo, u32 r, float cap, u32 flags) {            \
        mx4_gu4_body<u32(DS41_MX4_W4A4_BM), BN, (u32(DS41_MX4_W4A4_PLANAR) != 0u),                 \
                     (u32(DS41_MX4_W4A4_OUT4) != 0u), true,                                        \
                     (u32(DS41_MX4_W4A4_CP) != 0u), (u32(DS41_MX4_W4A4_ML) != 0u)>(                \
            xq, xs, w, nullptr, o, p, tm, oq, os, n, k, s, wo, r, cap, flags);                     \
    }
#define DS41_MX4_R2W4_DEF(NAME, BM)                                                                \
    extern "C" __global__ __launch_bounds__(DS41_MX4_THR_WIDE, DS41_MX4_MIN_BLK_96) void NAME(     \
        const u8* xq, const u8* xs, const u8* w, const u32* o, const u32* p, const u32* tm,        \
        void* out, void* out_s, u32 n, u32 k, u32 s, u32 wo, u32 r, float cap, u32 flags) {        \
        extern __shared__ uint4 raw_sm[];                                                          \
        auto& sm = *reinterpret_cast<mx4_smem_wide<BM, 256u>*>(raw_sm);                            \
        mx4_r2q_wide<BM, true, (u32(DS41_MX4_W4A4_ML) != 0u)>(                                     \
            xq, xs, w, o, p, tm, out, out_s, n, k, s, wo, r, cap, flags, sm);                      \
    }
#define DS41_MX4_DM4_DEF(NAME, BN, THR, MB)                                                        \
    extern "C" __global__ __launch_bounds__(THR, MB) void NAME(                                    \
        const u8* xq, const u8* xs, const u8* w, const void* gates, const u32* o, const u32* p,    \
        const u32* tm, void* out, u32 n, u32 k, u32 s, u32 wo, u32 r, u32 gb, u32 tk,              \
        const void* bias, u32 bmode) {                                                             \
        mx4_dm4_body<u32(DS41_MX4_W4A4_BM), BN, (u32(DS41_MX4_W4A4_SQ) != 0u),                     \
                     (u32(DS41_MX4_W4A4_PLANAR) != 0u), (u32(DS41_MX4_W4A4_F32) != 0u),            \
                     (u32(DS41_MX4_W4A4_ML) != 0u)>(                                               \
            xq, xs, w, gates, o, p, tm, out, Mx4Dm4Cfg{n, k, s, wo, r, gb, tk, bmode, bias});      \
    }

#if DS41_MX4_W4A4_KIND == 0u
constexpr u32 DS41_MX4_W4A4_QBLK = 4u;
extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, DS41_MX4_W4A4_QBLK) void
ds41_mx4_quant4_bf16(const void* x, u32* out, u32 x_rows, u32 k) {
    mx4_quant_body<false, true>(x, out, x_rows, k);
}
extern "C" __global__ __launch_bounds__(DS41_MX4_THREADS, DS41_MX4_W4A4_QBLK) void
ds41_mx4_quant4_f32(const void* x, u32* out, u32 x_rows, u32 k) {
    mx4_quant_body<true, true>(x, out, x_rows, k);
}
#endif

#define DS41_W4_JOIN2(A, B) A##B
#define DS41_W4_JOIN(A, B) DS41_W4_JOIN2(A, B)
#define DS41_W4_CAT2(A, B) A##B
#define DS41_W4_CAT(A, B) DS41_W4_CAT2(A, B)
#if DS41_MX4_W4A4_PLANAR != 0u
#define DS41_W4_P(B) B##p
#else
#define DS41_W4_P(B) B
#endif
#if DS41_MX4_W4A4_CP != 0u && DS41_MX4_W4A4_PLANAR == 0u
#define DS41_W4_CP(B) DS41_W4_JOIN(DS41_W4_P(B), _cp)
#else
#define DS41_W4_CP(B) DS41_W4_P(B)
#endif
#if DS41_MX4_W4A4_ML != 0u
#define DS41_W4_ML(B) DS41_W4_JOIN(B, _ml)
#else
#define DS41_W4_ML(B) B
#endif

#if DS41_MX4_W4A4_KIND == 1u || DS41_MX4_W4A4_KIND == 3u
#define DS41_W4_GU_THR(BN) (((DS41_MX4_W4A4_BM) >> 5u) * ((BN) >> 5u) * 32u)
#define DS41_W4_GU_MB(BN)                                                                          \
    ((((DS41_MX4_W4A4_BM) == 64u && !((DS41_MX4_W4A4_CP) != 0u && (BN) == 128u)) || (BN) == 64u)   \
         ? 2                                                                                       \
         : 1)
#if DS41_MX4_W4A4_OUT4 != 0u
#define DS41_W4_SFX _q4
#else
#define DS41_W4_SFX _q8
#endif
#define DS41_W4_UP(B) DS41_W4_CAT(DS41_W4_ML(DS41_W4_CP(B)), DS41_W4_SFX)
#if DS41_MX4_W4A4_KIND == 1u
DS41_MX4_GU4_DEF(DS41_W4_UP(ds41_mx4_gu4_bn96), 96u, DS41_W4_GU_THR(96u), DS41_W4_GU_MB(96u))
DS41_MX4_GU4_DEF(DS41_W4_UP(ds41_mx4_gu4_bn128), 128u, DS41_W4_GU_THR(128u), DS41_W4_GU_MB(128u))
DS41_MX4_GU4_DEF(DS41_W4_UP(ds41_mx4_gu4_bn64), 64u, DS41_W4_GU_THR(64u), DS41_W4_GU_MB(64u))
#else
DS41_MX4_R24_DEF(DS41_W4_UP(ds41_mx4_r24_bn256), 128u, DS41_W4_GU_THR(128u), DS41_W4_GU_MB(128u))
DS41_MX4_R24_DEF(DS41_W4_UP(ds41_mx4_r24_bn192), 96u, DS41_W4_GU_THR(96u), DS41_W4_GU_MB(96u))
DS41_MX4_R24_DEF(DS41_W4_UP(ds41_mx4_r24_bn128), 64u, DS41_W4_GU_THR(64u), DS41_W4_GU_MB(64u))
#endif
#endif

#if DS41_MX4_W4A4_KIND == 2u
#define DS41_W4_DM256_MB (((DS41_MX4_W4A4_BM) == 64u && (DS41_MX4_W4A4_PLANAR) != 0u) ? 2 : 1)
#if DS41_MX4_W4A4_SQ != 0u
#define DS41_W4_DM_SQ(B) DS41_W4_JOIN(DS41_W4_ML(DS41_W4_P(B)), _sq)
#else
#define DS41_W4_DM_SQ(B) DS41_W4_ML(DS41_W4_P(B))
#endif
#if DS41_MX4_W4A4_F32 != 0u
#define DS41_W4_DM_SFX _f32
#else
#define DS41_W4_DM_SFX _bf16
#endif
DS41_MX4_DM4_DEF(DS41_W4_CAT(DS41_W4_DM_SQ(ds41_mx4_dm4_256), DS41_W4_DM_SFX), 256u, 512u, DS41_W4_DM256_MB)
DS41_MX4_DM4_DEF(DS41_W4_CAT(DS41_W4_DM_SQ(ds41_mx4_dm4_128), DS41_W4_DM_SFX), 128u, 256u, 2)
#endif

#if DS41_MX4_W4A4_KIND == 4u
#if DS41_MX4_W4A4_BM == 64u
DS41_MX4_R2W4_DEF(DS41_W4_CAT(DS41_W4_ML(ds41_mx4_r2w256_m64), _q4), 64u)
#else
DS41_MX4_R2W4_DEF(DS41_W4_CAT(DS41_W4_ML(ds41_mx4_r2w256_m128), _q4), 128u)
#endif
#endif

#else
extern "C" __global__ void ds41_mx4_quant4_bf16(const void*, u32*, u32, u32) {}
extern "C" __global__ void ds41_mx4_quant4_f32(const void*, u32*, u32, u32) {}
#endif

#endif
