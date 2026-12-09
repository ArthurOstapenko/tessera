#pragma once
#if defined(TESSERA_CUDA)
using namespace tessera;

#if defined(DTR_FORCE_FP16)
#define DTR_MX8 0
#else
#define DTR_MX8 TESSERA_TRELLIS_NATIVE_MX8
#endif
#if DTR_MX8
constexpr u32 DTR_TILE = trellis::MX8_TILE;
#else
constexpr u32 DTR_TILE = 512u;
#endif
constexpr u32 DTR_STRIDE = 8u * DTR_TILE;

template <u32 NT, u32 W = 2048u>
union alignas(16) dtr_pre_smem {
    static constexpr bool HALF = (!DTR_MX8 && ((NT >= 8u && W > 2048u) || (NT == 16u && W == 2048u && __CUDA_ARCH__ >= 1200)));
    static constexpr bool W_DIR = (DTR_MX8 && W >= 2048u && NT >= 8u);
    static constexpr u32 BS = (HALF || W_DIR) ? 2u : ((NT <= 4u || (NT <= 8u && W <= 2048u) || (DTR_MX8 && NT == 16u && W <= 1024u)) ? 2u : 1u);
    static constexpr u32 WS = (HALF || (DTR_MX8 && !W_DIR)) ? 2u : ((W_DIR || (NT == 16u && W > 2048u)) ? 1u : 2u);
    static constexpr u32 BW = NT * (HALF ? (DTR_TILE / 2u) : DTR_TILE), WW = W_DIR ? 4u : (HALF ? (W / 2u) : W);
    static constexpr u32 K_BYTES = (BS * BW + WS * WW) * 4u;
    static constexpr u32 EP_STEP = (NT >= 8u && K_BYTES >= 64u * 132u * 4u) ? 8u : ((NT < 4u) ? NT : 4u);
    static constexpr u32 EP_STRIDE = (K_BYTES >= 32u * 132u * 4u) ? 132u : 128u;
    struct { u32 btab[BS][BW]; u32 wtiles[WS][WW]; } k;
    struct { float out[32][128]; u32 rot[4 * DTR_TILE]; } e;
    float ep[EP_STEP * 8u][EP_STRIDE];
};

template <u32 K, u32 S>
static __device__ __forceinline__ u32 dtr_wide_st(u32 hi, u32 lo) {
    if constexpr (K * S <= 32u) return trellis::word_at<16u>(hi, lo, K * S);
    else return (lo >> (48u - K * S)) & 0xFFFFu;
}

template <u32 K2, u32 NT>
static __device__ __forceinline__ void dtr_mma_wide_pipe(
    const u32* wtiles, const u32* xb, u32 j, const trellis::word_map& wm, float acc[NT][4]) {
    constexpr u32 K = K2 / 2u, TW = 4u * K2;
    u32 i0 = wm.i0, i1 = wm.i1, i2 = (i1 + 1u == TW) ? 0u : (i1 + 1u), sh = wm.sh;
    auto dec = [&](const u32* tw, u32 out[4]) {
        u32 a = tw[i0], b = tw[i1], c = tw[i2];
        u32 hi = trellis::shf_l(b, a, sh), lo = trellis::shf_l(c, b, sh);
        out[0] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 0u>(hi, lo), dtr_wide_st<K, 1u>(hi, lo));
        out[1] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 4u>(hi, lo), dtr_wide_st<K, 5u>(hi, lo));
        out[2] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 2u>(hi, lo), dtr_wide_st<K, 3u>(hi, lo));
        out[3] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 6u>(hi, lo), dtr_wide_st<K, 7u>(hi, lo));
    };
    u32 fa[4];
    dec(wtiles + j * TW, fa);
#pragma unroll
    for (u32 u = 0u; u < 4u; u++) {
        u32 fa_n[4], a_n = 0u, b_n = 0u, c_n = 0u, hi_n = 0u, lo_n = 0u;
        const u32* tw_n = wtiles + ((u + 1u) * 8u + j) * TW;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * 256u + u * 64u);
            u32 fb[2] = {b2.x, b2.y}; trellis::mma_m16n8k16(acc[ti], fa, fb);
            if (u < 3u) {
                constexpr u32 S0 = (NT == 16u) ? 1u : 0u, S1 = (NT == 16u) ? 4u : 2u;
                constexpr u32 S2 = (NT == 16u) ? 6u : 3u, S3 = (NT == 16u) ? 8u : 4u;
                constexpr u32 S4 = (NT == 16u) ? 10u : 5u, S5 = (NT == 16u) ? 12u : 6u;
                if (ti == S0) { a_n = tw_n[i0]; b_n = tw_n[i1]; c_n = tw_n[i2]; }
                if (ti == S1) { hi_n = trellis::shf_l(b_n, a_n, sh); lo_n = trellis::shf_l(c_n, b_n, sh); }
                if (ti == S2) fa_n[0] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 0u>(hi_n, lo_n), dtr_wide_st<K, 1u>(hi_n, lo_n));
                if (ti == S3) fa_n[2] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 2u>(hi_n, lo_n), dtr_wide_st<K, 3u>(hi_n, lo_n));
                if (ti == S4) fa_n[1] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 4u>(hi_n, lo_n), dtr_wide_st<K, 5u>(hi_n, lo_n));
                if (ti == S5) fa_n[3] = trellis::decode_mul1_f16_int_f16x2(dtr_wide_st<K, 6u>(hi_n, lo_n), dtr_wide_st<K, 7u>(hi_n, lo_n));
            }
        }
        if (u < 3u) { fa[0] = fa_n[0]; fa[1] = fa_n[1]; fa[2] = fa_n[2]; fa[3] = fa_n[3]; }
    }
}

#if !defined(PTR_PREFILL)
template <u32 NT, bool HALF = false>
static __device__ __forceinline__ void dtr_load_x(
    u32* dst_base, const u32* xpre, u32 c0, u32 half, u32 blk_total, u32 rblk, u32 active_ti, u32 tid) {
    if constexpr (NT < 8u) {
        u32 r0 = rblk * (8u * NT), rt = r0 >> 6u, ti0 = (r0 >> 3u) & 7u, n_v4 = active_ti * (DTR_TILE >> 2u);
        const u32* src = xpre + (u64(rt) * blk_total + c0) * DTR_STRIDE + ti0 * DTR_TILE;
        for (u32 i = tid; i < n_v4; i += 256u) matmul::cp16(dst_base + (i << 2u), src + (i << 2u), true);
        return;
    }
    constexpr u32 SUBS = NT / 8u;
    if (active_ti == NT) {
#pragma unroll
        for (u32 s = 0u; s < SUBS; s++) {
            u32 rt = rblk * SUBS + s;
            if constexpr (HALF) {
                const u32* src = xpre + (u64(rt) * blk_total + c0) * DTR_STRIDE + half * 256u;
                u32* dst = dst_base + s * 2048u;
#pragma unroll
                for (u32 c = 0u; c < 2u; c++) { u32 i = c * 256u + tid, ti = i >> 6u, off = (i & 63u) << 2u; matmul::cp16(dst + ti * 256u + off, src + ti * 512u + off, true); }
            } else {
                const u32* src = xpre + (u64(rt) * blk_total + c0) * DTR_STRIDE;
                u32* dst = dst_base + s * DTR_STRIDE;
                constexpr u32 NV4 = 8u * (DTR_TILE >> 2u);
#pragma unroll
                for (u32 c = 0u; c < (NV4 + 255u) / 256u; c++) { u32 i = c * 256u + tid; if (i < NV4) matmul::cp16(dst + (i << 2u), src + (i << 2u), true); }
            }
        }
        return;
    }
#pragma unroll
    for (u32 s = 0u; s < SUBS; s++) {
        u32 want = (active_ti > s * 8u) ? min(active_ti - s * 8u, 8u) : 0u;
        if (want == 0u) continue;
        u32 rt = rblk * SUBS + s;
        if constexpr (HALF) {
            const u32* src = xpre + (u64(rt) * blk_total + c0) * DTR_STRIDE + half * 256u;
            u32* dst = dst_base + s * 2048u;
            for (u32 i = tid; i < want * 64u; i += 256u) { u32 ti = i >> 6u, off = (i & 63u) << 2u; matmul::cp16(dst + ti * 256u + off, src + ti * 512u + off, true); }
        } else {
            const u32* src = xpre + (u64(rt) * blk_total + c0) * DTR_STRIDE;
            u32* dst = dst_base + s * DTR_STRIDE;
            for (u32 i = tid; i < want * (DTR_TILE >> 2u); i += 256u) matmul::cp16(dst + (i << 2u), src + (i << 2u), true);
        }
    }
}
#endif
#endif
