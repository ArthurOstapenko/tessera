// Shared INT4 MXFP8 and WHT helpers for MLA.
#ifndef TESSERA_MLA_I4_CUH
#define TESSERA_MLA_I4_CUH

template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_prefetch_fp8(
    const u8* kv, const u8* kv_host, const void* stage_kv, const u32* pt,
    u32 slot, u32 j, u32 ctx, u32 sh, u32 l16, uint4 p[3]) {
    if (j != 0xFFFFFFFFu) {
        bool is_host = false;
        const u8* r = kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j, ctx, sh, u64(K_DIM), is_host);
        p[0] = *reinterpret_cast<const uint4*>(r + u64(l16) * 16ull);
        p[1] = *reinterpret_cast<const uint4*>(r + u64(l16 + 16u) * 16ull);
        if constexpr (K_DIM > 512u) if (l16 < 4u) p[2] = *reinterpret_cast<const uint4*>(r + u64(l16 + 32u) * 16ull);
    } else {
        p[0] = p[1] = p[2] = make_uint4(0u, 0u, 0u, 0u);
    }
}

struct mla_i4_pref {
    uint4 p0, p1;
    u16 scale;
};

template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_prefetch_i4_row(
    const u8* kv, const u8* kv_host, const void* stage_kv, const u32* pt,
    u32 slot, u32 j, u32 ctx, u32 sh, u32 l16, mla_i4_pref& s) {
    if (j != 0xFFFFFFFFu) {
        constexpr u64 ROW_BYTES = (K_DIM == 512u) ? 288ull : 416ull;
        bool is_host = false;
        const u8* r = kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j, ctx, sh, ROW_BYTES, is_host);
        s.p0 = __ldg(reinterpret_cast<const uint4*>(r + u64(l16) * 16ull));
        s.scale = __ldg(reinterpret_cast<const u16*>(r + 256ull + u64(l16) * 2ull));
        if constexpr (K_DIM > 512u) if (l16 < 8u) s.p1 = __ldg(reinterpret_cast<const uint4*>(r + 288ull + u64(l16) * 16ull));
    } else {
        s.p0 = s.p1 = make_uint4(0u, 0u, 0u, 0u);
        s.scale = 0u;
    }
}

struct mla_pref_state {
    uint4 p[3];
    u16 scale;
};

template <u32 KV_FMT, u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_prefetch_row(
    const u8* kv, const u8* kv_host, const void* stage_kv, const u32* pt,
    u32 slot, u32 j, u32 ctx, u32 sh, u32 l16, mla_pref_state& s) {
    if constexpr (KV_FMT == 0u) {
        mla_prefetch_fp8<K_DIM>(kv, kv_host, stage_kv, pt, slot, j, ctx, sh, l16, s.p);
    } else {
        mla_i4_pref pf;
        mla_prefetch_i4_row<K_DIM>(kv, kv_host, stage_kv, pt, slot, j, ctx, sh, l16, pf);
        s.p[0] = pf.p0; s.p[1] = pf.p1; s.scale = pf.scale;
    }
}

template <u32 K_DIM = 576u, bool SPLIT_ROPE = false>
static __device__ __forceinline__ void mla64_i4_raw_issue(
    const mla_args& a, const void* stage_kv, u32 slot, u32 j, u32 l32, u8* raw,
    u16* kv_row = nullptr, u32 r7 = 0u) {
    constexpr u32 ROW_BYTES = (K_DIM == 512u) ? 288u : 416u;
    constexpr u32 CHUNKS = ROW_BYTES >> 4u;
    bool h = false;
    const u8* r = (j != 0xFFFFFFFFu)
        ? kv_row_ptr(a.kv, a.kv_host, stage_kv, a.page_table, slot, j, a.context, a.page_shift, u64(ROW_BYTES), h)
        : static_cast<const u8*>(a.kv);
    if (l32 >= CHUNKS) return;
    u32 off = l32 << 4u;
    void* dst;
    if constexpr (SPLIT_ROPE && K_DIM > 512u) {
        dst = (l32 < 18u)
            ? static_cast<void*>(raw + off)
            : static_cast<void*>(reinterpret_cast<u8*>(kv_row) + (((64u + (l32 - 18u)) ^ r7) << 4u));
    } else {
        (void)kv_row; (void)r7;
        dst = raw + off;
    }
    if (h) *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(r + off));
    else attn_cp_async16(dst, r + off, (j != 0xFFFFFFFFu) ? 16u : 0u);
}

template <u32 K_DIM = 576u, bool SPLIT_ROPE = false>
static __device__ __forceinline__ void mla64_i4_raw_cvt(u32 raw_sm, u32 l32, u32 r7, u32 d_sm) {
    u16 sc_h;
    u32 w0, w1;
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(sc_h) : "r"(raw_sm + 256u + (l32 & ~1u)));
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(raw_sm + (l32 << 3u)));
    float sc = attn_f16_to_f32(sc_h), bias = -136.0f * sc;
    u32 sw = ((l32 >> 2u) ^ l32) & 1u;
    u32 ca = (l32 << 1u) | sw, cb = ca ^ 1u;
    uint4 pa = attn_unpack_int4_u4(sw ? w1 : w0, sc, bias);
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
                 :: "r"(d_sm + ((ca ^ r7) << 4u)), "r"(pa.x), "r"(pa.y), "r"(pa.z), "r"(pa.w) : "memory");
    uint4 pb = attn_unpack_int4_u4(sw ? w0 : w1, sc, bias);
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
                 :: "r"(d_sm + ((cb ^ r7) << 4u)), "r"(pb.x), "r"(pb.y), "r"(pb.z), "r"(pb.w) : "memory");
    if constexpr (K_DIM > 512u && !SPLIT_ROPE) if (l32 < 8u) {
        u32 r0, r1, r2, r3;
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(raw_sm + 288u + (l32 << 4u)));
        u32 ar = d_sm + (((64u + l32) ^ r7) << 4u);
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(ar), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    }
}

template <u32 K_DIM = 576u>
static __device__ __forceinline__ u64 mla_resolve_i4_ptr(
    const mla_args& a, const void* stage_kv, u32 slot, u32 j) {
    constexpr u64 ROW_BYTES = (K_DIM == 512u) ? 288ull : 416ull;
    if (j == 0xFFFFFFFFu) return reinterpret_cast<u64>(a.kv) | 2ull;
    bool is_host = false;
    const u8* r = kv_row_ptr(
        a.kv, a.kv_host, stage_kv, a.page_table, slot, j, a.context, a.page_shift, ROW_BYTES, is_host);
    return reinterpret_cast<u64>(r) | u64(is_host);
}

template <bool DEV_ONLY = false>
static __device__ __forceinline__ void mla_i4_issue_ptr_nope(u64 raw_p, u32 l32, u8* raw) {
    if (l32 >= 18u) return;
    u32 off = l32 << 4u;
    const u8* src = reinterpret_cast<const u8*>(raw_p & ~3ull) + off;
    void* dst = raw + off;
    if (!DEV_ONLY && (raw_p & 1ull) != 0ull) {
        *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
    } else {
        attn_cp_async16(dst, src, ((raw_p & 2ull) == 0ull) ? 16u : 0u);
    }
}

template <bool DEV_ONLY = false>
static __device__ __forceinline__ void mla_i4_issue_ptr_rope(u64 raw_p, u32 l32, u32 r7, u16* rope_row) {
    if (l32 >= 8u) return;
    const u8* src = reinterpret_cast<const u8*>(raw_p & ~3ull) + 288u + (l32 << 4u);
    void* dst = reinterpret_cast<u8*>(rope_row) + ((l32 ^ r7) << 4u);
    if (!DEV_ONLY && (raw_p & 1ull) != 0ull) {
        *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
    } else {
        attn_cp_async16(dst, src, ((raw_p & 2ull) == 0ull) ? 16u : 0u);
    }
}

template <u32 KV_STRIDE = 512u>
static __device__ __forceinline__ void mla_i4_cvt_row(u32 raw_sm, u32 l32, u32 r7, u32 d_sm) {
    u16 sc_h;
    u32 w0, w1;
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(sc_h) : "r"(raw_sm + 256u + (l32 & ~1u)));
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(raw_sm + (l32 << 3u)));
    float sc = attn_f16_to_f32(sc_h), bias = -136.0f * sc;
    u32 sw = ((l32 >> 2u) ^ l32) & 1u;
    u32 ca = (l32 << 1u) | sw, cb = ca ^ 1u;
    uint4 pa = attn_unpack_int4_u4(sw ? w1 : w0, sc, bias);
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
                 :: "r"(d_sm + ((ca ^ r7) << 4u)), "r"(pa.x), "r"(pa.y), "r"(pa.z), "r"(pa.w) : "memory");
    uint4 pb = attn_unpack_int4_u4(sw ? w0 : w1, sc, bias);
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
                 :: "r"(d_sm + ((cb ^ r7) << 4u)), "r"(pb.x), "r"(pb.y), "r"(pb.z), "r"(pb.w) : "memory");
}

// Pipelined BF16 PV on power-of-2 512-wide NoPE SMEM.
template <u32 NT>
static __device__ __forceinline__ void mla_pv_nope_i4(
    const u16 (*kv)[512], const u32 ap[4], u32 d_base, u32 vrow, u32 vcol, float o[NT][4]) {
    u32 d8 = d_base >> 3u, r7 = vrow & 7u, d8_lo = d8 & 7u;
    u32 base = u32(__cvta_generic_to_shared(&kv[vrow][(d8 & ~7u) << 3u]));
    u32 bv[4], bvn[4];
    auto load_v = [&](u32 dst[4], u32 nt) {
        attn_ldm_x4_ts(dst, base + (((d8_lo + nt + vcol) ^ r7) << 4u));
    };
    load_v(bv, 0u);
#pragma unroll
    for (u32 nt = 0u; nt < NT; nt += 2u) {
        if (nt + 2u < NT) load_v(bvn, nt + 2u);
        u32 b0[2] = {bv[0], bv[1]}, b1[2] = {bv[2], bv[3]};
        attn_mma<true>(o[nt], ap, b0);
        attn_mma<true>(o[nt + 1u], ap, b1);
        if (nt + 2u < NT) { bv[0] = bvn[0]; bv[1] = bvn[1]; bv[2] = bvn[2]; bv[3] = bvn[3]; }
    }
}

// Pipelined BF16 QK over 512-wide NoPE and 64-wide RoPE SMEM.
#if defined(MLA_ROT_Q)
constexpr bool MLA_QK_PIPE_DEF = true;
#else
constexpr bool MLA_QK_PIPE_DEF = false;
#endif
template <u32 K_DIM = 576u, bool PIPE_LDM = (MLA_QK_PIPE_DEF || K_DIM == 512u)>
static __device__ __forceinline__ void mla_qk_nope_rope(
    const u32 (*q_reg)[4], u32 nope_base, u32 rope_base, u32 wl, u32 krow, u32 kcol8,
    float s0[4], float s1[4]) {
    u32 r7 = krow & 7u;
#if defined(MLA_ROT_Q)
    u32 nb = nope_base + (wl << 8u), r7c = r7 ^ kcol8;
#else
    constexpr u32 K_STEPS = K_DIM >> 6u;
    u32 q0 = wl * (K_STEPS << 1u) + kcol8;
#endif
    auto nope_addr = [&](u32 idx) -> u32 {
#if defined(MLA_ROT_Q)
        return nb + ((idx ^ r7c) << 4u);
#else
        return nope_base + (((q0 + idx) ^ r7) << 4u);
#endif
    };
    auto rope_at = [&](u32 idx) -> u32 {
        return rope_base + (((idx + kcol8) ^ r7) << 4u);
    };
    auto step_mma = [&](const u32 cur[4], const u32 q[4]) {
        u32 a0[2] = {cur[0], cur[2]}, a1[2] = {cur[1], cur[3]};
        attn_mma<true>(s0, q, a0);
        attn_mma<true>(s1, q, a1);
    };
    auto load_hi = [&](u32 dst[4], u32 k, u32 a) {
#if !defined(MLA_ROT_Q)
        if constexpr (K_DIM > 512u) {
            if (k > 0u && wl == 3u) { attn_ldm_x4_s<0u>(dst, rope_at((k - 1u) << 1u)); return; }
        }
#endif
        (void)k;
        attn_ldm_x4_s<128u>(dst, a);
    };
    auto load_r8 = [&](u32 dst[4]) {
#if defined(MLA_ROT_Q)
        attn_ldm_x4_s<0u>(dst, rope_base + (((wl << 1u) ^ r7c) << 4u));
#else
        if (wl == 3u) attn_ldm_x4_s<0u>(dst, rope_at(6u));
        else attn_ldm_x4_s<0u>(dst, nope_addr(16u));
#endif
    };
    if constexpr (!PIPE_LDM) {
        u32 bk[4];
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            u32 a = nope_addr(k << 1u);
            attn_ldm_x4_s<0u>(bk, a);
            step_mma(bk, q_reg[k]);
            load_hi(bk, k, a);
            step_mma(bk, q_reg[k + 4u]);
            if constexpr (K_DIM > 512u) if (k == 0u) { load_r8(bk); step_mma(bk, q_reg[8]); }
        }
        return;
    }
    u32 bk[4], bkn[4];
    attn_ldm_x4_s<0u>(bk, nope_addr(0u));
#pragma unroll
    for (u32 k = 0u; k < 4u; k++) {
        load_hi(bkn, k, nope_addr(k << 1u));
        step_mma(bk, q_reg[k]);
        if constexpr (K_DIM > 512u) if (k == 0u) {
            load_r8(bk);
            step_mma(bkn, q_reg[4]);
            attn_ldm_x4_s<0u>(bkn, nope_addr(2u));
            step_mma(bk, q_reg[8]);
            bk[0] = bkn[0]; bk[1] = bkn[1]; bk[2] = bkn[2]; bk[3] = bkn[3];
            continue;
        }
        if (k + 1u < 4u) attn_ldm_x4_s<0u>(bk, nope_addr((k + 1u) << 1u));
        step_mma(bkn, q_reg[k + 4u]);
    }
}

template <u32 K_DIM = 576u, bool SPLIT_ROPE = false>
static __device__ __forceinline__ void mla_i4_issue_tile(
    const mla_args& a, const void* stage_kv, u32 slot, const u32* tile_ids, u32 p0, u32 p_end,
    u32 vmask, u32 tk, u32 l32, u8* raw, u16 (*kv)[16][576] = nullptr) {
    constexpr u32 RAW_BYTES = (K_DIM == 512u || SPLIT_ROPE) ? 288u : 416u;
    u32 r7 = tk & 7u;
    if ((vmask & 0xFFFFu) != 0u) {
        u32 j0 = mla_tile_id(a.from_list, tile_ids, tk, p0 + tk, p_end);
        mla64_i4_raw_issue<K_DIM, SPLIT_ROPE>(
            a, stage_kv, slot, j0, l32, raw + tk * RAW_BYTES, SPLIT_ROPE ? kv[0][tk] : nullptr, r7);
    }
    if ((vmask >> 16u) != 0u) {
        u32 j1 = mla_tile_id(a.from_list, tile_ids, 16u + tk, p0 + 16u + tk, p_end);
        mla64_i4_raw_issue<K_DIM, SPLIT_ROPE>(
            a, stage_kv, slot, j1, l32, raw + (16u + tk) * RAW_BYTES,
            SPLIT_ROPE ? kv[1][tk] : nullptr, r7);
    }
    attn_cp_commit();
}

template <u32 K_DIM = 576u, bool SPLIT_ROPE = false>
static __device__ __forceinline__ void mla_i4_cvt_tile(
    u8* raw, bool do_lo, bool do_hi, u32 tk, u32 l32, u16 (*kv)[16][576]) {
    constexpr u32 RAW_BYTES = (K_DIM == 512u || SPLIT_ROPE) ? 288u : 416u;
    u32 raw_sm = u32(__cvta_generic_to_shared(raw + tk * RAW_BYTES));
    u32 d_sm = u32(__cvta_generic_to_shared(&kv[0][tk][0]));
    u32 hi_begin = do_lo ? 0u : 1u, hi_end = do_hi ? 2u : 1u;
#pragma unroll 1
    for (u32 hi = hi_begin; hi < hi_end; hi++) {
        mla64_i4_raw_cvt<K_DIM, SPLIT_ROPE>(
            raw_sm + hi * (16u * RAW_BYTES), l32, tk & 7u, d_sm + hi * u32(sizeof(kv[0])));
    }
}

template <u32 ROW_OFF = 1024u>
static __device__ __forceinline__ void mla_sts_f2(u32 addr, float a, float b, float c, float d) {
    if constexpr (ROW_OFF == 1024u) {
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n"
                     "st.shared.v2.f32 [%0+1024], {%3, %4};\n"
                     :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
    } else {
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n"
                     "st.shared.v2.f32 [%0+512], {%3, %4};\n"
                     :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
    }
}

static __device__ __forceinline__ float2 mla_lds_f2(u32 addr) {
    float2 r;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(r.x), "=f"(r.y) : "r"(addr));
    return r;
}

template <bool USE_BF16, u32 OFF>
static __device__ __forceinline__ void mla_qk_mma4(
    u32 addr, const u32 q[4], float s0[4], float s1[4]) {
    u32 bk[4];
    attn_ldm_x4_s<OFF>(bk, addr);
    u32 a0[2] = {bk[0], bk[2]}, a1[2] = {bk[1], bk[3]};
    attn_mma<USE_BF16>(s0, q, a0);
    attn_mma<USE_BF16>(s1, q, a1);
}

struct mla_probs {
    float4 p;
    float tmax, nm;
};

template <bool FULL_FAST, typename SM>
static __device__ __forceinline__ mla_probs mla_softmax_core(
    SM& sm, u32 red_base, u32 vmask, float scale2, u32 tid) {
    u32 sh = tid >> 3u, sc_pair = tid & 7u, shg = sh >> 4u, shl = sh & 15u, c0 = sc_pair << 1u;
    u32 ra0 = red_base + (shg << 13u) + (shl << 7u) + ((c0 ^ mla_red_swz(shl)) << 2u);
    float2 sum0 = mla_lds_f2(ra0), sum1 = mla_lds_f2(ra0 ^ 64u);
#pragma unroll
    for (u32 w = 1u; w < 4u; w++) {
        float2 t0 = mla_lds_f2(ra0 + (w << 11u));
        float2 t1 = mla_lds_f2((ra0 ^ 64u) + (w << 11u));
        sum0.x += t0.x; sum0.y += t0.y;
        sum1.x += t1.x; sum1.y += t1.y;
    }
    float v0, v1, v2, v3;
    if (FULL_FAST && vmask == 0xFFFFFFFFu) {
        v0 = sum0.x * scale2; v1 = sum0.y * scale2; v2 = sum1.x * scale2; v3 = sum1.y * scale2;
    } else {
        v0 = ((vmask >> c0) & 1u) ? sum0.x * scale2 : attn_neg_inf();
        v1 = ((vmask >> (c0 + 1u)) & 1u) ? sum0.y * scale2 : attn_neg_inf();
        v2 = ((vmask >> (c0 + 16u)) & 1u) ? sum1.x * scale2 : attn_neg_inf();
        v3 = ((vmask >> (c0 + 17u)) & 1u) ? sum1.y * scale2 : attn_neg_inf();
    }
    float tmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
#pragma unroll
    for (u32 off = 4u; off > 0u; off >>= 1u) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off, 8));
    float om = sm.m[sh], ol = sm.l[sh], nm = fmaxf(om, tmax);
    float cv = (ol > 0.0f) ? ((nm > om) ? attn_exp2(om - nm) : 1.0f) : 0.0f;
    float pv0, pv1, pv2, pv3;
    if (FULL_FAST && vmask == 0xFFFFFFFFu) {
        pv0 = attn_exp2(v0 - nm); pv1 = attn_exp2(v1 - nm); pv2 = attn_exp2(v2 - nm); pv3 = attn_exp2(v3 - nm);
    } else {
        pv0 = ((vmask >> c0) & 1u) ? attn_exp2(v0 - nm) : 0.0f;
        pv1 = ((vmask >> (c0 + 1u)) & 1u) ? attn_exp2(v1 - nm) : 0.0f;
        pv2 = ((vmask >> (c0 + 16u)) & 1u) ? attn_exp2(v2 - nm) : 0.0f;
        pv3 = ((vmask >> (c0 + 17u)) & 1u) ? attn_exp2(v3 - nm) : 0.0f;
    }
    float ps = (pv0 + pv2) + (pv1 + pv3);
#pragma unroll
    for (u32 off = 1u; off <= 4u; off <<= 1u) ps += __shfl_xor_sync(0xFFFFFFFFu, ps, off, 8);
    if (sc_pair == 0u) { sm.m[sh] = nm; sm.l[sh] = ol * cv + ps; sm.corr[sh] = cv; }
    return {make_float4(pv0, pv1, pv2, pv3), tmax, nm};
}

#if defined(MLA_ROT_OUT)
static __device__ __forceinline__ void mla64_wht_store_o(
    const mla_args& a, const float o[16][4], const float* l_ptr,
    u32 row, u32 h0, u32 wl, u32 g, u32 t) {
#pragma unroll
    for (u32 hi = 0u; hi < 2u; hi++) {
        u32 head = g + (hi << 3u);
        float sc = (h0 + head < a.heads && l_ptr[head] > 0.0f) ? (1.0f / l_ptr[head]) : 0.0f;
        float lo[8][2], hi_v[8][2];
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) {
            lo[nt][0] = o[nt][hi * 2u]; lo[nt][1] = o[nt][hi * 2u + 1u];
            hi_v[nt][0] = o[nt + 8u][hi * 2u]; hi_v[nt][1] = o[nt + 8u][hi * 2u + 1u];
        }
        mma::wht64_o2(lo, t, sc);
        mma::wht64_o2(hi_v, t, sc);
        if (h0 + head < a.heads) {
            mma::y_t* pg = a.part + u64(row * a.heads + h0 + head) * 512ull + (wl << 7u);
#pragma unroll
            for (u32 nt = 0u; nt < 8u; nt++) {
                mma::store_y2(pg + nt * 8u + (t << 1u), lo[nt][0] + hi_v[nt][0], lo[nt][1] + hi_v[nt][1]);
                mma::store_y2(pg + (nt + 8u) * 8u + (t << 1u), lo[nt][0] - hi_v[nt][0], lo[nt][1] - hi_v[nt][1]);
            }
        }
    }
}
#endif

#if defined(MLA64_I4_PIPE) && !defined(MLA64_MULTI_ROW)
struct alignas(16) mla64_i4_smem {
    u16 kv_nope[3][16][512];
    u16 kv_rope[2][16][64];
    float red[4][4][16][32];
    u8 raw[32][288];
    float m[64], l[64], corr[64];
    u64 row_ptrs[2][128];
    u32 valid_masks[2][4];
    const u32* st_ids;
    const void* st_kv;
    u32 stop, from, to, row, slot, h0, p_begin, n_tiles;
};
static_assert(sizeof(mla64_i4_smem) == 98128u, "mla64_i4_smem size mismatch");

template <u32 K_DIM>
static __device__ __forceinline__ void mla64_i4_qk(
    const u32 (*q_reg)[4], const mla64_i4_smem& sm, u32 b_slot, u32 rope_half, u32 c_off,
    u32 hg, u32 wl, u32 krow, u32 kcol8, u32 g, u32 t) {
    u32 sm_base = u32(__cvta_generic_to_shared(&sm));
    u32 nope_base = sm_base + (b_slot << 14u) + (krow << 10u);
    u32 rope_base = sm_base + 49152u + (rope_half << 11u) + (krow << 7u);
    float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
    mla_qk_nope_rope<K_DIM>(q_reg, nope_base, rope_base, wl, krow, kcol8, s0, s1);
    u32 a0 = sm_base + 53248u + (((hg << 2u) + wl) << 11u) +
             (g << 7u) + (((t << 1u) ^ mla_red_swz(g)) << 2u);
    if (c_off != 0u) a0 ^= 64u;
    mla_sts_f2<1024u>(a0, s0[0], s0[1], s0[2], s0[3]);
    mla_sts_f2<1024u>(a0 ^ 32u, s1[0], s1[1], s1[2], s1[3]);
}

static __device__ __forceinline__ void mla64_i4_softmax(
    mla64_i4_smem& sm, u32 vmask, float scale2, u32 tid) {
    u32 sh = tid >> 3u, sc_pair = tid & 7u, shg = sh >> 4u, shl = sh & 15u;
    u32 red_base = u32(__cvta_generic_to_shared(&sm)) + 53248u;
    mla_probs pr = mla_softmax_core<true>(sm, red_base, vmask, scale2, tid);
    u32 col_lo = ((shl & 3u) << 3u) | (sc_pair ^ (shl & 4u));
    u32* p_dst = reinterpret_cast<u32*>(&sm.red[shg][0][shl][0]);
    p_dst[col_lo] = attn_pack2<true>(pr.p.x, pr.p.y);
    p_dst[col_lo ^ 16u] = attn_pack2<true>(pr.p.z, pr.p.w);
}

static __device__ __forceinline__ void mla64_i4_load_ap(
    const mla64_i4_smem& sm, u32 hg, u32 g, u32 t, u32 hi_xor, u32 ap[4]) {
    u32 col = (((g & 3u) << 3u) | (t ^ (g & 4u))) ^ hi_xor;
    const u32* p0 = reinterpret_cast<const u32*>(&sm.red[hg][0][g][0]);
    const u32* p8 = reinterpret_cast<const u32*>(&sm.red[hg][0][g + 8u][0]);
    ap[0] = p0[col];
    ap[1] = p8[col];
    ap[2] = p0[col ^ 4u];
    ap[3] = p8[col ^ 4u];
}

template <u32 K_DIM>
static __device__ __forceinline__ void mla64_i4_load_ptrs(
    const mla_args& a, const u32* st_ids, const void* st_kv, u32 row, u32 slot, u32 from, u32 to,
    u32 base_p, u32 p_end, u32 w4, u32 lane, u64* dst_ptrs, u32* dst_masks) {
    u32 p = base_p + (w4 << 5u) + lane, c = 0xFFFFFFFFu;
    if (p < p_end) {
        if (a.from_list == 0u) c = p;
        else if (st_ids != nullptr) c = __ldg(st_ids + u64(row) * a.picks + p);
        else {
            u32 v = __ldg(a.ids + u64(row) * a.picks + p);
            if (v >= from && v < to) c = v;
        }
    }
    dst_ptrs[(w4 << 5u) + lane] = mla_resolve_i4_ptr<K_DIM>(a, st_kv, slot, c);
    u32 m = __ballot_sync(0xFFFFFFFFu, c != 0xFFFFFFFFu);
    if (lane == 0u) dst_masks[w4] = m;
}

static __device__ __forceinline__ void mla64_i4_issue_nope(
    const u64* ptrs, u32 vmask, u32 warp, u32 lane, u8 (*raw)[288]) {
    if ((vmask & 0xFFFFu) != 0u) mla_i4_issue_ptr_nope<false>(ptrs[warp], lane, raw[warp]);
    if ((vmask >> 16u) != 0u) mla_i4_issue_ptr_nope<false>(ptrs[16u + warp], lane, raw[16u + warp]);
    attn_cp_commit();
}

static __device__ __forceinline__ void mla64_i4_issue_rope(
    const u64* ptrs, u32 vmask, u32 warp, u32 lane, u16 (*rope)[16][64]) {
    u32 r7 = warp & 7u;
    if ((vmask & 0xFFFFu) != 0u) mla_i4_issue_ptr_rope<false>(ptrs[warp], lane, r7, rope[0][warp]);
    if ((vmask >> 16u) != 0u) mla_i4_issue_ptr_rope<false>(ptrs[16u + warp], lane, r7, rope[1][warp]);
    attn_cp_commit();
}

template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla64_i4_pipe_body(const mla_args& a, mla64_i4_smem& sm) {
    constexpr float LOG2E = 1.4426950408889634074f, LN2 = 0.69314718055994530942f;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 hg = warp >> 2u, wl = warp & 3u, krow = lane & 15u, kcol8 = lane >> 4u;
    u32 q_reg[K_DIM >> 6u][4];
    float o[16][4];
    mla_window win;
    if (!mla_attend_init<6u, 512u, 512u, true, 16u, K_DIM>(a, sm, hg << 4u, wl, g, t, q_reg, o, win))
        return;
    {
        mla_stage st = mla_stage_for(a);
        if (tid == 0u) {
            sm.st_ids = st.ids; sm.st_kv = st.kv;
            sm.stop = win.p_end; sm.from = win.from; sm.to = win.to;
            sm.row = win.row; sm.slot = win.slot; sm.h0 = win.h0;
            sm.p_begin = win.p_begin; sm.n_tiles = (win.p_end - win.p_begin + 31u) >> 5u;
        }
        if (a.has_sinks != 0u && blockIdx.x == 0u && tid < 64u && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LOG2E;
        if (warp < 8u) {
            u32 batch = warp >> 2u, w4 = warp & 3u;
            if (batch == 0u || win.p_begin + 128u < win.p_end)
                mla64_i4_load_ptrs<K_DIM>(a, st.ids, st.kv, win.row, win.slot, win.from, win.to,
                    win.p_begin + (batch << 7u), win.p_end, w4, lane, sm.row_ptrs[batch], sm.valid_masks[batch]);
        }
    }
    prim::block_sync();
    u32 sm_base = u32(__cvta_generic_to_shared(&sm));
    u32 vm0 = sm.valid_masks[0][0];
    if (vm0 != 0u) {
        u32 raw_lo = sm_base + 86016u + warp * 288u, r7 = warp & 7u;
        mla64_i4_issue_nope(sm.row_ptrs[0], vm0, warp, lane, sm.raw);
        if constexpr (K_DIM > 512u) mla64_i4_issue_rope(sm.row_ptrs[0], vm0, warp, lane, sm.kv_rope);
        attn_cp_wait0();
        __syncwarp();
        if ((vm0 & 0xFFFFu) != 0u) mla_i4_cvt_row(raw_lo, lane, r7, sm_base + (warp << 10u));
        if ((vm0 >> 16u) != 0u) mla_i4_cvt_row(raw_lo + 4608u, lane, r7, sm_base + 16384u + (warp << 10u));
        prim::block_sync();
    }
    u32 ring = 0u | (1u << 2u) | (2u << 4u);
    for (u32 ti = 0u; ti < sm.n_tiles; ti++) {
        u32 b0 = ring & 3u, b1 = (ring >> 2u) & 3u, b2 = (ring >> 4u) & 3u;
        u32 id_b = (ti >> 2u) & 1u, bi = ti & 3u;
        bool has_next = (ti + 1u < sm.n_tiles);
        u32 vmask = sm.valid_masks[id_b][bi];
        bool do_lo = (vmask & 0xFFFFu) != 0u, do_hi = (vmask >> 16u) != 0u;
        auto next_off = [&]() -> u32 { return ((ti + 1u) & 7u) << 5u; };
        auto next_vm = [&]() -> u32 { return has_next ? (&sm.valid_masks[0][0])[(ti + 1u) & 7u] : 0u; };
        auto do_refill = [&]() {
            if (bi == 0u && ti >= 4u && ti + 4u < sm.n_tiles && warp < 4u)
                mla64_i4_load_ptrs<K_DIM>(a, sm.st_ids, sm.st_kv, sm.row, sm.slot, sm.from, sm.to,
                    sm.p_begin + ((ti + 4u) << 5u), sm.stop, warp, lane,
                    sm.row_ptrs[id_b ^ 1u], sm.valid_masks[id_b ^ 1u]);
        };
        if (next_vm() != 0u)
            mla64_i4_issue_nope(&sm.row_ptrs[0][0] + next_off(), next_vm(), warp, lane, sm.raw);
        if (do_lo) mla64_i4_qk<K_DIM>(q_reg, sm, b0, 0u, 0u, hg, wl, krow, kcol8, g, t);
        if (do_hi) mla64_i4_qk<K_DIM>(q_reg, sm, b1, 1u, 16u, hg, wl, krow, kcol8, g, t);
        prim::block_sync();
        u32 nvm = next_vm();
        if constexpr (K_DIM > 512u) if (nvm != 0u)
            mla64_i4_issue_rope(&sm.row_ptrs[0][0] + next_off(), nvm, warp, lane, sm.kv_rope);
        mla64_i4_softmax(sm, vmask, a.scale * LOG2E, tid);
        do_refill();
        prim::block_sync();
        mla_rescale<16u>(o, sm.corr + (hg << 4u), g);
        if (do_lo) {
            u32 ap[4];
            mla64_i4_load_ap(sm, hg, g, t, 0u, ap);
            mla_pv_nope_i4<16u>(sm.kv_nope[b0], ap, wl << 7u, krow, kcol8, o);
        }
        bool ndo_lo = (nvm & 0xFFFFu) != 0u, ndo_hi = (nvm >> 16u) != 0u;
        if (nvm != 0u) {
            if constexpr (K_DIM > 512u) attn_cp_wait1();
            else attn_cp_wait0();
            __syncwarp();
        }
        if (ndo_lo) mla_i4_cvt_row(sm_base + 86016u + warp * 288u, lane, warp & 7u, sm_base + (b2 << 14u) + (warp << 10u));
        if (do_lo && ndo_hi) prim::block_sync();
        if (do_hi) {
            u32 ap[4];
            mla64_i4_load_ap(sm, hg, g, t, 16u, ap);
            mla_pv_nope_i4<16u>(sm.kv_nope[b1], ap, wl << 7u, krow, kcol8, o);
        }
        if (ndo_hi) mla_i4_cvt_row(sm_base + 90624u + warp * 288u, lane, warp & 7u, sm_base + (b0 << 14u) + (warp << 10u));
        if constexpr (K_DIM > 512u) if (nvm != 0u) attn_cp_wait0();
        if (has_next) prim::block_sync();
        ring = b2 | (b0 << 2u) | (b1 << 4u);
    }
    TESSERA_PDL_GO();
    if (a.splits > 1u && tid < 64u && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LN2;
    if (a.splits > 1u) prim::block_sync();
    u32 out_row = sm.row, h0 = sm.h0;
#if defined(MLA_ROT_OUT)
    if (a.splits == 1u) { mla64_wht_store_o(a, o, sm.l + (hg << 4u), out_row, h0 + (hg << 4u), wl, g, t); return; }
#endif
    attn_store_partials<16u, 512u, 516u>(
        a.part, o, sm.m + (hg << 4u), sm.l + (hg << 4u), out_row, a.heads, h0 + (hg << 4u),
        16u, blockIdx.x, a.splits, wl << 7u, g, t, tid & 127u);
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
static __device__ __forceinline__ u16 h2_e4m3x2(u32 h2) {
    u16 r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f16x2 t, %1; mov.b16 %0, t;}" : "=h"(r) : "r"(h2));
    return r;
}

static __device__ __forceinline__ u32 unpack_i4_mx8(u32 w, u32 sc2, u32& hi_out) {
    u32 lo = w & 0x0F0F0F0Fu, hi = (w >> 4u) & 0x0F0F0F0Fu;
    u32 h01 = mla_prmt(lo, hi, 0xC480u) | 0x64006400u;
    u32 h23 = mla_prmt(lo, hi, 0xD591u) | 0x64006400u;
    u32 h45 = mla_prmt(lo, hi, 0xE6A2u) | 0x64006400u;
    u32 h67 = mla_prmt(lo, hi, 0xF7B3u) | 0x64006400u;
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(h01) : "r"(0x64086408u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(h23) : "r"(0x64086408u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(h45) : "r"(0x64086408u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(h67) : "r"(0x64086408u));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h01) : "r"(sc2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h23) : "r"(sc2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h45) : "r"(sc2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h67) : "r"(sc2));
    hi_out = u32(h2_e4m3x2(h45)) | (u32(h2_e4m3x2(h67)) << 16u);
    return u32(h2_e4m3x2(h01)) | (u32(h2_e4m3x2(h23)) << 16u);
}

static __device__ __forceinline__ void stage_rope_mx8(
    uint4 p1, u32 r, u32 l16, u8 (*rope_dst)[64], u8 (*rope_sc)[2]) {
    if (l16 < 8u) {
        float4 a = make_float4(__uint_as_float((p1.x & 0xFFFFu) << 16u), __uint_as_float(p1.x & 0xFFFF0000u),
                               __uint_as_float((p1.y & 0xFFFFu) << 16u), __uint_as_float(p1.y & 0xFFFF0000u));
        float4 b = make_float4(__uint_as_float((p1.z & 0xFFFFu) << 16u), __uint_as_float(p1.z & 0xFFFF0000u),
                               __uint_as_float((p1.w & 0xFFFFu) << 16u), __uint_as_float(p1.w & 0xFFFF0000u));
        float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
        mx = fmaxf(mx, __shfl_xor_sync(0x00FF00FFu, mx, 1u, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0x00FF00FFu, mx, 2u, 4));
        float inv;
        u32 sc = mma::mx_scale(mx, inv);
        *reinterpret_cast<uint2*>(&rope_dst[r][l16 << 3u]) = make_uint2(mla_pack4_fp8(a, inv), mla_pack4_fp8(b, inv));
        if ((l16 & 3u) == 0u) rope_sc[r][l16 >> 2u] = u8(sc);
    }
}

static __device__ __forceinline__ void mla_i4_reduce_max(
    u32* nope_max, u32 l16, u32 lane, u32 amax16) {
    amax16 = max(amax16, __shfl_xor_sync(0xFFFFFFFFu, amax16, 16u));
    if (lane < 16u) atomicMax(&nope_max[l16], amax16);
}

static __device__ __forceinline__ float mla_i4_scale_from_max(
    const u32* nope_max, u8* nope_sc, u32 r16, u32 l16) {
    float inv;
    u32 sc = mma::mx_scale(8.0f * attn_f16_to_f32(u16(nope_max[l16])), inv);
    if (r16 == 0u) nope_sc[l16] = u8(sc);
    return inv;
}

static __device__ __forceinline__ float mla_i4_tile_scale(
    u32* nope_max, u8* nope_sc, u32 r16, u32 l16, u32 lane, u32 amax16) {
    mla_i4_reduce_max(nope_max, l16, lane, amax16);
    prim::block_sync();
    return mla_i4_scale_from_max(nope_max, nope_sc, r16, l16);
}

template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_i4_unpack_vals(
    u8 (*nope_dst)[512], u8 (*rope_dst)[64], u8 (*rope_sc)[2], u32 r, u32 l16,
    uint4 p0, uint4 p1, u16 scale, float inv) {
    float sc = attn_f16_to_f32(scale) * inv;
    u32 sc2 = mma::f32x2_to_f16x2(sc, sc), ch0 = l16 << 1u, hi0, hi1;
    u32 lo0 = unpack_i4_mx8(p0.x, sc2, hi0), lo1 = unpack_i4_mx8(p0.y, sc2, hi1);
    *reinterpret_cast<uint4*>(&nope_dst[r][(ch0 ^ (r & 7u)) << 4u]) = make_uint4(lo0, hi0, lo1, hi1);
    lo0 = unpack_i4_mx8(p0.z, sc2, hi0); lo1 = unpack_i4_mx8(p0.w, sc2, hi1);
    *reinterpret_cast<uint4*>(&nope_dst[r][((ch0 | 1u) ^ (r & 7u)) << 4u]) = make_uint4(lo0, hi0, lo1, hi1);
    if constexpr (K_DIM > 512u) stage_rope_mx8(p1, r, l16, rope_dst, rope_sc);
}

template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_i4_unpack_row(
    u8 (*nope_dst)[512], u8 (*rope_dst)[64], u8 (*rope_sc)[2], u32 r, u32 l16,
    const mla_pref_state& pf, float inv) {
    mla_i4_unpack_vals<K_DIM>(nope_dst, rope_dst, rope_sc, r, l16, pf.p[0], pf.p[1], pf.scale, inv);
}

// Single-buffer INT4 tile stage for 576-wide K_DIM.
template <u32 K_DIM>
static __device__ __forceinline__ void mla_i4_stage_single(
    const u8* kv, const u8* kv_host, const void* st_kv, const u32* page_table, u32 slot, u32 j,
    u32 context, u32 page_shift, u8 (*nope_dst)[512], u8 (*rope_dst)[64], u8 (*rope_sc)[2],
    u32* nope_max0, u8* nope_sc_b, u32 tid, u32 r32, u32 l16, u32 lane) {
    mla_i4_pref pfs;
    mla_prefetch_i4_row<K_DIM>(kv, kv_host, st_kv, page_table, slot, j, context, page_shift, l16, pfs);
    float inv = mla_i4_tile_scale(nope_max0, nope_sc_b, r32, l16, lane, u32(pfs.scale & 0x7FFFu));
    mla_i4_unpack_vals<K_DIM>(nope_dst, rope_dst, rope_sc, r32, l16, pfs.p0, pfs.p1, pfs.scale, inv);
    prim::block_sync();
    if (tid < 16u) nope_max0[tid] = 0u;
}

// Primes buffer 0 and prefetches tile 1 for NoPE INT4.
static __device__ __forceinline__ void mla_i4_db_prime_nope(
    const u8* kv, const u8* kv_host, const void* st_kv, const u32* page_table, u32 slot,
    u32 j0, bool has1, u32 j1, u32 context, u32 page_shift, u8 (*nope0)[512], u8 (*rope0)[64],
    u8 (*rope_sc0)[2], u32* nope_max0, u8* nope_sc0, u32 r32, u32 l16, u32 lane, mla_i4_pref& pf) {
    mla_prefetch_i4_row<512u>(kv, kv_host, st_kv, page_table, slot, j0, context, page_shift, l16, pf);
    prim::block_sync();
    mla_i4_reduce_max(nope_max0, l16, lane, u32(pf.scale & 0x7FFFu));
    prim::block_sync();
    float inv0 = mla_i4_scale_from_max(nope_max0, nope_sc0, r32, l16);
    mla_i4_unpack_vals<512u>(nope0, rope0, rope_sc0, r32, l16, pf.p0, pf.p1, pf.scale, inv0);
    if (has1) mla_prefetch_i4_row<512u>(kv, kv_host, st_kv, page_table, slot, j1, context, page_shift, l16, pf);
    prim::block_sync();
}

// Unpacks prefetched NoPE tile into `nb`, clears `b` max.
static __device__ __forceinline__ void mla_i4_db_unpack_nope(
    bool next, u8 (*nope_nb)[512], u8 (*rope_nb)[64], u8 (*rope_sc_nb)[2],
    u32* nope_max_b, const u32* nope_max_nb, u8* nope_sc_nb,
    u32 tid, u32 r32, u32 l16, const mla_i4_pref& pf) {
    if (next) {
        float inv = mla_i4_scale_from_max(nope_max_nb, nope_sc_nb, r32, l16);
        mla_i4_unpack_vals<512u>(nope_nb, rope_nb, rope_sc_nb, r32, l16, pf.p0, pf.p1, pf.scale, inv);
    }
    if (tid < 16u) nope_max_b[tid] = 0u;
}

template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_mx8_load_q_rot(
    const mla_args& a, u32 row, u32 h0, u32 wl, u32 g, u32 t, u32 lane, u32 (*qt)[4], u32* q_sc_t) {
    bool ok0 = h0 + g < a.heads, ok8 = h0 + g + 8u < a.heads;
    u64 n_off = u64(row) * a.q_nope_rs + u64(h0 + g) * a.q_nope_hs;
    u64 r_off = u64(row) * a.q_rope_rs + u64(h0 + g) * a.q_rope_hs + a.q_rope_off;
    const mma::x_t *q0 = ok0 ? (a.q + n_off) : nullptr, *q8 = ok8 ? (a.q + n_off + u64(8u) * a.q_nope_hs) : nullptr;
    const mma::x_t *qr0 = ok0 ? (a.q_rope + r_off) : nullptr, *qr8 = ok8 ? (a.q_rope + r_off + u64(8u) * a.q_rope_hs) : nullptr;
    auto pack_mx = [&](u32 s, float4 a0, float4 b0, u32 c0, u32 c1, bool pick) {
        float inv; u32 sc = mla_max4_scale(a0, b0, inv);
        if (pick) q_sc_t[s] = sc;
        qt[s][c0] = mla_pack4_fp8(a0, inv); qt[s][c1] = mla_pack4_fp8(b0, inv);
    };
    auto load_mx = [&](bool ok, const mma::x_t* qp, u32 c0, u32 c1, bool pick) {
        float v[8][4]; mma::wht_q4_load(ok, qp, wl, t, v);
#pragma unroll
        for (u32 s = 0u; s < 4u; s++) {
            pack_mx(s, make_float4(v[s * 2u][0], v[s * 2u][1], v[s * 2u][2], v[s * 2u][3]),
                    make_float4(v[s * 2u + 1u][0], v[s * 2u + 1u][1], v[s * 2u + 1u][2], v[s * 2u + 1u][3]), c0, c1, pick);
        }
    };
    load_mx(ok0, q0, 0u, 2u, (lane & 1u) == 0u); load_mx(ok8, q8, 1u, 3u, (lane & 1u) != 0u);
    if constexpr (K_DIM > 512u) {
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f), a0 = z, b0 = z, a1 = z, b1 = z; u32 off = wl * 32u + (t << 2);
        if (wl < 2u && ok0) { a0 = mma::load_x4(qr0 + off); b0 = mma::load_x4(qr0 + off + 16u); }
        if (wl < 2u && ok8) { a1 = mma::load_x4(qr8 + off); b1 = mma::load_x4(qr8 + off + 16u); }
        pack_mx(4u, a0, b0, 0u, 2u, (lane & 1u) == 0u); pack_mx(4u, a1, b1, 1u, 3u, (lane & 1u) != 0u);
    }
}

static __device__ __forceinline__ void mla64_mx8_wht_store_o(
    const mla_args& a, const float o[16][4], float* scratch, const float* l_ptr,
    u32 row, u32 h0, u32 wl, u32 g, u32 t, u32 tid) {
#pragma unroll
    for (u32 hi = 0u; hi < 2u; hi++) {
        u32 head = g + (hi << 3u);
        if (h0 + head >= a.heads) continue;
        float sc = (l_ptr[head] > 0.0f) ? (1.0f / l_ptr[head]) : 0.0f;
        float v[4][4];
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            u32 n0 = k << 1u;
            v[k][0] = o[n0][hi * 2u]; v[k][1] = o[n0 + 1u][hi * 2u];
            v[k][2] = o[n0][hi * 2u + 1u]; v[k][3] = o[n0 + 1u][hi * 2u + 1u];
        }
        mma::wht64_o4(v, t, sc);
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            scratch[(k * 4u + 0u) * 512u + tid] = v[k][0]; scratch[(k * 4u + 1u) * 512u + tid] = v[k][1];
            scratch[(k * 4u + 2u) * 512u + tid] = v[k][2]; scratch[(k * 4u + 3u) * 512u + tid] = v[k][3];
            u32 n1 = 8u + (k << 1u);
            v[k][0] = o[n1][hi * 2u]; v[k][1] = o[n1 + 1u][hi * 2u];
            v[k][2] = o[n1][hi * 2u + 1u]; v[k][3] = o[n1 + 1u][hi * 2u + 1u];
        }
        mma::wht64_o4(v, t, sc);
        mma::y_t* pg = a.part + u64(row * a.heads + h0 + head) * 512ull;
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            u32 off = (wl << 7u) + (k << 4u) + (t << 2u);
            float l0 = scratch[(k * 4u + 0u) * 512u + tid], l1 = scratch[(k * 4u + 1u) * 512u + tid];
            float l2 = scratch[(k * 4u + 2u) * 512u + tid], l3 = scratch[(k * 4u + 3u) * 512u + tid];
            mma::store_y4(pg + off, make_float4(l0 + v[k][0], l1 + v[k][1], l2 + v[k][2], l3 + v[k][3]));
            mma::store_y4(pg + off + 64u, make_float4(l0 - v[k][0], l1 - v[k][1], l2 - v[k][2], l3 - v[k][3]));
        }
    }
}

#define MLA_MX8_QK_LOAD_SCALE(KV_FMT, Q_SMEM, SM, S, K0, WL, LANE, Q_SA, B_SC_R0, B_SC_R1, SA, SB0, SB1, BID_A) \
    do { \
        if constexpr ((KV_FMT) == 0u) { \
            if ((S) < 4u) { (SA) = (Q_SA)[0]; (BID_A) = u16(S); } \
            else if constexpr (Q_SMEM) { (SA) = u32((SM).q_sc_r[((WL) << 5u) | (LANE)]); } \
            else { (SA) = (Q_SA)[4]; } \
        } else { \
            (SA) = (Q_SA)[(S)]; \
            if ((S) < 4u) (SB0) = (SB1) = u32((SM).nope_sc[(K0) >> 5u]); \
            else { \
                u32 rg_ = ((K0) - 512u) >> 5u; \
                (SB0) = u32((SM).rope_sc[(B_SC_R0)][rg_]); \
                (SB1) = u32((SM).rope_sc[(B_SC_R1)][rg_]); \
            } \
        } \
    } while (0)

#define MLA_MX8_QK_LOOP(KV_FMT, K_DIM, Q_SMEM, SM, CUR, KROW, KCOL, WL, LANE, QTID, QA, Q_SA, B_SC_R0, B_SC_R1, S0, S1) \
    do { \
        constexpr u32 QS_ = (K_DIM) > 512u ? 5u : 4u; \
        u32 kb_[4], kbn_[4]; \
        auto ldm_k_ = [&](u32 d_[4], u32 st_) { \
            u32 kk_ = (st_ < 4u) ? (((WL) * 4u + st_) << 5u) : (512u + ((WL) << 5u)); \
            const u8* kp_ = (st_ < 4u) ? mla_nope_at((SM), (CUR), (KROW), kk_ + (KCOL)) \
                                       : &(SM).rope[(CUR)][(KROW)][kk_ - 512u + (KCOL)]; \
            attn_ldm_x4(d_, kp_); \
        }; \
        ldm_k_(kb_, 0u); \
        _Pragma("unroll") \
        for (u32 s_ = 0u; s_ < QS_; s_++) { \
            if constexpr ((K_DIM) > 512u) if (s_ == 4u && (WL) >= 2u) continue; \
            u32 k0_ = (s_ < 4u) ? (((WL) * 4u + s_) << 5u) : (512u + ((WL) << 5u)); \
            if (s_ + 1u < QS_ && !((K_DIM) > 512u && s_ + 1u == 4u && (WL) >= 2u)) ldm_k_(kbn_, s_ + 1u); \
            u32 b0_[2] = {kb_[0], kb_[1]}, b1_[2] = {kb_[2], kb_[3]}, sa_ = 0u, sb0_ = 127u, sb1_ = 127u; \
            u16 bid_a_ = 0u; \
            MLA_MX8_QK_LOAD_SCALE(KV_FMT, Q_SMEM, SM, s_, k0_, WL, LANE, Q_SA, B_SC_R0, B_SC_R1, sa_, sb0_, sb1_, bid_a_); \
            u32 qr_[4]; const u32* qv_; \
            if constexpr (Q_SMEM) { \
                if (s_ < 3u) { qv_ = (QA)[s_]; } \
                else if (s_ == 3u) { \
                    uint2 q3_ = (SM).vq.q3[(QTID)]; \
                    qr_[0] = q3_.x; qr_[1] = q3_.y; \
                    qr_[2] = ((K_DIM) == 512u) ? (SM).q_hi[2][(QTID)] : (QA)[3][0]; \
                    qr_[3] = ((K_DIM) == 512u) ? (SM).q_hi[3][(QTID)] : (QA)[3][1]; \
                    qv_ = qr_; \
                } else { \
                    uint4 q4_ = (SM).vq.q4[((WL) << 5u) | (LANE)]; \
                    qr_[0] = q4_.x; qr_[1] = q4_.y; qr_[2] = q4_.z; qr_[3] = q4_.w; qv_ = qr_; \
                } \
            } else { qv_ = (QA)[s_]; } \
            mma::mma_mx8((S0), qv_, b0_, sa_, sb0_, bid_a_); \
            mma::mma_mx8((S1), qv_, b1_, sa_, sb1_, bid_a_); \
            if (s_ + 1u < QS_) { kb_[0] = kbn_[0]; kb_[1] = kbn_[1]; kb_[2] = kbn_[2]; kb_[3] = kbn_[3]; } \
        } \
    } while (0)

template <typename SM>
static __device__ __forceinline__ void mla_mx8_store_red(
    SM& sm, u32 hg, u32 wl, u32 wg, u32 g, u32 t, const float s0[4], const float s1[4]) {
    u32 cb = wg << 4u, rsw_g = mla_red_swz(g);
    u32 rc0 = (cb + t * 2u) ^ rsw_g, rc1 = (cb + 8u + t * 2u) ^ rsw_g;
    *reinterpret_cast<float2*>(&sm.red[hg][wl][g][rc0]) = make_float2(s0[0], s0[1]);
    *reinterpret_cast<float2*>(&sm.red[hg][wl][g + 8u][rc0]) = make_float2(s0[2], s0[3]);
    *reinterpret_cast<float2*>(&sm.red[hg][wl][g][rc1]) = make_float2(s1[0], s1[1]);
    *reinterpret_cast<float2*>(&sm.red[hg][wl][g + 8u][rc1]) = make_float2(s1[2], s1[3]);
}

#define MLA_MX8_PV_STEP(KV_FMT, SM, CUR, HG, H_OFF, VROW, D_BASE, G, T, LANE, O) \
    do { \
        mla_rescale<8u>((O), (SM).corr + (H_OFF), (G)); \
        u32 pa_[4] = {*reinterpret_cast<const u32*>(&(SM).p8[HG][(G)][(T) << 1u]), \
                      *reinterpret_cast<const u32*>(&(SM).p8[HG][(G) + 8u][(T) << 1u]), \
                      *reinterpret_cast<const u32*>(&(SM).p8[HG][(G)][8u + ((T) << 1u)]), \
                      *reinterpret_cast<const u32*>(&(SM).p8[HG][(G) + 8u][8u + ((T) << 1u)])}; \
        u32 sa_ = (SM).p_sc[HG][(G) + (((LANE) & 1u) << 3u)], vsb0_ = 127u, vsb1_ = 127u; \
        if constexpr ((KV_FMT) == 3u) { \
            vsb0_ = u32((SM).nope_sc[(D_BASE) >> 5u]); \
            vsb1_ = u32((SM).nope_sc[((D_BASE) >> 5u) + 1u]); \
        } \
        u32 raw_[4], raw_n_[4]; \
        attn_ldm_x4_t(raw_, mla_nope_at((SM), (CUR), (VROW), (D_BASE))); \
        _Pragma("unroll") \
        for (u32 nt_ = 0u; nt_ < 8u; nt_ += 2u) { \
            if (nt_ + 2u < 8u) attn_ldm_x4_t(raw_n_, mla_nope_at((SM), (CUR), (VROW), (D_BASE) + (nt_ + 2u) * 8u)); \
            u32 even_[2] = {mla_prmt(raw_[0], raw_[1], 0x6420u), mla_prmt(raw_[2], raw_[3], 0x6420u)}; \
            u32 odd_[2] = {mla_prmt(raw_[0], raw_[1], 0x7531u), mla_prmt(raw_[2], raw_[3], 0x7531u)}; \
            u32 vsb_ = (nt_ < 4u) ? vsb0_ : vsb1_; \
            mma::mma_mx8((O)[nt_], pa_, even_, sa_, vsb_); \
            mma::mma_mx8((O)[nt_ + 1u], pa_, odd_, sa_, vsb_); \
            if (nt_ + 2u < 8u) { raw_[0] = raw_n_[0]; raw_[1] = raw_n_[1]; raw_[2] = raw_n_[2]; raw_[3] = raw_n_[3]; } \
        } \
    } while (0)
#endif

#endif
