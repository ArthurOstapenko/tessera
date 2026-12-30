// 32-head lossless INT4 MLA (static, pipelined, or 256-thread).
struct alignas(16) mla32_smem {
    u16 kv[2][16][576];
    float red[4][16][32];
    u32 p16[2][16][20];
    float m[32], l[32], corr[32];
    u32 tile_ids[32];
    u32 stop, valid_mask;
};

struct alignas(16) mla32_pipe_smem {
    u16 kv_nope[2][2][16][512];
    u16 kv_rope[2][16][64];
    float red[2][4][16][32];
    u8 raw[32][288];
    float m[32], l[32], corr[32];
    u64 row_ptrs[2][128];
    u32 valid_masks[2][4];
    u32 stop, from, to;
};

struct alignas(16) mla32_256_smem {
    u16 kv_nope[2][16][512];
    u16 kv_rope[16][64];
    float red[2][4][16][16];
    u8 raw[16][288];
    float m[32], l[32], corr[32];
    u64 row_ptrs[2][64];
    u32 valid_masks[2][4];
    u32 stop, from, to, row, slot, h0, p_begin, n_tiles;
};

static_assert(sizeof(mla32_pipe_smem) == 97712u, "mla32_pipe_smem size mismatch");
static_assert(sizeof(mla32_pipe_smem::kv_nope) == 65536u, "mla32_pipe_smem kv_nope size mismatch");
static_assert(sizeof(mla32_pipe_smem::kv_nope) >= 32u * 512u * sizeof(float), "mla32_pipe_smem wht epilogue");
static_assert(sizeof(mla32_256_smem) == 49088u, "mla32_256_smem size mismatch");
static_assert(sizeof(mla32_256_smem) <= 49152u, "mla32_256_smem exceeds 48 KB static limit");
static_assert(sizeof(mla32_256_smem::kv_nope) == 32768u, "mla32_256_smem kv_nope size mismatch");

#if defined(MLA_ROT_OUT)
static __device__ __forceinline__ void mla32_wht_write(
    float* s_out, const float (*o)[4], const float* l_gp, u32 pnh, u32 d_base, u32 g, u32 t) {
#pragma unroll
    for (u32 hi = 0u; hi < 2u; hi++) {
        u32 gh = g + (hi << 3u);
        float sc = (gh < pnh && l_gp[gh] > 0.0f) ? (1.0f / l_gp[gh]) : 0.0f;
        float v[8][2];
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) {
            v[nt][0] = o[nt][hi * 2u];
            v[nt][1] = o[nt][hi * 2u + 1u];
        }
        mma::wht64_o2(v, t, sc);
        if (gh < pnh) {
            float* dst = s_out + gh * 512u + d_base;
#pragma unroll
            for (u32 nt = 0u; nt < 8u; nt++)
                *reinterpret_cast<float2*>(dst + nt * 8u + (t << 1)) = make_float2(v[nt][0], v[nt][1]);
        }
    }
}
#endif

template <bool PAR_WHT, typename SM, typename KV>
static __device__ __forceinline__ void mla32_store_out(
    const mla_args& a, SM& sm, KV& kv_buf, const mla_window& win, const float (*o)[4],
    u32 split, u32 hg, u32 d_base, u32 g, u32 t, u32 tid) {
    mla_finalize_m(a, tid, 32u, sm.m);
#if defined(MLA_ROT_OUT)
    if (a.splits == 1u) {
        float* s_out = reinterpret_cast<float*>(&kv_buf);
        if constexpr (PAR_WHT) {
            prim::block_sync();
            u32 h_base = win.h0 + (hg << 4u);
            u32 nh = (h_base < a.heads) ? min(16u, a.heads - h_base) : 0u;
            if (nh > 0u)
                mla32_wht_write(s_out + (hg << 4u) * 512u, o, sm.l + (hg << 4u), nh, d_base, g, t);
            prim::block_sync();
            u32 pnh = (win.h0 < a.heads) ? min(32u, a.heads - win.h0) : 0u;
            mma::wht128_emit(s_out, a.part, win.row, a.heads, win.h0, pnh, tid, MLA32_THREADS);
        } else {
#pragma unroll
            for (u32 gp = 0u; gp < 2u; gp++) {
                prim::block_sync();
                u32 ph0 = win.h0 + (gp << 4u);
                u32 pnh = (ph0 < a.heads) ? min(16u, a.heads - ph0) : 0u;
                if (pnh == 0u) continue;
                if (hg == gp) mla32_wht_write(s_out, o, sm.l + (gp << 4u), pnh, d_base, g, t);
                prim::block_sync();
                mma::wht128_emit(s_out, a.part, win.row, a.heads, ph0, pnh, tid, MLA32_THREADS);
            }
        }
        return;
    }
#endif
    (void)kv_buf;
    u32 h_base = win.h0 + (hg << 4u);
    u32 nh = (h_base < a.heads) ? min(16u, a.heads - h_base) : 0u;
    if (nh > 0u) {
        attn_store_partials<8u, 512u, 516u>(
            a.part, o, sm.m + (hg << 4u), sm.l + (hg << 4u), win.row, a.heads, h_base, nh,
            split, a.splits, d_base, g, t, tid & 255u);
    }
}

#if defined(MLA32_PIPE) || defined(MLA32_256)
static __device__ __forceinline__ u32 mla32_pref_id(
    const mla_args& a, const u32* st_ids, u32 row, u32 from, u32 to,
    u32 p0, u32 p_end, u32 idx) {
    u32 p = p0 + idx;
    if (p >= p_end) return 0xFFFFFFFFu;
    if (a.from_list == 0u) return p;
    if (st_ids != nullptr) return __ldg(st_ids + u64(row) * a.picks + p);
    u32 v = __ldg(a.ids + u64(row) * a.picks + p);
    return (v >= from && v < to) ? v : 0xFFFFFFFFu;
}

template <u32 TK>
static __device__ __forceinline__ void mla32_load_ptrs(
    const mla_args& a, const mla_stage& st, u32 row, u32 slot, u32 from, u32 to,
    u32 base_p, u32 p_end, u32 w4, u32 lane, u64* dst_ptrs, u32* dst_masks) {
    u32 c = (TK == 32u || lane < TK)
        ? mla32_pref_id(a, st.ids, row, from, to, base_p + w4 * TK, p_end, lane)
        : 0xFFFFFFFFu;
    if (TK == 32u || lane < TK)
        dst_ptrs[w4 * TK + lane] = mla_resolve_i4_ptr<576u>(a, st.kv, slot, c);
    u32 m = __ballot_sync(0xFFFFFFFFu, c != 0xFFFFFFFFu);
    if (lane == 0u) dst_masks[w4] = m;
}

template <u32 THREADS, u32 NT, u32 TK, typename SM>
static __device__ __forceinline__ bool mla32_pipe_init(
    const mla_args& a, SM& sm, u32 hg, u32 wl, u32 g, u32 t, u32 warp, u32 lane,
    u32 (*q_reg)[4], float (*o)[4], mla_window& win, mla_stage& st) {
    constexpr float LOG2E = 1.4426950408889634074f;
    if (!mla_attend_init<5u, THREADS, 512u, true, NT, 576u>(a, sm, hg << 4u, wl, g, t, q_reg, o, win))
        return false;
    st = mla_stage_for(a);
    u32 tid = (warp << 5u) | lane;
    if (tid == 0u) { sm.from = win.from; sm.to = win.to; }
    if (a.has_sinks != 0u && blockIdx.x == 0u && tid < 32u && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LOG2E;
    if (warp < 8u) {
        u32 batch = warp >> 2u;
        if (batch == 0u || win.p_begin + (TK << 2u) < win.p_end)
            mla32_load_ptrs<TK>(a, st, win.row, win.slot, win.from, win.to,
                win.p_begin + (batch * (TK << 2u)), win.p_end, warp & 3u, lane, sm.row_ptrs[batch], sm.valid_masks[batch]);
    }
    return true;
}

template <bool WIDE, typename SM>
static __device__ __forceinline__ void mla32_softmax(
    SM& sm, u32 vmask, float scale2, u32 tid) {
    constexpr u32 SEG_BITS = WIDE ? 4u : 3u, WL_SH = WIDE ? 11u : 10u;
    constexpr u32 FULL_MASK = WIDE ? 0xFFFFFFFFu : 0xFFFFu, RED_OFF = WIDE ? 69632u : 34816u;
    constexpr int GRP = WIDE ? 16 : 8;
    u32 sh = tid >> SEG_BITS, seg = tid & ((1u << SEG_BITS) - 1u);
    u32 shg = sh >> 4u, shl = sh & 15u, c0 = seg << 1u;
    u32 swz = WIDE ? mla_red_swz(shl) : ((shl & 2u) << 2u);
    u32 ra = u32(__cvta_generic_to_shared(&sm)) + RED_OFF + (shg << (WL_SH + 2u)) +
             (shl << (WL_SH - 4u)) + ((c0 ^ swz) << 2u);
    float2 sum = mla_lds_f2(ra);
#pragma unroll
    for (u32 w = 1u; w < 4u; w++) {
        float2 tv = mla_lds_f2(ra + (w << WL_SH));
        sum.x += tv.x; sum.y += tv.y;
    }
    float v0, v1;
    if (vmask == FULL_MASK) {
        v0 = sum.x * scale2; v1 = sum.y * scale2;
    } else {
        v0 = ((vmask >> c0) & 1u) ? sum.x * scale2 : attn_neg_inf();
        v1 = ((vmask >> (c0 + 1u)) & 1u) ? sum.y * scale2 : attn_neg_inf();
    }
    float tmax = fmaxf(v0, v1);
#pragma unroll
    for (u32 off = WIDE ? 8u : 4u; off > 0u; off >>= 1u)
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off, GRP));
    float om = sm.m[sh], ol = sm.l[sh], nm = fmaxf(om, tmax);
    float cv = (ol > 0.0f) ? ((nm > om) ? attn_exp2(om - nm) : 1.0f) : 0.0f;
    float pv0, pv1;
    if (vmask == FULL_MASK) {
        pv0 = attn_exp2(v0 - nm); pv1 = attn_exp2(v1 - nm);
    } else {
        pv0 = ((vmask >> c0) & 1u) ? attn_exp2(v0 - nm) : 0.0f;
        pv1 = ((vmask >> (c0 + 1u)) & 1u) ? attn_exp2(v1 - nm) : 0.0f;
    }
    float ps;
    if constexpr (WIDE) {
        float p_hi0 = __shfl_xor_sync(0xFFFFFFFFu, pv0, 8u, 16);
        float p_hi1 = __shfl_xor_sync(0xFFFFFFFFu, pv1, 8u, 16);
        ps = (pv0 + p_hi0) + (pv1 + p_hi1);
    } else {
        ps = pv0 + pv1;
    }
#pragma unroll
    for (u32 off = 1u; off <= 4u; off <<= 1u)
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, off, GRP);
    if (seg == 0u) { sm.m[sh] = nm; sm.l[sh] = ol * cv + ps; sm.corr[sh] = cv; }
    u32 p_col = WIDE ? ((((shl & 3u) ^ ((seg >> 3u) << 1u)) << 3u) | ((seg & 7u) ^ (shl & 4u)))
                     : (seg ^ (((shl & 2u) << 2u) | (shl & 4u)));
    reinterpret_cast<u32*>(&sm.red[shg][0][shl][0])[p_col] = attn_pack2<true>(pv0, pv1);
}
#endif

#if defined(MLA32_PIPE)
static __device__ __forceinline__ void mla32_qk_half(
    const u32 (*q_reg)[4], const mla32_pipe_smem& sm, u32 b, u32 hg, u32 wg, u32 wl,
    u32 krow, u32 kcol8, u32 g, u32 t) {
    u32 sm_base = u32(__cvta_generic_to_shared(&sm));
    u32 nope_base = sm_base + (b << 15u) + (wg << 14u) + (krow << 10u);
    u32 rope_base = sm_base + 65536u + (wg << 11u) + (krow << 7u);
    float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
    mla_qk_nope_rope<576u>(q_reg, nope_base, rope_base, wl, krow, kcol8, s0, s1);
    u32 a0 = sm_base + 69632u + (((hg << 2u) + wl) << 11u) +
             (g << 7u) + (((t << 1u) ^ mla_red_swz(g)) << 2u);
    a0 ^= (wg << 6u);
    mla_sts_f2<1024u>(a0, s0[0], s0[1], s0[2], s0[3]);
    mla_sts_f2<1024u>(a0 ^ 32u, s1[0], s1[1], s1[2], s1[3]);
}

static __device__ __forceinline__ void mla32_pipe_load_ap(
    const mla32_pipe_smem& sm, u32 hg, u32 g, u32 t, u32 hi_xor, u32 ap[4]) {
    u32 col = (((g & 3u) << 3u) | (t ^ (g & 4u))) ^ hi_xor;
    const u32* p0 = reinterpret_cast<const u32*>(&sm.red[hg][0][g][0]);
    const u32* p8 = reinterpret_cast<const u32*>(&sm.red[hg][0][g + 8u][0]);
    ap[0] = p0[col];
    ap[1] = p8[col];
    ap[2] = p0[col ^ 4u];
    ap[3] = p8[col ^ 4u];
}

static __device__ __forceinline__ void mla32_pipe_issue_nope(
    const u64* ptrs, u32 vmask, u32 warp, u32 lane, u8 (*raw)[288], bool dev_only) {
    if (dev_only) {
        if ((vmask & 0xFFFFu) != 0u) mla_i4_issue_ptr_nope<true>(ptrs[warp], lane, raw[warp]);
        if ((vmask >> 16u) != 0u) mla_i4_issue_ptr_nope<true>(ptrs[16u + warp], lane, raw[16u + warp]);
    } else {
        if ((vmask & 0xFFFFu) != 0u) mla_i4_issue_ptr_nope<false>(ptrs[warp], lane, raw[warp]);
        if ((vmask >> 16u) != 0u) mla_i4_issue_ptr_nope<false>(ptrs[16u + warp], lane, raw[16u + warp]);
    }
    attn_cp_commit();
}

static __device__ __forceinline__ void mla32_pipe_issue_rope(
    const u64* ptrs, u32 vmask, u32 warp, u32 lane, u16 (*rope)[16][64], bool dev_only) {
    u32 r7 = warp & 7u;
    if (dev_only) {
        if ((vmask & 0xFFFFu) != 0u) mla_i4_issue_ptr_rope<true>(ptrs[warp], lane, r7, rope[0][warp]);
        if ((vmask >> 16u) != 0u) mla_i4_issue_ptr_rope<true>(ptrs[16u + warp], lane, r7, rope[1][warp]);
    } else {
        if ((vmask & 0xFFFFu) != 0u) mla_i4_issue_ptr_rope<false>(ptrs[warp], lane, r7, rope[0][warp]);
        if ((vmask >> 16u) != 0u) mla_i4_issue_ptr_rope<false>(ptrs[16u + warp], lane, r7, rope[1][warp]);
    }
    attn_cp_commit();
}

static __device__ __forceinline__ void mla_attend_32_int4_pipe(
    const mla_args& a, mla32_pipe_smem& sm) {
    constexpr float LOG2E = 1.4426950408889634074f;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 hg = warp >> 3u, lwarp = warp & 7u, wg = lwarp >> 2u, wl = lwarp & 3u, split = blockIdx.x;
    u32 krow = lane & 15u, kcol8 = lane >> 4u, d_base = lwarp << 6u;
    u32 q_reg[9][4];
    float o[8][4];
    mla_window win;
    mla_stage st;
    if (!mla32_pipe_init<MLA32_THREADS, 8u, 32u>(a, sm, hg, wl, g, t, warp, lane, q_reg, o, win, st))
        return;
    bool dev_only = (a.kv_host == nullptr);
    prim::block_sync();
    float scale2 = a.scale * LOG2E;
    u32 raw_sm_lo = u32(__cvta_generic_to_shared(sm.raw[warp]));
    u32 raw_sm_hi = u32(__cvta_generic_to_shared(sm.raw[16u + warp]));
    u32 sm_base = u32(__cvta_generic_to_shared(&sm));
    u32 r7 = warp & 7u;
    u32 vm0 = sm.valid_masks[0][0];
    if (vm0 != 0u) {
        mla32_pipe_issue_nope(sm.row_ptrs[0], vm0, warp, lane, sm.raw, dev_only);
        mla32_pipe_issue_rope(sm.row_ptrs[0], vm0, warp, lane, sm.kv_rope, dev_only);
        attn_cp_wait0();
        __syncwarp();
        if ((vm0 & 0xFFFFu) != 0u) mla_i4_cvt_row(raw_sm_lo, lane, r7, sm_base + (warp << 10u));
        if ((vm0 >> 16u) != 0u) mla_i4_cvt_row(raw_sm_hi, lane, r7, sm_base + 16384u + (warp << 10u));
        prim::block_sync();
    }
    u32 b = 0u, ti = 0u;
    for (u32 p0 = win.p_begin; p0 < win.p_end; p0 += 32u, ti++) {
        u32 nb = b ^ 1u, id_b = (ti >> 2u) & 1u, bi = ti & 3u;
        u32 nid_b = ((ti + 1u) >> 2u) & 1u, nbi = (ti + 1u) & 3u;
        bool has_next = (p0 + 32u < win.p_end);
        u32 vmask = sm.valid_masks[id_b][bi];
        bool do_lo = (vmask & 0xFFFFu) != 0u, do_hi = (vmask >> 16u) != 0u;
        u32 nvmask = has_next ? sm.valid_masks[nid_b][nbi] : 0u;
        bool ndo_lo = (nvmask & 0xFFFFu) != 0u, ndo_hi = (nvmask >> 16u) != 0u;
        bool do_refill = (bi == 0u && ti >= 4u && p0 + 128u < win.p_end);
        u64 pref_p = 0ull;
        bool pref_ok = false;
        if (do_refill && warp >= 12u) {
            u32 c = mla32_pref_id(
                a, st.ids, win.row, sm.from, sm.to, p0 + 128u + ((warp & 3u) << 5u), win.p_end, lane);
            pref_ok = (c != 0xFFFFFFFFu);
            pref_p = mla_resolve_i4_ptr<576u>(a, st.kv, win.slot, c);
        }
        auto commit_refill = [&]() {
            if (do_refill && warp >= 12u) {
                u32 w4 = warp & 3u;
                sm.row_ptrs[id_b ^ 1u][(w4 << 5u) + lane] = pref_p;
                u32 m = __ballot_sync(0xFFFFFFFFu, pref_ok);
                if (lane == 0u) sm.valid_masks[id_b ^ 1u][w4] = m;
            }
        };
        const u64* nptrs = sm.row_ptrs[nid_b] + (nbi << 5u);
        u32 d_sm_lo = sm_base + (nb << 15u) + (warp << 10u);
        u32 d_sm_hi = d_sm_lo + 16384u;
        if (vmask == 0u) {
            commit_refill();
            if (nvmask != 0u) {
                mla32_pipe_issue_nope(nptrs, nvmask, warp, lane, sm.raw, dev_only);
                mla32_pipe_issue_rope(nptrs, nvmask, warp, lane, sm.kv_rope, dev_only);
                attn_cp_wait0();
                __syncwarp();
                if (ndo_lo) mla_i4_cvt_row(raw_sm_lo, lane, r7, d_sm_lo);
                if (ndo_hi) mla_i4_cvt_row(raw_sm_hi, lane, r7, d_sm_hi);
            }
            if (has_next) prim::block_sync();
            b = nb;
            continue;
        }
        if (nvmask != 0u) mla32_pipe_issue_nope(nptrs, nvmask, warp, lane, sm.raw, dev_only);
        if ((wg == 0u) ? do_lo : do_hi)
            mla32_qk_half(q_reg, sm, b, hg, wg, wl, krow, kcol8, g, t);
        prim::block_sync();
        if (nvmask != 0u) mla32_pipe_issue_rope(nptrs, nvmask, warp, lane, sm.kv_rope, dev_only);
        mla32_softmax<true>(sm, vmask, scale2, tid);
        commit_refill();
        prim::block_sync();
        mla_rescale<8u>(o, sm.corr + (hg << 4u), g);
        if (do_lo) {
            u32 ap[4];
            mla32_pipe_load_ap(sm, hg, g, t, 0u, ap);
            mla_pv_nope_i4<8u>(sm.kv_nope[b][0], ap, d_base, krow, kcol8, o);
        }
        if (nvmask != 0u) { attn_cp_wait1(); __syncwarp(); }
        if (ndo_lo) mla_i4_cvt_row(raw_sm_lo, lane, r7, d_sm_lo);
        if (do_hi) {
            u32 ap[4];
            mla32_pipe_load_ap(sm, hg, g, t, 16u, ap);
            mla_pv_nope_i4<8u>(sm.kv_nope[b][1], ap, d_base, krow, kcol8, o);
        }
        if (ndo_hi) mla_i4_cvt_row(raw_sm_hi, lane, r7, d_sm_hi);
        if (nvmask != 0u) attn_cp_wait0();
        if (has_next) prim::block_sync();
        b = nb;
    }
    TESSERA_PDL_GO();
    mla32_store_out<true>(a, sm, sm.kv_nope, win, o, split, hg, d_base, g, t, tid);
}
#elif defined(MLA32_256)
static __device__ __forceinline__ void mla32_qk_16(
    const u32 (*q_reg)[4], const mla32_256_smem& sm, u32 b, u32 hg, u32 wl,
    u32 krow, u32 kcol8, u32 g, u32 t) {
    u32 sm_base = u32(__cvta_generic_to_shared(&sm));
    u32 nope_base = sm_base + (b << 14u) + (krow << 10u);
    u32 rope_base = sm_base + 32768u + (krow << 7u);
    float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
    mla_qk_nope_rope<576u>(q_reg, nope_base, rope_base, wl, krow, kcol8, s0, s1);
    u32 a0 = sm_base + 34816u + (((hg << 2u) + wl) << 10u) +
             (g << 6u) + (((t << 1u) ^ ((g & 2u) << 2u)) << 2u);
    mla_sts_f2<512u>(a0, s0[0], s0[1], s0[2], s0[3]);
    mla_sts_f2<512u>(a0 ^ 32u, s1[0], s1[1], s1[2], s1[3]);
}

static __device__ __forceinline__ void mla32_256_load_ap(
    const mla32_256_smem& sm, u32 hg, u32 g, u32 t, u32 ap[4]) {
    u32 col = t ^ (((g & 2u) << 2u) | (g & 4u));
    const u32* p0 = reinterpret_cast<const u32*>(&sm.red[hg][0][g][0]);
    const u32* p8 = reinterpret_cast<const u32*>(&sm.red[hg][0][g + 8u][0]);
    ap[0] = p0[col];
    ap[1] = p8[col];
    ap[2] = p0[col ^ 4u];
    ap[3] = p8[col ^ 4u];
}

static __device__ __forceinline__ void mla32_256_issue_nope(
    const u64* ptrs, u32 warp, u32 lane, u8 (*raw)[288]) {
    mla_i4_issue_ptr_nope<false>(ptrs[warp], lane, raw[warp]);
    mla_i4_issue_ptr_nope<false>(ptrs[8u + warp], lane, raw[8u + warp]);
    attn_cp_commit();
}

static __device__ __forceinline__ void mla32_256_issue_rope(
    const u64* ptrs, u32 warp, u32 lane, u16 (*rope)[64]) {
    mla_i4_issue_ptr_rope<false>(ptrs[warp], lane, warp, rope[warp]);
    mla_i4_issue_ptr_rope<false>(ptrs[8u + warp], lane, warp, rope[8u + warp]);
    attn_cp_commit();
}

static __device__ __forceinline__ void mla32_256_cvt(
    u32 raw_sm0, u32 warp, u32 lane, u32 d_sm0) {
#pragma unroll 1
    for (u32 hi = 0u; hi < 2u; hi++)
        mla_i4_cvt_row(raw_sm0 + hi * (8u * 288u), lane, warp, d_sm0 + (hi << 13u));
}

static __device__ __forceinline__ void mla_attend_32_int4_256(
    const mla_args& a, mla32_256_smem& sm) {
    constexpr float LOG2E = 1.4426950408889634074f;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 hg = warp >> 2u, wl = warp & 3u, split = blockIdx.x;
    u32 krow = lane & 15u, kcol8 = lane >> 4u, d_base = wl << 7u;
    u32 q_reg[9][4];
    float o[16][4];
    mla_window win;
    mla_stage st;
    if (!mla32_pipe_init<256u, 16u, 16u>(a, sm, hg, wl, g, t, warp, lane, q_reg, o, win, st))
        return;
    if (tid == 0u) {
        sm.stop = win.p_end; sm.row = win.row; sm.slot = win.slot; sm.h0 = win.h0;
        sm.p_begin = win.p_begin; sm.n_tiles = (win.p_end - win.p_begin + 15u) >> 4u;
    }
    prim::block_sync();
    float scale2 = a.scale * LOG2E;
    u32 vm0 = sm.valid_masks[0][0];
    if (vm0 != 0u) {
        mla32_256_issue_nope(sm.row_ptrs[0], warp, lane, sm.raw);
        mla32_256_issue_rope(sm.row_ptrs[0], warp, lane, sm.kv_rope);
        attn_cp_wait0();
        __syncwarp();
        mla32_256_cvt(u32(__cvta_generic_to_shared(sm.raw[warp])), warp, lane,
                      u32(__cvta_generic_to_shared(sm.kv_nope[0][warp])));
        prim::block_sync();
    }
    for (u32 ti = 0u; ti < sm.n_tiles; ti++) {
        u32 b = ti & 1u, nb = b ^ 1u, id_b = (ti >> 2u) & 1u, bi = ti & 3u;
        bool has_next = (ti + 1u < sm.n_tiles);
        u32 vmask = sm.valid_masks[id_b][bi];
        auto next_off = [&]() -> u32 { return ((((ti + 1u) >> 2u) & 1u) << 6u) + (((ti + 1u) & 3u) << 4u); };
        auto next_vm = [&]() -> u32 { return has_next ? sm.valid_masks[((ti + 1u) >> 2u) & 1u][(ti + 1u) & 3u] : 0u; };
        auto do_refill = [&]() {
            if (bi == 0u && ti >= 4u && ti + 4u < sm.n_tiles && warp < 4u)
                mla32_load_ptrs<16u>(a, st, sm.row, sm.slot, sm.from, sm.to,
                    sm.p_begin + ((ti + 4u) << 4u), sm.stop, warp, lane,
                    sm.row_ptrs[id_b ^ 1u], sm.valid_masks[id_b ^ 1u]);
        };
        if (vmask == 0u) {
            do_refill();
            if (next_vm() != 0u) {
                const u64* nptrs = &sm.row_ptrs[0][0] + next_off();
                mla32_256_issue_nope(nptrs, warp, lane, sm.raw);
                mla32_256_issue_rope(nptrs, warp, lane, sm.kv_rope);
                attn_cp_wait0();
                __syncwarp();
                mla32_256_cvt(u32(__cvta_generic_to_shared(sm.raw[warp])), warp, lane,
                              u32(__cvta_generic_to_shared(sm.kv_nope[nb][warp])));
            }
            if (has_next) prim::block_sync();
            continue;
        }
        if (next_vm() != 0u) mla32_256_issue_nope(&sm.row_ptrs[0][0] + next_off(), warp, lane, sm.raw);
        mla32_qk_16(q_reg, sm, b, hg, wl, krow, kcol8, g, t);
        prim::block_sync();
        u32 nvmask = next_vm();
        if (nvmask != 0u) mla32_256_issue_rope(&sm.row_ptrs[0][0] + next_off(), warp, lane, sm.kv_rope);
        mla32_softmax<false>(sm, vmask, scale2, tid);
        do_refill();
        prim::block_sync();
        mla_rescale<16u>(o, sm.corr + (hg << 4u), g);
        u32 ap[4];
        mla32_256_load_ap(sm, hg, g, t, ap);
        mla_pv_nope_i4<16u>(sm.kv_nope[b], ap, d_base, krow, kcol8, o);
        if (nvmask != 0u) {
            attn_cp_wait1();
            __syncwarp();
            mla32_256_cvt(u32(__cvta_generic_to_shared(sm.raw[warp])), warp, lane,
                          u32(__cvta_generic_to_shared(sm.kv_nope[nb][warp])));
            attn_cp_wait0();
        }
        if (has_next) prim::block_sync();
    }
    TESSERA_PDL_GO();
    mla_finalize_m(a, tid, 32u, sm.m);
    u32 out_row = sm.row, h_base = sm.h0 + (hg << 4u);
    u32 nh = (h_base < a.heads) ? min(16u, a.heads - h_base) : 0u;
    if (nh == 0u) return;
#if defined(MLA_ROT_OUT)
    if (a.splits == 1u) { mla64_wht_store_o(a, o, sm.l + (hg << 4u), out_row, h_base, wl, g, t); return; }
#endif
    attn_store_partials<16u, 512u, 516u>(
        a.part, o, sm.m + (hg << 4u), sm.l + (hg << 4u), out_row, a.heads, h_base, nh,
        split, a.splits, d_base, g, t, tid & 127u);
}
#else
static __device__ __forceinline__ void mla_attend_32_int4_body(const mla_args& a, mla32_smem& sm) {
    constexpr u32 NT = 8u, OUT_W = 512u, K_DIM = 576u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 hg = warp >> 3u, lwarp = warp & 7u, wg = lwarp >> 2u, wl = lwarp & 3u, split = blockIdx.x;
    u32 q_reg[K_DIM >> 6u][4];
    float o[NT][4];
    mla_window win;
    if (!mla_attend_init<5u, MLA32_THREADS, OUT_W, true, NT, K_DIM>(
            a, sm, hg << 4u, wl, g, t, q_reg, o, win))
        return;
    mla_stage st = mla_stage_for(a);
    u32 tk = tid >> 4u, l16 = tid & 15u, d_base = lwarp * (NT * 8u);
    mla_lane_coords lc = mla_coords(wg, lane);
    u32 h = (tid & 255u) >> 4u, c = tid & 15u;
    float scale2 = mla_prep_loop(a, st, win, split, tid, 32u, sm.m, sm.tile_ids, &sm.valid_mask);
    mla_pref_state pref;
    mla_prefetch_tile<3u, K_DIM>(a, st, win, sm.tile_ids, tk, l16, win.p_begin, pref);
    for (u32 p0 = win.p_begin; p0 < win.p_end; p0 += 32u) {
        bool has_next = (p0 + 32u < win.p_end);
        u32 vmask = mla_tile_vmask(a.from_list, sm.valid_mask, p0, win.p_end);
        bool do_lo = (vmask & 0xFFFFu) != 0u, do_hi = (vmask >> 16u) != 0u;
        if ((tk < 16u) ? do_lo : do_hi)
            mla_unpack_row<3u, K_DIM>(pref, l16, tk & 15u, reinterpret_cast<u32*>(sm.kv[tk >> 4u][tk & 15u]));
        prim::block_sync();
        if (vmask == 0u) {
            if (has_next) {
                mla_sync_ids(a, st, win, p0 + 32u, tid, sm.tile_ids, &sm.valid_mask);
                mla_prefetch_tile<3u, K_DIM>(a, st, win, sm.tile_ids, tk, l16, p0 + 32u, pref);
            }
            continue;
        }
        float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
        if (do_lo) mla_qk_half_swz<true, K_DIM>(sm.kv[0], q_reg, lc.krow, lc.kcol8, wl, s0);
        if (do_hi) mla_qk_half_swz<true, K_DIM>(sm.kv[1], q_reg, lc.krow, lc.kcol8, wl, s1);
        if (has_next && a.from_list != 0u)
            mla_load_ids(a.ids, st.ids, win.row, a.picks, win.from, win.to, p0 + 32u, win.p_end, tid, sm.tile_ids, &sm.valid_mask);
        u32 rsw_g = mla_red_swz(g), rc0 = (lc.cb + t * 2u) ^ rsw_g, rc1 = (16u + lc.cb + t * 2u) ^ rsw_g;
        u32 rsw_h = mla_red_swz(h), sc0 = c ^ rsw_h, sc1 = (c + 16u) ^ rsw_h;
        bool ok0 = ((vmask >> c) & 1u) != 0u, ok1 = ((vmask >> (c + 16u)) & 1u) != 0u;
#pragma unroll
        for (u32 gp = 0u; gp < 2u; gp++) {
            if (hg == gp) mla_store_red(sm.red, wl, g, rc0, rc1, s0, s1, do_hi);
            prim::block_sync();
            if (gp == 0u && has_next)
                mla_prefetch_tile<3u, K_DIM>(a, st, win, sm.tile_ids, tk, l16, p0 + 32u, pref);
            if (hg == gp) {
                u32 h_off = gp << 4u;
                mla_softmax_step<true>(
                    sm.red, sm.p16[gp], sm.m + h_off, sm.l + h_off, sm.corr + h_off,
                    h, c, sc0, sc1, ok0, ok1, scale2);
            }
            prim::block_sync();
        }
        mla_rescale<NT>(o, sm.corr + (hg << 4u), g);
        if (do_lo) mla_pv_half<true, NT, 576u, 20u, true>(sm.kv[0], sm.p16[hg], 0u, d_base, lc.vrow, lc.vcol8, g, t, o);
        if (do_hi) mla_pv_half<true, NT, 576u, 20u, true>(sm.kv[1], sm.p16[hg], 8u, d_base, lc.vrow, lc.vcol8, g, t, o);
        if (has_next) prim::block_sync();
    }
    TESSERA_PDL_GO();
    mla32_store_out<false>(a, sm, sm.kv, win, o, split, hg, d_base, g, t, tid);
}
#endif

#if defined(MLA32_256)
#define MLA32_LAUNCH_THREADS 256
#ifndef MLA32_256_MIN_BLOCKS
#define MLA32_256_MIN_BLOCKS 2
#endif
#define MLA32_LAUNCH_MIN_BLOCKS MLA32_256_MIN_BLOCKS
#else
#define MLA32_LAUNCH_THREADS MLA32_THREADS
#define MLA32_LAUNCH_MIN_BLOCKS MLA32_MIN_BLOCKS
#endif

extern "C" __global__ __launch_bounds__(MLA32_LAUNCH_THREADS, MLA32_LAUNCH_MIN_BLOCKS) void tessera_mla_attend_32_512_int4(
    MLA_PARAMS(u8)) {
#if defined(MLA32_PIPE)
    extern __shared__ uint4 raw_smem[];
    mla_attend_32_int4_pipe(MLA_PACK_ARGS, *reinterpret_cast<mla32_pipe_smem*>(raw_smem));
#elif defined(MLA32_256)
    __shared__ mla32_256_smem sm;
    mla_attend_32_int4_256(MLA_PACK_ARGS, sm);
#else
    __shared__ mla32_smem sm;
    mla_attend_32_int4_body(MLA_PACK_ARGS, sm);
#endif
}
