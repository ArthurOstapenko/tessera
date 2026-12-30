// Blackwell 32-head/CTA MXFP8 DualAttend kernels for NVFP4 KV.
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DA32_SMEM_B = 48u * 1024u;
constexpr u32 DA32_W16_SMEM_B = 80u * 1024u;
#ifndef DA32_MIN_BLOCKS
#define DA32_MIN_BLOCKS 1
#endif
#ifndef DA32_W16_MIN_BLOCKS
#define DA32_W16_MIN_BLOCKS 1
#endif

template <u32 H, u32 HG, u32 NH, u32 BK, u32 NQ, typename SoftC, typename SoftP>
struct alignas(128) DaMx8SmemT {
    u8 q[H][DA_D];
    u8 nope[NH][32u][DA_D];
    u32 raw[BK][76u];
    float qk_red[HG][NQ][8u][32u];
    u16 p8[HG][16u][BK >> 1u];
    alignas(16) float red[HG][16u][NQ];
    alignas(16) SoftC soft_c;
    alignas(16) SoftP soft_psc[HG][16u];
    u8 q_sc[H][16u];
    alignas(16) u64 rp_next[BK];
    alignas(16) u32 ids_buf[BK];
    u8 valid_b[2u][BK];
    alignas(16) u8 kv_sc[NH][16u];
};
using DaMx8Smem32 = DaMx8SmemT<32u, 2u, 1u, 32u, 2u, float[2u][16u], u8>;
using DaMx8Smem32W16 = DaMx8SmemT<32u, 2u, 2u, 64u, 4u, float[2u][8u][4u], u16>;
static_assert(sizeof(DaMx8Smem32) <= DA32_SMEM_B, "da32 smem");
static_assert(sizeof(DaMx8Smem32W16) <= DA32_W16_SMEM_B, "da32 w16 smem");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

template <u32 H, u32 HG, u32 NH, u32 BK, u32 NQ, typename SoftC, typename SoftP>
TESSERA_FN u32 da64_kv_sc4(const DaMx8SmemT<H, HG, NH, BK, NQ, SoftC, SoftP>& sm, u32 half, u32 idx) {
    return *reinterpret_cast<const u32*>(&sm.kv_sc[half][idx]);
}
TESSERA_FN void da_bar256(u32 hg) { asm volatile("bar.sync %0, 256;" :: "r"(hg + 1u) : "memory"); }
TESSERA_FN void da_bar_sub(u32 id, u32 nth) {
    if (nth == 64u) asm volatile("bar.sync %0, 64;" :: "r"(id) : "memory");
    else asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory");
}

template <u32 NTH, bool OUT_MX8, u32 BK, u32 SW_BITS, u32 Q_ROWS, typename Smem>
TESSERA_FN bool da32_init(
    const DaArgs& a, const DaRopeArgs& rp, Smem& sm, Da64State& st, u32 warp, u32 lane) {
    if (!da64_start<NTH, OUT_MX8, 5u>(a, st, threadIdx.x)) return false;
    da64_stage_w16_bk64<BK>(sm, a, st, st.ks, warp, lane, 0u);
    u32 sw = warp & ((1u << SW_BITS) - 1u), gh0 = (warp >> SW_BITS) << 4u;
    da64_prep_q_sinks<Q_ROWS>(a, rp, sm, st, gh0, warp, lane, lane >> 2u, lane & 3u, sw);
    return true;
}

template <u32 HG_NTH, typename Smem>
TESSERA_FN bool da32_qk_scores(
    const u32 q_sa[4], Smem& sm, u32 k_half, u32 q_base_s, u32 k_base_s, u32 gh0, u32 k_row,
    u32 lane, u32 hg, u32 qk_seg, u32 d_half, u32 m16, float scale2, u32 g, u32 t,
    float x0[4], float x1[4], float& mx0, float& mx1) {
    float s0[4] = {}, s1[4] = {};
    if (m16 != 0u) {
        if (d_half == 0u) da64_qk_k16<0u, 8u>(q_sa, sm, k_half, q_base_s, k_base_s, gh0, k_row, lane, s0, s1);
        else da64_qk_k16<8u, 16u>(q_sa, sm, k_half, q_base_s, k_base_s, gh0, k_row, lane, s0, s1);
    }
    if (d_half != 0u) {
        sm.qk_red[hg][qk_seg][0u][lane] = s0[0]; sm.qk_red[hg][qk_seg][1u][lane] = s0[1];
        sm.qk_red[hg][qk_seg][2u][lane] = s0[2]; sm.qk_red[hg][qk_seg][3u][lane] = s0[3];
        sm.qk_red[hg][qk_seg][4u][lane] = s1[0]; sm.qk_red[hg][qk_seg][5u][lane] = s1[1];
        sm.qk_red[hg][qk_seg][6u][lane] = s1[2]; sm.qk_red[hg][qk_seg][7u][lane] = s1[3];
    }
    if constexpr (HG_NTH == 128u) da_bar128(hg);
    else da_bar256(hg);
    if (d_half != 0u) return false;
    s0[0] += sm.qk_red[hg][qk_seg][0u][lane]; s0[1] += sm.qk_red[hg][qk_seg][1u][lane];
    s0[2] += sm.qk_red[hg][qk_seg][2u][lane]; s0[3] += sm.qk_red[hg][qk_seg][3u][lane];
    s1[0] += sm.qk_red[hg][qk_seg][4u][lane]; s1[1] += sm.qk_red[hg][qk_seg][5u][lane];
    s1[2] += sm.qk_red[hg][qk_seg][6u][lane]; s1[3] += sm.qk_red[hg][qk_seg][7u][lane];
    da64_scores_m16(s0, s1, scale2, m16, t, x0, x1, mx0, mx1);
    if (t == 0u) { sm.red[hg][g][qk_seg] = mx0; sm.red[hg][g + 8u][qk_seg] = mx1; }
    da_bar_sub(hg + 5u, HG_NTH >> 1u);
    return true;
}

template <u32 BK, u32 W_CNT = (BK == 64u ? 16u : 8u), typename Smem>
TESSERA_FN bool da32_stage_tile(
    Smem& sm, const DaArgs& a, const Da64State& st, u32 k0, u32 bi,
    u32 warp, u32 lane, u32& mask_lo, u32& mask_hi) {
    u32 vcur = bi & 1u;
    bool has_next = (k0 + BK) < st.ke;
    if (bi != 0u) { attn_cp_wait0(); prim::block_sync(); }
    if (has_next) {
        da64_resolve_w16_bk64<true, BK>(sm, a, st, k0 + BK, warp, lane, vcur ^ 1u);
        if constexpr (BK == 64u && W_CNT == 8u) {
            da64_resolve_w16_bk64<true, 64u>(sm, a, st, k0 + 64u, warp + 8u, lane, vcur ^ 1u);
        }
    }
    mask_lo = __ballot_sync(0xFFFFFFFFu, sm.valid_b[vcur][lane] != 0u);
    if constexpr (BK == 64u) mask_hi = __ballot_sync(0xFFFFFFFFu, sm.valid_b[vcur][32u + lane] != 0u);
    else mask_hi = 0u;
    bool any_v = (mask_lo | mask_hi) != 0u;
    if constexpr (W_CNT == 8u) {
        if (mask_lo != 0u) {
            da64_unpack_nv4_db(sm, warp << 1u, lane, 0u);
            da64_unpack_nv4_db(sm, (warp << 1u) | 1u, lane, 0u);
        }
        if constexpr (BK == 64u) {
            if (mask_hi != 0u) {
                da64_unpack_nv4_db(sm, warp << 1u, lane, 1u);
                da64_unpack_nv4_db(sm, (warp << 1u) | 1u, lane, 1u);
            }
        }
    } else if (any_v) {
        if (mask_lo != 0u) da64_unpack_nv4_half(sm, warp, lane, 0u);
        if (mask_hi != 0u) da64_unpack_nv4_half(sm, warp, lane, 1u);
    }
    prim::block_sync();
    if (has_next) {
        da64_issue_w16_bk64<BK>(sm, a, st, k0 + 2u * BK, warp, lane);
        if constexpr (BK == 64u && W_CNT == 8u) {
            da64_issue_w16_bk64<64u>(sm, a, st, st.ke, warp + 8u, lane);
        }
    }
    return any_v;
}

template <u32 NT_LIM, u32 HB_SHIFT, bool OUT_MX8>
TESSERA_FN void da32_store_epilogue(
    const DaArgs& a, const DaRopeArgs& rp, const float (&o)[NT_LIM][4], u32 gh0, u32 g, u32 t,
    u32 sw, u32 d_base, float old_m0, float old_m1, float tot_l0, float tot_l1) {
    u32 block = blockIdx.x;
    asm volatile("" : "+r"(block));
    u32 rh = block / a.splits, hb_cnt = a.heads >> HB_SHIFT;
    u32 row = rh / hb_cnt, h0 = (rh % hb_cnt) << HB_SHIFT;
    if constexpr (OUT_MX8) {
        da64_store_o_mx8<NT_LIM>(a, rp, o, row, h0, gh0, g, t, sw, d_base, tot_l0, tot_l1);
    } else {
        da64_store_o<NT_LIM>(
            a, rp, o, row, h0, gh0, g, t, sw, block % a.splits, d_base, old_m0, old_m1, tot_l0, tot_l1);
    }
}

template <typename Smem>
TESSERA_FN void da32_bk64_compute(
    Smem& sm, Da64State& st, float (&o)[8][4], u32 mask_lo, u32 mask_hi, u32 hg, u32 gh0,
    u32 sw4, u32 k_half, u32 d_half, u32 k_base_s, u32 k_row, u32 v_base_d0, u32 sb0,
    u32 vr7_16, bool sb_hi2, float scale2, u32 g, u32 t, u32 lane) {
    u32 m16 = (((k_half == 0u) ? mask_lo : mask_hi) >> ((sw4 & 1u) << 4u)) & 0xFFFFu;
    float x0[4], x1[4], mx0, mx1;
    if (da32_qk_scores<256u>(st.q_sa, sm, k_half, st.q_base_s, k_base_s, gh0, k_row, lane,
                             hg, sw4, d_half, m16, scale2, g, t, x0, x1, mx0, mx1)) {
        float c_t;
        u32 psc_pair;
        da64_softmax_bk64(sm, st, x0, x1, hg, g, sw4, k_half, t, c_t, psc_pair);
        if (sw4 == 0u) {
            sm.soft_c[hg][g][t] = c_t;
            if (t < 2u) sm.soft_psc[hg][g + (t << 3u)] = u16(psc_pair);
        }
    }
    da_bar256(hg);
    float4 cc = *reinterpret_cast<const float4*>(&sm.soft_c[hg][g][0]);
    u32 psc_pair = u32(sm.soft_psc[hg][g + ((lane & 1u) << 3u)]);
    da64_rescale_o_half<8u, 0u>(o, cc.x);
    da64_rescale_o_half<8u, 2u>(o, cc.y);
    if (mask_lo != 0u) da64_pv_mma_k32<8u, 0u, 0u>(sm, o, hg, g, t, sb0, vr7_16, v_base_d0, psc_pair, sb_hi2);
    da64_rescale_o_half<8u, 0u>(o, cc.z);
    da64_rescale_o_half<8u, 2u>(o, cc.w);
    if (mask_hi != 0u) da64_pv_mma_k32<8u, 16u, 1u>(sm, o, hg, g, t, sb0, vr7_16, v_base_d0 + 16384u, psc_pair, sb_hi2);
}

template <typename Smem>
TESSERA_FN void da32_softmax_bk32(
    Smem& sm, Da64State& st, const float x0[4], const float x1[4],
    float mx0, float mx1, u32 hg, u32 g, u32 k_seg, u32 t) {
    mx0 = fmaxf(mx0, sm.red[hg][g][k_seg ^ 1u]);
    mx1 = fmaxf(mx1, sm.red[hg][g + 8u][k_seg ^ 1u]);
    float c0, c1, pinv0, pinv1, ps0, ps1;
    u32 psc0, psc1;
    da64_softmax_rescale(mx0, mx1, st, c0, c1, pinv0, pinv1, psc0, psc1);
    da64_pack_p8(sm, x0, x1, st.old_m0, st.old_m1, pinv0, pinv1, hg, g, k_seg, t, ps0, ps1);
    st.old_l0 = st.old_l0 * c0 + ps0;
    st.old_l1 = st.old_l1 * c1 + ps1;
    if (k_seg == 0u && t == 0u) {
        sm.soft_c[hg][g] = c0; sm.soft_c[hg][g + 8u] = c1;
        sm.soft_psc[hg][g] = u8(psc0); sm.soft_psc[hg][g + 8u] = u8(psc1);
    }
}

template <u32 HB_SHIFT, bool OUT_MX8, typename Smem>
TESSERA_FN void da32_finish_bk64(
    Smem& sm, const DaArgs& a, const DaRopeArgs& rp, const Da64State& st,
    const float (&o)[8][4], u32 hg, u32 gh0, u32 sw, u32 sw4, u32 d_half,
    u32 d_base, u32 g, u32 t) {
    if (d_half == 0u && t == 0u) { sm.red[hg][g][sw4] = st.old_l0; sm.red[hg][g + 8u][sw4] = st.old_l1; }
    da_bar256(hg);
    float4 l0 = *reinterpret_cast<const float4*>(&sm.red[hg][g][0]);
    float4 l1 = *reinterpret_cast<const float4*>(&sm.red[hg][g + 8u][0]);
    float tot_l0 = (l0.x + l0.y) + (l0.z + l0.w), tot_l1 = (l1.x + l1.y) + (l1.z + l1.w);
    da32_store_epilogue<8u, HB_SHIFT, OUT_MX8>(
        a, rp, o, gh0, g, t, sw, d_base, st.old_m0, st.old_m1, tot_l0, tot_l1);
}

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_32(const DaArgs& a, const DaRopeArgs& rp, DaMx8Smem32& sm) {
    Da64State st;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (!da32_init<DA64_THREADS, OUT_MX8, 32u, 2u, 4u>(a, rp, sm, st, warp, lane)) return;
    u32 sw = warp & 3u, hg = warp >> 2u, gh0 = hg << 4u;
    u32 d_half = sw >> 1u, k_seg = sw & 1u, g = lane >> 2u, t = lane & 3u, vr7 = lane & 7u;
    u32 k_row = (k_seg << 4u) + ((lane >> 4u) << 3u) + vr7;
    u32 d_base = sw << 7u, sb0 = sw << 2u, vr7_16 = vr7 << 4u;
    u32 k_base_s = u32(__cvta_generic_to_shared(&sm.nope[0][k_row][0]));
    u32 v_base_d = st.v_base_s + d_base;
    float o[16][4] = {};
    float scale2 = a.scale * DA_LOG2E;

    u32 bi = 0u;
    for (u32 k0 = st.ks; k0 < st.ke; k0 += 32u, bi++) {
        u32 mask, unused_hi;
        if (!da32_stage_tile<32u>(sm, a, st, k0, bi, warp, lane, mask, unused_hi)) continue;
        u32 m16 = (mask >> (k_seg << 4u)) & 0xFFFFu;
        float x0[4], x1[4], mx0, mx1;
        if (da32_qk_scores<128u>(st.q_sa, sm, 0u, st.q_base_s, k_base_s, gh0, k_row, lane,
                                 hg, k_seg, d_half, m16, scale2, g, t, x0, x1, mx0, mx1)) {
            da32_softmax_bk32(sm, st, x0, x1, mx0, mx1, hg, g, k_seg, t);
        }
        da_bar128(hg);
        float c0 = sm.soft_c[hg][g], c1 = sm.soft_c[hg][g + 8u];
        u32 sa = u32(sm.soft_psc[hg][g + ((lane & 1u) << 3u)]);
        da64_rescale_o<16u>(o, c0, c1);
        da64_pv_mma_k32<16u, 0u, 0u>(sm, o, hg, g, t, sb0, vr7_16, v_base_d, sa);
    }

    if (d_half == 0u && t == 0u) { sm.red[hg][g][k_seg] = st.old_l0; sm.red[hg][g + 8u][k_seg] = st.old_l1; }
    da_bar128(hg);
    float tot_l0 = sm.red[hg][g][0] + sm.red[hg][g][1], tot_l1 = sm.red[hg][g + 8u][0] + sm.red[hg][g + 8u][1];
    da32_store_epilogue<16u, 5u, OUT_MX8>(a, rp, o, gh0, g, t, sw, d_base, st.old_m0, st.old_m1, tot_l0, tot_l1);
}

template <u32 HB_SHIFT, bool OUT_MX8, typename Smem>
TESSERA_FN void da_tc512_mx8_bk64(const DaArgs& a, const DaRopeArgs& rp, Smem& sm) {
    constexpr u32 NTH = (HB_SHIFT == 5u) ? DA64_W16_THREADS : DA64_THREADS;
    constexpr u32 W_CNT = (HB_SHIFT == 5u) ? 16u : 8u;
    Da64State st;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (!da64_start<NTH, OUT_MX8, HB_SHIFT>(a, st, tid)) return;
    da64_resolve_w16_bk64<false, 64u>(sm, a, st, st.ks, warp, lane, 0u);
    if constexpr (W_CNT == 8u) da64_resolve_w16_bk64<false, 64u>(sm, a, st, st.ks, warp + 8u, lane, 0u);
    __syncwarp();
    da64_issue_w16_bk64<64u>(sm, a, st, st.ks + 64u, warp, lane);
    if constexpr (W_CNT == 8u) da64_issue_w16_bk64<64u>(sm, a, st, st.ke, warp + 8u, lane);
    u32 sw = warp & 7u, hg = (HB_SHIFT == 5u) ? (warp >> 3u) : 0u, gh0 = hg << 4u;
    da64_prep_q_sinks<2u>(a, rp, sm, st, gh0, warp, lane, lane >> 2u, lane & 3u, sw);
    u32 d_half = sw >> 2u, sw4 = sw & 3u, k_half = sw4 >> 1u;
    u32 g = lane >> 2u, t = lane & 3u, vr7 = lane & 7u;
    u32 k_row = ((sw4 & 1u) << 4u) + ((lane >> 4u) << 3u) + vr7;
    u32 d_base = sw << 6u, sb0 = (sw & ~1u) << 1u;
    bool sb_hi2 = (sw & 1u) != 0u;
    u32 vr7_16 = (((sw & 1u) << 2u) ^ vr7) << 4u;
    u32 k_base_s = u32(__cvta_generic_to_shared(&sm.nope[k_half][k_row][0]));
    u32 v_base_d0 = st.v_base_s + ((sw >> 1u) << 7u);
    float o[8][4] = {};
    float scale2 = a.scale * DA_LOG2E;

    u32 bi = 0u;
    for (u32 k0 = st.ks; k0 < st.ke; k0 += 64u, bi++) {
        u32 mask_lo, mask_hi;
        if (!da32_stage_tile<64u, W_CNT>(sm, a, st, k0, bi, warp, lane, mask_lo, mask_hi)) continue;
        da32_bk64_compute(sm, st, o, mask_lo, mask_hi, hg, gh0, sw4, k_half, d_half,
                          k_base_s, k_row, v_base_d0, sb0, vr7_16, sb_hi2, scale2, g, t, lane);
    }

    da32_finish_bk64<HB_SHIFT, OUT_MX8>(sm, a, rp, st, o, hg, gh0, sw, sw4, d_half, d_base, g, t);
}

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_32_w16(const DaArgs& a, const DaRopeArgs& rp, DaMx8Smem32W16& sm) {
    da_tc512_mx8_bk64<5u, OUT_MX8>(a, rp, sm);
}

#else

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_32(const DaArgs&, const DaRopeArgs&, DaMx8Smem32&) {}
template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_32_w16(const DaArgs&, const DaRopeArgs&, DaMx8Smem32W16&) {}

#endif

}  // namespace

#endif
