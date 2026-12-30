// TP=4 16-head/CTA DualAttend MXFP8 variants (BK=32 and BK=64).
#if defined(TESSERA_CUDA)
namespace {

enum : u32 {
    DA16_SMEM_B = 43u * 1024u,
    DA16_W16_SMEM_B = 68u * 1024u,
    DA16_MIN_BLOCKS = 2u,
    DA16_W16_MIN_BLOCKS = 1u,
};

struct alignas(128) DaMx8Smem16 {
    u8 q[16u][DA_D];
    u8 nope[1u][32u][DA_D];
    u32 raw[32u][76u];
    float qk_red[2u][3u][8u][32u];
    u16 p8[1u][16u][16u];
    alignas(16) float red[1u][16u][2u];
    alignas(16) float soft_c[1u][16u];
    alignas(16) u8 soft_psc[1u][16u];
    u8 q_sc[16u][16u];
    alignas(16) u64 rp_next[32u];
    alignas(16) u32 ids_buf[32u];
    u8 valid_b[2u][32u];
    alignas(16) u8 kv_sc[1u][16u];
};
using DaMx8Smem16W16 = DaMx8SmemT<16u, 1u, 2u, 64u, 4u, float[1u][8u][4u], u16>;
static_assert(sizeof(DaMx8Smem16) <= DA16_SMEM_B, "da16 smem");
static_assert(sizeof(DaMx8Smem16W16) <= DA16_W16_SMEM_B, "da16 w16 smem");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

TESSERA_FN u32 da64_kv_sc4(const DaMx8Smem16& sm, u32 half, u32 idx) {
    return *reinterpret_cast<const u32*>(&sm.kv_sc[half][idx]);
}

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_16(const DaArgs& a, const DaRopeArgs& rp, DaMx8Smem16& sm) {
    Da64State st;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (!da64_start<DA64_THREADS, OUT_MX8, 4u>(a, st, tid)) return;
    da64_stage_w16_bk64<32u>(sm, a, st, st.ks, warp, lane, 0u);
    da64_prep_q_sinks<2u>(a, rp, sm, st, 0u, warp, lane, lane >> 2u, lane & 3u, warp);
    u32 d_q = warp >> 1u, k_seg = warp & 1u, g = lane >> 2u, t = lane & 3u, vr7 = lane & 7u;
    u32 k_row = (k_seg << 4u) + ((lane >> 4u) << 3u) + vr7;
    u32 d_base = warp << 6u, sb0 = (warp & ~1u) << 1u;
    bool sb_hi2 = (warp & 1u) != 0u;
    u32 vr7_16 = (((warp & 1u) << 2u) ^ vr7) << 4u;
    u32 k_base_s = u32(__cvta_generic_to_shared(&sm.nope[0][k_row][0]));
    u32 v_base_d = st.v_base_s + ((warp >> 1u) << 7u);
    float o[8][4] = {};
    float scale2 = a.scale * DA_LOG2E;

    u32 bi = 0u;
    for (u32 k0 = st.ks; k0 < st.ke; k0 += 32u, bi++) {
        u32 mask, unused_hi;
        if (!da32_stage_tile<32u>(sm, a, st, k0, bi, warp, lane, mask, unused_hi)) continue;
        u32 m16 = (mask >> (k_seg << 4u)) & 0xFFFFu;
        float s0[4] = {}, s1[4] = {};
        if (m16 != 0u) {
            if (d_q == 0u) da64_qk_k16<0u, 4u>(st.q_sa, sm, 0u, st.q_base_s, k_base_s, 0u, k_row, lane, s0, s1);
            else if (d_q == 1u) da64_qk_k16<4u, 8u>(st.q_sa, sm, 0u, st.q_base_s, k_base_s, 0u, k_row, lane, s0, s1);
            else if (d_q == 2u) da64_qk_k16<8u, 12u>(st.q_sa, sm, 0u, st.q_base_s, k_base_s, 0u, k_row, lane, s0, s1);
            else da64_qk_k16<12u, 16u>(st.q_sa, sm, 0u, st.q_base_s, k_base_s, 0u, k_row, lane, s0, s1);
        }
        if (d_q != 0u) {
            u32 slot = d_q - 1u;
            sm.qk_red[k_seg][slot][0u][lane] = s0[0]; sm.qk_red[k_seg][slot][1u][lane] = s0[1];
            sm.qk_red[k_seg][slot][2u][lane] = s0[2]; sm.qk_red[k_seg][slot][3u][lane] = s0[3];
            sm.qk_red[k_seg][slot][4u][lane] = s1[0]; sm.qk_red[k_seg][slot][5u][lane] = s1[1];
            sm.qk_red[k_seg][slot][6u][lane] = s1[2]; sm.qk_red[k_seg][slot][7u][lane] = s1[3];
        }
        prim::block_sync();
        if (d_q == 0u) {
#pragma unroll
            for (u32 slot = 0u; slot < 3u; slot++) {
                s0[0] += sm.qk_red[k_seg][slot][0u][lane]; s0[1] += sm.qk_red[k_seg][slot][1u][lane];
                s0[2] += sm.qk_red[k_seg][slot][2u][lane]; s0[3] += sm.qk_red[k_seg][slot][3u][lane];
                s1[0] += sm.qk_red[k_seg][slot][4u][lane]; s1[1] += sm.qk_red[k_seg][slot][5u][lane];
                s1[2] += sm.qk_red[k_seg][slot][6u][lane]; s1[3] += sm.qk_red[k_seg][slot][7u][lane];
            }
            float x0[4], x1[4], mx0, mx1;
            da64_scores_m16(s0, s1, scale2, m16, t, x0, x1, mx0, mx1);
            if (t == 0u) { sm.red[0u][g][k_seg] = mx0; sm.red[0u][g + 8u][k_seg] = mx1; }
            da_bar64(0u);
            da32_softmax_bk32(sm, st, x0, x1, mx0, mx1, 0u, g, k_seg, t);
        }
        prim::block_sync();
        float c0 = sm.soft_c[0u][g], c1 = sm.soft_c[0u][g + 8u];
        u32 sa = u32(sm.soft_psc[0u][g + ((lane & 1u) << 3u)]);
        da64_rescale_o<8u>(o, c0, c1);
        da64_pv_mma_k32<8u, 0u, 0u>(sm, o, 0u, g, t, sb0, vr7_16, v_base_d, sa, sb_hi2);
    }

    if (d_q == 0u && t == 0u) { sm.red[0u][g][k_seg] = st.old_l0; sm.red[0u][g + 8u][k_seg] = st.old_l1; }
    prim::block_sync();
    float tot_l0 = sm.red[0u][g][0] + sm.red[0u][g][1], tot_l1 = sm.red[0u][g + 8u][0] + sm.red[0u][g + 8u][1];
    da32_store_epilogue<8u, 4u, OUT_MX8>(a, rp, o, 0u, g, t, warp, d_base, st.old_m0, st.old_m1, tot_l0, tot_l1);
}

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_16_w16(const DaArgs& a, const DaRopeArgs& rp, DaMx8Smem16W16& sm) {
    da_tc512_mx8_bk64<4u, OUT_MX8>(a, rp, sm);
}

#else

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_16(const DaArgs&, const DaRopeArgs&, DaMx8Smem16&) {}
template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_16_w16(const DaArgs&, const DaRopeArgs&, DaMx8Smem16W16&) {}

#endif

}  // namespace

#endif
