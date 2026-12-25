// Blackwell 64-head/CTA MXFP8 DualAttend kernels for NVFP4 KV.
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DA64_THREADS = DA_THREADS;
constexpr u32 DA64_SMEM_B = 71u * 1024u;
constexpr u32 DA64_W16_THREADS = 512u;
constexpr u32 DA64_W16_SMEM_B = 92u * 1024u;
#ifndef DA64_MIN_BLOCKS
#define DA64_MIN_BLOCKS 1
#endif

struct alignas(128) DaMx8Smem64 {
    u8 q[64u][DA_D];
    u8 nope[1u][32u][DA_D];
    u32 raw[2u][32u][76u];
    u16 p8[4u][16u][16u];
    float red[4u][16u][2u];
    alignas(16) u8 kv_sc[16u];
    u8 q_sc[64u][16u];
    u8 valid_b[2u][32u];
};
static_assert(sizeof(DaMx8Smem64) <= DA64_SMEM_B, "da64 smem");

struct alignas(128) DaMx8Smem64W16 {
    u8 q[64u][DA_D];
    u8 nope[2u][32u][DA_D];
    u32 raw[64u][76u];
    u16 p8[4u][16u][32u];
    alignas(16) float red[4u][16u][4u];
    alignas(16) u8 kv_sc[2u][16u];
    u8 q_sc[64u][16u];
    u8 valid_b[2u][64u];
    alignas(16) u64 rp_next[64u];
};
static_assert(sizeof(DaMx8Smem64W16) <= DA64_W16_SMEM_B, "da64 w16 smem");

struct DaRopeArgs {
    const void *cos_buf, *sin_buf;
    u32 flags, cos_off;
};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

TESSERA_FN float da64_ld_cs1(const void* p, u64 off, u32 bf16) {
    return bf16 ? __uint_as_float(u32(static_cast<const u16*>(p)[off]) << 16u)
                : static_cast<const float*>(p)[off];
}

TESSERA_FN void da64_ldm4(u32 d[4], u32 addr, u32 off) {
    if (off == 0u) attn_ldm_x4_s<0u>(d, addr);
    else if (off == 128u) attn_ldm_x4_s<128u>(d, addr);
    else if (off == 256u) attn_ldm_x4_s<256u>(d, addr);
    else asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+384];"
                      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}

TESSERA_FN float2 da64_ld_cs2(const void* p, u64 off, u32 bf16) {
    if (bf16 != 0u) {
        u32 raw = *reinterpret_cast<const u32*>(static_cast<const u16*>(p) + off);
        return make_float2(__uint_as_float(raw << 16u), __uint_as_float(raw & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float2*>(static_cast<const float*>(p) + off);
}

TESSERA_FN float4 da64_rot4(float4 v, float2 c, float2 s, float sign) {
    return make_float4(
        fmaf(sign * s.x, v.y, v.x * c.x), fmaf(-sign * s.x, v.x, v.y * c.x),
        fmaf(sign * s.y, v.w, v.z * c.y), fmaf(-sign * s.y, v.z, v.w * c.y));
}

TESSERA_FN void da64_ldm_b8t(u32 d[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0,%1,%2,%3}, [%4];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}
TESSERA_FN float4 da64_rot_o4(
    const DaRopeArgs& rp, u64 cs_row, u32 po, u32 c_b, u32 s_b, float4 v) {
    float2 co = make_float2(da64_ld_cs1(rp.cos_buf, cs_row + po, c_b),
                            da64_ld_cs1(rp.cos_buf, cs_row + po + 4u, c_b));
    float2 so = make_float2(da64_ld_cs1(rp.sin_buf, cs_row + po, s_b),
                            da64_ld_cs1(rp.sin_buf, cs_row + po + 4u, s_b));
    return da64_rot4(v, co, so, 1.0f);
}
TESSERA_FN void da64_st_bf4(void* out, u64 base, u32 d0, u32 t, float4 v) {
    u32 p0 = mma::f32x2_to_bf16x2(v.x, v.y), p1 = mma::f32x2_to_bf16x2(v.z, v.w);
    u32 peer = __shfl_xor_sync(0xFFFFFFFFu, (t & 1u) ? p0 : p1, 1u, 4);
    u32 off = ((t & 1u) << 3u) | ((t & 2u) << 1u);
    *reinterpret_cast<uint2*>(static_cast<u16*>(out) + base + d0 + off) =
        (t & 1u) ? make_uint2(peer, p1) : make_uint2(p0, peer);
}
TESSERA_FN void da64_st_fp8(u8* dst, u32 d0, u32 t, float4 v, float qi) {
    u32 p0 = mma::f2_e4m3x2(v.x * qi, v.y * qi), p1 = mma::f2_e4m3x2(v.z * qi, v.w * qi);
    u32 peer = __shfl_xor_sync(0xFFFFFFFFu, (t & 1u) ? p0 : p1, 1u, 4);
    u32 off = ((t & 1u) << 3u) | ((t & 2u) << 1u);
    *reinterpret_cast<u32*>(dst + d0 + off) =
        (t & 1u) ? (peer | (p1 << 16u)) : (p0 | (peer << 16u));
}

template <u32 HPW, typename Smem>
TESSERA_FN void da64_quant_q(
    const DaArgs& a, const DaRopeArgs& rp, Smem& sm, u32 row, u32 h0,
    u32 warp, u32 g, u32 t) {
    u64 qb = u64(row) * a.heads * u64(DA_D);
    bool fuse_q = (rp.flags & 1u) != 0u, q_bf16 = (a.q_fmt == 1u);
    u32 c_bf16 = (rp.flags >> 2u) & 1u, s_bf16 = (rp.flags >> 3u) & 1u;
    u64 cs_row = u64(rp.cos_off + row) * 32ull;
    float2 q_ca = make_float2(1.0f, 1.0f), q_sa = make_float2(0.0f, 0.0f);
    float2 q_cb = q_ca, q_sb = q_sa;
    if (fuse_q && g >= 6u) {
        u32 pa = ((g - 6u) << 4u) + (t << 2u);
        q_ca = da64_ld_cs2(rp.cos_buf, cs_row + pa, c_bf16); q_sa = da64_ld_cs2(rp.sin_buf, cs_row + pa, s_bf16);
        q_cb = da64_ld_cs2(rp.cos_buf, cs_row + pa + 2u, c_bf16); q_sb = da64_ld_cs2(rp.sin_buf, cs_row + pa + 2u, s_bf16);
    }
    const u16* q_u16 = static_cast<const u16*>(a.q);
#pragma unroll
    for (u32 hi = 0u; hi < HPW; hi++) {
        u32 lh = warp * HPW + hi, h7 = lh & 7u;
        u64 qr = qb + u64(h0 + lh) * u64(DA_D);
#pragma unroll
        for (u32 half = 0u; half < 2u; half++) {
            u32 st = (half << 3u) + g, off = (st << 5u) + (t << 3u), ch0 = st << 1u;
            float4 va, vb;
            if (q_bf16) {
                uint4 rw = *reinterpret_cast<const uint4*>(q_u16 + qr + off);
                va = make_float4(__uint_as_float(rw.x << 16u), __uint_as_float(rw.x & 0xFFFF0000u),
                                 __uint_as_float(rw.y << 16u), __uint_as_float(rw.y & 0xFFFF0000u));
                vb = make_float4(__uint_as_float(rw.z << 16u), __uint_as_float(rw.z & 0xFFFF0000u),
                                 __uint_as_float(rw.w << 16u), __uint_as_float(rw.w & 0xFFFF0000u));
            } else {
                va = da_ld_q4(a.q, qr + off, a.q_fmt); vb = da_ld_q4(a.q, qr + off + 4u, a.q_fmt);
            }
            if (fuse_q && half == 1u && g >= 6u) {
                va = da64_rot4(va, q_ca, q_sa, -1.0f); vb = da64_rot4(vb, q_cb, q_sb, -1.0f);
            }
            float inv;
            u32 sc = mla_max4_scale(va, vb, inv);
            u32 dst_o = (((ch0 | (t >> 1u)) ^ h7) << 4u) + ((t & 1u) << 3u);
            *reinterpret_cast<uint2*>(&sm.q[lh][dst_o]) = make_uint2(mla_pack4_fp8(va, inv), mla_pack4_fp8(vb, inv));
            if (t == 0u) sm.q_sc[lh][st] = u8(sc);
        }
    }
    prim::block_sync();
}

template <u32 NT_LIM>
TESSERA_FN void da64_rescale_o(float (&o)[NT_LIM][4], float c0, float c1) {
    if (__any_sync(0xFFFFFFFFu, c0 != 1.0f || c1 != 1.0f)) {
#pragma unroll
        for (u32 nt = 0u; nt < NT_LIM; nt++) {
            o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1;
        }
    }
}

TESSERA_FN u32 da64_kv_sc4(const DaMx8Smem64& sm, u32, u32 idx) { return *reinterpret_cast<const u32*>(&sm.kv_sc[idx]); }
TESSERA_FN u32 da64_kv_sc4(const DaMx8Smem64W16& sm, u32 half, u32 idx) { return *reinterpret_cast<const u32*>(&sm.kv_sc[half][idx]); }

template <u32 NT_LIM, u32 P_OFF, u32 HALF, typename Smem>
TESSERA_FN void da64_pv_mma_k32(
    const Smem& sm, float (&o)[NT_LIM][4], u32 hg, u32 g, u32 t,
    u32 sb0, u32 vr7_16, u32 v_base_d, u32 sa) {
    u32 pa[4] = {
        *reinterpret_cast<const u32*>(&sm.p8[hg][g][P_OFF + (t << 1u)]),
        *reinterpret_cast<const u32*>(&sm.p8[hg][g + 8u][P_OFF + (t << 1u)]),
        *reinterpret_cast<const u32*>(&sm.p8[hg][g][P_OFF + 8u + (t << 1u)]),
        *reinterpret_cast<const u32*>(&sm.p8[hg][g + 8u][P_OFF + 8u + (t << 1u)]),
    };
    u32 vb_lo = da64_kv_sc4(sm, HALF, sb0);
    u32 vb_hi = (NT_LIM > 16u) ? da64_kv_sc4(sm, HALF, sb0 + 4u) : 0u;
    u32 raw[4], raw_n[4];
    da64_ldm_b8t(raw, v_base_d + vr7_16);
#pragma unroll
    for (u32 nt = 0u; nt < NT_LIM; nt += 2u) {
        if (nt + 2u < NT_LIM) {
            u32 nxt = nt + 2u, addr = v_base_d + ((nxt & 16u) << 3u) + (((nxt & 14u) << 3u) ^ vr7_16);
            da64_ldm_b8t(raw_n, addr);
        }
        u32 vb = (nt < 16u) ? vb_lo : vb_hi;
        u32 b0[2] = {raw[0], raw[2]}, b1[2] = {raw[1], raw[3]};
        mma::mma_mx8(o[nt], pa, b0, sa, vb, u16(HALF), u16((nt >> 2u) & 3u));
        mma::mma_mx8(o[nt + 1u], pa, b1, sa, vb, u16(HALF), u16((nt >> 2u) & 3u));
        if (nt + 2u < NT_LIM) { raw[0] = raw_n[0]; raw[1] = raw_n[1]; raw[2] = raw_n[2]; raw[3] = raw_n[3]; }
    }
}

template <u32 NT_LIM>
TESSERA_FN void da64_store_o(
    const DaArgs& a, const DaRopeArgs& rp, const float (&o)[NT_LIM][4], u32 row, u32 h0,
    u32 gh0, u32 g, u32 t, u32 sw, u32 sp, u32 d_base, float old_m0, float old_m1,
    float tot_l0, float tot_l1) {
    u32 ofmt = (a.splits == 1u) ? a.out_fmt : 0u;
    u64 l0 = u64(row) * a.heads + h0 + gh0 + g, l1 = l0 + 8u;
    if (a.splits > 1u && sw == 0u && t == 0u) {
        u64 pb0 = (l0 * a.splits + sp) * u64(DA_STRIDE), pb1 = (l1 * a.splits + sp) * u64(DA_STRIDE);
        da_st_f(a.out, pb0 + DA_D, old_m0, 0u); da_st_f(a.out, pb0 + DA_D + 1u, tot_l0, 0u);
        da_st_f(a.out, pb1 + DA_D, old_m1, 0u); da_st_f(a.out, pb1 + DA_D + 1u, tot_l1, 0u);
    }
    float inv0 = (a.splits == 1u && da_live(tot_l0)) ? (1.0f / tot_l0) : 1.0f;
    float inv1 = (a.splits == 1u && da_live(tot_l1)) ? (1.0f / tot_l1) : 1.0f;
    u64 ob0 = (a.splits == 1u) ? (l0 * DA_D) : ((l0 * a.splits + sp) * DA_STRIDE);
    u64 ob1 = (a.splits == 1u) ? (l1 * DA_D) : ((l1 * a.splits + sp) * DA_STRIDE);
    bool fuse_o = (rp.flags & 2u) != 0u;
    u32 c_bf16 = (rp.flags >> 2u) & 1u, s_bf16 = (rp.flags >> 3u) & 1u;
    u64 cs_row = u64(rp.cos_off + row) * 32ull;
#pragma unroll
    for (u32 nt = 0u; nt < NT_LIM; nt += 2u) {
        u32 d0 = d_base + nt * 8u, c0 = d0 + (t << 1u);
        float4 vo0 = make_float4(o[nt][0] * inv0, o[nt][1] * inv0, o[nt + 1u][0] * inv0, o[nt + 1u][1] * inv0);
        float4 vo1 = make_float4(o[nt][2] * inv1, o[nt][3] * inv1, o[nt + 1u][2] * inv1, o[nt + 1u][3] * inv1);
        if (fuse_o && d0 >= 448u) {
            u32 po = ((d0 - 448u) >> 1u) + t;
            vo0 = da64_rot_o4(rp, cs_row, po, c_bf16, s_bf16, vo0);
            vo1 = da64_rot_o4(rp, cs_row, po, c_bf16, s_bf16, vo1);
        }
        if (ofmt == 1u) { da64_st_bf4(a.out, ob0, d0, t, vo0); da64_st_bf4(a.out, ob1, d0, t, vo1); }
        else {
            da_st2(a.out, ob0 + c0, vo0.x, vo0.y, ofmt); da_st2(a.out, ob0 + c0 + 8u, vo0.z, vo0.w, ofmt);
            da_st2(a.out, ob1 + c0, vo1.x, vo1.y, ofmt); da_st2(a.out, ob1 + c0 + 8u, vo1.z, vo1.w, ofmt);
        }
    }
}

template <u32 NTH>
TESSERA_FN void da64_zero_mx8(const DaArgs& a, u32 row, u32 h0, u32 tid) {
    u8* row_p = static_cast<u8*>(a.out) + u64(row) * u64(a.heads) * 528ull;
    u32* d_p = reinterpret_cast<u32*>(row_p + u64(h0) * 512ull);
    for (u32 i = tid; i < 64u * 128u; i += NTH) d_p[i] = 0u;
    u32* s_p = reinterpret_cast<u32*>(row_p + u64(a.heads) * 512ull + u64(h0) * 16ull);
    for (u32 i = tid; i < 64u * 4u; i += NTH) s_p[i] = 0x7F7F7F7Fu;
}

template <u32 NT_LIM>
TESSERA_FN void da64_store_o_mx8(
    const DaArgs& a, const DaRopeArgs& rp, const float (&o)[NT_LIM][4], u32 row, u32 h0,
    u32 gh0, u32 g, u32 t, u32 sw, u32 d_base, float tot_l0, float tot_l1) {
    float inv0 = da_live(tot_l0) ? (1.0f / tot_l0) : 1.0f;
    float inv1 = da_live(tot_l1) ? (1.0f / tot_l1) : 1.0f;
    u8* row_p = static_cast<u8*>(a.out) + u64(row) * u64(a.heads) * 528ull;
    u32 lh0 = h0 + gh0 + g, lh1 = lh0 + 8u;
    u8 *d0_p = row_p + u64(lh0) * 512ull, *d1_p = row_p + u64(lh1) * 512ull;
    bool fuse_o = (rp.flags & 2u) != 0u;
    u32 c_bf16 = (rp.flags >> 2u) & 1u, s_bf16 = (rp.flags >> 3u) & 1u;
    u64 cs_row = u64(rp.cos_off + row) * 32ull;
    u32 sc0_pk[NT_LIM >> 4u] = {}, sc1_pk[NT_LIM >> 4u] = {};
#pragma unroll
    for (u32 bi = 0u; bi < (NT_LIM >> 2u); bi++) {
        u32 nt = bi << 2u, d0 = d_base + nt * 8u;
        auto rot_st = [&](u8* dp, float4 va, float4 vb) -> u32 {
            if (fuse_o && d0 >= 448u) {
                u32 po = ((d0 - 448u) >> 1u) + t;
                va = da64_rot_o4(rp, cs_row, po, c_bf16, s_bf16, va);
                vb = da64_rot_o4(rp, cs_row, po + 8u, c_bf16, s_bf16, vb);
            }
            float qi;
            u32 s = mla_max4_scale(va, vb, qi) & 0xFFu;
            da64_st_fp8(dp, d0, t, va, qi); da64_st_fp8(dp, d0 + 16u, t, vb, qi);
            return s;
        };
        u32 s0 = rot_st(
            d0_p, make_float4(o[nt][0] * inv0, o[nt][1] * inv0, o[nt + 1u][0] * inv0, o[nt + 1u][1] * inv0),
            make_float4(o[nt + 2u][0] * inv0, o[nt + 2u][1] * inv0, o[nt + 3u][0] * inv0, o[nt + 3u][1] * inv0));
        u32 s1 = rot_st(
            d1_p, make_float4(o[nt][2] * inv1, o[nt][3] * inv1, o[nt + 1u][2] * inv1, o[nt + 1u][3] * inv1),
            make_float4(o[nt + 2u][2] * inv1, o[nt + 2u][3] * inv1, o[nt + 3u][2] * inv1, o[nt + 3u][3] * inv1));
        sc0_pk[bi >> 2u] |= s0 << ((bi & 3u) << 3u);
        sc1_pk[bi >> 2u] |= s1 << ((bi & 3u) << 3u);
    }
    if (t == 0u) {
        u32* s0_p = reinterpret_cast<u32*>(row_p + u64(a.heads) * 512ull + u64(lh0) * 16ull);
        u32* s1_p = reinterpret_cast<u32*>(row_p + u64(a.heads) * 512ull + u64(lh1) * 16ull);
        u32 sw_w = sw * (NT_LIM >> 4u);
#pragma unroll
        for (u32 w = 0u; w < (NT_LIM >> 4u); w++) {
            s0_p[sw_w + w] = sc0_pk[w];
            s1_p[sw_w + w] = sc1_pk[w];
        }
    }
}

TESSERA_FN void da_bar64(u32 hg) { asm volatile("bar.sync %0, 64;" :: "r"(hg + 1u) : "memory"); }
TESSERA_FN void da_bar128(u32 hg) { asm volatile("bar.sync %0, 128;" :: "r"(hg + 1u) : "memory"); }

struct Da64State {
    u32 sp, h0, row, s, lo, n_swa, klen, ks, ke;
    u32 q_sa[4], q_base_s, v_base_s, has_o;
    float old_m0, old_m1, old_l0, old_l1;
};

TESSERA_FN bool da64_init_row(const DaArgs& a, Da64State& st, bool& in_bounds) {
    u32 hb_cnt = a.heads >> 6u;
    st.sp = blockIdx.x % a.splits;
    u32 rh = blockIdx.x / a.splits;
    st.h0 = (rh % hb_cnt) << 6u;
    st.row = rh / hb_cnt;
    u32 limit = (a.ragged != 0u) ? a.rows : (a.seqs * a.live_ctx);
    in_bounds = (st.row < limit);
    if (!in_bounds) return false;
    st.s = (a.ragged != 0u) ? a.slots[st.row] : (st.row / a.live_ctx);
    u32 p = (a.ragged != 0u) ? a.positions[st.row] : (st.row % a.live_ctx);
    bool valid_row = (a.ragged == 0u) || (st.s < a.seqs && p < a.live_ctx);
    st.lo = (valid_row && p + 1u > a.window) ? (p + 1u - a.window) : 0u;
    st.n_swa = valid_row ? (p + 1u - st.lo) : 0u;
    st.klen = valid_row ? ((p + 1u) / a.ratio) : 0u;
    u32 eff_topk = (st.klen == 0u) ? 0u : ((a.packed_ids != 0u) ? min(a.topk, st.klen) : a.topk);
    st.ks = 0u; st.ke = 0u;
    da_span(valid_row ? (st.n_swa + eff_topk) : 0u, a.splits, st.sp, st.ks, st.ke);
    return valid_row && (st.ks < st.ke);
}

template <u32 HPW, typename Smem>
TESSERA_FN void da64_prep_q_sinks(
    const DaArgs& a, const DaRopeArgs& rp, Smem& sm, Da64State& st,
    u32 gh0, u32 warp, u32 lane, u32 g, u32 t, u32 sw) {
    da64_quant_q<HPW>(a, rp, sm, st.row, st.h0, warp, g, t);
    const u32* qsc_p = reinterpret_cast<const u32*>(&sm.q_sc[gh0 + g + ((lane & 1u) << 3u)][0]);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) st.q_sa[i] = qsc_p[i];
    float sv0 = (a.splits == 1u) ? a.sinks[st.h0 + gh0 + g] : attn_neg_inf();
    float sv1 = (a.splits == 1u) ? a.sinks[st.h0 + gh0 + g + 8u] : attn_neg_inf();
    bool h0 = (a.splits == 1u) && !da_ninf(sv0);
    bool h1 = (a.splits == 1u) && !da_ninf(sv1);
    st.has_o = (h0 ? 1u : 0u) | (h1 ? 2u : 0u);
    st.old_m0 = h0 ? (sv0 * DA_LOG2E) : attn_neg_inf();
    st.old_m1 = h1 ? (sv1 * DA_LOG2E) : attn_neg_inf();
    st.old_l0 = (sw == 0u && h0) ? 1.0f : 0.0f;
    st.old_l1 = (sw == 0u && h1) ? 1.0f : 0.0f;
    st.q_base_s = u32(__cvta_generic_to_shared(&sm.q[gh0 + (lane & 15u)][0]));
    st.v_base_s = u32(__cvta_generic_to_shared(&sm.nope[0][lane][0]));
}

TESSERA_FN void da64_softmax_rescale(
    float mx0, float mx1, Da64State& st,
    float& c0, float& c1, float& pinv0, float& pinv1, u32& psc0, u32& psc1) {
    float nm0 = fmaxf(st.old_m0, mx0), nm1 = fmaxf(st.old_m1, mx1);
    c0 = (st.has_o & 1u) ? ((nm0 > st.old_m0) ? attn_exp2(st.old_m0 - nm0) : 1.0f) : 0.0f;
    c1 = (st.has_o & 2u) ? ((nm1 > st.old_m1) ? attn_exp2(st.old_m1 - nm1) : 1.0f) : 0.0f;
    st.has_o |= ((mx0 > attn_neg_inf()) ? 1u : 0u) | ((mx1 > attn_neg_inf()) ? 2u : 0u);
    st.old_m0 = nm0; st.old_m1 = nm1;
    psc0 = mma::mx_scale((mx0 >= nm0) ? 1.0f : attn_exp2(mx0 - nm0), pinv0);
    psc1 = mma::mx_scale((mx1 >= nm1) ? 1.0f : attn_exp2(mx1 - nm1), pinv1);
}

TESSERA_FN void da64_resolve_w16_bk64(
    DaMx8Smem64W16& sm, const DaArgs& a, const Da64State& st,
    u32 k0, u32 warp, u32 lane, u32 vbuf) {
    u32 kt = (k0 < st.ke) ? min(st.ke - k0, 64u) : 0u;
    if (lane < 4u) {
        u32 idx = (warp << 2u) + lane;
        u64 id_base = u64(st.row) * u64(a.id_stride);
        const u8* kp = a.swa;
        u64 kb = 0ull;
        u32 kf = 0u;
        bool ok = (idx < kt) && da_resolve_key(a, st.s, st.lo, st.n_swa, st.klen, id_base, k0 + idx, kp, kb, kf);
        sm.valid_b[vbuf][idx] = ok ? 1u : 0u;
        sm.rp_next[idx] = ok ? reinterpret_cast<u64>(kp + (kb >> 4u) * 9ull) : 0ull;
    }
}

TESSERA_FN void da64_issue_w16_bk64(DaMx8Smem64W16& sm, const DaArgs& a, u32 warp, u32 lane) {
    u32 base_r = warp << 2u;
    if ((((u32(reinterpret_cast<u64>(a.swa)) | u32(reinterpret_cast<u64>(a.comp))) & 15u)
         | (a.cd & 255u)) == 0u) {
        if (lane < 18u) {
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                const u8* rj = reinterpret_cast<const u8*>(sm.rp_next[base_r + j]);
                attn_cp_async16(&sm.raw[base_r + j][lane << 2u],
                                rj ? (rj + (lane << 4u)) : a.swa,
                                rj ? 16u : 0u);
            }
        }
    } else {
#pragma unroll 1
        for (u32 j = 0u; j < 4u; j++) {
            const u8* rj = reinterpret_cast<const u8*>(sm.rp_next[base_r + j]);
            u32* dst = sm.raw[base_r + j];
            if (!rj) {
                if (lane < 18u) attn_cp_async16(&dst[lane << 2u], a.swa, 0u);
            } else if ((reinterpret_cast<u64>(rj) & 15ull) == 0ull) {
                if (lane < 18u) attn_cp_async16(&dst[lane << 2u], rj + (lane << 4u), 16u);
            } else {
                u8* out_b = reinterpret_cast<u8*>(dst) + lane * 9u;
                const u8* in_b = rj + lane * 9u;
#pragma unroll 1
                for (u32 b = 0u; b < 9u; b++) out_b[b] = __ldg(in_b + b);
            }
        }
    }
    attn_cp_commit();
}

TESSERA_FN void da64_stage_w16_bk64(
    DaMx8Smem64W16& sm, const DaArgs& a, const Da64State& st,
    u32 k0, u32 warp, u32 lane, u32 vbuf) {
    da64_resolve_w16_bk64(sm, a, st, k0, warp, lane, vbuf);
    __syncwarp();
    da64_issue_w16_bk64(sm, a, warp, lane);
}

TESSERA_FN void da64_unpack_nv4_half(
    DaMx8Smem64W16& sm, u32 warp, u32 lane, u32 mask, u32 half) {
    u32 db = warp, r = (half << 5u) + lane, bo0 = db * 18u, wi = bo0 >> 2u;
    bool odd = (db & 1u) != 0u;
    bool valid = ((mask >> lane) & 1u) != 0u;
    u32 w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u, mx = 0u, sp = 0u;
    const u32* rw = sm.raw[r];
    if (valid) {
        if ((wi & 1u) == 0u) {
            uint2 a0 = *reinterpret_cast<const uint2*>(rw + wi), a1 = *reinterpret_cast<const uint2*>(rw + wi + 2u);
            w0 = a0.x; w1 = a0.y; w2 = a1.x; w3 = a1.y; w4 = rw[wi + 4u];
        } else {
            w0 = rw[wi];
            uint2 a0 = *reinterpret_cast<const uint2*>(rw + wi + 1u), a1 = *reinterpret_cast<const uint2*>(rw + wi + 3u);
            w1 = a0.x; w2 = a0.y; w3 = a1.x; w4 = a1.y;
        }
        u32 s0 = odd ? ((w0 >> 16u) & 0xFFu) : (w0 & 0xFFu);
        u32 s1 = odd ? (w2 >> 24u) : ((w2 >> 8u) & 0xFFu);
        sp = s0 | (s1 << 8u);
        mx = max((s0 < 0x7Fu) ? s0 : 0u, (s1 < 0x7Fu) ? s1 : 0u);
    }
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(mx) : "r"(mx));
    float inv;
    u32 sc_b = mma::mx_scale(6.0f * mma::e4m3_to_f32(mx), inv);
    if (lane == 0u) sm.kv_sc[half][db] = u8(sc_b);
    u32 ch0 = db << 1u, r7 = lane & 7u;
    u32 off0 = (ch0 ^ r7) << 4u, off1 = ((ch0 | 1u) ^ r7) << 4u;
    if (!valid) {
        *reinterpret_cast<uint4*>(&sm.nope[half][lane][off0]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sm.nope[half][lane][off1]) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    u32 lo0, hi0, lo1, hi1;
    if (!odd) {
        lo0 = __funnelshift_r(w0, w1, 8u);
        hi0 = __funnelshift_r(w1, w2, 8u);
        lo1 = __funnelshift_r(w2, w3, 16u);
        hi1 = __funnelshift_r(w3, w4, 16u);
    } else {
        lo0 = __funnelshift_r(w0, w1, 24u);
        hi0 = __funnelshift_r(w1, w2, 24u);
        lo1 = w3;
        hi1 = w4;
    }
    float2 sc2 = mma::e4m3x2_to_f32x2(sp);
    float s0f = sc2.x * inv, s1f = sc2.y * inv;
    u32 se0 = 0u, se1 = 0u;
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(se0) : "f"(s0f));
    asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(se1) : "f"(s1f));
#endif
    uint2 p00 = da_pack8_e2m1(lo0, se0, s0f);
    uint2 p01 = da_pack8_e2m1(hi0, se0, s0f);
    uint2 p10 = da_pack8_e2m1(lo1, se1, s1f);
    uint2 p11 = da_pack8_e2m1(hi1, se1, s1f);
    *reinterpret_cast<uint4*>(&sm.nope[half][lane][off0]) = make_uint4(p00.x, p00.y, p01.x, p01.y);
    *reinterpret_cast<uint4*>(&sm.nope[half][lane][off1]) = make_uint4(p10.x, p10.y, p11.x, p11.y);
}

template <typename Smem>
TESSERA_FN void da64_qk_k16(
    const u32 q_sa[4], const Smem& sm, u32 k_half, u32 q_base_s, u32 k_base_s,
    u32 gh0, u32 k_row, u32 lane, float s0[4], float s1[4]) {
    u32 q_ch = lane >> 4u, qr7 = (gh0 + (lane & 15u)) & 7u;
    u32 k_ch = (lane >> 3u) & 1u, kr7 = k_row & 7u;
    u32 qa_p0 = q_base_s + ((q_ch ^ qr7) << 4u), ka_p0 = k_base_s + ((k_ch ^ kr7) << 4u);
    u32 qa[4], qan[4], kw[4], kwn[4], kv_sc = 0u;
    da64_ldm4(qa, qa_p0, 0u);
    da64_ldm4(kw, ka_p0, 0u);
#pragma unroll
    for (u32 kst = 0u; kst < 16u; kst++) {
        if ((kst & 3u) == 0u) kv_sc = da64_kv_sc4(sm, k_half, kst);
        if (kst + 1u < 16u) {
            u32 nst = kst + 1u, off = (nst >> 2u) << 7u, x = (nst & 3u) << 5u;
            da64_ldm4(qan, qa_p0 ^ x, off);
            da64_ldm4(kwn, ka_p0 ^ x, off);
        }
        u32 b0[2] = {kw[0], kw[1]}, b1[2] = {kw[2], kw[3]};
        mma::mma_mx8(s0, qa, b0, q_sa[kst >> 2u], kv_sc, u16(kst & 3u), u16(kst & 3u));
        mma::mma_mx8(s1, qa, b1, q_sa[kst >> 2u], kv_sc, u16(kst & 3u), u16(kst & 3u));
        if (kst + 1u < 16u) {
            qa[0] = qan[0]; qa[1] = qan[1]; qa[2] = qan[2]; qa[3] = qan[3];
            kw[0] = kwn[0]; kw[1] = kwn[1]; kw[2] = kwn[2]; kw[3] = kwn[3];
        }
    }
}

TESSERA_FN void da64_scores_m16(
    const float s0[4], const float s1[4], float scale2, u32 m16, u32 t,
    float x0[4], float x1[4], float& mx0, float& mx1) {
    x0[0] = s0[0] * scale2; x0[1] = s0[1] * scale2;
    x1[0] = s0[2] * scale2; x1[1] = s0[3] * scale2;
    x0[2] = s1[0] * scale2; x0[3] = s1[1] * scale2;
    x1[2] = s1[2] * scale2; x1[3] = s1[3] * scale2;
    if (m16 != 0xFFFFu) {
        if (!((m16 >> (t << 1u)) & 1u)) { x0[0] = attn_neg_inf(); x1[0] = attn_neg_inf(); }
        if (!((m16 >> ((t << 1u) + 1u)) & 1u)) { x0[1] = attn_neg_inf(); x1[1] = attn_neg_inf(); }
        if (!((m16 >> (8u + (t << 1u))) & 1u)) { x0[2] = attn_neg_inf(); x1[2] = attn_neg_inf(); }
        if (!((m16 >> (9u + (t << 1u))) & 1u)) { x0[3] = attn_neg_inf(); x1[3] = attn_neg_inf(); }
    }
    mx0 = fmaxf(fmaxf(x0[0], x0[1]), fmaxf(x0[2], x0[3]));
    mx1 = fmaxf(fmaxf(x1[0], x1[1]), fmaxf(x1[2], x1[3]));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1u, 4));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2u, 4));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1u, 4));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2u, 4));
}

template <typename Smem>
TESSERA_FN void da64_pack_p8(
    Smem& sm, const float x0[4], const float x1[4],
    float m0, float m1, float pinv0, float pinv1,
    u32 hg, u32 g, u32 sw, u32 t, float& ps0, float& ps1) {
    float p00 = (x0[0] > attn_neg_inf()) ? attn_exp2(x0[0] - m0) : 0.0f, p01 = (x0[1] > attn_neg_inf()) ? attn_exp2(x0[1] - m0) : 0.0f;
    float p02 = (x0[2] > attn_neg_inf()) ? attn_exp2(x0[2] - m0) : 0.0f, p03 = (x0[3] > attn_neg_inf()) ? attn_exp2(x0[3] - m0) : 0.0f;
    float p10 = (x1[0] > attn_neg_inf()) ? attn_exp2(x1[0] - m1) : 0.0f, p11 = (x1[1] > attn_neg_inf()) ? attn_exp2(x1[1] - m1) : 0.0f;
    float p12 = (x1[2] > attn_neg_inf()) ? attn_exp2(x1[2] - m1) : 0.0f, p13 = (x1[3] > attn_neg_inf()) ? attn_exp2(x1[3] - m1) : 0.0f;
    u32 pb = sw << 3u;
    sm.p8[hg][g][pb + t] = mma::f2_e4m3x2(p00 * pinv0, p01 * pinv0);
    sm.p8[hg][g][pb + 4u + t] = mma::f2_e4m3x2(p02 * pinv0, p03 * pinv0);
    sm.p8[hg][g + 8u][pb + t] = mma::f2_e4m3x2(p10 * pinv1, p11 * pinv1);
    sm.p8[hg][g + 8u][pb + 4u + t] = mma::f2_e4m3x2(p12 * pinv1, p13 * pinv1);
    ps0 = (p00 + p01) + (p02 + p03); ps1 = (p10 + p11) + (p12 + p13);
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1u, 4); ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2u, 4);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1u, 4); ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2u, 4);
}

template <u32 NTH, bool OUT_MX8>
TESSERA_FN bool da64_start(const DaArgs& a, Da64State& st, u32 tid) {
    bool in_bounds = false;
    if (da64_init_row(a, st, in_bounds)) return true;
    if (in_bounds) {
        if constexpr (OUT_MX8) da64_zero_mx8<NTH>(a, st.row, st.h0, tid);
        else if (tid < DA_THREADS) da_mx8_zero<64u>(a, st.row, st.h0, st.sp, tid);
    }
    return false;
}

template <u32 NTH, bool OUT_MX8, u32 SW_BITS, u32 Q_ROWS, typename Smem>
TESSERA_FN bool da64_init(
    const DaArgs& a, const DaRopeArgs& rp, Smem& sm, Da64State& st, u32 warp, u32 lane) {
    if (!da64_start<NTH, OUT_MX8>(a, st, threadIdx.x)) return false;
    if constexpr (SW_BITS == 1u) {
        u64 id_base = u64(st.row) * u64(a.id_stride);
        da_mx8_stage<4u>(sm, a, st.s, st.lo, st.n_swa, st.klen, id_base, st.ks, st.ke, warp, lane, 0u);
    } else {
        da64_stage_w16_bk64(sm, a, st, st.ks, warp, lane, 0u);
    }
    u32 sw = warp & ((1u << SW_BITS) - 1u), gh0 = (warp >> SW_BITS) << 4u;
    da64_prep_q_sinks<Q_ROWS>(a, rp, sm, st, gh0, warp, lane, lane >> 2u, lane & 3u, sw);
    return true;
}

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_64(const DaArgs& a, const DaRopeArgs& rp, DaMx8Smem64& sm) {
    Da64State st;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (!da64_init<DA64_THREADS, OUT_MX8, 1u, 8u>(a, rp, sm, st, warp, lane)) return;
    u64 id_base = u64(st.row) * u64(a.id_stride);
    u32 g = lane >> 2u, t = lane & 3u;
    u32 hg = warp >> 1u, sw = warp & 1u, gh0 = hg << 4u;

    float o[32][4] = {};
    float scale2 = a.scale * DA_LOG2E;
    u32 k_row = (sw << 4u) + ((lane >> 4u) << 3u) + (lane & 7u);
    u32 d_base = sw << 8u, sb0 = sw << 3u, vr7_16 = (lane & 7u) << 4u;
    u32 k_base_s = u32(__cvta_generic_to_shared(&sm.nope[0][k_row][0]));
    u32 v_base_d = st.v_base_s + d_base;

    u32 bi = 0u;
    for (u32 k0 = st.ks; k0 < st.ke; k0 += 32u, bi++) {
        u32 vcur = bi & 1u;
        attn_cp_wait0();
        prim::block_sync();
        u32 mask = __ballot_sync(0xFFFFFFFFu, sm.valid_b[vcur][lane] != 0u);
        if (k0 + 32u < st.ke) {
            da_mx8_stage<4u>(
                sm, a, st.s, st.lo, st.n_swa, st.klen, id_base, k0 + 32u, st.ke, warp, lane,
                vcur ^ 1u);
        }
        if (mask == 0u) continue;
        da_mx8_unpack_nv4(sm, tid, mask, vcur);
        prim::block_sync();

        float s0[4] = {}, s1[4] = {};
        u32 m16 = (mask >> (sw << 4u)) & 0xFFFFu;
        da64_qk_k16(st.q_sa, sm, 0u, st.q_base_s, k_base_s, gh0, k_row, lane, s0, s1);
        float x0[4], x1[4], mx0, mx1;
        da64_scores_m16(s0, s1, scale2, m16, t, x0, x1, mx0, mx1);
        if (t == 0u) {
            sm.red[hg][g][sw] = mx0;
            sm.red[hg][g + 8u][sw] = mx1;
        }
        da_bar64(hg);
        mx0 = fmaxf(mx0, sm.red[hg][g][sw ^ 1u]);
        mx1 = fmaxf(mx1, sm.red[hg][g + 8u][sw ^ 1u]);

        float c0, c1, pinv0, pinv1, ps0, ps1;
        u32 psc0, psc1;
        da64_softmax_rescale(mx0, mx1, st, c0, c1, pinv0, pinv1, psc0, psc1);
        da64_pack_p8(sm, x0, x1, st.old_m0, st.old_m1, pinv0, pinv1, hg, g, sw, t, ps0, ps1);
        st.old_l0 = st.old_l0 * c0 + ps0;
        st.old_l1 = st.old_l1 * c1 + ps1;

        da_bar64(hg);
        da64_rescale_o<32u>(o, c0, c1);
        da64_pv_mma_k32<32u, 0u, 0u>(
            sm, o, hg, g, t, sb0, vr7_16, v_base_d, (lane & 1u) ? psc1 : psc0);
    }

    if (t == 0u) { sm.red[hg][g][sw] = st.old_l0; sm.red[hg][g + 8u][sw] = st.old_l1; }
    da_bar64(hg);
    float tot_l0 = sm.red[hg][g][0] + sm.red[hg][g][1], tot_l1 = sm.red[hg][g + 8u][0] + sm.red[hg][g + 8u][1];
    if constexpr (OUT_MX8) da64_store_o_mx8<32u>(a, rp, o, st.row, st.h0, gh0, g, t, sw, d_base, tot_l0, tot_l1);
    else da64_store_o<32u>(a, rp, o, st.row, st.h0, gh0, g, t, sw, st.sp, d_base, st.old_m0, st.old_m1, tot_l0, tot_l1);
}

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_64_w16(const DaArgs& a, const DaRopeArgs& rp, DaMx8Smem64W16& sm) {
    Da64State st;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (!da64_init<DA64_W16_THREADS, OUT_MX8, 2u, 4u>(a, rp, sm, st, warp, lane)) return;
    u32 sw = warp & 3u, hg = warp >> 2u, gh0 = hg << 4u, k_half = sw >> 1u;
    u32 g = lane >> 2u, t = lane & 3u, vr7 = lane & 7u;
    u32 k_row = ((sw & 1u) << 4u) + ((lane >> 4u) << 3u) + vr7;
    u32 d_base = sw << 7u, sb0 = sw << 2u;
    u32 k_base_s = u32(__cvta_generic_to_shared(&sm.nope[k_half][k_row][0]));
    u32 v_base_d0 = st.v_base_s + d_base;
    float o[16][4] = {};
    float scale2 = a.scale * DA_LOG2E;

    u32 bi = 0u;
    for (u32 k0 = st.ks; k0 < st.ke; k0 += 64u, bi++) {
        u32 vcur = bi & 1u;
        bool has_next = (k0 + 64u) < st.ke;
        if (has_next) da64_resolve_w16_bk64(sm, a, st, k0 + 64u, warp, lane, vcur ^ 1u);
        attn_cp_wait0();
        prim::block_sync();
        u32 mask_lo = __ballot_sync(0xFFFFFFFFu, sm.valid_b[vcur][lane] != 0u);
        u32 mask_hi = __ballot_sync(0xFFFFFFFFu, sm.valid_b[vcur][32u + lane] != 0u);
        bool any_v = (mask_lo | mask_hi) != 0u;
        if (any_v) {
            if (mask_lo != 0u) da64_unpack_nv4_half(sm, warp, lane, mask_lo, 0u);
            if (mask_hi != 0u) da64_unpack_nv4_half(sm, warp, lane, mask_hi, 1u);
            prim::block_sync();
        }
        if (has_next) da64_issue_w16_bk64(sm, a, warp, lane);
        if (!any_v) { prim::block_sync(); continue; }

        float s0[4] = {}, s1[4] = {};
        u32 m16 = (((k_half == 0u) ? mask_lo : mask_hi) >> ((sw & 1u) << 4u)) & 0xFFFFu;
        if (m16 != 0u) {
            da64_qk_k16(st.q_sa, sm, k_half, st.q_base_s, k_base_s, gh0, k_row, lane, s0, s1);
        }
        float x0[4], x1[4], mx0, mx1;
        da64_scores_m16(s0, s1, scale2, m16, t, x0, x1, mx0, mx1);
        if (t == 0u) {
            sm.red[hg][g][sw] = mx0;
            sm.red[hg][g + 8u][sw] = mx1;
        }
        da_bar128(hg);
        float4 r0 = *reinterpret_cast<const float4*>(&sm.red[hg][g][0]);
        float4 r1 = *reinterpret_cast<const float4*>(&sm.red[hg][g + 8u][0]);
        float mx0_lo = fmaxf(r0.x, r0.y), mx0_hi = fmaxf(r0.z, r0.w);
        float mx1_lo = fmaxf(r1.x, r1.y), mx1_hi = fmaxf(r1.z, r1.w);

        // Sequential 32-key updates match BK=32 E4M3 quantization bit-for-bit.
        float c0_lo, c1_lo, pinv0_lo, pinv1_lo;
        u32 psc0_lo, psc1_lo;
        da64_softmax_rescale(mx0_lo, mx1_lo, st, c0_lo, c1_lo, pinv0_lo, pinv1_lo, psc0_lo, psc1_lo);
        float nm0_lo = st.old_m0, nm1_lo = st.old_m1;
        float c0_hi, c1_hi, pinv0_hi, pinv1_hi;
        u32 psc0_hi, psc1_hi;
        da64_softmax_rescale(mx0_hi, mx1_hi, st, c0_hi, c1_hi, pinv0_hi, pinv1_hi, psc0_hi, psc1_hi);

        u32 psc_pair = ((lane & 1u) ? psc1_lo : psc0_lo)
            | (((lane & 1u) ? psc1_hi : psc0_hi) << 8u);
        float m_use0 = (k_half == 0u) ? nm0_lo : st.old_m0;
        float m_use1 = (k_half == 0u) ? nm1_lo : st.old_m1;
        float pinv0 = (k_half == 0u) ? pinv0_lo : pinv0_hi;
        float pinv1 = (k_half == 0u) ? pinv1_lo : pinv1_hi;
        float ps0, ps1;
        da64_pack_p8(sm, x0, x1, m_use0, m_use1, pinv0, pinv1, hg, g, sw, t, ps0, ps1);
        if (k_half == 0u) {
            st.old_l0 = (st.old_l0 * c0_lo + ps0) * c0_hi;
            st.old_l1 = (st.old_l1 * c1_lo + ps1) * c1_hi;
        } else {
            st.old_l0 = st.old_l0 * (c0_lo * c0_hi) + ps0;
            st.old_l1 = st.old_l1 * (c1_lo * c1_hi) + ps1;
        }

        da_bar128(hg);
        da64_rescale_o<16u>(o, c0_lo, c1_lo);
        if (mask_lo != 0u) da64_pv_mma_k32<16u, 0u, 0u>(sm, o, hg, g, t, sb0, vr7 << 4u, v_base_d0, psc_pair);
        da64_rescale_o<16u>(o, c0_hi, c1_hi);
        if (mask_hi != 0u) da64_pv_mma_k32<16u, 16u, 1u>(sm, o, hg, g, t, sb0, vr7 << 4u, v_base_d0 + 16384u, psc_pair);
    }

    if (t == 0u) { sm.red[hg][g][sw] = st.old_l0; sm.red[hg][g + 8u][sw] = st.old_l1; }
    da_bar128(hg);
    float4 l0 = *reinterpret_cast<const float4*>(&sm.red[hg][g][0]);
    float4 l1 = *reinterpret_cast<const float4*>(&sm.red[hg][g + 8u][0]);
    float tot_l0 = (l0.x + l0.y) + (l0.z + l0.w), tot_l1 = (l1.x + l1.y) + (l1.z + l1.w);
    // An opaque block index frees row/h0 registers in the loop.
    u32 block = blockIdx.x;
    asm volatile("" : "+r"(block));
    u32 rh = block / a.splits, hb_cnt = a.heads >> 6u;
    if constexpr (OUT_MX8) da64_store_o_mx8<16u>(a, rp, o, rh / hb_cnt, (rh % hb_cnt) << 6u, gh0, g, t, sw, d_base, tot_l0, tot_l1);
    else da64_store_o<16u>(a, rp, o, rh / hb_cnt, (rh % hb_cnt) << 6u, gh0, g, t, sw, block % a.splits, d_base, st.old_m0, st.old_m1, tot_l0, tot_l1);
}

#else

template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_64(const DaArgs&, const DaRopeArgs&, DaMx8Smem64&) {}
template <bool OUT_MX8 = false>
TESSERA_FN void da_tc512_mx8_64_w16(const DaArgs&, const DaRopeArgs&, DaMx8Smem64W16&) {}

#endif

}  // namespace

#endif
