// Fused single-pass online-threshold NVFP4 sparse indexer for sm_120+.
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DSI_FUSED_THREADS = 512u;

#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
constexpr u32 DSI_FUSED_ROWS = 16u;
constexpr u32 DSI_FUSED_FFLUSH = 2368u;
constexpr u32 DSI_FUSED_FCAP = 2624u;
constexpr u32 DSI_FUSED_CFLUSH = 2528u;
constexpr u32 DSI_FUSED_CCAP = 2568u;
constexpr u32 DSI_FUSED_PIGGY = 1024u;
constexpr u32 DSI_FUSED_SMEM = 18432u;

struct alignas(16) DsIdxMergeSmem {
    u32 pick[DS_IDX_MAX_PICK];
    u32 scan[DSI_FUSED_ROWS];
    u32 tb, gt, cnt_gt, ok_f;
};

struct alignas(16) DsIdxFusedSmem {
    DsIdxNvf4Stage st[2];
    DsIdxMergeSmem m;
    u64* part_out;
    u32 my_klen[DSI_FUSED_ROWS], my_slot[DSI_FUSED_ROWS], max_klen, same_slot, cur_slot, c_lim;
    u32 f_pend[DSI_FUSED_ROWS], c_pend[DSI_FUSED_ROWS], f_cut[DSI_FUSED_ROWS], c_cut[DSI_FUSED_ROWS];
    u32 grp, r0, nr, pass, k_start, k_end, part_row_u64;
};
static_assert(sizeof(DsIdxFusedSmem) <= DSI_FUSED_SMEM, "fused smem");

TESSERA_FN u32 dsi_fused_stride(u32 topk, u32 ctopk) {
    u32 f = (topk + 1u) + DSI_FUSED_FCAP;
    u32 c = (ctopk > 0u) ? ((ctopk + 1u) + DSI_FUSED_CCAP) : 0u;
    return f + c;
}

TESSERA_FN u32 dsi_fused_part_stride(u32 topk, u32 ctopk) {
    return (topk + 1u) + ((ctopk > 0u) ? (ctopk + 1u) : 0u);
}

TESSERA_FN bool dsi_fused_ord(float v, bool in_rng, u32& ord) {
    u32 b = __float_as_uint(v);
    bool ok = in_rng && ((b & 0x7FFFFFFFu) <= 0x7F800000u) && (b != 0xFF800000u);
    u32 mask = u32(static_cast<int>(b) >> 31) | 0x80000000u;
    ord = ok ? (b ^ mask) : 0u;
    return ok;
}

struct DsiKPrefAl8 { uint2 v, vt; };

TESSERA_FN DsiKPrefAl8 dsi_pref_k_nvf4_al8(
    const u8* k_base, u32 c, u32 lane, u32 tok, bool ok_in,
    const u32* pt_slot, u32 ratio, u32 pshift, u32 pmask, u32 row_bytes, u64 dense_base) {
    u32 src = lane & 24u, lo = 0u, hi = 0u;
    if (c == 0u && ok_in) {
        u32 pos = tok * ratio;
        u64 prow = (pshift == 0u)
            ? (dense_base + u64(pos))
            : ((u64(__ldg(&pt_slot[pos >> pshift]) & 0x3FFFFFFFu) << pshift) | u64(pos & pmask));
        u64 addr = reinterpret_cast<u64>(k_base + prow * u64(row_bytes));
        lo = u32(addr); hi = u32(addr >> 32u);
    }
    u64 addr = u64(__shfl_sync(0xFFFFFFFFu, lo, src))
        | (u64(__shfl_sync(0xFFFFFFFFu, hi, src)) << 32u);
    uint2 v = make_uint2(0u, 0u), vt = make_uint2(0u, 0u);
    if (addr != 0ull) {
        const uint2* rp = reinterpret_cast<const uint2*>(addr);
        v = __ldg(rp + c);
        if (c == 7u) vt = __ldg(rp + 8u);
    }
    return {v, vt};
}

TESSERA_FN void dsi_commit_k_nvf4_al8(
    const DsiKPrefAl8& pf, bool ok, DsIdxNvf4Stage& st, u32 kr, u32 c) {
    u32 nl = (c < 7u) ? ((threadIdx.x & 24u) + c + 1u) : (threadIdx.x & 31u);
    u32 nx = __shfl_sync(0xFFFFFFFFu, pf.v.x, nl), ny = __shfl_sync(0xFFFFFFFFu, pf.v.y, nl);
    if (c == 7u) { nx = pf.vt.x; ny = pf.vt.y; }
    u32 w0 = (c < 4u) ? pf.v.x : pf.v.y;
    u32 w1 = (c < 4u) ? pf.v.y : nx;
    u32 w2 = (c < 4u) ? nx : ny;
    u32 sh = (c & 3u) << 3u;
    u32 p0 = sh ? __funnelshift_r(w0, w1, sh) : w0;
    u32 p1 = sh ? __funnelshift_r(w1, w2, sh) : w1;
    u32 p2 = sh ? (w2 >> sh) : w2;
    u32 sb = p0 & 0xFFu;
    u32 blo = __funnelshift_r(p0, p1, 8u);
    u32 bhi = __funnelshift_r(p1, p2, 8u);
    u32 cw = (c ^ (kr & 6u)) << 1u;
    *reinterpret_cast<uint2*>(&st.k[kr][cw]) = make_uint2(blo, bhi);
    st.ksc[kr][c] = u8((ok && sb < 0x7Fu) ? sb : 0u);
}

TESSERA_FN void dsi_nvf4_dot8_step(
    const DsiNvf4QReg& qr, const u32 b[4], uint2 ks, float out2[2]) {
    float s0[4] = {}, s1[4] = {};
    dsi_mma_nvf4(s0, qr.qa0[0][0], b, qr.qs[0][0][0], ks.x);
    dsi_mma_nvf4(s1, qr.qa0[1][0], b, qr.qs[0][1][0], ks.x);
    dsi_mma_nvf4(s0, qr.qa0[0][1], b + 2u, qr.qs[0][0][1], ks.y);
    dsi_mma_nvf4(s1, qr.qa0[1][1], b + 2u, qr.qs[0][1][1], ks.y);
    dsi_mma_nvf4(s0, qr.qa1[0][0], b, qr.qs[1][0][0], ks.x);
    dsi_mma_nvf4(s1, qr.qa1[1][0], b, qr.qs[1][1][0], ks.x);
    dsi_mma_nvf4(s0, qr.qa1[0][1], b + 2u, qr.qs[1][0][1], ks.y);
    dsi_mma_nvf4(s1, qr.qa1[1][1], b + 2u, qr.qs[1][1][1], ks.y);
    dsi_nvf4_finish(s0, s1, qr, out2);
}

TESSERA_FN void dsi_nvf4_pair_pipe(
    const DsIdxNvf4Stage& st, const DsiNvf4QReg& qr, u32 rg, u32 lane, float& w0, float& w1) {
    u32 r_ld = lane & 7u, c = ((lane >> 3u) << 2u) ^ ((lane & 6u) << 1u);
    u32 b_cur[4], b_nxt[4];
    mma::ldmatrix_x4(b_cur, &st.k[r_ld][c]);
    uint2 k_cur = *reinterpret_cast<const uint2*>(st.ksc[rg]);
    bool hi1 = (rg & 1u) != 0u, hi2 = (rg & 2u) != 0u, hi4 = (rg & 4u) != 0u;
    float q00 = 0.0f, q01 = 0.0f, q10 = 0.0f, q11 = 0.0f;
#pragma unroll 1
    for (u32 pr = 0u; pr < 2u; pr++) {
        u32 base = pr << 5u;
        mma::ldmatrix_x4(b_nxt, &st.k[base + 8u + r_ld][c]);
        uint2 k_nxt = *reinterpret_cast<const uint2*>(st.ksc[base + 8u + rg]);
        float a0[2];
        dsi_nvf4_dot8_step(qr, b_cur, k_cur, a0);
        mma::ldmatrix_x4(b_cur, &st.k[base + 16u + r_ld][c]);
        k_cur = *reinterpret_cast<const uint2*>(st.ksc[base + 16u + rg]);
        float b0[2];
        dsi_nvf4_dot8_step(qr, b_nxt, k_nxt, b0);
        float p00 = (hi1 ? b0[0] : a0[0]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? a0[0] : b0[0], 4u);
        float p01 = (hi1 ? b0[1] : a0[1]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? a0[1] : b0[1], 4u);

        mma::ldmatrix_x4(b_nxt, &st.k[base + 24u + r_ld][c]);
        k_nxt = *reinterpret_cast<const uint2*>(st.ksc[base + 24u + rg]);
        float a1[2];
        dsi_nvf4_dot8_step(qr, b_cur, k_cur, a1);
        if (pr == 0u) {
            mma::ldmatrix_x4(b_cur, &st.k[32u + r_ld][c]);
            k_cur = *reinterpret_cast<const uint2*>(st.ksc[32u + rg]);
        }
        float b1[2];
        dsi_nvf4_dot8_step(qr, b_nxt, k_nxt, b1);
        float p10 = (hi1 ? b1[0] : a1[0]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? a1[0] : b1[0], 4u);
        float p11 = (hi1 ? b1[1] : a1[1]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? a1[1] : b1[1], 4u);

        float t0 = (hi2 ? p10 : p00) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p00 : p10, 8u);
        float t1 = (hi2 ? p11 : p01) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p01 : p11, 8u);
        if (pr == 0u) { q00 = t0; q01 = t1; } else { q10 = t0; q11 = t1; }
    }
    w0 = (hi4 ? q10 : q00) + __shfl_xor_sync(0xFFFFFFFFu, hi4 ? q00 : q10, 16u);
    w1 = (hi4 ? q11 : q01) + __shfl_xor_sync(0xFFFFFFFFu, hi4 ? q01 : q11, 16u);
}

TESSERA_FN void dsi_fused_fine(
    float w0, float w1, u32 lj0, u32 kc0, u32 my_klen, u32 my_end, u32 topk, u32 lane,
    u64* row_p, u32& f_cut, u32& fc_cnt,
    u32& o0_o, u32& o1_o, bool& ok0_o, bool& ok1_o) {
    u32 kc1 = kc0 + 1u;
    u32 o0, o1;
    bool ok0 = dsi_fused_ord(w0, kc0 < my_end, o0);
    bool ok1 = dsi_fused_ord(w1, kc1 < my_end, o1);
    o0_o = o0; o1_o = o1; ok0_o = ok0; ok1_o = ok1;
    if (my_klen <= topk) return;
    u32 lkc0 = lj0 + (lane << 1u), lkc1 = lkc0 + 1u;
    if (lj0 < topk) {
        u32 mn = 0xFFFFFFFFu;
        if (lkc0 < topk) {
            row_p[lkc0] = ok0 ? ((u64(~o0) << 32u) | u64(kc0)) : 0xFFFFFFFFFFFFFFFFull;
            mn = min(mn, ok0 ? o0 : 0u);
        }
        if (lkc1 < topk) {
            row_p[lkc1] = ok1 ? ((u64(~o1) << 32u) | u64(kc1)) : 0xFFFFFFFFFFFFFFFFull;
            mn = min(mn, ok1 ? o1 : 0u);
        }
#pragma unroll
        for (u32 o = 16u; o > 0u; o >>= 1u) mn = min(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, o));
        f_cut = min(f_cut, mn);
        if (lj0 + 64u <= topk) return;
    }
    bool h0 = ok0 && (lkc0 >= topk) && (o0 > f_cut);
    bool h1 = ok1 && (lkc1 >= topk) && (o1 > f_cut);
    if (__any_sync(0xFFFFFFFFu, h0 || h1)) {
        u32 m0 = __ballot_sync(0xFFFFFFFFu, h0);
        u32 m1 = __ballot_sync(0xFFFFFFFFu, h1);
        u64* f_sv = row_p + u64(topk + 1u);
        u32 f_cnt = fc_cnt & 0xFFFFu, lm = (1u << lane) - 1u;
        if (h0) f_sv[f_cnt + __popc(m0 & lm)] = (u64(~o0) << 32u) | u64(kc0);
        f_cnt += __popc(m0);
        if (h1) f_sv[f_cnt + __popc(m1 & lm)] = (u64(~o1) << 32u) | u64(kc1);
        fc_cnt += __popc(m0) + __popc(m1);
    }
}

TESSERA_FN void dsi_fused_blk(
    u32 o0, u32 o1, bool ok0, bool ok1, u32 j0, u32 lj0, u32 my_klen, u32 my_end, u32 topk,
    u32 ctopk, u32 lane, u64* row_p, u32& c_cut, u32& fc_cnt) {
    u32 my_nblk = (my_klen + 7u) >> 3u;
    if (my_nblk <= ctopk) return;
    u32 my_b_end = (my_end + 7u) >> 3u;
    u32 bmx = max(ok0 ? o0 : 0u, ok1 ? o1 : 0u);
    bmx = max(bmx, __shfl_xor_sync(0xFFFFFFFFu, bmx, 1u));
    bmx = max(bmx, __shfl_xor_sync(0xFFFFFFFFu, bmx, 2u));
    u32 b_base = j0 >> 3u, b = b_base + (lane >> 2u);
    u32 lb_base = lj0 >> 3u, lb = lb_base + (lane >> 2u);
    bool own = (lane & 3u) == 0u;
    if (own && b + 1u == my_nblk) bmx = 0xFF800000u;
    bool b_ok = own && (b < my_b_end) && (bmx > 0u);
    u32 c_off = topk + 1u + DSI_FUSED_FCAP;
    if (lb_base < ctopk) {
        u64* c_st = row_p + u64(c_off);
        u32 mn = 0xFFFFFFFFu;
        if (own && lb < ctopk) {
            c_st[lb] = b_ok ? ((u64(~bmx) << 32u) | u64(b)) : 0xFFFFFFFFFFFFFFFFull;
            mn = b_ok ? bmx : 0u;
        }
#pragma unroll
        for (u32 o = 16u; o > 0u; o >>= 1u) mn = min(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, o));
        c_cut = min(c_cut, mn);
        if (lb_base + 8u <= ctopk) return;
    }
    bool ch = b_ok && (lb >= ctopk) && (bmx > c_cut);
    if (__any_sync(0xFFFFFFFFu, ch)) {
        u32 cm = __ballot_sync(0xFFFFFFFFu, ch);
        u64* c_sv = row_p + u64(c_off + ctopk + 1u);
        u32 c_cnt = fc_cnt >> 16u;
        u32 pos = c_cnt + __popc(cm & ((1u << lane) - 1u));
        if (ch) c_sv[pos] = (u64(~bmx) << 32u) | u64(b);
        fc_cnt += __popc(cm) << 16u;
    }
}

TESSERA_FN void dsi_fused_flush(
    DsIdxFusedSmem& sm, u64* cta_buf, u32 topk, u32 ctopk, u32 row_u64,
    u32 tid, u32 warp, u32 lane, bool active,
    u32& f_cut, u32& c_cut, u32& fc_cnt) {
    u32 f_cnt = fc_cnt & 0xFFFFu, c_cnt = fc_cnt >> 16u;
    if (lane == 0u) {
        sm.f_pend[warp] = (active && f_cnt >= DSI_FUSED_PIGGY) ? f_cnt : 0u;
        sm.c_pend[warp] = (active && c_cnt >= DSI_FUSED_PIGGY) ? c_cnt : 0u;
    }
    prim::block_sync();
    u32 nr = sm.nr, c_off = topk + 1u + DSI_FUSED_FCAP;
    for (u32 w = 0u; w < nr; w++) {
        u64* wp = cta_buf + u64(w) * u64(row_u64);
        for (u32 kind = 0u; kind < 2u; kind++) {
            u32 pend = (kind == 0u) ? sm.f_pend[w] : sm.c_pend[w];
            if (pend == 0u) continue;
            u32 k = (kind == 0u) ? topk : ctopk;
            u64* st = (kind == 0u) ? wp : (wp + u64(c_off));
            dsi_radix_replace<1u, DSI_FUSED_THREADS>(
                st, k, st + u64(k + 1u), pend, false, nullptr, tid, sm.m, sm.m.pick, DS_IDX_MAX_PICK);
            if (tid == 0u) {
                u64 ck = st[k];
                u32 cut = (ck == 0xFFFFFFFFFFFFFFFFull) ? 0u : ~u32(ck >> 32u);
                if (kind == 0u) sm.f_cut[w] = cut; else sm.c_cut[w] = cut;
            }
        }
    }
    prim::block_sync();
    if (sm.f_pend[warp] > 0u) { f_cut = sm.f_cut[warp]; fc_cnt &= 0xFFFF0000u; }
    if (sm.c_pend[warp] > 0u) { c_cut = sm.c_cut[warp]; fc_cnt &= 0x0000FFFFu; }
}

TESSERA_FN void dsi_fused_emit(
    DsIdxFusedSmem& sm, u64* cta_buf, u32* out, u32 live_rows,
    u32 topk, u32 ctopk, u32 row_u64, u32 tid, u32 warp, u32 lane, u32 fc_cnt) {
    if (lane == 0u) { sm.f_pend[warp] = fc_cnt & 0xFFFFu; sm.c_pend[warp] = fc_cnt >> 16u; }
    prim::block_sync();
    u32 r0 = sm.r0, nr = sm.nr, out_w = topk + ctopk, c_off = topk + 1u + DSI_FUSED_FCAP;
    for (u32 w = 0u; w < nr; w++) {
        u32 m = r0 + w;
        if (m >= live_rows) continue;
        u32* base_dst = out + u64(m) * u64(out_w);
        u32 klen = sm.my_klen[w];
        if (klen == 0u) {
            for (u32 i = tid; i < out_w; i += DSI_FUSED_THREADS) base_dst[i] = 0xFFFFFFFFu;
            prim::block_sync();
            continue;
        }
        u64* wp = cta_buf + u64(w) * u64(row_u64);
        for (u32 kind = 0u; kind < (ctopk > 0u ? 2u : 1u); kind++) {
            u32 k = (kind == 0u) ? topk : ctopk;
            u32 n_avail = (kind == 0u) ? klen : ((klen + 7u) >> 3u);
            u32* dst = (kind == 0u) ? base_dst : (base_dst + topk);
            u64* st = (kind == 0u) ? wp : (wp + u64(c_off));
            u32 pend = (kind == 0u) ? sm.f_pend[w] : sm.c_pend[w];
            if (n_avail <= k) {
                for (u32 i = tid; i < k; i += DSI_FUSED_THREADS) dst[i] = (i < n_avail) ? i : 0xFFFFFFFFu;
                prim::block_sync();
            } else if (pend == 0u) {
                dsi_state_emit_final<DSI_FUSED_THREADS>(st, k, dst, tid, sm.m);
            } else {
                dsi_radix_replace<1u, DSI_FUSED_THREADS>(
                    st, k, st + u64(k + 1u), pend, true, dst, tid, sm.m, sm.m.pick, DS_IDX_MAX_PICK);
            }
        }
    }
}

TESSERA_FN void dsi_fused_save_part(
    DsIdxFusedSmem& sm, u64* cta_buf, u64* part_out, u32 part_row_u64, u32 k_start, u32 k_end,
    u32 topk, u32 ctopk, u32 row_u64, u32 tid, u32 warp, u32 lane, u32 fc_cnt) {
    if (lane == 0u) { sm.f_pend[warp] = fc_cnt & 0xFFFFu; sm.c_pend[warp] = fc_cnt >> 16u; }
    prim::block_sync();
    u32 nr = sm.nr, c_off = topk + 1u + DSI_FUSED_FCAP;
    for (u32 w = 0u; w < nr; w++) {
        u32 klen = sm.my_klen[w];
        u32 my_end = min(klen, k_end);
        u32 slen = (my_end > k_start) ? (my_end - k_start) : 0u;
        u32 nblk = (klen + 7u) >> 3u;
        u32 snblk = (slen > 0u) ? (((my_end + 7u) >> 3u) - (k_start >> 3u)) : 0u;
        u64* wp = cta_buf + u64(w) * u64(row_u64);
        u64* prow = part_out + u64(w) * u64(part_row_u64);
        for (u32 kind = 0u; kind < (ctopk > 0u ? 2u : 1u); kind++) {
            u32 k = (kind == 0u) ? topk : ctopk;
            u32 n_avail = (kind == 0u) ? klen : nblk;
            u32 s_avail = (kind == 0u) ? slen : snblk;
            u64* pdst = (kind == 0u) ? prow : (prow + u64(topk + 1u));
            if (n_avail <= k || s_avail == 0u) {
                if (tid == 0u) pdst[k] = 0ull;
                prim::block_sync();
                continue;
            }
            u64* st = (kind == 0u) ? wp : (wp + u64(c_off));
            u32 pend = (kind == 0u) ? sm.f_pend[w] : sm.c_pend[w];
            u32 init_n = min(s_avail, k);
            if (pend > 0u) {
                dsi_radix_replace<1u, DSI_FUSED_THREADS>(
                    st, k, st + u64(k + 1u), pend, false, nullptr, tid, sm.m, sm.m.pick, DS_IDX_MAX_PICK);
            }
            if (tid == 0u) sm.m.cnt_gt = 0u;
            prim::block_sync();
            for (u32 i = tid; i < init_n; i += DSI_FUSED_THREADS) {
                u64 kv = st[i];
                if (kv != 0xFFFFFFFFFFFFFFFFull) {
                    u32 pi = atomicAdd(&sm.m.cnt_gt, 1u);
                    if (pi < k) pdst[pi] = kv;
                }
            }
            prim::block_sync();
            if (tid == 0u) pdst[k] = u64(min(sm.m.cnt_gt, k));
            prim::block_sync();
        }
    }
}

template <bool HAS_C, bool FAST_AL8>
TESSERA_FN void dsi_fused_scan_loop(
    const void* k_buf, const u32* pt, u64* cta_buf, u64* my_row,
    const DsiNvf4QReg& qr, u32 k_start, u32 my_klen, u32 my_end, u32 topk, u32 ctopk,
    u32 ratio, u32 kd, u32 ragged, u32 ctx_param, u32 pshift, u32 row_u64,
    u32 tid, u32 warp, u32 lane, bool active, DsIdxFusedSmem& sm,
    u32& f_cut, u32& c_cut, u32& fc_cnt) {
    u32 rg = lane >> 2u, kr = tid >> 3u, c = tid & 7u;
    u32 c_lim = sm.c_lim;
    const u8* k_base = static_cast<const u8*>(k_buf);
    const u32* pt_slot = pt + u64(sm.cur_slot) * u64(ctx_param);
    u64 dense_base = u64(sm.cur_slot) * u64(ctx_param);
    u32 pmask = (pshift > 0u && pshift < 32u) ? ((1u << pshift) - 1u) : 0u;
    u32 row_bytes = (kd >> 4u) * 9u;
    auto do_pref = [&](u32 j0) {
        if constexpr (FAST_AL8) {
            return dsi_pref_k_nvf4_al8(k_base, c, lane, j0 + kr, j0 + kr < c_lim,
                                       pt_slot, ratio, pshift, pmask, row_bytes, dense_base);
        } else {
            return dsi_pref_k_nvf4(k_buf, c, lane, j0 + kr, j0 + kr < c_lim,
                                   ragged, pt, sm.cur_slot, ratio, ctx_param, pshift, kd);
        }
    };
    using PrefT = decltype(do_pref(0u));
    auto do_commit = [&](const PrefT& pf, bool ok, DsIdxNvf4Stage& dst) {
        if constexpr (FAST_AL8) dsi_commit_k_nvf4_al8(pf, ok, dst, kr, c);
        else { (void)ok; dsi_commit_k_nvf4(pf, dst, kr, c); }
    };
    auto p0 = do_pref(k_start);
    do_commit(p0, k_start + kr < c_lim, sm.st[0]);
    prim::block_sync();
    u32 cur = 0u, step = 0u;
    for (u32 j0 = k_start; j0 < c_lim; j0 += 64u, step++) {
        bool has_nxt = (j0 + 64u) < c_lim;
        if (has_nxt) p0 = do_pref(j0 + 64u);
        if (active && j0 < my_end) {
            float w0 = 0.0f, w1 = 0.0f;
            dsi_nvf4_pair_pipe(sm.st[cur], qr, rg, lane, w0, w1);
            u32 o0, o1;
            bool ok0, ok1;
            dsi_fused_fine(w0, w1, j0 - k_start, j0 + (lane << 1u), my_klen, my_end,
                           topk, lane, my_row, f_cut, fc_cnt, o0, o1, ok0, ok1);
            if constexpr (HAS_C) {
                dsi_fused_blk(o0, o1, ok0, ok1, j0, j0 - k_start, my_klen, my_end, topk,
                              ctopk, lane, my_row, c_cut, fc_cnt);
            }
        }
        if (has_nxt) {
            u32 nxt = cur ^ 1u;
            do_commit(p0, j0 + 64u + kr < c_lim, sm.st[nxt]);
            if ((step & 3u) == 3u) {
                bool ovf = active
                    && ((fc_cnt & 0xFFFFu) >= DSI_FUSED_FFLUSH
                        || (HAS_C && (fc_cnt >> 16u) >= DSI_FUSED_CFLUSH));
                if (__syncthreads_or(ovf)) {
                    dsi_fused_flush(sm, cta_buf, topk, ctopk, row_u64, tid, warp, lane,
                                    active, f_cut, c_cut, fc_cnt);
                }
            } else {
                prim::block_sync();
            }
            cur = nxt;
        }
    }
}

TESSERA_FN void dsi_fused_group(
    const void* q, const void* w, const void* k_buf, const u32* slots, const u32* positions,
    u32* out, u64* cta_buf, const u32* pt, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,
    u32 ratio, u32 kd, u32 topk, u32 ctopk, u32 ragged, u32 ctx_param, u32 pshift, u32 q_fmt,
    u32 w_fmt, u32 row_u64, DsIdxFusedSmem& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 r0 = sm.r0, nr = sm.nr, k_start = sm.k_start, k_end = sm.k_end;
    dsi_init_8row<DSI_FUSED_ROWS>(
        sm, slots, positions, 0u, r0, nr, live_rows, seqs, live_ctx, ratio, ragged, tid, max_cols);
    u32 my_klen = (warp < nr) ? sm.my_klen[warp] : 0u;
    u32 my_end = min(my_klen, k_end);
    bool need_any = (warp < nr) && (my_end > k_start)
        && ((my_klen > topk) || (ctopk > 0u && ((my_klen + 7u) >> 3u) > ctopk));
    u32 f_cut = 0xFFFFFFFFu, c_cut = 0xFFFFFFFFu, fc_cnt = 0u;
    if (sm.max_klen > k_start && __syncthreads_or(need_any)) {
        u32 rg = lane >> 2u;
        DsiNvf4QReg qr;
        if (need_any) dsi_load_q_nvf4(q, w, r0 + warp, rg, lane & 3u, q_fmt, w_fmt, qr);
        u64* my_row = cta_buf + u64(warp) * u64(row_u64);
        if (tid == 0u) sm.pass = 0u;
        prim::block_sync();
        while (sm.pass < (sm.same_slot ? 1u : sm.nr)) {
            u32 pass = sm.pass;
            dsi_pick_pass(sm, pass, sm.nr, k_end, tid);
            if (sm.c_lim > k_start
                && (sm.same_slot || sm.my_klen[pass] > topk
                    || (ctopk > 0u && ((sm.my_klen[pass] + 7u) >> 3u) > ctopk))) {
                bool active = sm.same_slot ? need_any : (warp == pass && need_any);
                bool fast_al8 = (ragged != 0u) && (pshift < 32u)
                    && ((reinterpret_cast<u64>(k_buf) & 7ull) == 0ull)
                    && ((kd & 15u) == 0u) && (((ratio * kd) & 127u) == 0u)
                    && (pshift != 0u
                        || (((u64(sm.cur_slot) * u64(ctx_param) * u64(kd)) & 127ull) == 0ull));
                if (fast_al8) {
                    if (ctopk > 0u) {
                        dsi_fused_scan_loop<true, true>(
                            k_buf, pt, cta_buf, my_row, qr, k_start, my_klen, my_end, topk, ctopk,
                            ratio, kd, ragged, ctx_param, pshift, row_u64, tid, warp, lane, active,
                            sm, f_cut, c_cut, fc_cnt);
                    } else {
                        dsi_fused_scan_loop<false, true>(
                            k_buf, pt, cta_buf, my_row, qr, k_start, my_klen, my_end, topk, ctopk,
                            ratio, kd, ragged, ctx_param, pshift, row_u64, tid, warp, lane, active,
                            sm, f_cut, c_cut, fc_cnt);
                    }
                } else {
                    dsi_fused_scan_loop<true, false>(
                        k_buf, pt, cta_buf, my_row, qr, k_start, my_klen, my_end, topk, ctopk,
                        ratio, kd, ragged, ctx_param, pshift, row_u64, tid, warp, lane, active,
                        sm, f_cut, c_cut, fc_cnt);
                }
            }
            if (tid == 0u) sm.pass++;
            prim::block_sync();
        }
    }
    if (sm.part_out == nullptr) {
        dsi_fused_emit(sm, cta_buf, out, live_rows, topk, ctopk, row_u64, tid, warp, lane, fc_cnt);
    } else {
        dsi_fused_save_part(sm, cta_buf, sm.part_out, sm.part_row_u64, k_start, k_end, topk, ctopk,
                            row_u64, tid, warp, lane, fc_cnt);
    }
    prim::block_sync();
}

TESSERA_FN void dsi_fused_merge(
    const u32* slots, const u32* positions, u32* out, float* scores, u32 nm, u32 live_rows,
    u32 seqs, u32 live_ctx, u32 max_cols, u32 w_ctas, u32 ratio, u32 topk, u32 ctopk, u32 ragged,
    DsIdxFusedSmem& sm) {
    u32 rows = min(nm, live_rows);
    u32 m = blockIdx.x;
    if (m >= rows) return;
    u32 n_groups = (rows + 15u) >> 4u;
    u32 full_groups = (n_groups / w_ctas) * w_ctas;
    u32 g = m >> 4u, w = m & 15u;
    if (g < full_groups) return;
    u32 tail_groups = n_groups - full_groups, tg = g - full_groups;
    u32 k_blks = (max_cols + 63u) >> 6u;
    u64 total_work = u64(tail_groups) * u64(k_blks);
    u32 w_eff = u32(min(u64(w_ctas), total_work));
    u64 g_lo = u64(tg) * u64(k_blks), g_hi = g_lo + u64(k_blks);
    u32 b0 = u32(((g_lo + 1ull) * u64(w_eff) - 1ull) / total_work);
    u32 b1 = u32((g_hi * u64(w_eff) - 1ull) / total_work);
    if (b0 == b1) return;

    u32 tid = threadIdx.x, lane = tid & 31u, out_w = topk + ctopk;
    u32* base_dst = out + u64(m) * u64(out_w);
    u32 s = ragged ? slots[m] : (m / live_ctx), p = ragged ? positions[m] : (m % live_ctx);
    u32 klen = (s < seqs && p < live_ctx) ? min((p + 1u) / ratio, max_cols) : 0u;
    if (klen == 0u) {
        for (u32 i = tid; i < out_w; i += DSI_FUSED_THREADS) base_dst[i] = 0xFFFFFFFFu;
        return;
    }
    u32 row_u64 = dsi_fused_stride(topk, ctopk);
    u32 part_row_u64 = dsi_fused_part_stride(topk, ctopk);
    u32 c_off = topk + 1u + DSI_FUSED_FCAP;
    u64* base_u64 = reinterpret_cast<u64*>(scores);
    u64* work_row = base_u64 + u64(tg * DSI_FUSED_ROWS + w) * u64(row_u64);
    u64* part_base = base_u64 + u64(w_ctas) * u64(DSI_FUSED_ROWS) * u64(row_u64);
    auto part_ptr = [&](u32 b, u32 kind) -> const u64* {
        u64 lo_b = (u64(b) * total_work) / u64(w_eff);
        u32 g_first_b = u32(lo_b / u64(k_blks));
        u32 slot = (tg == g_first_b) ? b : (w_eff + tg - 1u);
        return part_base + (u64(slot) * u64(DSI_FUSED_ROWS) + u64(w)) * u64(part_row_u64)
            + (kind ? u64(topk + 1u) : 0ull);
    };
    for (u32 kind = 0u; kind < (ctopk > 0u ? 2u : 1u); kind++) {
        u32 k = (kind == 0u) ? topk : ctopk;
        u32 n_avail = (kind == 0u) ? klen : ((klen + 7u) >> 3u);
        u32* dst = (kind == 0u) ? base_dst : (base_dst + topk);
        if (n_avail <= k) {
            for (u32 i = tid; i < k; i += DSI_FUSED_THREADS) dst[i] = (i < n_avail) ? i : 0xFFFFFFFFu;
            prim::block_sync();
            continue;
        }
        u64* st = (kind == 0u) ? work_row : (work_row + u64(c_off));
        const u64* p0 = part_ptr(b0, kind);
        u32 n0 = u32(p0[k]);
        u64 my_max = 0ull;
        for (u32 i = tid; i < k; i += DSI_FUSED_THREADS) {
            u64 kv = (i < n0) ? p0[i] : 0xFFFFFFFFFFFFFFFFull;
            st[i] = kv;
            if (kv > my_max) my_max = kv;
        }
        prim::block_sync();
        if (b1 == b0 + 1u) {
            const u64* p1 = part_ptr(b1, kind);
            u32 n1 = u32(p1[k]);
            if (n1 > 0u) {
                dsi_radix_replace<1u, DSI_FUSED_THREADS>(
                    st, k, p1, n1, true, dst, tid, sm.m, sm.m.pick, DS_IDX_MAX_PICK);
            } else {
                dsi_state_emit_final<DSI_FUSED_THREADS>(st, k, dst, tid, sm.m);
            }
            continue;
        }
        u64 cut_key = dsi_block_max_u64<DSI_FUSED_THREADS>(my_max, sm.m.pick, tid);
        u64* sv = st + u64(k + 1u);
        u32 sv_cap = (kind == 0u) ? DSI_FUSED_FCAP : DSI_FUSED_CCAP;
        u32 sv_cnt = 0u;
        for (u32 b = b0 + 1u; b <= b1; b++) {
            const u64* pb = part_ptr(b, kind);
            u32 nb = u32(pb[k]);
            if (nb == 0u) continue;
            if (sv_cnt + nb > sv_cap) {
                dsi_radix_replace<1u, DSI_FUSED_THREADS>(
                    st, k, sv, sv_cnt, false, nullptr, tid, sm.m, sm.m.pick, DS_IDX_MAX_PICK);
                cut_key = st[k];
                sv_cnt = 0u;
                prim::block_sync();
            }
            if (tid == 0u) sm.m.cnt_gt = sv_cnt;
            prim::block_sync();
            for (u32 i0 = 0u; i0 < nb; i0 += DSI_FUSED_THREADS) {
                u32 i = i0 + tid;
                bool ok = i < nb;
                u64 kv = ok ? pb[i] : 0xFFFFFFFFFFFFFFFFull;
                dsi_tile_push_u64(ok && (kv < cut_key), kv, sm.m.cnt_gt, sv, sv_cap, lane);
            }
            prim::block_sync();
            sv_cnt = sm.m.cnt_gt;
            prim::block_sync();
        }
        if (sv_cnt > 0u) {
            dsi_radix_replace<1u, DSI_FUSED_THREADS>(
                st, k, sv, sv_cnt, true, dst, tid, sm.m, sm.m.pick, DS_IDX_MAX_PICK);
        } else {
            dsi_state_emit_final<DSI_FUSED_THREADS>(st, k, dst, tid, sm.m);
        }
    }
}

TESSERA_FN void dsi_fused_nvf4(
    const void* q, const void* w, const void* k_buf, const u32* slots, const u32* positions,
    u32* out, float* scores, const u32* pt, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx,
    u32 max_cols, u32 ratio, u32 kd, u32 topk, u32 ctopk, u32 ragged, u32 ctx_param, u32 pshift,
    u32 q_fmt, u32 w_fmt, DsIdxFusedSmem& sm) {
    u32 rows = min(nm, live_rows);
    if (rows == 0u) return;
    u32 n_groups = (rows + 15u) >> 4u;
    u32 w_ctas = gridDim.x;
    u32 full_groups = (n_groups / w_ctas) * w_ctas;
    u32 row_u64 = dsi_fused_stride(topk, ctopk);
    u32 part_row_u64 = dsi_fused_part_stride(topk, ctopk);
    u64* base_u64 = reinterpret_cast<u64*>(scores);
    u64* cta_buf = base_u64 + u64(blockIdx.x) * u64(DSI_FUSED_ROWS) * u64(row_u64);
    u64* part_base = base_u64 + u64(w_ctas) * u64(DSI_FUSED_ROWS) * u64(row_u64);

    if (threadIdx.x == 0u) {
        sm.grp = blockIdx.x;
        sm.part_out = nullptr;
        sm.part_row_u64 = part_row_u64;
        sm.k_start = 0u;
        sm.k_end = max_cols;
    }
    prim::block_sync();
    while (sm.grp < full_groups) {
        if (threadIdx.x == 0u) {
            u32 r0 = sm.grp << 4u;
            sm.r0 = r0;
            sm.nr = min(rows - r0, DSI_FUSED_ROWS);
        }
        prim::block_sync();
        dsi_fused_group(q, w, k_buf, slots, positions, out, cta_buf, pt, rows, seqs, live_ctx,
                        max_cols, ratio, kd, topk, ctopk, ragged, ctx_param, pshift, q_fmt, w_fmt,
                        row_u64, sm);
        if (threadIdx.x == 0u) sm.grp += w_ctas;
        prim::block_sync();
    }

    u32 tail_groups = n_groups - full_groups;
    if (tail_groups == 0u) return;
    u32 k_blks = (max_cols + 63u) >> 6u;
    u64 total_work = u64(tail_groups) * u64(k_blks);
    u32 w_eff = u32(min(u64(w_ctas), total_work));
    u32 b = blockIdx.x;
    if (b >= w_eff) return;
    u64 lo_b = (u64(b) * total_work) / u64(w_eff);
    u64 hi_b = (u64(b + 1u) * total_work) / u64(w_eff);
    u32 tg_first = u32(lo_b / u64(k_blks));
    u32 tg_last = u32((hi_b - 1ull) / u64(k_blks));
    for (u32 tg = tg_first; tg <= tg_last; tg++) {
        u32 g = full_groups + tg;
        u64 g_lo = u64(tg) * u64(k_blks), g_hi = g_lo + u64(k_blks);
        u32 kb0 = u32(max(lo_b, g_lo) - g_lo);
        u32 kb1 = u32(min(hi_b, g_hi) - g_lo);
        bool is_full = (kb0 == 0u && kb1 == k_blks);
        if (threadIdx.x == 0u) {
            u32 r0 = g << 4u;
            sm.r0 = r0;
            sm.nr = min(rows - r0, DSI_FUSED_ROWS);
            sm.k_start = kb0 << 6u;
            sm.k_end = min(kb1 << 6u, max_cols);
            if (is_full) {
                sm.part_out = nullptr;
            } else {
                u32 slot = (tg == tg_first) ? b : (w_eff + tg - 1u);
                sm.part_out = part_base + u64(slot) * u64(DSI_FUSED_ROWS) * u64(part_row_u64);
            }
        }
        prim::block_sync();
        dsi_fused_group(q, w, k_buf, slots, positions, out, cta_buf, pt, rows, seqs, live_ctx,
                        max_cols, ratio, kd, topk, ctopk, ragged, ctx_param, pshift, q_fmt, w_fmt,
                        row_u64, sm);
    }
}

constexpr u32 DSI_FCAND_THREADS = 256u;
constexpr u32 DSI_FCAND_SMEM = 46592u;
constexpr u32 DSI_FCAND_SVCAP = 1280u;
constexpr u32 DSI_FCAND_SVFLUSH = 1024u;

struct alignas(16) DsIdxCandMergeSmem {
    u32 pick[1024];
    u32 scan[8];
    u32 tb, gt, cnt_gt, ok_f;
};

struct alignas(16) DsIdxCandFusedSmem {
    u32 raw[2][16][144];
    DsIdxNvf4Stage st[2];
    u64 state[513];
    u64 surv[DSI_FCAND_SVCAP];
    DsIdxCandMergeSmem m;
    u32 sv_cnt;
    u64 cut_key;
};
static_assert(sizeof(DsIdxCandFusedSmem) <= DSI_FCAND_SMEM, "fcand smem");

TESSERA_FN void dsi_cp_async16_ca(void* dst, const void* src, u32 bytes) {
    u32 a = u32(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(src), "r"(bytes) : "memory");
}
TESSERA_FN void dsi_cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }

TESSERA_FN void dsi_nvf4_dot16_2st(
    const DsIdxNvf4Stage& sta, const DsIdxNvf4Stage& stb, const DsiNvf4QReg& qr,
    u32 kb, u32 lane, float a2[2], float b2[2]) {
    u32 ba[4], bb[4], r0 = (kb & ~7u) + (lane & 7u), c = ((lane >> 3u) << 2u) ^ ((lane & 6u) << 1u);
    mma::ldmatrix_x4(ba, &sta.k[r0][c]);
    mma::ldmatrix_x4(bb, &stb.k[r0][c]);
    uint2 ka = *reinterpret_cast<const uint2*>(sta.ksc[kb]);
    uint2 kb_s = *reinterpret_cast<const uint2*>(stb.ksc[kb]);
    float s0[4] = {}, s1[4] = {}, s2[4] = {}, s3[4] = {};
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        const auto& qa = (p == 0u) ? qr.qa0 : qr.qa1;
        const auto& qs = (p == 0u) ? qr.qs[0] : qr.qs[1];
#pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            u32 sa_k = (h == 0u) ? ka.x : ka.y, sb_k = (h == 0u) ? kb_s.x : kb_s.y;
            dsi_mma_nvf4(s0, qa[0][h], ba + (h << 1u), qs[0][h], sa_k);
            dsi_mma_nvf4(s1, qa[1][h], ba + (h << 1u), qs[1][h], sa_k);
            dsi_mma_nvf4(s2, qa[0][h], bb + (h << 1u), qs[0][h], sb_k);
            dsi_mma_nvf4(s3, qa[1][h], bb + (h << 1u), qs[1][h], sb_k);
        }
    }
    dsi_nvf4_finish(s0, s1, qr, a2);
    dsi_nvf4_finish(s2, s3, qr, b2);
}

TESSERA_FN void dsi_fcand_push2(
    float v0, float v1, u32 b, u32 o_base, u32 klen, u32 rg, u32 lane, u32 cut_ord, u64 cut_k,
    DsIdxCandFusedSmem& sm) {
    bool in0 = (b != 0xFFFFFFFFu) && (u64(b) * 8ull + u64(o_base) < u64(klen));
    bool in1 = (b != 0xFFFFFFFFu) && (u64(b) * 8ull + u64(o_base + 1u) < u64(klen));
    u32 o0, o1;
    bool may0 = (rg == 0u) && dsi_fused_ord(v0, in0, o0) && (o0 >= cut_ord);
    bool may1 = (rg == 0u) && dsi_fused_ord(v1, in1, o1) && (o1 >= cut_ord);
    if (__any_sync(0xFFFFFFFFu, may0 || may1)) {
        u32 tok0 = (b << 3u) + o_base;
        u64 kv0 = (u64(~o0) << 32u) | u64(tok0), kv1 = (u64(~o1) << 32u) | u64(tok0 + 1u);
        bool h0 = may0 && (kv0 < cut_k), h1 = may1 && (kv1 < cut_k);
        u32 m0 = __ballot_sync(0xFFFFFFFFu, h0), m1 = __ballot_sync(0xFFFFFFFFu, h1);
        u32 nh = __popc(m0) + __popc(m1);
        if (nh > 0u) {
            u32 base = __shfl_sync(0xFFFFFFFFu, (lane == 0u) ? atomicAdd(&sm.sv_cnt, nh) : 0u, 0u);
            u32 lm = (1u << lane) - 1u;
            if (h0) sm.surv[base + __popc(m0 & lm)] = kv0;
            if (h1) sm.surv[base + __popc(m0) + __popc(m1 & lm)] = kv1;
        }
    }
}

TESSERA_FN void dsi_fcand_flush(u32 topk, u32 tid, u64& cut_k, u32& cut_ord, DsIdxCandFusedSmem& sm) {
    u32 cnt = sm.sv_cnt;
    prim::block_sync();
    if (cnt < DSI_FCAND_SVFLUSH) return;
    dsi_radix_replace<2u, DSI_FCAND_THREADS>(sm.state, topk, sm.surv, cnt, false, nullptr, tid, sm.m, sm.m.pick, 1024u);
    if (tid == 0u) { sm.cut_key = sm.state[topk]; sm.sv_cnt = 0u; }
    prim::block_sync();
    cut_k = sm.cut_key;
    cut_ord = (cut_k == 0xFFFFFFFFFFFFFFFFull) ? 0u : ~u32(cut_k >> 32u);
}

TESSERA_FN void dsi_fcand_unpack_blk(
    const u32* bp, u32 b, u32 klen, u32 warp, u32 r4, u32 c, DsIdxNvf4Stage& st) {
    u32 sh = (c & 3u) << 3u;
#pragma unroll
    for (u32 h = 0u; h < 2u; h++) {
        u32 k = r4 + (h << 2u);
        u32 wi = k * 18u + (c << 1u) + (c >> 2u);
        u32 w0 = bp[wi], w1 = bp[wi + 1u], w2 = bp[wi + 2u];
        u32 sb = (w0 >> sh) & 0xFFu;
        u32 blo = (sh == 24u) ? w1 : __funnelshift_r(w0, w1, sh + 8u);
        u32 bhi = (sh == 24u) ? w2 : __funnelshift_r(w1, w2, sh + 8u);
        u32 kr = (warp << 3u) + k;
        u32 cw = (c ^ (kr & 6u)) << 1u;
        bool ok = (b != 0xFFFFFFFFu) && (u64(b) * 8ull + u64(k) < u64(klen));
        *reinterpret_cast<uint2*>(&st.k[kr][cw]) = make_uint2(blo, bhi);
        st.ksc[kr][c] = u8((ok && sb < 0x7Fu) ? sb : 0u);
    }
}

TESSERA_FN void dsi_fcand_scan_cp16(
    const void* k_buf, const u32* cand, const u32* pt, const DsiNvf4QReg& qr,
    u64 c_row, u32 cand_len, u32 klen, u32 slot, u32 topk,
    u32 ctx_param, u32 pshift, u32 tid, u32 warp, u32 lane,
    DsIdxCandFusedSmem& sm) {
    u32 rg = lane >> 2u, t = lane & 3u, r4 = lane >> 3u, c = lane & 7u;
    u32 n_keys = cand_len << 3u;
    const u8* k_base = static_cast<const u8*>(k_buf);
    const u32* pt_slot = pt + u64(slot) * u64(ctx_param);
    u64 dense_base = u64(slot) * u64(ctx_param);
    u32 pmask = (pshift > 0u && pshift < 32u) ? ((1u << pshift) - 1u) : 0u;
    auto resolve_cp = [&](u32 cb_base, u32 buf, u32& ba_o, u32& bb_o) {
        u32 b_l = 0xFFFFFFFFu, vb_l = 0u;
        u64 a_l = 0ull;
        if (lane < 2u) {
            u32 cb = cb_base + warp + (lane << 3u);
            u32 b = (cb < cand_len) ? __ldg(&cand[c_row + cb]) : 0xFFFFFFFFu;
            if (b != 0xFFFFFFFFu && u64(b) * 8ull < u64(klen)) {
                b_l = b;
                vb_l = u32(min(8ull, u64(klen) - u64(b) * 8ull)) * 72u;
                u32 pos = b << 3u;
                u64 prow = (pshift == 0u)
                    ? (dense_base + u64(pos))
                    : ((u64(__ldg(&pt_slot[pos >> pshift]) & 0x3FFFFFFFu) << pshift)
                       | u64(pos & pmask));
                a_l = reinterpret_cast<u64>(k_base + prow * 72ull);
            }
        }
        ba_o = __shfl_sync(0xFFFFFFFFu, b_l, 0u); bb_o = __shfl_sync(0xFFFFFFFFu, b_l, 1u);
        u32 va = __shfl_sync(0xFFFFFFFFu, vb_l, 0u), vb = __shfl_sync(0xFFFFFFFFu, vb_l, 1u);
        u64 aa = u64(__shfl_sync(0xFFFFFFFFu, u32(a_l), 0u)) | (u64(__shfl_sync(0xFFFFFFFFu, u32(a_l >> 32u), 0u)) << 32u);
        u64 ab = u64(__shfl_sync(0xFFFFFFFFu, u32(a_l), 1u)) | (u64(__shfl_sync(0xFFFFFFFFu, u32(a_l >> 32u), 1u)) << 32u);
        u32 off = lane << 4u, ra = (off < va) ? min(16u, va - off) : 0u, rb = (off < vb) ? min(16u, vb - off) : 0u;
        dsi_cp_async16_ca(&sm.raw[buf][warp][lane << 2u], ra ? reinterpret_cast<const u8*>(aa + off) : k_base, ra);
        dsi_cp_async16_ca(&sm.raw[buf][8u + warp][lane << 2u], rb ? reinterpret_cast<const u8*>(ab + off) : k_base, rb);
        if (lane < 8u) {
            bool sec = (lane >= 4u);
            u32 ch = 32u + (lane & 3u), toff = ch << 4u, vv = sec ? vb : va;
            u64 ad = sec ? ab : aa;
            u32 rt = (toff < vv) ? min(16u, vv - toff) : 0u;
            dsi_cp_async16_ca(&sm.raw[buf][(sec ? 8u : 0u) + warp][ch << 2u], rt ? reinterpret_cast<const u8*>(ad + toff) : k_base, rt);
        }
        attn_cp_commit();
    };

    u32 ba_c = 0xFFFFFFFFu, bb_c = 0xFFFFFFFFu, ba_n = 0xFFFFFFFFu, bb_n = 0xFFFFFFFFu;
    resolve_cp(0u, 0u, ba_c, bb_c);
    if (128u < n_keys) resolve_cp(16u, 1u, ba_n, bb_n);

    u64 cut_k = sm.cut_key;
    u32 cut_ord = 0u;
    u32 kb = (warp << 3u) + rg;
    u32 step = 0u;
    for (u32 j0 = 0u; j0 < n_keys; j0 += 128u, step++) {
        u32 cur = step & 1u;
        if ((j0 + 128u) < n_keys) dsi_cp_wait1();
        else attn_cp_wait0();
        __syncwarp();
        dsi_fcand_unpack_blk(sm.raw[cur][warp], ba_c, klen, warp, r4, c, sm.st[0]);
        dsi_fcand_unpack_blk(sm.raw[cur][8u + warp], bb_c, klen, warp, r4, c, sm.st[1]);
        __syncwarp();
        u32 ba_nn = 0xFFFFFFFFu, bb_nn = 0xFFFFFFFFu;
        if ((j0 + 256u) < n_keys) resolve_cp((j0 + 256u) >> 3u, cur, ba_nn, bb_nn);
        float a2[2], b2[2];
        dsi_nvf4_dot16_2st(sm.st[0], sm.st[1], qr, kb, lane, a2, b2);
#pragma unroll
        for (u32 o = 4u; o < 32u; o <<= 1u) {
            a2[0] += __shfl_xor_sync(0xFFFFFFFFu, a2[0], o);
            a2[1] += __shfl_xor_sync(0xFFFFFFFFu, a2[1], o);
            b2[0] += __shfl_xor_sync(0xFFFFFFFFu, b2[0], o);
            b2[1] += __shfl_xor_sync(0xFFFFFFFFu, b2[1], o);
        }
        dsi_fcand_push2(a2[0], a2[1], ba_c, t << 1u, klen, rg, lane, cut_ord, cut_k, sm);
        dsi_fcand_push2(b2[0], b2[1], bb_c, t << 1u, klen, rg, lane, cut_ord, cut_k, sm);
        ba_c = ba_n; bb_c = bb_n; ba_n = ba_nn; bb_n = bb_nn;
        if ((step & 1u) == 1u) {
            prim::block_sync();
            dsi_fcand_flush(topk, tid, cut_k, cut_ord, sm);
        }
    }
    prim::block_sync();
}

TESSERA_FN void dsi_fcand_scan_gen(
    const void* k_buf, const u32* cand, const u32* pt, const DsiNvf4QReg& qr,
    u64 c_row, u32 cand_len, u32 klen, u32 slot, u32 topk, u32 ratio, u32 kd,
    u32 ragged, u32 ctx_param, u32 pshift, u32 tid, u32 warp, u32 lane,
    DsIdxCandFusedSmem& sm) {
    u32 rg = lane >> 2u, t = lane & 3u, r4 = lane >> 3u, c = lane & 7u;
    u32 n_keys = cand_len << 3u;
    u64 cut_k = sm.cut_key;
    u32 cut_ord = 0u;
    u32 kb = (warp << 3u) + rg;
    for (u32 j0 = 0u; j0 < n_keys; j0 += 64u) {
        u32 cb = (j0 >> 3u) + warp;
        u32 b = (cb < cand_len) ? __ldg(&cand[c_row + cb]) : 0xFFFFFFFFu;
#pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            u32 o = r4 + (h << 2u);
            bool ok = (b != 0xFFFFFFFFu) && (u64(b) * 8ull + u64(o) < u64(klen));
            u32 tok = ok ? ((b << 3u) + o) : 0u;
            DsiKPref pf = dsi_pref_k_nvf4(
                k_buf, c, lane, tok, ok, ragged, pt, slot, ratio, ctx_param, pshift, kd);
            dsi_commit_k_nvf4(pf, sm.st[0], (warp << 3u) + o, c);
        }
        __syncwarp();
        float a2[2];
        dsi_nvf4_dot8(sm.st[0], qr, kb, lane, a2);
#pragma unroll
        for (u32 o = 4u; o < 32u; o <<= 1u) {
            a2[0] += __shfl_xor_sync(0xFFFFFFFFu, a2[0], o);
            a2[1] += __shfl_xor_sync(0xFFFFFFFFu, a2[1], o);
        }
        dsi_fcand_push2(a2[0], a2[1], b, t << 1u, klen, rg, lane, cut_ord, cut_k, sm);
        prim::block_sync();
        dsi_fcand_flush(topk, tid, cut_k, cut_ord, sm);
    }
}

TESSERA_FN void dsi_fused_cand_nvf4(
    const void* q, const void* w, const void* k_buf, const u32* cand,
    const u32* slots, const u32* positions, u32* out, const u32* pt,
    u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 ratio, u32 kd, u32 topk,
    u32 cand_stride, u32 cand_off, u32 cand_len, u32 ragged, u32 ctx_param, u32 pshift,
    u32 q_fmt, u32 w_fmt, DsIdxCandFusedSmem& sm) {
    u32 m = blockIdx.x;
    if (m >= nm || m >= live_rows) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32* dst = out + u64(m) * u64(topk);
    u32 s = ragged ? slots[m] : (m / live_ctx);
    u32 p = ragged ? positions[m] : (m % live_ctx);
    u32 klen = (s < seqs && p < live_ctx) ? ((p + 1u) / ratio) : 0u;
    if (klen == 0u || cand_len == 0u) {
        for (u32 i = tid; i < topk; i += DSI_FCAND_THREADS) dst[i] = 0xFFFFFFFFu;
        return;
    }
    for (u32 i = tid; i <= topk; i += DSI_FCAND_THREADS) sm.state[i] = 0xFFFFFFFFFFFFFFFFull;
    if (tid == 0u) { sm.sv_cnt = 0u; sm.cut_key = 0xFFFFFFFFFFFFFFFFull; }
    prim::block_sync();
    DsiNvf4QReg qr;
    dsi_load_q_nvf4(q, w, m, lane >> 2u, lane & 3u, q_fmt, w_fmt, qr);
    u64 c_row = u64(m) * u64(cand_stride) + u64(cand_off);
    bool fast_cp16 = (ragged != 0u) && (ratio == 1u) && (kd == 128u)
        && (pshift == 0u || (pshift >= 3u && pshift < 32u))
        && ((reinterpret_cast<u64>(k_buf) & 15ull) == 0ull)
        && (pshift != 0u || (((u64(s) * u64(ctx_param)) & 1ull) == 0ull));
    if (fast_cp16) {
        dsi_fcand_scan_cp16(k_buf, cand, pt, qr, c_row, cand_len, klen, s, topk, ctx_param, pshift, tid, warp, lane, sm);
    } else {
        dsi_fcand_scan_gen(k_buf, cand, pt, qr, c_row, cand_len, klen, s, topk, ratio, kd, ragged, ctx_param, pshift, tid, warp, lane, sm);
    }
    if (sm.sv_cnt > 0u) {
        dsi_radix_replace<2u, DSI_FCAND_THREADS>(sm.state, topk, sm.surv, sm.sv_cnt, true, dst, tid, sm.m, sm.m.pick, 1024u);
    } else {
        dsi_state_emit_final<DSI_FCAND_THREADS>(sm.state, topk, dst, tid, sm.m);
    }
}

#endif

}  // namespace

#endif
