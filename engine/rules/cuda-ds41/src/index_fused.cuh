// Fused single-pass online-threshold NVFP4 sparse indexer for sm_120+.
#if defined(TESSERA_CUDA)

namespace {

#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)

constexpr u32 DSI_FUSED_FFLUSH = 2560u;
constexpr u32 DSI_FUSED_FCAP = 2624u;
constexpr u32 DSI_FUSED_CFLUSH = 2560u;
constexpr u32 DSI_FUSED_CCAP = 2568u;
constexpr u32 DSI_FUSED_PIGGY = 1024u;
constexpr u32 DSI_FUSED_SMEM = 17920u;

struct alignas(16) DsIdxMergeSmem {
    u32 pick[DS_IDX_MAX_PICK];
    u32 scan[8];
    u32 tb, gt, cnt_gt, ok_f;
};

struct alignas(16) DsIdxFusedSmem {
    DsIdxNvf4Stage st[2];
    DsIdxMergeSmem m;
    u32 my_klen[8], my_slot[8], max_klen, same_slot, cur_slot, c_lim;
    u32 f_pend[8], c_pend[8], f_cut[8], c_cut[8];
    u32 grp, r0, nr, pass;
};
static_assert(sizeof(DsIdxFusedSmem) <= DSI_FUSED_SMEM, "fused smem");

TESSERA_FN u32 dsi_fused_stride(u32 topk, u32 ctopk) {
    u32 f = (topk + 1u) + DSI_FUSED_FCAP;
    u32 c = (ctopk > 0u) ? ((ctopk + 1u) + DSI_FUSED_CCAP) : 0u;
    return f + c;
}

TESSERA_FN void dsi_fused_fine(
    float w0, float w1, u32 j0, u32 kc0, u32 my_klen, u32 topk, u32 warp, u32 lane,
    u64* cta_buf, u32 row_u64, u32& f_cut, u32& fc_cnt,
    u32& o0_o, u32& o1_o, bool& ok0_o, bool& ok1_o) {
    u32 kc1 = kc0 + 1u;
    bool ok0 = (kc0 < my_klen) && !isnan(w0) && (w0 != attn_neg_inf());
    bool ok1 = (kc1 < my_klen) && !isnan(w1) && (w1 != attn_neg_inf());
    u32 o0 = ok0 ? dsi_f32_order(w0) : 0u;
    u32 o1 = ok1 ? dsi_f32_order(w1) : 0u;
    o0_o = o0; o1_o = o1; ok0_o = ok0; ok1_o = ok1;
    if (my_klen <= topk) return;
    if (j0 < topk) {
        u64* row_p = cta_buf + u64(warp) * u64(row_u64);
        u32 mn = 0xFFFFFFFFu;
        if (kc0 < topk) {
            row_p[kc0] = ok0 ? ((u64(~o0) << 32u) | u64(kc0)) : 0xFFFFFFFFFFFFFFFFull;
            mn = min(mn, ok0 ? o0 : 0u);
        }
        if (kc1 < topk) {
            row_p[kc1] = ok1 ? ((u64(~o1) << 32u) | u64(kc1)) : 0xFFFFFFFFFFFFFFFFull;
            mn = min(mn, ok1 ? o1 : 0u);
        }
#pragma unroll
        for (u32 o = 16u; o > 0u; o >>= 1u) mn = min(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, o));
        f_cut = min(f_cut, mn);
        if (j0 + 64u <= topk) return;
    }
    bool h0 = ok0 && (kc0 >= topk) && (o0 > f_cut);
    bool h1 = ok1 && (kc1 >= topk) && (o1 > f_cut);
    u32 m0 = __ballot_sync(0xFFFFFFFFu, h0);
    u32 m1 = __ballot_sync(0xFFFFFFFFu, h1);
    if (m0 | m1) {
        u64* f_sv = cta_buf + u64(warp) * u64(row_u64) + u64(topk + 1u);
        u32 f_cnt = fc_cnt & 0xFFFFu, lm = (1u << lane) - 1u;
        if (h0) f_sv[f_cnt + __popc(m0 & lm)] = (u64(~o0) << 32u) | u64(kc0);
        f_cnt += __popc(m0);
        if (h1) f_sv[f_cnt + __popc(m1 & lm)] = (u64(~o1) << 32u) | u64(kc1);
        fc_cnt += __popc(m0) + __popc(m1);
    }
}

TESSERA_FN void dsi_fused_blk(
    u32 o0, u32 o1, bool ok0, bool ok1, u32 j0, u32 my_klen, u32 topk, u32 ctopk, u32 warp,
    u32 lane, u64* cta_buf, u32 row_u64, u32& c_cut, u32& fc_cnt) {
    u32 my_nblk = (my_klen + 7u) >> 3u;
    if (ctopk == 0u || my_nblk <= ctopk) return;
    u32 bmx = max(ok0 ? o0 : 0u, ok1 ? o1 : 0u);
    bmx = max(bmx, __shfl_xor_sync(0xFFFFFFFFu, bmx, 1u));
    bmx = max(bmx, __shfl_xor_sync(0xFFFFFFFFu, bmx, 2u));
    u32 b_base = j0 >> 3u, b = b_base + (lane >> 2u);
    bool own = (lane & 3u) == 0u;
    if (own && b + 1u == my_nblk) bmx = 0xFF800000u;
    bool b_ok = own && (b < my_nblk) && (bmx > 0u);
    u32 c_off = topk + 1u + DSI_FUSED_FCAP;
    if (b_base < ctopk) {
        u64* c_st = cta_buf + u64(warp) * u64(row_u64) + u64(c_off);
        u32 mn = 0xFFFFFFFFu;
        if (own && b < ctopk) {
            c_st[b] = b_ok ? ((u64(~bmx) << 32u) | u64(b)) : 0xFFFFFFFFFFFFFFFFull;
            mn = b_ok ? bmx : 0u;
        }
#pragma unroll
        for (u32 o = 16u; o > 0u; o >>= 1u) mn = min(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, o));
        c_cut = min(c_cut, mn);
        if (b_base + 8u <= ctopk) return;
    }
    bool ch = b_ok && (b >= ctopk) && (bmx > c_cut);
    u32 cm = __ballot_sync(0xFFFFFFFFu, ch);
    if (cm) {
        u64* c_sv = cta_buf + u64(warp) * u64(row_u64) + u64(c_off + ctopk + 1u);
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
            dsi_radix_replace<2u>(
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
            for (u32 i = tid; i < out_w; i += DS_IDX_SEL_THREADS) base_dst[i] = 0xFFFFFFFFu;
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
                for (u32 i = tid; i < k; i += DS_IDX_SEL_THREADS) dst[i] = (i < n_avail) ? i : 0xFFFFFFFFu;
                prim::block_sync();
            } else if (pend == 0u) {
                dsi_state_emit_final(st, k, dst, tid, sm.m);
            } else {
                dsi_radix_replace<2u>(
                    st, k, st + u64(k + 1u), pend, true, dst, tid, sm.m, sm.m.pick, DS_IDX_MAX_PICK);
            }
        }
    }
}

TESSERA_FN void dsi_fused_group(
    const void* q, const void* w, const void* k_buf, const u32* slots, const u32* positions,
    u32* out, u64* cta_buf, const u32* pt, u32 live_rows, u32 seqs, u32 live_ctx,
    u32 max_cols, u32 ratio, u32 kd, u32 topk, u32 ctopk, u32 ragged, u32 ctx_param, u32 pshift,
    u32 q_fmt, u32 w_fmt, u32 row_u64, DsIdxFusedSmem& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 r0 = sm.r0, nr = sm.nr;
    dsi_init_8row(sm, slots, positions, 0u, r0, nr, live_rows, seqs, live_ctx, ratio, ragged, tid);
    if (tid < 8u) sm.my_klen[tid] = min(sm.my_klen[tid], max_cols);
    if (tid == 0u) sm.max_klen = min(sm.max_klen, max_cols);
    prim::block_sync();
    u32 my_klen = (warp < nr) ? sm.my_klen[warp] : 0u;
    bool need_any = (warp < nr)
        && ((my_klen > topk) || (ctopk > 0u && ((my_klen + 7u) >> 3u) > ctopk));
    u32 f_cut = 0xFFFFFFFFu, c_cut = 0xFFFFFFFFu, fc_cnt = 0u;
    if (sm.max_klen > 0u && __syncthreads_or(need_any)) {
        u32 rg = lane >> 2u, kr0 = tid >> 3u, c = tid & 7u;
        DsiNvf4QReg qr;
        if (need_any) dsi_load_q_nvf4(q, w, r0 + warp, rg, lane & 3u, q_fmt, w_fmt, qr);
        if (tid == 0u) sm.pass = 0u;
        prim::block_sync();
        while (sm.pass < (sm.same_slot ? 1u : sm.nr)) {
            u32 pass = sm.pass;
            dsi_pick_pass(sm, pass, sm.nr, max_cols, tid);
            if (sm.c_lim > 0u
                && (sm.same_slot || sm.my_klen[pass] > topk
                    || (ctopk > 0u && ((sm.my_klen[pass] + 7u) >> 3u) > ctopk))) {
                bool active = sm.same_slot ? need_any : (warp == pass && need_any);
                auto pref_h = [&](u32 j0, u32 krow) {
                    return dsi_pref_k_nvf4(k_buf, c, lane, j0 + krow, j0 + krow < sm.c_lim,
                                           ragged, pt, sm.cur_slot, ratio, ctx_param, pshift, kd);
                };
                DsiKPref p0 = pref_h(0u, kr0), p1 = pref_h(0u, kr0 + 32u);
                dsi_commit_k_nvf4(p0, sm.st[0], kr0, c);
                dsi_commit_k_nvf4(p1, sm.st[0], kr0 + 32u, c);
                prim::block_sync();
                u32 cur = 0u;
                for (u32 j0 = 0u; j0 < sm.c_lim; j0 += 64u) {
                    bool has_nxt = (j0 + 64u) < sm.c_lim;
                    if (has_nxt) {
                        p0 = pref_h(j0 + 64u, kr0);
                        p1 = pref_h(j0 + 64u, kr0 + 32u);
                    }
                    if (active && j0 < my_klen) {
                        float w0 = 0.0f, w1 = 0.0f;
                        dsi_nvf4_pair<1u>(sm.st[cur], qr, rg, lane, w0, w1);
                        u32 o0, o1;
                        bool ok0, ok1;
                        dsi_fused_fine(w0, w1, j0, j0 + (lane << 1u), my_klen, topk, warp, lane,
                                       cta_buf, row_u64, f_cut, fc_cnt, o0, o1, ok0, ok1);
                        dsi_fused_blk(o0, o1, ok0, ok1, j0, my_klen, topk, ctopk, warp, lane,
                                      cta_buf, row_u64, c_cut, fc_cnt);
                    }
                    if (has_nxt) {
                        u32 nxt = cur ^ 1u;
                        dsi_commit_k_nvf4(p0, sm.st[nxt], kr0, c);
                        dsi_commit_k_nvf4(p1, sm.st[nxt], kr0 + 32u, c);
                        bool ovf = active
                            && ((fc_cnt & 0xFFFFu) >= DSI_FUSED_FFLUSH
                                || (fc_cnt >> 16u) >= DSI_FUSED_CFLUSH);
                        if (__syncthreads_or(ovf)) {
                            dsi_fused_flush(sm, cta_buf, topk, ctopk, row_u64, tid, warp, lane,
                                            active, f_cut, c_cut, fc_cnt);
                        }
                        cur = nxt;
                    }
                }
            }
            if (tid == 0u) sm.pass++;
            prim::block_sync();
        }
    }
    dsi_fused_emit(sm, cta_buf, out, live_rows, topk, ctopk, row_u64, tid, warp, lane, fc_cnt);
    prim::block_sync();
}

TESSERA_FN void dsi_fused_nvf4(
    const void* q, const void* w, const void* k_buf, const u32* slots, const u32* positions,
    u32* out, float* scores, const u32* pt, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx,
    u32 max_cols, u32 ratio, u32 kd, u32 topk, u32 ctopk, u32 ragged, u32 ctx_param, u32 pshift,
    u32 q_fmt, u32 w_fmt, DsIdxFusedSmem& sm) {
    u32 rows = min(nm, live_rows);
    u32 n_groups = (rows + 7u) >> 3u;
    u32 row_u64 = dsi_fused_stride(topk, ctopk);
    u64* cta_buf = reinterpret_cast<u64*>(scores) + u64(blockIdx.x) * 8ull * u64(row_u64);
    if (threadIdx.x == 0u) sm.grp = blockIdx.x;
    prim::block_sync();
    while (sm.grp < n_groups) {
        if (threadIdx.x == 0u) {
            u32 r0 = sm.grp << 3u;
            sm.r0 = r0;
            sm.nr = min(rows - r0, 8u);
        }
        prim::block_sync();
        dsi_fused_group(q, w, k_buf, slots, positions, out, cta_buf, pt, rows, seqs,
                        live_ctx, max_cols, ratio, kd, topk, ctopk, ragged, ctx_param, pshift,
                        q_fmt, w_fmt, row_u64, sm);
        if (threadIdx.x == 0u) sm.grp += gridDim.x;
        prim::block_sync();
    }
}

#endif

}  // namespace

#endif
