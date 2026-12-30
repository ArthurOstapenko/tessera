// Certified 0-ULP 2-level sub-page pruning for NVFP4 sparse indexer.
#if defined(TESSERA_CUDA)

namespace {

#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)

TESSERA_FN bool dsi_prune_page_keep(
    float ub, u32 p_lo, u32 span, u32 mk, u32 my_end, u32 topk, u32 ctopk, bool prune_ok,
    u32 l_off, u32 k_req, u64 f_cut, u64 c_cut) {
    return dsi_keep_ord(
        dsi_ub_ord(ub), p_lo, span, mk, my_end, topk, ctopk, prune_ok, l_off, k_req, f_cut, c_cut);
}

template <typename SkipFn, typename BaseFn>
TESSERA_FN u64 dsi_prune_warp_mask(
    const DsIdxPruneSmem& sm, u32 warp, u32 lane, u32 n, u32 span, float u0, float u1,
    u32 mk, u32 my_end, u32 topk, u32 ctopk, bool prune_ok, u32 k_req,
    SkipFn&& skip_fn, BaseFn&& base_fn) {
    u32 lo = sm.l_off[warp];
    u64 fck = sm.f_cut[warp];
    u64 cck = sm.c_cut[warp];
    auto chk = [&](u32 idx, float uv) -> bool {
        if (idx >= n || skip_fn(idx)) return false;
        return dsi_prune_page_keep(
            uv, base_fn(idx), span, mk, my_end, topk, ctopk, prune_ok, lo, k_req, fck, cck);
    };
    u32 b0 = __ballot_sync(0xFFFFFFFFu, chk(lane << 1u, u0));
    u32 b1 = __ballot_sync(0xFFFFFFFFu, chk((lane << 1u) + 1u, u1));
    return dsi_morton_u64(b0, b1);
}

TESSERA_FN float dsi_prune_any_thr(u32 mk, u32 topk, u32 ctopk, u64 f_cut, u64 c_cut) {
    u32 fo = (mk > topk && f_cut != 0xFFFFFFFFFFFFFFFFull) ? ~u32(f_cut >> 32u) : 0u;
    bool need_c = (ctopk > 0u && ((mk + 7u) >> 3u) > ctopk);
    u32 co = (need_c && c_cut != 0xFFFFFFFFFFFFFFFFull) ? ~u32(c_cut >> 32u) : 0u;
    u32 cut = min((mk > topk) ? fo : 0xFFFFFFFFu, need_c ? co : 0xFFFFFFFFu);
    if (cut == 0u) return __uint_as_float(0xFF800000u);
    if (cut >= 0x7F800000u && cut <= 0x80800000u) return -1.17549435e-38f;
    return dsi_ord_f32_thr(cut - 1u);
}

TESSERA_FN void dsi_prune_score_push(
    float w0, float w1, u32 jh, u32& l_off, u32 mk, u32 my_end, u32 topk, u32 ctopk,
    u32 lane, u64* my_row, u64& f_cut, u64& c_cut, u32& fc_cnt) {
    u32 o0;
    u32 o1;
    u32 kc0 = jh + (lane << 1u);
    bool ok0 = dsi_fused_ord(w0, kc0 < my_end, o0);
    bool ok1 = dsi_fused_ord(w1, kc0 + 1u < my_end, o1);
    if (mk > topk) {
        u32 lkc0 = l_off + (lane << 1u);
        u32 lkc1 = lkc0 + 1u;
        u64 kv0 = ok0 ? ((u64(~o0) << 32u) | u64(kc0)) : 0xFFFFFFFFFFFFFFFFull;
        u64 kv1 = ok1 ? ((u64(~o1) << 32u) | u64(kc0 + 1u)) : 0xFFFFFFFFFFFFFFFFull;
        if (l_off < topk) {
            u64 mx = 0ull;
            if (lkc0 < topk) {
                my_row[lkc0] = kv0;
                mx = max(mx, kv0);
            }
            if (lkc1 < topk) {
                my_row[lkc1] = kv1;
                mx = max(mx, kv1);
            }
#pragma unroll
            for (u32 o = 16u; o > 0u; o >>= 1u) {
                mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
            }
            f_cut = (l_off == 0u) ? mx : max(f_cut, mx);
            if (l_off + 64u > topk) {
                dsi_warp_push2(
                    ok0 && lkc0 >= topk && kv0 < f_cut,
                    ok1 && lkc1 >= topk && kv1 < f_cut,
                    o0, o1, kc0, lane, my_row + u64(topk + 1u), fc_cnt);
            }
        } else {
            dsi_warp_push2(
                ok0 && kv0 < f_cut,
                ok1 && kv1 < f_cut,
                o0, o1, kc0, lane, my_row + u64(topk + 1u), fc_cnt);
        }
    }
    if (ctopk > 0u && ((mk + 7u) >> 3u) > ctopk) {
        u32 my_nblk = (mk + 7u) >> 3u;
        u32 bmx = max(ok0 ? o0 : 0u, ok1 ? o1 : 0u);
        bmx = max(bmx, __shfl_xor_sync(0xFFFFFFFFu, bmx, 1u));
        bmx = max(bmx, __shfl_xor_sync(0xFFFFFFFFu, bmx, 2u));
        u32 b = (jh >> 3u) + (lane >> 2u);
        u32 lb_base = l_off >> 3u;
        u32 lb = lb_base + (lane >> 2u);
        u32 c_off = topk + 1u + DSI_FUSED_FCAP;
        bool own = (lane & 3u) == 0u;
        if (own && b + 1u == my_nblk) {
            bmx = 0xFF800000u;
        }
        bool b_ok = own && (b < ((my_end + 7u) >> 3u)) && (bmx > 0u);
        u64 ckv = b_ok ? ((u64(~bmx) << 32u) | u64(b)) : 0xFFFFFFFFFFFFFFFFull;
        if (lb_base < ctopk) {
            u64* c_st = my_row + u64(c_off);
            u64 mx = 0ull;
            if (own && lb < ctopk) {
                c_st[lb] = ckv;
                mx = ckv;
            }
#pragma unroll
            for (u32 o = 16u; o > 0u; o >>= 1u) {
                mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
            }
            c_cut = (lb_base == 0u) ? mx : max(c_cut, mx);
            if (lb_base + 8u > ctopk) {
                dsi_warp_push1(
                    b_ok && lb >= ctopk && ckv < c_cut,
                    bmx, b, lane, my_row + u64(c_off + ctopk + 1u), fc_cnt);
            }
        } else {
            dsi_warp_push1(
                b_ok && ckv < c_cut,
                bmx, b, lane, my_row + u64(c_off + ctopk + 1u), fc_cnt);
        }
    }
    l_off += 64u;
}

TESSERA_FN u32 dsi_cut_ord(u64 ck) {
    return (ck == 0xFFFFFFFFFFFFFFFFull) ? 0u : ~u32(ck >> 32u);
}

TESSERA_FN void dsi_prune_fast_push(
    float w0, float w1, float any_cut_f, u32 jh, u32 mk, u32 topk, u32 ctopk, u32 warp,
    u32 lane, DsIdxPruneSmem& sm, u32& fc) {
    if (!__any_sync(0xFFFFFFFFu, fmaxf(w0, w1) > any_cut_f)) return;
    u64* my_row = sm.cta_buf + u64(warp) * u64(sm.row_u64);
    u32 o0;
    u32 o1;
    bool ok0 = dsi_fused_ord(w0, true, o0);
    bool ok1 = dsi_fused_ord(w1, true, o1);
    u32 mxo = max(o0, o1);
    if (mk > topk) {
        u64 fck = sm.f_cut[warp];
        if (__any_sync(0xFFFFFFFFu, mxo >= dsi_cut_ord(fck))) {
            u32 kc0 = jh + (lane << 1u);
            dsi_warp_push2(
                ok0 && ((u64(~o0) << 32u) | u64(kc0)) < fck,
                ok1 && ((u64(~o1) << 32u) | u64(kc0 + 1u)) < fck,
                o0, o1, kc0, lane, my_row + u64(topk + 1u), fc);
        }
    }
    if (ctopk > 0u && ((mk + 7u) >> 3u) > ctopk) {
        u64 cck = sm.c_cut[warp];
        if (__any_sync(0xFFFFFFFFu, mxo >= dsi_cut_ord(cck))) {
            u32 bmx = mxo;
            bmx = max(bmx, __shfl_xor_sync(0xFFFFFFFFu, bmx, 1u));
            bmx = max(bmx, __shfl_xor_sync(0xFFFFFFFFu, bmx, 2u));
            u32 b = (jh >> 3u) + (lane >> 2u);
            bool hit = ((lane & 3u) == 0u) && (bmx > 0u)
                && ((u64(~bmx) << 32u) | u64(b)) < cck;
            dsi_warp_push1(
                hit, bmx, b, lane, my_row + u64(topk + 1u + DSI_FUSED_FCAP + ctopk + 1u), fc);
        }
    }
}

TESSERA_FN void dsi_prune_flush_sm(
    u32* hist_base, DsIdxPruneSmem& sm, u32 topk, u32 ctopk, u32 warp, u32 lane,
    bool active, u32 min_pend_f, u32 min_pend_c) {
    u32* hist = hist_base + (warp << 8u);
    u64* my_row = sm.cta_buf + u64(warp) * u64(sm.row_u64);
    u32 fc_cnt = sm.fc_cnt[warp];
#pragma unroll 1
    for (u32 kind = 0u; kind < (ctopk > 0u ? 2u : 1u); kind++) {
        u32 cnt = (kind == 0u) ? (fc_cnt & 0xFFFFu) : (fc_cnt >> 16u);
        u32 min_p = (kind == 0u) ? min_pend_f : min_pend_c;
        if (!active || cnt < min_p) continue;
        u32 k = (kind == 0u) ? topk : ctopk;
        u64* st = my_row + (kind ? u64(topk + 1u + DSI_FUSED_FCAP) : 0ull);
        u64 hint = (kind == 0u) ? sm.f_cut[warp] : sm.c_cut[warp];
        u64 ck = dsi_warp_rx_rep(st, k, st + u64(k + 1u), cnt, lane, hist, hint);
        if (lane == 0u) {
            if (kind == 0u) {
                sm.f_cut[warp] = ck;
            } else {
                sm.c_cut[warp] = ck;
            }
        }
        fc_cnt = (kind == 0u) ? (fc_cnt & 0xFFFF0000u) : (fc_cnt & 0x0000FFFFu);
    }
    if (active && lane == 0u) {
        sm.fc_cnt[warp] = fc_cnt;
    }
    __syncwarp();
    prim::block_sync();
}

// Single-call-site pure-fast_al8 unified page/range streamer.
TESSERA_FN void dsi_prune_stream_once(
    const void* k_buf, const DsiNvf4QReg& qr, u32 my_end, u32 max_cols, u32 topk, u32 ctopk,
    u32 ratio, u32 kd, u32 pshift, bool prune_ok, u32 tid, u32 warp,
    u32 lane, bool active, DsIdxPruneSmem& sm) {
    bool is_rng = (sm.st_is_rng != 0u);
    u32 r0 = sm.st_r0;
    u32 r1 = sm.st_r1;
    u32 total_p = is_rng ? ((r1 > r0) ? ((r1 - r0 + 63u) >> 6u) : 0u) : sm.st_np;
    if (total_p == 0u) return;
    const u8* k_base = static_cast<const u8*>(k_buf);
    u32 k_req = max(topk, ctopk << 3u);
    u32 mk = sm.my_klen[warp];
    u32 kr = tid >> 3u;
    u32 c = tid & 7u;
    auto pj0 = [&](u32 idx) -> u32 {
        return is_rng ? (r0 + (idx << 6u)) : (sm.surv_p[idx] << 6u);
    };
    auto plim = [&](u32 jh) -> u32 {
        return is_rng ? min(jh + 64u, r1) : min(jh + 64u, sm.c_lim);
    };
    u32 lo = active ? sm.l_off[warp] : 0u;
    u32 fc = active ? sm.fc_cnt[warp] : 0u;
    float any_cut_f = active
        ? dsi_prune_any_thr(mk, topk, ctopk, sm.f_cut[warp], sm.c_cut[warp])
        : 0.0f;
    for (u32 h = 0u; h < 4u && h < total_p; h++) {
        u32 jh = pj0(h);
        u32 lim = plim(jh);
        DsiKPrefAl8 pf = dsi_pref_k_al8(k_base, c, lane, jh + (warp << 2u), lim, sm, ratio, kd, pshift);
        dsi_commit_k_al8(pf, jh + kr < lim, sm.u.st[0][h], kr, c);
    }
    prim::block_sync();
    u32 last_cur = 0u;
    for (u32 i0 = 0u; i0 < total_p; i0 += 4u) {
        u32 cur = (i0 >> 2u) & 1u;
        u32 nxt = cur ^ 1u;
        last_cur = cur;
        bool sp_keep = true;
        if (active && is_rng && sm.bailed != 0u && sm.sp_ub_cached != 0u && prune_ok
            && ((r0 & 255u) == 0u)) {
            u32 sp = (r0 >> 8u) + (i0 >> 2u);
            if (sp >= sm.sp_beg && sp < sm.sp_end) {
                u32 sp_ord = __ldg(
                    sm.sp_cache_base + u64(warp) * u64(dsi_sp_stride(max_cols))
                    + u64(sp - sm.sp_beg));
                sp_keep = dsi_keep_ord(
                    sp_ord, sp << 8u, 256u, mk, my_end, topk, ctopk,
                    true, lo, k_req, sm.f_cut[warp], sm.c_cut[warp]);
            }
        }
#pragma unroll 1
        for (u32 h = 0u; h < 4u && (i0 + h) < total_p; h++) {
            u32 idx = i0 + h;
            u32 jh = pj0(idx);
            u32 lim = plim(jh);
            bool has_nh = (idx + 4u) < total_p;
            u32 njh = 0u, nlim = 0u;
            DsiKPrefAl8 pf;
            if (has_nh) {
                njh = pj0(idx + 4u);
                nlim = plim(njh);
                pf = dsi_pref_k_al8(k_base, c, lane, njh + (warp << 2u), nlim, sm, ratio, kd, pshift);
            }
            if (active && jh < my_end && sp_keep
                && (is_rng || (((sm.warp_mask[warp] >> idx) & 1ull) != 0ull))) {
                float w0 = 0.0f;
                float w1 = 0.0f;
                dsi_nvf4_pair_stage(sm.u.st[cur][h], qr, lane, w0, w1);
                if (lo >= k_req && (jh + 64u) == lim && (jh + 64u) < my_end) {
                    dsi_prune_fast_push(w0, w1, any_cut_f, jh, mk, topk, ctopk, warp, lane, sm, fc);
                    lo += 64u;
                } else {
                    u64 fck = sm.f_cut[warp];
                    u64 cck = sm.c_cut[warp];
                    dsi_prune_score_push(
                        w0, w1, jh, lo, mk, my_end, topk, ctopk, lane,
                        sm.cta_buf + u64(warp) * u64(sm.row_u64), fck, cck, fc);
                    if (lane == 0u) {
                        sm.f_cut[warp] = fck;
                        sm.c_cut[warp] = cck;
                    }
                    if (lo >= k_req) {
                        any_cut_f = dsi_prune_any_thr(mk, topk, ctopk, fck, cck);
                    }
                }
            }
            if (has_nh) {
                dsi_commit_k_al8(pf, njh + kr < nlim, sm.u.st[nxt][h], kr, c);
            }
        }
        bool last_it = (i0 + 4u >= total_p);
        u32 fl = sm.st_flush;
        bool force_fl = last_it && (fl == 1u);
        bool piggy_fl = last_it && (fl == 2u);
        u32 f_thr = force_fl
            ? 1u
            : ((piggy_fl && ctopk <= topk) ? 1024u : DSI_FUSED_FFLUSH);
        u32 c_thr = force_fl
            ? 1u
            : (piggy_fl ? 1024u : DSI_FUSED_CFLUSH);
        bool need_flush = active && ((fc & 0xFFFFu) >= f_thr || (ctopk > 0u && (fc >> 16u) >= c_thr));
        if (__syncthreads_or(need_flush)) {
            if (active && lane == 0u) {
                sm.fc_cnt[warp] = fc;
            }
            __syncwarp();
            u32 mp_f = force_fl ? 1u : ((ctopk > topk) ? 512u : (piggy_fl ? 256u : 512u));
            u32 mp_c = force_fl ? 1u : (piggy_fl ? 256u : 1024u);
            dsi_prune_flush_sm(
                reinterpret_cast<u32*>(&sm.u.st[last_cur][0]), sm, topk, ctopk,
                warp, lane, active, mp_f, mp_c);
            if (active) {
                fc = sm.fc_cnt[warp];
                any_cut_f = dsi_prune_any_thr(mk, topk, ctopk, sm.f_cut[warp], sm.c_cut[warp]);
            }
        }
    }
    if (active && lane == 0u) {
        sm.l_off[warp] = lo;
        sm.fc_cnt[warp] = fc;
    }
    prim::block_sync();
}

// Rare fallback for unaligned k_buf.
TESSERA_FN void dsi_prune_slow_scan(
    const void* k_buf, const u32* pt, const DsiNvf4QReg& qr, u32 my_end, u32 topk, u32 ctopk,
    u32 ratio, u32 kd, u32 ragged, u32 ctx_param, u32 pshift, u32 tid, u32 warp, u32 lane, bool active, DsIdxPruneSmem& sm) {
    u32 r0 = sm.k_start, r1 = sm.c_lim, total_p = (r1 > r0) ? ((r1 - r0 + 63u) >> 6u) : 0u;
    if (total_p == 0u) return;
    u32 mk = sm.my_klen[warp], kr = tid >> 3u, c = tid & 7u, lo = active ? sm.l_off[warp] : 0u, fc = active ? sm.fc_cnt[warp] : 0u;
    u64* my_row = sm.cta_buf + u64(warp) * u64(sm.row_u64);
    u64 fck = active ? sm.f_cut[warp] : 0xFFFFFFFFFFFFFFFFull, cck = active ? sm.c_cut[warp] : 0xFFFFFFFFFFFFFFFFull;
    for (u32 idx = 0u; idx < total_p; idx++) {
        u32 jh = r0 + (idx << 6u), lim = min(jh + 64u, r1);
        dsi_commit_k_nvf4(dsi_pref_k_nvf4(k_buf, c, lane, jh + kr, jh + kr < lim, ragged, pt, sm.cur_slot, ratio, ctx_param, pshift, kd), sm.u.st[0][0], kr, c);
        prim::block_sync();
        if (active && jh < my_end) { float w0 = 0.0f, w1 = 0.0f; dsi_nvf4_pair_stage(sm.u.st[0][0], qr, lane, w0, w1); dsi_prune_score_push(w0, w1, jh, lo, mk, my_end, topk, ctopk, lane, my_row, fck, cck, fc); }
        bool need_flush = active && ((fc & 0xFFFFu) >= DSI_FUSED_FFLUSH || (ctopk > 0u && (fc >> 16u) >= DSI_FUSED_CFLUSH));
        if (__syncthreads_or(need_flush)) {
            if (active && lane == 0u) { sm.f_cut[warp] = fck; sm.c_cut[warp] = cck; sm.fc_cnt[warp] = fc; }
            __syncwarp(); dsi_prune_flush_sm(reinterpret_cast<u32*>(&sm.u.st[1][0]), sm, topk, ctopk, warp, lane, active, DSI_FUSED_PIGGY, DSI_FUSED_PIGGY);
            if (active) { fc = sm.fc_cnt[warp]; fck = sm.f_cut[warp]; cck = sm.c_cut[warp]; }
        }
    }
    if (active && lane == 0u) { sm.f_cut[warp] = fck; sm.c_cut[warp] = cck; sm.l_off[warp] = lo; sm.fc_cnt[warp] = fc; }
    prim::block_sync();
}

// Unified single-call-site 2-level pruning state machine.
TESSERA_FN void dsi_prune_scan_loop(
    const void* k_buf, const u32* pt, float* scores, const DsiNvf4QReg& qr, u32 my_end,
    u32 seqs, u32 max_cols, u32 w_ctas, u32 topk, u32 ctopk, u32 ratio, u32 kd, u32 ragged,
    u32 ctx_param, u32 pshift, bool fast_al8, bool prune_ok, u32 tid, u32 warp, u32 lane,
    bool active, DsIdxPruneSmem& sm) {
    u32 k_req = max(topk, ctopk << 3u);
    u32 rg = lane >> 2u;
    u32 t = lane & 3u;
    u32 mk = sm.my_klen[warp];
    if (lane == 0u) {
        sm.top_sp_u[warp][0] = -1.0e38f;
        sm.top_sp_u[warp][1] = -1.0e38f;
        sm.top_sp_id[warp][0] = 0xFFFFFFFFu;
        sm.top_sp_id[warp][1] = 0xFFFFFFFFu;
        sm.warp_mask[warp] = 0ull;
        sm.warp_sp_mask[warp] = 0ull;
    }
    if (tid == 0u) {
        if (fast_al8) {
            u64 db = u64(sm.cur_slot) * u64(ctx_param);
            sm.dense_base = db;
            sm.pt_slot = pt + db;
        }
        sm.cp = dsi_prune_cert_ptrs(scores, w_ctas, topk, ctopk, seqs, max_cols, sm.cur_slot);
        sm.sp_cache_base = dsi_sp_cache(scores, w_ctas, topk, ctopk, seqs, max_cols, blockIdx.x);
        u32 p_beg = sm.k_start >> 6u;
        u32 p_end_f = sm.c_lim >> 6u;
        u32 n_full = (p_end_f > p_beg) ? (p_end_f - p_beg) : 0u;
        u32 tail_p = max((((topk + 63u) >> 6u) * 2u + 3u) & ~3u, 16u);
        u32 front_end = (p_beg + 7u) & ~3u;
        u32 tail_beg = (p_end_f > tail_p) ? ((p_end_f - tail_p) & ~3u) : p_beg;
        sm.cert_pages = dsi_prune_sk_ptr(scores, w_ctas, topk, ctopk)[sm.cur_slot] >> 6u;
        u32 n_sp_mid = (tail_beg > front_end) ? ((tail_beg - front_end) >> 2u) : 0u;
        u32 min_mid = (ctopk > 0u) ? max(((ctopk + 31u) >> 5u) + 16u, 32u) : 16u;
        sm.do_prune = ((n_full >= tail_p + 64u) && (n_sp_mid > min_mid) && (tail_beg <= sm.cert_pages))
            ? 1u
            : 0u;
        sm.front_p = front_end;
        sm.tail_p = tail_beg;
        sm.sp_beg = front_end >> 2u;
        sm.sp_end = tail_beg >> 2u;
        u32 c_seed = ((ctopk + 31u) >> 5u) + ((ctopk + 63u) >> 6u);
        sm.tgt_seed = (ctopk > 0u) ? min(DSI_PRUNE_MAX_SEED, min(n_sp_mid >> 1u, c_seed)) : 12u;
        sm.n_seed_sp = 0u;
        sm.seed_cur = 0u;
        sm.tested_p = 0u;
        sm.kept_p = 0u;
        sm.bailed = 0u;
        sm.seed_win_mask = 0ull;
        sm.sp_ub_cached = 0u;
        sm.win_tested_p = 0u;
        sm.l2_tested_p = 0u;
        sm.l2_kept_p = 0u;
        sm.bail_checked = 0u;
        sm.n_sp_surv = 0u;
        sm.phase = sm.do_prune ? 1u : 0u;
    }
    prim::block_sync();
    for (;;) {
        u32 ph = sm.phase;
        prim::block_sync();
        if (ph == 99u) break;
        if (tid == 0u) {
            sm.do_ub = 0u;
            sm.ub_is_sp = 1u;
            sm.do_st = 0u;
        }
        if (ph == 0u) {
            if (tid == 0u) {
                sm.st_is_rng = 1u;
                sm.st_r0 = sm.k_start;
                sm.st_r1 = sm.c_lim;
                sm.st_flush = 0u;
                sm.do_st = 1u;
                sm.phase = 99u;
            }
        } else if (ph == 1u) {
            if (tid == 0u) {
                sm.st_is_rng = 1u;
                sm.st_r0 = sm.tail_p << 6u;
                sm.st_r1 = sm.c_lim;
                sm.st_flush = 0u;
                sm.do_st = 1u;
                sm.phase = 2u;
            }
        } else if (ph == 2u) {
            if (tid == 0u) {
                sm.st_is_rng = 1u;
                sm.st_r0 = sm.k_start;
                sm.st_r1 = sm.front_p << 6u;
                sm.st_flush = 0u;
                sm.do_st = 1u;
                sm.phase = 3u;
            }
        } else if (ph == 3u) {
            if (ctopk > 0u && tid < 256u) {
                reinterpret_cast<u64*>(&sm.u.st[1][1])[tid] = 0xFFFFFFFFFFFFFFFFull;
            }
            if (tid == 0u) {
                sm.cur_sp0 = sm.sp_beg;
                sm.seed_cur = 0u;
                sm.n_sp_surv = 0u;
                sm.win_tested_p = 0u;
                sm.phase = (sm.sp_end - sm.sp_beg >= 32u) ? 4u : 6u;
            }
        } else if (ph == 4u) {
            if (tid == 0u) {
                sm.ub_mode = 0u;
                sm.do_ub = 1u;
                sm.ub_is_sp = 1u;
            }
        } else if (ph == 5u) {
            u32 s0 = sm.cur_s0;
            u32 ns = sm.n_seed_sp;
            u32 nb = min(16u, ns - s0);
            if (tid < nb * 4u) {
                sm.surv_p[tid] = (sm.seed_sp[s0 + (tid >> 2u)] << 2u) + (tid & 3u);
            }
            if (lane == 0u) {
                sm.warp_mask[warp] = active ? ~0ull : 0ull;
            }
            prim::block_sync();
            if (tid == 0u) {
                u32 nxt_s0 = s0 + nb;
                sm.st_is_rng = 0u;
                sm.st_np = nb * 4u;
                sm.st_flush = (nxt_s0 >= ns) ? 1u : 0u;
                sm.do_st = (nb > 0u) ? 1u : 0u;
                sm.cur_s0 = nxt_s0;
                if (nxt_s0 >= ns) {
                    sm.cur_sp0 = sm.sp_beg;
                    sm.seed_cur = 0u;
                    sm.phase = 6u;
                }
            }
        } else if (ph == 6u) {
            if (sm.bailed != 0u) {
                if (tid == 0u) {
                    u32 sp0 = sm.cur_sp0;
                    u32 sc = sm.seed_cur;
                    u32 ns = sm.n_seed_sp;
                    while (sc < ns && sm.seed_sp[sc] < sp0) sc++;
                    while (sp0 < sm.sp_end && sc < ns && sm.seed_sp[sc] == sp0) {
                        sp0++;
                        sc++;
                    }
                    u32 nxt = (sc < ns) ? min(sm.sp_end, sm.seed_sp[sc]) : sm.sp_end;
                    sm.seed_cur = sc;
                    sm.st_is_rng = 1u;
                    sm.st_r0 = sp0 << 8u;
                    sm.st_r1 = nxt << 8u;
                    sm.st_flush = 0u;
                    sm.do_st = (nxt > sp0) ? 1u : 0u;
                    sm.cur_sp0 = nxt;
                    sm.phase = (nxt >= sm.sp_end) ? 99u : 6u;
                }
            } else if (sm.sp_ub_cached != 0u) {
                dsi_cached_sp(
                    scores, w_ctas, topk, ctopk, seqs, max_cols, mk, my_end,
                    prune_ok, k_req, tid, warp, lane, active, sm);
            } else {
                u32 sp0 = sm.cur_sp0;
                u32 n_sp = min(64u, sm.sp_end - sp0);
                if (tid < 64u) {
                    sm.cand_p[tid] = (tid < n_sp) ? (sp0 + tid) : 0u;
                }
                if (tid == 0u) {
                    u32 sc = sm.seed_cur;
                    u32 ns = sm.n_seed_sp;
                    while (sc < ns && sm.seed_sp[sc] < sp0) sc++;
                    u64 swm = 0ull;
                    while (sc < ns && sm.seed_sp[sc] < sp0 + n_sp) {
                        swm |= (1ull << (sm.seed_sp[sc] - sp0));
                        sc++;
                    }
                    sm.seed_cur = sc;
                    sm.seed_win_mask = swm;
                    sm.n_sp_cur = n_sp;
                    sm.ub_mode = 1u;
                    sm.ub_n = n_sp;
                    sm.do_ub = 1u;
                    sm.ub_is_sp = 1u;
                }
            }
        } else if (ph == 7u) {
            bool skip_l2 = (sm.sp_ub_cached != 0u) && (sm.l2_tested_p >= 256u) && (sm.l2_kept_p * 100u >= sm.l2_tested_p * 92u);
            if (skip_l2) {
                u32 nss = sm.n_sp_surv, take = min(16u, nss), n_fp = take << 2u;
                if (tid < n_fp) sm.surv_p[tid] = (sm.sp_list[tid >> 2u] << 2u) + (tid & 3u);
                if (lane == 0u) {
                    u64 mask_t = (take == 16u) ? 0xFFFFull : ((1ull << take) - 1ull);
                    u64 wm = active ? (sm.warp_sp_mask[warp] & mask_t) : 0ull;
                    wm = (wm | (wm << 24u)) & 0x000000FF000000FFull; wm = (wm | (wm << 12u)) & 0x000F000F000F000Full;
                    wm = (wm | (wm <<  6u)) & 0x0303030303030303ull; wm = (wm | (wm <<  3u)) & 0x1111111111111111ull;
                    sm.warp_mask[warp] = wm * 0xFull; sm.warp_sp_mask[warp] >>= take;
                }
                prim::block_sync();
                if (tid == 0u) {
                    u32 rem = nss - take;
                    u32 take_tp = (rem == 0u) ? sm.win_tested_p : min(sm.win_tested_p, max(64u, (sm.win_tested_p * take) / nss));
                    sm.tested_p += take_tp; sm.win_tested_p -= take_tp; sm.kept_p += n_fp;
                    if (sm.sp_ub_cached != 0u && sm.bail_checked == 1u && sm.tested_p >= 512u && sm.kept_p * 100u >= sm.tested_p * 92u && sm.sp_end > sm.cur_sp0 + 64u) sm.bail_checked = 2u;
                    for (u32 i = 0u; i < rem; i++) sm.sp_list[i] = sm.sp_list[i + take];
                    sm.n_sp_surv = rem; sm.cur_s0 = 0u; sm.n_surv = n_fp;
                    sm.st_is_rng = 0u; sm.st_np = n_fp; sm.st_flush = 2u; sm.do_st = 1u;
                    if (sm.bail_checked != 2u && rem < 16u && sm.cur_sp0 < sm.sp_end) sm.phase = 6u;
                    else if (rem > 0u) sm.phase = 7u;
                    else sm.phase = (sm.cur_sp0 >= sm.sp_end) ? 99u : 6u;
                }
            } else {
                u32 n_fp = min(16u, sm.n_sp_surv - sm.cur_s0) << 2u;
                if (tid < n_fp) { u32 sp_e = sm.sp_list[sm.cur_s0 + (tid >> 2u)]; sm.cand_p[tid] = (((sm.sp_ub_cached != 0u) ? sp_e : (sm.cur_sp0 + sp_e)) << 2u) + (tid & 3u); }
                if (tid == 0u) { sm.ub_mode = 2u; sm.ub_n = n_fp; sm.do_ub = 1u; sm.ub_is_sp = 0u; }
            }
        }
        prim::block_sync();
        if (sm.do_ub != 0u) {
            u32 kr = tid >> 3u, c = tid & 7u;
            auto pref_ub = [&](u32 sp_base, u32 n_c, u32 dst_buf, DsiKPrefAl8& pf0, DsiKPrefAl8& pf1) {
                bool ok = (kr < n_c), um0 = (sm.ub_mode == 0u), is_sp = (sm.ub_is_sp != 0u);
                u32 pid = ok ? (um0 ? (sp_base + kr) : sm.cand_p[kr]) : 0u;
                pf0 = {make_uint2(0u, 0u), make_uint2(0u, 0u)}; pf1 = {make_uint2(0u, 0u), make_uint2(0u, 0u)};
                if (ok) {
                    const uint2* r0 = reinterpret_cast<const uint2*>((is_sp ? sm.cp.scent0 : sm.cp.cent0) + u64(pid) * 72ull);
                    const uint2* r1 = reinterpret_cast<const uint2*>((is_sp ? sm.cp.scent1 : sm.cp.cent1) + u64(pid) * 72ull);
                    pf0.v = __ldg(r0 + c); pf1.v = __ldg(r1 + c);
                    if (c == 7u) { pf0.vt = __ldg(r0 + 8u); pf1.vt = __ldg(r1 + 8u); }
                }
                if (tid < 64u) {
                    const float4* rad_b = is_sp ? sm.cp.srad : sm.cp.rad;
                    float4 rv = (tid < n_c) ? __ldg(&rad_b[um0 ? (sp_base + tid) : sm.cand_p[tid]]) : make_float4(0.f, 0.f, 0.f, 0.f);
                    reinterpret_cast<float4*>(&sm.u.st[1][0])[(dst_buf << 6u) + tid] = rv;
                }
            };
            auto commit_ub = [&](u32 buf, u32 n_c, const DsiKPrefAl8& pf0, const DsiKPrefAl8& pf1) {
                bool ok = (kr < n_c);
                dsi_commit_k_al8(pf0, ok, sm.u.st[0][buf << 1u], kr, c);
                dsi_commit_k_al8(pf1, ok, sm.u.st[0][(buf << 1u) + 1u], kr, c);
            };
            u32 sp_cur = (sm.ub_mode == 0u) ? sm.sp_beg : 0u;
            { u32 n0 = (sm.ub_mode == 0u) ? min(64u, sm.sp_end - sp_cur) : sm.ub_n; DsiKPrefAl8 pf0, pf1; pref_ub(sp_cur, n0, 0u, pf0, pf1); commit_ub(0u, n0, pf0, pf1); }
            if (sm.ub_mode == 0u) {
                if (ctopk > 0u) {
                    if (tid < 128u) reinterpret_cast<u32*>(&sm.u.st[1][2])[tid] = 0u;
                    if (tid == 0u) sm.seed_cur = 0u;
                } else if (lane == 0u) {
                    sm.top_sp_u[warp][0] = -1.0e38f; sm.top_sp_u[warp][1] = -1.0e38f;
                    sm.top_sp_id[warp][0] = 0xFFFFFFFFu; sm.top_sp_id[warp][1] = 0xFFFFFFFFu;
                }
            }
            prim::block_sync();
            u32 cur_b = 0u;
            for (;;) {
                DsiKPrefAl8 pf0, pf1;
                if (sm.ub_mode == 0u && sp_cur + 64u < sm.sp_end) pref_ub(sp_cur + 64u, min(64u, sm.sp_end - (sp_cur + 64u)), cur_b ^ 1u, pf0, pf1);
                float u0 = 0.f, u1 = 0.f;
                if (active && prune_ok) dsi_nvf4_pair_ub_s(sm, cur_b, qr, warp, rg, t, lane, u0, u1);
                u32 um = sm.ub_mode, sp_lim = (um == 0u) ? sm.sp_end : 1u, n = (um == 0u) ? min(64u, sp_lim - sp_cur) : sm.ub_n;
                u32 sp_nxt = sp_cur + 64u; bool has_nxt = (um == 0u) && (sp_nxt < sp_lim);
                if (has_nxt) commit_ub(cur_b ^ 1u, min(64u, sp_lim - sp_nxt), pf0, pf1);
                if (um == 0u) {
                    u32 o0_c = 0xFFFFFFFFu;
                    u32 o1_c = 0xFFFFFFFFu;
                    if (active && (lane << 1u) < n) {
                        u32 sp_stride = dsi_sp_stride(max_cols);
                        uint2* my_cache2 = reinterpret_cast<uint2*>(
                            sm.sp_cache_base + u64(warp) * u64(sp_stride));
                        o0_c = prune_ok ? dsi_ub_ord(u0) : 0xFFFFFFFFu;
                        o1_c = (prune_ok && ((lane << 1u) + 1u) < n) ? dsi_ub_ord(u1) : 0xFFFFFFFFu;
                        my_cache2[((sp_cur - sm.sp_beg) >> 1u) + lane] = make_uint2(o0_c, o1_c);
                    }
                    if (ctopk > 0u) {
                        u64* top_kv = reinterpret_cast<u64*>(&sm.u.st[1][1]);
                        u32* cur_ord = reinterpret_cast<u32*>(&sm.u.st[1][2]) + (cur_b << 6u);
                        if (active && prune_ok) {
                            u32 i0 = lane << 1u;
                            u32 s0 = sp_cur + i0;
                            u32 s1 = s0 + 1u;
                            if (i0 < n && ((s0 << 8u) + 256u) < my_end && o0_c != 0xFFFFFFFFu) {
                                atomicMax(&cur_ord[i0], o0_c);
                            }
                            if (i0 + 1u < n && ((s1 << 8u) + 256u) < my_end && o1_c != 0xFFFFFFFFu) {
                                atomicMax(&cur_ord[i0 + 1u], o1_c);
                            }
                        }
                        prim::block_sync();
                        if (warp == 0u) {
                            u32 ts = sm.tgt_seed;
                            u32 pend = sm.seed_cur;
                            u64 kth = (ts > 0u) ? top_kv[ts - 1u] : 0ull;
                            u32 cut_o = (kth != 0xFFFFFFFFFFFFFFFFull) ? ~u32(kth >> 32u) : 0u;
                            u32 o0 = (lane < n) ? cur_ord[lane] : 0u;
                            u32 o1 = (lane + 32u < n) ? cur_ord[lane + 32u] : 0u;
                            cur_ord[lane] = 0u;
                            cur_ord[lane + 32u] = 0u;
                            bool h0 = (ts > 0u) && (o0 > cut_o);
                            bool h1 = (ts > 0u) && (o1 > cut_o);
                            u32 m0 = __ballot_sync(0xFFFFFFFFu, h0);
                            u32 m1 = __ballot_sync(0xFFFFFFFFu, h1);
                            u32 c0 = __popc(m0), c1 = __popc(m1), lm = (1u << lane) - 1u;
                            if (h0) top_kv[ts + pend + __popc(m0 & lm)] = (u64(~o0) << 32u) | u64(sp_cur + lane);
                            if (h1) top_kv[ts + pend + c0 + __popc(m1 & lm)] = (u64(~o1) << 32u) | u64(sp_cur + lane + 32u);
                            pend += c0 + c1;
                            if (ts > 0u && pend > 0u && (pend + 64u > 256u - ts || !has_nxt)) {
                                __syncwarp();
                                dsi_warp_bitonic<u64>(top_kv, ts + pend, lane, 0xFFFFFFFFFFFFFFFFull);
                                pend = 0u;
                            }
                            if (lane == 0u) sm.seed_cur = pend;
                        }
                        if (!has_nxt) {
                            prim::block_sync();
                            if (warp == 0u) {
                                u32 ts = sm.tgt_seed, ns = 0u;
                                if (lane == 0u) {
                                    for (u32 i = 0u; i < ts; i++) if (top_kv[i] != 0xFFFFFFFFFFFFFFFFull) sm.seed_sp[ns++] = u32(top_kv[i]);
                                    sm.n_seed_sp = ns;
                                }
                                __syncwarp(); dsi_warp_bitonic<u32>(sm.seed_sp, sm.n_seed_sp, lane, 0xFFFFFFFFu);
                                if (lane == 0u) { sm.sp_ub_cached = 1u; sm.cur_s0 = 0u; sm.seed_cur = 0u; sm.cur_sp0 = sm.sp_beg; sm.phase = (ns > 0u) ? 5u : 6u; }
                            }
                            break;
                        }
                    } else {
                        if (active && prune_ok) {
                            float b0u = -1.0e38f, b1u = -1.0e38f;
                            u32 b0i = 0xFFFFFFFFu, b1i = 0xFFFFFFFFu;
                            auto mg = [&](float uv, u32 id) {
                                if (id == 0xFFFFFFFFu || id == b0i || id == b1i) return;
                                if (uv > b0u) {
                                    b1u = b0u; b1i = b0i; b0u = uv; b0i = id;
                                } else if (uv > b1u) {
                                    b1u = uv; b1i = id;
                                }
                            };
                            if (lane == 0u) {
                                mg(sm.top_sp_u[warp][0], sm.top_sp_id[warp][0]);
                                mg(sm.top_sp_u[warp][1], sm.top_sp_id[warp][1]);
                            }
                            u32 i0 = lane << 1u;
                            u32 s0 = sp_cur + i0;
                            u32 s1 = s0 + 1u;
                            if (i0 < n && ((s0 << 8u) + 256u) < my_end && isfinite(u0)) mg(u0, s0);
                            if (i0 + 1u < n && ((s1 << 8u) + 256u) < my_end && isfinite(u1)) mg(u1, s1);
#pragma unroll
                            for (u32 o = 16u; o > 0u; o >>= 1u) {
                                mg(__shfl_xor_sync(0xFFFFFFFFu, b0u, o),
                                   __shfl_xor_sync(0xFFFFFFFFu, b0i, o));
                                mg(__shfl_xor_sync(0xFFFFFFFFu, b1u, o),
                                   __shfl_xor_sync(0xFFFFFFFFu, b1i, o));
                            }
                            if (lane == 0u) {
                                sm.top_sp_u[warp][0] = b0u;
                                sm.top_sp_id[warp][0] = b0i;
                                sm.top_sp_u[warp][1] = b1u;
                                sm.top_sp_id[warp][1] = b1i;
                            }
                        }
                        if (has_nxt) {
                            prim::block_sync();
                        } else {
                            prim::block_sync();
                            if (tid == 0u) {
                                u32 ns = 0u, ts = sm.tgt_seed;
                                for (u32 sk_i = 0u; sk_i < 2u && ns < ts; sk_i++) {
                                    for (u32 w = 0u; w < sm.nr && ns < ts; w++) {
                                        u32 id = sm.top_sp_id[w][sk_i]; if (id == 0xFFFFFFFFu) continue;
                                        bool dup = false; for (u32 k = 0u; k < ns; k++) if (sm.seed_sp[k] == id) dup = true;
                                        if (!dup) sm.seed_sp[ns++] = id;
                                    }
                                }
                                for (u32 i = 1u; i < ns; i++) {
                                    u32 v = sm.seed_sp[i], j = i;
                                    while (j > 0u && sm.seed_sp[j - 1u] > v) { sm.seed_sp[j] = sm.seed_sp[j - 1u]; j--; }
                                    sm.seed_sp[j] = v;
                                }
                                sm.n_seed_sp = ns; sm.sp_ub_cached = 1u; sm.cur_s0 = 0u; sm.seed_cur = 0u; sm.cur_sp0 = sm.sp_beg; sm.phase = (ns > 0u) ? 5u : 6u;
                            }
                            break;
                        }
                    }
                    sp_cur = sp_nxt;
                    cur_b ^= 1u;
                    continue;
                } else if (um == 1u) {
                u64 my_m = 0ull;
                if (active) {
                    u32 sp0 = sm.cur_sp0;
                    u64 swm = sm.seed_win_mask;
                    my_m = dsi_prune_warp_mask(
                        sm, warp, lane, n, 256u, u0, u1, mk, my_end, topk, ctopk, prune_ok, k_req,
                        [&](u32 idx) { return ((swm >> idx) & 1ull) != 0ull; },
                        [&](u32 idx) { return (sp0 + idx) << 8u; });
                }
                if (lane == 0u) {
                    sm.warp_sp_mask[warp] = my_m;
                }
                prim::block_sync();
                if (tid == 0u) {
                    u64 cta_m = 0ull;
                    for (u32 w = 0u; w < sm.nr; w++) {
                        cta_m |= sm.warp_sp_mask[w];
                    }
                    if (cta_m == 0ull) {
                        sm.tested_p += sm.n_sp_cur * 4u;
                        sm.cur_sp0 += 64u;
                        sm.phase = (sm.cur_sp0 >= sm.sp_end) ? 99u : 6u;
                    } else {
                        u32 nss = 0u;
                        u64 tmp = cta_m;
                        while (tmp != 0ull) {
                            sm.sp_list[nss++] = __ffsll(static_cast<long long>(tmp)) - 1u;
                            tmp &= (tmp - 1ull);
                        }
                        sm.n_sp_surv = nss;
                        sm.cur_s0 = 0u;
                        sm.phase = 7u;
                    }
                }
            } else {
                u64 my_m = 0ull;
                if (active) {
                    u32 s0 = sm.cur_s0;
                    u64 spm = sm.warp_sp_mask[warp];
                    my_m = dsi_prune_warp_mask(
                        sm, warp, lane, n, 64u, u0, u1, mk, my_end, topk, ctopk, prune_ok, k_req,
                        [&](u32 idx) {
                            u32 bit_i = (sm.sp_ub_cached != 0u)
                                ? (s0 + (idx >> 2u))
                                : sm.sp_list[s0 + (idx >> 2u)];
                            return ((spm >> bit_i) & 1ull) == 0ull;
                        },
                        [&](u32 idx) { return sm.cand_p[idx] << 6u; });
                }
                if (lane == 0u) {
                    sm.warp_mask[warp] = my_m;
                }
                prim::block_sync();
                if (warp == 0u) {
                    u64 cm_all = (lane < sm.nr) ? sm.warp_mask[lane] : 0ull;
#pragma unroll
                    for (u32 o = 16u; o > 0u; o >>= 1u) {
                        cm_all |= __shfl_xor_sync(0xFFFFFFFFu, cm_all, o);
                    }
                    u32 lo_c = u32(cm_all), hi_c = u32(cm_all >> 32u);
                    u32 lm = (1u << lane) - 1u, n_lo = __popc(lo_c);
                    if ((lo_c >> lane) & 1u) sm.surv_p[__popc(lo_c & lm)] = sm.cand_p[lane];
                    if ((hi_c >> lane) & 1u) sm.surv_p[n_lo + __popc(hi_c & lm)] = sm.cand_p[lane + 32u];
                    if (lane == 0u) {
                        sm.cta_m = cm_all;
                        u32 nsp = n_lo + __popc(hi_c);
                        sm.l2_tested_p += sm.ub_n;
                        sm.l2_kept_p += nsp;
                        if (cm_all != 0ull) {
                            sm.n_surv = nsp;
                            sm.kept_p += nsp;
                            sm.st_is_rng = 0u;
                            sm.st_np = nsp;
                            sm.st_flush = 2u;
                            sm.do_st = 1u;
                        }
                    }
                }
                if (tid == 0u) {
                    if (sm.sp_ub_cached != 0u) {
                        u32 nss = sm.n_sp_surv;
                        u32 take = min(16u, nss);
                        u32 rem = nss - take;
                        u32 take_tp = (rem == 0u)
                            ? sm.win_tested_p
                            : min(sm.win_tested_p, max(64u, (sm.win_tested_p * take) / nss));
                        sm.tested_p += take_tp;
                        sm.win_tested_p -= take_tp;
                        if (sm.sp_ub_cached != 0u && sm.bail_checked == 1u && sm.tested_p >= 512u
                            && sm.kept_p * 100u >= sm.tested_p * 92u
                            && sm.sp_end > sm.cur_sp0 + 64u) {
                            sm.bail_checked = 2u;
                        }
                        for (u32 i = 0u; i < rem; i++) sm.sp_list[i] = sm.sp_list[i + take];
                        sm.n_sp_surv = rem;
                        sm.cur_s0 = 0u;
                        if (sm.bail_checked != 2u && rem < 16u && sm.cur_sp0 < sm.sp_end) {
                            sm.phase = 6u;
                        } else if (rem > 0u) {
                            sm.phase = 7u;
                        } else {
                            sm.phase = (sm.cur_sp0 >= sm.sp_end) ? 99u : 6u;
                        }
                    } else {
                        sm.cur_s0 += 16u;
                        if (sm.cur_s0 >= sm.n_sp_surv) {
                            sm.tested_p += sm.n_sp_cur * 4u;
                            if (sm.tested_p >= 128u && sm.kept_p * 100u >= sm.tested_p * 75u) {
                                sm.bailed = 1u;
                            }
                            sm.cur_sp0 += 64u;
                            sm.phase = (sm.cur_sp0 >= sm.sp_end) ? 99u : 6u;
                        }
                    }
                }
                prim::block_sync();
                if (sm.sp_ub_cached != 0u && lane == 0u) {
                    sm.warp_sp_mask[warp] >>= 16u;
                }
                if (sm.cta_m != 0ull) {
                    u64 cm = dsi_compact_mask64(my_m, sm.cta_m, lane);
                    if (lane == 0u) sm.warp_mask[warp] = cm;
                }
                }
                break;
            }
            prim::block_sync();
        }
        if (sm.do_st != 0u) {
            dsi_prune_stream_once(
                k_buf, qr, my_end, max_cols, topk, ctopk, ratio, kd, pshift,
                prune_ok, tid, warp, lane, active, sm);
        }
    }
}

TESSERA_FN void dsi_prune_group(
    const void* q, const void* w, const void* k_buf, const u32* slots, const u32* positions,
    u32* out, float* scores, const u32* pt, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,
    u32 w_ctas, u32 ratio, u32 kd, u32 topk, u32 ctopk, u32 ragged, u32 ctx_param, u32 pshift,
    u32 q_fmt, u32 w_fmt, DsIdxPruneSmem& sm) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 r0 = sm.r0;
    u32 nr = sm.nr;
    dsi_init_8row<DSI_FUSED_ROWS>(
        sm, slots, positions, 0u, r0, nr, live_rows, seqs, live_ctx, ratio, ragged, tid, max_cols);
    u32 my_klen = (warp < nr) ? sm.my_klen[warp] : 0u;
    u32 my_end = min(my_klen, sm.k_end);
    bool need_any = (warp < nr) && (my_end > sm.k_start)
        && ((my_klen > topk) || (ctopk > 0u && ((my_klen + 7u) >> 3u) > ctopk));
    if (lane == 0u) {
        sm.f_cut[warp] = 0xFFFFFFFFFFFFFFFFull;
        sm.c_cut[warp] = 0xFFFFFFFFFFFFFFFFull;
        sm.l_off[warp] = 0u;
        sm.fc_cnt[warp] = 0u;
    }
    if (sm.max_klen > sm.k_start && __syncthreads_or(need_any)) {
        u64* my_row = sm.cta_buf + u64(warp) * u64(sm.row_u64);
        if (need_any) {
            if (sm.part_out != nullptr) {
                for (u32 i = lane; i <= topk; i += 32u) {
                    my_row[i] = 0xFFFFFFFFFFFFFFFFull;
                }
                if (ctopk > 0u) {
                    u64* c_st = my_row + u64(topk + 1u + DSI_FUSED_FCAP);
                    for (u32 i = lane; i <= ctopk; i += 32u) {
                        c_st[i] = 0xFFFFFFFFFFFFFFFFull;
                    }
                }
            } else if (lane == 0u) {
                my_row[topk] = 0xFFFFFFFFFFFFFFFFull;
                if (ctopk > 0u) {
                    my_row[topk + 1u + DSI_FUSED_FCAP + ctopk] = 0xFFFFFFFFFFFFFFFFull;
                }
            }
        }
        DsiNvf4QReg qr;
        bool prune_ok = false;
        if (need_any) {
            bool q_fin = false;
            dsi_load_q_nvf4(q, w, r0 + warp, lane >> 2u, lane & 3u, q_fmt, w_fmt, qr, &q_fin);
            prune_ok = dsi_load_q_prune_norms(
                q_fin, qr, warp, lane >> 2u, lane & 3u, sm);
        }
        if (tid == 0u) {
            sm.pass = 0u;
        }
        prim::block_sync();
        while (sm.pass < (sm.same_slot ? 1u : sm.nr)) {
            u32 pass = sm.pass;
            dsi_pick_pass(sm, pass, sm.nr, sm.k_end, tid);
            bool pass_ok = sm.same_slot
                || sm.my_klen[pass] > topk
                || (ctopk > 0u && ((sm.my_klen[pass] + 7u) >> 3u) > ctopk);
            if (sm.c_lim > sm.k_start && pass_ok) {
                bool active = sm.same_slot ? need_any : (warp == pass && need_any);
                bool aligned_slot = (pshift == 0u)
                    ? (((u64(sm.cur_slot) * u64(ctx_param) * u64(kd)) & 127ull) == 0ull)
                    : (pshift < 32u && (1u << pshift) >= (ratio << 2u));
                bool fast_al8 = (ragged != 0u)
                    && ((kd & 15u) == 0u)
                    && (u64(ratio) * u64(kd) == 128ull)
                    && ((reinterpret_cast<u64>(k_buf) & 7ull) == 0ull)
                    && aligned_slot;
                if (fast_al8) {
                    dsi_prune_scan_loop(
                        k_buf, pt, scores, qr, my_end, seqs, max_cols, w_ctas, topk, ctopk, ratio, kd,
                        ragged, ctx_param, pshift, true, prune_ok, tid, warp, lane, active, sm);
                } else {
                    dsi_prune_slow_scan(
                        k_buf, pt, qr, my_end, topk, ctopk, ratio, kd, ragged, ctx_param, pshift,
                        tid, warp, lane, active, sm);
                }
            }
            if (tid == 0u) {
                sm.pass++;
            }
            prim::block_sync();
        }
    }
    u32 fc_cnt = sm.fc_cnt[warp];
    if (sm.part_out == nullptr) {
        dsi_fused_emit(sm, out, live_rows, topk, ctopk, tid, warp, lane, fc_cnt);
    } else {
        dsi_fused_save_part<true>(sm, topk, ctopk, warp, lane, fc_cnt);
    }
    prim::block_sync();
}

TESSERA_FN void dsi_prune_nvf4(
    const void* q, const void* w, const void* k_buf, const u32* slots, const u32* positions,
    u32* out, float* scores, const u32* pt, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx,
    u32 max_cols, u32 w_ctas, u32 ratio, u32 kd, u32 topk, u32 ctopk, u32 ragged, u32 ctx_param,
    u32 pshift, u32 q_fmt, u32 w_fmt, DsIdxPruneSmem& sm) {
    u32 rows = min(nm, live_rows);
    u32* grp_ctr = dsi_grp_ctr(scores, w_ctas, topk, ctopk, seqs);
    dsi_fused_dispatch<true>(
        scores, rows, max_cols, w_ctas, topk, ctopk, sm,
        [&]() {
            dsi_prune_group(
                q, w, k_buf, slots, positions, out, scores, pt, rows, seqs, live_ctx,
                max_cols, w_ctas, ratio, kd, topk, ctopk, ragged, ctx_param, pshift, q_fmt, w_fmt, sm);
        },
        grp_ctr);
}

#endif

}  // namespace

#endif
