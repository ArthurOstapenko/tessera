// Certificate build and upper-bound scoring for NVFP4 pruning.
#if defined(TESSERA_CUDA)

namespace {

#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)

constexpr u32 DSI_PRUNE_SMEM = 48128u;
constexpr u32 DSI_PRUNE_MAX_SEED = 128u;

struct DsiCertPtrs {
    const u8* cent0;
    const u8* cent1;
    const float4* rad;
    const u8* scent0;
    const u8* scent1;
    const float4* srad;
};

struct alignas(16) DsIdxPruneSmem : DsIdxFusedSmem {
    float4 q_norm[DSI_FUSED_ROWS][32];
    DsiCertPtrs cp;
    u64 f_cut[DSI_FUSED_ROWS];
    u64 c_cut[DSI_FUSED_ROWS];
    u64 warp_mask[DSI_FUSED_ROWS];
    u64 warp_sp_mask[DSI_FUSED_ROWS];
    float top_sp_u[DSI_FUSED_ROWS][2];
    u32 top_sp_id[DSI_FUSED_ROWS][2];
    u32 l_off[DSI_FUSED_ROWS];
    u32 fc_cnt[DSI_FUSED_ROWS];
    u32 cand_p[64];
    u32 surv_p[64];
    u32 sp_list[64];
    u32 seed_sp[DSI_PRUNE_MAX_SEED];
    u32 n_seed_sp;
    u32 seed_cur;
    u32 tgt_seed;
    u32 n_surv;
    u32 n_sp_surv;
    u32 sp_beg;
    u32 sp_end;
    u32 front_p;
    u32 tail_p;
    u32 cert_pages;
    u32 bailed;
    u32 tested_p;
    u32 kept_p;
    u32 do_prune;
    u32 phase;
    u32 cur_sp0;
    u32 cur_s0;
    u32 n_sp_cur;
    u32 ub_mode;
    u32 ub_n;
    u32 st_is_rng;
    u32 st_r0;
    u32 st_r1;
    u32 st_np;
    u32 st_flush;
    u32 do_ub;
    u32 ub_is_sp;
    u32 do_st;
    u64 cta_m;
    u64 seed_win_mask;
    u32 sp_ub_cached;
    u32 old_sp_surv;
    u32 win_tested_p;
    u32 l2_tested_p;
    u32 l2_kept_p;
    u32 bail_checked;
    u32* sp_cache_base;
};
static_assert(sizeof(DsIdxPruneSmem) <= DSI_PRUNE_SMEM, "prune smem");

TESSERA_FN u64 dsi_prune_wp_u64(u32 w_ctas, u32 topk, u32 ctopk) {
    u64 row = u64(dsi_fused_stride(topk, ctopk));
    u64 part = u64(dsi_fused_part_stride(topk, ctopk));
    return u64(w_ctas) * u64(DSI_FUSED_ROWS) * (row + 2ull * part);
}

TESSERA_FN u32* dsi_prune_sk_ptr(float* scores, u32 w_ctas, u32 topk, u32 ctopk) {
    return reinterpret_cast<u32*>(
        reinterpret_cast<u64*>(scores) + dsi_prune_wp_u64(w_ctas, topk, ctopk));
}

TESSERA_FN u32* dsi_grp_ctr(float* scores, u32 w_ctas, u32 topk, u32 ctopk, u32 seqs) {
    return dsi_prune_sk_ptr(scores, w_ctas, topk, ctopk) + seqs;
}

TESSERA_FN u64 dsi_cert_off(u32 w_ctas, u32 topk, u32 ctopk, u32 seqs) {
    u64 wp = dsi_prune_wp_u64(w_ctas, topk, ctopk);
    return (wp + u64((seqs + 2u) >> 1u) + 1ull) & ~1ull;
}

TESSERA_FN u32 dsi_sp_stride(u32 max_cols) {
    u32 nsp = max_cols >> 8u;
    return (nsp + 63u) & ~63u;
}

TESSERA_FN u32* dsi_sp_cache(
    float* scores, u32 w_ctas, u32 topk, u32 ctopk, u32 seqs, u32 max_cols, u32 cta) {
    u64 np = u64(max_cols >> 6u);
    u64 nsp = np >> 2u;
    u64 off = dsi_cert_off(w_ctas, topk, ctopk, seqs);
    u64 cache_off = off + u64(seqs) * (np + nsp) * 20ull;
    u64 stride = u64(dsi_sp_stride(max_cols));
    return reinterpret_cast<u32*>(reinterpret_cast<u64*>(scores) + cache_off)
        + u64(cta) * u64(DSI_FUSED_ROWS) * stride;
}

TESSERA_FN u64 dsi_morton_u64(u32 m0, u32 m1) {
    auto sp = [](u32 v) -> u64 {
        u64 x = v;
        x = (x | (x << 16u)) & 0x0000FFFF0000FFFFull;
        x = (x | (x << 8u)) & 0x00FF00FF00FF00FFull;
        x = (x | (x << 4u)) & 0x0F0F0F0F0F0F0F0Full;
        x = (x | (x << 2u)) & 0x3333333333333333ull;
        return (x | (x << 1u)) & 0x5555555555555555ull;
    };
    return sp(m0) | (sp(m1) << 1u);
}

TESSERA_FN u64 dsi_compact_mask64(u64 my_m, u64 cta_m, u32 lane) {
    u32 lo_c = u32(cta_m), hi_c = u32(cta_m >> 32u);
    u32 lo_m = u32(my_m), hi_m = u32(my_m >> 32u);
    u32 lm = (1u << lane) - 1u;
    u32 n_lo = __popc(lo_c);
    u64 cm = 0ull;
    if (((lo_c & lo_m) >> lane) & 1u) cm |= (1ull << __popc(lo_c & lm));
    if (((hi_c & hi_m) >> lane) & 1u) cm |= (1ull << (n_lo + __popc(hi_c & lm)));
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) {
        cm |= __shfl_xor_sync(0xFFFFFFFFu, cm, o);
    }
    return cm;
}

TESSERA_FN u32 dsi_ub_ord(float ub) {
    u32 ub_ord = 0u;
    if (((__float_as_uint(ub) & 0x7FFFFFFFu) >= 0x7F800000u) || !dsi_fused_ord(ub, true, ub_ord)) {
        return 0xFFFFFFFFu;
    }
    return ub_ord;
}

TESSERA_FN bool dsi_keep_ord(
    u32 ub_ord, u32 p_lo, u32 span, u32 mk, u32 my_end, u32 topk, u32 ctopk, bool prune_ok,
    u32 l_off, u32 k_req, u64 f_cut, u64 c_cut) {
    if (p_lo >= my_end) return false;
    if (!prune_ok || l_off < k_req || (p_lo + span) >= my_end || ub_ord == 0xFFFFFFFFu) return true;
    if (mk > topk
        && (f_cut == 0xFFFFFFFFFFFFFFFFull || ((u64(~ub_ord) << 32u) | u64(p_lo)) <= f_cut)) {
        return true;
    }
    if (ctopk > 0u && ((mk + 7u) >> 3u) > ctopk
        && (c_cut == 0xFFFFFFFFFFFFFFFFull || ((u64(~ub_ord) << 32u) | u64(p_lo >> 3u)) <= c_cut)) {
        return true;
    }
    return false;
}

TESSERA_FN void dsi_cached_sp(
    float* scores, u32 w_ctas, u32 topk, u32 ctopk, u32 seqs, u32 max_cols, u32 mk, u32 my_end,
    bool prune_ok, u32 k_req, u32 tid, u32 warp, u32 lane, bool active, DsIdxPruneSmem& sm) {
    u32 sp_stride = dsi_sp_stride(max_cols);
    (void)scores; (void)w_ctas; (void)seqs;
    const u32* my_cache = sm.sp_cache_base + u64(warp) * u64(sp_stride);
    const uint2* my_cache2 = reinterpret_cast<const uint2*>(my_cache);
    u64* tmp_m = reinterpret_cast<u64*>(&sm.u.st[1][0]);
    u32 lo_w = active ? sm.l_off[warp] : 0u;
    u64 fck = active ? sm.f_cut[warp] : 0xFFFFFFFFFFFFFFFFull;
    u64 cck = active ? sm.c_cut[warp] : 0xFFFFFFFFFFFFFFFFull;
    u32 bc = sm.bail_checked;
    if (bc == 0u || bc == 2u) {
        bool is_re = (bc == 2u);
        u32 lo_b = sm.cur_sp0;
        u32 n_tot = (sm.sp_end > lo_b) ? (sm.sp_end - lo_b) : 0u;
        if (n_tot >= 64u) {
            u64 sm_m = 0ull;
            if (active) {
                u32 base_off = lo_b - sm.sp_beg;
                u32 k0 = lane << 1u, k1 = k0 + 1u;
                u32 off0 = base_off + ((k0 * n_tot) >> 6u);
                u32 off1 = base_off + ((k1 * n_tot) >> 6u);
                bool keep0 = dsi_keep_ord(
                    my_cache[off0], (sm.sp_beg + off0) << 8u, 256u, mk, my_end, topk, ctopk,
                    prune_ok, lo_w, k_req, fck, cck);
                bool keep1 = dsi_keep_ord(
                    my_cache[off1], (sm.sp_beg + off1) << 8u, 256u, mk, my_end, topk, ctopk,
                    prune_ok, lo_w, k_req, fck, cck);
                sm_m = dsi_morton_u64(__ballot_sync(0xFFFFFFFFu, keep0), __ballot_sync(0xFFFFFFFFu, keep1));
            }
            if (lane == 0u) tmp_m[warp] = sm_m;
            prim::block_sync();
            if (warp == 0u) {
                u64 cm = (lane < sm.nr) ? tmp_m[lane] : 0ull;
#pragma unroll
                for (u32 o = 16u; o > 0u; o >>= 1u) cm |= __shfl_xor_sync(0xFFFFFFFFu, cm, o);
                if (lane == 0u) {
                    u32 thr_pct = is_re ? 92u : 92u;
                    if (u32(__popcll(cm)) * 100u >= 64u * thr_pct) {
                        sm.bailed = 1u;
                        sm.phase = 6u;
                    } else if (is_re) {
                        sm.tested_p = 0u;
                        sm.kept_p = 0u;
                    }
                    sm.bail_checked = 1u;
                }
            }
            prim::block_sync();
            if (sm.bailed != 0u) return;
        } else {
            if (tid == 0u) {
                sm.bail_checked = 1u;
                if (is_re) {
                    sm.tested_p = 0u;
                    sm.kept_p = 0u;
                }
            }
            prim::block_sync();
        }
    }
    while (sm.cur_sp0 < sm.sp_end && sm.n_sp_surv < 16u) {
        u32 sp0 = sm.cur_sp0;
        u32 rem = sm.sp_end - sp0;
        u32 cap = (64u - sm.n_sp_surv) & ~1u;
        u32 n_sp = min(cap, rem);
        u64 swm = 0ull;
        if (sm.seed_cur < sm.n_seed_sp) {
            if (tid == 0u) {
                u32 sc = sm.seed_cur;
                u32 ns = sm.n_seed_sp;
                while (sc < ns && sm.seed_sp[sc] < sp0) sc++;
                u64 m_s = 0ull;
                while (sc < ns && sm.seed_sp[sc] < sp0 + n_sp) {
                    m_s |= (1ull << (sm.seed_sp[sc] - sp0));
                    sc++;
                }
                sm.seed_cur = sc;
                sm.seed_win_mask = m_s;
            }
            prim::block_sync();
            swm = sm.seed_win_mask;
        }
        u64 my_m = 0ull;
        if (active) {
            u32 i0 = lane << 1u;
            uint2 pk = (i0 < n_sp)
                ? my_cache2[((sp0 - sm.sp_beg) >> 1u) + lane]
                : make_uint2(0u, 0u);
            bool k0 = (i0 < n_sp) && (((swm >> i0) & 1ull) == 0ull)
                && dsi_keep_ord(
                    pk.x, (sp0 + i0) << 8u, 256u, mk, my_end, topk, ctopk,
                    prune_ok, lo_w, k_req, fck, cck);
            bool k1 = (i0 + 1u < n_sp) && (((swm >> (i0 + 1u)) & 1ull) == 0ull)
                && dsi_keep_ord(
                    pk.y, (sp0 + i0 + 1u) << 8u, 256u, mk, my_end, topk, ctopk,
                    prune_ok, lo_w, k_req, fck, cck);
            my_m = dsi_morton_u64(__ballot_sync(0xFFFFFFFFu, k0), __ballot_sync(0xFFFFFFFFu, k1));
        }
        if (!__syncthreads_or(my_m != 0ull)) {
            if (tid == 0u) {
                sm.win_tested_p += n_sp * 4u;
                sm.cur_sp0 += n_sp;
            }
            prim::block_sync();
            continue;
        }
        if (lane == 0u) tmp_m[warp] = my_m;
        prim::block_sync();
        if (warp == 0u) {
            u64 cta_m = (lane < sm.nr) ? tmp_m[lane] : 0ull;
#pragma unroll
            for (u32 o = 16u; o > 0u; o >>= 1u) {
                cta_m |= __shfl_xor_sync(0xFFFFFFFFu, cta_m, o);
            }
            u32 old_n = sm.n_sp_surv;
            u32 lo_c = u32(cta_m), hi_c = u32(cta_m >> 32u);
            u32 lm = (1u << lane) - 1u, n_lo = __popc(lo_c);
            if ((lo_c >> lane) & 1u) sm.sp_list[old_n + __popc(lo_c & lm)] = sp0 + lane;
            if ((hi_c >> lane) & 1u) sm.sp_list[old_n + n_lo + __popc(hi_c & lm)] = sp0 + lane + 32u;
            if (lane == 0u) {
                sm.old_sp_surv = old_n;
                sm.cta_m = cta_m;
                sm.n_sp_surv = old_n + n_lo + __popc(hi_c);
                sm.win_tested_p += n_sp * 4u;
                sm.cur_sp0 += n_sp;
            }
        }
        prim::block_sync();
        if (sm.cta_m != 0ull) {
            u64 cm = dsi_compact_mask64(my_m, sm.cta_m, lane);
            if (lane == 0u) {
                sm.warp_sp_mask[warp] |= (cm << sm.old_sp_surv);
            }
        }
        prim::block_sync();
    }
    if (tid == 0u) {
        if (sm.n_sp_surv == 0u) {
            sm.tested_p += sm.win_tested_p;
            sm.win_tested_p = 0u;
            sm.phase = 99u;
        } else {
            sm.cur_s0 = 0u;
            sm.phase = 7u;
        }
    }
}

TESSERA_FN DsiCertPtrs dsi_prune_cert_ptrs(
    float* scores, u32 w_ctas, u32 topk, u32 ctopk, u32 seqs, u32 max_cols, u32 slot) {
    u64 np = u64(max_cols >> 6u);
    u64 nsp = np >> 2u;
    u64 off = dsi_cert_off(w_ctas, topk, ctopk, seqs);
    u64* b = reinterpret_cast<u64*>(scores) + off + u64(slot) * (np + nsp) * 20ull;
    return {
        reinterpret_cast<const u8*>(b),
        reinterpret_cast<const u8*>(b + np * 9ull),
        reinterpret_cast<const float4*>(b + np * 18ull),
        reinterpret_cast<const u8*>(b + np * 20ull),
        reinterpret_cast<const u8*>(b + np * 20ull + nsp * 9ull),
        reinterpret_cast<const float4*>(b + np * 20ull + nsp * 18ull),
    };
}

// Compute max live klen per slot across active rows.
TESSERA_FN void dsi_prune_slot_klen(
    const u32* slots, const u32* positions, float* scores, u32 min_rows, u32 nm, u32 live_rows,
    u32 seqs, u32 live_ctx, u32 max_cols, u32 w_ctas, u32 ratio, u32 topk, u32 ctopk, u32 ragged) {
    u32 tid = threadIdx.x;
    u32 rows = min(nm, live_rows);
    u32* sk = dsi_prune_sk_ptr(scores, w_ctas, topk, ctopk);
    for (u32 s = tid; s <= seqs; s += DSI_FUSED_THREADS) {
        sk[s] = 0u;
    }
    if (rows < min_rows) return;
    prim::block_sync();
    for (u32 m = tid; m < rows; m += DSI_FUSED_THREADS) {
        u32 s = ragged ? slots[m] : (m / live_ctx);
        u32 p = ragged ? positions[m] : (m % live_ctx);
        if (s < seqs && p < live_ctx) {
            u32 kl = min((p + 1u) / ratio, max_cols);
            if (kl > 0u) {
                atomicMax(&sk[s], kl);
            }
        }
    }
}

TESSERA_FN float4 dsi_ld_k4_nvf4(const void* k_buf, u64 prow, u32 kd, u32 blk, u32 sub) {
    const u8* row_p = static_cast<const u8*>(k_buf) + ((prow * u64(kd)) >> 4u) * 9ull;
    u32 lane = (blk << 2u) | sub;
    u32 sb, b0, b1;
    if ((reinterpret_cast<u64>(row_p) & 3ull) == 0ull) {
        u32 w = (lane < 18u) ? __ldg(reinterpret_cast<const u32*>(row_p) + lane) : 0u;
        u32 off0 = blk * 9u;
        sb = (__shfl_sync(0xFFFFFFFFu, w, off0 >> 2u) >> ((off0 & 3u) << 3u)) & 0xFFu;
        u32 off1 = off0 + 1u + (sub << 1u);
        u32 wi1 = off1 >> 2u;
        u32 bo = off1 & 3u;
        u32 wlo = __shfl_sync(0xFFFFFFFFu, w, wi1);
        u32 whi = __shfl_sync(0xFFFFFFFFu, w, min(wi1 + 1u, 17u));
        u32 pk = (bo == 0u) ? wlo : __funnelshift_r(wlo, whi, bo << 3u);
        b0 = pk & 0xFFu;
        b1 = (pk >> 8u) & 0xFFu;
    } else {
        const u8* bp = row_p + u64(blk) * 9ull;
        sb = (sub == 0u) ? u32(__ldg(bp)) : 0u;
        sb = __shfl_sync(0xFFFFFFFFu, sb, blk << 2u);
        b0 = __ldg(bp + 1u + (sub << 1u));
        b1 = __ldg(bp + 2u + (sub << 1u));
    }
    float sc = (sb < 0x7Fu) ? mma::e4m3_to_f32(sb) : 0.0f;
    return make_float4(
        prim::from_e2m1(b0 & 15u) * sc,
        prim::from_e2m1(b0 >> 4u) * sc,
        prim::from_e2m1(b1 & 15u) * sc,
        prim::from_e2m1(b1 >> 4u) * sc);
}

TESSERA_FN void dsi_quant_nvf4_row(float4 v, u8* dst72, u32 blk, u32 sub, float4& dq) {
    u32 m = mma::umax4(v);
    m = max(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1u));
    m = max(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2u));
    float am = __uint_as_float(m);
    float sf = 0.0f;
    u32 sb = 0u;
    if (am > 0.0f && m < 0x7F800000u) {
        float tgt = fminf(am * (1.0f / 6.0f), 448.0f);
        sb = min(mma::f2_e4m3x2(tgt, 0.0f) & 0x7Fu, 0x7Eu);
        sf = mma::e4m3_to_f32(sb);
        if (sf < tgt && sb < 0x7Eu) {
            sb++;
            sf = mma::e4m3_to_f32(sb);
        }
    }
    float iv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
    u32 p0 = dsi_f2_e2m1x2(v.x * iv, v.y * iv);
    u32 p1 = dsi_f2_e2m1x2(v.z * iv, v.w * iv);
    if (dst72 != nullptr) {
        u8* bp = dst72 + u64(blk) * 9ull;
        if (sub == 0u) bp[0] = u8(sb);
        bp[1u + (sub << 1u)] = u8(p0);
        bp[2u + (sub << 1u)] = u8(p1);
    }
    dq = make_float4(
        prim::from_e2m1(p0 & 15u) * sf,
        prim::from_e2m1(p0 >> 4u) * sf,
        prim::from_e2m1(p1 & 15u) * sf,
        prim::from_e2m1(p1 >> 4u) * sf);
}

TESSERA_FN void dsi_quant_2term_row(
    float4 mean4, u8* d0, u8* d1, u32 blk, u32 sub, float4& ch_lo, float4& ch_hi, float& c_sq_ru) {
    float4 dq0;
    float4 dq1;
    dsi_quant_nvf4_row(mean4, d0, blk, sub, dq0);
    float4 rem = make_float4(mean4.x - dq0.x, mean4.y - dq0.y, mean4.z - dq0.z, mean4.w - dq0.w);
    dsi_quant_nvf4_row(rem, d1, blk, sub, dq1);
    ch_lo = make_float4(
        __fadd_rd(dq0.x, dq1.x),
        __fadd_rd(dq0.y, dq1.y),
        __fadd_rd(dq0.z, dq1.z),
        __fadd_rd(dq0.w, dq1.w));
    ch_hi = make_float4(
        __fadd_ru(dq0.x, dq1.x),
        __fadd_ru(dq0.y, dq1.y),
        __fadd_ru(dq0.z, dq1.z),
        __fadd_ru(dq0.w, dq1.w));
    float cx = fmaxf(fabsf(ch_lo.x), fabsf(ch_hi.x));
    float cy = fmaxf(fabsf(ch_lo.y), fabsf(ch_hi.y));
    float cz = fmaxf(fabsf(ch_lo.z), fabsf(ch_hi.z));
    float cw = fmaxf(fabsf(ch_lo.w), fabsf(ch_hi.w));
    float sq = __fmaf_ru(cx, cx, __fmaf_ru(cy, cy, __fmaf_ru(cz, cz, __fmul_ru(cw, cw))));
#pragma unroll
    for (u32 o = 1u; o < 32u; o <<= 1u) {
        sq = __fadd_ru(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, o));
    }
    c_sq_ru = sq;
}

TESSERA_FN float4 dsi_diff_sub_ru(float4 k, float4 lo, float4 hi) {
    float ax = fmaxf(__fsub_ru(k.x, lo.x), __fsub_ru(hi.x, k.x));
    float ay = fmaxf(__fsub_ru(k.y, lo.y), __fsub_ru(hi.y, k.y));
    float az = fmaxf(__fsub_ru(k.z, lo.z), __fsub_ru(hi.z, k.z));
    float aw = fmaxf(__fsub_ru(k.w, lo.w), __fsub_ru(hi.w, k.w));
    float s8 = __fmaf_ru(ax, ax, __fmaf_ru(ay, ay, __fmaf_ru(az, az, __fmul_ru(aw, aw))));
    s8 = __fadd_ru(s8, __shfl_xor_sync(0xFFFFFFFFu, s8, 1u));
    s8 = __fadd_ru(s8, __shfl_xor_sync(0xFFFFFFFFu, s8, 2u));
    s8 = __fadd_ru(s8, __shfl_xor_sync(0xFFFFFFFFu, s8, 4u));
    float sn = __fadd_ru(__shfl_sync(0xFFFFFFFFu, s8, 0u), __shfl_sync(0xFFFFFFFFu, s8, 8u));
    float sr1 = __shfl_sync(0xFFFFFFFFu, s8, 16u);
    float sr2 = __shfl_sync(0xFFFFFFFFu, s8, 24u);
    return make_float4(__fadd_ru(__fadd_ru(sn, sr1), sr2), sn, sr1, sr2);
}

TESSERA_FN float4 dsi_rad_fin(float4 sq, float mk_sq, float c_sq) {
    float sl = __fmul_ru(1.0e-4f, __fadd_ru(__fsqrt_ru(mk_sq), __fmul_ru(4.0f, __fsqrt_ru(c_sq))));
    return make_float4(
        __fadd_ru(__fsqrt_ru(sq.x), sl),
        __fadd_ru(__fsqrt_ru(sq.y), sl),
        __fadd_ru(__fsqrt_ru(sq.z), sl),
        __fadd_ru(__fsqrt_ru(sq.w), sl));
}

// Build 2-term NVFP4 page and super-page certificates.
TESSERA_FN void dsi_prune_build_certs(
    const void* k_buf, const u32* pt, float* scores, u32 seqs, u32 max_cols, u32 w_ctas,
    u32 ratio, u32 kd, u32 topk, u32 ctopk, u32 ragged, u32 ctx_param, u32 pshift,
    DsIdxPruneSmem& sm) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 blk = lane >> 2u;
    u32 sub = lane & 3u;
    u32 sp_loc = warp >> 2u;
    u32 w_in_sp = warp & 3u;
    u32* sk = dsi_prune_sk_ptr(scores, w_ctas, topk, ctopk);
    float4* s_mean = reinterpret_cast<float4*>(&sm.u.st[0][0]);
    float4* s_sp_r = s_mean + 512u;
    float* s_sp_mk = reinterpret_cast<float*>(s_sp_r + 16u);
    static_assert(sizeof(sm.u.st[1]) >= DSI_FUSED_ROWS * 64u * sizeof(u64), "st[1] fits prow cache");
    u64* s_prow = reinterpret_cast<u64*>(&sm.u.st[1][0]);
    for (u32 s = 0u; s < seqs; s++) {
        u32 n_pages = sk[s] >> 6u;
        if (n_pages == 0u) continue;
        DsiCertPtrs cp = dsi_prune_cert_ptrs(scores, w_ctas, topk, ctopk, seqs, max_cols, s);
        for (u32 g = blockIdx.x; g < ((n_pages + 15u) >> 4u); g += gridDim.x) {
            u32 p = (g << 4u) + warp;
            u32 sp = (g << 2u) + sp_loc;
            bool p_ok = (p < n_pages);
            bool sp_ok = ((sp + 1u) << 2u) <= n_pages;
            float4 sum4 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 ch_lo = sum4;
            float4 ch_hi = sum4;
            float4 sch_lo = sum4;
            float4 sch_hi = sum4;
            float c_sq = 0.0f;
            float sc_sq = 0.0f;
            u64* my_pr = s_prow + (warp << 6u);
            if (p_ok) {
                my_pr[lane] = dsi_krow(ragged, pt, s, (p << 6u) + lane, ratio, ctx_param, pshift);
                my_pr[lane + 32u] = dsi_krow(ragged, pt, s, (p << 6u) + lane + 32u, ratio, ctx_param, pshift);
                __syncwarp();
                for (u32 j = 0u; j < 64u; j++) {
                    float4 kv = dsi_ld_k4_nvf4(k_buf, my_pr[j], kd, blk, sub);
                    sum4.x += kv.x;
                    sum4.y += kv.y;
                    sum4.z += kv.z;
                    sum4.w += kv.w;
                }
            }
            float4 mean4 = make_float4(
                sum4.x * (1.0f / 64.0f),
                sum4.y * (1.0f / 64.0f),
                sum4.z * (1.0f / 64.0f),
                sum4.w * (1.0f / 64.0f));
            if (p_ok) {
                dsi_quant_2term_row(
                    mean4,
                    const_cast<u8*>(cp.cent0) + u64(p) * 72ull,
                    const_cast<u8*>(cp.cent1) + u64(p) * 72ull,
                    blk, sub, ch_lo, ch_hi, c_sq);
            }
            s_mean[(warp << 5u) + lane] = mean4;
            prim::block_sync();
            if (sp_ok) {
                u32 b0 = sp_loc << 7u;
                float4 a0 = s_mean[b0 + lane];
                float4 a1 = s_mean[b0 + 32u + lane];
                float4 a2 = s_mean[b0 + 64u + lane];
                float4 a3 = s_mean[b0 + 96u + lane];
                float4 spm = make_float4(
                    (a0.x + a1.x + a2.x + a3.x) * 0.25f,
                    (a0.y + a1.y + a2.y + a3.y) * 0.25f,
                    (a0.z + a1.z + a2.z + a3.z) * 0.25f,
                    (a0.w + a1.w + a2.w + a3.w) * 0.25f);
                u8* sd0 = (w_in_sp == 0u) ? (const_cast<u8*>(cp.scent0) + u64(sp) * 72ull) : nullptr;
                u8* sd1 = (w_in_sp == 0u) ? (const_cast<u8*>(cp.scent1) + u64(sp) * 72ull) : nullptr;
                dsi_quant_2term_row(spm, sd0, sd1, blk, sub, sch_lo, sch_hi, sc_sq);
            }
            float4 mr = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 msr = mr;
            float mk_sq = 0.0f;
            if (p_ok) {
                for (u32 j = 0u; j < 64u; j++) {
                    float4 kv = dsi_ld_k4_nvf4(k_buf, my_pr[j], kd, blk, sub);
                    float4 r4 = dsi_diff_sub_ru(kv, ch_lo, ch_hi);
                    mr = make_float4(
                        fmaxf(mr.x, r4.x),
                        fmaxf(mr.y, r4.y),
                        fmaxf(mr.z, r4.z),
                        fmaxf(mr.w, r4.w));
                    if (sp_ok) {
                        float4 sr4 = dsi_diff_sub_ru(kv, sch_lo, sch_hi);
                        msr = make_float4(
                            fmaxf(msr.x, sr4.x),
                            fmaxf(msr.y, sr4.y),
                            fmaxf(msr.z, sr4.z),
                            fmaxf(msr.w, sr4.w));
                    }
                    float ksq = __fmaf_ru(
                        kv.x, kv.x,
                        __fmaf_ru(kv.y, kv.y, __fmaf_ru(kv.z, kv.z, __fmul_ru(kv.w, kv.w))));
#pragma unroll
                    for (u32 o = 1u; o < 32u; o <<= 1u) {
                        ksq = __fadd_ru(ksq, __shfl_xor_sync(0xFFFFFFFFu, ksq, o));
                    }
                    mk_sq = fmaxf(mk_sq, ksq);
                }
                if (lane == 0u) {
                    const_cast<float4*>(cp.rad)[p] = dsi_rad_fin(mr, mk_sq, c_sq);
                    s_sp_r[warp] = msr;
                    s_sp_mk[warp] = mk_sq;
                }
            }
            prim::block_sync();
            if (sp_ok && w_in_sp == 0u && lane == 0u) {
                u32 w0 = sp_loc << 2u;
                float4 sr = s_sp_r[w0];
                float smk = s_sp_mk[w0];
#pragma unroll
                for (u32 i = 1u; i < 4u; i++) {
                    float4 t = s_sp_r[w0 + i];
                    sr = make_float4(
                        fmaxf(sr.x, t.x),
                        fmaxf(sr.y, t.y),
                        fmaxf(sr.z, t.z),
                        fmaxf(sr.w, t.w));
                    smk = fmaxf(smk, s_sp_mk[w0 + i]);
                }
                const_cast<float4*>(cp.srad)[sp] = dsi_rad_fin(sr, smk, sc_sq);
            }
            prim::block_sync();
        }
    }
}

TESSERA_FN float dsi_q8_eff_sq_ru(u32 p0, u32 p1, float s0, float s1) {
    float sq = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        float a = prim::from_e2m1((p0 >> (i << 2u)) & 15u) * s0;
        float b = prim::from_e2m1((p1 >> (i << 2u)) & 15u) * s1;
        float hi = fmaxf(fabsf(__fadd_ru(a, b)), fabsf(__fadd_rd(a, b)));
        sq = __fmaf_ru(hi, hi, sq);
    }
    return sq;
}

TESSERA_FN bool dsi_load_q_prune_norms(
    bool q_fin, const DsiNvf4QReg& qr, u32 warp, u32 rg, u32 t,
    DsIdxPruneSmem& sm) {
    u32 grp = rg << 2u;
    u32 sh0 = (t >> 1u) << 3u;
    u32 sh2 = (2u + (t >> 1u)) << 3u;
    bool ok = q_fin && isfinite(qr.qw[0][0]) && isfinite(qr.qw[0][1])
        && isfinite(qr.qw[1][0]) && isfinite(qr.qw[1][1]);
#pragma unroll
    for (u32 h = 0u; h < 2u; h++) {
#pragma unroll
        for (u32 sub = 0u; sub < 2u; sub++) {
            u32 s00 = __shfl_sync(0xFFFFFFFFu, qr.qs[0][h][0], grp + sub);
            u32 s10 = __shfl_sync(0xFFFFFFFFu, qr.qs[1][h][0], grp + sub);
            u32 s01 = __shfl_sync(0xFFFFFFFFu, qr.qs[0][h][1], grp + sub);
            u32 s11 = __shfl_sync(0xFFFFFFFFu, qr.qs[1][h][1], grp + sub);
            float n0 = dsi_q8_eff_sq_ru(
                qr.qa0[h][0][sub], qr.qa1[h][0][sub],
                mma::e4m3_to_f32((s00 >> sh0) & 0xFFu),
                mma::e4m3_to_f32((s10 >> sh0) & 0xFFu));
            float n2 = dsi_q8_eff_sq_ru(
                qr.qa0[h][0][2u + sub], qr.qa1[h][0][2u + sub],
                mma::e4m3_to_f32((s00 >> sh2) & 0xFFu),
                mma::e4m3_to_f32((s10 >> sh2) & 0xFFu));
            float r1 = dsi_q8_eff_sq_ru(
                qr.qa0[h][1][sub], qr.qa1[h][1][sub],
                mma::e4m3_to_f32((s01 >> sh0) & 0xFFu),
                mma::e4m3_to_f32((s11 >> sh0) & 0xFFu));
            float r2 = dsi_q8_eff_sq_ru(
                qr.qa0[h][1][2u + sub], qr.qa1[h][1][2u + sub],
                mma::e4m3_to_f32((s01 >> sh2) & 0xFFu),
                mma::e4m3_to_f32((s11 >> sh2) & 0xFFu));
            float sn = __fadd_ru(n0, n2);
            sn = __fadd_ru(sn, __shfl_xor_sync(0xFFFFFFFFu, sn, 1u));
            sn = __fadd_ru(sn, __shfl_xor_sync(0xFFFFFFFFu, sn, 2u));
            r1 = __fadd_ru(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1u));
            r1 = __fadd_ru(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2u));
            r2 = __fadd_ru(r2, __shfl_xor_sync(0xFFFFFFFFu, r2, 1u));
            r2 = __fadd_ru(r2, __shfl_xor_sync(0xFFFFFFFFu, r2, 2u));
            float4 qn = make_float4(
                __fsqrt_ru(__fadd_ru(__fadd_ru(sn, r1), r2)),
                __fsqrt_ru(sn),
                __fsqrt_ru(r1),
                __fsqrt_ru(r2));
            ok = ok && isfinite(qn.x) && isfinite(qn.y) && isfinite(qn.z) && isfinite(qn.w);
            if (t == 0u) {
                sm.q_norm[warp][h * 16u + sub * 8u + rg] = qn;
            }
        }
    }
    return __all_sync(0xFFFFFFFFu, ok);
}

TESSERA_FN float dsi_ub_head_term(float dot_c, float w_val, float4 qn, float4 r) {
    float sub_dl = __fmaf_ru(qn.y, r.y, __fmaf_ru(qn.z, r.z, __fmul_ru(qn.w, r.w)));
    float dl = fminf(__fmul_ru(qn.x, r.x), sub_dl);
    if (w_val >= 0.0f) {
        return __fmul_ru(fmaxf(__fadd_ru(dot_c, dl), 0.0f), w_val);
    }
    return __fmul_ru(fmaxf(__fsub_rd(dot_c, dl), 0.0f), w_val);
}

TESSERA_FN void dsi_ub_finish(
    const float s0[4], const float s1[4], const DsiNvf4QReg& qr, const float4* qn, u32 rg,
    const float4* rad_p, float out2[2]) {
    float4 r0 = rad_p[0];
    float4 r1 = rad_p[1];
    float4 qv = qn[rg];
    float a0 = dsi_ub_head_term(s0[0], qr.qw[0][0], qv, r0);
    float a1 = dsi_ub_head_term(s0[1], qr.qw[0][0], qv, r1);
    qv = qn[rg + 8u];
    a0 = __fadd_ru(a0, dsi_ub_head_term(s0[2], qr.qw[0][1], qv, r0));
    a1 = __fadd_ru(a1, dsi_ub_head_term(s0[3], qr.qw[0][1], qv, r1));
    qv = qn[rg + 16u];
    float b0 = dsi_ub_head_term(s1[0], qr.qw[1][0], qv, r0);
    float b1 = dsi_ub_head_term(s1[1], qr.qw[1][0], qv, r1);
    qv = qn[rg + 24u];
    out2[0] = __fadd_ru(a0, __fadd_ru(b0, dsi_ub_head_term(s1[2], qr.qw[1][1], qv, r0)));
    out2[1] = __fadd_ru(a1, __fadd_ru(b1, dsi_ub_head_term(s1[3], qr.qw[1][1], qv, r1)));
}

// Score 64 2-term NVFP4 centroids with 4-acc UB reduction.
TESSERA_FN void dsi_nvf4_pair_ub_s(
    DsIdxPruneSmem& sm, u32 buf, const DsiNvf4QReg& qr, u32 warp, u32 rg, u32 t, u32 lane,
    float& ub0, float& ub1) {
    u32 r_ld = lane & 7u;
    u32 c_ld = ((lane >> 3u) << 2u) ^ ((lane & 6u) << 1u);
    u32 b0 = buf << 1u;
    u32 k0_s = u32(__cvta_generic_to_shared(&sm.u.st[0][b0].k[r_ld][c_ld]));
    u32 s0_s = u32(__cvta_generic_to_shared(&sm.u.st[0][b0].ksc[rg]));
    constexpr u32 ST_BYTES = u32(sizeof(DsIdxNvf4Stage));
    float q00 = 0.f;
    float q01 = 0.f;
    float prev0 = 0.f;
    float prev1 = 0.f;
#pragma unroll 1
    for (u32 q = 0u; q < 4u; q++) {
        u32 ba[4], bb[4];
        dsi_ldm_x4_s(ba, k0_s + (q << 10u));
        dsi_ldm_x4_s(bb, k0_s + (q << 10u) + 512u);
        uint2 ka = dsi_lds_u2_s(s0_s + (q << 7u));
        uint2 kb = dsi_lds_u2_s(s0_s + (q << 7u) + 64u);
        float s0[4] = {}, s1[4] = {}, s2[4] = {}, s3[4] = {}, a[2], b[2];
#pragma unroll 1
        for (u32 cm = 0u; cm < 2u; cm++) {
            dsi_mma_nvf4_v(s0, qr.qa0[0][0], ba,      qr.qs[0][0][0], ka.x);
            dsi_mma_nvf4_v(s1, qr.qa0[1][0], ba,      qr.qs[0][1][0], ka.x);
            dsi_mma_nvf4_v(s2, qr.qa0[0][0], bb,      qr.qs[0][0][0], kb.x);
            dsi_mma_nvf4_v(s3, qr.qa0[1][0], bb,      qr.qs[0][1][0], kb.x);
            dsi_mma_nvf4_v(s0, qr.qa0[0][1], ba + 2u, qr.qs[0][0][1], ka.y);
            dsi_mma_nvf4_v(s1, qr.qa0[1][1], ba + 2u, qr.qs[0][1][1], ka.y);
            dsi_mma_nvf4_v(s2, qr.qa0[0][1], bb + 2u, qr.qs[0][0][1], kb.y);
            dsi_mma_nvf4_v(s3, qr.qa0[1][1], bb + 2u, qr.qs[0][1][1], kb.y);
            dsi_mma_nvf4_v(s0, qr.qa1[0][0], ba,      qr.qs[1][0][0], ka.x);
            dsi_mma_nvf4_v(s1, qr.qa1[1][0], ba,      qr.qs[1][1][0], ka.x);
            dsi_mma_nvf4_v(s2, qr.qa1[0][0], bb,      qr.qs[1][0][0], kb.x);
            dsi_mma_nvf4_v(s3, qr.qa1[1][0], bb,      qr.qs[1][1][0], kb.x);
            dsi_mma_nvf4_v(s0, qr.qa1[0][1], ba + 2u, qr.qs[1][0][1], ka.y);
            dsi_mma_nvf4_v(s1, qr.qa1[1][1], ba + 2u, qr.qs[1][1][1], ka.y);
            if (cm == 0u) {
                dsi_ldm_x4_s(ba, k0_s + ST_BYTES + (q << 10u));
                ka = dsi_lds_u2_s(s0_s + ST_BYTES + (q << 7u));
            }
            dsi_mma_nvf4_v(s2, qr.qa1[0][1], bb + 2u, qr.qs[1][0][1], kb.y);
            dsi_mma_nvf4_v(s3, qr.qa1[1][1], bb + 2u, qr.qs[1][1][1], kb.y);
            if (cm == 0u) {
                dsi_ldm_x4_s(bb, k0_s + ST_BYTES + (q << 10u) + 512u);
                kb = dsi_lds_u2_s(s0_s + ST_BYTES + (q << 7u) + 64u);
            }
        }
        const float4* rp = reinterpret_cast<const float4*>(&sm.u.st[1][0]) + (buf << 6u) + (q << 4u) + (t << 1u);
        dsi_ub_finish(s0, s1, qr, sm.q_norm[warp], rg, rp, a);
        dsi_ub_finish(s2, s3, qr, sm.q_norm[warp], rg, rp + 8u, b);
        bool hi1 = (rg & 1u) != 0u;
        float p0 = __fadd_ru(hi1 ? b[0] : a[0], __shfl_xor_sync(0xFFFFFFFFu, hi1 ? a[0] : b[0], 4u));
        float p1 = __fadd_ru(hi1 ? b[1] : a[1], __shfl_xor_sync(0xFFFFFFFFu, hi1 ? a[1] : b[1], 4u));
        if ((q & 1u) == 0u) {
            prev0 = p0;
            prev1 = p1;
        } else {
            bool hi2 = (rg & 2u) != 0u;
            float t0 = __fadd_ru(
                hi2 ? p0 : prev0, __shfl_xor_sync(0xFFFFFFFFu, hi2 ? prev0 : p0, 8u));
            float t1 = __fadd_ru(
                hi2 ? p1 : prev1, __shfl_xor_sync(0xFFFFFFFFu, hi2 ? prev1 : p1, 8u));
            if (q == 1u) {
                q00 = t0;
                q01 = t1;
            } else {
                bool hi4 = (rg & 4u) != 0u;
                ub0 = __fadd_ru(hi4 ? t0 : q00, __shfl_xor_sync(0xFFFFFFFFu, hi4 ? q00 : t0, 16u));
                ub1 = __fadd_ru(hi4 ? t1 : q01, __shfl_xor_sync(0xFFFFFFFFu, hi4 ? q01 : t1, 16u));
            }
        }
    }
}
#endif

}  // namespace

#endif
