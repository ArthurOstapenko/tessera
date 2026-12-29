// BF16 radix top-k and MXFP8 group indexer helpers.

#if defined(TESSERA_CUDA)

constexpr u32 GI_B16_CAP = 4096u;

struct alignas(16) gi_topk_bf16_smem {
    union {
        u32 hist[4096];
        struct {
            u32 g[GI_B16_CAP];
            u8 tag[GI_B16_CAP];
        } cand;
    } u;
    u32 lo_hist[16];
    u32 s_scan[2][8];
    u32 hi_thr;
    u32 gt_hi;
    u32 eq_hi;
    u32 lo_thr;
    u32 gt_total;
};

static __device__ __forceinline__ void gi_bf16_hist(u32* hist, u32 bkt, u32 lane, bool valid) {
    u32 active = __ballot_sync(0xFFFFFFFFu, valid);
    if (active != 0u && valid) {
        u32 eq = __match_any_sync(active, bkt);
        if (lane == (__ffs(eq) - 1u)) {
            atomicAdd(&hist[bkt], __popc(eq));
        }
    }
}

static __device__ __forceinline__ void gi_bf16_scan(
    u32 s_scan[2][8], u32& scan_it, u32 val, u32 warp, u32 lane, u32& base, u32& tot) {
    u32 wsum = val;
#pragma unroll
    for (u32 o = 1u; o < 32u; o <<= 1u) {
        u32 v = __shfl_up_sync(0xFFFFFFFFu, wsum, o);
        if (lane >= o) wsum += v;
    }
    u32 buf = scan_it & 1u;
    scan_it++;
    if (lane == 31u) s_scan[buf][warp] = wsum;
    prim::block_sync();
    u32 wb = 0u;
    tot = 0u;
#pragma unroll
    for (u32 w = 0u; w < 8u; w++) {
        u32 x = s_scan[buf][w];
        if (w < warp) wb += x;
        tot += x;
    }
    base = wb + (wsum - val);
}

template <typename Emit>
static __device__ __forceinline__ void gi_bf16_emit(
    gi_topk_bf16_smem& sm, const u16* sc, u32 complete, u32 cur_g, u32 take, u32 tid, Emit emit) {
    if (take == 0u) {
        if (tid == 0u) emit(0u, cur_g);
        return;
    }
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 scan_it = 0u;
    bool vec8 = (reinterpret_cast<u64>(sc) & 15ull) == 0ull;
    u32 complete8 = vec8 ? (complete & ~7u) : 0u;

    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (u32 i = tid; i < 1024u; i += 256u) {
        reinterpret_cast<uint4*>(sm.u.hist)[i] = z4;
    }
    prim::block_sync();

    auto add_pair = [&](u32 w, bool in) {
        gi_bf16_hist(sm.u.hist, (w & 0xFFFFu) >> 4u, lane, in);
        gi_bf16_hist(sm.u.hist, w >> 20u, lane, in);
    };
    for (u32 g0 = 0u; g0 < complete8; g0 += 2048u) {
        u32 g = g0 + (tid << 3u);
        bool in = g < complete8;
        uint4 v = in ? *reinterpret_cast<const uint4*>(sc + g) : z4;
        add_pair(v.x, in);
        add_pair(v.y, in);
        add_pair(v.z, in);
        add_pair(v.w, in);
    }
    for (u32 g0 = complete8; g0 < complete; g0 += 256u) {
        u32 g = g0 + tid;
        bool in = g < complete;
        gi_bf16_hist(sm.u.hist, in ? (u32(sc[g]) >> 4u) : 0u, lane, in);
    }
    prim::block_sync();

    u32 chunk_base = (255u - tid) << 4u;
    u32 c = 0u;
#pragma unroll
    for (u32 k = 0u; k < 16u; k += 4u) {
        uint4 h = *reinterpret_cast<const uint4*>(sm.u.hist + chunk_base + k);
        c += h.x + h.y + h.z + h.w;
    }
    u32 excl = 0u, total_h = 0u;
    gi_bf16_scan(sm.s_scan, scan_it, c, warp, lane, excl, total_h);
    (void)total_h;
    if (excl < take && take <= excl + c) {
        u32 run = excl;
        for (int k = 15; k >= 0; k--) {
            u32 hk = sm.u.hist[chunk_base + u32(k)];
            if (run + hk >= take) {
                sm.hi_thr = chunk_base + u32(k);
                sm.gt_hi = run;
                sm.eq_hi = hk;
                break;
            }
            run += hk;
        }
    }
    if (tid < 16u) sm.lo_hist[tid] = 0u;
    prim::block_sync();

    u32 hi_thr = sm.hi_thr;
    u32 gt_hi = sm.gt_hi;
    bool use_smem = (gt_hi + sm.eq_hi) <= GI_B16_CAP;
    u32 cand_cnt = 0u;

    auto check_pair = [&](u32 w, u32 sb, bool in, u32& bits, u32& eq_bits) {
        if (!in) return;
        u32 h0 = (w & 0xFFFFu) >> 4u;
        u32 h1 = w >> 20u;
        if (h0 >= hi_thr) {
            bits |= 1u << sb;
            if (h0 == hi_thr) eq_bits |= 1u << sb;
        }
        if (h1 >= hi_thr) {
            bits |= 1u << (sb + 1u);
            if (h1 == hi_thr) eq_bits |= 1u << (sb + 1u);
        }
    };
    auto hist_eq_pair = [&](u32 w, u32 sb, u32 eq_bits) {
        gi_bf16_hist(sm.lo_hist, w & 15u, lane, (eq_bits & (1u << sb)) != 0u);
        gi_bf16_hist(sm.lo_hist, (w >> 16u) & 15u, lane, (eq_bits & (1u << (sb + 1u))) != 0u);
    };
    auto push_pair = [&](u32 w, u32 g_base, u32 sb, u32 bits, u32& pos) {
        if ((bits & (1u << sb)) != 0u) {
            u32 o0 = w & 0xFFFFu;
            sm.u.cand.g[pos] = g_base;
            sm.u.cand.tag[pos] = ((o0 >> 4u) > hi_thr) ? u8(16u) : u8(o0 & 15u);
            pos++;
        }
        if ((bits & (1u << (sb + 1u))) != 0u) {
            u32 o1 = w >> 16u;
            sm.u.cand.g[pos] = g_base + 1u;
            sm.u.cand.tag[pos] = ((o1 >> 4u) > hi_thr) ? u8(16u) : u8(o1 & 15u);
            pos++;
        }
    };
    for (u32 g0 = 0u; g0 < complete8; g0 += 2048u) {
        u32 g = g0 + (tid << 3u);
        bool in = g < complete8;
        uint4 v = in ? *reinterpret_cast<const uint4*>(sc + g) : z4;
        u32 bits = 0u, eq_bits = 0u;
        check_pair(v.x, 0u, in, bits, eq_bits);
        check_pair(v.y, 2u, in, bits, eq_bits);
        check_pair(v.z, 4u, in, bits, eq_bits);
        check_pair(v.w, 6u, in, bits, eq_bits);
        if (__any_sync(0xFFFFFFFFu, eq_bits != 0u)) {
            hist_eq_pair(v.x, 0u, eq_bits);
            hist_eq_pair(v.y, 2u, eq_bits);
            hist_eq_pair(v.z, 4u, eq_bits);
            hist_eq_pair(v.w, 6u, eq_bits);
        }
        if (use_smem) {
            u32 base = 0u, tot = 0u;
            gi_bf16_scan(sm.s_scan, scan_it, __popc(bits), warp, lane, base, tot);
            if (bits != 0u) {
                u32 pos = cand_cnt + base;
                push_pair(v.x, g + 0u, 0u, bits, pos);
                push_pair(v.y, g + 2u, 2u, bits, pos);
                push_pair(v.z, g + 4u, 4u, bits, pos);
                push_pair(v.w, g + 6u, 6u, bits, pos);
            }
            cand_cnt += tot;
        }
    }
    for (u32 g0 = complete8; g0 < complete; g0 += 256u) {
        u32 g = g0 + tid;
        bool in = g < complete;
        u32 ord = in ? u32(sc[g]) : 0u;
        u32 hi = ord >> 4u;
        gi_bf16_hist(sm.lo_hist, ord & 15u, lane, in && hi == hi_thr);
        if (use_smem) {
            bool hit = in && hi >= hi_thr;
            u32 base = 0u, tot = 0u;
            gi_bf16_scan(sm.s_scan, scan_it, hit ? 1u : 0u, warp, lane, base, tot);
            if (hit) {
                u32 pos = cand_cnt + base;
                sm.u.cand.g[pos] = g;
                sm.u.cand.tag[pos] = (hi > hi_thr) ? u8(16u) : u8(ord & 15u);
            }
            cand_cnt += tot;
        }
    }
    prim::block_sync();

    if (tid == 0u) {
        u32 rem = take - gt_hi;
        u32 run = 0u;
        u32 lt = 0u;
        for (int b = 15; b >= 0; b--) {
            u32 cnt = sm.lo_hist[b];
            if (run + cnt >= rem) {
                lt = u32(b);
                break;
            }
            run += cnt;
        }
        sm.lo_thr = lt;
        sm.gt_total = gt_hi + run;
    }
    prim::block_sync();

    u32 lo_thr = sm.lo_thr;
    u32 gt_total = sm.gt_total;
    u32 need = take - gt_total;
    u32 gt_cnt = 0u;
    u32 eq_cnt = 0u;

    if (use_smem) {
        for (u32 i0 = 0u; i0 < cand_cnt && (gt_cnt < gt_total || eq_cnt < need); i0 += 256u) {
            u32 i = i0 + tid;
            bool in = i < cand_cnt;
            u32 tag = in ? u32(sm.u.cand.tag[i]) : 0u;
            bool gt = in && tag > lo_thr;
            bool eq = in && tag == lo_thr;
            u32 pack = (gt ? (1u << 16u) : 0u) | (eq ? 1u : 0u);
            u32 base = 0u, tot = 0u;
            gi_bf16_scan(sm.s_scan, scan_it, pack, warp, lane, base, tot);
            if (gt) emit(gt_cnt + (base >> 16u), sm.u.cand.g[i]);
            if (eq) {
                u32 ei = eq_cnt + (base & 0xFFFFu);
                if (ei < need) emit(gt_total + ei, sm.u.cand.g[i]);
            }
            gt_cnt += tot >> 16u;
            eq_cnt += tot & 0xFFFFu;
        }
    } else {
        u32 thr = (hi_thr << 4u) | lo_thr;
        auto mark_pair = [&](u32 w, u32 sb, bool in, u32& gbits, u32& ebits) {
            u32 o0 = w & 0xFFFFu;
            u32 o1 = w >> 16u;
            if (in) {
                if (o0 > thr) gbits |= 1u << sb;
                else if (o0 == thr) ebits |= 1u << sb;
                if (o1 > thr) gbits |= 1u << (sb + 1u);
                else if (o1 == thr) ebits |= 1u << (sb + 1u);
            }
        };
        auto emit_pair = [&](u32 g_base, u32 sb, u32 gbits, u32 ebits, u32& gp, u32& ep) {
            if ((gbits & (1u << sb)) != 0u) {
                emit(gp++, g_base);
            } else if ((ebits & (1u << sb)) != 0u) {
                if (ep < need) emit(gt_total + ep, g_base);
                ep++;
            }
            if ((gbits & (1u << (sb + 1u))) != 0u) {
                emit(gp++, g_base + 1u);
            } else if ((ebits & (1u << (sb + 1u))) != 0u) {
                if (ep < need) emit(gt_total + ep, g_base + 1u);
                ep++;
            }
        };
        for (u32 g0 = 0u; g0 < complete8 && (gt_cnt < gt_total || eq_cnt < need); g0 += 2048u) {
            u32 g = g0 + (tid << 3u);
            bool in = g < complete8;
            uint4 v = in ? *reinterpret_cast<const uint4*>(sc + g) : z4;
            u32 gbits = 0u, ebits = 0u;
            mark_pair(v.x, 0u, in, gbits, ebits);
            mark_pair(v.y, 2u, in, gbits, ebits);
            mark_pair(v.z, 4u, in, gbits, ebits);
            mark_pair(v.w, 6u, in, gbits, ebits);
            u32 pack = (__popc(gbits) << 16u) | __popc(ebits);
            u32 base = 0u, tot = 0u;
            gi_bf16_scan(sm.s_scan, scan_it, pack, warp, lane, base, tot);
            if ((gbits | ebits) != 0u) {
                u32 gp = gt_cnt + (base >> 16u);
                u32 ep = eq_cnt + (base & 0xFFFFu);
                emit_pair(g + 0u, 0u, gbits, ebits, gp, ep);
                emit_pair(g + 2u, 2u, gbits, ebits, gp, ep);
                emit_pair(g + 4u, 4u, gbits, ebits, gp, ep);
                emit_pair(g + 6u, 6u, gbits, ebits, gp, ep);
            }
            gt_cnt += tot >> 16u;
            eq_cnt += tot & 0xFFFFu;
        }
        for (u32 g0 = complete8; g0 < complete && (gt_cnt < gt_total || eq_cnt < need);
             g0 += 256u) {
            u32 g = g0 + tid;
            bool in = g < complete;
            u32 ord = in ? u32(sc[g]) : 0u;
            bool gt = in && ord > thr;
            bool eq = in && ord == thr;
            u32 pack = (gt ? (1u << 16u) : 0u) | (eq ? 1u : 0u);
            u32 base = 0u, tot = 0u;
            gi_bf16_scan(sm.s_scan, scan_it, pack, warp, lane, base, tot);
            if (gt) emit(gt_cnt + (base >> 16u), g);
            if (eq) {
                u32 ei = eq_cnt + (base & 0xFFFFu);
                if (ei < need) emit(gt_total + ei, g);
            }
            gt_cnt += tot >> 16u;
            eq_cnt += tot & 0xFFFFu;
        }
    }
    if (tid == 0u) emit(take, cur_g);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
template <bool TREE>
static __device__ __forceinline__ void gi_score_mx8_body(
    gi_qt_mx8_smem& sm, const void* q, const void* hw, const void* grp,
    const u32* slots, const u32* positions, const u32* parents, float* scores,
    const u32* page_table, u32 m0, u32 nm, u32 seqs, u32 max_groups,
    u32 ratio, u32 heads, u32 group_topk, u32 tile_groups, u32 ctx_param, u32 page_shift,
    u32 q_bf16, u32 hw_bf16) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 r0 = 0u;
    if (!gi_qt_init<gi_qt_mx8_smem, TREE>(
            sm, slots, positions, parents, m0, nm, seqs, max_groups, ratio, group_topk,
            tile_groups, tid, r0))
        return;
    u32 lm = r0 + warp;
    u32 rg = lane >> 2u;
    u32 t = lane & 3u;
    u32 my_comp = (warp < sm.nr) ? sm.my_comp[warp] : 0u;
    bool q_active = TREE ? (sm.j_begin < my_comp) : (gi_sparse(my_comp, group_topk) && sm.j_begin < my_comp);
    u32 qr[2][4][4];
    u32 q_sa[2] = {0u, 0u};
    float w0[2] = {}, w8[2] = {};
    if (q_active) {
        gi_load_q_mx8(
            q, hw, m0 + lm, heads, 0u, rg, t, lane, q_bf16, hw_bf16, qr[0], q_sa[0], w0[0], w8[0]);
        if (heads >= 32u) {
            gi_load_q_mx8(
                q, hw, m0 + lm, heads, 16u, rg, t, lane, q_bf16, hw_bf16, qr[1], q_sa[1], w0[1],
                w8[1]);
        }
    }
    u32 krow0 = ((lane >> 4u) << 3u) + (lane & 7u);
    u32 k_ch_bit = (lane >> 3u) & 1u;
    u32 l_row7 = lane & 7u;
    u64 out_off = u64(lm) * u64(max_groups);
    auto run_half = [&](const u8 k_smem[32][128], u32 pass, u32 jh, bool& has_prev, u32& prev_j0,
                        float acc[8]) {
        if (gi_qt_active<gi_qt_mx8_smem, TREE>(sm, warp, pass, my_comp, group_topk, jh)) {
            if (heads == 32u) {
                if (has_prev) {
                    gi_mma_mx8_32h_pipe<true>(
                        k_smem, qr, q_sa, w0, w8, krow0, k_ch_bit, l_row7, acc, scores, out_off,
                        prev_j0, sm.j_end, my_comp, rg, t);
                } else {
                    gi_mma_mx8_32h_pipe<false>(
                        k_smem, qr, q_sa, w0, w8, krow0, k_ch_bit, l_row7, acc, scores, out_off,
                        0u, sm.j_end, my_comp, rg, t);
                }
                prev_j0 = jh;
                has_prev = true;
            } else {
                gi_mma_mx8_16h(
                    k_smem, qr[0], q_sa[0], w0[0], w8[0], krow0, k_ch_bit, l_row7, acc, true);
                if (heads >= 32u) {
                    gi_mma_mx8_16h(
                        k_smem, qr[1], q_sa[1], w0[1], w8[1], krow0, k_ch_bit, l_row7, acc, false);
                }
                if (heads > 32u) {
                    for (u32 h0 = 32u; h0 < heads; h0 += 16u) {
                        u32 qh[4][4], hsc;
                        float hw0, hw8;
                        gi_load_q_mx8(
                            q, hw, m0 + lm, heads, h0, rg, t, lane, q_bf16, hw_bf16, qh, hsc, hw0,
                            hw8);
                        gi_mma_mx8_16h(
                            k_smem, qh, hsc, hw0, hw8, krow0, k_ch_bit, l_row7, acc, false);
                    }
                }
                gi_qt_reduce_store(acc, scores, out_off, jh, sm.j_end, my_comp, rg, t);
            }
        } else if (has_prev) {
            gi_qt_reduce_store(acc, scores, out_off, prev_j0, sm.j_end, my_comp, rg, t);
            has_prev = false;
        }
    };
    u32 passes = sm.same_slot ? 1u : sm.nr;
    for (u32 pass = 0u; pass < passes; pass++) {
        gi_qt_pass_begin(sm, slots, m0, pass, tid);
        u32 st = 0u;
        u32 j0 = sm.j_begin;
        if (j0 < sm.j_lim) {
            gi_load_fp8_64(
                grp, sm.k[0], sm.cur_slot, ratio, ctx_param, page_shift, page_table, j0, sm.j_lim,
                tid);
        }
        if (j0 + 64u < sm.j_lim) {
            gi_load_fp8_64(
                grp, sm.k[1], sm.cur_slot, ratio, ctx_param, page_shift, page_table, j0 + 64u,
                sm.j_lim, tid);
        }
        bool has_prev = false;
        u32 prev_j0 = 0u;
        float acc[8];
        for (; j0 < sm.j_lim; j0 += 64u) {
            bool has_next = (j0 + 64u < sm.j_lim);
            if (has_next) attn_cp_wait1();
            else attn_cp_wait0();
            prim::block_sync();
            if (j0 + 128u < sm.j_lim) {
                u32 p_st = (st == 0u) ? 2u : (st - 1u);
                gi_load_fp8_64(
                    grp, sm.k[p_st], sm.cur_slot, ratio, ctx_param, page_shift, page_table,
                    j0 + 128u, sm.j_lim, tid);
            }
            run_half(sm.k[st][0], pass, j0, has_prev, prev_j0, acc);
            if (j0 + 32u < sm.j_lim) {
                run_half(sm.k[st][1], pass, j0 + 32u, has_prev, prev_j0, acc);
            }
            st = (st == 2u) ? 0u : (st + 1u);
        }
        if (has_prev) {
            gi_qt_reduce_store(acc, scores, out_off, prev_j0, sm.j_end, my_comp, rg, t);
        }
        if (pass + 1u < passes) prim::block_sync();
    }
}
#endif

#endif
