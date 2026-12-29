#include <tessera/1/core>
#include <tessera/1/trellis>
#include "moe_decode_k4.cuh"
#include "moe_decode_common.cuh"
#include "moe_decode_gu.cuh"

#if defined(TESSERA_CUDA)

#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 1

static __device__ __forceinline__ void dec_load_mid(
    const float* mid_part, float sm_out[8][128], u64 base, u32 j, u32 lane, u32 sk, bool reuse,
    float dst[4]) {
    if (reuse) {
        trellis::load4(&sm_out[j][lane << 2u], dst);
        return;
    }
    dst[0] = dst[1] = dst[2] = dst[3] = 0.0f;
    for (u32 s = 0u; s < sk; s++) {
        float4 t = trellis::ld_cg_f4(mid_part + base + u64(s) * 128u);
        dst[0] += t.x; dst[1] += t.y; dst[2] += t.z; dst[3] += t.w;
    }
}

static __device__ __noinline__ void dec_fc1_prep(
    const void* gate_sv, const void* up_sv, const void* down_su, const float* mid_part,
    u32* down_btab, u32 total_rows, u32 ffn, u32 sk, u32 flags, float up_cap, float gate_cap,
    u32 c, u32 mat_id, u32 slot, u32 raw, u32 row0, u32 nr, u32* sm_btab, float sm_out[8][128]) {
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, chunks = ffn >> 7u;
    bool grouped = (flags & DEC_GROUPED) != 0u, plain = (flags & DEC_PLAIN_RELU2) != 0u;
    bool c_one = (flags & DEC_COMPACT_ONE) != 0u, reuse = c_one && sk == 1u;
    bool compact = !grouped || (c_one && nr == 1u);
    bool warp0_only = compact && nr == 1u;
    u32 bstride = dec_btab_words(grouped);
    float a[4];
    if (j < nr) {
        u64 row = u64(row0) + j;
        u32 base = (c << 7u) + (lane << 2u);
        u64 sv_off = u64(raw) * ffn + base;
        bool in_bf16 = (flags & DEC_INNER_BF16) != 0u;
        u32 gsv_m = (flags >> DEC_GSV_SHIFT) & 3u, dsu_m = (flags >> DEC_DSU_SHIFT) & 3u;
        float sc[4], dsu[4];
        dec_load_scale4(down_su, sv_off, dsu_m, dsu);
        if (plain) {
            u64 g0 = ((u64(c) * total_rows + row) * sk) * 128u + (lane << 2u);
            float gv[4];
            dec_load_mid(mid_part, sm_out, g0, j, lane, sk, reuse, gv);
            dec_load_scale4(gate_sv, sv_off, gsv_m, sc);
            trellis::wht128(gv, gsv_m == 2u ? sc[0] * trellis::INV_SQRT128 : trellis::INV_SQRT128);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                float r = fmaxf(gsv_m == 2u ? gv[i] : (gv[i] * sc[i]), 0.0f), act = r * r;
                if (in_bf16) act = prim::round_bf16(act);
                a[i] = (dsu_m == 2u) ? act : (act * dsu[i]);
            }
        } else {
            u64 g0 = ((u64(c) * 2u * total_rows + row) * sk) * 128u + (lane << 2u);
            u64 u0 = (((u64(c) * 2u + 1u) * total_rows + row) * sk) * 128u + (lane << 2u);
            u32 usv_m = (flags >> DEC_USV_SHIFT) & 3u;
            float gv[4], uv[4];
            dec_load_mid(mid_part, sm_out, g0, j, lane, sk, reuse && mat_id == 0u, gv);
            dec_load_scale4(gate_sv, sv_off, gsv_m, sc);
            trellis::wht128(gv, gsv_m == 2u ? sc[0] * trellis::INV_SQRT128 : trellis::INV_SQRT128);
            if (gsv_m != 2u) {
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) gv[i] *= sc[i];
            }
            dec_load_mid(mid_part, sm_out, u0, j, lane, sk, reuse && mat_id != 0u, uv);
            dec_load_scale4(up_sv, sv_off, usv_m, sc);
            trellis::wht128(uv, usv_m == 2u ? sc[0] * trellis::INV_SQRT128 : trellis::INV_SQRT128);
            if (usv_m != 2u) {
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) uv[i] *= sc[i];
            }
            if ((flags & DEC_UP_SOFTCAP) != 0u) {
                float inv = 1.0f / up_cap;
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) uv[i] = up_cap * tanhf(uv[i] * inv);
            } else if ((flags & DEC_UP_CLAMP) != 0u) {
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) uv[i] = fminf(fmaxf(uv[i], -up_cap), up_cap);
            }
            if ((flags & DEC_UP_Y_BF16) != 0u) {
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) uv[i] = prim::round_bf16(uv[i]);
            }
            bool soft = (flags & DEC_GATE_SOFTCAP) != 0u, gclamp = (flags & DEC_GATE_CLAMP) != 0u;
            bool gsilu_clamp = (flags & DEC_GATE_SILU_CLAMP) != 0u;
            float inv_cap = soft ? (1.0f / gate_cap) : 0.0f;
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                float act;
                if (soft) {
                    float half = (gate_cap * tanhf(gv[i] * inv_cap)) * 0.5f;
                    act = (half + half * tanhf(0.5f * gv[i])) * uv[i];
                } else if (gsilu_clamp) {
                    act = fminf(dec_silu(gv[i]), gate_cap) * uv[i];
                } else {
                    float t = gclamp ? fminf(gv[i], gate_cap) : gv[i];
                    act = dec_silu(t) * uv[i];
                }
                if (in_bf16) act = prim::round_bf16(act);
                a[i] = (dsu_m == 2u) ? act : (act * dsu[i]);
            }
        }
        trellis::wht128(a, dsu_m == 2u ? dsu[0] * trellis::INV_SQRT128 : trellis::INV_SQRT128);
    }
    if (reuse) { if (warp0_only) __syncwarp(); else prim::block_sync(); }
    if (j < nr) {
        if (!compact) trellis::store_bfrag(sm_btab, j, lane, a);
        else dec_store_compact(sm_btab, lane, a);
    }
    if (warp0_only) __syncwarp(); else prim::block_sync();
    u32 n_v4 = compact ? 16u : 128u;
    if (tid < n_v4) {
        u32* bdst = down_btab + (u64(slot) * chunks + c) * bstride;
        reinterpret_cast<uint4*>(bdst)[tid] = reinterpret_cast<const uint4*>(sm_btab)[tid];
    }
}

static __device__ __forceinline__ void dec_fc1_arrive(
    const void* gate_sv, const void* up_sv, const void* down_su, const float* mid_part,
    u32* down_btab, u32* cnt, u32 total_rows, u32 ffn, u32 sk, u32 flags, float up_cap,
    float gate_cap, u32 c, u32 mat_id, u32 slot, u32 raw, u32 row0, u32 nr, u32* sm_btab,
    float sm_out[8][128], u32& sm_last) {
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 chunks = ffn >> 7u;
    bool grouped = (flags & DEC_GROUPED) != 0u;
    bool compact = !grouped || ((flags & DEC_COMPACT_ONE) != 0u && nr == 1u);
    u32 need = ((flags & DEC_PLAIN_RELU2) != 0u) ? sk : (2u * sk);
    u32* cp = cnt + slot * chunks + c;
    bool warp0_only = compact && nr == 1u;
    if (warp0_only) {
        if (j > 0u) return;
        __syncwarp();
    } else {
        prim::block_sync();
    }
    u32 is_last = (tid == 0u) ? dec_arrive_counter(cp, need) : 0u;
    if (warp0_only) {
        if (__shfl_sync(0xFFFFFFFFu, is_last, 0) == 0u) return;
    } else {
        if (tid == 0u) sm_last = is_last;
        prim::block_sync();
        if (!sm_last) return;
    }
    dec_fc1_prep(gate_sv, up_sv, down_su, mid_part, down_btab, total_rows, ffn, sk, flags, up_cap,
                 gate_cap, c, mat_id, slot, raw, row0, nr, sm_btab, sm_out);
}

static __device__ __forceinline__ void dec_fc1_store_mid(
    float* mid_part, const float sm_out[8][128], u32 total_rows, u32 sk, u32 flags, u32 c,
    u32 mat_id, u32 sk_idx, u32 row0, u32 nr) {
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    if (j < nr) {
        u32 mats = ((flags & DEC_PLAIN_RELU2) != 0u) ? 1u : 2u;
        u64 mrow = ((u64(c) * mats + mat_id) * total_rows + row0 + j) * sk + sk_idx;
        float v[4];
        trellis::load4(&sm_out[j][lane << 2u], v);
        *reinterpret_cast<float4*>(mid_part + mrow * 128u + (lane << 2u)) =
            make_float4(v[0], v[1], v[2], v[3]);
    }
}

template <u32 K2, u32 BOOK, u32 WT_WORDS>
static __device__ __forceinline__ void dec_fc1_body(
    const void* x, const void* signs_in, bool input_side, const u8* mat, const void* su,
    u32 hidden, u32 ffn, u32 repeat, u32 sk, u32 flags, u32 c, u32 mat_id, u32 sk_idx, u32 slot,
    u32 raw, u32 nr, bool keep_l2, u32 my_rid, dec_fc1_smem<WT_WORDS>& sm) {
    constexpr u32 TB = trellis::tile_bytes_b<K2, BOOK>, CHUNK = DEC_CHUNK;
    constexpr bool EVICT = DEC_EVICT_CONST;
    (void)keep_l2;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    bool grouped = (flags & DEC_GROUPED) != 0u;
    bool x_bf16 = (flags & DEC_X_BF16) != 0u;
    bool has_sg = (flags & DEC_HAS_SIGNS_IN) != 0u;
    bool sg_bf16 = (flags & DEC_SIGNS_IN_BF16) != 0u;
    bool x_rnd = (flags & DEC_X_ROUND_BF16) != 0u;

    u32 blk_per = hidden >> 7u;
    u32 k_per = (blk_per + sk - 1u) / sk;
    u32 k_start = sk_idx * k_per;
    u32 k_end = min(blk_per, k_start + k_per);
    float acc[1][4] = {};
    if (k_start < k_end) {
        u64 local = input_side ? (u64(c) * 64u) : (u64(c) * (hidden >> 1u));
        u64 sG = (input_side ? u64(ffn >> 1u) : 64ull) * u64(TB);
        const u8* gb = mat + local * TB + u64(k_start) * sG;
        trellis::word_map wm = trellis::book_map_b<K2, BOOK>(lane);

        u64 su_row = u64(raw) * hidden;
        u32 su_mode = (flags >> (mat_id ? DEC_USU_SHIFT : DEC_GSU_SHIFT)) & 3u;
        bool c_one = (flags & DEC_COMPACT_ONE) != 0u && nr == 1u;
        u32 step_k = c_one ? DEC_COMPACT_CHUNK : CHUNK;
        constexpr bool Q7X = (BOOK == trellis::BOOK_Q7X) && (DEC_Q7X_SMEM == 0);
        constexpr bool REG_W = (DEC_USE_REG_FC1 != 0) && !Q7X && DEC_REG_K2(K2);
        constexpr bool FC1_PAR = (DEC_FC1_PAR != 0) && (BOOK == trellis::BOOK_Q7X) && (DEC_Q7X_SMEM != 0) && (K2 <= 4u);
        constexpr bool TMA_W = (DEC_USE_TMA != 0) && !Q7X && !REG_W && !FC1_PAR;
        bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull && (!(FC1_PAR || TMA_W) || (sG & 15ull) == 0ull);
        u32 nw[(Q7X || REG_W || TMA_W) ? 1u : trellis::blk_regs_b<K2, BOOK>]; u32 buf = 0u;
        const u8* wg = nullptr; u64 pol = 0ull;
        u32 raw_w[Q7X ? trellis::q7x_reg_count<K2> : (REG_W ? 4u : 1u)];
        u32 ph0 = 0u, ph1 = 0u; (void)ph0; (void)ph1;
        bool fhi = (tid >= 128u);
        u32 fltid = tid & 127u;
        u32 f_pairs = ((step_k & 1u) == 0u) ? ((k_end - k_start) & ~1u) : 0u;
        const u8* fgb = gb + (fhi ? sG : 0ull);
        const u8* tma_p = gb + 2ull * sG;
        if constexpr (Q7X) {
            wg = trellis::q7x_warp_ptr<K2>(gb, j, lane); pol = trellis::q7x_wpol(dec_keep_l2(keep_l2));
            trellis::q7x_load_blk<K2>(wg, lane, pol, raw_w);
#if DEC_USE_REG_FC1
        } else if constexpr (REG_W) {
            wg = dec_reg_wp<K2>(gb, j, lane); pol = dec_reg_pol(!dec_keep_l2(keep_l2));
            dec_reg_load4<K2>(wg, lane, pol, raw_w);
#endif
        } else if constexpr (FC1_PAR) {
            if (f_pairs > 0u) trellis::blk_load_b<K2, BOOK, EVICT>(fgb, fltid, aligned, nw);
#if DEC_USE_TMA
        } else if constexpr (TMA_W) {
            if (aligned && tid == 0u) {
                pol = dec_tma_pol(!dec_keep_l2(keep_l2));
                dec_tma_init2(sm.k.mbar);
                dec_tma_issue(sm.k.wtiles[0], gb, 64u * TB, &sm.k.mbar[0], pol);
                if (k_start + 1u < k_end) {
                    dec_tma_issue(sm.k.wtiles[1], gb + sG, 64u * TB, &sm.k.mbar[1], pol);
                }
            }
#endif
        } else trellis::blk_load_b<K2, BOOK, EVICT>(gb, tid, aligned, nw);
        for (u32 c0 = k_start; c0 < k_end; c0 += step_k) {
            u32 nb = min(step_k, k_end - c0);
            if constexpr (TMA_W) {
                if (c0 > k_start && (!aligned || (c0 + 1u >= k_end))) prim::block_sync();
            } else {
                if (c0 > k_start) prim::block_sync();
            }
            u32 wpb = c_one ? 1u : ((nb <= 2u) ? (8u / nb) : 2u);
            u32 sub = j / wpb, r_base = j - sub * wpb;
            if (sub < nb && r_base < nr) {
                u32 col = ((c0 + sub) << 7u) + (lane << 2u);
                float su4[4], sg4[4];
                dec_load_scale4(su, su_row + col, su_mode, su4);
                if (has_sg) trellis::load_e4_as(signs_in, col, sg_bf16, sg4);
                for (u32 r = r_base; r < nr; r += wpb) {
                    u32 rid = grouped ? __shfl_sync(0xFFFFFFFFu, my_rid, r) : slot;
                    u32 xr = rid / repeat;
                    float v[4];
                    trellis::load_e4_as(x, u64(xr) * hidden + col, x_bf16, v);
                    if (has_sg) {
#pragma unroll
                        for (u32 i = 0u; i < 4u; i++) { v[i] *= sg4[i]; if (x_rnd) v[i] = prim::round_bf16(v[i]); }
                    }
                    float wht_s = trellis::INV_SQRT128;
                    if (su_mode == 2u) {
                        wht_s *= su4[0];
                    } else {
#pragma unroll
                        for (u32 i = 0u; i < 4u; i++) v[i] *= su4[i];
                    }
                    trellis::wht128(v, wht_s);
                    if (c_one) dec_store_compact(sm.k.btab + sub * 64u, lane, v);
                    else trellis::store_bfrag(sm.k.btab + sub * 512u, r, lane, v);
                }
            }
            if constexpr (Q7X) {
                prim::block_sync();
                const u32* xb = sm.k.btab + (lane << 1u);
                for (u32 g = 0u; g < nb; g++) {
                    bool has_nxt = (c0 + g + 1u < k_end); if (has_nxt) wg += sG;
                    if (c_one) trellis::blk_mma_q7x_direct<K2, 1u, true>(wg, has_nxt, pol, xb, 64u, lane, wm, raw_w, acc);
                    else trellis::blk_mma_q7x_direct<K2, 1u, false>(wg, has_nxt, pol, xb, nb * 512u, lane, wm, raw_w, acc);
                    xb += c_one ? 64u : 512u;
                }
#if DEC_USE_REG_FC1
            } else if constexpr (REG_W) {
                prim::block_sync();
                const u32* xb = sm.k.btab;
                u32 xstep = c_one ? 64u : 512u;
                for (u32 g = 0u; g < nb; g++) {
                    bool has_nxt = (c0 + g + 1u < k_end);
                    const u8* wn = wg + sG;
                    dec_reg_chunk<K2, BOOK>(wg, wn, has_nxt, pol, xb, lane, c_one, wm, raw_w, acc);
                    wg = wn;
                    xb += xstep;
                }
#endif
            } else if constexpr (FC1_PAR) {
                const u32* xb = sm.k.btab + (c_one ? 0u : (lane << 1u));
                u32 xstep = c_one ? 64u : 512u;
                u32 g = 0u;
                for (; g + 1u < nb && (c0 - k_start) + g < f_pairs; g += 2u) {
                    u32* w0 = sm.k.wtiles[buf];
                    u32* w1 = w0 + WT_WORDS;
                    trellis::blk_store_b<K2, BOOK>(nw, fltid, fhi ? w1 : w0);
                    prim::block_sync();
                    if ((c0 - k_start) + g + 2u < f_pairs) {
                        fgb += 2ull * sG;
                        trellis::blk_load_b<K2, BOOK, EVICT>(fgb, fltid, aligned, nw);
                    }
                    dec_fc1_mma<K2, BOOK>(w0, xb, nb, j, lane, c_one, wm, acc);
                    dec_fc1_mma<K2, BOOK>(w1, xb + xstep, nb, j, lane, c_one, wm, acc);
                    xb += 2u * xstep;
                    buf ^= 1u;
                }
                for (; g < nb; g++) {
                    if (g > 0u) prim::block_sync();
                    trellis::blk_load_b<K2, BOOK, EVICT>(gb + u64((c0 - k_start) + g) * sG, tid, aligned, nw);
                    trellis::blk_store_b<K2, BOOK>(nw, tid, sm.k.wtiles[0]);
                    prim::block_sync();
                    dec_fc1_mma<K2, BOOK>(sm.k.wtiles[0], xb, nb, j, lane, c_one, wm, acc);
                    xb += xstep;
                }
#if DEC_USE_TMA
            } else if constexpr (TMA_W) {
                const u32* xb = sm.k.btab + (c_one ? 0u : (lane << 1u));
                u32 xstep = c_one ? 64u : 512u;
                if (aligned) {
                    prim::block_sync();
                    for (u32 g = 0u; g < nb; g++) {
                        u32 ki = c0 + g;
                        dec_mbar_wait(&sm.k.mbar[buf], (buf == 0u) ? ph0 : ph1);
                        if (buf == 0u) ph0 ^= 1u; else ph1 ^= 1u;
                        dec_fc1_mma<K2, BOOK>(sm.k.wtiles[buf], xb, nb, j, lane, c_one, wm, acc);
                        if (ki + 2u < k_end) {
                            prim::block_sync();
                            if (tid == 0u) {
                                dec_tma_issue(sm.k.wtiles[buf], tma_p,
                                              64u * TB, &sm.k.mbar[buf], pol);
                            }
                            tma_p += sG;
                        }
                        xb += xstep;
                        buf ^= 1u;
                    }
                } else {
                    const u8* uptr = gb + u64(c0 - k_start) * sG;
                    for (u32 g = 0u; g < nb; g++, uptr += sG, xb += xstep) {
                        if (g > 0u) prim::block_sync();
                        dec_load_unaligned_smem<K2, BOOK>(uptr, tid, 16u * TB, sm.k.wtiles[0]);
                        prim::block_sync();
                        dec_fc1_mma<K2, BOOK, true>(sm.k.wtiles[0], xb, nb, j, lane, c_one, wm, acc);
                    }
                }
#endif
            } else {
                const u32* xb = sm.k.btab + (c_one ? 0u : (lane << 1u));
                for (u32 g = 0u; g < nb; g++) {
                    trellis::blk_store_b<K2, BOOK>(nw, tid, sm.k.wtiles[buf]);
                    prim::block_sync();
                    if (c0 + g + 1u < k_end) { gb += sG; trellis::blk_load_b<K2, BOOK, EVICT>(gb, tid, aligned, nw); }
                    dec_fc1_mma<K2, BOOK>(sm.k.wtiles[buf], xb, nb, j, lane, c_one, wm, acc);
                    xb += c_one ? 64u : 512u;
                    buf ^= 1u;
                }
            }
        }
        trellis::scale_acc<BOOK, 1u>(acc);
    }
    dec_stage_acc(acc, nr, j, lane, sm.out);
}

template <u32 WT_WORDS>
struct dec_fc1_run_w {
    template <u32 K2, u32 BOOK>
    struct at {
        static __device__ __noinline__ void run(
            const void* x, const void* signs_in, bool input_side, const u8* mat, const void* su,
            u32 hidden, u32 ffn, u32 repeat, u32 sk, u32 flags, u32 c, u32 mat_id, u32 sk_idx,
            u32 slot, u32 raw, u32 nr, bool keep_l2, u32 my_rid, dec_fc1_smem<WT_WORDS>& sm) {
            dec_fc1_body<K2, BOOK, WT_WORDS>(x, signs_in, input_side, mat, su, hidden, ffn, repeat,
                                             sk, flags, c, mat_id, sk_idx, slot, raw, nr, keep_l2,
                                             my_rid, sm);
        }
    };
};

#define DEC_FC1_ARGS                                                                             \
    const void* x, const u32* meta, const u8* gate_w, const void* gate_su, const void* gate_sv,  \
    const u8* up_w, const void* up_su, const void* up_sv, const void* down_su,                   \
    const void* signs_in, u32* down_btab, float* mid_part, u32* cnt, u32 total_rows, u32 hidden, \
    u32 ffn, u32 count, u32 repeat, u32 first, u32 sk, u32 gk2, u32 gbook, u32 uk2, u32 ubook,   \
    u32 flags, float up_cap, float gate_cap

template <bool MAT_OUTER, bool TRACK_L2>
static __device__ __forceinline__ bool dec_fc1_setup(
    const u32* meta, const u8* gate_w, const void* gate_su, const u8* up_w, const void* up_su,
    u32 total_rows, u32 hidden, u32 ffn, u32 count, u32 first, u32 sk, u32 gk2, u32 gbook, u32 uk2,
    u32 ubook, u32 flags, u32& c, u32& mat_id, u32& sk_idx, u32& slot, u32& book, const u8*& w,
    const void*& su, dec_slot& ds) {
    u32 chunks = ffn >> 7u;
    bool plain = (flags & DEC_PLAIN_RELU2) != 0u;
    bool grouped = (flags & DEC_GROUPED) != 0u;
    if constexpr (MAT_OUTER) {
        if (!plain && sk == 1u) {
            u32 num_t = grouped ? min(meta[0], gridDim.y) : min(total_rows, gridDim.y);
            if (blockIdx.y >= num_t) return false;
            u32 hi = (blockIdx.x >= chunks) ? 1u : 0u;
            u32 s = (blockIdx.y << 1u) + hi;
            mat_id = (s >= num_t) ? 1u : 0u;
            slot = mat_id ? (s - num_t) : s;
            c = hi ? (blockIdx.x - chunks) : blockIdx.x;
            sk_idx = 0u;
            w = mat_id ? up_w : gate_w;
            su = mat_id ? up_su : gate_su;
            book = mat_id ? ubook : gbook;
            return dec_resolve_slot<TRACK_L2>(
                w, meta, slot, c == 0u, total_rows, ffn, hidden, count, first,
                mat_id ? uk2 : gk2, book, grouped, ds);
        }
    }
    u32 n_cm = plain ? chunks : (chunks * 2u);
    sk_idx = blockIdx.x / n_cm;
    if (sk_idx >= sk) return false;
    u32 cm = blockIdx.x - sk_idx * n_cm;
    c = plain ? cm : (cm % chunks);
    mat_id = plain ? 0u : (cm / chunks);
    slot = blockIdx.y;
    w = mat_id ? up_w : gate_w;
    su = mat_id ? up_su : gate_su;
    u32 k2 = mat_id ? uk2 : gk2;
    book = mat_id ? ubook : gbook;
    return dec_resolve_slot<TRACK_L2>(w, meta, slot, c == 0u && sk_idx == 0u, total_rows, ffn,
                                      hidden, count, first, k2, book, grouped, ds);
}

#define DEC_FC1_KERNEL(NAME, BLK, WW, GK2, GBOOK, UK2, UBOOK, TRACK_L2, CALL)                   \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, BLK) void NAME(DEC_FC1_ARGS) {          \
        TESSERA_PDL(); (void)gk2; (void)gbook; (void)uk2; (void)ubook;                           \
        __shared__ dec_fc1_smem<WW> sm;                                                          \
        u32 c, mat_id, sk_idx, slot, book; const u8* w; const void* su; dec_slot ds;             \
        if (!dec_fc1_setup<((WW) != 0u) && (DEC_USE_TMA != 0), (TRACK_L2)>(                      \
                meta, gate_w, gate_su, up_w, up_su, total_rows, hidden, ffn, count, first, sk,   \
                GK2, GBOOK, UK2, UBOOK, flags, c, mat_id, sk_idx, slot, book, w, su, ds)) return;\
        bool input_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;    \
        u32 my_rid = dec_load_my_rid(meta, total_rows, count, (flags & DEC_GROUPED) != 0u,       \
                                     ds.row0, ds.nr, threadIdx.x & 31u);                         \
        CALL;                                                                                    \
        dec_fc1_store_mid(mid_part, sm.out, total_rows, sk, flags, c, mat_id, sk_idx, ds.row0,   \
                          ds.nr);                                                                \
        u32& sm_last = reinterpret_cast<u32*>(&sm)[1024u];                                       \
        dec_fc1_arrive(gate_sv, up_sv, down_su, mid_part, down_btab, cnt, total_rows, ffn, sk,   \
                       flags, up_cap, gate_cap, c, mat_id, slot, ds.raw, ds.row0, ds.nr,         \
                       sm.k.btab, sm.out, sm_last);                                              \
    }
#define DEC_FC1_DISPATCH_W(NAME, WW, BLK, GBOOK, UBOOK, HAS_L2, CALL)                            \
    DEC_FC1_KERNEL(NAME, BLK, WW, gk2, GBOOK, uk2, UBOOK,                                        \
                   DEC_AUTO_L2 && ((DEC_USE_TMA != 0) || (HAS_L2)), CALL)
#define DEC_FC1_DISPATCH(NAME, BLK, GBOOK, UBOOK, HAS_Q7X, CALL)                                 \
    DEC_FC1_DISPATCH_W(NAME, trellis::runtime_words, BLK, GBOOK, UBOOK, HAS_Q7X, CALL)
#define DEC_FC1_CALL_ARGS                                                                        \
    x, signs_in, input_side, ds.mat, su, hidden, ffn, repeat, sk, flags, c, mat_id, sk_idx,      \
    slot, ds.raw, ds.nr, ds.keep_l2, my_rid, sm
#if !defined(DEC_ONLY_K2_GEN)
#define DEC_FC1_FAST(NAME, K2, BOOK, WT_WORDS, BLK)                                              \
    DEC_FC1_KERNEL(NAME, BLK, WT_WORDS, K2, BOOK, K2, BOOK,                                      \
                   DEC_AUTO_L2 && ((DEC_USE_TMA != 0) || ((BOOK) == trellis::BOOK_Q7X) ||        \
                                   (DEC_USE_REG_FC1 && DEC_REG_K2(K2))),                         \
                   (dec_fc1_body<K2, BOOK, WT_WORDS>(DEC_FC1_CALL_ARGS)))

// Fused decode split-K gate, up, and activation prep.
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 0 && defined(DEC_ONLY_K2)
DEC_FC1_FAST(DEC_NAME3(dec_fc1_k, DEC_ONLY_K, _mcg_v3), DEC_ONLY_K2, trellis::BOOK_MCG, DEC_FC1_WT(DEC_ONLY_K2), (DEC_ONLY_K2 == 8 && !DEC_TMA && !DEC_USE_REG_FC1 ? DEC_PMCGX_BLK : DEC_FC1_K3_BLK))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 1 && defined(DEC_ONLY_K2)
DEC_FC1_FAST(DEC_NAME3(dec_fc1_k, DEC_ONLY_K, _mul1_v3), DEC_ONLY_K2, trellis::BOOK_MUL1, DEC_FC1_WT(DEC_ONLY_K2), (DEC_ONLY_K2 == 8 && !DEC_TMA && !DEC_USE_REG_FC1 ? DEC_PMCGX_BLK : DEC_FC1_K3_BLK))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 2 && defined(DEC_ONLY_K2)
DEC_FC1_FAST(DEC_NAME3(dec_fc1_k, DEC_ONLY_K, _pmcgx_v3), DEC_ONLY_K2, trellis::BOOK_PMCGX, DEC_FC1_WT(DEC_ONLY_K2), (DEC_ONLY_K2 == 8 && !DEC_TMA && !DEC_USE_REG_FC1 ? DEC_PMCGX_BLK : DEC_FC1_K3_BLK))
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 3 && (!defined(DEC_ONLY_K2) || DEC_ONLY_K2 == 3))
DEC_FC1_FAST(dec_fc1_k1p5_pmul1x_f16_v3, 3u, trellis::BOOK_PMUL1X_F16, 768u, DEC_FC1_K3_BLK)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 3 && (!defined(DEC_ONLY_K2) || DEC_ONLY_K2 == 5))
DEC_FC1_FAST(dec_fc1_k2p5_pmul1x_f16_v3, 5u, trellis::BOOK_PMUL1X_F16, 1280u, DEC_FC1_K3_BLK)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 3 && defined(DEC_ONLY_K2) && defined(DEC_ONLY_K)
DEC_FC1_FAST(DEC_NAME3(dec_fc1_k, DEC_ONLY_K, _pmul1x_f16_v3), DEC_ONLY_K2, trellis::BOOK_PMUL1X_F16,
             DEC_FC1_WT(DEC_ONLY_K2), DEC_FC1_K3_BLK)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 3 && (!defined(DEC_ONLY_K2) || DEC_ONLY_K2 == 9))
DEC_FC1_FAST(dec_fc1_k4p5_pmul1x_f16_v3, 9u, trellis::BOOK_PMUL1X_F16, 2304u, DEC_WIDE_BLK)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 4 && defined(DEC_ONLY_K2)
DEC_FC1_FAST(DEC_NAME3(dec_fc1_k, DEC_ONLY_K, _pmul1x_v3), DEC_ONLY_K2, trellis::BOOK_PMUL1X,
             DEC_FC1_WT(DEC_ONLY_K2), (DEC_ONLY_K2 == 8 && !DEC_TMA && !DEC_USE_REG_FC1 ? DEC_PMCGX_BLK : DEC_FC1_K3_BLK))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 5 && defined(DEC_ONLY_K2) && defined(DEC_ONLY_K)
DEC_FC1_FAST(DEC_NAME3(dec_fc1_k, DEC_ONLY_K, _mul1_f16_v3), DEC_ONLY_K2, trellis::BOOK_MUL1_F16,
             DEC_FC1_WT(DEC_ONLY_K2), (DEC_ONLY_K2 >= 10 ? DEC_WIDE_BLK : DEC_FC1_K3_BLK))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 6 && defined(DEC_ONLY_K2)
DEC_FC1_FAST(DEC_NAME3(dec_fc1_, DEC_Q7X_TAG, _q7x_v3), DEC_ONLY_K2, trellis::BOOK_Q7X,
             DEC_Q7X_WT(DEC_ONLY_K2), DEC_FC1_K3_BLK)
#endif
#undef DEC_FC1_FAST

#define DEC_FC1_BWT (DEC_USE_REG_FC1 ? 0u : trellis::runtime_words)
#define DEC_FC1_BOOK(NAME, BLK, B) DEC_FC1_DISPATCH_W(NAME, DEC_FC1_BWT, (DEC_USE_REG_FC1 ? DEC_FC1_K3_BLK : (BLK)), B, B, (DEC_USE_REG_FC1 != 0), (trellis::by_width<dec_fc1_run_w<DEC_FC1_BWT>::at, B>(ds.ek, DEC_FC1_CALL_ARGS)))
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 1 && !defined(DEC_ONLY_K2))
DEC_FC1_BOOK(dec_fc1_mul1_v3, (__CUDA_ARCH__ >= 1200 && DEC_PMUL1X_BLK > 2 ? 2 : DEC_PMUL1X_BLK), trellis::BOOK_MUL1)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 2 && !defined(DEC_ONLY_K2))
DEC_FC1_BOOK(dec_fc1_pmcgx_v3, DEC_PMCGX_BLK, trellis::BOOK_PMCGX)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 3 && !defined(DEC_ONLY_K2))
DEC_FC1_BOOK(dec_fc1_pmul1x_f16_v3, (DEC_USE_TMA ? DEC_FC1_K3_BLK : (__CUDA_ARCH__ >= 1200 && DEC_PMUL1X_BLK > 2 ? 2 : DEC_PMUL1X_BLK)), trellis::BOOK_PMUL1X_F16)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 4 && !defined(DEC_ONLY_K2))
DEC_FC1_BOOK(dec_fc1_pmul1x_v3, (__CUDA_ARCH__ >= 1200 && DEC_PMUL1X_BLK > 2 ? 2 : DEC_PMUL1X_BLK), trellis::BOOK_PMUL1X)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 6 && !defined(DEC_ONLY_K2))
DEC_FC1_DISPATCH(dec_fc1_q7x_v3, (__CUDA_ARCH__ >= 1200 && DEC_PMUL1X_BLK > 2 ? 2 : DEC_PMUL1X_BLK),
                 trellis::BOOK_Q7X, trellis::BOOK_Q7X, true, (trellis::by_q7x<dec_fc1_run_w<trellis::runtime_words>::at>(ds.ek, DEC_FC1_CALL_ARGS)))
#endif
#undef DEC_FC1_BOOK
#undef DEC_FC1_BWT
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 0 && !defined(DEC_ONLY_K2))
DEC_FC1_DISPATCH(dec_fc1_gen_v3, DEC_GEN_BLK, gbook, ubook, true,
                 (book == trellis::BOOK_Q7X ? trellis::by_q7x<dec_fc1_run_w<trellis::runtime_words>::at>(ds.ek, DEC_FC1_CALL_ARGS)
                                            : trellis::by_book<dec_fc1_run_w<trellis::runtime_words>::at>(ds.ek, book, DEC_FC1_CALL_ARGS)))
#endif
#else
DEC_FC1_DISPATCH(dec_fc1_k2_gen_v3, DEC_GEN_BLK, gbook, ubook, true,
                 (book == trellis::BOOK_Q7X ? trellis::by_q7x<dec_fc1_run_w<trellis::runtime_words>::at>(ds.ek, DEC_FC1_CALL_ARGS)
                                            : trellis::by_book<dec_fc1_run_w<trellis::runtime_words>::at, true>(ds.ek, book, DEC_FC1_CALL_ARGS)))
#endif
#undef DEC_FC1_DISPATCH_W
#undef DEC_FC1_DISPATCH
#undef DEC_FC1_KERNEL
#undef DEC_FC1_CALL_ARGS
#endif // FC1

#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 2 || DEC_ONLY_KIND == 3

static __device__ __forceinline__ void dec_down_epilogue_v(
    float v[4], const void* down_sv, const void* signs_out, const void* wts, float* out,
    void* pick_buf, u32* cnt, u32 out_dim, u32 k_top, u32 flags, u32 slot, u32 ob, u32 raw,
    u32 my_rid, u32 j, u32 lane) {
    u32 base = (ob << 7u) + (lane << 2u), dsv_m = (flags >> DEC_DSV_SHIFT) & 3u;
    bool has_sg = (flags & DEC_HAS_SIGNS_OUT) != 0u;
    float sv[4], sg[4];
    dec_load_scale4(down_sv, u64(raw) * out_dim + base, dsv_m, sv);
    if (has_sg) trellis::load_e4_as(signs_out, base, (flags & DEC_SIGNS_OUT_BF16) != 0u, sg);
    if (dsv_m == 2u) {
        trellis::wht128(v, sv[0] * trellis::INV_SQRT128);
    } else {
        trellis::wht128(v, trellis::INV_SQRT128);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sv[i];
    }
    if (has_sg) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sg[i];
    }
    bool grouped = (flags & DEC_GROUPED) != 0u;
    u32 rid = grouped ? __shfl_sync(0xFFFFFFFFu, my_rid, j) : slot;
    if ((flags & DEC_NO_MIX) != 0u) {
        dec_store4(out, u64(rid) * out_dim + base, v, (flags & DEC_OUT_BF16) != 0u);
        return;
    }
    if ((flags & DEC_FIXED_MIX) != 0u) {
        dec_store4(pick_buf, u64(rid) * out_dim + base, v, (flags & DEC_DOWN_Y_BF16) != 0u);
        dec_fixed_mix_arrive(pick_buf, wts, out, cnt, out_dim, k_top, flags, ob, rid, lane);
        return;
    }
    if ((flags & DEC_DOWN_Y_BF16) != 0u) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] = prim::round_bf16(v[i]);
    }
    u32 tok = rid / k_top;
    float wt = ((flags & DEC_W_BF16) != 0u)
                   ? prim::from_bf16(reinterpret_cast<const u16*>(wts)[rid])
                   : reinterpret_cast<const float*>(wts)[rid];
    float r0 = v[0] * wt, r1 = v[1] * wt, r2 = v[2] * wt, r3 = v[3] * wt;
    float* dst = out + u64(tok) * out_dim + base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "f"(r0), "f"(r1), "f"(r2), "f"(r3) : "memory");
#else
    atomicAdd(dst + 0u, r0);
    atomicAdd(dst + 1u, r1);
    atomicAdd(dst + 2u, r2);
    atomicAdd(dst + 3u, r3);
#endif
}

static __device__ __forceinline__ void dec_down_epilogue(
    const float acc[1][4], const void* down_sv, const void* signs_out, const void* wts,
    float* out, void* pick_buf, u32* cnt, u32 out_dim, u32 k_top, u32 flags, u32 slot, u32 ob,
    u32 raw, u32 nr, u32 my_rid, u32 j, u32 lane, float sm_out[8][128]) {
    dec_stage_acc(acc, nr, j, lane, sm_out);
    if (j >= nr) return;
    float v[4];
    trellis::load4(&sm_out[j][lane << 2u], v);
    dec_down_epilogue_v(v, down_sv, signs_out, wts, out, pick_buf, cnt, out_dim, k_top, flags,
                        slot, ob, raw, my_rid, j, lane);
}

template <u32 K2, u32 BOOK, bool DUAL, u32 WT_WORDS>
static __device__ __forceinline__ void dec_down_body(
    const u32* down_btab, const u8* down_w, const u8* mat, const void* down_sv, const void* wts,
    const void* signs_out, float* out, void* pick_buf, u32* cnt, u32 out_dim, u32 ffn, u32 k_top,
    u32 flags, u32 ob0, bool has1, u32 slot, u32 raw, u32 nr, bool keep_l2, u32 my_rid,
    dec_down_smem<WT_WORDS>& sm) {
    constexpr u32 TB = trellis::tile_bytes_b<K2, BOOK>;
    constexpr bool EVICT = DEC_EVICT_CONST;
    (void)keep_l2;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 chunks = ffn >> 7u;
    bool grouped = (flags & DEC_GROUPED) != 0u;
    bool input_side = (trellis::word(down_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 sG = (input_side ? u64(out_dim >> 1u) : 64ull) * u64(TB);
    u64 local0 = input_side ? (u64(ob0) * 64u) : (u64(ob0) * (ffn >> 1u));
    const u8* base0 = mat + local0 * TB;
    bool aln0 = (reinterpret_cast<u64>(base0) & 15ull) == 0ull;
    trellis::word_map wm = trellis::book_map_b<K2, BOOK>(lane);
    u32 bstride = dec_btab_words(grouped);
    bool c_one = (flags & DEC_DOWN_COMPACT_ONE) != 0u;
    bool compact = !grouped || (c_one && nr == 1u);
    u32 n_v4 = compact ? 16u : 128u;
    const u32* bbase = down_btab + u64(slot) * chunks * bstride;

    u32 ob1 = ob0 + 1u;
    u64 local1 = (DUAL && has1) ? (input_side ? (u64(ob1) * 64u) : (u64(ob1) * (ffn >> 1u))) : local0;
    const u8* gb0 = base0;
    const u8* gb1 = mat + local1 * TB;
    float acc0[1][4] = {}, acc1[1][4] = {};
    u32 bbuf = 0u;
    constexpr bool Q7X_DIR = (BOOK == trellis::BOOK_Q7X) && (DEC_Q7X_SMEM == 0);
    constexpr bool REG8 = (DEC_USE_REG8 != 0) && !DUAL && (K2 == 8u) && (BOOK != trellis::BOOK_Q7X);
    constexpr bool REG12 = (DEC_USE_REG12 != 0) && !DUAL && (K2 == 12u) && (BOOK == trellis::BOOK_MUL1_F16);
    constexpr bool Q7X_PAR = (DEC_DOWN_PAR != 0) && !DUAL && (BOOK == trellis::BOOK_Q7X) && (DEC_Q7X_SMEM != 0) && (K2 <= 4u);
    constexpr bool TMA_W = (DEC_USE_TMA != 0) && !Q7X_DIR && !REG8 && !REG12 && !Q7X_PAR;
    (void)TMA_W;
    bool early = (flags & DEC_EARLY_PDL) != 0u;
    if constexpr (Q7X_DIR) {
        (void)aln0;
        const u8* wg0 = trellis::q7x_warp_ptr<K2>(gb0, j, lane);
        const u8* wg1 = trellis::q7x_warp_ptr<K2>(gb1, j, lane);
        u64 pol = trellis::q7x_wpol(dec_keep_l2(keep_l2));
        u32 raw_w[trellis::q7x_reg_count<K2>];
        if (chunks > 0u) trellis::q7x_load_blk<K2>(wg0, lane, pol, raw_w);
        if (early) TESSERA_PDL_WAIT();
        uint4 b4 = (chunks > 0u && tid < n_v4)
            ? reinterpret_cast<const uint4*>(bbase)[tid]
            : make_uint4(0u, 0u, 0u, 0u);
        for (u32 ci = 0u; ci < chunks; ci++) {
            if (tid < n_v4) reinterpret_cast<uint4*>(sm.k.btab[bbuf])[tid] = b4;
            prim::block_sync();
            bool more = (ci + 1u < chunks);
            if (more && tid < n_v4) {
                b4 = reinterpret_cast<const uint4*>(bbase + u64(ci + 1u) * bstride)[tid];
            }
            const u32* xb = sm.k.btab[bbuf] + (lane << 1u);
            if constexpr (DUAL) {
                if (has1) {
                    if (compact) trellis::blk_mma_q7x_direct<K2, 1u, true>(wg1, true, pol, xb, 64u, lane, wm, raw_w, acc0);
                    else trellis::blk_mma_q7x_direct<K2, 1u, false>(wg1, true, pol, xb, 512u, lane, wm, raw_w, acc0);
                    wg1 += sG;
                    if (more) wg0 += sG;
                    if (compact) trellis::blk_mma_q7x_direct<K2, 1u, true>(wg0, more, pol, xb, 64u, lane, wm, raw_w, acc1);
                    else trellis::blk_mma_q7x_direct<K2, 1u, false>(wg0, more, pol, xb, 512u, lane, wm, raw_w, acc1);
                } else {
                    if (more) wg0 += sG;
                    if (compact) trellis::blk_mma_q7x_direct<K2, 1u, true>(wg0, more, pol, xb, 64u, lane, wm, raw_w, acc0);
                    else trellis::blk_mma_q7x_direct<K2, 1u, false>(wg0, more, pol, xb, 512u, lane, wm, raw_w, acc0);
                }
            } else {
                if (more) wg0 += sG;
                if (compact) trellis::blk_mma_q7x_direct<K2, 1u, true>(wg0, more, pol, xb, 64u, lane, wm, raw_w, acc0);
                else trellis::blk_mma_q7x_direct<K2, 1u, false>(wg0, more, pol, xb, 512u, lane, wm, raw_w, acc0);
            }
            bbuf ^= 1u;
        }
    } else if constexpr (Q7X_PAR) {
        constexpr u32 STEP = DEC_WIDE_PAR ? 4u : 2u;
        bool hi = (tid >= 128u), aln_p = aln0 && ((sG & 15ull) == 0ull);
        u32 ltid = tid & 127u, blk_chunks = chunks & ~(STEP - 1u);
        if (blk_chunks > 0u) {
            if (DEC_WIDE_PAR && compact && chunks <= 16u) {
                dec_down_par<K2, BOOK, WT_WORDS, true>(
                    base0, bbase, sG, bstride, blk_chunks, chunks, n_v4, hi, ltid, aln_p, compact,
                    early, j, lane, wm, sm, acc0);
            } else {
                dec_down_par<K2, BOOK, WT_WORDS, false>(
                    base0, bbase, sG, bstride, blk_chunks, chunks, n_v4, hi, ltid, aln_p, compact,
                    early, j, lane, wm, sm, acc0);
            }
        } else if (early) {
            TESSERA_PDL_WAIT();
        }
        u32 nw_tail[trellis::blk_regs_b<K2, BOOK>];
        for (u32 c = blk_chunks; c < chunks; c++) {
            if (blk_chunks > 0u || c > blk_chunks) prim::block_sync();
            trellis::blk_load_b<K2, BOOK, EVICT>(base0 + u64(c) * sG, tid, aln0, nw_tail);
            uint4 b4 = (tid < n_v4)
                ? reinterpret_cast<const uint4*>(bbase + u64(c) * bstride)[tid]
                : make_uint4(0u, 0u, 0u, 0u);
            trellis::blk_store_b<K2, BOOK>(nw_tail, tid, sm.k.wtiles[0]);
            if (tid < n_v4) reinterpret_cast<uint4*>(sm.k.btab[0])[tid] = b4;
            prim::block_sync();
            dec_down_mma<K2, BOOK>(sm.k.wtiles[0], sm.k.btab[0], j, lane, !compact, wm, acc0);
        }
#if DEC_USE_REG8
    } else if constexpr (REG8) {
        (void)aln0; (void)bbuf; (void)n_v4;
        dec_down_reg8<BOOK, WT_WORDS>(
            base0, bbase, sG, bstride, chunks, compact, keep_l2, early, tid, j, lane, sm, acc0);
#endif
#if DEC_USE_REG12
    } else if constexpr (REG12) {
        (void)aln0; (void)bbuf; (void)n_v4;
        dec_down_reg12<BOOK, WT_WORDS>(
            base0, bbase, sG, bstride, chunks, compact, keep_l2, early, tid, j, lane, sm, acc0);
#endif
#if DEC_USE_TMA
    } else if constexpr (TMA_W) {
        (void)aln0; (void)bbuf;
        dec_down_tma<K2, BOOK, DUAL, WT_WORDS>(
            base0, gb1, bbase, sG, bstride, chunks, n_v4, has1, compact, keep_l2, early, tid, j,
            lane, wm, sm, acc0, acc1);
#endif
    } else {
        u32 nw[trellis::blk_regs_b<K2, BOOK>];
        if (chunks > 0u) trellis::blk_load_b<K2, BOOK, EVICT>(base0, tid, aln0, nw);
        if (early) TESSERA_PDL_WAIT();
        uint4 b4 = (chunks > 0u && tid < n_v4)
            ? reinterpret_cast<const uint4*>(bbase)[tid]
            : make_uint4(0u, 0u, 0u, 0u);
        bool aln1 = DUAL && has1 && ((reinterpret_cast<u64>(gb1) & 15ull) == 0ull);
        for (u32 ci = 0u; ci < chunks; ci++) {
            u32 wslot = DUAL ? 0u : bbuf;
            trellis::blk_store_b<K2, BOOK>(nw, tid, sm.k.wtiles[wslot]);
            if (tid < n_v4) reinterpret_cast<uint4*>(sm.k.btab[bbuf])[tid] = b4;
            prim::block_sync();
            if (DUAL && has1) {
                trellis::blk_load_b<K2, BOOK, EVICT>(gb1, tid, aln1, nw);
                gb1 += sG;
            } else if (ci + 1u < chunks) {
                gb0 += sG;
                trellis::blk_load_b<K2, BOOK, EVICT>(gb0, tid, aln0, nw);
            }
            if (ci + 1u < chunks && tid < n_v4) {
                b4 = reinterpret_cast<const uint4*>(bbase + u64(ci + 1u) * bstride)[tid];
            }
            dec_down_mma<K2, BOOK>(sm.k.wtiles[wslot], sm.k.btab[bbuf], j, lane, !compact, wm, acc0);
            if constexpr (DUAL) {
                if (has1) {
                    trellis::blk_store_b<K2, BOOK>(nw, tid, sm.k.wtiles[1]);
                    prim::block_sync();
                    if (ci + 1u < chunks) {
                        gb0 += sG;
                        trellis::blk_load_b<K2, BOOK, EVICT>(gb0, tid, aln0, nw);
                    }
                    dec_down_mma<K2, BOOK>(sm.k.wtiles[1], sm.k.btab[bbuf], j, lane, !compact, wm, acc1);
                } else if (ci + 1u < chunks) {
                    prim::block_sync();
                }
            }
            bbuf ^= 1u;
        }
    }
    trellis::scale_acc<BOOK, 1u>(acc0);
    TESSERA_PDL_GO();
    dec_down_epilogue(acc0, down_sv, signs_out, wts, out, pick_buf, cnt, out_dim, k_top, flags,
                      slot, ob0, raw, nr, my_rid, j, lane, sm.out);
    if constexpr (DUAL) {
        if (has1) {
            trellis::scale_acc<BOOK, 1u>(acc1);
            dec_down_epilogue(acc1, down_sv, signs_out, wts, out, pick_buf, cnt, out_dim, k_top,
                              flags, slot, ob1, raw, nr, my_rid, j, lane, sm.out);
        }
    }
}

template <bool DUAL>
struct dec_down_run {
    template <u32 K2, u32 BOOK>
    struct at {
        static __device__ __noinline__ void run(
            const u32* down_btab, const u8* down_w, const u8* mat, const void* down_sv,
            const void* wts, const void* signs_out, float* out, void* pick_buf, u32* cnt,
            u32 out_dim, u32 ffn, u32 k_top, u32 flags, u32 ob0, bool has1, u32 slot, u32 raw,
            u32 nr, bool keep_l2, u32 my_rid, dec_down_smem<trellis::runtime_words>& sm) {
            dec_down_body<K2, BOOK, DUAL, trellis::runtime_words>(
                down_btab, down_w, mat, down_sv, wts, signs_out, out, pick_buf, cnt, out_dim, ffn,
                k_top, flags, ob0, has1, slot, raw, nr, keep_l2, my_rid, sm);
        }
    };
};

#define DEC_DOWN_ARGS                                                                            \
    const u32* down_btab, const u32* meta, const u8* down_w, const void* down_sv,                \
    const void* wts, const void* signs_out, float* out, void* pick_buf, u32* cnt,                \
    u32 total_rows, u32 out_dim, u32 ffn, u32 count, u32 k_top, u32 first, u32 k2, u32 book,     \
    u32 flags

template <bool DUAL, bool TRACK_L2>
static __device__ __forceinline__ bool dec_down_setup(
    const u32* meta, const u8* down_w, u32 total_rows, u32 out_dim, u32 ffn, u32 count, u32 first,
    u32 k2, u32 book, u32 flags, u32 ob0, u32& slot, dec_slot& ds) {
    slot = blockIdx.y;
    return dec_resolve_slot<TRACK_L2>(down_w, meta, slot, ob0 == 0u, total_rows, out_dim, ffn,
                                      count, first, k2, book, (flags & DEC_GROUPED) != 0u, ds);
}

#define DEC_DOWN_KERNEL(NAME, DUAL, K2ARG, BOOKARG, WW, BLK, TRACK_L2, CALL)                    \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, BLK) void NAME(DEC_DOWN_ARGS) {         \
        (void)k2; (void)book;                                                                    \
        if ((flags & DEC_ZERO_PHASE) != 0u) {                                                    \
            TESSERA_PDL();                                                                       \
            dec_maybe_zero(out, total_rows, k_top, out_dim, flags);                              \
            return;                                                                              \
        }                                                                                        \
        bool early = (flags & DEC_EARLY_PDL) != 0u;                                              \
        if (!early) TESSERA_PDL_WAIT();                                                          \
        u32 n_ob = out_dim >> 7u;                                                                \
        u32 ob0 = (DUAL) ? (blockIdx.x << 1u) : blockIdx.x;                                      \
        bool has1 = (DUAL) && (ob0 + 1u) < n_ob;                                                 \
        if (ob0 >= n_ob) return;                                                                 \
        __shared__ dec_down_smem<WW> sm;                                                         \
        u32 slot; dec_slot ds;                                                                   \
        if (!dec_down_setup<DUAL, (TRACK_L2)>(meta, down_w, total_rows, out_dim, ffn, count,     \
                                              first, K2ARG, BOOKARG, flags, ob0, slot, ds)) {    \
            if (early) TESSERA_PDL();                                                            \
            dec_zero_off<DUAL>(meta, wts, out, pick_buf, cnt, total_rows, out_dim, count,        \
                               k_top, first, flags);                                             \
            return;                                                                              \
        }                                                                                        \
        u32 my_rid = dec_load_my_rid(meta, total_rows, count, (flags & DEC_GROUPED) != 0u,       \
                                     ds.row0, ds.nr, threadIdx.x & 31u);                         \
        CALL;                                                                                    \
    }
#define DEC_DOWN_CALL_ARGS                                                                       \
    down_btab, down_w, ds.mat, down_sv, wts, signs_out, out, pick_buf, cnt, out_dim, ffn, k_top, \
    flags, ob0, has1, slot, ds.raw, ds.nr, ds.keep_l2, my_rid, sm
#define DEC_DOWN_FAST(NAME, K2, BOOK, DUAL, WT_WORDS)                                            \
    DEC_DOWN_KERNEL(NAME, DUAL, K2, BOOK, WT_WORDS,                                              \
                    ((((K2) == 8u && (BOOK) != trellis::BOOK_Q7X && !(DUAL) && DEC_REG8) ||      \
                      ((K2) == 12u && (BOOK) == trellis::BOOK_MUL1_F16 && !(DUAL) && DEC_REG12)) \
                         ? DEC_REG_DOWN_BLK                                                      \
                         : ((K2) >= 10u ? DEC_WIDE_BLK : DEC_K3_BLK)),                           \
                    DEC_AUTO_L2 && ((DEC_USE_TMA != 0) || ((BOOK) == trellis::BOOK_Q7X) ||       \
                                    ((K2) == 8u && !(DUAL) && (DEC_USE_REG8 != 0)) ||            \
                                    ((K2) == 12u && (BOOK) == trellis::BOOK_MUL1_F16 &&          \
                                     !(DUAL) && (DEC_USE_REG12 != 0))),                          \
                    (dec_down_body<K2, BOOK, DUAL, WT_WORDS>(DEC_DOWN_CALL_ARGS)))
#define DEC_DOWN_WRAP(NAME, DUAL, BOOKARG, BLK, TRACK_L2, CALL)                                  \
    DEC_DOWN_KERNEL(NAME, DUAL, k2, BOOKARG, trellis::runtime_words, BLK, TRACK_L2, CALL)
#define DEC_DOWN_BOOK(NAME, BOOK, DUAL, BLK)                                                     \
    DEC_DOWN_WRAP(NAME, DUAL, BOOK, BLK,                                                         \
                  DEC_AUTO_L2 && ((DEC_USE_TMA != 0) || (!(DUAL) && (DEC_USE_REG8 != 0)) ||      \
                                  ((BOOK) == trellis::BOOK_MUL1_F16 && !(DUAL) &&                \
                                   (DEC_USE_REG12 != 0))),                                       \
                  (trellis::by_width<dec_down_run<DUAL>::at, BOOK>(ds.ek, DEC_DOWN_CALL_ARGS)))
#define DEC_DOWN_Q7X(NAME, DUAL, BLK)                                                            \
    DEC_DOWN_WRAP(NAME, DUAL, trellis::BOOK_Q7X, BLK, DEC_AUTO_L2,                               \
                  (trellis::by_q7x<dec_down_run<DUAL>::at>(ds.ek, DEC_DOWN_CALL_ARGS)))
#define DEC_DOWN_GEN(NAME, DUAL)                                                                 \
    DEC_DOWN_WRAP(NAME, DUAL, book, DEC_GEN_BLK, DEC_AUTO_L2,                                    \
                  (book == trellis::BOOK_Q7X                                                     \
                       ? trellis::by_q7x<dec_down_run<DUAL>::at>(ds.ek, DEC_DOWN_CALL_ARGS)      \
                       : trellis::by_book<dec_down_run<DUAL>::at>(ds.ek, book, DEC_DOWN_CALL_ARGS)))
#define DEC_DOWN_K2_GEN(NAME, DUAL)                                                              \
    DEC_DOWN_WRAP(NAME, DUAL, book, DEC_GEN_BLK, DEC_AUTO_L2,                                    \
                  (book == trellis::BOOK_Q7X                                                     \
                       ? trellis::by_q7x<dec_down_run<DUAL>::at>(ds.ek, DEC_DOWN_CALL_ARGS)      \
                       : trellis::by_book<dec_down_run<DUAL>::at, true>(ds.ek, book,             \
                                                                        DEC_DOWN_CALL_ARGS)))

#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 2
#define DEC_DN_S(...) __VA_ARGS__
#else
#define DEC_DN_S(...)
#endif
#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 3
#define DEC_DN_D(...) __VA_ARGS__
#else
#define DEC_DN_D(...)
#endif
#if !defined(DEC_ONLY_K2_GEN)
#define DEC_DN_EMIT(S, K2, B, W) DEC_DN_S(DEC_DOWN_FAST(dec_down_s_##S, K2, B, false, W)) DEC_DN_D(DEC_DOWN_FAST(dec_down_d_##S, K2, B, true, W))
#define DEC_DN_BOOK2(T, B, SBLK, DBLK) DEC_DN_S(DEC_DOWN_BOOK(dec_down_s_##T##_v3, B, false, SBLK)) DEC_DN_D(DEC_DOWN_BOOK(dec_down_d_##T##_v3, B, true, DBLK))
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 0 && defined(DEC_ONLY_K2)
DEC_DN_EMITX(DEC_NAME3(k, DEC_ONLY_K, _mcg_v3), DEC_ONLY_K2, trellis::BOOK_MCG, DEC_WT(DEC_ONLY_K2))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 1 && defined(DEC_ONLY_K2)
DEC_DN_EMITX(DEC_NAME3(k, DEC_ONLY_K, _mul1_v3), DEC_ONLY_K2, trellis::BOOK_MUL1, DEC_WT(DEC_ONLY_K2))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 2 && defined(DEC_ONLY_K2)
DEC_DN_EMITX(DEC_NAME3(k, DEC_ONLY_K, _pmcgx_v3), DEC_ONLY_K2, trellis::BOOK_PMCGX, DEC_WT(DEC_ONLY_K2))
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 3 && (!defined(DEC_ONLY_K2) || DEC_ONLY_K2 == 3))
DEC_DN_EMIT(k1p5_pmul1x_f16_v3, 3u, trellis::BOOK_PMUL1X_F16, 768u)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 3 && (!defined(DEC_ONLY_K2) || DEC_ONLY_K2 == 5))
DEC_DN_EMIT(k2p5_pmul1x_f16_v3, 5u, trellis::BOOK_PMUL1X_F16, 1280u)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 3 && defined(DEC_ONLY_K2) && defined(DEC_ONLY_K)
DEC_DN_EMITX(DEC_NAME3(k, DEC_ONLY_K, _pmul1x_f16_v3), DEC_ONLY_K2, trellis::BOOK_PMUL1X_F16, DEC_WT(DEC_ONLY_K2))
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 3 && (!defined(DEC_ONLY_K2) || DEC_ONLY_K2 == 9))
DEC_DN_EMIT(k4p5_pmul1x_f16_v3, 9u, trellis::BOOK_PMUL1X_F16, 2304u)
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 4 && defined(DEC_ONLY_K2)
DEC_DN_EMITX(DEC_NAME3(k, DEC_ONLY_K, _pmul1x_v3), DEC_ONLY_K2, trellis::BOOK_PMUL1X, DEC_WT(DEC_ONLY_K2))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 5 && defined(DEC_ONLY_K2) && defined(DEC_ONLY_K)
DEC_DN_EMITX(DEC_NAME3(k, DEC_ONLY_K, _mul1_f16_v3), DEC_ONLY_K2, trellis::BOOK_MUL1_F16, DEC_WT(DEC_ONLY_K2))
#endif
#if defined(DEC_ONLY_BOOK) && DEC_ONLY_BOOK == 6 && defined(DEC_ONLY_K2)
DEC_DN_EMITX(DEC_NAME3(DEC_Q7X_TAG, _q7x, _v3), DEC_ONLY_K2, trellis::BOOK_Q7X,
             DEC_Q7X_WT(DEC_ONLY_K2))
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 1 && !defined(DEC_ONLY_K2))
DEC_DN_BOOK2(mul1, trellis::BOOK_MUL1, DEC_PMUL1X_BLK, DEC_PMUL1X_BLK)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 2 && !defined(DEC_ONLY_K2))
DEC_DN_BOOK2(pmcgx, trellis::BOOK_PMCGX, DEC_PMCGX_BLK, DEC_PMCGX_BLK)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 3 && !defined(DEC_ONLY_K2))
DEC_DN_BOOK2(pmul1x_f16, trellis::BOOK_PMUL1X_F16, DEC_K3_BLK, DEC_PMUL1X_BLK)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 4 && !defined(DEC_ONLY_K2))
DEC_DN_BOOK2(pmul1x, trellis::BOOK_PMUL1X, DEC_K3_BLK, DEC_PMUL1X_BLK)
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 6 && !defined(DEC_ONLY_K2))
DEC_DN_S(DEC_DOWN_Q7X(dec_down_s_q7x_v3, false, DEC_K3_BLK)) DEC_DN_D(DEC_DOWN_Q7X(dec_down_d_q7x_v3, true, DEC_PMUL1X_BLK))
#endif
#if !defined(DEC_ONLY_BOOK) || (DEC_ONLY_BOOK == 0 && !defined(DEC_ONLY_K2))
DEC_DN_S(DEC_DOWN_GEN(dec_down_s_gen_v3, false)) DEC_DN_D(DEC_DOWN_GEN(dec_down_d_gen_v3, true))
#endif
#else
// Fused decode down/Mix for half-bit forms.
DEC_DN_S(DEC_DOWN_K2_GEN(dec_down_s_k2_gen_v3, false)) DEC_DN_D(DEC_DOWN_K2_GEN(dec_down_d_k2_gen_v3, true))
#endif

#endif // DOWN

#endif
