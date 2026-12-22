// Shared-KV FP8 listed GQA-256 prep and attend kernels.

#include <tessera/1/core>
#include <tessera/1/mma>
#include "gqa256_fp8.cuh"

#if defined(TESSERA_CUDA)

#ifndef GQA256_SHARE_PREP_MIN_BLOCKS
#define GQA256_SHARE_PREP_MIN_BLOCKS 4
#endif

#ifndef GQA256_FP8_SHARE2_MIN_BLOCKS
#if defined(__CUDA_ARCH__)
#define GQA256_FP8_SHARE2_MIN_BLOCKS (__CUDA_ARCH__ < 1000 ? 3 : 4)
#else
#define GQA256_FP8_SHARE2_MIN_BLOCKS 4
#endif
#endif

#ifndef GQA256_FP8_SHARE4_MIN_BLOCKS
#define GQA256_FP8_SHARE4_MIN_BLOCKS 3
#endif

#if defined(X_BF16) && defined(Y_BF16)
#define GQA256_SHARE_NAME(BASE) bf16xy_##BASE
#elif defined(X_BF16)
#define GQA256_SHARE_NAME(BASE) bf16x_##BASE
#elif defined(Y_BF16)
#define GQA256_SHARE_NAME(BASE) bf16y_##BASE
#else
#define GQA256_SHARE_NAME(BASE) BASE
#endif

namespace {

constexpr u32 GQA_SHARE_THREADS = 256u;
constexpr u32 GQA_PREP_WORDS = 4096u; // 16 KB bitmask window

struct alignas(16) gqa256_share_prep_smem {
    u32 masks[GQA_PREP_WORDS];
    u32 wcnt[2][8];
    u32 slot[4];
    u32 lslot[4];
    u32 from[4];
    u32 to[4];
    u32 n_lslots;
    u32 occ_lo;
    u32 occ_hi;
    u32 max_blk;
};

static_assert(sizeof(gqa256_share_prep_smem) <= 16528u, "prep smem exceeds budget");

struct alignas(16) gqa256_fp8_share2_smem {
    union { u8 v_u8[32][256]; float s[16][4][32]; } sv;
    u8 k_u8[32][256];
    u16 p8[16][16];
    float q_scale[16][4];
    u64 blk_off[8][8];
    u32 row_mask[8][2];
    u32 host_mask[8];
    float m[16], l[16], corr[16];
    u32 slot[2], r_base, h0, nh, kv_head, n_blks, total_tiles;
};

static_assert(sizeof(gqa256_fp8_share2_smem) <= 18432u, "share2 smem exceeds budget");

struct alignas(16) gqa256_fp8_share4_smem {
    union { u8 v_u8[32][256]; float s[2][16][4][32]; } sv;
    u8 k_u8[32][256];
    uint4 q1[4][2][32];
    u16 p8[2][16][16];
    float q_scale[2][16][4];
    u64 blk_off[8][8];
    u32 row_mask[8][4];
    u32 host_mask[8];
    float m[32], l[32], corr[32];
    u32 slot[4], r_base, h0, nh, kv_head, n_blks, total_tiles;
};

static_assert(sizeof(gqa256_fp8_share4_smem) <= 31488u, "share4 smem exceeds budget");

template <u32 R>
static __device__ __forceinline__ u32 share_init_slots(
    const u32* slots, u32 r_base, u32 rows, u32 queries, u32 ragged, u32 out_slot[R],
    u32* out_lslot = nullptr) {
    u32 n_ls = 0u;
#pragma unroll
    for (u32 ri = 0u; ri < R; ri++) {
        u32 r = r_base + ri;
        if (r < rows) {
            u32 sl = (ragged != 0u) ? slots[r] : (r / queries);
            u32 found = n_ls;
            for (u32 j = 0u; j < n_ls; j++) {
                if (out_slot[j] == sl) { found = j; break; }
            }
            if (found == n_ls) out_slot[n_ls++] = sl;
            if (out_lslot != nullptr) out_lslot[ri] = found;
        } else if (out_lslot != nullptr) {
            out_lslot[ri] = 0xFFFFFFFFu;
        }
    }
    return n_ls;
}

template <u32 R>
static __device__ __forceinline__ void share_or_mask(u32* masks, u32 rel, u32 bits) {
    if constexpr (R <= 2u) {
        atomicOr(&masks[rel >> 2u], bits << ((rel & 3u) << 3u));
    } else {
        atomicOr(&masks[rel >> 1u], bits << ((rel & 1u) << 4u));
    }
}

template <u32 R>
static __device__ __forceinline__ void gqa256_share_prep_body(
    const u32* ids, const u32* slots, const u32* positions, u32* out,
    u32 rows, u32 queries, u32 keys, u32 picks, u32 ragged, u32 before, u32 after,
    u32 entries_off, u32 group_cap, gqa256_share_prep_smem& sm) {
    constexpr u32 BLKS_PER_WORD = (R <= 2u) ? 4u : 2u;
    constexpr u32 WIN_BLKS = GQA_PREP_WORDS * BLKS_PER_WORD;
    constexpr u32 WIN_SHIFT = (R <= 2u) ? 14u : 13u;
    u32 group = blockIdx.x;
    u32 n_groups = (rows + R - 1u) / R;
    if (group >= n_groups) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 r_base = group * R;

    if (tid == 0u) {
        u32 past = (keys > queries) ? (keys - queries) : 0u;
        sm.n_lslots = share_init_slots<R>(slots, r_base, rows, queries, ragged, sm.slot, sm.lslot);
#pragma unroll
        for (u32 ri = 0u; ri < R; ri++) {
            u32 r = r_base + ri;
            if (r < rows) {
                u32 pos = (ragged != 0u) ? positions[r] : (past + (r % queries));
                sm.from[ri] = (pos > before) ? (pos - before) : 0u;
                sm.to[ri] = (after < keys && pos < keys - after) ? (pos + after + 1u) : keys;
            } else {
                sm.from[ri] = 0u;
                sm.to[ri] = 0u;
            }
        }
    }
    prim::block_sync();

    uint2* dst_entries = reinterpret_cast<uint2*>(out + entries_off) + u64(group) * u64(group_cap);
    u32 out_cnt = 0u;
    u32 p_vec = picks & ~3u;
    u32 n_ls = sm.n_lslots;

    for (u32 ls = 0u; ls < n_ls; ls++) {
        u32 win_lo = 0xFFFFFFFFu, win_hi = 0u;
#pragma unroll
        for (u32 ri = 0u; ri < R; ri++) {
            if (sm.lslot[ri] == ls && sm.from[ri] < sm.to[ri]) {
                u32 blo = sm.from[ri] >> 2u;
                u32 bhi = ((sm.to[ri] - 1u) >> 2u) + 1u;
                if (blo < win_lo) win_lo = blo;
                if (bhi > win_hi) win_hi = bhi;
            }
        }
        if (win_lo >= win_hi) continue;

        bool multi_win = (win_hi - win_lo) > WIN_BLKS;
        if (multi_win) {
            if (ls > 0u) prim::block_sync();
            if (tid == 0u) {
                sm.occ_lo = 0u;
                sm.occ_hi = 0u;
                sm.max_blk = win_lo;
            }
        }
        u32 win_hi_eff = win_hi;
        u32 slot_tag = ls << 30u;
        for (u32 w0 = win_lo; w0 < win_hi_eff; w0 += WIN_BLKS) {
            bool first_win = (w0 == win_lo);
            if (multi_win && !first_win) {
                u32 win_idx = (w0 - win_lo) >> WIN_SHIFT;
                if (win_idx < 32u && ((sm.occ_lo >> win_idx) & 1u) == 0u) continue;
                if (win_idx >= 32u && win_idx < 64u && ((sm.occ_hi >> (win_idx - 32u)) & 1u) == 0u) continue;
            }
            u32 w_blks = (win_hi_eff - w0 < WIN_BLKS) ? (win_hi_eff - w0) : WIN_BLKS;
            u32 w_words = (w_blks + BLKS_PER_WORD - 1u) / BLKS_PER_WORD;
            for (u32 i = tid; i < w_words; i += GQA_SHARE_THREADS) sm.masks[i] = 0u;
            prim::block_sync();

            u32 t_occ_lo = 0u, t_occ_hi = 0u, t_max_blk = win_lo;
            auto record_occ = [&](u32 b) {
                if (!multi_win || !first_win) return;
                u32 end_b = b + 1u;
                if (end_b > t_max_blk) t_max_blk = end_b;
                u32 win_idx = (b - win_lo) >> WIN_SHIFT;
                if (win_idx < 32u) {
                    t_occ_lo |= (1u << win_idx);
                } else if (win_idx < 64u) {
                    t_occ_hi |= (1u << (win_idx - 32u));
                }
            };

#pragma unroll
            for (u32 ri = 0u; ri < R; ri++) {
                if (sm.lslot[ri] != ls) continue;
                u32 fr = sm.from[ri], t_end = sm.to[ri];
                if (fr >= t_end) continue;
                const u32* rp = ids + u64(r_base + ri) * picks;
                u32 r_shift = ri << 2u;
                for (u32 p = tid << 2u; p < p_vec; p += GQA_SHARE_THREADS << 2u) {
                    u32 c0 = __ldg(rp + p);
                    u32 c1 = __ldg(rp + p + 1u);
                    u32 c2 = __ldg(rp + p + 2u);
                    u32 c3 = __ldg(rp + p + 3u);
                    bool ok0 = (c0 >= fr && c0 < t_end);
                    bool ok1 = (c1 >= fr && c1 < t_end);
                    bool ok2 = (c2 >= fr && c2 < t_end);
                    bool ok3 = (c3 >= fr && c3 < t_end);
                    u32 b0 = c0 >> 2u;
                    if (ok0 && ok1 && ok2 && ok3 &&
                        (c1 >> 2u) == b0 && (c2 >> 2u) == b0 && (c3 >> 2u) == b0) {
                        record_occ(b0);
                        if (b0 >= w0 && b0 < w0 + w_blks) {
                            u32 sub = (1u << (c0 & 3u)) | (1u << (c1 & 3u)) |
                                      (1u << (c2 & 3u)) | (1u << (c3 & 3u));
                            share_or_mask<R>(sm.masks, b0 - w0, sub << r_shift);
                        }
                    } else {
                        auto emit1 = [&](u32 c, bool ok) {
                            if (!ok) return;
                            u32 b = c >> 2u;
                            record_occ(b);
                            if (b >= w0 && b < w0 + w_blks) {
                                share_or_mask<R>(sm.masks, b - w0, 1u << (r_shift | (c & 3u)));
                            }
                        };
                        emit1(c0, ok0);
                        emit1(c1, ok1);
                        emit1(c2, ok2);
                        emit1(c3, ok3);
                    }
                }
                if (tid < (picks & 3u)) {
                    u32 c = __ldg(rp + p_vec + tid);
                    if (c >= fr && c < t_end) {
                        u32 b = c >> 2u;
                        record_occ(b);
                        if (b >= w0 && b < w0 + w_blks) {
                            share_or_mask<R>(sm.masks, b - w0, 1u << (r_shift | (c & 3u)));
                        }
                    }
                }
            }
            if (multi_win && first_win) {
                for (u32 off = 16u; off > 0u; off >>= 1u) {
                    t_occ_lo |= __shfl_down_sync(0xFFFFFFFFu, t_occ_lo, off);
                    t_occ_hi |= __shfl_down_sync(0xFFFFFFFFu, t_occ_hi, off);
                    u32 other_max = __shfl_down_sync(0xFFFFFFFFu, t_max_blk, off);
                    if (other_max > t_max_blk) t_max_blk = other_max;
                }
                if (lane == 0u) {
                    if (t_occ_lo != 0u) atomicOr(&sm.occ_lo, t_occ_lo);
                    if (t_occ_hi != 0u) atomicOr(&sm.occ_hi, t_occ_hi);
                    if (t_max_blk > win_lo) atomicMax(&sm.max_blk, t_max_blk);
                }
            }
            prim::block_sync();

            if (multi_win && first_win) {
                if (sm.max_blk < win_hi_eff) win_hi_eff = sm.max_blk;
                if ((sm.occ_lo & 1u) == 0u) continue;
            }

            u32 buf_idx = 0u;
            for (u32 b = 0u; b < w_blks; b += GQA_SHARE_THREADS) {
                u32 rel = b + tid;
                u32 m = 0u;
                if (rel < w_blks) {
                    if constexpr (R <= 2u) {
                        m = (sm.masks[rel >> 2u] >> ((rel & 3u) << 3u)) & 0xFFu;
                    } else {
                        m = (sm.masks[rel >> 1u] >> ((rel & 1u) << 4u)) & 0xFFFFu;
                    }
                }
                u32 ball = __ballot_sync(0xFFFFFFFFu, m != 0u);
                if (lane == 0u) sm.wcnt[buf_idx][warp] = __popc(ball);
                prim::block_sync();
                u32 w_off = 0u, blk_tot = 0u;
#pragma unroll
                for (u32 w = 0u; w < 8u; w++) {
                    u32 c = sm.wcnt[buf_idx][w];
                    if (w < warp) w_off += c;
                    blk_tot += c;
                }
                if (m != 0u) {
                    u32 dst = out_cnt + w_off + __popc(ball & ((1u << lane) - 1u));
                    dst_entries[dst] = make_uint2(slot_tag | (w0 + rel), m);
                }
                out_cnt += blk_tot;
                buf_idx ^= 1u;
            }
            prim::block_sync();
        }
    }
    if (tid == 0u) out[group] = out_cnt;
}

template <u32 R, typename Smem>
static __device__ __forceinline__ void gqa_share_resolve4(
    const uint2* entries, const u32* pt, u32 kv_heads, u32 ctx, u32 sh,
    u32 tile_base, u32 lane, u32 dst_half, Smem& sm) {
    u32 b_idx = (tile_base << 3u) + lane;
    u32 tile_sub = lane >> 3u, bi = lane & 7u;
    u32 m = 0u;
    bool ih = false;
    u64 off = 0ull;
    if (b_idx < sm.n_blks) {
        uint2 e = __ldg(entries + b_idx);
        u32 raw_blk = e.x;
        m = e.y;
        u32 s_idx = raw_blk >> 30u, blk = raw_blk & 0x3FFFFFFFu;
        off = (kv_row_tier(pt, sm.slot[s_idx], blk << 2u, ctx, sh, ih) * kv_heads + sm.kv_head) * 256ull;
    }
    u32 s = dst_half + tile_sub;
    sm.blk_off[s][bi] = off;
#pragma unroll
    for (u32 ri = 0u; ri < R; ri++) {
        u32 rm = ((m >> (ri << 2u)) & 0xFu) << (bi << 2u);
        rm |= __shfl_xor_sync(0xFFFFFFFFu, rm, 1u);
        rm |= __shfl_xor_sync(0xFFFFFFFFu, rm, 2u);
        rm |= __shfl_xor_sync(0xFFFFFFFFu, rm, 4u);
        if (bi == 0u) sm.row_mask[s][ri] = rm;
    }
    u32 hm = (ih ? 0xFu : 0u) << (bi << 2u);
    hm |= __shfl_xor_sync(0xFFFFFFFFu, hm, 1u);
    hm |= __shfl_xor_sync(0xFFFFFFFFu, hm, 2u);
    hm |= __shfl_xor_sync(0xFFFFFFFFu, hm, 4u);
    if (bi == 0u) sm.host_mask[s] = hm;
}

static __device__ __forceinline__ void gqa_share_cp_k(
    const u8* dev, const u8* host, const u64 blk_off[8], u32 any_mask, u32 hmask,
    u32 tk, u32 bi0, u32 sw_k, u32 lane_off, u8 k_u8[32][256]) {
    if (__builtin_expect(hmask == 0u && any_mask == 0xFFFFFFFFu, 1)) {
        attn_cp_async16(&k_u8[tk][sw_k], dev + blk_off[bi0] + lane_off, 16u);
        attn_cp_async16(&k_u8[tk + 16u][sw_k], dev + blk_off[bi0 + 4u] + lane_off, 16u);
        attn_cp_commit();
        return;
    }
#pragma unroll
    for (u32 it = 0u; it < 2u; it++) {
        u32 rr = tk + (it << 4u), bi = bi0 + (it << 2u);
        if (((any_mask >> rr) & 1u) == 0u) {
            attn_cp_async16(&k_u8[rr][sw_k], dev, 0u);
        } else if (((hmask >> rr) & 1u) != 0u) {
            *reinterpret_cast<uint4*>(&k_u8[rr][sw_k]) =
                *reinterpret_cast<const uint4*>(host + blk_off[bi] + lane_off);
        } else {
            attn_cp_async16(&k_u8[rr][sw_k], dev + blk_off[bi] + lane_off, 16u);
        }
    }
    attn_cp_commit();
}

static __device__ __forceinline__ void gqa_share_load_u4(
    const u8* dev, const u8* host, const u64 blk_off[8], u32 any_mask, u32 hmask,
    u32 tk, u32 bi0, u32 lane_off, uint4 out[2]) {
    if (__builtin_expect(hmask == 0u && any_mask == 0xFFFFFFFFu, 1)) {
        out[0] = __ldg(reinterpret_cast<const uint4*>(dev + blk_off[bi0] + lane_off));
        out[1] = __ldg(reinterpret_cast<const uint4*>(dev + blk_off[bi0 + 4u] + lane_off));
        return;
    }
#pragma unroll
    for (u32 it = 0u; it < 2u; it++) {
        u32 rr = tk + (it << 4u), bi = bi0 + (it << 2u);
        if (((any_mask >> rr) & 1u) != 0u) {
            bool is_host = ((hmask >> rr) & 1u) != 0u;
            const u8* p = (is_host ? host : dev) + blk_off[bi] + lane_off;
            out[it] = is_host ? *reinterpret_cast<const uint4*>(p)
                              : __ldg(reinterpret_cast<const uint4*>(p));
        } else {
            out[it] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

static __device__ __forceinline__ void gqa_share_stage_v(
    u8 v_u8[32][256], const uint4 vr[2], u32 tk, u32 l16) {
    u32 sw = (l16 ^ tk) << 4u;
    *reinterpret_cast<uint4*>(&v_u8[tk << 1u][sw]) = vr[0];
    *reinterpret_cast<uint4*>(&v_u8[(tk << 1u) | 1u][sw]) = vr[1];
}

static __device__ __forceinline__ void gqa_share_load_v_frags(
    const u8 v_u8[32][256], u32 warp, u32 lane, u32 bv[4][2]) {
    u32 r0[4], r1[4], l15 = lane & 15u, vr_row = (l15 << 1u) | (lane >> 4u);
    attn_ldm_x4_t(r0, &v_u8[vr_row][((warp << 1u) ^ l15) << 4u]);
    attn_ldm_x4_t(r1, &v_u8[vr_row][(((warp << 1u) | 1u) ^ l15) << 4u]);
    bv[0][0] = __byte_perm(r0[0], r0[1], 0x6420u);
    bv[0][1] = __byte_perm(r0[2], r0[3], 0x6420u);
    bv[1][0] = __byte_perm(r0[0], r0[1], 0x7531u);
    bv[1][1] = __byte_perm(r0[2], r0[3], 0x7531u);
    bv[2][0] = __byte_perm(r1[0], r1[1], 0x6420u);
    bv[2][1] = __byte_perm(r1[2], r1[3], 0x6420u);
    bv[3][0] = __byte_perm(r1[0], r1[1], 0x7531u);
    bv[3][1] = __byte_perm(r1[2], r1[3], 0x7531u);
}

static __device__ __forceinline__ void gqa_share_pv_half(
    float acc_e[4], float acc_o[4], const u32 ap[4], const u32 r[4]) {
    u32 be[2] = {__byte_perm(r[0], r[1], 0x6420u), __byte_perm(r[2], r[3], 0x6420u)};
    gqa_mma_fp8(acc_e, ap, be);
    u32 bo[2] = {__byte_perm(r[0], r[1], 0x7531u), __byte_perm(r[2], r[3], 0x7531u)};
    gqa_mma_fp8(acc_o, ap, bo);
}

static __device__ __forceinline__ void gqa_share_load_ap(
    const u16 p8[16][16], u32 g, u32 t, u32 ap[4]) {
    ap[0] = u32(p8[g][t]) | (u32(p8[g][4u + t]) << 16u);
    ap[1] = u32(p8[g + 8u][t]) | (u32(p8[g + 8u][4u + t]) << 16u);
    ap[2] = u32(p8[g][8u + t]) | (u32(p8[g][12u + t]) << 16u);
    ap[3] = u32(p8[g + 8u][8u + t]) | (u32(p8[g + 8u][12u + t]) << 16u);
}

static __device__ __forceinline__ void gqa_share_pv_mma(
    float acc[4][4], const u16 p8[16][16], const u32 bv[4][2], u32 g, u32 t) {
    u32 ap[4];
    gqa_share_load_ap(p8, g, t, ap);
#pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++) gqa_mma_fp8(acc[nt], ap, bv[nt]);
}

template <bool FULL>
static __device__ __forceinline__ void gqa_share_softmax_row(
    float sum0, float sum1, u32 vmask, u32 row_m, u32 l16,
    u16 (*p8)[16], float* sm_m, float* sm_l, float* sm_corr) {
    float x0 = sum0, x1 = sum1;
    bool ok0 = true, ok1 = true;
    if constexpr (!FULL) {
        u32 k2 = l16 << 1u;
        ok0 = ((vmask >> k2) & 1u) != 0u;
        ok1 = ((vmask >> (k2 + 1u)) & 1u) != 0u;
        float neg_inf = attn_neg_inf();
        if (!ok0) x0 = neg_inf;
        if (!ok1) x1 = neg_inf;
    }
    float tmax = gqa_fmax(x0, x1);
#pragma unroll
    for (u32 o1 = 1u; o1 <= 8u; o1 <<= 1u) {
        tmax = gqa_fmax(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, o1));
    }
    float om = sm_m[row_m], nm = gqa_fmax(om, tmax), nm_e = nm - 8.0f;
    float p0 = (FULL || ok0) ? gqa_exp2(x0 - nm_e) : 0.0f;
    float p1 = (FULL || ok1) ? gqa_exp2(x1 - nm_e) : 0.0f;
    p8[row_m][l16] = gqa_e4m3x2(p0, p1);
    float ps = (p0 + p1) * (1.0f / 256.0f);
#pragma unroll
    for (u32 o1 = 1u; o1 <= 8u; o1 <<= 1u) {
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, o1);
    }
    if (l16 == 0u) {
        float ol = sm_l[row_m], alpha = (ol != 0.0f) ? gqa_exp2(om - nm) : 0.0f;
        sm_m[row_m] = nm;
        sm_l[row_m] = ol * alpha + ps;
        sm_corr[row_m] = alpha;
    }
}

template <bool UNROLL_KS = true, typename LoadQ>
static __device__ __forceinline__ void gqa_share_qk_tile_with(
    const u8 k_u8[32][256], LoadQ load_q, float s_out[16][4][32],
    u32 wg, u32 wl, u32 lane, u32 g, u32 t) {
    u32 s_xor_w = (g & 3u) << 2u;
    float s0[2][4] = {};
    u32 kr = (wg << 4u) + ((lane >> 4u) << 3u) + (lane & 7u);
    u32 ksw = kr & 7u, kbit = (lane >> 3u) & 1u;
    auto body = [&](u32 ks) {
        u32 col16 = (wl << 2u) + (ks << 1u) + kbit, kb[4], qa[4];
        load_q(ks, qa);
        attn_ldm_x4(kb, &k_u8[kr][(col16 ^ ksw) << 4u]);
        gqa_mma_fp8(s0[0], qa, kb);
        gqa_mma_fp8(s0[1], qa, kb + 2u);
    };
    if constexpr (UNROLL_KS) {
#pragma unroll
        for (u32 ks = 0u; ks < 2u; ks++) body(ks);
    } else {
#pragma unroll 1
        for (u32 ks = 0u; ks < 2u; ks++) body(ks);
    }
#pragma unroll
    for (u32 kt = 0u; kt < 2u; kt++) {
        u32 sc2 = ((wg << 3u) + (kt << 2u) + t) ^ s_xor_w;
        *reinterpret_cast<float2*>(&s_out[g][wl][sc2 << 1u]) = make_float2(s0[kt][0], s0[kt][1]);
        *reinterpret_cast<float2*>(&s_out[g + 8u][wl][sc2 << 1u]) = make_float2(s0[kt][2], s0[kt][3]);
    }
}

static __device__ __forceinline__ void gqa_share_qk_tile(
    const u8 k_u8[32][256], const u32 qf[2][4], float s_out[16][4][32],
    u32 wg, u32 wl, u32 lane, u32 g, u32 t) {
    gqa_share_qk_tile_with(
        k_u8,
        [&](u32 ks, u32 qa[4]) {
            qa[0] = qf[ks][0];
            qa[1] = qf[ks][1];
            qa[2] = qf[ks][2];
            qa[3] = qf[ks][3];
        },
        s_out, wg, wl, lane, g, t);
}

static __device__ __forceinline__ void gqa_share_reduce_softmax(
    const float s_in[16][4][32], const float q_scale[16][4],
    u32 rm0, u32 rm1, u32 tk, u32 l16,
    u16 p8[16][16], float* sm_m, float* sm_l, float* sm_corr) {
    u32 s_rd2 = (l16 ^ ((tk & 3u) << 2u)) << 1u;
    float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
    for (u32 w = 0u; w < 4u; w++) {
        float2 sv = *reinterpret_cast<const float2*>(&s_in[tk][w][s_rd2]);
        float qs = q_scale[tk][w];
        sum0 = fmaf(sv.x, qs, sum0);
        sum1 = fmaf(sv.y, qs, sum1);
    }
    u32 vmask_tk = (tk < 8u) ? rm0 : rm1;
    if (__builtin_expect(vmask_tk == 0xFFFFFFFFu, 1)) {
        gqa_share_softmax_row<true>(sum0, sum1, vmask_tk, tk, l16, p8, sm_m, sm_l, sm_corr);
    } else {
        gqa_share_softmax_row<false>(sum0, sum1, vmask_tk, tk, l16, p8, sm_m, sm_l, sm_corr);
    }
}

static __device__ __forceinline__ void gqa_share_store_out_pair(
    mma::y_t* out, const float acc[4][4], const float* sm_l, u32 rb_pair, u32 rows,
    u32 heads, u32 h0, u32 nh, u32 warp, u32 g, u32 t) {
    constexpr float P_INV = 1.0f / 256.0f;
    if (g >= nh) return;
#pragma unroll
    for (u32 ri = 0u; ri < 2u; ri++) {
        u32 out_row = rb_pair + ri;
        if (out_row >= rows) continue;
        u32 m_idx = g + (ri << 3u);
        float sc = ((sm_l[m_idx] > 0.0f) ? (1.0f / sm_l[m_idx]) : 0.0f) * P_INV;
        mma::y_t* pg = out + u64(out_row * heads + h0 + g) * 256ull;
#pragma unroll
        for (u32 p = 0u; p < 2u; p++) {
            u32 d = (warp << 5u) + (p << 4u) + (t << 2u);
            mma::store_y2(pg + d, acc[p << 1u][ri << 1u] * sc, acc[(p << 1u) + 1u][ri << 1u] * sc);
            mma::store_y2(pg + d + 2u, acc[p << 1u][(ri << 1u) + 1u] * sc, acc[(p << 1u) + 1u][(ri << 1u) + 1u] * sc);
        }
    }
}

template <u32 R, typename Smem>
static __device__ __forceinline__ bool gqa_share_init_group(
    const u32* prep_buf, const u32* slots, mma::y_t* out, u32 rows, u32 queries,
    u32 heads, u32 kv_heads, u32 ragged, u32 tid, Smem& sm) {
    u32 gqa = heads / kv_heads, per_kv = (gqa + 7u) >> 3u, kg_groups = kv_heads * per_kv;
    u32 n_groups = (rows + R - 1u) / R;
    u32 gb = blockIdx.y / kg_groups, kg = blockIdx.y % kg_groups;
    if (gb >= n_groups) return false;
    u32 group = (n_groups - 1u) - gb;
    u32 r_base = group * R;
    u32 kv_head = kg / per_kv, h_sub = (kg % per_kv) << 3u;
    u32 h0 = kv_head * gqa + h_sub;
    u32 nh = (gqa - h_sub < 8u) ? (gqa - h_sub) : 8u;
    u32 n_blks = prep_buf[group];
    if (n_blks == 0u) {
#pragma unroll
        for (u32 ri = 0u; ri < R; ri++) {
            u32 r = r_base + ri;
            if (r < rows) {
                mma::y_t* base = out + u64(r * heads + h0) * 256ull;
                for (u32 q4 = tid; q4 < nh * 64u; q4 += GQA_SHARE_THREADS) {
                    mma::store_y4(base + (q4 << 2u), make_float4(0.f, 0.f, 0.f, 0.f));
                }
            }
        }
        return false;
    }
    if (tid == 0u) {
        share_init_slots<R>(slots, r_base, rows, queries, ragged, sm.slot);
        sm.r_base = r_base; sm.h0 = h0; sm.nh = nh; sm.kv_head = kv_head;
        sm.n_blks = n_blks; sm.total_tiles = (n_blks + 7u) >> 3u;
    }
    if (tid < (R << 3u)) {
        sm.m[tid] = attn_neg_inf();
        sm.l[tid] = 0.0f;
        sm.corr[tid] = 0.0f;
    }
    prim::block_sync();
    return true;
}

static __device__ __forceinline__ void gqa_share_load_q_pair(
    const mma::x_t* q, u32 rb_pair, u32 rows, u32 heads, u32 h0, u32 nh,
    float sc_h, u32 wg, u32 wl, u32 g, u32 t, float q_scale[16][4], u32 qf[2][4]) {
    u32 q_col = (wl << 6u) + (t << 2u);
    bool v0 = (g < nh) && (rb_pair < rows);
    bool v1 = (g < nh) && (rb_pair + 1u < rows);
    const mma::x_t* qp0 = v0 ? (q + u64(rb_pair * heads + h0 + g) * 256ull + q_col) : nullptr;
    const mma::x_t* qp1 = v1 ? (q + u64((rb_pair + 1u) * heads + h0 + g) * 256ull + q_col) : nullptr;
    gqa_load_q_fp8(qp0, qp1, v0, v1, sc_h, wg, wl, g, t, q_scale, qf);
}

template <u32 R, typename Smem>
static __device__ __forceinline__ u32 gqa_share_any_mask(const Smem& sm, u32 slot_idx) {
    u32 m = sm.row_mask[slot_idx][0] | sm.row_mask[slot_idx][1];
    if constexpr (R == 4u) {
        m |= sm.row_mask[slot_idx][2] | sm.row_mask[slot_idx][3];
    }
    return m;
}

template <u32 R>
static __device__ __forceinline__ const uint2* gqa_share_entries(
    const u32* prep_buf, u32 entries_off, u32 r_base, u32 group_cap) {
    constexpr u32 SHIFT = (R == 4u) ? 2u : 1u;
    return reinterpret_cast<const uint2*>(prep_buf + entries_off) +
           u64(r_base >> SHIFT) * u64(group_cap);
}

template <u32 R, typename Smem>
static __device__ __forceinline__ void gqa256_fp8_share_body(
    const mma::x_t* q, const u8* k_ptr, const u8* v_ptr, const u32* prep_buf,
    const u32* slots, mma::y_t* out, float scale, u32 rows, u32 queries,
    u32 context, u32 heads, u32 kv_heads, u32 ragged, u32 entries_off, u32 group_cap,
    const u32* page_table, u32 page_shift, const u8* k_host, const u8* v_host,
    Smem& sm) {
    constexpr float LOG2E = 1.4426950408889634f;
    float sc_h = scale * LOG2E;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, wg = warp >> 2u, wl = warp & 3u;
    if (!gqa_share_init_group<R>(
            prep_buf, slots, out, rows, queries, heads, kv_heads, ragged, tid, sm)) {
        return;
    }

    // Load and E4M3-quantize Q for all rows in the group.
    u32 qf0[2][4];
    if constexpr (R == 2u) {
        gqa_share_load_q_pair(q, sm.r_base, rows, heads, sm.h0, sm.nh, sc_h, wg, wl, g, t, sm.q_scale, qf0);
    } else {
        {
            u32 qf1[2][4];
            gqa_share_load_q_pair(q, sm.r_base + 2u, rows, heads, sm.h0, sm.nh, sc_h, wg, wl, g, t, sm.q_scale[1], qf1);
            if (wg == 0u) {
                sm.q1[wl][0][lane] = make_uint4(qf1[0][0], qf1[0][1], qf1[0][2], qf1[0][3]);
                sm.q1[wl][1][lane] = make_uint4(qf1[1][0], qf1[1][1], qf1[1][2], qf1[1][3]);
            }
        }
        // Keep qf1 and qf0 disjoint to avoid spills.
        asm volatile("" ::: "memory");
        gqa_share_load_q_pair(q, sm.r_base, rows, heads, sm.h0, sm.nh, sc_h, wg, wl, g, t, sm.q_scale[0], qf0);
    }
    prim::block_sync();

    if (warp < 2u) {
        const uint2* entries = gqa_share_entries<R>(prep_buf, entries_off, sm.r_base, group_cap);
        gqa_share_resolve4<R>(entries, page_table, kv_heads, context, page_shift, warp << 2u, lane, warp << 2u, sm);
    }
    prim::block_sync();

    u32 t_cur = 0u, resolved_end = (sm.total_tiles < 8u) ? sm.total_tiles : 8u;
    float acc[R >> 1u][4][4] = {};
    u32 tk = tid >> 4u, l16 = tid & 15u;
    u32 bi0 = tk >> 2u;
    u32 sw_k = (l16 ^ (tk & 7u)) << 4u;
    u32 lane_off = ((tk & 3u) * kv_heads << 8u) + (l16 << 4u);
    uint4 vr[2];
    {
        u32 any_m = gqa_share_any_mask<R>(sm, 0u);
        u32 hm = sm.host_mask[0];
        gqa_share_cp_k(k_ptr, k_host, sm.blk_off[0], any_m, hm, tk, bi0, sw_k, lane_off, sm.k_u8);
        gqa_share_load_u4(v_ptr, v_host, sm.blk_off[0], any_m, hm, tk, bi0, lane_off, vr);
        attn_cp_wait0();
    }
    prim::block_sync();

    while (true) {
        // Stage 1: shared-K FP8 QK MMA and background resolve.
        if constexpr (R == 2u) {
            gqa_share_qk_tile(sm.k_u8, qf0, sm.sv.s, wg, wl, lane, g, t);
        } else {
            gqa_share_qk_tile(sm.k_u8, qf0, sm.sv.s[0], wg, wl, lane, g, t);
            // Serialize R=4 QK halves to keep registers disjoint.
            asm volatile("" ::: "memory");
            gqa_share_qk_tile_with<false>(
                sm.k_u8,
                [&](u32 ks, u32 qa[4]) {
                    uint4 q1v = sm.q1[wl][ks][lane];
                    qa[0] = q1v.x;
                    qa[1] = q1v.y;
                    qa[2] = q1v.z;
                    qa[3] = q1v.w;
                },
                sm.sv.s[1], wg, wl, lane, g, t);
        }
        if (t_cur + 4u >= resolved_end && resolved_end < sm.total_tiles) {
            if (warp == 0u) {
                const uint2* entries = gqa_share_entries<R>(prep_buf, entries_off, sm.r_base, group_cap);
                gqa_share_resolve4<R>(
                    entries, page_table, kv_heads, context, page_shift,
                    resolved_end, lane, resolved_end & 7u, sm);
            }
            resolved_end += 4u;
        }
        prim::block_sync();

        u32 t_nxt = t_cur + 1u;
        u32 sc = t_cur & 7u;

        // Stage 2: cp.async K[nxt], per-row masked softmax, and stage V[cur].
        if (t_nxt < sm.total_tiles) {
            u32 sn = t_nxt & 7u;
            u32 any_nxt = gqa_share_any_mask<R>(sm, sn);
            gqa_share_cp_k(k_ptr, k_host, sm.blk_off[sn], any_nxt, sm.host_mask[sn], tk, bi0, sw_k, lane_off, sm.k_u8);
        }
        if constexpr (R == 2u) {
            gqa_share_reduce_softmax(
                sm.sv.s, sm.q_scale, sm.row_mask[sc][0], sm.row_mask[sc][1],
                tk, l16, sm.p8, sm.m, sm.l, sm.corr);
        } else {
            gqa_share_reduce_softmax(
                sm.sv.s[0], sm.q_scale[0], sm.row_mask[sc][0], sm.row_mask[sc][1],
                tk, l16, sm.p8[0], sm.m, sm.l, sm.corr);
            // Serialize R=4 softmax halves to avoid register spills.
            asm volatile("" ::: "memory");
            gqa_share_reduce_softmax(
                sm.sv.s[1], sm.q_scale[1], sm.row_mask[sc][2], sm.row_mask[sc][3],
                tk, l16, sm.p8[1], sm.m + 16u, sm.l + 16u, sm.corr + 16u);
        }
        __syncwarp();
        // Keep sm.sv.v_u8 writes after sm.sv.s union reads.
        asm volatile("" ::: "memory");
        gqa_share_stage_v(sm.sv.v_u8, vr, tk, l16);
        prim::block_sync();

        // Stage 3: prefetch V[nxt] and shared-V FP8 PV MMA.
        if (t_nxt < sm.total_tiles) {
            u32 sn = t_nxt & 7u;
            u32 any_nxt = gqa_share_any_mask<R>(sm, sn);
            gqa_share_load_u4(v_ptr, v_host, sm.blk_off[sn], any_nxt, sm.host_mask[sn], tk, bi0, lane_off, vr);
        }
        if constexpr (R == 2u) {
            mla_rescale<4u>(acc[0], sm.corr, g);
            u32 bv[4][2];
            gqa_share_load_v_frags(sm.sv.v_u8, warp, lane, bv);
            gqa_share_pv_mma(acc[0], sm.p8, bv, g, t);
        } else {
            mla_rescale<4u>(acc[0], sm.corr, g);
            mla_rescale<4u>(acc[1], sm.corr + 16u, g);
            u32 r[4], ap[4], l15 = lane & 15u, vr_row = (l15 << 1u) | (lane >> 4u);
            attn_ldm_x4_t(r, &sm.sv.v_u8[vr_row][((warp << 1u) ^ l15) << 4u]);
            gqa_share_load_ap(sm.p8[0], g, t, ap);
            gqa_share_pv_half(acc[0][0], acc[0][1], ap, r);
            gqa_share_load_ap(sm.p8[1], g, t, ap);
            gqa_share_pv_half(acc[1][0], acc[1][1], ap, r);
            attn_ldm_x4_t(r, &sm.sv.v_u8[vr_row][(((warp << 1u) | 1u) ^ l15) << 4u]);
            gqa_share_pv_half(acc[1][2], acc[1][3], ap, r);
            gqa_share_load_ap(sm.p8[0], g, t, ap);
            gqa_share_pv_half(acc[0][2], acc[0][3], ap, r);
        }
        if (t_nxt >= sm.total_tiles) break;
        attn_cp_wait0();
        prim::block_sync();
        t_cur = t_nxt;
    }

    gqa_share_store_out_pair(out, acc[0], sm.l, sm.r_base, rows, heads, sm.h0, sm.nh, warp, g, t);
    if constexpr (R == 4u) {
        gqa_share_store_out_pair(out, acc[1], sm.l + 16u, sm.r_base + 2u, rows, heads, sm.h0, sm.nh, warp, g, t);
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(GQA_SHARE_THREADS, GQA256_SHARE_PREP_MIN_BLOCKS) void
tessera_gqa256_share2_prep(
    const u32* ids, const u32* slots, const u32* positions, u32* out,
    u32 rows, u32 queries, u32 keys, u32 picks, u32 ragged, u32 before, u32 after,
    u32 entries_off, u32 group_cap) {
    __shared__ gqa256_share_prep_smem sm;
    gqa256_share_prep_body<2u>(
        ids, slots, positions, out, rows, queries, keys, picks, ragged, before, after,
        entries_off, group_cap, sm);
}

extern "C" __global__ __launch_bounds__(GQA_SHARE_THREADS, GQA256_SHARE_PREP_MIN_BLOCKS) void
tessera_gqa256_share4_prep(
    const u32* ids, const u32* slots, const u32* positions, u32* out,
    u32 rows, u32 queries, u32 keys, u32 picks, u32 ragged, u32 before, u32 after,
    u32 entries_off, u32 group_cap) {
    __shared__ gqa256_share_prep_smem sm;
    gqa256_share_prep_body<4u>(
        ids, slots, positions, out, rows, queries, keys, picks, ragged, before, after,
        entries_off, group_cap, sm);
}

extern "C" __global__ __launch_bounds__(GQA_SHARE_THREADS, GQA256_FP8_SHARE2_MIN_BLOCKS) void
GQA256_SHARE_NAME(tessera_gqa256_attend_fp8_share2)(
    const mma::x_t* q, const u8* k, const u8* v, const u32* prep_buf, const u32* slots,
    mma::y_t* out, float scale, u32 rows, u32 queries, u32 context, u32 heads,
    u32 kv_heads, u32 ragged, u32 entries_off, u32 group_cap, const u32* page_table,
    u32 page_shift, const u8* k_host, const u8* v_host) {
    __shared__ gqa256_fp8_share2_smem sm;
    gqa256_fp8_share_body<2u>(
        q, k, v, prep_buf, slots, out, scale, rows, queries, context, heads, kv_heads,
        ragged, entries_off, group_cap, page_table, page_shift, k_host, v_host, sm);
}

extern "C" __global__ __launch_bounds__(GQA_SHARE_THREADS, GQA256_FP8_SHARE4_MIN_BLOCKS) void
GQA256_SHARE_NAME(tessera_gqa256_attend_fp8_share4)(
    const mma::x_t* q, const u8* k, const u8* v, const u32* prep_buf, const u32* slots,
    mma::y_t* out, float scale, u32 rows, u32 queries, u32 context, u32 heads,
    u32 kv_heads, u32 ragged, u32 entries_off, u32 group_cap, const u32* page_table,
    u32 page_shift, const u8* k_host, const u8* v_host) {
    __shared__ gqa256_fp8_share4_smem sm;
    gqa256_fp8_share_body<4u>(
        q, k, v, prep_buf, slots, out, scale, rows, queries, context, heads, kv_heads,
        ragged, entries_off, group_cap, page_table, page_shift, k_host, v_host, sm);
}

#endif
