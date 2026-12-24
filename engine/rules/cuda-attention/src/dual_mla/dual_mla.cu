// Blackwell Tensor-Core DualAttend (dim=576, out=512, no_sinks, fp8/int4/bf16 KV).
#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"
#include "mla_i4.cuh"

#if defined(TESSERA_CUDA)

#ifndef DUAL_FP8_DB
#define DUAL_FP8_DB 1
#endif
#ifndef DUAL_MIN_BLOCKS
#define DUAL_MIN_BLOCKS 2
#define DUAL_FP8_MIN_BLOCKS (DUAL_FP8_DB ? 2 : 3)
#else
#define DUAL_FP8_MIN_BLOCKS DUAL_MIN_BLOCKS
#endif

struct dual_mla_args {
    const mma::x_t* q;
    const void* swa;
    const void* comp;
    const void* comp_host;
    const u32* ids;
    const u32* slots;
    const u32* positions;
    mma::y_t* part;
    float scale;
    u32 rows, seqs, keys, heads, window, id_stride, topk, splits;
    u32 swa_mode, swa_stride, swa_sh;
    const u32* swa_pt;
    u32 comp_ctx, comp_sh;
    const u32* comp_pt;
    const mma::x_t* q_rope;
    u32 q_nope_rs, q_nope_hs, q_rope_rs, q_rope_hs, q_rope_off;
};

struct dual_window {
    u32 row, h0, slot, lo, n_swa, klen, p_begin, p_end;
};

static __device__ __forceinline__ mla_args dual_as_mla(const dual_mla_args& a) {
    return mla_args{
        a.q, a.comp, a.comp_host, a.ids, a.slots, a.positions, nullptr, a.part, a.scale,
        a.rows, a.keys, a.comp_ctx, a.heads, a.topk, 1u, 0u, 0u, a.splits, a.comp_pt, a.comp_sh,
        0u, nullptr, 0u, 0u, a.q_rope, a.q_nope_rs, a.q_nope_hs, a.q_rope_rs, a.q_rope_hs,
        a.q_rope_off};
}

template <typename SM>
static __device__ __forceinline__ dual_window dual_window_for(const dual_mla_args& a, SM& sm) {
    u32 tid = threadIdx.x, split = blockIdx.x, hgroups = (a.heads + 15u) >> 4u;
    u32 row = a.rows - 1u - blockIdx.y / hgroups;
    u32 h0 = (blockIdx.y % hgroups) << 4u, slot = a.slots[row], pos = a.positions[row];
    u32 lo = (pos + 1u > a.window) ? (pos + 1u - a.window) : 0u;
    u32 n_swa = pos + 1u - lo, klen = pos + 1u;
    if (tid == 0u) {
        u32 stop = a.topk;
        if (a.topk > 0u && a.ids[u64(row) * a.id_stride + a.topk - 1u] >= a.keys) {
            u32 lo_i = 0u, hi_i = a.topk;
            for (u32 s = 0u; s < 16u; s++) {
                u32 mid = (lo_i + hi_i) >> 1u;
                if (mid < hi_i) {
                    if (a.ids[u64(row) * a.id_stride + mid] < a.keys) lo_i = mid + 1u;
                    else hi_i = mid;
                }
            }
            stop = lo_i;
        }
        sm.stop = n_swa + stop;
    }
    if (tid < 16u) {
        sm.m[tid] = attn_neg_inf();
        sm.l[tid] = 0.0f;
    }
    prim::block_sync();
    u32 total = sm.stop;
    u32 per = ((((total + 31u) >> 5u) + a.splits - 1u) / a.splits) << 5u;
    u32 p_begin = split * per, p_end = p_begin + per;
    if (p_begin > total) p_begin = total;
    if (p_end > total) p_end = total;
    return {row, h0, slot, lo, n_swa, klen, p_begin, p_end};
}

static __device__ __forceinline__ const u8* dual_resolve_ptr(
    const dual_mla_args& a, const dual_window& w, u32 idx, u64 row_bytes,
    bool& valid, bool& is_host) {
    if (idx >= w.p_end) {
        valid = false; is_host = false;
        return static_cast<const u8*>(a.swa);
    }
    if (idx < w.n_swa) {
        u32 t = w.lo + idx;
        valid = true; is_host = false;
        if (a.swa_mode == 0u)
            return static_cast<const u8*>(a.swa) + (u64(w.slot) * a.swa_stride + (t % a.swa_stride)) * row_bytes;
        if (a.swa_mode == 1u)
            return static_cast<const u8*>(a.swa) + (u64(t) * a.seqs + w.slot) * row_bytes;
        return kv_row_ptr(a.swa, nullptr, nullptr, a.swa_pt, w.slot, t, a.swa_stride, a.swa_sh, row_bytes, is_host);
    }
    u32 j = __ldg(a.ids + u64(w.row) * a.id_stride + (idx - w.n_swa));
    if (j >= w.klen) {
        valid = false; is_host = false;
        return static_cast<const u8*>(a.comp);
    }
    valid = true;
    return kv_row_ptr(a.comp, a.comp_host, nullptr, a.comp_pt, w.slot, j, a.comp_ctx, a.comp_sh, row_bytes, is_host);
}

struct alignas(16) dual_mla_smem {
    u16 kv[2][16][576];
    float red[4][16][32];
    u32 p16[16][20];
    float m[16], l[16], corr[16];
    u32 stop, valid_mask;
};

template <u32 KV_FMT>
static __device__ __forceinline__ void dual_stage_half_row(
    const dual_mla_args& a, const dual_window& w, u32 idx, u32 l16, u32 tk,
    u16* dst16, bool& valid_out) {
    constexpr u64 ROW_BYTES = (KV_FMT == 0u) ? 576ull : ((KV_FMT == 1u) ? 1152ull : 416ull);
    bool valid = false, is_host = false;
    const u8* r = dual_resolve_ptr(a, w, idx, ROW_BYTES, valid, is_host);
    valid_out = valid;
    u32 r7 = tk & 7u;
    u32* dst32 = reinterpret_cast<u32*>(dst16);
    if constexpr (KV_FMT == 1u) {
        const u16* row_p = reinterpret_cast<const u16*>(r);
        if (is_host) {
#pragma unroll 1
            for (u32 q8 = l16; q8 < 72u; q8 += 16u) {
                u32 col = (q8 ^ r7) << 3u;
                *reinterpret_cast<uint4*>(dst16 + col) = valid
                    ? *reinterpret_cast<const uint4*>(row_p + u64(q8) * 8ull)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            u32 bytes = valid ? 16u : 0u;
#pragma unroll
            for (u32 q8 = l16; q8 < 72u; q8 += 16u) {
                u32 col = (q8 ^ r7) << 3u;
                attn_cp_async16(dst16 + col, row_p + u64(q8) * 8ull, bytes);
            }
        }
    } else if constexpr (KV_FMT == 0u) {
        uint4 p0 = valid ? __ldg(reinterpret_cast<const uint4*>(r + u64(l16) * 16ull)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 p1 = valid ? __ldg(reinterpret_cast<const uint4*>(r + u64(l16 + 16u) * 16ull)) : make_uint4(0u, 0u, 0u, 0u);
        attn_unpack_fp8_swz(p0, dst32, l16 * 2u, r7);
        attn_unpack_fp8_swz(p1, dst32, (l16 + 16u) * 2u, r7);
        if (l16 < 4u) {
            uint4 p2 = valid ? __ldg(reinterpret_cast<const uint4*>(r + u64(l16 + 32u) * 16ull)) : make_uint4(0u, 0u, 0u, 0u);
            attn_unpack_fp8_swz(p2, dst32, (l16 + 32u) * 2u, r7);
        }
    } else {
        uint4 p0 = valid ? __ldg(reinterpret_cast<const uint4*>(r + u64(l16) * 16ull)) : make_uint4(0u, 0u, 0u, 0u);
        u16 sc_h = valid ? __ldg(reinterpret_cast<const u16*>(r + 256ull + u64(l16) * 2ull)) : 0u;
        float sc = attn_f16_to_f32(sc_h);
        u32 q0 = l16 * 4u;
        attn_unpack_int4_word(p0.x, sc, dst32 + ((q0 ^ r7) << 2u));
        attn_unpack_int4_word(p0.y, sc, dst32 + (((q0 + 1u) ^ r7) << 2u));
        attn_unpack_int4_word(p0.z, sc, dst32 + (((q0 + 2u) ^ r7) << 2u));
        attn_unpack_int4_word(p0.w, sc, dst32 + (((q0 + 3u) ^ r7) << 2u));
        if (l16 < 8u) {
            uint4 p1 = valid ? __ldg(reinterpret_cast<const uint4*>(r + 288ull + u64(l16) * 16ull)) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst32 + (((64u + l16) ^ r7) << 2u)) = p1;
        }
    }
}

template <u32 KV_FMT>
static __device__ __forceinline__ void dual_mla_tc_body(const dual_mla_args& a, dual_mla_smem& sm) {
    constexpr bool USE_BF16 = (KV_FMT == 1u || KV_FMT == 3u);
    constexpr float LOG2E = 1.4426950408889634074f;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wg = warp >> 2u, wl = warp & 3u, split = blockIdx.x, hgroups = (a.heads + 15u) >> 4u;
    if (blockIdx.y / hgroups >= a.rows || split >= a.splits) return;
    dual_window win = dual_window_for(a, sm);
    u32 nh = (win.h0 + 16u <= a.heads) ? 16u : (a.heads - win.h0);
    if (win.p_begin >= win.p_end) {
        attn_store_empty<512u, 516u, 256u>(a.part, nullptr, 0u, win.row, a.heads, win.h0, nh, split, a.splits, tid);
        return;
    }
    mla_args ma = dual_as_mla(a);
    u32 q_reg[9][4];
    float o[8][4] = {};
    mla_load_q<USE_BF16, 576u>(ma, win.row, win.h0, wl, g, t, q_reg);
    u32 tk = tid >> 4u, l16 = tid & 15u, d_base = warp * 64u, h = tid >> 4u, c = tid & 15u;
    mla_lane_coords lc = mla_coords(wg, lane);
    float scale2 = a.scale * LOG2E;
    for (u32 p0 = win.p_begin; p0 < win.p_end; p0 += 32u) {
        bool v0 = false, v1 = false;
        dual_stage_half_row<KV_FMT>(a, win, p0 + tk, l16, tk, sm.kv[0][tk], v0);
        if constexpr (KV_FMT == 1u) attn_cp_commit();
        dual_stage_half_row<KV_FMT>(a, win, p0 + 16u + tk, l16, tk, sm.kv[1][tk], v1);
        if constexpr (KV_FMT == 1u) { attn_cp_commit(); attn_cp_wait0(); }
        if (tid < 32u) {
            bool dummy = false, ok = false;
            dual_resolve_ptr(a, win, p0 + tid, 1ull, ok, dummy);
            u32 m = __ballot_sync(0xFFFFFFFFu, ok);
            if (tid == 0u) sm.valid_mask = m;
        }
        prim::block_sync();
        u32 vmask = sm.valid_mask;
        if (vmask == 0u) continue;
        bool do_hi = (vmask >> 16u) != 0u;
        float s0[4] = {}, s1[4] = {};
        if ((vmask & 0xFFFFu) != 0u) mla_qk_half_swz<USE_BF16, 576u>(sm.kv[0], q_reg, lc.krow, lc.kcol8, wl, s0);
        if (do_hi) mla_qk_half_swz<USE_BF16, 576u>(sm.kv[1], q_reg, lc.krow, lc.kcol8, wl, s1);
        u32 rsw_g = mla_red_swz(g), rc0 = (lc.cb + t * 2u) ^ rsw_g, rc1 = (16u + lc.cb + t * 2u) ^ rsw_g;
        mla_store_red(sm.red, wl, g, rc0, rc1, s0, s1, do_hi);
        prim::block_sync();
        bool ok0 = ((vmask >> c) & 1u) != 0u, ok1 = ((vmask >> (c + 16u)) & 1u) != 0u;
        u32 rsw_h = mla_red_swz(h), sc0 = c ^ rsw_h, sc1 = (c + 16u) ^ rsw_h;
        mla_softmax_step<USE_BF16>(sm.red, sm.p16, sm.m, sm.l, sm.corr, h, c, sc0, sc1, ok0, ok1, scale2);
        prim::block_sync();
        mla_rescale<8u>(o, sm.corr, g);
        if ((vmask & 0xFFFFu) != 0u) mla_pv_half<USE_BF16, 8u, 576u, 20u, true>(sm.kv[0], sm.p16, 0u, d_base, lc.vrow, lc.vcol8, g, t, o);
        if (do_hi) mla_pv_half<USE_BF16, 8u, 576u, 20u, true>(sm.kv[1], sm.p16, 8u, d_base, lc.vrow, lc.vcol8, g, t, o);
        if (p0 + 32u < win.p_end) prim::block_sync();
    }
    mla_finalize_m(ma, tid, 16u, sm.m);
#if defined(MLA_ROT_OUT)
    if (a.splits == 1u) {
        prim::block_sync();
        mma::wht_o2_store(reinterpret_cast<float*>(sm.kv), a.part, o, sm.l, win.row, a.heads, win.h0, nh, d_base, g, t, tid);
        return;
    }
#endif
    attn_store_partials<8u, 512u, 516u>(a.part, o, sm.m, sm.l, win.row, a.heads, win.h0, nh, split, a.splits, d_base, g, t, tid);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

template <u32 KV_FMT, u32 BUF = 1u>
struct alignas(16) dual_mla_mx8_smem {
    u8 nope[BUF][32][512], rope[BUF][32][64];
    alignas(16) float red[1][4][16][32];
    u16 p8[1][16][16];
    u32 p_sc[1][16], nope_max[KV_FMT == 3u ? 16u : 1u];
    float m[16], l[16], corr[16];
    u64 row_ptrs[KV_FMT == 0u ? 256u : 1u];
    u32 stop, valid_masks[KV_FMT == 0u ? 8u : 1u];
    u8 rope_sc[KV_FMT == 3u ? 32u : 1u][2], nope_sc[16];
};

static __device__ __forceinline__ void dual_load_fp8_ptrs(
    const dual_mla_args& a, const dual_window& w, u32 p0, u32 tid, u64* row_ptrs, u32* out_masks) {
    bool valid = false, is_host = false;
    const u8* ptr = dual_resolve_ptr(a, w, p0 + tid, 576ull, valid, is_host);
    row_ptrs[tid] = reinterpret_cast<u64>(ptr) | (valid ? u64(is_host) : 2ull);
    u32 m = __ballot_sync(0xFFFFFFFFu, valid);
    if ((tid & 31u) == 0u) out_masks[tid >> 5u] = m;
}

static __device__ __forceinline__ void dual_prefetch_i4(
    const dual_mla_args& a, const dual_window& w, u32 idx, u32 l16, mla_pref_state& s) {
    bool valid = false, is_host = false;
    const u8* r = dual_resolve_ptr(a, w, idx, 416ull, valid, is_host);
    if (valid) {
        s.p[0] = __ldg(reinterpret_cast<const uint4*>(r + u64(l16) * 16ull));
        s.scale = __ldg(reinterpret_cast<const u16*>(r + 256ull + u64(l16) * 2ull));
        if (l16 < 8u) s.p[1] = __ldg(reinterpret_cast<const uint4*>(r + 288ull + u64(l16) * 16ull));
    } else {
        s.p[0] = s.p[1] = make_uint4(0u, 0u, 0u, 0u);
        s.scale = 0u;
    }
}

template <u32 KV_FMT, u32 BUF = 1u>
static __device__ __forceinline__ void dual_mla_mx8_body(
    const dual_mla_args& a, dual_mla_mx8_smem<KV_FMT, BUF>& sm) {
    constexpr float LOG2E = 1.4426950408889634074f, LN2 = 0.69314718055994530942f;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wg = warp >> 2u, wl = warp & 3u, split = blockIdx.x, hgroups = (a.heads + 15u) >> 4u;
    if (blockIdx.y / hgroups >= a.rows || split >= a.splits) return;
    if constexpr (KV_FMT == 3u) if (tid < 16u) sm.nope_max[tid] = 0u;
    dual_window win = dual_window_for(a, sm);
    u32 nh = (win.h0 + 16u <= a.heads) ? 16u : (a.heads - win.h0);
    if (win.p_begin >= win.p_end) {
        attn_store_empty<512u, 516u, 256u>(a.part, nullptr, 0u, win.row, a.heads, win.h0, nh, split, a.splits, tid);
        return;
    }
    mla_args ma = dual_as_mla(a);
    u32 qa[5][4], q_sa[5];
#if defined(MLA_ROT_Q)
    mla_mx8_load_q_rot<576u>(ma, win.row, win.h0, wl, g, t, lane, qa, q_sa);
#else
    mla_mx8_load_q<576u, true>(ma, win.row, win.h0, wl, g, t, lane, qa, q_sa);
#endif
    if constexpr (KV_FMT == 0u) {
        q_sa[0] = (q_sa[0] & 0xFFu) | ((q_sa[1] & 0xFFu) << 8u) |
                  ((q_sa[2] & 0xFFu) << 16u) | ((q_sa[3] & 0xFFu) << 24u);
    }
    float scale2 = a.scale * LOG2E, o[8][4] = {};
    u32 tk = tid >> 3u, r16 = tid >> 4u, l16 = tid & 15u, vrow = lane, d_base = warp << 6u;
    u32 krow = wg * 16u + ((lane >> 4u) << 3u) + (lane & 7u), kcol = ((lane >> 3u) & 1u) << 4u;
    u32 b_sc_r0 = wg * 16u + g, b_sc_r1 = wg * 16u + 8u + g;
    bool dev_only = (a.comp_host == nullptr);
    auto stage_kv = [&](u32 b, u32 off) {
        if (dev_only) mla_stage_fp8_nope<true, true>(sm, b, off, tk, tid & 7u);
        else mla_stage_fp8_nope<false, true>(sm, b, off, tk, tid & 7u);
    };
    if constexpr (KV_FMT == 0u) {
        dual_load_fp8_ptrs(a, win, win.p_begin, tid, sm.row_ptrs, sm.valid_masks);
        prim::block_sync();
        stage_kv(0u, 0u);
    }
    u32 bi = 0u;
    for (u32 p0 = win.p_begin; p0 < win.p_end; p0 += 32u) {
        bool next = p0 + 32u < win.p_end;
        u32 nbi = (bi + 1u) & 7u, mask;
        if constexpr (KV_FMT == 0u) {
            mask = sm.valid_masks[bi];
            attn_cp_wait0(); prim::block_sync();
            if constexpr (BUF == 2u) {
                if (next) {
                    if (nbi == 0u) {
                        dual_load_fp8_ptrs(a, win, p0 + 32u, tid, sm.row_ptrs, sm.valid_masks);
                        prim::block_sync();
                    }
                    stage_kv((bi & 1u) ^ 1u, nbi << 5u);
                }
                if (mask == 0u) { bi = nbi; continue; }
            } else {
                if (mask == 0u) {
                    if (next) {
                        if (nbi == 0u) {
                            dual_load_fp8_ptrs(a, win, p0 + 32u, tid, sm.row_ptrs, sm.valid_masks);
                            prim::block_sync();
                        }
                        stage_kv(0u, nbi << 5u);
                    }
                    bi = nbi; continue;
                }
            }
        } else {
            if (tid < 32u) {
                bool dummy = false, ok = false;
                dual_resolve_ptr(a, win, p0 + tid, 416ull, ok, dummy);
                u32 m = __ballot_sync(0xFFFFFFFFu, ok);
                if (tid == 0u) sm.valid_masks[0] = m;
            }
            mla_pref_state a0, a1;
            dual_prefetch_i4(a, win, p0 + r16, l16, a0);
            dual_prefetch_i4(a, win, p0 + 16u + r16, l16, a1);
            float inv = mla_i4_tile_scale(sm.nope_max, sm.nope_sc, r16, l16, lane,
                                          max(u32(a0.scale & 0x7FFFu), u32(a1.scale & 0x7FFFu)));
            mla_i4_unpack_row<576u>(sm.nope[0], sm.rope[0], sm.rope_sc, r16, l16, a0, inv);
            mla_i4_unpack_row<576u>(sm.nope[0], sm.rope[0], sm.rope_sc, 16u + r16, l16, a1, inv);
            prim::block_sync();
            if (tid < 16u) sm.nope_max[tid] = 0u;
            mask = sm.valid_masks[0];
        }
        if (mask != 0u) {
            float s0[4] = {}, s1[4] = {};
            u32 cur = (BUF == 2u) ? (bi & 1u) : 0u;
            MLA_MX8_QK_LOOP(KV_FMT, 576u, false, sm, cur, krow, kcol, wl, lane, 0u, qa, q_sa, b_sc_r0, b_sc_r1, s0, s1);
            if constexpr (KV_FMT == 0u && BUF == 1u) {
                if (next && nbi == 0u) dual_load_fp8_ptrs(a, win, p0 + 32u, tid, sm.row_ptrs, sm.valid_masks);
            }
            mla_mx8_store_red(sm, 0u, wl, wg, g, t, s0, s1);
            prim::block_sync();
            mla_mx8_softmax(sm, 0u, 0u, warp, lane, mask, scale2);
            prim::block_sync();
            MLA_MX8_PV_STEP(KV_FMT, sm, cur, 0u, 0u, vrow, d_base, g, t, lane, o);
        }
        if constexpr (KV_FMT == 0u && BUF == 1u) {
            if (next) { prim::block_sync(); stage_kv(0u, nbi << 5u); }
        }
        bi = nbi;
    }
    if (a.splits > 1u) {
        if (tid < 16u && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LN2;
        prim::block_sync();
    }
#if defined(MLA_ROT_OUT)
    if (a.splits == 1u) {
        prim::block_sync();
        mma::wht_o4_store<1u, 256u>(reinterpret_cast<float*>(sm.nope), a.part, o, sm.l, win.row, a.heads, win.h0, 0u, d_base, g, t, tid);
        return;
    }
#endif
    mla_mx8_store_o<8u>(ma, o, sm.l, sm.m, win.row, win.h0, split, d_base, g, t, tid, 16u);
}

#endif

#define DUAL_MLA_PARAMS(T) \
    const mma::x_t* q, const T* swa, const T* comp, const u32* ids, const u32* slots, \
    const u32* positions, mma::y_t* part, float scale, u32 rows, u32 seqs, u32 keys, u32 heads, \
    u32 window, u32 id_stride, u32 topk, u32 splits, u32 swa_mode, u32 swa_stride, u32 swa_sh, \
    const u32* swa_pt, u32 comp_ctx, u32 comp_sh, const u32* comp_pt, const T* comp_host \
    MLA_EXTRA_PARAMS

#define DUAL_MLA_PACK \
    dual_mla_args{q, swa, comp, comp_host, ids, slots, positions, part, scale, rows, seqs, keys, \
                  heads, window, id_stride, topk, splits, swa_mode, swa_stride, swa_sh, swa_pt, \
                  comp_ctx, comp_sh, comp_pt, q_rope, q_nope_rs, q_nope_hs, q_rope_rs, q_rope_hs, \
                  q_rope_off}

extern "C" __global__ __launch_bounds__(MLA_THREADS, DUAL_FP8_MIN_BLOCKS) void tessera_dual_mla_fp8_v512(DUAL_MLA_PARAMS(u8)) {
    TESSERA_PDL();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __shared__ dual_mla_mx8_smem<0u, DUAL_FP8_DB ? 2u : 1u> sm;
    dual_mla_mx8_body<0u, DUAL_FP8_DB ? 2u : 1u>(DUAL_MLA_PACK, sm);
#else
    __shared__ dual_mla_smem sm;
    dual_mla_tc_body<0u>(DUAL_MLA_PACK, sm);
#endif
}

extern "C" __global__ __launch_bounds__(MLA_THREADS, DUAL_MIN_BLOCKS) void tessera_dual_mla_int4_v512(DUAL_MLA_PARAMS(u8)) {
    TESSERA_PDL();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __shared__ dual_mla_mx8_smem<3u, 1u> sm;
    dual_mla_mx8_body<3u, 1u>(DUAL_MLA_PACK, sm);
#else
    __shared__ dual_mla_smem sm;
    dual_mla_tc_body<3u>(DUAL_MLA_PACK, sm);
#endif
}

extern "C" __global__ __launch_bounds__(MLA_THREADS, DUAL_MIN_BLOCKS) void tessera_dual_mla_bf16_v512(DUAL_MLA_PARAMS(u16)) {
    TESSERA_PDL();
    __shared__ dual_mla_smem sm;
    dual_mla_tc_body<1u>(DUAL_MLA_PACK, sm);
}

#endif
