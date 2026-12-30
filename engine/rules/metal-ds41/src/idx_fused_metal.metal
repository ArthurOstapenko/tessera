// tessera:safe_math
// tessera:metal4
// Metal 4 fused sparse index scorer.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct FiCfg {
    uint seqs, max_cols, cols_per_split, splits, workers;
    uint ih, ratio, kd, topk, ctopk, f_cap, c_cap;
    uint cand_stride, cand_off, cand_len, bs, kept_param, flags, mode;
};

struct FiBufs {
    device const uchar *q;
    device const uchar *w;
    device const uchar *k;
    device const uint *cand;
    device const uint *slots;
    device const uint *pos;
    device const uint *pt;
    device uint *out;
    device ulong *scratch;
};

constant constexpr uint FI_THREADS = 256u;
constant constexpr uint FI_SGS = 8u;
constant constexpr uint FI_GH = 32u;
constant constexpr uint FI_BK = 64u;
constant constexpr uint FI_D = 128u;
constant constexpr uint FI_STRIDE = 136u;
constant constexpr uint FI_S_STRIDE = 33u;
constant constexpr uint FI_SMEM_PICK = 2048u;
constant constexpr ulong FI_SENT = 0xFFFFFFFFFFFFFFFFul;

using FiDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using FiTgB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;

struct FiFlags {
    bool ragged, has_cand, q_bf16, w_bf16;
    uint kept_mode, k_fmt, page_shift, page_mask;
};

struct FiRadix {
    atomic_uint hist[256];
    uint warp_s[FI_SGS];
    ulong u64_s[FI_SGS];
    atomic_uint eq_kept_s;
    ulong r_pref;
    uint r_rem, r_eq;
};

struct FiRowState {
    ulong f_cut, c_cut;
    uint f_cnt, c_cnt, cur_b, cur_b_rem, cur_b_ord;
};

struct alignas(16) FiSmemBq1 {
    bfloat q_s[FI_GH * FI_STRIDE];
    union {
        bfloat k_s[FI_BK * FI_STRIDE];
        float s_s[FI_GH * FI_BK];
        uint pick[FI_SMEM_PICK];
    } u;
    FiRadix rx;
    FiRowState st;
    float part_s[4u * FI_BK];
    float w_s[FI_GH];
    float score_s[FI_BK];
    uint col_id_s[FI_BK];
    uint c_lim_s;
};
static_assert(sizeof(FiSmemBq1) <= 29696u, "FiSmemBq1 exceeds 29 KB");

struct alignas(16) FiSmemBq4 {
    union {
        bfloat k_s[FI_BK * FI_STRIDE];
        float s_s[2u * FI_BK * FI_S_STRIDE];
        uint pick[FI_SMEM_PICK];
    } u;
    FiRadix rx;
    FiRowState st[4];
    float w_s[4u * FI_GH];
    float score_s[4u * FI_BK];
    uint klen[4], my_end[4];
};
static_assert(sizeof(FiSmemBq4) <= 20480u, "FiSmemBq4 exceeds 20 KB");

static inline FiFlags fi_flags(uint f) {
    uint ps = (f >> 8u) & 31u;
    return {
        (f & 1u) != 0u, (f & 2u) != 0u, ((f >> 4u) & 1u) != 0u, ((f >> 5u) & 1u) != 0u,
        (f >> 2u) & 3u, (f >> 6u) & 3u, ps, (1u << ps) - 1u,
    };
}

static inline ulong fi_f_stride(constant FiCfg &cfg) {
    return (cfg.topk > 0u) ? ulong(cfg.topk + cfg.f_cap) : 0ul;
}

static inline ulong fi_row_stride(constant FiCfg &cfg, bool has_cand) {
    ulong cs = (!has_cand && cfg.ctopk > 0u) ? ulong(cfg.ctopk + cfg.c_cap) : 0ul;
    return max(fi_f_stride(cfg) + cs, ulong(1));
}

static inline void fi_fill_empty(device uint *orow, uint out_w, uint tid) {
    for (uint i = tid; i < out_w; i += FI_THREADS) orow[i] = 0xFFFFFFFFu;
}
static inline void fi_init_sent(device ulong *buf, uint n, uint tid) {
    for (uint i = tid; i < n; i += FI_THREADS) buf[i] = FI_SENT;
    threadgroup_barrier(mem_flags::mem_device);
}
static inline void fi_init_row_mem(
    device ulong *rm, ulong f_stride, constant FiCfg &cfg, bool do_c, uint tid) {
    if (cfg.topk > 0u) fi_init_sent(rm, cfg.topk, tid);
    if (do_c) fi_init_sent(rm + f_stride, cfg.ctopk, tid);
}
static inline bool fi_row_klen(
    thread const FiBufs &b, constant FiCfg &cfg, thread const FiFlags &fl,
    uint live_ctx, uint row, thread uint &s, thread uint &klen) {
    if (!fl.ragged && live_ctx == 0u) return false;
    s = fl.ragged ? b.slots[row] : (row / live_ctx);
    uint p = fl.ragged ? b.pos[row] : (row % live_ctx);
    klen = (s < cfg.seqs && p < live_ctx) ? ((p + 1u) / cfg.ratio) : 0u;
    return klen > 0u;
}
static inline bool fi_valid(float v) {
    uint b = as_type<uint>(v);
    return ((b & 0x7F800000u) != 0x7F800000u) || (b == 0x7F800000u);
}
static inline uint fi_key(float v) {
    uint b = as_type<uint>(v == 0.0f ? 0.0f : v);
    return b ^ (((b >> 31u) != 0u) ? 0xFFFFFFFFu : 0x80000000u);
}

#include <tessera/1/e4m3>

constant float FI_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline float4 fi_fp8_f4(uchar4 raw) {
    return float4(FP8_LUT[raw.x], FP8_LUT[raw.y], FP8_LUT[raw.z], FP8_LUT[raw.w]);
}

static inline float fi_load_w(device const uchar *buf, ulong off, bool bf16) {
    return bf16 ? float(*(device const bfloat *)(buf + (off << 1ul)))
                : *(device const float *)(buf + (off << 2ul));
}

static inline void fi_load8_bf16(
    device const uchar *buf, ulong off, uint fmt, threadgroup bfloat *dst) {
    if (fmt == 1u) {
        *(threadgroup ulong2 *)dst = *(device const ulong2 *)(buf + (off << 1ul));
        return;
    }
    if (fmt == 2u) {
        *(threadgroup bfloat4 *)dst = bfloat4(fi_fp8_f4(*(device const uchar4 *)(buf + off)));
        *(threadgroup bfloat4 *)(dst + 4u) = bfloat4(fi_fp8_f4(*(device const uchar4 *)(buf + off + 4ul)));
        return;
    }
    if (fmt == 3u) {
        device const uchar *p = buf + (off >> 4ul) * 9ul;
        float sc = FP8_LUT[p[0]];
        uint bo = 1u + (uint(off & 15ul) >> 1u);
        uchar b0 = p[bo], b1 = p[bo + 1u], b2 = p[bo + 2u], b3 = p[bo + 3u];
        float4 f0 = float4(
            FI_E2M1_LUT[b0 & 0xFu], FI_E2M1_LUT[b0 >> 4u],
            FI_E2M1_LUT[b1 & 0xFu], FI_E2M1_LUT[b1 >> 4u]) * sc;
        float4 f1 = float4(
            FI_E2M1_LUT[b2 & 0xFu], FI_E2M1_LUT[b2 >> 4u],
            FI_E2M1_LUT[b3 & 0xFu], FI_E2M1_LUT[b3 >> 4u]) * sc;
        *(threadgroup bfloat4 *)dst = bfloat4(f0);
        *(threadgroup bfloat4 *)(dst + 4u) = bfloat4(f1);
        return;
    }
    device const float *p = (device const float *)(buf + (off << 2ul));
    *(threadgroup bfloat4 *)dst = bfloat4(*(device const float4 *)p);
    *(threadgroup bfloat4 *)(dst + 4u) = bfloat4(*(device const float4 *)(p + 4u));
}

static inline ulong fi_k_base(
    uint slot, uint tok, thread const FiFlags &fl, constant FiCfg &cfg, device const uint *pt) {
    ulong pos = ulong(tok) * ulong(cfg.ratio), sp = ulong(slot) * ulong(cfg.kept_param);
    if (!fl.ragged) return (sp + pos + ulong(cfg.ratio - 1u)) * ulong(FI_D);
    ulong row = (fl.kept_mode == 0u) ? (sp + pos)
        : (fl.kept_mode == 2u) ? (sp + (pos % ulong(cfg.kept_param)))
        : ((ulong(pt[sp + (pos >> fl.page_shift)]) << fl.page_shift) | (pos & ulong(fl.page_mask)));
    return row * ulong(cfg.kd);
}

static inline bool fi_resolve_col(
    uint c, uint klen, bool has_cand, device const uint *cand, ulong c_row,
    uint cand_len, uint bs, bool bs_pow2, uint bs_shift, thread uint &tok) {
    if (!has_cand) { tok = c; return c < klen; }
    uint cb = bs_pow2 ? (c >> bs_shift) : (c / bs), rem = bs_pow2 ? (c & (bs - 1u)) : (c % bs);
    if (cb >= cand_len) return false;
    uint b = cand[c_row + ulong(cb)];
    ulong t = ulong(b) * ulong(bs) + ulong(rem);
    if (b == 0xFFFFFFFFu || t >= ulong(klen)) return false;
    tok = uint(t);
    return true;
}

static inline void fi_reset_state(threadgroup FiRowState &st, bool do_c, uint c_begin, uint bs) {
    st.f_cut = FI_SENT; st.c_cut = FI_SENT;
    st.f_cnt = 0u; st.c_cnt = 0u;
    st.cur_b = do_c ? (c_begin / bs) : 0u; st.cur_b_rem = bs; st.cur_b_ord = 0u;
}

static inline uint fi_tg_scan(uint v, threadgroup uint *warp_s, uint tid, thread uint &total) {
    uint lane = tid & 31u, w = tid >> 5u;
    uint excl = simd_prefix_exclusive_sum(v), wsum = simd_sum(v);
    if (lane == 0u) warp_s[w] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0u, all = 0u;
    #pragma unroll
    for (uint i = 0u; i < FI_SGS; i++) { if (i < w) base += warp_s[i]; all += warp_s[i]; }
    total = all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return base + excl;
}

static inline ulong fi_tg_max_u64(ulong v, threadgroup ulong *u64_s, uint tid) {
    uint lane = tid & 31u, w = tid >> 5u;
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) {
        uint hi = simd_shuffle_xor(uint(v >> 32ul), ushort(off));
        uint lo = simd_shuffle_xor(uint(v), ushort(off));
        v = max(v, (ulong(hi) << 32ul) | ulong(lo));
    }
    if (lane == 0u) u64_s[w] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong best = 0ul;
    #pragma unroll
    for (uint i = 0u; i < FI_SGS; i++) best = max(best, u64_s[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return best;
}

static inline ulong fi_fill_holes(
    device ulong *state, uint k, device const ulong *src, uint n_src,
    threadgroup FiRadix &rx, uint tid) {
    uint hole_base = 0u;
    ulong my_max = 0ul;
    for (uint i0 = 0u; i0 < k; i0 += FI_THREADS) {
        uint i = i0 + tid, chunk_h = 0u;
        bool ok = i < k;
        ulong kv = ok ? state[i] : 0ul;
        bool is_hole = ok && (kv == FI_SENT);
        uint h_idx = hole_base + fi_tg_scan(uint(is_hole), rx.warp_s, tid, chunk_h);
        if (is_hole && h_idx < n_src) { kv = src[h_idx]; state[i] = kv; }
        if (ok) my_max = max(my_max, kv);
        hole_base += chunk_h;
    }
    threadgroup_barrier(mem_flags::mem_device);
    return fi_tg_max_u64(my_max, rx.u64_s, tid);
}

static inline void fi_hist_buf(
    device const ulong *buf, uint n, ulong mask, ulong pref, uint shift,
    threadgroup atomic_uint *hist, uint tid) {
    for (uint i = tid; i < n; i += FI_THREADS) {
        ulong kv = buf[i];
        if (kv != FI_SENT && (kv & mask) == pref) {
            atomic_fetch_add_explicit(&hist[uint((kv >> shift) & 0xFFul)], 1u, memory_order_relaxed);
        }
    }
}

static inline ulong fi_merge_topk(
    device ulong *state, uint k, device ulong *surv, uint n_surv,
    threadgroup FiRadix &rx, uint tid) {
    if (k == 0u) return 0ul;
    if (n_surv == 0u) {
        ulong my_max = 0ul;
        for (uint i = tid; i < k; i += FI_THREADS) my_max = max(my_max, state[i]);
        return fi_tg_max_u64(my_max, rx.u64_s, tid);
    }
    uint my_sent = 0u;
    for (uint i = tid; i < k; i += FI_THREADS) my_sent += uint(state[i] == FI_SENT);
    uint n_sent = 0u;
    fi_tg_scan(my_sent, rx.warp_s, tid, n_sent);
    if (n_surv <= n_sent) return fi_fill_holes(state, k, surv, n_surv, rx, tid);

    if (tid == 0u) { rx.r_pref = 0ul; rx.r_rem = k; rx.r_eq = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 8u; pass++) {
        uint shift = 56u - 8u * pass;
        ulong mask = (pass == 0u) ? 0ul : (~0ul << (shift + 8u));
        atomic_store_explicit(&rx.hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong pref = rx.r_pref;
        uint rem = rx.r_rem, tot_bin = 0u;
        fi_hist_buf(state, k, mask, pref, shift, rx.hist, tid);
        fi_hist_buf(surv, n_surv, mask, pref, shift, rx.hist, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint c = atomic_load_explicit(&rx.hist[tid], memory_order_relaxed);
        uint excl = fi_tg_scan(c, rx.warp_s, tid, tot_bin);
        if (excl < rem && rem <= excl + c) {
            rx.r_pref = pref | (ulong(tid) << shift); rx.r_rem = rem - excl; rx.r_eq = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rx.r_eq == rx.r_rem) {
            if (tid == 0u && shift > 0u) { rx.r_pref |= (1ul << shift) - 1ul; rx.r_rem = k; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            break;
        }
    }

    ulong thr = rx.r_pref;
    uint eq_keep = rx.r_rem, out_base = 0u;
    if (tid == 0u) atomic_store_explicit(&rx.eq_kept_s, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < k; i += FI_THREADS) {
        ulong kv = state[i];
        if (kv > thr || (kv == thr
            && atomic_fetch_add_explicit(&rx.eq_kept_s, 1u, memory_order_relaxed) >= eq_keep)) {
            state[i] = FI_SENT;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j0 = 0u; j0 < n_surv; j0 += FI_THREADS) {
        uint j = j0 + tid, chunk_t = 0u;
        bool ok = j < n_surv;
        ulong kv = ok ? surv[j] : FI_SENT;
        bool take = ok && kv != FI_SENT && (kv < thr || (kv == thr
            && atomic_fetch_add_explicit(&rx.eq_kept_s, 1u, memory_order_relaxed) < eq_keep));
        uint pos = out_base + fi_tg_scan(uint(take), rx.warp_s, tid, chunk_t);
        threadgroup_barrier(mem_flags::mem_device);
        if (take) surv[pos] = kv;
        out_base += chunk_t;
        threadgroup_barrier(mem_flags::mem_device);
    }
    return fi_fill_holes(state, k, surv, out_base, rx, tid);
}

template <mem_flags F, typename Ptr>
static inline void fi_bitonic_emit(
    device const ulong *state, Ptr buf, device uint *dst, uint k, uint p, uint tid) {
    for (uint i = tid; i < p; i += FI_THREADS) {
        ulong kv = (i < k) ? state[i] : FI_SENT;
        buf[i] = (kv != FI_SENT) ? uint(kv) : 0xFFFFFFFFu;
    }
    threadgroup_barrier(F);
    for (uint ks = 2u; ks <= p; ks <<= 1u) {
        for (uint j = ks >> 1u; j > 0u; j >>= 1u) {
            for (uint i = tid; i < p; i += FI_THREADS) {
                uint l = i ^ j;
                if (l > i) {
                    bool asc = ((i & ks) == 0u);
                    uint a = buf[i], b = buf[l];
                    if ((asc && a > b) || (!asc && a < b)) { buf[i] = b; buf[l] = a; }
                }
            }
            threadgroup_barrier(F);
        }
    }
    for (uint i = tid; i < k; i += FI_THREADS) dst[i] = buf[i];
    threadgroup_barrier(F);
}

static inline void fi_emit_sorted(
    device const ulong *state, device ulong *surv, device uint *dst,
    uint k, threadgroup uint *pick_s, uint tid) {
    if (k == 0u) return;
    uint p = 1u;
    while (p < k) p <<= 1u;
    if (k <= FI_SMEM_PICK) fi_bitonic_emit<mem_flags::mem_threadgroup>(state, pick_s, dst, k, p, tid);
    else fi_bitonic_emit<mem_flags::mem_device>(state, (device uint *)surv, dst, k, p, tid);
}

static inline void fi_merge_kind(
    device ulong *scratch, ulong row_stride, ulong kind_off,
    uint g, uint sub, uint bq, uint splits, uint n_sp, uint k, uint cap,
    device uint *dst, threadgroup FiRadix &rx, threadgroup uint *pick_s, uint tid) {
    if (k == 0u) return;
    ulong slot0 = ulong(g * splits) * ulong(bq) + ulong(sub);
    device ulong *st0 = scratch + slot0 * row_stride + kind_off, *sv0 = st0 + ulong(k);
    ulong cut = fi_merge_topk(st0, k, sv0, 0u, rx, tid);
    uint cnt = 0u;
    for (uint sp = 1u; sp < n_sp; sp++) {
        if (cnt + k > cap) { cut = fi_merge_topk(st0, k, sv0, cnt, rx, tid); cnt = 0u; }
        ulong slotp = ulong(g * splits + sp) * ulong(bq) + ulong(sub);
        device const ulong *stp = scratch + slotp * row_stride + kind_off;
        for (uint i0 = 0u; i0 < k; i0 += FI_THREADS) {
            uint i = i0 + tid, chunk_t = 0u;
            bool ok = i < k;
            ulong kv = ok ? stp[i] : FI_SENT;
            bool take = ok && (kv != FI_SENT) && (kv < cut);
            uint pos = cnt + fi_tg_scan(uint(take), rx.warp_s, tid, chunk_t);
            if (take) sv0[pos] = kv;
            cnt += chunk_t;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
    if (cnt > 0u) fi_merge_topk(st0, k, sv0, cnt, rx, tid);
    fi_emit_sorted(st0, sv0, dst, k, pick_s, tid);
}

static inline void fi_merge_splits(
    thread const FiBufs &b, constant FiCfg &cfg, uint live_rows, uint live_ctx, uint bq,
    threadgroup FiRadix &rx, threadgroup uint *pick_s, uint row, uint tid) {
    if (row >= live_rows) return;
    FiFlags fl = fi_flags(cfg.flags);
    uint out_w = cfg.topk + cfg.ctopk, s = 0u, klen = 0u;
    device uint *orow = b.out + ulong(row) * ulong(out_w);
    if (!fi_row_klen(b, cfg, fl, live_ctx, row, s, klen) || (fl.has_cand && cfg.cand_len == 0u)) {
        fi_fill_empty(orow, out_w, tid);
        return;
    }
    ulong f_stride = fi_f_stride(cfg), row_stride = fi_row_stride(cfg, fl.has_cand);
    uint n_cols = fl.has_cand ? cfg.max_cols : min(klen, cfg.max_cols);
    uint n_sp = min(cfg.splits, (n_cols + cfg.cols_per_split - 1u) / cfg.cols_per_split);
    uint g = row / bq, sub = row % bq;
    if (cfg.topk > 0u) {
        fi_merge_kind(b.scratch, row_stride, 0ul, g, sub, bq, cfg.splits, n_sp, cfg.topk, cfg.f_cap, orow, rx, pick_s, tid);
    }
    if (!fl.has_cand && cfg.ctopk > 0u) {
        fi_merge_kind(b.scratch, row_stride, f_stride, g, sub, bq, cfg.splits, n_sp, cfg.ctopk, cfg.c_cap, orow + cfg.topk, rx, pick_s, tid);
    } else if (fl.has_cand && cfg.ctopk > 0u) {
        for (uint i = cfg.topk + tid; i < out_w; i += FI_THREADS) orow[i] = 0xFFFFFFFFu;
    }
}

static inline void fi_push_coarse_gen(
    threadgroup const float *scores_r, uint c0, uint my_end, uint klen, uint bs,
    threadgroup FiRowState &st, device ulong *c_surv) {
    uint nblk = (klen + bs - 1u) / bs, lim = min(FI_BK, (my_end > c0) ? (my_end - c0) : 0u);
    uint cb = st.cur_b, rem = st.cur_b_rem, ord = st.cur_b_ord, cnt = st.c_cnt;
    for (uint o = 0u; o < lim; o++) {
        float v = scores_r[o];
        if (fi_valid(v)) ord = max(ord, fi_key(v));
        if (--rem == 0u || (c0 + o + 1u == my_end)) {
            if (cb + 1u == nblk) ord = 0xFF800000u;
            if (ord != 0u) {
                ulong kv = (ulong(~ord) << 32ul) | ulong(cb);
                if (kv < st.c_cut) c_surv[cnt++] = kv;
            }
            cb++; rem = bs; ord = 0u;
        }
    }
    st.cur_b = cb; st.cur_b_rem = rem; st.cur_b_ord = ord; st.c_cnt = cnt;
}

static inline bool fi_coarse_lane(
    float v, uint c0, uint col_in_tile, uint mend, uint klen, uint bs,
    ulong c_cut, thread ulong &bkv) {
    uint col = c0 + col_in_tile;
    uint bmx = (col < mend && fi_valid(v)) ? fi_key(v) : 0u;
    uint b = col, nblk = klen;
    bool own = (col < mend);
    if (bs == 8u) {
        bmx = max(bmx, simd_shuffle_xor(bmx, 1u));
        bmx = max(bmx, simd_shuffle_xor(bmx, 2u));
        bmx = max(bmx, simd_shuffle_xor(bmx, 4u));
        b = (c0 >> 3u) + (col_in_tile >> 3u);
        nblk = (klen + 7u) >> 3u;
        own = ((col_in_tile & 7u) == 0u) && (c0 < mend) && (b < ((mend + 7u) >> 3u));
    }
    if (own && b + 1u == nblk) bmx = 0xFF800000u;
    if (own && bmx != 0u) {
        bkv = (ulong(~bmx) << 32ul) | ulong(b);
        return bkv < c_cut;
    }
    bkv = FI_SENT;
    return false;
}

static inline void fi_push1_surv(
    bool hit, ulong kv, device ulong *surv, threadgroup uint &cnt,
    threadgroup FiRadix &rx, uint tid) {
    uint simd = tid >> 5u, lane = tid & 31u, lo = 0u;
    if (tid < FI_BK) {
        lo = simd_prefix_exclusive_sum(uint(hit));
        uint ws = simd_sum(uint(hit));
        if (lane == 0u) rx.warp_s[simd] = ws;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hit) surv[cnt + ((simd == 1u) ? rx.warp_s[0] : 0u) + lo] = kv;
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) cnt += rx.warp_s[0] + rx.warp_s[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void fi_push4_surv(
    bool hit, ulong kv, device ulong *slot_mem, ulong row_stride, ulong surv_off,
    threadgroup FiRowState *st, bool is_fine, threadgroup FiRadix &rx, uint tid) {
    uint simd = tid >> 5u, lane = tid & 31u, my_r = tid >> 6u;
    uint lo = simd_prefix_exclusive_sum(uint(hit));
    uint ws = simd_sum(uint(hit));
    if (lane == 0u) rx.warp_s[simd] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hit) {
        uint off = ((simd & 1u) != 0u) ? rx.warp_s[simd & ~1u] : 0u;
        uint cur = is_fine ? st[my_r].f_cnt : st[my_r].c_cnt;
        (slot_mem + ulong(my_r) * row_stride + surv_off)[cur + off + lo] = kv;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid < 4u) {
        uint add = rx.warp_s[tid * 2u] + rx.warp_s[tid * 2u + 1u];
        if (is_fine) st[tid].f_cnt += add;
        else st[tid].c_cnt += add;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <bool USE_IDS>
static inline void fi_push_1row(
    threadgroup const float *score_s, threadgroup const uint *col_id_s,
    uint c0, uint c_lim, uint n_cols, bool do_c, constant FiCfg &cfg,
    device ulong *f_surv, device ulong *c_surv, threadgroup FiRadix &rx,
    threadgroup FiRowState &st, uint tid) {
    if (cfg.topk > 0u) {
        bool hit = false;
        ulong kv = FI_SENT;
        if (tid < FI_BK) {
            uint id = USE_IDS ? col_id_s[tid] : (c0 + tid);
            bool in_rng = USE_IDS ? (id != 0xFFFFFFFFu) : (id < c_lim);
            float v = score_s[tid];
            if (in_rng && fi_valid(v)) {
                kv = (ulong(~fi_key(v)) << 32ul) | ulong(id);
                hit = (kv < st.f_cut);
            }
        }
        fi_push1_surv(hit, kv, f_surv, st.f_cnt, rx, tid);
    }
    if (!do_c) return;
    if (cfg.bs == 8u || cfg.bs == 1u) {
        ulong bkv = FI_SENT;
        bool bhit = (tid < FI_BK)
            && fi_coarse_lane(score_s[tid], c0, tid, c_lim, n_cols, cfg.bs, st.c_cut, bkv);
        fi_push1_surv(bhit, bkv, c_surv, st.c_cnt, rx, tid);
    } else {
        if (tid == 0u) fi_push_coarse_gen(score_s, c0, c_lim, n_cols, cfg.bs, st, c_surv);
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline void fi_flush_row(
    device ulong *row_mem, ulong f_stride, constant FiCfg &cfg, bool do_c,
    uint f_flush, uint c_flush, threadgroup FiRadix &rx, threadgroup FiRowState &st, uint tid) {
    if (cfg.topk > 0u && st.f_cnt >= f_flush) {
        ulong nc = fi_merge_topk(row_mem, cfg.topk, row_mem + ulong(cfg.topk), st.f_cnt, rx, tid);
        if (tid == 0u) { st.f_cut = nc; st.f_cnt = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (do_c && st.c_cnt >= c_flush) {
        device ulong *cst = row_mem + f_stride;
        ulong nc = fi_merge_topk(cst, cfg.ctopk, cst + ulong(cfg.ctopk), st.c_cnt, rx, tid);
        if (tid == 0u) { st.c_cut = nc; st.c_cnt = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline void fi_finish_row(
    device ulong *row_mem, ulong f_stride, device uint *orow, constant FiCfg &cfg,
    bool do_c, bool has_cand, threadgroup FiRowState &st,
    threadgroup FiRadix &rx, threadgroup uint *pick_s, uint tid) {
    device ulong *cst = row_mem + f_stride;
    if (cfg.topk > 0u && st.f_cnt > 0u) fi_merge_topk(row_mem, cfg.topk, row_mem + ulong(cfg.topk), st.f_cnt, rx, tid);
    if (do_c && st.c_cnt > 0u) fi_merge_topk(cst, cfg.ctopk, cst + ulong(cfg.ctopk), st.c_cnt, rx, tid);
    if (cfg.splits != 1u) return;
    if (cfg.topk > 0u) fi_emit_sorted(row_mem, row_mem + ulong(cfg.topk), orow, cfg.topk, pick_s, tid);
    if (do_c) fi_emit_sorted(cst, cst + ulong(cfg.ctopk), orow + cfg.topk, cfg.ctopk, pick_s, tid);
    else if (has_cand && cfg.ctopk > 0u) {
        for (uint i = cfg.topk + tid; i < cfg.topk + cfg.ctopk; i += FI_THREADS) orow[i] = 0xFFFFFFFFu;
    }
}

static inline void fi_load_k_row(
    thread const FiBufs &b, threadgroup bfloat *k_s, uint slot, uint tok, bool ok,
    thread const FiFlags &fl, constant FiCfg &cfg, uint kr, uint kt) {
    if (ok) {
        ulong kb = fi_k_base(slot, tok, fl, cfg, b.pt);
        #pragma unroll
        for (uint step = 0u; step < 4u; step++) {
            uint q8 = kt + step * 4u;
            fi_load8_bf16(b.k, kb + ulong(q8 * 8u), fl.k_fmt, k_s + kr * FI_STRIDE + q8 * 8u);
        }
    } else {
        #pragma unroll
        for (uint step = 0u; step < 4u; step++) {
            *(threadgroup ulong2 *)(k_s + kr * FI_STRIDE + (kt + step * 4u) * 8u) = ulong2(0ul);
        }
    }
}

static inline void fi_load_qw_tile(
    thread const FiBufs &b, threadgroup bfloat *q_s, threadgroup float *w_s,
    uint row, uint ih, uint h0, uint nh, thread const FiFlags &fl, uint tid) {
    if (tid < FI_GH) {
        w_s[tid] = (tid < nh) ? fi_load_w(b.w, ulong(row) * ulong(ih) + ulong(h0 + tid), fl.w_bf16) : 0.0f;
    }
    for (uint idx = tid; idx < FI_GH * 16u; idx += FI_THREADS) {
        uint h = idx >> 4u, q8 = idx & 15u;
        threadgroup bfloat *dst = q_s + h * FI_STRIDE + q8 * 8u;
        if (h < nh) {
            ulong qoff = (ulong(row) * ulong(ih) + ulong(h0 + h)) * ulong(FI_D) + ulong(q8 * 8u);
            fi_load8_bf16(b.q, qoff, uint(fl.q_bf16), dst);
        } else {
            *(threadgroup ulong2 *)dst = ulong2(0ul);
        }
    }
}

static inline void fi_bq1_row(
    thread const FiBufs &b, device ulong *row_mem, constant FiCfg &cfg,
    uint live_ctx, uint row, uint c_begin, uint c_end, threadgroup FiSmemBq1 &sm, uint tid) {
    FiFlags fl = fi_flags(cfg.flags);
    uint out_w = cfg.topk + cfg.ctopk, s = 0u, klen = 0u;
    device uint *orow = b.out + ulong(row) * ulong(out_w);
    ulong f_stride = fi_f_stride(cfg);
    bool do_c = (!fl.has_cand && cfg.ctopk > 0u);
    fi_init_row_mem(row_mem, f_stride, cfg, do_c, tid);
    if (!fi_row_klen(b, cfg, fl, live_ctx, row, s, klen) || (fl.has_cand && cfg.cand_len == 0u)) {
        if (cfg.splits == 1u) fi_fill_empty(orow, out_w, tid);
        return;
    }

    uint simd = tid >> 5u, lane = tid & 31u;
    bool bs_pow2 = (cfg.bs & (cfg.bs - 1u)) == 0u;
    uint bs_shift = ctz(cfg.bs);
    ulong c_row = ulong(row) * ulong(cfg.cand_stride) + ulong(cfg.cand_off);
    uint n_cols = fl.has_cand ? cfg.max_cols : min(klen, cfg.max_cols);
    uint c_lim = min(c_end, n_cols);

    if (fl.has_cand && c_begin < c_lim) {
        uint cb0 = bs_pow2 ? (c_begin >> bs_shift) : (c_begin / cfg.bs);
        uint cb1 = min(
            bs_pow2 ? ((c_lim + cfg.bs - 1u) >> bs_shift) : ((c_lim + cfg.bs - 1u) / cfg.bs),
            cfg.cand_len);
        uint last = c_begin;
        for (uint cb = cb0 + tid; cb < cb1; cb += FI_THREADS) {
            uint blk = b.cand[c_row + ulong(cb)];
            if (blk != 0xFFFFFFFFu && ulong(blk) * ulong(cfg.bs) < ulong(klen)) {
                last = max(last, uint(min(ulong(cb + 1u) * ulong(cfg.bs), ulong(c_lim))));
            }
        }
        last = simd_max(last);
        if (lane == 0u) sm.rx.warp_s[simd] = last;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint best = c_begin;
            #pragma unroll
            for (uint w = 0u; w < FI_SGS; w++) best = max(best, sm.rx.warp_s[w]);
            sm.c_lim_s = best;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c_lim = sm.c_lim_s;
    }
    if (c_lim <= c_begin) { if (cfg.splits == 1u) fi_fill_empty(orow, out_w, tid); return; }
    if (tid == 0u) fi_reset_state(sm.st, do_c, c_begin, cfg.bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto qk_desc = matmul2d_descriptor(
        int(FI_GH), int(FI_BK), int(FI_D), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<FI_SGS>> qk_op;
    auto s_ct = qk_op.get_destination_cooperative_tensor<FiTgB, FiTgB, float>();
    FiTgB tq(sm.q_s, dextents<int32_t, 2>(int(FI_D), int(FI_GH)), array<int32_t, 2>({1, int(FI_STRIDE)}));
    FiTgB tk(sm.u.k_s, dextents<int32_t, 2>(int(FI_D), int(FI_BK)), array<int32_t, 2>({1, int(FI_STRIDE)}));
    uint kr = tid >> 2u, kt = tid & 3u, h_grp = simd >> 1u, rcol = ((simd & 1u) << 5u) + lane;
    bool single_h = (cfg.ih <= FI_GH);
    uint f_flush = (cfg.f_cap > FI_BK) ? (cfg.f_cap - FI_BK) : 1u;
    uint c_flush = (cfg.c_cap > FI_BK) ? (cfg.c_cap - FI_BK) : 1u;
    if (single_h) {
        fi_load_qw_tile(b, sm.q_s, sm.w_s, row, cfg.ih, 0u, cfg.ih, fl, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint c0 = c_begin; c0 < c_lim; c0 += FI_BK) {
        uint cc = c0 + kr, tok = 0u;
        bool ok = (cc < c_lim) && fi_resolve_col(cc, klen, fl.has_cand, b.cand, c_row, cfg.cand_len, cfg.bs, bs_pow2, bs_shift, tok);
        if (kt == 0u) sm.col_id_s[kr] = ok ? tok : 0xFFFFFFFFu;
        if (!single_h && tid < FI_BK) sm.score_s[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h0 = 0u; h0 < cfg.ih; h0 += FI_GH) {
            uint nh = min(FI_GH, cfg.ih - h0);
            if (!single_h) fi_load_qw_tile(b, sm.q_s, sm.w_s, row, cfg.ih, h0, nh, fl, tid);
            fi_load_k_row(b, sm.u.k_s, s, tok, ok, fl, cfg, kr, kt);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qk_op.run(tq, tk, s_ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
                if (s_ct.is_valid_element(i)) {
                    auto at = s_ct.get_multidimensional_index(i);
                    uint col = uint(at[0]), h = uint(at[1]);
                    float v = s_ct[i];
                    sm.u.s_s[h * FI_BK + col] = (h < nh && v > 0.0f) ? (v * sm.w_s[h]) : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float acc = 0.0f;
            #pragma unroll
            for (uint dh = 0u; dh < 8u; dh++) acc += sm.u.s_s[(h_grp * 8u + dh) * FI_BK + rcol];
            sm.part_s[h_grp * FI_BK + rcol] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < FI_BK) {
                float tot = sm.part_s[tid] + sm.part_s[FI_BK + tid] + sm.part_s[2u * FI_BK + tid] + sm.part_s[3u * FI_BK + tid];
                sm.score_s[tid] = single_h ? tot : (sm.score_s[tid] + tot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        fi_push_1row<true>(sm.score_s, sm.col_id_s, c0, c_lim, n_cols, do_c, cfg, row_mem + ulong(cfg.topk), row_mem + f_stride + ulong(cfg.ctopk), sm.rx, sm.st, tid);
        fi_flush_row(row_mem, f_stride, cfg, do_c, f_flush, c_flush, sm.rx, sm.st, tid);
    }
    fi_finish_row(row_mem, f_stride, orow, cfg, do_c, fl.has_cand, sm.st, sm.rx, sm.u.pick, tid);
}

static inline FiDevB fi_dev_q(device const uchar *q_buf, uint row, uint nrows) {
    ulong elem = ulong(row) * ulong(FI_GH) * ulong(FI_D);
    return FiDevB(
        (device bfloat *)(q_buf + (elem << 1ul)),
        dextents<int32_t, 2>(int(FI_D), int(nrows * FI_GH)),
        array<int32_t, 2>({1, int(FI_D)}));
}

static inline float fi_reduce_pair16(threadgroup const float *s_s, uint red_base) {
    float acc = 0.0f;
    #pragma unroll
    for (uint dh = 0u; dh < 16u; dh++) acc += s_s[red_base + dh];
    return acc + simd_shuffle_down(acc, 1u);
}

static inline uint fi_flush_thresh(uint cap) {
    return (cap > FI_BK) ? (cap - FI_BK) : 1u;
}

static inline FiTgB fi_tg_k(threadgroup bfloat *k_s) {
    return FiTgB(k_s, dextents<int32_t, 2>(int(FI_D), int(FI_BK)), array<int32_t, 2>({1, int(FI_STRIDE)}));
}

static inline void fi_stage_k_tile(
    thread const FiBufs &b, threadgroup bfloat *k_s, uint s, uint c0, uint c_lim,
    thread const FiFlags &fl, constant FiCfg &cfg, uint tid) {
    uint kr = tid >> 2u, kt = tid & 3u, cc = c0 + kr;
    fi_load_k_row(b, k_s, s, cc, cc < c_lim, fl, cfg, kr, kt);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint NROW, typename CT>
static inline void fi_ct_to_scores(
    thread CT &s_ct, threadgroup float *s_s, threadgroup const float *w_s,
    threadgroup float *score_s, uint r_base, uint tid) {
    #pragma unroll
    for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
        if (!s_ct.is_valid_element(i)) continue;
        auto pos = s_ct.get_multidimensional_index(i);
        uint m_row = uint(pos[1]);
        uint r_rel = (m_row >> 5u) - r_base;
        if (r_rel >= NROW) continue;
        float dot = s_ct[i];
        float weighted = 0.0f;
        if (dot > 0.0f) weighted = dot * w_s[m_row];
        s_s[(r_rel * FI_BK + uint(pos[0])) * FI_S_STRIDE + (m_row & 31u)] = weighted;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pair = tid >> 1u, half_h = tid & 1u;
    if (pair < NROW * FI_BK) {
        float tot = fi_reduce_pair16(s_s, pair * FI_S_STRIDE + half_h * 16u);
        if (half_h == 0u) score_s[r_base * FI_BK + pair] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void fi_bq4_single(
    thread const FiBufs &b, device ulong *row_mem, constant FiCfg &cfg, thread const FiFlags &fl,
    uint live_ctx, uint row, uint c_begin, uint c_end, threadgroup FiSmemBq4 &sm, uint tid) {
    uint out_w = cfg.topk + cfg.ctopk, s = 0u, klen = 0u;
    device uint *orow = b.out + ulong(row) * ulong(out_w);
    ulong f_stride = fi_f_stride(cfg);
    bool do_c = (cfg.ctopk > 0u);
    fi_init_row_mem(row_mem, f_stride, cfg, do_c, tid);
    if (!fi_row_klen(b, cfg, fl, live_ctx, row, s, klen)) {
        if (cfg.splits == 1u) fi_fill_empty(orow, out_w, tid);
        return;
    }
    klen = min(klen, cfg.max_cols);
    uint c_lim = min(c_end, klen);
    if (c_lim <= c_begin) {
        if (cfg.splits == 1u) fi_fill_empty(orow, out_w, tid);
        return;
    }
    if (tid < FI_GH) sm.w_s[tid] = fi_load_w(b.w, ulong(row) * ulong(FI_GH) + ulong(tid), fl.w_bf16);
    if (tid == 0u) fi_reset_state(sm.st[0], do_c, c_begin, cfg.bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk1_desc = matmul2d_descriptor(
        int(FI_GH), int(FI_BK), int(FI_D), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<qk1_desc, execution_simdgroups<FI_SGS>> qk1_op;
    auto s1_ct = qk1_op.get_destination_cooperative_tensor<FiDevB, FiTgB, float>();
    FiDevB tq1 = fi_dev_q(b.q, row, 1u);
    FiTgB tk = fi_tg_k(sm.u.k_s);
    uint f_flush = fi_flush_thresh(cfg.f_cap), c_flush = fi_flush_thresh(cfg.c_cap);

    for (uint c0 = c_begin; c0 < c_lim; c0 += FI_BK) {
        fi_stage_k_tile(b, sm.u.k_s, s, c0, c_lim, fl, cfg, tid);
        qk1_op.run(tq1, tk, s1_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fi_ct_to_scores<1u>(s1_ct, sm.u.s_s, sm.w_s, sm.score_s, 0u, tid);
        fi_push_1row<false>(
            sm.score_s, nullptr, c0, c_lim, klen, do_c, cfg,
            row_mem + ulong(cfg.topk), row_mem + f_stride + ulong(cfg.ctopk), sm.rx, sm.st[0], tid);
        fi_flush_row(row_mem, f_stride, cfg, do_c, f_flush, c_flush, sm.rx, sm.st[0], tid);
    }
    fi_finish_row(row_mem, f_stride, orow, cfg, do_c, false, sm.st[0], sm.rx, sm.u.pick, tid);
}

static inline void fi_bq4_group(
    thread const FiBufs &b, device ulong *slot_mem, ulong row_stride, constant FiCfg &cfg,
    uint live_rows, uint live_ctx, uint r0, uint c_begin, uint c_end,
    threadgroup FiSmemBq4 &sm, uint tid) {
    FiFlags fl = fi_flags(cfg.flags);
    uint nq = min(4u, live_rows - r0), s0 = 0u, klen_max = 0u;
    bool all_fast = (nq == 4u) && (fl.ragged || live_ctx > 0u);
    if (all_fast) {
        #pragma unroll
        for (uint r = 0u; r < 4u; r++) {
            uint row = r0 + r;
            uint s = fl.ragged ? b.slots[row] : (row / live_ctx);
            uint p = fl.ragged ? b.pos[row] : (row % live_ctx);
            if (r == 0u) s0 = s;
            if (s >= cfg.seqs || p >= live_ctx || s != s0) all_fast = false;
            klen_max = max(klen_max, min((p + 1u) / cfg.ratio, cfg.max_cols));
        }
    }
    if (!all_fast) {
        for (uint r = 0u; r < nq; r++) {
            fi_bq4_single(
                b, slot_mem + ulong(r) * row_stride, cfg, fl, live_ctx, r0 + r, c_begin, c_end, sm, tid);
        }
        return;
    }

    ulong f_stride = fi_f_stride(cfg);
    bool do_c = (cfg.ctopk > 0u);
    uint out_w = cfg.topk + cfg.ctopk;
    for (uint r = 0u; r < 4u; r++) fi_init_row_mem(slot_mem + ulong(r) * row_stride, f_stride, cfg, do_c, tid);
    uint c_lim_max = min(c_end, klen_max);
    if (c_lim_max <= c_begin) {
        if (cfg.splits == 1u) {
            for (uint r = 0u; r < 4u; r++) fi_fill_empty(b.out + ulong(r0 + r) * ulong(out_w), out_w, tid);
        }
        return;
    }

    if (tid < 4u * FI_GH) {
        sm.w_s[tid] = fi_load_w(b.w, ulong(r0 + (tid >> 5u)) * ulong(FI_GH) + ulong(tid & 31u), fl.w_bf16);
    }
    if (tid < 4u) {
        uint row = r0 + tid;
        uint p = fl.ragged ? b.pos[row] : (row % live_ctx);
        uint kl = min((p + 1u) / cfg.ratio, cfg.max_cols);
        sm.klen[tid] = kl;
        sm.my_end[tid] = min(c_end, kl);
        fi_reset_state(sm.st[tid], do_c, c_begin, cfg.bs);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(
        int(4u * FI_GH), int(FI_BK), int(FI_D), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<FI_SGS>> qk_op;
    auto s_ct = qk_op.get_destination_cooperative_tensor<FiDevB, FiTgB, float>();
    FiDevB tq = fi_dev_q(b.q, r0, 4u);
    FiTgB tk = fi_tg_k(sm.u.k_s);
    uint my_r = tid >> 6u, my_c = tid & 63u;
    uint f_flush = fi_flush_thresh(cfg.f_cap), c_flush = fi_flush_thresh(cfg.c_cap);

    for (uint c0 = c_begin; c0 < c_lim_max; c0 += FI_BK) {
        fi_stage_k_tile(b, sm.u.k_s, s0, c0, c_lim_max, fl, cfg, tid);
        qk_op.run(tq, tk, s_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint pass = 0u; pass < 2u; pass++) {
            fi_ct_to_scores<2u>(s_ct, sm.u.s_s, sm.w_s, sm.score_s, pass * 2u, tid);
        }

        if (cfg.topk > 0u) {
            uint col = c0 + my_c;
            float v = sm.score_s[tid];
            ulong kv = FI_SENT;
            bool hit = false;
            if (col < sm.my_end[my_r] && fi_valid(v)) {
                kv = (ulong(~fi_key(v)) << 32ul) | ulong(col);
                hit = (kv < sm.st[my_r].f_cut);
            }
            fi_push4_surv(hit, kv, slot_mem, row_stride, ulong(cfg.topk), sm.st, true, sm.rx, tid);
        }
        if (do_c) {
            if (cfg.bs == 8u || cfg.bs == 1u) {
                ulong bkv = FI_SENT;
                bool bhit = fi_coarse_lane(sm.score_s[tid], c0, my_c, sm.my_end[my_r], sm.klen[my_r], cfg.bs, sm.st[my_r].c_cut, bkv);
                fi_push4_surv(bhit, bkv, slot_mem, row_stride, f_stride + ulong(cfg.ctopk), sm.st, false, sm.rx, tid);
            } else {
                if (tid < 4u && c0 < sm.my_end[tid]) {
                    device ulong *cs = slot_mem + ulong(tid) * row_stride + f_stride + ulong(cfg.ctopk);
                    fi_push_coarse_gen(sm.score_s + tid * FI_BK, c0, sm.my_end[tid], sm.klen[tid], cfg.bs, sm.st[tid], cs);
                }
                threadgroup_barrier(mem_flags::mem_device);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint r = 0u; r < 4u; r++) {
            fi_flush_row(slot_mem + ulong(r) * row_stride, f_stride, cfg, do_c, f_flush, c_flush, sm.rx, sm.st[r], tid);
        }
    }
    for (uint r = 0u; r < 4u; r++) {
        fi_finish_row(slot_mem + ulong(r) * row_stride, f_stride, b.out + ulong(r0 + r) * ulong(out_w), cfg, do_c, false, sm.st[r], sm.rx, sm.u.pick, tid);
    }
}

#define FI_KERNEL_ARGS                                                                        \
    device const uchar *q_buf [[buffer(0)]], device const uchar *w_buf [[buffer(1)]],         \
    device const uchar *k_buf [[buffer(2)]], device const uint *cand [[buffer(3)]],           \
    device const uint *slots [[buffer(4)]], device const uint *positions [[buffer(5)]],       \
    device const uint *page_table [[buffer(6)]], device uint *out [[buffer(7)]],              \
    device ulong *scratch [[buffer(8)]], constant uint &live_rows [[buffer(9)]],              \
    constant uint &live_ctx [[buffer(10)]], constant FiCfg &cfg [[buffer(11)]],               \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

kernel void ds_idx_fused_bq1(FI_KERNEL_ARGS) {
    threadgroup FiSmemBq1 sm;
    FiBufs b = {q_buf, w_buf, k_buf, cand, slots, positions, page_table, out, scratch};
    if (cfg.mode == 1u) { fi_merge_splits(b, cfg, live_rows, live_ctx, 1u, sm.rx, sm.u.pick, tg.x, tid); return; }
    ulong row_stride = fi_row_stride(cfg, (cfg.flags & 2u) != 0u);
    if (cfg.splits == 1u) {
        device ulong *rm = scratch + ulong(tg.x) * row_stride;
        for (uint row = tg.x; row < live_rows; row += cfg.workers) fi_bq1_row(b, rm, cfg, live_ctx, row, 0u, cfg.max_cols, sm, tid);
        return;
    }
    if (tg.x >= live_rows || tg.y >= cfg.splits) return;
    uint c0 = tg.y * cfg.cols_per_split, c1 = min(c0 + cfg.cols_per_split, cfg.max_cols);
    fi_bq1_row(b, scratch + (ulong(tg.x) * ulong(cfg.splits) + ulong(tg.y)) * row_stride, cfg, live_ctx, tg.x, c0, c1, sm, tid);
}

kernel void ds_idx_fused_bq4(FI_KERNEL_ARGS) {
    threadgroup FiSmemBq4 sm;
    FiBufs b = {q_buf, w_buf, k_buf, cand, slots, positions, page_table, out, scratch};
    if (cfg.mode == 1u) { fi_merge_splits(b, cfg, live_rows, live_ctx, 4u, sm.rx, sm.u.pick, tg.x, tid); return; }
    ulong row_stride = fi_row_stride(cfg, false);
    uint live_groups = (live_rows + 3u) >> 2u;
    if (cfg.splits == 1u) {
        device ulong *smem = scratch + ulong(tg.x) * 4ul * row_stride;
        for (uint g = tg.x; g < live_groups; g += cfg.workers) fi_bq4_group(b, smem, row_stride, cfg, live_rows, live_ctx, g * 4u, 0u, cfg.max_cols, sm, tid);
        return;
    }
    if (tg.x >= live_groups || tg.y >= cfg.splits) return;
    uint c0 = tg.y * cfg.cols_per_split, c1 = min(c0 + cfg.cols_per_split, cfg.max_cols);
    ulong sb = (ulong(tg.x) * ulong(cfg.splits) + ulong(tg.y)) * 4ul;
    fi_bq4_group(b, scratch + sb * row_stride, row_stride, cfg, live_rows, live_ctx, tg.x * 4u, c0, c1, sm, tid);
}
