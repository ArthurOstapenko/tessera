// WY GDN (16-col) and Mamba-2 SSD (32-col) Tensor Core kernels.

#include "delta_tree_wy_common.cuh"

#if defined(TESSERA_CUDA)

namespace {

constexpr u32 SSD_VTILE = 32u;

// 32-row WY shared workspace (32,768 B, 3 CTAs/SM).
struct alignas(16) TwySmem {
    u32 buf_k[TWY_CHUNK][TWY_STRIDE_K];
    union {
        u32 buf_q[TWY_CHUNK][TWY_STRIDE_K];
        struct { float rhs[TWY_CHUNK][16]; union { float pad[TWY_CHUNK][16]; u32 v_bf[TWY_CHUNK][16]; u32 row_save[TWY_CHUNK]; }; u32 u_hilo[2][32][TWY_STRIDE_U]; } solve;
        struct { float q[TWY_DK], k[TWY_DK], v[32], pred[4][32], out[4][32]; } seq;
    } work_a;
    union {
        struct { float L[TWY_CHUNK][TWY_CHUNK]; union { float CQ[TWY_CHUNK][TWY_CHUNK]; u32 CQ_u[TWY_CHUNK][TWY_CHUNK]; }; } tri;
        u32 kdec_hi[TWY_DK][TWY_STRIDE_U];
    } work_lcq;
    union {
        u32 buf_s[2][16][TWY_STRIDE_K], kdec_lo[TWY_DK][TWY_STRIDE_U];
        struct { u32 l_hi[TWY_CHUNK][TWY_STRIDE_U], l_lo[TWY_CHUNK][TWY_STRIDE_U], cq_bf[TWY_CHUNK][TWY_STRIDE_U]; union { u32 rhs_hilo[2][16][TWY_STRIDE_U]; u32 cq_lo[TWY_CHUNK][TWY_STRIDE_U]; }; } tc;
    } wb;
};
static_assert(sizeof(TwySmem) == 32768u, "TwySmem size");
// 32-row, 32-col Mamba-2 SSD shared workspace (29,360 B).
struct alignas(16) SsdSmem {
    u32 row_idx[TWY_CHUNK], meta[12], buf_k[TWY_CHUNK][TWY_STRIDE_K], buf_q[TWY_CHUNK][TWY_STRIDE_K];
    union { u32 buf_s[SSD_VTILE][TWY_STRIDE_K], kdec[TWY_DK][TWY_STRIDE_U]; struct { float q[TWY_DK], k[TWY_DK], v[SSD_VTILE], out[4][SSD_VTILE]; } seq; } wb;
    u32 cq_bf[TWY_CHUNK][TWY_STRIDE_U], u_bf[SSD_VTILE][TWY_STRIDE_U]; float aux[4][TWY_CHUNK];
};
static_assert(sizeof(SsdSmem) == 29360u, "SsdSmem size");
// Compact 32-row WY commit workspace (21,168 B).
struct alignas(16) TwyCommitSmem {
    u32 row_idx[TWY_CHUNK], meta[12]; float aux[4][TWY_CHUNK]; union { u32 buf_k[TWY_CHUNK][TWY_STRIDE_K]; u32 vd_u_hilo[2][32][TWY_STRIDE_U]; };
    union {
        u32 buf_s[2][16][TWY_STRIDE_K];
        struct { u32 l_hi[TWY_CHUNK][TWY_STRIDE_U], l_lo[TWY_CHUNK][TWY_STRIDE_U], rhs_hilo[2][16][TWY_STRIDE_U]; union { float rhs[TWY_CHUNK][16]; u32 v_bf[TWY_CHUNK][16]; }; } tc;
        struct { u32 hi[TWY_DK][8], lo[TWY_DK][8]; } kdec;
        struct { float k[TWY_DK], v[32], pred[4][32]; } seq;
    } wb;
    union { float L[TWY_CHUNK][TWY_CHUNK]; u32 u_hilo[2][32][TWY_STRIDE_U]; } lu;
};
static_assert(sizeof(TwyCommitSmem) == 21168u, "TwyCommitSmem size");
// Vector-decay WY shared workspaces (49,152 B peek, 37,552 B commit).
struct alignas(16) TwyVdSmem { TwySmem base; float c_cum[TWY_CHUNK][TWY_DK]; };
static_assert(sizeof(TwyVdSmem) == 49152u, "TwyVdSmem size");
struct alignas(16) TwyVdCommitSmem { TwyCommitSmem base; float c_cum[TWY_CHUNK][TWY_DK]; };
static_assert(sizeof(TwyVdCommitSmem) == 37552u, "TwyVdCommitSmem size");
template <bool C, bool VD = false> struct TwySmemSel { using type = TwySmem; };
template <> struct TwySmemSel<true, false> { using type = TwyCommitSmem; };
template <> struct TwySmemSel<false, true> { using type = TwyVdSmem; };
template <> struct TwySmemSel<true, true> { using type = TwyVdCommitSmem; };
TESSERA_FN TwySmem& twy_base(TwySmem& s) { return s; }
TESSERA_FN TwyCommitSmem& twy_base(TwyCommitSmem& s) { return s; }
TESSERA_FN TwySmem& twy_base(TwyVdSmem& s) { return s.base; }
TESSERA_FN TwyCommitSmem& twy_base(TwyVdCommitSmem& s) { return s.base; }
TESSERA_FN float* twy_c_cum(TwySmem&) { return nullptr; }
TESSERA_FN float* twy_c_cum(TwyCommitSmem&) { return nullptr; }
TESSERA_FN float* twy_c_cum(TwyVdSmem& s) { return s.c_cum[0]; }
TESSERA_FN float* twy_c_cum(TwyVdCommitSmem& s) { return s.c_cum[0]; }
TESSERA_FN float& twy_aux(TwySmem& sm, u32 b, u32 i) { return sm.work_lcq.tri.CQ[(b << 1u) + (i >> 4u)][16u + (i & 15u)]; }
TESSERA_FN float& twy_aux(SsdSmem& sm, u32 b, u32 i) { return sm.aux[b][i]; }
TESSERA_FN float& twy_aux(TwyCommitSmem& sm, u32 b, u32 i) { return sm.aux[b][i]; }
TESSERA_FN u32& twy_row(TwySmem& sm, u32 i) { return sm.work_lcq.tri.CQ_u[8u + (i >> 4u)][16u + (i & 15u)]; }
TESSERA_FN u32 twy_row(const TwySmem& sm, u32 i) { return sm.work_lcq.tri.CQ_u[8u + (i >> 4u)][16u + (i & 15u)]; }
TESSERA_FN u32& twy_row(SsdSmem& sm, u32 i) { return sm.row_idx[i]; }
TESSERA_FN u32 twy_row(const SsdSmem& sm, u32 i) { return sm.row_idx[i]; }
TESSERA_FN u32& twy_row(TwyCommitSmem& sm, u32 i) { return sm.row_idx[i]; }
TESSERA_FN u32 twy_row(const TwyCommitSmem& sm, u32 i) { return sm.row_idx[i]; }
TESSERA_FN u32* twy_meta(TwySmem& sm) { return &sm.work_lcq.tri.CQ_u[10u][16u]; }
TESSERA_FN u32* twy_meta(SsdSmem& sm) { return sm.meta; }
TESSERA_FN u32* twy_meta(TwyCommitSmem& sm) { return sm.meta; }
TESSERA_FN auto twy_mat_l(TwySmem& sm) -> float (&)[TWY_CHUNK][TWY_CHUNK] { return sm.work_lcq.tri.L; }
TESSERA_FN auto twy_mat_l(TwyCommitSmem& sm) -> float (&)[TWY_CHUNK][TWY_CHUNK] { return sm.lu.L; }
TESSERA_FN auto twy_rhs(TwySmem& sm) -> float (&)[TWY_CHUNK][16] { return sm.work_a.solve.rhs; }
TESSERA_FN auto twy_rhs(TwyCommitSmem& sm) -> float (&)[TWY_CHUNK][16] { return sm.wb.tc.rhs; }
TESSERA_FN auto twy_u_hilo(TwyVdSmem& sm) -> u32 (&)[2][32][TWY_STRIDE_U] { return sm.base.work_a.solve.u_hilo; }
TESSERA_FN auto twy_u_hilo(TwyCommitSmem& sm) -> u32 (&)[2][32][TWY_STRIDE_U] { return sm.lu.u_hilo; }
TESSERA_FN auto twy_u_hilo(TwyVdCommitSmem& sm) -> u32 (&)[2][32][TWY_STRIDE_U] { return sm.base.vd_u_hilo; }
TESSERA_FN auto twy_seq(TwySmem& sm) -> decltype(sm.work_a.seq)& { return sm.work_a.seq; }
TESSERA_FN auto twy_seq(TwyCommitSmem& sm) -> decltype(sm.wb.seq)& { return sm.wb.seq; }
TESSERA_FN float* twy_stage0(TwySmem& sm) { return reinterpret_cast<float*>(&sm.buf_k[0][0]); }
TESSERA_FN float* twy_stage0(TwyCommitSmem& sm) { return reinterpret_cast<float*>(&sm.buf_k[0][0]); }
TESSERA_FN float* twy_stage0(SsdSmem& sm) { return reinterpret_cast<float*>(&sm.buf_k[0][0]); }
TESSERA_FN float* twy_stage(TwySmem& sm) { return reinterpret_cast<float*>(&sm.wb.buf_s[0][0][0]); }
TESSERA_FN float* twy_stage(TwyCommitSmem& sm) { return reinterpret_cast<float*>(&sm.wb.buf_s[0][0][0]); }
TESSERA_FN float* twy_stage(SsdSmem& sm) { return reinterpret_cast<float*>(&sm.wb.buf_s[0][0]); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

template <typename Smem> TESSERA_FN void twy_scan_chunk(const u32* slots, const u32* positions, u32 rows, u32 s, Smem& sm, u32 cursor, u32 l_loaded, u32 l_prev, u32 warp, u32 lane) {
    u32* meta = twy_meta(sm);
    if (warp == 0u) {
        bool fast = false;
        u32 rem = min(TWY_CHUNK, rows - cursor);
        if (rem > 0u) {
            bool in = (lane < rem); u32 sl = in ? slots[cursor + lane] : s, po = in ? positions[cursor + lane] : 0u;
            u32 prev_po = __shfl_up_sync(0xFFFFFFFFu, po, 1);
            if (__all_sync(0xFFFFFFFFu, (!in || ((sl == s) && (lane == 0u ? (l_loaded == 0u || (po != 0u && po != l_prev)) : (po != 0u && po != prev_po)))) ? 1 : 0)) {
                if (in) twy_row(sm, lane) = cursor + lane;
                if (lane == rem - 1u) meta[4] = po;
                if (lane == 0u) { meta[0] = rem; meta[1] = cursor + rem; meta[2] = (l_loaded == 0u) ? ((po == 0u) ? 2u : 1u) : 0u; meta[3] = 0xFFFFFFFFu; }
                fast = true;
            }
        }
        if (!fast) {
            u32 c = 0u, cur = cursor, act = 0u, ld = l_loaded, pv = l_prev, l_dup = 0xFFFFFFFFu;
            while (cur < rows && c < TWY_CHUNK) {
                u32 base = cur, idx = base + lane; bool hit = (idx < rows) && (slots[idx] == s);
                u32 m = __ballot_sync(0xFFFFFFFFu, hit);
                if (m == 0u) { cur = (base + 32u < rows) ? (base + 32u) : rows; continue; }
                u32 pl = hit ? positions[idx] : 0u; bool stop = false;
                while (m != 0u && c < TWY_CHUNK) {
                    u32 bit = u32(__ffs(int(m)) - 1); m &= m - 1u; u32 r = base + bit, po = __shfl_sync(0xFFFFFFFFu, pl, int(bit));
                    if (ld == 0u) { ld = 1u; act = (po == 0u) ? 2u : 1u; }
                    else if (po == pv) { if (c > 0u) { cur = r; stop = true; break; } l_dup = r; cur = r + 1u; stop = true; break; }
                    else if (po == 0u) { if (c > 0u) { cur = r; stop = true; break; } act = 2u; }
                    if (lane == 0u) twy_row(sm, c) = r; c++; cur = r + 1u; pv = po;
                }
                if (stop) break;
                if (m == 0u && c < TWY_CHUNK) cur = (base + 32u < rows) ? (base + 32u) : rows;
            }
            if (lane == 0u) { meta[0] = c; meta[1] = cur; meta[2] = act; meta[3] = l_dup; meta[4] = pv; }
        }
    }
    __syncthreads();
}
TESSERA_FN void twy_copy_dup(void* out, u32 dup_r, u32 pr, u32 heads, u32 h, u32 width, u32 v_base, u32 vtile, u32 o_fmt, u32 tid) { if (tid < vtile && v_base + tid < width) twy_copy_io(out, (u64(dup_r) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid), (pr != 0xFFFFFFFFu) ? ((u64(pr) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid)) : 0ull, pr != 0xFFFFFFFFu, o_fmt); __syncthreads(); }
template <typename Smem> struct TwySmemRow {
    const Smem& sm;
    TESSERA_FN u32 operator()(u32 r) const { return twy_row(sm, r); }
};
template <typename Smem> TESSERA_FN TwySmemRow<Smem> twy_row_fn(const Smem& sm) { return TwySmemRow<Smem>{sm}; }
template <bool CHECK_Q, bool LOAD_Q = true, bool HALF_SHORT = !LOAD_Q, typename Smem> TESSERA_FN bool twy_load_qk(u32 buf_k[TWY_CHUNK][TWY_STRIDE_K], u32 buf_q[TWY_CHUNK][TWY_STRIDE_K], const Smem& sm, const void* q, const void* k, u32 kv_heads, u32 kh, u32 cnt, u32 q_fmt, u32 k_fmt, bool bf16_u4, bool f32_f4, u32 tid, u32 klim, float flim) {
    return twy_load_qk_rows<CHECK_Q, LOAD_Q, true, HALF_SHORT>(buf_k, buf_q, TwySmemRow<Smem>{sm}, q, k, kv_heads, kh, cnt, q_fmt, k_fmt, bf16_u4, f32_f4, tid, klim, flim);
}

template <bool DUAL = true> TESSERA_FN void twy_gemm_kk_qk_k64(float kk[2][4], float qk[2][4], u32 a_k, u32 a_q, u32 mb, u32 nb, u32 s0 = 0u, u32 s1 = 8u) {
    u32 lane = threadIdx.x & 31u, ar = mb + (lane & 15u), br = nb + (((lane >> 4u) << 3u) | (lane & 7u));
    u32 ak_row = a_k + (ar << 8u), aq_row = a_q + (ar << 8u), bk_row = a_k + (br << 8u), a_sw = ar & 7u, b_sw = br & 7u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
#pragma unroll 1
    for (u32 step = s0; step < s1; step++) {
        u32 ka[4], kb[4], a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u, b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        twy_ldm4(kb, bk_row + b_off); twy_ldm4(ka, ak_row + a_off); twy_mma(kk[0], ka, kb); twy_mma(kk[1], ka, kb + 2u);
        if constexpr (DUAL) { u32 qa[4]; twy_ldm4(qa, aq_row + a_off); twy_mma(qk[0], qa, kb); twy_mma(qk[1], qa, kb + 2u); }
    }
}
template <bool SSD, bool COMMIT, u32 VTILE, u32 NT, bool VEC_DECAY = false, bool ORDERED = false, typename SeqS> TESSERA_FN void twy_seq_step(SeqS& seq, float s_reg[2][NT][4], const void* q, const void* k, const void* v, const void* decay, const void* rate, void* out, float scale, u32 heads, u32 kv_heads, u32 width, u32 h, u32 kh, u32 v_base, u32 row, u32 io_mask, u32 tid, u32 warp, u32 g, u32 t, float* g_buf = nullptr) {
    u32 q_fmt = io_mask & 3u, k_fmt = (io_mask >> 2u) & 3u, v_fmt = (io_mask >> 4u) & 3u, g_fmt = (io_mask >> 6u) & 3u, r_fmt = (io_mask >> 8u) & 3u, o_fmt = (io_mask >> 10u) & 3u;
    if constexpr (ORDERED) {
        u64 rh = u64(row) * u64(heads) + u64(h), kq = (u64(row) * u64(kv_heads) + u64(kh)) * u64(TWY_DK) + u64(tid);
        float fade = VEC_DECAY ? 1.0f : expf(twy_load_io(decay, rh, g_fmt)), bv = twy_load_io(rate, rh, r_fmt);
        if constexpr (VEC_DECAY) g_buf[tid] = expf(twy_load_io(decay, rh * u64(TWY_DK) + u64(tid), g_fmt));
        if constexpr (!COMMIT) seq.q[tid] = __fmul_rn(twy_load_io(q, kq, q_fmt), scale); seq.k[tid] = twy_load_io(k, kq, k_fmt);
        if (tid < VTILE) seq.v[tid] = (v_base + tid < width) ? twy_load_io(v, rh * u64(width) + u64(v_base + tid), v_fmt) : 0.0f;
        __syncthreads(); float* col = &seq.pred[0][0];
#pragma unroll
        for (u32 j = 0u; j < VTILE; j++) {
            if (v_base + j >= width) continue; u32 ni = j >> 3u, tsel = (j >> 1u) & 3u, odd = j & 1u;
            if (t == tsel) for (u32 mi = 0u; mi < 2u; mi++) { u32 a0 = (warp << 5u) + (mi << 4u) + g, a1 = a0 + 8u; col[a0] = __fmul_rn(s_reg[mi][ni][odd ? 1u : 0u], VEC_DECAY ? g_buf[a0] : fade); col[a1] = __fmul_rn(s_reg[mi][ni][odd ? 3u : 2u], VEC_DECAY ? g_buf[a1] : fade); }
            __syncthreads();
            if (tid == 0u) { float pred = 0.0f;
#pragma unroll 1
                for (u32 i = 0u; i < TWY_DK; i++) pred = __fadd_rn(pred, __fmul_rn(col[i], seq.k[i])); float delta = __fmul_rn(__fsub_rn(seq.v[j], pred), bv);
#pragma unroll 1
                for (u32 i = 0u; i < TWY_DK; i++) col[i] = __fadd_rn(col[i], __fmul_rn(seq.k[i], delta)); if constexpr (!COMMIT) { float acc = 0.0f;
#pragma unroll 1
                for (u32 i = 0u; i < TWY_DK; i++) acc = __fadd_rn(acc, __fmul_rn(col[i], seq.q[i])); twy_store_io(out, rh * u64(width) + u64(v_base + j), acc, o_fmt); } }
            __syncthreads(); if (t == tsel) for (u32 mi = 0u; mi < 2u; mi++) { u32 a0 = (warp << 5u) + (mi << 4u) + g, a1 = a0 + 8u; s_reg[mi][ni][odd ? 1u : 0u] = col[a0]; s_reg[mi][ni][odd ? 3u : 2u] = col[a1]; }
            __syncthreads();
        }
        return;
    }
    u64 rh = u64(row) * u64(heads) + u64(h), kq = (u64(row) * u64(kv_heads) + u64(kh)) * u64(TWY_DK) + u64(tid);
    float fade = VEC_DECAY ? 1.0f : expf(twy_load_io(decay, rh, g_fmt)), bv = twy_load_io(rate, rh, r_fmt);
    if constexpr (VEC_DECAY) g_buf[tid] = expf(twy_load_io(decay, rh * u64(TWY_DK) + u64(tid), g_fmt));
    if constexpr (!COMMIT) seq.q[tid] = twy_load_io(q, kq, q_fmt);
    seq.k[tid] = twy_load_io(k, kq, k_fmt);
    if (tid < VTILE) seq.v[tid] = (v_base + tid < width) ? twy_load_io(v, rh * u64(width) + u64(v_base + tid), v_fmt) : 0.0f;
    __syncthreads();
    if constexpr (!SSD) {
#pragma unroll
        for (u32 ni = 0u; ni < NT; ni++) {
            u32 vl = (ni << 3u) + (t << 1u); float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) {
                u32 d0 = (warp << 5u) + (mi << 4u) + g; float k0 = seq.k[d0], k1 = seq.k[d0 + 8u];
                float f0 = VEC_DECAY ? g_buf[d0] : fade, f1 = VEC_DECAY ? g_buf[d0 + 8u] : fade;
                s_reg[mi][ni][0] *= f0; s_reg[mi][ni][1] *= f0; s_reg[mi][ni][2] *= f1; s_reg[mi][ni][3] *= f1;
                p0 = fmaf(s_reg[mi][ni][0], k0, fmaf(s_reg[mi][ni][2], k1, p0)); p1 = fmaf(s_reg[mi][ni][1], k0, fmaf(s_reg[mi][ni][3], k1, p1));
            }
            p0 = twy_reduce_g(p0); p1 = twy_reduce_g(p1);
            if (g == 0u) { seq.pred[warp][vl] = p0; seq.pred[warp][vl + 1u] = p1; }
        }
        __syncthreads();
    }
#pragma unroll
    for (u32 ni = 0u; ni < NT; ni++) {
        u32 vl = (ni << 3u) + (t << 1u); float d0v, d1v, o0 = 0.0f, o1 = 0.0f;
        if constexpr (SSD) { d0v = bv * seq.v[vl]; d1v = bv * seq.v[vl + 1u]; }
        else {
            float pr0 = seq.pred[0][vl] + seq.pred[1][vl] + seq.pred[2][vl] + seq.pred[3][vl];
            float pr1 = seq.pred[0][vl + 1u] + seq.pred[1][vl + 1u] + seq.pred[2][vl + 1u] + seq.pred[3][vl + 1u];
            d0v = bv * (seq.v[vl] - pr0); d1v = bv * (seq.v[vl + 1u] - pr1);
        }
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 d0 = (warp << 5u) + (mi << 4u) + g; float k0 = seq.k[d0], k1 = seq.k[d0 + 8u];
            if constexpr (SSD) { s_reg[mi][ni][0] *= fade; s_reg[mi][ni][1] *= fade; s_reg[mi][ni][2] *= fade; s_reg[mi][ni][3] *= fade; }
            s_reg[mi][ni][0] = fmaf(k0, d0v, s_reg[mi][ni][0]); s_reg[mi][ni][1] = fmaf(k0, d1v, s_reg[mi][ni][1]);
            s_reg[mi][ni][2] = fmaf(k1, d0v, s_reg[mi][ni][2]); s_reg[mi][ni][3] = fmaf(k1, d1v, s_reg[mi][ni][3]);
            if constexpr (!COMMIT) { float q0 = seq.q[d0], q1 = seq.q[d0 + 8u]; o0 = fmaf(s_reg[mi][ni][0], q0, fmaf(s_reg[mi][ni][2], q1, o0)); o1 = fmaf(s_reg[mi][ni][1], q0, fmaf(s_reg[mi][ni][3], q1, o1)); }
        }
        if constexpr (!COMMIT) { o0 = twy_reduce_g(o0); o1 = twy_reduce_g(o1); if (g == 0u) { seq.out[warp][vl] = o0; seq.out[warp][vl + 1u] = o1; } }
    }
    if constexpr (!COMMIT) {
        __syncthreads();
        if (tid < VTILE && v_base + tid < width) {
            float ov = seq.out[0][tid] + seq.out[1][tid] + seq.out[2][tid] + seq.out[3][tid];
            twy_store_io(out, rh * u64(width) + u64(v_base + tid), SSD ? ov : (ov * scale), o_fmt);
        }
    }
    __syncthreads();
}
TESSERA_FN bool twy_vd_ok(float x, float hi) { return (x == 0.0f) || (fabsf(x) >= 1e-18f && fabsf(x) <= hi); }
TESSERA_FN bool twy_vd_ucan(float u, float l1) { return !twy_vd_ok(u, 1e12f) || twy_vd_can(u, l1); }

// Chunked WY GDN kernel body.
struct TwyCtx { u32 s, h, kh, v_base, tid, warp, lane, g, t, wm, wn, q_fmt, k_fmt, v_fmt, g_fmt, r_fmt, o_fmt, loaded, prev_pos, prev_row, cursor, end_row, row_base, row_mask, pos_lane, fast_cnt; uint4 m; bool bf16_u4, f32_f4; u64 state_base; };
template <u32 VTILE, bool COMMIT = false, bool USE_S128 = false> TESSERA_FN bool twy_init_cta(TwyCtx& c, const void* q, const void* k, const u32* slots, const u32* positions, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 io_mask) {
    u32 v_tiles = (width + VTILE - 1u) / VTILE, v_tile = blockIdx.x % v_tiles, tmp = blockIdx.x / v_tiles;
    u32 rank = tmp / heads; c.h = tmp % heads; c.v_base = v_tile * VTILE; c.tid = threadIdx.x; c.warp = c.tid >> 5u; c.lane = c.tid & 31u;
    c.row_base = 0u; c.row_mask = 0u; c.pos_lane = 0u; c.fast_cnt = 0u;
    if (rows == 0u) return false;
    if (rows <= 32u) {
        if (!twy_find_slot(slots, positions, rows, seqs, rank, c.lane, c.s, c.row_mask, c.pos_lane)) return false;
        c.cursor = u32(__ffs(c.row_mask) - 1); c.end_row = 32u - u32(__clz(c.row_mask)); c.fast_cnt = u32(__popc(c.row_mask));
    } else {
        if (!twy_slot_wide(slots, rows, seqs, rank, c.lane, c.s)) return false;
        if (USE_S128 && rows <= 128u) { if (!twy_slot_128(slots, positions, rows, c.s, c.lane, c.m, c.cursor, c.end_row, c.fast_cnt, c.row_base, c.row_mask, c.pos_lane)) return false; }
        else { if (!twy_slot_bounds(slots, rows, c.s, c.tid, c.cursor, c.end_row)) return false; twy_slot_mask(slots, positions, c.s, c.cursor, c.end_row, c.lane, c.row_base, c.row_mask, c.pos_lane); if (c.row_mask != 0u) c.fast_cnt = u32(__popc(c.row_mask)); }
    }
    c.kh = c.h / (heads / kv_heads); c.g = c.lane >> 2u; c.t = c.lane & 3u; c.wm = c.warp >> 1u; c.wn = c.warp & 1u;
    c.q_fmt = io_mask & 3u; c.k_fmt = (io_mask >> 2u) & 3u; c.v_fmt = (io_mask >> 4u) & 3u; c.g_fmt = (io_mask >> 6u) & 3u; c.r_fmt = (io_mask >> 8u) & 3u; c.o_fmt = (io_mask >> 10u) & 3u;
    u64 qk_bits = COMMIT ? reinterpret_cast<u64>(k) : (reinterpret_cast<u64>(k) | reinterpret_cast<u64>(q));
    c.bf16_u4 = (c.k_fmt == 1u && (COMMIT || c.q_fmt == 1u) && (qk_bits & 15ull) == 0ull);
    c.f32_f4 = (c.k_fmt == 0u && (COMMIT || c.q_fmt == 0u) && (qk_bits & 15ull) == 0ull);
    c.state_base = (u64(c.s) * u64(heads) + u64(c.h)) * u64(TWY_DK) * u64(width) + u64(c.v_base);
    c.loaded = 0u; c.prev_pos = 0xFFFFFFFFu; c.prev_row = 0xFFFFFFFFu;
    return true;
}
template <u32 VTILE, u32 NT, bool COMMIT = false, typename Smem> TESSERA_FN u32 twy_fetch_chunk(TwyCtx& c, float s_reg[2][NT][4], const u32* slots, const u32* positions, const float* state, void* out, u32 heads, u32 width, u32 rows, Smem& sm, bool skip_scan = false) {
    if (!skip_scan) twy_scan_chunk(slots, positions, rows, c.s, sm, c.cursor, c.loaded, c.prev_pos, c.warp, c.lane);
    u32* meta = twy_meta(sm);
    u32 cnt = meta[0], next_cur = meta[1], action = meta[2], dup_r = meta[3], new_prev = meta[4];
    if (dup_r != 0xFFFFFFFFu) {
        if constexpr (COMMIT) { __syncthreads(); }
        else twy_copy_dup(out, dup_r, c.prev_row, heads, c.h, width, c.v_base, VTILE, c.o_fmt, c.tid);
        c.cursor = next_cur;
        return 0xFFFFFFFFu;
    }
    if (cnt == 0u) return 0u;
    c.loaded = 1u; c.prev_pos = new_prev; c.prev_row = twy_row(sm, cnt - 1u); c.cursor = next_cur;
    if (action == 2u) twy_zero_s<NT>(s_reg); else if (action == 1u) twy_load_s<NT>(s_reg, state, c.state_base, width, c.v_base, c.warp, c.g, c.t, twy_stage0(sm), twy_stage(sm));
    return cnt;
}
template <bool SSD, typename Smem> TESSERA_FN bool twy_scan_decay_rate(Smem& sm, const void* decay, const void* rate, u32 heads, u32 h, u32 cnt, u32 g_fmt, u32 r_fmt, u32 lane) {
    bool bad = false; float gv = 0.0f, bv = 0.0f;
    if (lane < cnt) {
        u64 rh = u64(twy_row(sm, lane)) * u64(heads) + u64(h);
        float raw_g = twy_load_io(decay, rh, g_fmt); bv = twy_load_io(rate, rh, r_fmt);
        if (!(raw_g <= 0.0f) || !(fabsf(bv) <= (SSD ? 1e4f : 16.0f))) bad = true;
        gv = fmaxf(fminf(raw_g, 0.0f), -88.0f);
    }
    twy_aux(sm, 1u, lane) = bv; float sc = gv;
#pragma unroll
    for (u32 off = 1u; off < TWY_CHUNK; off <<= 1u) { float up = __shfl_up_sync(0xFFFFFFFFu, sc, off); if (lane >= off) sc += up; }
    float gc_val = (lane < cnt) ? sc : 0.0f, gc_leaf = __shfl_sync(0xFFFFFFFFu, gc_val, cnt - 1u);
    float eg = (lane < cnt) ? __expf(gc_val) : 0.0f, cd = (lane < cnt) ? __expf(gc_leaf - gc_val) : 0.0f;
    twy_aux(sm, 0u, lane) = gc_val; twy_aux(sm, 2u, lane) = eg; twy_aux(sm, 3u, lane) = cd;
    if constexpr (!SSD) if (!(fabsf(eg) <= 64.0f && fabsf(cd) <= 64.0f)) bad = true;
    return bad;
}
template <bool VEC_DECAY = false, typename Smem> TESSERA_FN bool twy_rhs_row(Smem& sm, const void* v, u32 rr, u32 dr, u32 heads, u32 h, u32 width, u32 vb, u32 c0, u32 c1, u32 cnt, u32 v_fmt, float pk0, float pk1, float pa0 = 0.0f, float pa1 = 0.0f) {
    float br = twy_aux(sm, 1u, rr), eg = twy_aux(sm, 2u, rr), (&rhs)[TWY_CHUNK][16] = twy_rhs(sm); bool can = false;
    if (rr < cnt && vb + c1 < width) {
        u64 v_off = (u64(twy_row(sm, rr)) * u64(heads) + u64(h)) * u64(width) + u64(vb + c0);
        float2 vv = ((v_off & 1ull) == 0ull) ? twy_load_pair(v, v_off >> 1u, v_fmt) : make_float2(twy_load_io(v, v_off, v_fmt), twy_load_io(v, v_off + 1ull, v_fmt));
        float d0 = vv.x - eg * pk0, d1 = vv.y - eg * pk1; rhs[dr][c0] = br * d0; rhs[dr][c1] = br * d1;
        if constexpr (VEC_DECAY) if (br != 0.0f) can = twy_vd_can(pk0, pa0) || twy_vd_can(d0, fabsf(vv.x) + fmaxf(fabsf(pk0), pa0)) || twy_vd_can(pk1, pa1) || twy_vd_can(d1, fabsf(vv.y) + fmaxf(fabsf(pk1), pa1));
    } else {
        float v0 = (rr < cnt && vb + c0 < width) ? twy_load_io(v, (u64(twy_row(sm, rr)) * u64(heads) + u64(h)) * u64(width) + u64(vb + c0), v_fmt) : 0.0f, d0 = v0 - eg * pk0;
        rhs[dr][c0] = (rr < cnt && vb + c0 < width) ? (br * d0) : 0.0f; rhs[dr][c1] = 0.0f;
        if constexpr (VEC_DECAY) if (rr < cnt && vb + c0 < width && br != 0.0f) can = twy_vd_can(pk0, pa0) || twy_vd_can(d0, fabsf(v0) + fmaxf(fabsf(pk0), pa0));
    }
    return can;
}
template <bool COMMIT, typename Smem> TESSERA_FN void twy_tri_write(Smem& sm, u32 r0, u32 r1, u32 c0, u32 c1, u32 cnt, float gr0, float gr1, float br0, float br1, float k00, float k01, float k10, float k11, float q00, float q01, float q10, float q11, bool& bad) {
    float gc0 = twy_aux(sm, 0u, c0), gc1 = twy_aux(sm, 0u, c1);
    float e00 = (r0 < cnt && c0 <= r0) ? __expf(gr0 - gc0) : 0.0f, e01 = (r0 < cnt && c1 <= r0) ? __expf(gr0 - gc1) : 0.0f;
    float e10 = (r1 < cnt && c0 <= r1) ? __expf(gr1 - gc0) : 0.0f, e11 = (r1 < cnt && c1 <= r1) ? __expf(gr1 - gc1) : 0.0f;
    if (r0 < cnt && ((c0 == r0 && !(br0 * k00 >= -1.0f && br0 * k00 <= 2.0f)) || (c1 == r0 && !(br0 * k01 >= -1.0f && br0 * k01 <= 2.0f)))) bad = true;
    if (r1 < cnt && ((c0 == r1 && !(br1 * k10 >= -1.0f && br1 * k10 <= 2.0f)) || (c1 == r1 && !(br1 * k11 >= -1.0f && br1 * k11 <= 2.0f)))) bad = true;
    float l00 = (c0 < r0) ? (br0 * e00 * k00) : 0.0f, l01 = (c1 < r0) ? (br0 * e01 * k01) : 0.0f;
    float l10 = (c0 < r1) ? (br1 * e10 * k10) : 0.0f, l11 = (c1 < r1) ? (br1 * e11 * k11) : 0.0f;
    if (!(fabsf(l00) <= 4.0f && fabsf(l01) <= 4.0f && fabsf(l10) <= 4.0f && fabsf(l11) <= 4.0f)) bad = true;
    float (&L)[TWY_CHUNK][TWY_CHUNK] = twy_mat_l(sm);
    L[r0][twy_sw32(r0, c0)] = l00; L[r0][twy_sw32(r0, c1)] = l01; L[r1][twy_sw32(r1, c0)] = l10; L[r1][twy_sw32(r1, c1)] = l11;
    if constexpr (!COMMIT) {
        if (c0 <= r0) sm.work_lcq.tri.CQ[r0][twy_sw32(r0, c0)] = e00 * q00;
        if (c1 <= r0) sm.work_lcq.tri.CQ[r0][twy_sw32(r0, c1)] = e01 * q01;
        if (c0 <= r1) sm.work_lcq.tri.CQ[r1][twy_sw32(r1, c0)] = e10 * q10;
        if (c1 <= r1) sm.work_lcq.tri.CQ[r1][twy_sw32(r1, c1)] = e11 * q11;
    }
}

template <u32 NT> TESSERA_FN void twy_vd_init_s(float s_new[2][NT][4], float s_l1[2][NT][4], const float s_reg[2][NT][4], const float c_last[TWY_DK], u32 warp, u32 g) {
    for (u32 mi = 0u; mi < 2u; mi++) {
        u32 d0 = (warp << 5u) + (mi << 4u) + g; float f0 = __expf(c_last[d0]), f1 = __expf(c_last[d0 + 8u]);
        for (u32 ni = 0u; ni < NT; ni++) { s_new[mi][ni][0] = s_reg[mi][ni][0] * f0; s_new[mi][ni][1] = s_reg[mi][ni][1] * f0; s_new[mi][ni][2] = s_reg[mi][ni][2] * f1; s_new[mi][ni][3] = s_reg[mi][ni][3] * f1; for (u32 e = 0u; e < 4u; e++) s_l1[mi][ni][e] = fabsf(s_new[mi][ni][e]); }
    }
}
template <u32 NT> TESSERA_FN bool twy_vd_s_can(const float s_new[2][NT][4], const float s_l1[2][NT][4], u32 width, u32 v_base, u32 t) {
    bool can = false;
    for (u32 mi = 0u; mi < 2u; mi++) for (u32 ni = 0u; ni < NT; ni++) { u32 vl = (ni << 3u) + (t << 1u); if (v_base + vl < width) can |= twy_vd_can(s_new[mi][ni][0], s_l1[mi][ni][0]) || twy_vd_can(s_new[mi][ni][2], s_l1[mi][ni][2]); if (v_base + vl + 1u < width) can |= twy_vd_can(s_new[mi][ni][1], s_l1[mi][ni][1]) || twy_vd_can(s_new[mi][ni][3], s_l1[mi][ni][3]); }
    return can;
}
TESSERA_FN void twy_vd_kpair(const u32* row_idx, const float c_cum[TWY_CHUNK][TWY_DK], const void* k, u32 kv_heads, u32 kh, u32 cnt, u32 k_fmt, u32 a0, u32 a1, u32 dp, float& k00, float& k01, float& k10, float& k11) {
    u32 d0 = dp << 1u; k00 = k01 = k10 = k11 = 0.0f;
    if (a0 < cnt) { float2 kv = twy_load_pair(k, (u64(row_idx[a0]) * u64(kv_heads) + u64(kh)) * 64ull + u64(dp), k_fmt); k00 = kv.x * __expf(c_cum[cnt - 1u][d0] - c_cum[a0][d0]); k10 = kv.y * __expf(c_cum[cnt - 1u][d0 + 1u] - c_cum[a0][d0 + 1u]); }
    if (a1 < cnt) { float2 kv = twy_load_pair(k, (u64(row_idx[a1]) * u64(kv_heads) + u64(kh)) * 64ull + u64(dp), k_fmt); k01 = kv.x * __expf(c_cum[cnt - 1u][d0] - c_cum[a1][d0]); k11 = kv.y * __expf(c_cum[cnt - 1u][d0 + 1u] - c_cum[a1][d0 + 1u]); }
}
TESSERA_FN bool twy_vd_sok(float x, float e, float hi) { float xe = x * e; return (x == 0.0f) || (fabsf(x) >= 1e-18f && fabsf(x) <= hi && fabsf(xe) >= 1e-18f && fabsf(xe) <= hi); }
TESSERA_FN float twy_vd_dot_l1(const float (&m)[TWY_CHUNK][TWY_CHUNK], const float (&r)[TWY_CHUNK][16], u32 row, u32 rb, u32 col, float init) { float l1 = init; for (u32 j = 0u; j <= row; j++) l1 += fabsf(m[row][twy_sw32(row, j)] * r[rb + j][col]); return l1; }
template <bool COMMIT, bool TAKE_LO, typename Smem> TESSERA_FN bool twy_vd_pack_kq(Smem& sm, const float c_cum[TWY_CHUNK][TWY_DK], const void* q, const void* k, u32 kv_heads, u32 kh, u32 cnt, u32 q_fmt, u32 k_fmt, bool short_c, u32 tid) {
    bool bad = false;
#pragma unroll 1
    for (u32 it = 0u, nit = (COMMIT && short_c) ? 8u : 16u; it < nit; it++) {
        u32 lin = tid + (it << 7u), r = lin >> 6u, cu = lin & 63u;
        if (r < cnt) {
            u32 d0 = cu << 1u, sw = twy_sw64(r, cu), hi, lo;
            u64 pair = (u64(twy_row(sm, r)) * u64(kv_heads) + u64(kh)) * 64ull + u64(cu);
            float e0 = __expf(c_cum[r][d0]), e1 = __expf(c_cum[r][d0 + 1u]);
            float2 kv = twy_load_pair(k, pair, k_fmt);
            if constexpr (!TAKE_LO) { float el0 = __expf(c_cum[cnt - 1u][d0]), el1 = __expf(c_cum[cnt - 1u][d0 + 1u]); if (!twy_vd_sok(kv.x, el0, 64.0f) || !twy_vd_sok(kv.y, el1, 64.0f)) bad = true; }
            twy_pack_hilo(kv.x * e0, kv.y * e1, hi, lo); sm.buf_k[r][sw] = TAKE_LO ? lo : hi;
            if constexpr (!COMMIT) {
                float2 qv = twy_load_pair(q, pair, q_fmt);
                if constexpr (!TAKE_LO) if (!twy_vd_sok(qv.x, e0, 64.0f) || !twy_vd_sok(qv.y, e1, 64.0f)) bad = true;
                twy_pack_hilo(qv.x * e0, qv.y * e1, hi, lo); sm.work_a.buf_q[r][sw] = TAKE_LO ? lo : hi;
            }
        } else { u32 sw = twy_sw64(r, cu); sm.buf_k[r][sw] = 0u; if constexpr (!COMMIT) sm.work_a.buf_q[r][sw] = 0u; }
    }
    if constexpr (TAKE_LO) __syncthreads();
    return bad;
}
template <typename Smem> TESSERA_FN bool twy_scan_vd(Smem& sm, float c_cum[TWY_CHUNK][TWY_DK], const void* v, const void* decay, const void* rate, u32 heads, u32 h, u32 width, u32 v_base, u32 cnt, u32 v_fmt, u32 g_fmt, u32 r_fmt, u32 tid) {
    bool bad = false; float acc = 0.0f;
#pragma unroll 1
    for (u32 r = 0u; r < cnt; r++) {
        u64 rh = u64(twy_row(sm, r)) * u64(heads) + u64(h);
        float rg = twy_load_io(decay, rh * u64(TWY_DK) + u64(tid), g_fmt);
        if (!(rg >= -80.0f && rg <= 0.0f)) bad = true; else { acc += rg; if (!(acc >= -80.0f && acc <= 0.0f)) bad = true; }
        c_cum[r][tid] = acc;
        if (tid < TWY_VTILE && v_base + tid < width && !twy_vd_ok(twy_load_io(v, rh * u64(width) + u64(v_base + tid), v_fmt), 1e12f)) bad = true;
        if (tid == 0u) { float bv = twy_load_io(rate, rh, r_fmt); if (!twy_vd_ok(bv, 16.0f)) bad = true; twy_aux(sm, 1u, r) = bv; twy_aux(sm, 2u, r) = 1.0f; }
    }
    return bad;
}
template <bool COMMIT, typename Smem> TESSERA_FN bool twy_vd_tri(Smem& sm, const float c_cum[TWY_CHUNK][TWY_DK], const void* q, const void* k, u32 kv_heads, u32 kh, u32 cnt, u32 q_fmt, u32 k_fmt, u32 tid, u32 warp, u32 lane) {
    float (&L)[TWY_CHUNK][TWY_CHUNK] = twy_mat_l(sm);
#pragma unroll 1
    for (u32 it = 0u; it < 8u; it++) { u32 lin = tid + (it << 7u); L[lin >> 5u][lin & 31u] = 0.0f; }
    __syncthreads();
    bool bad = false; u32 p_idx = 0u;
    for (u32 r = 0u; r < cnt; r++) {
        float br = twy_aux(sm, 1u, r); u64 rb = (u64(twy_row(sm, r)) * u64(kv_heads) + u64(kh)) * 64ull;
        for (u32 j = 0u; j <= r; j++) {
            if ((p_idx++ & 3u) != warp) continue;
            float sk = 0.0f, ska = 0.0f, sq = 0.0f, sqa = 0.0f; u64 jb = (u64(twy_row(sm, j)) * u64(kv_heads) + u64(kh)) * 64ull;
#pragma unroll
            for (u32 half = 0u; half < 2u; half++) {
                u32 cu = (half << 5u) + lane, d0 = cu << 1u;
                float2 kr = twy_load_pair(k, rb + u64(cu), k_fmt), kj = twy_load_pair(k, jb + u64(cu), k_fmt);
                float k0 = kj.x * __expf(c_cum[r][d0] - c_cum[j][d0]), k1 = kj.y * __expf(c_cum[r][d0 + 1u] - c_cum[j][d0 + 1u]);
                float tk0 = kr.x * k0, tk1 = kr.y * k1; sk += tk0 + tk1; ska += fabsf(tk0) + fabsf(tk1);
                if constexpr (!COMMIT) { float2 qr = twy_load_pair(q, rb + u64(cu), q_fmt); float tq0 = qr.x * k0, tq1 = qr.y * k1; sq += tq0 + tq1; sqa += fabsf(tq0) + fabsf(tq1); }
            }
#pragma unroll
            for (u32 off = 16u; off > 0u; off >>= 1u) { sk += __shfl_xor_sync(0xFFFFFFFFu, sk, int(off)); ska += __shfl_xor_sync(0xFFFFFFFFu, ska, int(off)); if constexpr (!COMMIT) { sq += __shfl_xor_sync(0xFFFFFFFFu, sq, int(off)); sqa += __shfl_xor_sync(0xFFFFFFFFu, sqa, int(off)); } }
            if (lane == 0u) {
                if ((j == r && !(br * sk >= -1.0f && br * sk <= 2.0f)) || (j < r && twy_vd_can(sk, ska))) bad = true;
                float lv = (j < r) ? (br * sk) : 0.0f; if (!(fabsf(lv) <= 4.0f)) bad = true;
                L[r][twy_sw32(r, j)] = lv;
                if constexpr (!COMMIT) { if (twy_vd_can(sq, sqa) || !(fabsf(sq) <= 1e12f)) bad = true; sm.work_lcq.tri.CQ[r][twy_sw32(r, j)] = sq; }
            }
        }
    }
    return bad;
}

template <bool SHORT, bool VEC_DECAY, typename SmemFull, typename Smem>
TESSERA_FN bool twy_solve_u(SmemFull& sm_full, Smem& sm, u32 vh, u32 r0, u32 r1, u32 g, u32 c0, u32 c1, u32 wm, u32 wn, u32 tid, u32 lane, u32 cnt, u32 ks, bool& cancel) {
    constexpr u32 NIT = SHORT ? TWY_VH : 2u;
#pragma unroll 1
    for (u32 it = 0u; it < NIT; it++) {
        u32 lin = tid + (it << 7u), j = (NIT == 2u) ? (lin >> 4u) : (lin >> 3u), ap = (NIT == 2u) ? (lin & 15u) : (lin & 7u), a0 = ap << 1u, a1 = a0 + 1u, hi, lo, sw = twy_sw16(j, ap), k0 = SHORT ? (a0 & 15u) : a0, k1 = SHORT ? (a1 & 15u) : a1;
        twy_pack_hilo((k0 < cnt) ? twy_rhs(sm)[a0][j] : 0.0f, (k1 < cnt) ? twy_rhs(sm)[a1][j] : 0.0f, hi, lo);
        sm.wb.tc.rhs_hilo[0][j][sw] = hi; sm.wb.tc.rhs_hilo[1][j][sw] = lo;
    }
    __syncthreads();
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; u32 rb = SHORT ? (wm << 4u) : 0u, chk0 = SHORT ? g : r0, chk1 = SHORT ? (g + 8u) : r1;
    if (!SHORT || TWY_VH == 2u || wm == 0u) {
        twy_gemm_32x16_tc<true>(u_acc, twy_smem_addr(&sm.wb.tc.l_hi[0][0]), twy_smem_addr(&sm.wb.tc.l_lo[0][0]), twy_smem_addr(&sm.wb.tc.rhs_hilo[0][0][0]), twy_smem_addr(&sm.wb.tc.rhs_hilo[1][0][0]), SHORT ? 0u : wm, wn, lane, SHORT ? 1u : ((wm == 0u) ? 1u : ks), SHORT ? wm : 0u);
        if constexpr (VEC_DECAY) {
            if (chk0 < cnt) cancel |= twy_vd_ucan(u_acc[0], twy_vd_dot_l1(twy_mat_l(sm), twy_rhs(sm), chk0, rb, c0, 0.0f)) || twy_vd_ucan(u_acc[1], twy_vd_dot_l1(twy_mat_l(sm), twy_rhs(sm), chk0, rb, c1, 0.0f));
            if (chk1 < cnt) cancel |= twy_vd_ucan(u_acc[2], twy_vd_dot_l1(twy_mat_l(sm), twy_rhs(sm), chk1, rb, c0, 0.0f)) || twy_vd_ucan(u_acc[3], twy_vd_dot_l1(twy_mat_l(sm), twy_rhs(sm), chk1, rb, c1, 0.0f));
        }
    }
    if constexpr (VEC_DECAY) { if constexpr (SHORT) { if (__syncthreads_or(cancel ? 1 : 0)) return true; } else __syncthreads(); }
    if (!SHORT || TWY_VH == 2u || wm == 0u) {
        u32 dst0 = SHORT ? (rb + g) : r0, dst1 = SHORT ? (rb + g + 8u) : r1;
        twy_rhs(sm)[dst0][c0] = (chk0 < cnt) ? u_acc[0] : 0.0f; twy_rhs(sm)[dst0][c1] = (chk0 < cnt) ? u_acc[1] : 0.0f; twy_rhs(sm)[dst1][c0] = (chk1 < cnt) ? u_acc[2] : 0.0f; twy_rhs(sm)[dst1][c1] = (chk1 < cnt) ? u_acc[3] : 0.0f;
    }
    __syncthreads();
#pragma unroll 1
    for (u32 it = 0u; it < NIT; it++) {
        u32 lin = tid + (it << 7u), row_u = SHORT ? (lin >> 3u) : ((vh << 4u) + (lin >> 4u)), ap = SHORT ? (lin & 7u) : (lin & 15u), j = row_u & 15u, t0 = ap << 1u, t1 = t0 + 1u, hi, lo, rb_src = SHORT ? (row_u & 16u) : 0u, sw = twy_sw16(row_u, ap);
        twy_pack_hilo((t0 < cnt) ? twy_rhs(sm)[rb_src + t0][j] : 0.0f, (t1 < cnt) ? twy_rhs(sm)[rb_src + t1][j] : 0.0f, hi, lo);
        twy_u_hilo(sm_full)[0][row_u][sw] = hi; twy_u_hilo(sm_full)[1][row_u][sw] = lo;
    }
    return false;
}

template <bool COMMIT, bool VEC_DECAY = false> TESSERA_FN void twy_run(const void* q, const void* k, const void* v, const void* decay, const void* rate, const u32* slots, const u32* positions, const float* state, void* out, float* keep, float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store, u32 io_mask) {
    __shared__ typename TwySmemSel<COMMIT, VEC_DECAY>::type sm_full;
    auto& sm = twy_base(sm_full);
    TwyCtx c;
    if (!twy_init_cta<TWY_VTILE, COMMIT, !VEC_DECAY>(c, q, k, slots, positions, seqs, heads, kv_heads, width, rows, io_mask)) return;
    u32 h = c.h, kh = c.kh, v_base = c.v_base, tid = c.tid, warp = c.warp, lane = c.lane, g = c.g, t = c.t, wm = c.wm, wn = c.wn;
    u32 q_fmt = c.q_fmt, k_fmt = c.k_fmt, v_fmt = c.v_fmt, g_fmt = c.g_fmt, r_fmt = c.r_fmt, o_fmt = c.o_fmt;
    bool v_bf16_u4 = (v_fmt == 1u && (width & 7u) == 0u && (reinterpret_cast<u64>(v) & 15ull) == 0ull);
    bool o_bf16_u4 = (o_fmt == 1u && (width & 7u) == 0u && (reinterpret_cast<u64>(out) & 15ull) == 0ull);
    bool has_chunk = false;
    if constexpr (!VEC_DECAY) {
        constexpr u32 fast_lim = COMMIT ? TWY_FAST_MAX : 8u;
        u32 cnt0 = 0u; bool zero0 = false, fast_ok = false;
        if (c.fast_cnt > 0u) {
            if (c.fast_cnt <= fast_lim) {
                cnt0 = c.fast_cnt;
                if (c.row_mask != 0u) zero0 = (__shfl_sync(0xFFFFFFFFu, c.pos_lane, u32(__ffs(c.row_mask) - 1)) == 0u);
                else { if (warp == 0u) { twy_unpack_m4(c.m, &twy_row(sm, 0u), lane); if (lane == 0u) twy_meta(sm)[0] = u32(positions[c.cursor] == 0u); } __syncthreads(); zero0 = (twy_meta(sm)[0] != 0u); }
                fast_ok = true;
            }
        } else {
            twy_scan_chunk(slots, positions, c.end_row, c.s, sm, c.cursor, 0u, 0xFFFFFFFFu, warp, lane);
            u32* meta = twy_meta(sm); cnt0 = meta[0];
            if (cnt0 > 0u && cnt0 <= fast_lim && meta[1] >= c.end_row && meta[3] == 0xFFFFFFFFu) { zero0 = (meta[2] == 2u); fast_ok = true; }
            else has_chunk = true;
        }
        if (fast_ok) {
            float* sq = nullptr;
            if constexpr (!COMMIT) sq = reinterpret_cast<float*>(&sm.work_a.buf_q[0][0]);
            twy_fast_seq<COMMIT>(twy_stage0(sm), sq, twy_stage(sm), &twy_aux(sm, 0u, 0u), &twy_aux(sm, 1u, 0u),
                reinterpret_cast<u32*>(&twy_aux(sm, 2u, 0u)), &twy_row(sm, 0u), c.row_base, c.row_mask, c.pos_lane,
                q, k, v, decay, rate, positions, state, out, keep, scale, heads, kv_heads, width,
                h, kh, v_base, c.state_base, store, cnt0, zero0, io_mask,
                c.bf16_u4, v_bf16_u4, o_bf16_u4, tid, warp, lane);
            return;
        }
    }
    float s_reg[2][TWY_NT][4]; twy_zero_s<TWY_NT>(s_reg);

    while (c.cursor < c.end_row) {
        u32 cnt = twy_fetch_chunk<TWY_VTILE, TWY_NT, COMMIT>(c, s_reg, slots, positions, state, out, heads, width, c.end_row, sm, has_chunk);
        has_chunk = false;
        if (cnt == 0xFFFFFFFFu) continue;
        if (cnt == 0u) break;
        if (cnt <= 3u) { for (u32 step = 0u; step < cnt; step++) twy_seq_step<false, COMMIT, TWY_VTILE, TWY_NT, VEC_DECAY, VEC_DECAY>(twy_seq(sm), s_reg, q, k, v, decay, rate, out, scale, heads, kv_heads, width, h, kh, v_base, twy_row(sm, step), io_mask, tid, warp, g, t, twy_c_cum(sm_full)); continue; }
        bool bad = false;
        if constexpr (VEC_DECAY) {
            bad = twy_scan_vd(sm, sm_full.c_cum, v, decay, rate, heads, h, width, v_base, cnt, v_fmt, g_fmt, r_fmt, tid);
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) for (u32 ni = 0u; ni < TWY_NT; ni++) for (u32 e = 0u; e < 4u; e++) if (!twy_vd_ok(s_reg[mi][ni][e], 1e12f)) bad = true;
        } else {
            bad = (warp == 0u) && twy_scan_decay_rate<false>(sm, decay, rate, heads, h, cnt, g_fmt, r_fmt, lane);
            if constexpr (COMMIT) bad |= twy_load_qk<false, false, true>(sm.buf_k, sm.buf_k, sm, nullptr, k, kv_heads, kh, cnt, 0u, k_fmt, c.bf16_u4, c.f32_f4, tid, 0x4280u, 64.0f);
            else bad |= twy_load_qk<false, true, true>(sm.buf_k, sm.work_a.buf_q, sm, q, k, kv_heads, kh, cnt, q_fmt, k_fmt, c.bf16_u4, c.f32_f4, tid, 0x4280u, 64.0f);
        }
        twy_pack_s0_hilo(sm.wb.buf_s, s_reg, 0u, warp, g, t);
        __syncthreads();

        u32 r0 = (wm << 4u) + g, r1 = r0 + 8u, a_k = twy_smem_addr(&sm.buf_k[0][0]);
        u32 a_s0 = twy_smem_addr(&sm.wb.buf_s[0][0][0]), a_s1 = twy_smem_addr(&sm.wb.buf_s[1][0][0]);
        bool short_c = (cnt <= 16u);
        float pk[TWY_VH][4] = {{0.0f}}, pq[COMMIT ? 1u : TWY_VH][4] = {{0.0f}}, pka[TWY_VH][4] = {{0.0f}}, pqa[COMMIT ? 1u : TWY_VH][4] = {{0.0f}};
        if constexpr (VEC_DECAY) {
            bad |= twy_vd_tri<COMMIT>(sm, sm_full.c_cum, q, k, kv_heads, kh, cnt, q_fmt, k_fmt, tid, warp, lane);
            __syncthreads();
            bad |= twy_vd_pack_kq<COMMIT, false>(sm, sm_full.c_cum, q, k, kv_heads, kh, cnt, q_fmt, k_fmt, short_c, tid);
        } else if constexpr (COMMIT) {
            if (short_c) {
                u32 sr0 = g, sr1 = g + 8u; float kk[2][4] = {{0}}, dkk[2][4];
                if (wm == 0u) {
                    twy_gemm_kk_qk_k64<false>(kk, dkk, a_k, 0u, 0u, 0u, wn << 2u, (wn << 2u) + 4u);
                    if (wn == 1u) for (u32 ni = 0u; ni < 2u; ni++) { u32 c0 = (ni << 3u) + (t << 1u), c1 = c0 + 1u; sm.lu.L[16u + sr0][twy_sw32(sr0, c0)] = kk[ni][0]; sm.lu.L[16u + sr0][twy_sw32(sr0, c1)] = kk[ni][1]; sm.lu.L[16u + sr1][twy_sw32(sr1, c0)] = kk[ni][2]; sm.lu.L[16u + sr1][twy_sw32(sr1, c1)] = kk[ni][3]; }
                } else twy_gemm_kq_s_k64<false>(pk[0], pq[0], a_k, 0u, a_s0, a_s1, 0u, wn << 3u);
                __syncthreads();
                if (wm == 0u && wn == 0u) {
                    float gr0 = sm.aux[0][sr0], gr1 = sm.aux[0][sr1], br0 = sm.aux[1][sr0], br1 = sm.aux[1][sr1];
                    for (u32 ni = 0u; ni < 2u; ni++) { u32 c0 = (ni << 3u) + (t << 1u), c1 = c0 + 1u; twy_tri_write<true>(sm, sr0, sr1, c0, c1, cnt, gr0, gr1, br0, br1, kk[ni][0] + sm.lu.L[16u + sr0][twy_sw32(sr0, c0)], kk[ni][1] + sm.lu.L[16u + sr0][twy_sw32(sr0, c1)], kk[ni][2] + sm.lu.L[16u + sr1][twy_sw32(sr1, c0)], kk[ni][3] + sm.lu.L[16u + sr1][twy_sw32(sr1, c1)], 0.0f, 0.0f, 0.0f, 0.0f, bad); }
                }
            } else if (!(wm == 0u && wn == 1u)) {
                float kk[2][4] = {{0}}, dkk[2][4]; twy_gemm_kk_qk_k64<false>(kk, dkk, a_k, 0u, wm << 4u, wn << 4u);
                float gr0 = sm.aux[0][r0], gr1 = sm.aux[0][r1], br0 = sm.aux[1][r0], br1 = sm.aux[1][r1];
                for (u32 ni = 0u; ni < 2u; ni++) { u32 c0 = (wn << 4u) + (ni << 3u) + (t << 1u), c1 = c0 + 1u; twy_tri_write<true>(sm, r0, r1, c0, c1, cnt, gr0, gr1, br0, br1, kk[ni][0], kk[ni][1], kk[ni][2], kk[ni][3], 0.0f, 0.0f, 0.0f, 0.0f, bad); }
            }
        } else {
            u32 a_q = twy_smem_addr(&sm.work_a.buf_q[0][0]);
            if (short_c) {
                u32 sr0 = g, sr1 = g + 8u; float kk[2][4] = {{0}}, qk[2][4] = {{0}};
                if (wm == 0u) {
                    twy_gemm_kk_qk_k64<true>(kk, qk, a_k, a_q, 0u, 0u, wn << 2u, (wn << 2u) + 4u);
                    if (wn == 1u) for (u32 ni = 0u; ni < 2u; ni++) {
                        u32 c0 = (ni << 3u) + (t << 1u), c1 = c0 + 1u, s00 = twy_sw32(sr0, c0), s01 = twy_sw32(sr0, c1), s10 = twy_sw32(sr1, c0), s11 = twy_sw32(sr1, c1);
                        sm.work_lcq.tri.L[16u + sr0][s00] = kk[ni][0]; sm.work_lcq.tri.L[16u + sr0][s01] = kk[ni][1]; sm.work_lcq.tri.L[16u + sr1][s10] = kk[ni][2]; sm.work_lcq.tri.L[16u + sr1][s11] = kk[ni][3];
                        sm.work_lcq.tri.CQ[16u + sr0][s00] = qk[ni][0]; sm.work_lcq.tri.CQ[16u + sr0][s01] = qk[ni][1]; sm.work_lcq.tri.CQ[16u + sr1][s10] = qk[ni][2]; sm.work_lcq.tri.CQ[16u + sr1][s11] = qk[ni][3];
                    }
                } else twy_gemm_kq_s_k64<true>(pk[0], pq[0], a_k, a_q, a_s0, a_s1, 0u, wn << 3u);
                __syncthreads();
                if (wm == 0u && wn == 0u) {
                    float gr0 = twy_aux(sm, 0u, sr0), gr1 = twy_aux(sm, 0u, sr1), br0 = twy_aux(sm, 1u, sr0), br1 = twy_aux(sm, 1u, sr1);
                    for (u32 ni = 0u; ni < 2u; ni++) {
                        u32 c0 = (ni << 3u) + (t << 1u), c1 = c0 + 1u, s00 = twy_sw32(sr0, c0), s01 = twy_sw32(sr0, c1), s10 = twy_sw32(sr1, c0), s11 = twy_sw32(sr1, c1);
                        twy_tri_write<false>(sm, sr0, sr1, c0, c1, cnt, gr0, gr1, br0, br1, kk[ni][0] + sm.work_lcq.tri.L[16u + sr0][s00], kk[ni][1] + sm.work_lcq.tri.L[16u + sr0][s01], kk[ni][2] + sm.work_lcq.tri.L[16u + sr1][s10], kk[ni][3] + sm.work_lcq.tri.L[16u + sr1][s11], qk[ni][0] + sm.work_lcq.tri.CQ[16u + sr0][s00], qk[ni][1] + sm.work_lcq.tri.CQ[16u + sr0][s01], qk[ni][2] + sm.work_lcq.tri.CQ[16u + sr1][s10], qk[ni][3] + sm.work_lcq.tri.CQ[16u + sr1][s11], bad);
                    }
                }
            } else if (!(wm == 0u && wn == 1u)) {
                float kk[2][4] = {{0}}, qk[2][4] = {{0}}; twy_gemm_kk_qk_k64<true>(kk, qk, a_k, a_q, wm << 4u, wn << 4u);
                float gr0 = twy_aux(sm, 0u, r0), gr1 = twy_aux(sm, 0u, r1), br0 = twy_aux(sm, 1u, r0), br1 = twy_aux(sm, 1u, r1);
                for (u32 ni = 0u; ni < 2u; ni++) { u32 c0 = (wn << 4u) + (ni << 3u) + (t << 1u), c1 = c0 + 1u; twy_tri_write<false>(sm, r0, r1, c0, c1, cnt, gr0, gr1, br0, br1, kk[ni][0], kk[ni][1], kk[ni][2], kk[ni][3], qk[ni][0], qk[ni][1], qk[ni][2], qk[ni][3], bad); }
            }
        }
        if (__syncthreads_or(bad ? 1 : 0) != 0) {
        seq_replay:
#pragma unroll 1
            for (u32 step = 0u; step < cnt; step++) twy_seq_step<false, COMMIT, TWY_VTILE, TWY_NT, VEC_DECAY, VEC_DECAY>(twy_seq(sm), s_reg, q, k, v, decay, rate, out, scale, heads, kv_heads, width, h, kh, v_base, twy_row(sm, step), io_mask, tid, warp, g, t, twy_c_cum(sm_full));
            continue;
        }
        u32 c0 = (wn << 3u) + (t << 1u), c1 = c0 + 1u, ks = short_c ? 1u : 2u;
        bool need_state = COMMIT || (store != 0u) || (c.cursor < c.end_row), cancel = false;
        if constexpr (!VEC_DECAY) {
            if (short_c) {
                u32 sr0 = g, sr1 = g + 8u;
                if constexpr (TWY_VH == 2u) twy_pack_s0_hilo(sm.wb.buf_s, s_reg, 2u, warp, g, t);
                u32 (*v_st)[16] = nullptr;
                if constexpr (COMMIT) v_st = reinterpret_cast<u32 (*)[16]>(&sm.lu.L[16][0]);
                else v_st = reinterpret_cast<u32 (*)[16]>(&sm.work_lcq.tri.CQ_u[16][0]);
                if (v_bf16_u4) {
                    u32 vr = (TWY_VH == 2u) ? (tid >> 2u) : (tid >> 1u), vc4 = (TWY_VH == 2u) ? (tid & 3u) : (tid & 1u), vc8 = vc4 << 3u;
                    if (vr < 16u) *reinterpret_cast<uint4*>(&v_st[vr][(vc4 ^ (vr & 3u)) << 2u]) = (vr < cnt && v_base + vc8 < width) ? reinterpret_cast<const uint4*>(v)[((u64(twy_row(sm, vr)) * u64(heads) + u64(h)) * u64(width) + u64(v_base + vc8)) >> 3u] : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
                if (wm == 0u) {
                    if constexpr (TWY_VH == 2u) {
                        if constexpr (COMMIT) twy_gemm_kq_s_k64<false>(pk[0], pq[0], a_k, 0u, a_s0, a_s1, 0u, wn << 3u);
                        else twy_gemm_kq_s_k64<true>(pk[0], pq[0], a_k, twy_smem_addr(&sm.work_a.buf_q[0][0]), a_s0, a_s1, 0u, wn << 3u);
                    }
                } else twy_inv16_2w(twy_mat_l(sm), cnt, warp & 1u, lane);
                __syncthreads();
                {
                    u32 r = tid >> 3u, ap = tid & 7u, a0 = ap << 1u, a1 = a0 + 1u, hi, lo, sw = twy_sw16(r, ap);
                    float (&L)[TWY_CHUNK][TWY_CHUNK] = twy_mat_l(sm);
                    twy_pack_hilo((r < cnt && a0 <= r) ? L[r][twy_sw32(r, a0)] : 0.0f, (r < cnt && a1 <= r) ? L[r][twy_sw32(r, a1)] : 0.0f, hi, lo);
                    sm.wb.tc.l_hi[r][sw] = hi; sm.wb.tc.l_lo[r][sw] = lo;
                    if constexpr (!COMMIT) sm.wb.tc.cq_bf[r][sw] = twy_pack_bf16((r < cnt && a0 <= r) ? sm.work_lcq.tri.CQ[r][twy_sw32(r, a0)] : 0.0f, (r < cnt && a1 <= r) ? sm.work_lcq.tri.CQ[r][twy_sw32(r, a1)] : 0.0f);
                }
                u32 vh = (wm == 1u) ? 0u : 1u, vb = v_base + (vh << 4u), col4 = (vh << 1u) | wn;
                float eg0 = twy_aux(sm, 2u, sr0), eg1 = twy_aux(sm, 2u, sr1), br0 = twy_aux(sm, 1u, sr0), br1 = twy_aux(sm, 1u, sr1);
                float cd0 = twy_aux(sm, 3u, sr0), cd1 = twy_aux(sm, 3u, sr1), dec_leaf = need_state ? twy_aux(sm, 2u, cnt - 1u) : 0.0f;
                bool active_w = (wm == 1u) || (TWY_VH == 2u);
                if (active_w) {
                    if constexpr (!COMMIT) { pq[0][0] *= eg0; pq[0][1] *= eg0; pq[0][2] *= eg1; pq[0][3] *= eg1; }
                    float2 v0, v1;
                    twy_read_v2(v0, v1, v_st, v, heads, h, width, v_fmt, v_bf16_u4, twy_row(sm, sr0), twy_row(sm, sr1), vb, col4, sr0, sr1, c0, c1, cnt, t);
                    bool ok0 = (sr0 < cnt && vb + c0 < width), ok1 = (sr1 < cnt && vb + c0 < width), okc1 = (vb + c1 < width);
                    twy_shfl_pack4(sm.wb.tc.rhs_hilo, 0u, (vh << 3u) + (sr0 >> 1u), c0, c1, g,
                        ok0 ? (br0 * (v0.x - eg0 * pk[0][0])) : 0.0f, (ok0 && okc1) ? (br0 * (v0.y - eg0 * pk[0][1])) : 0.0f,
                        ok1 ? (br1 * (v1.x - eg1 * pk[0][2])) : 0.0f, (ok1 && okc1) ? (br1 * (v1.y - eg1 * pk[0][3])) : 0.0f);
                }
                __syncthreads();
                float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (active_w) {
                    twy_gemm_32x16_tc<true>(u_acc, twy_smem_addr(&sm.wb.tc.l_hi[0][0]), twy_smem_addr(&sm.wb.tc.l_lo[0][0]), twy_smem_addr(&sm.wb.tc.rhs_hilo[0][0][0]), twy_smem_addr(&sm.wb.tc.rhs_hilo[1][0][0]), 0u, wn, lane, 1u, vh);
                    if constexpr (COMMIT) {
                        twy_shfl_pack4(sm.lu.u_hilo, vh << 4u, sr0 >> 1u, c0, c1, g, (sr0 < cnt) ? (u_acc[0] * cd0) : 0.0f, (sr0 < cnt) ? (u_acc[1] * cd0) : 0.0f, (sr1 < cnt) ? (u_acc[2] * cd1) : 0.0f, (sr1 < cnt) ? (u_acc[3] * cd1) : 0.0f);
                    } else {
                        twy_shfl_pack4(sm.work_a.solve.u_hilo, vh << 4u, sr0 >> 1u, c0, c1, g, (sr0 < cnt) ? u_acc[0] : 0.0f, (sr0 < cnt) ? u_acc[1] : 0.0f, (sr1 < cnt) ? u_acc[2] : 0.0f, (sr1 < cnt) ? u_acc[3] : 0.0f);
                    }
                }
                if constexpr (COMMIT) {
                    twy_scale_s<TWY_NT>(s_reg, dec_leaf);
                    __syncthreads();
                    twy_state_kbf(s_reg, a_k, twy_smem_addr(&sm.lu.u_hilo[0][0][0]), twy_smem_addr(&sm.lu.u_hilo[1][0][0]), warp, 1u);
                } else {
                    __syncthreads();
                    if (active_w) twy_gemm_32x16_tc<false>(pq[0], twy_smem_addr(&sm.wb.tc.cq_bf[0][0]), 0u, twy_smem_addr(&sm.work_a.solve.u_hilo[0][vh << 4u][0]), twy_smem_addr(&sm.work_a.solve.u_hilo[1][vh << 4u][0]), 0u, wn, lane, 1u);
                    if (o_bf16_u4) {
                        if (active_w) twy_pack_vbf(sm.work_a.solve.v_bf, sr0, sr1, col4, t, pq[0], scale);
                        twy_flush_vbf(out, sm.work_a.solve.v_bf, twy_row_fn(sm), heads, h, width, v_base, cnt, tid);
                    } else if (active_w && vb + c0 < width) {
                        if (sr0 < cnt) twy_store_pair(out, (u64(twy_row(sm, sr0)) * u64(heads) + u64(h)) * u64(width) + u64(vb + c0), pq[0][0] * scale, pq[0][1] * scale, o_fmt, vb + c1 < width);
                        if (sr1 < cnt) twy_store_pair(out, (u64(twy_row(sm, sr1)) * u64(heads) + u64(h)) * u64(width) + u64(vb + c0), pq[0][2] * scale, pq[0][3] * scale, o_fmt, vb + c1 < width);
                    }
                    if (!need_state) break;
                    if (!o_bf16_u4) __syncthreads();
                    if (active_w) twy_shfl_pack4(sm.work_a.solve.u_hilo, vh << 4u, sr0 >> 1u, c0, c1, g, (sr0 < cnt) ? (u_acc[0] * cd0) : 0.0f, (sr0 < cnt) ? (u_acc[1] * cd0) : 0.0f, (sr1 < cnt) ? (u_acc[2] * cd1) : 0.0f, (sr1 < cnt) ? (u_acc[3] * cd1) : 0.0f);
                    twy_scale_s<TWY_NT>(s_reg, dec_leaf);
                    __syncthreads();
                    twy_state_kbf(s_reg, a_k, twy_smem_addr(&sm.work_a.solve.u_hilo[0][0][0]), twy_smem_addr(&sm.work_a.solve.u_hilo[1][0][0]), warp, 1u);
                }
                __syncthreads();
                continue;
            }
            if constexpr (COMMIT) {
                twy_gemm_kq_s_k64<false>(pk[0], pq[0], a_k, 0u, a_s0, a_s1, wm << 4u, wn << 3u);
                if constexpr (TWY_VH == 2u) { __syncthreads(); twy_pack_s0_hilo(sm.wb.buf_s, s_reg, 2u, warp, g, t); __syncthreads(); twy_gemm_kq_s_k64<false>(pk[1], pq[0], a_k, 0u, a_s0, a_s1, wm << 4u, wn << 3u); }
                __syncthreads();
                if (v_bf16_u4) {
                    u32 vr = (TWY_VH == 2u) ? (tid >> 2u) : (tid >> 1u), vc4 = (TWY_VH == 2u) ? (tid & 3u) : (tid & 1u), vc8 = vc4 << 3u;
                    if (vr < TWY_CHUNK) *reinterpret_cast<uint4*>(&sm.wb.tc.v_bf[vr][(vc4 ^ (vr & 3u)) << 2u]) = (vr < cnt && v_base + vc8 < width) ? reinterpret_cast<const uint4*>(v)[((u64(twy_row(sm, vr)) * u64(heads) + u64(h)) * u64(width) + u64(v_base + vc8)) >> 3u] : make_uint4(0u, 0u, 0u, 0u);
                }
                twy_invert_32x32<false>(sm.lu.L, cnt, tid, warp, lane);
#pragma unroll 1
                for (u32 it = 0u; it < 4u; it++) {
                    u32 lin = tid + (it << 7u), r = lin >> 4u, ap = lin & 15u, a0 = ap << 1u, a1 = a0 + 1u, hi, lo, sw = twy_sw16(r, ap);
                    twy_pack_hilo((r < cnt && a0 <= r) ? sm.lu.L[r][twy_sw32(r, a0)] : 0.0f, (r < cnt && a1 <= r) ? sm.lu.L[r][twy_sw32(r, a1)] : 0.0f, hi, lo);
                    sm.wb.tc.l_hi[r][sw] = hi; sm.wb.tc.l_lo[r][sw] = lo;
                }
                float eg0 = sm.aux[2][r0], eg1 = sm.aux[2][r1], br0 = sm.aux[1][r0], br1 = sm.aux[1][r1], cd0 = sm.aux[3][r0], cd1 = sm.aux[3][r1];
                u32 ap0 = r0 >> 1u;
#pragma unroll
                for (u32 vh = 0u; vh < TWY_VH; vh++) {
                    u32 vb = v_base + (vh << 4u), col4 = (vh << 1u) | wn;
                    if (vh > 0u) __syncthreads();
                    float2 v0, v1;
                    twy_read_v2(v0, v1, sm.wb.tc.v_bf, v, heads, h, width, v_fmt, v_bf16_u4, twy_row(sm, r0), twy_row(sm, r1), vb, col4, r0, r1, c0, c1, cnt, t);
                    bool ok0 = (r0 < cnt && vb + c0 < width), ok1 = (r1 < cnt && vb + c0 < width), okc1 = (vb + c1 < width);
                    twy_shfl_pack4(sm.wb.tc.rhs_hilo, 0u, ap0, c0, c1, g,
                        ok0 ? (br0 * (v0.x - eg0 * pk[vh][0])) : 0.0f, (ok0 && okc1) ? (br0 * (v0.y - eg0 * pk[vh][1])) : 0.0f,
                        ok1 ? (br1 * (v1.x - eg1 * pk[vh][2])) : 0.0f, (ok1 && okc1) ? (br1 * (v1.y - eg1 * pk[vh][3])) : 0.0f);
                    __syncthreads();
                    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    twy_gemm_32x16_tc<true>(u_acc, twy_smem_addr(&sm.wb.tc.l_hi[0][0]), twy_smem_addr(&sm.wb.tc.l_lo[0][0]), twy_smem_addr(&sm.wb.tc.rhs_hilo[0][0][0]), twy_smem_addr(&sm.wb.tc.rhs_hilo[1][0][0]), wm, wn, lane, (wm == 0u) ? 1u : ks);
                    twy_shfl_pack4(sm.lu.u_hilo, vh << 4u, ap0, c0, c1, g, (r0 < cnt) ? (u_acc[0] * cd0) : 0.0f, (r0 < cnt) ? (u_acc[1] * cd0) : 0.0f, (r1 < cnt) ? (u_acc[2] * cd1) : 0.0f, (r1 < cnt) ? (u_acc[3] * cd1) : 0.0f);
                }
                twy_scale_s<TWY_NT>(s_reg, sm.aux[2][cnt - 1u]);
                __syncthreads();
                twy_state_kbf(s_reg, a_k, twy_smem_addr(&sm.lu.u_hilo[0][0][0]), twy_smem_addr(&sm.lu.u_hilo[1][0][0]), warp, ks);
                __syncthreads();
                continue;
            } else {
                u32 a_q = twy_smem_addr(&sm.work_a.buf_q[0][0]);
            twy_gemm_kq_s_k64<true>(pk[0], pq[0], a_k, a_q, a_s0, a_s1, wm << 4u, wn << 3u);
            if constexpr (TWY_VH == 2u) { __syncthreads(); twy_pack_s0_hilo(sm.wb.buf_s, s_reg, 2u, warp, g, t); __syncthreads(); twy_gemm_kq_s_k64<true>(pk[1], pq[1], a_k, a_q, a_s0, a_s1, wm << 4u, wn << 3u); }
            __syncthreads();
            if (v_bf16_u4) {
                u32 vr = (TWY_VH == 2u) ? (tid >> 2u) : (tid >> 1u), vc4 = (TWY_VH == 2u) ? (tid & 3u) : (tid & 1u), vc8 = vc4 << 3u;
                if (vr < TWY_CHUNK) *reinterpret_cast<uint4*>(&sm.work_a.solve.v_bf[vr][(vc4 ^ (vr & 3u)) << 2u]) = (vr < cnt && v_base + vc8 < width) ? reinterpret_cast<const uint4*>(v)[((u64(twy_row(sm, vr)) * u64(heads) + u64(h)) * u64(width) + u64(v_base + vc8)) >> 3u] : make_uint4(0u, 0u, 0u, 0u);
            }
            twy_invert_32x32<false>(sm.work_lcq.tri.L, cnt, tid, warp, lane);
#pragma unroll 1
            for (u32 it = 0u; it < 4u; it++) {
                u32 lin = tid + (it << 7u), r = lin >> 4u, ap = lin & 15u, a0 = ap << 1u, a1 = a0 + 1u, hi, lo, sw = twy_sw16(r, ap);
                twy_pack_hilo((r < cnt && a0 <= r) ? sm.work_lcq.tri.L[r][twy_sw32(r, a0)] : 0.0f, (r < cnt && a1 <= r) ? sm.work_lcq.tri.L[r][twy_sw32(r, a1)] : 0.0f, hi, lo);
                sm.wb.tc.l_hi[r][sw] = hi; sm.wb.tc.l_lo[r][sw] = lo;
                sm.wb.tc.cq_bf[r][sw] = twy_pack_bf16((r < cnt && a0 <= r) ? sm.work_lcq.tri.CQ[r][twy_sw32(r, a0)] : 0.0f, (r < cnt && a1 <= r) ? sm.work_lcq.tri.CQ[r][twy_sw32(r, a1)] : 0.0f);
            }
            float eg0 = twy_aux(sm, 2u, r0), eg1 = twy_aux(sm, 2u, r1), br0 = twy_aux(sm, 1u, r0), br1 = twy_aux(sm, 1u, r1), cd0 = twy_aux(sm, 3u, r0), cd1 = twy_aux(sm, 3u, r1);
            u32 ap0 = r0 >> 1u;
#pragma unroll
            for (u32 vh = 0u; vh < TWY_VH; vh++)
                twy_solve_vtile(sm.wb.tc, sm.work_a.solve.v_bf, sm.work_a.solve.u_hilo, pq[vh], pk[vh], v, heads, h, width, v_fmt, v_bf16_u4, twy_row(sm, r0), twy_row(sm, r1), eg0, eg1, br0, br1, cd0, cd1, need_state, vh, v_base, r0, r1, c0, c1, cnt, ap0, g, t, wm, wn, lane, ks);
            float dec_leaf = need_state ? twy_aux(sm, 2u, cnt - 1u) : 0.0f;
            if (o_bf16_u4) {
                for (u32 vh = 0u; vh < TWY_VH; vh++) twy_pack_vbf(sm.work_a.solve.v_bf, r0, r1, (vh << 1u) | wn, t, pq[vh], scale);
                twy_flush_vbf(out, sm.work_a.solve.v_bf, twy_row_fn(sm), heads, h, width, v_base, cnt, tid);
            } else {
                for (u32 vh = 0u; vh < TWY_VH; vh++) {
                    u32 vb = v_base + (vh << 4u);
                    if (vb + c0 < width) {
                        if (r0 < cnt) twy_store_pair(out, (u64(twy_row(sm, r0)) * u64(heads) + u64(h)) * u64(width) + u64(vb + c0), pq[vh][0] * scale, pq[vh][1] * scale, o_fmt, vb + c1 < width);
                        if (r1 < cnt) twy_store_pair(out, (u64(twy_row(sm, r1)) * u64(heads) + u64(h)) * u64(width) + u64(vb + c0), pq[vh][2] * scale, pq[vh][3] * scale, o_fmt, vb + c1 < width);
                    }
                }
            }
            if (!need_state) break;
            twy_scale_s<TWY_NT>(s_reg, dec_leaf);
            if (!o_bf16_u4) __syncthreads();
            twy_state_kbf(s_reg, a_k, twy_smem_addr(&sm.work_a.solve.u_hilo[0][0][0]), twy_smem_addr(&sm.work_a.solve.u_hilo[1][0][0]), warp, ks);
            __syncthreads();
            continue;
            }
        } else {
        if constexpr (COMMIT) {
            if (short_c) {
                if (wm == 1u) twy_gemm_kq_s_k64<false, false, true>(pk[0], pq[0], a_k, 0u, a_s0, a_s1, 0u, wn << 3u, pka[0]);
                __syncthreads();
                if constexpr (TWY_VH == 2u) { twy_pack_s0_hilo(sm.wb.buf_s, s_reg, 2u, warp, g, t); __syncthreads(); if (wm == 0u) twy_gemm_kq_s_k64<false, false, true>(pk[0], pq[0], a_k, 0u, a_s0, a_s1, 0u, wn << 3u, pka[0]); }
            } else {
                twy_gemm_kq_s_k64<false, false, true>(pk[0], pq[0], a_k, 0u, a_s0, a_s1, wm << 4u, wn << 3u, pka[0]);
                if constexpr (TWY_VH == 2u) { __syncthreads(); twy_pack_s0_hilo(sm.wb.buf_s, s_reg, 2u, warp, g, t); __syncthreads(); twy_gemm_kq_s_k64<false, false, true>(pk[1], pq[0], a_k, 0u, a_s0, a_s1, wm << 4u, wn << 3u, pka[1]); }
            }
        } else {
            u32 a_q = twy_smem_addr(&sm.work_a.buf_q[0][0]);
            twy_gemm_kq_s_k64<true, false, true>(pk[0], pq[0], a_k, a_q, a_s0, a_s1, wm << 4u, wn << 3u, pka[0], pqa[0]);
            if constexpr (TWY_VH == 2u) { __syncthreads(); twy_pack_s0_hilo(sm.wb.buf_s, s_reg, 2u, warp, g, t); __syncthreads(); twy_gemm_kq_s_k64<true, false, true>(pk[1], pq[1], a_k, a_q, a_s0, a_s1, wm << 4u, wn << 3u, pka[1], pqa[1]); }
        }
        __syncthreads();
        twy_vd_pack_kq<COMMIT, true>(sm, sm_full.c_cum, q, k, kv_heads, kh, cnt, q_fmt, k_fmt, short_c, tid);
        if constexpr (COMMIT) {
            if (short_c) {
                if constexpr (TWY_VH == 2u) { if (wm == 0u) twy_gemm_kq_s_k64<false, true>(pk[0], pq[0], a_k, 0u, a_s0, a_s1, 0u, wn << 3u); __syncthreads(); twy_pack_s0_hilo(sm.wb.buf_s, s_reg, 0u, warp, g, t); __syncthreads(); }
                if (wm == 1u) twy_gemm_kq_s_k64<false, true>(pk[0], pq[0], a_k, 0u, a_s0, a_s1, 0u, wn << 3u);
            } else {
                if constexpr (TWY_VH == 2u) { twy_gemm_kq_s_k64<false, true>(pk[1], pq[0], a_k, 0u, a_s0, a_s1, wm << 4u, wn << 3u); __syncthreads(); twy_pack_s0_hilo(sm.wb.buf_s, s_reg, 0u, warp, g, t); __syncthreads(); }
                twy_gemm_kq_s_k64<false, true>(pk[0], pq[0], a_k, 0u, a_s0, a_s1, wm << 4u, wn << 3u);
            }
        } else {
            u32 a_q = twy_smem_addr(&sm.work_a.buf_q[0][0]);
            if constexpr (TWY_VH == 2u) { twy_gemm_kq_s_k64<true, true>(pk[1], pq[1], a_k, a_q, a_s0, a_s1, wm << 4u, wn << 3u); __syncthreads(); twy_pack_s0_hilo(sm.wb.buf_s, s_reg, 0u, warp, g, t); __syncthreads(); }
            twy_gemm_kq_s_k64<true, true>(pk[0], pq[0], a_k, a_q, a_s0, a_s1, wm << 4u, wn << 3u);
        }
        __syncthreads();
        if (__syncthreads_or(twy_invert_32x32<true>(twy_mat_l(sm), cnt, tid, warp, lane) ? 1 : 0) != 0) goto seq_replay;
#pragma unroll 1
        for (u32 it = 0u, nit = (COMMIT && short_c) ? 1u : 4u; it < nit; it++) {
            u32 lin = tid + (it << 7u), r = (COMMIT && short_c) ? (lin >> 3u) : (lin >> 4u), ap = (COMMIT && short_c) ? (lin & 7u) : (lin & 15u);
            u32 a0 = ap << 1u, a1 = a0 + 1u, hi, lo, sw = twy_sw16(r, ap);
            float (&L)[TWY_CHUNK][TWY_CHUNK] = twy_mat_l(sm);
            float l0 = (r < cnt && a0 <= r) ? L[r][twy_sw32(r, a0)] : 0.0f, l1 = (r < cnt && a1 <= r) ? L[r][twy_sw32(r, a1)] : 0.0f;
            twy_pack_hilo(l0, l1, hi, lo);
            sm.wb.tc.l_hi[r][sw] = hi; sm.wb.tc.l_lo[r][sw] = lo;
            if constexpr (!COMMIT) {
                float q0 = (r < cnt && a0 <= r) ? sm.work_lcq.tri.CQ[r][twy_sw32(r, a0)] : 0.0f, q1 = (r < cnt && a1 <= r) ? sm.work_lcq.tri.CQ[r][twy_sw32(r, a1)] : 0.0f;
                sm.wb.tc.cq_bf[r][sw] = twy_pack_bf16(q0, q1);
            }
        }
        if constexpr (COMMIT) {
            if (short_c) {
                u32 sr0 = g, sr1 = g + 8u;
                if (wm == 1u) { cancel |= twy_rhs_row<true>(sm, v, sr0, sr0, heads, h, width, v_base, c0, c1, cnt, v_fmt, pk[0][0], pk[0][1], pka[0][0], pka[0][1]); cancel |= twy_rhs_row<true>(sm, v, sr1, sr1, heads, h, width, v_base, c0, c1, cnt, v_fmt, pk[0][2], pk[0][3], pka[0][2], pka[0][3]); }
                else if constexpr (TWY_VH == 2u) { cancel |= twy_rhs_row<true>(sm, v, sr0, 16u + sr0, heads, h, width, v_base + 16u, c0, c1, cnt, v_fmt, pk[0][0], pk[0][1], pka[0][0], pka[0][1]); cancel |= twy_rhs_row<true>(sm, v, sr1, 16u + sr1, heads, h, width, v_base + 16u, c0, c1, cnt, v_fmt, pk[0][2], pk[0][3], pka[0][2], pka[0][3]); }
                __syncthreads();
                if (twy_solve_u<true, true>(sm_full, sm, 0u, r0, r1, g, c0, c1, wm, wn, tid, lane, cnt, ks, cancel)) goto seq_replay;
            }
        }
        if (!COMMIT || !short_c) {
            float eg0 = twy_aux(sm, 2u, r0), eg1 = twy_aux(sm, 2u, r1);
#pragma unroll
            for (u32 vh = 0u; vh < TWY_VH; vh++) {
                u32 vb = v_base + (vh << 4u);
                if (vh > 0u) __syncthreads();
                if constexpr (!COMMIT) { pq[vh][0] *= eg0; pq[vh][1] *= eg0; pq[vh][2] *= eg1; pq[vh][3] *= eg1; }
                cancel |= twy_rhs_row<true>(sm, v, r0, r0, heads, h, width, vb, c0, c1, cnt, v_fmt, pk[vh][0], pk[vh][1], pka[vh][0], pka[vh][1]);
                cancel |= twy_rhs_row<true>(sm, v, r1, r1, heads, h, width, vb, c0, c1, cnt, v_fmt, pk[vh][2], pk[vh][3], pka[vh][2], pka[vh][3]);
                __syncthreads();
                twy_solve_u<false, true>(sm_full, sm, vh, r0, r1, g, c0, c1, wm, wn, tid, lane, cnt, ks, cancel);
                if constexpr (!COMMIT) {
                    for (u32 it = 0u; it < 4u; it++) { u32 lin = tid + (it << 7u), r = lin >> 4u, ap = lin & 15u, a0 = ap << 1u, a1 = a0 + 1u, hi, lo, sw = twy_sw16(r, ap); float q0 = (r < cnt && a0 <= r) ? sm.work_lcq.tri.CQ[r][twy_sw32(r, a0)] : 0.0f, q1 = (r < cnt && a1 <= r) ? sm.work_lcq.tri.CQ[r][twy_sw32(r, a1)] : 0.0f; twy_pack_hilo(q0, q1, hi, lo); sm.wb.tc.cq_lo[r][sw] = lo; }
                    __syncthreads();
                    float b0 = pq[vh][0], b1 = pq[vh][1], b2 = pq[vh][2], b3 = pq[vh][3];
                    twy_gemm_32x16_tc<true>(pq[vh], twy_smem_addr(&sm.wb.tc.cq_bf[0][0]), twy_smem_addr(&sm.wb.tc.cq_lo[0][0]), twy_smem_addr(&sm.work_a.solve.u_hilo[0][vh << 4u][0]), twy_smem_addr(&sm.work_a.solve.u_hilo[1][vh << 4u][0]), wm, wn, lane, (wm == 0u) ? 1u : ks);
                    float a0 = fmaxf(fabsf(b0), pqa[vh][0]), a1 = fmaxf(fabsf(b1), pqa[vh][1]), a2 = fmaxf(fabsf(b2), pqa[vh][2]), a3 = fmaxf(fabsf(b3), pqa[vh][3]);
                    if (r0 < cnt && vb + c0 < width) { cancel |= twy_vd_can(b0, a0) || twy_vd_can(pq[vh][0], twy_vd_dot_l1(sm.work_lcq.tri.CQ, twy_rhs(sm), r0, 0u, c0, a0)); if (vb + c1 < width) cancel |= twy_vd_can(b1, a1) || twy_vd_can(pq[vh][1], twy_vd_dot_l1(sm.work_lcq.tri.CQ, twy_rhs(sm), r0, 0u, c1, a1)); }
                    if (r1 < cnt && vb + c0 < width) { cancel |= twy_vd_can(b2, a2) || twy_vd_can(pq[vh][2], twy_vd_dot_l1(sm.work_lcq.tri.CQ, twy_rhs(sm), r1, 0u, c0, a2)); if (vb + c1 < width) cancel |= twy_vd_can(b3, a3) || twy_vd_can(pq[vh][3], twy_vd_dot_l1(sm.work_lcq.tri.CQ, twy_rhs(sm), r1, 0u, c1, a3)); }
                }
            }
            if (__syncthreads_or(cancel ? 1 : 0) != 0) goto seq_replay;
            if constexpr (!COMMIT) for (u32 vh = 0u; vh < TWY_VH; vh++) {
                u32 vb = v_base + (vh << 4u);
                if (vb + c0 < width) {
                    if (r0 < cnt) twy_store_pair(out, (u64(twy_row(sm, r0)) * u64(heads) + u64(h)) * u64(width) + u64(vb + c0), pq[vh][0] * scale, pq[vh][1] * scale, o_fmt, vb + c1 < width);
                    if (r1 < cnt) twy_store_pair(out, (u64(twy_row(sm, r1)) * u64(heads) + u64(h)) * u64(width) + u64(vb + c0), pq[vh][2] * scale, pq[vh][3] * scale, o_fmt, vb + c1 < width);
                }
            }
        }
        if (!need_state) break;
        float s_new[2][TWY_NT][4], s_l1[2][TWY_NT][4];
        if constexpr (COMMIT) {
            __syncthreads();
            twy_vd_init_s<TWY_NT>(s_new, s_l1, s_reg, sm_full.c_cum[cnt - 1u], warp, g);
#pragma unroll 1
            for (u32 st = 0u; st < ks; st++) {
                if (st > 0u) __syncthreads();
                u32 r_off = st << 4u;
#pragma unroll 1
                for (u32 it = 0u; it < 4u; it++) {
                    u32 lin = tid + (it << 7u), dp = lin >> 3u, ap = lin & 7u, a0 = r_off + (ap << 1u), a1 = a0 + 1u, d0 = dp << 1u, hi0, lo0, hi1, lo1;
                    float k00, k01, k10, k11;
                    twy_vd_kpair(sm.row_idx, sm_full.c_cum, k, kv_heads, kh, cnt, k_fmt, a0, a1, dp, k00, k01, k10, k11);
                    twy_pack_hilo(k00, k01, hi0, lo0); twy_pack_hilo(k10, k11, hi1, lo1);
                    u32 sw0 = twy_sw8(d0, ap), sw1 = twy_sw8(d0 + 1u, ap);
                    sm.wb.kdec.hi[d0][sw0] = hi0; sm.wb.kdec.lo[d0][sw0] = lo0; sm.wb.kdec.hi[d0 + 1u][sw1] = hi1; sm.wb.kdec.lo[d0 + 1u][sw1] = lo1;
                }
                __syncthreads();
                twy_gemm_state_update<true, true>(s_new, twy_smem_addr(&sm.wb.kdec.hi[0][0]), twy_smem_addr(&sm.wb.kdec.lo[0][0]), twy_smem_addr(&twy_u_hilo(sm_full)[0][0][0]), twy_smem_addr(&twy_u_hilo(sm_full)[1][0][0]), warp, st, st + 1u, s_l1);
            }
        } else {
            if (warp == 0u) sm.work_a.solve.row_save[lane] = twy_row(sm, lane);
            __syncthreads();
            twy_vd_init_s<TWY_NT>(s_new, s_l1, s_reg, sm_full.c_cum[cnt - 1u], warp, g);
#pragma unroll 1
            for (u32 it = 0u; it < 8u; it++) {
                u32 lin = tid + (it << 7u), dp = lin >> 4u, ap = lin & 15u, a0 = ap << 1u, a1 = a0 + 1u, d0 = dp << 1u, hi0, lo0, hi1, lo1;
                float k00, k01, k10, k11;
                twy_vd_kpair(sm.work_a.solve.row_save, sm_full.c_cum, k, kv_heads, kh, cnt, k_fmt, a0, a1, dp, k00, k01, k10, k11);
                twy_pack_hilo(k00, k01, hi0, lo0); twy_pack_hilo(k10, k11, hi1, lo1);
                u32 sw0 = twy_sw16(d0, ap), sw1 = twy_sw16(d0 + 1u, ap);
                sm.work_lcq.kdec_hi[d0][sw0] = hi0; sm.wb.kdec_lo[d0][sw0] = lo0; sm.work_lcq.kdec_hi[d0 + 1u][sw1] = hi1; sm.wb.kdec_lo[d0 + 1u][sw1] = lo1;
            }
            __syncthreads();
            twy_gemm_state_update<false, true>(s_new, twy_smem_addr(&sm.work_lcq.kdec_hi[0][0]), twy_smem_addr(&sm.wb.kdec_lo[0][0]), twy_smem_addr(&sm.work_a.solve.u_hilo[0][0][0]), twy_smem_addr(&sm.work_a.solve.u_hilo[1][0][0]), warp, 0u, ks, s_l1);
        }
        if (__syncthreads_or(twy_vd_s_can<TWY_NT>(s_new, s_l1, width, v_base, t) ? 1 : 0) != 0) { if constexpr (!COMMIT) { if (warp == 0u) twy_row(sm, lane) = sm.work_a.solve.row_save[lane]; __syncthreads(); } goto seq_replay; }
        for (u32 mi = 0u; mi < 2u; mi++) for (u32 ni = 0u; ni < TWY_NT; ni++) for (u32 e = 0u; e < 4u; e++) s_reg[mi][ni][e] = s_new[mi][ni][e];
        __syncthreads();
        }
    }
    if (store != 0u && c.loaded != 0u) twy_store_s<TWY_NT>(s_reg, keep, c.state_base, width, v_base, warp, g, t, twy_stage0(sm), twy_stage(sm));
}

// 32-col V-tile single-BF16 Mamba-2 SSD chunk scan.
TESSERA_FN void ssd_run(const void* q, const void* k, const void* v, const void* decay, const void* rate, const u32* slots, const u32* positions, const float* state, void* out, float* keep, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store, u32 io_mask) {
    __shared__ SsdSmem sm;
    TwyCtx c;
    if (!twy_init_cta<SSD_VTILE>(c, q, k, slots, positions, seqs, heads, kv_heads, width, rows, io_mask)) return;
    bool v_bf16_u4 = (c.v_fmt == 1u && (reinterpret_cast<u64>(v) & 15ull) == 0ull);
    bool v_f32_f4 = (c.v_fmt == 0u && (reinterpret_cast<u64>(v) & 15ull) == 0ull);
    bool o_bf16_u4 = (c.o_fmt == 1u && (reinterpret_cast<u64>(out) & 15ull) == 0ull);
    float s_reg[2][4][4]; twy_zero_s<4u>(s_reg);

    while (c.cursor < c.end_row) {
        u32 cnt = twy_fetch_chunk<SSD_VTILE, 4u>(c, s_reg, slots, positions, state, out, heads, width, c.end_row, sm);
        if (cnt == 0xFFFFFFFFu) continue;
        if (cnt == 0u) break;
        bool bad = (cnt <= 3u) || ((c.warp == 0u) && twy_scan_decay_rate<true>(sm, decay, rate, heads, c.h, cnt, c.g_fmt, c.r_fmt, c.lane));
        if (cnt > 3u) bad |= twy_load_qk<true>(sm.buf_k, sm.buf_q, sm, q, k, kv_heads, c.kh, cnt, c.q_fmt, c.k_fmt, c.bf16_u4, c.f32_f4, c.tid, 0x461Cu, 1e4f);
        if (__syncthreads_or(bad ? 1 : 0) != 0) {
#pragma unroll 1
            for (u32 step = 0u; step < cnt; step++)
                twy_seq_step<true, false, SSD_VTILE, 4u>(sm.wb.seq, s_reg, q, k, v, decay, rate, out, 1.0f, heads, kv_heads, width, c.h, c.kh, c.v_base, sm.row_idx[step], io_mask, c.tid, c.warp, c.g, c.t);
            if (store == 0u && c.cursor >= c.end_row) break;
            continue;
        }
        u32 h = c.h, v_base = c.v_base, tid = c.tid, warp = c.warp, lane = c.lane, g = c.g, t = c.t, wm = c.wm, wn = c.wn, v_fmt = c.v_fmt, o_fmt = c.o_fmt;
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) for (u32 mi = 0u; mi < 2u; mi++) for (u32 half = 0u; half < 2u; half++) {
            u32 col0 = (ni << 3u) + (t << 1u), col1 = col0 + 1u, base_cu = ((warp << 5u) + (mi << 4u) + g) >> 1u;
            float a = s_reg[mi][ni][half << 1u], b = s_reg[mi][ni][(half << 1u) + 1u], pa = __shfl_xor_sync(0xFFFFFFFFu, a, 4), pb = __shfl_xor_sync(0xFFFFFFFFu, b, 4);
            if ((g & 1u) == 0u) { u32 cu = base_cu + (half << 2u); sm.wb.buf_s[col0][twy_sw64(col0, cu)] = twy_pack_bf16(a, pa); sm.wb.buf_s[col1][twy_sw64(col1, cu)] = twy_pack_bf16(b, pb); }
        }
        __syncthreads();
        float qk[2][4] = {{0}}, pq[2][4] = {{0}};
        u32 ar = (wm << 4u) + (lane & 15u), br = (wn << 4u) + (((lane >> 4u) << 3u) | (lane & 7u)), aq = twy_smem_addr(&sm.buf_q[ar][0]), bk = twy_smem_addr(&sm.buf_k[br][0]), bs = twy_smem_addr(&sm.wb.buf_s[br][0]);
        u32 a_sw = ar & 7u, b_sw = br & 7u, ac = lane >> 4u, bc = (lane >> 3u) & 1u;
#pragma unroll 1
        for (u32 st = 0u; st < 8u; st++) {
            u32 qa[4], kb[4], sb[4], aoff = (((st << 1u) | ac) ^ a_sw) << 4u, boff = (((st << 1u) | bc) ^ b_sw) << 4u;
            twy_ldm4(qa, aq + aoff); twy_ldm4(kb, bk + boff); twy_ldm4(sb, bs + boff);
            twy_mma(qk[0], qa, kb); twy_mma(qk[1], qa, kb + 2u); twy_mma(pq[0], qa, sb); twy_mma(pq[1], qa, sb + 2u);
        }
        u32 r0 = (wm << 4u) + g, r1 = r0 + 8u; float gr0 = sm.aux[0][r0], gr1 = sm.aux[0][r1];
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            u32 col = (wn << 4u) + (ni << 3u) + (t << 1u); float gc0 = sm.aux[0][col], gc1 = sm.aux[0][col + 1u];
            float v00 = (r0 < cnt && col <= r0) ? (__expf(gr0 - gc0) * qk[ni][0]) : 0.0f, v01 = (r0 < cnt && col + 1u <= r0) ? (__expf(gr0 - gc1) * qk[ni][1]) : 0.0f;
            float v10 = (r1 < cnt && col <= r1) ? (__expf(gr1 - gc0) * qk[ni][2]) : 0.0f, v11 = (r1 < cnt && col + 1u <= r1) ? (__expf(gr1 - gc1) * qk[ni][3]) : 0.0f;
            sm.cq_bf[r0][twy_sw16(r0, col >> 1u)] = twy_pack_bf16(v00, v01); sm.cq_bf[r1][twy_sw16(r1, col >> 1u)] = twy_pack_bf16(v10, v11);
        }
        __syncthreads();
        // Stage scaled U into buf_q, then transpose into u_bf.
        if (v_bf16_u4) {
            u32 vr = tid >> 2u, vc8 = (tid & 3u) << 3u; float dt = sm.aux[1][vr];
            if (vr < cnt && v_base + vc8 < width) {
                uint4 vv = reinterpret_cast<const uint4*>(v)[((u64(sm.row_idx[vr]) * u64(heads) + u64(h)) * u64(width) + u64(v_base + vc8)) >> 3u];
                u32 ws[4] = {vv.x, vv.y, vv.z, vv.w};
                for (u32 kk = 0u; kk < 4u; kk++) sm.buf_q[vr][(vc8 >> 1u) + kk] = twy_pack_bf16(prim::from_bf16(u16(ws[kk])) * dt, prim::from_bf16(u16(ws[kk] >> 16u)) * dt);
            } else { for (u32 kk = 0u; kk < 4u; kk++) sm.buf_q[vr][(vc8 >> 1u) + kk] = 0u; }
        } else if (v_f32_f4) {
            const float* vf = static_cast<const float*>(v);
#pragma unroll 1
            for (u32 it = 0u; it < 2u; it++) {
                u32 lin = tid + (it << 7u), vr = lin >> 3u, vc4 = (lin & 7u) << 2u; float dt = sm.aux[1][vr];
                if (vr < cnt && v_base + vc4 < width) {
                    float4 vv = *reinterpret_cast<const float4*>(vf + (u64(sm.row_idx[vr]) * u64(heads) + u64(h)) * u64(width) + u64(v_base + vc4));
                    sm.buf_q[vr][vc4 >> 1u] = twy_pack_bf16(vv.x * dt, vv.y * dt); sm.buf_q[vr][(vc4 >> 1u) + 1u] = twy_pack_bf16(vv.z * dt, vv.w * dt);
                } else { sm.buf_q[vr][vc4 >> 1u] = sm.buf_q[vr][(vc4 >> 1u) + 1u] = 0u; }
            }
        } else {
#pragma unroll 1
            for (u32 it = 0u; it < 4u; it++) {
                u32 lin = tid + (it << 7u), vr = lin >> 4u, vc2 = (lin & 15u) << 1u, wv = 0u;
                if (vr < cnt && v_base + vc2 < width) {
                    u64 v_off = (u64(sm.row_idx[vr]) * u64(heads) + u64(h)) * u64(width) + u64(v_base + vc2);
                    float2 vv = ((v_off & 1ull) == 0ull) ? twy_load_pair(v, v_off >> 1u, v_fmt) : make_float2(twy_load_io(v, v_off, v_fmt), twy_load_io(v, v_off + 1ull, v_fmt));
                    wv = twy_pack_bf16(vv.x * sm.aux[1][vr], vv.y * sm.aux[1][vr]);
                }
                sm.buf_q[vr][vc2 >> 1u] = wv;
            }
        }
        __syncthreads();
#pragma unroll 1
        for (u32 it = 0u; it < 4u; it++) {
            u32 lin = tid + (it << 7u), col = lin >> 4u, ap = lin & 15u, p0 = sm.buf_q[ap << 1u][col >> 1u], p1 = sm.buf_q[(ap << 1u) + 1u][col >> 1u];
            sm.u_bf[col][twy_sw16(col, ap)] = u32((col & 1u) ? u16(p0 >> 16u) : u16(p0)) | (u32((col & 1u) ? u16(p1 >> 16u) : u16(p1)) << 16u);
        }
        __syncthreads();
        float eg0 = sm.aux[2][r0], eg1 = sm.aux[2][r1];
        for (u32 ni = 0u; ni < 2u; ni++) { pq[ni][0] *= eg0; pq[ni][1] *= eg0; pq[ni][2] *= eg1; pq[ni][3] *= eg1; }
        u32 acq = twy_smem_addr(&sm.cq_bf[ar][0]), bu = twy_smem_addr(&sm.u_bf[br][0]), a_sw2 = (ar >> 1u) & 3u, b_sw2 = (br >> 1u) & 3u, ks = (cnt <= 16u) ? 1u : 2u;
        for (u32 st = 0u; st < ks; st++) {
            u32 ca[4], ub[4]; twy_ldm4(ca, acq + ((((st << 1u) | ac) ^ a_sw2) << 4u)); twy_ldm4(ub, bu + ((((st << 1u) | bc) ^ b_sw2) << 4u));
            twy_mma(pq[0], ca, ub); twy_mma(pq[1], ca, ub + 2u);
        }
        if (o_bf16_u4) {
            for (u32 ni = 0u; ni < 2u; ni++) { u32 col = (wn << 4u) + (ni << 3u) + (t << 1u); sm.buf_q[r0][col >> 1u] = twy_pack_bf16(pq[ni][0], pq[ni][1]); sm.buf_q[r1][col >> 1u] = twy_pack_bf16(pq[ni][2], pq[ni][3]); }
            __syncthreads();
            u32 orow = tid >> 2u, oc8 = (tid & 3u) << 3u;
            if (orow < cnt && v_base + oc8 < width) reinterpret_cast<uint4*>(out)[((u64(sm.row_idx[orow]) * u64(heads) + u64(h)) * u64(width) + u64(v_base + oc8)) >> 3u] = *reinterpret_cast<const uint4*>(&sm.buf_q[orow][oc8 >> 1u]);
        } else {
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 col = (wn << 4u) + (ni << 3u) + (t << 1u);
                if (v_base + col < width) {
                    if (r0 < cnt) twy_store_pair(out, (u64(sm.row_idx[r0]) * u64(heads) + u64(h)) * u64(width) + u64(v_base + col), pq[ni][0], pq[ni][1], o_fmt, true);
                    if (r1 < cnt) twy_store_pair(out, (u64(sm.row_idx[r1]) * u64(heads) + u64(h)) * u64(width) + u64(v_base + col), pq[ni][2], pq[ni][3], o_fmt, true);
                }
            }
        }
        if (store == 0u && c.cursor >= c.end_row) break;
        twy_scale_s<4u>(s_reg, sm.aux[2][cnt - 1u]);
#pragma unroll 1
        for (u32 it = 0u; it < 8u; it++) {
            u32 lin = tid + (it << 7u), dp = lin >> 4u, ap = lin & 15u, a0 = ap << 1u, a1 = a0 + 1u, d0 = dp << 1u;
            u32 pk0 = sm.buf_k[a0][twy_sw64(a0, dp)], pk1 = sm.buf_k[a1][twy_sw64(a1, dp)]; float s0 = sm.aux[3][a0], s1 = sm.aux[3][a1];
            sm.wb.kdec[d0][twy_sw16(d0, ap)] = twy_pack_bf16(prim::from_bf16(u16(pk0)) * s0, prim::from_bf16(u16(pk1)) * s1);
            sm.wb.kdec[d0 + 1u][twy_sw16(d0 + 1u, ap)] = twy_pack_bf16(prim::from_bf16(u16(pk0 >> 16u)) * s0, prim::from_bf16(u16(pk1 >> 16u)) * s1);
        }
        __syncthreads();
        u32 ar0 = (warp << 5u) + (lane & 15u), asw = (ar0 >> 1u) & 3u;
        for (u32 st = 0u; st < ks; st++) {
            u32 a_off = (((st << 1u) | ac) ^ asw) << 4u;
            for (u32 nb = 0u; nb < 2u; nb++) {
                u32 vr = (nb << 4u) + (((lane >> 4u) << 3u) | (lane & 7u)), ub[4];
                twy_ldm4(ub, twy_smem_addr(&sm.u_bf[vr][0]) + ((((st << 1u) | bc) ^ ((vr >> 1u) & 3u)) << 4u));
                for (u32 mi = 0u; mi < 2u; mi++) { u32 kd[4]; twy_ldm4(kd, twy_smem_addr(&sm.wb.kdec[ar0 + (mi << 4u)][0]) + a_off); twy_mma(s_reg[mi][nb * 2u], kd, ub); twy_mma(s_reg[mi][nb * 2u + 1u], kd, ub + 2u); }
            }
        }
        __syncthreads();
    }
    if (store != 0u && c.loaded != 0u) twy_store_s<4u>(s_reg, keep, c.state_base, width, c.v_base, c.warp, c.g, c.t, twy_stage0(sm), twy_stage(sm));
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

}  // namespace

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define TWY_BODY(...) __VA_ARGS__
#else
#define TWY_BODY(...) (void)q; (void)k; (void)v; (void)decay; (void)rate; (void)slots; (void)positions; (void)state; (void)out; (void)keep; (void)scale; (void)seqs; (void)heads; (void)kv_heads; (void)width; (void)rows; (void)store; (void)io_mask
#endif
#define TWY_ENTRY(NAME, GRP, ...) \
extern "C" __global__ __launch_bounds__(TWY_THREADS, GRP) void NAME( \
    const void* q, const void* k, const void* v, const void* decay, const void* rate, \
    const u32* slots, const u32* positions, const float* state, void* out, float* keep, \
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store, u32 io_mask) { TESSERA_PDL(); TWY_BODY(__VA_ARGS__); }
#define TWY_VD_GROUPS ((TWY_GROUPS) < 2 ? (TWY_GROUPS) : 2)
TWY_ENTRY(cuda_delta_tree_wy_128, TWY_GROUPS, twy_run<false, false>(q, k, v, decay, rate, slots, positions, state, out, keep, scale, seqs, heads, kv_heads, width, rows, store, io_mask))
TWY_ENTRY(cuda_delta_tree_wy_128_commit, TWY_COMMIT_GROUPS, twy_run<true, false>(q, k, v, decay, rate, slots, positions, state, out, keep, scale, seqs, heads, kv_heads, width, rows, store, io_mask))
TWY_ENTRY(cuda_delta_tree_wy_128_fast, TWY_FAST_GROUPS, twy_fast_run<false>(q, k, v, decay, rate, slots, positions, state, out, keep, scale, seqs, heads, kv_heads, width, rows, store, io_mask))
TWY_ENTRY(cuda_delta_tree_wy_128_fast_commit, TWY_FAST_GROUPS, twy_fast_run<true>(q, k, v, decay, rate, slots, positions, state, out, keep, scale, seqs, heads, kv_heads, width, rows, store, io_mask))
TWY_ENTRY(cuda_delta_tree_wy_128_vd, TWY_VD_GROUPS, twy_run<false, true>(q, k, v, decay, rate, slots, positions, state, out, keep, scale, seqs, heads, kv_heads, width, rows, store, io_mask))
TWY_ENTRY(cuda_delta_tree_wy_128_vd_commit, TWY_VD_GROUPS, twy_run<true, true>(q, k, v, decay, rate, slots, positions, state, out, keep, scale, seqs, heads, kv_heads, width, rows, store, io_mask))
TWY_ENTRY(cuda_ssm_ssd_128, TWY_GROUPS, ((void)scale, ssd_run(q, k, v, decay, rate, slots, positions, state, out, keep, seqs, heads, kv_heads, width, rows, store, io_mask)))
#undef TWY_VD_GROUPS
#undef TWY_ENTRY
#undef TWY_BODY

#endif  // defined(TESSERA_CUDA)
