// Two-pass L2-resident WY GDN prefill with hi+lo BF16-pair precision.

#include "delta_tree_wy_common.cuh"

#if defined(TESSERA_CUDA)

#ifndef TWY_PREP_GROUPS
#define TWY_PREP_GROUPS 4
#endif

namespace {

// Folded lower-tri scratch: 928 u32 per chunk-head.
constexpr u64 SP_OFF_LHI = 0ull, SP_OFF_LLO = 272ull, SP_OFF_CQ = 544ull;
constexpr u64 SP_OFF_EG = 816ull, SP_OFF_CD = 848ull, SP_OFF_BR = 880ull, SP_OFF_META = 912ull, SP_WORDS = 928ull;

// Pass-1 shared workspace (24,576 B -> 4 CTAs/SM on Blackwell).
struct alignas(16) SpPrepSmem {
    u32 buf_k[TWY_CHUNK][TWY_STRIDE_K], buf_q[TWY_CHUNK][TWY_STRIDE_K];
    float L[TWY_CHUNK][TWY_CHUNK];
    union { float CQ[TWY_CHUNK][TWY_CHUNK]; u32 CQ_u[TWY_CHUNK][TWY_CHUNK]; };
};
static_assert(sizeof(SpPrepSmem) == 24576u, "SpPrepSmem size");
TESSERA_FN float& sp_paux(SpPrepSmem& sm, u32 b, u32 i) { return sm.CQ[(b << 1u) + (i >> 4u)][16u + (i & 15u)]; }
TESSERA_FN u32* sp_pmeta(SpPrepSmem& sm) { return &sm.CQ_u[10u][16u]; }

// Pass-2 shared workspace (32,768 B -> 3 CTAs/SM).
struct alignas(16) SpRecSmem {
    u32 buf_k[TWY_CHUNK][TWY_STRIDE_K];
    union {
        u32 buf_q[TWY_CHUNK][TWY_STRIDE_K];
        struct { u32 o_bf[TWY_CHUNK][16]; float cd[TWY_CHUNK]; u32 pad[TWY_CHUNK * 15u]; u32 u_hilo[2][32][TWY_STRIDE_U]; } solve;
        struct { float q[TWY_DK], k[TWY_DK], v[32], pred[4][32], out[4][32]; } seq;
    } work_a;
    union {
        u32 buf_s[2][16][TWY_STRIDE_K];
        struct { u32 l_hi[TWY_CHUNK][TWY_STRIDE_U], l_lo[TWY_CHUNK][TWY_STRIDE_U], cq_bf[TWY_CHUNK][TWY_STRIDE_U], rhs_hilo[2][16][TWY_STRIDE_U]; } tc;
        u32 kdec_lo[TWY_DK][TWY_STRIDE_U];
    } wb;
    union {
        struct { u32 v_bf[TWY_CHUNK][16]; float aux[3][TWY_CHUNK]; u32 row_idx[TWY_CHUNK]; u32 meta[12]; } aux_v;
        u32 kdec_hi[TWY_DK][TWY_STRIDE_U];
    } work_k;
};
static_assert(sizeof(SpRecSmem) == 32768u, "SpRecSmem size");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

TESSERA_FN void sp_prep_run(const void* q, const void* k, const void* decay, const void* rate, const u32* slots, const u32* positions, float* scratch, u32 heads, u32 kv_heads, u32 rows, u32 io_mask) {
    __shared__ SpPrepSmem sm;
    u32 chunk = blockIdx.x, h = blockIdx.y, r_base = chunk * TWY_CHUNK, tid = threadIdx.x;
    if (r_base >= rows || h >= heads) return;
    u32 cnt = (rows - r_base < TWY_CHUNK) ? (rows - r_base) : TWY_CHUNK;
    u32* out_chunk = reinterpret_cast<u32*>(scratch) + (u64(chunk) * u64(heads) + u64(h)) * SP_WORDS;
    if (cnt <= 3u) { if (tid == 0u) out_chunk[SP_OFF_META] = 0u; return; }
    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u, wm = warp >> 1u, wn = warp & 1u;
    u32* meta = sp_pmeta(sm);
    if (warp == 0u) {
        u32 s0 = slots[r_base], sl = (lane < cnt) ? slots[r_base + lane] : s0, po = (lane < cnt) ? positions[r_base + lane] : 0u;
        u32 prev_po = __shfl_up_sync(0xFFFFFFFFu, po, 1);
        bool ok = (s0 != 0xFFFFFFFFu) && ((lane >= cnt) || (sl == s0 && (lane == 0u || (po != 0u && po != prev_po))));
        u32 all_ok = __all_sync(0xFFFFFFFFu, ok ? 1 : 0) ? 1u : 0u;
        u32 po0 = __shfl_sync(0xFFFFFFFFu, po, 0), po_last = __shfl_sync(0xFFFFFFFFu, po, cnt - 1u);
        if (lane == 0u) { meta[0] = all_ok; meta[1] = s0; meta[2] = po0; meta[3] = po_last; meta[4] = cnt; }
    }
    __syncthreads();
    if (meta[0] == 0u) { if (tid == 0u) out_chunk[SP_OFF_META] = 0u; return; }

    u32 kh = h / (heads / kv_heads), q_fmt = io_mask & 3u, k_fmt = (io_mask >> 2u) & 3u, g_fmt = (io_mask >> 6u) & 3u, r_fmt = (io_mask >> 8u) & 3u;
    u64 qk_bits = reinterpret_cast<u64>(k) | reinterpret_cast<u64>(q);
    bool bf16_u4 = (k_fmt == 1u && q_fmt == 1u && (qk_bits & 15ull) == 0ull), f32_f4 = (k_fmt == 0u && q_fmt == 0u && (qk_bits & 15ull) == 0ull);
    bool bad = false;
    if (warp == 0u) {
        float gv = 0.0f, bv = 0.0f;
        if (lane < cnt) {
            u64 rh = u64(r_base + lane) * u64(heads) + u64(h);
            float raw_g = twy_load_io(decay, rh, g_fmt); bv = twy_load_io(rate, rh, r_fmt);
            if (!(raw_g <= 0.0f) || !(fabsf(bv) <= 16.0f)) bad = true;
            gv = fmaxf(fminf(raw_g, 0.0f), -88.0f);
        }
        sp_paux(sm, 1u, lane) = bv; float sc = gv;
#pragma unroll
        for (u32 off = 1u; off < TWY_CHUNK; off <<= 1u) { float up = __shfl_up_sync(0xFFFFFFFFu, sc, off); if (lane >= off) sc += up; }
        float gc_val = (lane < cnt) ? sc : 0.0f, gc_leaf = __shfl_sync(0xFFFFFFFFu, gc_val, cnt - 1u);
        float eg = (lane < cnt) ? __expf(gc_val) : 0.0f, cd = (lane < cnt) ? __expf(gc_leaf - gc_val) : 0.0f;
        sp_paux(sm, 0u, lane) = gc_val; sp_paux(sm, 2u, lane) = eg; sp_paux(sm, 3u, lane) = cd;
        if (!(fabsf(eg) <= 64.0f && fabsf(cd) <= 64.0f)) bad = true;
    }
    bad |= twy_load_qk_rows<false, true, true>(sm.buf_k, sm.buf_q, TwyDirectRow{r_base}, q, k, kv_heads, kh, cnt, q_fmt, k_fmt, bf16_u4, f32_f4, tid, 0x4280u, 64.0f);
    __syncthreads();

    if (!(wm == 0u && wn == 1u)) {
        float kk[2][4] = {{0}}, qk[2][4] = {{0}};
        u32 a_k = twy_smem_addr(&sm.buf_k[0][0]), a_q = twy_smem_addr(&sm.buf_q[0][0]);
        u32 ar = (wm << 4u) + (lane & 15u), br = (wn << 4u) + (((lane >> 4u) << 3u) | (lane & 7u));
        u32 ak_row = a_k + (ar << 8u), aq_row = a_q + (ar << 8u), bk_row = a_k + (br << 8u), a_sw = ar & 7u, b_sw = br & 7u, ac = lane >> 4u, bc = (lane >> 3u) & 1u;
#pragma unroll 1
        for (u32 step = 0u; step < 8u; step++) {
            u32 ka[4], qa[4], kb[4], a_off = (((step << 1u) | ac) ^ a_sw) << 4u, b_off = (((step << 1u) | bc) ^ b_sw) << 4u;
            twy_ldm4(kb, bk_row + b_off); twy_ldm4(ka, ak_row + a_off); twy_mma(kk[0], ka, kb); twy_mma(kk[1], ka, kb + 2u);
            twy_ldm4(qa, aq_row + a_off); twy_mma(qk[0], qa, kb); twy_mma(qk[1], qa, kb + 2u);
        }
        u32 r0 = (wm << 4u) + g, r1 = r0 + 8u;
        float gr0 = sp_paux(sm, 0u, r0), gr1 = sp_paux(sm, 0u, r1), br0 = sp_paux(sm, 1u, r0), br1 = sp_paux(sm, 1u, r1);
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            u32 c0 = (wn << 4u) + (ni << 3u) + (t << 1u), c1 = c0 + 1u;
            float gc0 = sp_paux(sm, 0u, c0), gc1 = sp_paux(sm, 0u, c1);
            float e00 = (r0 < cnt && c0 <= r0) ? __expf(gr0 - gc0) : 0.0f, e01 = (r0 < cnt && c1 <= r0) ? __expf(gr0 - gc1) : 0.0f;
            float e10 = (r1 < cnt && c0 <= r1) ? __expf(gr1 - gc0) : 0.0f, e11 = (r1 < cnt && c1 <= r1) ? __expf(gr1 - gc1) : 0.0f;
            if (r0 < cnt && ((c0 == r0 && !(br0 * kk[ni][0] >= -1.0f && br0 * kk[ni][0] <= 2.0f)) || (c1 == r0 && !(br0 * kk[ni][1] >= -1.0f && br0 * kk[ni][1] <= 2.0f)))) bad = true;
            if (r1 < cnt && ((c0 == r1 && !(br1 * kk[ni][2] >= -1.0f && br1 * kk[ni][2] <= 2.0f)) || (c1 == r1 && !(br1 * kk[ni][3] >= -1.0f && br1 * kk[ni][3] <= 2.0f)))) bad = true;
            float l00 = (c0 < r0) ? (br0 * e00 * kk[ni][0]) : 0.0f, l01 = (c1 < r0) ? (br0 * e01 * kk[ni][1]) : 0.0f;
            float l10 = (c0 < r1) ? (br1 * e10 * kk[ni][2]) : 0.0f, l11 = (c1 < r1) ? (br1 * e11 * kk[ni][3]) : 0.0f;
            if (!(fabsf(l00) <= 4.0f && fabsf(l01) <= 4.0f && fabsf(l10) <= 4.0f && fabsf(l11) <= 4.0f)) bad = true;
            sm.L[r0][twy_sw32(r0, c0)] = l00; sm.L[r0][twy_sw32(r0, c1)] = l01; sm.L[r1][twy_sw32(r1, c0)] = l10; sm.L[r1][twy_sw32(r1, c1)] = l11;
            if (c0 <= r0) sm.CQ[r0][twy_sw32(r0, c0)] = e00 * qk[ni][0]; if (c1 <= r0) sm.CQ[r0][twy_sw32(r0, c1)] = e01 * qk[ni][1];
            if (c0 <= r1) sm.CQ[r1][twy_sw32(r1, c0)] = e10 * qk[ni][2]; if (c1 <= r1) sm.CQ[r1][twy_sw32(r1, c1)] = e11 * qk[ni][3];
        }
    }
    if (__syncthreads_or(bad ? 1 : 0) != 0) { if (tid == 0u) out_chunk[SP_OFF_META] = 0u; return; }
    twy_invert_32x32<false>(sm.L, cnt, tid, warp, lane);

#pragma unroll 1
    for (u32 it = 0u; it < 2u; it++) {
        u32 lin = tid + (it << 7u), u = lin >> 4u, c = lin & 15u, r = (c <= u) ? (u << 1u) : (((15u - u) << 1u) + 1u), ap = (c <= u) ? c : (15u - c), a0 = ap << 1u, a1 = a0 + 1u, hi, lo;
        twy_pack_hilo((r < cnt && a0 <= r) ? sm.L[r][twy_sw32(r, a0)] : 0.0f, (r < cnt && a1 <= r) ? sm.L[r][twy_sw32(r, a1)] : 0.0f, hi, lo);
        out_chunk[SP_OFF_LHI + lin] = hi; out_chunk[SP_OFF_LLO + lin] = lo;
        out_chunk[SP_OFF_CQ + lin] = twy_pack_bf16((r < cnt && a0 <= r) ? sm.CQ[r][twy_sw32(r, a0)] : 0.0f, (r < cnt && a1 <= r) ? sm.CQ[r][twy_sw32(r, a1)] : 0.0f);
    }
    if (tid < 16u) {
        u32 r = (tid << 1u) + 1u, a0 = tid << 1u, a1 = a0 + 1u, hi, lo;
        twy_pack_hilo((r < cnt) ? sm.L[r][twy_sw32(r, a0)] : 0.0f, (r < cnt) ? sm.L[r][twy_sw32(r, a1)] : 0.0f, hi, lo);
        out_chunk[SP_OFF_LHI + 256u + tid] = hi; out_chunk[SP_OFF_LLO + 256u + tid] = lo;
        out_chunk[SP_OFF_CQ + 256u + tid] = twy_pack_bf16((r < cnt) ? sm.CQ[r][twy_sw32(r, a0)] : 0.0f, (r < cnt) ? sm.CQ[r][twy_sw32(r, a1)] : 0.0f);
    }
    if (warp == 0u) {
        out_chunk[SP_OFF_EG + lane] = __float_as_uint(sp_paux(sm, 2u, lane));
        out_chunk[SP_OFF_CD + lane] = __float_as_uint(sp_paux(sm, 3u, lane));
        out_chunk[SP_OFF_BR + lane] = __float_as_uint(sp_paux(sm, 1u, lane));
        if (lane < 5u) out_chunk[SP_OFF_META + lane] = meta[lane];
    }
}

TESSERA_FN void sp_unpack3(u32 l_hi[TWY_CHUNK][TWY_STRIDE_U], u32 l_lo[TWY_CHUNK][TWY_STRIDE_U], u32 cq_bf[TWY_CHUNK][TWY_STRIDE_U], const u32* sc, u32 tid) {
    u32 h0 = __ldg(sc + SP_OFF_LHI + tid), h1 = __ldg(sc + SP_OFF_LHI + tid + 128u);
    u32 l0 = __ldg(sc + SP_OFF_LLO + tid), l1 = __ldg(sc + SP_OFF_LLO + tid + 128u);
    u32 q0 = __ldg(sc + SP_OFF_CQ + tid), q1 = __ldg(sc + SP_OFF_CQ + tid + 128u);
    u32 hs[2] = {h0, h1}, ls[2] = {l0, l1}, qs[2] = {q0, q1};
#pragma unroll
    for (u32 it = 0u; it < 2u; it++) {
        u32 lin = tid + (it << 7u), u = lin >> 4u, c = lin & 15u;
        if (c <= u) {
            u32 r = u << 1u, sw = twy_sw16(r, c);
            l_hi[r][sw] = hs[it]; l_lo[r][sw] = ls[it]; cq_bf[r][sw] = qs[it];
        } else {
            u32 re = u << 1u, ro = re + 1u, swe = twy_sw16(re, c), swo = twy_sw16(ro, c);
            u32 rv = ((15u - u) << 1u) + 1u, ap = 15u - c, swv = twy_sw16(rv, ap);
            l_hi[re][swe] = 0u; l_lo[re][swe] = 0u; cq_bf[re][swe] = 0u;
            l_hi[ro][swo] = 0u; l_lo[ro][swo] = 0u; cq_bf[ro][swo] = 0u;
            l_hi[rv][swv] = hs[it]; l_lo[rv][swv] = ls[it]; cq_bf[rv][swv] = qs[it];
        }
    }
    if (tid < 16u) {
        u32 r = (tid << 1u) + 1u, sw = twy_sw16(r, tid);
        l_hi[r][sw] = __ldg(sc + SP_OFF_LHI + 256u + tid);
        l_lo[r][sw] = __ldg(sc + SP_OFF_LLO + 256u + tid);
        cq_bf[r][sw] = __ldg(sc + SP_OFF_CQ + 256u + tid);
    }
}
TESSERA_FN void sp_scan_chunk(const u32* slots, const u32* positions, u32 limit, u32 s, u32* row_idx, u32* meta, u32 cursor, u32 l_loaded, u32 l_prev, u32 warp, u32 lane) {
    if (warp == 0u && lane == 0u) {
        u32 c = 0u, cur = cursor, act = 0u, ld = l_loaded, pv = l_prev, l_dup = 0xFFFFFFFFu;
        while (cur < limit && c < TWY_CHUNK) {
            if (slots[cur] != s) { cur++; continue; }
            u32 po = positions[cur];
            if (ld == 0u) { ld = 1u; act = (po == 0u) ? 2u : 1u; }
            else if (po == pv) { if (c > 0u) break; l_dup = cur; cur++; break; }
            else if (po == 0u) { if (c > 0u) break; act = 2u; }
            row_idx[c++] = cur++; pv = po;
        }
        meta[0] = c; meta[1] = cur; meta[2] = act; meta[3] = l_dup; meta[4] = pv;
    }
    __syncthreads();
}
template <typename SeqS> TESSERA_FN void sp_seq_step(SeqS& seq, float s_reg[2][TWY_NT][4], const void* q, const void* k, const void* v, const void* decay, const void* rate, void* out, float scale, u32 heads, u32 kv_heads, u32 width, u32 h, u32 kh, u32 v_base, u32 row, u32 io_mask, u32 tid, u32 warp, u32 g, u32 t) {
    u32 q_fmt = io_mask & 3u, k_fmt = (io_mask >> 2u) & 3u, v_fmt = (io_mask >> 4u) & 3u, g_fmt = (io_mask >> 6u) & 3u, r_fmt = (io_mask >> 8u) & 3u, o_fmt = (io_mask >> 10u) & 3u;
    u64 rh = u64(row) * u64(heads) + u64(h), kq = (u64(row) * u64(kv_heads) + u64(kh)) * u64(TWY_DK) + u64(tid);
    float fade = expf(twy_load_io(decay, rh, g_fmt)), bv = twy_load_io(rate, rh, r_fmt);
    seq.q[tid] = twy_load_io(q, kq, q_fmt); seq.k[tid] = twy_load_io(k, kq, k_fmt);
    if (tid < TWY_VTILE) seq.v[tid] = (v_base + tid < width) ? twy_load_io(v, rh * u64(width) + u64(v_base + tid), v_fmt) : 0.0f;
    __syncthreads();
#pragma unroll
    for (u32 ni = 0u; ni < TWY_NT; ni++) {
        u32 vl = (ni << 3u) + (t << 1u); float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 d0 = (warp << 5u) + (mi << 4u) + g; float k0 = seq.k[d0], k1 = seq.k[d0 + 8u];
            s_reg[mi][ni][0] *= fade; s_reg[mi][ni][1] *= fade; s_reg[mi][ni][2] *= fade; s_reg[mi][ni][3] *= fade;
            p0 = fmaf(s_reg[mi][ni][0], k0, fmaf(s_reg[mi][ni][2], k1, p0)); p1 = fmaf(s_reg[mi][ni][1], k0, fmaf(s_reg[mi][ni][3], k1, p1));
        }
        p0 = twy_reduce_g(p0); p1 = twy_reduce_g(p1); if (g == 0u) { seq.pred[warp][vl] = p0; seq.pred[warp][vl + 1u] = p1; }
    }
    __syncthreads();
#pragma unroll
    for (u32 ni = 0u; ni < TWY_NT; ni++) {
        u32 vl = (ni << 3u) + (t << 1u);
        float pr0 = seq.pred[0][vl] + seq.pred[1][vl] + seq.pred[2][vl] + seq.pred[3][vl], pr1 = seq.pred[0][vl + 1u] + seq.pred[1][vl + 1u] + seq.pred[2][vl + 1u] + seq.pred[3][vl + 1u];
        float d0v = bv * (seq.v[vl] - pr0), d1v = bv * (seq.v[vl + 1u] - pr1), o0 = 0.0f, o1 = 0.0f;
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 d0 = (warp << 5u) + (mi << 4u) + g; float k0 = seq.k[d0], k1 = seq.k[d0 + 8u], q0 = seq.q[d0], q1 = seq.q[d0 + 8u];
            s_reg[mi][ni][0] = fmaf(k0, d0v, s_reg[mi][ni][0]); s_reg[mi][ni][1] = fmaf(k0, d1v, s_reg[mi][ni][1]);
            s_reg[mi][ni][2] = fmaf(k1, d0v, s_reg[mi][ni][2]); s_reg[mi][ni][3] = fmaf(k1, d1v, s_reg[mi][ni][3]);
            o0 = fmaf(s_reg[mi][ni][0], q0, fmaf(s_reg[mi][ni][2], q1, o0)); o1 = fmaf(s_reg[mi][ni][1], q0, fmaf(s_reg[mi][ni][3], q1, o1));
        }
        o0 = twy_reduce_g(o0); o1 = twy_reduce_g(o1); if (g == 0u) { seq.out[warp][vl] = o0; seq.out[warp][vl + 1u] = o1; }
    }
    __syncthreads();
    if (tid < TWY_VTILE && v_base + tid < width) { float ov = seq.out[0][tid] + seq.out[1][tid] + seq.out[2][tid] + seq.out[3][tid]; twy_store_io(out, rh * u64(width) + u64(v_base + tid), ov * scale, o_fmt); }
    __syncthreads();
}

TESSERA_FN void sp_rec_run(const void* q, const void* k, const void* v, const void* decay, const void* rate, const u32* slots, const u32* positions, const float* scratch, const float* state, void* out, float* keep, float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store, u32 io_mask) {
    __shared__ SpRecSmem sm;
    u32 v_tiles = (width + TWY_VTILE - 1u) / TWY_VTILE, v_tile = blockIdx.x % v_tiles, sh = blockIdx.x / v_tiles;
    u32 s = sh / heads, h = sh % heads, v_base = v_tile * TWY_VTILE, tid = threadIdx.x;
    if (s >= seqs || rows == 0u || !twy_slot_hit(slots, rows, s, tid)) return;
    u32 kh = h / (heads / kv_heads), warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u, wm = warp >> 1u, wn = warp & 1u;
    u32 q_fmt = io_mask & 3u, k_fmt = (io_mask >> 2u) & 3u, v_fmt = (io_mask >> 4u) & 3u, o_fmt = (io_mask >> 10u) & 3u;
    u64 qk_bits = reinterpret_cast<u64>(k) | reinterpret_cast<u64>(q);
    bool bf16_u4 = (k_fmt == 1u && q_fmt == 1u && (qk_bits & 15ull) == 0ull), f32_f4 = (k_fmt == 0u && q_fmt == 0u && (qk_bits & 15ull) == 0ull);
    bool v_bf16_u4 = (v_fmt == 1u && (reinterpret_cast<u64>(v) & 15ull) == 0ull), o_bf16_u4 = (o_fmt == 1u && (reinterpret_cast<u64>(out) & 15ull) == 0ull);
    u64 state_base = u64(sh) * u64(TWY_DK) * u64(width) + u64(v_base);
    u32 loaded = 0u, prev_pos = 0xFFFFFFFFu, prev_row = 0xFFFFFFFFu, cursor = 0u;
    u32 r0 = (wm << 4u) + g, r1 = r0 + 8u, c0 = (wn << 3u) + (t << 1u), c1 = c0 + 1u, ap0 = r0 >> 1u;
    float s_reg[2][TWY_NT][4]; twy_zero_s<TWY_NT>(s_reg);

    while (cursor < rows) {
        if ((cursor & 31u) == 0u) {
            u32 chunk = cursor >> 5u;
            const u32* sc = reinterpret_cast<const u32*>(scratch) + (u64(chunk) * u64(heads) + u64(h)) * SP_WORDS;
            u32 m_ok = __ldg(sc + SP_OFF_META + 0u), m_slot = __ldg(sc + SP_OFF_META + 1u);
            if (m_ok == 1u && m_slot != s) { cursor += __ldg(sc + SP_OFF_META + 4u); continue; }
            u32 m_pos0 = (m_ok == 1u) ? __ldg(sc + SP_OFF_META + 2u) : 0u;
            if (m_ok == 1u && (loaded == 0u || m_pos0 != prev_pos)) {
                u32 m_pos_last = __ldg(sc + SP_OFF_META + 3u), cnt = __ldg(sc + SP_OFF_META + 4u), r_base = cursor;
                if (loaded == 0u) { if (m_pos0 == 0u) twy_zero_s<TWY_NT>(s_reg); else twy_load_s<TWY_NT>(s_reg, state, state_base, width, v_base, warp, g, t); }
                else if (m_pos0 == 0u) twy_zero_s<TWY_NT>(s_reg);
                loaded = 1u; prev_pos = m_pos_last; prev_row = r_base + cnt - 1u; cursor += cnt;

                twy_load_qk_rows<false, true, false>(sm.buf_k, sm.work_a.buf_q, TwyDirectRow{r_base}, q, k, kv_heads, kh, cnt, q_fmt, k_fmt, bf16_u4, f32_f4, tid, 0x4280u, 64.0f);
                twy_pack_s0_hilo(sm.wb.buf_s, s_reg, 0u, warp, g, t);
                if (v_bf16_u4) {
                    u32 vr = (TWY_VH == 2u) ? (tid >> 2u) : (tid >> 1u), vc4 = (TWY_VH == 2u) ? (tid & 3u) : (tid & 1u), vc8 = vc4 << 3u;
                    if (vr < TWY_CHUNK) *reinterpret_cast<uint4*>(&sm.work_k.aux_v.v_bf[vr][(vc4 ^ (vr & 3u)) << 2u]) = (vr < cnt && v_base + vc8 < width) ? reinterpret_cast<const uint4*>(v)[((u64(r_base + vr) * u64(heads) + u64(h)) * u64(width) + u64(v_base + vc8)) >> 3u] : make_uint4(0u, 0u, 0u, 0u);
                }
                if (warp == 0u) {
                    sm.work_k.aux_v.aux[0][lane] = __uint_as_float(__ldg(sc + SP_OFF_EG + lane));
                    sm.work_k.aux_v.aux[1][lane] = __uint_as_float(__ldg(sc + SP_OFF_CD + lane));
                    sm.work_k.aux_v.aux[2][lane] = __uint_as_float(__ldg(sc + SP_OFF_BR + lane));
                }
                __syncthreads();

                u32 a_k = twy_smem_addr(&sm.buf_k[0][0]), a_q = twy_smem_addr(&sm.work_a.buf_q[0][0]), a_s0 = twy_smem_addr(&sm.wb.buf_s[0][0][0]), a_s1 = twy_smem_addr(&sm.wb.buf_s[1][0][0]);
                float pk[TWY_VH][4] = {{0.0f}}, pq[TWY_VH][4] = {{0.0f}};
                twy_gemm_kq_s_k64<true, false, false>(pk[0], pq[0], a_k, a_q, a_s0, a_s1, wm << 4u, wn << 3u);
                if constexpr (TWY_VH == 2u) { __syncthreads(); twy_pack_s0_hilo(sm.wb.buf_s, s_reg, 2u, warp, g, t); __syncthreads(); twy_gemm_kq_s_k64<true, false, false>(pk[1], pq[1], a_k, a_q, a_s0, a_s1, wm << 4u, wn << 3u); }
                __syncthreads();

                sp_unpack3(sm.wb.tc.l_hi, sm.wb.tc.l_lo, sm.wb.tc.cq_bf, sc, tid);
                float eg0 = sm.work_k.aux_v.aux[0][r0], eg1 = sm.work_k.aux_v.aux[0][r1], br0 = sm.work_k.aux_v.aux[2][r0], br1 = sm.work_k.aux_v.aux[2][r1];
                u32 ks = (cnt <= 16u) ? 1u : 2u;
#pragma unroll
                for (u32 vh = 0u; vh < TWY_VH; vh++)
                    twy_solve_vtile(sm.wb.tc, sm.work_k.aux_v.v_bf, sm.work_a.solve.u_hilo, pq[vh], pk[vh], v, heads, h, width, v_fmt, v_bf16_u4, r_base + r0, r_base + r1, eg0, eg1, br0, br1, vh, v_base, r0, r1, c0, c1, cnt, ap0, g, t, wm, wn, lane, ks);

                bool need_state = (store != 0u) || (cursor < rows);
                float dec_leaf = need_state ? sm.work_k.aux_v.aux[0][cnt - 1u] : 0.0f;
                if (o_bf16_u4) {
                    for (u32 vh = 0u; vh < TWY_VH; vh++) { u32 col4 = (vh << 1u) | wn; sm.work_a.solve.o_bf[r0][((col4 ^ (r0 & 3u)) << 2u) | t] = twy_pack_bf16(pq[vh][0] * scale, pq[vh][1] * scale); sm.work_a.solve.o_bf[r1][((col4 ^ (r1 & 3u)) << 2u) | t] = twy_pack_bf16(pq[vh][2] * scale, pq[vh][3] * scale); }
                    if (need_state && warp == 0u) sm.work_a.solve.cd[lane] = sm.work_k.aux_v.aux[1][lane];
                    __syncthreads();
                    u32 orow = (TWY_VH == 2u) ? (tid >> 2u) : (tid >> 1u), oc4 = (TWY_VH == 2u) ? (tid & 3u) : (tid & 1u), oc8 = oc4 << 3u;
                    if (orow < cnt && v_base + oc8 < width) reinterpret_cast<uint4*>(out)[((u64(r_base + orow) * u64(heads) + u64(h)) * u64(width) + u64(v_base + oc8)) >> 3u] = *reinterpret_cast<const uint4*>(&sm.work_a.solve.o_bf[orow][(oc4 ^ (orow & 3u)) << 2u]);
                } else {
                    for (u32 vh = 0u; vh < TWY_VH; vh++) { u32 vb = v_base + (vh << 4u); if (vb + c0 < width) { if (r0 < cnt) twy_store_pair(out, (u64(r_base + r0) * u64(heads) + u64(h)) * u64(width) + u64(vb + c0), pq[vh][0] * scale, pq[vh][1] * scale, o_fmt, vb + c1 < width); if (r1 < cnt) twy_store_pair(out, (u64(r_base + r1) * u64(heads) + u64(h)) * u64(width) + u64(vb + c0), pq[vh][2] * scale, pq[vh][3] * scale, o_fmt, vb + c1 < width); } }
                    if (need_state) { if (warp == 0u) sm.work_a.solve.cd[lane] = sm.work_k.aux_v.aux[1][lane]; __syncthreads(); }
                }
                if (!need_state) break;
                twy_scale_s<TWY_NT>(s_reg, dec_leaf);
#pragma unroll 1
                for (u32 it = 0u; it < 8u; it++) {
                    u32 lin = tid + (it << 7u), dp = lin >> 4u, ap = lin & 15u, a0 = ap << 1u, a1 = a0 + 1u, d0 = dp << 1u, hi0, lo0, hi1, lo1;
                    u32 pk0 = sm.buf_k[a0][twy_sw64(a0, dp)], pk1 = sm.buf_k[a1][twy_sw64(a1, dp)];
                    float s0 = sm.work_a.solve.cd[a0], s1 = sm.work_a.solve.cd[a1];
                    twy_pack_hilo(prim::from_bf16(u16(pk0)) * s0, prim::from_bf16(u16(pk1)) * s1, hi0, lo0);
                    twy_pack_hilo(prim::from_bf16(u16(pk0 >> 16u)) * s0, prim::from_bf16(u16(pk1 >> 16u)) * s1, hi1, lo1);
                    u32 sw0 = twy_sw16(d0, ap), sw1 = twy_sw16(d0 + 1u, ap);
                    sm.work_k.kdec_hi[d0][sw0] = hi0; sm.wb.kdec_lo[d0][sw0] = lo0; sm.work_k.kdec_hi[d0 + 1u][sw1] = hi1; sm.wb.kdec_lo[d0 + 1u][sw1] = lo1;
                }
                __syncthreads();
                twy_gemm_state_update<false, false>(s_reg, twy_smem_addr(&sm.work_k.kdec_hi[0][0]), twy_smem_addr(&sm.wb.kdec_lo[0][0]), twy_smem_addr(&sm.work_a.solve.u_hilo[0][0][0]), twy_smem_addr(&sm.work_a.solve.u_hilo[1][0][0]), warp, 0u, ks);
                __syncthreads();
                continue;
            }
        }
        // Ragged fallback resyncs at the next 32-row boundary.
        u32 limit = (cursor & ~31u) + TWY_CHUNK; if (limit > rows) limit = rows;
        sp_scan_chunk(slots, positions, limit, s, sm.work_k.aux_v.row_idx, sm.work_k.aux_v.meta, cursor, loaded, prev_pos, warp, lane);
        u32 cnt = sm.work_k.aux_v.meta[0], next_cur = sm.work_k.aux_v.meta[1], action = sm.work_k.aux_v.meta[2], dup_r = sm.work_k.aux_v.meta[3], new_prev = sm.work_k.aux_v.meta[4];
        if (dup_r != 0xFFFFFFFFu) {
            if (tid < TWY_VTILE && v_base + tid < width) twy_copy_io(out, (u64(dup_r) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid), (prev_row != 0xFFFFFFFFu) ? ((u64(prev_row) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid)) : 0ull, prev_row != 0xFFFFFFFFu, o_fmt);
            __syncthreads(); cursor = next_cur; continue;
        }
        if (cnt == 0u) { __syncthreads(); cursor = next_cur; continue; }
        loaded = 1u; prev_pos = new_prev; prev_row = sm.work_k.aux_v.row_idx[cnt - 1u]; cursor = next_cur;
        if (action == 2u) twy_zero_s<TWY_NT>(s_reg); else if (action == 1u) twy_load_s<TWY_NT>(s_reg, state, state_base, width, v_base, warp, g, t);
#pragma unroll 1
        for (u32 step = 0u; step < cnt; step++)
            sp_seq_step(sm.work_a.seq, s_reg, q, k, v, decay, rate, out, scale, heads, kv_heads, width, h, kh, v_base, sm.work_k.aux_v.row_idx[step], io_mask, tid, warp, g, t);
    }
    if (store != 0u && loaded != 0u) twy_store_s<TWY_NT>(s_reg, keep, state_base, width, v_base, warp, g, t);
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

}  // namespace

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define TWY_SP_PREP_BODY sp_prep_run(q, k, decay, rate, slots, positions, scratch, heads, kv_heads, rows, io_mask)
#define TWY_SP_REC_BODY sp_rec_run(q, k, v, decay, rate, slots, positions, scratch, state, out, keep, scale, seqs, heads, kv_heads, width, rows, store, io_mask)
#else
#define TWY_SP_PREP_BODY (void)q; (void)k; (void)decay; (void)rate; (void)slots; (void)positions; (void)scratch; (void)heads; (void)kv_heads; (void)rows; (void)io_mask
#define TWY_SP_REC_BODY (void)q; (void)k; (void)v; (void)decay; (void)rate; (void)slots; (void)positions; (void)scratch; (void)state; (void)out; (void)keep; (void)scale; (void)seqs; (void)heads; (void)kv_heads; (void)width; (void)rows; (void)store; (void)io_mask
#endif

extern "C" __global__ __launch_bounds__(TWY_THREADS, TWY_PREP_GROUPS) void cuda_delta_tree_wy_128_prep(
    const void* q, const void* k, const void* decay, const void* rate,
    const u32* slots, const u32* positions, float* scratch,
    u32 heads, u32 kv_heads, u32 rows, u32 io_mask) { TWY_SP_PREP_BODY; }

extern "C" __global__ __launch_bounds__(TWY_THREADS, TWY_GROUPS) void cuda_delta_tree_wy_128_rec(
    const void* q, const void* k, const void* v, const void* decay, const void* rate,
    const u32* slots, const u32* positions, const float* scratch, const float* state,
    void* out, float* keep, float scale,
    u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store, u32 io_mask) { TWY_SP_REC_BODY; }

#undef TWY_SP_PREP_BODY
#undef TWY_SP_REC_BODY

#endif  // defined(TESSERA_CUDA)
