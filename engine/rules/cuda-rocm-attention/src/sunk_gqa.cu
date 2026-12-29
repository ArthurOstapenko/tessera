// Blackwell FP8 GQA2x long-context ragged prefill attention.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "sunk_cuda.cuh"

using namespace tessera;
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 GQA_D = 128u, GQA_BK = 64u, GQA_KS = 4u, GQA_DT = 16u;
constexpr u32 GQA_NT = 8u, GQA_PKS = 2u, GQA_BQR = 16u, GQA_TILE = 8u;
constexpr u32 GQA_PART = (GQA_D / 2u) + 2u;

struct GqaSmem {
    alignas(16) u8 s_k[2][GQA_BK][GQA_D];
    union {
        alignas(16) u8 s_v[2][GQA_BK][GQA_D];
        struct { u32 from_s[GQA_BQR], to_s[GQA_BQR]; } span;
    };
    alignas(16) u32 q_s[CS_WARPS][2u][GQA_KS][TESSERA_LANES][4u];
    float q_inv_s[CS_WARPS][2u][GQA_BQR];
    u32 meta[16];
};

TESSERA_FN void gqa_stage_full(
    u8 (&dst)[GQA_BK][GQA_D], const u8* buf, const u8* hbuf, u32 slot, u32 shkv, u32 kv_heads,
    u32 k0, u32 ring_row, u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask,
    const u32* page_table, u32 tid) {
    constexpr u32 VECS = GQA_D / 16u, RSTEP = CS_THREADS / VECS, STEPS = GQA_BK / RSTEP;
    u32 vec_id = tid & (VECS - 1u), kc = vec_id * 16u, base_kr = tid / VECS;
    u32 leader = (tid % TESSERA_LANES) & ~(VECS - 1u);
    u64 fast_row0 = 0ull;
    if (cs_fast_row0(slot, k0, GQA_BK, ring_row, kept_mode, kept_param, page_shift, page_mask, page_table, fast_row0)) {
        u64 stride = u64(RSTEP) * kv_heads * u64(GQA_D);
        const u8* ptr = buf + ((fast_row0 + base_kr) * kv_heads + shkv) * u64(GQA_D) + kc;
#pragma unroll
        for (u32 st = 0u; st < STEPS; st++) {
            u32 kr = base_kr + st * RSTEP;
            cs_cp_async16(&dst[kr][cs_swiz8<GQA_D>(kr, kc)], ptr);
            ptr += stride;
        }
        return;
    }
    if (kept_mode == 1u && kept_param >= GQA_BK) {
#pragma unroll
        for (u32 st = 0u; st < STEPS; st++) {
            u32 kr = base_kr + st * RSTEP, rr = ring_row + kr;
            if (rr >= kept_param) rr -= kept_param;
            u64 off = ((u64(slot) * kept_param + rr) * kv_heads + shkv) * u64(GQA_D) + kc;
            cs_cp_async16(&dst[kr][cs_swiz8<GQA_D>(kr, kc)], buf + off);
        }
        return;
    }
#pragma unroll 1
    for (u32 st = 0u; st < STEPS; st++) {
        u32 kr = base_kr + st * RSTEP; u64 row = 0ull; bool is_host = false;
        if (vec_id == 0u) row = cs_kept_row(slot, k0 + kr, kept_mode, kept_param, page_shift, page_mask, page_table, is_host);
        row = __shfl_sync(0xffffffffu, row, leader);
        is_host = __shfl_sync(0xffffffffu, u32(is_host), leader) != 0u;
        u32 sc = cs_swiz8<GQA_D>(kr, kc);
        u64 off = (row * kv_heads + shkv) * u64(GQA_D) + kc;
        if (is_host) *reinterpret_cast<uint4*>(&dst[kr][sc]) = *reinterpret_cast<const uint4*>(hbuf + off);
        else cs_cp_async16(&dst[kr][sc], buf + off);
    }
}

TESSERA_FN void gqa_stage_mask(
    u8 (&dst)[GQA_BK][GQA_D], const u8* buf, const u8* hbuf, u32 slot, u32 shkv, u32 kv_heads,
    u32 k0, u32 k_end, u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask,
    const u32* page_table, u32 tid) {
    constexpr u32 VECS = GQA_D / 16u, RSTEP = CS_THREADS / VECS, STEPS = GQA_BK / RSTEP;
    u32 vec_id = tid & (VECS - 1u), kc = vec_id * 16u, base_kr = tid / VECS;
    u32 leader = (tid % TESSERA_LANES) & ~(VECS - 1u), kt = min(GQA_BK, k_end - k0);
#pragma unroll 1
    for (u32 st = 0u; st < STEPS; st++) {
        u32 kr = base_kr + st * RSTEP; u64 row = 0ull; bool is_host = false;
        if (kept_mode == 0u) row = (kr < kt) ? (u64(slot) * kept_param + k0 + kr) : 0ull;
        else {
            if (vec_id == 0u && kr < kt)
                row = cs_kept_row(slot, k0 + kr, kept_mode, kept_param, page_shift, page_mask, page_table, is_host);
            row = __shfl_sync(0xffffffffu, row, leader);
            is_host = __shfl_sync(0xffffffffu, u32(is_host), leader) != 0u;
        }
        u32 sc = cs_swiz8<GQA_D>(kr, kc);
        u64 off = (row * kv_heads + shkv) * u64(GQA_D) + kc;
        if (kr < kt && is_host) *reinterpret_cast<uint4*>(&dst[kr][sc]) = *reinterpret_cast<const uint4*>(hbuf + off);
        else cs_cp_async(&dst[kr][sc], (kr < kt) ? (buf + off) : buf, (kr < kt) ? 16u : 0u);
    }
}

TESSERA_FN void gqa_qk(
    const GqaSmem& sm, u32 b_idx, u32 warp, u32 lane,
    float (&sc0)[GQA_NT][4], float (&sc1)[GQA_NT][4]) {
#pragma unroll
    for (u32 nt = 0u; nt < GQA_NT; nt++) {
        sc0[nt][0] = sc0[nt][1] = sc0[nt][2] = sc0[nt][3] = 0.0f;
        sc1[nt][0] = sc1[nt][1] = sc1[nt][2] = sc1[nt][3] = 0.0f;
    }
#pragma unroll 2
    for (u32 ks = 0u; ks < GQA_KS; ks++) {
        uint4 qv0 = *reinterpret_cast<const uint4*>(sm.q_s[warp][0][ks][lane]);
        uint4 qv1 = *reinterpret_cast<const uint4*>(sm.q_s[warp][1][ks][lane]);
        u32 qa0[4] = {qv0.x, qv0.y, qv0.z, qv0.w};
        u32 qa1[4] = {qv1.x, qv1.y, qv1.z, qv1.w};
#pragma unroll
        for (u32 nt = 0u; nt < GQA_NT; nt += 2u) {
            u32 kr = (nt + (lane >> 4u)) * 8u + (lane & 7u), kb[4];
            cs_ldm_x4(kb, &sm.s_k[b_idx][kr][cs_swiz8<GQA_D>(kr, ks * 32u + ((lane & 8u) << 1u))]);
            cs_mma_fp8(sc0[nt], qa0, kb);
            cs_mma_fp8(sc1[nt], qa1, kb);
            cs_mma_fp8(sc0[nt + 1u], qa0, kb + 2u);
            cs_mma_fp8(sc1[nt + 1u], qa1, kb + 2u);
        }
    }
}

TESSERA_FN void gqa_pv(
    const GqaSmem& sm, u32 b_idx, u32 lane,
    float (&o_acc0)[GQA_DT][4], float (&o_acc1)[GQA_DT][4],
    const u32 (&p_a0)[GQA_PKS][4], const u32 (&p_a1)[GQA_PKS][4]) {
#pragma unroll
    for (u32 ks = 0u; ks < GQA_PKS; ks++) {
        u32 vr = ks * 32u + lane;
#pragma unroll
        for (u32 dt = 0u; dt < GQA_DT; dt += 2u) {
            u32 raw[4];
            cs_ldm_x4_t(raw, &sm.s_v[b_idx][vr][cs_swiz8<GQA_D>(vr, dt * 8u)]);
            u32 vb[2] = {__byte_perm(raw[0], raw[1], 0x6420u), __byte_perm(raw[2], raw[3], 0x6420u)};
            cs_mma_fp8(o_acc0[dt], p_a0[ks], vb);
            cs_mma_fp8(o_acc1[dt], p_a1[ks], vb);
            vb[0] = __byte_perm(raw[0], raw[1], 0x7531u);
            vb[1] = __byte_perm(raw[2], raw[3], 0x7531u);
            cs_mma_fp8(o_acc0[dt + 1u], p_a0[ks], vb);
            cs_mma_fp8(o_acc1[dt + 1u], p_a1[ks], vb);
        }
    }
}

TESSERA_FN void gqa_store_part(
    u32* out_u32, const float (&o_acc)[GQA_DT][4], u32 idx0,
    u32 row, u32 hq, u32 heads, u32 split_id, u32 num_splits,
    float m_val, float l_val, u32 l) {
    u64 base = ((u64(row) * heads + hq) * num_splits + split_id) * u64(GQA_PART);
    u32* dst = out_u32 + base;
    if (l == 0u) {
        dst[0] = __float_as_uint((l_val > 0.0f) ? m_val : CS_FLOOR);
        dst[1] = __float_as_uint(l_val);
    }
    float s = (l_val > 0.0f) ? ((1.0f / 256.0f) / l_val) : 0.0f;
#pragma unroll
    for (u32 dt = 0u; dt < GQA_DT; dt += 2u) {
        u32 w0 = cs_pack_bf16(o_acc[dt][idx0] * s, o_acc[dt + 1u][idx0] * s);
        u32 w1 = cs_pack_bf16(o_acc[dt][idx0 + 1u] * s, o_acc[dt + 1u][idx0 + 1u] * s);
        *reinterpret_cast<uint2*>(dst + 2u + dt * 4u + (l << 1u)) = make_uint2(w0, w1);
    }
}

template <bool MASKED>
TESSERA_FN void gqa_softmax_pack(
    GqaSmem& sm, u32 warp, u32 rbase, u32 l, u32 r0_loc, u32 r1_loc,
    float (&sc)[GQA_NT][4], float (&o_acc)[GQA_DT][4], u32 (&p_a)[GQA_PKS][4],
    u32 hh, float& ml_m, float& ml_l) {
    float m0 = __shfl_sync(0xffffffffu, ml_m, rbase + hh * 2u);
    float m1 = __shfl_sync(0xffffffffu, ml_m, rbase + hh * 2u + 1u);
    float tm0 = CS_FLOOR, tm1 = CS_FLOOR;
#pragma unroll
    for (u32 nt = 0u; nt < GQA_NT; nt++) {
        tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
        tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
    }
    float q0_i = MASKED ? 1.0f : sm.q_inv_s[warp][hh][r0_loc];
    float q1_i = MASKED ? 1.0f : sm.q_inv_s[warp][hh][r1_loc];
    float nm0 = fmaxf(m0, MASKED ? cs_row_max4(tm0) : (cs_row_max4(tm0) * q0_i));
    float nm1 = fmaxf(m1, MASKED ? cs_row_max4(tm1) : (cs_row_max4(tm1) * q1_i));
    float ms0 = (!MASKED || nm0 > CS_CUT) ? nm0 : 0.0f;
    float ms1 = (!MASKED || nm1 > CS_CUT) ? nm1 : 0.0f;
    float a0 = (m0 > CS_CUT) ? cs_exp2(m0 - ms0) : 0.0f;
    float a1 = (m1 > CS_CUT) ? cs_exp2(m1 - ms1) : 0.0f;
    if (__any_sync(0xffffffffu, (a0 != 1.0f) | (a1 != 1.0f))) {
#pragma unroll
        for (u32 dt = 0u; dt < GQA_DT; dt++) {
            o_acc[dt][0] *= a0; o_acc[dt][1] *= a0;
            o_acc[dt][2] *= a1; o_acc[dt][3] *= a1;
        }
    }
    float ms0_e = ms0 - 8.0f, ms1_e = ms1 - 8.0f, rs0 = 0.0f, rs1 = 0.0f;
#pragma unroll
    for (u32 nt = 0u; nt < GQA_NT; nt++) {
        float p0, p1, p2, p3;
        if constexpr (MASKED) {
            p0 = (sc[nt][0] > CS_CUT) ? cs_exp2(sc[nt][0] - ms0_e) : 0.0f;
            p1 = (sc[nt][1] > CS_CUT) ? cs_exp2(sc[nt][1] - ms0_e) : 0.0f;
            p2 = (sc[nt][2] > CS_CUT) ? cs_exp2(sc[nt][2] - ms1_e) : 0.0f;
            p3 = (sc[nt][3] > CS_CUT) ? cs_exp2(sc[nt][3] - ms1_e) : 0.0f;
        } else {
            p0 = cs_exp2(fmaf(sc[nt][0], q0_i, -ms0_e));
            p1 = cs_exp2(fmaf(sc[nt][1], q0_i, -ms0_e));
            p2 = cs_exp2(fmaf(sc[nt][2], q1_i, -ms1_e));
            p3 = cs_exp2(fmaf(sc[nt][3], q1_i, -ms1_e));
        }
        rs0 += p0 + p1; rs1 += p2 + p3;
        u32 ksp = nt >> 2u, hi = nt & 2u, e0 = cs_e4m3x2(p0, p1), e1 = cs_e4m3x2(p2, p3);
        if ((nt & 1u) == 0u) { p_a[ksp][hi] = e0; p_a[ksp][hi + 1u] = e1; }
        else { p_a[ksp][hi] |= e0 << 16u; p_a[ksp][hi + 1u] |= e1 << 16u; }
    }
    float sv0 = cs_row_sum4(rs0 * (1.0f / 256.0f)), sv1 = cs_row_sum4(rs1 * (1.0f / 256.0f));
    if (l == hh * 2u) { ml_m = nm0; ml_l = fmaf(ml_l, a0, sv0); }
    else if (l == hh * 2u + 1u) { ml_m = nm1; ml_l = fmaf(ml_l, a1, sv1); }
}

template <u32 KS>
TESSERA_FN void gqa_pv_softmax(
    GqaSmem& sm, u32 prev, u32 warp, u32 lane, u32 rbase, u32 l,
    u32 r0_loc, u32 r1_loc, float ml_m, const float (&sc)[GQA_NT][4],
    const u32 (&p0_in)[4], const u32 (&p1_in)[4],
    float (&o_acc0)[GQA_DT][4], float (&o_acc1)[GQA_DT][4],
    u32 (&dst0)[4], u32 (&dst1)[4], float& nml_m, float& nml_s) {
    float tm0 = CS_FLOOR, tm1 = CS_FLOOR;
#pragma unroll
    for (u32 nt = 0u; nt < GQA_NT; nt++) {
        tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
        tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
    }
    float m0 = __shfl_sync(0xffffffffu, ml_m, rbase + KS * 2u);
    float m1 = __shfl_sync(0xffffffffu, ml_m, rbase + KS * 2u + 1u);
    float q0 = sm.q_inv_s[warp][KS][r0_loc], q1 = sm.q_inv_s[warp][KS][r1_loc];
    float nm0 = fmaxf(m0, cs_row_max4(tm0) * q0), nm1 = fmaxf(m1, cs_row_max4(tm1) * q1);
    float nms0 = -(nm0 - 8.0f), nms1 = -(nm1 - 8.0f), rs0 = 0.0f, rs1 = 0.0f;
    u32 vr = KS * 32u + lane;
#pragma unroll
    for (u32 dt = 0u; dt < GQA_DT; dt += 2u) {
        u32 nt = dt >> 1u, raw[4];
        cs_ldm_x4_t(raw, &sm.s_v[prev][vr][cs_swiz8<GQA_D>(vr, dt * 8u)]);
        u32 vb[2] = {__byte_perm(raw[0], raw[1], 0x6420u), __byte_perm(raw[2], raw[3], 0x6420u)};
        cs_fp8_mmav(o_acc0[dt], p0_in, vb); cs_fp8_mmav(o_acc1[dt], p1_in, vb);
        float p0 = cs_exp2v(fmaf(sc[nt][0], q0, nms0)), p1 = cs_exp2v(fmaf(sc[nt][1], q0, nms0));
        vb[0] = __byte_perm(raw[0], raw[1], 0x7531u); vb[1] = __byte_perm(raw[2], raw[3], 0x7531u);
        cs_fp8_mmav(o_acc0[dt + 1u], p0_in, vb); cs_fp8_mmav(o_acc1[dt + 1u], p1_in, vb);
        float p2 = cs_exp2v(fmaf(sc[nt][2], q1, nms1)), p3 = cs_exp2v(fmaf(sc[nt][3], q1, nms1));
        rs0 += p0 + p1; rs1 += p2 + p3;
        u32 hi = nt & 2u, e0 = cs_e4m3x2(p0, p1), e1 = cs_e4m3x2(p2, p3);
        u32 (&dst)[4] = (nt < 4u) ? dst0 : dst1;
        if ((nt & 1u) == 0u) { dst[hi] = e0; dst[hi + 1u] = e1; }
        else { dst[hi] |= e0 << 16u; dst[hi + 1u] |= e1 << 16u; }
    }
    float sv0 = cs_row_sum4(rs0 * (1.0f / 256.0f)), sv1 = cs_row_sum4(rs1 * (1.0f / 256.0f));
    if (l == KS * 2u) { nml_m = nm0; nml_s = sv0; }
    else if (l == KS * 2u + 1u) { nml_m = nm1; nml_s = sv1; }
}

template <bool SPLIT_K, typename QElem, typename OutElem>
TESSERA_FN void gqa_body(
    const QElem* q, const u8* k_buf, const u8* v_buf, const u32* slots, const u32* positions,
    const float* sinks, const u32* page_table, OutElem* out,
    const u8* k_host, const u8* v_host, float scale, u32 rows, u32 keys, u32 heads, u32 kv_heads,
    u32 num_splits, u32 before, u32 after, u32 sink_mode,
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask) {
    extern __shared__ __align__(16) u8 gqa_smem_raw[];
    GqaSmem& sm = *reinterpret_cast<GqaSmem*>(gqa_smem_raw);
    if (rows == 0u) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, l = lane & 3u, rbase = lane & ~3u;
    u32 n_rblk = (rows + GQA_BQR - 1u) / GQA_BQR, gqa = heads / kv_heads;
    u32 g_groups = (gqa + GQA_TILE - 1u) / GQA_TILE, per_kv = n_rblk * g_groups;
    u32 hkv = blockIdx.x / per_kv;
    if (hkv >= kv_heads) return;
    u32 rem = blockIdx.x - hkv * per_kv, r_rev = rem / g_groups, gg = rem - r_rev * g_groups;
    u32 q0 = ((n_rblk - 1u) - r_rev) * GQA_BQR;
    u32 live_q = (q0 < rows) ? min(rows - q0, GQA_BQR) : 0u;
    if (live_q == 0u) return;
    u32 hq_end = (hkv + 1u) * gqa, hq0 = hkv * gqa + gg * GQA_TILE + warp * 2u;
    u32 r0_loc = lane >> 2u, r1_loc = r0_loc + 8u, row0 = q0 + r0_loc, row1 = q0 + r1_loc;
    float sc_l2 = scale * CS_LOG2E;
    for (u32 hh = 0u; hh < 2u; hh++) {
        u32 hcur = hq0 + hh, q_tmp[GQA_KS][4];
        const QElem* qp0 = (row0 < rows && hcur < hq_end) ? (q + (u64(row0) * heads + hcur) * GQA_D) : nullptr;
        const QElem* qp1 = (row1 < rows && hcur < hq_end) ? (q + (u64(row1) * heads + hcur) * GQA_D) : nullptr;
        float qi0 = cs_load_q_fp8<GQA_D>(qp0, q_tmp, 0u, sc_l2, l);
        float qi1 = cs_load_q_fp8<GQA_D>(qp1, q_tmp, 1u, sc_l2, l);
        if (l == 0u) { sm.q_inv_s[warp][hh][r0_loc] = qi0; sm.q_inv_s[warp][hh][r1_loc] = qi1; }
#pragma unroll
        for (u32 ks = 0u; ks < GQA_KS; ks++)
            *reinterpret_cast<uint4*>(sm.q_s[warp][hh][ks][lane]) = make_uint4(q_tmp[ks][0], q_tmp[ks][1], q_tmp[ks][2], q_tmp[ks][3]);
    }
    if (tid == 0u) {
        sm.meta[0] = q0; sm.meta[1] = live_q; sm.meta[2] = hkv;
        sm.meta[3] = hq_end; sm.meta[4] = gg; sm.meta[5] = gqa;
    }
    __syncthreads();

    bool same_slot = true;
    u32 s0 = __ldg(slots + q0);
    for (u32 r = 1u; r < live_q; r++) same_slot = same_slot && (__ldg(slots + q0 + r) == s0);
    u32 limit = same_slot ? 1u : live_q, split_id = SPLIT_K ? blockIdx.y : 0u;

    for (u32 pass = 0u; pass < limit; pass++) {
        u32 sq0 = sm.meta[0], slq = sm.meta[1], slot = __ldg(slots + sq0 + pass);
        bool seen = false;
        for (u32 j = 0u; j < pass; j++) seen = seen || (__ldg(slots + sq0 + j) == slot);
        if (seen) continue;
        if (tid < GQA_BQR) {
            bool mine = (tid < slq) && (__ldg(slots + sq0 + tid) == slot);
            u32 p = mine ? __ldg(positions + sq0 + tid) : 0u;
            u32 rf = (p > before) ? (p - before) : 0u;
            u32 rt = (u64(p) + u64(after) < u64(keys)) ? (p + after + 1u) : keys;
            sm.span.from_s[tid] = mine ? rf : 0u;
            sm.span.to_s[tid] = mine ? rt : 0u;
        }
        __syncthreads();
        u32 kv_start = keys, kv_end = 0u, max_f = 0u, min_t = 0xffffffffu;
        for (u32 r = 0u; r < slq; r++) {
            u32 rf = sm.span.from_s[r], rt = sm.span.to_s[r];
            if (rt > rf) { kv_start = min(kv_start, rf); kv_end = max(kv_end, rt); }
            max_f = max(max_f, rf); min_t = min(min_t, rt);
        }
        u32 k_begin = kv_start, k_end_s = kv_end;
        if (kv_start < kv_end && kept_mode == 2u && (k_begin & page_mask) != 0u && (page_mask + 1u) >= GQA_BK)
            k_begin &= ~(GQA_BK - 1u);
        if constexpr (SPLIT_K) {
            if (kv_start < kv_end && num_splits > 1u) {
                u32 n_tiles = (kv_end - k_begin + GQA_BK - 1u) / GQA_BK;
                u32 t_per = (n_tiles + num_splits - 1u) / num_splits;
                u32 t0 = split_id * t_per, t1 = min(n_tiles, t0 + t_per);
                if (t0 >= t1) { k_begin = kv_end; k_end_s = kv_end; }
                else { k_begin += t0 * GQA_BK; k_end_s = min(kv_end, k_begin + (t1 - t0) * GQA_BK); }
            }
        }
        bool full_rows = (sq0 + GQA_BQR) <= rows;
        u32 k_fast_lo = k_begin, k_fast_hi = k_begin;
        if (full_rows && k_begin < k_end_s && min_t > max_f) {
            u32 pre_t = (max_f > k_begin) ? ((max_f - k_begin + GQA_BK - 1u) / GQA_BK) : 0u;
            u32 fl = min(k_end_s, k_begin + pre_t * GQA_BK), lim = min(min_t, k_end_s);
            u32 nf = (lim > fl) ? ((lim - fl) / GQA_BK) : 0u;
            if (nf >= 2u) { k_fast_lo = fl; k_fast_hi = fl + nf * GQA_BK; }
        }
        if (tid == 0u) {
            sm.meta[6] = k_end_s; sm.meta[7] = k_fast_lo; sm.meta[8] = k_fast_hi;
            sm.meta[9] = slot; sm.meta[10] = k_begin;
        }
        __syncthreads();

        float o_acc0[GQA_DT][4], o_acc1[GQA_DT][4];
#pragma unroll
        for (u32 dt = 0u; dt < GQA_DT; dt++) {
            o_acc0[dt][0] = o_acc0[dt][1] = o_acc0[dt][2] = o_acc0[dt][3] = 0.0f;
            o_acc1[dt][0] = o_acc1[dt][1] = o_acc1[dt][2] = o_acc1[dt][3] = 0.0f;
        }
        float ml_m = CS_FLOOR, ml_l = 0.0f;

        if (sm.meta[10] < sm.meta[6]) {
#pragma unroll 1
            for (u32 ph = 0u; ph < 3u; ph++) {
                if (ph == 1u) {
                    if (sm.meta[7] >= sm.meta[8]) continue;
                    u32 kf_lo = sm.meta[7], shkv = sm.meta[2], sslot = sm.meta[9];
                    u32 ring_cur = (kept_mode == 1u && kept_param >= GQA_BK) ? (kf_lo % kept_param) : 0u;
                    gqa_stage_full(sm.s_k[0], k_buf, k_host, sslot, shkv, kv_heads, kf_lo, ring_cur, kept_mode, kept_param, page_shift, page_mask, page_table, tid);
                    cs_cp_commit();
                    gqa_stage_full(sm.s_v[0], v_buf, v_host, sslot, shkv, kv_heads, kf_lo, ring_cur, kept_mode, kept_param, page_shift, page_mask, page_table, tid);
                    cs_cp_commit();
                    cs_wait_n<1>();
                    __syncthreads();
                    u32 k1 = kf_lo + GQA_BK;
                    if (kept_mode == 1u && kept_param >= GQA_BK) { ring_cur += GQA_BK; if (ring_cur >= kept_param) ring_cur -= kept_param; }
                    gqa_stage_full(sm.s_k[1], k_buf, k_host, sslot, shkv, kv_heads, k1, ring_cur, kept_mode, kept_param, page_shift, page_mask, page_table, tid);
                    cs_cp_commit();

                    float sc0[GQA_NT][4], sc1[GQA_NT][4];
                    gqa_qk(sm, 0u, warp, lane, sc0, sc1);
                    u32 p_a0[GQA_PKS][4], p_a1[GQA_PKS][4];
                    gqa_softmax_pack<false>(sm, warp, rbase, l, r0_loc, r1_loc, sc0, o_acc0, p_a0, 0u, ml_m, ml_l);
                    gqa_softmax_pack<false>(sm, warp, rbase, l, r0_loc, r1_loc, sc1, o_acc1, p_a1, 1u, ml_m, ml_l);
                    cs_wait_n<0>();
                    __syncthreads();
                    gqa_stage_full(sm.s_v[1], v_buf, v_host, sslot, shkv, kv_heads, k1, ring_cur, kept_mode, kept_param, page_shift, page_mask, page_table, tid);
                    cs_cp_commit();

                    u32 buf = 1u;
                    for (u32 k0 = k1; k0 < sm.meta[8]; k0 += GQA_BK, buf ^= 1u) {
                        u32 prev = buf ^ 1u, kn = k0 + GQA_BK;
                        bool has_next = (kn < sm.meta[8]);
                        if (has_next) {
                            if (kept_mode == 1u && kept_param >= GQA_BK) { ring_cur += GQA_BK; if (ring_cur >= kept_param) ring_cur -= kept_param; }
                            gqa_stage_full(sm.s_k[prev], k_buf, k_host, sslot, shkv, kv_heads, kn, ring_cur, kept_mode, kept_param, page_shift, page_mask, page_table, tid);
                            cs_cp_commit();
                        }
                        gqa_qk(sm, buf, warp, lane, sc0, sc1);
                        u32 pn0[GQA_PKS][4];
                        float nml_m = ml_m, nml_s = 0.0f;
                        // Interleave PV(t-1, ks=0/1) with Softmax(t) for heads 0/1.
                        gqa_pv_softmax<0u>(
                            sm, prev, warp, lane, rbase, l, r0_loc, r1_loc, ml_m, sc0,
                            p_a0[0], p_a1[0], o_acc0, o_acc1, pn0[0], pn0[1], nml_m, nml_s);
                        gqa_pv_softmax<1u>(
                            sm, prev, warp, lane, rbase, l, r0_loc, r1_loc, ml_m, sc1,
                            p_a0[1], p_a1[1], o_acc0, o_acc1, p_a1[0], p_a0[0], nml_m, nml_s);
#pragma unroll
                        for (u32 j = 0u; j < 4u; j++) {
                            p_a1[1][j] = p_a0[0][j]; p_a0[0][j] = pn0[0][j]; p_a0[1][j] = pn0[1][j];
                        }
                        if (__builtin_expect(__any_sync(0xffffffffu, nml_m > ml_m), 0)) {
                            float al = cs_exp2(ml_m - nml_m);
                            float a00 = __shfl_sync(0xffffffffu, al, rbase), a10 = __shfl_sync(0xffffffffu, al, rbase + 1u);
                            float a01 = __shfl_sync(0xffffffffu, al, rbase + 2u), a11 = __shfl_sync(0xffffffffu, al, rbase + 3u);
#pragma unroll
                            for (u32 dt = 0u; dt < GQA_DT; dt++) {
                                o_acc0[dt][0] *= a00; o_acc0[dt][1] *= a00; o_acc0[dt][2] *= a10; o_acc0[dt][3] *= a10;
                                o_acc1[dt][0] *= a01; o_acc1[dt][1] *= a01; o_acc1[dt][2] *= a11; o_acc1[dt][3] *= a11;
                            }
                            ml_l *= al;
                        }
                        ml_l += nml_s; ml_m = nml_m;
                        cs_wait_n<0>();
                        __syncthreads();
                        if (has_next) {
                            gqa_stage_full(sm.s_v[prev], v_buf, v_host, sslot, shkv, kv_heads, kn, ring_cur, kept_mode, kept_param, page_shift, page_mask, page_table, tid);
                            cs_cp_commit();
                        }
                    }
                    gqa_pv(sm, buf ^ 1u, lane, o_acc0, o_acc1, p_a0, p_a1);
                    __syncthreads();
                    continue;
                }

                // Boundary masked tiles for prefix and suffix phases.
                u32 t_lo = (ph == 0u) ? sm.meta[10] : sm.meta[8];
                u32 t_hi = (ph == 0u) ? sm.meta[7] : sm.meta[6];
                if (t_lo >= t_hi) continue;
                u32 r0 = sm.meta[0] + r0_loc, r1 = sm.meta[0] + r1_loc, shkv = sm.meta[2], sslot = sm.meta[9];
                bool act0 = (r0 < rows) && (__ldg(slots + r0) == sslot);
                bool act1 = (r1 < rows) && (__ldg(slots + r1) == sslot);
                u32 pos0 = act0 ? __ldg(positions + r0) : 0u, pos1 = act1 ? __ldg(positions + r1) : 0u;
                u32 f0 = (pos0 > before) ? (pos0 - before) : 0u, f1 = (pos1 > before) ? (pos1 - before) : 0u;
                u32 t0 = (u64(pos0) + u64(after) < u64(keys)) ? (pos0 + after + 1u) : keys;
                u32 t1 = (u64(pos1) + u64(after) < u64(keys)) ? (pos1 + after + 1u) : keys;
                for (u32 k0 = t_lo; k0 < t_hi; k0 += GQA_BK) {
                    gqa_stage_mask(sm.s_k[0], k_buf, k_host, sslot, shkv, kv_heads, k0, sm.meta[6], kept_mode, kept_param, page_shift, page_mask, page_table, tid);
                    cs_cp_commit();
                    gqa_stage_mask(sm.s_v[0], v_buf, v_host, sslot, shkv, kv_heads, k0, sm.meta[6], kept_mode, kept_param, page_shift, page_mask, page_table, tid);
                    cs_cp_commit();
                    cs_wait_n<1>();
                    __syncthreads();
                    float sc0[GQA_NT][4], sc1[GQA_NT][4];
                    gqa_qk(sm, 0u, warp, lane, sc0, sc1);
                    float q00 = sm.q_inv_s[warp][0][r0_loc], q10 = sm.q_inv_s[warp][0][r1_loc];
                    float q01 = sm.q_inv_s[warp][1][r0_loc], q11 = sm.q_inv_s[warp][1][r1_loc];
#pragma unroll
                    for (u32 nt = 0u; nt < GQA_NT; nt++) {
#pragma unroll
                        for (u32 e = 0u; e < 2u; e++) {
                            u32 kp = k0 + nt * 8u + (l << 1u) + e;
                            bool ok0 = act0 && (kp >= f0 && kp < t0), ok1 = act1 && (kp >= f1 && kp < t1);
                            sc0[nt][e] = ok0 ? (sc0[nt][e] * q00) : CS_FLOOR;
                            sc1[nt][e] = ok0 ? (sc1[nt][e] * q01) : CS_FLOOR;
                            sc0[nt][2u + e] = ok1 ? (sc0[nt][2u + e] * q10) : CS_FLOOR;
                            sc1[nt][2u + e] = ok1 ? (sc1[nt][2u + e] * q11) : CS_FLOOR;
                        }
                    }
                    u32 p_a0[GQA_PKS][4], p_a1[GQA_PKS][4];
                    gqa_softmax_pack<true>(sm, warp, rbase, l, r0_loc, r1_loc, sc0, o_acc0, p_a0, 0u, ml_m, ml_l);
                    gqa_softmax_pack<true>(sm, warp, rbase, l, r0_loc, r1_loc, sc1, o_acc1, p_a1, 1u, ml_m, ml_l);
                    cs_wait_n<0>();
                    __syncthreads();
                    gqa_pv(sm, 0u, lane, o_acc0, o_acc1, p_a0, p_a1);
                    __syncthreads();
                }
            }
        }

        float m00 = __shfl_sync(0xffffffffu, ml_m, rbase), m10 = __shfl_sync(0xffffffffu, ml_m, rbase + 1u);
        float m01 = __shfl_sync(0xffffffffu, ml_m, rbase + 2u), m11 = __shfl_sync(0xffffffffu, ml_m, rbase + 3u);
        float l00 = __shfl_sync(0xffffffffu, ml_l, rbase), l10 = __shfl_sync(0xffffffffu, ml_l, rbase + 1u);
        float l01 = __shfl_sync(0xffffffffu, ml_l, rbase + 2u), l11 = __shfl_sync(0xffffffffu, ml_l, rbase + 3u);
        u32 ehq0 = sm.meta[2] * sm.meta[5] + sm.meta[4] * GQA_TILE + warp * 2u, ehq1 = ehq0 + 1u;
        u32 er0 = sm.meta[0] + r0_loc, er1 = sm.meta[0] + r1_loc, sslot = sm.meta[9];
        bool ok0 = (er0 < rows) && (__ldg(slots + er0) == sslot);
        bool ok1 = (er1 < rows) && (__ldg(slots + er1) == sslot);
        if constexpr (!SPLIT_K) {
            if (ok0) {
                if (ehq0 < sm.meta[3]) cs_store_row<GQA_D, true>(out, o_acc0, 0u, er0, ehq0, heads, m00, l00, sinks, sink_mode, l);
                if (ehq1 < sm.meta[3]) cs_store_row<GQA_D, true>(out, o_acc1, 0u, er0, ehq1, heads, m01, l01, sinks, sink_mode, l);
            }
            if (ok1) {
                if (ehq0 < sm.meta[3]) cs_store_row<GQA_D, true>(out, o_acc0, 2u, er1, ehq0, heads, m10, l10, sinks, sink_mode, l);
                if (ehq1 < sm.meta[3]) cs_store_row<GQA_D, true>(out, o_acc1, 2u, er1, ehq1, heads, m11, l11, sinks, sink_mode, l);
            }
        } else {
            u32* out_u = reinterpret_cast<u32*>(out);
            if (ok0) {
                if (ehq0 < sm.meta[3]) gqa_store_part(out_u, o_acc0, 0u, er0, ehq0, heads, split_id, num_splits, m00, l00, l);
                if (ehq1 < sm.meta[3]) gqa_store_part(out_u, o_acc1, 0u, er0, ehq1, heads, split_id, num_splits, m01, l01, l);
            }
            if (ok1) {
                if (ehq0 < sm.meta[3]) gqa_store_part(out_u, o_acc0, 2u, er1, ehq0, heads, split_id, num_splits, m10, l10, l);
                if (ehq1 < sm.meta[3]) gqa_store_part(out_u, o_acc1, 2u, er1, ehq1, heads, split_id, num_splits, m11, l11, l);
            }
        }
        __syncthreads();
    }
}

template <typename OutElem>
TESSERA_FN void gqa_merge(
    const u32* parts, const float* sinks, OutElem* out,
    u32 rows, u32 heads, u32 num_splits, u32 sink_mode) {
    u64 list = u64(blockIdx.x);
    if (list >= u64(rows) * heads) return;
    u32 hq = u32(list % u64(heads)), c2 = threadIdx.x;
    const u32* pbase = parts + (list * u64(num_splits)) * u64(GQA_PART);
    float gm = CS_FLOOR;
    for (u32 s = 0u; s < num_splits; s++) {
        float ls = __uint_as_float(pbase[s * GQA_PART + 1u]);
        if (ls > 0.0f) gm = fmaxf(gm, __uint_as_float(pbase[s * GQA_PART]));
    }
    float acc0 = 0.0f, acc1 = 0.0f, tot_l = 0.0f;
    for (u32 s = 0u; s < num_splits; s++) {
        const u32* sp = pbase + s * GQA_PART;
        float ls = __uint_as_float(sp[1]);
        if (ls > 0.0f) {
            float w = ls * cs_exp2(__uint_as_float(sp[0]) - gm);
            tot_l += w;
            u32 pk = sp[2u + c2];
            acc0 = fmaf(w, __uint_as_float(pk << 16u), acc0);
            acc1 = fmaf(w, __uint_as_float(pk & 0xffff0000u), acc1);
        }
    }
    float inv = cs_sink_inv(gm, tot_l, sinks, sink_mode, hq, list);
    cs_store_out2(out + list * u64(GQA_D) + c2 * 2u, acc0 * inv, acc1 * inv);
}

}  // namespace

#define GQA_MIN_BLOCKS 2
#define GQA_MERGE_THREADS 64
#define GQA_MERGE_MIN_BLOCKS 4

#define GQA_ENTRY(NAME, SPLITK, QELEM, OUTELEM)                                                \
extern "C" __global__ __launch_bounds__(CS_THREADS, GQA_MIN_BLOCKS) void NAME(                              \
    const QELEM* q, const u8* k_buf, const u8* v_buf, const u32* slots, const u32* positions,  \
    const float* sinks, const float* rel_a, const u8* rel_b, const u32* page_table,            \
    OUTELEM* out, const u8* k_host, const u8* v_host, float scale, u32 rows, u32 keys,         \
    u32 heads, u32 kv_heads, u32 num_splits, u32 before, u32 after, u32 sink_mode,             \
    u32 rel_win, u32 rel_mode, u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask) { \
    (void)rel_a; (void)rel_b; (void)rel_win; (void)rel_mode;                                   \
    gqa_body<SPLITK, QELEM, OUTELEM>(                                                          \
        q, k_buf, v_buf, slots, positions, sinks, page_table, out, k_host, v_host, scale,      \
        rows, keys, heads, kv_heads, num_splits, before, after, sink_mode,                     \
        kept_mode, kept_param, page_shift, page_mask);                                         \
}

GQA_ENTRY(cuda_flash_sunk_gqa_128_fp8, false, float, float)
GQA_ENTRY(cuda_flash_sunk_gqa_128_fp8_xbf16, false, u16, float)
GQA_ENTRY(cuda_flash_sunk_gqa_128_fp8_ybf16, false, float, u16)
GQA_ENTRY(cuda_flash_sunk_gqa_128_fp8_xbf16_ybf16, false, u16, u16)
GQA_ENTRY(cuda_flash_sunk_gqa_128_fp8_split, true, float, float)
GQA_ENTRY(cuda_flash_sunk_gqa_128_fp8_split_xbf16, true, u16, float)

#define GQA_MERGE_ENTRY(NAME, OUTELEM)                                                         \
extern "C" __global__ __launch_bounds__(GQA_MERGE_THREADS, GQA_MERGE_MIN_BLOCKS) void NAME(                                      \
    const u32* parts, const float* sinks, OUTELEM* out,                                        \
    u32 rows, u32 heads, u32 num_splits, u32 sink_mode) {                                      \
    gqa_merge<OUTELEM>(parts, sinks, out, rows, heads, num_splits, sink_mode);                 \
}

GQA_MERGE_ENTRY(cuda_flash_sunk_gqa_128_merge, float)
GQA_MERGE_ENTRY(cuda_flash_sunk_gqa_128_merge_ybf16, u16)
#endif
