// Shared recurrence helpers and narrow 8-column WY stage.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ >= 800)

namespace {

template <u32 VTILE>
TESSERA_FN void hh_dup_row(
    float* out, u32 dup_r, u32 prev_row, u32 heads, u32 head, u32 width,
    u32 v_base, bool bf_o, u32 tid) {
    if (tid < VTILE && v_base + tid < width) {
        u64 dst_o = (u64(dup_r) * u64(heads) + u64(head)) * u64(width) + u64(v_base + tid);
        u64 src_o = (prev_row != 0xFFFFFFFFu)
            ? ((u64(prev_row) * u64(heads) + u64(head)) * u64(width) + u64(v_base + tid))
            : 0ull;
        hh_copy_row(out, dst_o, src_o, prev_row != 0xFFFFFFFFu, bf_o);
    }
    __syncthreads();
}

template <u32 VTILE, u32 NT>
TESSERA_FN void hh_seq_fallback(
    SeqSmem64T<VTILE>& seq_sm,
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store,
    u32 pair, u32 seq, u32 head, u32 kh, u32 v_base, u32 tid, u32 warp, u32 g, u32 t) {
    bool hit = false;
    for (u64 r = tid; r < rows; r += blockDim.x) {
        if (slots[r] == seq) { hit = true; break; }
    }
    if (__syncthreads_or(hit ? 1 : 0) == 0) return;

    u32 io = (store >> 1u) & 63u, hh = store >> 8u;
    bool bf_o = (io & 32u) != 0u, commit = (store & 1u) != 0u;
    u64 state_base = u64(pair) * u64(HH_DK) * u64(width) + u64(v_base);
    float s_reg[NT][4];
    hh_zero_s<NT>(s_reg);
    bool loaded = false;
    u32 prev_pos = 0xFFFFFFFFu, prev_row = 0xFFFFFFFFu;

    for (u32 r = 0u; r < rows; r++) {
        if (slots[r] != seq) continue;
        u32 pos = positions[r];
        if (!loaded) {
            loaded = true;
            if (pos == 0u) hh_zero_s<NT>(s_reg);
            else if (warp < 8u) hh_load_s<VTILE, NT>(s_reg, state, state_base, width, v_base, warp, g, t);
        } else if (pos == prev_pos) {
            hh_dup_row<VTILE>(out, r, prev_row, heads, head, width, v_base, bf_o, tid);
            continue;
        } else if (pos == 0u) {
            hh_zero_s<NT>(s_reg);
        }
        hh_seq_token<VTILE, NT>(seq_sm, s_reg, q, k, v, decay, rate, out, scale, heads, kv_heads,
                                width, hh, head, kh, v_base, r, io, tid, warp, g, t);
        prev_pos = pos;
        prev_row = r;
    }
    TESSERA_PDL_GO();
    if (loaded && commit && warp < 8u) {
        hh_store_s<VTILE, NT>(s_reg, keep, state_base, width, v_base, warp, g, t);
    }
}

TESSERA_FN bool hh_is_wy_chunk(
    const SlimChunkDesc64* descs, const SlimChunkPrep64* preps, u32 c, u32 heads, u32 head) {
    if (c == 0xFFFFFFFFu) return false;
    const SlimChunkDesc64& d = descs[c];
    if (d.dup_r != 0xFFFFFFFFu || d.cnt <= 1u) return false;
    return __ldg(&preps[u64(c) * u64(heads) + u64(head)].bad) == 0u;
}

TESSERA_FN u32 hh_make_k_step(u32 tid, u32 hh) {
    u32 u0_tk, u0_m, st_tk, st_m;
    hh_divmod_small(tid >> 4u, hh, u0_tk, u0_m);
    hh_divmod_small(16u, hh, st_tk, st_m);
    return (u0_tk << 24u) | (u0_m << 16u) | (st_tk << 8u) | st_m;
}

// Transpose rounded planes from V pairs to row pairs.
TESSERA_FN u32 hh_transpose(u32 x) {
#if __CUDA_ARCH__ == 700
    return hh70::transpose(x);
#else
    u32 y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
#endif
}

template <u32 STRIDE>
TESSERA_FN void hh_store_planes(
    u32 (*hi)[STRIDE], u32 (*lo)[STRIDE], u32 (*rem)[STRIDE],
    u32 col, u32 pair, float a, float b) {
    u32 h, l, r;
    hh_pack_hilo3(a, b, h, l, r);
    u32 sw = hh_sw64(col, pair);
    hi[col][sw] = hh_transpose(h);
    lo[col][sw] = hh_transpose(l);
    rem[col][sw] = hh_transpose(r);
}

template <u32 VTILE, u32 NT>
TESSERA_FN bool hh_pack_s0_hilo3(
    u32 dst_hi[VTILE][HH_STRIDE_K], u32 dst_lo[VTILE][HH_STRIDE_K],
    u32 (*dst_rem)[HH_STRIDE_K], const float s_reg[NT][4],
    u32 warp, u32 g, u32 t) {
    bool bad = false;
#pragma unroll
    for (u32 ni = 0u; ni < NT; ni++) {
#pragma unroll
        for (u32 half = 0u; half < 2u; half++) {
            float a = s_reg[ni][half << 1u];
            float b = s_reg[ni][(half << 1u) + 1u];
            if (!(fabsf(a) <= HH_LIMIT && fabsf(b) <= HH_LIMIT)) bad = true;
            hh_store_planes(dst_hi, dst_lo, dst_rem, ni * 8u + g,
                            warp * 8u + half * 4u + t, a, b);
        }
    }
    return bad;
}

TESSERA_FN void rec_issue_k_async(
    u32 (&buf_k)[HH_CHUNK][HH_STRIDE_K],
    const u32* row_idx, u32 k_step_pack,
    const float* k, u32 kv_heads, u32 kh,
    u32 hh, u32 L, u32 tid) {
    const uint4* kp4 = reinterpret_cast<const uint4*>(k);
    u32 u0 = tid >> 4u, c4 = tid & 15u;
    u32 sw = (c4 ^ (u0 & 7u)) << 2u;
    u32 tk = k_step_pack >> 24u;
    u32 m = (k_step_pack >> 16u) & 255u;
    u32 step_tk = (k_step_pack >> 8u) & 255u;
    u32 step_m = k_step_pack & 255u;
#pragma unroll
    for (u32 it = 0u; it < 4u; it++) {
        u32 u = u0 + (it << 4u);
        if (u < L) {
            u64 idx4 = ((u64(__ldg(&row_idx[tk])) * u64(kv_heads) + u64(kh)) * u64(hh) + u64(m)) * 16ull + u64(c4);
            hh_cp_async_16(&buf_k[u][sw], kp4 + idx4, true);
        } else {
            hh_cp_async_16(&buf_k[u][sw], nullptr, false);
        }
        m += step_m;
        if (m >= hh) { m -= hh; tk++; }
        tk += step_tk;
    }
    hh_cp_async_commit();
}

TESSERA_FN void rec_issue_q_async(
    u32 (&buf_q)[HH_MAX_TOKS_CAP][HH_STRIDE_K],
    const u32* row_idx, const float* q, u32 kv_heads, u32 kh,
    u32 cnt, u32 tid) {
    const uint4* qp4 = reinterpret_cast<const uint4*>(q);
    u32 u0 = tid >> 4u, c4 = tid & 15u;
    u32 sw = (c4 ^ (u0 & 7u)) << 2u;
    if (u0 < cnt) {
        u64 idx4 = (u64(__ldg(&row_idx[u0])) * u64(kv_heads) + u64(kh)) * 16ull + u64(c4);
        hh_cp_async_16(&buf_q[u0][sw], qp4 + idx4, true);
    } else {
        hh_cp_async_16(&buf_q[u0][sw], nullptr, false);
    }
    if (u0 < 8u) {
        u32 r = u0 + 16u;
        if (r < cnt) {
            u64 idx4 = (u64(__ldg(&row_idx[r])) * u64(kv_heads) + u64(kh)) * 16ull + u64(c4);
            hh_cp_async_16(&buf_q[r][sw], qp4 + idx4, true);
        } else {
            hh_cp_async_16(&buf_q[r][sw], nullptr, false);
        }
    }
    hh_cp_async_commit();
}

TESSERA_FN void rec_load_k_sync(
    u32 (&buf_k)[HH_CHUNK][HH_STRIDE_K],
    const u32* row_idx, const float* k, u32 kv_heads, u32 kh,
    u32 hh, u32 L, bool bf_k, u32 tid) {
    u32 s_tid = tid;
    asm("" : "+r"(s_tid));
    u32 u0s = s_tid >> 6u, cu = s_tid & 63u;
    u32 tk = 0u, m = u0s;
    while (m >= hh) { m -= hh; tk++; }
#pragma unroll 1
    for (u32 it = 0u; it < 16u; it++) {
        u32 u = u0s + (it << 2u);
        float2 kv = make_float2(0.0f, 0.0f);
        if (u < L) {
            u64 off = ((u64(__ldg(&row_idx[tk])) * u64(kv_heads) + u64(kh)) * u64(hh) + u64(m)) * 128ull + u64(cu << 1u);
            kv = hh_ld2(k, off, bf_k);
        }
        buf_k[u][hh_sw64(u, cu)] = hh_pack_bf16(kv.x, kv.y);
        m += 4u;
        while (m >= hh) { m -= hh; tk++; }
    }
}

TESSERA_FN void rec_load_q_sync(
    u32 (&buf_q)[HH_MAX_TOKS_CAP][HH_STRIDE_K],
    const u32* row_idx, const float* q, u32 kv_heads, u32 kh,
    u32 cnt, bool bf_q, u32 tid) {
    u32 s_tid = tid;
    asm("" : "+r"(s_tid));
    u32 u0s = s_tid >> 6u, cu = s_tid & 63u;
#pragma unroll 1
    for (u32 it = 0u; it < 6u; it++) {
        u32 r = u0s + (it << 2u);
        float2 qv = make_float2(0.0f, 0.0f);
        if (r < cnt) {
            u64 off = (u64(__ldg(&row_idx[r])) * u64(kv_heads) + u64(kh)) * 128ull + u64(cu << 1u);
            qv = hh_ld2(q, off, bf_q);
        }
        buf_q[r][hh_sw64(r, cu)] = hh_pack_bf16(qv.x, qv.y);
    }
}

constexpr u32 HH_V8_TILE = 8u;
constexpr u32 HH_V8_NT = 1u;

struct alignas(128) RecSmem64V8 {
    u32 buf_k[2][HH_CHUNK][HH_STRIDE_K];
    union {
        u32 buf_q[HH_MAX_TOKS_CAP][HH_STRIDE_K];
        SeqSmem64T<HH_V8_TILE> seq;
    } qu;
    union {
        float rhs[HH_CHUNK][HH_V8_TILE];
        float4 cq0_part[2][32][2];
    } ru;
    union {
        u32 buf_s[3][HH_V8_TILE][HH_STRIDE_K];
        float4 t_part[4][32][2];
        struct {
            float u_f32[HH_CHUNK][HH_V8_TILE];
            u32 u_hilo[3][HH_V8_TILE][HH_STRIDE_U64];
            float4 cq1_part[2][32];
        } u;
    } su;
};
static_assert(sizeof(RecSmem64V8) == 47104u, "RecSmem64V8 size");

template <u32 VTILE>
TESSERA_FN u32 hh_rhs_col(u32 r, u32 vc) {
    if constexpr (VTILE == 16u) return vc ^ ((r & 2u) << 2u);
    else return vc;
}

TESSERA_FN void hh_tf32_step(
    float acc[4], float abs_acc[4],
    float fa0, float fa1, float fa2, float fa3, float fb0, float fb1) {
#if __CUDA_ARCH__ == 700
    hh70::tf32_step(acc, abs_acc, fa0, fa1, fa2, fa3, fb0, fb1);
#else
    u32 ah[4], al[4], bh[2], bl[2];
    ah[0] = hh_to_tf32(fa0); float ar0 = fa0 - __uint_as_float(ah[0]); al[0] = hh_to_tf32(ar0);
    ah[1] = hh_to_tf32(fa1); float ar1 = fa1 - __uint_as_float(ah[1]); al[1] = hh_to_tf32(ar1);
    ah[2] = hh_to_tf32(fa2); float ar2 = fa2 - __uint_as_float(ah[2]); al[2] = hh_to_tf32(ar2);
    ah[3] = hh_to_tf32(fa3); float ar3 = fa3 - __uint_as_float(ah[3]); al[3] = hh_to_tf32(ar3);
    bh[0] = hh_to_tf32(fb0); float br0 = fb0 - __uint_as_float(bh[0]); bl[0] = hh_to_tf32(br0);
    bh[1] = hh_to_tf32(fb1); float br1 = fb1 - __uint_as_float(bh[1]); bl[1] = hh_to_tf32(br1);
    hh_mma_tf32(acc, ah, bh);
    hh_mma_tf32(acc, ah, bl);
    hh_mma_tf32(acc, al, bh);
    hh_mma_tf32(acc, al, bl);
    u32 aa[4] = {
        ah[0] & 0x7FFFFFFFu, ah[1] & 0x7FFFFFFFu,
        ah[2] & 0x7FFFFFFFu, ah[3] & 0x7FFFFFFFu};
    u32 ab[2] = {bh[0] & 0x7FFFFFFFu, bh[1] & 0x7FFFFFFFu};
    hh_mma_tf32(abs_acc, aa, ab);
    al[0] = hh_to_tf32(ar0 - __uint_as_float(al[0]));
    al[1] = hh_to_tf32(ar1 - __uint_as_float(al[1]));
    al[2] = hh_to_tf32(ar2 - __uint_as_float(al[2]));
    al[3] = hh_to_tf32(ar3 - __uint_as_float(al[3]));
    bl[0] = hh_to_tf32(br0 - __uint_as_float(bl[0]));
    bl[1] = hh_to_tf32(br1 - __uint_as_float(bl[1]));
    hh_mma_tf32(acc, ah, bl);
    hh_mma_tf32(acc, al, bh);
#endif
}

template <u32 VTILE>
TESSERA_FN void hh_solve_t_rhs_range(
    float a_acc[4], float p_acc[4], const float4 (&t_frag)[20][32],
    const float (&rhs)[HH_CHUNK][VTILE], u32 wm, u32 nb, u32 lane, u32 s_beg, u32 s_end) {
    u32 g = lane >> 2u, t = lane & 3u;
    u32 base = wm * (wm + 1u);
    u32 col = nb + g;
    a_acc[0] = a_acc[1] = a_acc[2] = a_acc[3] = 0.0f;
    p_acc[0] = p_acc[1] = p_acc[2] = p_acc[3] = 0.0f;
#pragma unroll 2
    for (u32 step = s_beg; step < s_end; step++) {
        float4 fa = __ldg(&t_frag[base + step][lane]);
        u32 c_lo = (step << 3u) + t, c_hi = c_lo + 4u;
        float fb0 = rhs[c_lo][hh_rhs_col<VTILE>(c_lo, col)];
        float fb1 = rhs[c_hi][hh_rhs_col<VTILE>(c_hi, col)];
        hh_tf32_step(a_acc, p_acc, fa.x, fa.y, fa.z, fa.w, fb0, fb1);
    }
}

template <u32 VTILE>
TESSERA_FN void hh_solve_t_rhs_tf32(
    float acc[4], float peak[4], const float4 (&t_frag)[20][32],
    const float (&rhs)[HH_CHUNK][VTILE], u32 wm, u32 nb, u32 lane) {
    float p_acc[4];
    hh_solve_t_rhs_range<VTILE>(acc, p_acc, t_frag, rhs, wm, nb, lane, 0u, (wm + 1u) << 1u);
    peak[0] = p_acc[0] * 1.005f; peak[1] = p_acc[1] * 1.005f;
    peak[2] = p_acc[2] * 1.005f; peak[3] = p_acc[3] * 1.005f;
}

template <u32 VTILE>
TESSERA_FN void hh_solve_cq_u_range(
    float o_acc[4], float p_acc[4], const float4 (&cq0)[8][32], const float2 (&cq1)[8][32],
    const float (&u_f32)[HH_CHUNK][VTILE],
    u32 qm, u32 nb, u32 lane, u32 s_beg, u32 s_end) {
    u32 g = lane >> 2u, t = lane & 3u;
    u32 col = nb + g;
#pragma unroll 2
    for (u32 step = s_beg; step < s_end; step++) {
        float qa0, qa1, qa2, qa3;
        if (qm == 0u) {
            float4 qv = __ldg(&cq0[step][lane]);
            qa0 = qv.x; qa1 = qv.y; qa2 = qv.z; qa3 = qv.w;
        } else {
            float2 qv = __ldg(&cq1[step][lane]);
            qa0 = qv.x; qa1 = 0.0f; qa2 = qv.y; qa3 = 0.0f;
        }
        u32 c_lo = (step << 3u) + t, c_hi = c_lo + 4u;
        float ub0 = u_f32[c_lo][hh_rhs_col<VTILE>(c_lo, col)];
        float ub1 = u_f32[c_hi][hh_rhs_col<VTILE>(c_hi, col)];
        hh_tf32_step(o_acc, p_acc, qa0, qa1, qa2, qa3, ub0, ub1);
    }
}

TESSERA_FN bool hh_check_cq_bad(
    const float o_acc[4], const float p_acc[4],
    float pq0, float pq1, float pq2, float pq3,
    u32 qm, u32 g, u32 cnt, bool col0_in, bool col1_in) {
    u32 r0 = (qm << 4u) + g, r1 = r0 + 8u;
    bool bad = false;
    if (r0 < cnt && col0_in) {
        if (hh_o_bad(o_acc[0], fabsf(pq0) + p_acc[0] * 1.005f)) bad = true;
        if (col1_in && hh_o_bad(o_acc[1], fabsf(pq1) + p_acc[1] * 1.005f)) bad = true;
    }
    if (r1 < cnt && col0_in) {
        if (hh_o_bad(o_acc[2], fabsf(pq2) + p_acc[2] * 1.005f)) bad = true;
        if (col1_in && hh_o_bad(o_acc[3], fabsf(pq3) + p_acc[3] * 1.005f)) bad = true;
    }
    return bad;
}

template <bool CLAMP_A24>
TESSERA_FN void hh_gemm_k128_v8(
    float acc[4], u32 a_base, u32 s_hi_base, u32 s_lo_base, u32 s_rem_base, u32 mb, u32 lane) {
#if __CUDA_ARCH__ == 700
    hh70::gemm_v8<CLAMP_A24>(acc, a_base, s_hi_base, s_lo_base, s_rem_base, mb, lane);
#else
    u32 ar = CLAMP_A24
        ? ((mb == 16u) ? (16u + (lane & 7u)) : (lane & 15u))
        : (mb + (lane & 15u));
    u32 br = lane & 7u;
    u32 ra = a_base + (ar << 8u);
    u32 rb_hi = s_hi_base + (br << 8u);
    u32 rb_lo = s_lo_base + (br << 8u);
    u32 rb_rem = s_rem_base + (br << 8u);
    u32 a_sw = ar & 7u, b_sw = br, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
#pragma unroll 1
    for (u32 step = 0u; step < 8u; step++) {
        u32 fb[2], fa[4];
        u32 a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u;
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        hh_ldm4(fa, ra + a_off);
        hh_ldm2(fb, rb_hi + b_off);
        hh_mma(acc, fa, fb);
        hh_ldm2(fb, rb_lo + b_off);
        hh_mma(acc, fa, fb);
        hh_ldm2(fb, rb_rem + b_off);
        hh_mma(acc, fa, fb);
    }
#endif
}

TESSERA_FN void hh_state_upd_v8(
    float s_reg[HH_V8_NT][4], u32 a_k, u32 a_ud_hi, u32 a_ud_lo, u32 a_ud_rem,
    u32 warp, u32 lane, u32 k_steps) {
#if __CUDA_ARCH__ == 700
    hh70::state_upd<HH_V8_NT>(s_reg, a_k, a_ud_hi, a_ud_lo, a_ud_rem, warp, lane, k_steps);
#else
    u32 u_loc = ((lane >> 4u) << 3u) | (lane & 7u);
    u32 k_c4 = (warp << 1u) | ((lane >> 3u) & 1u);
    u32 k_base = a_k + (u_loc << 8u) + ((k_c4 ^ (u_loc & 7u)) << 4u);
    u32 br = lane & 7u, b_sw = br, b_c0 = (lane >> 3u) & 1u;
    u32 rb_hi = a_ud_hi + (br << 7u);
    u32 rb_lo = a_ud_lo + (br << 7u);
    u32 rb_rem = a_ud_rem + (br << 7u);
#pragma unroll 1
    for (u32 step = 0u; step < k_steps; step++) {
        u32 ka[4], ub[2];
        hh_ldm4_trans(ka, k_base + (step << 12u));
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        hh_ldm2(ub, rb_hi + b_off);
        hh_mma(s_reg[0], ka, ub);
        hh_ldm2(ub, rb_lo + b_off);
        hh_mma(s_reg[0], ka, ub);
        hh_ldm2(ub, rb_rem + b_off);
        hh_mma(s_reg[0], ka, ub);
    }
#endif
}

}  // namespace

// Narrow 8-column recurrence for single-stream small-head shapes.
extern "C" __global__ __launch_bounds__(CDH_WY_THREADS, CDH_WY_GROUPS) void cuda_delta_hh_wy_v8_v2(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state,
    const u32* __restrict__ scan_buf, const SlimChunkPrep64* __restrict__ preps,
    float* __restrict__ out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    u32 pair = blockIdx.y;
    u32 seq, head;
    hh_divmod_small(pair, heads, seq, head);
    if (seq >= seqs || rows == 0u) return;

    u32 kh, gqa_grp, tmp;
    hh_divmod_small(heads, kv_heads, gqa_grp, tmp);
    hh_divmod_small(head, gqa_grp, kh, tmp);

    __shared__ RecSmem64V8 sm;

    TESSERA_PDL_WAIT();
    if (scan_buf[1] != 0u) {
        u32 tf = threadIdx.x;
        u32 wf = tf >> 5u, lf = tf & 31u, gf = lf >> 2u, qf = lf & 3u;
        hh_seq_fallback<HH_V8_TILE, HH_V8_NT>(
            sm.qu.seq, q, k, v, decay, rate, slots, positions, state, out, keep,
            scale, heads, kv_heads, width, rows, store, pair, seq, head, kh,
            blockIdx.x * HH_V8_TILE, tf, wf, gf, qf);
        return;
    }

    const u32* seq_head = hh_scan_heads(scan_buf);
    const SlimChunkDesc64* descs = hh_scan_descs(scan_buf, seqs);
    u32 cid = seq_head[seq];
    if (cid == 0xFFFFFFFFu) return;

    u32 ts_r01, k_step_pack;
    {
        u32 hh0 = store >> 8u;
        u32 t0 = threadIdx.x;
        asm("" : "+r"(t0));
        u32 w0 = t0 >> 5u, l0 = t0 & 31u, g0 = l0 >> 2u;
        u32 r0_w = ((w0 & 3u) << 4u) + g0;
        u32 tk0, m0, tk1, m1;
        hh_divmod_small(r0_w, hh0, tk0, m0);
        hh_divmod_small(r0_w + 8u, hh0, tk1, m1);
        if (tk0 >= HH_MAX_TOKS_CAP) tk0 = HH_MAX_TOKS_CAP - 1u;
        if (tk1 >= HH_MAX_TOKS_CAP) tk1 = HH_MAX_TOKS_CAP - 1u;
        ts_r01 = (tk0 << 8u) | m0 | (tk1 << 24u) | (m1 << 16u);
        k_step_pack = hh_make_k_step(t0, hh0);
    }

    float s_reg[HH_V8_NT][4];
    hh_zero_s<HH_V8_NT>(s_reg);
    u32 prev_row = 0xFFFFFFFFu;
    // Flags: stage, qk_ready, s_ready, s_bad, loaded, async, pack_s, prefetch.
#if __CUDA_ARCH__ >= 800
    u32 fl = (((store & 6u) == 6u)
              && ((reinterpret_cast<u64>(k) & 15ull) == 0ull)
              && ((reinterpret_cast<u64>(q) & 15ull) == 0ull)) ? 32u : 0u;
#else
    u32 fl = 0u;
#endif

    if (descs[cid].dup_r == 0xFFFFFFFFu && descs[cid].cnt > 0u && descs[cid].action == 1u) {
        u32 t0 = threadIdx.x;
        asm("" : "+r"(t0));
        u32 w0 = t0 >> 5u, l0 = t0 & 31u, g0 = l0 >> 2u, q0 = l0 & 3u;
        u32 vb0 = blockIdx.x * HH_V8_TILE;
        u64 state_base = u64(pair) * u64(HH_DK) * u64(width) + u64(vb0);
        hh_load_s<HH_V8_TILE, HH_V8_NT>(s_reg, state, state_base, width, vb0, w0, g0, q0);
    }

    while (cid != 0xFFFFFFFFu) {
        u32 cnt = descs[cid].cnt;
        u32 dup_r = descs[cid].dup_r;
        u32 next_cid = descs[cid].next_cid;

        if (dup_r != 0xFFFFFFFFu) {
            u32 td = threadIdx.x;
            asm("" : "+r"(td));
            for (u32 di = 0u; di < cnt; di++) {
                hh_dup_row<HH_V8_TILE>(out, descs[cid].row_idx[di], prev_row, heads, head, width,
                                       blockIdx.x * HH_V8_TILE, (store & 64u) != 0u, td);
            }
            fl &= ~6u;
            cid = next_cid;
            continue;
        }
        if (cnt == 0u) break;

        fl |= 16u;
        prev_row = descs[cid].row_idx[cnt - 1u];
        if (descs[cid].action == 2u) {
            hh_zero_s<HH_V8_NT>(s_reg);
            fl &= ~4u;
        }

        u32 hh = store >> 8u;
        u32 L = cnt * hh;
        bool use_seq = (cnt <= 1u) || (__ldg(&preps[u64(cid) * u64(heads) + u64(head)].bad) != 0u);

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float bv00 = 0.0f, bv01 = 0.0f, bv10 = 0.0f, bv11 = 0.0f;
        u32 proj_exp = 0u;
        fl &= ~192u;

        if (!use_seq) {
            if ((fl & 6u) != 6u) {
                u32 tp = threadIdx.x;
                asm("" : "+r"(tp));
                u32 stg = fl & 1u;
                bool do_async = (fl & 32u) != 0u;
                if ((fl & 2u) == 0u) {
                    if (do_async) {
                        rec_issue_k_async(sm.buf_k[stg], descs[cid].row_idx, k_step_pack,
                                          k, kv_heads, kh, hh, L, tp);
                        rec_issue_q_async(sm.qu.buf_q, descs[cid].row_idx, q, kv_heads, kh, cnt, tp);
                    } else {
                        rec_load_k_sync(sm.buf_k[stg], descs[cid].row_idx, k, kv_heads, kh,
                                        hh, L, (store & 4u) != 0u, tp);
                        rec_load_q_sync(sm.qu.buf_q, descs[cid].row_idx, q, kv_heads, kh,
                                        cnt, (store & 2u) != 0u, tp);
                    }
                }
                if ((fl & 4u) == 0u) {
                    u32 wp = tp >> 5u, lp = tp & 31u, gp = lp >> 2u, qp = lp & 3u;
                    bool sb = hh_pack_s0_hilo3<HH_V8_TILE, HH_V8_NT>(
                        sm.su.buf_s[0], sm.su.buf_s[1], sm.su.buf_s[2], s_reg, wp, gp, qp);
                    fl = (fl & ~8u) | (sb ? 12u : 4u);
                }
                if ((fl & 2u) == 0u) {
                    if (do_async) hh_cp_async_wait<0>();
                    fl |= 2u;
                }
                __syncthreads();
            }

            if (((fl & 32u) != 0u) && hh_is_wy_chunk(descs, preps, next_cid, heads, head)) {
                fl |= 128u;
                u32 tkp = threadIdx.x;
                asm("" : "+r"(tkp));
                const SlimChunkDesc64& nd = descs[next_cid];
                if (nd.action == 0u) fl |= 64u;
                rec_issue_k_async(sm.buf_k[(fl & 1u) ^ 1u], nd.row_idx, k_step_pack,
                                  k, kv_heads, kh, hh, nd.cnt * hh, tkp);
            }

            bool bad = (fl & 8u) != 0u;
            {
                u32 t1 = threadIdx.x;
                asm("" : "+r"(t1));
                u32 w1 = t1 >> 5u, l1 = t1 & 31u, g1 = l1 >> 2u, q1 = l1 & 3u;
                u32 a_s_hi = hh_smem_addr(&sm.su.buf_s[0][0][0]);
                u32 a_s_lo = hh_smem_addr(&sm.su.buf_s[1][0][0]);
                u32 a_s_rem = hh_smem_addr(&sm.su.buf_s[2][0][0]);
                const SlimChunkPrep64& p1 = preps[u64(cid) * u64(heads) + u64(head)];

                if (w1 < 4u) {
                    u32 vb1 = blockIdx.x * HH_V8_TILE;
                    u32 r0 = (w1 << 4u) + g1, vc = q1 << 1u;
                    bool bf_v = (store & 8u) != 0u;
                    bool vc_in = (vb1 + vc < width);
                    bool vc1_in = (vb1 + vc + 1u < width);

                    float be0 = 0.0f, be1 = 0.0f;
#pragma unroll 1
                    for (u32 half = 0u; half < 2u; half++) {
                        u32 rr = r0 + (half << 3u);
                        u32 ts = (half == 0u) ? (ts_r01 & 0xFFFFu) : (ts_r01 >> 16u);
                        float bva = 0.0f, bvb = 0.0f, be = 0.0f;
                        if (rr < L && vc_in) {
                            u32 tk = ts >> 8u, mm = ts & 255u;
                            float br = __ldg(&p1.beta[rr]);
                            be = -br * __ldg(&p1.exp_g[tk]);
                            u64 v_off = ((u64(__ldg(&descs[cid].row_idx[tk])) * u64(heads) + u64(head)) * u64(hh) + u64(mm)) * u64(width) + u64(vb1 + vc);
                            if (vc1_in) {
                                float2 vv = hh_ld2(v, v_off, bf_v);
                                bva = br * vv.x; bvb = br * vv.y;
                            } else {
                                bva = br * hh_ld1(v, v_off, bf_v);
                            }
                        }
                        if (half == 0u) { bv00 = bva; bv01 = bvb; be0 = be; }
                        else { bv10 = bva; bv11 = bvb; be1 = be; }
                    }

                    if ((w1 << 4u) < L) {
                        hh_gemm_k128_v8<false>(
                            acc, hh_smem_addr(&sm.buf_k[fl & 1u][0][0]),
                            a_s_hi, a_s_lo, a_s_rem, w1 << 4u, l1);
                    }

#pragma unroll 1
                    for (u32 half = 0u; half < 2u; half++) {
                        u32 rr = r0 + (half << 3u);
                        float be = (half == 0u) ? be0 : be1;
                        float bva = (half == 0u) ? bv00 : bv10;
                        float bvb = (half == 0u) ? bv01 : bv11;
                        float pk0 = (half == 0u) ? acc[0] : acc[2];
                        float pk1 = (half == 0u) ? acc[1] : acc[3];
                        float p0 = (rr < L && vc_in) ? (be * pk0) : 0.0f;
                        float rhs0 = (rr < L && vc_in) ? fmaf(be, pk0, bva) : 0.0f;
                        float p1 = (rr < L && vc1_in) ? (be * pk1) : 0.0f;
                        float rhs1 = (rr < L && vc1_in) ? fmaf(be, pk1, bvb) : 0.0f;
                        if (hh_rhs_bad(p0, bva, rhs0, proj_exp, half << 1u)
                            || hh_rhs_bad(p1, bvb, rhs1, proj_exp, (half << 1u) | 1u))
                            bad = true;
                        *reinterpret_cast<float2*>(&sm.ru.rhs[rr][vc]) = make_float2(rhs0, rhs1);
                    }
                    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
                } else if (w1 < 6u) {
                    u32 qm = w1 - 4u;
                    if ((qm << 4u) < cnt) {
                        hh_gemm_k128_v8<true>(
                            acc, hh_smem_addr(&sm.qu.buf_q[0][0]),
                            a_s_hi, a_s_lo, a_s_rem, qm << 4u, l1);
                        u32 qr0 = (qm << 4u) + g1, qr1 = qr0 + 8u;
                        float e0 = __ldg(&p1.exp_g[qr0]);
                        float e1 = __ldg(&p1.exp_g[qr1]);
                        acc[0] *= e0; acc[1] *= e0;
                        acc[2] *= e1; acc[3] *= e1;
                    }
                }
            }

            if (__syncthreads_or(bad ? 1 : 0) != 0) use_seq = true;
        }

        if (!use_seq) {
            if ((fl & 128u) != 0u) {
                u32 tqp = threadIdx.x;
                asm("" : "+r"(tqp));
                const SlimChunkDesc64& nd = descs[next_cid];
                rec_issue_q_async(sm.qu.buf_q, nd.row_idx, q, kv_heads, kh, nd.cnt, tqp);
            }

            bool bad_u = false;
            u32 t2 = threadIdx.x;
            asm("" : "+r"(t2));
            u32 w2 = t2 >> 5u, l2 = t2 & 31u, g2 = l2 >> 2u, q2 = l2 & 3u;
            const SlimChunkPrep64& p2 = preps[u64(cid) * u64(heads) + u64(head)];

            // Split T @ rhs across idle warps 4..7.
            float p_raw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (w2 < 4u) {
                if ((w2 << 4u) < L) {
                    u32 s_end = (w2 < 2u) ? 2u : 3u;
                    hh_solve_t_rhs_range<HH_V8_TILE>(
                        acc, p_raw, p2.t_frag, sm.ru.rhs, w2, 0u, l2, 0u, s_end);
                }
            } else {
                u32 h_wm = (w2 == 4u) ? 1u : ((w2 == 5u) ? 2u : 3u);
                u32 h_beg = (w2 == 4u) ? 2u : ((w2 == 7u) ? 6u : 3u);
                u32 h_end = (w2 == 4u) ? 4u : ((w2 == 7u) ? 8u : 6u);
                if ((h_wm << 4u) < L) {
                    float ha[4], hp[4];
                    hh_solve_t_rhs_range<HH_V8_TILE>(
                        ha, hp, p2.t_frag, sm.ru.rhs, h_wm, 0u, l2, h_beg, h_end);
                    sm.su.t_part[w2 - 4u][l2][0] = make_float4(ha[0], ha[1], ha[2], ha[3]);
                    sm.su.t_part[w2 - 4u][l2][1] = make_float4(hp[0], hp[1], hp[2], hp[3]);
                }
            }
            __syncthreads();
            float u_peak[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (w2 < 4u && (w2 << 4u) < L) {
                if (w2 >= 1u) {
                    float4 pa = sm.su.t_part[w2 - 1u][l2][0];
                    float4 pp = sm.su.t_part[w2 - 1u][l2][1];
                    acc[0] += pa.x; acc[1] += pa.y; acc[2] += pa.z; acc[3] += pa.w;
                    p_raw[0] += pp.x; p_raw[1] += pp.y; p_raw[2] += pp.z; p_raw[3] += pp.w;
                }
                if (w2 == 3u) {
                    float4 pa = sm.su.t_part[3][l2][0];
                    float4 pp = sm.su.t_part[3][l2][1];
                    acc[0] += pa.x; acc[1] += pa.y; acc[2] += pa.z; acc[3] += pa.w;
                    p_raw[0] += pp.x; p_raw[1] += pp.y; p_raw[2] += pp.z; p_raw[3] += pp.w;
                }
                u_peak[0] = p_raw[0] * 1.005f; u_peak[1] = p_raw[1] * 1.005f;
                u_peak[2] = p_raw[2] * 1.005f; u_peak[3] = p_raw[3] * 1.005f;
            }
            __syncthreads();
            if (w2 < 4u) {
                u32 vb2 = blockIdx.x * HH_V8_TILE;
                u32 r0 = (w2 << 4u) + g2, vc = q2 << 1u;
#pragma unroll 1
                for (u32 half = 0u; half < 2u; half++) {
                    u32 rr = r0 + (half << 3u);
                    float u0 = (rr < L) ? ((half == 0u) ? acc[0] : acc[2]) : 0.0f;
                    float u1 = (rr < L) ? ((half == 0u) ? acc[1] : acc[3]) : 0.0f;
                    if (rr < L && vb2 + vc < width) {
                        float bva = (half == 0u) ? bv00 : bv10;
                        float bvb = (half == 0u) ? bv01 : bv11;
                        float pk0 = (half == 0u) ? u_peak[0] : u_peak[2];
                        float pk1 = (half == 0u) ? u_peak[1] : u_peak[3];
                        if (hh_u_bad(proj_exp, half << 1u, u0, pk0, bva)) bad_u = true;
                        if (vb2 + vc + 1u < width
                            && hh_u_bad(proj_exp, (half << 1u) | 1u, u1, pk1, bvb))
                            bad_u = true;
                    }
                    *reinterpret_cast<float2*>(&sm.su.u.u_f32[rr][vc]) = make_float2(u0, u1);
                    u32 tk = ((half == 0u) ? (ts_r01 >> 8u) : (ts_r01 >> 24u)) & 255u;
                    float ee = (rr < L) ? __ldg(&p2.exp_last[tk]) : 0.0f;
                    hh_store_planes(
                        sm.su.u.u_hilo[0], sm.su.u.u_hilo[1], sm.su.u.u_hilo[2], g2, (rr >> 3u) * 4u + q2, u0 * ee, u1 * ee);
                }
            }
            if (__syncthreads_or(bad_u ? 1 : 0) != 0) use_seq = true;
            if (!use_seq) {
                // Split Cq @ u three ways across warps.
                u32 q0_steps = (((cnt < 16u ? cnt : 16u) * hh) + 7u) >> 3u;
                u32 q1_steps = (cnt > 16u) ? (((cnt * hh) + 7u) >> 3u) : 0u;
                float pq0 = acc[0], pq1 = acc[1], pq2 = acc[2], pq3 = acc[3];
                float op[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (w2 == 4u) {
                    u32 s1 = (q0_steps + 2u) / 3u;
                    hh_solve_cq_u_range<HH_V8_TILE>(acc, op, p2.cq0_frag, p2.cq1_frag, sm.su.u.u_f32, 0u, 0u, l2, 0u, s1);
                } else if (w2 == 0u || w2 == 1u) {
                    u32 s1 = (q0_steps + 2u) / 3u;
                    u32 s2 = (2u * q0_steps + 2u) / 3u;
                    u32 sb = (w2 == 0u) ? s1 : s2;
                    u32 se = (w2 == 0u) ? s2 : q0_steps;
                    if (sb < se) {
                        float ho[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        hh_solve_cq_u_range<HH_V8_TILE>(ho, op, p2.cq0_frag, p2.cq1_frag, sm.su.u.u_f32, 0u, 0u, l2, sb, se);
                        sm.ru.cq0_part[w2][l2][0] = make_float4(ho[0], ho[1], ho[2], ho[3]);
                        sm.ru.cq0_part[w2][l2][1] = make_float4(op[0], op[1], op[2], op[3]);
                    }
                } else if (w2 == 5u && cnt > 16u) {
                    u32 s1 = (q1_steps + 2u) / 3u;
                    hh_solve_cq_u_range<HH_V8_TILE>(acc, op, p2.cq0_frag, p2.cq1_frag, sm.su.u.u_f32, 1u, 0u, l2, 0u, s1);
                } else if ((w2 == 2u || w2 == 3u) && cnt > 16u) {
                    u32 s1 = (q1_steps + 2u) / 3u;
                    u32 s2 = (2u * q1_steps + 2u) / 3u;
                    u32 sb = (w2 == 2u) ? s1 : s2;
                    u32 se = (w2 == 2u) ? s2 : q1_steps;
                    if (sb < se) {
                        float ho[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        hh_solve_cq_u_range<HH_V8_TILE>(ho, op, p2.cq0_frag, p2.cq1_frag, sm.su.u.u_f32, 1u, 0u, l2, sb, se);
                        sm.su.u.cq1_part[w2 - 2u][l2] = make_float4(ho[0], ho[1], op[0], op[1]);
                    }
                }
                __syncthreads();
                bool bad_o = false;
                if (w2 == 4u) {
                    u32 s1 = (q0_steps + 2u) / 3u;
                    u32 s2 = (2u * q0_steps + 2u) / 3u;
                    if (s1 < s2) {
                        float4 ho = sm.ru.cq0_part[0][l2][0], hp = sm.ru.cq0_part[0][l2][1];
                        acc[0] += ho.x; acc[1] += ho.y; acc[2] += ho.z; acc[3] += ho.w;
                        op[0] += hp.x; op[1] += hp.y; op[2] += hp.z; op[3] += hp.w;
                    }
                    if (s2 < q0_steps) {
                        float4 ho = sm.ru.cq0_part[1][l2][0], hp = sm.ru.cq0_part[1][l2][1];
                        acc[0] += ho.x; acc[1] += ho.y; acc[2] += ho.z; acc[3] += ho.w;
                        op[0] += hp.x; op[1] += hp.y; op[2] += hp.z; op[3] += hp.w;
                    }
                    u32 vb2 = blockIdx.x * HH_V8_TILE, vc = q2 << 1u;
                    bad_o = hh_check_cq_bad(acc, op, pq0, pq1, pq2, pq3, 0u, g2, cnt,
                                            vb2 + vc < width, vb2 + vc + 1u < width);
                } else if (w2 == 5u && cnt > 16u) {
                    u32 s1 = (q1_steps + 2u) / 3u;
                    u32 s2 = (2u * q1_steps + 2u) / 3u;
                    if (s1 < s2) {
                        float4 hp = sm.su.u.cq1_part[0][l2];
                        acc[0] += hp.x; acc[1] += hp.y; op[0] += hp.z; op[1] += hp.w;
                    }
                    if (s2 < q1_steps) {
                        float4 hp = sm.su.u.cq1_part[1][l2];
                        acc[0] += hp.x; acc[1] += hp.y; op[0] += hp.z; op[1] += hp.w;
                    }
                    u32 vb2 = blockIdx.x * HH_V8_TILE, vc = q2 << 1u;
                    bad_o = hh_check_cq_bad(acc, op, pq0, pq1, pq2, pq3, 1u, g2, cnt,
                                            vb2 + vc < width, vb2 + vc + 1u < width);
                }
                if (__syncthreads_or(bad_o ? 1 : 0) != 0) use_seq = true;
            }
        }

        if (use_seq) {
            if ((fl & 128u) != 0u) {
                hh_cp_async_wait<0>();
                __syncthreads();
            }
            fl &= ~6u;
            u32 stid = threadIdx.x;
            asm("" : "+r"(stid));
            u32 sw = stid >> 5u, sl = stid & 31u, sg = sl >> 2u, st = sl & 3u;
            u32 vbs = blockIdx.x * HH_V8_TILE;
            u32 io = (store >> 1u) & 63u;
#pragma unroll 1
            for (u32 step = 0u; step < cnt; step++) {
                hh_seq_token<HH_V8_TILE, HH_V8_NT>(
                    sm.qu.seq, s_reg, q, k, v, decay, rate, out, scale, heads, kv_heads,
                    width, hh, head, kh, vbs, descs[cid].row_idx[step], io, stid, sw, sg, st);
            }
            cid = next_cid;
            continue;
        }

        {
            u32 t3 = threadIdx.x;
            asm("" : "+r"(t3));
            u32 w3 = t3 >> 5u, l3 = t3 & 31u, g3 = l3 >> 2u, q3 = l3 & 3u;

            if ((w3 == 4u || w3 == 5u) && (((w3 - 4u) << 4u) < cnt)) {
                u32 qm = w3 - 4u;
                u32 vb3 = blockIdx.x * HH_V8_TILE;
                u32 qr0 = (qm << 4u) + g3, vc = q3 << 1u;
                bool bf_o = (store & 64u) != 0u;
                if (vb3 + vc < width) {
                    bool vc1_in = (vb3 + vc + 1u < width);
#pragma unroll 1
                    for (u32 half = 0u; half < 2u; half++) {
                        u32 rr = qr0 + (half << 3u);
                        if (rr < cnt) {
                            float o0 = ((half == 0u) ? acc[0] : acc[2]) * scale;
                            float o1 = ((half == 0u) ? acc[1] : acc[3]) * scale;
                            u64 o_off = (u64(__ldg(&descs[cid].row_idx[rr])) * u64(heads) + u64(head)) * u64(width) + u64(vb3 + vc);
                            if (vc1_in) hh_st2(out, o_off, o0, o1, bf_o);
                            else hh_st1(out, o_off, o0, bf_o);
                        }
                    }
                }
            }

            hh_scale_s<HH_V8_NT>(s_reg, __ldg(&preps[u64(cid) * u64(heads) + u64(head)].exp_g[cnt - 1u]));
            hh_state_upd_v8(
                s_reg,
                hh_smem_addr(&sm.buf_k[fl & 1u][0][0]),
                hh_smem_addr(&sm.su.u.u_hilo[0][0][0]),
                hh_smem_addr(&sm.su.u.u_hilo[1][0][0]),
                hh_smem_addr(&sm.su.u.u_hilo[2][0][0]),
                w3, l3, (L + 15u) >> 4u);

            if ((fl & 64u) != 0u) {
                __syncthreads();
                bool sb = hh_pack_s0_hilo3<HH_V8_TILE, HH_V8_NT>(
                    sm.su.buf_s[0], sm.su.buf_s[1], sm.su.buf_s[2], s_reg, w3, g3, q3);
                fl = (fl & ~8u) | (sb ? 12u : 4u);
            } else {
                fl &= ~4u;
            }
        }

        if ((fl & 128u) != 0u) {
            hh_cp_async_wait<0>();
            fl = (fl ^ 1u) | 2u;
        } else {
            fl &= ~2u;
        }
        __syncthreads();

        cid = next_cid;
    }

    TESSERA_PDL_GO();
    if ((fl & 16u) != 0u && (store & 1u) != 0u) {
        u32 te = threadIdx.x;
        asm("" : "+r"(te));
        u32 we = te >> 5u, le = te & 31u, ge = le >> 2u, qe = le & 3u;
        u32 vbe = blockIdx.x * HH_V8_TILE;
        u64 state_base = u64(pair) * u64(HH_DK) * u64(width) + u64(vbe);
        hh_store_s<HH_V8_TILE, HH_V8_NT>(s_reg, keep, state_base, width, vbe, we, ge, qe);
    }
}

#endif
