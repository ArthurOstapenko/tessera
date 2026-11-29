// CUDA BF16 MMA ragged prefill attention.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

constexpr u32 CS_WARPS = 4u;
constexpr u32 CS_BQ = CS_WARPS * 16u;
constexpr u32 CS_BK = 32u;
constexpr u32 CS_THREADS = CS_WARPS * 32u;
constexpr u32 CS_RD = 16u;
constexpr u32 CS_NONE = 0xffffffffu;
constexpr float CS_FLOOR = -1e30f;
constexpr float CS_CUT = -1e20f;
constexpr float CS_LOG2E = 1.4426950408889634f;

TESSERA_FN float cs_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

TESSERA_FN u32 cs_pack_bf16(float lo, float hi) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

TESSERA_FN void cs_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

TESSERA_FN void cs_ldm_x2(u32 d[2], const void* s) {
    u32 a = u32(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(a));
}

TESSERA_FN void cs_ldm_x2_t(u32 d[2], const void* s) {
    u32 a = u32(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(a));
}

TESSERA_FN u32 cs_swiz(u32 row, u32 col) {
    return col ^ ((row & 7u) << 3u);
}

TESSERA_FN float cs_row_max4(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

TESSERA_FN float cs_row_sum4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

TESSERA_FN u32 cs_kept_row(u32 slot, u32 pos, u32 mode, u32 param,
                           u32 pshift, u32 pmask, const u32* table) {
    if (mode == 0u) return slot * param + pos;
    if (mode == 1u) return slot * param + (pos % param);
    return (table[u64(slot) * param + (pos >> pshift)] << pshift) | (pos & pmask);
}

template <u32 KV_FMT>
TESSERA_FN uint4 cs_load8_bf16(const u8* buf, u64 off) {
    if constexpr (KV_FMT == 1u) {
        return *reinterpret_cast<const uint4*>(buf + (off << 1u));
    }
    if constexpr (KV_FMT == 2u) {
        uint2 raw = *reinterpret_cast<const uint2*>(buf + off);
        float4 lo = prim::from_e4m3x4(raw.x);
        float4 hi = prim::from_e4m3x4(raw.y);
        return make_uint4(
            cs_pack_bf16(lo.x, lo.y), cs_pack_bf16(lo.z, lo.w),
            cs_pack_bf16(hi.x, hi.y), cs_pack_bf16(hi.z, hi.w));
    }
    const float* fp = reinterpret_cast<const float*>(buf + (off << 2u));
    float4 v0 = *reinterpret_cast<const float4*>(fp);
    float4 v1 = *reinterpret_cast<const float4*>(fp + 4u);
    return make_uint4(
        cs_pack_bf16(v0.x, v0.y), cs_pack_bf16(v0.z, v0.w),
        cs_pack_bf16(v1.x, v1.y), cs_pack_bf16(v1.z, v1.w));
}

// Scalar relative-bias dot product for non-contiguous query positions.
TESSERA_FN float cs_rel_dot(
    const float* rel_a, const u8* rel_b, u64 q_off, u32 dist, u32 rel_mode) {
    u64 k_off = u64(dist) * CS_RD;
    float sum = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        float4 qa = *reinterpret_cast<const float4*>(rel_a + q_off + i * 4u);
        float4 kb;
        if (rel_mode == 1u) {
            uint2 w = *reinterpret_cast<const uint2*>(rel_b + ((k_off + i * 4u) << 1u));
            kb = make_float4(
                __uint_as_float(w.x << 16u), __uint_as_float(w.x & 0xffff0000u),
                __uint_as_float(w.y << 16u), __uint_as_float(w.y & 0xffff0000u));
        } else {
            kb = *reinterpret_cast<const float4*>(rel_b + ((k_off + i * 4u) << 2u));
        }
        sum = fmaf(qa.x, kb.x, fmaf(qa.y, kb.y, fmaf(qa.z, kb.z, fmaf(qa.w, kb.w, sum))));
    }
    return sum * CS_LOG2E;
}

TESSERA_FN float cs_sink_inv(
    float m_max, float l_sum, const float* sinks, u32 sink_mode, u32 hq, u64 list) {
    if (l_sum <= 0.0f) return 0.0f;
    float inv = 1.0f / l_sum;
    if (sink_mode > 0u) {
        float sk = sinks[(sink_mode == 1u) ? u64(hq) : list];
        if (__float_as_uint(sk) != 0xff800000u) {
            float sk2 = sk * CS_LOG2E;
            float m_all = fmaxf(m_max, sk2);
            float sc_o = cs_exp2(m_max - m_all);
            float sc_s = cs_exp2(sk2 - m_all);
            float denom = fmaf(l_sum, sc_o, sc_s);
            inv = (denom > 0.0f) ? (sc_o / denom) : 0.0f;
        }
    }
    return inv;
}

template <u32 D>
struct CsSmem {
    u16 s_k[CS_BK][D];
    u16 s_v[CS_BK][D];
    union {
        u16 kr[CS_BQ + CS_BK][CS_RD];
        float rb[CS_WARPS][16u][48u];
    } rel;
    u32 slot_s[CS_BQ];
    u32 pos_s[CS_BQ];
    u32 from_s[CS_BQ];
    u32 to_s[CS_BQ];
};

struct CsSpan {
    u32 kv_start;
    u32 kv_end;
    int block_p0;
    bool contig;
    u32 w_lo;
    u32 w_hi;
    u32 w_max_f;
    u32 w_min_t;
};

template <u32 D>
TESSERA_FN CsSpan cs_pass_span(
    CsSmem<D>& sm, const u32* positions, u32 q0, u32 live_q, u32 slot, u32 keys,
    u32 before, u32 after, u32 rel_mode, u32 rel_win, u32 warp, u32 tid) {
    if (tid < CS_BQ) {
        bool mine = (tid < live_q) && (sm.slot_s[tid] == slot);
        u32 p = mine ? positions[q0 + tid] : 0u;
        u32 rf = (p > before) ? (p - before) : 0u;
        u32 rt = (u64(p) + u64(after) < u64(keys)) ? (p + after + 1u) : keys;
        sm.pos_s[tid] = p;
        sm.from_s[tid] = mine ? rf : 0u;
        sm.to_s[tid] = mine ? rt : 0u;
    }
    __syncthreads();

    CsSpan sp = {keys, 0u, 0, (rel_mode > 0u) && (rel_win > 0u), keys, 0u, 0u, 0xffffffffu};
    bool have_p = false;
    for (u32 r = 0u; r < CS_BQ; r++) {
        u32 rf = sm.from_s[r];
        u32 rt = sm.to_s[r];
        if (rt > rf) {
            sp.kv_start = min(sp.kv_start, rf);
            sp.kv_end = max(sp.kv_end, rt);
            int p0 = int(sm.pos_s[r]) - int(r);
            if (!have_p) {
                sp.block_p0 = p0;
                have_p = true;
            } else if (p0 != sp.block_p0) {
                sp.contig = false;
            }
        }
    }
    for (u32 r = 0u; r < 16u; r++) {
        u32 idx = warp * 16u + r;
        u32 rf = sm.from_s[idx];
        u32 rt = sm.to_s[idx];
        if (rt > rf) {
            sp.w_lo = min(sp.w_lo, rf);
            sp.w_hi = max(sp.w_hi, rt);
        }
        if (idx < live_q) {
            sp.w_max_f = max(sp.w_max_f, rf);
            sp.w_min_t = min(sp.w_min_t, rt);
        }
    }
    return sp;
}

template <u32 D, u32 KV_FMT>
TESSERA_FN void cs_stage_tile(
    CsSmem<D>& sm, const u8* k_buf, const u8* v_buf, const u8* rel_b,
    u32 slot, u32 hkv, u32 kv_heads, u32 k0, u32 kv_end,
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask, const u32* page_table,
    bool use_toep, int d_base, u32 rel_win, u32 rel_mode, u32 tid) {
    constexpr u32 VECS = D / 8u;
    constexpr u32 TOT = CS_BK * VECS;
    u32 kt = (k0 < kv_end) ? min(kv_end - k0, CS_BK) : 0u;
    for (u32 idx = tid; idx < TOT; idx += CS_THREADS) {
        u32 kr = idx / VECS;
        u32 kc = (idx % VECS) * 8u;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (kr < kt) {
            u32 row = cs_kept_row(slot, k0 + kr, kept_mode, kept_param, page_shift, page_mask,
                                  page_table);
            u64 off = (u64(row) * kv_heads + hkv) * u64(D) + kc;
            kv = cs_load8_bf16<KV_FMT>(k_buf, off);
            vv = cs_load8_bf16<KV_FMT>(v_buf, off);
        }
        u32 sc = cs_swiz(kr, kc);
        *reinterpret_cast<uint4*>(&sm.s_k[kr][sc]) = kv;
        *reinterpret_cast<uint4*>(&sm.s_v[kr][sc]) = vv;
    }
    if (use_toep && tid < (CS_BQ + CS_BK)) {
        int dist = d_base + int(tid);
        uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
        if (dist >= 0 && dist < int(rel_win)) {
            u64 base = u64(dist) * CS_RD;
            if (rel_mode == 1u) {
                b0 = *reinterpret_cast<const uint4*>(rel_b + (base << 1u));
                b1 = *reinterpret_cast<const uint4*>(rel_b + ((base + 8u) << 1u));
            } else {
                b0 = cs_load8_bf16<0u>(rel_b, base);
                b1 = cs_load8_bf16<0u>(rel_b, base + 8u);
            }
        }
        *reinterpret_cast<uint4*>(&sm.rel.kr[tid][0u]) = b0;
        *reinterpret_cast<uint4*>(&sm.rel.kr[tid][8u]) = b1;
    }
}

template <u32 D, u32 KV_FMT>
TESSERA_FN void cs_attend_slot(
    CsSmem<D>& sm, const u32 (&q_a)[D / 16u][4], const u32 (&r_a)[4],
    const u8* k_buf, const u8* v_buf, const u32* positions, const float* sinks,
    const float* rel_a, const u8* rel_b, const u32* page_table, float* out,
    u32 slot, u32 q0, u32 live_q, u32 row0, u32 row1, u32 ql0, u32 ql1,
    u32 hq, u32 hkv, u32 rows, u32 keys, u32 heads, u32 kv_heads,
    u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode,
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask,
    u32 warp, u32 lane, u32 tid) {
    constexpr u32 KS = D / 16u;
    constexpr u32 DT = D / 8u;
    constexpr u32 NT_K = CS_BK / 8u;
    u32 g = lane >> 2u;
    u32 l = lane & 3u;

    CsSpan sp = cs_pass_span<D>(
        sm, positions, q0, live_q, slot, keys, before, after, rel_mode, rel_win, warp, tid);

    u32 from0 = sm.from_s[ql0], to0 = sm.to_s[ql0], pos0 = sm.pos_s[ql0];
    u32 from1 = sm.from_s[ql1], to1 = sm.to_s[ql1], pos1 = sm.pos_s[ql1];
    bool act0 = (row0 < rows) && (sm.slot_s[ql0] == slot);
    bool act1 = (row1 < rows) && (sm.slot_s[ql1] == slot);

    float o_acc[DT][4];
#pragma unroll
    for (u32 dt = 0u; dt < DT; dt++) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float m_max0 = CS_FLOOR, m_max1 = CS_FLOOR;
    float l_sum0 = 0.0f, l_sum1 = 0.0f;

    for (u32 k0 = sp.kv_start; k0 < sp.kv_end; k0 += CS_BK) {
        int d_base = sp.block_p0 - int(k0 + CS_BK - 1u);
        bool use_toep = sp.contig && (d_base + int(CS_BQ + CS_BK) > 0) &&
                        (d_base < int(rel_win));

        cs_stage_tile<D, KV_FMT>(
            sm, k_buf, v_buf, rel_b, slot, hkv, kv_heads, k0, sp.kv_end, kept_mode, kept_param,
            page_shift, page_mask, page_table, use_toep, d_base, rel_win, rel_mode, tid);
        __syncthreads();

        if (use_toep) {
            float rb_reg[6][4];
#pragma unroll
            for (u32 rt = 0u; rt < 6u; rt++) {
                rb_reg[rt][0] = 0.0f;
                rb_reg[rt][1] = 0.0f;
                rb_reg[rt][2] = 0.0f;
                rb_reg[rt][3] = 0.0f;
                u32 kb[2];
                u32 kr_row = warp * 16u + rt * 8u + (lane & 7u);
                u32 kr_col = lane & 8u;
                cs_ldm_x2(kb, &sm.rel.kr[kr_row][kr_col]);
                cs_mma_bf16(rb_reg[rt], r_a, kb);
            }
            __syncthreads();
#pragma unroll
            for (u32 rt = 0u; rt < 6u; rt++) {
                u32 col = rt * 8u + (l << 1u);
                sm.rel.rb[warp][g][col] = rb_reg[rt][0];
                sm.rel.rb[warp][g][col + 1u] = rb_reg[rt][1];
                sm.rel.rb[warp][g + 8u][col] = rb_reg[rt][2];
                sm.rel.rb[warp][g + 8u][col + 1u] = rb_reg[rt][3];
            }
            __syncthreads();
        }

        bool warp_on = (sp.w_lo < sp.w_hi) && (k0 + CS_BK > sp.w_lo) && (k0 < sp.w_hi);
        if (warp_on) {
            bool all_in = (k0 >= sp.w_max_f) && (k0 + CS_BK <= sp.w_min_t);
            float sc[NT_K][4];
#pragma unroll
            for (u32 nt = 0u; nt < NT_K; nt++) {
                sc[nt][0] = 0.0f;
                sc[nt][1] = 0.0f;
                sc[nt][2] = 0.0f;
                sc[nt][3] = 0.0f;
            }
#pragma unroll
            for (u32 ks = 0u; ks < KS; ks++) {
#pragma unroll
                for (u32 nt = 0u; nt < NT_K; nt++) {
                    u32 kr = nt * 8u + (lane & 7u);
                    u32 kc = cs_swiz(kr, ks * 16u + (lane & 8u));
                    u32 kb[2];
                    cs_ldm_x2(kb, &sm.s_k[kr][kc]);
                    cs_mma_bf16(sc[nt], q_a[ks], kb);
                }
            }

            u64 list0 = u64(row0) * heads + hq;
            u64 list1 = u64(row1) * heads + hq;
#pragma unroll
            for (u32 nt = 0u; nt < NT_K; nt++) {
#pragma unroll
                for (u32 e = 0u; e < 2u; e++) {
                    u32 k_off = nt * 8u + (l << 1u) + e;
                    u32 kp = k0 + k_off;
                    bool s0 = act0 && (all_in || (kp >= from0 && kp < to0));
                    if (!s0) {
                        sc[nt][e] = CS_FLOOR;
                    } else if (rel_win > 0u && kp <= pos0 && (pos0 - kp) < rel_win) {
                        if (use_toep) {
                            sc[nt][e] += sm.rel.rb[warp][g][31u + g - k_off];
                        } else if (rel_mode == 0u) {
                            sc[nt][e] += rel_a[list0 * rel_win + (pos0 - kp)] * CS_LOG2E;
                        } else {
                            sc[nt][e] += cs_rel_dot(
                                rel_a, rel_b, list0 * CS_RD, pos0 - kp, rel_mode);
                        }
                    }
                    bool s1 = act1 && (all_in || (kp >= from1 && kp < to1));
                    if (!s1) {
                        sc[nt][2u + e] = CS_FLOOR;
                    } else if (rel_win > 0u && kp <= pos1 && (pos1 - kp) < rel_win) {
                        if (use_toep) {
                            sc[nt][2u + e] += sm.rel.rb[warp][g + 8u][39u + g - k_off];
                        } else if (rel_mode == 0u) {
                            sc[nt][2u + e] += rel_a[list1 * rel_win + (pos1 - kp)] * CS_LOG2E;
                        } else {
                            sc[nt][2u + e] += cs_rel_dot(
                                rel_a, rel_b, list1 * CS_RD, pos1 - kp, rel_mode);
                        }
                    }
                }
            }

            float tm0 = CS_FLOOR, tm1 = CS_FLOOR;
#pragma unroll
            for (u32 nt = 0u; nt < NT_K; nt++) {
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            tm0 = cs_row_max4(tm0);
            tm1 = cs_row_max4(tm1);
            float nm0 = fmaxf(m_max0, tm0);
            float nm1 = fmaxf(m_max1, tm1);
            float ms0 = (nm0 > CS_CUT) ? nm0 : 0.0f;
            float ms1 = (nm1 > CS_CUT) ? nm1 : 0.0f;
            float a0 = (m_max0 > CS_CUT) ? cs_exp2(m_max0 - ms0) : 0.0f;
            float a1 = (m_max1 > CS_CUT) ? cs_exp2(m_max1 - ms1) : 0.0f;

#pragma unroll
            for (u32 dt = 0u; dt < DT; dt++) {
                o_acc[dt][0] *= a0;
                o_acc[dt][1] *= a0;
                o_acc[dt][2] *= a1;
                o_acc[dt][3] *= a1;
            }

            float rs0 = 0.0f, rs1 = 0.0f;
            u32 p_a[2][4];
#pragma unroll
            for (u32 nt = 0u; nt < NT_K; nt++) {
                float p0 = (sc[nt][0] > CS_CUT) ? cs_exp2(sc[nt][0] - ms0) : 0.0f;
                float p1 = (sc[nt][1] > CS_CUT) ? cs_exp2(sc[nt][1] - ms0) : 0.0f;
                float p2 = (sc[nt][2] > CS_CUT) ? cs_exp2(sc[nt][2] - ms1) : 0.0f;
                float p3 = (sc[nt][3] > CS_CUT) ? cs_exp2(sc[nt][3] - ms1) : 0.0f;
                rs0 += p0 + p1;
                rs1 += p2 + p3;
                u32 ks = nt >> 1u;
                u32 hi = (nt & 1u) << 1u;
                p_a[ks][hi] = cs_pack_bf16(p0, p1);
                p_a[ks][hi + 1u] = cs_pack_bf16(p2, p3);
            }
            rs0 = cs_row_sum4(rs0);
            rs1 = cs_row_sum4(rs1);
            l_sum0 = fmaf(l_sum0, a0, rs0);
            l_sum1 = fmaf(l_sum1, a1, rs1);
            m_max0 = nm0;
            m_max1 = nm1;

#pragma unroll
            for (u32 ks = 0u; ks < 2u; ks++) {
                u32 vr = ks * 16u + (lane & 15u);
#pragma unroll
                for (u32 dt = 0u; dt < DT; dt++) {
                    u32 vc = cs_swiz(vr, dt * 8u);
                    u32 vb[2];
                    cs_ldm_x2_t(vb, &sm.s_v[vr][vc]);
                    cs_mma_bf16(o_acc[dt], p_a[ks], vb);
                }
            }
        }
        if (k0 + CS_BK < sp.kv_end) __syncthreads();
    }

    if (act0) {
        u64 list0 = u64(row0) * heads + hq;
        float inv0 = cs_sink_inv(m_max0, l_sum0, sinks, sink_mode, hq, list0);
        float* op0 = out + list0 * u64(D);
#pragma unroll
        for (u32 dt = 0u; dt < DT; dt++) {
            *reinterpret_cast<float2*>(op0 + dt * 8u + (l << 1u)) =
                make_float2(o_acc[dt][0] * inv0, o_acc[dt][1] * inv0);
        }
    }
    if (act1) {
        u64 list1 = u64(row1) * heads + hq;
        float inv1 = cs_sink_inv(m_max1, l_sum1, sinks, sink_mode, hq, list1);
        float* op1 = out + list1 * u64(D);
#pragma unroll
        for (u32 dt = 0u; dt < DT; dt++) {
            *reinterpret_cast<float2*>(op1 + dt * 8u + (l << 1u)) =
                make_float2(o_acc[dt][2] * inv1, o_acc[dt][3] * inv1);
        }
    }
}

template <u32 D, u32 KV_FMT>
TESSERA_FN void cs_sunk_body(
    const float* q, const u8* k_buf, const u8* v_buf,
    const u32* slots, const u32* positions, const float* sinks,
    const float* rel_a, const u8* rel_b, const u32* page_table, float* out,
    float scale, u32 rows, u32 keys, u32 heads, u32 kv_heads,
    u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode,
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask) {
    constexpr u32 KS = D / 16u;
    __shared__ __align__(16) CsSmem<D> sm;

    u32 n_qblk = (rows + CS_BQ - 1u) / CS_BQ;
    u32 gqa = heads / kv_heads;
    u32 per_kv = n_qblk * gqa;
    u32 hkv = (per_kv > 0u) ? (blockIdx.x / per_kv) : kv_heads;
    if (hkv >= kv_heads) return;
    u32 sub = blockIdx.x - hkv * per_kv;
    u32 hq = hkv * gqa + (sub % gqa);
    u32 q0 = ((n_qblk - 1u) - (sub / gqa)) * CS_BQ;
    u32 live_q = (q0 < rows) ? min(rows - q0, CS_BQ) : 0u;
    if (live_q == 0u) return;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 ql0 = warp * 16u + (lane >> 2u);
    u32 ql1 = ql0 + 8u;
    u32 row0 = q0 + ql0;
    u32 row1 = q0 + ql1;

    if (tid < CS_BQ) {
        sm.slot_s[tid] = (tid < live_q) ? slots[q0 + tid] : CS_NONE;
    }
    __syncthreads();

    float sc_l2 = scale * CS_LOG2E;
    u32 l = lane & 3u;
    const float* qp0 = (row0 < rows) ? (q + (u64(row0) * heads + hq) * u64(D)) : nullptr;
    const float* qp1 = (row1 < rows) ? (q + (u64(row1) * heads + hq) * u64(D)) : nullptr;

    u32 q_a[KS][4];
#pragma unroll
    for (u32 ks = 0u; ks < KS; ks++) {
        u32 c0 = ks * 16u + (l << 1u);
        u32 c1 = c0 + 8u;
        q_a[ks][0] = 0u;
        q_a[ks][1] = 0u;
        q_a[ks][2] = 0u;
        q_a[ks][3] = 0u;
        if (qp0 != nullptr) {
            float2 a0 = *reinterpret_cast<const float2*>(qp0 + c0);
            float2 a2 = *reinterpret_cast<const float2*>(qp0 + c1);
            q_a[ks][0] = cs_pack_bf16(a0.x * sc_l2, a0.y * sc_l2);
            q_a[ks][2] = cs_pack_bf16(a2.x * sc_l2, a2.y * sc_l2);
        }
        if (qp1 != nullptr) {
            float2 a1 = *reinterpret_cast<const float2*>(qp1 + c0);
            float2 a3 = *reinterpret_cast<const float2*>(qp1 + c1);
            q_a[ks][1] = cs_pack_bf16(a1.x * sc_l2, a1.y * sc_l2);
            q_a[ks][3] = cs_pack_bf16(a3.x * sc_l2, a3.y * sc_l2);
        }
    }

    u32 r_a[4] = {0u, 0u, 0u, 0u};
    if (rel_mode > 0u) {
        u32 c0 = l << 1u;
        u32 c1 = c0 + 8u;
        if (row0 < rows) {
            const float* rp0 = rel_a + (u64(row0) * heads + hq) * CS_RD;
            float2 v0 = *reinterpret_cast<const float2*>(rp0 + c0);
            float2 v2 = *reinterpret_cast<const float2*>(rp0 + c1);
            r_a[0] = cs_pack_bf16(v0.x * CS_LOG2E, v0.y * CS_LOG2E);
            r_a[2] = cs_pack_bf16(v2.x * CS_LOG2E, v2.y * CS_LOG2E);
        }
        if (row1 < rows) {
            const float* rp1 = rel_a + (u64(row1) * heads + hq) * CS_RD;
            float2 v1 = *reinterpret_cast<const float2*>(rp1 + c0);
            float2 v3 = *reinterpret_cast<const float2*>(rp1 + c1);
            r_a[1] = cs_pack_bf16(v1.x * CS_LOG2E, v1.y * CS_LOG2E);
            r_a[3] = cs_pack_bf16(v3.x * CS_LOG2E, v3.y * CS_LOG2E);
        }
    }

    bool uniform_slot = true;
    for (u32 j = 1u; j < live_q; j++) {
        uniform_slot = uniform_slot && (sm.slot_s[j] == sm.slot_s[0]);
    }
    u32 limit = uniform_slot ? 1u : live_q;
    for (u32 pass = 0u; pass < limit; pass++) {
        u32 slot = sm.slot_s[pass];
        bool seen_before = false;
        for (u32 j = 0u; j < pass; j++) {
            seen_before = seen_before || (sm.slot_s[j] == slot);
        }
        if (slot == CS_NONE || seen_before) continue;
        cs_attend_slot<D, KV_FMT>(
            sm, q_a, r_a, k_buf, v_buf, positions, sinks, rel_a, rel_b, page_table, out,
            slot, q0, live_q, row0, row1, ql0, ql1, hq, hkv, rows, keys, heads, kv_heads,
            before, after, sink_mode, rel_win, rel_mode, kept_mode, kept_param, page_shift,
            page_mask, warp, lane, tid);
        if (pass + 1u < limit) __syncthreads();
    }
}

}  // namespace

#define CS_SUNK_ENTRY(NAME, DIM, FMT)                                                          \
extern "C" __global__ __launch_bounds__(128, 2) void NAME(                                     \
    const float* q, const u8* k_buf, const u8* v_buf,                                          \
    const u32* slots, const u32* positions, const float* sinks,                                \
    const float* rel_a, const u8* rel_b, const u32* page_table, float* out,                    \
    float scale, u32 rows, u32 keys, u32 heads, u32 kv_heads,                                  \
    u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode,                           \
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask) {                            \
    cs_sunk_body<DIM, FMT>(                                                                    \
        q, k_buf, v_buf, slots, positions, sinks, rel_a, rel_b, page_table, out,               \
        scale, rows, keys, heads, kv_heads, before, after, sink_mode,                          \
        rel_win, rel_mode, kept_mode, kept_param, page_shift, page_mask);                      \
}

CS_SUNK_ENTRY(cuda_flash_sunk_64_f32, 64u, 0u)
CS_SUNK_ENTRY(cuda_flash_sunk_64_bf16, 64u, 1u)
CS_SUNK_ENTRY(cuda_flash_sunk_64_fp8, 64u, 2u)
CS_SUNK_ENTRY(cuda_flash_sunk_128_f32, 128u, 0u)
CS_SUNK_ENTRY(cuda_flash_sunk_128_bf16, 128u, 1u)
CS_SUNK_ENTRY(cuda_flash_sunk_128_fp8, 128u, 2u)

#endif  // defined(TESSERA_CUDA)
