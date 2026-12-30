// Zero-spill Split-PDL CUDA tree-topology depthwise causal conv kernel.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

constexpr u32 TCONV_THREADS = 32u;
constexpr u32 TCONV_MIN_BLOCKS = 8u;
constexpr u32 TCONV_MAX_NODES = 64u;
constexpr u32 TCONV_MAX_HIST = 8u;

namespace {

struct alignas(16) TconvSmem {
    u32 slots[TCONV_MAX_NODES];
    u32 positions[TCONV_MAX_NODES];
    u8 parents[TCONV_MAX_NODES];
    u8 lag[TCONV_MAX_NODES][TCONV_MAX_HIST];
    float hist[TCONV_MAX_HIST][TCONV_THREADS];
    float w_sc[TCONV_MAX_HIST + 1u][TCONV_THREADS];
    u64 active;
    u64 zero_mask;
    u32 last_r;
    u32 needs_state;
};
static_assert(sizeof(TconvSmem) <= 3584u, "TconvSmem exceeds budget");

TESSERA_FN float tc_ld(const void* p, u64 idx, u32 bf16) {
    return bf16 ? prim::from_bf16(static_cast<const u16*>(p)[idx])
                : static_cast<const float*>(p)[idx];
}

TESSERA_FN void tc_st(void* p, u64 idx, float v, u32 bf16) {
    if (bf16) static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

TESSERA_FN float4 tc_z4() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }

TESSERA_FN float4 tc_ld4(const void* p, u64 off, u32 bf16) {
    return bf16 ? prim::load_io4<true>(p, off) : prim::load_io4<false>(p, off);
}

TESSERA_FN void tc_st4(void* p, u64 off, float4 v, u32 bf16) {
    if (bf16) prim::store_io4<true>(p, off, v);
    else prim::store_io4<false>(p, off, v);
}

TESSERA_FN float4 tc_ldf4(const float* p) { return *reinterpret_cast<const float4*>(p); }
TESSERA_FN void tc_stf4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }

TESSERA_FN void tc_ld_w4(const void* w, u64 c4, u32 w_bf, float4 wt[4]) {
    if (w_bf) {
        const uint4* wp = reinterpret_cast<const uint4*>(static_cast<const u16*>(w) + (c4 << 2u));
        uint4 a = __ldg(wp), b = __ldg(wp + 1);
        wt[0] = make_float4(prim::from_bits(a.x << 16u), prim::from_bits(a.z << 16u),
                            prim::from_bits(b.x << 16u), prim::from_bits(b.z << 16u));
        wt[1] = make_float4(prim::from_bits(a.x & 0xFFFF0000u), prim::from_bits(a.z & 0xFFFF0000u),
                            prim::from_bits(b.x & 0xFFFF0000u), prim::from_bits(b.z & 0xFFFF0000u));
        wt[2] = make_float4(prim::from_bits(a.y << 16u), prim::from_bits(a.w << 16u),
                            prim::from_bits(b.y << 16u), prim::from_bits(b.w << 16u));
        wt[3] = make_float4(prim::from_bits(a.y & 0xFFFF0000u), prim::from_bits(a.w & 0xFFFF0000u),
                            prim::from_bits(b.y & 0xFFFF0000u), prim::from_bits(b.w & 0xFFFF0000u));
    } else {
        const float4* wp = reinterpret_cast<const float4*>(w) + c4;
        float4 r0 = __ldg(wp), r1 = __ldg(wp + 1), r2 = __ldg(wp + 2), r3 = __ldg(wp + 3);
        wt[0] = make_float4(r0.x, r1.x, r2.x, r3.x);
        wt[1] = make_float4(r0.y, r1.y, r2.y, r3.y);
        wt[2] = make_float4(r0.z, r1.z, r2.z, r3.z);
        wt[3] = make_float4(r0.w, r1.w, r2.w, r3.w);
    }
}

TESSERA_FN float4 tc_muladd4(float4 acc, float4 a, float4 b, u32 fm) {
    if (fm) {
        return make_float4(fmaf(a.x, b.x, acc.x), fmaf(a.y, b.y, acc.y), fmaf(a.z, b.z, acc.z),
                           fmaf(a.w, b.w, acc.w));
    }
    return make_float4(
        __fadd_rn(acc.x, __fmul_rn(a.x, b.x)), __fadd_rn(acc.y, __fmul_rn(a.y, b.y)),
        __fadd_rn(acc.z, __fmul_rn(a.z, b.z)), __fadd_rn(acc.w, __fmul_rn(a.w, b.w)));
}

TESSERA_FN float4 tc_eval4(float4 h0, float4 h1, float4 h2, float4 cur, const float4 wt[4],
                           u32 fm) {
    float4 s = fm ? make_float4(cur.x * wt[3].x, cur.y * wt[3].y, cur.z * wt[3].z, cur.w * wt[3].w)
                  : make_float4(__fmul_rn(cur.x, wt[3].x), __fmul_rn(cur.y, wt[3].y),
                                __fmul_rn(cur.z, wt[3].z), __fmul_rn(cur.w, wt[3].w));
    s = tc_muladd4(s, h0, wt[0], fm);
    s = tc_muladd4(s, h1, wt[1], fm);
    return tc_muladd4(s, h2, wt[2], fm);
}

TESSERA_FN float4 tc_src4(u32 code, const void* x, u32 x_bf, u32 width, u64 c4,
                          const float4 st[3]) {
    if (code < 64u) return tc_ld4(x, u64(code) * u64(width) + c4, x_bf);
    if (code == 64u) return st[0];
    if (code == 65u) return st[1];
    if (code == 66u) return st[2];
    return tc_z4();
}

TESSERA_FN float tc_src1(u32 code, const void* x, u32 x_bf, const float* state, u64 st_base,
                         u32 width, u64 c) {
    if (code < 64u) return tc_ld(x, u64(code) * u64(width) + c, x_bf);
    if (code < 72u) return state[st_base + u64(code - 64u) * u64(width)];
    return 0.0f;
}

TESSERA_FN void tc_build_seq(TconvSmem& sm, u32 s, u32 seqs, u32 lim, u32 hist, u32 commit_only,
                             u32 r_lo, u32 r_hi) {
    u64 active = 0ull, zero_mask = 0ull;
    u32 last_r = 0xFFFFFFFFu, needs_st = 0u;
    for (u32 r = 0u; r < lim; r++) {
        u32 r_slot = sm.slots[r];
        if (r_slot != s) {
            if (s == 0u && r_slot >= seqs) zero_mask |= (1ull << r);
            continue;
        }
        u32 p = u32(sm.parents[r]);
        if (p == 255u) {
            active |= (1ull << r);
            u32 nz = (sm.positions[r] != 0u) ? 1u : 0u;
            for (u32 j = 0u; j < hist; j++) sm.lag[r][j] = nz ? u8(64u + j) : u8(255u);
            if (!commit_only && r >= r_lo && r < r_hi) needs_st |= nz;
            last_r = r;
        } else if (p < r && ((active >> p) & 1ull) != 0ull) {
            active |= (1ull << r);
            for (u32 j = 0u; j + 1u < hist; j++) sm.lag[r][j] = sm.lag[p][j + 1u];
            sm.lag[r][hist - 1u] = u8(p);
            if (!commit_only && r >= r_lo && r < r_hi) {
                for (u32 j = 0u; j < hist; j++) {
                    if (sm.lag[r][j] >= 64u && sm.lag[r][j] < 72u) needs_st = 1u;
                }
            }
            last_r = r;
        } else {
            zero_mask |= (1ull << r);
        }
    }
    if (commit_only && last_r != 0xFFFFFFFFu) {
        for (u32 j = 1u; j < hist; j++) {
            if (sm.lag[last_r][j] >= 64u && sm.lag[last_r][j] < 72u) needs_st = 1u;
        }
    }
    sm.active = active;
    sm.zero_mask = zero_mask;
    sm.last_r = last_r;
    sm.needs_state = needs_st;
}

}  // namespace

extern "C" __global__ __launch_bounds__(TCONV_THREADS, TCONV_MIN_BLOCKS) void tessera_tree_conv_rows(
    const void* x, const void* w, const u32* slots, const u32* positions, const u32* parents,
    const float* state, void* out, float* keep,
    u32 seqs, u32 rows, u32 max_rows, u32 width, u32 taps, u32 store_flags) {
    u32 tid = threadIdx.x;
    u32 hist = taps - 1u;
    u32 lim = (rows < max_rows) ? rows : max_rows;
    if (lim > TCONV_MAX_NODES) lim = TCONV_MAX_NODES;
    u32 r_chunks = (store_flags >> 16u) & 255u;
    if (r_chunks == 0u) r_chunks = 1u;
    u32 rc = (r_chunks == 1u) ? 0u : (u32(blockIdx.y) % r_chunks);
    u32 per = (lim + r_chunks - 1u) / r_chunks;
    u32 r_lo = rc * per;
    u32 r_hi = (r_lo + per < lim) ? (r_lo + per) : lim;
    if (hist == 0u || hist > TCONV_MAX_HIST || lim == 0u || r_lo >= lim) {
        TESSERA_PDL_WAIT();
        TESSERA_PDL_GO();
        return;
    }
    u32 r_span = r_hi - r_lo;
    u64 chunk_mask = (r_span == 64u) ? ~0ull : (((1ull << r_span) - 1ull) << r_lo);

    u32 store = store_flags & 1u, fast_math = (store_flags >> 1u) & 1u;
    u32 commit_only = (store_flags >> 2u) & 1u, early = (store_flags >> 3u) & 1u;
    u32 vec4_flag = (store_flags >> 4u) & 1u, mask = (store_flags >> 8u) & 255u;
    u32 x_bf = (mask >> 0u) & 1u, w_bf = (mask >> 1u) & 1u, o_bf = (mask >> 2u) & 1u;

    u64 io_al_x = x_bf ? 7ull : 15ull, io_al_o = o_bf ? 7ull : 15ull;
    bool use_vec4 = (vec4_flag != 0u) && ((width & 3u) == 0u) && (taps == 4u) &&
        ((reinterpret_cast<u64>(x) & io_al_x) == 0ull) &&
        ((reinterpret_cast<u64>(state) & 15ull) == 0ull) &&
        (commit_only != 0u ||
         (((reinterpret_cast<u64>(w) & 15ull) == 0ull) &&
          ((reinterpret_cast<u64>(out) & io_al_o) == 0ull))) &&
        (store == 0u || ((reinterpret_cast<u64>(keep) & 15ull) == 0ull));

    u64 c4 = (u64(blockIdx.x) * u64(TCONV_THREADS) + u64(tid)) << 2ull;
    u64 c1 = u64(blockIdx.x) * u64(TCONV_THREADS) + u64(tid);
    bool on4 = c4 < u64(width), on1 = c1 < u64(width);

    __shared__ TconvSmem sm;

    // Prefetch static weights before waiting on predecessor grid.
    float4 wt4[4];
    if (early != 0u && commit_only == 0u) {
        if (use_vec4 && on4) {
            tc_ld_w4(w, c4, w_bf, wt4);
        } else if (vec4_flag == 0u && on1) {
            u64 wb = c1 * u64(taps);
            for (u32 j = 0u; j <= hist; j++) sm.w_sc[j][tid] = tc_ld(w, wb + j, w_bf);
        }
    }

    TESSERA_PDL_WAIT();

    if (early == 0u && commit_only == 0u) {
        if (use_vec4 && on4) {
            tc_ld_w4(w, c4, w_bf, wt4);
        } else if (vec4_flag == 0u && on1) {
            u64 wb = c1 * u64(taps);
            for (u32 j = 0u; j <= hist; j++) sm.w_sc[j][tid] = tc_ld(w, wb + j, w_bf);
        }
    }

    for (u32 i = tid; i < lim; i += TCONV_THREADS) {
        sm.slots[i] = slots[i];
        sm.positions[i] = positions[i];
        u32 p = parents[i];
        sm.parents[i] = (p < i) ? u8(p) : ((p == 0xFFFFFFFFu) ? u8(255u) : u8(254u));
    }
    __syncwarp();

    u64 s_start = (r_chunks == 1u) ? u64(blockIdx.y) : (u64(blockIdx.y) / u64(r_chunks));
    u64 s_step = (r_chunks == 1u) ? u64(gridDim.y) : u64(seqs);
    for (u64 s64 = s_start; s64 < u64(seqs); s64 += s_step) {
        u32 s = u32(s64);
        bool last_s = (s64 + s_step >= u64(seqs));
        if (tid == 0u) tc_build_seq(sm, s, seqs, lim, hist, commit_only, r_lo, r_hi);
        __syncwarp();

        u64 active = sm.active, zero_mask = sm.zero_mask;
        u32 last_r = sm.last_r, needs_st = sm.needs_state;

        if (use_vec4) {
            u64 st_base = s64 * 3ull * u64(width) + c4;
            if (commit_only != 0u) {
                if (last_r == 0xFFFFFFFFu) {
                    if (last_s) TESSERA_PDL_GO();
                    continue;
                }
                float4 st[3] = {tc_z4(), tc_z4(), tc_z4()};
                if (needs_st != 0u && on4) {
                    st[0] = tc_ldf4(state + st_base);
                    st[1] = tc_ldf4(state + st_base + u64(width));
                    st[2] = tc_ldf4(state + st_base + 2ull * u64(width));
                }
                float4 k0 = on4 ? tc_src4(sm.lag[last_r][1], x, x_bf, width, c4, st) : tc_z4();
                float4 k1 = on4 ? tc_src4(sm.lag[last_r][2], x, x_bf, width, c4, st) : tc_z4();
                float4 k2 = on4 ? tc_ld4(x, u64(last_r) * u64(width) + c4, x_bf) : tc_z4();
                if (last_s) TESSERA_PDL_GO();
                if (on4) {
                    tc_stf4(keep + st_base, k0);
                    tc_stf4(keep + st_base + u64(width), k1);
                    tc_stf4(keep + st_base + 2ull * u64(width), k2);
                }
                continue;
            }

            u64 wm = (active | zero_mask) & chunk_mask;
            bool do_store = (store != 0u) && (last_r >= r_lo) && (last_r < r_hi);
            if (wm == 0ull) {
                if (last_s) TESSERA_PDL_GO();
                continue;
            }
            float4 st[3] = {tc_z4(), tc_z4(), tc_z4()};
            if (needs_st != 0u && on4) {
                st[0] = tc_ldf4(state + st_base);
                st[1] = tc_ldf4(state + st_base + u64(width));
                st[2] = tc_ldf4(state + st_base + 2ull * u64(width));
            }
            u32 prev_r = 0xFFFFFFFFu;
            float4 ph1 = tc_z4(), ph2 = tc_z4(), px = tc_z4();
            while (wm != 0ull) {
                u32 r = u32(__ffsll(static_cast<long long>(wm)) - 1);
                wm &= wm - 1ull;
                bool last_op = last_s && !do_store && (wm == 0ull);
                if (((active >> r) & 1ull) == 0ull) {
                    if (last_op) TESSERA_PDL_GO();
                    if (on4) tc_st4(out, u64(r) * u64(width) + c4, tc_z4(), o_bf);
                    continue;
                }
                float4 h0 = tc_z4(), h1 = tc_z4(), h2 = tc_z4(), cur = tc_z4(), sum = tc_z4();
                if (on4) {
                    u32 p = u32(sm.parents[r]);
                    if (p < r && p == prev_r) {
                        h0 = ph1;
                        h1 = ph2;
                        h2 = px;
                    } else {
                        h0 = tc_src4(sm.lag[r][0], x, x_bf, width, c4, st);
                        h1 = tc_src4(sm.lag[r][1], x, x_bf, width, c4, st);
                        h2 = tc_src4(sm.lag[r][2], x, x_bf, width, c4, st);
                    }
                    cur = tc_ld4(x, u64(r) * u64(width) + c4, x_bf);
                    sum = tc_eval4(h0, h1, h2, cur, wt4, fast_math);
                    ph1 = h1;
                    ph2 = h2;
                    px = cur;
                    prev_r = r;
                }
                if (last_op) TESSERA_PDL_GO();
                if (on4) tc_st4(out, u64(r) * u64(width) + c4, sum, o_bf);
            }
            if (do_store) {
                if (last_s) TESSERA_PDL_GO();
                if (on4) {
                    tc_stf4(keep + st_base, ph1);
                    tc_stf4(keep + st_base + u64(width), ph2);
                    tc_stf4(keep + st_base + 2ull * u64(width), px);
                }
            }
            continue;
        }

        // Scalar fallback for arbitrary widths, taps != 4, or unaligned pointers.
        u32 n_sub = (vec4_flag != 0u) ? 4u : 1u;
        u64 c_base = (vec4_flag != 0u) ? c4 : c1;
        if (commit_only != 0u) {
            if (last_r == 0xFFFFFFFFu) {
                if (last_s) TESSERA_PDL_GO();
                continue;
            }
            if (last_s) TESSERA_PDL_GO();
            for (u32 sub = 0u; sub < n_sub; sub++) {
                u64 c = c_base + sub;
                if (c >= u64(width)) continue;
                u64 st_base = s64 * u64(hist) * u64(width) + c;
                for (u32 k = 0u; k + 1u < hist; k++) {
                    sm.hist[k][tid] =
                        tc_src1(sm.lag[last_r][k + 1u], x, x_bf, state, st_base, width, c);
                }
                sm.hist[hist - 1u][tid] = tc_ld(x, u64(last_r) * u64(width) + c, x_bf);
                for (u32 k = 0u; k < hist; k++) {
                    keep[st_base + u64(k) * u64(width)] = sm.hist[k][tid];
                }
            }
            continue;
        }

        u64 wm_all = (active | zero_mask) & chunk_mask;
        bool do_store = (store != 0u) && (last_r >= r_lo) && (last_r < r_hi);
        if (wm_all == 0ull) {
            if (last_s) TESSERA_PDL_GO();
            continue;
        }
        for (u32 sub = 0u; sub < n_sub; sub++) {
            u64 c = c_base + sub;
            bool on = c < u64(width);
            bool last_sub = (sub + 1u == n_sub);
            u64 st_base = s64 * u64(hist) * u64(width) + c;
            if (vec4_flag != 0u && on) {
                u64 wb = c * u64(taps);
                for (u32 j = 0u; j <= hist; j++) sm.w_sc[j][tid] = tc_ld(w, wb + j, w_bf);
            }
            u64 wm = wm_all;
            while (wm != 0ull) {
                u32 r = u32(__ffsll(static_cast<long long>(wm)) - 1);
                wm &= wm - 1ull;
                bool last_op = last_s && last_sub && !do_store && (wm == 0ull);
                if (((active >> r) & 1ull) == 0ull) {
                    if (last_op) TESSERA_PDL_GO();
                    if (on) tc_st(out, u64(r) * u64(width) + c, 0.0f, o_bf);
                    continue;
                }
                float sum = 0.0f;
                if (on) {
                    float cur = tc_ld(x, u64(r) * u64(width) + c, x_bf);
                    float wh = sm.w_sc[hist][tid];
                    sum = fast_math ? (cur * wh) : __fmul_rn(cur, wh);
                    for (u32 j = 0u; j < hist; j++) {
                        float hv = tc_src1(sm.lag[r][j], x, x_bf, state, st_base, width, c);
                        float wj = sm.w_sc[j][tid];
                        sum = fast_math ? fmaf(hv, wj, sum)
                                        : __fadd_rn(sum, __fmul_rn(hv, wj));
                    }
                }
                if (last_op) TESSERA_PDL_GO();
                if (on) tc_st(out, u64(r) * u64(width) + c, sum, o_bf);
            }
            if (do_store) {
                if (last_s && last_sub) TESSERA_PDL_GO();
                if (on) {
                    for (u32 k = 0u; k + 1u < hist; k++) {
                        sm.hist[k][tid] =
                            tc_src1(sm.lag[last_r][k + 1u], x, x_bf, state, st_base, width, c);
                    }
                    sm.hist[hist - 1u][tid] = tc_ld(x, u64(last_r) * u64(width) + c, x_bf);
                    for (u32 k = 0u; k < hist; k++) {
                        keep[st_base + u64(k) * u64(width)] = sm.hist[k][tid];
                    }
                }
            }
        }
    }
}

#endif
