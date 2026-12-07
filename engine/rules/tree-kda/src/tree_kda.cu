// Zero-spill COW shared-memory CUDA tree-topology KDA/GDN kernel.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

constexpr u32 TKDA_THREADS = 32u;
constexpr u32 TKDA_MIN_BLOCKS = 4u;
constexpr u32 TKDA_MAX_NODES = 32u;
constexpr u32 TKDA_MAX_SLOTS = 5u;
constexpr u32 TKDA_NONE = 255u;

namespace {

TESSERA_FN float tkda_bf162f(u16 bits) { return __uint_as_float(u32(bits) << 16u); }

TESSERA_FN u16 tkda_f2bf16(float v) {
    u32 u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return u16((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return u16(u >> 16u);
}

TESSERA_FN float tkda_ld(const void* p, u64 idx, u32 bf16) {
    return bf16 ? tkda_bf162f(static_cast<const u16*>(p)[idx]) : static_cast<const float*>(p)[idx];
}

TESSERA_FN void tkda_st(void* p, u64 idx, float v, u32 bf16) {
    if (bf16) static_cast<u16*>(p)[idx] = tkda_f2bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

TESSERA_FN float tkda_sum4(float v, u32 lane0) {
    return (__shfl_sync(0xFFFFFFFFu, v, lane0) + __shfl_sync(0xFFFFFFFFu, v, lane0 + 8u)) +
        __shfl_sync(0xFFFFFFFFu, v, lane0 + 16u) + __shfl_sync(0xFFFFFFFFu, v, lane0 + 24u);
}

TESSERA_FN void tkda_zero(float col[32]) {
    #pragma unroll
    for (u32 i = 0u; i < 32u; i++) col[i] = 0.0f;
}

template <bool FULL_K, bool FAST>
TESSERA_FN float tkda_step(
    float col[32], const float* sg, const float* sk, const float* sq,
    float v_val, float rate_val, u32 k_len, u32 kh_q, u32 v_sub) {
    if constexpr (FAST) {
        float seen = 0.0f, out_q = 0.0f;
        #pragma unroll
        for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
            float cv = col[i] * sg[i];
            col[i] = cv;
            seen = fmaf(cv, sk[i], seen);
        }
        float delta = (v_val - tkda_sum4(seen, v_sub)) * rate_val;
        #pragma unroll
        for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
            float cv = fmaf(sk[i], delta, col[i]);
            col[i] = cv;
            out_q = fmaf(cv, sq[i], out_q);
        }
        return tkda_sum4(out_q, v_sub);
    } else {
        #pragma unroll
        for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
            col[i] = __fmul_rn(col[i], sg[i]);
        }
        // Chain quarters in exact key order.
        float acc = 0.0f;
        #pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            if (kh_q == q) {
                #pragma unroll
                for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
                    acc = __fadd_rn(acc, __fmul_rn(col[i], sk[i]));
                }
            }
            acc = __shfl_sync(0xFFFFFFFFu, acc, q * 8u + v_sub);
        }
        float delta = __fmul_rn(__fsub_rn(v_val, acc), rate_val);
        #pragma unroll
        for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
            col[i] = __fadd_rn(col[i], __fmul_rn(sk[i], delta));
        }
        float out = 0.0f;
        #pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            if (kh_q == q) {
                #pragma unroll
                for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
                    out = __fadd_rn(out, __fmul_rn(col[i], sq[i]));
                }
            }
            out = __shfl_sync(0xFFFFFFFFu, out, q * 8u + v_sub);
        }
        return out;
    }
}

TESSERA_FN float tkda_run(
    float col[32], const float* sg, const float* sk, const float* sq,
    float v_val, float rate_val, u32 key_width, u32 k_len, u32 kh_q, u32 v_sub, u32 fast) {
    if (key_width == 128u) {
        return fast ? tkda_step<true, true>(col, sg, sk, sq, v_val, rate_val, k_len, kh_q, v_sub)
                    : tkda_step<true, false>(col, sg, sk, sq, v_val, rate_val, k_len, kh_q, v_sub);
    }
    return fast ? tkda_step<false, true>(col, sg, sk, sq, v_val, rate_val, k_len, kh_q, v_sub)
                : tkda_step<false, false>(col, sg, sk, sq, v_val, rate_val, k_len, kh_q, v_sub);
}

}  // namespace

extern "C" __global__ __launch_bounds__(TKDA_THREADS, TKDA_MIN_BLOCKS) void tessera_tree_kda_rows(
    const void* q, const void* k, const void* v, const void* decay, const void* rate,
    const u32* slots, const u32* positions, const u32* parents,
    const float* state, void* out, float* keep, float scale,
    u32 seqs, u32 rows, u32 max_rows, u32 heads, u32 kv_heads, u32 key_width, u32 width,
    u32 decay_stride, u32 decay_step, u32 store_flags) {
    u32 sh = blockIdx.x;
    if (u64(sh) >= u64(seqs) * u64(heads)) return;
    u32 s = sh / heads, h = sh % heads, kh = h / (heads / kv_heads);
    u32 tid = threadIdx.x, kh_q = tid >> 3u, v_sub = tid & 7u;
    u32 k_q_w = (key_width + 3u) >> 2u, k_off = kh_q * k_q_w;
    u32 k_end = (k_off + k_q_w < key_width) ? (k_off + k_q_w) : key_width;
    u32 k_len = (k_end > k_off) ? (k_end - k_off) : 0u;
    u32 store = store_flags & 1u, fast_math = (store_flags >> 1u) & 1u, mask = store_flags >> 8u;
    u32 q_bf = (mask >> 0u) & 1u, k_bf = (mask >> 1u) & 1u, v_bf = (mask >> 2u) & 1u;
    u32 d_bf = (mask >> 3u) & 1u, r_bf = (mask >> 4u) & 1u, o_bf = (mask >> 5u) & 1u;
    u32 lim = (rows < max_rows) ? rows : max_rows;
    if (lim > TKDA_MAX_NODES) lim = TKDA_MAX_NODES;

    // Bank-conflict-free 1-warp COW state pool (22.0 KB total SMEM).
    __shared__ float s_cow[TKDA_MAX_SLOTS][32][TKDA_THREADS];
    __shared__ float s_q[4][40], s_k[4][40], s_g[4][40];
    __shared__ u8 s_rem[TKDA_MAX_NODES], s_slot[TKDA_MAX_NODES], s_anc[TKDA_MAX_NODES];
    __shared__ u32 s_cmd[5];

    for (u64 v_begin = u64(blockIdx.y) * 8u; v_begin < u64(width);
         v_begin += u64(gridDim.y) * 8u) {
        u64 v_end = (v_begin + 8u < u64(width)) ? (v_begin + 8u) : u64(width);
        u64 j0 = v_begin + u64(v_sub);
        if (tid < TKDA_MAX_NODES) { s_rem[tid] = 0u; s_slot[tid] = TKDA_NONE; }
        prim::block_sync();
        if (tid == 0u) {
            u32 active = 0u;
            for (u32 r = 0u; r < lim; r++) {
                if (slots[r] != s) continue;
                u32 p = parents[r];
                if (p == 0xFFFFFFFFu) {
                    active |= (1u << r);
                } else if (p < r && ((active >> p) & 1u) != 0u) {
                    active |= (1u << r);
                    s_rem[p]++;
                }
            }
            s_cmd[4] = active;
        }
        prim::block_sync();
        u32 active = s_cmd[4];

        float col[32];
        tkda_zero(col);
        u64 base = u64(sh) * u64(key_width) * u64(width) + j0;
        u32 free_mask = (1u << TKDA_MAX_SLOTS) - 1u, prev_node = 0xFFFFFFFFu, loaded = 0u;

        for (u32 r = 0u; r < lim; r++) {
            u32 r_slot = slots[r];
            if (r_slot != s) {
                if (s == 0u && r_slot >= seqs && kh_q == 0u && j0 < v_end) {
                    tkda_st(out, (u64(r) * u64(heads) + h) * u64(width) + u64(j0), 0.0f, o_bf);
                }
                continue;
            }
            if (((active >> r) & 1u) == 0u) {
                if (kh_q == 0u && j0 < v_end) {
                    tkda_st(out, (u64(r) * u64(heads) + h) * u64(width) + u64(j0), 0.0f, o_bf);
                }
                continue;
            }
            if (tid == 0u) {
                u32 p = parents[r], save_sl = TKDA_NONE, load_mode = 0u, load_sl = TKDA_NONE;
                u32 n_anc = 0u;
                bool has_p = (p < r);
                auto alloc_slot = [&](u32 node) -> u32 {
                    if (free_mask == 0u) return TKDA_NONE;
                    u32 sl = u32(__ffs(int(free_mask)) - 1);
                    free_mask &= ~(1u << sl);
                    s_slot[node] = u8(sl);
                    return sl;
                };
                if (!has_p) {
                    if (prev_node != 0xFFFFFFFFu && s_rem[prev_node] > 0u &&
                        s_slot[prev_node] == TKDA_NONE) {
                        save_sl = alloc_slot(prev_node);
                    }
                    load_mode = (positions[r] == 0u) ? 1u : 2u;
                } else if (p == prev_node) {
                    if (s_rem[p] > 1u && s_slot[p] == TKDA_NONE) save_sl = alloc_slot(p);
                    s_rem[p]--;
                    load_mode = 0u;
                } else {
                    if (prev_node != 0xFFFFFFFFu && s_rem[prev_node] > 0u &&
                        s_slot[prev_node] == TKDA_NONE) {
                        save_sl = alloc_slot(prev_node);
                    }
                    load_sl = u32(s_slot[p]);
                    s_rem[p]--;
                    if (load_sl < TKDA_MAX_SLOTS) {
                        load_mode = 3u;
                        if (s_rem[p] == 0u) {
                            free_mask |= (1u << load_sl);
                            s_slot[p] = TKDA_NONE;
                        }
                    } else {
                        // Reconstruct evicted parent from nearest cached ancestor or root.
                        u32 cur = p;
                        while (n_anc < TKDA_MAX_NODES) {
                            u32 cs = u32(s_slot[cur]);
                            if (cs < TKDA_MAX_SLOTS) {
                                load_mode = 3u;
                                load_sl = cs;
                                break;
                            }
                            s_anc[n_anc++] = u8(cur);
                            u32 gp = parents[cur];
                            if (gp < cur) {
                                cur = gp;
                            } else {
                                load_mode = (positions[cur] == 0u) ? 1u : 2u;
                                break;
                            }
                        }
                    }
                }
                s_cmd[0] = save_sl; s_cmd[1] = load_mode; s_cmd[2] = load_sl; s_cmd[3] = n_anc;
                prev_node = r;
            }
            prim::block_sync();

            u32 save_sl = s_cmd[0], load_mode = s_cmd[1], load_sl = s_cmd[2], n_anc = s_cmd[3];
            if (save_sl < TKDA_MAX_SLOTS) {
                #pragma unroll
                for (u32 i = 0u; i < 32u; i++) s_cow[save_sl][i][tid] = col[i];
            }
            if (load_mode == 1u) {
                tkda_zero(col);
            } else if (load_mode == 2u) {
                #pragma unroll
                for (u32 i = 0u; i < 32u; i++) {
                    col[i] = (i < k_len && j0 < v_end)
                        ? __ldcs(state + base + u64(k_off + i) * u64(width))
                        : 0.0f;
                }
            } else if (load_mode == 3u && load_sl < TKDA_MAX_SLOTS) {
                #pragma unroll
                for (u32 i = 0u; i < 32u; i++) col[i] = s_cow[load_sl][i][tid];
            }
            loaded = 1u;

            auto load_row = [&](u32 row_idx, float& v_out, float& rate_out) {
                u64 row_h = u64(row_idx) * u64(heads) + h, o_base = row_h * u64(width);
                u64 qk_base = (u64(row_idx) * u64(kv_heads) + kh) * u64(key_width);
                u64 d_base = row_h * u64(decay_stride);
                #pragma unroll
                for (u32 i = v_sub; i < 32u; i += 8u) if (i < k_len) {
                    u32 idx = k_off + i;
                    float q_val = tkda_ld(q, qk_base + idx, q_bf);
                    s_q[kh_q][i] = fast_math ? (q_val * scale) : __fmul_rn(q_val, scale);
                    s_k[kh_q][i] = tkda_ld(k, qk_base + idx, k_bf);
                    float d_val = tkda_ld(decay, d_base + u64(idx) * u64(decay_step), d_bf);
                    s_g[kh_q][i] = fast_math ? __expf(d_val) : expf(d_val);
                }
                rate_out = tkda_ld(rate, row_h, r_bf);
                v_out = (j0 < v_end) ? tkda_ld(v, o_base + j0, v_bf) : 0.0f;
                prim::block_sync();
            };

            for (u32 step = n_anc; step > 0u; step--) {
                float av, arate;
                load_row(u32(s_anc[step - 1u]), av, arate);
                tkda_run(col, s_g[kh_q], s_k[kh_q], s_q[kh_q], av, arate, key_width, k_len, kh_q,
                         v_sub, fast_math);
                prim::block_sync();
            }

            float v_val, rate_val;
            load_row(r, v_val, rate_val);
            float out_v = tkda_run(col, s_g[kh_q], s_k[kh_q], s_q[kh_q], v_val, rate_val,
                                   key_width, k_len, kh_q, v_sub, fast_math);
            if (kh_q == 0u && j0 < v_end) {
                tkda_st(out, (u64(r) * u64(heads) + h) * u64(width) + j0, out_v, o_bf);
            }
            prim::block_sync();
        }

        if (store != 0u && loaded != 0u) {
            #pragma unroll
            for (u32 i = 0u; i < 32u; i++) if (i < k_len && j0 < v_end) {
                __stcs(keep + base + u64(k_off + i) * u64(width), col[i]);
            }
        }
        prim::block_sync();
    }
}

#endif
