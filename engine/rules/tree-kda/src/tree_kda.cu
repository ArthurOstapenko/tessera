// Zero-spill Split-PDL COW CUDA tree-topology KDA/GDN kernel.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

constexpr u32 TKDA_MAX_NODES = 64u;
constexpr u32 TKDA_NONE = 7u;
constexpr u32 TKDA_ZERO = 6u;
constexpr u32 TKDA_STOP_NONE = 127u;

#ifndef TKDA_V_TILE
#define TKDA_V_TILE 8u
#endif
#ifndef TKDA_MAX_SLOTS
#define TKDA_MAX_SLOTS 5u
#endif
#ifndef TKDA_MIN_BLOCKS
#define TKDA_MIN_BLOCKS 4u
#endif
#ifndef TKDA_K_SLOTS
#define TKDA_K_SLOTS 32u
#endif
#ifndef TKDA_COMMIT_ONLY
#define TKDA_COMMIT_ONLY 0u
#endif
#ifndef TKDA_FAST
#define TKDA_FAST 1u
#endif
#ifndef TKDA_VEC_DECAY
#define TKDA_VEC_DECAY 1u
#endif

constexpr u32 TKDA_THREADS = 4u * TKDA_V_TILE;
constexpr u32 TKDA_RED_ROWS = (TKDA_V_TILE == 16u) ? 2u : 4u;
constexpr u32 TKDA_K_G4 = TKDA_K_SLOTS >> 2u;

namespace {

#if TKDA_COMMIT_ONLY
struct alignas(16) TkdaSmem {
    float k[4][TKDA_K_SLOTS];
#if TKDA_VEC_DECAY
    float g[4][TKDA_K_SLOTS];
#endif
    float red0[TKDA_RED_ROWS][TKDA_V_TILE];
    float red1[TKDA_RED_ROWS][TKDA_V_TILE];
    u32 n_path;
    u32 root_zero;
    u32 s_slots[TKDA_MAX_NODES];
    u32 s_positions[TKDA_MAX_NODES];
    u8 s_parents[TKDA_MAX_NODES];
    u8 path[TKDA_MAX_NODES];
};
#else
struct alignas(16) TkdaSmem {
    union {
        float cow[TKDA_MAX_SLOTS][TKDA_K_SLOTS][TKDA_THREADS];
        struct {
            u32 slots[TKDA_MAX_NODES];
            u32 positions[TKDA_MAX_NODES];
            u8 rem[TKDA_MAX_NODES];
            u8 slot[TKDA_MAX_NODES];
        } init;
    } buf;
    float q[4][TKDA_K_SLOTS];
    float k[4][TKDA_K_SLOTS];
#if TKDA_VEC_DECAY
    float g[4][TKDA_K_SLOTS];
#endif
    float red0[TKDA_RED_ROWS][TKDA_V_TILE];
    float red1[TKDA_RED_ROWS][TKDA_V_TILE];
    u64 active;
    u64 work_mask;
    u32 n_anc;
    u32 pad0;
    u16 plan[TKDA_MAX_NODES];
    u8 anc[TKDA_MAX_NODES];
    u8 s_parents[TKDA_MAX_NODES];
};
#endif

TESSERA_FN float tkda_ld(const void* p, u64 idx, u32 bf16) {
    return bf16 ? prim::from_bf16(static_cast<const u16*>(p)[idx])
                : static_cast<const float*>(p)[idx];
}

TESSERA_FN void tkda_st(void* p, u64 idx, float v, u32 bf16) {
    if (bf16) static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

template <bool ONLY_Q0 = false>
TESSERA_FN float tkda_sum4(float v, u32 kh_q, u32 v_sub, float red[TKDA_RED_ROWS][TKDA_V_TILE]) {
    if constexpr (TKDA_V_TILE == 8u) {
        (void)kh_q;
        (void)red;
        return (__shfl_sync(0xFFFFFFFFu, v, v_sub) + __shfl_sync(0xFFFFFFFFu, v, v_sub + 8u)) +
            (__shfl_sync(0xFFFFFFFFu, v, v_sub + 16u) + __shfl_sync(0xFFFFFFFFu, v, v_sub + 24u));
    } else if constexpr (TKDA_V_TILE == 16u) {
        float pair = __shfl_sync(0xFFFFFFFFu, v, v_sub) + __shfl_sync(0xFFFFFFFFu, v, v_sub + 16u);
        u32 w = kh_q >> 1u;
        if constexpr (ONLY_Q0) {
            if (kh_q == 2u) red[0][v_sub] = pair;
            prim::block_sync();
            return (kh_q == 0u) ? (pair + red[0][v_sub]) : 0.0f;
        } else {
            if ((kh_q & 1u) == 0u) red[w][v_sub] = pair;
            prim::block_sync();
            return red[0][v_sub] + red[1][v_sub];
        }
    } else {
        red[kh_q][v_sub] = v;
        prim::block_sync();
        if constexpr (ONLY_Q0) {
            return (kh_q == 0u)
                ? ((red[0][v_sub] + red[1][v_sub]) + (red[2][v_sub] + red[3][v_sub]))
                : 0.0f;
        } else {
            return (red[0][v_sub] + red[1][v_sub]) + (red[2][v_sub] + red[3][v_sub]);
        }
    }
}

TESSERA_FN void tkda_zero(float col[TKDA_K_SLOTS]) {
#pragma unroll
    for (u32 i = 0u; i < TKDA_K_SLOTS; i++) col[i] = 0.0f;
}

TESSERA_FN void tkda_ld_state(float col[TKDA_K_SLOTS], const float* state, u64 base, u32 k_off,
                              u32 k_len, u32 width, bool in_v) {
    if (!in_v) {
        tkda_zero(col);
        return;
    }
    const float* sp = state + base + u64(k_off) * u64(width);
#pragma unroll
    for (u32 i = 0u; i < TKDA_K_SLOTS; i++) {
        col[i] = (i < k_len) ? sp[u64(i) * u64(width)] : 0.0f;
    }
}

TESSERA_FN void tkda_st_keep(const float col[TKDA_K_SLOTS], float* keep, u64 base, u32 k_off,
                             u32 k_len, u32 width, bool in_v) {
    if (!in_v) return;
    float* kp = keep + base + u64(k_off) * u64(width);
#pragma unroll
    for (u32 i = 0u; i < TKDA_K_SLOTS; i++) {
        if (i < k_len) kp[u64(i) * u64(width)] = col[i];
    }
}

#if !TKDA_FAST
template <bool FULL_K>
TESSERA_FN float tkda_exact_dot(
    const float col[TKDA_K_SLOTS], const float* vec, u32 k_len, u32 kh_q, u32 v_sub,
    float red[TKDA_RED_ROWS][TKDA_V_TILE]) {
    if constexpr (TKDA_V_TILE == 8u) {
        (void)red;
        float acc = 0.0f;
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            if (kh_q == q) {
#pragma unroll
                for (u32 i = 0u; i < TKDA_K_SLOTS; i++) if (FULL_K || i < k_len) {
                    acc = __fadd_rn(acc, __fmul_rn(col[i], vec[i]));
                }
            }
            acc = __shfl_sync(0xFFFFFFFFu, acc, q * 8u + v_sub);
        }
        return acc;
    } else {
        float acc = 0.0f;
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            if (kh_q == q) {
                acc = (q == 0u) ? 0.0f : red[(q - 1u) & 1u][v_sub];
#pragma unroll
                for (u32 i = 0u; i < TKDA_K_SLOTS; i++) if (FULL_K || i < k_len) {
                    acc = __fadd_rn(acc, __fmul_rn(col[i], vec[i]));
                }
                red[q & 1u][v_sub] = acc;
            }
            prim::block_sync();
        }
        return red[1][v_sub];
    }
}
#endif

template <bool FULL_K, bool NEED_OUT>
TESSERA_FN float tkda_step(
    float col[TKDA_K_SLOTS], const float* sg, const float* sk, const float* sq,
    float g_sc, float v_val, float rate_val, u32 k_len, u32 kh_q, u32 v_sub,
    float red_a[TKDA_RED_ROWS][TKDA_V_TILE], float red_b[TKDA_RED_ROWS][TKDA_V_TILE]) {
#if TKDA_FAST
    float seen = 0.0f;
    if constexpr (FULL_K) {
        const float4* sk4 = reinterpret_cast<const float4*>(sk);
        const float4* sg4 = reinterpret_cast<const float4*>(sg);
#pragma unroll
        for (u32 g4 = 0u; g4 < TKDA_K_G4; g4++) {
            u32 i = g4 << 2u;
            float4 kv = sk4[g4];
            float4 gv = TKDA_VEC_DECAY ? sg4[g4] : make_float4(g_sc, g_sc, g_sc, g_sc);
            float c0 = col[i + 0u] * gv.x;
            float c1 = col[i + 1u] * gv.y;
            float c2 = col[i + 2u] * gv.z;
            float c3 = col[i + 3u] * gv.w;
            col[i + 0u] = c0;
            col[i + 1u] = c1;
            col[i + 2u] = c2;
            col[i + 3u] = c3;
            seen = fmaf(c0, kv.x, seen);
            seen = fmaf(c1, kv.y, seen);
            seen = fmaf(c2, kv.z, seen);
            seen = fmaf(c3, kv.w, seen);
        }
    } else {
#pragma unroll
        for (u32 i = 0u; i < TKDA_K_SLOTS; i++) if (i < k_len) {
            float cv = col[i] * (TKDA_VEC_DECAY ? sg[i] : g_sc);
            col[i] = cv;
            seen = fmaf(cv, sk[i], seen);
        }
    }
    float delta = (v_val - tkda_sum4(seen, kh_q, v_sub, red_a)) * rate_val;
    float out_q = 0.0f;
    if constexpr (FULL_K) {
        const float4* sk4 = reinterpret_cast<const float4*>(sk);
        const float4* sq4 = reinterpret_cast<const float4*>(sq);
#pragma unroll
        for (u32 g4 = 0u; g4 < TKDA_K_G4; g4++) {
            u32 i = g4 << 2u;
            float4 kv = sk4[g4];
            float c0 = fmaf(kv.x, delta, col[i + 0u]);
            float c1 = fmaf(kv.y, delta, col[i + 1u]);
            float c2 = fmaf(kv.z, delta, col[i + 2u]);
            float c3 = fmaf(kv.w, delta, col[i + 3u]);
            col[i + 0u] = c0;
            col[i + 1u] = c1;
            col[i + 2u] = c2;
            col[i + 3u] = c3;
            if constexpr (NEED_OUT) {
                float4 qv = sq4[g4];
                out_q = fmaf(c0, qv.x, out_q);
                out_q = fmaf(c1, qv.y, out_q);
                out_q = fmaf(c2, qv.z, out_q);
                out_q = fmaf(c3, qv.w, out_q);
            }
        }
    } else {
#pragma unroll
        for (u32 i = 0u; i < TKDA_K_SLOTS; i++) if (i < k_len) {
            float cv = fmaf(sk[i], delta, col[i]);
            col[i] = cv;
            if constexpr (NEED_OUT) out_q = fmaf(cv, sq[i], out_q);
        }
    }
    if constexpr (NEED_OUT) {
        return tkda_sum4<true>(out_q, kh_q, v_sub, red_b);
    }
    return 0.0f;
#else
#pragma unroll
    for (u32 i = 0u; i < TKDA_K_SLOTS; i++) if (FULL_K || i < k_len) {
        col[i] = __fmul_rn(col[i], TKDA_VEC_DECAY ? sg[i] : g_sc);
    }
    float acc = tkda_exact_dot<FULL_K>(col, sk, k_len, kh_q, v_sub, red_a);
    float delta = __fmul_rn(__fsub_rn(v_val, acc), rate_val);
#pragma unroll
    for (u32 i = 0u; i < TKDA_K_SLOTS; i++) if (FULL_K || i < k_len) {
        col[i] = __fadd_rn(col[i], __fmul_rn(sk[i], delta));
    }
    if constexpr (NEED_OUT) {
        return tkda_exact_dot<FULL_K>(col, sq, k_len, kh_q, v_sub, red_b);
    }
    return 0.0f;
#endif
}

template <bool NEED_OUT>
TESSERA_FN float tkda_run(
    float col[TKDA_K_SLOTS], const float* sg, const float* sk, const float* sq,
    float g_sc, float v_val, float rate_val, u32 key_width, u32 k_len, u32 kh_q, u32 v_sub,
    float red_a[TKDA_RED_ROWS][TKDA_V_TILE], float red_b[TKDA_RED_ROWS][TKDA_V_TILE]) {
    if (key_width == 4u * TKDA_K_SLOTS) {
        return tkda_step<true, NEED_OUT>(
            col, sg, sk, sq, g_sc, v_val, rate_val, k_len, kh_q, v_sub, red_a, red_b);
    }
    return tkda_step<false, NEED_OUT>(
        col, sg, sk, sq, g_sc, v_val, rate_val, k_len, kh_q, v_sub, red_a, red_b);
}

#if !TKDA_COMMIT_ONLY
TESSERA_FN void tkda_build_schedule(TkdaSmem& sm, u32 s, u32 seqs, u32 lim) {
    u64 active = 0ull, zero_mask = 0ull;
    for (u32 r = 0u; r < lim; r++) {
        u32 r_slot = sm.buf.init.slots[r];
        if (r_slot != s) {
            if (s == 0u && r_slot >= seqs) zero_mask |= (1ull << r);
            continue;
        }
        u32 p = u32(sm.s_parents[r]);
        if (p == 255u) {
            active |= (1ull << r);
        } else if (p < r && ((active >> p) & 1ull) != 0ull) {
            active |= (1ull << r);
            sm.buf.init.rem[p]++;
        } else {
            zero_mask |= (1ull << r);
        }
    }
    sm.active = active;
    sm.work_mask = active | zero_mask;
    u32 free_mask = (1u << TKDA_MAX_SLOTS) - 1u, prev_node = 0xFFFFFFFFu;
    auto alloc_slot = [&](u32 node) -> u32 {
        if (free_mask == 0u) return TKDA_NONE;
        u32 sl = u32(__ffs(int(free_mask)) - 1);
        free_mask &= ~(1u << sl);
        sm.buf.init.slot[node] = u8(sl);
        return sl;
    };
    u64 am = active;
    while (am != 0ull) {
        u32 r = u32(__ffsll(static_cast<long long>(am)) - 1);
        am &= am - 1ull;
        u32 p = u32(sm.s_parents[r]);
        u32 save_sl = TKDA_NONE, load_mode = 0u, load_sl = TKDA_NONE, stop = TKDA_STOP_NONE;
        if (p >= r) {
            if (prev_node != 0xFFFFFFFFu && sm.buf.init.rem[prev_node] > 0u &&
                sm.buf.init.slot[prev_node] == TKDA_NONE) {
                save_sl = alloc_slot(prev_node);
            }
            load_mode = (sm.buf.init.positions[r] == 0u) ? 1u : 2u;
        } else if (p == prev_node) {
            if (sm.buf.init.rem[p] > 1u && sm.buf.init.slot[p] == TKDA_NONE) {
                save_sl = alloc_slot(p);
            }
            sm.buf.init.rem[p]--;
            load_mode = 0u;
        } else {
            if (prev_node != 0xFFFFFFFFu && sm.buf.init.rem[prev_node] > 0u &&
                sm.buf.init.slot[prev_node] == TKDA_NONE) {
                save_sl = alloc_slot(prev_node);
            }
            load_sl = u32(sm.buf.init.slot[p]);
            sm.buf.init.rem[p]--;
            if (load_sl < TKDA_MAX_SLOTS) {
                load_mode = 3u;
                if (sm.buf.init.rem[p] == 0u) {
                    free_mask |= (1u << load_sl);
                    sm.buf.init.slot[p] = u8(TKDA_NONE);
                }
            } else {
                load_mode = 4u;
                u32 cur = p;
                while (cur < lim) {
                    u32 cs = u32(sm.buf.init.slot[cur]);
                    if (cs < TKDA_MAX_SLOTS) {
                        load_sl = cs;
                        stop = cur;
                        break;
                    }
                    u32 gp = u32(sm.s_parents[cur]);
                    if (gp < cur) {
                        cur = gp;
                    } else {
                        load_sl = (sm.buf.init.positions[cur] == 0u) ? TKDA_ZERO : TKDA_NONE;
                        stop = TKDA_STOP_NONE;
                        break;
                    }
                }
            }
        }
        sm.plan[r] = u16((save_sl & 7u) | ((load_mode & 7u) << 3u) | ((load_sl & 7u) << 6u) |
                         ((stop & 127u) << 9u));
        prev_node = r;
    }
}
#endif

template <bool WITH_Q>
TESSERA_FN void tkda_load_row(
    const void* q, const void* k, const void* v, const void* decay, const void* rate,
    float* sq, float* sk, float* sg, float scale, u32 row_idx, u32 h, u32 kh, u32 heads,
    u32 kv_heads, u32 key_width, u32 width, u32 decay_stride, u32 k_off, u32 k_len, u32 v_sub,
    u64 j0, bool in_v, u32 mask, float& g_sc, float& v_out, float& rate_out) {
    u64 row_h = u64(row_idx) * u64(heads) + h, o_base = row_h * u64(width);
    u64 qk_base = (u64(row_idx) * u64(kv_heads) + kh) * u64(key_width);
    u64 d_base = row_h * u64(decay_stride);
    u32 q_bf = (mask >> 0u) & 1u, k_bf = (mask >> 1u) & 1u, v_bf = (mask >> 2u) & 1u;
    u32 d_bf = (mask >> 3u) & 1u, r_bf = (mask >> 4u) & 1u;
    (void)q;
    (void)sq;
    (void)sg;
    (void)scale;
    (void)q_bf;
#if TKDA_VEC_DECAY
    g_sc = 1.0f;
#pragma unroll
    for (u32 i = v_sub; i < TKDA_K_SLOTS; i += TKDA_V_TILE) if (i < k_len) {
        u32 idx = k_off + i;
        if constexpr (WITH_Q) {
            float qv = tkda_ld(q, qk_base + idx, q_bf);
            sq[i] = TKDA_FAST ? (qv * scale) : __fmul_rn(qv, scale);
        }
        sk[i] = tkda_ld(k, qk_base + idx, k_bf);
        float dv = tkda_ld(decay, d_base + idx, d_bf);
        sg[i] = TKDA_FAST ? __expf(dv) : expf(dv);
    }
#else
    {
        float dv = tkda_ld(decay, d_base, d_bf);
        g_sc = TKDA_FAST ? __expf(dv) : expf(dv);
    }
#pragma unroll
    for (u32 i = v_sub; i < TKDA_K_SLOTS; i += TKDA_V_TILE) if (i < k_len) {
        u32 idx = k_off + i;
        if constexpr (WITH_Q) {
            float qv = tkda_ld(q, qk_base + idx, q_bf);
            sq[i] = TKDA_FAST ? (qv * scale) : __fmul_rn(qv, scale);
        }
        sk[i] = tkda_ld(k, qk_base + idx, k_bf);
    }
#endif
    rate_out = tkda_ld(rate, row_h, r_bf);
    v_out = in_v ? tkda_ld(v, o_base + j0, v_bf) : 0.0f;
}

}  // namespace

extern "C" __global__ __launch_bounds__(TKDA_THREADS, TKDA_MIN_BLOCKS) void tessera_tree_kda_rows(
    const void* q, const void* k, const void* v, const void* decay, const void* rate,
    const u32* slots, const u32* positions, const u32* parents,
    const float* state, void* out, float* keep, float scale,
    u32 seqs, u32 rows, u32 max_rows, u32 heads, u32 kv_heads, u32 key_width, u32 width,
    u32 decay_stride, u32 decay_step, u32 store_flags) {
    u32 sh = blockIdx.x;
    u32 lim = (rows < max_rows) ? rows : max_rows;
    if (lim > TKDA_MAX_NODES) lim = TKDA_MAX_NODES;
    if (u64(sh) >= u64(seqs) * u64(heads) || lim == 0u) {
        TESSERA_PDL_WAIT();
        TESSERA_PDL_GO();
        return;
    }
    u32 s = sh / heads, h = sh % heads, kh = h / (heads / kv_heads);
    u32 tid = threadIdx.x;
    u32 kh_q = tid / TKDA_V_TILE;
    u32 v_sub = tid - kh_q * TKDA_V_TILE;
    u32 k_q_w = (key_width + 3u) >> 2u, k_off = kh_q * k_q_w;
    u32 k_end = (k_off + k_q_w < key_width) ? (k_off + k_q_w) : key_width;
    u32 k_len = (k_end > k_off) ? (k_end - k_off) : 0u;
    u32 store = store_flags & 1u, mask = store_flags >> 8u;
    u32 o_bf = (mask >> 5u) & 1u;

    extern __shared__ u8 raw_smem[];
    TkdaSmem& sm = *reinterpret_cast<TkdaSmem*>(raw_smem);
#if TKDA_VEC_DECAY
    float* sg_mut = sm.g[kh_q];
#else
    float* sg_mut = nullptr;
#endif

#if !TKDA_COMMIT_ONLY
    for (u32 i = tid; i < lim; i += TKDA_THREADS) {
        sm.buf.init.rem[i] = 0u;
        sm.buf.init.slot[i] = u8(TKDA_NONE);
    }
#endif

    TESSERA_PDL_WAIT();

#if TKDA_COMMIT_ONLY
    (void)q;
    (void)out;
    (void)scale;
    (void)store;
    (void)o_bf;
    (void)decay_step;
    for (u32 i = tid; i < lim; i += TKDA_THREADS) {
        sm.s_slots[i] = slots[i];
        sm.s_positions[i] = positions[i];
        u32 p = parents[i];
        sm.s_parents[i] = (p < i) ? u8(p) : ((p == 0xFFFFFFFFu) ? u8(255u) : u8(254u));
    }
    prim::block_sync();
    if (tid == 0u) {
        u64 active = 0ull;
        u32 last_r = 0xFFFFFFFFu;
        for (u32 r = 0u; r < lim; r++) {
            if (sm.s_slots[r] != s) continue;
            u32 p = u32(sm.s_parents[r]);
            if (p == 255u || (p < r && ((active >> p) & 1ull) != 0ull)) {
                active |= (1ull << r);
                last_r = r;
            }
        }
        u32 n_path = 0u, root_zero = 0u;
        if (last_r != 0xFFFFFFFFu) {
            u32 cur = last_r;
            while (cur < lim && n_path < TKDA_MAX_NODES) {
                sm.path[n_path++] = u8(cur);
                u32 p = u32(sm.s_parents[cur]);
                if (p < cur) {
                    cur = p;
                } else {
                    root_zero = (sm.s_positions[cur] == 0u) ? 1u : 0u;
                    break;
                }
            }
        }
        sm.n_path = n_path;
        sm.root_zero = root_zero;
    }
    prim::block_sync();
    u32 n_path = sm.n_path;
    if (n_path == 0u) {
        TESSERA_PDL_GO();
        return;
    }
    u32 root_zero = sm.root_zero;

    for (u64 v_begin = u64(blockIdx.y) * u64(TKDA_V_TILE); v_begin < u64(width);
         v_begin += u64(gridDim.y) * u64(TKDA_V_TILE)) {
        bool last_tile = (v_begin + u64(gridDim.y) * u64(TKDA_V_TILE) >= u64(width));
        u64 v_end = (v_begin + u64(TKDA_V_TILE) < u64(width)) ? (v_begin + u64(TKDA_V_TILE))
                                                              : u64(width);
        u64 j0 = v_begin + u64(v_sub);
        bool in_v = j0 < v_end;
        u64 base = u64(sh) * u64(key_width) * u64(width) + j0;
        float col[TKDA_K_SLOTS];
        if (root_zero != 0u) tkda_zero(col);
        else tkda_ld_state(col, state, base, k_off, k_len, width, in_v);

        for (u32 step = n_path; step > 0u; step--) {
            float g_sc = 1.0f, rate_val = 0.0f, v_val = 0.0f;
            tkda_load_row<false>(
                nullptr, k, v, decay, rate, nullptr, sm.k[kh_q], sg_mut, 0.0f,
                u32(sm.path[step - 1u]), h, kh, heads, kv_heads, key_width, width, decay_stride,
                k_off, k_len, v_sub, j0, in_v, mask, g_sc, v_val, rate_val);
            __syncwarp();
            if ((step & 1u) != 0u) {
                tkda_run<false>(col, sg_mut, sm.k[kh_q], nullptr, g_sc, v_val, rate_val, key_width,
                                k_len, kh_q, v_sub, sm.red1, sm.red0);
            } else {
                tkda_run<false>(col, sg_mut, sm.k[kh_q], nullptr, g_sc, v_val, rate_val, key_width,
                                k_len, kh_q, v_sub, sm.red0, sm.red1);
            }
            __syncwarp();
        }
        if (last_tile) TESSERA_PDL_GO();
        tkda_st_keep(col, keep, base, k_off, k_len, width, in_v);
        if (!last_tile) prim::block_sync();
    }
#else
    (void)decay_step;
    for (u32 i = tid; i < lim; i += TKDA_THREADS) {
        sm.buf.init.slots[i] = slots[i];
        sm.buf.init.positions[i] = positions[i];
        u32 p = parents[i];
        sm.s_parents[i] = (p < i) ? u8(p) : ((p == 0xFFFFFFFFu) ? u8(255u) : u8(254u));
    }
    prim::block_sync();
    if (tid == 0u) tkda_build_schedule(sm, s, seqs, lim);
    prim::block_sync();
    u64 active = sm.active, work_mask = sm.work_mask;
    if (work_mask == 0ull) {
        TESSERA_PDL_GO();
        return;
    }

    for (u64 v_begin = u64(blockIdx.y) * u64(TKDA_V_TILE); v_begin < u64(width);
         v_begin += u64(gridDim.y) * u64(TKDA_V_TILE)) {
        bool last_tile = (v_begin + u64(gridDim.y) * u64(TKDA_V_TILE) >= u64(width));
        u64 v_end = (v_begin + u64(TKDA_V_TILE) < u64(width)) ? (v_begin + u64(TKDA_V_TILE))
                                                              : u64(width);
        u64 j0 = v_begin + u64(v_sub);
        bool in_v = j0 < v_end;
        float col[TKDA_K_SLOTS];
        u64 base = u64(sh) * u64(key_width) * u64(width) + j0;
        u32 loaded = 0u;

        const float* sg = sg_mut;

        u64 wm = work_mask;
        while (wm != 0ull) {
            u32 r = u32(__ffsll(static_cast<long long>(wm)) - 1);
            wm &= wm - 1ull;
            bool last_op = last_tile && (store == 0u) && (wm == 0ull);
            if (((active >> r) & 1ull) == 0ull) {
                if (last_op) TESSERA_PDL_GO();
                if (kh_q == 0u && in_v) {
                    tkda_st(out, (u64(r) * u64(heads) + h) * u64(width) + j0, 0.0f, o_bf);
                }
                continue;
            }

            u32 pl = u32(sm.plan[r]);
            u32 save_sl = pl & 7u, load_mode = (pl >> 3u) & 7u, load_sl = (pl >> 6u) & 7u;
            loaded = 1u;
            float g_sc = 1.0f, v_val = 0.0f, rate_val = 0.0f;
            if (load_mode != 4u) {
                tkda_load_row<true>(
                    q, k, v, decay, rate, sm.q[kh_q], sm.k[kh_q], sg_mut, scale, r, h, kh, heads,
                    kv_heads, key_width, width, decay_stride, k_off, k_len, v_sub, j0, in_v, mask,
                    g_sc, v_val, rate_val);
                if (save_sl < TKDA_MAX_SLOTS) {
#pragma unroll
                    for (u32 i = 0u; i < TKDA_K_SLOTS; i++) sm.buf.cow[save_sl][i][tid] = col[i];
                }
                if (load_mode == 1u) {
                    tkda_zero(col);
                } else if (load_mode == 2u) {
                    tkda_ld_state(col, state, base, k_off, k_len, width, in_v);
                } else if (load_mode == 3u && load_sl < TKDA_MAX_SLOTS) {
#pragma unroll
                    for (u32 i = 0u; i < TKDA_K_SLOTS; i++) col[i] = sm.buf.cow[load_sl][i][tid];
                }
                __syncwarp();
            } else {
                if (tid == 0u) {
                    u32 n_anc = 0u, cur = u32(sm.s_parents[r]), stop = (pl >> 9u) & 127u;
                    while (cur != stop && cur < r && n_anc < TKDA_MAX_NODES) {
                        sm.anc[n_anc++] = u8(cur);
                        cur = u32(sm.s_parents[cur]);
                    }
                    sm.n_anc = n_anc;
                }
                if (save_sl < TKDA_MAX_SLOTS) {
#pragma unroll
                    for (u32 i = 0u; i < TKDA_K_SLOTS; i++) sm.buf.cow[save_sl][i][tid] = col[i];
                }
                if (load_sl < TKDA_MAX_SLOTS) {
#pragma unroll
                    for (u32 i = 0u; i < TKDA_K_SLOTS; i++) col[i] = sm.buf.cow[load_sl][i][tid];
                } else if (load_sl == TKDA_ZERO) {
                    tkda_zero(col);
                } else {
                    tkda_ld_state(col, state, base, k_off, k_len, width, in_v);
                }
                prim::block_sync();
                for (u32 step = sm.n_anc; step > 0u; step--) {
                    float ag = 1.0f, av = 0.0f, arate = 0.0f;
                    tkda_load_row<false>(
                        nullptr, k, v, decay, rate, nullptr, sm.k[kh_q], sg_mut, 0.0f,
                        u32(sm.anc[step - 1u]), h, kh, heads, kv_heads, key_width, width,
                        decay_stride, k_off, k_len, v_sub, j0, in_v, mask, ag, av, arate);
                    __syncwarp();
                    if ((step & 1u) != 0u) {
                        tkda_run<false>(col, sg, sm.k[kh_q], nullptr, ag, av, arate, key_width,
                                        k_len, kh_q, v_sub, sm.red1, sm.red0);
                    } else {
                        tkda_run<false>(col, sg, sm.k[kh_q], nullptr, ag, av, arate, key_width,
                                        k_len, kh_q, v_sub, sm.red0, sm.red1);
                    }
                    __syncwarp();
                }
                tkda_load_row<true>(
                    q, k, v, decay, rate, sm.q[kh_q], sm.k[kh_q], sg_mut, scale, r, h, kh, heads,
                    kv_heads, key_width, width, decay_stride, k_off, k_len, v_sub, j0, in_v, mask,
                    g_sc, v_val, rate_val);
                __syncwarp();
            }

            float out_v = tkda_run<true>(col, sg, sm.k[kh_q], sm.q[kh_q], g_sc, v_val, rate_val,
                                         key_width, k_len, kh_q, v_sub, sm.red0, sm.red1);
            if (last_op) TESSERA_PDL_GO();
            if (kh_q == 0u && in_v) {
                tkda_st(out, (u64(r) * u64(heads) + h) * u64(width) + j0, out_v, o_bf);
            }
            if constexpr (TKDA_V_TILE == 8u) __syncwarp();
        }

        if (store != 0u) {
            if (last_tile) TESSERA_PDL_GO();
            if (loaded != 0u) tkda_st_keep(col, keep, base, k_off, k_len, width, in_v);
        }
        if (!last_tile) prim::block_sync();
    }
#endif
}

#endif
