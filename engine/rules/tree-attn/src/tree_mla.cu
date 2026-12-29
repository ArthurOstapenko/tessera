// Exact tree-topology MLA attention (F32/BF16/FP8/INT4, split-K).

#include "tree_common.cuh"

#if defined(TESSERA_CUDA)

namespace {

template <u32 KV_FMT, u32 K_DIM, u32 V_DIM>
TESSERA_FN void tree_mla_body(
    const void* q_ptr, const void* kv_ptr, const void* kv_host, const u32* ids,
    const u32* slots, const u32* positions, const void* sinks_ptr, const u32* tree_meta,
    void* out_ptr, float scale, u32 rows, u32 keys, u32 context, u32 heads, u32 picks,
    u32 from_list, u32 back_win, u32 splits, const u32* page_table, u32 page_shift,
    u32 sink_mode, u32 q_bf16, u32 sink_bf16, u32 y_bf16) {
    constexpr u32 K_PER_LANE = K_DIM / 32u;
    constexpr u32 V_PER_LANE = V_DIM / 32u;
    constexpr u32 KV_BATCH = 4u;
    constexpr u32 PART_STRIDE = V_DIM + 2u;

    TreeGridPos gp;
    if (!tree_grid_pos<3u>(heads, rows, splits, gp)) {
        TESSERA_PDL_GO();
        return;
    }
    u32 row = gp.row, h = gp.h, split = gp.split, tid = gp.tid, lane = gp.lane;
    bool active_h = h < heads;

    TESSERA_PDL_WAIT();
    TreeRowCtx rc = tree_row_ctx(
        slots, positions, tree_meta, row, back_win, from_list, picks, keys, splits, split);

    float q_reg[K_PER_LANE];
    if (active_h) {
        u64 q_base = (u64(row) * u64(heads) + u64(h)) * u64(K_DIM);
#pragma unroll
        for (u32 i = 0u; i < K_PER_LANE; i++) {
            q_reg[i] = tree_load_f32_or_bf16(q_ptr, q_base + u64(lane + i * 32u), q_bf16);
        }
    }

    float acc[V_PER_LANE];
#pragma unroll
    for (u32 i = 0u; i < V_PER_LANE; i++) acc[i] = 0.0f;
    float m = tree_neg_inf();
    float l = 0.0f;
    if (active_h && sink_mode != 0u && split == 0u) {
        u64 s_idx = (sink_mode == 2u) ? (u64(row) * u64(heads) + u64(h)) : u64(h);
        float sv = tree_load_f32_or_bf16(sinks_ptr, s_idx, sink_bf16);
        if (sv > tree_neg_inf()) {
            m = sv;
            l = 1.0f;
        }
    }

    __shared__ float s_kv[KV_BATCH][K_DIM];
    __shared__ u32 s_keys[KV_BATCH];
    __shared__ u32 s_count;
    __shared__ u32 s_next_cursor;

    u32 cursor = rc.p_begin;
    while (cursor < rc.p_end) {
        if (tid == 0u) {
            u32 cnt = 0u;
            u32 cur = cursor;
            while (cur < rc.p_end && cnt < KV_BATCH) {
                u32 cand = (from_list != 0u) ? ids[u64(row) * u64(picks) + u64(cur)]
                                             : (rc.range_lo + cur);
                cur++;
                if (tree_key_visible(cand, rc.from, keys, rc.base, rc.anc_mask)) {
                    s_keys[cnt++] = cand;
                }
            }
            s_count = cnt;
            s_next_cursor = cur;
        }
        __syncthreads();
        u32 cnt = s_count;
        cursor = s_next_cursor;
        if (cnt == 0u) break;

        u32 total_elems = cnt * K_DIM;
        for (u32 idx = tid; idx < total_elems; idx += TREE_MLA_THREADS) {
            u32 b = idx / K_DIM;
            u32 d = idx - b * K_DIM;
            bool is_host = false;
            u64 k_row =
                tree_kv_row_tier(page_table, rc.slot, s_keys[b], context, page_shift, is_host);
            const void* src = tree_tier_ptr(kv_ptr, kv_host, is_host);
            s_kv[b][d] = tree_load_kv_row<KV_FMT, K_DIM>(src, k_row, d);
        }
        __syncthreads();

        if (active_h) {
            for (u32 b = 0u; b < cnt; b++) {
                float dot = 0.0f;
#pragma unroll
                for (u32 i = 0u; i < K_PER_LANE; i++) {
                    dot = fmaf(q_reg[i], s_kv[b][lane + i * 32u], dot);
                }
                float score = tree_warp_sum(dot) * scale;
                float alpha = 0.0f, w = 0.0f;
                if (tree_softmax_step(score, m, l, alpha, w)) {
#pragma unroll
                    for (u32 i = 0u; i < V_PER_LANE; i++) {
                        acc[i] = fmaf(acc[i], alpha, w * s_kv[b][lane + i * 32u]);
                    }
                }
            }
        }
        __syncthreads();
    }

    TESSERA_PDL_GO();
    if (!active_h) return;

    if (splits == 1u) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        u64 o_base = (u64(row) * u64(heads) + u64(h)) * u64(V_DIM);
#pragma unroll
        for (u32 i = 0u; i < V_PER_LANE; i++) {
            tree_store_f32_or_bf16(out_ptr, o_base + u64(lane + i * 32u), acc[i] * inv_l, y_bf16);
        }
    } else {
        float* part = static_cast<float*>(out_ptr);
        u64 p_base = ((u64(row) * u64(heads) + u64(h)) * u64(splits) + u64(split)) * u64(PART_STRIDE);
#pragma unroll
        for (u32 i = 0u; i < V_PER_LANE; i++) {
            part[p_base + u64(lane + i * 32u)] = acc[i];
        }
        if (lane == 0u) {
            part[p_base + u64(V_DIM)] = m;
            part[p_base + u64(V_DIM) + 1ull] = l;
        }
    }
}

}  // namespace

#define DEFINE_TREE_MLA(NAME, FMT, KDIM, VDIM)                                             \
    extern "C" __global__ __launch_bounds__(TREE_MLA_THREADS, TREE_MLA_MIN_BLOCKS) void    \
    NAME(const void* q, const void* kv, const void* kv_host, const u32* ids,               \
         const u32* slots, const u32* positions, const void* sinks, const u32* tree_meta,  \
         void* out, float scale, u32 rows, u32 keys, u32 context, u32 heads, u32 picks,    \
         u32 from_list, u32 back_win, u32 splits, const u32* page_table, u32 page_shift,   \
         u32 sink_mode, u32 q_bf16, u32 sink_bf16, u32 y_bf16) {                           \
        tree_mla_body<FMT, KDIM, VDIM>(                                                    \
            q, kv, kv_host, ids, slots, positions, sinks, tree_meta, out, scale, rows,     \
            keys, context, heads, picks, from_list, back_win, splits, page_table,          \
            page_shift, sink_mode, q_bf16, sink_bf16, y_bf16);                             \
    }

DEFINE_TREE_MLA(tree_mla_attend_fp8_v512, 0u, 576u, 512u)
DEFINE_TREE_MLA(tree_mla_attend_bf16_v512, 1u, 576u, 512u)
DEFINE_TREE_MLA(tree_mla_attend_f32_v512, 2u, 576u, 512u)
DEFINE_TREE_MLA(tree_mla_attend_int4_v512, 3u, 576u, 512u)
DEFINE_TREE_MLA(tree_mla_attend_fp8_v576, 0u, 576u, 576u)
DEFINE_TREE_MLA(tree_mla_attend_bf16_v576, 1u, 576u, 576u)
DEFINE_TREE_MLA(tree_mla_attend_f32_v576, 2u, 576u, 576u)
DEFINE_TREE_MLA(tree_mla_attend_int4_v576, 3u, 576u, 576u)
DEFINE_TREE_MLA(tree_mla_attend_fp8_l512, 0u, 512u, 512u)
DEFINE_TREE_MLA(tree_mla_attend_bf16_l512, 1u, 512u, 512u)
DEFINE_TREE_MLA(tree_mla_attend_f32_l512, 2u, 512u, 512u)
DEFINE_TREE_MLA(tree_mla_attend_int4_l512, 3u, 512u, 512u)

TESSERA_FN u32 tree_pack_bf16x2(float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return tree_pack2<true>(v0, v1);
#else
    return u32(tree_f32_to_bf16(v0)) | (u32(tree_f32_to_bf16(v1)) << 16u);
#endif
}

extern "C" __global__ __launch_bounds__(TREE_RED_THREADS, TREE_RED_MIN_BLOCKS) void
tree_attn_reduce(const float* part, void* out, u32 total_heads, u32 splits, u32 v_dim,
                 u32 y_bf16) {
    u32 rh = blockIdx.x;
    if (rh >= total_heads) {
        TESSERA_PDL_GO();
        return;
    }
    u32 tid = threadIdx.x;
    u32 stride = v_dim + 2u;
    u64 head_base = u64(rh) * u64(splits) * u64(stride);
    u64 out_base = u64(rh) * u64(v_dim);
    TESSERA_PDL_WAIT();

    __shared__ u32 s_act[32];
    __shared__ float s_w[32];
    __shared__ u32 s_nact;
    __shared__ float s_mmax;
    __shared__ float s_inv_l;

    if (splits <= 32u) {
        if (tid < 32u) {
            bool ok = tid < splits;
            u64 sb = head_base + u64(tid) * u64(stride);
            float ms = ok ? __ldg(part + sb + u64(v_dim)) : tree_neg_inf();
            float ls = ok ? __ldg(part + sb + u64(v_dim) + 1ull) : 0.0f;
            bool act = ok && (ls > 0.0f);
            float mv = act ? ms : tree_neg_inf();
            mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 16u));
            mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 8u));
            mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 4u));
            mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 2u));
            mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 1u));
            float w = (act && mv > tree_neg_inf()) ? tree_safe_exp_diff(ms, mv) : 0.0f;
            float l_tot = tree_warp_sum(act ? (ls * w) : 0.0f);
            u32 amask = __ballot_sync(0xFFFFFFFFu, act);
            if (act) {
                u32 pos = __popc(amask & ((1u << tid) - 1u));
                s_act[pos] = tid;
                s_w[pos] = w;
            }
            if (tid == 0u) {
                s_nact = __popc(amask);
                s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            }
        }
        __syncthreads();
        u32 nact = s_nact;
        float inv_l = s_inv_l;
        if ((v_dim & 1u) == 0u) {
            u32 half_v = v_dim >> 1u;
            for (u32 d2 = tid; d2 < half_v; d2 += blockDim.x) {
                u32 d = d2 << 1u;
                float a0 = 0.0f, a1 = 0.0f;
                if (inv_l > 0.0f) {
                    for (u32 k = 0u; k < nact; k++) {
                        float w = s_w[k];
                        u64 sb = head_base + u64(s_act[k]) * u64(stride);
                        float2 pv = __ldg(reinterpret_cast<const float2*>(part + sb + u64(d)));
                        a0 = fmaf(pv.x, w, a0);
                        a1 = fmaf(pv.y, w, a1);
                    }
                }
                float r0 = a0 * inv_l, r1 = a1 * inv_l;
                if (d2 + blockDim.x >= half_v) TESSERA_PDL_GO();
                if (y_bf16 != 0u) {
                    *reinterpret_cast<u32*>(static_cast<u16*>(out) + out_base + u64(d)) =
                        tree_pack_bf16x2(r0, r1);
                } else {
                    *reinterpret_cast<float2*>(static_cast<float*>(out) + out_base + u64(d)) =
                        make_float2(r0, r1);
                }
            }
            if (tid >= half_v) TESSERA_PDL_GO();
        } else {
            for (u32 d = tid; d < v_dim; d += blockDim.x) {
                float acc = 0.0f;
                if (inv_l > 0.0f) {
                    for (u32 k = 0u; k < nact; k++) {
                        u64 sb = head_base + u64(s_act[k]) * u64(stride);
                        acc = fmaf(__ldg(part + sb + u64(d)), s_w[k], acc);
                    }
                }
                if (d + blockDim.x >= v_dim) TESSERA_PDL_GO();
                tree_store_f32_or_bf16(out, out_base + u64(d), acc * inv_l, y_bf16);
            }
            if (tid >= v_dim) TESSERA_PDL_GO();
        }
        return;
    }

    if (tid < 32u) {
        float mv = tree_neg_inf();
        for (u32 s = tid; s < splits; s += 32u) {
            u64 sb = head_base + u64(s) * u64(stride);
            float ms = __ldg(part + sb + u64(v_dim));
            float ls = __ldg(part + sb + u64(v_dim) + 1ull);
            if (ls > 0.0f) mv = fmaxf(mv, ms);
        }
        mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 16u));
        mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 8u));
        mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 4u));
        mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 2u));
        mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 1u));
        float lt = 0.0f;
        if (mv > tree_neg_inf()) {
            for (u32 s = tid; s < splits; s += 32u) {
                u64 sb = head_base + u64(s) * u64(stride);
                float ms = __ldg(part + sb + u64(v_dim));
                float ls = __ldg(part + sb + u64(v_dim) + 1ull);
                if (ls > 0.0f) lt += ls * tree_safe_exp_diff(ms, mv);
            }
        }
        float l_tot = tree_warp_sum(lt);
        if (tid == 0u) {
            s_mmax = mv;
            s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        }
    }
    __syncthreads();
    float m_max = s_mmax;
    float inv_l = s_inv_l;
    for (u32 d = tid; d < v_dim; d += blockDim.x) {
        float acc = 0.0f;
        if (inv_l > 0.0f) {
            for (u32 s = 0u; s < splits; s++) {
                u64 sb = head_base + u64(s) * u64(stride);
                float ms = __ldg(part + sb + u64(v_dim));
                float ls = __ldg(part + sb + u64(v_dim) + 1ull);
                if (ls > 0.0f) acc = fmaf(__ldg(part + sb + u64(d)), tree_safe_exp_diff(ms, m_max), acc);
            }
        }
        if (d + blockDim.x >= v_dim) TESSERA_PDL_GO();
        tree_store_f32_or_bf16(out, out_base + u64(d), acc * inv_l, y_bf16);
    }
    if (tid >= v_dim) TESSERA_PDL_GO();
}

#endif
