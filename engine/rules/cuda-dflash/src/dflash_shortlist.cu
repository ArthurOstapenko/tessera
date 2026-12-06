// Fused CUDA DSpark Top-K shortlist Markov kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef DS_THREADS
#define DS_THREADS 512u
#endif

#define DS_WARPS (DS_THREADS >> 5u)
#define DS_SMEM_RANK 1024u
#define DS_NEG_INF (__uint_as_float(0xff800000u))

#ifndef DS_WALK_BLK
#define DS_WALK_BLK 1u
#endif
#define DS_WALK_BOUNDS __launch_bounds__(DS_THREADS, DS_WALK_BLK)

#ifdef DS_CONF_BLK
#define DS_CONF_BOUNDS __launch_bounds__(DS_THREADS, DS_CONF_BLK)
#else
#define DS_CONF_BOUNDS __launch_bounds__(DS_THREADS)
#endif

#ifndef DS_BRANCH_BLK
#define DS_BRANCH_BLK 2u
#endif
#define DS_BRANCH_BOUNDS __launch_bounds__(DS_THREADS, DS_BRANCH_BLK)

namespace {

TESSERA_FN float ds_ld1(const void* p, u64 o, bool bf16) {
    if (bf16) {
        return prim::from_bf16(static_cast<const u16*>(p)[o]);
    }
    return static_cast<const float*>(p)[o];
}

TESSERA_FN void ds_st1(void* p, u64 o, float v, bool bf16) {
    if (bf16) {
        static_cast<u16*>(p)[o] = prim::to_bf16(v);
    } else {
        static_cast<float*>(p)[o] = v;
    }
}

TESSERA_FN float ds_round(float x, bool bf16) {
    return bf16 ? prim::round_bf16(x) : x;
}

TESSERA_FN float ds_warp_sum0(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

TESSERA_FN float ds_dot_bf16x8(uint4 r, const float* x, u32 c, float acc) {
    acc = fmaf(prim::from_bf16(u16(r.x)), x[c], acc);
    acc = fmaf(prim::from_bf16(u16(r.x >> 16u)), x[c + 1u], acc);
    acc = fmaf(prim::from_bf16(u16(r.y)), x[c + 2u], acc);
    acc = fmaf(prim::from_bf16(u16(r.y >> 16u)), x[c + 3u], acc);
    acc = fmaf(prim::from_bf16(u16(r.z)), x[c + 4u], acc);
    acc = fmaf(prim::from_bf16(u16(r.z >> 16u)), x[c + 5u], acc);
    acc = fmaf(prim::from_bf16(u16(r.w)), x[c + 6u], acc);
    return fmaf(prim::from_bf16(u16(r.w >> 16u)), x[c + 7u], acc);
}

TESSERA_FN float ds_dot_f32x4(float4 r, const float* x, u32 c, float acc) {
    acc = fmaf(r.x, x[c], acc);
    acc = fmaf(r.y, x[c + 1u], acc);
    acc = fmaf(r.z, x[c + 2u], acc);
    return fmaf(r.w, x[c + 3u], acc);
}

TESSERA_FN float ds_dot_row(
    const float* smem_x,
    const void* w1,
    u64 w1_base,
    const void* w2,
    u64 w2_base,
    u32 rank,
    u32 lane,
    u32 flags,
    bool use_smem) {
    const bool w1_bf16 = (flags & 1u) != 0u;
    const bool w2_bf16 = (flags & 2u) != 0u;
    const bool emb_r = (flags & 32u) != 0u;
    const bool w2_r = (flags & 64u) != 0u;
    float acc = 0.0f;
    if (use_smem) {
        if (w2_bf16 && (rank & 7u) == 0u) {
            const u16* w = static_cast<const u16*>(w2) + w2_base;
            for (u32 c = lane * 8u; c < rank; c += 256u) {
                const uint4 r = *reinterpret_cast<const uint4*>(w + c);
                acc = ds_dot_bf16x8(r, smem_x, c, acc);
            }
        } else if (!w2_bf16 && !w2_r && (rank & 3u) == 0u) {
            const float* w = static_cast<const float*>(w2) + w2_base;
            for (u32 c = lane * 4u; c < rank; c += 128u) {
                const float4 r = *reinterpret_cast<const float4*>(w + c);
                acc = ds_dot_f32x4(r, smem_x, c, acc);
            }
        } else {
            for (u32 c = lane; c < rank; c += 32u) {
                acc = fmaf(ds_round(ds_ld1(w2, w2_base + c, w2_bf16), w2_r), smem_x[c], acc);
            }
        }
    } else {
        for (u32 c = lane; c < rank; c += 32u) {
            const float xv = ds_round(ds_ld1(w1, w1_base + c, w1_bf16), emb_r);
            const float wv = ds_round(ds_ld1(w2, w2_base + c, w2_bf16), w2_r);
            acc = fmaf(wv, xv, acc);
        }
    }
    return ds_warp_sum0(acc);
}

TESSERA_FN float ds_post(float base, float dot, u32 flags, float mult, float cap) {
    const bool dot_bf16 = (flags & 8u) != 0u;
    const bool out_bf16 = (flags & 16u) != 0u;
    float v = base + ds_round(dot, dot_bf16);
    if (mult != 1.0f) {
        v *= mult;
    }
    if (cap > 0.0f) {
        const float scaled = fminf(fmaxf(v * (1.0f / cap), -8.0f), 8.0f);
        v = tanhf(scaled) * cap;
    }
    return ds_round(v, out_bf16);
}

TESSERA_FN void ds_better(float& bv, u32& bi, float v, u32 i) {
    if (v > DS_NEG_INF && (v > bv || (v == bv && i < bi))) {
        bv = v;
        bi = i;
    }
}

} // namespace

// Sequential Top-K shortlist Markov walk over all steps.
extern "C" __global__ DS_WALK_BOUNDS void cuda_dspark_shortlist_walk(
    const u32* __restrict__ block_tokens,
    const void* __restrict__ w1,
    const void* __restrict__ w2_sub,
    const void* __restrict__ base_vals,
    const u32* __restrict__ cands,
    u32* __restrict__ out_ids,
    u32 picks,
    u32 block_size,
    u32 steps,
    u32 k,
    u32 rank,
    u32 vocab,
    u32 flags,
    u32 mult_bits,
    u32 cap_bits) {
    const u32 p = blockIdx.x;
    if (p >= picks) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 warp = tid >> 5u;
    const bool use_smem = rank <= DS_SMEM_RANK;
    const bool check_pad = (flags & 256u) != 0u;

    __shared__ float smem_x[DS_SMEM_RANK];
    __shared__ float smem_v[DS_WARPS];
    __shared__ u32 smem_i[DS_WARPS];
    __shared__ u32 smem_prev;

    for (u32 s = 0u; s < steps; ++s) {
        if (tid == 0u) {
            smem_prev = (s == 0u) ? block_tokens[u64(p) * block_size] : smem_prev;
        }
        __syncthreads();
        const u32 prev_tok = smem_prev;
        const bool valid_tok = prev_tok < vocab;
        const u64 w1_base = valid_tok ? u64(prev_tok) * rank : 0ull;
        if (use_smem) {
            const bool w1_bf16 = (flags & 1u) != 0u;
            const bool emb_r = (flags & 32u) != 0u;
            for (u32 c = tid; c < rank; c += DS_THREADS) {
                smem_x[c] = valid_tok ? ds_round(ds_ld1(w1, w1_base + c, w1_bf16), emb_r) : 0.0f;
            }
        }
        __syncthreads();

        float best_v = DS_NEG_INF;
        u32 best_j = 0xffffffffu;
        const u64 row_base = (u64(p) * steps + s) * k;
        for (u32 j = warp; j < k; j += DS_WARPS) {
            const u32 cid = cands[row_base + j];
            if (check_pad && cid >= vocab) {
                continue;
            }
            const float dot = valid_tok
                ? ds_dot_row(smem_x, w1, w1_base, w2_sub, (row_base + j) * rank, rank, lane, flags, use_smem)
                : 0.0f;
            if (lane == 0u) {
                const float b = ds_round(
                    ds_ld1(base_vals, row_base + j, (flags & 4u) != 0u), (flags & 128u) != 0u);
                const float sc = ds_post(
                    b, dot, flags, __uint_as_float(mult_bits), __uint_as_float(cap_bits));
                ds_better(best_v, best_j, sc, j);
            }
        }
        if (lane == 0u) {
            smem_v[warp] = best_v;
            smem_i[warp] = best_j;
        }
        __syncthreads();
        if (tid == 0u) {
            float bv = DS_NEG_INF;
            u32 bj = 0xffffffffu;
            for (u32 w = 0u; w < DS_WARPS; ++w) {
                if (smem_i[w] != 0xffffffffu) {
                    ds_better(bv, bj, smem_v[w], smem_i[w]);
                }
            }
            const u32 picked = (bj < k) ? cands[row_base + bj] : 0u;
            out_ids[u64(p) * steps + s] = picked;
            smem_prev = picked;
        }
        __syncthreads();
    }
}

// Fused confidence head reading `w1` from anchor and `ids`.
extern "C" __global__ DS_CONF_BOUNDS void cuda_dspark_shortlist_conf(
    const void* __restrict__ draft,
    const void* __restrict__ proj,
    const void* __restrict__ bias,
    const void* __restrict__ w1,
    const u32* __restrict__ block_tokens,
    const u32* __restrict__ ids,
    void* __restrict__ out,
    u32 picks,
    u32 block_size,
    u32 steps,
    u32 hidden,
    u32 rank,
    u32 vocab,
    u32 flags) {
    const u32 row = blockIdx.x;
    const u32 total = picks * steps;
    if (row >= total) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 warp = tid >> 5u;
    const u32 p = row / steps;
    const u32 s = row % steps;
    const bool draft_bf16 = (flags & 1u) != 0u;
    const bool w1_bf16 = (flags & 2u) != 0u;
    const bool proj_bf16 = (flags & 4u) != 0u;
    const bool bias_bf16 = (flags & 8u) != 0u;
    const bool out_bf16 = (flags & 16u) != 0u;
    const bool dot_bf16 = (flags & 32u) != 0u;
    const bool add_bf16 = (flags & 64u) != 0u;
    const bool feat_bf16 = (flags & 128u) != 0u;

    const u32 prev_tok = (s == 0u) ? block_tokens[u64(p) * block_size] : ids[u64(p) * steps + (s - 1u)];
    const bool valid_tok = prev_tok < vocab;
    const u64 d_off = u64(row) * hidden;
    const u64 w_off = valid_tok ? u64(prev_tok) * rank : 0ull;

    float acc = 0.0f;
    for (u32 c = tid; c < hidden; c += DS_THREADS) {
        const float dv = ds_round(ds_ld1(draft, d_off + c, draft_bf16), feat_bf16);
        acc = fmaf(dv, ds_ld1(proj, c, proj_bf16), acc);
    }
    for (u32 c = tid; c < rank; c += DS_THREADS) {
        const float ev = valid_tok ? ds_round(ds_ld1(w1, w_off + c, w1_bf16), feat_bf16) : 0.0f;
        acc = fmaf(ev, ds_ld1(proj, u64(hidden) + u64(c), proj_bf16), acc);
    }

    __shared__ float smem_s[DS_WARPS];
    const float wsum = ds_warp_sum0(acc);
    if (lane == 0u) {
        smem_s[warp] = wsum;
    }
    __syncthreads();
    if (tid == 0u) {
        float sum = 0.0f;
        for (u32 w = 0u; w < DS_WARPS; ++w) {
            sum += smem_s[w];
        }
        const float dot = ds_round(sum, dot_bf16);
        const float z = ds_round(dot + ds_ld1(bias, 0u, bias_bf16), add_bf16);
        const float sig = 1.0f / (1.0f + expf(-z));
        ds_st1(out, row, sig, out_bf16);
    }
}

// Parent-conditioned Markov branch scores on the Top-K shortlist.
extern "C" __global__ DS_BRANCH_BOUNDS void cuda_dspark_branch_score(
    const u32* __restrict__ parents,
    const void* __restrict__ w1,
    const void* __restrict__ w2_sub,
    const void* __restrict__ base_vals,
    void* __restrict__ out_scores,
    u32 branches,
    u32 k,
    u32 rank,
    u32 vocab,
    u32 base_stride,
    u32 w2_stride,
    u32 flags,
    u32 mult_bits,
    u32 cap_bits) {
    const u32 b = blockIdx.x;
    if (b >= branches) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 warp = tid >> 5u;
    const bool use_smem = rank <= DS_SMEM_RANK;

    __shared__ float smem_x[DS_SMEM_RANK];
    const u32 tok = parents[b];
    const bool valid_tok = tok < vocab;
    if (use_smem) {
        const bool w1_bf16 = (flags & 1u) != 0u;
        const bool emb_r = (flags & 32u) != 0u;
        const u64 w1_base = valid_tok ? u64(tok) * rank : 0ull;
        for (u32 c = tid; c < rank; c += DS_THREADS) {
            smem_x[c] = valid_tok ? ds_round(ds_ld1(w1, w1_base + c, w1_bf16), emb_r) : 0.0f;
        }
    }
    __syncthreads();

    for (u32 j = warp; j < k; j += DS_WARPS) {
        const float dot = valid_tok
            ? ds_dot_row(
                smem_x,
                w1,
                u64(tok) * rank,
                w2_sub,
                u64(b) * w2_stride + u64(j) * rank,
                rank,
                lane,
                flags,
                use_smem)
            : 0.0f;
        if (lane == 0u) {
            const float bv = ds_round(
                ds_ld1(base_vals, u64(b) * base_stride + j, (flags & 4u) != 0u),
                (flags & 128u) != 0u);
            const float sc = ds_post(
                bv, dot, flags, __uint_as_float(mult_bits), __uint_as_float(cap_bits));
            ds_st1(out_scores, u64(b) * k + j, sc, (flags & 16u) != 0u);
        }
    }
}

#endif
