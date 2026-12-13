// Fused CUDA DSpark Top-K shortlist Markov kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef DS_THREADS
#define DS_THREADS 512u
#endif
#ifndef DS_WALK_THREADS
#define DS_WALK_THREADS DS_THREADS
#endif
#ifndef DS_BRANCH_THREADS
#define DS_BRANCH_THREADS DS_THREADS
#endif

#define DS_WARPS (DS_THREADS >> 5u)
#define DS_WALK_WARPS (DS_WALK_THREADS >> 5u)
#define DS_BRANCH_WARPS (DS_BRANCH_THREADS >> 5u)
#define DS_SMEM_RANK 1024u
#define DS_NEG_INF (__uint_as_float(0xff800000u))

#ifndef DS_WALK_BLK
#define DS_WALK_BLK 1u
#endif
#define DS_WALK_BOUNDS __launch_bounds__(DS_WALK_THREADS, DS_WALK_BLK)

#ifdef DS_CONF_BLK
#define DS_CONF_BOUNDS __launch_bounds__(DS_THREADS, DS_CONF_BLK)
#else
#define DS_CONF_BOUNDS __launch_bounds__(DS_THREADS)
#endif

#ifndef DS_BRANCH_BLK
#define DS_BRANCH_BLK (DS_BRANCH_THREADS > 512u ? 1u : 2u)
#endif
#define DS_BRANCH_BOUNDS __launch_bounds__(DS_BRANCH_THREADS, DS_BRANCH_BLK)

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

TESSERA_FN float ds_dot_bf16x8(uint4 r, float4 x0, float4 x1, float acc) {
    acc = fmaf(prim::from_bf16(u16(r.x)), x0.x, acc);
    acc = fmaf(prim::from_bf16(u16(r.x >> 16u)), x0.y, acc);
    acc = fmaf(prim::from_bf16(u16(r.y)), x0.z, acc);
    acc = fmaf(prim::from_bf16(u16(r.y >> 16u)), x0.w, acc);
    acc = fmaf(prim::from_bf16(u16(r.z)), x1.x, acc);
    acc = fmaf(prim::from_bf16(u16(r.z >> 16u)), x1.y, acc);
    acc = fmaf(prim::from_bf16(u16(r.w)), x1.z, acc);
    return fmaf(prim::from_bf16(u16(r.w >> 16u)), x1.w, acc);
}

TESSERA_FN float ds_dot_bf16_pair(uint4 a, uint4 b, float acc) {
    acc = fmaf(prim::from_bf16(u16(a.x)), prim::from_bf16(u16(b.x)), acc);
    acc = fmaf(prim::from_bf16(u16(a.x >> 16u)), prim::from_bf16(u16(b.x >> 16u)), acc);
    acc = fmaf(prim::from_bf16(u16(a.y)), prim::from_bf16(u16(b.y)), acc);
    acc = fmaf(prim::from_bf16(u16(a.y >> 16u)), prim::from_bf16(u16(b.y >> 16u)), acc);
    acc = fmaf(prim::from_bf16(u16(a.z)), prim::from_bf16(u16(b.z)), acc);
    acc = fmaf(prim::from_bf16(u16(a.z >> 16u)), prim::from_bf16(u16(b.z >> 16u)), acc);
    acc = fmaf(prim::from_bf16(u16(a.w)), prim::from_bf16(u16(b.w)), acc);
    return fmaf(prim::from_bf16(u16(a.w >> 16u)), prim::from_bf16(u16(b.w >> 16u)), acc);
}

TESSERA_FN float ds_dot_f32x4(float4 r, float4 x, float acc) {
    acc = fmaf(r.x, x.x, acc);
    acc = fmaf(r.y, x.y, acc);
    acc = fmaf(r.z, x.z, acc);
    return fmaf(r.w, x.w, acc);
}

TESSERA_FN void ds_load_smem_x(
    float* smem_x,
    const void* w1,
    u64 w1_base,
    u32 rank,
    u32 tid,
    u32 n_threads,
    u32 flags,
    bool valid_tok) {
    const bool w1_bf16 = (flags & 1u) != 0u;
    const bool emb_r = (flags & 32u) != 0u;
    if (w1_bf16 && (rank & 7u) == 0u) {
        const u16* wp = static_cast<const u16*>(w1) + w1_base;
        for (u32 c = tid * 8u; c < rank; c += n_threads * 8u) {
            if (valid_tok) {
                const uint4 r = __ldg(reinterpret_cast<const uint4*>(wp + c));
                *reinterpret_cast<float4*>(smem_x + c) = make_float4(
                    prim::from_bf16(u16(r.x)), prim::from_bf16(u16(r.x >> 16u)),
                    prim::from_bf16(u16(r.y)), prim::from_bf16(u16(r.y >> 16u)));
                *reinterpret_cast<float4*>(smem_x + c + 4u) = make_float4(
                    prim::from_bf16(u16(r.z)), prim::from_bf16(u16(r.z >> 16u)),
                    prim::from_bf16(u16(r.w)), prim::from_bf16(u16(r.w >> 16u)));
            } else {
                *reinterpret_cast<float4*>(smem_x + c) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(smem_x + c + 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    } else {
        for (u32 c = tid; c < rank; c += n_threads) {
            smem_x[c] = valid_tok ? ds_round(ds_ld1(w1, w1_base + c, w1_bf16), emb_r) : 0.0f;
        }
    }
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
                const uint4 r = __ldg(reinterpret_cast<const uint4*>(w + c));
                const float4 x0 = *reinterpret_cast<const float4*>(smem_x + c);
                const float4 x1 = *reinterpret_cast<const float4*>(smem_x + c + 4u);
                acc = ds_dot_bf16x8(r, x0, x1, acc);
            }
        } else if (!w2_bf16 && !w2_r && (rank & 3u) == 0u) {
            const float* w = static_cast<const float*>(w2) + w2_base;
            for (u32 c = lane * 4u; c < rank; c += 128u) {
                const float4 r = __ldg(reinterpret_cast<const float4*>(w + c));
                const float4 x = *reinterpret_cast<const float4*>(smem_x + c);
                acc = ds_dot_f32x4(r, x, acc);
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
#ifndef DS_FAST_MATH
#define DS_FAST_MATH 1
#endif
    if (cap > 0.0f) {
        const float scaled = fminf(fmaxf(v * (1.0f / cap), -8.0f), 8.0f);
        float t;
#if DS_FAST_MATH && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(scaled));
#else
        t = tanhf(scaled);
#endif
        v = t * cap;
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

    __shared__ alignas(16) float smem_x[DS_SMEM_RANK];
    __shared__ float smem_v[DS_WALK_WARPS];
    __shared__ u32 smem_i[DS_WALK_WARPS];
    __shared__ u32 smem_prev;
    const float mult = __uint_as_float(mult_bits);
    const float cap = __uint_as_float(cap_bits);

    for (u32 s = 0u; s < steps; ++s) {
        if (tid == 0u) {
            smem_prev = (s == 0u) ? block_tokens[u64(p) * block_size] : smem_prev;
        }
        __syncthreads();
        const u32 prev_tok = smem_prev;
        const bool valid_tok = prev_tok < vocab;
        const u64 w1_base = valid_tok ? u64(prev_tok) * rank : 0ull;
        if (use_smem) {
            ds_load_smem_x(smem_x, w1, w1_base, rank, tid, DS_WALK_THREADS, flags, valid_tok);
        }
        __syncthreads();

        float best_v = DS_NEG_INF;
        u32 best_j = 0xffffffffu;
        const u64 row_base = (u64(p) * steps + s) * k;
        for (u32 j = warp; j < k; j += DS_WALK_WARPS) {
            const u32 cid = cands[row_base + j];
            if (check_pad && cid >= vocab) {
                continue;
            }
            const float dot = valid_tok
                ? ds_dot_row(
                    smem_x, w1, w1_base, w2_sub, (row_base + j) * rank, rank, lane, flags,
                    use_smem)
                : 0.0f;
            if (lane == 0u) {
                const float b = ds_round(
                    ds_ld1(base_vals, row_base + j, (flags & 4u) != 0u),
                    (flags & 128u) != 0u);
                ds_better(best_v, best_j, ds_post(b, dot, flags, mult, cap), j);
            }
        }
        if (lane == 0u) {
            smem_v[warp] = best_v;
            smem_i[warp] = best_j;
        }
        __syncthreads();
        if (warp == 0u) {
            float bv = (lane < DS_WALK_WARPS) ? smem_v[lane] : DS_NEG_INF;
            u32 bj = (lane < DS_WALK_WARPS) ? smem_i[lane] : 0xffffffffu;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const u32 oj = __shfl_down_sync(0xffffffffu, bj, off);
                if (oj != 0xffffffffu) {
                    ds_better(bv, bj, ov, oj);
                }
            }
            if (lane == 0u) {
                const u32 picked = (bj < k) ? cands[row_base + bj] : 0u;
                out_ids[u64(p) * steps + s] = picked;
                smem_prev = picked;
            }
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
    if (draft_bf16 && proj_bf16 && (hidden & 7u) == 0u) {
        const u16* dp = static_cast<const u16*>(draft) + d_off;
        const u16* pp = static_cast<const u16*>(proj);
        for (u32 c = tid * 8u; c < hidden; c += DS_THREADS * 8u) {
            const uint4 dv = __ldg(reinterpret_cast<const uint4*>(dp + c));
            const uint4 pv = __ldg(reinterpret_cast<const uint4*>(pp + c));
            acc = ds_dot_bf16_pair(dv, pv, acc);
        }
    } else {
        for (u32 c = tid; c < hidden; c += DS_THREADS) {
            const float dv = ds_round(ds_ld1(draft, d_off + c, draft_bf16), feat_bf16);
            acc = fmaf(dv, ds_ld1(proj, c, proj_bf16), acc);
        }
    }
    if (valid_tok) {
        if (w1_bf16 && proj_bf16 && (hidden & 7u) == 0u && (rank & 7u) == 0u) {
            const u16* wp = static_cast<const u16*>(w1) + w_off;
            const u16* pp = static_cast<const u16*>(proj) + hidden;
            for (u32 c = tid * 8u; c < rank; c += DS_THREADS * 8u) {
                const uint4 ev = __ldg(reinterpret_cast<const uint4*>(wp + c));
                const uint4 pv = __ldg(reinterpret_cast<const uint4*>(pp + c));
                acc = ds_dot_bf16_pair(ev, pv, acc);
            }
        } else {
            for (u32 c = tid; c < rank; c += DS_THREADS) {
                const float ev = ds_round(ds_ld1(w1, w_off + c, w1_bf16), feat_bf16);
                acc = fmaf(ev, ds_ld1(proj, u64(hidden) + u64(c), proj_bf16), acc);
            }
        }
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
#if DS_FAST_MATH
        const float sig = __frcp_rn(1.0f + __expf(-z));
#else
        const float sig = 1.0f / (1.0f + expf(-z));
#endif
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
    u32 k_tile,
    u32 flags,
    u32 mult_bits,
    u32 cap_bits) {
    const u32 b = blockIdx.x;
    if (b >= branches) {
        return;
    }
    const u32 j_begin = (k_tile > 0u) ? (blockIdx.y * k_tile) : 0u;
    if (j_begin >= k) {
        return;
    }
    const u32 j_end = (k_tile > 0u && j_begin + k_tile < k) ? (j_begin + k_tile) : k;
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 warp = tid >> 5u;
    const bool use_smem = rank <= DS_SMEM_RANK;

    __shared__ alignas(16) float smem_x[DS_SMEM_RANK];
    const u32 tok = parents[b];
    const bool valid_tok = tok < vocab;
    if (use_smem) {
        const u64 w1_base = valid_tok ? u64(tok) * rank : 0ull;
        ds_load_smem_x(smem_x, w1, w1_base, rank, tid, DS_BRANCH_THREADS, flags, valid_tok);
    }
    __syncthreads();

    const float mult = __uint_as_float(mult_bits);
    const float cap = __uint_as_float(cap_bits);
    for (u32 j = j_begin + warp; j < j_end; j += DS_BRANCH_WARPS) {
        const float dot = valid_tok
            ? ds_dot_row(
                smem_x, w1, u64(tok) * rank, w2_sub, u64(b) * w2_stride + u64(j) * rank, rank,
                lane, flags, use_smem)
            : 0.0f;
        if (lane == 0u) {
            const float bv = ds_round(
                ds_ld1(base_vals, u64(b) * base_stride + j, (flags & 4u) != 0u),
                (flags & 128u) != 0u);
            ds_st1(
                out_scores, u64(b) * k + j, ds_post(bv, dot, flags, mult, cap),
                (flags & 16u) != 0u);
        }
    }
}

#endif
