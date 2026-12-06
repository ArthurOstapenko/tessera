// Fused CUDA DSpark Markov and confidence head kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef DM_THREADS
#define DM_THREADS 128u
#endif

#define DM_WARPS (DM_THREADS >> 5u)
#define DM_NEG_INF (__uint_as_float(0xff800000u))

namespace {

TESSERA_FN float dm_ld1(const void* p, u64 o, bool bf16) {
    if (bf16) {
        return prim::from_bf16(static_cast<const u16*>(p)[o]);
    }
    return static_cast<const float*>(p)[o];
}

TESSERA_FN float4 dm_ld4(const void* p, u64 o, bool bf16) {
    if (bf16) {
        const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + o);
        return make_float4(
            prim::from_bf16(u16(raw.x)),
            prim::from_bf16(u16(raw.x >> 16u)),
            prim::from_bf16(u16(raw.y)),
            prim::from_bf16(u16(raw.y >> 16u)));
    }
    return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + o);
}

TESSERA_FN float dm_maybe_bf16(float x, bool round) {
    return round ? prim::round_bf16(x) : x;
}

TESSERA_FN float4 dm_maybe_bf16_4(float4 v, bool round) {
    if (!round) {
        return v;
    }
    return make_float4(prim::round_bf16(v.x), prim::round_bf16(v.y),
                       prim::round_bf16(v.z), prim::round_bf16(v.w));
}

TESSERA_FN u32 dm_f2u(float f) {
    if (!(f >= 0.0f)) {
        return 0u;
    }
    return (f >= 4294967296.0f) ? 0xffffffffu : static_cast<u32>(f);
}

TESSERA_FN void dm_chunk_bounds(
    u32 width, u32 parts, u32 part, bool aligned4, u32& from, u32& to) {
    if (aligned4) {
        const u64 w4 = static_cast<u64>(width >> 2u);
        const u64 span4 = (w4 + static_cast<u64>(parts) - 1ull) / static_cast<u64>(parts);
        const u64 f4 = static_cast<u64>(part) * span4;
        const u64 t4 = (f4 + span4 < w4) ? (f4 + span4) : w4;
        from = static_cast<u32>((f4 < w4 ? f4 : w4) << 2u);
        to = static_cast<u32>(t4 << 2u);
    } else {
        const u64 w = static_cast<u64>(width);
        const u64 span = (w + static_cast<u64>(parts) - 1ull) / static_cast<u64>(parts);
        const u64 f = static_cast<u64>(part) * span;
        const u64 t = (f + span < w) ? (f + span) : w;
        from = static_cast<u32>(f < w ? f : w);
        to = static_cast<u32>(t);
    }
}

TESSERA_FN float dm_warp_sum0(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

TESSERA_FN float dm_dot_bf16x8(uint4 r, const float* smem_x, u32 c, float acc) {
    acc = fmaf(prim::from_bf16(u16(r.x)), smem_x[c], acc);
    acc = fmaf(prim::from_bf16(u16(r.x >> 16u)), smem_x[c + 1u], acc);
    acc = fmaf(prim::from_bf16(u16(r.y)), smem_x[c + 2u], acc);
    acc = fmaf(prim::from_bf16(u16(r.y >> 16u)), smem_x[c + 3u], acc);
    acc = fmaf(prim::from_bf16(u16(r.z)), smem_x[c + 4u], acc);
    acc = fmaf(prim::from_bf16(u16(r.z >> 16u)), smem_x[c + 5u], acc);
    acc = fmaf(prim::from_bf16(u16(r.w)), smem_x[c + 6u], acc);
    return fmaf(prim::from_bf16(u16(r.w >> 16u)), smem_x[c + 7u], acc);
}

TESSERA_FN void dm_better(float& bv, u32& bi, float v, u32 i) {
    if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
    }
}

TESSERA_FN void dm_warp_max(float& v, u32& i) {
#pragma unroll
    for (u32 d = 16u; d > 0u; d >>= 1u) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(d));
        const u32 oi = __shfl_xor_sync(0xffffffffu, i, static_cast<int>(d));
        dm_better(v, i, ov, oi);
    }
}

TESSERA_FN void dm_block_max(float& v, u32& i, float* smem_v, u32* smem_i) {
    dm_warp_max(v, i);
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 warp = tid >> 5u;
    if (lane == 0u) {
        smem_v[warp] = v;
        smem_i[warp] = i;
    }
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < DM_WARPS) ? smem_v[lane] : DM_NEG_INF;
        u32 wi = (lane < DM_WARPS) ? smem_i[lane] : 0xffffffffu;
        dm_warp_max(wv, wi);
        if (lane == 0u) {
            smem_v[0] = wv;
            smem_i[0] = wi;
        }
    }
    __syncthreads();
    v = smem_v[0];
    i = smem_i[0];
}

TESSERA_FN void dm_scan_range(
    const void* x,
    u64 row_off,
    u32 from,
    u32 to,
    u32 width,
    bool bf16,
    bool aligned4,
    float& best,
    u32& arg) {
    const u32 tid = threadIdx.x;
    best = DM_NEG_INF;
    arg = width;
    if (aligned4) {
        for (u32 i = from + tid * 4u; i < to; i += DM_THREADS * 4u) {
            const float4 v = dm_ld4(x, row_off + static_cast<u64>(i), bf16);
            if (v.x > best) {
                best = v.x;
                arg = i;
            }
            if (v.y > best) {
                best = v.y;
                arg = i + 1u;
            }
            if (v.z > best) {
                best = v.z;
                arg = i + 2u;
            }
            if (v.w > best) {
                best = v.w;
                arg = i + 3u;
            }
        }
    } else {
        for (u32 i = from + tid; i < to; i += DM_THREADS) {
            const float v = dm_ld1(x, row_off + static_cast<u64>(i), bf16);
            if (v > best) {
                best = v;
                arg = i;
            }
        }
    }
}

TESSERA_FN const void* dm_pick16(
    u32 idx,
    const void* p0,
    const void* p1,
    const void* p2,
    const void* p3,
    const void* p4,
    const void* p5,
    const void* p6,
    const void* p7,
    const void* p8,
    const void* p9,
    const void* p10,
    const void* p11,
    const void* p12,
    const void* p13,
    const void* p14,
    const void* p15) {
    switch (idx) {
        case 0u: return p0;
        case 1u: return p1;
        case 2u: return p2;
        case 3u: return p3;
        case 4u: return p4;
        case 5u: return p5;
        case 6u: return p6;
        case 7u: return p7;
        case 8u: return p8;
        case 9u: return p9;
        case 10u: return p10;
        case 11u: return p11;
        case 12u: return p12;
        case 13u: return p13;
        case 14u: return p14;
        default: return p15;
    }
}

}  // namespace

// Gathers only slot-0 anchor embeddings from block tokens.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_anchor(
    const void* __restrict__ table,
    const u32* __restrict__ block_tokens,
    void* __restrict__ out,
    u32 picks,
    u32 block,
    u32 rank,
    u32 vocab,
    u32 first,
    u32 flags) {
    const u32 r4 = rank >> 2u;
    const u32 gid = blockIdx.x * DM_THREADS + threadIdx.x;
    if (gid >= picks * r4) {
        return;
    }
    const u32 p = gid / r4;
    const u32 c = (gid % r4) << 2u;
    const u32 id = block_tokens[p * block];
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (id >= first && (id - first) < vocab) {
        const u64 src = static_cast<u64>(id - first) * static_cast<u64>(rank) + c;
        v = dm_ld4(table, src, (flags & 1u) != 0u);
        if ((flags & 4u) != 0u && (flags & 1u) == 0u) {
            v = dm_maybe_bf16_4(v, true);
        }
    }
    const u64 dst = static_cast<u64>(p) * static_cast<u64>(rank) + c;
    if ((flags & 2u) != 0u) {
        *reinterpret_cast<uint2*>(static_cast<u16*>(out) + dst) =
            make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
    } else {
        *reinterpret_cast<float4*>(static_cast<float*>(out) + dst) = v;
    }
}

// Single-stage argmax over BF16 or F32 rows.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_argmax(
    const void* __restrict__ x,
    u32* __restrict__ out,
    u32 rows,
    u32 width,
    u32 first,
    u32 whole,
    u32 flags) {
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const bool x_bf16 = (flags & 1u) != 0u;
    const u64 row_off = static_cast<u64>(row) * static_cast<u64>(width);
    float best;
    u32 arg;
    dm_scan_range(x, row_off, 0u, width, width, x_bf16, (width & 3u) == 0u, best, arg);
    __shared__ float smem_v[DM_WARPS];
    __shared__ u32 smem_i[DM_WARPS];
    dm_block_max(best, arg, smem_v, smem_i);
    if (threadIdx.x == 0u) {
        out[row] = (arg < width) ? (first + arg) : whole;
    }
}

// Single-stage argmax emitting `[val, global_idx_f32]` pairs.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_argmax_pair(
    const void* __restrict__ x,
    float* __restrict__ out,
    u32 rows,
    u32 width,
    u32 first,
    u32 whole,
    u32 flags) {
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const bool x_bf16 = (flags & 1u) != 0u;
    const bool val_bf16 = (flags & 2u) != 0u;
    const u64 row_off = static_cast<u64>(row) * static_cast<u64>(width);
    float best;
    u32 arg;
    dm_scan_range(x, row_off, 0u, width, width, x_bf16, (width & 3u) == 0u, best, arg);
    __shared__ float smem_v[DM_WARPS];
    __shared__ u32 smem_i[DM_WARPS];
    dm_block_max(best, arg, smem_v, smem_i);
    if (threadIdx.x == 0u) {
        const u64 dst = static_cast<u64>(row) * 2ull;
        if (arg < width) {
            out[dst] = dm_maybe_bf16(best, val_bf16);
            out[dst + 1ull] = static_cast<float>(first + arg);
        } else {
            out[dst] = 0.0f;
            out[dst + 1ull] = static_cast<float>(whole);
        }
    }
}

// Stage-1 chunked peaks writing raw `(val_bits, idx)` pairs.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_peaks(
    const void* __restrict__ x,
    u32* __restrict__ out,
    u32 rows,
    u32 width,
    u32 parts,
    u32 flags) {
    const u32 blk = blockIdx.x;
    const u32 row = blk / parts;
    const u32 part = blk % parts;
    if (row >= rows) {
        return;
    }
    const bool x_bf16 = (flags & 1u) != 0u;
    const bool aligned4 = (width & 3u) == 0u;
    u32 from;
    u32 to;
    dm_chunk_bounds(width, parts, part, aligned4, from, to);
    const u64 row_off = static_cast<u64>(row) * static_cast<u64>(width);
    float best;
    u32 arg;
    dm_scan_range(x, row_off, from, to, width, x_bf16, aligned4, best, arg);
    __shared__ float smem_v[DM_WARPS];
    __shared__ u32 smem_i[DM_WARPS];
    dm_block_max(best, arg, smem_v, smem_i);
    if (threadIdx.x == 0u) {
        const u64 dst = (static_cast<u64>(row) * static_cast<u64>(parts) + part) * 2ull;
        out[dst] = __float_as_uint(best);
        out[dst + 1ull] = arg;
    }
}

__device__ __forceinline__ void dm_reduce_peaks(
    const u32* __restrict__ peaks,
    u32 row,
    u32 width,
    u32 parts,
    float& best,
    u32& arg) {
    const u64 base = static_cast<u64>(row) * static_cast<u64>(parts);
    best = DM_NEG_INF;
    arg = width;
    for (u32 p = threadIdx.x; p < parts; p += DM_THREADS) {
        const u64 at = (base + p) * 2ull;
        const u32 idx = peaks[at + 1ull];
        if (idx < width) {
            dm_better(best, arg, __uint_as_float(peaks[at]), idx);
        }
    }
    __shared__ float smem_v[DM_WARPS];
    __shared__ u32 smem_i[DM_WARPS];
    dm_block_max(best, arg, smem_v, smem_i);
}

// Stage-2 reduction from raw `(val_bits, idx)` peaks to `u32`.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_reduce(
    const u32* __restrict__ peaks,
    u32* __restrict__ out,
    u32 rows,
    u32 width,
    u32 parts,
    u32 first,
    u32 whole) {
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    float best;
    u32 arg;
    dm_reduce_peaks(peaks, row, width, parts, best, arg);
    if (threadIdx.x == 0u) {
        out[row] = (arg < width) ? (first + arg) : whole;
    }
}

// Stage-2 reduction from raw peaks to `[val, global_idx_f32]`.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_reduce_pair(
    const u32* __restrict__ peaks,
    float* __restrict__ out,
    u32 rows,
    u32 width,
    u32 parts,
    u32 first,
    u32 whole,
    u32 flags) {
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    float best;
    u32 arg;
    dm_reduce_peaks(peaks, row, width, parts, best, arg);
    if (threadIdx.x == 0u) {
        const u64 dst = static_cast<u64>(row) * 2ull;
        if (arg < width) {
            out[dst] = dm_maybe_bf16(best, (flags & 2u) != 0u);
            out[dst + 1ull] = static_cast<float>(first + arg);
        } else {
            out[dst] = 0.0f;
            out[dst + 1ull] = static_cast<float>(whole);
        }
    }
}

// Selects global winning token id across gathered rank pairs.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_winner(
    const float* __restrict__ gathered,
    u32* __restrict__ out,
    u32 rows,
    u32 ranks,
    u32 flags) {
    const u32 p = blockIdx.x * DM_THREADS + threadIdx.x;
    if (p >= rows) {
        return;
    }
    const bool val_bf16 = (flags & 1u) != 0u;
    const u64 val_base = static_cast<u64>(p) * 2ull * static_cast<u64>(ranks);
    const u64 idx_base = val_base + static_cast<u64>(ranks);
    float best = DM_NEG_INF;
    u32 best_r = ranks;
    for (u32 r = 0u; r < ranks; ++r) {
        const float v = dm_maybe_bf16(gathered[val_base + r], val_bf16);
        if (v > best) {
            best = v;
            best_r = r;
        }
    }
    u32 tok = 0u;
    if (best_r < ranks) {
        tok = dm_f2u(gathered[idx_base + best_r]);
    }
    out[p] = tok;
}

// Packs up to 16 per-step token vectors into `[picks * steps]`.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_pack(
    const u32* __restrict__ p0,
    const u32* __restrict__ p1,
    const u32* __restrict__ p2,
    const u32* __restrict__ p3,
    const u32* __restrict__ p4,
    const u32* __restrict__ p5,
    const u32* __restrict__ p6,
    const u32* __restrict__ p7,
    const u32* __restrict__ p8,
    const u32* __restrict__ p9,
    const u32* __restrict__ p10,
    const u32* __restrict__ p11,
    const u32* __restrict__ p12,
    const u32* __restrict__ p13,
    const u32* __restrict__ p14,
    const u32* __restrict__ p15,
    u32* __restrict__ out,
    u32 picks,
    u32 steps) {
    const u32 gid = blockIdx.x * DM_THREADS + threadIdx.x;
    if (gid >= picks * steps) {
        return;
    }
    const u32 p = gid / steps;
    const u32 s = gid % steps;
    const u32* src = static_cast<const u32*>(dm_pick16(
        s, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15));
    out[gid] = dm_f2u(static_cast<float>(src[p]));
}

// Fused confidence head over draft hidden states and Markov embeddings.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_conf(
    const void* __restrict__ draft,
    const void* __restrict__ proj,
    const void* __restrict__ bias,
    const void* __restrict__ e0,
    const void* __restrict__ e1,
    const void* __restrict__ e2,
    const void* __restrict__ e3,
    const void* __restrict__ e4,
    const void* __restrict__ e5,
    const void* __restrict__ e6,
    const void* __restrict__ e7,
    const void* __restrict__ e8,
    const void* __restrict__ e9,
    const void* __restrict__ e10,
    const void* __restrict__ e11,
    const void* __restrict__ e12,
    const void* __restrict__ e13,
    const void* __restrict__ e14,
    const void* __restrict__ e15,
    void* __restrict__ out,
    u32 picks,
    u32 steps,
    u32 hidden,
    u32 rank,
    u32 flags) {
    const u32 row = blockIdx.x;
    if (row >= picks * steps) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 p = row / steps;
    const u32 s = row % steps;
    const bool draft_bf16 = (flags & 1u) != 0u;
    const bool emb_bf16 = (flags & 2u) != 0u;
    const bool proj_bf16 = (flags & 4u) != 0u;
    const bool bias_bf16 = (flags & 8u) != 0u;
    const bool out_bf16 = (flags & 16u) != 0u;
    const bool dot_bf16 = (flags & 32u) != 0u;
    const bool feat_bf16 = (flags & 128u) != 0u;

    const u64 d_off = static_cast<u64>(row) * static_cast<u64>(hidden);
    float acc = 0.0f;
    for (u32 c = tid * 4u; c < hidden; c += DM_THREADS * 4u) {
        const float4 dv = dm_maybe_bf16_4(dm_ld4(draft, d_off + c, draft_bf16), feat_bf16 && !draft_bf16);
        const float4 pv = dm_ld4(proj, static_cast<u64>(c), proj_bf16);
        acc = fmaf(dv.x, pv.x, fmaf(dv.y, pv.y, fmaf(dv.z, pv.z, fmaf(dv.w, pv.w, acc))));
    }
    if (rank > 0u) {
        const void* emb = dm_pick16(
            s, e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15);
        const u64 e_off = static_cast<u64>(p) * static_cast<u64>(rank);
        const u64 p_base = static_cast<u64>(hidden);
        for (u32 c = tid * 4u; c < rank; c += DM_THREADS * 4u) {
            const float4 ev = dm_maybe_bf16_4(dm_ld4(emb, e_off + c, emb_bf16), feat_bf16 && !emb_bf16);
            const float4 pv = dm_ld4(proj, p_base + c, proj_bf16);
            acc = fmaf(ev.x, pv.x, fmaf(ev.y, pv.y, fmaf(ev.z, pv.z, fmaf(ev.w, pv.w, acc))));
        }
    }
    __shared__ float smem[DM_WARPS];
    const float wsum = dm_warp_sum0(acc);
    if ((tid & 31u) == 0u) {
        smem[tid >> 5u] = wsum;
    }
    __syncthreads();
    if (tid < 32u) {
        const float tot = dm_warp_sum0((tid < DM_WARPS) ? smem[tid] : 0.0f);
        if (tid == 0u) {
            const float d = (picks * steps > 1u) ? dm_maybe_bf16(tot, dot_bf16) : tot;
            const float b = dm_ld1(bias, 0ull, bias_bf16);
            const float prob = 1.0f / (1.0f + expf(-(d + b)));
            if (out_bf16) {
                static_cast<u16*>(out)[row] = prim::to_bf16(prob);
            } else {
                static_cast<float*>(out)[row] = prob;
            }
        }
    }
}

// Fused Markov BF16 GEMV, base add, and chunked peaks.
extern "C" __global__ __launch_bounds__(DM_THREADS) void cuda_dspark_step_peaks(
    const void* __restrict__ emb,
    const void* __restrict__ w2,
    const void* __restrict__ base3,
    u32* __restrict__ out,
    u32 picks,
    u32 width,
    u32 rank,
    u32 n_steps,
    u32 step_idx,
    u32 parts,
    u32 flags) {
    const u32 blk = blockIdx.x;
    const u32 p = blk / parts;
    const u32 part = blk % parts;
    if (p >= picks) {
        return;
    }
    __shared__ float smem_x[1024];
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;

    const u64 emb_off = static_cast<u64>(p) * static_cast<u64>(rank);
    for (u32 c = tid * 4u; c < rank; c += DM_THREADS * 4u) {
        const float4 ev = dm_ld4(emb, emb_off + c, (flags & 1u) != 0u);
        smem_x[c] = ev.x;
        smem_x[c + 1u] = ev.y;
        smem_x[c + 2u] = ev.z;
        smem_x[c + 3u] = ev.w;
    }
    __syncthreads();

    u32 from;
    u32 to;
    dm_chunk_bounds(width, parts, part, false, from, to);
    const u64 b_off =
        (static_cast<u64>(p) * static_cast<u64>(n_steps) + static_cast<u64>(step_idx)) *
        static_cast<u64>(width);
    const void* base_row =
        static_cast<const u8*>(base3) + b_off * (((flags & 2u) != 0u) ? 2ull : 4ull);
    const u16* w2_u16 = static_cast<const u16*>(w2);

    float best = DM_NEG_INF;
    u32 arg = width;
    u32 v = from + warp;
    for (; v + DM_WARPS < to; v += DM_WARPS * 2u) {
        const u64 w_row0 = static_cast<u64>(v) * static_cast<u64>(rank);
        const u64 w_row1 = static_cast<u64>(v + DM_WARPS) * static_cast<u64>(rank);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (u32 c = lane * 8u; c < rank; c += 256u) {
            const uint4 r0 = *reinterpret_cast<const uint4*>(w2_u16 + w_row0 + c);
            const uint4 r1 = *reinterpret_cast<const uint4*>(w2_u16 + w_row1 + c);
            {
                const float x0 = smem_x[c];
                const float x1 = smem_x[c + 1u];
                acc0 = fmaf(prim::from_bf16(u16(r0.x)), x0, acc0);
                acc0 = fmaf(prim::from_bf16(u16(r0.x >> 16u)), x1, acc0);
                acc1 = fmaf(prim::from_bf16(u16(r1.x)), x0, acc1);
                acc1 = fmaf(prim::from_bf16(u16(r1.x >> 16u)), x1, acc1);
            }
            {
                const float x0 = smem_x[c + 2u];
                const float x1 = smem_x[c + 3u];
                acc0 = fmaf(prim::from_bf16(u16(r0.y)), x0, acc0);
                acc0 = fmaf(prim::from_bf16(u16(r0.y >> 16u)), x1, acc0);
                acc1 = fmaf(prim::from_bf16(u16(r1.y)), x0, acc1);
                acc1 = fmaf(prim::from_bf16(u16(r1.y >> 16u)), x1, acc1);
            }
            {
                const float x0 = smem_x[c + 4u];
                const float x1 = smem_x[c + 5u];
                acc0 = fmaf(prim::from_bf16(u16(r0.z)), x0, acc0);
                acc0 = fmaf(prim::from_bf16(u16(r0.z >> 16u)), x1, acc0);
                acc1 = fmaf(prim::from_bf16(u16(r1.z)), x0, acc1);
                acc1 = fmaf(prim::from_bf16(u16(r1.z >> 16u)), x1, acc1);
            }
            {
                const float x0 = smem_x[c + 6u];
                const float x1 = smem_x[c + 7u];
                acc0 = fmaf(prim::from_bf16(u16(r0.w)), x0, acc0);
                acc0 = fmaf(prim::from_bf16(u16(r0.w >> 16u)), x1, acc0);
                acc1 = fmaf(prim::from_bf16(u16(r1.w)), x0, acc1);
                acc1 = fmaf(prim::from_bf16(u16(r1.w >> 16u)), x1, acc1);
            }
        }
        acc0 = dm_warp_sum0(acc0);
        acc1 = dm_warp_sum0(acc1);
        if (lane == 0u) {
            const float bv0 = dm_ld1(base_row, static_cast<u64>(v), (flags & 2u) != 0u);
            const float val0 = dm_maybe_bf16(bv0 + acc0, (flags & 8u) != 0u);
            if (val0 > best) {
                best = val0;
                arg = v;
            }
            const u32 v1 = v + DM_WARPS;
            const float bv1 = dm_ld1(base_row, static_cast<u64>(v1), (flags & 2u) != 0u);
            const float val1 = dm_maybe_bf16(bv1 + acc1, (flags & 8u) != 0u);
            if (val1 > best) {
                best = val1;
                arg = v1;
            }
        }
    }
    for (; v < to; v += DM_WARPS) {
        const u64 w_row = static_cast<u64>(v) * static_cast<u64>(rank);
        float acc = 0.0f;
        for (u32 c = lane * 8u; c < rank; c += 256u) {
            const uint4 raw = *reinterpret_cast<const uint4*>(w2_u16 + w_row + c);
            acc = dm_dot_bf16x8(raw, smem_x, c, acc);
        }
        acc = dm_warp_sum0(acc);
        if (lane == 0u) {
            const float bv = dm_ld1(base_row, static_cast<u64>(v), (flags & 2u) != 0u);
            const float val = dm_maybe_bf16(bv + acc, (flags & 8u) != 0u);
            if (val > best) {
                best = val;
                arg = v;
            }
        }
    }
    __shared__ float smem_v[DM_WARPS];
    __shared__ u32 smem_i[DM_WARPS];
    if (lane == 0u) {
        smem_v[warp] = best;
        smem_i[warp] = arg;
    }
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < DM_WARPS) ? smem_v[lane] : DM_NEG_INF;
        u32 wi = (lane < DM_WARPS) ? smem_i[lane] : 0xffffffffu;
        dm_warp_max(wv, wi);
        if (lane == 0u) {
            const u64 dst = static_cast<u64>(blockIdx.x) * 2ull;
            out[dst] = __float_as_uint(wv);
            out[dst + 1ull] = wi;
        }
    }
}

#endif
