// Fused intra-workgroup depth attention residual kernels for CUDA and ROCm.

#include <tessera/1/core>

using namespace tessera;

// The rule defines each AR_ name this text reads.
#if defined(TESSERA_CUDA) && AR_MIN_GROUPS > 0
#define AR_BOUNDS_N1 __launch_bounds__(AR_WARPS * 32u, AR_MIN_GROUPS)
#define AR_BOUNDS_N3 __launch_bounds__(AR_WARPS * 32u, AR_MIN_GROUPS)
#elif defined(TESSERA_CUDA) && AR_MIN_GROUPS_N3 > 0
#define AR_BOUNDS_N1 __launch_bounds__(AR_WARPS * 32u)
#define AR_BOUNDS_N3 __launch_bounds__(AR_WARPS * 32u, AR_MIN_GROUPS_N3)
#else
#define AR_BOUNDS_N1 __launch_bounds__(AR_WARPS * 32u)
#define AR_BOUNDS_N3 __launch_bounds__(AR_WARPS * 32u)
#endif

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

namespace {

constexpr u32 AR_TH = AR_WARPS * 32u;

TESSERA_FN float ar_wave_sum(float v) {
#if defined(TESSERA_CUDA)
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
#else
    return prim::wave_sum_f32(v);
#endif
}

TESSERA_FN float ar_dot4(float4 a, float4 b) {
    return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x)));
}

TESSERA_FN float4 ar_scale4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

TESSERA_FN float4 ar_fma4(float4 a, float s, float4 c) {
    return make_float4(fmaf(a.x, s, c.x), fmaf(a.y, s, c.y), fmaf(a.z, s, c.z), fmaf(a.w, s, c.w));
}

TESSERA_FN float4 ar_load_q4(const float* query, const u16* qb, u64 off, bool q_bf16) {
    if (!q_bf16) return *reinterpret_cast<const float4*>(query + off);
    uint2 v = *reinterpret_cast<const uint2*>(qb + off);
    return make_float4(__uint_as_float(v.x << 16u), __uint_as_float(v.x & 0xFFFF0000u),
                       __uint_as_float(v.y << 16u), __uint_as_float(v.y & 0xFFFF0000u));
}

template <u32 NQ>
TESSERA_FN void ar_softmax_lds(const float (&red)[AR_WARPS][32][NQ], u32 depth, float scale,
                               u32 tid, float (&s_wt)[NQ][32]) {
    if (tid < NQ) {
        u32 q = tid;
        float mx = 0.0f;
        for (u32 d = 0u; d < depth; d++) {
            float tot = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < AR_WARPS; w++) tot += red[w][d][q];
            float s = tot * scale;
            s_wt[q][d] = s;
            if (d == 0u || s > mx) mx = s;
        }
        float sm = 0.0f;
        for (u32 d = 0u; d < depth; d++) {
            float e = expf(s_wt[q][d] - mx);
            s_wt[q][d] = e;
            sm += e;
        }
        float inv = 1.0f / sm;
        for (u32 d = 0u; d < depth; d++) s_wt[q][d] *= inv;
    }
    prim::block_sync();
}

template <u32 NQ>
TESSERA_FN void ar_store_red(float (&acc)[NQ], u32 sg, u32 lane, u32 d,
                             float (&red)[AR_WARPS][32][NQ]) {
#pragma unroll
    for (u32 q = 0u; q < NQ; q++) {
        float s = ar_wave_sum(acc[q]);
        if (lane == 0u) red[sg][d][q] = s;
    }
}

template <u32 NQ, bool SAVE>
TESSERA_FN void ar_score_joined(const float* joined, u64 j_off,
                                const float4 (&q_val)[NQ][AR_TRIPS], float4* save_row, u32 tid,
                                u32 width, u32 sg, u32 lane, u32 d,
                                float (&red)[AR_WARPS][32][NQ]) {
    float acc[NQ] = {};
#pragma unroll
    for (u32 t = 0u; t < AR_TRIPS; t++) {
        u32 c = (tid + t * AR_TH) * 4u;
        if (c < width) {
            float4 jv = *reinterpret_cast<const float4*>(joined + j_off + c);
            if constexpr (SAVE) save_row[t] = jv;
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) acc[q] += ar_dot4(jv, q_val[q][t]);
        }
    }
    ar_store_red<NQ>(acc, sg, lane, d, red);
}

template <u32 NQ>
TESSERA_FN void ar_score_partial(const float4 (&p_val)[AR_TRIPS],
                                 const float4 (&q_val)[NQ][AR_TRIPS], u32 tid, u32 width, u32 sg,
                                 u32 lane, u32 prev, float (&red)[AR_WARPS][32][NQ]) {
    float acc[NQ] = {};
#pragma unroll
    for (u32 t = 0u; t < AR_TRIPS; t++) {
        u32 c = (tid + t * AR_TH) * 4u;
        if (c < width) {
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) acc[q] += ar_dot4(p_val[t], q_val[q][t]);
        }
    }
    ar_store_red<NQ>(acc, sg, lane, prev, red);
}

template <u32 NQ>
TESSERA_FN void attn_res_run(const float* joined, const float* partial, const float* query,
                             float* out, u32 rows, u32 prev, u32 width, float eps, float scale,
                             u32 flags) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    u32 sg = tid >> 5u;
    u32 lane = tid & 31u;
    bool rms_last = (flags & 1u) != 0u;
    bool q_bf16 = (flags & 2u) != 0u;
    const u16* qb = reinterpret_cast<const u16*>(query);
    u64 p_base = u64(row) * width;
    u64 j_row = u64(row) * prev * width;
    u64 o_base = u64(row) * NQ * width;

    __shared__ float red[AR_WARPS][32][NQ];
    __shared__ float rms_red[AR_WARPS];
    __shared__ float s_wt[NQ][32];

    if (width <= AR_TH * 4u * AR_TRIPS) {
        float4 p_val[AR_TRIPS];
        float sq = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < AR_TRIPS; t++) {
            u32 c = (tid + t * AR_TH) * 4u;
            if (c < width) {
                float4 v = *reinterpret_cast<const float4*>(partial + p_base + c);
                p_val[t] = v;
                if (rms_last) sq += ar_dot4(v, v);
            } else {
                p_val[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (rms_last) {
            sq = ar_wave_sum(sq);
            if (lane == 0u) rms_red[sg] = sq;
            prim::block_sync();
            float tot_sq = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < AR_WARPS; w++) tot_sq += rms_red[w];
            float inv_rms = rsqrtf(tot_sq / float(width) + eps);
#pragma unroll
            for (u32 t = 0u; t < AR_TRIPS; t++) {
                if ((tid + t * AR_TH) * 4u < width) p_val[t] = ar_scale4(p_val[t], inv_rms);
            }
        }

        float4 q_val[NQ][AR_TRIPS];
#pragma unroll
        for (u32 t = 0u; t < AR_TRIPS; t++) {
            u32 c = (tid + t * AR_TH) * 4u;
            if (c < width) {
#pragma unroll
                for (u32 q = 0u; q < NQ; q++) {
                    q_val[q][t] = ar_load_q4(query, qb, u64(q) * width + c, q_bf16);
                }
            }
        }

        if constexpr (NQ == 1u) {
            if (prev <= AR_REG_CACHE) {
                float4 j_val[AR_REG_CACHE][AR_TRIPS];
#pragma unroll
                for (u32 d = 0u; d < AR_REG_CACHE; d++) {
                    if (d < prev) {
                        ar_score_joined<1u, true>(joined, j_row + u64(d) * width, q_val, j_val[d],
                                                  tid, width, sg, lane, d, red);
                    }
                }
                ar_score_partial<1u>(p_val, q_val, tid, width, sg, lane, prev, red);
                prim::block_sync();
                ar_softmax_lds<1u>(red, prev + 1u, scale, tid, s_wt);
#pragma unroll
                for (u32 t = 0u; t < AR_TRIPS; t++) {
                    u32 c = (tid + t * AR_TH) * 4u;
                    if (c < width) {
                        float4 ov = ar_scale4(p_val[t], s_wt[0][prev]);
#pragma unroll
                        for (u32 d = 0u; d < AR_REG_CACHE; d++) {
                            if (d < prev) ov = ar_fma4(j_val[d][t], s_wt[0][d], ov);
                        }
                        *reinterpret_cast<float4*>(out + o_base + c) = ov;
                    }
                }
                return;
            }
        }

        for (u32 d = 0u; d < prev; d++) {
            ar_score_joined<NQ, false>(joined, j_row + u64(d) * width, q_val, nullptr, tid, width,
                                       sg, lane, d, red);
        }
        ar_score_partial<NQ>(p_val, q_val, tid, width, sg, lane, prev, red);
        prim::block_sync();
        ar_softmax_lds<NQ>(red, prev + 1u, scale, tid, s_wt);

        float4 outv[NQ][AR_TRIPS];
#pragma unroll
        for (u32 t = 0u; t < AR_TRIPS; t++) {
            u32 c = (tid + t * AR_TH) * 4u;
            if (c < width) {
#pragma unroll
                for (u32 q = 0u; q < NQ; q++) outv[q][t] = ar_scale4(p_val[t], s_wt[q][prev]);
            }
        }
        for (u32 d = 0u; d < prev; d++) {
            u64 j_off = j_row + u64(d) * width;
#pragma unroll
            for (u32 t = 0u; t < AR_TRIPS; t++) {
                u32 c = (tid + t * AR_TH) * 4u;
                if (c < width) {
                    float4 jv = *reinterpret_cast<const float4*>(joined + j_off + c);
#pragma unroll
                    for (u32 q = 0u; q < NQ; q++) outv[q][t] = ar_fma4(jv, s_wt[q][d], outv[q][t]);
                }
            }
        }
#pragma unroll
        for (u32 t = 0u; t < AR_TRIPS; t++) {
            u32 c = (tid + t * AR_TH) * 4u;
            if (c < width) {
#pragma unroll
                for (u32 q = 0u; q < NQ; q++) {
                    *reinterpret_cast<float4*>(out + o_base + u64(q) * width + c) = outv[q][t];
                }
            }
        }
        return;
    }

    float inv_rms = 1.0f;
    if (rms_last) {
        float sq = 0.0f;
        for (u32 c = tid * 4u; c < width; c += AR_TH * 4u) {
            float4 v = *reinterpret_cast<const float4*>(partial + p_base + c);
            sq += ar_dot4(v, v);
        }
        sq = ar_wave_sum(sq);
        if (lane == 0u) rms_red[sg] = sq;
        prim::block_sync();
        float tot_sq = 0.0f;
#pragma unroll
        for (u32 w = 0u; w < AR_WARPS; w++) tot_sq += rms_red[w];
        inv_rms = rsqrtf(tot_sq / float(width) + eps);
    }

    constexpr u32 D_TILE = 4u;
    for (u32 d0 = 0u; d0 < prev; d0 += D_TILE) {
        float acc[D_TILE][NQ] = {};
        for (u32 c = tid * 4u; c < width; c += AR_TH * 4u) {
            float4 qv[NQ];
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) {
                qv[q] = ar_load_q4(query, qb, u64(q) * width + c, q_bf16);
            }
#pragma unroll
            for (u32 di = 0u; di < D_TILE; di++) {
                u32 d = d0 + di;
                if (d < prev) {
                    float4 jv = *reinterpret_cast<const float4*>(joined + j_row + u64(d) * width + c);
#pragma unroll
                    for (u32 q = 0u; q < NQ; q++) acc[di][q] += ar_dot4(jv, qv[q]);
                }
            }
        }
#pragma unroll
        for (u32 di = 0u; di < D_TILE; di++) {
            if (d0 + di < prev) ar_store_red<NQ>(acc[di], sg, lane, d0 + di, red);
        }
    }
    {
        float acc[NQ] = {};
        for (u32 c = tid * 4u; c < width; c += AR_TH * 4u) {
            float4 pv = ar_scale4(*reinterpret_cast<const float4*>(partial + p_base + c), inv_rms);
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) {
                acc[q] += ar_dot4(pv, ar_load_q4(query, qb, u64(q) * width + c, q_bf16));
            }
        }
        ar_store_red<NQ>(acc, sg, lane, prev, red);
    }
    prim::block_sync();
    ar_softmax_lds<NQ>(red, prev + 1u, scale, tid, s_wt);

    for (u32 c = tid * 4u; c < width; c += AR_TH * 4u) {
        float4 pv = *reinterpret_cast<const float4*>(partial + p_base + c);
        float4 acc[NQ];
#pragma unroll
        for (u32 q = 0u; q < NQ; q++) acc[q] = ar_scale4(pv, s_wt[q][prev] * inv_rms);
        for (u32 d = 0u; d < prev; d++) {
            float4 jv = *reinterpret_cast<const float4*>(joined + j_row + u64(d) * width + c);
#pragma unroll
            for (u32 q = 0u; q < NQ; q++) acc[q] = ar_fma4(jv, s_wt[q][d], acc[q]);
        }
#pragma unroll
        for (u32 q = 0u; q < NQ; q++) {
            *reinterpret_cast<float4*>(out + o_base + u64(q) * width + c) = acc[q];
        }
    }
}

}  // namespace

extern "C" __global__ AR_BOUNDS_N1 void attn_res_n1(
    const float* joined, const float* partial, const float* query, float* out, u32 rows, u32 prev,
    u32 width, float eps, float scale, u32 flags) {
    TESSERA_PDL();
    attn_res_run<1u>(joined, partial, query, out, rows, prev, width, eps, scale, flags);
}

extern "C" __global__ AR_BOUNDS_N3 void attn_res_n3(
    const float* joined, const float* partial, const float* query, float* out, u32 rows, u32 prev,
    u32 width, float eps, float scale, u32 flags) {
    TESSERA_PDL();
    attn_res_run<3u>(joined, partial, query, out, rows, prev, width, eps, scale, flags);
}

#endif
