#include <metal_stdlib>
using namespace metal;

#ifndef AR_WARPS
#define AR_WARPS 9u
#endif
#ifndef AR_TRIPS
#define AR_TRIPS 2u
#endif

template <uint NQ>
static inline void attn_res_softmax(
    threadgroup const float (&red)[AR_WARPS][32][NQ],
    uint depth,
    float scale,
    thread float (&wt)[NQ][32]) {
    float scores[NQ][32];
    for (uint d = 0u; d < depth; d++) {
        #pragma unroll
        for (uint q = 0u; q < NQ; q++) {
            float tot = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < AR_WARPS; w++) tot += red[w][d][q];
            scores[q][d] = tot * scale;
        }
    }
    #pragma unroll
    for (uint q = 0u; q < NQ; q++) {
        float mx = scores[q][0];
        for (uint d = 1u; d < depth; d++) mx = max(mx, scores[q][d]);
        float sm = 0.0f;
        for (uint d = 0u; d < depth; d++) {
            wt[q][d] = exp(scores[q][d] - mx);
            sm += wt[q][d];
        }
        float inv = 1.0f / sm;
        for (uint d = 0u; d < depth; d++) wt[q][d] *= inv;
    }
}

template <uint NQ>
static inline void attn_res_body(
    device const float *joined,
    device const float *partial,
    device const float *query,
    device float *out,
    uint rows,
    uint prev,
    uint width,
    float eps,
    float scale,
    uint flags,
    uint tg,
    uint tid,
    threadgroup float (&red)[AR_WARPS][32][NQ],
    threadgroup float (&rms_red)[AR_WARPS]) {
    uint row = tg;
    if (row >= rows) return;
    constexpr uint TH = AR_WARPS * 32u;
    constexpr uint TRIPS = AR_TRIPS;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    bool rms_last = (flags & 1u) != 0u;
    bool q_bf16 = (flags & 2u) != 0u;
    device const bfloat *qb = (device const bfloat *)query;
    ulong p_base = ulong(row) * width;
    ulong j_row = ulong(row) * prev * width;
    ulong o_base = ulong(row) * ulong(NQ) * width;
    float wt[NQ][32];

    if (width <= TH * 4u * TRIPS) {
        float4 p_val[TRIPS];
        float sq = 0.0f;
        #pragma unroll
        for (uint t = 0u; t < TRIPS; t++) {
            uint c = (tid + t * TH) * 4u;
            if (c < width) {
                float4 v = *(device const float4 *)(partial + p_base + c);
                p_val[t] = v;
                if (rms_last) sq += dot(v, v);
            } else {
                p_val[t] = float4(0.0f);
            }
        }
        if (rms_last) {
            sq = simd_sum(sq);
            if (lane == 0u) rms_red[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_sq = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < AR_WARPS; w++) tot_sq += rms_red[w];
            float inv_rms = rsqrt(tot_sq / float(width) + eps);
            #pragma unroll
            for (uint t = 0u; t < TRIPS; t++) {
                if ((tid + t * TH) * 4u < width) p_val[t] *= inv_rms;
            }
        }

        float4 q_val[NQ][TRIPS];
        #pragma unroll
        for (uint t = 0u; t < TRIPS; t++) {
            uint c = (tid + t * TH) * 4u;
            if (c < width) {
                #pragma unroll
                for (uint q = 0u; q < NQ; q++) {
                    ulong q_off = ulong(q) * width + c;
                    q_val[q][t] = q_bf16
                        ? float4(*(device const bfloat4 *)(qb + q_off))
                        : *(device const float4 *)(query + q_off);
                }
            }
        }

        for (uint d = 0u; d < prev; d++) {
            float acc[NQ];
            #pragma unroll
            for (uint q = 0u; q < NQ; q++) acc[q] = 0.0f;
            ulong j_off = j_row + ulong(d) * width;
            #pragma unroll
            for (uint t = 0u; t < TRIPS; t++) {
                uint c = (tid + t * TH) * 4u;
                if (c < width) {
                    float4 jv = *(device const float4 *)(joined + j_off + c);
                    #pragma unroll
                    for (uint q = 0u; q < NQ; q++) acc[q] += dot(jv, q_val[q][t]);
                }
            }
            #pragma unroll
            for (uint q = 0u; q < NQ; q++) {
                float s = simd_sum(acc[q]);
                if (lane == 0u) red[sg][d][q] = s;
            }
        }
        {
            float acc[NQ];
            #pragma unroll
            for (uint q = 0u; q < NQ; q++) acc[q] = 0.0f;
            #pragma unroll
            for (uint t = 0u; t < TRIPS; t++) {
                uint c = (tid + t * TH) * 4u;
                if (c < width) {
                    #pragma unroll
                    for (uint q = 0u; q < NQ; q++) acc[q] += dot(p_val[t], q_val[q][t]);
                }
            }
            #pragma unroll
            for (uint q = 0u; q < NQ; q++) {
                float s = simd_sum(acc[q]);
                if (lane == 0u) red[sg][prev][q] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        attn_res_softmax<NQ>(red, prev + 1u, scale, wt);

        float4 outv[NQ][TRIPS];
        #pragma unroll
        for (uint t = 0u; t < TRIPS; t++) {
            uint c = (tid + t * TH) * 4u;
            if (c < width) {
                #pragma unroll
                for (uint q = 0u; q < NQ; q++) outv[q][t] = p_val[t] * wt[q][prev];
            }
        }
        for (uint d = 0u; d < prev; d++) {
            ulong j_off = j_row + ulong(d) * width;
            #pragma unroll
            for (uint t = 0u; t < TRIPS; t++) {
                uint c = (tid + t * TH) * 4u;
                if (c < width) {
                    float4 jv = *(device const float4 *)(joined + j_off + c);
                    #pragma unroll
                    for (uint q = 0u; q < NQ; q++) outv[q][t] = fma(jv, wt[q][d], outv[q][t]);
                }
            }
        }
        #pragma unroll
        for (uint t = 0u; t < TRIPS; t++) {
            uint c = (tid + t * TH) * 4u;
            if (c < width) {
                #pragma unroll
                for (uint q = 0u; q < NQ; q++) {
                    *(device float4 *)(out + o_base + ulong(q) * width + c) = outv[q][t];
                }
            }
        }
        return;
    }

    float inv_rms = 1.0f;
    if (rms_last) {
        float sq = 0.0f;
        for (uint c = tid * 4u; c < width; c += TH * 4u) {
            float4 v = *(device const float4 *)(partial + p_base + c);
            sq += dot(v, v);
        }
        sq = simd_sum(sq);
        if (lane == 0u) rms_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_sq = 0.0f;
        #pragma unroll
        for (uint w = 0u; w < AR_WARPS; w++) tot_sq += rms_red[w];
        inv_rms = rsqrt(tot_sq / float(width) + eps);
    }

    for (uint d = 0u; d < prev; d++) {
        float acc[NQ];
        #pragma unroll
        for (uint q = 0u; q < NQ; q++) acc[q] = 0.0f;
        ulong j_off = j_row + ulong(d) * width;
        for (uint c = tid * 4u; c < width; c += TH * 4u) {
            float4 jv = *(device const float4 *)(joined + j_off + c);
            #pragma unroll
            for (uint q = 0u; q < NQ; q++) {
                ulong q_off = ulong(q) * width + c;
                float4 qv = q_bf16
                    ? float4(*(device const bfloat4 *)(qb + q_off))
                    : *(device const float4 *)(query + q_off);
                acc[q] += dot(jv, qv);
            }
        }
        #pragma unroll
        for (uint q = 0u; q < NQ; q++) {
            float s = simd_sum(acc[q]);
            if (lane == 0u) red[sg][d][q] = s;
        }
    }
    {
        float acc[NQ];
        #pragma unroll
        for (uint q = 0u; q < NQ; q++) acc[q] = 0.0f;
        for (uint c = tid * 4u; c < width; c += TH * 4u) {
            float4 pv = *(device const float4 *)(partial + p_base + c) * inv_rms;
            #pragma unroll
            for (uint q = 0u; q < NQ; q++) {
                ulong q_off = ulong(q) * width + c;
                float4 qv = q_bf16
                    ? float4(*(device const bfloat4 *)(qb + q_off))
                    : *(device const float4 *)(query + q_off);
                acc[q] += dot(pv, qv);
            }
        }
        #pragma unroll
        for (uint q = 0u; q < NQ; q++) {
            float s = simd_sum(acc[q]);
            if (lane == 0u) red[sg][prev][q] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    attn_res_softmax<NQ>(red, prev + 1u, scale, wt);

    for (uint c = tid * 4u; c < width; c += TH * 4u) {
        float4 pv = *(device const float4 *)(partial + p_base + c);
        float4 acc[NQ];
        #pragma unroll
        for (uint q = 0u; q < NQ; q++) acc[q] = pv * (wt[q][prev] * inv_rms);
        for (uint d = 0u; d < prev; d++) {
            float4 jv = *(device const float4 *)(joined + j_row + ulong(d) * width + c);
            #pragma unroll
            for (uint q = 0u; q < NQ; q++) acc[q] = fma(jv, wt[q][d], acc[q]);
        }
        #pragma unroll
        for (uint q = 0u; q < NQ; q++) {
            *(device float4 *)(out + o_base + ulong(q) * width + c) = acc[q];
        }
    }
}

// Fused intra-TG depth attention residual for n = 1.
kernel void attn_res_metal_n1(
    device const float *joined [[buffer(0)]],
    device const float *partial [[buffer(1)]],
    device const float *query [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &prev [[buffer(5)]],
    constant uint &width [[buffer(6)]],
    constant float &eps [[buffer(7)]],
    constant float &scale [[buffer(8)]],
    constant uint &flags [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[AR_WARPS][32][1];
    threadgroup float rms_red[AR_WARPS];
    attn_res_body<1u>(
        joined, partial, query, out, rows, prev, width, eps, scale, flags, tg, tid, red, rms_red);
}

// Fused intra-TG depth attention residual for n = 3.
kernel void attn_res_metal_n3(
    device const float *joined [[buffer(0)]],
    device const float *partial [[buffer(1)]],
    device const float *query [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &prev [[buffer(5)]],
    constant uint &width [[buffer(6)]],
    constant float &eps [[buffer(7)]],
    constant float &scale [[buffer(8)]],
    constant uint &flags [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[AR_WARPS][32][3];
    threadgroup float rms_red[AR_WARPS];
    attn_res_body<3u>(
        joined, partial, query, out, rows, prev, width, eps, scale, flags, tg, tid, red, rms_red);
}
