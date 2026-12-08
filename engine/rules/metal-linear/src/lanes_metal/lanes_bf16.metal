#include <metal_stdlib>

using namespace metal;

// Loads 8 bfloats in one 128-bit read as two float4s.
static inline void lm_load8(device const bfloat *p, thread float4 &w0, thread float4 &w1) {
    ulong2 raw = *(device const ulong2 *)p;
    w0 = float4(as_type<bfloat4>(raw.x));
    w1 = float4(as_type<bfloat4>(raw.y));
}

static inline float lm_post(float v, uint post, float s0, float s1, float ov) {
    if (post == 1u) return tanh(clamp(v, -10.0f, 10.0f));
    if (post == 2u) return 1.0f / (1.0f + exp(-v));
    if (post == 3u) return (1.0f / (1.0f + exp(-v))) * ov;
    if (post == 4u) return tanh(clamp(v, -10.0f, 10.0f)) * ov;
    if (post == 5u) {
        float x = v * s0;
        return x / (1.0f + exp(-x));
    }
    if (post == 6u) {
        float x = v * s0;
        return (1.0f / (1.0f + exp(-x))) * s1;
    }
    if (post == 7u) return (v / (1.0f + exp(-v))) * ov;
    return v;
}

// Multi-row wide-N GEMV (M=2..9): 2 cols/SIMD, zero spills.
template <uint M, bool HAS_OTHER>
static inline void lm_mrow2c_body(
    device const float *x, device const bfloat *w, device const float *other,
    device float *out, uint n, uint k, uint post, float s0, float s1,
    uint tg, uint tid, uint tgsz) {
    uint sg = tid >> 5u, lane = tid & 31u, n_sg = tgsz >> 5u;
    uint col0 = (tg * n_sg + sg) * 2u;
    if (col0 >= n) return;
    uint col1 = min(col0 + 1u, n - 1u);
    device const bfloat *w0 = w + ulong(col0) * k;
    device const bfloat *w1 = w + ulong(col1) * k;
    float a0[M], a1[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) { a0[r] = 0.0f; a1[r] = 0.0f; }
    for (uint i = lane * 8u; i < k; i += 256u) {
        float4 p0, p1, q0, q1;
        lm_load8(w0 + i, p0, p1);
        lm_load8(w1 + i, q0, q1);
        #pragma unroll
        for (uint r = 0u; r < M; r++) {
            device const float *xp = x + ulong(r) * k + i;
            float4 x0 = *(device const float4 *)xp;
            float4 x1 = *(device const float4 *)(xp + 4u);
            a0[r] += dot(x0, p0) + dot(x1, p1);
            a1[r] += dot(x0, q0) + dot(x1, q1);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        float v0 = simd_sum(a0[r]), v1 = simd_sum(a1[r]);
        if (lane == 0u) {
            ulong i0 = ulong(r) * n + col0;
            float o0 = HAS_OTHER ? other[i0] : 0.0f;
            out[i0] = (post == 0u) ? v0 : lm_post(v0, post, s0, s1, o0);
            if (col0 + 1u < n) {
                ulong i1 = i0 + 1u;
                float o1 = HAS_OTHER ? other[i1] : 0.0f;
                out[i1] = (post == 0u) ? v1 : lm_post(v1, post, s0, s1, o1);
            }
        }
    }
}

#define LM_MROW(NAME, M, GATE)                                                            \
    kernel void NAME(                                                                     \
        device const float *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],        \
        device const float *other [[buffer(2)]], device float *out [[buffer(3)]],         \
        constant uint &n [[buffer(4)]], constant uint &k [[buffer(5)]],                   \
        constant uint &post [[buffer(6)]], constant float &s0 [[buffer(7)]],              \
        constant float &s1 [[buffer(8)]],                                                 \
        uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
        uint tgsz [[threads_per_threadgroup]]) {                                          \
        lm_mrow2c_body<M, GATE>(x, w, other, out, n, k, post, s0, s1, tg, tid, tgsz);      \
    }

LM_MROW(lm_mrow2, 2u, false)
LM_MROW(lm_mrow2_g, 2u, true)
LM_MROW(lm_mrow3, 3u, false)
LM_MROW(lm_mrow3_g, 3u, true)
LM_MROW(lm_mrow4, 4u, false)
LM_MROW(lm_mrow4_g, 4u, true)
LM_MROW(lm_mrow5, 5u, false)
LM_MROW(lm_mrow5_g, 5u, true)
LM_MROW(lm_mrow6, 6u, false)
LM_MROW(lm_mrow6_g, 6u, true)
LM_MROW(lm_mrow7, 7u, false)
LM_MROW(lm_mrow7_g, 7u, true)
LM_MROW(lm_mrow8, 8u, false)
LM_MROW(lm_mrow8_g, 8u, true)
LM_MROW(lm_mrow9, 9u, false)
LM_MROW(lm_mrow9_g, 9u, true)
