#include <metal_stdlib>
using namespace metal;

static inline float g2_tanh(float v) {
    return tanh(clamp(v, -10.0f, 10.0f));
}

// Small-M fused dual-projection residual gate (m <= 8).
template <uint MAX_M>
static inline void gate2_small_body(
    device const float *x,
    device const bfloat *wf,
    device const bfloat *wg,
    device const float *h,
    device const float *msg,
    device float *out,
    uint m,
    uint n,
    uint k,
    uint h_off,
    uint h_stride,
    uint m_off,
    uint m_stride,
    uint tg_x,
    uint tid,
    threadgroup float gs[MAX_M][128u]) {
    constexpr uint SUB = 4u;
    constexpr uint COLS = 128u / SUB;
    uint sub = tid & (SUB - 1u);
    uint col = tg_x * COLS + (tid >> 2u);

    if constexpr (MAX_M == 1u) {
        float af = 0.0f;
        float ag = 0.0f;
        for (uint k0 = 0u; k0 < k; k0 += 128u) {
            uint k_rem = min(128u, k - k0);
            uint q = k_rem >> 2u;
            if (tid < q) {
                *(threadgroup float4 *)(&gs[0][tid << 2u]) =
                    *(device const float4 *)(x + k0 + (tid << 2u));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (col < n) {
                device const bfloat *wfp = wf + ulong(col) * k + k0;
                device const bfloat *wgp = wg + ulong(col) * k + k0;
                for (uint i = sub * 8u; i < k_rem; i += SUB * 8u) {
                    ulong2 wf8 = *(device const ulong2 *)(wfp + i);
                    ulong2 wg8 = *(device const ulong2 *)(wgp + i);
                    float4 x0 = *(threadgroup const float4 *)(&gs[0][i]);
                    float4 x1 = *(threadgroup const float4 *)(&gs[0][i + 4u]);
                    af += dot(x0, float4(as_type<bfloat4>(wf8.x)))
                        + dot(x1, float4(as_type<bfloat4>(wf8.y)));
                    ag += dot(x0, float4(as_type<bfloat4>(wg8.x)))
                        + dot(x1, float4(as_type<bfloat4>(wg8.y)));
                }
            }
            if (k0 + 128u < k) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (col >= n) return;
        af += simd_shuffle_xor(af, ushort(2u));
        af += simd_shuffle_xor(af, ushort(1u));
        ag += simd_shuffle_xor(ag, ushort(2u));
        ag += simd_shuffle_xor(ag, ushort(1u));
        if (sub == 0u) {
            float vf0 = g2_tanh(af);
            float vg0 = g2_tanh(ag);
            float vh0 = h[h_off + col];
            float vm0 = msg[m_off + col];
            out[col] = (vh0 - vh0 * vf0) + vm0 * vg0;
        }
        return;
    }

    float af[MAX_M];
    float ag[MAX_M];
    #pragma unroll
    for (uint r = 0u; r < MAX_M; r++) {
        af[r] = 0.0f;
        ag[r] = 0.0f;
    }

    for (uint k0 = 0u; k0 < k; k0 += 128u) {
        uint k_rem = min(128u, k - k0);
        uint q = k_rem >> 2u;
        for (uint i = tid; i < m * q; i += 128u) {
            uint r = i / q;
            uint c = (i - r * q) << 2u;
            *(threadgroup float4 *)(&gs[r][c]) =
                *(device const float4 *)(x + ulong(r) * k + k0 + c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col < n) {
            device const bfloat *wfp = wf + ulong(col) * k + k0;
            device const bfloat *wgp = wg + ulong(col) * k + k0;
            for (uint i = sub * 8u; i < k_rem; i += SUB * 8u) {
                float4 fwf0 = float4(*(device const bfloat4 *)(wfp + i));
                float4 fwf1 = float4(*(device const bfloat4 *)(wfp + i + 4u));
                float4 fwg0 = float4(*(device const bfloat4 *)(wgp + i));
                float4 fwg1 = float4(*(device const bfloat4 *)(wgp + i + 4u));
                #pragma unroll
                for (uint r = 0u; r < MAX_M; r++) {
                    if (r < m) {
                        float4 x0 = *(threadgroup const float4 *)(&gs[r][i]);
                        float4 x1 = *(threadgroup const float4 *)(&gs[r][i + 4u]);
                        af[r] += dot(x0, fwf0) + dot(x1, fwf1);
                        ag[r] += dot(x0, fwg0) + dot(x1, fwg1);
                    }
                }
            }
        }
        if (k0 + 128u < k) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (col >= n) return;
    #pragma unroll
    for (uint r = 0u; r < MAX_M; r++) {
        if (r < m) {
            float vf = af[r];
            float vg = ag[r];
            #pragma unroll
            for (ushort d = SUB >> 1u; d > 0u; d >>= 1u) {
                vf += simd_shuffle_xor(vf, d);
                vg += simd_shuffle_xor(vg, d);
            }
            af[r] = vf;
            ag[r] = vg;
        }
    }
    if (sub < m) {
        float rf0 = (sub == 0u) ? af[0] : (sub == 1u) ? af[1] : (sub == 2u) ? af[2] : af[3];
        float rg0 = (sub == 0u) ? ag[0] : (sub == 1u) ? ag[1] : (sub == 2u) ? ag[2] : ag[3];
        float vf0 = g2_tanh(rf0);
        float vg0 = g2_tanh(rg0);
        float vh0 = h[ulong(sub) * h_stride + h_off + col];
        float vm0 = msg[ulong(sub) * m_stride + m_off + col];
        out[ulong(sub) * n + col] = (vh0 - vh0 * vf0) + vm0 * vg0;
        if constexpr (MAX_M == 8u) {
            uint r1 = sub + 4u;
            if (r1 < m) {
                float rf1 = (sub == 0u) ? af[4] : (sub == 1u) ? af[5] : (sub == 2u) ? af[6] : af[7];
                float rg1 = (sub == 0u) ? ag[4] : (sub == 1u) ? ag[5] : (sub == 2u) ? ag[6] : ag[7];
                float vf1 = g2_tanh(rf1);
                float vg1 = g2_tanh(rg1);
                float vh1 = h[ulong(r1) * h_stride + h_off + col];
                float vm1 = msg[ulong(r1) * m_stride + m_off + col];
                out[ulong(r1) * n + col] = (vh1 - vh1 * vf1) + vm1 * vg1;
            }
        }
    }
}

#define GATE2_SMALL_KERNEL(NAME, MAX_M)                                                      \
    kernel void NAME(                                                                        \
        device const float *x [[buffer(0)]],                                                 \
        device const bfloat *wf [[buffer(1)]],                                               \
        device const bfloat *wg [[buffer(2)]],                                               \
        device const float *h [[buffer(3)]],                                                 \
        device const float *msg [[buffer(4)]],                                               \
        device float *out [[buffer(5)]],                                                     \
        constant uint &m [[buffer(6)]],                                                      \
        constant uint &n [[buffer(7)]],                                                      \
        constant uint &k [[buffer(8)]],                                                      \
        constant uint &h_off [[buffer(9)]],                                                  \
        constant uint &h_stride [[buffer(10)]],                                              \
        constant uint &m_off [[buffer(11)]],                                                 \
        constant uint &m_stride [[buffer(12)]],                                              \
        uint3 tg [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]) {                                          \
        alignas(16) threadgroup float gs[MAX_M][128u];                                       \
        gate2_small_body<MAX_M>(                                                             \
            x, wf, wg, h, msg, out, m, n, k, h_off, h_stride, m_off, m_stride,               \
            tg.x, tid, gs);                                                                  \
    }

GATE2_SMALL_KERNEL(tiled_metal_gate2_small_m1, 1u)
GATE2_SMALL_KERNEL(tiled_metal_gate2_small_m4, 4u)
GATE2_SMALL_KERNEL(tiled_metal_gate2_small_m8, 8u)
