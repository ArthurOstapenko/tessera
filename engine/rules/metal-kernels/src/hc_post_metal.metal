// tessera:safe_math
#include <metal_stdlib>

using namespace metal;

#ifndef MHCP_THREADS
#define MHCP_THREADS 256u
#endif
constant constexpr uint MHCP_WARPS = MHCP_THREADS >> 5u;

static inline float mhcp_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float4 mhcp_load_gain4(device const uchar *g, ulong off, bool bf16) {
    if (bf16) {
        ushort4 u = *(device const ushort4 *)((device const ushort *)g + off);
        return as_type<float4>(uint4(u) << 16u);
    }
    return *(device const float4 *)((device const float *)g + off);
}

static inline float mhcp_load_gain1(device const uchar *g, ulong off, bool bf16) {
    if (bf16) {
        return as_type<float>(uint(((device const ushort *)g)[off]) << 16u);
    }
    return ((device const float *)g)[off];
}

static inline float mhcp_group_sum(float v, threadgroup float *ws, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0u) ws[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < MHCP_WARPS) ? ws[lane] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(tot);
}

static inline float mhcp_group_max(float v, threadgroup float *ws, uint sg, uint lane) {
    v = simd_max(v);
    if (lane == 0u) ws[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = (lane < MHCP_WARPS) ? ws[lane] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_max(mx);
}

static inline float mhcp_inv_fast(
    float s, float4 o0, float4 o1, bool ok, uint hidden, float eps,
    threadgroup float *ws, uint sg, uint lane) {
    float tot = mhcp_group_sum(s, ws, sg, lane);
    if (isfinite(tot)) return rsqrt(tot / float(hidden) + eps);
    float am = 0.0f;
    if (ok) {
        float4 a0 = abs(o0), a1 = abs(o1);
        am = max(max(max(a0.x, a0.y), max(a0.z, a0.w)), max(max(a1.x, a1.y), max(a1.z, a1.w)));
    }
    float amax = mhcp_group_max(am, ws, sg, lane);
    if (!(amax > 0.0f && isfinite(amax))) return rsqrt(tot / float(hidden) + eps);
    float ia = 1.0f / amax;
    float sc = ok ? (dot(o0 * ia, o0 * ia) + dot(o1 * ia, o1 * ia)) : 0.0f;
    return rsqrt(mhcp_group_sum(sc, ws, sg, lane) / float(hidden) + eps * ia * ia) * ia;
}

template <bool GATED>
static inline void mhcp_post_body(
    device const float *hyper, device const float *y, device const float *inj,
    device const float *y2, device const float *gate, device float *out,
    uint rows, uint hc, uint hidden, uint gid) {
    if ((hidden & 7u) == 0u) {
        uint h8 = hidden >> 3u;
        ulong total = ulong(rows) * h8;
        if (ulong(gid) >= total) return;
        ulong r = ulong(gid) / h8;
        ulong c8 = ulong(gid) - r * h8;
        ulong y_off = (r * h8 + c8) << 3u;
        float4 y0 = *(device const float4 *)(y + y_off);
        float4 y1 = *(device const float4 *)(y + y_off + 4u);
        if constexpr (GATED) {
            float sg = mhcp_sigmoid(gate[r]);
            y0 = fma(*(device const float4 *)(y2 + y_off), sg, y0);
            y1 = fma(*(device const float4 *)(y2 + y_off + 4u), sg, y1);
        }
        for (uint h = 0u; h < hc; h++) {
            ulong off = (r * hc + h) * hidden + (c8 << 3u);
            float iv = inj[r * hc + h];
            *(device float4 *)(out + off) = fma(y0, iv, *(device const float4 *)(hyper + off));
            *(device float4 *)(out + off + 4u) = fma(y1, iv, *(device const float4 *)(hyper + off + 4u));
        }
        return;
    }
    ulong total = ulong(rows) * hidden;
    if (ulong(gid) >= total) return;
    ulong r = ulong(gid) / hidden;
    ulong c = ulong(gid) - r * hidden;
    float yv = y[gid];
    if constexpr (GATED) yv = fma(y2[gid], mhcp_sigmoid(gate[r]), yv);
    for (uint h = 0u; h < hc; h++) {
        ulong off = (r * hc + h) * hidden + c;
        out[off] = fma(yv, inj[r * hc + h], hyper[off]);
    }
}

template <bool GATED>
static inline void mhcp_post_norm_body(
    device const float *hyper, device const float *y, device const float *inj,
    device const uchar *gain, device const float *y2, device const float *gate,
    device float *hn, device float *hyper_next,
    uint rows, uint hc, uint hidden, float eps, uint gain_bf16,
    uint tg, uint tid, threadgroup float *ws) {
    uint r = tg / hc;
    uint h = tg - r * hc;
    if (r >= rows) return;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    bool bf = gain_bf16 != 0u;
    float iv = inj[ulong(r) * hc + h];
    float g_sig = GATED ? mhcp_sigmoid(gate[r]) : 0.0f;
    ulong off_h = (ulong(r) * hc + h) * hidden;
    ulong off_g = ulong(h) * hidden;

    if ((hidden & 7u) == 0u && hidden <= (MHCP_THREADS << 3u)) {
        uint c = tid << 3u;
        bool ok = c < hidden;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        float s = 0.0f;
        if (ok) {
            ulong off_y = ulong(r) * hidden + c;
            float4 y0 = *(device const float4 *)(y + off_y);
            float4 y1 = *(device const float4 *)(y + off_y + 4u);
            if constexpr (GATED) {
                y0 = fma(*(device const float4 *)(y2 + off_y), g_sig, y0);
                y1 = fma(*(device const float4 *)(y2 + off_y + 4u), g_sig, y1);
            }
            o0 = fma(y0, iv, *(device const float4 *)(hyper + off_h + c));
            o1 = fma(y1, iv, *(device const float4 *)(hyper + off_h + c + 4u));
            *(device float4 *)(hyper_next + off_h + c) = o0;
            *(device float4 *)(hyper_next + off_h + c + 4u) = o1;
            s = dot(o0, o0) + dot(o1, o1);
        }
        float inv = mhcp_inv_fast(s, o0, o1, ok, hidden, eps, ws, sg, lane);
        if (ok) {
            float4 ga = mhcp_load_gain4(gain, off_g + c, bf);
            float4 gb = mhcp_load_gain4(gain, off_g + c + 4u, bf);
            float4 r0 = o0 * inv, r1 = o1 * inv;
            *(device float4 *)(hn + off_h + c) = fma(r0, ga, r0);
            *(device float4 *)(hn + off_h + c + 4u) = fma(r1, gb, r1);
        }
        return;
    }

    ulong off_y = ulong(r) * hidden;
    float s = 0.0f;
    for (ulong c = tid; c < hidden; c += MHCP_THREADS) {
        float yv = y[off_y + c];
        if constexpr (GATED) yv = fma(y2[off_y + c], g_sig, yv);
        float v = fma(yv, iv, hyper[off_h + c]);
        hyper_next[off_h + c] = v;
        s += v * v;
    }
    float tot = mhcp_group_sum(s, ws, sg, lane);
    float inv;
    if (isfinite(tot)) {
        inv = rsqrt(tot / float(hidden) + eps);
    } else {
        float am = 0.0f;
        for (ulong c = tid; c < hidden; c += MHCP_THREADS) am = max(am, abs(hyper_next[off_h + c]));
        float amax = mhcp_group_max(am, ws, sg, lane);
        if (amax > 0.0f && isfinite(amax)) {
            float ia = 1.0f / amax, sc = 0.0f;
            for (ulong c = tid; c < hidden; c += MHCP_THREADS) {
                float a = hyper_next[off_h + c] * ia;
                sc += a * a;
            }
            inv = rsqrt(mhcp_group_sum(sc, ws, sg, lane) / float(hidden) + eps * ia * ia) * ia;
        } else {
            inv = rsqrt(tot / float(hidden) + eps);
        }
    }
    for (ulong c = tid; c < hidden; c += MHCP_THREADS) {
        float rv = hyper_next[off_h + c] * inv;
        float gv = mhcp_load_gain1(gain, off_g + c, bf);
        hn[off_h + c] = fma(rv, gv, rv);
    }
}

kernel void mhcp_post_plain(
    device const float *hyper [[buffer(0)]], device const float *y [[buffer(1)]],
    device const float *inj [[buffer(2)]], device float *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &hc [[buffer(5)]],
    constant uint &hidden [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    mhcp_post_body<false>(hyper, y, inj, nullptr, nullptr, out, rows, hc, hidden, gid);
}

kernel void mhcp_post_gated(
    device const float *hyper [[buffer(0)]], device const float *y [[buffer(1)]],
    device const float *inj [[buffer(2)]], device const float *y2 [[buffer(3)]],
    device const float *gate [[buffer(4)]], device float *out [[buffer(5)]],
    constant uint &rows [[buffer(6)]], constant uint &hc [[buffer(7)]],
    constant uint &hidden [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    mhcp_post_body<true>(hyper, y, inj, y2, gate, out, rows, hc, hidden, gid);
}

kernel void mhcp_post_norm_plain(
    device const float *hyper [[buffer(0)]], device const float *y [[buffer(1)]],
    device const float *inj [[buffer(2)]], device const uchar *gain [[buffer(3)]],
    device float *hn [[buffer(4)]], device float *hyper_next [[buffer(5)]],
    constant uint &rows [[buffer(6)]], constant uint &hc [[buffer(7)]],
    constant uint &hidden [[buffer(8)]], constant float &eps [[buffer(9)]],
    constant uint &gain_bf16 [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float ws[MHCP_WARPS];
    mhcp_post_norm_body<false>(
        hyper, y, inj, gain, nullptr, nullptr, hn, hyper_next,
        rows, hc, hidden, eps, gain_bf16, tg, tid, ws);
}

kernel void mhcp_post_norm_gated(
    device const float *hyper [[buffer(0)]], device const float *y [[buffer(1)]],
    device const float *inj [[buffer(2)]], device const uchar *gain [[buffer(3)]],
    device const float *y2 [[buffer(4)]], device const float *gate [[buffer(5)]],
    device float *hn [[buffer(6)]], device float *hyper_next [[buffer(7)]],
    constant uint &rows [[buffer(8)]], constant uint &hc [[buffer(9)]],
    constant uint &hidden [[buffer(10)]], constant float &eps [[buffer(11)]],
    constant uint &gain_bf16 [[buffer(12)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float ws[MHCP_WARPS];
    mhcp_post_norm_body<true>(
        hyper, y, inj, gain, y2, gate, hn, hyper_next,
        rows, hc, hidden, eps, gain_bf16, tg, tid, ws);
}
