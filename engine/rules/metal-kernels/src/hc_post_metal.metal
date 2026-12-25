// tessera:safe_math
#include <metal_stdlib>

using namespace metal;

#include <tessera/1/num>

#ifndef MHCP_THREADS
#define MHCP_THREADS 256u
#endif
#ifndef MHCP_NORM_THREADS
#define MHCP_NORM_THREADS MHCP_THREADS
#endif
constant constexpr uint MHCP_WARPS = MHCP_NORM_THREADS >> 5u;

static inline float mhcp_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float mhcp_absmax4(float4 v) {
    float4 a = abs(v);
    return max(max(a.x, a.y), max(a.z, a.w));
}

static inline float mhcp_group_sum(float v, threadgroup float *ws, uint sg, uint lane) {
    v = simd_sum(v);
    if constexpr (MHCP_WARPS == 1u) return v;
    if (lane == 0u) ws[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < MHCP_WARPS) ? ws[lane] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(tot);
}

static inline float mhcp_group_max(float v, threadgroup float *ws, uint sg, uint lane) {
    v = simd_max(v);
    if constexpr (MHCP_WARPS == 1u) return v;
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
    float am = ok ? max(mhcp_absmax4(o0), mhcp_absmax4(o1)) : 0.0f;
    float amax = mhcp_group_max(am, ws, sg, lane);
    if (!(amax > 0.0f && isfinite(amax))) return rsqrt(tot / float(hidden) + eps);
    float ia = 1.0f / amax;
    float sc = ok ? (dot(o0 * ia, o0 * ia) + dot(o1 * ia, o1 * ia)) : 0.0f;
    return rsqrt(mhcp_group_sum(sc, ws, sg, lane) / float(hidden) + eps * ia * ia) * ia;
}

// Overflow-safe RMS inverse from device buffer.
template <bool VEC4>
static inline float mhcp_inv_buf(
    float tot, device const float *buf, ulong off_h, uint hidden, float eps,
    uint tid, threadgroup float *ws, uint sg, uint lane) {
    float am = 0.0f;
    if constexpr (VEC4) {
        for (ulong c = ulong(tid) << 2u; c < hidden; c += ulong(MHCP_NORM_THREADS) << 2u)
            am = max(am, mhcp_absmax4(*(device const float4 *)(buf + off_h + c)));
    } else {
        for (ulong c = tid; c < hidden; c += MHCP_NORM_THREADS) am = max(am, abs(buf[off_h + c]));
    }
    float amax = mhcp_group_max(am, ws, sg, lane);
    if (!(amax > 0.0f && isfinite(amax))) return rsqrt(tot / float(hidden) + eps);
    float ia = 1.0f / amax, sc = 0.0f;
    if constexpr (VEC4) {
        for (ulong c = ulong(tid) << 2u; c < hidden; c += ulong(MHCP_NORM_THREADS) << 2u) {
            float4 a = *(device const float4 *)(buf + off_h + c) * ia;
            sc += dot(a, a);
        }
    } else {
        for (ulong c = tid; c < hidden; c += MHCP_NORM_THREADS) {
            float a = buf[off_h + c] * ia;
            sc += a * a;
        }
    }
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

// Single-pass 8-register fast path for aligned hidden.
template <bool GATED>
static inline void mhcp_post_norm_fast(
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
        float4 ga = load4(gain, off_g + c, bf);
        float4 gb = load4(gain, off_g + c + 4u, bf);
        float4 r0 = o0 * inv, r1 = o1 * inv;
        *(device float4 *)(hn + off_h + c) = fma(r0, ga, r0);
        *(device float4 *)(hn + off_h + c + 4u) = fma(r1, gb, r1);
    }
}

// Low-register two-pass streaming path for wide or unaligned hidden sizes.
template <bool GATED, bool VEC4>
static inline void mhcp_post_norm_stream(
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
    ulong off_y = ulong(r) * hidden;
    ulong off_h = (ulong(r) * hc + h) * hidden;
    ulong off_g = ulong(h) * hidden;
    float s = 0.0f;
    if constexpr (VEC4) {
        for (ulong c = ulong(tid) << 2u; c < hidden; c += ulong(MHCP_NORM_THREADS) << 2u) {
            float4 yv = *(device const float4 *)(y + off_y + c);
            if constexpr (GATED) yv = fma(*(device const float4 *)(y2 + off_y + c), g_sig, yv);
            float4 ov = fma(yv, iv, *(device const float4 *)(hyper + off_h + c));
            *(device float4 *)(hyper_next + off_h + c) = ov;
            s += dot(ov, ov);
        }
    } else {
        for (ulong c = tid; c < hidden; c += MHCP_NORM_THREADS) {
            float yv = y[off_y + c];
            if constexpr (GATED) yv = fma(y2[off_y + c], g_sig, yv);
            float ov = fma(yv, iv, hyper[off_h + c]);
            hyper_next[off_h + c] = ov;
            s += ov * ov;
        }
    }
    float tot = mhcp_group_sum(s, ws, sg, lane);
    float inv = isfinite(tot)
        ? rsqrt(tot / float(hidden) + eps)
        : mhcp_inv_buf<VEC4>(tot, hyper_next, off_h, hidden, eps, tid, ws, sg, lane);
    if constexpr (VEC4) {
        for (ulong c = ulong(tid) << 2u; c < hidden; c += ulong(MHCP_NORM_THREADS) << 2u) {
            float4 rv = *(device const float4 *)(hyper_next + off_h + c) * inv;
            float4 gv = load4(gain, off_g + c, bf);
            *(device float4 *)(hn + off_h + c) = fma(rv, gv, rv);
        }
    } else {
        for (ulong c = tid; c < hidden; c += MHCP_NORM_THREADS) {
            float rv = hyper_next[off_h + c] * inv;
            float gv = load1(gain, off_g + c, bf);
            hn[off_h + c] = fma(rv, gv, rv);
        }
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

#define MHCP_NORM_PLAIN_ENTRY(NAME, ...)                                                   \
kernel void NAME(                                                                          \
    device const float *hyper [[buffer(0)]], device const float *y [[buffer(1)]],          \
    device const float *inj [[buffer(2)]], device const uchar *gain [[buffer(3)]],         \
    device float *hn [[buffer(4)]], device float *hyper_next [[buffer(5)]],                \
    constant uint &rows [[buffer(6)]], constant uint &hc [[buffer(7)]],                    \
    constant uint &hidden [[buffer(8)]], constant float &eps [[buffer(9)]],                \
    constant uint &gain_bf16 [[buffer(10)]],                                               \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {  \
    threadgroup float ws[MHCP_WARPS];                                                      \
    __VA_ARGS__(hyper, y, inj, gain, nullptr, nullptr, hn, hyper_next,                     \
       rows, hc, hidden, eps, gain_bf16, tg, tid, ws);                                     \
}

#define MHCP_NORM_GATED_ENTRY(NAME, ...)                                                   \
kernel void NAME(                                                                          \
    device const float *hyper [[buffer(0)]], device const float *y [[buffer(1)]],          \
    device const float *inj [[buffer(2)]], device const uchar *gain [[buffer(3)]],         \
    device const float *y2 [[buffer(4)]], device const float *gate [[buffer(5)]],          \
    device float *hn [[buffer(6)]], device float *hyper_next [[buffer(7)]],                \
    constant uint &rows [[buffer(8)]], constant uint &hc [[buffer(9)]],                    \
    constant uint &hidden [[buffer(10)]], constant float &eps [[buffer(11)]],              \
    constant uint &gain_bf16 [[buffer(12)]],                                               \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {  \
    threadgroup float ws[MHCP_WARPS];                                                      \
    __VA_ARGS__(hyper, y, inj, gain, y2, gate, hn, hyper_next,                             \
       rows, hc, hidden, eps, gain_bf16, tg, tid, ws);                                     \
}

MHCP_NORM_PLAIN_ENTRY(mhcp_post_norm_plain, mhcp_post_norm_fast<false>)
MHCP_NORM_GATED_ENTRY(mhcp_post_norm_gated, mhcp_post_norm_fast<true>)
MHCP_NORM_PLAIN_ENTRY(mhcp_post_norm_vec4_plain, mhcp_post_norm_stream<false, true>)
MHCP_NORM_GATED_ENTRY(mhcp_post_norm_vec4_gated, mhcp_post_norm_stream<true, true>)
MHCP_NORM_PLAIN_ENTRY(mhcp_post_norm_scalar_plain, mhcp_post_norm_stream<false, false>)
MHCP_NORM_GATED_ENTRY(mhcp_post_norm_scalar_gated, mhcp_post_norm_stream<true, false>)
