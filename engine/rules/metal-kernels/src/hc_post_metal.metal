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

static inline float mhcp_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float mhcp_absmax4(float4 v) { float4 a = abs(v); return max(max(a.x, a.y), max(a.z, a.w)); }

static inline void mhcp_sync() { if constexpr (MHCP_WARPS > 1u) threadgroup_barrier(mem_flags::mem_threadgroup); }

template <bool MAX>
static inline float mhcp_group_red(float v, threadgroup float *ws, uint sg, uint lane) {
    v = MAX ? simd_max(v) : simd_sum(v);
    if constexpr (MHCP_WARPS == 1u) return v;
    if (lane == 0u) ws[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = (lane < MHCP_WARPS) ? ws[lane] : 0.0f;
    return MAX ? simd_max(t) : simd_sum(t);
}

static inline float mhcp_inv_fast(
    float s, float4 o0, float4 o1, bool ok, uint hidden, float eps, threadgroup float *ws, uint sg, uint lane) {
    float tot = mhcp_group_red<false>(s, ws, sg, lane);
    if (isfinite(tot)) return rsqrt(tot / float(hidden) + eps);
    mhcp_sync();
    float amax = mhcp_group_red<true>(ok ? max(mhcp_absmax4(o0), mhcp_absmax4(o1)) : 0.0f, ws, sg, lane);
    if (!(amax > 0.0f && isfinite(amax))) return rsqrt(tot / float(hidden) + eps);
    mhcp_sync();
    float ia = 1.0f / amax, sc = ok ? (dot(o0 * ia, o0 * ia) + dot(o1 * ia, o1 * ia)) : 0.0f;
    return rsqrt(mhcp_group_red<false>(sc, ws, sg, lane) / float(hidden) + eps * ia * ia) * ia;
}

// Overflow-safe RMS inverse from device buffer.
template <bool VEC4>
static inline float mhcp_inv_buf(
    float tot, device const float *buf, ulong oh, uint hidden, float eps, uint tid, threadgroup float *ws, uint sg, uint lane) {
    float am = 0.0f;
    if constexpr (VEC4) for (ulong c = ulong(tid) << 2u; c < hidden; c += ulong(MHCP_NORM_THREADS) << 2u)
        am = max(am, mhcp_absmax4(*(device const float4 *)(buf + oh + c)));
    else for (ulong c = tid; c < hidden; c += MHCP_NORM_THREADS) am = max(am, abs(buf[oh + c]));
    mhcp_sync();
    float amax = mhcp_group_red<true>(am, ws, sg, lane);
    if (!(amax > 0.0f && isfinite(amax))) return rsqrt(tot / float(hidden) + eps);
    float ia = 1.0f / amax, sc = 0.0f;
    if constexpr (VEC4) for (ulong c = ulong(tid) << 2u; c < hidden; c += ulong(MHCP_NORM_THREADS) << 2u) {
        float4 a = *(device const float4 *)(buf + oh + c) * ia; sc += dot(a, a);
    } else for (ulong c = tid; c < hidden; c += MHCP_NORM_THREADS) { float a = buf[oh + c] * ia; sc += a * a; }
    mhcp_sync();
    return rsqrt(mhcp_group_red<false>(sc, ws, sg, lane) / float(hidden) + eps * ia * ia) * ia;
}

template <bool VEC4>
static inline void mhcp_acc_inj(
    thread float4 &a, float4 hv, float hs, device const uchar *w, ulong off, ulong k_dim, uint cnt, bool w_bf) {
    if constexpr (VEC4) {
        if (cnt == 4u && w_bf) {
            a += float4(dot(hv, load4(w, off, true)), dot(hv, load4(w, off + k_dim, true)),
                dot(hv, load4(w, off + 2ul * k_dim, true)), dot(hv, load4(w, off + 3ul * k_dim, true)));
            return;
        }
        if (cnt > 0u) a.x += dot(hv, load4(w, off, w_bf));
        if (cnt > 1u) a.y += dot(hv, load4(w, off + k_dim, w_bf));
        if (cnt > 2u) a.z += dot(hv, load4(w, off + 2ul * k_dim, w_bf));
        if (cnt > 3u) a.w += dot(hv, load4(w, off + 3ul * k_dim, w_bf));
    } else {
        if (cnt > 0u) a.x = fma(hs, load1(w, off, w_bf), a.x);
        if (cnt > 1u) a.y = fma(hs, load1(w, off + k_dim, w_bf), a.y);
        if (cnt > 2u) a.z = fma(hs, load1(w, off + 2ul * k_dim, w_bf), a.z);
        if (cnt > 3u) a.w = fma(hs, load1(w, off + 3ul * k_dim, w_bf), a.w);
    }
}

static inline void mhcp_flush_inj(
    float4 a, device float *io, ulong ro, uint j0, uint cnt, float s1, float s2, uint tid, uint sg, uint lane, threadgroup float *ws) {
    float4 sv = float4(simd_sum(a.x), simd_sum(a.y), simd_sum(a.z), simd_sum(a.w));
    if constexpr (MHCP_WARPS == 1u) {
        if (lane == 0u) {
            if (cnt > 0u) io[ro + j0] = mhcp_sigmoid(sv.x * s1) * s2;
            if (cnt > 1u) io[ro + j0 + 1u] = mhcp_sigmoid(sv.y * s1) * s2;
            if (cnt > 2u) io[ro + j0 + 2u] = mhcp_sigmoid(sv.z * s1) * s2;
            if (cnt > 3u) io[ro + j0 + 3u] = mhcp_sigmoid(sv.w * s1) * s2;
        }
        return;
    }
    if (lane == 0u) { ws[sg] = sv.x; ws[MHCP_WARPS + sg] = sv.y; ws[2u * MHCP_WARPS + sg] = sv.z; ws[3u * MHCP_WARPS + sg] = sv.w; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < cnt) {
        float tot = 0.0f;
        for (uint w = 0u; w < MHCP_WARPS; w++) tot += ws[tid * MHCP_WARPS + w];
        io[ro + j0 + tid] = mhcp_sigmoid(tot * s1) * s2;
    }
}

template <bool VEC4>
static inline void mhcp_tail_inj(
    device const float *hn, device const uchar *wi, device float *io, ulong r, ulong kd,
    uint ni, float s1, float s2, bool w_bf, uint tid, uint sg, uint lane, threadgroup float *ws) {
    for (uint j0 = 4u; j0 < ni; j0 += 4u) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        uint cnt = min(4u, ni - j0); float4 a = float4(0.0f); ulong wb = ulong(j0) * kd, hr = r * kd;
        if constexpr (VEC4) for (ulong c = ulong(tid) << 2u; c < kd; c += ulong(MHCP_NORM_THREADS) << 2u)
            mhcp_acc_inj<true>(a, *(device const float4 *)(hn + hr + c), 0.0f, wi, wb + c, kd, cnt, w_bf);
        else for (ulong c = tid; c < kd; c += MHCP_NORM_THREADS)
            mhcp_acc_inj<false>(a, float4(0.0f), hn[hr + c], wi, wb + c, kd, cnt, w_bf);
        mhcp_flush_inj(a, io, r * ni, j0, cnt, s1, s2, tid, sg, lane, ws);
    }
}

// Fused residual injection, RMSNorm, and optional inject projection.
template <bool GATED, uint MODE, bool INJECT>
static inline void mhcp_post_norm(
    device const float *hyper, device const float *y, device const float *inj, device const uchar *gain,
    device const uchar *wi, device const float *y2, device const float *gate, device float *io,
    device float *hn, device float *nx, uint rows, uint hc, uint hidden, uint ni, float eps,
    float s1, float s2, uint flags, uint tg, uint tid, threadgroup float *ws) {
    uint r = INJECT ? tg : (tg / hc);
    if (r >= rows) return;
    uint h0 = INJECT ? 0u : (tg - r * hc), h1 = INJECT ? hc : (h0 + 1u);
    uint sg = tid >> 5u, lane = tid & 31u, c8 = tid << 3u, cnt0 = INJECT ? min(4u, ni) : 0u;
    bool bf = (flags & 1u) != 0u, w_bf = (flags & 2u) != 0u, ok = c8 < hidden;
    float g_sig = GATED ? mhcp_sigmoid(gate[r]) : 0.0f;
    ulong oy = ulong(r) * hidden, kd = ulong(hc) * hidden;
    float4 y0 = float4(0.0f), y1 = float4(0.0f), acc = float4(0.0f);
    if constexpr (MODE == 0u) if (ok) {
        y0 = *(device const float4 *)(y + oy + c8); y1 = *(device const float4 *)(y + oy + c8 + 4u);
        if constexpr (GATED) {
            y0 = fma(*(device const float4 *)(y2 + oy + c8), g_sig, y0);
            y1 = fma(*(device const float4 *)(y2 + oy + c8 + 4u), g_sig, y1);
        }
    }
    for (uint h = h0; h < h1; h++) {
        float iv = inj[ulong(r) * hc + h], s = 0.0f;
        ulong oh = (ulong(r) * hc + h) * hidden, og = ulong(h) * hidden;
        threadgroup float *wslot = INJECT ? (ws + ((h & 1u) * MHCP_WARPS)) : ws;
        if constexpr (MODE == 0u) {
            float4 o0 = float4(0.0f), o1 = float4(0.0f);
            if (ok) {
                o0 = fma(y0, iv, *(device const float4 *)(hyper + oh + c8));
                o1 = fma(y1, iv, *(device const float4 *)(hyper + oh + c8 + 4u));
                *(device float4 *)(nx + oh + c8) = o0; *(device float4 *)(nx + oh + c8 + 4u) = o1;
                s = dot(o0, o0) + dot(o1, o1);
            }
            float inv = mhcp_inv_fast(s, o0, o1, ok, hidden, eps, wslot, sg, lane);
            if (ok) {
                float4 r0 = o0 * inv, r1 = o1 * inv;
                float4 n0 = fma(r0, load4(gain, og + c8, bf), r0), n1 = fma(r1, load4(gain, og + c8 + 4u, bf), r1);
                *(device float4 *)(hn + oh + c8) = n0; *(device float4 *)(hn + oh + c8 + 4u) = n1;
                if constexpr (INJECT) {
                    mhcp_acc_inj<true>(acc, n0, 0.0f, wi, og + c8, kd, cnt0, w_bf);
                    mhcp_acc_inj<true>(acc, n1, 0.0f, wi, og + c8 + 4u, kd, cnt0, w_bf);
                }
            }
        } else {
            constexpr bool V4 = (MODE == 1u);
            if constexpr (V4) for (ulong c = ulong(tid) << 2u; c < hidden; c += ulong(MHCP_NORM_THREADS) << 2u) {
                float4 yv = *(device const float4 *)(y + oy + c);
                if constexpr (GATED) yv = fma(*(device const float4 *)(y2 + oy + c), g_sig, yv);
                float4 ov = fma(yv, iv, *(device const float4 *)(hyper + oh + c));
                *(device float4 *)(nx + oh + c) = ov; s += dot(ov, ov);
            } else for (ulong c = tid; c < hidden; c += MHCP_NORM_THREADS) {
                float ov = fma(GATED ? fma(y2[oy + c], g_sig, y[oy + c]) : y[oy + c], iv, hyper[oh + c]);
                nx[oh + c] = ov; s += ov * ov;
            }
            float tot = mhcp_group_red<false>(s, wslot, sg, lane);
            float inv = isfinite(tot) ? rsqrt(tot / float(hidden) + eps) : mhcp_inv_buf<V4>(tot, nx, oh, hidden, eps, tid, wslot, sg, lane);
            if constexpr (V4) for (ulong c = ulong(tid) << 2u; c < hidden; c += ulong(MHCP_NORM_THREADS) << 2u) {
                float4 rv = *(device const float4 *)(nx + oh + c) * inv, nv = fma(rv, load4(gain, og + c, bf), rv);
                *(device float4 *)(hn + oh + c) = nv;
                if constexpr (INJECT) mhcp_acc_inj<true>(acc, nv, 0.0f, wi, og + c, kd, cnt0, w_bf);
            } else for (ulong c = tid; c < hidden; c += MHCP_NORM_THREADS) {
                float rv = nx[oh + c] * inv, nv = fma(rv, load1(gain, og + c, bf), rv); hn[oh + c] = nv;
                if constexpr (INJECT) mhcp_acc_inj<false>(acc, float4(0.0f), nv, wi, og + c, kd, cnt0, w_bf);
            }
        }
    }
    if constexpr (INJECT) {
        threadgroup float *wf = ws + 2u * MHCP_WARPS;
        mhcp_flush_inj(acc, io, ulong(r) * ni, 0u, cnt0, s1, s2, tid, sg, lane, wf);
        if (ni > 4u) mhcp_tail_inj<MODE != 2u>(hn, wi, io, r, kd, ni, s1, s2, w_bf, tid, sg, lane, wf);
    }
}

kernel void mhcp_post_gated(
    device const float *hyper [[buffer(0)]], device const float *y [[buffer(1)]], device const float *inj [[buffer(2)]],
    device const float *y2 [[buffer(3)]], device const float *gate [[buffer(4)]], device float *out [[buffer(5)]],
    constant uint &rows [[buffer(6)]], constant uint &hc [[buffer(7)]], constant uint &hidden [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    if ((hidden & 7u) == 0u) {
        uint h8 = hidden >> 3u;
        if (ulong(gid) >= ulong(rows) * h8) return;
        ulong r = ulong(gid) / h8, c8 = ulong(gid) - r * h8, yo = (r * h8 + c8) << 3u; float sg = mhcp_sigmoid(gate[r]);
        float4 y0 = fma(*(device const float4 *)(y2 + yo), sg, *(device const float4 *)(y + yo));
        float4 y1 = fma(*(device const float4 *)(y2 + yo + 4u), sg, *(device const float4 *)(y + yo + 4u));
        for (uint h = 0u; h < hc; h++) {
            ulong o = (r * hc + h) * hidden + (c8 << 3u); float iv = inj[r * hc + h];
            *(device float4 *)(out + o) = fma(y0, iv, *(device const float4 *)(hyper + o));
            *(device float4 *)(out + o + 4u) = fma(y1, iv, *(device const float4 *)(hyper + o + 4u));
        }
        return;
    }
    if (ulong(gid) >= ulong(rows) * hidden) return;
    ulong r = ulong(gid) / hidden, c = ulong(gid) - r * hidden; float yv = fma(y2[gid], mhcp_sigmoid(gate[r]), y[gid]);
    for (uint h = 0u; h < hc; h++) { ulong o = (r * hc + h) * hidden + c; out[o] = fma(yv, inj[r * hc + h], hyper[o]); }
}

#define MHCP_NP(NAME, ...) kernel void NAME(device const float *h [[buffer(0)]], device const float *y [[buffer(1)]], \
    device const float *i [[buffer(2)]], device const uchar *g [[buffer(3)]], device float *hn [[buffer(4)]], \
    device float *nx [[buffer(5)]], constant uint &r [[buffer(6)]], constant uint &hc [[buffer(7)]], \
    constant uint &hd [[buffer(8)]], constant float &ep [[buffer(9)]], constant uint &bf [[buffer(10)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float ws[MHCP_WARPS]; __VA_ARGS__(h, y, i, g, nullptr, nullptr, nullptr, nullptr, hn, nx, r, hc, hd, 0u, ep, 1.0f, 1.0f, bf, tg, tid, ws); }
#define MHCP_NG(NAME, ...) kernel void NAME(device const float *h [[buffer(0)]], device const float *y [[buffer(1)]], \
    device const float *i [[buffer(2)]], device const uchar *g [[buffer(3)]], device const float *y2 [[buffer(4)]], \
    device const float *gt [[buffer(5)]], device float *hn [[buffer(6)]], device float *nx [[buffer(7)]], \
    constant uint &r [[buffer(8)]], constant uint &hc [[buffer(9)]], constant uint &hd [[buffer(10)]], \
    constant float &ep [[buffer(11)]], constant uint &bf [[buffer(12)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float ws[MHCP_WARPS]; __VA_ARGS__(h, y, i, g, nullptr, y2, gt, nullptr, hn, nx, r, hc, hd, 0u, ep, 1.0f, 1.0f, bf, tg, tid, ws); }
#define MHCP_IP(NAME, ...) kernel void NAME(device const float *h [[buffer(0)]], device const float *y [[buffer(1)]], \
    device const float *i [[buffer(2)]], device const uchar *g [[buffer(3)]], device const uchar *w [[buffer(4)]], \
    device float *io [[buffer(5)]], device float *hn [[buffer(6)]], device float *nx [[buffer(7)]], \
    constant uint &r [[buffer(8)]], constant uint &hc [[buffer(9)]], constant uint &hd [[buffer(10)]], \
    constant uint &ni [[buffer(11)]], constant float &ep [[buffer(12)]], constant float &s1 [[buffer(13)]], \
    constant float &s2 [[buffer(14)]], constant uint &fl [[buffer(15)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float ws[MHCP_WARPS * 6u]; __VA_ARGS__(h, y, i, g, w, nullptr, nullptr, io, hn, nx, r, hc, hd, ni, ep, s1, s2, fl, tg, tid, ws); }
#define MHCP_IG(NAME, ...) kernel void NAME(device const float *h [[buffer(0)]], device const float *y [[buffer(1)]], \
    device const float *i [[buffer(2)]], device const uchar *g [[buffer(3)]], device const uchar *w [[buffer(4)]], \
    device const float *y2 [[buffer(5)]], device const float *gt [[buffer(6)]], device float *io [[buffer(7)]], \
    device float *hn [[buffer(8)]], device float *nx [[buffer(9)]], constant uint &r [[buffer(10)]], \
    constant uint &hc [[buffer(11)]], constant uint &hd [[buffer(12)]], constant uint &ni [[buffer(13)]], \
    constant float &ep [[buffer(14)]], constant float &s1 [[buffer(15)]], constant float &s2 [[buffer(16)]], \
    constant uint &fl [[buffer(17)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float ws[MHCP_WARPS * 6u]; __VA_ARGS__(h, y, i, g, w, y2, gt, io, hn, nx, r, hc, hd, ni, ep, s1, s2, fl, tg, tid, ws); }

MHCP_NP(mhcp_post_norm_plain, mhcp_post_norm<false, 0u, false>)
MHCP_NG(mhcp_post_norm_gated, mhcp_post_norm<true, 0u, false>)
MHCP_NP(mhcp_post_norm_vec4_plain, mhcp_post_norm<false, 1u, false>)
MHCP_NG(mhcp_post_norm_vec4_gated, mhcp_post_norm<true, 1u, false>)
MHCP_NP(mhcp_post_norm_scalar_plain, mhcp_post_norm<false, 2u, false>)
MHCP_NG(mhcp_post_norm_scalar_gated, mhcp_post_norm<true, 2u, false>)
MHCP_IP(mhcp_inj_plain, mhcp_post_norm<false, 0u, true>)
MHCP_IG(mhcp_inj_gated, mhcp_post_norm<true, 0u, true>)
MHCP_IP(mhcp_inj_v4_plain, mhcp_post_norm<false, 1u, true>)
MHCP_IG(mhcp_inj_v4_gated, mhcp_post_norm<true, 1u, true>)
MHCP_IP(mhcp_inj_sc_plain, mhcp_post_norm<false, 2u, true>)
MHCP_IG(mhcp_inj_sc_gated, mhcp_post_norm<true, 2u, true>)
