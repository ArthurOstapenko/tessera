// tessera:safe_math
// Native Metal fused sqrt-softplus MoE router for DeepSeek-V4.1.

#include <metal_stdlib>

using namespace metal;

#include <tessera/1/num>

constant constexpr uint DSR_MAX_WARPS = 16u;
constant constexpr uint DSR_MAX_K = 32u;

static inline float dsr_neg_inf() { return as_type<float>(0xff800000u); }

static inline float dsr_round_bf16(float v) {
    return from_bf16(to_bf16(v));
}

static inline float dsr_ld(const device uchar *p, ulong idx, uint bf16) {
    if (bf16 != 0u) return from_bf16(((device const ushort *)p)[idx]);
    return ((device const float *)p)[idx];
}

static inline void dsr_st(device uchar *p, ulong idx, float v, uint bf16) {
    if (bf16 != 0u) ((device ushort *)p)[idx] = to_bf16(v);
    else ((device float *)p)[idx] = v;
}

static inline float dsr_rnd(float v, uint bf16) {
    return (bf16 != 0u) ? dsr_round_bf16(v) : v;
}

static inline uint dsr_ord(float v) {
    uint b = as_type<uint>(v + 0.0f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static inline float dsr_softplus(float x) {
    float most = max(x, -x);
    float e = exp(-most);
    float s = 1.0f + e;
    float l = (s == 1.0f) ? e : precise::log(s) * (e / (s - 1.0f));
    return max(x, 0.0f) + l;
}

static inline float dsr_gm(
    const device uchar *guard_src, uint row, uint bos_token, uint flags, uint tok_off) {
    if (((flags >> 14u) & 1u) == 0u) return 0.0f;
    if (((flags >> 15u) & 1u) != 0u) {
        uint tok = ((device const uint *)guard_src)[ulong(row) + ulong(tok_off)];
        return (tok == bos_token) ? 0.0f : 1.0f;
    }
    return dsr_ld(guard_src, ulong(row), (flags >> 16u) & 1u);
}

static inline void dsr_eval(
    const device uchar *raw, const device uchar *bias_t, const device uchar *bias_v,
    const device uchar *guard, ulong base, uint idx, float inv_temp, float sqrt_up,
    float sqrt_dn, float tm, float vm, float gm, uint flags, float neg_inf,
    thread uint &ord, thread float &sc) {
    float x = dsr_ld(raw, base + ulong(idx), flags & 1u);
    if (inv_temp != 1.0f) x *= inv_temp;
    float sp = dsr_softplus(x);
    float s = sp * sqrt_up;
    sc = (s > 0.0f) ? (sqrt(max(s, 1e-6f)) * sqrt_dn) : 0.0f;
    sc = dsr_rnd(sc, (flags >> 1u) & 1u);
    uint add_bf16 = (flags >> 5u) & 1u;
    float bt = dsr_rnd(sc + dsr_ld(bias_t, ulong(idx), (flags >> 2u) & 1u), add_bf16);
    float v = bt;
    if (((flags >> 10u) & 1u) != 0u) {
        float bv = dsr_rnd(sc + dsr_ld(bias_v, ulong(idx), (flags >> 3u) & 1u), add_bf16);
        uint mul_bf16 = (flags >> 6u) & 1u;
        float pt = dsr_rnd(bt * tm, mul_bf16);
        float pv = dsr_rnd(bv * vm, mul_bf16);
        v = dsr_rnd(pt + pv, (flags >> 7u) & 1u);
    }
    if (((flags >> 14u) & 1u) != 0u) {
        float g = dsr_ld(guard, ulong(idx), (flags >> 17u) & 1u);
        float gp = dsr_rnd(gm * g, (flags >> 18u) & 1u);
        v = dsr_rnd(v + gp, (flags >> 19u) & 1u);
    }
    ord = (v > neg_inf) ? dsr_ord(v) : 0u;
}

kernel void metal_ds41_route(
    device const uchar *raw [[buffer(0)]],
    device const uchar *bias_t [[buffer(1)]],
    device const uchar *bias_v [[buffer(2)]],
    device const uchar *mask [[buffer(3)]],
    device const uchar *guard [[buffer(4)]],
    device const uchar *guard_src [[buffer(5)]],
    device uchar *out_gates [[buffer(6)]],
    device uint *out_ids [[buffer(7)]],
    constant float &inv_temp [[buffer(8)]],
    constant float &sqrt_up [[buffer(9)]],
    constant float &sqrt_dn [[buffer(10)]],
    constant float &route_scale [[buffer(11)]],
    constant uint &rows [[buffer(12)]],
    constant uint &width [[buffer(13)]],
    constant uint &k [[buffer(14)]],
    constant uint &flags [[buffer(15)]],
    constant uint &bos_token [[buffer(16)]],
    constant uint &tok_off [[buffer(17)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]]) {
    threadgroup uint sm_ord[DSR_MAX_WARPS * DSR_MAX_K];
    threadgroup uint sm_idx[DSR_MAX_WARPS * DSR_MAX_K];
    threadgroup float sm_sc[DSR_MAX_WARPS * DSR_MAX_K];
    uint row = tg;
    if (row >= rows) return;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint nwarps = tgsz >> 5u;
    float tm = 1.0f;
    float vm = 0.0f;
    if (((flags >> 10u) & 1u) != 0u) {
        tm = dsr_ld(mask, ulong(row), (flags >> 4u) & 1u);
        vm = dsr_rnd(1.0f - tm, (flags >> 13u) & 1u);
    }
    float gm = dsr_gm(guard_src, row, bos_token, flags, tok_off);
    float neg_inf = dsr_neg_inf();
    ulong base = ulong(row) * ulong(width);
    uint ord = 0u;
    float sc = 0.0f;
    if (tid < width) {
        dsr_eval(raw, bias_t, bias_v, guard, base, tid, inv_temp, sqrt_up, sqrt_dn,
                 tm, vm, gm, flags, neg_inf, ord, sc);
    }
    for (uint p = 0u; p < k; p++) {
        uint m = simd_max(ord);
        uint i = (m != 0u) ? simd_min((ord == m) ? tid : 0xffffffffu) : 0xffffffffu;
        uint wl = (i != 0xffffffffu) ? (i & 31u) : 0u;
        float wsc = (i != 0xffffffffu) ? simd_shuffle(sc, ushort(wl)) : 0.0f;
        if (i != 0xffffffffu && tid == i) ord = 0u;
        if (lane == 0u) {
            uint at = warp * DSR_MAX_K + p;
            sm_ord[at] = m;
            sm_idx[at] = i;
            sm_sc[at] = wsc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp != 0u) return;
    uint pos = 0u;
    uint cur_ord = (lane < nwarps) ? sm_ord[lane * DSR_MAX_K] : 0u;
    uint cur_idx = (lane < nwarps) ? sm_idx[lane * DSR_MAX_K] : 0xffffffffu;
    float cur_sc = (lane < nwarps) ? sm_sc[lane * DSR_MAX_K] : 0.0f;
    float my_sc = 0.0f;
    float ordered_sum = 0.0f;
    uint my_idx = width;
    for (uint p = 0u; p < k; p++) {
        uint m = simd_max(cur_ord);
        uint i = (m != 0u) ? simd_min((cur_ord == m) ? cur_idx : 0xffffffffu) : 0xffffffffu;
        uint wl = (i != 0xffffffffu)
            ? simd_min((cur_idx == i) ? lane : 0xffffffffu)
            : 0xffffffffu;
        float wsc = (wl != 0xffffffffu) ? simd_shuffle(cur_sc, ushort(wl)) : 0.0f;
        bool valid = (i != 0xffffffffu);
        if (valid && lane == wl) {
            pos++;
            if (pos < k) {
                uint at = lane * DSR_MAX_K + pos;
                cur_ord = sm_ord[at];
                cur_idx = sm_idx[at];
                cur_sc = sm_sc[at];
            } else {
                cur_ord = 0u;
                cur_idx = 0xffffffffu;
                cur_sc = 0.0f;
            }
        }
        if (valid) ordered_sum += wsc;
        if (lane == p) {
            my_sc = valid ? wsc : 0.0f;
            my_idx = valid ? i : width;
        }
    }
    if (lane < k) {
        ulong out_base = ulong(row) * ulong(k) + ulong(lane);
        if (((flags >> 12u) & 1u) != 0u) out_ids[out_base] = my_idx;
        float g = (((flags >> 11u) & 1u) != 0u)
            ? ((ordered_sum == 0.0f) ? 0.0f : (my_sc / ordered_sum))
            : my_sc;
        g = dsr_rnd(g, (flags >> 8u) & 1u);
        dsr_st(out_gates, out_base, g * route_scale, (flags >> 9u) & 1u);
    }
}
