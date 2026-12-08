// Zero-shared-memory fused RMSNorm * gate(z) CUDA/HIP kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

#if defined(TESSERA_HIP)
#define NG_W1_THREADS 32
#define NG_W4_THREADS 128
#if defined(NG_WAVES)
#define NG_BOUNDS(TH, MG) __launch_bounds__(TH) __attribute__((amdgpu_waves_per_eu(NG_WAVES, 16)))
#else
#define NG_BOUNDS(TH, MG) __launch_bounds__(TH)
#endif
#define ng_ldg(p) (*(p))
#define ng_ldcs(p) (*(p))
#else
#define NG_BOUNDS(TH, MG) __launch_bounds__(TH, MG)
#define ng_ldg(p) __ldg(p)
#define ng_ldcs(p) __ldcs(p)
#endif

namespace {

TESSERA_FN float ng_warp_reduce(float val) {
#if defined(TESSERA_CUDA)
#pragma unroll
    for (u32 d = 16u; d > 0u; d >>= 1u) val += __shfl_xor_sync(0xffffffffu, val, int(d));
    return val;
#else
    return prim::wave_sum_f32(val);
#endif
}

TESSERA_FN float ng_maxf(float a, float b) { return (a != a || b != b) ? (a + b) : fmaxf(a, b); }

TESSERA_FN float ng_warp_max(float val) {
#pragma unroll
    for (u32 d = 16u; d > 0u; d >>= 1u)
#if defined(TESSERA_CUDA)
        val = ng_maxf(val, __shfl_xor_sync(0xffffffffu, val, int(d)));
#else
        val = ng_maxf(val, prim::wave_xor_f32(val, d));
#endif
    return val;
}

TESSERA_FN float ng_absmax4(float4 v) {
    return ng_maxf(ng_maxf(fabsf(v.x), fabsf(v.y)), ng_maxf(fabsf(v.z), fabsf(v.w)));
}

TESSERA_FN float ng_gate_val(float z, u32 silu) {
    float s = 1.0f / (1.0f + expf(-z));
    return silu != 0u ? (z * s) : s;
}

TESSERA_FN float4 ng_unpack_bf16x4(uint2 p) {
    return make_float4(prim::from_bf16(u16(p.x)), prim::from_bf16(u16(p.x >> 16u)),
                       prim::from_bf16(u16(p.y)), prim::from_bf16(u16(p.y >> 16u)));
}

TESSERA_FN float4 ng_load4(const void* p, u64 off, bool bf16, bool cs = false) {
    if (bf16) {
        auto* q = reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + off);
        return ng_unpack_bf16x4(cs ? ng_ldcs(q) : *q);
    }
    auto* q = reinterpret_cast<const float4*>(static_cast<const float*>(p) + off);
    return cs ? ng_ldcs(q) : *q;
}

TESSERA_FN float4 ng_load_w4(const void* w, u32 col, bool bf16) {
    if (bf16) return ng_unpack_bf16x4(ng_ldg(reinterpret_cast<const uint2*>(static_cast<const u16*>(w) + col)));
    return ng_ldg(reinterpret_cast<const float4*>(static_cast<const float*>(w) + col));
}

TESSERA_FN void ng_store4(void* p, u64 off, float4 v, bool bf16) {
    if (bf16) {
        *reinterpret_cast<uint2*>(static_cast<u16*>(p) + off) =
            make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
    } else {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + off) = v;
    }
}

TESSERA_FN float4 ng_apply4(float4 xv, float4 wv, float4 zv, float inv, u32 silu) {
    return make_float4(((xv.x * inv) * wv.x) * ng_gate_val(zv.x, silu),
                       ((xv.y * inv) * wv.y) * ng_gate_val(zv.y, silu),
                       ((xv.z * inv) * wv.z) * ng_gate_val(zv.z, silu),
                       ((xv.w * inv) * wv.w) * ng_gate_val(zv.w, silu));
}

TESSERA_FN float ng_ss4(float4 v, float s) {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s))));
}
TESSERA_FN float4 ng_div4(float4 v, float a) { return make_float4(v.x / a, v.y / a, v.z / a, v.w / a); }

template <typename MaxFn, typename Ss2Fn>
TESSERA_FN float ng_rms_inv(float ss, float inv_w, float eps, float& pre, MaxFn max_fn, Ss2Fn ss2_fn) {
    float mean_sq = ng_warp_reduce(ss) * inv_w + eps;
    pre = 0.0f;
    if (isfinite(mean_sq) && mean_sq > 1e-30f) return rsqrtf(mean_sq);
    float amax = ng_warp_max(max_fn());
    if (amax > 0.0f && isfinite(amax)) {
        pre = amax;
        return rsqrtf(ng_warp_reduce(ss2_fn(amax)) * inv_w + (eps / amax) / amax);
    }
    return rsqrtf(mean_sq);
}

template <u32 BLOCK_WARPS>
TESSERA_FN void ng_run_row(
    const void* __restrict__ x, const void* __restrict__ w, const void* __restrict__ z,
    void* __restrict__ out, float eps, u32 rows, u32 width, u32 act_silu,
    bool x_bf16, bool w_bf16, bool z_bf16, bool o_bf16) {
    u32 row = blockIdx.x * BLOCK_WARPS + (threadIdx.x >> 5u);
    if (row >= rows) return;
    u32 lane = threadIdx.x & 31u;
    u64 base = u64(row) * u64(width);
    float inv_w = 1.0f / static_cast<float>(width), pre = 0.0f;

    if (width == 128u) {
        u32 col = lane << 2u;
        float4 xv = ng_load4(x, base + col, x_bf16, true), zv = ng_load4(z, base + col, z_bf16, true);
        float4 wv = ng_load_w4(w, col, w_bf16);
        float inv = ng_rms_inv(ng_ss4(xv, 0.0f), inv_w, eps, pre, [&] { return ng_absmax4(xv); },
                               [&](float a) { xv = ng_div4(xv, a); return ng_ss4(xv, 0.0f); });
        ng_store4(out, base + col, ng_apply4(xv, wv, zv, inv, act_silu), o_bf16);
        return;
    }

    float ss = 0.0f;
    for (u32 c = lane << 2u; c < width; c += 128u) ss = ng_ss4(ng_load4(x, base + c, x_bf16), ss);
    float inv = ng_rms_inv(
        ss, inv_w, eps, pre,
        [&] { float m = 0.0f; for (u32 c = lane << 2u; c < width; c += 128u) m = ng_maxf(m, ng_absmax4(ng_load4(x, base + c, x_bf16))); return m; },
        [&](float a) { float s2 = 0.0f; for (u32 c = lane << 2u; c < width; c += 128u) s2 = ng_ss4(ng_div4(ng_load4(x, base + c, x_bf16), a), s2); return s2; });
    for (u32 c = lane << 2u; c < width; c += 128u) {
        float4 xv = ng_load4(x, base + c, x_bf16);
        if (pre != 0.0f) xv = ng_div4(xv, pre);
        ng_store4(out, base + c, ng_apply4(xv, ng_load_w4(w, c, w_bf16), ng_load4(z, base + c, z_bf16, true), inv, act_silu), o_bf16);
    }
}

#if defined(TESSERA_CUDA)
TESSERA_FN float4 ng_post_eval4(
    const void* __restrict__ scan, const void* __restrict__ x, const void* __restrict__ d,
    const void* __restrict__ g, u64 base, u32 g0, u32 col, u32 head_dim, u32 hd_shift, u32 flags) {
    float4 yv = ng_load4(scan, base + col, (flags & 16u) != 0u, true);
    if ((flags & 4u) != 0u) {
        float4 xv = ng_load4(x, base + col, (flags & 32u) != 0u, true);
        u32 hi = hd_shift != 0u ? ((g0 + col) >> hd_shift) : ((g0 + col) / head_dim);
        float dv = (flags & 8u) != 0u ? prim::from_bf16(static_cast<const u16*>(d)[hi])
                                      : __ldg(static_cast<const float*>(d) + hi);
        yv = make_float4(fmaf(xv.x, dv, yv.x), fmaf(xv.y, dv, yv.y), fmaf(xv.z, dv, yv.z), fmaf(xv.w, dv, yv.w));
    }
    float4 gv = ng_load4(g, base + col, (flags & 64u) != 0u, true);
    u32 silu = flags & 1u;
    return make_float4(yv.x * ng_gate_val(gv.x, silu), yv.y * ng_gate_val(gv.y, silu),
                       yv.z * ng_gate_val(gv.z, silu), yv.w * ng_gate_val(gv.w, silu));
}

template <u32 BLOCK_WARPS>
TESSERA_FN void ng_post_row(
    const void* __restrict__ scan, const void* __restrict__ x, const void* __restrict__ d,
    const void* __restrict__ g, const void* __restrict__ w, void* __restrict__ out,
    float eps, u32 rows, u32 groups, u32 width, u32 head_dim, u32 flags) {
    u32 gid = blockIdx.x * BLOCK_WARPS + (threadIdx.x >> 5u);
    if (gid >= rows * groups) return;
    u32 lane = threadIdx.x & 31u, row = gid / groups, grp = gid % groups;
    u32 g0 = grp * width, hd_shift = ((head_dim & (head_dim - 1u)) == 0u) ? (31u - __clz(head_dim)) : 0u;
    u64 base = u64(row) * (u64(groups) * u64(width)) + u64(g0);
    bool wb = (flags & 2u) != 0u, ob = (flags & 128u) != 0u;
    float inv_w = 1.0f / static_cast<float>(width), pre = 0.0f;
    auto ev = [&](u32 c) { return ng_post_eval4(scan, x, d, g, base, g0, c, head_dim, hd_shift, flags); };
    auto put = [&](u32 c, float4 v, float inv) {
        float4 wv = ng_load_w4(w, g0 + c, wb);
        ng_store4(out, base + c, make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w), ob);
    };

    if (width <= 512u) {
        float4 buf[4];
        float ss = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < 4u; t++) {
            u32 c = (t << 7u) + (lane << 2u);
            if (c < width) { buf[t] = ev(c); ss = ng_ss4(buf[t], ss); }
        }
        float inv = ng_rms_inv(
            ss, inv_w, eps, pre,
            [&] { float m = 0.0f; for (u32 t = 0u; t < 4u; t++) if (((t << 7u) + (lane << 2u)) < width) m = ng_maxf(m, ng_absmax4(buf[t])); return m; },
            [&](float a) { float s2 = 0.0f; for (u32 t = 0u; t < 4u; t++) if (((t << 7u) + (lane << 2u)) < width) { buf[t] = ng_div4(buf[t], a); s2 = ng_ss4(buf[t], s2); } return s2; });
#pragma unroll
        for (u32 t = 0u; t < 4u; t++) if (((t << 7u) + (lane << 2u)) < width) put((t << 7u) + (lane << 2u), buf[t], inv);
        return;
    }

    float ss = 0.0f;
    for (u32 c = lane << 2u; c < width; c += 128u) ss = ng_ss4(ev(c), ss);
    float inv = ng_rms_inv(
        ss, inv_w, eps, pre,
        [&] { float m = 0.0f; for (u32 c = lane << 2u; c < width; c += 128u) m = ng_maxf(m, ng_absmax4(ev(c))); return m; },
        [&](float a) { float s2 = 0.0f; for (u32 c = lane << 2u; c < width; c += 128u) s2 = ng_ss4(ng_div4(ev(c), a), s2); return s2; });
    for (u32 c = lane << 2u; c < width; c += 128u) {
        float4 v = ev(c);
        put(c, pre != 0.0f ? ng_div4(v, pre) : v, inv);
    }
}
#endif

}  // namespace

#define NG_ENTRY(NAME, WARPS, TH, MG, XB, WB, ZB, OB)                                              \
    extern "C" __global__ NG_BOUNDS(TH, MG) void NAME(                                             \
        const void* x, const void* w, const void* z, void* out, float eps, u32 rows, u32 width,    \
        u32 mode) {                                                                                \
        ng_run_row<WARPS>(x, w, z, out, eps, rows, width, mode & 1u, XB, WB, ZB, OB);              \
    }

NG_ENTRY(ng_w1_f32, 1u, NG_W1_THREADS, NG_W1_MIN_GROUPS, false, false, false, false)
NG_ENTRY(ng_w1_wbf16, 1u, NG_W1_THREADS, NG_W1_MIN_GROUPS, false, true, false, false)
NG_ENTRY(ng_w1_bf16, 1u, NG_W1_THREADS, NG_W1_MIN_GROUPS, true, true, true, true)
NG_ENTRY(ng_w1_mixed, 1u, NG_W1_THREADS, NG_W1_MIN_GROUPS, (mode & 2u) != 0u, (mode & 4u) != 0u,
         (mode & 8u) != 0u, (mode & 16u) != 0u)
NG_ENTRY(ng_w4_f32, 4u, NG_W4_THREADS, NG_W4_MIN_GROUPS, false, false, false, false)
NG_ENTRY(ng_w4_wbf16, 4u, NG_W4_THREADS, NG_W4_MIN_GROUPS, false, true, false, false)
NG_ENTRY(ng_w4_bf16, 4u, NG_W4_THREADS, NG_W4_MIN_GROUPS, true, true, true, true)
NG_ENTRY(ng_w4_mixed, 4u, NG_W4_THREADS, NG_W4_MIN_GROUPS, (mode & 2u) != 0u, (mode & 4u) != 0u,
         (mode & 8u) != 0u, (mode & 16u) != 0u)

#if defined(TESSERA_CUDA)
#define NG_POST_ENTRY(NAME, WARPS, TH, MG)                                                         \
    extern "C" __global__ NG_BOUNDS(TH, MG) void NAME(                                             \
        const void* scan, const void* x, const void* d, const void* g, const void* w, void* out,   \
        float eps, u32 rows, u32 groups, u32 width, u32 head_dim, u32 flags) {                     \
        TESSERA_PDL();                                                                             \
        ng_post_row<WARPS>(scan, x, d, g, w, out, eps, rows, groups, width, head_dim, flags);      \
    }
NG_POST_ENTRY(ng_post_w1, 1u, NG_W1_THREADS, NG_W1_MIN_GROUPS)
NG_POST_ENTRY(ng_post_w4, 4u, NG_W4_THREADS, NG_W4_MIN_GROUPS)
#undef NG_POST_ENTRY
#endif

#undef NG_ENTRY
#undef NG_BOUNDS
#undef ng_ldg

#endif
