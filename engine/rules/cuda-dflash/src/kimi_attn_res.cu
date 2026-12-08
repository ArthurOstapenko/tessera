// Fused weighted-RMS depth attention residual and output RMSNorm kernel.

#include <tessera/1/core>

#if defined(TESSERA_CUDA)

#ifndef KAR_WARPS
#define KAR_WARPS 16u
#endif
#ifndef KAR_TRIPS
#define KAR_TRIPS 4u
#endif
#ifndef KAR_MIN_GROUPS
#define KAR_MIN_GROUPS 1u
#endif

#if KAR_MIN_GROUPS > 0 && (KAR_WARPS * KAR_MIN_GROUPS <= 32u)
#define KAR_BOUNDS __launch_bounds__(KAR_WARPS * 32u, KAR_MIN_GROUPS)
#else
#define KAR_BOUNDS __launch_bounds__(KAR_WARPS * 32u)
#endif

namespace {

using namespace tessera;

constexpr u32 KAR_TH = KAR_WARPS * 32u;
constexpr u32 KAR_F_JOINED_BF16 = 1u << 0u;
constexpr u32 KAR_F_LAST_BF16 = 1u << 1u;
constexpr u32 KAR_F_RNORM_BF16 = 1u << 2u;
constexpr u32 KAR_F_PROJ_BF16 = 1u << 3u;
constexpr u32 KAR_F_ONORM_BF16 = 1u << 4u;
constexpr u32 KAR_F_OUT_BF16 = 1u << 5u;
constexpr u32 KAR_F_HAS_ONORM = 1u << 6u;

TESSERA_FN float kar_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

TESSERA_FN float kar_dot4(float4 a, float4 b) {
    return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x)));
}

TESSERA_FN float4 kar_mul4(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

TESSERA_FN float4 kar_scale4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

TESSERA_FN float4 kar_fma4(float4 a, float s, float4 c) {
    return make_float4(fmaf(a.x, s, c.x), fmaf(a.y, s, c.y), fmaf(a.z, s, c.z), fmaf(a.w, s, c.w));
}

TESSERA_FN bool kar_w_ok(float w) {
    float a = fabsf(w);
    return isfinite(w) && (a == 0.0f || (a >= 1e-12f && a <= 1e12f));
}

TESSERA_FN bool kar_w4_ok(float4 w) {
    return kar_w_ok(w.x) && kar_w_ok(w.y) && kar_w_ok(w.z) && kar_w_ok(w.w);
}

TESSERA_FN float4 kar_unpack_bf16x4(uint2 packed) {
    return make_float4(
        prim::from_bf16(u16(packed.x)),
        prim::from_bf16(u16(packed.x >> 16u)),
        prim::from_bf16(u16(packed.y)),
        prim::from_bf16(u16(packed.y >> 16u)));
}

TESSERA_FN float4 kar_load4(const void* p, u64 off, bool bf16) {
    if (bf16) {
        return kar_unpack_bf16x4(*reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + off));
    }
    return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + off);
}

TESSERA_FN float4 kar_load_w4(const void* p, u32 col, bool bf16) {
    if (bf16) {
        return kar_unpack_bf16x4(
            __ldg(reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + col)));
    }
    return __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(p) + col));
}

TESSERA_FN void kar_store4(void* p, u64 off, float4 v, bool bf16) {
    if (bf16) {
        uint2 pk = make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
        asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                     :: "l"(static_cast<u16*>(p) + off), "r"(pk.x), "r"(pk.y)
                     : "memory");
    } else {
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(static_cast<float*>(p) + off), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                     : "memory");
    }
}

TESSERA_FN float kar_block_sum(float v, u32 sg, u32 lane, float (&rms_red)[KAR_WARPS]) {
    v = kar_warp_sum(v);
    if (lane == 0u) rms_red[sg] = v;
    prim::block_sync();
    float tot = 0.0f;
#pragma unroll
    for (u32 w = 0u; w < KAR_WARPS; w++) tot += rms_red[w];
    prim::block_sync();
    return tot;
}

TESSERA_FN bool kar_score_needs_fallback(
    bool w_bad, float dot, float sq, float inv_w, float eps) {
    if (w_bad || !isfinite(dot) || !isfinite(sq) || sq == 0.0f) return true;
    float var = sq * inv_w + eps;
    if (!isfinite(var) || var < 1e-8f || var > 1e8f) return true;
    float s = dot * rsqrtf(var);
    return !isfinite(s) || fabsf(dot) < 1e-12f || fabsf(dot) > 1e12f;
}

__device__ __noinline__ void kar_recompute_norm_first(
    const void* src,
    u64 base,
    const void* res_norm,
    const void* res_proj,
    u32 width,
    u32 tid,
    u32 sg,
    u32 lane,
    float inv_w,
    float eps,
    bool src_bf16,
    bool rn_bf16,
    bool rp_bf16,
    float (&rms_red)[KAR_WARPS],
    float& out_score) {
    float sq = 0.0f;
    for (u32 c = tid * 4u; c < width; c += KAR_TH * 4u) {
        float4 v = kar_load4(src, base + c, src_bf16);
        sq += kar_dot4(v, v);
    }
    float tot_sq = kar_block_sum(sq, sg, lane, rms_red);
    float inv_r = rsqrtf(tot_sq * inv_w + eps);
    float dot = 0.0f;
    for (u32 c = tid * 4u; c < width; c += KAR_TH * 4u) {
        float4 v = kar_scale4(kar_load4(src, base + c, src_bf16), inv_r);
        float4 rn = kar_load_w4(res_norm, c, rn_bf16);
        float4 rp = kar_load_w4(res_proj, c, rp_bf16);
        dot += kar_dot4(kar_mul4(v, rn), rp);
    }
    float tot_dot = kar_block_sum(dot, sg, lane, rms_red);
    if (tid == 0u) out_score = tot_dot;
}

TESSERA_FN void kar_warp_softmax(u32 lane, float sc, bool active, float (&s_wt)[32]) {
    float mx = sc;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_xor_sync(0xffffffffu, mx, off);
        if (o > mx) mx = o;
    }
    float e = active ? expf(sc - mx) : 0.0f;
    float sm = kar_warp_sum(e);
    if (active) s_wt[lane] = e * (1.0f / sm);
}

TESSERA_FN void kar_finish_scores(
    const void* joined,
    const void* last,
    u64 j_row,
    u64 l_base,
    const void* res_norm,
    const void* res_proj,
    u32 prev,
    u32 width,
    u32 tid,
    u32 sg,
    u32 lane,
    float inv_w,
    float eps,
    u32 flags,
    const float (&red_dot)[KAR_WARPS][32],
    const float (&red_sq)[KAR_WARPS][32],
    float (&rms_red)[KAR_WARPS],
    float (&s_wt)[32],
    u32& s_bad_mask,
    u32 w_bad) {
    u32 depth = prev + 1u;
    if (sg == 0u) {
        bool active = (lane < depth);
        float sc = -3.402823466e38f;
        bool need_fb = false;
        if (active) {
            float dot = 0.0f;
            float sq = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < KAR_WARPS; w++) {
                dot += red_dot[w][lane];
                sq += red_sq[w][lane];
            }
            need_fb = kar_score_needs_fallback(w_bad != 0u, dot, sq, inv_w, eps);
            if (!need_fb) {
                sc = dot * rsqrtf(sq * inv_w + eps);
                s_wt[lane] = sc;
            }
        }
        u32 mask = __ballot_sync(0xffffffffu, need_fb);
        if (lane == 0u) s_bad_mask = mask;
        if (mask == 0u) kar_warp_softmax(lane, sc, active, s_wt);
    }
    prim::block_sync();
    u32 mask = s_bad_mask;
    if (mask != 0u) {
        bool j_bf16 = (flags & KAR_F_JOINED_BF16) != 0u;
        bool l_bf16 = (flags & KAR_F_LAST_BF16) != 0u;
        bool rn_bf16 = (flags & KAR_F_RNORM_BF16) != 0u;
        bool rp_bf16 = (flags & KAR_F_PROJ_BF16) != 0u;
        for (u32 d = 0u; d < depth; d++) {
            if ((mask & (1u << d)) == 0u) continue;
            const void* src = (d == prev) ? last : joined;
            u64 base = (d == prev) ? l_base : (j_row + u64(d) * u64(width));
            bool s_bf16 = (d == prev) ? l_bf16 : j_bf16;
            kar_recompute_norm_first(
                src, base, res_norm, res_proj, width, tid, sg, lane, inv_w, eps, s_bf16, rn_bf16,
                rp_bf16, rms_red, s_wt[d]);
            prim::block_sync();
        }
        if (sg == 0u) {
            bool active = (lane < depth);
            float sc = active ? s_wt[lane] : -3.402823466e38f;
            kar_warp_softmax(lane, sc, active, s_wt);
        }
        prim::block_sync();
    }
}

TESSERA_FN void kar_emit_trips(
    float4 (&ov)[KAR_TRIPS],
    const void* out_norm,
    void* out,
    u64 l_base,
    u32 width,
    u32 tid,
    u32 sg,
    u32 lane,
    float inv_w,
    float out_eps,
    u32 flags,
    float (&rms_red)[KAR_WARPS]) {
    bool o_bf16 = (flags & KAR_F_OUT_BF16) != 0u;
    if ((flags & KAR_F_HAS_ONORM) != 0u) {
        bool on_bf16 = (flags & KAR_F_ONORM_BF16) != 0u;
        float osq = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < KAR_TRIPS; t++) {
            u32 c = (tid + t * KAR_TH) * 4u;
            if (c < width) osq += kar_dot4(ov[t], ov[t]);
        }
        float tot_sq = kar_block_sum(osq, sg, lane, rms_red);
        float inv_o = rsqrtf(tot_sq * inv_w + out_eps);
#pragma unroll
        for (u32 t = 0u; t < KAR_TRIPS; t++) {
            u32 c = (tid + t * KAR_TH) * 4u;
            if (c < width) {
                float4 ow = kar_load_w4(out_norm, c, on_bf16);
                float4 nv = kar_mul4(kar_scale4(ov[t], inv_o), ow);
                kar_store4(out, l_base + c, nv, o_bf16);
            }
        }
    } else {
#pragma unroll
        for (u32 t = 0u; t < KAR_TRIPS; t++) {
            u32 c = (tid + t * KAR_TH) * 4u;
            if (c < width) kar_store4(out, l_base + c, ov[t], o_bf16);
        }
    }
}

template <bool F32_IO>
TESSERA_FN float4 kar_load4_t(const void* p, u64 off, bool bf16) {
    if constexpr (F32_IO) {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + off);
    } else {
        return kar_load4(p, off, bf16);
    }
}

template <bool F32_IO>
TESSERA_FN void kar_mix_reg(
    const void* joined,
    const void* last,
    const void* res_norm,
    const void* res_proj,
    const void* out_norm,
    void* out,
    u64 j_row,
    u64 l_base,
    u32 prev,
    u32 width,
    u32 tid,
    u32 sg,
    u32 lane,
    float inv_w,
    float res_eps,
    float out_eps,
    u32 flags,
    bool j_bf16,
    bool l_bf16,
    float (&red_dot)[KAR_WARPS][32],
    float (&red_sq)[KAR_WARPS][32],
    float (&rms_red)[KAR_WARPS],
    float (&s_wt)[32],
    u32& s_bad_mask,
    u32& s_w_bad) {
    {
        float4 gp[KAR_TRIPS];
        bool rn_bf16 = (flags & KAR_F_RNORM_BF16) != 0u;
        bool rp_bf16 = (flags & KAR_F_PROJ_BF16) != 0u;
        bool lane_ok = true;
        float p_dot = 0.0f;
        float p_sq = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < KAR_TRIPS; t++) {
            u32 c = (tid + t * KAR_TH) * 4u;
            if (c < width) {
                float4 rn = kar_load_w4(res_norm, c, rn_bf16);
                float4 rp = kar_load_w4(res_proj, c, rp_bf16);
                lane_ok = lane_ok && kar_w4_ok(rn) && kar_w4_ok(rp);
                float4 wv = kar_mul4(rn, rp);
                gp[t] = wv;
                float4 pv = kar_load4_t<F32_IO>(last, l_base + c, l_bf16);
                p_dot += kar_dot4(pv, wv);
                p_sq += kar_dot4(pv, pv);
            } else {
                gp[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (__any_sync(0xffffffffu, !lane_ok) && lane == 0u) atomicOr(&s_w_bad, 1u);
        p_dot = kar_warp_sum(p_dot);
        p_sq = kar_warp_sum(p_sq);
        if (lane == 0u) {
            red_dot[sg][prev] = p_dot;
            red_sq[sg][prev] = p_sq;
        }
        for (u32 d = 0u; d < prev; d++) {
            u64 j_off = j_row + u64(d) * u64(width);
            float d_dot = 0.0f;
            float d_sq = 0.0f;
#pragma unroll
            for (u32 t = 0u; t < KAR_TRIPS; t++) {
                u32 c = (tid + t * KAR_TH) * 4u;
                if (c < width) {
                    float4 jv = kar_load4_t<F32_IO>(joined, j_off + c, j_bf16);
                    d_dot += kar_dot4(jv, gp[t]);
                    d_sq += kar_dot4(jv, jv);
                }
            }
            d_dot = kar_warp_sum(d_dot);
            d_sq = kar_warp_sum(d_sq);
            if (lane == 0u) {
                red_dot[sg][d] = d_dot;
                red_sq[sg][d] = d_sq;
            }
        }
    }
    prim::block_sync();
    kar_finish_scores(
        joined, last, j_row, l_base, res_norm, res_proj, prev, width, tid, sg, lane, inv_w,
        res_eps, flags, red_dot, red_sq, rms_red, s_wt, s_bad_mask, s_w_bad);
    float4 ov[KAR_TRIPS];
    float wp = s_wt[prev];
#pragma unroll
    for (u32 t = 0u; t < KAR_TRIPS; t++) {
        u32 c = (tid + t * KAR_TH) * 4u;
        if (c < width) {
            ov[t] = kar_scale4(kar_load4_t<F32_IO>(last, l_base + c, l_bf16), wp);
        } else {
            ov[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    for (u32 d = 0u; d < prev; d++) {
        u64 j_off = j_row + u64(d) * u64(width);
        float wd = s_wt[d];
#pragma unroll
        for (u32 t = 0u; t < KAR_TRIPS; t++) {
            u32 c = (tid + t * KAR_TH) * 4u;
            if (c < width) {
                float4 jv = kar_load4_t<F32_IO>(joined, j_off + c, j_bf16);
                ov[t] = kar_fma4(jv, wd, ov[t]);
            }
        }
    }
    kar_emit_trips(ov, out_norm, out, l_base, width, tid, sg, lane, inv_w, out_eps, flags, rms_red);
}

}  // namespace

extern "C" __global__ KAR_BOUNDS void kar_mix(
    const void* __restrict__ joined,
    const void* __restrict__ last,
    const void* __restrict__ res_norm,
    const void* __restrict__ res_proj,
    const void* __restrict__ out_norm,
    void* __restrict__ out,
    tessera::u32 rows,
    tessera::u32 prev,
    tessera::u32 width,
    float res_eps,
    float out_eps,
    tessera::u32 flags) {
    using namespace tessera;
    TESSERA_PDL();
    u32 row = blockIdx.x;
    if (row >= rows) return;

    u32 tid = threadIdx.x;
    u32 sg = tid >> 5u;
    u32 lane = tid & 31u;

    u64 l_base = u64(row) * u64(width);
    u64 j_row = u64(row) * u64(prev) * u64(width);
    float inv_w = 1.0f / float(width);
    bool j_bf16 = (flags & KAR_F_JOINED_BF16) != 0u;
    bool l_bf16 = (flags & KAR_F_LAST_BF16) != 0u;

    __shared__ float red_dot[KAR_WARPS][32];
    __shared__ float red_sq[KAR_WARPS][32];
    __shared__ float rms_red[KAR_WARPS];
    __shared__ float s_wt[32];
    __shared__ u32 s_bad_mask;
    __shared__ u32 s_w_bad;
    if (tid == 0u) s_w_bad = 0u;
    prim::block_sync();

    if (width <= KAR_TH * 4u * KAR_TRIPS) {
        if (!j_bf16 && !l_bf16) {
            kar_mix_reg<true>(
                joined, last, res_norm, res_proj, out_norm, out, j_row, l_base, prev, width, tid,
                sg, lane, inv_w, res_eps, out_eps, flags, false, false, red_dot, red_sq, rms_red,
                s_wt, s_bad_mask, s_w_bad);
        } else {
            kar_mix_reg<false>(
                joined, last, res_norm, res_proj, out_norm, out, j_row, l_base, prev, width, tid,
                sg, lane, inv_w, res_eps, out_eps, flags, j_bf16, l_bf16, red_dot, red_sq, rms_red,
                s_wt, s_bad_mask, s_w_bad);
        }
        return;
    }

    // Streaming fallback for widths larger than the register cache.
    bool rn_bf16 = (flags & KAR_F_RNORM_BF16) != 0u;
    bool rp_bf16 = (flags & KAR_F_PROJ_BF16) != 0u;
    bool on_bf16 = (flags & KAR_F_ONORM_BF16) != 0u;
    bool o_bf16 = (flags & KAR_F_OUT_BF16) != 0u;
    bool has_onorm = (flags & KAR_F_HAS_ONORM) != 0u;
    for (u32 d = 0u; d < prev; d++) {
        u64 j_off = j_row + u64(d) * u64(width);
        float d_dot = 0.0f;
        float d_sq = 0.0f;
        for (u32 c = tid * 4u; c < width; c += KAR_TH * 4u) {
            float4 rn = kar_load_w4(res_norm, c, rn_bf16);
            float4 rp = kar_load_w4(res_proj, c, rp_bf16);
            float4 jv = kar_load4(joined, j_off + c, j_bf16);
            d_dot += kar_dot4(kar_mul4(jv, rn), rp);
            d_sq += kar_dot4(jv, jv);
        }
        d_dot = kar_warp_sum(d_dot);
        d_sq = kar_warp_sum(d_sq);
        if (lane == 0u) {
            red_dot[sg][d] = d_dot;
            red_sq[sg][d] = d_sq;
        }
    }
    {
        float p_dot = 0.0f;
        float p_sq = 0.0f;
        bool lane_ok = true;
        for (u32 c = tid * 4u; c < width; c += KAR_TH * 4u) {
            float4 rn = kar_load_w4(res_norm, c, rn_bf16);
            float4 rp = kar_load_w4(res_proj, c, rp_bf16);
            lane_ok = lane_ok && kar_w4_ok(rn) && kar_w4_ok(rp);
            float4 pv = kar_load4(last, l_base + c, l_bf16);
            p_dot += kar_dot4(kar_mul4(pv, rn), rp);
            p_sq += kar_dot4(pv, pv);
        }
        if (__any_sync(0xffffffffu, !lane_ok) && lane == 0u) atomicOr(&s_w_bad, 1u);
        p_dot = kar_warp_sum(p_dot);
        p_sq = kar_warp_sum(p_sq);
        if (lane == 0u) {
            red_dot[sg][prev] = p_dot;
            red_sq[sg][prev] = p_sq;
        }
    }
    prim::block_sync();
    kar_finish_scores(
        joined, last, j_row, l_base, res_norm, res_proj, prev, width, tid, sg, lane, inv_w,
        res_eps, flags, red_dot, red_sq, rms_red, s_wt, s_bad_mask, s_w_bad);

    if (has_onorm) {
        float osq = 0.0f;
        for (u32 c = tid * 4u; c < width; c += KAR_TH * 4u) {
            float4 acc = kar_scale4(kar_load4(last, l_base + c, l_bf16), s_wt[prev]);
            for (u32 d = 0u; d < prev; d++) {
                float4 jv = kar_load4(joined, j_row + u64(d) * u64(width) + c, j_bf16);
                acc = kar_fma4(jv, s_wt[d], acc);
            }
            osq += kar_dot4(acc, acc);
        }
        float tot_sq = kar_block_sum(osq, sg, lane, rms_red);
        float inv_o = rsqrtf(tot_sq * inv_w + out_eps);
        for (u32 c = tid * 4u; c < width; c += KAR_TH * 4u) {
            float4 acc = kar_scale4(kar_load4(last, l_base + c, l_bf16), s_wt[prev]);
            for (u32 d = 0u; d < prev; d++) {
                float4 jv = kar_load4(joined, j_row + u64(d) * u64(width) + c, j_bf16);
                acc = kar_fma4(jv, s_wt[d], acc);
            }
            float4 ow = kar_load_w4(out_norm, c, on_bf16);
            kar_store4(out, l_base + c, kar_mul4(kar_scale4(acc, inv_o), ow), o_bf16);
        }
    } else {
        for (u32 c = tid * 4u; c < width; c += KAR_TH * 4u) {
            float4 acc = kar_scale4(kar_load4(last, l_base + c, l_bf16), s_wt[prev]);
            for (u32 d = 0u; d < prev; d++) {
                float4 jv = kar_load4(joined, j_row + u64(d) * u64(width) + c, j_bf16);
                acc = kar_fma4(jv, s_wt[d], acc);
            }
            kar_store4(out, l_base + c, acc, o_bf16);
        }
    }
}

#endif
