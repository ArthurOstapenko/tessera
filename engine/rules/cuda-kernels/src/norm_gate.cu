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
    for (u32 delta = 16u; delta > 0u; delta >>= 1u) {
        val += __shfl_xor_sync(0xffffffffu, val, static_cast<int>(delta));
    }
    return val;
#else
    return prim::wave_sum_f32(val);
#endif
}

TESSERA_FN float ng_maxf(float a, float b) {
    return (a != a || b != b) ? (a + b) : fmaxf(a, b);
}

TESSERA_FN float ng_warp_max(float val) {
#pragma unroll
    for (u32 delta = 16u; delta > 0u; delta >>= 1u) {
#if defined(TESSERA_CUDA)
        val = ng_maxf(val, __shfl_xor_sync(0xffffffffu, val, static_cast<int>(delta)));
#else
        val = ng_maxf(val, prim::wave_xor_f32(val, delta));
#endif
    }
    return val;
}

TESSERA_FN float ng_absmax4(float4 v) {
    return ng_maxf(ng_maxf(fabsf(v.x), fabsf(v.y)), ng_maxf(fabsf(v.z), fabsf(v.w)));
}

TESSERA_FN float ng_gate_val(float z, u32 act_silu) {
    float sig = 1.0f / (1.0f + expf(-z));
    return act_silu != 0u ? (z * sig) : sig;
}

TESSERA_FN float4 ng_unpack_bf16x4(uint2 packed) {
    return make_float4(
        prim::from_bf16(u16(packed.x)),
        prim::from_bf16(u16(packed.x >> 16u)),
        prim::from_bf16(u16(packed.y)),
        prim::from_bf16(u16(packed.y >> 16u)));
}

TESSERA_FN float4 ng_load4(const void* p, u64 off, bool bf16, bool cs = false) {
    if (bf16) {
        return ng_unpack_bf16x4(cs ? ng_ldcs(reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + off)) : *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + off));
    }
    return cs ? ng_ldcs(reinterpret_cast<const float4*>(static_cast<const float*>(p) + off)) : *reinterpret_cast<const float4*>(static_cast<const float*>(p) + off);
}

TESSERA_FN float4 ng_load_w4(const void* w, u32 col, bool bf16) {
    if (bf16) {
        return ng_unpack_bf16x4(ng_ldg(reinterpret_cast<const uint2*>(static_cast<const u16*>(w) + col)));
    }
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

TESSERA_FN float4 ng_apply4(float4 xv, float4 wv, float4 zv, float inv, u32 act_silu) {
    return make_float4(
        ((xv.x * inv) * wv.x) * ng_gate_val(zv.x, act_silu),
        ((xv.y * inv) * wv.y) * ng_gate_val(zv.y, act_silu),
        ((xv.z * inv) * wv.z) * ng_gate_val(zv.z, act_silu),
        ((xv.w * inv) * wv.w) * ng_gate_val(zv.w, act_silu));
}

template <u32 BLOCK_WARPS>
TESSERA_FN void ng_run_row(
    const void* __restrict__ x,
    const void* __restrict__ w,
    const void* __restrict__ z,
    void* __restrict__ out,
    float eps,
    u32 rows,
    u32 width,
    u32 act_silu,
    bool x_bf16,
    bool w_bf16,
    bool z_bf16,
    bool o_bf16) {
    u32 row = blockIdx.x * BLOCK_WARPS + (threadIdx.x >> 5u);
    if (row >= rows) return;
    u32 lane = threadIdx.x & 31u;
    u64 base = u64(row) * u64(width);
    float inv_width = 1.0f / static_cast<float>(width);

    if (width == 128u) {
        u32 col = lane << 2u;
        float4 xv = ng_load4(x, base + col, x_bf16, true);
        float4 zv = ng_load4(z, base + col, z_bf16, true);
        float4 wv = ng_load_w4(w, col, w_bf16);
        float ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
        float tot = ng_warp_reduce(ss);
        float mean_sq = tot * inv_width + eps;
        float inv;
        if (isfinite(mean_sq) && mean_sq > 1e-30f) {
            inv = rsqrtf(mean_sq);
        } else {
            float amax = ng_warp_max(ng_absmax4(xv));
            if (amax > 0.0f && isfinite(amax)) {
                xv = make_float4(xv.x / amax, xv.y / amax, xv.z / amax, xv.w / amax);
                float ss2 = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
                inv = rsqrtf(ng_warp_reduce(ss2) * inv_width + (eps / amax) / amax);
            } else {
                inv = rsqrtf(mean_sq);
            }
        }
        ng_store4(out, base + col, ng_apply4(xv, wv, zv, inv, act_silu), o_bf16);
        return;
    }

    float ss = 0.0f;
    for (u32 col = lane << 2u; col < width; col += 128u) {
        float4 xv = ng_load4(x, base + col, x_bf16);
        ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss))));
    }
    float tot = ng_warp_reduce(ss);
    float mean_sq = tot * inv_width + eps;
    float inv;
    float pre = 0.0f;
    if (isfinite(mean_sq) && mean_sq > 1e-30f) {
        inv = rsqrtf(mean_sq);
    } else {
        float amax = 0.0f;
        for (u32 col = lane << 2u; col < width; col += 128u) {
            amax = ng_maxf(amax, ng_absmax4(ng_load4(x, base + col, x_bf16)));
        }
        amax = ng_warp_max(amax);
        if (amax > 0.0f && isfinite(amax)) {
            float ss2 = 0.0f;
            for (u32 col = lane << 2u; col < width; col += 128u) {
                float4 xv = ng_load4(x, base + col, x_bf16);
                xv = make_float4(xv.x / amax, xv.y / amax, xv.z / amax, xv.w / amax);
                ss2 = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss2))));
            }
            pre = amax;
            inv = rsqrtf(ng_warp_reduce(ss2) * inv_width + (eps / amax) / amax);
        } else {
            inv = rsqrtf(mean_sq);
        }
    }
    for (u32 col = lane << 2u; col < width; col += 128u) {
        float4 xv = ng_load4(x, base + col, x_bf16);
        if (pre != 0.0f) {
            xv = make_float4(xv.x / pre, xv.y / pre, xv.z / pre, xv.w / pre);
        }
        float4 zv = ng_load4(z, base + col, z_bf16, true);
        float4 wv = ng_load_w4(w, col, w_bf16);
        ng_store4(out, base + col, ng_apply4(xv, wv, zv, inv, act_silu), o_bf16);
    }
}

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

#undef NG_ENTRY
#undef NG_BOUNDS
#undef ng_ldg

#endif
