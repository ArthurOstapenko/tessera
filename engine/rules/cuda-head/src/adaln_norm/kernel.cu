// Fused CUDA AdaLN pre-norm modulation and post-norm gated residual.

#include <tessera/1/core>
#include <tessera/1/mma>
#include "nvfp4.cuh"

#if defined(TESSERA_CUDA)
using namespace tessera;

#define AD_THREADS 256u
#define AD_MIN_BLK 4u
#define AD_WARPS 8u
#define AD_PREP_BLK 3

namespace {

constexpr u32 AD_X_BF16 = 1u << 0u;
constexpr u32 AD_B_BF16 = 1u << 1u;
constexpr u32 AD_WPOST_BF16 = 1u << 2u;
constexpr u32 AD_G_BF16 = 1u << 3u;
constexpr u32 AD_WPRE_BF16 = 1u << 4u;
constexpr u32 AD_S_BF16 = 1u << 5u;
constexpr u32 AD_OUT_BF16 = 1u << 6u;
constexpr u32 AD_SUM_BF16 = 1u << 7u;
constexpr u32 AD_GATE_TANH = 1u << 8u;
constexpr u32 AD_SCALE_TANH = 1u << 9u;
constexpr u32 AD_SAVE_SUM = 1u << 10u;
constexpr u32 AD_FUSED = 1u << 11u;

TESSERA_FN bool ad_has(u32 flags, u32 bit) {
    return (flags & bit) != 0u;
}

TESSERA_FN float4 ad_ld4(const void* p, u64 vec_idx, bool bf16) {
    if (bf16) {
        uint2 h = static_cast<const uint2*>(p)[vec_idx];
        return make_float4(
            __uint_as_float(h.x << 16u),
            __uint_as_float(h.x & 0xFFFF0000u),
            __uint_as_float(h.y << 16u),
            __uint_as_float(h.y & 0xFFFF0000u));
    }
    return static_cast<const float4*>(p)[vec_idx];
}

TESSERA_FN void ad_st4(void* p, u64 vec_idx, float4 v, bool bf16) {
    if (bf16) {
        static_cast<uint2*>(p)[vec_idx] =
            make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
        return;
    }
    static_cast<float4*>(p)[vec_idx] = v;
}

TESSERA_FN float ad_tanh(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return tanhf(x);
#endif
}

TESSERA_FN float4 ad_tanh4(float4 v, bool do_tanh) {
    if (!do_tanh) return v;
    return make_float4(ad_tanh(v.x), ad_tanh(v.y), ad_tanh(v.z), ad_tanh(v.w));
}

TESSERA_FN float ad_block_rsqrt(
    float ss, u32 width, float eps, u32 warp, u32 lane, float sm_red[AD_WARPS], float* sm_inv) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    if (lane == 0u) sm_red[warp] = ss;
    prim::block_sync();
    if (warp == 0u) {
        float acc = (lane < AD_WARPS) ? sm_red[lane] : 0.0f;
#pragma unroll
        for (u32 off = AD_WARPS >> 1u; off > 0u; off >>= 1u) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        }
        if (lane == 0u) *sm_inv = rsqrtf(acc / float(width) + eps);
    }
    prim::block_sync();
    return *sm_inv;
}

TESSERA_FN float ad_ss4(float4 v, float ss) {
    ss = fmaf(v.x, v.x, ss);
    ss = fmaf(v.y, v.y, ss);
    ss = fmaf(v.z, v.z, ss);
    return fmaf(v.w, v.w, ss);
}

TESSERA_FN void ad_put(u32 slot, float4 v, float4& c0, float4& c1, float4& c2, float4& c3, float4& c4) {
    if (slot == 0u) c0 = v;
    else if (slot == 1u) c1 = v;
    else if (slot == 2u) c2 = v;
    else if (slot == 3u) c3 = v;
    else if (slot == 4u) c4 = v;
}

TESSERA_FN bool ad_get(u32 slot, float4& out, float4 c0, float4 c1, float4 c2, float4 c3, float4 c4) {
    if (slot == 0u) { out = c0; return true; }
    if (slot == 1u) { out = c1; return true; }
    if (slot == 2u) { out = c2; return true; }
    if (slot == 3u) { out = c3; return true; }
    if (slot == 4u) { out = c4; return true; }
    return false;
}

TESSERA_FN float ad_load_rsqrt(
    const void* src,
    u64 row_vec,
    u32 vecs,
    u32 width,
    float eps,
    bool bf16,
    u32 tid,
    u32 warp,
    u32 lane,
    float* sm_red,
    float* sm_inv,
    float4& c0,
    float4& c1,
    float4& c2,
    float4& c3,
    float4& c4) {
    float ss = 0.0f;
    u32 slot = 0u;
    for (u32 v = tid; v < vecs; v += AD_THREADS) {
        float4 xv = ad_ld4(src, row_vec + u64(v), bf16);
        ss = ad_ss4(xv, ss);
        ad_put(slot++, xv, c0, c1, c2, c3, c4);
    }
    return ad_block_rsqrt(ss, width, eps, warp, lane, sm_red, sm_inv);
}

}  // namespace

// Pre-norm modulation: out = rms_norm(x, w_pre, eps) * (1 + scale).
extern "C" __global__ __launch_bounds__(AD_THREADS, AD_MIN_BLK) void cuda_adaln_pre_k(
    const void* __restrict__ x,
    const void* __restrict__ w_pre,
    const void* __restrict__ scale,
    void* __restrict__ out,
    u32 rows, u32 width, u32 scale_off4, float eps, u32 flags) {
    TESSERA_PDL();
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u, vecs = width >> 2u;
    u64 row_vec = u64(row) * u64(vecs);
    bool x_bf16 = ad_has(flags, AD_X_BF16), w_bf16 = ad_has(flags, AD_WPRE_BF16);
    bool s_bf16 = ad_has(flags, AD_S_BF16), out_bf16 = ad_has(flags, AD_OUT_BF16);
    bool s_tanh = ad_has(flags, AD_SCALE_TANH);

    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 c0 = z, c1 = z, c2 = z, c3 = z, c4 = z;
    __shared__ float sm_red[AD_WARPS];
    __shared__ float sm_inv;
    float inv = ad_load_rsqrt(
        x, row_vec, vecs, width, eps, x_bf16, tid, warp, lane, sm_red, &sm_inv, c0, c1, c2, c3, c4);

    u32 slot = 0u;
    for (u32 v = tid; v < vecs; v += AD_THREADS) {
        float4 xv;
        if (!ad_get(slot++, xv, c0, c1, c2, c3, c4)) {
            xv = ad_ld4(x, row_vec + u64(v), x_bf16);
        }
        float4 wv = ad_ld4(w_pre, u64(v), w_bf16);
        float4 sv = ad_tanh4(ad_ld4(scale, u64(scale_off4 + v), s_bf16), s_tanh);
        float4 n = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z, xv.w * inv * wv.w);
        float4 y = make_float4(
            fmaf(n.x, sv.x, n.x),
            fmaf(n.y, sv.y, n.y),
            fmaf(n.z, sv.z, n.z),
            fmaf(n.w, sv.w, n.w));
        ad_st4(out, row_vec + u64(v), y, out_bf16);
    }
}

// Post-norm gated residual: out = x + rms_norm(branch, w_post, eps) * gate.
extern "C" __global__ __launch_bounds__(AD_THREADS, AD_MIN_BLK) void cuda_adaln_post_k(
    const void* __restrict__ x,
    const void* __restrict__ branch,
    const void* __restrict__ w_post,
    const void* __restrict__ gate,
    void* __restrict__ out,
    u32 rows, u32 width, u32 gate_off4, float eps, u32 flags) {
    TESSERA_PDL();
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u, vecs = width >> 2u;
    u64 row_vec = u64(row) * u64(vecs);
    bool x_bf16 = ad_has(flags, AD_X_BF16), b_bf16 = ad_has(flags, AD_B_BF16);
    bool w_bf16 = ad_has(flags, AD_WPOST_BF16), g_bf16 = ad_has(flags, AD_G_BF16);
    bool out_bf16 = ad_has(flags, AD_OUT_BF16), g_tanh = ad_has(flags, AD_GATE_TANH);

    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 c0 = z, c1 = z, c2 = z, c3 = z, c4 = z;
    __shared__ float sm_red[AD_WARPS];
    __shared__ float sm_inv;
    float inv = ad_load_rsqrt(
        branch, row_vec, vecs, width, eps, b_bf16, tid, warp, lane, sm_red, &sm_inv,
        c0, c1, c2, c3, c4);

    u32 slot = 0u;
    for (u32 v = tid; v < vecs; v += AD_THREADS) {
        float4 bv;
        if (!ad_get(slot++, bv, c0, c1, c2, c3, c4)) {
            bv = ad_ld4(branch, row_vec + u64(v), b_bf16);
        }
        float4 xv = ad_ld4(x, row_vec + u64(v), x_bf16);
        float4 wv = ad_ld4(w_post, u64(v), w_bf16);
        float4 gv = ad_tanh4(ad_ld4(gate, u64(gate_off4 + v), g_bf16), g_tanh);
        float4 y = make_float4(
            fmaf(bv.x * inv * wv.x, gv.x, xv.x),
            fmaf(bv.y * inv * wv.y, gv.y, xv.y),
            fmaf(bv.z * inv * wv.z, gv.z, xv.z),
            fmaf(bv.w * inv * wv.w, gv.w, xv.w));
        ad_st4(out, row_vec + u64(v), y, out_bf16);
    }
}

// Fused post-norm residual plus next pre-norm modulation in one pass.
extern "C" __global__ __launch_bounds__(AD_THREADS, AD_MIN_BLK) void cuda_adaln_fused_k(
    const void* __restrict__ x,
    const void* __restrict__ branch,
    const void* __restrict__ w_post,
    const void* __restrict__ gate,
    const void* __restrict__ w_pre,
    const void* __restrict__ scale,
    void* __restrict__ out,
    void* __restrict__ sum_out,
    u32 rows, u32 width, u32 gate_off4, u32 scale_off4, float eps_post, float eps_pre, u32 flags) {
    TESSERA_PDL();
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    u32 vecs = width >> 2u;
    u64 row_vec = u64(row) * u64(vecs);
    bool x_bf16 = (flags & AD_X_BF16) != 0u;
    bool b_bf16 = (flags & AD_B_BF16) != 0u;
    bool wp_bf16 = (flags & AD_WPOST_BF16) != 0u;
    bool g_bf16 = (flags & AD_G_BF16) != 0u;
    bool wn_bf16 = (flags & AD_WPRE_BF16) != 0u;
    bool s_bf16 = (flags & AD_S_BF16) != 0u;
    bool out_bf16 = (flags & AD_OUT_BF16) != 0u;
    bool sum_bf16 = (flags & AD_SUM_BF16) != 0u;
    bool g_tanh = (flags & AD_GATE_TANH) != 0u;
    bool s_tanh = (flags & AD_SCALE_TANH) != 0u;
    bool save_sum = (flags & AD_SAVE_SUM) != 0u;

    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 c0 = z, c1 = z, c2 = z, c3 = z, c4 = z;
    __shared__ float sm_red[AD_WARPS];
    __shared__ float sm_inv;
    float inv_b = ad_load_rsqrt(
        branch, row_vec, vecs, width, eps_post, b_bf16, tid, warp, lane, sm_red, &sm_inv,
        c0, c1, c2, c3, c4);

    float ss_s = 0.0f;
    u32 slot = 0u;
    for (u32 v = tid; v < vecs; v += AD_THREADS) {
        float4 bv;
        if (!ad_get(slot, bv, c0, c1, c2, c3, c4)) {
            bv = ad_ld4(branch, row_vec + u64(v), b_bf16);
        }
        float4 xv = ad_ld4(x, row_vec + u64(v), x_bf16);
        float4 wv = ad_ld4(w_post, u64(v), wp_bf16);
        float4 gv = ad_tanh4(ad_ld4(gate, u64(gate_off4 + v), g_bf16), g_tanh);
        float4 sv = make_float4(
            fmaf(bv.x * inv_b * wv.x, gv.x, xv.x),
            fmaf(bv.y * inv_b * wv.y, gv.y, xv.y),
            fmaf(bv.z * inv_b * wv.z, gv.z, xv.z),
            fmaf(bv.w * inv_b * wv.w, gv.w, xv.w));
        if (save_sum) {
            ad_st4(sum_out, row_vec + u64(v), sv, sum_bf16);
        }
        ss_s = ad_ss4(sv, ss_s);
        ad_put(slot++, sv, c0, c1, c2, c3, c4);
    }
    float inv_s = ad_block_rsqrt(ss_s, width, eps_pre, warp, lane, sm_red, &sm_inv);

    slot = 0u;
    for (u32 v = tid; v < vecs; v += AD_THREADS) {
        float4 sv;
        if (!ad_get(slot++, sv, c0, c1, c2, c3, c4)) {
            if (save_sum) {
                sv = ad_ld4(sum_out, row_vec + u64(v), sum_bf16);
            } else {
                float4 bv = ad_ld4(branch, row_vec + u64(v), b_bf16);
                float4 xv = ad_ld4(x, row_vec + u64(v), x_bf16);
                float4 wv = ad_ld4(w_post, u64(v), wp_bf16);
                float4 gv = ad_tanh4(ad_ld4(gate, u64(gate_off4 + v), g_bf16), g_tanh);
                sv = make_float4(
                    fmaf(bv.x * inv_b * wv.x, gv.x, xv.x),
                    fmaf(bv.y * inv_b * wv.y, gv.y, xv.y),
                    fmaf(bv.z * inv_b * wv.z, gv.z, xv.z),
                    fmaf(bv.w * inv_b * wv.w, gv.w, xv.w));
            }
        }
        float4 wv = ad_ld4(w_pre, u64(v), wn_bf16);
        float4 mv = ad_tanh4(ad_ld4(scale, u64(scale_off4 + v), s_bf16), s_tanh);
        float4 n = make_float4(sv.x * inv_s * wv.x, sv.y * inv_s * wv.y, sv.z * inv_s * wv.z, sv.w * inv_s * wv.w);
        float4 y = make_float4(
            fmaf(n.x, mv.x, n.x),
            fmaf(n.y, mv.y, n.y),
            fmaf(n.z, mv.z, n.z),
            fmaf(n.w, mv.w, n.w));
        ad_st4(out, row_vec + u64(v), y, out_bf16);
    }
}

TESSERA_FN void ad_unpack_u4(uint4 h, float4& lo, float4& hi) {
    lo = make_float4(
        __uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
        __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
    hi = make_float4(
        __uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
        __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u));
}

TESSERA_FN uint4 ad_pack_u4(float4 lo, float4 hi) {
    return make_uint4(
        prim::to_bf16x2(lo.x, lo.y), prim::to_bf16x2(lo.z, lo.w),
        prim::to_bf16x2(hi.x, hi.y), prim::to_bf16x2(hi.z, hi.w));
}

TESSERA_FN void ad_ld8(const void* p, u64 idx8, bool bf16, float4& lo, float4& hi) {
    if (bf16) {
        ad_unpack_u4(static_cast<const uint4*>(p)[idx8], lo, hi);
        return;
    }
    const float4* fp = static_cast<const float4*>(p) + (idx8 << 1u);
    lo = fp[0];
    hi = fp[1];
}

TESSERA_FN void ad_st_cs_u4(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// Fast 16-byte vectorized all-BF16 fused AdaLN kernel.
extern "C" __global__ __launch_bounds__(AD_THREADS, AD_MIN_BLK) void cuda_adaln_fused_bf16_k(
    const uint4* __restrict__ x,
    const uint4* __restrict__ branch,
    const uint4* __restrict__ w_post,
    const void* __restrict__ gate,
    const uint4* __restrict__ w_pre,
    const void* __restrict__ scale,
    uint4* __restrict__ out,
    uint4* __restrict__ sum_out,
    u32 rows, u32 width, u32 gate_off8, u32 scale_off8, float eps_post, float eps_pre, u32 flags) {
    TESSERA_PDL();
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    u32 vecs8 = width >> 3u;
    u64 row8 = u64(row) * u64(vecs8);
    bool g_bf16 = (flags & AD_G_BF16) != 0u;
    bool s_bf16 = (flags & AD_S_BF16) != 0u;
    bool g_tanh = (flags & AD_GATE_TANH) != 0u;
    bool s_tanh = (flags & AD_SCALE_TANH) != 0u;
    bool save_sum = (flags & AD_SAVE_SUM) != 0u;

    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    uint4 c0 = z, c1 = z, c2 = z;
    float ss_b = 0.0f;
    u32 slot = 0u;
    for (u32 v = tid; v < vecs8; v += AD_THREADS) {
        uint4 h = __ldcs(branch + row8 + u64(v));
        float4 lo, hi;
        ad_unpack_u4(h, lo, hi);
        ss_b = ad_ss4(hi, ad_ss4(lo, ss_b));
        if (slot == 0u) c0 = h;
        else if (slot == 1u) c1 = h;
        else if (slot == 2u) c2 = h;
        slot++;
    }
    __shared__ float sm_red[AD_WARPS];
    __shared__ float sm_inv;
    float inv_b = ad_block_rsqrt(ss_b, width, eps_post, warp, lane, sm_red, &sm_inv);

    float ss_s = 0.0f;
    slot = 0u;
    for (u32 v = tid; v < vecs8; v += AD_THREADS) {
        uint4 bh = (slot == 0u) ? c0 : ((slot == 1u) ? c1 : ((slot == 2u) ? c2 : branch[row8 + u64(v)]));
        uint4 xh = __ldcs(x + row8 + u64(v));
        uint4 wh = w_post[v];
        float4 blo, bhi, xlo, xhi, wlo, whi, glo, ghi;
        ad_unpack_u4(bh, blo, bhi);
        ad_unpack_u4(xh, xlo, xhi);
        ad_unpack_u4(wh, wlo, whi);
        ad_ld8(gate, u64(gate_off8) + u64(v), g_bf16, glo, ghi);
        glo = ad_tanh4(glo, g_tanh);
        ghi = ad_tanh4(ghi, g_tanh);
        float4 slo = make_float4(
            fmaf(blo.x * inv_b * wlo.x, glo.x, xlo.x),
            fmaf(blo.y * inv_b * wlo.y, glo.y, xlo.y),
            fmaf(blo.z * inv_b * wlo.z, glo.z, xlo.z),
            fmaf(blo.w * inv_b * wlo.w, glo.w, xlo.w));
        float4 shi = make_float4(
            fmaf(bhi.x * inv_b * whi.x, ghi.x, xhi.x),
            fmaf(bhi.y * inv_b * whi.y, ghi.y, xhi.y),
            fmaf(bhi.z * inv_b * whi.z, ghi.z, xhi.z),
            fmaf(bhi.w * inv_b * whi.w, ghi.w, xhi.w));
        uint4 sh = ad_pack_u4(slo, shi);
        if (save_sum) {
            ad_st_cs_u4(sum_out + row8 + u64(v), sh);
        }
        ss_s = ad_ss4(shi, ad_ss4(slo, ss_s));
        if (slot == 0u) c0 = sh;
        else if (slot == 1u) c1 = sh;
        else if (slot == 2u) c2 = sh;
        slot++;
    }
    float inv_s = ad_block_rsqrt(ss_s, width, eps_pre, warp, lane, sm_red, &sm_inv);

    slot = 0u;
    for (u32 v = tid; v < vecs8; v += AD_THREADS) {
        uint4 sh = (slot == 0u) ? c0 : ((slot == 1u) ? c1 : ((slot == 2u) ? c2 : sum_out[row8 + u64(v)]));
        uint4 wh = w_pre[v];
        float4 slo, shi, wlo, whi, mlo, mhi;
        ad_unpack_u4(sh, slo, shi);
        ad_unpack_u4(wh, wlo, whi);
        ad_ld8(scale, u64(scale_off8) + u64(v), s_bf16, mlo, mhi);
        mlo = ad_tanh4(mlo, s_tanh);
        mhi = ad_tanh4(mhi, s_tanh);
        float4 nlo = make_float4(slo.x * inv_s * wlo.x, slo.y * inv_s * wlo.y, slo.z * inv_s * wlo.z, slo.w * inv_s * wlo.w);
        float4 nhi = make_float4(shi.x * inv_s * whi.x, shi.y * inv_s * whi.y, shi.z * inv_s * whi.z, shi.w * inv_s * whi.w);
        float4 ylo = make_float4(fmaf(nlo.x, mlo.x, nlo.x), fmaf(nlo.y, mlo.y, nlo.y), fmaf(nlo.z, mlo.z, nlo.z), fmaf(nlo.w, mlo.w, nlo.w));
        float4 yhi = make_float4(fmaf(nhi.x, mhi.x, nhi.x), fmaf(nhi.y, mhi.y, nhi.y), fmaf(nhi.z, mhi.z, nhi.z), fmaf(nhi.w, mhi.w, nhi.w));
        out[row8 + u64(v)] = ad_pack_u4(ylo, yhi);
        slot++;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

TESSERA_FN u32 ad_swiz16(u32 r, u32 c16) {
    return (c16 ^ ((r >> 1u) & 3u)) << 2u;
}

TESSERA_FN u32 ad_f4_umax(float4 v) {
    u32 a = __float_as_uint(v.x) & 0x7FFFFFFFu;
    u32 b = __float_as_uint(v.y) & 0x7FFFFFFFu;
    u32 c = __float_as_uint(v.z) & 0x7FFFFFFFu;
    u32 d = __float_as_uint(v.w) & 0x7FFFFFFFu;
    return max(max(a, b), max(c, d));
}

TESSERA_FN u32 ad_f4_e4m3(float4 v, float inv) {
    u16 q0 = mma::f2_e4m3x2(v.x * inv, v.y * inv);
    u16 q1 = mma::f2_e4m3x2(v.z * inv, v.w * inv);
    return u32(q0) | (u32(q1) << 16u);
}

TESSERA_FN void ad_norm_mod8(
    uint4 sh, uint4 wh, const void* scale, u64 s_idx8, bool s_bf16, bool s_tanh,
    float inv_s, float4& ylo, float4& yhi) {
    float4 slo, shi, wlo, whi, mlo, mhi;
    ad_unpack_u4(sh, slo, shi);
    ad_unpack_u4(wh, wlo, whi);
    ad_ld8(scale, s_idx8, s_bf16, mlo, mhi);
    mlo = ad_tanh4(mlo, s_tanh);
    mhi = ad_tanh4(mhi, s_tanh);
    float4 nlo = make_float4(slo.x * inv_s * wlo.x, slo.y * inv_s * wlo.y, slo.z * inv_s * wlo.z, slo.w * inv_s * wlo.w);
    float4 nhi = make_float4(shi.x * inv_s * whi.x, shi.y * inv_s * whi.y, shi.z * inv_s * whi.z, shi.w * inv_s * whi.w);
    ylo = make_float4(fmaf(nlo.x, mlo.x, nlo.x), fmaf(nlo.y, mlo.y, nlo.y), fmaf(nlo.z, mlo.z, nlo.z), fmaf(nlo.w, mlo.w, nlo.w));
    yhi = make_float4(fmaf(nhi.x, mhi.x, nhi.x), fmaf(nhi.y, mhi.y, nhi.y), fmaf(nhi.z, mhi.z, nhi.z), fmaf(nhi.w, mhi.w, nhi.w));
}

TESSERA_FN uint4 ad_post_sum8(
    uint4 bh, uint4 xh, uint4 wh, const void* gate, u64 g_idx8, bool g_bf16, bool g_tanh,
    float inv_b, float& ss_s) {
    float4 blo, bhi, xlo, xhi, wlo, whi, glo, ghi;
    ad_unpack_u4(bh, blo, bhi);
    ad_unpack_u4(xh, xlo, xhi);
    ad_unpack_u4(wh, wlo, whi);
    ad_ld8(gate, g_idx8, g_bf16, glo, ghi);
    glo = ad_tanh4(glo, g_tanh);
    ghi = ad_tanh4(ghi, g_tanh);
    float4 slo = make_float4(
        fmaf(blo.x * inv_b * wlo.x, glo.x, xlo.x),
        fmaf(blo.y * inv_b * wlo.y, glo.y, xlo.y),
        fmaf(blo.z * inv_b * wlo.z, glo.z, xlo.z),
        fmaf(blo.w * inv_b * wlo.w, glo.w, xlo.w));
    float4 shi = make_float4(
        fmaf(bhi.x * inv_b * whi.x, ghi.x, xhi.x),
        fmaf(bhi.y * inv_b * whi.y, ghi.y, xhi.y),
        fmaf(bhi.z * inv_b * whi.z, ghi.z, xhi.z),
        fmaf(bhi.w * inv_b * whi.w, ghi.w, xhi.w));
    ss_s = ad_ss4(shi, ad_ss4(slo, ss_s));
    return ad_pack_u4(slo, shi);
}

#endif  // __CUDA_ARCH__ >= 1200

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
namespace {

// The prep entries' inputs.
struct AdIn {
    const uint4* x;
    const uint4* branch;
    const uint4* w_post;
    const void* gate;
    const uint4* w_pre;
    const void* scale;
    uint4* sum_out;
    u32 width, gate_off8, scale_off8, flags;
    float eps_post, eps_pre;
};

// Row sum and norm. Threads cache two 16-wide groups.
struct AdRow {
    uint4 c0a, c0b, c1a, c1b;
    float inv_s, inv_b;
};

// Keeps groups 0 and 1 in registers, not local memory.
TESSERA_FN void ad_keep(AdRow& r, u32 slot, uint4 a, uint4 b) {
    if (slot == 0u) { r.c0a = a; r.c0b = b; }
    else if (slot == 1u) { r.c1a = a; r.c1b = b; }
}

TESSERA_FN AdRow ad_prep_row(const AdIn& in, u32 row) {
    u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u, vecs16 = in.width >> 4u;
    u64 row8 = u64(row) * u64(in.width >> 3u);
    bool g_bf16 = (in.flags & AD_G_BF16) != 0u, g_tanh = (in.flags & AD_GATE_TANH) != 0u;
    bool save_sum = (in.flags & AD_SAVE_SUM) != 0u;
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    AdRow out = {z, z, z, z, 1.0f, 1.0f};
    __shared__ float sm_red[AD_WARPS];
    __shared__ float sm_inv;
    float ss_s = 0.0f;
    if ((in.flags & AD_FUSED) != 0u) {
        float ss_b = 0.0f;
        u32 slot = 0u;
        for (u32 v = tid; v < vecs16; v += AD_THREADS) {
            u32 v2 = v << 1u;
            uint4 ha = __ldcs(in.branch + row8 + u64(v2));
            uint4 hb = __ldcs(in.branch + row8 + u64(v2 + 1u));
            float4 f0, f1, f2, f3;
            ad_unpack_u4(ha, f0, f1);
            ad_unpack_u4(hb, f2, f3);
            ss_b = ad_ss4(f3, ad_ss4(f2, ad_ss4(f1, ad_ss4(f0, ss_b))));
            ad_keep(out, slot++, ha, hb);
        }
        out.inv_b = ad_block_rsqrt(ss_b, in.width, in.eps_post, warp, lane, sm_red, &sm_inv);
        slot = 0u;
        for (u32 v = tid; v < vecs16; v += AD_THREADS) {
            u32 v2 = v << 1u;
            uint4 bha = slot == 0u ? out.c0a : (slot == 1u ? out.c1a : in.branch[row8 + u64(v2)]);
            uint4 bhb = slot == 0u ? out.c0b : (slot == 1u ? out.c1b : in.branch[row8 + u64(v2 + 1u)]);
            uint4 xha = __ldcs(in.x + row8 + u64(v2));
            uint4 xhb = __ldcs(in.x + row8 + u64(v2 + 1u));
            u64 g0 = u64(in.gate_off8) + u64(v2);
            uint4 sa = ad_post_sum8(bha, xha, in.w_post[v2], in.gate, g0, g_bf16, g_tanh, out.inv_b, ss_s);
            uint4 sb = ad_post_sum8(bhb, xhb, in.w_post[v2 + 1u], in.gate, g0 + 1u, g_bf16, g_tanh, out.inv_b, ss_s);
            if (save_sum) {
                ad_st_cs_u4(in.sum_out + row8 + u64(v2), sa);
                ad_st_cs_u4(in.sum_out + row8 + u64(v2 + 1u), sb);
            }
            ad_keep(out, slot++, sa, sb);
        }
    } else {
        u32 slot = 0u;
        for (u32 v = tid; v < vecs16; v += AD_THREADS) {
            u32 v2 = v << 1u;
            uint4 ha = __ldcs(in.x + row8 + u64(v2));
            uint4 hb = __ldcs(in.x + row8 + u64(v2 + 1u));
            float4 f0, f1, f2, f3;
            ad_unpack_u4(ha, f0, f1);
            ad_unpack_u4(hb, f2, f3);
            ss_s = ad_ss4(f3, ad_ss4(f2, ad_ss4(f1, ad_ss4(f0, ss_s))));
            ad_keep(out, slot++, ha, hb);
        }
    }
    out.inv_s = ad_block_rsqrt(ss_s, in.width, in.eps_pre, warp, lane, sm_red, &sm_inv);
    return out;
}

// Pair `v2` past the cache: saved, else recomputed.
TESSERA_FN uint4 ad_sum8(const AdIn& in, const AdRow& r, u64 row8, u64 v2) {
    if ((in.flags & AD_FUSED) == 0u) return in.x[row8 + v2];
    if ((in.flags & AD_SAVE_SUM) != 0u) return in.sum_out[row8 + v2];
    float unused = 0.0f;
    bool g_bf16 = (in.flags & AD_G_BF16) != 0u, g_tanh = (in.flags & AD_GATE_TANH) != 0u;
    return ad_post_sum8(in.branch[row8 + v2], in.x[row8 + v2], in.w_post[v2], in.gate,
                        u64(in.gate_off8) + v2, g_bf16, g_tanh, r.inv_b, unused);
}

// The modulated output of group `v`, this thread's `slot`-th.
TESSERA_FN void ad_prep_y(const AdIn& in, const AdRow& r, u32 slot, u32 v, u32 row, float4 (&y)[4]) {
    u64 row8 = u64(row) * u64(in.width >> 3u), v2 = u64(v) << 1u;
    bool s_bf16 = (in.flags & AD_S_BF16) != 0u, s_tanh = (in.flags & AD_SCALE_TANH) != 0u;
    uint4 sa = slot == 0u ? r.c0a : (slot == 1u ? r.c1a : ad_sum8(in, r, row8, v2));
    uint4 sb = slot == 0u ? r.c0b : (slot == 1u ? r.c1b : ad_sum8(in, r, row8, v2 + 1u));
    u64 s0 = u64(in.scale_off8) + v2;
    ad_norm_mod8(sa, in.w_pre[v2], in.scale, s0, s_bf16, s_tanh, r.inv_s, y[0], y[1]);
    ad_norm_mod8(sb, in.w_pre[v2 + 1u], in.scale, s0 + 1u, s_bf16, s_tanh, r.inv_s, y[2], y[3]);
}

}  // namespace
#endif  // __CUDA_ARCH__ >= 1200

#define AD_PREP_PARAMS                                                                          \
    const uint4 *__restrict__ x, const uint4 *__restrict__ branch, const uint4 *__restrict__ w_post, \
        const void *__restrict__ gate, const uint4 *__restrict__ w_pre, const void *__restrict__ scale, \
        float *__restrict__ out_q, uint4 *__restrict__ sum_out, u32 rows, u32 width, u32 gate_off8,   \
        u32 scale_off8, float eps_post, float eps_pre, u32 flags

// Fused AdaLN directly into Blackwell TMA MXFP8 `xpre`.
extern "C" __global__ __launch_bounds__(AD_THREADS, AD_PREP_BLK) void cuda_adaln_mxfp8_prep_k(AD_PREP_PARAMS) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    TESSERA_PDL();
    u32 m_pad = (rows + 127u) & ~127u;
    u32 row = blockIdx.x;
    if (row >= m_pad) return;

    u32 tid = threadIdx.x;
    u32 vecs16 = width >> 4u;
    u32 ns = width >> 6u;
    u32 np = width >> 7u;
    u32 by = row >> 7u;
    u32 r_in_128 = row & 127u;
    u32* xq = reinterpret_cast<u32*>(out_q);
    u32* xs = reinterpret_cast<u32*>(reinterpret_cast<u8*>(out_q) + u64(m_pad) * u64(width));

    if (row >= rows) {
        for (u32 v = tid; v < vecs16; v += AD_THREADS) {
            u32 s = v >> 2u;
            u32 sub4 = v & 3u;
            u32* dst = xq + (u64(by) * u64(ns) + u64(s)) * 2048ull;
            *reinterpret_cast<uint4*>(&dst[(r_in_128 << 4u) + ad_swiz16(r_in_128, sub4)]) =
                make_uint4(0u, 0u, 0u, 0u);
            if ((v & 7u) == 0u) {
                u32 pair = v >> 3u;
                xs[(u64(by) * u64(np) + u64(pair)) * 128ull + u64(r_in_128)] = 0x7F7F7F7Fu;
            }
        }
        return;
    }
    AdIn in = {x, branch, w_post, gate, w_pre, scale, sum_out, width, gate_off8, scale_off8, flags, eps_post, eps_pre};
    AdRow r = ad_prep_row(in, row);
    // Converged loop keeps warp shuffles active across all lanes.
    u32 slot = 0u;
    for (u32 base = 0u; base < vecs16; base += AD_THREADS) {
        u32 v = base + tid;
        bool active = v < vecs16;
        float4 y[4] = {};
        u32 uam = 0u;
        if (active) {
            ad_prep_y(in, r, slot, v, row, y);
            uam = max(max(ad_f4_umax(y[0]), ad_f4_umax(y[1])), max(ad_f4_umax(y[2]), ad_f4_umax(y[3])));
        }
        uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
        u32 e = 127u;
        uint4 q = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            float inv = 1.0f;
            e = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
            q = make_uint4(
                ad_f4_e4m3(y[0], inv),
                ad_f4_e4m3(y[1], inv),
                ad_f4_e4m3(y[2], inv),
                ad_f4_e4m3(y[3], inv));
        }
        u32 e1 = __shfl_down_sync(0xFFFFFFFFu, e, 2u);
        u32 e2 = __shfl_down_sync(0xFFFFFFFFu, e, 4u);
        u32 e3 = __shfl_down_sync(0xFFFFFFFFu, e, 6u);
        if (active) {
            u32 s = v >> 2u;
            u32 sub4 = v & 3u;
            u32* dst = xq + (u64(by) * u64(ns) + u64(s)) * 2048ull;
            *reinterpret_cast<uint4*>(&dst[(r_in_128 << 4u) + ad_swiz16(r_in_128, sub4)]) = q;
            if ((v & 7u) == 0u) {
                u32 pair = v >> 3u;
                u32 sc4 = (e & 0xFFu) | ((e1 & 0xFFu) << 8u) | ((e2 & 0xFFu) << 16u) | ((e3 & 0xFFu) << 24u);
                xs[(u64(by) * u64(np) + u64(pair)) * 128ull + u64(r_in_128)] = sc4;
            }
        }
        slot++;
    }
#else
    (void)x; (void)branch; (void)w_post; (void)gate; (void)w_pre; (void)scale;
    (void)out_q; (void)sum_out; (void)rows; (void)width;
    (void)gate_off8; (void)scale_off8; (void)eps_post; (void)eps_pre; (void)flags;
#endif
}

// Fused AdaLN into NVFP4 MMA tiles, under one row scale.
extern "C" __global__ __launch_bounds__(AD_THREADS, AD_PREP_BLK) void cuda_adaln_nvfp4_prep_k(AD_PREP_PARAMS) {
#if NV4_LIVE
    TESSERA_PDL();
    u32 m_pad = (rows + 127u) & ~127u, row = blockIdx.x, tid = threadIdx.x, vecs16 = width >> 4u;
    if (row >= m_pad) return;
    u8* q = reinterpret_cast<u8*>(out_q);
    u64 sc0 = u64(m_pad) * (width >> 1u);
    float4 y[2][4] = {};
    float amax = 0.0f;
    AdIn in = {x, branch, w_post, gate, w_pre, scale, sum_out, width, gate_off8, scale_off8, flags, eps_post, eps_pre};
    AdRow r = {};
    if (row < rows) {
        r = ad_prep_row(in, row);
#pragma unroll
        for (u32 slot = 0u; slot < 2u; slot++) {
            if (tid + slot * AD_THREADS >= vecs16) continue;
            ad_prep_y(in, r, slot, tid + slot * AD_THREADS, row, y[slot]);
            amax = fmaxf(amax, __uint_as_float(max(max(ad_f4_umax(y[slot][0]), ad_f4_umax(y[slot][1])),
                                                    max(ad_f4_umax(y[slot][2]), ad_f4_umax(y[slot][3])))));
        }
    }
    __shared__ float sm_max[AD_WARPS];
#pragma unroll
    for (u32 o = 16u; o; o >>= 1u) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    if ((tid & 31u) == 0u) sm_max[tid >> 5u] = amax;
    prim::block_sync();
#pragma unroll
    for (u32 w = 0u; w < AD_WARPS; w++) amax = fmaxf(amax, sm_max[w]);
    float rs = amax > 0.0f ? __fdiv_rn(amax, NV4_RANGE) : 0.0f, six_rs = __fmul_rn(6.0f, rs);
#pragma unroll
    for (u32 slot = 0u; slot < 2u; slot++) {
        if (tid + slot * AD_THREADS >= vecs16) continue;
        float v[16];
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            v[4u * i] = y[slot][i].x; v[4u * i + 1u] = y[slot][i].y;
            v[4u * i + 2u] = y[slot][i].z; v[4u * i + 3u] = y[slot][i].w;
        }
        uint2 codes;
        u32 s = nv4_block(v, rs, six_rs, codes);
        nv4_put(q, row, tid + slot * AD_THREADS, width >> 7u, sc0, codes, s);
    }
    if (tid == 0u) reinterpret_cast<float*>(q + sc0 + u64(m_pad) * (width >> 4u))[row] = rs;
#else
    (void)x; (void)branch; (void)w_post; (void)gate; (void)w_pre; (void)scale;
    (void)out_q; (void)sum_out; (void)rows; (void)width;
    (void)gate_off8; (void)scale_off8; (void)eps_post; (void)eps_pre; (void)flags;
#endif
}

#endif  // defined(TESSERA_CUDA)
