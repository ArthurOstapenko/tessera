// Fused CUDA MoE gated-shared combine (+ optional residual and RMS norm).

#include <tessera/1/core>

#if defined(TESSERA_CUDA)

#if !defined(GAN_WARPS)
#define GAN_WARPS 16u
#endif
#define GAN_THREADS (GAN_WARPS * 32u)
#if !defined(GAN_MIN_BLK)
#define GAN_MIN_BLK 2u
#endif
#if !defined(GAN_VEC)
#define GAN_VEC 8u
#endif
#if !defined(GAN_SLOTS)
#define GAN_SLOTS 4u
#endif
#if !defined(GAN_FULL_CACHE)
#define GAN_FULL_CACHE 1
#endif
#ifndef GAN_STREAM
#define GAN_STREAM 1
#endif

using namespace tessera;

namespace {

constexpr u32 GAN_X_BF16 = 1u << 0u;
constexpr u32 GAN_R_BF16 = 1u << 1u;
constexpr u32 GAN_D_BF16 = 1u << 2u;
constexpr u32 GAN_G_BF16 = 1u << 3u;
constexpr u32 GAN_W_BF16 = 1u << 4u;
constexpr u32 GAN_OUT_BF16 = 1u << 5u;
constexpr u32 GAN_SUM_BF16 = 1u << 6u;
constexpr u32 GAN_HAS_ROUTED = 1u << 7u;
constexpr u32 GAN_GATE_SIGMOID = 1u << 8u;
constexpr u32 GAN_WEIGHTED = 1u << 9u;
constexpr u32 GAN_PLUS_ONE = 1u << 10u;
constexpr u32 GAN_SAVE_SUM = 1u << 11u;

struct gan_v8 {
    float4 lo;
    float4 hi;
};

TESSERA_FN float gan_ld1(const void* p, u64 idx, bool bf16) {
    if (bf16) {
        return prim::from_bf16(static_cast<const u16*>(p)[idx]);
    }
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN float4 gan_unpack_bf16x4(uint2 h) {
    return make_float4(
        __uint_as_float(h.x << 16u),
        __uint_as_float(h.x & 0xFFFF0000u),
        __uint_as_float(h.y << 16u),
        __uint_as_float(h.y & 0xFFFF0000u));
}

TESSERA_FN uint2 gan_pack_bf16x4(float4 v) {
    return make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
}

template <bool STREAM = false>
TESSERA_FN float4 gan_ld4(const void* p, u64 vec_idx, bool bf16) {
    if (bf16) {
        const uint2* qp = static_cast<const uint2*>(p) + vec_idx;
        uint2 h = (STREAM && GAN_STREAM) ? __ldcs(qp) : __ldg(qp);
        return gan_unpack_bf16x4(h);
    }
    const float4* fp = static_cast<const float4*>(p) + vec_idx;
    return (STREAM && GAN_STREAM) ? __ldcs(fp) : __ldg(fp);
}

TESSERA_FN void gan_st4(void* p, u64 vec_idx, float4 v, bool bf16) {
    if (bf16) {
        static_cast<uint2*>(p)[vec_idx] = gan_pack_bf16x4(v);
        return;
    }
    static_cast<float4*>(p)[vec_idx] = v;
}

template <bool STREAM = false>
TESSERA_FN gan_v8 gan_ld8(const void* p, u64 vec_idx, bool bf16) {
    if (bf16) {
        const uint4* qp = static_cast<const uint4*>(p) + vec_idx;
        uint4 h = (STREAM && GAN_STREAM) ? __ldcs(qp) : __ldg(qp);
        return {gan_unpack_bf16x4(make_uint2(h.x, h.y)), gan_unpack_bf16x4(make_uint2(h.z, h.w))};
    }
    const float4* fp = static_cast<const float4*>(p) + (vec_idx << 1u);
    if constexpr (STREAM && GAN_STREAM) return {__ldcs(fp), __ldcs(fp + 1u)};
    return {__ldg(fp), __ldg(fp + 1u)};
}

TESSERA_FN void gan_st8(void* p, u64 vec_idx, gan_v8 v, bool bf16) {
    if (bf16) {
        uint2 a = gan_pack_bf16x4(v.lo);
        uint2 b = gan_pack_bf16x4(v.hi);
        static_cast<uint4*>(p)[vec_idx] = make_uint4(a.x, a.y, b.x, b.y);
        return;
    }
    float4* fp = static_cast<float4*>(p) + (vec_idx << 1u);
    fp[0] = v.lo;
    fp[1] = v.hi;
}

TESSERA_FN float4 gan_blend4(float4 xv, float4 dv, float4 rv, float gate, bool has_routed) {
    float4 mv = make_float4(dv.x * gate, dv.y * gate, dv.z * gate, dv.w * gate);
    if (has_routed) {
        mv.x += rv.x;
        mv.y += rv.y;
        mv.z += rv.z;
        mv.w += rv.w;
    }
    return make_float4(xv.x + mv.x, xv.y + mv.y, xv.z + mv.z, xv.w + mv.w);
}

TESSERA_FN float4 gan_combine4(
    const void* x, const void* routed, const void* shared_down, u64 vec_idx, float gate,
    u32 flags) {
    float4 xv = gan_ld4<true>(x, vec_idx, (flags & GAN_X_BF16) != 0u);
    float4 dv = gan_ld4<true>(shared_down, vec_idx, (flags & GAN_D_BF16) != 0u);
    bool has_r = (flags & GAN_HAS_ROUTED) != 0u;
    float4 rv = has_r ? gan_ld4<true>(routed, vec_idx, (flags & GAN_R_BF16) != 0u)
                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return gan_blend4(xv, dv, rv, gate, has_r);
}

TESSERA_FN gan_v8 gan_combine8(
    const void* x, const void* routed, const void* shared_down, u64 vec_idx, float gate,
    u32 flags) {
    gan_v8 xv = gan_ld8<true>(x, vec_idx, (flags & GAN_X_BF16) != 0u);
    gan_v8 dv = gan_ld8<true>(shared_down, vec_idx, (flags & GAN_D_BF16) != 0u);
    bool has_r = (flags & GAN_HAS_ROUTED) != 0u;
    gan_v8 rv = has_r ? gan_ld8<true>(routed, vec_idx, (flags & GAN_R_BF16) != 0u)
                      : gan_v8{make_float4(0.0f, 0.0f, 0.0f, 0.0f),
                               make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
    return {
        gan_blend4(xv.lo, dv.lo, rv.lo, gate, has_r),
        gan_blend4(xv.hi, dv.hi, rv.hi, gate, has_r),
    };
}

TESSERA_FN float gan_ss4(float ss, float4 s) {
    ss = fmaf(s.x, s.x, ss);
    ss = fmaf(s.y, s.y, ss);
    ss = fmaf(s.z, s.z, ss);
    return fmaf(s.w, s.w, ss);
}

TESSERA_FN float4 gan_scale4(float4 s, float inv, float4 w, bool weighted, bool plus_one) {
    float4 y = make_float4(s.x * inv, s.y * inv, s.z * inv, s.w * inv);
    if (weighted) {
        if (plus_one) {
            y.x = fmaf(y.x, w.x, y.x);
            y.y = fmaf(y.y, w.y, y.y);
            y.z = fmaf(y.z, w.z, y.z);
            y.w = fmaf(y.w, w.w, y.w);
        } else {
            y.x *= w.x;
            y.y *= w.y;
            y.z *= w.z;
            y.w *= w.w;
        }
    }
    return y;
}

TESSERA_FN float gan_gate(const void* scale, u32 row, u32 flags) {
    float g = gan_ld1(scale, u64(row), (flags & GAN_G_BF16) != 0u);
    if ((flags & GAN_GATE_SIGMOID) != 0u) {
        g = __frcp_rn(1.0f + __expf(-g));
    }
    return g;
}

TESSERA_FN float gan_block_inv(float ss, u32 width, float eps, u32 lane, u32 warp) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    __shared__ float sm_red[GAN_WARPS];
    __shared__ float sm_inv;
    if (lane == 0u) {
        sm_red[warp] = ss;
    }
    prim::block_sync();
    if (warp == 0u) {
        float acc = (lane < GAN_WARPS) ? sm_red[lane] : 0.0f;
#pragma unroll
        for (u32 off = GAN_WARPS >> 1u; off > 0u; off >>= 1u) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        }
        if (lane == 0u) {
            sm_inv = rsqrtf(acc / float(width) + eps);
        }
    }
    prim::block_sync();
    return sm_inv;
}

template <typename V>
TESSERA_FN V gan_comb(
    const void* x, const void* r, const void* d, u64 idx, float g, u32 flags);

template <>
TESSERA_FN float4 gan_comb<float4>(
    const void* x, const void* r, const void* d, u64 idx, float g, u32 flags) {
    return gan_combine4(x, r, d, idx, g, flags);
}

template <>
TESSERA_FN gan_v8 gan_comb<gan_v8>(
    const void* x, const void* r, const void* d, u64 idx, float g, u32 flags) {
    return gan_combine8(x, r, d, idx, g, flags);
}

TESSERA_FN float gan_ss_v(float ss, float4 s) { return gan_ss4(ss, s); }
TESSERA_FN float gan_ss_v(float ss, gan_v8 s) { return gan_ss4(gan_ss4(ss, s.lo), s.hi); }

TESSERA_FN void gan_st_v(void* p, u64 idx, float4 v, bool bf16) { gan_st4(p, idx, v, bf16); }
TESSERA_FN void gan_st_v(void* p, u64 idx, gan_v8 v, bool bf16) { gan_st8(p, idx, v, bf16); }

TESSERA_FN void gan_emit_v(
    void* out, u64 out_idx, const void* weight, u64 w_idx, float4 s, float inv, bool weighted,
    bool plus_one, bool w_bf16, bool out_bf16) {
    float4 w = weighted ? gan_ld4(weight, w_idx, w_bf16) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    gan_st4(out, out_idx, gan_scale4(s, inv, w, weighted, plus_one), out_bf16);
}

TESSERA_FN void gan_emit_v(
    void* out, u64 out_idx, const void* weight, u64 w_idx, gan_v8 s, float inv, bool weighted,
    bool plus_one, bool w_bf16, bool out_bf16) {
    gan_v8 w = weighted ? gan_ld8(weight, w_idx, w_bf16)
                        : gan_v8{make_float4(1.0f, 1.0f, 1.0f, 1.0f),
                                 make_float4(1.0f, 1.0f, 1.0f, 1.0f)};
    gan_v8 y = {
        gan_scale4(s.lo, inv, w.lo, weighted, plus_one),
        gan_scale4(s.hi, inv, w.hi, weighted, plus_one),
    };
    gan_st8(out, out_idx, y, out_bf16);
}

template <typename V, u32 SHIFT>
TESSERA_FN void gan_norm_body(
    const void* x, const void* routed, const void* shared_down, const void* scale,
    const void* weight, void* out, void* sum_out, u32 rows, u32 width, float eps, u32 flags) {
    u32 row = blockIdx.x;
    if (row >= rows) return;

    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5u;
    u32 vecs = width >> SHIFT;
    u64 row_vec = u64(row) * u64(vecs);
    float g = gan_gate(scale, row, flags);
    bool save_sum = (flags & GAN_SAVE_SUM) != 0u;
    bool sum_bf16 = (flags & GAN_SUM_BF16) != 0u;
    bool weighted = (flags & GAN_WEIGHTED) != 0u;
    bool plus_one = (flags & GAN_PLUS_ONE) != 0u;
    bool w_bf16 = (flags & GAN_W_BF16) != 0u;
    bool out_bf16 = (flags & GAN_OUT_BF16) != 0u;

    V cache[GAN_SLOTS];
    float ss = 0.0f;
#if GAN_FULL_CACHE
#pragma unroll
    for (u32 j = 0u; j < GAN_SLOTS; j++) {
        u32 v = tid + j * GAN_THREADS;
        if (v < vecs) {
            V s = gan_comb<V>(x, routed, shared_down, row_vec + u64(v), g, flags);
            if (save_sum) gan_st_v(sum_out, row_vec + u64(v), s, sum_bf16);
            ss = gan_ss_v(ss, s);
            cache[j] = s;
        }
    }
#else
    u32 slot = 0u;
    for (u32 v = tid; v < vecs; v += GAN_THREADS) {
        V s = gan_comb<V>(x, routed, shared_down, row_vec + u64(v), g, flags);
        if (save_sum) gan_st_v(sum_out, row_vec + u64(v), s, sum_bf16);
        ss = gan_ss_v(ss, s);
#pragma unroll
        for (u32 j = 0u; j < GAN_SLOTS; j++) {
            if (slot == j) cache[j] = s;
        }
        slot++;
    }
#endif
    float inv = gan_block_inv(ss, width, eps, lane, warp);
    TESSERA_PDL_GO();
#if GAN_FULL_CACHE
#pragma unroll
    for (u32 j = 0u; j < GAN_SLOTS; j++) {
        u32 v = tid + j * GAN_THREADS;
        if (v < vecs) {
            gan_emit_v(out, row_vec + u64(v), weight, u64(v), cache[j], inv, weighted, plus_one,
                       w_bf16, out_bf16);
        }
    }
#else
    slot = 0u;
    for (u32 v = tid; v < vecs; v += GAN_THREADS) {
        V s;
        if (slot < GAN_SLOTS) {
#pragma unroll
            for (u32 j = 0u; j < GAN_SLOTS; j++) {
                if (slot == j) s = cache[j];
            }
        } else {
            s = gan_comb<V>(x, routed, shared_down, row_vec + u64(v), g, flags);
        }
        gan_emit_v(out, row_vec + u64(v), weight, u64(v), s, inv, weighted, plus_one, w_bf16,
                   out_bf16);
        slot++;
    }
#endif
}

}  // namespace

extern "C" __global__ __launch_bounds__(GAN_THREADS, GAN_MIN_BLK) void cuda_gated_add_norm_k(
    const void* __restrict__ x,
    const void* __restrict__ routed,
    const void* __restrict__ shared_down,
    const void* __restrict__ scale,
    const void* __restrict__ weight,
    void* __restrict__ out,
    void* __restrict__ sum_out,
    u32 rows,
    u32 width,
    float eps,
    u32 flags) {
    TESSERA_PDL_WAIT();
#if GAN_VEC == 8
    gan_norm_body<gan_v8, 3u>(x, routed, shared_down, scale, weight, out, sum_out, rows, width,
                              eps, flags);
#else
    gan_norm_body<float4, 2u>(x, routed, shared_down, scale, weight, out, sum_out, rows, width,
                              eps, flags);
#endif
}

extern "C" __global__ __launch_bounds__(GAN_THREADS, GAN_MIN_BLK) void cuda_gated_add_k(
    const void* __restrict__ x,
    const void* __restrict__ routed,
    const void* __restrict__ shared_down,
    const void* __restrict__ scale,
    void* __restrict__ out,
    u32 rows,
    u32 width,
    u32 flags) {
    TESSERA_PDL_WAIT();
    u32 row = blockIdx.y;
#if GAN_VEC == 8
    u32 vecs = width >> 3u;
    u32 v = blockIdx.x * GAN_THREADS + threadIdx.x;
    if (row >= rows || v >= vecs) return;
    float g = gan_gate(scale, row, flags);
    gan_v8 s = gan_combine8(x, routed, shared_down, u64(row) * u64(vecs) + u64(v), g, flags);
    TESSERA_PDL_GO();
    gan_st8(out, u64(row) * u64(vecs) + u64(v), s, (flags & GAN_OUT_BF16) != 0u);
#else
    u32 vecs = width >> 2u;
    u32 v = blockIdx.x * GAN_THREADS + threadIdx.x;
    if (row >= rows || v >= vecs) return;
    float g = gan_gate(scale, row, flags);
    float4 s = gan_combine4(x, routed, shared_down, u64(row) * u64(vecs) + u64(v), g, flags);
    TESSERA_PDL_GO();
    gan_st4(out, u64(row) * u64(vecs) + u64(v), s, (flags & GAN_OUT_BF16) != 0u);
#endif
}

#endif  // defined(TESSERA_CUDA)
