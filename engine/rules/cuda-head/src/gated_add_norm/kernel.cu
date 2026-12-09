// Fused CUDA MoE gated-shared combine (+ optional residual and RMS norm).

#include <tessera/1/core>

#if defined(TESSERA_CUDA)
using namespace tessera;

#define GAN_THREADS 256u
#define GAN_MIN_BLK 5u
#define GAN_WARPS 8u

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

TESSERA_FN float gan_ld1(const void* p, u64 idx, bool bf16) {
    if (bf16) {
        return prim::from_bf16(static_cast<const u16*>(p)[idx]);
    }
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN float4 gan_ld4(const void* p, u64 vec_idx, bool bf16) {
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

TESSERA_FN void gan_st4(void* p, u64 vec_idx, float4 v, bool bf16) {
    if (bf16) {
        static_cast<uint2*>(p)[vec_idx] =
            make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
        return;
    }
    static_cast<float4*>(p)[vec_idx] = v;
}

TESSERA_FN float4 gan_combine4(
    const void* x, const void* routed, const void* shared_down, u64 vec_idx, float gate,
    u32 flags) {
    float4 xv = gan_ld4(x, vec_idx, (flags & GAN_X_BF16) != 0u);
    float4 dv = gan_ld4(shared_down, vec_idx, (flags & GAN_D_BF16) != 0u);
    float4 mv = make_float4(dv.x * gate, dv.y * gate, dv.z * gate, dv.w * gate);
    if ((flags & GAN_HAS_ROUTED) != 0u) {
        float4 rv = gan_ld4(routed, vec_idx, (flags & GAN_R_BF16) != 0u);
        mv.x += rv.x;
        mv.y += rv.y;
        mv.z += rv.z;
        mv.w += rv.w;
    }
    return make_float4(xv.x + mv.x, xv.y + mv.y, xv.z + mv.z, xv.w + mv.w);
}

TESSERA_FN float gan_gate(const void* scale, u32 row, u32 flags) {
    float g = gan_ld1(scale, u64(row), (flags & GAN_G_BF16) != 0u);
    if ((flags & GAN_GATE_SIGMOID) != 0u) {
        g = 1.0f / (1.0f + expf(-g));
    }
    return g;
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
    TESSERA_PDL();
    u32 row = blockIdx.x;
    if (row >= rows) return;

    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5u;
    u32 vecs = width >> 2u;
    u64 row_vec = u64(row) * u64(vecs);
    float g = gan_gate(scale, row, flags);
    bool save_sum = (flags & GAN_SAVE_SUM) != 0u;
    bool sum_bf16 = (flags & GAN_SUM_BF16) != 0u;

    float4 c0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 c1 = c0;
    float ss = 0.0f;
    u32 slot = 0u;
    for (u32 v = tid; v < vecs; v += GAN_THREADS) {
        float4 s = gan_combine4(x, routed, shared_down, row_vec + u64(v), g, flags);
        if (save_sum) {
            gan_st4(sum_out, row_vec + u64(v), s, sum_bf16);
        }
        ss = fmaf(s.x, s.x, ss);
        ss = fmaf(s.y, s.y, ss);
        ss = fmaf(s.z, s.z, ss);
        ss = fmaf(s.w, s.w, ss);
        if (slot == 0u) c0 = s;
        else if (slot == 1u) c1 = s;
        slot++;
    }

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
        for (u32 off = GAN_WARPS >> 1u; off > 0u; off >>= 1u) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        }
        if (lane == 0u) {
            sm_inv = rsqrtf(acc / float(width) + eps);
        }
    }
    prim::block_sync();

    float inv = sm_inv;
    bool weighted = (flags & GAN_WEIGHTED) != 0u;
    bool plus_one = (flags & GAN_PLUS_ONE) != 0u;
    bool w_bf16 = (flags & GAN_W_BF16) != 0u;
    bool out_bf16 = (flags & GAN_OUT_BF16) != 0u;

    slot = 0u;
    for (u32 v = tid; v < vecs; v += GAN_THREADS) {
        float4 s;
        if (slot == 0u) s = c0;
        else if (slot == 1u) s = c1;
        else s = gan_combine4(x, routed, shared_down, row_vec + u64(v), g, flags);
        float4 y = make_float4(s.x * inv, s.y * inv, s.z * inv, s.w * inv);
        if (weighted) {
            float4 w = gan_ld4(weight, u64(v), w_bf16);
            if (plus_one) {
                y.x = y.x + y.x * w.x;
                y.y = y.y + y.y * w.y;
                y.z = y.z + y.z * w.z;
                y.w = y.w + y.w * w.w;
            } else {
                y.x *= w.x;
                y.y *= w.y;
                y.z *= w.z;
                y.w *= w.w;
            }
        }
        gan_st4(out, row_vec + u64(v), y, out_bf16);
        slot++;
    }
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
    TESSERA_PDL();
    u32 row = blockIdx.y;
    u32 vecs = width >> 2u;
    u32 v = blockIdx.x * GAN_THREADS + threadIdx.x;
    if (row >= rows || v >= vecs) return;

    float g = gan_gate(scale, row, flags);
    float4 s = gan_combine4(x, routed, shared_down, u64(row) * u64(vecs) + u64(v), g, flags);
    gan_st4(out, u64(row) * u64(vecs) + u64(v), s, (flags & GAN_OUT_BF16) != 0u);
}

#endif  // defined(TESSERA_CUDA)
