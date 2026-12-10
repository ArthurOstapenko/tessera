// Fused CUDA QKV slice, head RMSNorm, and MRoPE rotation.

#include <tessera/1/core>

#if defined(TESSERA_CUDA)
using namespace tessera;

#define QNR_THREADS 256u
#define QNR_WARPS 8u
#define QNR_MIN_BLK 4u

namespace {

constexpr u32 QNR_X_BF16 = 1u << 0u;
constexpr u32 QNR_WQ_BF16 = 1u << 1u;
constexpr u32 QNR_WK_BF16 = 1u << 2u;
constexpr u32 QNR_OUT_BF16 = 1u << 3u;
constexpr u32 QNR_INTERLEAVED = 1u << 4u;
constexpr u32 QNR_HAS_K = 1u << 5u;

TESSERA_FN float4 qnr_ld4(const void* p, u64 idx4, bool bf16) {
    if (bf16) {
        uint2 h = static_cast<const uint2*>(p)[idx4];
        return make_float4(
            __uint_as_float(h.x << 16u),
            __uint_as_float(h.x & 0xFFFF0000u),
            __uint_as_float(h.y << 16u),
            __uint_as_float(h.y & 0xFFFF0000u));
    }
    return static_cast<const float4*>(p)[idx4];
}

TESSERA_FN void qnr_st4(void* p, u64 idx4, float4 v, bool bf16) {
    if (bf16) {
        static_cast<uint2*>(p)[idx4] =
            make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
        return;
    }
    static_cast<float4*>(p)[idx4] = v;
}

TESSERA_FN void qnr_norm_rot_heads(
    const void* src,
    const void* weight,
    void* out,
    const float* sm_cos,
    const float* sm_sin,
    u64 src_row4,
    u32 col_off4,
    u64 dst_row4,
    u32 heads,
    u32 width,
    float eps,
    bool x_bf16,
    bool w_bf16,
    bool out_bf16,
    u32 warp,
    u32 lane) {
    u32 pairs = width >> 1u;
    u32 pairs4 = pairs >> 2u;
    u32 width4 = width >> 2u;
    for (u32 h = warp; h < heads; h += QNR_WARPS) {
        u64 s_base = src_row4 + u64(col_off4) + u64(h) * u64(width4);
        u64 d_base = dst_row4 + u64(h) * u64(width4);
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b = a;
        float ss = 0.0f;
        if (lane < pairs4) {
            a = qnr_ld4(src, s_base + u64(lane), x_bf16);
            b = qnr_ld4(src, s_base + u64(pairs4 + lane), x_bf16);
            ss = fmaf(a.x, a.x, ss);
            ss = fmaf(a.y, a.y, ss);
            ss = fmaf(a.z, a.z, ss);
            ss = fmaf(a.w, a.w, ss);
            ss = fmaf(b.x, b.x, ss);
            ss = fmaf(b.y, b.y, ss);
            ss = fmaf(b.z, b.z, ss);
            ss = fmaf(b.w, b.w, ss);
        }
#pragma unroll
        for (u32 off = 16u; off > 0u; off >>= 1u) {
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        }
        float inv = rsqrtf(ss / float(width) + eps);
        if (lane < pairs4) {
            float4 wa = qnr_ld4(weight, u64(lane), w_bf16);
            float4 wb = qnr_ld4(weight, u64(pairs4 + lane), w_bf16);
            a.x *= inv * wa.x; a.y *= inv * wa.y; a.z *= inv * wa.z; a.w *= inv * wa.w;
            b.x *= inv * wb.x; b.y *= inv * wb.y; b.z *= inv * wb.z; b.w *= inv * wb.w;
            float4 c = *reinterpret_cast<const float4*>(&sm_cos[lane << 2u]);
            float4 sn = *reinterpret_cast<const float4*>(&sm_sin[lane << 2u]);
            float4 oa = make_float4(
                a.x * c.x - b.x * sn.x,
                a.y * c.y - b.y * sn.y,
                a.z * c.z - b.z * sn.z,
                a.w * c.w - b.w * sn.w);
            float4 ob = make_float4(
                a.x * sn.x + b.x * c.x,
                a.y * sn.y + b.y * c.y,
                a.z * sn.z + b.z * c.z,
                a.w * sn.w + b.w * c.w);
            qnr_st4(out, d_base + u64(lane), oa, out_bf16);
            qnr_st4(out, d_base + u64(pairs4 + lane), ob, out_bf16);
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(QNR_THREADS, QNR_MIN_BLK) void cuda_qkv_norm_mrope_k(
    const void* __restrict__ src,
    const void* __restrict__ w_q,
    const void* __restrict__ w_k,
    const u32* __restrict__ coords,
    void* __restrict__ out_q,
    void* __restrict__ out_k,
    u32 positions,
    u32 q_heads,
    u32 k_heads,
    u32 width,
    u32 src_stride4,
    u32 q_off4,
    u32 k_off4,
    u32 axes,
    u32 s0,
    u32 s1,
    u32 s2,
    float theta,
    float eps_q,
    float eps_k,
    u32 flags) {
    TESSERA_PDL();
    u32 row = blockIdx.x;
    if (row >= positions) return;

    alignas(16) __shared__ float sm_cos[128];
    alignas(16) __shared__ float sm_sin[128];

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 pairs = width >> 1u;
    bool interleaved = (flags & QNR_INTERLEAVED) != 0u;

    if (tid < pairs) {
        u32 pair = tid;
        u32 axis = 0u;
        u32 sec_pair = pair;
        u32 denom = width;
        if (interleaved) {
            u32 rem = pair % 3u;
            if (rem == 1u && pair < s1 * 3u) axis = 1u;
            else if (rem == 2u && pair < s2 * 3u) axis = 2u;
        } else {
            if (pair < s0) {
                axis = 0u; sec_pair = pair; denom = 2u * s0;
            } else if (pair < s0 + s1) {
                axis = 1u; sec_pair = pair - s0; denom = 2u * s1;
            } else {
                axis = 2u; sec_pair = pair - s0 - s1; denom = 2u * s2;
            }
        }
        double pos = double(coords[u64(row) * u64(axes) + u64(axis)]);
        u64 tbits = static_cast<u64>(__double_as_longlong(double(theta)));
        int texp = int((tbits >> 52u) & 0x7FFu) - 1023;
        double tm = __longlong_as_double(
            static_cast<long long>((tbits & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull));
        double tu = (tm - 1.0) / (tm + 1.0);
        double tu2 = tu * tu;
        double ln_m = 2.0 * tu
            * (1.0 + tu2 * (1.0 / 3.0 + tu2 * (1.0 / 5.0 + tu2 * (1.0 / 7.0 + tu2 * (1.0 / 9.0 + tu2 / 11.0)))));
        double lg_theta = double(texp) + ln_m * 1.4426950408889634074;
        double earg = -lg_theta * (double(2u * sec_pair) / double(denom));
        double ek_f = floor(earg);
        int ek = int(ek_f);
        double ez = (earg - ek_f) * 0.69314718055994530942;
        double em = 1.0 + ez * (1.0 + ez * (0.5 + ez * (1.0 / 6.0 + ez * (1.0 / 24.0
            + ez * (1.0 / 120.0 + ez * (1.0 / 720.0 + ez * (1.0 / 5040.0 + ez / 40320.0)))))));
        double epow = __longlong_as_double(static_cast<long long>(ek + 1023) << 52);
        double inv_f = em * epow;
        double angle = pos * inv_f;
        double turns = rint(angle * 0.15915494309189533577);
        float red = float(angle - turns * 6.28318530717958647692);
        sm_cos[pair] = __cosf(red);
        sm_sin[pair] = __sinf(red);
    }
    prim::block_sync();

    bool x_bf16 = (flags & QNR_X_BF16) != 0u;
    bool wq_bf16 = (flags & QNR_WQ_BF16) != 0u;
    bool wk_bf16 = (flags & QNR_WK_BF16) != 0u;
    bool out_bf16 = (flags & QNR_OUT_BF16) != 0u;
    u64 src_row4 = u64(row) * u64(src_stride4);
    u32 width4 = width >> 2u;

    qnr_norm_rot_heads(
        src, w_q, out_q, sm_cos, sm_sin,
        src_row4, q_off4, u64(row) * u64(q_heads) * u64(width4),
        q_heads, width, eps_q, x_bf16, wq_bf16, out_bf16, warp, lane);

    if ((flags & QNR_HAS_K) != 0u) {
        qnr_norm_rot_heads(
            src, w_k, out_k, sm_cos, sm_sin,
            src_row4, k_off4, u64(row) * u64(k_heads) * u64(width4),
            k_heads, width, eps_k, x_bf16, wk_bf16, out_bf16, warp, lane);
    }
}

#endif  // defined(TESSERA_CUDA)
