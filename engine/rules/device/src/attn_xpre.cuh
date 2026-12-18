// Shared attention loads and outputs, QK norm and MRoPE inputs.
#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)
using namespace tessera;
namespace {
TESSERA_FN void attn_cp16(void* dst, const void* src, u32 bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 a = u32(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(src), "r"(bytes)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(dst) =
        bytes ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

#if defined(SAGE_XPRE) || defined(FA2_XPRE)
// Rounded output and magnitude bits for packing.
TESSERA_FN float attn_xval(float v, u32& mag) {
#if defined(SAGE_Y_BF16) || defined(FA2_Y_BF16)
    u32 b = mma::f32x2_to_bf16x2(v, v) & 0xffff0000u;
    mag = (b >> 16u) & 0x7fffu;
    return __uint_as_float(b);
#else
    mag = __float_as_uint(v) & 0x7fffffffu;
    return v;
#endif
}

// Block rows as the prep's MXFP8 tiles and scales.
TESSERA_FN void attn_xpre(const float o[32][4], float i0, float i1, bool ok0, bool ok1, u8* xbuf,
                        u32 m, u32 by, u32 hq, u32 heads) {
    constexpr u32 D = 256, BQ = 128, THREADS = 256;
    extern __shared__ __align__(16) uint4 attn_dyn[];
    u8 (*stage)[D] = reinterpret_cast<u8 (*)[D]>(attn_dyn);
    u32* sc = reinterpret_cast<u32*>(stage + BQ);
    u32 tid = threadIdx.x, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 r0 = (tid >> 5u) * 16u + g;
#if defined(SAGE_Y_BF16) || defined(FA2_Y_BF16)
    const u32 nan_mag = 0x7f80u;
#else
    const u32 nan_mag = 0x7f800000u;
#endif
    prim::block_sync();
    u32 sc0[2] = {}, sc1[2] = {};
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
#pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            // Two passes over `o`: the block maximum, then the codes.
            bool ok = h == 0u ? ok0 : ok1;
            float ii = h == 0u ? i0 : i1;
            u32 mg = 0u, a = 0u;
#pragma unroll
            for (u32 c = 0u; c < 8u; c++) {
                attn_xval(o[4u * j + (c >> 1u)][2u * h + (c & 1u)] * ii, a);
                mg = max(mg, a);
            }
            mg = ok ? mg : 0u;
#pragma unroll
            for (u32 sh = 1u; sh <= 2u; sh <<= 1u) mg = max(mg, __shfl_xor_sync(0xffffffffu, mg, sh));
            float inv = 1.0f;
#if defined(SAGE_Y_BF16) || defined(FA2_Y_BF16)
            float amax = __uint_as_float(mg << 16u);
#else
            float amax = __uint_as_float(mg);
#endif
            u32 e = !ok ? 127u : (mg > nan_mag ? 0xffu : mma::mx_scale(amax, inv));
            inv = ok ? inv : 0.0f;
            u32* dst = h == 0u ? sc0 : sc1;
            dst[j >> 2u] |= (e & 0xffu) << ((j & 3u) << 3u);
#pragma unroll
            for (u32 c = 0u; c < 4u; c++) {
                const float* oc = o[4u * j + c];
                float x0 = ok ? attn_xval(oc[2u * h] * ii, a) : 0.0f;
                float x1 = ok ? attn_xval(oc[2u * h + 1u] * ii, a) : 0.0f;
                *reinterpret_cast<u16*>(&stage[r0 + 8u * h][(4u * j + c) * 8u + 2u * t]) =
                    u16(mma::f2_e4m3x2(x0 * inv, x1 * inv));
            }
        }
    }
    if (t == 0u) {
        sc[r0 * 2u] = sc0[0]; sc[r0 * 2u + 1u] = sc0[1];
        sc[(r0 + 8u) * 2u] = sc1[0]; sc[(r0 + 8u) * 2u + 1u] = sc1[1];
    }
    prim::block_sync();
    // 128-row, 64-byte tiles, swizzled like the prep.
    u64 k = u64(heads) * D, ns = k >> 6u, np = k >> 7u;
    u32* xq = reinterpret_cast<u32*>(xbuf);
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 idx = tid + i * THREADS, row = idx >> 4u, sl = (idx >> 2u) & 3u, c16 = idx & 3u;
        u32* tile = xq + (u64(by) * ns + hq * 4u + sl) * 2048ull;
        *reinterpret_cast<uint4*>(&tile[(row << 4u) + ((c16 ^ ((row >> 1u) & 3u)) << 2u)]) =
            *reinterpret_cast<const uint4*>(&stage[row][sl * 64u + c16 * 16u]);
    }
    u32* xs = reinterpret_cast<u32*>(xbuf + u64((m + 127u) & ~127u) * k);
    if (tid < BQ) {
        xs[(u64(by) * np + hq * 2u) * 128ull + tid] = sc[tid * 2u];
        xs[(u64(by) * np + hq * 2u + 1u) * 128ull + tid] = sc[tid * 2u + 1u];
    }
}
#endif
}  // namespace
#endif

// QK RMSNorm and MRoPE inputs, frequencies and angles.
#if defined(TESSERA_CUDA)
using namespace tessera;

// Last MRoPE and RMSNorm parameters of a QK norm kernel.
#define QK_ROPE_PARAMS u32 axes, u32 s0, u32 s1, u32 s2, float theta, float eps_q, float eps_k, u32 flags
// Parameters of a packed prep that reads one QKV row.
#define QK_PREP_PARAMS(SRC)                                                                     \
    const SRC* __restrict__ qkv, const void* __restrict__ wq, const void* __restrict__ wk,     \
        const u32* __restrict__ coords, u8* __restrict__ out, float scale, u32 m, u32 heads, \
        u32 kv_heads, u32 stride, u32 q_off, u32 k_off, u32 v_off, QK_ROPE_PARAMS
// The `QkRope` of a kernel with `QK_ROPE_PARAMS`.
#define QK_ROPE(WQ, WK, COORDS) QkRope{WQ, WK, COORDS, axes, s0, s1, s2, flags, theta, eps_q, eps_k}

namespace {

// RMSNorm and MRoPE inputs of a fused QKV row.
struct QkRope {
    const void* wq;
    const void* wk;
    const u32* coords;
    u32 axes, s0, s1, s2, flags;
    float theta, eps_q, eps_k;
};

// MRoPE axis and inverse frequency of pair `p`.
TESSERA_FN float qk_rope_freq(const QkRope& rp, u32 p, u32 width, bool interleaved, u32& axis) {
    u32 sec = p, denom = width;
    axis = 0u;
    if (interleaved) {
        u32 rem = p % 3u;
        axis = (rem == 1u && p < rp.s1 * 3u) ? 1u : ((rem == 2u && p < rp.s2 * 3u) ? 2u : 0u);
    } else if (p < rp.s0) {
        denom = 2u * rp.s0;
    } else if (p < rp.s0 + rp.s1) {
        axis = 1u;
        sec = p - rp.s0;
        denom = 2u * rp.s1;
    } else {
        axis = 2u;
        sec = p - rp.s0 - rp.s1;
        denom = 2u * rp.s2;
    }
    // Same f32 math as the interpreter's MRoPE angle.
    return powf(rp.theta, -float(2u * sec) / float(denom));
}

// Sine and cosine, reduced in f64 for the fast intrinsic.
TESSERA_FN void qk_rope_sincos(float angle, float* sn, float* cs) {
    double a = double(angle);
    double turns = rint(a * 0.15915494309189533577);
    __sincosf(float(a - turns * 6.28318530717958647692), sn, cs);
}

}  // namespace
#endif
