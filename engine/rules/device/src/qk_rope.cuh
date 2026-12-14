// QK RMSNorm and MRoPE inputs, frequencies and angles.
#include <tessera/1/core>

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

// Sine and cosine rounded to BF16, as in PyTorch.
TESSERA_FN void qk_rope_bf16(float* sn, float* cs) {
    u32 p = prim::to_bf16x2(*cs, *sn);
    *cs = __uint_as_float(p << 16u);
    *sn = __uint_as_float(p & 0xFFFF0000u);
}

}  // namespace
#endif
