#include <metal_stdlib>
using namespace metal;

// Branchless zero-subnormal decode of four E2M1 nibbles from two bytes.
static inline half4 mx4_e2m1_2b(uchar a, uchar b) {
    ushort4 nib = ushort4(a & 15u, a >> 4u, b & 15u, b >> 4u);
    ushort4 s = (nib & 8u) << 12u;
    ushort4 m = nib & 7u;
    ushort4 hi = ushort4(0x3800u) + (m << 9u);
    ushort4 lo = select(ushort4(0u), ushort4(0x3800u), m == 1u);
    return as_type<half4>(s | select(hi, lo, m < 2u));
}

// Decodes eight MXFP4 weights and shared E8M0 scale for `sub`.
template <typename V>
static inline void mx4_decode8(
    device const uchar *b, uint sub, thread float &sc, thread V &a, thread V &c) {
    sc = as_type<float>(uint(b[0]) << 23u);
    uchar4 p = uchar4(*(device const packed_uchar4 *)(b + 1u + sub * 4u));
    a = V(mx4_e2m1_2b(p.x, p.y));
    c = V(mx4_e2m1_2b(p.z, p.w));
}

// Applies optional ReLU^2 or tanh-clamped ReLU^2 post-op.
static inline float mx4_post(float v, uint post, float cap) {
    if (post == 1u) {
        float r = max(v, 0.0f);
        return r * r;
    }
    if (post == 2u) {
        if (v <= 0.0f) return 0.0f;
        float r = tanh(min(v * (1.0f / cap), 10.0f)) * cap;
        return r * r;
    }
    return v;
}

#if __METAL_VERSION__ >= 400
#include <metal_tensor>

// Applies optional post-op and stores cooperative accumulator tile.
template <typename Acc>
static inline void mm_tx_store(
    thread Acc &acc, device uchar *out, uint m, uint n,
    uint row0, uint col0, uint rem_m, uint rem_n, uint sy, uint epi, float cap) {
    if (epi & 192u) {
        uint post = (epi & 128u) ? 2u : 1u;
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = mx4_post(acc[i], post, cap);
        }
    }
    if (epi & 512u) {
        device bfloat *dst = (device bfloat *)out + (ulong(sy) * ulong(m) + ulong(row0)) * n + col0;
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto at = acc.get_multidimensional_index(i);
                uint col = uint(at[0]), row = uint(at[1]);
                if (row < rem_m && col < rem_n) dst[ulong(row) * n + col] = bfloat(acc[i]);
            }
        }
    } else {
        device float *dst = (device float *)out + ulong(sy) * ulong(m) * ulong(n);
        acc.store(tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            dst + ulong(row0) * n + col0,
            dextents<int32_t, 2>(int(rem_n), int(rem_m)),
            array<int32_t, 2>({1, int(n)})));
    }
}
#endif
