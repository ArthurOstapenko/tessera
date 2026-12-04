// Multi-output CUDA BF16 decode GEMV sharing one activation row.

#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)

using namespace tessera;

#ifndef BM_WARPS
#define BM_WARPS 8
#endif
#ifndef BM_NARROW_WARPS
#define BM_NARROW_WARPS 4
#endif
#ifndef BM_BLK
#define BM_BLK 2
#endif

constexpr u32 BM_NARROW_STEP = BM_NARROW_WARPS << 8u;

namespace {

TESSERA_FN uint4 bm_ld_nc4(const void* p) {
    u32 d[4];
    mma::ld_nc_v4(reinterpret_cast<const u8*>(p), d);
    return make_uint4(d[0], d[1], d[2], d[3]);
}

TESSERA_FN float bm_warp_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    return v + __shfl_down_sync(0xffffffffu, v, 1);
}

TESSERA_FN float bm_dot4(float acc, u32 h0, u32 h1, float4 xv) {
    return fmaf(__uint_as_float(h0 << 16u), xv.x,
                fmaf(__uint_as_float(h0 & 0xFFFF0000u), xv.y,
                     fmaf(__uint_as_float(h1 << 16u), xv.z,
                          fmaf(__uint_as_float(h1 & 0xFFFF0000u), xv.w, acc))));
}

template <bool X_BF16>
TESSERA_FN float4 bm_load_x4(const void* xp, u32 off) {
    if constexpr (X_BF16) {
        uint2 u = __ldg(reinterpret_cast<const uint2*>(static_cast<const u16*>(xp) + off));
        return make_float4(
            __uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
            __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u));
    } else {
        return __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(xp) + off));
    }
}

template <bool X_BF16>
TESSERA_FN float bm_dot8_step(float acc, const void* xp, const u16* wr, u32 i) {
    uint4 h = bm_ld_nc4(wr + i);
    acc = bm_dot4(acc, h.x, h.y, bm_load_x4<X_BF16>(xp, i));
    return bm_dot4(acc, h.z, h.w, bm_load_x4<X_BF16>(xp, i + 4u));
}

template <bool X_BF16>
TESSERA_FN float bm_dot8_pair(float acc, const void* xp, const u16* wr, u32 i0, u32 i1) {
    uint4 h0 = bm_ld_nc4(wr + i0);
    uint4 h1 = bm_ld_nc4(wr + i1);
    acc = bm_dot4(acc, h0.x, h0.y, bm_load_x4<X_BF16>(xp, i0));
    acc = bm_dot4(acc, h0.z, h0.w, bm_load_x4<X_BF16>(xp, i0 + 4u));
    acc = bm_dot4(acc, h1.x, h1.y, bm_load_x4<X_BF16>(xp, i1));
    return bm_dot4(acc, h1.z, h1.w, bm_load_x4<X_BF16>(xp, i1 + 4u));
}

TESSERA_FN float bm_act(float s, u32 mode, float a, float b) {
    if (mode == 1u) {
        float x = s * a;
        return x / (1.0f + expf(-x));
    }
    if (mode == 2u) {
        return b / (1.0f + expf(-(s * a)));
    }
    return s;
}

TESSERA_FN void bm_store(void* yp, u32 row, float v, bool y_bf16) {
    if (y_bf16) {
        static_cast<u16*>(yp)[row] = mma::f32_to_bf16(v);
    } else {
        static_cast<float*>(yp)[row] = v;
    }
}

struct BmSlot {
    const u16* w;
    void* y;
    u32 local;
    u32 mode;
    float a;
    float b;
    bool y_bf16;
};

template <bool X_BF16>
TESSERA_FN void bm_run_wide(const void* xp, BmSlot s, u32 k) {
    u32 lane = threadIdx.x & 31u;
    const u16* wr = s.w + u64(s.local) * u64(k);
    float acc = 0.0f;
    u32 i = lane << 3u;
    for (; i + 256u < k; i += 512u) {
        acc = bm_dot8_pair<X_BF16>(acc, xp, wr, i, i + 256u);
    }
    if (i < k) {
        acc = bm_dot8_step<X_BF16>(acc, xp, wr, i);
    }
    float v = bm_warp_sum(acc);
    if (lane == 0u) {
        bm_store(s.y, s.local, bm_act(v, s.mode, s.a, s.b), s.y_bf16);
    }
}

template <bool X_BF16>
TESSERA_FN void bm_run_narrow(const void* xp, BmSlot s, u32 k) {
    __shared__ float part[BM_NARROW_WARPS];
    u32 tid = threadIdx.x;
    const u16* wr = s.w + u64(s.local) * u64(k);
    float acc = 0.0f;
    u32 i = tid << 3u;
    for (; i + BM_NARROW_STEP < k; i += BM_NARROW_STEP << 1u) {
        acc = bm_dot8_pair<X_BF16>(acc, xp, wr, i, i + BM_NARROW_STEP);
    }
    if (i < k) {
        acc = bm_dot8_step<X_BF16>(acc, xp, wr, i);
    }
    float ws = bm_warp_sum(acc);
    if ((tid & 31u) == 0u) part[tid >> 5u] = ws;
    prim::block_sync();
    if (tid == 0u) {
        float v = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < BM_NARROW_WARPS; wi++) v += part[wi];
        bm_store(s.y, s.local, bm_act(v, s.mode, s.a, s.b), s.y_bf16);
    }
}

template <bool NARROW, bool X_BF16>
TESSERA_FN void bm_dispatch(
    const void* xp,
    const u16* w0, const u16* w1, const u16* w2, const u16* w3,
    void* y0, void* y1, void* y2, void* y3,
    u32 n0, u32 n1, u32 n2, u32 n3, u32 k,
    u32 m0, float a0, float b0,
    u32 m1, float a1, float b1,
    u32 m2, float a2, float b2,
    u32 m3, float a3, float b3,
    u32 y_mask) {
    u32 row = NARROW ? blockIdx.x : (blockIdx.x * BM_WARPS + (threadIdx.x >> 5u));
    BmSlot s;
    if (row < n0) {
        s = {w0, y0, row, m0, a0, b0, (y_mask & 1u) != 0u};
    } else if ((row -= n0) < n1) {
        s = {w1, y1, row, m1, a1, b1, (y_mask & 2u) != 0u};
    } else if ((row -= n1) < n2) {
        s = {w2, y2, row, m2, a2, b2, (y_mask & 4u) != 0u};
    } else if ((row -= n2) < n3) {
        s = {w3, y3, row, m3, a3, b3, (y_mask & 8u) != 0u};
    } else {
        return;
    }
    if constexpr (NARROW) {
        bm_run_narrow<X_BF16>(xp, s, k);
    } else {
        bm_run_wide<X_BF16>(xp, s, k);
    }
}

}  // namespace

#define BM_ENTRY(NAME, NARROW, XB, TH)                                                             \
    extern "C" __global__ __launch_bounds__((TH), BM_BLK) void NAME(                               \
        const void* __restrict__ xp, const u16* __restrict__ w0, const u16* __restrict__ w1,       \
        const u16* __restrict__ w2, const u16* __restrict__ w3, void* __restrict__ y0,             \
        void* __restrict__ y1, void* __restrict__ y2, void* __restrict__ y3,                       \
        u32 n0, u32 n1, u32 n2, u32 n3, u32 k,                                                     \
        u32 m0, float a0, float b0, u32 m1, float a1, float b1, u32 m2, float a2, float b2,        \
        u32 m3, float a3, float b3, u32 y_mask) {                                                  \
        bm_dispatch<NARROW, XB>(                                                                   \
            xp, w0, w1, w2, w3, y0, y1, y2, y3, n0, n1, n2, n3, k,                                 \
            m0, a0, b0, m1, a1, b1, m2, a2, b2, m3, a3, b3, y_mask);                               \
    }

BM_ENTRY(bm_wide_f32, false, false, BM_WARPS * 32)
BM_ENTRY(bm_wide_bf16, false, true, BM_WARPS * 32)
BM_ENTRY(bm_narrow_f32, true, false, BM_NARROW_WARPS * 32)
BM_ENTRY(bm_narrow_bf16, true, true, BM_NARROW_WARPS * 32)

#undef BM_ENTRY

#endif  // defined(TESSERA_CUDA)
