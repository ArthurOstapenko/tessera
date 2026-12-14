// Zero-im2col narrow CUDA 3x3 near convolution.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

constexpr u32 NN_THREADS = 256u;
constexpr u32 NN_WARPS = 8u;
constexpr u32 NN_OUT_ROWS = 64u;
constexpr u32 NN_MIN_BLK = 2u;

TESSERA_FN float nn_ld(const void* p, u64 idx, bool bf16) {
    if (bf16) return prim::from_bf16(__ldg(static_cast<const u16*>(p) + idx));
    return __ldg(static_cast<const float*>(p) + idx);
}

TESSERA_FN void nn_st(void* p, u64 idx, float v, bool bf16) {
    if (bf16) static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

// Launch values both kernels read.
struct NnArgs {
    const void* x;
    float* sw;
    const u32* ids;
    const void* bias;
    void* out;
    u32 rows, pixels, in_pixels, cin, cout, taps, k;
    bool x_bf16, y_bf16, has_bias, b_bf16;
};

// One `near_narrow_out` row, summed over its lanes.
template <u32 MAX_CO, bool VEC8>
TESSERA_FN void near_narrow_out_row(const NnArgs& a, u32 row, u32 lane, bool live) {
    // `VEC8`: 16 lanes a row, eight bf16 inputs a load.
    constexpr u32 LANES = VEC8 ? 16u : 32u;
    const u32 p = row % a.pixels;
    const u32 batch = row / a.pixels;
    const u64 base = u64(batch) * u64(a.in_pixels) * u64(a.cin);
    const u32 id_off = p * a.taps;

    float acc[MAX_CO];
#pragma unroll
    for (u32 co = 0u; co < MAX_CO; co++) acc[co] = 0.0f;

    for (u32 t = 0u; live && t < a.taps; t++) {
        const u32 id = a.ids[id_off + t];
        if (id >= a.in_pixels) continue;
        const u64 x_row = base + u64(id) * u64(a.cin);
        const u32 t_off = t * a.cin;
        if (!VEC8) {
            for (u32 c = lane; c < a.cin; c += 32u) {
                const float xv = nn_ld(a.x, x_row + u64(c), a.x_bf16);
                const u32 col = t_off + c;
#pragma unroll
                for (u32 co = 0u; co < MAX_CO; co++) {
                    if (co < a.cout) acc[co] = fmaf(xv, a.sw[co * a.k + col], acc[co]);
                }
            }
            continue;
        }
        const u16* xh = static_cast<const u16*>(a.x);
        for (u32 c = lane << 3u; c < a.cin; c += 128u) {
            const uint4 h = __ldg(reinterpret_cast<const uint4*>(xh + x_row + u64(c)));
            const float xs[8] = {
                __uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u),
                __uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
                __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u)};
            const u32 col = t_off + c;
#pragma unroll
            for (u32 co = 0u; co < MAX_CO; co++) {
                if (co < a.cout) {
                    const float* wp = a.sw + (co * a.k + col) / 8u * 9u;
                    float v = acc[co];
#pragma unroll
                    for (u32 j = 0u; j < 8u; j++) v = fmaf(xs[j], wp[j], v);
                    acc[co] = v;
                }
            }
        }
    }

#pragma unroll
    for (u32 co = 0u; co < MAX_CO; co++) {
        if (co < a.cout) {
            float v = acc[co];
#pragma unroll
            for (u32 mask = LANES / 2u; mask >= 1u; mask >>= 1u) {
                v += __shfl_xor_sync(0xffffffffu, v, mask);
            }
            if (live && lane == 0u) {
                if (a.has_bias) v += nn_ld(a.bias, u64(co), a.b_bf16);
                nn_st(a.out, u64(row) * u64(a.cout) + u64(co), v, a.y_bf16);
            }
        }
    }
}

// `PER` rows for each group of `LANES` threads.
template <bool VEC8>
TESSERA_FN void near_narrow_out_rows(const NnArgs& a) {
    constexpr u32 LANES = VEC8 ? 16u : 32u;
    constexpr u32 PER = VEC8 ? 4u : 8u;
    const u32 lane = threadIdx.x % LANES;
    const u32 base = blockIdx.x * NN_OUT_ROWS + threadIdx.x / LANES * PER;
    // Both half-warps reach every shuffle, live rows or not.
    for (u32 pr = 0u; pr < PER; pr++) {
        const u32 row = base + pr;
        const bool live = row < a.rows;
        if (VEC8 ? !__any_sync(0xffffffffu, live) : !live) break;
        if (a.cout <= 4u) {
            near_narrow_out_row<4u, VEC8>(a, row, lane, live);
        } else {
            near_narrow_out_row<16u, VEC8>(a, row, lane, live);
        }
    }
}

// One `near_narrow_in` row: a warp gathers its patch to SMEM.
TESSERA_FN void near_narrow_in_row(const NnArgs& a) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 row = blockIdx.x * NN_WARPS + warp;
    if (row >= a.rows) return;

    const u32 p = row % a.pixels;
    const u32 batch = row / a.pixels;
    const u64 base = u64(batch) * u64(a.in_pixels) * u64(a.cin);
    const u32 id_off = p * a.taps;
    float* wx = a.sw + a.cout * a.k + warp * a.k;

    for (u32 i = lane; i < a.k; i += 32u) {
        const u32 t = i / a.cin;
        const u32 c = i - t * a.cin;
        const u32 id = a.ids[id_off + t];
        wx[i] = (id < a.in_pixels) ? nn_ld(a.x, base + u64(id) * u64(a.cin) + u64(c), a.x_bf16)
                                   : 0.0f;
    }
    __syncwarp();

    for (u32 co = lane; co < a.cout; co += 32u) {
        float acc = 0.0f;
        const float* wr = a.sw + co * a.k;
        for (u32 i = 0u; i < a.k; i++) {
            acc = fmaf(wx[i], wr[i], acc);
        }
        if (a.has_bias) acc += nn_ld(a.bias, u64(co), a.b_bf16);
        nn_st(a.out, u64(row) * u64(a.cout) + u64(co), acc, a.y_bf16);
    }
}

// Both kernels load all weights to SMEM as f32 first.
template <bool NARROW_IN>
TESSERA_FN void near_narrow(const void* __restrict__ x, const void* __restrict__ w,
                            const u32* __restrict__ ids, const void* __restrict__ bias,
                            void* __restrict__ out, u32 rows, u32 pixels, u32 in_pixels,
                            u32 cin, u32 cout, u32 taps, u32 flags) {
    extern __shared__ float sw[];
    const NnArgs a{x, sw, ids, bias, out, rows, pixels, in_pixels, cin, cout, taps, taps * cin,
                   (flags & 1u) != 0u, (flags & 4u) != 0u, (flags & 8u) != 0u, (flags & 16u) != 0u};
    const u32 w_elems = cout * a.k;
    // Padding a word per 8 weights spreads lanes over banks.
    const bool vec8 = !NARROW_IN && a.x_bf16 && (cin & 7u) == 0u;
    for (u32 i = threadIdx.x; i < w_elems; i += NN_THREADS) {
        sw[vec8 ? i + (i >> 3u) : i] = nn_ld(w, u64(i), (flags & 2u) != 0u);
    }
    __syncthreads();
    if (NARROW_IN) {
        near_narrow_in_row(a);
    } else if (vec8) {
        near_narrow_out_rows<true>(a);
    } else {
        near_narrow_out_rows<false>(a);
    }
}

}  // namespace

#define NEAR_NARROW_ENTRY(NAME, NARROW_IN)                                                     \
    extern "C" __global__ __launch_bounds__(NN_THREADS, NN_MIN_BLK) void NAME(                \
        const void* __restrict__ x, const void* __restrict__ w, const u32* __restrict__ ids,  \
        const void* __restrict__ bias, void* __restrict__ out, u32 rows, u32 pixels,         \
        u32 in_pixels, u32 cin, u32 cout, u32 taps, u32 flags) {                             \
        near_narrow<NARROW_IN>(                                                               \
            x, w, ids, bias, out, rows, pixels, in_pixels, cin, cout, taps, flags);           \
    }
// Narrow output channels (`cout <= 16`), weights in SMEM.
NEAR_NARROW_ENTRY(near_narrow_out, false)
// Narrow input channels (`cin <= 16`), weights and patch in SMEM.
NEAR_NARROW_ENTRY(near_narrow_in, true)
#undef NEAR_NARROW_ENTRY

#endif
