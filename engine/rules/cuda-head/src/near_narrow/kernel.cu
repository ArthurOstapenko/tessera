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

template <u32 MAX_CO>
TESSERA_FN void near_narrow_out_bf16_vec8(
    const u16* __restrict__ x,
    const float* __restrict__ sw,
    const u32* __restrict__ ids,
    const void* __restrict__ bias,
    void* __restrict__ out,
    u32 row,
    u32 pixels,
    u32 in_pixels,
    u32 cin,
    u32 cout,
    u32 taps,
    u32 k,
    u32 hlane,
    bool live,
    bool y_bf16,
    bool has_bias,
    bool b_bf16) {
    const u32 p = row % pixels;
    const u32 batch = row / pixels;
    const u64 base = u64(batch) * u64(in_pixels) * u64(cin);
    const u32 id_off = p * taps;

    float acc[MAX_CO];
#pragma unroll
    for (u32 co = 0u; co < MAX_CO; co++) acc[co] = 0.0f;

    for (u32 t = 0u; live && t < taps; t++) {
        const u32 id = ids[id_off + t];
        if (id >= in_pixels) continue;
        const u64 x_row = base + u64(id) * u64(cin);
        const u32 t_off = t * cin;
        for (u32 c = hlane << 3u; c < cin; c += 128u) {
            const uint4 h = __ldg(reinterpret_cast<const uint4*>(x + x_row + u64(c)));
            const float x0 = __uint_as_float(h.x << 16u);
            const float x1 = __uint_as_float(h.x & 0xFFFF0000u);
            const float x2 = __uint_as_float(h.y << 16u);
            const float x3 = __uint_as_float(h.y & 0xFFFF0000u);
            const float x4 = __uint_as_float(h.z << 16u);
            const float x5 = __uint_as_float(h.z & 0xFFFF0000u);
            const float x6 = __uint_as_float(h.w << 16u);
            const float x7 = __uint_as_float(h.w & 0xFFFF0000u);
            const u32 col = t_off + c;
#pragma unroll
            for (u32 co = 0u; co < MAX_CO; co++) {
                if (co < cout) {
                    const float* wp = sw + (co * k + col) / 8u * 9u;
                    float a = acc[co];
                    a = fmaf(x0, wp[0], a);
                    a = fmaf(x1, wp[1], a);
                    a = fmaf(x2, wp[2], a);
                    a = fmaf(x3, wp[3], a);
                    a = fmaf(x4, wp[4], a);
                    a = fmaf(x5, wp[5], a);
                    a = fmaf(x6, wp[6], a);
                    a = fmaf(x7, wp[7], a);
                    acc[co] = a;
                }
            }
        }
    }

#pragma unroll
    for (u32 co = 0u; co < MAX_CO; co++) {
        if (co < cout) {
            float v = acc[co];
#pragma unroll
            for (u32 mask = 8u; mask >= 1u; mask >>= 1u) {
                v += __shfl_xor_sync(0xffffffffu, v, mask);
            }
            if (live && hlane == 0u) {
                if (has_bias) v += nn_ld(bias, u64(co), b_bf16);
                nn_st(out, u64(row) * u64(cout) + u64(co), v, y_bf16);
            }
        }
    }
}

template <u32 MAX_CO>
TESSERA_FN void near_narrow_out_body(
    const void* __restrict__ x,
    const float* __restrict__ sw,
    const u32* __restrict__ ids,
    const void* __restrict__ bias,
    void* __restrict__ out,
    u32 row,
    u32 pixels,
    u32 in_pixels,
    u32 cin,
    u32 cout,
    u32 taps,
    u32 k,
    u32 lane,
    bool x_bf16,
    bool y_bf16,
    bool has_bias,
    bool b_bf16) {
    const u32 p = row % pixels;
    const u32 batch = row / pixels;
    const u64 base = u64(batch) * u64(in_pixels) * u64(cin);
    const u32 id_off = p * taps;

    float acc[MAX_CO];
#pragma unroll
    for (u32 co = 0u; co < MAX_CO; co++) acc[co] = 0.0f;

    for (u32 t = 0u; t < taps; t++) {
        const u32 id = ids[id_off + t];
        if (id >= in_pixels) continue;
        const u64 x_row = base + u64(id) * u64(cin);
        const u32 t_off = t * cin;
        for (u32 c = lane; c < cin; c += 32u) {
            const float xv = nn_ld(x, x_row + u64(c), x_bf16);
            const u32 col = t_off + c;
#pragma unroll
            for (u32 co = 0u; co < MAX_CO; co++) {
                if (co < cout) acc[co] = fmaf(xv, sw[co * k + col], acc[co]);
            }
        }
    }

#pragma unroll
    for (u32 co = 0u; co < MAX_CO; co++) {
        if (co < cout) {
            float v = acc[co];
#pragma unroll
            for (u32 mask = 16u; mask >= 1u; mask >>= 1u) {
                v += __shfl_xor_sync(0xffffffffu, v, mask);
            }
            if (lane == 0u) {
                if (has_bias) v += nn_ld(bias, u64(co), b_bf16);
                nn_st(out, u64(row) * u64(cout) + u64(co), v, y_bf16);
            }
        }
    }
}

}  // namespace

// Narrow output channels (`cout <= 16`), weights in SMEM.
extern "C" __global__ __launch_bounds__(NN_THREADS, NN_MIN_BLK) void near_narrow_out(
    const void* __restrict__ x,
    const void* __restrict__ w,
    const u32* __restrict__ ids,
    const void* __restrict__ bias,
    void* __restrict__ out,
    u32 rows,
    u32 pixels,
    u32 in_pixels,
    u32 cin,
    u32 cout,
    u32 taps,
    u32 flags) {
    extern __shared__ float sw[];
    const bool x_bf16 = (flags & 1u) != 0u;
    const bool w_bf16 = (flags & 2u) != 0u;
    const bool y_bf16 = (flags & 4u) != 0u;
    const bool has_bias = (flags & 8u) != 0u;
    const bool b_bf16 = (flags & 16u) != 0u;

    const u32 k = taps * cin;
    const u32 w_elems = cout * k;
    const u32 tid = threadIdx.x;
    // Padding a word per 8 weights spreads lanes over banks.
    const bool vec8 = x_bf16 && (cin & 7u) == 0u;
    for (u32 i = tid; i < w_elems; i += NN_THREADS) {
        sw[vec8 ? i + (i >> 3u) : i] = nn_ld(w, u64(i), w_bf16);
    }
    __syncthreads();

    if (vec8) {
        const u32 hw = tid >> 4u;
        const u32 hlane = tid & 15u;
        const u32 base = blockIdx.x * NN_OUT_ROWS + hw * 4u;
        // Both half-warps reach every shuffle, live rows or not.
        for (u32 pr = 0u; pr < 4u; pr++) {
            const u32 row = base + pr;
            const bool live = row < rows;
            if (!__any_sync(0xffffffffu, live)) break;
            if (cout <= 4u) {
                near_narrow_out_bf16_vec8<4u>(
                    static_cast<const u16*>(x), sw, ids, bias, out, row, pixels, in_pixels, cin,
                    cout, taps, k, hlane, live, y_bf16, has_bias, b_bf16);
            } else {
                near_narrow_out_bf16_vec8<16u>(
                    static_cast<const u16*>(x), sw, ids, bias, out, row, pixels, in_pixels, cin,
                    cout, taps, k, hlane, live, y_bf16, has_bias, b_bf16);
            }
        }
        return;
    }

    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 base = blockIdx.x * NN_OUT_ROWS + warp * 8u;
    for (u32 pr = 0u; pr < 8u; pr++) {
        const u32 row = base + pr;
        if (row >= rows) break;
        if (cout <= 4u) {
            near_narrow_out_body<4u>(
                x, sw, ids, bias, out, row, pixels, in_pixels, cin, cout, taps, k, lane,
                x_bf16, y_bf16, has_bias, b_bf16);
        } else {
            near_narrow_out_body<16u>(
                x, sw, ids, bias, out, row, pixels, in_pixels, cin, cout, taps, k, lane,
                x_bf16, y_bf16, has_bias, b_bf16);
        }
    }
}

// Narrow input channels (`cin <= 16`), weights and patch in SMEM.
extern "C" __global__ __launch_bounds__(NN_THREADS, NN_MIN_BLK) void near_narrow_in(
    const void* __restrict__ x,
    const void* __restrict__ w,
    const u32* __restrict__ ids,
    const void* __restrict__ bias,
    void* __restrict__ out,
    u32 rows,
    u32 pixels,
    u32 in_pixels,
    u32 cin,
    u32 cout,
    u32 taps,
    u32 flags) {
    extern __shared__ float smem[];
    const bool x_bf16 = (flags & 1u) != 0u;
    const bool w_bf16 = (flags & 2u) != 0u;
    const bool y_bf16 = (flags & 4u) != 0u;
    const bool has_bias = (flags & 8u) != 0u;
    const bool b_bf16 = (flags & 16u) != 0u;

    const u32 k = taps * cin;
    const u32 w_elems = cout * k;
    const u32 tid = threadIdx.x;
    float* sw = smem;
    float* sx = smem + w_elems;
    for (u32 i = tid; i < w_elems; i += NN_THREADS) {
        sw[i] = nn_ld(w, u64(i), w_bf16);
    }
    __syncthreads();

    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * NN_WARPS + warp;
    if (row >= rows) return;

    const u32 p = row % pixels;
    const u32 batch = row / pixels;
    const u64 base = u64(batch) * u64(in_pixels) * u64(cin);
    const u32 id_off = p * taps;
    float* wx = sx + warp * k;

    for (u32 i = lane; i < k; i += 32u) {
        const u32 t = i / cin;
        const u32 c = i - t * cin;
        const u32 id = ids[id_off + t];
        wx[i] = (id < in_pixels) ? nn_ld(x, base + u64(id) * u64(cin) + u64(c), x_bf16) : 0.0f;
    }
    __syncwarp();

    for (u32 co = lane; co < cout; co += 32u) {
        float acc = 0.0f;
        const float* wr = sw + co * k;
        for (u32 i = 0u; i < k; i++) {
            acc = fmaf(wx[i], wr[i], acc);
        }
        if (has_bias) acc += nn_ld(bias, u64(co), b_bf16);
        nn_st(out, u64(row) * u64(cout) + u64(co), acc, y_bf16);
    }
}

#endif
