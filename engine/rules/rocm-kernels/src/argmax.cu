// Wave32 HIP argmax kernels, and a fused BF16 lm_head argmax.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 ARGMAX_WARPS = ARGMAX_THREADS / 32u;

TESSERA_FN float argmax_neg_inf() {
    return __uint_as_float(0xff800000u);
}

TESSERA_FN void argmax_update(float v, u32 i, float& best, u32& arg) {
    if ((v > best) || (v == best && i < arg)) {
        best = v;
        arg = i;
    }
}

// Value of `v` in lane `lane ^ mask`.
TESSERA_FN int argmax_xor(int v, u32 mask) {
    u32 lane = (threadIdx.x & 31u) ^ mask;
    return __builtin_amdgcn_ds_bpermute(int(lane << 2u), v);
}

TESSERA_FN void argmax_wave_best(float& val, u32& idx, u32 start_mask) {
    #pragma unroll
    for (u32 mask = start_mask; mask > 0u; mask >>= 1u) {
        float ov = __builtin_bit_cast(float, argmax_xor(__builtin_bit_cast(int, val), mask));
        u32 oi = u32(argmax_xor(int(idx), mask));
        argmax_update(ov, oi, val, idx);
    }
}

// Reduces (val, idx) across a 256-thread block.
TESSERA_FN void argmax_block_best(float& val, u32& idx, u32 width, float* sm_v, u32* sm_i) {
    argmax_wave_best(val, idx, 16u);
    u32 lane = threadIdx.x & 31u;
    u32 warp = threadIdx.x >> 5u;
    if (lane == 0u) {
        sm_v[warp] = val;
        sm_i[warp] = idx;
    }
    __syncthreads();
    if (warp == 0u) {
        val = (lane < ARGMAX_WARPS) ? sm_v[lane] : argmax_neg_inf();
        idx = (lane < ARGMAX_WARPS) ? sm_i[lane] : width;
        argmax_wave_best(val, idx, 4u);
    }
}

// Vectorized 16-byte aligned f32 scan over [from, to).
TESSERA_FN void scan_f32(
    const float* row_ptr, u32 from, u32 to, u32 tid, float& best, u32& arg) {
    u32 count = to - from;
    unsigned long long addr = reinterpret_cast<unsigned long long>(row_ptr + from);
    u32 rem = static_cast<u32>((addr & 15u) >> 2u);
    u32 lead = (rem == 0u) ? 0u : (4u - rem);
    if (lead > count) lead = count;
    if (tid < lead) {
        u32 i = from + tid;
        argmax_update(row_ptr[i], i, best, arg);
    }
    u32 vstart = from + lead;
    u32 vcount = (to - vstart) >> 2u;
    const float4* vptr = reinterpret_cast<const float4*>(row_ptr + vstart);
    for (u32 v = tid; v < vcount; v += ARGMAX_THREADS) {
        float4 d = vptr[v];
        u32 base = vstart + (v << 2u);
        argmax_update(d.x, base + 0u, best, arg);
        argmax_update(d.y, base + 1u, best, arg);
        argmax_update(d.z, base + 2u, best, arg);
        argmax_update(d.w, base + 3u, best, arg);
    }
    u32 tstart = vstart + (vcount << 2u);
    if (tstart + tid < to) {
        u32 i = tstart + tid;
        argmax_update(row_ptr[i], i, best, arg);
    }
}

// Vectorized 16-byte aligned bf16 scan over [from, to).
TESSERA_FN void scan_bf16(
    const u16* row_ptr, u32 from, u32 to, u32 tid, float& best, u32& arg) {
    u32 count = to - from;
    unsigned long long addr = reinterpret_cast<unsigned long long>(row_ptr + from);
    u32 rem = static_cast<u32>((addr & 15u) >> 1u);
    u32 lead = (rem == 0u) ? 0u : (8u - rem);
    if (lead > count) lead = count;
    if (tid < lead) {
        u32 i = from + tid;
        argmax_update(prim::from_bf16(row_ptr[i]), i, best, arg);
    }
    u32 vstart = from + lead;
    u32 vcount = (to - vstart) >> 3u;
    const uint4* vptr = reinterpret_cast<const uint4*>(row_ptr + vstart);
    for (u32 v = tid; v < vcount; v += ARGMAX_THREADS) {
        uint4 d = vptr[v];
        u32 base = vstart + (v << 3u);
        u32 words[4] = {d.x, d.y, d.z, d.w};
        #pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            u32 w = words[k];
            argmax_update(prim::from_bf16(static_cast<u16>(w & 0xffffu)), base + 2u * k, best, arg);
            argmax_update(prim::from_bf16(static_cast<u16>(w >> 16u)), base + 2u * k + 1u, best, arg);
        }
    }
    u32 tstart = vstart + (vcount << 3u);
    if (tstart + tid < to) {
        u32 i = tstart + tid;
        argmax_update(prim::from_bf16(row_ptr[i]), i, best, arg);
    }
}

// Scans row elements [from, to) of `x` in either form.
TESSERA_FN void scan_row(
    const u8* x, u64 off, u32 from, u32 to, u32 is_bf16, float& best, u32& arg) {
    u32 tid = threadIdx.x;
    if (is_bf16 != 0u) {
        scan_bf16(reinterpret_cast<const u16*>(x) + off, from, to, tid, best, arg);
    } else {
        scan_f32(reinterpret_cast<const float*>(x) + off, from, to, tid, best, arg);
    }
}

// Block winner index, or `width` when none.
TESSERA_FN u32 argmax_block(float best, u32 arg, u32 width) {
    __shared__ float sm_v[ARGMAX_WARPS];
    __shared__ u32 sm_i[ARGMAX_WARPS];
    argmax_block_best(best, arg, width, sm_v, sm_i);
    return arg;
}

// Reduces one row's chunk peaks and writes its token.
template <typename Peak>
TESSERA_FN void argmax_peaks(
    Peak peak, u32* out, u32 row, u32 width, u32 parts, u32 first, u32 whole) {
    float best = argmax_neg_inf();
    u32 arg = width;
    for (u32 p = threadIdx.x; p < parts; p += ARGMAX_THREADS) {
        float v = 0.0f;
        u32 i = peak(p, v);
        if (i < width) argmax_update(v, i, best, arg);
    }
    arg = argmax_block(best, arg, width);
    if (threadIdx.x == 0u) {
        out[row] = (arg < width) ? (first + arg) : whole;
    }
}

constexpr u32 LM_THREADS = 128u;
constexpr u32 LM_WARPS = LM_THREADS / 32u;
constexpr u32 LM_COLS = 64u;
constexpr u32 LM_ROWS = 8u;

TESSERA_FN float lm_wave_sum(float v) {
    #pragma unroll
    for (u32 mask = 16u; mask > 0u; mask >>= 1u) {
        v += __builtin_bit_cast(float, argmax_xor(__builtin_bit_cast(int, v), mask));
    }
    return v;
}

// Dot of 8 BF16 weights with 8 inputs at `k_off`.
TESSERA_FN float lm_dot8(const u8* x_row, u32 k_off, uint4 wv, u32 x_bf16) {
    u32 ws[4] = {wv.x, wv.y, wv.z, wv.w};
    float xf[8];
    if (x_bf16 != 0u) {
        uint4 xv = *reinterpret_cast<const uint4*>(x_row + u64(k_off) * 2u);
        u32 xs[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            xf[2u * q] = __uint_as_float(xs[q] << 16u);
            xf[2u * q + 1u] = __uint_as_float(xs[q] & 0xffff0000u);
        }
    } else {
        const float4* xp = reinterpret_cast<const float4*>(x_row + u64(k_off) * 4u);
        float4 a = xp[0], b = xp[1];
        xf[0] = a.x, xf[1] = a.y, xf[2] = a.z, xf[3] = a.w;
        xf[4] = b.x, xf[5] = b.y, xf[6] = b.z, xf[7] = b.w;
    }
    float sum = 0.0f;
    #pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        sum = fmaf(xf[2u * q], __uint_as_float(ws[q] << 16u), sum);
        sum = fmaf(xf[2u * q + 1u], __uint_as_float(ws[q] & 0xffff0000u), sum);
    }
    return sum;
}

TESSERA_FN float load_elem(const u8* x, u64 at, u32 is_bf16) {
    if (is_bf16 != 0u) {
        return prim::from_bf16(reinterpret_cast<const u16*>(x)[at]);
    }
    return reinterpret_cast<const float*>(x)[at];
}

}  // namespace

// Single-launch vectorized argmax: one 256-thread block per row.
extern "C" __global__ __launch_bounds__(ARGMAX_THREADS) void rocm_argmax_row(
    const u8* x,
    u32* out,
    u32 rows,
    u32 width,
    u32 first,
    u32 whole,
    u32 is_bf16) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    float best = argmax_neg_inf();
    u32 arg = width;
    scan_row(x, u64(row) * width, 0u, width, is_bf16, best, arg);
    arg = argmax_block(best, arg, width);
    if (threadIdx.x == 0u) {
        out[row] = (arg < width) ? (first + arg) : whole;
    }
}

// Stage 1 split-width argmax: one 256-thread block per (row, part).
extern "C" __global__ __launch_bounds__(ARGMAX_THREADS) void rocm_argmax_part(
    const u8* x,
    u32* peaks,
    u32 rows,
    u32 width,
    u32 parts,
    u32 is_bf16) {
    u32 part = blockIdx.x;
    u32 row = blockIdx.y;
    if (part >= parts || row >= rows) return;
    u32 span = (width + parts - 1u) / parts;
    u32 from = part * span;
    u32 to = from + span;
    if (to > width) to = width;
    float best = argmax_neg_inf();
    u32 arg = width;
    if (from < to) scan_row(x, u64(row) * width, from, to, is_bf16, best, arg);
    arg = argmax_block(best, arg, width);
    if (threadIdx.x == 0u) {
        peaks[u64(row) * parts + part] = arg;
    }
}

// Stage 2 split-width argmax reduction across chunk peaks.
extern "C" __global__ __launch_bounds__(ARGMAX_THREADS) void rocm_argmax_fin(
    const u8* x,
    const u32* peaks,
    u32* out,
    u32 rows,
    u32 width,
    u32 parts,
    u32 first,
    u32 whole,
    u32 is_bf16) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u64 off = u64(row) * width;
    const u32* row_p = peaks + u64(row) * parts;
    auto peak = [&](u32 p, float& v) {
        u32 i = row_p[p];
        if (i < width) v = load_elem(x, off + i, is_bf16);
        return i;
    };
    argmax_peaks(peak, out, row, width, parts, first, whole);
}

// Stage 1 fused lm_head: BF16 matmul, softcap, and per-chunk peaks.
extern "C" __global__ __launch_bounds__(LM_THREADS) void rocm_lmhead_part(
    const u8* x,
    const u16* w,
    u32* pairs,
    u32 rows,
    u32 width,
    u32 k,
    u32 parts,
    u32 x_bf16,
    float cap) {
    u32 part = blockIdx.x;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u64 x_stride = u64(k) * (x_bf16 != 0u ? 2u : 4u);
    float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
    float best_v[LM_ROWS];
    u32 best_i[LM_ROWS];
    #pragma unroll
    for (u32 m = 0u; m < LM_ROWS; m++) {
        best_v[m] = argmax_neg_inf();
        best_i[m] = width;
    }
    for (u32 c = warp; c < LM_COLS; c += LM_WARPS) {
        u32 col = part * LM_COLS + c;
        if (col >= width) break;
        const uint4* w_row = reinterpret_cast<const uint4*>(w + u64(col) * k);
        float acc[LM_ROWS] = {};
        for (u32 j = lane; j < (k >> 3u); j += 32u) {
            uint4 wv = w_row[j];
            #pragma unroll
            for (u32 m = 0u; m < LM_ROWS; m++) {
                if (m < rows) acc[m] += lm_dot8(x + m * x_stride, j << 3u, wv, x_bf16);
            }
        }
        #pragma unroll
        for (u32 m = 0u; m < LM_ROWS; m++) {
            if (m >= rows) continue;
            float sum = lm_wave_sum(acc[m]);
            if (cap > 0.0f) sum = cap * tanhf(sum * inv_cap);
            argmax_update(sum, col, best_v[m], best_i[m]);
        }
    }
    __shared__ float sm_v[LM_ROWS * LM_WARPS];
    __shared__ u32 sm_i[LM_ROWS * LM_WARPS];
    if (lane == 0u) {
        #pragma unroll
        for (u32 m = 0u; m < LM_ROWS; m++) {
            sm_v[m * LM_WARPS + warp] = best_v[m];
            sm_i[m * LM_WARPS + warp] = best_i[m];
        }
    }
    __syncthreads();
    if (warp == 0u && lane < rows) {
        float bv = argmax_neg_inf();
        u32 bi = width;
        #pragma unroll
        for (u32 i = 0u; i < LM_WARPS; i++) {
            argmax_update(sm_v[lane * LM_WARPS + i], sm_i[lane * LM_WARPS + i], bv, bi);
        }
        u64 dst = (u64(lane) * parts + part) * 2u;
        pairs[dst] = __float_as_uint(bv);
        pairs[dst + 1u] = bi;
    }
}

// Stage 2 fused lm_head: reduces chunk peaks to token IDs.
extern "C" __global__ __launch_bounds__(ARGMAX_THREADS) void rocm_lmhead_fin(
    const u32* pairs,
    u32* out,
    u32 rows,
    u32 width,
    u32 parts,
    u32 first,
    u32 whole) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    const u32* row_p = pairs + u64(row) * parts * 2u;
    auto peak = [&](u32 p, float& v) {
        v = __uint_as_float(row_p[2u * p]);
        return row_p[2u * p + 1u];
    };
    argmax_peaks(peak, out, row, width, parts, first, whole);
}

#endif
