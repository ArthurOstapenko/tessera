// Wave32 HIP argmax kernels.

#include <tessera/1/core>
#include "peaks.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 ARGMAX_WARPS = ARGMAX_THREADS / 32u;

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
    arg = argmax_block<ARGMAX_WARPS>(best, arg, width);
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
    arg = argmax_block<ARGMAX_WARPS>(best, arg, width);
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
    argmax_peaks<ARGMAX_WARPS>(peak, out, row, width, parts, first, whole);
}

#endif
