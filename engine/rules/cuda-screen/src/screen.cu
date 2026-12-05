// A certified q8_0 head screen, then an exact pick.
#include <tessera/1/core>
#include <tessera/1/mma>

using namespace tessera;

// The rule defines each SCREEN_ name in this text.
#if defined(TESSERA_CUDA)

// Eight 34-byte q8_0 blocks fill 17 16-byte loads.
constexpr u32 SC_BLOCK = 34u;
constexpr u32 SC_SPAN = 17u;
constexpr u32 SC_CHUNKS = SC_SPAN * SCREEN_HEAD;
constexpr u32 SC_LOADS = (SC_CHUNKS + 31u) / 32u;
constexpr u32 SC_FULL = 0xFFFFFFFFu;

static __device__ __forceinline__ float sc_inf() { return __uint_as_float(0x7F800000u); }

// The xor butterfly sum of tessera_gemv_bf16.
static __device__ __forceinline__ float sc_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) v += __shfl_xor_sync(SC_FULL, v, off);
    return v;
}

// IEEE steps: flush-to-zero builds keep subnormals here.
static __device__ __forceinline__ float sc_add_up(float a, float b) {
    return __fmaf_ieee_ru(a, 1.0f, b);
}

// A warp's screen sum, without flush to zero.
static __device__ __forceinline__ float sc_sum_ieee(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) v = __fmaf_ieee_rn(__shfl_xor_sync(SC_FULL, v, off), 1.0f, v);
    return v;
}

// Eight lanes' sum, rounded up at each step.
static __device__ __forceinline__ float sc_up8(float v) {
#pragma unroll
    for (u32 off = 4u; off > 0u; off >>= 1) v = sc_add_up(__shfl_xor_sync(SC_FULL, v, off), v);
    return v;
}

static __device__ __forceinline__ float sc_max(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) v = fmaxf(v, __shfl_xor_sync(SC_FULL, v, off));
    return v;
}

static __device__ __forceinline__ float sc_dot4(float acc, u32 h0, u32 h1, float4 xv) {
    return fmaf(__uint_as_float(h0 << 16), xv.x,
                fmaf(__uint_as_float(h0 & 0xFFFF0000u), xv.y,
                     fmaf(__uint_as_float(h1 << 16), xv.z,
                          fmaf(__uint_as_float(h1 & 0xFFFF0000u), xv.w, acc))));
}

// One head row against `x`, in the order of tessera_gemv_bf16.
static __device__ __forceinline__ float sc_exact(const float* x, const u16* wr, u32 k, u32 lane) {
    float acc = 0.0f;
    for (u32 i = lane << 3; i < k; i += 256u) {
        uint4 h = __ldg(reinterpret_cast<const uint4*>(wr + i));
        float4 lo = *reinterpret_cast<const float4*>(x + i);
        float4 hi = *reinterpret_cast<const float4*>(x + i + 4u);
        acc = sc_dot4(sc_dot4(acc, h.x, h.y, lo), h.z, h.w, hi);
    }
    return sc_sum(acc);
}

// A block's f16 scale, as an exact f32.
static __device__ __forceinline__ float sc_scale(const u8* block) {
    return mma::f16_to_f32(*reinterpret_cast<const u16*>(block));
}

// This lane's loads of span `sp` for `left` head rows.
static __device__ __forceinline__ void sc_fetch(u32 (&held)[SC_LOADS][4], const u8* base,
                                                u64 pitch, u32 sp, u32 left, u32 lane) {
#pragma unroll
    for (u32 j = 0; j < SC_LOADS; j++) {
        u32 c = lane + 32u * j, h = c / SC_SPAN;
        if (c < SC_CHUNKS && h < left) {
            u64 at = u64(h) * pitch + u64(sp) * (SC_SPAN * 16u) + (c % SC_SPAN) * 16u;
            mma::ld_nc_v4(base + at, held[j]);
        }
    }
}

// Each block's sum of |x|, rounded up.
extern "C" __global__ __launch_bounds__(SCREEN_WARPS * 32) void tessera_screen_absum(
    const float* x, float* a, u32 rows, u32 k) {
    u32 at = blockIdx.x * (SCREEN_WARPS * 32u) + threadIdx.x;
    if (at >= rows * (k >> 5)) return;
    const float* xb = x + u64(at) * 32u;
    float s = 0.0f;
#pragma unroll 8
    for (u32 j = 0; j < 32u; j++) s = sc_add_up(fabsf(xb[j]), s);
    a[at] = s;
}

// Lane l reads code l of each block.
extern "C" __global__ __launch_bounds__(SCREEN_WARPS * 32) void tessera_screen_bound(
    const float* x, const u8* twin, const float* a, float2* out, u32 rows, u32 n, u32 k,
    float per_scale, float per_sum, float per_block, float per_row) {
    __shared__ uint4 stage[SCREEN_WARPS][SC_CHUNKS];
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    u32 first = (blockIdx.x * SCREEN_WARPS + warp) * SCREEN_HEAD;
    if (first >= n) return;
    u32 blocks = k >> 5, spans = k >> 8, left = n - first;
    u64 pitch = u64(blocks) * SC_BLOCK;
    const u8* base = twin + u64(first) * pitch;
    const u8* bytes = reinterpret_cast<const u8*>(stage[warp]);
    u32 held[SC_LOADS][4] = {};
    sc_fetch(held, base, pitch, 0u, left, lane);
    float acc[SCREEN_HEAD][SCREEN_ROWS];
    float e[SCREEN_ROWS];
#pragma unroll
    for (u32 r = 0; r < SCREEN_ROWS; r++) {
        e[r] = 0.0f;
#pragma unroll
        for (u32 h = 0; h < SCREEN_HEAD; h++) acc[h][r] = 0.0f;
    }
    // Lane 8h+j bounds block j of head row h.
    u32 eh = lane >> 3, ej = lane & 7u;
    for (u32 sp = 0; sp < spans; sp++) {
        __syncwarp();
#pragma unroll
        for (u32 j = 0; j < SC_LOADS; j++) {
            u32 c = lane + 32u * j;
            if (c < SC_CHUNKS) {
                stage[warp][c] = make_uint4(held[j][0], held[j][1], held[j][2], held[j][3]);
            }
        }
        __syncwarp();
        if (sp + 1u < spans) sc_fetch(held, base, pitch, sp + 1u, left, lane);
        if (eh < SCREEN_HEAD) {
            const u8* block = bytes + eh * (SC_SPAN * 16u) + ej * SC_BLOCK;
            float s = sc_scale(block);
            float t = __fmaf_ieee_ru(per_scale, s, per_sum);
            const float* ab = a + (sp << 3) + ej;
#pragma unroll
            for (u32 r = 0; r < SCREEN_ROWS; r++) {
                if (r >= rows) continue;
                e[r] = __fmaf_ieee_ru(ab[u64(r) * blocks], t, __fmaf_ieee_ru(s, per_block, e[r]));
            }
        }
#pragma unroll
        for (u32 j = 0; j < 8u; j++) {
            u32 col = (sp << 8) + (j << 5) + lane;
            float xv[SCREEN_ROWS];
#pragma unroll
            for (u32 r = 0; r < SCREEN_ROWS; r++) {
                xv[r] = r < rows ? __ldg(x + u64(r) * k + col) : 0.0f;
            }
#pragma unroll
            for (u32 h = 0; h < SCREEN_HEAD; h++) {
                const u8* block = bytes + h * (SC_SPAN * 16u) + j * SC_BLOCK;
                // Codes times f16 scales are exact in f32.
                float w = float(static_cast<signed char>(block[2u + lane])) * sc_scale(block);
#pragma unroll
                for (u32 r = 0; r < SCREEN_ROWS; r++)
                    if (r < rows) acc[h][r] = __fmaf_ieee_rn(w, xv[r], acc[h][r]);
            }
        }
    }
#pragma unroll
    for (u32 r = 0; r < SCREEN_ROWS; r++) {
        if (r >= rows) continue;
        e[r] = sc_up8(e[r]);
#pragma unroll
        for (u32 h = 0; h < SCREEN_HEAD; h++) acc[h][r] = sc_sum_ieee(acc[h][r]);
    }
#pragma unroll
    for (u32 h = 0; h < SCREEN_HEAD; h++) {
        if (lane != (h << 3) || h >= left) continue;
#pragma unroll
        for (u32 r = 0; r < SCREEN_ROWS; r++) {
            if (r >= rows) continue;
            // Subnormal and flushed steps of both sums.
            float bound = sc_add_up(e[r], per_row);
            // Sums stay under 256 bounds, so 512 bars overflow.
            if (!isfinite(bound * 512.0f)) bound = sc_inf();
            float c = acc[h][r];
            float lo = __fmaf_ieee_rd(-1.0f, bound, c), hi = __fmaf_ieee_ru(1.0f, bound, c);
            out[u64(r) * n + first + h] = make_float2(lo, hi);
        }
    }
}

// The block's best id over `total`: value, then lower id.
static __device__ void sc_best(const float* xr, const u16* w, const u32* cand, u32 total,
                               u32 n, u32 k, float* best_v, u32* best_i) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    float bv = -sc_inf();
    u32 bi = n;
    for (u32 c = warp; c < total; c += SCREEN_PICK_WARPS) {
        u32 i = cand != nullptr ? cand[c] : c;
        float v = sc_exact(xr, w + u64(i) * k, k, lane);
        if (v > -sc_inf() && (v > bv || (v == bv && i < bi))) {
            bv = v;
            bi = i;
        }
    }
    __syncthreads();
    if (lane == 0u) {
        best_v[warp] = bv;
        best_i[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        for (u32 q = 1u; q < SCREEN_PICK_WARPS; q++) {
            if (best_v[q] > best_v[0] || (best_v[q] == best_v[0] && best_i[q] < best_i[0])) {
                best_v[0] = best_v[q];
                best_i[0] = best_i[q];
            }
        }
    }
    __syncthreads();
}

// Group r: the cut, its candidates, then their exact values.
extern "C" __global__ __launch_bounds__(SCREEN_PICK_WARPS * 32) void tessera_screen_pick(
    const float* x, const u16* w, const float2* bounds, float* scratch, u32* out, u32 rows,
    u32 n, u32 k, u32 first, u32 whole) {
    __shared__ float best_v[SCREEN_PICK_WARPS];
    __shared__ u32 best_i[SCREEN_PICK_WARPS];
    __shared__ float cut_s;
    __shared__ u32 count_s, all_s;
    u32 r = blockIdx.x;
    if (r >= rows) return;
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const float2* row = bounds + u64(r) * n;
    const float* xr = x + u64(r) * k;
    u32* cand = reinterpret_cast<u32*>(scratch) + u64(r) * n;
    float low = -sc_inf();
    bool bad = false;
    for (u32 i = threadIdx.x; i < n; i += SCREEN_PICK_WARPS * 32u) {
        float2 v = row[i];
        bad = bad || !isfinite(v.x) || !isfinite(v.y);
        low = fmaxf(low, v.x);
    }
    low = sc_max(low);
    bool warp_bad = __any_sync(SC_FULL, bad) != 0;
    if (lane == 0u) {
        best_v[warp] = low;
        best_i[warp] = warp_bad ? 1u : 0u;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float m = -sc_inf();
        u32 any = 0u;
        for (u32 q = 0u; q < SCREEN_PICK_WARPS; q++) {
            m = fmaxf(m, best_v[q]);
            any |= best_i[q];
        }
        cut_s = m;
        all_s = any;
        count_s = 0u;
    }
    __syncthreads();
    float cut = cut_s;
    bool all = all_s != 0u;
    // Ids outside the candidates sit below the cut.
    if (!all) {
        for (u32 at = warp << 5; at < n; at += SCREEN_PICK_WARPS * 32u) {
            u32 i = at + lane;
            bool keep = i < n && row[i].y >= cut;
            u32 mask = __ballot_sync(SC_FULL, keep);
            u32 slot = 0u;
            if (lane == 0u && mask != 0u) slot = atomicAdd(&count_s, u32(__popc(mask)));
            slot = __shfl_sync(SC_FULL, slot, 0);
            if (keep) cand[slot + u32(__popc(mask & ((1u << lane) - 1u)))] = i;
        }
    }
    __syncthreads();
    sc_best(xr, w, all ? nullptr : cand, all ? n : count_s, n, k, best_v, best_i);
    // A best below the cut leaves the bound unproven here.
    if (!all && !(best_v[0] >= cut)) sc_best(xr, w, nullptr, n, n, k, best_v, best_i);
    if (threadIdx.x == 0u) out[r] = best_i[0] < n ? first + best_i[0] : whole;
}

#endif
