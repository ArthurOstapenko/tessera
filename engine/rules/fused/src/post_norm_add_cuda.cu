// Vectorized 8-wide CUDA post-RMSNorm, residual add, and optional next RMSNorm.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;

#ifndef PNA_WARPS
#define PNA_WARPS 13
#endif
#ifndef PNA_TRIPS
#define PNA_TRIPS 2
#endif
#ifndef PNA_FLAGS
#define PNA_FLAGS 15
#endif
// Bitmask of bf16 forms: bit0=branch, bit1=post_w, bit2=resid, bit3=next_w, bit4=out, bit5=next_out.
#ifndef PNA_BF_MASK
#define PNA_BF_MASK 43
#endif

#define PNA_POST_P1    1u
#define PNA_NEXT_P1    2u
#define PNA_HAS_NEXT   4u
#define PNA_WRITE_RES  8u
#define PNA_EXACT      16u

namespace {

__device__ __forceinline__ u32 pna_bf16_pair(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 d;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(d) : "f"(lo), "f"(hi));
    return d;
#else
    u32 l = __float_as_uint(lo);
    u32 h = __float_as_uint(hi);
    l = (l + 0x7fffu + ((l >> 16u) & 1u)) & 0xffff0000u;
    h = (h + 0x7fffu + ((h >> 16u) & 1u)) & 0xffff0000u;
    return h | (l >> 16u);
#endif
}

__device__ __forceinline__ void pna_load8_bf16(const u8* base, u64 elem, float out[8]) {
    const u16* p = reinterpret_cast<const u16*>(base) + elem;
    uint4 v;
    if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
        v = __ldg(reinterpret_cast<const uint4*>(p));
    } else {
        v = make_uint4(
            u32(__ldg(p)) | (u32(__ldg(p + 1)) << 16u),
            u32(__ldg(p + 2)) | (u32(__ldg(p + 3)) << 16u),
            u32(__ldg(p + 4)) | (u32(__ldg(p + 5)) << 16u),
            u32(__ldg(p + 6)) | (u32(__ldg(p + 7)) << 16u));
    }
    out[0] = __uint_as_float(v.x << 16u);
    out[1] = __uint_as_float(v.x & 0xffff0000u);
    out[2] = __uint_as_float(v.y << 16u);
    out[3] = __uint_as_float(v.y & 0xffff0000u);
    out[4] = __uint_as_float(v.z << 16u);
    out[5] = __uint_as_float(v.z & 0xffff0000u);
    out[6] = __uint_as_float(v.w << 16u);
    out[7] = __uint_as_float(v.w & 0xffff0000u);
}

__device__ __forceinline__ void pna_load8_f32(const u8* base, u64 elem, float out[8]) {
    const float* p = reinterpret_cast<const float*>(base) + elem;
    if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
        float4 a = __ldg(reinterpret_cast<const float4*>(p));
        float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; i++) out[i] = __ldg(p + i);
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void pna_load8(const u8* base, u64 elem, float out[8]) {
    if constexpr (IS_BF16) {
        pna_load8_bf16(base, elem, out);
    } else {
        pna_load8_f32(base, elem, out);
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void pna_store8(u8* base, u64 elem, const float v[8]) {
    if constexpr (IS_BF16) {
        u16* p = reinterpret_cast<u16*>(base) + elem;
        uint4 u = make_uint4(
            pna_bf16_pair(v[0], v[1]),
            pna_bf16_pair(v[2], v[3]),
            pna_bf16_pair(v[4], v[5]),
            pna_bf16_pair(v[6], v[7]));
        if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
            *reinterpret_cast<uint4*>(p) = u;
        } else {
            p[0] = static_cast<u16>(u.x); p[1] = static_cast<u16>(u.x >> 16u);
            p[2] = static_cast<u16>(u.y); p[3] = static_cast<u16>(u.y >> 16u);
            p[4] = static_cast<u16>(u.z); p[5] = static_cast<u16>(u.z >> 16u);
            p[6] = static_cast<u16>(u.w); p[7] = static_cast<u16>(u.w >> 16u);
        }
    } else {
        float* p = reinterpret_cast<float*>(base) + elem;
        if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
            *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++) p[i] = v[i];
        }
    }
}

template <bool PLUS_ONE>
__device__ __forceinline__ float pna_scale(float val, float inv, float w) {
    float r = val * inv;
    if constexpr (PLUS_ONE) {
        return r + r * w;
    } else {
        return r * w;
    }
}

__device__ __forceinline__ float pna_block_rms_inv(
    float sq, float* sm, u32 width, float eps) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, o);
    }
#if PNA_WARPS > 1
    u32 lane = threadIdx.x & 31u;
    if (lane == 0u) sm[threadIdx.x >> 5u] = sq;
    __syncthreads();
    float tot = (lane < u32(PNA_WARPS)) ? sm[lane] : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        if (o < PNA_WARPS) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    }
    tot = __shfl_sync(0xffffffffu, tot, 0);
#else
    (void)sm;
    float tot = sq;
#endif
    return rsqrtf(tot / static_cast<float>(width) + eps);
}

} // namespace

extern "C" __global__ __launch_bounds__(PNA_WARPS * 32) void post_norm_add_cuda(
    const u8* branch,
    const u8* post_w,
    const u8* resid,
    const u8* next_w,
    u8* out,
    u8* next_out,
    u32 rows,
    u32 width,
    float post_eps,
    float next_eps) {
#if PNA_WARPS > 1
    __shared__ float sm1[PNA_WARPS];
#if (PNA_FLAGS & PNA_HAS_NEXT) != 0u
    __shared__ float sm2[PNA_WARPS];
#endif
#else
    float* sm1 = nullptr;
#if (PNA_FLAGS & PNA_HAS_NEXT) != 0u
    float* sm2 = nullptr;
#endif
#endif

    u32 row = blockIdx.x;
    if (row >= rows) return;

    constexpr bool B_BF  = (PNA_BF_MASK & 1u) != 0u;
    constexpr bool PW_BF = (PNA_BF_MASK & 2u) != 0u;
    constexpr bool R_BF  = (PNA_BF_MASK & 4u) != 0u;
    constexpr bool NW_BF = (PNA_BF_MASK & 8u) != 0u;
    constexpr bool O_BF  = (PNA_BF_MASK & 16u) != 0u;
    constexpr bool NO_BF = (PNA_BF_MASK & 32u) != 0u;
    constexpr bool POST_P1   = (PNA_FLAGS & PNA_POST_P1) != 0u;
    constexpr bool NEXT_P1   = (PNA_FLAGS & PNA_NEXT_P1) != 0u;
    constexpr bool HAS_NEXT  = (PNA_FLAGS & PNA_HAS_NEXT) != 0u;
    constexpr bool WRITE_RES = (PNA_FLAGS & PNA_WRITE_RES) != 0u;
    constexpr bool EXACT     = (PNA_FLAGS & PNA_EXACT) != 0u;

    constexpr u32 STRIDE = u32(PNA_WARPS) * 256u;
    u32 base_col = threadIdx.x * 8u;
    u64 row_off = u64(row) * u64(width);

    float vals[PNA_TRIPS * 8];
    float sq = 0.0f;
#pragma unroll
    for (u32 t = 0u; t < u32(PNA_TRIPS); t++) {
        u32 col = base_col + t * STRIDE;
        if (EXACT || col < width) {
            float v[8];
            pna_load8<B_BF>(branch, row_off + col, v);
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) {
                vals[t * 8u + i] = v[i];
                sq = fmaf(v[i], v[i], sq);
            }
        }
    }

    float inv1 = pna_block_rms_inv(sq, sm1, width, post_eps);
    float sq2 = 0.0f;
#pragma unroll
    for (u32 t = 0u; t < u32(PNA_TRIPS); t++) {
        u32 col = base_col + t * STRIDE;
        if (EXACT || col < width) {
            float pw[8], rv[8], o[8];
            pna_load8<PW_BF>(post_w, col, pw);
            pna_load8<R_BF>(resid, row_off + col, rv);
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) {
                o[i] = rv[i] + pna_scale<POST_P1>(vals[t * 8u + i], inv1, pw[i]);
            }
            if constexpr (WRITE_RES) {
                pna_store8<O_BF>(out, row_off + col, o);
            }
            if constexpr (HAS_NEXT) {
#pragma unroll
                for (u32 i = 0u; i < 8u; i++) {
                    vals[t * 8u + i] = o[i];
                    sq2 = fmaf(o[i], o[i], sq2);
                }
            }
        }
    }

#if (PNA_FLAGS & PNA_HAS_NEXT) != 0u
    float inv2 = pna_block_rms_inv(sq2, sm2, width, next_eps);
#pragma unroll
    for (u32 t = 0u; t < u32(PNA_TRIPS); t++) {
        u32 col = base_col + t * STRIDE;
        if (EXACT || col < width) {
            float nw[8], y[8];
            pna_load8<NW_BF>(next_w, col, nw);
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) {
                y[i] = pna_scale<NEXT_P1>(vals[t * 8u + i], inv2, nw[i]);
            }
            pna_store8<NO_BF>(next_out, row_off + col, y);
        }
    }
#else
    (void)next_w;
    (void)next_out;
    (void)next_eps;
    (void)sq2;
#endif
}
