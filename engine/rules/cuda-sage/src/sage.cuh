// Pack layout and helpers of the INT8 QK attention kernels.

#include <tessera/1/core>
#include <tessera/1/mma>

using namespace tessera;

#if defined(TESSERA_CUDA)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200 || (defined(SAGE_PV_BF16) && __CUDA_ARCH__ >= 800))
#define SAGE_ON 1
#else
#define SAGE_ON 0
#endif

namespace {

constexpr u32 SG_D = 256u;
constexpr u32 SG_BK = 64u;
constexpr u32 SG_BQ = 128u;
constexpr u32 SG_WARPS = 8u;
constexpr u32 SG_THREADS = SG_WARPS * 32u;
// Blocks per SM of the attention and of the prep.
constexpr u32 SG_ATTN_BLOCKS = 1u;
constexpr u32 SG_PREP_BLOCKS = 2u;
constexpr float SG_LOG2E = 1.4426950408889634f;

#ifdef SAGE_X_BF16
using SageIn = u16;
#else
using SageIn = float;
#endif

// Byte offsets of the planes in one pack.
struct SagePack {
    u64 q, qs, k, ks, v, vs;
    u32 tiles, rows;
};

// Fragment-order Q, then Q and K scales per row.
TESSERA_FN SagePack sage_pack(u32 m, u32 heads, u32 kv_heads) {
    SagePack p;
    p.tiles = (m + SG_BK - 1u) / SG_BK;
    p.rows = p.tiles * SG_BK;
    u64 rows = p.rows, kvt = u64(kv_heads) * p.tiles;
    p.q = 0ull;
    p.qs = u64(heads) * rows * SG_D;
    p.k = p.qs + u64(heads) * rows * 4ull;
    p.ks = p.k + u64(kv_heads) * rows * SG_D;
    p.v = p.ks + u64(kv_heads) * rows * 4ull;
#ifdef SAGE_PV_BF16
    p.vs = p.v + kvt * SG_BK * SG_D * 2ull;
#else
    p.vs = p.v + kvt * SG_BK * SG_D;
#endif
    return p;
}

// Eight inputs from 16-byte aligned `p`.
TESSERA_FN void sage_ld8(const SageIn* p, float v[8]) {
#ifdef SAGE_X_BF16
    uint4 h = *reinterpret_cast<const uint4*>(p);
    u32 w[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        v[2u * i] = __uint_as_float(w[i] << 16u);
        v[2u * i + 1u] = __uint_as_float(w[i] & 0xffff0000u);
    }
#else
    float4 a = *reinterpret_cast<const float4*>(p);
    float4 b = *reinterpret_cast<const float4*>(p + 4u);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
#endif
}

TESSERA_FN float sage_wmax(float v) {
#pragma unroll
    for (u32 sh = 16u; sh > 0u; sh >>= 1u) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, sh));
    }
    return v;
}

TESSERA_FN float sage_amax8(const float v[8]) {
    float a = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        a = fmaxf(a, fabsf(v[i]));
    }
    return a;
}

TESSERA_FN u32 sage_i8(float x) {
    int i = __float2int_rn(x);
    return u32(max(-127, min(127, i))) & 0xffu;
}

// Four INT8 codes of `v * inv`, low byte first.
TESSERA_FN u32 sage_i8x4(const float v[4], float inv) {
    return sage_i8(v[0] * inv) | (sage_i8(v[1] * inv) << 8u) | (sage_i8(v[2] * inv) << 16u)
           | (sage_i8(v[3] * inv) << 24u);
}

TESSERA_FN void sage_cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 a = u32(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(src) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

TESSERA_FN void sage_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

TESSERA_FN void sage_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

}  // namespace

#endif  // defined(TESSERA_CUDA)
