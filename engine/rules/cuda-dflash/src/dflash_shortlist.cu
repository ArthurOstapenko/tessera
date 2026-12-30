// Fused CUDA and HIP DSpark Top-K shortlist kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

#if defined(TESSERA_HIP)
#define DS_SYM(n) rocm_dspark_##n
#ifndef TESSERA_LANES
#define TESSERA_LANES 32u
#endif
#ifndef RDS_WALK_WAVES
#define RDS_WALK_WAVES 8u
#endif
#ifndef RDS_CONF_WAVES
#define RDS_CONF_WAVES 8u
#endif
#ifndef RDS_BRANCH_WAVES
#define RDS_BRANCH_WAVES 8u
#endif
#ifdef RDS_GUMBEL_K
#define DS_GUMBEL_K RDS_GUMBEL_K
#endif
#define DS_LANES TESSERA_LANES
#define DS_WARPS RDS_CONF_WAVES
#define DS_WALK_WARPS RDS_WALK_WAVES
#define DS_BRANCH_WARPS RDS_BRANCH_WAVES
#define DS_THREADS (DS_WARPS * DS_LANES)
#define DS_WALK_THREADS (DS_WALK_WARPS * DS_LANES)
#define DS_BRANCH_THREADS (DS_BRANCH_WARPS * DS_LANES)
#if defined(RDS_WAVES_PER_EU) && RDS_WAVES_PER_EU > 0
#define DS_OCC __attribute__((amdgpu_waves_per_eu(RDS_WAVES_PER_EU, 16)))
#else
#define DS_OCC
#endif
#define DS_WALK_BOUNDS __launch_bounds__(DS_WALK_THREADS) DS_OCC
#define DS_CONF_BOUNDS __launch_bounds__(DS_THREADS) DS_OCC
#define DS_BRANCH_BOUNDS __launch_bounds__(DS_BRANCH_THREADS) DS_OCC
#else
#define DS_SYM(n) cuda_dspark_##n
#define DS_LANES 32u
#ifndef DS_THREADS
#define DS_THREADS 512u
#endif
#ifndef DS_WALK_THREADS
#define DS_WALK_THREADS DS_THREADS
#endif
#ifndef DS_BRANCH_THREADS
#define DS_BRANCH_THREADS DS_THREADS
#endif
#define DS_WARPS (DS_THREADS >> 5u)
#define DS_WALK_WARPS (DS_WALK_THREADS >> 5u)
#define DS_BRANCH_WARPS (DS_BRANCH_THREADS >> 5u)
#ifndef DS_WALK_BLK
#define DS_WALK_BLK 1u
#endif
#define DS_WALK_BOUNDS __launch_bounds__(DS_WALK_THREADS, DS_WALK_BLK)
#ifdef DS_CONF_BLK
#define DS_CONF_BOUNDS __launch_bounds__(DS_THREADS, DS_CONF_BLK)
#else
#define DS_CONF_BOUNDS __launch_bounds__(DS_THREADS)
#endif
#ifndef DS_BRANCH_BLK
#define DS_BRANCH_BLK (DS_BRANCH_THREADS > 512u ? 1u : 2u)
#endif
#define DS_BRANCH_BOUNDS __launch_bounds__(DS_BRANCH_THREADS, DS_BRANCH_BLK)
#endif

#define DS_SMEM_RANK 1024u
#define DS_NEG_INF (__uint_as_float(0xff800000u))

#ifndef DS_GUMBEL_K
#define DS_GUMBEL_K 0u
#endif
#ifndef DS_FAST_MATH
#define DS_FAST_MATH 1
#endif

namespace {

constexpr u32 DS_LANE_MASK = DS_LANES - 1u;

union alignas(16) DsWalkMem {
    float x[DS_SMEM_RANK];
#if DS_GUMBEL_K > 0u
    u64 q[DS_GUMBEL_K];
    struct {
        double v[DS_WALK_WARPS];
        u32 f[DS_WALK_WARPS];
    } g;
#endif
};

TESSERA_FN void ds_barrier() {
#if defined(TESSERA_HIP)
    prim::lds_barrier();
#else
    __syncthreads();
#endif
}

template <typename T>
TESSERA_FN T ds_ro_load(const T* p) {
#if defined(TESSERA_CUDA)
    return __ldg(p);
#else
    return *p;
#endif
}

TESSERA_FN float ds_ld1(const void* p, u64 o, bool bf16) {
    return bf16 ? prim::from_bf16(static_cast<const u16*>(p)[o])
                : static_cast<const float*>(p)[o];
}

TESSERA_FN void ds_st1(void* p, u64 o, float v, bool bf16) {
    if (bf16) {
        static_cast<u16*>(p)[o] = prim::to_bf16(v);
        return;
    }
    static_cast<float*>(p)[o] = v;
}

TESSERA_FN float ds_round(float x, bool bf16) {
    return bf16 ? prim::round_bf16(x) : x;
}

TESSERA_FN float ds_shfl_f32(float v, u32 off) {
#if defined(TESSERA_CUDA)
    return __shfl_down_sync(0xffffffffu, v, int(off));
#else
    return prim::wave_xor_f32(v, off);
#endif
}

TESSERA_FN u32 ds_shfl_u32(u32 v, u32 off) {
#if defined(TESSERA_CUDA)
    return __shfl_down_sync(0xffffffffu, v, int(off));
#else
    return prim::wave_xor_u32(v, off);
#endif
}

TESSERA_FN float ds_warp_sum0(float v) {
#if defined(TESSERA_HIP) && defined(__GFX12__) && TESSERA_LANES == 32
    return prim::wave_sum_f32(v);
#else
#pragma unroll
    for (u32 off = DS_LANES >> 1u; off > 0u; off >>= 1u) {
        v += ds_shfl_f32(v, off);
    }
    return v;
#endif
}

TESSERA_FN float ds_tanh(float x) {
#if defined(TESSERA_CUDA)
    const float s = fminf(fmaxf(x, -8.0f), 8.0f);
#if DS_FAST_MATH && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(s));
    return t;
#else
    return tanhf(s);
#endif
#elif defined(TESSERA_HIP) && DS_FAST_MATH
    return prim::fast_tanh(x);
#else
    return tanhf(x);
#endif
}

TESSERA_FN float ds_sigmoid(float z) {
#if DS_FAST_MATH
#if defined(TESSERA_CUDA)
    return __frcp_rn(1.0f + __expf(-z));
#else
    return prim::fast_sigmoid(z);
#endif
#else
    return 1.0f / (1.0f + expf(-z));
#endif
}

TESSERA_FN float ds_dot_bf16x8(uint4 r, float4 x0, float4 x1, float acc) {
    acc = fmaf(prim::from_bf16(u16(r.x)), x0.x, acc);
    acc = fmaf(prim::from_bf16(u16(r.x >> 16u)), x0.y, acc);
    acc = fmaf(prim::from_bf16(u16(r.y)), x0.z, acc);
    acc = fmaf(prim::from_bf16(u16(r.y >> 16u)), x0.w, acc);
    acc = fmaf(prim::from_bf16(u16(r.z)), x1.x, acc);
    acc = fmaf(prim::from_bf16(u16(r.z >> 16u)), x1.y, acc);
    acc = fmaf(prim::from_bf16(u16(r.w)), x1.z, acc);
    return fmaf(prim::from_bf16(u16(r.w >> 16u)), x1.w, acc);
}

TESSERA_FN float ds_dot_bf16_pair(uint4 a, uint4 b, float acc) {
    const float4 x0 = make_float4(prim::from_bf16(u16(b.x)), prim::from_bf16(u16(b.x >> 16u)),
        prim::from_bf16(u16(b.y)), prim::from_bf16(u16(b.y >> 16u)));
    const float4 x1 = make_float4(prim::from_bf16(u16(b.z)), prim::from_bf16(u16(b.z >> 16u)),
        prim::from_bf16(u16(b.w)), prim::from_bf16(u16(b.w >> 16u)));
    return ds_dot_bf16x8(a, x0, x1, acc);
}

TESSERA_FN float ds_i4_2(u32 b, float sc, bool r, float xa, float xb, float acc) {
    const float wa = float(int(b & 15u) - 8), wb = float(int((b >> 4u) & 15u) - 8);
    if (r) return fmaf(prim::round_bf16(wb * sc), xb, fmaf(prim::round_bf16(wa * sc), xa, acc));
    return fmaf(wb, xb, fmaf(wa, xa, acc));
}

TESSERA_FN float ds_dot_i4x8(
    const void* w2, u32 row_idx, u32 rank, u32 c, float4 x0, float4 x1, bool w2_r, float acc) {
    const u16* blk = reinterpret_cast<const u16*>(
        static_cast<const u8*>(w2) + (u64(row_idx) * (rank >> 5u) + (c >> 5u)) * 18ull);
    const float sc = prim::from_fp16(ds_ro_load(blk));
    const u32 at = 1u + ((c & 31u) >> 2u);
    const u32 q = u32(ds_ro_load(blk + at)) | (u32(ds_ro_load(blk + at + 1u)) << 16u);
    float s = w2_r ? acc : 0.0f;
    s = ds_i4_2(q, sc, w2_r, x0.x, x0.y, s);
    s = ds_i4_2(q >> 8u, sc, w2_r, x0.z, x0.w, s);
    s = ds_i4_2(q >> 16u, sc, w2_r, x1.x, x1.y, s);
    s = ds_i4_2(q >> 24u, sc, w2_r, x1.z, x1.w, s);
    return w2_r ? s : fmaf(s, sc, acc);
}

TESSERA_FN float ds_dot_i4_row(
    const float* smem_x, const void* w1, u64 w1_base, const void* w2,
    u32 row_idx, u32 rank, u32 lane, u32 flags, bool use_smem) {
    const bool w1_bf16 = (flags & 1u) != 0u, emb_r = (flags & 32u) != 0u, w2_r = (flags & 64u) != 0u;
    float acc = 0.0f;
    for (u32 c = lane * 8u; c < rank; c += DS_LANES * 8u) {
        float4 x0, x1;
        if (use_smem) {
            x0 = *reinterpret_cast<const float4*>(smem_x + c);
            x1 = *reinterpret_cast<const float4*>(smem_x + c + 4u);
        } else {
            x0 = make_float4(
                ds_round(ds_ld1(w1, w1_base + c, w1_bf16), emb_r),
                ds_round(ds_ld1(w1, w1_base + c + 1u, w1_bf16), emb_r),
                ds_round(ds_ld1(w1, w1_base + c + 2u, w1_bf16), emb_r),
                ds_round(ds_ld1(w1, w1_base + c + 3u, w1_bf16), emb_r));
            x1 = make_float4(
                ds_round(ds_ld1(w1, w1_base + c + 4u, w1_bf16), emb_r),
                ds_round(ds_ld1(w1, w1_base + c + 5u, w1_bf16), emb_r),
                ds_round(ds_ld1(w1, w1_base + c + 6u, w1_bf16), emb_r),
                ds_round(ds_ld1(w1, w1_base + c + 7u, w1_bf16), emb_r));
        }
        acc = ds_dot_i4x8(w2, row_idx, rank, c, x0, x1, w2_r, acc);
    }
    return ds_warp_sum0(acc);
}

TESSERA_FN float ds_dot_f32x4(float4 r, float4 x, float acc) {
    return fmaf(r.w, x.w, fmaf(r.z, x.z, fmaf(r.y, x.y, fmaf(r.x, x.x, acc))));
}

TESSERA_FN void ds_load_smem_x(
    float* smem_x,
    const void* w1,
    u64 w1_base,
    u32 rank,
    u32 tid,
    u32 n_threads,
    u32 flags,
    bool valid_tok) {
    const bool w1_bf16 = (flags & 1u) != 0u;
    const bool emb_r = (flags & 32u) != 0u;
    if (w1_bf16 && (rank & 7u) == 0u) {
        const u16* wp = static_cast<const u16*>(w1) + w1_base;
        for (u32 c = tid * 8u; c < rank; c += n_threads * 8u) {
            if (valid_tok) {
                const uint4 r = ds_ro_load(reinterpret_cast<const uint4*>(wp + c));
                *reinterpret_cast<float4*>(smem_x + c) = make_float4(
                    prim::from_bf16(u16(r.x)), prim::from_bf16(u16(r.x >> 16u)),
                    prim::from_bf16(u16(r.y)), prim::from_bf16(u16(r.y >> 16u)));
                *reinterpret_cast<float4*>(smem_x + c + 4u) = make_float4(
                    prim::from_bf16(u16(r.z)), prim::from_bf16(u16(r.z >> 16u)),
                    prim::from_bf16(u16(r.w)), prim::from_bf16(u16(r.w >> 16u)));
            } else {
                *reinterpret_cast<float4*>(smem_x + c) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(smem_x + c + 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    } else {
        for (u32 c = tid; c < rank; c += n_threads) {
            smem_x[c] = valid_tok ? ds_round(ds_ld1(w1, w1_base + c, w1_bf16), emb_r) : 0.0f;
        }
    }
}

TESSERA_FN float ds_dot_row(
    const float* smem_x,
    const void* w1,
    u64 w1_base,
    const void* w2,
    u64 w2_base,
    u32 rank,
    u32 lane,
    u32 flags,
    bool use_smem) {
    const bool w1_bf16 = (flags & 1u) != 0u;
    const bool w2_bf16 = (flags & 2u) != 0u;
    const bool emb_r = (flags & 32u) != 0u;
    const bool w2_r = (flags & 64u) != 0u;
    float acc = 0.0f;
    if (use_smem) {
        if (w2_bf16 && (rank & 7u) == 0u) {
            const u16* w = static_cast<const u16*>(w2) + w2_base;
            for (u32 c = lane * 8u; c < rank; c += DS_LANES * 8u) {
                const uint4 r = ds_ro_load(reinterpret_cast<const uint4*>(w + c));
                const float4 x0 = *reinterpret_cast<const float4*>(smem_x + c);
                const float4 x1 = *reinterpret_cast<const float4*>(smem_x + c + 4u);
                acc = ds_dot_bf16x8(r, x0, x1, acc);
            }
        } else if (!w2_bf16 && !w2_r && (rank & 3u) == 0u) {
            const float* w = static_cast<const float*>(w2) + w2_base;
            for (u32 c = lane * 4u; c < rank; c += DS_LANES * 4u) {
                const float4 r = ds_ro_load(reinterpret_cast<const float4*>(w + c));
                const float4 x = *reinterpret_cast<const float4*>(smem_x + c);
                acc = ds_dot_f32x4(r, x, acc);
            }
        } else {
            for (u32 c = lane; c < rank; c += DS_LANES) {
                acc = fmaf(ds_round(ds_ld1(w2, w2_base + c, w2_bf16), w2_r), smem_x[c], acc);
            }
        }
    } else {
        for (u32 c = lane; c < rank; c += DS_LANES) {
            const float xv = ds_round(ds_ld1(w1, w1_base + c, w1_bf16), emb_r);
            const float wv = ds_round(ds_ld1(w2, w2_base + c, w2_bf16), w2_r);
            acc = fmaf(wv, xv, acc);
        }
    }
    return ds_warp_sum0(acc);
}

TESSERA_FN float ds_post(float base, float dot, u32 flags, float mult, float cap) {
    float v = base + ds_round(dot, (flags & 8u) != 0u);
    if (mult != 1.0f) v *= mult;
    if (cap > 0.0f) v = ds_tanh(v * (1.0f / cap)) * cap;
    return ds_round(v, (flags & 16u) != 0u);
}

template <bool FINITE>
TESSERA_FN void ds_better(float& bv, u32& bi, float v, u32 i) {
    if ((FINITE ? isfinite(v) : (v > DS_NEG_INF)) && (v > bv || (v == bv && i < bi))) {
        bv = v; bi = i;
    }
}

template <bool FINITE>
TESSERA_FN void ds_warp_arg(float& bv, u32& bi) {
#pragma unroll
    for (u32 off = DS_LANES >> 1u; off > 0u; off >>= 1u) {
        const float ov = ds_shfl_f32(bv, off);
        const u32 oi = ds_shfl_u32(bi, off);
        if (oi != 0xffffffffu) ds_better<FINITE>(bv, bi, ov, oi);
    }
}

#if DS_GUMBEL_K > 0u
#if !defined(TESSERA_CUDA) || DS_GUMBEL_K != 32u
TESSERA_FN u32 ds_warp_sum_u32(u32 v) {
#pragma unroll
    for (u32 off = DS_LANES >> 1u; off > 0u; off >>= 1u) {
        v += ds_shfl_u32(v, off);
    }
    return v;
}
#endif

TESSERA_FN double ds_shfl_f64(double v, u32 off) {
#if defined(TESSERA_CUDA)
    return __shfl_down_sync(0xffffffffu, v, int(off));
#else
    const u64 bits = __builtin_bit_cast(u64, v);
    const u32 lo = prim::wave_xor_u32(u32(bits), off);
    const u32 hi = prim::wave_xor_u32(u32(bits >> 32u), off);
    return __builtin_bit_cast(double, u64(lo) | (u64(hi) << 32u));
#endif
}

#if defined(TESSERA_HIP)
#pragma clang fp contract(off)
TESSERA_FN float ds_s_mul(float a, float b) { return a * b; }
TESSERA_FN float ds_s_add(float a, float b) { return a + b; }
TESSERA_FN float ds_s_sub(float a, float b) { return a - b; }
TESSERA_FN float ds_s_div(float a, float b) { return a / b; }
#else
TESSERA_FN float ds_s_mul(float a, float b) { return __fmul_rn(a, b); }
TESSERA_FN float ds_s_add(float a, float b) { return __fadd_rn(a, b); }
TESSERA_FN float ds_s_sub(float a, float b) { return __fsub_rn(a, b); }
TESSERA_FN float ds_s_div(float a, float b) { return __fdiv_rn(a, b); }
#endif

TESSERA_FN float ds_s_floor(float max_val, float temp, float min_p_ln) {
    float floor_v = ds_s_sub(max_val, ds_s_mul(20.0f, temp));
    if (min_p_ln > DS_NEG_INF) {
        floor_v = fmaxf(floor_v, ds_s_add(max_val, ds_s_mul(temp, min_p_ln)));
    }
    return floor_v;
}

TESSERA_FN float ds_s_exp(float x) {
    x = fmaxf(x, -87.0f);
    const float n = floorf(ds_s_add(ds_s_mul(x, 1.442695f), 0.5f));
    const float r = ds_s_sub(ds_s_sub(x, ds_s_mul(n, 0.6933594f)), ds_s_mul(n, -2.1219444e-4f));
    float y = ds_s_add(ds_s_mul(1.9875691e-4f, r), 1.3981999e-3f);
    y = ds_s_add(ds_s_mul(y, r), 8.333452e-3f);
    y = ds_s_add(ds_s_mul(y, r), 4.1665796e-2f);
    y = ds_s_add(ds_s_mul(y, r), 0.16666666f);
    y = ds_s_add(ds_s_mul(y, r), 0.5f);
    y = ds_s_add(ds_s_add(ds_s_mul(y, ds_s_mul(r, r)), r), 1.0f);
    return ds_s_mul(y, __uint_as_float(u32(int(n) + 127) << 23u));
}

TESSERA_FN float ds_s_weight(float v, float max_val, float temp) {
    return (v == max_val) ? 1.0f : ds_s_exp(ds_s_div(ds_s_sub(v, max_val), temp));
}

#if defined(TESSERA_HIP)
#pragma clang fp contract(on)
#endif

TESSERA_FN float ds_fixed_scale(u32 width) {
    const u32 w = width > 0u ? width : 1u;
#if defined(TESSERA_CUDA)
    const u32 bits = 32u - u32(__clz(int(w)));
#else
    const u32 bits = 32u - u32(__builtin_clz(w));
#endif
    return __uint_as_float((127u + (63u - bits)) << 23u);
}

TESSERA_FN u64 ds_s_fix(float w, float scale) {
    return u64(w * scale);
}

TESSERA_FN u32 ds_s_key(float v) {
    const u32 u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

TESSERA_FN bool ds_s_before(float va, u32 ia, float vb, u32 ib) {
    const u32 ka = ds_s_key(va);
    const u32 kb = ds_s_key(vb);
    return (ka > kb) || (ka == kb && ia < ib);
}

TESSERA_FN u32 ds_umulhi(u32 a, u32 b) {
#if defined(TESSERA_CUDA)
    return __umulhi(a, b);
#else
    return u32((u64(a) * u64(b)) >> 32u);
#endif
}

TESSERA_FN double ds_philox_gumbel(u32 seed_lo, u32 seed_hi, u64 pos, u32 id) {
    u32 c0 = id, c1 = u32(pos), c2 = u32(pos >> 32u), c3 = 0u, k0 = seed_lo, k1 = seed_hi;
#pragma unroll 1
    for (int r = 0; r < 10; ++r) {
        const u32 p0_lo = 0xD2511F53u * c0, p0_hi = ds_umulhi(0xD2511F53u, c0);
        const u32 p1_lo = 0xCD9E8D57u * c2, p1_hi = ds_umulhi(0xCD9E8D57u, c2);
        c0 = p1_hi ^ c1 ^ k0; c1 = p1_lo; c2 = p0_hi ^ c3 ^ k1; c3 = p0_lo;
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    const u64 bits = ((u64(c0) << 20u) ^ u64(c1 >> 12u)) & ((1ull << 52u) - 1ull);
    return -log(-log((double(bits) + 0.5) * (1.0 / double(1ull << 52u))));
}

TESSERA_FN void ds_gumbel_better(double& bg, u32& bi, bool& bf, double g, u32 i) {
    if (!bf || g > bg || (g == bg && i < bi)) {
        bg = g;
        bi = i;
        bf = true;
    }
}

TESSERA_FN void ds_warp_gumbel(double& bg, u32& bi, bool& bf) {
#pragma unroll
    for (u32 off = DS_LANES >> 1u; off > 0u; off >>= 1u) {
        const double og = ds_shfl_f64(bg, off);
        const u32 oi = ds_shfl_u32(bi, off);
        const u32 of = ds_shfl_u32(u32(bf), off);
        if (of != 0u) {
            ds_gumbel_better(bg, bi, bf, og, oi);
        }
    }
}

#if defined(TESSERA_CUDA) && DS_GUMBEL_K == 32u
TESSERA_FN u32 ds_gumbel_w32(const float* src, const u32* cands, u32 k, u32 vocab, u32 lane, u32 seed_lo,
                             u32 seed_hi, u64 pos_step, float temp, u32 top_k, float top_p, float min_p_ln) {
    const u32 raw_id = (lane < k) ? cands[lane] : 0xffffffffu;
    const float raw_v = (lane < k && raw_id < vocab) ? src[lane] : DS_NEG_INF;
    float max_v = DS_NEG_INF; u32 fallback_id = 0xffffffffu;
    ds_better<true>(max_v, fallback_id, raw_v, raw_id); ds_warp_arg<true>(max_v, fallback_id);
    max_v = __shfl_sync(0xffffffffu, max_v, 0); fallback_id = __shfl_sync(0xffffffffu, fallback_id, 0);
    if (!isfinite(max_v) || fallback_id == 0xffffffffu) return (k > 0u) ? cands[0] : 0u;
    const bool pass = (lane < k) && (raw_id < vocab) && isfinite(raw_v) && (raw_v >= ds_s_floor(max_v, temp, min_p_ln));
    float val = pass ? raw_v : DS_NEG_INF; u32 cid = pass ? raw_id : 0xffffffffu;
    const u32 kept = u32(__popc(__ballot_sync(0xffffffffu, pass)));
    if (kept <= 1u) return fallback_id;
    u32 lim = kept, n_scan = k;
    if ((top_k > 0u && kept > top_k) || (top_p < 1.0f)) {
#pragma unroll
        for (u32 sz = 2u; sz <= 32u; sz <<= 1u)
#pragma unroll
            for (u32 st = sz >> 1u; st > 0u; st >>= 1u) {
                const float ov = __shfl_xor_sync(0xffffffffu, val, int(st)); const u32 oi = __shfl_xor_sync(0xffffffffu, cid, int(st));
                if ((((lane & sz) == 0u) == ((lane & st) == 0u)) ? ds_s_before(ov, oi, val, cid) : ds_s_before(val, cid, ov, oi)) { val = ov; cid = oi; }
            }
        if (top_k > 0u && kept > top_k) lim = top_k;
        if (top_p < 1.0f && lim > 1u) {
            u64 acc = (lane < lim) ? ds_s_fix(ds_s_weight(val, max_v, temp), ds_fixed_scale(kept)) : 0ull;
#pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1u) {
                const u64 o = u64(__shfl_up_sync(0xffffffffu, u32(acc), off)) | (u64(__shfl_up_sync(0xffffffffu, u32(acc >> 32u), off)) << 32u); if (lane >= off) acc += o;
            }
            const u64 tot = u64(__shfl_sync(0xffffffffu, u32(acc), 31)) | (u64(__shfl_sync(0xffffffffu, u32(acc >> 32u), 31)) << 32u);
            const double nd = ceil(double(top_p) * double(tot)); const u32 msk = __ballot_sync(0xffffffffu, (lane < lim) && (acc >= (nd > 0.0 ? u64(nd) : 0ull)));
            lim = (msk != 0u) ? u32(__ffs(int(msk))) : lim;
        }
        n_scan = lim;
    }
    double best_g = -1e308; u32 best_cid = fallback_id; bool found = false;
    const u64 q = (lane < n_scan && cid != 0xffffffffu) ? ds_s_fix(ds_s_weight(val, max_v, temp), ds_fixed_scale(lim)) : 0ull;
    if (q != 0ull) { best_g = log(double(q)) + ds_philox_gumbel(seed_lo, seed_hi, pos_step, cid); best_cid = cid; found = true; }
    ds_warp_gumbel(best_g, best_cid, found);
    return found ? best_cid : fallback_id;
}
#else
TESSERA_FN u32 ds_gumbel_pick(
    float* smem_g_val, u32* smem_g_id, DsWalkMem& smem_buf, float* smem_v, u32* smem_i,
    const float* src_scores, const u32* row_cands, u32 k, u32 vocab, u32 tid, u32 warp, u32 lane,
    u32 seed_lo, u32 seed_hi, u64 pos_step, float temp, u32 top_k, float top_p, float min_p_ln) {
    // Find finite max score and argmax fallback.
    float lmax = DS_NEG_INF;
    u32 larg = 0xffffffffu;
    for (u32 j = tid; j < k; j += DS_WALK_THREADS) {
        const u32 cid = row_cands[j];
        ds_better<true>(lmax, larg, (cid < vocab) ? src_scores[j] : DS_NEG_INF, cid);
    }
    ds_warp_arg<true>(lmax, larg);
    if (lane == 0u) { smem_v[warp] = lmax; smem_i[warp] = larg; }
    ds_barrier();
    if (warp == 0u) {
        float bv = (lane < DS_WALK_WARPS) ? smem_v[lane] : DS_NEG_INF;
        u32 bi = (lane < DS_WALK_WARPS) ? smem_i[lane] : 0xffffffffu;
        ds_warp_arg<true>(bv, bi);
        if (lane == 0u) { smem_v[0] = bv; smem_i[0] = bi; }
    }
    ds_barrier();
    const float max_v = smem_v[0];
    const u32 fallback_id = smem_i[0];
    ds_barrier();
    if (!isfinite(max_v) || fallback_id == 0xffffffffu) return (k > 0u) ? row_cands[0] : 0u;

    // Filter candidates by floor and count survivors.
    const float floor_v = ds_s_floor(max_v, temp, min_p_ln);
    u32 local_kept = 0u;
    for (u32 idx = tid; idx < DS_GUMBEL_K; idx += DS_WALK_THREADS) {
        float v = DS_NEG_INF;
        u32 cid = 0xffffffffu;
        if (idx < k) {
            const u32 raw_id = row_cands[idx];
            const float raw_v = src_scores[idx];
            if (raw_id < vocab && isfinite(raw_v) && raw_v >= floor_v) {
                v = raw_v;
                cid = raw_id;
                local_kept += 1u;
            }
        }
        smem_g_val[idx] = v;
        smem_g_id[idx] = cid;
    }
    local_kept = ds_warp_sum_u32(local_kept);
    if (lane == 0u) {
        smem_i[warp] = local_kept;
    }
    ds_barrier();
    if (warp == 0u) {
        u32 sum = (lane < DS_WALK_WARPS) ? smem_i[lane] : 0u;
        sum = ds_warp_sum_u32(sum);
        if (lane == 0u) {
            smem_i[0] = sum;
        }
    }
    ds_barrier();
    const u32 kept = smem_i[0];
    ds_barrier();
    if (kept <= 1u) {
        return fallback_id;
    }

    // Sort and truncate for top-k or top-p.
    const bool need_topk = (top_k > 0u) && (kept > top_k);
    const bool need_topp = (top_p < 1.0f);
    u32 lim = kept;
    u32 n_scan = k;
    if (need_topk || need_topp) {
        for (u32 size = 2u; size <= DS_GUMBEL_K; size <<= 1u) {
            for (u32 stride = size >> 1u; stride > 0u; stride >>= 1u) {
                for (u32 i = tid; i < DS_GUMBEL_K; i += DS_WALK_THREADS) {
                    const u32 ixj = i ^ stride;
                    if (ixj > i) {
                        const float va = smem_g_val[i];
                        const u32 ia = smem_g_id[i];
                        const float vb = smem_g_val[ixj];
                        const u32 ib = smem_g_id[ixj];
                        const bool asc_dir = (i & size) == 0u;
                        const bool before = ds_s_before(va, ia, vb, ib);
                        if (asc_dir ? !before : before) {
                            smem_g_val[i] = vb;
                            smem_g_id[i] = ib;
                            smem_g_val[ixj] = va;
                            smem_g_id[ixj] = ia;
                        }
                    }
                }
                ds_barrier();
            }
        }
        if (need_topk) {
            lim = top_k;
        }
        if (need_topp && lim > 1u) {
            const float scale0 = ds_fixed_scale(kept);
            for (u32 i = tid; i < lim; i += DS_WALK_THREADS) {
                smem_buf.q[i] = ds_s_fix(ds_s_weight(smem_g_val[i], max_v, temp), scale0);
            }
            ds_barrier();
            if (tid == 0u) {
                u64 total = 0ull;
                for (u32 i = 0u; i < lim; ++i) {
                    total += smem_buf.q[i];
                }
                const double need_d = ceil(double(top_p) * double(total));
                const u64 limit = (need_d > 0.0) ? u64(need_d) : 0ull;
                u64 acc = 0ull;
                u32 keep = lim;
                for (u32 i = 0u; i < lim; ++i) {
                    acc += smem_buf.q[i];
                    if (acc >= limit) {
                        keep = i + 1u;
                        break;
                    }
                }
                smem_i[0] = (keep > 0u) ? keep : 1u;
            }
            ds_barrier();
            lim = smem_i[0];
            ds_barrier();
        }
        n_scan = lim;
    }

    // Exact Philox4x32 Gumbel-Max over retained candidates.
    const float scale = ds_fixed_scale(lim);
    double best_g = -1e308;
    u32 best_cid = fallback_id;
    bool found = false;
    for (u32 i = tid; i < n_scan; i += DS_WALK_THREADS) {
        const u32 cid = smem_g_id[i];
        if (cid == 0xffffffffu) {
            continue;
        }
        const u64 q = ds_s_fix(ds_s_weight(smem_g_val[i], max_v, temp), scale);
        if (q == 0ull) {
            continue;
        }
        const double g = log(double(q)) + ds_philox_gumbel(seed_lo, seed_hi, pos_step, cid);
        ds_gumbel_better(best_g, best_cid, found, g, cid);
    }
    ds_warp_gumbel(best_g, best_cid, found);
    if (lane == 0u) {
        smem_buf.g.v[warp] = best_g;
        smem_i[warp] = best_cid;
        smem_buf.g.f[warp] = u32(found);
    }
    ds_barrier();
    if (warp == 0u) {
        double bg = (lane < DS_WALK_WARPS) ? smem_buf.g.v[lane] : -1e308;
        u32 bi = (lane < DS_WALK_WARPS) ? smem_i[lane] : fallback_id;
        bool bf = (lane < DS_WALK_WARPS) ? (smem_buf.g.f[lane] != 0u) : false;
        ds_warp_gumbel(bg, bi, bf);
        if (lane == 0u) {
            smem_i[0] = bf ? bi : fallback_id;
        }
    }
    ds_barrier();
    const u32 picked = smem_i[0];
    ds_barrier();
    return picked;
}
#endif
#endif

} // namespace

// Top-K shortlist Markov walk with fused w2 and Gumbel-Max.
extern "C" __global__ DS_WALK_BOUNDS void DS_SYM(shortlist_walk)(
    const u32* __restrict__ block_tokens,
    const void* __restrict__ w1,
    const void* __restrict__ w2_sub,
    const void* __restrict__ base_vals,
    const u32* __restrict__ cands,
    const u32* __restrict__ gumbel_params,
    u32* __restrict__ out_ids,
    u32 picks,
    u32 block_size,
    u32 steps,
    u32 k,
    u32 rank,
    u32 vocab,
    u32 flags,
    u32 mult_bits,
    u32 cap_bits) {
    const u32 p = blockIdx.x;
    if (p >= picks) return;
    const u32 tid = threadIdx.x, lane = tid & DS_LANE_MASK, warp = tid / DS_LANES;
    const bool use_smem = rank <= DS_SMEM_RANK, check_pad = (flags & 256u) != 0u;
    const bool fused_w2 = (flags & 512u) != 0u, w2_int4 = (flags & 2048u) != 0u;
    const bool w2_r = (flags & 64u) != 0u;
    const bool reg_x = ((flags & 1u) != 0u) && (((flags & 2u) != 0u) || w2_int4)
        && (rank <= DS_LANES * 8u) && ((rank & 7u) == 0u);
    const u32 lane_c = lane * 8u;

    __shared__ DsWalkMem smem_buf;
    __shared__ float smem_v[DS_WALK_WARPS];
    __shared__ u32 smem_i[DS_WALK_WARPS];
    __shared__ u32 smem_prev;
#if DS_GUMBEL_K > 0u
    __shared__ float smem_g_val[DS_GUMBEL_K];
    __shared__ u32 smem_g_id[DS_GUMBEL_K];
    const u32* gp = gumbel_params + u64(p) * 8u;
    const u32 g_seed_lo = gp[0], g_seed_hi = gp[1], g_top_k = gp[5];
    const u64 g_pos0 = u64(gp[2]) | (u64(gp[3]) << 32u);
    const float g_temp = __uint_as_float(gp[4]), g_top_p = __uint_as_float(gp[6]);
    const float g_min_p_ln = __uint_as_float(gp[7]);
    const bool do_gumbel = ((flags & 1024u) != 0u) && isfinite(g_temp) && (g_temp > 0.0f);
#else
    (void)gumbel_params;
    const bool do_gumbel = false;
#endif
    const float mult = __uint_as_float(mult_bits), cap = __uint_as_float(cap_bits);

    for (u32 s = 0u; s < steps; ++s) {
        const u32 prev_tok = (s == 0u) ? block_tokens[u64(p) * block_size] : smem_prev;
        const bool valid_tok = prev_tok < vocab;
        const u64 w1_base = valid_tok ? u64(prev_tok) * rank : 0ull;
        float4 rx0 = {}, rx1 = {};
        if (reg_x) {
            if (valid_tok && lane_c < rank) {
                const uint4 xw = ds_ro_load(reinterpret_cast<const uint4*>(
                    static_cast<const u16*>(w1) + w1_base + lane_c));
                rx0 = make_float4(prim::from_bf16(u16(xw.x)), prim::from_bf16(u16(xw.x >> 16u)),
                    prim::from_bf16(u16(xw.y)), prim::from_bf16(u16(xw.y >> 16u)));
                rx1 = make_float4(prim::from_bf16(u16(xw.z)), prim::from_bf16(u16(xw.z >> 16u)),
                    prim::from_bf16(u16(xw.w)), prim::from_bf16(u16(xw.w >> 16u)));
            }
        } else if (use_smem) {
            ds_load_smem_x(smem_buf.x, w1, w1_base, rank, tid, DS_WALK_THREADS, flags, valid_tok);
            ds_barrier();
        }

        float best_v = DS_NEG_INF;
        u32 best_j = 0xffffffffu;
        const u64 row_base = (u64(p) * steps + s) * k;
        for (u32 j = warp; j < k; j += DS_WALK_WARPS) {
            const u32 cid = cands[row_base + j];
            if (check_pad && cid >= vocab) {
#if DS_GUMBEL_K > 0u
                if (do_gumbel && lane == 0u) smem_g_val[j] = DS_NEG_INF;
#endif
                continue;
            }
            const u64 w2_base = fused_w2
                ? (u64(cid < vocab ? cid : 0u) * rank)
                : ((row_base + j) * rank);
            const float dot = (valid_tok && (!fused_w2 || cid < vocab))
                ? (reg_x
                    ? ds_warp_sum0(lane_c < rank
                        ? (w2_int4
                            ? ds_dot_i4x8(w2_sub, cid, rank, lane_c, rx0, rx1, w2_r, 0.0f)
                            : ds_dot_bf16x8(ds_ro_load(reinterpret_cast<const uint4*>(
                                static_cast<const u16*>(w2_sub) + w2_base + lane_c)), rx0, rx1, 0.0f))
                        : 0.0f)
                    : (w2_int4
                        ? ds_dot_i4_row(
                            smem_buf.x, w1, w1_base, w2_sub, cid, rank, lane, flags, use_smem)
                        : ds_dot_row(
                            smem_buf.x, w1, w1_base, w2_sub, w2_base, rank, lane, flags, use_smem)))
                : 0.0f;
            if (lane == 0u) {
                const float b = ds_round(
                    ds_ld1(base_vals, row_base + j, (flags & 4u) != 0u),
                    (flags & 128u) != 0u);
                const float v = ds_post(b, dot, flags, mult, cap);
#if DS_GUMBEL_K > 0u
                if (do_gumbel) {
                    smem_g_val[j] = v;
                } else
#endif
                {
                    ds_better<false>(best_v, best_j, v, j);
                }
            }
        }

        if (!do_gumbel) {
            if (lane == 0u) { smem_v[warp] = best_v; smem_i[warp] = best_j; }
            ds_barrier();
            if (warp == 0u) {
                float bv = (lane < DS_WALK_WARPS) ? smem_v[lane] : DS_NEG_INF;
                u32 bj = (lane < DS_WALK_WARPS) ? smem_i[lane] : 0xffffffffu;
                ds_warp_arg<false>(bv, bj);
                if (lane == 0u) {
                    const u32 picked = (bj < k) ? cands[row_base + bj] : 0u;
                    out_ids[u64(p) * steps + s] = picked;
                    smem_prev = picked;
                }
            }
        }
#if DS_GUMBEL_K > 0u
        else {
            ds_barrier();
#if defined(TESSERA_CUDA) && DS_GUMBEL_K == 32u
            const u32 picked = (warp == 0u) ? ds_gumbel_w32(smem_g_val, cands + row_base, k, vocab, lane, g_seed_lo, g_seed_hi, g_pos0 + u64(s), g_temp, g_top_k, g_top_p, g_min_p_ln) : 0u;
#else
            const u32 picked = ds_gumbel_pick(
                smem_g_val, smem_g_id, smem_buf, smem_v, smem_i,
                smem_g_val, cands + row_base, k, vocab, tid, warp, lane,
                g_seed_lo, g_seed_hi, g_pos0 + u64(s),
                g_temp, g_top_k, g_top_p, g_min_p_ln);
#endif
            if (tid == 0u) {
                out_ids[u64(p) * steps + s] = picked;
                smem_prev = picked;
            }
        }
#endif
        if (s + 1u < steps) ds_barrier();
    }
}

// Fused confidence head reading `w1` from anchor and `ids`.
extern "C" __global__ DS_CONF_BOUNDS void DS_SYM(shortlist_conf)(
    const void* __restrict__ draft,
    const void* __restrict__ proj,
    const void* __restrict__ bias,
    const void* __restrict__ w1,
    const u32* __restrict__ block_tokens,
    const u32* __restrict__ ids,
    void* __restrict__ out,
    u32 picks,
    u32 block_size,
    u32 steps,
    u32 hidden,
    u32 rank,
    u32 vocab,
    u32 flags) {
    const u32 row = blockIdx.x, total = picks * steps;
    if (row >= total) return;
    const u32 tid = threadIdx.x, lane = tid & DS_LANE_MASK, warp = tid / DS_LANES;
    const u32 p = row / steps, s = row % steps;
    const bool draft_bf16 = (flags & 1u) != 0u, w1_bf16 = (flags & 2u) != 0u;
    const bool proj_bf16 = (flags & 4u) != 0u, bias_bf16 = (flags & 8u) != 0u;
    const bool out_bf16 = (flags & 16u) != 0u, dot_bf16 = (flags & 32u) != 0u;
    const bool add_bf16 = (flags & 64u) != 0u, feat_bf16 = (flags & 128u) != 0u;

    const u32 prev_tok = (s == 0u) ? block_tokens[u64(p) * block_size] : ids[u64(p) * steps + (s - 1u)];
    const bool valid_tok = prev_tok < vocab;
    const u64 d_off = u64(row) * hidden;
    const u64 w_off = valid_tok ? u64(prev_tok) * rank : 0ull;

    float acc = 0.0f;
    if (draft_bf16 && proj_bf16 && (hidden & 7u) == 0u) {
        const u16* dp = static_cast<const u16*>(draft) + d_off;
        const u16* pp = static_cast<const u16*>(proj);
        for (u32 c = tid * 8u; c < hidden; c += DS_THREADS * 8u) {
            const uint4 dv = ds_ro_load(reinterpret_cast<const uint4*>(dp + c));
            const uint4 pv = ds_ro_load(reinterpret_cast<const uint4*>(pp + c));
            acc = ds_dot_bf16_pair(dv, pv, acc);
        }
    } else {
        for (u32 c = tid; c < hidden; c += DS_THREADS) {
            const float dv = ds_round(ds_ld1(draft, d_off + c, draft_bf16), feat_bf16);
            acc = fmaf(dv, ds_ld1(proj, c, proj_bf16), acc);
        }
    }
    if (valid_tok) {
        if (w1_bf16 && proj_bf16 && (hidden & 7u) == 0u && (rank & 7u) == 0u) {
            const u16* wp = static_cast<const u16*>(w1) + w_off;
            const u16* pp = static_cast<const u16*>(proj) + hidden;
            for (u32 c = tid * 8u; c < rank; c += DS_THREADS * 8u) {
                const uint4 ev = ds_ro_load(reinterpret_cast<const uint4*>(wp + c));
                const uint4 pv = ds_ro_load(reinterpret_cast<const uint4*>(pp + c));
                acc = ds_dot_bf16_pair(ev, pv, acc);
            }
        } else {
            for (u32 c = tid; c < rank; c += DS_THREADS) {
                const float ev = ds_round(ds_ld1(w1, w_off + c, w1_bf16), feat_bf16);
                acc = fmaf(ev, ds_ld1(proj, u64(hidden) + u64(c), proj_bf16), acc);
            }
        }
    }

    __shared__ float smem_s[DS_WARPS];
    const float wsum = ds_warp_sum0(acc);
    if (lane == 0u) smem_s[warp] = wsum;
    ds_barrier();
    if (tid == 0u) {
        float sum = 0.0f;
        for (u32 w = 0u; w < DS_WARPS; ++w) sum += smem_s[w];
        const float dot = ds_round(sum, dot_bf16);
        const float z = ds_round(dot + ds_ld1(bias, 0u, bias_bf16), add_bf16);
        ds_st1(out, row, ds_sigmoid(z), out_bf16);
    }
}

// Parent-conditioned Markov branch scores on the Top-K shortlist.
extern "C" __global__ DS_BRANCH_BOUNDS void DS_SYM(branch_score)(
    const u32* __restrict__ parents,
    const void* __restrict__ w1,
    const void* __restrict__ w2_sub,
    const void* __restrict__ base_vals,
    void* __restrict__ out_scores,
    u32 branches,
    u32 k,
    u32 rank,
    u32 vocab,
    u32 base_stride,
    u32 w2_stride,
    u32 k_tile,
    u32 flags,
    u32 mult_bits,
    u32 cap_bits) {
    const u32 b = blockIdx.x;
    if (b >= branches) return;
    const u32 j_begin = (k_tile > 0u) ? (blockIdx.y * k_tile) : 0u;
    if (j_begin >= k) return;
    const u32 j_end = (k_tile > 0u && j_begin + k_tile < k) ? (j_begin + k_tile) : k;
    const u32 tid = threadIdx.x, lane = tid & DS_LANE_MASK, warp = tid / DS_LANES;
    const bool use_smem = rank <= DS_SMEM_RANK;

    __shared__ alignas(16) float smem_x[DS_SMEM_RANK];
    const u32 tok = parents[b];
    const bool valid_tok = tok < vocab;
    if (use_smem) {
        const u64 w1_base = valid_tok ? u64(tok) * rank : 0ull;
        ds_load_smem_x(smem_x, w1, w1_base, rank, tid, DS_BRANCH_THREADS, flags, valid_tok);
        ds_barrier();
    }

    const float mult = __uint_as_float(mult_bits);
    const float cap = __uint_as_float(cap_bits);
    for (u32 j = j_begin + warp; j < j_end; j += DS_BRANCH_WARPS) {
        const float dot = valid_tok
            ? ds_dot_row(
                smem_x, w1, u64(tok) * rank, w2_sub, u64(b) * w2_stride + u64(j) * rank, rank,
                lane, flags, use_smem)
            : 0.0f;
        if (lane == 0u) {
            const float bv = ds_round(
                ds_ld1(base_vals, u64(b) * base_stride + j, (flags & 4u) != 0u),
                (flags & 128u) != 0u);
            ds_st1(
                out_scores, u64(b) * k + j, ds_post(bv, dot, flags, mult, cap),
                (flags & 16u) != 0u);
        }
    }
}

#endif
