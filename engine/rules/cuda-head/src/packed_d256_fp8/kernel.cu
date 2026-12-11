// Blackwell SM120+ MXFP8 packed FlashAttention-2 for head_dim = 256.

#include <tessera/1/core>
#include <tessera/1/mma>

using namespace tessera;
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 FP8_WARPS = 4u;
constexpr u32 FP8_THREADS = FP8_WARPS * 32u;
constexpr u32 FP8_BQ = 64u;
constexpr u32 FP8_BK = 64u;
constexpr u32 FP8_D = 256u;
constexpr u32 FP8_KS = FP8_D / 32u;
constexpr u32 FP8_DT = FP8_D / 8u;
constexpr u32 FP8_NT = FP8_BK / 8u;
constexpr u32 FP8_PKS = FP8_BK / 32u;
constexpr u32 FP8_QSK = 2u;
constexpr u32 FP8_QRK = FP8_KS - FP8_QSK;
constexpr u32 FP8_P_SCALE = 119u;  // 2^-8 = 1 / 256
constexpr float FP8_NEG_INF = -1e30f;
constexpr float FP8_CUT = -1e20f;
constexpr float FP8_LOG2E = 1.4426950408889634f;

#ifdef FA2_FP8_X_BF16
using Fa2Fp8In = u16;
#else
using Fa2Fp8In = float;
#endif
#ifdef FA2_FP8_Y_BF16
using Fa2Fp8Out = u16;
#else
using Fa2Fp8Out = float;
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define FA2_FP8_ACTIVE 1
#else
#define FA2_FP8_ACTIVE 0
#endif

#if FA2_FP8_ACTIVE

TESSERA_FN float fp8_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

TESSERA_FN float fp8_rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

TESSERA_FN u32 fp8_swiz256(u32 row, u32 col) {
    return col ^ ((row & 15u) << 4u);
}

TESSERA_FN u32 fp8_swiz64(u32 row, u32 col) {
    return col ^ (((row >> 1u) & 3u) << 4u);
}

TESSERA_FN u32 fp8_tma_swiz16(u32 r, u32 c16) {
    return (c16 ^ ((r >> 1u) & 3u)) << 2u;
}

TESSERA_FN u32 fp8_e4m3x2(float lo, float hi) {
    u16 out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
}

TESSERA_FN u32 fp8_pack4(float a, float b, float c, float d) {
    return fp8_e4m3x2(a, b) | (fp8_e4m3x2(c, d) << 16u);
}

// Sum of the two E4M3 values the MMA reads.
TESSERA_FN float fp8_e4m3x2_sum(u32 e) {
    u32 h;
    float lo, hi;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(u16(e)));
    asm("{.reg .b16 h_lo, h_hi; mov.b32 {h_lo, h_hi}, %2; cvt.f32.f16 %0, h_lo; cvt.f32.f16 %1, h_hi;}"
        : "=f"(lo), "=f"(hi)
        : "r"(h));
    return lo + hi;
}

template <u16 AA, u16 BB>
TESSERA_FN void fp8_mma_mx8(float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb) {
    const u16 aa = AA, bb = BB, z = 0u;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(aa), "h"(z), "r"(sb), "h"(bb), "h"(z));
}

TESSERA_FN void fp8_cp16(void* dst, const void* src) {
    u32 a = u32(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src) : "memory");
}

TESSERA_FN void fp8_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

TESSERA_FN void fp8_cp_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

TESSERA_FN void fp8_cp_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

TESSERA_FN float fp8_row_max4(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

TESSERA_FN float fp8_row_sum4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

TESSERA_FN float fp8_warp_max(float v) {
#pragma unroll
    for (u32 sh = 16u; sh > 0u; sh >>= 1u) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, sh));
    }
    return v;
}

TESSERA_FN u32 fp8_pack_warp_bytes(float v, float inv, u32 lane) {
    u32 b = fp8_e4m3x2(v * inv, 0.0f) & 0xffu;
    b |= (__shfl_down_sync(0xffffffffu, b, 1) & 0xffu) << 8u;
    b |= (__shfl_down_sync(0xffffffffu, b, 8) & 0xffffu) << 16u;
    u32 wi = lane & 7u;
    u32 src = ((wi >> 2u) << 4u) | ((wi & 3u) << 1u);
    return __shfl_sync(0xffffffffu, b, src);
}

TESSERA_FN float4 fp8_ld4(const Fa2Fp8In* p) {
#ifdef FA2_FP8_X_BF16
    uint2 h = *reinterpret_cast<const uint2*>(p);
    return make_float4(
        __uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xffff0000u),
        __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xffff0000u));
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

TESSERA_FN void fp8_ld8(const Fa2Fp8In* p, float4& lo, float4& hi) {
#ifdef FA2_FP8_X_BF16
    uint4 h = *reinterpret_cast<const uint4*>(p);
    lo = make_float4(
        __uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xffff0000u),
        __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xffff0000u));
    hi = make_float4(
        __uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xffff0000u),
        __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xffff0000u));
#else
    lo = *reinterpret_cast<const float4*>(p);
    hi = *reinterpret_cast<const float4*>(p + 4u);
#endif
}

TESSERA_FN uint4 fp8_ld8_bf16(const Fa2Fp8In* p) {
#ifdef FA2_FP8_X_BF16
    return *reinterpret_cast<const uint4*>(p);
#else
    float4 lo = *reinterpret_cast<const float4*>(p);
    float4 hi = *reinterpret_cast<const float4*>(p + 4u);
    return make_uint4(
        mma::f32x2_to_bf16x2(lo.x, lo.y), mma::f32x2_to_bf16x2(lo.z, lo.w),
        mma::f32x2_to_bf16x2(hi.x, hi.y), mma::f32x2_to_bf16x2(hi.z, hi.w));
#endif
}

TESSERA_FN void fp8_st2(Fa2Fp8Out* p, float a, float b) {
#ifdef FA2_FP8_Y_BF16
    *reinterpret_cast<u32*>(p) = mma::f32x2_to_bf16x2(a, b);
#else
    *reinterpret_cast<float2*>(p) = make_float2(a, b);
#endif
}

TESSERA_FN void fp8_load_q_row_preq(
    const u32* qp, uint2 qsc, u32 q_tmp[FP8_KS][4], u32 dst, u32 l, u32& sc0, u32& sc1) {
    sc0 = (qp != nullptr) ? qsc.x : 0x7F7F7F7Fu;
    sc1 = (qp != nullptr) ? qsc.y : 0x7F7F7F7Fu;
#pragma unroll
    for (u32 ks = 0u; ks < FP8_KS; ks++) {
        if (qp != nullptr) {
            q_tmp[ks][dst] = qp[ks * 8u + l];
            q_tmp[ks][dst + 2u] = qp[ks * 8u + l + 4u];
        } else {
            q_tmp[ks][dst] = 0u;
            q_tmp[ks][dst + 2u] = 0u;
        }
    }
}

// Quantizes one Q row into pre-scaled MXFP8 blocks.
TESSERA_FN void fp8_load_q_row(
    const Fa2Fp8In* qp, u32 q_tmp[FP8_KS][4], u32 dst, float sc_l2, u32 l, u32& sc0, u32& sc1) {
    sc0 = 0u;
    sc1 = 0u;
#pragma unroll
    for (u32 ks = 0u; ks < FP8_KS; ks++) {
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a2 = a0;
        if (qp != nullptr) {
            a0 = fp8_ld4(qp + ks * 32u + (l << 2u));
            a2 = fp8_ld4(qp + ks * 32u + (l << 2u) + 16u);
            a0.x *= sc_l2; a0.y *= sc_l2; a0.z *= sc_l2; a0.w *= sc_l2;
            a2.x *= sc_l2; a2.y *= sc_l2; a2.z *= sc_l2; a2.w *= sc_l2;
        }
        float qm = fmaxf(
            fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))),
            fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a2.z), fabsf(a2.w))));
        // All lanes shuffle. Rows past `m` give scale 127.
        float inv = 1.0f;
        u32 sb = mma::mx_scale(fp8_row_max4(qm), inv);
        q_tmp[ks][dst] = fp8_pack4(a0.x * inv, a0.y * inv, a0.z * inv, a0.w * inv);
        q_tmp[ks][dst + 2u] = fp8_pack4(a2.x * inv, a2.y * inv, a2.z * inv, a2.w * inv);
        if (ks < 4u) sc0 |= (sb & 0xffu) << (ks << 3u);
        else sc1 |= (sb & 0xffu) << ((ks - 4u) << 3u);
    }
}

TESSERA_FN void fp8_cp_k(
    u8 (&s_k)[FP8_BK][FP8_D],
    uint2 (&s_ksc)[FP8_BK],
    const u8* src,
    const uint2* ksc_src,
    u32 tid) {
#pragma unroll
    for (u32 it = 0u; it < 8u; it++) {
        u32 idx = tid + it * FP8_THREADS;
        u32 kr = idx >> 4u;
        u32 c16 = (idx & 15u) << 4u;
        fp8_cp16(&s_k[kr][fp8_swiz256(kr, c16)], src + (idx << 4u));
    }
    if (tid < 32u) {
        fp8_cp16(&s_ksc[tid << 1u], ksc_src + (tid << 1u));
    }
}

TESSERA_FN void fp8_cp_v(
    u8 (&s_v)[FP8_D][FP8_BK],
    u16 (&s_vsc)[FP8_D],
    const u8* src,
    const u32* vsc_src,
    u32 tid) {
#pragma unroll
    for (u32 it = 0u; it < 8u; it++) {
        u32 idx = tid + it * FP8_THREADS;
        u32 dr = idx >> 2u;
        u32 c16 = (idx & 3u) << 4u;
        fp8_cp16(&s_v[dr][fp8_swiz64(dr, c16)], src + (idx << 4u));
    }
    if (tid < 32u) {
        fp8_cp16(&s_vsc[tid << 3u], vsc_src + (tid << 2u));
    }
}

template <u32 KS>
TESSERA_FN void fp8_qk_kstep(
    float sc[FP8_NT][4],
    const u32 qa[4],
    const u8 (&s_k)[FP8_BK][FP8_D],
    const uint2 (&s_ksc)[FP8_BK],
    u32 q_sc0,
    u32 q_sc1,
    u32 krow0,
    u32 kcol_l,
    u32 g) {
    constexpr u16 BY = u16(KS & 3u);
    u32 sa = (KS < 4u) ? q_sc0 : q_sc1;
    u32 kb0[4], kb1[4];
    u32 kc = KS * 32u + kcol_l;
    mma::ldmatrix_x4(kb0, &s_k[krow0][fp8_swiz256(krow0, kc)]);
#pragma unroll
    for (u32 nt = 0u; nt < FP8_NT; nt += 2u) {
        if (nt + 2u < FP8_NT) {
            u32 krn = (nt + 2u) * 8u + krow0;
            mma::ldmatrix_x4(
                ((nt >> 1u) & 1u) ? kb0 : kb1, &s_k[krn][fp8_swiz256(krn, kc)]);
        }
        u32* kc_cur = ((nt >> 1u) & 1u) ? kb1 : kb0;
        u32 sb0 = (KS < 4u) ? s_ksc[nt * 8u + g].x : s_ksc[nt * 8u + g].y;
        u32 sb1 = (KS < 4u) ? s_ksc[(nt + 1u) * 8u + g].x : s_ksc[(nt + 1u) * 8u + g].y;
        fp8_mma_mx8<BY, BY>(sc[nt], qa, kc_cur, sa, sb0);
        fp8_mma_mx8<BY, BY>(sc[nt + 1u], qa, kc_cur + 2u, sa, sb1);
    }
}

template <u32 KS>
TESSERA_FN void fp8_pv_kstep(
    float o_acc[FP8_DT][4],
    const u32 p_a[4],
    const u8 (&s_v)[FP8_D][FP8_BK],
    const u16 (&s_vsc)[FP8_D],
    u32 dr_l,
    u32 vc_l,
    u32 g) {
    constexpr u16 BY = u16(KS);
    u32 c16 = KS * 32u + vc_l;
    u32 vb0[4], vb1[4];
    mma::ldmatrix_x4(vb0, &s_v[dr_l][fp8_swiz64(dr_l, c16)]);
#pragma unroll
    for (u32 dt = 0u; dt < FP8_DT; dt += 2u) {
        if (dt + 2u < FP8_DT) {
            u32 drn = (dt + 2u) * 8u + dr_l;
            mma::ldmatrix_x4(((dt >> 1u) & 1u) ? vb0 : vb1, &s_v[drn][fp8_swiz64(drn, c16)]);
        }
        u32* vc = ((dt >> 1u) & 1u) ? vb1 : vb0;
        u32 sb0 = u32(s_vsc[dt * 8u + g]);
        u32 sb1 = u32(s_vsc[(dt + 1u) * 8u + g]);
        fp8_mma_mx8<0u, BY>(o_acc[dt], p_a, vc, FP8_P_SCALE, sb0);
        fp8_mma_mx8<0u, BY>(o_acc[dt + 1u], p_a, vc + 2u, FP8_P_SCALE, sb1);
    }
}

#endif  // FA2_FP8_ACTIVE

}  // namespace

// Quantizes K and transposes V into MXFP8 tiles.
#define FP8_PREP_MIN_BLK 3
extern "C" __global__ __launch_bounds__(FP8_THREADS, FP8_PREP_MIN_BLK) void fa2_fp8_prep_kv(
    const Fa2Fp8In* __restrict__ k,
    const Fa2Fp8In* __restrict__ v,
    u8* __restrict__ out,
    u32 m,
    u32 kv_heads,
    u32 k_stride,
    u32 k_off,
    u32 v_stride,
    u32 v_off) {
#if FA2_FP8_ACTIVE
    TESSERA_PDL();
    __shared__ __align__(16) u32 s_v2[FP8_BK][128];

    u32 tile = blockIdx.x;
    u32 hkv = blockIdx.y;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 col = lane << 3u;

    u32 n_tiles = (m + FP8_BK - 1u) >> 6u;
    u32 m_pad = n_tiles << 6u;
    u32 k0 = tile << 6u;
    u64 plane = u64(kv_heads) * u64(m_pad) * u64(FP8_D);
    u64 ksc_bytes = u64(kv_heads) * u64(m_pad) * 8ull;

    u8* k_dst = out + (u64(hkv) * u64(m_pad) + u64(k0)) * u64(FP8_D);
    u8* v_dst = out + plane + (u64(hkv) * u64(n_tiles) + u64(tile)) * 16384ull;
    uint2* ksc_dst =
        reinterpret_cast<uint2*>(out + 2ull * plane) + u64(hkv) * u64(m_pad) + u64(k0);
    u32* vsc_dst = reinterpret_cast<u32*>(out + 2ull * plane + ksc_bytes)
                   + (u64(hkv) * u64(n_tiles) + u64(tile)) * 128ull;

    const Fa2Fp8In* kb = k + u64(k_off) + u64(hkv) * u64(FP8_D) + u64(col);
    const Fa2Fp8In* vb = v + u64(v_off) + u64(hkv) * u64(FP8_D) + u64(col);

    // Part A: per-32 MXFP8 quantization of K.
#pragma unroll 2
    for (u32 step = 0u; step < (FP8_BK / FP8_WARPS); step++) {
        u32 r = warp + step * FP8_WARPS;
        u32 kr = k0 + r;
        float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 hi = lo;
        float rm = 0.0f;
        if (kr < m) {
            fp8_ld8(kb + u64(kr) * u64(k_stride), lo, hi);
            rm = fmaxf(
                fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(lo.z), fabsf(lo.w))),
                fmaxf(fmaxf(fabsf(hi.x), fabsf(hi.y)), fmaxf(fabsf(hi.z), fabsf(hi.w))));
        }
        rm = fp8_row_max4(rm);
        float inv = 1.0f;
        u32 sc = (kr < m) ? mma::mx_scale(rm, inv) : 127u;
        if (kr >= m) inv = 0.0f;
        u32 q0 = fp8_pack4(lo.x * inv, lo.y * inv, lo.z * inv, lo.w * inv);
        u32 q1 = fp8_pack4(hi.x * inv, hi.y * inv, hi.z * inv, hi.w * inv);
        *reinterpret_cast<uint2*>(k_dst + u64(r) * u64(FP8_D) + u64(col)) = make_uint2(q0, q1);

        u32 b0 = __shfl_sync(0xffffffffu, sc, 0);
        u32 b1 = __shfl_sync(0xffffffffu, sc, 4);
        u32 b2 = __shfl_sync(0xffffffffu, sc, 8);
        u32 b3 = __shfl_sync(0xffffffffu, sc, 12);
        u32 b4 = __shfl_sync(0xffffffffu, sc, 16);
        u32 b5 = __shfl_sync(0xffffffffu, sc, 20);
        u32 b6 = __shfl_sync(0xffffffffu, sc, 24);
        u32 b7 = __shfl_sync(0xffffffffu, sc, 28);
        if (lane == 0u) {
            ksc_dst[r] = make_uint2(
                b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u),
                b4 | (b5 << 8u) | (b6 << 16u) | (b7 << 24u));
        }
    }

    // Part B: transpose and quantize V in SMEM.
#pragma unroll 2
    for (u32 step = 0u; step < (FP8_BK / FP8_WARPS); step++) {
        u32 r = warp + step * FP8_WARPS;
        u32 kr = k0 + r;
        uint4 h = (kr < m) ? fp8_ld8_bf16(vb + u64(kr) * u64(v_stride)) : make_uint4(0u, 0u, 0u, 0u);
        u32 c2 = lane << 2u;
        u32 sw = r & 31u;
        s_v2[r][c2 ^ sw] = h.x;
        s_v2[r][(c2 + 1u) ^ sw] = h.y;
        s_v2[r][(c2 + 2u) ^ sw] = h.z;
        s_v2[r][(c2 + 3u) ^ sw] = h.w;
    }
    prim::block_sync();

    u32 c2_base = warp * 32u;
#pragma unroll 2
    for (u32 step = 0u; step < 32u; step++) {
        u32 c2 = c2_base + step;
        u32 p0 = s_v2[lane][c2 ^ lane];
        u32 p1 = s_v2[lane + 32u][c2 ^ lane];
        float v0_lo = __uint_as_float(p0 << 16u);
        float v0_hi = __uint_as_float(p0 & 0xffff0000u);
        float v1_lo = __uint_as_float(p1 << 16u);
        float v1_hi = __uint_as_float(p1 & 0xffff0000u);

        float inv0_lo = 1.0f, inv1_lo = 1.0f, inv0_hi = 1.0f, inv1_hi = 1.0f;
        u32 sc0_lo = mma::mx_scale(fp8_warp_max(fabsf(v0_lo)), inv0_lo);
        u32 sc1_lo = mma::mx_scale(fp8_warp_max(fabsf(v1_lo)), inv1_lo);
        u32 sc0_hi = mma::mx_scale(fp8_warp_max(fabsf(v0_hi)), inv0_hi);
        u32 sc1_hi = mma::mx_scale(fp8_warp_max(fabsf(v1_hi)), inv1_hi);

        u32 w0_lo = fp8_pack_warp_bytes(v0_lo, inv0_lo, lane);
        u32 w1_lo = fp8_pack_warp_bytes(v1_lo, inv1_lo, lane);
        u32 w0_hi = fp8_pack_warp_bytes(v0_hi, inv0_hi, lane);
        u32 w1_hi = fp8_pack_warp_bytes(v1_hi, inv1_hi, lane);

        u32 quad = lane >> 3u;
        u32 out_w = (quad == 0u) ? w0_lo : ((quad == 1u) ? w1_lo : ((quad == 2u) ? w0_hi : w1_hi));
        *reinterpret_cast<u32*>(v_dst + u64(c2) * 128ull + u64(lane << 2u)) = out_w;
        if (lane == 0u) {
            vsc_dst[c2] = sc0_lo | (sc1_lo << 8u) | (sc0_hi << 16u) | (sc1_hi << 24u);
        }
    }
#else
    (void)k; (void)v; (void)out; (void)m; (void)kv_heads;
    (void)k_stride; (void)k_off; (void)v_stride; (void)v_off;
#endif
}

#if FA2_FP8_ACTIVE
union alignas(16) Fa2Fp8Smem {
    struct {
        u8 k[FP8_BK][FP8_D];
        u8 v[FP8_D][FP8_BK];
        uint2 ksc[FP8_BK];
        u16 vsc[FP8_D];
    } kv;
    struct {
        u8 q[FP8_BQ][FP8_D];
        u32 sc[FP8_BQ][2];
    } epi;
};
#endif

// Pipelined Blackwell MXFP8 FlashAttention-2 for head_dim = 256.
#define FP8_ATTN_MIN_BLK 2
extern "C" __global__ __launch_bounds__(FP8_THREADS, FP8_ATTN_MIN_BLK) void fa2_packed_d256_fp8(
    const Fa2Fp8In* __restrict__ q,
    const u8* __restrict__ packed_kv,
    const u32* __restrict__ bounds,
    Fa2Fp8Out* __restrict__ out,
    float scale,
    u32 m,
    u32 heads,
    u32 kv_heads,
    u32 causal,
    u32 q_stride,
    u32 q_off) {
#if FA2_FP8_ACTIVE
    TESSERA_PDL();
    __shared__ Fa2Fp8Smem sm;
    __shared__ __align__(16) u32 s_q[FP8_WARPS][FP8_QSK][32][4];
    __shared__ u32 s_from[FP8_BQ];
    __shared__ u32 s_to[FP8_BQ];
    __shared__ u32 s_wmin[FP8_WARPS];
    __shared__ u32 s_wmax[FP8_WARPS];
    __shared__ u32 s_wtr[FP8_WARPS][4];
    __shared__ u32 s_meta[4];

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 g = lane >> 2u;
    u32 l = lane & 3u;

#ifdef FA2_FP8_OUT_XPRE
    u32 num_qt = ((m + 127u) >> 7u) << 1u;
#else
    u32 num_qt = (m + FP8_BQ - 1u) / FP8_BQ;
#endif
    u32 hq = blockIdx.x;
    u32 q_raw = blockIdx.y;
    if (causal == 0u && heads == kv_heads) {
        u32 lin = blockIdx.y * heads + blockIdx.x;
        hq = lin / num_qt;
        q_raw = lin - hq * num_qt;
    }
    u32 q_tile = (causal != 0u) ? (num_qt - 1u - q_raw) : q_raw;
    u32 q0 = q_tile * FP8_BQ;
    u32 hkv = hq / (heads / kv_heads);
    float sc_l2 = scale * FP8_LOG2E;

    if (tid < FP8_BQ) {
        u32 r = q0 + tid;
        u32 f = 0u, t = 0u;
        if (r < m) {
            f = bounds[u64(r) * 2u];
            u32 end = bounds[u64(r) * 2u + 1u];
            t = (causal != 0u && r + 1u < end) ? (r + 1u) : end;
            if (t > m) t = m;
            if (f > t) f = t;
        }
        s_from[tid] = f;
        s_to[tid] = t;
    }
    prim::block_sync();

    u32 qi_b = warp * 16u + (lane & 15u);
    u32 rf_b = s_from[qi_b], rt_b = s_to[qi_b];
    bool has_b = rf_b < rt_b;
    bool in_m = (q0 + qi_b) < m;
    u32 mn_f = has_b ? rf_b : m;
    u32 mx_t = has_b ? rt_b : 0u;
    u32 mx_f = in_m ? rf_b : 0u;
    u32 mn_t = in_m ? rt_b : 0xffffffffu;
#pragma unroll
    for (int off_s = 8; off_s > 0; off_s >>= 1) {
        mn_f = min(mn_f, __shfl_xor_sync(0xffffffffu, mn_f, off_s));
        mx_t = max(mx_t, __shfl_xor_sync(0xffffffffu, mx_t, off_s));
        mx_f = max(mx_f, __shfl_xor_sync(0xffffffffu, mx_f, off_s));
        mn_t = min(mn_t, __shfl_xor_sync(0xffffffffu, mn_t, off_s));
    }
    if (lane == 0u) {
        s_wmin[warp] = mn_f;
        s_wmax[warp] = mx_t;
        s_wtr[warp][0] = mn_f;
        s_wtr[warp][1] = mx_f;
        s_wtr[warp][2] = mn_t;
        s_wtr[warp][3] = mx_t;
    }
    if (tid == 0u) {
        s_meta[0] = hq;
        s_meta[1] = q0;
        s_meta[2] = hkv;
    }
    prim::block_sync();

    u32 kv_start = min(min(s_wmin[0], s_wmin[1]), min(s_wmin[2], s_wmin[3])) & ~(FP8_BK - 1u);
    u32 kv_end = max(max(s_wmax[0], s_wmax[1]), max(s_wmax[2], s_wmax[3]));
    if (tid == 0u) s_meta[3] = kv_end;

    u32 n_tiles = (m + FP8_BK - 1u) >> 6u;
    u32 m_pad = n_tiles << 6u;
    u64 plane = u64(kv_heads) * u64(m_pad) * u64(FP8_D);
    u64 ksc_bytes = u64(kv_heads) * u64(m_pad) * 8ull;

    u32 q_reg[FP8_QRK][4];
    u32 q_sc0 = 0u, q_sc1 = 0u;
    {
        u32 ql0 = warp * 16u + g;
        u32 ql1 = ql0 + 8u;
        u32 qr0 = q0 + ql0, qr1 = q0 + ql1;
        u32 q_tmp[FP8_KS][4];
        u32 sc0_r0, sc1_r0, sc0_r1, sc1_r1;
#ifdef FA2_FP8_PREQ
        (void)q; (void)sc_l2; (void)q_stride; (void)q_off;
        u64 vsc_bytes = u64(kv_heads) * u64(n_tiles) * 512ull;
        u64 q_base = 2ull * plane + ksc_bytes + vsc_bytes;
        u64 q_plane = u64(heads) * u64(m_pad) * u64(FP8_D);
        const u8* q_head = packed_kv + q_base + u64(hq) * u64(m_pad) * u64(FP8_D);
        const uint2* qsc_head =
            reinterpret_cast<const uint2*>(packed_kv + q_base + q_plane) + u64(hq) * u64(m_pad);
        const u32* qp0 = (qr0 < m) ? reinterpret_cast<const u32*>(q_head + u64(qr0) * u64(FP8_D)) : nullptr;
        const u32* qp1 = (qr1 < m) ? reinterpret_cast<const u32*>(q_head + u64(qr1) * u64(FP8_D)) : nullptr;
        uint2 qsc0 = (qr0 < m) ? qsc_head[qr0] : make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
        uint2 qsc1 = (qr1 < m) ? qsc_head[qr1] : make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
        fp8_load_q_row_preq(qp0, qsc0, q_tmp, 0u, l, sc0_r0, sc1_r0);
        fp8_load_q_row_preq(qp1, qsc1, q_tmp, 1u, l, sc0_r1, sc1_r1);
#else
        const Fa2Fp8In* qp0 =
            (qr0 < m) ? (q + u64(qr0) * u64(q_stride) + u64(q_off) + u64(hq) * u64(FP8_D))
                      : nullptr;
        const Fa2Fp8In* qp1 =
            (qr1 < m) ? (q + u64(qr1) * u64(q_stride) + u64(q_off) + u64(hq) * u64(FP8_D))
                      : nullptr;
        fp8_load_q_row(qp0, q_tmp, 0u, sc_l2, l, sc0_r0, sc1_r0);
        fp8_load_q_row(qp1, q_tmp, 1u, sc_l2, l, sc0_r1, sc1_r1);
#endif
        q_sc0 = (l & 1u) ? sc0_r1 : sc0_r0;
        q_sc1 = (l & 1u) ? sc1_r1 : sc1_r0;
#pragma unroll
        for (u32 ks = 0u; ks < FP8_KS; ks++) {
            if (ks < FP8_QRK) {
                q_reg[ks][0] = q_tmp[ks][0];
                q_reg[ks][1] = q_tmp[ks][1];
                q_reg[ks][2] = q_tmp[ks][2];
                q_reg[ks][3] = q_tmp[ks][3];
            } else {
                *reinterpret_cast<uint4*>(s_q[warp][ks - FP8_QRK][lane]) =
                    make_uint4(q_tmp[ks][0], q_tmp[ks][1], q_tmp[ks][2], q_tmp[ks][3]);
            }
        }
    }

    const u8* k_head = packed_kv + u64(hkv) * u64(m_pad) * u64(FP8_D);
    const u8* v_head = packed_kv + plane + u64(hkv) * u64(n_tiles) * 16384ull;
    const uint2* ksc_head =
        reinterpret_cast<const uint2*>(packed_kv + 2ull * plane) + u64(hkv) * u64(m_pad);
    const u32* vsc_head = reinterpret_cast<const u32*>(packed_kv + 2ull * plane + ksc_bytes)
                          + u64(hkv) * u64(n_tiles) * 128ull;

    if (kv_start < kv_end) {
        fp8_cp_k(sm.kv.k, sm.kv.ksc, k_head + u64(kv_start) * u64(FP8_D), ksc_head + kv_start, tid);
        fp8_cp_commit();
    }

    float o_acc[FP8_DT][4] = {};
    float m_max0 = FP8_NEG_INF, m_max1 = FP8_NEG_INF;
    float l_sum0 = 0.0f, l_sum1 = 0.0f;

    u32 ql0 = warp * 16u + g;
    u32 ql1 = ql0 + 8u;
    u32 c_pair = l << 1u;

    for (u32 k0 = kv_start; k0 < kv_end; k0 += FP8_BK) {
        u32 tile = k0 >> 6u;
        u32 next_k0 = k0 + FP8_BK;
        bool has_next = next_k0 < kv_end;
        fp8_cp_wait0();
        prim::block_sync();

        fp8_cp_v(sm.kv.v, sm.kv.vsc, v_head + u64(tile) * 16384ull, vsc_head + u64(tile) * 128ull, tid);
        fp8_cp_commit();

        u32 w_lo = s_wtr[warp][0], w_hi = s_wtr[warp][3];
        bool warp_on = (w_lo < w_hi) && (next_k0 > w_lo) && (k0 < w_hi);
        float sc[FP8_NT][4] = {};
        if (warp_on) {
            u32 krow0 = (lane >> 4u) * 8u + (lane & 7u);
            u32 kcol_l = (lane & 8u) << 1u;
            fp8_qk_kstep<0u>(sc, q_reg[0], sm.kv.k, sm.kv.ksc, q_sc0, q_sc1, krow0, kcol_l, g);
            fp8_qk_kstep<1u>(sc, q_reg[1], sm.kv.k, sm.kv.ksc, q_sc0, q_sc1, krow0, kcol_l, g);
            fp8_qk_kstep<2u>(sc, q_reg[2], sm.kv.k, sm.kv.ksc, q_sc0, q_sc1, krow0, kcol_l, g);
            fp8_qk_kstep<3u>(sc, q_reg[3], sm.kv.k, sm.kv.ksc, q_sc0, q_sc1, krow0, kcol_l, g);
            fp8_qk_kstep<4u>(sc, q_reg[4], sm.kv.k, sm.kv.ksc, q_sc0, q_sc1, krow0, kcol_l, g);
            fp8_qk_kstep<5u>(sc, q_reg[5], sm.kv.k, sm.kv.ksc, q_sc0, q_sc1, krow0, kcol_l, g);
            u32 qa[4];
            {
                uint4 qv = *reinterpret_cast<const uint4*>(s_q[warp][0][lane]);
                qa[0] = qv.x; qa[1] = qv.y; qa[2] = qv.z; qa[3] = qv.w;
                fp8_qk_kstep<6u>(sc, qa, sm.kv.k, sm.kv.ksc, q_sc0, q_sc1, krow0, kcol_l, g);
            }
            {
                uint4 qv = *reinterpret_cast<const uint4*>(s_q[warp][1][lane]);
                qa[0] = qv.x; qa[1] = qv.y; qa[2] = qv.z; qa[3] = qv.w;
                fp8_qk_kstep<7u>(sc, qa, sm.kv.k, sm.kv.ksc, q_sc0, q_sc1, krow0, kcol_l, g);
            }
        }

        // Overlap BOTH V(cur) and K(next) async transfers with Softmax!
        prim::block_sync();
        if (has_next) {
            fp8_cp_k(sm.kv.k, sm.kv.ksc, k_head + u64(next_k0) * u64(FP8_D), ksc_head + next_k0, tid);
            fp8_cp_commit();
        }

        u32 pa00 = 0u, pa01 = 0u, pa02 = 0u, pa03 = 0u;
        u32 pa10 = 0u, pa11 = 0u, pa12 = 0u, pa13 = 0u;
        if (warp_on) {
            bool all_in = (k0 >= s_wtr[warp][1]) && (next_k0 <= s_wtr[warp][2]);
            u32 wf0 = s_from[ql0], wt0 = s_to[ql0], wf1 = s_from[ql1], wt1 = s_to[ql1];
            float rmax0 = FP8_NEG_INF, rmax1 = FP8_NEG_INF;
#pragma unroll
            for (u32 nt = 0u; nt < FP8_NT; nt++) {
                if (!all_in) {
                    u32 kp0 = k0 + nt * 8u + c_pair;
                    u32 kp1 = kp0 + 1u;
                    if (kp0 < wf0 || kp0 >= wt0) sc[nt][0] = FP8_NEG_INF;
                    if (kp1 < wf0 || kp1 >= wt0) sc[nt][1] = FP8_NEG_INF;
                    if (kp0 < wf1 || kp0 >= wt1) sc[nt][2] = FP8_NEG_INF;
                    if (kp1 < wf1 || kp1 >= wt1) sc[nt][3] = FP8_NEG_INF;
                }
                rmax0 = fmaxf(rmax0, fmaxf(sc[nt][0], sc[nt][1]));
                rmax1 = fmaxf(rmax1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            rmax0 = fp8_row_max4(rmax0);
            rmax1 = fp8_row_max4(rmax1);
            float nm0 = fmaxf(m_max0, rmax0);
            float nm1 = fmaxf(m_max1, rmax1);
            float ms0 = (nm0 > FP8_CUT) ? nm0 : 0.0f;
            float ms1 = (nm1 > FP8_CUT) ? nm1 : 0.0f;

            float a0 = (m_max0 > FP8_CUT) ? fp8_exp2(m_max0 - ms0) : 0.0f;
            float a1 = (m_max1 > FP8_CUT) ? fp8_exp2(m_max1 - ms1) : 0.0f;
            if (__any_sync(0xffffffffu, a0 != 1.0f)) {
#pragma unroll
                for (u32 dt = 0u; dt < FP8_DT; dt++) {
                    o_acc[dt][0] *= a0;
                    o_acc[dt][1] *= a0;
                }
            }
            if (__any_sync(0xffffffffu, a1 != 1.0f)) {
#pragma unroll
                for (u32 dt = 0u; dt < FP8_DT; dt++) {
                    o_acc[dt][2] *= a1;
                    o_acc[dt][3] *= a1;
                }
            }

            float rs0 = 0.0f, rs1 = 0.0f;
            auto pack_nt = [&](u32 nt, u32& lo0, u32& lo1, bool hi_half) {
                float p0 = fp8_exp2(sc[nt][0] - ms0);
                float p1 = fp8_exp2(sc[nt][1] - ms0);
                float p2 = fp8_exp2(sc[nt][2] - ms1);
                float p3 = fp8_exp2(sc[nt][3] - ms1);
                u32 e0 = fp8_e4m3x2(p0 * 256.0f, p1 * 256.0f);
                u32 e1 = fp8_e4m3x2(p2 * 256.0f, p3 * 256.0f);
                rs0 += fp8_e4m3x2_sum(e0);
                rs1 += fp8_e4m3x2_sum(e1);
                if (!hi_half) { lo0 = e0; lo1 = e1; }
                else { lo0 |= e0 << 16u; lo1 |= e1 << 16u; }
            };
            pack_nt(0u, pa00, pa01, false);
            pack_nt(1u, pa00, pa01, true);
            pack_nt(2u, pa02, pa03, false);
            pack_nt(3u, pa02, pa03, true);
            pack_nt(4u, pa10, pa11, false);
            pack_nt(5u, pa10, pa11, true);
            pack_nt(6u, pa12, pa13, false);
            pack_nt(7u, pa12, pa13, true);
            // Row sums match the P codes, at the P scale.
            l_sum0 = fmaf(l_sum0, a0, fp8_row_sum4(rs0) * (1.0f / 256.0f));
            l_sum1 = fmaf(l_sum1, a1, fp8_row_sum4(rs1) * (1.0f / 256.0f));
            m_max0 = nm0;
            m_max1 = nm1;
        }

        if (has_next) fp8_cp_wait1();
        else fp8_cp_wait0();
        prim::block_sync();

        if (warp_on) {
            u32 dr_l = (lane >> 4u) * 8u + (lane & 7u);
            u32 vc_l = (lane & 8u) << 1u;
            u32 p0[4] = {pa00, pa01, pa02, pa03};
            u32 p1[4] = {pa10, pa11, pa12, pa13};
            fp8_pv_kstep<0u>(o_acc, p0, sm.kv.v, sm.kv.vsc, dr_l, vc_l, g);
            fp8_pv_kstep<1u>(o_acc, p1, sm.kv.v, sm.kv.vsc, dr_l, vc_l, g);
        }
    }

    u32 e_hq = s_meta[0], e_q0 = s_meta[1];
    u32 qr0 = e_q0 + ql0, qr1 = e_q0 + ql1;
#ifdef FA2_FP8_OUT_XPRE
    prim::block_sync();
    bool ok0 = qr0 < m;
    bool ok1 = qr1 < m;
    float s0 = (ok0 && l_sum0 > 0.0f) ? fp8_rcp(l_sum0) : 0.0f;
    float s1 = (ok1 && l_sum1 > 0.0f) ? fp8_rcp(l_sum1) : 0.0f;
    u32 sc0_lo = 0u, sc0_hi = 0u, sc1_lo = 0u, sc1_hi = 0u;
#pragma unroll
    for (u32 b = 0u; b < 8u; b++) {
        u32 dt0 = b << 2u;
        float v0[8], v1[8];
        float mx0 = 0.0f, mx1 = 0.0f;
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            float a0 = ok0 ? (o_acc[dt0 + k][0] * s0) : 0.0f;
            float a1 = ok0 ? (o_acc[dt0 + k][1] * s0) : 0.0f;
            float b0 = ok1 ? (o_acc[dt0 + k][2] * s1) : 0.0f;
            float b1 = ok1 ? (o_acc[dt0 + k][3] * s1) : 0.0f;
            v0[k * 2u] = a0; v0[k * 2u + 1u] = a1;
            v1[k * 2u] = b0; v1[k * 2u + 1u] = b1;
            mx0 = fmaxf(mx0, fmaxf(fabsf(a0), fabsf(a1)));
            mx1 = fmaxf(mx1, fmaxf(fabsf(b0), fabsf(b1)));
        }
        mx0 = fp8_row_max4(mx0);
        mx1 = fp8_row_max4(mx1);
        float inv0 = 1.0f, inv1 = 1.0f;
        u32 e0 = ok0 ? mma::mx_scale(mx0, inv0) : 127u;
        u32 e1 = ok1 ? mma::mx_scale(mx1, inv1) : 127u;
        if (!ok0) inv0 = 0.0f;
        if (!ok1) inv1 = 0.0f;
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            u32 col = (b << 5u) + (k << 3u) + c_pair;
            *reinterpret_cast<u16*>(&sm.epi.q[ql0][col]) =
                u16(fp8_e4m3x2(v0[k * 2u] * inv0, v0[k * 2u + 1u] * inv0));
            *reinterpret_cast<u16*>(&sm.epi.q[ql1][col]) =
                u16(fp8_e4m3x2(v1[k * 2u] * inv1, v1[k * 2u + 1u] * inv1));
        }
        if (b < 4u) {
            sc0_lo |= (e0 & 0xFFu) << (b << 3u);
            sc1_lo |= (e1 & 0xFFu) << (b << 3u);
        } else {
            sc0_hi |= (e0 & 0xFFu) << ((b - 4u) << 3u);
            sc1_hi |= (e1 & 0xFFu) << ((b - 4u) << 3u);
        }
    }
    if (l == 0u) {
        sm.epi.sc[ql0][0] = sc0_lo;
        sm.epi.sc[ql0][1] = sc0_hi;
        sm.epi.sc[ql1][0] = sc1_lo;
        sm.epi.sc[ql1][1] = sc1_hi;
    }
    prim::block_sync();

    u32 by = e_q0 >> 7u;
    u32 r_half = e_q0 & 64u;
    u32 ns = heads << 2u;
    u32 np = heads << 1u;
    u32 rl = tid >> 2u;
    u32 sub4 = tid & 3u;
    u32* xq_base = reinterpret_cast<u32*>(out);
#pragma unroll
    for (u32 s_loc = 0u; s_loc < 4u; s_loc++) {
        u32* dst_tile = xq_base + (u64(by) * u64(ns) + u64((e_hq << 2u) + s_loc)) * 2048ull;
        u32 c_base = (s_loc << 6u) + (sub4 << 4u);
        u32 r0 = r_half + rl;
        u32 r1 = r_half + rl + 32u;
        *reinterpret_cast<uint4*>(&dst_tile[(r0 << 4u) + fp8_tma_swiz16(r0, sub4)]) =
            *reinterpret_cast<const uint4*>(&sm.epi.q[rl][c_base]);
        *reinterpret_cast<uint4*>(&dst_tile[(r1 << 4u) + fp8_tma_swiz16(r1, sub4)]) =
            *reinterpret_cast<const uint4*>(&sm.epi.q[rl + 32u][c_base]);
    }
    if (tid < 64u) {
        u32 m_pad_128 = ((m + 127u) >> 7u) << 7u;
        u32* xs_base = reinterpret_cast<u32*>(
            reinterpret_cast<u8*>(out) + u64(m_pad_128) * u64(heads) * 256ull);
        xs_base[(u64(by) * u64(np) + u64(e_hq << 1u)) * 128ull + u64(r_half + tid)] = sm.epi.sc[tid][0];
        xs_base[(u64(by) * u64(np) + u64((e_hq << 1u) + 1u)) * 128ull + u64(r_half + tid)] = sm.epi.sc[tid][1];
    }
#else
    float s0 = (l_sum0 > 0.0f) ? fp8_rcp(l_sum0) : 0.0f;
    float s1 = (l_sum1 > 0.0f) ? fp8_rcp(l_sum1) : 0.0f;
    Fa2Fp8Out* op0 = (qr0 < m) ? (out + (u64(qr0) * u64(heads) + u64(e_hq)) * u64(FP8_D)) : nullptr;
    Fa2Fp8Out* op1 = (qr1 < m) ? (out + (u64(qr1) * u64(heads) + u64(e_hq)) * u64(FP8_D)) : nullptr;
#pragma unroll
    for (u32 dt = 0u; dt < FP8_DT; dt++) {
        u32 dc = dt * 8u + c_pair;
        if (op0 != nullptr) {
            fp8_st2(op0 + dc, o_acc[dt][0] * s0, o_acc[dt][1] * s0);
        }
        if (op1 != nullptr) {
            fp8_st2(op1 + dc, o_acc[dt][2] * s1, o_acc[dt][3] * s1);
        }
    }
#endif
#else
    (void)q; (void)packed_kv; (void)bounds; (void)out; (void)scale;
    (void)m; (void)heads; (void)kv_heads; (void)causal; (void)q_stride; (void)q_off;
#endif
}

#endif  // defined(TESSERA_CUDA)
