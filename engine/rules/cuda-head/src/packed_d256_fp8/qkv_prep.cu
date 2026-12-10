// Fused Blackwell QKV norm, MRoPE, and MXFP8 prep (head_dim=256).

#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)
using namespace tessera;

namespace {

constexpr u32 QP_WARPS = 4u;
constexpr u32 QP_THREADS = QP_WARPS * 32u;
constexpr u32 QP_BK = 64u;
constexpr u32 QP_D = 256u;
constexpr float QP_LOG2E = 1.4426950408889634f;

constexpr u32 QP_X_BF16 = 1u << 0u;
constexpr u32 QP_WQ_BF16 = 1u << 1u;
constexpr u32 QP_WK_BF16 = 1u << 2u;
constexpr u32 QP_INTERLEAVED = 1u << 3u;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define QP_ACTIVE 1
#else
#define QP_ACTIVE 0
#endif

#if QP_ACTIVE

union alignas(16) QpSmem {
    struct {
        double inv_f[128];
        u8 axis[128];
    } r;
    u32 v2[QP_BK][128];
};

TESSERA_FN u32 qp_e4m3x2(float lo, float hi) {
    u16 out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
}

TESSERA_FN u32 qp_pack4(float a, float b, float c, float d) {
    return qp_e4m3x2(a, b) | (qp_e4m3x2(c, d) << 16u);
}

TESSERA_FN float qp_row_max8(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
}

TESSERA_FN float qp_warp_max(float v) {
#pragma unroll
    for (u32 sh = 16u; sh > 0u; sh >>= 1u) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, sh));
    }
    return v;
}

TESSERA_FN u32 qp_pack_warp_bytes(float v, float inv, u32 lane) {
    u32 b = qp_e4m3x2(v * inv, 0.0f) & 0xFFu;
    b |= (__shfl_down_sync(0xFFFFFFFFu, b, 1) & 0xFFu) << 8u;
    b |= (__shfl_down_sync(0xFFFFFFFFu, b, 8) & 0xFFFFu) << 16u;
    u32 wi = lane & 7u;
    u32 src = ((wi >> 2u) << 4u) | ((wi & 3u) << 1u);
    return __shfl_sync(0xFFFFFFFFu, b, src);
}

TESSERA_FN float4 qp_ld4(const void* p, u64 idx4, bool bf16, bool stream) {
    if (bf16) {
        const uint2* up = static_cast<const uint2*>(p) + idx4;
        uint2 h = stream ? __ldcs(up) : *up;
        return make_float4(
            __uint_as_float(h.x << 16u),
            __uint_as_float(h.x & 0xFFFF0000u),
            __uint_as_float(h.y << 16u),
            __uint_as_float(h.y & 0xFFFF0000u));
    }
    const float4* fp = static_cast<const float4*>(p) + idx4;
    return stream ? __ldcs(fp) : *fp;
}

TESSERA_FN uint4 qp_ld8_bf16(const void* p, u64 idx8, bool bf16) {
    if (bf16) {
        return __ldcs(static_cast<const uint4*>(p) + idx8);
    }
    const float4* fp = static_cast<const float4*>(p) + (idx8 << 1u);
    float4 lo = __ldcs(fp);
    float4 hi = __ldcs(fp + 1u);
    return make_uint4(
        mma::f32x2_to_bf16x2(lo.x, lo.y),
        mma::f32x2_to_bf16x2(lo.z, lo.w),
        mma::f32x2_to_bf16x2(hi.x, hi.y),
        mma::f32x2_to_bf16x2(hi.z, hi.w));
}

TESSERA_FN double qp_inv_freq(u32 sec_pair, u32 denom, float theta) {
    u64 tbits = static_cast<u64>(__double_as_longlong(double(theta)));
    int texp = int((tbits >> 52u) & 0x7FFu) - 1023;
    double tm = __longlong_as_double(
        static_cast<long long>((tbits & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull));
    double tu = (tm - 1.0) / (tm + 1.0);
    double tu2 = tu * tu;
    double ln_m = 2.0 * tu
        * (1.0 + tu2 * (1.0 / 3.0 + tu2 * (1.0 / 5.0 + tu2 * (1.0 / 7.0
            + tu2 * (1.0 / 9.0 + tu2 / 11.0)))));
    double lg_theta = double(texp) + ln_m * 1.4426950408889634074;
    double earg = -lg_theta * (double(2u * sec_pair) / double(denom));
    double ek_f = floor(earg);
    int ek = int(ek_f);
    double ez = (earg - ek_f) * 0.69314718055994530942;
    double em = 1.0 + ez * (1.0 + ez * (0.5 + ez * (1.0 / 6.0 + ez * (1.0 / 24.0
        + ez * (1.0 / 120.0 + ez * (1.0 / 720.0 + ez * (1.0 / 5040.0 + ez / 40320.0)))))));
    double epow = __longlong_as_double(static_cast<long long>(ek + 1023) << 52);
    return em * epow;
}

TESSERA_FN void qp_norm_rot_quant(
    const void* src,
    u64 row_off4,
    float4 wa,
    float4 wb,
    const float cs[4],
    const float sn[4],
    float eps,
    float pre_scale,
    bool x_bf16,
    u8* dst_row,
    uint2* sc_dst,
    u32 lane) {
    float4 a = qp_ld4(src, row_off4 + u64(lane), x_bf16, true);
    float4 b = qp_ld4(src, row_off4 + 32ull + u64(lane), x_bf16, true);
    float ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, a.w * a.w)));
    ss = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ss))));
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
    a.x *= inv * wa.x; a.y *= inv * wa.y; a.z *= inv * wa.z; a.w *= inv * wa.w;
    b.x *= inv * wb.x; b.y *= inv * wb.y; b.z *= inv * wb.z; b.w *= inv * wb.w;

    float4 oa = make_float4(
        (a.x * cs[0] - b.x * sn[0]) * pre_scale,
        (a.y * cs[1] - b.y * sn[1]) * pre_scale,
        (a.z * cs[2] - b.z * sn[2]) * pre_scale,
        (a.w * cs[3] - b.w * sn[3]) * pre_scale);
    float4 ob = make_float4(
        (a.x * sn[0] + b.x * cs[0]) * pre_scale,
        (a.y * sn[1] + b.y * cs[1]) * pre_scale,
        (a.z * sn[2] + b.z * cs[2]) * pre_scale,
        (a.w * sn[3] + b.w * cs[3]) * pre_scale);

    float ma = fmaxf(fmaxf(fabsf(oa.x), fabsf(oa.y)), fmaxf(fabsf(oa.z), fabsf(oa.w)));
    float mb = fmaxf(fmaxf(fabsf(ob.x), fabsf(ob.y)), fmaxf(fabsf(ob.z), fabsf(ob.w)));
    ma = qp_row_max8(ma);
    mb = qp_row_max8(mb);
    float inv_a = 1.0f, inv_b = 1.0f;
    u32 sa = mma::mx_scale(ma, inv_a);
    u32 sb = mma::mx_scale(mb, inv_b);

    u32* d32 = reinterpret_cast<u32*>(dst_row);
    d32[lane] = qp_pack4(oa.x * inv_a, oa.y * inv_a, oa.z * inv_a, oa.w * inv_a);
    d32[32u + lane] = qp_pack4(ob.x * inv_b, ob.y * inv_b, ob.z * inv_b, ob.w * inv_b);

    u32 a0 = __shfl_sync(0xFFFFFFFFu, sa, 0);
    u32 a1 = __shfl_sync(0xFFFFFFFFu, sa, 8);
    u32 a2 = __shfl_sync(0xFFFFFFFFu, sa, 16);
    u32 a3 = __shfl_sync(0xFFFFFFFFu, sa, 24);
    u32 b0 = __shfl_sync(0xFFFFFFFFu, sb, 0);
    u32 b1 = __shfl_sync(0xFFFFFFFFu, sb, 8);
    u32 b2 = __shfl_sync(0xFFFFFFFFu, sb, 16);
    u32 b3 = __shfl_sync(0xFFFFFFFFu, sb, 24);
    if (lane == 0u) {
        *sc_dst = make_uint2(
            a0 | (a1 << 8u) | (a2 << 16u) | (a3 << 24u),
            b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
    }
}

#endif  // QP_ACTIVE

}  // namespace

extern "C" __global__ __launch_bounds__(QP_THREADS, 3) void fa2_qkv_mrope_fp8_prep(
    const void* __restrict__ qkv,
    const void* __restrict__ w_q,
    const void* __restrict__ w_k,
    const u32* __restrict__ coords,
    u8* __restrict__ out,
    float scale,
    u32 m,
    u32 heads,
    u32 kv_heads,
    u32 src_stride,
    u32 q_off,
    u32 k_off,
    u32 v_off,
    u32 axes,
    u32 s0,
    u32 s1,
    u32 s2,
    float theta,
    float eps_q,
    float eps_k,
    u32 flags) {
#if QP_ACTIVE
    TESSERA_PDL();
    __shared__ QpSmem sm;

    u32 tile = blockIdx.x;
    u32 hq = blockIdx.y;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;

    bool x_bf16 = (flags & QP_X_BF16) != 0u;
    bool wq_bf16 = (flags & QP_WQ_BF16) != 0u;
    bool wk_bf16 = (flags & QP_WK_BF16) != 0u;
    bool interleaved = (flags & QP_INTERLEAVED) != 0u;

    // Precompute MRoPE inverse frequencies once per CTA.
    {
        u32 pair = tid;
        u32 axis = 0u;
        u32 sec_pair = pair;
        u32 denom = QP_D;
        if (interleaved) {
            u32 rem = pair % 3u;
            if (rem == 1u && pair < s1 * 3u) axis = 1u;
            else if (rem == 2u && pair < s2 * 3u) axis = 2u;
        } else {
            if (pair < s0) {
                axis = 0u; sec_pair = pair; denom = 2u * s0;
            } else if (pair < s0 + s1) {
                axis = 1u; sec_pair = pair - s0; denom = 2u * s1;
            } else {
                axis = 2u; sec_pair = pair - s0 - s1; denom = 2u * s2;
            }
        }
        sm.r.inv_f[pair] = qp_inv_freq(sec_pair, denom, theta);
        sm.r.axis[pair] = u8(axis);
    }
    prim::block_sync();

    u32 group = heads / kv_heads;
    bool do_kv = (hq % group) == 0u;
    u32 hkv = hq / group;

    u32 n_tiles = (m + QP_BK - 1u) >> 6u;
    u32 m_pad = n_tiles << 6u;
    u32 k0 = tile << 6u;
    u64 kv_plane = u64(kv_heads) * u64(m_pad) * u64(QP_D);
    u64 ksc_bytes = u64(kv_heads) * u64(m_pad) * 8ull;
    u64 vsc_bytes = u64(kv_heads) * u64(n_tiles) * 512ull;
    u64 q_base = 2ull * kv_plane + ksc_bytes + vsc_bytes;
    u64 q_plane = u64(heads) * u64(m_pad) * u64(QP_D);

    u8* k_dst = out + (u64(hkv) * u64(m_pad) + u64(k0)) * u64(QP_D);
    u8* v_dst = out + kv_plane + (u64(hkv) * u64(n_tiles) + u64(tile)) * 16384ull;
    uint2* ksc_dst =
        reinterpret_cast<uint2*>(out + 2ull * kv_plane) + u64(hkv) * u64(m_pad) + u64(k0);
    u32* vsc_dst = reinterpret_cast<u32*>(out + 2ull * kv_plane + ksc_bytes)
                   + (u64(hkv) * u64(n_tiles) + u64(tile)) * 128ull;
    u8* q_dst = out + q_base + (u64(hq) * u64(m_pad) + u64(k0)) * u64(QP_D);
    uint2* qsc_dst =
        reinterpret_cast<uint2*>(out + q_base + q_plane) + u64(hq) * u64(m_pad) + u64(k0);

    float4 wqa = qp_ld4(w_q, u64(lane), wq_bf16, false);
    float4 wqb = qp_ld4(w_q, 32ull + u64(lane), wq_bf16, false);
    float4 wka = make_float4(0.0f, 0.0f, 0.0f, 0.0f), wkb = wka;
    if (do_kv) {
        wka = qp_ld4(w_k, u64(lane), wk_bf16, false);
        wkb = qp_ld4(w_k, 32ull + u64(lane), wk_bf16, false);
    }
    double inf[4];
    u32 ax_pack = 0u;
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        u32 p = (lane << 2u) + j;
        inf[j] = sm.r.inv_f[p];
        ax_pack |= u32(sm.r.axis[p]) << (j << 2u);
    }

    u32 src_stride4 = src_stride >> 2u;
    u32 q_off4 = (q_off >> 2u) + hq * 64u;
    u32 k_off4 = (k_off >> 2u) + hkv * 64u;
    float q_scale = scale * QP_LOG2E;

    // Part A: norm, MRoPE, and MXFP8 quantize Q and K.
#pragma unroll 2
    for (u32 step = 0u; step < (QP_BK / QP_WARPS); step++) {
        u32 r = warp + step * QP_WARPS;
        u32 kr = k0 + r;
        if (kr >= m) {
            u32* q32 = reinterpret_cast<u32*>(q_dst + u64(r) * u64(QP_D));
            q32[lane] = 0u;
            q32[32u + lane] = 0u;
            if (lane == 0u) qsc_dst[r] = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
            if (do_kv) {
                u32* k32 = reinterpret_cast<u32*>(k_dst + u64(r) * u64(QP_D));
                k32[lane] = 0u;
                k32[32u + lane] = 0u;
                if (lane == 0u) ksc_dst[r] = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
            }
            continue;
        }
        u64 c_off = u64(kr) * u64(axes);
        u32 p0 = coords[c_off];
        u32 p1 = (axes > 1u) ? coords[c_off + 1ull] : 0u;
        u32 p2 = (axes > 2u) ? coords[c_off + 2ull] : 0u;
        float cs[4], sn[4];
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 ax = (ax_pack >> (j << 2u)) & 3u;
            double pos = double((ax == 0u) ? p0 : ((ax == 1u) ? p1 : p2));
            double angle = pos * inf[j];
            double turns = rint(angle * 0.15915494309189533577);
            float red = float(angle - turns * 6.28318530717958647692);
            __sincosf(red, &sn[j], &cs[j]);
        }
        u64 row4 = u64(kr) * u64(src_stride4);
        qp_norm_rot_quant(
            qkv, row4 + u64(q_off4), wqa, wqb, cs, sn, eps_q, q_scale, x_bf16,
            q_dst + u64(r) * u64(QP_D), &qsc_dst[r], lane);
        if (do_kv) {
            qp_norm_rot_quant(
                qkv, row4 + u64(k_off4), wka, wkb, cs, sn, eps_k, 1.0f, x_bf16,
                k_dst + u64(r) * u64(QP_D), &ksc_dst[r], lane);
        }
    }

    if (!do_kv) return;
    prim::block_sync();

    // Part B: transpose and quantize V in SMEM.
    u32 src_stride8 = src_stride >> 3u;
    u32 v_off8 = ((v_off + hkv * QP_D) >> 3u) + lane;
#pragma unroll 2
    for (u32 step = 0u; step < (QP_BK / QP_WARPS); step++) {
        u32 r = warp + step * QP_WARPS;
        u32 kr = k0 + r;
        uint4 h = (kr < m)
            ? qp_ld8_bf16(qkv, u64(kr) * u64(src_stride8) + u64(v_off8), x_bf16)
            : make_uint4(0u, 0u, 0u, 0u);
        u32 c2 = lane << 2u;
        u32 sw = r & 31u;
        sm.v2[r][c2 ^ sw] = h.x;
        sm.v2[r][(c2 + 1u) ^ sw] = h.y;
        sm.v2[r][(c2 + 2u) ^ sw] = h.z;
        sm.v2[r][(c2 + 3u) ^ sw] = h.w;
    }
    prim::block_sync();

    u32 c2_base = warp * 32u;
#pragma unroll 2
    for (u32 step = 0u; step < 32u; step++) {
        u32 c2 = c2_base + step;
        u32 p0 = sm.v2[lane][c2 ^ lane];
        u32 p1 = sm.v2[lane + 32u][c2 ^ lane];
        float v0_lo = __uint_as_float(p0 << 16u);
        float v0_hi = __uint_as_float(p0 & 0xFFFF0000u);
        float v1_lo = __uint_as_float(p1 << 16u);
        float v1_hi = __uint_as_float(p1 & 0xFFFF0000u);

        float inv0_lo = 1.0f, inv1_lo = 1.0f, inv0_hi = 1.0f, inv1_hi = 1.0f;
        u32 sc0_lo = mma::mx_scale(qp_warp_max(fabsf(v0_lo)), inv0_lo);
        u32 sc1_lo = mma::mx_scale(qp_warp_max(fabsf(v1_lo)), inv1_lo);
        u32 sc0_hi = mma::mx_scale(qp_warp_max(fabsf(v0_hi)), inv0_hi);
        u32 sc1_hi = mma::mx_scale(qp_warp_max(fabsf(v1_hi)), inv1_hi);

        u32 w0_lo = qp_pack_warp_bytes(v0_lo, inv0_lo, lane);
        u32 w1_lo = qp_pack_warp_bytes(v1_lo, inv1_lo, lane);
        u32 w0_hi = qp_pack_warp_bytes(v0_hi, inv0_hi, lane);
        u32 w1_hi = qp_pack_warp_bytes(v1_hi, inv1_hi, lane);

        u32 quad = lane >> 3u;
        u32 out_w = (quad == 0u) ? w0_lo : ((quad == 1u) ? w1_lo : ((quad == 2u) ? w0_hi : w1_hi));
        *reinterpret_cast<u32*>(v_dst + u64(c2) * 128ull + u64(lane << 2u)) = out_w;
        if (lane == 0u) {
            vsc_dst[c2] = sc0_lo | (sc1_lo << 8u) | (sc0_hi << 16u) | (sc1_hi << 24u);
        }
    }
#else
    (void)qkv; (void)w_q; (void)w_k; (void)coords; (void)out; (void)scale;
    (void)m; (void)heads; (void)kv_heads; (void)src_stride; (void)q_off; (void)k_off; (void)v_off;
    (void)axes; (void)s0; (void)s1; (void)s2; (void)theta; (void)eps_q; (void)eps_k; (void)flags;
#endif
}

#endif  // defined(TESSERA_CUDA)
