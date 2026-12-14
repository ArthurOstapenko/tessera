// Fused Blackwell QKV norm, MRoPE, and MXFP8 prep (head_dim=256).

#include <tessera/1/core>
#include <tessera/1/mma>
#include "fp8_kv.cuh"
#include "qk_rope.cuh"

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
        float inv_f[128];
        u8 axis[128];
    } r;
    u32 v2[QP_BK][128];
};

TESSERA_FN float qp_row_max8(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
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
    d32[lane] = fp8_pack4(oa.x * inv_a, oa.y * inv_a, oa.z * inv_a, oa.w * inv_a);
    d32[32u + lane] = fp8_pack4(ob.x * inv_b, ob.y * inv_b, ob.z * inv_b, ob.w * inv_b);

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

#define QP_MIN_BLK 3
extern "C" __global__ __launch_bounds__(QP_THREADS, QP_MIN_BLK) void fa2_qkv_mrope_fp8_prep(
    QK_PREP_PARAMS(void)) {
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

    // MRoPE inverse frequencies once per CTA.
    u32 axis = 0u;
    sm.r.inv_f[tid] = qk_rope_freq(QK_ROPE(wq, wk, coords), tid, QP_D, interleaved, axis);
    sm.r.axis[tid] = u8(axis);
    prim::block_sync();

    u32 group = heads / kv_heads;
    bool do_kv = (hq % group) == 0u;
    u32 hkv = hq / group;

    Fp8KvTile dst = fp8_kv_tile(out, m, kv_heads, hkv, tile);
    u32 k0 = dst.k0;
    u64 q_plane = u64(heads) * u64(dst.m_pad) * u64(QP_D);
    u8* q_dst = out + dst.kv_bytes + (u64(hq) * u64(dst.m_pad) + u64(k0)) * u64(QP_D);
    uint2* qsc_dst = reinterpret_cast<uint2*>(out + dst.kv_bytes + q_plane)
                     + u64(hq) * u64(dst.m_pad) + u64(k0);

    float4 wqa = qp_ld4(wq, u64(lane), wq_bf16, false);
    float4 wqb = qp_ld4(wq, 32ull + u64(lane), wq_bf16, false);
    float4 wka = make_float4(0.0f, 0.0f, 0.0f, 0.0f), wkb = wka;
    if (do_kv) {
        wka = qp_ld4(wk, u64(lane), wk_bf16, false);
        wkb = qp_ld4(wk, 32ull + u64(lane), wk_bf16, false);
    }
    float inf[4];
    u32 ax_pack = 0u;
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        u32 p = (lane << 2u) + j;
        inf[j] = sm.r.inv_f[p];
        ax_pack |= u32(sm.r.axis[p]) << (j << 2u);
    }

    u32 src_stride4 = stride >> 2u;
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
                u32* k32 = reinterpret_cast<u32*>(dst.k + u64(r) * u64(QP_D));
                k32[lane] = 0u;
                k32[32u + lane] = 0u;
                if (lane == 0u) dst.ksc[r] = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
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
            float pos = float((ax == 0u) ? p0 : ((ax == 1u) ? p1 : p2));
            qk_rope_sincos(pos * inf[j], &sn[j], &cs[j]);
        }
        u64 row4 = u64(kr) * u64(src_stride4);
        qp_norm_rot_quant(
            qkv, row4 + u64(q_off4), wqa, wqb, cs, sn, eps_q, q_scale, x_bf16,
            q_dst + u64(r) * u64(QP_D), &qsc_dst[r], lane);
        if (do_kv) {
            qp_norm_rot_quant(
                qkv, row4 + u64(k_off4), wka, wkb, cs, sn, eps_k, 1.0f, x_bf16,
                dst.k + u64(r) * u64(QP_D), &dst.ksc[r], lane);
        }
    }

    if (!do_kv) return;
    prim::block_sync();

    // Part B: transpose and quantize V in SMEM.
    u32 src_stride8 = stride >> 3u;
    u32 v_off8 = ((v_off + hkv * QP_D) >> 3u) + lane;
#pragma unroll 2
    for (u32 step = 0u; step < (QP_BK / QP_WARPS); step++) {
        u32 r = warp + step * QP_WARPS;
        u32 kr = k0 + r;
        uint4 h = (kr < m)
            ? qp_ld8_bf16(qkv, u64(kr) * u64(src_stride8) + u64(v_off8), x_bf16)
            : make_uint4(0u, 0u, 0u, 0u);
        fp8_stage_v(sm.v2, r, h, lane);
    }
    prim::block_sync();
    fp8_pack_v(sm.v2, dst, warp, lane);
#else
    (void)qkv; (void)out; (void)scale; (void)m; (void)heads; (void)kv_heads; (void)stride;
    (void)q_off; (void)k_off; (void)v_off; (void)QK_ROPE(wq, wk, coords);
    __trap();
#endif
}

#endif  // defined(TESSERA_CUDA)
