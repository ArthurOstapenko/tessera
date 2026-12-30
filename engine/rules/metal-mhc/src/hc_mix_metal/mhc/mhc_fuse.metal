// tessera:safe_math
#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

using namespace metal;

struct MhcFuseCfg {
    uint rows;
    uint dim;
    uint ks;
    uint bm;
    uint post_stride;
    uint post_off;
    uint post_sig;
    uint sh_iters;
    uint sh_stride;
    uint sh_off;
    uint pre_stride;
    uint pre_off;
    uint emit_hyper;
    uint phase;
    float post_scale;
    float sh_eps;
    float pre_eps;
    float rms_eps;
    float norm_eps;
};

static inline ushort mhc_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16u) | 0x0040u);
    return ushort((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

static inline ushort2 mhc_pack_bf16_2(float2 v) {
    uint2 u = as_type<uint2>(v);
    bool2 is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    uint2 rounded = (u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u;
    return ushort2(select(rounded, (u >> 16u) | 0x0040u, is_nan));
}

static inline ushort4 mhc_pack_bf16_4(float4 v) {
    uint4 u = as_type<uint4>(v);
    bool4 is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    uint4 rounded = (u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u;
    return ushort4(select(rounded, (u >> 16u) | 0x0040u, is_nan));
}

static inline float mhc_load1(device const uchar *p, ulong off, uint bf16) {
    return bf16 ? as_type<float>(uint(*(device const ushort *)(p + (off << 1u))) << 16u)
                : *(device const float *)(p + (off << 2u));
}

static inline void mhc_store1(device uchar *p, ulong off, float v, uint bf16) {
    if (bf16) *(device ushort *)(p + (off << 1u)) = mhc_f32_to_bf16(v);
    else *(device float *)(p + (off << 2u)) = v;
}

static inline float2 mhc_load2(device const uchar *p, ulong off, uint bf16) {
    if (bf16) {
        ushort2 u = *(device const ushort2 *)((device const ushort *)p + off);
        return as_type<float2>(uint2(u) << 16u);
    }
    return *(device const float2 *)((device const float *)p + off);
}

static inline void mhc_store2(device uchar *p, ulong off, float2 v, uint bf16) {
    if (bf16) *(device ushort2 *)((device ushort *)p + off) = mhc_pack_bf16_2(v);
    else *(device float2 *)((device float *)p + off) = v;
}

static inline void mhc_store2_rt(device uchar *p, ulong off, thread float2 &v, uint bf16) {
    if (bf16) {
        ushort2 pk = mhc_pack_bf16_2(v);
        *(device ushort2 *)((device ushort *)p + off) = pk;
        v = as_type<float2>(uint2(pk) << 16u);
    } else {
        *(device float2 *)((device float *)p + off) = v;
    }
}

static inline float4 mhc_load4(device const uchar *p, ulong off, uint bf16) {
    return bf16 ? as_type<float4>(uint4(*(device const ushort4 *)(p + (off << 1u))) << 16u)
                : *(device const float4 *)(p + (off << 2u));
}

static inline void mhc_store4(device uchar *p, ulong off, float4 v, uint bf16) {
    if (bf16) *(device ushort4 *)(p + (off << 1u)) = mhc_pack_bf16_4(v);
    else *(device float4 *)(p + (off << 2u)) = v;
}

static inline void mhc_store4_rt(device uchar *p, ulong off, thread float4 &v, uint bf16) {
    if (bf16) {
        ushort4 pk = mhc_pack_bf16_4(v);
        *(device ushort4 *)(p + (off << 1u)) = pk;
        v = as_type<float4>(uint4(pk) << 16u);
    } else {
        *(device float4 *)(p + (off << 2u)) = v;
    }
}

static inline void mhc_load8(
    device const uchar *p, ulong off, uint bf16, thread float4 &v0, thread float4 &v1
) {
    if (bf16) {
        ulong2 raw = *(device const ulong2 *)((device const ushort *)p + off);
        v0 = as_type<float4>(uint4(as_type<ushort4>(raw.x)) << 16u);
        v1 = as_type<float4>(uint4(as_type<ushort4>(raw.y)) << 16u);
    } else {
        device const float *fp = (device const float *)p + off;
        v0 = *(device const float4 *)fp;
        v1 = *(device const float4 *)(fp + 4u);
    }
}

static inline void mhc_store8(device uchar *p, ulong off, float4 v0, float4 v1, uint bf16) {
    if (bf16) {
        ushort4 p0 = mhc_pack_bf16_4(v0), p1 = mhc_pack_bf16_4(v1);
        *(device ulong2 *)((device ushort *)p + off) = ulong2(as_type<ulong>(p0), as_type<ulong>(p1));
    } else {
        device float *fp = (device float *)p + off;
        *(device float4 *)fp = v0;
        *(device float4 *)(fp + 4u) = v1;
    }
}

static inline void mhc_store8_rt(
    device uchar *p, ulong off, thread float4 &v0, thread float4 &v1, uint bf16
) {
    if (bf16) {
        ushort4 p0 = mhc_pack_bf16_4(v0), p1 = mhc_pack_bf16_4(v1);
        *(device ulong2 *)((device ushort *)p + off) = ulong2(as_type<ulong>(p0), as_type<ulong>(p1));
        v0 = as_type<float4>(uint4(p0) << 16u);
        v1 = as_type<float4>(uint4(p1) << 16u);
    } else {
        device float *fp = (device float *)p + off;
        *(device float4 *)fp = v0;
        *(device float4 *)(fp + 4u) = v1;
    }
}

static inline float mhc_sinkhorn_16(float v, uint iters, float eps) {
    float mx = max(v, simd_shuffle_xor(v, 1u));
    mx = max(mx, simd_shuffle_xor(mx, 2u));
    float e = exp(v - mx);
    float s = e + simd_shuffle_xor(e, 1u);
    s += simd_shuffle_xor(s, 2u);
    v = (e / s) + eps;
    float cs = v + simd_shuffle_xor(v, 4u);
    cs += simd_shuffle_xor(cs, 8u);
    v /= (cs + eps);
    for (uint it = 1u; it < iters; it++) {
        float rs = v + simd_shuffle_xor(v, 1u);
        rs += simd_shuffle_xor(rs, 2u);
        v /= (rs + eps);
        float cs2 = v + simd_shuffle_xor(v, 4u);
        cs2 += simd_shuffle_xor(cs2, 8u);
        v /= (cs2 + eps);
    }
    return v;
}

static inline float mhc_group_sum(float v, threadgroup float *ws, uint sg, uint lane, uint nsg) {
    float ss = simd_sum(v);
    if (nsg == 1u) return ss;
    if (lane == 0u) ws[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum((lane < nsg) ? ws[lane] : 0.0f);
}

static inline void mhc_pre_step8(
    device const uchar *hyper, ulong hb0, uint dim, uint hb,
    float p0, float p1, float p2, float p3, thread float4 &v0, thread float4 &v1
) {
    float4 a0, a1, b0, b1, c0, c1, e0, e1;
    mhc_load8(hyper, hb0, hb, a0, a1);
    mhc_load8(hyper, hb0 + dim, hb, b0, b1);
    mhc_load8(hyper, hb0 + 2ul * dim, hb, c0, c1);
    mhc_load8(hyper, hb0 + 3ul * dim, hb, e0, e1);
    v0 = fma(p0, a0, fma(p1, b0, fma(p2, c0, p3 * e0)));
    v1 = fma(p0, a1, fma(p1, b1, fma(p2, c1, p3 * e1)));
}

static inline float4 mhc_pre_step4(
    device const uchar *hyper, ulong hb0, uint dim, uint hb, float p0, float p1, float p2, float p3
) {
    return fma(p0, mhc_load4(hyper, hb0, hb),
        fma(p1, mhc_load4(hyper, hb0 + dim, hb),
        fma(p2, mhc_load4(hyper, hb0 + 2ul * dim, hb),
            p3 * mhc_load4(hyper, hb0 + 3ul * dim, hb))));
}

static inline void mhc_post_step8(
    device const uchar *hyper, device const uchar *y, device uchar *out_hyper,
    ulong hb0, ulong y_off, uint dim, uint hb, uint yb, uint oh_bf, uint emit_hyper,
    threadgroup const float *sc, threadgroup const float *sp, threadgroup const float *sq,
    bool do_pre, thread float4 &vp0, thread float4 &vp1
) {
    float4 y0, y1, h0a, h0b, h1a, h1b, h2a, h2b, h3a, h3b;
    mhc_load8(y, y_off, yb, y0, y1);
    mhc_load8(hyper, hb0, hb, h0a, h0b);
    mhc_load8(hyper, hb0 + dim, hb, h1a, h1b);
    mhc_load8(hyper, hb0 + 2ul * dim, hb, h2a, h2b);
    mhc_load8(hyper, hb0 + 3ul * dim, hb, h3a, h3b);
    vp0 = float4(0.0f);
    vp1 = float4(0.0f);
    #pragma unroll
    for (uint s = 0u; s < 4u; s++) {
        float pi = sp[s];
        float c0 = sc[s * 4u], c1 = sc[s * 4u + 1u], c2 = sc[s * 4u + 2u], c3 = sc[s * 4u + 3u];
        float4 o0 = fma(pi, y0, fma(c0, h0a, fma(c1, h1a, fma(c2, h2a, c3 * h3a))));
        float4 o1 = fma(pi, y1, fma(c0, h0b, fma(c1, h1b, fma(c2, h2b, c3 * h3b))));
        if (emit_hyper != 0u) {
            if (do_pre) mhc_store8_rt(out_hyper, hb0 + ulong(s) * dim, o0, o1, oh_bf);
            else mhc_store8(out_hyper, hb0 + ulong(s) * dim, o0, o1, oh_bf);
        }
        if (do_pre) {
            float qi = sq[s];
            vp0 = fma(qi, o0, vp0);
            vp1 = fma(qi, o1, vp1);
        }
    }
}

static inline void mhc_load_row_gates(
    device const uchar *post, device const uchar *comb, device const uchar *pre,
    uint row, uint tid, uint pb, uint cb, uint qb,
    uint ps, uint po, float psc, uint psig,
    uint sh_iters, float sh_eps, uint sh_stride, uint sh_off,
    bool has_pre, uint prs, uint pro, float pre_eps,
    threadgroup float *sc, threadgroup float *sp, threadgroup float *sq
) {
    if (tid < 32u) {
        if (sh_iters > 0u) {
            float v = (tid < 16u) ? mhc_load1(comb, ulong(row) * ulong(sh_stride) + ulong(sh_off) + tid, cb) : 0.0f;
            v = mhc_sinkhorn_16(v, sh_iters, sh_eps);
            if (tid < 16u) sc[(tid & 3u) * 4u + (tid >> 2u)] = v;
        } else if (tid < 16u) {
            sc[tid] = mhc_load1(comb, ulong(row) * 16ul + tid, cb);
        }
        if (tid >= 16u && tid < 20u) {
            uint pi = tid - 16u;
            float pv = mhc_load1(post, ulong(row) * ulong(ps) + ulong(po) + pi, pb);
            sp[pi] = (psig != 0u) ? ((1.0f / (1.0f + exp(-pv))) * psc) : pv;
        }
        if (has_pre && tid >= 20u && tid < 24u) {
            uint qi = tid - 20u;
            float qv = mhc_load1(pre, ulong(row) * ulong(prs) + ulong(pro) + qi, qb);
            sq[qi] = 1.0f / (1.0f + exp(-qv)) + pre_eps;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint SLOTS>
static inline void mhc_pre_norm_v8(
    device const uchar *hyper, device const uchar *weight, device uchar *out,
    ulong hb, ulong ob, uint dim, uint d8, float p0, float p1, float p2, float p3,
    float norm_eps, uint h_bf, uint w_bf, uint o_bf,
    uint tid, uint tpg, uint sg, uint lane, uint nsg, threadgroup float *ws
) {
    float4 vl[SLOTS], vh[SLOTS];
    float acc = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < SLOTS; s++) {
        uint j = tid + s * tpg;
        if (j < d8) {
            mhc_pre_step8(hyper, hb + (ulong(j) << 3u), dim, h_bf, p0, p1, p2, p3, vl[s], vh[s]);
            acc += dot(vl[s], vl[s]) + dot(vh[s], vh[s]);
        }
    }
    float inv = rsqrt(mhc_group_sum(acc, ws, sg, lane, nsg) / float(dim) + norm_eps);
    #pragma unroll
    for (uint s = 0u; s < SLOTS; s++) {
        uint j = tid + s * tpg;
        if (j < d8) {
            ulong off = ulong(j) << 3u;
            float4 g0, g1;
            mhc_load8(weight, off, w_bf, g0, g1);
            mhc_store8(out, ob + off, vl[s] * inv * g0, vh[s] * inv * g1, o_bf);
        }
    }
}

// Fused pre-mix and RMS norm, one threadgroup per row.
kernel void metal_mhc_pre_norm(
    device const uchar *hyper [[buffer(0)]], device const uchar *src [[buffer(1)]],
    device const uchar *weight [[buffer(2)]], device uchar *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &dim [[buffer(5)]],
    constant uint &src_stride [[buffer(6)]], constant uint &src_off [[buffer(7)]],
    constant float &shift_eps [[buffer(8)]], constant float &norm_eps [[buffer(9)]],
    constant uint &bf16_mask [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    uint row = tg;
    if (row >= rows) return;
    threadgroup float ws[32], sp[4];
    uint h_bf = (bf16_mask >> 0u) & 1u, s_bf = (bf16_mask >> 1u) & 1u;
    uint w_bf = (bf16_mask >> 2u) & 1u, o_bf = (bf16_mask >> 3u) & 1u;
    if (tid < 4u) {
        ulong sb = ulong(row) * ulong(src_stride) + ulong(src_off);
        sp[tid] = 1.0f / (1.0f + exp(-mhc_load1(src, sb + tid, s_bf))) + shift_eps;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float p0 = sp[0], p1 = sp[1], p2 = sp[2], p3 = sp[3];
    uint sg = tid >> 5u, lane = tid & 31u, nsg = tpg >> 5u;
    ulong hb = ulong(row) * 4ul * ulong(dim), ob = ulong(row) * ulong(dim);
    if ((dim & 7u) == 0u) {
        uint d8 = dim >> 3u;
        if (d8 <= tpg) {
            mhc_pre_norm_v8<1u>(hyper, weight, out, hb, ob, dim, d8, p0, p1, p2, p3, norm_eps, h_bf, w_bf, o_bf, tid, tpg, sg, lane, nsg, ws);
            return;
        }
        if (d8 <= tpg * 2u) {
            mhc_pre_norm_v8<2u>(hyper, weight, out, hb, ob, dim, d8, p0, p1, p2, p3, norm_eps, h_bf, w_bf, o_bf, tid, tpg, sg, lane, nsg, ws);
            return;
        }
        if (d8 <= tpg * 3u) {
            mhc_pre_norm_v8<3u>(hyper, weight, out, hb, ob, dim, d8, p0, p1, p2, p3, norm_eps, h_bf, w_bf, o_bf, tid, tpg, sg, lane, nsg, ws);
            return;
        }
        float acc = 0.0f;
        for (uint j = tid; j < d8; j += tpg) {
            float4 v0, v1;
            mhc_pre_step8(hyper, hb + (ulong(j) << 3u), dim, h_bf, p0, p1, p2, p3, v0, v1);
            acc += dot(v0, v0) + dot(v1, v1);
        }
        float inv = rsqrt(mhc_group_sum(acc, ws, sg, lane, nsg) / float(dim) + norm_eps);
        for (uint j = tid; j < d8; j += tpg) {
            ulong off = ulong(j) << 3u;
            float4 v0, v1, g0, g1;
            mhc_pre_step8(hyper, hb + off, dim, h_bf, p0, p1, p2, p3, v0, v1);
            mhc_load8(weight, off, w_bf, g0, g1);
            mhc_store8(out, ob + off, v0 * inv * g0, v1 * inv * g1, o_bf);
        }
        return;
    }
    uint d4 = dim >> 2u;
    float acc = 0.0f;
    for (uint j = tid; j < d4; j += tpg) {
        float4 v = mhc_pre_step4(hyper, hb + (ulong(j) << 2u), dim, h_bf, p0, p1, p2, p3);
        acc += dot(v, v);
    }
    float inv = rsqrt(mhc_group_sum(acc, ws, sg, lane, nsg) / float(dim) + norm_eps);
    for (uint j = tid; j < d4; j += tpg) {
        ulong off = ulong(j) << 2u;
        float4 v = mhc_pre_step4(hyper, hb + off, dim, h_bf, p0, p1, p2, p3);
        mhc_store4(out, ob + off, v * inv * mhc_load4(weight, off, w_bf), o_bf);
    }
}

// Fused sigmoid, shift, and 4-stream collapse.
kernel void metal_mhc_pre_mix(
    device const uchar *hyper [[buffer(0)]], device const uchar *src [[buffer(1)]],
    device uchar *out [[buffer(2)]], constant uint &rows [[buffer(3)]], constant uint &dim [[buffer(4)]],
    constant uint &ss [[buffer(5)]], constant uint &so [[buffer(6)]], constant float &eps [[buffer(7)]],
    constant uint &bm [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint2 tpg [[threads_per_threadgroup]],
    uint2 grid [[threadgroups_per_grid]]
) {
    uint row = tg.y;
    if (row >= rows) return;
    uint hb = bm & 1u, sb = (bm >> 1u) & 1u, ob = (bm >> 2u) & 1u;
    threadgroup float sp[4];
    if (tid < 4u) {
        sp[tid] = 1.0f / (1.0f + exp(-mhc_load1(src, ulong(row) * ss + so + tid, sb))) + eps;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float p0 = sp[0], p1 = sp[1], p2 = sp[2], p3 = sp[3];
    ulong hbase = ulong(row) * 4ul * dim, obase = ulong(row) * dim;
    uint stride = grid.x * tpg.x, start = tg.x * tpg.x + tid;
    if ((dim & 7u) == 0u) {
        uint d8 = dim >> 3u;
        for (uint j = start; j < d8; j += stride) {
            ulong off = ulong(j) << 3u;
            float4 v0, v1;
            mhc_pre_step8(hyper, hbase + off, dim, hb, p0, p1, p2, p3, v0, v1);
            mhc_store8(out, obase + off, v0, v1, ob);
        }
    } else {
        uint d4 = dim >> 2u;
        for (uint j = start; j < d4; j += stride) {
            ulong off = ulong(j) << 2u;
            mhc_store4(out, obase + off, mhc_pre_step4(hyper, hbase + off, dim, hb, p0, p1, p2, p3), ob);
        }
    }
}

// 16 lanes per row, 8 rows per threadgroup.
kernel void metal_mhc_sinkhorn(
    device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
    constant uint &rows [[buffer(2)]], constant uint &iters [[buffer(3)]],
    constant float &eps [[buffer(4)]], constant uint &in_bf16 [[buffer(5)]],
    constant uint &out_bf16 [[buffer(6)]], constant uint &src_stride [[buffer(7)]],
    constant uint &src_off [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tg_id * 8u + (tid >> 4u), local = tid & 15u, r = local >> 2u, c = local & 3u;
    ulong in_base = ulong(row) * ulong(src_stride) + ulong(src_off), out_base = ulong(row) * 16ul;
    float v = (row < rows) ? mhc_load1(src, in_base + ulong(local), in_bf16) : 0.0f;
    v = mhc_sinkhorn_16(v, iters, eps);
    if (row < rows) mhc_store1(dst, out_base + ulong(c * 4u + r), v, out_bf16);
}

// Four-stream vectorized post-mix with optional fused Sinkhorn.
kernel void metal_mhc_post_mix(
    device const uchar *hyper [[buffer(0)]], device const uchar *y [[buffer(1)]],
    device const uchar *post [[buffer(2)]], device const uchar *ct [[buffer(3)]], device uchar *out [[buffer(4)]],
    constant uint &rows [[buffer(5)]], constant uint &dim [[buffer(6)]], constant uint &bm [[buffer(7)]],
    constant uint &ps [[buffer(8)]], constant uint &po [[buffer(9)]], constant float &psc [[buffer(10)]],
    constant uint &psig [[buffer(11)]], constant uint &sh_iters [[buffer(12)]], constant float &sh_eps [[buffer(13)]],
    constant uint &sh_stride [[buffer(14)]], constant uint &sh_off [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint2 tpg [[threads_per_threadgroup]], uint2 grid [[threadgroups_per_grid]]
) {
    uint row = tg.y;
    if (row >= rows) return;
    uint hb = bm & 1u, yb = (bm >> 1u) & 1u, pb = (bm >> 2u) & 1u, cb = (bm >> 3u) & 1u;
    uint ob = (bm >> 4u) & 1u;
    threadgroup float sp[4], sc[16], sq_dummy[1];
    mhc_load_row_gates(
        post, ct, post, row, tid, pb, cb, 0u, ps, po, psc, psig,
        sh_iters, sh_eps, sh_stride, sh_off, false, 0u, 0u, 0.0f, sc, sp, sq_dummy);
    ulong ybase = ulong(row) * dim, hbase = ulong(row) * 4ul * dim;
    uint stride = grid.x * tpg.x, start = tg.x * tpg.x + tid;
    if ((dim & 7u) == 0u) {
        uint d8 = dim >> 3u;
        for (uint j = start; j < d8; j += stride) {
            ulong off = ulong(j) << 3u;
            float4 u0, u1;
            mhc_post_step8(hyper, y, out, hbase + off, ybase + off, dim, hb, yb, ob, 1u, sc, sp, sq_dummy, false, u0, u1);
        }
    } else {
        uint d4 = dim >> 2u;
        for (uint j = start; j < d4; j += stride) {
            ulong off = ulong(j) << 2u, hb0 = hbase + off;
            float4 yv = mhc_load4(y, ybase + off, yb);
            float4 h0 = mhc_load4(hyper, hb0, hb), h1 = mhc_load4(hyper, hb0 + dim, hb);
            float4 h2 = mhc_load4(hyper, hb0 + 2ul * dim, hb), h3 = mhc_load4(hyper, hb0 + 3ul * dim, hb);
            #pragma unroll
            for (uint s = 0u; s < 4u; s++) {
                float pi = sp[s], c0 = sc[s * 4u], c1 = sc[s * 4u + 1u], c2 = sc[s * 4u + 2u], c3 = sc[s * 4u + 3u];
                mhc_store4(out, hb0 + ulong(s) * dim, fma(pi, yv, fma(c0, h0, fma(c1, h1, fma(c2, h2, c3 * h3)))), ob);
            }
        }
    }
}

// Fused mHC 24-column projection scale and bias.
kernel void metal_mhc_scale_bias(
    device const uchar *proj [[buffer(0)]], device const uchar *scale [[buffer(1)]],
    device const uchar *base [[buffer(2)]], device uchar *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &bf16_mask [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    ulong idx = ulong(tg) * 256ul + ulong(tid), total = ulong(rows) * 24ul;
    if (idx >= total) return;
    uint col = uint(idx % 24ul), si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
    float pv = mhc_load1(proj, idx, (bf16_mask >> 0u) & 1u);
    float sv = mhc_load1(scale, ulong(si), (bf16_mask >> 1u) & 1u);
    float bv = mhc_load1(base, ulong(col), (bf16_mask >> 2u) & 1u);
    mhc_store1(out, idx, fma(pv, sv, bv), (bf16_mask >> 3u) & 1u);
}

template <uint SLOTS>
static inline void mhcm_post_pre_v8(
    device const uchar *hyper, device const uchar *y, device const uchar *norm_w,
    device uchar *out_norm, device uchar *out_hyper,
    ulong hbase, ulong ybase, uint dim, uint d8, uint emit_hyper, float norm_eps,
    uint hb, uint yb, uint nw_bf, uint on_bf, uint oh_bf,
    threadgroup const float *sc, threadgroup const float *sp, threadgroup const float *sq,
    threadgroup float *ws, uint tid, uint tpg, uint sg, uint lane, uint nsg
) {
    float4 vl[SLOTS], vh[SLOTS];
    float acc = 0.0f;
    #pragma unroll
    for (uint sl = 0u; sl < SLOTS; sl++) {
        uint j = tid + sl * tpg;
        if (j < d8) {
            ulong off = ulong(j) << 3u;
            mhc_post_step8(hyper, y, out_hyper, hbase + off, ybase + off, dim, hb, yb, oh_bf, emit_hyper, sc, sp, sq, true, vl[sl], vh[sl]);
            acc += dot(vl[sl], vl[sl]) + dot(vh[sl], vh[sl]);
        }
    }
    float inv = rsqrt(mhc_group_sum(acc, ws, sg, lane, nsg) / float(dim) + norm_eps);
    #pragma unroll
    for (uint sl = 0u; sl < SLOTS; sl++) {
        uint j = tid + sl * tpg;
        if (j < d8) {
            ulong off = ulong(j) << 3u;
            float4 g0, g1;
            mhc_load8(norm_w, off, nw_bf, g0, g1);
            mhc_store8(out_norm, ybase + off, vl[sl] * inv * g0, vh[sl] * inv * g1, on_bf);
        }
    }
}

// Fused post-mix, Sinkhorn, pre-mix, and RMS norm.
kernel void mhcm_post_pre(
    device const uchar *hyper [[buffer(0)]], device const uchar *y [[buffer(1)]],
    device const uchar *post [[buffer(2)]], device const uchar *comb [[buffer(3)]],
    device const uchar *pre [[buffer(4)]], device const uchar *norm_w [[buffer(5)]],
    device uchar *out_norm [[buffer(6)]], device uchar *out_hyper [[buffer(7)]],
    constant MhcFuseCfg &cfg [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    uint row = tg;
    if (row >= cfg.rows) return;
    threadgroup float ws[32], sc[16], sp[4], sq[4];
    uint hb = cfg.bm & 1u, yb = (cfg.bm >> 1u) & 1u, pb = (cfg.bm >> 2u) & 1u, cb = (cfg.bm >> 3u) & 1u;
    uint qb = (cfg.bm >> 4u) & 1u, nw_bf = (cfg.bm >> 5u) & 1u;
    uint on_bf = (cfg.bm >> 6u) & 1u, oh_bf = (cfg.bm >> 7u) & 1u;
    mhc_load_row_gates(
        post, comb, pre, row, tid, pb, cb, qb,
        cfg.post_stride, cfg.post_off, cfg.post_scale, cfg.post_sig,
        cfg.sh_iters, cfg.sh_eps, cfg.sh_stride, cfg.sh_off,
        true, cfg.pre_stride, cfg.pre_off, cfg.pre_eps, sc, sp, sq);
    uint sg = tid >> 5u, lane = tid & 31u, nsg = tpg >> 5u;
    ulong ybase = ulong(row) * ulong(cfg.dim), hbase = ybase * 4ul;
    if ((cfg.dim & 7u) == 0u) {
        uint d8 = cfg.dim >> 3u;
        if (d8 <= tpg) {
            mhcm_post_pre_v8<1u>(hyper, y, norm_w, out_norm, out_hyper, hbase, ybase, cfg.dim, d8, cfg.emit_hyper, cfg.norm_eps, hb, yb, nw_bf, on_bf, oh_bf, sc, sp, sq, ws, tid, tpg, sg, lane, nsg);
            return;
        }
        if (d8 <= tpg * 2u) {
            mhcm_post_pre_v8<2u>(hyper, y, norm_w, out_norm, out_hyper, hbase, ybase, cfg.dim, d8, cfg.emit_hyper, cfg.norm_eps, hb, yb, nw_bf, on_bf, oh_bf, sc, sp, sq, ws, tid, tpg, sg, lane, nsg);
            return;
        }
        if (d8 <= tpg * 3u) {
            mhcm_post_pre_v8<3u>(hyper, y, norm_w, out_norm, out_hyper, hbase, ybase, cfg.dim, d8, cfg.emit_hyper, cfg.norm_eps, hb, yb, nw_bf, on_bf, oh_bf, sc, sp, sq, ws, tid, tpg, sg, lane, nsg);
            return;
        }
        float acc = 0.0f;
        for (uint j = tid; j < d8; j += tpg) {
            ulong off = ulong(j) << 3u;
            float4 vp0, vp1;
            mhc_post_step8(hyper, y, out_hyper, hbase + off, ybase + off, cfg.dim, hb, yb, oh_bf, cfg.emit_hyper, sc, sp, sq, true, vp0, vp1);
            acc += dot(vp0, vp0) + dot(vp1, vp1);
            mhc_store8(out_norm, ybase + off, vp0, vp1, on_bf);
        }
        float inv = rsqrt(mhc_group_sum(acc, ws, sg, lane, nsg) / float(cfg.dim) + cfg.norm_eps);
        for (uint j = tid; j < d8; j += tpg) {
            ulong off = ulong(j) << 3u;
            float4 v0, v1, g0, g1;
            mhc_load8(out_norm, ybase + off, on_bf, v0, v1);
            mhc_load8(norm_w, off, nw_bf, g0, g1);
            mhc_store8(out_norm, ybase + off, v0 * inv * g0, v1 * inv * g1, on_bf);
        }
        return;
    }
    uint d4 = cfg.dim >> 2u;
    float acc = 0.0f;
    for (uint j = tid; j < d4; j += tpg) {
        ulong off = ulong(j) << 2u, hb0 = hbase + off;
        float4 yv = mhc_load4(y, ybase + off, yb);
        float4 h0 = mhc_load4(hyper, hb0, hb), h1 = mhc_load4(hyper, hb0 + cfg.dim, hb);
        float4 h2 = mhc_load4(hyper, hb0 + 2ul * cfg.dim, hb), h3 = mhc_load4(hyper, hb0 + 3ul * cfg.dim, hb);
        float4 vp = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; s++) {
            float pi = sp[s], qi = sq[s];
            float c0 = sc[s * 4u], c1 = sc[s * 4u + 1u], c2 = sc[s * 4u + 2u], c3 = sc[s * 4u + 3u];
            float4 ov = fma(pi, yv, fma(c0, h0, fma(c1, h1, fma(c2, h2, c3 * h3))));
            if (cfg.emit_hyper != 0u) mhc_store4_rt(out_hyper, hb0 + ulong(s) * cfg.dim, ov, oh_bf);
            vp = fma(qi, ov, vp);
        }
        acc += dot(vp, vp);
        mhc_store4(out_norm, ybase + off, vp, on_bf);
    }
    float inv = rsqrt(mhc_group_sum(acc, ws, sg, lane, nsg) / float(cfg.dim) + cfg.norm_eps);
    for (uint j = tid; j < d4; j += tpg) {
        ulong off = ulong(j) << 2u;
        float4 v = mhc_load4(out_norm, ybase + off, on_bf);
        float4 g = mhc_load4(norm_w, off, nw_bf);
        mhc_store4(out_norm, ybase + off, v * inv * g, on_bf);
    }
}

static inline void mhc_store_proj_col(
    device const uchar *scale, device const uchar *base, device uchar *out_proj,
    uint row, uint col, float dt, float inv_mid, constant MhcFuseCfg &cfg
) {
    uint sc_bf = (cfg.bm >> 5u) & 1u, bs_bf = (cfg.bm >> 6u) & 1u, op_bf = (cfg.bm >> 10u) & 1u;
    uint si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
    float sv = mhc_load1(scale, ulong(si), sc_bf);
    float bv = mhc_load1(base, ulong(col), bs_bf);
    mhc_store1(out_proj, ulong(row) * 24ul + ulong(col), fma(dt * inv_mid, sv, bv), op_bf);
}

static inline void mhc_scale_norm(
    device const uchar *norm_w, device uchar *out_norm,
    uint row, float inv_pre, constant MhcFuseCfg &cfg,
    uint2 tg, uint tid, uint2 tpg, uint2 grid
) {
    uint nw_bf = (cfg.bm >> 8u) & 1u, on_bf = (cfg.bm >> 9u) & 1u;
    uint d8 = cfg.dim >> 3u, stride = grid.x * tpg.x, start = tg.x * tpg.x + tid;
    ulong ob = ulong(row) * ulong(cfg.dim);
    for (uint j = start; j < d8; j += stride) {
        ulong off = ulong(j) << 3u;
        float4 v0, v1, g0, g1;
        mhc_load8(out_norm, ob + off, on_bf, v0, v1);
        mhc_load8(norm_w, off, nw_bf, g0, g1);
        mhc_store8(out_norm, ob + off, v0 * inv_pre * g0, v1 * inv_pre * g1, on_bf);
    }
}

// Split-K reduction pass finishing out_proj and out_norm in-place.
static inline void mhcm_prp_finish_body(
    device const uchar *scale, device const uchar *base,
    device const uchar *norm_w, device uchar *out_norm,
    device uchar *out_proj, device const float *scratch,
    constant MhcFuseCfg &cfg,
    uint2 tg, uint tid, uint2 tpg, uint2 grid
) {
    uint row = tg.y;
    if (row >= cfg.rows) return;
    uint sg = tid >> 5u, lane = tid & 31u;
    ulong sb_row = ulong(row) * 26ul * ulong(cfg.ks);
    float sp_acc = 0.0f;
    for (uint s = lane; s < cfg.ks; s += 32u) sp_acc += scratch[sb_row + 25ul * ulong(cfg.ks) + s];
    float inv_pre = rsqrt(simd_sum(sp_acc) / float(cfg.dim) + cfg.norm_eps);

    if (tg.x == 0u && sg == 0u) {
        float sm_acc = 0.0f;
        for (uint s = lane; s < cfg.ks; s += 32u) sm_acc += scratch[sb_row + 24ul * ulong(cfg.ks) + s];
        float inv_mid = rsqrt(simd_sum(sm_acc) / float(4u * cfg.dim) + cfg.rms_eps);
        if (lane < 24u) {
            float dt = 0.0f;
            for (uint s = 0u; s < cfg.ks; s++) dt += scratch[sb_row + ulong(lane) * ulong(cfg.ks) + s];
            mhc_store_proj_col(scale, base, out_proj, row, lane, dt, inv_mid, cfg);
        }
    }

    mhc_scale_norm(norm_w, out_norm, row, inv_pre, cfg, tg, tid, tpg, grid);
}

#define MHCM_PRP_ARGS \
    device const uchar *hyper [[buffer(0)]], device const uchar *y [[buffer(1)]], \
    device const uchar *post [[buffer(2)]], device const uchar *comb [[buffer(3)]], \
    device const uchar *fn_w [[buffer(4)]], device const uchar *scale [[buffer(5)]], \
    device const uchar *base [[buffer(6)]], device const uchar *pre [[buffer(7)]], \
    device const uchar *norm_w [[buffer(8)]], device uchar *out_norm [[buffer(9)]], \
    device uchar *out_proj [[buffer(10)]], device uchar *out_hyper [[buffer(11)]], \
    device float *scratch [[buffer(12)]], constant MhcFuseCfg &cfg [[buffer(13)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint2 tpg [[threads_per_threadgroup]], uint2 grid [[threadgroups_per_grid]]

// Split-K SIMT fused post-mix, RMS projection, and pre-norm.
kernel void mhcm_prp_split(MHCM_PRP_ARGS) {
    if (cfg.phase != 0u) {
        mhcm_prp_finish_body(scale, base, norm_w, out_norm, out_proj, scratch, cfg, tg, tid, tpg, grid);
        return;
    }
    uint bx = tg.x, row0 = tg.y * 8u;
    if (row0 >= cfg.rows) return;
    uint nr = min(8u, cfg.rows - row0), sg = tid >> 5u, lane = tid & 31u;
    uint hb = (cfg.bm >> 0u) & 1u, yb = (cfg.bm >> 1u) & 1u, pb = (cfg.bm >> 2u) & 1u, cb = (cfg.bm >> 3u) & 1u;
    uint wb = (cfg.bm >> 4u) & 1u, qb = (cfg.bm >> 7u) & 1u;
    uint on_bf = (cfg.bm >> 9u) & 1u, oh_bf = (cfg.bm >> 11u) & 1u;
    threadgroup float sm_c[8][16], sm_p[8][4], sm_q[8][4], sm_o[2][8][64];

    if (tid < 128u) {
        uint gid = tid >> 4u, local = tid & 15u, gr = row0 + gid;
        if (cfg.sh_iters > 0u) {
            float v = (gr < cfg.rows) ? mhc_load1(comb, ulong(gr) * ulong(cfg.sh_stride) + ulong(cfg.sh_off) + local, cb) : 0.0f;
            v = mhc_sinkhorn_16(v, cfg.sh_iters, cfg.sh_eps);
            sm_c[gid][(local & 3u) * 4u + (local >> 2u)] = v;
        } else {
            sm_c[gid][local] = (gr < cfg.rows) ? mhc_load1(comb, ulong(gr) * 16ul + local, cb) : 0.0f;
        }
    } else if (tid < 160u) {
        uint rl = (tid - 128u) >> 2u, pi = tid & 3u, gr = row0 + rl;
        float pv = (gr < cfg.rows) ? mhc_load1(post, ulong(gr) * ulong(cfg.post_stride) + ulong(cfg.post_off) + pi, pb) : 0.0f;
        sm_p[rl][pi] = (cfg.post_sig != 0u) ? ((1.0f / (1.0f + exp(-pv))) * cfg.post_scale) : pv;
    } else if (tid < 192u) {
        uint rl = (tid - 160u) >> 2u, qi = tid & 3u, gr = row0 + rl;
        float qv = (gr < cfg.rows) ? mhc_load1(pre, ulong(gr) * ulong(cfg.pre_stride) + ulong(cfg.pre_off) + qi, qb) : 0.0f;
        sm_q[rl][qi] = 1.0f / (1.0f + exp(-qv)) + cfg.pre_eps;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c0 = sg * 3u, lc = lane * 2u, gr_s = row0 + sg;
    bool ok_s = gr_s < cfg.rows;
    ulong k = ulong(cfg.dim) * 4ul;
    float d0a[8], d1a[8], d2a[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; r++) { d0a[r] = 0.0f; d1a[r] = 0.0f; d2a[r] = 0.0f; }
    float sq_mid = 0.0f, sq_pre = 0.0f;
    uint step = 0u;

    for (uint d0 = bx * 64u; d0 < cfg.dim; d0 += cfg.ks * 64u) {
        float2 yv = float2(0.0f), h0 = float2(0.0f), h1 = float2(0.0f), h2 = float2(0.0f), h3 = float2(0.0f);
        if (ok_s) {
            ulong off = ulong(d0 + lc), hbase = ulong(gr_s) * k + off;
            yv = mhc_load2(y, ulong(gr_s) * ulong(cfg.dim) + off, yb);
            h0 = mhc_load2(hyper, hbase, hb);
            h1 = mhc_load2(hyper, hbase + cfg.dim, hb);
            h2 = mhc_load2(hyper, hbase + 2ul * cfg.dim, hb);
            h3 = mhc_load2(hyper, hbase + 3ul * cfg.dim, hb);
        }
        float2 vp = float2(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; s++, step++) {
            uint buf = step & 1u;
            float2 ov = float2(0.0f);
            if (ok_s) {
                float ps = sm_p[sg][s];
                float c00 = sm_c[sg][s * 4u], c01 = sm_c[sg][s * 4u + 1u];
                float c02 = sm_c[sg][s * 4u + 2u], c03 = sm_c[sg][s * 4u + 3u];
                ov = fma(ps, yv, fma(c00, h0, fma(c01, h1, fma(c02, h2, c03 * h3))));
                mhc_store2_rt(out_hyper, (ulong(gr_s) * 4ul + s) * ulong(cfg.dim) + ulong(d0 + lc), ov, oh_bf);
                sq_mid += dot(ov, ov);
                vp = fma(sm_q[sg][s], ov, vp);
            }
            sm_o[buf][sg][lc] = ov.x;
            sm_o[buf][sg][lc + 1u] = ov.y;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ulong w_off = ulong(s) * ulong(cfg.dim) + ulong(d0 + lc);
            float2 wa = mhc_load2(fn_w, ulong(c0) * k + w_off, wb);
            float2 wbb = mhc_load2(fn_w, ulong(c0 + 1u) * k + w_off, wb);
            float2 wc = mhc_load2(fn_w, ulong(c0 + 2u) * k + w_off, wb);
            #pragma unroll
            for (uint r = 0u; r < 8u; r++) {
                if (r < nr) {
                    float2 xv = float2(sm_o[buf][r][lc], sm_o[buf][r][lc + 1u]);
                    d0a[r] += dot(xv, wa);
                    d1a[r] += dot(xv, wbb);
                    d2a[r] += dot(xv, wc);
                }
            }
        }
        if (ok_s) {
            sq_pre += dot(vp, vp);
            mhc_store2(out_norm, ulong(gr_s) * ulong(cfg.dim) + ulong(d0 + lc), vp, on_bf);
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 8u; r++) {
        if (r < nr) {
            float s0 = simd_sum(d0a[r]), s1 = simd_sum(d1a[r]), s2 = simd_sum(d2a[r]);
            if (lane == 0u) {
                ulong sb = ulong(row0 + r) * 26ul * ulong(cfg.ks);
                scratch[sb + ulong(c0) * ulong(cfg.ks) + bx] = s0;
                scratch[sb + ulong(c0 + 1u) * ulong(cfg.ks) + bx] = s1;
                scratch[sb + ulong(c0 + 2u) * ulong(cfg.ks) + bx] = s2;
            }
        }
    }
    float sm_tot = simd_sum(sq_mid), sp_tot = simd_sum(sq_pre);
    if (lane == 0u && ok_s) {
        ulong sb = ulong(gr_s) * 26ul * ulong(cfg.ks);
        scratch[sb + 24ul * ulong(cfg.ks) + bx] = sm_tot;
        scratch[sb + 25ul * ulong(cfg.ks) + bx] = sp_tot;
    }
}

#if __METAL_VERSION__ >= 400
using MhcNaxTgA = tensor<threadgroup bfloat, extents<int32_t, 64, 16>, tensor_inline>;
using MhcNaxDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using MhcNaxTgB = tensor<threadgroup bfloat, extents<int32_t, 64, 24>, tensor_inline>;

struct MhcNaxShm {
    float sm_c[16][16];
    float sm_p[16][4];
    float sm_q[16][4];
    float s_ir[16];
    bfloat xs[2][16u * 72u];
};

template <bool W_BF16, bool SPLIT_K, typename MatB>
static inline void mhcm_prp_nax_body(
    device const uchar *hyper, device const uchar *y, device const uchar *post,
    device const uchar *comb, device const uchar *fn_w, device const uchar *scale,
    device const uchar *base, device const uchar *pre, device const uchar *norm_w,
    device uchar *out_norm, device uchar *out_proj, device uchar *out_hyper,
    device float *scratch, constant MhcFuseCfg &cfg,
    threadgroup MhcNaxShm &shm, threadgroup bfloat *ws_buf, uint2 tg, uint tid
) {
    uint bx = SPLIT_K ? tg.x : 0u, row0 = tg.y * 16u;
    if (row0 >= cfg.rows) return;
    uint ks = SPLIT_K ? cfg.ks : 1u;
    uint hb = (cfg.bm >> 0u) & 1u, yb = (cfg.bm >> 1u) & 1u, pb = (cfg.bm >> 2u) & 1u, cb = (cfg.bm >> 3u) & 1u;
    uint sc_bf = (cfg.bm >> 5u) & 1u, bs_bf = (cfg.bm >> 6u) & 1u, qb = (cfg.bm >> 7u) & 1u;
    uint nw_bf = (cfg.bm >> 8u) & 1u, on_bf = (cfg.bm >> 9u) & 1u;
    uint op_bf = (cfg.bm >> 10u) & 1u, oh_bf = (cfg.bm >> 11u) & 1u;

    constexpr uint XS = 72u;

    uint gid = tid >> 4u, local = tid & 15u;
    #pragma unroll
    for (uint p = 0u; p < 2u; p++) {
        uint rl = p * 8u + gid, gr = row0 + rl;
        if (cfg.sh_iters > 0u) {
            float v = (gr < cfg.rows) ? mhc_load1(comb, ulong(gr) * ulong(cfg.sh_stride) + ulong(cfg.sh_off) + local, cb) : 0.0f;
            v = mhc_sinkhorn_16(v, cfg.sh_iters, cfg.sh_eps);
            shm.sm_c[rl][(local & 3u) * 4u + (local >> 2u)] = v;
        } else {
            shm.sm_c[rl][local] = (gr < cfg.rows) ? mhc_load1(comb, ulong(gr) * 16ul + local, cb) : 0.0f;
        }
    }
    if (tid < 64u) {
        uint rl = tid >> 2u, pi = tid & 3u, gr = row0 + rl;
        float pv = (gr < cfg.rows) ? mhc_load1(post, ulong(gr) * ulong(cfg.post_stride) + ulong(cfg.post_off) + pi, pb) : 0.0f;
        shm.sm_p[rl][pi] = (cfg.post_sig != 0u) ? ((1.0f / (1.0f + exp(-pv))) * cfg.post_scale) : pv;
    } else {
        uint rl = (tid - 64u) >> 2u, qi = tid & 3u, gr = row0 + rl;
        float qv = (gr < cfg.rows) ? mhc_load1(pre, ulong(gr) * ulong(cfg.pre_stride) + ulong(cfg.pre_off) + qi, qb) : 0.0f;
        shm.sm_q[rl][qi] = 1.0f / (1.0f + exp(-qv)) + cfg.pre_eps;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<MhcNaxTgA, MatB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint lr = tid >> 3u, lc = (tid & 7u) * 8u, r_a = row0 + lr;
    bool ok_a = r_a < cfg.rows;
    uint wr0 = tid >> 4u, wc = (tid & 15u) * 4u;
    ulong k = ulong(cfg.dim) * 4ul, k8 = k * 8ul;
    ulong w_row_off = ulong(wr0) * k + wc;
    float sq_mid = 0.0f, sq_pre = 0.0f;
    uint step = 0u;

    for (uint d0 = bx * 64u; d0 < cfg.dim; d0 += ks * 64u) {
        float4 y0 = float4(0.0f), y1 = float4(0.0f);
        float4 h0a = float4(0.0f), h0b = float4(0.0f), h1a = float4(0.0f), h1b = float4(0.0f);
        float4 h2a = float4(0.0f), h2b = float4(0.0f), h3a = float4(0.0f), h3b = float4(0.0f);
        if (ok_a) {
            ulong off = ulong(d0 + lc), hb0 = ulong(r_a) * k + off;
            mhc_load8(y, ulong(r_a) * ulong(cfg.dim) + off, yb, y0, y1);
            mhc_load8(hyper, hb0, hb, h0a, h0b);
            mhc_load8(hyper, hb0 + cfg.dim, hb, h1a, h1b);
            mhc_load8(hyper, hb0 + 2ul * cfg.dim, hb, h2a, h2b);
            mhc_load8(hyper, hb0 + 3ul * cfg.dim, hb, h3a, h3b);
        }
        float4 vp0 = float4(0.0f), vp1 = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s, ++step) {
            uint buf = step & 1u;
            float4 o0 = float4(0.0f), o1 = float4(0.0f);
            if (ok_a) {
                float ps = shm.sm_p[lr][s], qs = shm.sm_q[lr][s];
                float c0 = shm.sm_c[lr][s * 4u], c1 = shm.sm_c[lr][s * 4u + 1u];
                float c2 = shm.sm_c[lr][s * 4u + 2u], c3 = shm.sm_c[lr][s * 4u + 3u];
                o0 = fma(ps, y0, fma(c0, h0a, fma(c1, h1a, fma(c2, h2a, c3 * h3a))));
                o1 = fma(ps, y1, fma(c0, h0b, fma(c1, h1b, fma(c2, h2b, c3 * h3b))));
                mhc_store8_rt(out_hyper, (ulong(r_a) * 4ul + s) * ulong(cfg.dim) + ulong(d0 + lc), o0, o1, oh_bf);
                sq_mid += dot(o0, o0) + dot(o1, o1);
                vp0 = fma(qs, o0, vp0);
                vp1 = fma(qs, o1, vp1);
            }
            threadgroup bfloat *xb_s = shm.xs[buf];
            *(threadgroup bfloat4 *)(xb_s + lr * XS + lc) = bfloat4(o0);
            *(threadgroup bfloat4 *)(xb_s + lr * XS + lc + 4u) = bfloat4(o1);
            if constexpr (!W_BF16) {
                device const float *wp = (device const float *)fn_w + ulong(s) * ulong(cfg.dim) + d0 + w_row_off;
                threadgroup bfloat *wb_s = ws_buf + buf * (24u * XS);
                *(threadgroup bfloat4 *)(wb_s + wr0 * XS + wc) = bfloat4(*(device const float4 *)wp);
                *(threadgroup bfloat4 *)(wb_s + (wr0 + 8u) * XS + wc) = bfloat4(*(device const float4 *)(wp + k8));
                *(threadgroup bfloat4 *)(wb_s + (wr0 + 16u) * XS + wc) = bfloat4(*(device const float4 *)(wp + 2ul * k8));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MhcNaxTgA ta(xb_s, extents<int32_t, 64, 16>(), array<int32_t, 2>({1, int(XS)}));
            if constexpr (W_BF16) {
                MhcNaxDevB tb((device bfloat *)fn_w + ulong(s) * ulong(cfg.dim) + d0,
                              dextents<int32_t, 2>(64, 24), array<int32_t, 2>({1, int(k)}));
                op.run(ta, tb, acc);
            } else {
                MhcNaxTgB tb(ws_buf + buf * (24u * XS), extents<int32_t, 64, 24>(), array<int32_t, 2>({1, int(XS)}));
                op.run(ta, tb, acc);
            }
        }
        if (ok_a) {
            sq_pre += dot(vp0, vp0) + dot(vp1, vp1);
            mhc_store8(out_norm, ulong(r_a) * ulong(cfg.dim) + ulong(d0 + lc), vp0, vp1, on_bf);
        }
    }

    for (uint sh = 1u; sh < 8u; sh <<= 1u) {
        sq_mid += simd_shuffle_xor(sq_mid, sh);
        sq_pre += simd_shuffle_xor(sq_pre, sh);
    }

    if constexpr (SPLIT_K) {
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto at = acc.get_multidimensional_index(i);
            uint col = uint(at[0]), row = uint(at[1]);
            if (col < 24u && row0 + row < cfg.rows) {
                scratch[(ulong(row0 + row) * 26ul + col) * ulong(ks) + bx] = acc[i];
            }
        }
        if ((tid & 7u) == 0u && ok_a) {
            ulong sb = ulong(r_a) * 26ul * ulong(ks);
            scratch[sb + 24ul * ulong(ks) + bx] = sq_mid;
            scratch[sb + 25ul * ulong(ks) + bx] = sq_pre;
        }
    } else {
        if ((tid & 7u) == 0u) shm.s_ir[lr] = rsqrt(sq_mid / float(k) + cfg.rms_eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc0 = mhc_load1(scale, 0ul, sc_bf);
        float sc1 = mhc_load1(scale, 1ul, sc_bf);
        float sc2 = mhc_load1(scale, 2ul, sc_bf);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto at = acc.get_multidimensional_index(i);
            uint col = uint(at[0]), row = uint(at[1]);
            if (col < 24u && row0 + row < cfg.rows) {
                float sv = (col < 4u) ? sc0 : ((col < 8u) ? sc1 : sc2);
                float bv = mhc_load1(base, ulong(col), bs_bf);
                mhc_store1(out_proj, ulong(row0 + row) * 24ul + col,
                           fma(acc[i] * shm.s_ir[row], sv, bv), op_bf);
            }
        }
        float inv_pre = rsqrt(sq_pre / float(cfg.dim) + cfg.norm_eps);
        if (ok_a) {
            ulong ob = ulong(r_a) * ulong(cfg.dim);
            for (uint d0 = 0u; d0 < cfg.dim; d0 += 64u) {
                ulong off = ulong(d0 + lc);
                float4 v0, v1, g0, g1;
                mhc_load8(out_norm, ob + off, on_bf, v0, v1);
                mhc_load8(norm_w, off, nw_bf, g0, g1);
                mhc_store8(out_norm, ob + off, v0 * inv_pre * g0, v1 * inv_pre * g1, on_bf);
            }
        }
    }
}

kernel void mhcm_prp_bf(MHCM_PRP_ARGS) {
    threadgroup MhcNaxShm shm;
    threadgroup bfloat ws_dummy[1];
    mhcm_prp_nax_body<true, false, MhcNaxDevB>(hyper, y, post, comb, fn_w, scale, base, pre, norm_w, out_norm, out_proj, out_hyper, scratch, cfg, shm, ws_dummy, tg, tid);
}
kernel void mhcm_prp_bfsk(MHCM_PRP_ARGS) {
    threadgroup MhcNaxShm shm;
    threadgroup bfloat ws_dummy[1];
    if (cfg.phase != 0u) {
        mhcm_prp_finish_body(scale, base, norm_w, out_norm, out_proj, scratch, cfg, tg, tid, tpg, grid);
        return;
    }
    mhcm_prp_nax_body<true, true, MhcNaxDevB>(hyper, y, post, comb, fn_w, scale, base, pre, norm_w, out_norm, out_proj, out_hyper, scratch, cfg, shm, ws_dummy, tg, tid);
}
kernel void mhcm_prp_f32(MHCM_PRP_ARGS) {
    threadgroup MhcNaxShm shm;
    threadgroup bfloat ws_buf[2u * 24u * 72u];
    mhcm_prp_nax_body<false, false, MhcNaxTgB>(hyper, y, post, comb, fn_w, scale, base, pre, norm_w, out_norm, out_proj, out_hyper, scratch, cfg, shm, ws_buf, tg, tid);
}
kernel void mhcm_prp_f32sk(MHCM_PRP_ARGS) {
    threadgroup MhcNaxShm shm;
    threadgroup bfloat ws_buf[2u * 24u * 72u];
    if (cfg.phase != 0u) {
        mhcm_prp_finish_body(scale, base, norm_w, out_norm, out_proj, scratch, cfg, tg, tid, tpg, grid);
        return;
    }
    mhcm_prp_nax_body<false, true, MhcNaxTgB>(hyper, y, post, comb, fn_w, scale, base, pre, norm_w, out_norm, out_proj, out_hyper, scratch, cfg, shm, ws_buf, tg, tid);
}
#endif
