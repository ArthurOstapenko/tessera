// Fused 4-stream mHC CUDA kernels.

#include <tessera/1/core>
#include <tessera/1/mma>

using namespace tessera;

#if defined(TESSERA_CUDA)

#if defined(MHC_SINKHORN_MIN_BLOCKS)
#define MHC_SINKHORN_BOUNDS __launch_bounds__(MHC_SINKHORN_THREADS, MHC_SINKHORN_MIN_BLOCKS)
#else
#define MHC_SINKHORN_BOUNDS __launch_bounds__(MHC_SINKHORN_THREADS)
#endif
#if defined(MHC_MIX_MIN_BLOCKS)
#define MHC_MIX_BOUNDS __launch_bounds__(MHC_MIX_THREADS, MHC_MIX_MIN_BLOCKS)
#define MHC_POST_BOUNDS __launch_bounds__(MHC_POST_THREADS, MHC_MIX_MIN_BLOCKS)
#define MHC_PRE_BOUNDS __launch_bounds__(MHC_PRE_THREADS, (MHC_MIX_MIN_BLOCKS > 3 ? 3 : MHC_MIX_MIN_BLOCKS))
#else
#define MHC_MIX_BOUNDS __launch_bounds__(MHC_MIX_THREADS)
#define MHC_POST_BOUNDS __launch_bounds__(MHC_POST_THREADS)
#define MHC_PRE_BOUNDS __launch_bounds__(MHC_PRE_THREADS)
#endif

namespace {
TESSERA_FN float mhc_load_f(const void* p, u64 idx, u32 bf16) {
    return (bf16 != 0u) ? __uint_as_float(u32(static_cast<const u16*>(p)[idx]) << 16u)
                        : static_cast<const float*>(p)[idx];
}
TESSERA_FN void mhc_store_f(void* p, u64 idx, float v, u32 bf16) {
    if (bf16 != 0u) static_cast<u16*>(p)[idx] = mma::f32_to_bf16(v);
    else static_cast<float*>(p)[idx] = v;
}
TESSERA_FN float4 mhc_u2_f4(u32 a, u32 b) {
    return make_float4(__uint_as_float(a << 16u), __uint_as_float(a & 0xFFFF0000u), __uint_as_float(b << 16u), __uint_as_float(b & 0xFFFF0000u));
}
TESSERA_FN uint2 mhc_f4_u2(float4 v) { return make_uint2(mma::f32x2_to_bf16x2(v.x, v.y), mma::f32x2_to_bf16x2(v.z, v.w)); }
TESSERA_FN float4 mhc_load4(const void* p, u64 idx, u32 bf16) {
    if (bf16 == 0u) return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + idx);
    uint2 v = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + idx);
    return mhc_u2_f4(v.x, v.y);
}
TESSERA_FN void mhc_store4(void* p, u64 idx, float4 v, u32 bf16) {
    if (bf16 != 0u) *reinterpret_cast<uint2*>(static_cast<u16*>(p) + idx) = mhc_f4_u2(v);
    else *reinterpret_cast<float4*>(static_cast<float*>(p) + idx) = v;
}
TESSERA_FN float mhc_sig(float z) { return 1.0f / (1.0f + __expf(-z)); }
TESSERA_FN float4 mhc_lin4(float4 h0, float4 h1, float4 h2, float4 h3, float p0, float p1, float p2, float p3) {
    return make_float4(fmaf(p0, h0.x, fmaf(p1, h1.x, fmaf(p2, h2.x, p3 * h3.x))), fmaf(p0, h0.y, fmaf(p1, h1.y, fmaf(p2, h2.y, p3 * h3.y))),
                       fmaf(p0, h0.z, fmaf(p1, h1.z, fmaf(p2, h2.z, p3 * h3.z))), fmaf(p0, h0.w, fmaf(p1, h1.w, fmaf(p2, h2.w, p3 * h3.w))));
}
TESSERA_FN float4 mhc_mix4(const void* hyper, u64 hb, u64 dim, u32 h_b, float p0, float p1, float p2, float p3) {
    return mhc_lin4(mhc_load4(hyper, hb, h_b), mhc_load4(hyper, hb + dim, h_b), mhc_load4(hyper, hb + 2ull * dim, h_b), mhc_load4(hyper, hb + 3ull * dim, h_b), p0, p1, p2, p3);
}
TESSERA_FN float mhc_sinkhorn_16(float v, u32 iters, float eps) {
    float mx = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1u)); mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2u));
    float e = __expf(v - mx);
    float s = e + __shfl_xor_sync(0xFFFFFFFFu, e, 1u); s += __shfl_xor_sync(0xFFFFFFFFu, s, 2u); v = (e / s) + eps;
    float cs = v + __shfl_xor_sync(0xFFFFFFFFu, v, 4u); cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8u); v /= (cs + eps);
    for (u32 it = 1u; it < iters; it++) {
        float rs = v + __shfl_xor_sync(0xFFFFFFFFu, v, 1u); rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2u); v /= (rs + eps);
        float cs2 = v + __shfl_xor_sync(0xFFFFFFFFu, v, 4u); cs2 += __shfl_xor_sync(0xFFFFFFFFu, cs2, 8u); v /= (cs2 + eps);
    }
    return v;
}
TESSERA_FN float mhc_block_rsqrt(float ss, u32 tid, u32 dim, float eps, float* sm) {
    for (u32 o = 16u; o > 0u; o >>= 1u) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
    if ((tid & 31u) == 0u) sm[tid >> 5u] = ss;
    __syncthreads();
    if (tid < 16u) {
        float v = sm[tid]; v += __shfl_xor_sync(0xFFFFu, v, 8u); v += __shfl_xor_sync(0xFFFFu, v, 4u);
        v += __shfl_xor_sync(0xFFFFu, v, 2u); v += __shfl_xor_sync(0xFFFFu, v, 1u);
        if (tid == 0u) sm[0] = rsqrtf(v / float(dim) + eps);
    }
    __syncthreads();
    return sm[0];
}
TESSERA_FN void mhc_store_norm4(void* out, const void* gain, u64 row_o, u64 off, float4 v, float inv, u32 g_b, u32 o_b) {
    float4 g = mhc_load4(gain, off, g_b);
    mhc_store4(out, row_o + off, make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w), o_b);
}

}  // namespace

// 16 lanes per row, optional strided slice.
extern "C" __global__ MHC_SINKHORN_BOUNDS void tessera_mhc_sinkhorn(
    const void* src, void* dst, u32 rows, u32 iters, float eps, u32 stride, u32 off, u32 mask) {
    TESSERA_PDL();
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 8u + (tid >> 4u);
    u32 local = tid & 15u, r = local >> 2u, c = local & 3u;
    u32 in_b = mask & 1u, out_b = (mask >> 1u) & 1u;
    float v = (row < rows) ? mhc_load_f(src, u64(row) * u64(stride) + u64(off) + local, in_b) : 0.0f;
    v = mhc_sinkhorn_16(v, iters, eps);
    if (row < rows) mhc_store_f(dst, u64(row) * 16ull + u64(c * 4u + r), v, out_b);
}

// Vectorized 4-stream post-mix with fused sigmoid and Sinkhorn.
extern "C" __global__ MHC_POST_BOUNDS void tessera_mhc_post_mix(
    const void* hyper, const void* y, const void* post, const void* comb_t, void* out,
    u32 rows, u32 dim, float scale, u32 fused, u32 sh_iters, float sh_eps, u32 sh_stride,
    u32 sh_off, u32 mask) {
    TESSERA_PDL();
    __shared__ float sm_c[16], sm_p[4];
    u32 tid = threadIdx.x;
    u32 hb_f = mask & 1u, yb = (mask >> 1u) & 1u, pb = (mask >> 2u) & 1u, cb = (mask >> 3u) & 1u, ob = (mask >> 4u) & 1u;
    bool vec8 = (hb_f & yb & ob) != 0u && (dim & 7u) == 0u;
    u32 cnt = vec8 ? (dim >> 3u) : (dim >> 2u);
    u32 bpr = (cnt + 63u) >> 6u;
    u32 row = blockIdx.x / bpr, blk = blockIdx.x - row * bpr;
    if (row >= rows) return;

    if (tid < 32u) {
        if (sh_iters > 0u) {
            float v = (tid < 16u) ? mhc_load_f(comb_t, u64(row) * u64(sh_stride) + u64(sh_off) + tid, cb) : 0.0f;
            v = mhc_sinkhorn_16(v, sh_iters, sh_eps);
            if (tid < 16u) sm_c[(tid & 3u) * 4u + (tid >> 2u)] = v;
        } else if (tid < 16u) {
            sm_c[tid] = mhc_load_f(comb_t, u64(row) * 16ull + tid, cb);
        }
        if (tid >= 16u && tid < 20u) {
            u32 pi = tid - 16u;
            u64 p_base = (fused != 0u) ? (u64(row) * 24ull + 4ull) : (u64(row) * 4ull);
            float pv = mhc_load_f(post, p_base + pi, pb);
            sm_p[pi] = (fused != 0u) ? (scale * mhc_sig(pv)) : pv;
        }
    }
    __syncthreads();

    u32 j = blk * 64u + tid;
    if (j >= cnt) return;
    if (vec8) {
        u32 d8 = j << 3u;
        const u16* hp = static_cast<const u16*>(hyper) + u64(row) * 4ull * u64(dim) + u64(d8);
        u16* op = static_cast<u16*>(out) + u64(row) * 4ull * u64(dim) + u64(d8);
        uint4 yu = *reinterpret_cast<const uint4*>(static_cast<const u16*>(y) + u64(row) * u64(dim) + u64(d8));
        uint4 h0 = *reinterpret_cast<const uint4*>(hp), h1 = *reinterpret_cast<const uint4*>(hp + dim);
        uint4 h2 = *reinterpret_cast<const uint4*>(hp + 2ull * dim), h3 = *reinterpret_cast<const uint4*>(hp + 3ull * dim);
        float4 yl = mhc_u2_f4(yu.x, yu.y), yh = mhc_u2_f4(yu.z, yu.w);
        float4 h0l = mhc_u2_f4(h0.x, h0.y), h1l = mhc_u2_f4(h1.x, h1.y);
        float4 h2l = mhc_u2_f4(h2.x, h2.y), h3l = mhc_u2_f4(h3.x, h3.y);
        float4 h0h = mhc_u2_f4(h0.z, h0.w), h1h = mhc_u2_f4(h1.z, h1.w);
        float4 h2h = mhc_u2_f4(h2.z, h2.w), h3h = mhc_u2_f4(h3.z, h3.w);
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            float pi = sm_p[i], c0 = sm_c[i * 4u], c1 = sm_c[i * 4u + 1u], c2 = sm_c[i * 4u + 2u], c3 = sm_c[i * 4u + 3u];
            float4 ol = mhc_lin4(h0l, h1l, h2l, h3l, c0, c1, c2, c3);
            ol = make_float4(fmaf(pi, yl.x, ol.x), fmaf(pi, yl.y, ol.y), fmaf(pi, yl.z, ol.z), fmaf(pi, yl.w, ol.w));
            float4 oh = mhc_lin4(h0h, h1h, h2h, h3h, c0, c1, c2, c3);
            oh = make_float4(fmaf(pi, yh.x, oh.x), fmaf(pi, yh.y, oh.y), fmaf(pi, yh.z, oh.z), fmaf(pi, yh.w, oh.w));
            uint2 lo = mhc_f4_u2(ol), hi = mhc_f4_u2(oh);
            *reinterpret_cast<uint4*>(op + u64(i) * u64(dim)) = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
    } else {
        u32 d4 = j << 2u;
        float4 yv = mhc_load4(y, u64(row) * u64(dim) + u64(d4), yb);
        u64 hb = u64(row) * 4ull * u64(dim) + u64(d4);
        float4 h0 = mhc_load4(hyper, hb + 0ull * u64(dim), hb_f), h1 = mhc_load4(hyper, hb + 1ull * u64(dim), hb_f);
        float4 h2 = mhc_load4(hyper, hb + 2ull * u64(dim), hb_f), h3 = mhc_load4(hyper, hb + 3ull * u64(dim), hb_f);
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            float pi = sm_p[i];
            float4 o = mhc_lin4(h0, h1, h2, h3, sm_c[i * 4u], sm_c[i * 4u + 1u], sm_c[i * 4u + 2u], sm_c[i * 4u + 3u]);
            o = make_float4(fmaf(pi, yv.x, o.x), fmaf(pi, yv.y, o.y), fmaf(pi, yv.z, o.z), fmaf(pi, yv.w, o.w));
            mhc_store4(out, hb + u64(i) * u64(dim), o, ob);
        }
    }
}

// Fused mHC projection scale and bias kernel.
extern "C" __global__ MHC_MIX_BOUNDS void tessera_mhc_scale_bias(
    const void* proj, const void* scale, const void* base, void* out, u32 rows, u32 mask) {
    TESSERA_PDL();
    u64 idx = u64(blockIdx.x) * 256ull + u64(threadIdx.x);
    if (idx >= u64(rows) * 24ull) return;
    u32 col = u32(idx % 24ull), si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
    float v = fmaf(mhc_load_f(proj, idx, mask & 1u), mhc_load_f(scale, u64(si), (mask >> 1u) & 1u),
                   mhc_load_f(base, u64(col), (mask >> 2u) & 1u));
    mhc_store_f(out, idx, v, (mask >> 3u) & 1u);
}

// Fused mHC pre-mix with sigmoid and shift.
extern "C" __global__ MHC_MIX_BOUNDS void tessera_mhc_pre_mix(
    const void* hyper, const void* scaled, void* out, u32 rows, u32 dim, float hc_eps, u32 stride, u32 mask) {
    TESSERA_PDL();
    u32 d4_cnt = dim >> 2u;
    u64 idx = u64(blockIdx.x) * 256ull + u64(threadIdx.x);
    if (idx >= u64(rows) * u64(d4_cnt)) return;
    u32 row = u32(idx / d4_cnt), d4 = u32(idx - u64(row) * d4_cnt) << 2u;
    u32 hb = mask & 1u, sb_f = (mask >> 1u) & 1u, ob = (mask >> 3u) & 1u;
    u64 sb = u64(row) * u64(stride);
    float p0 = mhc_sig(mhc_load_f(scaled, sb + 0u, sb_f)) + hc_eps, p1 = mhc_sig(mhc_load_f(scaled, sb + 1u, sb_f)) + hc_eps;
    float p2 = mhc_sig(mhc_load_f(scaled, sb + 2u, sb_f)) + hc_eps, p3 = mhc_sig(mhc_load_f(scaled, sb + 3u, sb_f)) + hc_eps;
    float4 v = mhc_mix4(hyper, u64(row) * 4ull * u64(dim) + u64(d4), u64(dim), hb, p0, p1, p2, p3);
    mhc_store4(out, u64(row) * u64(dim) + u64(d4), v, ob);
}

// 512-thread fused mHC pre-mix and weighted RMS norm.
extern "C" __global__ MHC_PRE_BOUNDS void tessera_mhc_pre_norm(
    const void* hyper, const void* scaled, const void* gain, void* out,
    u32 rows, u32 dim, float hc_eps, float norm_eps, u32 stride, u32 mask) {
    TESSERA_PDL();
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x, d4_cnt = dim >> 2u;
    u32 hb = mask & 1u, sb_f = (mask >> 1u) & 1u, gb = (mask >> 2u) & 1u, ob = (mask >> 3u) & 1u;
    u64 sb = u64(row) * u64(stride), row_h = u64(row) * 4ull * u64(dim), row_o = u64(row) * u64(dim);
    float p0 = mhc_sig(mhc_load_f(scaled, sb + 0u, sb_f)) + hc_eps, p1 = mhc_sig(mhc_load_f(scaled, sb + 1u, sb_f)) + hc_eps;
    float p2 = mhc_sig(mhc_load_f(scaled, sb + 2u, sb_f)) + hc_eps, p3 = mhc_sig(mhc_load_f(scaled, sb + 3u, sb_f)) + hc_eps;
    __shared__ float sm[16];
    float ss = 0.0f;

    if ((hb & gb & ob) != 0u && (dim & 7u) == 0u && dim <= 4096u) {
        u32 off = tid << 3u;
        float4 vl = make_float4(0.0f, 0.0f, 0.0f, 0.0f), vh = vl;
        if (off < dim) {
            const u16* hp = static_cast<const u16*>(hyper) + row_h + u64(off);
            uint4 h0 = *reinterpret_cast<const uint4*>(hp), h1 = *reinterpret_cast<const uint4*>(hp + dim);
            uint4 h2 = *reinterpret_cast<const uint4*>(hp + 2ull * dim), h3 = *reinterpret_cast<const uint4*>(hp + 3ull * dim);
            vl = mhc_lin4(mhc_u2_f4(h0.x, h0.y), mhc_u2_f4(h1.x, h1.y), mhc_u2_f4(h2.x, h2.y), mhc_u2_f4(h3.x, h3.y), p0, p1, p2, p3);
            vh = mhc_lin4(mhc_u2_f4(h0.z, h0.w), mhc_u2_f4(h1.z, h1.w), mhc_u2_f4(h2.z, h2.w), mhc_u2_f4(h3.z, h3.w), p0, p1, p2, p3);
            ss = vl.x*vl.x + vl.y*vl.y + vl.z*vl.z + vl.w*vl.w + vh.x*vh.x + vh.y*vh.y + vh.z*vh.z + vh.w*vh.w;
        }
        float inv = mhc_block_rsqrt(ss, tid, dim, norm_eps, sm);
        if (off < dim) {
            uint4 gu = *reinterpret_cast<const uint4*>(static_cast<const u16*>(gain) + off);
            float4 gl = mhc_u2_f4(gu.x, gu.y), gh = mhc_u2_f4(gu.z, gu.w);
            uint2 lo = mhc_f4_u2(make_float4(vl.x*inv*gl.x, vl.y*inv*gl.y, vl.z*inv*gl.z, vl.w*inv*gl.w));
            uint2 hi = mhc_f4_u2(make_float4(vh.x*inv*gh.x, vh.y*inv*gh.y, vh.z*inv*gh.z, vh.w*inv*gh.w));
            *reinterpret_cast<uint4*>(static_cast<u16*>(out) + row_o + off) = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
    } else if (d4_cnt <= 1024u) {
        float4 c0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), c1 = c0;
        u32 j0 = tid, j1 = tid + 512u;
        if (j0 < d4_cnt) { c0 = mhc_mix4(hyper, row_h + u64(j0 << 2u), u64(dim), hb, p0, p1, p2, p3); ss += c0.x*c0.x + c0.y*c0.y + c0.z*c0.z + c0.w*c0.w; }
        if (j1 < d4_cnt) { c1 = mhc_mix4(hyper, row_h + u64(j1 << 2u), u64(dim), hb, p0, p1, p2, p3); ss += c1.x*c1.x + c1.y*c1.y + c1.z*c1.z + c1.w*c1.w; }
        float inv = mhc_block_rsqrt(ss, tid, dim, norm_eps, sm);
        if (j0 < d4_cnt) mhc_store_norm4(out, gain, row_o, u64(j0 << 2u), c0, inv, gb, ob);
        if (j1 < d4_cnt) mhc_store_norm4(out, gain, row_o, u64(j1 << 2u), c1, inv, gb, ob);
    } else {
        for (u32 j = tid; j < d4_cnt; j += 512u) {
            float4 v = mhc_mix4(hyper, row_h + u64(j << 2u), u64(dim), hb, p0, p1, p2, p3);
            ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
        }
        float inv = mhc_block_rsqrt(ss, tid, dim, norm_eps, sm);
        for (u32 j = tid; j < d4_cnt; j += 512u) {
            u64 off = u64(j << 2u);
            mhc_store_norm4(out, gain, row_o, off, mhc_mix4(hyper, row_h + off, u64(dim), hb, p0, p1, p2, p3), inv, gb, ob);
        }
    }
}

#endif
