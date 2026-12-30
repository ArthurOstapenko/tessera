// Fused elementwise and Blackwell NVFP4 or BF16 tiled pack.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "nvfp4_common.cuh"

#define NV4F_THREADS 256

#ifndef NV4F_KIND
#define NV4F_KIND 1
#endif
#ifndef NV4F_TRIPS
#define NV4F_TRIPS 7
#endif
#ifndef NV4F_HAS_POST
#define NV4F_HAS_POST 1
#endif
// PNA flags: bit0=post_p1, bit1=next_p1, bit2=write_resid.
#ifndef NV4F_FLAGS
#define NV4F_FLAGS 7
#endif
// BF16 mask: bit0=x, bit1=post_w, bit2=resid, bit3=next_w, bit4=out_resid.
#ifndef NV4F_BF_MASK
#define NV4F_BF_MASK 11
#endif

#if defined(TESSERA_CUDA)
using namespace tessera;

namespace {

TESSERA_FN float4 nv4f_ld_w4_f32_safe(const float* p) {
    return nv4_load_f32x4(p);
}

TESSERA_FN uint2 nv4f_ld_w4_bf16_safe(const u8* p) {
    if ((reinterpret_cast<u64>(p) & 7ull) == 0ull) {
        return __ldg(reinterpret_cast<const uint2*>(p));
    }
    const u16* h = reinterpret_cast<const u16*>(p);
    return make_uint2(
        u32(__ldg(h)) | (u32(__ldg(h + 1)) << 16u),
        u32(__ldg(h + 2)) | (u32(__ldg(h + 3)) << 16u));
}

TESSERA_FN float4 nv4f_u2_f4(uint2 v) {
    return make_float4(
        __uint_as_float(v.x << 16u), __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float(v.y << 16u), __uint_as_float(v.y & 0xFFFF0000u));
}

TESSERA_FN float4 nv4f_load4_dyn(const u8* base, u64 elem, bool bf) {
    if (bf) return nv4f_u2_f4(nv4_ld_cs_u2_safe(base + elem * 2ull));
    return nv4_ld_cs_f4_safe(reinterpret_cast<const float*>(base) + elem);
}

template <bool BF>
TESSERA_FN float4 nv4f_load4(const u8* base, u64 elem) {
    if constexpr (BF) return nv4f_u2_f4(nv4_ld_cs_u2_safe(base + elem * 2ull));
    else return nv4_ld_cs_f4_safe(reinterpret_cast<const float*>(base) + elem);
}

template <bool BF>
TESSERA_FN float4 nv4f_load4_w(const u8* base, u64 elem) {
    if constexpr (BF) return nv4f_u2_f4(nv4f_ld_w4_bf16_safe(base + elem * 2ull));
    else return nv4f_ld_w4_f32_safe(reinterpret_cast<const float*>(base) + elem);
}

template <bool BF>
TESSERA_FN void nv4f_store4_res(u8* base, u64 elem, float4 v) {
    if constexpr (BF) {
        u16* p = reinterpret_cast<u16*>(base) + elem;
        uint2 u = make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
        if ((reinterpret_cast<u64>(p) & 7ull) == 0ull) {
            asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(u.x), "r"(u.y));
        } else {
            p[0] = static_cast<u16>(u.x); p[1] = static_cast<u16>(u.x >> 16u);
            p[2] = static_cast<u16>(u.y); p[3] = static_cast<u16>(u.y >> 16u);
        }
    } else {
        float* p = reinterpret_cast<float*>(base) + elem;
        if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
        } else {
            p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
        }
    }
}

TESSERA_FN float nv4f_act(float g, bool sigmoid) {
    float s = 1.0f / (1.0f + expf(-g));
    return sigmoid ? s : (g * s);
}

template <bool P1>
TESSERA_FN float nv4f_scale(float v, float inv, float w) {
    float r = v * inv;
    if constexpr (P1) return r + r * w;
    else return r * w;
}

// Loads row, optionally runs post-norm+add, returns next inv-RMS.
template <bool B_BF, bool PW_BF, bool R_BF, bool O_BF, bool POST_P1, bool WRITE_RES>
TESSERA_FN float nv4f_norm_prepare(
    float4 vals[NV4F_TRIPS], const u8* branch, const u8* post_w,
    const u8* resid, u8* out_resid, u64 ro, u32 k,
    float post_eps, float next_eps, float* sm1, float* sm2, u32 warp, u32 lane) {
    float sq = 0.0f;
#pragma unroll
    for (u32 t = 0u; t < u32(NV4F_TRIPS); t++) {
        u32 s = warp + t * 8u;
        u32 col = (s << 7u) + (lane << 2u);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (col < k) {
            v = nv4f_load4<B_BF>(branch, ro + col);
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
        vals[t] = v;
    }
    float tot1 = nv4_block_sum8(sq, sm1, warp, lane);

#if NV4F_HAS_POST
    float inv1 = rsqrtf(tot1 / static_cast<float>(k) + post_eps);
    float sq2 = 0.0f;
#pragma unroll
    for (u32 t = 0u; t < u32(NV4F_TRIPS); t++) {
        u32 s = warp + t * 8u;
        u32 col = (s << 7u) + (lane << 2u);
        if (col < k) {
            float4 pw = nv4f_load4_w<PW_BF>(post_w, col);
            float4 rv = nv4f_load4<R_BF>(resid, ro + col);
            float4 b = vals[t];
            float4 o = make_float4(
                rv.x + nv4f_scale<POST_P1>(b.x, inv1, pw.x),
                rv.y + nv4f_scale<POST_P1>(b.y, inv1, pw.y),
                rv.z + nv4f_scale<POST_P1>(b.z, inv1, pw.z),
                rv.w + nv4f_scale<POST_P1>(b.w, inv1, pw.w));
            if constexpr (WRITE_RES) {
                nv4f_store4_res<O_BF>(out_resid, ro + col, o);
            }
            vals[t] = o;
            sq2 = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, fmaf(o.w, o.w, sq2))));
        }
    }
    return rsqrtf(nv4_block_sum8(sq2, sm2, warp, lane) / static_cast<float>(k) + next_eps);
#else
    (void)post_w; (void)resid; (void)out_resid; (void)post_eps; (void)sm2;
    return rsqrtf(tot1 / static_cast<float>(k) + next_eps);
#endif
}

} // namespace

// Kind 1: GLU -> static tiled FP4 pack.
#if NV4F_KIND == 1 && defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
extern "C" __global__ __launch_bounds__(NV4F_THREADS) void tessera_nvfp4_pack_glu_tiled(
    const u8* gate, const u8* val, u8* out, u32 m, u32 k, u32 flags, float scale) {
    u32 ns = (k + 127u) >> 7u;
    u32 m_blk = ((m + 255u) >> 8u) << 1u;
    u64 m_pad = u64(m_blk) << 7u;
    u64 warp_id = (u64(blockIdx.x) * 256ull + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    if (warp_id >= m_pad * ns) return;
    u32 row = static_cast<u32>(warp_id / ns);
    u32 s = static_cast<u32>(warp_id - u64(row) * ns);
    u32 by0 = row >> 7u, lr = row & 127u;
    u64 tile = u64(by0) * ns + s;
    u32* out_u32 = reinterpret_cast<u32*>(out);
    u64 c_off = tile * 2048ull + lr * 16u;
    u64 s_off = u64(m_blk) * ns * 2048ull + tile * 256ull + lr * 2u;
    if (row >= m) {
        if (lane < 16u) nv4_st_cs_u32(out_u32 + c_off + lane, 0u);
        if (lane < 2u) nv4_st_cs_u32(out_u32 + s_off + lane, 0u);
        return;
    }
    u32 col = (s << 7u) + (lane << 2u);
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col < k) {
        u64 elem = u64(row) * k + col;
        float4 g = nv4f_load4_dyn(gate, elem, (flags & 1u) != 0u);
        float4 v = nv4f_load4_dyn(val, elem, (flags & 2u) != 0u);
        bool sig = (flags & 4u) != 0u;
        a = make_float4(
            nv4f_act(g.x, sig) * v.x, nv4f_act(g.y, sig) * v.y,
            nv4f_act(g.z, sig) * v.z, nv4f_act(g.w, sig) * v.w);
    }
    __syncwarp();
    float inv6s = (scale > 0.0f) ? ((1.0f / 6.0f) / scale) : 0.0f;
    nv4_emit_fp4_tile(a, scale, inv6s, out_u32, c_off, s_off, lr, lane);
}
#endif

// Kind 2: GLU -> dynamic per-row tiled FP4 pack.
#if NV4F_KIND == 2 && defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
extern "C" __global__ __launch_bounds__(NV4F_THREADS) void tessera_nvfp4_pack_glu_dyn(
    const u8* gate, const u8* val, u8* out, u32 m, u32 k, u32 flags) {
    __shared__ float sm[8];
    u32 ns = (k + 127u) >> 7u;
    u32 m_blk = ((m + 255u) >> 8u) << 1u;
    u32 row = blockIdx.x;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (row >= (m_blk << 7u)) return;

    u32* out_u32 = reinterpret_cast<u32*>(out);
    u64 c_tiles = u64(m_blk) * ns * 2048ull;
    u64 s_tiles = u64(m_blk) * ns * 256ull;
    float* row_scales = reinterpret_cast<float*>(out_u32 + c_tiles + s_tiles);
    u32 by0 = row >> 7u, lr = row & 127u;

    if (row >= m) {
        nv4_zero_fp4_row(out_u32, c_tiles, row_scales, true, by0, lr, ns, row, tid, warp, lane);
        return;
    }

    u64 ro = u64(row) * k;
    bool g_bf = (flags & 1u) != 0u;
    bool v_bf = (flags & 2u) != 0u;
    bool sig  = (flags & 4u) != 0u;
    float4 vals[NV4F_TRIPS];
    float lmx = 0.0f;
#pragma unroll
    for (u32 t = 0u; t < u32(NV4F_TRIPS); t++) {
        u32 s = warp + t * 8u;
        u32 col = (s << 7u) + (lane << 2u);
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (col < k) {
            float4 g = nv4f_load4_dyn(gate, ro + col, g_bf);
            float4 v = nv4f_load4_dyn(val, ro + col, v_bf);
            a = make_float4(
                nv4f_act(g.x, sig) * v.x, nv4f_act(g.y, sig) * v.y,
                nv4f_act(g.z, sig) * v.z, nv4f_act(g.w, sig) * v.w);
            lmx = fmaxf(lmx, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
        }
        vals[t] = a;
    }
    float row_mx = nv4_block_max8(lmx, sm, warp, lane);
    float row_sc = (row_mx > 1e-26f) ? (row_mx * (1.0f / (6.0f * 448.0f))) : 0.0f;
    if (tid == 0u) row_scales[row] = row_sc;
    float inv6s = (row_sc > 0.0f) ? ((1.0f / 6.0f) / row_sc) : 0.0f;

#pragma unroll
    for (u32 t = 0u; t < u32(NV4F_TRIPS); t++) {
        u32 s = warp + t * 8u;
        if (s >= ns) continue;
        u64 tile = u64(by0) * ns + s;
        nv4_emit_fp4_tile(
            vals[t], row_sc, inv6s, out_u32,
            tile * 2048ull + lr * 16u, c_tiles + tile * 256ull + lr * 2u, lr, lane);
    }
}
#endif

// Kind 3: GLU -> 128x64 swizzled BF16 pack.
#if NV4F_KIND == 3
extern "C" __global__ __launch_bounds__(NV4F_THREADS) void tessera_nvfp4_pack_glu_bf16(
    const u8* gate, const u8* val, u8* out, u32 m, u32 k, u32 flags) {
    u32 nc = k >> 6u;
    u32 m_blk = (m + 127u) >> 7u;
    u64 m_pad = u64(m_blk) << 7u;
    u64 tid = u64(blockIdx.x) * 256ull + threadIdx.x;
    u64 row_c = tid >> 3u;
    u32 c16 = static_cast<u32>(tid) & 7u;
    if (row_c >= m_pad * nc) return;
    u32 row = static_cast<u32>(row_c / nc);
    u32 c = static_cast<u32>(row_c - u64(row) * nc);
    u32 by = row >> 7u, lr = row & 127u;
    u64 tile = u64(by) * nc + c;
    u32 sw = (c16 ^ (lr & 7u)) << 2u;
    uint4 pk = make_uint4(0u, 0u, 0u, 0u);
    if (row < m) {
        u64 elem = u64(row) * k + (u64(c) << 6u) + (u64(c16) << 3u);
        bool g_bf = (flags & 1u) != 0u;
        bool v_bf = (flags & 2u) != 0u;
        bool sig  = (flags & 4u) != 0u;
        float4 ga, gb, va, vb;
        if (g_bf) {
            uint4 gv = nv4_ld_cs_u4_safe(gate + elem * 2ull);
            ga = nv4f_u2_f4(make_uint2(gv.x, gv.y));
            gb = nv4f_u2_f4(make_uint2(gv.z, gv.w));
        } else {
            const float* gp = reinterpret_cast<const float*>(gate) + elem;
            ga = nv4_ld_cs_f4_safe(gp);
            gb = nv4_ld_cs_f4_safe(gp + 4u);
        }
        if (v_bf) {
            uint4 vv = nv4_ld_cs_u4_safe(val + elem * 2ull);
            va = nv4f_u2_f4(make_uint2(vv.x, vv.y));
            vb = nv4f_u2_f4(make_uint2(vv.z, vv.w));
        } else {
            const float* vp = reinterpret_cast<const float*>(val) + elem;
            va = nv4_ld_cs_f4_safe(vp);
            vb = nv4_ld_cs_f4_safe(vp + 4u);
        }
        pk = make_uint4(
            prim::to_bf16x2(nv4f_act(ga.x, sig) * va.x, nv4f_act(ga.y, sig) * va.y),
            prim::to_bf16x2(nv4f_act(ga.z, sig) * va.z, nv4f_act(ga.w, sig) * va.w),
            prim::to_bf16x2(nv4f_act(gb.x, sig) * vb.x, nv4f_act(gb.y, sig) * vb.y),
            prim::to_bf16x2(nv4f_act(gb.z, sig) * vb.z, nv4f_act(gb.w, sig) * vb.w));
    }
    u32* dst = reinterpret_cast<u32*>(out) + tile * 4096ull + u64(lr) * 32ull + sw;
    nv4_st_cs_u4(reinterpret_cast<uint4*>(dst), pk);
}
#endif

// Kind 4 & 5: PNA or RMSNorm -> tiled FP4 pack.
#if (NV4F_KIND == 4 || NV4F_KIND == 5) && defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#if NV4F_KIND == 4
extern "C" __global__ __launch_bounds__(NV4F_THREADS) void tessera_nvfp4_pack_pna_tiled(
    const u8* branch, const u8* post_w, const u8* resid, const u8* next_w,
    u8* out_pack, u8* out_resid, u32 m, u32 k, float post_eps, float next_eps, float scale) {
    constexpr bool DYN = false;
#else
extern "C" __global__ __launch_bounds__(NV4F_THREADS) void tessera_nvfp4_pack_pna_dyn(
    const u8* branch, const u8* post_w, const u8* resid, const u8* next_w,
    u8* out_pack, u8* out_resid, u32 m, u32 k, float post_eps, float next_eps) {
    constexpr bool DYN = true;
    const float scale = 0.0f;
#endif
    __shared__ float sm1[8];
#if NV4F_HAS_POST
    __shared__ float sm2[8];
    float* sm2_ptr = sm2;
#else
    float* sm2_ptr = nullptr;
#endif
#if NV4F_KIND == 5
    __shared__ float sm3[8];
#endif

    constexpr bool B_BF  = (NV4F_BF_MASK & 1u) != 0u;
    constexpr bool PW_BF = (NV4F_BF_MASK & 2u) != 0u;
    constexpr bool R_BF  = (NV4F_BF_MASK & 4u) != 0u;
    constexpr bool NW_BF = (NV4F_BF_MASK & 8u) != 0u;
    constexpr bool O_BF  = (NV4F_BF_MASK & 16u) != 0u;
    constexpr bool POST_P1   = (NV4F_FLAGS & 1u) != 0u;
    constexpr bool NEXT_P1   = (NV4F_FLAGS & 2u) != 0u;
    constexpr bool WRITE_RES = (NV4F_FLAGS & 4u) != 0u;

    u32 ns = (k + 127u) >> 7u;
    u32 m_blk = ((m + 255u) >> 8u) << 1u;
    u32 row = blockIdx.x;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (row >= (m_blk << 7u)) return;

    u32* out_u32 = reinterpret_cast<u32*>(out_pack);
    u64 c_tiles = u64(m_blk) * ns * 2048ull;
    u64 s_tiles = u64(m_blk) * ns * 256ull;
    float* row_scales = reinterpret_cast<float*>(out_u32 + c_tiles + s_tiles);
    u32 by0 = row >> 7u, lr = row & 127u;

    if (row >= m) {
        nv4_zero_fp4_row(out_u32, c_tiles, row_scales, DYN, by0, lr, ns, row, tid, warp, lane);
        return;
    }

    float4 vals[NV4F_TRIPS];
    float inv2 = nv4f_norm_prepare<B_BF, PW_BF, R_BF, O_BF, POST_P1, WRITE_RES>(
        vals, branch, post_w, resid, out_resid, u64(row) * k, k,
        post_eps, next_eps, sm1, sm2_ptr, warp, lane);

    float row_sc = scale;
    float inv6s = (scale > 0.0f) ? ((1.0f / 6.0f) / scale) : 0.0f;
#if NV4F_KIND == 5
    float lmx = 0.0f;
#pragma unroll
    for (u32 t = 0u; t < u32(NV4F_TRIPS); t++) {
        u32 s = warp + t * 8u;
        u32 col = (s << 7u) + (lane << 2u);
        if (col < k) {
            float4 nw = nv4f_load4_w<NW_BF>(next_w, col);
            float4 o = vals[t];
            float4 y = make_float4(
                nv4f_scale<NEXT_P1>(o.x, inv2, nw.x),
                nv4f_scale<NEXT_P1>(o.y, inv2, nw.y),
                nv4f_scale<NEXT_P1>(o.z, inv2, nw.z),
                nv4f_scale<NEXT_P1>(o.w, inv2, nw.w));
            vals[t] = y;
            lmx = fmaxf(lmx, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
        }
    }
    float row_mx = nv4_block_max8(lmx, sm3, warp, lane);
    row_sc = (row_mx > 1e-26f) ? (row_mx * (1.0f / (6.0f * 448.0f))) : 0.0f;
    if (tid == 0u) row_scales[row] = row_sc;
    inv6s = (row_sc > 0.0f) ? ((1.0f / 6.0f) / row_sc) : 0.0f;
#endif

#pragma unroll
    for (u32 t = 0u; t < u32(NV4F_TRIPS); t++) {
        u32 s = warp + t * 8u;
        if (s >= ns) continue;
        u32 col = (s << 7u) + (lane << 2u);
        float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (col < k) {
            if constexpr (DYN) {
                y = vals[t];
            } else {
                float4 nw = nv4f_load4_w<NW_BF>(next_w, col);
                float4 o = vals[t];
                y = make_float4(
                    nv4f_scale<NEXT_P1>(o.x, inv2, nw.x),
                    nv4f_scale<NEXT_P1>(o.y, inv2, nw.y),
                    nv4f_scale<NEXT_P1>(o.z, inv2, nw.z),
                    nv4f_scale<NEXT_P1>(o.w, inv2, nw.w));
            }
        }
        u64 tile = u64(by0) * ns + s;
        nv4_emit_fp4_tile(
            y, row_sc, inv6s, out_u32,
            tile * 2048ull + lr * 16u, c_tiles + tile * 256ull + lr * 2u, lr, lane);
    }
}
#endif

// Kind 6: PNA or RMSNorm -> 128x64 swizzled BF16 pack.
#if NV4F_KIND == 6
extern "C" __global__ __launch_bounds__(NV4F_THREADS) void tessera_nvfp4_pack_pna_bf16(
    const u8* branch, const u8* post_w, const u8* resid, const u8* next_w,
    u8* out_pack, u8* out_resid, u32 m, u32 k, float post_eps, float next_eps) {
    __shared__ float sm1[8];
#if NV4F_HAS_POST
    __shared__ float sm2[8];
    float* sm2_ptr = sm2;
#else
    float* sm2_ptr = nullptr;
#endif

    constexpr bool B_BF  = (NV4F_BF_MASK & 1u) != 0u;
    constexpr bool PW_BF = (NV4F_BF_MASK & 2u) != 0u;
    constexpr bool R_BF  = (NV4F_BF_MASK & 4u) != 0u;
    constexpr bool NW_BF = (NV4F_BF_MASK & 8u) != 0u;
    constexpr bool O_BF  = (NV4F_BF_MASK & 16u) != 0u;
    constexpr bool POST_P1   = (NV4F_FLAGS & 1u) != 0u;
    constexpr bool NEXT_P1   = (NV4F_FLAGS & 2u) != 0u;
    constexpr bool WRITE_RES = (NV4F_FLAGS & 4u) != 0u;

    u32 nc = k >> 6u;
    u32 ns = (k + 127u) >> 7u;
    u32 m_blk = (m + 127u) >> 7u;
    u32 row = blockIdx.x;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (row >= (m_blk << 7u)) return;

    u32 by = row >> 7u, lr = row & 127u;
    u32* out_u32 = reinterpret_cast<u32*>(out_pack);
    if (row >= m) {
        for (u32 c = warp; c < nc; c += 8u) {
            u64 tile = u64(by) * nc + c;
            if (lane < 8u) {
                nv4_st_cs_u4(
                    reinterpret_cast<uint4*>(out_u32 + tile * 4096ull + u64(lr) * 32ull + (lane << 2u)),
                    make_uint4(0u, 0u, 0u, 0u));
            }
        }
        return;
    }

    float4 vals[NV4F_TRIPS];
    float inv2 = nv4f_norm_prepare<B_BF, PW_BF, R_BF, O_BF, POST_P1, WRITE_RES>(
        vals, branch, post_w, resid, out_resid, u64(row) * k, k,
        post_eps, next_eps, sm1, sm2_ptr, warp, lane);

#pragma unroll
    for (u32 t = 0u; t < u32(NV4F_TRIPS); t++) {
        u32 s = warp + t * 8u;
        if (s >= ns) continue;
        u32 col = (s << 7u) + (lane << 2u);
        u32 p0 = 0u, p1 = 0u;
        if (col < k) {
            float4 nw = nv4f_load4_w<NW_BF>(next_w, col);
            float4 o = vals[t];
            p0 = prim::to_bf16x2(
                nv4f_scale<NEXT_P1>(o.x, inv2, nw.x),
                nv4f_scale<NEXT_P1>(o.y, inv2, nw.y));
            p1 = prim::to_bf16x2(
                nv4f_scale<NEXT_P1>(o.z, inv2, nw.z),
                nv4f_scale<NEXT_P1>(o.w, inv2, nw.w));
        }
        u32 p2 = __shfl_down_sync(0xffffffffu, p0, 1u);
        u32 p3 = __shfl_down_sync(0xffffffffu, p1, 1u);
        if ((lane & 1u) == 0u && col < k) {
            u32 c = (s << 1u) + (lane >> 4u);
            u32 c16 = (lane & 15u) >> 1u;
            u64 tile = u64(by) * nc + c;
            u32 sw = (c16 ^ (lr & 7u)) << 2u;
            nv4_st_cs_u4(
                reinterpret_cast<uint4*>(out_u32 + tile * 4096ull + u64(lr) * 32ull + sw),
                make_uint4(p0, p1, p2, p3));
        }
    }
}
#endif
#endif
