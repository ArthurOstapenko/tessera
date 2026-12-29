// Shared helpers for CUDA BF16 and FP8 ragged prefill.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "kv_rot.cuh"
using namespace tessera;
#if defined(TESSERA_CUDA)
namespace {
#ifndef CS_ROT_OUT
#define CS_ROT_OUT 0
#endif
constexpr u32 CS_WARPS = 4u, CS_BQ = CS_WARPS * 16u, CS_THREADS = CS_WARPS * TESSERA_LANES;
#ifdef CS_NO_REL
constexpr bool CS_HAS_REL = false;
#else
constexpr bool CS_HAS_REL = true;
#endif
#ifdef CS_NO_BIAS
constexpr bool CS_HAS_BIAS = false;
#else
constexpr bool CS_HAS_BIAS = true;
#endif
template <u32 D, bool USE_FP8>
constexpr u32 CS_BK_V = (D >= 256u) ? (USE_FP8 ? 64u : 16u) : 64u;
constexpr u32 CS_RD = 16u, CS_NONE = 0xffffffffu;
constexpr float CS_FLOOR = -1e30f, CS_CUT = -1e20f, CS_LOG2E = 1.4426950408889634f;
// Native QMMA FP8 exists on sm_89 and sm_120+.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
#define CS_FP8_MMA 1
constexpr bool CS_HAVE_FP8 = true;
#ifndef CS_FP8_MIN_BLOCKS
#define CS_FP8_MIN_BLOCKS 3
#define CS_FP8_128_MIN_BLOCKS 3
#else
#define CS_FP8_128_MIN_BLOCKS ((CS_FP8_MIN_BLOCKS) > 3 ? 3 : (CS_FP8_MIN_BLOCKS))
#endif
#else
#define CS_FP8_MMA 0
constexpr bool CS_HAVE_FP8 = false;
#ifndef CS_FP8_MIN_BLOCKS
#define CS_FP8_MIN_BLOCKS 2
#elif CS_FP8_MIN_BLOCKS > 2
#undef CS_FP8_MIN_BLOCKS
#define CS_FP8_MIN_BLOCKS 2
#endif
#define CS_FP8_128_MIN_BLOCKS CS_FP8_MIN_BLOCKS
#endif
#ifndef CS_MIN_BLOCKS
#define CS_MIN_BLOCKS 2
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(CS_NO_REL) && defined(CS_NO_BIAS)
#define CS_BF16_128_MIN_BLOCKS 3
#else
#define CS_BF16_128_MIN_BLOCKS 2
#endif
#else
#define CS_BF16_128_MIN_BLOCKS CS_MIN_BLOCKS
#endif
// D=256 native FP8 matches sm_120+ mxfp8_tile.
#if TESSERA_HAS_MXFP8_MMA()
constexpr bool CS_HAVE_FP8_256 = true;
#else
constexpr bool CS_HAVE_FP8_256 = false;
#endif
template <bool FP8> struct CsKvElem { using type = u16; };
template <> struct CsKvElem<true> { using type = u8; };
TESSERA_FN float cs_exp2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
TESSERA_FN float cs_exp2v(float x) { float y; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
TESSERA_FN u32 cs_pack_bf16(float lo, float hi) { return mma::f32x2_to_bf16x2(lo, hi); }
TESSERA_FN u32 cs_pack_mma(float lo, float hi) {
#if TESSERA_HAS_BF16()
    return mma::f32x2_to_bf16x2(lo, hi);
#else
    return prim::to_fp16x2(lo, hi);
#endif
}
TESSERA_FN float2 cs_load_q2(const float* p) { return *reinterpret_cast<const float2*>(p); }
TESSERA_FN float2 cs_load_q2(const u16* p) { u32 h = *reinterpret_cast<const u32*>(p); return make_float2(__uint_as_float(h << 16u), __uint_as_float(h & 0xffff0000u)); }
TESSERA_FN float4 cs_load_q4(const float* p) { return *reinterpret_cast<const float4*>(p); }
TESSERA_FN float4 cs_load_q4(const u16* p) { uint2 h = *reinterpret_cast<const uint2*>(p); return make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xffff0000u), __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xffff0000u)); }
TESSERA_FN void cs_store_out2(float* p, float a, float b) { *reinterpret_cast<float2*>(p) = make_float2(a, b); }
TESSERA_FN void cs_store_out2(u16* p, float a, float b) { *reinterpret_cast<u32*>(p) = cs_pack_bf16(a, b); }
TESSERA_FN void cs_store_out4(float* p, float a, float b, float c, float d) { *reinterpret_cast<float4*>(p) = make_float4(a, b, c, d); }
TESSERA_FN void cs_store_out4(u16* p, float a, float b, float c, float d) { *reinterpret_cast<uint2*>(p) = make_uint2(cs_pack_bf16(a, b), cs_pack_bf16(c, d)); }
TESSERA_FN u32 cs_e4m3x2(float lo, float hi) {
#if CS_FP8_MMA
    u16 out; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi)); return out;
#else
    (void)lo; (void)hi; return 0u;
#endif
}
TESSERA_FN u32 cs_pack_e4m3x4(float a, float b, float c, float d) { return cs_e4m3x2(a, b) | (cs_e4m3x2(c, d) << 16u); }
TESSERA_FN void cs_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) { mma::mma_staged_m16n8k16(d, a, b); }
TESSERA_FN void cs_mma_fp8(float d[4], const u32 a[4], const u32 b[2]) {
#if CS_FP8_MMA
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)d; (void)a; (void)b;
#endif
}
TESSERA_FN void cs_fp8_mmav(float d[4], const u32 a[4], const u32 b[2]) {
#if CS_FP8_MMA
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)d; (void)a; (void)b;
#endif
}
TESSERA_FN void cs_ldm_x4(u32 d[4], const void* s) { mma::ldmatrix_x4(d, s); }
TESSERA_FN void cs_ldm_x4_t(u32 d[4], const void* s) { mma::ldmatrix_x4_trans(d, s); }
TESSERA_FN void cs_cp_async(void* dst, const void* src, u32 bytes) {
#if TESSERA_HAS_ASYNC_COPY()
    u32 a = u32(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(src), "r"(bytes) : "memory");
#else
    uint4 v = bytes ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(dst) = make_uint4(mma::bf16x2_to_f16x2(v.x), mma::bf16x2_to_f16x2(v.y), mma::bf16x2_to_f16x2(v.z), mma::bf16x2_to_f16x2(v.w));
#endif
}
TESSERA_FN void cs_cp_async16(void* dst, const void* src) { cs_cp_async(dst, src, 16u); }
TESSERA_FN void cs_cp_commit() {
#if TESSERA_HAS_ASYNC_COPY()
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
TESSERA_FN void cs_cp_wait() {
#if TESSERA_HAS_ASYNC_COPY()
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}
template <int N>
TESSERA_FN void cs_wait_n() {
#if TESSERA_HAS_ASYNC_COPY()
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}
TESSERA_FN u32 cs_swiz(u32 row, u32 col) { return col ^ ((row & 7u) << 3u); }
template <u32 D> TESSERA_FN u32 cs_swiz8(u32 row, u32 col) { return col ^ ((row & ((D >> 4u) - 1u)) << 4u); }
TESSERA_FN float cs_row_max4(float v) { v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1)); return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2)); }
TESSERA_FN float cs_row_sum4(float v) { v += __shfl_xor_sync(0xffffffffu, v, 1); return v + __shfl_xor_sync(0xffffffffu, v, 2); }
TESSERA_FN u64 cs_kept_row(u32 slot, u32 pos, u32 mode, u32 param, u32 pshift, u32 pmask, const u32* table, bool& is_host) {
    is_host = false;
    if (mode == 0u) return u64(slot) * param + pos;
    if (mode == 1u) return u64(slot) * param + (pos % param);
    u32 e = table[u64(slot) * param + (pos >> pshift)]; is_host = (e >> 30u) != 0u;
    return (u64(e & 0x3fffffffu) << pshift) | u64(pos & pmask);
}
TESSERA_FN bool cs_fast_row0(u32 slot, u32 k0, u32 bk, u32 ring_k0, u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask, const u32* page_table, u64& r0_out) {
    if (kept_mode == 0u) { r0_out = u64(slot) * kept_param + k0; return true; }
    if (kept_mode == 1u && kept_param >= bk && ring_k0 + bk <= kept_param) { r0_out = u64(slot) * kept_param + ring_k0; return true; }
    if (kept_mode == 2u && ((k0 & page_mask) + bk <= page_mask + 1u)) {
        u32 e = page_table[u64(slot) * kept_param + (k0 >> page_shift)];
        if ((e >> 30u) != 0u) return false;
        r0_out = (u64(e & 0x3fffffffu) << page_shift) | u64(k0 & page_mask); return true;
    }
    return false;
}
template <u32 KV_FMT> TESSERA_FN uint4 cs_load8_bf16(const u8* buf, u64 off) {
    if constexpr (KV_FMT == 1u) {
        uint4 v = *reinterpret_cast<const uint4*>(buf + (off << 1u));
#if TESSERA_HAS_BF16()
        return v;
#else
        return make_uint4(mma::bf16x2_to_f16x2(v.x), mma::bf16x2_to_f16x2(v.y), mma::bf16x2_to_f16x2(v.z), mma::bf16x2_to_f16x2(v.w));
#endif
    }
    if constexpr (KV_FMT == 2u) {
        uint2 raw = *reinterpret_cast<const uint2*>(buf + off);
#if TESSERA_HAS_BF16()
        float4 lo = prim::from_e4m3x4(raw.x), hi = prim::from_e4m3x4(raw.y);
        return make_uint4(cs_pack_mma(lo.x, lo.y), cs_pack_mma(lo.z, lo.w), cs_pack_mma(hi.x, hi.y), cs_pack_mma(hi.z, hi.w));
#else
        return make_uint4(mma::e4m3x2_to_f16x2(u16(raw.x)), mma::e4m3x2_to_f16x2(u16(raw.x >> 16u)), mma::e4m3x2_to_f16x2(u16(raw.y)), mma::e4m3x2_to_f16x2(u16(raw.y >> 16u)));
#endif
    }
    if constexpr (KV_FMT == 3u) {
        const u8* p = buf + (off >> 5u) * 18ull;
        float sc = prim::from_fp16(*reinterpret_cast<const u16*>(p));
        u32 bo = 2u + (static_cast<u32>(off & 31u) >> 1u);
        u16 w0 = *reinterpret_cast<const u16*>(p + bo);
        u16 w1 = *reinterpret_cast<const u16*>(p + bo + 2u);
        return make_uint4(
            cs_pack_mma(float(int(w0 & 0xfu) - 8) * sc, float(int((w0 >> 4u) & 0xfu) - 8) * sc),
            cs_pack_mma(float(int((w0 >> 8u) & 0xfu) - 8) * sc, float(int(w0 >> 12u) - 8) * sc),
            cs_pack_mma(float(int(w1 & 0xfu) - 8) * sc, float(int((w1 >> 4u) & 0xfu) - 8) * sc),
            cs_pack_mma(float(int((w1 >> 8u) & 0xfu) - 8) * sc, float(int(w1 >> 12u) - 8) * sc));
    }
    if constexpr (KV_FMT == 4u) {
        float4 lo = prim::load_nvfp4x4(buf, off), hi = prim::load_nvfp4x4(buf, off + 4ull);
        return make_uint4(cs_pack_mma(lo.x, lo.y), cs_pack_mma(lo.z, lo.w), cs_pack_mma(hi.x, hi.y), cs_pack_mma(hi.z, hi.w));
    }
    const float* fp = reinterpret_cast<const float*>(buf + (off << 2u));
    float4 v0 = *reinterpret_cast<const float4*>(fp), v1 = *reinterpret_cast<const float4*>(fp + 4u);
    return make_uint4(cs_pack_mma(v0.x, v0.y), cs_pack_mma(v0.z, v0.w), cs_pack_mma(v1.x, v1.y), cs_pack_mma(v1.z, v1.w));
}
// Scalar relative-bias dot product for non-contiguous query positions.
TESSERA_FN float cs_rel_dot(const float* rel_a, const u8* rel_b, u64 q_off, u32 dist, u32 rel_mode) {
    u64 k_off = u64(dist) * CS_RD; float sum = 0.0f;
#pragma unroll 1
    for (u32 i = 0u; i < 4u; i++) {
        float4 qa = *reinterpret_cast<const float4*>(rel_a + q_off + i * 4u), kb;
        if (rel_mode == 1u) {
            uint2 w = *reinterpret_cast<const uint2*>(rel_b + ((k_off + i * 4u) << 1u));
            kb = make_float4(__uint_as_float(w.x << 16u), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16u), __uint_as_float(w.y & 0xffff0000u));
        } else { kb = *reinterpret_cast<const float4*>(rel_b + ((k_off + i * 4u) << 2u)); }
        sum = fmaf(qa.x, kb.x, fmaf(qa.y, kb.y, fmaf(qa.z, kb.z, fmaf(qa.w, kb.w, sum))));
    }
    return sum * CS_LOG2E;
}
TESSERA_FN float cs_slot_bias(const float* slot_bias, u32 bias_stride, u32 slot, u32 kp, u32 kv_heads, u32 hkv) {
    return __ldg(slot_bias + ((u64(slot) * u64(bias_stride) + u64(kp)) * u64(kv_heads) + u64(hkv))) * CS_LOG2E;
}
TESSERA_FN float cs_sink_inv(float m_max, float l_sum, const float* sinks, u32 sink_mode, u32 hq, u64 list) {
    if (l_sum <= 0.0f) return 0.0f;
    float inv = 1.0f / l_sum;
    if (sink_mode > 0u) {
        float sk = sinks[(sink_mode == 1u) ? u64(hq) : list];
        if (__float_as_uint(sk) != 0xff800000u) {
            float sk2 = sk * CS_LOG2E, m_all = fmaxf(m_max, sk2), sc_o = cs_exp2(m_max - m_all);
            float denom = fmaf(l_sum, sc_o, cs_exp2(sk2 - m_all));
            inv = (denom > 0.0f) ? (sc_o / denom) : 0.0f;
        }
    }
    return inv;
}

template <u32 D, u32 KV_FMT, bool USE_FP8>
TESSERA_FN void cs_stage_kv(typename CsKvElem<USE_FP8>::type (&dst)[CS_BK_V<D, USE_FP8>][D], const u8* buf, const u8* host_buf, u32 slot, u32 hkv, u32 kv_heads, u32 k0, u32 kv_end, u32 ring_k0, u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask, const u32* page_table, u32 tid, u64 fast_row0, bool use_fast_row0) {
    constexpr u32 BK = CS_BK_V<D, USE_FP8>, ELEMS = USE_FP8 ? 16u : 8u, VECS = D / ELEMS;
    constexpr u32 ROWS_STEP = CS_THREADS / VECS, STEPS = BK / ROWS_STEP;
    u32 kt = (k0 < kv_end) ? min(kv_end - k0, BK) : 0u;
    u32 vec_id = tid & (VECS - 1u), kc = vec_id * ELEMS, base_kr = tid / VECS, leader = (tid % TESSERA_LANES) & ~(VECS - 1u);
    if constexpr (USE_FP8 || KV_FMT == 1u) {
        if (use_fast_row0) {
            constexpr u64 EB = USE_FP8 ? 1ull : 2ull;
            u64 stride = u64(ROWS_STEP) * kv_heads * u64(D) * EB;
            const u8* ptr = buf + (((fast_row0 + base_kr) * kv_heads + hkv) * u64(D) + kc) * EB;
            if (kt == BK) {
#pragma unroll
                for (u32 st = 0u; st < STEPS; st++) {
                    u32 kr = base_kr + st * ROWS_STEP;
                    u32 sc = USE_FP8 ? cs_swiz8<D>(kr, kc) : cs_swiz(kr, kc);
                    cs_cp_async16(&dst[kr][sc], ptr);
                    ptr += stride;
                }
                return;
            }
#pragma unroll 1
            for (u32 st = 0u; st < STEPS; st++) {
                u32 kr = base_kr + st * ROWS_STEP;
                u32 sc = USE_FP8 ? cs_swiz8<D>(kr, kc) : cs_swiz(kr, kc);
                cs_cp_async(&dst[kr][sc], (kr < kt) ? ptr : buf, (kr < kt) ? 16u : 0u);
                ptr += stride;
            }
            return;
        }
    }
    auto stage_one = [&](u32 st) {
        u32 kr = base_kr + st * ROWS_STEP; u64 row = 0ull; bool is_host = false;
        if (kept_mode == 0u) { row = (kr < kt) ? (u64(slot) * kept_param + k0 + kr) : 0ull; }
        else {
            if (vec_id == 0u) {
                if (kr < kt) {
                    if (kept_mode == 1u && kept_param >= BK) { u32 rp = ring_k0 + kr; row = u64(slot) * kept_param + ((rp >= kept_param) ? (rp - kept_param) : rp); }
                    else { row = cs_kept_row(slot, k0 + kr, kept_mode, kept_param, page_shift, page_mask, page_table, is_host); }
                }
            }
            row = __shfl_sync(0xffffffffu, row, leader); is_host = __shfl_sync(0xffffffffu, u32(is_host), leader) != 0u;
        }
        u32 sc = USE_FP8 ? cs_swiz8<D>(kr, kc) : cs_swiz(kr, kc);
        u64 off = (row * kv_heads + hkv) * u64(D) + kc; const u8* src = is_host ? host_buf : buf;
        if constexpr (USE_FP8) {
            if (kr < kt && is_host) *reinterpret_cast<uint4*>(&dst[kr][sc]) = *reinterpret_cast<const uint4*>(src + off);
            else cs_cp_async(&dst[kr][sc], (kr < kt) ? (buf + off) : buf, (kr < kt) ? 16u : 0u);
        } else if constexpr (KV_FMT == 1u) {
            if (kr < kt && is_host) *reinterpret_cast<uint4*>(&dst[kr][sc]) = cs_load8_bf16<1u>(src, off);
            else cs_cp_async(&dst[kr][sc], (kr < kt) ? (buf + (off << 1u)) : buf, (kr < kt) ? 16u : 0u);
        } else { *reinterpret_cast<uint4*>(&dst[kr][sc]) = (kr < kt) ? cs_load8_bf16<KV_FMT>(src, off) : make_uint4(0u, 0u, 0u, 0u); }
    };
#pragma unroll 1
    for (u32 st = 0u; st < STEPS; st++) stage_one(st);
}

template <u32 D, bool USE_FP8, typename OutElem>
TESSERA_FN void cs_store_row(OutElem* out, const float (&o_acc)[D / 8u][4], u32 idx0, u32 row, u32 hq, u32 heads, float m_max, float l_sum, const float* sinks, u32 sink_mode, u32 l, bool active = true) {
    constexpr u32 DT = D / 8u; u64 list = u64(row) * heads + hq;
    float inv = active ? cs_sink_inv(m_max, l_sum, sinks, sink_mode, hq, list) : 0.0f;
    OutElem* op = out + list * u64(D);
    constexpr u32 U = USE_FP8 ? 8u : 16u;
    constexpr u32 I = USE_FP8 ? 4u : 2u;
    float sc = USE_FP8 ? (inv * (1.0f / 256.0f)) : inv;
    if constexpr (CS_ROT_OUT != 0 && D >= 128u) {
        constexpr u32 NB = D / 128u;
        float v[NB][U][I];
#pragma unroll
        for (u32 b = 0u; b < NB; b++) {
#pragma unroll
            for (u32 u = 0u; u < U; u++) {
                if constexpr (USE_FP8) {
                    u32 dt = b * 16u + u * 2u;
                    v[b][u][0] = o_acc[dt][idx0] * sc;
                    v[b][u][1] = o_acc[dt + 1u][idx0] * sc;
                    v[b][u][2] = o_acc[dt][idx0 + 1u] * sc;
                    v[b][u][3] = o_acc[dt + 1u][idx0 + 1u] * sc;
                } else {
                    u32 dt = b * 16u + u;
                    v[b][u][0] = o_acc[dt][idx0] * sc;
                    v[b][u][1] = o_acc[dt][idx0 + 1u] * sc;
                }
            }
        }
        kv_rot_tile<D, U, I, u32(CS_ROT_OUT)>(v, l);
        if (active) {
#pragma unroll
            for (u32 b = 0u; b < NB; b++) {
#pragma unroll
                for (u32 u = 0u; u < U; u++) {
                    OutElem* dst = op + b * 128u + u * (4u * I) + l * I;
                    if constexpr (USE_FP8) {
                        cs_store_out4(dst, v[b][u][0], v[b][u][1], v[b][u][2], v[b][u][3]);
                    } else {
                        cs_store_out2(dst, v[b][u][0], v[b][u][1]);
                    }
                }
            }
        }
    } else if (active) {
        if constexpr (USE_FP8) {
#pragma unroll
            for (u32 dt = 0u; dt < DT; dt += 2u) cs_store_out4(op + dt * 8u + (l << 2u), o_acc[dt][idx0] * sc, o_acc[dt + 1u][idx0] * sc, o_acc[dt][idx0 + 1u] * sc, o_acc[dt + 1u][idx0 + 1u] * sc);
        } else {
#pragma unroll
            for (u32 dt = 0u; dt < DT; dt++) cs_store_out2(op + dt * 8u + (l << 1u), o_acc[dt][idx0] * sc, o_acc[dt][idx0 + 1u] * sc);
        }
    }
}
template <u32 D, typename QElem>
TESSERA_FN float cs_load_q_fp8(const QElem* qp, u32 (&q_a)[D / 32u][4], u32 dst, float sc_l2, u32 l) {
    constexpr u32 KS = D / 32u; float qm = 1e-6f;
    if (qp != nullptr) {
#pragma unroll
        for (u32 ks = 0u; ks < KS; ks++) {
            float4 a0 = cs_load_q4(qp + ks * 32u + (l << 2u)), a2 = cs_load_q4(qp + ks * 32u + (l << 2u) + 16u);
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))));
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a2.z), fabsf(a2.w))));
        }
    }
    float qs = 128.0f / cs_row_max4(qm);
#pragma unroll
    for (u32 ks = 0u; ks < KS; ks++) {
        q_a[ks][dst] = q_a[ks][dst + 2u] = 0u;
        if (qp != nullptr) {
            float4 a0 = cs_load_q4(qp + ks * 32u + (l << 2u)), a2 = cs_load_q4(qp + ks * 32u + (l << 2u) + 16u);
            q_a[ks][dst] = cs_pack_e4m3x4(a0.x * qs, a0.y * qs, a0.z * qs, a0.w * qs);
            q_a[ks][dst + 2u] = cs_pack_e4m3x4(a2.x * qs, a2.y * qs, a2.z * qs, a2.w * qs);
        }
    }
    return sc_l2 / qs;
}


// Three-CTA pipelined FP8 loop for Blackwell D=128.
template <u32 D, u32 KV_FMT, typename Smem>
TESSERA_FN void cs_pipe_fp8(
    Smem& sm, const u32 (&q_a)[D / 32u][4], float (&o_acc)[D / 8u][4],
    float& m_max0, float& m_max1, float& l_sum0, float& l_sum1,
    float qi0, float qi1, const u8* k_buf, const u8* v_buf, const u8* k_host, const u8* v_host,
    const u32* slots, const u32* positions, const u32* page_table,
    u32 kv_start, u32 kv_end, u32 rows, u32 keys, u32 kv_heads, u32 before, u32 after,
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask, u32 tid, u32 warp, u32 lane, u32 l) {
    constexpr u32 BK = CS_BK_V<D, true>, KS = D / 32u, DT = D / 8u, NT_K = BK / 8u, P_KS = BK / 32u;
    if (kv_start >= kv_end) return;
    u32 k_begin = kv_start;
    if (kept_mode == 2u && (k_begin & page_mask) != 0u && (page_mask + 1u) >= BK) k_begin &= ~(BK - 1u);
    u32 ring_cur = (kept_mode == 1u && kept_param >= BK) ? (k_begin % kept_param) : 0u;
    auto stage_tile = [&](u8 (&dst)[BK][D], const u8* buf, const u8* hbuf, u32 kt0, u32 rcur) {
        u64 frow = 0ull;
        bool uf = cs_fast_row0(sm.meta_s[8], kt0, BK, rcur, kept_mode, kept_param, page_shift, page_mask, page_table, frow);
        cs_stage_kv<D, KV_FMT, true>(dst, buf, hbuf, sm.meta_s[8], sm.meta_s[4], kv_heads, kt0, sm.meta_s[6], rcur,
                                     kept_mode, kept_param, page_shift, page_mask, page_table, tid, frow, uf);
        cs_cp_commit();
    };
    auto run_qk = [&](u32 b_idx, float (&sc)[NT_K][4]) {
#pragma unroll
        for (u32 nt = 0u; nt < NT_K; nt++) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
#pragma unroll
        for (u32 ks = 0u; ks < KS; ks++) {
#pragma unroll
            for (u32 nt = 0u; nt < NT_K; nt += 2u) {
                u32 kr = (nt + (lane >> 4u)) * 8u + (lane & 7u), kb[4];
                cs_ldm_x4(kb, &sm.s_k[b_idx][kr][cs_swiz8<D>(kr, ks * 32u + ((lane & 8u) << 1u))]);
                cs_mma_fp8(sc[nt], q_a[ks], kb); cs_mma_fp8(sc[nt + 1u], q_a[ks], kb + 2u);
            }
        }
    };
    auto run_pv = [&](u32 b_idx, const u32 (&pa)[P_KS][4]) {
#pragma unroll
        for (u32 ks = 0u; ks < P_KS; ks++) {
            u32 vr = ks * 32u + lane;
#pragma unroll
            for (u32 dt = 0u; dt < DT; dt += 2u) {
                u32 raw[4];
                cs_ldm_x4_t(raw, &sm.s_v[b_idx][vr][cs_swiz8<D>(vr, dt * 8u)]);
                u32 vb[2] = {__byte_perm(raw[0], raw[1], 0x6420u), __byte_perm(raw[2], raw[3], 0x6420u)};
                cs_mma_fp8(o_acc[dt], pa[ks], vb);
                vb[0] = __byte_perm(raw[0], raw[1], 0x7531u);
                vb[1] = __byte_perm(raw[2], raw[3], 0x7531u);
                cs_mma_fp8(o_acc[dt + 1u], pa[ks], vb);
            }
        }
    };
    stage_tile(sm.s_k[0], k_buf, k_host, k_begin, ring_cur);
    stage_tile(sm.s_v[0], v_buf, v_host, k_begin, ring_cur);
    cs_wait_n<1>();
    __syncthreads();
    u32 p_a[P_KS][4];
    bool prev_on = false;
    u32 buf = 0u;
    for (u32 k0 = k_begin; k0 < sm.meta_s[6]; k0 += BK, buf ^= 1u) {
        u32 prev = buf ^ 1u, kn = k0 + BK;
        bool has_next = (kn < sm.meta_s[6]);
        if (has_next) {
            if (kept_mode == 1u && kept_param >= BK) { ring_cur += BK; if (ring_cur >= kept_param) ring_cur -= kept_param; }
            stage_tile(sm.s_k[prev], k_buf, k_host, kn, ring_cur);
        }
        u32 w_lo = sm.wspan_s[warp][0], w_hi = sm.wspan_s[warp][1];
        bool warp_on = (w_lo < w_hi) && (k0 + BK > w_lo) && (k0 < w_hi);
        bool all_in = warp_on && (k0 >= sm.wspan_s[warp][2]) && (k0 + BK <= sm.wspan_s[warp][3]);
        bool fast_tile = all_in && ((sm.meta_s[1] + warp * 16u + 16u) <= rows);
        if (warp_on && prev_on && fast_tile) {
            float sc[NT_K][4];
            run_qk(buf, sc);
            float tm0 = CS_FLOOR, tm1 = CS_FLOOR;
#pragma unroll
            for (u32 nt = 0u; nt < NT_K; nt++) {
                tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            float nm0 = fmaxf(m_max0, cs_row_max4(tm0) * qi0);
            float nm1 = fmaxf(m_max1, cs_row_max4(tm1) * qi1);
            float nms0 = -(nm0 - 8.0f), nms1 = -(nm1 - 8.0f), rs0 = 0.0f, rs1 = 0.0f;
            u32 p_new[P_KS][4];
#pragma unroll
            for (u32 ks = 0u; ks < P_KS; ks++) {
                u32 vr = ks * 32u + lane;
#pragma unroll
                for (u32 dt = 0u; dt < DT; dt += 2u) {
                    u32 raw[4];
                    cs_ldm_x4_t(raw, &sm.s_v[prev][vr][cs_swiz8<D>(vr, dt * 8u)]);
                    u32 vb[2] = {__byte_perm(raw[0], raw[1], 0x6420u), __byte_perm(raw[2], raw[3], 0x6420u)};
                    cs_fp8_mmav(o_acc[dt], p_a[ks], vb);
                    if ((dt & 2u) == 0u) {
                        u32 nt = ks * 4u + (dt >> 2u);
                        float p0 = cs_exp2v(fmaf(sc[nt][0], qi0, nms0));
                        float p1 = cs_exp2v(fmaf(sc[nt][1], qi0, nms0));
                        vb[0] = __byte_perm(raw[0], raw[1], 0x7531u);
                        vb[1] = __byte_perm(raw[2], raw[3], 0x7531u);
                        cs_fp8_mmav(o_acc[dt + 1u], p_a[ks], vb);
                        float p2 = cs_exp2v(fmaf(sc[nt][2], qi1, nms1));
                        float p3 = cs_exp2v(fmaf(sc[nt][3], qi1, nms1));
                        rs0 += p0 + p1; rs1 += p2 + p3;
                        u32 hi = nt & 2u, e0 = cs_e4m3x2(p0, p1), e1 = cs_e4m3x2(p2, p3);
                        if ((nt & 1u) == 0u) { p_new[ks][hi] = e0; p_new[ks][hi + 1u] = e1; }
                        else { p_new[ks][hi] |= e0 << 16u; p_new[ks][hi + 1u] |= e1 << 16u; }
                    } else {
                        vb[0] = __byte_perm(raw[0], raw[1], 0x7531u);
                        vb[1] = __byte_perm(raw[2], raw[3], 0x7531u);
                        cs_fp8_mmav(o_acc[dt + 1u], p_a[ks], vb);
                    }
                }
            }
#pragma unroll
            for (u32 ks = 0u; ks < P_KS; ks++)
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) p_a[ks][j] = p_new[ks][j];
            if (__builtin_expect(__any_sync(0xffffffffu, (nm0 > m_max0) | (nm1 > m_max1)), 0)) {
                float a0 = (m_max0 > CS_CUT) ? cs_exp2(m_max0 - nm0) : 0.0f;
                float a1 = (m_max1 > CS_CUT) ? cs_exp2(m_max1 - nm1) : 0.0f;
#pragma unroll
                for (u32 dt = 0u; dt < DT; dt++) {
                    o_acc[dt][0] *= a0; o_acc[dt][1] *= a0;
                    o_acc[dt][2] *= a1; o_acc[dt][3] *= a1;
                }
                l_sum0 *= a0; l_sum1 *= a1;
            }
            l_sum0 += cs_row_sum4(rs0 * (1.0f / 256.0f));
            l_sum1 += cs_row_sum4(rs1 * (1.0f / 256.0f));
            m_max0 = nm0; m_max1 = nm1;
            prev_on = true;
        } else {
            if (prev_on) run_pv(prev, p_a);
            if (warp_on) {
                float sc[NT_K][4];
                run_qk(buf, sc);
                if (!fast_tile) {
                    u32 ql0 = warp * 16u + (lane >> 2u), s_r0 = sm.meta_s[1] + ql0, s_r1 = s_r0 + 8u;
                    bool act0 = (s_r0 < rows) && (__ldg(slots + s_r0) == sm.meta_s[8]);
                    bool act1 = (s_r1 < rows) && (__ldg(slots + s_r1) == sm.meta_s[8]);
                    u32 pos0 = act0 ? __ldg(positions + s_r0) : 0u, pos1 = act1 ? __ldg(positions + s_r1) : 0u;
                    u32 f0 = (pos0 > before) ? (pos0 - before) : 0u, f1 = (pos1 > before) ? (pos1 - before) : 0u;
                    u32 t0 = (u64(pos0) + u64(after) < u64(keys)) ? (pos0 + after + 1u) : keys;
                    u32 t1 = (u64(pos1) + u64(after) < u64(keys)) ? (pos1 + after + 1u) : keys;
#pragma unroll
                    for (u32 nt = 0u; nt < NT_K; nt++) {
#pragma unroll
                        for (u32 e = 0u; e < 2u; e++) {
                            u32 kp = k0 + nt * 8u + (l << 1u) + e;
                            sc[nt][e] = (act0 && (all_in || (kp >= f0 && kp < t0))) ? (sc[nt][e] * qi0) : CS_FLOOR;
                            sc[nt][2u + e] = (act1 && (all_in || (kp >= f1 && kp < t1))) ? (sc[nt][2u + e] * qi1) : CS_FLOOR;
                        }
                    }
                } else {
#pragma unroll
                    for (u32 nt = 0u; nt < NT_K; nt++) {
                        sc[nt][0] *= qi0; sc[nt][1] *= qi0; sc[nt][2] *= qi1; sc[nt][3] *= qi1;
                    }
                }
                float tm0 = CS_FLOOR, tm1 = CS_FLOOR;
#pragma unroll
                for (u32 nt = 0u; nt < NT_K; nt++) {
                    tm0 = fmaxf(tm0, fmaxf(sc[nt][0], sc[nt][1]));
                    tm1 = fmaxf(tm1, fmaxf(sc[nt][2], sc[nt][3]));
                }
                float nm0 = fmaxf(m_max0, cs_row_max4(tm0)), nm1 = fmaxf(m_max1, cs_row_max4(tm1));
                float ms0 = (nm0 > CS_CUT) ? nm0 : 0.0f, ms1 = (nm1 > CS_CUT) ? nm1 : 0.0f;
                float a0 = (m_max0 > CS_CUT) ? cs_exp2(m_max0 - ms0) : 0.0f;
                float a1 = (m_max1 > CS_CUT) ? cs_exp2(m_max1 - ms1) : 0.0f;
                if (__any_sync(0xffffffffu, (a0 != 1.0f) | (a1 != 1.0f))) {
#pragma unroll
                    for (u32 dt = 0u; dt < DT; dt++) {
                        o_acc[dt][0] *= a0; o_acc[dt][1] *= a0;
                        o_acc[dt][2] *= a1; o_acc[dt][3] *= a1;
                    }
                }
                float rs0 = 0.0f, rs1 = 0.0f, ms0_e = ms0 - 8.0f, ms1_e = ms1 - 8.0f;
#pragma unroll
                for (u32 nt = 0u; nt < NT_K; nt++) {
                    float p0 = (sc[nt][0] > CS_CUT) ? cs_exp2(sc[nt][0] - ms0_e) : 0.0f;
                    float p1 = (sc[nt][1] > CS_CUT) ? cs_exp2(sc[nt][1] - ms0_e) : 0.0f;
                    float p2 = (sc[nt][2] > CS_CUT) ? cs_exp2(sc[nt][2] - ms1_e) : 0.0f;
                    float p3 = (sc[nt][3] > CS_CUT) ? cs_exp2(sc[nt][3] - ms1_e) : 0.0f;
                    rs0 += p0 + p1; rs1 += p2 + p3;
                    u32 ks = nt >> 2u, hi = nt & 2u, e0 = cs_e4m3x2(p0, p1), e1 = cs_e4m3x2(p2, p3);
                    if ((nt & 1u) == 0u) { p_a[ks][hi] = e0; p_a[ks][hi + 1u] = e1; }
                    else { p_a[ks][hi] |= e0 << 16u; p_a[ks][hi + 1u] |= e1 << 16u; }
                }
                l_sum0 = fmaf(l_sum0, a0, cs_row_sum4(rs0 * (1.0f / 256.0f)));
                l_sum1 = fmaf(l_sum1, a1, cs_row_sum4(rs1 * (1.0f / 256.0f)));
                m_max0 = nm0; m_max1 = nm1;
                prev_on = true;
            } else {
                prev_on = false;
            }
        }
        cs_wait_n<0>();
        __syncthreads();
        if (has_next) stage_tile(sm.s_v[prev], v_buf, v_host, kn, ring_cur);
    }
    if (prev_on) run_pv(buf ^ 1u, p_a);
    __syncthreads();
}

}  // namespace
#endif
