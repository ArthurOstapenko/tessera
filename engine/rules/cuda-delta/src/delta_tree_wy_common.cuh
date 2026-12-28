// Shared WY GDN CUDA device helpers.

#include <tessera/1/core>

#ifndef TESSERA_DELTA_TREE_WY_COMMON_CUH
#define TESSERA_DELTA_TREE_WY_COMMON_CUH

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef TWY_THREADS
#define TWY_THREADS 128
#endif
#ifndef TWY_GROUPS
#define TWY_GROUPS 3
#endif
#ifndef TWY_WIDE
#define TWY_WIDE 0
#endif

namespace {

constexpr u32 TWY_DK = 128u, TWY_CHUNK = 32u, TWY_VH = TWY_WIDE ? 2u : 1u, TWY_VTILE = 16u * TWY_VH, TWY_NT = 2u * TWY_VH;
constexpr u32 TWY_STRIDE_K = 64u, TWY_STRIDE_U = 16u;

TESSERA_FN float twy_f16_f32(u16 bits) { float out; asm("{.reg .b16 tmp; mov.b16 tmp, %1; cvt.f32.f16 %0, tmp;}" : "=f"(out) : "h"(bits)); return out; }
TESSERA_FN u16 twy_f32_f16(float v) { u16 out; asm("{.reg .b16 tmp; cvt.rn.f16.f32 tmp, %1; mov.b16 %0, tmp;}" : "=h"(out) : "f"(v)); return out; }
TESSERA_FN float twy_load_io(const void* p, u64 idx, u32 fmt) { return (fmt == 1u) ? prim::from_bf16(static_cast<const u16*>(p)[idx]) : (fmt == 2u ? twy_f16_f32(static_cast<const u16*>(p)[idx]) : static_cast<const float*>(p)[idx]); }
TESSERA_FN float2 twy_load_pair(const void* p, u64 pair_idx, u32 fmt) {
    u64 addr = reinterpret_cast<u64>(p);
    if (fmt == 1u && ((addr & 3ull) == 0ull)) { u32 bits = static_cast<const u32*>(p)[pair_idx]; return make_float2(prim::from_bf16(u16(bits)), prim::from_bf16(u16(bits >> 16u))); }
    if (fmt == 2u && ((addr & 3ull) == 0ull)) { u32 bits = static_cast<const u32*>(p)[pair_idx]; return make_float2(twy_f16_f32(u16(bits)), twy_f16_f32(u16(bits >> 16u))); }
    if (fmt == 0u && ((addr & 7ull) == 0ull)) return static_cast<const float2*>(p)[pair_idx];
    u64 off = pair_idx << 1u; return make_float2(twy_load_io(p, off, fmt), twy_load_io(p, off + 1ull, fmt));
}
TESSERA_FN void twy_store_io(void* p, u64 idx, float v, u32 fmt) {
    if (fmt == 1u) static_cast<u16*>(p)[idx] = prim::to_bf16(v); else if (fmt == 2u) static_cast<u16*>(p)[idx] = twy_f32_f16(v); else static_cast<float*>(p)[idx] = v;
}
TESSERA_FN void twy_copy_io(void* p, u64 dst, u64 src, bool has_src, u32 fmt) {
    if (fmt == 0u) { float* fp = static_cast<float*>(p); fp[dst] = has_src ? fp[src] : 0.0f; } else { u16* hp = static_cast<u16*>(p); hp[dst] = has_src ? hp[src] : u16(0u); }
}
TESSERA_FN u32 twy_sw64(u32 r, u32 cu) { return cu ^ ((r & 7u) << 2u); }
TESSERA_FN u32 twy_sw16(u32 r, u32 cu) { return cu ^ (((r >> 1u) & 3u) << 2u); }
TESSERA_FN u32 twy_sw8(u32 r, u32 cu) { return cu ^ (((r >> 2u) & 1u) << 2u); }
TESSERA_FN u32 twy_sw32(u32 r, u32 c) { return c ^ r; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

TESSERA_FN u32 twy_pack_bf16(float a, float b) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b)); return r; }
TESSERA_FN void twy_pack_hilo(float a, float b, u32& hi, u32& lo) { hi = twy_pack_bf16(a, b); lo = twy_pack_bf16(a - prim::from_bf16(u16(hi)), b - prim::from_bf16(u16(hi >> 16u))); }
TESSERA_FN void twy_store_pair(void* p, u64 off, float v0, float v1, u32 fmt, bool both) {
    if (both && fmt == 1u && ((off & 1ull) == 0ull) && ((reinterpret_cast<u64>(p) & 3ull) == 0ull)) { static_cast<u32*>(p)[off >> 1u] = twy_pack_bf16(v0, v1); return; }
    twy_store_io(p, off, v0, fmt); if (both) twy_store_io(p, off + 1ull, v1, fmt);
}
TESSERA_FN bool twy_bf16x2_bad(u32 w, u32 lim) { return ((w & 0x7FFFu) > lim) || (((w >> 16u) & 0x7FFFu) > lim); }
TESSERA_FN u32 twy_smem_addr(const void* ptr) { return static_cast<u32>(__cvta_generic_to_shared(ptr)); }
TESSERA_FN void twy_ldm4(u32 (&r)[4], u32 addr) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr)); }
TESSERA_FN void twy_ldm2(u32 (&r)[2], u32 addr) { asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(addr)); }
TESSERA_FN void twy_mma(float d[4], const u32 a[4], const u32 b[2]) { asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])); }
TESSERA_FN float twy_reduce_g(float x) { x += __shfl_xor_sync(0xFFFFFFFFu, x, 4); x += __shfl_xor_sync(0xFFFFFFFFu, x, 8); return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16); }
TESSERA_FN u64 twy_evict_pol() { u64 p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
#if __CUDA_ARCH__ >= 900
TESSERA_FN float4 twy_ld_f4(const float* p, u64 pol) { float4 v; asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "l"(pol)); return v; }
#else
TESSERA_FN float4 twy_ld_f4(const float* p, u64 pol) { float4 v; asm("ld.global.L1::no_allocate.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "l"(pol)); return v; }
#endif
TESSERA_FN void twy_st_f4(float* p, float4 v, u64 pol) { asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory"); }
TESSERA_FN bool twy_slot_hit(const u32* slots, u32 rows, u32 s, u32 tid) {
    u32 lane = tid & 31u; bool hit = false;
    if ((reinterpret_cast<u64>(slots) & 15ull) == 0ull) { u32 vn = rows & ~3u; for (u32 r = lane << 2u; r < vn; r += 128u) { uint4 v = *reinterpret_cast<const uint4*>(slots + r); if (v.x == s || v.y == s || v.z == s || v.w == s) { hit = true; break; } } if (!hit && vn + lane < rows && slots[vn + lane] == s) hit = true; } else for (u32 r = lane; r < rows; r += 32u) if (slots[r] == s) { hit = true; break; }
    return __any_sync(0xFFFFFFFFu, hit) != 0;
}

struct TwyDirectRow {
    u32 base;
    TESSERA_FN u32 operator()(u32 r) const { return base + r; }
};
template <bool CHECK_Q, bool LOAD_Q = true, bool CHECK_K = true, typename RowFn>
TESSERA_FN bool twy_load_qk_rows(u32 buf_k[TWY_CHUNK][TWY_STRIDE_K], u32 buf_q[TWY_CHUNK][TWY_STRIDE_K], RowFn row_of, const void* q, const void* k, u32 kv_heads, u32 kh, u32 cnt, u32 q_fmt, u32 k_fmt, bool bf16_u4, bool f32_f4, u32 tid, u32 klim, float flim) {
    bool bad = false, half = (!LOAD_Q && cnt <= 16u);
    if (bf16_u4) {
        const uint4* kp4 = reinterpret_cast<const uint4*>(k), *qp4 = reinterpret_cast<const uint4*>(q);
#pragma unroll 1
        for (u32 it = 0u, nit = half ? 2u : 4u; it < nit; it++) {
            u32 lin = tid + (it << 7u), r = lin >> 4u, c4 = lin & 15u;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u), qv = make_uint4(0u, 0u, 0u, 0u);
            if (r < cnt) {
                u64 idx4 = (u64(row_of(r)) * u64(kv_heads) + u64(kh)) * 16ull + u64(c4);
                kv = kp4[idx4]; if constexpr (LOAD_Q) qv = qp4[idx4];
                if constexpr (CHECK_K) if (twy_bf16x2_bad(kv.x, klim) || twy_bf16x2_bad(kv.y, klim) || twy_bf16x2_bad(kv.z, klim) || twy_bf16x2_bad(kv.w, klim)) bad = true;
                if constexpr (LOAD_Q && CHECK_Q) if (twy_bf16x2_bad(qv.x, klim) || twy_bf16x2_bad(qv.y, klim) || twy_bf16x2_bad(qv.z, klim) || twy_bf16x2_bad(qv.w, klim)) bad = true;
            }
            u32 sw = (c4 ^ (r & 7u)) << 2u;
            *reinterpret_cast<uint4*>(&buf_k[r][sw]) = kv;
            if constexpr (LOAD_Q) *reinterpret_cast<uint4*>(&buf_q[r][sw]) = qv;
        }
    } else if (f32_f4) {
        const float* kf = static_cast<const float*>(k), *qf = static_cast<const float*>(q);
#pragma unroll 1
        for (u32 it = 0u, nit = half ? 4u : 8u; it < nit; it++) {
            u32 lin = tid + (it << 7u), r = lin >> 5u, c4 = lin & 31u, sw0 = (c4 << 1u) ^ ((r & 7u) << 2u);
            if (r < cnt) {
                u64 off = (u64(row_of(r)) * u64(kv_heads) + u64(kh)) * 128ull + u64(c4 << 2u);
                float4 kv4 = *reinterpret_cast<const float4*>(kf + off);
                if constexpr (CHECK_K) if (!(fabsf(kv4.x) <= flim && fabsf(kv4.y) <= flim && fabsf(kv4.z) <= flim && fabsf(kv4.w) <= flim)) bad = true;
                buf_k[r][sw0] = twy_pack_bf16(kv4.x, kv4.y); buf_k[r][sw0 + 1u] = twy_pack_bf16(kv4.z, kv4.w);
                if constexpr (LOAD_Q) {
                    float4 qv4 = *reinterpret_cast<const float4*>(qf + off);
                    if constexpr (CHECK_Q) if (!(fabsf(qv4.x) <= flim && fabsf(qv4.y) <= flim && fabsf(qv4.z) <= flim && fabsf(qv4.w) <= flim)) bad = true;
                    buf_q[r][sw0] = twy_pack_bf16(qv4.x, qv4.y); buf_q[r][sw0 + 1u] = twy_pack_bf16(qv4.z, qv4.w);
                }
            } else { buf_k[r][sw0] = buf_k[r][sw0 + 1u] = 0u; if constexpr (LOAD_Q) buf_q[r][sw0] = buf_q[r][sw0 + 1u] = 0u; }
        }
    } else {
#pragma unroll 1
        for (u32 it = 0u, nit = half ? 8u : 16u; it < nit; it++) {
            u32 lin = tid + (it << 7u), r = lin >> 6u, cu = lin & 63u;
            float2 kv = make_float2(0.0f, 0.0f), qv = make_float2(0.0f, 0.0f);
            if (r < cnt) {
                u64 p_idx = (u64(row_of(r)) * u64(kv_heads) + u64(kh)) * 64ull + u64(cu);
                kv = twy_load_pair(k, p_idx, k_fmt); if constexpr (LOAD_Q) qv = twy_load_pair(q, p_idx, q_fmt);
                if constexpr (CHECK_K) if (!(fabsf(kv.x) <= flim && fabsf(kv.y) <= flim)) bad = true;
                if constexpr (LOAD_Q && CHECK_Q) if (!(fabsf(qv.x) <= flim && fabsf(qv.y) <= flim)) bad = true;
            }
            u32 sw = twy_sw64(r, cu);
            buf_k[r][sw] = twy_pack_bf16(kv.x, kv.y); if constexpr (LOAD_Q) buf_q[r][sw] = twy_pack_bf16(qv.x, qv.y);
        }
    }
    return bad;
}

template <u32 NT> TESSERA_FN void twy_zero_s(float s_reg[2][NT][4]) {
    for (u32 mi = 0u; mi < 2u; mi++) for (u32 ni = 0u; ni < NT; ni++) s_reg[mi][ni][0] = s_reg[mi][ni][1] = s_reg[mi][ni][2] = s_reg[mi][ni][3] = 0.0f;
}
template <u32 NT> TESSERA_FN void twy_scale_s(float s_reg[2][NT][4], float factor) {
    for (u32 mi = 0u; mi < 2u; mi++) for (u32 ni = 0u; ni < NT; ni++) { s_reg[mi][ni][0] *= factor; s_reg[mi][ni][1] *= factor; s_reg[mi][ni][2] *= factor; s_reg[mi][ni][3] *= factor; }
}
template <u32 NT> TESSERA_FN void twy_load_s(float s_reg[2][NT][4], const float* state, u64 state_base, u32 width, u32 v_base, u32 warp, u32 g, u32 t, float* stage) {
    if (v_base + (NT << 3u) <= width && (width & 3u) == 0u && (reinterpret_cast<u64>(state + state_base) & 15ull) == 0ull) {
        constexpr u32 CS = (NT == 4u) ? 3u : 2u, CM = (NT << 1u) - 1u, RS = 5u - CS;
        u32 lane = (g << 2u) | t, swg = (NT == 4u) ? ((g & 3u) << 1u) : (g & 2u); float* ws = stage + (warp << 9u); float4* ws4 = reinterpret_cast<float4*>(ws); u64 pol = twy_evict_pol();
        for (u32 mi = 0u; mi < 2u; mi++) { u32 db = (warp << 5u) + (mi << 4u); for (u32 it = 0u; it < NT; it++) { u32 r = (it << RS) | (lane >> CS), c4 = lane & CM, sw = (NT == 4u) ? ((r & 3u) << 1u) : (r & 2u); ws4[(r << CS) | (c4 ^ sw)] = twy_ld_f4(state + state_base + u64(db + r) * u64(width) + u64(c4 << 2u), pol); } __syncwarp(); for (u32 ni = 0u; ni < NT; ni++) { u32 c4 = (ni << 1u) | (t >> 1u), sub = (t & 1u) << 1u; float2 f0 = *reinterpret_cast<const float2*>(ws + ((((g << CS) | (c4 ^ swg)) << 2u) | sub)), f1 = *reinterpret_cast<const float2*>(ws + (((((g + 8u) << CS) | (c4 ^ swg)) << 2u) | sub)); s_reg[mi][ni][0] = f0.x; s_reg[mi][ni][1] = f0.y; s_reg[mi][ni][2] = f1.x; s_reg[mi][ni][3] = f1.y; } __syncwarp(); }
        __syncthreads(); return;
    }
    for (u32 mi = 0u; mi < 2u; mi++) for (u32 ni = 0u; ni < NT; ni++) { u32 d0 = (warp << 5u) + (mi << 4u) + g, d1 = d0 + 8u, vl = (ni << 3u) + (t << 1u); if (v_base + vl < width) { float2 f0 = *reinterpret_cast<const float2*>(state + state_base + u64(d0) * u64(width) + u64(vl)), f1 = *reinterpret_cast<const float2*>(state + state_base + u64(d1) * u64(width) + u64(vl)); s_reg[mi][ni][0] = f0.x; s_reg[mi][ni][1] = f0.y; s_reg[mi][ni][2] = f1.x; s_reg[mi][ni][3] = f1.y; } else { s_reg[mi][ni][0] = s_reg[mi][ni][1] = s_reg[mi][ni][2] = s_reg[mi][ni][3] = 0.0f; } }
}
template <u32 NT> TESSERA_FN void twy_store_s(const float s_reg[2][NT][4], float* keep, u64 state_base, u32 width, u32 v_base, u32 warp, u32 g, u32 t, float* stage) {
    if (v_base + (NT << 3u) <= width && (width & 3u) == 0u && (reinterpret_cast<u64>(keep + state_base) & 15ull) == 0ull) {
        constexpr u32 CS = (NT == 4u) ? 3u : 2u, CM = (NT << 1u) - 1u, RS = 5u - CS;
        u32 lane = (g << 2u) | t, swg = (NT == 4u) ? ((g & 3u) << 1u) : (g & 2u); float* ws = stage + (warp << 9u); float4* ws4 = reinterpret_cast<float4*>(ws); u64 pol = twy_evict_pol();
        for (u32 mi = 0u; mi < 2u; mi++) { u32 db = (warp << 5u) + (mi << 4u); for (u32 ni = 0u; ni < NT; ni++) { u32 c4 = (ni << 1u) | (t >> 1u), sub = (t & 1u) << 1u; *reinterpret_cast<float2*>(ws + ((((g << CS) | (c4 ^ swg)) << 2u) | sub)) = make_float2(s_reg[mi][ni][0], s_reg[mi][ni][1]); *reinterpret_cast<float2*>(ws + (((((g + 8u) << CS) | (c4 ^ swg)) << 2u) | sub)) = make_float2(s_reg[mi][ni][2], s_reg[mi][ni][3]); } __syncwarp(); for (u32 it = 0u; it < NT; it++) { u32 r = (it << RS) | (lane >> CS), c4 = lane & CM, sw = (NT == 4u) ? ((r & 3u) << 1u) : (r & 2u); twy_st_f4(keep + state_base + u64(db + r) * u64(width) + u64(c4 << 2u), ws4[(r << CS) | (c4 ^ sw)], pol); } __syncwarp(); }
        return;
    }
    for (u32 mi = 0u; mi < 2u; mi++) for (u32 ni = 0u; ni < NT; ni++) { u32 d0 = (warp << 5u) + (mi << 4u) + g, d1 = d0 + 8u, vl = (ni << 3u) + (t << 1u); if (v_base + vl < width) { *reinterpret_cast<float2*>(keep + state_base + u64(d0) * u64(width) + u64(vl)) = make_float2(s_reg[mi][ni][0], s_reg[mi][ni][1]); *reinterpret_cast<float2*>(keep + state_base + u64(d1) * u64(width) + u64(vl)) = make_float2(s_reg[mi][ni][2], s_reg[mi][ni][3]); } }
}
TESSERA_FN void twy_pack_s0_hilo(u32 dst[2][16][TWY_STRIDE_K], const float s_reg[2][TWY_NT][4], u32 n_off, u32 warp, u32 g, u32 t) {
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) for (u32 mi = 0u; mi < 2u; mi++) for (u32 half = 0u; half < 2u; half++) {
        u32 col0 = (ni << 3u) + (t << 1u), col1 = col0 + 1u, base_cu = ((warp << 5u) + (mi << 4u) + g) >> 1u;
        float a = s_reg[mi][n_off + ni][half << 1u], b = s_reg[mi][n_off + ni][(half << 1u) + 1u];
        float pa = __shfl_xor_sync(0xFFFFFFFFu, a, 4), pb = __shfl_xor_sync(0xFFFFFFFFu, b, 4);
        if ((g & 1u) == 0u) {
            u32 cu = base_cu + (half << 2u), hi0, lo0, hi1, lo1, sw0 = twy_sw64(col0, cu), sw1 = twy_sw64(col1, cu);
            twy_pack_hilo(a, pa, hi0, lo0); twy_pack_hilo(b, pb, hi1, lo1);
            dst[0][col0][sw0] = hi0; dst[1][col0][sw0] = lo0; dst[0][col1][sw1] = hi1; dst[1][col1][sw1] = lo1;
        }
    }
}
template <u32 N> TESSERA_FN void twy_shfl_pack4(u32 dst[2][N][TWY_STRIDE_U], u32 row_off, u32 ap0, u32 c0, u32 c1, u32 g, float v00, float v01, float v10, float v11) {
    float p00 = __shfl_xor_sync(0xFFFFFFFFu, v00, 4), p01 = __shfl_xor_sync(0xFFFFFFFFu, v01, 4), p10 = __shfl_xor_sync(0xFFFFFFFFu, v10, 4), p11 = __shfl_xor_sync(0xFFFFFFFFu, v11, 4);
    if ((g & 1u) == 0u) {
        u32 ap1 = ap0 + 4u, r0 = row_off + c0, r1 = row_off + c1, hi, lo, sw;
        sw = twy_sw16(r0, ap0); twy_pack_hilo(v00, p00, hi, lo); dst[0][r0][sw] = hi; dst[1][r0][sw] = lo;
        sw = twy_sw16(r1, ap0); twy_pack_hilo(v01, p01, hi, lo); dst[0][r1][sw] = hi; dst[1][r1][sw] = lo;
        sw = twy_sw16(r0, ap1); twy_pack_hilo(v10, p10, hi, lo); dst[0][r0][sw] = hi; dst[1][r0][sw] = lo;
        sw = twy_sw16(r1, ap1); twy_pack_hilo(v11, p11, hi, lo); dst[0][r1][sw] = hi; dst[1][r1][sw] = lo;
    }
}
template <bool DUAL = true, bool S0_ONLY = false, bool ACC_L1 = false> TESSERA_FN void twy_gemm_kq_s_k64(float pk[4], float pq[4], u32 a_k, u32 a_q, u32 a_s0, u32 a_s1, u32 mb, u32 nb, float pka[4] = nullptr, float pqa[4] = nullptr) {
    u32 lane = threadIdx.x & 31u, ar = mb + (lane & 15u), br = nb + (lane & 7u);
    u32 ak_row = a_k + (ar << 8u), aq_row = a_q + (ar << 8u), bs0_row = a_s0 + (br << 8u), bs1_row = a_s1 + (br << 8u);
    u32 a_sw = ar & 7u, b_sw = br & 7u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
#pragma unroll 1
    for (u32 step = 0u; step < 8u; step++) {
        u32 b0[2], b1[2], ka[4], ab0[2], a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u, b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        twy_ldm2(b0, bs0_row + b_off); if constexpr (!S0_ONLY) twy_ldm2(b1, bs1_row + b_off);
        twy_ldm4(ka, ak_row + a_off); twy_mma(pk, ka, b0); if constexpr (!S0_ONLY) twy_mma(pk, ka, b1);
        if constexpr (ACC_L1) { ab0[0] = b0[0] & 0x7FFF7FFFu; ab0[1] = b0[1] & 0x7FFF7FFFu; u32 aka[4] = {ka[0] & 0x7FFF7FFFu, ka[1] & 0x7FFF7FFFu, ka[2] & 0x7FFF7FFFu, ka[3] & 0x7FFF7FFFu}; twy_mma(pka, aka, ab0); }
        if constexpr (DUAL) { u32 qa[4]; twy_ldm4(qa, aq_row + a_off); twy_mma(pq, qa, b0); if constexpr (!S0_ONLY) twy_mma(pq, qa, b1); if constexpr (ACC_L1) { u32 aqa[4] = {qa[0] & 0x7FFF7FFFu, qa[1] & 0x7FFF7FFFu, qa[2] & 0x7FFF7FFFu, qa[3] & 0x7FFF7FFFu}; twy_mma(pqa, aqa, ab0); } }
    }
}
template <bool HILO_A> TESSERA_FN void twy_gemm_32x16_tc(float acc[4], u32 a0, u32 a1, u32 b0, u32 b1, u32 wm, u32 wn, u32 lane, u32 k_steps, u32 b_st0 = 0u) {
    u32 ar = (wm << 4u) + (lane & 15u), br = (wn << 3u) + (lane & 7u), a_sw = (ar >> 1u) & 3u, b_sw = (br >> 1u) & 3u;
    u32 ac = lane >> 4u, bc = (lane >> 3u) & 1u, ra0 = a0 + (ar << 6u), ra1 = a1 + (ar << 6u), rb0 = b0 + (br << 6u), rb1 = b1 + (br << 6u);
#pragma unroll 1
    for (u32 st = 0u; st < k_steps; st++) {
        u32 a_off = (((st << 1u) | ac) ^ a_sw) << 4u, b_off = ((((st + b_st0) << 1u) | bc) ^ b_sw) << 4u, fa0[4], fb0[2], fb1[2];
        twy_ldm4(fa0, ra0 + a_off); twy_ldm2(fb0, rb0 + b_off); twy_ldm2(fb1, rb1 + b_off);
        twy_mma(acc, fa0, fb0); twy_mma(acc, fa0, fb1);
        if constexpr (HILO_A) { u32 fa1[4]; twy_ldm4(fa1, ra1 + a_off); twy_mma(acc, fa1, fb0); }
    }
}
template <bool HALF_KD = false, bool ACC_L1 = false> TESSERA_FN void twy_gemm_state_update(float s_reg[2][TWY_NT][4], u32 a_kd0, u32 a_kd1, u32 a_u0, u32 a_u1, u32 warp, u32 s0, u32 s1, float s_l1[2][TWY_NT][4] = nullptr) {
    u32 lane = threadIdx.x & 31u, br = ((lane >> 4u) << 3u) | (lane & 7u), b_sw = (br >> 1u) & 3u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
    u32 ar0 = (warp << 5u) + (lane & 15u), a_sw = HALF_KD ? ((ar0 >> 2u) & 1u) : ((ar0 >> 1u) & 3u);
#pragma unroll 1
    for (u32 step = s0; step < s1; step++) {
        u32 a_off = (HALF_KD ? (a_c0 ^ a_sw) : (((step << 1u) | a_c0) ^ a_sw)) << 4u, b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        u32 u0[TWY_VH][4], u1[TWY_VH][4];
#pragma unroll
        for (u32 vh = 0u; vh < TWY_VH; vh++) { u32 row_b = (vh << 4u) + br; twy_ldm4(u0[vh], a_u0 + (row_b << 6u) + b_off); twy_ldm4(u1[vh], a_u1 + (row_b << 6u) + b_off); }
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 ar = ar0 + (mi << 4u), kd0[4], kd1[4], r_off = HALF_KD ? (ar << 5u) : (ar << 6u);
            twy_ldm4(kd0, a_kd0 + r_off + a_off);
#pragma unroll
            for (u32 vh = 0u; vh < TWY_VH; vh++) {
                u32 ni = vh << 1u; twy_mma(s_reg[mi][ni], kd0, u0[vh]); twy_mma(s_reg[mi][ni + 1u], kd0, u0[vh] + 2u); twy_mma(s_reg[mi][ni], kd0, u1[vh]); twy_mma(s_reg[mi][ni + 1u], kd0, u1[vh] + 2u);
                if constexpr (ACC_L1) { u32 ak[4] = {kd0[0] & 0x7FFF7FFFu, kd0[1] & 0x7FFF7FFFu, kd0[2] & 0x7FFF7FFFu, kd0[3] & 0x7FFF7FFFu}, au[4] = {u0[vh][0] & 0x7FFF7FFFu, u0[vh][1] & 0x7FFF7FFFu, u0[vh][2] & 0x7FFF7FFFu, u0[vh][3] & 0x7FFF7FFFu}; twy_mma(s_l1[mi][ni], ak, au); twy_mma(s_l1[mi][ni + 1u], ak, au + 2u); }
            }
            twy_ldm4(kd1, a_kd1 + r_off + a_off);
#pragma unroll
            for (u32 vh = 0u; vh < TWY_VH; vh++) { u32 ni = vh << 1u; twy_mma(s_reg[mi][ni], kd1, u0[vh]); twy_mma(s_reg[mi][ni + 1u], kd1, u0[vh] + 2u); }
        }
    }
}

template <typename TcS>
TESSERA_FN void twy_solve_vtile(
    TcS& tc, const u32 v_bf[TWY_CHUNK][16], u32 u_hilo[2][32][TWY_STRIDE_U],
    float pq[4], const float pk[4], const void* v,
    u32 heads, u32 h, u32 width, u32 v_fmt, bool v_bf16_u4,
    u32 row0, u32 row1, float eg0, float eg1, float br0, float br1,
    u32 vh, u32 v_base, u32 r0, u32 r1, u32 c0, u32 c1, u32 cnt,
    u32 ap0, u32 g, u32 t, u32 wm, u32 wn, u32 lane, u32 ks) {
    u32 vb = v_base + (vh << 4u), col4 = (vh << 1u) | wn;
    pq[0] *= eg0; pq[1] *= eg0; pq[2] *= eg1; pq[3] *= eg1;
    float2 v0 = make_float2(0.0f, 0.0f), v1 = make_float2(0.0f, 0.0f);
    if (v_bf16_u4) {
        u32 w0 = v_bf[r0][((col4 ^ (r0 & 3u)) << 2u) | t], w1 = v_bf[r1][((col4 ^ (r1 & 3u)) << 2u) | t];
        v0 = make_float2(prim::from_bf16(u16(w0)), prim::from_bf16(u16(w0 >> 16u)));
        v1 = make_float2(prim::from_bf16(u16(w1)), prim::from_bf16(u16(w1 >> 16u)));
    } else {
        if (r0 < cnt && vb + c0 < width) { u64 off = (u64(row0) * u64(heads) + u64(h)) * u64(width) + u64(vb + c0); v0 = (vb + c1 < width && (off & 1ull) == 0ull) ? twy_load_pair(v, off >> 1u, v_fmt) : make_float2(twy_load_io(v, off, v_fmt), (vb + c1 < width) ? twy_load_io(v, off + 1ull, v_fmt) : 0.0f); }
        if (r1 < cnt && vb + c0 < width) { u64 off = (u64(row1) * u64(heads) + u64(h)) * u64(width) + u64(vb + c0); v1 = (vb + c1 < width && (off & 1ull) == 0ull) ? twy_load_pair(v, off >> 1u, v_fmt) : make_float2(twy_load_io(v, off, v_fmt), (vb + c1 < width) ? twy_load_io(v, off + 1ull, v_fmt) : 0.0f); }
    }
    bool ok0 = (r0 < cnt && vb + c0 < width), ok1 = (r1 < cnt && vb + c0 < width), okc1 = (vb + c1 < width);
    twy_shfl_pack4(tc.rhs_hilo, 0u, ap0, c0, c1, g,
        ok0 ? (br0 * (v0.x - eg0 * pk[0])) : 0.0f, (ok0 && okc1) ? (br0 * (v0.y - eg0 * pk[1])) : 0.0f,
        ok1 ? (br1 * (v1.x - eg1 * pk[2])) : 0.0f, (ok1 && okc1) ? (br1 * (v1.y - eg1 * pk[3])) : 0.0f);
    __syncthreads();
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    twy_gemm_32x16_tc<true>(u_acc, twy_smem_addr(&tc.l_hi[0][0]), twy_smem_addr(&tc.l_lo[0][0]),
        twy_smem_addr(&tc.rhs_hilo[0][0][0]), twy_smem_addr(&tc.rhs_hilo[1][0][0]), wm, wn, lane, (wm == 0u) ? 1u : ks);
    twy_shfl_pack4(u_hilo, vh << 4u, ap0, c0, c1, g,
        (r0 < cnt) ? u_acc[0] : 0.0f, (r0 < cnt) ? u_acc[1] : 0.0f,
        (r1 < cnt) ? u_acc[2] : 0.0f, (r1 < cnt) ? u_acc[3] : 0.0f);
    __syncthreads();
    twy_gemm_32x16_tc<false>(pq, twy_smem_addr(&tc.cq_bf[0][0]), 0u,
        twy_smem_addr(&u_hilo[0][vh << 4u][0]), twy_smem_addr(&u_hilo[1][vh << 4u][0]), wm, wn, lane, (wm == 0u) ? 1u : ks);
}

TESSERA_FN bool twy_vd_can(float v, float l1) { return !isfinite(v) || !isfinite(l1) || (l1 > 0.0f && fabsf(v) < 1e-2f * l1); }
TESSERA_FN bool twy_vd_inv_can(float v, float l1) { return twy_vd_can(v, l1) || !(fabsf(v) <= 1e12f); }
TESSERA_FN bool twy_vd_inv_acc(float a, float b, float& s, float& sa) { float p = a * b; s = fmaf(a, b, s); sa += fabsf(p); return (a != 0.0f && b != 0.0f && !(fabsf(p) >= 1e-37f)); }
template <bool CHECK_CAN = false> TESSERA_FN bool twy_invert_32x32(float (&L)[TWY_CHUNK][TWY_CHUNK], u32 cnt, u32 tid, u32 warp, u32 lane) {
    if constexpr (!CHECK_CAN) {
        if (lane < 8u && (warp << 3u) < cnt) {
            u32 o = warp << 3u; float tr[8]; tr[0] = (lane == 0u) ? 1.0f : 0.0f;
#pragma unroll
            for (u32 i = 1u; i < 8u; i++) { float v = (lane == i) ? 1.0f : 0.0f; u32 row = o + i; for (u32 m = 0u; m < i; m++) v = fmaf(-L[row][twy_sw32(row, o + m)], tr[m], v); tr[i] = v; }
            __syncwarp(0xFFu);
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) if (lane <= i) L[o + i][twy_sw32(o + i, o + lane)] = tr[i];
        }
        __syncthreads();
        if (cnt <= 8u) return false;
        u32 p = tid >> 6u, loc = tid & 63u, lr = loc >> 3u, lc = loc & 7u, rb = (p == 0u) ? 8u : 24u, cb = (p == 0u) ? 0u : 16u;
        float tv = 0.0f;
        if (p == 0u || cnt > 16u) {
            float z = 0.0f; u32 base8 = lane & ~7u;
#pragma unroll
            for (u32 kk = 0u; kk < 8u; kk++) if (kk <= lr) z = fmaf(L[rb + lr][twy_sw32(rb + lr, rb + kk)], L[rb + kk][twy_sw32(rb + kk, cb + lc)], z);
            z = -z;
#pragma unroll
            for (u32 kk = 0u; kk < 8u; kk++) { float zk = __shfl_sync(0xFFFFFFFFu, z, base8 + kk); if (kk >= lc) tv = fmaf(zk, L[cb + kk][twy_sw32(cb + kk, cb + lc)], tv); }
        }
        __syncthreads();
        if (p == 0u || cnt > 16u) L[rb + lr][twy_sw32(rb + lr, cb + lc)] = tv;
        __syncthreads();
        if (cnt <= 16u) return false;
        u32 h = lane >> 4u, c3 = lane & 15u, r0 = (warp << 2u) + (h << 1u), r1 = r0 + 1u, base16 = lane & ~15u;
        float z0 = 0.0f, z1 = 0.0f, t0 = 0.0f, t1 = 0.0f;
#pragma unroll
        for (u32 kk = 0u; kk < 16u; kk++) if (kk <= r1) { float b = L[16u + kk][twy_sw32(16u + kk, c3)]; if (kk <= r0) z0 = fmaf(L[16u + r0][twy_sw32(16u + r0, 16u + kk)], b, z0); z1 = fmaf(L[16u + r1][twy_sw32(16u + r1, 16u + kk)], b, z1); }
        z0 = -z0; z1 = -z1;
#pragma unroll
        for (u32 kk = 0u; kk < 16u; kk++) { float z0k = __shfl_sync(0xFFFFFFFFu, z0, base16 + kk), z1k = __shfl_sync(0xFFFFFFFFu, z1, base16 + kk); if (kk >= c3) { float b = L[kk][twy_sw32(kk, c3)]; t0 = fmaf(z0k, b, t0); t1 = fmaf(z1k, b, t1); } }
        __syncthreads();
        L[16u + r0][twy_sw32(16u + r0, c3)] = t0; L[16u + r1][twy_sw32(16u + r1, c3)] = t1;
        __syncthreads();
        return false;
    }
    bool can = false;
    if (lane < 8u && (warp << 3u) < cnt) {
        u32 o = warp << 3u; if (lane == 0u) L[o][twy_sw32(o, o)] = 1.0f; __syncwarp(0xFFu);
#pragma unroll 1
        for (u32 r = 1u; r < 8u; r++) {
            float val = 0.0f;
            if (lane < r) { float sum = L[o + r][twy_sw32(o + r, o + lane)], asum = fabsf(sum); for (u32 kk = lane + 1u; kk < r; kk++) can |= twy_vd_inv_acc(L[o + r][twy_sw32(o + r, o + kk)], L[o + kk][twy_sw32(o + kk, o + lane)], sum, asum); val = -sum; if (o + r < cnt) can |= twy_vd_inv_can(val, asum); }
            __syncwarp(0xFFu); if (lane < r) L[o + r][twy_sw32(o + r, o + lane)] = val; else if (lane == r) L[o + r][twy_sw32(o + r, o + r)] = 1.0f; __syncwarp(0xFFu);
        }
    }
    __syncthreads();
    if (cnt <= 8u) return can;
    u32 p = tid >> 6u, loc = tid & 63u, lr = loc >> 3u, lc = loc & 7u, rb = (p == 0u) ? 8u : 24u, cb = (p == 0u) ? 0u : 16u;
    if (p == 0u || cnt > 16u) { float z = 0.0f, za = 0.0f; for (u32 kk = 0u; kk <= lr; kk++) can |= twy_vd_inv_acc(L[rb + lr][twy_sw32(rb + lr, rb + kk)], L[rb + kk][twy_sw32(rb + kk, cb + lc)], z, za); if (rb + lr < cnt) can |= twy_vd_inv_can(z, za); L[cb + lr][twy_sw32(cb + lr, rb + lc)] = -z; }
    __syncthreads();
    if (p == 0u || cnt > 16u) { float tv = 0.0f, tva = 0.0f; for (u32 kk = lc; kk < 8u; kk++) can |= twy_vd_inv_acc(L[cb + lr][twy_sw32(cb + lr, rb + kk)], L[cb + kk][twy_sw32(cb + kk, cb + lc)], tv, tva); if (rb + lr < cnt) can |= twy_vd_inv_can(tv, tva); L[rb + lr][twy_sw32(rb + lr, cb + lc)] = tv; }
    __syncthreads();
    if (cnt <= 16u) return can;
    u32 r3 = tid >> 3u, lc0 = (tid & 7u) << 1u; float z0 = 0.0f, z1 = 0.0f, za0 = 0.0f, za1 = 0.0f;
    for (u32 kk = 0u; kk <= r3; kk++) { float a = L[16u + r3][twy_sw32(16u + r3, 16u + kk)]; can |= twy_vd_inv_acc(a, L[16u + kk][twy_sw32(16u + kk, lc0)], z0, za0) | twy_vd_inv_acc(a, L[16u + kk][twy_sw32(16u + kk, lc0 + 1u)], z1, za1); }
    if (16u + r3 < cnt) can |= twy_vd_inv_can(z0, za0) || twy_vd_inv_can(z1, za1);
    L[r3][twy_sw32(r3, 16u + lc0)] = -z0; L[r3][twy_sw32(r3, 16u + lc0 + 1u)] = -z1;
    __syncthreads();
    u32 c3 = tid & 15u, lr0 = (tid >> 4u) << 1u; float t0 = 0.0f, t1 = 0.0f, ta0 = 0.0f, ta1 = 0.0f;
    for (u32 kk = c3; kk < 16u; kk++) { float b = L[kk][twy_sw32(kk, c3)]; can |= twy_vd_inv_acc(L[lr0][twy_sw32(lr0, 16u + kk)], b, t0, ta0) | twy_vd_inv_acc(L[lr0 + 1u][twy_sw32(lr0 + 1u, 16u + kk)], b, t1, ta1); }
    if (16u + lr0 < cnt) can |= twy_vd_inv_can(t0, ta0); if (16u + lr0 + 1u < cnt) can |= twy_vd_inv_can(t1, ta1);
    L[16u + lr0][twy_sw32(16u + lr0, c3)] = t0; L[16u + lr0 + 1u][twy_sw32(16u + lr0 + 1u, c3)] = t1;
    __syncthreads();
    return can;
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

}  // namespace

#endif  // defined(TESSERA_CUDA)
#endif  // TESSERA_DELTA_TREE_WY_COMMON_CUH
