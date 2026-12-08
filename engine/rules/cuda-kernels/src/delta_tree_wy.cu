// WY GDN kernel: 16-col V tiles, BF16 MMA, F32 state.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef TWY_THREADS
#define TWY_THREADS 128
#endif
#ifndef TWY_GROUPS
#define TWY_GROUPS 3
#endif

namespace {

constexpr u32 TWY_DK = 128u;
constexpr u32 TWY_CHUNK = 32u;
constexpr u32 TWY_VTILE = 16u;
constexpr u32 TWY_STRIDE_K = 64u;
constexpr u32 TWY_STRIDE_U = 16u;

TESSERA_FN float twy_f16_f32(u16 bits) {
    float out;
    asm("{.reg .b16 tmp; mov.b16 tmp, %1; cvt.f32.f16 %0, tmp;}" : "=f"(out) : "h"(bits));
    return out;
}

TESSERA_FN u16 twy_f32_f16(float v) {
    u16 out;
    asm("{.reg .b16 tmp; cvt.rn.f16.f32 tmp, %1; mov.b16 %0, tmp;}" : "=h"(out) : "f"(v));
    return out;
}

TESSERA_FN float twy_load_io(const void* p, u64 idx, u32 fmt) {
    if (fmt == 1u) return prim::from_bf16(static_cast<const u16*>(p)[idx]);
    if (fmt == 2u) return twy_f16_f32(static_cast<const u16*>(p)[idx]);
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN float2 twy_load_pair(const void* p, u64 pair_idx, u32 fmt) {
    u64 addr = reinterpret_cast<u64>(p);
    if (fmt == 1u && ((addr & 3ull) == 0ull)) {
        u32 bits = static_cast<const u32*>(p)[pair_idx];
        return make_float2(prim::from_bf16(u16(bits)), prim::from_bf16(u16(bits >> 16u)));
    }
    if (fmt == 2u && ((addr & 3ull) == 0ull)) {
        u32 bits = static_cast<const u32*>(p)[pair_idx];
        return make_float2(twy_f16_f32(u16(bits)), twy_f16_f32(u16(bits >> 16u)));
    }
    if (fmt == 0u && ((addr & 7ull) == 0ull)) {
        return static_cast<const float2*>(p)[pair_idx];
    }
    u64 off = pair_idx << 1u;
    return make_float2(twy_load_io(p, off, fmt), twy_load_io(p, off + 1ull, fmt));
}

TESSERA_FN void twy_store_io(void* p, u64 idx, float v, u32 fmt) {
    if (fmt == 1u) static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else if (fmt == 2u) static_cast<u16*>(p)[idx] = twy_f32_f16(v);
    else static_cast<float*>(p)[idx] = v;
}

TESSERA_FN void twy_copy_io(void* p, u64 dst, u64 src, bool has_src, u32 fmt) {
    if (fmt == 0u) {
        float* fp = static_cast<float*>(p);
        fp[dst] = has_src ? fp[src] : 0.0f;
    } else {
        u16* hp = static_cast<u16*>(p);
        hp[dst] = has_src ? hp[src] : u16(0u);
    }
}

// XOR swizzles for bank-conflict-free ldmatrix and 32x32 F32 access.
TESSERA_FN u32 twy_sw64(u32 r, u32 cu) { return cu ^ ((r & 7u) << 2u); }
TESSERA_FN u32 twy_sw16(u32 r, u32 cu) { return cu ^ (((r >> 1u) & 3u) << 2u); }
TESSERA_FN u32 twy_sw32(u32 r, u32 c) { return c ^ r; }

// 32-row, 16-col WY shared workspace (32,944 B, 3 CTAs/SM).
struct alignas(16) TwySmem {
    u32 row_idx[TWY_CHUNK];
    u32 meta[12];
    u32 buf_k[TWY_CHUNK][TWY_STRIDE_K];
    union {
        u32 buf_q[TWY_CHUNK][TWY_STRIDE_K];
        struct {
            float rhs[TWY_CHUNK][TWY_VTILE];
            float out_s0[TWY_CHUNK][TWY_VTILE];
            float u_sol[TWY_CHUNK][TWY_VTILE];
            u32 u_hilo[2][TWY_VTILE][TWY_STRIDE_U];
        } solve;
        struct {
            float q[TWY_DK];
            float k[TWY_DK];
            float v[TWY_VTILE];
            float pred[4][TWY_VTILE];
            float out[4][TWY_VTILE];
        } seq;
    } work_a;
    union {
        struct {
            float L[TWY_CHUNK][TWY_CHUNK];
            float CQ[TWY_CHUNK][TWY_CHUNK];
        } tri;
        u32 kdec_hi[TWY_DK][TWY_STRIDE_U];
    } work_lcq;
    union {
        u32 buf_s[2][TWY_VTILE][TWY_STRIDE_K];
        u32 kdec_lo[TWY_DK][TWY_STRIDE_U];
    } work_b;
};

static_assert(sizeof(TwySmem) == 32944u, "TwySmem size");

// Unused upper-right CQ quadrant holds gc/beta/egc/cdec (banks 0..3).
TESSERA_FN float& twy_aux(TwySmem& sm, u32 bank, u32 i) {
    return sm.work_lcq.tri.CQ[(bank << 1u) + (i >> 4u)][16u + (i & 15u)];
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

TESSERA_FN u32 twy_pack_bf16(float a, float b) {
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

TESSERA_FN void twy_pack_hilo(float a, float b, u32& hi, u32& lo) {
    hi = twy_pack_bf16(a, b);
    lo = twy_pack_bf16(a - prim::from_bf16(u16(hi)), b - prim::from_bf16(u16(hi >> 16u)));
}

TESSERA_FN void twy_store_pair(void* p, u64 off, float v0, float v1, u32 fmt, bool both) {
    if (both && fmt == 1u && ((off & 1ull) == 0ull)
        && ((reinterpret_cast<u64>(p) & 3ull) == 0ull)) {
        static_cast<u32*>(p)[off >> 1u] = twy_pack_bf16(v0, v1);
        return;
    }
    twy_store_io(p, off, v0, fmt);
    if (both) twy_store_io(p, off + 1ull, v1, fmt);
}

TESSERA_FN bool twy_bf16x2_bad64(u32 w) {
    return ((w & 0x7FFFu) > 0x4280u) || (((w >> 16u) & 0x7FFFu) > 0x4280u);
}

TESSERA_FN u32 twy_smem_addr(const void* ptr) {
    return static_cast<u32>(__cvta_generic_to_shared(ptr));
}

TESSERA_FN void twy_ldm4(u32 (&r)[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

TESSERA_FN void twy_ldm2(u32 (&r)[2], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr));
}

TESSERA_FN void twy_mma(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

TESSERA_FN float twy_reduce_g(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 4);
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 8);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16);
}

// Fused 16x16 KK and QK GEMM (loads K once).
TESSERA_FN void twy_gemm_kk_qk_k64(
    float kk[2][4], float qk[2][4], u32 a_k, u32 a_q, u32 mb, u32 nb) {
    u32 lane = threadIdx.x & 31u;
    u32 ar = mb + (lane & 15u), br = nb + (((lane >> 4u) << 3u) | (lane & 7u));
    u32 ak_row = a_k + (ar << 8u), aq_row = a_q + (ar << 8u), bk_row = a_k + (br << 8u);
    u32 a_sw = ar & 7u, b_sw = br & 7u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
#pragma unroll 1
    for (u32 step = 0u; step < 8u; step++) {
        u32 ka[4], qa[4], kb[4];
        u32 a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u;
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        twy_ldm4(kb, bk_row + b_off);
        twy_ldm4(ka, ak_row + a_off);
        twy_mma(kk[0], ka, kb);
        twy_mma(kk[1], ka, kb + 2u);
        twy_ldm4(qa, aq_row + a_off);
        twy_mma(qk[0], qa, kb);
        twy_mma(qk[1], qa, kb + 2u);
    }
}

// Fused 16x8 K@S0 and Q@S0 hi+lo GEMM.
TESSERA_FN void twy_gemm_kq_s_k64(
    float pk[4], float pq[4], u32 a_k, u32 a_q, u32 a_s0, u32 a_s1, u32 mb, u32 nb) {
    u32 lane = threadIdx.x & 31u;
    u32 ar = mb + (lane & 15u), br = nb + (lane & 7u);
    u32 ak_row = a_k + (ar << 8u), aq_row = a_q + (ar << 8u);
    u32 bs0_row = a_s0 + (br << 8u), bs1_row = a_s1 + (br << 8u);
    u32 a_sw = ar & 7u, b_sw = br & 7u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
#pragma unroll 1
    for (u32 step = 0u; step < 8u; step++) {
        u32 b0[2], b1[2], ka[4], qa[4];
        u32 a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u;
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        twy_ldm2(b0, bs0_row + b_off);
        twy_ldm2(b1, bs1_row + b_off);
        twy_ldm4(ka, ak_row + a_off);
        twy_mma(pk, ka, b0);
        twy_mma(pk, ka, b1);
        twy_ldm4(qa, aq_row + a_off);
        twy_mma(pq, qa, b0);
        twy_mma(pq, qa, b1);
    }
}

// Fused hi+lo state update S += K_dec @ U.
TESSERA_FN void twy_gemm_state_update(
    float s_reg[2][2][4], u32 a_kd0, u32 a_kd1, u32 a_u0, u32 a_u1, u32 warp, u32 k_steps) {
    u32 lane = threadIdx.x & 31u;
    u32 br = ((lane >> 4u) << 3u) | (lane & 7u);
    u32 bu0_row = a_u0 + (br << 6u), bu1_row = a_u1 + (br << 6u);
    u32 b_sw = (br >> 1u) & 3u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
    u32 ar0 = (warp << 5u) + (lane & 15u);
    u32 a_sw = (ar0 >> 1u) & 3u;
#pragma unroll 1
    for (u32 step = 0u; step < k_steps; step++) {
        u32 u0[4], u1[4];
        u32 a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u;
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        twy_ldm4(u0, bu0_row + b_off);
        twy_ldm4(u1, bu1_row + b_off);
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 ar = ar0 + (mi << 4u);
            u32 kd0[4], kd1[4];
            twy_ldm4(kd0, a_kd0 + (ar << 6u) + a_off);
            twy_mma(s_reg[mi][0], kd0, u0);
            twy_mma(s_reg[mi][1], kd0, u0 + 2u);
            twy_mma(s_reg[mi][0], kd0, u1);
            twy_mma(s_reg[mi][1], kd0, u1 + 2u);
            twy_ldm4(kd1, a_kd1 + (ar << 6u) + a_off);
            twy_mma(s_reg[mi][0], kd1, u0);
            twy_mma(s_reg[mi][1], kd1, u0 + 2u);
        }
    }
}

TESSERA_FN void twy_zero_s(float s_reg[2][2][4]) {
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            s_reg[mi][ni][0] = 0.0f; s_reg[mi][ni][1] = 0.0f;
            s_reg[mi][ni][2] = 0.0f; s_reg[mi][ni][3] = 0.0f;
        }
    }
}

TESSERA_FN void twy_load_s(
    float s_reg[2][2][4], const float* state, u64 state_base,
    u32 width, u32 v_base, u32 warp, u32 g, u32 t) {
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        u32 d0 = (warp << 5u) + (mi << 4u) + g, d1 = d0 + 8u;
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            u32 vl = (ni << 3u) + (t << 1u);
            if (v_base + vl < width) {
                float2 f0 = *reinterpret_cast<const float2*>(
                    state + state_base + u64(d0) * u64(width) + u64(vl));
                float2 f1 = *reinterpret_cast<const float2*>(
                    state + state_base + u64(d1) * u64(width) + u64(vl));
                s_reg[mi][ni][0] = f0.x; s_reg[mi][ni][1] = f0.y;
                s_reg[mi][ni][2] = f1.x; s_reg[mi][ni][3] = f1.y;
            } else {
                s_reg[mi][ni][0] = 0.0f; s_reg[mi][ni][1] = 0.0f;
                s_reg[mi][ni][2] = 0.0f; s_reg[mi][ni][3] = 0.0f;
            }
        }
    }
}

TESSERA_FN void twy_store_s(
    const float s_reg[2][2][4], float* keep, u64 state_base,
    u32 width, u32 v_base, u32 warp, u32 g, u32 t) {
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        u32 d0 = (warp << 5u) + (mi << 4u) + g, d1 = d0 + 8u;
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            u32 vl = (ni << 3u) + (t << 1u);
            if (v_base + vl < width) {
                *reinterpret_cast<float2*>(
                    keep + state_base + u64(d0) * u64(width) + u64(vl)) =
                    make_float2(s_reg[mi][ni][0], s_reg[mi][ni][1]);
                *reinterpret_cast<float2*>(
                    keep + state_base + u64(d1) * u64(width) + u64(vl)) =
                    make_float2(s_reg[mi][ni][2], s_reg[mi][ni][3]);
            }
        }
    }
}

// Pack S0 into hi/lo swizzled tiles.
TESSERA_FN void twy_pack_s0_hilo(
    u32 dst[2][TWY_VTILE][TWY_STRIDE_K], const float s_reg[2][2][4],
    u32 warp, u32 g, u32 t) {
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 col0 = (ni << 3u) + (t << 1u), col1 = col0 + 1u;
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 base_cu = ((warp << 5u) + (mi << 4u) + g) >> 1u;
#pragma unroll
            for (u32 half = 0u; half < 2u; half++) {
                float a = s_reg[mi][ni][half << 1u], b = s_reg[mi][ni][(half << 1u) + 1u];
                float pa = __shfl_xor_sync(0xFFFFFFFFu, a, 4);
                float pb = __shfl_xor_sync(0xFFFFFFFFu, b, 4);
                if ((g & 1u) == 0u) {
                    u32 cu = base_cu + (half << 2u);
                    u32 hi0, lo0, hi1, lo1;
                    twy_pack_hilo(a, pa, hi0, lo0);
                    twy_pack_hilo(b, pb, hi1, lo1);
                    u32 sw0 = twy_sw64(col0, cu), sw1 = twy_sw64(col1, cu);
                    dst[0][col0][sw0] = hi0; dst[1][col0][sw0] = lo0;
                    dst[0][col1][sw1] = hi1; dst[1][col1][sw1] = lo1;
                }
            }
        }
    }
}

// Exact F32 sequential step for short/fallback chunks.
TESSERA_FN void twy_seq_step(
    TwySmem& sm, float s_reg[2][2][4], const void* q, const void* k, const void* v,
    const void* decay, const void* rate, void* out, float scale,
    u32 heads, u32 kv_heads, u32 width, u32 h, u32 kh, u32 v_base,
    u32 row, u32 io_mask, u32 tid, u32 warp, u32 g, u32 t) {
    u32 q_fmt = io_mask & 3u, k_fmt = (io_mask >> 2u) & 3u, v_fmt = (io_mask >> 4u) & 3u;
    u32 g_fmt = (io_mask >> 6u) & 3u, r_fmt = (io_mask >> 8u) & 3u, o_fmt = (io_mask >> 10u) & 3u;
    u64 rh = u64(row) * u64(heads) + u64(h);
    float fade = expf(twy_load_io(decay, rh, g_fmt));
    float bv = twy_load_io(rate, rh, r_fmt);
    u64 kq = (u64(row) * u64(kv_heads) + u64(kh)) * u64(TWY_DK) + u64(tid);
    sm.work_a.seq.q[tid] = twy_load_io(q, kq, q_fmt);
    sm.work_a.seq.k[tid] = twy_load_io(k, kq, k_fmt);
    if (tid < TWY_VTILE) {
        u32 col = v_base + tid;
        sm.work_a.seq.v[tid] = (col < width)
            ? twy_load_io(v, rh * u64(width) + u64(col), v_fmt) : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 vl = (ni << 3u) + (t << 1u);
        float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 d0 = (warp << 5u) + (mi << 4u) + g;
            float k0 = sm.work_a.seq.k[d0], k1 = sm.work_a.seq.k[d0 + 8u];
            s_reg[mi][ni][0] *= fade; s_reg[mi][ni][1] *= fade;
            s_reg[mi][ni][2] *= fade; s_reg[mi][ni][3] *= fade;
            p0 = fmaf(s_reg[mi][ni][0], k0, fmaf(s_reg[mi][ni][2], k1, p0));
            p1 = fmaf(s_reg[mi][ni][1], k0, fmaf(s_reg[mi][ni][3], k1, p1));
        }
        p0 = twy_reduce_g(p0); p1 = twy_reduce_g(p1);
        if (g == 0u) { sm.work_a.seq.pred[warp][vl] = p0; sm.work_a.seq.pred[warp][vl + 1u] = p1; }
    }
    __syncthreads();
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 vl = (ni << 3u) + (t << 1u);
        float pr0 = sm.work_a.seq.pred[0][vl] + sm.work_a.seq.pred[1][vl]
                  + sm.work_a.seq.pred[2][vl] + sm.work_a.seq.pred[3][vl];
        float pr1 = sm.work_a.seq.pred[0][vl + 1u] + sm.work_a.seq.pred[1][vl + 1u]
                  + sm.work_a.seq.pred[2][vl + 1u] + sm.work_a.seq.pred[3][vl + 1u];
        float d0v = bv * (sm.work_a.seq.v[vl] - pr0), d1v = bv * (sm.work_a.seq.v[vl + 1u] - pr1);
        float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 d0 = (warp << 5u) + (mi << 4u) + g;
            float k0 = sm.work_a.seq.k[d0], k1 = sm.work_a.seq.k[d0 + 8u];
            float q0 = sm.work_a.seq.q[d0], q1 = sm.work_a.seq.q[d0 + 8u];
            s_reg[mi][ni][0] = fmaf(k0, d0v, s_reg[mi][ni][0]);
            s_reg[mi][ni][1] = fmaf(k0, d1v, s_reg[mi][ni][1]);
            s_reg[mi][ni][2] = fmaf(k1, d0v, s_reg[mi][ni][2]);
            s_reg[mi][ni][3] = fmaf(k1, d1v, s_reg[mi][ni][3]);
            o0 = fmaf(s_reg[mi][ni][0], q0, fmaf(s_reg[mi][ni][2], q1, o0));
            o1 = fmaf(s_reg[mi][ni][1], q0, fmaf(s_reg[mi][ni][3], q1, o1));
        }
        o0 = twy_reduce_g(o0); o1 = twy_reduce_g(o1);
        if (g == 0u) { sm.work_a.seq.out[warp][vl] = o0; sm.work_a.seq.out[warp][vl + 1u] = o1; }
    }
    __syncthreads();
    if (tid < TWY_VTILE && v_base + tid < width) {
        float ov = sm.work_a.seq.out[0][tid] + sm.work_a.seq.out[1][tid]
                 + sm.work_a.seq.out[2][tid] + sm.work_a.seq.out[3][tid];
        twy_store_io(out, rh * u64(width) + u64(v_base + tid), ov * scale, o_fmt);
    }
    __syncthreads();
}

// Parallel in-place 32x32 lower-triangular inversion of (I + L).
TESSERA_FN void twy_invert_32x32(
    float (&L)[TWY_CHUNK][TWY_CHUNK], u32 cnt, u32 tid, u32 warp, u32 lane) {
    // Step A: four warps invert their 8x8 diagonal blocks concurrently.
    if (lane < 8u) {
        u32 o = warp << 3u;
        if (lane == 0u) L[o][twy_sw32(o, o)] = 1.0f;
        __syncwarp(0xFFu);
#pragma unroll 1
        for (u32 r = 1u; r < 8u; r++) {
            float val = 0.0f;
            if (lane < r) {
                float sum = L[o + r][twy_sw32(o + r, o + lane)];
                for (u32 kk = lane + 1u; kk < r; kk++) {
                    sum = fmaf(L[o + r][twy_sw32(o + r, o + kk)],
                               L[o + kk][twy_sw32(o + kk, o + lane)], sum);
                }
                val = -sum;
            }
            __syncwarp(0xFFu);
            if (lane < r) L[o + r][twy_sw32(o + r, o + lane)] = val;
            else if (lane == r) L[o + r][twy_sw32(o + r, o + r)] = 1.0f;
            __syncwarp(0xFFu);
        }
    }
    __syncthreads();
    if (cnt <= 8u) return;

    // Step B: merge 8x8 blocks into 16x16.
    {
        u32 p = tid >> 6u, loc = tid & 63u, lr = loc >> 3u, lc = loc & 7u;
        u32 rb = (p == 0u) ? 8u : 24u, cb = (p == 0u) ? 0u : 16u;
        float z = 0.0f;
        for (u32 kk = 0u; kk <= lr; kk++) {
            z = fmaf(L[rb + lr][twy_sw32(rb + lr, rb + kk)],
                     L[rb + kk][twy_sw32(rb + kk, cb + lc)], z);
        }
        L[cb + lr][twy_sw32(cb + lr, rb + lc)] = -z;
        __syncthreads();
        float tv = 0.0f;
        for (u32 kk = lc; kk < 8u; kk++) {
            tv = fmaf(L[cb + lr][twy_sw32(cb + lr, rb + kk)],
                      L[cb + kk][twy_sw32(cb + kk, cb + lc)], tv);
        }
        L[rb + lr][twy_sw32(rb + lr, cb + lc)] = tv;
    }
    __syncthreads();
    if (cnt <= 16u) return;

    // Step C: merge 16x16 blocks into 32x32.
    {
        u32 lr = tid >> 3u, lc0 = (tid & 7u) << 1u;
        float z0 = 0.0f, z1 = 0.0f;
        for (u32 kk = 0u; kk <= lr; kk++) {
            float a = L[16u + lr][twy_sw32(16u + lr, 16u + kk)];
            z0 = fmaf(a, L[16u + kk][twy_sw32(16u + kk, lc0)], z0);
            z1 = fmaf(a, L[16u + kk][twy_sw32(16u + kk, lc0 + 1u)], z1);
        }
        L[lr][twy_sw32(lr, 16u + lc0)] = -z0;
        L[lr][twy_sw32(lr, 16u + lc0 + 1u)] = -z1;
        __syncthreads();
        u32 lc = tid & 15u, lr0 = (tid >> 4u) << 1u;
        float t0 = 0.0f, t1 = 0.0f;
        for (u32 kk = lc; kk < 16u; kk++) {
            float b = L[kk][twy_sw32(kk, lc)];
            t0 = fmaf(L[lr0][twy_sw32(lr0, 16u + kk)], b, t0);
            t1 = fmaf(L[lr0 + 1u][twy_sw32(lr0 + 1u, 16u + kk)], b, t1);
        }
        L[16u + lr0][twy_sw32(16u + lr0, lc)] = t0;
        L[16u + lr0 + 1u][twy_sw32(16u + lr0 + 1u, lc)] = t1;
    }
    __syncthreads();
}

// BF16/F16 scalar-decay chunked WY recurrence body.
TESSERA_FN void twy_run(
    const void* q, const void* k, const void* v, const void* decay, const void* rate,
    const u32* slots, const u32* positions, const float* state, void* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows,
    u32 store, u32 io_mask) {
    u32 v_tiles = (width + TWY_VTILE - 1u) >> 4u;
    u32 v_tile = blockIdx.x % v_tiles, sh = blockIdx.x / v_tiles;
    u32 s = sh / heads, h = sh % heads, v_base = v_tile << 4u;
    if (s >= seqs || rows == 0u) return;

    u32 tid = threadIdx.x;
    {
        bool hit = false;
        for (u32 r = tid; r < rows; r += TWY_THREADS) {
            if (slots[r] == s) { hit = true; break; }
        }
        if (__syncthreads_or(hit ? 1 : 0) == 0) return;
    }

    u32 kh = h / (heads / kv_heads);
    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wm = warp >> 1u, wn = warp & 1u;
    u32 q_fmt = io_mask & 3u, k_fmt = (io_mask >> 2u) & 3u, v_fmt = (io_mask >> 4u) & 3u;
    u32 g_fmt = (io_mask >> 6u) & 3u, r_fmt = (io_mask >> 8u) & 3u, o_fmt = (io_mask >> 10u) & 3u;
    bool k_bf16_u4 = (k_fmt == 1u) && ((reinterpret_cast<u64>(k) & 15ull) == 0ull);
    bool q_bf16_u4 = (q_fmt == 1u) && ((reinterpret_cast<u64>(q) & 15ull) == 0ull);

    __shared__ TwySmem sm;
    if (tid == 0u) {
        sm.meta[4] = 0u; sm.meta[5] = 0xFFFFFFFFu; sm.meta[6] = 0xFFFFFFFFu; sm.meta[7] = 0u;
    }
    __syncthreads();

    u64 state_base = u64(sh) * u64(TWY_DK) * u64(width) + u64(v_base);
    float s_reg[2][2][4];
    twy_zero_s(s_reg);

    while (sm.meta[7] < rows) {
        u32 cursor = sm.meta[7];
        if (warp == 0u) {
            bool fast = false;
            if (cursor + TWY_CHUNK <= rows) {
                u32 sl = slots[cursor + lane], po = positions[cursor + lane];
                u32 prev_po = __shfl_up_sync(0xFFFFFFFFu, po, 1), l_loaded = sm.meta[4];
                bool ok = (sl == s);
                if (lane == 0u) {
                    if (l_loaded != 0u) ok = ok && (po != 0u) && (po != sm.meta[5]);
                } else {
                    ok = ok && (po != 0u) && (po != prev_po);
                }
                if (__all_sync(0xFFFFFFFFu, ok ? 1 : 0)) {
                    sm.row_idx[lane] = cursor + lane;
                    if (lane == TWY_CHUNK - 1u) sm.meta[8] = po;
                    if (lane == 0u) {
                        sm.meta[0] = TWY_CHUNK; sm.meta[1] = cursor + TWY_CHUNK;
                        sm.meta[2] = (l_loaded == 0u) ? ((po == 0u) ? 2u : 1u) : 0u;
                        sm.meta[3] = 0xFFFFFFFFu;
                    }
                    fast = true;
                }
            }
            if (!fast && lane == 0u) {
                u32 c = 0u, cur = cursor, act = 0u;
                u32 l_loaded = sm.meta[4], l_prev = sm.meta[5], l_dup = 0xFFFFFFFFu;
                while (cur < rows && c < TWY_CHUNK) {
                    if (slots[cur] != s) { cur++; continue; }
                    u32 po = positions[cur];
                    if (l_loaded == 0u) { l_loaded = 1u; act = (po == 0u) ? 2u : 1u; }
                    else if (po == l_prev) { if (c > 0u) break; l_dup = cur; cur++; break; }
                    else if (po == 0u) { if (c > 0u) break; act = 2u; }
                    sm.row_idx[c] = cur; l_prev = po; c++; cur++;
                }
                sm.meta[0] = c; sm.meta[1] = cur; sm.meta[2] = act;
                sm.meta[3] = l_dup; sm.meta[8] = l_prev;
            }
        }
        __syncthreads();

        u32 cnt = sm.meta[0], action = sm.meta[2], dup_r = sm.meta[3];
        if (dup_r != 0xFFFFFFFFu) {
            if (tid < TWY_VTILE && v_base + tid < width) {
                u32 pr = sm.meta[6];
                u64 dst = (u64(dup_r) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid);
                u64 src = (pr != 0xFFFFFFFFu)
                    ? ((u64(pr) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid)) : 0ull;
                twy_copy_io(out, dst, src, pr != 0xFFFFFFFFu, o_fmt);
            }
            __syncthreads();
            if (tid == 0u) sm.meta[7] = sm.meta[1];
            __syncthreads();
            continue;
        }
        if (cnt == 0u) break;

        u32 leaf = cnt - 1u;
        if (tid == 0u) {
            u32 pr = sm.row_idx[leaf];
            sm.meta[4] = 1u; sm.meta[5] = sm.meta[8]; sm.meta[6] = pr; sm.meta[7] = sm.meta[1];
        }
        if (action == 2u) twy_zero_s(s_reg);
        else if (action == 1u) twy_load_s(s_reg, state, state_base, width, v_base, warp, g, t);
        __syncthreads();

        if (cnt <= 3u) {
#pragma unroll 1
            for (u32 step = 0u; step < cnt; step++) {
                twy_seq_step(sm, s_reg, q, k, v, decay, rate, out, scale, heads, kv_heads, width,
                             h, kh, v_base, sm.row_idx[step], io_mask, tid, warp, g, t);
            }
            if (store == 0u && sm.meta[7] >= rows) break;
            continue;
        }

        bool bad = false;
        if (warp == 0u) {
            float gv = 0.0f, bv = 0.0f;
            if (lane < cnt) {
                u64 rh = u64(sm.row_idx[lane]) * u64(heads) + u64(h);
                float raw_g = twy_load_io(decay, rh, g_fmt);
                bv = twy_load_io(rate, rh, r_fmt);
                if (!(raw_g <= 0.0f && raw_g >= -88.0f)) bad = true;
                if (!(fabsf(bv) <= 16.0f)) bad = true;
                gv = fmaxf(fminf(raw_g, 0.0f), -88.0f);
            }
            twy_aux(sm, 1u, lane) = bv;
            float scan = gv;
#pragma unroll
            for (u32 off = 1u; off < TWY_CHUNK; off <<= 1u) {
                float up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
                if (lane >= off) scan += up;
            }
            float gc_val = (lane < cnt) ? scan : 0.0f;
            float gc_leaf = __shfl_sync(0xFFFFFFFFu, gc_val, leaf);
            twy_aux(sm, 0u, lane) = gc_val;
            float eg = (lane < cnt) ? __expf(gc_val) : 0.0f;
            float cd = (lane < cnt) ? __expf(gc_leaf - gc_val) : 0.0f;
            twy_aux(sm, 2u, lane) = eg; twy_aux(sm, 3u, lane) = cd;
            if (!(fabsf(eg) <= 64.0f && fabsf(cd) <= 64.0f)) bad = true;
        }

        if (k_bf16_u4 && q_bf16_u4) {
            const uint4* kp4 = reinterpret_cast<const uint4*>(k);
            const uint4* qp4 = reinterpret_cast<const uint4*>(q);
#pragma unroll 1
            for (u32 it = 0u; it < 4u; it++) {
                u32 lin = tid + (it << 7u), r = lin >> 4u, c4 = lin & 15u;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u), qv = make_uint4(0u, 0u, 0u, 0u);
                if (r < cnt) {
                    u64 idx4 = (u64(sm.row_idx[r]) * u64(kv_heads) + u64(kh)) * 16ull + u64(c4);
                    kv = kp4[idx4]; qv = qp4[idx4];
                    if (twy_bf16x2_bad64(kv.x) || twy_bf16x2_bad64(kv.y) ||
                        twy_bf16x2_bad64(kv.z) || twy_bf16x2_bad64(kv.w)) bad = true;
                }
                u32 sw = (c4 ^ (r & 7u)) << 2u;
                *reinterpret_cast<uint4*>(&sm.buf_k[r][sw]) = kv;
                *reinterpret_cast<uint4*>(&sm.work_a.buf_q[r][sw]) = qv;
            }
        } else {
#pragma unroll 1
            for (u32 it = 0u; it < 16u; it++) {
                u32 lin = tid + (it << 7u), r = lin >> 6u, cu = lin & 63u;
                float2 kv = make_float2(0.0f, 0.0f), qv = make_float2(0.0f, 0.0f);
                if (r < cnt) {
                    u64 p_idx = (u64(sm.row_idx[r]) * u64(kv_heads) + u64(kh)) * 64ull + u64(cu);
                    kv = twy_load_pair(k, p_idx, k_fmt); qv = twy_load_pair(q, p_idx, q_fmt);
                    if (!(fabsf(kv.x) <= 64.0f && fabsf(kv.y) <= 64.0f)) bad = true;
                }
                u32 sw = twy_sw64(r, cu);
                sm.buf_k[r][sw] = twy_pack_bf16(kv.x, kv.y);
                sm.work_a.buf_q[r][sw] = twy_pack_bf16(qv.x, qv.y);
            }
        }
        twy_pack_s0_hilo(sm.work_b.buf_s, s_reg, warp, g, t);
        __syncthreads();

        u32 r0 = (wm << 4u) + g, r1 = r0 + 8u;
        u32 a_k = twy_smem_addr(&sm.buf_k[0][0]), a_q = twy_smem_addr(&sm.work_a.buf_q[0][0]);
        {
            float kk[2][4] = {{0}}, qk[2][4] = {{0}};
            twy_gemm_kk_qk_k64(kk, qk, a_k, a_q, wm << 4u, wn << 4u);
            float gr0 = twy_aux(sm, 0u, r0), gr1 = twy_aux(sm, 0u, r1);
            float br0 = twy_aux(sm, 1u, r0), br1 = twy_aux(sm, 1u, r1);
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 c0 = (wn << 4u) + (ni << 3u) + (t << 1u), c1 = c0 + 1u;
                float gc0 = twy_aux(sm, 0u, c0), gc1 = twy_aux(sm, 0u, c1);
                if (r0 < cnt) {
                    float d00 = br0 * kk[ni][0], d01 = br0 * kk[ni][1];
                    if (c0 == r0 && !(d00 >= -1.0f && d00 <= 2.0f)) bad = true;
                    if (c1 == r0 && !(d01 >= -1.0f && d01 <= 2.0f)) bad = true;
                }
                if (r1 < cnt) {
                    float d10 = br1 * kk[ni][2], d11 = br1 * kk[ni][3];
                    if (c0 == r1 && !(d10 >= -1.0f && d10 <= 2.0f)) bad = true;
                    if (c1 == r1 && !(d11 >= -1.0f && d11 <= 2.0f)) bad = true;
                }
                float e00 = (r0 < cnt && c0 <= r0) ? __expf(gr0 - gc0) : 0.0f;
                float e01 = (r0 < cnt && c1 <= r0) ? __expf(gr0 - gc1) : 0.0f;
                float e10 = (r1 < cnt && c0 <= r1) ? __expf(gr1 - gc0) : 0.0f;
                float e11 = (r1 < cnt && c1 <= r1) ? __expf(gr1 - gc1) : 0.0f;
                float l00 = (c0 < r0) ? (br0 * e00 * kk[ni][0]) : 0.0f;
                float l01 = (c1 < r0) ? (br0 * e01 * kk[ni][1]) : 0.0f;
                float l10 = (c0 < r1) ? (br1 * e10 * kk[ni][2]) : 0.0f;
                float l11 = (c1 < r1) ? (br1 * e11 * kk[ni][3]) : 0.0f;
                if (!(fabsf(l00) <= 4.0f && fabsf(l01) <= 4.0f &&
                      fabsf(l10) <= 4.0f && fabsf(l11) <= 4.0f)) bad = true;
                sm.work_lcq.tri.L[r0][twy_sw32(r0, c0)] = l00;
                sm.work_lcq.tri.L[r0][twy_sw32(r0, c1)] = l01;
                sm.work_lcq.tri.L[r1][twy_sw32(r1, c0)] = l10;
                sm.work_lcq.tri.L[r1][twy_sw32(r1, c1)] = l11;
                if (c0 <= r0) sm.work_lcq.tri.CQ[r0][twy_sw32(r0, c0)] = e00 * qk[ni][0];
                if (c1 <= r0) sm.work_lcq.tri.CQ[r0][twy_sw32(r0, c1)] = e01 * qk[ni][1];
                if (c0 <= r1) sm.work_lcq.tri.CQ[r1][twy_sw32(r1, c0)] = e10 * qk[ni][2];
                if (c1 <= r1) sm.work_lcq.tri.CQ[r1][twy_sw32(r1, c1)] = e11 * qk[ni][3];
            }
        }
        if (__syncthreads_or(bad ? 1 : 0) != 0) {
#pragma unroll 1
            for (u32 step = 0u; step < cnt; step++) {
                twy_seq_step(sm, s_reg, q, k, v, decay, rate, out, scale, heads, kv_heads, width,
                             h, kh, v_base, sm.row_idx[step], io_mask, tid, warp, g, t);
            }
            continue;
        }

        // Fused S0 projections using pre-packed hi+lo tiles.
        float pk[4] = {0.0f, 0.0f, 0.0f, 0.0f}, pq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        twy_gemm_kq_s_k64(pk, pq, a_k, a_q, twy_smem_addr(&sm.work_b.buf_s[0][0][0]),
                          twy_smem_addr(&sm.work_b.buf_s[1][0][0]), wm << 4u, wn << 3u);
        __syncthreads();

        // Populate RHS and inter-chunk query projections (buf_q is now dead).
        u32 c0 = (wn << 3u) + (t << 1u), c1 = c0 + 1u;
        u32 rows2[2] = {r0, r1};
#pragma unroll
        for (u32 ri = 0u; ri < 2u; ri++) {
            u32 rr = rows2[ri];
            float br = twy_aux(sm, 1u, rr), eg = twy_aux(sm, 2u, rr);
            float pk0 = pk[ri << 1u], pk1 = pk[(ri << 1u) + 1u];
            float pq0 = pq[ri << 1u], pq1 = pq[(ri << 1u) + 1u];
            if (rr < cnt && v_base + c1 < width) {
                u64 v_off = (u64(sm.row_idx[rr]) * u64(heads) + u64(h)) * u64(width)
                          + u64(v_base + c0);
                float2 vv = ((v_off & 1ull) == 0ull)
                    ? twy_load_pair(v, v_off >> 1u, v_fmt)
                    : make_float2(twy_load_io(v, v_off, v_fmt),
                                  twy_load_io(v, v_off + 1ull, v_fmt));
                sm.work_a.solve.rhs[rr][c0] = br * (vv.x - eg * pk0);
                sm.work_a.solve.rhs[rr][c1] = br * (vv.y - eg * pk1);
                sm.work_a.solve.out_s0[rr][c0] = eg * pq0;
                sm.work_a.solve.out_s0[rr][c1] = eg * pq1;
            } else {
                if (rr < cnt && v_base + c0 < width) {
                    u64 v_off = (u64(sm.row_idx[rr]) * u64(heads) + u64(h)) * u64(width)
                              + u64(v_base + c0);
                    sm.work_a.solve.rhs[rr][c0] = br * (twy_load_io(v, v_off, v_fmt) - eg * pk0);
                    sm.work_a.solve.out_s0[rr][c0] = eg * pq0;
                } else {
                    sm.work_a.solve.rhs[rr][c0] = 0.0f; sm.work_a.solve.out_s0[rr][c0] = 0.0f;
                }
                sm.work_a.solve.rhs[rr][c1] = 0.0f; sm.work_a.solve.out_s0[rr][c1] = 0.0f;
            }
        }
        __syncthreads();

        twy_invert_32x32(sm.work_lcq.tri.L, cnt, tid, warp, lane);

        // Exact F32 U = T @ RHS (paired rows).
        u32 r_lo = tid >> 3u, r_hi = 31u - r_lo, col0 = (tid & 7u) << 1u, col1 = col0 + 1u;
        {
            float u0a = 0.0f, u1a = 0.0f, u0b = 0.0f, u1b = 0.0f;
            if (r_lo < cnt) {
                for (u32 a = 0u; a <= r_lo; a++) {
                    float tv = sm.work_lcq.tri.L[r_lo][twy_sw32(r_lo, a)];
                    u0a = fmaf(tv, sm.work_a.solve.rhs[a][col0], u0a);
                    u1a = fmaf(tv, sm.work_a.solve.rhs[a][col1], u1a);
                }
            }
            if (r_hi < cnt) {
                for (u32 a = 0u; a <= r_hi; a++) {
                    float tv = sm.work_lcq.tri.L[r_hi][twy_sw32(r_hi, a)];
                    u0b = fmaf(tv, sm.work_a.solve.rhs[a][col0], u0b);
                    u1b = fmaf(tv, sm.work_a.solve.rhs[a][col1], u1b);
                }
            }
            sm.work_a.solve.u_sol[r_lo][col0] = (r_lo < cnt) ? u0a : 0.0f;
            sm.work_a.solve.u_sol[r_lo][col1] = (r_lo < cnt) ? u1a : 0.0f;
            sm.work_a.solve.u_sol[r_hi][col0] = (r_hi < cnt) ? u0b : 0.0f;
            sm.work_a.solve.u_sol[r_hi][col1] = (r_hi < cnt) ? u1b : 0.0f;
        }
        __syncthreads();

        // Combine inter/intra-chunk outputs in F32 (paired rows).
        {
            u32 pr_rows[2] = {r_lo, r_hi};
#pragma unroll
            for (u32 ri = 0u; ri < 2u; ri++) {
                u32 m = pr_rows[ri];
                if (m < cnt && v_base + col0 < width) {
                    float o0 = sm.work_a.solve.out_s0[m][col0];
                    float o1 = sm.work_a.solve.out_s0[m][col1];
                    for (u32 a = 0u; a <= m; a++) {
                        float cv = sm.work_lcq.tri.CQ[m][twy_sw32(m, a)];
                        o0 = fmaf(cv, sm.work_a.solve.u_sol[a][col0], o0);
                        o1 = fmaf(cv, sm.work_a.solve.u_sol[a][col1], o1);
                    }
                    u64 off = (u64(sm.row_idx[m]) * u64(heads) + u64(h)) * u64(width)
                            + u64(v_base + col0);
                    twy_store_pair(out, off, o0 * scale, o1 * scale, o_fmt, v_base + col1 < width);
                }
            }
        }

        if (store == 0u && sm.meta[7] >= rows) break;
        // Stage cdec into dead rhs before overwriting work_lcq.
        float dec_leaf = twy_aux(sm, 2u, leaf);
        if (warp == 0u) {
            sm.work_a.solve.rhs[lane >> 4u][lane & 15u] = twy_aux(sm, 3u, lane);
        }
        __syncthreads();

        // Decay state and apply rank-cnt hi+lo MMA update.
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                s_reg[mi][ni][0] *= dec_leaf; s_reg[mi][ni][1] *= dec_leaf;
                s_reg[mi][ni][2] *= dec_leaf; s_reg[mi][ni][3] *= dec_leaf;
            }
        }
#pragma unroll 1
        for (u32 it = 0u; it < 8u; it++) {
            u32 lin = tid + (it << 7u), dp = lin >> 4u, ap = lin & 15u;
            u32 a0 = ap << 1u, a1 = a0 + 1u, d0 = dp << 1u;
            u32 pk0 = sm.buf_k[a0][twy_sw64(a0, dp)], pk1 = sm.buf_k[a1][twy_sw64(a1, dp)];
            float s0 = sm.work_a.solve.rhs[a0 >> 4u][a0 & 15u];
            float s1 = sm.work_a.solve.rhs[a1 >> 4u][a1 & 15u];
            u32 hi0, lo0, hi1, lo1;
            twy_pack_hilo(prim::from_bf16(u16(pk0)) * s0, prim::from_bf16(u16(pk1)) * s1, hi0, lo0);
            twy_pack_hilo(prim::from_bf16(u16(pk0 >> 16u)) * s0,
                          prim::from_bf16(u16(pk1 >> 16u)) * s1, hi1, lo1);
            u32 sw0 = twy_sw16(d0, ap), sw1 = twy_sw16(d0 + 1u, ap);
            sm.work_lcq.kdec_hi[d0][sw0] = hi0; sm.work_b.kdec_lo[d0][sw0] = lo0;
            sm.work_lcq.kdec_hi[d0 + 1u][sw1] = hi1; sm.work_b.kdec_lo[d0 + 1u][sw1] = lo1;
        }
#pragma unroll 1
        for (u32 it = 0u; it < 2u; it++) {
            u32 lin = tid + (it << 7u), j = lin >> 4u, ap = lin & 15u;
            u32 a0 = ap << 1u, a1 = a0 + 1u;
            float u0 = (a0 < cnt) ? sm.work_a.solve.u_sol[a0][j] : 0.0f;
            float u1 = (a1 < cnt) ? sm.work_a.solve.u_sol[a1][j] : 0.0f;
            u32 hi, lo;
            twy_pack_hilo(u0, u1, hi, lo);
            u32 sw = twy_sw16(j, ap);
            sm.work_a.solve.u_hilo[0][j][sw] = hi;
            sm.work_a.solve.u_hilo[1][j][sw] = lo;
        }
        __syncthreads();

        twy_gemm_state_update(
            s_reg, twy_smem_addr(&sm.work_lcq.kdec_hi[0][0]),
            twy_smem_addr(&sm.work_b.kdec_lo[0][0]),
            twy_smem_addr(&sm.work_a.solve.u_hilo[0][0][0]),
            twy_smem_addr(&sm.work_a.solve.u_hilo[1][0][0]),
            warp, (cnt <= 16u) ? 1u : 2u);
        __syncthreads();
    }

    if (store != 0u && sm.meta[4] != 0u) {
        twy_store_s(s_reg, keep, state_base, width, v_base, warp, g, t);
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

}  // namespace

// Linear-chain BF16/F16 scalar-decay WY entry point.
extern "C" __global__ __launch_bounds__(TWY_THREADS, TWY_GROUPS) void cuda_delta_tree_wy_128(
    const void* q, const void* k, const void* v, const void* decay, const void* rate,
    const u32* slots, const u32* positions, const float* state, void* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows,
    u32 store, u32 io_mask) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    twy_run(
        q, k, v, decay, rate, slots, positions, state, out, keep,
        scale, seqs, heads, kv_heads, width, rows, store, io_mask);
#else
    (void)q; (void)k; (void)v; (void)decay; (void)rate;
    (void)slots; (void)positions; (void)state; (void)out; (void)keep;
    (void)scale; (void)seqs; (void)heads; (void)kv_heads;
    (void)width; (void)rows; (void)store; (void)io_mask;
#endif
}

#endif  // defined(TESSERA_CUDA)
