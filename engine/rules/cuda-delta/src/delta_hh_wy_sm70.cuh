// Volta HMMA884 and FP32 helpers for Householder WY prefill.

#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700

namespace hh70 {

using namespace tessera;

constexpr float PL1_UP = 0x1p11f;
constexpr float PL2_UP = 0x1p22f;
constexpr float PL1_DN = 0x1p-11f;
constexpr float PL2_DN = 0x1p-22f;

TESSERA_FN u32 pack2(float a, float b) {
    return mma::f32x2_to_f16x2(a, b);
}

TESSERA_FN void pack_hilo3(float a, float b, u32& hi, u32& lo, u32& rem) {
    hi = pack2(a, b);
    float ra = a - mma::f16_to_f32(hi & 0xFFFFu);
    float rb = b - mma::f16_to_f32(hi >> 16u);
    lo = pack2(ra * PL1_UP, rb * PL1_UP);
    float qa = ra - mma::f16_to_f32(lo & 0xFFFFu) * PL1_DN;
    float qb = rb - mma::f16_to_f32(lo >> 16u) * PL1_DN;
    rem = pack2(qa * PL2_UP, qb * PL2_UP);
}

TESSERA_FN u32 transpose(u32 x) {
    u32 lane = threadIdx.x & 31u;
    u32 r = lane >> 2u, c = lane & 3u;
    u32 src0 = (c << 3u) | (r >> 1u);
    u32 a = __shfl_sync(0xFFFFFFFFu, x, src0);
    u32 b = __shfl_sync(0xFFFFFFFFu, x, src0 | 4u);
    u32 hi = (r & 1u) << 4u;
    return ((a >> hi) & 0xFFFFu) | (((b >> hi) & 0xFFFFu) << 16u);
}

TESSERA_FN uint2 ld2(u32 base, u32 stride, u32 row, u32 step, u32 qp) {
    u32 cu = ((step << 3u) | (qp << 1u)) ^ ((row & 7u) << 2u);
    u32 addr = base + ((row * stride + cu) << 2u);
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr));
    return v;
}

TESSERA_FN u32 ld_k2(u32 a_k, u32 u0, u32 cu, u32 odd) {
    u32 off0 = (((u0 << 6u) | (cu ^ ((u0 & 7u) << 2u))) << 2u) | (odd << 1u);
    u32 off1 = ((((u0 + 1u) << 6u) | (cu ^ (((u0 + 1u) & 7u) << 2u))) << 2u) | (odd << 1u);
    u16 h0, h1;
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(h0) : "r"(a_k + off0));
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(h1) : "r"(a_k + off1));
    return u32(h0) | (u32(h1) << 16u);
}

TESSERA_FN void tf32_step(
    float acc[4], float abs_acc[4],
    float fa0, float fa1, float fa2, float fa3, float fb0, float fb1) {
    u32 lane = threadIdx.x & 31u, g = lane >> 2u, t = lane & 3u;
    u32 base_a = g << 2u, base_b = t << 3u;
#pragma unroll
    for (u32 kk = 0u; kk < 4u; kk++) {
        u32 sa = base_a | kk, sb0 = base_b | kk, sb1 = sb0 | 4u;
        float a0l = __shfl_sync(0xFFFFFFFFu, fa0, sa);
        float a1l = __shfl_sync(0xFFFFFFFFu, fa1, sa);
        float a0h = __shfl_sync(0xFFFFFFFFu, fa2, sa);
        float a1h = __shfl_sync(0xFFFFFFFFu, fa3, sa);
        float b0l = __shfl_sync(0xFFFFFFFFu, fb0, sb0);
        float b1l = __shfl_sync(0xFFFFFFFFu, fb0, sb1);
        float b0h = __shfl_sync(0xFFFFFFFFu, fb1, sb0);
        float b1h = __shfl_sync(0xFFFFFFFFu, fb1, sb1);
        acc[0] = fmaf(a0h, b0h, fmaf(a0l, b0l, acc[0]));
        acc[1] = fmaf(a0h, b1h, fmaf(a0l, b1l, acc[1]));
        acc[2] = fmaf(a1h, b0h, fmaf(a1l, b0l, acc[2]));
        acc[3] = fmaf(a1h, b1h, fmaf(a1l, b1l, acc[3]));
        abs_acc[0] = fmaf(fabsf(a0h), fabsf(b0h), fmaf(fabsf(a0l), fabsf(b0l), abs_acc[0]));
        abs_acc[1] = fmaf(fabsf(a0h), fabsf(b1h), fmaf(fabsf(a0l), fabsf(b1l), abs_acc[1]));
        abs_acc[2] = fmaf(fabsf(a1h), fabsf(b0h), fmaf(fabsf(a1l), fabsf(b0l), abs_acc[2]));
        abs_acc[3] = fmaf(fabsf(a1h), fabsf(b1h), fmaf(fabsf(a1l), fabsf(b1l), abs_acc[3]));
    }
}

template <bool DUAL, bool CLAMP_Q>
TESSERA_FN void gemm_ab(
    float c0[2][4], float c1[2][4], u32 a0, u32 a1, u32 b_base, u32 mb0, u32 mb1, u32 nb) {
    u32 lane = threadIdx.x & 31u;
    u32 r = mma::sm70_qp_r(lane), qp = mma::sm70_qp_id(lane);
    mma::Sm70Acc q0[2], q1[2];
    q0[0].zero(); q0[1].zero();
    if constexpr (DUAL) { q1[0].zero(); q1[1].zero(); }
#pragma unroll 1
    for (u32 step = 0u; step < 8u; step++) {
        uint2 b0 = ld2(b_base, 64u, nb + r, step, qp);
        uint2 b1 = ld2(b_base, 64u, nb + 8u + r, step, qp);
        u32 kb0[2] = {b0.x, b0.y}, kb1[2] = {b1.x, b1.y};
        uint2 v0 = ld2(a0, 64u, mb0 + r, step, qp);
        uint2 v1 = (CLAMP_Q && mb0 == 16u) ? v0 : ld2(a0, 64u, mb0 + 8u + r, step, qp);
        u32 ka0[4] = {v0.x, v0.y, v1.x, v1.y};
        q0[0].mma_qp(ka0, kb0);
        q0[1].mma_qp(ka0, kb1);
        if constexpr (DUAL) {
            uint2 w0 = ld2(a1, 64u, mb1 + r, step, qp);
            uint2 w1 = ld2(a1, 64u, mb1 + 8u + r, step, qp);
            u32 ka1[4] = {w0.x, w0.y, w1.x, w1.y};
            q1[0].mma_qp(ka1, kb0);
            q1[1].mma_qp(ka1, kb1);
        }
    }
    q0[0].flush_add(c0[0], lane);
    q0[1].flush_add(c0[1], lane);
    if constexpr (DUAL) {
        q1[0].flush_add(c1[0], lane);
        q1[1].flush_add(c1[1], lane);
    }
}

template <bool CLAMP_A>
TESSERA_FN void gemm_s(
    float acc[4], u32 a_base, u32 s_hi, u32 s_lo, u32 s_rem, u32 mb, u32 nb, u32 lane) {
    u32 r = mma::sm70_qp_r(lane), qp = mma::sm70_qp_id(lane), br = nb + r;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (u32 pl = 0u; pl < 3u; pl++) {
        u32 b_pl = (pl == 0u) ? s_rem : ((pl == 1u) ? s_lo : s_hi);
        float s = (pl == 0u) ? PL2_DN : ((pl == 1u) ? PL1_DN : 1.0f);
        mma::Sm70Acc q;
        q.zero();
#pragma unroll 1
        for (u32 step = 0u; step < 8u; step++) {
            uint2 b0 = ld2(b_pl, 64u, br, step, qp);
            uint2 a0 = ld2(a_base, 64u, mb + r, step, qp);
            uint2 a1 = (CLAMP_A && mb == 16u) ? a0 : ld2(a_base, 64u, mb + 8u + r, step, qp);
            u32 qa[4] = {a0.x, a0.y, a1.x, a1.y}, qb[2] = {b0.x, b0.y};
            q.mma_qp(qa, qb);
        }
        float t[4];
        q.flush_store(t, lane);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) sum[i] = fmaf(s, t[i], sum[i]);
    }
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) acc[i] += sum[i];
}

template <bool CLAMP_A24>
TESSERA_FN void gemm_v8(
    float acc[4], u32 a_base, u32 s_hi, u32 s_lo, u32 s_rem, u32 mb, u32 lane) {
    gemm_s<CLAMP_A24>(acc, a_base, s_hi, s_lo, s_rem, mb, 0u, lane);
}

template <bool DO_Q>
TESSERA_FN void gemm_v16(
    float pk[4], float pq[4], u32 a_k, u32 a_q, u32 a_s_hi, u32 a_s_lo, u32 a_s_rem,
    u32 mb, u32 nb, u32 lane) {
    gemm_s<false>(pk, a_k, a_s_hi, a_s_lo, a_s_rem, mb, nb, lane);
    if constexpr (DO_Q) {
        gemm_s<true>(pq, a_q, a_s_hi, a_s_lo, a_s_rem, mb, nb, lane);
    }
}

template <u32 NT>
TESSERA_FN void state_upd(
    float s_reg[NT][4], u32 a_k, u32 a_ud_hi, u32 a_ud_lo, u32 a_ud_rem,
    u32 warp, u32 lane, u32 k_steps) {
    u32 r = mma::sm70_qp_r(lane), qp = mma::sm70_qp_id(lane);
    u32 cu0 = (warp << 3u) + (r >> 1u), cu1 = cu0 + 4u, odd = r & 1u;
    float acc[NT][4] = {};
#pragma unroll 1
    for (u32 pl = 0u; pl < 3u; pl++) {
        u32 u_pl = (pl == 0u) ? a_ud_rem : ((pl == 1u) ? a_ud_lo : a_ud_hi);
        float s = (pl == 0u) ? PL2_DN : ((pl == 1u) ? PL1_DN : 1.0f);
        mma::Sm70Acc q[NT];
        mma::sm70_zero<NT>(q);
#pragma unroll 1
        for (u32 step = 0u; step < k_steps; step++) {
            u32 u0 = (step << 4u) + (qp << 2u);
            u32 ka[4] = {
                ld_k2(a_k, u0, cu0, odd), ld_k2(a_k, u0 + 2u, cu0, odd),
                ld_k2(a_k, u0, cu1, odd), ld_k2(a_k, u0 + 2u, cu1, odd)};
#pragma unroll
            for (u32 ni = 0u; ni < NT; ni++) {
                uint2 b0 = ld2(u_pl, 32u, (ni << 3u) + r, step, qp);
                u32 qb[2] = {b0.x, b0.y};
                q[ni].mma_qp(ka, qb);
            }
        }
#pragma unroll
        for (u32 ni = 0u; ni < NT; ni++) {
            float t[4];
            q[ni].flush_store(t, lane);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) acc[ni][i] = fmaf(s, t[i], acc[ni][i]);
        }
    }
#pragma unroll
    for (u32 ni = 0u; ni < NT; ni++) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) s_reg[ni][i] += acc[ni][i];
    }
}

}  // namespace hh70

#endif
