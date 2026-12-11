// 1-CTA cooperative CUDA Tensor-Core full attention for head_dim = 512.

#include <tessera/1/core>
#include <tessera/1/mma>

using namespace tessera;
#if defined(TESSERA_CUDA)

#ifndef D512_KT
#define D512_KT 2
#endif

namespace {

constexpr u32 D512_WARPS = 8u;
constexpr u32 D512_THREADS = D512_WARPS * 32u;
constexpr u32 D512_BQ = 64u;
// Keys per step: 16-key tiles times `D512_KT`.
constexpr u32 D512_BK = 16u * u32(D512_KT);
constexpr u32 D512_NT = D512_BK / 8u;
constexpr u32 D512_HD = 512u;
// Padded row: ldmatrix rows land in distinct banks.
constexpr u32 D512_ROW = D512_HD + 8u;
// A warp owns 16 query rows and half the columns.
constexpr u32 D512_HALF = 256u;
constexpr u32 D512_KS = D512_HALF / 16u;
constexpr float D512_NEG_INF = -1e30f;
constexpr float D512_LOG2E = 1.4426950408889634f;

using D512In = u16;
#ifdef D512_Y_BF16
using D512Out = u16;
#else
using D512Out = float;
#endif

TESSERA_FN float d512_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

TESSERA_FN u32 d512_pack2(float lo, float hi) {
    return mma::f32x2_to_bf16x2(lo, hi);
}

TESSERA_FN void d512_mma(float d[4], const u32 a[4], const u32 b[2]) {
    mma::mma_staged_m16n8k16(d, a, b);
}

TESSERA_FN void d512_store_pair(D512Out* p, float a, float b) {
#ifdef D512_Y_BF16
    *reinterpret_cast<u32*>(p) = mma::f32x2_to_bf16x2(a, b);
#else
    *reinterpret_cast<float2*>(p) = make_float2(a, b);
#endif
}

TESSERA_FN void d512_cp16(void* dst, const void* src, u32 bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 a = u32(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(src), "r"(bytes)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(dst) =
        bytes ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

TESSERA_FN void d512_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

TESSERA_FN void d512_cp_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

TESSERA_FN void d512_cp_wait1() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}

// Async BF16 stage of `[BK, 512]`, zero past `k_len`.
TESSERA_FN void d512_issue_kv(
    u16 (*dst)[D512_ROW],
    const D512In* src,
    u32 k0,
    u32 k_len,
    u32 kv_heads,
    u32 hkv,
    u32 tid) {
#pragma unroll
    for (u32 it = 0u; it < D512_BK * 64u / D512_THREADS; it++) {
        u32 idx = tid + it * D512_THREADS;
        u32 r = idx >> 6u;
        u32 col = (idx & 63u) << 3u;
        u32 kr = k0 + r;
        const u16* gp = src + (u64(kr < k_len ? kr : 0u) * kv_heads + hkv) * D512_HD + col;
        d512_cp16(&dst[r][col], gp, (kr < k_len) ? 16u : 0u);
    }
    d512_cp_commit();
}

}  // namespace

#define D512_MIN_BLK 1
extern "C" __global__ __launch_bounds__(D512_THREADS, D512_MIN_BLK) void cuda_flash_d512_k(
    const D512In* __restrict__ q,
    const D512In* __restrict__ k,
    const D512In* __restrict__ v,
    D512Out* __restrict__ out,
    float scale,
    u32 seqs,
    u32 q_len,
    u32 k_len,
    u32 heads,
    u32 kv_heads) {
    extern __shared__ u16 smem[];
    u16 (*s_k)[D512_ROW] = reinterpret_cast<u16 (*)[D512_ROW]>(smem);
    u16 (*s_v)[D512_ROW] = reinterpret_cast<u16 (*)[D512_ROW]>(smem + D512_BK * D512_ROW);
    // Q staging aliases `s_k` and `s_v`.
    u16 (*s_q)[D512_ROW] = s_k;
    // Partial scores, one slot per warp, exchanged in pairs.
    float (*s_x)[D512_NT * 4u][32] =
        reinterpret_cast<float (*)[D512_NT * 4u][32]>(smem + 2u * D512_BK * D512_ROW);

    u32 sh = blockIdx.x;
    u32 seq = sh / heads;
    u32 hq = sh - seq * heads;
    if (seq >= seqs) return;
    u32 hkv = hq / (heads / kv_heads);
    u32 q0 = blockIdx.y * D512_BQ;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 wm = warp >> 1u;
    u32 d_base = (warp & 1u) * D512_HALF;
    float sc_l2 = scale * D512_LOG2E;

    const D512In* q_seq = q + u64(seq) * u64(q_len) * u64(heads) * D512_HD;
    const D512In* k_seq = k + u64(seq) * u64(k_len) * u64(kv_heads) * D512_HD;
    const D512In* v_seq = v + u64(seq) * u64(k_len) * u64(kv_heads) * D512_HD;
    D512Out* o_seq = out + u64(seq) * u64(q_len) * u64(heads) * D512_HD;

    // Stage scaled Q, then keep each warp's slice in registers.
    for (u32 i = tid; i < D512_BQ * (D512_HD / 4u); i += D512_THREADS) {
        u32 r = i >> 7u;
        u32 col = (i & 127u) << 2u;
        u32 qr = q0 + r;
        u32 p0 = 0u, p1 = 0u;
        if (qr < q_len) {
            const D512In* qp = q_seq + (u64(qr) * heads + hq) * D512_HD + col;
            uint2 h = *reinterpret_cast<const uint2*>(qp);
            p0 = d512_pack2(
                __uint_as_float(h.x << 16u) * sc_l2,
                __uint_as_float(h.x & 0xFFFF0000u) * sc_l2);
            p1 = d512_pack2(
                __uint_as_float(h.y << 16u) * sc_l2,
                __uint_as_float(h.y & 0xFFFF0000u) * sc_l2);
        }
        *reinterpret_cast<uint2*>(&s_q[r][col]) = make_uint2(p0, p1);
    }
    prim::block_sync();
    u32 qf[D512_KS][4];
    {
        u32 row = wm * 16u + (lane & 15u);
        u32 col = d_base + ((lane >> 4u) << 3u);
#pragma unroll
        for (u32 ks = 0u; ks < D512_KS; ks++) {
            mma::ldmatrix_x4(qf[ks], &s_q[row][col + (ks << 4u)]);
        }
    }
    prim::block_sync();
    if (k_len > 0u) d512_issue_kv(s_k, k_seq, 0u, k_len, kv_heads, hkv, tid);

    float o_acc[D512_HALF / 8u][4] = {};
    float m_max0 = D512_NEG_INF, m_max1 = D512_NEG_INF;
    float l_sum0 = 0.0f, l_sum1 = 0.0f;

    u32 k_row_l = (lane & 7u) + ((lane >> 4u) << 3u);
    u32 k_col_l = d_base + (((lane >> 3u) & 1u) << 3u);
    u32 v_row_l = lane & 15u;
    u32 v_col_l = d_base + ((lane >> 4u) << 3u);
    u32 c_pair = (lane & 3u) << 1u;
    u32 mine = warp;
    u32 pair = warp ^ 1u;

    for (u32 k0 = 0u; k0 < k_len; k0 += D512_BK) {
        bool has_next = (k0 + D512_BK) < k_len;
        // K(cur) landed, and every warp left the last P @ V.
        d512_cp_wait0();
        prim::block_sync();
        d512_issue_kv(s_v, v_seq, k0, k_len, kv_heads, hkv, tid);

        // Partial Q @ K^T over this warp's half of the head.
        float sc[D512_NT][4] = {};
#pragma unroll
        for (u32 ks = 0u; ks < D512_KS; ks++) {
#pragma unroll
            for (u32 kt = 0u; kt < u32(D512_KT); kt++) {
                u32 kb[4];
                u32 row = (kt << 4u) + k_row_l;
                mma::ldmatrix_x4(kb, &s_k[row][k_col_l + (ks << 4u)]);
                d512_mma(sc[kt * 2u], qf[ks], kb);
                d512_mma(sc[kt * 2u + 1u], qf[ks], kb + 2);
            }
        }
#pragma unroll
        for (u32 nt = 0u; nt < D512_NT; nt++) {
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) s_x[mine][nt * 4u + j][lane] = sc[nt][j];
        }
        // K(cur) is free and the partial scores are visible.
        prim::block_sync();
        if (has_next) d512_issue_kv(s_k, k_seq, k0 + D512_BK, k_len, kv_heads, hkv, tid);
#pragma unroll
        for (u32 nt = 0u; nt < D512_NT; nt++) {
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) sc[nt][j] += s_x[pair][nt * 4u + j][lane];
        }

        // Online softmax, overlapped with async V(cur) and K(next).
        float rmax0 = D512_NEG_INF, rmax1 = D512_NEG_INF;
        bool full = k0 + D512_BK <= k_len;
#pragma unroll
        for (u32 nt = 0u; nt < D512_NT; nt++) {
            if (!full) {
                u32 kp0 = k0 + (nt << 3u) + c_pair;
                if (kp0 >= k_len) { sc[nt][0] = D512_NEG_INF; sc[nt][2] = D512_NEG_INF; }
                if (kp0 + 1u >= k_len) { sc[nt][1] = D512_NEG_INF; sc[nt][3] = D512_NEG_INF; }
            }
            rmax0 = fmaxf(rmax0, fmaxf(sc[nt][0], sc[nt][1]));
            rmax1 = fmaxf(rmax1, fmaxf(sc[nt][2], sc[nt][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

        float m_new0 = fmaxf(m_max0, rmax0);
        float m_new1 = fmaxf(m_max1, rmax1);
        float a0 = (m_max0 > -1e20f) ? d512_exp2(m_max0 - m_new0) : 0.0f;
        float a1 = (m_max1 > -1e20f) ? d512_exp2(m_max1 - m_new1) : 0.0f;
        if (__any_sync(0xffffffffu, a0 != 1.0f)) {
#pragma unroll
            for (u32 dt = 0u; dt < D512_HALF / 8u; dt++) {
                o_acc[dt][0] *= a0;
                o_acc[dt][1] *= a0;
            }
        }
        if (__any_sync(0xffffffffu, a1 != 1.0f)) {
#pragma unroll
            for (u32 dt = 0u; dt < D512_HALF / 8u; dt++) {
                o_acc[dt][2] *= a1;
                o_acc[dt][3] *= a1;
            }
        }
        l_sum0 *= a0;
        l_sum1 *= a1;

        u32 pf[D512_KT][4];
        float rsum0 = 0.0f, rsum1 = 0.0f;
#pragma unroll
        for (u32 kt = 0u; kt < u32(D512_KT); kt++) {
            float p[2][4];
#pragma unroll
            for (u32 h = 0u; h < 2u; h++) {
                u32 nt = kt * 2u + h;
                p[h][0] = d512_exp2(sc[nt][0] - m_new0);
                p[h][1] = d512_exp2(sc[nt][1] - m_new0);
                p[h][2] = d512_exp2(sc[nt][2] - m_new1);
                p[h][3] = d512_exp2(sc[nt][3] - m_new1);
            }
            rsum0 += (p[0][0] + p[0][1]) + (p[1][0] + p[1][1]);
            rsum1 += (p[0][2] + p[0][3]) + (p[1][2] + p[1][3]);
            pf[kt][0] = d512_pack2(p[0][0], p[0][1]);
            pf[kt][1] = d512_pack2(p[0][2], p[0][3]);
            pf[kt][2] = d512_pack2(p[1][0], p[1][1]);
            pf[kt][3] = d512_pack2(p[1][2], p[1][3]);
        }
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
        l_sum0 += rsum0;
        l_sum1 += rsum1;
        m_max0 = m_new0;
        m_max1 = m_new1;

        if (has_next) d512_cp_wait1();
        else d512_cp_wait0();
        // V(cur) is visible.
        prim::block_sync();

        // P @ V: each warp accumulates its 256 output columns.
#pragma unroll
        for (u32 kt = 0u; kt < u32(D512_KT); kt++) {
            u32 row = (kt << 4u) + v_row_l;
#pragma unroll
            for (u32 dp = 0u; dp < D512_HALF / 16u; dp++) {
                u32 vb[4];
                mma::ldmatrix_x4_trans(vb, &s_v[row][v_col_l + (dp << 4u)]);
                d512_mma(o_acc[dp * 2u], pf[kt], vb);
                d512_mma(o_acc[dp * 2u + 1u], pf[kt], vb + 2);
            }
        }
    }

    u32 r = lane >> 2u;
    u32 qr0 = q0 + wm * 16u + r;
    u32 qr1 = qr0 + 8u;
    float inv0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
    float inv1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
    D512Out* op0 = (qr0 < q_len) ? (o_seq + (u64(qr0) * heads + hq) * D512_HD + d_base) : nullptr;
    D512Out* op1 = (qr1 < q_len) ? (o_seq + (u64(qr1) * heads + hq) * D512_HD + d_base) : nullptr;
#pragma unroll
    for (u32 dt = 0u; dt < D512_HALF / 8u; dt++) {
        u32 dc = dt * 8u + c_pair;
        if (op0 != nullptr) d512_store_pair(op0 + dc, o_acc[dt][0] * inv0, o_acc[dt][1] * inv0);
        if (op1 != nullptr) d512_store_pair(op1 + dc, o_acc[dt][2] * inv1, o_acc[dt][3] * inv1);
    }
}

#endif  // defined(TESSERA_CUDA)
