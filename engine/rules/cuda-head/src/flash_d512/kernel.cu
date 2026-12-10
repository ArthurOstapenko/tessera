// 1-CTA cooperative CUDA Tensor-Core full attention for head_dim = 512.

#include <tessera/1/core>
#include <tessera/1/mma>

using namespace tessera;
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 D512_WARPS = 16u;
constexpr u32 D512_THREADS = D512_WARPS * 32u;
constexpr u32 D512_BQ = 64u;
constexpr u32 D512_BK = 16u;
constexpr u32 D512_HD = 512u;
constexpr u32 D512_SLICE = 128u;
constexpr float D512_NEG_INF = -1e30f;
constexpr float D512_LOG2E = 1.4426950408889634f;

#ifdef D512_X_BF16
using D512In = u16;
#else
using D512In = float;
#endif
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

TESSERA_FN u32 d512_swiz(u32 row, u32 col_in_128) {
    return col_in_128 ^ ((row & 7u) << 3u);
}

TESSERA_FN u32 d512_pack2(float lo, float hi) {
#ifdef D512_X_BF16
    return mma::f32x2_to_bf16x2(lo, hi);
#else
    return prim::to_fp16x2(lo, hi);
#endif
}

TESSERA_FN void d512_mma(float d[4], const u32 a[4], const u32 b[2]) {
#ifdef D512_X_BF16
    mma::mma_staged_m16n8k16(d, a, b);
#else
    mma::mma_m16n8k16(d, a, b);
#endif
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

// Issues async (BF16) or direct (F32->F16) stage of `[BK=16, 512]`.
TESSERA_FN void d512_issue_kv(
    u16 (*dst)[D512_HD],
    const D512In* src,
    u32 k0,
    u32 k_len,
    u32 kv_heads,
    u32 hkv,
    u32 tid) {
#ifdef D512_X_BF16
    // 16 rows x 64 bf16x8 chunks, 2 per thread.
#pragma unroll
    for (u32 it = 0u; it < 2u; it++) {
        u32 idx = tid + it * D512_THREADS;
        u32 r = idx >> 6u;
        u32 col = (idx & 63u) << 3u;
        u32 kr = k0 + r;
        u32 dc = col >> 7u;
        u32 c128 = col & 127u;
        const u16* gp = src + (u64(kr) * kv_heads + hkv) * D512_HD + col;
        d512_cp16(&dst[r][(dc << 7u) + d512_swiz(r, c128)], gp, (kr < k_len) ? 16u : 0u);
    }
    d512_cp_commit();
#else
    // 16 rows x 128 f32x4 chunks, 4 per thread.
#pragma unroll
    for (u32 it = 0u; it < 4u; it++) {
        u32 idx = tid + it * D512_THREADS;
        u32 r = idx >> 7u;
        u32 col = (idx & 127u) << 2u;
        u32 kr = k0 + r;
        u32 p0 = 0u, p1 = 0u;
        if (kr < k_len) {
            float4 v = *reinterpret_cast<const float4*>(
                src + (u64(kr) * kv_heads + hkv) * D512_HD + col);
            p0 = prim::to_fp16x2(v.x, v.y);
            p1 = prim::to_fp16x2(v.z, v.w);
        }
        u32 dc = col >> 7u;
        u32 c128 = col & 127u;
        *reinterpret_cast<uint2*>(&dst[r][(dc << 7u) + d512_swiz(r, c128)]) = make_uint2(p0, p1);
    }
#endif
}

}  // namespace

extern "C" __global__ __launch_bounds__(D512_THREADS, 1) void cuda_flash_d512_k(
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
    u16 (*s_q)[D512_HD] = reinterpret_cast<u16 (*)[D512_HD]>(smem);
    u16 (*s_k)[D512_HD] = reinterpret_cast<u16 (*)[D512_HD]>(smem + D512_BQ * D512_HD);
    u16 (*s_v)[D512_HD] =
        reinterpret_cast<u16 (*)[D512_HD]>(smem + (D512_BQ + D512_BK) * D512_HD);
    // Split-K partial score buffer aliases `s_k` (16 KB).
    float (*s_sc)[4][8][32] = reinterpret_cast<float (*)[4][8][32]>(s_k);

    u32 sh = blockIdx.x;
    u32 seq = sh / heads;
    u32 hq = sh - seq * heads;
    if (seq >= seqs) return;
    u32 hkv = hq / (heads / kv_heads);
    u32 q0 = blockIdx.y * D512_BQ;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 wm = warp >> 2u;
    u32 wd = warp & 3u;
    u32 d_base = wd << 7u;
    float sc_l2 = scale * D512_LOG2E;

    const D512In* q_seq = q + u64(seq) * u64(q_len) * u64(heads) * D512_HD;
    const D512In* k_seq = k + u64(seq) * u64(k_len) * u64(kv_heads) * D512_HD;
    const D512In* v_seq = v + u64(seq) * u64(k_len) * u64(kv_heads) * D512_HD;
    D512Out* o_seq = out + u64(seq) * u64(q_len) * u64(heads) * D512_HD;

    // Load scaled Q tile [64, 512] into SMEM once.
    for (u32 i = tid; i < D512_BQ * (D512_HD / 4u); i += D512_THREADS) {
        u32 r = i >> 7u;
        u32 col = (i & 127u) << 2u;
        u32 qr = q0 + r;
        u32 p0 = 0u, p1 = 0u;
        if (qr < q_len) {
            const D512In* qp = q_seq + (u64(qr) * heads + hq) * D512_HD + col;
#ifdef D512_X_BF16
            uint2 h = *reinterpret_cast<const uint2*>(qp);
            p0 = d512_pack2(
                __uint_as_float(h.x << 16u) * sc_l2,
                __uint_as_float(h.x & 0xFFFF0000u) * sc_l2);
            p1 = d512_pack2(
                __uint_as_float(h.y << 16u) * sc_l2,
                __uint_as_float(h.y & 0xFFFF0000u) * sc_l2);
#else
            float4 vf = *reinterpret_cast<const float4*>(qp);
            p0 = d512_pack2(vf.x * sc_l2, vf.y * sc_l2);
            p1 = d512_pack2(vf.z * sc_l2, vf.w * sc_l2);
#endif
        }
        u32 dc = col >> 7u;
        u32 c128 = col & 127u;
        *reinterpret_cast<uint2*>(&s_q[r][(dc << 7u) + d512_swiz(r, c128)]) = make_uint2(p0, p1);
    }
    if (k_len > 0u) {
        d512_issue_kv(s_k, k_seq, 0u, k_len, kv_heads, hkv, tid);
#ifdef D512_X_BF16
        d512_cp_wait0();
#endif
    }
    prim::block_sync();

    float o_acc[16][4] = {};
    float m_max0 = D512_NEG_INF, m_max1 = D512_NEG_INF;
    float l_sum0 = 0.0f, l_sum1 = 0.0f;

    u32 q_row_l = wm * 16u + (lane & 15u);
    u32 q_col_l = (lane >> 4u) << 3u;
    u32 k_row_l = (lane & 7u) + ((lane >> 4u) << 3u);
    u32 k_col_l = ((lane >> 3u) & 1u) << 3u;
    u32 v_row_l = lane & 15u;
    u32 v_col_l = (lane >> 4u) << 3u;
    u32 c_pair = (lane & 3u) << 1u;

    for (u32 k0 = 0u; k0 < k_len; k0 += D512_BK) {
        bool has_next = (k0 + D512_BK) < k_len;
#ifdef D512_X_BF16
        d512_issue_kv(s_v, v_seq, k0, k_len, kv_heads, hkv, tid);
#endif
        // Split-K Q @ K^T across four wd warps.
        float sc[2][4] = {};
#pragma unroll
        for (u32 ks = 0u; ks < 8u; ks++) {
            u32 qa[4], kb[4];
            u32 q_c = (ks << 4u) + q_col_l;
            u32 k_c = (ks << 4u) + k_col_l;
            mma::ldmatrix_x4(qa, &s_q[q_row_l][d_base + d512_swiz(q_row_l, q_c)]);
            mma::ldmatrix_x4(kb, &s_k[k_row_l][d_base + d512_swiz(k_row_l, k_c)]);
            d512_mma(sc[0], qa, kb);
            d512_mma(sc[1], qa, kb + 2);
        }

        // Reduce split-K scores across 4 wd warps using aliased `s_k`.
        prim::block_sync();
        s_sc[wm][wd][0][lane] = sc[0][0];
        s_sc[wm][wd][1][lane] = sc[0][1];
        s_sc[wm][wd][2][lane] = sc[0][2];
        s_sc[wm][wd][3][lane] = sc[0][3];
        s_sc[wm][wd][4][lane] = sc[1][0];
        s_sc[wm][wd][5][lane] = sc[1][1];
        s_sc[wm][wd][6][lane] = sc[1][2];
        s_sc[wm][wd][7][lane] = sc[1][3];
        prim::block_sync();
#pragma unroll
        for (u32 nt = 0u; nt < 2u; nt++) {
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                u32 sl = (nt << 2u) + j;
                sc[nt][j] = s_sc[wm][0][sl][lane] + s_sc[wm][1][sl][lane]
                          + s_sc[wm][2][sl][lane] + s_sc[wm][3][sl][lane];
            }
        }
        prim::block_sync();
#ifdef D512_X_BF16
        if (has_next) {
            d512_issue_kv(s_k, k_seq, k0 + D512_BK, k_len, kv_heads, hkv, tid);
        }
#else
        d512_issue_kv(s_v, v_seq, k0, k_len, kv_heads, hkv, tid);
#endif

        // Online Softmax overlapped with async V(cur) and K(next).
        float rmax0 = D512_NEG_INF, rmax1 = D512_NEG_INF;
        if (k0 + D512_BK <= k_len) {
            rmax0 = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
            rmax1 = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
        } else {
#pragma unroll
            for (u32 nt = 0u; nt < 2u; nt++) {
                u32 kp0 = k0 + (nt << 3u) + c_pair;
                u32 kp1 = kp0 + 1u;
                if (kp0 >= k_len) { sc[nt][0] = D512_NEG_INF; sc[nt][2] = D512_NEG_INF; }
                if (kp1 >= k_len) { sc[nt][1] = D512_NEG_INF; sc[nt][3] = D512_NEG_INF; }
                rmax0 = fmaxf(rmax0, fmaxf(sc[nt][0], sc[nt][1]));
                rmax1 = fmaxf(rmax1, fmaxf(sc[nt][2], sc[nt][3]));
            }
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
            for (u32 dt = 0u; dt < 16u; dt++) {
                o_acc[dt][0] *= a0;
                o_acc[dt][1] *= a0;
            }
        }
        if (__any_sync(0xffffffffu, a1 != 1.0f)) {
#pragma unroll
            for (u32 dt = 0u; dt < 16u; dt++) {
                o_acc[dt][2] *= a1;
                o_acc[dt][3] *= a1;
            }
        }
        l_sum0 *= a0;
        l_sum1 *= a1;

        float p00 = d512_exp2(sc[0][0] - m_new0), p01 = d512_exp2(sc[0][1] - m_new0);
        float p02 = d512_exp2(sc[0][2] - m_new1), p03 = d512_exp2(sc[0][3] - m_new1);
        float p10 = d512_exp2(sc[1][0] - m_new0), p11 = d512_exp2(sc[1][1] - m_new0);
        float p12 = d512_exp2(sc[1][2] - m_new1), p13 = d512_exp2(sc[1][3] - m_new1);
        float rsum0 = (p00 + p01) + (p10 + p11);
        float rsum1 = (p02 + p03) + (p12 + p13);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
        l_sum0 += rsum0;
        l_sum1 += rsum1;
        m_max0 = m_new0;
        m_max1 = m_new1;

        u32 pf[4];
        pf[0] = d512_pack2(p00, p01);
        pf[1] = d512_pack2(p02, p03);
        pf[2] = d512_pack2(p10, p11);
        pf[3] = d512_pack2(p12, p13);

#ifdef D512_X_BF16
        if (has_next) d512_cp_wait1();
        else d512_cp_wait0();
#endif
        prim::block_sync();

        // P @ V: each wd warp accumulates its 128 output cols.
#pragma unroll
        for (u32 dp = 0u; dp < 8u; dp++) {
            u32 vb[4];
            mma::ldmatrix_x4_trans(
                vb, &s_v[v_row_l][d_base + d512_swiz(v_row_l, (dp << 4u) + v_col_l)]);
            d512_mma(o_acc[dp * 2u], pf, vb);
            d512_mma(o_acc[dp * 2u + 1u], pf, vb + 2);
        }
#ifdef D512_X_BF16
        if (has_next) d512_cp_wait0();
#else
        if (has_next) {
            d512_issue_kv(s_k, k_seq, k0 + D512_BK, k_len, kv_heads, hkv, tid);
        }
#endif
        prim::block_sync();
    }

    u32 r = lane >> 2u;
    u32 qr0 = q0 + wm * 16u + r;
    u32 qr1 = qr0 + 8u;
    float inv0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
    float inv1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
    D512Out* op0 = (qr0 < q_len) ? (o_seq + (u64(qr0) * heads + hq) * D512_HD + d_base) : nullptr;
    D512Out* op1 = (qr1 < q_len) ? (o_seq + (u64(qr1) * heads + hq) * D512_HD + d_base) : nullptr;
#pragma unroll
    for (u32 dt = 0u; dt < 16u; dt++) {
        u32 dc = dt * 8u + c_pair;
        if (op0 != nullptr) d512_store_pair(op0 + dc, o_acc[dt][0] * inv0, o_acc[dt][1] * inv0);
        if (op1 != nullptr) d512_store_pair(op1 + dc, o_acc[dt][2] * inv1, o_acc[dt][3] * inv1);
    }
}

#endif  // defined(TESSERA_CUDA)
