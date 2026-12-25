// Fused CUDA BF16 Tensor-Core SwiGLU and multi-output prefill GEMMs.

#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/mma>
#include "act.cuh"

#if defined(TESSERA_CUDA)

using namespace tessera;

#if defined(BMPF_BLK)
#define BMPF_LB(TH, DEF) __launch_bounds__(TH, BMPF_BLK)
#else
#define BMPF_LB(TH, DEF) __launch_bounds__(TH, DEF)
#endif

namespace {

TESSERA_FN void cpf_cp16(void* dst, const void* src, const void* safe, bool pred, bool full) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 sdst = static_cast<u32>(__cvta_generic_to_shared(dst));
    if (full) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sdst), "l"(src));
    } else {
        u32 sz = pred ? 16u : 0u;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sdst), "l"(pred ? src : safe), "r"(sz));
    }
#else
    (void)safe; matmul::cp16_bf16(dst, src, full || pred);
#endif
}

struct CpfTile { u32 c0, r0, tid, warp, lane, tr, tc, tsw, steps; };

template <u32 MSH, u32 NSH>
TESSERA_FN bool cpf_tile_init(u32 m, u32 n, u32 k, CpfTile& t) {
    u32 nb = (n + (1u << NSH) - 1u) >> NSH, mb = (m + (1u << MSH) - 1u) >> MSH;
    if (blockIdx.x >= nb || blockIdx.y >= mb) return false;
    u32 bx = blockIdx.x, by = blockIdx.y;
    if (nb > 1u) matmul::swizzle(nb, mb, blockIdx.x, blockIdx.y, bx, by);
    t.c0 = bx << NSH; t.r0 = by << MSH;
    t.tid = threadIdx.x; t.warp = t.tid >> 5u; t.lane = t.tid & 31u;
    t.tr = t.tid >> 2u; t.tc = t.tid & 3u;
    t.tsw = matmul::swiz<16u>(t.tr, t.tc); t.steps = (k + 31u) >> 5u;
    return true;
}

TESSERA_FN float swpf_eval(float g, float u, u32 flags) {
    if ((flags & 2u) != 0u) g = prim::round_bf16(g);
    if ((flags & 4u) != 0u) u = prim::round_bf16(u);
    float s = g / (1.0f + expf(-g));
    return (((flags & 8u) != 0u) ? prim::round_bf16(s) : s) * u;
}

TESSERA_FN void cpf_store1(void* yp, u64 idx, float v, bool y_bf16) {
    if (y_bf16) static_cast<u16*>(yp)[idx] = mma::f32_to_bf16(v);
    else static_cast<float*>(yp)[idx] = v;
}

TESSERA_FN void cpf_store4_cs(void* yp, u64 idx, float v0, float v1, float v2, float v3, bool y_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (y_bf16) {
        u32 lo = mma::f32x2_to_bf16x2(v0, v1), hi = mma::f32x2_to_bf16x2(v2, v3);
        asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                     :: "l"(static_cast<u16*>(yp) + idx), "r"(lo), "r"(hi));
    } else {
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(static_cast<float*>(yp) + idx), "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    }
#else
    cpf_store1(yp, idx, v0, y_bf16); cpf_store1(yp, idx + 1u, v1, y_bf16);
    cpf_store1(yp, idx + 2u, v2, y_bf16); cpf_store1(yp, idx + 3u, v3, y_bf16);
#endif
}

template <u32 NI, bool DUAL>
TESSERA_FN void cpf_mma_k32(
    const u32 (*sx)[16], const u32 (*sw)[16], u32 mb, u32 nb, u32 lane,
    float acc[DUAL ? (2u * NI) : NI][4][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr u32 NS = DUAL ? (2u * NI) : NI;
    u32 lar = lane & 15u, lah = lane >> 4u, lbr = (lah << 3u) | (lane & 7u), lbh = (lane >> 3u) & 1u;
    auto wrow = [&](u32 s) {
        return (DUAL && s >= NI) ? (64u + nb + ((s - NI) << 4u) + lar) : (nb + (s << 4u) + lar);
    };
#pragma unroll
    for (u32 ks = 0u; ks < 2u; ks++) {
        u32 b[4][2];
#pragma unroll
        for (u32 q = 0u; q < 2u; q++) {
            u32 br = mb + (q << 4u) + lbr, t[4];
            mma::ldmatrix_x4(t, &sx[br][matmul::swiz<16u>(br, (ks << 1u) | lbh)]);
            b[q << 1u][0] = t[0]; b[q << 1u][1] = t[1];
            b[(q << 1u) + 1u][0] = t[2]; b[(q << 1u) + 1u][1] = t[3];
        }
        u32 a[2][4], ar0 = wrow(0u);
        mma::ldmatrix_x4(a[0], &sw[ar0][matmul::swiz<16u>(ar0, (ks << 1u) | lah)]);
#pragma unroll
        for (u32 s = 0u; s < NS; s++) {
            if constexpr (NS > 1u) {
                if (s + 1u < NS) {
                    u32 arn = wrow(s + 1u);
                    mma::ldmatrix_x4(a[(s + 1u) & 1u], &sw[arn][matmul::swiz<16u>(arn, (ks << 1u) | lah)]);
                }
            }
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) mma::mma_staged_m16n8k16(acc[s][mi], a[s & 1u], b[mi]);
        }
    }
#else
    (void)sx; (void)sw; (void)mb; (void)nb; (void)lane; (void)acc;
#endif
}

template <u32 XM>
TESSERA_FN void cpf_load_xf32(
    const float* x, u32 r0, u32 tr, u32 m, u32 k, u32 kk, u32 stride_r, bool live, float4 v[XM][2]) {
    bool kok = live && (kk < k);
#pragma unroll
    for (u32 h = 0u; h < XM; h++) {
        u32 row = r0 + tr + h * stride_r;
        if (kok && row < m) {
            const float* p = x + u64(row) * k + kk;
            v[h][0] = *reinterpret_cast<const float4*>(p); v[h][1] = *reinterpret_cast<const float4*>(p + 4u);
        } else {
            v[h][0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); v[h][1] = v[h][0];
        }
    }
}

template <u32 XM>
TESSERA_FN void cpf_store_xf32(u32 (*sx)[16], u32 tr, u32 tsw, u32 stride_r, const float4 v[XM][2]) {
#pragma unroll
    for (u32 h = 0u; h < XM; h++)
        *reinterpret_cast<uint4*>(&sx[tr + h * stride_r][tsw]) = matmul::pk8_f32(v[h][0], v[h][1]);
}

template <bool X_BF16, typename Issue, typename LoadX, typename StoreX, typename Mma>
TESSERA_FN void cpf_pipe(u32 steps, Issue&& issue, LoadX&& load_x, StoreX&& store_x, Mma&& mma) {
#pragma unroll
    for (u32 pr = 0u; pr < 2u; pr++) {
        if (pr < steps) {
            issue(pr, pr);
            if constexpr (!X_BF16) { load_x(pr, true); store_x(pr); }
        } else matmul::cp_commit();
    }
    auto step_s = [&](u32 st, u32 ns, u32 s) {
        u32 nxt = s + 2u; bool hn = nxt < steps;
        matmul::cp_wait1(); prim::block_sync();
        if (hn) issue(ns, nxt); else matmul::cp_commit();
        if constexpr (!X_BF16) load_x(nxt, hn);
        mma(st);
        if constexpr (!X_BF16) { if (hn) store_x(ns); }
    };
    if constexpr (X_BF16) {
        u32 s = 0u;
#pragma unroll 1
        for (; s + 2u < steps; s += 3u) { step_s(0u, 2u, s); step_s(1u, 0u, s + 1u); step_s(2u, 1u, s + 2u); }
        if (s < steps) { step_s(0u, 2u, s); s++; }
        if (s < steps) step_s(1u, 0u, s);
    } else {
        for (u32 s = 0u, st = 0u, ns = 2u; s < steps;
             s++, st = (st == 2u) ? 0u : st + 1u, ns = (ns == 2u) ? 0u : ns + 1u) step_s(st, ns, s);
    }
    matmul::cp_wait0();
}

template <u32 BM>
union alignas(16) SwpfSmem {
    struct { u32 sw[3][128][16]; u32 sx[3][BM][16]; } k;
    float out[64][68];
};

template <u32 NI>
TESSERA_FN void swpf_stage(
    float (&out)[64][68], const float acc[2u * NI][4][4], u32 ro, u32 nb, u32 lane, u32 y_mask) {
    u32 g = lane >> 2u, t = lane & 3u;
#pragma unroll
    for (u32 ni = 0u; ni < NI; ni++) {
        u32 c0 = nb + (ni << 4u) + g, c1 = c0 + 8u;
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            u32 r = ro + (mi << 3u) + (t << 1u);
            out[r][c0] = swpf_eval(acc[ni][mi][0], acc[NI + ni][mi][0], y_mask);
            out[r + 1u][c0] = swpf_eval(acc[ni][mi][1], acc[NI + ni][mi][1], y_mask);
            out[r][c1] = swpf_eval(acc[ni][mi][2], acc[NI + ni][mi][2], y_mask);
            out[r + 1u][c1] = swpf_eval(acc[ni][mi][3], acc[NI + ni][mi][3], y_mask);
        }
    }
}

TESSERA_FN void swpf_drain(
    const float (&out)[64][68], void* y, u32 br, u32 n0, u32 m, u32 n, u32 y_mask, u32 tid) {
    u32 sr = tid >> 4u, sc4 = (tid & 15u) << 2u, col = n0 + sc4;
    bool y_bf16 = (y_mask & 1u) != 0u, vec4 = ((n & 3u) == 0u) && (col + 3u < n);
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += 16u) {
        u32 row = br + sr + dr;
        if (row >= m || col >= n) continue;
        float4 fv = *reinterpret_cast<const float4*>(&out[sr + dr][sc4]);
        u64 off = u64(row) * n + col;
        if (vec4) cpf_store4_cs(y, off, fv.x, fv.y, fv.z, fv.w, y_bf16);
        else {
            cpf_store1(y, off, fv.x, y_bf16);
            if (col + 1u < n) cpf_store1(y, off + 1u, fv.y, y_bf16);
            if (col + 2u < n) cpf_store1(y, off + 2u, fv.z, y_bf16);
            if (col + 3u < n) cpf_store1(y, off + 3u, fv.w, y_bf16);
        }
    }
}

template <u32 BM, bool X_BF16>
TESSERA_FN void swpf_run(
    const void* __restrict__ xp, const u16* __restrict__ wg, const u16* __restrict__ wu,
    void* __restrict__ y, u32 m, u32 n, u32 k, u32 y_mask) {
    constexpr u32 NI = (BM == 128u) ? 2u : 1u, XM = NI, MSH = (BM == 128u) ? 7u : 6u;
    __shared__ SwpfSmem<BM> sm;
    CpfTile t;
    if (!cpf_tile_init<MSH, 6u>(m, n, k, t)) return;
    u32 n0 = t.c0, r0 = t.r0, tid = t.tid, warp = t.warp, lane = t.lane;
    u32 wm = (BM == 128u) ? (warp >> 1u) : (warp >> 2u), wn = (BM == 128u) ? (warp & 1u) : (warp & 3u);
    u32 m_base = wm << 5u, n_base = wn << ((BM == 128u) ? 5u : 4u);
    u32 tr = t.tr, tc = t.tc, tsw = t.tsw, steps = t.steps;
    bool w_ok = (n0 + tr) < n, x0_ok = (r0 + tr) < m, x1_ok = (BM == 128u) && ((r0 + tr + 64u) < m);
    bool full = ((n0 + 64u) <= n) && ((r0 + BM) <= m) && ((k & 31u) == 0u);
    const u16* wg0 = wg + u64(w_ok ? (n0 + tr) : 0u) * k + (tc << 3u);
    const u16* wu0 = wu + u64(w_ok ? (n0 + tr) : 0u) * k + (tc << 3u);
    const u16* x_b0 = static_cast<const u16*>(xp) + u64(x0_ok ? (r0 + tr) : 0u) * k + (tc << 3u);
    const u16* x_b1 = static_cast<const u16*>(xp) + u64(x1_ok ? (r0 + tr + 64u) : 0u) * k + (tc << 3u);
    const float* xf = static_cast<const float*>(xp);
    float acc[2u * NI][4][4] = {}; float4 xv[XM][2];
    cpf_pipe<X_BF16>(
        steps,
        [&](u32 st, u32 si) {
            u32 off = si << 5u; bool kok = (off + (tc << 3u)) < k;
            cpf_cp16(&sm.k.sw[st][tr][tsw], wg0 + off, wg, w_ok && kok, full);
            cpf_cp16(&sm.k.sw[st][tr + 64u][tsw], wu0 + off, wu, w_ok && kok, full);
            if constexpr (X_BF16) {
                cpf_cp16(&sm.k.sx[st][tr][tsw], x_b0 + off, xp, x0_ok && kok, full);
                if constexpr (BM == 128u) cpf_cp16(&sm.k.sx[st][tr + 64u][tsw], x_b1 + off, xp, x1_ok && kok, full);
            }
            matmul::cp_commit();
        },
        [&](u32 si, bool live) { cpf_load_xf32<XM>(xf, r0, tr, m, k, (si << 5u) + (tc << 3u), 64u, live, xv); },
        [&](u32 st) { cpf_store_xf32<XM>(sm.k.sx[st], tr, tsw, 64u, xv); },
        [&](u32 st) { cpf_mma_k32<NI, true>(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc); });
    if constexpr (BM == 64u) {
        prim::block_sync(); swpf_stage<NI>(sm.out, acc, m_base, n_base, lane, y_mask);
        prim::block_sync(); swpf_drain(sm.out, y, r0, n0, m, n, y_mask, tid);
    } else {
#pragma unroll 1
        for (u32 pass = 0u; pass < 2u; pass++) {
            prim::block_sync();
            if ((wm >> 1u) == pass) swpf_stage<NI>(sm.out, acc, (wm & 1u) << 5u, n_base, lane, y_mask);
            prim::block_sync();
            swpf_drain(sm.out, y, r0 + (pass << 6u), n0, m, n, y_mask, tid);
        }
    }
}

struct CpfOut { void* y; u32 local, n, mode; float a, b; bool y_bf16; };
#define CPF_PARMS                                                                                  \
    const u16* w0, const u16* w1, const u16* w2, const u16* w3, const u16* w4, const u16* w5,     \
    void* y0, void* y1, void* y2, void* y3, void* y4, void* y5,                                    \
    u32 n0, u32 n1, u32 n2, u32 n3, u32 n4, u32 n5, u32 m, u32 k,                                  \
    u32 m0, float a0, float b0, u32 m1, float a1, float b1, u32 m2, float a2, float b2,            \
    u32 m3, float a3, float b3, u32 m4, float a4, float b4, u32 m5, float a5, float b5, u32 y_mask
#define CPF_ARGS                                                                                   \
    w0, w1, w2, w3, w4, w5, y0, y1, y2, y3, y4, y5, n0, n1, n2, n3, n4, n5, m, k,                  \
    m0, a0, b0, m1, a1, b1, m2, a2, b2, m3, a3, b3, m4, a4, b4, m5, a5, b5, y_mask

#define CPF_WSTEP(W, N) if (col < (N)) return (W) + u64(col) * k; col -= (N);
TESSERA_FN const u16* cpf_w_row(
    u32 col, u32 k, const u16* w0, const u16* w1, const u16* w2, const u16* w3, const u16* w4,
    const u16* w5, u32 n0, u32 n1, u32 n2, u32 n3, u32 n4, u32 n5) {
    CPF_WSTEP(w0, n0) CPF_WSTEP(w1, n1) CPF_WSTEP(w2, n2)
    CPF_WSTEP(w3, n3) CPF_WSTEP(w4, n4) CPF_WSTEP(w5, n5)
    return nullptr;
}
#undef CPF_WSTEP

#define CPF_OSTEP(I, Y, N, M, A, B)                                                                \
    if (col < (N)) { o = {(Y), col, (N), (M), (A), (B), ((y_mask >> (I)) & 1u) != 0u}; return; }   \
    col -= (N);
TESSERA_FN void cpf_out_at(u32 col, CpfOut& o, CPF_PARMS) {
    (void)w0; (void)w1; (void)w2; (void)w3; (void)w4; (void)w5; (void)m; (void)k;
    CPF_OSTEP(0u, y0, n0, m0, a0, b0) CPF_OSTEP(1u, y1, n1, m1, a1, b1)
    CPF_OSTEP(2u, y2, n2, m2, a2, b2) CPF_OSTEP(3u, y3, n3, m3, a3, b3)
    CPF_OSTEP(4u, y4, n4, m4, a4, b4)
    o = {y5, col, n5, m5, a5, b5, ((y_mask >> 5u) & 1u) != 0u};
}
#undef CPF_OSTEP

template <u32 BM, u32 BN>
union alignas(16) CmpfSmem {
    struct { u32 sw[3][BN][16]; u32 sx[3][BM][16]; } k;
    float out[BM][BN + 4u];
};

template <u32 BM, u32 BN, u32 NI>
TESSERA_FN void cmpf_stage(float (&out)[BM][BN + 4u], const float acc[NI][4][4], u32 ro, u32 nb, u32 lane) {
    u32 g = lane >> 2u, t = lane & 3u;
#pragma unroll
    for (u32 ni = 0u; ni < NI; ni++) {
        u32 c0 = nb + (ni << 4u) + g, c1 = c0 + 8u;
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            u32 r = ro + (mi << 3u) + (t << 1u);
            out[r][c0] = acc[ni][mi][0]; out[r + 1u][c0] = acc[ni][mi][1];
            out[r][c1] = acc[ni][mi][2]; out[r + 1u][c1] = acc[ni][mi][3];
        }
    }
}

template <u32 BM, u32 BN, u32 THREADS, bool X_BF16>
TESSERA_FN void cmpf_run(const void* __restrict__ xp, CPF_PARMS) {
    constexpr u32 NI = BN >> 6u, NSH = (BN == 128u) ? 7u : 6u, MSH = (BM == 64u) ? 6u : 5u;
    constexpr u32 WSTEP = THREADS >> 2u, WR = BN / WSTEP, VEC_C = BN >> 2u, RSTEP = THREADS / VEC_C;
    __shared__ CmpfSmem<BM, BN> sm;
    u32 total_n = n0 + n1 + n2 + n3 + n4 + n5;
    CpfTile t;
    if (!cpf_tile_init<MSH, NSH>(m, total_n, k, t)) return;
    u32 c0 = t.c0, r0 = t.r0, tid = t.tid, warp = t.warp, lane = t.lane;
    u32 m_base = (BM == 64u) ? ((warp >> 2u) << 5u) : 0u, n_base = (warp & 3u) << ((BN == 128u) ? 5u : 4u);
    u32 tr = t.tr, tc = t.tc, tsw = t.tsw, steps = t.steps;
    const u16* w_ptrs[WR]; bool w_ok[WR];
#pragma unroll
    for (u32 q = 0u; q < WR; q++) {
        const u16* wp = cpf_w_row(c0 + tr + q * WSTEP, k, w0, w1, w2, w3, w4, w5, n0, n1, n2, n3, n4, n5);
        w_ok[q] = (wp != nullptr); w_ptrs[q] = w_ok[q] ? (wp + (tc << 3u)) : w0;
    }
    bool x_ok = (r0 + tr) < m, full = ((c0 + BN) <= total_n) && ((r0 + BM) <= m) && ((k & 31u) == 0u);
    const u16* xb = static_cast<const u16*>(xp) + u64(x_ok ? (r0 + tr) : 0u) * k + (tc << 3u);
    const float* xf = static_cast<const float*>(xp);
    float acc[NI][4][4] = {}; float4 xv[1][2];
    cpf_pipe<X_BF16>(
        steps,
        [&](u32 st, u32 si) {
            u32 off = si << 5u; bool kok = (off + (tc << 3u)) < k;
#pragma unroll
            for (u32 q = 0u; q < WR; q++) cpf_cp16(&sm.k.sw[st][tr + q * WSTEP][tsw], w_ptrs[q] + off, w0, w_ok[q] && kok, full);
            if constexpr (X_BF16) cpf_cp16(&sm.k.sx[st][tr][tsw], xb + off, xp, x_ok && kok, full);
            matmul::cp_commit();
        },
        [&](u32 si, bool live) { cpf_load_xf32<1u>(xf, r0, tr, m, k, (si << 5u) + (tc << 3u), BM, live, xv); },
        [&](u32 st) { cpf_store_xf32<1u>(sm.k.sx[st], tr, tsw, BM, xv); },
        [&](u32 st) { cpf_mma_k32<NI, false>(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc); });
    prim::block_sync(); cmpf_stage<BM, BN, NI>(sm.out, acc, m_base, n_base, lane); prim::block_sync();
    u32 sc4 = (tid & (VEC_C - 1u)) << 2u, sr = tid / VEC_C, col = c0 + sc4;
    if (col >= total_n) return;
    CpfOut s0; cpf_out_at(col, s0, CPF_ARGS);
    if ((col + 4u <= total_n) && (s0.local + 4u <= s0.n) && ((s0.n & 3u) == 0u) && ((s0.local & 3u) == 0u)) {
#pragma unroll
        for (u32 dr = 0u; dr < BM; dr += RSTEP) {
            u32 row = r0 + sr + dr;
            if (row >= m) continue;
            float4 fv = *reinterpret_cast<const float4*>(&sm.out[sr + dr][sc4]);
            cpf_store4_cs(
                s0.y, u64(row) * s0.n + s0.local,
                bm_act(fv.x, s0.mode, s0.a, s0.b), bm_act(fv.y, s0.mode, s0.a, s0.b),
                bm_act(fv.z, s0.mode, s0.a, s0.b), bm_act(fv.w, s0.mode, s0.a, s0.b), s0.y_bf16);
        }
    } else {
#pragma unroll 1
        for (u32 j = 0u; j < 4u; j++) {
            u32 cj = col + j;
            if (cj >= total_n) break;
            CpfOut sj; cpf_out_at(cj, sj, CPF_ARGS);
#pragma unroll
            for (u32 dr = 0u; dr < BM; dr += RSTEP) {
                u32 row = r0 + sr + dr;
                if (row >= m) continue;
                cpf_store1(sj.y, u64(row) * sj.n + sj.local, bm_act(sm.out[sr + dr][sc4 + j], sj.mode, sj.a, sj.b), sj.y_bf16);
            }
        }
    }
}

}  // namespace

#define SWPF_ENTRY(NAME, BM, DEF, XB)                                                              \
    extern "C" __global__ BMPF_LB(256, DEF) void NAME(                                             \
        const void* __restrict__ xp, const u16* __restrict__ wg, const u16* __restrict__ wu,       \
        void* __restrict__ y, u32 m, u32 n, u32 k, u32 y_mask) { swpf_run<BM##u, XB>(xp, wg, wu, y, m, n, k, y_mask); }
SWPF_ENTRY(cuda_swpf_64x64_bf16, 64, 2, true)
SWPF_ENTRY(cuda_swpf_64x64_f32, 64, 2, false)
SWPF_ENTRY(cuda_swpf_128x64_bf16, 128, 2, true)
SWPF_ENTRY(cuda_swpf_128x64_f32, 128, 2, false)

#define CMPF_ENTRY(NAME, BM, BN, TH, DEF, XB)                                                      \
    extern "C" __global__ BMPF_LB(TH, DEF) void NAME(                                              \
        const void* __restrict__ xp, CPF_PARMS) { cmpf_run<BM##u, BN##u, TH##u, XB>(xp, CPF_ARGS); }
CMPF_ENTRY(cuda_cmpf_32x64_bf16, 32, 64, 128, 4, true)
CMPF_ENTRY(cuda_cmpf_32x64_f32, 32, 64, 128, 4, false)
CMPF_ENTRY(cuda_cmpf_64x64_bf16, 64, 64, 256, 2, true)
CMPF_ENTRY(cuda_cmpf_64x64_f32, 64, 64, 256, 2, false)
CMPF_ENTRY(cuda_cmpf_64x128_bf16, 64, 128, 256, 2, true)
CMPF_ENTRY(cuda_cmpf_64x128_f32, 64, 128, 256, 2, false)

#undef BMPF_LB

#undef SWPF_ENTRY
#undef CMPF_ENTRY
#undef CPF_PARMS
#undef CPF_ARGS
#endif
