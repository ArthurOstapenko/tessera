// Pipelined 128x128 BF16/F16 Tensor-Core near convolution.
#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/mma>
#if defined(TESSERA_CUDA)
using namespace tessera;

union alignas(16) near_smem {
    struct { u32 sw[3][128][16]; u32 sx[3][128][16]; } k;
    float out[64][132];
};

#ifndef MM_NEAR_STORE_CS
#define MM_NEAR_STORE_CS 1
#endif
#define MM_NEAR_THREADS 256
#ifndef MM_NEAR_BLK
#define MM_NEAR_BLK 2
#endif
#ifndef MM_NEAR_SWIZZLE
#define MM_NEAR_SWIZZLE 8u
#endif
// 3-stage pipelined half Tensor-Core near conv, 128x128 per block.
extern "C" __global__ __launch_bounds__(MM_NEAR_THREADS, MM_NEAR_BLK) void tessera_mm_bf128x128_near(
    const mma::x_t* x, const u16* w, const u32* ids,
#if defined(HAS_PRE)
    const mma::x_t* pre,
#endif
    const mma::o_t* other, const u8* bias_p, mma::y_t* out, u32 m, u32 n, u32 k, u32 pixels,
    u32 in_pixels, u32 cin, u32 taps,
#if defined(HAS_PRE)
    u32 pre_pixels,
#endif
    u32 mode) {
    __shared__ near_smem sm;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, wm = warp >> 1u;
    u32 nb = (n + 127u) >> 7u, mb = (m + 127u) >> 7u;
    // The linear block id keeps the swizzle launch order.
    u64 lin = u64(blockIdx.y) * u64(gridDim.x) + u64(blockIdx.x);
    if (lin >= u64(nb) * u64(mb)) return;
    u32 bx = 0u, by = 0u;
    matmul::swizzle(nb, mb, u32(lin % nb), u32(lin / nb), bx, by, u32(MM_NEAR_SWIZZLE));
    u32 n0 = bx << 7u, r0 = by << 7u, m_base = wm << 5u, n_base = (warp & 1u) << 6u;
    u32 steps = (k + 31u) >> 5u, c_steps = cin >> 5u, tr = tid >> 2u, tc = tid & 3u, tsw = matmul::swiz<16u>(tr, tc);
    u32 okm = u32(n0 + tr < n) | (u32(n0 + tr + 64u < n) << 1u) | (u32(r0 + tr < m) << 2u) | (u32(r0 + tr + 64u < m) << 3u);
    u32 row0 = r0 + tr, row1 = r0 + tr + 64u, p0 = row0 % pixels, p1 = row1 % pixels;
    u32 batch0 = row0 / pixels, batch1 = row1 / pixels;
#if defined(HAS_PRE)
    u32 body = in_pixels - pre_pixels, b0 = batch0 * body, b1 = batch1 * body;
#else
    u32 b0 = batch0 * in_pixels, b1 = batch1 * in_pixels;
#endif
    u32 id0_off = p0 * taps, id1_off = p1 * taps;
    const u16* wp0 = w + u64(n0 + tr) * k + (tc << 3u);
    auto x_ptr = [&](u32 batch, u32 bb, u32 id, u32 coff) -> const mma::x_t* {
#if defined(HAS_PRE)
        return (id < pre_pixels) ? (pre + u64(batch * pre_pixels + id) * cin + coff)
                                 : (x + u64(bb + (id - pre_pixels)) * cin + coff);
#else
        (void)batch; return x + u64(bb + id) * cin + coff;
#endif
    };
    u32 cur_tap = 0u, cur_cs = 0u;
    u32 cur_id0 = (steps > 0u && (okm & 4u)) ? ids[id0_off] : in_pixels;
    u32 cur_id1 = (steps > 0u && (okm & 8u)) ? ids[id1_off] : in_pixels;
    auto next_tap = [&](u32& coff, u32& id0, u32& id1) {
        coff = (cur_cs << 5u) + (tc << 3u);
        id0 = cur_id0;
        id1 = cur_id1;
        cur_cs++;
        if (cur_cs == c_steps) {
            cur_cs = 0u;
            cur_tap++;
            if (cur_tap < taps) {
                cur_id0 = (okm & 4u) ? ids[id0_off + cur_tap] : in_pixels;
                cur_id1 = (okm & 8u) ? ids[id1_off + cur_tap] : in_pixels;
            }
        }
    };
    float acc[4][4][4] = {};
    auto issue = [&](u32 st, u32 si) {
        u32 off = si << 5u; bool kok = off + (tc << 3u) < k;
        const u16* wpi = wp0 + off;
        u64 wp = matmul::evict_pol();
        matmul::cp16_evict(&sm.k.sw[st][tr][tsw], wpi, (okm & 1u) && kok, wp);
        matmul::cp16_evict(&sm.k.sw[st][tr + 64u][tsw], wpi + (u64(k) << 6u), (okm & 2u) && kok, wp);
#if defined(X_BF16)
        u32 coff, id0, id1;
        next_tap(coff, id0, id1);
        matmul::cp16(&sm.k.sx[st][tr][tsw], (id0 < in_pixels) ? x_ptr(batch0, b0, id0, coff) : x, id0 < in_pixels);
        matmul::cp16(&sm.k.sx[st][tr + 64u][tsw], (id1 < in_pixels) ? x_ptr(batch1, b1, id1, coff) : x, id1 < in_pixels);
#endif
        matmul::cp_commit();
    };
#if !defined(X_BF16)
    auto ld8 = [&](u32 batch, u32 bb, u32 id, u32 coff, float4& a, float4& c) {
        if (id < in_pixels) { const float* p = x_ptr(batch, bb, id, coff); a = *reinterpret_cast<const float4*>(p); c = *reinterpret_cast<const float4*>(p + 4u); }
    };
    auto st_sx = [&](u32 st, float4 a0, float4 c0, float4 a1, float4 c1) {
        *reinterpret_cast<uint4*>(&sm.k.sx[st][tr][tsw]) = matmul::pk8_f32(a0, c0);
        *reinterpret_cast<uint4*>(&sm.k.sx[st][tr + 64u][tsw]) = matmul::pk8_f32(a1, c1);
    };
#endif
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        if (p < steps) {
            issue(p, p);
#if !defined(X_BF16)
            u32 coff, id0, id1;
            next_tap(coff, id0, id1);
            float4 a0 = make_float4(0, 0, 0, 0), c0 = a0, a1 = a0, c1 = a0;
            ld8(batch0, b0, id0, coff, a0, c0); ld8(batch1, b1, id1, coff, a1, c1);
            st_sx(p, a0, c0, a1, c1);
#endif
        } else { matmul::cp_commit(); }
    }
    auto step_s = [&](u32 st, u32 ns, u32 s) {
        u32 nxt = s + 2u; bool hn = nxt < steps;
        matmul::cp_wait1(); prim::block_sync();
        if (hn) issue(ns, nxt); else matmul::cp_commit();
#if !defined(X_BF16)
        float4 a0 = make_float4(0, 0, 0, 0), c0 = a0, a1 = a0, c1 = a0;
        if (hn) {
            u32 coff, id0, id1;
            next_tap(coff, id0, id1);
            ld8(batch0, b0, id0, coff, a0, c0); ld8(batch1, b1, id1, coff, a1, c1);
        }
        matmul::mma_stage<2u, 4u, 16u>(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc);
        if (hn) st_sx(ns, a0, c0, a1, c1);
#else
        matmul::mma_stage<2u, 4u, 16u>(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc);
#endif
    };
    u32 s = 0u;
#pragma unroll 1
    for (; s + 2u < steps; s += 3u) { step_s(0u, 2u, s); step_s(1u, 0u, s + 1u); step_s(2u, 1u, s + 2u); }
    if (s < steps) { step_s(0u, 2u, s); s++; }
    if (s < steps) step_s(1u, 0u, s);
    matmul::cp_wait0();
#pragma unroll 1
    for (u32 pass = 0u; pass < 2u; pass++) {
        prim::block_sync();
        if ((wm >> 1u) == pass) matmul::stage_out<4u, 132u>(sm.out, acc, (wm & 1u) << 5u, n_base, lane);
        prim::block_sync();
        matmul::drain_out<5u, 132u, false, MM_NEAR_STORE_CS != 0>(sm.out, other, bias_p, out, r0 + (pass << 6u), n0, m, n, mode, 0u, tid);
    }
}
#endif
