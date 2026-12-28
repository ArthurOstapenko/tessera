// High-occupancy (occ=2, BK=64) 128x128 Blackwell MXFP8 K-loop for flat-prepped X.

#include "mx8_128_ops.cuh"

#if defined(TESSERA_CUDA) && DTR_MX8 && !defined(X_MXFP8) && !defined(MM_MX8_PLANAR)

namespace {

TESSERA_FN uint4 mx8f_ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
TESSERA_FN float4 mx8f_ld_cs_f4(const float* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
TESSERA_FN void mx8f_st_cs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

union alignas(16) Mx8FlatSmem {
    struct {
        u32 sx[2][128][16];
        u32 sw[2][128][20];
        u32 sxs[2][512];
    } k;
    float out[64][132];
    u32 out_u32[128][68];
};

struct alignas(16) Mx8FlatEpi {
    const u8* xq;
    const u8* w;
    const void* other;
    void* out;
    u32 m, n, k, r0, n0, p, mode, pair0, pair1;
};
static_assert(sizeof(Mx8FlatSmem) + sizeof(Mx8FlatEpi) <= 41216u, "mx8 flat smem");

template <bool LOAD_SXS, bool FULL_N, bool FULL_M, bool FIRST, bool ODD_S>
TESSERA_FN void mx8f_issue(
    Mx8FlatSmem& sm, u32 st, const volatile Mx8FlatEpi& ep, u32 tid, u32 s) {
    u32 rl = tid >> 2u, c16 = tid & 3u, sw = matmul::swiz<16u>(rl, c16);
    u32 m = ep.m, k = ep.k, r0 = ep.r0;
    const u8* xq = ep.xq;
    u64 col_off = (u64(s) << 6u) + (u64(c16) << 4u);
    u32 row0 = r0 + rl, row1 = row0 + 64u;
    if constexpr (FULL_M) {
        matmul::mx8_cp16_w<true>(&sm.k.sx[st][rl][sw], xq + u64(row0) * k + col_off, true);
        matmul::mx8_cp16_w<true>(&sm.k.sx[st][rl + 64u][sw], xq + u64(row1) * k + col_off, true);
    } else {
        bool ok0 = row0 < m, ok1 = row1 < m;
        matmul::mx8_cp16_w<false>(&sm.k.sx[st][rl][sw], xq + (ok0 ? (u64(row0) * k + col_off) : 0ull), ok0);
        matmul::mx8_cp16_w<false>(&sm.k.sx[st][rl + 64u][sw], xq + (ok1 ? (u64(row1) * k + col_off) : 0ull), ok1);
    }
    if constexpr (LOAD_SXS) {
        bool k512 = (k & 511u) == 0u;
        u32 pair = s >> 1u, gm = k512 ? 3u : 1u;
        if (((pair & gm) == 0u || pair == ep.pair0) && tid < 128u) {
            u32 sb = (pair >> (k512 ? 2u : 1u)) & 1u, row = r0 + tid;
            const u32* xs = reinterpret_cast<const u32*>(xq + u64(m) * u64(k));
            const u32* xp = xs + u64(row) * (k >> 7u) + (pair & ~gm);
            if (k512) {
                if constexpr (FULL_M) matmul::mx8_cp16_w<true>(&sm.k.sxs[sb][tid << 2u], xp, true);
                else matmul::mx8_cp16_w<false>(&sm.k.sxs[sb][tid << 2u], (row < m) ? xp : xs, row < m);
            } else {
                bool ok = FULL_M || (row < m);
                matmul::cp8(&sm.k.sxs[sb][tid << 2u], ok ? xp : xs, ok);
            }
        }
    }
    matmul::mx8_cp_carry<FULL_N, FIRST, ODD_S>(sm.k.sw[st], ep.w, ep.n, k, ep.n0, (k >> 5u) * 33u, tid, s);
}

TESSERA_FN const u32* mx8f_sc4(const u32 (*sc)[512], u32 pair, u32 k) {
    bool k512 = (k & 511u) == 0u;
    return &sc[(pair >> (k512 ? 2u : 1u)) & 1u][pair & (k512 ? 3u : 1u)];
}

template <bool FULL_N, bool FULL_M>
TESSERA_FN void mx8f_loop(Mx8FlatSmem& sm, const volatile Mx8FlatEpi& ep, float acc[2][8][4]) {
    u32 tid = threadIdx.x, pair0 = ep.pair0, pair1 = ep.pair1;
    if (pair0 < pair1) {
        mx8f_issue<true, FULL_N, FULL_M, true, false>(sm, 0u, ep, tid, pair0 << 1u);
    }
#pragma unroll 1
    for (u32 pair = pair0; pair < pair1; pair++) {
        u32 s0 = pair << 1u;
        bool has_nxt = (pair + 1u) < pair1;
        mx8f_issue<false, FULL_N, FULL_M, false, true>(sm, 1u, ep, tid, s0 + 1u);
        matmul::cp_wait1();
        prim::block_sync();
        u32 ek0 = ep.k;
        matmul::mx8_compute_k64_shfl<4u, 0u, 0u, 1u, 4u, true>(
            sm.k.sw[0], sm.k.sw[1], sm.k.sx[0], mx8f_sc4(sm.k.sxs, pair, ek0),
            s0, matmul::mx8_make_idx<false>(ek0), acc, tid < 128u);
        prim::block_sync();
        if (has_nxt) {
            mx8f_issue<true, FULL_N, FULL_M, false, false>(sm, 0u, ep, tid, s0 + 2u);
            matmul::cp_wait1();
        } else {
            matmul::cp_wait0();
        }
        prim::block_sync();
        u32 ek1 = ep.k;
        matmul::mx8_compute_k64_shfl<4u, 1u, 2u, 3u, 4u, true>(
            sm.k.sw[1], sm.k.sw[0], sm.k.sx[1], mx8f_sc4(sm.k.sxs, pair, ek1),
            s0 + 1u, matmul::mx8_make_idx<false>(ek1), acc,
            has_nxt && tid < 128u && matmul::mx8_need_carry_even(s0 + 2u, ek1, tid));
        if (has_nxt) prim::block_sync();
    }
}

}  // namespace

#endif
