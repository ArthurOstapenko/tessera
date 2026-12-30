// Fused persistent gate_up + GLU + NVFP4 tiled-pack kernel.
#ifndef TESSERA_NVFP4_LARGE_M_GLU_CUH
#define TESSERA_NVFP4_LARGE_M_GLU_CUH

#define NV4LM_T12 384
#define NV4LM_T8 256
#define NV4LM_ONE 1
#define NV4LM_TWO 2

#ifndef NV4LM_GLU_PACK
#define NV4LM_GLU_PACK 0
#endif

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
using namespace tessera;

namespace {
template <u32 Depth>
struct Nv4LmRing {
    u32 slot = 0u;
    u32 phase = 0u;
    TESSERA_FN void next() {
        if (++slot == Depth) {
            slot = 0u;
            phase ^= 1u;
        }
    }
};
} // namespace

#if NV4LM_GLU_PACK

namespace {

TESSERA_FN u32 nv4gp_encode2(float v0, float v1) {
    u16 out;
    asm("{.reg .b8 q0;"
        " cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;"
        " mov.b16 %0, {q0, q0};}"
        : "=h"(out) : "f"(v0), "f"(v1));
    return out & 0xFFu;
}

TESSERA_FN float nv4gp_rcp_approx(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

TESSERA_FN float nv4gp_act(float g, bool sigmoid) {
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(g * -1.4426950408889634f));
    float s = nv4gp_rcp_approx(1.0f + e);
    return sigmoid ? s : (g * s);
}

struct alignas(128) Nv4GpSmem {
    u32 a[3][256][16];
    u32 sa[3][256][2];
    u32 b[3][128][16];
    u32 sb[3][128][2];
    u32 tmp[4][16][28];
    u32 epi_c[2][128][8];
    u8  epi_sc[2][128][4];
    u64 full[3];
    u64 empty[3];
};
static_assert(sizeof(Nv4GpSmem) == 99456u, "Nv4GpSmem size mismatch");

TESSERA_FN void nv4gp_quant_pack_row(
    float v0, float v1, float v2, float v3, bool active,
    float out_scale, float inv6_out, u32 q, u32 warp_m, u32 warp_n, u32 lr_row,
    Nv4GpSmem& sm) {
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2, 4));
    u32 sc = (active && mx > 0.0f)
        ? (mma::f2_e4m3x2(fminf(448.0f, mx * inv6_out), 0.0f) & 0xFFu)
        : 0u;
    float den = out_scale * mma::e4m3_to_f32(sc);
    u32 p_lo = 0u, p_hi = 0u;
    if (sc && den >= 1.17549435e-38f) {
        float inv = nv4gp_rcp_approx(den);
        p_lo = nv4gp_encode2(v0 * inv, v1 * inv);
        p_hi = nv4gp_encode2(v2 * inv, v3 * inv);
    }
    u32 lo2 = p_lo | (__shfl_xor_sync(0xffffffffu, p_lo, 1, 4) << 8u);
    u32 w_lo = lo2 | (__shfl_xor_sync(0xffffffffu, lo2, 2, 4) << 16u);
    u32 hi2 = p_hi | (__shfl_xor_sync(0xffffffffu, p_hi, 1, 4) << 8u);
    u32 w_hi = hi2 | (__shfl_xor_sync(0xffffffffu, hi2, 2, 4) << 16u);
    if (q == 0u) {
        sm.epi_c[warp_m][lr_row][warp_n * 2u] = w_lo;
        sm.epi_c[warp_m][lr_row][warp_n * 2u + 1u] = w_hi;
        sm.epi_sc[warp_m][lr_row][warp_n] = static_cast<u8>(sc);
    }
}

} // namespace

// Persistent 256x(64g+64u)x128 NVFP4 gate_up + GLU + tiled pack.
extern "C" __global__ __launch_bounds__(NV4LM_T12, NV4LM_ONE) void tessera_nvfp4_large_m_glu_pack(
    const u8* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u8* __restrict__ out_pack,
    u32 m, u32 n, u32 k, u32 flags, float in_scale, float out_scale) {
    if (m == 0u || n == 0u || k == 0u) return;

    extern __shared__ __align__(128) u8 raw_smem[];
    Nv4GpSmem& sm = *reinterpret_cast<Nv4GpSmem*>(raw_smem);

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    if (tid == 0u) {
#pragma unroll
        for (u32 s = 0u; s < 3u; s++) {
            Nv4Bar::init(&sm.full[s], 129u);
            Nv4Bar::init(&sm.empty[s], 8u);
        }
        Nv4Bar::fence_init();
    }
    prim::block_sync();

    u32 nb = (n + 63u) >> 6u;
    u32 mb = (m + 255u) >> 8u;
    u32 total_tiles = nb * mb;
    constexpr u32 SW = 8u;
    u32 ns = (k + 127u) >> 7u;
    u32 m_blk = mb << 1u;
    const u8* x_sc = x + u64(m_blk) * ns * 8192ull;
    u64 w_row_bytes = u64(k >> 4u) * 9ull;
    bool has_k64_tail = (k & 64u) != 0u;

    if (warp >= 8u) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\n");
        u32 ptid = tid - 256u;
        u32 pwarp = warp - 8u;
        u32 br_w = lane >> 2u;
        u32 br0 = ptid >> 2u;
        u32 q = ptid & 3u;
        Nv4LmRing<3u> ring;

#pragma unroll 1
        for (u32 tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
            u32 bx = 0u, by = 0u;
            nv4_swizzle_lin(nb, mb, tile_id, bx, by, SW);
            u64 n0 = u64(bx) * 64ull;
            const u8* wg_end = w_gate + 4ull + u64(n) * w_row_bytes;
            const u8* wu_end = w_up   + 4ull + u64(n) * w_row_bytes;
            u64 max_g = reinterpret_cast<u64>(w_gate + 4ull) + (n0 + 63ull) * w_row_bytes
                      + u64(ns > 0u ? ns - 1u : 0u) * 72ull;
            u64 max_u = reinterpret_cast<u64>(w_up   + 4ull) + (n0 + 63ull) * w_row_bytes
                      + u64(ns > 0u ? ns - 1u : 0u) * 72ull;
            bool full_g = (n0 + 64ull <= n)
                       && ((n0 > 0ull) || ((reinterpret_cast<u64>(w_gate) & 15ull) == 0ull))
                       && (((max_g & ~15ull) + 96ull) <= reinterpret_cast<u64>(wg_end));
            bool full_u = (n0 + 64ull <= n)
                       && ((n0 > 0ull) || ((reinterpret_cast<u64>(w_up)   & 15ull) == 0ull))
                       && (((max_u & ~15ull) + 96ull) <= reinterpret_cast<u64>(wu_end));
            u64 bg0 = reinterpret_cast<u64>(w_gate + 4ull) + ((n0 + br0) < n ? (n0 + br0) : 0ull) * w_row_bytes;
            u64 bg1 = reinterpret_cast<u64>(w_gate + 4ull) + ((n0 + br0 + 32u) < n ? (n0 + br0 + 32u) : 0ull) * w_row_bytes;
            u64 bu0 = reinterpret_cast<u64>(w_up   + 4ull) + ((n0 + br0) < n ? (n0 + br0) : 0ull) * w_row_bytes;
            u64 bu1 = reinterpret_cast<u64>(w_up   + 4ull) + ((n0 + br0 + 32u) < n ? (n0 + br0 + 32u) : 0ull) * w_row_bytes;
            u32 og0 = (static_cast<u32>(bg0) & 15u) >> 2u;
            u32 og1 = (static_cast<u32>(bg1) & 15u) >> 2u;
            u32 ou0 = (static_cast<u32>(bu0) & 15u) >> 2u;
            u32 ou1 = (static_cast<u32>(bu1) & 15u) >> 2u;

#define NV4LM_RUN_GLU_TILE(FP_VAL) \
            do { \
                constexpr bool FP = (FP_VAL); \
                auto ldg_r = [&](u64 bp, u64 gn, u64 s_off, bool fb, const u8* wlo, const u8* whi, uint4& va, uint4& vb) { \
                    u64 rp = bp + s_off; \
                    u32 o = static_cast<u32>(rp) & 15u; \
                    const u8* aln = reinterpret_cast<const u8*>(rp & ~15ull); \
                    if (FP || fb) { \
                        va = __ldg(reinterpret_cast<const uint4*>(aln + (u64(q) << 4u))); \
                        if (q == 0u || (q == 1u && o == 12u)) { \
                            vb = __ldg(reinterpret_cast<const uint4*>(aln + (u64(4u + q) << 4u))); \
                        } \
                    } else { \
                        va = (gn < n) ? nv4_ld_u4_safe(aln + (u64(q) << 4u), wlo, whi) : make_uint4(0u, 0u, 0u, 0u); \
                        vb = (gn < n && (q == 0u || (q == 1u && o == 12u))) \
                                 ? nv4_ld_u4_safe(aln + (u64(4u + q) << 4u), wlo, whi) \
                                 : make_uint4(0u, 0u, 0u, 0u); \
                    } \
                }; \
 \
                uint4 g0a = {}, g0b = {}, g1a = {}, g1b = {}, u0a = {}, u0b = {}, u1a = {}, u1b = {}; \
                if (ns > 0u) { \
                    ldg_r(bg0, n0 + br0,       0ull, full_g, w_gate, wg_end, g0a, g0b); \
                    ldg_r(bg1, n0 + br0 + 32u, 0ull, full_g, w_gate, wg_end, g1a, g1b); \
                    ldg_r(bu0, n0 + br0,       0ull, full_u, w_up,   wu_end, u0a, u0b); \
                    ldg_r(bu1, n0 + br0 + 32u, 0ull, full_u, w_up,   wu_end, u1a, u1b); \
                } \
 \
                _Pragma("unroll 1") \
                for (u32 s = 0u; s < ns; s++) { \
                    u32 st = ring.slot; \
                    Nv4Bar::wait_sleep(&sm.empty[st], ring.phase ^ 1u); \
                    if (ptid == 0u) { \
                        u64 t0 = u64(by * 2u) * ns + s; \
                        u64 t1 = u64(by * 2u + 1u) * ns + s; \
                        Nv4Bar::expect_tx(&sm.full[st], 18432u); \
                        Nv4Bar::tma_1d(&sm.a[st][0][0],    x    + t0 * 8192ull, 8192u, &sm.full[st]); \
                        Nv4Bar::tma_1d(&sm.a[st][128][0],  x    + t1 * 8192ull, 8192u, &sm.full[st]); \
                        Nv4Bar::tma_1d(&sm.sa[st][0][0],   x_sc + t0 * 1024ull, 1024u, &sm.full[st]); \
                        Nv4Bar::tma_1d(&sm.sa[st][128][0], x_sc + t1 * 1024ull, 1024u, &sm.full[st]); \
                    } \
 \
                    bool has_nxt = (s + 1u < ns); \
                    u64 nxt_off = u64(s + 1u) * 72ull; \
                    u32 s_w = (s & 1u) ? 2u : 0u; \
                    bool do_sub1 = FP ? true : !((s + 1u == ns) && has_k64_tail); \
 \
                    auto unp_from = [&](const u32* tp, u32 dst_r, u32 off) { \
                        const u32* rawp = tp + ((off + s_w) & 3u); \
                        u32 b0, b1, sb; \
                        nv4_unpack_b_bl(rawp, q, b0, b1, sb); \
                        sm.b[st][dst_r][nv4_swiz16(dst_r, 0u) + q] = b0; \
                        sm.b[st][dst_r][nv4_swiz16(dst_r, 1u) + q] = b1; \
                        if (q == 0u) sm.sb[st][dst_r][0] = sb; \
                        if (do_sub1) { \
                            nv4_unpack_b_bl(rawp + 9u, q, b0, b1, sb); \
                            sm.b[st][dst_r][nv4_swiz16(dst_r, 2u) + q] = b0; \
                            sm.b[st][dst_r][nv4_swiz16(dst_r, 3u) + q] = b1; \
                            if (q == 0u) sm.sb[st][dst_r][1] = sb; \
                        } \
                    }; \
 \
                    u32* tp0 = sm.tmp[pwarp][br_w]; \
                    u32* tp1 = sm.tmp[pwarp][br_w + 8u]; \
                    *reinterpret_cast<uint4*>(&tp0[q << 2u]) = g0a; \
                    if (q < 2u) *reinterpret_cast<uint4*>(&tp0[(4u + q) << 2u]) = g0b; \
                    *reinterpret_cast<uint4*>(&tp1[q << 2u]) = g1a; \
                    if (q < 2u) *reinterpret_cast<uint4*>(&tp1[(4u + q) << 2u]) = g1b; \
                    __syncwarp(); \
                    if (has_nxt) { \
                        ldg_r(bg0, n0 + br0,       nxt_off, full_g, w_gate, wg_end, g0a, g0b); \
                        ldg_r(bg1, n0 + br0 + 32u, nxt_off, full_g, w_gate, wg_end, g1a, g1b); \
                    } \
                    unp_from(tp0, br0,       og0); \
                    unp_from(tp1, br0 + 32u, og1); \
                    __syncwarp(); \
 \
                    *reinterpret_cast<uint4*>(&tp0[q << 2u]) = u0a; \
                    if (q < 2u) *reinterpret_cast<uint4*>(&tp0[(4u + q) << 2u]) = u0b; \
                    *reinterpret_cast<uint4*>(&tp1[q << 2u]) = u1a; \
                    if (q < 2u) *reinterpret_cast<uint4*>(&tp1[(4u + q) << 2u]) = u1b; \
                    __syncwarp(); \
                    if (has_nxt) { \
                        ldg_r(bu0, n0 + br0,       nxt_off, full_u, w_up, wu_end, u0a, u0b); \
                        ldg_r(bu1, n0 + br0 + 32u, nxt_off, full_u, w_up, wu_end, u1a, u1b); \
                    } \
                    unp_from(tp0, br0 + 64u, ou0); \
                    unp_from(tp1, br0 + 96u, ou1); \
                    __syncwarp(); \
 \
                    Nv4Bar::arrive(&sm.full[st]); \
                    ring.next(); \
                } \
            } while (0)
            if (full_g && full_u && !has_k64_tail) {
                NV4LM_RUN_GLU_TILE(true);
            } else {
                NV4LM_RUN_GLU_TILE(false);
            }
#undef NV4LM_RUN_GLU_TILE
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 200;\n");
    u32 r = lane >> 2u;
    u32 q = lane & 3u;
    u32 warp_m = warp >> 2u;
    u32 warp_n = warp & 3u;
    u32 m_base = warp_m * 128u;
    u32 n_base = warp_n * 16u;
    u32 lr = lane & 15u;
    u32 lhalf = lane >> 4u;
    u32 sa_r = m_base + r + ((q & 1u) ? 8u : 0u);
    const float* row_scales = reinterpret_cast<const float*>(x_sc + u64(m_blk) * ns * 1024ull);
    bool dyn_sc = (in_scale == 0.0f);
    bool sigmoid = (flags & 1u) != 0u;
    float w_head_g = *reinterpret_cast<const float*>(w_gate);
    float w_head_u = *reinterpret_cast<const float*>(w_up);
    float inv6_out = (out_scale > 0.0f) ? ((1.0f / 6.0f) / out_scale) : 0.0f;
    u32 ns_out = (n + 127u) >> 7u;
    u32* out_u32 = reinterpret_cast<u32*>(out_pack);
    u64 c_tiles_out = u64(m_blk) * ns_out * 2048ull;
    Nv4LmRing<3u> ring;

#pragma unroll 1
    for (u32 tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        float acc_g[8][2][4] = {};
        float acc_u[8][2][4] = {};
#pragma unroll 1
        for (u32 s = 0u; s < ns; s++) {
            u32 st = ring.slot;
            Nv4Bar::wait_sleep(&sm.full[st], ring.phase);
            bool do_sub1 = !((s + 1u == ns) && has_k64_tail);
#pragma unroll
            for (u32 sub = 0u; sub < 2u; sub++) {
                if (sub == 1u && !do_sub1) break;
                u32 lc16 = (sub << 1u) | lhalf;
                u32 bg_r = n_base + lr;
                u32 bu_r = 64u + n_base + lr;
                u32 bg[4], bu[4];
                mma::ldmatrix_x4(bg, &sm.b[st][bg_r][nv4_swiz16(bg_r, lc16)]);
                mma::ldmatrix_x4(bu, &sm.b[st][bu_r][nv4_swiz16(bu_r, lc16)]);
                u32 sbg0 = sm.sb[st][n_base + r][sub];
                u32 sbg1 = sm.sb[st][n_base + 8u + r][sub];
                u32 sbu0 = sm.sb[st][64u + n_base + r][sub];
                u32 sbu1 = sm.sb[st][64u + n_base + 8u + r][sub];
                u32 a_cur[4], sa_cur;
                u32 rm0 = m_base + lr;
                mma::ldmatrix_x4(a_cur, &sm.a[st][rm0][nv4_swiz16(rm0, lc16)]);
                sa_cur = sm.sa[st][sa_r][sub];
#pragma unroll
                for (u32 j = 0u; j < 8u; j++) {
                    u32 a_nxt[4], sa_nxt;
                    if (j + 1u < 8u) {
                        u32 rmn = m_base + (j + 1u) * 16u + lr;
                        mma::ldmatrix_x4(a_nxt, &sm.a[st][rmn][nv4_swiz16(rmn, lc16)]);
                        sa_nxt = sm.sa[st][sa_r + (j + 1u) * 16u][sub];
                    }
                    nv4_mma_nvf4(acc_g[j][0], a_cur, bg[0], bg[2], sa_cur, sbg0);
                    nv4_mma_nvf4(acc_g[j][1], a_cur, bg[1], bg[3], sa_cur, sbg1);
                    nv4_mma_nvf4(acc_u[j][0], a_cur, bu[0], bu[2], sa_cur, sbu0);
                    nv4_mma_nvf4(acc_u[j][1], a_cur, bu[1], bu[3], sa_cur, sbu1);
                    if (j + 1u < 8u) {
                        a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1];
                        a_cur[2] = a_nxt[2]; a_cur[3] = a_nxt[3];
                        sa_cur = sa_nxt;
                    }
                }
            }
            __syncwarp();
            if (lane == 0u) Nv4Bar::arrive(&sm.empty[st]);
            ring.next();
        }

        u32 bx = 0u, by = 0u;
        nv4_swizzle_lin(nb, mb, tile_id, bx, by, SW);
        u64 n0 = u64(bx) * 64ull;
        u64 r0 = u64(by) * 256ull + m_base;
        u32 s_out = bx >> 1u;
        u32 half_n = bx & 1u;

        bool full_epi = (r0 + 128ull <= m) && (n0 + 64ull <= n) && !dyn_sc && (out_scale > 0.0f) && !sigmoid;
        if (full_epi) {
            float hg = w_head_g * in_scale;
            float hu = w_head_u * in_scale;
#pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
#pragma unroll
                for (u32 half = 0u; half < 2u; half++) {
                    u32 lr_row = j * 16u + r + half * 8u;
                    u32 idx0 = half * 2u;
                    float v0 = nv4gp_act(acc_g[j][0][idx0] * hg, false) * (acc_u[j][0][idx0] * hu);
                    float v1 = nv4gp_act(acc_g[j][0][idx0 + 1u] * hg, false) * (acc_u[j][0][idx0 + 1u] * hu);
                    float v2 = nv4gp_act(acc_g[j][1][idx0] * hg, false) * (acc_u[j][1][idx0] * hu);
                    float v3 = nv4gp_act(acc_g[j][1][idx0 + 1u] * hg, false) * (acc_u[j][1][idx0 + 1u] * hu);
                    nv4gp_quant_pack_row(v0, v1, v2, v3, true, out_scale, inv6_out, q, warp_m, warp_n, lr_row, sm);
                }
            }
        } else {
#pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
#pragma unroll
                for (u32 half = 0u; half < 2u; half++) {
                    u32 lr_row = j * 16u + r + half * 8u;
                    u64 rr = r0 + lr_row;
                    bool r_ok = (rr < m);
                    float in_sc = dyn_sc ? (r_ok ? __ldg(row_scales + rr) : 0.0f) : in_scale;
                    float hg = w_head_g * in_sc;
                    float hu = w_head_u * in_sc;
                    u32 idx0 = half * 2u;
                    u64 c0 = n0 + n_base + q * 2u;
                    u64 c2 = c0 + 8u;
                    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                    if (r_ok) {
                        if (c0 < n)      v0 = nv4gp_act(acc_g[j][0][idx0] * hg, sigmoid) * (acc_u[j][0][idx0] * hu);
                        if (c0 + 1u < n) v1 = nv4gp_act(acc_g[j][0][idx0 + 1u] * hg, sigmoid) * (acc_u[j][0][idx0 + 1u] * hu);
                        if (c2 < n)      v2 = nv4gp_act(acc_g[j][1][idx0] * hg, sigmoid) * (acc_u[j][1][idx0] * hu);
                        if (c2 + 1u < n) v3 = nv4gp_act(acc_g[j][1][idx0 + 1u] * hg, sigmoid) * (acc_u[j][1][idx0 + 1u] * hu);
                    }
                    nv4gp_quant_pack_row(
                        v0, v1, v2, v3, r_ok && out_scale > 0.0f,
                        out_scale, inv6_out, q, warp_m, warp_n, lr_row, sm);
                }
            }
        }
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        // Coalesced write-back keeps packed activation L2-resident for down_proj.
        u32 cm = tid >> 7u;
        u32 cl = tid & 127u;
        u64 out_tile = u64(by * 2u + cm) * ns_out + s_out;
        u32* c_row = out_u32 + out_tile * 2048ull + u64(cl) * 16u;
        uint4 v0 = *reinterpret_cast<const uint4*>(&sm.epi_c[cm][cl][0]);
        uint4 v1 = *reinterpret_cast<const uint4*>(&sm.epi_c[cm][cl][4]);
        *reinterpret_cast<uint4*>(c_row + nv4_swiz16(cl, half_n * 2u)) = v0;
        *reinterpret_cast<uint4*>(c_row + nv4_swiz16(cl, half_n * 2u + 1u)) = v1;
        u32 s_word = *reinterpret_cast<const u32*>(&sm.epi_sc[cm][cl][0]);
        *(out_u32 + c_tiles_out + out_tile * 256ull + u64(cl) * 2u + half_n) = s_word;
        if (half_n == 0u && bx + 1u == nb) {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(c_row + nv4_swiz16(cl, 2u)) = z;
            *reinterpret_cast<uint4*>(c_row + nv4_swiz16(cl, 3u)) = z;
            *(out_u32 + c_tiles_out + out_tile * 256ull + u64(cl) * 2u + 1u) = 0u;
        }
        if (tile_id + gridDim.x < total_tiles) {
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
        }
    }
}

#endif
#endif
#endif
