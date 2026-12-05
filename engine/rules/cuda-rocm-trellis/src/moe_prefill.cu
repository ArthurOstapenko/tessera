#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/trellis>
#include "moe_prefill_order.cuh"

#if defined(TESSERA_CUDA)

using namespace tessera;

#if defined(PF_FORCE_FP16)
#define PF_FN(base) base##_f16
#else
#define PF_FN(base) base
#endif
// Names a hand entry from `PF_ONLY_K`, as `pf_fc1_k4_pmul1x`.
#define PF_CAT3(a, b, c) a##b##c
#define PF_NAME3(a, b, c) PF_CAT3(a, b, c)
#define PF_XFN(base) PF_FN(base)
#define PF_DN_EMITX(S, K2, B, W) PF_DN_EMIT(S, K2, B, W)
#if !defined(PF_FORCE_FP16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define PF_MX8 1
constexpr u32 PF_TILE = trellis::MX8_TILE;
#else
#define PF_MX8 0
constexpr u32 PF_TILE = 512u;
#endif
constexpr u32 PF_STRIDE = 8u * PF_TILE;
#if PF_MX8
#define PF_K_SMEM(WW) struct { u32 btab[3][PF_STRIDE]; u32 wtiles[2][WW]; } k;
#else
#define PF_K_SMEM(WW) struct { u32 btab[2][PF_STRIDE]; u32 wtiles[WW]; } k;
#endif

#ifndef PF_PREP_BLK
#if PF_MX8
#define PF_PREP_BLK 6
#else
#define PF_PREP_BLK 4
#endif
#endif
#ifndef PF_FC1_BLK
#define PF_FC1_BLK 2
#endif
#ifndef PF_DOWN_BLK
#define PF_DOWN_BLK 2
#endif

namespace {
constexpr u32 PF_X_BF16 = 1u << 0u;
constexpr u32 PF_HAS_SIGNS_IN = 1u << 1u;
constexpr u32 PF_SIGNS_IN_BF16 = 1u << 2u;
constexpr u32 PF_X_ROUND_BF16 = 1u << 3u;
constexpr u32 PF_UP_SOFTCAP = 1u << 0u;
constexpr u32 PF_UP_Y_BF16 = 1u << 1u;
constexpr u32 PF_GATE_SOFTCAP = 1u << 2u;
constexpr u32 PF_INNER_BF16 = 1u << 3u;
constexpr u32 PF_UP_CLAMP = 1u << 4u;
constexpr u32 PF_GATE_CLAMP = 1u << 5u;
constexpr u32 PF_HAS_SIGNS_OUT = 1u << 0u;
constexpr u32 PF_SIGNS_OUT_BF16 = 1u << 1u;
constexpr u32 PF_DOWN_Y_BF16 = 1u << 2u;
constexpr u32 PF_W_BF16 = 1u << 3u;
}  // namespace

static __device__ __forceinline__ void pf_store_frag(
    u32* tile, u32 row, u32 lane, bool valid, const float v[4]) {
#if PF_MX8
    (void)valid;
    trellis::store_bfrag_mx8(tile, row, lane, v);
#else
    if (valid) trellis::store_bfrag(tile, row, lane, v);
    else {
        float z[4] = {};
        trellis::store_bfrag(tile, row, lane, z);
    }
#endif
}

static __device__ __forceinline__ const u8* pf_mat(
    const u8* w, u32 n, u32 k, u32 k2, u32 e, u32& ek) {
    if (k2 == 0u) {
        const u8* row = w + trellis::MIX_TABLE + u64(e) * trellis::MIX_ROW;
        ek = *reinterpret_cast<const u32*>(row + 8u) << 1u;
        return w + *reinterpret_cast<const u64*>(row);
    }
    ek = k2;
    u64 off = (trellis::word(w, 8u) & trellis::PAGED)
        ? *reinterpret_cast<const u64*>(w + trellis::TABLE + u64(e) * 8u)
        : trellis::HEAD + u64(e) * u64(k >> 4u) * u64(n >> 4u) * u64(16u * k2);
    return w + off;
}

static __device__ __forceinline__ void pf_cp_btab(
    u32* dst, const u32* src, u32 tid, u32 active_ti) {
    u32 n_v4 = active_ti * (PF_TILE >> 2u);
#if PF_MX8
    u32 tot_v4 = ((active_ti + 1u) & ~1u) * (PF_TILE >> 2u);
    for (u32 i = tid; i < tot_v4; i += 256u) matmul::cp16(dst + (i << 2u), src + (i << 2u), i < n_v4);
    matmul::cp_commit();
#else
    for (u32 i = tid; i < n_v4; i += 256u) matmul::cp16(dst + (i << 2u), src + (i << 2u), true);
    matmul::cp_commit();
    for (u32 i = n_v4 + tid; i < 8u * (PF_TILE >> 2u); i += 256u)
        reinterpret_cast<uint4*>(dst)[i] = make_uint4(0u, 0u, 0u, 0u);
#endif
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void pf_run_mma(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, u32 active_ti,
    const trellis::word_map& wm, float acc[8][4]) {
#if PF_MX8
    if constexpr ((K2 % 2u) == 0u && BOOK != trellis::BOOK_PMUL1X_F16) {
        constexpr u32 K = K2 / 2u;
        if (active_ti <= 2u) trellis::blk_mma_mx8<K, BOOK, 2u, false>(wtiles, btab, j, lane, wm, acc);
        else if (active_ti <= 4u) trellis::blk_mma_mx8<K, BOOK, 4u, false>(wtiles, btab, j, lane, wm, acc);
        else if (active_ti <= 6u) trellis::blk_mma_mx8<K, BOOK, 6u, false>(wtiles, btab, j, lane, wm, acc);
        else trellis::blk_mma_mx8<K, BOOK, 8u, false>(wtiles, btab, j, lane, wm, acc);
    }
#else
    (void)active_ti;
    trellis::blk_mma_k2<K2, BOOK, 8u>(wtiles, btab + (lane << 1u), 512u, j, wm, acc);
#endif
}

template <u32 K2>
static __device__ __forceinline__ void pf_ld_w(
    const u8* base, u32 tid, bool aligned, bool keep_l2, u32 pref[8]) {
    if (keep_l2) trellis::blk_load_k2<K2, false>(base, tid, aligned, pref);
    else trellis::blk_load_k2<K2, true>(base, tid, aligned, pref);
}

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 1

#if PF_MX8
static __device__ __forceinline__ void pf_st_u32(u32* dst, u32 v) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dst), "r"(v) : "memory");
}

static __device__ __forceinline__ void pf_st_mx8(
    u32* g_tile, u8* sm_sb, u32 row, u32 lane, const float v[4]) {
    float inv, amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (u32 off = 4u; off > 0u; off >>= 1u) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 8));
    u32 sb = trellis::mx_scale(amax, inv), ks32 = lane >> 3u, sub = lane & 7u;
    u32 q0 = trellis::f2_e4m3x2(v[0] * inv, v[1] * inv);
    u32 q1 = trellis::f2_e4m3x2(v[2] * inv, v[3] * inv);
    u32 q0_m = __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
    u32 q1_m = __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
    u32 word = ((sub >> 1u) & 1u) ? (q1_m | (q1 << 16u)) : (q0 | (q0_m << 16u));
    u32 src_lane = (ks32 << 3u) | ((sub & 1u) << 2u) | (sub & 2u) | (sub >> 2u);
    pf_st_u32(g_tile + ks32 * 64u + row * 8u + sub, __shfl_sync(0xFFFFFFFFu, word, src_lane));
    if (sub == 0u) sm_sb[ks32 * 8u + row] = u8(sb);
}
#endif

#define PF_PREP2_NAME PF_FN(pf_prep2)

// Rotates routed MoE inputs into interleaved gate/up slots.
extern "C" __global__ __launch_bounds__(PF_THREADS, PF_PREP_BLK) void PF_PREP2_NAME(
    const void* x, const u32* meta, const float* gate_su, const float* up_su, const void* signs_in,
    float* out, u32 rows, u32 hidden, u32 count, u32 repeat, u32 first, u32 flags) {
    u32 c0 = blockIdx.x, t = blockIdx.y, nblk = hidden >> 7u;
    if (c0 >= nblk || t >= meta[0]) return;
    u32 max_t = min(rows, (rows >> 6u) + count + 1u);
    const u32* tiles = meta + 1u;
    const u32* order = tiles + 3u * max_t;
    u32 b = tiles[3u * t], off = tiles[3u * t + 1u], nr = tiles[3u * t + 2u];
    if (b >= count || nr == 0u) return;

    __shared__ u32 sm_rids[64];
#if PF_MX8
    __shared__ alignas(16) u8 sm_sb[2][8][32];
    __shared__ alignas(16) float sm_su[2][128];
#else
    __shared__ alignas(16) u32 btab[2][4u * PF_TILE];
#endif
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 col = (c0 << 7u) + (lane << 2u);
    bool x_bf16 = (flags & PF_X_BF16) != 0u, has_sg = (flags & PF_HAS_SIGNS_IN) != 0u;
    bool x_rnd = has_sg && ((flags & PF_X_ROUND_BF16) != 0u);
    if (tid < nr) sm_rids[tid] = order[off + tid] / repeat;
#if PF_MX8
    if (j == 0u) {
        u64 su_off = u64(first + b) * hidden + col;
        float gsu[4], usu[4];
        trellis::load4(gate_su + su_off, gsu);
        trellis::load4(up_su + su_off, usu);
        if (has_sg && !x_rnd) {
            float sg[4];
            trellis::load_e4_as(signs_in, col, (flags & PF_SIGNS_IN_BF16) != 0u, sg);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) { gsu[i] *= sg[i]; usu[i] *= sg[i]; }
        }
        *reinterpret_cast<float4*>(&sm_su[0][lane << 2u]) = make_float4(gsu[0], gsu[1], gsu[2], gsu[3]);
        *reinterpret_cast<float4*>(&sm_su[1][lane << 2u]) = make_float4(usu[0], usu[1], usu[2], usu[3]);
    }
    prim::block_sync();
#else
    prim::block_sync();
    u64 su_off = u64(first + b) * hidden + col;
    float gsu[4], usu[4];
    trellis::load4(gate_su + su_off, gsu);
    trellis::load4(up_su + su_off, usu);
    if (has_sg && !x_rnd) {
        float sg[4];
        trellis::load_e4_as(signs_in, col, (flags & PF_SIGNS_IN_BF16) != 0u, sg);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) { gsu[i] *= sg[i]; usu[i] *= sg[i]; }
    }
#endif

    u32* base_out = reinterpret_cast<u32*>(out) + (u64(t) * nblk + c0) * 2ull * PF_STRIDE;
    u32 active_ti = (nr + 7u) >> 3u;
    auto load_x = [&](u32 rid, float xv[4]) {
        trellis::load_e4_as(x, u64(rid) * hidden + col, x_bf16, xv);
        if (x_rnd) {
            float sg[4];
            trellis::load_e4_as(signs_in, col, (flags & PF_SIGNS_IN_BF16) != 0u, sg);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) xv[i] = prim::round_bf16(xv[i] * sg[i]);
        }
    };
    auto scale_rot = [&](const float xv[4], const float su[4], float v[4]) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] = xv[i] * su[i];
        trellis::wht128(v, trellis::INV_SQRT128);
    };

#if PF_MX8
    for (u32 ti = 0u; ti < active_ti; ti++) {
        u32 lr = (ti << 3u) + j;
        float xv[4] = {}, v[4] = {};
        if (lr < nr) {
            load_x(sm_rids[lr], xv);
            float su[4];
            trellis::load4(&sm_su[0][lane << 2u], su);
            scale_rot(xv, su, v);
        }
        pf_st_mx8(base_out + ti * PF_TILE, sm_sb[0][ti], j, lane, v);
        if (lr < nr) {
            float su[4];
            trellis::load4(&sm_su[1][lane << 2u], su);
            scale_rot(xv, su, v);
        }
        pf_st_mx8(base_out + PF_STRIDE + ti * PF_TILE, sm_sb[1][ti], j, lane, v);
    }
    prim::block_sync();
    u32 ti_s = tid >> 3u, w = tid & 7u;
    if (ti_s < active_ti) {
        pf_st_u32(base_out + ti_s * PF_TILE + 256u + w,
                  reinterpret_cast<const u32*>(sm_sb[0][ti_s])[w]);
        pf_st_u32(base_out + PF_STRIDE + ti_s * PF_TILE + 256u + w,
                  reinterpret_cast<const u32*>(sm_sb[1][ti_s])[w]);
    }
#else
    for (u32 t0 = 0u; t0 < active_ti; t0 += 4u) {
        if (t0 > 0u) prim::block_sync();
        u32 cnt = min(4u, active_ti - t0);
#pragma unroll
        for (u32 dt = 0u; dt < 4u; dt++) {
            if (dt >= cnt) break;
            u32 lr = ((t0 + dt) << 3u) + j;
            float xv[4] = {}, v[4] = {};
            if (lr < nr) {
                load_x(sm_rids[lr], xv);
                scale_rot(xv, gsu, v);
            }
            pf_store_frag(btab[0] + dt * PF_TILE, j, lane, lr < nr, v);
            if (lr < nr) scale_rot(xv, usu, v);
            pf_store_frag(btab[1] + dt * PF_TILE, j, lane, lr < nr, v);
        }
        prim::block_sync();
        u32 n_v4 = cnt * (PF_TILE >> 2u), off_v4 = t0 * (PF_TILE >> 2u);
        uint4* dst0 = reinterpret_cast<uint4*>(base_out) + off_v4;
        uint4* dst1 = reinterpret_cast<uint4*>(base_out + PF_STRIDE) + off_v4;
        for (u32 i = tid; i < n_v4; i += 256u) {
            trellis::store_cs_v4(dst0 + i, reinterpret_cast<const uint4*>(btab[0])[i]);
            trellis::store_cs_v4(dst1 + i, reinterpret_cast<const uint4*>(btab[1])[i]);
        }
    }
#endif
}

#endif

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 2

template <u32 WW>
union alignas(16) pf_fc1_smem {
    PF_K_SMEM(WW)
    struct {
        u32 prep_out[PF_STRIDE];
        float g[16][132];
        float u[16][132];
    } ep;
};

struct pf_fc1_tile {
    u32 c, t, b, raw, g_ek, u_ek;
    u16 nr;
    u8 active_ti;
    bool keep_l2;
    const u8* g_mat;
    const u8* u_mat;
    const u32* xslot;
};

static __device__ __forceinline__ bool pf_fc1_start(
    const float* xpre_f, const u32* meta, const u8* gate_w, const u8* up_w, u32 hidden, u32 ffn,
    u32 count, u32 first, u32 gk2, u32 uk2, pf_fc1_tile& pt) {
    u32 chunks = ffn >> 7u, num_t = meta[0];
    pt.c = blockIdx.x; pt.t = blockIdx.y;
    if (pt.c >= chunks || pt.t >= num_t) return false;
    const u32* td = meta + 1u + 3u * pt.t;
    u32 nr = td[2];
    pt.b = td[0];
    if (pt.b >= count || nr == 0u) return false;
    pt.raw = first + pt.b;
    pt.nr = u16(nr);
    pt.active_ti = u8((nr + 7u) >> 3u);
    pt.keep_l2 = (pt.t + 1u < num_t && td[3] == pt.b);
    if (threadIdx.x == 0u && pt.c == 0u && (pt.t == 0u || td[-3] != pt.b)) {
        if (gk2 != 0u) trellis::note_hit(gate_w, pt.b);
        if (uk2 != 0u) trellis::note_hit(up_w, pt.b);
    }
    pt.g_mat = pf_mat(gate_w, ffn, hidden, gk2, pt.b, pt.g_ek);
    pt.u_mat = pf_mat(up_w, ffn, hidden, uk2, pt.b, pt.u_ek);
    pt.xslot = reinterpret_cast<const u32*>(xpre_f) + u64(pt.t) * (hidden >> 7u) * 2ull * PF_STRIDE;
    return true;
}

template <u32 WW>
static __device__ __forceinline__ void pf_fc1_epilogue(
    const float ag[8][4], const float au[8][4], const float* gate_sv, const float* up_sv,
    const float* down_su, float* down_pre, const pf_fc1_tile& pt, u32 ffn, u32 flags, float up_cap,
    float gate_cap, u32 tid, u32 j, u32 lane, pf_fc1_smem<WW>& sm) {
    prim::block_sync();
    u32 chunks = ffn >> 7u, off_c = (pt.c << 7u) + (lane << 2u);
    u64 ev_off = u64(pt.raw) * ffn + off_c;
    float gsv[4], usv[4], dsu[4];
    trellis::load4(gate_sv + ev_off, gsv);
    trellis::load4(up_sv + ev_off, usv);
    trellis::load4(down_su + ev_off, dsu);

    bool up_soft = (flags & PF_UP_SOFTCAP) != 0u, up_clamp = (flags & PF_UP_CLAMP) != 0u,
         up_bf16 = (flags & PF_UP_Y_BF16) != 0u;
    bool gate_soft = (flags & PF_GATE_SOFTCAP) != 0u, gate_clamp = (flags & PF_GATE_CLAMP) != 0u,
         inner_bf16 = (flags & PF_INNER_BF16) != 0u;
    float inv_ucap = up_soft ? (1.0f / up_cap) : 0.0f;
    float inv_gcap = gate_soft ? (1.0f / gate_cap) : 0.0f;
    u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;

#pragma unroll
    for (u32 ti0 = 0u; ti0 < 8u; ti0 += 2u) {
        if (ti0 >= pt.active_ti) break;
        if (ti0 > 0u) prim::block_sync();
#pragma unroll
        for (u32 dt = 0u; dt < 2u; dt++) {
            u32 ti = ti0 + dt;
            if (ti < pt.active_ti) {
                u32 lr = (dt << 3u) + rc;
                sm.ep.g[lr][col] = ag[ti][0]; sm.ep.g[lr][col + 8u] = ag[ti][2];
                sm.ep.g[lr + 1u][col] = ag[ti][1]; sm.ep.g[lr + 1u][col + 8u] = ag[ti][3];
                sm.ep.u[lr][col] = au[ti][0]; sm.ep.u[lr][col + 8u] = au[ti][2];
                sm.ep.u[lr + 1u][col] = au[ti][1]; sm.ep.u[lr + 1u][col + 8u] = au[ti][3];
            }
        }
        prim::block_sync();
#pragma unroll
        for (u32 dt = 0u; dt < 2u; dt++) {
            u32 ti = ti0 + dt;
            if (ti < pt.active_ti) {
                u32 lr = (dt << 3u) + j, r = (ti << 3u) + j;
                float a[4] = {};
                if (r < pt.nr) {
                    float gv[4], uv[4];
                    trellis::load4(&sm.ep.g[lr][lane << 2u], gv);
                    trellis::load4(&sm.ep.u[lr][lane << 2u], uv);
                    trellis::wht128(gv, trellis::INV_SQRT128);
                    trellis::wht128(uv, trellis::INV_SQRT128);
#pragma unroll
                    for (u32 i = 0u; i < 4u; i++) {
                        float gs = gv[i] * gsv[i], us = uv[i] * usv[i];
                        if (up_soft) us = up_cap * tanhf(us * inv_ucap);
                        else if (up_clamp) us = fminf(fmaxf(us, -up_cap), up_cap);
                        if (up_bf16) us = prim::round_bf16(us);
                        float act;
                        if (gate_soft) {
                            float half = (gate_cap * tanhf(gs * inv_gcap)) * 0.5f;
                            act = (half + half * tanhf(0.5f * gs)) * us;
                        } else if (gate_clamp) {
                            float t = fminf(gs, gate_cap);
                            act = (t / (1.0f + expf(-t))) * us;
                        } else {
                            act = (gs * __frcp_rn(1.0f + __expf(-gs))) * us;
                        }
                        if (inner_bf16) act = prim::round_bf16(act);
                        a[i] = act * dsu[i];
                    }
                    trellis::wht128(a, trellis::INV_SQRT128);
                }
                pf_store_frag(sm.ep.prep_out + ti * PF_TILE, j, lane, r < pt.nr, a);
            }
        }
    }
    prim::block_sync();

    uint4* dst = reinterpret_cast<uint4*>(
        reinterpret_cast<u32*>(down_pre) + (u64(pt.t) * chunks + pt.c) * PF_STRIDE);
    const uint4* src = reinterpret_cast<const uint4*>(sm.ep.prep_out);
    u32 n_v4 = pt.active_ti * (PF_TILE >> 2u);
    for (u32 i = tid; i < n_v4; i += 256u) trellis::store_cs_v4(dst + i, src[i]);
}

template <u32 K2, u32 BOOK, u32 WW>
static __device__ __forceinline__ void pf_fc1_interleaved(
    const u8* gate_w, const u8* up_w, const float* gate_sv, const float* up_sv,
    const float* down_su, float* down_pre, u32 hidden, u32 ffn, u32 flags, float up_cap,
    float gate_cap, const pf_fc1_tile& pt, pf_fc1_smem<WW>& sm) {
    constexpr u32 TB = 16u * K2;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, nblk = hidden >> 7u;
    bool g_in = (trellis::word(gate_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    bool u_in = (trellis::word(up_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 g_stride = (g_in ? u64(ffn >> 1u) : 64ull) * u64(TB);
    u64 u_stride = (u_in ? u64(ffn >> 1u) : 64ull) * u64(TB);
    const u8* g_base = pt.g_mat + (g_in ? (u64(pt.c) * 64u) : (u64(pt.c) * (hidden >> 1u))) * TB;
    const u8* u_base = pt.u_mat + (u_in ? (u64(pt.c) * 64u) : (u64(pt.c) * (hidden >> 1u))) * TB;
    bool g_aln = (reinterpret_cast<u64>(pt.g_mat) & 15ull) == 0ull;
    bool u_aln = (reinterpret_cast<u64>(pt.u_mat) & 15ull) == 0ull;
    trellis::word_map wm = trellis::book_map<K2, BOOK, PF_MX8 != 0>(lane);

    float ag[8][4] = {}, au[8][4] = {};
    u32 pref[8];
    pf_cp_btab(sm.k.btab[0], pt.xslot, tid, pt.active_ti);
    pf_ld_w<K2>(g_base, tid, g_aln, pt.keep_l2, pref);

#if PF_MX8
    trellis::blk_store_k2<K2>(pref, tid, sm.k.wtiles[0]);
#endif
    u32 bs = 0u;
    for (u32 blk = 0u; blk < nblk; blk++) {
#if PF_MX8
        u32 bs_g = bs, bs_u = (bs + 1u == 3u) ? 0u : (bs + 1u);
        u32 bs_ng = (bs_u + 1u == 3u) ? 0u : (bs_u + 1u);
        u32* wg = sm.k.wtiles[0];
        u32* wu = sm.k.wtiles[1];
#else
        u32 bs_g = 0u, bs_u = 1u, bs_ng = 0u;
        u32* wg = sm.k.wtiles;
        u32* wu = sm.k.wtiles;
        trellis::blk_store_k2<K2>(pref, tid, wg);
#endif
        pf_cp_btab(sm.k.btab[bs_u], pt.xslot + (u64(blk) * 2ull + 1ull) * PF_STRIDE, tid, pt.active_ti);
        matmul::cp_wait1();
        prim::block_sync();
        pf_ld_w<K2>(u_base, tid, u_aln, pt.keep_l2, pref);
        pf_run_mma<K2, BOOK>(wg, sm.k.btab[bs_g], j, lane, pt.active_ti, wm, ag);
#if !PF_MX8
        prim::block_sync();
#endif
        trellis::blk_store_k2<K2>(pref, tid, wu);

        if (blk + 1u < nblk) {
            pf_cp_btab(sm.k.btab[bs_ng], pt.xslot + u64(blk + 1u) * 2ull * PF_STRIDE, tid, pt.active_ti);
            matmul::cp_wait1();
        } else matmul::cp_wait0();
        prim::block_sync();
        if (blk + 1u < nblk) {
            g_base += g_stride; u_base += u_stride;
            pf_ld_w<K2>(g_base, tid, g_aln, pt.keep_l2, pref);
        }
        pf_run_mma<K2, BOOK>(wu, sm.k.btab[bs_u], j, lane, pt.active_ti, wm, au);
        if (blk + 1u < nblk) {
#if PF_MX8
            trellis::blk_store_k2<K2>(pref, tid, wg);
#else
            prim::block_sync();
#endif
        }
        bs = bs_ng;
    }
    trellis::scale_acc<BOOK, 8u>(ag);
    trellis::scale_acc<BOOK, 8u>(au);
    pf_fc1_epilogue(ag, au, gate_sv, up_sv, down_su, down_pre, pt, ffn, flags, up_cap, gate_cap,
                    tid, j, lane, sm);
}

template <u32 K2, u32 BOOK, u32 WW>
static __device__ __forceinline__ void pf_fc1_half(
    const u32* xslot, const u8* w, const u8* mat, u32 hidden, u32 ffn, u32 c, u32 slot_id,
    u32 active_ti, u32 tid, u32 j, u32 lane, pf_fc1_smem<WW>& sm, float acc[8][4]) {
    constexpr u32 TB = 16u * K2;
    u32 nblk = hidden >> 7u;
    bool in_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 stride = (in_side ? u64(ffn >> 1u) : 64ull) * u64(TB);
    const u8* base = mat + (in_side ? (u64(c) * 64u) : (u64(c) * (hidden >> 1u))) * TB;
    bool aln = (reinterpret_cast<u64>(mat) & 15ull) == 0ull;
    trellis::word_map wm = trellis::book_map<K2, BOOK, PF_MX8 != 0>(lane);

    u32 pref[8];
    pf_cp_btab(sm.k.btab[0], xslot + u64(slot_id) * PF_STRIDE, tid, active_ti);
    trellis::blk_load_k2<K2, true>(base, tid, aln, pref);
#if PF_MX8
    u32* wt = sm.k.wtiles[0];
#else
    u32* wt = sm.k.wtiles;
#endif
    for (u32 blk = 0u; blk < nblk; blk++) {
        u32 cur = blk & 1u;
        trellis::blk_store_k2<K2>(pref, tid, wt);
        if (blk + 1u < nblk) {
            pf_cp_btab(sm.k.btab[cur ^ 1u], xslot + (u64(blk + 1u) * 2ull + slot_id) * PF_STRIDE,
                       tid, active_ti);
            matmul::cp_wait1();
        } else matmul::cp_wait0();
        prim::block_sync();
        if (blk + 1u < nblk) { base += stride; trellis::blk_load_k2<K2, true>(base, tid, aln, pref); }
        pf_run_mma<K2, BOOK>(wt, sm.k.btab[cur], j, lane, active_ti, wm, acc);
        if (blk + 1u < nblk) prim::block_sync();
    }
    trellis::scale_acc<BOOK, 8u>(acc);
}

#define PF_HALF_P const u32* xslot, const u8* w, const u8* mat, u32 hidden, u32 ffn, u32 c, \
    u32 slot_id, u32 k2, u32 active_ti, u32 tid, u32 j, u32 lane, pf_fc1_smem<2048u>& sm, float acc[8][4]
#define PF_HALF_A xslot, w, mat, hidden, ffn, c, slot_id, active_ti, tid, j, lane, sm, acc

template <u32 BOOK>
static __device__ __forceinline__ void pf_fc1_bits(PF_HALF_P) {
    if (k2 == 4u) pf_fc1_half<4u, BOOK, 2048u>(PF_HALF_A);
    else if (k2 == 6u) pf_fc1_half<6u, BOOK, 2048u>(PF_HALF_A);
    else pf_fc1_half<8u, BOOK, 2048u>(PF_HALF_A);
}

#define PF_FC1_ARGS \
    const float* xpre_f, const u32* meta, const u8* gate_w, const float* gate_sv, \
    const u8* up_w, const float* up_sv, const float* down_su, float* down_pre, \
    u32 rows, u32 hidden, u32 ffn, u32 count, u32 first, \
    u32 gk2, u32 gbook, u32 uk2, u32 ubook, u32 flags, float up_cap, float gate_cap

#if !defined(PF_ONLY_K2_GEN)

template <u32 K2>
static __device__ __noinline__ void pf_fc1_pair(
    const u8* gate_w, const u8* up_w, const float* gate_sv, const float* up_sv,
    const float* down_su, float* down_pre, u32 hidden, u32 ffn, u32 flags, float up_cap,
    float gate_cap, const pf_fc1_tile& pt, pf_fc1_smem<2048u>& sm) {
    pf_fc1_interleaved<K2, trellis::BOOK_PMCGX, 2048u>(
        gate_w, up_w, gate_sv, up_sv, down_su, down_pre, hidden, ffn, flags, up_cap, gate_cap, pt, sm);
}

#define PF_FC1_FAST(NAME, K2, BOOK, WW)                                                           \
    extern "C" __global__ __launch_bounds__(PF_THREADS, PF_FC1_BLK) void NAME(PF_FC1_ARGS) {      \
        (void)rows; (void)gk2; (void)gbook; (void)uk2; (void)ubook;                               \
        pf_fc1_tile pt;                                                                           \
        if (!pf_fc1_start(xpre_f, meta, gate_w, up_w, hidden, ffn, count, first, K2, K2, pt)) return; \
        __shared__ pf_fc1_smem<WW> sm;                                                            \
        pf_fc1_interleaved<K2, BOOK, WW>(                                                         \
            gate_w, up_w, gate_sv, up_sv, down_su, down_pre, hidden, ffn, flags, up_cap, gate_cap, pt, sm); \
    }

#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 2 && (!defined(PF_ONLY_K2) || PF_ONLY_K2 == 6))
PF_FC1_FAST(PF_FN(pf_fc1_k3), 6u, trellis::BOOK_PMCGX, 1536u)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 2 && (!defined(PF_ONLY_K2) || PF_ONLY_K2 == 8))
PF_FC1_FAST(PF_FN(pf_fc1_k4), 8u, trellis::BOOK_PMCGX, 2048u)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 1 && (!defined(PF_ONLY_K2) || PF_ONLY_K2 == 4))
PF_FC1_FAST(PF_FN(pf_fc1_k2_mul1), 4u, trellis::BOOK_MUL1, 1024u)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 1 && (!defined(PF_ONLY_K2) || PF_ONLY_K2 == 6))
PF_FC1_FAST(PF_FN(pf_fc1_k3_mul1), 6u, trellis::BOOK_MUL1, 1536u)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 1 && (!defined(PF_ONLY_K2) || PF_ONLY_K2 == 8))
PF_FC1_FAST(PF_FN(pf_fc1_k4_mul1), 8u, trellis::BOOK_MUL1, 2048u)
#endif
#if defined(PF_ONLY_BOOK) && PF_ONLY_BOOK == 4
PF_FC1_FAST(PF_XFN(PF_NAME3(pf_fc1_k, PF_ONLY_K, _pmul1x)), PF_ONLY_K2, trellis::BOOK_PMUL1X, 256u * PF_ONLY_K2)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 2 && !defined(PF_ONLY_K2))
// Fused gate+up+SwiGLU for mixed-bit PMCGX experts.
extern "C" __global__ __launch_bounds__(PF_THREADS, PF_FC1_BLK) void PF_FN(pf_fc1_pmcgx)(PF_FC1_ARGS) {
    (void)rows; (void)gbook; (void)ubook;
    __shared__ pf_fc1_tile pt;
    __shared__ bool ok;
    if (threadIdx.x == 0u) ok = pf_fc1_start(xpre_f, meta, gate_w, up_w, hidden, ffn, count, first, gk2, uk2, pt);
    prim::block_sync();
    if (!ok) return;
    __shared__ pf_fc1_smem<2048u> sm;
    if (pt.g_ek == pt.u_ek) {
        if (pt.g_ek == 4u) pf_fc1_pair<4u>(gate_w, up_w, gate_sv, up_sv, down_su, down_pre, hidden, ffn, flags, up_cap, gate_cap, pt, sm);
        else if (pt.g_ek == 6u) pf_fc1_pair<6u>(gate_w, up_w, gate_sv, up_sv, down_su, down_pre, hidden, ffn, flags, up_cap, gate_cap, pt, sm);
        else pf_fc1_pair<8u>(gate_w, up_w, gate_sv, up_sv, down_su, down_pre, hidden, ffn, flags, up_cap, gate_cap, pt, sm);
        return;
    }
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
    float ag[8][4] = {}, au[8][4] = {};
    pf_fc1_bits<trellis::BOOK_PMCGX>(pt.xslot, gate_w, pt.g_mat, hidden, ffn, pt.c, 0u, pt.g_ek, pt.active_ti, tid, j, lane, sm, ag);
    prim::block_sync();
    pf_fc1_bits<trellis::BOOK_PMCGX>(pt.xslot, up_w, pt.u_mat, hidden, ffn, pt.c, 1u, pt.u_ek, pt.active_ti, tid, j, lane, sm, au);
    pf_fc1_epilogue(ag, au, gate_sv, up_sv, down_su, down_pre, pt, ffn, flags, up_cap, gate_cap, tid, j, lane, sm);
}
#endif
#if !defined(PF_ONLY_BOOK) || PF_ONLY_BOOK == 0
static __device__ __forceinline__ void pf_fc1_book(u32 book, PF_HALF_P) {
    if (book == trellis::BOOK_PMCGX) pf_fc1_bits<trellis::BOOK_PMCGX>(xslot, w, mat, hidden, ffn, c, slot_id, k2, active_ti, tid, j, lane, sm, acc);
    else if (book == trellis::BOOK_PMUL1X) pf_fc1_bits<trellis::BOOK_PMUL1X>(xslot, w, mat, hidden, ffn, c, slot_id, k2, active_ti, tid, j, lane, sm, acc);
    else if (book == trellis::BOOK_MUL1) pf_fc1_bits<trellis::BOOK_MUL1>(xslot, w, mat, hidden, ffn, c, slot_id, k2, active_ti, tid, j, lane, sm, acc);
    else pf_fc1_bits<trellis::BOOK_MCG>(xslot, w, mat, hidden, ffn, c, slot_id, k2, active_ti, tid, j, lane, sm, acc);
}

// Fused gate+up+SwiGLU for generic integer-bit trellis codebooks.
extern "C" __global__ __launch_bounds__(PF_THREADS, PF_FC1_BLK) void PF_FN(pf_fc1_gen)(PF_FC1_ARGS) {
    (void)rows;
    pf_fc1_tile pt;
    if (!pf_fc1_start(xpre_f, meta, gate_w, up_w, hidden, ffn, count, first, gk2, uk2, pt)) return;
    __shared__ pf_fc1_smem<2048u> sm;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
    float ag[8][4] = {}, au[8][4] = {};
    pf_fc1_book(gbook, pt.xslot, gate_w, pt.g_mat, hidden, ffn, pt.c, 0u, pt.g_ek, pt.active_ti, tid, j, lane, sm, ag);
    prim::block_sync();
    pf_fc1_book(ubook, pt.xslot, up_w, pt.u_mat, hidden, ffn, pt.c, 1u, pt.u_ek, pt.active_ti, tid, j, lane, sm, au);
    pf_fc1_epilogue(ag, au, gate_sv, up_sv, down_su, down_pre, pt, ffn, flags, up_cap, gate_cap, tid, j, lane, sm);
}
#endif
#elif !PF_MX8

template <u32 BOOK>
static __device__ __noinline__ void pf_fc1_k2b(PF_HALF_P) {
    if (k2 == 3u) pf_fc1_half<3u, BOOK, 2048u>(PF_HALF_A);
    else if (k2 == 5u) pf_fc1_half<5u, BOOK, 2048u>(PF_HALF_A);
    else pf_fc1_bits<BOOK>(xslot, w, mat, hidden, ffn, c, slot_id, k2, active_ti, tid, j, lane, sm, acc);
}

static __device__ __forceinline__ void pf_fc1_k2d(u32 book, PF_HALF_P) {
    if (book == trellis::BOOK_PMUL1X_F16) pf_fc1_k2b<trellis::BOOK_PMUL1X_F16>(xslot, w, mat, hidden, ffn, c, slot_id, k2, active_ti, tid, j, lane, sm, acc);
    else if (book == trellis::BOOK_PMCGX) pf_fc1_k2b<trellis::BOOK_PMCGX>(xslot, w, mat, hidden, ffn, c, slot_id, k2, active_ti, tid, j, lane, sm, acc);
    else if (book == trellis::BOOK_PMUL1X) pf_fc1_k2b<trellis::BOOK_PMUL1X>(xslot, w, mat, hidden, ffn, c, slot_id, k2, active_ti, tid, j, lane, sm, acc);
    else if (book == trellis::BOOK_MUL1) pf_fc1_bits<trellis::BOOK_MUL1>(xslot, w, mat, hidden, ffn, c, slot_id, k2, active_ti, tid, j, lane, sm, acc);
    else pf_fc1_bits<trellis::BOOK_MCG>(xslot, w, mat, hidden, ffn, c, slot_id, k2, active_ti, tid, j, lane, sm, acc);
}

// Fused gate+up+SwiGLU for half-bit and pmul1x_f16 codebooks.
extern "C" __global__ __launch_bounds__(PF_THREADS, PF_FC1_BLK) void pf_fc1_k2(PF_FC1_ARGS) {
    (void)rows;
    pf_fc1_tile pt;
    if (!pf_fc1_start(xpre_f, meta, gate_w, up_w, hidden, ffn, count, first, gk2, uk2, pt)) return;
    __shared__ pf_fc1_smem<2048u> sm;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
    float ag[8][4] = {}, au[8][4] = {};
    pf_fc1_k2d(gbook, pt.xslot, gate_w, pt.g_mat, hidden, ffn, pt.c, 0u, pt.g_ek, pt.active_ti, tid, j, lane, sm, ag);
    prim::block_sync();
    pf_fc1_k2d(ubook, pt.xslot, up_w, pt.u_mat, hidden, ffn, pt.c, 1u, pt.u_ek, pt.active_ti, tid, j, lane, sm, au);
    pf_fc1_epilogue(ag, au, gate_sv, up_sv, down_su, down_pre, pt, ffn, flags, up_cap, gate_cap, tid, j, lane, sm);
}

#endif
#endif

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 3 || PF_ONLY_KIND == 4

template <u32 WW>
union alignas(16) pf_down_smem {
    PF_K_SMEM(WW)
    struct {
        float out[32][132];
        u32 rids[64];
        float wts[64];
    } e;
};

struct pf_down_tile {
    u32 ob0, t, b, raw, nr, active_ti, ek;
    bool has1, keep_l2, off;
    const u8* mat;
    const u32* rids;
};

template <bool DUAL>
static __device__ __forceinline__ bool pf_down_start(
    const u32* meta, const u8* down_w, u32 rows, u32 n, u32 ffn, u32 count, u32 first, u32 dk2,
    u32 flags, pf_down_tile& pt) {
    u32 n_ob = n >> 7u, across = DUAL ? ((n_ob + 1u) >> 1u) : n_ob, num_t = meta[0];
    pt.off = false;
    pt.nr = 0u;
    u32 bx;
    if (!pf_order_tile(across, num_t, flags, bx, pt.t)) return false;
    pt.ob0 = DUAL ? (bx << 1u) : bx;
    pt.has1 = DUAL && ((pt.ob0 + 1u) < n_ob);
    u32 max_t = min(rows, (rows >> 6u) + count + 1u);
    const u32* td = meta + 1u + 3u * pt.t;
    pt.b = td[0]; u32 off = td[1]; pt.nr = td[2];
    pt.rids = meta + 1u + 3u * max_t + off;
    if ((pt.off = pt.b >= count) || pt.nr == 0u) return false;
    pt.raw = first + pt.b;
    pt.active_ti = (pt.nr + 7u) >> 3u;
    pt.keep_l2 = (pt.t + 1u < num_t && td[3] == pt.b);
    if (dk2 != 0u && threadIdx.x == 0u && pt.ob0 == 0u && (pt.t == 0u || td[-3] != pt.b)) {
        trellis::note_hit(down_w, pt.b);
    }
    pt.mat = pf_mat(down_w, n, ffn, dk2, pt.b, pt.ek);
    return true;
}

template <u32 WW>
static __device__ __forceinline__ void pf_down_epilogue(
    const float acc[8][4], const float* down_sv, const void* signs_out, float* out, u32 ob,
    u32 nr, u32 raw, u32 n, u32 flags, u32 j, u32 lane, pf_down_smem<WW>& sm, const pf_order& o) {
    bool order = (flags & PF_ORDER) != 0u;
    u32 base_col = (ob << 7u) + (lane << 2u);
    float sc[4];
    trellis::load4(down_sv + u64(raw) * n + base_col, sc);
    if ((flags & PF_HAS_SIGNS_OUT) != 0u) {
        float sg[4];
        trellis::load_e4_as(signs_out, base_col, (flags & PF_SIGNS_OUT_BF16) != 0u, sg);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) sc[i] *= sg[i];
    }
    bool down_bf16 = (flags & PF_DOWN_Y_BF16) != 0u;
    u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;

    for (u32 half = 0u; half < 2u; half++) {
        u32 r_off = half << 5u;
        if (r_off >= nr) break;
        u32 cnt = min(32u, nr - r_off);
        prim::block_sync();
#pragma unroll
        for (u32 ti = 0u; ti < 4u; ti++) {
            u32 lr = (ti << 3u) + rc;
            sm.e.out[lr][col] = acc[(half << 2u) + ti][0];
            sm.e.out[lr][col + 8u] = acc[(half << 2u) + ti][2];
            sm.e.out[lr + 1u][col] = acc[(half << 2u) + ti][1];
            sm.e.out[lr + 1u][col + 8u] = acc[(half << 2u) + ti][3];
        }
        prim::block_sync();
        for (u32 r = j; r < cnt; r += 8u) {
            u32 sr = r_off + r, tok = sm.e.rids[sr];
            float wt = sm.e.wts[sr], v[4];
            trellis::load4(&sm.e.out[r][lane << 2u], v);
            trellis::wht128(v, trellis::INV_SQRT128);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                v[i] *= sc[i];
                if (down_bf16) v[i] = prim::round_bf16(v[i]);
            }
            float r0 = v[0] * wt, r1 = v[1] * wt, r2 = v[2] * wt, r3 = v[3] * wt;
            if (order) {
                float* row = o.pick + (u64(ob) * o.rows + tok) * 128u + (lane << 2u);
                pf_order_st(row, make_float4(r0, r1, r2, r3));
                continue;
            }
            float* dst = out + u64(tok) * n + base_col;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "f"(r0), "f"(r1), "f"(r2), "f"(r3)
                         : "memory");
#else
            atomicAdd(dst + 0u, r0); atomicAdd(dst + 1u, r1);
            atomicAdd(dst + 2u, r2); atomicAdd(dst + 3u, r3);
#endif
        }
    }
    if (order) pf_order_finish(o, ob, sm.e.rids, nr, out, n);
}

template <u32 K2, u32 BOOK, bool DUAL, u32 WW>
static __device__ __forceinline__ void pf_down_body(
    const float* down_pre_f, const u8* down_w, const float* down_sv, const void* wts,
    const void* signs_out, float* out, u32 n, u32 ffn, u32 k_top, u32 flags,
    const pf_down_tile& pt, pf_down_smem<WW>& sm, const pf_order& o) {
    constexpr u32 TB = 16u * K2;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, chunks = ffn >> 7u;
    const u32* dslot = reinterpret_cast<const u32*>(down_pre_f) + u64(pt.t) * chunks * PF_STRIDE;
    bool in_side = (trellis::word(down_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 stride = (in_side ? u64(n >> 1u) : 64ull) * u64(TB);
    u64 ob_step = (in_side ? 64ull : u64(ffn >> 1u)) * u64(TB);
    const u8* base0 = pt.mat + u64(pt.ob0) * ob_step;
    bool aln = (reinterpret_cast<u64>(pt.mat) & 15ull) == 0ull;
    trellis::word_map wm = trellis::book_map<K2, BOOK, PF_MX8 != 0>(lane);

    float acc0[8][4] = {}, acc1[8][4] = {};
    u32 pref[8];
    pf_cp_btab(sm.k.btab[0], dslot, tid, pt.active_ti);
    pf_ld_w<K2>(base0, tid, aln, pt.keep_l2, pref);

#if PF_MX8
    trellis::blk_store_k2<K2>(pref, tid, sm.k.wtiles[0]);
#endif
    u32 bs = 0u;
    for (u32 c = 0u; c < chunks; c++) {
#if PF_MX8
        u32 bs_cur = bs, bs_nxt = (bs + 1u == 3u) ? 0u : (bs + 1u);
        u32* wt0 = (!DUAL && (c & 1u)) ? sm.k.wtiles[1] : sm.k.wtiles[0];
        u32* wt1 = DUAL ? sm.k.wtiles[1] : ((c & 1u) ? sm.k.wtiles[0] : sm.k.wtiles[1]);
#else
        u32 bs_cur = c & 1u, bs_nxt = bs_cur ^ 1u;
        u32* wt0 = sm.k.wtiles;
        u32* wt1 = sm.k.wtiles;
        trellis::blk_store_k2<K2>(pref, tid, wt0);
#endif
        if (c + 1u < chunks) {
            pf_cp_btab(sm.k.btab[bs_nxt], dslot + u64(c + 1u) * PF_STRIDE, tid, pt.active_ti);
            matmul::cp_wait1();
        } else matmul::cp_wait0();
        prim::block_sync();
        if constexpr (!DUAL) {
            if (c + 1u < chunks) { base0 += stride; pf_ld_w<K2>(base0, tid, aln, pt.keep_l2, pref); }
            pf_run_mma<K2, BOOK>(wt0, sm.k.btab[bs_cur], j, lane, pt.active_ti, wm, acc0);
            if (c + 1u < chunks) {
#if PF_MX8
                trellis::blk_store_k2<K2>(pref, tid, wt1);
#else
                prim::block_sync();
#endif
            }
        } else {
            if (pt.has1) pf_ld_w<K2>(base0 + ob_step, tid, aln, pt.keep_l2, pref);
            pf_run_mma<K2, BOOK>(wt0, sm.k.btab[bs_cur], j, lane, pt.active_ti, wm, acc0);
            if (pt.has1) {
#if !PF_MX8
                prim::block_sync();
#endif
                trellis::blk_store_k2<K2>(pref, tid, wt1);
                prim::block_sync();
            }
            if (c + 1u < chunks) { base0 += stride; pf_ld_w<K2>(base0, tid, aln, pt.keep_l2, pref); }
            if (pt.has1) pf_run_mma<K2, BOOK>(wt1, sm.k.btab[bs_cur], j, lane, pt.active_ti, wm, acc1);
            if (c + 1u < chunks) {
#if PF_MX8
                if (!pt.has1) prim::block_sync();
                trellis::blk_store_k2<K2>(pref, tid, wt0);
#else
                prim::block_sync();
#endif
            }
        }
        bs = bs_nxt;
    }
    trellis::scale_acc<BOOK, 8u>(acc0);
    if constexpr (DUAL) {
        if (pt.has1) trellis::scale_acc<BOOK, 8u>(acc1);
    }
    prim::block_sync();
    if (tid < pt.nr) {
        u32 rid = pt.rids[tid];
        sm.e.rids[tid] = (flags & PF_ORDER) != 0u ? rid : rid / k_top;
        sm.e.wts[tid] = ((flags & PF_W_BF16) != 0u)
                            ? prim::from_bf16(reinterpret_cast<const u16*>(wts)[rid])
                            : reinterpret_cast<const float*>(wts)[rid];
    }
    pf_down_epilogue(acc0, down_sv, signs_out, out, pt.ob0, pt.nr, pt.raw, n, flags, j, lane, sm, o);
    if constexpr (DUAL) {
        if (pt.has1) pf_down_epilogue(acc1, down_sv, signs_out, out, pt.ob0 + 1u, pt.nr, pt.raw, n, flags, j, lane, sm, o);
    }
}

#define PF_DOWN_ARGS \
    const float* down_pre_f, const u32* meta, const u8* down_w, const float* down_sv, \
    const void* wts, const void* signs_out, float* out, float* pick, u32* done, \
    u32 rows, u32 n, u32 ffn, u32 count, u32 k_top, u32 first, \
    u32 dk2, u32 dbook, u32 flags
#define PF_DN_P const float* down_pre_f, const u8* down_w, const float* down_sv, const void* wts, \
    const void* signs_out, float* out, u32 n, u32 ffn, u32 k_top, u32 flags, \
    const pf_down_tile& pt, pf_down_smem<2048u>& sm, const pf_order& o
#define PF_DN_A down_pre_f, down_w, down_sv, wts, signs_out, out, n, ffn, k_top, flags, pt, sm, o

template <u32 K2, u32 BOOK, bool DUAL>
static __device__ __noinline__ void pf_down_run(PF_DN_P) {
    pf_down_body<K2, BOOK, DUAL, 2048u>(PF_DN_A);
}

template <u32 BOOK, bool DUAL>
static __device__ __forceinline__ void pf_down_bits(PF_DN_P) {
    if (pt.ek == 4u) pf_down_run<4u, BOOK, DUAL>(PF_DN_A);
    else if (pt.ek == 6u) pf_down_run<6u, BOOK, DUAL>(PF_DN_A);
    else pf_down_run<8u, BOOK, DUAL>(PF_DN_A);
}

#define PF_DOWN_PROLOGUE(DUAL, K2ARG)                                                             \
    if (pf_down_zero(out, rows, k_top, n, flags)) return;                                         \
    __shared__ pf_down_tile pt;                                                                   \
    __shared__ bool ok;                                                                           \
    if (threadIdx.x == 0u) ok = pf_down_start<DUAL>(meta, down_w, rows, n, ffn, count, first, K2ARG, flags, pt); \
    prim::block_sync();                                                                           \
    const pf_order o{pick, done, rows, k_top};                                                    \
    if (!ok && pt.off && pt.nr > 0u && (flags & PF_ORDER) != 0u)                                  \
        pf_order_off(o, pt.rids, pt.nr, pt.ob0, pt.has1, out, n);                                 \
    if (!ok) return;

#if !defined(PF_ONLY_K2_GEN)

#define PF_DOWN_FAST(NAME, K2, BOOK, DUAL, WW)                                                    \
    extern "C" __global__ __launch_bounds__(PF_THREADS, PF_DOWN_BLK) void NAME(PF_DOWN_ARGS) {    \
        (void)dk2; (void)dbook;                                                                   \
        PF_DOWN_PROLOGUE(DUAL, K2)                                                                \
        __shared__ pf_down_smem<WW> sm;                                                           \
        pf_down_body<K2, BOOK, DUAL, WW>(PF_DN_A);                                                \
    }

#define PF_DOWN_PMCGX(NAME, DUAL)                                                                 \
    extern "C" __global__ __launch_bounds__(PF_THREADS, PF_DOWN_BLK) void NAME(PF_DOWN_ARGS) {    \
        (void)dbook;                                                                              \
        PF_DOWN_PROLOGUE(DUAL, dk2)                                                               \
        __shared__ pf_down_smem<2048u> sm;                                                        \
        pf_down_bits<trellis::BOOK_PMCGX, DUAL>(PF_DN_A);                                         \
    }

#define PF_DOWN_GEN(NAME, DUAL)                                                                   \
    extern "C" __global__ __launch_bounds__(PF_THREADS, PF_DOWN_BLK) void NAME(PF_DOWN_ARGS) {    \
        PF_DOWN_PROLOGUE(DUAL, dk2)                                                               \
        __shared__ pf_down_smem<2048u> sm;                                                        \
        if (dbook == trellis::BOOK_PMCGX) pf_down_bits<trellis::BOOK_PMCGX, DUAL>(PF_DN_A);       \
        else if (dbook == trellis::BOOK_PMUL1X) pf_down_bits<trellis::BOOK_PMUL1X, DUAL>(PF_DN_A); \
        else if (dbook == trellis::BOOK_MUL1) pf_down_bits<trellis::BOOK_MUL1, DUAL>(PF_DN_A);    \
        else pf_down_bits<trellis::BOOK_MCG, DUAL>(PF_DN_A);                                      \
    }

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 3 || PF_ONLY_KIND == 4
#if defined(PF_ONLY_KIND) && PF_ONLY_KIND == 3
#define PF_DN_EMIT(S, K2, B, W) PF_DOWN_FAST(PF_FN(pf_dn1_##S), K2, B, false, W)
#define PF_DN_EMIT_P PF_DOWN_PMCGX(PF_FN(pf_dn1_pmcgx), false)
#define PF_DN_EMIT_G PF_DOWN_GEN(PF_FN(pf_dn1_gen), false)
#elif defined(PF_ONLY_KIND) && PF_ONLY_KIND == 4
#define PF_DN_EMIT(S, K2, B, W) PF_DOWN_FAST(PF_FN(pf_dn2_##S), K2, B, true, W)
#define PF_DN_EMIT_P PF_DOWN_PMCGX(PF_FN(pf_dn2_pmcgx), true)
#define PF_DN_EMIT_G PF_DOWN_GEN(PF_FN(pf_dn2_gen), true)
#else
#define PF_DN_EMIT(S, K2, B, W) PF_DOWN_FAST(PF_FN(pf_dn1_##S), K2, B, false, W) PF_DOWN_FAST(PF_FN(pf_dn2_##S), K2, B, true, W)
#define PF_DN_EMIT_P PF_DOWN_PMCGX(PF_FN(pf_dn1_pmcgx), false) PF_DOWN_PMCGX(PF_FN(pf_dn2_pmcgx), true)
#define PF_DN_EMIT_G PF_DOWN_GEN(PF_FN(pf_dn1_gen), false) PF_DOWN_GEN(PF_FN(pf_dn2_gen), true)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 2 && (!defined(PF_ONLY_K2) || PF_ONLY_K2 == 6))
PF_DN_EMIT(k3, 6u, trellis::BOOK_PMCGX, 1536u)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 2 && (!defined(PF_ONLY_K2) || PF_ONLY_K2 == 8))
PF_DN_EMIT(k4, 8u, trellis::BOOK_PMCGX, 2048u)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 1 && (!defined(PF_ONLY_K2) || PF_ONLY_K2 == 4))
PF_DN_EMIT(k2_mul1, 4u, trellis::BOOK_MUL1, 1024u)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 1 && (!defined(PF_ONLY_K2) || PF_ONLY_K2 == 6))
PF_DN_EMIT(k3_mul1, 6u, trellis::BOOK_MUL1, 1536u)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 1 && (!defined(PF_ONLY_K2) || PF_ONLY_K2 == 8))
PF_DN_EMIT(k4_mul1, 8u, trellis::BOOK_MUL1, 2048u)
#endif
#if defined(PF_ONLY_BOOK) && PF_ONLY_BOOK == 4
PF_DN_EMITX(PF_NAME3(k, PF_ONLY_K, _pmul1x), PF_ONLY_K2, trellis::BOOK_PMUL1X, 256u * PF_ONLY_K2)
#endif
#if !defined(PF_ONLY_BOOK) || (PF_ONLY_BOOK == 2 && !defined(PF_ONLY_K2))
PF_DN_EMIT_P
#endif
#if !defined(PF_ONLY_BOOK) || PF_ONLY_BOOK == 0
PF_DN_EMIT_G
#endif
#endif

#elif !PF_MX8

template <u32 BOOK, bool DUAL>
static __device__ __forceinline__ void pf_down_k2(PF_DN_P) {
    if (pt.ek == 3u) pf_down_run<3u, BOOK, DUAL>(PF_DN_A);
    else if (pt.ek == 5u) pf_down_run<5u, BOOK, DUAL>(PF_DN_A);
    else pf_down_bits<BOOK, DUAL>(PF_DN_A);
}

#define PF_DOWN_K2(NAME, DUAL)                                                                    \
    extern "C" __global__ __launch_bounds__(PF_THREADS, PF_DOWN_BLK) void NAME(PF_DOWN_ARGS) {    \
        PF_DOWN_PROLOGUE(DUAL, dk2)                                                               \
        __shared__ pf_down_smem<2048u> sm;                                                        \
        if (dbook == trellis::BOOK_PMUL1X_F16) pf_down_k2<trellis::BOOK_PMUL1X_F16, DUAL>(PF_DN_A); \
        else if (dbook == trellis::BOOK_PMCGX) pf_down_k2<trellis::BOOK_PMCGX, DUAL>(PF_DN_A);    \
        else if (dbook == trellis::BOOK_PMUL1X) pf_down_k2<trellis::BOOK_PMUL1X, DUAL>(PF_DN_A);  \
        else if (dbook == trellis::BOOK_MUL1) pf_down_bits<trellis::BOOK_MUL1, DUAL>(PF_DN_A);    \
        else pf_down_bits<trellis::BOOK_MCG, DUAL>(PF_DN_A);                                      \
    }

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 3
PF_DOWN_K2(pf_dn1_k2, false)
#endif
#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 4
PF_DOWN_K2(pf_dn2_k2, true)
#endif

#endif
#endif

#endif  // TESSERA_CUDA
