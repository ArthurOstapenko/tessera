// Vectorized CUDA fused RMSNorm and residual gate prefill kernels.

#include <tessera/1/core>
#include "resid_gate_common.cuh"

#if defined(TESSERA_CUDA)

using namespace tessera;

#ifndef RGN_PF_THREADS
#define RGN_PF_THREADS 512
#endif
#ifndef RGN_PF_MIN_BLOCKS
#define RGN_PF_MIN_BLOCKS 1
#endif
#ifndef RGN_PF_GEN_MIN_BLOCKS
#define RGN_PF_GEN_MIN_BLOCKS 1
#endif

static_assert(RGN_PF_THREADS == 512, "rgn_pf_block_sum assumes 16 warps (512 threads)");

namespace {

TESSERA_FN float rgn_pf_block_sum(float sq, float sm_red[2][RGN_PF_THREADS / 32],
                                  u32 warp, u32 lane, u32& slot) {
    sq = rgn_warp_sum(sq);
    if (lane == 0u) sm_red[slot][warp] = sq;
    prim::block_sync();
    // Reduce 16 warps via four warp shuffles.
    float tot = sm_red[slot][lane & 15u];
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 8u, 16);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4u, 16);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2u, 16);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1u, 16);
    slot ^= 1u;
    return tot;
}

// MODE 0 generic, 1..5 fused prefill chain shapes.
template <u32 IO_MODE, u32 TRIPS, u32 MODE>
TESSERA_FN void rgn_pf_run(
    const u8* a, const u8* b, const u8* resid, const u8* w_inner, const u8* w_post,
    const u8* gate, const u8* w_next, u8* out, u8* out_x,
    u32 rows, u32 width, u32 flags, float eps_inner, float eps_post, float eps_next) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u64 row_base = u64(row) * u64(width);
    float inv_w = 1.0f / float(width);

    const bool has_inner = (MODE == 1u || MODE == 3u) ? true  : (MODE != 0u) ? false : ((flags & F_HAS_INNER) != 0u);
    const bool inner_w   = (MODE == 1u || MODE == 3u) ? true  : (MODE != 0u) ? false : ((flags & F_INNER_W) != 0u);
    const bool has_add   = (MODE == 1u || MODE == 3u || MODE == 5u) ? true : (MODE != 0u) ? false : ((flags & F_HAS_ADD) != 0u);
    const bool has_post  = (MODE != 0u) ? true : ((flags & F_HAS_POST) != 0u);
    const bool post_w    = (MODE != 0u) ? true : ((flags & F_POST_W) != 0u);
    const bool has_next  = (MODE != 0u) ? true : ((flags & F_HAS_NEXT) != 0u);
    const bool next_w    = (MODE != 0u) ? true : ((flags & F_NEXT_W) != 0u);
    const bool save_x    = (MODE == 1u || MODE == 2u || MODE == 5u) ? true : (MODE != 0u) ? false : ((flags & F_SAVE_X) != 0u);

    __shared__ float sm_red[2][RGN_PF_THREADS / 32];
    u32 slot = 0u;
    float4 v0[TRIPS], v1[TRIPS];

    // Stage 1: inner RMS norm and add.
    if (has_inner) {
        float sq0 = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = (tid + t * RGN_PF_THREADS) << 3u;
            if (col < width) {
                rgn_ld8_act<IO_MODE>(a, row_base + u64(col), flags, B_A, v0[t], v1[t]);
                sq0 += rgn_sq4(v0[t]) + rgn_sq4(v1[t]);
            }
        }
        float tot0 = rgn_pf_block_sum(sq0, sm_red, warp, lane, slot);
        float inv_inner = rsqrtf(tot0 * inv_w + eps_inner);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = (tid + t * RGN_PF_THREADS) << 3u;
            if (col < width) {
                u64 off = row_base + u64(col);
                float4 wi0 = make_float4(1.f, 1.f, 1.f, 1.f), wi1 = make_float4(1.f, 1.f, 1.f, 1.f);
                if (inner_w) rgn_ldg8_wt<IO_MODE>(w_inner, u64(col), flags, B_WI, wi0, wi1);
                float4 b0, b1;
                rgn_ld8_act<IO_MODE>(b, off, flags, B_B, b0, b1);
                float4 s0 = rgn_scale4(v0[t], inv_inner, inner_w, wi0);
                float4 s1 = rgn_scale4(v1[t], inv_inner, inner_w, wi1);
                v0[t] = make_float4(b0.x + s0.x, b0.y + s0.y, b0.z + s0.z, b0.w + s0.w);
                v1[t] = make_float4(b1.x + s1.x, b1.y + s1.y, b1.z + s1.z, b1.w + s1.w);
            }
        }
    } else if (has_post) {
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = (tid + t * RGN_PF_THREADS) << 3u;
            if (col < width) {
                u64 off = row_base + u64(col);
                rgn_ld8_act<IO_MODE>(a, off, flags, B_A, v0[t], v1[t]);
                if (has_add) {
                    float4 b0, b1;
                    rgn_ld8_act<IO_MODE>(b, off, flags, B_B, b0, b1);
                    v0[t] = make_float4(v0[t].x + b0.x, v0[t].y + b0.y, v0[t].z + b0.z, v0[t].w + b0.w);
                    v1[t] = make_float4(v1[t].x + b1.x, v1[t].y + b1.y, v1[t].z + b1.z, v1[t].w + b1.w);
                }
            }
        }
    }

    // Stage 2: optional post RMS norm.
    float inv_post = 0.0f;
    if (has_post) {
        float sq1 = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = (tid + t * RGN_PF_THREADS) << 3u;
            if (col < width) {
                sq1 += rgn_sq4(v0[t]) + rgn_sq4(v1[t]);
            }
        }
        float tot1 = rgn_pf_block_sum(sq1, sm_red, warp, lane, slot);
        inv_post = rsqrtf(tot1 * inv_w + eps_post);
    }

    // Stage 3: residual gate blend + optional save_x + next norm sum-of-squares.
    float sq2 = 0.0f;
#pragma unroll
    for (u32 t = 0u; t < TRIPS; t++) {
        u32 col = (tid + t * RGN_PF_THREADS) << 3u;
        if (col < width) {
            u64 off = row_base + u64(col);
            float4 br0, br1;
            if (has_post) {
                float4 wp0 = make_float4(1.f, 1.f, 1.f, 1.f), wp1 = make_float4(1.f, 1.f, 1.f, 1.f);
                if (post_w) rgn_ldg8_wt<IO_MODE>(w_post, u64(col), flags, B_WP, wp0, wp1);
                br0 = rgn_scale4(v0[t], inv_post, post_w, wp0);
                br1 = rgn_scale4(v1[t], inv_post, post_w, wp1);
            } else {
                rgn_ld8_act<IO_MODE>(a, off, flags, B_A, br0, br1);
            }
            float4 r0, r1, g0, g1;
            rgn_ld8_act<IO_MODE>(resid, off, flags, B_R, r0, r1);
            rgn_ldg8_wt<IO_MODE>(gate, u64(col), flags, B_G, g0, g1);
            float4 x0 = rgn_blend4(br0, r0, g0);
            float4 x1 = rgn_blend4(br1, r1, g1);
            if (has_next) {
                if (save_x) rgn_st8_act<IO_MODE>(out_x, off, x0, x1, flags, B_OUTX);
                v0[t] = x0;
                v1[t] = x1;
                sq2 += rgn_sq4(x0) + rgn_sq4(x1);
            } else {
                rgn_st8_act<IO_MODE>(out, off, x0, x1, flags, B_OUT);
            }
        }
    }

    // Stage 4: optional trailing RMS norm.
    if (has_next) {
        float tot2 = rgn_pf_block_sum(sq2, sm_red, warp, lane, slot);
        float inv_next = rsqrtf(tot2 * inv_w + eps_next);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = (tid + t * RGN_PF_THREADS) << 3u;
            if (col < width) {
                float4 wn0 = make_float4(1.f, 1.f, 1.f, 1.f), wn1 = make_float4(1.f, 1.f, 1.f, 1.f);
                if (next_w) rgn_ldg8_wt<IO_MODE>(w_next, u64(col), flags, B_WN, wn0, wn1);
                float4 h0 = rgn_scale4(v0[t], inv_next, next_w, wn0);
                float4 h1 = rgn_scale4(v1[t], inv_next, next_w, wn1);
                rgn_st8_act<IO_MODE>(out, row_base + u64(col), h0, h1, flags, B_OUT);
            }
        }
    }
}

}  // namespace

#define RGN_PF_DEF_BLK(NAME, IO_MODE, TRIPS, MODE, BLK)                                       \
    extern "C" __global__ __launch_bounds__(RGN_PF_THREADS, BLK) void NAME(                   \
        const u8* a, const u8* b, const u8* resid, const u8* w_inner, const u8* w_post,       \
        const u8* gate, const u8* w_next, u8* out, u8* out_x,                                 \
        u32 rows, u32 width, u32 flags, float eps_inner, float eps_post, float eps_next) {    \
        TESSERA_PDL();                                                                        \
        rgn_pf_run<IO_MODE, TRIPS, MODE>(a, b, resid, w_inner, w_post, gate, w_next, out,     \
                                         out_x, rows, width, flags, eps_inner, eps_post,      \
                                         eps_next);                                           \
    }
#define RGN_PF_DEF(NAME, IO_MODE, TRIPS, MODE)                                                \
    RGN_PF_DEF_BLK(NAME, IO_MODE, TRIPS, MODE, RGN_PF_MIN_BLOCKS)

// BF16-activations + F32-weights fast path (zero runtime dtype branches).
RGN_PF_DEF(cuda_rgn_pf_t1_moe_bf16,     1u, 1u, 1u)
RGN_PF_DEF(cuda_rgn_pf_t1_post_bf16,    1u, 1u, 2u)
RGN_PF_DEF(cuda_rgn_pf_t2_moe_bf16,     1u, 2u, 1u)
RGN_PF_DEF(cuda_rgn_pf_t2_post_bf16,    1u, 2u, 2u)
RGN_PF_DEF(cuda_rgn_pf_t2_moe_ns_bf16,  1u, 2u, 3u)
RGN_PF_DEF(cuda_rgn_pf_t2_post_ns_bf16, 1u, 2u, 4u)
RGN_PF_DEF(cuda_rgn_pf_t2_add_bf16,     1u, 2u, 5u)

// All-F32 fast path.
RGN_PF_DEF(cuda_rgn_pf_t2_moe_f32,      0u, 2u, 1u)
RGN_PF_DEF(cuda_rgn_pf_t2_post_f32,     0u, 2u, 2u)
RGN_PF_DEF(cuda_rgn_pf_t2_moe_ns_f32,   0u, 2u, 3u)
RGN_PF_DEF(cuda_rgn_pf_t2_post_ns_f32,  0u, 2u, 4u)
RGN_PF_DEF(cuda_rgn_pf_t2_add_f32,      0u, 2u, 5u)

// Dynamic mixed BF16/F32 path (e.g. all-BF16 weights + activations).
RGN_PF_DEF(cuda_rgn_pf_t2_moe_mix,      2u, 2u, 1u)
RGN_PF_DEF(cuda_rgn_pf_t2_post_mix,     2u, 2u, 2u)
RGN_PF_DEF(cuda_rgn_pf_t2_moe_ns_mix,   2u, 2u, 3u)
RGN_PF_DEF(cuda_rgn_pf_t2_post_ns_mix,  2u, 2u, 4u)
RGN_PF_DEF(cuda_rgn_pf_t2_add_mix,      2u, 2u, 5u)

// Generic variants covering all chain shapes up to 8192.
RGN_PF_DEF(cuda_rgn_pf_t1_gen_f32,      0u, 1u, 0u)
RGN_PF_DEF(cuda_rgn_pf_t1_gen_mix,      2u, 1u, 0u)
RGN_PF_DEF_BLK(cuda_rgn_pf_t2_gen_mix,  2u, 2u, 0u, RGN_PF_GEN_MIN_BLOCKS)

#endif
