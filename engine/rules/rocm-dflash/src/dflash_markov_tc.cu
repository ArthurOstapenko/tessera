// RDNA BF16 WMMA fused Markov step kernel for ROCm.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

#ifndef TESSERA_LANES
#define TESSERA_LANES 32u
#endif
#define MTC_WAVES 4u
#define MTC_THREADS (MTC_WAVES * TESSERA_LANES)

#if defined(RDM_WAVES_PER_EU) && RDM_WAVES_PER_EU > 0
#define MTC_BOUNDS __launch_bounds__(MTC_THREADS) __attribute__((amdgpu_waves_per_eu(RDM_WAVES_PER_EU, 16)))
#else
#define MTC_BOUNDS __launch_bounds__(MTC_THREADS)
#endif

namespace {

#if (defined(__GFX11__) || defined(__GFX12__)) && TESSERA_LANES == 32

union alignas(16) MtcSmem {
    short w[MTC_WAVES][16][64];
    struct {
        float val[MTC_WAVES][16];
        u32 idx[MTC_WAVES][16];
    } red;
};

TESSERA_FN void mtc_pick(float& bv, u32& bi, float v, u32 i) {
    if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
    }
}

TESSERA_FN uint4 mtc_emb8(const u8* emb, u64 off, bool bf16) {
    if (bf16) {
        return *reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(emb) + off);
    }
    const float* ep = reinterpret_cast<const float*>(emb) + off;
    return prim::pack_bf16x8(
        *reinterpret_cast<const float4*>(ep),
        *reinterpret_cast<const float4*>(ep + 4));
}

TESSERA_FN float mtc_base(const u8* base3, u64 off, bool bf16) {
    if (bf16) {
        return prim::from_bf16(reinterpret_cast<const u16*>(base3)[off]);
    }
    return reinterpret_cast<const float*>(base3)[off];
}

TESSERA_FN void mtc_stage_emb(
    const u8* emb, short* sm_x, u32 p0, u32 p_cnt, u32 rank, u32 x_stride, bool bf16) {
    u32 rank_pad = (rank + 15u) & ~15u;
    u32 x_chunks = rank_pad >> 3u;
    uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (u32 idx = threadIdx.x; idx < 16u * x_chunks; idx += MTC_THREADS) {
        u32 ip = idx / x_chunks;
        u32 kc = (idx - ip * x_chunks) << 3u;
        uint4 xv = zero4;
        if (ip < p_cnt && kc < rank) {
            xv = mtc_emb8(emb, u64(p0 + ip) * u64(rank) + kc, bf16);
        }
        *reinterpret_cast<uint4*>(sm_x + u64(ip) * u64(x_stride) + kc) = xv;
    }
    prim::lds_barrier();
}

#endif

}  // namespace

// RDNA BF16 WMMA fused step matmul and chunked peaks.
extern "C" __global__ MTC_BOUNDS void rocm_dspark_step_tc(
    const u8* __restrict__ emb, const u8* __restrict__ w2,
    const u8* __restrict__ base3, u32* __restrict__ out,
    u32 picks, u32 width, u32 rank, u32 n_steps,
    u32 step_idx, u32 parts, u32 p_tile, u32 flags) {
#if (defined(__GFX11__) || defined(__GFX12__)) && TESSERA_LANES == 32
    u32 blk = blockIdx.x;
    u32 p_blk = blk / parts;
    u32 part = blk - p_blk * parts;
    u32 p0 = p_blk * p_tile;
    if (p0 >= picks) {
        return;
    }
    u32 p_cnt = (p0 + p_tile <= picks) ? p_tile : (picks - p0);
    u32 tiles = (width + 63u) >> 6u;
    u32 base_t = tiles / parts;
    u32 rem_t = tiles - base_t * parts;
    u32 t0 = part * base_t + ((part < rem_t) ? part : rem_t);
    u32 t1 = t0 + base_t + ((part < rem_t) ? 1u : 0u);
    u64 f64 = u64(t0) << 6ull;
    u64 t64 = u64(t1) << 6ull;
    u32 from = (f64 < u64(width)) ? u32(f64) : width;
    u32 to = (t64 < u64(width)) ? u32(t64) : width;

    extern __shared__ uint4 raw_smem[];
    __shared__ MtcSmem sm;
    short* sm_x = reinterpret_cast<short*>(raw_smem);
    bool emb_bf16 = (flags & 1u) != 0u;
    bool base_bf16 = (flags & 2u) != 0u;
    bool out_bf16 = (flags & 8u) != 0u;
    u32 x_stride = ((rank + 15u) & ~15u) + 8u;
    mtc_stage_emb(emb, sm_x, p0, p_cnt, rank, x_stride, emb_bf16);

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 lane16 = lane & 15u;
    u32 half_r = lane >> 4u;
    u32 r0 = lane >> 3u;
    u32 c8 = lane & 7u;
    u32 lsw = (lane16 & 7u) << 3u;
    const u16* w2_u16 = reinterpret_cast<const u16*>(w2);
    const short* sx_row = sm_x + u64(lane16) * u64(x_stride);
    bool pick_ok = (lane16 < p_cnt);
    u64 b_row = pick_ok
        ? (u64(p0 + lane16) * u64(n_steps) + u64(step_idx)) * u64(width)
        : 0ull;

    float best = __uint_as_float(0xff800000u);
    u32 arg = width;
    uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (u32 vb = from + (warp << 4u); vb < to; vb += MTC_WAVES * 16u) {
        prim::wmma_f32 acc = {};
        for (u32 k0 = 0u; k0 < rank; k0 += 64u) {
            u32 kc = k0 + (c8 << 3u);
            bool kc_ok = (kc < rank);
            uint4 wv[4];
#pragma unroll
            for (u32 s = 0u; s < 4u; s++) {
                u32 vr = vb + r0 + (s << 2u);
                wv[s] = (vr < to && kc_ok)
                    ? *reinterpret_cast<const uint4*>(w2_u16 + u64(vr) * u64(rank) + kc)
                    : zero4;
            }
#pragma unroll
            for (u32 s = 0u; s < 4u; s++) {
                u32 r = r0 + (s << 2u);
                *reinterpret_cast<uint4*>(&sm.w[warp][r][(c8 ^ (r & 7u)) << 3u]) = wv[s];
            }
            prim::lds_wait();
            u32 k_rem = rank - k0;
            u32 k_lim = (k_rem < 64u) ? k_rem : 64u;
#pragma unroll
            for (u32 kk = 0u; kk < 64u; kk += 16u) {
                if (kk < k_lim) {
                    prim::wmma_bf16 wf =
                        prim::wmma_frag_ld<prim::wmma_bf16>(sm.w[warp][lane16], lsw, kk, lane);
                    prim::wmma_bf16 xf =
                        prim::wmma_frag_ld<prim::wmma_bf16>(sx_row, 0u, k0 + kk, lane);
                    acc = prim::mma_bf16(acc, wf, xf);
                }
            }
            prim::lds_wait();
        }
        if (pick_ok) {
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                u32 v = vb + prim::wmma_row(half_r, e);
                if (v < to) {
                    float sum = mtc_base(base3, b_row + v, base_bf16) + acc[e];
                    float val = out_bf16 ? prim::round_bf16(sum) : sum;
                    if (val > best) {
                        best = val;
                        arg = v;
                    }
                }
            }
        }
    }

    mtc_pick(best, arg, prim::wave_xor_f32(best, 16u), prim::wave_xor_u32(arg, 16u));
    prim::lds_barrier();
    if (lane < 16u) {
        sm.red.val[warp][lane] = best;
        sm.red.idx[warp][lane] = arg;
    }
    prim::lds_barrier();
    if (tid < p_cnt) {
        float bv = sm.red.val[0][tid];
        u32 bi = sm.red.idx[0][tid];
#pragma unroll
        for (u32 w = 1u; w < MTC_WAVES; w++) {
            mtc_pick(bv, bi, sm.red.val[w][tid], sm.red.idx[w][tid]);
        }
        u64 dst = (u64(p0 + tid) * u64(parts) + u64(part)) * 2ull;
        out[dst] = __float_as_uint(bv);
        out[dst + 1ull] = bi;
    }
#else
    (void)emb; (void)w2; (void)base3; (void)out;
    (void)picks; (void)width; (void)rank; (void)n_steps;
    (void)step_idx; (void)parts; (void)p_tile; (void)flags;
#endif
}

#endif
