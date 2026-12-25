// Narrow Q8_0 decode GEMV with epilogues and fused down+inject.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "linear_util.cuh"

#ifndef Q8N_WARPS
#define Q8N_WARPS 8u
#endif
#ifndef Q8N_BLK
#define Q8N_BLK 2
#endif
#ifndef Q8N_LOAD
#define Q8N_LOAD 0u
#endif
#ifndef Q8N_EPI
#define Q8N_EPI 0u
#endif
#ifndef Q8N_MID_BF16
#define Q8N_MID_BF16 0u
#endif
#ifndef DN_BF16
#define DN_BF16 0
#endif
#ifndef INJ_BF16
#define INJ_BF16 0
#endif

#if defined(TESSERA_CUDA)

namespace q8n {
using namespace tessera;

constexpr u32 BLK_BYTES = 34u;
constexpr u32 CHUNK_BYTES = 16u * BLK_BYTES;  // 544 bytes = 34 uint4s.
constexpr u32 SM_WORDS = 140u;

TESSERA_FN uint4 ld4_pol(const void* p, u64 pol) {
#if Q8N_LOAD == 1
    (void)pol;
    return lu_ld_cs4(p);
#elif Q8N_LOAD == 2
    return lu_ld_evict4(p, pol);
#else
    (void)pol;
    return lu_ld_nc4(p);
#endif
}

TESSERA_FN uint4 ld4_safe(const u8* p, bool a16, u64 pol) {
    if (a16) return ld4_pol(p, pol);
    u64 a = reinterpret_cast<u64>(p);
    if ((a & 3ull) == 0ull) {
        const u32* q = reinterpret_cast<const u32*>(p);
        return make_uint4(__ldg(q), __ldg(q + 1u), __ldg(q + 2u), __ldg(q + 3u));
    }
    const u16* h = reinterpret_cast<const u16*>(p);
    u32 h0 = __ldg(h), h1 = __ldg(h + 1u), h2 = __ldg(h + 2u), h3 = __ldg(h + 3u);
    u32 h4 = __ldg(h + 4u), h5 = __ldg(h + 5u), h6 = __ldg(h + 6u), h7 = __ldg(h + 7u);
    return make_uint4(h0 | (h1 << 16u), h2 | (h3 << 16u), h4 | (h5 << 16u), h6 | (h7 << 16u));
}

TESSERA_FN u32 sm_u32(const u32* s, u32 bo) {
    u32 w = bo >> 2u;
    if ((bo & 2u) == 0u) return s[w];
    return __funnelshift_r(s[w], s[w + 1u], 16u);
}

TESSERA_FN float4 unpack_i8x4(u32 c) {
    return make_float4(static_cast<float>(static_cast<signed char>(c & 0xFFu)),
                       static_cast<float>(static_cast<signed char>((c >> 8u) & 0xFFu)),
                       static_cast<float>(static_cast<signed char>((c >> 16u) & 0xFFu)),
                       static_cast<float>(static_cast<signed char>(c >> 24u)));
}

TESSERA_FN void ld_x8(const mma::x_t* p, float4& x0, float4& x1) {
#if defined(X_BF16)
    uint4 h = __ldg(reinterpret_cast<const uint4*>(p));
    x0 = make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                     __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
    x1 = make_float4(__uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
                     __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u));
#else
    x0 = mma::load_x4(p);
    x1 = mma::load_x4(p + 4u);
#endif
}

TESSERA_FN float dot8(float4 w0, float4 w1, float4 x0, float4 x1) {
    float d = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, w0.w * x0.w)));
    return fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, fmaf(w1.w, x1.w, d))));
}

TESSERA_FN float r_bf16(float v) {
    return __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
}

template <bool BF16>
TESSERA_FN void store_elem(void* p, u64 idx, float v) {
    if constexpr (BF16) reinterpret_cast<u16*>(p)[idx] = mma::f32_to_bf16(v);
    else reinterpret_cast<float*>(p)[idx] = v;
}

template <u32 MT>
TESSERA_FN void q8_accum_sub(const u32* sm, const u8* sm_u8, const mma::x_t* x, u32 m, u32 row0,
                             u32 k, u32 blk, u32 q, u32 x_base, float (&acc)[MT]) {
    u32 bo = blk * BLK_BYTES;
    float sc = mma::f16_to_f32(*reinterpret_cast<const u16*>(sm_u8 + bo));
    u32 c0 = sm_u32(sm, bo + 2u + (q << 3u));
    u32 c1 = sm_u32(sm, bo + 6u + (q << 3u));
    float4 w0 = unpack_i8x4(c0);
    float4 w1 = unpack_i8x4(c1);
    u32 x_off = x_base + (blk << 5u) + (q << 3u);
#pragma unroll
    for (u32 mi = 0u; mi < MT; mi++) {
        if (MT == 1u || row0 + mi < m) {
            float4 x0, x1;
            ld_x8(x + u64(row0 + mi) * k + x_off, x0, x1);
            acc[mi] = fmaf(sc, dot8(w0, w1, x0, x1), acc[mi]);
        }
    }
}

template <u32 MT>
TESSERA_FN void q8_row_dot(u32* sm, const mma::x_t* x, const u8* w, u32 m, u32 row0, u32 col,
                           u32 k, u32 warp, u32 lane, float (&acc)[MT]) {
    u32 ng = k >> 5u;
    u32 chunks = ng >> 4u;
    u64 row_bytes = u64(ng) * BLK_BYTES;
    const u8* w_row = w + u64(col) * row_bytes;
    const u8* sm_u8 = reinterpret_cast<const u8*>(sm);
    bool a16 = ((reinterpret_cast<u64>(w_row)) & 15ull) == 0ull;
    u64 pol = (Q8N_LOAD == 2u) ? lu_evict_pol() : 0ull;
    u32 sub_blk = lane >> 2u;
    u32 q = lane & 3u;
#pragma unroll
    for (u32 mi = 0u; mi < MT; mi++) acc[mi] = 0.0f;
    for (u32 ch = warp; ch < chunks; ch += Q8N_WARPS) {
        if (ch >= Q8N_WARPS) __syncwarp();
        const u8* p = w_row + u64(ch) * CHUNK_BYTES;
        *reinterpret_cast<uint4*>(sm + (lane << 2u)) = ld4_safe(p + (lane << 4u), a16, pol);
        if (lane < 2u) {
            *reinterpret_cast<uint4*>(sm + 128u + (lane << 2u)) =
                ld4_safe(p + 512u + (lane << 4u), a16, pol);
        }
        __syncwarp();
        u32 x_base = ch << 9u;
        q8_accum_sub<MT>(sm, sm_u8, x, m, row0, k, sub_blk, q, x_base, acc);
        q8_accum_sub<MT>(sm, sm_u8, x, m, row0, k, sub_blk + 8u, q, x_base, acc);
    }
#if !defined(Q8N_K512)
    u32 rem = ng & 15u;
    if (rem > 0u && warp == (chunks % Q8N_WARPS)) {
        __syncwarp();
        const u16* tp = reinterpret_cast<const u16*>(w_row + u64(chunks) * CHUNK_BYTES);
        u16* sm_h = reinterpret_cast<u16*>(sm);
        u32 rem_h = rem * 17u;
        for (u32 i = lane; i < rem_h; i += 32u) sm_h[i] = __ldg(tp + i);
        __syncwarp();
        u32 x_base = chunks << 9u;
        if (sub_blk < rem) q8_accum_sub<MT>(sm, sm_u8, x, m, row0, k, sub_blk, q, x_base, acc);
        if (sub_blk + 8u < rem) {
            q8_accum_sub<MT>(sm, sm_u8, x, m, row0, k, sub_blk + 8u, q, x_base, acc);
        }
    }
#endif
}

template <u32 MT>
TESSERA_FN void bf16_row_dot(const mma::x_t* x, const u16* w, u32 m, u32 row0, u32 col, u32 k,
                             u32 warp, u32 lane, float (&acc)[MT]) {
    u32 steps = k >> 8u;
    const u16* wr = w + u64(col) * u64(k);
#pragma unroll
    for (u32 mi = 0u; mi < MT; mi++) acc[mi] = 0.0f;
    auto step_at = [&](u32 idx) {
        uint4 h = __ldg(reinterpret_cast<const uint4*>(wr + idx));
        float4 w0 = make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                                __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
        float4 w1 = make_float4(__uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
                                __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u));
#pragma unroll
        for (u32 mi = 0u; mi < MT; mi++) {
            if (MT == 1u || row0 + mi < m) {
                float4 x0, x1;
                ld_x8(x + u64(row0 + mi) * k + idx, x0, x1);
                acc[mi] += dot8(w0, w1, x0, x1);
            }
        }
    };
    for (u32 st = warp; st < steps; st += Q8N_WARPS) {
        step_at((st << 8u) + (lane << 3u));
    }
#if !defined(Q8N_K512)
    if ((k & 255u) != 0u && warp == (steps % Q8N_WARPS)) {
        u32 idx = (steps << 8u) + (lane << 3u);
        if (idx < k) step_at(idx);
    }
#endif
}

template <u32 MT>
TESSERA_FN void run_narrow(const mma::x_t* x, const u8* w, mma::y_t* out, u32 m, u32 n, u32 k,
                           float ep_a, float ep_b) {
    TESSERA_PDL();
    __shared__ __align__(16) u32 sm_buf[Q8N_WARPS][SM_WORDS];
    __shared__ float part[MT][Q8N_WARPS];
    u32 col = blockIdx.x;
    u32 row0 = blockIdx.y * MT;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    if (col >= n || row0 >= m) return;
    float acc[MT];
    q8_row_dot<MT>(sm_buf[warp], x, w, m, row0, col, k, warp, lane, acc);
#pragma unroll
    for (u32 mi = 0u; mi < MT; mi++) {
        float ws = lu_warp_sum(acc[mi]);
        if (lane == 0u) part[mi][warp] = ws;
    }
    prim::block_sync();
    if (threadIdx.x >= MT) return;
    u32 mi = threadIdx.x;
    if (row0 + mi >= m) return;
    float s = 0.0f;
#pragma unroll
    for (u32 wi = 0u; wi < Q8N_WARPS; wi++) s += part[mi][wi];
#if Q8N_MID_BF16 & 1u
    s = r_bf16(s);
#endif
#if Q8N_EPI != 0
    float v = ep_a * s;
#if Q8N_MID_BF16 & 2u
    v = r_bf16(v);
#endif
#if Q8N_EPI == 1
    s = v / (1.0f + expf(-v));
#elif Q8N_EPI == 2
    s = 1.0f / (1.0f + expf(-v));
#if Q8N_MID_BF16 & 4u
    s = r_bf16(s);
#endif
    s = ep_b * s;
#endif
#endif
    mma::store_y(out, u64(row0 + mi) * n + col, s);
}

template <u32 MT>
TESSERA_FN void run_hc_di(const mma::x_t* x, const u8* w_dn, const u16* w_inj, void* down_out,
                          void* inj_out, u32 m, u32 n_dn, u32 n_inj, u32 k, float s1_dn,
                          float s1_inj, float s2_inj) {
    TESSERA_PDL();
    __shared__ __align__(16) u32 sm_buf[Q8N_WARPS][SM_WORDS];
    __shared__ float part[MT][Q8N_WARPS];
    u32 col = blockIdx.x;
    u32 row0 = blockIdx.y * MT;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    if (col >= n_dn + n_inj || row0 >= m) return;
    bool is_dn = col < n_dn;
    float acc[MT];
    if (is_dn) {
        q8_row_dot<MT>(sm_buf[warp], x, w_dn, m, row0, col, k, warp, lane, acc);
    } else {
        bf16_row_dot<MT>(x, w_inj, m, row0, col - n_dn, k, warp, lane, acc);
    }
#pragma unroll
    for (u32 mi = 0u; mi < MT; mi++) {
        float ws = lu_warp_sum(acc[mi]);
        if (lane == 0u) part[mi][warp] = ws;
    }
    prim::block_sync();
    if (threadIdx.x >= MT) return;
    u32 mi = threadIdx.x;
    if (row0 + mi >= m) return;
    float s = 0.0f;
#pragma unroll
    for (u32 wi = 0u; wi < Q8N_WARPS; wi++) s += part[mi][wi];
    u32 r = row0 + mi;
    if (is_dn) {
        float v = s1_dn * s;
        store_elem<DN_BF16 != 0>(down_out, u64(r) * n_dn + col, v / (1.0f + expf(-v)));
    } else {
        float y = s2_inj / (1.0f + expf(-(s1_inj * s)));
        store_elem<INJ_BF16 != 0>(inj_out, u64(r) * n_inj + (col - n_dn), y);
    }
}

}  // namespace q8n

using namespace tessera;

#define Q8N_DEF(MT)                                                                               \
    extern "C" __global__ __launch_bounds__(Q8N_WARPS * 32u, Q8N_BLK) void tessera_q8_narrow_m##MT( \
        const mma::x_t* __restrict__ x, const u8* __restrict__ w, mma::y_t* __restrict__ out,    \
        u32 m, u32 n, u32 k, float ep_a, float ep_b) {                                           \
        q8n::run_narrow<MT##u>(x, w, out, m, n, k, ep_a, ep_b);                                  \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(Q8N_WARPS * 32u, Q8N_BLK) void tessera_q8_hc_di_m##MT( \
        const mma::x_t* __restrict__ x, const u8* __restrict__ w_dn,                             \
        const u16* __restrict__ w_inj, void* __restrict__ down_out, void* __restrict__ inj_out,  \
        u32 m, u32 n_dn, u32 n_inj, u32 k, float s1_dn, float s1_inj, float s2_inj) {            \
        q8n::run_hc_di<MT##u>(x, w_dn, w_inj, down_out, inj_out, m, n_dn, n_inj, k, s1_dn,       \
                              s1_inj, s2_inj);                                                   \
    }

Q8N_DEF(1)
Q8N_DEF(2)
Q8N_DEF(4)
Q8N_DEF(8)

#undef Q8N_DEF

#endif
