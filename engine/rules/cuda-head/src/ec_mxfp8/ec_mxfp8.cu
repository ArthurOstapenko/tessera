// Warp-parallel entropy-coded MXFP8 decode kernels (canonical Huffman LUT).
#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#ifndef EC_EVICT
#define EC_EVICT 1
#endif
#ifndef EC_M1_BLK
#define EC_M1_BLK 6
#endif
#ifndef EC_MN_BLK
#define EC_MN_BLK 4
#endif
#if defined(TESSERA_CUDA)
using namespace tessera;
namespace {
constexpr u32 EC_WARPS = 4u;
constexpr u32 EC_THREADS = EC_WARPS * 32u;
constexpr u32 EC_HEAD = 320u;
constexpr u32 EC_FIXED_CH = 272u;
constexpr u32 EC_RAW_MARK = 0xFFu;

TESSERA_FN float ec_e8m0(u32 eb) {
    u32 bits = (eb == 0u) ? 0x00400000u : ((eb == 0xFFu) ? 0x7FC00000u : (eb << 23u));
    return __uint_as_float(bits);
}
TESSERA_FN float ec_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
TESSERA_FN u64 ec_evict_pol() {
#if EC_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}
TESSERA_FN uint4 ec_ld4(const void* p, u64 pol) {
#if EC_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    u32 d[4];
    mma::ld_nc_v4(static_cast<const u8*>(p), d);
    return make_uint4(d[0], d[1], d[2], d[3]);
#endif
}
TESSERA_FN float ec_epi(float v, u32 mode, const mma::o_t* __restrict__ other, u32 r, u32 row, u32 n) {
#if defined(EC_PLAIN)
    (void)mode; (void)other; (void)r; (void)row; (void)n; return v;
#else
    if (mode == 0u) return v;
#if defined(EC_MID_BF16)
    v = __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
#endif
    u32 c = epi::code(mode);
    float o = epi::per_out(c) ? mma::load_o(other, u64(r) * u64(n) + u64(row))
                              : (epi::per_col(c) ? mma::load_o(other, u64(row)) : 0.0f);
    return epi::apply(v, c, o);
#endif
}
TESSERA_FN u32 ec_pack2(u32 n2, u32 e0, u32 e1) {
    return ((n2 & 0x07u) | ((n2 & 0x08u) << 4u) | (e0 << 3u)) |
           (((n2 & 0x70u) << 4u) | ((n2 & 0x80u) << 8u) | (e1 << 11u));
}
TESSERA_FN u32 ec_dec1(const u8* sm_lut, u64& bb, u32& nb) {
    u32 ent = u32(sm_lut[bb & 0xFFu]);
    u32 len = ent & 0xFu;
    bb >>= len;
    nb -= len;
    return ent >> 4u;
}
template <u32 M, bool TILED>
TESSERA_FN void ec_fma4(
    float acc[M], float2 w0, float2 w1, const mma::x_t* __restrict__ x,
    u32 r0, u32 active_m, u64 col, u32 k) {
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        if constexpr (TILED) {
            if (r >= active_m) continue;
        }
        float4 xv = mma::load_x4(x + u64(r0 + r) * u64(k) + col);
        acc[r] = fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w1.x, xv.z, fmaf(w1.y, xv.w, acc[r]))));
    }
}

template <u32 M, bool TILED>
TESSERA_FN void ec_run(
    const mma::x_t* __restrict__ x, const u8* __restrict__ w, const mma::o_t* __restrict__ other,
    mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode, u32 exp_stride) {
    extern __shared__ __align__(16) u8 dyn_smem[];
    u8* sm_lut = dyn_smem;
    u32* sm_fix_all = reinterpret_cast<u32*>(dyn_smem + 256u);
    u8* sm_exp_all = dyn_smem + 256u + EC_WARPS * EC_FIXED_CH;

    u32 tid = threadIdx.x;
    if (tid < 64u) {
        reinterpret_cast<u32*>(sm_lut)[tid] = reinterpret_cast<const u32*>(w + 64u)[tid];
    }
    prim::block_sync();

    u32 warp = tid >> 5u, lane = tid & 31u;
    u32 row = blockIdx.x * EC_WARPS + warp;
    u32 r0 = TILED ? (blockIdx.y * M) : 0u;
    if (row >= n || (TILED && r0 >= m)) return;
    u32 active_m = TILED ? min(M, m - r0) : M;

    u32 tile_k = *reinterpret_cast<const u32*>(w + 12u);
    u64 fixed_off = *reinterpret_cast<const u64*>(w + 16u);
    u64 exp_off = *reinterpret_cast<const u64*>(w + 24u);
    const u32* tile_offs = reinterpret_cast<const u32*>(w + EC_HEAD);
    const u8* fixed_buf = w + fixed_off;
    const u8* exp_buf = w + exp_off;

    u32 chunks = k >> 9u;
    u32 tile_ch = tile_k >> 9u;
    u32 n_tiles = (chunks + tile_ch - 1u) / tile_ch;
    u64 pol = ec_evict_pol();
    const u8* f_row = fixed_buf + u64(row) * (u64(chunks) * u64(EC_FIXED_CH));
    u32* sm_f = sm_fix_all + warp * (EC_FIXED_CH >> 2u);
    const u8* sm_f8 = reinterpret_cast<const u8*>(sm_f);
    u8* my_exp = sm_exp_all + warp * exp_stride;
    const u32* sm_exp_u32 = reinterpret_cast<const u32*>(my_exp);

    float acc[M];
#pragma unroll
    for (u32 r = 0u; r < M; r++) acc[r] = 0.0f;

    for (u32 ti = 0u; ti < n_tiles; ti++) {
        u32 ch0 = ti * tile_ch;
        u32 ch_cnt = min(tile_ch, chunks - ch0);
        uint4 fcur;
        if (lane < 17u) fcur = ec_ld4(f_row + u64(ch0) * u64(EC_FIXED_CH) + (lane << 4u), pol);

        u32 tidx = row * n_tiles + ti;
        u64 e_start = u64(tile_offs[tidx]) << 4u;
        u64 e_end = u64(tile_offs[tidx + 1u]) << 4u;
        u32 e_bytes = u32(e_end - e_start);
        const u8* e_src = exp_buf + e_start;
        for (u32 off = lane << 4u; off < e_bytes; off += 512u) {
            *reinterpret_cast<uint4*>(my_exp + off) = ec_ld4(e_src + off, pol);
        }
        if (lane == 0u) *reinterpret_cast<uint4*>(my_exp + e_bytes) = make_uint4(0u, 0u, 0u, 0u);
        __syncwarp();

        bool is_raw = (my_exp[0] == EC_RAW_MARK);
        u32 max_widx = (exp_stride >> 2u) - 1u;
        u32 widx = 0u, nb = 0u;
        u64 bb = 0ull;
        if (!is_raw) {
            u32 my_len = u32(my_exp[lane]);
            u32 my_off = my_len;
#pragma unroll
            for (u32 d = 1u; d < 32u; d <<= 1u) {
                u32 v = __shfl_up_sync(0xFFFFFFFFu, my_off, d);
                if (lane >= d) my_off += v;
            }
            my_off = 32u + (my_off - my_len);
            widx = my_off >> 2u;
            u32 init_sh = (my_off & 3u) << 3u;
            u32 w0 = sm_exp_u32[min(widx, max_widx)];
            u32 w1 = sm_exp_u32[min(widx + 1u, max_widx)];
            bb = (u64(w0) | (u64(w1) << 32u)) >> init_sh;
            nb = 64u - init_sh;
            widx += 2u;
        }

        for (u32 lc = 0u; lc < ch_cnt; lc++) {
            u32 ch = ch0 + lc;
            if (lane < 17u) *reinterpret_cast<uint4*>(sm_f + (lane << 2u)) = fcur;
            __syncwarp();
            if (lc + 1u < ch_cnt && lane < 17u) {
                fcur = ec_ld4(f_row + u64(ch + 1u) * u64(EC_FIXED_CH) + (lane << 4u), pol);
            }
#pragma unroll
            for (u32 step = 0u; step < 2u; step++) {
                float sc = ec_e8m0(sm_f8[step * 8u + (lane >> 2u)]);
                u32 nibs = sm_f[4u + step * 32u + lane];
                u64 col = (u64(ch) << 9u) + (u64(step) << 8u) + u64(lane << 3u);
                u32 e0, e1, e2, e3, e4, e5, e6, e7;
                if (is_raw) {
                    u32 ew = sm_exp_u32[8u + (lc * 2u + step) * 32u + lane];
                    e0 = ew & 0xFu; e1 = (ew >> 4u) & 0xFu;
                    e2 = (ew >> 8u) & 0xFu; e3 = (ew >> 12u) & 0xFu;
                    e4 = (ew >> 16u) & 0xFu; e5 = (ew >> 20u) & 0xFu;
                    e6 = (ew >> 24u) & 0xFu; e7 = (ew >> 28u) & 0xFu;
                } else {
                    if (nb <= 32u) { bb |= u64(sm_exp_u32[min(widx++, max_widx)]) << nb; nb += 32u; }
                    e0 = ec_dec1(sm_lut, bb, nb); e1 = ec_dec1(sm_lut, bb, nb);
                    e2 = ec_dec1(sm_lut, bb, nb); e3 = ec_dec1(sm_lut, bb, nb);
                    if (nb <= 32u) { bb |= u64(sm_exp_u32[min(widx++, max_widx)]) << nb; nb += 32u; }
                    e4 = ec_dec1(sm_lut, bb, nb); e5 = ec_dec1(sm_lut, bb, nb);
                    e6 = ec_dec1(sm_lut, bb, nb); e7 = ec_dec1(sm_lut, bb, nb);
                }
                float2 wa0 = mma::e4m3x2_to_f32x2(ec_pack2(nibs, e0, e1));
                float2 wa1 = mma::e4m3x2_to_f32x2(ec_pack2(nibs >> 8u, e2, e3));
                wa0.x *= sc; wa0.y *= sc; wa1.x *= sc; wa1.y *= sc;
                ec_fma4<M, TILED>(acc, wa0, wa1, x, r0, active_m, col, k);

                float2 wb0 = mma::e4m3x2_to_f32x2(ec_pack2(nibs >> 16u, e4, e5));
                float2 wb1 = mma::e4m3x2_to_f32x2(ec_pack2(nibs >> 24u, e6, e7));
                wb0.x *= sc; wb0.y *= sc; wb1.x *= sc; wb1.y *= sc;
                ec_fma4<M, TILED>(acc, wb0, wb1, x, r0, active_m, col + 4u, k);
            }
            __syncwarp();
        }
    }
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        if constexpr (TILED) {
            if (r >= active_m) continue;
        }
        float s = ec_warp_sum(acc[r]);
        if (lane == 0u) {
            u32 rr = r0 + r;
            mma::store_y(out, u64(rr) * u64(n) + u64(row), ec_epi(s, mode, other, rr, row, n));
        }
    }
}
}  // namespace

#define EC_DEF(NAME, M, TILED, BLK) \
    extern "C" __global__ __launch_bounds__(EC_THREADS, BLK) void NAME( \
        const mma::x_t* __restrict__ x, const u8* __restrict__ w, \
        const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, \
        u32 m, u32 n, u32 k, u32 mode, u32 exp_stride) { \
        ec_run<M, TILED>(x, w, other, out, m, n, k, mode, exp_stride); \
    }

EC_DEF(cuda_ec_mxfp8_m1, 1u, false, EC_M1_BLK)
EC_DEF(cuda_ec_mxfp8_m2, 2u, false, EC_MN_BLK)
EC_DEF(cuda_ec_mxfp8_m3, 3u, false, EC_MN_BLK)
EC_DEF(cuda_ec_mxfp8_m4, 4u, false, EC_MN_BLK)
EC_DEF(cuda_ec_mxfp8_mt, 4u, true, EC_MN_BLK)
#endif
