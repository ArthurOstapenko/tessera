#include <tessera/1/core>
#include <tessera/1/trellis>
#include <tessera/1/matmul>

using namespace tessera;

#if defined(TESSERA_CUDA)

#if !defined(DTR_FORCE_FP16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define DTR_MX8 1
constexpr u32 DTR_TILE = trellis::MX8_TILE;
#ifndef DTR_T8_BLK
#define DTR_T8_BLK 2
#endif
#else
#define DTR_MX8 0
constexpr u32 DTR_TILE = 512u;
#ifndef DTR_T8_BLK
#define DTR_T8_BLK 2
#endif
#endif

#ifndef DTR_PREP_BLK
#define DTR_PREP_BLK 3
#endif
#ifndef DTR_T16_BLK
#define DTR_T16_BLK 2
#endif
#ifndef DTR_GEN8_BLK
#define DTR_GEN8_BLK 2
#endif
#ifndef DTR_GEN16_BLK
#define DTR_GEN16_BLK 2
#endif
#ifndef DTR_RED_BLK
#define DTR_RED_BLK 4
#endif

constexpr u32 DTR_STRIDE = 8u * DTR_TILE;

template <u32 NT>
union alignas(16) dtr_pre_smem {
    static constexpr u32 BS = (NT == 8u) ? 2u : 1u;
    struct { u32 btab[BS][NT * DTR_TILE]; u32 wtiles[2][2048]; } k;
    struct { float out[32][128]; u32 rot[4 * DTR_TILE]; } e;
};

static __device__ __forceinline__ void dtr_store_frag(u32* tile, u32 row, u32 lane, bool valid,
                                                      const float v[4]) {
#if DTR_MX8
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

template <u32 K, u32 BOOK, u32 NT>
static __device__ __forceinline__ void dtr_run_mma(const u32* wtiles, const u32* btab, u32 j,
                                                   u32 lane, u32 active_ti,
                                                   const trellis::word_map& wm,
                                                   float acc[NT][4]) {
#if DTR_MX8
    (void)active_ti;
    trellis::blk_mma_mx8<K, BOOK, NT>(wtiles, btab, j, lane, wm, acc);
#else
    if constexpr (NT == 16u) {
        if (active_ti < 16u) {
            constexpr u32 TW = 8u * K;
            const u32* xb = btab + (lane << 1u);
#pragma unroll
            for (u32 u = 0u; u < 8u; u++) {
                u32 raw = (K == 4u || lane < TW) ? wtiles[(u * 8u + j) * TW + lane] : 0u;
                u32 fa[4];
                trellis::decode_word<K, BOOK>(raw, wm, fa);
#pragma unroll
                for (u32 ti = 0u; ti < 16u; ti++) {
                    if (ti < active_ti) {
                        uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * 512u + u * 64u);
                        u32 fb[2] = {b2.x, b2.y};
                        trellis::mma_m16n8k16(acc[ti], fa, fb);
                    }
                }
            }
            return;
        }
    }
    (void)active_ti;
    trellis::blk_mma<K, BOOK, NT>(wtiles, btab + (lane << 1u), 512u, j, lane, wm, acc);
#endif
}

// Rotates and quantizes dense inputs once per 64x128 block.
extern "C" __global__ __launch_bounds__(256, DTR_PREP_BLK) void dtr_prep(
    const trellis::x_t* x, const float* suh, float* out, u32 m, u32 k, u32 turned) {
    u32 c0 = blockIdx.x, rt = blockIdx.y, r0 = rt << 6u;
    if (r0 >= m) return;
    u32 nr = min(64u, m - r0), active_ti = (nr + 7u) >> 3u;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    __shared__ u32 btab[DTR_STRIDE];
    u32 col = (c0 << 7u) + (lane << 2u);
    float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (turned != 0u) trellis::load4(suh + col, sc);
#pragma unroll
    for (u32 ti = 0u; ti < 8u; ti++) {
        if (ti >= active_ti) break;
        u32 r = (ti << 3u) + j;
        float v[4] = {};
        if (r < nr) {
            trellis::load_x4(x + u64(r0 + r) * k + col, v);
            if (turned != 0u) {
                v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
                trellis::wht128(v, trellis::INV_SQRT128);
            }
        }
        dtr_store_frag(btab + ti * DTR_TILE, j, lane, r < nr, v);
    }
    prim::block_sync();
    u32 nblk = k >> 7u, n_v4 = active_ti * (DTR_TILE >> 2u);
    uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<u32*>(out) +
                                          (u64(rt) * nblk + c0) * DTR_STRIDE);
    const uint4* src = reinterpret_cast<const uint4*>(btab);
    for (u32 i = tid; i < n_v4; i += 256u) dst[i] = src[i];
}

template <u32 K>
static __device__ __forceinline__ void dtr_load_w(u32* dst, const u8* gb, bool aligned, u32 tid) {
    if (aligned) {
        matmul::cp16(dst + (tid << 2u), gb + (tid << 4u), true);
        if constexpr (K == 3u) {
            if (tid < 128u) matmul::cp16(dst + 1024u + (tid << 2u), gb + 4096u + (tid << 4u), true);
        } else if constexpr (K == 4u) {
            matmul::cp16(dst + 1024u + (tid << 2u), gb + 4096u + (tid << 4u), true);
        }
        return;
    }
    u32 reg[8];
    trellis::blk_load<K>(gb, tid, false, reg);
    trellis::blk_store<K>(reg, tid, dst);
}

template <u32 NT>
static __device__ __forceinline__ void dtr_load_x(u32* dst_base, const u32* xpre, u32 c0,
                                                  u32 blk_total, u32 rblk, u32 active_ti,
                                                  u32 tid) {
    constexpr u32 SUBS = NT / 8u;
#pragma unroll
    for (u32 s = 0u; s < SUBS; s++) {
        u32 want = (active_ti > s * 8u) ? min(active_ti - s * 8u, 8u) : 0u;
        if (want > 0u) {
            u32 rt = rblk * SUBS + s, n_v4 = want * (DTR_TILE >> 2u);
            const u32* src = xpre + (u64(rt) * blk_total + c0) * DTR_STRIDE;
            u32* dst = dst_base + s * DTR_STRIDE;
            for (u32 i = tid; i < n_v4; i += 256u) {
                matmul::cp16(dst + (i << 2u), src + (i << 2u), true);
            }
        }
    }
}

template <u32 K, u32 BOOK, u32 NT, bool TURNED, bool SPLIT, bool ROT_OUT = false>
static __device__ __forceinline__ void dtr_pre_body(const float* xpre_f, const u8* w,
                                                    const float* svh, const trellis::o_t* other,
                                                    const u8* bias_p, trellis::y_t* out, u32 m,
                                                    u32 n, u32 k, u32 mode, u32 ks,
                                                    dtr_pre_smem<NT>& sm) {
    constexpr u32 TB = 32u * K, BS = dtr_pre_smem<NT>::BS;
    u32 blk_total = k >> 7u, xslot = (mode >> EPI_SLOT_SHIFT) & 3u;
    const u32* xpre = reinterpret_cast<const u32*>(xpre_f) +
                      u64(xslot) * u64((m + 63u) >> 6u) * blk_total * DTR_STRIDE;
    u32 nblk = n >> 7u, mb = (m + 8u * NT - 1u) / (8u * NT);
    u32 ob_in = SPLIT ? (blockIdx.x % nblk) : blockIdx.x;
    u32 p = SPLIT ? (blockIdx.x / nblk) : 0u;
    if (ob_in >= nblk || p >= ks || blockIdx.y >= mb) return;
    u32 ob = ob_in, rblk = blockIdx.y;
    if constexpr (!SPLIT) matmul::swizzle(nblk, mb, ob_in, blockIdx.y, ob, rblk, 16u);
    u32 r0 = rblk * (8u * NT);
    if (r0 >= m) return;
    u32 nr = min(8u * NT, m - r0), active_ti = (nr + 7u) >> 3u;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 blk_per = SPLIT ? (blk_total / ks) : blk_total, ib0 = SPLIT ? (p * blk_per) : 0u;
    bool aligned = (reinterpret_cast<u64>(w + trellis::HEAD) & 15ull) == 0ull;
    bool input_side = (*reinterpret_cast<const u32*>(w + 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB);
    const u8* gb = trellis::tile_ptr<K>(w, k, n, 0u, ib0 << 3u, ob, input_side);
    trellis::word_map wm = trellis::map_word<K>(lane);
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    dtr_load_w<K>(sm.k.wtiles[0], gb, aligned, tid);
    if constexpr (BS == 2u) dtr_load_x<NT>(sm.k.btab[0], xpre, ib0, blk_total, rblk, active_ti, tid);
    matmul::cp_commit();
    for (u32 c0 = 0u; c0 < blk_per; c0++) {
        u32 st = c0 & 1u, bst = (BS == 2u) ? st : 0u;
        bool has_nxt = (c0 + 1u < blk_per);
        if constexpr (BS == 1u) {
            dtr_load_x<NT>(sm.k.btab[0], xpre, ib0 + c0, blk_total, rblk, active_ti, tid);
            matmul::cp_commit();
        }
        if (has_nxt) {
            gb += sG;
            dtr_load_w<K>(sm.k.wtiles[st ^ 1u], gb, aligned, tid);
            if constexpr (BS == 2u) {
                dtr_load_x<NT>(sm.k.btab[st ^ 1u], xpre, ib0 + c0 + 1u, blk_total, rblk, active_ti, tid);
            }
            matmul::cp_commit();
            matmul::cp_wait1();
        } else {
            matmul::cp_wait0();
        }
        prim::block_sync();
        dtr_run_mma<K, BOOK, NT>(sm.k.wtiles[st], sm.k.btab[bst], j, lane, active_ti, wm, acc);
        if (has_nxt) prim::block_sync();
    }
    u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;
    if constexpr (SPLIT) {
        trellis::y_t* pp = out + (u64(ob) * ks + p) * m * 128u;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (ti >= active_ti) break;
            u32 r = r0 + (ti << 3u) + rc;
            if (r < m) {
                trellis::store_y(pp, u64(r) * 128u + col, acc[ti][0]);
                trellis::store_y(pp, u64(r) * 128u + col + 8u, acc[ti][2]);
            }
            if (r + 1u < m) {
                trellis::store_y(pp, u64(r + 1u) * 128u + col, acc[ti][1]);
                trellis::store_y(pp, u64(r + 1u) * 128u + col + 8u, acc[ti][3]);
            }
        }
        return;
    }
    if constexpr (!TURNED) {
        u32 ob0 = ob << 7u, c0 = ob0 + col, c1 = c0 + 8u;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            if (ti >= active_ti) break;
            u32 r = r0 + (ti << 3u) + rc;
            if (r < m) {
                u64 off0 = u64(r) * n;
                trellis::store_y(out, off0 + c0, matmul::epilogue(acc[ti][0], other, off0 + c0, c0, mode, bias_p));
                trellis::store_y(out, off0 + c1, matmul::epilogue(acc[ti][2], other, off0 + c1, c1, mode, bias_p));
            }
            if (r + 1u < m) {
                u64 off1 = u64(r + 1u) * n;
                trellis::store_y(out, off1 + c0, matmul::epilogue(acc[ti][1], other, off1 + c0, c0, mode, bias_p));
                trellis::store_y(out, off1 + c1, matmul::epilogue(acc[ti][3], other, off1 + c1, c1, mode, bias_p));
            }
        }
        return;
    }
    u32 base = (ob << 7u) + (lane << 2u), eb = epi::code(mode);
    float sc[4], bias[4] = {}, suh_n[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    trellis::load4(svh + base, sc);
    if (epi::per_col(eb)) trellis::load_o4(other + base, bias);
    else if constexpr (!ROT_OUT) {
        if (eb == EPI_BIAS_ADD) matmul::load_b4(bias_p, base, epi::bias_bf16(mode), bias);
    }
    if constexpr (ROT_OUT) trellis::load4(reinterpret_cast<const float*>(bias_p) + base, suh_n);
#pragma unroll
    for (u32 h = 0u; h < NT; h += 4u) {
        if (h >= active_ti) break;
        prim::block_sync();
#pragma unroll
        for (u32 ti = 0u; ti < 4u; ti++) {
            u32 r = ((h + ti) << 3u) + rc, lr = (ti << 3u) + rc;
            if (r < nr) { sm.e.out[lr][col] = acc[h + ti][0]; sm.e.out[lr][col + 8u] = acc[h + ti][2]; }
            if (r + 1u < nr) { sm.e.out[lr + 1u][col] = acc[h + ti][1]; sm.e.out[lr + 1u][col + 8u] = acc[h + ti][3]; }
        }
        prim::block_sync();
        if constexpr (ROT_OUT) {
            u32 n_ti = min(4u, active_ti - h);
#pragma unroll
            for (u32 ti = 0u; ti < 4u; ti++) {
                if (ti >= n_ti) break;
                u32 r = ((h + ti) << 3u) + j;
                float v[4] = {};
                if (r < nr) {
                    trellis::load4(&sm.e.out[(ti << 3u) + j][lane << 2u], v);
                    trellis::wht128(v, trellis::INV_SQRT128);
                    v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
                    matmul::apply_epi4(other, u64(r0 + r) * n + base, bias, v, mode);
                    v[0] *= suh_n[0]; v[1] *= suh_n[1]; v[2] *= suh_n[2]; v[3] *= suh_n[3];
                    trellis::wht128(v, trellis::INV_SQRT128);
                }
                dtr_store_frag(sm.e.rot + ti * DTR_TILE, j, lane, r < nr, v);
            }
            prim::block_sync();
            u32 rt = (r0 >> 6u) + (h >> 3u), n_v4 = n_ti * (DTR_TILE >> 2u);
            uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<u32*>(out) +
                                                  (u64(rt) * nblk + ob) * DTR_STRIDE +
                                                  (h & 4u) * DTR_TILE);
            const uint4* src = reinterpret_cast<const uint4*>(sm.e.rot);
            for (u32 i = tid; i < n_v4; i += 256u) dst[i] = src[i];
        } else {
#pragma unroll
            for (u32 ti = 0u; ti < 4u; ti++) {
                u32 r = ((h + ti) << 3u) + j;
                if (r < nr) {
                    float v[4];
                    trellis::load4(&sm.e.out[(ti << 3u) + j][lane << 2u], v);
                    trellis::wht128(v, trellis::INV_SQRT128);
                    v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
                    u64 off = u64(r0 + r) * n + base;
                    matmul::apply_epi4(other, off, bias, v, mode);
                    trellis::store_y4(out + off, make_float4(v[0], v[1], v[2], v[3]));
                }
            }
        }
    }
}

template <u32 K, u32 BOOK, u32 NT, bool SPLIT>
static __device__ __noinline__ void dtr_pre_k(
    const float* xpre, const u8* w, const float* svh, const trellis::o_t* other, const u8* bias_p,
    trellis::y_t* out, u32 m, u32 n, u32 k, u32 turned, u32 mode, u32 ks, dtr_pre_smem<NT>& sm) {
    if (turned != 0u) dtr_pre_body<K, BOOK, NT, true, SPLIT>(xpre, w, svh, other, bias_p, out, m, n, k, mode, ks, sm);
    else dtr_pre_body<K, BOOK, NT, false, SPLIT>(xpre, w, svh, other, bias_p, out, m, n, k, mode, ks, sm);
}

template <u32 BOOK, u32 NT, bool SPLIT>
static __device__ void dtr_pre_book(
    const float* xpre, const u8* w, const float* svh, const trellis::o_t* other, const u8* bias_p,
    trellis::y_t* out, u32 m, u32 n, u32 k, u32 bits, u32 turned, u32 mode, u32 ks,
    dtr_pre_smem<NT>& sm) {
    if (bits == 2u) dtr_pre_k<2u, BOOK, NT, SPLIT>(xpre, w, svh, other, bias_p, out, m, n, k, turned, mode, ks, sm);
    else if (bits == 3u) dtr_pre_k<3u, BOOK, NT, SPLIT>(xpre, w, svh, other, bias_p, out, m, n, k, turned, mode, ks, sm);
    else dtr_pre_k<4u, BOOK, NT, SPLIT>(xpre, w, svh, other, bias_p, out, m, n, k, turned, mode, ks, sm);
}

template <u32 NT, bool SPLIT>
static __device__ void dtr_pre_gen(
    const float* xpre, const u8* w, const float* svh, const trellis::o_t* other, const u8* bias_p,
    trellis::y_t* out, u32 m, u32 n, u32 k, u32 bits, u32 book, u32 turned, u32 mode, u32 ks,
    dtr_pre_smem<NT>& sm) {
    if (book == trellis::BOOK_PMCGX) dtr_pre_book<trellis::BOOK_PMCGX, NT, SPLIT>(xpre, w, svh, other, bias_p, out, m, n, k, bits, turned, mode, ks, sm);
    else if (book == trellis::BOOK_MUL1) dtr_pre_book<trellis::BOOK_MUL1, NT, SPLIT>(xpre, w, svh, other, bias_p, out, m, n, k, bits, turned, mode, ks, sm);
    else dtr_pre_book<trellis::BOOK_MCG, NT, SPLIT>(xpre, w, svh, other, bias_p, out, m, n, k, bits, turned, mode, ks, sm);
}

#define DTR_PRE_DEF(NAME, NT, SPLIT, ROT, MIN_BLK)                                              \
    extern "C" __global__ __launch_bounds__(256, MIN_BLK) void NAME(                            \
        const float* xpre, const u8* w, const float* svh, const trellis::o_t* other,            \
        const u8* bias_p, trellis::y_t* out, u32 m, u32 n, u32 k, u32 bits, u32 book,           \
        u32 turned, u32 mode, u32 ks) {                                                         \
        (void)bits; (void)book; (void)turned;                                                   \
        __shared__ dtr_pre_smem<NT> sm;                                                         \
        dtr_pre_body<4u, trellis::BOOK_MCG, NT, true, SPLIT, ROT>(                              \
            xpre, w, svh, other, bias_p, out, m, n, k, mode, ks, sm);                           \
    }

DTR_PRE_DEF(dtr_pre_k4_t8, 8u, false, false, DTR_T8_BLK)
DTR_PRE_DEF(dtr_pre_k4_t8s, 8u, true, false, DTR_T8_BLK)
DTR_PRE_DEF(dtr_pre_k4_t8r, 8u, false, true, DTR_T8_BLK)
DTR_PRE_DEF(dtr_pre_k4_t16, 16u, false, false, DTR_T16_BLK)
DTR_PRE_DEF(dtr_pre_k4_t16s, 16u, true, false, DTR_T16_BLK)
DTR_PRE_DEF(dtr_pre_k4_t16r, 16u, false, true, DTR_T16_BLK)

#if !defined(PRE_ONLY_DTR_K4)
#define DTR_PGEN_DEF(NAME, NT, SPLIT, MIN_BLK)                                                  \
    extern "C" __global__ __launch_bounds__(256, MIN_BLK) void NAME(                            \
        const float* xpre, const u8* w, const float* svh, const trellis::o_t* other,            \
        const u8* bias_p, trellis::y_t* out, u32 m, u32 n, u32 k, u32 bits, u32 book,           \
        u32 turned, u32 mode, u32 ks) {                                                         \
        __shared__ dtr_pre_smem<NT> sm;                                                         \
        dtr_pre_gen<NT, SPLIT>(xpre, w, svh, other, bias_p, out, m, n, k, bits, book, turned,   \
                               mode, ks, sm);                                                   \
    }

DTR_PGEN_DEF(dtr_pre_gen8, 8u, false, DTR_GEN8_BLK)
DTR_PGEN_DEF(dtr_pre_gen16, 16u, false, DTR_GEN16_BLK)
#endif

// Sums split-K partials with output rotation and fused epilogue.
extern "C" __global__ __launch_bounds__(256, DTR_RED_BLK) void dtr_reduce_epi(
    const float* part, const float* svh, const trellis::o_t* other, const u8* bias_p,
    trellis::y_t* out, u32 m, u32 n, u32 ks, u32 turned, u32 mode) {
    u32 ob = blockIdx.x, nblk = n >> 7u;
    if (ob >= nblk) return;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, r = (blockIdx.y << 3u) + j;
    bool rot_out = epi::rot_out(mode);
    if (!rot_out && r >= m) return;
    u32 base = (ob << 7u) + (lane << 2u), eb = epi::code(mode);
    float v[4] = {};
    if (r < m) {
        float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f}, bias[4] = {};
        if (turned != 0u) trellis::load4(svh + base, sc);
        if (epi::per_col(eb)) trellis::load_o4(other + base, bias);
        else if (!rot_out && eb == EPI_BIAS_ADD) matmul::load_b4(bias_p, base, epi::bias_bf16(mode), bias);
        const float* pb = part + u64(ob) * ks * m * 128u + u64(r) * 128u + (lane << 2u);
        for (u32 p = 0u; p < ks; p++) {
            float4 w = trellis::ld_cg_f4(pb + u64(p) * m * 128u);
            v[0] += w.x; v[1] += w.y; v[2] += w.z; v[3] += w.w;
        }
        if (turned != 0u) {
            trellis::wht128(v, trellis::INV_SQRT128);
            v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
        }
        u64 off = u64(r) * n + base;
        matmul::apply_epi4(other, off, bias, v, mode);
        if (!rot_out) {
            trellis::store_y4(out + off, make_float4(v[0], v[1], v[2], v[3]));
            return;
        }
        float suh_n[4];
        trellis::load4(reinterpret_cast<const float*>(bias_p) + base, suh_n);
        v[0] *= suh_n[0]; v[1] *= suh_n[1]; v[2] *= suh_n[2]; v[3] *= suh_n[3];
        trellis::wht128(v, trellis::INV_SQRT128);
    }
    __shared__ u32 sm_rot[DTR_TILE];
    dtr_store_frag(sm_rot, j, lane, r < m, v);
    prim::block_sync();
    constexpr u32 NV4 = DTR_TILE >> 2u;
    if (tid < NV4) {
        u32 rt = blockIdx.y >> 3u, ti = blockIdx.y & 7u;
        uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<u32*>(out) +
                                              (u64(rt) * nblk + ob) * DTR_STRIDE + ti * DTR_TILE);
        dst[tid] = reinterpret_cast<const uint4*>(sm_rot)[tid];
    }
}

#endif
