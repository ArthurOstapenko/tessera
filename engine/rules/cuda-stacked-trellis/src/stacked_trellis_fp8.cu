// Dense FP8 packing and K-loop with stacked addressing.
#include "dense_prefill.cu"
#if defined(TESSERA_CUDA) && TESSERA_TRELLIS_NATIVE_MX8
#ifndef STTR_FP8_THREADS
#define STTR_FP8_THREADS 256
#endif
#ifndef STTR_FP8_PREP_BLK
#define STTR_FP8_PREP_BLK 4
#endif
#ifndef STTR_FP8_MMA_BLK
#define STTR_FP8_MMA_BLK 2
#endif
extern "C" __global__ __launch_bounds__(STTR_FP8_THREADS, STTR_FP8_PREP_BLK)
void ds41_sttr_fp8_prep_v1(const trellis::x_t* x, const float* suh, u32* out,
                         u32 rows, u32 k, u32 xb, u32 xr) {
    TESSERA_PDL_WAIT();
    u32 kb = blockIdx.x % (k / 128u), b = blockIdx.x / (k / 128u);
    u32 rt = blockIdx.y, tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    __shared__ u32 tab[DTR_STRIDE];
    u32 col = kb * 128u + lane * 4u;
    float sc[4]; trellis::load4(suh + col, sc);
#pragma unroll
    for (u32 ti = 0u; ti < 8u; ti++) {
        u32 r = rt * 64u + ti * 8u + j;
        float v[4]; trellis::load_x4(x + u64(b) * xb + u64(r) * xr + col, v);
        v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
        trellis::wht128(v, trellis::INV_SQRT128);
        trellis::store_frag<true>(tab + ti * DTR_TILE, j, lane, true, v);
    }
    prim::block_sync();
    TESSERA_PDL_GO();
    u64 off = ((u64(b) * (rows / 64u) + rt) * (k / 128u) + kb) * DTR_STRIDE;
    auto dst = reinterpret_cast<uint4*>(out + off);
    auto src = reinterpret_cast<const uint4*>(tab);
    for (u32 i = tid; i < DTR_STRIDE / 4u; i += STTR_FP8_THREADS) dst[i] = src[i];
}

extern "C" __global__ __launch_bounds__(STTR_FP8_THREADS, STTR_FP8_MMA_BLK)
void ds41_sttr_fp8_mma_v1(const u32* prep, const u8* w, const float* svh, trellis::y_t* out,
                        u32 rows, u32 n, u32 k, u32 total_n, u32 block_rows,
                        u32 first_row, u32 ob_stride, u32 or_stride) {
    TESSERA_PDL_WAIT();
    constexpr u32 NT = 16u, K2 = 8u, BOOK = trellis::BOOK_MUL1_F16;
    using S = dtr_pre_smem<NT, trellis::blk_words_b<K2, BOOK>>;
    __shared__ S sm;
    u32 nblk = n / 128u, b = blockIdx.x / nblk, ob_in = blockIdx.x % nblk;
    u32 ob = ob_in, rb = blockIdx.y;
    matmul::swizzle(nblk, rows / 128u, ob_in, blockIdx.y, ob, rb, DTR_PRE_SWIZZLE);
    u32 r0 = rb * 128u, abs_ob = (b * block_rows + first_row) / 128u + ob;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    bool input_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    const u8* gb = trellis::tile_ptr_b<K2, BOOK>(w, k, total_n, 0u, 0u, abs_ob, input_side);
    u64 step = (input_side ? u64(total_n / 2u) : 64ull) * trellis::tile_bytes_b<K2, BOOK>;
    bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
    const u32* xp = prep + u64(b) * (rows / 64u) * (k / 128u) * DTR_STRIDE;
    trellis::word_map wm = trellis::book_map_b<K2, BOOK, true>(lane);
    float acc[NT][4];
    dtr_kloop<K2, BOOK, NT, S::BS, S::WW, S::HALF, S::BW>(
        gb, step, aligned, k / 128u, NT, tid, j, lane, wm, sm.k.wtiles, sm.k.btab, acc,
        [&](u32* dst, u32 c0, u32 half) {
            dtr_load_x<NT, S::HALF>(dst, xp, c0, half, k / 128u, rb, NT, tid);
        }, trellis::no_rescale<NT>);
    TESSERA_PDL_GO();
    u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;
    float sc[4]; trellis::load4(svh + abs_ob * 128u + lane * 4u, sc);
#pragma unroll
    for (u32 h = 0u; h < NT; h += S::EP_STEP) {
        prim::block_sync();
#pragma unroll
        for (u32 ti = 0u; ti < S::EP_STEP; ti++) {
            u32 lr = ti * 8u + rc;
            sm.ep[lr][col] = acc[h + ti][0]; sm.ep[lr][col + 8u] = acc[h + ti][2];
            sm.ep[lr + 1u][col] = acc[h + ti][1]; sm.ep[lr + 1u][col + 8u] = acc[h + ti][3];
        }
        prim::block_sync();
#pragma unroll 1
        for (u32 ti = 0u; ti < S::EP_STEP; ti++) {
            float v[4]; trellis::load4(&sm.ep[ti * 8u + j][lane * 4u], v);
            trellis::wht128(v, trellis::INV_SQRT128);
            v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
            u64 off = u64(b) * ob_stride + u64(r0 + (h + ti) * 8u + j) * or_stride + ob * 128u + lane * 4u;
            trellis::store_y4(out + off, make_float4(v[0], v[1], v[2], v[3]));
        }
    }
}
#endif
