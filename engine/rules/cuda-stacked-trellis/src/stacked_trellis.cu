// Stacked trellis matmul with split-K and strided I/O.
#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/trellis>

#if defined(TESSERA_CUDA)

using namespace tessera;

constexpr u32 STTR_THREADS = 256u;

#ifndef STTR_K2
#define STTR_K2 8u
#endif
#ifndef STTR_BOOK
#define STTR_BOOK 3u
#endif
#ifndef STTR_NT
#define STTR_NT 1u
#endif
#ifndef STTR_TURNED
#define STTR_TURNED 1
#endif
#ifndef STTR_SPLIT
#define STTR_SPLIT 0
#endif
#ifndef STTR_DB
#define STTR_DB 0
#endif
#ifndef STTR_EARLY_PDL
#define STTR_EARLY_PDL 0
#endif
#ifndef STTR_BLK
#if STTR_NT == 1u
#define STTR_BLK 3
#else
#define STTR_BLK 2
#endif
#endif

template <typename Out, u32 W>
union alignas(16) sttr_db_smem {
    struct {
        u32 btab[2048];
        u32 wtiles[2][W];
    } k;
    Out out;
};

template <typename S>
struct sttr_is_db {
    static constexpr bool value = false;
};
template <typename Out, u32 W>
struct sttr_is_db<sttr_db_smem<Out, W>> {
    static constexpr bool value = true;
};

template <u32 NT>
static __device__ __forceinline__ void sttr_stage_acc(
    const float acc[NT][4], u32 nr, u32 col, u32 c, float (*out)[128]) {
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 lr = (ti << 3u) + (c << 1u);
        if (lr < nr) { out[lr][col] = acc[ti][0]; out[lr][col + 8u] = acc[ti][2]; }
        if (lr + 1u < nr) { out[lr + 1u][col] = acc[ti][1]; out[lr + 1u][col + 8u] = acc[ti][3]; }
    }
    prim::block_sync();
}

template <u32 K2, u32 BOOK, u32 NT, bool TURNED, bool SPLIT, typename S>
static __device__ __forceinline__ void sttr_body(
    const trellis::x_t* x, const u8* w, const float* suh, const float* svh, trellis::y_t* out,
    u32 batches, u32 rows, u32 n, u32 k, u32 total_n, u32 block_rows, u32 first_row, u32 x_bs,
    u32 x_rs, u32 o_bs, u32 o_rs, u32 ks, float* part, u32* cnt, S& sm, u32& is_last) {
    u32 nblk = n >> 7u;
    u32 total_ob = batches * nblk;
    u32 g_ob = SPLIT ? (blockIdx.x % total_ob) : blockIdx.x;
    u32 p = SPLIT ? (blockIdx.x / total_ob) : 0u;
    u32 r0 = blockIdx.y * (8u * NT);
    if (g_ob >= total_ob || p >= ks || r0 >= rows) return;
    u32 batch = g_ob / nblk;
    u32 ob_loc = g_ob - batch * nblk;
    u32 ob_abs = ((batch * block_rows + first_row) >> 7u) + ob_loc;
    u32 nr = min(8u * NT, rows - r0);
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 blk_per = (k >> 7u) / ks;
    u32 ib0 = p * blk_per;
    u32 ek = 0u;
    const u8* mat = trellis::expert_mat_b(w, total_n, k, K2, BOOK, 0u, ek);
    bool input_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    constexpr u32 TB = trellis::tile_bytes_b<K2, BOOK>;
    constexpr u32 CHUNK = 4u / NT;
    u64 local = input_side ? (u64(ib0) * (total_n >> 1u) + u64(ob_abs) * 64u)
                           : (u64(ob_abs) * (k >> 1u) + u64(ib0) * 64u);
    const u8* gb = mat + local * TB;
    bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
    u64 sG = (input_side ? u64(total_n >> 1u) : 64ull) * u64(TB);
    trellis::word_map wm = trellis::book_map_b<K2, BOOK>(lane);
    const trellis::x_t* xb_base = x + u64(batch) * x_bs + u64(r0) * x_rs;
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    bool ran_direct = false;
    if constexpr (K2 == 8u && !sttr_is_db<S>::value && BOOK != trellis::BOOK_Q7X) {
        if (blk_per == 1u) {
            ran_direct = true;
#if STTR_EARLY_PDL
            TESSERA_PDL_WAIT();
#endif
            trellis::blk_direct_k4<BOOK, NT>(
                gb, j, lane, wm, sm.k.btab,
                [&]() {
                    if (j < nr) {
                        u32 col = (ib0 << 7u) + (lane << 2u);
                        float sc[4];
                        if constexpr (TURNED) trellis::load4(suh + col, sc);
                        for (u32 r = j; r < nr; r += 8u) {
                            trellis::stage_row<TURNED>(xb_base + u64(r) * x_rs + col, sc,
                                                   sm.k.btab + (r >> 3u) * 512u, r & 7u, lane);
                        }
                    }
                },
                acc);
        }
    }
    if (!ran_direct) {
        u32 nw[trellis::blk_regs_b<K2, BOOK>];
        if (blk_per > 0u) trellis::blk_load_b<K2, BOOK, true>(gb, tid, aligned, nw);
#if STTR_EARLY_PDL
        TESSERA_PDL_WAIT();
#endif
        u32 buf = 0u;
        for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
            u32 nb = min(CHUNK, blk_per - c0);
            if (c0 > 0u) prim::block_sync();
            u32 wpb = (nb <= 2u) ? (8u / nb) : 2u;
            u32 b = j / wpb, r_base = j - b * wpb;
            if (b < nb && r_base < nr) {
                u32 col = ((ib0 + c0 + b) << 7u) + (lane << 2u);
                float sc[4];
                if constexpr (TURNED) trellis::load4(suh + col, sc);
                for (u32 r = r_base; r < nr; r += wpb) {
                    trellis::stage_row<TURNED>(xb_base + u64(r) * x_rs + col, sc,
                                           sm.k.btab + ((r >> 3u) * nb + b) * 512u, r & 7u, lane);
                }
            }
            if constexpr (sttr_is_db<S>::value) {
                trellis::blk_stream_db_b<K2, BOOK, NT, trellis::blk_words_b<K2, BOOK>, true>(
                    gb, sG, c0, nb, blk_per, tid, j, aligned, wm, nw, sm.k.wtiles, buf,
                    sm.k.btab + (lane << 1u), nb * 512u, acc);
            } else {
                (void)buf;
                trellis::blk_stream_b<K2, BOOK, NT, true>(
                    gb, sG, c0, nb, blk_per, tid, j, aligned, wm, nw, sm.k.wtiles,
                    sm.k.btab + (lane << 1u), nb * 512u, acc);
            }
        }
    }
    trellis::scale_acc<BOOK, NT>(acc);
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u;
    trellis::y_t* ob_ptr = out + u64(batch) * o_bs;
    if constexpr (SPLIT) {
        float* pp = part + (u64(g_ob) * ks + p) * rows * 128u;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 r = r0 + (ti << 3u) + (c << 1u);
            if (r < rows) {
                pp[u64(r) * 128u + col] = acc[ti][0];
                pp[u64(r) * 128u + col + 8u] = acc[ti][2];
            }
            if (r + 1u < rows) {
                pp[u64(r + 1u) * 128u + col] = acc[ti][1];
                pp[u64(r + 1u) * 128u + col + 8u] = acc[ti][3];
            }
        }
        prim::block_sync();
        u32 cidx = blockIdx.y * total_ob + g_ob;
        if (tid == 0u) {
            u32 done = prim::fetch_add_gpu(cnt + cidx, 1u) + 1u;
            is_last = (done == ks) ? 1u : 0u;
            if (is_last) prim::store_relaxed_gpu(cnt + cidx, 0u);
        }
        prim::block_sync();
        if (!is_last) return;
        TESSERA_PDL_GO();
        u32 base_loc = (ob_loc << 7u) + (lane << 2u);
        u32 base_abs = (ob_abs << 7u) + (lane << 2u);
        float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if constexpr (TURNED) trellis::load4(svh + base_abs, sc);
        u64 ob_base = u64(g_ob) * ks * rows * 128u + (lane << 2u);
        u64 p_stride = u64(rows) * 128u;
        for (u32 dr = j; dr < nr; dr += 8u) {
            u32 r = r0 + dr;
            const float* pb = part + ob_base + u64(r) * 128u;
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (u32 sp = 0u; sp < ks; sp++) {
                float4 wv = trellis::ld_cg_f4(pb + u64(sp) * p_stride);
                v[0] += wv.x; v[1] += wv.y; v[2] += wv.z; v[3] += wv.w;
            }
            if constexpr (TURNED) {
                trellis::wht128(v, trellis::INV_SQRT128);
                for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
            }
            trellis::store_y4(ob_ptr + u64(r) * o_rs + base_loc,
                              make_float4(v[0], v[1], v[2], v[3]));
        }
    } else if constexpr (!TURNED) {
        TESSERA_PDL_GO();
        trellis::store_tile<NT>(ob_ptr, r0, rows, o_rs, ob_loc << 7u, col, c << 1u, acc);
    } else {
        TESSERA_PDL_GO();
        sttr_stage_acc<NT>(acc, nr, col, c, sm.out);
        u32 base_loc = (ob_loc << 7u) + (lane << 2u);
        u32 base_abs = (ob_abs << 7u) + (lane << 2u);
        float sc[4];
        trellis::load4(svh + base_abs, sc);
        for (u32 r = j; r < nr; r += 8u) {
            float v[4];
            trellis::load4(&sm.out[r][lane << 2u], v);
            trellis::wht128(v, trellis::INV_SQRT128);
            for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
            trellis::store_y4(ob_ptr + u64(r0 + r) * o_rs + base_loc,
                              make_float4(v[0], v[1], v[2], v[3]));
        }
    }
}

#if STTR_DB != 0
using sttr_smem = sttr_db_smem<float[8u * STTR_NT][128], trellis::blk_words_b<STTR_K2, STTR_BOOK>>;
#else
using sttr_smem = trellis::stage_smem<float[8u * STTR_NT][128], trellis::blk_words_b<STTR_K2, STTR_BOOK>>;
#endif

#if STTR_NT == 1u
#if STTR_SPLIT != 0
#define STTR_ENTRY ds41_sttr_t1s
#else
#define STTR_ENTRY ds41_sttr_t1
#endif
#elif STTR_NT == 2u
#if STTR_SPLIT != 0
#define STTR_ENTRY ds41_sttr_t2s
#else
#define STTR_ENTRY ds41_sttr_t2
#endif
#else
#if STTR_SPLIT != 0
#define STTR_ENTRY ds41_sttr_t4s
#else
#define STTR_ENTRY ds41_sttr_t4
#endif
#endif

extern "C" __global__ __launch_bounds__(STTR_THREADS, STTR_BLK) void STTR_ENTRY(
    const trellis::x_t* x, const u8* w, const float* suh, const float* svh, trellis::y_t* out,
    u32 batches, u32 rows, u32 n, u32 k, u32 total_n, u32 block_rows, u32 first_row, u32 x_bs,
    u32 x_rs, u32 o_bs, u32 o_rs, u32 ks, float* part, u32* cnt) {
#if !STTR_EARLY_PDL
    TESSERA_PDL_WAIT();
#endif
    __shared__ sttr_smem sm;
    __shared__ u32 is_last;
    sttr_body<STTR_K2, STTR_BOOK, STTR_NT, STTR_TURNED != 0, STTR_SPLIT != 0>(
        x, w, suh, svh, out, batches, rows, n, k, total_n, block_rows, first_row, x_bs, x_rs, o_bs,
        o_rs, ks, part, cnt, sm, is_last);
}

#endif
