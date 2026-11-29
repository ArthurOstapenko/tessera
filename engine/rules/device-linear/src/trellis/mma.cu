#include <tessera/1/core>
#include <tessera/1/trellis>

using namespace tessera;

#ifndef DTR_T1_BLK
#define DTR_T1_BLK 4
#endif
#ifndef DTR_T2_BLK
#define DTR_T2_BLK 2
#endif
#ifndef DTR_T4_BLK
#define DTR_T4_BLK 2
#endif
#ifndef DTR_GEN_BLK
#define DTR_GEN_BLK 2
#endif
#ifndef DTR_RED_BLK
#define DTR_RED_BLK 4
#endif
#ifndef PTR_CHUNK
#define PTR_CHUNK 4u
#endif
#ifndef PTR_K3_MIN_BLOCKS
#define PTR_K3_MIN_BLOCKS 4
#endif
#ifndef PTR_GEN_MIN_BLOCKS
#define PTR_GEN_MIN_BLOCKS 2
#endif

#if defined(TESSERA_CUDA)

// Rotates one 128-vector and stores a B fragment.
template <bool TURNED>
static __device__ __forceinline__ void stage_row(const trellis::x_t* xp, const float (&sc)[4], u32* tab,
                                                 u32 row, u32 lane) {
    float v[4];
    trellis::load_x4(xp, v);
    if constexpr (TURNED) {
        v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
        trellis::wht128(v, trellis::INV_SQRT128);
    }
    trellis::store_bfrag(tab, row, lane, v);
}

template <template <u32, u32> class Run, u32 BOOK, class... A>
static __device__ void trellis_by_bits(u32 bits, A&&... a) {
    if (bits == 2u) Run<2u, BOOK>::run(static_cast<A&&>(a)...);
    else if (bits == 3u) Run<3u, BOOK>::run(static_cast<A&&>(a)...);
    else Run<4u, BOOK>::run(static_cast<A&&>(a)...);
}

// Calls Run<K, BOOK>::run for bits and codebook.
template <template <u32, u32> class Run, class... A>
static __device__ void trellis_dispatch(u32 bits, u32 book, A&&... a) {
    if (book == trellis::BOOK_PMCGX) {
        trellis_by_bits<Run, trellis::BOOK_PMCGX>(bits, static_cast<A&&>(a)...);
    } else if (book == trellis::BOOK_MUL1) {
        trellis_by_bits<Run, trellis::BOOK_MUL1>(bits, static_cast<A&&>(a)...);
    } else {
        trellis_by_bits<Run, trellis::BOOK_MCG>(bits, static_cast<A&&>(a)...);
    }
}

using dtr_smem = trellis::stage_smem<float[32][128]>;
using ptr_smem = trellis::stage_smem<float[128]>;

static __device__ __forceinline__ void dtr_reduce_rows(
    const float* part, const float* svh, trellis::y_t* out, u32 ob, u32 r0, u32 nr, u32 m, u32 n,
    u32 ks, bool turned, u32 j, u32 lane) {
    u32 base = (ob << 7u) + (lane << 2u);
    float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (turned) trellis::load4(svh + base, sc);
    u64 ob_base = u64(ob) * ks * m * 128u + (lane << 2u);
    u64 p_stride = u64(m) * 128u;
    for (u32 dr = j; dr < nr; dr += 8u) {
        u32 r = r0 + dr;
        const float* pb = part + ob_base + u64(r) * 128u;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (u32 p = 0u; p < ks; p++) {
            float4 w = trellis::ld_cg_f4(pb + u64(p) * p_stride);
            v[0] += w.x; v[1] += w.y; v[2] += w.z; v[3] += w.w;
        }
        if (turned) {
            trellis::wht128(v, trellis::INV_SQRT128);
            v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
        }
        trellis::store_y4(out + u64(r) * n + base, make_float4(v[0], v[1], v[2], v[3]));
    }
}

template <bool TURNED>
static __device__ __forceinline__ void dtr_finish_split(
    const float* part, const float* svh, trellis::y_t* out, u32* cnt, u32& is_last,
    u32 ob, u32 nblk, u32 r0, u32 nr, u32 m, u32 n, u32 ks, u32 tid, u32 j, u32 lane) {
    __threadfence();
    prim::block_sync();
    u32 cidx = blockIdx.y * nblk + ob;
    if (tid == 0u) {
        u32 done = prim::fetch_add_gpu(cnt + cidx, 1u) + 1u;
        is_last = (done == ks) ? 1u : 0u;
        if (is_last) prim::store_relaxed_gpu(cnt + cidx, 0u);
    }
    prim::block_sync();
    if (!is_last) return;
    dtr_reduce_rows(part, svh, out, ob, r0, nr, m, n, ks, TURNED, j, lane);
}

template <u32 K, u32 BOOK, u32 NT, bool TURNED, bool SPLIT>
static __device__ __forceinline__ void dtr_body(const trellis::x_t* x, const u8* w, const float* suh,
                                                const float* svh, trellis::y_t* out, float* part,
                                                u32* cnt, u32 m, u32 n, u32 k, u32 ks,
                                                dtr_smem& sm, u32& is_last) {
    constexpr u32 TB = 32u * K;
    constexpr u32 CHUNK = 4u / NT;
    u32 nblk = n >> 7u;
    u32 ob = blockIdx.x % nblk;
    u32 p = blockIdx.x / nblk;
    u32 r0 = blockIdx.y * (8u * NT);
    if (ob >= nblk || p >= ks || r0 >= m) return;
    u32 nr = min(8u * NT, m - r0);
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 j = tid >> 5u;
    u32 blk_per = (k >> 7u) / ks;
    u32 ib0 = p * blk_per;
    bool aligned = (reinterpret_cast<u64>(w + trellis::HEAD) & 15ull) == 0ull;
    bool input_side = (*reinterpret_cast<const u32*>(w + 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB);
    const u8* gb = trellis::tile_ptr<K>(w, k, n, 0u, ib0 << 3u, ob, input_side);
    u32 nw[8];
    trellis::blk_load<K, true>(gb, tid, aligned, nw);
    trellis::word_map wm = trellis::map_word<K>(lane);
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
        u32 nb = min(CHUNK, blk_per - c0);
        if (c0 > 0u) prim::block_sync();
        u32 wpb = (nb <= 2u) ? (8u / nb) : 2u, b = j / wpb, r_base = j - b * wpb;
        if (b < nb && r_base < nr) {
            u32 col = ((ib0 + c0 + b) << 7u) + (lane << 2u);
            float sc[4];
            if constexpr (TURNED) trellis::load4(suh + col, sc);
            for (u32 r = r_base; r < nr; r += wpb) {
                stage_row<TURNED>(x + u64(r0 + r) * k + col, sc,
                                  sm.k.btab + ((r >> 3u) * nb + b) * 512u, r & 7u, lane);
            }
        }
        trellis::blk_stream<K, BOOK, NT, true>(gb, sG, c0, nb, blk_per, tid, j, lane, aligned, wm, nw,
                                               sm.k.wtiles, sm.k.btab + (lane << 1u), nb * 512u, acc);
    }
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u;
    if constexpr (SPLIT) {
        float* pp = part + (u64(ob) * ks + p) * m * 128u;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 r = r0 + (ti << 3u) + (c << 1u);
            if (r < m) {
                pp[u64(r) * 128u + col] = acc[ti][0];
                pp[u64(r) * 128u + col + 8u] = acc[ti][2];
            }
            if (r + 1u < m) {
                pp[u64(r + 1u) * 128u + col] = acc[ti][1];
                pp[u64(r + 1u) * 128u + col + 8u] = acc[ti][3];
            }
        }
        dtr_finish_split<TURNED>(part, svh, out, cnt, is_last, ob, nblk, r0, nr, m, n, ks, tid, j, lane);
    } else if constexpr (!TURNED) {
        trellis::store_tile<NT>(out, r0, m, n, ob << 7u, col, c << 1u, acc);
    } else {
        prim::block_sync();
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 lr = (ti << 3u) + (c << 1u);
            if (lr < nr) { sm.out[lr][col] = acc[ti][0]; sm.out[lr][col + 8u] = acc[ti][2]; }
            if (lr + 1u < nr) { sm.out[lr + 1u][col] = acc[ti][1]; sm.out[lr + 1u][col + 8u] = acc[ti][3]; }
        }
        prim::block_sync();
        u32 base = (ob << 7u) + (lane << 2u);
        float sc[4];
        trellis::load4(svh + base, sc);
        for (u32 r = j; r < nr; r += 8u) {
            float v[4];
            trellis::load4(&sm.out[r][lane << 2u], v);
            trellis::wht128(v, trellis::INV_SQRT128);
            trellis::store_y4(out + u64(r0 + r) * n + base,
                              make_float4(v[0] * sc[0], v[1] * sc[1], v[2] * sc[2], v[3] * sc[3]));
        }
    }
}

template <u32 NT>
struct dtr_run {
    template <u32 K, u32 BOOK>
    struct at {
        static __device__ __noinline__ void run(const trellis::x_t* x, const u8* w, const float* suh,
                                                const float* svh, trellis::y_t* out, float* part,
                                                u32* cnt, u32 m, u32 n, u32 k, u32 ks, u32 turned,
                                                dtr_smem& sm, u32& is_last) {
            if (ks > 1u) {
                if (turned != 0u) dtr_body<K, BOOK, NT, true, true>(x, w, suh, svh, out, part, cnt, m, n, k, ks, sm, is_last);
                else dtr_body<K, BOOK, NT, false, true>(x, w, suh, svh, out, part, cnt, m, n, k, ks, sm, is_last);
            } else {
                if (turned != 0u) dtr_body<K, BOOK, NT, true, false>(x, w, suh, svh, out, part, cnt, m, n, k, 1u, sm, is_last);
                else dtr_body<K, BOOK, NT, false, false>(x, w, suh, svh, out, part, cnt, m, n, k, 1u, sm, is_last);
            }
        }
    };
};

#define DTR_DEF(NAME, K, BOOK, NT, TURNED, SPLIT, MIN_BLK)                                    \
    extern "C" __global__ __launch_bounds__(256, MIN_BLK) void NAME(                          \
        const trellis::x_t* x, const u8* w, const float* suh, const float* svh,               \
        trellis::y_t* out, u32 m, u32 n, u32 k, u32 ks, u32 bits, u32 book, u32 turned,       \
        float* part, u32* cnt) {                                                              \
        (void)bits;                                                                           \
        (void)book;                                                                           \
        (void)turned;                                                                         \
        __shared__ dtr_smem sm;                                                               \
        __shared__ u32 is_last;                                                               \
        dtr_body<K, BOOK, NT, TURNED, SPLIT>(x, w, suh, svh, out, part, cnt, m, n, k, ks, sm, \
                                             is_last);                                        \
    }

DTR_DEF(dtr_k4_t1s, 4u, trellis::BOOK_MCG, 1u, true, true, DTR_T1_BLK)
DTR_DEF(dtr_k4_t1, 4u, trellis::BOOK_MCG, 1u, true, false, DTR_T1_BLK)
DTR_DEF(dtr_k4_p1s, 4u, trellis::BOOK_MCG, 1u, false, true, DTR_T1_BLK)
DTR_DEF(dtr_k4_p1, 4u, trellis::BOOK_MCG, 1u, false, false, DTR_T1_BLK)
DTR_DEF(dtr_k4_t2s, 4u, trellis::BOOK_MCG, 2u, true, true, DTR_T2_BLK)
DTR_DEF(dtr_k4_t2, 4u, trellis::BOOK_MCG, 2u, true, false, DTR_T2_BLK)
DTR_DEF(dtr_k4_t4s, 4u, trellis::BOOK_MCG, 4u, true, true, DTR_T4_BLK)
DTR_DEF(dtr_k4_t4, 4u, trellis::BOOK_MCG, 4u, true, false, DTR_T4_BLK)

#define DTR_GEN_DEF(NAME, NT)                                                                 \
    extern "C" __global__ __launch_bounds__(256, DTR_GEN_BLK) void NAME(                      \
        const trellis::x_t* x, const u8* w, const float* suh, const float* svh,               \
        trellis::y_t* out, u32 m, u32 n, u32 k, u32 ks, u32 bits, u32 book, u32 turned,       \
        float* part, u32* cnt) {                                                              \
        __shared__ dtr_smem sm;                                                               \
        __shared__ u32 is_last;                                                               \
        trellis_dispatch<dtr_run<NT>::at>(bits, book, x, w, suh, svh, out, part, cnt, m, n,   \
                                          k, ks, turned, sm, is_last);                        \
    }

// Generic dense trellis matmul, 8, 16 or 32 rows.
DTR_GEN_DEF(dtr_gen1, 1u)
DTR_GEN_DEF(dtr_gen2, 2u)
DTR_GEN_DEF(dtr_gen4, 4u)

// Sums split-K partials in order and applies output rotation.
extern "C" __global__ __launch_bounds__(256, DTR_RED_BLK) void dtr_reduce(
    const float* part, const float* svh, trellis::y_t* out, u32 m, u32 n, u32 ks, u32 turned) {
    u32 ob = blockIdx.x;
    if (ob >= (n >> 7u)) return;
    dtr_reduce_rows(part, svh, out, ob, 0u, m, m, n, ks, turned != 0u, threadIdx.x >> 5u,
                    threadIdx.x & 31u);
}

template <u32 K, u32 BOOK, bool TURNED>
static __device__ __forceinline__ void ptr_body(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,
    u32 first, u32 post, ptr_smem& sm) {
    constexpr u32 TB = 32u * K;
    constexpr u32 CHUNK = PTR_CHUNK;
    u32 ob = blockIdx.x;
    u32 r = blockIdx.y;
    if (ob >= (n >> 7u) || r >= rows) return;
    u32 tid = threadIdx.x;
    u32 raw = ids[r];
    if (raw < first || raw - first >= count) {
        if (tid < 128u) trellis::store_y(out, u64(r) * n + (ob << 7u) + tid, 0.0f);
        return;
    }
    u32 e = raw - first;
    if (tid == 0u && ob == 0u) trellis::note_hit(w, e);
    u32 lane = tid & 31u;
    u32 j = tid >> 5u;
    u32 blk_per = k >> 7u;
    bool aligned = (reinterpret_cast<u64>(w + trellis::HEAD) & 15ull) == 0ull;
    bool input_side =
        (*reinterpret_cast<const u32*>(w + 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB);
    const u8* gb = trellis::tile_ptr<K>(w, k, n, e, 0u, ob, input_side);
    u32 nw[8];
    trellis::blk_load<K, true>(gb, tid, aligned, nw);
    trellis::word_map wm = trellis::map_word<K>(lane);
    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    const trellis::x_t* xr = x + u64(r / repeat) * k;
    const float* sur = TURNED ? (su + u64(raw) * k) : nullptr;
    for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
        u32 nb = min(CHUNK, blk_per - c0);
        if (c0 > 0u) prim::block_sync();
        if (j < nb) {
            u32 col = ((c0 + j) << 7u) + (lane << 2u);
            float sc[4];
            if constexpr (TURNED) trellis::load4(sur + col, sc);
            stage_row<TURNED>(xr + col, sc, sm.k.btab + j * 512u, 0u, lane);
        }
        trellis::blk_stream<K, BOOK, 1u, true>(gb, sG, c0, nb, blk_per, tid, j, lane, aligned, wm, nw,
                                               sm.k.wtiles, sm.k.btab + (lane << 1u), nb * 512u, acc);
    }
    trellis::picked_epilogue<TURNED>(
        sm.out, acc[0][0], acc[0][2], sv, n, post, raw, ob, r, j, lane,
        [&](u64 off, float ex[4]) { trellis::load_o4(extra + off, ex); },
        [&](u64 at, float val) { trellis::store_y(out, at, val); },
        [&](u64 at, float4 val) { trellis::store_y4(out + at, val); });
}

template <u32 K, u32 BOOK>
struct ptr_run {
    static __device__ __noinline__ void run(
        const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
        const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count,
        u32 repeat, u32 first, u32 turned, u32 post, ptr_smem& sm) {
        if (turned != 0u) {
            ptr_body<K, BOOK, true>(x, w, ids, su, sv, extra, out, rows, n, k, count, repeat,
                                    first, post, sm);
        } else {
            ptr_body<K, BOOK, false>(x, w, ids, su, sv, extra, out, rows, n, k, count, repeat,
                                     first, 0u, sm);
        }
    }
};

// Fast specialized PMCGX K3 rotated picked expert matmul.
extern "C" __global__ __launch_bounds__(256, PTR_K3_MIN_BLOCKS) void ptr_k3_pmcgx_t(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,
    u32 first, u32 bits, u32 book, u32 turned, u32 post) {
    (void)bits;
    (void)book;
    (void)turned;
    __shared__ ptr_smem sm;
    ptr_body<3u, trellis::BOOK_PMCGX, true>(x, w, ids, su, sv, extra, out, rows, n, k, count,
                                            repeat, first, post, sm);
}

// Generic picked trellis expert matmul (K2/K3/K4, MCG/MUL1/PMCGX).
extern "C" __global__ __launch_bounds__(256, PTR_GEN_MIN_BLOCKS) void ptr_gen(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,
    u32 first, u32 bits, u32 book, u32 turned, u32 post) {
    __shared__ ptr_smem sm;
    trellis_dispatch<ptr_run>(bits, book, x, w, ids, su, sv, extra, out, rows, n, k, count,
                              repeat, first, turned, post, sm);
}

#endif
