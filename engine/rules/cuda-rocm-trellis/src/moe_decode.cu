#include <tessera/1/core>
#include <tessera/1/trellis>

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {
constexpr u32 DEC_GROUPED = 1u << 0u;
constexpr u32 DEC_X_BF16 = 1u << 1u;
constexpr u32 DEC_HAS_SIGNS_IN = 1u << 2u;
constexpr u32 DEC_SIGNS_IN_BF16 = 1u << 3u;
constexpr u32 DEC_X_ROUND_BF16 = 1u << 4u;
constexpr u32 DEC_UP_SOFTCAP = 1u << 5u;
constexpr u32 DEC_UP_Y_BF16 = 1u << 6u;

constexpr u32 DEC_GATE_SOFTCAP = 1u << 1u;
constexpr u32 DEC_INNER_BF16 = 1u << 2u;
constexpr u32 DEC_HAS_SIGNS_OUT = 1u << 3u;
constexpr u32 DEC_SIGNS_OUT_BF16 = 1u << 4u;
constexpr u32 DEC_DOWN_Y_BF16 = 1u << 5u;
constexpr u32 DEC_W_BF16 = 1u << 6u;
constexpr u32 DEC_ZERO_PHASE = 1u << 24u;
}  // namespace

#ifndef DEC_THREADS
#define DEC_THREADS 256
#endif
#ifndef DEC_K3_BLK
#define DEC_K3_BLK 4
#endif
#ifndef DEC_PMCGX_BLK
#define DEC_PMCGX_BLK 2
#endif
#ifndef DEC_GEN_BLK
#define DEC_GEN_BLK 2
#endif

using dec_smem = trellis::stage_smem<float[8][128]>;

static __device__ __forceinline__ void dec_load4(const void* p, u64 off, bool bf16, float v[4]) {
    if (bf16) trellis::load_e4(reinterpret_cast<const u16*>(p) + off, v);
    else trellis::load_e4(reinterpret_cast<const float*>(p) + off, v);
}

template <u32 BOOK>
static __device__ __forceinline__ void dec_scale_acc(float acc[1][4]) {
    if constexpr (BOOK == trellis::BOOK_PMUL1X_F16) {
        constexpr float s = trellis::book_scale<BOOK>();
        acc[0][0] *= s;
        acc[0][1] *= s;
        acc[0][2] *= s;
        acc[0][3] *= s;
    }
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ trellis::word_map dec_map(u32 lane) {
    if constexpr (BOOK == trellis::BOOK_PMCGX || BOOK == trellis::BOOK_PMUL1X_F16) {
        return trellis::map_word_pair<K2>(lane);
    } else {
        return trellis::map_word<K2 / 2u>(lane);
    }
}

static __device__ __forceinline__ const u8* dec_mat(
    const u8* w, u32 n, u32 k, u32 k2, u32 e, u32& ek) {
    if (k2 == 0u) {
        const u8* row = w + trellis::MIX_TABLE + u64(e) * trellis::MIX_ROW;
        ek = 2u * (*reinterpret_cast<const u32*>(row + 8u));
        return w + *reinterpret_cast<const u64*>(row);
    }
    ek = k2;
    if (trellis::word(w, 8u) & trellis::PAGED) {
        return w + *reinterpret_cast<const u64*>(w + trellis::TABLE + u64(e) * 8u);
    }
    return w + trellis::HEAD + u64(e) * u64(k >> 4u) * u64(n >> 4u) * u64(16u * k2);
}

struct dec_slot {
    u32 b, raw, row0, nr, ek;
    const u8* mat;
};

static __device__ __forceinline__ bool dec_resolve_slot(
    const u8* w, const u32* meta, u32 slot, bool mark_hit, u32 total_rows, u32 n, u32 k, u32 count,
    u32 first, u32 k2, bool grouped, u32 sm_rids[8], dec_slot& ds) {
    u32 tid = threadIdx.x;
    if (grouped) {
        if (slot >= meta[0]) return false;
        u32 max_t = min(total_rows, (total_rows >> 3u) + count + 1u);
        const u32* td = meta + 1u + 3u * slot;
        u32 b = td[0];
        if (b >= count) return false;
        u32 off = td[1];
        u32 nr = td[2];
        const u32* rids = meta + 1u + 3u * max_t + off;
        if (tid < nr) sm_rids[tid] = rids[tid];
        prim::block_sync();
        ds.b = b;
        ds.raw = first + b;
        ds.row0 = off;
        ds.nr = nr;
        if (k2 != 0u && mark_hit && tid == 0u && (slot == 0u || td[-3] != b)) {
            trellis::note_hit(w, b);
        }
    } else {
        if (slot >= total_rows) return false;
        u32 raw = meta[slot];
        if (raw < first || raw - first >= count) return false;
        u32 b = raw - first;
        ds.b = b;
        ds.raw = raw;
        ds.row0 = slot;
        ds.nr = 1u;
        if (k2 != 0u && mark_hit && tid == 0u) trellis::note_hit(w, b);
    }
    ds.mat = dec_mat(w, n, k, k2, ds.b, ds.ek);
    return true;
}

static __device__ __forceinline__ void dec_stage_acc(
    const float acc[1][4], u32 nr, u32 j, u32 lane, float out[8][128]) {
    u32 col = (j << 4u) + (lane >> 2u);
    u32 r2 = (lane & 3u) << 1u;
    prim::block_sync();
    if (r2 < nr) {
        out[r2][col] = acc[0][0];
        out[r2][col + 8u] = acc[0][2];
    }
    if (r2 + 1u < nr) {
        out[r2 + 1u][col] = acc[0][1];
        out[r2 + 1u][col + 8u] = acc[0][3];
    }
    prim::block_sync();
}

template <template <u32, u32> class Run, u32 BOOK, class... A>
static __device__ void dec_by_bits(u32 k2, A&&... a) {
    switch (k2) {
        case 4u: Run<4u, BOOK>::run(static_cast<A&&>(a)...); break;
        case 6u: Run<6u, BOOK>::run(static_cast<A&&>(a)...); break;
        default: Run<8u, BOOK>::run(static_cast<A&&>(a)...); break;
    }
}

template <template <u32, u32> class Run, u32 BOOK, class... A>
static __device__ void dec_k2_by_bits(u32 k2, A&&... a) {
    switch (k2) {
        case 3u: Run<3u, BOOK>::run(static_cast<A&&>(a)...); break;
        case 4u: Run<4u, BOOK>::run(static_cast<A&&>(a)...); break;
        case 5u: Run<5u, BOOK>::run(static_cast<A&&>(a)...); break;
        case 6u: Run<6u, BOOK>::run(static_cast<A&&>(a)...); break;
        default: Run<8u, BOOK>::run(static_cast<A&&>(a)...); break;
    }
}

template <template <u32, u32> class Run, class... A>
static __device__ void dec_dispatch(u32 k2, u32 book, A&&... a) {
    switch (book) {
        case trellis::BOOK_PMCGX: dec_by_bits<Run, trellis::BOOK_PMCGX>(k2, static_cast<A&&>(a)...); break;
        case trellis::BOOK_MUL1: dec_by_bits<Run, trellis::BOOK_MUL1>(k2, static_cast<A&&>(a)...); break;
        case trellis::BOOK_MCG: dec_by_bits<Run, trellis::BOOK_MCG>(k2, static_cast<A&&>(a)...); break;
        default: break;
    }
}

template <template <u32, u32> class Run, class... A>
static __device__ void dec_k2_dispatch(u32 k2, u32 book, A&&... a) {
    switch (book) {
        case trellis::BOOK_PMUL1X_F16: dec_k2_by_bits<Run, trellis::BOOK_PMUL1X_F16>(k2, static_cast<A&&>(a)...); break;
        case trellis::BOOK_PMCGX: dec_k2_by_bits<Run, trellis::BOOK_PMCGX>(k2, static_cast<A&&>(a)...); break;
        case trellis::BOOK_MUL1: dec_by_bits<Run, trellis::BOOK_MUL1>(k2, static_cast<A&&>(a)...); break;
        case trellis::BOOK_MCG: dec_by_bits<Run, trellis::BOOK_MCG>(k2, static_cast<A&&>(a)...); break;
        default: break;
    }
}

#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 1

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_fc1_body(
    const void* x, const void* signs_in, const u8* w, const u8* mat, const float* su,
    const float* sv, float* mid, u32 total_rows, u32 hidden, u32 ffn, u32 repeat, u32 flags,
    float up_cap, u32 c, u32 mat_id, u32 slot, u32 raw, u32 row0, u32 nr, const u32 sm_rids[8],
    dec_smem& sm) {
    constexpr u32 TB = 16u * K2;
    constexpr u32 CHUNK = 4u;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    bool grouped = (flags & DEC_GROUPED) != 0u;
    bool x_bf16 = (flags & DEC_X_BF16) != 0u;
    bool has_sg = (flags & DEC_HAS_SIGNS_IN) != 0u;
    bool sg_bf16 = (flags & DEC_SIGNS_IN_BF16) != 0u;
    bool x_rnd = (flags & DEC_X_ROUND_BF16) != 0u;

    u32 blk_per = hidden >> 7u;
    bool input_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = input_side ? (u64(c) * 64u) : (u64(c) * (hidden >> 1u));
    u64 sG = (input_side ? u64(ffn >> 1u) : 64ull) * u64(TB);
    const u8* gb = mat + local * TB;
    bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
    u32 nw[8];
    trellis::blk_load_k2<K2, true>(gb, tid, aligned, nw);
    trellis::word_map wm = dec_map<K2, BOOK>(lane);

    float acc[1][4] = {};
    const float* sur = su + u64(raw) * hidden;
    for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
        u32 nb = min(CHUNK, blk_per - c0);
        if (c0 > 0u) prim::block_sync();
        u32 wpb = (nb <= 2u) ? (8u / nb) : 2u;
        u32 sub = j / wpb, r_base = j - sub * wpb;
        if (sub < nb && r_base < nr) {
            u32 col = ((c0 + sub) << 7u) + (lane << 2u);
            float su4[4], sg4[4];
            trellis::load4(sur + col, su4);
            if (has_sg) dec_load4(signs_in, col, sg_bf16, sg4);
            for (u32 r = r_base; r < nr; r += wpb) {
                u32 rid = grouped ? sm_rids[r] : slot;
                u32 xr = rid / repeat;
                float v[4];
                dec_load4(x, u64(xr) * hidden + col, x_bf16, v);
                if (has_sg) {
#pragma unroll
                    for (u32 i = 0u; i < 4u; i++) {
                        v[i] *= sg4[i];
                        if (x_rnd) v[i] = prim::round_bf16(v[i]);
                    }
                }
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) v[i] *= su4[i];
                trellis::wht128(v, trellis::INV_SQRT128);
                trellis::store_bfrag(sm.k.btab + sub * 512u, r, lane, v);
            }
        }
        trellis::blk_stream_k2<K2, BOOK, 1u, true>(
            gb, sG, c0, nb, blk_per, tid, j, aligned, wm, nw,
            sm.k.wtiles, sm.k.btab + (lane << 1u), nb * 512u, acc);
    }
    dec_scale_acc<BOOK>(acc);
    dec_stage_acc(acc, nr, j, lane, sm.out);
    if (j < nr) {
        float v[4], sc[4];
        u32 base = (c << 7u) + (lane << 2u);
        trellis::load4(&sm.out[j][lane << 2u], v);
        trellis::wht128(v, trellis::INV_SQRT128);
        trellis::load4(sv + u64(raw) * ffn + base, sc);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
        if (mat_id != 0u) {
            if ((flags & DEC_UP_SOFTCAP) != 0u) {
                float inv = 1.0f / up_cap;
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) v[i] = up_cap * tanhf(v[i] * inv);
            }
            if ((flags & DEC_UP_Y_BF16) != 0u) {
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) v[i] = prim::round_bf16(v[i]);
            }
        }
        u64 mrow = (u64(c) * 2u + mat_id) * total_rows + row0 + j;
        *reinterpret_cast<float4*>(mid + mrow * 128u + (lane << 2u)) =
            make_float4(v[0], v[1], v[2], v[3]);
    }
}

template <u32 K2, u32 BOOK>
struct dec_fc1_run {
    static __device__ __noinline__ void run(
        const void* x, const void* signs_in, const u8* w, const u8* mat, const float* su,
        const float* sv, float* mid, u32 total_rows, u32 hidden, u32 ffn, u32 repeat, u32 flags,
        float up_cap, u32 c, u32 mat_id, u32 slot, u32 raw, u32 row0, u32 nr, const u32 sm_rids[8],
        dec_smem& sm) {
        dec_fc1_body<K2, BOOK>(x, signs_in, w, mat, su, sv, mid, total_rows, hidden, ffn, repeat,
                               flags, up_cap, c, mat_id, slot, raw, row0, nr, sm_rids, sm);
    }
};

#define DEC_FC1_ARGS                                                                             \
    const void* x, const u32* meta, const u8* gate_w, const float* gate_su, const float* gate_sv,\
    const u8* up_w, const float* up_su, const float* up_sv, const void* signs_in, float* mid,    \
    u32 total_rows, u32 hidden, u32 ffn, u32 count, u32 repeat, u32 first, u32 gk2, u32 gbook,   \
    u32 uk2, u32 ubook, u32 flags, float up_cap

static __device__ __forceinline__ bool dec_fc1_setup(
    const u32* meta, const u8* gate_w, const float* gate_su, const float* gate_sv,
    const u8* up_w, const float* up_su, const float* up_sv, u32 total_rows, u32 hidden, u32 ffn,
    u32 count, u32 first, u32 gk2, u32 gbook, u32 uk2, u32 ubook, u32 flags,
    u32& c, u32& mat_id, u32& slot, u32& book, const u8*& w, const float*& su, const float*& sv,
    u32 sm_rids[8], dec_slot& ds) {
    u32 chunks = ffn >> 7u;
    if (blockIdx.x >= chunks * 2u) return false;
    c = blockIdx.x % chunks;
    mat_id = blockIdx.x / chunks;
    slot = blockIdx.y;
    w = mat_id ? up_w : gate_w;
    su = mat_id ? up_su : gate_su;
    sv = mat_id ? up_sv : gate_sv;
    u32 k2 = mat_id ? uk2 : gk2;
    book = mat_id ? ubook : gbook;
    return dec_resolve_slot(w, meta, slot, c == 0u, total_rows, ffn, hidden, count, first, k2,
                            (flags & DEC_GROUPED) != 0u, sm_rids, ds);
}

#if !defined(DEC_ONLY_K2_GEN)
#define DEC_FC1_FAST(NAME, K2)                                                                   \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_K3_BLK) void NAME(DEC_FC1_ARGS) {           \
        (void)gk2; (void)gbook; (void)uk2; (void)ubook;                                          \
        __shared__ dec_smem sm; __shared__ u32 sm_rids[8];                                       \
        u32 c, mat_id, slot, book; const u8* w; const float* su; const float* sv; dec_slot ds;   \
        if (!dec_fc1_setup(meta, gate_w, gate_su, gate_sv, up_w, up_su, up_sv, total_rows,       \
                           hidden, ffn, count, first, K2, trellis::BOOK_PMCGX, K2,               \
                           trellis::BOOK_PMCGX, flags, c, mat_id, slot, book, w, su, sv,         \
                           sm_rids, ds)) return;                                                 \
        dec_fc1_body<K2, trellis::BOOK_PMCGX>(x, signs_in, w, ds.mat, su, sv, mid, total_rows,   \
                                              hidden, ffn, repeat, flags, up_cap, c, mat_id,     \
                                              slot, ds.raw, ds.row0, ds.nr, sm_rids, sm);        \
    }

// Fused decode rotated gate and up projections for k3/k4 PMCGX.
DEC_FC1_FAST(dec_fc1_k3_pmcgx, 6u)
DEC_FC1_FAST(dec_fc1_k4_pmcgx, 8u)
#undef DEC_FC1_FAST

// Fused decode rotated gate and up projections for mixed/k2 PMCGX.
extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_PMCGX_BLK) void dec_fc1_pmcgx(DEC_FC1_ARGS) {
    (void)gbook; (void)ubook;
    __shared__ dec_smem sm; __shared__ u32 sm_rids[8];
    u32 c, mat_id, slot, book; const u8* w; const float* su; const float* sv; dec_slot ds;
    if (!dec_fc1_setup(meta, gate_w, gate_su, gate_sv, up_w, up_su, up_sv, total_rows, hidden,
                       ffn, count, first, gk2, trellis::BOOK_PMCGX, uk2, trellis::BOOK_PMCGX,
                       flags, c, mat_id, slot, book, w, su, sv, sm_rids, ds)) return;
    dec_by_bits<dec_fc1_run, trellis::BOOK_PMCGX>(ds.ek, x, signs_in, w, ds.mat, su, sv, mid,
                                                  total_rows, hidden, ffn, repeat, flags, up_cap,
                                                  c, mat_id, slot, ds.raw, ds.row0, ds.nr, sm_rids,
                                                  sm);
}

// Generic fused decode gate/up projections for integer-bit codebooks.
extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_GEN_BLK) void dec_fc1_gen(DEC_FC1_ARGS) {
    __shared__ dec_smem sm; __shared__ u32 sm_rids[8];
    u32 c, mat_id, slot, book; const u8* w; const float* su; const float* sv; dec_slot ds;
    if (!dec_fc1_setup(meta, gate_w, gate_su, gate_sv, up_w, up_su, up_sv, total_rows, hidden,
                       ffn, count, first, gk2, gbook, uk2, ubook, flags, c, mat_id, slot, book, w,
                       su, sv, sm_rids, ds)) return;
    dec_dispatch<dec_fc1_run>(ds.ek, book, x, signs_in, w, ds.mat, su, sv, mid, total_rows, hidden,
                              ffn, repeat, flags, up_cap, c, mat_id, slot, ds.raw, ds.row0, ds.nr,
                              sm_rids, sm);
}
#else
// Generic fused decode gate/up projections for half-bit forms.
extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_GEN_BLK) void dec_fc1_k2_gen(DEC_FC1_ARGS) {
    __shared__ dec_smem sm; __shared__ u32 sm_rids[8];
    u32 c, mat_id, slot, book; const u8* w; const float* su; const float* sv; dec_slot ds;
    if (!dec_fc1_setup(meta, gate_w, gate_su, gate_sv, up_w, up_su, up_sv, total_rows, hidden,
                       ffn, count, first, gk2, gbook, uk2, ubook, flags, c, mat_id, slot, book, w,
                       su, sv, sm_rids, ds)) return;
    dec_k2_dispatch<dec_fc1_run>(ds.ek, book, x, signs_in, w, ds.mat, su, sv, mid, total_rows,
                                 hidden, ffn, repeat, flags, up_cap, c, mat_id, slot, ds.raw,
                                 ds.row0, ds.nr, sm_rids, sm);
}
#endif
#endif // FC1

#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 2 || DEC_ONLY_KIND == 3

static __device__ __forceinline__ bool dec_maybe_zero(
    float* out, u32 total_rows, u32 k_top, u32 out_dim, u32 flags) {
    if ((flags & DEC_ZERO_PHASE) == 0u) return false;
    u64 idx = u64(blockIdx.x) * 256ull + threadIdx.x;
    u64 n_v4 = (u64(total_rows / k_top) * out_dim) >> 2u;
    if (idx < n_v4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(reinterpret_cast<uint4*>(out) + idx), "r"(0u), "r"(0u), "r"(0u), "r"(0u)
                     : "memory");
#else
        reinterpret_cast<float4*>(out)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
    }
    return true;
}

static __device__ __forceinline__ void dec_stage_mid(
    const float* mid, const float* down_su, u32 total_rows, u32 ffn, u32 c0, u32 nb, u32 flags,
    float gate_cap, u32 raw, u32 row0, u32 nr, u32 j, u32 lane, u32* btab) {
    u32 wpb = (nb <= 2u) ? (8u / nb) : 2u;
    u32 sub = j / wpb, r_base = j - sub * wpb;
    if (sub >= nb || r_base >= nr) return;
    u32 c = c0 + sub;
    float dsu[4];
    trellis::load4(down_su + u64(raw) * ffn + (c << 7u) + (lane << 2u), dsu);
    u64 gbase = (u64(c) * 2u * total_rows + row0) * 128u + (lane << 2u);
    u64 ubase = ((u64(c) * 2u + 1u) * total_rows + row0) * 128u + (lane << 2u);
    bool soft = (flags & DEC_GATE_SOFTCAP) != 0u;
    bool in_bf16 = (flags & DEC_INNER_BF16) != 0u;
    float inv_cap = soft ? (1.0f / gate_cap) : 0.0f;
    for (u32 r = r_base; r < nr; r += wpb) {
        float gv[4], uv[4], a[4];
        trellis::load4(mid + gbase + u64(r) * 128u, gv);
        trellis::load4(mid + ubase + u64(r) * 128u, uv);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            float act;
            if (soft) {
                float half = (gate_cap * tanhf(gv[i] * inv_cap)) * 0.5f;
                act = (half + half * tanhf(0.5f * gv[i])) * uv[i];
            } else {
                act = (gv[i] / (1.0f + expf(-gv[i]))) * uv[i];
            }
            if (in_bf16) act = prim::round_bf16(act);
            a[i] = act * dsu[i];
        }
        trellis::wht128(a, trellis::INV_SQRT128);
        trellis::store_bfrag(btab + sub * 512u, r, lane, a);
    }
}

static __device__ __forceinline__ void dec_down_epilogue(
    const float acc[1][4], const float* down_sv, const void* signs_out, const void* wts,
    float* out, u32 out_dim, u32 k_top, u32 flags, u32 slot, u32 ob, u32 raw, u32 nr,
    const u32 sm_rids[8], u32 j, u32 lane, dec_smem& sm) {
    dec_stage_acc(acc, nr, j, lane, sm.out);
    if (j >= nr) return;
    u32 base = (ob << 7u) + (lane << 2u);
    float v[4], sv[4];
    trellis::load4(&sm.out[j][lane << 2u], v);
    trellis::wht128(v, trellis::INV_SQRT128);
    trellis::load4(down_sv + u64(raw) * out_dim + base, sv);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] *= sv[i];
    if ((flags & DEC_HAS_SIGNS_OUT) != 0u) {
        float sg[4];
        dec_load4(signs_out, base, (flags & DEC_SIGNS_OUT_BF16) != 0u, sg);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sg[i];
    }
    if ((flags & DEC_DOWN_Y_BF16) != 0u) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] = prim::round_bf16(v[i]);
    }
    bool grouped = (flags & DEC_GROUPED) != 0u;
    u32 rid = grouped ? sm_rids[j] : slot;
    u32 tok = rid / k_top;
    float wt = ((flags & DEC_W_BF16) != 0u)
                   ? prim::from_bf16(reinterpret_cast<const u16*>(wts)[rid])
                   : reinterpret_cast<const float*>(wts)[rid];
    float r0 = v[0] * wt, r1 = v[1] * wt, r2 = v[2] * wt, r3 = v[3] * wt;
    float* dst = out + u64(tok) * out_dim + base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "f"(r0), "f"(r1), "f"(r2), "f"(r3) : "memory");
#else
    atomicAdd(dst + 0u, r0);
    atomicAdd(dst + 1u, r1);
    atomicAdd(dst + 2u, r2);
    atomicAdd(dst + 3u, r3);
#endif
}

template <u32 K2, u32 BOOK, bool DUAL>
static __device__ __forceinline__ void dec_down_body(
    const float* mid, const u8* down_w, const u8* mat, const float* down_su, const float* down_sv,
    const void* wts, const void* signs_out, float* out, u32 total_rows, u32 out_dim, u32 ffn,
    u32 k_top, u32 flags, float gate_cap, u32 ob0, bool has1, u32 slot, u32 raw, u32 row0, u32 nr,
    const u32 sm_rids[8], dec_smem& sm) {
    constexpr u32 TB = 16u * K2;
    constexpr u32 CHUNK = 4u;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 chunks = ffn >> 7u;
    bool input_side = (trellis::word(down_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 sG = (input_side ? u64(out_dim >> 1u) : 64ull) * u64(TB);
    u64 local0 = input_side ? (u64(ob0) * 64u) : (u64(ob0) * (ffn >> 1u));
    const u8* base0 = mat + local0 * TB;
    bool aln0 = (reinterpret_cast<u64>(base0) & 15ull) == 0ull;
    trellis::word_map wm = dec_map<K2, BOOK>(lane);

    if constexpr (!DUAL) {
        u32 nw[8];
        const u8* gb = base0;
        trellis::blk_load_k2<K2, true>(gb, tid, aln0, nw);
        float acc[1][4] = {};
        for (u32 c0 = 0u; c0 < chunks; c0 += CHUNK) {
            u32 nb = min(CHUNK, chunks - c0);
            if (c0 > 0u) prim::block_sync();
            dec_stage_mid(mid, down_su, total_rows, ffn, c0, nb, flags, gate_cap, raw, row0, nr,
                          j, lane, sm.k.btab);
            trellis::blk_stream_k2<K2, BOOK, 1u, true>(
                gb, sG, c0, nb, chunks, tid, j, aln0, wm, nw,
                sm.k.wtiles, sm.k.btab + (lane << 1u), nb * 512u, acc);
        }
        dec_scale_acc<BOOK>(acc);
        dec_down_epilogue(acc, down_sv, signs_out, wts, out, out_dim, k_top, flags, slot, ob0, raw,
                          nr, sm_rids, j, lane, sm);
    } else {
        u32 ob1 = ob0 + 1u;
        u64 local1 = has1 ? (input_side ? (u64(ob1) * 64u) : (u64(ob1) * (ffn >> 1u))) : local0;
        const u8* base1 = mat + local1 * TB;
        bool aln1 = has1 && ((reinterpret_cast<u64>(base1) & 15ull) == 0ull);
        float acc0[1][4] = {}, acc1[1][4] = {};
        for (u32 c0 = 0u; c0 < chunks; c0 += CHUNK) {
            u32 nb = min(CHUNK, chunks - c0);
            if (c0 > 0u) prim::block_sync();
            dec_stage_mid(mid, down_su, total_rows, ffn, c0, nb, flags, gate_cap, raw, row0, nr,
                          j, lane, sm.k.btab);
            u32 nw[8];
            const u8* p0 = base0 + u64(c0) * sG;
            trellis::blk_load_k2<K2, true>(p0, tid, aln0, nw);
            trellis::blk_stream_k2<K2, BOOK, 1u, true>(
                p0, sG, 0u, nb, nb, tid, j, aln0, wm, nw,
                sm.k.wtiles, sm.k.btab + (lane << 1u), nb * 512u, acc0);
            if (has1) {
                prim::block_sync();
                const u8* p1 = base1 + u64(c0) * sG;
                trellis::blk_load_k2<K2, true>(p1, tid, aln1, nw);
                trellis::blk_stream_k2<K2, BOOK, 1u, true>(
                    p1, sG, 0u, nb, nb, tid, j, aln1, wm, nw,
                    sm.k.wtiles, sm.k.btab + (lane << 1u), nb * 512u, acc1);
            }
        }
        dec_scale_acc<BOOK>(acc0);
        dec_down_epilogue(acc0, down_sv, signs_out, wts, out, out_dim, k_top, flags, slot, ob0,
                          raw, nr, sm_rids, j, lane, sm);
        if (has1) {
            dec_scale_acc<BOOK>(acc1);
            dec_down_epilogue(acc1, down_sv, signs_out, wts, out, out_dim, k_top, flags, slot, ob1,
                              raw, nr, sm_rids, j, lane, sm);
        }
    }
}

template <bool DUAL>
struct dec_down_run {
    template <u32 K2, u32 BOOK>
    struct at {
        static __device__ __noinline__ void run(
            const float* mid, const u8* down_w, const u8* mat, const float* down_su,
            const float* down_sv, const void* wts, const void* signs_out, float* out,
            u32 total_rows, u32 out_dim, u32 ffn, u32 k_top, u32 flags, float gate_cap, u32 ob0,
            bool has1, u32 slot, u32 raw, u32 row0, u32 nr, const u32 sm_rids[8], dec_smem& sm) {
            dec_down_body<K2, BOOK, DUAL>(mid, down_w, mat, down_su, down_sv, wts, signs_out, out,
                                          total_rows, out_dim, ffn, k_top, flags, gate_cap, ob0,
                                          has1, slot, raw, row0, nr, sm_rids, sm);
        }
    };
};

#define DEC_DOWN_ARGS                                                                            \
    const float* mid, const u32* meta, const u8* down_w, const float* down_su,                   \
    const float* down_sv, const void* wts, const void* signs_out, float* out, u32 total_rows,    \
    u32 out_dim, u32 ffn, u32 count, u32 k_top, u32 first, u32 k2, u32 book, u32 flags,          \
    float gate_cap

template <bool DUAL>
static __device__ __forceinline__ bool dec_down_setup(
    const u32* meta, const u8* down_w, u32 total_rows, u32 out_dim, u32 ffn, u32 count, u32 first,
    u32 k2, u32 flags, u32& ob0, bool& has1, u32& slot, u32 sm_rids[8], dec_slot& ds) {
    u32 n_ob = out_dim >> 7u;
    if constexpr (!DUAL) {
        ob0 = blockIdx.x;
        has1 = false;
    } else {
        ob0 = blockIdx.x << 1u;
        has1 = (ob0 + 1u) < n_ob;
    }
    if (ob0 >= n_ob) return false;
    slot = blockIdx.y;
    return dec_resolve_slot(down_w, meta, slot, ob0 == 0u, total_rows, out_dim, ffn, count, first,
                            k2, (flags & DEC_GROUPED) != 0u, sm_rids, ds);
}

#define DEC_DOWN_FAST(NAME, K2, DUAL)                                                            \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_K3_BLK) void NAME(DEC_DOWN_ARGS) {          \
        (void)k2; (void)book;                                                                    \
        if (dec_maybe_zero(out, total_rows, k_top, out_dim, flags)) return;                      \
        __shared__ dec_smem sm; __shared__ u32 sm_rids[8];                                       \
        u32 ob0, slot; bool has1; dec_slot ds;                                                   \
        if (!dec_down_setup<DUAL>(meta, down_w, total_rows, out_dim, ffn, count, first, K2,      \
                                  flags, ob0, has1, slot, sm_rids, ds)) return;                  \
        dec_down_body<K2, trellis::BOOK_PMCGX, DUAL>(mid, down_w, ds.mat, down_su, down_sv, wts, \
                                                     signs_out, out, total_rows, out_dim, ffn,   \
                                                     k_top, flags, gate_cap, ob0, has1, slot,    \
                                                     ds.raw, ds.row0, ds.nr, sm_rids, sm);       \
    }

#define DEC_DOWN_PMCGX(NAME, DUAL)                                                               \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_PMCGX_BLK) void NAME(DEC_DOWN_ARGS) {       \
        (void)book;                                                                              \
        if (dec_maybe_zero(out, total_rows, k_top, out_dim, flags)) return;                      \
        __shared__ dec_smem sm; __shared__ u32 sm_rids[8];                                       \
        u32 ob0, slot; bool has1; dec_slot ds;                                                   \
        if (!dec_down_setup<DUAL>(meta, down_w, total_rows, out_dim, ffn, count, first, k2,      \
                                  flags, ob0, has1, slot, sm_rids, ds)) return;                  \
        dec_by_bits<dec_down_run<DUAL>::at, trellis::BOOK_PMCGX>(                                \
            ds.ek, mid, down_w, ds.mat, down_su, down_sv, wts, signs_out, out, total_rows,       \
            out_dim, ffn, k_top, flags, gate_cap, ob0, has1, slot, ds.raw, ds.row0, ds.nr,       \
            sm_rids, sm);                                                                        \
    }

#define DEC_DOWN_GEN(NAME, DUAL)                                                                 \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_GEN_BLK) void NAME(DEC_DOWN_ARGS) {         \
        if (dec_maybe_zero(out, total_rows, k_top, out_dim, flags)) return;                      \
        __shared__ dec_smem sm; __shared__ u32 sm_rids[8];                                       \
        u32 ob0, slot; bool has1; dec_slot ds;                                                   \
        if (!dec_down_setup<DUAL>(meta, down_w, total_rows, out_dim, ffn, count, first, k2,      \
                                  flags, ob0, has1, slot, sm_rids, ds)) return;                  \
        dec_dispatch<dec_down_run<DUAL>::at>(                                                    \
            ds.ek, book, mid, down_w, ds.mat, down_su, down_sv, wts, signs_out, out, total_rows, \
            out_dim, ffn, k_top, flags, gate_cap, ob0, has1, slot, ds.raw, ds.row0, ds.nr,       \
            sm_rids, sm);                                                                        \
    }

#define DEC_DOWN_K2_GEN(NAME, DUAL)                                                              \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_GEN_BLK) void NAME(DEC_DOWN_ARGS) {         \
        if (dec_maybe_zero(out, total_rows, k_top, out_dim, flags)) return;                      \
        __shared__ dec_smem sm; __shared__ u32 sm_rids[8];                                       \
        u32 ob0, slot; bool has1; dec_slot ds;                                                   \
        if (!dec_down_setup<DUAL>(meta, down_w, total_rows, out_dim, ffn, count, first, k2,      \
                                  flags, ob0, has1, slot, sm_rids, ds)) return;                  \
        dec_k2_dispatch<dec_down_run<DUAL>::at>(                                                 \
            ds.ek, book, mid, down_w, ds.mat, down_su, down_sv, wts, signs_out, out, total_rows, \
            out_dim, ffn, k_top, flags, gate_cap, ob0, has1, slot, ds.raw, ds.row0, ds.nr,       \
            sm_rids, sm);                                                                        \
    }

#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 2
#if !defined(DEC_ONLY_K2_GEN)
// Single-ob fused decode SwiGLU, down projection, and Mix accumulation.
DEC_DOWN_FAST(dec_down_s_k3_pmcgx, 6u, false)
DEC_DOWN_FAST(dec_down_s_k4_pmcgx, 8u, false)
DEC_DOWN_PMCGX(dec_down_s_pmcgx, false)
DEC_DOWN_GEN(dec_down_s_gen, false)
#else
// Single-ob fused decode down/Mix for half-bit forms.
DEC_DOWN_K2_GEN(dec_down_s_k2_gen, false)
#endif
#endif

#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 3
#if !defined(DEC_ONLY_K2_GEN)
// Dual-ob fused decode SwiGLU, down projection, and Mix accumulation.
DEC_DOWN_FAST(dec_down_d_k3_pmcgx, 6u, true)
DEC_DOWN_FAST(dec_down_d_k4_pmcgx, 8u, true)
DEC_DOWN_PMCGX(dec_down_d_pmcgx, true)
DEC_DOWN_GEN(dec_down_d_gen, true)
#else
// Dual-ob fused decode down/Mix for half-bit forms.
DEC_DOWN_K2_GEN(dec_down_d_k2_gen, true)
#endif
#endif

#endif // DOWN

#endif
