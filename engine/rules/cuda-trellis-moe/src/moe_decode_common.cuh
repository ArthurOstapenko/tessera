// Shared definitions and helpers for CUDA decode trellis MoE.

#ifndef TESSERA_MOE_DECODE_COMMON_CUH
#define TESSERA_MOE_DECODE_COMMON_CUH

#if defined(TESSERA_CUDA)
using namespace tessera;
#if defined(TRELLIS_K6)
#define dec_fc1_k2_gen_v3 dec_fc1_k6_gen_v3
#define dec_down_s_k2_gen_v3 dec_down_s_k6_gen_v3
#define dec_down_d_k2_gen_v3 dec_down_d_k6_gen_v3
#elif defined(TRELLIS_K5)
#define dec_fc1_k2_gen_v3 dec_fc1_k5_gen_v3
#define dec_down_s_k2_gen_v3 dec_down_s_k5_gen_v3
#define dec_down_d_k2_gen_v3 dec_down_d_k5_gen_v3
#elif defined(TRELLIS_K4P5)
#define dec_fc1_k2_gen_v3 dec_fc1_k4p5_gen_v3
#define dec_down_s_k2_gen_v3 dec_down_s_k4p5_gen_v3
#define dec_down_d_k2_gen_v3 dec_down_d_k4p5_gen_v3
#endif
namespace {
constexpr u32 DEC_THREADS = 256u;
constexpr u32 DEC_GROUPED = 1u << 0u;
#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 1 || DEC_ONLY_KIND == 4
constexpr u32 DEC_X_BF16 = 1u << 1u, DEC_HAS_SIGNS_IN = 1u << 2u, DEC_SIGNS_IN_BF16 = 1u << 3u;
constexpr u32 DEC_X_ROUND_BF16 = 1u << 4u, DEC_UP_SOFTCAP = 1u << 5u, DEC_UP_Y_BF16 = 1u << 6u;
constexpr u32 DEC_GATE_SOFTCAP = 1u << 7u, DEC_INNER_BF16 = 1u << 8u, DEC_PLAIN_RELU2 = 1u << 9u;
constexpr u32 DEC_UP_CLAMP = 1u << 10u, DEC_GATE_CLAMP = 1u << 11u, DEC_COMPACT_ONE = 1u << 12u;
constexpr u32 DEC_GSU_SHIFT = 13u, DEC_GSV_SHIFT = 15u, DEC_USU_SHIFT = 17u, DEC_USV_SHIFT = 19u, DEC_DSU_SHIFT = 21u;
constexpr u32 DEC_GATE_SILU_CLAMP = 1u << 23u;
#endif
#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 2 || DEC_ONLY_KIND == 3
constexpr u32 DEC_HAS_SIGNS_OUT = 1u << 3u, DEC_SIGNS_OUT_BF16 = 1u << 4u;
constexpr u32 DEC_DOWN_Y_BF16 = 1u << 5u, DEC_W_BF16 = 1u << 6u, DEC_NO_MIX = 1u << 7u;
constexpr u32 DEC_OUT_BF16 = 1u << 8u, DEC_DOWN_COMPACT_ONE = 1u << 9u;
constexpr u32 DEC_FIXED_MIX = 1u << 10u, DEC_DSV_SHIFT = 11u, DEC_ZERO_PHASE = 1u << 24u, DEC_EARLY_PDL = 1u << 25u;
#endif
}  // namespace

static __device__ __forceinline__ void dec_load_scale4(const void* p, u64 off, u32 mode, float dst[4]) {
    if (mode == 2u) {
        float s = prim::from_fp16(reinterpret_cast<const u16*>(p)[off >> 7u]);
        dst[0] = dst[1] = dst[2] = dst[3] = s;
    } else if (mode == 1u) {
        uint2 h = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + off);
        dst[0] = prim::from_fp16(u16(h.x));
        dst[1] = prim::from_fp16(u16(h.x >> 16u));
        dst[2] = prim::from_fp16(u16(h.y));
        dst[3] = prim::from_fp16(u16(h.y >> 16u));
    } else {
        trellis::load4(reinterpret_cast<const float*>(p) + off, dst);
    }
}

#ifndef DEC_CHUNK
#define DEC_CHUNK 4u
#endif
#ifndef DEC_COMPACT_CHUNK
#define DEC_COMPACT_CHUNK 8u
#endif
#ifndef DEC_TMA
#define DEC_TMA 0
#endif
#ifndef DEC_REG8
#define DEC_REG8 0
#endif
#ifndef DEC_REG12
#define DEC_REG12 0
#endif
#ifndef DEC_REG_FC1
#define DEC_REG_FC1 0
#endif
#ifndef DEC_REG_GU
#define DEC_REG_GU 0
#endif
#ifndef DEC_K3_BLK
#define DEC_K3_BLK (DEC_WIDE_PAR ? 3 : 4)
#endif
#ifndef DEC_REG_DOWN_BLK
#define DEC_REG_DOWN_BLK DEC_K3_BLK
#endif
#ifndef DEC_FC1_K3_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
#define DEC_FC1_K3_BLK 3
#else
#define DEC_FC1_K3_BLK 4
#endif
#endif
#ifndef DEC_FC1_GU_BLK
#define DEC_FC1_GU_BLK 3
#endif
#ifndef DEC_FC1_GU_WIDE_BLK
#if defined(DEC_ONLY_K2) && DEC_ONLY_K2 > 8
#define DEC_FC1_GU_WIDE_BLK ((DEC_TMA || DEC_REG_GU) ? 3 : 1)
#else
#define DEC_FC1_GU_WIDE_BLK ((DEC_TMA || DEC_REG_GU) ? 4 : 1)
#endif
#endif
#ifndef DEC_PMCGX_BLK
#define DEC_PMCGX_BLK 2
#endif
#ifndef DEC_PMUL1X_BLK
#define DEC_PMUL1X_BLK 3
#endif
#ifndef DEC_GEN_BLK
#define DEC_GEN_BLK 2
#define DEC_WIDE_BLK (DEC_TMA ? 3 : 2)
#else
#define DEC_WIDE_BLK DEC_GEN_BLK
#endif
#ifndef DEC_Q7X_SMEM
#define DEC_Q7X_SMEM 0
#endif
#ifndef DEC_FAST_MATH
#define DEC_FAST_MATH 0
#endif
#ifndef DEC_GU_PAR
#define DEC_GU_PAR 0
#endif
#ifndef DEC_DOWN_PAR
#define DEC_DOWN_PAR 0
#endif
#ifndef DEC_FC1_PAR
#define DEC_FC1_PAR 0
#endif
#ifndef DEC_WIDE_PAR
#define DEC_WIDE_PAR 0
#endif
#define DEC_Q7X_WT(K2) (DEC_Q7X_SMEM ? (128u * (K2)) : 0u)
#if defined(DEC_ONLY_KIND) && DEC_ONLY_KIND == 4
#if DEC_TMA && (!defined(DEC_ONLY_K2) || DEC_ONLY_K2 >= 8)
#define DEC_BTAB_W 1024u
#else
#define DEC_BTAB_W 2048u
#endif
#else
#define DEC_BTAB_W ((DEC_CHUNK) <= 2u ? 1024u : ((DEC_CHUNK) * 512u))
#endif
#if DEC_TMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define DEC_USE_TMA 1
#else
#define DEC_USE_TMA 0
#endif
#if DEC_REG8 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define DEC_USE_REG8 1
#else
#define DEC_USE_REG8 0
#endif
#if DEC_REG12 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define DEC_USE_REG12 1
#else
#define DEC_USE_REG12 0
#endif
#if DEC_REG_FC1 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define DEC_USE_REG_FC1 1
#else
#define DEC_USE_REG_FC1 0
#endif
#if DEC_REG_GU && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define DEC_USE_REG_GU 1
#else
#define DEC_USE_REG_GU 0
#endif
#define DEC_USE_REG_W (DEC_USE_REG8 || DEC_USE_REG_FC1 || DEC_USE_REG_GU)
#define DEC_REG_K2(K2) ((K2) == 4u || (K2) == 6u || (K2) == 8u)
#define DEC_WT(K2) (((DEC_USE_REG8 && (K2) == 8u) || (DEC_USE_REG12 && (K2) == 12u)) ? 0u : (256u * (K2)))
#define DEC_FC1_WT(K2) ((DEC_USE_REG_FC1 && DEC_REG_K2(K2)) ? 0u : (256u * (K2)))
#define DEC_GU_WT(K2) ((DEC_USE_REG_GU && (K2) == 8u) ? 0u : (256u * (K2)))
// Names a hand entry from `DEC_ONLY_BOOK` and `DEC_ONLY_K2`.
#define DEC_CAT2(a, b) a##b
#define DEC_NAME2(a, b) DEC_CAT2(a, b)
#define DEC_CAT3(a, b, c) a##b##c
#define DEC_NAME3(a, b, c) DEC_CAT3(a, b, c)
#if defined(DEC_ONLY_BOOK) && defined(DEC_ONLY_K2)
#if DEC_ONLY_BOOK == 6 && DEC_ONLY_K2 == 3
#define DEC_K_TAG k0p75
#elif DEC_ONLY_BOOK == 6 && DEC_ONLY_K2 == 4
#define DEC_K_TAG k1
#elif DEC_ONLY_BOOK == 6
#define DEC_K_TAG k1p25
#elif defined(DEC_ONLY_K)
#define DEC_K_TAG DEC_NAME2(k, DEC_ONLY_K)
#elif DEC_ONLY_K2 == 3
#define DEC_K_TAG k1p5
#elif DEC_ONLY_K2 == 5
#define DEC_K_TAG k2p5
#elif DEC_ONLY_K2 == 9
#define DEC_K_TAG k4p5
#endif
#if DEC_ONLY_BOOK == 0
#define DEC_FAST_APPLY(F) F(_mcg_v3, trellis::BOOK_MCG)
#elif DEC_ONLY_BOOK == 1
#define DEC_FAST_APPLY(F) F(_mul1_v3, trellis::BOOK_MUL1)
#elif DEC_ONLY_BOOK == 2
#define DEC_FAST_APPLY(F) F(_pmcgx_v3, trellis::BOOK_PMCGX)
#elif DEC_ONLY_BOOK == 3
#define DEC_FAST_APPLY(F) F(_pmul1x_f16_v3, trellis::BOOK_PMUL1X_F16)
#elif DEC_ONLY_BOOK == 4
#define DEC_FAST_APPLY(F) F(_pmul1x_v3, trellis::BOOK_PMUL1X)
#elif DEC_ONLY_BOOK == 5
#define DEC_FAST_APPLY(F) F(_mul1_f16_v3, trellis::BOOK_MUL1_F16)
#elif DEC_ONLY_BOOK == 6
#define DEC_FAST_APPLY(F) F(_q7x_v3, trellis::BOOK_Q7X)
#endif
#endif

#if DEC_GU_PAR && defined(DEC_ONLY_KIND) && DEC_ONLY_KIND == 4
#define DEC_FC1_WT_M (DEC_WIDE_PAR ? 4u : 2u)
#elif DEC_FC1_PAR && defined(DEC_ONLY_KIND) && DEC_ONLY_KIND == 1
#define DEC_FC1_WT_M 2u
#else
#define DEC_FC1_WT_M 1u
#endif
#if DEC_DOWN_PAR && defined(DEC_ONLY_KIND) && DEC_ONLY_KIND == 2
#define DEC_DN_WT_M (DEC_WIDE_PAR ? 4u : 2u)
#else
#define DEC_DN_WT_M 1u
#endif

template <typename K>
union alignas(16) dec_smem_u {
    K k;
    float out[8][128];
};
template <u32 WT_WORDS>
struct dec_fc1_k {
    u32 btab[DEC_BTAB_W];
    u32 wtiles[2][DEC_FC1_WT_M * WT_WORDS];
#if DEC_TMA
    u64 mbar[2];
#endif
};
template <>
struct dec_fc1_k<0u> {
    u32 btab[DEC_BTAB_W > 1024u ? DEC_BTAB_W : 1028u];
#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 4
    u32 pa[16];
#endif
};
template <u32 WT_WORDS>
struct dec_down_k {
    u32 wtiles[2][DEC_DN_WT_M * WT_WORDS];
    u32 btab[2][DEC_DN_WT_M * 512u];
#if DEC_TMA
    u64 mbar[2];
#endif
};
template <>
struct dec_down_k<0u> {
    u32 btab[(DEC_USE_REG8 || DEC_USE_REG12) ? 4 : 2][512];
};
template <u32 WT_WORDS> using dec_fc1_smem = dec_smem_u<dec_fc1_k<WT_WORDS>>;
template <u32 WT_WORDS> using dec_down_smem = dec_smem_u<dec_down_k<WT_WORDS>>;

static __device__ __forceinline__ u32 dec_btab_words(bool grouped) { return grouped ? 512u : 64u; }

// Weight L2 evict: unset auto, 0 normal, 1 first.
#ifdef DEC_EVICT
constexpr bool DEC_EVICT_CONST = DEC_EVICT != 0;
constexpr bool DEC_AUTO_L2 = false;
static __device__ __forceinline__ bool dec_keep_l2(bool) { return DEC_EVICT == 0; }
#else
constexpr bool DEC_EVICT_CONST = true;
constexpr bool DEC_AUTO_L2 = true;
static __device__ __forceinline__ bool dec_keep_l2(bool keep_l2) { return keep_l2; }
#endif

struct dec_slot { u32 b, raw, row0, nr, ek; bool keep_l2; const u8* mat; };

template <bool TRACK_L2>
static __device__ __forceinline__ bool dec_resolve_slot(
    const u8* w, const u32* meta, u32 slot, bool mark_hit, u32 total_rows, u32 n, u32 k, u32 count,
    u32 first, u32 k2, u32 book, bool grouped, dec_slot& ds) {
    u32 tid = threadIdx.x;
    if (grouped) {
        u32 num_t = meta[0];
        if (slot >= num_t) return false;
        const u32* td = meta + 1u + 3u * slot;
        u32 b = td[0], off = td[1], nr = td[2];
        if (b >= count) return false;
        ds.b = b; ds.raw = b; ds.row0 = off; ds.nr = nr;
        if constexpr (TRACK_L2) {
            ds.keep_l2 = (slot + 1u < num_t) && (td[3] == b);
        } else {
            ds.keep_l2 = false;
        }
        if (k2 != 0u && mark_hit && tid == 0u && (slot == 0u || td[-3] != b)) trellis::note_hit(w, b);
    } else {
        if (slot >= total_rows) return false;
        u32 raw = meta[slot];
        if (raw < first || raw - first >= count) return false;
        u32 b = raw - first;
        ds.b = b; ds.raw = b; ds.row0 = slot; ds.nr = 1u; ds.keep_l2 = false;
        if (k2 != 0u && mark_hit && tid == 0u) trellis::note_hit(w, b);
    }
    ds.mat = trellis::expert_mat_b(w, n, k, k2, book, ds.b, ds.ek);
    return true;
}

static __device__ __forceinline__ u32 dec_load_my_rid(
    const u32* meta, u32 total_rows, u32 count, bool grouped, u32 row0, u32 nr, u32 lane) {
    if (!grouped || lane >= nr) return 0u;
    u32 max_t = min(total_rows, (total_rows >> 3u) + count + 1u);
    return meta[1u + 3u * max_t + row0 + lane];
}

static __device__ __forceinline__ void dec_stage_acc(
    const float acc[1][4], u32 nr, u32 j, u32 lane, float out[8][128]) {
    u32 col = (j << 4u) + (lane >> 2u), r2 = (lane & 3u) << 1u;
    prim::block_sync();
    if (r2 < nr) { out[r2][col] = acc[0][0]; out[r2][col + 8u] = acc[0][2]; }
    if (r2 + 1u < nr) { out[r2 + 1u][col] = acc[0][1]; out[r2 + 1u][col + 8u] = acc[0][3]; }
    prim::block_sync();
}

static __device__ __forceinline__ float dec_silu(float t) {
#if DEC_FAST_MATH
    return t * __frcp_rn(1.0f + __expf(-t));
#else
    return t / (1.0f + expf(-t));
#endif
}

static __device__ __forceinline__ u32 dec_arrive_counter(u32* p, u32 need) {
    u32 last = (prim::fetch_add_gpu(p, 1u) + 1u == need) ? 1u : 0u;
    if (last) prim::store_relaxed_gpu(p, 0u);
    return last;
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_load_unaligned_smem(
    const u8* blk, u32 tid, u32 n_words, u32* smem) {
    u32 nw = (K2 == 0u) ? n_words : ((BOOK == trellis::BOOK_Q7X) ? (128u * K2) : (256u * K2));
    for (u32 i = tid; i < nw; i += DEC_THREADS) smem[i] = trellis::ld_nc_u32(blk + (i << 2u));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
static __device__ __forceinline__ void dec_mbar_init(u64* bar, u32 n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :: "r"(dec_smem_addr(bar)), "r"(n) : "memory");
}
static __device__ __forceinline__ void dec_tma_init2(u64* mbar) {
    dec_mbar_init(&mbar[0], 1u);
    dec_mbar_init(&mbar[1], 1u);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
static __device__ __forceinline__ void dec_mbar_expect_tx(u64* bar, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(dec_smem_addr(bar)), "r"(bytes) : "memory");
}
static __device__ __forceinline__ void dec_mbar_wait(u64* bar, u32 phase) {
    asm volatile(
        "{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680; @!p bra W;}\n"
        :: "r"(dec_smem_addr(bar)), "r"(phase) : "memory");
}
static __device__ __forceinline__ u64 dec_tma_pol(bool evict) {
    u64 pol;
    if (evict) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    else asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
static __device__ __forceinline__ void dec_tma_1d(
    void* smem, const void* gmem, u32 bytes, u64* bar, u64 pol) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1], %2, [%3], %4;\n"
        :: "r"(dec_smem_addr(smem)), "l"(gmem), "r"(bytes), "r"(dec_smem_addr(bar)), "l"(pol)
        : "memory");
}
static __device__ __forceinline__ void dec_tma_issue(
    void* smem, const void* gmem, u32 bytes, u64* bar, u64 pol) {
    dec_mbar_expect_tx(bar, bytes);
    dec_tma_1d(smem, gmem, bytes, bar, pol);
}
static __device__ __forceinline__ void dec_tma_1d_plain(
    void* smem, const void* gmem, u32 bytes, u64* bar) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(dec_smem_addr(smem)), "l"(gmem), "r"(bytes), "r"(dec_smem_addr(bar))
        : "memory");
}
static __device__ __forceinline__ void dec_tma_refill(
    u32* wt_dst, const u8* wt_src, u32 wt_bytes, u32* bt_dst, const u32* bt_src, u32 bt_bytes,
    bool need_bt, bool bt_tma, u64* bar, u64 pol, u32 tid) {
    prim::block_sync();
    if (need_bt && !bt_tma) {
        for (u32 i = tid; i < (bt_bytes >> 2u); i += DEC_THREADS) bt_dst[i] = bt_src[i];
        prim::block_sync();
    }
    if (tid == 0u) {
        u32 tx = wt_bytes + ((need_bt && bt_tma) ? bt_bytes : 0u);
        dec_mbar_expect_tx(bar, tx);
        dec_tma_1d(wt_dst, wt_src, wt_bytes, bar, pol);
        if (need_bt && bt_tma) dec_tma_1d_plain(bt_dst, bt_src, bt_bytes, bar);
    }
}
#endif

#if DEC_USE_REG_W || DEC_USE_REG12
static __device__ __forceinline__ u64 dec_reg_pol(bool evict) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return dec_tma_pol(evict);
#else
    (void)evict;
    return 0ull;
#endif
}
template <u32 WT_WORDS, bool PAIR_BT = false, typename StepFn>
static __device__ __forceinline__ void dec_down_reg_loop(
    const u32* bbase, u32 bstride, u32 n_c, bool compact, u32 tid,
    dec_down_smem<WT_WORDS>& sm, StepFn step) {
    if (n_c == 0u) return;
    u32 stride = compact ? 64u : 512u, n_v4 = compact ? 16u : 128u;
    u32 sh = compact ? 4u : 7u, mask = n_v4 - 1u;
    bool pre = n_c <= (compact ? 32u : 4u);
    u32 pair = PAIR_BT ? (tid >> sh) : 0u, sub = PAIR_BT ? (tid & mask) : tid;
    uint4 b4 = make_uint4(0u, 0u, 0u, 0u);
    if (pre) {
        u32 total_v4 = n_c * n_v4;
        for (u32 i = tid; i < total_v4; i += DEC_THREADS) {
            u32 ck = i >> sh, s = i & mask;
            reinterpret_cast<uint4*>(sm.k.btab[0] + ck * stride)[s] =
                reinterpret_cast<const uint4*>(bbase + u64(ck) * bstride)[s];
        }
        prim::block_sync();
    } else if (PAIR_BT ? (pair < 2u && pair < n_c) : (tid < n_v4)) {
        b4 = reinterpret_cast<const uint4*>(bbase + u64(pair) * bstride)[sub];
    }
    u32 bbuf = 0u;
    for (u32 ci = 0u; ci < n_c; ci++) {
        bool more = (ci + 1u < n_c);
        const u32* bt;
        if (pre) {
            bt = sm.k.btab[0] + ci * stride;
        } else if constexpr (PAIR_BT) {
            if ((ci & 1u) == 0u) {
                if (pair < 2u && ci + pair < n_c) {
                    reinterpret_cast<uint4*>(sm.k.btab[(bbuf << 1u) + pair])[sub] = b4;
                }
                prim::block_sync();
                if (pair < 2u && ci + 2u + pair < n_c) {
                    b4 = reinterpret_cast<const uint4*>(bbase + u64(ci + 2u + pair) * bstride)[sub];
                }
                bbuf ^= 1u;
            }
            bt = sm.k.btab[((bbuf ^ 1u) << 1u) + (ci & 1u)];
        } else {
            if (tid < n_v4) reinterpret_cast<uint4*>(sm.k.btab[bbuf])[tid] = b4;
            prim::block_sync();
            if (more && tid < n_v4) {
                b4 = reinterpret_cast<const uint4*>(bbase + u64(ci + 1u) * bstride)[tid];
            }
            bt = sm.k.btab[bbuf];
            bbuf ^= 1u;
        }
        step(more, bt);
    }
}
#endif

#if DEC_USE_REG_W
template <u32 K2>
static __device__ __forceinline__ const u8* dec_reg_wp(const u8* base, u32 j, u32 lane) {
    if constexpr (K2 == 4u) return base + (j << 6u) + ((lane >> 4u) << 9u) + ((lane & 15u) << 2u);
    else if constexpr (K2 == 6u) return base + j * 96u + (lane << 2u);
    else return base + (j << 7u) + (lane << 2u);
}
template <u32 K2>
static __device__ __forceinline__ void dec_reg_load4(const u8* wp, u32 lane, u64 pol, u32 raw[4]) {
    constexpr u32 STEP_U = (K2 == 6u) ? 768u : 1024u;
    if (K2 != 6u || lane < 24u) {
#pragma unroll
        for (u32 p = 0u; p < 4u; p++) raw[p] = dec_ld_w256(wp + p * STEP_U, pol);
    }
}
template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_reg_decode(u32 a, u32 b, const trellis::word_map& wm, u32 fa[4]) {
    if constexpr (trellis::e4m3_pair(BOOK) || BOOK == trellis::BOOK_PMUL1X_F16) {
        trellis::decode_pair_words<K2, BOOK>(a, b, 0u, wm, fa);
    } else {
        trellis::decode_words<K2 / 2u, BOOK>(a, b, wm, fa);
    }
}
template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_reg_chunk(
    const u8* wp, const u8* wp_nxt, bool has_nxt, u64 pol, const u32* btab, u32 lane,
    bool compact, const trellis::word_map& wm, u32 raw[4], float acc[1][4]) {
    if constexpr (K2 == 8u) {
        (void)wm;
        dec_reg_k4_chunk<BOOK>(wp, wp_nxt, has_nxt, pol, btab, lane, compact, raw, acc[0]);
        return;
    }
    const u32* pb = btab + ((compact ? (lane & 3u) : lane) << 1u);
    u32 b_step = compact ? 8u : 64u;
    if constexpr (K2 == 4u) {
#pragma unroll
        for (u32 p = 0u; p < 4u; p++) {
            u32 cur = raw[p];
            if (has_nxt) raw[p] = dec_ld_w256(wp_nxt + p * 1024u, pol);
            u32 fa[4];
            dec_reg_decode<4u, BOOK>(trellis::shfl_u32(cur, wm.i0), trellis::shfl_u32(cur, wm.i1), wm, fa);
            uint2 b0 = *reinterpret_cast<const uint2*>(pb); pb += b_step;
            u32 fb0[2] = {b0.x, b0.y};
            trellis::mma_m16n8k16(acc[0], fa, fb0);
            dec_reg_decode<4u, BOOK>(trellis::shfl_u32(cur, wm.i0 | 16u), trellis::shfl_u32(cur, wm.i1 | 16u), wm, fa);
            uint2 b1 = *reinterpret_cast<const uint2*>(pb); pb += b_step;
            u32 fb1[2] = {b1.x, b1.y};
            trellis::mma_m16n8k16(acc[0], fa, fb1);
        }
    } else {
        constexpr u32 STEP_U = (K2 == 6u) ? 768u : 1024u;
#pragma unroll
        for (u32 u = 0u; u < 8u; u++) {
            u32 cur = raw[u & 3u];
            if (K2 == 8u || lane < 24u) {
                if (u < 4u) raw[u] = dec_ld_w256(wp + (u + 4u) * STEP_U, pol);
                else if (has_nxt) raw[u & 3u] = dec_ld_w256(wp_nxt + (u - 4u) * STEP_U, pol);
            }
            u32 fa[4], a = trellis::shfl_u32(cur, wm.i0), b = (K2 == 8u) ? cur : trellis::shfl_u32(cur, wm.i1);
            dec_reg_decode<K2, BOOK>(a, b, wm, fa);
            uint2 b2 = *reinterpret_cast<const uint2*>(pb); pb += b_step;
            u32 fb[2] = {b2.x, b2.y};
            trellis::mma_m16n8k16(acc[0], fa, fb);
        }
    }
}
#if DEC_USE_REG8
template <u32 BOOK, u32 WT_WORDS>
static __device__ __forceinline__ void dec_down_reg8(
    const u8* base0, const u32* bbase, u64 sG, u32 bstride, u32 n_c, bool compact, bool keep_l2,
    bool early, u32 tid, u32 j, u32 lane, dec_down_smem<WT_WORDS>& sm, float acc0[1][4]) {
    const u8* wp = dec_reg_wp<8u>(base0, j, lane);
    u64 pol = dec_reg_pol(!dec_keep_l2(keep_l2));
    u32 raw_w[4];
    if (n_c > 0u) dec_reg_load4<8u>(wp, lane, pol, raw_w);
    if (early) TESSERA_PDL_WAIT();
    dec_down_reg_loop<WT_WORDS, true>(bbase, bstride, n_c, compact, tid, sm, [&](bool more, const u32* bt) {
        const u8* wn = wp + sG;
        dec_reg_k4_chunk<BOOK>(wp, wn, more, pol, bt, lane, compact, raw_w, acc0[0]);
        wp = wn;
    });
}
#endif
#endif

#if DEC_USE_REG12
static __device__ __forceinline__ uint2 dec_ld_w256_v2(const u8* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint2 out;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(out.x), "=r"(out.y) : "l"(p), "l"(pol));
    return out;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}
struct dec_reg12_map {
    u32 sx0, sy0, sc, sh;
    bool z_hi, swap_ab;
};
static __device__ __forceinline__ dec_reg12_map make_reg12_map(u32 lane) {
    u32 t = lane >> 2u, q = lane & 3u;
    u32 sx0 = 3u * t + ((q == 0u) ? 0u : ((q == 3u) ? 2u : 1u));
    u32 sy0 = (q == 0u) ? ((3u * t + 23u) % 24u)
                        : (3u * t + ((q == 1u) ? 0u : ((q == 2u) ? 1u : 2u)));
    u32 sc = (q == 0u) ? (3u * t) : ((q == 2u) ? (3u * t + 2u) : 0u);
    return {sx0, sy0, sc, (q & 1u) ? 6u : 22u, (lane % 3u) == 0u, (q & 2u) != 0u};
}
static __device__ __forceinline__ void dec_reg12_load3(
    const u8* wp, u32 lane, u64 pol, uint2 raw[3]) {
    if (lane < 24u) {
        raw[0] = dec_ld_w256_v2(wp + 0u, pol);
        raw[1] = dec_ld_w256_v2(wp + 1536u, pol);
        raw[2] = dec_ld_w256_v2(wp + 3072u, pol);
    }
}
template <u32 BOOK>
static __device__ __forceinline__ void dec_reg12_chunk(
    const u8* wp, const u8* wp_nxt, bool has_nxt, u64 pol, const u32* btab, u32 lane,
    bool compact, const dec_reg12_map& rm, uint2 raw[3], float acc[1][4]) {
    const u32* pb = btab + ((compact ? (lane & 3u) : lane) << 1u);
    u32 b_step = compact ? 8u : 64u;
    bool load_lane = (lane < 24u);
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) {
        uint2 cur = raw[u % 3u];
        if (load_lane) {
            if (u + 3u < 8u) raw[u % 3u] = dec_ld_w256_v2(wp + (u + 3u) * 1536u, pol);
            else if (has_nxt) raw[u % 3u] = dec_ld_w256_v2(wp_nxt + (u - 5u) * 1536u, pol);
        }
        u32 z = rm.z_hi ? cur.y : cur.x;
        u32 x0 = trellis::shfl_u32(cur.x, rm.sx0);
        u32 y0 = trellis::shfl_u32(cur.y, rm.sy0);
        u32 c = trellis::shfl_u32(z, rm.sc);
        u32 a = rm.swap_ab ? x0 : y0, b = rm.swap_ab ? y0 : x0;
        u32 hi = trellis::shf_l(b, a, rm.sh), lo = trellis::shf_l(c, b, rm.sh);
        u32 fa[4];
        fa[0] = trellis::decode_pair<BOOK>(hi >> 16u, (hi >> 10u) & 0xFFFFu);
        fa[2] = trellis::decode_pair<BOOK>((hi >> 4u) & 0xFFFFu, trellis::shf_l(lo, hi, 18u) >> 16u);
        fa[1] = trellis::decode_pair<BOOK>(trellis::shf_l(lo, hi, 24u) >> 16u,
                                           trellis::shf_l(lo, hi, 30u) >> 16u);
        fa[3] = trellis::decode_pair<BOOK>((lo >> 12u) & 0xFFFFu, (lo >> 6u) & 0xFFFFu);
        uint2 b2 = *reinterpret_cast<const uint2*>(pb);
        pb += b_step;
        u32 fb[2] = {b2.x, b2.y};
        trellis::mma_m16n8k16(acc[0], fa, fb);
    }
    uint2 t0 = raw[2];
    raw[2] = raw[1];
    raw[1] = raw[0];
    raw[0] = t0;
}
// K2=12 base0 is 16B-aligned. Offset j*192+lane*8 stays 8B-aligned.
template <u32 BOOK, u32 WT_WORDS>
static __device__ __forceinline__ void dec_down_reg12(
    const u8* base0, const u32* bbase, u64 sG, u32 bstride, u32 n_c, bool compact, bool keep_l2,
    bool early, u32 tid, u32 j, u32 lane, dec_down_smem<WT_WORDS>& sm, float acc0[1][4]) {
    const u8* wp = base0 + j * 192u + lane * 8u;
    u64 pol = dec_reg_pol(!dec_keep_l2(keep_l2));
    dec_reg12_map rm = make_reg12_map(lane);
    uint2 raw_w[3];
    if (n_c > 0u) dec_reg12_load3(wp, lane, pol, raw_w);
    if (early) TESSERA_PDL_WAIT();
    dec_down_reg_loop(bbase, bstride, n_c, compact, tid, sm, [&](bool more, const u32* bt) {
        const u8* wn = wp + sG;
        dec_reg12_chunk<BOOK>(wp, wn, more, pol, bt, lane, compact, rm, raw_w, acc0);
        wp = wn;
    });
}
#endif

template <u32 K2, u32 BOOK, bool COLD = false>
static __device__ __forceinline__ void dec_fc1_mma(
    const u32* wtiles, const u32* xb, u32 nb, u32 j, u32 lane, bool c_one,
    const trellis::word_map& wm, float acc[1][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    (void)nb;
    dec_mma_sm70<K2, BOOK>(wtiles, xb, j, lane, c_one, wm, acc);
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (K2 == 8u && BOOK != trellis::BOOK_Q7X) {
        (void)nb; (void)wm;
        if constexpr (COLD) dec_mma_k4_cold<BOOK>(wtiles, xb, j, lane, c_one, acc[0]);
        else dec_mma_k4<BOOK>(wtiles, xb, j, lane, c_one, acc[0]);
        return;
    }
#endif
    if (c_one) dec_mma_compact<K2, BOOK>(wtiles, xb, j, lane, wm, acc);
    else trellis::blk_mma_b<K2, BOOK, 1u>(wtiles, xb, nb * 512u, j, wm, acc);
#endif
}

template <u32 K2, u32 BOOK, bool COLD = false>
static __device__ __forceinline__ void dec_down_mma(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, bool grouped,
    const trellis::word_map& wm, float acc[1][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    dec_mma_sm70<K2, BOOK>(wtiles, grouped ? (btab + (lane << 1u)) : btab, j, lane, !grouped, wm, acc);
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (K2 == 8u && BOOK != trellis::BOOK_Q7X) {
        (void)wm;
        const u32* xb = grouped ? (btab + (lane << 1u)) : btab;
        if constexpr (COLD) dec_mma_k4_cold<BOOK>(wtiles, xb, j, lane, !grouped, acc[0]);
        else dec_mma_k4<BOOK>(wtiles, xb, j, lane, !grouped, acc[0]);
        return;
    }
#endif
    if (grouped) trellis::blk_mma_b<K2, BOOK, 1u>(wtiles, btab + (lane << 1u), 512u, j, wm, acc);
    else dec_mma_compact<K2, BOOK>(wtiles, btab, j, lane, wm, acc);
#endif
}

#if DEC_USE_TMA
template <u32 K2, u32 BOOK, bool DUAL, u32 WT_WORDS>
static __device__ __forceinline__ void dec_down_tma(
    const u8* base0, const u8* base1, const u32* bbase, u64 sG, u32 bstride, u32 n_c, u32 n_v4,
    bool has1, bool compact, bool keep_l2, bool early, u32 tid, u32 j, u32 lane,
    const trellis::word_map& wm, dec_down_smem<WT_WORDS>& sm, float acc0[1][4], float acc1[1][4]) {
    constexpr u32 TILE_BYTES = 64u * trellis::tile_bytes_b<K2, BOOK>;
    bool aln = ((reinterpret_cast<u64>(base0) | sG) & 15ull) == 0ull &&
               (!(DUAL && has1) || (reinterpret_cast<u64>(base1) & 15ull) == 0ull);
    u64 pol = dec_tma_pol(!dec_keep_l2(keep_l2));
    if (aln && n_c > 0u && tid == 0u) {
        dec_tma_init2(sm.k.mbar);
        dec_tma_issue(sm.k.wtiles[0], base0, TILE_BYTES, &sm.k.mbar[0], pol);
        if (DUAL && has1) {
            dec_tma_issue(sm.k.wtiles[1], base1, TILE_BYTES, &sm.k.mbar[1], pol);
        } else if (n_c > 1u) {
            dec_tma_issue(sm.k.wtiles[1], base0 + sG, TILE_BYTES, &sm.k.mbar[1], pol);
        }
    }
    if (early) TESSERA_PDL_WAIT();
    if (n_c == 0u) return;
    bool preload_bt = compact && n_c <= 16u;
    if (!aln) {
        for (u32 ci = 0u; ci < n_c; ci++) {
            if (ci > 0u) prim::block_sync();
            dec_load_unaligned_smem<K2, BOOK>(base0 + u64(ci) * sG, tid, TILE_BYTES >> 2u, sm.k.wtiles[0]);
            if (tid < n_v4) {
                reinterpret_cast<uint4*>(sm.k.btab[0])[tid] =
                    reinterpret_cast<const uint4*>(bbase + u64(ci) * bstride)[tid];
            }
            prim::block_sync();
            dec_down_mma<K2, BOOK, true>(sm.k.wtiles[0], sm.k.btab[0], j, lane, !compact, wm, acc0);
            if constexpr (DUAL) {
                if (has1) {
                    dec_load_unaligned_smem<K2, BOOK>(base1 + u64(ci) * sG, tid, TILE_BYTES >> 2u, sm.k.wtiles[1]);
                    prim::block_sync();
                    dec_down_mma<K2, BOOK, true>(sm.k.wtiles[1], sm.k.btab[0], j, lane, !compact, wm, acc1);
                }
            }
        }
        return;
    }
    if (preload_bt) {
        u32 total_v4 = n_c * 16u;
        if (tid < total_v4) {
            u32 ck = tid >> 4u, sub = tid & 15u;
            reinterpret_cast<uint4*>(sm.k.btab[0] + ck * 64u)[sub] =
                reinterpret_cast<const uint4*>(bbase + u64(ck) * bstride)[sub];
        }
    } else {
        if (tid < n_v4) {
            reinterpret_cast<uint4*>(sm.k.btab[0])[tid] =
                reinterpret_cast<const uint4*>(bbase)[tid];
        }
        if (n_c > 1u && tid >= 128u && (tid - 128u) < n_v4) {
            u32 sub = tid - 128u;
            reinterpret_cast<uint4*>(sm.k.btab[1])[sub] =
                reinterpret_cast<const uint4*>(bbase + u64(bstride))[sub];
        }
    }
    u32 bt_bytes = compact ? 256u : 2048u;
    bool btab_tma_ok = !preload_bt && ((reinterpret_cast<u64>(bbase) & 15ull) == 0ull);
    prim::block_sync();
    u32 ph0 = 0u, ph1 = 0u, bbuf = 0u;
    if constexpr (DUAL) {
        if (has1) {
            for (u32 ci = 0u; ci < n_c; ci++) {
                bool more = (ci + 1u < n_c);
                const u32* xb = preload_bt ? (sm.k.btab[0] + ci * 64u) : sm.k.btab[bbuf];
                dec_mbar_wait(&sm.k.mbar[0], ph0);
                dec_down_mma<K2, BOOK>(sm.k.wtiles[0], xb, j, lane, !compact, wm, acc0);
                if (more) {
                    prim::block_sync();
                    if (tid == 0u) {
                        dec_tma_issue(sm.k.wtiles[0], base0 + u64(ci + 1u) * sG, TILE_BYTES,
                                      &sm.k.mbar[0], pol);
                    }
                }
                dec_mbar_wait(&sm.k.mbar[1], ph0);
                dec_down_mma<K2, BOOK>(sm.k.wtiles[1], xb, j, lane, !compact, wm, acc1);
                if (more) {
                    dec_tma_refill(
                        sm.k.wtiles[1], base1 + u64(ci + 1u) * sG, TILE_BYTES, sm.k.btab[bbuf],
                        bbase + u64(ci + 2u) * bstride, bt_bytes, !preload_bt && (ci + 2u < n_c),
                        btab_tma_ok, &sm.k.mbar[1], pol, tid);
                }
                ph0 ^= 1u; bbuf ^= 1u;
            }
            return;
        }
    }
    const u8* w_nxt = base0 + 2ull * sG;
    const u32* b_nxt = bbase + 2ull * bstride;
    for (u32 ci = 0u; ci < n_c; ci++) {
        u32 ph = (bbuf == 0u) ? ph0 : ph1;
        dec_mbar_wait(&sm.k.mbar[bbuf], ph);
        if (bbuf == 0u) ph0 ^= 1u; else ph1 ^= 1u;
        const u32* xb = preload_bt ? (sm.k.btab[0] + ci * 64u) : sm.k.btab[bbuf];
        dec_down_mma<K2, BOOK>(sm.k.wtiles[bbuf], xb, j, lane, !compact, wm, acc0);
        if (ci + 2u < n_c) {
            dec_tma_refill(
                sm.k.wtiles[bbuf], w_nxt, TILE_BYTES, sm.k.btab[bbuf],
                b_nxt, bt_bytes, !preload_bt, btab_tma_ok,
                &sm.k.mbar[bbuf], pol, tid);
            w_nxt += sG;
            b_nxt += bstride;
        }
        bbuf ^= 1u;
    }
}
#endif  // DEC_USE_TMA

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

static __device__ __forceinline__ void dec_store4(void* dst, u64 off, const float v[4], bool bf16) {
    if (bf16) *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(dst) + off) =
        make_uint2(prim::to_bf16x2(v[0], v[1]), prim::to_bf16x2(v[2], v[3]));
    else *reinterpret_cast<float4*>(reinterpret_cast<float*>(dst) + off) = make_float4(v[0], v[1], v[2], v[3]);
}

static __device__ __forceinline__ float4 dec_load_pick4(const void* pick_buf, u64 off, bool y_bf16) {
    if (y_bf16) {
        uint2 b2;
        asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(b2.x), "=r"(b2.y)
                     : "l"(reinterpret_cast<const u16*>(pick_buf) + off));
        return make_float4(prim::from_bf16(u16(b2.x)), prim::from_bf16(u16(b2.x >> 16u)),
                           prim::from_bf16(u16(b2.y)), prim::from_bf16(u16(b2.y >> 16u)));
    }
    return trellis::ld_cg_f4(reinterpret_cast<const float*>(pick_buf) + off);
}

static __device__ __noinline__ void dec_fixed_mix_reduce(
    const void* pick_buf, const void* wts, float* out, u32 out_dim, u32 k_top, u32 flags,
    u32 ob, u32 tok, u32 lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.acquire.gpu;" ::: "memory");
#else
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#endif
    u32 base = (ob << 7u) + (lane << 2u), base_rid = tok * k_top;
    bool w_bf16 = (flags & DEC_W_BF16) != 0u, y_bf16 = (flags & DEC_DOWN_Y_BF16) != 0u;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto ld_w = [&](u32 r_i) {
        return w_bf16 ? prim::from_bf16(__ldg(reinterpret_cast<const u16*>(wts) + r_i))
                      : __ldg(reinterpret_cast<const float*>(wts) + r_i);
    };
    u32 ki = 0u;
    for (; ki + 3u < k_top; ki += 4u) {
        u32 r0 = base_rid + ki;
        float w[4]; float4 p[4];
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            w[q] = ld_w(r0 + q);
            p[q] = dec_load_pick4(pick_buf, u64(r0 + q) * out_dim + base, y_bf16);
        }
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            s[0] = fmaf(p[q].x, w[q], s[0]); s[1] = fmaf(p[q].y, w[q], s[1]);
            s[2] = fmaf(p[q].z, w[q], s[2]); s[3] = fmaf(p[q].w, w[q], s[3]);
        }
    }
    for (; ki < k_top; ki++) {
        u32 r_i = base_rid + ki;
        float wt = ld_w(r_i);
        float4 p = dec_load_pick4(pick_buf, u64(r_i) * out_dim + base, y_bf16);
        s[0] = fmaf(p.x, wt, s[0]); s[1] = fmaf(p.y, wt, s[1]);
        s[2] = fmaf(p.z, wt, s[2]); s[3] = fmaf(p.w, wt, s[3]);
    }
    dec_store4(out, u64(tok) * out_dim + base, s, (flags & DEC_OUT_BF16) != 0u);
}

static __device__ __forceinline__ void dec_fixed_mix_arrive(
    const void* pick_buf, const void* wts, float* out, u32* cnt, u32 out_dim, u32 k_top,
    u32 flags, u32 ob, u32 rid, u32 lane) {
    __syncwarp();
    u32 tok = rid / k_top, last = 0u;
    if (lane == 0u) {
        u32 cidx = tok * (out_dim >> 7u) + ob, old;
        asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(cnt + cidx) : "memory");
        last = (old + 1u == k_top) ? 1u : 0u;
        if (last) prim::store_relaxed_gpu(cnt + cidx, 0u);
    }
    if (__shfl_sync(0xFFFFFFFFu, last, 0) != 0u)
        dec_fixed_mix_reduce(pick_buf, wts, out, out_dim, k_top, flags, ob, tok, lane);
}

template <bool DUAL>
static __device__ __forceinline__ void dec_zero_off(
    const u32* meta, const void* wts, float* out, void* pick_buf, u32* cnt, u32 total_rows,
    u32 out_dim, u32 count, u32 k_top, u32 first, u32 flags) {
    u32 ob0 = DUAL ? (blockIdx.x << 1u) : blockIdx.x, slot = blockIdx.y, n_ob = out_dim >> 7u;
    if ((flags & (DEC_NO_MIX | DEC_FIXED_MIX)) == 0u || ob0 >= n_ob) return;
    u32 nr = 1u;
    const u32* rids = nullptr;
    if ((flags & DEC_GROUPED) != 0u) {
        if (slot >= meta[0]) return;
        u32 max_t = min(total_rows, (total_rows >> 3u) + count + 1u);
        const u32* td = meta + 1u + 3u * slot;
        if (td[0] < count) return;
        rids = meta + 1u + 3u * max_t + td[1];
        nr = td[2];
    } else {
        if (slot >= total_rows) return;
        u32 raw = meta[slot];
        if (raw >= first && raw - first < count) return;
    }
    if ((flags & DEC_FIXED_MIX) != 0u) {
        u32 j = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
        if (j < nr) {
            u32 rid = rids != nullptr ? rids[j] : slot, n_pass = (DUAL && ob0 + 1u < n_ob) ? 2u : 1u;
            bool y_bf16 = (flags & DEC_DOWN_Y_BF16) != 0u;
            float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (u32 p = 0u; p < n_pass; p++) {
                u32 ob = ob0 + p;
                dec_store4(pick_buf, u64(rid) * out_dim + (ob << 7u) + (lane << 2u), z, y_bf16);
                dec_fixed_mix_arrive(pick_buf, wts, out, cnt, out_dim, k_top, flags, ob, rid, lane);
            }
        }
        return;
    }
    u32 cols = (DUAL && ob0 + 1u < n_ob) ? 256u : 128u;
    bool bf16 = (flags & DEC_OUT_BF16) != 0u;
    if ((flags & DEC_DOWN_COMPACT_ONE) != 0u && (reinterpret_cast<u64>(out) & 15ull) == 0ull &&
        (out_dim & 7u) == 0u) {
        u32 vpr = bf16 ? (cols >> 3u) : (cols >> 2u);
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (u32 i = threadIdx.x; i < nr * vpr; i += DEC_THREADS) {
            u32 r = i / vpr, v = i - r * vpr, rid = rids != nullptr ? rids[r] : slot;
            u64 off = (u64(rid) * out_dim + (ob0 << 7u)) >> (bf16 ? 3u : 2u);
            reinterpret_cast<uint4*>(out)[off + v] = z;
        }
        return;
    }
    for (u32 i = threadIdx.x; i < nr * cols; i += DEC_THREADS) {
        u32 rid = rids != nullptr ? rids[i / cols] : slot;
        u64 off = u64(rid) * out_dim + (ob0 << 7u) + i % cols;
        if (bf16) reinterpret_cast<u16*>(out)[off] = 0u;
        else out[off] = 0.0f;
    }
}

template <u32 K2, u32 BOOK, u32 WT_WORDS, bool PRELOAD>
static __device__ __forceinline__ void dec_down_par(
    const u8* base0, const u32* bbase, u64 sG, u32 bstride, u32 blk_chunks, u32 chunks, u32 n_v4,
    bool hi, u32 ltid, bool aln_p, bool compact, bool early, u32 j, u32 lane,
    const trellis::word_map& wm, dec_down_smem<WT_WORDS>& sm, float acc0[1][4]) {
    constexpr u32 S = DEC_WIDE_PAR ? 2u : 1u, STEP = 2u * S;
    constexpr bool EVICT = DEC_EVICT_CONST;
    u32 nw[S][trellis::blk_regs_b<K2, BOOK>];
    uint4 bv[PRELOAD ? 1u : S];
    const u8* gb = base0 + (hi ? sG : 0ull);
#pragma unroll
    for (u32 q = 0u; q < S; q++) trellis::blk_load_b<K2, BOOK, EVICT>(gb + u64(2u * q) * sG, ltid, aln_p, nw[q]);
    if (early) TESSERA_PDL_WAIT();
    if constexpr (PRELOAD) {
        u32 ck = threadIdx.x >> 4u, sub = threadIdx.x & 15u;
        if (ck < chunks) {
            reinterpret_cast<uint4*>(sm.k.btab[0] + ck * 64u)[sub] =
                reinterpret_cast<const uint4*>(bbase + u64(ck) * bstride)[sub];
        }
    } else {
#pragma unroll
        for (u32 q = 0u; q < S; q++) {
            bv[q] = (ltid < n_v4)
                ? reinterpret_cast<const uint4*>(bbase + u64(2u * q + u32(hi)) * bstride)[ltid]
                : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    u32 bbuf = 0u;
    for (u32 c = 0u; c < blk_chunks; c += STEP) {
        u32* w0 = sm.k.wtiles[bbuf];
        u32* b0 = sm.k.btab[bbuf];
#pragma unroll
        for (u32 q = 0u; q < S; q++) {
            trellis::blk_store_b<K2, BOOK>(nw[q], ltid, w0 + (2u * q + u32(hi)) * WT_WORDS);
            if constexpr (!PRELOAD) {
                if (ltid < n_v4) reinterpret_cast<uint4*>(b0 + (2u * q + u32(hi)) * 512u)[ltid] = bv[q];
            }
        }
        prim::block_sync();
        if (c + STEP < blk_chunks) {
            gb += u64(STEP) * sG;
#pragma unroll
            for (u32 q = 0u; q < S; q++) {
                trellis::blk_load_b<K2, BOOK, EVICT>(gb + u64(2u * q) * sG, ltid, aln_p, nw[q]);
                if constexpr (!PRELOAD) {
                    if (ltid < n_v4) {
                        bv[q] = reinterpret_cast<const uint4*>(
                            bbase + u64(c + STEP + 2u * q + u32(hi)) * bstride)[ltid];
                    }
                }
            }
        }
#pragma unroll
        for (u32 m = 0u; m < STEP; m++) {
            if constexpr (PRELOAD) {
                dec_mma_compact<K2, BOOK>(w0 + m * WT_WORDS, sm.k.btab[0] + (c + m) * 64u, j, lane, wm, acc0);
            } else {
                dec_down_mma<K2, BOOK>(w0 + m * WT_WORDS, b0 + m * 512u, j, lane, !compact, wm, acc0);
            }
        }
        bbuf ^= 1u;
    }
}
#endif

#endif  // TESSERA_CUDA
#endif  // TESSERA_MOE_DECODE_COMMON_CUH
