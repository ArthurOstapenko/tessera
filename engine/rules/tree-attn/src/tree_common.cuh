// Shared device helpers for tree-topology attention, indexing, and KV compaction.

#include <tessera/1/core>

#define TREE_MLA_THREADS 256
#define TREE_MLA_MIN_BLOCKS 2
#define TREE_MLA64_THREADS 512
#define TREE_MLA64_MIN_BLOCKS 1
#define TREE_GQA_THREADS 128
#define TREE_GQA_MIN_BLOCKS 2
#define TREE_RED_THREADS 256
#define TREE_RED_MIN_BLOCKS 2
#define TREE_IDX_THREADS 128
#define TREE_IDX_MIN_BLOCKS 2
#define TREE_CAUSAL_THREADS 256
#define TREE_CAUSAL_MIN_BLOCKS 2
#define TREE_COMPACT_THREADS 64
#define TREE_COMPACT_MIN_BLOCKS 2
#define TREE_COMPACT_MAX_ROWS 64

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

TESSERA_FN float tree_neg_inf() { return __int_as_float(0xFF800000u); }

TESSERA_FN float tree_bf16_to_f32(u16 b) { return __uint_as_float(u32(b) << 16u); }

TESSERA_FN u16 tree_f32_to_bf16(float x) {
    u32 u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return u16((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return u16(u >> 16u);
}

TESSERA_FN float tree_e4m3_to_f32(u8 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    u32 h;
    u16 pair = u16(b);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(pair));
    float r;
    u16 lo = u16(h & 0xFFFFu);
    asm("{.reg .b16 t; mov.b16 t, %1; cvt.f32.f16 %0, t;}" : "=f"(r) : "h"(lo));
    return r;
#else
    u32 s = (u32(b) >> 7u) << 31u;
    u32 e = (u32(b) >> 3u) & 0xFu;
    u32 m = u32(b) & 0x7u;
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        float v = float(m) * (1.0f / 512.0f);
        return (s != 0u) ? -v : v;
    }
    if (e == 15u && m == 7u) return __uint_as_float(s | 0x7FC00000u);
    u32 f = s | ((e + 120u) << 23u) | (m << 20u);
    return __uint_as_float(f);
#endif
}

TESSERA_FN float tree_load_f32_or_bf16(const void* p, u64 idx, u32 is_bf16) {
    if (is_bf16 != 0u) return tree_bf16_to_f32(static_cast<const u16*>(p)[idx]);
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN void tree_store_f32_or_bf16(void* p, u64 idx, float v, u32 is_bf16) {
    if (is_bf16 != 0u) {
        static_cast<u16*>(p)[idx] = tree_f32_to_bf16(v);
    } else {
        static_cast<float*>(p)[idx] = v;
    }
}

// KV_FMT: 0 = FP8 E4M3, 1 = BF16, 2 = F32.
template <u32 KV_FMT>
TESSERA_FN float tree_load_kv(const void* p, u64 idx) {
    if constexpr (KV_FMT == 0u) {
        return tree_e4m3_to_f32(static_cast<const u8*>(p)[idx]);
    } else if constexpr (KV_FMT == 1u) {
        return tree_bf16_to_f32(static_cast<const u16*>(p)[idx]);
    } else {
        return static_cast<const float*>(p)[idx];
    }
}

TESSERA_FN void tree_meta_load(const u32* meta, u32 row, u32& base, u64& anc_mask) {
    u64 off = u64(row) * 3ull;
    base = meta[off];
    u64 lo = u64(meta[off + 1ull]);
    u64 hi = u64(meta[off + 2ull]);
    anc_mask = lo | (hi << 32u);
}

TESSERA_FN bool tree_key_visible(u32 key, u32 from, u32 keys, u32 base, u64 anc_mask) {
    if (key < from || key >= keys) return false;
    if (key < base) return true;
    u32 off = key - base;
    return (off < 64u) && (((anc_mask >> off) & 1ull) != 0ull);
}

TESSERA_FN u64 tree_kv_row_tier(
    const u32* pt, u32 slot, u32 pos, u32 ctx, u32 sh, bool& is_host) {
    if (sh == 0u) {
        is_host = false;
        return u64(slot) * u64(ctx) + u64(pos);
    }
    if (sh == 32u) {
        is_host = false;
        return u64(slot) * u64(ctx) + u64(pos % ctx);
    }
    u32 entry = pt[u64(slot) * u64(ctx) + u64(pos >> sh)];
    is_host = (entry >> 30u) != 0u;
    return (u64(entry & 0x3FFFFFFFu) << sh) | u64(pos & ((1u << sh) - 1u));
}

TESSERA_FN const void* tree_tier_ptr(const void* dev, const void* host, bool is_host) {
    return (is_host && host != nullptr) ? host : dev;
}

TESSERA_FN u8* tree_tier_ptr_mut(u8* dev, u8* host, bool is_host) {
    return (is_host && host != nullptr) ? host : dev;
}

TESSERA_FN void tree_split_bounds(u32 total, u32 splits, u32 split, u32& p_begin, u32& p_end) {
    u32 chunk = (total / splits) + u32((total % splits) != 0u);
    u64 beg = u64(split) * u64(chunk);
    u64 end = beg + u64(chunk);
    if (beg > u64(total)) beg = u64(total);
    if (end > u64(total)) end = u64(total);
    p_begin = u32(beg);
    p_end = u32(end);
}

TESSERA_FN float tree_safe_exp_diff(float x, float m_max) {
    if (x == m_max) return 1.0f;
    return expf(x - m_max);
}

// Updates online softmax safely on extreme logits.
TESSERA_FN bool tree_softmax_step(float score, float& m, float& l, float& alpha, float& w) {
    if (score == tree_neg_inf()) return false;
    float m_new = fmaxf(m, score);
    alpha = (m > tree_neg_inf()) ? tree_safe_exp_diff(m, m_new) : 0.0f;
    w = tree_safe_exp_diff(score, m_new);
    l = fmaf(l, alpha, w);
    m = m_new;
    return true;
}

TESSERA_FN float tree_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16u);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8u);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4u);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2u);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1u);
    return v;
}

}  // namespace

#endif
