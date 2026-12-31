// Grouped-Q multi-row Tensor-Core tree GQA attention (sm_80+).

#include "tree_common.cuh"

#if defined(TESSERA_CUDA)

#define TREE_GQA_TC_THREADS 128
#ifndef TREE_GQA_TC_MIN_BLOCKS
#define TREE_GQA_TC_MIN_BLOCKS 2
#endif
#ifndef TREE_GQA_MX8
#define TREE_GQA_MX8 1
#endif

namespace {

constexpr u32 GQA_TC_THREADS = 128u;
constexpr u32 GQA_TC_BM = 64u;
constexpr float GQA_LOG2E = 1.4426950408889634074f;
constexpr float GQA_LN2 = 0.69314718055994530942f;

struct GqaTcArgs {
    const void* q;
    const void* k;
    const void* v;
    const void* k_host;
    const void* v_host;
    const u32* ids;
    const u32* slots;
    const u32* positions;
    const void* sinks;
    const u32* tree_meta;
    void* out;
    float scale;
    u32 rows, keys, context, heads, kv_heads, picks, from_list, back_win, splits;
    const u32* page_table;
    u32 page_shift, sink_mode, q_bf16, sink_bf16, y_bf16;
};

template <u32 N_PTRS>
struct GqaSlotMeta {
    u32 num_slots;
    u32 list_masks[4];
    u32 f_from, f_base, f_anc_lo, f_anc_hi;
    u32 uniq_slot[GQA_TC_BM];
    u32 u_lo[GQA_TC_BM];
    u32 u_hi[GQA_TC_BM];
    u64 kv_off[N_PTRS];
};

template <u32 D, u32 BN, bool Q_IN_SMEM>
struct alignas(16) GqaBf16Smem {
    static constexpr u32 N_BUF = Q_IN_SMEM ? 1u : 2u;
    static constexpr u32 N_PTRS = Q_IN_SMEM ? 16u : 128u;
    u16 k[N_BUF][BN][D];
    u16 v[N_BUF][BN][D];
    u16 q[Q_IN_SMEM ? GQA_TC_BM : 1u][Q_IN_SMEM ? D : 8u];
    GqaSlotMeta<N_PTRS> meta;
};

template <u32 D>
struct alignas(16) GqaMx8Smem {
    static constexpr u32 N_PTRS = 128u;
    u8 k[2][32][D];
    u8 v[2][32][D];
    u32 qa[(D == 256u) ? 7u : 1u][4][(D == 256u) ? GQA_TC_THREADS : 1u];
    GqaSlotMeta<N_PTRS> meta;
};

static_assert(sizeof(GqaBf16Smem<64u, 32u, false>) <= 18432u, "gqa bf16 d64 smem");
static_assert(sizeof(GqaBf16Smem<128u, 32u, false>) <= 34816u, "gqa bf16 d128 smem");
static_assert(sizeof(GqaBf16Smem<256u, 16u, true>) <= 50112u, "gqa bf16 d256 smem");
static_assert(sizeof(GqaMx8Smem<64u>) <= 10240u, "gqa mx8 d64 smem");
static_assert(sizeof(GqaMx8Smem<128u>) <= 18432u, "gqa mx8 d128 smem");
static_assert(sizeof(GqaMx8Smem<256u>) <= 49152u, "gqa mx8 d256 smem");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

TESSERA_FN u32 gqa_swz_b16(u32 row, u32 c8) { return c8 ^ (row & 7u); }

template <u32 D>
TESSERA_FN u32 gqa_swz_b8(u32 row, u32 c16) {
    if constexpr (D == 64u) return c16 ^ ((row >> 1u) & 3u);
    return c16 ^ (row & 7u);
}

TESSERA_FN void gqa_cp16(void* dst, const void* src, u32 bytes) {
    u32 a = u32(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(a), "l"(src), "r"(bytes) : "memory");
}

TESSERA_FN void gqa_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
TESSERA_FN void gqa_cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

struct GqaQueryInfo {
    bool valid;
    u32 row, h, slot, from, base;
    u64 anc;
    float m, l;
};

TESSERA_FN void gqa_init_query(
    const GqaTcArgs& a, u32 kvh, u32 group, u32 qt, u32 row_fixed, u32 qi, GqaQueryInfo& q) {
    q.m = tree_neg_inf();
    q.l = 0.0f;
    if (a.from_list != 0u) {
        u32 hoff = qt * GQA_TC_BM + qi;
        q.valid = hoff < group;
        q.row = row_fixed;
        q.h = kvh * group + hoff;
    } else {
        u32 flat = qt * GQA_TC_BM + qi;
        q.valid = flat < a.rows * group;
        q.row = q.valid ? (flat / group) : 0u;
        q.h = q.valid ? (kvh * group + (flat % group)) : 0u;
    }
    if (!q.valid) {
        q.slot = 0xFFFFFFFFu; q.from = 0u; q.base = 0u; q.anc = 0ull;
        return;
    }
    q.slot = a.slots[q.row];
    u32 pos = a.positions[q.row];
    q.from = (a.back_win < 0xFFFFFFFFu && pos > a.back_win) ? (pos - a.back_win) : 0u;
    tree_meta_load(a.tree_meta, q.row, q.base, q.anc);
    if (a.sink_mode != 0u && blockIdx.y == 0u) {
        u64 s_idx = (a.sink_mode == 2u) ? (u64(q.row) * u64(a.heads) + u64(q.h)) : u64(q.h);
        float sv = tree_load_f32_or_bf16(a.sinks, s_idx, a.sink_bf16);
        if (sv > tree_neg_inf()) {
            q.m = sv * GQA_LOG2E;
            q.l = 1.0f;
        }
    }
}

template <u32 N_PTRS>
TESSERA_FN void gqa_build_slots(
    const GqaTcArgs& a, u32 group, u32 qt, u32 row_fixed, GqaSlotMeta<N_PTRS>& meta) {
    if (a.from_list != 0u) {
        meta.num_slots = 1u;
        meta.uniq_slot[0] = a.slots[row_fixed];
        meta.u_lo[0] = 0u; meta.u_hi[0] = a.picks;
        u32 pos = a.positions[row_fixed];
        meta.f_from = (a.back_win < 0xFFFFFFFFu && pos > a.back_win) ? (pos - a.back_win) : 0u;
        u64 fa = 0ull;
        tree_meta_load(a.tree_meta, row_fixed, meta.f_base, fa);
        meta.f_anc_lo = u32(fa); meta.f_anc_hi = u32(fa >> 32u);
        return;
    }
    u32 total_q = a.rows * group;
    u32 f0 = qt * GQA_TC_BM;
    u32 f1 = f0 + GQA_TC_BM - 1u;
    if (f1 >= total_q) f1 = total_q - 1u;
    u32 r0 = f0 / group;
    u32 r1 = f1 / group;
    u32 ns = 0u;
    for (u32 r = r0; r <= r1; r++) {
        u32 sl = a.slots[r];
        u32 pos = a.positions[r];
        u32 from = (a.back_win < 0xFFFFFFFFu && pos > a.back_win) ? (pos - a.back_win) : 0u;
        u32 base = 0u;
        u64 anc = 0ull;
        tree_meta_load(a.tree_meta, r, base, anc);
        u32 hi = (base <= 0xFFFFFFBFu && base + 64u < a.keys) ? (base + 64u) : a.keys;
        u32 found = ns;
        for (u32 u = 0u; u < ns; u++) {
            if (meta.uniq_slot[u] == sl) {
                found = u;
                break;
            }
        }
        if (found == ns) {
            meta.uniq_slot[ns] = sl; meta.u_lo[ns] = from; meta.u_hi[ns] = hi;
            ns++;
        } else {
            if (from < meta.u_lo[found]) meta.u_lo[found] = from;
            if (hi > meta.u_hi[found]) meta.u_hi[found] = hi;
        }
    }
    meta.num_slots = ns;
}

template <u32 BN, u32 N_PTRS, u32 ROW_BYTES>
TESSERA_FN void gqa_resolve_batch(
    const GqaTcArgs& a, u32 kvh, u32 cur_slot, u32 u_lo, u32 row_fixed, u32 p0, u32 p_end, u32 tid,
    GqaSlotMeta<N_PTRS>& meta) {
    constexpr u32 RESOLVE_T = (N_PTRS < 32u) ? 32u : N_PTRS;
    if (tid < RESOLVE_T) {
        bool valid = false;
        u32 cand = 0xFFFFFFFFu;
        if (tid < N_PTRS && p0 + tid < p_end) {
            if (a.from_list != 0u) {
                cand = a.ids[u64(row_fixed) * u64(a.picks) + u64(p0 + tid)];
                u64 fa = u64(meta.f_anc_lo) | (u64(meta.f_anc_hi) << 32u);
                valid = tree_key_visible(cand, meta.f_from, a.keys, meta.f_base, fa);
            } else {
                cand = u_lo + p0 + tid;
                valid = cand < a.keys;
            }
        }
        if (tid < N_PTRS) {
            u64 raw = 2ull;
            if (valid) {
                bool is_host = false;
                u64 kv_row = tree_kv_row_tier(
                    a.page_table, cur_slot, cand, a.context, a.page_shift, is_host);
                u64 off = (kv_row * u64(a.kv_heads) + u64(kvh)) * u64(ROW_BYTES);
                raw = off | u64(is_host);
            }
            meta.kv_off[tid] = raw;
        }
        u32 bm = __ballot_sync(0xFFFFFFFFu, valid);
        if ((tid & 31u) == 0u) {
            if constexpr (BN == 32u) {
                meta.list_masks[tid >> 5u] = bm;
            } else if constexpr (N_PTRS == 16u) {
                meta.list_masks[0] = bm & 0xFFFFu;
            } else {
                u32 bt = (tid >> 5u) << 1u;
                meta.list_masks[bt] = bm & 0xFFFFu;
                meta.list_masks[bt + 1u] = bm >> 16u;
            }
        }
    }
}

template <u32 BN>
TESSERA_FN u32 gqa_row_mask(
    const GqaTcArgs& a, const GqaQueryInfo& q, u32 cur_slot, u32 u_lo, u32 p0, u32 p_end,
    u32 list_mask) {
    if (!q.valid || q.slot != cur_slot) return 0u;
    if (a.from_list != 0u) return list_mask;
    u32 rem = p_end - p0;
    u32 n = (rem < BN) ? rem : BN;
    u32 c0 = u_lo + p0;
    if (c0 >= a.keys) return 0u;
    u32 avail = a.keys - c0;
    u32 hi_b = (avail < n) ? avail : n;
    u32 lo_b = (q.from > c0) ? (q.from - c0) : 0u;
    if (lo_b >= hi_b) return 0u;
    u32 win = ((hi_b == 32u) ? 0xFFFFFFFFu : ((1u << hi_b) - 1u)) & (~((1u << lo_b) - 1u));
    if (c0 < q.base && (q.base - c0) >= hi_b) return win;
    u32 pre_b = (q.base > c0) ? (q.base - c0) : 0u;
    u32 pre_mask = (pre_b == 0u) ? 0u : ((1u << pre_b) - 1u);
    u32 tree_mask = 0u;
    if (c0 >= q.base) {
        u32 sh = c0 - q.base;
        if (sh < 64u) tree_mask = u32(q.anc >> sh);
    } else {
        tree_mask = u32(q.anc) << pre_b;
    }
    return win & (pre_mask | tree_mask);
}

template <u32 KV_FMT, u32 D, u32 BN, bool DEV_ONLY>
TESSERA_FN void gqa_stage_b16_one(
    const void* dev_base, const void* host_base, const u64* offs, u16 dst[BN][D], u32 tid) {
    if constexpr (KV_FMT == 1u) {
        constexpr u32 C8 = D >> 3u;
        constexpr u32 TOTAL = BN * C8;
#pragma unroll
        for (u32 idx = tid; idx < TOTAL; idx += GQA_TC_THREADS) {
            u32 r = idx / C8;
            u32 c = idx - r * C8;
            u64 raw = offs[r];
            bool is_host = !DEV_ONLY && ((raw & 1ull) != 0ull);
            const u8* base = static_cast<const u8*>(
                DEV_ONLY ? dev_base : tree_tier_ptr(dev_base, host_base, is_host));
            const u16* src = reinterpret_cast<const u16*>(base + (raw & ~3ull)) + (c << 3u);
            u16* d = &dst[r][gqa_swz_b16(r, c) << 3u];
            if (is_host && host_base != nullptr) {
                *reinterpret_cast<uint4*>(d) = *reinterpret_cast<const uint4*>(src);
            } else {
                gqa_cp16(d, src, ((raw & 2ull) == 0ull) ? 16u : 0u);
            }
        }
    } else {
        constexpr u32 C16 = D >> 4u;
        constexpr u32 TOTAL = BN * C16;
#pragma unroll
        for (u32 idx = tid; idx < TOTAL; idx += GQA_TC_THREADS) {
            u32 r = idx / C16;
            u32 c = idx - r * C16;
            u64 raw = offs[r];
            u32* d0 = reinterpret_cast<u32*>(&dst[r][gqa_swz_b16(r, c << 1u) << 3u]);
            u32* d1 = reinterpret_cast<u32*>(&dst[r][gqa_swz_b16(r, (c << 1u) + 1u) << 3u]);
            if ((raw & 2ull) == 0ull) {
                bool is_host = !DEV_ONLY && ((raw & 1ull) != 0ull);
                const u8* base = static_cast<const u8*>(
                    DEV_ONLY ? dev_base : tree_tier_ptr(dev_base, host_base, is_host));
                if constexpr (KV_FMT == 3u) {
                    const u8* gp = base + (raw & ~3ull) + u64(c) * 9ull;
                    uint4 v0, v1;
                    tree_unpack_nvfp4_f16x16(gp, !(is_host && host_base != nullptr), v0, v1);
                    *reinterpret_cast<uint4*>(d0) = v0;
                    *reinterpret_cast<uint4*>(d1) = v1;
                } else {
                    const uint4* sp =
                        reinterpret_cast<const uint4*>(base + (raw & ~3ull) + (c << 4u));
                    uint4 pb = (is_host && host_base != nullptr) ? *sp : __ldg(sp);
                    *reinterpret_cast<uint4*>(d0) = make_uint4(
                        mma::e4m3x2_to_f16x2(u16(pb.x)), mma::e4m3x2_to_f16x2(u16(pb.x >> 16u)),
                        mma::e4m3x2_to_f16x2(u16(pb.y)), mma::e4m3x2_to_f16x2(u16(pb.y >> 16u)));
                    *reinterpret_cast<uint4*>(d1) = make_uint4(
                        mma::e4m3x2_to_f16x2(u16(pb.z)), mma::e4m3x2_to_f16x2(u16(pb.z >> 16u)),
                        mma::e4m3x2_to_f16x2(u16(pb.w)), mma::e4m3x2_to_f16x2(u16(pb.w >> 16u)));
                }
            } else {
                *reinterpret_cast<uint4*>(d0) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(d1) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

template <u32 D, bool INTERLEAVED>
TESSERA_FN void gqa_store_out(
    const GqaTcArgs& a, const GqaQueryInfo& q0, const GqaQueryInfo& q1, float o[D >> 3u][4],
    u32 t) {
    constexpr u32 NT = D >> 3u;
    auto write_one = [&](const GqaQueryInfo& q, bool hi_row) {
        if (!q.valid) return;
        if (a.splits == 1u) {
            float inv_l = (q.l > 0.0f) ? (1.0f / q.l) : 0.0f;
            u64 ob = (u64(q.row) * u64(a.heads) + u64(q.h)) * u64(D);
            if constexpr (INTERLEAVED) {
#pragma unroll
                for (u32 nt = 0u; nt < NT; nt += 2u) {
                    u32 c = nt * 8u + t * 4u, b = hi_row ? 2u : 0u;
                    tree_store_vec4(
                        a.out, ob + u64(c), o[nt][b] * inv_l, o[nt + 1u][b] * inv_l,
                        o[nt][b + 1u] * inv_l, o[nt + 1u][b + 1u] * inv_l, a.y_bf16);
                }
            } else {
#pragma unroll
                for (u32 nt = 0u; nt < NT; nt++) {
                    u32 c = nt * 8u + t * 2u, b = hi_row ? 2u : 0u;
                    tree_store_vec2(
                        a.out, ob + u64(c), o[nt][b] * inv_l, o[nt][b + 1u] * inv_l, a.y_bf16);
                }
            }
        } else {
            float* part = static_cast<float*>(a.out);
            u64 pb = ((u64(q.row) * u64(a.heads) + u64(q.h)) * u64(a.splits) + u64(blockIdx.y)) *
                     u64(D + 2u);
            u32 b = hi_row ? 2u : 0u;
            if constexpr (INTERLEAVED) {
#pragma unroll
                for (u32 nt = 0u; nt < NT; nt += 2u) {
                    u32 c = nt * 8u + t * 4u;
                    *reinterpret_cast<float2*>(part + pb + u64(c)) =
                        make_float2(o[nt][b], o[nt + 1u][b]);
                    *reinterpret_cast<float2*>(part + pb + u64(c) + 2ull) =
                        make_float2(o[nt][b + 1u], o[nt + 1u][b + 1u]);
                }
            } else {
#pragma unroll
                for (u32 nt = 0u; nt < NT; nt++) {
                    u32 c = nt * 8u + t * 2u;
                    *reinterpret_cast<float2*>(part + pb + u64(c)) =
                        make_float2(o[nt][b], o[nt][b + 1u]);
                }
            }
            if (t == 0u) {
                part[pb + u64(D)] = (q.m > tree_neg_inf()) ? (q.m * GQA_LN2) : tree_neg_inf();
                part[pb + u64(D) + 1ull] = q.l;
            }
        }
    };
    write_one(q0, false);
    write_one(q1, true);
}

template <u32 NT_N>
TESSERA_FN void gqa_online_softmax(
    float s[NT_N][4], u32 rm0, u32 rm1, float scale2, u32 t, GqaQueryInfo& q0, GqaQueryInfo& q1,
    float& corr0, float& corr1, float& pmax0, float& pmax1) {
    constexpr u32 FULL_MASK = (NT_N == 4u) ? 0xFFFFFFFFu : 0xFFFFu;
    auto ex = [](float x, float mn) { return (x == mn) ? 1.0f : tree_exp2(x - mn); };
    float neg_inf = tree_neg_inf(), tm0 = neg_inf, tm1 = neg_inf;
    bool all_on = ((rm0 & rm1) == FULL_MASK);
    if (all_on) {
#pragma unroll
        for (u32 ni = 0u; ni < NT_N; ni++) {
            s[ni][0] *= scale2; s[ni][1] *= scale2; s[ni][2] *= scale2; s[ni][3] *= scale2;
            tm0 = fmaxf(tm0, fmaxf(s[ni][0], s[ni][1]));
            tm1 = fmaxf(tm1, fmaxf(s[ni][2], s[ni][3]));
        }
    } else {
#pragma unroll
        for (u32 ni = 0u; ni < NT_N; ni++) {
            u32 k0 = ni * 8u + t * 2u;
            s[ni][0] = ((rm0 >> k0) & 1u) ? (s[ni][0] * scale2) : neg_inf;
            s[ni][1] = ((rm0 >> (k0 + 1u)) & 1u) ? (s[ni][1] * scale2) : neg_inf;
            s[ni][2] = ((rm1 >> k0) & 1u) ? (s[ni][2] * scale2) : neg_inf;
            s[ni][3] = ((rm1 >> (k0 + 1u)) & 1u) ? (s[ni][3] * scale2) : neg_inf;
            tm0 = fmaxf(tm0, fmaxf(s[ni][0], s[ni][1]));
            tm1 = fmaxf(tm1, fmaxf(s[ni][2], s[ni][3]));
        }
    }
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1u, 4));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2u, 4));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1u, 4));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2u, 4));

    bool act0 = (rm0 != 0u) && (tm0 > neg_inf), act1 = (rm1 != 0u) && (tm1 > neg_inf);
    float mn0 = act0 ? fmaxf(q0.m, tm0) : q0.m, mn1 = act1 ? fmaxf(q1.m, tm1) : q1.m;
    corr0 = act0 ? ((q0.m > neg_inf) ? ex(q0.m, mn0) : 0.0f) : 1.0f;
    corr1 = act1 ? ((q1.m > neg_inf) ? ex(q1.m, mn1) : 0.0f) : 1.0f;
    pmax0 = act0 ? ex(tm0, mn0) : 0.0f;
    pmax1 = act1 ? ex(tm1, mn1) : 0.0f;

    float ps0 = 0.0f, ps1 = 0.0f;
    if (all_on && act0 && act1) {
#pragma unroll
        for (u32 ni = 0u; ni < NT_N; ni++) {
            float e0 = ex(s[ni][0], mn0), e1 = ex(s[ni][1], mn0);
            float e2 = ex(s[ni][2], mn1), e3 = ex(s[ni][3], mn1);
            s[ni][0] = e0; s[ni][1] = e1; s[ni][2] = e2; s[ni][3] = e3;
            ps0 += e0 + e1; ps1 += e2 + e3;
        }
    } else {
#pragma unroll
        for (u32 ni = 0u; ni < NT_N; ni++) {
            u32 k0 = ni * 8u + t * 2u;
            float e0 = (act0 && ((rm0 >> k0) & 1u)) ? ex(s[ni][0], mn0) : 0.0f;
            float e1 = (act0 && ((rm0 >> (k0 + 1u)) & 1u)) ? ex(s[ni][1], mn0) : 0.0f;
            float e2 = (act1 && ((rm1 >> k0) & 1u)) ? ex(s[ni][2], mn1) : 0.0f;
            float e3 = (act1 && ((rm1 >> (k0 + 1u)) & 1u)) ? ex(s[ni][3], mn1) : 0.0f;
            s[ni][0] = e0; s[ni][1] = e1; s[ni][2] = e2; s[ni][3] = e3;
            ps0 += e0 + e1; ps1 += e2 + e3;
        }
    }
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1u, 4);
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2u, 4);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1u, 4);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2u, 4);
    if (act0) { q0.l = fmaf(q0.l, corr0, ps0); q0.m = mn0; }
    if (act1) { q1.l = fmaf(q1.l, corr1, ps1); q1.m = mn1; }
}

template <u32 N_PTRS>
TESSERA_FN bool gqa_cta_setup(
    const GqaTcArgs& a, GqaSlotMeta<N_PTRS>& meta, u32& group, u32& kvh, u32& qt, u32& row_fixed,
    GqaQueryInfo& q0, GqaQueryInfo& q1) {
    group = a.heads / a.kv_heads;
    kvh = 0u;
    qt = 0u;
    row_fixed = 0u;
    if (a.from_list != 0u) {
        u32 qpr = (group + GQA_TC_BM - 1u) / GQA_TC_BM;
        qt = blockIdx.x % qpr;
        u32 tmp = blockIdx.x / qpr;
        kvh = tmp % a.kv_heads;
        row_fixed = tmp / a.kv_heads;
        if (row_fixed >= a.rows || blockIdx.y >= a.splits) { TESSERA_PDL_GO(); return false; }
    } else {
        u32 q_tiles = (a.rows * group + GQA_TC_BM - 1u) / GQA_TC_BM;
        qt = blockIdx.x % q_tiles;
        kvh = blockIdx.x / q_tiles;
        if (kvh >= a.kv_heads || blockIdx.y >= a.splits) { TESSERA_PDL_GO(); return false; }
    }
    u32 tid = threadIdx.x, warp = tid >> 5u, g = (tid & 31u) >> 2u;
    TESSERA_PDL_WAIT();
    if (tid == 0u) gqa_build_slots(a, group, qt, row_fixed, meta);
    gqa_init_query(a, kvh, group, qt, row_fixed, warp * 16u + g, q0);
    gqa_init_query(a, kvh, group, qt, row_fixed, warp * 16u + g + 8u, q1);
    return true;
}

template <
    u32 D, u32 BN, u32 N_BUF, u32 N_PTRS, u32 ROW_BYTES, bool WAIT_CP, bool INTERLEAVED,
    typename StageK, typename StageV, typename StageKv, typename QkMma, typename PvMma>
TESSERA_FN void tree_gqa_tc_loop(
    const GqaTcArgs& a, GqaSlotMeta<N_PTRS>& meta, u32 kvh, u32 row_fixed,
    GqaQueryInfo& q0, GqaQueryInfo& q1,
    StageK&& stage_k, StageV&& stage_v, StageKv&& stage_kv, QkMma&& qk_mma, PvMma&& pv_mma) {
    constexpr u32 NT_N = BN >> 3u;
    constexpr u32 NT_D = D >> 3u;
    constexpr u32 N_TILES = N_PTRS / BN;
    u32 tid = threadIdx.x, t = tid & 3u;
    float o[NT_D][4] = {};
    float scale2 = a.scale * GQA_LOG2E;
    auto rescale_o = [&](float c0, float c1) {
        if (__any_sync(0xFFFFFFFFu, c0 != 1.0f || c1 != 1.0f)) {
#pragma unroll
            for (u32 nt = 0u; nt < NT_D; nt++) {
                o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1;
            }
        }
    };

    for (u32 us = 0u; us < meta.num_slots; us++) {
        u32 cur_slot = meta.uniq_slot[us];
        u32 u_lo = meta.u_lo[us], u_hi = meta.u_hi[us];
        u32 total = (u_hi > u_lo) ? (u_hi - u_lo) : 0u;
        u32 p_begin = 0u, p_end = 0u;
        tree_split_bounds(total, a.splits, blockIdx.y, p_begin, p_end);
        if (p_begin >= p_end) continue;

        bool warp_act = __any_sync(
            0xFFFFFFFFu, (q0.valid && q0.slot == cur_slot) || (q1.valid && q1.slot == cur_slot));

        gqa_resolve_batch<BN, N_PTRS, ROW_BYTES>(
            a, kvh, cur_slot, u_lo, row_fixed, p_begin, p_end, tid, meta);
        prim::block_sync();

        if constexpr (N_BUF == 2u) {
            stage_kv(0u, 0u);
            u32 bi = 0u;
            for (u32 p0 = p_begin; p0 < p_end; p0 += BN) {
                bool has_next = (p0 + BN < p_end);
                u32 cur = bi & 1u;
                u32 nxt = cur ^ 1u;
                u32 nbi = (bi + 1u) & (N_TILES - 1u);
                u32 list_mask = meta.list_masks[bi];
                if constexpr (WAIT_CP) gqa_cp_wait0();
                prim::block_sync();

                if (has_next) {
                    if (nbi == 0u) {
                        gqa_resolve_batch<BN, N_PTRS, ROW_BYTES>(
                            a, kvh, cur_slot, u_lo, row_fixed, p0 + BN, p_end, tid, meta);
                        prim::block_sync();
                    }
                    stage_kv(nxt, nbi * BN);
                }

                if (a.from_list != 0u && list_mask == 0u) {
                    bi = nbi;
                    continue;
                }

                if (warp_act) {
                    u32 rm0 = gqa_row_mask<BN>(a, q0, cur_slot, u_lo, p0, p_end, list_mask);
                    u32 rm1 = gqa_row_mask<BN>(a, q1, cur_slot, u_lo, p0, p_end, list_mask);
                    bool tile_act = __any_sync(0xFFFFFFFFu, (rm0 | rm1) != 0u);
                    if (tile_act) {
                        float s[NT_N][4] = {};
                        qk_mma(cur, s);
                        float corr0 = 1.0f, corr1 = 1.0f, pmax0 = 0.0f, pmax1 = 0.0f;
                        gqa_online_softmax<NT_N>(
                            s, rm0, rm1, scale2, t, q0, q1, corr0, corr1, pmax0, pmax1);
                        rescale_o(corr0, corr1);
                        pv_mma(cur, s, pmax0, pmax1, o);
                    }
                }
                bi = nbi;
            }
        } else {
            stage_k(0u);
            u32 bi = 0u;
            for (u32 p0 = p_begin; p0 < p_end; p0 += BN) {
                bool has_next = (p0 + BN < p_end);
                u32 nbi = (bi + 1u) & (N_TILES - 1u);
                u32 list_mask = meta.list_masks[bi];
                if constexpr (WAIT_CP) gqa_cp_wait0();
                prim::block_sync();
                bool skip_all = (a.from_list != 0u && list_mask == 0u);
                if (!skip_all) stage_v(bi * BN);

                float s[NT_N][4] = {};
                u32 rm0 = 0u, rm1 = 0u;
                bool tile_act = false;
                float corr0 = 1.0f, corr1 = 1.0f, pmax0 = 0.0f, pmax1 = 0.0f;
                if (!skip_all && warp_act) {
                    rm0 = gqa_row_mask<BN>(a, q0, cur_slot, u_lo, p0, p_end, list_mask);
                    rm1 = gqa_row_mask<BN>(a, q1, cur_slot, u_lo, p0, p_end, list_mask);
                    tile_act = __any_sync(0xFFFFFFFFu, (rm0 | rm1) != 0u);
                    if (tile_act) {
                        qk_mma(0u, s);
                        gqa_online_softmax<NT_N>(
                            s, rm0, rm1, scale2, t, q0, q1, corr0, corr1, pmax0, pmax1);
                    }
                }
                if constexpr (WAIT_CP) {
                    if (!skip_all) gqa_cp_wait0();
                }
                prim::block_sync();

                if (has_next) {
                    if (nbi == 0u) {
                        gqa_resolve_batch<BN, N_PTRS, ROW_BYTES>(
                            a, kvh, cur_slot, u_lo, row_fixed, p0 + BN, p_end, tid, meta);
                        prim::block_sync();
                    }
                    stage_k(nbi * BN);
                }

                if (tile_act) {
                    rescale_o(corr0, corr1);
                    pv_mma(0u, s, pmax0, pmax1, o);
                }
                bi = nbi;
            }
        }
        if (meta.num_slots > 1u) prim::block_sync();
    }

    TESSERA_PDL_GO();
    gqa_store_out<D, INTERLEAVED>(a, q0, q1, o, t);
}

template <u32 KV_FMT, u32 D, u32 BN, bool Q_IN_SMEM>
TESSERA_FN void tree_gqa_bf16_body(const GqaTcArgs& a, GqaBf16Smem<D, BN, Q_IN_SMEM>& sm) {
    constexpr bool USE_BF16 = (KV_FMT == 1u);
    constexpr u32 ROW_BYTES = (KV_FMT == 3u) ? ((D >> 4u) * 9u) : (D * (USE_BF16 ? 2u : 1u));
    static_assert((ROW_BYTES & 3u) == 0u, "gqa kv row bytes must align 4");
    constexpr u32 K_STEPS = D >> 4u;
    constexpr u32 NT_N = BN >> 3u;
    constexpr u32 NT_D = D >> 3u;

    u32 group, kvh, qt, row_fixed;
    GqaQueryInfo q0, q1;
    if (!gqa_cta_setup(a, sm.meta, group, kvh, qt, row_fixed, q0, q1)) return;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, t = lane & 3u;
    u32 q_reg[Q_IN_SMEM ? 1u : K_STEPS][4];
    if constexpr (Q_IN_SMEM) {
        constexpr u32 C8 = D >> 3u;
        for (u32 idx = tid; idx < GQA_TC_BM * C8; idx += GQA_TC_THREADS) {
            u32 qi = idx / C8, c = idx - qi * C8;
            u32 qrow = 0u, qh = 0u;
            bool ok = false;
            if (a.from_list != 0u) {
                u32 ho = qt * GQA_TC_BM + qi;
                ok = ho < group;
                qrow = row_fixed;
                qh = kvh * group + ho;
            } else {
                u32 fl = qt * GQA_TC_BM + qi;
                ok = fl < a.rows * group;
                qrow = ok ? (fl / group) : 0u;
                qh = ok ? (kvh * group + (fl % group)) : 0u;
            }
            u32* d = reinterpret_cast<u32*>(&sm.q[qi][gqa_swz_b16(qi, c) << 3u]);
            if (ok) {
                u64 qb = (u64(qrow) * u64(a.heads) + u64(qh)) * u64(D) + u64(c << 3u);
                d[0] = tree_load_q2<USE_BF16>(a.q, qb, a.q_bf16);
                d[1] = tree_load_q2<USE_BF16>(a.q, qb + 2ull, a.q_bf16);
                d[2] = tree_load_q2<USE_BF16>(a.q, qb + 4ull, a.q_bf16);
                d[3] = tree_load_q2<USE_BF16>(a.q, qb + 6ull, a.q_bf16);
            } else {
                *reinterpret_cast<uint4*>(d) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        u64 qb0 = (u64(q0.row) * u64(a.heads) + u64(q0.h)) * u64(D);
        u64 qb1 = (u64(q1.row) * u64(a.heads) + u64(q1.h)) * u64(D);
#pragma unroll
        for (u32 ks = 0u; ks < K_STEPS; ks++) {
            u64 c0 = u64((ks << 4u) + (t << 1u));
            q_reg[ks][0] = q0.valid ? tree_load_q2<USE_BF16>(a.q, qb0 + c0, a.q_bf16) : 0u;
            q_reg[ks][1] = q1.valid ? tree_load_q2<USE_BF16>(a.q, qb1 + c0, a.q_bf16) : 0u;
            q_reg[ks][2] = q0.valid ? tree_load_q2<USE_BF16>(a.q, qb0 + c0 + 8ull, a.q_bf16) : 0u;
            q_reg[ks][3] = q1.valid ? tree_load_q2<USE_BF16>(a.q, qb1 + c0 + 8ull, a.q_bf16) : 0u;
        }
    }
    prim::block_sync();

    bool dev_only = (a.k_host == nullptr) && (a.v_host == nullptr);
    auto stage_one = [&](const void* dev_b, const void* host_b, u32 off_idx, u16 dst[BN][D]) {
        if (dev_only) {
            gqa_stage_b16_one<KV_FMT, D, BN, true>(dev_b, host_b, sm.meta.kv_off + off_idx, dst, tid);
        } else {
            gqa_stage_b16_one<KV_FMT, D, BN, false>(dev_b, host_b, sm.meta.kv_off + off_idx, dst, tid);
        }
    };
    u32 krow = (lane & 7u) + ((lane >> 4u) << 3u), kcol_bit = (lane >> 3u) & 1u;
    u32 vrow = lane & 15u, vcol_bit = lane >> 4u;
    u32 qrow_ld = warp * 16u + (lane & 15u), qcol_bit = lane >> 4u;

    using SM = GqaBf16Smem<D, BN, Q_IN_SMEM>;
    tree_gqa_tc_loop<D, BN, SM::N_BUF, SM::N_PTRS, ROW_BYTES, USE_BF16, false>(
        a, sm.meta, kvh, row_fixed, q0, q1,
        [&](u32 off_idx) {
            stage_one(a.k, a.k_host, off_idx, sm.k[0]);
            if constexpr (USE_BF16) gqa_cp_commit();
        },
        [&](u32 off_idx) {
            stage_one(a.v, a.v_host, off_idx, sm.v[0]);
            if constexpr (USE_BF16) gqa_cp_commit();
        },
        [&](u32 buf, u32 off_idx) {
            stage_one(a.k, a.k_host, off_idx, sm.k[buf]);
            stage_one(a.v, a.v_host, off_idx, sm.v[buf]);
            if constexpr (USE_BF16) gqa_cp_commit();
        },
        [&](u32 buf, float s[NT_N][4]) {
#pragma unroll
            for (u32 ks = 0u; ks < K_STEPS; ks++) {
                u32 qa[4];
                if constexpr (Q_IN_SMEM) {
                    u32 qc = gqa_swz_b16(qrow_ld, (ks << 1u) + qcol_bit);
                    tree_ldm_x4(qa, &sm.q[qrow_ld][qc << 3u]);
                } else {
                    qa[0] = q_reg[ks][0];
                    qa[1] = q_reg[ks][1];
                    qa[2] = q_reg[ks][2];
                    qa[3] = q_reg[ks][3];
                }
#pragma unroll
                for (u32 nb = 0u; nb < NT_N; nb += 2u) {
                    u32 kr = (nb << 3u) + krow;
                    u32 kc = gqa_swz_b16(kr, (ks << 1u) + kcol_bit);
                    u32 kb[4];
                    tree_ldm_x4(kb, &sm.k[buf][kr][kc << 3u]);
                    u32 b0[2] = {kb[0], kb[1]};
                    u32 b1[2] = {kb[2], kb[3]};
                    tree_mma16<USE_BF16>(s[nb], qa, b0);
                    tree_mma16<USE_BF16>(s[nb + 1u], qa, b1);
                }
            }
        },
        [&](u32 buf, const float s[NT_N][4], float, float, float o[NT_D][4]) {
#pragma unroll
            for (u32 ks = 0u; ks < (BN >> 4u); ks++) {
                u32 pa[4] = {
                    tree_pack2<USE_BF16>(s[ks * 2u][0], s[ks * 2u][1]),
                    tree_pack2<USE_BF16>(s[ks * 2u][2], s[ks * 2u][3]),
                    tree_pack2<USE_BF16>(s[ks * 2u + 1u][0], s[ks * 2u + 1u][1]),
                    tree_pack2<USE_BF16>(s[ks * 2u + 1u][2], s[ks * 2u + 1u][3]),
                };
                u32 vr = (ks << 4u) + vrow;
#pragma unroll
                for (u32 nt = 0u; nt < NT_D; nt += 2u) {
                    u32 vc = gqa_swz_b16(vr, nt + vcol_bit);
                    u32 vb[4];
                    tree_ldm_x4_t(vb, &sm.v[buf][vr][vc << 3u]);
                    u32 b0[2] = {vb[0], vb[1]};
                    u32 b1[2] = {vb[2], vb[3]};
                    tree_mma16<USE_BF16>(o[nt], pa, b0);
                    tree_mma16<USE_BF16>(o[nt + 1u], pa, b1);
                }
            }
        });
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

template <u32 D, bool DEV_ONLY>
TESSERA_FN void gqa_stage_b8_kv(
    const GqaTcArgs& a, const u64* offs, u8 dk[32][D], u8 dv[32][D], u32 tid) {
    constexpr u32 C16 = D >> 4u;
    constexpr u32 TOTAL = 32u * C16;
#pragma unroll
    for (u32 idx = tid; idx < TOTAL; idx += GQA_TC_THREADS) {
        u32 r = idx / C16;
        u32 c = idx - r * C16;
        u64 raw = offs[r];
        bool is_host = !DEV_ONLY && ((raw & 1ull) != 0ull);
        u64 byte_off = (raw & ~3ull) + u64(c << 4u);
        const u8* ksrc = static_cast<const u8*>(
            DEV_ONLY ? a.k : tree_tier_ptr(a.k, a.k_host, is_host)) + byte_off;
        const u8* vsrc = static_cast<const u8*>(
            DEV_ONLY ? a.v : tree_tier_ptr(a.v, a.v_host, is_host)) + byte_off;
        u32 sw = gqa_swz_b8<D>(r, c) << 4u;
        u8* kd = &dk[r][sw];
        u8* vd = &dv[r][sw];
        if (is_host && a.k_host != nullptr) {
            *reinterpret_cast<uint4*>(kd) = *reinterpret_cast<const uint4*>(ksrc);
        } else {
            gqa_cp16(kd, ksrc, ((raw & 2ull) == 0ull) ? 16u : 0u);
        }
        if (is_host && a.v_host != nullptr) {
            *reinterpret_cast<uint4*>(vd) = *reinterpret_cast<const uint4*>(vsrc);
        } else {
            gqa_cp16(vd, vsrc, ((raw & 2ull) == 0ull) ? 16u : 0u);
        }
    }
    gqa_cp_commit();
}

template <u32 D>
TESSERA_FN void tree_gqa_mx8_body(const GqaTcArgs& a, GqaMx8Smem<D>& sm) {
    constexpr u32 K_STEPS = D >> 5u;
    constexpr u32 NT_D = D >> 3u;

    u32 group, kvh, qt, row_fixed;
    GqaQueryInfo q0, q1;
    if (!gqa_cta_setup(a, sm.meta, group, kvh, qt, row_fixed, q0, q1)) return;

    u32 tid = threadIdx.x, lane = tid & 31u, t = lane & 3u;
    constexpr bool QA_SMEM = (D == 256u);
    u32 qa[QA_SMEM ? 1u : K_STEPS][4];
    u32 q_sa0 = 0u, q_sa1 = 0u;
    u64 qb0 = (u64(q0.row) * u64(a.heads) + u64(q0.h)) * u64(D);
    u64 qb1 = (u64(q1.row) * u64(a.heads) + u64(q1.h)) * u64(D);
    float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (u32 s = 0u; s < K_STEPS; s++) {
        u64 off = u64((s << 5u) + (t << 2u));
        float4 a0 = q0.valid ? tree_load_q4(a.q, qb0 + off, a.q_bf16) : z4;
        float4 b0 = q0.valid ? tree_load_q4(a.q, qb0 + off + 16ull, a.q_bf16) : z4;
        float4 a1 = q1.valid ? tree_load_q4(a.q, qb1 + off, a.q_bf16) : z4;
        float4 b1 = q1.valid ? tree_load_q4(a.q, qb1 + off + 16ull, a.q_bf16) : z4;
        float inv0, inv1;
        u32 sc0 = tree_mx_scale4(a0, b0, inv0);
        u32 sc1 = tree_mx_scale4(a1, b1, inv1);
        u32 sc = ((lane & 1u) ? sc1 : sc0) & 0xFFu;
        if (s < 4u) q_sa0 |= sc << (s << 3u);
        else q_sa1 |= sc << ((s - 4u) << 3u);
        u32 p0 = tree_pack4_fp8(a0, inv0);
        u32 p1 = tree_pack4_fp8(a1, inv1);
        u32 p2 = tree_pack4_fp8(b0, inv0);
        u32 p3 = tree_pack4_fp8(b1, inv1);
        if constexpr (QA_SMEM) {
            if (s == 0u) {
                qa[0][0] = p0; qa[0][1] = p1; qa[0][2] = p2; qa[0][3] = p3;
            } else {
                sm.qa[s - 1u][0][tid] = p0; sm.qa[s - 1u][1][tid] = p1;
                sm.qa[s - 1u][2][tid] = p2; sm.qa[s - 1u][3][tid] = p3;
            }
        } else {
            qa[s][0] = p0; qa[s][1] = p1; qa[s][2] = p2; qa[s][3] = p3;
        }
    }
    prim::block_sync();

    bool dev_only = (a.k_host == nullptr) && (a.v_host == nullptr);
    u32 krow = ((lane >> 4u) << 3u) + (lane & 7u), kcol_bit = (lane >> 3u) & 1u;

    using SM = GqaMx8Smem<D>;
    tree_gqa_tc_loop<D, 32u, 2u, SM::N_PTRS, D, true, true>(
        a, sm.meta, kvh, row_fixed, q0, q1,
        [&](u32) {},
        [&](u32) {},
        [&](u32 buf, u32 off_idx) {
            if (dev_only) gqa_stage_b8_kv<D, true>(a, sm.meta.kv_off + off_idx, sm.k[buf], sm.v[buf], tid);
            else gqa_stage_b8_kv<D, false>(a, sm.meta.kv_off + off_idx, sm.k[buf], sm.v[buf], tid);
        },
        [&](u32 buf, float s[4][4]) {
#pragma unroll
            for (u32 ks = 0u; ks < K_STEPS; ks++) {
                u32 sa = (ks < 4u) ? q_sa0 : q_sa1;
                u16 bid_a = u16(ks & 3u);
                u32 qcur[4];
                if constexpr (QA_SMEM) {
                    if (ks == 0u) {
                        qcur[0] = qa[0][0]; qcur[1] = qa[0][1];
                        qcur[2] = qa[0][2]; qcur[3] = qa[0][3];
                    } else {
                        qcur[0] = sm.qa[ks - 1u][0][tid]; qcur[1] = sm.qa[ks - 1u][1][tid];
                        qcur[2] = sm.qa[ks - 1u][2][tid]; qcur[3] = sm.qa[ks - 1u][3][tid];
                    }
                } else {
                    qcur[0] = qa[ks][0]; qcur[1] = qa[ks][1];
                    qcur[2] = qa[ks][2]; qcur[3] = qa[ks][3];
                }
#pragma unroll
                for (u32 nb = 0u; nb < 4u; nb += 2u) {
                    u32 kr = (nb << 3u) + krow;
                    u32 kc = gqa_swz_b8<D>(kr, (ks << 1u) + kcol_bit);
                    u32 kb[4];
                    tree_ldm_x4(kb, &sm.k[buf][kr][kc << 4u]);
                    u32 b0[2] = {kb[0], kb[1]};
                    u32 b1[2] = {kb[2], kb[3]};
                    mma::mma_mx8(s[nb], qcur, b0, sa, 127u, bid_a);
                    mma::mma_mx8(s[nb + 1u], qcur, b1, sa, 127u, bid_a);
                }
            }
        },
        [&](u32 buf, const float s[4][4], float pmax0, float pmax1, float o[NT_D][4]) {
            float inv_p0, inv_p1;
            u32 sc0 = mma::mx_scale(pmax0, inv_p0);
            u32 sc1 = mma::mx_scale(pmax1, inv_p1);
            u32 p_sa = ((lane & 1u) ? sc1 : sc0) * 0x01010101u;
            auto pack_p = [&](float a0, float a1, float b0, float b1, float inv) -> u32 {
                return u32(mma::f2_e4m3x2(a0 * inv, a1 * inv)) |
                       (u32(mma::f2_e4m3x2(b0 * inv, b1 * inv)) << 16u);
            };
            u32 pa[4] = {
                pack_p(s[0][0], s[0][1], s[1][0], s[1][1], inv_p0),
                pack_p(s[0][2], s[0][3], s[1][2], s[1][3], inv_p1),
                pack_p(s[2][0], s[2][1], s[3][0], s[3][1], inv_p0),
                pack_p(s[2][2], s[2][3], s[3][2], s[3][3], inv_p1),
            };
            auto pv_step = [&](u32 nt, const u32 raw[4]) {
                u32 even[2] = {tree_prmt(raw[0], raw[1], 0x6420u),
                               tree_prmt(raw[2], raw[3], 0x6420u)};
                u32 odd[2] = {tree_prmt(raw[0], raw[1], 0x7531u),
                              tree_prmt(raw[2], raw[3], 0x7531u)};
                mma::mma_mx8(o[nt], pa, even, p_sa, 127u);
                mma::mma_mx8(o[nt + 1u], pa, odd, p_sa, 127u);
            };
            if constexpr (D < 256u) {
                u32 raw[4], raw_n[4];
                tree_ldm_x4_t(raw, &sm.v[buf][lane][gqa_swz_b8<D>(lane, 0u) << 4u]);
#pragma unroll
                for (u32 nt = 0u; nt < NT_D; nt += 2u) {
                    if (nt + 2u < NT_D) {
                        u32 vc_n = gqa_swz_b8<D>(lane, (nt + 2u) >> 1u);
                        tree_ldm_x4_t(raw_n, &sm.v[buf][lane][vc_n << 4u]);
                    }
                    pv_step(nt, raw);
                    if (nt + 2u < NT_D) {
                        raw[0] = raw_n[0]; raw[1] = raw_n[1];
                        raw[2] = raw_n[2]; raw[3] = raw_n[3];
                    }
                }
            } else {
#pragma unroll
                for (u32 nt = 0u; nt < NT_D; nt += 2u) {
                    u32 raw[4];
                    tree_ldm_x4_t(raw, &sm.v[buf][lane][gqa_swz_b8<D>(lane, nt >> 1u) << 4u]);
                    pv_step(nt, raw);
                }
            }
        });
}

#endif  // __CUDA_ARCH__ >= 1200

#endif  // __CUDA_ARCH__ >= 800

}  // namespace

#define GQA_TC_ARGS                                                                                \
    extern __shared__ u8 raw_smem[];                                                               \
    GqaTcArgs args = {q, k, v, k_host, v_host, ids, slots, positions, sinks, tree_meta, out,       \
                      scale, rows, keys, context, heads, kv_heads, picks, from_list, back_win,     \
                      splits, page_table, page_shift, sink_mode, q_bf16, sink_bf16, y_bf16};
#define GQA_TC_BF16(FMT, D, BN, QSMEM) \
    tree_gqa_bf16_body<FMT, D, BN, QSMEM>(args, *reinterpret_cast<GqaBf16Smem<D, BN, QSMEM>*>(raw_smem))
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && TREE_GQA_MX8
#define GQA_TC_CALL(FMT, D, BN, QSMEM)                                                             \
    GQA_TC_ARGS                                                                                    \
    if constexpr ((FMT) == 0u) {                                                                   \
        tree_gqa_mx8_body<D>(args, *reinterpret_cast<GqaMx8Smem<D>*>(raw_smem));                   \
    } else {                                                                                       \
        GQA_TC_BF16(FMT, D, BN, QSMEM);                                                            \
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define GQA_TC_CALL(FMT, D, BN, QSMEM) GQA_TC_ARGS GQA_TC_BF16(FMT, D, BN, QSMEM)
#else
#define GQA_TC_CALL(FMT, D, BN, QSMEM) do {} while (0)
#endif

#define DEFINE_TREE_GQA_TC(NAME, FMT, D, BN, QSMEM)                                                \
    extern "C" __global__ __launch_bounds__(TREE_GQA_TC_THREADS, TREE_GQA_TC_MIN_BLOCKS) void      \
    NAME(const void* q, const void* k, const void* v, const void* k_host, const void* v_host,      \
         const u32* ids, const u32* slots, const u32* positions, const void* sinks,                \
         const u32* tree_meta, void* out, float scale, u32 rows, u32 keys, u32 context, u32 heads, \
         u32 kv_heads, u32 k_dim, u32 v_dim, u32 picks, u32 from_list, u32 back_win, u32 splits,   \
         const u32* page_table, u32 page_shift, u32 sink_mode, u32 q_bf16, u32 sink_bf16,          \
         u32 y_bf16) {                                                                             \
        (void)q; (void)k; (void)v; (void)k_host; (void)v_host; (void)ids; (void)slots;             \
        (void)positions; (void)sinks; (void)tree_meta; (void)out; (void)scale; (void)rows;         \
        (void)keys; (void)context; (void)heads; (void)kv_heads; (void)k_dim; (void)v_dim;          \
        (void)picks; (void)from_list; (void)back_win; (void)splits; (void)page_table;              \
        (void)page_shift; (void)sink_mode; (void)q_bf16; (void)sink_bf16; (void)y_bf16;            \
        GQA_TC_CALL(FMT, D, BN, QSMEM);                                                            \
    }

DEFINE_TREE_GQA_TC(tree_gqa_tc_fp8_d64, 0u, 64u, 32u, false)
DEFINE_TREE_GQA_TC(tree_gqa_tc_bf16_d64, 1u, 64u, 32u, false)
DEFINE_TREE_GQA_TC(tree_gqa_tc_nvfp4_d64, 3u, 64u, 32u, false)
DEFINE_TREE_GQA_TC(tree_gqa_tc_fp8_d128, 0u, 128u, 32u, false)
DEFINE_TREE_GQA_TC(tree_gqa_tc_bf16_d128, 1u, 128u, 32u, false)
DEFINE_TREE_GQA_TC(tree_gqa_tc_nvfp4_d128, 3u, 128u, 32u, false)
DEFINE_TREE_GQA_TC(tree_gqa_tc_fp8_d256, 0u, 256u, 16u, true)
DEFINE_TREE_GQA_TC(tree_gqa_tc_bf16_d256, 1u, 256u, 16u, true)
DEFINE_TREE_GQA_TC(tree_gqa_tc_nvfp4_d256, 3u, 256u, 16u, true)

#endif
