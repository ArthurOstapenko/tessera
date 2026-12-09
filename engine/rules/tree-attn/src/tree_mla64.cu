// Tensor-Core 64-head tree MLA attention (FP8/BF16 KV, sm_80+).

#include "tree_common.cuh"
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)

namespace {

struct alignas(16) tree_mla64_smem {
    u16 kv[2][16][584];
    float red[4][4][16][36];
    u32 p16[4][16][16];
    float m[64], l[64], corr[64];
    u32 valid_mask, slot, from, range_lo, base, anc_lo, anc_hi;
};

static_assert(sizeof(tree_mla64_smem) == 79136u, "tree_mla64_smem size mismatch");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

template <bool BF16>
TESSERA_FN u32 t64_pack2(float lo, float hi) {
    if constexpr (BF16) {
        u32 o;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(o) : "f"(lo), "f"(hi));
        return o;
    }
    return mma::f32x2_to_f16x2(lo, hi);
}

template <bool BF16>
TESSERA_FN u32 t64_load_q2(const void* q, u64 idx, u32 q_bf16) {
    if constexpr (BF16) {
        if (q_bf16 != 0u) {
            return *reinterpret_cast<const u32*>(static_cast<const u16*>(q) + idx);
        }
    }
    float lo = tree_load_f32_or_bf16(q, idx, q_bf16);
    float hi = tree_load_f32_or_bf16(q, idx + 1ull, q_bf16);
    return t64_pack2<BF16>(lo, hi);
}

template <bool BF16>
TESSERA_FN void t64_mma(float d[4], const u32 a[4], const u32 b[2]) {
    if constexpr (BF16) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    } else {
        mma::mma_m16n8k16(d, a, b);
    }
}

TESSERA_FN void t64_ldm_x4(u32 d[4], const void* s) {
    u32 a = u32(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}

TESSERA_FN void t64_ldm_x4_t(u32 d[4], const void* s) {
    u32 a = u32(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}

TESSERA_FN void t64_cp_async16(void* dst, const void* src, u32 bytes) {
    u32 a = u32(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(a), "l"(src), "r"(bytes) : "memory");
}

TESSERA_FN void t64_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
TESSERA_FN void t64_cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
TESSERA_FN void t64_cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

TESSERA_FN void t64_unpack_fp8(uint4 r, u32* d) {
    *reinterpret_cast<uint4*>(d) = make_uint4(
        mma::e4m3x2_to_f16x2(u16(r.x)), mma::e4m3x2_to_f16x2(u16(r.x >> 16u)),
        mma::e4m3x2_to_f16x2(u16(r.y)), mma::e4m3x2_to_f16x2(u16(r.y >> 16u)));
    *reinterpret_cast<uint4*>(d + 4u) = make_uint4(
        mma::e4m3x2_to_f16x2(u16(r.z)), mma::e4m3x2_to_f16x2(u16(r.z >> 16u)),
        mma::e4m3x2_to_f16x2(u16(r.w)), mma::e4m3x2_to_f16x2(u16(r.w >> 16u)));
}

TESSERA_FN u32 t64_pick_id(
    const u32* ids, u32 row, u32 picks, u32 from_list, u32 keys, const tree_mla64_smem& sm, u32 p,
    u32 p_end) {
    if (p >= p_end) return 0xFFFFFFFFu;
    u32 cand = (from_list != 0u) ? ids[u64(row) * u64(picks) + u64(p)] : (sm.range_lo + p);
    u64 anc = u64(sm.anc_lo) | (u64(sm.anc_hi) << 32u);
    return tree_key_visible(cand, sm.from, keys, sm.base, anc) ? cand : 0xFFFFFFFFu;
}

template <u32 K_DIM>
TESSERA_FN void t64_stage_fp8(
    const void* kv, const void* kv_host, const u32* pt, u32 slot, u32 j, u32 ctx, u32 sh,
    u32 l32, u32* d) {
    const u8* r = nullptr;
    if (j != 0xFFFFFFFFu) {
        bool is_host = false;
        u64 row = tree_kv_row_tier(pt, slot, j, ctx, sh, is_host);
        r = static_cast<const u8*>(tree_tier_ptr(kv, kv_host, is_host)) + row * u64(K_DIM);
    }
    if (r != nullptr) {
        const u32* rp = reinterpret_cast<const u32*>(r + u64(l32) * 16ull);
        u32 x0 = __ldg(rp), x1 = __ldg(rp + 1u);
        *reinterpret_cast<uint2*>(d + l32 * 8u) =
            make_uint2(mma::e4m3x2_to_f16x2(u16(x0)), mma::e4m3x2_to_f16x2(u16(x0 >> 16u)));
        *reinterpret_cast<uint2*>(d + l32 * 8u + 2u) =
            make_uint2(mma::e4m3x2_to_f16x2(u16(x1)), mma::e4m3x2_to_f16x2(u16(x1 >> 16u)));
        u32 x2 = __ldg(rp + 2u), x3 = __ldg(rp + 3u);
        *reinterpret_cast<uint2*>(d + l32 * 8u + 4u) =
            make_uint2(mma::e4m3x2_to_f16x2(u16(x2)), mma::e4m3x2_to_f16x2(u16(x2 >> 16u)));
        *reinterpret_cast<uint2*>(d + l32 * 8u + 6u) =
            make_uint2(mma::e4m3x2_to_f16x2(u16(x3)), mma::e4m3x2_to_f16x2(u16(x3 >> 16u)));
    } else {
        *reinterpret_cast<uint4*>(d + l32 * 8u) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(d + l32 * 8u + 4u) = make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (K_DIM > 512u) {
        if (l32 < 4u) {
            u64 off = u64(l32 + 32u) * 16ull;
            uint4 pb = (r != nullptr) ? __ldg(reinterpret_cast<const uint4*>(r + off))
                                      : make_uint4(0u, 0u, 0u, 0u);
            t64_unpack_fp8(pb, d + (l32 + 32u) * 8u);
        }
    }
}

template <u32 K_DIM>
TESSERA_FN void t64_stage_bf16(
    const void* kv, const void* kv_host, const u32* pt, u32 slot, u32 j, u32 ctx, u32 sh,
    u32 l32, u16* dst) {
    constexpr u32 Q8 = K_DIM >> 3u;
    bool is_host = false;
    const u16* row_p = static_cast<const u16*>(kv);
    if (j != 0xFFFFFFFFu) {
        u64 row = tree_kv_row_tier(pt, slot, j, ctx, sh, is_host);
        row_p = static_cast<const u16*>(tree_tier_ptr(kv, kv_host, is_host)) + row * u64(K_DIM);
    }
    if (is_host) {
#pragma unroll
        for (u32 q8 = l32; q8 < Q8; q8 += 32u) {
            *reinterpret_cast<uint4*>(dst + q8 * 8u) =
                *reinterpret_cast<const uint4*>(row_p + u64(q8) * 8ull);
        }
    } else {
        u32 bytes = (j != 0xFFFFFFFFu) ? 16u : 0u;
#pragma unroll
        for (u32 q8 = l32; q8 < Q8; q8 += 32u) {
            t64_cp_async16(dst + q8 * 8u, row_p + u64(q8) * 8ull, bytes);
        }
    }
}

template <bool USE_BF16, u32 K_DIM>
TESSERA_FN void t64_qk_half(
    const u16 (*kv)[584], const u32 q_reg[K_DIM >> 6u][4], float red[16][36], u32 c_off,
    u32 wl, u32 krow, u32 kcol, u32 g, u32 t) {
    constexpr u32 K_STEPS = K_DIM >> 6u;
    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (u32 s = 0u; s < K_STEPS; s++) {
        u32 bk[4];
        t64_ldm_x4(bk, &kv[krow][(wl * K_STEPS + s) * 16u + kcol]);
        u32 a0[2] = {bk[0], bk[2]}, a1[2] = {bk[1], bk[3]};
        t64_mma<USE_BF16>(s0, q_reg[s], a0);
        t64_mma<USE_BF16>(s1, q_reg[s], a1);
    }
    *reinterpret_cast<float2*>(&red[g][c_off + t * 2u]) = make_float2(s0[0], s0[1]);
    *reinterpret_cast<float2*>(&red[g + 8u][c_off + t * 2u]) = make_float2(s0[2], s0[3]);
    *reinterpret_cast<float2*>(&red[g][c_off + 8u + t * 2u]) = make_float2(s1[0], s1[1]);
    *reinterpret_cast<float2*>(&red[g + 8u][c_off + 8u + t * 2u]) = make_float2(s1[2], s1[3]);
}

TESSERA_FN float t64_safe_exp(float x, float m_max) {
    return (x == m_max) ? 1.0f : __expf(x - m_max);
}

template <bool USE_BF16>
TESSERA_FN void t64_softmax(tree_mla64_smem& sm, u32 vmask, float scale, u32 tid) {
    u32 sh = tid >> 3u, sp = tid & 7u, shg = sh >> 4u, shl = sh & 15u, c0 = sp << 1u;
    float2 sum0 = *reinterpret_cast<const float2*>(&sm.red[shg][0][shl][c0]);
    float2 sum1 = *reinterpret_cast<const float2*>(&sm.red[shg][0][shl][c0 + 16u]);
#pragma unroll
    for (u32 w = 1u; w < 4u; w++) {
        float2 t0 = *reinterpret_cast<const float2*>(&sm.red[shg][w][shl][c0]);
        float2 t1 = *reinterpret_cast<const float2*>(&sm.red[shg][w][shl][c0 + 16u]);
        sum0.x += t0.x; sum0.y += t0.y;
        sum1.x += t1.x; sum1.y += t1.y;
    }
    float neg = tree_neg_inf();
    bool ok0 = ((vmask >> c0) & 1u) != 0u, ok1 = ((vmask >> (c0 + 1u)) & 1u) != 0u;
    bool ok2 = ((vmask >> (c0 + 16u)) & 1u) != 0u, ok3 = ((vmask >> (c0 + 17u)) & 1u) != 0u;
    float v0 = ok0 ? sum0.x * scale : neg;
    float v1 = ok1 ? sum0.y * scale : neg;
    float v2 = ok2 ? sum1.x * scale : neg;
    float v3 = ok3 ? sum1.y * scale : neg;
    float tmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1u));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2u));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4u));
    float om = sm.m[sh], ol = sm.l[sh], nm = fmaxf(om, tmax);
    float cv = (ol > 0.0f && om > neg) ? t64_safe_exp(om, nm) : 0.0f;
    float pv0 = (ok0 && v0 > neg) ? t64_safe_exp(v0, nm) : 0.0f;
    float pv1 = (ok1 && v1 > neg) ? t64_safe_exp(v1, nm) : 0.0f;
    float pv2 = (ok2 && v2 > neg) ? t64_safe_exp(v2, nm) : 0.0f;
    float pv3 = (ok3 && v3 > neg) ? t64_safe_exp(v3, nm) : 0.0f;
    sm.p16[shg][shl][sp] = t64_pack2<USE_BF16>(pv0, pv1);
    sm.p16[shg][shl][8u + sp] = t64_pack2<USE_BF16>(pv2, pv3);
    float ps = (pv0 + pv1) + (pv2 + pv3);
    ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 1u);
    ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 2u);
    ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 4u);
    if (sp == 0u) {
        sm.m[sh] = nm;
        sm.l[sh] = ol * cv + ps;
        sm.corr[sh] = cv;
    }
}

template <bool USE_BF16, u32 NT>
TESSERA_FN void t64_pv_half(
    const u16 (*kv)[584], const u32 (*p16)[16], u32 p_off, u32 d_base, u32 vrow, u32 vcol,
    u32 g, u32 t, float o[NT][4]) {
    u32 ap[4] = {p16[g][p_off + t], p16[g + 8u][p_off + t],
                 p16[g][p_off + t + 4u], p16[g + 8u][p_off + t + 4u]};
#pragma unroll
    for (u32 nt = 0u; nt < NT; nt += 2u) {
        u32 bv[4];
        t64_ldm_x4_t(bv, &kv[vrow][d_base + nt * 8u + vcol]);
        u32 b0[2] = {bv[0], bv[1]}, b1[2] = {bv[2], bv[3]};
        t64_mma<USE_BF16>(o[nt], ap, b0);
        t64_mma<USE_BF16>(o[nt + 1u], ap, b1);
    }
}

template <u32 KV_FMT, u32 K_DIM, u32 OUT_W>
TESSERA_FN void tree_mla64_body(
    const void* q_ptr, const void* kv_ptr, const void* kv_host, const u32* ids, const u32* slots,
    const u32* positions, const void* sinks_ptr, const u32* tree_meta, void* out_ptr, float scale,
    u32 rows, u32 keys, u32 context, u32 heads, u32 picks, u32 from_list, u32 back_win,
    u32 splits, const u32* page_table, u32 page_shift, u32 sink_mode, u32 q_bf16, u32 sink_bf16,
    u32 y_bf16, tree_mla64_smem& sm) {
    constexpr bool USE_BF16 = (KV_FMT == 1u);
    constexpr u32 K_STEPS = K_DIM >> 6u;
    constexpr u32 NT = OUT_W >> 5u;
    constexpr u32 PART_STRIDE = OUT_W + 2u;

    u32 split = blockIdx.x;
    u32 hgroups = heads >> 6u;
    u32 row = blockIdx.y / hgroups;
    u32 h0 = (blockIdx.y % hgroups) << 6u;
    if (row >= rows || split >= splits) return;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, hg = warp >> 2u, wl = warp & 3u;

    u32 slot = slots[row];
    u32 pos = positions[row];
    u32 from = (back_win < 0xFFFFFFFFu && pos > back_win) ? (pos - back_win) : 0u;
    u32 base = tree_meta[u64(row) * 3ull];
    u32 anc_lo = tree_meta[u64(row) * 3ull + 1ull];
    u32 anc_hi = tree_meta[u64(row) * 3ull + 2ull];
    u32 range_lo = 0u, total = 0u;
    if (from_list != 0u) {
        total = picks;
    } else {
        u32 hi = (base <= 0xFFFFFFBFu && base + 64u < keys) ? (base + 64u) : keys;
        range_lo = from;
        total = (hi > from) ? (hi - from) : 0u;
    }
    if (tid == 0u) {
        sm.slot = slot;
        sm.from = from;
        sm.range_lo = range_lo;
        sm.base = base;
        sm.anc_lo = anc_lo;
        sm.anc_hi = anc_hi;
    }

    if (tid < 64u) {
        sm.m[tid] = tree_neg_inf();
        sm.l[tid] = 0.0f;
        if (sink_mode != 0u && split == 0u) {
            u64 s_idx = (sink_mode == 2u) ? (u64(row) * u64(heads) + u64(h0 + tid)) : u64(h0 + tid);
            float sv = tree_load_f32_or_bf16(sinks_ptr, s_idx, sink_bf16);
            if (sv > tree_neg_inf()) {
                sm.m[tid] = sv;
                sm.l[tid] = 1.0f;
            }
        }
    }
    u32 tiles = (total + 31u) >> 5u;
    u32 per_tiles = (tiles / splits) + u32((tiles % splits) != 0u);
    u64 beg64 = u64(split) * u64(per_tiles) * 32ull;
    u64 end64 = beg64 + u64(per_tiles) * 32ull;
    if (beg64 > u64(total)) beg64 = u64(total);
    if (end64 > u64(total)) end64 = u64(total);
    u32 p_begin = u32(beg64), p_end = u32(end64);
    prim::block_sync();

    if (p_begin >= p_end) {
        if (splits == 1u) {
            u64 ob = u64(row * heads + h0) * u64(OUT_W);
            for (u32 i = tid; i < 64u * OUT_W; i += TREE_MLA64_THREADS) {
                tree_store_f32_or_bf16(out_ptr, ob + u64(i), 0.0f, y_bf16);
            }
        } else {
            float* part = static_cast<float*>(out_ptr);
            for (u32 i = tid; i < 64u * OUT_W; i += TREE_MLA64_THREADS) {
                u32 lh = i / OUT_W, d = i % OUT_W;
                u64 pb = (u64(row * heads + h0 + lh) * u64(splits) + u64(split)) * u64(PART_STRIDE);
                part[pb + u64(d)] = 0.0f;
            }
            if (tid < 64u) {
                u64 pb =
                    (u64(row * heads + h0 + tid) * u64(splits) + u64(split)) * u64(PART_STRIDE);
                part[pb + u64(OUT_W)] = sm.m[tid];
                part[pb + u64(OUT_W) + 1ull] = sm.l[tid];
            }
        }
        return;
    }

    u32 q_reg[K_STEPS][4];
    u32 qh0 = h0 + (hg << 4u) + g;
    u64 qb0 = (u64(row) * u64(heads) + u64(qh0)) * u64(K_DIM);
    u64 qb8 = qb0 + u64(8u) * u64(K_DIM);
#pragma unroll
    for (u32 s = 0u; s < K_STEPS; s++) {
        u32 off = (wl * K_STEPS + s) * 16u + (t << 1u);
        q_reg[s][0] = t64_load_q2<USE_BF16>(q_ptr, qb0 + u64(off), q_bf16);
        q_reg[s][1] = t64_load_q2<USE_BF16>(q_ptr, qb8 + u64(off), q_bf16);
        q_reg[s][2] = t64_load_q2<USE_BF16>(q_ptr, qb0 + u64(off + 8u), q_bf16);
        q_reg[s][3] = t64_load_q2<USE_BF16>(q_ptr, qb8 + u64(off + 8u), q_bf16);
    }

    float o[NT][4];
#pragma unroll
    for (u32 nt = 0u; nt < NT; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;

    if constexpr (KV_FMT == 1u) {
        u32 j0 = t64_pick_id(ids, row, picks, from_list, keys, sm, p_begin + warp, p_end);
        t64_stage_bf16<K_DIM>(kv_ptr, kv_host, page_table, sm.slot, j0, context, page_shift, lane,
                              sm.kv[0][warp]);
        t64_cp_commit();
    }

    for (u32 p0 = p_begin; p0 < p_end; p0 += 32u) {
        bool has_hi = (p0 + 16u < p_end), has_next = (p0 + 32u < p_end);
        if (tid < 32u) {
            bool ok = t64_pick_id(ids, row, picks, from_list, keys, sm, p0 + tid, p_end)
                      != 0xFFFFFFFFu;
            u32 bm = __ballot_sync(0xFFFFFFFFu, ok);
            if (tid == 0u) sm.valid_mask = bm;
        }
        if constexpr (KV_FMT == 1u) {
            if (has_hi) {
                u32 j1 = t64_pick_id(ids, row, picks, from_list, keys, sm, p0 + 16u + warp, p_end);
                t64_stage_bf16<K_DIM>(kv_ptr, kv_host, page_table, sm.slot, j1, context, page_shift,
                                      lane, sm.kv[1][warp]);
                t64_cp_commit();
                t64_cp_wait1();
            } else {
                t64_cp_wait0();
            }
        } else {
            u32 j0 = t64_pick_id(ids, row, picks, from_list, keys, sm, p0 + warp, p_end);
            t64_stage_fp8<K_DIM>(kv_ptr, kv_host, page_table, sm.slot, j0, context, page_shift,
                                 lane, reinterpret_cast<u32*>(sm.kv[0][warp]));
            if (has_hi) {
                u32 j1 = t64_pick_id(ids, row, picks, from_list, keys, sm, p0 + 16u + warp, p_end);
                t64_stage_fp8<K_DIM>(kv_ptr, kv_host, page_table, sm.slot, j1, context, page_shift,
                                     lane, reinterpret_cast<u32*>(sm.kv[1][warp]));
            }
        }
        prim::block_sync();
        u32 vmask = sm.valid_mask;
        if (vmask == 0u) {
            if constexpr (KV_FMT == 1u) {
                if (has_hi) t64_cp_wait0();
            }
            if (has_next) {
                prim::block_sync();
                if constexpr (KV_FMT == 1u) {
                    u32 nj0 = t64_pick_id(ids, row, picks, from_list, keys, sm, p0 + 32u + warp,
                                          p_end);
                    t64_stage_bf16<K_DIM>(kv_ptr, kv_host, page_table, sm.slot, nj0, context,
                                          page_shift, lane, sm.kv[0][warp]);
                    t64_cp_commit();
                }
            }
            continue;
        }
        u32 krow = lane & 15u, kcol = (lane >> 4u) << 3u;
        if ((vmask & 0xFFFFu) != 0u)
            t64_qk_half<USE_BF16, K_DIM>(sm.kv[0], q_reg, sm.red[hg][wl], 0u, wl, krow, kcol, g, t);
        if (has_hi) {
            if constexpr (KV_FMT == 1u) {
                t64_cp_wait0();
                prim::block_sync();
            }
            if ((vmask >> 16u) != 0u)
                t64_qk_half<USE_BF16, K_DIM>(sm.kv[1], q_reg, sm.red[hg][wl], 16u, wl, krow, kcol,
                                             g, t);
        }
        prim::block_sync();
        t64_softmax<USE_BF16>(sm, vmask, scale, tid);
        prim::block_sync();
        float c0 = sm.corr[(hg << 4u) + g], c1 = sm.corr[(hg << 4u) + g + 8u];
#pragma unroll
        for (u32 nt = 0u; nt < NT; nt++) {
            o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1;
        }
        if ((vmask & 0xFFFFu) != 0u)
            t64_pv_half<USE_BF16, NT>(sm.kv[0], sm.p16[hg], 0u, wl * (NT * 8u), krow, kcol, g, t,
                                      o);
        if constexpr (KV_FMT == 1u) {
            if (has_next) {
                prim::block_sync();
                u32 nj0 = t64_pick_id(ids, row, picks, from_list, keys, sm, p0 + 32u + warp,
                                      p_end);
                t64_stage_bf16<K_DIM>(kv_ptr, kv_host, page_table, sm.slot, nj0, context,
                                      page_shift, lane, sm.kv[0][warp]);
                t64_cp_commit();
            }
        }
        if ((vmask >> 16u) != 0u)
            t64_pv_half<USE_BF16, NT>(sm.kv[1], sm.p16[hg], 8u, wl * (NT * 8u), krow, kcol, g, t,
                                      o);
        if (has_next) prim::block_sync();
    }

    u32 d_base = wl * (NT * 8u);

    u32 out_h0 = (blockIdx.y % (heads >> 6u)) << 6u;
    if (splits == 1u) {
#pragma unroll
        for (u32 hi = 0u; hi < 2u; hi++) {
            u32 lh = (hg << 4u) + g + (hi << 3u);
            float lv = sm.l[lh];
            float inv = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            u64 ob = u64(row * heads + out_h0 + lh) * u64(OUT_W);
#pragma unroll
            for (u32 nt = 0u; nt < NT; nt++) {
                u32 dc = d_base + nt * 8u + (t << 1u);
                tree_store_f32_or_bf16(out_ptr, ob + u64(dc), o[nt][hi * 2u] * inv, y_bf16);
                tree_store_f32_or_bf16(out_ptr, ob + u64(dc + 1u), o[nt][hi * 2u + 1u] * inv,
                                       y_bf16);
            }
        }
    } else {
        float* part = static_cast<float*>(out_ptr);
#pragma unroll
        for (u32 hi = 0u; hi < 2u; hi++) {
            u32 lh = (hg << 4u) + g + (hi << 3u);
            u64 pb =
                (u64(row * heads + out_h0 + lh) * u64(splits) + u64(blockIdx.x)) * u64(PART_STRIDE);
#pragma unroll
            for (u32 nt = 0u; nt < NT; nt++) {
                u32 dc = d_base + nt * 8u + (t << 1u);
                part[pb + u64(dc)] = o[nt][hi * 2u];
                part[pb + u64(dc + 1u)] = o[nt][hi * 2u + 1u];
            }
        }
        if (tid < 64u) {
            u64 pb = (u64(row * heads + out_h0 + tid) * u64(splits) + u64(blockIdx.x)) *
                     u64(PART_STRIDE);
            part[pb + u64(OUT_W)] = sm.m[tid];
            part[pb + u64(OUT_W) + 1ull] = sm.l[tid];
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

}  // namespace

#define DEFINE_TREE_MLA64(NAME, FMT, KDIM, OUTW)                                                  \
    extern "C" __global__ __launch_bounds__(TREE_MLA64_THREADS, TREE_MLA64_MIN_BLOCKS) void       \
    NAME(const void* q, const void* kv, const void* kv_host, const u32* ids, const u32* slots,    \
         const u32* positions, const void* sinks, const u32* tree_meta, void* out, float scale,   \
         u32 rows, u32 keys, u32 context, u32 heads, u32 picks, u32 from_list, u32 back_win,      \
         u32 splits, const u32* page_table, u32 page_shift, u32 sink_mode, u32 q_bf16,            \
         u32 sink_bf16, u32 y_bf16) {                                                             \
        (void)q; (void)kv; (void)kv_host; (void)ids; (void)slots; (void)positions; (void)sinks;   \
        (void)tree_meta; (void)out; (void)scale; (void)rows; (void)keys; (void)context;           \
        (void)heads; (void)picks; (void)from_list; (void)back_win; (void)splits;                  \
        (void)page_table; (void)page_shift; (void)sink_mode; (void)q_bf16; (void)sink_bf16;       \
        (void)y_bf16;                                                                             \
        IF_SM80_CALL(FMT, KDIM, OUTW);                                                            \
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define IF_SM80_CALL(FMT, KDIM, OUTW)                                                             \
    extern __shared__ u8 raw_smem[];                                                              \
    tree_mla64_body<FMT, KDIM, OUTW>(                                                             \
        q, kv, kv_host, ids, slots, positions, sinks, tree_meta, out, scale, rows, keys, context, \
        heads, picks, from_list, back_win, splits, page_table, page_shift, sink_mode, q_bf16,     \
        sink_bf16, y_bf16, *reinterpret_cast<tree_mla64_smem*>(raw_smem))
#else
#define IF_SM80_CALL(FMT, KDIM, OUTW) do {} while (0)
#endif

DEFINE_TREE_MLA64(tree_mla64_attend_fp8_v512, 0u, 576u, 512u)
DEFINE_TREE_MLA64(tree_mla64_attend_bf16_v512, 1u, 576u, 512u)

#endif
