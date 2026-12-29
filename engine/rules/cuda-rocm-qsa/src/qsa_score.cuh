// Row tiles and tensor core scoring of QSA block keys.

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

struct alignas(16) qsa_score_tc_smem {
    u16 q[64][40], k[64][40];
    float tot[16][64];
    u32 slot[16], comp[16], max_comp, same_slot, rem_mask, cur_slot, cur_max;
};

struct alignas(16) qsa_wide_smem {
    u8 tile[2][32][256];
    u32 slot[32], comp[32], max_comp, same_slot, rem_mask, cur_slot, cur_max;
};
static_assert(sizeof(qsa_wide_smem) == 16672u, "qsa_wide_smem");

static __device__ __forceinline__ u16 qsa_f32_to_bf16_rn(float v) {
    u32 bits = __float_as_uint(v);
    u32 mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return u16((bits >> 16u) | 0x0040u);
    if (mag == 0x7F800000u) return u16(bits >> 16u);
    u32 lsb = (bits >> 16u) & 1u;
    return u16((bits + (0x7FFFu + lsb)) >> 16u);
}

template <u32 ROW_TILE>
static __device__ __forceinline__ bool qsa_init_rows(
    const u32* slots, const u32* positions, u32 m0, u32 r0, u32 nr, u32 seqs,
    u32 queries, u32 max_blocks, u32 compress, u32 block_topk, u32 ragged, u32 b0,
    u32* s_slot, u32* s_comp, u32& s_max_comp, u32& s_same_slot, u32& s_rem_mask) {
    u32 tid = threadIdx.x;
    if (tid < 32u) {
        u32 sl = 0u, cp = 0u;
        if (tid < nr) {
            u32 m = m0 + r0 + tid;
            sl = (ragged != 0u) ? slots[m] : (m / queries);
            u32 pos = (ragged != 0u) ? positions[m] : (m % queries);
            if (sl < seqs) {
                cp = (pos == 0xFFFFFFFFu) ? max_blocks : ((pos + 1u) / compress);
                if (cp > max_blocks) cp = max_blocks;
            } else {
                sl = 0u;
                cp = 0u;
            }
        }
        if (tid < ROW_TILE) { s_slot[tid] = sl; s_comp[tid] = cp; }
        u32 sl0 = qsa_shfl(sl, 0u);
        u32 same = (tid < nr) ? ((sl == sl0) ? 1u : 0u) : 1u;
        u32 mc = cp;
        for (u32 off = ROW_TILE >> 1u; off > 0u; off >>= 1u) {
            u32 oc = qsa_shfl_xor(mc, off);
            if (oc > mc) mc = oc;
            same &= qsa_shfl_xor(same, off);
        }
        if (tid == 0u) {
            s_max_comp = mc;
            s_same_slot = same;
            s_rem_mask = (nr == 32u) ? 0xFFFFFFFFu : ((1u << nr) - 1u);
        }
    }
    prim::block_sync();
    return s_max_comp > block_topk && b0 < s_max_comp;
}

template <u32 TILE, typename Smem>
static __device__ __forceinline__ bool qsa_tile_begin(
    const u32* slots, const u32* positions, u32 m0, u32 nm, u32 live_rows,
    u32 seqs, u32 queries, u32 max_blocks, u32 compress, u32 block_topk, u32 ragged,
    Smem& sm, u32& r0, u32& b0, u32& nr) {
    if (m0 >= live_rows) return false;
    u32 eff_nm = min(live_rows - m0, nm);
    r0 = blockIdx.y * TILE;
    b0 = blockIdx.x * 64u;
    if (r0 >= eff_nm || b0 >= max_blocks) return false;
    nr = min(eff_nm - r0, TILE);
    return qsa_init_rows<TILE>(
        slots, positions, m0, r0, nr, seqs, queries, max_blocks, compress,
        block_topk, ragged, b0, sm.slot, sm.comp, sm.max_comp, sm.same_slot,
        sm.rem_mask);
}

static __device__ __forceinline__ bool qsa_next_slot(
    const u32* slot, const u32* comp, u32 nr, u32 max_comp, u32 same_slot,
    u32& rem_mask, u32& cur_slot, u32* cur_max) {
    if (threadIdx.x == 0u) {
        u32 rm = rem_mask;
        if (rm == 0u) {
            cur_slot = 0xFFFFFFFFu;
        } else {
            u32 lead = __ffs(rm) - 1u, cs = slot[lead];
            cur_slot = cs;
            if (same_slot != 0u) {
                rem_mask = 0u;
                if (cur_max != nullptr) *cur_max = max_comp;
            } else {
                u32 cm = 0u;
                for (u32 i = lead; i < nr; i++) {
                    if (slot[i] == cs) { rm &= ~(1u << i); if (comp[i] > cm) cm = comp[i]; }
                }
                rem_mask = rm;
                if (cur_max != nullptr) *cur_max = cm;
            }
        }
    }
    prim::block_sync();
    return cur_slot != 0xFFFFFFFFu;
}

static __device__ __forceinline__ const void* qsa_bk_row_ptr(
    const void* bk, const void* bk_host, const u32* page_table,
    u32 cur_slot, u32 b, u32 max_blocks, u32 dim, u32 compress,
    u32 bk_bf16, u32 cached, u32 ctx_param, u32 page_shift) {
    if (cached != 0u) {
        bool is_host = false;
        u64 r = kv_row_tier(page_table, cur_slot, b * compress, ctx_param, page_shift, is_host);
        const u8* base = static_cast<const u8*>(is_host ? bk_host : bk);
        u64 eb = (bk_bf16 != 0u) ? 2ull : 4ull;
        u32 stride = (compress == 4u && dim == 128u) ? 32u : (dim / compress);
        return base + r * u64(stride) * eb;
    }
    return static_cast<const float*>(bk) + (u64(cur_slot) * u64(max_blocks) + u64(b)) * u64(dim);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700

static __device__ __forceinline__ void qsa_load_bf16_8(
    const void* row_ptr, u32 d0, u32 di, u32 dim, u32 is_bf16, u16* dst) {
    u32 c = d0 + di;
    if (c + 8u <= dim) {
        if (is_bf16 != 0u) {
            const u16* p = static_cast<const u16*>(row_ptr) + c;
            if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) { *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p); return; }
            for (u32 i = 0u; i < 8u; i++) dst[i] = p[i];
            return;
        }
        const float* p = static_cast<const float*>(row_ptr) + c;
        if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
            float4 v0 = *reinterpret_cast<const float4*>(p), v1 = *reinterpret_cast<const float4*>(p + 4u);
            *reinterpret_cast<uint4*>(dst) = make_uint4(
                attn_pack2<true>(v0.x, v0.y), attn_pack2<true>(v0.z, v0.w),
                attn_pack2<true>(v1.x, v1.y), attn_pack2<true>(v1.z, v1.w));
            return;
        }
        for (u32 i = 0u; i < 8u; i++) dst[i] = qsa_f32_to_bf16_rn(p[i]);
        return;
    }
    for (u32 i = 0u; i < 8u; i++) {
        u32 col = c + i;
        dst[i] = (col < dim) ? (is_bf16 ? static_cast<const u16*>(row_ptr)[col]
            : qsa_f32_to_bf16_rn(static_cast<const float*>(row_ptr)[col])) : 0u;
    }
}

static __device__ __forceinline__ void qsa_tc_emit(
    const float a[4], u32 nt, bool h_ok, bool first_h, bool last_h,
    u32 hl, u32 t, u32 wn, u32 b0, u32 rl0, u32 rl1, bool active0, bool active1,
    u32 mc0, u32 mc1, float* dst0, float* dst1, float tot[16][64]) {
    float v[4];
#pragma unroll
    for (u32 k = 0u; k < 4u; k++) v[k] = (h_ok && a[k] > 0.0f) ? a[k] : 0.0f;
#pragma unroll
    for (u32 off = 8u; off >= 4u; off >>= 1u) {
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) v[k] += __shfl_xor_sync(0xFFFFFFFFu, v[k], off);
    }
    if (hl != 0u) return;
    u32 c0 = (wn << 5u) + (nt << 3u) + (t << 1u);
    if (active0) {
        float s0 = first_h ? v[0] : (tot[rl0][c0] + v[0]);
        float s1 = first_h ? v[1] : (tot[rl0][c0 + 1u] + v[1]);
        if (last_h) {
            if (b0 + c0 < mc0) dst0[b0 + c0] = s0;
            if (b0 + c0 + 1u < mc0) dst0[b0 + c0 + 1u] = s1;
        } else { tot[rl0][c0] = s0; tot[rl0][c0 + 1u] = s1; }
    }
    if (active1) {
        float s2 = first_h ? v[2] : (tot[rl1][c0] + v[2]);
        float s3 = first_h ? v[3] : (tot[rl1][c0 + 1u] + v[3]);
        if (last_h) {
            if (b0 + c0 < mc1) dst1[b0 + c0] = s2;
            if (b0 + c0 + 1u < mc1) dst1[b0 + c0 + 1u] = s3;
        } else { tot[rl1][c0] = s2; tot[rl1][c0 + 1u] = s3; }
    }
}

static __device__ __forceinline__ void qsa_score_tc_body(
    const void* q, const void* bk, const u32* slots, const u32* positions,
    float* scores, const u32* page_table, const void* bk_host, u32 m0, u32 nm,
    u32 live_rows, u32 seqs, u32 queries, u32 max_blocks, u32 heads, u32 dim,
    u32 compress, u32 block_topk, u32 ragged, u32 q_bf16, u32 bk_bf16,
    u32 cached, u32 ctx_param, u32 page_shift, qsa_score_tc_smem& sm) {
    u32 r0, b0, nr;
    if (!qsa_tile_begin<16u>(slots, positions, m0, nm, live_rows, seqs, queries, max_blocks, compress, block_topk, ragged, sm, r0, b0, nr)) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = warp >> 1u, wn = warp & 1u, q_idx = tid >> 2u, ld_di = (tid & 3u) << 3u;
    u32 rl0 = (wm << 2u) + (lane >> 4u), rl1 = rl0 + 2u;
    while (qsa_next_slot(sm.slot, sm.comp, nr, sm.max_comp, sm.same_slot, sm.rem_mask, sm.cur_slot, &sm.cur_max)) {
        u32 cur_slot = sm.cur_slot, cur_max = sm.cur_max;
        if (cur_max <= block_topk || b0 >= cur_max) { prim::block_sync(); continue; }
        u32 wn_b0 = b0 + (wn << 5u);
        bool active0 = (rl0 < nr) && (sm.slot[rl0] == cur_slot) && (sm.comp[rl0] > block_topk) && (wn_b0 < sm.comp[rl0]);
        bool active1 = (rl1 < nr) && (sm.slot[rl1] == cur_slot) && (sm.comp[rl1] > block_topk) && (wn_b0 < sm.comp[rl1]);
        bool warp_active = __any_sync(0xFFFFFFFFu, active0 || active1);
        const void* k_row = ((b0 + q_idx) < cur_max)
            ? qsa_bk_row_ptr(bk, bk_host, page_table, cur_slot, b0 + q_idx, max_blocks, dim, compress, bk_bf16, cached, ctx_param, page_shift)
            : nullptr;
#pragma unroll 1
        for (u32 h0 = 0u; h0 < heads; h0 += 4u) {
            float a[4][4] = {{0.0f}};
            const void* q_row = nullptr;
            if ((q_idx >> 2u) < nr && (h0 + (q_idx & 3u)) < heads) {
                u64 qoff = (u64(m0 + r0 + (q_idx >> 2u)) * u64(heads) + u64(h0 + (q_idx & 3u))) * u64(dim);
                q_row = static_cast<const u8*>(q) + qoff * ((q_bf16 != 0u) ? 2ull : 4ull);
            }
#pragma unroll 1
            for (u32 d0 = 0u; d0 < dim; d0 += 32u) {
                if (q_row != nullptr) qsa_load_bf16_8(q_row, d0, ld_di, dim, q_bf16, &sm.q[q_idx][ld_di]);
                else *reinterpret_cast<uint4*>(&sm.q[q_idx][ld_di]) = make_uint4(0u, 0u, 0u, 0u);
                if (k_row != nullptr) qsa_load_bf16_8(k_row, d0, ld_di, dim, bk_bf16, &sm.k[q_idx][ld_di]);
                else *reinterpret_cast<uint4*>(&sm.k[q_idx][ld_di]) = make_uint4(0u, 0u, 0u, 0u);
                prim::block_sync();
                if (warp_active) {
                    u32 q_row_sm = (wm << 4u) + (lane & 15u), q_col_sm = (lane >> 4u) << 3u;
                    u32 k_row_sm = (wn << 5u) + ((lane >> 4u) << 3u) + (lane & 7u), k_col_sm = ((lane >> 3u) & 1u) << 3u;
#pragma unroll
                    for (u32 ks = 0u; ks < 2u; ks++) {
                        u32 k_off = ks << 4u, qa[4], kb[4];
                        attn_ldm_x4(qa, &sm.q[q_row_sm][k_off + q_col_sm]);
                        attn_ldm_x4(kb, &sm.k[k_row_sm][k_off + k_col_sm]);
                        attn_mma<true>(a[0], qa, kb); attn_mma<true>(a[1], qa, kb + 2u);
                        attn_ldm_x4(kb, &sm.k[k_row_sm + 16u][k_off + k_col_sm]);
                        attn_mma<true>(a[2], qa, kb); attn_mma<true>(a[3], qa, kb + 2u);
                    }
                }
                prim::block_sync();
            }
            bool last_h = (h0 + 4u >= heads);
            if (last_h && (sm.same_slot != 0u || sm.rem_mask == 0u)) TESSERA_PDL_GO();
            if (warp_active) {
                u32 hl = (lane >> 2u) & 3u, t = lane & 3u;
                bool h_ok = (h0 + hl) < heads, first_h = (h0 == 0u);
                float* dst0 = scores + u64(r0 + rl0) * u64(max_blocks);
                float* dst1 = scores + u64(r0 + rl1) * u64(max_blocks);
                u32 mc0 = active0 ? sm.comp[rl0] : 0u, mc1 = active1 ? sm.comp[rl1] : 0u;
#pragma unroll
                for (u32 nt = 0u; nt < 4u; nt++)
                    qsa_tc_emit(a[nt], nt, h_ok, first_h, last_h, hl, t, wn, b0, rl0, rl1, active0, active1, mc0, mc1, dst0, dst1, sm.tot);
            }
        }
        if (sm.same_slot != 0u) break;
    }
}

constexpr u32 QSA_WIDE_THREADS = 512u;

// Rereads the thread index to free registers across the MMAs.
static __device__ __forceinline__ u32 qsa_wide_tid() {
    u32 t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return t;
}

// 16 bytes of a block key, or zeros past `stop`.
static __device__ __forceinline__ uint4 qsa_wide_key(
    const void* bk, const void* bk_host, const u32* page_table, u32 slot, u32 b, u32 stop,
    u32 col, u32 max_blocks, u32 compress, u32 cached, u32 ctx_param, u32 page_shift) {
    if (b >= stop) return make_uint4(0u, 0u, 0u, 0u);
    const void* row = qsa_bk_row_ptr(
        bk, bk_host, page_table, slot, b, max_blocks, 128u, compress, 1u, cached, ctx_param, page_shift);
    return static_cast<const uint4*>(row)[col];
}

// Loads 4 rows x 4 heads as MMA fragments.
static __device__ __forceinline__ void qsa_wide_queries(
    const void* q, u32 row0, u32 nr, u32 tid, u8 (*stage)[128], u32 qa[8][4]) {
    u32 m = (tid >> 2u) & 15u, row = ((tid >> 6u) << 2u) + ((m >> 1u) & 3u);
    // Heads h and h + 2 share a lane.
    u32 head = ((m >> 3u) << 1u) + (m & 1u), col = (tid & 3u) << 1u, lane = tid & 31u;
    uint4 v[2][2] = {};
    if (row < nr) {
        const uint4* src = static_cast<const uint4*>(q) + (u64(row0 + row) * 4ull + head) * 16ull + col;
        v[0][0] = src[0]; v[0][1] = src[1]; v[1][0] = src[8]; v[1][1] = src[9];
    }
    const u8* at = stage[((tid >> 6u) << 4u) + (lane & 15u)];
#pragma unroll
    for (u32 half = 0u; half < 2u; half++) {
        *reinterpret_cast<uint4*>(&stage[tid >> 2u][(col ^ (m & 7u)) << 4u]) = v[half][0];
        *reinterpret_cast<uint4*>(&stage[tid >> 2u][((col + 1u) ^ (m & 7u)) << 4u]) = v[half][1];
        prim::block_sync();
#pragma unroll
        for (u32 s = 0u; s < 4u; s++)
            attn_ldm_x4(qa[(half << 2u) + s], at + ((((s << 1u) + (lane >> 4u)) ^ (lane & 7u)) << 4u));
        prim::block_sync();
    }
}

// Scores 32 rows while the next key tile loads.
static __device__ __forceinline__ void qsa_score_wide_body(
    const void* q, const void* bk, const u32* slots, const u32* positions,
    float* scores, const u32* page_table, const void* bk_host, u32 m0, u32 nm,
    u32 live_rows, u32 seqs, u32 queries, u32 max_blocks, u32 compress, u32 block_topk,
    u32 ragged, u32 cached, u32 ctx_param, u32 page_shift, qsa_wide_smem& sm) {
    u32 tiles = (max_blocks + 31u) >> 5u, per = (tiles + gridDim.x - 1u) / gridDim.x;
    u32 first = blockIdx.x * per, r0 = blockIdx.y << 5u;
    if (m0 >= live_rows || r0 >= min(live_rows - m0, nm) || first >= tiles) return;
    u32 nr = min(min(live_rows - m0, nm) - r0, 32u);
    if (!qsa_init_rows<32u>(
            slots, positions, m0, r0, nr, seqs, queries, max_blocks, compress, block_topk,
            ragged, first << 5u, sm.slot, sm.comp, sm.max_comp, sm.same_slot, sm.rem_mask)) return;
    u32 qa[8][4];
    qsa_wide_queries(q, m0 + r0, nr, threadIdx.x, reinterpret_cast<u8 (*)[128]>(sm.tile), qa);
    while (qsa_next_slot(sm.slot, sm.comp, nr, sm.max_comp, sm.same_slot, sm.rem_mask, sm.cur_slot, &sm.cur_max)) {
        u32 tid = qsa_wide_tid(), row = ((tid >> 6u) << 2u) + ((tid >> 3u) & 3u);
        u32 key = (((tid >> 5u) & 1u) << 4u) + (((tid >> 2u) & 1u) << 3u) + ((tid & 3u) << 1u);
        u32 end = min(first + per, (sm.cur_max + 31u) >> 5u);
        bool live = row < nr && sm.slot[row] == sm.cur_slot && sm.comp[row] > block_topk;
        int left = int(live ? sm.comp[row] : 0u) - int((first << 5u) + key);
        if (sm.cur_max <= block_topk || first >= end) { prim::block_sync(); continue; }
        auto fetch = [&](u32 tile) {
            u32 me = qsa_wide_tid();
            return qsa_wide_key(
                bk, bk_host, page_table, *const_cast<volatile u32*>(&sm.cur_slot), (tile << 5u) + (me >> 4u),
                *const_cast<volatile u32*>(&sm.cur_max), me & 15u, max_blocks, compress, cached,
                ctx_param, page_shift);
        };
        auto put = [&](u32 tile, uint4 v) {
            u32 me = qsa_wide_tid();
            *reinterpret_cast<uint4*>(&sm.tile[tile & 1u][me >> 4u][((me ^ (me >> 4u)) & 7u) << 4u | (me & 8u) << 4u]) = v;
        };
        uint4 k0 = fetch(first);
        uint4 k1 = (first + 1u < end) ? fetch(first + 1u) : make_uint4(0u, 0u, 0u, 0u);
        put(first, k0);
        if (first + 1u < end) put(first + 1u, k1);
        prim::block_sync();
#pragma unroll 1
        for (u32 i = first;; i++, left -= 32) {
            if (__any_sync(0xFFFFFFFFu, left > 0)) {
                float a[2][4] = {};
                u32 me = qsa_wide_tid(), lane = me & 31u, odd = (lane >> 2u) & 1u, kbit = (lane >> 3u) & 1u;
                const u8* kt = sm.tile[i & 1u][(((me >> 5u) & 1u) << 4u) + ((lane >> 4u) << 3u) + (lane & 7u)];
#pragma unroll
                for (u32 s = 0u; s < 8u; s++) {
                    u32 kb[4];
                    attn_ldm_x4(kb, kt + ((((s << 1u) + kbit) ^ (lane & 7u)) << 4u));
                    attn_mma<true>(a[0], qa[s], kb);
                    attn_mma<true>(a[1], qa[s], kb + 2u);
                }
                float v[2][2];
#pragma unroll
                for (u32 n = 0u; n < 2u; n++) {
#pragma unroll
                    for (u32 c = 0u; c < 2u; c++)
                        v[n][c] = ((a[n][c] > 0.0f) ? a[n][c] : 0.0f) + ((a[n][c + 2u] > 0.0f) ? a[n][c + 2u] : 0.0f);
                }
                float2 sum;
                sum.x = (odd ? v[1][0] : v[0][0]) + qsa_shfl_xor(odd ? v[0][0] : v[1][0], 4u);
                sum.y = (odd ? v[1][1] : v[0][1]) + qsa_shfl_xor(odd ? v[0][1] : v[1][1], 4u);
                u32 at_row = r0 + ((me >> 6u) << 2u) + (lane >> 3u);
                u32 at_key = (((me >> 5u) & 1u) << 4u) + (odd << 3u) + ((lane & 3u) << 1u);
                float* dst = scores + u64(at_row) * u64(max_blocks) + ((i << 5u) + at_key);
                if (left > 1) *reinterpret_cast<float2*>(dst) = sum;
                else if (left == 1) *dst = sum.x;
            }
            uint4 ahead = (i + 2u < end) ? fetch(i + 2u) : make_uint4(0u, 0u, 0u, 0u);
            prim::block_sync();
            if (i + 1u >= end) break;
            if (i + 2u < end) put(i, ahead);
        }
        if (sm.same_slot != 0u) break;
        prim::block_sync();
    }
    TESSERA_PDL_GO();
}
#endif
#endif
