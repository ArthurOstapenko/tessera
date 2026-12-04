// Listed-key attention on FP32 simdgroup matrices.

constant uint LM_THREADS = 256u;
constant uint LM_BK = 8u;

struct LmCtx {
    device const uchar *q_buf, *k_buf, *v_buf;
    device const uint *ids, *slots, *positions, *page_table;
    device uchar *out_buf;
    float scale;
    uint rows, keys, heads, kv_heads, picks, before, after, splits;
    uint kept_param, page_shift, page_mask, flags;
};

template <uint D>
struct LmSmem {
    float k_s[LM_BK * (D + 4u)], v_s[LM_BK * (D + 4u)];
    float s_red[8][8][LM_BK], p_s[8u * LM_BK];
    float m_s[8], l_s[8], corr_s[8];
    uint valid_s[LM_BK], stop_s;
};

// Online softmax of scaled scores, per head and key.
template <uint D>
static inline void lm_softmax(threadgroup LmSmem<D> &sm, float scale, float weight, uint tid) {
    if (tid >= 8u * LM_BK) return;
    uint sh = tid >> 3u, sk = tid & 7u;
    bool ok = sm.valid_s[sk] != 0u;
    float score = -INFINITY;
    if (ok) {
        score = (sm.s_red[0][sh][sk] + sm.s_red[1][sh][sk] + sm.s_red[2][sh][sk] +
                 sm.s_red[3][sh][sk] + sm.s_red[4][sh][sk] + sm.s_red[5][sh][sk] +
                 sm.s_red[6][sh][sk] + sm.s_red[7][sh][sk]) * scale;
    }
    float tmax = score;
    for (uint off = 1u; off <= 4u; off <<= 1u) tmax = max(tmax, simd_shuffle_xor(tmax, off));
    float old_m = sm.m_s[sh], old_l = sm.l_s[sh];
    // All lanes read the old state before lane 0 writes.
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float next_m = max(old_m, tmax), safe = (next_m == -INFINITY) ? 0.0f : next_m;
    float corr = (old_l > 0.0f) ? exp(old_m - safe) : 0.0f;
    float pv = ok ? exp(score - safe) * weight : 0.0f, psum = pv;
    for (uint off = 1u; off <= 4u; off <<= 1u) psum += simd_shuffle_xor(psum, off);
    sm.p_s[sh * LM_BK + sk] = pv;
    if (sk == 0u) { sm.m_s[sh] = next_m; sm.l_s[sh] = old_l * corr + psum; sm.corr_s[sh] = corr; }
}

template <uint D, uint FMT>
static inline void lm_body(thread const LmCtx &c, uint3 tg, uint tid, threadgroup LmSmem<D> &sm) {
    constexpr uint STRIDE = D + 4u, DS = D / 8u, NT = DS / 8u, QUADS = D / 4u;
    uint kept_mode = c.flags & 3u, from_list = (c.flags >> 2u) & 1u;
    uint q_fmt = (c.flags >> 4u) & 3u, out_fmt = (c.flags >> 6u) & 3u;
    uint group = c.heads / c.kv_heads, hgroups = (group + 7u) >> 3u, split = tg.y;
    uint row = tg.x / (c.kv_heads * hgroups), rest = tg.x - row * (c.kv_heads * hgroups);
    uint kvh = rest / hgroups, hg = rest - kvh * hgroups;
    if (row >= c.rows || split >= c.splits) return;
    uint h0 = kvh * group + hg * 8u, nh = min(8u, group - hg * 8u);
    uint slot = c.slots[row], pos = c.positions[row];
    uint from = (pos > c.before) ? (pos - c.before) : 0u;
    uint to = uint(min(ulong(pos) + ulong(c.after) + 1ul, ulong(c.keys)));
    uint start = (from_list == 0u) ? from : 0u;
    // A power of two at most 1/picks bounds every sum.
    uint lg = 32u - clz(max(c.picks, 1u) - 1u);
    float weight = as_type<float>((127u - lg) << 23u);
    if (tid == 0u) sm.stop_s = mla_find_stop(c.ids, row, c.keys, c.picks, from_list, to);
    if (tid < 8u) { sm.m_s[tid] = -INFINITY; sm.l_s[tid] = 0.0f; }
    // Queries pass through the key tile.
    for (uint i = tid; i < 8u * QUADS; i += LM_THREADS) {
        uint h = i / QUADS, d = (i - h * QUADS) * 4u;
        float4 qv = (h < nh) ? kv_load4_plain(c.q_buf, (ulong(row) * c.heads + h0 + h) * D + d, q_fmt)
                             : float4(0.0f);
        *(threadgroup float4 *)(sm.k_s + h * STRIDE + d) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint stop = sm.stop_s, total = (stop > start) ? (stop - start) : 0u;
    uint tiles = total / LM_BK + ((total % LM_BK) != 0u ? 1u : 0u);
    uint per = (tiles + c.splits - 1u) / c.splits;
    ulong span = ulong(per) * LM_BK;
    uint p_begin = uint(min(ulong(start) + ulong(split) * span, ulong(stop)));
    uint p_end = uint(min(ulong(p_begin) + span, ulong(stop)));

    uint simd = tid >> 5u, lane = tid & 31u, col_base = simd * DS;
    uint tile_row = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint tile_col = (((lane >> 2u) & 2u) << 1u) + ((lane & 1u) << 1u);
    simdgroup_float8x8 q_mat[NT], o_acc[NT];
    for (uint s = 0u; s < NT; s++) {
        simdgroup_load(q_mat[s], sm.k_s + col_base + s * 8u, STRIDE);
        o_acc[s] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p0 = p_begin; p0 < p_end; p0 += LM_BK) {
        uint j_id = mla_pick_id(c.ids, row, c.picks, from_list, from, to, p0 + simd, p_end);
        if (lane == 0u) sm.valid_s[simd] = (j_id != 0xFFFFFFFFu) ? 1u : 0u;
        if (j_id != 0xFFFFFFFFu) {
            uint kv_row = kv_kept_row(slot, j_id, kept_mode, c.kept_param, c.page_shift, c.page_mask, c.page_table);
            ulong base = (ulong(kv_row) * c.kv_heads + kvh) * D;
            for (uint q4 = lane; q4 < QUADS; q4 += 32u) {
                *(threadgroup float4 *)(sm.k_s + simd * STRIDE + q4 * 4u) = kv_load4_f32<FMT>(c.k_buf, base + q4 * 4u);
                *(threadgroup float4 *)(sm.v_s + simd * STRIDE + q4 * 4u) = kv_load4_f32<FMT>(c.v_buf, base + q4 * 4u);
            }
        } else {
            for (uint q4 = lane; q4 < QUADS; q4 += 32u) {
                *(threadgroup float4 *)(sm.k_s + simd * STRIDE + q4 * 4u) = float4(0.0f);
                *(threadgroup float4 *)(sm.v_s + simd * STRIDE + q4 * 4u) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint s = 0u; s < NT; s++) {
            simdgroup_float8x8 kb;
            simdgroup_load(kb, sm.k_s + col_base + s * 8u, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s_acc, q_mat[s], kb, s_acc);
        }
        simdgroup_store(s_acc, &sm.s_red[simd][0][0], LM_BK);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        lm_softmax<D>(sm, c.scale, weight, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_corr = sm.corr_s[tile_row];
        simdgroup_float8x8 pm;
        simdgroup_load(pm, sm.p_s, LM_BK);
        for (uint j = 0u; j < NT; j++) {
            simdgroup_float8x8 vb, part;
            simdgroup_load(vb, sm.v_s + col_base + j * 8u, STRIDE);
            // Each tile sums apart, then joins the total once.
            simdgroup_multiply(part, pm, vb);
            for (uint e = 0u; e < 2u; e++) {
                o_acc[j].thread_elements()[e] = o_acc[j].thread_elements()[e] * row_corr + part.thread_elements()[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // One split stores rows. More splits store partials.
    uint h = tile_row;
    bool whole = c.splits == 1u;
    ulong stride = whole ? ulong(D) : ulong(D + 2u);
    ulong lead = ((ulong(row) * c.heads + h0 + h) * c.splits + split) * stride;
    if (!whole && tid < nh) {
        ulong at = ((ulong(row) * c.heads + h0 + tid) * c.splits + split) * stride;
        ((device float *)c.out_buf)[at] = sm.m_s[tid];
        ((device float *)c.out_buf)[at + 1u] = sm.l_s[tid];
    }
    if (h >= nh) return;
    float l = sm.l_s[h], norm = whole ? ((l > 0.0f) ? (1.0f / l) : 0.0f) : 1.0f;
    ulong at = lead + (whole ? 0ul : 2ul) + col_base + tile_col;
    for (uint j = 0u; j < NT; j++)
        mla_store2(c.out_buf, at + j * 8u, float2(o_acc[j].thread_elements()[0], o_acc[j].thread_elements()[1]) * norm, whole ? out_fmt : uint(KV_F32));
}

#define LM_ARGS device const uchar *q_buf [[buffer(0)]], device const uchar *k_buf [[buffer(1)]], \
    device const uchar *v_buf [[buffer(2)]], device const uint *ids [[buffer(3)]], \
    device const uint *slots [[buffer(4)]], device const uint *positions [[buffer(5)]], \
    device const uint *page_table [[buffer(6)]], device uchar *out_buf [[buffer(7)]], \
    constant float &scale [[buffer(8)]], constant uint &rows [[buffer(9)]], constant uint &keys [[buffer(10)]], \
    constant uint &heads [[buffer(11)]], constant uint &kv_heads [[buffer(12)]], constant uint &picks [[buffer(13)]], \
    constant uint &before [[buffer(14)]], constant uint &after [[buffer(15)]], constant uint &splits [[buffer(16)]], \
    constant uint &kept_param [[buffer(17)]], constant uint &page_shift [[buffer(18)]], \
    constant uint &page_mask [[buffer(19)]], constant uint &flags [[buffer(20)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define LM_ENTRY(NAME, D, FMT) kernel void NAME(LM_ARGS) { \
    LmCtx c = {q_buf, k_buf, v_buf, ids, slots, positions, page_table, out_buf, scale, rows, keys, heads, kv_heads, picks, before, after, splits, kept_param, page_shift, page_mask, flags}; \
    threadgroup LmSmem<D> sm; lm_body<D, FMT>(c, tg, tid, sm); }

#define LM_DIM(D) LM_ENTRY(lm_##D##_f32, D##u, KV_F32) LM_ENTRY(lm_##D##_bf16, D##u, KV_BF16) \
    LM_ENTRY(lm_##D##_f16, D##u, KV_F16) LM_ENTRY(lm_##D##_fp8, D##u, KV_FP8)

LM_DIM(64)
LM_DIM(128)
LM_DIM(192)
LM_DIM(256)
