// Picked matrix slice for output `ob` and split `p`.
template <uint K>
static inline TmWalk tm_picked_walk_sk(
    device const uchar *w, device const uchar *mat, uint n, uint k, uint ks, uint ob, uint p) {
    uint blocks = (k >> 7u) / ks;
    uint first = p * blocks;
    uint side = *(device const uint *)(w + 8u);
    bool input_side = (side & TM_SIDE_MASK) == TM_INPUT_SIDE;
    ulong local = input_side ? (ulong(first) * (n >> 1u) + ulong(ob) * 64u)
                             : (ulong(ob) * (k >> 1u) + ulong(first) * 64u);
    ulong stride = (input_side ? ulong(n >> 1u) : 64ull) * ulong(32u * K);
    return {blocks, first, stride, mat + local * (32u * K)};
}

// Weight blocks of one picked matrix for output `ob`.
template <uint K>
static inline TmWalk tm_picked_walk(
    device const uchar *w, device const uchar *mat, uint n, uint k, uint ob) {
    return tm_picked_walk_sk<K>(w, mat, n, k, 1u, ob, 0u);
}

// Matrix `e` of a set, and its code width.
static inline device const uchar *tm_picked_mat(
    device const uchar *w, uint n, uint k, uint bits, uint e, thread uint &ek) {
    if (bits == 0u) {
        device const uchar *meta = w + TM_MIX_TABLE + ulong(e) * TM_MIX_ROW;
        ek = *(device const uint *)(meta + 8u);
        return w + *(device const ulong *)meta;
    }
    ek = bits;
    uint side = *(device const uint *)(w + 8u);
    if (side & TM_PAGED) return w + *(device const ulong *)(w + TM_TABLE + ulong(e) * 8u);
    return w + TM_HEAD + ulong(e) * ulong(k >> 4u) * ulong(n >> 4u) * ulong(32u * bits);
}

// One output row and block on its picked matrix.
template <uint K, uint BOOK, bool TURNED>
static inline void tm_picked_body(
    device const float *x,
    device const uchar *w,
    device const uchar *mat,
    device const float *su,
    device const float *sv,
    device const float *extra,
    device float *out,
    uint n,
    uint k,
    uint repeat,
    uint post,
    uint e,
    uint ob,
    uint r,
    uint tid,
    threadgroup float xs[4][128]) {
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint cc = lane >> 2u;
    uint rr = lane & 3u;
    TmWalk walk = tm_picked_walk<K>(w, mat, n, k, ob);
    TmWordMap wm = tm_word_map<K, BOOK>(lane);
    device const float *xr = x + ulong(r / repeat) * k;

    float acc0 = 0.0f, acc1 = 0.0f;
    tm_dec1_run<K, BOOK>(xr, su + ulong(e) * k, TURNED, walk, wm, simd, lane, xs, acc0, acc1);

    acc0 += simd_shuffle_xor(acc0, ushort(1u));
    acc0 += simd_shuffle_xor(acc0, ushort(2u));
    acc1 += simd_shuffle_xor(acc1, ushort(1u));
    acc1 += simd_shuffle_xor(acc1, ushort(2u));
    acc0 *= tm_book_scale<BOOK>();
    acc1 *= tm_book_scale<BOOK>();
    uint lcol = (simd << 4u) + cc;
    if constexpr (!TURNED) {
        if (rr == 0u) {
            device float *row = out + ulong(r) * n + (ob << 7u);
            row[lcol] = acc0;
            row[lcol + 8u] = acc1;
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rr == 0u) {
            xs[0][lcol] = acc0;
            xs[0][lcol + 8u] = acc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            uint base = (ob << 7u) + (lane << 2u);
            float4 sc = *(device const float4 *)(sv + ulong(e) * n + base);
            float4 y = tm_turn_out(tm_get4(&xs[0][lane << 2u]), sc, lane);
            if (post == 1u) {
                y *= *(device const float4 *)(extra + base);
            } else if (post == 2u) {
                float4 ex = *(device const float4 *)(extra + ulong(r) * n + base);
                y = (y / (1.0f + exp(-y))) * ex;
            }
            *(device float4 *)(out + ulong(r) * n + base) = y;
        }
    }
}

#define TM_PICKED_ARGS                                                                       \
    device const float *x [[buffer(0)]],                                                     \
    device const uchar *w [[buffer(1)]],                                                     \
    device const uint *ids [[buffer(2)]],                                                    \
    device const float *su [[buffer(3)]],                                                    \
    device const float *sv [[buffer(4)]],                                                    \
    device const float *extra [[buffer(5)]],                                                 \
    device float *out [[buffer(6)]],                                                         \
    constant uint &rows [[buffer(7)]],                                                       \
    constant uint &n [[buffer(8)]],                                                          \
    constant uint &k [[buffer(9)]],                                                          \
    constant uint &count [[buffer(10)]],                                                     \
    constant uint &repeat [[buffer(11)]],                                                    \
    constant uint &first [[buffer(12)]],                                                     \
    constant uint &bits [[buffer(13)]],                                                      \
    constant uint &book [[buffer(14)]],                                                      \
    constant uint &turned [[buffer(15)]],                                                    \
    constant uint &post [[buffer(16)]],                                                      \
    uint3 tg [[threadgroup_position_in_grid]],                                               \
    uint tid [[thread_index_in_threadgroup]]

// Finds the group's matrix. Rows off this rank store zeros.
#define TM_PICKED_START                                                                      \
    threadgroup float xs[4][128];                                                            \
    uint ob = tg.x;                                                                          \
    uint r = tg.y;                                                                           \
    if (ob >= (n >> 7u) || r >= rows) return;                                                \
    uint raw_id = ids[r];                                                                    \
    if (raw_id < first || raw_id - first >= count) {                                         \
        if (tid < 128u) out[ulong(r) * n + (ob << 7u) + tid] = 0.0f;                         \
        return;                                                                              \
    }                                                                                        \
    uint e = raw_id - first;                                                                 \
    uint ek;                                                                                 \
    device const uchar *mat = tm_picked_mat(w, n, k, bits, e, ek);

#define TM_PICKED_K(BOOK, TURNED, POST)                                                      \
    if (ek == 2u)                                                                            \
        tm_picked_body<2u, BOOK, TURNED>(x, w, mat, su, sv, extra, out, n, k, repeat, POST, e, ob, r, tid, xs); \
    else if (ek == 3u)                                                                       \
        tm_picked_body<3u, BOOK, TURNED>(x, w, mat, su, sv, extra, out, n, k, repeat, POST, e, ob, r, tid, xs); \
    else                                                                                     \
        tm_picked_body<4u, BOOK, TURNED>(x, w, mat, su, sv, extra, out, n, k, repeat, POST, e, ob, r, tid, xs);

#define TM_PICKED_BOOK(BOOK)                                                                 \
    if (turned) {                                                                            \
        TM_PICKED_K(BOOK, true, post)                                                        \
    } else {                                                                                 \
        TM_PICKED_K(BOOK, false, 0u)                                                         \
    }

// Rotated PMCGX experts, each at its own width.
kernel void tm_pickmix_pmcgx_t(TM_PICKED_ARGS) {
    (void)book; (void)turned;
    TM_PICKED_START
    TM_PICKED_K(TM_BOOK_PMCGX, true, post)
}

// Rotated PMUL1X experts, each at its own width.
kernel void tm_pickmix_pmul1x_t(TM_PICKED_ARGS) {
    (void)book; (void)turned;
    TM_PICKED_START
    TM_PICKED_K(TM_BOOK_PMUL1X, true, post)
}

// Rotated PMUL1X-F16 experts, each at its own width.
kernel void tm_pickmix_pmul1xf16_t(TM_PICKED_ARGS) {
    (void)book; (void)turned;
    TM_PICKED_START
    TM_PICKED_K(TM_BOOK_PMUL1X_F16, true, post)
}

// Rotated MUL1 experts, each at its own width.
kernel void tm_pickmix_mul1_t(TM_PICKED_ARGS) {
    (void)book; (void)turned;
    TM_PICKED_START
    TM_PICKED_K(TM_BOOK_MUL1, true, post)
}

// Split-K partial product for one rotated picked matrix slice.
template <uint K, uint BOOK>
static inline void tm_picked_sk_body(
    device const float *x,
    device const uchar *w,
    device const uchar *mat,
    device const float *su,
    device float *partial,
    uint rows,
    uint n,
    uint k,
    uint repeat,
    uint ks,
    uint e,
    uint ob,
    uint p,
    uint r,
    uint tid,
    threadgroup float xs[4][128]) {
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint cc = lane >> 2u;
    uint rr = lane & 3u;
    TmWalk walk = tm_picked_walk_sk<K>(w, mat, n, k, ks, ob, p);
    TmWordMap wm = tm_word_map<K, BOOK>(lane);
    ulong k_off = ulong(walk.first) << 7u;
    device const float *xr = x + ulong(r / repeat) * k + k_off;

    float acc0 = 0.0f, acc1 = 0.0f;
    tm_dec1_run<K, BOOK>(xr, su + ulong(e) * k + k_off, true, walk, wm, simd, lane, xs, acc0, acc1);

    acc0 += simd_shuffle_xor(acc0, ushort(1u));
    acc0 += simd_shuffle_xor(acc0, ushort(2u));
    acc1 += simd_shuffle_xor(acc1, ushort(1u));
    acc1 += simd_shuffle_xor(acc1, ushort(2u));
    acc0 *= tm_book_scale<BOOK>();
    acc1 *= tm_book_scale<BOOK>();
    if (rr == 0u) {
        uint lcol = (simd << 4u) + cc;
        device float *dst = partial + (ulong(p) * rows + r) * n + (ob << 7u);
        dst[lcol] = acc0;
        dst[lcol + 8u] = acc1;
    }
}

#define TM_PICK_SK_KERNEL(NAME, BOOK)                                                        \
    kernel void NAME(                                                                        \
        device const float *x [[buffer(0)]],                                                 \
        device const uchar *w [[buffer(1)]],                                                 \
        device const uint *ids [[buffer(2)]],                                                \
        device const float *su [[buffer(3)]],                                                \
        device float *partial [[buffer(4)]],                                                 \
        constant uint &rows [[buffer(5)]],                                                   \
        constant uint &n [[buffer(6)]],                                                      \
        constant uint &k [[buffer(7)]],                                                      \
        constant uint &count [[buffer(8)]],                                                  \
        constant uint &repeat [[buffer(9)]],                                                 \
        constant uint &first [[buffer(10)]],                                                 \
        constant uint &bits [[buffer(11)]],                                                  \
        constant uint &ks [[buffer(12)]],                                                    \
        uint3 tg [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]) {                                          \
        threadgroup float xs[4][128];                                                        \
        uint ob = tg.x / ks;                                                                 \
        uint p = tg.x % ks;                                                                  \
        uint r = tg.y;                                                                       \
        if (ob >= (n >> 7u) || r >= rows) return;                                            \
        uint raw_id = ids[r];                                                                \
        if (raw_id < first || raw_id - first >= count) return;                               \
        uint e = raw_id - first;                                                             \
        uint ek;                                                                             \
        device const uchar *mat = tm_picked_mat(w, n, k, bits, e, ek);                       \
        if (ek == 2u)                                                                        \
            tm_picked_sk_body<2u, BOOK>(                                                     \
                x, w, mat, su, partial, rows, n, k, repeat, ks, e, ob, p, r, tid, xs);       \
        else if (ek == 3u)                                                                   \
            tm_picked_sk_body<3u, BOOK>(                                                     \
                x, w, mat, su, partial, rows, n, k, repeat, ks, e, ob, p, r, tid, xs);       \
        else                                                                                 \
            tm_picked_sk_body<4u, BOOK>(                                                     \
                x, w, mat, su, partial, rows, n, k, repeat, ks, e, ob, p, r, tid, xs);       \
    }

TM_PICK_SK_KERNEL(tm_pick_sk_mul1_t, TM_BOOK_MUL1)
TM_PICK_SK_KERNEL(tm_pick_sk_pmcgx_t, TM_BOOK_PMCGX)
TM_PICK_SK_KERNEL(tm_pick_sk_pmul1x_t, TM_BOOK_PMUL1X)
TM_PICK_SK_KERNEL(tm_pick_sk_pmul1xf16_t, TM_BOOK_PMUL1X_F16)

// Split-K reduction, Hadamard rotation and post-op for picked experts.
kernel void tm_pick_reduce(
    device const float *partial [[buffer(0)]],
    device const uint *ids [[buffer(1)]],
    device const float *sv [[buffer(2)]],
    device const float *extra [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &n [[buffer(6)]],
    constant uint &count [[buffer(7)]],
    constant uint &first [[buffer(8)]],
    constant uint &ks [[buffer(9)]],
    constant uint &post [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint ob = tg.x;
    uint r = tg.y;
    if (ob >= (n >> 7u) || r >= rows) return;
    uint base = (ob << 7u) + (lane << 2u);
    uint raw_id = ids[r];
    if (raw_id < first || raw_id - first >= count) {
        *(device float4 *)(out + ulong(r) * n + base) = float4(0.0f);
        return;
    }
    uint e = raw_id - first;
    float4 sum = float4(0.0f);
    ulong stride = ulong(rows) * n;
    ulong off = ulong(r) * n + base;
    for (uint p = 0u; p < ks; p++) {
        sum += *(device const float4 *)(partial + ulong(p) * stride + off);
    }
    float4 sc = *(device const float4 *)(sv + ulong(e) * n + base);
    float4 y = tm_turn_out(sum, sc, lane);
    if (post == 1u) {
        y *= *(device const float4 *)(extra + base);
    } else if (post == 2u) {
        float4 ex = *(device const float4 *)(extra + off);
        y = (y / (1.0f + exp(-y))) * ex;
    }
    *(device float4 *)(out + off) = y;
}

// Picked experts of any width, book and rotation.
kernel void tm_picked_gen(TM_PICKED_ARGS) {
    TM_PICKED_START
    if (book == TM_BOOK_PMCGX) {
        TM_PICKED_BOOK(TM_BOOK_PMCGX)
    } else if (book == TM_BOOK_PMUL1X) {
        TM_PICKED_BOOK(TM_BOOK_PMUL1X)
    } else if (book == TM_BOOK_PMUL1X_F16) {
        TM_PICKED_BOOK(TM_BOOK_PMUL1X_F16)
    } else if (book == TM_BOOK_MUL1) {
        TM_PICKED_BOOK(TM_BOOK_MUL1)
    } else {
        TM_PICKED_BOOK(TM_BOOK_MCG)
    }
}

// Groups routed rows by expert into fixed-size work tiles.
kernel void tm_pick_group(
    device const uint *ids [[buffer(0)]],
    device uint *meta [[buffer(1)]],
    constant uint &rows [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    constant uint &first [[buffer(4)]],
    constant uint &bm [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint tg_counts[TM_MAX_GROUP_EXPERTS + 1u];
    threadgroup atomic_uint tg_cursor[TM_MAX_GROUP_EXPERTS + 1u];
    uint buckets = count + 1u;
    for (uint e = tid; e < buckets; e += 256u) {
        atomic_store_explicit(&tg_counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid; r < rows; r += 256u) {
        uint raw_id = ids[r];
        uint b = (raw_id >= first && raw_id - first < count) ? (raw_id - first) : count;
        atomic_fetch_add_explicit(&tg_counts[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint max_tiles = min(rows, (rows / bm) + buckets);
    device uint *tiles = meta + 1u;
    device uint *order = meta + 1u + 3u * max_tiles;
    threadgroup uint sg_c[9], sg_t[9];
    uint simd = tid >> 5u, lane = tid & 31u, carry_c = 0u, carry_t = 0u;
    for (uint base = 0u; base < buckets; base += 256u) {
        uint b = base + tid;
        uint c = (b < buckets) ? atomic_load_explicit(&tg_counts[b], memory_order_relaxed) : 0u;
        uint tc = (c + bm - 1u) / bm;
        uint ce = simd_prefix_exclusive_sum(c), te = simd_prefix_exclusive_sum(tc);
        if (lane == 31u) { sg_c[simd] = ce + c; sg_t[simd] = te + tc; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            uint vc = (lane < 8u) ? sg_c[lane] : 0u, vt = (lane < 8u) ? sg_t[lane] : 0u;
            uint pc = simd_prefix_exclusive_sum(vc), pt = simd_prefix_exclusive_sum(vt);
            if (lane < 8u) { sg_c[lane] = pc; sg_t[lane] = pt; }
            if (lane == 7u) { sg_c[8] = pc + vc; sg_t[8] = pt + vt; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b < buckets) {
            uint cur = carry_c + sg_c[simd] + ce, t0 = carry_t + sg_t[simd] + te;
            atomic_store_explicit(&tg_cursor[b], cur, memory_order_relaxed);
            for (uint off = 0u; off < c; off += bm) {
                tiles[3u * t0] = b; tiles[3u * t0 + 1u] = cur + off;
                tiles[3u * t0 + 2u] = min(bm, c - off); t0++;
            }
        }
        carry_c += sg_c[8]; carry_t += sg_t[8];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) meta[0] = carry_t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid; r < rows; r += 256u) {
        uint raw_id = ids[r];
        uint b = (raw_id >= first && raw_id - first < count) ? (raw_id - first) : count;
        uint pos = atomic_fetch_add_explicit(&tg_cursor[b], 1u, memory_order_relaxed);
        order[pos] = r;
    }
}

constant uint TM_PF_WST_STRIDE = 20u;

// Stores two decoded quads into transposed stride-20 scratch.
static inline void tm_wst_put(threadgroup half *d, half4 wa, half4 wb) {
    *(threadgroup half2 *)(d) = wa.xy;
    *(threadgroup half2 *)(d + 8u) = wa.zw;
    *(threadgroup half2 *)(d + 8u * TM_PF_WST_STRIDE) = wb.xy;
    *(threadgroup half2 *)(d + 8u * TM_PF_WST_STRIDE + 8u) = wb.zw;
}

// Writes accumulators out through `xs` reused as floats.
template <uint TM, uint MAX_TM>
static inline void tm_pickmix_pf_out(
    thread simdgroup_float8x8 acc[TM][4],
    threadgroup half xs[MAX_TM * 8u][128],
    threadgroup const uint *row_ids,
    device const float *sv,
    device const float *extra,
    device float *out,
    uint n,
    uint post,
    uint e,
    uint ob,
    uint nr,
    uint simd,
    uint lane,
    float scale) {
    constexpr uint chunk_tm = MAX_TM / 2u;
    constexpr uint chunk_rows = chunk_tm * 8u;
    constexpr uint passes = (TM > chunk_tm) ? 2u : 1u;
    uint base = (ob << 7u) + (lane << 2u);
    float4 sv_sc = *(device const float4 *)(sv + ulong(e) * n + base);
    float4 ex1 = (post == 1u) ? *(device const float4 *)(extra + base) : float4(1.0f);
    threadgroup float *out_s = (threadgroup float *)&xs[0][0];
    #pragma unroll
    for (uint p = 0u; p < passes; p++) {
        uint r_off = p * chunk_rows;
        if (r_off >= nr) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < chunk_tm; i++) {
            if (p * chunk_tm + i < TM) {
                threadgroup float *dst = out_s + (i * 8u) * 128u + simd * 32u;
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) {
                    simdgroup_store(acc[p * chunk_tm + i][j], dst + j * 8u, 128u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r_end = min(chunk_rows, nr - r_off);
        for (uint r = simd; r < r_end; r += 4u) {
            uint rr_idx = row_ids[r_off + r];
            float4 y = tm_turn_out(tm_get4(out_s + r * 128u + (lane << 2u)) * scale, sv_sc, lane);
            if (post == 1u) y *= ex1;
            else if (post == 2u) {
                float4 ex = *(device const float4 *)(extra + ulong(rr_idx) * n + base);
                y = (y / (1.0f + exp(-y))) * ex;
            }
            *(device float4 *)(out + ulong(rr_idx) * n + base) = y;
        }
    }
}

// One rotated pair-book tile with pipelined transposed weights.
template <uint K, uint BOOK, uint TM, uint MAX_TM>
static inline void tm_pickmix_pf_body(
    device const float *x, device const uchar *w, device const uchar *mat,
    device const float *su, device const float *sv,
    device const float *extra, device float *out,
    uint n, uint k, uint repeat, uint post, uint e, uint ob,
    uint nr, uint tid,
    threadgroup half xs[MAX_TM * 8u][128],
    threadgroup half ws[4][32 * TM_PF_WST_STRIDE],
    threadgroup const uint *row_ids) {
    constexpr uint tw = 8u * K;
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = tm_picked_walk<K>(w, mat, n, k, ob);
    TmWordMap wm = tm_word_map<K, BOOK>(lane);
    threadgroup half *wown = ws[simd];
    uint wrt0 = cc * TM_PF_WST_STRIDE + (rr << 1u);
    uint sh = (K == 4u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;
    uint i0 = wm.i0, i1 = wm.i1;
    device const float *sue = su + ulong(e) * k;
    simdgroup_float8x8 acc[TM][4];
    #pragma unroll
    for (uint tm = 0u; tm < TM; tm++) {
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            acc[tm][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    device const uchar *gb = walk.at;
    uint p0 = 0u, p1 = 0u, q0 = 0u, q1 = 0u;
    if (walk.blocks > 0u) {
        device const uint *t0p = (device const uint *)gb;
        uint at = (simd * 2u) * tw;
        p0 = t0p[at + i0];
        p1 = t0p[at + i1];
        q0 = t0p[at + tw + i0];
        q1 = t0p[at + tw + i1];
    }

    for (uint b = 0u; b < walk.blocks; b++) {
        if (b > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        tm_pf_stage<TM, true, half, 128u>(
            x, sue, k, b, 0u, nr, repeat, true, simd, 4u, lane, xs, row_ids);
        half4 wa0, wb0;
        tm_decode_words<K, BOOK>(p0, p1, sh, rsh, rsh3, wa0, wb0);
        tm_wst_put(wown + wrt0, wa0, wb0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const uint *tiles = (device const uint *)gb;
        for (uint u = 0u; u < 8u; u++) {
            half4 wa1, wb1;
            tm_decode_words<K, BOOK>(q0, q1, sh, rsh, rsh3, wa1, wb1);
            tm_wst_put(wown + 16u * TM_PF_WST_STRIDE + wrt0, wa1, wb1);
            if (u + 1u < 8u) {
                uint nat = ((u + 1u) * 8u + simd * 2u) * tw;
                p0 = tiles[nat + i0];
                p1 = tiles[nat + i1];
                q0 = tiles[nat + tw + i0];
                q1 = tiles[nat + tw + i1];
            } else if (b + 1u < walk.blocks) {
                device const uint *ntiles = (device const uint *)(gb + walk.stride);
                uint nat = (simd * 2u) * tw;
                p0 = ntiles[nat + i0];
                p1 = ntiles[nat + i1];
                q0 = ntiles[nat + tw + i0];
                q1 = ntiles[nat + tw + i1];
            }

            simdgroup_half8x8 ta0[TM], ta1[TM];
            #pragma unroll
            for (uint tm = 0u; tm < TM; tm++) {
                simdgroup_load(ta0[tm], &xs[tm * 8u][u * 16u + 0u], 128u);
                simdgroup_load(ta1[tm], &xs[tm * 8u][u * 16u + 8u], 128u);
            }
            {
                simdgroup_half8x8 tb00, tb01, tb10, tb11;
                simdgroup_load(tb00, wown + 0u * TM_PF_WST_STRIDE + 0u, TM_PF_WST_STRIDE, ulong2(0ul), true);
                simdgroup_load(tb01, wown + 8u * TM_PF_WST_STRIDE + 0u, TM_PF_WST_STRIDE, ulong2(0ul), true);
                simdgroup_load(tb10, wown + 0u * TM_PF_WST_STRIDE + 8u, TM_PF_WST_STRIDE, ulong2(0ul), true);
                simdgroup_load(tb11, wown + 8u * TM_PF_WST_STRIDE + 8u, TM_PF_WST_STRIDE, ulong2(0ul), true);
                #pragma unroll
                for (uint tm = 0u; tm < TM; tm++) {
                    simdgroup_multiply_accumulate(acc[tm][0], ta0[tm], tb00, acc[tm][0]);
                    simdgroup_multiply_accumulate(acc[tm][1], ta0[tm], tb01, acc[tm][1]);
                    simdgroup_multiply_accumulate(acc[tm][0], ta1[tm], tb10, acc[tm][0]);
                    simdgroup_multiply_accumulate(acc[tm][1], ta1[tm], tb11, acc[tm][1]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (u + 1u < 8u) {
                tm_decode_words<K, BOOK>(p0, p1, sh, rsh, rsh3, wa0, wb0);
                tm_wst_put(wown + wrt0, wa0, wb0);
            }
            {
                simdgroup_half8x8 tb20, tb21, tb30, tb31;
                simdgroup_load(tb20, wown + 16u * TM_PF_WST_STRIDE + 0u, TM_PF_WST_STRIDE, ulong2(0ul), true);
                simdgroup_load(tb21, wown + 24u * TM_PF_WST_STRIDE + 0u, TM_PF_WST_STRIDE, ulong2(0ul), true);
                simdgroup_load(tb30, wown + 16u * TM_PF_WST_STRIDE + 8u, TM_PF_WST_STRIDE, ulong2(0ul), true);
                simdgroup_load(tb31, wown + 24u * TM_PF_WST_STRIDE + 8u, TM_PF_WST_STRIDE, ulong2(0ul), true);
                #pragma unroll
                for (uint tm = 0u; tm < TM; tm++) {
                    simdgroup_multiply_accumulate(acc[tm][2], ta0[tm], tb20, acc[tm][2]);
                    simdgroup_multiply_accumulate(acc[tm][3], ta0[tm], tb21, acc[tm][3]);
                    simdgroup_multiply_accumulate(acc[tm][2], ta1[tm], tb30, acc[tm][2]);
                    simdgroup_multiply_accumulate(acc[tm][3], ta1[tm], tb31, acc[tm][3]);
                }
            }
            if (u + 1u < 8u) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        gb += walk.stride;
    }
    tm_pickmix_pf_out<TM, MAX_TM>(
        acc, xs, row_ids, sv, extra, out, n, post, e, ob, nr, simd, lane, tm_book_scale<BOOK>());
}

// One general work tile using 8x8 f32 MMA.
template <uint K, uint BOOK, uint TM, bool TURNED>
static inline void tm_pick_pf_body(
    device const float *x, device const uchar *w, device const uchar *mat,
    device const float *su, device const float *sv,
    device const float *extra, device float *out,
    uint n, uint k, uint repeat, uint post, uint e, uint ob,
    uint nr, uint tid,
    threadgroup float xs[TM * 8u][TM_XS_STRIDE],
    threadgroup float ws[8][16 * TM_WS_STRIDE],
    threadgroup const uint *row_ids) {
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = tm_picked_walk<K>(w, mat, n, k, ob);
    TmWordMap wm = tm_word_map<K, BOOK>(lane);
    threadgroup float *wown = ws[simd];
    uint wr0 = (rr << 1u) * TM_WS_STRIDE + cc;
    uint base = (ob << 7u) + (lane << 2u);
    float4 sv_sc = TURNED ? *(device const float4 *)(sv + ulong(e) * n + base) : float4(1.0f);
    float4 ex1 = (TURNED && post == 1u) ? *(device const float4 *)(extra + base) : float4(1.0f);

    tm_pf_tile<K, BOOK, TM, true>(
        x, su + ulong(e) * k, walk, wm, k, 0u, nr, repeat, TURNED, simd, lane, wr0, wown, xs, row_ids);
    for (uint r = simd; r < nr; r += 8u) {
        uint rr_idx = row_ids[r];
        float4 y = tm_get4(&xs[r][lane << 2u]) * tm_book_scale<BOOK>();
        if constexpr (TURNED) {
            y = tm_turn_out(y, sv_sc, lane);
            if (post == 1u) y *= ex1;
            else if (post == 2u) {
                float4 ex = *(device const float4 *)(extra + ulong(rr_idx) * n + base);
                y = (y / (1.0f + exp(-y))) * ex;
            }
        }
        *(device float4 *)(out + ulong(rr_idx) * n + base) = y;
    }
}

// Loads one tile from `ids` and zeros off-rank rows.
#define TM_PICK_TILE_START_EX(BM_ROWS, SWAP)                                                 \
    threadgroup uint row_ids[BM_ROWS];                                                       \
    uint t = (SWAP) ? tg.x : tg.y;                                                           \
    uint ob = (SWAP) ? tg.y : tg.x;                                                          \
    uint total = ids[0];                                                                     \
    if (ob >= (n >> 7u) || t >= total) return;                                               \
    uint bm = BM_ROWS;                                                                       \
    uint b = ids[1u + 3u * t];                                                               \
    uint start = ids[1u + 3u * t + 1u];                                                      \
    uint nr = ids[1u + 3u * t + 2u];                                                         \
    uint max_tiles = min(rows, (rows / bm) + count + 1u);                                    \
    device const uint *order = ids + 1u + 3u * max_tiles;                                    \
    if (b == count) {                                                                        \
        for (uint i = 0u; i < nr; i++) {                                                     \
            uint r = order[start + i];                                                       \
            if (tid < 128u) out[ulong(r) * n + (ob << 7u) + tid] = 0.0f;                     \
        }                                                                                    \
        return;                                                                              \
    }                                                                                        \
    if (tid < nr) row_ids[tid] = order[start + tid];                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
    uint e = b;                                                                              \
    uint ek;                                                                                 \
    device const uchar *mat = tm_picked_mat(w, n, k, bits, e, ek);                           \
    (void)first;

#define TM_PICK_TILE_START(BM_ROWS) TM_PICK_TILE_START_EX(BM_ROWS, false)

// Grouped multi-row decode with multi-block parallel input staging.
template <uint K, uint BOOK, uint M, uint KB, bool TURNED>
static inline void tm_pick_grp_body(
    device const float *x,
    device const uchar *w,
    device const uchar *mat,
    device const float *su,
    device const float *sv,
    device const float *extra,
    device float *out,
    uint n,
    uint k,
    uint repeat,
    uint post,
    uint e,
    uint ob,
    uint nr,
    uint tid,
    threadgroup float xs[8][128],
    threadgroup const uint *row_ids) {
    constexpr uint tw = 8u * K;
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint cc = lane >> 2u;
    uint rr = lane & 3u;
    uint put = ((lane >> 2u) << 4u) + ((lane & 1u) << 3u) + (lane & 2u);
    TmWalk walk = tm_picked_walk<K>(w, mat, n, k, ob);
    TmWordMap wm = tm_word_map<K, BOOK>(lane);
    uint sh = (K == 4u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;
    uint i0 = wm.i0, i1 = wm.i1;
    device const float *sue = su + ulong(e) * k;
    uint s_kb = simd / M;
    uint s_r = simd - s_kb * M;
    bool s_ok = (s_kb < KB) && (s_r < nr);
    uint my_xr = s_ok ? (row_ids[s_r] / repeat) : 0u;

    float acc0[M], acc1[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    device const uchar *gb = walk.at;
    for (uint c0 = 0u; c0 < walk.blocks; c0 += KB) {
        uint nb = min(KB, walk.blocks - c0);
        if (c0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_kb < nb) {
            threadgroup float *p = &xs[simd][put];
            if (s_r < nr) {
                uint col = ((c0 + s_kb) << 7u) + (lane << 2u);
                float4 v = *(device const float4 *)(x + ulong(my_xr) * k + col);
                if constexpr (TURNED) v = tm_turn_in(v, *(device const float4 *)(sue + col), lane);
                p[0] = v.x;
                p[1] = v.y;
                p[4] = v.z;
                p[5] = v.w;
            } else {
                p[0] = 0.0f;
                p[1] = 0.0f;
                p[4] = 0.0f;
                p[5] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0u; b < nb; b++) {
            uint base_row = b * M;
            device const uint *tiles = (device const uint *)gb;
            for (uint u0 = 0u; u0 < 8u; u0 += 4u) {
                uint ra[4], rb[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) {
                    uint at = ((u0 + j) * 8u + simd) * tw;
                    ra[j] = tiles[at + i0];
                    rb[j] = tiles[at + i1];
                }
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) {
                    half4 wa, wb;
                    tm_decode_words<K, BOOK>(ra[j], rb[j], sh, rsh, rsh3, wa, wb);
                    float4 w0 = float4(wa);
                    float4 w1 = float4(wb);
                    uint xb = (u0 + j) * 16u + (rr << 2u);
                    #pragma unroll
                    for (uint r = 0u; r < M; r++) {
                        float4 xv = *(threadgroup const float4 *)(&xs[base_row + r][xb]);
                        acc0[r] += dot(xv, w0);
                        acc1[r] += dot(xv, w1);
                    }
                }
            }
            gb += walk.stride;
        }
    }

    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        acc0[r] += simd_shuffle_xor(acc0[r], ushort(1u));
        acc0[r] += simd_shuffle_xor(acc0[r], ushort(2u));
        acc1[r] += simd_shuffle_xor(acc1[r], ushort(1u));
        acc1[r] += simd_shuffle_xor(acc1[r], ushort(2u));
        acc0[r] *= tm_book_scale<BOOK>();
        acc1[r] *= tm_book_scale<BOOK>();
    }

    uint lcol = (simd << 4u) + cc;
    if constexpr (!TURNED) {
        if (rr == 0u) {
            uint ob0 = ob << 7u;
            #pragma unroll
            for (uint r = 0u; r < M; r++) {
                if (r < nr) {
                    device float *row = out + ulong(row_ids[r]) * n + ob0;
                    row[lcol] = acc0[r];
                    row[lcol + 8u] = acc1[r];
                }
            }
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rr == 0u) {
            #pragma unroll
            for (uint r = 0u; r < M; r++) {
                if (r < nr) {
                    xs[r][lcol] = acc0[r];
                    xs[r][lcol + 8u] = acc1[r];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd < nr) {
            uint r_out = row_ids[simd];
            uint base = (ob << 7u) + (lane << 2u);
            float4 sc = *(device const float4 *)(sv + ulong(e) * n + base);
            float4 y = tm_turn_out(tm_get4(&xs[simd][lane << 2u]), sc, lane);
            if (post == 1u) {
                y *= *(device const float4 *)(extra + base);
            } else if (post == 2u) {
                float4 ex = *(device const float4 *)(extra + ulong(r_out) * n + base);
                y = (y / (1.0f + exp(-y))) * ex;
            }
            *(device float4 *)(out + ulong(r_out) * n + base) = y;
        }
    }
}

#define TM_PICK_GRP_K(BOOK, M, KB, TURNED, POST)                                             \
    if (ek == 2u)                                                                            \
        tm_pick_grp_body<2u, BOOK, M, KB, TURNED>(                                           \
            x, w, mat, su, sv, extra, out, n, k, repeat, POST, e, ob, nr, tid, xs, row_ids); \
    else if (ek == 3u)                                                                       \
        tm_pick_grp_body<3u, BOOK, M, KB, TURNED>(                                           \
            x, w, mat, su, sv, extra, out, n, k, repeat, POST, e, ob, nr, tid, xs, row_ids); \
    else                                                                                     \
        tm_pick_grp_body<4u, BOOK, M, KB, TURNED>(                                           \
            x, w, mat, su, sv, extra, out, n, k, repeat, POST, e, ob, nr, tid, xs, row_ids);

#define TM_PICK_GRP_BOOK(BOOK, M, KB)                                                        \
    if (turned) {                                                                            \
        TM_PICK_GRP_K(BOOK, M, KB, true, post)                                               \
    } else {                                                                                 \
        TM_PICK_GRP_K(BOOK, M, KB, false, 0u)                                                \
    }

#define TM_PICK_GRP_GEN_M(M, KB)                                                             \
    if (book == TM_BOOK_PMCGX) {                                                             \
        TM_PICK_GRP_BOOK(TM_BOOK_PMCGX, M, KB)                                               \
    } else if (book == TM_BOOK_PMUL1X) {                                                     \
        TM_PICK_GRP_BOOK(TM_BOOK_PMUL1X, M, KB)                                              \
    } else if (book == TM_BOOK_PMUL1X_F16) {                                                 \
        TM_PICK_GRP_BOOK(TM_BOOK_PMUL1X_F16, M, KB)                                          \
    } else if (book == TM_BOOK_MUL1) {                                                       \
        TM_PICK_GRP_BOOK(TM_BOOK_MUL1, M, KB)                                                \
    } else {                                                                                 \
        TM_PICK_GRP_BOOK(TM_BOOK_MCG, M, KB)                                                 \
    }

#define TM_PICK_GRP_PAIR_KERNEL(NAME, BOOK)                                                  \
    kernel void NAME(TM_PICKED_ARGS) {                                                       \
        (void)book; (void)turned;                                                            \
        threadgroup float xs[8][128];                                                        \
        TM_PICK_TILE_START_EX(4u, true)                                                      \
        if (nr == 1u) {                                                                      \
            TM_PICK_GRP_K(BOOK, 1u, 8u, true, post)                                          \
        } else if (nr == 2u) {                                                               \
            TM_PICK_GRP_K(BOOK, 2u, 4u, true, post)                                          \
        } else if (nr == 3u) {                                                               \
            TM_PICK_GRP_K(BOOK, 3u, 2u, true, post)                                          \
        } else {                                                                             \
            TM_PICK_GRP_K(BOOK, 4u, 2u, true, post)                                          \
        }                                                                                    \
    }

// Grouped decode for rotated mixed-width experts.
TM_PICK_GRP_PAIR_KERNEL(tm_pickgrp_mul1_t, TM_BOOK_MUL1)
TM_PICK_GRP_PAIR_KERNEL(tm_pickgrp_pmcgx_t, TM_BOOK_PMCGX)
TM_PICK_GRP_PAIR_KERNEL(tm_pickgrp_pmul1x_t, TM_BOOK_PMUL1X)
TM_PICK_GRP_PAIR_KERNEL(tm_pickgrp_pmul1xf16_t, TM_BOOK_PMUL1X_F16)

// Grouped decode for any width, book and rotation.
kernel void tm_pickgrp_gen(TM_PICKED_ARGS) {
    threadgroup float xs[8][128];
    TM_PICK_TILE_START_EX(4u, true)
    if (nr == 1u) {
        TM_PICK_GRP_GEN_M(1u, 8u)
    } else if (nr == 2u) {
        TM_PICK_GRP_GEN_M(2u, 4u)
    } else {
        TM_PICK_GRP_GEN_M(4u, 2u)
    }
}

#define TM_PICK_PF_K(BOOK, TM, TURNED, POST)                                                 \
    if (ek == 2u)                                                                            \
        tm_pick_pf_body<2u, BOOK, TM, TURNED>(                                               \
            x, w, mat, su, sv, extra, out, n, k, repeat, POST, e, ob, nr, tid, xs, ws, row_ids); \
    else if (ek == 3u)                                                                       \
        tm_pick_pf_body<3u, BOOK, TM, TURNED>(                                               \
            x, w, mat, su, sv, extra, out, n, k, repeat, POST, e, ob, nr, tid, xs, ws, row_ids); \
    else                                                                                     \
        tm_pick_pf_body<4u, BOOK, TM, TURNED>(                                               \
            x, w, mat, su, sv, extra, out, n, k, repeat, POST, e, ob, nr, tid, xs, ws, row_ids);

#define TM_PICK_PF_BOOK(BOOK, TM)                                                            \
    if (turned) {                                                                            \
        TM_PICK_PF_K(BOOK, TM, true, post)                                                   \
    } else {                                                                                 \
        TM_PICK_PF_K(BOOK, TM, false, 0u)                                                    \
    }

#define TM_PICKMIX_PF_DISPATCH(BOOK, TM, MAX_TM)                                             \
    if (ek == 2u)                                                                            \
        tm_pickmix_pf_body<2u, BOOK, TM, MAX_TM>(                                            \
            x, w, mat, su, sv, extra, out, n, k, repeat, post, e, ob, nr, tid, xs, ws,       \
            row_ids);                                                                        \
    else if (ek == 3u)                                                                       \
        tm_pickmix_pf_body<3u, BOOK, TM, MAX_TM>(                                            \
            x, w, mat, su, sv, extra, out, n, k, repeat, post, e, ob, nr, tid, xs, ws,       \
            row_ids);                                                                        \
    else                                                                                     \
        tm_pickmix_pf_body<4u, BOOK, TM, MAX_TM>(                                            \
            x, w, mat, su, sv, extra, out, n, k, repeat, post, e, ob, nr, tid, xs, ws,       \
            row_ids);

#define TM_PICKMIX_PF_KERNEL(NAME, BOOK, MAX_TM)                                             \
    kernel void NAME(TM_PICKED_ARGS) {                                                       \
        (void)book; (void)turned;                                                            \
        threadgroup half xs[MAX_TM * 8u][128];                                               \
        threadgroup half ws[4][32 * TM_PF_WST_STRIDE];                                       \
        TM_PICK_TILE_START(MAX_TM * 8u)                                                      \
        if (MAX_TM > 2u && nr > 24u) {                                                       \
            TM_PICKMIX_PF_DISPATCH(BOOK, MAX_TM, MAX_TM)                                     \
        } else if (MAX_TM > 2u && nr > 16u) {                                                \
            TM_PICKMIX_PF_DISPATCH(BOOK, ((MAX_TM > 2u) ? 3u : MAX_TM), MAX_TM)              \
        } else if (nr > 8u) {                                                                \
            TM_PICKMIX_PF_DISPATCH(BOOK, 2u, MAX_TM)                                         \
        } else {                                                                             \
            TM_PICKMIX_PF_DISPATCH(BOOK, 1u, MAX_TM)                                         \
        }                                                                                    \
    }

#define TM_PICK_PF_GEN_KERNEL(NAME, TM)                                                      \
    kernel void NAME(TM_PICKED_ARGS) {                                                       \
        threadgroup float xs[TM * 8u][TM_XS_STRIDE];                                         \
        threadgroup float ws[8][16 * TM_WS_STRIDE];                                          \
        TM_PICK_TILE_START(TM * 8u)                                                          \
        if (book == TM_BOOK_PMCGX) {                                                         \
            TM_PICK_PF_BOOK(TM_BOOK_PMCGX, TM)                                               \
        } else if (book == TM_BOOK_PMUL1X) {                                                 \
            TM_PICK_PF_BOOK(TM_BOOK_PMUL1X, TM)                                              \
        } else if (book == TM_BOOK_PMUL1X_F16) {                                             \
            TM_PICK_PF_BOOK(TM_BOOK_PMUL1X_F16, TM)                                          \
        } else if (book == TM_BOOK_MUL1) {                                                   \
            TM_PICK_PF_BOOK(TM_BOOK_MUL1, TM)                                                \
        } else {                                                                             \
            TM_PICK_PF_BOOK(TM_BOOK_MCG, TM)                                                 \
        }                                                                                    \
    }

TM_PICKMIX_PF_KERNEL(tm_pickmix_pf16_mul1_t, TM_BOOK_MUL1, 2u)
TM_PICKMIX_PF_KERNEL(tm_pickmix_pf32_mul1_t, TM_BOOK_MUL1, 4u)
TM_PICKMIX_PF_KERNEL(tm_pickmix_pf16_pmcgx_t, TM_BOOK_PMCGX, 2u)
TM_PICKMIX_PF_KERNEL(tm_pickmix_pf32_pmcgx_t, TM_BOOK_PMCGX, 4u)
TM_PICKMIX_PF_KERNEL(tm_pickmix_pf16_pmul1x_t, TM_BOOK_PMUL1X, 2u)
TM_PICKMIX_PF_KERNEL(tm_pickmix_pf32_pmul1x_t, TM_BOOK_PMUL1X, 4u)
TM_PICKMIX_PF_KERNEL(tm_pickmix_pf16_pmul1xf16_t, TM_BOOK_PMUL1X_F16, 2u)
TM_PICKMIX_PF_KERNEL(tm_pickmix_pf32_pmul1xf16_t, TM_BOOK_PMUL1X_F16, 4u)
TM_PICK_PF_GEN_KERNEL(tm_pick_pf16_gen, 2u)
TM_PICK_PF_GEN_KERNEL(tm_pick_pf32_gen, 4u)
