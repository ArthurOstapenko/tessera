// Fused inline up + gate + gated activation + down pre-turn (`ks = 1`).

// Runs one 4-tile pipelined swizzled k3 loop for `M <= 3`.
template <uint M>
static inline void guact_swiz_kloop(
    device const half *xt, device const uchar *w, device const uchar *mat,
    uint n, uint k, uint ob, uint simd, uint lane,
    thread float acc0[M], thread float acc1[M]) {
    constexpr uint K2 = 6u, BOOK = TM_BOOK_PMUL1X_F16;
    uint rr = lane & 3u;
    TmWalk walk = tm_picked_walk<K2, BOOK>(w, mat, n, k, ob);
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint sh = wm.sh, rsh = 32u - sh, rsh3 = 26u - sh;
    #pragma unroll
    for (uint r = 0u; r < M; r++) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    if (walk.blocks > 0u) {
        TmPgK3Ptrs kp = tm_pg_k3_ptrs(walk, simd, wm);
        device const uint *p0 = kp.p0, *p1 = kp.p1;
        ulong wstride = kp.stride;
        device const half4 *xh4 = (device const half4 *)xt + rr;
        uint w0a[4], w1a[4], w0b[4], w1b[4];
        tm_pg_k3_load<4u>(p0, p1, 0u, w0a, w1a);
        for (uint b = 0u; b < walk.blocks; b++) {
            bool has_nxt = (b + 1u) < walk.blocks;
            half2 h0[M], h1[M];
            #pragma unroll
            for (uint r = 0u; r < M; r++) { h0[r] = half2(0.0h); h1[r] = half2(0.0h); }
            tm_pg_k3_load<4u>(p0, p1, 768u, w0b, w1b);
            tm_pg_k3_step<M, 4u>(w0a, w1a, sh, rsh, rsh3, xh4, 0u, h0, h1);
            if (has_nxt) {
                p0 += wstride;
                p1 += wstride;
                tm_pg_k3_load<4u>(p0, p1, 0u, w0a, w1a);
            }
            tm_pg_k3_step<M, 4u>(w0b, w1b, sh, rsh, rsh3, xh4, 4u, h0, h1);
            #pragma unroll
            for (uint r = 0u; r < M; r++) {
                acc0[r] += float(h0[r].x) + float(h0[r].y);
                acc1[r] += float(h1[r].x) + float(h1[r].y);
            }
            xh4 += M * 32u;
        }
    }
    float bscale = tm_book_scale<BOOK>();
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        acc0[r] += simd_shuffle_xor(acc0[r], ushort(1u));
        acc0[r] += simd_shuffle_xor(acc0[r], ushort(2u));
        acc1[r] += simd_shuffle_xor(acc1[r], ushort(1u));
        acc1[r] += simd_shuffle_xor(acc1[r], ushort(2u));
        acc0[r] *= bscale;
        acc1[r] *= bscale;
    }
}

// Fused scalar up + gate + activation for `nr <= 3`.
template <uint M>
static inline void guact_swiz(
    device const half *xt_u, device const half *xt_g,
    device const uchar *up_w, device const uchar *up_mat,
    device const uchar *gate_w, device const uchar *gate_mat,
    device const float *up_sv, device const float *gate_sv, device const float *down_su,
    device half *down_xh, uint n, uint k, uint posts, float up_cap, float gate_cap,
    uint scale_modes, uint e, uint ob, uint tile_start, uint tid, threadgroup float *os) {
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    uint lcol = (simd << 4u) + cc;
    float acc0[M], acc1[M];
    for (uint p = 0u; p < 2u; p++) {
        guact_swiz_kloop<M>(
            p ? xt_g : xt_u, p ? gate_w : up_w, p ? gate_mat : up_mat,
            n, k, ob, simd, lane, acc0, acc1);
        if (rr == 0u) {
            #pragma unroll
            for (uint r = 0u; r < M; r++) {
                os[(p * M + r) * 128u + lcol] = acc0[r];
                os[(p * M + r) * 128u + lcol + 8u] = acc1[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd < M) {
        uint col = (ob << 7u) + (lane << 2u);
        ulong s_off = ulong(e) * n + col;
        float4 us = tm_get4(os + simd * 128u + (lane << 2u));
        float4 gs = tm_get4(os + (M + simd) * 128u + (lane << 2u));
        float4 usv = tm_load_scale4(up_sv, s_off, scale_modes & 3u);
        float4 gsv = tm_load_scale4(gate_sv, s_off, (scale_modes >> 2u) & 3u);
        float4 dsu = tm_load_scale4(down_su, s_off, (scale_modes >> 4u) & 3u);
        uint up_post = posts & 15u, gate_post = (posts >> 4u) & 15u;
        float4 uv = tm_pick_post_cap(tm_turn_out(us, usv, lane), up_post, up_cap, nullptr, col, 0ull);
        float4 gv = tm_turn_out(gs, gsv, lane);
        float4 v = tm_turn_in(tm_pick_post_val(gv, gate_post, gate_cap, uv), dsu, lane);
        device half *xt = down_xh + (ulong(tile_start) * ulong(n)) * 2ull;
        ((device half4 *)xt)[ulong(ob * M + simd) * 32ull + tm_swiz_off(lane)] = tm_swiz_half4(v, lane);
    }
}

// Emits one `H1 <= 16` fused gate+up slice to `down_xh`.
template <uint H1, typename Acc>
static inline void guact_emit(
    thread Acc &acc_u, thread Acc &acc_g,
    device const float *up_sv, device const float *gate_sv, device const float *down_su,
    device half *down_xh, uint n, uint posts, float up_cap, float gate_cap,
    uint scale_modes, uint e, uint ob, uint nr, uint r_base,
    uint simd, uint lane, threadgroup float *os, uint tile_start) {
    using TgF = tensor<threadgroup float, extents<int32_t, 16, int32_t(H1)>, tensor_inline>;
    float bscale = tm_book_scale<TM_BOOK_PMUL1X_F16>();
    uint col = (ob << 7u) + (lane << 2u);
    ulong s_off = ulong(e) * n + col;
    float4 usv = tm_load_scale4(up_sv, s_off, scale_modes & 3u);
    float4 gsv = tm_load_scale4(gate_sv, s_off, (scale_modes >> 2u) & 3u);
    float4 dsu = tm_load_scale4(down_su, s_off, (scale_modes >> 4u) & 3u);
    uint up_post = posts & 15u, gate_post = (posts >> 4u) & 15u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TgF tu(os + simd * 16u, extents<int32_t, 16, int32_t(H1)>(), array<int32_t, 2>({1, 128}));
    TgF tg(os + H1 * 128u + simd * 16u, extents<int32_t, 16, int32_t(H1)>(), array<int32_t, 2>({1, 128}));
    acc_u.store(tu);
    acc_g.store(tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half *xt = down_xh + (ulong(tile_start) * ulong(n)) * 2ull;
    #pragma unroll
    for (uint ri = 0u; ri < H1 / 8u; ri++) {
        uint r = simd + ri * 8u, gr = r_base + r;
        float4 v = float4(0.0f);
        if (gr < nr) {
            float4 us = float4(*(threadgroup const packed_float4 *)(os + r * 128u + (lane << 2u))) * bscale;
            float4 gs = float4(*(threadgroup const packed_float4 *)(os + (H1 + r) * 128u + (lane << 2u))) * bscale;
            float4 uv = tm_pick_post_cap(tm_turn_out(us, usv, lane), up_post, up_cap, nullptr, col, 0ull);
            float4 gv = tm_turn_out(gs, gsv, lane);
            v = tm_turn_in(tm_pick_post_val(gv, gate_post, gate_cap, uv), dsu, lane);
        }
        *(device half4 *)(xt + ulong(gr) * n + col) = half4(v);
    }
}

// Fused NAX gate+up activation for one `H1 <= 16` slice.
template <uint H1, uint WS>
static inline void guact_nax_slice(
    device const half *xt_u, device const half *xt_g,
    device const uchar *up_w, device const uchar *up_mat,
    device const uchar *gate_w, device const uchar *gate_mat,
    device const float *up_sv, device const float *gate_sv, device const float *down_su,
    device half *down_xh, uint n, uint k, uint posts, float up_cap, float gate_cap,
    uint scale_modes, uint e, uint ob, uint nr, uint r_base, uint tile_start, uint tid,
    threadgroup half *ws, threadgroup float *os) {
    constexpr uint K2 = 6u, BOOK = TM_BOOK_PMUL1X_F16;
    using Ta1 = tensor<device half, extents<int32_t, 32, int32_t(H1)>, tensor_inline>;
    using TbS = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    uint simd = tid >> 5u, lane = tid & 31u;
    TmWalk walk_u = tm_picked_walk<K2, BOOK>(up_w, up_mat, n, k, ob);
    TmWalk walk_g = tm_picked_walk<K2, BOOK>(gate_w, gate_mat, n, k, ob);
    threadgroup half *ws_sg = ws + simd * (2u * 16u * WS);
    constexpr auto desc = matmul2d_descriptor(
        H1, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    ulong row_off = ulong(r_base) * k;
    auto au = tm_pg_acc<Ta1, TbS>(op);
    tm_pgtx_sg_kloop<H1, WS, false, false>(xt_u + row_off, walk_u, k, simd, lane, ws_sg, op, au, au);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto ag = tm_pg_acc<Ta1, TbS>(op);
    tm_pgtx_sg_kloop<H1, WS, false, false>(xt_g + row_off, walk_g, k, simd, lane, ws_sg, op, ag, ag);
    guact_emit<H1>(au, ag, up_sv, gate_sv, down_su, down_xh, n, posts, up_cap, gate_cap,
        scale_modes, e, ob, nr, r_base, simd, lane, os, tile_start);
}

#define TM_PG_GUACT_ARGS                                                                         \
    device const uchar *up_w [[buffer(0)]], device const uchar *gate_w [[buffer(1)]],            \
    device const uint *ids [[buffer(2)]], device const half *xh [[buffer(3)]],                   \
    device const float *up_sv [[buffer(4)]], device const float *gate_sv [[buffer(5)]],          \
    device const float *down_su [[buffer(6)]], device half *down_xh [[buffer(7)]],               \
    constant uint &rows [[buffer(8)]], constant uint &n [[buffer(9)]],                           \
    constant uint &k [[buffer(10)]], constant uint &count [[buffer(11)]],                        \
    constant uint &posts [[buffer(12)]], constant float &up_cap [[buffer(13)]],                  \
    constant float &gate_cap [[buffer(14)]], constant uint &scale_modes [[buffer(15)]],          \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

template <uint WS>
static inline void guact_body(
    device const uchar *up_w, device const uchar *gate_w, device const uint *ids,
    device const half *xh, device const float *up_sv, device const float *gate_sv,
    device const float *down_su, device half *down_xh, uint rows, uint n, uint k,
    uint count, uint posts, float up_cap, float gate_cap, uint scale_modes,
    uint3 tg, uint tid, threadgroup half *ws, threadgroup float *os) {
    uint ob = tg.x, t = tg.y;
    if (ob >= (n >> 7u) || t >= ids[0]) return;
    device const uint *meta = ids + 1u + 3u * t;
    uint b = meta[0], start = meta[1], nr = meta[2];
    if (b == count || nr == 0u) return;
    uint ek;
    device const uchar *up_mat = tm_picked_mat(up_w, n, k, 6u, TM_BOOK_PMUL1X_F16, b, ek);
    device const uchar *gate_mat = tm_picked_mat(gate_w, n, k, 6u, TM_BOOK_PMUL1X_F16, b, ek);
    device const half *xt_u = xh + (ulong(start) * ulong(k)) * 2ull;
    device const half *xt_g = xh + (ulong(start + rows) * ulong(k)) * 2ull;
    #define GUACT_SW(M_V)                                                                        \
        guact_swiz<M_V>(xt_u, xt_g, up_w, up_mat, gate_w, gate_mat, up_sv, gate_sv, down_su,     \
            down_xh, n, k, posts, up_cap, gate_cap, scale_modes, b, ob, start, tid, os)
    #define GUACT_NX(H_V, R_BASE)                                                                \
        guact_nax_slice<H_V, WS>(xt_u, xt_g, up_w, up_mat, gate_w, gate_mat, up_sv, gate_sv,     \
            down_su, down_xh, n, k, posts, up_cap, gate_cap, scale_modes, b, ob, nr, R_BASE,     \
            start, tid, ws, os)
    if (nr == 1u) { GUACT_SW(1u); }
    else if (nr == 2u) { GUACT_SW(2u); }
    else if (nr == 3u) { GUACT_SW(3u); }
    else if (nr <= 8u) { GUACT_NX(8u, 0u); }
    else {
        for (uint r_base = 0u; r_base < nr; r_base += 16u) {
            if (r_base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            GUACT_NX(16u, r_base);
        }
    }
    #undef GUACT_SW
    #undef GUACT_NX
}

#define TM_PG_GUACT_KERNEL(NAME, WS_VAL)                                                         \
    kernel void NAME(TM_PG_GUACT_ARGS) {                                                         \
        threadgroup union { half ws[2u * 128u * WS_VAL]; float os[32u * 128u]; } scratch;        \
        guact_body<WS_VAL>(up_w, gate_w, ids, xh, up_sv, gate_sv, down_su, down_xh,              \
            rows, n, k, count, posts, up_cap, gate_cap, scale_modes, tg, tid,                    \
            scratch.ws, scratch.os);                                                             \
    }

TM_PG_GUACT_KERNEL(tm_pg32guact_s16_k3_t, 32u)
TM_PG_GUACT_KERNEL(tm_pg32guact_w40_k3_t, 40u)
