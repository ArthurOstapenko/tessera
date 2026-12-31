// Fused auxiliary kernels for grouped picked trellis MoE chains.

// Applies gated post-ops with an explicit up value.
static inline float4 tm_pick_post_val(float4 y, uint post, float cap, float4 other) {
    if (post == 2u) return (y / (1.0f + exp(-y))) * other;
    if (post == 4u) {
        float4 h = (cap * tm_tanh4(y * (1.0f / cap))) * 0.5f;
        return (h + h * tm_tanh4(y * 0.5f)) * other;
    }
    if (post == 7u) {
        float4 g = min(y, float4(cap));
        return (g / (1.0f + exp(-g))) * other;
    }
    return y;
}

// Decoded tile metadata for compact grouped pre-turn kernels.
struct TmPgMeta {
    uint b;
    uint start;
    uint nr;
    device const uint *order;
};

static inline TmPgMeta tm_pg_meta(
    device const uint *ids, uint rows, uint count, uint bm, uint t) {
    uint max_tiles = min(rows, rows / bm + count + 1u);
    return {
        ids[1u + 3u * t],
        ids[2u + 3u * t],
        ids[3u + 3u * t],
        ids + 1u + 3u * max_tiles,
    };
}

static inline uint tm_pg_pad_h(uint nr) {
    return (nr <= 8u) ? 8u : ((nr <= 16u) ? 16u : ((nr <= 32u) ? 32u : ((nr <= 48u) ? 48u : 64u)));
}

static inline void tm_pg_put_swiz(
    device half *xt, uint blk, uint nr, uint r, uint lane, float4 v) {
    ulong dst = ulong(blk * nr + r) * 32ull + tm_swiz_off(lane);
    ((device half4 *)xt)[dst] = tm_swiz_half4(v, lane);
}

// Dual compact Hadamard pre-turn for sibling gate and up projections.
kernel void tm_pick_turn_pg2(
    device const float *x [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device const float *su0 [[buffer(2)]], device const float *su1 [[buffer(3)]],
    device half *xh [[buffer(4)]], constant uint &rows [[buffer(5)]],
    constant uint &k [[buffer(6)]], constant uint &count [[buffer(7)]],
    constant uint &repeat [[buffer(8)]], constant uint &bm [[buffer(9)]],
    constant uint &su_modes [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint blk = tg.x, t = tg.y;
    if (t >= ids[0] || blk >= (k >> 7u)) return;
    TmPgMeta m = tm_pg_meta(ids, rows, count, bm, t);
    if (m.b == count) return;
    uint simd = tid >> 5u, lane = tid & 31u, col = (blk << 7u) + (lane << 2u);
    ulong s_off = ulong(m.b) * k + col;
    device half *xt0 = xh + ulong(m.start) * 2ull * ulong(k);
    device half *xt1 = xt0 + ulong(rows) * 2ull * ulong(k);
    if (m.nr < ((su_modes & 16u) ? 5u : 4u)) {
        if (simd >= m.nr) return;
        float4 xv = *(device const float4 *)(x + ulong(m.order[m.start + simd] / repeat) * k + col);
        float4 sc0 = tm_load_scale4(su0, s_off, su_modes & 3u);
        float4 sc1 = tm_load_scale4(su1, s_off, (su_modes >> 2u) & 3u);
        tm_pg_put_swiz(xt0, blk, m.nr, simd, lane, tm_turn_in(xv, sc0, lane));
        tm_pg_put_swiz(xt1, blk, m.nr, simd, lane, tm_turn_in(xv, sc1, lane));
        return;
    }
    float4 sc0 = tm_load_scale4(su0, s_off, su_modes & 3u);
    float4 sc1 = tm_load_scale4(su1, s_off, (su_modes >> 2u) & 3u);
    uint h = tm_pg_pad_h(m.nr);
    for (uint r = simd; r < h; r += 4u) {
        half4 o0 = half4(0.0h), o1 = half4(0.0h);
        if (r < m.nr) {
            float4 xv = *(device const float4 *)(x + ulong(m.order[m.start + r] / repeat) * k + col);
            o0 = half4(tm_turn_in(xv, sc0, lane));
            o1 = half4(tm_turn_in(xv, sc1, lane));
        }
        ulong dst = ulong(r) * k + col;
        *(device half4 *)(xt0 + dst) = o0;
        *(device half4 *)(xt1 + dst) = o1;
    }
}

// Fused dual split-K reduce, gated post-op, and down compact pre-turn.
kernel void tm_pick_redturn2(
    device const float *up_part [[buffer(0)]], device const float *gate_part [[buffer(1)]],
    device const uint *ids [[buffer(2)]], device const float *up_sv [[buffer(3)]],
    device const float *gate_sv [[buffer(4)]], device const float *down_su [[buffer(5)]],
    device half *xh [[buffer(6)]], constant uint &rows [[buffer(7)]],
    constant uint &n [[buffer(8)]], constant uint &count [[buffer(9)]],
    constant uint &bm [[buffer(10)]], constant uint &ks [[buffer(11)]],
    constant uint &posts [[buffer(12)]], constant float &up_cap [[buffer(13)]],
    constant float &gate_cap [[buffer(14)]], constant uint &scale_modes [[buffer(15)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint ob = tg.x, t = tg.y;
    if (t >= ids[0] || ob >= (n >> 7u)) return;
    TmPgMeta m = tm_pg_meta(ids, rows, count, bm, t);
    if (m.b == count) return;
    uint simd = tid >> 5u, lane = tid & 31u, col = (ob << 7u) + (lane << 2u);
    ulong s_off = ulong(m.b) * n + col;
    uint up_post = posts & 15u, gate_post = (posts >> 4u) & 15u;
    ulong stride = ulong(rows) * n;
    device half *xt = xh + ulong(m.start) * 2ull * ulong(n);
    if (m.nr < ((scale_modes & 64u) ? 5u : 4u)) {
        if (simd >= m.nr) return;
        ulong off = ulong(m.order[m.start + simd]) * n + col;
        float4 us = tm_sum_p4(up_part, stride, off, ks);
        float4 gs = tm_sum_p4(gate_part, stride, off, ks);
        float4 usv = tm_load_scale4(up_sv, s_off, scale_modes & 3u);
        float4 gsv = tm_load_scale4(gate_sv, s_off, (scale_modes >> 2u) & 3u);
        float4 dsu = tm_load_scale4(down_su, s_off, (scale_modes >> 4u) & 3u);
        float4 uv = tm_pick_post_cap(tm_turn_out(us, usv, lane), up_post, up_cap, nullptr, col, off);
        float4 gv = tm_turn_out(gs, gsv, lane);
        float4 v = tm_turn_in(tm_pick_post_val(gv, gate_post, gate_cap, uv), dsu, lane);
        tm_pg_put_swiz(xt, ob, m.nr, simd, lane, v);
        return;
    }
    float4 usv = tm_load_scale4(up_sv, s_off, scale_modes & 3u);
    float4 gsv = tm_load_scale4(gate_sv, s_off, (scale_modes >> 2u) & 3u);
    float4 dsu = tm_load_scale4(down_su, s_off, (scale_modes >> 4u) & 3u);
    uint h = tm_pg_pad_h(m.nr);
    for (uint r = simd; r < h; r += 4u) {
        float4 v = float4(0.0f);
        if (r < m.nr) {
            ulong off = ulong(m.order[m.start + r]) * n + col;
            float4 us = tm_sum_p4(up_part, stride, off, ks);
            float4 gs = tm_sum_p4(gate_part, stride, off, ks);
            float4 uv = tm_pick_post_cap(tm_turn_out(us, usv, lane), up_post, up_cap, nullptr, col, off);
            float4 gv = tm_turn_out(gs, gsv, lane);
            v = tm_turn_in(tm_pick_post_val(gv, gate_post, gate_cap, uv), dsu, lane);
        }
        *(device half4 *)(xt + ulong(r) * n + col) = half4(v);
    }
}
