// Fused auxiliary kernels for dense trellis chains.

// Hoisted dual half4 input transform for gate and up.
kernel void tm_turn_in_pf2(
    device const float *x [[buffer(0)]], device const float *su0 [[buffer(1)]],
    device const float *su1 [[buffer(2)]], device half4 *out [[buffer(3)]],
    constant uint &m [[buffer(4)]], constant uint &m_out [[buffer(5)]],
    constant uint &k [[buffer(6)]], constant uint &flags [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint simd = tid >> 5u, lane = tid & 31u, row = tg.y * 8u + simd, blk = tg.x;
    if (blk >= (k >> 7u) || row >= m_out) return;
    uint col = (blk << 7u) + (lane << 2u);
    ulong off = (ulong(row) * k + col) >> 2u;
    ulong stride = (ulong(m_out) * k) >> 2u;
    if (row >= m) {
        out[off] = half4(0.0h);
        out[stride + off] = half4(0.0h);
        return;
    }
    float4 xv = tm_load_x4(x, ulong(row) * k + col, (flags & 4u) != 0u);
    if (flags & 1u) {
        float4 v0 = tm_turn_in(xv, *(device const float4 *)(su0 + col), lane);
        float4 v1 = tm_turn_in(xv, *(device const float4 *)(su1 + col), lane);
        out[off] = half4(v0);
        out[stride + off] = half4(v1);
    } else {
        half4 h = half4(xv);
        out[off] = h;
        out[stride + off] = h;
    }
}

// Fused SwiGLU or clamped SwiGLU and half4 input transform.
kernel void tm_turn_in_swiglu(
    device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
    device const float *suh [[buffer(2)]], device half4 *out [[buffer(3)]],
    constant uint &m [[buffer(4)]], constant uint &k [[buffer(5)]],
    constant uint &flags [[buffer(6)]], constant float &cap [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint simd = tid >> 5u, lane = tid & 31u, row = tg.y * 8u + simd, blk = tg.x;
    if (blk >= (k >> 7u)) return;
    uint col = (blk << 7u) + (lane << 2u);
    if (row >= m) {
        if (flags & 2u) out[(ulong(row) * k + col) >> 2u] = half4(0.0h);
        return;
    }
    ulong off = ulong(row) * k + col;
    float4 gv = tm_load_x4(gate, off, (flags & 4u) != 0u);
    float4 uv = tm_load_x4(up, off, (flags & 8u) != 0u);
    float4 xv = tm_gated_act(gv, uv, (flags >> 4u) & 3u, cap);
    if (flags & 1u) xv = tm_turn_in(xv, *(device const float4 *)(suh + col), lane);
    out[off >> 2u] = half4(xv);
}

// Fused dual dense split-K reduce, gated activation, and optional turn-in.
kernel void tm_reduce_gated(
    device const float *g_part [[buffer(0)]], device const float *u_part [[buffer(1)]],
    device const float *g_svh [[buffer(2)]], device const float *u_svh [[buffer(3)]],
    device const float *d_suh [[buffer(4)]], device float *out [[buffer(5)]],
    constant uint &m [[buffer(6)]], constant uint &m_out [[buffer(7)]],
    constant uint &k [[buffer(8)]], constant uint &g_ks [[buffer(9)]],
    constant uint &u_ks [[buffer(10)]], constant uint &flags [[buffer(11)]],
    constant float &cap [[buffer(12)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint nwarps [[simdgroups_per_threadgroup]]) {
    uint ob = tg.x;
    if (ob >= (k >> 7u)) return;
    uint simd = tid >> 5u, lane = tid & 31u, base = (ob << 7u) + (lane << 2u);
    bool g_turn = (flags & 1u) != 0u, g_sc_on = (flags & 2u) != 0u;
    bool u_turn = (flags & 4u) != 0u, u_sc_on = (flags & 8u) != 0u;
    bool d_turn = (flags & 16u) != 0u, emit_h = (flags & 32u) != 0u;
    uint act = (flags >> 8u) & 3u, rpt = (flags >> 12u) & 255u;
    float4 gsc = g_sc_on ? *(device const float4 *)(g_svh + base) : float4(1.0f);
    float4 usc = u_sc_on ? *(device const float4 *)(u_svh + base) : float4(1.0f);
    float4 dsu = (emit_h && d_turn) ? *(device const float4 *)(d_suh + base) : float4(1.0f);
    uint r0 = tg.y * rpt, r1 = min(m_out, r0 + rpt);
    ulong p_stride = ulong(m) * 128u;
    ulong g_ob = ulong(ob) * g_ks * p_stride + (lane << 2u);
    ulong u_ob = ulong(ob) * u_ks * p_stride + (lane << 2u);
    for (uint r = r0 + simd; r < r1; r += nwarps) {
        ulong out_off = ulong(r) * k + base;
        if (r >= m) {
            if (emit_h) ((device half4 *)out)[out_off >> 2u] = half4(0.0h);
            continue;
        }
        ulong row_off = ulong(r) * 128u;
        float4 gv = tm_sum_p4(g_part + g_ob + row_off, p_stride, 0ull, g_ks);
        if (g_turn) gv = tm_turn_out(gv, gsc, lane);
        float4 uv = tm_sum_p4(u_part + u_ob + row_off, p_stride, 0ull, u_ks);
        if (u_turn) uv = tm_turn_out(uv, usc, lane);
        float4 xv = tm_gated_act(gv, uv, act, cap);
        if (emit_h) {
            if (d_turn) xv = tm_turn_in(xv, dsu, lane);
            ((device half4 *)out)[out_off >> 2u] = half4(xv);
        } else {
            *(device float4 *)(out + out_off) = xv;
        }
    }
}
