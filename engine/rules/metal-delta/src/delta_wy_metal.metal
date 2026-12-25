#if __METAL_VERSION__ >= 400

constant uint DM_WY_THREADS = 256u;
constant uint DM_WY_REC_SG = 4u;
constant float DM_WY_LIMIT = 1.0e6f;

template <uint C, uint DK>
struct DmWyPrepSmem {
    static constexpr constant uint W = (C > 32u || DK > 64u) ? 4096u : 2048u;
    float g_cum[C];
    float exp_g[C];
    float exp_last[C];
    float beta[C];
    atomic_uint bad;
    // K, then M21, Cq, K again, F1 and F2.
    alignas(16) bfloat a[C * DK];
    // Half of Q, triangular blocks, T, then R tiles.
    union {
        alignas(16) bfloat w[W];
        alignas(16) float tri[C / 32u][1024];
    } u;
};
static_assert(sizeof(DmWyPrepSmem<64u, 128u>) <= 25856u, "DmWyPrepSmem<64,128>");
static_assert(sizeof(DmWyPrepSmem<32u, 128u>) <= 17408u, "DmWyPrepSmem<32,128>");
static_assert(sizeof(DmWyPrepSmem<64u, 64u>) <= 17664u, "DmWyPrepSmem<64,64>");
static_assert(sizeof(DmWyPrepSmem<32u, 64u>) <= 9216u, "DmWyPrepSmem<32,64>");

constant ushort DM_NO_RUN = 0xFFFFu;

// Words of `[D; Q']`, then `[B; Y0]`, then the meta.
static inline ulong dm_prep_stride(uint c_sz, uint dk, uint dv_pad) {
    return ulong((dk + c_sz) * (dk + dv_pad) + 8u);
}

// Finds this thread's runs of four columns.
template <uint RUNS, uint STRIDE, typename CT>
static inline bool dm_runs(thread const CT &ct, thread ushort (&at)[RUNS]) {
    uint cap = ct.get_capacity();
    bool ok = cap == RUNS * 4u;
    #pragma unroll
    for (uint r = 0u; r < RUNS; r++) {
        ushort4 a = ushort4(DM_NO_RUN);
        #pragma unroll
        for (uint u = 0u; u < 4u; u++) {
            uint16_t i = uint16_t(r * 4u + u);
            if (i < cap && ct.is_valid_element(i)) {
                auto x = ct.get_multidimensional_index(i);
                a[u] = ushort(uint(x[1]) * STRIDE + uint(x[0]));
            }
        }
        bool none = all(a == ushort4(DM_NO_RUN));
        bool run = (a.x & 3u) == 0u && all(a == a.x + ushort4(0, 1, 2, 3));
        ok = ok && (none || run);
        at[r] = (none || !run) ? DM_NO_RUN : a.x;
    }
    return ok;
}

template <typename CT>
static inline float4 dm_run4(thread const CT &ct, uint r) {
    uint16_t i = uint16_t(r * 4u);
    return float4(ct[i], ct[i + 1], ct[i + 2], ct[i + 3]);
}

// Loads N vectors at once so their latencies overlap.
template <uint N>
static inline void dm_load_vecs(
    device const uchar *src, thread const ulong (&off)[N], uint bf, thread float4 (&dst)[N]) {
    if (bf) {
        ushort4 raw[N];
        #pragma unroll
        for (uint i = 0u; i < N; i++) raw[i] = *(device const ushort4 *)(src + (off[i] << 1u));
        #pragma unroll
        for (uint i = 0u; i < N; i++) dst[i] = as_type<float4>(uint4(raw[i]) << 16u);
    } else {
        #pragma unroll
        for (uint i = 0u; i < N; i++) dst[i] = *(device const float4 *)(src + (off[i] << 2u));
    }
}

// Inverts a unit lower-triangular 32x32 block, one row per lane.
static inline void dm_invert32(threadgroup float *m, uint lane) {
    uint hi = lane & 16u;
    float4 a[8], d[4], x[4], y[4], z[4];
    #pragma unroll
    for (uint g = 0u; g < 8u; g++) a[g] = *(threadgroup const float4 *)(m + lane * 32u + g * 4u);
    #pragma unroll
    for (uint g = 0u; g < 4u; g++) {
        d[g] = hi ? a[g + 4u] : a[g];
        x[g] = float4(uint4(g * 4u) + uint4(0u, 1u, 2u, 3u) == uint4(lane & 15u));
        y[g] = z[g] = float4(0.0f);
    }
    // Both halves first invert their own diagonal block.
    #pragma unroll
    for (uint c = 0u; c < 15u; c++) {
        float f = -d[c >> 2u][c & 3u];
        #pragma unroll
        for (uint g = 0u; g * 4u <= c; g++) {
            x[g] = fma(float4(f), simd_shuffle(x[g], ushort(hi + c)), x[g]);
        }
    }
    // Then y = M21 T11 and T21 = -T22 y.
    #pragma unroll
    for (uint c = 0u; c < 16u; c++) {
        float f = a[c >> 2u][c & 3u];
        #pragma unroll
        for (uint g = 0u; g * 4u <= c; g++) {
            y[g] = fma(float4(f), simd_broadcast(x[g], ushort(c)), y[g]);
        }
    }
    #pragma unroll
    for (uint c = 0u; c < 16u; c++) {
        float f = -x[c >> 2u][c & 3u];
        #pragma unroll
        for (uint g = 0u; g < 4u; g++) {
            z[g] = fma(float4(f), simd_broadcast(y[g], ushort(16u + c)), z[g]);
        }
    }
    #pragma unroll
    for (uint g = 0u; g < 4u; g++) {
        *(threadgroup float4 *)(m + lane * 32u + g * 4u) = hi ? z[g] : x[g];
        *(threadgroup float4 *)(m + lane * 32u + 16u + g * 4u) = hi ? x[g] : float4(0.0f);
    }
}

// Loads one 64-column value tile, scaled by the row rates.
template <uint YR>
static inline void dm_load_vtile(
    device const uchar *v, thread const ulong (&vo)[YR], thread const ushort (&ya)[YR],
    thread const float (&br)[YR], uint col0, uint width, uint bf, thread bfloat4 (&dst)[YR]) {
    ulong off[YR];
    float4 vf[YR];
    #pragma unroll
    for (uint r = 0u; r < YR; r++) off[r] = vo[r] + ulong(min(col0 + (ya[r] & 60u), width - 4u));
    dm_load_vecs<YR>(v, off, bf, vf);
    #pragma unroll
    for (uint r = 0u; r < YR; r++) {
        dst[r] = (col0 + (ya[r] & 60u) < width) ? bfloat4(vf[r] * br[r]) : bfloat4(bfloat(0.0f));
    }
}

template <uint C, uint DK>
static inline void dm_prep_body(
    device const uchar *q,
    device const uchar *k,
    device const uchar *v,
    device const uchar *decay,
    device const uchar *rate,
    device const uint *scan_buf,
    device bfloat *preps,
    float scale,
    uint seqs,
    uint heads,
    uint kv_heads,
    uint width,
    uint io,
    uint2 tg,
    uint tid,
    threadgroup DmWyPrepSmem<C, DK> &sm) {
    constexpr uint H = C / 32u, J = DK / 64u, YR = C / 16u, XR = DK / 16u;
    const uint4 step4 = uint4(0u, 1u, 2u, 3u);
    uint cid = tg.x, head = tg.y, sg = tid >> 5u, lane = tid & 31u;
    uint n_chunks = scan_buf[0];
    if (cid >= n_chunks || head >= heads) return;
    device const WyChunkDescT<C> &desc =
        ((device const WyChunkDescT<C> *)(scan_buf + wy_descs_off(seqs)))[cid];
    uint cnt = desc.cnt;
    if (desc.dup_r != 0xFFFFFFFFu || cnt <= 1u) return;

    uint qb = io & 1u, kb = (io >> 1u) & 1u, vb = (io >> 2u) & 1u;
    uint db = (io >> 3u) & 1u, bb = (io >> 4u) & 1u;
    uint kh = head / (heads / kv_heads);
    uint dv_pad = (width + 31u) & ~31u;
    ulong stride = dm_prep_stride(C, DK, dv_pad);
    device bfloat *p_a = preps + (ulong(head) * ulong(n_chunks) + ulong(cid)) * stride;
    device bfloat *p_r = p_a + (DK + C) * DK;
    device float *p_meta_f = (device float *)(p_a + (stride - 8ull));
    device uint *p_meta_u = (device uint *)p_meta_f;

    WyMul<32u, C, DK, false, true, 8u> qk_mul;
    WyMul<C, C, DK, false, true, 8u> kk_mul;
    WyMul<32u, 32u, 32u, false, false, 8u> tri_mul;
    WyMul<C, C, C, false, false, 8u> f2_mul;
    WyMul<DK, C, C, true, false, 8u> f1_mul;
    WyMul<DK, 64u, C, false, false, 8u> x_mul;
    WyMul<C, 64u, C, false, false, 8u> y_mul;
    using WyTgF = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
    auto c0 = qk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    auto c1 = qk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    auto kk = kk_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    auto t21 = tri_mul.template get_destination_cooperative_tensor<WyTgF, WyTgF, float>();
    auto f2 = f2_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    auto f1 = f1_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    auto x = x_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    auto y = y_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    ushort c_at[2], kk_at[YR], t_at[2], f2_at[YR], f1_at[XR], x_at[XR], y_at[YR];
    bool local_bad = !dm_runs<2u, C>(c0, c_at);
    local_bad |= !dm_runs<YR, C>(kk, kk_at);
    local_bad |= !dm_runs<2u, 32u>(t21, t_at);
    local_bad |= !dm_runs<YR, C>(f2, f2_at);
    local_bad |= !dm_runs<XR, C>(f1, f1_at);
    local_bad |= !dm_runs<XR, 64u>(x, x_at);
    local_bad |= !dm_runs<YR, 64u>(y, y_at);

    // Each thread loads what its query output tile needs.
    uint row[YR];
    bool live[YR];
    ulong off[YR * J], vo[YR];
    #pragma unroll
    for (uint r = 0u; r < YR; r++) {
        row[r] = (y_at[r] == DM_NO_RUN) ? 0u : y_at[r] / 64u;
        live[r] = y_at[r] != DM_NO_RUN && row[r] < cnt;
        uint src = desc.row_idx[live[r] ? row[r] : 0u];
        #pragma unroll
        for (uint j = 0u; j < J; j++) {
            off[r * J + j] = (ulong(src) * ulong(kv_heads) + ulong(kh)) * ulong(DK) + ulong(j * 64u + (y_at[r] & 60u));
        }
        vo[r] = (ulong(src) * ulong(heads) + ulong(head)) * ulong(width);
    }
    float4 kf[YR * J], qf[YR * J];
    dm_load_vecs<YR * J>(k, off, kb, kf);
    dm_load_vecs<YR * J>(q, off, qb, qf);

    if (tid == 0u) atomic_store_explicit(&sm.bad, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float g[H], b[H], cum[H], acc = 0.0f, pos = 0.0f;
        bool odd = !isfinite(scale) || fabs(scale) > 64.0f;
        #pragma unroll
        for (uint h = 0u; h < H; h++) {
            uint t = lane + 32u * h;
            ulong at = ulong(desc.row_idx[(t < cnt) ? t : 0u]) * ulong(heads) + ulong(head);
            g[h] = slot_load1(decay, at, db);
            b[h] = slot_load1(rate, at, bb);
        }
        #pragma unroll
        for (uint h = 0u; h < H; h++) {
            bool on = lane + 32u * h < cnt;
            float gv = on ? g[h] : 0.0f, gc = max(gv, -104.0f);
            b[h] = on ? b[h] : 0.0f;
            odd |= !isfinite(gv) || gv > 1.0f || !isfinite(b[h]) || fabs(b[h]) > 16.0f;
            pos += simd_sum(max(gv, 0.0f));
            cum[h] = acc + simd_prefix_inclusive_sum(gc);
            acc += simd_sum(gc);
        }
        #pragma unroll
        for (uint h = 0u; h < H; h++) {
            uint t = lane + 32u * h;
            sm.g_cum[t] = cum[h];
            sm.exp_g[t] = exp(cum[h]);
            sm.exp_last[t] = exp(acc - cum[h]);
            sm.beta[t] = b[h];
        }
        if (odd || pos > 8.0f) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    }
    bfloat4 kn[YR * J], qn[YR * J];
    #pragma unroll
    for (uint i = 0u; i < YR * J; i++) {
        kn[i] = live[i / J] ? bfloat4(kf[i]) : bfloat4(bfloat(0.0f));
        qn[i] = live[i / J] ? bfloat4(qf[i]) : bfloat4(bfloat(0.0f));
    }
    #pragma unroll
    for (uint i = 0u; i < YR * J; i++) {
        uint r = i / J, at = row[r] * DK + (i % J) * 64u + (y_at[r] & 60u);
        if (y_at[r] == DM_NO_RUN) continue;
        *(threadgroup bfloat4 *)(sm.a + at) = kn[i];
        if (row[r] < 32u) *(threadgroup bfloat4 *)(sm.u.w + at) = qn[i];
    }
    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
        if (tid == 0u) p_meta_u[1] = 1u;
        return;
    }

    // Gram matrices. The first value tiles load meanwhile.
    float br[YR], eg[YR];
    #pragma unroll
    for (uint r = 0u; r < YR; r++) {
        br[r] = live[r] ? sm.beta[row[r]] : 0.0f;
        eg[r] = live[r] ? sm.exp_g[row[r]] : 0.0f;
    }
    WyTgB tk = wy_tg_view(sm.a, DK, C), tq = wy_tg_view(sm.u.w, DK, 32u);
    qk_mul.run(tq, tk, c0);
    kk_mul.run(tk, tk, kk);
    uint v_tiles = (dv_pad + 63u) / 64u;
    bfloat4 vn[2][YR];
    dm_load_vtile<YR>(v, vo, y_at, br, 0u, width, vb, vn[0]);
    dm_load_vtile<YR>(v, vo, y_at, br, 64u, width, vb, vn[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (C > 32u) {
        #pragma unroll
        for (uint i = 0u; i < YR * J; i++) {
            uint r = i / J;
            if (y_at[r] == DM_NO_RUN || row[r] < 32u) continue;
            *(threadgroup bfloat4 *)(sm.u.w + (row[r] - 32u) * DK + (i % J) * 64u + (y_at[r] & 60u)) = qn[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qk_mul.run(tq, tk, c1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The inverse omits decay, exp(G_t - G_s) scales it later.
    threadgroup float *m21 = (threadgroup float *)sm.a;
    #pragma unroll
    for (uint r = 0u; r < YR; r++) {
        if (kk_at[r] == DM_NO_RUN) continue;
        uint t = kk_at[r] / C, s = kk_at[r] % C;
        float4 m = select(float4(0.0f), dm_run4(kk, r) * sm.beta[t], s + step4 < uint4(t));
        local_bad |= !all(fabs(m) <= 64.0f);
        if ((t >> 5u) == (s >> 5u)) {
            *(threadgroup float4 *)(sm.u.tri[t >> 5u] + (t & 31u) * 32u + (s & 31u)) = m;
        } else if (t >= 32u) {
            *(threadgroup float4 *)(m21 + (t - 32u) * 32u + s) = m;
        }
    }
    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
        if (tid == 0u) p_meta_u[1] = 1u;
        return;
    }
    if (sg < H) dm_invert32(sm.u.tri[sg], lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // T21 = -T22 (M21 T11) in FP32.
    if constexpr (C > 32u) {
        dextents<int32_t, 2> e32(32, 32);
        array<int32_t, 2> s32({1, 32});
        WyTgF t11(sm.u.tri[0], e32, s32), t22(sm.u.tri[H - 1u], e32, s32), tm(m21, e32, s32);
        tri_mul.run(tm, t11, t21);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint r = 0u; r < 2u; r++) {
            if (t_at[r] != DM_NO_RUN) *(threadgroup float4 *)(m21 + t_at[r]) = dm_run4(t21, r);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tri_mul.run(t22, tm, t21);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    constexpr uint T_PER = C * C / (4u * DM_WY_THREADS);
    float4 tv[T_PER];
    #pragma unroll
    for (uint u = 0u; u < T_PER; u++) {
        uint idx = (tid + u * DM_WY_THREADS) * 4u, t = idx / C, s = idx % C;
        tv[u] = ((t >> 5u) == (s >> 5u))
            ? *(threadgroup const float4 *)(sm.u.tri[t >> 5u] + (t & 31u) * 32u + (s & 31u))
            : float4(0.0f);
        local_bad |= !all(fabs(tv[u]) <= 256.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // T goes to w, lower Q K^T to a.
    #pragma unroll
    for (uint u = 0u; u < T_PER; u++) {
        uint idx = (tid + u * DM_WY_THREADS) * 4u;
        if (idx / C < 32u || idx % C >= 32u) *(threadgroup bfloat4 *)(sm.u.w + idx) = bfloat4(tv[u]);
    }
    #pragma unroll
    for (uint r = 0u; r < 2u; r++) {
        if constexpr (C > 32u) {
            if (t_at[r] != DM_NO_RUN) {
                float4 t4 = dm_run4(t21, r);
                local_bad |= !all(fabs(t4) <= 256.0f);
                *(threadgroup bfloat4 *)(sm.u.w + (t_at[r] / 32u + 32u) * C + (t_at[r] & 31u)) = bfloat4(-t4);
            }
        }
        if (c_at[r] == DM_NO_RUN) continue;
        uint t = c_at[r] / C, s = c_at[r] % C;
        *(threadgroup bfloat4 *)(sm.a + c_at[r]) =
            bfloat4(select(float4(0.0f), dm_run4(c0, r), s + step4 <= uint4(t)));
        if constexpr (C > 32u) {
            *(threadgroup bfloat4 *)(sm.a + 32u * C + c_at[r]) =
                bfloat4(select(float4(0.0f), dm_run4(c1, r), s + step4 <= uint4(t + 32u)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // F2 = Cq T, F1 = K^T T, with decay.
    WyTgB tt = wy_tg_view(sm.u.w, C, C), tc = wy_tg_view(sm.a, C, C);
    f2_mul.run(tc, tt, f2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bfloat4 fn[YR];
    #pragma unroll
    for (uint r = 0u; r < YR; r++) {
        fn[r] = bfloat4(bfloat(0.0f));
        if (f2_at[r] == DM_NO_RUN) continue;
        uint t = f2_at[r] / C, s = f2_at[r] % C;
        float4 ratio = exp(sm.g_cum[t] - *(threadgroup const float4 *)(sm.g_cum + s));
        fn[r] = bfloat4(select(float4(0.0f), dm_run4(f2, r) * ratio, (s + step4 <= uint4(t)) & bool4(t < cnt)));
    }
    #pragma unroll
    for (uint i = 0u; i < YR * J; i++) {
        uint r = i / J;
        if (y_at[r] == DM_NO_RUN) continue;
        *(threadgroup bfloat4 *)(sm.a + row[r] * DK + (i % J) * 64u + (y_at[r] & 60u)) = kn[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    f1_mul.run(tk, tt, f1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint r = 0u; r < XR; r++) {
        if (f1_at[r] == DM_NO_RUN) continue;
        float4 last = *(threadgroup const float4 *)(sm.exp_last + f1_at[r] % C);
        *(threadgroup bfloat4 *)(sm.a + f1_at[r]) = bfloat4(dm_run4(f1, r) * last);
    }

    // Key tiles give `[D; Q']`, value tiles give `[B; Y0]`.
    WyTgB tr = wy_tg_view(sm.u.w, 64u, C);
    WyTgB tf1 = wy_tg_view(sm.a, C, DK), tf2 = wy_tg_view(sm.a, C, C);
    for (uint part = 0u; part < 2u; part++) {
        if (part == 1u) {
            #pragma unroll
            for (uint r = 0u; r < YR; r++) {
                if (f2_at[r] != DM_NO_RUN) *(threadgroup bfloat4 *)(sm.a + f2_at[r]) = fn[r];
            }
        }
        for (uint j = 0u; j < J + v_tiles; j++) {
            bool keys = j < J;
            uint col0 = (keys ? j : j - J) * 64u;
            bfloat4 rn[YR];
            if (!keys && j - J >= 2u) {
                dm_load_vtile<YR>(v, vo, y_at, br, col0, width, vb, rn);
            } else {
                #pragma unroll
                for (uint r = 0u; r < YR; r++) {
                    rn[r] = keys ? bfloat4(float4(kn[r * J + min(j, J - 1u)]) * -(br[r] * eg[r]))
                                 : vn[(j - J) & 1u][r];
                }
            }
            #pragma unroll
            for (uint r = 0u; r < YR; r++) {
                if (y_at[r] != DM_NO_RUN) *(threadgroup bfloat4 *)(sm.u.w + y_at[r]) = rn[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device bfloat *dst = keys ? p_a + col0 : p_r + col0;
            uint ds = keys ? DK : dv_pad, lim = keys ? 64u : dv_pad - col0;
            if (part == 0u) {
                x_mul.run(tf1, tr, x);
                #pragma unroll
                for (uint r = 0u; r < XR; r++) {
                    uint c = x_at[r] & 63u;
                    if (x_at[r] == DM_NO_RUN || c >= lim) continue;
                    float4 o = dm_run4(x, r);
                    local_bad |= !all(fabs(o) <= DM_WY_LIMIT);
                    *(device bfloat4 *)(dst + (x_at[r] / 64u) * ds + c) = bfloat4(o);
                }
            } else {
                y_mul.run(tf2, tr, y);
                #pragma unroll
                for (uint r = 0u; r < YR; r++) {
                    uint c = y_at[r] & 63u;
                    if (y_at[r] == DM_NO_RUN || c >= lim) continue;
                    float4 o = dm_run4(y, r);
                    if (keys) o = fma(float4(qn[r * J + min(j, J - 1u)]), float4(eg[r]), o);
                    local_bad |= !all(fabs(o) <= DM_WY_LIMIT);
                    *(device bfloat4 *)(dst + (DK + row[r]) * ds + c) = bfloat4(o);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        p_meta_f[0] = sm.exp_g[cnt - 1u];
        p_meta_u[1] = atomic_load_explicit(&sm.bad, memory_order_relaxed) ? 1u : 0u;
    }
}

template <uint DK, uint VTILE>
static inline void dm_seq_chunk(
    threadgroup float *seq_s,
    threadgroup const uint *row_idx,
    threadgroup float *last_out,
    device const uchar *q,
    device const uchar *k,
    device const uchar *v,
    device const uchar *decay,
    device const uchar *rate,
    device uchar *out,
    float scale,
    uint heads,
    uint kv_heads,
    uint width,
    uint h,
    uint kh,
    uint j_base,
    uint io,
    uint cnt,
    uint sg,
    uint lane) {
    uint qb = io & 1u, kb = (io >> 1u) & 1u, vb = (io >> 2u) & 1u;
    uint db = (io >> 3u) & 1u, bb = (io >> 4u) & 1u, ob = (io >> 5u) & 1u;
    constexpr uint I_PER = DK / 32u;
    uint i_base = lane * I_PER;
    for (uint j_loc = sg; j_loc < VTILE; j_loc += DM_WY_REC_SG) {
        uint j_col = j_base + j_loc;
        if (j_col >= width) continue;
        float sv[I_PER];
        #pragma unroll
        for (uint u = 0u; u < I_PER; u++) {
            sv[u] = seq_s[(i_base + u) * VTILE + j_loc];
        }
        for (uint c = 0u; c < cnt; c++) {
            uint r = row_idx[c];
            ulong rh = ulong(r) * ulong(heads) + ulong(h);
            ulong qk_off = (ulong(r) * ulong(kv_heads) + ulong(kh)) * ulong(DK) + ulong(i_base);
            float fade = exp(slot_load1(decay, rh, db));
            float beta = slot_load1(rate, rh, bb);
            float v_in = slot_load1(v, rh * ulong(width) + ulong(j_col), vb);
            float p = 0.0f;
            float kv[I_PER];
            if constexpr (I_PER == 4u) {
                float4 k4 = slot_load4(k, qk_off, kb);
                kv[0] = k4.x; kv[1] = k4.y; kv[2] = k4.z; kv[3] = k4.w;
            } else {
                float2 k2 = slot_load2(k, qk_off, kb);
                kv[0] = k2.x; kv[1] = k2.y;
            }
            #pragma unroll
            for (uint u = 0u; u < I_PER; u++) {
                sv[u] *= fade;
                p = fma(sv[u], kv[u], p);
            }
            float chg = (v_in - simd_sum(p)) * beta;
            float qv[I_PER];
            if constexpr (I_PER == 4u) {
                float4 q4 = slot_load4(q, qk_off, qb);
                qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
            } else {
                float2 q2 = slot_load2(q, qk_off, qb);
                qv[0] = q2.x; qv[1] = q2.y;
            }
            float o = 0.0f;
            #pragma unroll
            for (uint u = 0u; u < I_PER; u++) {
                sv[u] = fma(kv[u], chg, sv[u]);
                o = fma(sv[u], qv[u], o);
            }
            float y = simd_sum(o) * scale;
            if (lane == 0u) {
                slot_store1(out, rh * ulong(width) + ulong(j_col), y, ob);
                if (c + 1u == cnt) last_out[j_loc] = y;
            }
        }
        #pragma unroll
        for (uint u = 0u; u < I_PER; u++) {
            seq_s[(i_base + u) * VTILE + j_loc] = sv[u];
        }
    }
}

template <uint DK, uint VTILE>
struct DmWyRecSmem {
    uint row_idx[64];
    float last_out[VTILE];
    atomic_uint bad;
    union {
        alignas(16) bfloat s_plane[DK * VTILE];
        alignas(16) float seq_s[DK * VTILE / 2u];
    } u;
};
static_assert(sizeof(DmWyRecSmem<128u, 16u>) <= 5120u, "DmWyRecSmem<128,16>");
static_assert(sizeof(DmWyRecSmem<64u, 32u>) <= 5120u, "DmWyRecSmem<64,32>");

// Moves one tile half between registers and the sequential state.
template <uint RUNS, uint DK, uint VTILE>
static inline void dm_half_out(
    thread const float4 (&s)[RUNS], thread const ushort (&at)[RUNS], threadgroup float *dst, uint col0) {
    constexpr uint HALF = VTILE / 2u;
    #pragma unroll
    for (uint r = 0u; r < RUNS; r++) {
        uint row = at[r] / VTILE, col = at[r] % VTILE;
        if (row < DK && col - col0 < HALF) *(threadgroup float4 *)(dst + row * HALF + col - col0) = s[r];
    }
}

template <uint RUNS, uint DK, uint VTILE>
static inline void dm_half_in(
    threadgroup const float *src, thread const ushort (&at)[RUNS], thread float4 (&s)[RUNS], uint col0) {
    constexpr uint HALF = VTILE / 2u;
    #pragma unroll
    for (uint r = 0u; r < RUNS; r++) {
        uint row = at[r] / VTILE, col = at[r] % VTILE;
        if (row < DK && col - col0 < HALF) s[r] = *(threadgroup const float4 *)(src + row * HALF + col - col0);
    }
}

template <uint C, uint DK, uint VTILE>
static inline void dm_rec_body(
    device const uchar *q,
    device const uchar *k,
    device const uchar *v,
    device const uchar *decay,
    device const uchar *rate,
    device const uint *slots,
    device const uint *positions,
    device const float *state,
    device const uint *scan_buf,
    device const bfloat *preps,
    device uchar *out,
    device float *keep,
    float scale,
    uint seqs,
    uint heads,
    uint kv_heads,
    uint width,
    uint rows,
    uint io,
    uint2 tg,
    uint tid,
    threadgroup DmWyRecSmem<DK, VTILE> &sm) {
    constexpr uint HALF = VTILE / 2u, ROWS = DK + C;
    constexpr uint RUNS = (VTILE == 16u) ? 2u * ((ROWS + 63u) / 64u) : ROWS / 16u;
    constexpr uint NONE = 0xFFFFFFFFu;
    uint sh = tg.y, seq = sh / heads, head = sh % heads;
    uint j_base = tg.x * VTILE, sg = tid >> 5u, lane = tid & 31u;
    if (seq >= seqs || rows == 0u || j_base >= width) return;

    uint ob = (io >> 5u) & 1u, kh = head / (heads / kv_heads);
    ulong st_base = ulong(sh) * ulong(DK) * ulong(width);
    uint dv_pad = (width + 31u) & ~31u;
    ulong p_stride = dm_prep_stride(C, DK, dv_pad);
    uint n_chunks = scan_buf[0];

    WyMul<ROWS, VTILE, DK, false, false, DM_WY_REC_SG> mul;
    auto y = mul.template get_destination_cooperative_tensor<WyDevB, WyTgB, float>();
    ushort at[RUNS];
    bool runs_ok = dm_runs<RUNS, VTILE>(y, at);
    if (tid == 0u) atomic_store_explicit(&sm.bad, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!runs_ok) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The exact path also serves layouts without runs.
    if (scan_buf[1] != 0u || atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
        for (uint hi = 0u; hi < 2u; hi++) {
            uint j_base = tg.x * VTILE + hi * HALF;
            if (j_base >= width) break;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            WY_OVF_LOOP(
                DK,
                HALF,
                DM_WY_REC_SG * 32u,
                true,
                false,
                dm_seq_chunk<DK, HALF>(
                    sm.u.seq_s, sm.row_idx, sm.last_out, q, k, v, decay, rate, out, scale,
                    heads, kv_heads, width, head, kh, j_base, io, 1u, sg, lane));
        }
        return;
    }

    device const WyChunkDescT<C> *descs =
        (device const WyChunkDescT<C> *)(scan_buf + wy_descs_off(seqs));
    uint cid = (scan_buf + 4u)[seq];
    if (cid == NONE) return;

    // Fields: cnt, action, dup_r, next_cid.
    uint4 desc = *(device const uint4 *)&descs[cid].cnt;
    float4 s[RUNS];
    bool warm = desc.z == NONE && desc.x > 0u && desc.y == 1u;
    #pragma unroll
    for (uint r = 0u; r < RUNS; r++) {
        uint row = at[r] / VTILE, col = j_base + at[r] % VTILE;
        s[r] = (warm && row < DK && col < width)
            ? *(device const float4 *)(state + st_base + ulong(row * width + col))
            : float4(0.0f);
    }

    bool loaded = false, dup_ok = false;
    while (cid != NONE) {
        uint cnt = desc.x, next = desc.w;
        uint4 ahead = (next != NONE) ? *(device const uint4 *)&descs[next].cnt : uint4(0u);
        if (desc.z != NONE) {
            for (uint di = 0u; di < cnt; di++) {
                wy_copy_dup(
                    descs[cid].row_idx[di], dup_ok ? 0u : NONE, sm.last_out, out, heads, head, width,
                    j_base, ob, tid, VTILE);
            }
            cid = next;
            desc = ahead;
            continue;
        }
        if (cnt == 0u) break;
        loaded = true;

        device const bfloat *p_a =
            preps + (ulong(head) * ulong(n_chunks) + ulong(cid)) * p_stride;
        device const bfloat *p_r = p_a + ROWS * DK;
        float2 meta = *(device const float2 *)(p_a + (p_stride - 8ull));
        bfloat4 add[RUNS];
        uint src[RUNS];
        #pragma unroll
        for (uint r = 0u; r < RUNS; r++) {
            uint row = (at[r] == DM_NO_RUN) ? 0u : at[r] / VTILE;
            uint col = (at[r] == DM_NO_RUN) ? 0u : at[r] % VTILE;
            add[r] = *(device const bfloat4 *)(p_r + row * dv_pad + j_base + col);
            src[r] = descs[cid].row_idx[(row >= DK) ? row - DK : 0u];
        }

        bool big = false;
        #pragma unroll
        for (uint r = 0u; r < RUNS; r++) {
            if (desc.y == 2u) s[r] = float4(0.0f);
            if (at[r] < DK * VTILE) {
                *(threadgroup bfloat4 *)(sm.u.s_plane + at[r]) = bfloat4(s[r]);
                big |= !all(fabs(s[r]) <= DM_WY_LIMIT);
            }
        }
        if (big) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cnt > 1u && as_type<uint>(meta.y) == 0u
            && atomic_load_explicit(&sm.bad, memory_order_relaxed) == 0u) {
            WyDevB ta = wy_dev_view(p_a, DK, ROWS, DK);
            WyTgB ts = wy_tg_view(sm.u.s_plane, VTILE, DK);
            mul.run(ta, ts, y);
            #pragma unroll
            for (uint r = 0u; r < RUNS; r++) {
                uint16_t i = uint16_t(r * 4u);
                float4 z = float4(y[i], y[i + 1], y[i + 2], y[i + 3]) + float4(add[r]);
                uint row = at[r] / VTILE, col = at[r] % VTILE;
                if (row < DK) {
                    s[r] = fma(s[r], float4(meta.x), z);
                } else if (row - DK < cnt && j_base + col < width) {
                    z *= scale;
                    slot_store4(
                        out, (ulong(src[r]) * ulong(heads) + ulong(head)) * ulong(width) + ulong(j_base + col),
                        z, ob);
                    if (row - DK + 1u == cnt) *(threadgroup packed_float4 *)(sm.last_out + col) = z;
                }
            }
        } else {
            if (tid < cnt) sm.row_idx[tid] = descs[cid].row_idx[tid];
            for (uint hi = 0u; hi < 2u; hi++) {
                uint col0 = hi * HALF;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                dm_half_out<RUNS, DK, VTILE>(s, at, sm.u.seq_s, col0);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                dm_seq_chunk<DK, HALF>(
                    sm.u.seq_s, sm.row_idx, sm.last_out + col0, q, k, v, decay, rate, out, scale,
                    heads, kv_heads, width, head, kh, j_base + col0, io, cnt, sg, lane);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                dm_half_in<RUNS, DK, VTILE>(sm.u.seq_s, at, s, col0);
            }
            if (tid == 0u) atomic_store_explicit(&sm.bad, 0u, memory_order_relaxed);
        }
        dup_ok = true;
        cid = next;
        desc = ahead;
        if (cid != NONE) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!loaded) return;
    #pragma unroll
    for (uint r = 0u; r < RUNS; r++) {
        uint row = at[r] / VTILE, col = j_base + at[r] % VTILE;
        if (row < DK && col < width) {
            *(device float4 *)(keep + st_base + ulong(row * width + col)) = s[r];
        }
    }
}

#define DM_WY_SCAN_ENTRY(NAME, MAX_C)                                             \
kernel void NAME(                                                                 \
    device const uint *slots [[buffer(0)]],                                       \
    device const uint *positions [[buffer(1)]],                                   \
    device uint *scan_buf [[buffer(2)]],                                          \
    constant uint &seqs [[buffer(3)]],                                            \
    constant uint &rows [[buffer(4)]],                                            \
    constant uint &max_toks [[buffer(5)]],                                        \
    constant uint &max_chunks [[buffer(6)]],                                      \
    uint tid [[thread_index_in_threadgroup]]) {                                   \
    threadgroup WyScanSmem<MAX_C> sm;                                             \
    wy_scan_body<MAX_C>(slots, positions, scan_buf, seqs, rows, max_toks, max_chunks, tid, sm); \
}

DM_WY_SCAN_ENTRY(dm_wy_scan_c64, 64u)
DM_WY_SCAN_ENTRY(dm_wy_scan_c32, 32u)

#define DM_WY_PREP_ENTRY(NAME, C, DK)                                             \
kernel void NAME(                                                                 \
    device const uchar *q [[buffer(0)]],                                          \
    device const uchar *k [[buffer(1)]],                                          \
    device const uchar *v [[buffer(2)]],                                          \
    device const uchar *decay [[buffer(3)]],                                      \
    device const uchar *rate [[buffer(4)]],                                       \
    device const uint *scan_buf [[buffer(5)]],                                    \
    device bfloat *preps [[buffer(6)]],                                           \
    constant float &scale [[buffer(7)]],                                          \
    constant uint &seqs [[buffer(8)]],                                            \
    constant uint &heads [[buffer(9)]],                                           \
    constant uint &kv_heads [[buffer(10)]],                                       \
    constant uint &width [[buffer(11)]],                                          \
    constant uint &io [[buffer(12)]],                                             \
    uint2 tg [[threadgroup_position_in_grid]],                                    \
    uint tid [[thread_index_in_threadgroup]]) {                                   \
    threadgroup DmWyPrepSmem<C, DK> sm;                                           \
    dm_prep_body<C, DK>(                                                          \
        q, k, v, decay, rate, scan_buf, preps, scale, seqs, heads, kv_heads,      \
        width, io, tg, tid, sm);                                                  \
}

DM_WY_PREP_ENTRY(dm_wy_prep_c64_128, 64u, 128u)
DM_WY_PREP_ENTRY(dm_wy_prep_c64_64, 64u, 64u)
DM_WY_PREP_ENTRY(dm_wy_prep_c32_128, 32u, 128u)
DM_WY_PREP_ENTRY(dm_wy_prep_c32_64, 32u, 64u)

#define DM_WY_REC_ENTRY(NAME, C, DK, VTILE, TILES)                                \
kernel void NAME(                                                                 \
    device const uchar *q [[buffer(0)]],                                          \
    device const uchar *k [[buffer(1)]],                                          \
    device const uchar *v [[buffer(2)]],                                          \
    device const uchar *decay [[buffer(3)]],                                      \
    device const uchar *rate [[buffer(4)]],                                       \
    device const uint *slots [[buffer(5)]],                                       \
    device const uint *positions [[buffer(6)]],                                   \
    device const float *state [[buffer(7)]],                                      \
    device const uint *scan_buf [[buffer(8)]],                                    \
    device const bfloat *preps [[buffer(9)]],                                     \
    device uchar *out [[buffer(10)]],                                             \
    device float *keep [[buffer(11)]],                                            \
    constant float &scale [[buffer(12)]],                                         \
    constant uint &seqs [[buffer(13)]],                                           \
    constant uint &heads [[buffer(14)]],                                          \
    constant uint &kv_heads [[buffer(15)]],                                       \
    constant uint &width [[buffer(16)]],                                          \
    constant uint &rows [[buffer(17)]],                                           \
    constant uint &io [[buffer(18)]],                                             \
    uint2 tg [[threadgroup_position_in_grid]],                                    \
    uint tid [[thread_index_in_threadgroup]]) {                                   \
    threadgroup DmWyRecSmem<DK, VTILE> sm;                                        \
    for (uint i = 0u; i < TILES; i++) {                                           \
        if (i > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);              \
        dm_rec_body<C, DK, VTILE>(                                                \
            q, k, v, decay, rate, slots, positions, state, scan_buf, preps, out,  \
            keep, scale, seqs, heads, kv_heads, width, rows, io,                  \
            uint2(tg.x * TILES + i, tg.y), tid, sm);                              \
    }                                                                             \
}

// Wide keys take 32 columns as two tiles in turn.
DM_WY_REC_ENTRY(dm_wy_rec_c64_128_v32, 64u, 128u, 16u, 2u)
DM_WY_REC_ENTRY(dm_wy_rec_c64_128_v16, 64u, 128u, 16u, 1u)
DM_WY_REC_ENTRY(dm_wy_rec_c32_128_v32, 32u, 128u, 16u, 2u)
DM_WY_REC_ENTRY(dm_wy_rec_c32_128_v16, 32u, 128u, 16u, 1u)
DM_WY_REC_ENTRY(dm_wy_rec_c64_64_v32, 64u, 64u, 32u, 1u)
DM_WY_REC_ENTRY(dm_wy_rec_c32_64_v32, 32u, 64u, 32u, 1u)

#endif
