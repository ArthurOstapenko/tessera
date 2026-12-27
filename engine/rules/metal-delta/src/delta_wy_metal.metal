#if __METAL_VERSION__ >= 400

constant uint DM_WY_THREADS = 256u;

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

template <uint C, uint DK>
static inline void dm_prep_body(
    thread const WyPrepArgs &a, thread const WyPrepCtx<C> &ctx, uint tid,
    threadgroup DmWyPrepSmem<C, DK> &sm) {
    constexpr uint H = C / 32u, J = DK / 64u, YR = C / 16u, XR = DK / 16u;
    const uint4 step4 = uint4(0u, 1u, 2u, 3u);
    uint head = ctx.head, sg = ctx.sg, lane = ctx.lane, cnt = ctx.cnt, kh = ctx.kh, dv_pad = ctx.dv_pad;
    uint qb = ctx.qb, kb = ctx.kb, vb = ctx.vb, db = ctx.db, bb = ctx.bb;
    device const WyChunkDescT<C> &desc = *ctx.desc;
    device bfloat *p_a = ctx.p_a, *p_r = ctx.p_r;
    device float *p_meta_f = ctx.p_meta_f;
    device uint *p_meta_u = ctx.p_meta_u;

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
            off[r * J + j] = (ulong(src) * ulong(a.kv_heads) + ulong(kh)) * ulong(DK) + ulong(j * 64u + (y_at[r] & 60u));
        }
        vo[r] = (ulong(src) * ulong(a.heads) + ulong(head)) * ulong(a.width);
    }
    float4 kf[YR * J], qf[YR * J];
    dm_load_vecs<YR * J>(a.k, off, kb, kf);
    dm_load_vecs<YR * J>(a.q, off, qb, qf);

    if (tid == 0u) atomic_store_explicit(&sm.bad, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float g[H], b[H], cum[H], acc = 0.0f, pos = 0.0f;
        bool odd = !isfinite(a.scale) || fabs(a.scale) > 64.0f;
        #pragma unroll
        for (uint h = 0u; h < H; h++) {
            uint t = lane + 32u * h;
            ulong at = ulong(desc.row_idx[(t < cnt) ? t : 0u]) * ulong(a.heads) + ulong(head);
            g[h] = slot_load1(a.decay, at, db);
            b[h] = slot_load1(a.rate, at, bb);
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
    dm_load_vtile<YR>(a.v, vo, y_at, br, 0u, a.width, vb, vn[0]);
    dm_load_vtile<YR>(a.v, vo, y_at, br, 64u, a.width, vb, vn[1]);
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
            if (keys) {
                #pragma unroll
                for (uint r = 0u; r < YR; r++) {
                    if (y_at[r] == DM_NO_RUN) continue;
                    bfloat4 kv = bfloat4(float4(kn[r * J + min(j, J - 1u)]) * -(br[r] * eg[r]));
                    *(threadgroup bfloat4 *)(sm.u.w + y_at[r]) = kv;
                }
            } else {
                wy_prep_stage_v<YR>(a.v, vo, y_at, br, vn, j - J, col0, a.width, vb, sm.u.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            wy_prep_emit_tile<false, DK, XR, YR>(
                part, keys, col0, dv_pad, j, J, p_a, p_r, tf1, tf2, tr,
                x_mul, y_mul, x, y, x_at, y_at, row, qn, eg, local_bad);
        }
    }

    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        p_meta_f[0] = sm.exp_g[cnt - 1u];
        p_meta_u[1] = atomic_load_explicit(&sm.bad, memory_order_relaxed) ? 1u : 0u;
    }
}

WY_SCAN_ENTRY(dm_wy_scan_c64, 64u)
WY_SCAN_ENTRY(dm_wy_scan_c32, 32u)

#define DM_WY_PREP_ENTRY(NAME, C, DK)                                             \
    using NAME##_smem = DmWyPrepSmem<C, DK>;                                      \
    WY_PREP_ENTRY(NAME, false, C, DK, NAME##_smem, dm_prep_body<C, DK>(a, ctx, tid, sm))

DM_WY_PREP_ENTRY(dm_wy_prep_c64_128, 64u, 128u)
DM_WY_PREP_ENTRY(dm_wy_prep_c64_64, 64u, 64u)
DM_WY_PREP_ENTRY(dm_wy_prep_c32_128, 32u, 128u)
DM_WY_PREP_ENTRY(dm_wy_prep_c32_64, 32u, 64u)

// Wide keys take 32 columns as two tiles in turn.
WY_REC_ENTRY(dm_wy_rec_c64_128_v32, false, 64u, 128u, 16u, 2u)
WY_REC_ENTRY(dm_wy_rec_c64_128_v16, false, 64u, 128u, 16u, 1u)
WY_REC_ENTRY(dm_wy_rec_c32_128_v32, false, 32u, 128u, 16u, 2u)
WY_REC_ENTRY(dm_wy_rec_c32_128_v16, false, 32u, 128u, 16u, 1u)
WY_REC_ENTRY(dm_wy_rec_c64_64_v32, false, 64u, 64u, 32u, 1u)
WY_REC_ENTRY(dm_wy_rec_c32_64_v32, false, 32u, 64u, 32u, 1u)

#endif
