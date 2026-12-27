#if __METAL_VERSION__ >= 400

constant uint KDA_WY_THREADS = 256u;
// Keeps exp(+-tot/2) within FP32 and BF16 normal range.
constant float KDA_EXP_MIN = -140.0f;

template <uint DK>
struct KdaWyPrepSmem {
    float beta[32];
    atomic_uint bad;
    atomic_uint fast_sg_mask;
    // K^-, then K_upd, then F1 and F2.
    alignas(16) bfloat km[32u * DK];
    // K^+, then -K_beta_g (32 x DK).
    alignas(16) bfloat kp[32u * DK];
    // Q^+, fast-decay Gram sums, M->T, then T/P/V_beta.
    union {
        alignas(16) bfloat qp[32u * DK];
        struct {
            alignas(16) float cp[1024];
            alignas(16) float cm[1024];
        } fast;
        alignas(16) float tri[1024];
        struct {
            alignas(16) bfloat tb[1024];
            alignas(16) bfloat pb[1024];
            alignas(16) bfloat r[32u * 64u];
        } w;
    } u;
};
static_assert(sizeof(KdaWyPrepSmem<128u>) <= 25600u, "KdaWyPrepSmem<128>");
static_assert(sizeof(KdaWyPrepSmem<64u>) <= 17408u, "KdaWyPrepSmem<64>");

template <uint DK>
static inline void kda_prep_body(
    thread const WyPrepArgs &a, thread const WyPrepCtx<32u> &ctx, uint tid,
    threadgroup KdaWyPrepSmem<DK> &sm) {
    constexpr uint C = 32u, J = DK / 64u, YR = 2u, XR = DK / 16u, N4 = DK / 32u;
    const uint4 step4 = uint4(0u, 1u, 2u, 3u);
    device const WyChunkDescT<C> &desc = *ctx.desc;

    WyMul<C, C, DK, false, true, 8u> gram_mul;
    WyMul<C, C, C, false, false, 8u> f2_mul;
    WyMul<DK, C, C, true, false, 8u> f1_mul;
    WyMul<DK, 64u, C, false, false, 8u> x_mul;
    WyMul<C, 64u, C, false, false, 8u> y_mul;
    auto c_p = gram_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    auto c_m = gram_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    auto f2 = f2_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    auto f1 = f1_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    auto x = x_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    auto y = y_mul.template get_destination_cooperative_tensor<WyTgB, WyTgB, float>();
    ushort g_at[YR], f2_at[YR], f1_at[XR], x_at[XR], y_at[YR];
    bool local_bad = !dm_runs<YR, C>(c_p, g_at);
    local_bad |= !dm_runs<YR, C>(f2, f2_at);
    local_bad |= !dm_runs<XR, C>(f1, f1_at);
    local_bad |= !dm_runs<XR, 64u>(x, x_at);
    local_bad |= !dm_runs<YR, 64u>(y, y_at);

    if (tid == 0u) {
        atomic_store_explicit(&sm.bad, 0u, memory_order_relaxed);
        atomic_store_explicit(&sm.fast_sg_mask, 0u, memory_order_relaxed);
    }
    if (tid < C) {
        bool on = tid < ctx.cnt;
        float b = on ? slot_load1(a.rate, ulong(desc.row_idx[tid]) * ulong(a.heads) + ulong(ctx.head), ctx.bb) : 0.0f;
        sm.beta[tid] = b;
        local_bad |= !isfinite(a.scale) || fabs(a.scale) > 64.0f || !isfinite(b) || fabs(b) > 16.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage TC-safe channels and mark fast-decay channels.
    bool on_t = ctx.lane < ctx.cnt;
    uint src_t = desc.row_idx[on_t ? ctx.lane : 0u];
    uint d_sg = ctx.sg * (DK / 8u);
    ulong d_row_base = (ulong(src_t) * ulong(a.heads) + ulong(ctx.head)) * ulong(DK);
    ulong qk_row_base = (ulong(src_t) * ulong(a.kv_heads) + ulong(ctx.kh)) * ulong(DK);
    float neg_b = -sm.beta[ctx.lane];
    bfloat4 neg_kbg[N4];
    bfloat4 kupd[N4];
    uint my_fast_bits = 0u;
    #pragma unroll
    for (uint u = 0u; u < N4; u++) {
        uint d0 = d_sg + u * 4u;
        float4 d4 = on_t ? slot_load4(a.decay, d_row_base + ulong(d0), ctx.db) : float4(0.0f);
        local_bad |= any(!isfinite(d4)) || any(d4 > float4(1.0f));
        float4 pos_sum = simd_sum(max(d4, float4(0.0f)));
        float4 cum4 = simd_prefix_inclusive_sum(d4);
        float4 tot4 = simd_sum(d4);
        local_bad |= any(pos_sum > float4(8.0f));
        bool4 ok_tc = (tot4 >= float4(KDA_EXP_MIN));
        uint f4 = (ok_tc.x ? 0u : 1u) | (ok_tc.y ? 0u : 2u) | (ok_tc.z ? 0u : 4u) | (ok_tc.w ? 0u : 8u);
        my_fast_bits |= (f4 << (u * 4u));
        float4 mid4 = 0.5f * select(float4(0.0f), tot4, ok_tc);
        float4 ef4 = select(float4(0.0f), exp(select(float4(0.0f), cum4 - mid4, ok_tc)), ok_tc);
        float4 ei4 = select(float4(0.0f), 1.0f / select(float4(1.0f), ef4, ok_tc), ok_tc);
        float4 ec4 = exp(cum4);
        float4 q4 = on_t ? slot_load4(a.q, qk_row_base + ulong(d0), ctx.qb) : float4(0.0f);
        float4 k4 = on_t ? slot_load4(a.k, qk_row_base + ulong(d0), ctx.kb) : float4(0.0f);
        bfloat4 z4 = bfloat4(bfloat(0.0f));
        *(threadgroup bfloat4 *)(sm.u.qp + ctx.lane * DK + d0) =
            on_t ? bfloat4(select(float4(0.0f), q4 * ef4, ok_tc)) : z4;
        *(threadgroup bfloat4 *)(sm.kp + ctx.lane * DK + d0) =
            on_t ? bfloat4(select(float4(0.0f), k4 * ef4, ok_tc)) : z4;
        *(threadgroup bfloat4 *)(sm.km + ctx.lane * DK + d0) =
            on_t ? bfloat4(select(float4(0.0f), k4 * ei4, ok_tc)) : z4;
        *(device bfloat4 *)(ctx.p_a + (DK + ctx.lane) * DK + d0) = on_t ? bfloat4(q4 * ec4) : z4;
        neg_kbg[u] = on_t ? bfloat4(k4 * (neg_b * ec4)) : z4;
        kupd[u] = on_t ? bfloat4(k4 * exp(select(float4(-1000.0f), tot4 - cum4, ok_tc))) : z4;
        if (ctx.lane == 0u) {
            *(device float4 *)(ctx.p_meta_f + d0) = exp(tot4);
        }
    }
    if (my_fast_bits != 0u && ctx.lane == 0u) {
        atomic_fetch_or_explicit(&sm.fast_sg_mask, 1u << ctx.sg, memory_order_relaxed);
    }
    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    // Flush Q_g device writes before part 1 reads them.
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
        if (tid == 0u) ctx.p_meta_u[DK] = 1u;
        return;
    }

    // Gram matrices while prefetching V_beta tiles.
    uint row[YR];
    bool live[YR];
    ulong vo[YR];
    float br[YR];
    #pragma unroll
    for (uint r = 0u; r < YR; r++) {
        row[r] = (y_at[r] == DM_NO_RUN) ? 0u : y_at[r] / 64u;
        live[r] = y_at[r] != DM_NO_RUN && row[r] < ctx.cnt;
        uint src = desc.row_idx[live[r] ? row[r] : 0u];
        vo[r] = (ulong(src) * ulong(a.heads) + ulong(ctx.head)) * ulong(a.width);
        br[r] = live[r] ? sm.beta[row[r]] : 0.0f;
    }
    WyTgB tqp = wy_tg_view(sm.u.qp, DK, C);
    WyTgB tkp = wy_tg_view(sm.kp, DK, C);
    WyTgB tkm = wy_tg_view(sm.km, DK, C);
    gram_mul.run(tqp, tkm, c_p);
    gram_mul.run(tkp, tkm, c_m);
    uint v_tiles = (ctx.dv_pad + 63u) / 64u;
    bfloat4 vn[2][YR];
    dm_load_vtile<YR>(a.v, vo, y_at, br, 0u, a.width, ctx.vb, vn[0]);
    if (v_tiles > 1u) dm_load_vtile<YR>(a.v, vo, y_at, br, 64u, a.width, ctx.vb, vn[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact Gram and suffix-decay K_upd for fast-decay channels.
    float4 fcp[YR], fcm[YR];
    #pragma unroll
    for (uint r = 0u; r < YR; r++) { fcp[r] = float4(0.0f); fcm[r] = float4(0.0f); }
    uint fmask = atomic_load_explicit(&sm.fast_sg_mask, memory_order_relaxed);
    if (fmask != 0u) {
        for (uint i = tid; i < 256u; i += KDA_WY_THREADS) {
            *(threadgroup float4 *)(sm.u.fast.cp + i * 4u) = float4(0.0f);
            *(threadgroup float4 *)(sm.u.fast.cm + i * 4u) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < 8u; s++) {
            if (((fmask >> s) & 1u) == 0u) continue;
            if (ctx.sg == s) {
                #pragma unroll
                for (uint u = 0u; u < N4; u++) {
                    uint f4 = (my_fast_bits >> (u * 4u)) & 15u;
                    if (f4 == 0u) continue;
                    uint d0 = d_sg + u * 4u;
                    float4 d4 = on_t ? slot_load4(a.decay, d_row_base + ulong(d0), ctx.db) : float4(0.0f);
                    float4 q4 = on_t ? slot_load4(a.q, qk_row_base + ulong(d0), ctx.qb) : float4(0.0f);
                    float4 k4 = on_t ? slot_load4(a.k, qk_row_base + ulong(d0), ctx.kb) : float4(0.0f);
                    float4 g4 = exp(d4);
                    float4 ku_out = float4(kupd[u]);
                    for (uint e = 0u; e < 4u; e++) {
                        if (((f4 >> e) & 1u) == 0u) continue;
                        float qv = q4[e], kv = k4[e], gv = g4[e];
                        if (on_t) sm.u.fast.cp[ctx.lane * 32u + ctx.lane] += qv * kv;
                        float dec = 1.0f;
                        for (uint delta = 1u; delta < 32u; delta++) {
                            uint src = ctx.lane - delta;
                            bool valid = on_t && (ctx.lane >= delta);
                            float gs = (delta == 1u) ? gv : simd_shuffle(gv, ushort(valid ? (src + 1u) : 0u));
                            dec = valid ? (dec * gs) : 0.0f;
                            if (simd_all(dec == 0.0f)) break;
                            float ks = simd_shuffle(kv, ushort(valid ? src : 0u));
                            if (valid && dec != 0.0f) {
                                float ev = dec * ks;
                                sm.u.fast.cp[ctx.lane * 32u + src] += qv * ev;
                                sm.u.fast.cm[ctx.lane * 32u + src] += kv * ev;
                            }
                        }
                        float suf = 1.0f;
                        for (uint delta = 1u; delta < 32u; delta++) {
                            uint nxt = ctx.lane + delta;
                            bool v = on_t && (nxt < ctx.cnt);
                            float gn = simd_shuffle(gv, ushort(v ? nxt : 0u));
                            if (v) suf *= gn;
                            if (simd_all(!v || suf == 0.0f)) break;
                        }
                        ku_out[e] = on_t ? (kv * suf) : 0.0f;
                    }
                    kupd[u] = bfloat4(ku_out);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint r = 0u; r < YR; r++) {
            if (g_at[r] == DM_NO_RUN) continue;
            fcp[r] = *(threadgroup const float4 *)(sm.u.fast.cp + g_at[r]);
            fcm[r] = *(threadgroup const float4 *)(sm.u.fast.cm + g_at[r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage -K_beta_g, K_upd, and strict-lower M.
    #pragma unroll
    for (uint u = 0u; u < N4; u++) {
        uint d0 = d_sg + u * 4u;
        *(threadgroup bfloat4 *)(sm.kp + ctx.lane * DK + d0) = neg_kbg[u];
        *(threadgroup bfloat4 *)(sm.km + ctx.lane * DK + d0) = kupd[u];
    }
    #pragma unroll
    for (uint r = 0u; r < YR; r++) {
        if (g_at[r] == DM_NO_RUN) continue;
        uint t = g_at[r] / C, s = g_at[r] % C;
        float4 m = select(
            float4(0.0f), (dm_run4(c_m, r) + fcm[r]) * sm.beta[t],
            (s + step4 < uint4(t)) & bool4(t < ctx.cnt));
        local_bad |= !all(fabs(m) <= 64.0f);
        *(threadgroup float4 *)(sm.u.tri + g_at[r]) = m;
    }
    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&sm.bad, memory_order_relaxed) != 0u) {
        if (tid == 0u) ctx.p_meta_u[DK] = 1u;
        return;
    }

    // Invert T = (I + M)^-1 and pack bfloat16 T, P.
    if (ctx.sg == 0u) dm_invert32(sm.u.tri, ctx.lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 tv = *(threadgroup const float4 *)(sm.u.tri + tid * 4u);
    local_bad |= !all(fabs(tv) <= 256.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *(threadgroup bfloat4 *)(sm.u.w.tb + tid * 4u) = bfloat4(tv);
    #pragma unroll
    for (uint r = 0u; r < YR; r++) {
        if (g_at[r] == DM_NO_RUN) continue;
        uint t = g_at[r] / C, s = g_at[r] % C;
        float4 pv = select(
            float4(0.0f), dm_run4(c_p, r) + fcp[r],
            (s + step4 <= uint4(t)) & bool4(t < ctx.cnt));
        *(threadgroup bfloat4 *)(sm.u.w.pb + g_at[r]) = bfloat4(pv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // F2 = P T and F1 = K_upd^T T.
    WyTgB tt = wy_tg_view(sm.u.w.tb, C, C);
    WyTgB tp = wy_tg_view(sm.u.w.pb, C, C);
    f2_mul.run(tp, tt, f2);
    f1_mul.run(tkm, tt, f1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint r = 0u; r < XR; r++) {
        if (f1_at[r] == DM_NO_RUN) continue;
        *(threadgroup bfloat4 *)(sm.km + f1_at[r]) = bfloat4(dm_run4(f1, r));
    }
    bfloat4 f2b[YR];
    #pragma unroll
    for (uint r = 0u; r < YR; r++) {
        f2b[r] = bfloat4(bfloat(0.0f));
        if (f2_at[r] == DM_NO_RUN) continue;
        uint t = f2_at[r] / C, s = f2_at[r] % C;
        f2b[r] = bfloat4(select(float4(0.0f), dm_run4(f2, r), (s + step4 <= uint4(t)) & bool4(t < ctx.cnt)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Emit `[D; Q']` from sm.kp and `[B; Y0]` via sm.u.w.r.
    WyTgB tf1 = wy_tg_view(sm.km, C, DK);
    WyTgB tf2 = wy_tg_view(sm.km, C, C);
    for (uint part = 0u; part < 2u; part++) {
        if (part == 1u) {
            #pragma unroll
            for (uint r = 0u; r < YR; r++) {
                if (f2_at[r] != DM_NO_RUN) *(threadgroup bfloat4 *)(sm.km + f2_at[r]) = f2b[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint j = 0u; j < J + v_tiles; j++) {
            bool keys = j < J;
            uint col0 = (keys ? j : j - J) * 64u;
            if (!keys) {
                wy_prep_stage_v<YR>(a.v, vo, y_at, br, vn, j - J, col0, a.width, ctx.vb, sm.u.w.r);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            WyTgB tr = wy_tg_view_s(keys ? (sm.kp + col0) : sm.u.w.r, 64u, C, keys ? DK : 64u);
            wy_prep_emit_tile<true, DK, XR, YR>(
                part, keys, col0, ctx.dv_pad, j, J, ctx.p_a, ctx.p_r, tf1, tf2, tr,
                x_mul, y_mul, x, y, x_at, y_at, row, nullptr, nullptr, local_bad);
        }
    }

    if (local_bad) atomic_store_explicit(&sm.bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) ctx.p_meta_u[DK] = atomic_load_explicit(&sm.bad, memory_order_relaxed) ? 1u : 0u;
}

WY_SCAN_ENTRY(kda_wy_scan_c32, 32u)

#define KDA_WY_PREP_ENTRY(NAME, DK)                                               \
    WY_PREP_ENTRY(NAME, true, 32u, DK, KdaWyPrepSmem<DK>, kda_prep_body<DK>(a, ctx, tid, sm))

KDA_WY_PREP_ENTRY(kda_wy_prep_128, 128u)
KDA_WY_PREP_ENTRY(kda_wy_prep_64, 64u)

WY_REC_ENTRY(kda_wy_rec_128_v32, true, 32u, 128u, 16u, 2u)
WY_REC_ENTRY(kda_wy_rec_128_v16, true, 32u, 128u, 16u, 1u)
WY_REC_ENTRY(kda_wy_rec_64_v32, true, 32u, 64u, 32u, 1u)

#endif
