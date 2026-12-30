#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"
#include "mla_i4.cuh"

#if defined(TESSERA_CUDA)

#ifndef MLA_FP8_DB
#define MLA_FP8_DB 0
#endif
#ifndef MLA_MIN_BLOCKS
#define MLA_MIN_BLOCKS 2
#define MLA_FP8_MIN_BLOCKS (MLA_FP8_DB ? 2 : 3)
#else
#define MLA_FP8_MIN_BLOCKS MLA_MIN_BLOCKS
#endif
#define THREAD_NAME(N, NAME) t ## N ## _ ## NAME
#define THREAD_ENTRY(N, NAME) THREAD_NAME(N, NAME)
#ifdef Y_BF16
#define REDUCE_FORM_(NAME) bf16_ ## NAME
#define REDUCE_FORM(NAME) REDUCE_FORM_(NAME)
#else
#define REDUCE_FORM(NAME) NAME
#endif
#ifndef MLA_REDUCE_THREADS
#define MLA_REDUCE_THREADS 160
#endif
#if MLA_REDUCE_THREADS == 160
#define MLA_REDUCE_NAME tessera_mla_reduce
#else
#define MLA_REDUCE_NAME THREAD_ENTRY(MLA_REDUCE_THREADS, tessera_mla_reduce)
#endif
#ifndef MLA_REDUCE_MIN_BLOCKS
#define MLA_REDUCE_MIN_BLOCKS 4
#endif
#ifndef GQA_MIN_BLOCKS
#define GQA_MIN_BLOCKS 4
#endif
#ifndef GQA_REDUCE_MIN_BLOCKS
#define GQA_REDUCE_MIN_BLOCKS 4
#endif
#ifdef IDX_MIN_BLOCKS
#define IDX_BOUNDS __launch_bounds__(IDX_THREADS, IDX_MIN_BLOCKS)
#define IDX_D128_BOUNDS __launch_bounds__(IDX_THREADS, IDX_MIN_BLOCKS)
#else
#define IDX_BOUNDS __launch_bounds__(IDX_THREADS)
#define IDX_D128_BOUNDS __launch_bounds__(IDX_THREADS, IDX_D128_MIN_BLOCKS)
#endif
#ifndef IDX_QT_MIN_BLOCKS
#define IDX_QT_MIN_BLOCKS 2
#endif

template <u32 STEPS, u32 STRIDE, bool USE_BF16 = false>
static __device__ __forceinline__ void attn_qk_tile(const u32 (*q)[STRIDE], const u32 (*k)[STRIDE],
                                                    float red[4][16][16], u32 warp, u32 lane, u32 g, u32 t) {
    float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
    u32 q_r = lane & 15u, q_c = (lane >> 4u) << 2u;
    u32 k_r = ((lane >> 4u) << 3u) + (lane & 7u), k_c = ((lane >> 3u) & 1u) << 2u;
#pragma unroll
    for (u32 step = 0u; step < STEPS; step++) {
        u32 k0 = (warp * STEPS + step) * 8u;
        u32 a[4], b[4];
        attn_ldm_x4(a, &q[q_r][k0 + q_c]);
        attn_ldm_x4(b, &k[k_r][k0 + k_c]);
        attn_mma<USE_BF16>(s0, a, b);
        attn_mma<USE_BF16>(s1, a, b + 2u);
    }
    *reinterpret_cast<float2*>(&red[warp][g][t * 2u]) = make_float2(s0[0], s0[1]);
    *reinterpret_cast<float2*>(&red[warp][g + 8u][t * 2u]) = make_float2(s0[2], s0[3]);
    *reinterpret_cast<float2*>(&red[warp][g][8u + t * 2u]) = make_float2(s1[0], s1[1]);
    *reinterpret_cast<float2*>(&red[warp][g + 8u][8u + t * 2u]) = make_float2(s1[2], s1[3]);
}

template <bool USE_BF16 = false>
static __device__ __forceinline__ void attn_softmax_128(
    const float red[4][16][16], const u32 r_from[16], const u32 r_to[16], u32 grp, u32 nm, u32 nh,
    u32 j0, u32 p_end, u32 tid, float scale2, float m[16], float l[16], float corr[16],
    u32 p16[16][8]) {
    u32 h = tid >> 3u, seg = tid & 7u, c = seg << 1u;
    bool act = (h < nm) && (((grp >> (h / nh)) & 1u) != 0u);
    float v0 = attn_neg_inf(), v1 = attn_neg_inf();
    bool ok0 = false, ok1 = false;
    if (act) {
        u32 ri = h / nh, rf = r_from[ri], rt = r_to[ri];
        u32 lo = (rf > j0) ? (rf - j0) : 0u;
        u32 hi_lim = (rt < p_end) ? rt : p_end;
        u32 hi = (hi_lim > j0) ? ((hi_lim - j0 < 16u) ? (hi_lim - j0) : 16u) : 0u;
        ok0 = (c >= lo && c < hi);
        ok1 = (c + 1u >= lo && c + 1u < hi);
        if (ok0 || ok1) {
            float2 r0 = *reinterpret_cast<const float2*>(&red[0][h][c]);
            float2 r1 = *reinterpret_cast<const float2*>(&red[1][h][c]);
            float2 r2 = *reinterpret_cast<const float2*>(&red[2][h][c]);
            float2 r3 = *reinterpret_cast<const float2*>(&red[3][h][c]);
            if (ok0) v0 = (r0.x + r1.x + r2.x + r3.x) * scale2;
            if (ok1) v1 = (r0.y + r1.y + r2.y + r3.y) * scale2;
        }
    }
    float tmax = fmaxf(v0, v1);
    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4u, 8));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2u, 8));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1u, 8));
    float old_m = act ? m[h] : attn_neg_inf(), old_l = act ? l[h] : 0.0f;
    float next_m = (old_m > tmax) ? old_m : tmax;
    float cval = (old_l > 0.0f) ? ((next_m > old_m) ? attn_exp2(old_m - next_m) : 1.0f) : 0.0f;
    float p0v = ok0 ? attn_exp2(v0 - next_m) : 0.0f;
    float p1v = ok1 ? attn_exp2(v1 - next_m) : 0.0f;
    if (act) p16[h][seg] = attn_pack2<USE_BF16>(p0v, p1v);
    float psum = p0v + p1v;
    psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 4u, 8);
    psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2u, 8);
    psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1u, 8);
    if (act && seg == 0u) { m[h] = next_m; l[h] = old_l * cval + psum; corr[h] = cval; }
}

template <u32 NT, u32 V_STRIDE16, bool USE_BF16 = false>
static __device__ __forceinline__ void attn_pv_tile(float o[NT][4], const u32 p16[16][8],
                                                    const float corr[16], const u16* v16,
                                                    u32 d_base, u32 lane, u32 g, u32 t) {
    u32 a_p[4] = {p16[g][t], p16[g + 8u][t], p16[g][t + 4u], p16[g + 8u][t + 4u]};
    float c0 = corr[g], c1 = corr[g + 8u];
    if (__any_sync(0xFFFFFFFFu, c0 != 1.0f)) {
#pragma unroll
        for (u32 nt = 0u; nt < NT; nt++) { o[nt][0] *= c0; o[nt][1] *= c0; }
    }
    if (__any_sync(0xFFFFFFFFu, c1 != 1.0f)) {
#pragma unroll
        for (u32 nt = 0u; nt < NT; nt++) { o[nt][2] *= c1; o[nt][3] *= c1; }
    }
    u32 vr = lane & 15u, vc = (lane >> 4u) << 3u;
#pragma unroll
    for (u32 nt = 0u; nt < NT; nt += 2u) {
        u32 bv[4];
        attn_ldm_x4_t(bv, v16 + vr * V_STRIDE16 + d_base + nt * 8u + vc);
        attn_mma<USE_BF16>(o[nt], a_p, bv);
        attn_mma<USE_BF16>(o[nt + 1u], a_p, bv + 2u);
    }
}

struct alignas(16) mla_smem {
    u16 kv[2][16][576];
    float red[4][16][32];
    u32 p16[16][20];
    float m[16], l[16], corr[16];
    u32 tile_ids[32];
    u32 stop, valid_mask;
};



template <u32 KV_FMT, u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_unpack_row(const mla_pref_state& s, u32 l16, u32 tk,
                                                      u32* dst32) {
    u32 r7 = tk & 7u;
    if constexpr (KV_FMT == 0u) {
        attn_unpack_fp8_swz(s.p[0], dst32, l16 * 2u, r7);
        attn_unpack_fp8_swz(s.p[1], dst32, (l16 + 16u) * 2u, r7);
        if constexpr (K_DIM > 512u) if (l16 < 4u) attn_unpack_fp8_swz(s.p[2], dst32, (l16 + 32u) * 2u, r7);
    } else {
        float sc = attn_f16_to_f32(s.scale);
        u32 q0 = l16 * 4u;
        attn_unpack_int4_word(s.p[0].x, sc, dst32 + ((q0 ^ r7) << 2u));
        attn_unpack_int4_word(s.p[0].y, sc, dst32 + (((q0 + 1u) ^ r7) << 2u));
        attn_unpack_int4_word(s.p[0].z, sc, dst32 + (((q0 + 2u) ^ r7) << 2u));
        attn_unpack_int4_word(s.p[0].w, sc, dst32 + (((q0 + 3u) ^ r7) << 2u));
        if constexpr (K_DIM > 512u) if (l16 < 8u) *reinterpret_cast<uint4*>(dst32 + (((64u + l16) ^ r7) << 2u)) = s.p[1];
    }
}

template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_stage_f32(const float* kv, const float* kv_host,
                                                     const void* stage_kv, const u32* pt, u32 slot,
                                                     u32 j, u32 ctx, u32 sh, u32 l16, u32 tk, u32* dst32) {
    u32 r7 = tk & 7u;
    constexpr u32 Q4_MAX = K_DIM >> 2u;
    bool is_host = false;
    const float* rf = (j != 0xFFFFFFFFu)
        ? reinterpret_cast<const float*>(kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j, ctx, sh, u64(K_DIM) * 4ull, is_host))
        : nullptr;
    for (u32 q4 = l16; q4 < Q4_MAX; q4 += 16u) {
        uint2 o2 = make_uint2(0u, 0u);
        if (rf != nullptr) {
            float4 r = *reinterpret_cast<const float4*>(rf + u64(q4) * 4ull);
            o2 = make_uint2(mma::f32x2_to_f16x2(r.x, r.y), mma::f32x2_to_f16x2(r.z, r.w));
        }
        *reinterpret_cast<uint2*>(dst32 + (((q4 >> 1u) ^ r7) << 2u) + ((q4 & 1u) << 1u)) = o2;
    }
}

template <u32 KV_FMT, u32 K_DIM>
static __device__ __forceinline__ void mla_prefetch_tile(
    const mla_args& a, const mla_stage& st, const mla_window& win,
    const u32* tile_ids, u32 tk, u32 l16, u32 p0, mla_pref_state& pref) {
    u32 j = mla_tile_id(a.from_list, tile_ids, tk, p0 + tk, win.p_end);
    mla_prefetch_row<KV_FMT, K_DIM>(
        static_cast<const u8*>(a.kv), static_cast<const u8*>(a.kv_host), st.kv,
        a.page_table, win.slot, j, a.context, a.page_shift, l16, pref);
}

template <u32 KV_FMT, u32 OUT_W, u32 K_DIM = 576u>
static __device__ __forceinline__ void mla_attend_body(const mla_args& a, mla_smem& sm) {
    constexpr u32 NT = OUT_W >> 6u;
    constexpr u32 OUT_STRIDE = OUT_W + 4u;
    constexpr bool USE_BF16 = (KV_FMT == 1u || KV_FMT == 3u);
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    u32 wg = warp >> 2, wl = warp & 3u, split = blockIdx.x;
    u32 q_reg[K_DIM >> 6u][4];
    float o[NT][4];
    mla_window win;
    if (!mla_attend_init<4u, 256u, OUT_W, USE_BF16, NT, K_DIM>(a, sm, 0u, wl, g, t, q_reg, o, win))
        return;
    mla_stage st = mla_stage_for(a);
    u32 row = win.row, h0 = win.h0, slot = win.slot;
    u32 from = win.from, to = win.to, p_begin = win.p_begin, p_end = win.p_end;
    const u8 *kv_u8 = static_cast<const u8*>(a.kv), *kv_host_u8 = static_cast<const u8*>(a.kv_host);
    const u16 *kv_u16 = static_cast<const u16*>(a.kv), *kv_host_u16 = static_cast<const u16*>(a.kv_host);
    const float *kv_f32 = static_cast<const float*>(a.kv), *kv_host_f32 = static_cast<const float*>(a.kv_host);
    u32 tk = tid >> 4u, l16 = tid & 15u, d_base = warp * (NT * 8u);
    mla_lane_coords lc = mla_coords(wg, lane);
    u32 krow = lc.krow, kcol8 = lc.kcol8, vrow = lc.vrow, vcol8 = lc.vcol8, cb = lc.cb;
    u32 h = tid >> 4u, c = tid & 15u;
    constexpr bool USE_PREF = (KV_FMT == 0u || KV_FMT == 3u);
    float scale2 = mla_prep_loop(a, st, win, split, tid, 16u, sm.m, sm.tile_ids, &sm.valid_mask);
    mla_pref_state pref;
    if constexpr (KV_FMT == 1u) {
        u32 j0_init = mla_tile_id(a.from_list, sm.tile_ids, tk, p_begin + tk, p_end);
        mla_stage_bf16<16u, K_DIM, true>(kv_u16, kv_host_u16, st.kv, a.page_table, slot, j0_init, a.context, a.page_shift, l16, sm.kv[0][tk], tk & 7u);
        attn_cp_commit();
    } else if constexpr (USE_PREF) {
        mla_prefetch_tile<KV_FMT, K_DIM>(a, st, win, sm.tile_ids, tk, l16, p_begin, pref);
    }
    for (u32 p0 = p_begin; p0 < p_end; p0 += 32u) {
        bool has_next = (p0 + 32u < p_end);
        u32 vmask = mla_tile_vmask(a.from_list, sm.valid_mask, p0, p_end);
        bool do_hi = (vmask >> 16u) != 0u;
        u32 j1 = do_hi ? mla_tile_id(a.from_list, sm.tile_ids, 16u + tk, p0 + 16u + tk, p_end) : 0xFFFFFFFFu;
        float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
        if constexpr (KV_FMT == 1u) {
            if (do_hi) {
                mla_stage_bf16<16u, K_DIM, true>(kv_u16, kv_host_u16, st.kv, a.page_table, slot, j1, a.context, a.page_shift, l16, sm.kv[1][tk], tk & 7u);
                attn_cp_commit(); attn_cp_wait1();
            } else { attn_cp_wait0(); }
        } else if constexpr (USE_PREF) {
            mla_unpack_row<KV_FMT, K_DIM>(pref, l16, tk, reinterpret_cast<u32*>(sm.kv[0][tk]));
            if (do_hi) mla_prefetch_row<KV_FMT, K_DIM>(kv_u8, kv_host_u8, st.kv, a.page_table, slot, j1, a.context, a.page_shift, l16, pref);
        } else {
            u32 j0 = mla_tile_id(a.from_list, sm.tile_ids, tk, p0 + tk, p_end);
            mla_stage_f32<K_DIM>(kv_f32, kv_host_f32, st.kv, a.page_table, slot, j0, a.context, a.page_shift, l16, tk, reinterpret_cast<u32*>(sm.kv[0][tk]));
            if (do_hi) mla_stage_f32<K_DIM>(kv_f32, kv_host_f32, st.kv, a.page_table, slot, j1, a.context, a.page_shift, l16, tk, reinterpret_cast<u32*>(sm.kv[1][tk]));
        }
        prim::block_sync();
        if (vmask == 0u) {
            if (has_next) {
                mla_sync_ids(a, st, win, p0 + 32u, tid, sm.tile_ids, &sm.valid_mask);
                u32 nj0 = mla_tile_id(a.from_list, sm.tile_ids, tk, p0 + 32u + tk, p_end);
                if constexpr (KV_FMT == 1u) {
                    mla_stage_bf16<16u, K_DIM, true>(kv_u16, kv_host_u16, st.kv, a.page_table, slot, nj0, a.context, a.page_shift, l16, sm.kv[0][tk], tk & 7u);
                    attn_cp_commit();
                } else if constexpr (USE_PREF) {
                    mla_prefetch_tile<KV_FMT, K_DIM>(a, st, win, sm.tile_ids, tk, l16, p0 + 32u, pref);
                }
            }
            continue;
        }
        if ((vmask & 0xFFFFu) != 0u) mla_qk_half_swz<USE_BF16, K_DIM>(sm.kv[0], q_reg, krow, kcol8, wl, s0);
        if (do_hi) {
            if constexpr (KV_FMT == 1u) { attn_cp_wait0(); prim::block_sync(); }
            else if constexpr (USE_PREF) { mla_unpack_row<KV_FMT, K_DIM>(pref, l16, tk, reinterpret_cast<u32*>(sm.kv[1][tk])); prim::block_sync(); }
            mla_qk_half_swz<USE_BF16, K_DIM>(sm.kv[1], q_reg, krow, kcol8, wl, s1);
        }
        if (has_next && a.from_list != 0u)
            mla_load_ids(a.ids, st.ids, row, a.picks, from, to, p0 + 32u, p_end, tid, sm.tile_ids, &sm.valid_mask);
        u32 rsw_g = mla_red_swz(g), rc0 = (cb + t * 2u) ^ rsw_g, rc1 = (16u + cb + t * 2u) ^ rsw_g;
        mla_store_red(sm.red, wl, g, rc0, rc1, s0, s1, do_hi);
        prim::block_sync();
        if constexpr (USE_PREF) {
            if (has_next) mla_prefetch_tile<KV_FMT, K_DIM>(a, st, win, sm.tile_ids, tk, l16, p0 + 32u, pref);
        }
        bool ok0 = ((vmask >> c) & 1u) != 0u, ok1 = ((vmask >> (c + 16u)) & 1u) != 0u;
        u32 rsw_h = mla_red_swz(h), sc0 = c ^ rsw_h, sc1 = (c + 16u) ^ rsw_h;
        mla_softmax_step<USE_BF16>(sm.red, sm.p16, sm.m, sm.l, sm.corr, h, c, sc0, sc1, ok0, ok1, scale2);
        prim::block_sync();
        mla_rescale<NT>(o, sm.corr, g);
        if ((vmask & 0xFFFFu) != 0u) mla_pv_half<USE_BF16, NT, 576u, 20u, true, 0xFFFFFFFFu, (KV_FMT != 3u)>(sm.kv[0], sm.p16, 0u, d_base, vrow, vcol8, g, t, o);
        if constexpr (KV_FMT == 1u) {
            if (has_next) {
                prim::block_sync();
                u32 nj0 = mla_tile_id(a.from_list, sm.tile_ids, tk, p0 + 32u + tk, p_end);
                mla_stage_bf16<16u, K_DIM, true>(kv_u16, kv_host_u16, st.kv, a.page_table, slot, nj0, a.context, a.page_shift, l16, sm.kv[0][tk], tk & 7u);
                attn_cp_commit();
            }
        }
        if (do_hi) mla_pv_half<USE_BF16, NT, 576u, 20u, true, 0xFFFFFFFFu, (KV_FMT != 3u)>(sm.kv[1], sm.p16, 8u, d_base, vrow, vcol8, g, t, o);
        if (has_next) prim::block_sync();
    }
    TESSERA_PDL_GO();
    mla_finalize_m(a, tid, 16u, sm.m);
    u32 nh = (h0 + 16u <= a.heads) ? 16u : (a.heads - h0);
#if defined(MLA_ROT_OUT)
    static_assert(OUT_W == 512u, "MLA_ROT_OUT requires OUT_W == 512");
    if (a.splits == 1u) {
        mma::wht_o2_store(reinterpret_cast<float*>(sm.kv), a.part, o, sm.l, row, a.heads, h0, nh, d_base, g, t, tid);
        return;
    }
#endif
    attn_store_partials<NT, OUT_W, OUT_STRIDE>(a.part, o, sm.m, sm.l, row, a.heads, h0, nh, split, a.splits, d_base, g, t, tid);
}

#define MLA_ENTRY(NAME, T, FMT, ...) \
    extern "C" __global__ __launch_bounds__(MLA_THREADS, MLA_MIN_BLOCKS) void NAME(MLA_PARAMS(T)) { \
        __shared__ mla_smem sm; mla_attend_body<FMT, __VA_ARGS__>(MLA_PACK_ARGS, sm); }
#if defined(MLA_ROT_OUT)
#define MLA_DEF576(NAME, T, FMT)
#else
#define MLA_DEF576(NAME, T, FMT) MLA_ENTRY(NAME, T, FMT, 576u)
#endif
#define MLA_DEF(NAME, NAME512, NOPE, T, FMT) \
    MLA_DEF576(NAME, T, FMT) MLA_ENTRY(NAME512, T, FMT, 512u) MLA_ENTRY(NOPE, T, FMT, 512u, 512u)

MLA_DEF(tessera_mla_attend_fp8, tessera_mla_attend_512_fp8, tessera_mla_attend_nope_fp8, u8, 0u)
MLA_DEF(tessera_mla_attend_bf16, tessera_mla_attend_512_bf16, tessera_mla_attend_nope_bf16, u16, 1u)
MLA_DEF(tessera_mla_attend_f32, tessera_mla_attend_512_f32, tessera_mla_attend_nope_f32, float, 2u)
MLA_DEF(tessera_mla_attend_int4, tessera_mla_attend_512_int4, tessera_mla_attend_nope_int4, u8, 3u)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

// SM120 MXFP8 MLA shared memory for FP8 or INT4 KV.
template <u32 HG, u32 KV_FMT = 3u, u32 BUF = 1u>
struct alignas(16) mla_mx8_smem {
    static constexpr bool Q_SMEM = (KV_FMT == 0u && BUF == 1u);
    u8 nope[BUF][32][512], rope[BUF][32][64];
    alignas(16) float red[HG][4][16][32];
    u16 p8[HG][16][16];
    u32 p_sc[HG][16], nope_max[KV_FMT == 3u ? 16u : 1u];
    float m[16u * HG], l[16u * HG], corr[16u * HG];
    u64 row_ptrs[KV_FMT == 0u ? 256u : 1u];
    u32 stop, valid_masks[KV_FMT == 0u ? 8u : 1u];
    union {
        u32 q_hi[Q_SMEM ? 4u : 1u][Q_SMEM ? 128u : 1u];
        struct { uint2 q3[Q_SMEM ? 128u : 1u]; uint4 q4[Q_SMEM ? 64u : 1u]; } vq;
    };
    u8 rope_sc[KV_FMT == 3u ? 32u : 1u][2], nope_sc[16], q_sc_r[Q_SMEM ? 64u : 1u];
};

template <u32 HG>
static __device__ __forceinline__ float tile_i4_scale(mla_mx8_smem<HG, 3u>& sm, u32 r16, u32 l16, u32 lane, u32 amax16) {
    return mla_i4_tile_scale(sm.nope_max, sm.nope_sc, r16, l16, lane, amax16);
}
template <u32 HG, u32 K_DIM = 576u>
static __device__ __forceinline__ void unpack_i4_row(mla_mx8_smem<HG, 3u>& sm, u32 r, u32 l16, const mla_pref_state& pf, float inv) {
    mla_i4_unpack_row<K_DIM>(sm.nope[0], sm.rope[0], sm.rope_sc, r, l16, pf, inv);
}

template <u32 KV_FMT, u32 HG, u32 K_DIM = 576u, u32 BUF = 1u>
static __device__ __forceinline__ void mla_mx8_body(const mla_args& a, mla_mx8_smem<HG, KV_FMT, BUF>& sm) {
    constexpr u32 HSHIFT = (HG == 2u) ? 5u : 4u, NTH = 256u * HG;
    constexpr u32 Q_STEPS = (K_DIM == 512u) ? 4u : 5u;
    constexpr bool Q_SMEM = (KV_FMT == 0u && BUF == 1u);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 hg = (HG == 2u) ? (warp >> 3u) : 0u, lwarp = warp & 7u;
    u32 wg = lwarp >> 2u, wl = lwarp & 3u, split = blockIdx.x;
    u32 hgroups = (a.heads + (16u * HG) - 1u) >> HSHIFT;
    if (blockIdx.y / hgroups >= a.rows || split >= a.splits) return;
    TESSERA_PDL_WAIT();
    if constexpr (KV_FMT == 3u) if (tid < 16u) sm.nope_max[tid] = 0u;
    auto win = mla_window_for<5u, HSHIFT>(a, sm);
    u32 row = win.row, h0 = win.h0 + (hg << 4u), slot = win.slot;
    u32 nh = (win.h0 + 16u * HG <= a.heads) ? (16u * HG) : (a.heads - win.h0);
    u32 from = win.from, to = win.to, p_begin = win.p_begin, p_end = win.p_end;
    if (p_begin >= p_end) {
        TESSERA_PDL_GO();
        attn_store_empty<512u, 516u, NTH>(a.part, a.sinks, a.has_sinks, row, a.heads, win.h0, nh, split, a.splits, tid);
        return;
    }
    const u8* kv = static_cast<const u8*>(a.kv), *kv_host = static_cast<const u8*>(a.kv_host);
    mla_stage st = mla_stage_for(a);
    u32 qa[Q_SMEM ? 4u : 5u][4], q_sa[Q_SMEM ? 1u : 5u];
    {
        u32 qt[5][4], q_sc_t[5];
#if defined(MLA_ROT_Q)
        mla_mx8_load_q_rot<K_DIM>(a, row, h0, wl, g, t, lane, qt, q_sc_t);
#else
        mla_mx8_load_q<K_DIM, true>(a, row, h0, wl, g, t, lane, qt, q_sc_t);
#endif
        if constexpr (Q_SMEM) {
            q_sa[0] = (q_sc_t[0] & 0xFFu) | ((q_sc_t[1] & 0xFFu) << 8u) |
                      ((q_sc_t[2] & 0xFFu) << 16u) | ((q_sc_t[3] & 0xFFu) << 24u);
#pragma unroll
            for (u32 s = 0u; s < 3u; s++) { qa[s][0] = qt[s][0]; qa[s][1] = qt[s][1]; qa[s][2] = qt[s][2]; qa[s][3] = qt[s][3]; }
            if (wg == 0u) {
                u32 qtid = tid & 127u;
                sm.vq.q3[qtid] = make_uint2(qt[3][0], qt[3][1]);
                if constexpr (K_DIM == 512u) {
                    sm.q_hi[2][qtid] = qt[3][2]; sm.q_hi[3][qtid] = qt[3][3];
                } else if (wl < 2u) {
                    u32 ridx = (wl << 5u) | lane;
                    sm.q_sc_r[ridx] = u8(q_sc_t[4]);
                    sm.vq.q4[ridx] = make_uint4(qt[4][0], qt[4][1], qt[4][2], qt[4][3]);
                }
            }
            if constexpr (K_DIM > 512u) { qa[3][0] = qt[3][2]; qa[3][1] = qt[3][3]; }
        } else {
#pragma unroll
            for (u32 s = 0u; s < Q_STEPS; s++) {
                q_sa[s] = q_sc_t[s];
                qa[s][0] = qt[s][0]; qa[s][1] = qt[s][1]; qa[s][2] = qt[s][2]; qa[s][3] = qt[s][3];
            }
            if constexpr (KV_FMT == 0u) {
                q_sa[0] = (q_sc_t[0] & 0xFFu) | ((q_sc_t[1] & 0xFFu) << 8u) |
                          ((q_sc_t[2] & 0xFFu) << 16u) | ((q_sc_t[3] & 0xFFu) << 24u);
            }
        }
    }
    constexpr float LOG2E = 1.4426950408889634074f, LN2 = 0.69314718055994530942f;
    float scale2 = a.scale * LOG2E;
    if (a.has_sinks != 0u && split == 0u && tid < 16u * HG && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LOG2E;
    float o[8][4] = {};
    u32 tk = tid >> 3u, r16 = tid >> 4u, l16 = tid & 15u, vrow = lane;
    u32 krow = wg * 16u + ((lane >> 4u) << 3u) + (lane & 7u), kcol = ((lane >> 3u) & 1u) << 4u;
    u32 b_sc_r0 = wg * 16u + g, b_sc_r1 = wg * 16u + 8u + g;
    bool dev_only = (a.kv_host == nullptr);
#if MLA_FP8_DB
    auto stage_kv = [&](u32 b, u32 off) {
        if (dev_only) mla_stage_fp8_nope<true, (K_DIM > 512u)>(sm, b, off, tk, tid & 7u);
        else mla_stage_fp8_nope<false, (K_DIM > 512u)>(sm, b, off, tk, tid & 7u);
    };
#else
    auto stage_rope = [&](u32 off) {
        if constexpr (K_DIM > 512u) {
            if (dev_only) mla_stage_fp8_rope<true>(sm, 0u, off, tk, tid & 7u);
            else mla_stage_fp8_rope<false>(sm, 0u, off, tk, tid & 7u);
        }
    };
    auto stage_nope = [&](u32 off) {
        if (dev_only) mla_stage_fp8_nope<true>(sm, 0u, off, tk, tid & 7u);
        else mla_stage_fp8_nope<false>(sm, 0u, off, tk, tid & 7u);
    };
#endif
    mla_pref_state pf;
    if constexpr (KV_FMT == 0u) {
        mla_load_fp8_ptrs<K_DIM, 8u>(a, st, row, slot, from, to, p_begin, p_end, tid, sm.row_ptrs, sm.valid_masks);
        prim::block_sync();
#if MLA_FP8_DB
        stage_kv(0u, 0u);
#else
        stage_rope(0u); stage_nope(0u);
#endif
    } else if constexpr (HG == 2u) {
        u32 cur = mla_pick_id(a.ids, st.ids, row, a.picks, a.from_list, from, to, p_begin + r16, p_end);
        mla_prefetch_row<3u, K_DIM>(kv, kv_host, st.kv, a.page_table, slot, cur, a.context, a.page_shift, l16, pf);
    }
    u32 bi = 0u, d_base = lwarp << 6u, h_off = hg << 4u;
    for (u32 p0 = p_begin; p0 < p_end; p0 += 32u) {
        bool next = p0 + 32u < p_end;
        u32 nbi = (bi + 1u) & 7u, mask;
        if constexpr (KV_FMT == 0u) {
            mask = sm.valid_masks[bi];
            attn_cp_wait0(); prim::block_sync();
#if MLA_FP8_DB
            if (next) {
                if (nbi == 0u) {
                    mla_load_fp8_ptrs<K_DIM, 8u>(a, st, row, slot, from, to, p0 + 32u, p_end, tid, sm.row_ptrs, sm.valid_masks);
                    prim::block_sync();
                }
                u32 nxt = (bi & 1u) ^ 1u;
                stage_kv(nxt, nbi << 5u);
            }
            if (mask == 0u) { bi = nbi; continue; }
#else
            if (mask == 0u) {
                if (next) {
                    if (nbi == 0u) {
                        mla_load_fp8_ptrs<K_DIM, 8u>(a, st, row, slot, from, to, p0 + 32u, p_end, tid, sm.row_ptrs, sm.valid_masks);
                        prim::block_sync();
                    }
                    stage_rope(nbi << 5u); stage_nope(nbi << 5u);
                }
                bi = nbi; continue;
            }
#endif
        } else {
            mla_set_mask(a.ids, st.ids, row, a.picks, a.from_list, from, to, p0, p_end, tid, &sm.valid_masks[0]);
            if constexpr (HG == 2u) {
                float inv = tile_i4_scale(sm, r16, l16, lane, u32(pf.scale & 0x7FFFu));
                unpack_i4_row<HG, K_DIM>(sm, r16, l16, pf, inv);
                prim::block_sync();
                if (tid < 16u) sm.nope_max[tid] = 0u;
                if (next) {
                    u32 nj = mla_pick_id(a.ids, st.ids, row, a.picks, a.from_list, from, to, p0 + 32u + r16, p_end);
                    mla_prefetch_row<3u, K_DIM>(kv, kv_host, st.kv, a.page_table, slot, nj, a.context, a.page_shift, l16, pf);
                }
            } else {
                u32 j0 = mla_pick_id(a.ids, st.ids, row, a.picks, a.from_list, from, to, p0 + r16, p_end);
                u32 j1 = mla_pick_id(a.ids, st.ids, row, a.picks, a.from_list, from, to, p0 + 16u + r16, p_end);
                mla_pref_state a0, a1;
                mla_prefetch_row<3u, K_DIM>(kv, kv_host, st.kv, a.page_table, slot, j0, a.context, a.page_shift, l16, a0);
                mla_prefetch_row<3u, K_DIM>(kv, kv_host, st.kv, a.page_table, slot, j1, a.context, a.page_shift, l16, a1);
                float inv = tile_i4_scale(sm, r16, l16, lane, max(u32(a0.scale & 0x7FFFu), u32(a1.scale & 0x7FFFu)));
                unpack_i4_row<HG, K_DIM>(sm, r16, l16, a0, inv);
                unpack_i4_row<HG, K_DIM>(sm, 16u + r16, l16, a1, inv);
                prim::block_sync();
                if (tid < 16u) sm.nope_max[tid] = 0u;
            }
            mask = sm.valid_masks[0];
        }
        if (mask != 0u) {
            float s0[4] = {}, s1[4] = {};
            u32 qtid = tid & 127u, cur = (BUF == 2u) ? (bi & 1u) : 0u;
            MLA_MX8_QK_LOOP(KV_FMT, K_DIM, Q_SMEM, sm, cur, krow, kcol, wl, lane, qtid, qa, q_sa, b_sc_r0, b_sc_r1, s0, s1);
#if !MLA_FP8_DB
            if constexpr (KV_FMT == 0u) {
                if (next && nbi == 0u)
                    mla_load_fp8_ptrs<K_DIM, 8u>(a, st, row, slot, from, to, p0 + 32u, p_end, tid, sm.row_ptrs, sm.valid_masks);
            }
#endif
            mla_mx8_store_red(sm, hg, wl, wg, g, t, s0, s1);
            prim::block_sync();
#if !MLA_FP8_DB
            if constexpr (KV_FMT == 0u) if (next) stage_rope(nbi << 5u);
#endif
            mla_mx8_softmax(sm, hg, h_off, lwarp, lane, mask, scale2);
            prim::block_sync();
            MLA_MX8_PV_STEP(KV_FMT, sm, cur, hg, h_off, vrow, d_base, g, t, lane, o);
        }
#if !MLA_FP8_DB
        if (next) {
            prim::block_sync();
            if constexpr (KV_FMT == 0u) stage_nope(nbi << 5u);
        }
#endif
        bi = nbi;
    }
    TESSERA_PDL_GO();
    if (a.splits > 1u) {
        if (tid < 16u * HG && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LN2;
        prim::block_sync();
    }
#if defined(MLA_ROT_OUT)
    if (a.splits == 1u) { mma::wht_o4_store<HG, NTH>(reinterpret_cast<float*>(sm.nope), a.part, o, sm.l, row, a.heads, win.h0, hg, d_base, g, t, tid); return; }
#endif
    mla_mx8_store_o<8u>(a, o, sm.l + h_off, sm.m + h_off, row, h0, split, d_base, g, t, tid - (hg << 8u), 16u);
}

#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define MLA_FP8_MX8_BODY(KD) __shared__ mla_mx8_smem<1u, 0u, MLA_FP8_DB ? 2u : 1u> sm; mla_mx8_body<0u, 1u, KD, MLA_FP8_DB ? 2u : 1u>(MLA_PACK_ARGS, sm);
#define MLA_I4_MX8_BODY(HG, KD) __shared__ mla_mx8_smem<HG, 3u> sm; mla_mx8_body<3u, HG, KD>(MLA_PACK_ARGS, sm);
#else
#define MLA_FP8_MX8_BODY(KD) __shared__ mla_smem sm; mla_attend_body<0u, 512u, KD>(MLA_PACK_ARGS, sm);
#define MLA_I4_MX8_BODY(HG, KD) if constexpr (HG == 1u) { __shared__ mla_smem sm; mla_attend_body<3u, 512u, KD>(MLA_PACK_ARGS, sm); }
#endif
#define MLA_FP8_MX8_DEF(NAME, KD) \
    extern "C" __global__ __launch_bounds__(MLA_THREADS, MLA_FP8_MIN_BLOCKS) void NAME(MLA_PARAMS(u8)) { MLA_FP8_MX8_BODY(KD) }
#define MLA_I4_MX8_DEF(NAME, NTH, MB, HG, KD) \
    extern "C" __global__ __launch_bounds__(NTH, MB) void NAME(MLA_PARAMS(u8)) { MLA_I4_MX8_BODY(HG, KD) }

MLA_FP8_MX8_DEF(tessera_mla_attend_fp8_v512, 576u)
MLA_FP8_MX8_DEF(tessera_mla_attend_nope_fp8_v512, 512u)
MLA_I4_MX8_DEF(tessera_mla_attend_int4_v512, 256, MLA_MIN_BLOCKS, 1u, 576u)
MLA_I4_MX8_DEF(tessera_mla_attend_int4_32_v512, 512, 1, 2u, 576u)
MLA_I4_MX8_DEF(tessera_mla_attend_nope_int4_v512, 256, MLA_MIN_BLOCKS, 1u, 512u)
MLA_I4_MX8_DEF(tessera_mla_attend_nope_int4_32_v512, 512, 1, 2u, 512u)

// Combines split-K MLA partials for one row and head.
#if MLA_REDUCE_THREADS >= 256
#define MLA_SPLIT_LOOP _Pragma("unroll 1")
#else
#define MLA_SPLIT_LOOP
#endif
extern "C" __global__ __launch_bounds__(MLA_REDUCE_THREADS, MLA_REDUCE_MIN_BLOCKS) void REDUCE_FORM(MLA_REDUCE_NAME)(
    const float* part, mma::y_t* out, u32 lists, u32 splits, u32 out_w) {
    u32 list = blockIdx.x, tid = threadIdx.x, stride = out_w + 4u;
    if (list >= lists) return;
    TESSERA_PDL_WAIT();
    __shared__ float s_w[32], s_inv;
    const float* base = part + u64(list) * splits * stride;
    if (tid < 32u) {
        float2 ml = (tid < splits)
            ? *reinterpret_cast<const float2*>(base + u64(tid) * stride + out_w)
            : make_float2(attn_neg_inf(), 0.0f);
        float best = (ml.y > 0.0f) ? ml.x : attn_neg_inf();
#pragma unroll
        for (u32 off = 16u; off > 0u; off >>= 1u)
            best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, off));
        float w = (ml.y > 0.0f) ? __expf(ml.x - best) : 0.0f;
        if (tid < splits) s_w[tid] = w;
        float denom = ml.y * w;
#pragma unroll
        for (u32 off = 16u; off > 0u; off >>= 1u)
            denom += __shfl_xor_sync(0xFFFFFFFFu, denom, off);
        if (tid == 0u) s_inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    prim::block_sync();
    TESSERA_PDL_GO();
    for (u32 t4 = tid; t4 < (out_w >> 2u); t4 += blockDim.x) {
        float inv = s_inv;
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
        u32 d4 = t4 << 2;
        MLA_SPLIT_LOOP
        for (u32 s = 0u; s < splits; s++) if (s_w[s] > 0.0f) attn_fma4(sum, base + u64(s) * stride + d4, s_w[s]);
        float v[4] = {sum.x * inv, sum.y * inv, sum.z * inv, sum.w * inv};
#if defined(MLA_ROT_OUT)
        mma::wht128_red(v);
#endif
        mma::store_y4(out + u64(list) * out_w + d4, make_float4(v[0], v[1], v[2], v[3]));
    }
}

struct alignas(16) gqa_smem {
    u32 q[16][68], k[16][68], v[16][68];
    float red[4][16][16];
    u32 p16[16][8];
    float m[16], l[16], corr[16];
    u32 r_slot[16], r_from[16], r_to[16];
};

template <u32 KV_FMT>
static __device__ __forceinline__ void gqa_stage_vec(const void* ptr, u64 rb, u32 l8, bool valid,
                                                     bool is_host, u32* dst) {
    if constexpr (KV_FMT == 0u) {
        if (valid) attn_unpack_fp8(*reinterpret_cast<const uint4*>(static_cast<const u8*>(ptr) + rb + l8 * 16u), dst + l8 * 8u);
        else { *reinterpret_cast<uint4*>(dst + l8 * 8u) = make_uint4(0u, 0u, 0u, 0u); *reinterpret_cast<uint4*>(dst + l8 * 8u + 4u) = make_uint4(0u, 0u, 0u, 0u); }
    } else if constexpr (KV_FMT == 1u) {
        const u16* src = static_cast<const u16*>(ptr) + rb;
        if (is_host) {
            *reinterpret_cast<uint4*>(dst + l8 * 4u) = valid ? *reinterpret_cast<const uint4*>(src + l8 * 8u) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst + (l8 + 8u) * 4u) = valid ? *reinterpret_cast<const uint4*>(src + (l8 + 8u) * 8u) : make_uint4(0u, 0u, 0u, 0u);
        } else {
            u32 bytes = valid ? 16u : 0u;
            attn_cp_async16(dst + l8 * 4u, src + l8 * 8u, bytes);
            attn_cp_async16(dst + (l8 + 8u) * 4u, src + (l8 + 8u) * 8u, bytes);
        }
        attn_cp_commit();
    } else {
#pragma unroll
        for (u32 q4 = l8; q4 < 32u; q4 += 8u) {
            u32 h0 = 0u, h1 = 0u;
            if (valid) {
                u64 off = rb + u64(q4) * 4ull;
                float4 r;
                if constexpr (KV_FMT == 3u) r = prim::load_nvfp4x4(static_cast<const u8*>(ptr), off);
                else r = *reinterpret_cast<const float4*>(static_cast<const float*>(ptr) + off);
                h0 = attn_pack2<true>(r.x, r.y); h1 = attn_pack2<true>(r.z, r.w);
            }
            *reinterpret_cast<uint2*>(dst + q4 * 2u) = make_uint2(h0, h1);
        }
    }
}

template <u32 KV_FMT>
static __device__ __forceinline__ void gqa_attend_body(
    const mma::x_t* q, const void* k_ptr, const void* v_ptr, const u32* slots,
    const u32* positions, const float* sinks, mma::y_t* part, float scale, u32 rows, u32 keys,
    u32 context, u32 heads, u32 kv_heads, u32 before, u32 after, u32 splits,
    const u32* page_table, u32 page_shift, u32 has_sinks, const void* k_host, const void* v_host,
    gqa_smem& sm) {
    constexpr bool USE_BF16 = (KV_FMT >= 1u);
    constexpr bool ASYNC_KV = (KV_FMT == 1u);
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    u32 gqa = heads / kv_heads, nh = (gqa < 16u) ? gqa : 16u, per_kv = (gqa + 15u) >> 4;
    u32 r_tile = (KV_FMT != 2u && gqa <= 8u) ? ((16u / gqa < rows) ? (16u / gqa) : rows) : 1u;
    u32 row_groups = (rows + r_tile - 1u) / r_tile;
    u32 kg_groups = kv_heads * per_kv, split = blockIdx.x, rg = blockIdx.y / kg_groups, kg = blockIdx.y % kg_groups;
    if (rg >= row_groups || split >= splits) return;
    TESSERA_PDL_WAIT();
    TESSERA_PDL_GO();
    u32 r_start = ((row_groups - 1u) - rg) * r_tile;
    u32 nr = (r_start + r_tile <= rows) ? r_tile : (rows - r_start), nm = nr * nh;
    u32 kv_head = kg / per_kv, h0 = kv_head * gqa + ((kg % per_kv) << 4);
    if (tid < nr) {
        u32 r = r_start + tid, pos = positions[r];
        sm.r_slot[tid] = slots[r];
        sm.r_from[tid] = (pos > before) ? (pos - before) : 0u;
        sm.r_to[tid] = (pos + after < keys) ? (pos + after + 1u) : keys;
    }
    u32 tk = tid >> 3, lane8 = tid & 7u;
    const mma::x_t* q_row = (tk < nm) ? (q + u64((r_start + tk / nh) * heads + h0 + tk % nh) * 128ull) : nullptr;
#pragma unroll
    for (u32 q4 = lane8; q4 < 32u; q4 += 8u) {
        uint2 v = make_uint2(0u, 0u);
        if (tk < nm) {
            if constexpr (USE_BF16) { v = attn_load_pack4_bf16(q_row + u64(q4) * 4ull); }
            else {
                float4 qv = mma::load_x4(q_row + u64(q4) * 4ull);
                v = make_uint2(mma::f32x2_to_f16x2(qv.x, qv.y), mma::f32x2_to_f16x2(qv.z, qv.w));
            }
        }
        *reinterpret_cast<uint2*>(&sm.q[tk][q4 * 2u]) = v;
    }
    prim::block_sync();
    const u16* v16 = reinterpret_cast<const u16*>(sm.v);
    u32 d_base = warp << 5;
    u32 done = 0u, all_mask = (1u << nr) - 1u;
    for (u32 first = 0u; first < nr; first++) {
        if ((done >> first) & 1u) continue;
        u32 cur_slot = sm.r_slot[first];
        u32 u_from = sm.r_from[first], u_to = sm.r_to[first], grp = 1u << first;
        for (u32 pass = 0u; pass < nr; pass++) {
            bool grew = false;
            for (u32 ri = first + 1u; ri < nr; ri++) {
                if ((((done | grp) >> ri) & 1u) || sm.r_slot[ri] != cur_slot) continue;
                u32 rf = sm.r_from[ri], rt = sm.r_to[ri];
                if (rf <= u_to && rt >= u_from) {
                    if (rf < u_from) u_from = rf;
                    if (rt > u_to) u_to = rt;
                    grp |= 1u << ri;
                    grew = true;
                }
            }
            if (!grew) break;
        }
        done |= grp;
        u32 total_p = (u_to > u_from) ? (u_to - u_from) : 0u;
        u32 per = ((((total_p + 15u) >> 4) + splits - 1u) / splits) << 4;
        u32 p_begin = u_from + split * per, p_end = p_begin + per;
        if (p_begin > u_to) p_begin = u_to;
        if (p_end > u_to) p_end = u_to;
        if (p_begin >= p_end) {
            for (u32 ri = first; ri < nr; ri++)
                if ((grp >> ri) & 1u)
                    attn_store_empty<128u, 132u, 128u>(part, sinks, has_sinks, r_start + ri, heads, h0, nh, split, splits, tid);
            continue;
        }
        constexpr float LOG2E = 1.4426950408889634074f, LN2 = 0.69314718055994530942f;
        float scale2 = scale * LOG2E;
        if (tid < 16u) {
            if (tid < nm && ((grp >> (tid / nh)) & 1u)) {
                attn_init_head_state(sm.m[tid], sm.l[tid], sinks, has_sinks, split, h0 + tid % nh);
                if (has_sinks != 0u && split == 0u && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LOG2E;
            } else { sm.m[tid] = attn_neg_inf(); sm.l[tid] = 0.0f; }
            sm.corr[tid] = 0.0f;
#pragma unroll
            for (u32 c = 0u; c < 8u; c++) sm.p16[tid][c] = 0u;
        }
        prim::block_sync();
        float o[4][4];
#pragma unroll
        for (u32 nt = 0u; nt < 4u; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
        for (u32 j0 = p_begin; j0 < p_end; j0 += 16u) {
            u32 j = j0 + tk;
            bool valid = j < p_end, is_host = false;
            u64 kb = valid
                ? (kv_row_tier(page_table, cur_slot, j, context, page_shift, is_host) * kv_heads + kv_head) * 128ull
                : 0ull;
            gqa_stage_vec<KV_FMT>(is_host ? k_host : k_ptr, kb, lane8, valid, is_host, sm.k[tk]);
            gqa_stage_vec<KV_FMT>(is_host ? v_host : v_ptr, kb, lane8, valid, is_host, sm.v[tk]);
            if constexpr (ASYNC_KV) attn_cp_wait1();
            prim::block_sync();
            attn_qk_tile<2u, 68u, USE_BF16>(sm.q, sm.k, sm.red, warp, lane, g, t);
            prim::block_sync();
            attn_softmax_128<USE_BF16>(sm.red, sm.r_from, sm.r_to, grp, nm, nh, j0, p_end, tid, scale2, sm.m, sm.l, sm.corr, sm.p16);
            if constexpr (ASYNC_KV) attn_cp_wait0();
            prim::block_sync();
            attn_pv_tile<4u, 136u, USE_BF16>(o, sm.p16, sm.corr, v16, d_base, lane, g, t);
            if (j0 + 16u < p_end) prim::block_sync();
        }
#pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            u32 gh = g + (h << 3u);
            if (gh >= nm || !((grp >> (gh / nh)) & 1u)) continue;
            u32 row_i = r_start + gh / nh, head_i = h0 + gh % nh;
            float sc = (splits == 1u) ? ((sm.l[gh] > 0.0f) ? (1.0f / sm.l[gh]) : 0.0f) : 1.0f;
            mma::y_t* pg = part + ((splits == 1u) ? u64(row_i * heads + head_i) * 128ull
                                                  : (u64(row_i * heads + head_i) * splits + split) * 132ull);
#pragma unroll
            for (u32 nt = 0u; nt < 4u; nt++)
                mma::store_y2(pg + d_base + nt * 8u + (t << 1), o[nt][h * 2u] * sc, o[nt][h * 2u + 1u] * sc);
        }
        if (splits > 1u && tid < nm && ((grp >> (tid / nh)) & 1u)) {
            u64 ob = (u64((r_start + tid / nh) * heads + h0 + tid % nh) * splits + split) * 132ull;
            float mf = (sm.m[tid] > attn_neg_inf()) ? (sm.m[tid] * LN2) : attn_neg_inf();
            mma::store_y2(part + ob + 128u, mf, sm.l[tid]);
        }
        if (done != all_mask) prim::block_sync();
    }
}

#define GQA_DEF(NAME, T, FMT) \
    extern "C" __global__ __launch_bounds__(GQA_THREADS, GQA_MIN_BLOCKS) void NAME(const mma::x_t* q, const T* k, const T* v, const u32* slots, const u32* positions, const float* sinks, mma::y_t* part, float scale, u32 rows, u32 keys, u32 context, u32 heads, u32 kv_heads, u32 before, u32 after, u32 splits, const u32* page_table, u32 page_shift, u32 has_sinks, const T* k_host, const T* v_host) { \
        __shared__ gqa_smem sm; \
        gqa_attend_body<FMT>(q, k, v, slots, positions, sinks, part, scale, rows, keys, context, heads, kv_heads, before, after, splits, page_table, page_shift, has_sinks, k_host, v_host, sm); \
    }

GQA_DEF(tessera_gqa_attend_fp8, u8, 0u)
GQA_DEF(tessera_gqa_attend_bf16, u16, 1u)
GQA_DEF(tessera_gqa_attend_f32, float, 2u)
GQA_DEF(tessera_gqa_attend_nvfp4, u8, 3u)
// Warp-level reduction of split-K GQA partials for head_dim 128.
#ifndef GQA_REDUCE_THREADS
#define GQA_REDUCE_THREADS 128
#endif
#if GQA_REDUCE_THREADS == 128
#define GQA_REDUCE_NAME tessera_gqa_reduce
#else
#define GQA_REDUCE_NAME THREAD_ENTRY(GQA_REDUCE_THREADS, tessera_gqa_reduce)
#endif
extern "C" __global__ __launch_bounds__(GQA_REDUCE_THREADS, GQA_REDUCE_MIN_BLOCKS) void REDUCE_FORM(GQA_REDUCE_NAME)(
    const float* part, mma::y_t* out, u32 lists, u32 splits) {
    u32 list = blockIdx.x * (GQA_REDUCE_THREADS / 32u) + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (list >= lists) return;
    TESSERA_PDL_WAIT();
    const float* base = part + u64(list) * splits * 132ull;
    float best = attn_neg_inf(), denom = 0.0f;
    for (u32 s = lane; s < splits; s += 32u)
        if (base[u64(s) * 132ull + 129ull] > 0.0f) best = fmaxf(best, base[u64(s) * 132ull + 128ull]);
    for (u32 off = 16u; off > 0u; off >>= 1) best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, off));
    for (u32 s = lane; s < splits; s += 32u) {
        float ml = base[u64(s) * 132ull + 129ull];
        if (ml > 0.0f) denom += ml * __expf(base[u64(s) * 132ull + 128ull] - best);
    }
    for (u32 off = 16u; off > 0u; off >>= 1) denom += __shfl_xor_sync(0xFFFFFFFFu, denom, off);
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    u32 d4 = lane << 2;
    for (u32 s0 = 0u; s0 < splits; s0 += 32u) {
        u32 s = s0 + lane, n = (splits - s0 < 32u) ? (splits - s0) : 32u;
        float ml = (s < splits) ? base[u64(s) * 132ull + 129ull] : 0.0f;
        float my_w = (ml > 0.0f) ? __expf(base[u64(s) * 132ull + 128ull] - best) : 0.0f;
        for (u32 i = 0u; i < n; i++) { float w = __shfl_sync(0xFFFFFFFFu, my_w, i); if (w > 0.0f) attn_fma4(sum, base + u64(s0 + i) * 132ull + d4, w); }
    }
    TESSERA_PDL_GO();
    mma::store_y4(out + u64(list) * 128ull + d4, make_float4(sum.x * inv, sum.y * inv, sum.z * inv, sum.w * inv));
}
#endif
