#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"
#include "mla_i4.cuh"

#if defined(TESSERA_CUDA)

#define MLA64_THREADS 512
#ifndef MLA64_MIN_BLOCKS
#define MLA64_MIN_BLOCKS 1
#endif

struct alignas(16) mla64_smem {
#if defined(MLA64_KV3)
    u16 kv[3][16][576];
#else
    u16 kv[2][16][576];
#endif
    float red[4][4][16][32];
    u32 p16[4][16][20];
    float m[64], l[64], corr[64];
    u32 tile_ids[32];
    u32 stop, valid_mask, from, to;
#if defined(MLA64_MULTI_ROW)
    u32 q_hi[3][4][512];
#endif
};

#if defined(MLA64_MULTI_ROW)
static_assert(sizeof(mla64_smem) == 100240u, "mla64_smem mr size mismatch");
#elif defined(MLA64_KV3)
static_assert(sizeof(mla64_smem) == 94096u, "mla64_smem kv3 size mismatch");
#else
static_assert(sizeof(mla64_smem) == 75664u, "mla64_smem size mismatch");
#endif
static_assert(sizeof(mla64_smem::kv) == 36864u || sizeof(mla64_smem::kv) == 55296u, "mla64_smem kv size mismatch");
static_assert(32u * 416u <= sizeof(mla64_smem::red), "mla64_smem red i4 staging");

static __device__ __forceinline__ void mla64_pack_f32(float4 v, u32* dst) {
    *reinterpret_cast<uint2*>(dst) = make_uint2(mma::f32x2_to_f16x2(v.x, v.y), mma::f32x2_to_f16x2(v.z, v.w));
}
template <u32 Q4_MAX = 144u>
static __device__ __forceinline__ float4 mla64_ldg_f4(const float* p, u32 q4) {
    return (p != nullptr && q4 < Q4_MAX) ? __ldg(reinterpret_cast<const float4*>(p + u64(q4) * 4ull)) : make_float4(0.f, 0.f, 0.f, 0.f);
}
template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla64_stage_f32(
    const float* kv, const float* kv_host, const void* stage_kv, const u32* pt, u32 slot, u32 j0,
    u32 j1, bool has_hi, u32 ctx, u32 sh, u32 l32, u32 r7, u32* d0, u32* d1) {
    constexpr u32 Q4_MAX = K_DIM >> 2u; bool h0 = false, h1 = false;
    const float* r0 = (j0 != 0xFFFFFFFFu) ? reinterpret_cast<const float*>(kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j0, ctx, sh, u64(K_DIM) * 4ull, h0)) : nullptr;
    const float* r1 = (j1 != 0xFFFFFFFFu) ? reinterpret_cast<const float*>(kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j1, ctx, sh, u64(K_DIM) * 4ull, h1)) : nullptr;
#pragma unroll
    for (u32 i = 0u; i < 4u; i += 2u) {
        u32 qa = l32 + i * 32u, qb = qa + 32u;
        u32 oa = (((qa >> 1u) ^ r7) << 2u) + ((qa & 1u) << 1u), ob = (((qb >> 1u) ^ r7) << 2u) + ((qb & 1u) << 1u);
        float4 a0 = mla64_ldg_f4<Q4_MAX>(r0, qa), b0 = mla64_ldg_f4<Q4_MAX>(r1, qa);
        float4 a1 = mla64_ldg_f4<Q4_MAX>(r0, qb), b1 = mla64_ldg_f4<Q4_MAX>(r1, qb);
        mla64_pack_f32(a0, d0 + oa); mla64_pack_f32(a1, d0 + ob);
        if (has_hi) { mla64_pack_f32(b0, d1 + oa); mla64_pack_f32(b1, d1 + ob); }
    }
    if constexpr (K_DIM > 512u) {
        u32 q4 = l32 + 128u;
        if (q4 < Q4_MAX) {
            u32 o4 = (((q4 >> 1u) ^ r7) << 2u) + ((q4 & 1u) << 1u);
            mla64_pack_f32(mla64_ldg_f4<Q4_MAX>(r0, q4), d0 + o4);
            if (has_hi) mla64_pack_f32(mla64_ldg_f4<Q4_MAX>(r1, q4), d1 + o4);
        }
    }
}
template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla64_stage_fp8_one(
    const u8* kv, const u8* kv_host, const void* stage_kv, const u32* pt, u32 slot, u32 j,
    u32 ctx, u32 sh, u32 l32, u32 r7, u32* d) {
    bool h = false;
    const u8* r = (j != 0xFFFFFFFFu) ? kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j, ctx, sh, u64(K_DIM), h) : nullptr;
    uint4 pa = (r != nullptr) ? __ldg(reinterpret_cast<const uint4*>(r + u64(l32) * 16ull)) : make_uint4(0u, 0u, 0u, 0u);
    attn_unpack_fp8_swz(pa, d, l32 * 2u, r7);
    if constexpr (K_DIM > 512u) if (l32 < 4u) {
        uint4 pb = (r != nullptr) ? __ldg(reinterpret_cast<const uint4*>(r + u64(l32 + 32u) * 16ull)) : make_uint4(0u, 0u, 0u, 0u);
        attn_unpack_fp8_swz(pb, d, (l32 + 32u) * 2u, r7);
    }
}

static __device__ __forceinline__ void mla64_lds_qhi(u32 sm_base, u32 off, u32 q[4]) {
    u32 a = sm_base + off + (threadIdx.x << 2u);
    asm volatile(
        "ld.shared.b32 %0, [%4];\n"
        "ld.shared.b32 %1, [%4+2048];\n"
        "ld.shared.b32 %2, [%4+4096];\n"
        "ld.shared.b32 %3, [%4+6144];\n"
        : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(a));
}

template <bool USE_BF16, u32 K_DIM = 576u, u32 KV_OFF = 0u, u32 C_OFF = 0u, u32 Q_KEEP = (K_DIM >> 6u), bool SPLIT_S = false>
static __device__ __forceinline__ void mla64_qk_half(
    const u32 (*q_reg)[4], const mla64_smem& sm, u32 hg, u32 wl, u32 krow, u32 kcol8, u32 g, u32 t
#if defined(MLA64_KV3)
    , u32 kv_off
#endif
) {
    constexpr u32 K_STEPS = K_DIM >> 6u;
    u32 sm_base = u32(__cvta_generic_to_shared(&sm));
    if constexpr (SPLIT_S) {
        u32 lane = threadIdx.x & 31u, r7 = lane & 7u, c8 = (lane >> 3u) & 1u;
#if defined(MLA_ROT_Q)
        u32 q0 = (wl << 4u) + c8;
#else
        u32 q0 = wl * (K_STEPS << 1u) + c8;
#endif
        auto do_oct = [&](u32 r_off, u32 c_xor) {
#if defined(MLA64_KV3)
            u32 base = sm_base + kv_off + (r_off + r7) * 1152u;
#else
            u32 base = sm_base + KV_OFF + (r_off + r7) * 1152u;
#endif
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (u32 k = 0u; k < 4u; k++) {
                u32 addr = base + (((q0 + (k << 1u)) ^ r7) << 4u), b[2];
                attn_ldm_x2_s(b, addr); attn_mma<USE_BF16>(s, q_reg[k], b);
                attn_ldm_x2_s(b, addr + 128u); attn_mma<USE_BF16>(s, q_reg[k + 4u], b);
                if constexpr (K_STEPS == 9u) if (k == 0u) {
#if defined(MLA_ROT_Q)
                    attn_ldm_x2_s(b, base + (((64u + (wl << 1u) + c8) ^ r7) << 4u));
#else
                    attn_ldm_x2_s(b, addr + 256u);
#endif
                    attn_mma<USE_BF16>(s, q_reg[8], b);
                }
            }
            u32 a0 = sm_base + u32(sizeof(mla64_smem::kv)) + (((hg << 2u) + wl) << 11u) + (g << 7u) + (((t << 1u) ^ mla_red_swz(g)) << 2u);
            if constexpr (C_OFF != 0u) a0 ^= (C_OFF << 2u);
            mla_sts_f2(a0 ^ c_xor, s[0], s[1], s[2], s[3]);
        };
        do_oct(0u, 0u);
        do_oct(8u, 32u);
        return;
    }
#if defined(MLA64_KV3)
    u32 base = sm_base + kv_off + krow * 1152u;
#else
    u32 base = sm_base + KV_OFF + krow * 1152u;
#endif
#if defined(MLA_ROT_Q)
    u32 q0 = (wl << 4u) + kcol8, r7 = krow & 7u;
#else
    u32 q0 = wl * (K_STEPS << 1u) + kcol8, r7 = krow & 7u;
#endif
    float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (u32 k = 0u; k < 4u; k++) {
        u32 addr = base + (((q0 + (k << 1u)) ^ r7) << 4u);
        mla_qk_mma4<USE_BF16, 0u>(addr, q_reg[k], s0, s1);
#if defined(MLA64_MULTI_ROW)
        if (k + 4u >= Q_KEEP) {
            u32 qh[4];
            mla64_lds_qhi(sm_base, 75664u + (k + 4u - Q_KEEP) * 8192u, qh);
            mla_qk_mma4<USE_BF16, 128u>(addr, qh, s0, s1);
        } else {
            mla_qk_mma4<USE_BF16, 128u>(addr, q_reg[k + 4u], s0, s1);
        }
#else
        mla_qk_mma4<USE_BF16, 128u>(addr, q_reg[k + 4u], s0, s1);
#endif
        if constexpr (K_STEPS == 9u) {
            if (k == 0u) {
#if defined(MLA64_MULTI_ROW)
                u32 q8r[4];
                mla64_lds_qhi(sm_base, 92048u, q8r);
                const u32* q8p = q8r;
#else
                const u32* q8p = q_reg[8];
#endif
#if defined(MLA_ROT_Q)
                mla_qk_mma4<USE_BF16, 0u>(base + 1024u + ((((threadIdx.x >> 4u) ^ threadIdx.x) & 7u) << 4u), q8p, s0, s1);
#else
                mla_qk_mma4<USE_BF16, 256u>(addr, q8p, s0, s1);
#endif
            }
        }
    }
    u32 a0 = sm_base + u32(sizeof(mla64_smem::kv)) + (((hg << 2u) + wl) << 11u) + (g << 7u) + (((t << 1u) ^ mla_red_swz(g)) << 2u);
    if constexpr (C_OFF != 0u) a0 ^= (C_OFF << 2u);
    mla_sts_f2(a0, s0[0], s0[1], s0[2], s0[3]);
    mla_sts_f2(a0 ^ 32u, s1[0], s1[1], s1[2], s1[3]);
}

template <bool USE_BF16, bool FULL_FAST = true>
static __device__ __forceinline__ void mla64_softmax(
    mla64_smem& sm, u32 vmask, float scale2, u32 tid) {
    u32 sh = tid >> 3u, sc_pair = tid & 7u, shg = sh >> 4u, shl = sh & 15u;
    u32 red_base = u32(__cvta_generic_to_shared(&sm)) + u32(sizeof(mla64_smem::kv));
    mla_probs pr = mla_softmax_core<FULL_FAST>(sm, red_base, vmask, scale2, tid);
    sm.p16[shg][shl][sc_pair] = attn_pack2<USE_BF16>(pr.p.x, pr.p.y);
    sm.p16[shg][shl][8u + sc_pair] = attn_pack2<USE_BF16>(pr.p.z, pr.p.w);
}

static __device__ __forceinline__ u32 mla64_range_mask(u32 from, u32 to, u32 p0, u32 p_end) {
    u32 hi = (to < p_end) ? to : p_end;
    if (hi <= p0 || from >= p0 + 32u || from >= hi) return 0u;
    u32 lo_k = (from > p0) ? (from - p0) : 0u;
    u32 hi_k = (hi - p0 < 32u) ? (hi - p0) : 32u;
    u32 hi_m = (hi_k == 32u) ? 0xFFFFFFFFu : ((1u << hi_k) - 1u);
    return hi_m & ~((1u << lo_k) - 1u);
}

template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla64_fp8_raw_issue(
    const mla_args& a, const void* stage_kv, u32 slot, u32 j, u32 l32, u8* raw) {
    bool h = false;
    const u8* r = (j != 0xFFFFFFFFu) ? kv_row_ptr(a.kv, a.kv_host, stage_kv, a.page_table, slot, j, a.context, a.page_shift, u64(K_DIM), h) : static_cast<const u8*>(a.kv);
#pragma unroll
    for (u32 c = l32; c < (K_DIM >> 4u); c += 32u) {
        if (h) *reinterpret_cast<uint4*>(raw + c * 16u) = __ldg(reinterpret_cast<const uint4*>(r + c * 16u));
        else attn_cp_async16(raw + c * 16u, r + c * 16u, (j != 0xFFFFFFFFu) ? 16u : 0u);
    }
}
template <u32 K_DIM = 576u>
static __device__ __forceinline__ void mla64_fp8_raw_cvt(const u8* raw, u32 l32, u32 r7, u32* d) {
#pragma unroll
    for (u32 c = l32; c < (K_DIM >> 4u); c += 32u) attn_unpack_fp8_swz(*reinterpret_cast<const uint4*>(raw + c * 16u), d, c * 2u, r7);
}
template <u32 KV_FMT, u32 K_DIM = 576u>
static __device__ __forceinline__ void mla64_stage_tile(
    const mla_args& a, u32 slot, u32 p_end, const void* stage_kv, u32 p0, bool has_hi, u32 tk,
    u32 l32, mla64_smem& sm) {
    u32 r7 = tk & 7u;
    if constexpr (KV_FMT == 1u) {
        if (has_hi) {
            u32 j1 = (a.from_list != 0u) ? sm.tile_ids[16u + tk] : ((p0 + 16u + tk < p_end) ? (p0 + 16u + tk) : 0xFFFFFFFFu);
            mla_stage_bf16<32u, K_DIM, true>(static_cast<const u16*>(a.kv), static_cast<const u16*>(a.kv_host),
                             stage_kv, a.page_table, slot, j1, a.context, a.page_shift, l32, sm.kv[1][tk], r7);
            attn_cp_commit(); attn_cp_wait1();
        } else attn_cp_wait0();
        return;
    }
    u32 j0 = (a.from_list != 0u) ? sm.tile_ids[tk] : ((p0 + tk < p_end) ? (p0 + tk) : 0xFFFFFFFFu);
    u32 *d0 = reinterpret_cast<u32*>(sm.kv[0][tk]), *d1 = reinterpret_cast<u32*>(sm.kv[1][tk]);
    if constexpr (KV_FMT == 0u) {
        mla64_stage_fp8_one<K_DIM>(static_cast<const u8*>(a.kv), static_cast<const u8*>(a.kv_host), stage_kv, a.page_table, slot, j0, a.context, a.page_shift, l32, r7, d0);
        if (has_hi) {
            u32 j1 = (a.from_list != 0u) ? sm.tile_ids[16u + tk] : ((p0 + 16u + tk < p_end) ? (p0 + 16u + tk) : 0xFFFFFFFFu);
            mla64_stage_fp8_one<K_DIM>(static_cast<const u8*>(a.kv), static_cast<const u8*>(a.kv_host), stage_kv, a.page_table, slot, j1, a.context, a.page_shift, l32, r7, d1);
        }
    } else if constexpr (KV_FMT == 2u) {
        u32 j1 = has_hi ? ((a.from_list != 0u) ? sm.tile_ids[16u + tk] : ((p0 + 16u + tk < p_end) ? (p0 + 16u + tk) : 0xFFFFFFFFu)) : 0xFFFFFFFFu;
        mla64_stage_f32<K_DIM>(static_cast<const float*>(a.kv), static_cast<const float*>(a.kv_host), stage_kv, a.page_table, slot, j0, j1, has_hi, a.context, a.page_shift, l32, r7, d0, d1);
    }
}

#if defined(MLA64_MULTI_ROW)
template <typename SM>
static __device__ __forceinline__ void mla64_mr_init_meta(const mla_args& a, u32 r_base, u32 tid, SM& sm) {
    constexpr u32 RG = MLA64_MULTI_ROW, HG_PER_ROW = 4u / RG;
    constexpr float LOG2E = 1.4426950408889634074f;
    if (tid == 0u) {
        for (u32 r = 0u; r < RG; r++) {
            u32 row = r_base + r;
            if (row < a.rows) {
                u32 pos = a.positions[row], to = (pos + a.after < a.keys) ? (pos + a.after + 1u) : a.keys;
                sm.tile_ids[r] = a.slots[row];
                sm.tile_ids[4u + r] = (pos > a.before) ? (pos - a.before) : 0u;
                sm.tile_ids[8u + r] = (to > a.picks) ? a.picks : to;
            } else { sm.tile_ids[r] = 0xFFFFFFFFu; sm.tile_ids[4u + r] = 0u; sm.tile_ids[8u + r] = 0u; }
        }
        u32 done = 0u, nr = 0u;
        for (u32 first = 0u; first < RG; first++) {
            if (((done >> first) & 1u) != 0u || sm.tile_ids[first] == 0xFFFFFFFFu) continue;
            u32 sl = sm.tile_ids[first], u_from = 0xFFFFFFFFu, u_to = 0u;
            for (u32 r = first; r < RG; r++) if (sm.tile_ids[r] == sl) {
                done |= (1u << r);
                if (sm.tile_ids[4u + r] < sm.tile_ids[8u + r]) {
                    u_from = min(u_from, sm.tile_ids[4u + r]); u_to = max(u_to, sm.tile_ids[8u + r]);
                }
            }
            if (u_from < u_to) {
                u32 per = (((((u_to - u_from) + 31u) >> 5u) + a.splits - 1u) / a.splits) << 5u;
                u32 pb = min(u_to, u_from + blockIdx.x * per), pe = min(u_to, pb + per);
                if (pb < pe) { sm.tile_ids[16u + nr] = sl; sm.tile_ids[20u + nr] = pb; sm.tile_ids[24u + nr] = pe; nr++; }
            }
        }
        sm.tile_ids[12] = nr; sm.tile_ids[15] = 0u; sm.tile_ids[28] = r_base;
    }
    if (tid < 64u) {
        u32 sh_rg = (tid >> 4u) / HG_PER_ROW, sh_h = ((tid >> 4u) % HG_PER_ROW) * 16u + (tid & 15u);
        if (r_base + sh_rg < a.rows && sh_h < a.heads) {
            attn_init_head_state(sm.m[tid], sm.l[tid], a.sinks, a.has_sinks, blockIdx.x, sh_h);
            if (a.has_sinks != 0u && blockIdx.x == 0u && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LOG2E;
        } else { sm.m[tid] = attn_neg_inf(); sm.l[tid] = 0.0f; }
    }
}
#endif

template <u32 KV_FMT, u32 OUT_W, u32 K_DIM = 576u>
static __device__ __forceinline__ void mla64_attend_body(const mla_args& a, mla64_smem& sm) {
    constexpr u32 NT = OUT_W >> 5u;
    constexpr u32 OUT_STRIDE = OUT_W + 4u;
    constexpr bool USE_BF16 = (KV_FMT == 1u || KV_FMT == 3u);
    constexpr float LOG2E = 1.4426950408889634074f;
    constexpr float LN2 = 0.69314718055994530942f;
    float o[NT][4];
#if defined(MLA64_MULTI_ROW)
    constexpr u32 RG = MLA64_MULTI_ROW;
    constexpr u32 HG_PER_ROW = 4u / RG;
    u32 r_groups = (a.rows + RG - 1u) / RG;
    if (blockIdx.y >= r_groups || blockIdx.x >= a.splits) return;
    TESSERA_PDL_WAIT();
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 hg = warp >> 2u, wl = warp & 3u, krow = lane & 15u, kcol8 = lane >> 4u;
    // Max zero-spill Q_KEEP: 6 for 576, 5+KV_FMT for 512.
    constexpr u32 Q_KEEP = ((K_DIM >> 6u) == 9u) ? 6u : (5u + KV_FMT);
    u32 q_reg[Q_KEEP][4];
    {
        u32 r_base = (r_groups - 1u - blockIdx.y) * RG;
        mla64_mr_init_meta(a, r_base, tid, sm);
        u32 qt[K_DIM >> 6u][4];
        if (r_base + (hg / HG_PER_ROW) < a.rows)
            mla_load_q<USE_BF16, K_DIM>(a, r_base + (hg / HG_PER_ROW), (hg % HG_PER_ROW) << 4u, wl, g, t, qt);
        else {
#pragma unroll
            for (u32 s = 0u; s < (K_DIM >> 6u); s++) qt[s][0] = qt[s][1] = qt[s][2] = qt[s][3] = 0u;
        }
#pragma unroll
        for (u32 s = 0u; s < Q_KEEP; s++) { q_reg[s][0] = qt[s][0]; q_reg[s][1] = qt[s][1]; q_reg[s][2] = qt[s][2]; q_reg[s][3] = qt[s][3]; }
#pragma unroll
        for (u32 j = 0u; j < (K_DIM >> 6u) - Q_KEEP; j++) {
            sm.q_hi[j][0][tid] = qt[Q_KEEP + j][0];
            sm.q_hi[j][1][tid] = qt[Q_KEEP + j][1];
            sm.q_hi[j][2][tid] = qt[Q_KEEP + j][2];
            sm.q_hi[j][3][tid] = qt[Q_KEEP + j][3];
        }
    }
#pragma unroll
    for (u32 nt = 0u; nt < NT; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    prim::block_sync();
    while (sm.tile_ids[15] < sm.tile_ids[12]) {
        u32 idx = sm.tile_ids[15], sl = sm.tile_ids[16u + idx], pb = sm.tile_ids[20u + idx], pe = sm.tile_ids[24u + idx];
        constexpr bool DIRECT_ROPE = (K_DIM > 512u && OUT_W == 512u);
        constexpr u32 I4_ROW = (K_DIM == 512u || DIRECT_ROPE) ? 288u : 416u;
        u8* raw = reinterpret_cast<u8*>(sm.red);
        auto i4_mr_issue = [&](u32 p) {
            u32 j0 = (p + warp < pe) ? (p + warp) : 0xFFFFFFFFu;
            mla64_i4_raw_issue<K_DIM, DIRECT_ROPE>(a, nullptr, sl, j0, lane, raw + warp * I4_ROW, DIRECT_ROPE ? sm.kv[0][warp] : nullptr, warp & 7u);
            if (p + 16u < pe) {
                u32 j1 = (p + 16u + warp < pe) ? (p + 16u + warp) : 0xFFFFFFFFu;
                mla64_i4_raw_issue<K_DIM, DIRECT_ROPE>(a, nullptr, sl, j1, lane, raw + (16u + warp) * I4_ROW, DIRECT_ROPE ? sm.kv[1][warp] : nullptr, warp & 7u);
            }
            attn_cp_commit();
        };
        if constexpr (KV_FMT == 1u) {
            u32 j0 = (pb + warp < pe) ? (pb + warp) : 0xFFFFFFFFu;
            mla_stage_bf16<32u, K_DIM, true>(static_cast<const u16*>(a.kv), static_cast<const u16*>(a.kv_host),
                             nullptr, a.page_table, sl, j0, a.context, a.page_shift, lane, sm.kv[0][warp], warp & 7u);
            attn_cp_commit();
        } else if constexpr (KV_FMT == 3u) {
            i4_mr_issue(pb);
        }
        for (u32 p0 = pb; p0 < pe; p0 += 32u) {
            bool has_hi = (p0 + 16u < pe), has_next = (p0 + 32u < pe);
            if constexpr (KV_FMT == 3u) {
                attn_cp_wait0(); __syncwarp();
                mla_i4_cvt_tile<K_DIM, DIRECT_ROPE>(raw, true, has_hi, warp, lane, sm.kv);
            } else {
                mla64_stage_tile<KV_FMT, K_DIM>(a, sl, pe, nullptr, p0, has_hi, warp, lane, sm);
            }
            prim::block_sync();
            mla64_qk_half<USE_BF16, K_DIM, 0u, 0u, Q_KEEP>(q_reg, sm, hg, wl, krow, kcol8, g, t);
            if (has_hi) {
                if constexpr (KV_FMT == 1u) { attn_cp_wait0(); prim::block_sync(); }
                mla64_qk_half<USE_BF16, K_DIM, 18432u, 16u, Q_KEEP>(q_reg, sm, hg, wl, krow, kcol8, g, t);
            }
            prim::block_sync();
            u32 sh_rg = (tid >> 7u) / HG_PER_ROW;
            u32 vm_s = (sm.tile_ids[sh_rg] == sl)
                ? mla64_range_mask(sm.tile_ids[4u + sh_rg], sm.tile_ids[8u + sh_rg], p0, pe) : 0u;
            mla64_softmax<USE_BF16, true>(sm, vm_s, a.scale * LOG2E, tid);
            prim::block_sync();
            if constexpr (KV_FMT == 3u) if (has_next) i4_mr_issue(p0 + 32u);
            u32 d_base = wl * (NT * 8u);
            mla_rescale<NT>(o, sm.corr + (hg << 4u), g);
            mla_pv_half<USE_BF16, NT, 576u, 20u, true, 0u>(sm.kv[0], sm.p16[hg], 0u, d_base, krow, kcol8, g, t, o);
            if constexpr (KV_FMT == 1u) {
                if (has_next) {
                    prim::block_sync();
                    u32 nj0 = (p0 + 32u + warp < pe) ? (p0 + 32u + warp) : 0xFFFFFFFFu;
                    mla_stage_bf16<32u, K_DIM, true>(static_cast<const u16*>(a.kv), static_cast<const u16*>(a.kv_host),
                                     nullptr, a.page_table, sl, nj0, a.context, a.page_shift, lane, sm.kv[0][warp], warp & 7u);
                    attn_cp_commit();
                }
            }
            if (has_hi)
                mla_pv_half<USE_BF16, NT, 576u, 20u, true, 18432u>(sm.kv[1], sm.p16[hg], 8u, d_base, krow, kcol8, g, t, o);
            if (has_next) prim::block_sync();
        }
        prim::block_sync();
        if (tid == 0u) sm.tile_ids[15] += 1u;
        prim::block_sync();
    }
    TESSERA_PDL_GO();
    if (a.splits > 1u && tid < 64u && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LN2;
    if (a.splits > 1u) prim::block_sync();
    u32 my_row = sm.tile_ids[28] + (hg / HG_PER_ROW);
    u32 my_h0 = (hg % HG_PER_ROW) << 4u;
    if (my_row < a.rows && my_h0 < a.heads) {
#if defined(MLA_ROT_OUT)
        static_assert(OUT_W == 512u, "MLA_ROT_OUT requires OUT_W == 512");
        if (a.splits == 1u) { mla64_wht_store_o(a, o, sm.l + (hg << 4u), my_row, my_h0, wl, g, t); return; }
#endif
        u32 nh = min(16u, a.heads - my_h0);
        attn_store_partials<NT, OUT_W, OUT_STRIDE>(
            a.part, o, sm.m + (hg << 4u), sm.l + (hg << 4u), my_row, a.heads, my_h0,
            nh, blockIdx.x, a.splits, wl * (NT * 8u), g, t, tid & 127u);
    }
#else
    u32 q_reg[K_DIM >> 6u][4];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 hg = warp >> 2u, wl = warp & 3u;
    u32 tk = warp, l32 = lane, krow = lane & 15u, kcol8 = lane >> 4u;
    mla_window win;
    if (!mla_attend_init<6u, 512u, OUT_W, USE_BF16, NT, K_DIM>(a, sm, hg << 4u, wl, g, t, q_reg, o, win))
        return;
    if (tid == 0u) { sm.from = win.from; sm.to = win.to; }
    if (a.has_sinks != 0u && blockIdx.x == 0u && tid < 64u && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LOG2E;
    if (a.from_list != 0u)
        mla_load_ids(a.ids, mla_stage_for(a).ids, win.row, a.picks, win.from, win.to, win.p_begin, win.p_end, tid, sm.tile_ids, &sm.valid_mask);
    prim::block_sync();
    auto st_bf16 = [&](u32 bi, u32 j) {
        mla_stage_bf16<32u, K_DIM, true>(static_cast<const u16*>(a.kv), static_cast<const u16*>(a.kv_host),
            mla_stage_for(a).kv, a.page_table, win.slot, j, a.context, a.page_shift, l32, sm.kv[bi][tk], tk & 7u);
        attn_cp_commit();
    };
#if defined(MLA64_KV3)
    if constexpr (KV_FMT == 1u) {
        st_bf16(0u, sm.tile_ids[tk]);
        if ((sm.valid_mask >> 16u) != 0u) st_bf16(1u, sm.tile_ids[16u + tk]);
        u32 b0 = 0u, d_base = wl * (NT * 8u);
        for (u32 p0 = win.p_begin; p0 < win.p_end; p0 += 32u) {
            bool has_next = (p0 + 32u < win.p_end); u32 vmask = sm.valid_mask;
            attn_cp_wait0(); prim::block_sync();
            if (has_next) mla_load_ids(a.ids, mla_stage_for(a).ids, win.row, a.picks, sm.from, sm.to, p0 + 32u, win.p_end, tid, sm.tile_ids, &sm.valid_mask);
            u32 b1 = (b0 == 2u) ? 0u : (b0 + 1u);
            if ((vmask & 0xFFFFu) != 0u) mla64_qk_half<USE_BF16, K_DIM, 0u, 0u, (K_DIM >> 6u), (OUT_W > 512u)>(q_reg, sm, hg, wl, krow, kcol8, g, t, b0 * 18432u);
            if ((vmask >> 16u) != 0u) mla64_qk_half<USE_BF16, K_DIM, 0u, 16u, (K_DIM >> 6u), (OUT_W > 512u)>(q_reg, sm, hg, wl, krow, kcol8, g, t, b1 * 18432u);
            prim::block_sync();
            if (has_next) st_bf16((b0 == 0u) ? 2u : (b0 - 1u), sm.tile_ids[tk]);
            if (vmask != 0u) {
                mla64_softmax<USE_BF16>(sm, vmask, a.scale * LOG2E, tid); prim::block_sync();
                mla_rescale<NT>(o, sm.corr + (hg << 4u), g);
                if ((vmask & 0xFFFFu) != 0u) mla_pv_half<USE_BF16, NT, 576u, 20u, true, 0u>(sm.kv[b0], sm.p16[hg], 0u, d_base, krow, kcol8, g, t, o);
            }
            if (has_next && (sm.valid_mask >> 16u) != 0u) { if (vmask != 0u) prim::block_sync(); st_bf16(b0, sm.tile_ids[16u + tk]); }
            if ((vmask >> 16u) != 0u) mla_pv_half<USE_BF16, NT, 576u, 20u, true, 18432u>(sm.kv[b1], sm.p16[hg], 8u, d_base, krow, kcol8, g, t, o);
            b0 = (b0 == 0u) ? 2u : (b0 - 1u);
        }
    } else
#endif
    {
        constexpr bool DIRECT_ROPE = (K_DIM > 512u && OUT_W == 512u);
        u8* raw = reinterpret_cast<u8*>(sm.red);
        auto fp8_issue = [&](u32 p) {
            const void* st_kv = mla_stage_for(a).kv;
            mla64_fp8_raw_issue<K_DIM>(a, st_kv, win.slot, mla_tile_id(a.from_list, sm.tile_ids, tk, p + tk, win.p_end), l32, raw + tk * K_DIM);
            mla64_fp8_raw_issue<K_DIM>(a, st_kv, win.slot, mla_tile_id(a.from_list, sm.tile_ids, 16u + tk, p + 16u + tk, win.p_end), l32, raw + (16u + tk) * K_DIM);
            attn_cp_commit();
        };
        auto i4_issue = [&](u32 p) {
            u32 vm = mla_tile_vmask(a.from_list, sm.valid_mask, p, win.p_end);
            mla_i4_issue_tile<K_DIM, DIRECT_ROPE>(
                a, mla_stage_for(a).kv, win.slot, sm.tile_ids, p, win.p_end, vm, tk, l32, raw, sm.kv);
        };
        if constexpr (KV_FMT == 0u) fp8_issue(win.p_begin);
        if constexpr (KV_FMT == 1u) st_bf16(0u, mla_tile_id(a.from_list, sm.tile_ids, tk, win.p_begin + tk, win.p_end));
        if constexpr (KV_FMT == 3u) i4_issue(win.p_begin);
        for (u32 p0 = win.p_begin; p0 < win.p_end; p0 += 32u) {
            u32 ltid = tid;
            if constexpr (OUT_W > 512u) asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ltid));
            u32 tid = ltid, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
            u32 hg = warp >> 2u, wl = warp & 3u, tk = warp, l32 = lane, krow = lane & 15u, kcol8 = lane >> 4u;
            bool has_next = (p0 + 32u < win.p_end);
            u32 vmask = (a.from_list != 0u) ? sm.valid_mask : ((p0 + 32u <= win.p_end) ? 0xFFFFFFFFu : ((1u << (win.p_end - p0)) - 1u));
            if constexpr (KV_FMT == 0u) {
                attn_cp_wait0();
                mla64_fp8_raw_cvt<K_DIM>(raw + tk * K_DIM, l32, tk & 7u, reinterpret_cast<u32*>(sm.kv[0][tk]));
                mla64_fp8_raw_cvt<K_DIM>(raw + (16u + tk) * K_DIM, l32, tk & 7u, reinterpret_cast<u32*>(sm.kv[1][tk]));
            } else if constexpr (KV_FMT == 3u) {
                attn_cp_wait0();
                if (vmask != 0u) {
                    __syncwarp();
                    mla_i4_cvt_tile<K_DIM, DIRECT_ROPE>(raw, (vmask & 0xFFFFu) != 0u, (vmask >> 16u) != 0u, tk, l32, sm.kv);
                }
            } else mla64_stage_tile<KV_FMT, K_DIM>(a, win.slot, win.p_end, mla_stage_for(a).kv, p0, (vmask >> 16u) != 0u, tk, l32, sm);
            prim::block_sync();
            if (vmask == 0u) {
                if (has_next) {
                    if (a.from_list != 0u) { mla_load_ids(a.ids, mla_stage_for(a).ids, win.row, a.picks, sm.from, sm.to, p0 + 32u, win.p_end, tid, sm.tile_ids, &sm.valid_mask); prim::block_sync(); }
                    if constexpr (KV_FMT == 0u) fp8_issue(p0 + 32u);
                    if constexpr (KV_FMT == 1u) st_bf16(0u, mla_tile_id(a.from_list, sm.tile_ids, tk, p0 + 32u + tk, win.p_end));
                    if constexpr (KV_FMT == 3u) i4_issue(p0 + 32u);
                }
                continue;
            }
            if ((vmask & 0xFFFFu) != 0u) mla64_qk_half<USE_BF16, K_DIM, 0u, 0u, (K_DIM >> 6u), (OUT_W > 512u)>(q_reg, sm, hg, wl, krow, kcol8, g, t
#if defined(MLA64_KV3)
                , 0u
#endif
            );
            if ((vmask >> 16u) != 0u) {
                if constexpr (KV_FMT == 1u) { attn_cp_wait0(); prim::block_sync(); }
                mla64_qk_half<USE_BF16, K_DIM, 18432u, 16u, (K_DIM >> 6u), (OUT_W > 512u)>(q_reg, sm, hg, wl, krow, kcol8, g, t
#if defined(MLA64_KV3)
                    , 18432u
#endif
                );
            }
            if (has_next && a.from_list != 0u) mla_load_ids(a.ids, mla_stage_for(a).ids, win.row, a.picks, sm.from, sm.to, p0 + 32u, win.p_end, tid, sm.tile_ids, &sm.valid_mask);
            prim::block_sync(); mla64_softmax<USE_BF16, true>(sm, vmask, a.scale * LOG2E, tid); prim::block_sync();
            if constexpr (KV_FMT == 0u) if (has_next) fp8_issue(p0 + 32u);
            if constexpr (KV_FMT == 3u) if (has_next) i4_issue(p0 + 32u);
            mla_rescale<NT>(o, sm.corr + (hg << 4u), g);
            u32 d_base = wl * (NT * 8u);
            if ((vmask & 0xFFFFu) != 0u) mla_pv_half<USE_BF16, NT, 576u, 20u, true, 0u>(sm.kv[0], sm.p16[hg], 0u, d_base, krow, kcol8, g, t, o);
            if constexpr (KV_FMT == 1u) if (has_next) { prim::block_sync(); st_bf16(0u, mla_tile_id(a.from_list, sm.tile_ids, tk, p0 + 32u + tk, win.p_end)); }
            if ((vmask >> 16u) != 0u) mla_pv_half<USE_BF16, NT, 576u, 20u, true, 18432u>(sm.kv[1], sm.p16[hg], 8u, d_base, krow, kcol8, g, t, o);
            if (has_next) prim::block_sync();
        }
    }
    TESSERA_PDL_GO();
    if (a.splits > 1u && tid < 64u && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LN2;
    if (a.splits > 1u) prim::block_sync();
    u32 h0 = (blockIdx.y % (a.heads >> 6u)) << 6u;
#if defined(MLA_ROT_OUT)
    static_assert(OUT_W == 512u, "MLA_ROT_OUT requires OUT_W == 512");
    if (a.splits == 1u) { mla64_wht_store_o(a, o, sm.l + (hg << 4u), win.row, h0 + (hg << 4u), wl, g, t); return; }
#endif
    attn_store_partials<NT, OUT_W, OUT_STRIDE>(
        a.part, o, sm.m + (hg << 4u), sm.l + (hg << 4u), win.row, a.heads, h0 + (hg << 4u),
        16u, blockIdx.x, a.splits, wl * (NT * 8u), g, t, tid & 127u);
#endif
}

template <u32 KV_FMT, u32 OUT_W, u32 K_DIM = 576u>
static __device__ __forceinline__ void mla64_dispatch(const mla_args& a, u8* raw_smem) {
#if defined(MLA64_I4_PIPE) && !defined(MLA64_MULTI_ROW)
    if constexpr (KV_FMT == 3u && OUT_W == 512u) {
        mla64_i4_pipe_body<K_DIM>(a, *reinterpret_cast<mla64_i4_smem*>(raw_smem));
        return;
    }
#endif
    mla64_attend_body<KV_FMT, OUT_W, K_DIM>(a, *reinterpret_cast<mla64_smem*>(raw_smem));
}

#define MLA64_ENTRY(NAME, T, FMT, ...) \
    extern "C" __global__ __launch_bounds__(MLA64_THREADS, MLA64_MIN_BLOCKS) void NAME(MLA_PARAMS(T)) { \
        extern __shared__ u8 raw_smem[]; mla64_dispatch<FMT, __VA_ARGS__>(MLA_PACK_ARGS, raw_smem); }
#if defined(MLA_ROT_OUT)
#define MLA64_DEF576(NAME, T, FMT)
#else
#define MLA64_DEF576(NAME, T, FMT) MLA64_ENTRY(NAME, T, FMT, 576u)
#endif
#define MLA64_DEF(NAME, NAME512, T, FMT) \
    MLA64_DEF576(NAME, T, FMT) MLA64_ENTRY(NAME512, T, FMT, 512u)

MLA64_DEF(tessera_mla_attend_64_fp8, tessera_mla_attend_64_512_fp8, u8, 0u)
MLA64_DEF(tessera_mla_attend_64_bf16, tessera_mla_attend_64_512_bf16, u16, 1u)
MLA64_DEF(tessera_mla_attend_64_f32, tessera_mla_attend_64_512_f32, float, 2u)
MLA64_DEF(tessera_mla_attend_64_int4, tessera_mla_attend_64_512_int4, u8, 3u)

#define MLA64_NOPE_DEF(NAME, T, FMT) MLA64_ENTRY(NAME, T, FMT, 512u, 512u)

MLA64_NOPE_DEF(tessera_mla_attend_64_nope_fp8, u8, 0u)
MLA64_NOPE_DEF(tessera_mla_attend_64_nope_bf16, u16, 1u)
MLA64_NOPE_DEF(tessera_mla_attend_64_nope_f32, float, 2u)
MLA64_NOPE_DEF(tessera_mla_attend_64_nope_int4, u8, 3u)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
constexpr u32 MLA64_PTR_BT = 8u;
template <u32 KV_FMT = 0u>
struct alignas(16) mla64_mx8_smem {
    u8 nope[2][32][512], rope[2][32][64];
    float red[4][4][16][32];
    u16 p8[4][16][16]; u32 p_sc[4][16];
    float m[64], l[64], corr[64];
    union {
        struct { u64 row_ptrs[MLA64_PTR_BT * 32u]; u32 valid_masks[MLA64_PTR_BT]; } fp8;
        struct { uint4 q4[KV_FMT == 3u ? 256u : 1u]; u32 valid_masks[2]; u8 q4_sc[KV_FMT == 3u ? 256u : 1u]; } i4;
    };
    u32 tile_ids[32], nope_max[KV_FMT == 3u ? 2u : 1u][KV_FMT == 3u ? 16u : 1u], stop, from, to;
    u8 rope_sc[KV_FMT == 3u ? 2u : 1u][KV_FMT == 3u ? 32u : 1u][2], nope_sc[KV_FMT == 3u ? 2u : 1u][16];
};
static_assert(sizeof(mla64_mx8_smem<0u>) <= 75664u, "mla64_mx8_smem fp8 size mismatch");
static_assert(sizeof(mla64_mx8_smem<3u>) <= 77824u, "mla64_mx8_smem i4 size mismatch");

// Resolves BT * 32 dense FP8 KV row pointers across warps.
template <u32 K_DIM, u32 BT = MLA64_PTR_BT>
static __device__ __forceinline__ void mla64_load_dense_ptrs(
    const mla_args& a, u32 slot, u32 p0, u32 pe, u32 tid, u64* row_ptrs) {
    if (tid >= BT * 32u) return;
    u32 j = p0 + tid; bool valid = j < pe, is_host = false;
    const u8* ptr = valid ? kv_row_ptr(a.kv, a.kv_host, nullptr, a.page_table, slot, j, a.context, a.page_shift, u64(K_DIM), is_host)
                          : static_cast<const u8*>(a.kv);
    row_ptrs[tid] = reinterpret_cast<u64>(ptr) | (valid ? u64(is_host) : 2ull);
}

// Stages 32 FP8 KV rows from pre-resolved pointers.
template <u32 K_DIM, bool DEV_ONLY = false>
static __device__ __forceinline__ void mla64_stage_fp8_ptrs(
    mla64_mx8_smem<0u>& sm, u32 b, u32 ptr_off, u32 r, u32 l16) {
    u64 raw = sm.fp8.row_ptrs[ptr_off + r]; const u8* src = reinterpret_cast<const u8*>(raw & ~3ull); u32 r7 = r & 7u;
    if (!DEV_ONLY && (raw & 1ull) != 0ull) {
#pragma unroll
        for (u32 i = 0u; i < 2u; i++) { u32 ch = l16 + (i << 4u); *reinterpret_cast<uint4*>(&sm.nope[b][r][(ch ^ r7) << 4u]) = *reinterpret_cast<const uint4*>(src + (ch << 4u)); }
        if constexpr (K_DIM > 512u) if (l16 < 4u) *reinterpret_cast<uint4*>(&sm.rope[b][r][l16 << 4u]) = *reinterpret_cast<const uint4*>(src + 512u + (l16 << 4u));
    } else {
        u32 bytes = ((raw & 2ull) == 0ull) ? 16u : 0u;
#pragma unroll
        for (u32 i = 0u; i < 2u; i++) { u32 ch = l16 + (i << 4u); attn_cp_async16(&sm.nope[b][r][(ch ^ r7) << 4u], src + (ch << 4u), bytes); }
        if constexpr (K_DIM > 512u) if (l16 < 4u) attn_cp_async16(&sm.rope[b][r][l16 << 4u], src + 512u + (l16 << 4u), bytes);
    }
    attn_cp_commit();
}

template <u32 KV_FMT, u32 K_DIM, typename FPre, typename FPost, typename FPref>
static __device__ __forceinline__ void mla64_mx8_step(
    mla64_mx8_smem<KV_FMT>& sm, u32 b, u32 vmask, float scale2, const u32 (*qa)[4], u32 q_sa0, u32 q_sa1,
    float o[16][4], FPre pre_sync, FPost post_sync, FPref post_sync2) {
    constexpr u32 Q_STEPS = (K_DIM == 512u) ? 4u : 5u;
    constexpr bool Q4_SM = (KV_FMT == 3u && K_DIM > 512u);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u, hg = warp >> 2u, wl = warp & 3u;
    u32 krow0 = ((lane >> 4u) << 3u) + (lane & 7u), kcol = ((lane >> 3u) & 1u) << 4u;
    float s0[4] = {}, s1[4] = {}, s2[4] = {}, s3[4] = {};
    {
        u32 nsc4 = (KV_FMT == 3u) ? *reinterpret_cast<const u32*>(&sm.nope_sc[b][wl << 2u]) : 0u;
#pragma unroll
        for (u32 s = 0u; s < Q_STEPS; s++) {
            if constexpr (K_DIM > 512u) if (s == 4u && wl >= 2u) continue;
            u32 k0 = (s < 4u) ? ((wl * 4u + s) << 5u) : (512u + (wl << 5u)), kb[4];
            u32 q4_idx = (hg << 6u) | (wl << 5u) | lane;
            u32 sa = (s < 4u) ? q_sa0 : (Q4_SM ? u32(sm.i4.q4_sc[q4_idx]) : q_sa1);
            u16 bid_a = (s < 4u) ? u16(s) : 0u;
            u32 sb0 = 127u, sb1 = 127u, sb2 = 127u, sb3 = 127u;
            if constexpr (KV_FMT == 3u) {
                if (s < 4u) {
                    sb0 = sb1 = sb2 = sb3 = (nsc4 >> (s << 3u)) & 0xFFu;
                } else {
                    u32 rg = (k0 - 512u) >> 5u;
                    sb0 = u32(sm.rope_sc[b][g][rg]); sb1 = u32(sm.rope_sc[b][8u + g][rg]);
                    sb2 = u32(sm.rope_sc[b][16u + g][rg]); sb3 = u32(sm.rope_sc[b][24u + g][rg]);
                }
            }
            u32 qr[4];
            const u32* qv;
            if constexpr (Q4_SM) {
                if (s < 4u) {
                    qv = qa[s];
                } else {
                    uint4 q4 = sm.i4.q4[q4_idx];
                    qr[0] = q4.x; qr[1] = q4.y; qr[2] = q4.z; qr[3] = q4.w;
                    qv = qr;
                }
            } else {
                qv = qa[s];
            }
            const u8* kp0 = (s < 4u) ? mla_nope_at(sm, b, krow0, k0 + kcol) : &sm.rope[b][krow0][k0 - 512u + kcol];
            attn_ldm_x4(kb, kp0); mma::mma_mx8(s0, qv, kb, sa, sb0, bid_a); mma::mma_mx8(s1, qv, kb + 2u, sa, sb1, bid_a);
            const u8* kp1 = (s < 4u) ? mla_nope_at(sm, b, 16u + krow0, k0 + kcol) : &sm.rope[b][16u + krow0][k0 - 512u + kcol];
            attn_ldm_x4(kb, kp1); mma::mma_mx8(s2, qv, kb, sa, sb2, bid_a); mma::mma_mx8(s3, qv, kb + 2u, sa, sb3, bid_a);
        }
    }
    pre_sync();
    u32 red_base = u32(__cvta_generic_to_shared(&sm.red[0][0][0][0]));
    u32 a0 = red_base + (((hg << 2u) + wl) << 11u) + (g << 7u) + (((t << 1u) ^ mla_red_swz(g)) << 2u);
    mla_sts_f2(a0, s0[0], s0[1], s0[2], s0[3]); mla_sts_f2(a0 ^ 32u, s1[0], s1[1], s1[2], s1[3]);
    mla_sts_f2(a0 ^ 64u, s2[0], s2[1], s2[2], s2[3]); mla_sts_f2(a0 ^ 96u, s3[0], s3[1], s3[2], s3[3]);
    prim::block_sync();
    post_sync();
    u32 sh = tid >> 3u, sc_pair = tid & 7u, shg = sh >> 4u, shl = sh & 15u;
    mla_probs pr = mla_softmax_core<true>(sm, red_base, vmask, scale2, tid);
    float pm = (vmask == 0u) ? 0.0f : ((pr.tmax >= pr.nm) ? 1.0f : attn_exp2(pr.tmax - pr.nm)), pinv;
    u32 psc = mma::mx_scale(pm, pinv) * 0x01010101u, pi = ((sc_pair & 3u) << 1u) | ((sc_pair >> 2u) & 1u);
    sm.p8[shg][shl][pi] = mma::f2_e4m3x2(pr.p.x * pinv, pr.p.y * pinv);
    sm.p8[shg][shl][8u | pi] = mma::f2_e4m3x2(pr.p.z * pinv, pr.p.w * pinv);
    if (sc_pair == 0u) sm.p_sc[shg][shl] = psc;
    prim::block_sync();
#if defined(MLA64_MULTI_ROW)
    constexpr bool PIPE = false;
    constexpr bool PREF_AFTER_PV = true;
#else
    constexpr bool PIPE = (KV_FMT == 3u && K_DIM == 512u);
    constexpr bool PREF_AFTER_PV = false;
#endif
    if constexpr (!PREF_AFTER_PV) post_sync2();
    mla_rescale<16u>(o, sm.corr + (hg << 4u), g);
    u32 pa[4] = {*reinterpret_cast<const u32*>(&sm.p8[hg][g][t << 1u]), *reinterpret_cast<const u32*>(&sm.p8[hg][g + 8u][t << 1u]),
                 *reinterpret_cast<const u32*>(&sm.p8[hg][g][8u + (t << 1u)]), *reinterpret_cast<const u32*>(&sm.p8[hg][g + 8u][8u + (t << 1u)])};
    u32 psa = sm.p_sc[hg][g + ((lane & 1u) << 3u)];
    u32 vnsc4 = (KV_FMT == 3u) ? *reinterpret_cast<const u32*>(&sm.nope_sc[b][wl << 2u]) : 0u;
    u32 raw[4], raw_n[4];
    if constexpr (PIPE) attn_ldm_x4_t(raw, mla_nope_at(sm, b, lane, wl << 7u));
#pragma unroll
    for (u32 nt = 0u; nt < 16u; nt += 2u) {
        if constexpr (PIPE) { if (nt + 2u < 16u) attn_ldm_x4_t(raw_n, mla_nope_at(sm, b, lane, (wl << 7u) + (nt + 2u) * 8u)); }
        else attn_ldm_x4_t(raw, mla_nope_at(sm, b, lane, (wl << 7u) + nt * 8u));
        u32 even[2] = {mla_prmt(raw[0], raw[1], 0x6420u), mla_prmt(raw[2], raw[3], 0x6420u)};
        u32 odd[2] = {mla_prmt(raw[0], raw[1], 0x7531u), mla_prmt(raw[2], raw[3], 0x7531u)};
        u32 vsb = (KV_FMT == 3u) ? ((vnsc4 >> ((nt >> 2u) << 3u)) & 0xFFu) : 127u;
        mma::mma_mx8(o[nt], pa, even, psa, vsb); mma::mma_mx8(o[nt + 1u], pa, odd, psa, vsb);
        if constexpr (PIPE) if (nt + 2u < 16u) { raw[0] = raw_n[0]; raw[1] = raw_n[1]; raw[2] = raw_n[2]; raw[3] = raw_n[3]; }
    }
    if constexpr (PREF_AFTER_PV) post_sync2();
}

#if defined(MLA64_MULTI_ROW)
template <u32 KV_FMT, u32 K_DIM, bool DEV_ONLY>
static __device__ __forceinline__ void mla64_mx8_mr_loop(
    const mla_args& a, mla64_mx8_smem<KV_FMT>& sm, float scale2, const u32 (*qa)[4], u32 q_sa0, u32 q_sa1,
    float o[16][4]) {
    constexpr u32 HG_PER_ROW = 4u / MLA64_MULTI_ROW;
    const u8 *kv = static_cast<const u8*>(a.kv), *kv_host = static_cast<const u8*>(a.kv_host);
    while (sm.tile_ids[15] < sm.tile_ids[12]) {
        u32 tid = threadIdx.x, lane = tid & 31u, idx = sm.tile_ids[15], sl = sm.tile_ids[16u + idx], pb = sm.tile_ids[20u + idx], pe = sm.tile_ids[24u + idx], b = 0u, r32 = tid >> 4u, l16 = tid & 15u;
        mla_i4_pref pf;
        if constexpr (KV_FMT == 0u) {
            mla64_load_dense_ptrs<K_DIM, MLA64_PTR_BT>(a, sl, pb, pe, tid, sm.fp8.row_ptrs); prim::block_sync();
            mla64_stage_fp8_ptrs<K_DIM, DEV_ONLY>(sm, 0u, 0u, r32, l16);
        } else if constexpr (K_DIM == 512u) {
            if (pb < pe) {
                if (tid < 16u) { sm.nope_max[0][tid] = 0u; sm.nope_max[1][tid] = 0u; }
                u32 j0 = (pb + r32 < pe) ? (pb + r32) : 0xFFFFFFFFu;
                u32 j1 = (pb + 32u + r32 < pe) ? (pb + 32u + r32) : 0xFFFFFFFFu;
                mla_i4_db_prime_nope(kv, kv_host, nullptr, a.page_table, sl, j0, pb + 32u < pe, j1,
                    a.context, a.page_shift, sm.nope[0], sm.rope[0], sm.rope_sc[0], sm.nope_max[0], sm.nope_sc[0], r32, l16, lane, pf);
            }
        } else {
            if (tid < 16u) sm.nope_max[0][tid] = 0u;
            prim::block_sync();
        }
        for (u32 p0 = pb, ti = 0u; p0 < pe; p0 += 32u, ti++) {
            bool next = p0 + 32u < pe;
            u32 nb = b ^ 1u;
            u32 sh_rg = (tid >> 7u) / HG_PER_ROW, vmask = (sm.tile_ids[sh_rg] == sl) ? mla64_range_mask(sm.tile_ids[4u + sh_rg], sm.tile_ids[8u + sh_rg], p0, pe) : 0u;
            if constexpr (KV_FMT == 0u) {
                u32 next_off = ((ti + 1u) & (MLA64_PTR_BT - 1u)) << 5u;
                if (next) { mla64_stage_fp8_ptrs<K_DIM, DEV_ONLY>(sm, nb, next_off, r32, l16); attn_cp_wait1(); } else attn_cp_wait0();
                prim::block_sync();
                mla64_mx8_step<0u, K_DIM>(sm, b, vmask, scale2, qa, q_sa0, q_sa1, o,
                    [&]() { if (((ti & (MLA64_PTR_BT - 1u)) == MLA64_PTR_BT - 2u) && p0 + 64u < pe) mla64_load_dense_ptrs<K_DIM, MLA64_PTR_BT>(a, sl, p0 + 64u, pe, tid, sm.fp8.row_ptrs); },
                    [&]() {}, [&]() {});
                if (next) prim::block_sync();
            } else if constexpr (K_DIM == 512u) {
                bool has2 = p0 + 64u < pe;
                mla64_mx8_step<3u, 512u>(sm, b, vmask, scale2, qa, q_sa0, q_sa1, o,
                    [&]() { if (next) mla_i4_reduce_max(sm.nope_max[nb], l16, lane, u32(pf.scale & 0x7FFFu)); },
                    [&]() { mla_i4_db_unpack_nope(next, sm.nope[nb], sm.rope[nb], sm.rope_sc[nb], sm.nope_max[b], sm.nope_max[nb], sm.nope_sc[nb], tid, r32, l16, pf); },
                    [&]() {
                        if (has2) {
                            u32 j2 = (p0 + 64u + r32 < pe) ? (p0 + 64u + r32) : 0xFFFFFFFFu;
                            mla_prefetch_i4_row<512u>(kv, kv_host, nullptr, a.page_table, sl, j2, a.context, a.page_shift, l16, pf);
                        }
                    });
            } else {
                u32 j = (p0 + r32 < pe) ? (p0 + r32) : 0xFFFFFFFFu;
                mla_i4_stage_single<K_DIM>(kv, kv_host, nullptr, a.page_table, sl, j, a.context, a.page_shift,
                    sm.nope[b], sm.rope[b], sm.rope_sc[b], sm.nope_max[0], sm.nope_sc[b], tid, r32, l16, lane);
                mla64_mx8_step<3u, K_DIM>(sm, b, vmask, scale2, qa, q_sa0, q_sa1, o, [&]() {}, [&]() {}, [&]() {});
            }
            b = nb;
        }
        prim::block_sync(); if (tid == 0u) sm.tile_ids[15] += 1u; prim::block_sync();
    }
}
#else
template <u32 KV_FMT, u32 K_DIM, bool DEV_ONLY>
static __device__ __forceinline__ void mla64_mx8_sr_loop(
    const mla_args& a, const mla_stage& st, const mla_window& win, mla64_mx8_smem<KV_FMT>& sm, float scale2,
    const u32 (*qa)[4], u32 q_sa0, u32 q_sa1, float o[16][4]) {
    u32 tid = threadIdx.x, lane = tid & 31u, b = 0u, r32 = tid >> 4u, l16 = tid & 15u;
    const u8 *kv = static_cast<const u8*>(a.kv), *kv_host = static_cast<const u8*>(a.kv_host);
    mla_i4_pref pf;
    if constexpr (KV_FMT == 0u) {
        mla_load_fp8_ptrs<K_DIM, MLA64_PTR_BT>(a, st, win.row, win.slot, win.from, win.to, win.p_begin, win.p_end, tid, sm.fp8.row_ptrs, sm.fp8.valid_masks);
        prim::block_sync();
        if (sm.fp8.valid_masks[0] != 0u) mla64_stage_fp8_ptrs<K_DIM, DEV_ONLY>(sm, 0u, 0u, r32, l16);
    } else if constexpr (K_DIM == 512u) {
        if (tid < 16u) { sm.nope_max[0][tid] = 0u; sm.nope_max[1][tid] = 0u; }
        mla_set_mask(a.ids, st.ids, win.row, a.picks, a.from_list, win.from, win.to, win.p_begin, win.p_end, tid, &sm.i4.valid_masks[0]);
        u32 j0 = mla_pick_id(a.ids, st.ids, win.row, a.picks, a.from_list, win.from, win.to, win.p_begin + r32, win.p_end);
        bool has1 = win.p_begin + 32u < win.p_end;
        u32 j1 = has1 ? mla_pick_id(a.ids, st.ids, win.row, a.picks, a.from_list, win.from, win.to, win.p_begin + 32u + r32, win.p_end) : 0xFFFFFFFFu;
        mla_i4_db_prime_nope(kv, kv_host, st.kv, a.page_table, win.slot, j0, has1, j1,
            a.context, a.page_shift, sm.nope[0], sm.rope[0], sm.rope_sc[0], sm.nope_max[0], sm.nope_sc[0], r32, l16, lane, pf);
    } else {
        if (tid < 16u) sm.nope_max[0][tid] = 0u;
        prim::block_sync();
    }
    for (u32 p0 = win.p_begin, ti = 0u; p0 < win.p_end; p0 += 32u, ti++) {
        bool next = p0 + 32u < win.p_end;
        u32 nb = b ^ 1u, vmask;
        if constexpr (KV_FMT == 0u) {
            u32 bi = ti & (MLA64_PTR_BT - 1u); vmask = sm.fp8.valid_masks[bi];
            bool refill = next && (bi == MLA64_PTR_BT - 1u);
            u32 next_bi = (ti + 1u) & (MLA64_PTR_BT - 1u), next_off = next_bi << 5u;
            attn_cp_wait0(); prim::block_sync();
            if (vmask == 0u) {
                if (refill) { mla_load_fp8_ptrs<K_DIM, MLA64_PTR_BT>(a, st, win.row, win.slot, sm.from, sm.to, p0 + 32u, win.p_end, tid, sm.fp8.row_ptrs, sm.fp8.valid_masks); prim::block_sync(); }
                if (next && sm.fp8.valid_masks[next_bi] != 0u) mla64_stage_fp8_ptrs<K_DIM, DEV_ONLY>(sm, nb, next_off, r32, l16);
                b = nb; continue;
            }
            mla64_mx8_step<0u, K_DIM>(sm, b, vmask, scale2, qa, q_sa0, q_sa1, o,
                [&]() { if (refill) mla_load_fp8_ptrs<K_DIM, MLA64_PTR_BT>(a, st, win.row, win.slot, sm.from, sm.to, p0 + 32u, win.p_end, tid, sm.fp8.row_ptrs, sm.fp8.valid_masks); },
                [&]() { if (next && sm.fp8.valid_masks[next_bi] != 0u) mla64_stage_fp8_ptrs<K_DIM, DEV_ONLY>(sm, nb, next_off, r32, l16); },
                [&]() {});
        } else if constexpr (K_DIM == 512u) {
            bool has2 = p0 + 64u < win.p_end;
            vmask = sm.i4.valid_masks[b];
            auto pre_s1 = [&]() {
                if (next) {
                    mla_set_mask(a.ids, st.ids, win.row, a.picks, a.from_list, sm.from, sm.to, p0 + 32u, win.p_end, tid, &sm.i4.valid_masks[nb]);
                    mla_i4_reduce_max(sm.nope_max[nb], l16, lane, u32(pf.scale & 0x7FFFu));
                }
            };
            auto post_s1 = [&]() { mla_i4_db_unpack_nope(next, sm.nope[nb], sm.rope[nb], sm.rope_sc[nb], sm.nope_max[b], sm.nope_max[nb], sm.nope_sc[nb], tid, r32, l16, pf); };
            auto post_s2 = [&]() {
                if (has2) {
                    u32 j2 = mla_pick_id(a.ids, st.ids, win.row, a.picks, a.from_list, sm.from, sm.to, p0 + 64u + r32, win.p_end);
                    mla_prefetch_i4_row<512u>(kv, kv_host, st.kv, a.page_table, win.slot, j2, a.context, a.page_shift, l16, pf);
                }
            };
            if (vmask == 0u) { pre_s1(); prim::block_sync(); post_s1(); prim::block_sync(); post_s2(); b = nb; continue; }
            mla64_mx8_step<3u, 512u>(sm, b, vmask, scale2, qa, q_sa0, q_sa1, o, pre_s1, post_s1, post_s2);
        } else {
            mla_set_mask(a.ids, st.ids, win.row, a.picks, a.from_list, sm.from, sm.to, p0, win.p_end, tid, &sm.i4.valid_masks[0]);
            u32 j = mla_pick_id(a.ids, st.ids, win.row, a.picks, a.from_list, sm.from, sm.to, p0 + r32, win.p_end);
            mla_i4_stage_single<K_DIM>(kv, kv_host, st.kv, a.page_table, win.slot, j, a.context, a.page_shift,
                sm.nope[b], sm.rope[b], sm.rope_sc[b], sm.nope_max[0], sm.nope_sc[b], tid, r32, l16, lane);
            vmask = sm.i4.valid_masks[0];
            if (vmask == 0u) { if (next) prim::block_sync(); b = nb; continue; }
            mla64_mx8_step<3u, K_DIM>(sm, b, vmask, scale2, qa, q_sa0, q_sa1, o, [&]() {}, [&]() {}, [&]() {});
        }
        b = nb;
    }
}
#endif

// SM120 MXFP8 64-head MLA over FP8 or INT4 KV cache.
template <u32 KV_FMT = 0u, u32 K_DIM = 576u>
static __device__ __forceinline__ void mla64_mx8_body(const mla_args& a, mla64_mx8_smem<KV_FMT>& sm) {
    constexpr u32 Q_STEPS = (K_DIM == 512u) ? 4u : 5u;
    constexpr bool Q4_SM = (KV_FMT == 3u && K_DIM > 512u);
    constexpr u32 QA_N = Q4_SM ? 4u : Q_STEPS;
    constexpr float LOG2E = 1.4426950408889634074f, LN2 = 0.69314718055994530942f;
    float o[16][4];
#if defined(MLA64_MULTI_ROW)
    constexpr u32 RG = MLA64_MULTI_ROW, HG_PER_ROW = 4u / RG;
    u32 r_groups = (a.rows + RG - 1u) / RG, qa[QA_N][4], q_sa0, q_sa1 = 0x7Fu;
    if (blockIdx.y >= r_groups || blockIdx.x >= a.splits) return;
    TESSERA_PDL_WAIT();
    {
        u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, hg = warp >> 2u, wl = warp & 3u;
        u32 r_base = (r_groups - 1u - blockIdx.y) * RG, qt[Q_STEPS][4], qs[Q_STEPS];
        mla64_mr_init_meta(a, r_base, tid, sm);
        if (r_base + (hg / HG_PER_ROW) < a.rows) {
#if defined(MLA_ROT_Q)
            mla_mx8_load_q_rot<K_DIM>(a, r_base + (hg / HG_PER_ROW), (hg % HG_PER_ROW) << 4u, wl, lane >> 2u, lane & 3u, lane, qt, qs);
#else
            mla_mx8_load_q<K_DIM, true>(a, r_base + (hg / HG_PER_ROW), (hg % HG_PER_ROW) << 4u, wl, lane >> 2u, lane & 3u, lane, qt, qs);
#endif
        } else {
#pragma unroll
            for (u32 s = 0u; s < Q_STEPS; s++) { qt[s][0] = qt[s][1] = qt[s][2] = qt[s][3] = 0u; qs[s] = 0x7F7F7F7Fu; }
        }
#pragma unroll
        for (u32 s = 0u; s < QA_N; s++) { qa[s][0] = qt[s][0]; qa[s][1] = qt[s][1]; qa[s][2] = qt[s][2]; qa[s][3] = qt[s][3]; }
        q_sa0 = (qs[0] & 0xFFu) | ((qs[1] & 0xFFu) << 8u) | ((qs[2] & 0xFFu) << 16u) | ((qs[3] & 0xFFu) << 24u);
        if constexpr (Q4_SM) {
            if (wl < 2u) {
                u32 q4_idx = (hg << 6u) | (wl << 5u) | lane;
                sm.i4.q4[q4_idx] = make_uint4(qt[4][0], qt[4][1], qt[4][2], qt[4][3]);
                sm.i4.q4_sc[q4_idx] = u8(qs[4] & 0xFFu);
            }
        } else if constexpr (Q_STEPS == 5u) {
            q_sa1 = qs[4] & 0xFFu;
        }
    }
#pragma unroll
    for (u32 nt = 0u; nt < 16u; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    prim::block_sync();
    if constexpr (KV_FMT == 0u) {
        if (a.kv_host == nullptr) mla64_mx8_mr_loop<KV_FMT, K_DIM, true>(a, sm, a.scale * LOG2E, qa, q_sa0, q_sa1, o);
        else mla64_mx8_mr_loop<KV_FMT, K_DIM, false>(a, sm, a.scale * LOG2E, qa, q_sa0, q_sa1, o);
    } else {
        mla64_mx8_mr_loop<KV_FMT, K_DIM, false>(a, sm, a.scale * LOG2E, qa, q_sa0, q_sa1, o);
    }
    TESSERA_PDL_GO();
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, hg = warp >> 2u;
    if (a.splits > 1u) { if (tid < 64u && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LN2; prim::block_sync(); }
#if defined(MLA_ROT_OUT)
    else { prim::block_sync(); }
#endif
    u32 my_row = sm.tile_ids[28] + (hg / HG_PER_ROW);
    if (my_row < a.rows) {
#if defined(MLA_ROT_OUT)
        if (a.splits == 1u) { mla64_mx8_wht_store_o(a, o, reinterpret_cast<float*>(&sm.nope[0][0][0]), sm.l + (hg << 4u), my_row, (hg % HG_PER_ROW) << 4u, warp & 3u, lane >> 2u, lane & 3u, tid); return; }
#endif
        mla_mx8_store_o<16u>(a, o, sm.l + (hg << 4u), sm.m + (hg << 4u), my_row, (hg % HG_PER_ROW) << 4u, blockIdx.x, (warp & 3u) << 7u, lane >> 2u, lane & 3u, tid & 127u, 16u);
    }
#else
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u, hg = warp >> 2u, wl = warp & 3u;
    u32 split = blockIdx.x, hgroups = (a.heads + 63u) >> 6u, qa[QA_N][4], q_sa0, q_sa1 = 0x7Fu;
    if (blockIdx.y / hgroups >= a.rows || split >= a.splits) return;
    TESSERA_PDL_WAIT();
    mla_window win = mla_window_for<5u, 6u>(a, sm);
    if (win.p_begin >= win.p_end) { TESSERA_PDL_GO(); attn_store_empty<512u, 516u, 512u>(a.part, a.sinks, a.has_sinks, win.row, a.heads, win.h0, min(64u, a.heads - win.h0), split, a.splits, tid); return; }
    mla_stage st = mla_stage_for(a);
    if (tid == 0u) { sm.from = win.from; sm.to = win.to; }
    if (a.has_sinks != 0u && split == 0u && tid < 64u && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LOG2E;
    {
        u32 qt[Q_STEPS][4], q_sa[Q_STEPS];
#if defined(MLA_ROT_Q)
        mla_mx8_load_q_rot<K_DIM>(a, win.row, win.h0 + (hg << 4u), wl, g, t, lane, qt, q_sa);
#else
        mla_mx8_load_q<K_DIM, true>(a, win.row, win.h0 + (hg << 4u), wl, g, t, lane, qt, q_sa);
#endif
#pragma unroll
        for (u32 s = 0u; s < QA_N; s++) { qa[s][0] = qt[s][0]; qa[s][1] = qt[s][1]; qa[s][2] = qt[s][2]; qa[s][3] = qt[s][3]; }
        q_sa0 = (q_sa[0] & 0xFFu) | ((q_sa[1] & 0xFFu) << 8u) | ((q_sa[2] & 0xFFu) << 16u) | ((q_sa[3] & 0xFFu) << 24u);
        if constexpr (Q4_SM) {
            if (wl < 2u) {
                u32 q4_idx = (hg << 6u) | (wl << 5u) | lane;
                sm.i4.q4[q4_idx] = make_uint4(qt[4][0], qt[4][1], qt[4][2], qt[4][3]);
                sm.i4.q4_sc[q4_idx] = u8(q_sa[4] & 0xFFu);
            }
        } else if constexpr (Q_STEPS == 5u) {
            q_sa1 = q_sa[4] & 0xFFu;
        }
    }
#pragma unroll
    for (u32 nt = 0u; nt < 16u; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    if constexpr (KV_FMT == 0u) {
        if (a.kv_host == nullptr) mla64_mx8_sr_loop<KV_FMT, K_DIM, true>(a, st, win, sm, a.scale * LOG2E, qa, q_sa0, q_sa1, o);
        else mla64_mx8_sr_loop<KV_FMT, K_DIM, false>(a, st, win, sm, a.scale * LOG2E, qa, q_sa0, q_sa1, o);
    } else {
        mla64_mx8_sr_loop<KV_FMT, K_DIM, false>(a, st, win, sm, a.scale * LOG2E, qa, q_sa0, q_sa1, o);
    }
    TESSERA_PDL_GO();
    if (a.splits > 1u) { if (tid < 64u && sm.m[tid] > attn_neg_inf()) sm.m[tid] *= LN2; prim::block_sync(); }
#if defined(MLA_ROT_OUT)
    if (a.splits == 1u) { prim::block_sync(); mla64_mx8_wht_store_o(a, o, reinterpret_cast<float*>(&sm.nope[0][0][0]), sm.l + (hg << 4u), win.row, win.h0 + (hg << 4u), wl, g, t, tid); return; }
#endif
    mla_mx8_store_o<16u>(a, o, sm.l + (hg << 4u), sm.m + (hg << 4u), win.row, win.h0 + (hg << 4u), split, wl << 7u, g, t, tid & 127u, 16u);
#endif
}

#define MLA64_FP8_MX8_BODY(KD) mla64_mx8_body<0u, KD>(MLA_PACK_ARGS, *reinterpret_cast<mla64_mx8_smem<0u>*>(raw_smem))
#define MLA64_I4_MX8_BODY(KD) mla64_mx8_body<3u, KD>(MLA_PACK_ARGS, *reinterpret_cast<mla64_mx8_smem<3u>*>(raw_smem))
#else
#define MLA64_FP8_MX8_BODY(KD) mla64_attend_body<0u, 512u, KD>(MLA_PACK_ARGS, *reinterpret_cast<mla64_smem*>(raw_smem))
#define MLA64_I4_MX8_BODY(KD) mla64_attend_body<3u, 512u, KD>(MLA_PACK_ARGS, *reinterpret_cast<mla64_smem*>(raw_smem))
#endif

#define MLA64_FP8_MX8_DEF(NAME, KD) \
    extern "C" __global__ __launch_bounds__(MLA64_THREADS, MLA64_MIN_BLOCKS) void NAME(MLA_PARAMS(u8)) { \
        extern __shared__ u8 raw_smem[]; MLA64_FP8_MX8_BODY(KD); }
#define MLA64_I4_MX8_DEF(NAME, KD) \
    extern "C" __global__ __launch_bounds__(MLA64_THREADS, MLA64_MIN_BLOCKS) void NAME(MLA_PARAMS(u8)) { \
        extern __shared__ u8 raw_smem[]; MLA64_I4_MX8_BODY(KD); }

MLA64_FP8_MX8_DEF(tessera_mla_attend_64_fp8_v512, 576u)
MLA64_FP8_MX8_DEF(tessera_mla_attend_64_nope_fp8_v512, 512u)
MLA64_I4_MX8_DEF(tessera_mla_attend_64_int4_v512, 576u)
MLA64_I4_MX8_DEF(tessera_mla_attend_64_nope_int4_v512, 512u)

#endif
