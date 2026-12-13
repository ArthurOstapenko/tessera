// Dense causal D=256 FlashAttention for QSA ctx <= picks.
#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)

using namespace tessera;

#define QSA_DENSE_THREADS 256
#define QSA_DENSE_MIN_BLOCKS 1
#ifndef QSA_DENSE_MX8
#define QSA_DENSE_MX8 1
#endif

#if defined(X_BF16) && defined(Y_BF16)
#define QSA_DENSE_NAME(BASE) bf16xy_##BASE
#elif defined(X_BF16)
#define QSA_DENSE_NAME(BASE) bf16x_##BASE
#elif defined(Y_BF16)
#define QSA_DENSE_NAME(BASE) bf16y_##BASE
#else
#define QSA_DENSE_NAME(BASE) BASE
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
namespace {

constexpr u32 QD_DIM = 256u, QD_QBLK = 128u, QD_BK = 32u, QD_MX8_BK = 64u;
constexpr u32 QD_THREADS = 256u, QD_WARPS = 8u, QD_KS = QD_DIM >> 4u;
constexpr u32 QD_Q_SK = 12u, QD_Q_RK = QD_KS - QD_Q_SK;
constexpr u32 QD_NT = QD_DIM >> 3u, QD_ROW_V4 = QD_DIM >> 3u;
constexpr float QD_LOG2E = 1.4426950408889634f;

struct qd_args {
    const void *q, *k, *v, *k_host, *v_host;
    const u32 *slots, *positions, *page_table;
    const float* sinks;
    void* out;
    float scale;
    u32 rows, queries, keys, heads, kv_heads, g_pack, window, ragged, sink_mode;
    u32 kept_mode, kept_param, page_shift;
};

struct alignas(16) qd_meta_smem {
    u32 slot[QD_QBLK], pos[QD_QBLK], to[QD_QBLK], lo[QD_QBLK];
    u32 w_min_to[QD_WARPS], w_max_lo[QD_WARPS], w_max_to[QD_WARPS], w_min_lo[QD_WARPS], meta[8u];
};

struct alignas(16) qd_smem {
    u16 kv[QD_BK][QD_DIM];
    alignas(16) u32 q_s[QD_WARPS][QD_Q_SK][32u][4u];
    qd_meta_smem m;
};
static_assert(sizeof(qd_smem) == 67744u, "qd_smem size must match QSA_DENSE_SMEM");

struct alignas(16) qd_mx8_smem {
    u8 k[QD_MX8_BK][QD_DIM], v[QD_MX8_BK][QD_DIM];
    qd_meta_smem m;
};
static_assert(sizeof(qd_mx8_smem) == 34976u, "qd_mx8_smem size must match QSA_DENSE_MX8_SMEM");

TESSERA_FN float qd_neg_inf() { return __int_as_float(0xff800000u); }
TESSERA_FN u32 qd_swiz(u32 row, u32 col) { return col ^ ((row & 7u) << 3u); }

TESSERA_FN float qd_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

TESSERA_FN u32 qd_pack2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return mma::f32x2_to_bf16x2(lo, hi);
#else
    return prim::to_fp16x2(lo, hi);
#endif
}

TESSERA_FN u32 qd_load_q_bf16x2(const void* base, u64 off) {
#if defined(X_BF16)
    u32 raw = *reinterpret_cast<const u32*>(static_cast<const u16*>(base) + off);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return raw;
#else
    return mma::bf16x2_to_f16x2(raw);
#endif
#else
    float2 v = *reinterpret_cast<const float2*>(static_cast<const float*>(base) + off);
    return qd_pack2(v.x, v.y);
#endif
}

TESSERA_FN void qd_store_y2(void* base, u64 off, float a, float b) {
#if defined(Y_BF16)
    *reinterpret_cast<u32*>(static_cast<u16*>(base) + off) = mma::f32x2_to_bf16x2(a, b);
#else
    *reinterpret_cast<float2*>(static_cast<float*>(base) + off) = make_float2(a, b);
#endif
}

template <bool TRANS>
TESSERA_FN void qd_ldmatrix(u32 (&frag)[4], const void* ptr) {
    if constexpr (TRANS) mma::ldmatrix_x4_trans(frag, ptr);
    else mma::ldmatrix_x4(frag, ptr);
}

TESSERA_FN void qd_async_copy16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 dst_addr = static_cast<u32>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem_src) : "memory");
#else
    uint4 v = __ldg(reinterpret_cast<const uint4*>(gmem_src));
    *reinterpret_cast<uint4*>(smem_dst) = make_uint4(
        mma::bf16x2_to_f16x2(v.x), mma::bf16x2_to_f16x2(v.y),
        mma::bf16x2_to_f16x2(v.z), mma::bf16x2_to_f16x2(v.w));
#endif
}

TESSERA_FN void qd_async_fence_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
#endif
}

TESSERA_FN float qd_row4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1u));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2u));
}

TESSERA_FN float qd_row4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1u);
    return v + __shfl_xor_sync(0xffffffffu, v, 2u);
}

TESSERA_FN u32 qd_e4m3x2_to_mma2(u16 pair) {
    u32 h = mma::e4m3x2_to_f16x2(pair);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return mma::f32x2_to_bf16x2(mma::f16_to_f32(h & 0xffffu), mma::f16_to_f32(h >> 16u));
#else
    return h;
#endif
}

TESSERA_FN u64 qd_kept_row(const qd_args& a, u32 slot, u32 pos, u32 pmask, bool& is_host) {
    if (a.kept_mode == 0u) {
        is_host = false;
        return u64(slot) * a.kept_param + pos;
    }
    if (a.kept_mode == 1u) {
        is_host = false;
        return u64(slot) * a.kept_param + (pos % a.kept_param);
    }
    u32 entry = a.page_table[u64(slot) * a.kept_param + (pos >> a.page_shift)];
    is_host = (entry >> 30u) != 0u;
    return (u64(entry & 0x3fffffffu) << a.page_shift) | u64(pos & pmask);
}

template <u32 KV_FMT>
TESSERA_FN uint4 qd_load8_kv(const void* buf, u64 off) {
    if constexpr (KV_FMT == 0u) {
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const u8*>(buf) + off));
        return make_uint4(
            qd_e4m3x2_to_mma2(u16(raw.x)), qd_e4m3x2_to_mma2(u16(raw.x >> 16u)),
            qd_e4m3x2_to_mma2(u16(raw.y)), qd_e4m3x2_to_mma2(u16(raw.y >> 16u)));
    } else if constexpr (KV_FMT == 1u) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(static_cast<const u16*>(buf) + off));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return v;
#else
        return make_uint4(
            mma::bf16x2_to_f16x2(v.x), mma::bf16x2_to_f16x2(v.y),
            mma::bf16x2_to_f16x2(v.z), mma::bf16x2_to_f16x2(v.w));
#endif
    } else if constexpr (KV_FMT == 3u) {
        const u8* bp = static_cast<const u8*>(buf);
        float4 v0 = prim::load_nvfp4x4(bp, off), v1 = prim::load_nvfp4x4(bp, off + 4ull);
        return make_uint4(
            qd_pack2(v0.x, v0.y), qd_pack2(v0.z, v0.w),
            qd_pack2(v1.x, v1.y), qd_pack2(v1.z, v1.w));
    } else {
        const float* fp = static_cast<const float*>(buf) + off;
        float4 v0 = __ldg(reinterpret_cast<const float4*>(fp));
        float4 v1 = __ldg(reinterpret_cast<const float4*>(fp + 4u));
        return make_uint4(
            qd_pack2(v0.x, v0.y), qd_pack2(v0.z, v0.w),
            qd_pack2(v1.x, v1.y), qd_pack2(v1.z, v1.w));
    }
}

TESSERA_FN float qd_sink_inv(
    float m_max, float l_sum, const float* sinks, u32 sink_mode, u32 q_head, u64 list) {
    if (l_sum <= 0.0f) return 0.0f;
    float inv = 1.0f / l_sum;
    if (sink_mode > 0u) {
        float sk = sinks[(sink_mode == 1u) ? u64(q_head) : list];
        if (__float_as_uint(sk) != 0xff800000u && !isnan(sk)) {
            float sk2 = sk * QD_LOG2E, m_all = fmaxf(m_max, sk2);
            float sc_o = qd_exp2(m_max - m_all), denom = fmaf(l_sum, sc_o, qd_exp2(sk2 - m_all));
            inv = (denom > 0.0f) ? (sc_o / denom) : 0.0f;
        }
    }
    return inv;
}

template <u32 KV_FMT>
TESSERA_FN void qd_stage_one_tile(
    const qd_args& a, u16 dst[QD_BK][QD_DIM], const void* dev, const void* host,
    u32 slot, u32 kvh, u32 k0, u32 k_end, u32 tid) {
    u32 col8 = tid & (QD_ROW_V4 - 1u), r_off = tid >> 5u;
    u32 pmask = (a.kept_mode == 2u) ? ((1u << a.page_shift) - 1u) : 0u;
    bool used_async = false;
#pragma unroll
    for (u32 it = 0u; it < 4u; it++) {
        u32 r = (it << 3u) + r_off, pos = k0 + r, scol = qd_swiz(r, col8 << 3u);
        if (pos < k_end) {
            bool is_host = false;
            u64 row_id = qd_kept_row(a, slot, pos, pmask, is_host);
            u64 base = (row_id * a.kv_heads + kvh) * QD_DIM + (col8 << 3u);
            if constexpr (KV_FMT == 1u) {
                if (!is_host) {
                    qd_async_copy16(&dst[r][scol], static_cast<const u16*>(dev) + base);
                    used_async = true;
                } else {
                    *reinterpret_cast<uint4*>(&dst[r][scol]) = qd_load8_kv<KV_FMT>(host, base);
                }
            } else {
                *reinterpret_cast<uint4*>(&dst[r][scol]) =
                    qd_load8_kv<KV_FMT>(is_host ? host : dev, base);
            }
        } else {
            *reinterpret_cast<uint4*>(&dst[r][scol]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if constexpr (KV_FMT == 1u) {
        if (used_async) qd_async_fence_wait();
    }
}

TESSERA_FN bool qd_init_cta(
    const qd_args& a, qd_meta_smem& m, u32 tid,
    u32& g_ratio, u32& g_groups, u32& t_blk, u32& tok0, u32& kvh) {
    g_ratio = a.heads / a.kv_heads;
    g_groups = g_ratio / a.g_pack;
    t_blk = QD_QBLK / a.g_pack;
    tok0 = ((gridDim.y - 1u) - blockIdx.y) * t_blk;
    if (tok0 >= a.rows) return false;
    kvh = blockIdx.x / g_groups;
    if (tid == 0u) {
        m.meta[0] = g_ratio; m.meta[1] = g_groups; m.meta[2] = t_blk;
        m.meta[3] = tok0; m.meta[4] = kvh;
    }
    if (tid < t_blk) {
        u32 rt = tok0 + tid;
        m.slot[tid] = (rt < a.rows) ? ((a.ragged != 0u) ? a.slots[rt] : (rt / a.queries)) : 0xffffffffu;
        m.pos[tid] = (rt < a.rows) ? ((a.ragged != 0u) ? a.positions[rt] : (rt % a.queries)) : 0u;
    }
    return true;
}

TESSERA_FN void qd_q_rows(
    const qd_args& a, u32 kvh, u32 g_ratio, u32 g_groups, u32 t_blk, u32 tok0,
    u32 warp, u32 g, bool& valid0, bool& valid1, u64& qoff0, u64& qoff1) {
    u32 h0 = kvh * g_ratio + (blockIdx.x - kvh * g_groups) * a.g_pack;
    u32 qr0 = (warp << 4u) + g, qr1 = qr0 + 8u;
    u32 ltok0 = qr0 / a.g_pack, lh0 = qr0 - ltok0 * a.g_pack;
    u32 ltok1 = qr1 / a.g_pack, lh1 = qr1 - ltok1 * a.g_pack;
    u32 q_tok0 = tok0 + ltok0, q_tok1 = tok0 + ltok1;
    valid0 = (ltok0 < t_blk) && (q_tok0 < a.rows);
    valid1 = (ltok1 < t_blk) && (q_tok1 < a.rows);
    qoff0 = (u64(q_tok0) * a.heads + (h0 + lh0)) * QD_DIM;
    qoff1 = (u64(q_tok1) * a.heads + (h0 + lh1)) * QD_DIM;
}

TESSERA_FN bool qd_setup_slot(
    const qd_args& a, qd_meta_smem& m, u32 pass, u32 tid, u32 warp, u32 lane, u32 g, u32& k_start) {
    u32 tok0_p = m.meta[3];
    if (tok0_p + pass >= a.rows) return false;
    u32 slot = m.slot[pass];
    for (u32 j = 0u; j < pass; j++) {
        if (m.slot[j] == slot) return false;
    }
    if (tid < QD_QBLK) {
        u32 lt = tid / a.g_pack;
        bool act = (lt < m.meta[2]) && (tok0_p + lt < a.rows) && (m.slot[lt] == slot);
        u32 p_end = act ? (m.pos[lt] + 1u) : 0u;
        m.to[tid] = act ? min(p_end, a.keys) : 0u;
        m.lo[tid] = (act && a.window > 0u && p_end > a.window) ? (p_end - a.window) : 0u;
    }
    prim::block_sync();
    u32 k_end = 0u, first_k = a.keys;
    for (u32 i = 0u; i < QD_QBLK; i++) {
        u32 t_i = m.to[i];
        k_end = max(k_end, t_i);
        if (t_i > 0u) first_k = min(first_k, m.lo[i]);
    }
    if (a.window == 0u || first_k >= k_end) first_k = 0u;
    k_start = first_k & ~31u;
    if (tid == 0u) {
        m.meta[5] = slot; m.meta[6] = k_end; m.meta[7] = pass;
    }
    u32 qr0 = (warp << 4u) + g;
    u32 t0 = m.to[qr0], t1 = m.to[qr0 + 8u], l0_r = m.lo[qr0], l1_r = m.lo[qr0 + 8u];
    u32 w_min_to = min(t0, t1), w_max_lo = max(l0_r, l1_r), empty_lo = k_end + QD_BK;
    u32 w_max_to = max((t0 > l0_r) ? t0 : 0u, (t1 > l1_r) ? t1 : 0u);
    u32 w_min_lo = min((t0 > l0_r) ? l0_r : empty_lo, (t1 > l1_r) ? l1_r : empty_lo);
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        w_min_to = min(w_min_to, __shfl_xor_sync(0xffffffffu, w_min_to, off));
        w_max_lo = max(w_max_lo, __shfl_xor_sync(0xffffffffu, w_max_lo, off));
        w_max_to = max(w_max_to, __shfl_xor_sync(0xffffffffu, w_max_to, off));
        w_min_lo = min(w_min_lo, __shfl_xor_sync(0xffffffffu, w_min_lo, off));
    }
    if (lane == 0u) {
        m.w_min_to[warp] = w_min_to; m.w_max_lo[warp] = w_max_lo;
        m.w_max_to[warp] = w_max_to; m.w_min_lo[warp] = w_min_lo;
    }
    prim::block_sync();
    return true;
}

template <u32 KT_N>
TESSERA_FN void qd_softmax_rescale(
    const qd_meta_smem& m, float s[KT_N][4], float acc[QD_NT][4], u32 k0, float scale,
    u32 warp, u32 g, u32 t, float& m0, float& m1, float& l0, float& l1) {
    constexpr u32 BK = KT_N << 3u;
    const float neg_inf = qd_neg_inf(), sc_l2 = scale * QD_LOG2E;
    bool all_in = (k0 >= m.w_max_lo[warp]) && (k0 + BK <= m.w_min_to[warp]);
    float rmax0 = neg_inf, rmax1 = neg_inf;
    u32 qr0 = (warp << 4u) + g, to0 = 0u, to1 = 0u, lo0 = 0u, lo1 = 0u;
    if (!all_in) {
        to0 = m.to[qr0]; to1 = m.to[qr0 + 8u]; lo0 = m.lo[qr0]; lo1 = m.lo[qr0 + 8u];
    }
#pragma unroll
    for (u32 kt = 0u; kt < KT_N; kt++) {
        s[kt][0] *= sc_l2; s[kt][1] *= sc_l2; s[kt][2] *= sc_l2; s[kt][3] *= sc_l2;
        if (!all_in) {
            u32 kc0 = k0 + (kt << 3u) + (t << 1u), kc1 = kc0 + 1u;
            if (kc0 < lo0 || kc0 >= to0) s[kt][0] = neg_inf;
            if (kc1 < lo0 || kc1 >= to0) s[kt][1] = neg_inf;
            if (kc0 < lo1 || kc0 >= to1) s[kt][2] = neg_inf;
            if (kc1 < lo1 || kc1 >= to1) s[kt][3] = neg_inf;
        }
        rmax0 = fmaxf(rmax0, fmaxf(s[kt][0], s[kt][1]));
        rmax1 = fmaxf(rmax1, fmaxf(s[kt][2], s[kt][3]));
    }
    float m_new0 = fmaxf(m0, qd_row4_max(rmax0)), m_new1 = fmaxf(m1, qd_row4_max(rmax1));
    float alpha0 = (m0 == neg_inf) ? 0.0f : qd_exp2(m0 - m_new0);
    float alpha1 = (m1 == neg_inf) ? 0.0f : qd_exp2(m1 - m_new1);
#pragma unroll
    for (u32 nt = 0u; nt < QD_NT; nt++) {
        acc[nt][0] *= alpha0; acc[nt][1] *= alpha0;
        acc[nt][2] *= alpha1; acc[nt][3] *= alpha1;
    }
    float psum0 = 0.0f, psum1 = 0.0f;
#pragma unroll
    for (u32 kt = 0u; kt < KT_N; kt++) {
        float e0 = (s[kt][0] == neg_inf) ? 0.0f : qd_exp2(s[kt][0] - m_new0);
        float e1 = (s[kt][1] == neg_inf) ? 0.0f : qd_exp2(s[kt][1] - m_new0);
        float e2 = (s[kt][2] == neg_inf) ? 0.0f : qd_exp2(s[kt][2] - m_new1);
        float e3 = (s[kt][3] == neg_inf) ? 0.0f : qd_exp2(s[kt][3] - m_new1);
        s[kt][0] = e0; s[kt][1] = e1; s[kt][2] = e2; s[kt][3] = e3;
        psum0 += e0 + e1; psum1 += e2 + e3;
    }
    l0 = l0 * alpha0 + qd_row4_sum(psum0);
    l1 = l1 * alpha1 + qd_row4_sum(psum1);
    m0 = m_new0; m1 = m_new1;
}

template <bool INTERLEAVED>
TESSERA_FN void qd_store_epilogue(
    const qd_args& a, const qd_meta_smem& m, const float acc[QD_NT][4],
    u32 warp, u32 g, u32 t, float m0, float m1, float l0, float l1) {
    u32 m_ratio = m.meta[0], m_groups = m.meta[1], m_tblk = m.meta[2];
    u32 m_tok0 = m.meta[3], m_kvh = m.meta[4], m_slot = m.meta[5];
    u32 h0 = m_kvh * m_ratio + (blockIdx.x - m_kvh * m_groups) * a.g_pack;
    u32 qr0 = (warp << 4u) + g, qr1 = qr0 + 8u;
    u32 ltok0 = qr0 / a.g_pack, lh0 = qr0 - ltok0 * a.g_pack;
    u32 ltok1 = qr1 / a.g_pack, lh1 = qr1 - ltok1 * a.g_pack;
    u32 q_tok0 = m_tok0 + ltok0, q_tok1 = m_tok0 + ltok1;
    auto write_row = [&](u32 q_tok, u32 lh, float mv, float lv, u32 lo_i, u32 hi_i) {
        u32 q_head = h0 + lh;
        u64 list = u64(q_tok) * a.heads + q_head, ob = list * QD_DIM;
        float inv = qd_sink_inv(mv, lv, a.sinks, a.sink_mode, q_head, list);
        if constexpr (INTERLEAVED) {
#pragma unroll
            for (u32 nt = 0u; nt < QD_NT; nt += 2u) {
                u32 c = (nt << 3u) + (t << 2u);
                qd_store_y2(a.out, ob + c, acc[nt][lo_i] * inv, acc[nt + 1u][lo_i] * inv);
                qd_store_y2(a.out, ob + c + 2u, acc[nt][hi_i] * inv, acc[nt + 1u][hi_i] * inv);
            }
        } else {
#pragma unroll
            for (u32 nt = 0u; nt < QD_NT; nt++) {
                u32 c = (nt << 3u) + (t << 1u);
                qd_store_y2(a.out, ob + c, acc[nt][lo_i] * inv, acc[nt][hi_i] * inv);
            }
        }
    };
    if (ltok0 < m_tblk && q_tok0 < a.rows && m.slot[ltok0] == m_slot) {
        write_row(q_tok0, lh0, m0, l0, 0u, 1u);
    }
    if (ltok1 < m_tblk && q_tok1 < a.rows && m.slot[ltok1] == m_slot) {
        write_row(q_tok1, lh1, m1, l1, 2u, 3u);
    }
}

template <typename Smem, bool INTERLEAVED, typename LoadQ, typename RunPass>
TESSERA_FN void qd_run_cta(const qd_args& a, LoadQ load_q, RunPass run_pass) {
    extern __shared__ u8 sm_raw[];
    Smem& sm = *reinterpret_cast<Smem*>(sm_raw);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 g_ratio, g_groups, t_blk, tok0, kvh;
    if (!qd_init_cta(a, sm.m, tid, g_ratio, g_groups, t_blk, tok0, kvh)) return;
    bool valid0, valid1;
    u64 qoff0, qoff1;
    qd_q_rows(a, kvh, g_ratio, g_groups, t_blk, tok0, warp, g, valid0, valid1, qoff0, qoff1);
    load_q(sm, valid0, valid1, qoff0, qoff1, warp, lane, t);
    prim::block_sync();
    for (u32 pass = 0u; pass < sm.m.meta[2]; pass++) {
        u32 k_start = 0u;
        if (!qd_setup_slot(a, sm.m, pass, tid, warp, lane, g, k_start)) {
            if (sm.m.meta[3] + pass >= a.rows) break;
            continue;
        }
        float acc[QD_NT][4] = {};
        float m0 = qd_neg_inf(), m1 = qd_neg_inf(), l0 = 0.0f, l1 = 0.0f;
        run_pass(sm, k_start, tid, warp, lane, g, t, acc, m0, m1, l0, l1);
        qd_store_epilogue<INTERLEAVED>(a, sm.m, acc, warp, g, t, m0, m1, l0, l1);
        pass = sm.m.meta[7];
        prim::block_sync();
    }
}

template <u32 KV_FMT>
TESSERA_FN void qsa_dense_body(const qd_args& a) {
    u32 qf[QD_Q_RK][4];
    qd_run_cta<qd_smem, false>(
        a,
        [&](qd_smem& sm, bool valid0, bool valid1, u64 qoff0, u64 qoff1, u32 warp, u32 lane, u32 t) {
#pragma unroll
            for (u32 ks = 0u; ks < QD_KS; ks++) {
                u32 dc = (ks << 4u) + (t << 1u);
                u32 r0 = valid0 ? qd_load_q_bf16x2(a.q, qoff0 + dc) : 0u;
                u32 r1 = valid1 ? qd_load_q_bf16x2(a.q, qoff1 + dc) : 0u;
                u32 r2 = valid0 ? qd_load_q_bf16x2(a.q, qoff0 + dc + 8u) : 0u;
                u32 r3 = valid1 ? qd_load_q_bf16x2(a.q, qoff1 + dc + 8u) : 0u;
                if (ks < QD_Q_RK) {
                    qf[ks][0] = r0; qf[ks][1] = r1; qf[ks][2] = r2; qf[ks][3] = r3;
                } else {
                    *reinterpret_cast<uint4*>(sm.q_s[warp][ks - QD_Q_RK][lane]) = make_uint4(r0, r1, r2, r3);
                }
            }
        },
        [&](qd_smem& sm, u32 k_start, u32 tid, u32 warp, u32 lane, u32 g, u32 t,
            float (&acc)[QD_NT][4], float& m0, float& m1, float& l0, float& l1) {
            for (u32 k0 = k_start; k0 < sm.m.meta[6]; k0 += QD_BK) {
                qd_stage_one_tile<KV_FMT>(a, sm.kv, a.k, a.k_host, sm.m.meta[5], sm.m.meta[4], k0, sm.m.meta[6], tid);
                prim::block_sync();
                u32 pa[2][4];
                const volatile u32 *w_max_to_v = sm.m.w_max_to, *w_min_lo_v = sm.m.w_min_lo;
                bool warp_on = (k0 < w_max_to_v[warp]) && (k0 + QD_BK > w_min_lo_v[warp]);
                if (warp_on) {
                    float s[4][4] = {};
#pragma unroll
                    for (u32 ks = 0u; ks < QD_KS; ks++) {
                        u32 qa_sm[4];
                        if (ks >= QD_Q_RK) {
                            uint4 qv = *reinterpret_cast<const uint4*>(sm.q_s[warp][ks - QD_Q_RK][lane]);
                            qa_sm[0] = qv.x; qa_sm[1] = qv.y; qa_sm[2] = qv.z; qa_sm[3] = qv.w;
                        }
                        const u32* qa = (ks < QD_Q_RK) ? qf[ks] : qa_sm;
#pragma unroll
                        for (u32 nt = 0u; nt < 4u; nt += 2u) {
                            u32 kr = (nt + (lane >> 4u)) * 8u + (lane & 7u), kb[4];
                            qd_ldmatrix<false>(kb, &sm.kv[kr][qd_swiz(kr, (ks << 4u) + (lane & 8u))]);
                            mma::mma_staged_m16n8k16(s[nt], qa, kb);
                            mma::mma_staged_m16n8k16(s[nt + 1u], qa, kb + 2u);
                        }
                    }
                    qd_softmax_rescale<4u>(sm.m, s, acc, k0, a.scale, warp, g, t, m0, m1, l0, l1);
#pragma unroll
                    for (u32 ks = 0u; ks < 2u; ks++) {
                        u32 k0t = ks << 1u;
                        pa[ks][0] = qd_pack2(s[k0t][0], s[k0t][1]);
                        pa[ks][1] = qd_pack2(s[k0t][2], s[k0t][3]);
                        pa[ks][2] = qd_pack2(s[k0t + 1u][0], s[k0t + 1u][1]);
                        pa[ks][3] = qd_pack2(s[k0t + 1u][2], s[k0t + 1u][3]);
                    }
                }
                prim::block_sync();
                qd_stage_one_tile<KV_FMT>(a, sm.kv, a.v, a.v_host, sm.m.meta[5], sm.m.meta[4], k0, sm.m.meta[6], tid);
                prim::block_sync();
                if (warp_on) {
#pragma unroll
                    for (u32 ks = 0u; ks < 2u; ks++) {
                        u32 vr = (ks << 4u) + (lane & 15u);
#pragma unroll
                        for (u32 nt = 0u; nt < QD_NT; nt += 2u) {
                            u32 vc = (nt << 3u) + ((lane >> 4u) << 3u), vb[4];
                            qd_ldmatrix<true>(vb, &sm.kv[vr][qd_swiz(vr, vc)]);
                            mma::mma_staged_m16n8k16(acc[nt], pa[ks], vb);
                            mma::mma_staged_m16n8k16(acc[nt + 1u], pa[ks], vb + 2u);
                        }
                    }
                }
                prim::block_sync();
            }
        });
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

TESSERA_FN float4 qd_load_q4(const void* q, u64 off) {
#if defined(X_BF16)
    uint2 v = *reinterpret_cast<const uint2*>(static_cast<const u16*>(q) + off);
    return make_float4(__uint_as_float(v.x << 16u), __uint_as_float(v.x & 0xffff0000u),
                       __uint_as_float(v.y << 16u), __uint_as_float(v.y & 0xffff0000u));
#else
    return *reinterpret_cast<const float4*>(static_cast<const float*>(q) + off);
#endif
}

TESSERA_FN u32 qd_pack4_fp8(float4 v, float inv) {
    return u32(mma::f2_e4m3x2(v.x * inv, v.y * inv)) |
           (u32(mma::f2_e4m3x2(v.z * inv, v.w * inv)) << 16u);
}

TESSERA_FN u32 qd_mx_scale4(float4 a, float4 b, float& inv) {
    float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    return mma::mx_scale(qd_row4_max(mx), inv);
}

TESSERA_FN u32 qd_prmt(u32 a, u32 b, u32 sel) {
    u32 out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

TESSERA_FN void qd_stage_fp8_tile(
    const qd_args& a, u8 dst[QD_MX8_BK][QD_DIM], const void* dev, const void* host,
    u32 slot, u32 kvh, u32 k0, u32 k_end, u32 tid) {
    u32 col16 = tid & 15u, r_off = tid >> 4u;
    u32 pmask = (a.kept_mode == 2u) ? ((1u << a.page_shift) - 1u) : 0u;
#pragma unroll
    for (u32 it = 0u; it < (QD_MX8_BK >> 4u); it++) {
        u32 r = (it << 4u) + r_off, pos = k0 + r;
        u8* d = &dst[r][(col16 ^ (r & 7u)) << 4u];
        if (pos < k_end) {
            bool is_host = false;
            u64 base = (qd_kept_row(a, slot, pos, pmask, is_host) * a.kv_heads + kvh) * QD_DIM + (col16 << 4u);
            if (!is_host) {
                qd_async_copy16(d, static_cast<const u8*>(dev) + base);
            } else {
                *reinterpret_cast<uint4*>(d) =
                    __ldg(reinterpret_cast<const uint4*>(static_cast<const u8*>(host) + base));
            }
        } else {
            u32 addr = static_cast<u32>(__cvta_generic_to_shared(d));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(addr), "l"(dev) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

TESSERA_FN void qsa_dense_mx8_body(const qd_args& a) {
    u32 qa_reg[8][4], q_sa0 = 0u, q_sa1 = 0u;
    qd_run_cta<qd_mx8_smem, true>(
        a,
        [&](qd_mx8_smem&, bool valid0, bool valid1, u64 qoff0, u64 qoff1, u32, u32 lane, u32 t) {
            float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (u32 ks = 0u; ks < 8u; ks++) {
                u64 dc = u64((ks << 5u) + (t << 2u));
                float4 a0 = valid0 ? qd_load_q4(a.q, qoff0 + dc) : z4;
                float4 b0 = valid0 ? qd_load_q4(a.q, qoff0 + dc + 16ull) : z4;
                float4 a1 = valid1 ? qd_load_q4(a.q, qoff1 + dc) : z4;
                float4 b1 = valid1 ? qd_load_q4(a.q, qoff1 + dc + 16ull) : z4;
                float inv0, inv1;
                u32 sc0 = qd_mx_scale4(a0, b0, inv0), sc1 = qd_mx_scale4(a1, b1, inv1);
                u32 sc = ((lane & 1u) ? sc1 : sc0) & 0xffu;
                if (ks < 4u) q_sa0 |= sc << (ks << 3u);
                else q_sa1 |= sc << ((ks - 4u) << 3u);
                qa_reg[ks][0] = qd_pack4_fp8(a0, inv0); qa_reg[ks][1] = qd_pack4_fp8(a1, inv1);
                qa_reg[ks][2] = qd_pack4_fp8(b0, inv0); qa_reg[ks][3] = qd_pack4_fp8(b1, inv1);
            }
        },
        [&](qd_mx8_smem& sm, u32 k_start, u32 tid, u32 warp, u32 lane, u32 g, u32 t,
            float (&acc)[QD_NT][4], float& m0, float& m1, float& l0, float& l1) {
            u32 krow = ((lane >> 4u) << 3u) + (lane & 7u), kcol_bit = (lane >> 3u) & 1u;
            u32 cur_slot = sm.m.meta[5], cur_kvh = sm.m.meta[4], cur_end = sm.m.meta[6];
            if (k_start < cur_end) {
                qd_stage_fp8_tile(a, sm.k, a.k, a.k_host, cur_slot, cur_kvh, k_start, cur_end, tid);
            }
            for (u32 k0 = k_start; k0 < cur_end; k0 += QD_MX8_BK) {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                prim::block_sync();
                qd_stage_fp8_tile(a, sm.v, a.v, a.v_host, cur_slot, cur_kvh, k0, cur_end, tid);
                const volatile u32 *w_max_to_v = sm.m.w_max_to, *w_min_lo_v = sm.m.w_min_lo;
                bool warp_on = (k0 < w_max_to_v[warp]) && (k0 + QD_MX8_BK > w_min_lo_v[warp]);
                u32 pa[2][4] = {}, p_sa[2] = {0x7f7f7f7fu, 0x7f7f7f7fu};
                if (warp_on) {
                    float s[8][4] = {};
#pragma unroll
                    for (u32 ks = 0u; ks < 8u; ks++) {
                        u32 sa = (ks < 4u) ? q_sa0 : q_sa1;
                        u16 bid_a = u16(ks & 3u);
#pragma unroll
                        for (u32 nt = 0u; nt < 8u; nt += 2u) {
                            u32 kr = (nt << 3u) + krow, kc = ((ks << 1u) + kcol_bit) ^ (kr & 7u), kb[4];
                            qd_ldmatrix<false>(kb, &sm.k[kr][kc << 4u]);
                            mma::mma_mx8(s[nt], qa_reg[ks], kb, sa, 127u, bid_a);
                            mma::mma_mx8(s[nt + 1u], qa_reg[ks], kb + 2u, sa, 127u, bid_a);
                        }
                    }
                    qd_softmax_rescale<8u>(sm.m, s, acc, k0, a.scale, warp, g, t, m0, m1, l0, l1);
                    auto pack_p = [&](float a0, float a1, float b0, float b1, float inv) -> u32 {
                        return u32(mma::f2_e4m3x2(a0 * inv, a1 * inv)) |
                               (u32(mma::f2_e4m3x2(b0 * inv, b1 * inv)) << 16u);
                    };
#pragma unroll
                    for (u32 kh = 0u; kh < 2u; kh++) {
                        u32 b = kh << 2u;
                        float pm0 = fmaxf(fmaxf(fmaxf(s[b][0], s[b][1]), fmaxf(s[b + 1u][0], s[b + 1u][1])),
                                          fmaxf(fmaxf(s[b + 2u][0], s[b + 2u][1]), fmaxf(s[b + 3u][0], s[b + 3u][1])));
                        float pm1 = fmaxf(fmaxf(fmaxf(s[b][2], s[b][3]), fmaxf(s[b + 1u][2], s[b + 1u][3])),
                                          fmaxf(fmaxf(s[b + 2u][2], s[b + 2u][3]), fmaxf(s[b + 3u][2], s[b + 3u][3])));
                        float inv_p0, inv_p1;
                        u32 sc0 = mma::mx_scale(qd_row4_max(pm0), inv_p0);
                        u32 sc1 = mma::mx_scale(qd_row4_max(pm1), inv_p1);
                        p_sa[kh] = ((lane & 1u) ? sc1 : sc0) * 0x01010101u;
                        pa[kh][0] = pack_p(s[b][0], s[b][1], s[b + 1u][0], s[b + 1u][1], inv_p0);
                        pa[kh][1] = pack_p(s[b][2], s[b][3], s[b + 1u][2], s[b + 1u][3], inv_p1);
                        pa[kh][2] = pack_p(s[b + 2u][0], s[b + 2u][1], s[b + 3u][0], s[b + 3u][1], inv_p0);
                        pa[kh][3] = pack_p(s[b + 2u][2], s[b + 2u][3], s[b + 3u][2], s[b + 3u][3], inv_p1);
                    }
                }
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                prim::block_sync();
                if (k0 + QD_MX8_BK < cur_end) {
                    qd_stage_fp8_tile(a, sm.k, a.k, a.k_host, cur_slot, cur_kvh, k0 + QD_MX8_BK, cur_end, tid);
                }
                if (warp_on) {
#pragma unroll
                    for (u32 kh = 0u; kh < 2u; kh++) {
                        u32 vr = (kh << 5u) + lane;
#pragma unroll
                        for (u32 nt = 0u; nt < QD_NT; nt += 2u) {
                            u32 raw[4], vc = (nt >> 1u) ^ (vr & 7u);
                            qd_ldmatrix<true>(raw, &sm.v[vr][vc << 4u]);
                            u32 even[2] = {qd_prmt(raw[0], raw[1], 0x6420u), qd_prmt(raw[2], raw[3], 0x6420u)};
                            u32 odd[2] = {qd_prmt(raw[0], raw[1], 0x7531u), qd_prmt(raw[2], raw[3], 0x7531u)};
                            mma::mma_mx8(acc[nt], pa[kh], even, p_sa[kh], 127u);
                            mma::mma_mx8(acc[nt + 1u], pa[kh], odd, p_sa[kh], 127u);
                        }
                    }
                }
            }
        });
}

#endif

}  // namespace

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && QSA_DENSE_MX8
#define QSA_DENSE_CALL(KV_FMT, A) \
    if constexpr ((KV_FMT) == 0u) qsa_dense_mx8_body(A); else qsa_dense_body<KV_FMT>(A);
#else
#define QSA_DENSE_CALL(KV_FMT, A) qsa_dense_body<KV_FMT>(A);
#endif

#define QSA_DENSE_ENTRY(NAME, KV_FMT)                                                              \
    extern "C" __global__ __launch_bounds__(QSA_DENSE_THREADS, QSA_DENSE_MIN_BLOCKS) void          \
        QSA_DENSE_NAME(NAME)(                                                                      \
        const void* q, const void* k, const void* v, const u32* slots, const u32* positions,       \
        const float* sinks, void* out, const u32* page_table, const void* k_host,                  \
        const void* v_host, float scale, u32 rows, u32 queries, u32 keys, u32 heads, u32 kv_heads, \
        u32 g_pack, u32 window, u32 ragged, u32 sink_mode, u32 kept_mode, u32 kept_param,          \
        u32 page_shift) {                                                                          \
        qd_args a{q, k, v, k_host, v_host, slots, positions, page_table, sinks, out, scale, rows,  \
                  queries, keys, heads, kv_heads, g_pack, window, ragged, sink_mode, kept_mode,    \
                  kept_param, page_shift};                                                         \
        QSA_DENSE_CALL(KV_FMT, a)                                                                  \
    }
#else
#define QSA_DENSE_ENTRY(NAME, KV_FMT)                                                              \
    extern "C" __global__ __launch_bounds__(QSA_DENSE_THREADS, QSA_DENSE_MIN_BLOCKS) void          \
        QSA_DENSE_NAME(NAME)(                                                                      \
        const void*, const void*, const void*, const u32*, const u32*, const float*, void*,        \
        const u32*, const void*, const void*, float, u32, u32, u32, u32, u32, u32, u32, u32, u32,  \
        u32, u32, u32) {}
#endif

QSA_DENSE_ENTRY(tessera_qsa_dense_256_fp8, 0u)
QSA_DENSE_ENTRY(tessera_qsa_dense_256_bf16, 1u)
QSA_DENSE_ENTRY(tessera_qsa_dense_256_f32, 2u)
QSA_DENSE_ENTRY(tessera_qsa_dense_256_nvfp4, 3u)

#endif
