#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"
#include "qsa_compat.cuh"
#include "qsa_score.cuh"
#include "qsa_topk.cuh"

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#define QSA_TC_DEF 2
#else
#define QSA_TC_DEF 4
#endif
#ifndef QSA_WIDE_ON
#define QSA_WIDE_ON 1
#endif
#ifndef QSA_KEY_THREADS
#define QSA_KEY_THREADS 128
#endif
constexpr u32 QSA_SKIP = 0xFFFFFFFFu;
#ifndef QSA_BATCH_THREADS
#define QSA_BATCH_THREADS 256
#endif
constexpr u32 QSA_MAX_TOPK = 2048u, QSA_KEY_SMEM = 512u;
#ifndef QSA_TC_MIN_BLOCKS
#define QSA_TC_MIN_BLOCKS QSA_TC_DEF
#endif

static __device__ __forceinline__ void qsa_store_bk(void* p, u64 idx, float v, u32 is_bf16) {
    if (is_bf16 != 0u) {
        static_cast<u16*>(p)[idx] = qsa_f32_to_bf16_rn(v);
    } else {
        static_cast<float*>(p)[idx] = v;
    }
}

static __device__ __forceinline__ u32 qsa_f32_order(float v) {
    u32 b = __float_as_uint(v);
    u32 mag = b & 0x7FFFFFFFu;
    bool valid = (mag <= 0x7F800000u) && (b != 0xFF800000u);
    u32 ord = (mag == 0u) ? 0x80000000u : ((b & 0x80000000u) ? ~b : (b ^ 0x80000000u));
    return valid ? ord : 0u;
}

static __device__ __forceinline__ u32 qsa_next_pow2(u32 n) {
    if (n <= 1u) return 1u;
    u32 p = 1u;
    while (p < n) p <<= 1u;
    return p;
}

static __device__ __forceinline__ void qsa_sincos(float ang, float &sn, float &cs) {
    float abs_a = fabsf(ang);
    int k;
    float z;
    if (abs_a < 105615.0f) {
        k = __float2int_rn(ang * __uint_as_float(0x3f22f983u));
        float kf = float(k);
        z = fmaf(kf, __uint_as_float(0xbfc90fdau), ang);
        z = fmaf(kf, __uint_as_float(0xb3a22168u), z);
        z = fmaf(kf, __uint_as_float(0xa7c234c5u), z);
    } else if (abs_a == __uint_as_float(0x7f800000u) || isnan(ang)) {
        k = 0;
        z = ang * 0.0f;
    } else {
        u32 bits = __float_as_uint(ang);
        u32 m = (bits << 8u) | 0x80000000u;
        u32 exp_bits = (bits >> 23u) & 0xffu;
        u32 sh = exp_bits & 31u;
        u32 q = ((exp_bits & 224u) - 128u) >> 5u;
        u32 need = 6u - ((q > 4u) ? 4u : q);
        u32 w0 = 0u, w1 = 0u, w2 = 0u;
        u64 c = 0ull;
        const u32 tab[6] = {
            0x3c439041u, 0xdb629599u, 0xf534ddc0u,
            0xfc2757d1u, 0x4e441529u, 0xa2f9836eu
        };
#pragma unroll
        for (u32 i = 0u; i < 6u; i++) {
            u64 t = u64(tab[i]) * u64(m) + c;
            c = t >> 32;
            if (i <= need) {
                w2 = w1;
                w1 = w0;
                w0 = u32(t);
            }
        }
        if (need == 6u) {
            w2 = w1;
            w1 = w0;
            w0 = u32(c);
        }
        if (sh != 0u) {
            w0 = qsa_fshl(w1, w0, sh);
            w1 = qsa_fshl(w2, w1, sh);
        }
        u32 hi = w0 >> 30u;
        u32 f0 = qsa_fshl(w1, w0, 2u);
        u32 f1 = w1 << 2u;
        int ki = int(hi + (f0 >> 31u));
        k = (int(bits) < 0) ? -ki : ki;
        u32 sgn = f0 ^ bits;
        u32 mask = u32(int(f0) >> 31);
        u64 mag = (u64(f0 ^ mask) << 32) | u64(f1 ^ mask);
        float zr = float(double(static_cast<long long>(mag)) * __longlong_as_double(0x3bf921fb54442d19ll));
        z = (int(sgn) < 0) ? -zr : zr;
    }
    float z2 = z * z;
    bool odd = (k & 1) != 0;
    float pc = fmaf(z2, __uint_as_float(0x37cbac00u), __uint_as_float(0xbab607edu));
    pc = fmaf(pc, z2, __uint_as_float(0x3d2aaabbu));
    pc = fmaf(pc, z2, __uint_as_float(0xbeffffffu));
    float cv = fmaf(pc, fmaf(z2, 1.0f, 0.0f), 1.0f);
    float ps = fmaf(__uint_as_float(0xb94d4153u), z2, __uint_as_float(0x3c0885e4u));
    ps = fmaf(ps, z2, __uint_as_float(0xbe2aaaa8u));
    float sv = fmaf(ps, fmaf(z2, z, 0.0f), z);
    float co = odd ? sv : cv;
    float so = odd ? cv : sv;
    cs = ((k + 1) & 2) ? (0.0f - co) : co;
    sn = (k & 2) ? (0.0f - so) : so;
}

// Rotation step of pair j and the axis it follows.
static __device__ __forceinline__ float qsa_rot_step(
    u32 j, u32 rotary, float theta, u32 has_mrope, u32 interleaved,
    u32 s0, u32 s1, u32 s2, u32& axis) {
    u32 local = j;
    u32 denom = rotary;
    axis = 0u;
    if (has_mrope != 0u) {
        if (interleaved != 0u) {
            u32 rem = j % 3u;
            if (rem == 1u && j < s1 * 3u) axis = 1u;
            else if (rem == 2u && j < s2 * 3u) axis = 2u;
        } else if (j < s0) {
            denom = s0 << 1u;
        } else if (j < s0 + s1) {
            axis = 1u;
            local = j - s0;
            denom = s1 << 1u;
        } else {
            axis = 2u;
            local = j - s0 - s1;
            denom = s2 << 1u;
        }
    }
    return powf(theta, -float(local << 1u) / float(denom));
}

// Sums squares in element order, 32 loads at a time.
static __device__ __forceinline__ float qsa_sum_squares(const float* src, u32 dim, bool vec) {
    float sq = 0.0f;
    u32 d = 0u;
#pragma unroll 1
    for (; vec && d + 32u <= dim; d += 32u) {
        float4 v[8];
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) v[i] = reinterpret_cast<const float4*>(src + d)[i];
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) {
            sq = fmaf(v[i].x, v[i].x, sq);
            sq = fmaf(v[i].y, v[i].y, sq);
            sq = fmaf(v[i].z, v[i].z, sq);
            sq = fmaf(v[i].w, v[i].w, sq);
        }
    }
#pragma unroll 1
    for (; d < dim; d++) sq = fmaf(src[d], src[d], sq);
    return sq;
}

static __device__ __forceinline__ void qsa_rms_scale(
    const float* src, u32 dim, bool vec, float eps, float max_abs, float& out_scale, float& out_inv) {
    if (isfinite(max_abs) && (max_abs > 1e10f || (max_abs > 0.0f && max_abs < 1e-10f))) {
        float sc = fmaxf(max_abs, sqrtf(eps));
        if (sc > 0.0f) {
            float sq = 0.0f;
#pragma unroll 1
            for (u32 d = 0u; d < dim; d++) {
                float u = src[d] / sc;
                sq = fmaf(u, u, sq);
            }
            float eps_s = (eps / sc) / sc;
            out_scale = sc;
            out_inv = rsqrtf(sq / float(dim) + eps_s);
            return;
        }
    }
    out_scale = 1.0f;
    out_inv = rsqrtf(qsa_sum_squares(src, dim, vec) / float(dim) + eps);
}

struct qsa_pool_acc {
    float h0, h1, l0, l1;
    __device__ __forceinline__ qsa_pool_acc() : h0(0.0f), h1(0.0f), l0(0.0f), l1(0.0f) {}
    __device__ __forceinline__ void add(float v) {
        if (v > -1.0f && v < 1.0f) {
            float x = __fmul_rn(v, __uint_as_float(0x5f800000u));
            float t = __fadd_rn(l0, x);
            float bb = __fsub_rn(t, l0);
            float e = __fadd_rn(__fsub_rn(l0, __fsub_rn(t, bb)), __fsub_rn(x, bb));
            l1 = __fadd_rn(l1, e);
            l0 = t;
        } else {
            float x = __fmul_rn(v, __uint_as_float(0x1f800000u));
            float t = __fadd_rn(h0, x);
            if ((__float_as_uint(t) & 0x7f800000u) != 0x7f800000u) {
                float bb = __fsub_rn(t, h0);
                float e = __fadd_rn(__fsub_rn(h0, __fsub_rn(t, bb)), __fsub_rn(x, bb));
                h1 = __fadd_rn(h1, e);
            }
            h0 = t;
        }
    }
    __device__ __forceinline__ float finish(u32 r) const {
        float rf = float(r);
        float hi = __fmul_rn(
            __fadd_rn(__fdiv_rn(h0, rf), __fdiv_rn(h1, rf)),
            __uint_as_float(0x5f800000u));
        float lo = __fmul_rn(
            __fadd_rn(__fdiv_rn(l0, rf), __fdiv_rn(l1, rf)),
            __uint_as_float(0x1f800000u));
        return __fadd_rn(hi, lo);
    }
};

struct alignas(16) qsa_key_smem {
    float pool[QSA_KEY_SMEM];
    float scale, inv, most[QSA_KEY_THREADS / 32];
    u32 mrope[3];
};

static __device__ __forceinline__ float qsa_key_f32(u8 v) { return prim::from_e4m3(v); }
static __device__ __forceinline__ float qsa_key_f32(u16 v) { return __int_as_float(u32(v) << 16u); }
static __device__ __forceinline__ float qsa_key_f32(float v) { return v; }

// Where the rows of one key block live.
struct qsa_key_rows {
    const void *dev, *host;
    const u32* page_table;
    u64 row0;
    u32 s, start, dim, compress, ctx_param, page_shift;
    bool host0;
};

// Mean of column d. Loads overlap, sums keep their order.
template <bool INC, typename K>
static __device__ __forceinline__ float qsa_pool_column(const qsa_key_rows& r, u32 d) {
    qsa_pool_acc acc;
#pragma unroll 1
    for (u32 o = 0u; o < r.compress; o += 4u) {
        u64 at[4];
        bool far[4];
        K v[4];
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            at[j] = r.row0 + u64(o + j);
            far[j] = r.host0;
            if (!INC && o + j < r.compress)
                at[j] = kv_row_tier(r.page_table, r.s, r.start + o + j, r.ctx_param, r.page_shift, far[j]);
        }
#pragma unroll
        for (u32 j = 0u; j < 4u; j++)
            v[j] = (o + j < r.compress) ? static_cast<const K*>(far[j] ? r.host : r.dev)[at[j] * u64(r.dim) + u64(d)] : K(0);
#pragma unroll
        for (u32 j = 0u; j < 4u; j++)
            if (o + j < r.compress) acc.add(qsa_key_f32(v[j]));
    }
    return acc.finish(r.compress);
}

template <bool INC>
static __device__ __forceinline__ void qsa_pool_and_finish(
    const void* k_ptr, const void* k_host, const void* kn_ptr, float* out_f, void* bk_ptr,
    void* bk_host, u64 dst_base, const u32* page_table, const u32* mrope, const u32* mrope_host,
    float theta, float eps, u32 s, u32 start, u32 dim, u32 compress, u32 rotary, u32 ctx_param,
    u32 page_shift, u32 k_fmt, u32 kn_bf16, u32 bk_bf16, u32 has_mrope, u32 interleaved,
    u32 axes, u32 s0, u32 s1, u32 s2, u32 mrope_stride) {
    u32 tid = threadIdx.x, pairs = rotary >> 1u;
    __shared__ qsa_key_smem sm;
    bool use_smem = INC || (dim <= QSA_KEY_SMEM);
    bool reads_mrope = has_mrope != 0u && pairs > 0u && tid < 3u && tid < axes;
    qsa_key_rows rows{k_ptr, k_host, page_table, 0ull, s, start, dim, compress, ctx_param, page_shift, false};
    if (INC || (reads_mrope && mrope_stride == 0u))
        rows.row0 = kv_row_tier(page_table, s, start, ctx_param, page_shift, rows.host0);
    void* bk_dst = nullptr;
    if constexpr (INC) {
        bk_dst = rows.host0 ? bk_host : bk_ptr;
        dst_base = rows.row0 * u64(dim / compress);
    }
    // These loads and the first rotation overlap the key loads.
    float kn0 = (tid < dim) ? qsa_load_f(kn_ptr, tid, kn_bf16) : 0.0f;
    u32 mr = 0u;
    if (reads_mrope) {
        bool far = mrope_stride == 0u && rows.host0;
        u64 mr_row = (mrope_stride == 0u) ? rows.row0 : (u64(s) * u64(mrope_stride) + u64(start));
        mr = (far ? mrope_host : mrope)[mr_row * u64(axes) + u64(tid)];
    }
    float most = 0.0f;
    for (u32 d = tid; d < dim; d += QSA_KEY_THREADS) {
        float m = (k_fmt == 0u) ? qsa_pool_column<INC, u8>(rows, d)
            : (k_fmt == 1u) ? qsa_pool_column<INC, u16>(rows, d) : qsa_pool_column<INC, float>(rows, d);
        most = fmaxf(most, fabsf(m));
        if (use_smem) sm.pool[d] = m;
        else out_f[dst_base + d] = m;
    }
    if (reads_mrope) sm.mrope[tid] = mr;
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) most = fmaxf(most, qsa_shfl_xor(most, off));
    if ((tid & 31u) == 0u) sm.most[tid >> 5u] = most;
    prim::block_sync();
    if (tid == 0u) {
#pragma unroll
        for (u32 w = 1u; w < QSA_KEY_THREADS / 32u; w++) most = fmaxf(most, sm.most[w]);
        qsa_rms_scale(use_smem ? sm.pool : (out_f + dst_base), dim, use_smem, eps, most, sm.scale, sm.inv);
    }
    u32 axis0 = 0u;
    float step0 = (tid < pairs) ? qsa_rot_step(tid, rotary, theta, has_mrope, interleaved, s0, s1, s2, axis0) : 0.0f;
    prim::block_sync();
    float sc = sm.scale, inv = sm.inv;
    for (u32 d = tid; d < dim; d += QSA_KEY_THREADS) {
        float raw = use_smem ? sm.pool[d] : out_f[dst_base + d];
        float kn = (d == tid) ? kn0 : qsa_load_f(kn_ptr, d, kn_bf16);
        float v = ((sc == 1.0f) ? raw : (raw / sc)) * inv * (1.0f + kn);
        if (use_smem) sm.pool[d] = v;
        else out_f[dst_base + d] = v;
    }
    prim::block_sync();
    TESSERA_PDL_GO();
    for (u32 j = tid; j < pairs; j += QSA_KEY_THREADS) {
        u32 axis = axis0;
        float step = (j == tid) ? step0 : qsa_rot_step(j, rotary, theta, has_mrope, interleaved, s0, s1, s2, axis);
        float sn, cs;
        qsa_sincos(float((has_mrope != 0u) ? sm.mrope[axis] : start) * step, sn, cs);
        float a = use_smem ? sm.pool[j] : out_f[dst_base + j];
        float c = use_smem ? sm.pool[j + pairs] : out_f[dst_base + j + pairs];
        float r0 = a * cs - c * sn, r1 = fmaf(c, cs, __fmul_rn(a, sn));
        if constexpr (INC) {
            qsa_store_bk(bk_dst, dst_base + u64(j), r0, bk_bf16);
            qsa_store_bk(bk_dst, dst_base + u64(j + pairs), r1, bk_bf16);
        } else {
            out_f[dst_base + j] = r0;
            out_f[dst_base + j + pairs] = r1;
        }
    }
    if (use_smem) {
        for (u32 d = rotary + tid; d < dim; d += QSA_KEY_THREADS) {
            if constexpr (INC) qsa_store_bk(bk_dst, dst_base + u64(d), sm.pool[d], bk_bf16);
            else out_f[dst_base + d] = sm.pool[d];
        }
    }
}

#if defined(TESSERA_HIP) && defined(QSA_KEY_MIN_BLOCKS)
#define QSA_KEY_BOUNDS __launch_bounds__(QSA_KEY_THREADS) __attribute__((amdgpu_waves_per_eu(QSA_KEY_MIN_BLOCKS, 16)))
#elif defined(QSA_KEY_MIN_BLOCKS)
#define QSA_KEY_BOUNDS __launch_bounds__(QSA_KEY_THREADS, QSA_KEY_MIN_BLOCKS)
#else
#define QSA_KEY_BOUNDS __launch_bounds__(QSA_KEY_THREADS)
#endif

extern "C" __global__ QSA_KEY_BOUNDS void tessera_qsa_keys(
    const void* k_ptr, const void* kn_ptr, float* out, const u32* page_table,
    const void* k_host, float theta, float eps, u32 seqs, u32 max_blocks,
    u32 live_keys, u32 dim, u32 compress, u32 rotary, u32 ctx_param, u32 page_shift,
    u32 k_fmt, u32 kn_bf16, const u32* mrope, const u32* mrope_host, u32 has_mrope,
    u32 interleaved, u32 axes, u32 s0, u32 s1, u32 s2, u32 mrope_stride) {
    u32 b = blockIdx.x, s = blockIdx.y;
    TESSERA_PDL_WAIT();
    if (s >= seqs || b >= max_blocks) return;
    u64 dst = (u64(s) * u64(max_blocks) + u64(b)) * u64(dim);
    if (b >= live_keys / compress) {
        TESSERA_PDL_GO();
        for (u32 d = threadIdx.x; d < dim; d += QSA_KEY_THREADS) out[dst + d] = 0.0f;
        return;
    }
    qsa_pool_and_finish<false>(
        k_ptr, k_host, kn_ptr, out, nullptr, nullptr, dst, page_table, mrope, mrope_host,
        theta, eps, s, b * compress, dim, compress, rotary, ctx_param, page_shift, k_fmt,
        kn_bf16, 0u, has_mrope, interleaved, axes, s0, s1, s2, mrope_stride);
}

extern "C" __global__ QSA_KEY_BOUNDS void tessera_qsa_keys_inc(
    const void* k_ptr, const void* kn_ptr, const u32* slots, const u32* positions,
    void* bk_ptr, const u32* page_table, const void* k_host, void* bk_host,
    float theta, float eps, u32 seqs, u32 max_blocks, u32 live_rows,
    u32 dim, u32 compress, u32 rotary, u32 ctx_param, u32 page_shift,
    u32 k_fmt, u32 kn_bf16, u32 bk_bf16, const u32* mrope, const u32* mrope_host,
    u32 has_mrope, u32 interleaved, u32 axes, u32 s0, u32 s1, u32 s2, u32 mrope_stride,
    u32* out, u32 picks) {
    u32 g = blockIdx.x;
    TESSERA_PDL_WAIT();
    if (g >= live_rows) return;
    u32 pos = positions[g], s = slots[g];
    if (picks > 0u) {
        u32* dst = out + u64(g) * u64(picks);
        for (u32 i = threadIdx.x; i < picks; i += QSA_KEY_THREADS) dst[i] = (i <= pos) ? i : QSA_SKIP;
    }
    u32 b = pos / compress;
    if (b >= max_blocks || s >= seqs) return;
    u32 b_lo = b * compress;
    if (g + 1u < live_rows && qsa_same_block(slots, positions, g + 1u, s, b_lo, compress)) return;
    if (g + 2u < live_rows) {
        int dup = 0;
        for (u32 j = g + 2u + threadIdx.x; j < live_rows; j += QSA_KEY_THREADS)
            if (qsa_same_block(slots, positions, j, s, b_lo, compress)) { dup = 1; break; }
        if (__syncthreads_or(dup) != 0) return;
    }
    qsa_pool_and_finish<true>(
        k_ptr, k_host, kn_ptr, nullptr, bk_ptr, bk_host, 0ull, page_table, mrope, mrope_host,
        theta, eps, s, b * compress, dim, compress, rotary, ctx_param, page_shift, k_fmt,
        kn_bf16, bk_bf16, has_mrope, interleaved, axes, s0, s1, s2, mrope_stride);
}
struct alignas(16) qsa_score_smem {
    float q[32][4][17];
    float k[64][17];
    const void* k_ptr[64];
    u32 slot[32], comp[32], max_comp, same_slot, rem_mask, cur_slot;
};

struct alignas(16) qsa_topk_smem {
    u32 buf[2u * QSA_MAX_TOPK];
    u32 hist[256];
    u32 scan[8];
    u32 prefix, rem, total_fin, cand_cnt;
    u32 peak[8];
};
static_assert(sizeof(qsa_topk_smem) == 17488u, "qsa_topk_smem");

union alignas(16) qsa_batch_smem {
    qsa_score_smem sc;
    qsa_topk_smem tk;
};

union alignas(16) qsa_batch_tc_smem {
#if QSA_WIDE_ON
    qsa_wide_smem wd;
#else
    qsa_score_tc_smem sc;
#endif
    qsa_topk_smem tk;
};

static __device__ __forceinline__ void qsa_score_body(
    const void* q, const void* bk, const u32* slots, const u32* positions,
    float* scores, const u32* page_table, const void* bk_host, u32 m0, u32 nm,
    u32 live_rows, u32 seqs, u32 queries, u32 max_blocks, u32 heads, u32 dim,
    u32 compress, u32 block_topk, u32 ragged, u32 q_bf16, u32 bk_bf16,
    u32 cached, u32 ctx_param, u32 page_shift, qsa_batch_smem& shared) {
    qsa_score_smem& sm = shared.sc;
    if (threadIdx.x == 0u) sm.max_comp = 0u;
    prim::block_sync();
    u32 r0, b0, nr;
    if (!qsa_tile_begin<32u>(slots, positions, m0, nm, live_rows, seqs, queries, max_blocks, compress, block_topk, ragged, sm, r0, b0, nr)) return;
    u32 tid = threadIdx.x;
    if (nr == 1u && u64(heads) * u64(dim) <= 2176ull) {
        u32 mc = sm.comp[0];
        if (tid < 64u) {
            u32 b = b0 + tid;
            sm.k_ptr[tid] = (b < mc)
                ? qsa_bk_row_ptr(bk, bk_host, page_table, sm.slot[0], b, max_blocks, dim, compress, bk_bf16, cached, ctx_param, page_shift)
                : nullptr;
        }
        qsa_score_m1(q, &sm.q[0][0][0], sm.k_ptr, scores, m0, r0, b0, mc, max_blocks, heads, dim, q_bf16, bk_bf16);
        return;
    }
    u32 ty = tid >> 3u;
    u32 tx = tid & 7u;
    while (qsa_next_slot(sm.slot, sm.comp, nr, sm.max_comp, sm.same_slot, sm.rem_mask, sm.cur_slot, nullptr)) {
        u32 cur_slot = sm.cur_slot;
        if (tid < 64u) {
            u32 b = b0 + tid;
            sm.k_ptr[tid] = (b < sm.max_comp)
                ? qsa_bk_row_ptr(bk, bk_host, page_table, cur_slot, b, max_blocks, dim, compress, bk_bf16, cached, ctx_param, page_shift)
                : nullptr;
        }
        prim::block_sync();
        bool active = (ty < nr) && (sm.slot[ty] == cur_slot) && (sm.comp[ty] > block_topk) && (b0 < sm.comp[ty]);
        float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (u32 h0 = 0u; h0 < heads; h0 += 4u) {
            float acc[4][8];
#pragma unroll
            for (u32 hi = 0u; hi < 4u; hi++) {
#pragma unroll
                for (u32 bi = 0u; bi < 8u; bi++) acc[hi][bi] = 0.0f;
            }
            for (u32 d0 = 0u; d0 < dim; d0 += 16u) {
#pragma unroll 1
                for (u32 p = 0u; p < 8u; p++) {
                    u32 idx = p * 256u + tid;
                    u32 ri = idx >> 6u;
                    u32 hi = (idx >> 4u) & 3u;
                    u32 di = idx & 15u;
                    float v = 0.0f;
                    if (ri < nr && (h0 + hi) < heads && (d0 + di) < dim) {
                        u64 qoff = (u64(m0 + r0 + ri) * u64(heads) + u64(h0 + hi)) * u64(dim) + u64(d0 + di);
                        v = qsa_load_f(q, qoff, q_bf16);
                    }
                    sm.q[ri][hi][di] = v;
                }
#pragma unroll 1
                for (u32 p = 0u; p < 4u; p++) {
                    u32 idx = p * 256u + tid;
                    u32 kb = idx >> 4u;
                    u32 kd = idx & 15u;
                    float v = 0.0f;
                    if ((b0 + kb) < sm.max_comp && (d0 + kd) < dim) {
                        v = qsa_load_f(sm.k_ptr[kb], u64(d0 + kd), bk_bf16);
                    }
                    sm.k[kb][kd] = v;
                }
                prim::block_sync();
                if (active) {
#pragma unroll 1
                    for (u32 kk = 0u; kk < 16u; kk++) {
                        float q0 = sm.q[ty][0][kk];
                        float q1 = sm.q[ty][1][kk];
                        float q2 = sm.q[ty][2][kk];
                        float q3 = sm.q[ty][3][kk];
#pragma unroll
                        for (u32 bi = 0u; bi < 8u; bi++) {
                            float kv = sm.k[bi * 8u + tx][kk];
                            acc[0][bi] = fmaf(q0, kv, acc[0][bi]);
                            acc[1][bi] = fmaf(q1, kv, acc[1][bi]);
                            acc[2][bi] = fmaf(q2, kv, acc[2][bi]);
                            acc[3][bi] = fmaf(q3, kv, acc[3][bi]);
                        }
                    }
                }
                prim::block_sync();
            }
            if (active) {
#pragma unroll
                for (u32 bi = 0u; bi < 8u; bi++) {
                    float t = tot[bi];
                    if (acc[0][bi] > 0.0f) t += acc[0][bi];
                    if (acc[1][bi] > 0.0f) t += acc[1][bi];
                    if (acc[2][bi] > 0.0f) t += acc[2][bi];
                    if (acc[3][bi] > 0.0f) t += acc[3][bi];
                    tot[bi] = t;
                }
            }
        }
        if (sm.same_slot != 0u || sm.rem_mask == 0u) TESSERA_PDL_GO();
        if (active) {
            float* dst = scores + u64(r0 + ty) * u64(max_blocks);
            u32 mc = sm.comp[ty];
#pragma unroll
            for (u32 bi = 0u; bi < 8u; bi++) {
                u32 b = b0 + bi * 8u + tx;
                if (b < mc) dst[b] = tot[bi];
            }
        }
        if (sm.same_slot != 0u) break;
    }
}

template <int MODE>
static __device__ __forceinline__ u32 qsa_gather_pass(
    const float* sc, u32 complete, u32 thr, u32 limit, u32 cnt,
    u32 tid, u32 warp, u32 lane, qsa_topk_smem& sm) {
#if QSA_FAST_TOPK
    if ((reinterpret_cast<u64>(sc) & 15ull) == 0ull) {
        return qsa_gather_vec4<MODE, QSA_MAX_TOPK>(
            sc, complete, thr, limit, cnt, tid, warp, lane, qsa_f32_order, sm);
    }
#endif
    for (u32 g0 = 0u; g0 < complete && (MODE == 0 || cnt < limit); g0 += 256u) {
        u32 g = g0 + tid;
        u32 k = (g < complete) ? qsa_f32_order(sc[g]) : 0u;
        u32 hit = 0u;
        if (g < complete) {
            if constexpr (MODE == 0) hit = (k > thr) ? 1u : 0u;
            else if constexpr (MODE == 1) hit = (k != 0u && k == thr) ? 1u : 0u;
            else if constexpr (MODE == 2) hit = (k == 0u) ? 1u : 0u;
            else hit = (k != 0u && (k >> 20u) >= thr) ? 1u : 0u;
        }
        u32 bmask = qsa_ballot(hit != 0u);
        if (__syncthreads_or(bmask != 0u) == 0) continue;
        u32 w_off = __popc(bmask & ((1u << lane) - 1u));
        if (lane == 31u) sm.scan[warp] = __popc(bmask);
        prim::block_sync();
        u32 w_base = 0u;
        u32 tile_tot = 0u;
#pragma unroll
        for (u32 w = 0u; w < 8u; w++) {
            if (w < warp) w_base += sm.scan[w];
            tile_tot += sm.scan[w];
        }
        if (hit != 0u) {
            u32 slot_i = cnt + w_base + w_off;
            if (slot_i < limit) {
                sm.buf[slot_i] = (MODE == 2) ? 0u : k;
                sm.buf[QSA_MAX_TOPK + slot_i] = g;
            }
        }
        cnt += tile_tot;
        prim::block_sync();
    }
    return cnt;
}

static __device__ __forceinline__ void qsa_hist12_pick(
    const float* sc, u32 complete, u32 block_topk, u32 tid, u32 warp, u32 lane, qsa_topk_smem& sm) {
#if QSA_FAST_TOPK
    uint4* buf4 = reinterpret_cast<uint4*>(sm.buf);
    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) buf4[tid + i * 256u] = z4;
#else
#pragma unroll
    for (u32 i = 0u; i < 16u; i++) sm.buf[tid + i * 256u] = 0u;
#endif
    prim::block_sync();
    if ((reinterpret_cast<u64>(sc) & 15ull) == 0ull) {
        u32 comp4 = complete >> 2u;
        for (u32 g4 = tid; g4 < comp4; g4 += 256u) {
#if defined(TESSERA_CUDA)
            float x, y, z, w;
            asm("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                : "=f"(x), "=f"(y), "=f"(z), "=f"(w) : "l"(sc + (g4 << 2u)));
#else
            float4 v4 = *reinterpret_cast<const float4*>(sc + (g4 << 2u));
            float x = v4.x, y = v4.y, z = v4.z, w = v4.w;
#endif
            u32 k0 = qsa_f32_order(x), k1 = qsa_f32_order(y);
            u32 k2 = qsa_f32_order(z), k3 = qsa_f32_order(w);
            if (k0 != 0u) atomicAdd(&sm.buf[k0 >> 20u], 1u);
            if (k1 != 0u) atomicAdd(&sm.buf[k1 >> 20u], 1u);
            if (k2 != 0u) atomicAdd(&sm.buf[k2 >> 20u], 1u);
            if (k3 != 0u) atomicAdd(&sm.buf[k3 >> 20u], 1u);
        }
        if (tid < (complete & 3u)) {
            u32 k = qsa_f32_order(sc[(comp4 << 2u) + tid]);
            if (k != 0u) atomicAdd(&sm.buf[k >> 20u], 1u);
        }
    } else {
        for (u32 g = tid; g < complete; g += 256u) {
            u32 k = qsa_f32_order(sc[g]);
            if (k != 0u) atomicAdd(&sm.buf[k >> 20u], 1u);
        }
    }
    prim::block_sync();
    u32 my_sum = 0u;
    u32 b_start = tid << 4u;
#pragma unroll
    for (u32 i = 0u; i < 16u; i++) my_sum += sm.buf[b_start + i];
    u32 wsum = my_sum;
#pragma unroll
    for (u32 off = 1u; off < 32u; off <<= 1u) {
        u32 up = qsa_shfl_down(wsum, off);
        if (lane + off < 32u) wsum += up;
    }
    if (lane == 0u) sm.scan[warp] = wsum;
    prim::block_sync();
    u32 above_warp = 0u;
#pragma unroll
    for (u32 w = 7u; w > warp; w--) above_warp += sm.scan[w];
    u32 grp_hi = above_warp + wsum;
    u32 grp_lo = grp_hi - my_sum;
    if (tid == 0u) {
        sm.total_fin = grp_hi;
        if (grp_hi < block_topk || block_topk == 0u) {
            sm.prefix = 0u;
            sm.rem = block_topk;
            sm.cand_cnt = 0u;
        }
    }
    if (block_topk > 0u && grp_lo < block_topk && block_topk <= grp_hi) {
        u32 rem = block_topk - grp_lo;
        for (int sub = 15; sub >= 0; sub--) {
            u32 b = b_start + u32(sub);
            u32 c = sm.buf[b];
            if (rem <= c) {
                sm.prefix = b << 20u;
                sm.rem = rem;
                sm.cand_cnt = (block_topk - rem) + c;
                break;
            }
            rem -= c;
        }
    }
    prim::block_sync();
}

// Handles any scores: atomic histogram, refined threshold, bitonic sort.
static __device__ __forceinline__ const u32* qsa_topk_general(
    const float* sc, u32 complete, u32 block_topk, u32 tid, u32 warp, u32 lane, qsa_topk_smem& sm) {
    prim::block_sync();
    qsa_hist12_pick(sc, complete, block_topk, tid, warp, lane, sm);
    u32 sort_cnt = block_topk;
    if (block_topk > 0u && sm.total_fin >= block_topk && sm.cand_cnt <= QSA_MAX_TOPK) {
        sort_cnt = sm.cand_cnt;
        qsa_gather_pass<3>(sc, complete, sm.prefix >> 20u, sort_cnt, 0u, tid, warp, lane, sm);
    } else {
        bool has_thr = (block_topk > 0u) && (sm.total_fin >= block_topk);
        if (has_thr) {
            for (u32 pass = 0u; pass < 3u; pass++) {
                u32 shift = (pass == 0u) ? 12u : ((pass == 1u) ? 4u : 0u);
                u32 wmask = (pass < 2u) ? 0xFFu : 0xFu;
                u32 pmask = (pass == 0u) ? 0xFFF00000u : ((pass == 1u) ? 0xFFFFF000u : 0xFFFFFFF0u);
                sm.hist[tid] = 0u;
                prim::block_sync();
                u32 pref = sm.prefix;
                for (u32 g = tid; g < complete; g += 256u) {
                    u32 k = qsa_f32_order(sc[g]);
                    if (k != 0u && (k & pmask) == pref) atomicAdd(&sm.hist[(k >> shift) & wmask], 1u);
                }
                prim::block_sync();
                if (tid == 0u) {
                    u32 rem = sm.rem;
                    for (int b = (pass < 2u) ? 255 : 15; b >= 0; b--) {
                        u32 c = sm.hist[b];
                        if (rem <= c) { sm.prefix = pref | (u32(b) << shift); sm.rem = rem; break; }
                        rem -= c;
                    }
                }
                prim::block_sync();
            }
        }
        u32 thr = has_thr ? sm.prefix : 0u;
        u32 cnt = qsa_gather_pass<0>(sc, complete, thr, block_topk, 0u, tid, warp, lane, sm);
        if (thr != 0u && cnt < block_topk) {
            cnt = qsa_gather_pass<1>(sc, complete, thr, block_topk, cnt, tid, warp, lane, sm);
        }
        if (cnt < block_topk) {
            cnt = qsa_gather_pass<2>(sc, complete, 0u, block_topk, cnt, tid, warp, lane, sm);
        }
    }
    u32* keys = sm.buf;
    u32* idxs = sm.buf + QSA_MAX_TOPK;
    u32 sort_n = qsa_next_pow2(sort_cnt);
    for (u32 i = sort_cnt + tid; i < sort_n; i += 256u) {
        keys[i] = 0u;
        idxs[i] = QSA_SKIP;
    }
    prim::block_sync();
    qsa_bitonic_sort(keys, idxs, sort_n, tid, warp, lane);
    return idxs;
}

static __device__ __forceinline__ void qsa_topk_expand_body(
    const float* scores, const u32* positions, u32* out,
    u32 m0, u32 nm, u32 live_rows, u32 queries, u32 max_blocks, u32 picks,
    u32 block_topk, u32 compress, u32 ragged, qsa_topk_smem& sm) {
    u32 lm = blockIdx.x;
    if (lm >= nm || m0 + lm >= live_rows) return;
    u32 m = m0 + lm;
    u32 tid = threadIdx.x;
    u32 pos = (ragged != 0u) ? positions[m] : (m % queries);
    u32 complete = (pos == 0xFFFFFFFFu) ? max_blocks : ((pos + 1u) / compress);
    if (complete > max_blocks) complete = max_blocks;
    u32* dst = out + u64(m) * u64(picks);
    if (complete <= block_topk) {
        TESSERA_PDL_GO();
        for (u32 i = tid; i < picks; i += 256u) {
            dst[i] = (i <= pos) ? i : QSA_SKIP;
        }
        return;
    }
    const float* sc = scores + u64(lm) * u64(max_blocks);
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    const u32* idxs = nullptr;
#if defined(TESSERA_CUDA) && QSA_FAST_TOPK
    bool fits = block_topk - 1u < QSA_RUN_CAP;
    if (fits && (max_blocks & 3u) == 0u && (reinterpret_cast<u64>(sc) & 15ull) == 0ull)
        idxs = qsa_run_topk(sc, complete, block_topk, tid, warp, lane, sm.buf, sm.hist, sm.scan, sm.peak);
#endif
    if (idxs == nullptr) idxs = qsa_topk_general(sc, complete, block_topk, tid, warp, lane, sm);
    TESSERA_PDL_GO();
    u32 block_tokens = block_topk * compress;
    u32 tail_len = (pos + 1u) % compress;
    if ((compress & (compress - 1u)) == 0u) {
        u32 cshift = u32(__ffs(compress) - 1);
        u32 cmask = compress - 1u;
        for (u32 i = tid; i < picks; i += QSA_BATCH_THREADS) {
            if (i < block_tokens) {
                dst[i] = (idxs[i >> cshift] << cshift) + (i & cmask);
            } else if (i < block_tokens + tail_len) {
                dst[i] = complete * compress + (i - block_tokens);
            } else {
                dst[i] = QSA_SKIP;
            }
        }
    } else {
        for (u32 i = tid; i < picks; i += QSA_BATCH_THREADS) {
            if (i < block_tokens) {
                dst[i] = idxs[i / compress] * compress + (i % compress);
            } else if (i < block_tokens + tail_len) {
                dst[i] = complete * compress + (i - block_tokens);
            } else {
                dst[i] = QSA_SKIP;
            }
        }
    }
}

#define QSA_BATCH_KERNEL(NAME, BOUNDS, SMEM_T, SCORE_FN)                                           \
    extern "C" __global__ BOUNDS void NAME(                                                        \
        const void* q, const void* bk, float* scores_buf, const u32* slots, const u32* positions,  \
        u32* out, const u32* page_table, const void* bk_host, u32 mode, u32 m0, u32 nm,            \
        u32 live_rows, u32 seqs, u32 queries, u32 max_blocks, u32 heads, u32 dim, u32 picks,       \
        u32 block_topk, u32 compress, u32 ragged, u32 q_bf16, u32 bk_bf16, u32 cached,             \
        u32 ctx_param, u32 page_shift, u64 score_off) {                                            \
        TESSERA_PDL_WAIT();                                                                        \
        __shared__ SMEM_T sm;                                                                      \
        if (mode == 0u) {                                                                          \
            SCORE_FN(                                                                              \
                q, bk, slots, positions, scores_buf + score_off, page_table, bk_host, m0, nm,      \
                live_rows, seqs, queries, max_blocks, heads, dim, compress, block_topk, ragged,    \
                q_bf16, bk_bf16, cached, ctx_param, page_shift, sm);                               \
            return;                                                                                \
        }                                                                                          \
        qsa_topk_expand_body(                                                                      \
            scores_buf + score_off, positions, out, m0, nm, live_rows, queries, max_blocks, picks, \
            block_topk, compress, ragged, sm.tk);                                                  \
    }

#if defined(TESSERA_HIP) && defined(QSA_BATCH_MIN_BLOCKS)
#define QSA_BATCH_BOUNDS __launch_bounds__(QSA_BATCH_THREADS) __attribute__((amdgpu_waves_per_eu(QSA_BATCH_MIN_BLOCKS, 16)))
#elif defined(QSA_BATCH_MIN_BLOCKS)
#define QSA_BATCH_BOUNDS __launch_bounds__(QSA_BATCH_THREADS, QSA_BATCH_MIN_BLOCKS)
#else
#define QSA_BATCH_BOUNDS __launch_bounds__(QSA_BATCH_THREADS)
#endif
QSA_BATCH_KERNEL(tessera_qsa_batch_v2, QSA_BATCH_BOUNDS, qsa_batch_smem, qsa_score_body)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#if QSA_WIDE_ON
#define QSA_TC_THREADS QSA_WIDE_THREADS
#define QSA_TC_BLOCKS ((QSA_TC_MIN_BLOCKS > 1) ? (QSA_TC_MIN_BLOCKS / 2) : 1)
#else
#define QSA_TC_THREADS QSA_BATCH_THREADS
#define QSA_TC_BLOCKS QSA_TC_MIN_BLOCKS
#endif

static __device__ __forceinline__ void qsa_score_tc_any(
    const void* q, const void* bk, const u32* slots, const u32* positions,
    float* scores, const u32* page_table, const void* bk_host, u32 m0, u32 nm,
    u32 live_rows, u32 seqs, u32 queries, u32 max_blocks, u32 heads, u32 dim,
    u32 compress, u32 block_topk, u32 ragged, u32 q_bf16, u32 bk_bf16,
    u32 cached, u32 ctx_param, u32 page_shift, qsa_batch_tc_smem& sm) {
#if QSA_WIDE_ON
    (void)heads;
    (void)dim;
    (void)q_bf16;
    (void)bk_bf16;
    qsa_score_wide_body(
        q, bk, slots, positions, scores, page_table, bk_host, m0, nm, live_rows, seqs, queries,
        max_blocks, compress, block_topk, ragged, cached, ctx_param, page_shift, sm.wd);
#else
    if (threadIdx.x == 0u) sm.sc.max_comp = 0u;
    prim::block_sync();
    qsa_score_tc_body(
        q, bk, slots, positions, scores, page_table, bk_host, m0, nm, live_rows, seqs, queries,
        max_blocks, heads, dim, compress, block_topk, ragged, q_bf16, bk_bf16, cached, ctx_param,
        page_shift, sm.sc);
#endif
}

QSA_BATCH_KERNEL(
    tessera_qsa_batch_tc_v2,
    __launch_bounds__(QSA_TC_THREADS, QSA_TC_BLOCKS),
    qsa_batch_tc_smem, qsa_score_tc_any)
#undef QSA_TC_THREADS
#undef QSA_TC_BLOCKS
#endif
#undef QSA_BATCH_KERNEL
#endif
