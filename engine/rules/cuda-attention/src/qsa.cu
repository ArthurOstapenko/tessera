#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"
#include "qsa_compat.cuh"

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#define QSA_TC_DEF 2
#else
#define QSA_TC_DEF 4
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

static __device__ __forceinline__ u16 qsa_f32_to_bf16_rn(float v) {
    u32 bits = __float_as_uint(v);
    u32 mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return u16((bits >> 16u) | 0x0040u);
    if (mag == 0x7F800000u) return u16(bits >> 16u);
    u32 lsb = (bits >> 16u) & 1u;
    return u16((bits + (0x7FFFu + lsb)) >> 16u);
}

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

static __device__ __forceinline__ float qsa_rot_angle(
    u32 j, u32 base_pos, u32 rotary, float theta, u32 has_mrope, u32 interleaved,
    u32 s0, u32 s1, u32 s2, const u32 s_mrope[3]) {
    float pos = float(base_pos);
    u32 local = j;
    u32 denom = rotary;
    if (has_mrope != 0u) {
        u32 axis = 0u;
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
        pos = float(s_mrope[axis]);
    }
    return pos * powf(theta, -float(local << 1u) / float(denom));
}

static __device__ __forceinline__ void qsa_rms_scale(
    const float* src, u32 dim, float eps, float& out_scale, float& out_inv) {
    float max_abs = 0.0f;
#pragma unroll 1
    for (u32 d = 0u; d < dim; d++) {
        float a = fabsf(src[d]);
        if (a > max_abs) max_abs = a;
    }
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
    float sq = 0.0f;
#pragma unroll 1
    for (u32 d = 0u; d < dim; d++) {
        float m = src[d];
        sq = fmaf(m, m, sq);
    }
    out_scale = 1.0f;
    out_inv = rsqrtf(sq / float(dim) + eps);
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

struct qsa_key_smem {
    float scale;
    float inv;
    float pool[QSA_KEY_SMEM];
    u32 mrope[3];
};

template <bool INC>
static __device__ __forceinline__ void qsa_pool_and_finish(
    const void* k_ptr, const void* k_host, const void* kn_ptr, float* out_f, void* bk_ptr,
    void* bk_host, u64 dst_base, const u32* page_table, const u32* mrope, const u32* mrope_host,
    float theta, float eps, u32 s, u32 start, u32 dim, u32 compress, u32 rotary, u32 ctx_param,
    u32 page_shift, u32 k_fmt, u32 kn_bf16, u32 bk_bf16, u32 has_mrope, u32 interleaved,
    u32 axes, u32 s0, u32 s1, u32 s2, u32 mrope_stride) {
    u32 tid = threadIdx.x;
    __shared__ qsa_key_smem sm;
    void* bk_dst = nullptr;
    if constexpr (INC) {
        bool is_host = false;
        u64 row0 = kv_row_tier(page_table, s, start, ctx_param, page_shift, is_host);
        const void* k_src = is_host ? k_host : k_ptr;
        bk_dst = is_host ? bk_host : bk_ptr;
        dst_base = row0 * u64(dim / compress);
        for (u32 d = tid; d < dim; d += QSA_KEY_THREADS) {
            qsa_pool_acc acc;
            u64 idx = row0 * u64(dim) + u64(d);
#pragma unroll 1
            for (u32 o = 0u; o < compress; o++) {
                acc.add(qsa_load_k(k_src, idx, k_fmt));
                idx += u64(dim);
            }
            sm.pool[d] = acc.finish(compress);
        }
    } else {
        for (u32 d = tid; d < dim; d += QSA_KEY_THREADS) {
            qsa_pool_acc acc;
#pragma unroll 1
            for (u32 o = 0u; o < compress; o++) {
                bool is_host = false;
                u64 row = kv_row_tier(page_table, s, start + o, ctx_param, page_shift, is_host);
                acc.add(qsa_load_k(is_host ? k_host : k_ptr, row * u64(dim) + d, k_fmt));
            }
            float m = acc.finish(compress);
            if (dim <= QSA_KEY_SMEM) sm.pool[d] = m;
            else out_f[dst_base + d] = m;
        }
    }
    prim::block_sync();
    bool use_smem = INC || (dim <= QSA_KEY_SMEM);
    if (tid == 0u) {
        qsa_rms_scale(use_smem ? sm.pool : (out_f + dst_base), dim, eps, sm.scale, sm.inv);
    }
    prim::block_sync();
    float sc = sm.scale, inv = sm.inv;
    for (u32 d = tid; d < dim; d += QSA_KEY_THREADS) {
        float raw = use_smem ? sm.pool[d] : out_f[dst_base + d];
        float v = ((sc == 1.0f) ? raw : (raw / sc)) * inv * (1.0f + qsa_load_f(kn_ptr, d, kn_bf16));
        if (use_smem) sm.pool[d] = v;
        else out_f[dst_base + d] = v;
    }
    u32 pairs = rotary >> 1u;
    if (has_mrope != 0u && pairs > 0u && tid < 3u && tid < axes) {
        bool mr_host = false;
        u64 mr_row = (mrope_stride == 0u)
            ? kv_row_tier(page_table, s, start, ctx_param, page_shift, mr_host)
            : (u64(s) * u64(mrope_stride) + u64(start));
        sm.mrope[tid] = (mr_host ? mrope_host : mrope)[mr_row * u64(axes) + u64(tid)];
    }
    prim::block_sync();
    for (u32 j = tid; j < pairs; j += QSA_KEY_THREADS) {
        float sn, cs;
        qsa_sincos(qsa_rot_angle(j, start, rotary, theta, has_mrope, interleaved, s0, s1, s2, sm.mrope), sn, cs);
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
    if (s >= seqs || b >= max_blocks) return;
    u64 dst = (u64(s) * u64(max_blocks) + u64(b)) * u64(dim);
    if (b >= live_keys / compress) {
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
    if (g >= live_rows) return;
    u32 pos = positions[g];
    if (picks > 0u) {
        u32* dst = out + u64(g) * u64(picks);
        for (u32 i = threadIdx.x; i < picks; i += QSA_KEY_THREADS) dst[i] = (i <= pos) ? i : QSA_SKIP;
    }
    u32 b = pos / compress, s = slots[g];
    if (b >= max_blocks || s >= seqs) return;
    for (u32 j = g + 1u; j < live_rows; j++) {
        if (slots[j] == s && (positions[j] / compress) == b) return;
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
};
static_assert(sizeof(qsa_topk_smem) == 17456u, "qsa_topk_smem");

struct alignas(16) qsa_score_tc_smem {
    u16 q[64][40], k[64][40];
    float tot[16][64];
    u32 slot[16], comp[16], max_comp, same_slot, rem_mask, cur_slot, cur_max;
};

union alignas(16) qsa_batch_smem {
    qsa_score_smem sc;
    qsa_topk_smem tk;
};

union alignas(16) qsa_batch_tc_smem {
    qsa_score_tc_smem sc;
    qsa_topk_smem tk;
};

template <u32 ROW_TILE>
static __device__ __forceinline__ bool qsa_init_rows(
    const u32* slots, const u32* positions, u32 m0, u32 r0, u32 nr, u32 seqs,
    u32 queries, u32 max_blocks, u32 compress, u32 block_topk, u32 ragged, u32 b0,
    u32* s_slot, u32* s_comp, u32& s_max_comp, u32& s_same_slot, u32& s_rem_mask) {
    u32 tid = threadIdx.x;
    if (tid < 32u) {
        u32 sl = 0u, cp = 0u;
        if (tid < nr) {
            u32 m = m0 + r0 + tid;
            sl = (ragged != 0u) ? slots[m] : (m / queries);
            u32 pos = (ragged != 0u) ? positions[m] : (m % queries);
            if (sl < seqs) {
                cp = (pos == 0xFFFFFFFFu) ? max_blocks : ((pos + 1u) / compress);
                if (cp > max_blocks) cp = max_blocks;
            } else {
                sl = 0u;
                cp = 0u;
            }
        }
        if (tid < ROW_TILE) { s_slot[tid] = sl; s_comp[tid] = cp; }
        u32 sl0 = qsa_shfl(sl, 0u);
        u32 same = (tid < nr) ? ((sl == sl0) ? 1u : 0u) : 1u;
        u32 mc = cp;
        for (u32 off = ROW_TILE >> 1u; off > 0u; off >>= 1u) {
            u32 oc = qsa_shfl_xor(mc, off);
            if (oc > mc) mc = oc;
            same &= qsa_shfl_xor(same, off);
        }
        if (tid == 0u) {
            s_max_comp = mc;
            s_same_slot = same;
            s_rem_mask = (nr == 32u) ? 0xFFFFFFFFu : ((1u << nr) - 1u);
        }
    }
    prim::block_sync();
    return s_max_comp > block_topk && b0 < s_max_comp;
}

template <u32 TILE, typename Smem>
static __device__ __forceinline__ bool qsa_tile_begin(
    const u32* slots, const u32* positions, u32 m0, u32 nm, u32 live_rows,
    u32 seqs, u32 queries, u32 max_blocks, u32 compress, u32 block_topk, u32 ragged,
    Smem& sm, u32& r0, u32& b0, u32& nr) {
    if (m0 >= live_rows) return false;
    u32 eff_nm = min(live_rows - m0, nm);
    r0 = blockIdx.y * TILE;
    b0 = blockIdx.x * 64u;
    if (r0 >= eff_nm || b0 >= max_blocks) return false;
    nr = min(eff_nm - r0, TILE);
    return qsa_init_rows<TILE>(
        slots, positions, m0, r0, nr, seqs, queries, max_blocks, compress,
        block_topk, ragged, b0, sm.slot, sm.comp, sm.max_comp, sm.same_slot,
        sm.rem_mask);
}

static __device__ __forceinline__ bool qsa_next_slot(
    const u32* slot, const u32* comp, u32 nr, u32 max_comp, u32 same_slot,
    u32& rem_mask, u32& cur_slot, u32* cur_max) {
    if (threadIdx.x == 0u) {
        u32 rm = rem_mask;
        if (rm == 0u) {
            cur_slot = 0xFFFFFFFFu;
        } else {
            u32 lead = __ffs(rm) - 1u, cs = slot[lead];
            cur_slot = cs;
            if (same_slot != 0u) {
                rem_mask = 0u;
                if (cur_max != nullptr) *cur_max = max_comp;
            } else {
                u32 cm = 0u;
                for (u32 i = lead; i < nr; i++) {
                    if (slot[i] == cs) { rm &= ~(1u << i); if (comp[i] > cm) cm = comp[i]; }
                }
                rem_mask = rm;
                if (cur_max != nullptr) *cur_max = cm;
            }
        }
    }
    prim::block_sync();
    return cur_slot != 0xFFFFFFFFu;
}

static __device__ __forceinline__ const void* qsa_bk_row_ptr(
    const void* bk, const void* bk_host, const u32* page_table,
    u32 cur_slot, u32 b, u32 max_blocks, u32 dim, u32 compress,
    u32 bk_bf16, u32 cached, u32 ctx_param, u32 page_shift) {
    if (cached != 0u) {
        bool is_host = false;
        u64 r = kv_row_tier(page_table, cur_slot, b * compress, ctx_param, page_shift, is_host);
        const u8* base = static_cast<const u8*>(is_host ? bk_host : bk);
        u64 eb = (bk_bf16 != 0u) ? 2ull : 4ull;
        return base + r * u64(dim / compress) * eb;
    }
    return static_cast<const float*>(bk) + (u64(cur_slot) * u64(max_blocks) + u64(b)) * u64(dim);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700

static __device__ __forceinline__ void qsa_load_bf16_8(
    const void* row_ptr, u32 d0, u32 di, u32 dim, u32 is_bf16, u16* dst) {
    u32 c = d0 + di;
    if (c + 8u <= dim) {
        if (is_bf16 != 0u) {
            const u16* p = static_cast<const u16*>(row_ptr) + c;
            if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) { *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p); return; }
            for (u32 i = 0u; i < 8u; i++) dst[i] = p[i];
            return;
        }
        const float* p = static_cast<const float*>(row_ptr) + c;
        if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
            float4 v0 = *reinterpret_cast<const float4*>(p), v1 = *reinterpret_cast<const float4*>(p + 4u);
            *reinterpret_cast<uint4*>(dst) = make_uint4(
                attn_pack2<true>(v0.x, v0.y), attn_pack2<true>(v0.z, v0.w),
                attn_pack2<true>(v1.x, v1.y), attn_pack2<true>(v1.z, v1.w));
            return;
        }
        for (u32 i = 0u; i < 8u; i++) dst[i] = qsa_f32_to_bf16_rn(p[i]);
        return;
    }
    for (u32 i = 0u; i < 8u; i++) {
        u32 col = c + i;
        dst[i] = (col < dim) ? (is_bf16 ? static_cast<const u16*>(row_ptr)[col]
            : qsa_f32_to_bf16_rn(static_cast<const float*>(row_ptr)[col])) : 0u;
    }
}

static __device__ __forceinline__ void qsa_tc_emit(
    const float a[4], u32 nt, bool h_ok, bool first_h, bool last_h,
    u32 hl, u32 t, u32 wn, u32 b0, u32 rl0, u32 rl1, bool active0, bool active1,
    u32 mc0, u32 mc1, float* dst0, float* dst1, float tot[16][64]) {
    float v[4];
#pragma unroll
    for (u32 k = 0u; k < 4u; k++) v[k] = (h_ok && a[k] > 0.0f) ? a[k] : 0.0f;
#pragma unroll
    for (u32 off = 8u; off >= 4u; off >>= 1u) {
#pragma unroll
        for (u32 k = 0u; k < 4u; k++) v[k] += __shfl_xor_sync(0xFFFFFFFFu, v[k], off);
    }
    if (hl != 0u) return;
    u32 c0 = (wn << 5u) + (nt << 3u) + (t << 1u);
    if (active0) {
        float s0 = first_h ? v[0] : (tot[rl0][c0] + v[0]);
        float s1 = first_h ? v[1] : (tot[rl0][c0 + 1u] + v[1]);
        if (last_h) {
            if (b0 + c0 < mc0) dst0[b0 + c0] = s0;
            if (b0 + c0 + 1u < mc0) dst0[b0 + c0 + 1u] = s1;
        } else { tot[rl0][c0] = s0; tot[rl0][c0 + 1u] = s1; }
    }
    if (active1) {
        float s2 = first_h ? v[2] : (tot[rl1][c0] + v[2]);
        float s3 = first_h ? v[3] : (tot[rl1][c0 + 1u] + v[3]);
        if (last_h) {
            if (b0 + c0 < mc1) dst1[b0 + c0] = s2;
            if (b0 + c0 + 1u < mc1) dst1[b0 + c0 + 1u] = s3;
        } else { tot[rl1][c0] = s2; tot[rl1][c0 + 1u] = s3; }
    }
}

static __device__ __forceinline__ void qsa_score_tc_body(
    const void* q, const void* bk, const u32* slots, const u32* positions,
    float* scores, const u32* page_table, const void* bk_host, u32 m0, u32 nm,
    u32 live_rows, u32 seqs, u32 queries, u32 max_blocks, u32 heads, u32 dim,
    u32 compress, u32 block_topk, u32 ragged, u32 q_bf16, u32 bk_bf16,
    u32 cached, u32 ctx_param, u32 page_shift, qsa_score_tc_smem& sm) {
    u32 r0, b0, nr;
    if (!qsa_tile_begin<16u>(slots, positions, m0, nm, live_rows, seqs, queries, max_blocks, compress, block_topk, ragged, sm, r0, b0, nr)) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = warp >> 1u, wn = warp & 1u, q_idx = tid >> 2u, ld_di = (tid & 3u) << 3u;
    u32 rl0 = (wm << 2u) + (lane >> 4u), rl1 = rl0 + 2u;
    while (qsa_next_slot(sm.slot, sm.comp, nr, sm.max_comp, sm.same_slot, sm.rem_mask, sm.cur_slot, &sm.cur_max)) {
        u32 cur_slot = sm.cur_slot, cur_max = sm.cur_max;
        if (cur_max <= block_topk || b0 >= cur_max) { prim::block_sync(); continue; }
        u32 wn_b0 = b0 + (wn << 5u);
        bool active0 = (rl0 < nr) && (sm.slot[rl0] == cur_slot) && (sm.comp[rl0] > block_topk) && (wn_b0 < sm.comp[rl0]);
        bool active1 = (rl1 < nr) && (sm.slot[rl1] == cur_slot) && (sm.comp[rl1] > block_topk) && (wn_b0 < sm.comp[rl1]);
        bool warp_active = __any_sync(0xFFFFFFFFu, active0 || active1);
        const void* k_row = ((b0 + q_idx) < cur_max)
            ? qsa_bk_row_ptr(bk, bk_host, page_table, cur_slot, b0 + q_idx, max_blocks, dim, compress, bk_bf16, cached, ctx_param, page_shift)
            : nullptr;
#pragma unroll 1
        for (u32 h0 = 0u; h0 < heads; h0 += 4u) {
            float a[4][4] = {{0.0f}};
            const void* q_row = nullptr;
            if ((q_idx >> 2u) < nr && (h0 + (q_idx & 3u)) < heads) {
                u64 qoff = (u64(m0 + r0 + (q_idx >> 2u)) * u64(heads) + u64(h0 + (q_idx & 3u))) * u64(dim);
                q_row = static_cast<const u8*>(q) + qoff * ((q_bf16 != 0u) ? 2ull : 4ull);
            }
#pragma unroll 1
            for (u32 d0 = 0u; d0 < dim; d0 += 32u) {
                if (q_row != nullptr) qsa_load_bf16_8(q_row, d0, ld_di, dim, q_bf16, &sm.q[q_idx][ld_di]);
                else *reinterpret_cast<uint4*>(&sm.q[q_idx][ld_di]) = make_uint4(0u, 0u, 0u, 0u);
                if (k_row != nullptr) qsa_load_bf16_8(k_row, d0, ld_di, dim, bk_bf16, &sm.k[q_idx][ld_di]);
                else *reinterpret_cast<uint4*>(&sm.k[q_idx][ld_di]) = make_uint4(0u, 0u, 0u, 0u);
                prim::block_sync();
                if (warp_active) {
                    u32 q_row_sm = (wm << 4u) + (lane & 15u), q_col_sm = (lane >> 4u) << 3u;
                    u32 k_row_sm = (wn << 5u) + ((lane >> 4u) << 3u) + (lane & 7u), k_col_sm = ((lane >> 3u) & 1u) << 3u;
#pragma unroll
                    for (u32 ks = 0u; ks < 2u; ks++) {
                        u32 k_off = ks << 4u, qa[4], kb[4];
                        attn_ldm_x4(qa, &sm.q[q_row_sm][k_off + q_col_sm]);
                        attn_ldm_x4(kb, &sm.k[k_row_sm][k_off + k_col_sm]);
                        attn_mma<true>(a[0], qa, kb); attn_mma<true>(a[1], qa, kb + 2u);
                        attn_ldm_x4(kb, &sm.k[k_row_sm + 16u][k_off + k_col_sm]);
                        attn_mma<true>(a[2], qa, kb); attn_mma<true>(a[3], qa, kb + 2u);
                    }
                }
                prim::block_sync();
            }
            if (warp_active) {
                u32 hl = (lane >> 2u) & 3u, t = lane & 3u;
                bool h_ok = (h0 + hl) < heads, first_h = (h0 == 0u), last_h = (h0 + 4u >= heads);
                float* dst0 = scores + u64(r0 + rl0) * u64(max_blocks);
                float* dst1 = scores + u64(r0 + rl1) * u64(max_blocks);
                u32 mc0 = active0 ? sm.comp[rl0] : 0u, mc1 = active1 ? sm.comp[rl1] : 0u;
#pragma unroll
                for (u32 nt = 0u; nt < 4u; nt++)
                    qsa_tc_emit(a[nt], nt, h_ok, first_h, last_h, hl, t, wn, b0, rl0, rl1, active0, active1, mc0, mc1, dst0, dst1, sm.tot);
            }
        }
        if (sm.same_slot != 0u) break;
    }
}

#endif

static __device__ __forceinline__ void qsa_score_body(
    const void* q, const void* bk, const u32* slots, const u32* positions,
    float* scores, const u32* page_table, const void* bk_host, u32 m0, u32 nm,
    u32 live_rows, u32 seqs, u32 queries, u32 max_blocks, u32 heads, u32 dim,
    u32 compress, u32 block_topk, u32 ragged, u32 q_bf16, u32 bk_bf16,
    u32 cached, u32 ctx_param, u32 page_shift, qsa_score_smem& sm) {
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

static __device__ __forceinline__ bool qsa_better(u32 k0, u32 i0, u32 k1, u32 i1) {
    return (k0 > k1) || ((k0 == k1) && (i0 < i1));
}

template <int MODE>
static __device__ __forceinline__ u32 qsa_gather_pass(
    const float* sc, u32 complete, u32 thr, u32 limit, u32 cnt,
    u32 tid, u32 warp, u32 lane, qsa_topk_smem& sm) {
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
#pragma unroll
    for (u32 i = 0u; i < 16u; i++) sm.buf[tid + i * 256u] = 0u;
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
        for (u32 i = tid; i < picks; i += 256u) {
            dst[i] = (i <= pos) ? i : QSA_SKIP;
        }
        return;
    }
    const float* sc = scores + u64(lm) * u64(max_blocks);
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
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
    u32 half_n = sort_n >> 1u;
    for (u32 k_stage = 2u; k_stage <= sort_n; k_stage <<= 1u) {
        for (u32 j_step = k_stage >> 1u; j_step > 0u; j_step >>= 1u) {
            for (u32 p = tid; p < half_n; p += 256u) {
                u32 grp = p / j_step;
                u32 rem = p - grp * j_step;
                u32 i = grp * (j_step << 1u) + rem;
                u32 ixj = i + j_step;
                u32 ki = keys[i], ii = idxs[i];
                u32 kj = keys[ixj], ij = idxs[ixj];
                bool asc = (i & k_stage) == 0u;
                bool swap = asc ? qsa_better(kj, ij, ki, ii) : qsa_better(ki, ii, kj, ij);
                if (swap) {
                    keys[i] = kj;
                    idxs[i] = ij;
                    keys[ixj] = ki;
                    idxs[ixj] = ii;
                }
            }
            prim::block_sync();
        }
    }
    u32 block_tokens = block_topk * compress;
    u32 tail_len = (pos + 1u) % compress;
    for (u32 i = tid; i < picks; i += QSA_BATCH_THREADS) {
        if (i < block_tokens) {
            u32 b = idxs[i / compress];
            dst[i] = b * compress + (i % compress);
        } else if (i < block_tokens + tail_len) {
            dst[i] = complete * compress + (i - block_tokens);
        } else {
            dst[i] = QSA_SKIP;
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
        __shared__ SMEM_T sm;                                                                      \
        float* scores = scores_buf + score_off;                                                    \
        if (mode == 0u) {                                                                          \
            if (threadIdx.x == 0u) sm.sc.max_comp = 0u;                                            \
            prim::block_sync();                                                                    \
            SCORE_FN(                                                                              \
                q, bk, slots, positions, scores, page_table, bk_host, m0, nm, live_rows, seqs,     \
                queries, max_blocks, heads, dim, compress, block_topk, ragged, q_bf16, bk_bf16,    \
                cached, ctx_param, page_shift, sm.sc);                                             \
        } else {                                                                                   \
            if (threadIdx.x == 0u) sm.tk.prefix = 0u;                                              \
            prim::block_sync();                                                                    \
            qsa_topk_expand_body(                                                                  \
                scores, positions, out, m0, nm, live_rows, queries, max_blocks, picks, block_topk, \
                compress, ragged, sm.tk);                                                          \
        }                                                                                          \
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
QSA_BATCH_KERNEL(
    tessera_qsa_batch_tc_v2, __launch_bounds__(QSA_BATCH_THREADS, QSA_TC_MIN_BLOCKS),
    qsa_batch_tc_smem, qsa_score_tc_body)
#endif
#undef QSA_BATCH_KERNEL
#endif
