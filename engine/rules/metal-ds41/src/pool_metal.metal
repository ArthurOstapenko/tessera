// tessera:safe_math
// Native Metal Op::PoolKv kernels for DeepSeek-V4.1.

#include <metal_stdlib>

using namespace metal;

#include <tessera/1/num>

constant constexpr uint DSP_THREADS = 128u;

static inline float dsp_neg_inf() { return as_type<float>(0xff800000u); }

static inline float dsp_ld(const device uchar *p, ulong idx, uint bf16) {
    if (bf16 != 0u) return from_bf16(((device const ushort *)p)[idx]);
    return ((device const float *)p)[idx];
}

static inline void dsp_st(device uchar *p, ulong idx, float v, uint bf16) {
    if (bf16 != 0u) ((device ushort *)p)[idx] = to_bf16(v);
    else ((device float *)p)[idx] = v;
}

static inline float dsp_block_sum128(float v, threadgroup float *s_sum, uint tid) {
    v = simd_sum(v);
    if ((tid & 31u) == 0u) s_sum[tid >> 5u] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
}

static inline int dsp_find_partner(
    device const uint *slots, device const uint *positions,
    uint s, uint r, uint rows, uint base_p, uint want) {
    for (int j = int(r) - 1; j >= 0; j--) {
        if (slots[j] != s) continue;
        uint pj = positions[j];
        if (pj == want) return j;
        if (pj < base_p) break;
    }
    for (uint j = r + 1u; j < rows; j++) {
        if (slots[j] == s && positions[j] == want) return int(j);
    }
    for (int j = int(r) - 1; j >= 0; j--) {
        if (slots[j] == s && positions[j] == want) return j;
    }
    return -1;
}

static inline void dsp_soft_acc(
    float kv_v, float gv, float neg_inf,
    thread float &mg, thread float &sw, thread float &acc) {
    float mn = max(mg, gv);
    float corr = (mg == neg_inf) ? 0.0f : exp(mg - mn);
    float e = exp(gv - mn);
    sw = sw * corr + e;
    acc = acc * corr + e * kv_v;
    mg = mn;
}

static inline void dsp_norm_out(
    device uchar *out, ulong ob, const device uchar *norm,
    threadgroup float *s_pool, threadgroup float *s_sum,
    float lsq, uint tid, uint dim, float eps, uint norm_bf16, uint out_bf16) {
    bool use_smem = dim <= 512u;
    float inv = rsqrt(dsp_block_sum128(lsq, s_sum, tid) / float(dim) + eps);
    for (uint d = tid; d < dim; d += DSP_THREADS) {
        float base = use_smem ? s_pool[d] : dsp_ld(out, ob + d, out_bf16);
        dsp_st(out, ob + d, base * inv * dsp_ld(norm, d, norm_bf16), out_bf16);
    }
}

static inline void dsp_copy_state(
    device const float *state_in, device float *state_out,
    ulong sb, ulong st_elems, uint tid) {
    if ((device const float *)state_out != state_in) {
        for (ulong i = tid; i < st_elems; i += DSP_THREADS) {
            state_out[sb + i] = state_in[sb + i];
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

static inline void dsp_commit_state(
    const device uchar *kv, const device uchar *gate,
    device const uint *slots, device const uint *positions,
    device const float *state_in, device float *state_out,
    threadgroup int *s_br, threadgroup uint *s_bp,
    uint s, uint rows, uint ratio, uint dim, uint val_bf16, ulong st_elems, uint tid) {
    ulong sb = ulong(s) * st_elems;
    dsp_copy_state(state_in, state_out, sb, st_elems, tid);
    for (uint sub = 0u; sub < ratio; sub++) {
        int br = -1;
        uint bp = 0u;
        for (uint r = tid; r < rows; r += DSP_THREADS) {
            if (slots[r] != s) continue;
            uint p = positions[r];
            if (p % ratio != sub) continue;
            if (br < 0 || p > bp || (p == bp && int(r) > br)) {
                br = int(r);
                bp = p;
            }
        }
        for (ushort o = 16u; o > 0u; o >>= 1u) {
            int or_ = simd_shuffle_xor(br, o);
            uint op_ = simd_shuffle_xor(bp, o);
            if (or_ >= 0 && (br < 0 || op_ > bp || (op_ == bp && or_ > br))) {
                br = or_;
                bp = op_;
            }
        }
        if ((tid & 31u) == 0u) {
            s_br[tid >> 5u] = br;
            s_bp[tid >> 5u] = bp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int wr = -1;
            uint wp = 0u;
            for (uint w = 0u; w < 4u; w++) {
                if (s_br[w] >= 0 && (wr < 0 || s_bp[w] > wp || (s_bp[w] == wp && s_br[w] > wr))) {
                    wr = s_br[w];
                    wp = s_bp[w];
                }
            }
            s_br[0] = wr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int win = s_br[0];
        if (win >= 0) {
            ulong kdst = sb + ulong(sub) * dim;
            ulong gdst = sb + ulong(ratio + sub) * dim;
            ulong src = ulong(win) * dim;
            for (uint d = tid; d < dim; d += DSP_THREADS) {
                state_out[kdst + d] = dsp_ld(kv, src + d, val_bf16);
                state_out[gdst + d] = dsp_ld(gate, src + d, val_bf16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Non-ragged forward pool.
kernel void metal_ds41_pool_fwd(
    const device uchar *kv [[buffer(0)]],
    const device uchar *gate [[buffer(1)]],
    const device uchar *norm [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant uint &seqs [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &ratio [[buffer(6)]],
    constant uint &dim [[buffer(7)]],
    constant float &eps [[buffer(8)]],
    constant uint &val_bf16 [[buffer(9)]],
    constant uint &norm_bf16 [[buffer(10)]],
    constant uint &out_bf16 [[buffer(11)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (tg >= seqs * rows) return;
    threadgroup float s_sum[4];
    threadgroup float s_pool[512];
    uint s = tg / rows;
    uint p = tg % rows;
    ulong ob = ulong(tg) * ulong(dim);
    if ((p + 1u) % ratio != 0u) {
        for (uint d = tid; d < dim; d += DSP_THREADS) dsp_st(out, ob + d, 0.0f, out_bf16);
        return;
    }
    ulong p0 = (ulong(s) * ulong(rows) + ulong(p + 1u - ratio)) * ulong(dim);
    float neg_inf = dsp_neg_inf();
    float lsq = 0.0f;
    for (uint d = tid; d < dim; d += DSP_THREADS) {
        float mg = neg_inf, sw = 0.0f, acc = 0.0f;
        for (uint k = 0u; k < ratio; k++) {
            ulong off = p0 + ulong(k) * dim + d;
            dsp_soft_acc(dsp_ld(kv, off, val_bf16), dsp_ld(gate, off, val_bf16), neg_inf, mg, sw, acc);
        }
        float pooled = acc / sw;
        if (dim <= 512u) s_pool[d] = pooled;
        else dsp_st(out, ob + d, pooled, out_bf16);
        lsq += pooled * pooled;
    }
    dsp_norm_out(out, ob, norm, s_pool, s_sum, lsq, tid, dim, eps, norm_bf16, out_bf16);
}

#define DSP_RAGGED_BUFS \
    const device uchar *kv [[buffer(0)]], \
    const device uchar *gate [[buffer(1)]], \
    const device uchar *norm [[buffer(2)]], \
    device const uint *slots [[buffer(3)]], \
    device const uint *positions [[buffer(4)]], \
    device const float *state_in [[buffer(5)]], \
    device float *state_out [[buffer(6)]], \
    device uchar *out [[buffer(7)]]

#define DSP_POOL_TAIL(b0, b1, b2, b3, b4, b5, b6, b7) \
    constant uint &seqs [[buffer(b0)]], \
    constant uint &rows [[buffer(b1)]], \
    constant uint &ratio [[buffer(b2)]], \
    constant uint &dim [[buffer(b3)]], \
    constant float &eps [[buffer(b4)]], \
    constant uint &val_bf16 [[buffer(b5)]], \
    constant uint &norm_bf16 [[buffer(b6)]], \
    constant uint &out_bf16 [[buffer(b7)]]

// Ragged multi-row parallel pool and state commit.
kernel void metal_ds41_pool_par(
    DSP_RAGGED_BUFS,
    constant uint &commit [[buffer(8)]],
    DSP_POOL_TAIL(9, 10, 11, 12, 13, 14, 15, 16),
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sum[4];
    threadgroup float s_pool[512];
    threadgroup int s_idx[8];
    threadgroup int s_br[4];
    threadgroup uint s_bp[4];
    ulong st_elems = ulong(2u * ratio) * ulong(dim);
    if (commit != 0u) {
        if (tg < seqs) {
            dsp_commit_state(kv, gate, slots, positions, state_in, state_out, s_br, s_bp,
                             tg, rows, ratio, dim, val_bf16, st_elems, tid);
        }
        return;
    }
    uint r = tg;
    if (r >= rows) return;
    uint s = slots[r];
    uint p = positions[r];
    ulong ob = ulong(r) * ulong(dim);
    if (s >= seqs || (p + 1u) % ratio != 0u) {
        for (uint d = tid; d < dim; d += DSP_THREADS) dsp_st(out, ob + d, 0.0f, out_bf16);
        return;
    }
    uint base_p = p + 1u - ratio;
    bool contig = (r + 1u >= ratio);
    if (contig) {
        for (uint k = 0u; k + 1u < ratio; k++) {
            uint rk = r + 1u - ratio + k;
            if (slots[rk] != s || positions[rk] != base_p + k) {
                contig = false;
                break;
            }
        }
    }
    if (!contig && tid < ratio && tid < 8u) {
        s_idx[tid] = (tid + 1u == ratio) ? int(r)
                   : dsp_find_partner(slots, positions, s, r, rows, base_p, base_p + tid);
    }
    if (!contig) threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong sb = ulong(s) * st_elems;
    float neg_inf = dsp_neg_inf();
    float lsq = 0.0f;
    for (uint d = tid; d < dim; d += DSP_THREADS) {
        float mg = neg_inf, sw = 0.0f, acc = 0.0f;
        for (uint k = 0u; k < ratio; k++) {
            int rk = contig ? int(r + 1u - ratio + k)
                   : (k < 8u ? s_idx[k]
                             : dsp_find_partner(slots, positions, s, r, rows, base_p, base_p + k));
            float kv_v = (rk >= 0) ? dsp_ld(kv, ulong(rk) * ulong(dim) + d, val_bf16)
                                   : state_in[sb + ulong(k) * dim + d];
            float gv = (rk >= 0) ? dsp_ld(gate, ulong(rk) * ulong(dim) + d, val_bf16)
                                 : state_in[sb + ulong(ratio + k) * dim + d];
            dsp_soft_acc(kv_v, gv, neg_inf, mg, sw, acc);
        }
        float pooled = acc / sw;
        if (dim <= 512u) s_pool[d] = pooled;
        else dsp_st(out, ob + d, pooled, out_bf16);
        lsq += pooled * pooled;
    }
    dsp_norm_out(out, ob, norm, s_pool, s_sum, lsq, tid, dim, eps, norm_bf16, out_bf16);
}

// Ragged single-row serial state update and pool.
kernel void metal_ds41_pool_serial(
    DSP_RAGGED_BUFS,
    DSP_POOL_TAIL(8, 9, 10, 11, 12, 13, 14, 15),
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint s = tg;
    if (s >= seqs) return;
    threadgroup float s_sum[4];
    threadgroup float s_pool[512];
    ulong st_elems = ulong(2u * ratio) * ulong(dim);
    ulong sb = ulong(s) * st_elems;
    dsp_copy_state(state_in, state_out, sb, st_elems, tid);
    float neg_inf = dsp_neg_inf();
    for (uint r = 0u; r < rows; r++) {
        uint sl = slots[r];
        if (sl >= seqs) {
            if (s == 0u) {
                ulong src = ulong(r) * ulong(dim);
                for (uint d = tid; d < dim; d += DSP_THREADS) dsp_st(out, src + d, 0.0f, out_bf16);
            }
            continue;
        }
        if (sl != s) continue;
        uint p = positions[r];
        uint sub = p % ratio;
        ulong kdst = sb + ulong(sub) * dim;
        ulong gdst = sb + ulong(ratio + sub) * dim;
        ulong src = ulong(r) * dim;
        for (uint d = tid; d < dim; d += DSP_THREADS) {
            state_out[kdst + d] = dsp_ld(kv, src + d, val_bf16);
            state_out[gdst + d] = dsp_ld(gate, src + d, val_bf16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((p + 1u) % ratio != 0u) {
            for (uint d = tid; d < dim; d += DSP_THREADS) dsp_st(out, src + d, 0.0f, out_bf16);
            continue;
        }
        float lsq = 0.0f;
        for (uint d = tid; d < dim; d += DSP_THREADS) {
            float mg = neg_inf, sw = 0.0f, acc = 0.0f;
            for (uint k = 0u; k < ratio; k++) {
                dsp_soft_acc(
                    state_out[sb + ulong(k) * dim + d],
                    state_out[sb + ulong(ratio + k) * dim + d],
                    neg_inf, mg, sw, acc);
            }
            float pooled = acc / sw;
            if (dim <= 512u) s_pool[d] = pooled;
            else dsp_st(out, src + d, pooled, out_bf16);
            lsq += pooled * pooled;
        }
        dsp_norm_out(out, src, norm, s_pool, s_sum, lsq, tid, dim, eps, norm_bf16, out_bf16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline float dsp_e4m3_to_f32(uchar x) {
    uint u = uint(x);
    if ((u & 0x7Fu) == 0x7Fu) return NAN;
    uint s = (u & 0x80u) << 8u;
    uint m = u & 0x7Fu;
    half norm = as_type<half>(ushort(s | ((m << 7u) + 0x2000u)));
    half sub = as_type<half>(ushort(s | 0x1800u)) * half(m);
    return float(select(norm, sub, m < 8u));
}

static inline uchar dsp_f32_to_e4m3(float x) {
    uint bits = as_type<uint>(x);
    uint sign = (bits >> 24u) & 0x80u;
    uint mag = bits & 0x7FFFFFFFu;
    uint norm = (mag + 0xC407FFFFu + ((mag >> 20u) & 1u)) >> 20u;
    uint sub = as_type<uint>(fma(as_type<float>(mag), 512.0f, 8388608.0f)) - 0x4B000000u;
    uint code = select(norm, sub, mag < 0x3C800000u);
    uint over = select(0x7Eu, 0x7Fu, mag > 0x7F800000u);
    code = select(code, over, mag >= 0x43E00000u);
    return uchar(sign | code);
}

static inline uchar dsp_f32_to_e2m1(float x) {
    uint bits = as_type<uint>(x);
    uint sign = (bits >> 28u) & 8u;
    uint mag = bits & 0x7FFFFFFFu;
    uint code = uint(mag > 0x3E800000u) + uint(mag >= 0x3F400000u)
              + uint(mag > 0x3FA00000u) + uint(mag >= 0x3FE00000u)
              + uint(mag > 0x40200000u) + uint(mag >= 0x40600000u)
              + uint(mag > 0x40A00000u);
    return uchar(sign | code);
}

static inline float dsp_ld_fmt(const device uchar *p, ulong idx, uint fmt) {
    if (fmt == 1u) return from_bf16(((device const ushort *)p)[idx]);
    if (fmt == 2u) return dsp_e4m3_to_f32(p[idx]);
    return ((device const float *)p)[idx];
}

static inline void dsp_st_fmt(device uchar *p, ulong idx, float v, uint fmt) {
    if (fmt == 1u) ((device ushort *)p)[idx] = to_bf16(v);
    else if (fmt == 2u) p[idx] = dsp_f32_to_e4m3(v);
    else ((device float *)p)[idx] = v;
}

static inline ulong dsp_kept_row(
    uint s, uint base_p, uint mode, uint param, uint pshift, device const uint *page_table) {
    if (mode == 0u) return ulong(s) * ulong(param) + ulong(base_p);
    if (mode == 1u) return ulong(base_p) * ulong(param) + ulong(s);
    if (mode == 2u) return ulong(s) * ulong(param) + ulong(base_p % param);
    uint pg = page_table[ulong(s) * ulong(param) + ulong(base_p >> pshift)];
    return (ulong(pg) << pshift) | ulong(base_p & ((1u << pshift) - 1u));
}

// Conditional scatter of completed compressed rows into kept cache.
kernel void metal_ds41_cache_comp(
    const device uchar *src [[buffer(0)]],
    device const uint *slots [[buffer(1)]],
    device const uint *positions [[buffer(2)]],
    device uchar *cache [[buffer(3)]],
    device float *token [[buffer(4)]],
    device const uint *page_table [[buffer(5)]],
    constant uint &seqs [[buffer(6)]],
    constant uint &rows [[buffer(7)]],
    constant uint &live_ctx [[buffer(8)]],
    constant uint &mode [[buffer(9)]],
    constant uint &param [[buffer(10)]],
    constant uint &pshift [[buffer(11)]],
    constant uint &ratio [[buffer(12)]],
    constant uint &dim [[buffer(13)]],
    constant uint &src_fmt [[buffer(14)]],
    constant uint &kept_fmt [[buffer(15)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint r = tg;
    if (r == 0u && tid == 0u) token[0] = 0.0f;
    if (r >= rows) return;
    uint s = slots[r];
    uint p = positions[r];
    if (s >= seqs || p >= live_ctx || (p + 1u) % ratio != 0u) return;
    if (r + 1u < rows && slots[r + 1u] == s && positions[r + 1u] == p) return;
    uint base_p = p + 1u - ratio;
    ulong kr = dsp_kept_row(s, base_p, mode, param, pshift, page_table);
    ulong src_off = ulong(r) * ulong(dim);
    uint d_sub = dim / ratio;
    if (kept_fmt == 3u) {
        uint groups = dim >> 4u;
        ulong dst_bytes = kr * ulong(d_sub >> 4u) * 9ul;
        device uchar *dst = cache + dst_bytes;
        for (uint g = tid; g < groups; g += DSP_THREADS) {
            float vals[16];
            float amax = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 16u; j++) {
                float v = dsp_ld_fmt(src, src_off + ulong(g << 4u) + j, src_fmt);
                vals[j] = v;
                amax = max(amax, fabs(v));
            }
            uchar sb = dsp_f32_to_e4m3(amax / 6.0f);
            float sc = dsp_e4m3_to_f32(sb);
            float inv = (sc == 0.0f) ? 0.0f : (1.0f / sc);
            device uchar *out_g = dst + ulong(g) * 9ul;
            out_g[0] = sb;
            #pragma unroll
            for (uint j = 0u; j < 8u; j++) {
                uchar q0 = dsp_f32_to_e2m1(vals[j * 2u] * inv);
                uchar q1 = dsp_f32_to_e2m1(vals[j * 2u + 1u] * inv);
                out_g[1u + j] = uchar((q0 & 0xFu) | ((q1 & 0xFu) << 4u));
            }
        }
        return;
    }
    ulong dst_off = kr * ulong(d_sub);
    for (uint d = tid; d < dim; d += DSP_THREADS) {
        dsp_st_fmt(cache, dst_off + d, dsp_ld_fmt(src, src_off + d, src_fmt), kept_fmt);
    }
}
