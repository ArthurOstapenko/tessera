// tessera:safe_math
// Fused Metal DSpark Markov and confidence head kernels.

#include <metal_stdlib>

using namespace metal;

#include <tessera/1/num>

constant constexpr uint MDM_MAX_WARPS = 8u;

static inline float mdm_neg_inf() {
    return as_type<float>(0xff800000u);
}

static inline float mdm_round(float x, bool bf16) {
    return bf16 ? from_bf16(to_bf16(x)) : x;
}

static inline float4 mdm_round4(float4 v, bool bf16) {
    if (!bf16) return v;
    return float4(
        from_bf16(to_bf16(v.x)),
        from_bf16(to_bf16(v.y)),
        from_bf16(to_bf16(v.z)),
        from_bf16(to_bf16(v.w)));
}

static inline void mdm_store1(device uchar *dst, ulong off, bool bf16, float v) {
    if (bf16) {
        ((device ushort *)dst)[off] = to_bf16(v);
    } else {
        ((device float *)dst)[off] = v;
    }
}

static inline void mdm_store4(device uchar *dst, ulong off, bool bf16, float4 v) {
    if (bf16) {
        ushort4 packed = ushort4(
            to_bf16(v.x), to_bf16(v.y), to_bf16(v.z), to_bf16(v.w));
        *(device ushort4 *)((device ushort *)dst + off) = packed;
        return;
    }
    *(device float4 *)((device float *)dst + off) = v;
}

static inline uint mdm_f2u(float f) {
    if (!(f >= 0.0f)) return 0u;
    return (f >= 4294967296.0f) ? 0xffffffffu : uint(f);
}

static inline uint mdm_shift(uint width, bool bf16) {
    if (bf16 && (width & 7u) == 0u) return 3u;
    return ((width & 3u) == 0u) ? 2u : 0u;
}

static inline void mdm_span(
    uint width, uint parts, uint part, uint shift,
    thread uint &from, thread uint &to) {
    ulong wu = ulong(width >> shift);
    ulong span = (wu + ulong(parts) - 1ul) / ulong(parts);
    ulong fu = ulong(part) * span;
    ulong tu = min(fu + span, wu);
    from = uint(min(fu, wu) << shift);
    to = uint(tu << shift);
}

static inline void mdm_better(thread float &bv, thread uint &bi, float v, uint i) {
    if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
    }
}

static inline void mdm_simd_max(thread float &v, thread uint &i) {
    #pragma unroll
    for (ushort d = 16u; d > 0u; d >>= 1u) {
        float ov = simd_shuffle_xor(v, d);
        uint oi = simd_shuffle_xor(i, d);
        mdm_better(v, i, ov, oi);
    }
}

static inline void mdm_tg_max(
    thread float &v, thread uint &i,
    threadgroup float *sm_v, threadgroup uint *sm_i,
    uint tid, uint nwarps) {
    mdm_simd_max(v, i);
    if (nwarps <= 1u) return;
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    if (lane == 0u) {
        sm_v[sg] = v;
        sm_i[sg] = i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        v = (lane < nwarps) ? sm_v[lane] : mdm_neg_inf();
        i = (lane < nwarps) ? sm_i[lane] : 0xffffffffu;
        mdm_simd_max(v, i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void mdm_scan(
    device const uchar *x, ulong row_off,
    uint from, uint to, uint width, bool bf16, uint shift,
    uint tid, uint tgsz,
    thread float &best, thread uint &arg) {
    best = mdm_neg_inf();
    arg = width;
    if (shift == 3u) {
        device const ushort *xp = (device const ushort *)x + row_off;
        for (uint i = from + (tid << 3u); i < to; i += (tgsz << 3u)) {
            ulong2 raw = *(device const ulong2 *)(xp + i);
            float4 lo = as_type<float4>(uint4(as_type<ushort4>(raw.x)) << 16u);
            float4 hi = as_type<float4>(uint4(as_type<ushort4>(raw.y)) << 16u);
            if (lo.x > best) { best = lo.x; arg = i; }
            if (lo.y > best) { best = lo.y; arg = i + 1u; }
            if (lo.z > best) { best = lo.z; arg = i + 2u; }
            if (lo.w > best) { best = lo.w; arg = i + 3u; }
            if (hi.x > best) { best = hi.x; arg = i + 4u; }
            if (hi.y > best) { best = hi.y; arg = i + 5u; }
            if (hi.z > best) { best = hi.z; arg = i + 6u; }
            if (hi.w > best) { best = hi.w; arg = i + 7u; }
        }
        return;
    }
    if (shift == 2u) {
        for (uint i = from + (tid << 2u); i < to; i += (tgsz << 2u)) {
            float4 v = load4(x, row_off + ulong(i), bf16);
            if (v.x > best) { best = v.x; arg = i; }
            if (v.y > best) { best = v.y; arg = i + 1u; }
            if (v.z > best) { best = v.z; arg = i + 2u; }
            if (v.w > best) { best = v.w; arg = i + 3u; }
        }
        return;
    }
    for (uint i = from + tid; i < to; i += tgsz) {
        float v = load1(x, row_off + ulong(i), bf16);
        if (v > best) { best = v; arg = i; }
    }
}

static inline void mdm_reduce_row(
    device const uint *peaks, uint row, uint width, uint parts,
    uint tid, uint tgsz,
    threadgroup float *sm_v, threadgroup uint *sm_i,
    thread float &best, thread uint &arg) {
    ulong base = ulong(row) * ulong(parts);
    best = mdm_neg_inf();
    arg = width;
    for (uint p = tid; p < parts; p += tgsz) {
        ulong at = (base + ulong(p)) * 2ul;
        uint idx = peaks[at + 1ul];
        if (idx < width) {
            mdm_better(best, arg, as_type<float>(peaks[at]), idx);
        }
    }
    mdm_tg_max(best, arg, sm_v, sm_i, tid, tgsz >> 5u);
}

static inline void mdm_emit_pair(
    device float *out, uint row, float best, uint arg,
    uint width, uint first, uint whole, bool val_bf16) {
    ulong dst = ulong(row) * 2ul;
    if (arg < width) {
        out[dst] = mdm_round(best, val_bf16);
        out[dst + 1ul] = float(first + arg);
    } else {
        out[dst] = mdm_neg_inf();
        out[dst + 1ul] = float(whole);
    }
}

template <typename T>
static inline device const T *mdm_pick16(
    uint idx,
    device const T *p0, device const T *p1, device const T *p2, device const T *p3,
    device const T *p4, device const T *p5, device const T *p6, device const T *p7,
    device const T *p8, device const T *p9, device const T *p10, device const T *p11,
    device const T *p12, device const T *p13, device const T *p14, device const T *p15) {
    switch (idx) {
        case 0u: return p0;   case 1u: return p1;   case 2u: return p2;   case 3u: return p3;
        case 4u: return p4;   case 5u: return p5;   case 6u: return p6;   case 7u: return p7;
        case 8u: return p8;   case 9u: return p9;   case 10u: return p10; case 11u: return p11;
        case 12u: return p12; case 13u: return p13; case 14u: return p14; default: return p15;
    }
}

static inline float mdm_dot8(float4 wf0, float4 wf1, ulong2 xraw, float acc) {
    float4 xf0 = as_type<float4>(uint4(as_type<ushort4>(xraw.x)) << 16u);
    float4 xf1 = as_type<float4>(uint4(as_type<ushort4>(xraw.y)) << 16u);
    float4 prod = fma(wf0, xf0, wf1 * xf1);
    return acc + (prod.x + prod.y) + (prod.z + prod.w);
}

static inline half4 mdm_int4_x4(ushort v) {
    ushort2 lo = ushort2(v & 0xFu, (v >> 4u) & 0xFu) | ushort2(0x6400u);
    ushort2 hi = ushort2((v >> 8u) & 0xFu, v >> 12u) | ushort2(0x6400u);
    return half4(as_type<half2>(lo), as_type<half2>(hi)) - half4(1032.0h);
}

// Loads one 18-byte int4 block, 4-byte aligned when even.
static inline void mdm_int4_load(
    device const uchar *bp, uint blk, bool u_even,
    thread float &sc, thread ushort4 &lo, thread ushort4 &hi) {
    if (u_even) {
        if ((blk & 1u) == 0u) {
            uint4 v = uint4(*(device const packed_uint4 *)bp);
            ushort tail = *(device const ushort *)(bp + 16u);
            sc = float(as_type<half>(ushort(v.x)));
            lo = ushort4(ushort(v.x >> 16u), ushort(v.y), ushort(v.y >> 16u), ushort(v.z));
            hi = ushort4(ushort(v.z >> 16u), ushort(v.w), ushort(v.w >> 16u), tail);
        } else {
            sc = float(*(device const half *)bp);
            uint4 v = uint4(*(device const packed_uint4 *)(bp + 2u));
            lo = ushort4(ushort(v.x), ushort(v.x >> 16u), ushort(v.y), ushort(v.y >> 16u));
            hi = ushort4(ushort(v.z), ushort(v.z >> 16u), ushort(v.w), ushort(v.w >> 16u));
        }
    } else {
        sc = float(*(device const half *)bp);
        lo = ushort4(*(device const packed_ushort4 *)(bp + 2u));
        hi = ushort4(*(device const packed_ushort4 *)(bp + 10u));
    }
}

template <uint PT>
static inline void mdm_int4_acc(
    ushort q0, ushort q1,
    threadgroup const ushort *sm_x, uint rank, uint c, uint p_max,
    thread float (&blk_acc)[PT]) {
    float4 wf0 = float4(mdm_int4_x4(q0));
    float4 wf1 = float4(mdm_int4_x4(q1));
    #pragma unroll
    for (uint ip = 0u; ip < PT; ip++) {
        uint xi = (ip <= p_max) ? ip : p_max;
        ulong2 xraw = *(threadgroup const ulong2 *)(sm_x + ulong(xi) * ulong(rank) + c);
        blk_acc[ip] = mdm_dot8(wf0, wf1, xraw, blk_acc[ip]);
    }
}

// Dots one 32-weight int4 block against preloaded activations.
static inline float mdm_int4_pre(
    ushort4 lo, ushort4 hi, thread const float4 *xf) {
    float s = dot(float4(mdm_int4_x4(lo.x)), xf[0]) + dot(float4(mdm_int4_x4(lo.y)), xf[1]);
    s += dot(float4(mdm_int4_x4(lo.z)), xf[2]) + dot(float4(mdm_int4_x4(lo.w)), xf[3]);
    s += dot(float4(mdm_int4_x4(hi.x)), xf[4]) + dot(float4(mdm_int4_x4(hi.y)), xf[5]);
    s += dot(float4(mdm_int4_x4(hi.z)), xf[6]) + dot(float4(mdm_int4_x4(hi.w)), xf[7]);
    return s;
}

struct MdmStep {
    device const uchar *w2;
    device const uchar *base3;
    device uint *out;
    uint p0;
    uint p_cnt;
    uint part;
    uint from;
    uint to;
    uint width;
    uint rank;
    uint n_steps;
    uint step_idx;
    uint parts;
    uint flags;
};

template <uint PT, bool INT4>
static inline void mdm_step_body(
    MdmStep a,
    threadgroup const ushort *sm_x,
    threadgroup float *sm_v,
    threadgroup uint *sm_i,
    uint tid,
    uint nwarps) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    bool base_bf16 = (a.flags & 2u) != 0u;
    bool out_bf16 = (a.flags & 8u) != 0u;

    uint units = INT4 ? (a.rank >> 5u) : (a.rank >> 3u);
    uint g_shift = 0u;
    while (g_shift < 5u && (1u << g_shift) < units) {
        g_shift++;
    }
    uint g = 1u << g_shift;
    uint rows_sg = 32u >> g_shift;
    uint stride_v = nwarps * rows_sg;
    uint row_in_sg = lane >> g_shift;
    uint sub_lane = lane & (g - 1u);
    ulong row_bytes = INT4 ? ulong(units) * 18ul : ulong(a.rank) * 2ul;

    ulong step_stride = ulong(a.n_steps) * ulong(a.width);
    ulong b_base0 = (ulong(a.p0) * ulong(a.n_steps) + ulong(a.step_idx)) * ulong(a.width);
    uint p_max = a.p_cnt - 1u;
    bool single_blk = INT4 && (units <= 32u);
    bool u_even = (units & 1u) == 0u;

    float4 pre_x[(INT4 && PT == 1u) ? 8u : 1u];
    if constexpr (INT4 && PT == 1u) {
        if (single_blk && sub_lane < units) {
            uint c0 = sub_lane << 5u;
            #pragma unroll
            for (uint q = 0u; q < 4u; q++) {
                ulong2 xr = *(threadgroup const ulong2 *)(sm_x + c0 + (q << 3u));
                pre_x[q * 2u] = as_type<float4>(uint4(as_type<ushort4>(xr.x)) << 16u);
                pre_x[q * 2u + 1u] = as_type<float4>(uint4(as_type<ushort4>(xr.y)) << 16u);
            }
        }
    }

    float best[PT];
    uint arg[PT];
    #pragma unroll
    for (uint ip = 0u; ip < PT; ip++) {
        best[ip] = mdm_neg_inf();
        arg[ip] = a.width;
    }

    for (uint vb = a.from + sg * rows_sg; vb < a.to; vb += stride_v) {
        uint v = vb + row_in_sg;
        bool active = (v < a.to);
        float acc[PT];
        #pragma unroll
        for (uint ip = 0u; ip < PT; ip++) {
            acc[ip] = 0.0f;
        }
        if (active) {
            device const uchar *w_row = a.w2 + ulong(v) * row_bytes;
            if constexpr (INT4) {
                if (single_blk) {
                    if (sub_lane < units) {
                        float sc;
                        ushort4 lo, hi;
                        mdm_int4_load(w_row + ulong(sub_lane) * 18ul, sub_lane, u_even, sc, lo, hi);
                        if constexpr (PT == 1u) {
                            acc[0] = sc * mdm_int4_pre(lo, hi, pre_x);
                        } else {
                            uint c = sub_lane << 5u;
                            mdm_int4_acc<PT>(lo.x, lo.y, sm_x, a.rank, c, p_max, acc);
                            mdm_int4_acc<PT>(lo.z, lo.w, sm_x, a.rank, c + 8u, p_max, acc);
                            mdm_int4_acc<PT>(hi.x, hi.y, sm_x, a.rank, c + 16u, p_max, acc);
                            mdm_int4_acc<PT>(hi.z, hi.w, sm_x, a.rank, c + 24u, p_max, acc);
                            #pragma unroll
                            for (uint ip = 0u; ip < PT; ip++) acc[ip] *= sc;
                        }
                    }
                } else {
                    for (uint blk = sub_lane; blk < units; blk += g) {
                        float sc;
                        ushort4 lo, hi;
                        mdm_int4_load(w_row + ulong(blk) * 18ul, blk, u_even, sc, lo, hi);
                        uint c = blk << 5u;
                        float b_acc[PT];
                        #pragma unroll
                        for (uint ip = 0u; ip < PT; ip++) b_acc[ip] = 0.0f;
                        mdm_int4_acc<PT>(lo.x, lo.y, sm_x, a.rank, c, p_max, b_acc);
                        mdm_int4_acc<PT>(lo.z, lo.w, sm_x, a.rank, c + 8u, p_max, b_acc);
                        mdm_int4_acc<PT>(hi.x, hi.y, sm_x, a.rank, c + 16u, p_max, b_acc);
                        mdm_int4_acc<PT>(hi.z, hi.w, sm_x, a.rank, c + 24u, p_max, b_acc);
                        #pragma unroll
                        for (uint ip = 0u; ip < PT; ip++) acc[ip] = fma(sc, b_acc[ip], acc[ip]);
                    }
                }
            } else {
                uint c_init = sub_lane << 3u;
                uint c_stride = g << 3u;
                device const ushort *wp = (device const ushort *)w_row;
                for (uint c = c_init; c < a.rank; c += c_stride) {
                    ulong2 wraw = *(device const ulong2 *)(wp + c);
                    float4 wf0 = as_type<float4>(uint4(as_type<ushort4>(wraw.x)) << 16u);
                    float4 wf1 = as_type<float4>(uint4(as_type<ushort4>(wraw.y)) << 16u);
                    #pragma unroll
                    for (uint ip = 0u; ip < PT; ip++) {
                        uint xi = (ip <= p_max) ? ip : p_max;
                        ulong2 xraw =
                            *(threadgroup const ulong2 *)(sm_x + ulong(xi) * ulong(a.rank) + c);
                        acc[ip] = mdm_dot8(wf0, wf1, xraw, acc[ip]);
                    }
                }
            }
        }
        if (g == 8u) {
            #pragma unroll
            for (uint ip = 0u; ip < PT; ip++) {
                float s = acc[ip];
                s += simd_shuffle_xor(s, 1u);
                s += simd_shuffle_xor(s, 2u);
                s += simd_shuffle_xor(s, 4u);
                acc[ip] = s;
            }
        } else if (g == 32u) {
            #pragma unroll
            for (uint ip = 0u; ip < PT; ip++) acc[ip] = simd_sum(acc[ip]);
        } else {
            for (ushort off = 1u; off < ushort(g); off <<= 1u) {
                #pragma unroll
                for (uint ip = 0u; ip < PT; ip++) acc[ip] += simd_shuffle_xor(acc[ip], off);
            }
        }
        if (sub_lane == 0u && active) {
            #pragma unroll
            for (uint ip = 0u; ip < PT; ip++) {
                if (ip < a.p_cnt) {
                    ulong b_off = b_base0 + ulong(ip) * step_stride + ulong(v);
                    float sum = load1(a.base3, b_off, base_bf16) + acc[ip];
                    float val = mdm_round(sum, out_bf16);
                    if (val > best[ip]) {
                        best[ip] = val;
                        arg[ip] = v;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint ip = 0u; ip < PT; ip++) {
        if (ip < a.p_cnt) {
            mdm_tg_max(best[ip], arg[ip], sm_v, sm_i, tid, nwarps);
            if (tid == 0u) {
                ulong dst = (ulong(a.p0 + ip) * ulong(a.parts) + ulong(a.part)) * 2ul;
                a.out[dst] = as_type<uint>(best[ip]);
                a.out[dst + 1ul] = arg[ip];
            }
        }
    }
}

// Gathers slot-0 anchor embeddings from block tokens.
kernel void metal_dspark_anchor(
    device const uchar *table [[buffer(0)]],
    device const uint *block_tokens [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant uint &picks [[buffer(3)]],
    constant uint &block [[buffer(4)]],
    constant uint &rank [[buffer(5)]],
    constant uint &vocab [[buffer(6)]],
    constant uint &first [[buffer(7)]],
    constant uint &flags [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]]) {
    uint r4 = rank >> 2u;
    uint gid = tg * tgsz + tid;
    if (gid >= picks * r4) return;
    uint p = gid / r4;
    uint c = (gid % r4) << 2u;
    uint id = block_tokens[ulong(p) * ulong(block)];
    float4 v = float4(0.0f);
    if (id >= first && (id - first) < vocab) {
        ulong src = ulong(id - first) * ulong(rank) + ulong(c);
        v = load4(table, src, (flags & 1u) != 0u);
        if ((flags & 4u) != 0u && (flags & 1u) == 0u) {
            v = mdm_round4(v, true);
        }
    }
    ulong dst = ulong(p) * ulong(rank) + ulong(c);
    mdm_store4(out, dst, (flags & 2u) != 0u, v);
}

static inline void mdm_row_argmax(
    device const uchar *x, uint row, uint width, bool bf16,
    uint tid, uint tgsz, threadgroup float *sm_v, threadgroup uint *sm_i,
    thread float &best, thread uint &arg) {
    mdm_scan(
        x, ulong(row) * ulong(width), 0u, width, width,
        bf16, mdm_shift(width, bf16), tid, tgsz, best, arg);
    mdm_tg_max(best, arg, sm_v, sm_i, tid, tgsz >> 5u);
}

// Single-stage argmax over BF16 or F32 rows.
kernel void metal_dspark_argmax(
    device const uchar *x [[buffer(0)]], device uint *out [[buffer(1)]],
    constant uint &rows [[buffer(2)]], constant uint &width [[buffer(3)]],
    constant uint &first [[buffer(4)]], constant uint &whole [[buffer(5)]],
    constant uint &flags [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]]) {
    if (tg >= rows) return;
    threadgroup float sm_v[MDM_MAX_WARPS];
    threadgroup uint sm_i[MDM_MAX_WARPS];
    float best;
    uint arg;
    mdm_row_argmax(x, tg, width, (flags & 1u) != 0u, tid, tgsz, sm_v, sm_i, best, arg);
    if (tid == 0u) out[tg] = (arg < width) ? (first + arg) : whole;
}

// Single-stage argmax emitting `[val, global_idx_f32]` pairs.
kernel void metal_dspark_argmax_pair(
    device const uchar *x [[buffer(0)]], device float *pair_out [[buffer(1)]],
    constant uint &rows [[buffer(2)]], constant uint &width [[buffer(3)]],
    constant uint &first [[buffer(4)]], constant uint &whole [[buffer(5)]],
    constant uint &flags [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]]) {
    if (tg >= rows) return;
    threadgroup float sm_v[MDM_MAX_WARPS];
    threadgroup uint sm_i[MDM_MAX_WARPS];
    float best;
    uint arg;
    mdm_row_argmax(x, tg, width, (flags & 1u) != 0u, tid, tgsz, sm_v, sm_i, best, arg);
    if (tid == 0u) mdm_emit_pair(pair_out, tg, best, arg, width, first, whole, (flags & 2u) != 0u);
}

// Stage-1 chunked peaks writing raw `(val_bits, idx)` pairs.
kernel void metal_dspark_peaks(
    device const uchar *x [[buffer(0)]], device uint *peaks_out [[buffer(1)]],
    constant uint &rows [[buffer(2)]], constant uint &width [[buffer(3)]],
    constant uint &parts [[buffer(4)]], constant uint &flags [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]]) {
    uint row = tg / parts;
    uint part = tg % parts;
    if (row >= rows) return;
    bool bf16 = (flags & 1u) != 0u;
    uint shift = mdm_shift(width, bf16);
    uint from, to;
    mdm_span(width, parts, part, shift, from, to);
    float best;
    uint arg;
    mdm_scan(x, ulong(row) * ulong(width), from, to, width, bf16, shift, tid, tgsz, best, arg);
    threadgroup float sm_v[MDM_MAX_WARPS];
    threadgroup uint sm_i[MDM_MAX_WARPS];
    mdm_tg_max(best, arg, sm_v, sm_i, tid, tgsz >> 5u);
    if (tid == 0u) {
        ulong dst = (ulong(row) * ulong(parts) + ulong(part)) * 2ul;
        peaks_out[dst] = as_type<uint>(best);
        peaks_out[dst + 1ul] = arg;
    }
}

// Stage-2 reduction from raw peaks to `u32`.
kernel void metal_dspark_reduce(
    device const uint *peaks [[buffer(0)]], device uint *tok_out [[buffer(1)]],
    constant uint &rows [[buffer(2)]], constant uint &width [[buffer(3)]],
    constant uint &parts [[buffer(4)]], constant uint &first [[buffer(5)]],
    constant uint &whole [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]]) {
    if (tg >= rows) return;
    threadgroup float sm_v[MDM_MAX_WARPS];
    threadgroup uint sm_i[MDM_MAX_WARPS];
    float best;
    uint arg;
    mdm_reduce_row(peaks, tg, width, parts, tid, tgsz, sm_v, sm_i, best, arg);
    if (tid == 0u) tok_out[tg] = (arg < width) ? (first + arg) : whole;
}

// Stage-2 reduction from raw peaks to `[val, global_idx_f32]`.
kernel void metal_dspark_reduce_pair(
    device const uint *peaks [[buffer(0)]], device float *pair_out [[buffer(1)]],
    constant uint &rows [[buffer(2)]], constant uint &width [[buffer(3)]],
    constant uint &parts [[buffer(4)]], constant uint &first [[buffer(5)]],
    constant uint &whole [[buffer(6)]], constant uint &flags [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]]) {
    if (tg >= rows) return;
    threadgroup float sm_v[MDM_MAX_WARPS];
    threadgroup uint sm_i[MDM_MAX_WARPS];
    float best;
    uint arg;
    mdm_reduce_row(peaks, tg, width, parts, tid, tgsz, sm_v, sm_i, best, arg);
    if (tid == 0u) mdm_emit_pair(pair_out, tg, best, arg, width, first, whole, (flags & 2u) != 0u);
}

// Selects global winning token across gathered rank pairs.
kernel void metal_dspark_winner(
    device const float *gathered [[buffer(0)]],
    device uint *out [[buffer(1)]],
    constant uint &rows [[buffer(2)]],
    constant uint &ranks [[buffer(3)]],
    constant uint &pad_bits [[buffer(4)]],
    constant uint &flags [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]]) {
    uint p = tg * tgsz + tid;
    if (p >= rows) return;
    bool val_bf16 = (flags & 1u) != 0u;
    ulong val_base = ulong(p) * 2ul * ulong(ranks);
    ulong idx_base = val_base + ulong(ranks);
    float best = mdm_neg_inf();
    uint best_r = ranks;
    for (uint r = 0u; r < ranks; r++) {
        float v = mdm_round(gathered[val_base + ulong(r)], val_bf16);
        if (v > best) {
            best = v;
            best_r = r;
        }
    }
    uint tok = 0u;
    if (best_r < ranks) {
        tok = mdm_f2u(gathered[idx_base + ulong(best_r)]);
    } else if ((flags & 2u) != 0u) {
        float first = mdm_round(gathered[idx_base], (flags & 8u) != 0u);
        float pad_v = mdm_round(first * 0.0f + as_type<float>(pad_bits), (flags & 4u) != 0u);
        tok = mdm_f2u(pad_v);
    }
    out[p] = tok;
}

// Packs per-step token vectors into `[picks * steps]`.
kernel void metal_dspark_pack(
    device const uint *p0 [[buffer(0)]], device const uint *p1 [[buffer(1)]],
    device const uint *p2 [[buffer(2)]], device const uint *p3 [[buffer(3)]],
    device const uint *p4 [[buffer(4)]], device const uint *p5 [[buffer(5)]],
    device const uint *p6 [[buffer(6)]], device const uint *p7 [[buffer(7)]],
    device const uint *p8 [[buffer(8)]], device const uint *p9 [[buffer(9)]],
    device const uint *p10 [[buffer(10)]], device const uint *p11 [[buffer(11)]],
    device const uint *p12 [[buffer(12)]], device const uint *p13 [[buffer(13)]],
    device const uint *p14 [[buffer(14)]], device const uint *p15 [[buffer(15)]],
    device uint *out [[buffer(16)]],
    constant uint &picks [[buffer(17)]],
    constant uint &steps [[buffer(18)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]]) {
    uint gid = tg * tgsz + tid;
    if (gid >= picks * steps) return;
    uint p = gid / steps;
    uint s = gid % steps;
    device const uint *src = mdm_pick16(
        s, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15);
    out[gid] = mdm_f2u(float(src[p]));
}

// Fused confidence head over draft hidden states and embeddings.
kernel void metal_dspark_conf(
    device const uchar *draft [[buffer(0)]],
    device const uchar *proj [[buffer(1)]],
    device const uchar *bias [[buffer(2)]],
    device const uchar *e0 [[buffer(3)]], device const uchar *e1 [[buffer(4)]],
    device const uchar *e2 [[buffer(5)]], device const uchar *e3 [[buffer(6)]],
    device const uchar *e4 [[buffer(7)]], device const uchar *e5 [[buffer(8)]],
    device const uchar *e6 [[buffer(9)]], device const uchar *e7 [[buffer(10)]],
    device const uchar *e8 [[buffer(11)]], device const uchar *e9 [[buffer(12)]],
    device const uchar *e10 [[buffer(13)]], device const uchar *e11 [[buffer(14)]],
    device const uchar *e12 [[buffer(15)]], device const uchar *e13 [[buffer(16)]],
    device const uchar *e14 [[buffer(17)]], device const uchar *e15 [[buffer(18)]],
    device uchar *out [[buffer(19)]],
    constant uint &picks [[buffer(20)]],
    constant uint &steps [[buffer(21)]],
    constant uint &hidden [[buffer(22)]],
    constant uint &rank [[buffer(23)]],
    constant uint &flags [[buffer(24)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]]) {
    uint row = tg;
    uint rows = picks * steps;
    if (row >= rows) return;
    uint p = row / steps;
    uint s = row % steps;
    bool draft_bf16 = (flags & 1u) != 0u;
    bool emb_bf16 = (flags & 2u) != 0u;
    bool proj_bf16 = (flags & 4u) != 0u;
    bool bias_bf16 = (flags & 8u) != 0u;
    bool out_bf16 = (flags & 16u) != 0u;
    bool dot_bf16 = (flags & 32u) != 0u;
    bool feat_bf16 = (flags & 128u) != 0u;

    ulong d_off = ulong(row) * ulong(hidden);
    float acc = 0.0f;
    for (uint c = tid << 2u; c < hidden; c += tgsz << 2u) {
        float4 dv = mdm_round4(load4(draft, d_off + ulong(c), draft_bf16), feat_bf16 && !draft_bf16);
        float4 pv = load4(proj, ulong(c), proj_bf16);
        acc = fma(dv.x, pv.x, fma(dv.y, pv.y, fma(dv.z, pv.z, fma(dv.w, pv.w, acc))));
    }
    if (rank > 0u) {
        device const uchar *emb = mdm_pick16(
            s, e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15);
        ulong e_off = ulong(p) * ulong(rank);
        ulong p_base = ulong(hidden);
        for (uint c = tid << 2u; c < rank; c += tgsz << 2u) {
            float4 ev = mdm_round4(load4(emb, e_off + ulong(c), emb_bf16), feat_bf16 && !emb_bf16);
            float4 pv = load4(proj, p_base + ulong(c), proj_bf16);
            acc = fma(ev.x, pv.x, fma(ev.y, pv.y, fma(ev.z, pv.z, fma(ev.w, pv.w, acc))));
        }
    }

    threadgroup float sm_sum[MDM_MAX_WARPS];
    float tot = simd_sum(acc);
    uint nwarps = tgsz >> 5u;
    if (nwarps > 1u) {
        uint lane = tid & 31u;
        uint sg = tid >> 5u;
        if (lane == 0u) sm_sum[sg] = tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            tot = simd_sum((lane < nwarps) ? sm_sum[lane] : 0.0f);
        }
    }
    if (tid == 0u) {
        float d = (rows > 1u) ? mdm_round(tot, dot_bf16) : tot;
        float b = load1(bias, 0ul, bias_bf16);
        float prob = 1.0f / (1.0f + exp(-(d + b)));
        mdm_store1(out, ulong(row), out_bf16, prob);
    }
}

// Shared-w2 Markov step GEMV, base add, and peaks.
template <uint PT, bool INT4>
static inline void mdm_step_run(
    device const uchar *emb,
    device const uchar *w2,
    device const uchar *base3,
    device uint *out,
    uint picks,
    uint width,
    uint rank,
    uint n_steps,
    uint step_idx,
    uint parts,
    uint p_tile,
    uint flags,
    threadgroup ushort *sm_x,
    threadgroup float *sm_v,
    threadgroup uint *sm_i,
    uint tg,
    uint tid,
    uint tgsz) {
    uint p_blks = (picks + p_tile - 1u) / p_tile;
    uint part = tg / p_blks;
    uint p_blk = tg % p_blks;
    uint p0 = p_blk * p_tile;
    if (part >= parts || p0 >= picks) return;
    uint p_cnt = min(p_tile, picks - p0);

    uint total = p_cnt * rank;
    if ((flags & 1u) != 0u) {
        device const ulong2 *src =
            (device const ulong2 *)((device const ushort *)emb + ulong(p0) * ulong(rank));
        threadgroup ulong2 *dst = (threadgroup ulong2 *)sm_x;
        uint chunks = total >> 3u;
        for (uint i = tid; i < chunks; i += tgsz) {
            dst[i] = src[i];
        }
    } else {
        device const float *src = (device const float *)emb + ulong(p0) * ulong(rank);
        for (uint i = tid; i < total; i += tgsz) {
            sm_x[i] = to_bf16(src[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint from, to;
    mdm_span(width, parts, part, 0u, from, to);
    MdmStep a = {
        w2, base3, out, p0, p_cnt, part, from, to,
        width, rank, n_steps, step_idx, parts, flags,
    };

    uint nwarps = tgsz >> 5u;

    if (p_cnt <= PT) {
        mdm_step_body<PT, INT4>(a, sm_x, sm_v, sm_i, tid, nwarps);
    } else {
        for (uint off = 0u; off < p_cnt; off += PT) {
            MdmStep sub = a;
            sub.p0 = p0 + off;
            sub.p_cnt = min(PT, p_cnt - off);
            mdm_step_body<PT, INT4>(sub, sm_x + ulong(off) * ulong(rank), sm_v, sm_i, tid, nwarps);
        }
    }
}

#define MDM_STEP_K(NAME, PT, INT4) \
kernel void NAME( \
    device const uchar *emb [[buffer(0)]], \
    device const uchar *w2 [[buffer(1)]], \
    device const uchar *base3 [[buffer(2)]], \
    device uint *out [[buffer(3)]], \
    constant uint &picks [[buffer(4)]], \
    constant uint &width [[buffer(5)]], \
    constant uint &rank [[buffer(6)]], \
    constant uint &n_steps [[buffer(7)]], \
    constant uint &step_idx [[buffer(8)]], \
    constant uint &parts [[buffer(9)]], \
    constant uint &p_tile [[buffer(10)]], \
    constant uint &flags [[buffer(11)]], \
    threadgroup ushort *sm_x [[threadgroup(0)]], \
    uint tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint tgsz [[threads_per_threadgroup]]) { \
    threadgroup float sm_v[MDM_MAX_WARPS]; \
    threadgroup uint sm_i[MDM_MAX_WARPS]; \
    mdm_step_run<PT, INT4>( \
        emb, w2, base3, out, picks, width, rank, n_steps, \
        step_idx, parts, p_tile, flags, sm_x, sm_v, sm_i, tg, tid, tgsz); \
}

MDM_STEP_K(mdm_step_i4_p1, 1u, true)
MDM_STEP_K(mdm_step_i4_p2, 2u, true)
MDM_STEP_K(mdm_step_i4_p4, 4u, true)
MDM_STEP_K(mdm_step_bf_p1, 1u, false)
MDM_STEP_K(mdm_step_bf_p2, 2u, false)
MDM_STEP_K(mdm_step_bf_p4, 4u, false)
