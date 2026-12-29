// Shared state and helpers of the split-K decode attention kernels.

#include <tessera/1/core>
#include "kv_rot.cuh"

using namespace tessera;

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

#ifndef DEC_ROT_OUT
#define DEC_ROT_OUT 0
#endif

namespace {

constexpr u32 DEC_WARPS = 4u;
constexpr u32 DEC_THREADS = DEC_WARPS * TESSERA_LANES;
constexpr u32 DEC_REL_DIM = 16u;
constexpr float DEC_LOG2E = 1.4426950408889634f;

TESSERA_FN float dec_neg_inf() {
    return __uint_as_float(0xff800000u);
}

TESSERA_FN bool dec_live(float v) {
    return (__float_as_uint(v) & 0x7fffffffu) != 0u;
}

TESSERA_FN bool dec_neg_inf_bits(float v) {
    return __float_as_uint(v) == 0xff800000u;
}

#ifndef DEC_FAST_EXP2
#define DEC_FAST_EXP2 1
#endif
TESSERA_FN float dec_exp2(float x) {
#if defined(TESSERA_CUDA)
#if DEC_FAST_EXP2
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
#endif
#else
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
#endif
}

TESSERA_FN u64 dec_kept_row(u32 slot, u32 pos, u32 mode, u32 param,
                            u32 pshift, u32 pmask, const u32* table, bool& is_host) {
    is_host = false;
    if (mode == 0u) return u64(slot) * param + pos;
    if (mode == 1u) return u64(slot) * param + (pos % param);
    u32 entry = table[u64(slot) * param + (pos >> pshift)];
    is_host = (entry >> 30u) != 0u;
    return (u64(entry & 0x3fffffffu) << pshift) | u64(pos & pmask);
}

struct DecArgs {
    const float* q;
    const u8 *k_buf, *v_buf, *k_host, *v_host;
    const u32 *slots, *positions, *page_table;
    const float *sinks, *rel_a;
    const u8* rel_b;
    float* out;
    float scale;
    u32 rows, keys, heads, kv_heads, splits, before, after;
    u32 sink_mode, rel_win, rel_mode, kept_mode, kept_param, page_shift, page_mask, picks, bias_stride;
    const float* slot_bias;
};
TESSERA_FN float dec_slot_bias(const DecArgs& a, u32 slot, u32 t, u32 kvh) {
    if (a.bias_stride == 0u) return 0.0f;
    u64 at = (u64(slot) * u64(a.bias_stride) + u64(t)) * u64(a.kv_heads) + u64(kvh);
#if defined(TESSERA_CUDA)
    return __ldg(a.slot_bias + at) * DEC_LOG2E;
#else
    return a.slot_bias[at] * DEC_LOG2E;
#endif
}

// Writes zero outputs for an empty split.
template <u32 D, u32 NTHREADS = DEC_THREADS>
TESSERA_FN void dec_empty(
    float* out, u32 row, u32 kvh, u32 heads, u32 gqa, u32 splits, u32 sp, u32 tid) {
    for (u32 g = 0u; g < gqa; g++) {
        u64 list = u64(row) * heads + u64(kvh * gqa + g);
        if (splits == 1u) {
            for (u32 d = tid; d < D; d += NTHREADS) {
                out[list * u64(D) + d] = 0.0f;
            }
        } else {
            u64 pbase = (list * splits + sp) * u64(D + 2u);
            if (tid == 0u) {
                out[pbase] = dec_neg_inf();
                out[pbase + 1u] = 0.0f;
            }
            for (u32 d = tid; d < D; d += NTHREADS) {
                out[pbase + 2u + d] = 0.0f;
            }
        }
    }
}

TESSERA_FN void dec_split_span(u32 from, u32 to, u32 splits, u32 sp, u32& k_start, u32& k_end) {
    u32 total_k = (to > from) ? (to - from) : 0u;
    u32 chunk = (total_k + splits - 1u) / splits;
    k_start = from + sp * chunk;
    k_end = (k_start < to) ? ((k_start + chunk < to) ? (k_start + chunk) : to) : k_start;
}

// Key window of one query row.
TESSERA_FN void dec_window(const DecArgs& a, u32 pos, u32& from, u32& to) {
    from = (pos > a.before) ? (pos - a.before) : 0u;
    to = (u64(pos) + u64(a.after) < u64(a.keys)) ? (pos + a.after + 1u) : a.keys;
}

// Valid prefix length in sorted picked key indices.
TESSERA_FN u32 dec_pick_stop(const u32* ids, u32 row, u32 picks, u32 keys) {
    u64 base = u64(row) * picks;
    if (ids[base + (picks - 1u)] < keys) return picks;
    u32 lo = 0u;
    u32 hi = picks;
    for (u32 step = 0u; step < 20u && lo < hi; step++) {
        u32 mid = (lo + hi) >> 1u;
        if (ids[base + mid] < keys) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

#if defined(TESSERA_CUDA) && DEC_ROT_OUT != 0
// Fused split-K merge, KV output WHT, and optional gate.
template <u32 NB>
TESSERA_FN void dec_merge_rot_nb(
    const float* parts, const float* sinks, const void* gate, float* out, u32 list, u32 heads,
    u32 splits, u32 sink_mode, u32 gate_mode, u32 gate_stride, u32 gate_off,
    u32 gate_bf16, u32 lane) {
    constexpr u32 W = NB * 128u;
    u64 stride = u64(W + 2u);
    u64 base = u64(list) * splits * stride;
    float best = dec_neg_inf();
    bool any = false;
    for (u32 s = 0u; s < splits; s++) {
        u64 p = base + u64(s) * stride;
        if (dec_live(parts[p + 1u])) {
            float m = parts[p];
            best = any ? fmaxf(best, m) : m;
            any = true;
        }
    }
    float sk2 = dec_neg_inf();
    bool has_sk = false;
    if (sink_mode > 0u) {
        u64 sat = (sink_mode == 1u) ? u64(list % heads) : u64(list);
        float sk = sinks[sat];
        has_sk = !dec_neg_inf_bits(sk);
        sk2 = sk * DEC_LOG2E;
        if (has_sk) best = any ? fmaxf(best, sk2) : sk2;
    }
    float denom = has_sk ? dec_exp2(sk2 - best) : 0.0f;
    float v[NB][4];
    #pragma unroll
    for (u32 b = 0u; b < NB; b++) {
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[b][i] = 0.0f;
    }
    for (u32 s = 0u; s < splits; s++) {
        u64 p = base + u64(s) * stride;
        float lv = parts[p + 1u];
        if (dec_live(lv)) {
            float sc = dec_exp2(parts[p] - best);
            denom = fmaf(lv, sc, denom);
            #pragma unroll
            for (u32 b = 0u; b < NB; b++) {
                u32 d0 = b * 128u + (lane << 2u);
                #pragma unroll
                for (u32 i = 0u; i < 4u; i++) v[b][i] = fmaf(parts[p + 2u + d0 + i], sc, v[b][i]);
            }
        }
    }
    float inv = (any && dec_live(denom)) ? (1.0f / denom) : 0.0f;
    #pragma unroll
    for (u32 b = 0u; b < NB; b++) {
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[b][i] *= inv;
    }
    kv_rot_red<NB, u32(DEC_ROT_OUT)>(v, lane);
    #pragma unroll
    for (u32 b = 0u; b < NB; b++) {
        u32 d0 = b * 128u + (lane << 2u);
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            float y = v[b][i];
            if (gate_mode > 0u) {
                u64 g_at = u64(list) * gate_stride + gate_off + d0 + i;
                float g = (gate_bf16 != 0u) ? prim::from_bf16(static_cast<const u16*>(gate)[g_at])
                                            : static_cast<const float*>(gate)[g_at];
                if (gate_mode == 2u) g = prim::fast_sigmoid(g);
                y *= g;
            }
            out[u64(list) * W + d0 + i] = y;
        }
    }
}

TESSERA_FN void dec_merge_rot(
    const float* parts, const float* sinks, const void* gate, float* out, u32 list, u32 heads,
    u32 width, u32 splits, u32 sink_mode, u32 gate_mode, u32 gate_stride, u32 gate_off,
    u32 gate_bf16, u32 lane) {
    if (width == 256u) {
        dec_merge_rot_nb<2u>(
            parts, sinks, gate, out, list, heads, splits, sink_mode, gate_mode,
            gate_stride, gate_off, gate_bf16, lane);
    } else {
        dec_merge_rot_nb<1u>(
            parts, sinks, gate, out, list, heads, splits, sink_mode, gate_mode,
            gate_stride, gate_off, gate_bf16, lane);
    }
}
#endif

}  // namespace

#endif
