// Coalesced CUDA multi-Householder Gated DeltaProduct decode kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef CDH_CO_WARPS
#define CDH_CO_WARPS 4
#endif
#ifndef CDH_CO_GROUPS
#define CDH_CO_GROUPS 4
#endif
#define CDH_CO_THREADS (CDH_CO_WARPS * 32)
#define CDH_CO_MAX_GRP (65536 / CDH_CO_THREADS / (CDH_CO_WARPS == 2 ? (CDH_CO_HH == 0 ? 160 : 128) : 80))
#define CDH_CO_RES ((CDH_CO_GROUPS) < CDH_CO_MAX_GRP ? (CDH_CO_GROUPS) : CDH_CO_MAX_GRP)
static_assert(CDH_CO_WARPS == 2 || CDH_CO_WARPS == 4, "CDH_CO_WARPS");

#ifndef CDH_CO_HH
#define CDH_CO_HH 0
#endif
static_assert(CDH_CO_HH == 0 || (CDH_CO_HH >= 2 && CDH_CO_HH <= 4), "CDH_CO_HH");

#ifndef CDH_CO_IO_MASK
#define CDH_CO_IO_MASK 0
#endif
#ifndef CDH_CO_FAST_EXP
#define CDH_CO_FAST_EXP 0
#endif
#ifndef CDH_CO_EVICT
#define CDH_CO_EVICT 0
#endif
#ifndef CDH_CO_LDS4
#define CDH_CO_LDS4 0
#endif

namespace {

constexpr u32 CO_K_SLOTS = (CDH_CO_HH > 0) ? u32(CDH_CO_HH) : 4u;

TESSERA_FN void co_mul4(float4& s, float f) { s.x *= f; s.y *= f; s.z *= f; s.w *= f; }
TESSERA_FN void co_fma4(float4& a, float4 b, float c) {
    a.x = fmaf(b.x, c, a.x); a.y = fmaf(b.y, c, a.y); a.z = fmaf(b.z, c, a.z); a.w = fmaf(b.w, c, a.w);
}
TESSERA_FN float co_wred1(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 8);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16);
}
TESSERA_FN void co_wred4(float4& v) {
    v.x = co_wred1(v.x); v.y = co_wred1(v.y); v.z = co_wred1(v.z); v.w = co_wred1(v.w);
}
template <u32 WARPS> TESSERA_FN float4 co_sum_w(const float4 r[WARPS][8], u32 j) {
    float4 s = r[0][j];
#pragma unroll
    for (u32 w = 1u; w < WARPS; w++) {
        float4 t = r[w][j];
        s.x += t.x; s.y += t.y; s.z += t.z; s.w += t.w;
    }
    return s;
}

template <u32 WARPS, u32 K_SLOTS, bool COMMIT> struct alignas(16) CoSmem;
template <u32 WARPS, u32 K_SLOTS> struct alignas(16) CoSmem<WARPS, K_SLOTS, false> {
    float4 red_a[2][WARPS][8], red_o[WARPS][8];
    float k[K_SLOTS][128], q[128];
};
template <u32 WARPS, u32 K_SLOTS> struct alignas(16) CoSmem<WARPS, K_SLOTS, true> {
    float4 red_a[2][WARPS][8];
    float k[K_SLOTS][128];
};
static_assert(
    sizeof(CoSmem<CDH_CO_WARPS, CO_K_SLOTS, false>) == 384u * CDH_CO_WARPS + (CO_K_SLOTS + 1u) * 512u &&
        sizeof(CoSmem<CDH_CO_WARPS, CO_K_SLOTS, true>) == 256u * CDH_CO_WARPS + CO_K_SLOTS * 512u,
    "CoSmem size");

template <bool BF16> struct CoIo {
    static TESSERA_FN float ld1(const float* p, u64 idx) {
        return BF16 ? prim::from_bf16(reinterpret_cast<const u16*>(p)[idx]) : p[idx];
    }
    static TESSERA_FN float2 ld2(const float* p, u64 idx) {
        if constexpr (!BF16) return *reinterpret_cast<const float2*>(p + idx);
        u32 bits = *reinterpret_cast<const u32*>(reinterpret_cast<const u16*>(p) + idx);
        return make_float2(__uint_as_float(bits << 16u), __uint_as_float(bits & 0xFFFF0000u));
    }
    static TESSERA_FN float4 ld4(const float* p, u64 idx) {
        if constexpr (!BF16) return *reinterpret_cast<const float4*>(p + idx);
        uint2 bits = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + idx);
        return make_float4(__uint_as_float(bits.x << 16u), __uint_as_float(bits.x & 0xFFFF0000u),
                           __uint_as_float(bits.y << 16u), __uint_as_float(bits.y & 0xFFFF0000u));
    }
    static TESSERA_FN void st4(float* p, u64 idx, float4 v) {
        if constexpr (BF16) {
            *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(p) + idx) =
                make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
        } else {
            *reinterpret_cast<float4*>(p + idx) = v;
        }
    }
};

struct StateStream {
    u64 policy = 0ull;
    TESSERA_FN StateStream() {
#if CDH_CO_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
#endif
    }
    TESSERA_FN float4 fetch(const float* src) const {
        float4 dst;
#if CDH_CO_EVICT == 2 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
            : "=f"(dst.x), "=f"(dst.y), "=f"(dst.z), "=f"(dst.w) : "l"(src), "l"(policy));
#elif CDH_CO_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("ld.global.L1::no_allocate.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
            : "=f"(dst.x), "=f"(dst.y), "=f"(dst.z), "=f"(dst.w) : "l"(src), "l"(policy));
#else
        dst = *reinterpret_cast<const float4*>(src);
#endif
        return dst;
    }
    TESSERA_FN void commit(float* dst, float4 val) const {
#if CDH_CO_EVICT && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("st.global.L1::no_allocate.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
            :: "l"(dst), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w), "l"(policy));
#else
        *reinterpret_cast<float4*>(dst) = val;
#endif
    }
};

struct ActiveSlot {
    u32 slot, mask, pos_lane, base;
};

TESSERA_FN bool co_nth_bit(u32 bits, u32 n, u32& lane_out) {
    if (n >= u32(__popc(bits))) return false;
    while (n-- > 0u) bits &= bits - 1u;
    lane_out = u32(__ffs(bits) - 1);
    return true;
}

// Selects unique active slot `rank` and its first row mask.
TESSERA_FN bool co_pick_slot(
    const u32* slots, const u32* positions, u32 rows, u32 seqs, u32 rank, u32 lane, ActiveSlot& out) {
    if (rows == 1u) {
        u32 s0 = slots[0];
        if (rank != 0u || s0 >= seqs) return false;
        out = {s0, 1u, positions[0], 0u};
        return true;
    }
    if (rows <= 32u) {
        u32 sl = (lane < rows) ? slots[lane] : 0xFFFFFFFFu;
        u32 same = __match_any_sync(0xFFFFFFFFu, sl);
        u32 uniq = __ballot_sync(0xFFFFFFFFu, lane < rows && sl < seqs && (same & ((1u << lane) - 1u)) == 0u);
        u32 pick = 0u;
        if (!co_nth_bit(uniq, rank, pick)) return false;
        out = {__shfl_sync(0xFFFFFFFFu, sl, pick), __shfl_sync(0xFFFFFFFFu, same, pick),
               (lane < rows) ? positions[lane] : 0u, 0u};
        return true;
    }
    u32 target = rank, start_b = 0u;
    if (seqs > rows) {
        u32 left = rank;
        bool found = false;
        for (u32 b = 0u; b < rows && !found; b += 32u) {
            u32 r = b + lane, sl = (r < rows) ? slots[r] : 0xFFFFFFFFu;
            bool fresh = (r < rows) && (sl < seqs);
            if (fresh) {
                for (u32 i = 0u; i < b; i++) {
                    if (slots[i] == sl) { fresh = false; break; }
                }
            }
            u32 same = __match_any_sync(0xFFFFFFFFu, sl);
            u32 uniq = __ballot_sync(0xFFFFFFFFu, fresh && (same & ((1u << lane) - 1u)) == 0u);
            u32 pick = 0u;
            if (co_nth_bit(uniq, left, pick)) {
                target = __shfl_sync(0xFFFFFFFFu, sl, pick);
                start_b = b;
                found = true;
            } else {
                left -= u32(__popc(uniq));
            }
        }
        if (!found) return false;
    } else if (rank >= seqs) {
        return false;
    }
    for (u32 b = start_b; b < rows; b += 32u) {
        u32 r = b + lane;
        u32 mask = __ballot_sync(0xFFFFFFFFu, r < rows && slots[r] == target);
        if (mask != 0u) {
            out = {target, mask, (r < rows) ? positions[r] : 0u, b};
            return true;
        }
    }
    return false;
}

template <u32 WARPS, u32 K_SLOTS, bool COMMIT, bool BF_Q, bool BF_K>
TESSERA_FN void co_load_kq(
    CoSmem<WARPS, K_SLOTS, COMMIT>& sm, const float* __restrict__ q, const float* __restrict__ k,
    u64 q_base, u64 k_base, u32 chunk, bool load_q, u32 tid) {
    if constexpr (WARPS == 4u) {
#pragma unroll
        for (u32 s = 0u; s < K_SLOTS; s++)
            if (s < chunk) sm.k[s][tid] = CoIo<BF_K>::ld1(k, (k_base + u64(s)) * 128ull + u64(tid));
        if constexpr (!COMMIT) if (load_q) sm.q[tid] = CoIo<BF_Q>::ld1(q, q_base + u64(tid));
    } else {
        u32 d2 = tid << 1u;
#pragma unroll
        for (u32 s = 0u; s < K_SLOTS; s++)
            if (s < chunk)
                *reinterpret_cast<float2*>(&sm.k[s][d2]) = CoIo<BF_K>::ld2(k, (k_base + u64(s)) * 128ull + u64(d2));
        if constexpr (!COMMIT) if (load_q) *reinterpret_cast<float2*>(&sm.q[d2]) = CoIo<BF_Q>::ld2(q, q_base + u64(d2));
    }
}

template <u32 WARPS, u32 K_SLOTS, bool COMMIT, bool BF_V, bool BF_B, bool FADE, bool READ_Q>
TESSERA_FN void co_step(
    CoSmem<WARPS, K_SLOTS, COMMIT>& sm, float4 st[32u / WARPS], const float* __restrict__ v,
    const float* __restrict__ rate, u64 step_idx, u32 k_slot, u32 pp, u32 sg, u32 i_sub, u32 j_sub,
    u32 i_base, u32 j_col, u32 width, float fade) {
    constexpr u32 I_PER = 32u / WARPS;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if CDH_CO_LDS4
#pragma unroll
    for (u32 u = 0u; u < I_PER; u += 4u) {
        float4 kv = *reinterpret_cast<const float4*>(&sm.k[k_slot][i_base + u]);
        if constexpr (FADE) {
            co_mul4(st[u], fade); co_mul4(st[u + 1u], fade);
            co_mul4(st[u + 2u], fade); co_mul4(st[u + 3u], fade);
        }
        co_fma4(acc, st[u], kv.x); co_fma4(acc, st[u + 1u], kv.y);
        co_fma4(acc, st[u + 2u], kv.z); co_fma4(acc, st[u + 3u], kv.w);
    }
#else
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) {
        if constexpr (FADE) co_mul4(st[u], fade);
        co_fma4(acc, st[u], sm.k[k_slot][i_base + u]);
    }
#endif
    co_wred4(acc);
    if (i_sub == 0u) sm.red_a[pp][sg][j_sub] = acc;
    __syncthreads();
    float4 a = co_sum_w<WARPS>(sm.red_a[pp], j_sub);
    float4 vin = CoIo<BF_V>::ld4(v, step_idx * u64(width) + u64(j_col));
    float beta = CoIo<BF_B>::ld1(rate, step_idx);
    float4 c = make_float4((vin.x - a.x) * beta, (vin.y - a.y) * beta, (vin.z - a.z) * beta, (vin.w - a.w) * beta);
    // Reload sm.k after sync to keep registers low.
    u32 ib2 = i_base;
    asm("" : "+r"(ib2));
    if constexpr (!COMMIT && READ_Q) {
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if CDH_CO_LDS4
#pragma unroll
        for (u32 u = 0u; u < I_PER; u += 4u) {
            float4 kv = *reinterpret_cast<const float4*>(&sm.k[k_slot][ib2 + u]);
            float4 qv = *reinterpret_cast<const float4*>(&sm.q[i_base + u]);
            co_fma4(st[u], c, kv.x); co_fma4(st[u + 1u], c, kv.y);
            co_fma4(st[u + 2u], c, kv.z); co_fma4(st[u + 3u], c, kv.w);
            co_fma4(o, st[u], qv.x); co_fma4(o, st[u + 1u], qv.y);
            co_fma4(o, st[u + 2u], qv.z); co_fma4(o, st[u + 3u], qv.w);
        }
#else
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) {
            co_fma4(st[u], c, sm.k[k_slot][ib2 + u]);
            co_fma4(o, st[u], sm.q[i_base + u]);
        }
#endif
        co_wred4(o);
        if (i_sub == 0u) sm.red_o[sg][j_sub] = o;
        __syncthreads();
    } else {
#if CDH_CO_LDS4
#pragma unroll
        for (u32 u = 0u; u < I_PER; u += 4u) {
            float4 kv = *reinterpret_cast<const float4*>(&sm.k[k_slot][ib2 + u]);
            co_fma4(st[u], c, kv.x); co_fma4(st[u + 1u], c, kv.y);
            co_fma4(st[u + 2u], c, kv.z); co_fma4(st[u + 3u], c, kv.w);
        }
#else
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) co_fma4(st[u], c, sm.k[k_slot][ib2 + u]);
#endif
    }
}

template <u32 STEP, u32 END, u32 WARPS, u32 K_SLOTS, bool COMMIT, bool BF_V, bool BF_B>
TESSERA_FN void co_unroll(
    CoSmem<WARPS, K_SLOTS, COMMIT>& sm, float4 st[32u / WARPS], const float* __restrict__ v,
    const float* __restrict__ rate, u64 h_base, u32 sg, u32 i_sub, u32 j_sub,
    u32 i_base, u32 j_col, u32 width, float fade) {
    co_step<WARPS, K_SLOTS, COMMIT, BF_V, BF_B, STEP == 0u, !COMMIT && (STEP + 1u == END)>(
        sm, st, v, rate, h_base + u64(STEP), STEP, STEP & 1u, sg, i_sub, j_sub, i_base, j_col, width,
        STEP == 0u ? fade : 1.0f);
    if constexpr (STEP + 1u < END)
        co_unroll<STEP + 1u, END, WARPS, K_SLOTS, COMMIT, BF_V, BF_B>(
            sm, st, v, rate, h_base, sg, i_sub, j_sub, i_base, j_col, width, fade);
}

template <u32 WARPS, u32 FIXED_HH, bool COMMIT, u32 IO_MASK>
TESSERA_FN void co_run(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, float* __restrict__ out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    constexpr u32 DK = 128u, I_PER = 32u / WARPS, K_SLOTS = (FIXED_HH > 0u) ? FIXED_HH : 4u;
    constexpr bool BF_Q = (IO_MASK & 1u) != 0u, BF_K = (IO_MASK & 2u) != 0u, BF_V = (IO_MASK & 4u) != 0u;
    constexpr bool BF_DEC = (IO_MASK & 8u) != 0u, BF_B = (IO_MASK & 16u) != 0u, BF_OUT = (IO_MASK & 32u) != 0u;
    if (rows == 0u) return;
    u32 j_tiles = width >> 5u;
    if (j_tiles == 0u) return;
    u32 tmp = blockIdx.x, j_tile = tmp % j_tiles;
    tmp /= j_tiles;
    u32 h = tmp % heads, rank = tmp / heads, tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u;
    u32 j_sub = lane & 7u, i_sub = lane >> 3u, i_part = (sg << 2u) | i_sub;
    u32 i_base = i_part * I_PER, j_col = (j_tile << 5u) + (j_sub << 2u);
    u32 kh = h / (heads / kv_heads), hh = (FIXED_HH > 0u) ? FIXED_HH : (store >> 8u);
    StateStream stream;
    TESSERA_PDL_WAIT();
    ActiveSlot act;
    if (!co_pick_slot(slots, positions, rows, seqs, rank, lane, act)) return;
    u32 s = act.slot, m = act.mask, pos_lane = act.pos_lane, base = act.base;
    __shared__ CoSmem<WARPS, K_SLOTS, COMMIT> sm;
    if constexpr (COMMIT) { (void)q; (void)out; (void)scale; }
    u32 pos0 = __shfl_sync(0xFFFFFFFFu, pos_lane, u32(__ffs(m) - 1));
    u64 st_off = ((u64(s) * u64(heads) + u64(h)) * u64(DK) + u64(i_base)) * u64(width) + u64(j_col);
    float4 st[I_PER];
    if (pos0 == 0u) {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) st[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) st[u] = stream.fetch(state + st_off + u64(u) * u64(width));
    }
    bool seen = false;
    u32 prev = 0u;
    for (;;) {
        while (m != 0u) {
            u32 off_r = u32(__ffs(m) - 1);
            m &= (m - 1u);
            u32 r = base + off_r, pos = __shfl_sync(0xFFFFFFFFu, pos_lane, off_r);
            if (seen && pos == 0u && prev != 0u) {
#pragma unroll
                for (u32 u = 0u; u < I_PER; u++) st[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if (!seen || pos != prev) {
                if constexpr (COMMIT) if (seen) __syncthreads();
                u64 q_base = (u64(r) * u64(kv_heads) + u64(kh)) * u64(DK);
                u64 k_base = (u64(r) * u64(kv_heads) + u64(kh)) * u64(hh);
                u64 rh = u64(r) * u64(heads) + u64(h), h_base = rh * u64(hh);
                float dec = CoIo<BF_DEC>::ld1(decay, rh);
#if CDH_CO_FAST_EXP
                float fade = __expf(dec);
#else
                float fade = expf(dec);
#endif
                if constexpr (FIXED_HH > 0u) {
                    co_load_kq<WARPS, K_SLOTS, COMMIT, BF_Q, BF_K>(sm, q, k, q_base, k_base, FIXED_HH, true, tid);
                    __syncthreads();
                    co_unroll<0u, FIXED_HH, WARPS, K_SLOTS, COMMIT, BF_V, BF_B>(
                        sm, st, v, rate, h_base, sg, i_sub, j_sub, i_base, j_col, width, fade);
                } else {
                    for (u32 sb = 0u; sb < hh; sb += 4u) {
                        if (sb > 0u) __syncthreads();
                        u32 chunk = (hh - sb < 4u) ? (hh - sb) : 4u;
                        co_load_kq<WARPS, K_SLOTS, COMMIT, BF_Q, BF_K>(
                            sm, q, k, q_base, k_base + u64(sb), chunk, sb + chunk == hh, tid);
                        __syncthreads();
                        for (u32 cs = 0u; cs < chunk; cs++) {
                            u64 si = h_base + u64(sb + cs);
                            if (sb == 0u && cs == 0u)
                                co_step<WARPS, K_SLOTS, COMMIT, BF_V, BF_B, true, false>(
                                    sm, st, v, rate, si, cs, cs & 1u, sg, i_sub, j_sub, i_base, j_col, width, fade);
                            else if (!COMMIT && sb + cs + 1u == hh)
                                co_step<WARPS, K_SLOTS, COMMIT, BF_V, BF_B, false, true>(
                                    sm, st, v, rate, si, cs, cs & 1u, sg, i_sub, j_sub, i_base, j_col, width, 1.0f);
                            else
                                co_step<WARPS, K_SLOTS, COMMIT, BF_V, BF_B, false, false>(
                                    sm, st, v, rate, si, cs, cs & 1u, sg, i_sub, j_sub, i_base, j_col, width, 1.0f);
                        }
                    }
                }
                prev = pos; seen = true;
            }
            if constexpr (!COMMIT) {
                if (i_part == 0u) {
                    float4 y = co_sum_w<WARPS>(sm.red_o, j_sub);
                    co_mul4(y, scale);
                    CoIo<BF_OUT>::st4(out, (u64(r) * u64(heads) + u64(h)) * u64(width) + u64(j_col), y);
                }
            }
        }
        base += 32u;
        if (base >= rows) break;
        u32 rl = base + lane;
        m = __ballot_sync(0xFFFFFFFFu, rl < rows && slots[rl] == s);
        if (m != 0u) pos_lane = (rl < rows) ? positions[rl] : 0u;
    }
    TESSERA_PDL_GO();
    if (COMMIT || (store & 1u) != 0u) {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) stream.commit(keep + st_off + u64(u) * u64(width), st[u]);
    }
}

}  // namespace

#define CO_ENTRY(SYM, COMMIT)                                                                     \
    extern "C" __global__ __launch_bounds__(CDH_CO_THREADS, CDH_CO_RES) void SYM(                 \
        const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,    \
        const float* __restrict__ g, const float* __restrict__ b,                                 \
        const u32* __restrict__ sl, const u32* __restrict__ pos,                                  \
        const float* st, float* __restrict__ y, float* keep,                                      \
        float sc, u32 nseq, u32 nh, u32 nkv, u32 dv, u32 nr, u32 flags) {                         \
        co_run<CDH_CO_WARPS, CDH_CO_HH, COMMIT, CDH_CO_IO_MASK>(                                  \
            q, k, v, g, b, sl, pos, st, y, keep, sc, nseq, nh, nkv, dv, nr, flags);               \
    }

#if CDH_CO_WARPS == 2
#if CDH_CO_IO_MASK != 0
CO_ENTRY(cuda_delta_hh_co128_w2_bf16, false)
CO_ENTRY(cuda_delta_hh_co128_w2_commit_bf16, true)
#else
CO_ENTRY(cuda_delta_hh_co128_w2, false)
CO_ENTRY(cuda_delta_hh_co128_w2_commit, true)
#endif
#else
#if CDH_CO_IO_MASK != 0
CO_ENTRY(cuda_delta_hh_co128_bf16, false)
CO_ENTRY(cuda_delta_hh_co128_commit_bf16, true)
#else
CO_ENTRY(cuda_delta_hh_co128, false)
CO_ENTRY(cuda_delta_hh_co128_commit, true)
#endif
#endif

#endif  // defined(TESSERA_CUDA)
