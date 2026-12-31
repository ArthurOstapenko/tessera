// Fused multi-stream wide-residual CUDA and ROCm kernels.

#include <tessera/1/core>
#include <tessera/1/whole>

using namespace tessera;

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

#if !defined(WR_THREADS)
#define WR_THREADS 256u
#endif

#if !defined(WR_CACHE_SLOTS)
#define WR_CACHE_SLOTS 3u
#endif

#if !defined(WR_STREAM)
#define WR_STREAM 0u
#endif

#if !defined(WR_VEC)
#if defined(TESSERA_CUDA)
#define WR_VEC 8u
#else
#define WR_VEC 4u
#endif
#endif

#if defined(TESSERA_CUDA)
#define WR_REG_CACHE (WR_CACHE_SLOTS == 1u || (WR_VEC == 4u && WR_CACHE_SLOTS == 2u))
#else
#define WR_REG_CACHE 0
#endif

constexpr u32 WR_MAX_STREAMS = 8u;
constexpr u32 WR_VEC_SHIFT = (WR_VEC == 8u) ? 3u : 2u;

namespace {

TESSERA_FN const void* wr_row_cptr(const void* p, u64 elems, bool bf16) {
    return bf16 ? static_cast<const void*>(static_cast<const u16*>(p) + elems)
                : static_cast<const void*>(static_cast<const float*>(p) + elems);
}

TESSERA_FN void* wr_row_ptr(void* p, u64 elems, bool bf16) {
    return bf16 ? static_cast<void*>(static_cast<u16*>(p) + elems)
                : static_cast<void*>(static_cast<float*>(p) + elems);
}

TESSERA_FN float wr_scalar(const void* p, u32 idx, bool bf16) {
    return bf16 ? prim::from_bf16(static_cast<const u16*>(p)[idx])
                : static_cast<const float*>(p)[idx];
}

TESSERA_FN float4 wr_unpack4(uint2 v) {
    return make_float4(
        __uint_as_float(v.x << 16u), __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float(v.y << 16u), __uint_as_float(v.y & 0xFFFF0000u)
    );
}

template <typename V, typename Elem, bool Stream = false>
TESSERA_FN V wr_ld(const void* p, u64 off) {
    const V* q = reinterpret_cast<const V*>(static_cast<const Elem*>(p) + off);
#if defined(TESSERA_CUDA) && (WR_STREAM > 0)
    if constexpr (Stream) return __ldcs(q);
#endif
    return *q;
}

template <typename V, typename Elem>
TESSERA_FN V wr_ldg(const void* p, u64 off) {
    const V* q = reinterpret_cast<const V*>(static_cast<const Elem*>(p) + off);
#if defined(TESSERA_CUDA)
    return __ldg(q);
#else
    return *q;
#endif
}

template <bool Stream = false>
TESSERA_FN float4 wr_load4(const void* p, u64 off, bool bf16) {
    return bf16 ? wr_unpack4(wr_ld<uint2, u16, Stream>(p, off)) : wr_ld<float4, float, Stream>(p, off);
}

TESSERA_FN float4 wr_load4_ro(const void* p, u64 off, bool bf16) {
    return bf16 ? wr_unpack4(wr_ldg<uint2, u16>(p, off)) : wr_ldg<float4, float>(p, off);
}

template <typename V, typename Elem, bool Stream = false>
TESSERA_FN void wr_st(void* p, u64 off, V v) {
    V* q = reinterpret_cast<V*>(static_cast<Elem*>(p) + off);
#if defined(TESSERA_CUDA) && (WR_STREAM > 0)
    if constexpr (Stream) {
        if constexpr (sizeof(V) == 16 && sizeof(Elem) == 4) {
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(q), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
        } else if constexpr (sizeof(V) == 16) {
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(q), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        } else {
            asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                         :: "l"(q), "r"(v.x), "r"(v.y) : "memory");
        }
        return;
    }
#endif
    *q = v;
}

template <bool Stream = false>
TESSERA_FN void wr_store4(void* p, u64 off, float4 v, bool bf16) {
    if (bf16) {
        wr_st<uint2, u16, Stream>(
            p, off, make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w))
        );
    } else {
        wr_st<float4, float, Stream>(p, off, v);
    }
}

TESSERA_FN float wr_sig(float z) {
    return 1.0f / (1.0f + __expf(-z));
}

TESSERA_FN float4 wr_fma4(float4 a, float s, float4 b) {
    return make_float4(fmaf(a.x, s, b.x), fmaf(a.y, s, b.y), fmaf(a.z, s, b.z), fmaf(a.w, s, b.w));
}

TESSERA_FN float4 wr_scale4(float4 v, float inv, float4 g) {
    return make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
}

TESSERA_FN float wr_sq4(float4 v) {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

#if WR_VEC == 8u
struct WrVec {
    float4 lo;
    float4 hi;
};

TESSERA_FN WrVec wr_zero() {
    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return {z, z};
}

TESSERA_FN float wr_sq(WrVec v) {
    return wr_sq4(v.lo) + wr_sq4(v.hi);
}

TESSERA_FN WrVec wr_fma(WrVec a, float s, WrVec b) {
    return {wr_fma4(a.lo, s, b.lo), wr_fma4(a.hi, s, b.hi)};
}

template <bool Stream = false>
TESSERA_FN WrVec wr_load(const void* p, u64 off, bool bf16) {
    if (bf16) {
        uint4 r = wr_ld<uint4, u16, Stream>(p, off);
        return {wr_unpack4(make_uint2(r.x, r.y)), wr_unpack4(make_uint2(r.z, r.w))};
    }
    return {wr_ld<float4, float, Stream>(p, off), wr_ld<float4, float, Stream>(p, off + 4u)};
}

TESSERA_FN WrVec wr_load_ro(const void* p, u64 off, bool bf16) {
    if (bf16) {
        uint4 r = wr_ldg<uint4, u16>(p, off);
        return {wr_unpack4(make_uint2(r.x, r.y)), wr_unpack4(make_uint2(r.z, r.w))};
    }
    return {wr_ldg<float4, float>(p, off), wr_ldg<float4, float>(p, off + 4u)};
}

template <bool Stream = false>
TESSERA_FN void wr_store(void* p, u64 off, WrVec v, bool bf16) {
    if (bf16) {
        uint4 pk = make_uint4(
            prim::to_bf16x2(v.lo.x, v.lo.y),
            prim::to_bf16x2(v.lo.z, v.lo.w),
            prim::to_bf16x2(v.hi.x, v.hi.y),
            prim::to_bf16x2(v.hi.z, v.hi.w)
        );
        wr_st<uint4, u16, Stream>(p, off, pk);
    } else {
        wr_st<float4, float, Stream>(p, off, v.lo);
        wr_st<float4, float, Stream>(p, off + 4u, v.hi);
    }
}
#else
using WrVec = float4;

TESSERA_FN WrVec wr_zero() {
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

TESSERA_FN float wr_sq(WrVec v) {
    return wr_sq4(v);
}

TESSERA_FN WrVec wr_fma(WrVec a, float s, WrVec b) {
    return wr_fma4(a, s, b);
}

template <bool Stream = false>
TESSERA_FN WrVec wr_load(const void* p, u64 off, bool bf16) {
    return wr_load4<Stream>(p, off, bf16);
}

TESSERA_FN WrVec wr_load_ro(const void* p, u64 off, bool bf16) {
    return wr_load4_ro(p, off, bf16);
}

template <bool Stream = false>
TESSERA_FN void wr_store(void* p, u64 off, WrVec v, bool bf16) {
    wr_store4<Stream>(p, off, v, bf16);
}
#endif

TESSERA_FN void wr_load_read_smem(
    const void* logit, u32 n, bool bf16, float* sm_rw
) {
    if (threadIdx.x < n) {
        sm_rw[threadIdx.x] = wr_sig(wr_scalar(logit, threadIdx.x, bf16));
    }
}

TESSERA_FN void wr_load_write_smem(
    const void* w_logit, const void* r_logit, u32 n, float w_scale, float max_forget,
    bool wb, bool rb, float* sm_ww, float* sm_ret
) {
    if (threadIdx.x < n) {
        u32 s = threadIdx.x;
        sm_ww[s] = w_scale * wr_sig(wr_scalar(w_logit, s, wb));
        sm_ret[s] = 1.0f - max_forget * wr_sig(-wr_scalar(r_logit, s, rb));
    }
}

struct WrDual {
    WrVec a;
    WrVec b;
};

#if WR_VEC == 8u
template <bool HasRead, bool Dual>
TESSERA_FN u32 wr_bf16_pair(
    u32 uw, u32 sw, float ws, float rs, bool emit, float ra, float rb,
    float& a0, float& a1, float& b0, float& b1
) {
    float n0 = fmaf(__uint_as_float(sw << 16u), rs, __uint_as_float(uw << 16u) * ws);
    float n1 = fmaf(__uint_as_float(sw & 0xFFFF0000u), rs, __uint_as_float(uw & 0xFFFF0000u) * ws);
    u32 pk = 0u;
    if (emit) {
        pk = prim::to_bf16x2(n0, n1);
        n0 = __uint_as_float(pk << 16u);
        n1 = __uint_as_float(pk & 0xFFFF0000u);
    }
    if constexpr (HasRead) {
        a0 = fmaf(n0, ra, a0);
        a1 = fmaf(n1, ra, a1);
        if constexpr (Dual) {
            b0 = fmaf(n0, rb, b0);
            b1 = fmaf(n1, rb, b1);
        }
    }
    return pk;
}

template <bool HasRead, bool Dual>
TESSERA_FN void wr_bf16_apply(
    uint4 u, uint4 st, u16* dst, u32 off, bool emit,
    float ws, float rs, float ra, float rb, WrVec& a, WrVec& b
) {
    u32 p0 = wr_bf16_pair<HasRead, Dual>(u.x, st.x, ws, rs, emit, ra, rb, a.lo.x, a.lo.y, b.lo.x, b.lo.y);
    u32 p1 = wr_bf16_pair<HasRead, Dual>(u.y, st.y, ws, rs, emit, ra, rb, a.lo.z, a.lo.w, b.lo.z, b.lo.w);
    u32 p2 = wr_bf16_pair<HasRead, Dual>(u.z, st.z, ws, rs, emit, ra, rb, a.hi.x, a.hi.y, b.hi.x, b.hi.y);
    u32 p3 = wr_bf16_pair<HasRead, Dual>(u.w, st.w, ws, rs, emit, ra, rb, a.hi.z, a.hi.w, b.hi.z, b.hi.w);
    if (emit) wr_st<uint4, u16, true>(dst, u64(off), make_uint4(p0, p1, p2, p3));
}

template <bool Dual>
TESSERA_FN void wr_bf16_acc(uint4 st, float ra, float rb, WrVec& a, WrVec& b) {
    WrVec v = {wr_unpack4(make_uint2(st.x, st.y)), wr_unpack4(make_uint2(st.z, st.w))};
    a = wr_fma(v, ra, a);
    if constexpr (Dual) b = wr_fma(v, rb, b);
}
#else
template <bool HasRead, bool Dual>
TESSERA_FN void wr_f32_apply(
    float4 u, float4 st, void* dst, u64 off, bool emit,
    float ws, float rs, float ra, float rb, float4& a, float4& b
) {
    float4 ns = make_float4(
        fmaf(st.x, rs, u.x * ws), fmaf(st.y, rs, u.y * ws),
        fmaf(st.z, rs, u.z * ws), fmaf(st.w, rs, u.w * ws)
    );
    if (emit) wr_st<float4, float, true>(dst, off, ns);
    if constexpr (HasRead) a = wr_fma4(ns, ra, a);
    if constexpr (Dual) b = wr_fma4(ns, rb, b);
}
#endif

template <bool Dual, bool FastS3 = true>
TESSERA_FN WrDual wr_mix_streams(
    const void* s_row, u32 off, u32 dim, u32 s_cnt,
    bool sb, const float* rwa, const float* rwb
) {
    WrVec acc_a = wr_zero();
    WrVec acc_b = wr_zero();
#if WR_VEC == 8u
    if (sb) {
        if constexpr (FastS3) {
            if (s_cnt == 3u) {
                u64 o0 = u64(off), o1 = o0 + u64(dim), o2 = o0 + 2ull * u64(dim);
                uint4 s0 = wr_ld<uint4, u16, true>(s_row, o0);
                uint4 s1 = wr_ld<uint4, u16, true>(s_row, o1);
                uint4 s2 = wr_ld<uint4, u16, true>(s_row, o2);
                wr_bf16_acc<Dual>(s0, rwa[0], Dual ? rwb[0] : 0.0f, acc_a, acc_b);
                wr_bf16_acc<Dual>(s1, rwa[1], Dual ? rwb[1] : 0.0f, acc_a, acc_b);
                wr_bf16_acc<Dual>(s2, rwa[2], Dual ? rwb[2] : 0.0f, acc_a, acc_b);
                return {acc_a, acc_b};
            }
        }
        u64 so = u64(off);
#pragma unroll 1
        for (u32 s = 0u; s < s_cnt; s++, so += u64(dim)) {
            uint4 st = wr_ld<uint4, u16, true>(s_row, so);
            wr_bf16_acc<Dual>(st, rwa[s], Dual ? rwb[s] : 0.0f, acc_a, acc_b);
        }
        return {acc_a, acc_b};
    }
#else
    if constexpr (FastS3) {
        if (!sb && s_cnt == 3u) {
            u64 o0 = u64(off), o1 = o0 + u64(dim), o2 = o0 + 2ull * u64(dim);
            float4 s0 = wr_ld<float4, float, true>(s_row, o0);
            float4 s1 = wr_ld<float4, float, true>(s_row, o1);
            float4 s2 = wr_ld<float4, float, true>(s_row, o2);
            acc_a = wr_fma4(s2, rwa[2], wr_fma4(s1, rwa[1], wr_fma4(s0, rwa[0], acc_a)));
            if constexpr (Dual) {
                acc_b = wr_fma4(s2, rwb[2], wr_fma4(s1, rwb[1], wr_fma4(s0, rwb[0], acc_b)));
            }
            return {acc_a, acc_b};
        }
    }
#endif
    u64 so = u64(off);
#pragma unroll 1
    for (u32 s = 0u; s < s_cnt; s++, so += u64(dim)) {
        WrVec v = wr_load<true>(s_row, so, sb);
        acc_a = wr_fma(v, rwa[s], acc_a);
        if constexpr (Dual) acc_b = wr_fma(v, rwb[s], acc_b);
    }
    return {acc_a, acc_b};
}

template <bool HasRead, bool Dual>
TESSERA_FN void wr_step4_gen(
    const void* s_row, const void* u_row, void* so_row,
    u32 off, u32 dim, u32 s_cnt, bool sb, bool ub, bool sob, bool emit_out,
    const float* ww, const float* ret, const float* rwa, const float* rwb,
    float4& acc_a, float4& acc_b
) {
    float4 u = wr_load4<true>(u_row, u64(off), ub);
    u64 so = u64(off);
#pragma unroll 1
    for (u32 s = 0u; s < s_cnt; s++, so += u64(dim)) {
        float4 st = wr_load4<true>(s_row, so, sb);
        float ws = ww[s];
        float rs = ret[s];
        float4 ns = make_float4(
            fmaf(st.x, rs, u.x * ws), fmaf(st.y, rs, u.y * ws),
            fmaf(st.z, rs, u.z * ws), fmaf(st.w, rs, u.w * ws)
        );
        if (emit_out) {
            if (sob) {
                uint2 pk = make_uint2(prim::to_bf16x2(ns.x, ns.y), prim::to_bf16x2(ns.z, ns.w));
                wr_st<uint2, u16, true>(so_row, so, pk);
                ns = wr_unpack4(pk);
            } else {
                wr_st<float4, float, true>(so_row, so, ns);
            }
        }
        if constexpr (HasRead) acc_a = wr_fma4(ns, rwa[s], acc_a);
        if constexpr (Dual) acc_b = wr_fma4(ns, rwb[s], acc_b);
    }
}

template <bool HasRead, bool Dual, bool FastS3 = true>
TESSERA_FN WrDual wr_step_write(
    const void* s_row, const void* u_row, void* so_row,
    u32 off, u32 dim, u32 s_cnt, bool sb, bool ub, bool sob, bool emit_out,
    const float* ww, const float* ret, const float* rwa, const float* rwb
) {
    WrVec acc_a = wr_zero();
    WrVec acc_b = wr_zero();
#if WR_VEC == 8u
    if (sb && ub && (!emit_out || sob)) {
        const u16* sp = static_cast<const u16*>(s_row);
        u16* sop = static_cast<u16*>(so_row);
        uint4 u_raw = wr_ld<uint4, u16, true>(u_row, u64(off));
        if constexpr (FastS3) {
            if (s_cnt == 3u) {
                // Issue all stream loads before any store.
                uint4 s0 = wr_ld<uint4, u16, true>(sp, u64(off));
                uint4 s1 = wr_ld<uint4, u16, true>(sp + dim, u64(off));
                uint4 s2 = wr_ld<uint4, u16, true>((sp + dim) + dim, u64(off));
                wr_bf16_apply<HasRead, Dual>(
                    u_raw, s0, sop, off, emit_out, ww[0], ret[0],
                    HasRead ? rwa[0] : 0.0f, Dual ? rwb[0] : 0.0f, acc_a, acc_b
                );
                wr_bf16_apply<HasRead, Dual>(
                    u_raw, s1, sop + dim, off, emit_out, ww[1], ret[1],
                    HasRead ? rwa[1] : 0.0f, Dual ? rwb[1] : 0.0f, acc_a, acc_b
                );
                wr_bf16_apply<HasRead, Dual>(
                    u_raw, s2, (sop + dim) + dim, off, emit_out, ww[2], ret[2],
                    HasRead ? rwa[2] : 0.0f, Dual ? rwb[2] : 0.0f, acc_a, acc_b
                );
                return {acc_a, acc_b};
            }
        }
#pragma unroll 1
        for (u32 s = 0u; s < s_cnt; s++, sp += dim, sop += dim) {
            uint4 st = wr_ld<uint4, u16, true>(sp, u64(off));
            wr_bf16_apply<HasRead, Dual>(
                u_raw, st, sop, off, emit_out, ww[s], ret[s],
                HasRead ? rwa[s] : 0.0f, Dual ? rwb[s] : 0.0f, acc_a, acc_b
            );
        }
        return {acc_a, acc_b};
    }
    wr_step4_gen<HasRead, Dual>(
        s_row, u_row, so_row, off, dim, s_cnt,
        sb, ub, sob, emit_out, ww, ret, rwa, rwb, acc_a.lo, acc_b.lo
    );
    wr_step4_gen<HasRead, Dual>(
        s_row, u_row, so_row, off + 4u, dim, s_cnt,
        sb, ub, sob, emit_out, ww, ret, rwa, rwb, acc_a.hi, acc_b.hi
    );
    return {acc_a, acc_b};
#else
    if constexpr (FastS3) {
        if (!sb && (!emit_out || !sob) && s_cnt == 3u) {
            u64 o0 = u64(off), o1 = o0 + u64(dim), o2 = o0 + 2ull * u64(dim);
            float4 u = wr_load4<true>(u_row, o0, ub);
            // Issue all stream loads before any store.
            float4 s0 = wr_ld<float4, float, true>(s_row, o0);
            float4 s1 = wr_ld<float4, float, true>(s_row, o1);
            float4 s2 = wr_ld<float4, float, true>(s_row, o2);
            wr_f32_apply<HasRead, Dual>(
                u, s0, so_row, o0, emit_out, ww[0], ret[0],
                HasRead ? rwa[0] : 0.0f, Dual ? rwb[0] : 0.0f, acc_a, acc_b
            );
            wr_f32_apply<HasRead, Dual>(
                u, s1, so_row, o1, emit_out, ww[1], ret[1],
                HasRead ? rwa[1] : 0.0f, Dual ? rwb[1] : 0.0f, acc_a, acc_b
            );
            wr_f32_apply<HasRead, Dual>(
                u, s2, so_row, o2, emit_out, ww[2], ret[2],
                HasRead ? rwa[2] : 0.0f, Dual ? rwb[2] : 0.0f, acc_a, acc_b
            );
            return {acc_a, acc_b};
        }
    }
    wr_step4_gen<HasRead, Dual>(
        s_row, u_row, so_row, off, dim, s_cnt,
        sb, ub, sob, emit_out, ww, ret, rwa, rwb, acc_a, acc_b
    );
    return {acc_a, acc_b};
#endif
}

TESSERA_FN void wr_store_norm(
    void* o_row, const void* gain, u32 off, WrVec v, float inv, bool gb, bool ob
) {
    WrVec g = wr_load_ro(gain, u64(off), gb);
#if WR_VEC == 8u
    WrVec y = {wr_scale4(v.lo, inv, g.lo), wr_scale4(v.hi, inv, g.hi)};
#else
    WrVec y = wr_scale4(v, inv, g);
#endif
    wr_store<(WR_STREAM >= 2u)>(o_row, u64(off), y, ob);
}

#if WR_CACHE_SLOTS > 0
TESSERA_FN void wr_sm_put(float* sm_c, u32 k, u32 tid, WrVec v) {
    u32 b = k * (WR_VEC * WR_THREADS) + tid;
#if WR_VEC == 8u
    sm_c[b] = v.lo.x; sm_c[b + WR_THREADS] = v.lo.y;
    sm_c[b + 2u * WR_THREADS] = v.lo.z; sm_c[b + 3u * WR_THREADS] = v.lo.w;
    sm_c[b + 4u * WR_THREADS] = v.hi.x; sm_c[b + 5u * WR_THREADS] = v.hi.y;
    sm_c[b + 6u * WR_THREADS] = v.hi.z; sm_c[b + 7u * WR_THREADS] = v.hi.w;
#else
    sm_c[b] = v.x; sm_c[b + WR_THREADS] = v.y;
    sm_c[b + 2u * WR_THREADS] = v.z; sm_c[b + 3u * WR_THREADS] = v.w;
#endif
}

TESSERA_FN WrVec wr_sm_get(const float* sm_c, u32 k, u32 tid) {
    u32 b = k * (WR_VEC * WR_THREADS) + tid;
#if WR_VEC == 8u
    return {
        make_float4(sm_c[b], sm_c[b + WR_THREADS], sm_c[b + 2u * WR_THREADS], sm_c[b + 3u * WR_THREADS]),
        make_float4(sm_c[b + 4u * WR_THREADS], sm_c[b + 5u * WR_THREADS], sm_c[b + 6u * WR_THREADS], sm_c[b + 7u * WR_THREADS]),
    };
#else
    return make_float4(sm_c[b], sm_c[b + WR_THREADS], sm_c[b + 2u * WR_THREADS], sm_c[b + 3u * WR_THREADS]);
#endif
}

template <bool UseSmem>
struct WrSlotCache {
    WrVec slot[WR_CACHE_SLOTS];
    TESSERA_FN WrSlotCache(float*, u32) {}
    TESSERA_FN void put(u32 k, WrVec v) { slot[k] = v; }
    TESSERA_FN WrVec get(u32 k) const { return slot[k]; }
};

template <>
struct WrSlotCache<true> {
    float* sm_c;
    u32 tid;
    TESSERA_FN WrSlotCache(float* s, u32 t) : sm_c(s), tid(t) {}
    TESSERA_FN void put(u32 k, WrVec v) { wr_sm_put(sm_c, k, tid, v); }
    TESSERA_FN WrVec get(u32 k) const { return wr_sm_get(sm_c, k, tid); }
};

template <bool Unroll, typename Fn>
TESSERA_FN void wr_for_slots(Fn&& fn) {
    if constexpr (Unroll) {
#pragma unroll
        for (u32 k = 0u; k < WR_CACHE_SLOTS; k++) {
            fn(k);
        }
    } else {
#pragma unroll 1
        for (u32 k = 0u; k < WR_CACHE_SLOTS; k++) {
            fn(k);
        }
    }
}
#endif

TESSERA_FN float wr_block_sum1(float a, float* red) {
#if defined(TESSERA_CUDA)
    constexpr u32 NW = WR_THREADS >> 5u;
    u32 lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    a = warp_sum(a);
    if constexpr (NW == 1u) return a;
    if (lane == 0u) red[warp] = a;
    prim::block_sync();
    float sa = 0.0f;
#pragma unroll
    for (u32 w = 0u; w < NW; w++) sa += red[w];
    return sa;
#else
    return block_sum(a, red);
#endif
}

template <bool HasWrite, bool UseSmem>
TESSERA_FN void wr_norm_body(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit,
    const void* read_logit, const void* gain, void* out, void* streams_out,
    float* sm_c, u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget, float eps,
    u32 emit_out, u32 mask
) {
    u32 row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    bool sb = (mask & 1u) != 0u;
    bool ub = HasWrite && ((mask >> 1u) & 1u) != 0u;
    bool sob = HasWrite && ((mask >> 7u) & 1u) != 0u;
    bool emit = HasWrite && (emit_out != 0u);

    __shared__ float rw[WR_MAX_STREAMS];
    __shared__ float ww[WR_MAX_STREAMS];
    __shared__ float ret[WR_MAX_STREAMS];
    wr_load_read_smem(read_logit, s_cnt, ((mask >> (HasWrite ? 4u : 1u)) & 1u) != 0u, rw);
    if constexpr (HasWrite) {
        wr_load_write_smem(
            w_logit, r_logit, s_cnt, w_scale, max_forget,
            ((mask >> 2u) & 1u) != 0u, ((mask >> 3u) & 1u) != 0u, ww, ret
        );
    }
    prim::block_sync();

    u32 d_vec = dim >> WR_VEC_SHIFT;
    u64 row_u = u64(row) * u64(dim);
    u64 row_s = row_u * u64(s_cnt);
    const void* s_row = wr_row_cptr(streams, row_s, sb);
    const void* u_row = HasWrite ? wr_row_cptr(upd, row_u, ub) : nullptr;
    void* so_row = (HasWrite && emit) ? wr_row_ptr(streams_out, row_s, sob) : nullptr;
    __shared__ float sm[WR_THREADS / 32u];
    float ss = 0.0f;
    auto eval_vec = [&](u32 off, bool do_emit) -> WrVec {
        if constexpr (HasWrite) {
            return wr_step_write<true, false, true>(
                s_row, u_row, so_row, off, dim, s_cnt, sb, ub, sob, do_emit, ww, ret, rw, nullptr
            ).a;
        }
        return wr_mix_streams<false, true>(s_row, off, dim, s_cnt, sb, rw, nullptr).a;
    };
    constexpr bool FALLBACK_S3 = (WR_CACHE_SLOTS == 0);
    auto eval_fb = [&](u32 off, bool do_emit) -> WrVec {
        if constexpr (HasWrite) {
            return wr_step_write<true, false, FALLBACK_S3>(
                s_row, u_row, so_row, off, dim, s_cnt, sb, ub, sob, do_emit, ww, ret, rw, nullptr
            ).a;
        }
        return wr_mix_streams<false, FALLBACK_S3>(s_row, off, dim, s_cnt, sb, rw, nullptr).a;
    };

    auto inv_rms = [&]() -> float {
        return rsqrtf(wr_block_sum1(ss, sm) / float(dim) + eps);
    };
    auto store_norm = [&](u32 off, WrVec v, float inv) {
        bool gb = ((mask >> (HasWrite ? 5u : 2u)) & 1u) != 0u;
        bool ob = ((mask >> (HasWrite ? 6u : 3u)) & 1u) != 0u;
        wr_store_norm(wr_row_ptr(out, row_u, ob), gain, off, v, inv, gb, ob);
    };

#if defined(TESSERA_CUDA) && WR_CACHE_SLOTS == 1
    (void)sm_c;
    if (d_vec <= WR_THREADS) {
        WrVec v = wr_zero();
        if (tid < d_vec) {
            v = eval_vec(tid << WR_VEC_SHIFT, emit);
            ss = wr_sq(v);
        }
        float inv = inv_rms();
        if (tid < d_vec) store_norm(tid << WR_VEC_SHIFT, v, inv);
        return;
    }
#elif WR_CACHE_SLOTS > 0
    if (d_vec <= WR_THREADS * WR_CACHE_SLOTS) {
        WrSlotCache<UseSmem> cache(sm_c, tid);
        wr_for_slots<!UseSmem>([&](u32 k) {
            u32 j = tid + k * WR_THREADS;
            if (j < d_vec) {
                WrVec v = eval_vec(j << WR_VEC_SHIFT, emit);
                cache.put(k, v);
                ss += wr_sq(v);
            }
        });
        float inv = inv_rms();
        wr_for_slots<!UseSmem>([&](u32 k) {
            u32 j = tid + k * WR_THREADS;
            if (j < d_vec) store_norm(j << WR_VEC_SHIFT, cache.get(k), inv);
        });
        return;
    }
#else
    (void)sm_c;
#endif

#pragma unroll 1
    for (u32 j = tid; j < d_vec; j += WR_THREADS) {
        ss += wr_sq(eval_fb(j << WR_VEC_SHIFT, emit));
    }
    float inv = inv_rms();
#pragma unroll 1
    for (u32 j = tid; j < d_vec; j += WR_THREADS) {
        u32 off = j << WR_VEC_SHIFT;
        WrVec v = (HasWrite && emit)
            ? wr_mix_streams<false, FALLBACK_S3>(so_row, off, dim, s_cnt, sob, rw, nullptr).a
            : eval_fb(off, false);
        store_norm(off, v, inv);
    }
}

TESSERA_FN void wr_read_body(
    const void* streams, const void* read_logit, void* out,
    u32 rows, u32 s_cnt, u32 dim, u32 mask
) {
    u32 row = blockIdx.y, j = blockIdx.x * WR_THREADS + threadIdx.x;
    u32 d_vec = dim >> WR_VEC_SHIFT;
    if (row >= rows) return;
    __shared__ float rw[WR_MAX_STREAMS];
    wr_load_read_smem(read_logit, s_cnt, ((mask >> 1u) & 1u) != 0u, rw);
    prim::block_sync();
    if (j >= d_vec) return;
    bool sb = (mask & 1u) != 0u;
    bool ob = ((mask >> 2u) & 1u) != 0u;
    u64 row_u = u64(row) * u64(dim);
    u32 off = j << WR_VEC_SHIFT;
    const void* s_row = wr_row_cptr(streams, row_u * u64(s_cnt), sb);
    WrVec v = wr_mix_streams<false>(s_row, off, dim, s_cnt, sb, rw, nullptr).a;
    wr_store<(WR_STREAM >= 2u)>(wr_row_ptr(out, row_u, ob), u64(off), v, ob);
}

TESSERA_FN void wr_write_body(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit, void* out,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget, u32 mask
) {
    u32 row = blockIdx.y, j = blockIdx.x * WR_THREADS + threadIdx.x;
    u32 d_vec = dim >> WR_VEC_SHIFT;
    if (row >= rows) return;
    __shared__ float ww[WR_MAX_STREAMS];
    __shared__ float ret[WR_MAX_STREAMS];
    wr_load_write_smem(
        w_logit, r_logit, s_cnt, w_scale, max_forget,
        ((mask >> 2u) & 1u) != 0u, ((mask >> 3u) & 1u) != 0u, ww, ret
    );
    prim::block_sync();
    if (j >= d_vec) return;
    bool sb = (mask & 1u) != 0u;
    bool ub = ((mask >> 1u) & 1u) != 0u;
    bool sob = ((mask >> 4u) & 1u) != 0u;
    u64 row_u = u64(row) * u64(dim);
    u64 row_s = row_u * u64(s_cnt);
    (void)wr_step_write<false, false>(
        wr_row_cptr(streams, row_s, sb), wr_row_cptr(upd, row_u, ub), wr_row_ptr(out, row_s, sob),
        j << WR_VEC_SHIFT, dim, s_cnt, sb, ub, sob, true, ww, ret, nullptr, nullptr
    );
}

#if defined(TESSERA_CUDA)
TESSERA_FN float2 wr_block_sum2(float a, float b, float* red) {
    constexpr u32 NW = WR_THREADS >> 5u;
    u32 lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    a = warp_sum(a);
    b = warp_sum(b);
    if constexpr (NW == 1u) return make_float2(a, b);
    if (lane == 0u) {
        red[warp] = a;
        red[NW + warp] = b;
    }
    prim::block_sync();
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (u32 w = 0u; w < NW; w++) {
        sa += red[w];
        sb += red[NW + w];
    }
    return make_float2(sa, sb);
}

TESSERA_FN void wr_norm2_body(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit,
    const void* read_a, const void* gain_a, const void* read_b, const void* gain_b,
    void* out_a, void* out_b, void* streams_out, float* sm_dyn,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget,
    float eps_a, float eps_b, u32 emit_out, u32 mask
) {
    u32 row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    bool sb = (mask & 1u) != 0u;
    bool ub = ((mask >> 1u) & 1u) != 0u;
    bool sob = ((mask >> 10u) & 1u) != 0u;
    bool emit = emit_out != 0u;

    constexpr u32 CACHE_FLOATS =
        (WR_CACHE_SLOTS > 0u && !WR_REG_CACHE) ? (WR_CACHE_SLOTS * WR_VEC * WR_THREADS) : 0u;
    float* sm_c0 = sm_dyn;
    float* sm_c1 = sm_c0 + CACHE_FLOATS;
    float* rwa = sm_c1 + CACHE_FLOATS;
    float* rwb = rwa + WR_MAX_STREAMS;
    float* ww = rwb + WR_MAX_STREAMS;
    float* ret = ww + WR_MAX_STREAMS;
    float* red = ret + WR_MAX_STREAMS;

    wr_load_read_smem(read_a, s_cnt, ((mask >> 4u) & 1u) != 0u, rwa);
    wr_load_read_smem(read_b, s_cnt, ((mask >> 6u) & 1u) != 0u, rwb);
    wr_load_write_smem(
        w_logit, r_logit, s_cnt, w_scale, max_forget,
        ((mask >> 2u) & 1u) != 0u, ((mask >> 3u) & 1u) != 0u, ww, ret
    );
    prim::block_sync();

    u32 d_vec = dim >> WR_VEC_SHIFT;
    u64 row_u = u64(row) * u64(dim);
    u64 row_s = row_u * u64(s_cnt);
    const void* s_row = wr_row_cptr(streams, row_s, sb);
    const void* u_row = wr_row_cptr(upd, row_u, ub);
    void* so_row = emit ? wr_row_ptr(streams_out, row_s, sob) : nullptr;
    float ssa = 0.0f, ssb = 0.0f;
    auto finish_pair = [&](u32 off, WrDual v, float2 inv) {
        bool ob_a = ((mask >> 9u) & 1u) != 0u;
        bool ob_b = ((mask >> 8u) & 1u) != 0u;
        wr_store_norm(
            wr_row_ptr(out_a, row_u, ob_a), gain_a, off, v.a, inv.x,
            ((mask >> 5u) & 1u) != 0u, ob_a
        );
        wr_store_norm(
            wr_row_ptr(out_b, row_u, ob_b), gain_b, off, v.b, inv.y,
            ((mask >> 7u) & 1u) != 0u, ob_b
        );
    };

#if WR_CACHE_SLOTS == 1
    if (d_vec <= WR_THREADS) {
        WrDual v = {wr_zero(), wr_zero()};
        if (tid < d_vec) {
            v = wr_step_write<true, true, true>(
                s_row, u_row, so_row, tid << WR_VEC_SHIFT, dim, s_cnt,
                sb, ub, sob, emit, ww, ret, rwa, rwb
            );
            ssa = wr_sq(v.a);
            ssb = wr_sq(v.b);
        }
        float2 tot = wr_block_sum2(ssa, ssb, red);
        float2 inv = make_float2(
            rsqrtf(tot.x / float(dim) + eps_a),
            rsqrtf(tot.y / float(dim) + eps_b)
        );
        if (tid < d_vec) finish_pair(tid << WR_VEC_SHIFT, v, inv);
        return;
    }
#elif WR_CACHE_SLOTS > 1
    if (d_vec <= WR_THREADS * WR_CACHE_SLOTS) {
        constexpr bool USE_SMEM = !WR_REG_CACHE;
        WrSlotCache<USE_SMEM> c0(sm_c0, tid);
        WrSlotCache<USE_SMEM> c1(sm_c1, tid);
        wr_for_slots<!USE_SMEM>([&](u32 k) {
            u32 j = tid + k * WR_THREADS;
            if (j < d_vec) {
                WrDual v = wr_step_write<true, true, true>(
                    s_row, u_row, so_row, j << WR_VEC_SHIFT, dim, s_cnt,
                    sb, ub, sob, emit, ww, ret, rwa, rwb
                );
                c0.put(k, v.a);
                c1.put(k, v.b);
                ssa += wr_sq(v.a);
                ssb += wr_sq(v.b);
            }
        });
        float2 tot = wr_block_sum2(ssa, ssb, red);
        float2 inv = make_float2(
            rsqrtf(tot.x / float(dim) + eps_a),
            rsqrtf(tot.y / float(dim) + eps_b)
        );
        wr_for_slots<!USE_SMEM>([&](u32 k) {
            u32 j = tid + k * WR_THREADS;
            if (j < d_vec) finish_pair(j << WR_VEC_SHIFT, {c0.get(k), c1.get(k)}, inv);
        });
        return;
    }
#endif

    constexpr bool FALLBACK_S3 = (WR_CACHE_SLOTS == 0);
#pragma unroll 1
    for (u32 j = tid; j < d_vec; j += WR_THREADS) {
        WrDual v = wr_step_write<true, true, FALLBACK_S3>(
            s_row, u_row, so_row, j << WR_VEC_SHIFT, dim, s_cnt,
            sb, ub, sob, emit, ww, ret, rwa, rwb
        );
        ssa += wr_sq(v.a);
        ssb += wr_sq(v.b);
    }
    float2 tot = wr_block_sum2(ssa, ssb, red);
    float2 inv = make_float2(
        rsqrtf(tot.x / float(dim) + eps_a),
        rsqrtf(tot.y / float(dim) + eps_b)
    );
#pragma unroll 1
    for (u32 j = tid; j < d_vec; j += WR_THREADS) {
        u32 off = j << WR_VEC_SHIFT;
        WrDual v = emit
            ? wr_mix_streams<true, FALLBACK_S3>(so_row, off, dim, s_cnt, sob, rwa, rwb)
            : wr_step_write<true, true, FALLBACK_S3>(
                s_row, u_row, so_row, off, dim, s_cnt,
                sb, ub, sob, false, ww, ret, rwa, rwb
            );
        finish_pair(off, v, inv);
    }
}
#endif

}  // namespace

#if defined(TESSERA_CUDA)
#define WR_BOUNDS __launch_bounds__(WR_THREADS)
#define WR_ENTER() TESSERA_PDL()
#define WR_READ_SYM tessera_wide_read
#define WR_READ_NORM_SYM tessera_wide_read_norm
#define WR_WRITE_SYM tessera_wide_write
#define WR_WR_NORM_SYM tessera_wide_write_read_norm
#elif defined(TESSERA_HIP)
#if defined(ROCM_WR_WAVES)
#define WR_BOUNDS __launch_bounds__(WR_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_WR_WAVES, 16)))
#else
#define WR_BOUNDS __launch_bounds__(WR_THREADS)
#endif
#define WR_ENTER() ((void)0)
#define WR_READ_SYM rocm_wide_read
#define WR_READ_NORM_SYM rocm_wide_read_norm
#define WR_WRITE_SYM rocm_wide_write
#define WR_WR_NORM_SYM rocm_wide_wr_norm
#endif

// Weighted sum across wide-residual streams.
extern "C" __global__ WR_BOUNDS void WR_READ_SYM(
    const void* streams, const void* read_logit, void* out,
    u32 rows, u32 s_cnt, u32 dim, u32 mask
) {
    WR_ENTER();
    wr_read_body(streams, read_logit, out, rows, s_cnt, dim, mask);
}

// Fused wide-residual stream read and RMSNorm.
extern "C" __global__ WR_BOUNDS void WR_READ_NORM_SYM(
    const void* streams, const void* read_logit, const void* gain, void* out,
    u32 rows, u32 s_cnt, u32 dim, float eps, u32 mask
) {
    WR_ENTER();
#if defined(TESSERA_CUDA) && WR_CACHE_SLOTS > 0 && !WR_REG_CACHE
    extern __shared__ float sm_dyn[];
    constexpr bool USE_SMEM = true;
    float* sm_ptr = sm_dyn;
#else
    constexpr bool USE_SMEM = false;
    float* sm_ptr = nullptr;
#endif
    wr_norm_body<false, USE_SMEM>(
        streams, nullptr, nullptr, nullptr, read_logit, gain, out, nullptr, sm_ptr,
        rows, s_cnt, dim, 0.0f, 0.0f, eps, 0u, mask
    );
}

// Gated wide-residual stream retention and update write.
extern "C" __global__ WR_BOUNDS void WR_WRITE_SYM(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit, void* out,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget, u32 mask
) {
    WR_ENTER();
    wr_write_body(streams, upd, w_logit, r_logit, out, rows, s_cnt, dim, w_scale, max_forget, mask);
}

// Fused wide-residual write, next-sublayer read, and RMSNorm.
extern "C" __global__ WR_BOUNDS void WR_WR_NORM_SYM(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit,
    const void* read_logit, const void* gain, void* out_norm, void* streams_out,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget, float eps,
    u32 emit_out, u32 mask
) {
    WR_ENTER();
#if defined(TESSERA_CUDA) && WR_CACHE_SLOTS > 0 && !WR_REG_CACHE
    extern __shared__ float sm_dyn[];
    constexpr bool USE_SMEM = true;
    float* sm_ptr = sm_dyn;
#elif defined(TESSERA_HIP) && WR_CACHE_SLOTS > 0
    __shared__ float sm_c[WR_CACHE_SLOTS * WR_VEC * WR_THREADS];
    constexpr bool USE_SMEM = true;
    float* sm_ptr = sm_c;
#else
    constexpr bool USE_SMEM = false;
    float* sm_ptr = nullptr;
#endif
    wr_norm_body<true, USE_SMEM>(
        streams, upd, w_logit, r_logit, read_logit, gain, out_norm, streams_out, sm_ptr,
        rows, s_cnt, dim, w_scale, max_forget, eps, emit_out, mask
    );
}

#if defined(TESSERA_CUDA)
// Fused wide-residual write and two sibling read-RMSNorm outputs.
extern "C" __global__ WR_BOUNDS void tessera_wide_wr2_norm(
    const void* streams, const void* upd, const void* w_logit, const void* r_logit,
    const void* read_a, const void* gain_a, const void* read_b, const void* gain_b,
    void* out_a, void* out_b, void* streams_out,
    u32 rows, u32 s_cnt, u32 dim, float w_scale, float max_forget,
    float eps_a, float eps_b, u32 emit_out, u32 mask
) {
    WR_ENTER();
    extern __shared__ float sm_dyn[];
    wr_norm2_body(
        streams, upd, w_logit, r_logit, read_a, gain_a, read_b, gain_b,
        out_a, out_b, streams_out, sm_dyn,
        rows, s_cnt, dim, w_scale, max_forget, eps_a, eps_b, emit_out, mask
    );
}
#endif

#endif
