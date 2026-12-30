// Fused CUDA KDA vector-decay and b+f_a decode kernels.
#include <tessera/1/core>
#include <tessera/1/mma>
#if defined(TESSERA_CUDA)

namespace {
using namespace tessera;

#ifndef KDA_DEC_WARPS
#define KDA_DEC_WARPS 2u
#endif
#ifndef KDA_DEC_BLK
#define KDA_DEC_BLK 4
#endif
#ifndef KDA_FAST_EXP
#define KDA_FAST_EXP 0
#endif
#ifndef KDA_BFA_WARPS
#define KDA_BFA_WARPS 4u
#endif
#ifndef KDA_BFA_BLK
#define KDA_BFA_BLK 4
#endif
#ifndef KDA_BFA_ROWS
#define KDA_BFA_ROWS 1u
#endif
constexpr u32 KDA_DEC_THREADS = KDA_DEC_WARPS * 32u, KDA_BFA_THREADS = KDA_BFA_WARPS * 32u, KDA_SMEM_VECS = 36u;
constexpr u32 KD_X_BF16 = 1u, KD_BIAS_BF16 = 2u, KD_ALOG_BF16 = 4u, KD_OUT_BF16 = 8u, KD_R_EXP = 16u;
constexpr u32 KB_RATE_BF16 = 1u, KB_R_FA = 2u;

TESSERA_FN float kd_e8m0(u32 eb) {
    u32 bits = (eb == 0u) ? 0x00400000u : ((eb == 0xFFu) ? 0x7fc00000u : (eb << 23u));
    return __uint_as_float(bits);
}
TESSERA_FN float kd_round_bf16(float v) { return prim::from_bf16(prim::to_bf16(v)); }
TESSERA_FN float kd_ld1(const u8* p, u64 idx, bool bf16) {
    return bf16 ? prim::from_bf16(__ldg(reinterpret_cast<const u16*>(p) + idx))
                : __ldg(reinterpret_cast<const float*>(p) + idx);
}
TESSERA_FN float4 kd_bf16x4(uint2 r) {
    return make_float4(__uint_as_float(r.x << 16u), __uint_as_float(r.x & 0xFFFF0000u),
                       __uint_as_float(r.y << 16u), __uint_as_float(r.y & 0xFFFF0000u));
}
TESSERA_FN float4 kd_ld4(const u8* p, u64 idx, bool bf16) {
    if (bf16) return kd_bf16x4(__ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + idx)));
    return __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + idx));
}
TESSERA_FN void kd_st1(u8* p, u64 idx, float v, bool bf16) {
    if (bf16) reinterpret_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else reinterpret_cast<float*>(p)[idx] = v;
}
TESSERA_FN void kd_ld_mx8_8(const u8* q, bool safe_word, float sc, float4& w0, float4& w1) {
    u32 q0, q1;
    if (safe_word) {
        u64 addr = reinterpret_cast<u64>(q);
        const u32* ap = reinterpret_cast<const u32*>(addr & ~3ull);
        u32 sh = static_cast<u32>(addr & 3ull) << 3u;
        q0 = __ldg(ap);
        q1 = __ldg(ap + 1u);
        if (sh != 0u) {
            u32 t2 = __ldg(ap + 2u);
            q0 = __funnelshift_r(q0, q1, sh);
            q1 = __funnelshift_r(q1, t2, sh);
        }
    } else {
        q0 = u32(__ldg(q)) | (u32(__ldg(q + 1u)) << 8u) | (u32(__ldg(q + 2u)) << 16u) | (u32(__ldg(q + 3u)) << 24u);
        q1 = u32(__ldg(q + 4u)) | (u32(__ldg(q + 5u)) << 8u) | (u32(__ldg(q + 6u)) << 16u) | (u32(__ldg(q + 7u)) << 24u);
    }
    w0 = prim::from_w8x4(q0); w1 = prim::from_w8x4(q1);
    w0.x *= sc; w0.y *= sc; w0.z *= sc; w0.w *= sc;
    w1.x *= sc; w1.y *= sc; w1.z *= sc; w1.w *= sc;
}
TESSERA_FN void kd_ld_bf16_8(const u16* p, float4& w0, float4& w1) {
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(p));
    w0 = kd_bf16x4(make_uint2(raw.x, raw.y)); w1 = kd_bf16x4(make_uint2(raw.z, raw.w));
}
TESSERA_FN float kd_fma8(float acc, float4 w0, float4 w1, float4 x0, float4 x1) {
    acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, fmaf(w0.w, x0.w, acc))));
    return fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, fmaf(w1.w, x1.w, acc))));
}
TESSERA_FN float kd_epilogue(float dot, float bias, float a_exp, float scale) {
    float z = -((dot + bias) * a_exp);
#if KDA_FAST_EXP
    return __frcp_rn(1.0f + __expf(z)) * scale;
#else
    return (1.0f / (1.0f + expf(z))) * scale;
#endif
}
TESSERA_FN uint4 kd_ld_cs4(const void* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
TESSERA_FN u64 kd_evict_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}
TESSERA_FN u32 kd_ld_word(const u8* p, u32 start, u64 avail) {
    u32 word = 0u;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++)
        if (start + i < avail) word |= u32(__ldg(p + start + i)) << (i * 8u);
    return word;
}
TESSERA_FN uint4 kd_ld_evict4_safe(const u8* base, u64 off, u64 rem, u64 pol, bool aligned = true) {
    if (off >= rem) return make_uint4(0u, 0u, 0u, 0u);
    u64 avail = rem - off;
    if (aligned && avail >= 16ull) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint4 v;
        asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(base + off), "l"(pol));
        return v;
#else
        (void)pol;
        return *reinterpret_cast<const uint4*>(base + off);
#endif
    }
    const u8* p = base + off;
    return make_uint4(kd_ld_word(p, 0u, avail), kd_ld_word(p, 4u, avail),
                      kd_ld_word(p, 8u, avail), kd_ld_word(p, 12u, avail));
}
TESSERA_FN float4 kd_scale_w4(u32 q, float sc) {
    float4 v = prim::from_w8x4(q);
    v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
    return v;
}
TESSERA_FN u32 kd_ld_bytes_safe(u32* sm_u32, const u8* w, u64 off, u64 w_total, u32 bytes, u64 pol, u32 lane) {
    u64 w_base = reinterpret_cast<u64>(w);
    u64 addr = w_base + off;
    u64 a_addr = addr & ~15ull;
    u32 ph = static_cast<u32>(addr & 15ull);
    u32 nvecs = (ph + bytes + 15u) >> 4u;
    u64 w_end = w_base + w_total;
    for (u32 v = lane; v < nvecs; v += 32u) {
        u64 va = a_addr + u64(v << 4u);
        if (va >= w_base && va + 16ull <= w_end) {
            *reinterpret_cast<uint4*>(sm_u32 + (v << 2u)) =
                kd_ld_evict4_safe(reinterpret_cast<const u8*>(va), 0ull, 16ull, pol);
        } else {
            u32 rw[4] = {0u, 0u, 0u, 0u};
            for (u32 i = 0u; i < 16u; i++) {
                u64 ea = va + u64(i);
                if (ea >= w_base && ea < w_end)
                    rw[i >> 2u] |= u32(*reinterpret_cast<const u8*>(ea)) << ((i & 3u) << 3u);
            }
            *reinterpret_cast<uint4*>(sm_u32 + (v << 2u)) = make_uint4(rw[0], rw[1], rw[2], rw[3]);
        }
    }
    return ph;
}
TESSERA_FN u32 kd_unaligned_u32(const u32* s, u32 byte_off) {
    u32 w = byte_off >> 2u, sh = (byte_off & 3u) << 3u, out;
    if (sh == 0u) return s[w];
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(s[w]), "r"(s[w + 1u]), "r"(sh));
    return out;
}
TESSERA_FN float kd_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
TESSERA_FN float kd_dot4_mx8(float acc, u32 eb, u32 qw, float4 xv) {
    float sc = kd_e8m0(eb);
    float4 w = prim::from_w8x4(qw);
    float d = fmaf(w.x, xv.x, fmaf(w.y, xv.y, fmaf(w.z, xv.z, w.w * xv.w)));
    if (!isfinite(d) && eb != 0xFFu) {
        float p = 0x1.0p-12f;
        d = fmaf(w.x * p, xv.x, fmaf(w.y * p, xv.y, fmaf(w.z * p, xv.z, (w.w * p) * xv.w)));
        if (eb <= 242u) sc = kd_e8m0(eb + 12u);
        else d *= 4096.0f;
    }
    return fmaf(sc, d, acc);
}

TESSERA_FN u32 kd_sw_k(u32 row, u32 col) { return col ^ ((row & 7u) << 3u); }
TESSERA_FN void kd_st2(u8* p, u64 idx, float v0, float v1, bool bf16) {
    if (bf16) *reinterpret_cast<u32*>(reinterpret_cast<u16*>(p) + idx) = mma::f32x2_to_bf16x2(v0, v1);
    else *reinterpret_cast<float2*>(reinterpret_cast<float*>(p) + idx) = make_float2(v0, v1);
}

template <u32 TM, u32 NT, u32 BK>
TESSERA_FN void kd_decay_tc_body(
    const u8* __restrict__ x, const u8* __restrict__ w, const u8* __restrict__ dt_bias,
    const u8* __restrict__ a_log, u8* __restrict__ out,
    u32 m, u32 n, u32 k, u32 head_dim, float scale, u32 flags) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr u32 BN = KDA_DEC_WARPS * 8u * NT, MT = TM / 16u;
    constexpr u32 Q4_ROW = BK >> 3u, Q4_SH = (BK == 128u) ? 4u : 3u, Q4_MK = Q4_ROW - 1u;
    constexpr u32 Q2_ROW = BK >> 1u, Q2_SH = (BK == 128u) ? 6u : 5u, Q2_MK = Q2_ROW - 1u;
    __shared__ alignas(16) u16 sm_x[TM][BK];
    __shared__ alignas(16) u16 sm_w[BN][BK];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 rg = lane >> 2u, col = (lane & 3u) << 1u;
    u64 m0 = u64(blockIdx.y) * u64(TM), n0 = u64(blockIdx.x) * u64(BN);
    if (m0 >= u64(m) || n0 >= u64(n)) return;
    u32 active_m = static_cast<u32>(min(u64(TM), u64(m) - m0));
    u32 active_n = static_cast<u32>(min(u64(BN), u64(n) - n0));
    bool x_bf16 = (flags & KD_X_BF16) != 0u;
    bool k_vec = ((k & 7u) == 0u);
    bool x_u4 = x_bf16 && k_vec && ((reinterpret_cast<u64>(x) & 15ull) == 0ull);
    bool w_u4 = k_vec && ((reinterpret_cast<u64>(w) & 15ull) == 0ull);
    float acc[MT][NT][4];
#pragma unroll
    for (u32 mt = 0u; mt < MT; mt++)
        for (u32 nt = 0u; nt < NT; nt++)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    for (u64 kb = 0ull; kb < u64(k); kb += u64(BK)) {
        u32 tk = static_cast<u32>(min(u64(BK), u64(k) - kb));
        if (tk == BK && x_u4) {
            uint4* sx4 = reinterpret_cast<uint4*>(sm_x);
            for (u32 q = tid; q < TM * Q4_ROW; q += KDA_DEC_THREADS) {
                u32 r = q >> Q4_SH, c8 = q & Q4_MK;
                uint4 v = (r < active_m)
                    ? __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(x) + (m0 + u64(r)) * u64(k) + kb + u64(c8 << 3u)))
                    : make_uint4(0u, 0u, 0u, 0u);
                sx4[(r << Q4_SH) | (c8 ^ (r & 7u))] = v;
            }
        } else {
            for (u32 q = tid; q < TM * Q2_ROW; q += KDA_DEC_THREADS) {
                u32 r = q >> Q2_SH, c2 = (q & Q2_MK) << 1u;
                u32 pack = 0u;
                if (r < active_m && c2 < tk) {
                    u64 xi = (m0 + u64(r)) * u64(k) + kb + u64(c2);
                    float v0 = kd_ld1(x, xi, x_bf16);
                    float v1 = (c2 + 1u < tk) ? kd_ld1(x, xi + 1ull, x_bf16) : 0.0f;
                    pack = mma::f32x2_to_bf16x2(v0, v1);
                }
                *reinterpret_cast<u32*>(&sm_x[r][kd_sw_k(r, c2)]) = pack;
            }
        }
        if (tk == BK && w_u4) {
            uint4* sw4 = reinterpret_cast<uint4*>(sm_w);
            for (u32 q = tid; q < BN * Q4_ROW; q += KDA_DEC_THREADS) {
                u32 r = q >> Q4_SH, c8 = q & Q4_MK;
                uint4 v = (r < active_n)
                    ? __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(w) + (n0 + u64(r)) * u64(k) + kb + u64(c8 << 3u)))
                    : make_uint4(0u, 0u, 0u, 0u);
                sw4[(r << Q4_SH) | (c8 ^ (r & 7u))] = v;
            }
        } else {
            for (u32 q = tid; q < BN * Q2_ROW; q += KDA_DEC_THREADS) {
                u32 r = q >> Q2_SH, c2 = (q & Q2_MK) << 1u;
                u32 pack = 0u;
                if (r < active_n && c2 < tk) {
                    const u16* wp = reinterpret_cast<const u16*>(w) + (n0 + u64(r)) * u64(k) + kb + u64(c2);
                    u16 h0 = __ldg(wp), h1 = (c2 + 1u < tk) ? __ldg(wp + 1u) : u16(0u);
                    pack = u32(h0) | (u32(h1) << 16u);
                }
                *reinterpret_cast<u32*>(&sm_w[r][kd_sw_k(r, c2)]) = pack;
            }
        }
        __syncthreads();
        u32 nsteps = (tk + 15u) >> 4u;
        for (u32 ks = 0u; ks < nsteps; ks++) {
            u32 k0 = (ks << 4u) + col, k8 = k0 + 8u;
            u32 b[NT][2];
#pragma unroll
            for (u32 nt = 0u; nt < NT; nt++) {
                u32 wr = (warp * NT + nt) * 8u + rg;
                b[nt][0] = *reinterpret_cast<const u32*>(&sm_w[wr][kd_sw_k(wr, k0)]);
                b[nt][1] = *reinterpret_cast<const u32*>(&sm_w[wr][kd_sw_k(wr, k8)]);
            }
#pragma unroll
            for (u32 mt = 0u; mt < MT; mt++) {
                u32 r0 = (mt << 4u) + rg, r1 = r0 + 8u;
                u32 a[4] = {
                    *reinterpret_cast<const u32*>(&sm_x[r0][kd_sw_k(r0, k0)]),
                    *reinterpret_cast<const u32*>(&sm_x[r1][kd_sw_k(r1, k0)]),
                    *reinterpret_cast<const u32*>(&sm_x[r0][kd_sw_k(r0, k8)]),
                    *reinterpret_cast<const u32*>(&sm_x[r1][kd_sw_k(r1, k8)])
                };
#pragma unroll
                for (u32 nt = 0u; nt < NT; nt++) mma::mma_staged_m16n8k16(acc[mt][nt], a, b[nt]);
            }
        }
        if (kb + u64(BK) < u64(k)) __syncthreads();
    }
    bool bias_bf = (flags & KD_BIAS_BF16) != 0u, alog_bf = (flags & KD_ALOG_BF16) != 0u;
    bool out_bf = (flags & KD_OUT_BF16) != 0u, r_exp = (flags & KD_R_EXP) != 0u;
    bool vec_align = ((n & 1u) == 0u) && ((reinterpret_cast<u64>(out) & (out_bf ? 3ull : 7ull)) == 0ull);
#pragma unroll
    for (u32 nt = 0u; nt < NT; nt++) {
        u64 c0 = n0 + u64((warp * NT + nt) * 8u + col), c1 = c0 + 1ull;
        if (c0 >= u64(n)) continue;
        float b0 = kd_ld1(dt_bias, c0, bias_bf);
        float ae0 = expf(kd_ld1(a_log, c0 / u64(head_dim), alog_bf));
        if (r_exp) ae0 = kd_round_bf16(ae0);
        bool has1 = (c1 < u64(n));
        float b1 = has1 ? kd_ld1(dt_bias, c1, bias_bf) : 0.0f;
        float ae1 = has1 ? ((c1 / u64(head_dim) == c0 / u64(head_dim)) ? ae0 : expf(kd_ld1(a_log, c1 / u64(head_dim), alog_bf))) : 0.0f;
        if (has1 && r_exp && (c1 / u64(head_dim) != c0 / u64(head_dim))) ae1 = kd_round_bf16(ae1);
        bool vec_out = has1 && vec_align;
#pragma unroll
        for (u32 mt = 0u; mt < MT; mt++) {
            u32 r0 = (mt << 4u) + rg, r1 = r0 + 8u;
            if (r0 < active_m) {
                float y0 = kd_epilogue(acc[mt][nt][0], b0, ae0, scale);
                float y1 = has1 ? kd_epilogue(acc[mt][nt][1], b1, ae1, scale) : 0.0f;
                u64 oi = (m0 + u64(r0)) * u64(n) + c0;
                if (vec_out) kd_st2(out, oi, y0, y1, out_bf);
                else { kd_st1(out, oi, y0, out_bf); if (has1) kd_st1(out, oi + 1ull, y1, out_bf); }
            }
            if (r1 < active_m) {
                float y0 = kd_epilogue(acc[mt][nt][2], b0, ae0, scale);
                float y1 = has1 ? kd_epilogue(acc[mt][nt][3], b1, ae1, scale) : 0.0f;
                u64 oi = (m0 + u64(r1)) * u64(n) + c0;
                if (vec_out) kd_st2(out, oi, y0, y1, out_bf);
                else { kd_st1(out, oi, y0, out_bf); if (has1) kd_st1(out, oi + 1ull, y1, out_bf); }
            }
        }
    }
#else
    (void)x; (void)w; (void)dt_bias; (void)a_log; (void)out;
    (void)m; (void)n; (void)k; (void)head_dim; (void)scale; (void)flags;
#endif
}

TESSERA_FN float kd_fma4_bf16(float4 w, u32 x0, u32 x1, float acc) {
    return fmaf(w.x, __uint_as_float(x0 << 16u),
           fmaf(w.y, __uint_as_float(x0 & 0xFFFF0000u),
           fmaf(w.z, __uint_as_float(x1 << 16u),
           fmaf(w.w, __uint_as_float(x1 & 0xFFFF0000u), acc))));
}
template <u32 RM, bool X_BF16>
TESSERA_FN void kd_planar_accum8(float acc[RM], const u8* __restrict__ x, u64 m0, u32 active_m,
                                 u64 col, u32 k, u32 q0, u32 q1, float sc) {
    float4 w0 = kd_scale_w4(q0, sc);
    if constexpr (X_BF16) {
        float4 w1 = kd_scale_w4(q1, sc);
        const u16* x16 = reinterpret_cast<const u16*>(x) + m0 * u64(k) + col;
        constexpr u32 CH = (RM <= 2u) ? RM : 2u;
#pragma unroll
        for (u32 rb = 0u; rb < RM; rb += CH) {
            uint4 xh[CH];
#pragma unroll
            for (u32 j = 0u; j < CH; j++) {
                u32 r = rb + j;
                xh[j] = (RM == 1u || r < active_m)
                    ? __ldg(reinterpret_cast<const uint4*>(x16 + u64(r) * u64(k)))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (u32 j = 0u; j < CH; j++) {
                u32 r = rb + j;
                acc[r] = kd_fma4_bf16(w0, xh[j].x, xh[j].y, acc[r]);
                acc[r] = kd_fma4_bf16(w1, xh[j].z, xh[j].w, acc[r]);
            }
        }
    } else {
        const float* xf = reinterpret_cast<const float*>(x) + m0 * u64(k) + col;
#pragma unroll
        for (u32 r = 0u; r < RM; r++) if (RM == 1u || r < active_m) {
            float4 xa = __ldg(reinterpret_cast<const float4*>(xf + u64(r) * u64(k)));
            acc[r] = fmaf(w0.x, xa.x, fmaf(w0.y, xa.y, fmaf(w0.z, xa.z, fmaf(w0.w, xa.w, acc[r]))));
        }
        float4 w1 = kd_scale_w4(q1, sc);
#pragma unroll
        for (u32 r = 0u; r < RM; r++) if (RM == 1u || r < active_m) {
            float4 xb = __ldg(reinterpret_cast<const float4*>(xf + u64(r) * u64(k) + 4u));
            acc[r] = fmaf(w1.x, xb.x, fmaf(w1.y, xb.y, fmaf(w1.z, xb.z, fmaf(w1.w, xb.w, acc[r]))));
        }
    }
}
template <u32 RM, bool X_BF16>
TESSERA_FN void kd_planar_loop(float acc[RM], const u8* __restrict__ x, const u8* __restrict__ w,
                               u32 row, u64 m0, u32 active_m, u32 k, u32 warp, u32 lane) {
    u64 count = __ldg(reinterpret_cast<const unsigned long long*>(w));
    u32 chunks = k >> 9u;
    const u8* cp = w + 128ull + u64(row) * u64(k) + u64(lane << 4u);
    const u8* sp = w + 128ull + count + u64(row) * u64(k >> 5u) + u64(lane >> 1u);
    uint4 q0;
    u32 e0;
    auto load = [&](u32 ch) {
        q0 = kd_ld_cs4(cp + (u64(ch) << 9u));
        e0 = __ldg(sp + (u64(ch) << 4u));
    };
    if (warp < chunks) load(warp);
    for (u32 ch = warp; ch < chunks; ch += KDA_DEC_WARPS) {
        uint4 c0 = q0;
        u32 s0 = e0;
        if (ch + KDA_DEC_WARPS < chunks) load(ch + KDA_DEC_WARPS);
        u64 col = (u64(ch) << 9u) + u64(lane << 4u);
        float sc = kd_e8m0(s0);
        if constexpr (X_BF16) {
            kd_planar_accum8<RM, true>(acc, x, m0, active_m, col, k, c0.x, c0.y, sc);
            kd_planar_accum8<RM, true>(acc, x, m0, active_m, col + 8u, k, c0.z, c0.w, sc);
        } else {
#pragma unroll 1
            for (u32 h = 0u; h < 2u; h++) {
                u32 w0 = (h == 0u) ? c0.x : c0.z;
                u32 w1 = (h == 0u) ? c0.y : c0.w;
                kd_planar_accum8<RM, false>(acc, x, m0, active_m, col + u64(h << 3u), k, w0, w1, sc);
            }
        }
    }
#if !defined(KDA_DEC_NO_T256)
    if ((k & 256u) != 0u && warp == 0u) {
        u64 col = (u64(chunks) << 9u) + u64(lane << 3u);
        const u8* cp2 = w + 128ull + u64(row) * u64(k) + col;
        const u8* sp2 = w + 128ull + count + u64(row) * u64(k >> 5u) + (u64(chunks) << 4u) + u64(lane >> 2u);
        uint2 c2 = __ldg(reinterpret_cast<const uint2*>(cp2));
        float sc = kd_e8m0(__ldg(sp2));
        kd_planar_accum8<RM, X_BF16>(acc, x, m0, active_m, col, k, c2.x, c2.y, sc);
    }
#endif
}

template <bool W_MX8, u32 RM>
TESSERA_FN void kd_decay_body(
    const u8* __restrict__ x, const u8* __restrict__ w, const u8* __restrict__ dt_bias,
    const u8* __restrict__ a_log, u8* __restrict__ out,
    u32 m, u32 n, u32 k, u32 head_dim, float scale, u32 flags) {
    if constexpr (W_MX8) {
#if defined(KDA_DEC_PLANAR)
        __shared__ float part[RM][KDA_DEC_WARPS];
        u32 row = blockIdx.x, warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
        u64 m0 = u64(blockIdx.y) * u64(RM);
        if (row >= n || m0 >= u64(m)) return;
        u32 active_m = (RM == 1u) ? 1u : static_cast<u32>(min(u64(RM), u64(m) - m0));
        float acc[RM];
#pragma unroll
        for (u32 r = 0u; r < RM; r++) acc[r] = 0.0f;
#if defined(KDA_DEC_X_BF16)
        kd_planar_loop<RM, (KDA_DEC_X_BF16 != 0)>(acc, x, w, row, m0, active_m, k, warp, lane);
#else
        if ((flags & KD_X_BF16) != 0u) kd_planar_loop<RM, true>(acc, x, w, row, m0, active_m, k, warp, lane);
        else kd_planar_loop<RM, false>(acc, x, w, row, m0, active_m, k, warp, lane);
#endif
#else
        __shared__ alignas(16) u32 sm_buf[KDA_DEC_WARPS][268];
        __shared__ float part[RM][KDA_DEC_WARPS];
        u32 row = blockIdx.x, warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
        u64 m0 = u64(blockIdx.y) * u64(RM);
        if (row >= n || m0 >= u64(m)) return;
        u32 active_m = (RM == 1u) ? 1u : static_cast<u32>(min(u64(RM), u64(m) - m0));
        bool x_bf16 = (flags & KD_X_BF16) != 0u;
        u32 nblk = k >> 5u, chunks = nblk >> 5u;
        u64 row_bytes = u64(nblk) * 33ull;
        u64 row_off = u64(row) * row_bytes;
#if !defined(KDA_DEC_K1024)
        u32 tail_blks = nblk & 31u;
#endif
        u64 w_total = u64(n) * row_bytes;
        bool w_a16 = (reinterpret_cast<u64>(w) & 15ull) == 0ull;
        u64 pol = kd_evict_pol();
        u32* sm_u32 = sm_buf[warp];
        const u8* sm_u8 = reinterpret_cast<const u8*>(sm_u32);
        float acc[RM];
#pragma unroll
        for (u32 r = 0u; r < RM; r++) acc[r] = 0.0f;

        for (u32 ch = warp; ch < chunks; ch += KDA_DEC_WARPS) {
            if (ch >= KDA_DEC_WARPS) __syncwarp();
            u64 off = row_off + u64(ch) * 1056ull;
            if (static_cast<u32>(off & 15ull) == 0u && w_a16) {
                const u8* p = w + off;
                *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) = kd_ld_cs4(p + (lane << 4u));
                *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2u)) = kd_ld_cs4(p + 512u + (lane << 4u));
                if (lane < 2u) *reinterpret_cast<uint4*>(sm_u32 + 256u + (lane << 2u)) = kd_ld_cs4(p + 1024u + (lane << 4u));
                __syncwarp();
#pragma unroll
                for (u32 s = 0u; s < 8u; s++) {
                    u32 b_off = ((s << 2u) + (lane >> 3u)) * 33u;
                    u32 eb = sm_u8[b_off];
                    u32 qw = kd_unaligned_u32(sm_u32, b_off + 1u + ((lane & 7u) << 2u));
                    u32 xc = (ch << 10u) + (s << 7u) + (lane << 2u);
#pragma unroll
                    for (u32 r = 0u; r < RM; r++)
                        if (r < active_m) acc[r] = kd_dot4_mx8(acc[r], eb, qw, kd_ld4(x, (m0 + u64(r)) * u64(k) + u64(xc), x_bf16));
                }
            } else {
                u32 ph = kd_ld_bytes_safe(sm_u32, w, off, w_total, 1056u, pol, lane);
                __syncwarp();
#pragma unroll
                for (u32 s = 0u; s < 8u; s++) {
                    u32 b_off = ph + ((s << 2u) + (lane >> 3u)) * 33u;
                    u32 eb = sm_u8[b_off];
                    u32 qw = kd_unaligned_u32(sm_u32, b_off + 1u + ((lane & 7u) << 2u));
                    u32 xc = (ch << 10u) + (s << 7u) + (lane << 2u);
#pragma unroll
                    for (u32 r = 0u; r < RM; r++)
                        if (r < active_m) acc[r] = kd_dot4_mx8(acc[r], eb, qw, kd_ld4(x, (m0 + u64(r)) * u64(k) + u64(xc), x_bf16));
                }
            }
        }
#if !defined(KDA_DEC_K1024)
        if (tail_blks > 0u && warp == (chunks % KDA_DEC_WARPS)) {
            if (chunks >= KDA_DEC_WARPS || warp < chunks) __syncwarp();
            u64 off = row_off + u64(chunks) * 1056ull;
            u32 ph = kd_ld_bytes_safe(sm_u32, w, off, w_total, tail_blks * 33u, pol, lane);
            __syncwarp();
            for (u32 b = lane >> 3u; b < tail_blks; b += 4u) {
                u32 b_off = ph + b * 33u;
                u32 eb = sm_u8[b_off];
                u32 qw = kd_unaligned_u32(sm_u32, b_off + 1u + ((lane & 7u) << 2u));
                u32 xc = (chunks << 10u) + (b << 5u) + ((lane & 7u) << 2u);
#pragma unroll
                for (u32 r = 0u; r < RM; r++)
                    if (r < active_m) acc[r] = kd_dot4_mx8(acc[r], eb, qw, kd_ld4(x, (m0 + u64(r)) * u64(k) + u64(xc), x_bf16));
            }
        }
#endif
#endif
#pragma unroll
        for (u32 r = 0u; r < RM; r++) {
            float ws = kd_warp_sum(acc[r]);
            if (lane == 0u) part[r][warp] = ws;
        }
        __syncthreads();
        if (warp == 0u && lane == 0u) {
            float bias = kd_ld1(dt_bias, row, (flags & KD_BIAS_BF16) != 0u);
            float a_exp = expf(kd_ld1(a_log, row / u64(head_dim), (flags & KD_ALOG_BF16) != 0u));
            if ((flags & KD_R_EXP) != 0u) a_exp = kd_round_bf16(a_exp);
            bool out_bf16 = (flags & KD_OUT_BF16) != 0u;
#pragma unroll
            for (u32 r = 0u; r < RM; r++) if (r < active_m) {
                float s = 0.0f;
#pragma unroll
                for (u32 wi = 0u; wi < KDA_DEC_WARPS; wi++) s += part[r][wi];
                kd_st1(out, (m0 + u64(r)) * u64(n) + row, kd_epilogue(s, bias, a_exp, scale), out_bf16);
            }
        }
        return;
    }
    __shared__ float4 sm_x[RM][KDA_SMEM_VECS];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 sub_col = lane >> 2u, sub_lane = lane & 3u;
    u64 col = u64(blockIdx.x) * u64(KDA_DEC_WARPS * 8u) + u64(warp * 8u + sub_col);
    u64 m0 = u64(blockIdx.y) * u64(RM);
    if (m0 >= u64(m)) return;
    u32 active_m = (RM == 1u) ? 1u : static_cast<u32>(min(u64(RM), u64(m) - m0));
    bool col_ok = col < u64(n), x_bf16 = (flags & KD_X_BF16) != 0u;
    const u8* w_row = col_ok ? (w + col * (u64(k) * 2ull)) : nullptr;
    float acc[RM];
#pragma unroll
    for (u32 r = 0u; r < RM; r++) acc[r] = 0.0f;

    for (u64 k_base = 0ull; k_base < u64(k); k_base += 128ull) {
        u32 tile_k = static_cast<u32>(min(128ull, u64(k) - k_base));
        u32 vecs = tile_k >> 2u, total_vecs = active_m * vecs;
        for (u32 idx = tid; idx < total_vecs; idx += KDA_DEC_THREADS) {
            u32 r = idx / vecs, v = idx - r * vecs;
            u64 x_idx = (m0 + u64(r)) * u64(k) + k_base + u64(v << 2u);
            sm_x[r][(v >> 3u) * 9u + (v & 7u)] = kd_ld4(x, x_idx, x_bf16);
        }
        __syncthreads();
        if (col_ok) {
            const u16* wp = reinterpret_cast<const u16*>(w_row) + k_base;
            for (u32 j = sub_lane << 3u; j < tile_k; j += 32u) {
                float4 w0, w1;
                kd_ld_bf16_8(wp + j, w0, w1);
                u32 sm_v = (j >> 5u) * 9u + ((j & 31u) >> 2u);
#pragma unroll
                for (u32 r = 0u; r < RM; r++)
                    if (r < active_m) acc[r] = kd_fma8(acc[r], w0, w1, sm_x[r][sm_v], sm_x[r][sm_v + 1u]);
            }
        }
        if (k_base + 128ull < u64(k)) __syncthreads();
    }
#pragma unroll
    for (u32 r = 0u; r < RM; r++) if (r < active_m) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
    }
    if (col_ok && sub_lane == 0u) {
        float bias = kd_ld1(dt_bias, col, (flags & KD_BIAS_BF16) != 0u);
        float a_exp = expf(kd_ld1(a_log, col / u64(head_dim), (flags & KD_ALOG_BF16) != 0u));
        if ((flags & KD_R_EXP) != 0u) a_exp = kd_round_bf16(a_exp);
        bool out_bf16 = (flags & KD_OUT_BF16) != 0u;
#pragma unroll
        for (u32 r = 0u; r < RM; r++)
            if (r < active_m) kd_st1(out, (m0 + u64(r)) * u64(n) + col, kd_epilogue(acc[r], bias, a_exp, scale), out_bf16);
    }
}

TESSERA_FN float kb_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

template <bool X_BF16, bool W_MX8>
TESSERA_FN void kb_run(
    const u8* __restrict__ x, const u8* __restrict__ w_fa, const u8* __restrict__ w_b,
    u8* __restrict__ fa_out, u8* __restrict__ rate_out, u32 n_fa, u32 n_b, u32 k, u32 flags) {
    __shared__ float sm[KDA_BFA_WARPS * KDA_BFA_ROWS];
    u64 bid = u64(blockIdx.x);
    if (bid >= u64(n_fa) + u64(n_b)) return;
    bool is_b = bid >= u64(n_fa);
    u64 col = is_b ? (bid - u64(n_fa)) : bid, cur_n = is_b ? u64(n_b) : u64(n_fa);
    const u8* w_raw = is_b ? w_b : w_fa;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    float acc[KDA_BFA_ROWS];
#pragma unroll
    for (u32 r = 0u; r < KDA_BFA_ROWS; r++) acc[r] = 0.0f;

    if constexpr (W_MX8) {
#if defined(KDA_BFA_PLANAR)
        (void)cur_n;
        u64 count = __ldg(reinterpret_cast<const unsigned long long*>(w_raw));
        const u8* cp = w_raw + 128ull + col * u64(k);
        const u8* sp = w_raw + 128ull + count + col * u64(k >> 5u);
        bool cp_a16 = (reinterpret_cast<u64>(cp) & 15ull) == 0ull;
        u64 pol = kd_evict_pol();
        for (u64 off = u64(warp << 9u) + u64(lane << 4u); off < u64(k); off += u64(KDA_BFA_WARPS << 9u)) {
            float sc = kd_e8m0(__ldg(sp + (off >> 5u)));
            uint4 qv = kd_ld_evict4_safe(cp, off, u64(k), pol, cp_a16);
            // Limit live weights for larger F32 tiles.
            constexpr int unroll_halves = X_BF16 || KDA_BFA_ROWS <= 4u ? 2 : 1;
#pragma unroll unroll_halves
            for (u32 half = 0u; half < 2u; half++) {
                float4 w0 = kd_scale_w4(half ? qv.z : qv.x, sc);
                float4 w1 = kd_scale_w4(half ? qv.w : qv.y, sc);
#pragma unroll
                for (u32 r = 0u; r < KDA_BFA_ROWS; r++) {
                    u64 x_idx = u64(r) * u64(k) + off + half * 8u;
                    acc[r] = kd_fma8(acc[r], w0, w1, kd_ld4(x, x_idx, X_BF16), kd_ld4(x, x_idx + 4ull, X_BF16));
                }
            }
        }
#else
        u32 nblk = k >> 5u, sub = lane & 3u, sub_off = sub << 3u;
        const u8* w_row = w_raw + col * (u64(nblk) * 33ull);
        u32 g_init = (warp << 3u) + (lane >> 2u), g_step = KDA_BFA_WARPS << 3u;
        for (u64 g = u64(g_init); g < u64(nblk); g += u64(g_step)) {
            const u8* gp = w_row + g * 33ull;
            float sc = kd_e8m0(__ldg(gp));
            bool safe = (col + 1ull < cur_n) || (g + 1ull < u64(nblk)) || (sub < 3u);
            float4 w0, w1;
            kd_ld_mx8_8(gp + 1u + sub_off, safe, sc, w0, w1);
            u64 k_off = (g << 5u) + u64(sub_off);
#pragma unroll
            for (u32 r = 0u; r < KDA_BFA_ROWS; r++) {
                u64 x_idx = u64(r) * u64(k) + k_off;
                acc[r] = kd_fma8(acc[r], w0, w1, kd_ld4(x, x_idx, X_BF16), kd_ld4(x, x_idx + 4ull, X_BF16));
            }
        }
#endif
    } else {
        const u16* w_row = reinterpret_cast<const u16*>(w_raw) + col * u64(k);
        u64 step = u64(KDA_BFA_THREADS) << 3u;
        for (u64 i = u64(tid) << 3u; i < u64(k); i += step) {
            float4 w0, w1;
            kd_ld_bf16_8(w_row + i, w0, w1);
#pragma unroll
            for (u32 r = 0u; r < KDA_BFA_ROWS; r++) {
                u64 x_idx = u64(r) * u64(k) + i;
                acc[r] = kd_fma8(acc[r], w0, w1, kd_ld4(x, x_idx, X_BF16), kd_ld4(x, x_idx + 4ull, X_BF16));
            }
        }
    }
#pragma unroll
    for (u32 r = 0u; r < KDA_BFA_ROWS; r++) {
        float ws = kb_warp_sum(acc[r]);
        if (lane == 0u) sm[warp * KDA_BFA_ROWS + r] = ws;
    }
    __syncthreads();
    if (tid < KDA_BFA_ROWS) {
        float s = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < KDA_BFA_WARPS; wi++) s += sm[wi * KDA_BFA_ROWS + tid];
        if (is_b) kd_st1(rate_out, u64(tid) * u64(n_b) + col, 1.0f / (1.0f + expf(-s)), (flags & KB_RATE_BF16) != 0u);
        else reinterpret_cast<float*>(fa_out)[u64(tid) * u64(n_fa) + col] = ((flags & KB_R_FA) != 0u) ? kd_round_bf16(s) : s;
    }
}
}  // namespace
using tessera::u32;
using tessera::u8;
#define KD_DEC_ENTRY(NAME, MX8, RM) extern "C" __global__ __launch_bounds__(KDA_DEC_THREADS, KDA_DEC_BLK) void NAME( \
    const u8* __restrict__ x, const u8* __restrict__ w, const u8* __restrict__ b, const u8* __restrict__ a, \
    u8* __restrict__ o, u32 m, u32 n, u32 k, u32 hd, float s, u32 f) { kd_decay_body<MX8, RM>(x, w, b, a, o, m, n, k, hd, s, f); }
#if defined(KDA_DEC_PLANAR)
#if !defined(KDA_DEC_RM) || KDA_DEC_RM == 1
KD_DEC_ENTRY(cuda_kda_dec_mx8p_m1, true, 1u)
#endif
#if !defined(KDA_DEC_RM) || KDA_DEC_RM == 4
KD_DEC_ENTRY(cuda_kda_dec_mx8p_m4, true, 4u)
#endif
#if !defined(KDA_DEC_RM) || KDA_DEC_RM == 8
KD_DEC_ENTRY(cuda_kda_dec_mx8p_m8, true, 8u)
#endif
#else
KD_DEC_ENTRY(cuda_kda_dec_mx8_m1, true, 1u)
KD_DEC_ENTRY(cuda_kda_dec_mx8_m4, true, 4u)
KD_DEC_ENTRY(cuda_kda_dec_mx8_m8, true, 8u)
#endif
KD_DEC_ENTRY(cuda_kda_dec_bf16_m1, false, 1u)
KD_DEC_ENTRY(cuda_kda_dec_bf16_m4, false, 4u)
KD_DEC_ENTRY(cuda_kda_dec_bf16_m8, false, 8u)
#define KD_TC_ENTRY(NAME, TM, NT, BK) extern "C" __global__ __launch_bounds__(KDA_DEC_THREADS, KDA_DEC_BLK) void NAME( \
    const u8* __restrict__ x, const u8* __restrict__ w, const u8* __restrict__ b, const u8* __restrict__ a, \
    u8* __restrict__ o, u32 m, u32 n, u32 k, u32 hd, float s, u32 f) { kd_decay_tc_body<TM, NT, BK>(x, w, b, a, o, m, n, k, hd, s, f); }
KD_TC_ENTRY(cuda_kda_dec_bf16_tc32, 32u, 1u, 128u)
KD_TC_ENTRY(cuda_kda_dec_bf16_tc64, 64u, 2u, 64u)
#undef KD_TC_ENTRY
#define KB_ENTRY(NAME, XBF, MX8) extern "C" __global__ __launch_bounds__(KDA_BFA_THREADS, KDA_BFA_BLK) void NAME( \
    const u8* __restrict__ x, const u8* __restrict__ wf, const u8* __restrict__ wb, u8* __restrict__ fo, \
    u8* __restrict__ ro, u32 nf, u32 nb, u32 k, u32 f) { kb_run<XBF, MX8>(x, wf, wb, fo, ro, nf, nb, k, f); }
#if defined(KDA_BFA_PLANAR)
KB_ENTRY(cuda_kda_bfa_mx8p_f32, false, true)
KB_ENTRY(cuda_kda_bfa_mx8p_bf16, true, true)
#else
KB_ENTRY(cuda_kda_bfa_mx8_f32, false, true)
KB_ENTRY(cuda_kda_bfa_mx8_bf16, true, true)
#endif
KB_ENTRY(cuda_kda_bfa_bf16_f32, false, false)
KB_ENTRY(cuda_kda_bfa_bf16_bf16, true, false)
#undef KD_DEC_ENTRY
#undef KB_ENTRY
#endif
