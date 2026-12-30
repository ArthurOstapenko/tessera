// tessera:safe_math
// Fused Metal DSpark shortlist kernels.

#include <metal_stdlib>

using namespace metal;

#include <tessera/1/num>

constant constexpr uint MDS_MAX_WARPS = 8u;
constant constexpr uint MDS_FLAG_W2_INT4 = 2048u;
constant constexpr uint MDS_FLAG_W1_INT4 = 4096u;
constant constexpr uint MDS_FLAG_USE_SMEM = 8192u;

static inline float mds_neg_inf() {
    return as_type<float>(0xff800000u);
}

static inline float mds_round(float x, bool bf16) {
    return bf16 ? from_bf16(to_bf16(x)) : x;
}

static inline void mds_st1(device uchar *p, ulong o, float v, bool bf16) {
    if (bf16) {
        ((device ushort *)p)[o] = to_bf16(v);
        return;
    }
    ((device float *)p)[o] = v;
}

static inline float mds_tanh(float x) {
    if (isnan(x)) return x;
    if (x >= 10.0f) return 1.0f;
    if (x <= -10.0f) return -1.0f;
    return tanh(x);
}

static inline float mds_sigmoid(float z) {
    return 1.0f / (1.0f + exp(-z));
}

static inline half4 mds_int4_x4(ushort v) {
    ushort2 lo = ushort2(v & 0xFu, (v >> 4u) & 0xFu) | ushort2(0x6400u);
    ushort2 hi = ushort2((v >> 8u) & 0xFu, v >> 12u) | ushort2(0x6400u);
    return half4(as_type<half2>(lo), as_type<half2>(hi)) - half4(1032.0h);
}

static inline float mds_dot4(float4 a, float4 b, float acc) {
    acc = fma(a.x, b.x, acc);
    acc = fma(a.y, b.y, acc);
    acc = fma(a.z, b.z, acc);
    return fma(a.w, b.w, acc);
}

static inline float mds_dot_bf16x8(ulong2 r, float4 x0, float4 x1, float acc) {
    float4 w0 = as_type<float4>(uint4(as_type<ushort4>(r.x)) << 16u);
    float4 w1 = as_type<float4>(uint4(as_type<ushort4>(r.y)) << 16u);
    return mds_dot4(w1, x1, mds_dot4(w0, x0, acc));
}

static inline float mds_dot_bf16p(ulong2 a, ulong2 b, float acc) {
    float4 a0 = as_type<float4>(uint4(as_type<ushort4>(a.x)) << 16u);
    float4 a1 = as_type<float4>(uint4(as_type<ushort4>(a.y)) << 16u);
    float4 b0 = as_type<float4>(uint4(as_type<ushort4>(b.x)) << 16u);
    float4 b1 = as_type<float4>(uint4(as_type<ushort4>(b.y)) << 16u);
    return mds_dot4(a1, b1, mds_dot4(a0, b0, acc));
}

static inline float4 mds_ld4_w(
    device const uchar *w, ulong elem_base, uint c, bool bf16, bool is_int4, bool round_r) {
    if (is_int4) {
        device const uchar *gp = w + ((elem_base + ulong(c)) >> 5ul) * 18ul;
        float sc = float(*(device const half *)gp);
        ushort pk = *(device const ushort *)(gp + 2u + (((c >> 2u) & 7u) << 1u));
        return float4(mds_int4_x4(pk)) * sc;
    }
    float4 v = load4(w, elem_base + ulong(c), bf16);
    if (round_r && !bf16) {
        v = float4(
            from_bf16(to_bf16(v.x)),
            from_bf16(to_bf16(v.y)),
            from_bf16(to_bf16(v.z)),
            from_bf16(to_bf16(v.w)));
    }
    return v;
}

static inline void mds_load_x(
    threadgroup float *sm_x,
    device const uchar *w1,
    ulong w1_base,
    uint rank,
    uint tid,
    uint tgsz,
    uint flags,
    bool valid_tok) {
    bool w1_bf16 = (flags & 1u) != 0u;
    bool emb_r = (flags & 32u) != 0u;
    bool w1_int4 = (flags & MDS_FLAG_W1_INT4) != 0u;
    if (!valid_tok) {
        for (uint c = tid; c < rank; c += tgsz) {
            sm_x[c] = 0.0f;
        }
        return;
    }
    if (w1_int4) {
        device const uchar *w_row = w1 + (w1_base >> 5ul) * 18ul;
        for (uint c = tid * 4u; c < rank; c += tgsz * 4u) {
            device const uchar *gp = w_row + ulong(c >> 5u) * 18ul;
            float sc = float(*(device const half *)gp);
            ushort pk = *(device const ushort *)(gp + 2u + (((c >> 2u) & 7u) << 1u));
            *(threadgroup float4 *)(sm_x + c) = float4(mds_int4_x4(pk)) * sc;
        }
        return;
    }
    if (w1_bf16 && (rank & 7u) == 0u) {
        device const ushort *wp = (device const ushort *)w1 + w1_base;
        for (uint c = tid * 8u; c < rank; c += tgsz * 8u) {
            ulong2 r = *(device const ulong2 *)(wp + c);
            *(threadgroup float4 *)(sm_x + c) =
                as_type<float4>(uint4(as_type<ushort4>(r.x)) << 16u);
            *(threadgroup float4 *)(sm_x + c + 4u) =
                as_type<float4>(uint4(as_type<ushort4>(r.y)) << 16u);
        }
        return;
    }
    if (!w1_bf16 && !emb_r && (rank & 3u) == 0u) {
        device const float *wp = (device const float *)w1 + w1_base;
        for (uint c = tid * 4u; c < rank; c += tgsz * 4u) {
            *(threadgroup float4 *)(sm_x + c) = *(device const float4 *)(wp + c);
        }
        return;
    }
    for (uint c = tid; c < rank; c += tgsz) {
        sm_x[c] = mds_round(load1(w1, w1_base + ulong(c), w1_bf16), emb_r);
    }
}

static inline float mds_dot_row(
    threadgroup const float *sm_x,
    device const uchar *w1,
    ulong w1_base,
    device const uchar *w2,
    ulong w2_base,
    uint rank,
    uint lane,
    uint flags,
    bool use_smem) {
    bool w1_bf16 = (flags & 1u) != 0u;
    bool w2_bf16 = (flags & 2u) != 0u;
    bool emb_r = (flags & 32u) != 0u;
    bool w2_r = (flags & 64u) != 0u;
    bool w2_int4 = (flags & MDS_FLAG_W2_INT4) != 0u;
    bool w1_int4 = (flags & MDS_FLAG_W1_INT4) != 0u;
    float acc = 0.0f;
    if (use_smem) {
        if (w2_int4) {
            device const uchar *w_row = w2 + (w2_base >> 5ul) * 18ul;
            uint nib_off = 2u + ((lane & 7u) << 1u);
            for (uint c = lane * 4u; c < rank; c += 128u) {
                device const uchar *gp = w_row + ulong(c >> 5u) * 18ul;
                float sc = float(*(device const half *)gp);
                ushort pk = *(device const ushort *)(gp + nib_off);
                float4 wv = float4(mds_int4_x4(pk)) * sc;
                float4 xv = *(threadgroup const float4 *)(sm_x + c);
                acc = mds_dot4(wv, xv, acc);
            }
        } else if (w2_bf16 && (rank & 7u) == 0u) {
            device const ushort *wp = (device const ushort *)w2 + w2_base;
            for (uint c = lane * 8u; c < rank; c += 256u) {
                ulong2 r = *(device const ulong2 *)(wp + c);
                float4 x0 = *(threadgroup const float4 *)(sm_x + c);
                float4 x1 = *(threadgroup const float4 *)(sm_x + c + 4u);
                acc = mds_dot_bf16x8(r, x0, x1, acc);
            }
        } else if (!w2_bf16 && !w2_r && (rank & 3u) == 0u) {
            device const float *wp = (device const float *)w2 + w2_base;
            for (uint c = lane * 4u; c < rank; c += 128u) {
                float4 wv = *(device const float4 *)(wp + c);
                float4 xv = *(threadgroup const float4 *)(sm_x + c);
                acc = mds_dot4(wv, xv, acc);
            }
        } else {
            for (uint c = lane; c < rank; c += 32u) {
                float wv = mds_round(load1(w2, w2_base + ulong(c), w2_bf16), w2_r);
                acc = fma(wv, sm_x[c], acc);
            }
        }
    } else if (w2_int4 || w1_int4) {
        for (uint c = lane * 4u; c < rank; c += 128u) {
            float4 xv = mds_ld4_w(w1, w1_base, c, w1_bf16, w1_int4, emb_r);
            float4 wv = mds_ld4_w(w2, w2_base, c, w2_bf16, w2_int4, w2_r);
            acc = mds_dot4(wv, xv, acc);
        }
    } else {
        for (uint c = lane; c < rank; c += 32u) {
            float xv = mds_round(load1(w1, w1_base + ulong(c), w1_bf16), emb_r);
            float wv = mds_round(load1(w2, w2_base + ulong(c), w2_bf16), w2_r);
            acc = fma(wv, xv, acc);
        }
    }
    return simd_sum(acc);
}

static inline float mds_post(float base, float dot, uint flags, float mult, float cap) {
    bool dot_bf16 = (flags & 8u) != 0u;
    bool out_bf16 = (flags & 16u) != 0u;
    float v = base + mds_round(dot, dot_bf16);
    if (mult != 1.0f) {
        v *= mult;
    }
    if (cap > 0.0f) {
        v = mds_tanh(v * (1.0f / cap)) * cap;
    }
    return mds_round(v, out_bf16);
}

template <bool FINITE>
static inline void mds_better(thread float &bv, thread uint &bi, float v, uint i) {
    bool ok = FINITE ? isfinite(v) : (v > mds_neg_inf());
    if (ok && (v > bv || (v == bv && i < bi))) {
        bv = v;
        bi = i;
    }
}

template <bool FINITE>
static inline void mds_simd_arg(thread float &bv, thread uint &bi) {
    #pragma unroll
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(bv, off);
        uint oi = simd_shuffle_xor(bi, off);
        if (oi != 0xffffffffu) {
            mds_better<FINITE>(bv, bi, ov, oi);
        }
    }
}

// Non-contracted float ops for bit-exact sampling weights.
#pragma clang fp contract(off)
static inline float mds_s_floor(float max_val, float temp, float min_p_ln) {
    float floor_v = max_val - (20.0f * temp);
    if (min_p_ln > mds_neg_inf()) {
        floor_v = max(floor_v, max_val + (temp * min_p_ln));
    }
    return floor_v;
}

static inline float mds_s_exp(float x) {
    x = max(x, -87.0f);
    float n = floor((x * 1.442695f) + 0.5f);
    float r = (x - (n * 0.6933594f)) - (n * -2.1219444e-4f);
    float y = 1.9875691e-4f;
    y = (y * r) + 1.3981999e-3f;
    y = (y * r) + 8.333452e-3f;
    y = (y * r) + 4.1665796e-2f;
    y = (y * r) + 0.16666666f;
    y = (y * r) + 0.5f;
    y = ((y * (r * r)) + r) + 1.0f;
    uint two_n = uint(int(n) + 127) << 23u;
    return y * as_type<float>(two_n);
}

static inline float mds_s_weight(float v, float max_val, float temp) {
    if (v == max_val) return 1.0f;
    return mds_s_exp((v - max_val) / temp);
}
#pragma clang fp contract(on)

static inline float mds_fixed_scale(uint width) {
    uint w = (width > 0u) ? width : 1u;
    uint bits = 32u - clz(w);
    return as_type<float>((127u + (63u - bits)) << 23u);
}

static inline ulong mds_s_fix(float w, float scale) {
    return ulong(w * scale);
}

static inline uint mds_s_key(float v) {
    uint u = as_type<uint>(v);
    return ((u & 0x80000000u) != 0u) ? ~u : (u | 0x80000000u);
}

static inline bool mds_s_before(float va, uint ia, float vb, uint ib) {
    uint ka = mds_s_key(va);
    uint kb = mds_s_key(vb);
    return (ka > kb) || (ka == kb && ia < ib);
}

static inline ulong mds_ceil_mul(float top_p, ulong total) {
    if (total == 0ul || !(top_p > 0.0f)) return 0ul;
    if (top_p >= 1.0f) return total;
    uint bits = as_type<uint>(top_p);
    int exp = int((bits >> 23u) & 0xffu) - 127;
    ulong mant = (exp == -127) ? ulong(bits & 0x7fffffu) : ulong(0x800000u | (bits & 0x7fffffu));
    int rshift = (exp == -127) ? 149 : (23 - exp);
    ulong lo = total * mant;
    ulong hi = mulhi(total, mant);
    if (rshift >= 128) return ((hi | lo) != 0ul) ? 1ul : 0ul;
    if (rshift >= 64) {
        uint s = uint(rshift - 64);
        ulong q = hi >> s;
        ulong rem = lo | ((s > 0u) ? (hi & ((1ul << s) - 1ul)) : 0ul);
        return q + ((rem != 0ul) ? 1ul : 0ul);
    }
    uint s = uint(rshift);
    ulong q = (hi << (64u - s)) | (lo >> s);
    ulong rem = lo & ((1ul << s) - 1ul);
    return q + ((rem != 0ul) ? 1ul : 0ul);
}

// Double-float helpers emulate fp64 precision for Philox Gumbel-Max.
static inline float2 mds_qsum(float a, float b) {
    float s = a + b;
    return float2(s, b - (s - a));
}

static inline float2 mds_tsum(float a, float b) {
    float s = a + b;
    float v = s - a;
    return float2(s, (a - (s - v)) + (b - v));
}

static inline float2 mds_tprod(float a, float b) {
    float p = a * b;
    return float2(p, fma(a, b, -p));
}

static inline float2 mds_df_add(float2 a, float2 b) {
    float2 s = mds_tsum(a.x, b.x);
    float2 t = mds_tsum(a.y, b.y);
    s = mds_qsum(s.x, s.y + t.x);
    return mds_qsum(s.x, s.y + t.y);
}

static inline float2 mds_df_mul(float2 a, float2 b) {
    float2 p = mds_tprod(a.x, b.x);
    return mds_qsum(p.x, fma(a.x, b.y, fma(a.y, b.x, p.y)));
}

static inline float2 mds_df_div(float2 a, float2 b) {
    float q1 = a.x / b.x;
    float2 r = mds_df_add(a, -mds_df_mul(b, float2(q1, 0.0f)));
    float q2 = r.x / b.x;
    r = mds_df_add(r, -mds_df_mul(b, float2(q2, 0.0f)));
    float q3 = r.x / b.x;
    return mds_df_add(mds_qsum(q1, q2), float2(q3, 0.0f));
}

static inline float2 mds_df_ln(float2 m, int e) {
    if (m.x > 1.41421356f) {
        m *= 0.5f;
        e += 1;
    }
    float2 t = mds_df_div(mds_df_add(m, float2(-1.0f, 0.0f)), mds_df_add(m, float2(1.0f, 0.0f)));
    float2 t2 = mds_df_mul(t, t);
    float s2 = t2.x;
    float tail = fma(fma(fma(1.0f / 15.0f, s2, 1.0f / 13.0f), s2, 1.0f / 11.0f), s2, 1.0f / 9.0f);
    float2 p = mds_df_add(
        float2(0.1428571492433548f, -6.3862121e-9f), mds_df_mul(t2, float2(tail, 0.0f)));
    p = mds_df_add(float2(0.20000000298023224f, -2.9802322e-9f), mds_df_mul(t2, p));
    p = mds_df_add(float2(0.3333333432674408f, -9.9341075e-9f), mds_df_mul(t2, p));
    p = mds_df_add(float2(1.0f, 0.0f), mds_df_mul(t2, p));
    float2 lnm = mds_df_mul(t * 2.0f, p);
    float2 eln2 = mds_df_mul(float2(float(e), 0.0f), float2(0.6931471824645996f, -1.9046543e-9f));
    return mds_df_add(eln2, lnm);
}

static inline float2 mds_df_u64(ulong x, int exp_bias) {
    uint lz = clz(x);
    int e = (63 - int(lz)) + exp_bias;
    ulong norm = x << lz;
    float hi = float(uint(norm >> 40u)) * 1.1920928955078125e-7f;
    float lo = float(uint((norm >> 16u) & 0xffffffu)) * 7.105427357601002e-15f;
    return mds_df_ln(mds_qsum(hi, lo), e);
}

static inline float2 mds_philox(uint seed_lo, uint seed_hi, ulong pos, uint id) {
    uint c0 = id;
    uint c1 = uint(pos);
    uint c2 = uint(pos >> 32ul);
    uint c3 = 0u;
    uint k0 = seed_lo;
    uint k1 = seed_hi;
    for (int r = 0; r < 10; ++r) {
        uint p0_lo = 0xD2511F53u * c0;
        uint p0_hi = mulhi(0xD2511F53u, c0);
        uint p1_lo = 0xCD9E8D57u * c2;
        uint p1_hi = mulhi(0xCD9E8D57u, c2);
        c0 = p1_hi ^ c1 ^ k0;
        c1 = p1_lo;
        c2 = p0_hi ^ c3 ^ k1;
        c3 = p0_lo;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    ulong bits = ((ulong(c0) << 20ul) ^ ulong(c1 >> 12u)) & ((1ul << 52ul) - 1ul);
    ulong num = (bits << 1ul) | 1ul;
    float2 w;
    if (bits >= (1ul << 51ul)) {
        ulong comp = (1ul << 53ul) - num;
        if (comp < (1ul << 41ul)) {
            uint lz = clz(comp);
            int ev = (63 - int(lz)) - 53;
            ulong norm = comp << lz;
            float hi = float(uint(norm >> 40u)) * 1.1920928955078125e-7f;
            float lo = float(uint((norm >> 16u) & 0xffffffu)) * 7.105427357601002e-15f;
            float2 mv = mds_qsum(hi, lo);
            float2 v = float2(ldexp(mv.x, ev), ldexp(mv.y, ev));
            float2 v2 = mds_df_mul(v, v);
            float tail = fma(0.25f, v.x, 1.0f / 3.0f);
            float2 ser = mds_df_add(
                float2(1.0f, 0.0f),
                mds_df_add(v * 0.5f, mds_df_mul(v2, float2(tail, 0.0f))));
            w = mds_df_mul(v, ser);
        } else {
            w = -mds_df_u64(num, -53);
        }
    } else {
        w = -mds_df_u64(num, -53);
    }
    int ew = 0;
    (void)frexp(w.x, ew);
    float2 mw = float2(ldexp(w.x, 1 - ew), ldexp(w.y, 1 - ew));
    return -mds_df_ln(mw, ew - 1);
}

static inline void mds_g_better(
    thread float2 &bg, thread uint &bi, thread bool &bf, float2 g, uint i) {
    bool gt = (g.x > bg.x) || (g.x == bg.x && g.y > bg.y);
    bool eq = (g.x == bg.x) && (g.y == bg.y);
    if (!bf || gt || (eq && i < bi)) {
        bg = g;
        bi = i;
        bf = true;
    }
}

static inline void mds_simd_g(thread float2 &bg, thread uint &bi, thread bool &bf, uint lane) {
    #pragma unroll
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float ox = simd_shuffle_down(bg.x, off);
        float oy = simd_shuffle_down(bg.y, off);
        uint oi = simd_shuffle_down(bi, off);
        uint of = simd_shuffle_down(uint(bf), off);
        if (lane + uint(off) < 32u && of != 0u) {
            mds_g_better(bg, bi, bf, float2(ox, oy), oi);
        }
    }
}

struct MdsGumbelArgs {
    device const uint *cands;
    uint k;
    uint gk;
    uint vocab;
    uint seed_lo;
    uint seed_hi;
    ulong pos_step;
    float temp;
    uint top_k;
    float top_p;
    float min_p_ln;
};

static inline uint mds_gumbel_pick(
    MdsGumbelArgs ga,
    threadgroup float *sm_g_val,
    threadgroup uint *sm_g_id,
    threadgroup ulong *sm_g_q,
    threadgroup float *sm_v,
    threadgroup uint *sm_i,
    threadgroup float *sm_gh,
    threadgroup float *sm_gl,
    threadgroup uint *sm_gf,
    uint tid,
    uint tgsz) {
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    uint nwarps = tgsz >> 5u;

    // Find finite max score and argmax fallback.
    float lmax = mds_neg_inf();
    uint larg = 0xffffffffu;
    for (uint j = tid; j < ga.k; j += tgsz) {
        uint cid = ga.cands[j];
        float v = (cid < ga.vocab) ? sm_g_val[j] : mds_neg_inf();
        mds_better<true>(lmax, larg, v, cid);
    }
    mds_simd_arg<true>(lmax, larg);
    if (lane == 0u) {
        sm_v[sg] = lmax;
        sm_i[sg] = larg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float bv = (lane < nwarps) ? sm_v[lane] : mds_neg_inf();
        uint bi = (lane < nwarps) ? sm_i[lane] : 0xffffffffu;
        mds_simd_arg<true>(bv, bi);
        if (lane == 0u) {
            sm_v[0] = bv;
            sm_i[0] = bi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_v = sm_v[0];
    uint fallback_id = sm_i[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!isfinite(max_v) || fallback_id == 0xffffffffu) {
        return (ga.k > 0u) ? ga.cands[0] : 0u;
    }

    // Filter candidates by floor and count survivors.
    float floor_v = mds_s_floor(max_v, ga.temp, ga.min_p_ln);
    uint local_kept = 0u;
    for (uint idx = tid; idx < ga.gk; idx += tgsz) {
        float v = mds_neg_inf();
        uint cid = 0xffffffffu;
        if (idx < ga.k) {
            uint raw_id = ga.cands[idx];
            float raw_v = sm_g_val[idx];
            if (raw_id < ga.vocab && isfinite(raw_v) && raw_v >= floor_v) {
                v = raw_v;
                cid = raw_id;
                local_kept += 1u;
            }
        }
        sm_g_val[idx] = v;
        sm_g_id[idx] = cid;
    }
    uint sg_kept = simd_sum(local_kept);
    if (lane == 0u) {
        sm_i[sg] = sg_kept;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint sum = simd_sum((lane < nwarps) ? sm_i[lane] : 0u);
        if (lane == 0u) {
            sm_i[0] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint kept = sm_i[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kept <= 1u) {
        return fallback_id;
    }

    // Sort and truncate for top-k or top-p.
    bool need_topk = (ga.top_k > 0u) && (kept > ga.top_k);
    bool need_topp = (ga.top_p < 1.0f);
    uint lim = kept;
    uint n_scan = ga.k;
    if (need_topk || need_topp) {
        for (uint size = 2u; size <= ga.gk; size <<= 1u) {
            for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
                for (uint i = tid; i < ga.gk; i += tgsz) {
                    uint ixj = i ^ stride;
                    if (ixj > i) {
                        float va = sm_g_val[i];
                        uint ia = sm_g_id[i];
                        float vb = sm_g_val[ixj];
                        uint ib = sm_g_id[ixj];
                        bool asc_dir = (i & size) == 0u;
                        bool before = mds_s_before(va, ia, vb, ib);
                        if (asc_dir ? !before : before) {
                            sm_g_val[i] = vb;
                            sm_g_id[i] = ib;
                            sm_g_val[ixj] = va;
                            sm_g_id[ixj] = ia;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (need_topk) {
            lim = ga.top_k;
        }
        if (need_topp && lim > 1u) {
            float scale0 = mds_fixed_scale(kept);
            for (uint i = tid; i < lim; i += tgsz) {
                sm_g_q[i] = mds_s_fix(mds_s_weight(sm_g_val[i], max_v, ga.temp), scale0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                ulong total = 0ul;
                for (uint i = 0u; i < lim; ++i) {
                    total += sm_g_q[i];
                }
                ulong limit = mds_ceil_mul(ga.top_p, total);
                ulong acc = 0ul;
                uint keep = lim;
                for (uint i = 0u; i < lim; ++i) {
                    acc += sm_g_q[i];
                    if (acc >= limit) {
                        keep = i + 1u;
                        break;
                    }
                }
                sm_i[0] = (keep > 0u) ? keep : 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            lim = sm_i[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        n_scan = lim;
    }

    // Philox4x32 Gumbel-Max draw over retained candidates.
    float scale = mds_fixed_scale(lim);
    float2 best_g = float2(mds_neg_inf(), 0.0f);
    uint best_cid = fallback_id;
    bool found = false;
    for (uint i = tid; i < n_scan; i += tgsz) {
        uint cid = sm_g_id[i];
        if (cid == 0xffffffffu) continue;
        ulong q = mds_s_fix(mds_s_weight(sm_g_val[i], max_v, ga.temp), scale);
        if (q == 0ul) continue;
        float2 g = mds_df_add(
            mds_df_u64(q, 0), mds_philox(ga.seed_lo, ga.seed_hi, ga.pos_step, cid));
        mds_g_better(best_g, best_cid, found, g, cid);
    }
    mds_simd_g(best_g, best_cid, found, lane);
    if (lane == 0u) {
        sm_gh[sg] = best_g.x;
        sm_gl[sg] = best_g.y;
        sm_i[sg] = best_cid;
        sm_gf[sg] = uint(found);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float2 bg = (lane < nwarps) ? float2(sm_gh[lane], sm_gl[lane]) : float2(mds_neg_inf(), 0.0f);
        uint bi = (lane < nwarps) ? sm_i[lane] : fallback_id;
        bool bf = (lane < nwarps) ? (sm_gf[lane] != 0u) : false;
        mds_simd_g(bg, bi, bf, lane);
        if (lane == 0u) {
            sm_i[0] = bf ? bi : fallback_id;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint picked = sm_i[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return picked;
}

// Top-K shortlist Markov walk with fused w2 and Gumbel-Max.
kernel void metal_dspark_shortlist_walk(
    device const uint *block_tokens [[buffer(0)]],
    device const uchar *w1 [[buffer(1)]],
    device const uchar *w2_sub [[buffer(2)]],
    device const uchar *base_vals [[buffer(3)]],
    device const uint *cands [[buffer(4)]],
    device const uint *gumbel_params [[buffer(5)]],
    device uint *out_ids [[buffer(6)]],
    constant uint &picks [[buffer(7)]],
    constant uint &block_size [[buffer(8)]],
    constant uint &steps [[buffer(9)]],
    constant uint &k [[buffer(10)]],
    constant uint &rank [[buffer(11)]],
    constant uint &vocab [[buffer(12)]],
    constant uint &flags [[buffer(13)]],
    constant uint &mult_bits [[buffer(14)]],
    constant uint &cap_bits [[buffer(15)]],
    constant uint &gumbel_k [[buffer(16)]],
    threadgroup uchar *sm_dyn [[threadgroup(0)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]]) {
    uint p = tg;
    if (p >= picks) return;
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    uint nwarps = tgsz >> 5u;
    bool use_smem = (flags & MDS_FLAG_USE_SMEM) != 0u;
    bool check_pad = (flags & 256u) != 0u;
    bool fused_w2 = (flags & 512u) != 0u;
    bool has_gumbel = ((flags & 1024u) != 0u) && (gumbel_k > 0u);

    threadgroup float sm_v[MDS_MAX_WARPS];
    threadgroup uint sm_i[MDS_MAX_WARPS];
    threadgroup float sm_gh[MDS_MAX_WARPS];
    threadgroup float sm_gl[MDS_MAX_WARPS];
    threadgroup uint sm_gf[MDS_MAX_WARPS];
    threadgroup uint sm_prev;

    uint base_bytes = (max(use_smem ? (rank * 4u) : 0u, gumbel_k * 8u) + 15u) & ~15u;
    threadgroup float *sm_x = (threadgroup float *)sm_dyn;
    threadgroup ulong *sm_g_q = (threadgroup ulong *)sm_dyn;
    threadgroup float *sm_g_val = (threadgroup float *)(sm_dyn + base_bytes);
    threadgroup uint *sm_g_id = (threadgroup uint *)(sm_dyn + base_bytes + gumbel_k * 4u);

    uint g_seed_lo = 0u;
    uint g_seed_hi = 0u;
    ulong g_pos0 = 0ul;
    float g_temp = 0.0f;
    uint g_top_k = 0u;
    float g_top_p = 1.0f;
    float g_min_p_ln = mds_neg_inf();
    bool do_gumbel = false;
    if (has_gumbel) {
        device const uint *gp = gumbel_params + ulong(p) * 8ul;
        g_seed_lo = gp[0];
        g_seed_hi = gp[1];
        g_pos0 = ulong(gp[2]) | (ulong(gp[3]) << 32ul);
        g_temp = as_type<float>(gp[4]);
        g_top_k = gp[5];
        g_top_p = as_type<float>(gp[6]);
        g_min_p_ln = as_type<float>(gp[7]);
        do_gumbel = isfinite(g_temp) && (g_temp > 0.0f);
    }

    float mult = as_type<float>(mult_bits);
    float cap = as_type<float>(cap_bits);
    bool base_bf16 = (flags & 4u) != 0u;
    bool base_r = (flags & 128u) != 0u;

    for (uint s = 0u; s < steps; ++s) {
        uint prev_tok = (s == 0u) ? block_tokens[ulong(p) * ulong(block_size)] : sm_prev;
        bool valid_tok = prev_tok < vocab;
        ulong w1_base = valid_tok ? ulong(prev_tok) * ulong(rank) : 0ul;
        if (use_smem) {
            mds_load_x(sm_x, w1, w1_base, rank, tid, tgsz, flags, valid_tok);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float best_v = mds_neg_inf();
        uint best_j = 0xffffffffu;
        ulong row_base = (ulong(p) * ulong(steps) + ulong(s)) * ulong(k);
        for (uint j = sg; j < k; j += nwarps) {
            uint cid = cands[row_base + ulong(j)];
            if (check_pad && cid >= vocab) {
                if (do_gumbel && lane == 0u) {
                    sm_g_val[j] = mds_neg_inf();
                }
                continue;
            }
            ulong w2_base = fused_w2
                ? (ulong(cid < vocab ? cid : 0u) * ulong(rank))
                : ((row_base + ulong(j)) * ulong(rank));
            float dot = (valid_tok && (!fused_w2 || cid < vocab))
                ? mds_dot_row(sm_x, w1, w1_base, w2_sub, w2_base, rank, lane, flags, use_smem)
                : 0.0f;
            if (lane == 0u) {
                float b = mds_round(load1(base_vals, row_base + ulong(j), base_bf16), base_r);
                float v = mds_post(b, dot, flags, mult, cap);
                if (do_gumbel) {
                    sm_g_val[j] = v;
                } else {
                    mds_better<false>(best_v, best_j, v, j);
                }
            }
        }

        if (!do_gumbel) {
            if (lane == 0u) {
                sm_v[sg] = best_v;
                sm_i[sg] = best_j;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float bv = (lane < nwarps) ? sm_v[lane] : mds_neg_inf();
                uint bj = (lane < nwarps) ? sm_i[lane] : 0xffffffffu;
                mds_simd_arg<false>(bv, bj);
                if (lane == 0u) {
                    uint picked = (bj < k) ? cands[row_base + ulong(bj)] : 0u;
                    out_ids[ulong(p) * ulong(steps) + ulong(s)] = picked;
                    sm_prev = picked;
                }
            }
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MdsGumbelArgs ga = {
                cands + row_base, k, gumbel_k, vocab,
                g_seed_lo, g_seed_hi, g_pos0 + ulong(s),
                g_temp, g_top_k, g_top_p, g_min_p_ln,
            };
            uint picked = mds_gumbel_pick(
                ga, sm_g_val, sm_g_id, sm_g_q, sm_v, sm_i, sm_gh, sm_gl, sm_gf, tid, tgsz);
            if (tid == 0u) {
                out_ids[ulong(p) * ulong(steps) + ulong(s)] = picked;
                sm_prev = picked;
            }
        }
        if (s + 1u < steps) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Fused confidence head reading `w1` from anchor and `ids`.
kernel void metal_dspark_shortlist_conf(
    device const uchar *draft [[buffer(0)]],
    device const uchar *proj [[buffer(1)]],
    device const uchar *bias [[buffer(2)]],
    device const uchar *w1 [[buffer(3)]],
    device const uint *block_tokens [[buffer(4)]],
    device const uint *ids [[buffer(5)]],
    device uchar *out [[buffer(6)]],
    constant uint &picks [[buffer(7)]],
    constant uint &block_size [[buffer(8)]],
    constant uint &steps [[buffer(9)]],
    constant uint &hidden [[buffer(10)]],
    constant uint &rank [[buffer(11)]],
    constant uint &vocab [[buffer(12)]],
    constant uint &flags [[buffer(13)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]]) {
    uint row = tg;
    uint total = picks * steps;
    if (row >= total) return;
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    uint nwarps = tgsz >> 5u;
    uint p = row / steps;
    uint s = row % steps;

    bool draft_bf16 = (flags & 1u) != 0u;
    bool w1_bf16 = (flags & 2u) != 0u;
    bool proj_bf16 = (flags & 4u) != 0u;
    bool bias_bf16 = (flags & 8u) != 0u;
    bool out_bf16 = (flags & 16u) != 0u;
    bool dot_bf16 = (flags & 32u) != 0u;
    bool add_bf16 = (flags & 64u) != 0u;
    bool feat_bf16 = (flags & 128u) != 0u;
    bool w1_int4 = (flags & MDS_FLAG_W1_INT4) != 0u;

    uint prev_tok = (s == 0u)
        ? block_tokens[ulong(p) * ulong(block_size)]
        : ids[ulong(p) * ulong(steps) + ulong(s - 1u)];
    bool valid_tok = prev_tok < vocab;
    ulong d_off = ulong(row) * ulong(hidden);
    ulong w_off = valid_tok ? ulong(prev_tok) * ulong(rank) : 0ul;

    float acc = 0.0f;
    if (draft_bf16 && proj_bf16 && (hidden & 7u) == 0u) {
        device const ushort *dp = (device const ushort *)draft + d_off;
        device const ushort *pp = (device const ushort *)proj;
        for (uint c = tid * 8u; c < hidden; c += tgsz * 8u) {
            ulong2 dv = *(device const ulong2 *)(dp + c);
            ulong2 pv = *(device const ulong2 *)(pp + c);
            acc = mds_dot_bf16p(dv, pv, acc);
        }
    } else if (!draft_bf16 && !proj_bf16 && !feat_bf16 && (hidden & 3u) == 0u) {
        device const float *dp = (device const float *)draft + d_off;
        device const float *pp = (device const float *)proj;
        for (uint c = tid * 4u; c < hidden; c += tgsz * 4u) {
            acc = mds_dot4(*(device const float4 *)(dp + c), *(device const float4 *)(pp + c), acc);
        }
    } else {
        for (uint c = tid; c < hidden; c += tgsz) {
            float dv = mds_round(load1(draft, d_off + ulong(c), draft_bf16), feat_bf16);
            acc = fma(dv, load1(proj, ulong(c), proj_bf16), acc);
        }
    }

    if (valid_tok) {
        if (w1_int4) {
            device const uchar *w_row = w1 + (w_off >> 5ul) * 18ul;
            for (uint c = tid * 4u; c < rank; c += tgsz * 4u) {
                device const uchar *gp = w_row + ulong(c >> 5u) * 18ul;
                float sc = float(*(device const half *)gp);
                ushort pk = *(device const ushort *)(gp + 2u + (((c >> 2u) & 7u) << 1u));
                float4 ev = float4(mds_int4_x4(pk)) * sc;
                ulong p_off = ulong(hidden) + ulong(c);
                float4 pv = ((hidden & 3u) == 0u)
                    ? load4(proj, p_off, proj_bf16)
                    : float4(
                        load1(proj, p_off, proj_bf16),
                        load1(proj, p_off + 1ul, proj_bf16),
                        load1(proj, p_off + 2ul, proj_bf16),
                        load1(proj, p_off + 3ul, proj_bf16));
                acc = mds_dot4(ev, pv, acc);
            }
        } else if (w1_bf16 && proj_bf16 && (hidden & 7u) == 0u && (rank & 7u) == 0u) {
            device const ushort *wp = (device const ushort *)w1 + w_off;
            device const ushort *pp = (device const ushort *)proj + ulong(hidden);
            for (uint c = tid * 8u; c < rank; c += tgsz * 8u) {
                ulong2 ev = *(device const ulong2 *)(wp + c);
                ulong2 pv = *(device const ulong2 *)(pp + c);
                acc = mds_dot_bf16p(ev, pv, acc);
            }
        } else if (!w1_bf16 && !proj_bf16 && !feat_bf16 && (hidden & 3u) == 0u && (rank & 3u) == 0u) {
            device const float *wp = (device const float *)w1 + w_off;
            device const float *pp = (device const float *)proj + ulong(hidden);
            for (uint c = tid * 4u; c < rank; c += tgsz * 4u) {
                acc = mds_dot4(*(device const float4 *)(wp + c), *(device const float4 *)(pp + c), acc);
            }
        } else {
            for (uint c = tid; c < rank; c += tgsz) {
                float ev = mds_round(load1(w1, w_off + ulong(c), w1_bf16), feat_bf16);
                acc = fma(ev, load1(proj, ulong(hidden) + ulong(c), proj_bf16), acc);
            }
        }
    }

    threadgroup float sm_s[MDS_MAX_WARPS];
    float tot = simd_sum(acc);
    if (nwarps > 1u) {
        if (lane == 0u) {
            sm_s[sg] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            tot = simd_sum((lane < nwarps) ? sm_s[lane] : 0.0f);
        }
    }
    if (tid == 0u) {
        float dot = mds_round(tot, dot_bf16);
        float z = mds_round(dot + load1(bias, 0ul, bias_bf16), add_bf16);
        mds_st1(out, ulong(row), mds_sigmoid(z), out_bf16);
    }
}

// Parent-conditioned Markov branch scores on the Top-K shortlist.
kernel void metal_dspark_branch_score(
    device const uint *parents [[buffer(0)]],
    device const uchar *w1 [[buffer(1)]],
    device const uchar *w2_sub [[buffer(2)]],
    device const uchar *base_vals [[buffer(3)]],
    device uchar *out_scores [[buffer(4)]],
    constant uint &branches [[buffer(5)]],
    constant uint &k [[buffer(6)]],
    constant uint &rank [[buffer(7)]],
    constant uint &vocab [[buffer(8)]],
    constant uint &base_stride [[buffer(9)]],
    constant uint &w2_stride [[buffer(10)]],
    constant uint &k_tile [[buffer(11)]],
    constant uint &flags [[buffer(12)]],
    constant uint &mult_bits [[buffer(13)]],
    constant uint &cap_bits [[buffer(14)]],
    threadgroup float *sm_x [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgsz2 [[threads_per_threadgroup]]) {
    uint tgsz = tgsz2.x;
    uint b = tg.x;
    if (b >= branches) return;
    uint j_begin = (k_tile > 0u) ? (tg.y * k_tile) : 0u;
    if (j_begin >= k) return;
    uint j_end = (k_tile > 0u && j_begin + k_tile < k) ? (j_begin + k_tile) : k;
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    uint nwarps = tgsz >> 5u;
    bool use_smem = (flags & MDS_FLAG_USE_SMEM) != 0u;

    uint tok = parents[b];
    bool valid_tok = tok < vocab;
    ulong w1_base = valid_tok ? ulong(tok) * ulong(rank) : 0ul;
    if (use_smem) {
        mds_load_x(sm_x, w1, w1_base, rank, tid, tgsz, flags, valid_tok);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float mult = as_type<float>(mult_bits);
    float cap = as_type<float>(cap_bits);
    bool base_bf16 = (flags & 4u) != 0u;
    bool base_r = (flags & 128u) != 0u;
    bool out_bf16 = (flags & 16u) != 0u;
    for (uint j = j_begin + sg; j < j_end; j += nwarps) {
        ulong w2_base = ulong(b) * ulong(w2_stride) + ulong(j) * ulong(rank);
        float dot = valid_tok
            ? mds_dot_row(sm_x, w1, w1_base, w2_sub, w2_base, rank, lane, flags, use_smem)
            : 0.0f;
        if (lane == 0u) {
            float bv = mds_round(
                load1(base_vals, ulong(b) * ulong(base_stride) + ulong(j), base_bf16), base_r);
            mds_st1(
                out_scores, ulong(b) * ulong(k) + ulong(j),
                mds_post(bv, dot, flags, mult, cap), out_bf16);
        }
    }
}
