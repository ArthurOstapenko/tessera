// Fused HIP DSpark Top-K shortlist Markov and branch kernels.

#include <tessera/1/core>

#if defined(TESSERA_HIP)

using namespace tessera;

#define RDS_SMEM_RANK 1024u

#ifndef TESSERA_LANES
#define TESSERA_LANES 32u
#endif
#ifndef RDS_GUMBEL_K
#define RDS_GUMBEL_K 0u
#endif
#ifndef RDS_WALK_WAVES
#define RDS_WALK_WAVES 8u
#endif
#ifndef RDS_CONF_WAVES
#define RDS_CONF_WAVES 8u
#endif
#ifndef RDS_BRANCH_WAVES
#define RDS_BRANCH_WAVES 8u
#endif

#define RDS_WALK_THREADS (RDS_WALK_WAVES * TESSERA_LANES)
#define RDS_CONF_THREADS (RDS_CONF_WAVES * TESSERA_LANES)
#define RDS_BRANCH_THREADS (RDS_BRANCH_WAVES * TESSERA_LANES)

#if defined(RDS_WAVES_PER_EU) && RDS_WAVES_PER_EU > 0
#define RDS_OCC __attribute__((amdgpu_waves_per_eu(RDS_WAVES_PER_EU, 16)))
#else
#define RDS_OCC
#endif

#define RDS_WALK_BOUNDS __launch_bounds__(RDS_WALK_THREADS) RDS_OCC
#define RDS_CONF_BOUNDS __launch_bounds__(RDS_CONF_THREADS) RDS_OCC
#define RDS_BRANCH_BOUNDS __launch_bounds__(RDS_BRANCH_THREADS) RDS_OCC

namespace {

constexpr u32 RDS_LANE_MASK = TESSERA_LANES - 1u;

struct RdsFlags {
    u32 raw;
    TESSERA_FN bool has(u32 bit) const {
        return ((raw >> bit) & 1u) != 0u;
    }
};

union alignas(16) RdsWalkMem {
    float x[RDS_SMEM_RANK];
#if RDS_GUMBEL_K > 0u
    u64 q[RDS_GUMBEL_K];
    struct {
        double v[RDS_WALK_WAVES];
        u32 f[RDS_WALK_WAVES];
    } g;
#endif
};

TESSERA_FN float rds_neg_inf() {
    return prim::from_bits(0xff800000u);
}

TESSERA_FN float rds_ld1(const u8* buf, u64 idx, bool bf16) {
    return bf16 ? prim::from_bf16(reinterpret_cast<const u16*>(buf)[idx])
                : reinterpret_cast<const float*>(buf)[idx];
}

TESSERA_FN void rds_st1(u8* buf, u64 idx, float val, bool bf16) {
    if (bf16) {
        reinterpret_cast<u16*>(buf)[idx] = prim::to_bf16(val);
        return;
    }
    reinterpret_cast<float*>(buf)[idx] = val;
}

TESSERA_FN float rds_round(float x, bool bf16) {
    return bf16 ? prim::round_bf16(x) : x;
}

TESSERA_FN float rds_dot4(float acc, float4 a, float4 b) {
    return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, acc))));
}

TESSERA_FN float rds_dot8_bf16(float acc, uint4 pk, float4 x0, float4 x1) {
    float4 w0;
    float4 w1;
    prim::unpack_bf16x8(pk, w0, w1);
    return rds_dot4(rds_dot4(acc, w0, x0), w1, x1);
}

TESSERA_FN float rds_pair_bf16(float acc, uint4 a, uint4 b) {
    float4 a0;
    float4 a1;
    float4 b0;
    float4 b1;
    prim::unpack_bf16x8(a, a0, a1);
    prim::unpack_bf16x8(b, b0, b1);
    return rds_dot4(rds_dot4(acc, a0, b0), a1, b1);
}

TESSERA_FN float rds_sum_f32(float v) {
#if defined(__GFX12__) && TESSERA_LANES == 32
    return prim::wave_sum_f32(v);
#else
#pragma unroll
    for (u32 off = TESSERA_LANES >> 1u; off > 0u; off >>= 1u) {
        v += prim::wave_xor_f32(v, off);
    }
    return v;
#endif
}

#if RDS_GUMBEL_K > 0
TESSERA_FN u32 rds_sum_u32(u32 v) {
#pragma unroll
    for (u32 off = TESSERA_LANES >> 1u; off > 0u; off >>= 1u) {
        v += prim::wave_xor_u32(v, off);
    }
    return v;
}

TESSERA_FN double rds_xor_f64(double v, u32 off) {
    u64 bits = __builtin_bit_cast(u64, v);
    u32 lo = prim::wave_xor_u32(u32(bits), off);
    u32 hi = prim::wave_xor_u32(u32(bits >> 32u), off);
    return __builtin_bit_cast(double, u64(lo) | (u64(hi) << 32u));
}
#endif

template <bool FINITE>
TESSERA_FN void rds_upd_arg(float& bv, u32& bi, float v, u32 i) {
    bool ok = FINITE ? isfinite(v) : (v > rds_neg_inf());
    if (ok && (v > bv || (v == bv && i < bi))) {
        bv = v;
        bi = i;
    }
}

template <bool FINITE>
TESSERA_FN void rds_wave_arg(float& bv, u32& bi) {
#pragma unroll
    for (u32 off = TESSERA_LANES >> 1u; off > 0u; off >>= 1u) {
        float ov = prim::wave_xor_f32(bv, off);
        u32 oi = prim::wave_xor_u32(bi, off);
        if (oi != 0xffffffffu) {
            rds_upd_arg<FINITE>(bv, bi, ov, oi);
        }
    }
}

TESSERA_FN void rds_fill_x(
    float* smem_x,
    const u8* w1,
    u64 w1_base,
    u32 rank,
    u32 tid,
    u32 threads,
    RdsFlags fl,
    bool valid) {
    bool w1_bf16 = fl.has(0u);
    bool emb_r = fl.has(5u);
    if (w1_bf16 && (rank & 7u) == 0u) {
        const u16* wp = reinterpret_cast<const u16*>(w1) + w1_base;
        for (u32 c = tid * 8u; c < rank; c += threads * 8u) {
            float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (valid) {
                prim::unpack_bf16x8(*reinterpret_cast<const uint4*>(wp + c), x0, x1);
            }
            *reinterpret_cast<float4*>(smem_x + c) = x0;
            *reinterpret_cast<float4*>(smem_x + c + 4u) = x1;
        }
        return;
    }
    if (!w1_bf16 && !emb_r && (rank & 3u) == 0u) {
        const float* wp = reinterpret_cast<const float*>(w1) + w1_base;
        for (u32 c = tid * 4u; c < rank; c += threads * 4u) {
            *reinterpret_cast<float4*>(smem_x + c) = valid
                ? *reinterpret_cast<const float4*>(wp + c)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }
    for (u32 c = tid; c < rank; c += threads) {
        smem_x[c] = valid ? rds_round(rds_ld1(w1, w1_base + c, w1_bf16), emb_r) : 0.0f;
    }
}

TESSERA_FN float rds_dot_row(
    const float* smem_x,
    const u8* w1,
    u64 w1_base,
    const u8* w2,
    u64 w2_base,
    u32 rank,
    u32 lane,
    RdsFlags fl,
    bool use_smem) {
    bool w1_bf16 = fl.has(0u);
    bool w2_bf16 = fl.has(1u);
    bool emb_r = fl.has(5u);
    bool w2_r = fl.has(6u);
    float acc = 0.0f;
    if (use_smem) {
        if (w2_bf16 && (rank & 7u) == 0u) {
            const u16* wp = reinterpret_cast<const u16*>(w2) + w2_base;
            for (u32 c = lane * 8u; c < rank; c += TESSERA_LANES * 8u) {
                uint4 pk = *reinterpret_cast<const uint4*>(wp + c);
                float4 x0 = *reinterpret_cast<const float4*>(smem_x + c);
                float4 x1 = *reinterpret_cast<const float4*>(smem_x + c + 4u);
                acc = rds_dot8_bf16(acc, pk, x0, x1);
            }
        } else if (!w2_bf16 && !w2_r && (rank & 3u) == 0u) {
            const float* wp = reinterpret_cast<const float*>(w2) + w2_base;
            for (u32 c = lane * 4u; c < rank; c += TESSERA_LANES * 4u) {
                float4 wv = *reinterpret_cast<const float4*>(wp + c);
                float4 xv = *reinterpret_cast<const float4*>(smem_x + c);
                acc = rds_dot4(acc, wv, xv);
            }
        } else {
            for (u32 c = lane; c < rank; c += TESSERA_LANES) {
                acc = fmaf(rds_round(rds_ld1(w2, w2_base + c, w2_bf16), w2_r), smem_x[c], acc);
            }
        }
    } else if (w1_bf16 && w2_bf16 && (rank & 7u) == 0u) {
        const u16* x_ptr = reinterpret_cast<const u16*>(w1) + w1_base;
        const u16* w_ptr = reinterpret_cast<const u16*>(w2) + w2_base;
        for (u32 c = lane * 8u; c < rank; c += TESSERA_LANES * 8u) {
            uint4 xv = *reinterpret_cast<const uint4*>(x_ptr + c);
            uint4 wv = *reinterpret_cast<const uint4*>(w_ptr + c);
            acc = rds_pair_bf16(acc, xv, wv);
        }
    } else {
        for (u32 c = lane; c < rank; c += TESSERA_LANES) {
            float xv = rds_round(rds_ld1(w1, w1_base + c, w1_bf16), emb_r);
            float wv = rds_round(rds_ld1(w2, w2_base + c, w2_bf16), w2_r);
            acc = fmaf(wv, xv, acc);
        }
    }
    return rds_sum_f32(acc);
}

TESSERA_FN float rds_post(float base, float dot, RdsFlags fl, float mult, float cap) {
    float v = base + rds_round(dot, fl.has(3u));
    if (mult != 1.0f) {
        v *= mult;
    }
    if (cap > 0.0f) {
        v = prim::fast_tanh(v * (1.0f / cap)) * cap;
    }
    return rds_round(v, fl.has(4u));
}

#if RDS_GUMBEL_K > 0u

// Unfused F32 arithmetic matching host sampling steps.
TESSERA_FN float rds_mul(float a, float b) {
#pragma clang fp contract(off)
    return a * b;
}

TESSERA_FN float rds_add(float a, float b) {
#pragma clang fp contract(off)
    return a + b;
}

TESSERA_FN float rds_sub(float a, float b) {
#pragma clang fp contract(off)
    return a - b;
}

TESSERA_FN float rds_div(float a, float b) {
    return a / b;
}

TESSERA_FN float rds_floor(float max_val, float temp, float min_p_ln) {
    float floor_v = rds_sub(max_val, rds_mul(20.0f, temp));
    if (min_p_ln > rds_neg_inf()) {
        floor_v = fmaxf(floor_v, rds_add(max_val, rds_mul(temp, min_p_ln)));
    }
    return floor_v;
}

TESSERA_FN float rds_exp(float x) {
    x = fmaxf(x, -87.0f);
    float n = floorf(rds_add(rds_mul(x, 1.442695f), 0.5f));
    float r = rds_sub(rds_sub(x, rds_mul(n, 0.6933594f)), rds_mul(n, -2.1219444e-4f));
    float y = 1.9875691e-4f;
    y = rds_add(rds_mul(y, r), 1.3981999e-3f);
    y = rds_add(rds_mul(y, r), 8.333452e-3f);
    y = rds_add(rds_mul(y, r), 4.1665796e-2f);
    y = rds_add(rds_mul(y, r), 0.16666666f);
    y = rds_add(rds_mul(y, r), 0.5f);
    y = rds_add(rds_add(rds_mul(y, rds_mul(r, r)), r), 1.0f);
    u32 two_n = u32(int(n) + 127) << 23u;
    return rds_mul(y, prim::from_bits(two_n));
}

TESSERA_FN float rds_weight(float v, float max_val, float temp) {
    if (v == max_val) {
        return 1.0f;
    }
    return rds_exp(rds_div(rds_sub(v, max_val), temp));
}

TESSERA_FN float rds_scale(u32 width) {
    u32 w = width > 0u ? width : 1u;
    u32 bits = 32u - u32(__builtin_clz(w));
    return prim::from_bits((127u + (63u - bits)) << 23u);
}

TESSERA_FN u32 rds_key(float v) {
    u32 u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

TESSERA_FN bool rds_before(float va, u32 ia, float vb, u32 ib) {
    u32 ka = rds_key(va);
    u32 kb = rds_key(vb);
    return (ka > kb) || (ka == kb && ia < ib);
}

TESSERA_FN double rds_philox(u32 seed_lo, u32 seed_hi, u64 pos, u32 id) {
    u32 c0 = id;
    u32 c1 = u32(pos);
    u32 c2 = u32(pos >> 32u);
    u32 c3 = 0u;
    u32 k0 = seed_lo;
    u32 k1 = seed_hi;
#pragma unroll 1
    for (int r = 0; r < 10; ++r) {
        u64 p0 = u64(0xD2511F53u) * u64(c0);
        u64 p1 = u64(0xCD9E8D57u) * u64(c2);
        c0 = u32(p1 >> 32u) ^ c1 ^ k0;
        c1 = u32(p1);
        c2 = u32(p0 >> 32u) ^ c3 ^ k1;
        c3 = u32(p0);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    u64 bits = ((u64(c0) << 20u) ^ u64(c1 >> 12u)) & ((1ull << 52u) - 1ull);
    double u = (double(bits) + 0.5) * (1.0 / double(1ull << 52u));
    return -log(-log(u));
}

TESSERA_FN void rds_upd_gumbel(double& bg, u32& bi, bool& bf, double g, u32 i) {
    if (!bf || g > bg || (g == bg && i < bi)) {
        bg = g;
        bi = i;
        bf = true;
    }
}

TESSERA_FN void rds_wave_gumbel(double& bg, u32& bi, bool& bf) {
#pragma unroll
    for (u32 off = TESSERA_LANES >> 1u; off > 0u; off >>= 1u) {
        double og = rds_xor_f64(bg, off);
        u32 oi = prim::wave_xor_u32(bi, off);
        u32 of = prim::wave_xor_u32(u32(bf), off);
        if (of != 0u) {
            rds_upd_gumbel(bg, bi, bf, og, oi);
        }
    }
}

TESSERA_FN void rds_sort_pairs(float* vals, u32* ids, u32 tid) {
    for (u32 size = 2u; size <= RDS_GUMBEL_K; size <<= 1u) {
        for (u32 stride = size >> 1u; stride > 0u; stride >>= 1u) {
            for (u32 i = tid; i < RDS_GUMBEL_K; i += RDS_WALK_THREADS) {
                u32 ixj = i ^ stride;
                if (ixj > i) {
                    float va = vals[i];
                    u32 ia = ids[i];
                    float vb = vals[ixj];
                    u32 ib = ids[ixj];
                    bool asc = (i & size) == 0u;
                    bool before = rds_before(va, ia, vb, ib);
                    if (asc ? !before : before) {
                        vals[i] = vb;
                        ids[i] = ib;
                        vals[ixj] = va;
                        ids[ixj] = ia;
                    }
                }
            }
            prim::lds_barrier();
        }
    }
}

struct RdsGumbelCfg {
    u32 seed_lo;
    u32 seed_hi;
    u64 pos;
    float temp;
    u32 top_k;
    float top_p;
    float min_p_ln;
};

TESSERA_FN u32 rds_gumbel_pick(
    float* g_val,
    u32* g_id,
    RdsWalkMem& mem,
    float* red_v,
    u32* red_i,
    const u32* row_cands,
    u32 k,
    u32 vocab,
    u32 tid,
    u32 wave,
    u32 lane,
    RdsGumbelCfg cfg) {
    // Find finite maximum score and smallest-id fallback.
    float lmax = rds_neg_inf();
    u32 larg = 0xffffffffu;
    for (u32 j = tid; j < k; j += RDS_WALK_THREADS) {
        u32 cid = row_cands[j];
        float v = (cid < vocab) ? g_val[j] : rds_neg_inf();
        rds_upd_arg<true>(lmax, larg, v, cid);
    }
    rds_wave_arg<true>(lmax, larg);
    if (lane == 0u) {
        red_v[wave] = lmax;
        red_i[wave] = larg;
    }
    prim::lds_barrier();
    if (wave == 0u) {
        float bv = (lane < RDS_WALK_WAVES) ? red_v[lane] : rds_neg_inf();
        u32 bi = (lane < RDS_WALK_WAVES) ? red_i[lane] : 0xffffffffu;
        rds_wave_arg<true>(bv, bi);
        if (lane == 0u) {
            red_v[0] = bv;
            red_i[0] = bi;
        }
    }
    prim::lds_barrier();
    float max_v = red_v[0];
    u32 fallback_id = red_i[0];
    prim::lds_barrier();
    if (!isfinite(max_v) || fallback_id == 0xffffffffu) {
        return (k > 0u) ? row_cands[0] : 0u;
    }

    // Filter candidates by floor and count survivors.
    float floor_v = rds_floor(max_v, cfg.temp, cfg.min_p_ln);
    u32 local_kept = 0u;
    for (u32 idx = tid; idx < RDS_GUMBEL_K; idx += RDS_WALK_THREADS) {
        float v = rds_neg_inf();
        u32 cid = 0xffffffffu;
        if (idx < k) {
            u32 raw_id = row_cands[idx];
            float raw_v = g_val[idx];
            if (raw_id < vocab && isfinite(raw_v) && raw_v >= floor_v) {
                v = raw_v;
                cid = raw_id;
                local_kept += 1u;
            }
        }
        g_val[idx] = v;
        g_id[idx] = cid;
    }
    local_kept = rds_sum_u32(local_kept);
    if (lane == 0u) {
        red_i[wave] = local_kept;
    }
    prim::lds_barrier();
    if (wave == 0u) {
        u32 sum = (lane < RDS_WALK_WAVES) ? red_i[lane] : 0u;
        sum = rds_sum_u32(sum);
        if (lane == 0u) {
            red_i[0] = sum;
        }
    }
    prim::lds_barrier();
    u32 kept = red_i[0];
    prim::lds_barrier();
    if (kept <= 1u) {
        return fallback_id;
    }

    // Sort and truncate for top-k or top-p.
    bool need_topk = (cfg.top_k > 0u) && (kept > cfg.top_k);
    bool need_topp = (cfg.top_p < 1.0f);
    u32 lim = kept;
    u32 n_scan = k;
    if (need_topk || need_topp) {
        rds_sort_pairs(g_val, g_id, tid);
        if (need_topk) {
            lim = cfg.top_k;
        }
        if (need_topp && lim > 1u) {
            float sc0 = rds_scale(kept);
            for (u32 i = tid; i < lim; i += RDS_WALK_THREADS) {
                mem.q[i] = u64(rds_weight(g_val[i], max_v, cfg.temp) * sc0);
            }
            prim::lds_barrier();
            if (tid == 0u) {
                u64 total = 0ull;
                for (u32 i = 0u; i < lim; ++i) {
                    total += mem.q[i];
                }
                double need_d = ceil(double(cfg.top_p) * double(total));
                u64 limit = (need_d > 0.0) ? u64(need_d) : 0ull;
                u64 acc = 0ull;
                u32 keep = lim;
                for (u32 i = 0u; i < lim; ++i) {
                    acc += mem.q[i];
                    if (acc >= limit) {
                        keep = i + 1u;
                        break;
                    }
                }
                red_i[0] = (keep > 0u) ? keep : 1u;
            }
            prim::lds_barrier();
            lim = red_i[0];
            prim::lds_barrier();
        }
        n_scan = lim;
    }

    // Exact Philox4x32 Gumbel-Max over retained candidates.
    float sc1 = rds_scale(lim);
    double best_g = -1e308;
    u32 best_cid = fallback_id;
    bool found = false;
    for (u32 i = tid; i < n_scan; i += RDS_WALK_THREADS) {
        u32 cid = g_id[i];
        if (cid == 0xffffffffu) {
            continue;
        }
        u64 q = u64(rds_weight(g_val[i], max_v, cfg.temp) * sc1);
        if (q == 0ull) {
            continue;
        }
        double g = log(double(q)) + rds_philox(cfg.seed_lo, cfg.seed_hi, cfg.pos, cid);
        rds_upd_gumbel(best_g, best_cid, found, g, cid);
    }
    rds_wave_gumbel(best_g, best_cid, found);
    if (lane == 0u) {
        mem.g.v[wave] = best_g;
        red_i[wave] = best_cid;
        mem.g.f[wave] = u32(found);
    }
    prim::lds_barrier();
    if (wave == 0u) {
        double bg = (lane < RDS_WALK_WAVES) ? mem.g.v[lane] : -1e308;
        u32 bi = (lane < RDS_WALK_WAVES) ? red_i[lane] : fallback_id;
        bool bf = (lane < RDS_WALK_WAVES) ? (mem.g.f[lane] != 0u) : false;
        rds_wave_gumbel(bg, bi, bf);
        if (lane == 0u) {
            red_i[0] = bf ? bi : fallback_id;
        }
    }
    prim::lds_barrier();
    return (tid == 0u) ? red_i[0] : 0u;
}

#endif

}  // namespace

// Top-K shortlist Markov walk with fused w2 and Gumbel-Max.
extern "C" __global__ RDS_WALK_BOUNDS void rocm_dspark_shortlist_walk(
    const u32* __restrict__ block_tokens,
    const u8* __restrict__ w1,
    const u8* __restrict__ w2_sub,
    const u8* __restrict__ base_vals,
    const u32* __restrict__ cands,
    const u32* __restrict__ gumbel_params,
    u32* __restrict__ out_ids,
    u32 picks,
    u32 block_size,
    u32 steps,
    u32 k,
    u32 rank,
    u32 vocab,
    u32 flags,
    u32 mult_bits,
    u32 cap_bits) {
    u32 p = blockIdx.x;
    if (p >= picks) {
        return;
    }
    RdsFlags fl{flags};
    u32 tid = threadIdx.x;
    u32 lane = tid & RDS_LANE_MASK;
    u32 wave = tid / TESSERA_LANES;
    bool use_smem = rank <= RDS_SMEM_RANK;
    bool check_pad = fl.has(8u);
    bool fused_w2 = fl.has(9u);
    float mult = prim::from_bits(mult_bits);
    float cap = prim::from_bits(cap_bits);

    __shared__ RdsWalkMem smem_buf;
    __shared__ float smem_v[RDS_WALK_WAVES];
    __shared__ u32 smem_i[RDS_WALK_WAVES];
    __shared__ u32 smem_prev;
#if RDS_GUMBEL_K > 0u
    __shared__ float smem_g_val[RDS_GUMBEL_K];
    __shared__ u32 smem_g_id[RDS_GUMBEL_K];
    const u32* gp = gumbel_params + u64(p) * 8u;
    u32 g_seed_lo = gp[0];
    u32 g_seed_hi = gp[1];
    u64 g_pos0 = u64(gp[2]) | (u64(gp[3]) << 32u);
    float g_temp = prim::from_bits(gp[4]);
    u32 g_top_k = gp[5];
    float g_top_p = prim::from_bits(gp[6]);
    float g_min_p_ln = prim::from_bits(gp[7]);
    bool do_gumbel = fl.has(10u) && isfinite(g_temp) && (g_temp > 0.0f);
#else
    (void)gumbel_params;
    bool do_gumbel = false;
#endif

    for (u32 s = 0u; s < steps; ++s) {
        u32 prev_tok = (s == 0u) ? block_tokens[u64(p) * block_size] : smem_prev;
        bool valid_tok = prev_tok < vocab;
        u64 w1_base = valid_tok ? u64(prev_tok) * rank : 0ull;
        if (use_smem) {
            rds_fill_x(smem_buf.x, w1, w1_base, rank, tid, RDS_WALK_THREADS, fl, valid_tok);
            prim::lds_barrier();
        }

        float best_v = rds_neg_inf();
        u32 best_j = 0xffffffffu;
        u64 row_base = (u64(p) * steps + s) * k;
        for (u32 j = wave; j < k; j += RDS_WALK_WAVES) {
            u32 cid = cands[row_base + j];
            if (check_pad && cid >= vocab) {
#if RDS_GUMBEL_K > 0u
                if (do_gumbel && lane == 0u) {
                    smem_g_val[j] = rds_neg_inf();
                }
#endif
                continue;
            }
            u64 w2_base = fused_w2
                ? (u64(cid < vocab ? cid : 0u) * rank)
                : ((row_base + j) * rank);
            float dot = (valid_tok && (!fused_w2 || cid < vocab))
                ? rds_dot_row(
                    smem_buf.x, w1, w1_base, w2_sub, w2_base, rank, lane, fl, use_smem)
                : 0.0f;
            if (lane == 0u) {
                float bv = rds_round(rds_ld1(base_vals, row_base + j, fl.has(2u)), fl.has(7u));
                float v = rds_post(bv, dot, fl, mult, cap);
#if RDS_GUMBEL_K > 0u
                if (do_gumbel) {
                    smem_g_val[j] = v;
                } else
#endif
                {
                    rds_upd_arg<false>(best_v, best_j, v, j);
                }
            }
        }

        if (!do_gumbel) {
            if (lane == 0u) {
                smem_v[wave] = best_v;
                smem_i[wave] = best_j;
            }
            prim::lds_barrier();
            if (wave == 0u) {
                float bv = (lane < RDS_WALK_WAVES) ? smem_v[lane] : rds_neg_inf();
                u32 bj = (lane < RDS_WALK_WAVES) ? smem_i[lane] : 0xffffffffu;
                rds_wave_arg<false>(bv, bj);
                if (lane == 0u) {
                    u32 picked = (bj < k) ? cands[row_base + bj] : 0u;
                    out_ids[u64(p) * steps + s] = picked;
                    smem_prev = picked;
                }
            }
        }
#if RDS_GUMBEL_K > 0u
        else {
            prim::lds_barrier();
            RdsGumbelCfg cfg{
                g_seed_lo, g_seed_hi, g_pos0 + u64(s), g_temp, g_top_k, g_top_p, g_min_p_ln};
            u32 picked = rds_gumbel_pick(
                smem_g_val, smem_g_id, smem_buf, smem_v, smem_i,
                cands + row_base, k, vocab, tid, wave, lane, cfg);
            if (tid == 0u) {
                out_ids[u64(p) * steps + s] = picked;
                smem_prev = picked;
            }
        }
#endif
        prim::lds_barrier();
    }
}

// Fused confidence head reading `w1` from anchor and `ids`.
extern "C" __global__ RDS_CONF_BOUNDS void rocm_dspark_shortlist_conf(
    const u8* __restrict__ draft,
    const u8* __restrict__ proj,
    const u8* __restrict__ bias,
    const u8* __restrict__ w1,
    const u32* __restrict__ block_tokens,
    const u32* __restrict__ ids,
    u8* __restrict__ out,
    u32 picks,
    u32 block_size,
    u32 steps,
    u32 hidden,
    u32 rank,
    u32 vocab,
    u32 flags) {
    u32 row = blockIdx.x;
    if (row >= picks * steps) {
        return;
    }
    RdsFlags fl{flags};
    u32 tid = threadIdx.x;
    u32 lane = tid & RDS_LANE_MASK;
    u32 wave = tid / TESSERA_LANES;
    u32 p = row / steps;
    u32 s = row % steps;
    bool draft_bf16 = fl.has(0u);
    bool w1_bf16 = fl.has(1u);
    bool proj_bf16 = fl.has(2u);
    bool feat_bf16 = fl.has(7u);

    u32 prev_tok = (s == 0u) ? block_tokens[u64(p) * block_size] : ids[u64(p) * steps + (s - 1u)];
    bool valid_tok = prev_tok < vocab;
    u64 d_off = u64(row) * hidden;
    u64 w_off = valid_tok ? u64(prev_tok) * rank : 0ull;

    float acc = 0.0f;
    if (draft_bf16 && proj_bf16 && (hidden & 7u) == 0u) {
        const u16* dp = reinterpret_cast<const u16*>(draft) + d_off;
        const u16* pp = reinterpret_cast<const u16*>(proj);
        for (u32 c = tid * 8u; c < hidden; c += RDS_CONF_THREADS * 8u) {
            uint4 dv = *reinterpret_cast<const uint4*>(dp + c);
            uint4 pv = *reinterpret_cast<const uint4*>(pp + c);
            acc = rds_pair_bf16(acc, dv, pv);
        }
    } else if (!draft_bf16 && !proj_bf16 && !feat_bf16 && (hidden & 3u) == 0u) {
        const float* dp = reinterpret_cast<const float*>(draft) + d_off;
        const float* pp = reinterpret_cast<const float*>(proj);
        for (u32 c = tid * 4u; c < hidden; c += RDS_CONF_THREADS * 4u) {
            acc = rds_dot4(
                acc, *reinterpret_cast<const float4*>(dp + c),
                *reinterpret_cast<const float4*>(pp + c));
        }
    } else {
        for (u32 c = tid; c < hidden; c += RDS_CONF_THREADS) {
            float dv = rds_round(rds_ld1(draft, d_off + c, draft_bf16), feat_bf16);
            acc = fmaf(dv, rds_ld1(proj, c, proj_bf16), acc);
        }
    }

    if (valid_tok) {
        if (w1_bf16 && proj_bf16 && (hidden & 7u) == 0u && (rank & 7u) == 0u) {
            const u16* wp = reinterpret_cast<const u16*>(w1) + w_off;
            const u16* pp = reinterpret_cast<const u16*>(proj) + hidden;
            for (u32 c = tid * 8u; c < rank; c += RDS_CONF_THREADS * 8u) {
                uint4 ev = *reinterpret_cast<const uint4*>(wp + c);
                uint4 pv = *reinterpret_cast<const uint4*>(pp + c);
                acc = rds_pair_bf16(acc, ev, pv);
            }
        } else if (
            !w1_bf16 && !proj_bf16 && !feat_bf16 && (hidden & 3u) == 0u && (rank & 3u) == 0u) {
            const float* wp = reinterpret_cast<const float*>(w1) + w_off;
            const float* pp = reinterpret_cast<const float*>(proj) + hidden;
            for (u32 c = tid * 4u; c < rank; c += RDS_CONF_THREADS * 4u) {
                acc = rds_dot4(
                    acc, *reinterpret_cast<const float4*>(wp + c),
                    *reinterpret_cast<const float4*>(pp + c));
            }
        } else {
            for (u32 c = tid; c < rank; c += RDS_CONF_THREADS) {
                float ev = rds_round(rds_ld1(w1, w_off + c, w1_bf16), feat_bf16);
                acc = fmaf(ev, rds_ld1(proj, u64(hidden) + c, proj_bf16), acc);
            }
        }
    }

    __shared__ float smem_s[RDS_CONF_WAVES];
    float wsum = rds_sum_f32(acc);
    if (lane == 0u) {
        smem_s[wave] = wsum;
    }
    prim::lds_barrier();
    if (tid == 0u) {
        float sum = 0.0f;
        for (u32 w = 0u; w < RDS_CONF_WAVES; ++w) {
            sum += smem_s[w];
        }
        float dot = rds_round(sum, fl.has(5u));
        float z = rds_round(dot + rds_ld1(bias, 0u, fl.has(3u)), fl.has(6u));
        rds_st1(out, row, prim::fast_sigmoid(z), fl.has(4u));
    }
}

// Parent-conditioned Markov branch scores on the Top-K shortlist.
extern "C" __global__ RDS_BRANCH_BOUNDS void rocm_dspark_branch_score(
    const u32* __restrict__ parents,
    const u8* __restrict__ w1,
    const u8* __restrict__ w2_sub,
    const u8* __restrict__ base_vals,
    u8* __restrict__ out_scores,
    u32 branches,
    u32 k,
    u32 rank,
    u32 vocab,
    u32 base_stride,
    u32 w2_stride,
    u32 k_tile,
    u32 flags,
    u32 mult_bits,
    u32 cap_bits) {
    u32 b = blockIdx.x;
    if (b >= branches) {
        return;
    }
    u32 j_begin = (k_tile > 0u) ? (blockIdx.y * k_tile) : 0u;
    if (j_begin >= k) {
        return;
    }
    u32 j_end = (k_tile > 0u && j_begin + k_tile < k) ? (j_begin + k_tile) : k;
    RdsFlags fl{flags};
    u32 tid = threadIdx.x;
    u32 lane = tid & RDS_LANE_MASK;
    u32 wave = tid / TESSERA_LANES;
    bool use_smem = rank <= RDS_SMEM_RANK;

    __shared__ alignas(16) float smem_x[RDS_SMEM_RANK];
    u32 tok = parents[b];
    bool valid_tok = tok < vocab;
    u64 w1_base = valid_tok ? u64(tok) * rank : 0ull;
    if (use_smem) {
        rds_fill_x(smem_x, w1, w1_base, rank, tid, RDS_BRANCH_THREADS, fl, valid_tok);
        prim::lds_barrier();
    }

    float mult = prim::from_bits(mult_bits);
    float cap = prim::from_bits(cap_bits);
    for (u32 j = j_begin + wave; j < j_end; j += RDS_BRANCH_WAVES) {
        u64 w2_base = u64(b) * w2_stride + u64(j) * rank;
        float dot = valid_tok
            ? rds_dot_row(smem_x, w1, w1_base, w2_sub, w2_base, rank, lane, fl, use_smem)
            : 0.0f;
        if (lane == 0u) {
            float bv = rds_round(
                rds_ld1(base_vals, u64(b) * base_stride + j, fl.has(2u)), fl.has(7u));
            rds_st1(out_scores, u64(b) * k + j, rds_post(bv, dot, fl, mult, cap), fl.has(4u));
        }
    }
}

#endif
