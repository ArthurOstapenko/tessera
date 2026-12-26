// Fused CUDA DFlash bridge and refine kernels.

#include <tessera/1/core>
#include <tessera/1/mma>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef DB_WARPS
#define DB_WARPS 4u
#endif
#ifndef DB_RN_WARPS
#define DB_RN_WARPS 0u
#endif

#define DB_THREADS (DB_WARPS * 32u)
#if DB_RN_WARPS > 0
#define DB_RN_W DB_RN_WARPS
#else
#define DB_RN_W DB_WARPS
#endif
#define DB_RN_THREADS (DB_RN_W * 32u)
#define DB_BOUNDS __launch_bounds__(DB_THREADS)
#define DB_RN_BOUNDS __launch_bounds__(DB_RN_THREADS)
#define DB_TC_THREADS 128
#define DB_TC_MIN_BLOCKS 2
#define DB_TC_BOUNDS __launch_bounds__(DB_TC_THREADS, DB_TC_MIN_BLOCKS)

namespace {

TESSERA_FN float db_ld1(const void* p, u64 o, bool bf16) {
    return bf16 ? prim::from_bf16(static_cast<const u16*>(p)[o])
                : static_cast<const float*>(p)[o];
}

TESSERA_FN void db_st1(void* p, u64 o, bool bf16, float v) {
    if (bf16) {
        static_cast<u16*>(p)[o] = prim::to_bf16(v);
    } else {
        static_cast<float*>(p)[o] = v;
    }
}

TESSERA_FN float4 db_ld4(const void* p, u64 o, bool bf16) {
    if (!bf16) {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + o);
    }
    uint2 u = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + o);
    return make_float4(prim::from_bf16(u16(u.x)), prim::from_bf16(u16(u.x >> 16u)),
                       prim::from_bf16(u16(u.y)), prim::from_bf16(u16(u.y >> 16u)));
}

TESSERA_FN void db_st4(void* p, u64 o, bool bf16, float4 v) {
    if (!bf16) {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + o) = v;
        return;
    }
    uint2 u = make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
    *reinterpret_cast<uint2*>(static_cast<u16*>(p) + o) = u;
}

TESSERA_FN float db_warp_sum(float v) {
#pragma unroll
    for (u32 d = 16u; d > 0u; d >>= 1u) {
        v += __shfl_xor_sync(0xffffffffu, v, static_cast<int>(d));
    }
    return v;
}

template <u32 WARPS>
TESSERA_FN float db_block_sum(float v, float* smem) {
    v = db_warp_sum(v);
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 warp = tid >> 5u;
    if (lane == 0u) {
        smem[warp] = v;
    }
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0u) {
        tot = (lane < WARPS) ? smem[lane] : 0.0f;
        tot = db_warp_sum(tot);
        if (lane == 0u) {
            smem[0] = tot;
        }
    }
    __syncthreads();
    return smem[0];
}

TESSERA_FN float db_sigmoid(float x) {
    return __frcp_rn(1.0f + __expf(-x));
}

TESSERA_FN float db_maybe_bf16(float x, bool round) {
    return round ? prim::round_bf16(x) : x;
}

TESSERA_FN float4 db_round4(float4 v, bool round) {
    if (!round) {
        return v;
    }
    return make_float4(
        prim::round_bf16(v.x), prim::round_bf16(v.y),
        prim::round_bf16(v.z), prim::round_bf16(v.w));
}

TESSERA_FN float db_dot4_nibbles(float acc, u32 packed, float sc, float4 xv) {
    float w0 = static_cast<float>(static_cast<int>(packed & 0xfu) - 8);
    float w1 = static_cast<float>(static_cast<int>((packed >> 4u) & 0xfu) - 8);
    float w2 = static_cast<float>(static_cast<int>((packed >> 8u) & 0xfu) - 8);
    float w3 = static_cast<float>(static_cast<int>((packed >> 12u) & 0xfu) - 8);
    float d = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w)));
    return fmaf(d, sc, acc);
}

TESSERA_FN float4 db_mul_add(float4 rv, float4 dv, float s, bool mul_bf16, bool add_bf16) {
    float x0 = db_maybe_bf16(rv.x + db_maybe_bf16(s * dv.x, mul_bf16), add_bf16);
    float x1 = db_maybe_bf16(rv.y + db_maybe_bf16(s * dv.y, mul_bf16), add_bf16);
    float x2 = db_maybe_bf16(rv.z + db_maybe_bf16(s * dv.z, mul_bf16), add_bf16);
    float x3 = db_maybe_bf16(rv.w + db_maybe_bf16(s * dv.w, mul_bf16), add_bf16);
    return make_float4(x0, x1, x2, x3);
}

TESSERA_FN float db_gate_lane(
    float q,
    float s,
    float b,
    bool add1_bf16,
    bool add2_bf16,
    bool sig_bf16) {
    const float a1 = db_maybe_bf16(q + s, add1_bf16);
    const float a2 = db_maybe_bf16(a1 + b, add2_bf16);
    return db_maybe_bf16(db_sigmoid(a2), sig_bf16);
}

TESSERA_FN void db_gate_apply(
    const void* q,
    const void* s,
    const void* bias,
    const void* v,
    void* out,
    u32 picks,
    u32 block,
    u32 k_cand,
    u32 rank,
    u32 flags,
    bool refine) {
    const u32 n = block - 1u;
    const u32 r4 = rank >> 2u;
    const u32 gid = blockIdx.x * DB_THREADS + threadIdx.x;
    const u32 total = refine ? (picks * n * k_cand * r4) : (picks * n * r4);
    if (gid >= total) {
        return;
    }
    const u32 row = gid / r4;
    const u32 c = (gid % r4) << 2u;
    const u32 pn_idx = refine ? (row / k_cand) : row;
    const u32 base_row = (pn_idx / n) * block + (pn_idx % n);
    const u64 q_off = static_cast<u64>(base_row + 1u) * static_cast<u64>(rank) + c;
    const u64 sv_off = static_cast<u64>(refine ? row : base_row) * static_cast<u64>(rank) + c;
    const u64 out_off = static_cast<u64>(row) * static_cast<u64>(rank) + c;
    const float4 qv = db_ld4(q, q_off, (flags & 1u) != 0u);
    const float4 sv = db_ld4(s, sv_off, (flags & 2u) != 0u);
    const float4 bv = db_ld4(bias, static_cast<u64>(c), (flags & 4u) != 0u);
    const float4 vv = db_ld4(v, sv_off, (flags & 8u) != 0u);
    const bool a1 = (flags & 32u) != 0u;
    const bool a2 = (flags & 64u) != 0u;
    const bool sg = (flags & 128u) != 0u;
    db_st4(
        out,
        out_off,
        (flags & 16u) != 0u,
        make_float4(
            db_gate_lane(qv.x, sv.x, bv.x, a1, a2, sg) * vv.x,
            db_gate_lane(qv.y, sv.y, bv.y, a1, a2, sg) * vv.y,
            db_gate_lane(qv.z, sv.z, bv.z, a1, a2, sg) * vv.z,
            db_gate_lane(qv.w, sv.w, bv.w, a1, a2, sg) * vv.w));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

union alignas(16) db_tc_smem {
    struct {
        u16 x[4][16][128];
        u16 w[4][8][128];
    } p;
    float red[4][16][8];
};

TESSERA_FN void db_ldm_x2(u32 d[2], const void* s) {
    u32 a = static_cast<u32>(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(a));
}

TESSERA_FN void db_cp_async16(void* dst, const void* src) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src) : "memory");
}

TESSERA_FN void db_cp_zero16(void* dst, const void* dummy) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(addr), "l"(dummy) : "memory");
}

TESSERA_FN uint4 db_int4_to_bf16x8(u32 p0, u32 p1, float sc) {
    float f0 = static_cast<float>(static_cast<int>(p0 & 0xfu) - 8) * sc;
    float f1 = static_cast<float>(static_cast<int>((p0 >> 4u) & 0xfu) - 8) * sc;
    float f2 = static_cast<float>(static_cast<int>((p0 >> 8u) & 0xfu) - 8) * sc;
    float f3 = static_cast<float>(static_cast<int>((p0 >> 12u) & 0xfu) - 8) * sc;
    float f4 = static_cast<float>(static_cast<int>(p1 & 0xfu) - 8) * sc;
    float f5 = static_cast<float>(static_cast<int>((p1 >> 4u) & 0xfu) - 8) * sc;
    float f6 = static_cast<float>(static_cast<int>((p1 >> 8u) & 0xfu) - 8) * sc;
    float f7 = static_cast<float>(static_cast<int>((p1 >> 12u) & 0xfu) - 8) * sc;
    return make_uint4(
        mma::f32x2_to_bf16x2(f0, f1), mma::f32x2_to_bf16x2(f2, f3),
        mma::f32x2_to_bf16x2(f4, f5), mma::f32x2_to_bf16x2(f6, f7));
}

TESSERA_FN uint4 db_fp8_to_bf16x8(u32 p0, u32 p1, float sc) {
    float4 a = prim::from_e4m3x4(p0);
    float4 b = prim::from_e4m3x4(p1);
    return make_uint4(
        mma::f32x2_to_bf16x2(a.x * sc, a.y * sc), mma::f32x2_to_bf16x2(a.z * sc, a.w * sc),
        mma::f32x2_to_bf16x2(b.x * sc, b.y * sc), mma::f32x2_to_bf16x2(b.z * sc, b.w * sc));
}

template <bool C, typename A, typename B> struct db_sel { using type = B; };
template <typename A, typename B> struct db_sel<true, A, B> { using type = A; };

template <bool GATHER, bool FP8>
TESSERA_FN void db_dot_tc_body(
    const void* x,
    const void* table,
    const u32* ids,
    void* out,
    u32 batches,
    u32 m,
    u32 n,
    u32 k,
    u32 x_div,
    u32 vocab,
    u32 first,
    u32 flags) {
    __shared__ db_tc_smem sm;
    const u32 mt = (m + 15u) >> 4u, nt = (n + 7u) >> 3u, mnt = mt * nt;
    const u32 bid = blockIdx.x;
    if (bid >= batches * mnt) return;
    const u32 b = bid / mnt, rem = bid - b * mnt;
    const u32 mi0 = (rem / nt) << 4u, ni0 = (rem % nt) << 3u;

    const u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const u32 r = tid >> 4u, c8 = tid & 15u, sw_c8 = c8 ^ (r & 7u);
    const bool out_bf16 = (flags & 4u) != 0u;
    const bool w_quant = FP8 ? true : (GATHER && ((flags & 8u) != 0u));

    const bool x_ok0 = (mi0 + r) < m, x_ok1 = (mi0 + r + 8u) < m;
    const u64 x_off0 = x_ok0 ? (static_cast<u64>((b * m + mi0 + r) / x_div) * k) : 0ull;
    const u64 x_off1 = x_ok1 ? (static_cast<u64>((b * m + mi0 + r + 8u) / x_div) * k) : 0ull;
    bool w_ok = false;
    u32 w_row = 0u;
    if ((ni0 + r) < n) {
        if constexpr (GATHER) {
            const u32 id = ids[b * n + ni0 + r];
            if (id >= first && (id - first) < vocab) {
                w_ok = true;
                w_row = id - first;
            }
        } else {
            w_ok = true;
            w_row = b * n + ni0 + r;
        }
    }
    const u16* xp0 = static_cast<const u16*>(x) + x_off0;
    const u16* xp1 = static_cast<const u16*>(x) + x_off1;
    const u16* wp = static_cast<const u16*>(table) + static_cast<u64>(w_row) * k;
    const u64 q_rb = FP8 ? (static_cast<u64>(k >> 7u) * 132ull)
                         : (static_cast<u64>(k >> 5u) * 18ull);
    const u8* q_ptr = static_cast<const u8*>(table) + static_cast<u64>(w_row) * q_rb;
    const u32 q_off = FP8 ? (4u + (c8 << 3u)) : (2u + ((c8 & 3u) << 2u));

    using ScT = typename db_sel<FP8, float, u16>::type;
    using PkT = typename db_sel<FP8, u32, u16>::type;

    auto stage_x = [&](u32 st, u32 k0) {
        const u32 kc = k0 + (c8 << 3u);
        u16* xd0 = &sm.p.x[st][r][sw_c8 << 3u];
        u16* xd1 = &sm.p.x[st][r + 8u][sw_c8 << 3u];
        if (x_ok0 && kc < k) db_cp_async16(xd0, xp0 + kc);
        else db_cp_zero16(xd0, x);
        if (x_ok1 && kc < k) db_cp_async16(xd1, xp1 + kc);
        else db_cp_zero16(xd1, x);
    };
    auto stage_bf16 = [&](u32 st, u32 k0) {
        stage_x(st, k0);
        const u32 kc = k0 + (c8 << 3u);
        u16* wd = &sm.p.w[st][r][sw_c8 << 3u];
        if (w_ok && kc < k) db_cp_async16(wd, wp + kc);
        else db_cp_zero16(wd, table);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    auto load_q = [&](u32 k0, ScT& sc, PkT& p0, PkT& p1) {
        const u32 kc = k0 + (c8 << 3u);
        if (w_ok && kc < k) {
            if constexpr (FP8) {
                const u8* gp = q_ptr + static_cast<u64>(k0 >> 7u) * 132ull;
                sc = __ldg(reinterpret_cast<const float*>(gp));
                p0 = __ldg(reinterpret_cast<const u32*>(gp + q_off));
                p1 = __ldg(reinterpret_cast<const u32*>(gp + q_off + 4u));
            } else {
                const u8* gp = q_ptr + static_cast<u64>(kc >> 5u) * 18ull;
                sc = __ldg(reinterpret_cast<const u16*>(gp));
                p0 = __ldg(reinterpret_cast<const u16*>(gp + q_off));
                p1 = __ldg(reinterpret_cast<const u16*>(gp + q_off + 2u));
            }
        } else {
            sc = static_cast<ScT>(0); p0 = static_cast<PkT>(0); p1 = static_cast<PkT>(0);
        }
    };
    auto store_q = [&](u32 st, u32 k0, ScT sc, PkT p0, PkT p1) {
        u16* wd = &sm.p.w[st][r][sw_c8 << 3u];
        if (w_ok && k0 + (c8 << 3u) < k) {
            if constexpr (FP8) {
                *reinterpret_cast<uint4*>(wd) = db_fp8_to_bf16x8(p0, p1, sc);
            } else {
                *reinterpret_cast<uint4*>(wd) = db_int4_to_bf16x8(p0, p1, prim::from_fp16(sc));
            }
        } else {
            *reinterpret_cast<uint4*>(wd) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    const u32 n_steps = (k + 127u) >> 7u;
    const u32 prime = (n_steps < 3u) ? n_steps : 3u;
    ScT q_sc[2] = {};
    PkT q_p0[2] = {}, q_p1[2] = {};
    if (w_quant) {
        for (u32 s = 0u; s < prime; s++) {
            stage_x(s, s << 7u);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        ScT s0;
        PkT p0, p1;
        load_q(0u, s0, p0, p1);
        if (n_steps > 1u) load_q(128u, q_sc[0], q_p0[0], q_p1[0]);
        if (n_steps > 2u) load_q(256u, q_sc[1], q_p0[1], q_p1[1]);
        store_q(0u, 0u, s0, p0, p1);
    } else {
        for (u32 s = 0u; s < prime; s++) stage_bf16(s, s << 7u);
    }

    float acc[4] = {};
    const u32 qrow = lane & 15u, krow = lane & 7u;
    const u32 wbase = warp << 2u;
    const u32 qb0 = (wbase + (lane >> 4u)) ^ (qrow & 7u);
    const u32 qb1 = (wbase + 2u + (lane >> 4u)) ^ (qrow & 7u);
    const u32 kb0 = (wbase + ((lane >> 3u) & 1u)) ^ krow;
    const u32 kb1 = (wbase + 2u + ((lane >> 3u) & 1u)) ^ krow;

    for (u32 s = 0u; s < n_steps; s++) {
        const u32 cur = s & 3u;
        const u32 rem_f = (s + 3u < n_steps) ? 2u : (n_steps - 1u - s);
        if (rem_f == 0u) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        else if (rem_f == 1u) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        if (s + 3u < n_steps) {
            if (w_quant) {
                stage_x((s + 3u) & 3u, (s + 3u) << 7u);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            } else {
                stage_bf16((s + 3u) & 3u, (s + 3u) << 7u);
            }
        }
        u32 qa[4], kb[2];
        mma::ldmatrix_x4(qa, &sm.p.x[cur][qrow][qb0 << 3u]);
        db_ldm_x2(kb, &sm.p.w[cur][krow][kb0 << 3u]);
        mma::mma_staged_m16n8k16(acc, qa, kb);
        mma::ldmatrix_x4(qa, &sm.p.x[cur][qrow][qb1 << 3u]);
        db_ldm_x2(kb, &sm.p.w[cur][krow][kb1 << 3u]);
        mma::mma_staged_m16n8k16(acc, qa, kb);
        if (w_quant && (s + 1u < n_steps)) {
            store_q((s + 1u) & 3u, (s + 1u) << 7u, q_sc[0], q_p0[0], q_p1[0]);
            q_sc[0] = q_sc[1]; q_p0[0] = q_p0[1]; q_p1[0] = q_p1[1];
            if (s + 3u < n_steps) load_q((s + 3u) << 7u, q_sc[1], q_p0[1], q_p1[1]);
        }
    }
    __syncthreads();

    const u32 g = lane >> 2u, t = lane & 3u;
    sm.red[warp][g][t << 1u] = acc[0];
    sm.red[warp][g][(t << 1u) + 1u] = acc[1];
    sm.red[warp][g + 8u][t << 1u] = acc[2];
    sm.red[warp][g + 8u][(t << 1u) + 1u] = acc[3];
    __syncthreads();

    const u32 orow = tid >> 3u, ocol = tid & 7u;
    if ((mi0 + orow) < m && (ni0 + ocol) < n) {
        float sum = sm.red[0][orow][ocol] + sm.red[1][orow][ocol] +
                    sm.red[2][orow][ocol] + sm.red[3][orow][ocol];
        const u64 oidx = (static_cast<u64>(b) * m + (mi0 + orow)) * n + (ni0 + ocol);
        db_st1(out, oidx, out_bf16, sum);
    }
}

#endif

}  // namespace

// Assembles anchor codebook codes and RMS-normalized draft codes.
extern "C" __global__ DB_BOUNDS void cuda_dflash_codes(
    const void* __restrict__ proj_in,
    const void* __restrict__ codebook,
    const u32* __restrict__ block_tokens,
    void* __restrict__ out,
    u32 picks,
    u32 block,
    u32 width,
    u32 vocab,
    u32 first,
    float eps,
    float scale,
    u32 flags) {
    const u32 row = blockIdx.x;
    if (row >= picks * block) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 t = row % block;
    const bool proj_bf16 = (flags & 1u) != 0u;
    const bool cb_bf16 = (flags & 2u) != 0u;
    const bool out_bf16 = (flags & 4u) != 0u;
    const u64 row_off = static_cast<u64>(row) * static_cast<u64>(width);

    if (t == 0u) {
        const u32 id = block_tokens[row];
        const bool ok = (id >= first) && ((id - first) < vocab);
        const u64 cb_off = ok ? static_cast<u64>(id - first) * static_cast<u64>(width) : 0ull;
        for (u32 c = tid * 4u; c < width; c += DB_THREADS * 4u) {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (ok) {
                v = db_ld4(codebook, cb_off + c, cb_bf16);
                v.x *= scale;
                v.y *= scale;
                v.z *= scale;
                v.w *= scale;
            }
            db_st4(out, row_off + c, out_bf16, v);
        }
        return;
    }

    __shared__ float smem[DB_WARPS];
    float sq = 0.0f;
    for (u32 c = tid * 4u; c < width; c += DB_THREADS * 4u) {
        float4 v = db_ld4(proj_in, row_off + c, proj_bf16);
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
    const float inv = rsqrtf(db_block_sum<DB_WARPS>(sq, smem) / static_cast<float>(width) + eps);
    for (u32 c = tid * 4u; c < width; c += DB_THREADS * 4u) {
        float4 v = db_ld4(proj_in, row_off + c, proj_bf16);
        db_st4(out, row_off + c, out_bf16,
               make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv));
    }
}

// Row-wise mean of `a * b` with optional BF16 rounding.
extern "C" __global__ DB_BOUNDS void cuda_dflash_rms(
    const void* __restrict__ a,
    const void* __restrict__ b,
    void* __restrict__ out,
    u32 rows,
    u32 width,
    u32 flags) {
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const u32 tid = threadIdx.x;
    const bool a_bf16 = (flags & 1u) != 0u;
    const bool b_bf16 = (flags & 2u) != 0u;
    const bool out_bf16 = (flags & 4u) != 0u;
    const bool mid_bf16 = (flags & 8u) != 0u;
    const u64 row_off = static_cast<u64>(row) * static_cast<u64>(width);

    __shared__ float smem[DB_WARPS];
    float sum = 0.0f;
    for (u32 c = tid * 4u; c < width; c += DB_THREADS * 4u) {
        float4 av = db_ld4(a, row_off + c, a_bf16);
        float4 bv = db_ld4(b, row_off + c, b_bf16);
        sum += db_maybe_bf16(av.x * bv.x, mid_bf16);
        sum += db_maybe_bf16(av.y * bv.y, mid_bf16);
        sum += db_maybe_bf16(av.z * bv.z, mid_bf16);
        sum += db_maybe_bf16(av.w * bv.w, mid_bf16);
    }
    const float tot = db_block_sum<DB_WARPS>(sum, smem);
    if (tid == 0u) {
        db_st1(out, static_cast<u64>(row), out_bf16, tot / static_cast<float>(width));
    }
}

// Fused bridge gate: `sigmoid(q[1:] + s[:-1] + bias) * v[:-1]`.
extern "C" __global__ DB_BOUNDS void cuda_dflash_gate(
    const void* __restrict__ q,
    const void* __restrict__ s,
    const void* __restrict__ bias,
    const void* __restrict__ v,
    void* __restrict__ out,
    u32 picks,
    u32 block,
    u32 rank,
    u32 flags) {
    db_gate_apply(q, s, bias, v, out, picks, block, 1u, rank, flags, false);
}

// Fused refine gate: `sigmoid(tail_k(q) + s + bias) * v`.
extern "C" __global__ DB_BOUNDS void cuda_dflash_refine_gate(
    const void* __restrict__ q,
    const void* __restrict__ s,
    const void* __restrict__ bias,
    const void* __restrict__ v,
    void* __restrict__ out,
    u32 picks,
    u32 block,
    u32 k_cand,
    u32 rank,
    u32 flags) {
    db_gate_apply(q, s, bias, v, out, picks, block, k_cand, rank, flags, true);
}

// Fused bridge residual output joining anchor and updated slots.
extern "C" __global__ DB_BOUNDS void cuda_dflash_out(
    const void* __restrict__ raw,
    const void* __restrict__ rms,
    const void* __restrict__ delta,
    void* __restrict__ out,
    u32 picks,
    u32 block,
    u32 hidden,
    u32 flags) {
    const u32 h4 = hidden >> 2u;
    const u32 gid = blockIdx.x * DB_THREADS + threadIdx.x;
    if (gid >= picks * block * h4) {
        return;
    }
    const u32 c4 = gid % h4;
    const u32 row = gid / h4;
    const u32 t = row % block;
    const u32 p = row / block;
    const u32 c = c4 << 2u;
    const u64 raw_off = static_cast<u64>(row) * static_cast<u64>(hidden) + c;
    const float4 rv = db_ld4(raw, raw_off, (flags & 1u) != 0u);
    const bool out_bf16 = (flags & 8u) != 0u;
    if (t == 0u) {
        db_st4(out, raw_off, out_bf16, rv);
        return;
    }
    const u32 d_row = p * (block - 1u) + (t - 1u);
    const u64 d_off = static_cast<u64>(d_row) * static_cast<u64>(hidden) + c;
    const float s = db_ld1(rms, static_cast<u64>(row), (flags & 2u) != 0u);
    const float4 dv = db_ld4(delta, d_off, (flags & 4u) != 0u);
    const bool mul_bf16 = (flags & 16u) != 0u;
    db_st4(out, raw_off, out_bf16, db_mul_add(rv, dv, s, mul_bf16, false));
}

// Fused predecessor token gather with optional output scaling.
extern "C" __global__ DB_BOUNDS void cuda_dflash_gather_pred(
    const void* __restrict__ codebook,
    const u32* __restrict__ block_tokens,
    const u32* __restrict__ cands_flat,
    void* __restrict__ out,
    u32 picks,
    u32 block,
    u32 k_cand,
    u32 width,
    u32 vocab,
    u32 first,
    float scale,
    u32 flags) {
    const u32 n = block - 1u;
    const u32 w4 = width >> 2u;
    const u32 gid = blockIdx.x * DB_THREADS + threadIdx.x;
    if (gid >= picks * n * k_cand * w4) {
        return;
    }
    const u32 c4 = gid % w4;
    const u32 row = gid / w4;
    const u32 j = row % k_cand;
    const u32 pn_idx = row / k_cand;
    const u32 s = pn_idx % n;
    const u32 p = pn_idx / n;
    const u32 c = c4 << 2u;
    const u32 id = (s == 0u) ? block_tokens[p * block]
                             : cands_flat[(p * n + (s - 1u)) * k_cand + j];
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (id >= first && (id - first) < vocab) {
        const u64 cb_off = static_cast<u64>(id - first) * static_cast<u64>(width) + c;
        v = db_ld4(codebook, cb_off, (flags & 1u) != 0u);
        if ((flags & 4u) != 0u) {
            v.x *= scale;
            v.y *= scale;
            v.z *= scale;
            v.w *= scale;
        }
    }
    const u64 o_off = static_cast<u64>(row) * static_cast<u64>(width) + c;
    db_st4(out, o_off, (flags & 2u) != 0u, v);
}

// Fused refine residual add and weighted RMS norm.
extern "C" __global__ DB_RN_BOUNDS void cuda_dflash_refine_norm(
    const void* __restrict__ raw,
    const void* __restrict__ rms,
    const void* __restrict__ delta,
    const void* __restrict__ norm_w,
    void* __restrict__ out,
    u32 picks,
    u32 block,
    u32 k_cand,
    u32 hidden,
    float eps,
    u32 flags) {
    const u32 n = block - 1u;
    const u32 row = blockIdx.x;
    if (row >= picks * n * k_cand) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 pn_idx = row / k_cand;
    const u32 t = pn_idx % n;
    const u32 p = pn_idx / n;
    const u32 raw_row = p * block + t + 1u;

    const bool raw_bf16 = (flags & 1u) != 0u;
    const bool rms_bf16 = (flags & 2u) != 0u;
    const bool delta_bf16 = (flags & 4u) != 0u;
    const bool w_bf16 = (flags & 8u) != 0u;
    const bool out_bf16 = (flags & 16u) != 0u;
    const bool mul_bf16 = (flags & 32u) != 0u;
    const bool add_bf16 = (flags & 64u) != 0u;
    const bool raw_sl_bf16 = (flags & 128u) != 0u;

    const float s = db_ld1(rms, static_cast<u64>(raw_row), rms_bf16);
    const u64 raw_base = static_cast<u64>(raw_row) * static_cast<u64>(hidden);
    const u64 row_base = static_cast<u64>(row) * static_cast<u64>(hidden);

    __shared__ float smem[DB_RN_W];
    float sq = 0.0f;
    for (u32 c = tid * 4u; c < hidden; c += DB_RN_THREADS * 4u) {
        float4 rv = db_round4(db_ld4(raw, raw_base + c, raw_bf16), raw_sl_bf16);
        float4 dv = db_ld4(delta, row_base + c, delta_bf16);
        float4 xv = db_mul_add(rv, dv, s, mul_bf16, add_bf16);
        sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
    }
    const float inv = rsqrtf(db_block_sum<DB_RN_W>(sq, smem) / static_cast<float>(hidden) + eps);
    for (u32 c = tid * 4u; c < hidden; c += DB_RN_THREADS * 4u) {
        float4 rv = db_round4(db_ld4(raw, raw_base + c, raw_bf16), raw_sl_bf16);
        float4 dv = db_ld4(delta, row_base + c, delta_bf16);
        float4 xv = db_mul_add(rv, dv, s, mul_bf16, add_bf16);
        float4 wv = db_ld4(norm_w, static_cast<u64>(c), w_bf16);
        db_st4(out, row_base + c, out_bf16,
               make_float4(xv.x * (inv * wv.x), xv.y * (inv * wv.y),
                           xv.z * (inv * wv.z), xv.w * (inv * wv.w)));
    }
}

// Warp-reduced BF16/F32 batched row dot product.
extern "C" __global__ DB_BOUNDS void cuda_dflash_dot(
    const void* __restrict__ x,
    const void* __restrict__ w,
    void* __restrict__ out,
    u32 batches,
    u32 m,
    u32 n,
    u32 k,
    u32 x_div,
    u32 flags) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_idx = blockIdx.x * DB_WARPS + warp;
    if (out_idx >= batches * m * n) {
        return;
    }
    const u32 mn = m * n;
    const u32 b = out_idx / mn;
    const u32 rem = out_idx - b * mn;
    const u32 mi = rem / n;
    const u32 ni = rem - mi * n;
    const u32 x_row = (b * m + mi) / x_div;
    const u32 w_row = b * n + ni;

    const bool x_bf16 = (flags & 1u) != 0u;
    const bool w_bf16 = (flags & 2u) != 0u;
    const bool out_bf16 = (flags & 4u) != 0u;
    const u64 x_base = static_cast<u64>(x_row) * static_cast<u64>(k);
    const u64 w_base = static_cast<u64>(w_row) * static_cast<u64>(k);

    float acc = 0.0f;
    for (u32 c = lane * 4u; c < k; c += 128u) {
        float4 xv = db_ld4(x, x_base + c, x_bf16);
        float4 wv = db_ld4(w, w_base + c, w_bf16);
        acc = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc))));
    }
    acc = db_warp_sum(acc);
    if (lane == 0u) {
        db_st1(out, static_cast<u64>(out_idx), out_bf16, acc);
    }
}

// Warp-reduced BF16/F32/INT4_G32/FP8_G128 batched dot with fused table gather.
extern "C" __global__ DB_BOUNDS void cuda_dflash_gather_dot(
    const void* __restrict__ x,
    const void* __restrict__ table,
    const u32* __restrict__ ids,
    void* __restrict__ out,
    u32 batches,
    u32 m,
    u32 n,
    u32 k,
    u32 x_div,
    u32 vocab,
    u32 first,
    u32 flags) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_idx = blockIdx.x * DB_WARPS + warp;
    if (out_idx >= batches * m * n) {
        return;
    }
    const u32 mn = m * n;
    const u32 b = out_idx / mn;
    const u32 rem = out_idx - b * mn;
    const u32 mi = rem / n;
    const u32 ni = rem - mi * n;
    const u32 id = ids[b * n + ni];
    const bool out_bf16 = (flags & 4u) != 0u;
    if (id < first || (id - first) >= vocab) {
        if (lane == 0u) {
            db_st1(out, static_cast<u64>(out_idx), out_bf16, 0.0f);
        }
        return;
    }
    const u32 x_row = (b * m + mi) / x_div;
    const u32 w_row = id - first;
    const bool x_bf16 = (flags & 1u) != 0u;
    const bool w_bf16 = (flags & 2u) != 0u;
    const bool w_int4 = (flags & 8u) != 0u;
    const bool w_fp8 = (flags & 16u) != 0u;
    const u64 x_base = static_cast<u64>(x_row) * static_cast<u64>(k);

    float acc = 0.0f;
    if (w_int4) {
        const u64 row_bytes = static_cast<u64>(k >> 5u) * 18ull;
        const u8* w_ptr = static_cast<const u8*>(table) + static_cast<u64>(w_row) * row_bytes;
        const u32 nib_off = 2u + ((lane & 7u) << 1u);
        for (u32 c = lane * 4u; c < k; c += 128u) {
            float4 xv = db_ld4(x, x_base + c, x_bf16);
            const u8* gp = w_ptr + static_cast<u64>(c >> 5u) * 18ull;
            float sc = prim::from_fp16(__ldg(reinterpret_cast<const u16*>(gp)));
            u32 pk = __ldg(reinterpret_cast<const u16*>(gp + nib_off));
            acc = db_dot4_nibbles(acc, pk, sc, xv);
        }
    } else if (w_fp8) {
        const u64 row_bytes = static_cast<u64>(k >> 7u) * 132ull;
        const u8* w_ptr = static_cast<const u8*>(table) + static_cast<u64>(w_row) * row_bytes;
        const u32 fp8_off = 4u + (lane << 2u);
        for (u32 c = lane * 4u; c < k; c += 128u) {
            float4 xv = db_ld4(x, x_base + c, x_bf16);
            const u8* gp = w_ptr + static_cast<u64>(c >> 7u) * 132ull;
            float sc = __ldg(reinterpret_cast<const float*>(gp));
            float4 wv = prim::from_e4m3x4(__ldg(reinterpret_cast<const u32*>(gp + fp8_off)));
            float d = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, xv.w * wv.w)));
            acc = fmaf(sc, d, acc);
        }
    } else {
        const u64 w_base = static_cast<u64>(w_row) * static_cast<u64>(k);
        for (u32 c = lane * 4u; c < k; c += 128u) {
            float4 xv = db_ld4(x, x_base + c, x_bf16);
            float4 wv = db_ld4(table, w_base + c, w_bf16);
            acc = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc))));
        }
    }
    acc = db_warp_sum(acc);
    if (lane == 0u) {
        db_st1(out, static_cast<u64>(out_idx), out_bf16, acc);
    }
}

extern "C" __global__ DB_TC_BOUNDS void cuda_dflash_dot_tc(
    const void* __restrict__ x,
    const void* __restrict__ w,
    void* __restrict__ out,
    u32 batches,
    u32 m,
    u32 n,
    u32 k,
    u32 x_div,
    u32 flags) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    db_dot_tc_body<false, false>(x, w, nullptr, out, batches, m, n, k, x_div, 0u, 0u, flags);
#else
    (void)x; (void)w; (void)out; (void)batches; (void)m; (void)n; (void)k; (void)x_div; (void)flags;
#endif
}

#define DB_GDOT_TC_ENTRY(NAME, FP8) \
    extern "C" __global__ DB_TC_BOUNDS void NAME( \
        const void* __restrict__ x, const void* __restrict__ table, const u32* __restrict__ ids, \
        void* __restrict__ out, u32 batches, u32 m, u32 n, u32 k, u32 x_div, u32 vocab, u32 first, \
        u32 flags) { \
        DB_GDOT_TC_BODY(FP8); \
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define DB_GDOT_TC_BODY(FP8) \
    db_dot_tc_body<true, FP8>(x, table, ids, out, batches, m, n, k, x_div, vocab, first, flags)
#else
#define DB_GDOT_TC_BODY(FP8) \
    (void)x; (void)table; (void)ids; (void)out; (void)batches; (void)m; (void)n; (void)k; \
    (void)x_div; (void)vocab; (void)first; (void)flags
#endif
DB_GDOT_TC_ENTRY(cuda_dflash_gdot_tc, false)
DB_GDOT_TC_ENTRY(cuda_dflash_gdot_f8tc, true)
#undef DB_GDOT_TC_BODY
#undef DB_GDOT_TC_ENTRY

#endif  // defined(TESSERA_CUDA)
