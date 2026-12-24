// Fused HIP DFlash bridge and refine kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

#ifndef TESSERA_LANES
#define TESSERA_LANES 32u
#endif
#ifndef RDB_WAVES
#define RDB_WAVES 4u
#endif
#ifndef RDB_RN_WAVES
#define RDB_RN_WAVES RDB_WAVES
#endif

#define RDB_THREADS (RDB_WAVES * TESSERA_LANES)
#define RDB_RN_THREADS (RDB_RN_WAVES * TESSERA_LANES)
#define RDB_TC_THREADS (4u * TESSERA_LANES)

#if defined(RDB_WAVES_PER_EU) && RDB_WAVES_PER_EU > 0
#define RDB_OCC __attribute__((amdgpu_waves_per_eu(RDB_WAVES_PER_EU, 16)))
#else
#define RDB_OCC
#endif

#define RDB_BOUNDS __launch_bounds__(RDB_THREADS) RDB_OCC
#define RDB_RN_BOUNDS __launch_bounds__(RDB_RN_THREADS) RDB_OCC
#define RDB_TC_BOUNDS __launch_bounds__(RDB_TC_THREADS) RDB_OCC

namespace {

constexpr u32 RDB_LANE_MASK = TESSERA_LANES - 1u;
constexpr u32 RDB_WAVE_STEP = TESSERA_LANES * 4u;

struct RdbFlags {
    u32 raw;
    TESSERA_FN bool bit(u32 shift) const {
        return ((raw >> shift) & 1u) != 0u;
    }
};

struct RdbDotCoord {
    u32 out_idx;
    u32 batch;
    u32 row_m;
    u32 col_n;
    u64 x_base;
    bool live;
};

TESSERA_FN float rdb_ld1(const u8* buf, u64 elem, bool bf16) {
    if (bf16) {
        return prim::from_bf16(reinterpret_cast<const u16*>(buf)[elem]);
    }
    return reinterpret_cast<const float*>(buf)[elem];
}

TESSERA_FN void rdb_st1(u8* buf, u64 elem, bool bf16, float val) {
    if (bf16) {
        reinterpret_cast<u16*>(buf)[elem] = prim::to_bf16(val);
    } else {
        reinterpret_cast<float*>(buf)[elem] = val;
    }
}

TESSERA_FN float4 rdb_ld4(const u8* buf, u64 elem, bool bf16) {
    if (bf16) {
        uint2 raw = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(buf) + elem);
        return make_float4(
            prim::from_bf16(u16(raw.x)),
            prim::from_bf16(u16(raw.x >> 16u)),
            prim::from_bf16(u16(raw.y)),
            prim::from_bf16(u16(raw.y >> 16u)));
    }
    return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(buf) + elem);
}

TESSERA_FN void rdb_st4(u8* buf, u64 elem, bool bf16, float4 val) {
    if (bf16) {
        *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(buf) + elem) =
            make_uint2(prim::to_bf16x2(val.x, val.y), prim::to_bf16x2(val.z, val.w));
        return;
    }
    *reinterpret_cast<float4*>(reinterpret_cast<float*>(buf) + elem) = val;
}

TESSERA_FN float rdb_wave_sum(float acc) {
#if defined(__GFX12__) && TESSERA_LANES == 32
    return prim::wave_sum_f32(acc);
#else
#pragma unroll
    for (u32 delta = TESSERA_LANES >> 1u; delta > 0u; delta >>= 1u) {
        acc += __shfl_xor(acc, int(delta));
    }
    return acc;
#endif
}

template <u32 WAVES>
TESSERA_FN float rdb_block_sum(float acc, float* scratch) {
    acc = rdb_wave_sum(acc);
    if constexpr (WAVES == 1u) {
        (void)scratch;
        return acc;
    } else {
        u32 lane = threadIdx.x & RDB_LANE_MASK;
        u32 wave = threadIdx.x / TESSERA_LANES;
        if (lane == 0u) {
            scratch[wave] = acc;
        }
        __syncthreads();
        if (wave == 0u) {
            float merged = (lane < WAVES) ? scratch[lane] : 0.0f;
            merged = rdb_wave_sum(merged);
            if (lane == 0u) {
                scratch[0] = merged;
            }
        }
        __syncthreads();
        return scratch[0];
    }
}

TESSERA_FN float rdb_round1(float v, bool bf16) {
    return bf16 ? prim::round_bf16(v) : v;
}

TESSERA_FN float4 rdb_round4(float4 v, bool bf16) {
    if (!bf16) {
        return v;
    }
    return make_float4(
        prim::round_bf16(v.x),
        prim::round_bf16(v.y),
        prim::round_bf16(v.z),
        prim::round_bf16(v.w));
}

TESSERA_FN float4 rdb_scale4(float4 v, float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

TESSERA_FN float4 rdb_mul4(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

TESSERA_FN float rdb_dot4(float acc, float4 a, float4 b) {
    return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, acc))));
}

TESSERA_FN float rdb_dot4_i4(float acc, u32 pk, float sc, float4 xv) {
    float w0 = float(int(pk & 0xfu) - 8);
    float w1 = float(int((pk >> 4u) & 0xfu) - 8);
    float w2 = float(int((pk >> 8u) & 0xfu) - 8);
    float w3 = float(int((pk >> 12u) & 0xfu) - 8);
    return fmaf(sc, fmaf(w3, xv.w, fmaf(w2, xv.z, fmaf(w1, xv.y, w0 * xv.x))), acc);
}

TESSERA_FN float4 rdb_scale_add(float4 rv, float4 dv, float sc, bool mul_bf16, bool add_bf16) {
    return make_float4(
        rdb_round1(rv.x + rdb_round1(sc * dv.x, mul_bf16), add_bf16),
        rdb_round1(rv.y + rdb_round1(sc * dv.y, mul_bf16), add_bf16),
        rdb_round1(rv.z + rdb_round1(sc * dv.z, mul_bf16), add_bf16),
        rdb_round1(rv.w + rdb_round1(sc * dv.w, mul_bf16), add_bf16));
}

TESSERA_FN float rdb_gate_one(float q, float s, float b, float v, RdbFlags fl) {
    float h = rdb_round1(rdb_round1(q + s, fl.bit(5u)) + b, fl.bit(6u));
    return rdb_round1(prim::fast_sigmoid(h), fl.bit(7u)) * v;
}

TESSERA_FN float4 rdb_fetch_code(
    const u8* table,
    u32 tok,
    u32 vocab,
    u32 first,
    u32 width,
    u32 col,
    bool bf16,
    bool scaled,
    float scale) {
    if (tok < first || (tok - first) >= vocab) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float4 v = rdb_ld4(table, u64(tok - first) * width + col, bf16);
    return scaled ? rdb_scale4(v, scale) : v;
}

TESSERA_FN RdbDotCoord rdb_dot_coord(u32 batches, u32 m, u32 n, u32 k, u32 x_div) {
    u32 wave = threadIdx.x / TESSERA_LANES;
    u32 out_idx = blockIdx.x * RDB_WAVES + wave;
    if (out_idx >= batches * m * n) {
        return {out_idx, 0u, 0u, 0u, 0ull, false};
    }
    u32 mn = m * n;
    u32 b = out_idx / mn;
    u32 rem = out_idx - b * mn;
    u32 mi = rem / n;
    u32 ni = rem - mi * n;
    u64 x_base = u64((b * m + mi) / x_div) * k;
    return {out_idx, b, mi, ni, x_base, true};
}

template <bool REFINE>
TESSERA_FN void rdb_gate_run(
    const u8* q,
    const u8* s,
    const u8* bias,
    const u8* v,
    u8* out,
    u32 picks,
    u32 block,
    u32 k_cand,
    u32 rank,
    RdbFlags fl) {
    u32 tail = block - 1u;
    u32 r4 = rank >> 2u;
    u32 gid = blockIdx.x * RDB_THREADS + threadIdx.x;
    u32 limit = REFINE ? (picks * tail * k_cand * r4) : (picks * tail * r4);
    if (gid >= limit) {
        return;
    }
    u32 row = gid / r4;
    u32 col = (gid - row * r4) << 2u;
    u32 pn = REFINE ? (row / k_cand) : row;
    u32 base_row = (pn / tail) * block + (pn % tail);
    u64 sv_idx = u64(REFINE ? row : base_row) * rank + col;
    float4 qv = rdb_ld4(q, u64(base_row + 1u) * rank + col, fl.bit(0u));
    float4 sv = rdb_ld4(s, sv_idx, fl.bit(1u));
    float4 bv = rdb_ld4(bias, u64(col), fl.bit(2u));
    float4 vv = rdb_ld4(v, sv_idx, fl.bit(3u));
    float4 res = make_float4(
        rdb_gate_one(qv.x, sv.x, bv.x, vv.x, fl),
        rdb_gate_one(qv.y, sv.y, bv.y, vv.y, fl),
        rdb_gate_one(qv.z, sv.z, bv.z, vv.z, fl),
        rdb_gate_one(qv.w, sv.w, bv.w, vv.w, fl));
    rdb_st4(out, u64(row) * rank + col, fl.bit(4u), res);
}

#if (defined(__GFX11__) || defined(__GFX12__)) && TESSERA_LANES == 32

union alignas(16) RdbTcSmem {
    struct {
        short x[2][16][128];
        short w[2][16][128];
    } p;
    float red[4][16][16];
};

TESSERA_FN uint4 rdb_i4_bf16x8(u32 p0, u32 p1, float sc) {
    float f0 = float(int(p0 & 0xfu) - 8) * sc;
    float f1 = float(int((p0 >> 4u) & 0xfu) - 8) * sc;
    float f2 = float(int((p0 >> 8u) & 0xfu) - 8) * sc;
    float f3 = float(int((p0 >> 12u) & 0xfu) - 8) * sc;
    float f4 = float(int(p1 & 0xfu) - 8) * sc;
    float f5 = float(int((p1 >> 4u) & 0xfu) - 8) * sc;
    float f6 = float(int((p1 >> 8u) & 0xfu) - 8) * sc;
    float f7 = float(int((p1 >> 12u) & 0xfu) - 8) * sc;
    return make_uint4(
        prim::to_bf16x2(f0, f1),
        prim::to_bf16x2(f2, f3),
        prim::to_bf16x2(f4, f5),
        prim::to_bf16x2(f6, f7));
}

template <bool GATHER>
TESSERA_FN bool rdb_resolve_w(
    const u32* ids,
    u32 b,
    u32 ni,
    u32 n,
    u32 vocab,
    u32 first,
    u32& row) {
    row = 0u;
    if (ni >= n) {
        return false;
    }
    if constexpr (GATHER) {
        u32 tok = ids[b * n + ni];
        if (tok < first || (tok - first) >= vocab) {
            return false;
        }
        row = tok - first;
        return true;
    }
    row = b * n + ni;
    return true;
}

TESSERA_FN uint4 rdb_ld_i4x8(const u8* row_ptr, bool ok, u32 kc, u32 k, u32 nib_off) {
    if (!ok || kc >= k) {
        return make_uint4(0u, 0u, 0u, 0u);
    }
    const u8* gp = row_ptr + u64(kc >> 5u) * 18ull;
    float sc = prim::from_fp16(*reinterpret_cast<const u16*>(gp));
    u16 p0 = *reinterpret_cast<const u16*>(gp + nib_off);
    u16 p1 = *reinterpret_cast<const u16*>(gp + nib_off + 2u);
    return rdb_i4_bf16x8(p0, p1, sc);
}

template <bool GATHER>
TESSERA_FN void rdb_tc_run(
    const u8* x,
    const u8* table,
    const u32* ids,
    u8* out,
    u32 batches,
    u32 m,
    u32 n,
    u32 k,
    u32 x_div,
    u32 vocab,
    u32 first,
    RdbFlags fl) {
    __shared__ RdbTcSmem sm;
    u32 mt = (m + 15u) >> 4u;
    u32 nt = (n + 15u) >> 4u;
    u32 mnt = mt * nt;
    u32 bid = blockIdx.x;
    if (bid >= batches * mnt) {
        return;
    }
    u32 b = bid / mnt;
    u32 rem = bid - b * mnt;
    u32 mi0 = (rem / nt) << 4u;
    u32 ni0 = (rem % nt) << 4u;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 r = tid >> 4u;
    u32 c8 = tid & 15u;
    u32 sw_col = (c8 ^ (r & 7u)) << 3u;
    bool out_bf16 = fl.bit(2u);
    bool w_int4 = GATHER && fl.bit(3u);

    bool x_ok0 = (mi0 + r) < m;
    bool x_ok1 = (mi0 + r + 8u) < m;
    const u16* xp0 =
        reinterpret_cast<const u16*>(x) + (x_ok0 ? u64((b * m + mi0 + r) / x_div) * k : 0ull);
    const u16* xp1 = reinterpret_cast<const u16*>(x)
        + (x_ok1 ? u64((b * m + mi0 + r + 8u) / x_div) * k : 0ull);

    u32 w_row0 = 0u;
    u32 w_row1 = 0u;
    bool w_ok0 = rdb_resolve_w<GATHER>(ids, b, ni0 + r, n, vocab, first, w_row0);
    bool w_ok1 = rdb_resolve_w<GATHER>(ids, b, ni0 + r + 8u, n, vocab, first, w_row1);

    const u16* wp0 = reinterpret_cast<const u16*>(table) + u64(w_row0) * k;
    const u16* wp1 = reinterpret_cast<const u16*>(table) + u64(w_row1) * k;
    u64 i4_rb = u64(k >> 5u) * 18ull;
    const u8* i4_p0 = table + u64(w_row0) * i4_rb;
    const u8* i4_p1 = table + u64(w_row1) * i4_rb;
    u32 i4_nib = 2u + ((c8 & 3u) << 2u);

    auto fetch_tile = [&](u32 k0, uint4& x0, uint4& x1, uint4& w0, uint4& w1) {
        u32 kc = k0 + (c8 << 3u);
        uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        x0 = (x_ok0 && kc < k) ? *reinterpret_cast<const uint4*>(xp0 + kc) : zero;
        x1 = (x_ok1 && kc < k) ? *reinterpret_cast<const uint4*>(xp1 + kc) : zero;
        if (w_int4) {
            w0 = rdb_ld_i4x8(i4_p0, w_ok0, kc, k, i4_nib);
            w1 = rdb_ld_i4x8(i4_p1, w_ok1, kc, k, i4_nib);
        } else {
            w0 = (w_ok0 && kc < k) ? *reinterpret_cast<const uint4*>(wp0 + kc) : zero;
            w1 = (w_ok1 && kc < k) ? *reinterpret_cast<const uint4*>(wp1 + kc) : zero;
        }
    };
    auto commit_tile = [&](u32 st, uint4 x0, uint4 x1, uint4 w0, uint4 w1) {
        *reinterpret_cast<uint4*>(&sm.p.x[st][r][sw_col]) = x0;
        *reinterpret_cast<uint4*>(&sm.p.x[st][r + 8u][sw_col]) = x1;
        *reinterpret_cast<uint4*>(&sm.p.w[st][r][sw_col]) = w0;
        *reinterpret_cast<uint4*>(&sm.p.w[st][r + 8u][sw_col]) = w1;
    };

    u32 steps = (k + 127u) >> 7u;
    uint4 nx0, nx1, nw0, nw1;
    if (steps > 0u) {
        fetch_tile(0u, nx0, nx1, nw0, nw1);
        commit_tile(0u, nx0, nx1, nw0, nw1);
        prim::lds_barrier();
    }

    prim::wmma_f32 acc = {};
    u32 lane16 = lane & 15u;
    u32 lsw = (lane16 & 7u) << 3u;
    u32 kk0 = warp << 5u;

    for (u32 step = 0u; step < steps; step++) {
        u32 cur = step & 1u;
        if (step + 1u < steps) {
            fetch_tile((step + 1u) << 7u, nx0, nx1, nw0, nw1);
        }
        prim::wmma_bf16 xf0 =
            prim::wmma_frag_ld<prim::wmma_bf16>(sm.p.x[cur][lane16], lsw, kk0, lane);
        prim::wmma_bf16 wf0 =
            prim::wmma_frag_ld<prim::wmma_bf16>(sm.p.w[cur][lane16], lsw, kk0, lane);
        acc = prim::mma_bf16(acc, xf0, wf0);
        prim::wmma_bf16 xf1 =
            prim::wmma_frag_ld<prim::wmma_bf16>(sm.p.x[cur][lane16], lsw, kk0 + 16u, lane);
        prim::wmma_bf16 wf1 =
            prim::wmma_frag_ld<prim::wmma_bf16>(sm.p.w[cur][lane16], lsw, kk0 + 16u, lane);
        acc = prim::mma_bf16(acc, xf1, wf1);
        if (step + 1u < steps) {
            commit_tile(cur ^ 1u, nx0, nx1, nw0, nw1);
            prim::lds_barrier();
        }
    }
    prim::lds_barrier();

    u32 half_r = lane >> 4u;
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) {
        sm.red[warp][prim::wmma_row(half_r, e)][lane16] = acc[e];
    }
    prim::lds_barrier();

    u32 ocol = tid & 15u;
    u32 orow0 = tid >> 4u;
#pragma unroll
    for (u32 pass = 0u; pass < 2u; pass++) {
        u32 orow = orow0 + (pass << 3u);
        if ((mi0 + orow) < m && (ni0 + ocol) < n) {
            float tot = sm.red[0][orow][ocol] + sm.red[1][orow][ocol]
                + sm.red[2][orow][ocol] + sm.red[3][orow][ocol];
            u64 oidx = (u64(b) * m + (mi0 + orow)) * n + (ni0 + ocol);
            rdb_st1(out, oidx, out_bf16, tot);
        }
    }
}

#endif

}  // namespace

// Assembles anchor codebook codes and RMS-normalized draft codes.
extern "C" __global__ RDB_BOUNDS void rocm_dflash_codes(
    const u8* __restrict__ proj_in,
    const u8* __restrict__ codebook,
    const u32* __restrict__ block_tokens,
    u8* __restrict__ out,
    u32 picks,
    u32 block,
    u32 width,
    u32 vocab,
    u32 first,
    float eps,
    float scale,
    u32 flags) {
    u32 row = blockIdx.x;
    if (row >= picks * block) {
        return;
    }
    RdbFlags fl{flags};
    u64 row_off = u64(row) * width;
    if ((row % block) == 0u) {
        u32 tok = block_tokens[row];
        for (u32 col = threadIdx.x * 4u; col < width; col += RDB_THREADS * 4u) {
            float4 v = rdb_fetch_code(
                codebook, tok, vocab, first, width, col, fl.bit(1u), true, scale);
            rdb_st4(out, row_off + col, fl.bit(2u), v);
        }
        return;
    }
    __shared__ float smem[RDB_WAVES];
    float sq = 0.0f;
    for (u32 col = threadIdx.x * 4u; col < width; col += RDB_THREADS * 4u) {
        float4 v = rdb_ld4(proj_in, row_off + col, fl.bit(0u));
        sq = rdb_dot4(sq, v, v);
    }
    float inv = rsqrtf(rdb_block_sum<RDB_WAVES>(sq, smem) / float(width) + eps);
    for (u32 col = threadIdx.x * 4u; col < width; col += RDB_THREADS * 4u) {
        float4 v = rdb_ld4(proj_in, row_off + col, fl.bit(0u));
        rdb_st4(out, row_off + col, fl.bit(2u), rdb_scale4(v, inv));
    }
}

// Row-wise mean of `a * b` with optional BF16 rounding.
extern "C" __global__ RDB_BOUNDS void rocm_dflash_rms(
    const u8* __restrict__ a,
    const u8* __restrict__ b,
    u8* __restrict__ out,
    u32 rows,
    u32 width,
    u32 flags) {
    u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    RdbFlags fl{flags};
    u64 row_off = u64(row) * width;
    __shared__ float smem[RDB_WAVES];
    float acc = 0.0f;
    for (u32 col = threadIdx.x * 4u; col < width; col += RDB_THREADS * 4u) {
        float4 av = rdb_ld4(a, row_off + col, fl.bit(0u));
        float4 bv = rdb_ld4(b, row_off + col, fl.bit(1u));
        float4 pv = rdb_round4(rdb_mul4(av, bv), fl.bit(3u));
        acc += (pv.x + pv.y) + (pv.z + pv.w);
    }
    float tot = rdb_block_sum<RDB_WAVES>(acc, smem);
    if (threadIdx.x == 0u) {
        rdb_st1(out, u64(row), fl.bit(2u), tot / float(width));
    }
}

// Fused bridge gate for non-anchor slots.
extern "C" __global__ RDB_BOUNDS void rocm_dflash_gate(
    const u8* __restrict__ q,
    const u8* __restrict__ s,
    const u8* __restrict__ bias,
    const u8* __restrict__ v,
    u8* __restrict__ out,
    u32 picks,
    u32 block,
    u32 rank,
    u32 flags) {
    rdb_gate_run<false>(q, s, bias, v, out, picks, block, 1u, rank, RdbFlags{flags});
}

// Fused refine gate across candidate slots.
extern "C" __global__ RDB_BOUNDS void rocm_dflash_refine_gate(
    const u8* __restrict__ q,
    const u8* __restrict__ s,
    const u8* __restrict__ bias,
    const u8* __restrict__ v,
    u8* __restrict__ out,
    u32 picks,
    u32 block,
    u32 k_cand,
    u32 rank,
    u32 flags) {
    rdb_gate_run<true>(q, s, bias, v, out, picks, block, k_cand, rank, RdbFlags{flags});
}

// Fused bridge residual output joining anchor and updated slots.
extern "C" __global__ RDB_BOUNDS void rocm_dflash_out(
    const u8* __restrict__ raw,
    const u8* __restrict__ rms,
    const u8* __restrict__ delta,
    u8* __restrict__ out,
    u32 picks,
    u32 block,
    u32 hidden,
    u32 flags) {
    u32 h4 = hidden >> 2u;
    u32 gid = blockIdx.x * RDB_THREADS + threadIdx.x;
    if (gid >= picks * block * h4) {
        return;
    }
    RdbFlags fl{flags};
    u32 row = gid / h4;
    u32 col = (gid - row * h4) << 2u;
    u32 slot = row % block;
    u64 raw_off = u64(row) * hidden + col;
    float4 rv = rdb_ld4(raw, raw_off, fl.bit(0u));
    if (slot == 0u) {
        rdb_st4(out, raw_off, fl.bit(3u), rv);
        return;
    }
    u32 d_row = (row / block) * (block - 1u) + (slot - 1u);
    float sc = rdb_ld1(rms, u64(row), fl.bit(1u));
    float4 dv = rdb_ld4(delta, u64(d_row) * hidden + col, fl.bit(2u));
    rdb_st4(out, raw_off, fl.bit(3u), rdb_scale_add(rv, dv, sc, fl.bit(4u), false));
}

// Fused predecessor token gather with optional scaling.
extern "C" __global__ RDB_BOUNDS void rocm_dflash_gather_pred(
    const u8* __restrict__ codebook,
    const u32* __restrict__ block_tokens,
    const u32* __restrict__ cands_flat,
    u8* __restrict__ out,
    u32 picks,
    u32 block,
    u32 k_cand,
    u32 width,
    u32 vocab,
    u32 first,
    float scale,
    u32 flags) {
    u32 tail = block - 1u;
    u32 w4 = width >> 2u;
    u32 gid = blockIdx.x * RDB_THREADS + threadIdx.x;
    if (gid >= picks * tail * k_cand * w4) {
        return;
    }
    RdbFlags fl{flags};
    u32 row = gid / w4;
    u32 col = (gid - row * w4) << 2u;
    u32 pn = row / k_cand;
    u32 step = pn % tail;
    u32 pick = pn / tail;
    u32 tok = (step == 0u)
        ? block_tokens[pick * block]
        : cands_flat[(pick * tail + (step - 1u)) * k_cand + (row % k_cand)];
    float4 v = rdb_fetch_code(
        codebook, tok, vocab, first, width, col, fl.bit(0u), fl.bit(2u), scale);
    rdb_st4(out, u64(row) * width + col, fl.bit(1u), v);
}

// Fused refine residual add and weighted RMS norm.
extern "C" __global__ RDB_RN_BOUNDS void rocm_dflash_refine_norm(
    const u8* __restrict__ raw,
    const u8* __restrict__ rms,
    const u8* __restrict__ delta,
    const u8* __restrict__ norm_w,
    u8* __restrict__ out,
    u32 picks,
    u32 block,
    u32 k_cand,
    u32 hidden,
    float eps,
    u32 flags) {
    u32 tail = block - 1u;
    u32 row = blockIdx.x;
    if (row >= picks * tail * k_cand) {
        return;
    }
    RdbFlags fl{flags};
    u32 pn = row / k_cand;
    u32 raw_row = (pn / tail) * block + (pn % tail) + 1u;
    float sc = rdb_ld1(rms, u64(raw_row), fl.bit(1u));
    u64 raw_base = u64(raw_row) * hidden;
    u64 row_base = u64(row) * hidden;

    __shared__ float smem[RDB_RN_WAVES];
    float sq = 0.0f;
    for (u32 col = threadIdx.x * 4u; col < hidden; col += RDB_RN_THREADS * 4u) {
        float4 rv = rdb_round4(rdb_ld4(raw, raw_base + col, fl.bit(0u)), fl.bit(7u));
        float4 dv = rdb_ld4(delta, row_base + col, fl.bit(2u));
        float4 xv = rdb_scale_add(rv, dv, sc, fl.bit(5u), fl.bit(6u));
        sq = rdb_dot4(sq, xv, xv);
    }
    float inv = rsqrtf(rdb_block_sum<RDB_RN_WAVES>(sq, smem) / float(hidden) + eps);
    for (u32 col = threadIdx.x * 4u; col < hidden; col += RDB_RN_THREADS * 4u) {
        float4 rv = rdb_round4(rdb_ld4(raw, raw_base + col, fl.bit(0u)), fl.bit(7u));
        float4 dv = rdb_ld4(delta, row_base + col, fl.bit(2u));
        float4 xv = rdb_scale_add(rv, dv, sc, fl.bit(5u), fl.bit(6u));
        float4 wv = rdb_scale4(rdb_ld4(norm_w, u64(col), fl.bit(3u)), inv);
        rdb_st4(out, row_base + col, fl.bit(4u), rdb_mul4(xv, wv));
    }
}

// Wave-reduced BF16/F32 batched row dot product.
extern "C" __global__ RDB_BOUNDS void rocm_dflash_dot(
    const u8* __restrict__ x,
    const u8* __restrict__ w,
    u8* __restrict__ out,
    u32 batches,
    u32 m,
    u32 n,
    u32 k,
    u32 x_div,
    u32 flags) {
    RdbDotCoord pos = rdb_dot_coord(batches, m, n, k, x_div);
    if (!pos.live) {
        return;
    }
    RdbFlags fl{flags};
    u32 lane = threadIdx.x & RDB_LANE_MASK;
    u64 w_base = u64(pos.batch * n + pos.col_n) * k;
    float acc = 0.0f;
    for (u32 col = lane * 4u; col < k; col += RDB_WAVE_STEP) {
        float4 xv = rdb_ld4(x, pos.x_base + col, fl.bit(0u));
        float4 wv = rdb_ld4(w, w_base + col, fl.bit(1u));
        acc = rdb_dot4(acc, xv, wv);
    }
    acc = rdb_wave_sum(acc);
    if (lane == 0u) {
        rdb_st1(out, u64(pos.out_idx), fl.bit(2u), acc);
    }
}

// Wave-reduced quantized batched dot with table gather.
extern "C" __global__ RDB_BOUNDS void rocm_dflash_gather_dot(
    const u8* __restrict__ x,
    const u8* __restrict__ table,
    const u32* __restrict__ ids,
    u8* __restrict__ out,
    u32 batches,
    u32 m,
    u32 n,
    u32 k,
    u32 x_div,
    u32 vocab,
    u32 first,
    u32 flags) {
    RdbDotCoord pos = rdb_dot_coord(batches, m, n, k, x_div);
    if (!pos.live) {
        return;
    }
    RdbFlags fl{flags};
    u32 lane = threadIdx.x & RDB_LANE_MASK;
    u32 tok = ids[pos.batch * n + pos.col_n];
    if (tok < first || (tok - first) >= vocab) {
        if (lane == 0u) {
            rdb_st1(out, u64(pos.out_idx), fl.bit(2u), 0.0f);
        }
        return;
    }
    u32 w_row = tok - first;
    float acc = 0.0f;
    if (fl.bit(3u)) {
        const u8* row_ptr = table + u64(w_row) * (u64(k >> 5u) * 18ull);
        u32 nib_off = 2u + ((lane & 7u) << 1u);
        for (u32 col = lane * 4u; col < k; col += RDB_WAVE_STEP) {
            float4 xv = rdb_ld4(x, pos.x_base + col, fl.bit(0u));
            const u8* gp = row_ptr + u64(col >> 5u) * 18ull;
            float sc = prim::from_fp16(*reinterpret_cast<const u16*>(gp));
            acc = rdb_dot4_i4(acc, *reinterpret_cast<const u16*>(gp + nib_off), sc, xv);
        }
    } else if (fl.bit(4u)) {
        const u8* row_ptr = table + u64(w_row) * (u64(k >> 7u) * 132ull);
        u32 fp8_off = 4u + ((lane & 31u) << 2u);
        for (u32 col = lane * 4u; col < k; col += RDB_WAVE_STEP) {
            float4 xv = rdb_ld4(x, pos.x_base + col, fl.bit(0u));
            const u8* gp = row_ptr + u64(col >> 7u) * 132ull;
            float sc = *reinterpret_cast<const float*>(gp);
            float4 wv = prim::from_e4m3x4(*reinterpret_cast<const u32*>(gp + fp8_off));
            acc = fmaf(sc, rdb_dot4(0.0f, xv, wv), acc);
        }
    } else {
        u64 w_base = u64(w_row) * k;
        for (u32 col = lane * 4u; col < k; col += RDB_WAVE_STEP) {
            float4 xv = rdb_ld4(x, pos.x_base + col, fl.bit(0u));
            float4 wv = rdb_ld4(table, w_base + col, fl.bit(1u));
            acc = rdb_dot4(acc, xv, wv);
        }
    }
    acc = rdb_wave_sum(acc);
    if (lane == 0u) {
        rdb_st1(out, u64(pos.out_idx), fl.bit(2u), acc);
    }
}

// RDNA BF16 WMMA batched row dot product.
extern "C" __global__ RDB_TC_BOUNDS void rocm_dflash_dot_tc(
    const u8* __restrict__ x,
    const u8* __restrict__ w,
    u8* __restrict__ out,
    u32 batches,
    u32 m,
    u32 n,
    u32 k,
    u32 x_div,
    u32 flags) {
#if (defined(__GFX11__) || defined(__GFX12__)) && TESSERA_LANES == 32
    rdb_tc_run<false>(x, w, nullptr, out, batches, m, n, k, x_div, 0u, 0u, RdbFlags{flags});
#else
    (void)x;
    (void)w;
    (void)out;
    (void)batches;
    (void)m;
    (void)n;
    (void)k;
    (void)x_div;
    (void)flags;
#endif
}

// RDNA BF16/INT4 WMMA batched dot with table gather.
extern "C" __global__ RDB_TC_BOUNDS void rocm_dflash_gdot_tc(
    const u8* __restrict__ x,
    const u8* __restrict__ table,
    const u32* __restrict__ ids,
    u8* __restrict__ out,
    u32 batches,
    u32 m,
    u32 n,
    u32 k,
    u32 x_div,
    u32 vocab,
    u32 first,
    u32 flags) {
#if (defined(__GFX11__) || defined(__GFX12__)) && TESSERA_LANES == 32
    rdb_tc_run<true>(x, table, ids, out, batches, m, n, k, x_div, vocab, first, RdbFlags{flags});
#else
    (void)x;
    (void)table;
    (void)ids;
    (void)out;
    (void)batches;
    (void)m;
    (void)n;
    (void)k;
    (void)x_div;
    (void)vocab;
    (void)first;
    (void)flags;
#endif
}

#endif
