// F16 Tensor-Core BM=16 grouped MXFP4 gate+up and down+mix decode kernels.

#if defined(TESSERA_CUDA)

constexpr u32 PMX4_THREADS = 128u;
constexpr u32 PMX4_WARPS = 4u;
constexpr u32 PMX4_GU_TC_THREADS = 64u;
constexpr u32 PMX4_GU_TC_BLK = 4u;
constexpr u32 PMX4_DGRP_TC_BLK = 2u;
constexpr u32 PMX4_TC_ROW_U32 = 68u;
constexpr u32 PMX4_TC_DW_U32 = 4908u;

namespace {

static __device__ __forceinline__ void pmx4_add2(mma::y_t* out, u64 off, float v0, float v1) {
#if defined(Y_BF16)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u32 pk = mma::f32x2_to_bf16x2(v0, v1);
    u16* p = reinterpret_cast<u16*>(out) + off;
    asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(p), "r"(pk) : "memory");
#else
    mma::store_y(out, off, v0);
    mma::store_y(out, off + 1ull, v1);
#endif
#else
    float* p = reinterpret_cast<float*>(out) + off;
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v0) : "memory");
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p + 1u), "f"(v1) : "memory");
#endif
}

static __device__ __forceinline__ uint4 pmx4_ld_safe(const u8* w, u64 off, u64 w_total) {
    if (off + 16ull <= w_total) return pmx4_ld4(w + off);
    u32 v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u, rem = (off < w_total) ? static_cast<u32>(w_total - off) : 0u;
#pragma unroll 1
    for (u32 j = 0u; j < rem; j++) {
        u32 b = u32(__ldg(w + off + u64(j))) << ((j & 3u) << 3u), wi = j >> 2u;
        if (wi == 0u) v0 |= b; else if (wi == 1u) v1 |= b; else if (wi == 2u) v2 |= b; else v3 |= b;
    }
    return make_uint4(v0, v1, v2, v3);
}

static __device__ __forceinline__ uint4 pmx4_ld_w4(const u8* w, u64 off, u64 w_total) {
#if defined(PMX4_ALIGN16) && PMX4_ALIGN16 == 1
    (void)w_total;
    return pmx4_ld4(w + off);
#else
    return pmx4_ld_safe(w, off, w_total);
#endif
}

static __device__ __forceinline__ void pmx4_add64(
    mma::y_t* out, u64 base, const float* row, u32 rem, u32 lane) {
#if defined(Y_BF16)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if ((reinterpret_cast<u64>(out) & 15ull) == 0ull && (base & 7ull) == 0ull && (rem & 7u) == 0u) {
        u32 c8 = lane << 3u;
        if (lane < 8u && c8 < rem) {
            float4 v0 = *reinterpret_cast<const float4*>(row + c8);
            float4 v1 = *reinterpret_cast<const float4*>(row + c8 + 4u);
            u16* p = reinterpret_cast<u16*>(out) + base + u64(c8);
            asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                         :: "l"(p),
                         "r"(mma::f32x2_to_bf16x2(v0.x, v0.y)),
                         "r"(mma::f32x2_to_bf16x2(v0.z, v0.w)),
                         "r"(mma::f32x2_to_bf16x2(v1.x, v1.y)),
                         "r"(mma::f32x2_to_bf16x2(v1.z, v1.w)) : "memory");
        }
        return;
    }
#endif
    u32 c2 = lane << 1u;
    if (c2 < rem) pmx4_add2(out, base + u64(c2), row[c2], row[c2 + 1u]);
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u32 c4 = lane << 2u;
    if (lane < 16u && c4 < rem) {
        float4 v = *reinterpret_cast<const float4*>(row + c4);
        float* p = reinterpret_cast<float*>(out) + base + u64(c4);
        asm volatile("red.global.v4.f32.add [%0], {%1,%2,%3,%4};"
                     :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
#else
    for (u32 c = lane; c < 64u && c < rem; c += 32u) {
        float* p = reinterpret_cast<float*>(out) + base + u64(c);
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(row[c]) : "memory");
    }
#endif
#endif
}

static __device__ __forceinline__ float pmx4_swiglu(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fmaxf(fminf(u, lim), -lim);
    }
    return (g / (1.0f + expf(-g))) * u;
}

static __device__ __forceinline__ void pmx4_e2m1x8(u32 q, u32& h0, u32& h1, u32& h2, u32& h3) {
    pmx4_e2m1_h4(q, h0, h1, h2, h3);
}

static __device__ __forceinline__ u32 pmx4_f2_to_h2(float a, float b) {
    return prim::to_fp16x2(fminf(fmaxf(a, -65504.0f), 65504.0f), fminf(fmaxf(b, -65504.0f), 65504.0f));
}

static __device__ __forceinline__ u32 pmx4_ldg_x2_h2(const mma::x_t* p) {
#if defined(X_BF16)
    u32 b2 = __ldg(reinterpret_cast<const u32*>(p));
    return pmx4_f2_to_h2(__uint_as_float(b2 << 16u), __uint_as_float(b2 & 0xFFFF0000u));
#else
    float2 f = __ldg(reinterpret_cast<const float2*>(p));
    return pmx4_f2_to_h2(f.x, f.y);
#endif
}

template <u32 NT, u32 X_STRIDE>
static __device__ __forceinline__ void pmx4_tc_blk_raw(
    const u8* q8, u32 qo0, u32 qo8, float sc0, float sc8, const u16 (*sm_x)[X_STRIDE], u32 x_k0,
    u32 g, u32 t, float acc[NT][4]) {
    u32 q0 = u32(q8[qo0 + t]) | (u32(q8[qo8 + t]) << 8u)
        | (u32(q8[qo0 + 4u + t]) << 16u) | (u32(q8[qo8 + 4u + t]) << 24u);
    u32 q1 = u32(q8[qo0 + 8u + t]) | (u32(q8[qo8 + 8u + t]) << 8u)
        | (u32(q8[qo0 + 12u + t]) << 16u) | (u32(q8[qo8 + 12u + t]) << 24u);
    u32 a0[4], a1[4];
    pmx4_e2m1x8(q0, a0[0], a0[1], a0[2], a0[3]);
    pmx4_e2m1x8(q1, a1[0], a1[1], a1[2], a1[3]);
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        u32 tr = (ti << 3u) + g, k0 = x_k0 + (t << 1u);
        u32 b0[2] = {*reinterpret_cast<const u32*>(&sm_x[tr][k0]), *reinterpret_cast<const u32*>(&sm_x[tr][k0 + 8u])};
        mma::mma_m16n8k16(p, a0, b0);
        u32 b1[2] = {*reinterpret_cast<const u32*>(&sm_x[tr][k0 + 16u]), *reinterpret_cast<const u32*>(&sm_x[tr][k0 + 24u])};
        mma::mma_m16n8k16(p, a1, b1);
        acc[ti][0] = fmaf(sc0, p[0], acc[ti][0]); acc[ti][1] = fmaf(sc0, p[1], acc[ti][1]);
        acc[ti][2] = fmaf(sc8, p[2], acc[ti][2]); acc[ti][3] = fmaf(sc8, p[3], acc[ti][3]);
    }
}

template <u32 NT, u32 X_STRIDE>
static __device__ __forceinline__ void pmx4_tc_blk(
    const u8* w8, u32 bo0, u32 bo8, const u16 (*sm_x)[X_STRIDE], u32 x_k0, u32 g, u32 t,
    float acc[NT][4]) {
    pmx4_tc_blk_raw<NT, X_STRIDE>(
        w8, bo0 + 1u, bo8 + 1u, pmx4_e8m0(w8[bo0]), pmx4_e8m0(w8[bo8]), sm_x, x_k0, g, t, acc);
}

struct alignas(16) Pmx4GuTcSmem {
    union {
        struct {
            u32 wg[2][16][PMX4_TC_ROW_U32];
            u32 wu[2][16][PMX4_TC_ROW_U32];
        };
        float red[2][2][16][16];
    };
    u16 x_f16[2][16][64];
    u64 x_off[16];
    u32 rid[16];
};

struct alignas(16) Pmx4DgrpTcSmem {
    u16 x_f16[16][576];
    union {
        u32 w_raw[PMX4_TC_DW_U32];
        float out[16][64];
    };
    u32 tok[16];
    float gw[16];
};

template <u32 NT>
static __device__ __forceinline__ void pmx4_gu_tc_run(
    Pmx4GuTcSmem& sm, const mma::x_t* x, const u8* wg, const u8* wu, u32 k, u64 w_row0, u32 count,
    u32 stride, u32 nr, u32 warp, u32 lane, float ag[NT][4], float au[NT][4]) {
    u32 k_blks = k >> 5u, k_chunks = k >> 9u, c_beg = (warp == 0u) ? 0u : (k_chunks >> 1u);
    u32 c_end = (warp == 0u) ? (k_chunks >> 1u) : k_chunks, g = lane >> 2u, t = lane & 3u;
    u64 row_bytes = u64(k_blks) * 17ull, w_total = u64(count) * u64(stride) * row_bytes;
    const u8 *wg8 = reinterpret_cast<const u8*>(sm.wg[warp]), *wu8 = reinterpret_cast<const u8*>(sm.wu[warp]);
    constexpr u32 R_STR = PMX4_TC_ROW_U32 * 4u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) { ag[ti][0] = ag[ti][1] = ag[ti][2] = ag[ti][3] = 0.0f; au[ti][0] = au[ti][1] = au[ti][2] = au[ti][3] = 0.0f; }
#pragma unroll 1
    for (u32 ch = c_beg; ch < c_end; ch++) {
        u64 ch_off = u64(ch) * 272ull;
        for (u32 idx = lane; idx < 16u * 17u; idx += 32u) {
            u32 r = idx / 17u, v = idx - r * 17u;
            u64 off = (w_row0 + r) * row_bytes + ch_off + (u64(v) << 4u);
            *reinterpret_cast<uint4*>(&sm.wg[warp][r][v << 2u]) = pmx4_ld_w4(wg, off, w_total);
            *reinterpret_cast<uint4*>(&sm.wu[warp][r][v << 2u]) = pmx4_ld_w4(wu, off, w_total);
        }
        __syncwarp();
        u32 k_ch0 = ch << 9u;
#pragma unroll 1
        for (u32 sub = 0u; sub < 8u; sub++) {
            u32 k_s0 = k_ch0 + (sub << 6u);
            for (u32 r = 0u; r < (NT << 3u); r++) {
                u32 v = (r < nr) ? pmx4_ldg_x2_h2(x + sm.x_off[r] + k_s0 + (lane << 1u)) : 0u;
                *reinterpret_cast<u32*>(&sm.x_f16[warp][r][lane << 1u]) = v;
            }
            __syncwarp();
#pragma unroll
            for (u32 sb = 0u; sb < 2u; sb++) {
                u32 bo0 = g * R_STR + ((sub << 1u) + sb) * 17u;
                pmx4_tc_blk<NT, 64u>(wg8, bo0, bo0 + 8u * R_STR, sm.x_f16[warp], sb << 5u, g, t, ag);
                pmx4_tc_blk<NT, 64u>(wu8, bo0, bo0 + 8u * R_STR, sm.x_f16[warp], sb << 5u, g, t, au);
            }
            __syncwarp();
        }
    }
}

template <u32 NT>
static __device__ __forceinline__ void pmx4_dgrp_tc_run(
    Pmx4DgrpTcSmem& sm, u32 rem0, u32 rb, u32 k_blks, u32 nr, u32 warp, u32 lane) {
    u32 g = lane >> 2u, t = lane & 3u;
    const u8* w8 = reinterpret_cast<const u8*>(sm.w_raw);
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1
    (void)rem0; (void)rb;
    const u8* s8 = w8 + (k_blks << 10u);
    u32 sr0 = ((warp << 4u) + g) * k_blks, sr8 = sr0 + (k_blks << 3u);
#pragma unroll 1
    for (u32 bi = 0u; bi < k_blks; bi++) {
        u32 s0 = sr0 + bi, s8i = sr8 + bi;
        pmx4_tc_blk_raw<NT, 576u>(w8, s0 << 4u, s8i << 4u, pmx4_e8m0(s8[s0]), pmx4_e8m0(s8[s8i]), sm.x_f16, bi << 5u, g, t, acc);
    }
#else
    u32 r0_off = rem0 + ((warp << 4u) + g) * rb, r8_off = r0_off + (rb << 3u);
#pragma unroll 1
    for (u32 bi = 0u; bi < k_blks; bi++) pmx4_tc_blk<NT, 576u>(w8, r0_off + bi * 17u, r8_off + bi * 17u, sm.x_f16, bi << 5u, g, t, acc);
#endif
    prim::block_sync();
    u32 c_lo = (warp << 4u) + g, c_hi = c_lo + 8u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tok0 = (ti << 3u) + (t << 1u), tok1 = tok0 + 1u;
        if (tok0 < nr) { float gw0 = sm.gw[tok0]; sm.out[tok0][c_lo] = acc[ti][0] * gw0; sm.out[tok0][c_hi] = acc[ti][2] * gw0; }
        if (tok1 < nr) { float gw1 = sm.gw[tok1]; sm.out[tok1][c_lo] = acc[ti][1] * gw1; sm.out[tok1][c_hi] = acc[ti][3] * gw1; }
    }
}

}  // namespace

#if !defined(PMX4_KIND) || PMX4_KIND == 6
// F16 Tensor-Core BM=16 grouped MXFP4 gate+up+SwiGLU kernel.
extern "C" __global__ __launch_bounds__(PMX4_GU_TC_THREADS, PMX4_GU_TC_BLK) void ds41_pmx4_grp_tc(
    const mma::x_t* x, const u8* wg, const u8* wu, const u32* meta, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 repeat, u32 max_tiles, float lim) {
    TESSERA_PDL();
    __shared__ Pmx4GuTcSmem sm;
    u32 tile_idx = blockIdx.y, tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, col_cta = blockIdx.x << 4u;
    if (tile_idx >= meta[0] || col_cta >= n) return;
    u32 e = meta[1u + 3u * tile_idx], start = meta[2u + 3u * tile_idx], nr = meta[3u + 3u * tile_idx];
    const u32* order = meta + 1u + 3u * max_tiles;
    if (e == count) {
        for (u32 idx = tid; idx < nr * 16u; idx += PMX4_GU_TC_THREADS)
            mma::store_y(out, u64(order[start + (idx >> 4u)]) * u64(n) + u64(col_cta + (idx & 15u)), 0.0f);
        return;
    }
    if (tid < nr) { u32 row = order[start + tid]; sm.rid[tid] = row; sm.x_off[tid] = u64(row / repeat) * u64(k); }
    prim::block_sync();
    u64 w_row0 = u64(e) * u64(stride) + u64(offset) + u64(col_cta);
    u32 g = lane >> 2u, t = lane & 3u;
    if (nr <= 8u) {
        float ag[1][4], au[1][4];
        pmx4_gu_tc_run<1u>(sm, x, wg, wu, k, w_row0, count, stride, nr, warp, lane, ag, au);
        prim::block_sync();
        u32 tok0 = t << 1u, tok1 = tok0 + 1u;
        sm.red[0][warp][tok0][g] = ag[0][0]; sm.red[0][warp][tok1][g] = ag[0][1];
        sm.red[0][warp][tok0][g + 8u] = ag[0][2]; sm.red[0][warp][tok1][g + 8u] = ag[0][3];
        sm.red[1][warp][tok0][g] = au[0][0]; sm.red[1][warp][tok1][g] = au[0][1];
        sm.red[1][warp][tok0][g + 8u] = au[0][2]; sm.red[1][warp][tok1][g + 8u] = au[0][3];
    } else {
        float ag[2][4], au[2][4];
        pmx4_gu_tc_run<2u>(sm, x, wg, wu, k, w_row0, count, stride, nr, warp, lane, ag, au);
        prim::block_sync();
#pragma unroll
        for (u32 ti = 0u; ti < 2u; ti++) {
            u32 tok0 = (ti << 3u) + (t << 1u), tok1 = tok0 + 1u;
            sm.red[0][warp][tok0][g] = ag[ti][0]; sm.red[0][warp][tok1][g] = ag[ti][1];
            sm.red[0][warp][tok0][g + 8u] = ag[ti][2]; sm.red[0][warp][tok1][g + 8u] = ag[ti][3];
            sm.red[1][warp][tok0][g] = au[ti][0]; sm.red[1][warp][tok1][g] = au[ti][1];
            sm.red[1][warp][tok0][g + 8u] = au[ti][2]; sm.red[1][warp][tok1][g + 8u] = au[ti][3];
        }
    }
    prim::block_sync();
    for (u32 idx = tid; idx < nr * 16u; idx += PMX4_GU_TC_THREADS) {
        u32 tok = idx >> 4u, c = idx & 15u;
        mma::store_y(out, u64(sm.rid[tok]) * u64(n) + u64(col_cta + c),
                     pmx4_swiglu(sm.red[0][0][tok][c] + sm.red[0][1][tok][c],
                                 sm.red[1][0][tok][c] + sm.red[1][1][tok][c], lim));
    }
}
#endif

#if !defined(PMX4_KIND) || PMX4_KIND == 7
// F16 Tensor-Core BM=16 grouped MXFP4 down_proj + mix kernel.
extern "C" __global__ __launch_bounds__(PMX4_THREADS, PMX4_DGRP_TC_BLK) void ds41_pmx4_dgrp_tc(
    const mma::x_t* x, const u8* w, const void* gates, const u32* meta, mma::y_t* out, u32 n, u32 k,
    u32 count, u32 stride, u32 offset, u32 top_k, u32 max_tiles, u32 g_bf16 PMX4_CS_P1) {
    TESSERA_PDL();
    if (top_k == 0u) { pmx4_zero_out(out, k, n); return; }
    __shared__ Pmx4DgrpTcSmem sm;
    u32 tile_idx = blockIdx.y, tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, col_cta = blockIdx.x << 6u;
    if (tile_idx >= meta[0] || col_cta >= n) return;
    u32 e = meta[1u + 3u * tile_idx];
    if (e == count) return;
    u32 start = meta[2u + 3u * tile_idx], nr = meta[3u + 3u * tile_idx];
    const u32* order = meta + 1u + 3u * max_tiles;
    if (tid < nr) {
        u32 p_idx = order[start + tid];
        sm.tok[tid] = p_idx / top_k;
        sm.gw[tid] = g_bf16 ? __uint_as_float(u32(__ldg(static_cast<const u16*>(gates) + p_idx)) << 16u)
                            : __ldg(static_cast<const float*>(gates) + p_idx);
    }
    u32 pad_rows = (nr <= 8u) ? 8u : 16u, k2 = k >> 1u;
    for (u32 idx = tid; idx < pad_rows * k2; idx += PMX4_THREADS) {
        u32 r = idx / k2, c2 = (idx - r * k2) << 1u;
        *reinterpret_cast<u32*>(&sm.x_f16[r][c2]) = (r < nr) ? pmx4_ldg_x2_h2(x + u64(order[start + r]) * u64(k) + c2) : 0u;
    }
    u32 k_blks = k >> 5u;
#if defined(PMX4_PLANAR) && PMX4_PLANAR == 1
    u32 n_qv4 = k_blks << 6u, n_sv4 = k_blks << 2u;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks), r0 = u64(offset + col_cta);
    u64 exp_off = u64(e) * u64(stride) * (q_rb + s_rb);
    const u8* wq0 = w + exp_off + r0 * q_rb;
    const u8* ws0 = w + exp_off + u64(stride) * q_rb + r0 * s_rb;
    for (u32 i = tid; i < n_qv4; i += PMX4_THREADS) {
        *reinterpret_cast<uint4*>(&sm.w_raw[i << 2u]) = pmx4_ld4(wq0 + (u64(i) << 4u));
    }
    Pmx4CsView csv = pmx4_cs_view(PMX4_CS_W, count, stride, k_blks);
    if (pmx4_cs_on(csv)) {
        u8* s8_dst = reinterpret_cast<u8*>(&sm.w_raw[n_qv4 << 2u]);
        if (tid < 64u && col_cta + tid < n) {
            u32 d = pmx4_cs_desc(csv, e, offset + col_cta + tid, stride);
            pmx4_cs_row(csv, d, ws0 + u64(tid) * u64(k_blks), s8_dst + tid * k_blks, k_blks);
        }
    } else {
        for (u32 i = tid; i < n_sv4; i += PMX4_THREADS) {
            *reinterpret_cast<uint4*>(&sm.w_raw[(n_qv4 + i) << 2u]) = pmx4_ld4(ws0 + (u64(i) << 4u));
        }
    }
    u32 rem0 = 0u, rb = 0u;
#else
    u32 rb = k_blks * 17u;
    u64 w_total = u64(count) * u64(stride) * u64(rb);
    u64 w_off = (u64(e) * u64(stride) + u64(offset) + u64(col_cta)) * u64(rb);
    u32 rem0 = static_cast<u32>(w_off & 15ull);
    u64 base_off = w_off - u64(rem0);
    u32 n_v4 = (rem0 + 64u * rb + 15u) >> 4u;
    for (u32 i = tid; i < n_v4; i += PMX4_THREADS) {
        *reinterpret_cast<uint4*>(&sm.w_raw[i << 2u]) =
            pmx4_ld_w4(w, base_off + (u64(i) << 4u), w_total);
    }
#endif
    prim::block_sync();
    if (nr <= 8u) {
        pmx4_dgrp_tc_run<1u>(sm, rem0, rb, k_blks, nr, warp, lane);
    } else {
        pmx4_dgrp_tc_run<2u>(sm, rem0, rb, k_blks, nr, warp, lane);
    }
    prim::block_sync();
    for (u32 r = warp; r < nr; r += PMX4_WARPS) {
        pmx4_add64(out, u64(sm.tok[r]) * u64(n) + u64(col_cta), sm.out[r], n - col_cta, lane);
    }
}
#endif

#endif
