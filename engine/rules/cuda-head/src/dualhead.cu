// Exact BF16 head argmax, screened by an INT4_G32 copy.

#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include <tessera/1/matmul>

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DH_THREADS = DH_WARPS * 32u;
constexpr u32 DH_FIN_THREADS = DH_FIN_WARPS * 32u;
// Rows share one `u32` candidate mask.
constexpr u32 DH_MASK = 32u;
constexpr u32 DH_MMA_BN = 64u;
#define DH_MMA_BLK(W) ((DH_WARPS == 8u) ? (W) : 1u)
// The records' head: the count, then the largest BF16 magnitude.
constexpr u32 DH_HEAD = 16u;
constexpr float DH_MIN_SCALE = 1.0f / 4194304.0f;

TESSERA_FN float dh_neg_inf() { return __uint_as_float(0xff800000u); }

TESSERA_FN float dh_warp_sum(float v) {
    for (u32 d = 16u; d > 0u; d >>= 1u) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

// NaN and -inf never win, as in the plain argmax.
TESSERA_FN void dh_better(float v, u32 i, float& bv, u32& bi) {
    if (v > dh_neg_inf() && (v > bv || (v == bv && i < bi))) {
        bv = v;
        bi = i;
    }
}

// Monotone post-matmul scaling and clamped softcap, matching `map.rs`.
TESSERA_FN float dh_post(float v, float s0, float s1, u32 use_tanh, float s2) {
    if (s0 != 1.0f) v *= s0;
    if (s1 != 1.0f) v *= s1;
    if (use_tanh != 0u) v = tanhf(fminf(fmaxf(v, -8.0f), 8.0f));
    if (s2 != 1.0f) v *= s2;
    return v;
}

// Folds (value, index) pairs across the warp, then the block.
template <u32 WARPS>
TESSERA_FN void dh_block_best(float& bv, u32& bi, float* sv, u32* si) {
    for (u32 d = 16u; d > 0u; d >>= 1u) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, d);
        u32 oi = __shfl_xor_sync(0xffffffffu, bi, d);
        dh_better(ov, oi, bv, bi);
    }
    u32 warp = threadIdx.x >> 5u;
    if ((threadIdx.x & 31u) == 0u) sv[warp] = bv, si[warp] = bi;
    prim::block_sync();
    for (u32 j = 0u; j < WARPS; j++) dh_better(sv[j], si[j], bv, bi);
}

// Eight inputs from element `at`.
TESSERA_FN void dh_x8(const u8* x, u32 x_bf16, u64 at, float (&v)[8]) {
    if (x_bf16 != 0u) {
        uint4 q = __ldg(reinterpret_cast<const uint4*>(x + at * 2u));
        u32 w[4] = {q.x, q.y, q.z, q.w};
        for (u32 j = 0u; j < 4u; j++) {
            v[2u * j] = __uint_as_float(w[j] << 16u);
            v[2u * j + 1u] = __uint_as_float(w[j] & 0xffff0000u);
        }
    } else {
        float4 a = __ldg(reinterpret_cast<const float4*>(x + at * 4u));
        float4 b = __ldg(reinterpret_cast<const float4*>(x + at * 4u + 16u));
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
        v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    }
}

// Row `i`'s dots, summed in fast_gemv's order.
template <u32 ROWS>
TESSERA_FN void dh_exact(
    const u16* w, const u8* x, u32 x_bf16, u32 rows, u32 rmask, u32 k, u32 i,
    float (&acc)[ROWS]) {
    const u16* wr = w + u64(i) * k;
#pragma unroll
    for (u32 r = 0u; r < ROWS; r++) acc[r] = 0.0f;
    for (u32 c0 = (threadIdx.x & 31u) * 8u; c0 < k; c0 += 256u * DH_UNROLL) {
        uint4 q[DH_UNROLL];
#pragma unroll
        for (u32 c = 0u; c < DH_UNROLL; c++) {
            if (c0 + c * 256u < k) q[c] = __ldg(reinterpret_cast<const uint4*>(wr + c0 + c * 256u));
        }
#pragma unroll
        for (u32 c = 0u; c < DH_UNROLL; c++) {
            u32 e = c0 + c * 256u;
            if (e >= k) break;
            u32 ws[4] = {q[c].x, q[c].y, q[c].z, q[c].w};
            float wv[8];
#pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                u32 h = ws[j >> 1u];
                wv[j] = __uint_as_float(j & 1u ? h & 0xffff0000u : h << 16u);
            }
#pragma unroll
            for (u32 r = 0u; r < ROWS; r++) {
                if constexpr (ROWS > 1u) {
                    if (r >= rows) break;
                    if (((rmask >> r) & 1u) == 0u) continue;
                }
                float xv[8];
                dh_x8(x, x_bf16, u64(r) * k + e, xv);
                // The decode GEMV's order: each four elements last to first.
#pragma unroll
                for (u32 q4 = 0u; q4 < 8u; q4 += 4u) {
#pragma unroll
                    for (u32 j = q4 + 3u; j + 1u > q4; j--) {
                        acc[r] = fmaf(wv[j], xv[j], acc[r]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (u32 r = 0u; r < ROWS; r++) {
        if (ROWS == 1u || (r < rows && ((rmask >> r) & 1u) != 0u)) acc[r] = dh_warp_sum(acc[r]);
    }
}

TESSERA_FN float dh_exact_one(const u16* w, const u8* x, u32 x_bf16, u32 k, u32 i) {
    float acc[1];
    dh_exact<1u>(w, x, x_bf16, 1u, 1u, k, i, acc);
    return acc[0];
}

// Rounds a non-negative float strictly up to BF16 (NaN/Inf -> +Inf).
TESSERA_FN u16 dh_bf16_ceil(float v) {
    u32 b = __float_as_uint(v);
    if ((b & 0x7fffffffu) == 0u) return 0u;
    if ((b & 0x7f800000u) == 0x7f800000u) return 0x7f80u;
    u32 hi = (b + 0xffffu) >> 16u;
    return u16(hi > 0x7f80u ? 0x7f80u : hi);
}

// Merges rank floors for row `r`, falling back on non-finite.
TESSERA_FN float dh_row_floor(const u32* floors, u32 r, u32 floor_ranks) {
    u64 base = u64(r) * floor_ranks;
    float f = __uint_as_float(floors[base]);
    bool ok = isfinite(f);
    for (u32 rk = 1u; rk < floor_ranks; rk++) {
        float fk = __uint_as_float(floors[base + rk]);
        if (!isfinite(fk)) {
            ok = false;
        } else if (ok) {
            f = fmaxf(f, fk);
        }
    }
    return ok ? f : dh_neg_inf();
}

TESSERA_FN float dh_bf16_load(u16 h) { return __uint_as_float(u32(h) << 16u); }

// Computes per-group input norms and initializes tile floors.
template <u32 MAX_R>
TESSERA_FN void dh_screen_norms(
    const u8* x, u32 x_bf16, u32 r_base, u32 r_cnt, u32 n, u32 k, u32 groups, bool cert, u16* xn,
    float* l1, float* floors, u32* floor_at) {
    for (u32 t = threadIdx.x; t < MAX_R; t += DH_THREADS) l1[t] = 0.0f;
    if (floors != nullptr) {
        for (u32 t = threadIdx.x; t < MAX_R * DH_WARPS; t += DH_THREADS) {
            floors[t] = dh_neg_inf(), floor_at[t] = n;
        }
    }
    prim::block_sync();
    if (cert) {
        u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
        u32 g_chunks = groups >> 3u;
        u32 total = r_cnt * g_chunks;
        for (u32 wg = warp; wg < total; wg += DH_WARPS) {
            u32 r = wg / g_chunks;
            u32 grp = ((wg - r * g_chunks) << 3u) + (lane >> 2u);
            u32 q = lane & 3u;
            float xv[8], m = 0.0f, ss = 0.0f, a1 = 0.0f;
            dh_x8(x, x_bf16, u64(r_base + r) * k + u64(grp) * 32u + q * 8u, xv);
#pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                float ax = fabsf(xv[j]);
                m = fmaxf(m, ax);
                a1 += ax;
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1u));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2u));
            if (m > 0.0f) {
#pragma unroll
                for (u32 j = 0u; j < 8u; j++) {
                    float y = xv[j] / m;
                    ss = fmaf(y, y, ss);
                }
            }
            ss += __shfl_xor_sync(0xffffffffu, ss, 1u);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2u);
            if (q == 0u) {
                bool tiny = m < 0x1p-100f;
                float nv = m > 0.0f ? (tiny ? -dh_neg_inf() : m * sqrtf(ss) * 1.0001f) : 0.0f;
                xn[r * groups + grp] = dh_bf16_ceil(nv);
            }
            float row_a1 = dh_warp_sum(a1);
            if (lane == 0u) atomicAdd(l1 + r, row_a1);
        }
        prim::block_sync();
    }
}

// Writes one screened output element and updates a floor.
template <bool SPLIT_AB>
TESSERA_FN void dh_emit_screen(
    u32* out, u32 rows, u32 n, u32 k, u32 r, u32 vi, float a, float b, bool cert, bool wide,
    u32 pairs, float s0, float s1, u32 use_tanh, float s2, float& bv, u32& bi) {
    u64 idx = u64(r) * n + vi;
    if (SPLIT_AB) {
        u64 a_off = u64(rows) * k;
        out[a_off + idx] = __float_as_uint(a);
        out[a_off + u64(rows) * n + idx] = __float_as_uint(wide ? -dh_neg_inf() : b);
    } else {
        float hi = a + b;
        bool bad_hi = wide || (cert && !isfinite(hi));
        float u = dh_post(hi, s0, s1, use_tanh, s2);
        if (cert && use_tanh != 0u) u += fmaf(fabsf(u), 1e-6f, 0x1p-126f);
        out[idx] = __float_as_uint(bad_hi ? -dh_neg_inf() : u);
    }
    if (pairs != 0u) {
        float fv = (SPLIT_AB || cert) ? a : dh_post(a, s0, s1, use_tanh, s2);
        dh_better(fv, vi, bv, bi);
    }
}

// Reduces block floors and copies inputs for split screens.
template <bool SPLIT_AB, u32 MAX_R>
TESSERA_FN void dh_screen_finish(
    const u8* x, u32 x_bf16, u32* out, u32 r_base, u32 r_cnt, u32 rows, u32 n, u32 k, u32 pairs,
    const float* floors, const u32* floor_at) {
    prim::block_sync();
    for (u32 r = threadIdx.x; r < r_cnt && pairs != 0u; r += DH_THREADS) {
        float f = dh_neg_inf();
        u32 fi = n;
        for (u32 j = r; j < DH_WARPS * MAX_R; j += MAX_R) {
            dh_better(floors[j], floor_at[j], f, fi);
        }
        u64 base = SPLIT_AB ? (u64(rows) * k + u64(2u) * rows * n) : u64(rows) * n;
        u64 at = base + (u64(r_base + r) * gridDim.x + blockIdx.x) * 2u;
        out[at] = __float_as_uint(f);
        out[at + 1u] = fi;
    }
    if (SPLIT_AB && blockIdx.x == 0u) {
        for (u32 r = 0u; r < r_cnt; r++) {
            u32 gr = r_base + r;
            for (u32 j = threadIdx.x * 8u; j < k; j += DH_THREADS * 8u) {
                float xv[8];
                dh_x8(x, x_bf16, u64(gr) * k + j, xv);
#pragma unroll
                for (u32 c = 0u; c < 8u; c++) {
                    out[u64(gr) * k + j + c] = __float_as_uint(xv[c]);
                }
            }
        }
    }
}

// Unpacks two biased int4 nibbles to packed bf16x2.
TESSERA_FN u32 dh_nib_bf16(u32 byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u32 p = ((byte & 0x0Fu) | ((byte & 0xF0u) << 12u)) | 0x43004300u;
    u32 out;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(p), "r"(0x43084308u));
    return out;
#else
    u32 lo = __float_as_uint(float(int(byte & 0x0Fu) - 8)) >> 16u;
    u32 hi = __float_as_uint(float(int((byte >> 4u) & 0x0Fu) - 8)) & 0xFFFF0000u;
    return lo | hi;
#endif
}

TESSERA_FN u64 dh_evict_pol() {
    u64 pol = 0ull;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

TESSERA_FN u32 dh_ld_u32(const u8* p, u64 pol) {
    u32 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(p), "l"(pol));
#else
    (void)pol;
    v = __ldg(reinterpret_cast<const u32*>(p));
#endif
    return v;
}

// Transposes 8 rows x 8 word-groups in warp registers.
TESSERA_FN void dh_transpose8(u32 (&c)[8], u32 g) {
    bool b0 = (g & 1u) != 0u;
#pragma unroll
    for (u32 i = 0u; i < 8u; i += 2u) {
        u32 s = b0 ? c[i] : c[i + 1u];
        u32 r = __shfl_xor_sync(0xffffffffu, s, 4u);
        if (b0) c[i] = r;
        else c[i + 1u] = r;
    }
    bool b1 = (g & 2u) != 0u;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        if ((i & 2u) == 0u) {
            u32 s = b1 ? c[i] : c[i + 2u];
            u32 r = __shfl_xor_sync(0xffffffffu, s, 8u);
            if (b1) c[i] = r;
            else c[i + 2u] = r;
        }
    }
    bool b2 = (g & 4u) != 0u;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        u32 s = b2 ? c[i] : c[i + 4u];
        u32 r = __shfl_xor_sync(0xffffffffu, s, 16u);
        if (b2) c[i] = r;
        else c[i + 4u] = r;
    }
}

// Computes per-group L2 norms from staged BF16 SMEM.
template <u32 BM, u32 X_PASS>
TESSERA_FN void dh_mma_stage_norms(
    const u32 (&sx)[BM][32], u32 r_cnt, u32 tid, u32 xr0, u32 xsw, u32 sub_n, u32 q_n,
    float (&my_a1)[X_PASS], float (&xn_s)[BM][2]) {
    if (BM == 16u && tid >= 128u) return;
#pragma unroll
    for (u32 p = 0u; p < X_PASS; p++) {
        u32 r = xr0 + p * 32u;
        uint4 q = *reinterpret_cast<const uint4*>(&sx[r][xsw]);
        u32 ws[4] = {q.x, q.y, q.z, q.w};
        float m = 0.0f, ss = 0.0f, a1 = 0.0f;
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            float v0 = __uint_as_float(ws[j] << 16u);
            float v1 = __uint_as_float(ws[j] & 0xffff0000u);
            float ax0 = fabsf(v0), ax1 = fabsf(v1);
            m = fmaxf(m, fmaxf(ax0, ax1));
            a1 += ax0 + ax1;
            ss = fmaf(v0, v0, fmaf(v1, v1, ss));
        }
        my_a1[p] += a1;
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1u));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2u));
        bool fast = (m >= 0x1p-50f && m <= 0x1p50f);
        bool scaled = (!fast && m >= 0x1p-100f && m <= 0x1p100f);
        if (scaled) {
            ss = 0.0f;
            float inv_m = 1.0f / m;
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                float y0 = __uint_as_float(ws[j] << 16u) * inv_m;
                float y1 = __uint_as_float(ws[j] & 0xffff0000u) * inv_m;
                ss = fmaf(y0, y0, fmaf(y1, y1, ss));
            }
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1u);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2u);
        if (q_n == 0u && r < r_cnt) {
            float nv = 0.0f;
            if (fast) nv = sqrtf(ss) * 1.0001f;
            else if (scaled) nv = m * sqrtf(ss) * 1.0001f;
            else if (m > 0.0f || !isfinite(m)) nv = -dh_neg_inf();
            xn_s[r][sub_n] = nv;
        }
    }
}

// Coalesced epilogue for block-tiled MMA screen (16x64 per pass).
template <bool SPLIT_AB, u32 MR, typename Ep>
TESSERA_FN void dh_mma_epilogue(
    const u8* x, u32 x_bf16, u32* out, u32 r_base, u32 r_cnt, u32 rows, u32 n, u32 k, u32 i_base,
    u32 last, bool cert, float wmax, float sub_term, u32 pairs, float s0, float s1, u32 use_tanh,
    float s2, const float (&acc)[MR][4], const float (&bnd)[MR][4], const float* l1, Ep& ep) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t4 = lane & 3u;
    bool aligned4 = ((n & 3u) == 0u) && (i_base + DH_MMA_BN <= n);
    u64 a_off = u64(rows) * k;
    u64 b_off = a_off + u64(rows) * n;
    u64 p_base = SPLIT_AB ? (b_off + u64(rows) * n) : u64(rows) * n;
#pragma unroll
    for (u32 mi = 0u; mi < MR; mi++) {
        u32 r_m0 = mi * 16u;
        if (r_m0 >= r_cnt) break;
        u32 m_rows = min(16u, r_cnt - r_m0);
#pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            u32 r16 = g + h * 8u;
            u32 r = r_m0 + r16;
            float fv = dh_neg_inf();
            u32 fi = n;
            if (r16 < m_rows) {
                bool wide = cert && !(l1[r] * wmax * 1.01f <= 0x1p126f);
#pragma unroll
                for (u32 c = 0u; c < 2u; c++) {
                    u32 col = warp * 8u + t4 * 2u + c;
                    u32 vi = i_base + col;
                    if (vi >= last) continue;
                    float a = acc[mi][h * 2u + c];
                    float b = bnd[mi][h * 2u + c] + sub_term;
                    if constexpr (SPLIT_AB) {
                        ep.buf[0][r16][col] = __float_as_uint(a);
                        ep.buf[1][r16][col] = __float_as_uint(wide ? -dh_neg_inf() : b);
                    } else {
                        float hi = a + b;
                        bool bad_hi = wide || (cert && !isfinite(hi));
                        float u = dh_post(hi, s0, s1, use_tanh, s2);
                        if (cert && use_tanh != 0u) u += fmaf(fabsf(u), 1e-6f, 0x1p-126f);
                        ep.buf[0][r16][col] = __float_as_uint(bad_hi ? -dh_neg_inf() : u);
                    }
                    if (pairs != 0u) {
                        float fval = (SPLIT_AB || cert) ? a : dh_post(a, s0, s1, use_tanh, s2);
                        dh_better(fval, vi, fv, fi);
                    }
                }
            }
            if (pairs != 0u) {
                for (u32 d = 2u; d > 0u; d >>= 1u) {
                    float ov = __shfl_xor_sync(0xffffffffu, fv, d);
                    u32 oi = __shfl_xor_sync(0xffffffffu, fi, d);
                    dh_better(ov, oi, fv, fi);
                }
                if (t4 == 0u && r16 < m_rows) {
                    ep.floors[warp * 16u + r16] = fv;
                    ep.floor_at[warp * 16u + r16] = fi;
                }
            }
        }
        prim::block_sync();
        if (aligned4) {
            u32 r16 = tid >> 4u, c4 = (tid & 15u) << 2u;
            if (r16 < m_rows) {
                u64 off = u64(r_base + r_m0 + r16) * n + i_base + c4;
                if constexpr (SPLIT_AB) {
                    *reinterpret_cast<uint4*>(out + a_off + off) =
                        *reinterpret_cast<const uint4*>(&ep.buf[0][r16][c4]);
                    *reinterpret_cast<uint4*>(out + b_off + off) =
                        *reinterpret_cast<const uint4*>(&ep.buf[1][r16][c4]);
                } else {
                    *reinterpret_cast<uint4*>(out + off) =
                        *reinterpret_cast<const uint4*>(&ep.buf[0][r16][c4]);
                }
            }
        } else {
            u32 col = tid & 63u;
            if (i_base + col < n) {
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) {
                    u32 r16 = (tid >> 6u) + j * 4u;
                    if (r16 < m_rows) {
                        u64 off = u64(r_base + r_m0 + r16) * n + i_base + col;
                        if constexpr (SPLIT_AB) {
                            out[a_off + off] = ep.buf[0][r16][col];
                            out[b_off + off] = ep.buf[1][r16][col];
                        } else {
                            out[off] = ep.buf[0][r16][col];
                        }
                    }
                }
            }
        }
        if (pairs != 0u && tid < m_rows) {
            float f = dh_neg_inf();
            u32 fi = n;
#pragma unroll
            for (u32 w = 0u; w < 8u; w++) {
                dh_better(ep.floors[w * 16u + tid], ep.floor_at[w * 16u + tid], f, fi);
            }
            u64 at = p_base + (u64(r_base + r_m0 + tid) * gridDim.x + blockIdx.x) * 2u;
            out[at] = __float_as_uint(f);
            out[at + 1u] = fi;
        }
        if (mi + 1u < MR) prim::block_sync();
    }
    if (SPLIT_AB && blockIdx.x == 0u) {
        for (u32 r = 0u; r < r_cnt; r++) {
            u32 gr = r_base + r;
            for (u32 j = tid * 8u; j < k; j += DH_THREADS * 8u) {
                float xv[8];
                dh_x8(x, x_bf16, u64(gr) * k + j, xv);
#pragma unroll
                for (u32 c = 0u; c < 8u; c++) {
                    out[u64(gr) * k + j + c] = __float_as_uint(xv[c]);
                }
            }
        }
    }
}

}  // namespace

// INT4 logits and bounds, plus best-INT4 pairs if `pairs`.
template <bool SPLIT_AB>
TESSERA_FN void dh_screen_body(
    const u8* x, const u8* w, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16, float step, float slack,
    u32 pairs, float s0, float s1, u32 use_tanh, float s2) {
    u32 r_base = blockIdx.y * DH_MASK;
    if (r_base >= rows) return;
    u32 r_cnt = min(DH_MASK, rows - r_base);
    extern __shared__ u16 xn[];
    __shared__ float floors[DH_MASK * DH_WARPS];
    __shared__ u32 floor_at[DH_MASK * DH_WARPS];
    __shared__ float l1[DH_MASK];
    u32 groups = k >> 5u;
    // INT4 logits alone certify nothing: no norms, no floors.
    bool cert = step > 0.0f;
    dh_screen_norms<DH_MASK>(
        x, x_bf16, r_base, r_cnt, n, k, groups, cert, xn, l1, floors, floor_at);
    // Per 256 elements: 128 code bytes, 8 scales, 8 errors.
    const u8* recs = w + DH_HEAD;
    // Exact dots may overflow past this envelope: rescore every row.
    float wmax = reinterpret_cast<const float*>(w)[2];
    u32 chunks = k >> 8u;
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 last = min((blockIdx.x + 1u) * u32(DH_TILE), n);
    // Each warp takes DH_VROWS weight rows over one input load.
    for (u32 i0 = blockIdx.x * u32(DH_TILE) + warp * DH_VROWS; i0 < last; i0 += DH_WARPS * DH_VROWS) {
        for (u32 r0 = 0u; r0 < r_cnt; r0 += DH_ROWS) {
            float acc[DH_VROWS][DH_ROWS] = {}, bnd[DH_VROWS][DH_ROWS] = {};
            for (u32 c0 = lane * 8u; c0 < k; c0 += 256u * DH_UNROLL) {
                u32 word[DH_VROWS][DH_UNROLL], half[DH_VROWS][DH_UNROLL], err[DH_VROWS][DH_UNROLL];
#pragma unroll
                for (u32 v = 0u; v < DH_VROWS; v++) {
#pragma unroll
                    for (u32 c = 0u; c < DH_UNROLL; c++) {
                        u32 ch = (c0 >> 8u) + c;
                        if (ch >= chunks) break;
                        const u8* rec = recs + (u64(min(i0 + v, last - 1u)) * chunks + ch) * 152u;
                        word[v][c] = __ldg(reinterpret_cast<const u32*>(rec + lane * 4u));
                        half[v][c] = __ldg(reinterpret_cast<const u16*>(rec + 128u) + (lane >> 2u));
                        err[v][c] = (lane & 3u) == 0u ? __ldg(rec + 144u + (lane >> 2u)) : 0u;
                    }
                }
#pragma unroll
                for (u32 c = 0u; c < DH_UNROLL; c++) {
                    u32 e = c0 + c * 256u;
                    if (e >= k) break;
#pragma unroll
                    for (u32 r = 0u; r < DH_ROWS; r++) {
                        if (r0 + r >= r_cnt) break;
                        float xv[8];
                        dh_x8(x, x_bf16, u64(r_base + r0 + r) * k + e, xv);
                        bool own = cert && (lane & 3u) == 0u;
                        float norm = own ? dh_bf16_load(xn[(r0 + r) * groups + (e >> 5u)]) : 0.0f;
#pragma unroll
                        for (u32 v = 0u; v < DH_VROWS; v++) {
                            float s = mma::f16_to_f32(half[v][c]), d = 0.0f;
                            float unit = fmaxf(fabsf(s), DH_MIN_SCALE) * fmaf(float(err[v][c]), step, slack);
#pragma unroll
                            for (u32 j = 0u; j < 8u; j++) {
                                d = fmaf(float(int((word[v][c] >> (4u * j)) & 15u) - 8), xv[j], d);
                            }
                            acc[v][r] = fmaf(s, d, acc[v][r]);
                            bnd[v][r] = fmaf(unit, norm, bnd[v][r]);
                        }
                    }
                }
            }
#pragma unroll
            for (u32 v = 0u; v < DH_VROWS; v++) {
#pragma unroll
                for (u32 r = 0u; r < DH_ROWS; r++) {
                    if (r0 + r >= r_cnt || i0 + v >= last) break;
                    // The absolute term covers subnormal rounding in both dots.
                    float b = dh_warp_sum(bnd[v][r]) + (cert ? ldexpf(k, -140) : 0.0f);
                    float a = dh_warp_sum(acc[v][r]);
                    if (lane != 0u) continue;
                    bool wide = cert && !(l1[r0 + r] * wmax * 1.01f <= 0x1p126f);
                    u32 at = warp * DH_MASK + r0 + r;
                    dh_emit_screen<SPLIT_AB>(
                        out, rows, n, k, r_base + r0 + r, i0 + v, a, b, cert, wide, pairs, s0, s1,
                        use_tanh, s2, floors[at], floor_at[at]);
                }
            }
        }
    }
    dh_screen_finish<SPLIT_AB, DH_MASK>(
        x, x_bf16, out, r_base, r_cnt, rows, n, k, pairs, floors, floor_at);
}

// Block-tiled BF16 m16n8k16 INT4 screen: warp-resident weights, SMEM inputs.
template <bool SPLIT_AB, u32 MR>
TESSERA_FN void dh_mma_body(
    const u8* x, const u8* w, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16, float step, float slack,
    u32 pairs, float s0, float s1, u32 use_tanh, float s2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && DH_WARPS == 8
    constexpr u32 BM = MR * 16u;
    constexpr u32 BN = DH_MMA_BN;
    constexpr u32 X_PASS = (BM > 32u) ? (BM >> 5u) : 1u;
    u32 r_base = blockIdx.y * BM;
    if (r_base >= rows) return;
    u32 r_cnt = min(BM, rows - r_base);
    // Stage inputs share SMEM with the coalesced epilogue tile.
    __shared__ union alignas(16) {
        struct {
            u32 sx[2][BM][32];
        } st;
        struct {
            u32 buf[SPLIT_AB ? 2 : 1][16][68];
            float floors[8 * 16];
            u32 floor_at[8 * 16];
        } ep;
    } sm;
    __shared__ float xn_s[2][BM][2];
    __shared__ float l1[BM];
    bool cert = step > 0.0f;
    const u8* recs = w + DH_HEAD;
    u32 chunks = k >> 8u;
    u32 total_s = chunks * 4u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t4 = lane & 3u, sh = t4 << 3u;
    u32 mr_m = lane >> 3u, mo = lane & 7u;
    u32 lar = lane & 15u, lah = lane >> 4u;
    u32 i_base = blockIdx.x * BN;
    u32 last = min(i_base + BN, n);
    u32 xr0 = tid >> 3u, xc = tid & 7u;
    u32 xsw = matmul::swiz<32u>(xr0, xc);
    u32 sub_n = xc >> 2u, q_n = xc & 3u;
    auto cp_x = [&](u32 buf, u32 s_abs) {
        if (BM == 16u && tid >= 128u) return;
#pragma unroll
        for (u32 p = 0u; p < X_PASS; p++) {
            u32 r = xr0 + p * 32u;
            const u16* xsrc = reinterpret_cast<const u16*>(x) + u64(r_base + r) * k
                              + u64(s_abs) * 64u + (xc << 3u);
            matmul::cp16(&sm.st.sx[buf][r][xsw], xsrc, r < r_cnt);
        }
    };
    u32 i0 = i_base + warp * 8u;
    u32 vr_lim = last > i0 ? (last - 1u - i0) : 0u;
    u32 wstride = chunks * 152u;
    const u8* w0_ptr = recs + u64(min(i0, last - 1u)) * wstride;
    u64 pol = dh_evict_pol();
    float acc[MR][4] = {}, bnd[MR][4] = {};
    float my_a1[X_PASS] = {};
    cp_x(0u, 0u);
    matmul::cp_commit();
    u32 c[8];
#pragma unroll
    for (u32 vr = 0u; vr < 8u; vr++) {
        c[vr] = dh_ld_u32(w0_ptr + u64(min(vr, vr_lim)) * wstride + lane * 4u, pol);
    }
    u32 m0 = (mo < 6u) ? dh_ld_u32(
        w0_ptr + u64(min(mr_m * 2u, vr_lim)) * wstride + 128u + mo * 4u, pol)
                       : 0u;
    u32 m1 = (mo < 6u) ? dh_ld_u32(
        w0_ptr + u64(min(mr_m * 2u + 1u, vr_lim)) * wstride + 128u + mo * 4u, pol)
                       : 0u;
    matmul::cp_wait0();
    if (cert) {
        dh_mma_stage_norms<BM, X_PASS>(
            sm.st.sx[0], r_cnt, tid, xr0, xsw, sub_n, q_n, my_a1, xn_s[0]);
    }
    prim::block_sync();
#pragma unroll 1
    for (u32 ch = 0u; ch < chunks; ch++) {
        dh_transpose8(c, g);
        bool has_next = (ch + 1u < chunks);
        const u8* wn_ptr = w0_ptr + 152u;
#pragma unroll
        for (u32 s = 0u; s < 4u; s++) {
            u32 s_abs = ch * 4u + s;
            u32 st = s & 1u, nxt = st ^ 1u;
            if (s_abs + 1u < total_s) {
                cp_x(nxt, s_abs + 1u);
                matmul::cp_commit();
            }
            u32 sw0 = __shfl_sync(0xffffffffu, m0, (t4 << 3u) | s);
            u32 sw1 = __shfl_sync(0xffffffffu, m1, (t4 << 3u) | s);
            u32 ew0 = cert ? __shfl_sync(0xffffffffu, m0, (t4 << 3u) | (4u + (s >> 1u))) : 0u;
            u32 ew1 = cert ? __shfl_sync(0xffffffffu, m1, (t4 << 3u) | (4u + (s >> 1u))) : 0u;
            if (s == 3u && has_next && mo < 6u) {
                m0 = dh_ld_u32(
                    wn_ptr + u64(min(mr_m * 2u, vr_lim)) * wstride + 128u + mo * 4u, pol);
                m1 = dh_ld_u32(
                    wn_ptr + u64(min(mr_m * 2u + 1u, vr_lim)) * wstride + 128u + mo * 4u, pol);
            }
#pragma unroll
            for (u32 sub = 0u; sub < 2u; sub++) {
                u32 sg = s * 2u + sub;
                u32 base_l = g << 2u;
                u32 blo[2] = {
                    dh_nib_bf16((__shfl_sync(0xffffffffu, c[sg], base_l) >> sh) & 0xFFu),
                    dh_nib_bf16((__shfl_sync(0xffffffffu, c[sg], base_l | 1u) >> sh) & 0xFFu),
                };
                u32 bhi[2] = {
                    dh_nib_bf16((__shfl_sync(0xffffffffu, c[sg], base_l | 2u) >> sh) & 0xFFu),
                    dh_nib_bf16((__shfl_sync(0xffffffffu, c[sg], base_l | 3u) >> sh) & 0xFFu),
                };
                if (has_next) {
                    c[sg] = dh_ld_u32(
                        wn_ptr + u64(min(sg, vr_lim)) * wstride + lane * 4u, pol);
                }
                u32 s_sh = sub * 16u;
                float sc0 = mma::f16_to_f32((sw0 >> s_sh) & 0xFFFFu);
                float sc1 = mma::f16_to_f32((sw1 >> s_sh) & 0xFFFFu);
                float u0 = 0.0f, u1 = 0.0f;
                if (cert) {
                    u32 e_sh = ((s & 1u) * 2u + sub) * 8u;
                    u0 = fmaxf(fabsf(sc0), DH_MIN_SCALE) *
                         fmaf(float((ew0 >> e_sh) & 0xFFu), step, slack);
                    u1 = fmaxf(fabsf(sc1), DH_MIN_SCALE) *
                         fmaf(float((ew1 >> e_sh) & 0xFFu), step, slack);
                }
                u32 cb = sub << 2u;
#pragma unroll
                for (u32 mi = 0u; mi < MR; mi++) {
                    u32 r_m0 = mi * 16u;
                    if (r_m0 >= r_cnt) break;
                    u32 xr_ld = r_m0 + lar;
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    {
                        u32 a[4];
                        mma::ldmatrix_x4(
                            a, &sm.st.sx[st][xr_ld][matmul::swiz<32u>(xr_ld, cb | lah)]);
                        mma::mma_bf16_m16n8k16(d, a, blo);
                    }
                    {
                        u32 a[4];
                        mma::ldmatrix_x4(
                            a, &sm.st.sx[st][xr_ld][matmul::swiz<32u>(xr_ld, cb | 2u | lah)]);
                        mma::mma_bf16_m16n8k16(d, a, bhi);
                    }
                    acc[mi][0] = fmaf(sc0, d[0], acc[mi][0]);
                    acc[mi][1] = fmaf(sc1, d[1], acc[mi][1]);
                    acc[mi][2] = fmaf(sc0, d[2], acc[mi][2]);
                    acc[mi][3] = fmaf(sc1, d[3], acc[mi][3]);
                    if (cert) {
                        u32 ra = r_m0 + g, rb = ra + 8u;
                        float n0 = ra < r_cnt ? xn_s[st][ra][sub] : 0.0f;
                        float n1 = rb < r_cnt ? xn_s[st][rb][sub] : 0.0f;
                        bnd[mi][0] = fmaf(u0, n0, bnd[mi][0]);
                        bnd[mi][1] = fmaf(u1, n0, bnd[mi][1]);
                        bnd[mi][2] = fmaf(u0, n1, bnd[mi][2]);
                        bnd[mi][3] = fmaf(u1, n1, bnd[mi][3]);
                    }
                }
            }
            if (s_abs + 1u < total_s) {
                matmul::cp_wait0();
                if (cert) {
                    dh_mma_stage_norms<BM, X_PASS>(
                        sm.st.sx[nxt], r_cnt, tid, xr0, xsw, sub_n, q_n, my_a1, xn_s[nxt]);
                }
                prim::block_sync();
            }
        }
        w0_ptr = wn_ptr;
    }
    if (cert && !(BM == 16u && tid >= 128u)) {
#pragma unroll
        for (u32 p = 0u; p < X_PASS; p++) {
            float a = my_a1[p];
            for (u32 d = 4u; d > 0u; d >>= 1u) a += __shfl_xor_sync(0xffffffffu, a, d);
            if (xc == 0u) l1[xr0 + p * 32u] = a;
        }
    }
    prim::block_sync();
    float wmax = reinterpret_cast<const float*>(w)[2];
    float sub_term = cert ? ldexpf(k, -140) : 0.0f;
    dh_mma_epilogue<SPLIT_AB, MR>(
        x, x_bf16, out, r_base, r_cnt, rows, n, k, i_base, last, cert, wmax, sub_term, pairs, s0,
        s1, use_tanh, s2, acc, bnd, l1, sm.ep);
#else
    dh_screen_body<SPLIT_AB>(x, w, out, rows, n, k, x_bf16, step, slack, pairs, s0, s1, use_tanh, s2);
#endif
}

// Defines paired plain and split-bound screen entry points.
#define DH_SCREEN_PAIR(NAME, AB_NAME, BODY, ...)                                                   \
    extern "C" __global__ __launch_bounds__(__VA_ARGS__) void NAME(                                \
        const u8* x, const u8* w, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16, float step,        \
        float slack, u32 pairs, float s0, float s1, u32 use_tanh, float s2) {                      \
        BODY(false, x, w, out, rows, n, k, x_bf16, step, slack, pairs, s0, s1, use_tanh, s2);      \
    }                                                                                              \
    extern "C" __global__ __launch_bounds__(__VA_ARGS__) void AB_NAME(                             \
        const u8* x, const u8* w, const u16* /*bf16*/, u32* out, u32 rows, u32 n, u32 k,           \
        u32 x_bf16, float step, float slack, u32 pairs) {                                          \
        BODY(true, x, w, out, rows, n, k, x_bf16, step, slack, pairs, 1.0f, 1.0f, 0u, 1.0f);       \
    }

#define DH_CALL_SCALAR(S, ...) dh_screen_body<S>(__VA_ARGS__)
#define DH_CALL_MMA1(S, ...) dh_mma_body<S, 1u>(__VA_ARGS__)
#define DH_CALL_MMA2(S, ...) dh_mma_body<S, 2u>(__VA_ARGS__)
#define DH_CALL_MMA4(S, ...) dh_mma_body<S, 4u>(__VA_ARGS__)
#define DH_CALL_MMA8(S, ...) dh_mma_body<S, 8u>(__VA_ARGS__)

DH_SCREEN_PAIR(dh_screen, dh_screen_ab, DH_CALL_SCALAR, DH_THREADS)
DH_SCREEN_PAIR(dh_screen_mma, dh_screen_ab_mma, DH_CALL_MMA1, DH_THREADS, DH_MMA_BLK(3))
DH_SCREEN_PAIR(dh_screen_mma2, dh_screen_ab_mma2, DH_CALL_MMA2, DH_THREADS, DH_MMA_BLK(3))
DH_SCREEN_PAIR(dh_screen_mma4, dh_screen_ab_mma4, DH_CALL_MMA4, DH_THREADS, DH_MMA_BLK(2))
DH_SCREEN_PAIR(dh_screen_mma8, dh_screen_ab_mma8, DH_CALL_MMA8, DH_THREADS, DH_MMA_BLK(1))

// Rescore: exact BF16 logits of candidates, best pair per tile.
extern "C" __global__ __launch_bounds__(DH_THREADS) void dh_rescore(
    const u8* x, const u16* w, const u32* screen, const u32* floors, u32* pairs, u32 rows, u32 n,
    u32 k, u32 x_bf16, float s0, float s1, u32 use_tanh, float s2, u32 floor_ranks) {
    u32 r_base = blockIdx.y * DH_MASK;
    if (r_base >= rows) return;
    u32 r_cnt = min(DH_MASK, rows - r_base);
    __shared__ float sv[DH_MASK * DH_WARPS];
    __shared__ u32 si[DH_MASK * DH_WARPS];
    __shared__ float row_f[DH_MASK];
    if (threadIdx.x < r_cnt) row_f[threadIdx.x] = dh_row_floor(floors, r_base + threadIdx.x, floor_ranks);
    prim::block_sync();
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 last = min((blockIdx.x + 1u) * u32(DH_TILE), n);
    float* bv = sv + warp * DH_MASK;
    u32* bi = si + warp * DH_MASK;
    for (u32 r = lane; r < DH_MASK; r += 32u) bv[r] = dh_neg_inf(), bi[r] = n;
    __syncwarp();
    u64 xr = u64(k) * (x_bf16 != 0u ? 2u : 4u);
    for (u32 g = blockIdx.x * u32(DH_TILE) + warp * 32u; g < last; g += DH_WARPS * 32u) {
        u32 want = 0u;
        for (u32 r = 0u; r < r_cnt; r++) {
            // A non-finite bound or floor certifies nothing: rescore.
            float u = g + lane < last ? __uint_as_float(screen[u64(r_base + r) * n + g + lane]) : 0.0f;
            float f = row_f[r];
            want |= u32(g + lane < last && (!(u < f) || !isfinite(u) || !isfinite(f))) << r;
        }
        for (u32 any = __ballot_sync(0xffffffffu, want != 0u); any != 0u; any &= any - 1u) {
            u32 j = __ffs(any) - 1u;
            u32 rmask = __shfl_sync(0xffffffffu, want, j);
            for (u32 r0 = 0u; r0 < r_cnt; r0 += DH_ROWS) {
                u32 sub = (rmask >> r0) & (DH_ROWS >= 32u ? ~0u : (1u << DH_ROWS) - 1u);
                if (sub == 0u) continue;
                float acc[DH_ROWS];
                dh_exact(
                    w, x + u64(r_base + r0) * xr, x_bf16, min(r_cnt - r0, u32(DH_ROWS)), sub, k,
                    g + j, acc);
                for (u32 r = 0u; r < DH_ROWS && r0 + r < r_cnt && lane == 0u; r++) {
                    if ((sub >> r) & 1u) {
                        dh_better(dh_post(acc[r], s0, s1, use_tanh, s2), g + j, bv[r0 + r], bi[r0 + r]);
                    }
                }
            }
        }
    }
    prim::block_sync();
    for (u32 r = threadIdx.x; r < r_cnt; r += DH_THREADS) {
        float v = dh_neg_inf();
        u32 b = n;
        for (u32 j = r; j < DH_WARPS * DH_MASK; j += DH_MASK) dh_better(sv[j], si[j], v, b);
        u64 at = (u64(r_base + r) * gridDim.x + blockIdx.x) * 2u;
        pairs[at] = __float_as_uint(v);
        pairs[at + 1u] = b;
    }
}

// Seed: exact BF16 floor from the best INT4 row.
extern "C" __global__ __launch_bounds__(DH_FIN_THREADS) void dh_seed(
    const u8* x, const u16* w, const u32* pairs, u32* out, u32 rows, u32 n, u32 k, u32 x_bf16,
    u32 tiles, u32 skip_logits, float s0, float s1, u32 use_tanh, float s2) {
    __shared__ float sv[DH_FIN_WARPS];
    __shared__ u32 si[DH_FIN_WARPS];
    u32 r = blockIdx.x;
    float bv = dh_neg_inf();
    u32 bi = n;
    const u32* p = pairs + u64(skip_logits) * u64(rows) * n + u64(r) * tiles * 2u;
    for (u32 t = threadIdx.x; t < tiles; t += DH_FIN_THREADS) {
        dh_better(__uint_as_float(p[2u * t]), p[2u * t + 1u], bv, bi);
    }
    dh_block_best<DH_FIN_WARPS>(bv, bi, sv, si);
    float floor = dh_neg_inf();
    if (bi < n && (threadIdx.x >> 5u) == 0u) {
        u64 xr = u64(k) * (x_bf16 != 0u ? 2u : 4u);
        floor = dh_post(dh_exact_one(w, x + u64(r) * xr, x_bf16, k, bi), s0, s1, use_tanh, s2);
    }
    if (threadIdx.x == 0u) out[r] = __float_as_uint(floor);
}

// Fold: row best as value, global id, or pair.
extern "C" __global__ __launch_bounds__(DH_FIN_THREADS) void dh_fold(
    const u32* pairs, u32* out, u32 rows, u32 n, u32 tiles, u32 skip_logits, u32 values, u32 first,
    u32 whole) {
    __shared__ float sv[DH_FIN_WARPS];
    __shared__ u32 si[DH_FIN_WARPS];
    u32 r = blockIdx.x;
    float bv = dh_neg_inf();
    u32 bi = n;
    const u32* p = pairs + u64(skip_logits) * u64(rows) * n + u64(r) * tiles * 2u;
    for (u32 t = threadIdx.x; t < tiles; t += DH_FIN_THREADS) {
        dh_better(__uint_as_float(p[2u * t]), p[2u * t + 1u], bv, bi);
    }
    dh_block_best<DH_FIN_WARPS>(bv, bi, sv, si);
    if (threadIdx.x == 0u) {
        u32 id = bi < n ? first + bi : whole;
        if (values == 2u) {
            out[2u * r] = __float_as_uint(bv);
            out[2u * r + 1u] = id;
        } else {
            out[r] = values != 0u ? __float_as_uint(bv) : id;
        }
    }
}

#endif
