// Zero-spill BF16/F32 CUDA vector-decay gated delta kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

constexpr u32 FAST_DELTA_WY_THREADS = 128u;
#if !defined(FAST_DELTA_WY_BLK)
#define FAST_DELTA_WY_BLK 2
#endif
#if !defined(FAST_DELTA_REC_BLK)
#define FAST_DELTA_REC_BLK FAST_DELTA_WY_BLK
#endif
#if !defined(FAST_DELTA_DEC_WARPS)
#define FAST_DELTA_DEC_WARPS 2
#endif
#if !defined(FAST_DELTA_DEC_VEC)
#define FAST_DELTA_DEC_VEC 1
#endif
#if !defined(FAST_DELTA_DEC_BLK)
#if FAST_DELTA_DEC_VEC == 1 && FAST_DELTA_DEC_WARPS == 2
#define FAST_DELTA_DEC_BLK 6
#else
#define FAST_DELTA_DEC_BLK (8 / FAST_DELTA_DEC_WARPS)
#endif
#endif
constexpr u32 FAST_DELTA_DEC_THREADS = u32(FAST_DELTA_DEC_WARPS) * 32u;

namespace {

// Scratch words per (chunk, head) for B=32, K=128, V=128.
constexpr u64 CHUNK_WORDS = 8836ull, OFF_W = 0ull, OFF_QG = 2048ull, OFF_KUPD = 4096ull;
constexpr u64 OFF_U = 6144ull, OFF_P = 8192ull, OFF_GLAST = 8704ull, OFF_META = 8832ull;

TESSERA_FN float delta_bf162f(u16 bits) { return __uint_as_float(u32(bits) << 16u); }
TESSERA_FN bool delta_aligned(const void* p, u64 mask) { return (reinterpret_cast<u64>(p) & mask) == 0ull; }
TESSERA_FN u16 delta_f2bf16(float v) {
    u32 bits;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(bits) : "f"(v));
    return u16(bits & 0xFFFFu);
}
TESSERA_FN float delta_load_f(const void* p, u64 idx, u32 is_bf16) {
    return is_bf16 ? delta_bf162f(static_cast<const u16*>(p)[idx]) : static_cast<const float*>(p)[idx];
}
TESSERA_FN void delta_store_f(void* p, u64 idx, float v, u32 is_bf16) {
    if (is_bf16) static_cast<u16*>(p)[idx] = delta_f2bf16(v); else static_cast<float*>(p)[idx] = v;
}
TESSERA_FN float2 delta_load_f2(const void* p, u64 idx, u32 is_bf16) {
    if (!is_bf16) return *reinterpret_cast<const float2*>(static_cast<const float*>(p) + idx);
    u32 raw = *reinterpret_cast<const u32*>(static_cast<const u16*>(p) + idx);
    return make_float2(__uint_as_float(raw << 16u), __uint_as_float(raw & 0xFFFF0000u));
}
TESSERA_FN void delta_store_f2(void* p, u64 idx, float a, float b, u32 is_bf16) {
    if (!is_bf16) { *reinterpret_cast<float2*>(static_cast<float*>(p) + idx) = make_float2(a, b); return; }
    u32 bits;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bits) : "f"(a), "f"(b));
    *reinterpret_cast<u32*>(static_cast<u16*>(p) + idx) = bits;
}
TESSERA_FN float delta_sum4(float v, u32 lane0) {
    return (__shfl_sync(0xFFFFFFFFu, v, lane0) + __shfl_sync(0xFFFFFFFFu, v, lane0 + 8u)) +
        __shfl_sync(0xFFFFFFFFu, v, lane0 + 16u) + __shfl_sync(0xFFFFFFFFu, v, lane0 + 24u);
}
template <u32 VEC> TESSERA_FN void delta_zero_col(float col[32][VEC]) {
    #pragma unroll
    for (u32 i = 0u; i < 32u; i++)
        #pragma unroll
        for (u32 c = 0u; c < VEC; c++) col[i][c] = 0.0f;
}
TESSERA_FN void delta_load_buf(const float* src, u16 s_buf[32][128], u32 tid) {
    const u32* in = reinterpret_cast<const u32*>(src);
    u32* out = reinterpret_cast<u32*>(s_buf);
    #pragma unroll
    for (u32 i = 0u; i < 16u; i++) out[tid + i * 128u] = __ldg(in + tid + i * 128u);
}
TESSERA_FN void delta_warp_red(float d0, float d1, float s_red[4][16][36], u32 warp, u32 rg, u32 vc) {
    for (u32 off = 4u; off < 32u; off <<= 1u) {
        d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, off); d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, off);
    }
    if (rg == 0u) { s_red[warp][0][vc] += d0; s_red[warp][0][vc + 1u] += d1; }
}
TESSERA_FN void delta_emit_row(
    void* out, float s_last_out[32], u32 r0, u32 t, u32 c_len, u32 heads, u32 h, u32 width,
    u32 v_off, u32 lv, float a0, float a1, float scale, u32 o_bf16) {
    if (t >= c_len) return;
    u64 ob = (u64(r0 + t) * u64(heads) + h) * u64(width);
    float y0 = a0 * scale, y1 = a1 * scale;
    if (v_off + lv < width) delta_store_f(out, ob + v_off + lv, y0, o_bf16);
    if (v_off + lv + 1u < width) delta_store_f(out, ob + v_off + lv + 1u, y1, o_bf16);
    if (t + 1u == c_len) { s_last_out[lv] = y0; s_last_out[lv + 1u] = y1; }
}

TESSERA_FN void delta_init_sreg(
    float s_reg[2][4][4], u32& loaded, u32 pos, u32 prev, const float* state,
    u64 state_base, u32 k_base, u32 rg, u32 v_off, u32 col, u32 key_width, u32 width) {
    bool zero = (loaded == 0u) ? (pos == 0u) : (pos == 0u && prev != 0u);
    bool load = (loaded == 0u) && (pos != 0u);
    loaded = 1u;
    if (zero) {
        #pragma unroll
        for (u32 mr = 0u; mr < 2u; mr++)
            #pragma unroll
            for (u32 nc = 0u; nc < 4u; nc++)
                s_reg[mr][nc][0] = s_reg[mr][nc][1] = s_reg[mr][nc][2] = s_reg[mr][nc][3] = 0.0f;
    } else if (load) {
        #pragma unroll
        for (u32 mr = 0u; mr < 2u; mr++) {
            u32 kr0 = k_base + mr * 16u + rg, kr8 = kr0 + 8u;
            u64 r0 = state_base + u64(kr0) * u64(width), r8 = state_base + u64(kr8) * u64(width);
            #pragma unroll
            for (u32 nc = 0u; nc < 4u; nc++) {
                u32 vc0 = v_off + nc * 8u + col, vc1 = vc0 + 1u;
                s_reg[mr][nc][0] = (kr0 < key_width && vc0 < width) ? state[r0 + vc0] : 0.0f;
                s_reg[mr][nc][1] = (kr0 < key_width && vc1 < width) ? state[r0 + vc1] : 0.0f;
                s_reg[mr][nc][2] = (kr8 < key_width && vc0 < width) ? state[r8 + vc0] : 0.0f;
                s_reg[mr][nc][3] = (kr8 < key_width && vc1 < width) ? state[r8 + vc1] : 0.0f;
            }
        }
    }
}

template <u32 VEC, bool FULL_K>
TESSERA_FN void delta_row_step(
    float col[32][VEC], const float* sg, const float* sk, const float* sq,
    const float v_val[VEC], float rate_val, float scale, u32 k_len, u32 v_sub, float last_out[VEC]) {
    float seen_q[VEC], delta[VEC], out_q[VEC];
    #pragma unroll
    for (u32 c = 0u; c < VEC; c++) { seen_q[c] = 0.0f; out_q[c] = 0.0f; }
    #pragma unroll
    for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
        float gv = sg[i], kv = sk[i];
        #pragma unroll
        for (u32 c = 0u; c < VEC; c++) {
            float cv = col[i][c] * gv;
            col[i][c] = cv;
            seen_q[c] = fmaf(cv, kv, seen_q[c]);
        }
    }
    #pragma unroll
    for (u32 c = 0u; c < VEC; c++) delta[c] = (v_val[c] - delta_sum4(seen_q[c], v_sub)) * rate_val;
    #pragma unroll
    for (u32 i = 0u; i < 32u; i++) if (FULL_K || i < k_len) {
        float kv = sk[i], qv = sq[i];
        #pragma unroll
        for (u32 c = 0u; c < VEC; c++) {
            float cv = fmaf(kv, delta[c], col[i][c]); col[i][c] = cv; out_q[c] = fmaf(cv, qv, out_q[c]);
        }
    }
    #pragma unroll
    for (u32 c = 0u; c < VEC; c++) last_out[c] = delta_sum4(out_q[c], v_sub) * scale;
}
TESSERA_FN u32 delta_u32(const u16* p) { return *reinterpret_cast<const u32*>(p); }
TESSERA_FN void delta_tri_mul(const float s_T[32][32], const float s_g[32][128], u16* dst, u32 c_len, u32 lim, u32 tid) {
    for (u32 i = 0u; i < 32u; i++) {
        float acc = 0.0f;
        if (i < c_len && tid < lim) for (u32 m = 0u; m <= i; m++) acc = fmaf(s_T[i][m], s_g[m][tid], acc);
        dst[i * 128u + tid] = (i < c_len && tid < lim) ? delta_f2bf16(acc) : u16(0u);
    }
}
TESSERA_FN void delta_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
TESSERA_FN void delta_tile_32x32(
    const u16 s_buf[32][128], const u16 s_sb[4][32][36], float s_red[4][16][36],
    float s_qs[32][32], u16 s_ut_t[32][36], u32 tid, u32 warp, u32 rg, u32 col, u32 k_base, u32 c_len, bool is_ws) {
    #pragma unroll
    for (u32 half = 0u; half < 2u; half++) {
        u32 t_base = half * 16u;
        float acc[4][4];
        #pragma unroll
        for (u32 nc = 0u; nc < 4u; nc++) acc[nc][0] = acc[nc][1] = acc[nc][2] = acc[nc][3] = 0.0f;
        #pragma unroll
        for (u32 ks = 0u; ks < 2u; ks++) {
            u32 dk = ks * 16u, k0 = k_base + dk + col, t0 = t_base + rg;
            u32 a[4] = {delta_u32(&s_buf[t0][k0]), delta_u32(&s_buf[t0 + 8u][k0]), delta_u32(&s_buf[t0][k0 + 8u]), delta_u32(&s_buf[t0 + 8u][k0 + 8u])};
            #pragma unroll
            for (u32 nc = 0u; nc < 4u; nc++) {
                const u16* bp = &s_sb[warp][nc * 8u + rg][dk + col];
                u32 b[2] = {delta_u32(bp), delta_u32(bp + 8u)};
                delta_mma_bf16(acc[nc], a, b);
            }
        }
        #pragma unroll
        for (u32 nc = 0u; nc < 4u; nc++) {
            u32 vc0 = nc * 8u + col;
            s_red[warp][rg][vc0] = acc[nc][0]; s_red[warp][rg][vc0 + 1u] = acc[nc][1];
            s_red[warp][rg + 8u][vc0] = acc[nc][2]; s_red[warp][rg + 8u][vc0 + 1u] = acc[nc][3];
        }
        prim::block_sync();
        for (u32 i = tid; i < 512u; i += 128u) {
            u32 tr = i >> 5u, vc = i & 31u, t = t_base + tr;
            float val = s_red[0][tr][vc] + s_red[1][tr][vc] + s_red[2][tr][vc] + s_red[3][tr][vc];
            if (is_ws) s_ut_t[vc][t] = (t < c_len) ? delta_f2bf16(s_qs[t][vc] - val) : u16(0u); else s_qs[t][vc] = val;
        }
        prim::block_sync();
    }
}
}  // namespace
#define DELTA_COMMON_IO \
    const void* q, const void* k, const void* v, const void* decay, const void* rate, const u32* slots, const u32* positions
extern "C" __global__ __launch_bounds__(FAST_DELTA_DEC_THREADS, FAST_DELTA_DEC_BLK) void tessera_fast_delta_rows(
    DELTA_COMMON_IO, const float* state, void* out, float* keep, float scale,
    u32 seqs, u32 rows, u32 heads, u32 kv_heads, u32 key_width, u32 width, u32 decay_stride, u32 decay_step, u32 bf16_mask) {
    constexpr u32 WARPS = u32(FAST_DELTA_DEC_WARPS), VEC = u32(FAST_DELTA_DEC_VEC);
    constexpr u32 THREADS = WARPS * 32u, NBUF = (WARPS > 1u) ? 2u : 1u;
    u32 sh = blockIdx.x;
    if (sh >= seqs * heads) return;
    u32 v_cols = (width + gridDim.y - 1u) / gridDim.y, v_begin = blockIdx.y * v_cols;
    if (v_begin >= width) return;
    u32 v_end = (v_begin + v_cols < width) ? (v_begin + v_cols) : width;
    u32 s = sh / heads, h = sh % heads, kh = h / (heads / kv_heads);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, kh_q = lane >> 3u, v_sub = lane & 7u;
    u32 j0 = v_begin + warp * (8u * VEC) + v_sub * VEC;
    u32 k_q_w = (key_width + 3u) >> 2u, k_off = kh_q * k_q_w;
    u32 k_end = (k_off + k_q_w < key_width) ? (k_off + k_q_w) : key_width;
    u32 k_len = (k_end > k_off) ? (k_end - k_off) : 0u;
    u32 q_bf16 = (bf16_mask >> 0u) & 1u, k_bf16 = (bf16_mask >> 1u) & 1u, v_bf16 = (bf16_mask >> 2u) & 1u;
    u32 d_bf16 = (bf16_mask >> 3u) & 1u, r_bf16 = (bf16_mask >> 4u) & 1u, o_bf16 = (bf16_mask >> 5u) & 1u;
    // Padded quarter buffers avoid shared-memory bank conflicts.
    __shared__ float s_q[NBUF][4][33], s_k[NBUF][4][33], s_g[NBUF][4][33];
    float col[32][VEC], last_out[VEC];
    #pragma unroll
    for (u32 c = 0u; c < VEC; c++) last_out[c] = 0.0f;
    u64 base = u64(sh) * u64(key_width) * u64(width) + u64(j0);
    bool f2_ok = (VEC == 2u) && (j0 + VEC <= v_end) && ((width & 1u) == 0u) && ((j0 & 1u) == 0u);
    bool st_f2 = f2_ok && delta_aligned(state, 7ull), kp_f2 = f2_ok && delta_aligned(keep, 7ull);
    bool v_f2 = f2_ok && delta_aligned(v, v_bf16 ? 3ull : 7ull), o_f2 = f2_ok && delta_aligned(out, o_bf16 ? 3ull : 7ull);
    bool qkd_f2 = (key_width == 128u) && (THREADS == 64u) && (decay_step == 1u) && ((decay_stride & 1u) == 0u) &&
        delta_aligned(q, q_bf16 ? 3ull : 7ull) && delta_aligned(k, k_bf16 ? 3ull : 7ull) && delta_aligned(decay, d_bf16 ? 3ull : 7ull);

    u32 loaded = 0u, prev = 0u, buf = 0u;
    for (u32 r = 0u; r < rows; r++) {
        if (slots[r] != s) continue;
        u32 pos = positions[r];
        bool first = (loaded == 0u);
        if (first) {
            loaded = 1u;
            if (pos == 0u) {
                delta_zero_col<VEC>(col);
            } else if (st_f2) {
                #pragma unroll
                for (u32 i = 0u; i < 32u; i++) {
                    float2 f2 = (i < k_len) ? __ldcs(reinterpret_cast<const float2*>(state + base + u64(k_off + i) * u64(width))) : make_float2(0.0f, 0.0f);
                    col[i][0] = f2.x; col[i][VEC - 1u] = f2.y;
                }
            } else {
                #pragma unroll
                for (u32 i = 0u; i < 32u; i++)
                    #pragma unroll
                    for (u32 c = 0u; c < VEC; c++)
                        col[i][c] = (i < k_len && (j0 + c) < v_end) ? __ldcs(state + base + u64(k_off + i) * u64(width) + c) : 0.0f;
            }
        } else if (pos == 0u && prev != 0u) delta_zero_col<VEC>(col);

        u64 row_h = u64(r) * u64(heads) + h, o_base = row_h * u64(width);
        if (first || pos != prev) {
            u64 qk_base = (u64(r) * u64(kv_heads) + kh) * u64(key_width);
            u64 d_base = row_h * u64(decay_stride);
            if (qkd_f2) {
                u32 i0 = tid << 1u, qq = i0 >> 5u, qi = i0 & 31u;
                float2 q2 = delta_load_f2(q, qk_base + i0, q_bf16);
                float2 k2 = delta_load_f2(k, qk_base + i0, k_bf16);
                float2 d2 = delta_load_f2(decay, d_base + i0, d_bf16);
                s_q[buf][qq][qi] = q2.x; s_q[buf][qq][qi + 1u] = q2.y;
                s_k[buf][qq][qi] = k2.x; s_k[buf][qq][qi + 1u] = k2.y;
                s_g[buf][qq][qi] = __expf(d2.x); s_g[buf][qq][qi + 1u] = __expf(d2.y);
            } else {
                #pragma unroll
                for (u32 idx = tid; idx < 128u; idx += THREADS) if (idx < key_width) {
                    u32 qq = (k_q_w == 32u) ? (idx >> 5u) : (idx / k_q_w);
                    u32 qi = (k_q_w == 32u) ? (idx & 31u) : (idx - qq * k_q_w);
                    s_q[buf][qq][qi] = delta_load_f(q, qk_base + idx, q_bf16);
                    s_k[buf][qq][qi] = delta_load_f(k, qk_base + idx, k_bf16);
                    s_g[buf][qq][qi] = __expf(delta_load_f(decay, d_base + u64(idx * decay_step), d_bf16));
                }
            }
            float rate_val = delta_load_f(rate, row_h, r_bf16), v_val[VEC];
            if (v_f2) {
                float2 vf = delta_load_f2(v, o_base + j0, v_bf16);
                v_val[0] = vf.x; v_val[VEC - 1u] = vf.y;
            } else {
                #pragma unroll
                for (u32 c = 0u; c < VEC; c++)
                    v_val[c] = ((j0 + c) < v_end) ? delta_load_f(v, o_base + j0 + c, v_bf16) : 0.0f;
            }
            if (WARPS > 1u) prim::block_sync(); else __syncwarp();
            if (key_width == 128u) delta_row_step<VEC, true>(col, s_g[buf][kh_q], s_k[buf][kh_q], s_q[buf][kh_q], v_val, rate_val, scale, k_len, v_sub, last_out);
            else delta_row_step<VEC, false>(col, s_g[buf][kh_q], s_k[buf][kh_q], s_q[buf][kh_q], v_val, rate_val, scale, k_len, v_sub, last_out);
            prev = pos;
            if (WARPS > 1u) buf ^= 1u; else __syncwarp();
        }
        if (kh_q == 0u) {
            if (o_f2) delta_store_f2(out, o_base + j0, last_out[0], last_out[VEC - 1u], o_bf16);
            else {
                #pragma unroll
                for (u32 c = 0u; c < VEC; c++)
                    if ((j0 + c) < v_end) delta_store_f(out, o_base + j0 + c, last_out[c], o_bf16);
            }
        }
    }

    if (loaded != 0u) {
        if (kp_f2) {
            #pragma unroll
            for (u32 i = 0u; i < 32u; i++) if (i < k_len)
                __stcs(reinterpret_cast<float2*>(keep + base + u64(k_off + i) * u64(width)), make_float2(col[i][0], col[i][VEC - 1u]));
        } else {
            #pragma unroll
            for (u32 i = 0u; i < 32u; i++) if (i < k_len)
                #pragma unroll
                for (u32 c = 0u; c < VEC; c++)
                    if ((j0 + c) < v_end) __stcs(keep + base + u64(k_off + i) * u64(width) + c, col[i][c]);
        }
    }
}

// Pass 1: Parallel chunk prep (grid = n_chunks x.
extern "C" __global__ __launch_bounds__(FAST_DELTA_WY_THREADS, FAST_DELTA_WY_BLK) void tessera_fast_delta_prep(
    DELTA_COMMON_IO, float* scratch,
    u32 rows, u32 heads, u32 kv_heads, u32 key_width, u32 width,
    u32 decay_stride, u32 decay_step, u32 bf16_mask) {
    u32 c = blockIdx.x, h = blockIdx.y, r0 = c * 32u;
    if (r0 >= rows || h >= heads) return;
    u32 c_len = (rows - r0 < 32u) ? (rows - r0) : 32u;
    u32 kh = h / (heads / kv_heads);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 q_bf16 = (bf16_mask >> 0u) & 1u, k_bf16 = (bf16_mask >> 1u) & 1u, v_bf16 = (bf16_mask >> 2u) & 1u;
    u32 d_bf16 = (bf16_mask >> 3u) & 1u, r_bf16 = (bf16_mask >> 4u) & 1u;
    float* dst = scratch + u64(c * heads + h) * CHUNK_WORDS;
    u32* dst_meta = reinterpret_cast<u32*>(dst + OFF_META);
    // Check contiguity: all c_len rows share slot s0 and.
    __shared__ u32 s_ok;
    if (tid == 0u) {
        u32 s0 = slots[r0], p0 = positions[r0], ok = 1u;
        for (u32 t = 1u; t < c_len; t++) {
            u32 pr = positions[r0 + t];
            if (slots[r0 + t] != s0 || pr == 0u || pr == positions[r0 + t - 1u]) { ok = 0u; break; }
        }
        s_ok = ok;
        dst_meta[0] = s0; dst_meta[1] = p0; dst_meta[2] = c_len; dst_meta[3] = ok;
    }
    prim::block_sync();
    if (s_ok == 0u) return;
    // 40.1 KB static shared memory (< 48 KB ->.
    __shared__ u16 s_q[32][128], s_k[32][128];
    __shared__ float s_g[32][128], s_A[32][32], s_T[32][32], s_rate[32];
    // 1. Load Q, K, eg = exp(decay), rate
    for (u32 t = 0u; t < 32u; t++) {
        if (t < c_len && tid < key_width) {
            u32 r = r0 + t, row_h = r * heads + h;
            u64 qk_base = u64(r * kv_heads + kh) * u64(key_width), d_base = u64(row_h) * u64(decay_stride);
            s_q[t][tid] = q_bf16 ? __ldg(static_cast<const u16*>(q) + qk_base + tid)
                                 : delta_f2bf16(__ldg(static_cast<const float*>(q) + qk_base + tid));
            s_k[t][tid] = k_bf16 ? __ldg(static_cast<const u16*>(k) + qk_base + tid)
                                 : delta_f2bf16(__ldg(static_cast<const float*>(k) + qk_base + tid));
            s_g[t][tid] = __expf(delta_load_f(decay, d_base + u64(tid * decay_step), d_bf16));
        } else { s_q[t][tid] = 0u; s_k[t][tid] = 0u; s_g[t][tid] = 1.0f; }
    }
    if (tid < c_len) s_rate[tid] = delta_load_f(rate, u64((r0 + tid) * heads + h), r_bf16);
    else if (tid < 32u) s_rate[tid] = 0.0f;
    prim::block_sync();
    // 2. Compute strict lower A[i][jj] and lower P[i][jj] via.
    u16* dst_P = reinterpret_cast<u16*>(dst + OFF_P);
    for (u32 i = warp; i < 32u; i += 4u) {
        if (i < c_len) {
            float bi = s_rate[i], dec0 = 1.0f, dec1 = 1.0f, dec2 = 1.0f, dec3 = 1.0f;
            float qi0 = delta_bf162f(s_q[i][lane]), qi1 = delta_bf162f(s_q[i][lane + 32u]);
            float qi2 = delta_bf162f(s_q[i][lane + 64u]), qi3 = delta_bf162f(s_q[i][lane + 96u]);
            float ki0 = delta_bf162f(s_k[i][lane]), ki1 = delta_bf162f(s_k[i][lane + 32u]);
            float ki2 = delta_bf162f(s_k[i][lane + 64u]), ki3 = delta_bf162f(s_k[i][lane + 96u]);
            for (int jj = int(i); jj >= 0; jj--) {
                u32 ju = u32(jj);
                float e0 = dec0 * delta_bf162f(s_k[ju][lane]), e1 = dec1 * delta_bf162f(s_k[ju][lane + 32u]);
                float e2 = dec2 * delta_bf162f(s_k[ju][lane + 64u]), e3 = dec3 * delta_bf162f(s_k[ju][lane + 96u]);
                float dp = fmaf(qi0, e0, fmaf(qi1, e1, fmaf(qi2, e2, qi3 * e3)));
                float da = (ju < i) ? fmaf(ki0, e0, fmaf(ki1, e1, fmaf(ki2, e2, ki3 * e3))) : 0.0f;
                for (u32 off = 16u; off > 0u; off >>= 1u) {
                    dp += __shfl_xor_sync(0xFFFFFFFFu, dp, off); da += __shfl_xor_sync(0xFFFFFFFFu, da, off);
                }
                if (lane == 0u) { dst_P[i * 32u + ju] = delta_f2bf16(dp); s_A[i][ju] = (ju < i) ? (bi * da) : 0.0f; }
                if (jj > 0) {
                    dec0 *= s_g[ju][lane]; dec1 *= s_g[ju][lane + 32u];
                    dec2 *= s_g[ju][lane + 64u]; dec3 *= s_g[ju][lane + 96u];
                }
            }
            if (lane > i) { dst_P[i * 32u + lane] = 0u; s_A[i][lane] = 0.0f; }
        } else { dst_P[i * 32u + lane] = 0u; s_A[i][lane] = 0.0f; }
    }
    prim::block_sync();
    // 3. Invert unit lower-triangular M = I + A.
    if (tid < 32u) {
        for (u32 i = 0u; i < 32u; i++) {
            float val = (i < c_len && tid == i) ? 1.0f : 0.0f;
            if (i < c_len && tid < i)
                for (u32 m = tid; m < i; m++) val = fmaf(-s_A[i][m], s_T[m][tid], val);
            s_T[i][tid] = val;
        }
    }
    prim::block_sync();
    // 4. Compute & write K_upd[d][t] (transposed!), Q_g[t][d], g_last[d], and.
    u16 *dst_W = reinterpret_cast<u16*>(dst + OFF_W), *dst_QG = reinterpret_cast<u16*>(dst + OFF_QG);
    u16 *dst_KUPD = reinterpret_cast<u16*>(dst + OFF_KUPD), *dst_U = reinterpret_cast<u16*>(dst + OFF_U);
    float suf = 1.0f, pre = 1.0f;
    for (int t = int(c_len) - 1; t >= 0; t--) {
        u32 tu = u32(t);
        float kt = (tid < key_width) ? delta_bf162f(s_k[tu][tid]) : 0.0f;
        dst_KUPD[tid * 32u + tu] = delta_f2bf16(kt * suf);
        if (t > 0) suf *= s_g[tu][tid];
    }
    for (u32 t = c_len; t < 32u; t++) dst_KUPD[tid * 32u + t] = 0u;
    for (u32 t = 0u; t < 32u; t++) {
        if (t < c_len && tid < key_width) {
            pre *= s_g[t][tid];
            dst_QG[t * 128u + tid] = delta_f2bf16(delta_bf162f(s_q[t][tid]) * pre);
            s_g[t][tid] = delta_bf162f(s_k[t][tid]) * pre * s_rate[t];
        } else { dst_QG[t * 128u + tid] = 0u; s_g[t][tid] = 0.0f; }
    }
    (dst + OFF_GLAST)[tid] = pre;
    prim::block_sync();

    // 5. Compute W = T @ K_beta_g -> dst_W[32][128].
    delta_tri_mul(s_T, s_g, dst_W, c_len, key_width, tid);
    prim::block_sync();
    // 6. Load V * beta into s_g[32][128], compute U.
    for (u32 t = 0u; t < 32u; t++) {
        u64 o_base = u64((r0 + t) * heads + h) * u64(width);
        s_g[t][tid] = (t < c_len && tid < width) ? (delta_load_f(v, o_base + tid, v_bf16) * s_rate[t]) : 0.0f;
    }
    prim::block_sync();
    delta_tri_mul(s_T, s_g, dst_U, c_len, width, tid);
}

// Pass 2: 4-way V-split Blackwell Tensor-Core inter-chunk state recurrence.
extern "C" __global__ __launch_bounds__(FAST_DELTA_WY_THREADS, FAST_DELTA_REC_BLK) void tessera_fast_delta_rec(
    DELTA_COMMON_IO, const float* state, const float* scratch, void* out, float* keep, float scale,
    u32 seqs, u32 rows, u32 heads, u32 kv_heads, u32 key_width, u32 width,
    u32 decay_stride, u32 decay_step, u32 bf16_mask) {
    u32 sh = blockIdx.x, v_tile = blockIdx.y, v_off = v_tile * 32u;
    if (sh >= seqs * heads || v_off >= width) return;
    u32 s = sh / heads, h = sh % heads, kh = h / (heads / kv_heads);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, rg = lane >> 2u, col = (lane & 3u) << 1u, k_base = warp * 32u;
    u32 q_bf16 = (bf16_mask >> 0u) & 1u, k_bf16 = (bf16_mask >> 1u) & 1u, v_bf16 = (bf16_mask >> 2u) & 1u;
    u32 d_bf16 = (bf16_mask >> 3u) & 1u, r_bf16 = (bf16_mask >> 4u) & 1u, o_bf16 = (bf16_mask >> 5u) & 1u;
    // 32.8 KB static shared memory (< 48 KB ->.
    __shared__ alignas(16) u16 s_buf[32][128], s_P[32][32];
    __shared__ u16 s_sb[4][32][36], s_ut_t[32][36];
    __shared__ float s_red[4][16][36], s_qs[32][32], s_g_last[128], s_last_out[32];
    __shared__ float s_seq_q[128], s_seq_k[128], s_seq_g[128], s_seq_v[32];
    float s_reg[2][4][4];
    u64 state_base = u64(sh) * u64(key_width) * u64(width);
    u32 loaded = 0u, prev = 0u, n_chunks = (rows + 31u) >> 5u;
    for (u32 c = 0u; c < n_chunks; c++) {
        u32 r0 = c * 32u, c_len = (rows - r0 < 32u) ? (rows - r0) : 32u;
        const float* src = scratch + u64(c * heads + h) * CHUNK_WORDS;
        const u32* meta = reinterpret_cast<const u32*>(src + OFF_META);
        u32 c_slot = meta[0], c_pos0 = meta[1], c_ok = (meta[3] == 1u) ? 1u : 0u;
        if (c_ok != 0u && c_slot != s) continue;

        if (c_ok == 0u || (loaded != 0u && c_pos0 == prev)) {
            // Ragged / mixed-slot / mid-chunk-reset exact sequential fallback for.
            for (u32 t = 0u; t < c_len; t++) {
                u32 r = r0 + t;
                if (slots[r] != s) continue;
                u32 pos = positions[r];
                bool first = (loaded == 0u);
                delta_init_sreg(s_reg, loaded, pos, prev, state, state_base, k_base, rg, v_off, col, key_width, width);
                u64 row_h = u64(r) * u64(heads) + h, o_base = row_h * u64(width);
                if (first || pos != prev) {
                    u64 qk_base = (u64(r) * u64(kv_heads) + kh) * u64(key_width), d_base = row_h * u64(decay_stride);
                    if (tid < key_width) {
                        s_seq_q[tid] = delta_load_f(q, qk_base + tid, q_bf16);
                        s_seq_k[tid] = delta_load_f(k, qk_base + tid, k_bf16);
                        s_seq_g[tid] = __expf(delta_load_f(decay, d_base + u64(tid * decay_step), d_bf16));
                    }
                    if (tid < 32u) s_seq_v[tid] = (v_off + tid < width) ? delta_load_f(v, o_base + v_off + tid, v_bf16) : 0.0f;
                    float r_val = delta_load_f(rate, row_h, r_bf16);
                    prim::block_sync();
                    if (lane < 32u) s_red[warp][0][lane] = 0.0f;
                    __syncwarp();
                    #pragma unroll
                    for (u32 mr = 0u; mr < 2u; mr++) {
                        u32 kr0 = k_base + mr * 16u + rg, kr8 = kr0 + 8u;
                        float g0 = (kr0 < key_width) ? s_seq_g[kr0] : 0.0f, g8 = (kr8 < key_width) ? s_seq_g[kr8] : 0.0f;
                        float k0 = (kr0 < key_width) ? s_seq_k[kr0] : 0.0f, k8 = (kr8 < key_width) ? s_seq_k[kr8] : 0.0f;
                        #pragma unroll
                        for (u32 nc = 0u; nc < 4u; nc++) {
                            s_reg[mr][nc][0] *= g0; s_reg[mr][nc][1] *= g0;
                            s_reg[mr][nc][2] *= g8; s_reg[mr][nc][3] *= g8;
                            delta_warp_red(s_reg[mr][nc][0] * k0 + s_reg[mr][nc][2] * k8, s_reg[mr][nc][1] * k0 + s_reg[mr][nc][3] * k8, s_red, warp, rg, nc * 8u + col);
                        }
                    }
                    prim::block_sync();
                    if (tid < 32u) s_seq_v[tid] = (s_seq_v[tid] - (s_red[0][0][tid] + s_red[1][0][tid] + s_red[2][0][tid] + s_red[3][0][tid])) * r_val;
                    prim::block_sync();
                    if (lane < 32u) s_red[warp][0][lane] = 0.0f;
                    __syncwarp();
                    #pragma unroll
                    for (u32 mr = 0u; mr < 2u; mr++) {
                        u32 kr0 = k_base + mr * 16u + rg, kr8 = kr0 + 8u;
                        float k0 = (kr0 < key_width) ? s_seq_k[kr0] : 0.0f, k8 = (kr8 < key_width) ? s_seq_k[kr8] : 0.0f;
                        float q0 = (kr0 < key_width) ? s_seq_q[kr0] : 0.0f, q8 = (kr8 < key_width) ? s_seq_q[kr8] : 0.0f;
                        #pragma unroll
                        for (u32 nc = 0u; nc < 4u; nc++) {
                            float dv0 = s_seq_v[nc * 8u + col], dv1 = s_seq_v[nc * 8u + col + 1u];
                            s_reg[mr][nc][0] = fmaf(k0, dv0, s_reg[mr][nc][0]); s_reg[mr][nc][1] = fmaf(k0, dv1, s_reg[mr][nc][1]);
                            s_reg[mr][nc][2] = fmaf(k8, dv0, s_reg[mr][nc][2]); s_reg[mr][nc][3] = fmaf(k8, dv1, s_reg[mr][nc][3]);
                            delta_warp_red(s_reg[mr][nc][0] * q0 + s_reg[mr][nc][2] * q8, s_reg[mr][nc][1] * q0 + s_reg[mr][nc][3] * q8, s_red, warp, rg, nc * 8u + col);
                        }
                    }
                    prim::block_sync();
                    if (tid < 32u) s_last_out[tid] = (s_red[0][0][tid] + s_red[1][0][tid] + s_red[2][0][tid] + s_red[3][0][tid]) * scale;
                    prev = pos;
                    prim::block_sync();
                }
                if (tid < 32u && (v_off + tid) < width) delta_store_f(out, o_base + v_off + tid, s_last_out[tid], o_bf16);
            }
            continue;
        }

        // Fast Tensor-Core B=32 path!
        delta_init_sreg(s_reg, loaded, c_pos0, prev, state, state_base, k_base, rg, v_off, col, key_width, width);
        delta_load_buf(src + OFF_W, s_buf, tid);
        const u32 *u_in = reinterpret_cast<const u32*>(src + OFF_U), *p_in = reinterpret_cast<const u32*>(src + OFF_P);
        for (u32 i = tid; i < 512u; i += 128u) {
            u32 t = i >> 4u, vp = (i & 15u) << 1u, pack = __ldg(u_in + t * 64u + (v_off >> 1u) + (i & 15u));
            s_qs[t][vp] = delta_bf162f(u16(pack & 0xFFFFu)); s_qs[t][vp + 1u] = delta_bf162f(u16(pack >> 16u));
        }
        u32* p_out = reinterpret_cast<u32*>(s_P);
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) p_out[tid + i * 128u] = __ldg(p_in + tid + i * 128u);
        s_g_last[tid] = __ldg(src + OFF_GLAST + tid);
        #pragma unroll
        for (u32 mr = 0u; mr < 2u; mr++) {
            u32 kr0 = mr * 16u + rg, kr8 = kr0 + 8u;
            #pragma unroll
            for (u32 nc = 0u; nc < 4u; nc++) {
                u32 vc0 = nc * 8u + col, vc1 = vc0 + 1u;
                s_sb[warp][vc0][kr0] = delta_f2bf16(s_reg[mr][nc][0]); s_sb[warp][vc1][kr0] = delta_f2bf16(s_reg[mr][nc][1]);
                s_sb[warp][vc0][kr8] = delta_f2bf16(s_reg[mr][nc][2]); s_sb[warp][vc1][kr8] = delta_f2bf16(s_reg[mr][nc][3]);
            }
        }
        prim::block_sync();
        delta_tile_32x32(s_buf, s_sb, s_red, s_qs, s_ut_t, tid, warp, rg, col, k_base, c_len, true);
        delta_load_buf(src + OFF_QG, s_buf, tid);
        prim::block_sync();
        delta_tile_32x32(s_buf, s_sb, s_red, s_qs, s_ut_t, tid, warp, rg, col, k_base, c_len, false);
        // C2. Tensor-Core Intra-chunk Output: O = scale * (QS.
        u32 t_off = (warp >> 1u) * 16u, v_half = (warp & 1u) * 16u;
        float oa[2][4];
        #pragma unroll
        for (u32 nc = 0u; nc < 2u; nc++) {
            u32 vc0 = v_half + nc * 8u + col;
            oa[nc][0] = s_qs[t_off + rg][vc0]; oa[nc][1] = s_qs[t_off + rg][vc0 + 1u];
            oa[nc][2] = s_qs[t_off + rg + 8u][vc0]; oa[nc][3] = s_qs[t_off + rg + 8u][vc0 + 1u];
        }
        #pragma unroll
        for (u32 ks = 0u; ks < 2u; ks++) {
            u32 m0 = ks * 16u + col, t0 = t_off + rg;
            u32 a[4] = {delta_u32(&s_P[t0][m0]), delta_u32(&s_P[t0 + 8u][m0]), delta_u32(&s_P[t0][m0 + 8u]), delta_u32(&s_P[t0 + 8u][m0 + 8u])};
            #pragma unroll
            for (u32 nc = 0u; nc < 2u; nc++) {
                const u16* bp = &s_ut_t[v_half + nc * 8u + rg][m0];
                u32 b[2] = {delta_u32(bp), delta_u32(bp + 8u)};
                delta_mma_bf16(oa[nc], a, b);
            }
        }
        #pragma unroll
        for (u32 nc = 0u; nc < 2u; nc++) {
            u32 lv = v_half + nc * 8u + col, t0 = t_off + rg;
            delta_emit_row(out, s_last_out, r0, t0, c_len, heads, h, width, v_off, lv, oa[nc][0], oa[nc][1], scale, o_bf16);
            delta_emit_row(out, s_last_out, r0, t0 + 8u, c_len, heads, h, width, v_off, lv, oa[nc][2], oa[nc][3], scale, o_bf16);
        }
        // D. Load K_upd[128][32] into s_buf, decay S_reg, and Tensor-Core.
        delta_load_buf(src + OFF_KUPD, s_buf, tid);
        prim::block_sync();
        const u16 (*s_kt)[32] = reinterpret_cast<const u16 (*)[32]>(s_buf);
        #pragma unroll
        for (u32 mr = 0u; mr < 2u; mr++) {
            u32 km = k_base + mr * 16u;
            float g0 = s_g_last[km + rg], g8 = s_g_last[km + rg + 8u];
            #pragma unroll
            for (u32 nc = 0u; nc < 4u; nc++) {
                s_reg[mr][nc][0] *= g0; s_reg[mr][nc][1] *= g0;
                s_reg[mr][nc][2] *= g8; s_reg[mr][nc][3] *= g8;
            }
            #pragma unroll
            for (u32 ks = 0u; ks < 2u; ks++) {
                u32 t0 = ks * 16u + col, k0 = km + rg;
                u32 a[4] = {delta_u32(&s_kt[k0][t0]), delta_u32(&s_kt[k0 + 8u][t0]), delta_u32(&s_kt[k0][t0 + 8u]), delta_u32(&s_kt[k0 + 8u][t0 + 8u])};
                #pragma unroll
                for (u32 nc = 0u; nc < 4u; nc++) {
                    const u16* bp = &s_ut_t[nc * 8u + rg][t0];
                    u32 b[2] = {delta_u32(bp), delta_u32(bp + 8u)};
                    delta_mma_bf16(s_reg[mr][nc], a, b);
                }
            }
        }

        prev = positions[r0 + c_len - 1u];
        prim::block_sync();
    }

    if (loaded != 0u) {
        #pragma unroll
        for (u32 mr = 0u; mr < 2u; mr++) {
            u32 kr0 = k_base + mr * 16u + rg, kr8 = kr0 + 8u;
            #pragma unroll
            for (u32 nc = 0u; nc < 4u; nc++) {
                u32 vc0 = v_off + nc * 8u + col, vc1 = vc0 + 1u;
                u64 r0_off = state_base + u64(kr0) * u64(width), r8_off = state_base + u64(kr8) * u64(width);
                if (kr0 < key_width && vc0 < width) keep[r0_off + vc0] = s_reg[mr][nc][0];
                if (kr0 < key_width && vc1 < width) keep[r0_off + vc1] = s_reg[mr][nc][1];
                if (kr8 < key_width && vc0 < width) keep[r8_off + vc0] = s_reg[mr][nc][2];
                if (kr8 < key_width && vc1 < width) keep[r8_off + vc1] = s_reg[mr][nc][3];
            }
        }
    }
}

#endif
