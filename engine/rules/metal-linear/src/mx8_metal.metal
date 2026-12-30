#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

enum BmKind : uint {
    BM_MXFP8 = 0u,
    BM_Q8_0 = 1u,
    BM_INT4_G32 = 2u,
    BM_Q4_0 = 3u,
    BM_ROCMFP4 = 4u,
    BM_ROCMFP4_FAST = 5u,
    BM_ROCMFP2 = 6u,
    BM_MXFP4 = 7u,
    BM_MXINT8 = 8u,
};

// Packed uint2 E4M3 to half4 decode.
static inline half4 bm_e4m3_4(uchar4 raw) {
    uint2 u = uint2(uint(raw.x) | (uint(raw.y) << 16u), uint(raw.z) | (uint(raw.w) << 16u));
    uint2 s = (u & 0x00800080u) << 8u;
    uint2 m = u & 0x007F007Fu;
    half4 norm = as_type<half4>(s | ((m << 7u) + 0x20002000u));
    half4 sub = as_type<half4>(s | 0x40004000u | m) - as_type<half4>(s | 0x40004000u);
    return select(norm, sub, abs(norm) < half4(0.015625h));
}

// Table-free E4M3 to half4 decode, scaled by 1/256.
static inline half4 bm_e4m3_4_scaled(uchar4 raw) {
    ushort4 t = ushort4(raw) << 7u;
    return as_type<half4>(ushort4(t + (t & ushort4(0x4000u))));
}

// Builds a 256-entry half E4M3 lookup table.
static inline void bm_e4m3_lut(threadgroup half lut[256], uint tid) {
    if (tid < 64u) {
        uint b = tid << 2u;
        *(threadgroup half4 *)(&lut[b]) = bm_e4m3_4(uchar4(b, b + 1u, b + 2u, b + 3u));
    }
}

// Block byte size for each block-quantized form.
template <uint KIND>
static inline constexpr uint bm_block_bytes() {
    if constexpr (KIND == BM_MXFP8 || KIND == BM_MXINT8) return 33u;
    else if constexpr (KIND == BM_Q8_0) return 34u;
    else if constexpr (KIND == BM_ROCMFP4_FAST || KIND == BM_MXFP4) return 17u;
    else if constexpr (KIND == BM_ROCMFP2) return 10u;
    else return 18u;
}

// Nibbles as subnormal halves, in `2^-24` units.
static inline half4 bm_int4_raw(ushort v) {
    return as_type<half4>(ushort4(v & 0xFu, extract_bits(v, 4u, 4u), extract_bits(v, 8u, 4u), v >> 12u));
}

// Decodes eight MX8/Q8_0/INT4_G32 codes as two half4s.
template <uint KIND>
static inline void bm_mx_h4(
    device const uchar *b, uint lane_sub, thread half4 &wa, thread half4 &wb) {
    uint sub = lane_sub * 8u;
    if constexpr (KIND == BM_MXFP8) {
        uchar4 c0 = uchar4(*(device const packed_uchar4 *)(b + 1u + sub));
        uchar4 c1 = uchar4(*(device const packed_uchar4 *)(b + 5u + sub));
        wa = bm_e4m3_4_scaled(c0);
        wb = bm_e4m3_4_scaled(c1);
    } else if constexpr (KIND == BM_INT4_G32) {
        ushort2 raw = *(device const packed_ushort2 *)(b + 2u + lane_sub * 4u);
        wa = bm_int4_raw(raw.x);
        wb = bm_int4_raw(raw.y);
    } else {
        constexpr uint HEAD = KIND == BM_Q8_0 ? 2u : 1u;
        char4 c0 = char4(*(device const packed_char4 *)(b + HEAD + sub));
        char4 c1 = char4(*(device const packed_char4 *)(b + HEAD + 4u + sub));
        wa = half4(c0);
        wb = half4(c1);
    }
}

// Block scale: half for Q8/INT4, else E8M0 exponent.
template <uint KIND>
static inline float bm_mx_scale(device const uchar *b) {
    if constexpr (KIND == BM_Q8_0) return float(*(device const half *)b);
    else if constexpr (KIND == BM_INT4_G32) return float(*(device const half *)b) * 0x1p24f;
    else {
        float s = as_type<float>(uint(b[0]) << 23u);
        if constexpr (KIND == BM_MXFP8) s *= 256.0f;
        return s;
    }
}

// Broadcasts block scale from lane_sub==0 across each 4-lane quad.
template <uint KIND>
static inline float bm_mx_scale_shuf(device const uchar *b, ushort quad_base, uint lane_sub) {
    if constexpr (KIND == BM_Q8_0) {
        uint raw = (lane_sub == 0u) ? uint(*(device const ushort *)b) : 0u;
        return float(as_type<half>(ushort(simd_shuffle(raw, quad_base))));
    } else if constexpr (KIND == BM_INT4_G32) {
        uint raw = (lane_sub == 0u) ? uint(*(device const ushort *)b) : 0u;
        return float(as_type<half>(ushort(simd_shuffle(raw, quad_base)))) * 0x1p24f;
    } else {
        uint e = (lane_sub == 0u) ? uint(b[0]) : 0u;
        float s = as_type<float>(simd_shuffle(e, quad_base) << 23u);
        if constexpr (KIND == BM_MXFP8) s *= 256.0f;
        return s;
    }
}

// Removes the 8 added to each int4 code.
template <uint KIND>
static inline float bm_mx_offset(float4 xa, float4 xb) {
    if constexpr (KIND != BM_INT4_G32) return 0.0f;
    float4 s = xa + xb;
    return (s.x + s.y + s.z + s.w) * -0x1p-21f;
}

template <uint KIND>
static inline float bm_mx_dot(float4 xa, float4 xb, float4 wa, float4 wb, float offset) {
    if constexpr (KIND != BM_INT4_G32) return dot(xa, wa) + dot(xb, wb);
    float2 d = fma(xa.xy, wa.xy, float2(offset, 0.0f));
    d = fma(xb.zw, wb.zw, fma(xb.xy, wb.xy, fma(xa.zw, wa.zw, d)));
    return d.x + d.y;
}

// Computes split-K block bounds for one tile.
template <bool SPLIT_K>
static inline void bm_split_bounds(
    uint nblk, uint ks, uint sy, thread uint &blk_start, thread uint &blk_end) {
    if constexpr (SPLIT_K) {
        uint chunk = (nblk + ks - 1u) / ks;
        blk_start = sy * chunk;
        blk_end = min(nblk, blk_start + chunk);
    } else {
        blk_start = 0u;
        blk_end = nblk;
    }
}

// Reduces warp accumulators and writes tile output.
template <uint MT, uint NC, bool SPLIT_K>
static inline void bm_store_acc(
    thread float (&acc)[NC][MT], device float *out,
    uint m, uint n, uint r0, uint col0, uint lane, uint sy, ulong o_rs) {
    device float *dst = SPLIT_K ? (out + ulong(sy) * ulong(m) * ulong(n)) : out;
    #pragma unroll
    for (uint r = 0u; r < MT; r++) {
        float sums[NC];
        #pragma unroll
        for (uint c = 0u; c < NC; c++) sums[c] = simd_sum(acc[c][r]);
        if (lane == 0u && r0 + r < m) {
            ulong ob = ulong(r0 + r) * o_rs + ulong(col0);
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                if (c == 0u || col0 + c < n) dst[ob + c] = sums[c];
            }
        }
    }
}

// Accumulates pre-scaled weight blocks across MT activation rows.
template <uint MT, uint NC, bool SPLIT_K>
static inline void bm_mx_accum_rows(
    device const float *xr, ulong x_rs, uint r0, uint m,
    thread const float4 (&fa)[NC], thread const float4 (&fb)[NC],
    thread float (&acc)[NC][MT]) {
    #pragma unroll
    for (uint r = 0u; r < MT; r++) {
        if (SPLIT_K || r0 + r < m) {
            float4 xa = *(device const float4 *)(xr);
            float4 xb = *(device const float4 *)(xr + 4u);
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                acc[c][r] += dot(xa, fa[c]) + dot(xb, fb[c]);
            }
        }
        xr += x_rs;
    }
}

// Dequantizes one int4_g32 column group and accumulates MT activation rows.
template <uint NC, uint MT, uint CSTEP, bool SPLIT_K>
static inline void bm_int4_accum_grp(
    thread const uint (&er)[NC], thread const ushort2 (&q)[NC],
    ushort quad_base, device const float *xr0, ulong x_rs, uint r0, uint m,
    thread float (&acc)[NC][MT]) {
    #pragma unroll
    for (uint c0 = 0u; c0 < NC; c0 += CSTEP) {
        float4 fa[CSTEP], fb[CSTEP];
        #pragma unroll
        for (uint j = 0u; j < CSTEP; j++) {
            float sc = float(as_type<half>(ushort(simd_shuffle(er[c0 + j], quad_base))));
            float4 sc24 = float4(sc * 0x1p24f), bias = float4(sc * -8.0f);
            fa[j] = fma(float4(bm_int4_raw(q[c0 + j].x)), sc24, bias);
            fb[j] = fma(float4(bm_int4_raw(q[c0 + j].y)), sc24, bias);
        }
        device const float *xr = xr0;
        #pragma unroll
        for (uint r = 0u; r < MT; r++) {
            if (SPLIT_K || r0 + r < m) {
                float4 xa = *(device const float4 *)(xr);
                float4 xb = *(device const float4 *)(xr + 4u);
                #pragma unroll
                for (uint j = 0u; j < CSTEP; j++) {
                    acc[c0 + j][r] += dot(xa, fa[j]) + dot(xb, fb[j]);
                }
            }
            xr += x_rs;
        }
    }
}

// MX8/Q8_0/INT4_G32 decode: hold-x for small MT.
template <uint KIND, uint MT, uint NC, bool SPLIT_K>
static inline void bm_mx_body(
    device const float *x, device const uchar *w, device float *out,
    uint m, uint n, uint k, uint ks, uint2 tg, uint tid,
    ulong w_row_base, ulong x_rs, ulong o_rs, uint r0) {
    uint sg = tid >> 5u, lane = tid & 31u, col0 = (tg.x * 4u + sg) * NC;
    if (col0 >= n || r0 >= m) return;

    uint nblk = k >> 5u, blk_start, blk_end;
    bm_split_bounds<SPLIT_K>(nblk, ks, tg.y, blk_start, blk_end);
    constexpr ulong BB = bm_block_bytes<KIND>();
    ulong row_bytes = ulong(nblk) * BB;
    uint lane_sub = lane & 3u;
    ushort quad_base = ushort(lane & ~3u);
    device const uchar *wp[NC];
    #pragma unroll
    for (uint c = 0u; c < NC; c++) {
        wp[c] = w + ulong(w_row_base + min(col0 + c, n - 1u)) * row_bytes;
    }
    device const float *x0 = x + ulong(r0) * x_rs + ulong(lane_sub * 8u);

    float acc[NC][MT];
    #pragma unroll
    for (uint c = 0u; c < NC; c++) {
        #pragma unroll
        for (uint r = 0u; r < MT; r++) acc[c][r] = 0.0f;
    }

    if constexpr (KIND == BM_MXFP8 && NC <= 2u) {
        uint sub_off = 1u + lane_sub * 8u;
        uint blk = blk_start + (lane >> 2u);
        for (; blk + 8u < blk_end; blk += 16u) {
            ulong boff0 = ulong(blk) * BB;
            ulong boff1 = ulong(blk + 8u) * BB;
            uint e0[NC], e1[NC];
            uchar4 qa0[NC], qb0[NC], qa1[NC], qb1[NC];
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                device const uchar *bp0 = wp[c] + boff0;
                device const uchar *bp1 = wp[c] + boff1;
                e0[c] = (lane_sub == 0u) ? uint(bp0[0]) : 0u;
                qa0[c] = uchar4(*(device const packed_uchar4 *)(bp0 + sub_off));
                qb0[c] = uchar4(*(device const packed_uchar4 *)(bp0 + sub_off + 4u));
                e1[c] = (lane_sub == 0u) ? uint(bp1[0]) : 0u;
                qa1[c] = uchar4(*(device const packed_uchar4 *)(bp1 + sub_off));
                qb1[c] = uchar4(*(device const packed_uchar4 *)(bp1 + sub_off + 4u));
            }
            float4 fa0[NC], fb0[NC];
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                float sc = as_type<float>(simd_shuffle(e0[c], quad_base) << 23u) * 256.0f;
                fa0[c] = float4(bm_e4m3_4_scaled(qa0[c])) * sc;
                fb0[c] = float4(bm_e4m3_4_scaled(qb0[c])) * sc;
            }
            bm_mx_accum_rows<MT, NC, SPLIT_K>(x0 + (ulong(blk) << 5u), x_rs, r0, m, fa0, fb0, acc);
            float4 fa1[NC], fb1[NC];
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                float sc = as_type<float>(simd_shuffle(e1[c], quad_base) << 23u) * 256.0f;
                fa1[c] = float4(bm_e4m3_4_scaled(qa1[c])) * sc;
                fb1[c] = float4(bm_e4m3_4_scaled(qb1[c])) * sc;
            }
            bm_mx_accum_rows<MT, NC, SPLIT_K>(
                x0 + (ulong(blk + 8u) << 5u), x_rs, r0, m, fa1, fb1, acc);
        }
        if (blk < blk_end) {
            ulong boff = ulong(blk) * BB;
            float4 fa[NC], fb[NC];
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                device const uchar *bp = wp[c] + boff;
                float sc = bm_mx_scale_shuf<BM_MXFP8>(bp, quad_base, lane_sub);
                uchar4 q0 = uchar4(*(device const packed_uchar4 *)(bp + sub_off));
                uchar4 q1 = uchar4(*(device const packed_uchar4 *)(bp + sub_off + 4u));
                fa[c] = float4(bm_e4m3_4_scaled(q0)) * sc;
                fb[c] = float4(bm_e4m3_4_scaled(q1)) * sc;
            }
            bm_mx_accum_rows<MT, NC, SPLIT_K>(x0 + (ulong(blk) << 5u), x_rs, r0, m, fa, fb, acc);
        }
    } else if constexpr (KIND == BM_INT4_G32 && MT >= 3u) {
        uint sub_off = 2u + lane_sub * 4u;
        uint blk = blk_start + (lane >> 2u);
        constexpr uint CSTEP = ((NC & 1u) == 0u) ? 2u : 1u;
        for (; blk + 8u < blk_end; blk += 16u) {
            ulong boff0 = ulong(blk) * BB;
            ulong boff1 = ulong(blk + 8u) * BB;
            uint e0[NC], e1[NC];
            ushort2 q0[NC], q1[NC];
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                device const uchar *bp0 = wp[c] + boff0;
                device const uchar *bp1 = wp[c] + boff1;
                e0[c] = (lane_sub == 0u) ? uint(*(device const ushort *)bp0) : 0u;
                q0[c] = ushort2(*(device const packed_ushort2 *)(bp0 + sub_off));
                e1[c] = (lane_sub == 0u) ? uint(*(device const ushort *)bp1) : 0u;
                q1[c] = ushort2(*(device const packed_ushort2 *)(bp1 + sub_off));
            }
            bm_int4_accum_grp<NC, MT, CSTEP, SPLIT_K>(
                e0, q0, quad_base, x0 + (ulong(blk) << 5u), x_rs, r0, m, acc);
            bm_int4_accum_grp<NC, MT, CSTEP, SPLIT_K>(
                e1, q1, quad_base, x0 + (ulong(blk + 8u) << 5u), x_rs, r0, m, acc);
        }
        if (blk < blk_end) {
            ulong boff = ulong(blk) * BB;
            uint er[NC];
            ushort2 q[NC];
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                device const uchar *bp = wp[c] + boff;
                er[c] = (lane_sub == 0u) ? uint(*(device const ushort *)bp) : 0u;
                q[c] = ushort2(*(device const packed_ushort2 *)(bp + sub_off));
            }
            bm_int4_accum_grp<NC, MT, CSTEP, SPLIT_K>(
                er, q, quad_base, x0 + (ulong(blk) << 5u), x_rs, r0, m, acc);
        }
    } else for (uint blk = blk_start + (lane >> 2u); blk < blk_end; blk += 8u) {
        ulong boff = ulong(blk) * BB;
        ulong xoff = ulong(blk) << 5u;
        if constexpr (MT <= 2u) {
            float4 xa[MT], xb[MT];
            float off[MT];
            #pragma unroll
            for (uint r = 0u; r < MT; r++) {
                device const float *xr = x0 + ulong(r) * x_rs + xoff;
                xa[r] = *(device const float4 *)(xr);
                xb[r] = *(device const float4 *)(xr + 4u);
                off[r] = bm_mx_offset<KIND>(xa[r], xb[r]);
            }
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                if (c == 0u || col0 + c < n) {
                    device const uchar *bp = wp[c] + boff;
                    float sc = bm_mx_scale_shuf<KIND>(bp, quad_base, lane_sub);
                    half4 wa, wb;
                    bm_mx_h4<KIND>(bp, lane_sub, wa, wb);
                    float4 fa = float4(wa), fb = float4(wb);
                    #pragma unroll
                    for (uint r = 0u; r < MT; r++) {
                        float d = bm_mx_dot<KIND>(xa[r], xb[r], fa, fb, off[r]);
                        acc[c][r] = fma(sc, d, acc[c][r]);
                    }
                }
            }
        } else if constexpr (KIND != BM_INT4_G32) {
            float4 fa[NC], fb[NC];
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                device const uchar *bp = wp[c] + boff;
                float sc = bm_mx_scale_shuf<KIND>(bp, quad_base, lane_sub);
                half4 wa, wb;
                bm_mx_h4<KIND>(bp, lane_sub, wa, wb);
                fa[c] = float4(wa) * sc;
                fb[c] = float4(wb) * sc;
            }
            bm_mx_accum_rows<MT, NC, SPLIT_K>(x0 + xoff, x_rs, r0, m, fa, fb, acc);
        } else {
            float sc[NC];
            float4 fa[NC], fb[NC];
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                device const uchar *bp = wp[c] + boff;
                sc[c] = bm_mx_scale_shuf<KIND>(bp, quad_base, lane_sub);
                half4 wa, wb;
                bm_mx_h4<KIND>(bp, lane_sub, wa, wb);
                fa[c] = float4(wa);
                fb[c] = float4(wb);
            }
            device const float *xr = x0 + xoff;
            #pragma unroll
            for (uint r = 0u; r < MT; r++) {
                if (SPLIT_K || r0 + r < m) {
                    float4 xa = *(device const float4 *)(xr);
                    float4 xb = *(device const float4 *)(xr + 4u);
                    float off = bm_mx_offset<KIND>(xa, xb);
                    #pragma unroll
                    for (uint c = 0u; c < NC; c++) {
                        float d = bm_mx_dot<KIND>(xa, xb, fa[c], fb[c], off);
                        acc[c][r] = fma(sc[c], d, acc[c][r]);
                    }
                }
                xr += x_rs;
            }
        }
    }

    bm_store_acc<MT, NC, SPLIT_K>(acc, out, m, n, r0, col0, lane, tg.y, o_rs);
}

#if __METAL_VERSION__ >= 400
// Decodes eight MXFP8 weights into two bfloat4s without LUT.
static inline void bm_mx8_load8_bf4(
    device const uchar *w, ulong row, uint k_blk, uint sub, uint step_blks,
    thread bfloat4 &y0, thread bfloat4 &y1) {
    device const uchar *b = w + (row * step_blks + k_blk) * 33ull;
    float sc = as_type<float>(uint(b[0]) << 23u) * 256.0f;
    device const uchar *p = b + 1u + sub * 8u;
    uchar4 q0 = uchar4(*(device const packed_uchar4 *)(p));
    uchar4 q1 = uchar4(*(device const packed_uchar4 *)(p + 4u));
    y0 = bfloat4(float4(bm_e4m3_4_scaled(q0)) * sc);
    y1 = bfloat4(float4(bm_e4m3_4_scaled(q1)) * sc);
}

// Stages one BN x BK MXFP8 tile into bfloat SMEM.
template <uint BN, uint BK, uint SB_STRIDE, uint NSG>
static inline void bm_mx8_stage_b(
    device const uchar *w, ulong w_row_base, uint col0, uint n, uint step_blks,
    uint k0, uint tid, threadgroup bfloat dst[BN][SB_STRIDE]) {
    constexpr uint PER_ROW = BK / 8u;
    constexpr uint RSTEP = (NSG * 32u) / PER_ROW;
    uint col_idx = tid & (PER_ROW - 1u);
    uint r0 = tid / PER_ROW;
    uint blk_off = col_idx >> 2u;
    uint sub = col_idx & 3u;
    uint c = col_idx * 8u;
    uint k_blk = (k0 >> 5u) + blk_off;
    #pragma unroll
    for (uint r = r0; r < BN; r += RSTEP) {
        bfloat4 y0 = bfloat4(0.0bf), y1 = bfloat4(0.0bf);
        if (col0 + r < n) {
            bm_mx8_load8_bf4(w, w_row_base + ulong(col0 + r), k_blk, sub, step_blks, y0, y1);
        }
        *(threadgroup bfloat4 *)(&dst[r][c]) = y0;
        *(threadgroup bfloat4 *)(&dst[r][c + 4u]) = y1;
    }
}
#endif
