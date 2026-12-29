// Native Metal compressed group DSA indexer kernels.

constant uint GI_POOL_THREADS = 128u;
constant uint GI_SCORE_THREADS = 128u;
constant uint GI_TOPK_THREADS = 256u;
constant uint GI_STRIDE = 136u;

static inline uchar gi_f32_to_e4m3(float x) {
    uint bits = as_type<uint>(x);
    uint sign = (bits >> 24u) & 0x80u;
    uint mag = bits & 0x7fffffffu;
    uint norm = (mag + 0xc407ffffu + ((mag >> 20u) & 1u)) >> 20u;
    uint sub = as_type<uint>(fma(as_type<float>(mag), 512.0f, 8388608.0f)) - 0x4b000000u;
    uint code = select(norm, sub, mag < 0x3c800000u);
    uint over = select(0x7eu, 0x7fu, mag > 0x7f800000u);
    code = select(code, over, mag >= 0x43e00000u);
    return uchar(sign | code);
}

static inline float gi_load_f(device const uchar *p, ulong idx, uint fmt) {
    if (fmt == KV_FP8) {
        return kv_fp8_f4(uchar4(p[idx], 0u, 0u, 0u)).x;
    }
    if (fmt == KV_BF16) {
        ushort raw = *(device const ushort *)(p + (idx << 1u));
        return as_type<float>(uint(raw) << 16u);
    }
    if (fmt == KV_F16) {
        return float(*(device const half *)(p + (idx << 1u)));
    }
    return *(device const float *)(p + (idx << 2u));
}

static inline void gi_store_f(device uchar *p, ulong idx, float v, uint fmt) {
    if (fmt == KV_FP8) {
        p[idx] = gi_f32_to_e4m3(v);
    } else if (fmt == KV_BF16) {
        *(device ushort *)(p + (idx << 1u)) = kv_f32_to_bf16(v);
    } else if (fmt == KV_F16) {
        *(device half *)(p + (idx << 1u)) = half(v);
    } else {
        *(device float *)(p + (idx << 2u)) = v;
    }
}

static inline half4 gi_load4_h4(device const uchar *p, ulong elem_off, uint fmt) {
    if (fmt == KV_FP8) {
        return kv_fp8_h4(*(device const uchar4 *)(p + elem_off));
    }
    if (fmt == KV_BF16) {
        ushort4 raw = *(device const ushort4 *)(p + (elem_off << 1u));
        return half4(as_type<float4>(uint4(raw) << 16u));
    }
    if (fmt == KV_F16) {
        return *(device const half4 *)(p + (elem_off << 1u));
    }
    return half4(*(device const float4 *)(p + (elem_off << 2u)));
}

static inline uint gi_f32_order(float v) {
    uint b = as_type<uint>(isnan(v) ? -INFINITY : v);
    uint mask = ((b >> 31u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return b ^ mask;
}

static inline int gi_find_row(
    device const uint *slots,
    device const uint *positions,
    uint s,
    uint r,
    uint base_p,
    uint k,
    threadgroup const int *s_row_idx) {
    if (k < 16u) return s_row_idx[k];
    uint want = base_p + k;
    for (int j = int(r) - 1; j >= 0; j--) {
        if (slots[j] != s) continue;
        uint pj = positions[j];
        if (pj == want) return j;
        if (pj < base_p) break;
    }
    return -1;
}

static inline void gi_norm_rope_group(
    threadgroup float *s_pool,
    threadgroup float *s_sum,
    device uchar *grp,
    ulong dst,
    device const uchar *kn,
    uint tid,
    uint dim,
    uint start,
    uint rope,
    uint base_p,
    uint kn_fmt,
    uint g_fmt,
    float eps,
    float theta,
    float local_sq, bool layer_norm, uint kv_fmt) {
    float inv = 1.0f;
    float mean = 0.0f;
    bool do_norm = (eps >= 0.0f);
    if (do_norm) {
        if (layer_norm) {
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
            float sum = 0.0f;
            for (uint d = tid; d < dim; d += GI_POOL_THREADS) {
                sum += dim <= 128u ? s_pool[d] : gi_load_f(grp, dst + d, g_fmt);
            }
            float ws = simd_sum(sum);
            if ((tid & 31u) == 0u) s_sum[tid >> 5u] = ws;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / float(dim);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            local_sq = 0.0f;
            for (uint d = tid; d < dim; d += GI_POOL_THREADS) {
                float v = (dim <= 128u ? s_pool[d] : gi_load_f(grp, dst + d, g_fmt)) - mean;
                local_sq += v * v;
            }
        }
        float wsum = simd_sum(local_sq);
        if ((tid & 31u) == 0u) s_sum[tid >> 5u] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv = rsqrt((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / float(dim) + eps);
    } else if (dim <= 128u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint d = tid; d < dim; d += GI_POOL_THREADS) {
        if (d >= start && d < start + rope) continue;
        float base_v = (dim <= 128u) ? s_pool[d] : gi_load_f(grp, dst + d, g_fmt);
        float out_v = do_norm ? (layer_norm ? (base_v - mean) * inv * gi_load_f(kn, d, kn_fmt) + gi_load_f(kn, dim + d, kn_fmt) : base_v * inv * gi_load_f(kn, d, kn_fmt)) : base_v;
        if (layer_norm && kv_fmt == KV_BF16 && do_norm) out_v = as_type<float>(uint(kv_f32_to_bf16(out_v)) << 16u);
        if (do_norm || dim <= 128u) gi_store_f(grp, dst + d, out_v, g_fmt);
    }
    float gpos = float(base_p);
    uint pairs = rope >> 1u;
    for (uint pr = tid; pr < pairs; pr += GI_POOL_THREADS) {
        uint i0 = start + (pr << 1u);
        uint i1 = i0 + 1u;
        float b0 = (dim <= 128u) ? s_pool[i0] : gi_load_f(grp, dst + i0, g_fmt);
        float b1 = (dim <= 128u) ? s_pool[i1] : gi_load_f(grp, dst + i1, g_fmt);
        float x0 = do_norm ? (layer_norm ? (b0 - mean) * inv * gi_load_f(kn, i0, kn_fmt) + gi_load_f(kn, dim + i0, kn_fmt) : b0 * inv * gi_load_f(kn, i0, kn_fmt)) : b0;
        float x1 = do_norm ? (layer_norm ? (b1 - mean) * inv * gi_load_f(kn, i1, kn_fmt) + gi_load_f(kn, dim + i1, kn_fmt) : b1 * inv * gi_load_f(kn, i1, kn_fmt)) : b1;
        if (layer_norm && kv_fmt == KV_BF16 && do_norm) {
            x0 = as_type<float>(uint(kv_f32_to_bf16(x0)) << 16u);
            x1 = as_type<float>(uint(kv_f32_to_bf16(x1)) << 16u);
        }
        float ang = gpos * pow(theta, -float(pr << 1u) / float(rope));
        float cs;
        float sn = precise::sincos(ang, cs);
        gi_store_f(grp, dst + i0, x0 * cs - x1 * sn, g_fmt);
        gi_store_f(grp, dst + i1, x1 * cs + x0 * sn, g_fmt);
    }
}

kernel void gi_pool_metal(
    device const uchar *kv [[buffer(0)]],
    device const uchar *kg [[buffer(1)]],
    device const uchar *ape [[buffer(2)]],
    device const uchar *kn [[buffer(3)]],
    device const uint *slots [[buffer(4)]],
    device const uint *positions [[buffer(5)]],
    device const float *raw_in [[buffer(6)]],
    device float *raw_out [[buffer(7)]],
    device uchar *grp [[buffer(8)]],
    device const uint *page_table [[buffer(9)]],
    constant uint &mode [[buffer(10)]],
    constant uint &seqs [[buffer(11)]],
    constant uint &rows [[buffer(12)]],
    constant uint &max_groups [[buffer(13)]],
    constant uint &ratio [[buffer(14)]],
    constant uint &dim [[buffer(15)]],
    constant uint &rope [[buffer(16)]],
    constant uint &kept_param [[buffer(17)]],
    constant uint &page_shift [[buffer(18)]],
    constant uint &page_mask [[buffer(19)]],
    constant uint &flags [[buffer(20)]],
    constant float &eps [[buffer(21)]],
    constant float &theta [[buffer(22)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint kept_mode = flags & 3u;
    uint kv_fmt = (flags >> 2u) & 3u;
    uint kg_fmt = (flags >> 4u) & 3u;
    uint ape_fmt = (flags >> 6u) & 3u;
    uint kn_fmt = (flags >> 8u) & 3u;
    uint g_fmt = (flags >> 10u) & 3u;
    uint row_w = dim / ratio;
    ulong raw_elems = ulong(ratio) * 2ull * ulong(dim);

    threadgroup float s_sum[4];
    threadgroup float s_pool[128];
    threadgroup int s_row_idx[16];
    threadgroup uint s_contig;

    if (mode == 1u) {
        uint r = tg.x;
        if (r >= rows) return;
        uint p = positions[r];
        if ((p % ratio) + 1u != ratio) return;
        uint g = p / ratio;
        if (g >= max_groups) return;
        uint s = slots[r];
        if (s >= seqs) return;
        // Only the last of repeated rows writes.
        if (r + 1u < rows && slots[r + 1u] == s && positions[r + 1u] == p) return;
        if (tid == 0u) {
            uint ok = (r + 1u >= ratio) ? 1u : 0u;
            if (ok != 0u) {
                for (uint d = 1u; d < ratio; d++) {
                    if (slots[r - d] != s || positions[r - d] + d != p) {
                        ok = 0u;
                        break;
                    }
                }
            }
            s_contig = ok;
            if (ok == 0u) {
                uint lim = min(ratio - 1u, 16u);
                for (uint k = 0u; k < lim; k++) s_row_idx[k] = -1;
                uint found = 0u;
                uint base_p = g * ratio;
                for (int j = int(r) - 1; j >= 0 && found < lim; j--) {
                    if (slots[j] != s) continue;
                    uint pj = positions[j];
                    if (pj < base_p) break;
                    if (pj < p) {
                        uint k = pj - base_p;
                        if (k < lim && s_row_idx[k] < 0) {
                            s_row_idx[k] = j;
                            found++;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint krow = kv_kept_row(s, g * ratio, kept_mode, kept_param, page_shift, page_mask, page_table);
        ulong dst = ulong(krow) * ulong(row_w);
        ulong raw_slot = ulong(s) * raw_elems;
        uint start = (flags & (1u << 13u)) ? 0u : dim - rope;
        uint base_p = g * ratio;
        bool contig = (s_contig != 0u);
        float local_sq = 0.0f;
        for (uint d = tid; d < dim; d += GI_POOL_THREADS) {
            float mg = -INFINITY;
            for (uint k = 0u; k < ratio; k++) {
                float kg_v;
                if (contig) {
                    uint rk = r - (ratio - 1u - k);
                    kg_v = gi_load_f(kg, ulong(rk) * dim + d, kg_fmt);
                } else if (k + 1u == ratio) {
                    kg_v = gi_load_f(kg, ulong(r) * dim + d, kg_fmt);
                } else {
                    int rk = gi_find_row(slots, positions, s, r, base_p, k, s_row_idx);
                    kg_v = (rk >= 0) ? gi_load_f(kg, ulong(rk) * dim + d, kg_fmt)
                                     : raw_in[raw_slot + ulong(k) * 2ull * dim + dim + d];
                }
                float v = kg_v + gi_load_f(ape, ulong(k) * dim + d, ape_fmt);
                mg = max(mg, v);
            }
            float sum_e = 0.0f;
            float acc = 0.0f;
            for (uint k = 0u; k < ratio; k++) {
                float kv_v, kg_v;
                if (contig) {
                    uint rk = r - (ratio - 1u - k);
                    kv_v = gi_load_f(kv, ulong(rk) * dim + d, kv_fmt);
                    kg_v = gi_load_f(kg, ulong(rk) * dim + d, kg_fmt);
                } else if (k + 1u == ratio) {
                    kv_v = gi_load_f(kv, ulong(r) * dim + d, kv_fmt);
                    kg_v = gi_load_f(kg, ulong(r) * dim + d, kg_fmt);
                } else {
                    int rk = gi_find_row(slots, positions, s, r, base_p, k, s_row_idx);
                    if (rk >= 0) {
                        kv_v = gi_load_f(kv, ulong(rk) * dim + d, kv_fmt);
                        kg_v = gi_load_f(kg, ulong(rk) * dim + d, kg_fmt);
                    } else {
                        ulong kb = raw_slot + ulong(k) * 2ull * dim;
                        kv_v = raw_in[kb + d];
                        kg_v = raw_in[kb + dim + d];
                    }
                }
                float e = exp(kg_v + gi_load_f(ape, ulong(k) * dim + d, ape_fmt) - mg);
                sum_e += e;
                acc += e * kv_v;
            }
            float pooled = acc / sum_e;
            if ((flags & (1u << 12u)) && kv_fmt == KV_BF16) pooled = as_type<float>(uint(kv_f32_to_bf16(pooled)) << 16u);
            if (dim <= 128u) s_pool[d] = pooled;
            else gi_store_f(grp, dst + d, pooled, g_fmt);
            local_sq += pooled * pooled;
        }
        gi_norm_rope_group(
            s_pool, s_sum, grp, dst, kn, tid, dim, start, rope, base_p, kn_fmt, g_fmt, eps, theta,
            local_sq, (flags & (1u << 12u)) != 0u, kv_fmt);
        return;
    }

    uint s = tg.x;
    if (s >= seqs) return;
    ulong raw_slot = ulong(s) * raw_elems;
    if (raw_out != raw_in) {
        for (ulong i = tid; i < raw_elems; i += GI_POOL_THREADS) {
            raw_out[raw_slot + i] = raw_in[raw_slot + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (mode == 2u) {
        if (ratio <= 64u) {
            ulong seen = 0ull;
            uint left = ratio;
            for (int r = int(rows) - 1; r >= 0 && left > 0u; r--) {
                if (slots[r] != s) continue;
                if (uint(r) + 1u < rows && slots[r + 1] == s && positions[r + 1] == positions[r]) continue;
                uint sub = positions[r] % ratio;
                ulong bit = 1ull << sub;
                if ((seen & bit) != 0ull) continue;
                seen |= bit;
                left--;
                ulong rbase = raw_slot + ulong(sub) * 2ull * ulong(dim);
                ulong src = ulong(r) * ulong(dim);
                for (uint d = tid; d < dim; d += GI_POOL_THREADS) {
                    raw_out[rbase + d] = gi_load_f(kv, src + d, kv_fmt);
                    raw_out[rbase + dim + d] = gi_load_f(kg, src + d, kg_fmt);
                }
            }
        } else {
            for (uint r = 0u; r < rows; r++) {
                if (slots[r] != s) continue;
                if (r + 1u < rows && slots[r + 1u] == s && positions[r + 1u] == positions[r]) continue;
                uint sub = positions[r] % ratio;
                ulong rbase = raw_slot + ulong(sub) * 2ull * ulong(dim);
                ulong src = ulong(r) * ulong(dim);
                for (uint d = tid; d < dim; d += GI_POOL_THREADS) {
                    raw_out[rbase + d] = gi_load_f(kv, src + d, kv_fmt);
                    raw_out[rbase + dim + d] = gi_load_f(kg, src + d, kg_fmt);
                }
            }
        }
        return;
    }

    uint start = (flags & (1u << 13u)) ? 0u : dim - rope;
    for (uint r = 0u; r < rows; r++) {
        if (slots[r] != s) continue;
        if (r + 1u < rows && slots[r + 1u] == s && positions[r + 1u] == positions[r]) continue;
        uint p = positions[r];
        uint sub = p % ratio;
        ulong rbase = raw_slot + ulong(sub) * 2ull * ulong(dim);
        ulong src = ulong(r) * ulong(dim);
        for (uint d = tid; d < dim; d += GI_POOL_THREADS) {
            raw_out[rbase + d] = gi_load_f(kv, src + d, kv_fmt);
            raw_out[rbase + dim + d] = gi_load_f(kg, src + d, kg_fmt);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g = p / ratio;
        if (sub + 1u == ratio && g < max_groups) {
            uint krow = kv_kept_row(s, g * ratio, kept_mode, kept_param, page_shift, page_mask, page_table);
            ulong dst = ulong(krow) * ulong(row_w);
            float local_sq = 0.0f;
            for (uint d = tid; d < dim; d += GI_POOL_THREADS) {
                float mg = -INFINITY;
                for (uint k = 0u; k < ratio; k++) {
                    ulong kb = raw_slot + ulong(k) * 2ull * ulong(dim);
                    float v = raw_out[kb + dim + d] + gi_load_f(ape, ulong(k) * dim + d, ape_fmt);
                    mg = max(mg, v);
                }
                float sum_e = 0.0f;
                float acc = 0.0f;
                for (uint k = 0u; k < ratio; k++) {
                    ulong kb = raw_slot + ulong(k) * 2ull * ulong(dim);
                    float e = exp(raw_out[kb + dim + d] + gi_load_f(ape, ulong(k) * dim + d, ape_fmt) - mg);
                    sum_e += e;
                    acc += e * raw_out[kb + d];
                }
                float pooled = acc / sum_e;
            if ((flags & (1u << 12u)) && kv_fmt == KV_BF16) pooled = as_type<float>(uint(kv_f32_to_bf16(pooled)) << 16u);
                if (dim <= 128u) s_pool[d] = pooled;
                else gi_store_f(grp, dst + d, pooled, g_fmt);
                local_sq += pooled * pooled;
            }
            gi_norm_rope_group(
                s_pool, s_sum, grp, dst, kn, tid, dim, start, rope, g * ratio, kn_fmt, g_fmt, eps,
                theta, local_sq, (flags & (1u << 12u)) != 0u, kv_fmt);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct GiMmaSmem {
    half qk[48u * GI_STRIDE];
    float w[32];
};

struct GiTopkSmem {
    atomic_uint hist[256];
    uint s_prefix;
    uint s_rem;
    uint s_scan[2][8];
};

static inline void gi_load_k_tile(
    device const uchar *grp,
    threadgroup half *dst,
    uint slot,
    uint ratio,
    uint kept_mode,
    uint kept_param,
    uint page_shift,
    uint page_mask,
    device const uint *page_table,
    uint j0,
    uint lim,
    uint bk,
    uint tid,
    uint g_fmt) {
    uint row_w = 128u / ratio;
    uint tot = bk * 32u;
    for (uint idx = tid; idx < tot; idx += GI_SCORE_THREADS) {
        uint kr = idx >> 5u;
        uint q4 = idx & 31u;
        uint g = j0 + kr;
        half4 kv = half4(0.0h);
        if (g < lim) {
            uint krow = kv_kept_row(slot, g * ratio, kept_mode, kept_param, page_shift, page_mask, page_table);
            ulong off = ulong(krow) * ulong(row_w) + ulong(q4) * 4ull;
            kv = gi_load4_h4(grp, off, g_fmt);
        }
        *(threadgroup half4 *)(dst + kr * GI_STRIDE + q4 * 4u) = kv;
    }
}

static inline void gi_mma_score_tile(
    threadgroup const half *q_base,
    threadgroup const half *k_base,
    threadgroup const float *w_base,
    device float *scores,
    ulong out_row,
    uint j0,
    uint lim,
    uint tile_row,
    uint tile_col,
    bool accum) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint h0 = 0u; h0 < 16u; h0 += 8u) {
        simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0u; d < 128u; d += 8u) {
            simdgroup_half8x8 qa, kb;
            simdgroup_load(qa, q_base + h0 * GI_STRIDE + d, GI_STRIDE);
            simdgroup_load(kb, k_base + d, GI_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s, qa, kb, s);
        }
        float wh = w_base[h0 + tile_row];
        acc0 += max(s.thread_elements()[0], 0.0f) * wh;
        acc1 += max(s.thread_elements()[1], 0.0f) * wh;
    }
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc0 += simd_shuffle_xor(acc0, 4u);
    acc0 += simd_shuffle_xor(acc0, 16u);
    acc1 += simd_shuffle_xor(acc1, 2u);
    acc1 += simd_shuffle_xor(acc1, 4u);
    acc1 += simd_shuffle_xor(acc1, 16u);
    if (tile_row == 0u) {
        uint k0 = j0 + tile_col;
        uint k1 = k0 + 1u;
        if (k0 < lim) {
            if (accum) scores[out_row + k0] += acc0;
            else scores[out_row + k0] = acc0;
        }
        if (k1 < lim) {
            if (accum) scores[out_row + k1] += acc1;
            else scores[out_row + k1] = acc1;
        }
    }
}

static inline uint gi_complete(uint pos, uint ratio, uint maximum, uint flags) {
    return min((pos + ((flags >> 8u) & 1u)) / ratio, maximum);
}

static inline bool gi_sparse(uint complete, uint budget, uint flags) {
    return (flags & (1u << 8u)) ? complete > budget : complete >= budget;
}

struct GiBatchCfg {
    uint m0;
    uint nm;
    uint max_groups;
    uint ratio;
    uint heads;
    uint dim;
    uint group_topk;
    uint cand_topk;
    uint tile_groups;
    uint kept_param;
    uint page_shift;
    uint page_mask;
    uint flags;
};

static inline void gi_load_qw_tile(
    device const uchar *q,
    device const uchar *hw,
    threadgroup half *q_dst,
    threadgroup float *w_dst,
    uint m_base,
    uint n_rows,
    uint hc,
    uint heads,
    uint q_fmt,
    uint hw_fmt,
    uint tid) {
    uint nw = n_rows * 16u;
    if (tid < nw) {
        w_dst[tid] = gi_load_f(hw, ulong(m_base + (tid >> 4u)) * heads + hc + (tid & 15u), hw_fmt);
    }
    uint total = n_rows * 512u;
    for (uint idx = tid; idx < total; idx += GI_SCORE_THREADS) {
        uint ridx = idx >> 9u;
        uint rem = idx & 511u;
        uint h = rem >> 5u;
        uint q4 = rem & 31u;
        ulong qoff = (ulong(m_base + ridx) * heads + hc + h) * 128ull + ulong(q4) * 4ull;
        *(threadgroup half4 *)(q_dst + (ridx * 16u + h) * GI_STRIDE + q4 * 4u) =
            gi_load4_h4(q, qoff, q_fmt);
    }
}

static inline void gi_score_mma_body(
    device const uchar *q,
    device const uchar *hw,
    device const uchar *grp,
    device const uint *slots,
    device const uint *positions,
    device float *scores,
    device const uint *page_table,
    GiBatchCfg c,
    uint3 tg,
    uint tid,
    threadgroup GiMmaSmem &sm) {
    uint kept_mode = c.flags & 3u;
    uint q_fmt = (c.flags >> 2u) & 3u;
    uint hw_fmt = (c.flags >> 4u) & 3u;
    uint g_fmt = (c.flags >> 6u) & 3u;

    uint r0 = tg.y * 2u;
    uint j_begin = tg.x * c.tile_groups;
    uint j_end = min(j_begin + c.tile_groups, c.max_groups);
    if (r0 >= c.nm || j_begin >= j_end) return;

    uint nr = min(c.nm - r0, 2u);
    uint m_a = c.m0 + r0;
    uint cg_a = gi_complete(positions[m_a], c.ratio, c.max_groups, c.flags);
    uint comp_a = (gi_sparse(cg_a, c.group_topk, c.flags)) ? cg_a : 0u;
    uint slot_a = slots[m_a];
    uint comp_b = 0u;
    uint slot_b = slot_a;
    if (nr > 1u) {
        uint m_b = m_a + 1u;
        uint cg_b = gi_complete(positions[m_b], c.ratio, c.max_groups, c.flags);
        comp_b = (gi_sparse(cg_b, c.group_topk, c.flags)) ? cg_b : 0u;
        slot_b = slots[m_b];
    }
    uint max_comp = max(comp_a, comp_b);
    if (!gi_sparse(max_comp, c.group_topk, c.flags) || j_begin >= max_comp) return;

    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint tile_row = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint tile_col = (((lane >> 2u) & 2u) << 1u) + ((lane & 1u) << 1u);

    bool shared_k = (nr == 2u && slot_a == slot_b && gi_sparse(comp_a, c.group_topk, c.flags) && gi_sparse(comp_b, c.group_topk, c.flags));
    uint passes = shared_k ? 1u : nr;
    uint n_rows = shared_k ? 2u : 1u;
    uint bk = shared_k ? 16u : 32u;
    threadgroup half *k_s = sm.qk + (n_rows * 16u) * GI_STRIDE;

    for (uint pass = 0u; pass < passes; pass++) {
        uint comp = shared_k ? max_comp : ((pass == 0u) ? comp_a : comp_b);
        if (!gi_sparse(comp, c.group_topk, c.flags) || j_begin >= comp) continue;
        uint m_base = m_a + pass;
        uint slot = shared_k ? slot_a : ((pass == 0u) ? slot_a : slot_b);
        uint j_lim = min(comp, j_end);
        uint ri = shared_k ? (simd >> 1u) : 0u;
        uint k_sub = shared_k ? (simd & 1u) : simd;
        uint my_comp = shared_k ? ((ri == 0u) ? comp_a : comp_b) : comp;
        uint my_lm = r0 + (shared_k ? ri : pass);
        uint my_lim = min(my_comp, j_end);
        threadgroup half *my_q = sm.qk + (ri * 16u) * GI_STRIDE;
        threadgroup float *my_w = sm.w + ri * 16u;
        for (uint hc = 0u; hc < c.heads; hc += 16u) {
            gi_load_qw_tile(q, hw, sm.qk, sm.w, m_base, n_rows, hc, c.heads, q_fmt, hw_fmt, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j0 = j_begin; j0 < j_lim; j0 += bk) {
                gi_load_k_tile(
                    grp, k_s, slot, c.ratio, kept_mode, c.kept_param, c.page_shift, c.page_mask,
                    page_table, j0, j_lim, bk, tid, g_fmt);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint gj = j0 + k_sub * 8u;
                if (gj < my_lim) {
                    gi_mma_score_tile(
                        my_q, k_s + k_sub * 8u * GI_STRIDE, my_w, scores,
                        ulong(my_lm) * c.max_groups, gj, my_lim, tile_row, tile_col, hc > 0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

static inline void gi_score_gen_body(
    device const uchar *q,
    device const uchar *hw,
    device const uchar *grp,
    device const uint *slots,
    device const uint *positions,
    device float *scores,
    device const uint *page_table,
    GiBatchCfg c,
    uint3 tg,
    uint tid) {
    uint lm = tg.y;
    if (lm >= c.nm) return;
    uint m = c.m0 + lm;
    uint complete = gi_complete(positions[m], c.ratio, c.max_groups, c.flags);
    if (!gi_sparse(complete, c.group_topk, c.flags)) return;
    uint g = tg.x * GI_SCORE_THREADS + tid;
    if (g >= complete) return;
    uint kept_mode = c.flags & 3u;
    uint q_fmt = (c.flags >> 2u) & 3u;
    uint hw_fmt = (c.flags >> 4u) & 3u;
    uint g_fmt = (c.flags >> 6u) & 3u;
    uint slot = slots[m];
    uint row_w = c.dim / c.ratio;
    uint krow = kv_kept_row(slot, g * c.ratio, kept_mode, c.kept_param, c.page_shift, c.page_mask, page_table);
    ulong goff = ulong(krow) * ulong(row_w);
    ulong qbase = ulong(m) * ulong(c.heads) * ulong(c.dim);
    ulong hwbase = ulong(m) * ulong(c.heads);
    float total = 0.0f;
    for (uint h = 0u; h < c.heads; h++) {
        ulong qh = qbase + ulong(h) * ulong(c.dim);
        float dot = 0.0f;
        for (uint d = 0u; d < c.dim; d++) {
            dot += gi_load_f(q, qh + d, q_fmt) * gi_load_f(grp, goff + d, g_fmt);
        }
        if (dot > 0.0f) total += gi_load_f(hw, hwbase + h, hw_fmt) * dot;
    }
    scores[ulong(lm) * c.max_groups + g] = total;
}

static inline void gi_topk_body(
    device const float *scores,
    device const uint *positions,
    device uint *out,
    uint m0,
    uint nm,
    uint max_groups,
    uint ratio,
    uint group_topk,
    uint cand_topk,
    uint flags,
    uint3 tg,
    uint tid,
    threadgroup GiTopkSmem &sm) {
    uint lm = tg.x;
    if (lm >= nm) return;
    uint m = m0 + lm;
    uint cur_g = positions[m] / ratio;
    uint complete = gi_complete(positions[m], ratio, max_groups, flags);
    bool include_complete_cur = (flags & (1u << 8u)) != 0u;
    uint tail = include_complete_cur ? (positions[m] + 1u) % ratio : ratio;
    device uint *dst = out + ulong(m) * ulong(cand_topk);
    for (uint i = tid; i < cand_topk; i += GI_TOPK_THREADS) dst[i] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!gi_sparse(complete, group_topk, flags)) {
        uint total_g = complete + (tail != 0u);
        for (uint i = tid; i < total_g; i += GI_TOPK_THREADS) {
            uint g = (i < complete) ? i : cur_g;
            uint base = i * ratio;
            for (uint sub = 0u; sub < (i < complete ? ratio : tail); sub++) {
                if (base + sub < cand_topk) dst[base + sub] = g * ratio + sub;
            }
        }
        return;
    }
    uint take = include_complete_cur ? group_topk : (group_topk > 1u) ? (group_topk - 1u) : 0u;
    device const float *sc = scores + ulong(lm) * ulong(max_groups);
    if (tid == 0u) {
        sm.s_prefix = 0u;
        sm.s_rem = take;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    for (uint pass = 0u; pass < 4u; pass++) {
        uint shift = 24u - pass * 8u;
        uint mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        atomic_store_explicit(&sm.hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pref = sm.s_prefix;
        for (uint g0 = 0u; g0 < complete; g0 += GI_TOPK_THREADS) {
            uint g = g0 + tid;
            bool in_b = false;
            uint b = 0u;
            if (g < complete) {
                uint k = gi_f32_order(sc[g]);
                in_b = ((k & mask) == pref);
                b = (k >> shift) & 0xFFu;
            }
            uint b0 = simd_broadcast_first(b);
            if (simd_all(in_b && b == b0)) {
                if (lane == 0u) atomic_fetch_add_explicit(&sm.hist[b0], 32u, memory_order_relaxed);
            } else if (in_b) {
                atomic_fetch_add_explicit(&sm.hist[b], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint rem = sm.s_rem;
            for (int b = 255; b >= 0; b--) {
                uint c = atomic_load_explicit(&sm.hist[b], memory_order_relaxed);
                if (rem <= c) {
                    sm.s_prefix = pref | (uint(b) << shift);
                    sm.s_rem = rem;
                    break;
                }
                rem -= c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint thr = sm.s_prefix;
    uint cnt = 0u;
    uint step = 0u;
    for (uint pass = 0u; pass < 2u && cnt < take; pass++) {
        for (uint g0 = 0u; g0 < complete && cnt < take; g0 += GI_TOPK_THREADS, step++) {
            uint buf = step & 1u;
            uint g = g0 + tid;
            uint ord = (g < complete) ? gi_f32_order(sc[g]) : 0u;
            uint hit = (g < complete && (pass == 0u ? ord > thr : ord == thr)) ? 1u : 0u;
            uint w_off = simd_prefix_exclusive_sum(hit);
            uint w_tot = simd_sum(hit);
            if (lane == 0u) sm.s_scan[buf][warp] = w_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tile_tot = 0u;
            for (uint w = 0u; w < 8u; w++) tile_tot += sm.s_scan[buf][w];
            if (tile_tot == 0u) continue;
            uint w_base = 0u;
            for (uint w = 0u; w < warp; w++) w_base += sm.s_scan[buf][w];
            if (hit != 0u) {
                uint slot_i = cnt + w_base + w_off;
                if (slot_i < take) {
                    uint base = slot_i * ratio;
                    for (uint sub = 0u; sub < ratio; sub++) {
                        if (base + sub < cand_topk) dst[base + sub] = g * ratio + sub;
                    }
                }
            }
            cnt += tile_tot;
        }
    }
    if (tid == 0u) {
        uint base = min(cnt, take) * ratio;
        for (uint sub = 0u; sub < tail; sub++) {
            if (base + sub < cand_topk) dst[base + sub] = cur_g * ratio + sub;
        }
    }
}

#define GI_BATCH_KERNEL(NAME, SM_TYPE, SCORE_FN)                                                   \
    kernel void NAME(                                                                              \
        device const uchar *q [[buffer(0)]],                                                       \
        device const uchar *hw [[buffer(1)]],                                                      \
        device const uchar *grp [[buffer(2)]],                                                     \
        device const uint *slots [[buffer(3)]],                                                    \
        device const uint *positions [[buffer(4)]],                                                \
        device float *scores [[buffer(5)]],                                                        \
        device uint *out [[buffer(6)]],                                                            \
        device const uint *page_table [[buffer(7)]],                                               \
        constant uint &mode [[buffer(8)]],                                                         \
        constant uint &m0 [[buffer(9)]],                                                           \
        constant uint &nm [[buffer(10)]],                                                          \
        constant uint &max_groups [[buffer(11)]],                                                  \
        constant uint &ratio [[buffer(12)]],                                                       \
        constant uint &heads [[buffer(13)]],                                                       \
        constant uint &dim [[buffer(14)]],                                                         \
        constant uint &group_topk [[buffer(15)]],                                                  \
        constant uint &cand_topk [[buffer(16)]],                                                   \
        constant uint &tile_groups [[buffer(17)]],                                                 \
        constant uint &kept_param [[buffer(18)]],                                                  \
        constant uint &page_shift [[buffer(19)]],                                                  \
        constant uint &page_mask [[buffer(20)]],                                                   \
        constant uint &flags [[buffer(21)]],                                                       \
        uint3 tg [[threadgroup_position_in_grid]],                                                 \
        uint tid [[thread_index_in_threadgroup]]) {                                                \
        threadgroup union {                                                                        \
            SM_TYPE score;                                                                         \
            GiTopkSmem topk;                                                                       \
        } sm;                                                                                      \
        GiBatchCfg cfg = {                                                                         \
            m0, nm, max_groups, ratio, heads, dim, group_topk, cand_topk,                          \
            tile_groups, kept_param, page_shift, page_mask, flags                                  \
        };                                                                                         \
        if (mode == 0u) {                                                                          \
            SCORE_FN(q, hw, grp, slots, positions, scores, page_table, cfg, tg, tid, sm.score);    \
        } else if (mode == 1u) {                                                                   \
            gi_score_gen_body(q, hw, grp, slots, positions, scores, page_table, cfg, tg, tid);     \
        } else {                                                                                   \
            gi_topk_body(                                                                          \
                scores, positions, out, m0, nm, max_groups, ratio, group_topk, cand_topk, flags, tg, tid, \
                sm.topk);                                                                          \
        }                                                                                          \
    }

GI_BATCH_KERNEL(gi_batch_metal, GiMmaSmem, gi_score_mma_body)
