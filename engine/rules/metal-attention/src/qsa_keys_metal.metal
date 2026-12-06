// Native Metal parallel incremental QSA block-key pooling, RMSNorm and RoPE/mRoPE.
#pragma clang fp reassociate(off)

constant uint QK_THREADS = 128u;
constant uint QK_MAX_DIM = 512u;

static inline float qk_load_k(device const uchar *base, ulong idx, uint k_fmt) {
    if (k_fmt == 2u) {
        return kv_fp8_f4(uchar4(base[idx], 0u, 0u, 0u)).x;
    }
    if (k_fmt == 1u) {
        return as_type<float>(uint(((device const ushort *)base)[idx]) << 16u);
    }
    return ((device const float *)base)[idx];
}

static inline float qk_load_f(device const uchar *base, ulong idx, uint bf16) {
    if (bf16 != 0u) {
        return as_type<float>(uint(((device const ushort *)base)[idx]) << 16u);
    }
    return ((device const float *)base)[idx];
}

static inline ushort qk_f32_to_bf16(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16u) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}

static inline void qk_store_bk(device uchar *base, ulong idx, float v, uint bf16) {
    if (bf16 != 0u) {
        ((device ushort *)base)[idx] = qk_f32_to_bf16(v);
    } else {
        ((device float *)base)[idx] = v;
    }
}

kernel void qs_keys_inc(
    device const uchar *k_buf [[buffer(0)]],
    device const uchar *kn_buf [[buffer(1)]],
    device const uint *slots [[buffer(2)]],
    device const uint *positions [[buffer(3)]],
    device uchar *bk_buf [[buffer(4)]],
    device const uint *mrope [[buffer(5)]],
    device const uint *page_table [[buffer(6)]],
    device float *dummy_out [[buffer(7)]],
    constant float &theta [[buffer(8)]],
    constant float &eps [[buffer(9)]],
    constant uint &live_rows [[buffer(10)]],
    constant uint &live_keys [[buffer(11)]],
    constant uint &dim [[buffer(12)]],
    constant uint &compress [[buffer(13)]],
    constant uint &rotary [[buffer(14)]],
    constant uint &kept_param [[buffer(15)]],
    constant uint &page_shift [[buffer(16)]],
    constant uint &page_mask [[buffer(17)]],
    constant uint &flags [[buffer(18)]],
    constant uint &axes [[buffer(19)]],
    constant uint &s0 [[buffer(20)]],
    constant uint &s1 [[buffer(21)]],
    constant uint &s2 [[buffer(22)]],
    constant uint &mrope_stride [[buffer(23)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    (void)dummy_out;
    uint g = tg_x;
    if (g >= live_rows || dim > QK_MAX_DIM) return;
    uint pos = positions[g];
    uint b = pos / compress;
    if (b >= live_keys / compress) return;
    uint s = slots[g];

    // Skip if a later row overwrites this block.
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    bool dup = false;
    for (uint j = g + 1u + tid; j < live_rows; j += QK_THREADS) {
        if (slots[j] == s && (positions[j] / compress) == b) {
            dup = true;
            break;
        }
    }
    threadgroup uint sm_dup[4];
    uint sg_dup = simd_any(dup) ? 1u : 0u;
    if (lane == 0u) sm_dup[sg] = sg_dup;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((sm_dup[0] | sm_dup[1] | sm_dup[2] | sm_dup[3]) != 0u) return;

    uint kept_mode = flags & 3u;
    uint k_fmt = (flags >> 2u) & 3u;
    uint kn_bf16 = (flags >> 4u) & 1u;
    uint bk_bf16 = (flags >> 5u) & 1u;
    uint has_mrope = (flags >> 6u) & 1u;
    uint interleaved = (flags >> 7u) & 1u;

    uint start = b * compress;
    uint row0 = kv_kept_row(s, start, kept_mode, kept_param, page_shift, page_mask, page_table);

    threadgroup float pool[QK_MAX_DIM];
    threadgroup float sm_sc;
    threadgroup float sm_inv;
    threadgroup uint sm_mr[3];

    float up = as_type<float>(0x5F800000u);
    float dn = as_type<float>(0x1F800000u);
    float rf = float(compress);

    for (uint d = tid; d < dim; d += QK_THREADS) {
        float h0 = 0.0f, h1 = 0.0f, l0 = 0.0f, l1 = 0.0f;
        ulong idx = ulong(row0) * dim + d;
        for (uint o = 0u; o < compress; o++) {
            float v = qk_load_k(k_buf, idx, k_fmt);
            idx += dim;
            if (v > -1.0f && v < 1.0f) {
                float x = v * up;
                float t = l0 + x;
                float bb = t - l0;
                l1 = l1 + ((l0 - (t - bb)) + (x - bb));
                l0 = t;
            } else {
                float x = v * dn;
                float t = h0 + x;
                bool inf = (as_type<uint>(t) & 0x7F800000u) == 0x7F800000u;
                if (!inf) {
                    float bb = t - h0;
                    h1 = h1 + ((h0 - (t - bb)) + (x - bb));
                }
                h0 = t;
            }
        }
        pool[d] = (h0 / rf + h1 / rf) * up + (l0 / rf + l1 / rf) * dn;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float max_abs = 0.0f;
        for (uint d = 0u; d < dim; d++) {
            float m = pool[d];
            max_abs = max(max_abs, (m < 0.0f) ? -m : m);
        }
        bool fin = (as_type<uint>(max_abs) & 0x7F800000u) != 0x7F800000u;
        float sc = (fin && (max_abs > 1e10f || (max_abs > 0.0f && max_abs < 1e-10f)))
            ? max(max_abs, (eps > 0.0f) ? (eps * rsqrt(eps)) : 0.0f)
            : 1.0f;
        float sq = 0.0f;
        for (uint d = 0u; d < dim; d++) {
            float u = pool[d] / sc;
            sq += u * u;
        }
        sm_sc = sc;
        sm_inv = rsqrt(sq / float(dim) + (eps / sc) / sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float norm_sc = sm_sc;
    float inv = sm_inv;

    for (uint d = tid; d < dim; d += QK_THREADS) {
        pool[d] = (pool[d] / norm_sc) * inv * (1.0f + qk_load_f(kn_buf, d, kn_bf16));
    }

    if (has_mrope != 0u && tid < 3u && tid < axes) {
        uint mr_row = (mrope_stride == 0u) ? row0 : (s * mrope_stride + start);
        sm_mr[tid] = mrope[ulong(mr_row) * axes + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong dst_base = ulong(row0) * (dim / compress);
    uint pairs = rotary >> 1u;
    float fpos = float(start);
    for (uint j = tid; j < pairs; j += QK_THREADS) {
        uint j2 = j + pairs;
        float a = pool[j];
        float c = pool[j2];
        float ang = fpos * precise::pow(theta, -float(2u * j) / float(rotary));
        if (has_mrope != 0u) {
            uint axis = 0u;
            uint local_j = j;
            uint denom = rotary;
            if (interleaved != 0u) {
                uint rem = j % 3u;
                if (rem == 1u && j < s1 * 3u) {
                    axis = 1u;
                } else if (rem == 2u && j < s2 * 3u) {
                    axis = 2u;
                }
            } else {
                if (j < s0) {
                    denom = 2u * s0;
                } else if (j < s0 + s1) {
                    axis = 1u;
                    local_j = j - s0;
                    denom = 2u * s1;
                } else {
                    axis = 2u;
                    local_j = j - s0 - s1;
                    denom = 2u * s2;
                }
            }
            float mpos = float(sm_mr[axis]);
            ang = mpos * precise::pow(theta, -float(2u * local_j) / float(denom));
        }
        float cs = precise::cos(ang);
        float sn = precise::sin(ang);
        qk_store_bk(bk_buf, dst_base + j, a * cs - c * sn, bk_bf16);
        qk_store_bk(bk_buf, dst_base + j2, a * sn + c * cs, bk_bf16);
    }
    for (uint d = rotary + tid; d < dim; d += QK_THREADS) {
        qk_store_bk(bk_buf, dst_base + d, pool[d], bk_bf16);
    }
}
