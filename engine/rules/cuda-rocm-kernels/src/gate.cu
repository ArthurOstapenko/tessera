// Wave32 HIP fused dual-RMS concat and cross-pass gate kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 GATE_THREADS = 256u;
constexpr u32 GATE_WARPS = GATE_THREADS / 32u;
constexpr u32 GATE_MAX_REG = 16u;
constexpr u32 GATE_VEC_REG = 4u;

TESSERA_FN float gate_sum_block(float* sm, float val) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor(val, mask);
    }
    if (lane == 0u) {
        sm[warp] = val;
    }
    prim::block_sync();
    if (warp == 0u) {
        float wv = (lane < GATE_WARPS) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            wv += __shfl_xor(wv, mask);
        }
        if (lane == 0u) {
            sm[0] = wv;
        }
    }
    prim::block_sync();
    return sm[0];
}

TESSERA_FN float gate_weight_at(const u8* w, u32 idx, u32 w_bf16) {
    if (w_bf16 != 0u) {
        return prim::from_bf16(reinterpret_cast<const u16*>(w)[idx]);
    }
    return reinterpret_cast<const float*>(w)[idx];
}

TESSERA_FN float gate_eval(
    const float* h,
    const float* a,
    const float* b,
    const float* fg,
    const float* mg,
    u64 h_base,
    u64 m_base,
    u64 row_base,
    u32 idx,
    float scale_a,
    u32 mode) {
    float hv = h[h_base + idx];
    if (mode == 0u) {
        return hv + scale_a * a[row_base + idx] + b[row_base + idx];
    }
    float mv = a[m_base + idx];
    float fv = fg[row_base + idx];
    float gv = mg[row_base + idx];
    if (mode == 2u) {
        fv = tanhf(fv);
        gv = tanhf(gv);
    }
    return hv + scale_a * (hv * fv) + mv * gv;
}

TESSERA_FN float4 gate_weight4(const u8* w, u32 idx4, u32 w_bf16) {
    if (w_bf16 != 0u) {
        uint2 p = reinterpret_cast<const uint2*>(w)[idx4];
        return make_float4(
            prim::from_bf16(u16(p.x)),
            prim::from_bf16(u16(p.x >> 16u)),
            prim::from_bf16(u16(p.y)),
            prim::from_bf16(u16(p.y >> 16u)));
    }
    return reinterpret_cast<const float4*>(w)[idx4];
}

TESSERA_FN float4 gate_eval4(
    const float* h,
    const float* a,
    const float* b,
    const float* fg,
    const float* mg,
    u64 h_base,
    u64 m_base,
    u64 row_base,
    u32 idx4,
    float scale_a,
    u32 mode) {
    float4 hv = reinterpret_cast<const float4*>(h + h_base)[idx4];
    if (mode == 0u) {
        float4 av = reinterpret_cast<const float4*>(a + row_base)[idx4];
        float4 bv = reinterpret_cast<const float4*>(b + row_base)[idx4];
        return make_float4(
            hv.x + scale_a * av.x + bv.x,
            hv.y + scale_a * av.y + bv.y,
            hv.z + scale_a * av.z + bv.z,
            hv.w + scale_a * av.w + bv.w);
    }
    float4 mv = reinterpret_cast<const float4*>(a + m_base)[idx4];
    float4 fv = reinterpret_cast<const float4*>(fg + row_base)[idx4];
    float4 gv = reinterpret_cast<const float4*>(mg + row_base)[idx4];
    if (mode == 2u) {
        fv = make_float4(tanhf(fv.x), tanhf(fv.y), tanhf(fv.z), tanhf(fv.w));
        gv = make_float4(tanhf(gv.x), tanhf(gv.y), tanhf(gv.z), tanhf(gv.w));
    }
    return make_float4(
        hv.x + scale_a * (hv.x * fv.x) + mv.x * gv.x,
        hv.y + scale_a * (hv.y * fv.y) + mv.y * gv.y,
        hv.z + scale_a * (hv.z * fv.z) + mv.z * gv.z,
        hv.w + scale_a * (hv.w * fv.w) + mv.w * gv.w);
}

}  // namespace

// Fuses rms(a) and rms(b) directly into concatenated output rows.
extern "C" __global__ __launch_bounds__(256) void rocm_rms_concat_k(
    const float* a,
    const float* b,
    float* out,
    float eps_a,
    float eps_b,
    u32 rows,
    u32 w_a,
    u32 w_b,
    u32 stride_a,
    u32 off_a,
    u32 stride_b,
    u32 off_b) {
    u32 row = blockIdx.x >> 1u;
    u32 side = blockIdx.x & 1u;
    if (row >= rows) return;

    __shared__ float sm[GATE_WARPS];
    u32 tid = threadIdx.x;
    const float* src = (side == 0u) ? a : b;
    u32 w = (side == 0u) ? w_a : w_b;
    float eps = (side == 0u) ? eps_a : eps_b;
    u64 src_base = (side == 0u)
        ? (u64(row) * stride_a + off_a)
        : (u64(row) * stride_b + off_b);
    u64 out_base = u64(row) * (w_a + w_b) + ((side == 0u) ? 0u : w_a);

    float sum = 0.0f;
    bool vec4 = ((w | u32(src_base) | u32(out_base)) & 3u) == 0u;
    if (vec4 && w <= GATE_THREADS * GATE_MAX_REG) {
        u32 w4 = w >> 2u;
        const float4* src4 = reinterpret_cast<const float4*>(src + src_base);
        float4* out4 = reinterpret_cast<float4*>(out + out_base);
        float4 reg[GATE_VEC_REG];
        #pragma unroll
        for (u32 j = 0u; j < GATE_VEC_REG; j++) {
            u32 idx4 = j * GATE_THREADS + tid;
            float4 v = (idx4 < w4) ? src4[idx4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            reg[j] = v;
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(w) + eps);
        #pragma unroll
        for (u32 j = 0u; j < GATE_VEC_REG; j++) {
            u32 idx4 = j * GATE_THREADS + tid;
            if (idx4 < w4) {
                float4 v = reg[j];
                out4[idx4] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
            }
        }
    } else if (w <= GATE_THREADS * GATE_MAX_REG) {
        float reg[GATE_MAX_REG];
        #pragma unroll
        for (u32 j = 0u; j < GATE_MAX_REG; j++) {
            u32 idx = j * GATE_THREADS + tid;
            float v = (idx < w) ? src[src_base + idx] : 0.0f;
            reg[j] = v;
            sum += v * v;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(w) + eps);
        #pragma unroll
        for (u32 j = 0u; j < GATE_MAX_REG; j++) {
            u32 idx = j * GATE_THREADS + tid;
            if (idx < w) {
                out[out_base + idx] = reg[j] * inv;
            }
        }
    } else {
        for (u32 idx = tid; idx < w; idx += GATE_THREADS) {
            float v = src[src_base + idx];
            sum += v * v;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(w) + eps);
        for (u32 idx = tid; idx < w; idx += GATE_THREADS) {
            out[out_base + idx] = src[src_base + idx] * inv;
        }
    }
}

// Fuses cross-pass gate blend and trailing weighted RMS norm.
extern "C" __global__ __launch_bounds__(256) void rocm_gate_norm_k(
    const float* h,
    const float* a,
    const float* b,
    const float* fg,
    const float* mg,
    const u8* norm_w,
    float* out,
    float scale_a,
    float eps,
    u32 rows,
    u32 width,
    u32 stride_h,
    u32 off_h,
    u32 stride_m,
    u32 off_m,
    u32 mode,
    u32 w_bf16) {
    u32 row = blockIdx.x;
    if (row >= rows) return;

    __shared__ float sm[GATE_WARPS];
    u32 tid = threadIdx.x;
    u64 row_base = u64(row) * width;
    u64 h_base = u64(row) * stride_h + off_h;
    u64 m_base = u64(row) * stride_m + off_m;

    float sum = 0.0f;
    bool vec4 = ((width | u32(row_base) | u32(h_base) | u32(m_base)) & 3u) == 0u;
    if (vec4 && width <= GATE_THREADS * GATE_MAX_REG) {
        u32 w4 = width >> 2u;
        float4* out4 = reinterpret_cast<float4*>(out + row_base);
        float4 reg[GATE_VEC_REG];
        #pragma unroll
        for (u32 j = 0u; j < GATE_VEC_REG; j++) {
            u32 idx4 = j * GATE_THREADS + tid;
            float4 v = (idx4 < w4)
                ? gate_eval4(h, a, b, fg, mg, h_base, m_base, row_base, idx4, scale_a, mode)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            reg[j] = v;
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(width) + eps);
        #pragma unroll
        for (u32 j = 0u; j < GATE_VEC_REG; j++) {
            u32 idx4 = j * GATE_THREADS + tid;
            if (idx4 < w4) {
                float4 v = reg[j];
                float4 wv = gate_weight4(norm_w, idx4, w_bf16);
                out4[idx4] = make_float4(
                    v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
            }
        }
    } else if (width <= GATE_THREADS * GATE_MAX_REG) {
        float reg[GATE_MAX_REG];
        #pragma unroll
        for (u32 j = 0u; j < GATE_MAX_REG; j++) {
            u32 idx = j * GATE_THREADS + tid;
            float v = (idx < width)
                ? gate_eval(h, a, b, fg, mg, h_base, m_base, row_base, idx, scale_a, mode)
                : 0.0f;
            reg[j] = v;
            sum += v * v;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(width) + eps);
        #pragma unroll
        for (u32 j = 0u; j < GATE_MAX_REG; j++) {
            u32 idx = j * GATE_THREADS + tid;
            if (idx < width) {
                out[row_base + idx] = reg[j] * inv * gate_weight_at(norm_w, idx, w_bf16);
            }
        }
    } else {
        for (u32 idx = tid; idx < width; idx += GATE_THREADS) {
            float v = gate_eval(h, a, b, fg, mg, h_base, m_base, row_base, idx, scale_a, mode);
            sum += v * v;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(width) + eps);
        for (u32 idx = tid; idx < width; idx += GATE_THREADS) {
            float v = gate_eval(h, a, b, fg, mg, h_base, m_base, row_base, idx, scale_a, mode);
            out[row_base + idx] = v * inv * gate_weight_at(norm_w, idx, w_bf16);
        }
    }
}

// Fuses standalone cross-pass gate blend without trailing RMS norm.
extern "C" __global__ __launch_bounds__(256) void rocm_gate_blend_k(
    const float* h,
    const float* a,
    const float* b,
    const float* fg,
    const float* mg,
    float* out,
    float scale_a,
    u32 rows,
    u32 width,
    u32 stride_h,
    u32 off_h,
    u32 stride_m,
    u32 off_m,
    u32 mode) {
    u64 gid = u64(blockIdx.x) * GATE_THREADS + threadIdx.x;
    u64 total = u64(rows) * width;
    if (gid >= total) return;

    u32 row = u32(gid / width);
    u32 idx = u32(gid % width);
    u64 row_base = u64(row) * width;
    u64 h_base = u64(row) * stride_h + off_h;
    u64 m_base = u64(row) * stride_m + off_m;
    out[gid] = gate_eval(h, a, b, fg, mg, h_base, m_base, row_base, idx, scale_a, mode);
}

#endif  // defined(TESSERA_HIP)

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN float4 cuda_gate_weight4(const u8* w, u32 idx4, u32 w_bf16) {
    if (w_bf16 != 0u) {
        uint2 v = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(w) + idx4);
        return make_float4(__uint_as_float(v.x << 16u), __uint_as_float(v.x & 0xFFFF0000u),
                           __uint_as_float(v.y << 16u), __uint_as_float(v.y & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(w) + idx4);
}

TESSERA_FN u32 gate_pack_bf16(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    return u32(prim::to_bf16(lo)) | (u32(prim::to_bf16(hi)) << 16u);
#endif
}

TESSERA_FN void gate_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

TESSERA_FN float gate_tanh(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

TESSERA_FN float4 gate_load_f4_cs(const float* base, u64 off, bool aligned4) {
    const float* p = base + off;
    if (aligned4) {
#if defined(__CUDA_ARCH__)
        float4 v;
        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "l"(p));
        return v;
#else
        return *reinterpret_cast<const float4*>(p);
#endif
    }
    float2 lo = *reinterpret_cast<const float2*>(p);
    float2 hi = *reinterpret_cast<const float2*>(p + 2u);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

TESSERA_FN void gate_store_f4_cs(float* p, float4 v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
    *reinterpret_cast<float4*>(p) = v;
#endif
}

template <u32 KS>
TESSERA_FN void cuda_gate_mm_norm_body(
    const float* __restrict__ h,
    const float* __restrict__ m,
    const float* __restrict__ g,
    const u16* __restrict__ w_fg,
    const u16* __restrict__ w_mg,
    const u8* __restrict__ norm_w,
    float* __restrict__ out,
    float scale_a,
    float eps,
    u32 rows,
    u32 width,
    u32 stride_h,
    u32 off_h,
    u32 stride_m,
    u32 off_m,
    u32 w_bf16) {
    constexpr u32 RANK = KS * 16u;
    u32 row0 = blockIdx.x << 3u;
    if (row0 >= rows) return;

    __shared__ float sm_fg[2][8][132];
    __shared__ float sm_mg[2][8][132];
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 grp = lane >> 2u;
    u32 l = lane & 3u;

    u32 b_frag[KS][2];
    const float* gp = (row0 + grp < rows) ? (g + u64(row0 + grp) * RANK) : nullptr;
#pragma unroll
    for (u32 ks = 0u; ks < KS; ks++) {
        u32 k0 = (ks << 4u) + (l << 1u);
        if (gp != nullptr) {
            float2 v0 = *reinterpret_cast<const float2*>(gp + k0);
            float2 v1 = *reinterpret_cast<const float2*>(gp + k0 + 8u);
            b_frag[ks][0] = gate_pack_bf16(v0.x, v0.y);
            b_frag[ks][1] = gate_pack_bf16(v1.x, v1.y);
        } else {
            b_frag[ks][0] = 0u;
            b_frag[ks][1] = 0u;
        }
    }

    u32 my_r = warp;
    u32 my_c4 = lane << 2u;
    u32 abs_r = row0 + my_r;
    bool row_ok = abs_r < rows;
    u64 h_base = u64(abs_r) * stride_h + off_h;
    u64 m_base = u64(abs_r) * stride_m + off_m;
    u64 o_base = u64(abs_r) * width;
    bool h_aligned4 = ((stride_h | off_h) & 3u) == 0u;
    bool m_aligned4 = ((stride_m | off_m) & 3u) == 0u;
    float my_sq = 0.0f;
    u32 stage = 0u;

    for (u32 c_base = 0u; c_base < width; c_base += 128u) {
        u32 st = stage & 1u;
#pragma unroll
        for (u32 sub = 0u; sub < 2u; sub++) {
            u32 c_local = (sub << 6u) + (warp << 3u);
            u32 wn = c_base + c_local + grp;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (wn < width) {
                const u16* wf_row = w_fg + u64(wn) * RANK;
                const u16* wm_row = w_mg + u64(wn) * RANK;
#pragma unroll
                for (u32 ks = 0u; ks < KS; ks++) {
                    u32 k0 = (ks << 4u) + (l << 1u);
                    u32 a[4] = {
                        *reinterpret_cast<const u32*>(wf_row + k0),
                        *reinterpret_cast<const u32*>(wm_row + k0),
                        *reinterpret_cast<const u32*>(wf_row + k0 + 8u),
                        *reinterpret_cast<const u32*>(wm_row + k0 + 8u),
                    };
                    gate_mma_bf16(d, a, b_frag[ks]);
                }
            }
            u32 rl = l << 1u;
            sm_fg[st][rl][c_local + grp] = d[0];
            sm_fg[st][rl + 1u][c_local + grp] = d[1];
            sm_mg[st][rl][c_local + grp] = d[2];
            sm_mg[st][rl + 1u][c_local + grp] = d[3];
        }
        prim::block_sync();
        u32 col = c_base + my_c4;
        if (row_ok && col < width) {
            float4 hv = gate_load_f4_cs(h, h_base + col, h_aligned4);
            float4 mv = gate_load_f4_cs(m, m_base + col, m_aligned4);
            float4 fgv = *reinterpret_cast<const float4*>(&sm_fg[st][my_r][my_c4]);
            float4 mgv = *reinterpret_cast<const float4*>(&sm_mg[st][my_r][my_c4]);
            float4 vv;
            vv.x = hv.x + scale_a * (hv.x * gate_tanh(fgv.x)) + mv.x * gate_tanh(mgv.x);
            vv.y = hv.y + scale_a * (hv.y * gate_tanh(fgv.y)) + mv.y * gate_tanh(mgv.y);
            vv.z = hv.z + scale_a * (hv.z * gate_tanh(fgv.z)) + mv.z * gate_tanh(mgv.z);
            vv.w = hv.w + scale_a * (hv.w * gate_tanh(fgv.w)) + mv.w * gate_tanh(mgv.w);
            my_sq = fmaf(vv.w, vv.w, fmaf(vv.z, vv.z, fmaf(vv.y, vv.y, fmaf(vv.x, vv.x, my_sq))));
            *reinterpret_cast<float4*>(out + o_base + col) = vv;
        }
        stage++;
    }

#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        my_sq += __shfl_xor_sync(0xffffffffu, my_sq, off);
    }
    float sc = rsqrtf(my_sq / float(width) + eps);
    if (row_ok) {
        for (u32 col = my_c4; col < width; col += 128u) {
            float4 wv = cuda_gate_weight4(norm_w, col, w_bf16);
            float* p = out + o_base + col;
            float4 vv = *reinterpret_cast<const float4*>(p);
            gate_store_f4_cs(
                p,
                make_float4(vv.x * sc * wv.x, vv.y * sc * wv.y, vv.z * sc * wv.z, vv.w * sc * wv.w));
        }
    }
}

}  // namespace

#define CUDA_GATE_MM_NORM_ENTRY(NAME, KS)                                                      \
    extern "C" __global__ __launch_bounds__(256) void NAME(                                    \
        const float* __restrict__ h, const float* __restrict__ m, const float* __restrict__ g, \
        const u16* __restrict__ w_fg, const u16* __restrict__ w_mg,                            \
        const u8* __restrict__ norm_w, float* __restrict__ out, float scale_a, float eps,      \
        u32 rows, u32 width, u32 stride_h, u32 off_h, u32 stride_m, u32 off_m, u32 w_bf16) {   \
        cuda_gate_mm_norm_body<KS>(                                                            \
            h, m, g, w_fg, w_mg, norm_w, out, scale_a, eps, rows, width,                       \
            stride_h, off_h, stride_m, off_m, w_bf16);                                         \
    }

CUDA_GATE_MM_NORM_ENTRY(cuda_gate_mm_norm_r8_32_k, 2u)
CUDA_GATE_MM_NORM_ENTRY(cuda_gate_mm_norm_r8_64_k, 4u)
CUDA_GATE_MM_NORM_ENTRY(cuda_gate_mm_norm_r8_128_k, 8u)

#endif  // defined(TESSERA_CUDA)
