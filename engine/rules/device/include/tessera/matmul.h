// Async copy, bias, epilogue and swizzle helpers for matmul tiles.

#ifndef TESSERA_CAP_MATMUL
#error "import <tessera/1/matmul>"
#endif

#ifndef TESSERA_MATMUL_H
#define TESSERA_MATMUL_H

namespace tessera {
namespace matmul {

#if defined(TESSERA_CUDA)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
TESSERA_FN void cp16(void* smem, const void* gmem, bool pred) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    if (pred) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem));
    else *reinterpret_cast<uint4*>(smem) = make_uint4(0u, 0u, 0u, 0u);
}
// CUDA 13 ptxas miscompiles L2::cache_hint LDGSTS on sm_90+.
#if __CUDA_ARCH__ < 900
TESSERA_FN u64 evict_pol() {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
TESSERA_FN void cp16_evict(void* smem, const void* gmem, bool pred, u64 pol) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    if (pred) {
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                     :: "r"(dst), "l"(gmem), "l"(pol));
    } else {
        *reinterpret_cast<uint4*>(smem) = make_uint4(0u, 0u, 0u, 0u);
    }
}
#else
TESSERA_FN u64 evict_pol() { return 0ull; }
TESSERA_FN void cp16_evict(void* smem, const void* gmem, bool pred, u64) { cp16(smem, gmem, pred); }
#endif
TESSERA_FN void cp8(void* smem, const void* gmem, bool pred) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    if (pred) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(dst), "l"(gmem));
    else *reinterpret_cast<uint2*>(smem) = make_uint2(0u, 0u);
}
TESSERA_FN void cp16_bf16(void* smem, const void* gmem, bool pred) { cp16(smem, gmem, pred); }
TESSERA_FN void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
TESSERA_FN void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
TESSERA_FN void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
#else
TESSERA_FN u64 evict_pol() { return 0ull; }
TESSERA_FN void cp16(void* smem, const void* gmem, bool pred) {
    *reinterpret_cast<uint4*>(smem) = pred ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0u, 0u, 0u, 0u);
}
TESSERA_FN void cp16_evict(void* smem, const void* gmem, bool pred, u64) { cp16(smem, gmem, pred); }
TESSERA_FN void cp8(void* smem, const void* gmem, bool pred) {
    *reinterpret_cast<uint2*>(smem) = pred ? *reinterpret_cast<const uint2*>(gmem) : make_uint2(0u, 0u);
}
TESSERA_FN void cp16_bf16(void* smem, const void* gmem, bool pred) {
    uint4 v = pred ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(smem) = make_uint4(
        mma::bf16x2_to_f16x2(v.x), mma::bf16x2_to_f16x2(v.y),
        mma::bf16x2_to_f16x2(v.z), mma::bf16x2_to_f16x2(v.w));
}
TESSERA_FN void cp_commit() {}
TESSERA_FN void cp_wait1() {}
TESSERA_FN void cp_wait0() {}
#endif

TESSERA_FN float load_b1(const u8* p, u32 col, bool bf16) {
    return bf16 ? __uint_as_float(u32(reinterpret_cast<const u16*>(p)[col]) << 16u)
                : reinterpret_cast<const float*>(p)[col];
}
TESSERA_FN void load_b4(const u8* p, u32 col, bool bf16, float b[4]) {
    if (bf16) {
        uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + col);
        b[0] = __uint_as_float(w.x << 16u); b[1] = __uint_as_float(w.x & 0xFFFF0000u);
        b[2] = __uint_as_float(w.y << 16u); b[3] = __uint_as_float(w.y & 0xFFFF0000u);
    } else {
        mma::load4(reinterpret_cast<const float*>(p) + col, b);
    }
}

// Without `ALL_CODES`, `mode` is plain and skips GELU and bias-add.
template <bool ALL_CODES = true>
TESSERA_FN float epilogue(float v, const mma::o_t* other, u64 off,
                                                    u32 col, u32 mode, const u8* bias_p = nullptr) {
    u32 code = ALL_CODES ? epi::code(mode) : mode;
    if (!ALL_CODES && code >= EPI_GELU_TANH && code <= EPI_BIAS_ADD) return v;
    if (code == EPI_BIAS_ADD) v = v + load_b1(bias_p, col, epi::bias_bf16(mode));
    float o = 0.0f;
    if (epi::per_out(code)) o = mma::load_o(other, off);
    else if (epi::per_col(code)) o = mma::load_o(other, col);
    return epi::apply(v, code, o);
}

// Bias and residual add before `v` for EPI_BIAS_ADD.
TESSERA_FN void apply_epi4(const mma::o_t* other, u64 off,
                                                     const float b[4], float v[4], u32 mode) {
    u32 code = epi::code(mode);
    float o[4] = {b[0], b[1], b[2], b[3]};
    if (epi::per_out(code)) {
        mma::load_o4(other + off, o);
        if (code == EPI_BIAS_ADD) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) o[i] = b[i] + o[i];
        }
    }
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] = epi::apply(v[i], code, o[i]);
}

TESSERA_FN void swizzle(u32 nb, u32 mb, u32 ob_in, u32 by_in, u32& bx,
                                                  u32& by, u32 sw = 8u) {
    u32 lin = by_in * nb + ob_in, grp_sz = sw * mb;
    u32 gid = lin / grp_sz, rem = lin - gid * grp_sz;
    u32 first_n = gid * sw, width = min(sw, nb - first_n);
    by = rem / width;
    bx = first_n + (rem - by * width);
}

template <u32 KS> TESSERA_FN u32 swiz(u32 r, u32 c) {
    return (c ^ (KS == 32u ? (r & 7u) : ((r >> 1u) & 3u))) << 2u;
}

TESSERA_FN void mma_half(float d[4], const u32 a[4], const u32 b[2]) {
#if defined(W_F16)
    mma::mma_m16n8k16(d, a, b);
#else
    mma::mma_staged_m16n8k16(d, a, b);
#endif
}

TESSERA_FN uint4 pk8_f32(float4 a, float4 b) {
#if defined(W_F16)
    return make_uint4(mma::f32x2_to_f16x2(a.x, a.y), mma::f32x2_to_f16x2(a.z, a.w),
                      mma::f32x2_to_f16x2(b.x, b.y), mma::f32x2_to_f16x2(b.z, b.w));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return make_uint4(mma::f32x2_to_bf16x2(a.x, a.y), mma::f32x2_to_bf16x2(a.z, a.w),
                      mma::f32x2_to_bf16x2(b.x, b.y), mma::f32x2_to_bf16x2(b.z, b.w));
#else
    return make_uint4(prim::to_fp16x2(a.x, a.y), prim::to_fp16x2(a.z, a.w),
                      prim::to_fp16x2(b.x, b.y), prim::to_fp16x2(b.z, b.w));
#endif
}

template <u32 KS_N, u32 NI, u32 KS, typename Acc>
TESSERA_FN void mma_stage(
    const u32 (*sx)[KS], const u32 (*sw)[KS], u32 mb, u32 nb, u32 lane, Acc& acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    mma::sm70_swiz_mma<KS_N, NI, KS>(sx, sw, mb, nb, lane, acc);
#else
    u32 lar = lane & 15u, lah = lane >> 4u, lbr = (lah << 3u) | (lane & 7u), lbh = (lane >> 3u) & 1u;
#pragma unroll
    for (u32 k = 0u; k < KS_N; k++) {
        u32 b[4][2];
#pragma unroll
        for (u32 q = 0u; q < 2u; q++) {
            u32 br = mb + (q << 4u) + lbr, t[4];
            mma::ldmatrix_x4(t, &sx[br][swiz<KS>(br, (k << 1u) | lbh)]);
            b[q << 1u][0] = t[0]; b[q << 1u][1] = t[1]; b[(q << 1u) + 1u][0] = t[2]; b[(q << 1u) + 1u][1] = t[3];
        }
#pragma unroll
        for (u32 ni = 0u; ni < NI; ni++) {
            u32 ar = nb + (ni << 4u) + lar, a[4];
            mma::ldmatrix_x4(a, &sw[ar][swiz<KS>(ar, (k << 1u) | lah)]);
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) mma_half(acc[ni][mi], a, b[mi]);
        }
    }
#endif
}

template <u32 NI, u32 OS>
TESSERA_FN void stage_out(
    float (&sm)[64][OS], const float acc[NI][4][4], u32 ro, u32 nb, u32 lane) {
    u32 g = lane >> 2u, t = lane & 3u;
#pragma unroll
    for (u32 ni = 0u; ni < NI; ni++) {
        u32 c0 = nb + (ni << 4u) + g, c1 = c0 + 8u;
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            u32 r = ro + (mi << 3u) + (t << 1u);
            sm[r][c0] = acc[ni][mi][0]; sm[r][c1] = acc[ni][mi][2];
            sm[r + 1u][c0] = acc[ni][mi][1]; sm[r + 1u][c1] = acc[ni][mi][3];
        }
    }
}

template <u32 SH, u32 OS, bool SPLIT, bool STORE_CS = true>
TESSERA_FN void drain_out(
    const float (&sm)[64][OS], const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 br, u32 n0, u32 m, u32 n, u32 mode, u32 p, u32 tid) {
    u32 sr = tid >> SH, sc4 = (tid & ((1u << SH) - 1u)) << 2u, col = n0 + sc4;
    bool vec4 = (n & 3u) == 0u;
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += (256u >> SH)) {
        u32 row = br + sr + dr;
        if (row >= m || col >= n) continue;
        float4 v = *reinterpret_cast<const float4*>(&sm[sr + dr][sc4]);
        float vals[4] = {v.x, v.y, v.z, v.w};
        u64 off = u64(SPLIT ? (p * m + row) : row) * n + col;
        if (vec4 && col + 3u < n) {
#if defined(MM_ROW_SCALE_ADD)
            if (!SPLIT) {
                float s = load_b1(bias_p, row, epi::bias_bf16(mode)), o[4];
                mma::load_o4(other + off, o);
                for (u32 j = 0u; j < 4u; j++) vals[j] = vals[j] * s + o[j];
            }
#else
            if (!SPLIT && mode != 0u) {
                u32 code = epi::code(mode); float b[4] = {0, 0, 0, 0};
                if (code == EPI_BIAS_ADD) load_b4(bias_p, col, epi::bias_bf16(mode), b);
                else if (epi::per_col(code)) mma::load_o4(other + col, b);
                apply_epi4(other, off, b, vals, mode);
            }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (STORE_CS) {
#if defined(Y_BF16)
                u32 lo = mma::f32x2_to_bf16x2(vals[0], vals[1]), hi = mma::f32x2_to_bf16x2(vals[2], vals[3]);
                asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(out + off), "r"(lo), "r"(hi));
#else
                asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(out + off), "f"(vals[0]), "f"(vals[1]), "f"(vals[2]), "f"(vals[3]));
#endif
            } else {
                mma::store_y4(out + off, make_float4(vals[0], vals[1], vals[2], vals[3]));
            }
#else
            mma::store_y4(out + off, make_float4(vals[0], vals[1], vals[2], vals[3]));
#endif
        } else {
#if defined(MM_ROW_SCALE_ADD)
            float s = SPLIT ? 1.0f : load_b1(bias_p, row, epi::bias_bf16(mode));
            for (u32 j = 0u; j < 4u; j++) if (col + j < n) mma::store_y(out, off + j, SPLIT ? vals[j] : (vals[j] * s + mma::load_o(other, off + j)));
#else
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) if (col + j < n)
                mma::store_y(out, off + j, SPLIT ? vals[j] : epilogue(vals[j], other, off + j, col + j, mode, bias_p));
#endif
        }
    }
}

#endif

}  // namespace matmul
}  // namespace tessera

#endif  // TESSERA_MATMUL_H
