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

#endif

}  // namespace matmul
}  // namespace tessera

#endif  // TESSERA_MATMUL_H
