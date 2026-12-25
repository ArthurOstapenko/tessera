// Shared pointwise activation epilogue for BF16 multi-output kernels.

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)
TESSERA_FN float bm_act(float s, tessera::u32 mode, float a, float b) {
    tessera::u32 op = mode & 3u;
    if (op == 0u) return s;
    if ((mode & 4u) != 0u) s = tessera::prim::round_bf16(s);
    float x = s * a;
    if ((mode & 8u) != 0u) x = tessera::prim::round_bf16(x);
    if (op == 1u) return x / (1.0f + expf(-x));
    if (op == 2u) {
        if ((mode & 16u) != 0u) return b * tessera::prim::round_bf16(1.0f / (1.0f + expf(-x)));
        return b / (1.0f + expf(-x));
    }
    return s;
}
#endif
