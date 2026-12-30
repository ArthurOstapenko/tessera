// Coalesced F32-to-BF16 cast with optional zero padding.
template <bool Pad, uint Threads, uint Passes>
static inline void ml_cast_bf16(
    device const float *x,
    device bfloat *y,
    ulong val,
    ulong lim,
    uint tgid,
    uint tid) {
    constexpr ulong group = ulong(Threads * Passes * 4u);
    ulong base = ulong(tgid) * group;
    if (base + group <= val) {
        #pragma unroll
        for (uint p = 0u; p < Passes; ++p) {
            ulong i = base + ulong(p * Threads + tid) * 4ul;
            *(device bfloat4 *)(y + i) = bfloat4(*(device const float4 *)(x + i));
        }
        return;
    }
    #pragma unroll
    for (uint p = 0u; p < Passes; ++p) {
        ulong i = base + ulong(p * Threads + tid) * 4ul;
        if (i + 4ul <= val) {
            *(device bfloat4 *)(y + i) = bfloat4(*(device const float4 *)(x + i));
        } else if (Pad && i + 4ul <= lim) {
            bfloat4 v = bfloat4(0.0bf);
            if (i < val) v.x = bfloat(x[i]);
            if (i + 1ul < val) v.y = bfloat(x[i + 1ul]);
            if (i + 2ul < val) v.z = bfloat(x[i + 2ul]);
            if (i + 3ul < val) v.w = bfloat(x[i + 3ul]);
            *(device bfloat4 *)(y + i) = v;
        } else if (i < lim) {
            for (ulong j = i; j < lim; ++j) {
                y[j] = (!Pad || j < val) ? bfloat(x[j]) : 0.0bf;
            }
        }
    }
}
