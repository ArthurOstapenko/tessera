static inline float from_bf16(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

// Rounds to even and keeps NaN.
static inline ushort to_bf16(float v) {
    uint b = as_type<uint>(v);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return ushort((b >> 16u) | 0x0040u);
    return ushort((b + 0x7FFFu + ((b >> 16u) & 1u)) >> 16u);
}

static inline float load1(device const uchar *p, ulong at, bool bf16) {
    return bf16 ? from_bf16(((device const ushort *)p)[at]) : ((device const float *)p)[at];
}

static inline float4 load4(device const uchar *p, ulong at, bool bf16) {
    if (bf16) {
        ushort4 u = *(device const ushort4 *)((device const ushort *)p + at);
        return as_type<float4>(uint4(u) << 16u);
    }
    return *(device const float4 *)((device const float *)p + at);
}
