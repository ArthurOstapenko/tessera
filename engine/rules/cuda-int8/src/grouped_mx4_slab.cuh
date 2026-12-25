// Streaming flush-and-zero epilogue for persisting-L2 N-slab down_proj.
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

static __device__ __forceinline__ uint4 mx4_ld_cs4(const void* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint2 mx4_ld_cs2(const void* p) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

static __device__ __forceinline__ void mx4_st_cs4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

static __device__ __forceinline__ u32 mx4_add_bf2(u32 a, u32 b) {
    return mma::f32x2_to_bf16x2(
        __uint_as_float(a << 16u) + __uint_as_float(b << 16u),
        __uint_as_float(a & 0xFFFF0000u) + __uint_as_float(b & 0xFFFF0000u));
}

static __device__ __forceinline__ u32 mx4_add_bf2_f2(u32 s, u32 b0, u32 b1) {
    return mma::f32x2_to_bf16x2(
        __uint_as_float(s << 16u) + __uint_as_float(b0),
        __uint_as_float(s & 0xFFFF0000u) + __uint_as_float(b1));
}

// Flushes one N-slab to output with streaming stores.
template <bool OUT_F32>
static __device__ __forceinline__ void mx4_flush_slab(
    void* slab_ptr, void* out_ptr, const void* bias, u32 bias_mode,
    u32 rows, u32 cur_n, u32 full_n, u32 n_off, bool zero_slab) {
    u32 v4_row = cur_n >> (OUT_F32 ? 2u : 3u);
    u64 idx = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= u64(rows) * v4_row) return;
    u32 r = static_cast<u32>(idx / v4_row);
    u32 c4 = static_cast<u32>(idx - u64(r) * v4_row);
    uint4 sv = reinterpret_cast<const uint4*>(slab_ptr)[idx];
    if (zero_slab) reinterpret_cast<uint4*>(slab_ptr)[idx] = make_uint4(0u, 0u, 0u, 0u);
    u64 dst_i = ((u64(r) * full_n + n_off) >> (OUT_F32 ? 2u : 3u)) + c4;
    uint4 res = sv;
    if (bias_mode != 0u) {
        if constexpr (OUT_F32) {
            if (bias_mode == 1u) {
                uint4 bv = mx4_ld_cs4(reinterpret_cast<const uint4*>(bias) + dst_i);
                res = make_uint4(
                    __float_as_uint(__uint_as_float(sv.x) + __uint_as_float(bv.x)),
                    __float_as_uint(__uint_as_float(sv.y) + __uint_as_float(bv.y)),
                    __float_as_uint(__uint_as_float(sv.z) + __uint_as_float(bv.z)),
                    __float_as_uint(__uint_as_float(sv.w) + __uint_as_float(bv.w)));
            } else {
                uint2 h = mx4_ld_cs2(reinterpret_cast<const uint2*>(bias) + dst_i);
                res = make_uint4(
                    __float_as_uint(__uint_as_float(sv.x) + __uint_as_float(h.x << 16u)),
                    __float_as_uint(__uint_as_float(sv.y) + __uint_as_float(h.x & 0xFFFF0000u)),
                    __float_as_uint(__uint_as_float(sv.z) + __uint_as_float(h.y << 16u)),
                    __float_as_uint(__uint_as_float(sv.w) + __uint_as_float(h.y & 0xFFFF0000u)));
            }
        } else if (bias_mode == 2u) {
            uint4 bv = mx4_ld_cs4(reinterpret_cast<const uint4*>(bias) + dst_i);
            res = make_uint4(mx4_add_bf2(sv.x, bv.x), mx4_add_bf2(sv.y, bv.y),
                             mx4_add_bf2(sv.z, bv.z), mx4_add_bf2(sv.w, bv.w));
        } else {
            const uint4* bp = reinterpret_cast<const uint4*>(bias) + (dst_i << 1u);
            uint4 ba = mx4_ld_cs4(bp), bb = mx4_ld_cs4(bp + 1ull);
            res = make_uint4(mx4_add_bf2_f2(sv.x, ba.x, ba.y), mx4_add_bf2_f2(sv.y, ba.z, ba.w),
                             mx4_add_bf2_f2(sv.z, bb.x, bb.y), mx4_add_bf2_f2(sv.w, bb.z, bb.w));
        }
    }
    mx4_st_cs4(reinterpret_cast<uint4*>(out_ptr) + dst_i, res);
}

#endif
