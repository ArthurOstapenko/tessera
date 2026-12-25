// Load-time lossless 1-bit/2-bit UE8M0 scale packer for planar mxfp4p.

#define MX4_CS_THREADS 128u
#define MX4_CS_BLK 4u
#define MX4_CS_INLINE_MAX 22u

namespace {

static __device__ __forceinline__ const unsigned char* cs_row_ptr(
    const unsigned char* src, unsigned int e, unsigned int r, unsigned int n, unsigned int kb) {
    unsigned long long q_exp = static_cast<unsigned long long>(n) * (static_cast<unsigned long long>(kb) << 4u);
    unsigned long long s_exp = static_cast<unsigned long long>(n) * static_cast<unsigned long long>(kb);
    return src + static_cast<unsigned long long>(e) * (q_exp + s_exp)
        + q_exp + static_cast<unsigned long long>(r) * static_cast<unsigned long long>(kb);
}

static __device__ __forceinline__ void cs_row_minmax(
    const unsigned char* s_row, unsigned int kb, unsigned int lane, unsigned int& mn,
    unsigned int& mx) {
    mn = 255u;
    mx = 0u;
    for (unsigned int b0 = 0u; b0 < kb; b0 += 32u) {
        unsigned int b = b0 + lane;
        if (b < kb) {
            unsigned int v = static_cast<unsigned int>(s_row[b]);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    }
#pragma unroll
    for (unsigned int off = 16u; off > 0u; off >>= 1u) {
        unsigned int om = __shfl_xor_sync(0xFFFFFFFFu, mn, off);
        unsigned int ox = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        if (om < mn) mn = om;
        if (ox > mx) mx = ox;
    }
}

}  // namespace

// Counts per-row exponent span modes across planar mxfp4p scales.
extern "C" __global__ __launch_bounds__(MX4_CS_THREADS, MX4_CS_BLK) void ds41_pmx4_cs_count(
    const unsigned char* __restrict__ src, unsigned int* __restrict__ counts, unsigned int count,
    unsigned int n, unsigned int k) {
    __shared__ unsigned int sm_c[4];
    unsigned int tid = threadIdx.x;
    if (tid < 4u) sm_c[tid] = 0u;
    __syncthreads();
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned long long total_rows =
        static_cast<unsigned long long>(count) * static_cast<unsigned long long>(n);
    unsigned long long row_g = static_cast<unsigned long long>(blockIdx.x) * 4ull + warp;
    if (row_g < total_rows) {
        unsigned int e = static_cast<unsigned int>(row_g / n);
        unsigned int r = static_cast<unsigned int>(row_g - static_cast<unsigned long long>(e) * n);
        unsigned int kb = k >> 5u;
        const unsigned char* s_row = cs_row_ptr(src, e, r, n, kb);
        unsigned int mn, mx;
        cs_row_minmax(s_row, kb, lane, mn, mx);
        if (lane == 0u) {
            unsigned int span = mx - mn;
            unsigned int mode = (span == 0u) ? 0u : (span == 1u) ? 1u : (span <= 3u) ? 2u : 3u;
            atomicAdd(&sm_c[mode], 1u);
        }
    }
    __syncthreads();
    if (tid < 4u && sm_c[tid] != 0u) atomicAdd(&counts[tid], sm_c[tid]);
}

// Packs planar mxfp4p UE8M0 scales into bit-planar compact tables.
extern "C" __global__ __launch_bounds__(MX4_CS_THREADS, MX4_CS_BLK) void ds41_pmx4_cs_pack(
    const unsigned char* __restrict__ src, unsigned int* __restrict__ dst,
    unsigned int* __restrict__ ovf_cur, unsigned int count, unsigned int n, unsigned int k,
    unsigned int ovf_cap) {
    unsigned int warp = threadIdx.x >> 5u;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long total_rows =
        static_cast<unsigned long long>(count) * static_cast<unsigned long long>(n);
    unsigned long long row_g = static_cast<unsigned long long>(blockIdx.x) * 4ull + warp;
    if (row_g >= total_rows) return;
    unsigned int e = static_cast<unsigned int>(row_g / n);
    unsigned int r = static_cast<unsigned int>(row_g - static_cast<unsigned long long>(e) * n);
    unsigned int kb = k >> 5u;
    unsigned int w1 = (kb + 31u) >> 5u;
    unsigned long long desc_u32 = (total_rows + 3ull) & ~3ull;
    unsigned long long bit0_u32 =
        (kb <= MX4_CS_INLINE_MAX) ? 0ull : ((total_rows * static_cast<unsigned long long>(w1) + 3ull) & ~3ull);
    unsigned int* dst_desc = dst;
    unsigned int* dst_bit0 = dst + desc_u32;
    unsigned int* dst_ovf = dst + desc_u32 + bit0_u32;
    const unsigned char* s_row = cs_row_ptr(src, e, r, n, kb);
    unsigned int mn, mx;
    cs_row_minmax(s_row, kb, lane, mn, mx);
    unsigned int span = mx - mn;
    if (span == 0u) {
        if (lane == 0u) dst_desc[row_g] = mn << 2u;
        return;
    }
    if (span > 3u) {
        if (lane == 0u) dst_desc[row_g] = 3u;
        return;
    }
    if (span == 1u) {
        if (kb <= MX4_CS_INLINE_MAX) {
            unsigned int d = (lane < kb) ? (static_cast<unsigned int>(s_row[lane]) - mn) : 0u;
            unsigned int m0 = __ballot_sync(0xFFFFFFFFu, (d & 1u) != 0u);
            if (lane == 0u) dst_desc[row_g] = 1u | (mn << 2u) | (m0 << 10u);
        } else {
            for (unsigned int w = 0u; w < w1; w++) {
                unsigned int b = (w << 5u) + lane;
                unsigned int d = (b < kb) ? (static_cast<unsigned int>(s_row[b]) - mn) : 0u;
                unsigned int m0 = __ballot_sync(0xFFFFFFFFu, (d & 1u) != 0u);
                if (lane == 0u) {
                    dst_bit0[(static_cast<unsigned long long>(e) * w1 + w) * n + r] = m0;
                }
            }
            if (lane == 0u) dst_desc[row_g] = 1u | (mn << 2u);
        }
        return;
    }
    unsigned int idx = 0u;
    if (lane == 0u) idx = atomicAdd(ovf_cur, 1u);
    idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
    if (idx >= ovf_cap) {
        if (lane == 0u) dst_desc[row_g] = 3u;
        return;
    }
    if (kb <= MX4_CS_INLINE_MAX) {
        unsigned int d = (lane < kb) ? (static_cast<unsigned int>(s_row[lane]) - mn) : 0u;
        unsigned int m0 = __ballot_sync(0xFFFFFFFFu, (d & 1u) != 0u);
        unsigned int m1 = __ballot_sync(0xFFFFFFFFu, (d & 2u) != 0u);
        if (lane == 0u) {
            dst_ovf[static_cast<unsigned long long>(idx) * 2ull] = m0;
            dst_ovf[static_cast<unsigned long long>(idx) * 2ull + 1ull] = m1;
            dst_desc[row_g] = 2u | (mn << 2u) | (idx << 10u);
        }
    } else {
        for (unsigned int w = 0u; w < w1; w++) {
            unsigned int b = (w << 5u) + lane;
            unsigned int d = (b < kb) ? (static_cast<unsigned int>(s_row[b]) - mn) : 0u;
            unsigned int m0 = __ballot_sync(0xFFFFFFFFu, (d & 1u) != 0u);
            unsigned int m1 = __ballot_sync(0xFFFFFFFFu, (d & 2u) != 0u);
            if (lane == 0u) {
                dst_bit0[(static_cast<unsigned long long>(e) * w1 + w) * n + r] = m0;
                dst_ovf[static_cast<unsigned long long>(idx) * w1 + w] = m1;
            }
        }
        if (lane == 0u) dst_desc[row_g] = 2u | (mn << 2u) | (idx << 10u);
    }
}
