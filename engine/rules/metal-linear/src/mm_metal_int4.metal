#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

constant constexpr uint INT4_BK = 32u;
constant constexpr uint INT4_STRIDE = 40u;
constant constexpr uint INT4_CAST_THREADS = 128u;
constant constexpr uint INT4_CAST_PASSES = 4u;
constant constexpr uint INT4_CAST_GROUP = INT4_CAST_THREADS * INT4_CAST_PASSES * 4u;

// Raw half-block of sixteen int4 weights plus shared scale.
struct Int4HalfRaw {
    half sc;
    ushort2 q0;
    ushort2 q1;
};

// Nibbles as subnormal halves in `2^-24` units for single-FMA dequant.
static inline half4 int4_nib4_raw(ushort v) {
    return as_type<half4>(ushort4(
        v & 0xFu, extract_bits(v, 4u, 4u), extract_bits(v, 8u, 4u), v >> 12u));
}

// Fetches half of one 18-byte int4_g32 block into registers.
static inline Int4HalfRaw int4_fetch_half(
    device const uchar *wp, uint st, uint hb, bool w_ok) {
    Int4HalfRaw r;
    if (w_ok) {
        device const uchar *bp = wp + ulong(st) * 18ull;
        r.sc = *(device const half *)bp;
        r.q0 = ushort2(*(device const packed_ushort2 *)(bp + 2u + hb * 8u));
        r.q1 = ushort2(*(device const packed_ushort2 *)(bp + 6u + hb * 8u));
    } else {
        r.sc = half(0.0h);
        r.q0 = ushort2(0u);
        r.q1 = ushort2(0u);
    }
    return r;
}

// Unpacks sixteen int4 weights into threadgroup bfloat row.
static inline void int4_unpack_store(Int4HalfRaw raw, threadgroup bfloat *dst) {
    float sc = float(raw.sc);
    float4 sc24 = float4(sc * 0x1p24f);
    float4 bias = float4(sc * -8.0f);
    *(threadgroup bfloat4 *)(dst)       = bfloat4(fma(float4(int4_nib4_raw(raw.q0.x)), sc24, bias));
    *(threadgroup bfloat4 *)(dst + 4u)  = bfloat4(fma(float4(int4_nib4_raw(raw.q0.y)), sc24, bias));
    *(threadgroup bfloat4 *)(dst + 8u)  = bfloat4(fma(float4(int4_nib4_raw(raw.q1.x)), sc24, bias));
    *(threadgroup bfloat4 *)(dst + 12u) = bfloat4(fma(float4(int4_nib4_raw(raw.q1.y)), sc24, bias));
}

// Full 18-byte int4_g32 block owned by one lane.
struct Int4BlkRaw {
    half sc;
    ushort2 q0;
    ushort2 q1;
    ushort2 q2;
    ushort2 q3;
};

// Fetches one full 18-byte int4_g32 block with 4-byte-aligned 128-bit load.
static inline Int4BlkRaw int4_fetch_blk32(
    device const uchar *wp, uint st, uint b_sub, bool w_ok) {
    Int4BlkRaw r;
    if (w_ok) {
        device const uchar *bp = wp + ulong(st) * 36ull;
        if (b_sub == 0u) {
            uint4 v = uint4(*(device const packed_uint4 *)bp);
            ushort tail = *(device const ushort *)(bp + 16u);
            r.sc = as_type<half>(ushort(v.x));
            r.q0 = ushort2(ushort(v.x >> 16u), ushort(v.y));
            r.q1 = ushort2(ushort(v.y >> 16u), ushort(v.z));
            r.q2 = ushort2(ushort(v.z >> 16u), ushort(v.w));
            r.q3 = ushort2(ushort(v.w >> 16u), tail);
        } else {
            r.sc = *(device const half *)bp;
            uint4 v = uint4(*(device const packed_uint4 *)(bp + 2u));
            r.q0 = ushort2(ushort(v.x), ushort(v.x >> 16u));
            r.q1 = ushort2(ushort(v.y), ushort(v.y >> 16u));
            r.q2 = ushort2(ushort(v.z), ushort(v.z >> 16u));
            r.q3 = ushort2(ushort(v.w), ushort(v.w >> 16u));
        }
    } else {
        r.sc = half(0.0h);
        r.q0 = ushort2(0u);
        r.q1 = ushort2(0u);
        r.q2 = ushort2(0u);
        r.q3 = ushort2(0u);
    }
    return r;
}

// Unpacks 32 int4 weights into threadgroup bfloat row.
static inline void int4_unpack_blk32(Int4BlkRaw raw, threadgroup bfloat *dst) {
    float sc = float(raw.sc);
    float4 sc24 = float4(sc * 0x1p24f);
    float4 bias = float4(sc * -8.0f);
    *(threadgroup bfloat4 *)(dst)       = bfloat4(fma(float4(int4_nib4_raw(raw.q0.x)), sc24, bias));
    *(threadgroup bfloat4 *)(dst + 4u)  = bfloat4(fma(float4(int4_nib4_raw(raw.q0.y)), sc24, bias));
    *(threadgroup bfloat4 *)(dst + 8u)  = bfloat4(fma(float4(int4_nib4_raw(raw.q1.x)), sc24, bias));
    *(threadgroup bfloat4 *)(dst + 12u) = bfloat4(fma(float4(int4_nib4_raw(raw.q1.y)), sc24, bias));
    *(threadgroup bfloat4 *)(dst + 16u) = bfloat4(fma(float4(int4_nib4_raw(raw.q2.x)), sc24, bias));
    *(threadgroup bfloat4 *)(dst + 20u) = bfloat4(fma(float4(int4_nib4_raw(raw.q2.y)), sc24, bias));
    *(threadgroup bfloat4 *)(dst + 24u) = bfloat4(fma(float4(int4_nib4_raw(raw.q3.x)), sc24, bias));
    *(threadgroup bfloat4 *)(dst + 28u) = bfloat4(fma(float4(int4_nib4_raw(raw.q3.y)), sc24, bias));
}

// Coalesced F32 to packed BF16 cast for int4 NAX inputs.
kernel void mm_int4_cast_bf16(
    device const float *x [[buffer(0)]],
    device bfloat *y [[buffer(1)]],
    constant uint &total [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    ulong lim = ulong(total);
    ulong base = ulong(tgid) * ulong(INT4_CAST_GROUP) + ulong(tid) * 4ul;
    #pragma unroll
    for (uint p = 0u; p < INT4_CAST_PASSES; ++p) {
        ulong i = base + ulong(p) * ulong(INT4_CAST_THREADS * 4u);
        if (i + 4ul <= lim) {
            *(device bfloat4 *)(y + i) = bfloat4(*(device const float4 *)(x + i));
        } else if (i < lim) {
            for (ulong j = i; j < lim; ++j) y[j] = bfloat(x[j]);
        }
    }
}

// Zero-padded F32 to packed BF16 cast for int4 NAX.
kernel void mm_int4_cast_pad(
    device const float *x [[buffer(0)]],
    device bfloat *y [[buffer(1)]],
    constant uint &valid [[buffer(2)]],
    constant uint &total [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    ulong val = ulong(valid);
    ulong lim = ulong(total);
    ulong base = ulong(tgid) * ulong(INT4_CAST_GROUP) + ulong(tid) * 4ul;
    #pragma unroll
    for (uint p = 0u; p < INT4_CAST_PASSES; ++p) {
        ulong i = base + ulong(p) * ulong(INT4_CAST_THREADS * 4u);
        if (i + 4ul <= val) {
            *(device bfloat4 *)(y + i) = bfloat4(*(device const float4 *)(x + i));
        } else if (i + 4ul <= lim) {
            bfloat4 v = bfloat4(0.0bf);
            if (i < val) v.x = bfloat(x[i]);
            if (i + 1ul < val) v.y = bfloat(x[i + 1ul]);
            if (i + 2ul < val) v.z = bfloat(x[i + 2ul]);
            if (i + 3ul < val) v.w = bfloat(x[i + 3ul]);
            *(device bfloat4 *)(y + i) = v;
        } else if (i < lim) {
            for (ulong j = i; j < lim; ++j) {
                y[j] = (j < val) ? bfloat(x[j]) : 0.0bf;
            }
        }
    }
}

// Single-simdgroup double-buffered BK=64 loop over static-M zero-padded BF16 X.
template <uint BM>
static inline void mm_int4_nax_b64_body(
    device const bfloat *x, device const uchar *w, device uchar *out,
    uint m, uint n, uint k, uint ks, uint epi, float cap, uint2 tg, uint tid,
    threadgroup bfloat sb[2][2][16][64]) {
    uint2 origin = ml_tile_origin(tg.x, m, n, BM, 32u, 16u);
    uint row0 = origin.x, col0 = origin.y;
    uint sg = tid >> 5u, lane = tid & 31u;
    uint col_sg = col0 + sg * 16u;
    if (row0 >= m || col_sg >= n) return;

    uint rem_m = min(BM, m - row0), rem_n = min(16u, n - col_sg);
    uint nsteps = k >> 6u, nblk = k >> 5u;
    uint chunk = (nsteps + ks - 1u) / ks;
    uint s0 = tg.y * chunk, s1 = min(nsteps, s0 + chunk);
    uint r_sg = lane >> 1u, b_sub = lane & 1u;
    bool w_ok = (r_sg < rem_n);
    ulong row_bytes = ulong(nblk) * 18ull;
    device const uchar *wp =
        w + ulong(col_sg + (w_ok ? r_sg : 0u)) * row_bytes + ulong(b_sub) * 18ull;

    constexpr auto desc = matmul2d_descriptor(
        BM, 16, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using StatA = tensor<device bfloat, extents<int32_t, 64, int(BM)>, tensor_inline>;
    using StatB = tensor<threadgroup bfloat, extents<int32_t, 64, 16>, tensor_inline>;

    auto acc = op.template get_destination_cooperative_tensor<StatA, StatB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    if (s0 < s1) {
        Int4BlkRaw cur = int4_fetch_blk32(wp, s0, b_sub, w_ok);
        int4_unpack_blk32(cur, &sb[sg][0][r_sg][b_sub * 32u]);
        if (s0 + 1u < s1) {
            cur = int4_fetch_blk32(wp, s0 + 1u, b_sub, w_ok);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        StatB tb0(&sb[sg][0][0][0], extents<int32_t, 64, 16>(), array<int32_t, 2>({1, 64}));
        StatB tb1(&sb[sg][1][0][0], extents<int32_t, 64, 16>(), array<int32_t, 2>({1, 64}));
        uint buf = 0u;
        for (uint st = s0; st < s1; ++st) {
            uint nxt = buf ^ 1u;
            device bfloat *xp = (device bfloat *)(x + ulong(row0) * k + ulong(st) * 64ul);
            StatA ta(xp, extents<int32_t, 64, int(BM)>(), array<int32_t, 2>({1, int(k)}));
            op.run(ta, buf ? tb1 : tb0, acc);
            if (st + 1u < s1) {
                int4_unpack_blk32(cur, &sb[sg][nxt][r_sg][b_sub * 32u]);
                if (st + 2u < s1) {
                    cur = int4_fetch_blk32(wp, st + 2u, b_sub, w_ok);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            buf = nxt;
        }
    }
    mm_tx_store(acc, out, m, n, row0, col_sg, rem_m, rem_n, tg.y, epi, cap);
}

// Single-simdgroup double-buffered K-loop over int4_g32 blocks.
template <uint BM, bool FULL_M, typename Ta>
static inline void int4_sg_loop(
    device const bfloat *x, device const uchar *wp, device uchar *out,
    uint m, uint n, uint k, uint row0, uint col_sg, uint rem_m, uint rem_n,
    uint s0, uint s1, uint split_id, uint epi, float cap,
    uint r_sg, uint hb, bool w_ok,
    threadgroup bfloat sb[2][16][INT4_STRIDE]) {
    constexpr auto desc = matmul2d_descriptor(
        BM, 16, INT4_BK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using StatB = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>;

    auto acc = op.template get_destination_cooperative_tensor<Ta, StatB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    if (s0 < s1) {
        Int4HalfRaw cur = int4_fetch_half(wp, s0, hb, w_ok);
        int4_unpack_store(cur, &sb[0][r_sg][hb * 16u]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint buf = 0u;
        for (uint st = s0; st < s1; ++st) {
            uint nxt = buf ^ 1u;
            Int4HalfRaw next_raw;
            if (st + 1u < s1) {
                next_raw = int4_fetch_half(wp, st + 1u, hb, w_ok);
            }
            StatB tb(&sb[buf][0][0], extents<int32_t, 32, 16>(), array<int32_t, 2>({1, int(INT4_STRIDE)}));
            device bfloat *xp = (device bfloat *)(x + ulong(row0) * k + st * INT4_BK);
            if constexpr (FULL_M) {
                Ta ta(xp, extents<int32_t, 32, int(BM)>(), array<int32_t, 2>({1, int(k)}));
                op.run(ta, tb, acc);
            } else {
                Ta ta(xp, dextents<int32_t, 2>(32, int(rem_m)), array<int32_t, 2>({1, int(k)}));
                op.run(ta, tb, acc);
            }
            if (st + 1u < s1) {
                int4_unpack_store(next_raw, &sb[nxt][r_sg][hb * 16u]);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            buf = nxt;
        }
    }
    mm_tx_store(acc, out, m, n, row0, col_sg, rem_m, rem_n, split_id, epi, cap);
}

// Barrier-free 4-SG x 16-col native BF16xBF16 int4_g32 matmul2d.
template <uint BM>
static inline void mm_int4_nax_body(
    device const bfloat *x, device const uchar *w, device uchar *out,
    uint m, uint n, uint k, uint ks, uint epi, float cap, uint2 tg, uint tid,
    threadgroup bfloat sb[4][2][16][INT4_STRIDE]) {
    uint2 origin = ml_tile_origin(tg.x, m, n, BM, 64u, 16u);
    uint row0 = origin.x, col0 = origin.y;
    uint sg = tid >> 5u, lane = tid & 31u;
    uint col_sg = col0 + sg * 16u;
    if (row0 >= m || col_sg >= n) return;

    uint rem_m = min(BM, m - row0), rem_n = min(16u, n - col_sg);
    uint nblk = k >> 5u, chunk = (nblk + ks - 1u) / ks;
    uint s0 = tg.y * chunk, s1 = min(nblk, s0 + chunk);
    uint r_sg = lane >> 1u, hb = lane & 1u;
    bool w_ok = (r_sg < rem_n);
    ulong row_bytes = ulong(nblk) * 18ull;
    device const uchar *wp = w + ulong(col_sg + (w_ok ? r_sg : 0u)) * row_bytes;

    using StatA = tensor<device bfloat, extents<int32_t, 32, int(BM)>, tensor_inline>;
    using DynA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    if (row0 + BM <= m) {
        int4_sg_loop<BM, true, StatA>(
            x, wp, out, m, n, k, row0, col_sg, BM, rem_n, s0, s1, tg.y, epi, cap,
            r_sg, hb, w_ok, sb[sg]);
    } else {
        int4_sg_loop<BM, false, DynA>(
            x, wp, out, m, n, k, row0, col_sg, rem_m, rem_n, s0, s1, tg.y, epi, cap,
            r_sg, hb, w_ok, sb[sg]);
    }
}

// Loads four F32 activations into bfloat4.
static inline bfloat4 int4_load_x4(device const float *xp, uint st, bool ok) {
    return ok ? bfloat4(*(device const float4 *)(xp + st * INT4_BK)) : bfloat4(0.0bf);
}

// Loads four BF16 activations into bfloat4.
static inline bfloat4 int4_load_x4(device const bfloat *xp, uint st, bool ok) {
    return ok ? *(device const bfloat4 *)(xp + st * INT4_BK) : bfloat4(0.0bf);
}

// Single-launch BM=8 BN=64 double-buffered int4_g32 matmul2d.
template <typename XType>
static inline void mm_int4_nax8_body(
    device const XType *x, device const uchar *w, device uchar *out,
    uint m, uint n, uint k, uint ks, uint epi, float cap, uint2 tg, uint tid,
    threadgroup bfloat sa[2][8][INT4_STRIDE],
    threadgroup bfloat sb[2][64][INT4_STRIDE]) {
    uint2 origin = ml_tile_origin(tg.x, m, n, 8u, 64u, 16u);
    uint row0 = origin.x, col0 = origin.y;
    if (row0 >= m || col0 >= n) return;

    uint rem_m = min(8u, m - row0), rem_n = min(64u, n - col0);
    uint nblk = k >> 5u, chunk = (nblk + ks - 1u) / ks;
    uint s0 = tg.y * chunk, s1 = min(nblk, s0 + chunk);

    uint ar = tid >> 3u, ac = (tid & 7u) << 2u;
    bool a_lane = (ar < 8u), a_ok = (ar < rem_m);
    device const XType *xp = a_ok ? (x + ulong(row0 + ar) * k + ac) : nullptr;

    uint br = tid >> 1u, hb = tid & 1u;
    bool w_ok = (br < rem_n);
    ulong row_bytes = ulong(nblk) * 18ull;
    device const uchar *wp = w + ulong(col0 + (w_ok ? br : 0u)) * row_bytes;

    using StatA = tensor<threadgroup bfloat, extents<int32_t, 32, 8>, tensor_inline>;
    using StatB = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        8, 64, INT4_BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<StatA, StatB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    if (s0 < s1) {
        if (a_lane) *(threadgroup bfloat4 *)(&sa[0][ar][ac]) = int4_load_x4(xp, s0, a_ok);
        Int4HalfRaw cur = int4_fetch_half(wp, s0, hb, w_ok);
        int4_unpack_store(cur, &sb[0][br][hb * 16u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint buf = 0u;
        for (uint st = s0; st < s1; ++st) {
            uint nxt = buf ^ 1u;
            bfloat4 nx = bfloat4(0.0bf);
            Int4HalfRaw nw;
            if (st + 1u < s1) {
                if (a_lane) nx = int4_load_x4(xp, st + 1u, a_ok);
                nw = int4_fetch_half(wp, st + 1u, hb, w_ok);
            }
            StatA ta(&sa[buf][0][0], extents<int32_t, 32, 8>(), array<int32_t, 2>({1, int(INT4_STRIDE)}));
            StatB tb(&sb[buf][0][0], extents<int32_t, 32, 64>(), array<int32_t, 2>({1, int(INT4_STRIDE)}));
            op.run(ta, tb, acc);
            if (st + 1u < s1) {
                if (a_lane) *(threadgroup bfloat4 *)(&sa[nxt][ar][ac]) = nx;
                int4_unpack_store(nw, &sb[nxt][br][hb * 16u]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            buf = nxt;
        }
    }
    mm_tx_store(acc, out, m, n, row0, col0, rem_m, rem_n, tg.y, epi, cap);
}

#define MM_INT4_ARGS(XT) \
    device const XT *x [[buffer(0)]], device const uchar *w [[buffer(1)]], \
    device uchar *out [[buffer(2)]], constant uint &m [[buffer(3)]], \
    constant uint &n [[buffer(4)]], constant uint &k [[buffer(5)]], \
    constant uint &ks [[buffer(6)]], constant uint &epi [[buffer(7)]], \
    constant float &cap [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]

#define MM_INT4_NAX(NAME, BM) \
kernel void NAME(MM_INT4_ARGS(bfloat)) { \
    threadgroup bfloat sb[4][2][16][INT4_STRIDE]; \
    mm_int4_nax_body<BM>(x, w, out, m, n, k, ks, epi, cap, tg, tid, sb); \
}

kernel void mm_int4_nax8(MM_INT4_ARGS(float)) {
    threadgroup bfloat sa[2][8][INT4_STRIDE];
    threadgroup bfloat sb[2][64][INT4_STRIDE];
    mm_int4_nax8_body<float>(x, w, out, m, n, k, ks, epi, cap, tg, tid, sa, sb);
}

kernel void mm_int4_nax8_xbf(MM_INT4_ARGS(bfloat)) {
    threadgroup bfloat sa[2][8][INT4_STRIDE];
    threadgroup bfloat sb[2][64][INT4_STRIDE];
    mm_int4_nax8_body<bfloat>(x, w, out, m, n, k, ks, epi, cap, tg, tid, sa, sb);
}

MM_INT4_NAX(mm_int4_nax16, 16u)
MM_INT4_NAX(mm_int4_nax32, 32u)
MM_INT4_NAX(mm_int4_nax48, 48u)
MM_INT4_NAX(mm_int4_nax64, 64u)

#define MM_INT4_NAX_B64(NAME, BM) \
kernel void NAME(MM_INT4_ARGS(bfloat)) { \
    threadgroup bfloat sb[2][2][16][64]; \
    mm_int4_nax_b64_body<BM>(x, w, out, m, n, k, ks, epi, cap, tg, tid, sb); \
}

MM_INT4_NAX_B64(mm_int4_nax16_b64, 16u)
MM_INT4_NAX_B64(mm_int4_nax24_b64, 24u)
MM_INT4_NAX_B64(mm_int4_nax32_b64, 32u)
MM_INT4_NAX_B64(mm_int4_nax40_b64, 40u)
MM_INT4_NAX_B64(mm_int4_nax48_b64, 48u)
MM_INT4_NAX_B64(mm_int4_nax64_b64, 64u)
