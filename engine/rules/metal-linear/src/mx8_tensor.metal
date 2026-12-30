#if __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Operands, strides, and live extents of one matmul2d tile.
struct BmTxTile {
    device float *x;
    device const uchar *w;
    device float *out;
    uint x_stride, w_blks, o_stride;
    uint rows, cols, s0, s1, tid;
};

// Eight packed MXFP8 weights and shared E8M0 exponent.
struct BmTxLane { uchar4 q0, q1; uchar e; };

static inline void bm_tx_store_raw(thread const BmTxLane &l, threadgroup bfloat *dst) {
    float sc = as_type<float>(uint(l.e) << 23u) * 256.0f;
    *(threadgroup bfloat4 *)(dst) = bfloat4(float4(bm_e4m3_4_scaled(l.q0)) * sc);
    *(threadgroup bfloat4 *)(dst + 4u) = bfloat4(float4(bm_e4m3_4_scaled(l.q1)) * sc);
}

// Issues this thread's weight loads from precomputed row pointer `wp0`.
template <uint BN, uint BK, uint NR, bool FULL>
static inline void bm_tx_fetch(
    device const uchar *wp0, ulong rstep, uint tid, uint cols, thread BmTxLane (&ln)[NR]) {
    constexpr uint PER_ROW = BK / 8u;
    uint sub = (tid % PER_ROW) & 3u, r0 = tid / PER_ROW;
    ushort qbase = ushort((tid & 31u) & ~3u);
    #pragma unroll
    for (uint i = 0u; i < NR; i++) {
        uint r = r0 + i * (BN / NR);
        uint e_raw = 0u;
        ln[i].q0 = uchar4(0); ln[i].q1 = uchar4(0);
        if (FULL || r < cols) {
            device const uchar *b = wp0 + ulong(i) * rstep;
            device const uchar *p = b + 1u + sub * 8u;
            e_raw = (sub == 0u) ? uint(b[0]) : 0u;
            ln[i].q0 = uchar4(*(device const packed_uchar4 *)(p));
            ln[i].q1 = uchar4(*(device const packed_uchar4 *)(p + 4u));
        }
        ln[i].e = uchar(simd_shuffle(e_raw, qbase));
    }
}

// Decodes and stores this thread's fetched weights into threadgroup memory.
template <uint BN, uint BK, uint STRIDE, uint NR>
static inline void bm_tx_put(
    thread const BmTxLane (&ln)[NR], uint tid, threadgroup bfloat dst[BN][STRIDE]) {
    constexpr uint PER_ROW = BK / 8u;
    uint c = (tid % PER_ROW) * 8u, r0 = tid / PER_ROW;
    #pragma unroll
    for (uint i = 0u; i < NR; i++) bm_tx_store_raw(ln[i], &dst[r0 + i * (BN / NR)][c]);
}

// Fetches BM x BK F32 activations into registers.
template <uint BM, uint BK, uint NA, uint THREADS>
static inline void bm_tx_fetch_a(thread const BmTxTile &t, uint st, thread float4 (&xa)[NA]) {
    constexpr uint X_VEC = (BM * BK) / 4u, PER_X = BK / 4u;
    #pragma unroll
    for (uint i = 0u; i < NA; i++) {
        uint v = t.tid + i * THREADS;
        if (v < X_VEC) {
            uint xr = v / PER_X, xc = (v % PER_X) * 4u;
            xa[i] = (xr < t.rows)
                ? float4(*(device const packed_float4 *)(t.x + ulong(xr) * t.x_stride + ulong(st) * BK + xc))
                : float4(0.0f);
        }
    }
}

// Converts and stores register-fetched activations into threadgroup bfloat.
template <uint BM, uint BK, uint STRIDE_A, uint NA, uint THREADS>
static inline void bm_tx_put_a(thread const float4 (&xa)[NA], uint tid, threadgroup bfloat *dst) {
    constexpr uint X_VEC = (BM * BK) / 4u, PER_X = BK / 4u;
    #pragma unroll
    for (uint i = 0u; i < NA; i++) {
        uint v = tid + i * THREADS;
        if (v < X_VEC) *(threadgroup bfloat4 *)(dst + (v / PER_X) * STRIDE_A + (v % PER_X) * 4u) = bfloat4(xa[i]);
    }
}

template <bool STAGE_A, typename Xa, typename Ea> struct BmTxA { using type = tensor<device Xa, Ea, tensor_inline>; };
template <typename Xa, typename Ea> struct BmTxA<true, Xa, Ea> { using type = tensor<threadgroup bfloat, Ea, tensor_inline>; };
template <uint NSG> struct BmTxExec { using type = execution_simdgroups<NSG>; };
template <> struct BmTxExec<1u> { using type = execution_simdgroup; };
template <bool SG> static inline void bm_tx_bar() {
    if constexpr (SG) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Runs the K steps of one tile and stores it.
template <
    typename Xa, uint BM, uint BN, uint BK, uint STRIDE, uint NSG, uint NBUF, bool FULL,
    bool STAGE_A, uint STRIDE_A, typename Ea, typename Eb>
static inline void bm_tx_steps(
    thread const BmTxTile &t, Ea ea, Eb eb,
    threadgroup bfloat sb[NBUF][BN][STRIDE], threadgroup bfloat *sa) {
    constexpr uint THREADS = NSG * 32u, NR = BN * BK / (THREADS * 8u), PER_ROW = BK / 8u;
    constexpr uint NA = STAGE_A ? ((BM * BK / 4u + THREADS - 1u) / THREADS) : 1u, W_STEP = (BK / 32u) * 33u;
    constexpr bool SG = (NSG == 1u), PRE2 = (NBUF == 2u) && !STAGE_A;
    static_assert(NR * THREADS * 8u == BN * BK, "threads must split the weight tile evenly");
    using Ta = typename BmTxA<STAGE_A, Xa, Ea>::type;
    using Tb = tensor<threadgroup bfloat, Eb, tensor_inline>;
    using Tc = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, typename BmTxExec<NSG>::type> op;
    auto acc = op.template get_destination_cooperative_tensor<Ta, Tb, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    if (t.s0 < t.s1) {
        ulong row_bytes = ulong(t.w_blks) * 33ull, rstep = ulong(BN / NR) * row_bytes;
        uint blk0 = t.s0 * (BK / 32u) + ((t.tid % PER_ROW) >> 2u);
        device const uchar *wp0 = t.w + ulong(t.tid / PER_ROW) * row_bytes + ulong(blk0) * 33ull;
        BmTxLane ln[NR];
        float4 xa[NA];
        bm_tx_fetch<BN, BK, NR, FULL>(wp0, rstep, t.tid, t.cols, ln); wp0 += W_STEP;
        if constexpr (STAGE_A) bm_tx_fetch_a<BM, BK, NA, THREADS>(t, t.s0, xa);
        bm_tx_put<BN, BK, STRIDE, NR>(ln, t.tid, sb[0]);
        if constexpr (STAGE_A) bm_tx_put_a<BM, BK, STRIDE_A, NA, THREADS>(xa, t.tid, sa);
        if constexpr (PRE2) if (t.s0 + 1u < t.s1) { bm_tx_fetch<BN, BK, NR, FULL>(wp0, rstep, t.tid, t.cols, ln); wp0 += W_STEP; }
        bm_tx_bar<SG>();
        Tb tb0(&sb[0][0][0], eb, array<int32_t, 2>({1, int(STRIDE)}));
        Tb tb1(&sb[NBUF - 1u][0][0], eb, array<int32_t, 2>({1, int(STRIDE)}));
        uint buf = 0u;
        for (uint st = t.s0; st < t.s1; st++) {
            bool more = st + 1u < t.s1;
            uint nxt = (NBUF == 2u) ? (buf ^ 1u) : 0u;
            if constexpr (!PRE2) if (more) {
                bm_tx_fetch<BN, BK, NR, FULL>(wp0, rstep, t.tid, t.cols, ln); wp0 += W_STEP;
                if constexpr (STAGE_A) bm_tx_fetch_a<BM, BK, NA, THREADS>(t, st + 1u, xa);
            }
            if constexpr (STAGE_A) {
                Ta ta(sa + buf * BM * STRIDE_A, ea, array<int32_t, 2>({1, int(STRIDE_A)}));
                op.run(ta, (NBUF == 2u && buf) ? tb1 : tb0, acc);
            } else {
                Ta ta(((device Xa *)t.x) + ulong(st) * BK, ea, array<int32_t, 2>({1, int(t.x_stride)}));
                op.run(ta, (NBUF == 2u && buf) ? tb1 : tb0, acc);
            }
            if (more) {
                if constexpr (NBUF == 1u) bm_tx_bar<SG>();
                bm_tx_put<BN, BK, STRIDE, NR>(ln, t.tid, sb[nxt]);
                if constexpr (STAGE_A) bm_tx_put_a<BM, BK, STRIDE_A, NA, THREADS>(xa, t.tid, sa + nxt * BM * STRIDE_A);
                if constexpr (PRE2) if (st + 2u < t.s1) { bm_tx_fetch<BN, BK, NR, FULL>(wp0, rstep, t.tid, t.cols, ln); wp0 += W_STEP; }
                bm_tx_bar<SG>();
            }
            buf = nxt;
        }
    }
    acc.store(Tc(t.out, dextents<int32_t, 2>(int(t.cols), int(t.rows)), array<int32_t, 2>({1, int(t.o_stride)})));
}

// Static extents let full or padded tiles skip bounds checks.
template <
    uint BM, uint BN, uint BK, uint STRIDE, uint NSG, uint NBUF,
    typename Xa = float, bool PAD_M = false, bool STAGE_A = false, uint STRIDE_A = STRIDE>
static inline void bm_tx_tile(
    thread const BmTxTile &t, threadgroup bfloat sb[NBUF][BN][STRIDE], threadgroup bfloat *sa = nullptr) {
    using Ea = extents<int32_t, int32_t(BK), int32_t(BM)>;
    using Eb = extents<int32_t, int32_t(BK), int32_t(BN)>;
    if ((STAGE_A || PAD_M || t.rows == BM) && t.cols == BN)
        bm_tx_steps<Xa, BM, BN, BK, STRIDE, NSG, NBUF, true, STAGE_A, STRIDE_A>(t, Ea(), Eb(), sb, sa);
    else if constexpr (STAGE_A || PAD_M)
        bm_tx_steps<Xa, BM, BN, BK, STRIDE, NSG, NBUF, false, STAGE_A, STRIDE_A>(t, Ea(), Eb(), sb, sa);
    else
        bm_tx_steps<Xa, BM, BN, BK, STRIDE, NSG, NBUF, false, false, STRIDE_A>(
            t, dextents<int32_t, 2>(int(BK), int(t.rows)), dextents<int32_t, 2>(int(BK), int(t.cols)), sb, nullptr);
}

// Dispatches each simdgroup to its 16-column BK=32 sub-tile.
template <uint BM>
static inline void bm_tx_sg_tile(
    thread const BmTxTile &t, threadgroup bfloat sb[2][16][32]) {
    uint sg_col0 = (t.tid >> 5u) * 16u;
    if (sg_col0 >= t.cols) return;
    BmTxTile st = t;
    st.w += ulong(sg_col0) * t.w_blks * 33ull; st.out += sg_col0;
    st.cols = min(16u, t.cols - sg_col0); st.tid = t.tid & 31u;
    bm_tx_tile<BM, 16u, 32u, 32u, 1u, 2u, bfloat, true>(st, sb);
}

// Dispatches each simdgroup to its 16-column BK=64 sub-tile.
template <uint BM>
static inline void bm_tx_sg_tile_b64(
    thread const BmTxTile &t, threadgroup bfloat sb[2][16][64]) {
    uint sg_col0 = (t.tid >> 5u) * 16u;
    if (sg_col0 >= t.cols) return;
    BmTxTile st = t;
    st.w += ulong(sg_col0) * t.w_blks * 33ull; st.out += sg_col0;
    st.cols = min(16u, t.cols - sg_col0); st.tid = t.tid & 31u;
    bm_tx_tile<BM, 16u, 64u, 64u, 1u, 2u, bfloat, true>(st, sb);
}
#endif
