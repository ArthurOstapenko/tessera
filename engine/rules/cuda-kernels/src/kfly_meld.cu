// Fused KFly target-tap melding CUDA kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef KM_THREADS
#define KM_THREADS 128u
#endif

namespace {

TESSERA_FN float km_ld1(const void* p, u64 o, bool bf16) {
    return bf16 ? prim::from_bf16(static_cast<const u16*>(p)[o]) : static_cast<const float*>(p)[o];
}
TESSERA_FN void km_st1(void* p, u64 o, bool bf16, float v) {
    if (bf16) static_cast<u16*>(p)[o] = prim::to_bf16(v); else static_cast<float*>(p)[o] = v;
}
TESSERA_FN float4 km_ld4(const void* p, u64 o, bool bf16) {
    if (!bf16) return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + o);
    uint2 u = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + o);
    return make_float4(prim::from_bf16(u16(u.x)), prim::from_bf16(u16(u.x >> 16u)),
                       prim::from_bf16(u16(u.y)), prim::from_bf16(u16(u.y >> 16u)));
}
TESSERA_FN float km_wdot4(float4 a, float4 b) {
    float v = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
#pragma unroll
    for (u32 d = 16u; d > 0u; d >>= 1u) v += __shfl_xor_sync(0xffffffffu, v, static_cast<int>(d));
    return v;
}
TESSERA_FN float4 km_scaled4(const void* x, const void* s, u64 ro, u32 c, bool xb, bool sb) {
    float4 a = km_ld4(x, ro + c, xb), b = km_ld4(s, c, sb);
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
TESSERA_FN void km_tail(const void* x, void* o, u64 ro, u32 mw, u32 tw, u32 tid, bool xb, bool ob) {
    for (u32 t = tid; t < tw - mw; t += KM_THREADS) km_st1(o, ro + mw + t, ob, km_ld1(x, ro + mw + t, xb));
}

template <bool HAS_SIGN>
TESSERA_FN void kfly_l3_body(const void* __restrict__ x, const void* __restrict__ in_signs,
                             const void* __restrict__ h128, const u32* __restrict__ top_ids,
                             const void* __restrict__ swap_tbl, const void* __restrict__ sign_tbl,
                             void* __restrict__ out, u32 rows, u32 mw, u32 tw, u32 topk,
                             u32 experts, u32 flags) {
    const u32 hb = mw >> 8u, row = blockIdx.x / hb;
    if (row >= rows) return;
    const u32 pair = blockIdx.x - row * hb, hw = mw >> 1u;
    const u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const bool xb = flags & 1u, sb = flags & 2u, hb16 = flags & 4u, ob = flags & 8u;
    const u64 ro = static_cast<u64>(row) * static_cast<u64>(tw);
    const u32 ca4 = (pair << 7u) + (lane << 2u), cb4 = ca4 + hw;
    const float4 xa = km_scaled4(x, in_signs, ro, ca4, xb, sb);
    const float4 xb4 = km_scaled4(x, in_signs, ro, cb4, xb, sb);

    __shared__ float sa[128], sbuf[128];
#pragma unroll 4
    for (u32 k = 0u; k < 32u; ++k) {
        const u32 j = (warp << 5u) + k;
        const float4 wv = km_ld4(h128, (static_cast<u64>(j) << 7u) + (lane << 2u), hb16);
        const float da = km_wdot4(xa, wv), db = km_wdot4(xb4, wv);
        if (lane == 0u) { sa[j] = da; sbuf[j] = db; }
    }
    __syncthreads();

    u32 e = top_ids[static_cast<u64>(row) * static_cast<u64>(topk)];
    if (e >= experts) e = 0u;
    const float sw = km_ld1(swap_tbl, static_cast<u64>(e), (flags & 16u) != 0u);
    const float la = sa[tid], lb = sbuf[tid];
    float oa = fmaf(lb - la, sw, la), ob_v = fmaf(la - lb, sw, lb);
    const u32 ca = (pair << 7u) + tid, cb = ca + hw;
    if (HAS_SIGN) {
        const u64 so = static_cast<u64>(e) * static_cast<u64>(mw);
        const bool sgb = (flags & 32u) != 0u;
        oa *= km_ld1(sign_tbl, so + ca, sgb);
        ob_v *= km_ld1(sign_tbl, so + cb, sgb);
    }
    km_st1(out, ro + ca, ob, oa);
    km_st1(out, ro + cb, ob, ob_v);
    if (pair == 0u) km_tail(x, out, ro, mw, tw, tid, xb, ob);
}

}  // namespace

extern "C" __global__ __launch_bounds__(KM_THREADS) void cuda_kfly_meld_linear(
    const void* __restrict__ x, const void* __restrict__ in_signs, const void* __restrict__ h128,
    void* __restrict__ out, u32 rows, u32 mw, u32 tw, u32 flags) {
    const u32 blocks = mw >> 7u, row = blockIdx.x / blocks;
    if (row >= rows) return;
    const u32 b = blockIdx.x - row * blocks, tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const bool xb = flags & 1u, sb = flags & 2u, hb16 = flags & 4u, ob = flags & 8u;
    const u64 ro = static_cast<u64>(row) * static_cast<u64>(tw);
    const float4 xv = km_scaled4(x, in_signs, ro, (b << 7u) + (lane << 2u), xb, sb);
    __shared__ float smem[128];
#pragma unroll 4
    for (u32 k = 0u; k < 32u; ++k) {
        const u32 j = (warp << 5u) + k;
        const float sum = km_wdot4(xv, km_ld4(h128, (static_cast<u64>(j) << 7u) + (lane << 2u), hb16));
        if (lane == 0u) smem[j] = sum;
    }
    __syncthreads();
    km_st1(out, ro + (b << 7u) + tid, ob, smem[tid]);
    if (b == 0u) km_tail(x, out, ro, mw, tw, tid, xb, ob);
}
extern "C" __global__ __launch_bounds__(KM_THREADS) void cuda_kfly_meld_l3(
    const void* __restrict__ x, const void* __restrict__ in_signs, const void* __restrict__ h128,
    const u32* __restrict__ top_ids, const void* __restrict__ swap_tbl, void* __restrict__ out,
    u32 rows, u32 mw, u32 tw, u32 topk, u32 experts, u32 flags) {
    kfly_l3_body<false>(x, in_signs, h128, top_ids, swap_tbl, nullptr, out, rows, mw, tw, topk, experts, flags);
}
extern "C" __global__ __launch_bounds__(KM_THREADS) void cuda_kfly_meld_l3_sign(
    const void* __restrict__ x, const void* __restrict__ in_signs, const void* __restrict__ h128,
    const u32* __restrict__ top_ids, const void* __restrict__ swap_tbl, const void* __restrict__ sign_tbl,
    void* __restrict__ out, u32 rows, u32 mw, u32 tw, u32 topk, u32 experts, u32 flags) {
    kfly_l3_body<true>(x, in_signs, h128, top_ids, swap_tbl, sign_tbl, out, rows, mw, tw, topk, experts, flags);
}

#endif  // defined(TESSERA_CUDA)
