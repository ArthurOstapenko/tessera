// Fused KFly target-tap melding CUDA kernels.
#include <tessera/1/core>
#if defined(TESSERA_CUDA)
namespace {
using namespace tessera;
#ifndef KM_THREADS
#define KM_THREADS 128u
#endif
#ifndef KM_TC
#define KM_TC 1u
#endif
#ifndef KM_TC_BLOCKS
#define KM_TC_BLOCKS 4u
#endif
TESSERA_FN float km_ld1(const void* p, u64 o, bool b) { return b ? prim::from_bf16(static_cast<const u16*>(p)[o]) : static_cast<const float*>(p)[o]; }
TESSERA_FN void km_st1(void* p, u64 o, bool b, float v) { if (b) static_cast<u16*>(p)[o] = prim::to_bf16(v); else static_cast<float*>(p)[o] = v; }
TESSERA_FN float2 km_ld2(const void* p, u64 o, bool b) {
    if (!b) return *reinterpret_cast<const float2*>(static_cast<const float*>(p) + o);
    u32 u = *reinterpret_cast<const u32*>(static_cast<const u16*>(p) + o);
    return make_float2(prim::from_bf16(u16(u)), prim::from_bf16(u16(u >> 16u)));
}
TESSERA_FN void km_st2(void* p, u64 o, bool b, float x, float y) {
    if (b) *reinterpret_cast<u32*>(static_cast<u16*>(p) + o) = prim::to_bf16x2(x, y);
    else *reinterpret_cast<float2*>(static_cast<float*>(p) + o) = make_float2(x, y);
}
TESSERA_FN float4 km_ld4(const void* p, u64 o, bool b) {
    if (!b) return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + o);
    uint2 u = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + o);
    return make_float4(prim::from_bf16(u16(u.x)), prim::from_bf16(u16(u.x >> 16u)), prim::from_bf16(u16(u.y)), prim::from_bf16(u16(u.y >> 16u)));
}
TESSERA_FN float km_wdot4(float4 a, float4 b) {
    float v = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
#pragma unroll
    for (u32 d = 16u; d > 0u; d >>= 1u) v += __shfl_xor_sync(0xffffffffu, v, int(d));
    return v;
}
TESSERA_FN float4 km_sc4(const void* x, const void* s, u64 ro, u32 c, bool xb, bool sb) {
    float4 a = km_ld4(x, ro + c, xb), b = km_ld4(s, c, sb);
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
TESSERA_FN void km_tail(const void* x, void* o, u64 ro, u32 mw, u32 tw, u32 tid, bool xb, bool ob) {
    for (u32 t = tid; t < tw - mw; t += KM_THREADS) km_st1(o, ro + mw + t, ob, km_ld1(x, ro + mw + t, xb));
}
template <u32 KIND>
TESSERA_FN void kfly_sc(const void* __restrict__ x, const void* __restrict__ s, const void* __restrict__ h,
    const u32* __restrict__ ids, const void* __restrict__ swt, const void* __restrict__ sgt,
    void* __restrict__ out, u32 rows, u32 mw, u32 tw, u32 topk, u32 experts, u32 flags) {
    constexpr bool L3 = KIND > 0u;
    const u32 per = L3 ? (mw >> 8u) : (mw >> 7u), row = blockIdx.x / per;
    if (row >= rows) return;
    const u32 b = blockIdx.x - row * per, hw = mw >> 1u, tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const bool xb = flags & 1u, sb = flags & 2u, hb = flags & 4u, ob = flags & 8u;
    const u64 ro = u64(row) * u64(tw); const u32 ca4 = (b << 7u) + (lane << 2u);
    const float4 xa = km_sc4(x, s, ro, ca4, xb, sb), xb4 = L3 ? km_sc4(x, s, ro, ca4 + hw, xb, sb) : make_float4(0, 0, 0, 0);
    __shared__ float sa[128], sbuf[L3 ? 128 : 1];
#pragma unroll 4
    for (u32 k = 0u; k < 32u; ++k) {
        const u32 j = (warp << 5u) + k; const float4 wv = km_ld4(h, (u64(j) << 7u) + (lane << 2u), hb);
        const float da = km_wdot4(xa, wv), db = L3 ? km_wdot4(xb4, wv) : 0.f;
        if (lane == 0u) { sa[j] = da; if constexpr (L3) sbuf[j] = db; }
    }
    __syncthreads();
    const u32 ca = (b << 7u) + tid;
    if constexpr (L3) {
        u32 e = ids[u64(row) * u64(topk)]; if (e >= experts) e = 0u;
        const float sw = km_ld1(swt, u64(e), (flags & 16u) != 0u), la = sa[tid], lb = sbuf[tid];
        float oa = fmaf(lb - la, sw, la), ov = fmaf(la - lb, sw, lb);
        if constexpr (KIND == 2u) { const u64 so = u64(e) * u64(mw); const bool sgb = (flags & 32u) != 0u; oa *= km_ld1(sgt, so + ca, sgb); ov *= km_ld1(sgt, so + ca + hw, sgb); }
        km_st1(out, ro + ca, ob, oa); km_st1(out, ro + ca + hw, ob, ov);
    } else { (void)ids; (void)swt; (void)sgt; (void)topk; (void)experts; km_st1(out, ro + ca, ob, sa[tid]); }
    if (b == 0u) km_tail(x, out, ro, mw, tw, tid, xb, ob);
}
#if KM_TC && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
TESSERA_FN void km_stx(u16 d[136], const void* x, const void* s, u64 ro, u32 cb, u32 k4, bool xb, bool sb) {
    float4 v = km_sc4(x, s, ro, cb + (k4 << 2u), xb, sb);
    *reinterpret_cast<uint2*>(&d[k4 << 2u]) = make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
}
template <u32 KIND>
TESSERA_FN void kfly_tc(const void* __restrict__ x, const void* __restrict__ s, const void* __restrict__ h,
    const u32* __restrict__ ids, const void* __restrict__ swt, const void* __restrict__ sgt,
    void* __restrict__ out, u32 rows, u32 mw, u32 tw, u32 topk, u32 experts, u32 flags) {
    constexpr bool L3 = KIND > 0u;
    const u32 per = L3 ? (mw >> 8u) : (mw >> 7u), hw = mw >> 1u, tot = rows * per, tile = L3 ? 8u : 16u, g0 = blockIdx.x * tile;
    if (g0 >= tot) return;
    const u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, k4 = tid & 31u, roff = tid >> 5u;
    const bool xb = flags & 1u, sb = flags & 2u, hb = (flags & 4u) != 0u, ob = flags & 8u;
    __shared__ u16 sx[16][136];
#pragma unroll
    for (u32 it = 0u; it < (L3 ? 2u : 4u); ++it) {
        const u32 i = roff + (it << 2u), gi = g0 + i;
        if (gi < tot) {
            const u32 row = gi / per, blk = gi - row * per; const u64 ro = u64(row) * u64(tw);
            km_stx(sx[i], x, s, ro, blk << 7u, k4, xb, sb);
            if constexpr (L3) km_stx(sx[i + 8u], x, s, ro, (blk << 7u) + hw, k4, xb, sb);
        } else { *reinterpret_cast<uint2*>(&sx[i][k4 << 2u]) = make_uint2(0u, 0u); if constexpr (L3) *reinterpret_cast<uint2*>(&sx[i + 8u][k4 << 2u]) = make_uint2(0u, 0u); }
    }
    __syncthreads();
    float acc[4][4] = {}; const u32 g = lane >> 2u, t = lane & 3u, nb = warp << 5u;
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ++ks) {
        const u32 kl = (ks << 4u) + (t << 1u);
        const u32 a[4] = {*reinterpret_cast<const u32*>(&sx[g][kl]), *reinterpret_cast<const u32*>(&sx[g + 8u][kl]), *reinterpret_cast<const u32*>(&sx[g][kl + 8u]), *reinterpret_cast<const u32*>(&sx[g + 8u][kl + 8u])};
#pragma unroll
        for (u32 nt = 0u; nt < 4u; ++nt) {
            const u64 ho = u64(nb + (nt << 3u) + g) * 128ull + kl; u32 b[2];
            if (hb) { const u16* hp = static_cast<const u16*>(h) + ho; b[0] = __ldg(reinterpret_cast<const u32*>(hp)); b[1] = __ldg(reinterpret_cast<const u32*>(hp + 8u)); }
            else { const float* hp = static_cast<const float*>(h) + ho; float2 f0 = __ldg(reinterpret_cast<const float2*>(hp)), f1 = __ldg(reinterpret_cast<const float2*>(hp + 8u)); b[0] = prim::to_bf16x2(f0.x, f0.y); b[1] = prim::to_bf16x2(f1.x, f1.y); }
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        }
    }
    if constexpr (L3) {
        const u32 gp = g0 + g;
        if (gp < tot) {
            const u32 row = gp / per, pair = gp - row * per, ca = pair << 7u, cb = ca + hw;
            const u64 ro = u64(row) * u64(tw); u32 e = ids[u64(row) * u64(topk)]; if (e >= experts) e = 0u;
            const float sw = km_ld1(swt, u64(e), (flags & 16u) != 0u); const u64 so = u64(e) * u64(mw); const bool sgb = (flags & 32u) != 0u;
#pragma unroll
            for (u32 nt = 0u; nt < 4u; ++nt) {
                const u32 col = nb + (nt << 3u) + (t << 1u);
                float oa0 = fmaf(acc[nt][2] - acc[nt][0], sw, acc[nt][0]), oa1 = fmaf(acc[nt][3] - acc[nt][1], sw, acc[nt][1]);
                float ob0 = fmaf(acc[nt][0] - acc[nt][2], sw, acc[nt][2]), ob1 = fmaf(acc[nt][1] - acc[nt][3], sw, acc[nt][3]);
                if constexpr (KIND == 2u) { float2 sa2 = km_ld2(sgt, so + ca + col, sgb), sb2 = km_ld2(sgt, so + cb + col, sgb); oa0 *= sa2.x; oa1 *= sa2.y; ob0 *= sb2.x; ob1 *= sb2.y; }
                km_st2(out, ro + ca + col, ob, oa0, oa1); km_st2(out, ro + cb + col, ob, ob0, ob1);
            }
        }
    } else {
        (void)ids; (void)swt; (void)sgt; (void)topk; (void)experts;
#pragma unroll
        for (u32 hf = 0u; hf < 2u; ++hf) {
            const u32 gc = g0 + g + (hf << 3u);
            if (gc < tot) {
                const u32 row = gc / per, blk = gc - row * per; const u64 base = u64(row) * u64(tw) + (blk << 7u);
#pragma unroll
                for (u32 nt = 0u; nt < 4u; ++nt) km_st2(out, base + nb + (nt << 3u) + (t << 1u), ob, acc[nt][hf << 1u], acc[nt][(hf << 1u) | 1u]);
            }
        }
    }
    if (tw > mw) for (u32 i = 0u; i < tile && g0 + i < tot; ++i)
        if ((g0 + i) % per == 0u) km_tail(x, out, u64((g0 + i) / per) * u64(tw), mw, tw, tid, xb, ob);
}
#endif
}  // namespace
using tessera::u32;
#define KM_SC_CALL(K, ...) kfly_sc<K>(__VA_ARGS__)
#if KM_TC && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define KM_TC_CALL(K, ...) kfly_tc<K>(__VA_ARGS__)
#else
#define KM_TC_CALL(K, ...) ((void)0)
#endif
#define KM_LIN(N, B, C) extern "C" __global__ B void N(const void* __restrict__ x, const void* __restrict__ s, const void* __restrict__ h, void* __restrict__ o, u32 r, u32 mw, u32 tw, u32 fl) { C(0u, x, s, h, nullptr, nullptr, nullptr, o, r, mw, tw, 0u, 0u, fl); }
#define KM_L3(N, B, C) extern "C" __global__ B void N(const void* __restrict__ x, const void* __restrict__ s, const void* __restrict__ h, const u32* __restrict__ ids, const void* __restrict__ sw, void* __restrict__ o, u32 r, u32 mw, u32 tw, u32 tk, u32 ex, u32 fl) { C(1u, x, s, h, ids, sw, nullptr, o, r, mw, tw, tk, ex, fl); }
#define KM_L3S(N, B, C) extern "C" __global__ B void N(const void* __restrict__ x, const void* __restrict__ s, const void* __restrict__ h, const u32* __restrict__ ids, const void* __restrict__ sw, const void* __restrict__ sg, void* __restrict__ o, u32 r, u32 mw, u32 tw, u32 tk, u32 ex, u32 fl) { C(2u, x, s, h, ids, sw, sg, o, r, mw, tw, tk, ex, fl); }
KM_LIN(cuda_kfly_meld_linear, __launch_bounds__(KM_THREADS), KM_SC_CALL)
KM_L3(cuda_kfly_meld_l3, __launch_bounds__(KM_THREADS), KM_SC_CALL)
KM_L3S(cuda_kfly_meld_l3_sign, __launch_bounds__(KM_THREADS), KM_SC_CALL)
KM_LIN(cuda_kfly_meld_linear_tc, __launch_bounds__(KM_THREADS, KM_TC_BLOCKS), KM_TC_CALL)
KM_L3(cuda_kfly_meld_l3_tc, __launch_bounds__(KM_THREADS, KM_TC_BLOCKS), KM_TC_CALL)
KM_L3S(cuda_kfly_meld_l3_sign_tc, __launch_bounds__(KM_THREADS, KM_TC_BLOCKS), KM_TC_CALL)
#endif
