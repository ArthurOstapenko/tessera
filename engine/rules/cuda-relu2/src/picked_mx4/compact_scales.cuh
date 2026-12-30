// Lossless 1-bit/2-bit UE8M0 compact scale decode helpers.
#if defined(TESSERA_CUDA)

using namespace tessera;

#ifndef PMX4_EVICT
#define PMX4_EVICT 1
#endif

static __device__ __forceinline__ float pmx4_e8m0(u32 eb) { return __uint_as_float(eb << 23u); }

static __device__ __forceinline__ float pmx4_ld_gate(const void* gates, u32 p_idx, u32 g_bf16) {
    return g_bf16 ? __uint_as_float(u32(__ldg(static_cast<const u16*>(gates) + p_idx)) << 16u)
                  : __ldg(static_cast<const float*>(gates) + p_idx);
}

template <u32 N, bool UNROLL, typename Fn>
static __device__ __forceinline__ void pmx4_for(Fn&& fn) {
    if constexpr (UNROLL) {
#pragma unroll
        for (u32 i = 0u; i < N; i++) fn(i);
    } else {
#pragma unroll 1
        for (u32 i = 0u; i < N; i++) fn(i);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ u64 pmx4_ev_pol() { u64 pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol; }
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && PMX4_EVICT == 3
#define PMX4_LD_POL(op, outs) asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint." op " " outs
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && PMX4_EVICT >= 2
#define PMX4_LD_POL(op, outs) asm("ld.global.L1::no_allocate.L2::cache_hint." op " " outs
#endif

static __device__ __forceinline__ uint4 pmx4_ld4(const void* p) {
#if defined(PMX4_LD_POL)
    u32 a, b, c, d; PMX4_LD_POL("v4.u32", "{%0,%1,%2,%3}, [%4], %5;") : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p), "l"(pmx4_ev_pol())); return make_uint4(a, b, c, d);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && PMX4_EVICT != 0
    u32 a, b, c, d; asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p)); return make_uint4(a, b, c, d);
#else
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}
static __device__ __forceinline__ u32 pmx4_ld1(const void* p) {
#if defined(PMX4_LD_POL)
    u32 d; PMX4_LD_POL("u32", "%0, [%1], %2;") : "=r"(d) : "l"(p), "l"(pmx4_ev_pol())); return d;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && PMX4_EVICT != 0
    u32 d; asm("ld.global.cs.u32 %0, [%1];" : "=r"(d) : "l"(p)); return d;
#else
    return __ldg(reinterpret_cast<const u32*>(p));
#endif
}
static __device__ __forceinline__ uint2 pmx4_ld2(const void* p) {
#if defined(PMX4_LD_POL)
    uint2 d; PMX4_LD_POL("v2.u32", "{%0,%1}, [%2], %3;") : "=r"(d.x), "=r"(d.y) : "l"(p), "l"(pmx4_ev_pol())); return d;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && PMX4_EVICT != 0
    uint2 d; asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(d.x), "=r"(d.y) : "l"(p)); return d;
#else
    return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}
#undef PMX4_LD_POL

static __device__ __forceinline__ void pmx4_e2m1_h4(u32 q, u32& h0, u32& h1, u32& h2, u32& h3) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    asm("{.reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; "
        "cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3;}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(q));
#else
    auto dec = [](u32 x) {
        u32 v = ((x & 0x00080008u) << 12u) | ((x & 0x00070007u) << 9u);
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(v) : "r"(v), "r"(0x74007400u));
        return v;
    };
    u32 h04 = dec(q), h15 = dec(q >> 4u), h26 = dec(q >> 8u), h37 = dec(q >> 12u);
    h0 = (h04 & 0xFFFFu) | ((h15 & 0xFFFFu) << 16u); h1 = (h26 & 0xFFFFu) | ((h37 & 0xFFFFu) << 16u);
    h2 = (h04 >> 16u) | (h15 & 0xFFFF0000u); h3 = (h26 >> 16u) | (h37 & 0xFFFF0000u);
#endif
}

static __device__ __forceinline__ void pmx4_zero_out(mma::y_t* out, u32 k, u32 n) {
    u64 idx = u64(blockIdx.x) * blockDim.x + threadIdx.x;
#if defined(Y_BF16)
    u64 total_v4 = (u64(k) * n) >> 3u;
#else
    u64 total_v4 = (u64(k) * n) >> 2u;
#endif
    if (idx < total_v4) reinterpret_cast<uint4*>(out)[idx] = make_uint4(0u, 0u, 0u, 0u);
}
static __device__ __forceinline__ u32 pmx4_ld_u32_ua(const u8* p) { return u32(p[0]) | (u32(p[1]) << 8u) | (u32(p[2]) << 16u) | (u32(p[3]) << 24u); }
static __device__ __forceinline__ u32 pmx4_cs_unpack4(u32 base4, u32 m0, u32 m1) {
    return base4 + (((m0 & 0xFu) * 0x00204081u) & 0x01010101u) + (((m1 & 0xFu) * 0x00408102u) & 0x02020202u);
}

static __device__ __forceinline__ u32 pmx4_cs_ld4_tail(const u8* s_raw, u32 off, u32 k_blks, u32 fill) {
    if (off + 4u <= k_blks) {
        const u8* p = s_raw + u64(off);
        return ((reinterpret_cast<u64>(p) & 3ull) == 0ull) ? pmx4_ld1(p) : pmx4_ld_u32_ua(p);
    }
    u32 v = 0u;
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) { u32 b = off + j; v |= ((b < k_blks) ? u32(__ldg(s_raw + b)) : fill) << (j << 3u); }
    return v;
}

#if defined(PMX4_CS) && PMX4_CS == 1
#define PMX4_CS_P1 , const u32* cs_p
#define PMX4_CS_P2 , const u32* csg_p, const u32* csu_p
#define PMX4_CS_G csg_p
#define PMX4_CS_U csu_p
#define PMX4_CS_W cs_p

struct Pmx4CsView { const u32* desc; u32 count, stride; };
static __device__ __forceinline__ bool pmx4_cs_on(const Pmx4CsView& cs) { return cs.desc != nullptr; }
static __device__ __forceinline__ Pmx4CsView pmx4_cs_view(const u32* cs, u32 count, u32 stride, u32) { return Pmx4CsView{cs, count, stride}; }
static __device__ __forceinline__ u32 pmx4_cs_nw(u32 k_blks) { return (k_blks + 31u) >> 5u; }
template <bool GT22 = false>
static __device__ __forceinline__ u32 pmx4_cs_rw(u32 k_blks) {
#if defined(PMX4_K32) && PMX4_K32 == 1
    return 1u + pmx4_cs_nw(k_blks);
#else
    return (GT22 || k_blks > 22u) ? (1u + pmx4_cs_nw(k_blks)) : 1u;
#endif
}
template <bool GT22 = false>
static __device__ __forceinline__ const u32* pmx4_cs_rp(const Pmx4CsView& cs, u32 e, u32 row, u32 stride, u32 k_blks) { return cs.desc + (u64(e) * u64(stride) + u64(row)) * u64(pmx4_cs_rw<GT22>(k_blks)); }
static __device__ __forceinline__ u32 pmx4_cs_desc_in(const Pmx4CsView& cs, u32 e, u32 row, u32 stride) { return cs.desc ? __ldg(cs.desc + u64(e) * u64(stride) + u64(row)) : 3u; }
static __device__ __forceinline__ uint4 pmx4_cs_desc4(const Pmx4CsView& cs, u32 e, u32 row, u32 stride) {
    if (!cs.desc) return make_uint4(3u, 3u, 3u, 3u);
    u64 off = u64(e) * u64(stride) + u64(row); const u32* p = cs.desc + off;
    return ((off & 3ull) == 0ull) ? __ldg(reinterpret_cast<const uint4*>(p)) : make_uint4(__ldg(p), __ldg(p + 1u), __ldg(p + 2u), __ldg(p + 3u));
}
static __device__ __forceinline__ const u32* pmx4_cs_ovf_p(const u32* cs_p, u32 count, u32 stride, u32 rw) { return cs_p + ((u64(count) * u64(stride) * u64(rw) + 3ull) & ~3ull); }
static __device__ __forceinline__ uint2 pmx4_cs_ovf2(const u32* cs_p, u32 count, u32 stride, u32 d) { return __ldg(reinterpret_cast<const uint2*>(pmx4_cs_ovf_p(cs_p, count, stride, 1u)) + u64(d >> 10u)); }
static __device__ __forceinline__ u32 pmx4_cs_ovf_w(const Pmx4CsView& cs, u32 d, u32 stride, u32 cw, u32 k_blks) {
    u32 nw = pmx4_cs_nw(k_blks); return __ldg(pmx4_cs_ovf_p(cs.desc, cs.count, stride, 1u + nw) + u64(d >> 10u) * u64(nw) + u64(cw));
}
static __device__ __forceinline__ void pmx4_cs_ld_hdr(const Pmx4CsView& cs, u32 e, u32 row, u32 stride, u32 cw, u32 k_blks, u32& d, u32& w0) {
    const u32* rp = pmx4_cs_rp(cs, e, row, stride, k_blks); d = __ldg(rp);
#if defined(PMX4_K32) && PMX4_K32 == 1
    w0 = __ldg(rp + 1u + u64(cw));
#else
    if (k_blks > 22u) w0 = __ldg(rp + 1u + u64(cw));
#endif
}
template <bool GT22 = false>
static __device__ __forceinline__ void pmx4_cs_chunk_bits(const Pmx4CsView& cs, u32 d, u32 e, u32 row, u32 stride, u32 cw, u32 k_blks, u32& w0, u32& w1) {
    w0 = 0u; w1 = 0u; u32 mode = d & 3u; if (mode == 0u || mode == 3u) return;
#if !defined(PMX4_K32) || PMX4_K32 == 0
    if constexpr (!GT22) {
        if (k_blks <= 22u) { if (mode == 1u) w0 = d >> 10u; else { uint2 ov = pmx4_cs_ovf2(cs.desc, cs.count, stride, d); w0 = ov.x; w1 = ov.y; } return; }
    }
#endif
    w0 = __ldg(pmx4_cs_rp<GT22>(cs, e, row, stride, k_blks) + 1u + u64(cw));
    if (mode == 2u) w1 = pmx4_cs_ovf_w(cs, d, stride, cw, k_blks);
}
static __device__ __forceinline__ u32 pmx4_cs_byte(const Pmx4CsView& cs, u32 d, const u8* s_raw, u32 bi) {
    u32 mode = d & 3u; if (mode == 3u) return u32(__ldg(s_raw + bi));
    u32 base = (d >> 2u) & 0xFFu; if (mode == 0u) return base;
    if (mode == 1u) return base + ((d >> (10u + bi)) & 1u);
    uint2 ov = pmx4_cs_ovf2(cs.desc, cs.count, cs.stride, d);
    return base + ((ov.x >> bi) & 1u) + (((ov.y >> bi) & 1u) << 1u);
}
static __device__ __forceinline__ void pmx4_cs_row(const Pmx4CsView& cs, u32 d, const u8* s_raw, u8* dst, u32 k_blks) {
    u32 mode = d & 3u; if (mode == 3u) { for (u32 b = 0u; b < k_blks; b++) dst[b] = __ldg(s_raw + b); return; }
    u32 base = (d >> 2u) & 0xFFu, base4 = base * 0x01010101u, w0 = 0u, w1 = 0u;
    if (mode == 1u) w0 = d >> 10u;
    else if (mode == 2u) { uint2 ov = pmx4_cs_ovf2(cs.desc, cs.count, cs.stride, d); w0 = ov.x; w1 = ov.y; }
    u32 b = 0u;
    for (; b + 4u <= k_blks; b += 4u) {
        u32 v = pmx4_cs_unpack4(base4, w0 >> b, w1 >> b);
        dst[b] = u8(v); dst[b + 1u] = u8(v >> 8u); dst[b + 2u] = u8(v >> 16u); dst[b + 3u] = u8(v >> 24u);
    }
    for (; b < k_blks; b++) dst[b] = u8(base + ((w0 >> b) & 1u) + (((w1 >> b) & 1u) << 1u));
}
#else
#define PMX4_CS_P1
#define PMX4_CS_P2
#define PMX4_CS_G nullptr
#define PMX4_CS_U nullptr
#define PMX4_CS_W nullptr
struct Pmx4CsView {};
static __device__ __forceinline__ bool pmx4_cs_on(const Pmx4CsView&) { return false; }
static __device__ __forceinline__ Pmx4CsView pmx4_cs_view(const u32*, u32, u32, u32) { return Pmx4CsView{}; }
static __device__ __forceinline__ u32 pmx4_cs_desc_in(const Pmx4CsView&, u32, u32, u32) { return 3u; }
static __device__ __forceinline__ uint4 pmx4_cs_desc4(const Pmx4CsView&, u32, u32, u32) { return make_uint4(3u, 3u, 3u, 3u); }
static __device__ __forceinline__ u32 pmx4_cs_ovf_w(const Pmx4CsView&, u32, u32, u32, u32) { return 0u; }
static __device__ __forceinline__ void pmx4_cs_ld_hdr(const Pmx4CsView&, u32, u32, u32, u32, u32, u32&, u32&) {}
template <bool GT22 = false>
static __device__ __forceinline__ void pmx4_cs_chunk_bits(const Pmx4CsView&, u32, u32, u32, u32, u32, u32, u32& w0, u32& w1) { w0 = 0u; w1 = 0u; }
static __device__ __forceinline__ u32 pmx4_cs_byte(const Pmx4CsView&, u32, const u8* s_raw, u32 bi) { return u32(__ldg(s_raw + bi)); }
static __device__ __forceinline__ void pmx4_cs_row(const Pmx4CsView&, u32, const u8*, u8*, u32) {}
#endif

static __device__ __forceinline__ u32 pmx4_cs_raw4(const u8* s_raw, u32 off, u32 k_blks) {
#if defined(PMX4_K32) && PMX4_K32 == 1
    (void)k_blks; return pmx4_ld1(s_raw + u64(off));
#else
    return pmx4_cs_ld4_tail(s_raw, off, k_blks, 0x7Fu);
#endif
}
static __device__ __forceinline__ void pmx4_cs_pf32(const Pmx4CsView& cs, const u8* s_raw, u32 e, u32 row, u32 stride, u32 b0, u32 k_blks, u32 lane, u32& pd, u32& pw0) {
    pd = 3u; pw0 = 0u; if (lane >= 8u) return;
    if (pmx4_cs_on(cs)) { pmx4_cs_ld_hdr(cs, e, row, stride, b0 >> 5u, k_blks, pd, pw0); return; }
    pw0 = pmx4_cs_raw4(s_raw, b0 + (lane << 2u), k_blks);
}
static __device__ __forceinline__ u32 pmx4_cs_fin32(const Pmx4CsView& cs, u32 pd, u32 pw0, const u8* s_raw, u32 stride, u32 b0, u32 k_blks, u32 lane) {
#if defined(PMX4_CS) && PMX4_CS == 1
    u32 mode = pd & 3u;
    if (mode == 3u) return pmx4_cs_on(cs) ? pmx4_cs_raw4(s_raw, b0 + (lane << 2u), k_blks) : pw0;
    u32 base4 = ((pd >> 2u) & 0xFFu) * 0x01010101u; if (mode == 0u) return base4;
    u32 w0 = pw0, w1 = 0u;
#if !defined(PMX4_K32) || PMX4_K32 == 0
    if (k_blks <= 22u) { if (mode == 1u) w0 = pd >> 10u; else { uint2 ov = pmx4_cs_ovf2(cs.desc, cs.count, stride, pd); w0 = ov.x; w1 = ov.y; } } else
#endif
    if (mode == 2u) w1 = pmx4_cs_ovf_w(cs, pd, stride, b0 >> 5u, k_blks);
    return pmx4_cs_unpack4(base4, w0 >> (lane << 2u), w1 >> (lane << 2u));
#else
    (void)cs; (void)pd; (void)s_raw; (void)stride; (void)b0; (void)k_blks; (void)lane; return pw0;
#endif
}
static __device__ __forceinline__ u32 pmx4_cs_ld32(const Pmx4CsView& cs, const u8* s_raw, u32 e, u32 row, u32 stride, u32 b0, u32 k_blks, u32 lane) {
    u32 pd, pw0; pmx4_cs_pf32(cs, s_raw, e, row, stride, b0, k_blks, lane, pd, pw0);
    return (lane < 8u) ? pmx4_cs_fin32(cs, pd, pw0, s_raw, stride, b0, k_blks, lane) : 0u;
}
static __device__ __forceinline__ void pmx4_cs_ld_dw0(const Pmx4CsView& cs, u32 e, u32 row, u32 stride, u32 k_blks, u32 s_half, u32& d, u32& w0) {
    d = 3u; w0 = 0u;
    if (pmx4_cs_on(cs) && s_half == 0u) pmx4_cs_ld_hdr(cs, e, row, stride, 0u, k_blks, d, w0);
    if (pmx4_cs_on(cs)) d = __shfl_sync(0xFFFFFFFFu, d, threadIdx.x & 30u);
}

// Loads 16 UE8M0 scale bytes using hoisted descriptor.
template <bool GT22 = false>
static __device__ __forceinline__ uint4 pmx4_cs_ld16_d(
    const Pmx4CsView& cs, u32 d, const u8* s_raw, u32 e, u32 row, u32 stride, u32 b0, u32 s_half,
    u32 k_blks, u32 w0_pre = 0u, bool has_w0 = false) {
    u32 mode = d & 3u, w0 = has_w0 ? w0_pre : 0u, w1 = 0u;
    if (s_half == 0u && (mode == 1u || mode == 2u)) {
        if (!has_w0) pmx4_cs_chunk_bits<GT22>(cs, d, e, row, stride, b0 >> 5u, k_blks, w0, w1);
        else if (mode == 2u) w1 = pmx4_cs_ovf_w(cs, d, stride, b0 >> 5u, k_blks);
    }
    w0 = __shfl_sync(0xFFFFFFFFu, w0, threadIdx.x & 30u); w1 = __shfl_sync(0xFFFFFFFFu, w1, threadIdx.x & 30u);
    if (mode == 3u) {
        u32 off = b0 + (s_half << 4u);
#if defined(PMX4_K32) && PMX4_K32 == 1
        (void)k_blks; return pmx4_ld4(s_raw + u64(off));
#else
        if (off >= k_blks) return make_uint4(0u, 0u, 0u, 0u);
        const u8* p = s_raw + u64(off);
        if (off + 16u <= k_blks && (reinterpret_cast<u64>(p) & 15ull) == 0ull) return pmx4_ld4(p);
        return make_uint4(pmx4_cs_ld4_tail(s_raw, off, k_blks, 0u), pmx4_cs_ld4_tail(s_raw, off + 4u, k_blks, 0u),
                          pmx4_cs_ld4_tail(s_raw, off + 8u, k_blks, 0u), pmx4_cs_ld4_tail(s_raw, off + 12u, k_blks, 0u));
#endif
    }
    u32 base4 = ((d >> 2u) & 0xFFu) * 0x01010101u;
    if (mode == 0u) return make_uint4(base4, base4, base4, base4);
    u32 m0 = w0 >> (s_half << 4u), m1 = w1 >> (s_half << 4u);
    return make_uint4(pmx4_cs_unpack4(base4, m0, m1), pmx4_cs_unpack4(base4, m0 >> 4u, m1 >> 4u),
                      pmx4_cs_unpack4(base4, m0 >> 8u, m1 >> 8u), pmx4_cs_unpack4(base4, m0 >> 12u, m1 >> 12u));
}

#endif
