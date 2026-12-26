#pragma once
// Blackwell INT8 m16n8k32 prefill path for BOOK_PMUL1X_F16 and BOOK_MUL1_F16.
#if defined(TESSERA_CUDA) && defined(PF_INT8_F16) && PF_INT8_F16 != 0

namespace pf_s8 {

using namespace tessera;

constexpr u32 TILE = 264u;
constexpr float BOOK_SCALE = 4.0f * trellis::book_scale<trellis::BOOK_PMUL1X_F16>();
constexpr float BOOK_WHT_SCALE = BOOK_SCALE * trellis::INV_SQRT128;

static __device__ __forceinline__ void wht128_unscaled(float v[4]) {
    u32 lane = threadIdx.x & 31u;
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (u32 mask = 1u; mask < 32u; mask <<= 1u) {
        float sign = (lane & mask) ? -1.0f : 1.0f;
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            v[i] = trellis::shfl_xor_f32(v[i], mask) + sign * v[i];
        }
    }
}

static __device__ __forceinline__ u32 f32_to_s8(float x) {
    u32 r;
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ float rcp_approx(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ void store_bfrag_128(
    u32* tile, u32 row, u32 lane, const float v[4], float scale_mul) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float sc = amax * (scale_mul * (1.0f / 127.0f));
    float inv = (amax > 0.0f) ? (127.0f * rcp_approx(amax)) : 0.0f;
    u32 q0 = trellis::prmt(f32_to_s8(v[0] * inv), f32_to_s8(v[1] * inv), 0x0040u);
    u32 q1 = trellis::prmt(f32_to_s8(v[2] * inv), f32_to_s8(v[3] * inv), 0x0040u);
    u32 peer_q0 = __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
    u32 peer_q1 = __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
    u32 ks32 = lane >> 3u, sub = lane & 7u;
    u32 reg = sub >> 2u, hi_half = (sub >> 1u) & 1u, t0 = (sub & 1u) << 1u;
    u32 w = hi_half ? trellis::prmt(peer_q1, q1, 0x5410u) : trellis::prmt(q0, peer_q0, 0x5410u);
    tile[(ks32 * 32u + row * 4u + t0 + hi_half) * 2u + reg] = w;
    if (lane == 0u) reinterpret_cast<float*>(tile + 256u)[row] = sc;
}

static __device__ __forceinline__ void mma_s8_z(int d[4], const u32 a[4], const u32 b[2]) {
    u32 z = 0u;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(z));
}

static __device__ __forceinline__ u32 decode_pmul1x_x4(u32 w0, u32 w1) {
    u32 x1_0 = w0 * trellis::PMUL1X_1, x2_0 = w0 * trellis::PMUL1X_2;
    u32 b0 = trellis::prmt(x1_0, x2_0, 0x7610u), b1 = trellis::prmt(x1_0, x2_0, 0x5432u);
    u32 s0, s1;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s0) : "r"(b0), "r"(0x40404040u), "r"(0x80C0u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s1) : "r"(b1), "r"(0x40404040u), "r"(0x8100u));
    u32 x1_1 = w1 * trellis::PMUL1X_1, x2_1 = w1 * trellis::PMUL1X_2;
    u32 b2 = trellis::prmt(x1_1, x2_1, 0x7610u), b3 = trellis::prmt(x1_1, x2_1, 0x5432u);
    u32 s2, s3;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s2) : "r"(b2), "r"(0x40404040u), "r"(0x80C0u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s3) : "r"(b3), "r"(0x40404040u), "r"(0x8100u));
    u32 p01 = trellis::prmt(s0, s1, 0x0051u);
    u32 p23 = trellis::prmt(s2, s3, 0x0051u);
    return trellis::prmt(p01, p23, 0x5410u);
}

static __device__ __forceinline__ u32 decode_mul1_x2(u32 w0, u32 w1) {
    u32 s0, s1;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s0) : "r"(w0 * trellis::MUL1), "r"(0x40404040u), "r"(0x80C0u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s1) : "r"(w1 * trellis::MUL1), "r"(0x40404040u), "r"(0x8100u));
    return trellis::prmt(s0, s1, 0x0051u);
}

static __device__ __forceinline__ u32 decode_mul1_x4(u32 w0, u32 w1, u32 w2, u32 w3) {
    return trellis::prmt(decode_mul1_x2(w0, w1), decode_mul1_x2(w2, w3), 0x5410u);
}

// Decodes one staged 16x16 weight tile from shared memory.
template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void decode_tile_words(
    u32 a, u32 b, u32 c, u32 sh, u32& r_lo, u32& r_hi) {
    if constexpr (K2 > 8u) {
        u32 hi = trellis::shf_l(b, a, sh);
        u32 lo = trellis::shf_l(c, b, sh);
        if constexpr (BOOK == trellis::BOOK_MUL1_F16) {
            if constexpr (K2 == 12u) {
                u32 mid = trellis::prmt(lo, hi, 0x5432u);
                r_lo = decode_mul1_x4(
                    trellis::prmt(hi, 0u, 0x4432u), (hi >> 10u) & 0xFFFFu,
                    (hi >> 4u) & 0xFFFFu, (mid >> 14u) & 0xFFFFu);
                r_hi = decode_mul1_x4(
                    trellis::prmt(mid, 0u, 0x4421u), (mid >> 2u) & 0xFFFFu,
                    (lo >> 12u) & 0xFFFFu, (lo >> 6u) & 0xFFFFu);
            } else if constexpr (K2 == 10u) {
                u32 mid = trellis::prmt(lo, hi, 0x5432u);
                r_lo = decode_mul1_x4(
                    trellis::prmt(hi, 0u, 0x4432u), (hi >> 11u) & 0xFFFFu,
                    (hi >> 6u) & 0xFFFFu, (hi >> 1u) & 0xFFFFu);
                r_hi = decode_mul1_x4(
                    (mid >> 12u) & 0xFFFFu, (mid >> 7u) & 0xFFFFu,
                    (mid >> 2u) & 0xFFFFu, (lo >> 13u) & 0xFFFFu);
            } else {
                constexpr u32 K = K2 / 2u;
                auto s16 = [&](u32 off) -> u32 {
                    return (off <= 32u) ? trellis::word_at<16u>(hi, lo, off) : ((lo >> (48u - off)) & 0xFFFFu);
                };
                r_lo = decode_mul1_x4(s16(0u), s16(K), s16(2u * K), s16(3u * K));
                r_hi = decode_mul1_x4(s16(4u * K), s16(5u * K), s16(6u * K), s16(7u * K));
            }
        } else {
            r_lo = decode_pmul1x_x4(trellis::word_at<12u>(hi, 0u, 0u), trellis::word_at<12u>(hi, 0u, K2));
            r_hi = decode_pmul1x_x4(trellis::word_at<12u>(hi, lo, 2u * K2), trellis::word_at<12u>(hi, lo, 3u * K2));
        }
    } else if constexpr (K2 == 8u) {
        (void)c;
        (void)sh;
        u32 hi = trellis::shf_l(b, a, 20u);
        if constexpr (BOOK == trellis::BOOK_MUL1_F16) {
            r_lo = decode_mul1_x4(hi >> 16u, (hi >> 12u) & 0xFFFFu, (hi >> 8u) & 0xFFFFu, b >> 16u);
            r_hi = decode_mul1_x4((b >> 12u) & 0xFFFFu, (b >> 8u) & 0xFFFFu, (b >> 4u) & 0xFFFFu, b & 0xFFFFu);
        } else {
            r_lo = decode_pmul1x_x4(hi >> 12u, (hi >> 4u) & 0xFFFFFu);
            r_hi = decode_pmul1x_x4((b >> 8u) & 0xFFFFFu, b & 0xFFFFFu);
        }
    } else {
        (void)c;
        u32 hi = trellis::shf_l(b, a, sh), lo = b << sh;
        if constexpr (BOOK == trellis::BOOK_MUL1_F16) {
            constexpr u32 K = K2 / 2u;
            r_lo = decode_mul1_x4(
                trellis::word_at<16u>(hi, lo, 0u), trellis::word_at<16u>(hi, lo, K),
                trellis::word_at<16u>(hi, lo, 2u * K), trellis::word_at<16u>(hi, lo, 3u * K));
            r_hi = decode_mul1_x4(
                trellis::word_at<16u>(hi, lo, 4u * K), trellis::word_at<16u>(hi, lo, 5u * K),
                trellis::word_at<16u>(hi, lo, 6u * K), trellis::word_at<16u>(hi, lo, 7u * K));
        } else {
            r_lo = decode_pmul1x_x4(trellis::word_at<12u>(hi, lo, 0u), trellis::word_at<12u>(hi, lo, K2));
            r_hi = decode_pmul1x_x4(trellis::word_at<12u>(hi, lo, 2u * K2), trellis::word_at<12u>(hi, lo, 3u * K2));
        }
    }
}

static __device__ __forceinline__ u32 smem_addr(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

#if defined(PF_W_TMA) && PF_W_TMA != 0 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PF_USE_TMA 1
static __device__ __forceinline__ void mbar_init(u64* bar, u32 n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :: "r"(smem_addr(bar)), "r"(n) : "memory");
}
static __device__ __forceinline__ void tma_init2(u64* mbar) {
    mbar_init(&mbar[0], 1u);
    mbar_init(&mbar[1], 1u);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
static __device__ __forceinline__ void tma_inval2(u64* mbar) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(smem_addr(&mbar[0])) : "memory");
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(smem_addr(&mbar[1])) : "memory");
}
static __device__ __forceinline__ void mbar_wait(u64* bar, u32 phase) {
    asm volatile(
        "{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680; @!p bra W;}\n"
        :: "r"(smem_addr(bar)), "r"(phase) : "memory");
}
static __device__ __forceinline__ void tma_issue(
    void* smem, const void* gmem, u32 bytes, u64* bar, u64 pol) {
    u32 ba = smem_addr(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(ba), "r"(bytes) : "memory");
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1], %2, [%3], %4;\n"
        :: "r"(smem_addr(smem)), "l"(gmem), "r"(bytes), "r"(ba), "l"(pol)
        : "memory");
}
struct tma_pipe {
    u32* wt0;
    u32* wt1;
    u64* mbar;
    u64 pol;
    u32 ph;
    __device__ __forceinline__ void start(
        u32* w0, u32* w1, u64* mb, u64 p, bool lead,
        const u8* s0, u32 b0, const u8* s1, u32 b1) {
        wt0 = w0; wt1 = w1; mbar = mb; pol = p; ph = 0u;
        if (lead) {
            tma_init2(mb);
            tma_issue(w0, s0, b0, &mb[0], p);
            if (s1) tma_issue(w1, s1, b1, &mb[1], p);
        }
    }
    __device__ __forceinline__ u32* wait(u32 slot) {
        mbar_wait(mbar + slot, (ph >> slot) & 1u);
        ph ^= (1u << slot);
        return slot ? wt1 : wt0;
    }
    __device__ __forceinline__ void refill(u32 slot, bool lead, const u8* src, u32 bytes) {
        if (lead) tma_issue(slot ? wt1 : wt0, src, bytes, mbar + slot, pol);
    }
    __device__ __forceinline__ void finish(bool lead) {
        if (lead) tma_inval2(mbar);
    }
};
template <class StageNext, class RunMma, class EndSync>
static __device__ __forceinline__ void tma_single_loop(
    tma_pipe& pipe, const u8* base, u64 stride, u32 bytes, u32 n, bool active, bool lead,
    StageNext stage_next, RunMma run_mma, EndSync end_sync) {
    for (u32 c = 0u; c < n; c++) {
        u32 cur = c & 1u, nxt = cur ^ 1u;
        bool more = c + 1u < n;
        if (more) stage_next(nxt, c + 1u);
        if (active) run_mma(pipe.wait(cur), cur);
        if (more) {
            matmul::cp_wait0();
            prim::block_sync();
            if (c + 2u < n) pipe.refill(cur, active && lead, base + u64(c + 2u) * stride, bytes);
        }
    }
    end_sync();
    pipe.finish(active && lead);
}
template <class StageNext, class Run0, class Run1>
static __device__ __forceinline__ void tma_pair_loop(
    tma_pipe& pipe, const u8* base0, const u8* base1, u64 stride0, u64 stride1,
    u32 bytes0, u32 bytes1, u32 n, bool lead, StageNext stage_next, Run0 run0, Run1 run1) {
    for (u32 c = 0u; c < n; c++) {
        u32 cur = c & 1u, nxt = cur ^ 1u;
        bool more = c + 1u < n;
        if (more) stage_next(nxt, c + 1u);
        run0(pipe.wait(0u), cur);
        if (more) {
            prim::block_sync();
            pipe.refill(0u, lead, base0 + u64(c + 1u) * stride0, bytes0);
        }
        run1(pipe.wait(1u), cur);
        if (more) {
            matmul::cp_wait0();
            prim::block_sync();
            pipe.refill(1u, lead, base1 + u64(c + 1u) * stride1, bytes1);
        }
    }
    prim::block_sync();
    pipe.finish(lead);
}
#else
#define PF_USE_TMA 0
#endif

template <u32 OFF = 0u>
static __device__ __forceinline__ u32 lds_u32(u32 a) {
    u32 v;
    if constexpr (OFF == 0u) asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    else asm("ld.shared.u32 %0, [%1 + %2];" : "=r"(v) : "r"(a), "n"(OFF));
    return v;
}

template <u32 OFF = 0u>
static __device__ __forceinline__ uint2 lds_v2_u32(u32 a) {
    uint2 v;
    if constexpr (OFF == 0u) {
        asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    } else {
        asm("ld.shared.v2.u32 {%0,%1}, [%2 + %3];" : "=r"(v.x), "=r"(v.y) : "r"(a), "n"(OFF));
    }
    return v;
}

template <u32 OFF = 0u>
static __device__ __forceinline__ float2 lds_v2_f32(u32 a) {
    float2 v;
    if constexpr (OFF == 0u) {
        asm("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a));
    } else {
        asm("ld.shared.v2.f32 {%0,%1}, [%2 + %3];" : "=f"(v.x), "=f"(v.y) : "r"(a), "n"(OFF));
    }
    return v;
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ u32 pack_wm(u32 lane) {
    constexpr u32 TW = 4u * K2;
    trellis::word_map wm = trellis::book_map<K2, BOOK, false>(lane);
    u32 i2 = (wm.i1 + 1u == TW) ? 0u : (wm.i1 + 1u);
    return wm.i0 | (wm.i1 << 8u) | (i2 << 16u) | (wm.sh << 24u);
}

static __device__ __forceinline__ void scale_accum_s(
    float acc[4], const int id[4], float2 s) {
    acc[0] = fmaf(float(id[0]), s.x, acc[0]);
    acc[1] = fmaf(float(id[1]), s.y, acc[1]);
    acc[2] = fmaf(float(id[2]), s.x, acc[2]);
    acc[3] = fmaf(float(id[3]), s.y, acc[3]);
}

template <u32 K2, u32 BOOK, u32 P>
static __device__ __forceinline__ void dec_p_tile(
    u32 w0, u32 w1, u32 w2, u32 sh, u32 fa[4]) {
    constexpr u32 TWB = 16u * K2, O0 = (P * 16u) * TWB, O1 = O0 + 8u * TWB;
    u32 c0 = 0u, c1 = 0u;
    if constexpr (K2 > 8u) {
        c0 = lds_u32<O0>(w2);
        c1 = lds_u32<O1>(w2);
    } else {
        (void)w2;
    }
    decode_tile_words<K2, BOOK>(lds_u32<O0>(w0), lds_u32<O0>(w1), c0, sh, fa[0], fa[1]);
    decode_tile_words<K2, BOOK>(lds_u32<O1>(w0), lds_u32<O1>(w1), c1, sh, fa[2], fa[3]);
}

template <u32 NT, u32 BSB, u32 SSB, u32 NP, u32 TI>
static __device__ __forceinline__ void mma_ti_run(
    const u32 fa[NP][4], u32 bt_a, u32 sc_a, u32 active_ti, float acc[NT][4]) {
    if constexpr (TI < NT) {
        if (TI > 0u && TI >= active_ti) return;
        constexpr u32 BO = TI * BSB;
        int id[4];
        uint2 b0 = lds_v2_u32<BO>(bt_a);
        u32 fb0[2] = {b0.x, b0.y};
        mma_s8_z(id, fa[0], fb0);
        uint2 b1 = lds_v2_u32<BO + 256u>(bt_a);
        u32 fb1[2] = {b1.x, b1.y};
        trellis::mma_s8_k32(id, fa[1], fb1);
        if constexpr (NP == 4u) {
            uint2 b2 = lds_v2_u32<BO + 512u>(bt_a);
            u32 fb2[2] = {b2.x, b2.y};
            trellis::mma_s8_k32(id, fa[2], fb2);
            uint2 b3 = lds_v2_u32<BO + 768u>(bt_a);
            u32 fb3[2] = {b3.x, b3.y};
            trellis::mma_s8_k32(id, fa[3], fb3);
        }
        scale_accum_s(acc[TI], id, lds_v2_f32<TI * SSB>(sc_a));
        mma_ti_run<NT, BSB, SSB, NP, TI + 1u>(fa, bt_a, sc_a, active_ti, acc);
    }
}

// Runs INT8 MMA over one staged shared-memory weight block.
template <u32 K2, u32 BOOK, u32 NT, bool PAIR, u32 BSTRIDE = TILE, u32 SSTRIDE = TILE>
static __device__ __forceinline__ void blk_mma_smem(
    const u32* wtiles, const u32* btab, const float* sc_base, u32 j, u32 lane,
    u32 active_ti, u32 wm_pk, float acc[NT][4]) {
    constexpr u32 TWB = 16u * K2, BSB = BSTRIDE * 4u, SSB = SSTRIDE * 4u;
    u32 wt_a = smem_addr(wtiles) + j * TWB;
    u32 i0, i1, sh;
    if constexpr (K2 == 8u) {
        (void)wm_pk;
        i0 = (lane + 31u) & 31u;
        i1 = lane;
        sh = 20u;
    } else {
        i0 = wm_pk & 0xFFu;
        i1 = (wm_pk >> 8u) & 0xFFu;
        sh = wm_pk >> 24u;
    }
    u32 w0 = wt_a + (i0 << 2u), w1 = wt_a + (i1 << 2u), w2 = 0u;
    if constexpr (K2 > 8u) w2 = wt_a + (((wm_pk >> 16u) & 0xFFu) << 2u);
    u32 t = lane & 3u, bt_a = smem_addr(btab) + (lane << 3u);
    u32 sc_a = smem_addr(sc_base) + (t << 3u);
    if constexpr (PAIR) {
        auto dec_dyn = [&](u32 p, u32 fa[4]) {
            u32 o0 = (p * 16u) * TWB;
            u32 c0 = 0u, c1 = 0u;
            if constexpr (K2 > 8u) {
                c0 = lds_u32<0u>(w2 + o0);
                c1 = lds_u32<8u * TWB>(w2 + o0);
            } else {
                (void)w2;
            }
            decode_tile_words<K2, BOOK>(lds_u32<0u>(w0 + o0), lds_u32<0u>(w1 + o0), c0, sh, fa[0], fa[1]);
            decode_tile_words<K2, BOOK>(
                lds_u32<8u * TWB>(w0 + o0), lds_u32<8u * TWB>(w1 + o0), c1, sh, fa[2], fa[3]);
        };
#pragma unroll 1
        for (u32 p0 = 0u; p0 < 4u; p0 += 2u) {
            u32 fa[2][4];
            dec_dyn(p0, fa[0]);
            dec_dyn(p0 + 1u, fa[1]);
            mma_ti_run<NT, BSB, SSB, 2u, 0u>(fa, bt_a + p0 * 256u, sc_a, active_ti, acc);
        }
    } else {
        u32 fa[4][4];
        dec_p_tile<K2, BOOK, 0u>(w0, w1, w2, sh, fa[0]);
        dec_p_tile<K2, BOOK, 1u>(w0, w1, w2, sh, fa[1]);
        dec_p_tile<K2, BOOK, 2u>(w0, w1, w2, sh, fa[2]);
        dec_p_tile<K2, BOOK, 3u>(w0, w1, w2, sh, fa[3]);
        mma_ti_run<NT, BSB, SSB, 4u, 0u>(fa, bt_a, sc_a, active_ti, acc);
    }
}

template <u32 K2, u32 BOOK, u32 NT, bool PAIR>
static __device__ __forceinline__ void blk_mma_smem(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, u32 active_ti,
    u32 wm_pk, float acc[NT][4]) {
    blk_mma_smem<K2, BOOK, NT, PAIR, TILE, TILE>(
        wtiles, btab, reinterpret_cast<const float*>(btab + 256u), j, lane, active_ti, wm_pk, acc);
}

template <u32 K2, u32 UK2, u32 BOOK, u32 NT, bool DUAL, class LdG, class LdU, class Prep>
static __device__ __forceinline__ void fc1_fused_loop(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, u32 g_cstep, u32 u_cstep,
    bool has1, u32 nblk, u32 tid, u32 j, u32 lane, u32 active_ti,
    u32* b0, u32* b1, u32* wt0, u32* wt1,
    float ag[NT][4], float au[NT][4], float ag1[NT][4], float au1[NT][4],
    LdG ld_g, LdU ld_u, Prep prep_blk) {
    constexpr bool USE_PAIR = DUAL || (NT >= 8u);
    constexpr u32 MAX_K2 = K2 > UK2 ? K2 : UK2;
    u32 wm_pk = pack_wm<K2, BOOK>(lane), wmu_pk = wm_pk;
    if constexpr (K2 != UK2) wmu_pk = pack_wm<UK2, BOOK>(lane);
    u32 pref[trellis::blk_regs_b<MAX_K2, BOOK>];
    ld_g(g_base, pref);
    prep_blk(0u);
    trellis::blk_store_b<K2, BOOK>(pref, tid, wt0);
    prim::block_sync();
    bool dual_on = DUAL && has1;
    for (u32 blk = 0u; blk < nblk; blk++) {
        bool more = (blk + 1u < nblk);
        if (dual_on) {
            ld_g(g_base + g_cstep, pref);
            blk_mma_smem<K2, BOOK, NT, USE_PAIR>(wt0, b0, j, lane, active_ti, wm_pk, ag);
            trellis::blk_store_b<K2, BOOK>(pref, tid, wt1);
            prim::block_sync();
            ld_u(u_base, pref);
            blk_mma_smem<K2, BOOK, NT, USE_PAIR>(wt1, b0, j, lane, active_ti, wm_pk, ag1);
            trellis::blk_store_b<UK2, BOOK>(pref, tid, wt0);
            prim::block_sync();
            ld_u(u_base + u_cstep, pref);
            blk_mma_smem<UK2, BOOK, NT, USE_PAIR>(wt0, b1, j, lane, active_ti, wmu_pk, au);
            trellis::blk_store_b<UK2, BOOK>(pref, tid, wt1);
            prim::block_sync();
            if (more) {
                g_base += g_stride; u_base += u_stride;
                ld_g(g_base, pref);
            }
            blk_mma_smem<UK2, BOOK, NT, USE_PAIR>(wt1, b1, j, lane, active_ti, wmu_pk, au1);
        } else {
            (void)g_cstep; (void)u_cstep; (void)ag1; (void)au1;
            ld_u(u_base, pref);
            blk_mma_smem<K2, BOOK, NT, USE_PAIR>(wt0, b0, j, lane, active_ti, wm_pk, ag);
            trellis::blk_store_b<UK2, BOOK>(pref, tid, wt1);
            prim::block_sync();
            if (more) {
                g_base += g_stride; u_base += u_stride;
                ld_g(g_base, pref);
            }
            blk_mma_smem<UK2, BOOK, NT, USE_PAIR>(wt1, b1, j, lane, active_ti, wmu_pk, au);
        }
        if (more) {
            prim::block_sync();
            prep_blk(blk + 1u);
            trellis::blk_store_b<K2, BOOK>(pref, tid, wt0);
            prim::block_sync();
        }
    }
}

template <u32 K2, u32 UK2, u32 BOOK, u32 NT, u32 STRIDE, class LdG, class LdU, class Cp>
static __device__ __forceinline__ void fc1_loop_ld(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, const u32* xslot, u32 nblk,
    u32 tid, u32 j, u32 lane, u32 active_ti, u32 wm_pk, u32 wmu_pk,
    u32 btab[2][STRIDE], u32* wt0, u32* wt1, float ag[NT][4], float au[NT][4],
    LdG ld_g, LdU ld_u, Cp cp_btab) {
    constexpr bool USE_PAIR = (NT >= 8u);
    constexpr u32 MAX_K2 = K2 > UK2 ? K2 : UK2;
    u32 pref[trellis::blk_regs_b<MAX_K2, BOOK>];
    ld_g(g_base, pref);
    trellis::blk_store_b<K2, BOOK>(pref, tid, wt0);
    matmul::cp_wait0();
    prim::block_sync();
    for (u32 blk = 0u; blk < nblk; blk++) {
        cp_btab(btab[1], xslot + (u64(blk) * 2ull + 1ull) * STRIDE, tid, active_ti);
        ld_u(u_base, pref);
        blk_mma_smem<K2, BOOK, NT, USE_PAIR>(wt0, btab[0], j, lane, active_ti, wm_pk, ag);
        trellis::blk_store_b<UK2, BOOK>(pref, tid, wt1);
        matmul::cp_wait0();
        prim::block_sync();
        bool more = blk + 1u < nblk;
        if (more) {
            g_base += g_stride;
            u_base += u_stride;
            cp_btab(btab[0], xslot + u64(blk + 1u) * 2ull * STRIDE, tid, active_ti);
            ld_g(g_base, pref);
        }
        blk_mma_smem<UK2, BOOK, NT, USE_PAIR>(wt1, btab[1], j, lane, active_ti, wmu_pk, au);
        if (more) {
            trellis::blk_store_b<K2, BOOK>(pref, tid, wt0);
            matmul::cp_wait0();
            prim::block_sync();
        }
    }
}

template <u32 K2, u32 UK2, u32 BOOK, u32 NT, u32 STRIDE, class LdG, class LdU, class Cp>
static __device__ __forceinline__ void fc1_loop(
    const u8* g_base, const u8* u_base, u32 g_stride, u32 u_stride, const u32* xslot, u32 nblk,
    u32 tid, u32 j, u32 lane, u32 active_ti, u64 wpol, u64* mbar,
    u32 btab[2][STRIDE], u32* wt0, u32* wt1, float ag[NT][4], float au[NT][4],
    LdG ld_g, LdU ld_u, Cp cp_btab) {
    u32 wm_pk = pack_wm<K2, BOOK>(lane), wmu_pk = wm_pk;
    if constexpr (K2 != UK2) wmu_pk = pack_wm<UK2, BOOK>(lane);
#if PF_USE_TMA
    constexpr bool USE_PAIR = (NT >= 8u);
    constexpr u32 G_BYTES = 64u * trellis::tile_bytes_b<K2, BOOK>;
    constexpr u32 U_BYTES = 64u * trellis::tile_bytes_b<UK2, BOOK>;
    if (((reinterpret_cast<u64>(g_base) | reinterpret_cast<u64>(u_base) |
          u64(g_stride) | u64(u_stride)) & 15ull) == 0ull) {
        tma_pipe pipe;
        pipe.start(wt0, wt1, mbar, wpol, tid == 0u, g_base, G_BYTES, u_base, U_BYTES);
        matmul::cp_wait0();
        prim::block_sync();
        for (u32 blk = 0u; blk < nblk; blk++) {
            bool more = blk + 1u < nblk;
            cp_btab(btab[1], xslot + (u64(blk) * 2ull + 1ull) * STRIDE, tid, active_ti);
            blk_mma_smem<K2, BOOK, NT, USE_PAIR>(pipe.wait(0u), btab[0], j, lane, active_ti, wm_pk, ag);
            matmul::cp_wait0();
            prim::block_sync();
            if (more) {
                g_base += g_stride;
                pipe.refill(0u, tid == 0u, g_base, G_BYTES);
                cp_btab(btab[0], xslot + u64(blk + 1u) * 2ull * STRIDE, tid, active_ti);
            }
            blk_mma_smem<UK2, BOOK, NT, USE_PAIR>(pipe.wait(1u), btab[1], j, lane, active_ti, wmu_pk, au);
            if (more) {
                matmul::cp_wait0();
                prim::block_sync();
                u_base += u_stride;
                pipe.refill(1u, tid == 0u, u_base, U_BYTES);
            }
        }
        prim::block_sync();
        pipe.finish(tid == 0u);
        return;
    }
#else
    (void)wpol;
    (void)mbar;
#endif
    fc1_loop_ld<K2, UK2, BOOK, NT, STRIDE>(
        g_base, u_base, g_stride, u_stride, xslot, nblk, tid, j, lane, active_ti, wm_pk, wmu_pk,
        btab, wt0, wt1, ag, au, ld_g, ld_u, cp_btab);
}

template <u32 K2, u32 BOOK, bool DUAL, u32 NT, u32 STRIDE, bool PAIR, bool WT_DB, class LdW, class Cp>
static __device__ __forceinline__ void down_loop_ld(
    const u8* base0, u64 stride, u64 ob_step, const u32* dslot, u32 chunks, bool two,
    u32 tid, u32 j, u32 lane, u32 active_ti, u32 wm_pk,
    u32 btab[2][STRIDE], u32* wt0, u32* wt1, float acc0[NT][4], float acc1[NT][4],
    LdW ld_w, Cp cp_btab) {
    u32 pref[trellis::blk_regs_b<K2, BOOK>];
    ld_w(base0, pref);
    if constexpr (WT_DB) {
        trellis::blk_store_b<K2, BOOK>(pref, tid, wt0);
        matmul::cp_wait0();
        prim::block_sync();
    } else {
        (void)wt1;
    }
    for (u32 c = 0u; c < chunks; c++) {
        u32 cur = c & 1u, nxt = cur ^ 1u;
        bool more = c + 1u < chunks;
        if constexpr (!WT_DB) trellis::blk_store_b<K2, BOOK>(pref, tid, wt0);
        if (more) cp_btab(btab[nxt], dslot + u64(c + 1u) * STRIDE, tid, active_ti);
        if constexpr (!WT_DB) {
            if (more) matmul::cp_wait1();
            else matmul::cp_wait0();
            prim::block_sync();
        }
        u32* w_cur = (WT_DB && !two && cur) ? wt1 : wt0;
        if (two) ld_w(base0 + ob_step, pref);
        else if (more) {
            base0 += stride;
            ld_w(base0, pref);
        }
        blk_mma_smem<K2, BOOK, NT, PAIR>(w_cur, btab[cur], j, lane, active_ti, wm_pk, acc0);
        if (two) {
            if constexpr (!WT_DB) prim::block_sync();
            u32* w_second = WT_DB ? wt1 : wt0;
            trellis::blk_store_b<K2, BOOK>(pref, tid, w_second);
            prim::block_sync();
            if (more) {
                base0 += stride;
                ld_w(base0, pref);
            }
            blk_mma_smem<K2, BOOK, NT, PAIR>(w_second, btab[cur], j, lane, active_ti, wm_pk, acc1);
        } else {
            (void)ob_step;
            (void)acc1;
        }
        if (more) {
            if constexpr (WT_DB) {
                trellis::blk_store_b<K2, BOOK>(pref, tid, (!two && nxt) ? wt1 : wt0);
                matmul::cp_wait0();
            }
            prim::block_sync();
        }
    }
}

template <u32 K2, u32 BOOK, bool DUAL, u32 NT, u32 STRIDE, bool PAIR, bool WT_DB, class LdW, class Cp>
static __device__ __forceinline__ void down_loop(
    const u8* base0, u64 stride, u64 ob_step, const u32* dslot, u32 chunks, bool two,
    u32 tid, u32 j, u32 lane, u32 active_ti, u64 wpol, u64* mbar,
    u32 btab[2][STRIDE], u32* wt0, u32* wt1, float acc0[NT][4], float acc1[NT][4],
    LdW ld_w, Cp cp_btab) {
    u32 wm_pk = pack_wm<K2, BOOK>(lane);
#if PF_USE_TMA
    if constexpr (WT_DB) {
        constexpr u32 W_BYTES = 64u * trellis::tile_bytes_b<K2, BOOK>;
        bool aln = ((reinterpret_cast<u64>(base0) | stride | (two ? ob_step : 0ull)) & 15ull) == 0ull;
        if (aln && chunks > 0u) {
            tma_pipe pipe;
            const u8* s1 = two ? (base0 + ob_step) : (chunks > 1u ? (base0 + stride) : nullptr);
            pipe.start(wt0, wt1, mbar, wpol, tid == 0u, base0, W_BYTES, s1, W_BYTES);
            matmul::cp_wait0();
            prim::block_sync();
            auto stage_nxt = [&](u32 nxt, u32 idx) {
                cp_btab(btab[nxt], dslot + u64(idx) * STRIDE, tid, active_ti);
            };
            auto mma0 = [&](const u32* w, u32 cur) {
                blk_mma_smem<K2, BOOK, NT, PAIR>(w, btab[cur], j, lane, active_ti, wm_pk, acc0);
            };
            if (two) {
                tma_pair_loop(
                    pipe, base0, base0 + ob_step, stride, stride, W_BYTES, W_BYTES, chunks,
                    tid == 0u, stage_nxt, mma0,
                    [&](const u32* w, u32 cur) {
                        blk_mma_smem<K2, BOOK, NT, PAIR>(w, btab[cur], j, lane, active_ti, wm_pk, acc1);
                    });
            } else {
                tma_single_loop(
                    pipe, base0, stride, W_BYTES, chunks, true, tid == 0u, stage_nxt, mma0,
                    []() { prim::block_sync(); });
            }
            return;
        }
    }
#else
    (void)wpol;
    (void)mbar;
#endif
    down_loop_ld<K2, BOOK, DUAL, NT, STRIDE, PAIR, WT_DB>(
        base0, stride, ob_step, dslot, chunks, two, tid, j, lane, active_ti, wm_pk,
        btab, wt0, wt1, acc0, acc1, ld_w, cp_btab);
}

template <u32 NT, u32 EP_TI>
static __device__ __forceinline__ void scatter_ep(
    const float a[NT][4], float dst[][132], u32 ti0, u32 active_ti, u32 col, u32 rc) {
    auto put = [&](u32 dt, const float v[4]) {
        u32 lr = (dt << 3u) + rc;
        dst[lr][col] = v[0]; dst[lr][col + 8u] = v[2];
        dst[lr + 1u][col] = v[1]; dst[lr + 1u][col + 8u] = v[3];
    };
#pragma unroll
    for (u32 c = 0u; c < NT; c += EP_TI) {
        if (ti0 == c) {
#pragma unroll
            for (u32 dt = 0u; dt < EP_TI; dt++) {
                if (c + dt < active_ti) put(dt, a[c + dt]);
            }
        }
    }
}

}  // namespace pf_s8

#endif  // TESSERA_CUDA && PF_INT8_F16
