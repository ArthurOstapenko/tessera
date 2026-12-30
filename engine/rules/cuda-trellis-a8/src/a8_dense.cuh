#if defined(TESSERA_CUDA)
namespace a8 {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
// Loads 4 bytes bypassing L1 with explicit L2 cache policy.
static __device__ __forceinline__ u32 ld_u32_pol(const u8* p, u64 pol) {
    u32 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

// Straight-line full-tile direct-register K2=8 MMA + decode + prefetch step.
template <typename Book, u32 NT, u32 KK, u32 TI, bool NXT, bool NXT2>
static __device__ __forceinline__ void stream_reg_k8_full_step(
    u32 fa[4], u32 fn[4], u32 raw0[4], u32 raw1[4],
    const u8* wg_nxt, const u8* wg_nxt2, u64 w_pol,
    u32 ba, u32 i0, uint2 b2, uint2& b2_out, int ia[NT][4]) {
    constexpr u32 OFF = TI * (TILE << 2u) + (KK << 8u);
    uint2 b2n = make_uint2(0u, 0u);
    if constexpr (TI + 1u < NT) {
        b2n = matmul::lds_v2_u32<OFF + (TILE << 2u)>(ba);
    } else if constexpr (KK < 3u) {
        b2n = matmul::lds_v2_u32<((KK + 1u) << 8u)>(ba);
    }
    mma<Book::UNSIGNED_A>(ia[TI], fa, b2);
    if constexpr (KK < 3u && TI == 0u) {
        Book::decode_reg(raw0[KK + 1u], i0, fn[0], fn[1]);
        if constexpr (NXT) raw0[KK + 1u] = ld_u32_pol(wg_nxt + ((KK + 1u) << 11u), w_pol);
    }
    if constexpr (KK < 3u && TI == NT / 2u) {
        Book::decode_reg(raw1[KK + 1u], i0, fn[2], fn[3]);
        if constexpr (NXT) raw1[KK + 1u] = ld_u32_pol(wg_nxt + ((KK + 1u) << 11u) + 1024u, w_pol);
    }
    if constexpr (KK == 3u && TI == 0u && NXT) {
        Book::decode_reg(raw0[0], i0, fn[0], fn[1]);
        if constexpr (NXT2) raw0[0] = ld_u32_pol(wg_nxt2, w_pol);
    }
    if constexpr (KK == 3u && TI == NT / 2u && NXT) {
        Book::decode_reg(raw1[0], i0, fn[2], fn[3]);
        if constexpr (NXT2) raw1[0] = ld_u32_pol(wg_nxt2 + 1024u, w_pol);
    }
    if constexpr (TI + 1u < NT) {
        stream_reg_k8_full_step<Book, NT, KK, TI + 1u, NXT, NXT2>(
            fa, fn, raw0, raw1, wg_nxt, wg_nxt2, w_pol, ba, i0, b2n, b2_out, ia);
    } else {
        b2_out = b2n;
    }
}

template <typename Book, u32 NT, u32 KK, bool NXT, bool NXT2>
static __device__ __forceinline__ void stream_reg_k8_full_kk(
    u32 fa[4], u32 raw0[4], u32 raw1[4],
    const u8* wg_nxt, const u8* wg_nxt2, u64 w_pol,
    u32 ba, u32 i0, uint2 b2, int ia[NT][4]) {
    u32 fn[4];
    uint2 b2n;
    stream_reg_k8_full_step<Book, NT, KK, 0u, NXT, NXT2>(
        fa, fn, raw0, raw1, wg_nxt, wg_nxt2, w_pol, ba, i0, b2, b2n, ia);
    if constexpr (KK < 3u || NXT) {
        fa[0] = fn[0]; fa[1] = fn[1]; fa[2] = fn[2]; fa[3] = fn[3];
    }
    if constexpr (KK < 3u) {
        stream_reg_k8_full_kk<Book, NT, KK + 1u, NXT, NXT2>(
            fa, raw0, raw1, wg_nxt, wg_nxt2, w_pol, ba, i0, b2n, ia);
    }
}

// Direct-register K2=8 dense loop, full vs partial tiles.
template <u32 K2, u32 NT, bool TOKEN, u32 BOOK, bool CHECK, typename S>
static __device__ __forceinline__ void dense_reg_k8(
    const u8* gb, u64 sG, u64 w_pol, u32 blk_per, u32 active_ti, u32 tid, u32 j, u32 lane,
    const trellis::word_map& wm, S& sm, int ia[NT][4], float acc[NT][4], const u32* xq, const float* sx,
    u32 mpad, u32 g0, u32 blk_total, u32 r0, u32 ib0, const u32* x_p0, const u32* x_p1, const float* sx_p) {
    using Book = typename SelectBook<K2, BOOK>::type;
    constexpr bool FULL = !CHECK;
    const u8* wg = gb + (j << 7u) + (lane << 2u);
    u32 raw0[4], raw1[4];
#pragma unroll
    for (u32 kk = 0u; kk < 4u; kk++) {
        raw0[kk] = ld_u32_pol(wg + (kk << 11u), w_pol);
        raw1[kk] = ld_u32_pol(wg + (kk << 11u) + 1024u, w_pol);
    }
    load_x_tile<NT, TOKEN, FULL>(sm.k.btab[0], xq, sx, mpad, g0, blk_total, r0, ib0, active_ti, tid, x_p0, x_p1, sx_p);
    matmul::cp_commit();
    auto adv = [&]() {
        if constexpr (NT == 8u || NT == 16u) {
            x_p0 += 2048u;
            if constexpr (NT == 16u) x_p1 += 2048u;
            if constexpr (!TOKEN) sx_p += mpad;
        }
    };
    if constexpr (TOKEN && !CHECK) {
        u32 fa[4];
        Book::decode_reg(raw0[0], wm.i0, fa[0], fa[1]);
        Book::decode_reg(raw1[0], wm.i0, fa[2], fa[3]);
        if (blk_per > 1u) {
            const u8* wg1 = wg + sG;
            raw0[0] = ld_u32_pol(wg1, w_pol);
            raw1[0] = ld_u32_pol(wg1 + 1024u, w_pol);
        }
        u32 ba0 = matmul::smem_addr(sm.k.btab[0] + (lane << 1u));
        u32 ba1 = matmul::smem_addr(sm.k.btab[1] + (lane << 1u));
        u32 main_n = (blk_per > 2u) ? (blk_per - 2u) : 0u;
        for (u32 c0 = 0u; c0 < main_n; c0++) {
            u32 b = c0 & 1u, ba = b ? ba1 : ba0;
            matmul::cp_wait0();
            prim::block_sync();
            uint2 b2 = matmul::lds_v2_u32<0u>(ba);
            adv();
            load_x_tile<NT, TOKEN, true>(sm.k.btab[b ^ 1u], xq, sx, mpad, g0, blk_total, r0, ib0 + c0 + 1u, NT, tid, x_p0, x_p1, sx_p);
            matmul::cp_commit();
            wg += sG;
            stream_reg_k8_full_kk<Book, NT, 0u, true, true>(fa, raw0, raw1, wg, wg + sG, w_pol, ba, wm.i0, b2, ia);
        }
        for (u32 c0 = main_n; c0 < blk_per; c0++) {
            u32 b = c0 & 1u, ba = b ? ba1 : ba0;
            bool nxt = c0 + 1u < blk_per;
            matmul::cp_wait0();
            prim::block_sync();
            uint2 b2 = matmul::lds_v2_u32<0u>(ba);
            if (nxt) {
                adv();
                load_x_tile<NT, TOKEN, true>(sm.k.btab[b ^ 1u], xq, sx, mpad, g0, blk_total, r0, ib0 + c0 + 1u, NT, tid, x_p0, x_p1, sx_p);
                matmul::cp_commit();
                wg += sG;
                stream_reg_k8_full_kk<Book, NT, 0u, true, false>(fa, raw0, raw1, wg, wg, w_pol, ba, wm.i0, b2, ia);
            } else {
                stream_reg_k8_full_kk<Book, NT, 0u, false, false>(fa, raw0, raw1, wg, wg, w_pol, ba, wm.i0, b2, ia);
            }
        }
    } else {
        for (u32 c0 = 0u; c0 < blk_per; c0++) {
            u32 b = c0 & 1u;
            bool nxt = c0 + 1u < blk_per;
            matmul::cp_wait0();
            prim::block_sync();
            if (nxt) {
                adv();
                load_x_tile<NT, TOKEN, FULL>(sm.k.btab[b ^ 1u], xq, sx, mpad, g0, blk_total, r0, ib0 + c0 + 1u, active_ti, tid, x_p0, x_p1, sx_p);
                matmul::cp_commit();
                wg += sG;
            }
            if constexpr (TOKEN) {
                stream_reg_k8<Book, NT, CHECK>(raw0, raw1, wg, nxt, sm.k.btab[b] + (lane << 1u), CHECK ? active_ti : NT, wm.i0, ia);
            } else {
                block_reg_k8<Book, NT, (NT <= 8u), 2u, CHECK>(raw0, raw1, wg, nxt, sm.k.btab[b], lane, CHECK ? active_ti : NT, wm.i0, acc);
            }
        }
    }
}
#endif

// Dense int8 K loop with token or block scales.
template <u32 K2, u32 NT, bool TOKEN, u32 BOOK = trellis::BOOK_PMUL1X_F16, typename S>
static __device__ __forceinline__ void dense(
    const u8* gb, u64 sG, bool aligned, u32 blk_per, u32 active_ti, u32 tid, u32 j, u32 lane,
    const trellis::word_map& wm, S& sm, float acc[NT][4], const float* xpre, u32 m, u32 blk_total,
    u32 r0, u32 ib0) {
    using Book = typename SelectBook<K2, BOOK>::type;
    u32 mpad = ((m + 63u) >> 6u) << 6u, g0 = r0 >> 3u, sl = (lane & 3u) << 1u;
    const u32* xq = reinterpret_cast<const u32*>(xpre);
    const float* sx = xpre + u64(mpad >> 6u) * blk_total * 2048u;
    int ia[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        if constexpr (!TOKEN) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
        ia[ti][0] = ia[ti][1] = ia[ti][2] = ia[ti][3] = 0;
    }
    const u32* x_p0 = xq + (u64(g0 >> 3u) * blk_total + ib0) * 2048u + (tid << 2u);
    const u32* x_p1 = x_p0 + u64(blk_total) * 2048u;
    const float* sx_p = sx + u64(ib0) * mpad + r0 + (tid << 2u);
    auto load_x = [&](u32 b, u32 c0) {
        load_x_tile<NT, TOKEN, false>(sm.k.btab[b], xq, sx, mpad, g0, blk_total, r0, c0, active_ti, tid, x_p0, x_p1, sx_p);
    };
    auto adv_x = [&]() {
        if constexpr (NT == 8u || NT == 16u) {
            x_p0 += 2048u;
            if constexpr (NT == 16u) x_p1 += 2048u;
            if constexpr (!TOKEN) sx_p += mpad;
        }
    };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr bool DIRECT_REG_K8 = (K2 == 8u);
#else
    constexpr bool DIRECT_REG_K8 = false;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if constexpr (DIRECT_REG_K8) {
        (void)aligned;
        if (blk_per > 0u) {
#if defined(DTR_W_KEEP_L2) && DTR_W_KEEP_L2 == 2
            bool keep_l2 = true;
#elif defined(DTR_W_KEEP_L2) && DTR_W_KEEP_L2 == 1
            bool keep_l2 = (m > 8u * NT);
#else
            bool keep_l2 = false;
#endif
            u64 w_pol = w_cache_pol(keep_l2);
            if (active_ti == NT) {
                dense_reg_k8<K2, NT, TOKEN, BOOK, false>(
                    gb, sG, w_pol, blk_per, NT, tid, j, lane, wm, sm, ia, acc, xq, sx, mpad, g0, blk_total, r0, ib0, x_p0, x_p1, sx_p);
            } else {
                dense_reg_k8<K2, NT, TOKEN, BOOK, true>(
                    gb, sG, w_pol, blk_per, active_ti, tid, j, lane, wm, sm, ia, acc, xq, sx, mpad, g0, blk_total, r0, ib0, x_p0, x_p1, sx_p);
            }
        }
#else
    if constexpr (false) {
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    } else if constexpr (S::TMA) {
        if (blk_per > 0u) {
#if defined(DTR_W_KEEP_L2) && DTR_W_KEEP_L2 == 2
            bool keep_l2 = true;
#elif defined(DTR_W_KEEP_L2) && DTR_W_KEEP_L2 == 1
            bool keep_l2 = (m > 8u * NT);
#else
            bool keep_l2 = false;
#endif
            if (aligned && ((sG & 15ull) == 0ull)) {
                if (active_ti == NT) {
                    dense_tma<K2, NT, TOKEN, BOOK, false>(
                        gb, sG, keep_l2, blk_per, NT, tid, j, lane, wm, sm, ia, acc, xq, sx, mpad, g0, blk_total, r0, ib0, x_p0, x_p1, sx_p);
                } else {
                    dense_tma<K2, NT, TOKEN, BOOK, true>(
                        gb, sG, keep_l2, blk_per, active_ti, tid, j, lane, wm, sm, ia, acc, xq, sx, mpad, g0, blk_total, r0, ib0, x_p0, x_p1, sx_p);
                }
            } else {
                dense_kloop<K2, NT, TOKEN, BOOK, true, false>(
                    gb, sG, aligned, w_cache_pol(keep_l2), blk_per, active_ti, tid, j, lane, wm, sm, ia, acc, xq, sx, mpad, g0, blk_total, r0, ib0, x_p0, x_p1, sx_p);
            }
        }
#endif
    } else if constexpr (S::WS == 2u) {
        u64 w_pol = matmul::evict_pol();
        auto load_w = [&](u32* dst, const u8* src) {
            if (aligned) {
#pragma unroll
                for (u32 c = 0u; c < trellis::blk_regs<K2> / 4u; c++) {
                    if (!trellis::blk_part<K2>(c, tid)) continue;
                    u32* p = dst + 1024u * c + (tid << 2u);
                    asm volatile("" : "+l"(p));
                    matmul::cp16_evict(p, src + 4096u * c + (tid << 4u), true, w_pol);
                }
            } else {
#pragma unroll
                for (u32 c = 0u; c < trellis::blk_regs<K2> / 4u; c++) {
                    if (!trellis::blk_part<K2>(c, tid)) continue;
                    u32* p = dst + 1024u * c + (tid << 2u);
                    for (u32 i = 0u; i < 4u; i++) p[i] = trellis::ld_nc_u32(src + 4096u * c + (tid << 4u) + (i << 2u));
                }
            }
        };
        load_w(sm.k.wtiles[0], gb);
        load_x(0u, ib0);
        matmul::cp_commit();
        for (u32 c0 = 0u; c0 < blk_per; c0++) {
            u32 b = c0 & 1u;
            matmul::cp_wait0();
            prim::block_sync();
            if (c0 + 1u < blk_per) {
                gb += sG;
                adv_x();
                load_w(sm.k.wtiles[b ^ 1u], gb);
                load_x(b ^ 1u, ib0 + c0 + 1u);
                matmul::cp_commit();
            }
            if (active_ti == NT) stream_book<Book, NT, false>(sm.k.wtiles[b], sm.k.btab[b] + (lane << 1u), j, NT, wm, ia);
            else stream_book<Book, NT, true>(sm.k.wtiles[b], sm.k.btab[b] + (lane << 1u), j, active_ti, wm, ia);
        }
    } else if (blk_per > 0u) {
#if defined(DTR_W_KEEP_L2) && DTR_W_KEEP_L2 == 2
        bool keep_l2 = true;
#elif defined(DTR_W_KEEP_L2) && DTR_W_KEEP_L2 == 1
        bool keep_l2 = (m > 8u * NT);
#else
        bool keep_l2 = false;
#endif
        u64 w_pol = w_cache_pol(keep_l2);
        if (aligned && active_ti == NT) {
            dense_kloop<K2, NT, TOKEN, BOOK, false, true>(
                gb, sG, true, w_pol, blk_per, NT, tid, j, lane, wm, sm, ia, acc, xq, sx, mpad, g0, blk_total, r0, ib0, x_p0, x_p1, sx_p);
        } else {
            dense_kloop<K2, NT, TOKEN, BOOK, true, false>(
                gb, sG, aligned, w_pol, blk_per, active_ti, tid, j, lane, wm, sm, ia, acc, xq, sx, mpad, g0, blk_total, r0, ib0, x_p0, x_p1, sx_p);
        }
    }
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        if (!TOKEN && ti >= active_ti) break;
        float2 s = make_float2(W_SCALE, W_SCALE);
        if constexpr (TOKEN) {
            s = ti < active_ti ? *reinterpret_cast<const float2*>(sx + r0 + (ti << 3u) + sl) : make_float2(0.0f, 0.0f);
            s.x *= W_SCALE; s.y *= W_SCALE;
            acc[ti][0] = float(ia[ti][0]); acc[ti][1] = float(ia[ti][1]);
            acc[ti][2] = float(ia[ti][2]); acc[ti][3] = float(ia[ti][3]);
        }
        acc[ti][0] *= s.x; acc[ti][1] *= s.y; acc[ti][2] *= s.x; acc[ti][3] *= s.y;
    }
}
}  // namespace a8
#endif
