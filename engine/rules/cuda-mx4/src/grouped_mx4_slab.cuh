// Prep sort/quant helpers, slab flush, M-chunking, and F32 W2 epilogue.
#if defined(TESSERA_CUDA)

// Per-block expert histogram body.
static __device__ __forceinline__ void mx4_sort_hist_body(
    u32* sm, const u32* ids, u32* block_hist, u32 total_picks, u32 experts, u32 first,
    u32 num_blocks) {
    u32 tid = threadIdx.x;
    for (u32 e = tid; e < experts; e += blockDim.x) sm[e] = 0u;
    prim::block_sync();
    u32 b = blockIdx.x;
    if (b >= num_blocks) return;
    u32 lo = 0u, hi = 0u;
    mx4_pick_span(total_picks, b, num_blocks, lo, hi);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    u32 lane = tid & 31u;
    for (u32 base = lo; base < hi; base += blockDim.x) {
        u32 i = base + tid, e = 0xFFFFFFFFu;
        bool ok = (i < hi) && mx4_local_expert(__ldg(ids + i), first, experts, e);
        u32 same = __match_any_sync(0xFFFFFFFFu, ok ? e : 0xFFFFFFFFu);
        if (ok && lane == static_cast<u32>(__ffs(same) - 1)) atomicAdd(&sm[e], static_cast<u32>(__popc(same)));
    }
#else
    for (u32 i = lo + tid; i < hi; i += blockDim.x) {
        u32 e = 0u;
        if (mx4_local_expert(ids[i], first, experts, e)) atomicAdd(&sm[e], 1u);
    }
#endif
    prim::block_sync();
    u32* dst = block_hist + u64(b) * experts;
    for (u32 e = tid; e < experts; e += blockDim.x) dst[e] = sm[e];
}

// Stable per-block scatter body.
static __device__ __forceinline__ void mx4_sort_scatter_body(
    u32* cur, const u32* ids, const u32* block_off, const u32* offsets, u32* perm,
    u32 total_picks, u32 experts, u32 first, u32 num_blocks) {
    u32 b = blockIdx.x;
    if (b >= num_blocks) return;
    u32 tid = threadIdx.x;
    const u32* bo = block_off + u64(b) * experts;
    for (u32 e = tid; e < experts; e += blockDim.x) cur[e] = __ldg(offsets + e) + __ldg(bo + e);
    prim::block_sync();
    u32 lo = 0u, hi = 0u;
    mx4_pick_span(total_picks, b, num_blocks, lo, hi);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    u32 lane_lt;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lane_lt));
    for (u32 base = lo; base < hi; base += 32u) {
        u32 i = base + tid, e = 0xFFFFFFFFu;
        bool ok = (i < hi) && mx4_local_expert(__ldg(ids + i), first, experts, e);
        u32 same = __match_any_sync(0xFFFFFFFFu, ok ? e : 0xFFFFFFFFu);
        if (ok) {
            u32 ldr = static_cast<u32>(__ffs(same) - 1), pos = 0u;
            if (tid == ldr) { pos = cur[e]; cur[e] = pos + static_cast<u32>(__popc(same)); }
            perm[__shfl_sync(same, pos, ldr) + static_cast<u32>(__popc(same & lane_lt))] = i;
        }
        __syncwarp();
    }
#else
    if (tid != 0u) return;
    for (u32 i = lo; i < hi; i++) {
        u32 e = 0u;
        if (mx4_local_expert(ids[i], first, experts, e)) perm[cur[e]++] = i;
    }
#endif
}

// Prefix-scans per-block histograms into `block_off` and `ec`.
static __device__ __forceinline__ void mx4_scan_expert_blocks(
    const u32* block_hist, u32* block_off, u32* ec, u32 experts, u32 num_blocks) {
    for (u32 e = threadIdx.x; e < experts; e += blockDim.x) {
        u32 total = 0u;
        for (u32 b = 0u; b < num_blocks; b++) {
            u64 at = u64(b) * experts + e;
            block_off[at] = total;
            total += __ldg(block_hist + at);
        }
        ec[e] = total;
    }
}

#endif
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

static __device__ __forceinline__ u64 mx4_evict_pol() {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
static __device__ __forceinline__ u64 mx4_norm_pol() {
    u64 pol;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
static __device__ __forceinline__ uint4 mx4_ld_evict4(const void* p, u64 pol) {
    uint4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}
static __device__ __forceinline__ uint4 mx4_ld_ev256_4(const void* p, u64 pol) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}
static __device__ __forceinline__ uint2 mx4_ld_ev256_2(const void* p, u64 pol) {
    uint2 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

template <bool X_F32, bool OUT_MX4 = false>
static __device__ __forceinline__ void mx4_quant_body(
    const void* x_ptr, u32* out, u32 x_rows, u32 k) {
    u64 total_blks = u64(x_rows) * u64(k >> 5u);
    u64 blk2 = u64(blockIdx.x) * DS41_MX4_THREADS + threadIdx.x, blk = blk2 >> 1u;
    u32 sub = static_cast<u32>(blk2 & 1ull), lane = threadIdx.x & 31u;
    bool ok = blk < total_blks;
    u64 off = (blk << 5u) + (u64(sub) << 4u), ef = mx4_evict_pol();
    float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
    if (ok) {
        if constexpr (X_F32) {
            const float* p = static_cast<const float*>(x_ptr) + off;
            auto ldf = [&](u32 d) {
                uint4 u = mx4_ld_ev256_4(p + d, ef);
                return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                                   __uint_as_float(u.z), __uint_as_float(u.w));
            };
            v0 = ldf(0u); v1 = ldf(4u); v2 = ldf(8u); v3 = ldf(12u);
        } else {
            const u16* p = static_cast<const u16*>(x_ptr) + off;
            auto unp = [](u32 a, u32 b) {
                return make_float4(__uint_as_float(a << 16u), __uint_as_float(a & 0xFFFF0000u),
                                   __uint_as_float(b << 16u), __uint_as_float(b & 0xFFFF0000u));
            };
            uint4 h0 = mx4_ld_ev256_4(p, ef), h1 = mx4_ld_ev256_4(p + 8u, ef);
            v0 = unp(h0.x, h0.y); v1 = unp(h0.z, h0.w);
            v2 = unp(h1.x, h1.y); v3 = unp(h1.z, h1.w);
        }
    }
    u32 uam = max(max(mx4_u4(v0), mx4_u4(v1)), max(mx4_u4(v2), mx4_u4(v3)));
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    u32 sc = 127u;
    u8* dst = reinterpret_cast<u8*>(out);
    if (ok) {
        float inv = 1.0f;
        if constexpr (OUT_MX4) {
            sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx4_scale(__uint_as_float(uam), inv);
            *reinterpret_cast<uint2*>(dst + (off >> 1u)) =
                make_uint2(mma::e2m1x8(v0, v1, inv), mma::e2m1x8(v2, v3, inv));
        } else {
            sc = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
            *reinterpret_cast<uint4*>(dst + off) = make_uint4(
                mx4_pack4(v0, inv), mx4_pack4(v1, inv), mx4_pack4(v2, inv), mx4_pack4(v3, inv));
        }
    }
    u64 s_base = u64(x_rows) * u64(OUT_MX4 ? (k >> 1u) : k);
    u64 wblk = (u64(blockIdx.x) * DS41_MX4_THREADS + (threadIdx.x & ~31u)) >> 1u;
    if (wblk + 16ull <= total_blks) {
        u32 s1 = __shfl_down_sync(0xFFFFFFFFu, sc, 2u), s2 = __shfl_down_sync(0xFFFFFFFFu, sc, 4u), s3 = __shfl_down_sync(0xFFFFFFFFu, sc, 6u);
        u32 sc4 = (sc & 0xFFu) | ((s1 & 0xFFu) << 8u) | ((s2 & 0xFFu) << 16u) | ((s3 & 0xFFu) << 24u);
        u32 p1 = __shfl_down_sync(0xFFFFFFFFu, sc4, 8u), p2 = __shfl_down_sync(0xFFFFFFFFu, sc4, 16u), p3 = __shfl_down_sync(0xFFFFFFFFu, sc4, 24u);
        if (lane == 0u) *reinterpret_cast<uint4*>(dst + s_base + wblk) = make_uint4(sc4, p1, p2, p3);
    } else if (ok && sub == 0u) {
        dst[s_base + blk] = static_cast<u8>(sc);
    }
}

static __device__ __forceinline__ uint4 mx4_ld_cs4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
static __device__ __forceinline__ uint2 mx4_ld_cs2(const void* p) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
static __device__ __forceinline__ void mx4_st_cs4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
static __device__ __forceinline__ u32 mx4_add_bf2(u32 a, u32 b) {
    u32 d;
    asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
static __device__ __forceinline__ u32 mx4_add_bf2_f2(u32 s, u32 b0, u32 b1) {
    return mma::f32x2_to_bf16x2(__uint_as_float(s << 16u) + __uint_as_float(b0),
                                __uint_as_float(s & 0xFFFF0000u) + __uint_as_float(b1));
}

// Reads threadIdx.x without hoisting across register-heavy loops.
static __device__ __forceinline__ u32 mx4_fresh_tid() {
    u32 t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return t;
}

// Finds sorted expert picks in `[tok_lo, tok_hi)`.
static __device__ __forceinline__ u32 mx4_lower_bound(
    const u32* perm, u32 start0, u32 l, u32 r, u64 target) {
    while (l < r) {
        u32 mid = (l + r) >> 1u;
        if (u64(__ldg(perm + start0 + mid)) < target) l = mid + 1u;
        else r = mid;
    }
    return l;
}

static __device__ __forceinline__ void mx4_perm_range(
    const u32* perm, u32 start0, u32 e_tok, u32 tok_lo, u32 tok_hi, u32 out_rows, u32 top_k,
    u32& lo, u32& hi) {
    lo = 0u;
    hi = e_tok;
    if (tok_hi == 0u || (tok_lo == 0u && tok_hi >= out_rows)) return;
    if (tok_lo > 0u) lo = mx4_lower_bound(perm, start0, 0u, e_tok, u64(tok_lo) * u64(top_k));
    if (tok_hi < out_rows) hi = mx4_lower_bound(perm, start0, lo, e_tok, u64(tok_hi) * u64(top_k));
}

// Writes scaled F32 epilogue tiles with coalesced v4.f32 reductions.
template <u32 BN, u32 BM, u32 MI>
static __device__ __forceinline__ void mx4_dmr_emit_ep_f32(
    float (&ep_f32)[16][BN + 4u], const u32 (&rows)[BM], const float (&ep_g)[BM],
    const float acc[MI][4][4], float* out_ptr, u32 m0, u32 n0, u32 n, u32 n_tok,
    u32 m_mask, bool more_iters) {
    constexpr u32 WN_SH = (BN == 256u) ? 3u : 2u, WN_MSK = (1u << WN_SH) - 1u;
    constexpr u32 V4_SH = (BN == 256u) ? 6u : 5u, V4_MSK = (1u << V4_SH) - 1u;
    u32 te = mx4_fresh_tid(), warp = te >> 5u, lane = te & 31u;
    u32 wm_e = warp >> WN_SH, wn = warp & WN_MSK, g = lane >> 2u, t4 = lane & 3u;
    bool v4_ok = (reinterpret_cast<u64>(out_ptr) & 15ull) == 0ull;
    u32 r0 = te >> V4_SH, c4 = (te & V4_MSK) << 2u;
#pragma unroll
    for (u32 mi = 0u; mi < MI; mi++) {
        if (m0 + (mi << 4u) >= n_tok) break;
#pragma unroll
        for (u32 half = 0u; half < 2u; half++) {
            if ((m_mask >> mi) & 1u) {
                u32 lr = (wm_e << 3u) + g, lm = (((wm_e * MI) + mi) << 4u) + (half << 3u) + g;
                if (m0 + lm < n_tok) {
                    float gv = ep_g[lm];
#pragma unroll
                    for (u32 ni = 0u; ni < 4u; ni++) {
                        u32 c = (wn << 5u) + (ni << 3u) + (t4 << 1u);
                        *reinterpret_cast<float2*>(&ep_f32[lr][c]) = make_float2(
                            acc[mi][ni][half << 1u] * gv, acc[mi][ni][(half << 1u) | 1u] * gv);
                    }
                }
            }
            prim::block_sync();
#pragma unroll
            for (u32 p = 0u; p < 2u; p++) {
                u32 lm = (((p * MI) + mi) << 4u) + (half << 3u) + r0;
                if (m0 + lm < n_tok) {
                    u64 rbo = u64(rows[lm]) * u64(n) + u64(n0) + u64(c4);
                    float4 v = *reinterpret_cast<const float4*>(&ep_f32[(p << 3u) + r0][c4]);
                    if (v4_ok) {
                        asm volatile("red.global.v4.f32.add [%0], {%1,%2,%3,%4};"
                                     :: "l"(out_ptr + rbo), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                                     : "memory");
                    } else {
                        atomicAdd(out_ptr + rbo, v.x); atomicAdd(out_ptr + rbo + 1u, v.y);
                        atomicAdd(out_ptr + rbo + 2u, v.z); atomicAdd(out_ptr + rbo + 3u, v.w);
                    }
                }
            }
            if (half == 0u || mi + 1u < MI || more_iters) prim::block_sync();
        }
    }
}

// Flushes one `(M_chunk, N_slab)` tile with streaming stores.
template <bool OUT_F32>
static __device__ __forceinline__ void mx4_flush_slab(
    void* slab_ptr, void* out_ptr, const void* bias, u32 bias_mode,
    u32 rows, u32 cur_n, u32 full_n, u32 n_off, u32 tok_lo, u32 slab_v4_total, bool zero_slab) {
    u32 v4_row = cur_n >> (OUT_F32 ? 2u : 3u);
    u64 idx = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 active_v4 = u64(rows) * v4_row;
    bool can_discard = !zero_slab && ((reinterpret_cast<u64>(slab_ptr) & 127ull) == 0ull);
    if (idx < active_v4) {
        u32 r, c4;
        u32 sh = static_cast<u32>(__ffs(v4_row) - 1), base = v4_row >> sh;
        if (base == 1u) {
            r = static_cast<u32>(idx >> sh);
            c4 = static_cast<u32>(idx) & (v4_row - 1u);
        } else if (base == 3u && active_v4 <= 0xFFFFFFFFull) {
            u32 idx32 = static_cast<u32>(idx);
            r = static_cast<u32>((u64(idx32 >> sh) * 0xAAAAAAABull) >> 33u);
            c4 = idx32 - r * v4_row;
        } else if (active_v4 <= 0xFFFFFFFFull) {
            u32 idx32 = static_cast<u32>(idx);
            r = idx32 / v4_row;
            c4 = idx32 - r * v4_row;
        } else {
            r = static_cast<u32>(idx / v4_row);
            c4 = static_cast<u32>(idx - u64(r) * v4_row);
        }
        uint4 sv = (zero_slab || can_discard)
            ? reinterpret_cast<const uint4*>(slab_ptr)[idx]
            : mx4_ld_cs4(reinterpret_cast<const uint4*>(slab_ptr) + idx);
        if (zero_slab) reinterpret_cast<uint4*>(slab_ptr)[idx] = make_uint4(0u, 0u, 0u, 0u);
        u64 dst_i = ((u64(tok_lo + r) * full_n + n_off) >> (OUT_F32 ? 2u : 3u)) + c4;
        uint4 res = sv;
        if (bias_mode != 0u) {
            u64 ef = mx4_evict_pol();
            if constexpr (OUT_F32) {
                if (bias_mode == 1u) {
                    uint4 bv = mx4_ld_ev256_4(reinterpret_cast<const uint4*>(bias) + dst_i, ef);
                    res = make_uint4(
                        __float_as_uint(__uint_as_float(sv.x) + __uint_as_float(bv.x)),
                        __float_as_uint(__uint_as_float(sv.y) + __uint_as_float(bv.y)),
                        __float_as_uint(__uint_as_float(sv.z) + __uint_as_float(bv.z)),
                        __float_as_uint(__uint_as_float(sv.w) + __uint_as_float(bv.w)));
                } else {
                    uint2 h = mx4_ld_ev256_2(reinterpret_cast<const uint2*>(bias) + dst_i, ef);
                    res = make_uint4(
                        __float_as_uint(__uint_as_float(sv.x) + __uint_as_float(h.x << 16u)),
                        __float_as_uint(__uint_as_float(sv.y) + __uint_as_float(h.x & 0xFFFF0000u)),
                        __float_as_uint(__uint_as_float(sv.z) + __uint_as_float(h.y << 16u)),
                        __float_as_uint(__uint_as_float(sv.w) + __uint_as_float(h.y & 0xFFFF0000u)));
                }
            } else if (bias_mode == 2u) {
                uint4 bv = mx4_ld_ev256_4(reinterpret_cast<const uint4*>(bias) + dst_i, ef);
                res = make_uint4(mx4_add_bf2(sv.x, bv.x), mx4_add_bf2(sv.y, bv.y),
                                 mx4_add_bf2(sv.z, bv.z), mx4_add_bf2(sv.w, bv.w));
            } else {
                const uint4* bp = reinterpret_cast<const uint4*>(bias) + (dst_i << 1u);
                uint4 ba = mx4_ld_ev256_4(bp, ef), bb = mx4_ld_ev256_4(bp + 1ull, ef);
                res = make_uint4(mx4_add_bf2_f2(sv.x, ba.x, ba.y), mx4_add_bf2_f2(sv.y, ba.z, ba.w),
                                 mx4_add_bf2_f2(sv.z, bb.x, bb.y), mx4_add_bf2_f2(sv.w, bb.z, bb.w));
            }
        }
        mx4_st_cs4(reinterpret_cast<uint4*>(out_ptr) + dst_i, res);
    } else if (!zero_slab && !can_discard && idx < u64(slab_v4_total)) {
        (void)mx4_ld_cs4(reinterpret_cast<const uint4*>(slab_ptr) + idx);
    }
    if (can_discard) {
        __syncwarp();
        if ((threadIdx.x & 7u) == 0u && idx + 7ull < u64(slab_v4_total)) {
            asm volatile("discard.global.L2 [%0], 128;"
                         :: "l"(reinterpret_cast<const uint4*>(slab_ptr) + idx) : "memory");
        }
    }
}

#endif
