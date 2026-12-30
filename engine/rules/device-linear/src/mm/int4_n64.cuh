#if defined(MM_I4_R16_N64) && MM_I4_R16_N64
static __device__ __forceinline__ void i4g_n64_load_x(
    u32 (&sx)[16][132], const mma::x_t* xp0, const mma::x_t* xp1,
    bool xok0, bool xok1, u32 warp, u32 lane) {
#if defined(X_BF16)
    *reinterpret_cast<uint4*>(&sx[warp][lane << 2u]) =
        xok0 ? __ldg(reinterpret_cast<const uint4*>(xp0)) : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sx[warp + 8u][lane << 2u]) =
        xok1 ? __ldg(reinterpret_cast<const uint4*>(xp1)) : make_uint4(0u, 0u, 0u, 0u);
#else
    auto ld8 = [](const float* p, bool ok) -> uint4 {
        if (!ok) return make_uint4(0u, 0u, 0u, 0u);
        float4 a0 = __ldg(reinterpret_cast<const float4*>(p));
        float4 a1 = __ldg(reinterpret_cast<const float4*>(p + 4u));
        return make_uint4(mma::f32x2_to_bf16x2(a0.x, a0.y), mma::f32x2_to_bf16x2(a0.z, a0.w),
                          mma::f32x2_to_bf16x2(a1.x, a1.y), mma::f32x2_to_bf16x2(a1.z, a1.w));
    };
    *reinterpret_cast<uint4*>(&sx[warp][lane << 2u]) = ld8(xp0, xok0);
    *reinterpret_cast<uint4*>(&sx[warp + 8u][lane << 2u]) = ld8(xp1, xok1);
#endif
}

template <bool SPLIT>
static __device__ __forceinline__ void fg_int4_r16_n64(
    const mma::x_t* x, const u8* w, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks, i4_r16_n64_smem& sm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 r0 = blockIdx.y * 16u;
    if (r0 >= m || n == 0u) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 wn = warp & 3u, wk = warp >> 2u;
    u32 nb = (n + 63u) >> 6u, ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    u32 n0 = ob << 6u, w_row0 = warp << 3u;
    u32 chunks = k >> 8u, ch_per = SPLIT ? (chunks / ks) : chunks, ch0 = SPLIT ? (p * ch_per) : 0u;
    u64 row_bytes = u64(k >> 5u) * u64(I4G_BLK_B), w_begin = u64(ch0) * u64(I4G_CH256_B);
    u64 w_pol = MM_I4_SMALL_EVICT ? fg_evict_pol() : 0ull;

    u32 lr0 = lane / 9u, lc0 = lane - lr0 * 9u;
    u32 idx1 = lane + 32u, lr1 = idx1 / 9u, lc1 = idx1 - lr1 * 9u;
    u32 gr0 = (n0 + w_row0 + lr0 < n) ? (n0 + w_row0 + lr0) : (n - 1u);
    u32 gr1 = (n0 + w_row0 + lr1 < n) ? (n0 + w_row0 + lr1) : (n - 1u);
    u32 gr2 = (n0 + w_row0 + 7u < n)  ? (n0 + w_row0 + 7u)  : (n - 1u);
    const u8* wp0 = w + u64(gr0) * row_bytes + w_begin + u64(lc0 << 4u);
    const u8* wp1 = w + u64(gr1) * row_bytes + w_begin + u64(lc1 << 4u);
    const u8* wp2 = w + u64(gr2) * row_bytes + w_begin + u64((lane + 1u) << 4u);

    bool xok0 = (r0 + warp < m), xok1 = (r0 + warp + 8u < m);
    const mma::x_t* xp0 = x + u64(xok0 ? (r0 + warp) : 0u) * u64(k) + u64(ch0 << 8u) + (lane << 3u);
    const mma::x_t* xp1 = x + u64(xok1 ? (r0 + warp + 8u) : 0u) * u64(k) + u64(ch0 << 8u) + (lane << 3u);

    float acc[2][4];
#pragma unroll
    for (u32 ti = 0u; ti < 2u; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;

    constexpr u32 ROW8_B = 8u * 36u * 4u;
    const u8* sb0 = reinterpret_cast<const u8*>(sm.k.sw[(wn << 4u) + g]) + (wk << 2u) * I4G_BLK_B;
    const u8* sb0_t = sb0 + 2u + t;

    if (ch_per > 0u) {
        uint4 cur0 = i4_ld_w4(wp0, w_pol), cur1 = i4_ld_w4(wp1, w_pol), cur2;
        if (lane < 8u) cur2 = i4_ld_w4(wp2, w_pol);
        for (u32 ch = 0u; ch < ch_per; ch++) {
            if (ch > 0u) prim::block_sync();
            reinterpret_cast<uint4*>(sm.k.sw[w_row0])[lane] = cur0;
            reinterpret_cast<uint4*>(sm.k.sw[w_row0])[lane + 32u] = cur1;
            if (lane < 8u) reinterpret_cast<uint4*>(sm.k.sw[w_row0])[lane + 64u] = cur2;
            i4g_n64_load_x(sm.k.sx, xp0, xp1, xok0, xok1, warp, lane);
            prim::block_sync();
            wp0 += I4G_CH256_B; wp1 += I4G_CH256_B; wp2 += I4G_CH256_B;
            xp0 += 256u; xp1 += 256u;
            if (ch + 1u < ch_per) {
                cur0 = i4_ld_w4(wp0, w_pol); cur1 = i4_ld_w4(wp1, w_pol);
                if (lane < 8u) cur2 = i4_ld_w4(wp2, w_pol);
            }
#pragma unroll
            for (u32 bl = 0u; bl < 4u; bl++) {
                u32 bo = bl * I4G_BLK_B, p0_x2, p1_x2;
                float p0_f, p1_f, rem0, rem1;
                i4g_split_scale(mma::f16_to_f32(*reinterpret_cast<const u16*>(sb0 + bo)), p0_x2, p0_f, rem0);
                i4g_split_scale(mma::f16_to_f32(*reinterpret_cast<const u16*>(sb0 + ROW8_B + bo)), p1_x2, p1_f, rem1);
                float tmp[2][4];
#pragma unroll
                for (u32 ti = 0u; ti < 2u; ti++) tmp[ti][0] = tmp[ti][1] = tmp[ti][2] = tmp[ti][3] = 0.0f;
#pragma unroll
                for (u32 ks_i = 0u; ks_i < 2u; ks_i++) {
                    u32 qo = bo + (ks_i << 3u);
                    u32 a[4] = {i4g_dec_bf16_s(sb0_t[qo], p0_x2, p0_f),
                                i4g_dec_bf16_s(sb0_t[ROW8_B + qo], p1_x2, p1_f),
                                i4g_dec_bf16_s(sb0_t[qo + 4u], p0_x2, p0_f),
                                i4g_dec_bf16_s(sb0_t[ROW8_B + qo + 4u], p1_x2, p1_f)};
                    u32 x_off = (wk << 6u) + (bl << 4u) + (ks_i << 3u) + t;
#pragma unroll
                    for (u32 ti = 0u; ti < 2u; ti++) {
                        u32 b[2] = {sm.k.sx[(ti << 3u) + g][x_off], sm.k.sx[(ti << 3u) + g][x_off + 4u]};
                        mma::mma_bf16_m16n8k16(tmp[ti], a, b);
                    }
                }
                fg_scale_acc<2u>(acc, tmp, rem0, rem1);
            }
        }
    }
    prim::block_sync();
    if (wk == 1u) {
#pragma unroll
        for (u32 ti = 0u; ti < 2u; ti++) {
            u32 tr = (ti << 3u) + (t << 1u);
            sm.red[wn][tr][g] = acc[ti][0]; sm.red[wn][tr + 1u][g] = acc[ti][1];
            sm.red[wn][tr][g + 8u] = acc[ti][2]; sm.red[wn][tr + 1u][g + 8u] = acc[ti][3];
        }
    }
    prim::block_sync();
    if (wk == 0u) {
#pragma unroll
        for (u32 ti = 0u; ti < 2u; ti++) {
            u32 tr = (ti << 3u) + (t << 1u);
            sm.red[wn][tr][g] += acc[ti][0]; sm.red[wn][tr + 1u][g] += acc[ti][1];
            sm.red[wn][tr][g + 8u] += acc[ti][2]; sm.red[wn][tr + 1u][g + 8u] += acc[ti][3];
        }
    }
    prim::block_sync();
    u32 tr = tid >> 4u, c4 = tid & 15u, c_wn = c4 >> 2u, c_loc = (c4 & 3u) << 2u;
    u32 col = n0 + (c4 << 2u), row = r0 + tr;
    if (row < m && col < n) {
        float v0 = sm.red[c_wn][tr][c_loc], v1 = sm.red[c_wn][tr][c_loc + 1u];
        float v2 = sm.red[c_wn][tr][c_loc + 2u], v3 = sm.red[c_wn][tr][c_loc + 3u];
        u32 p_out = SPLIT ? (blockIdx.x / nb) : 0u;
        u64 off = (SPLIT ? (u64(p_out) * u64(m) + u64(row)) : u64(row)) * u64(n) + u64(col);
        if ((SPLIT || mode == 0u) && (n & 3u) == 0u && col + 3u < n) {
            mma::store_y4(out + off, make_float4(v0, v1, v2, v3));
        } else {
            float vs[4] = {v0, v1, v2, v3};
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                if (col + i < n)
                    mma::store_y(out, off + i, SPLIT ? vs[i] : matmul::epilogue(vs[i], other, off + i, col + i, mode, bias_p));
            }
        }
    }
#else
    (void)x; (void)w; (void)other; (void)bias_p; (void)out; (void)m; (void)n; (void)k; (void)mode; (void)ks; (void)sm;
#endif
}
#endif
