// Fused single-pass online-threshold NVFP4 sparse indexer for sm_120+.
#if defined(TESSERA_CUDA)

namespace {

constexpr u32 DSI_FUSED_THREADS = 512u;

#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
constexpr u32 DSI_FUSED_ROWS = 16u, DSI_FUSED_PIGGY = 256u, DSI_FUSED_SMEM = 37376u;
constexpr u32 DSI_FUSED_FFLUSH = 2368u, DSI_FUSED_FCAP = 2624u;
constexpr u32 DSI_FUSED_CFLUSH = 2528u, DSI_FUSED_CCAP = 2568u;

struct alignas(16) DsIdxMergeSmem {
    u32 pick[DS_IDX_MAX_PICK], scan[DSI_FUSED_ROWS], tb, gt, cnt_gt, ok_f;
};

struct alignas(16) DsIdxFusedSmem {
    union {
        DsIdxNvf4Stage st[2][4];
        u32 pick_f[DSI_FUSED_ROWS][512], pick_c[4][DS_IDX_MAX_PICK];
        DsIdxMergeSmem m;
    } u;
    u64* cta_buf; u64* part_out; u64* part_base; const u32* pt_slot; u64 dense_base;
    u32 my_klen[DSI_FUSED_ROWS], my_slot[DSI_FUSED_ROWS];
    u32 max_klen, same_slot, cur_slot, c_lim, grp, tg, full_groups, tail_groups;
    u32 r0, nr, pass, k_start, k_end, row_u64, part_row_u64, split, do_tail, p_beg;
};
static_assert(sizeof(DsIdxFusedSmem) <= DSI_FUSED_SMEM, "fused smem");
static_assert(sizeof(DsIdxNvf4Stage) * 4u >= DSI_FUSED_ROWS * 256u * sizeof(u32), "st fits hist");

TESSERA_FN u32 dsi_fused_stride(u32 topk, u32 ctopk) { return (topk + 1u) + DSI_FUSED_FCAP + (ctopk ? ((ctopk + 1u) + DSI_FUSED_CCAP) : 0u); }
TESSERA_FN u32 dsi_fused_part_stride(u32 topk, u32 ctopk) { return (topk + 1u) + (ctopk ? (ctopk + 1u) : 0u); }

TESSERA_FN bool dsi_fused_ord(float v, bool in_rng, u32& ord) {
    u32 b = __float_as_uint(v);
    bool ok = in_rng && ((b & 0x7FFFFFFFu) <= 0x7F800000u) && (b != 0xFF800000u);
    ord = ok ? (b ^ (u32(static_cast<int>(b) >> 31) | 0x80000000u)) : 0u;
    return ok;
}

TESSERA_FN float dsi_ord_f32_thr(u32 cut) {
    if (cut < 0x00800000u) return __uint_as_float(0xFF800000u);
    if (cut >= 0xFF800000u) return __uint_as_float(0x7F800000u);
    if (cut >= 0x7F800000u && cut < 0x80800000u) return __uint_as_float(0x80800000u);
    return __uint_as_float(cut ^ ((cut & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu));
}

TESSERA_FN void dsi_mma_nvf4_v(float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb) {
    const u16 z = 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
}

TESSERA_FN void dsi_ldm_x4_s(u32 d[4], u32 a) {
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}

TESSERA_FN uint2 dsi_lds_u2_s(u32 a) {
    uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v;
}

template <typename Val>
TESSERA_FN void dsi_cas(Val* arr, u32 i, u32 j, u32 k) {
    u32 ixj = i ^ j;
    if (ixj > i) { Val a = arr[i], b = arr[ixj]; if (((i & k) == 0u) ? (a > b) : (a < b)) { arr[i] = b; arr[ixj] = a; } }
}

template <typename Val>
TESSERA_FN void dsi_warp_bitonic(Val* arr, u32 n, u32 lane, Val pad) {
    if (n <= 1u) return;
    u32 pow2 = 1u; while (pow2 < n) pow2 <<= 1u;
    for (u32 i = n + lane; i < pow2; i += 32u) arr[i] = pad;
    __syncwarp();
    u32 k_lim = min(pow2, 32u);
    for (u32 base = 0u; base < pow2; base += 32u) {
        u32 i = base + lane; Val v = (i < pow2) ? arr[i] : pad;
        for (u32 k = 2u; k <= k_lim; k <<= 1u) {
            bool asc = ((i & k) == 0u);
            for (u32 j = k >> 1u; j > 0u; j >>= 1u) dsi_shfl_cas(v, lane, j, asc);
        }
        if (i < pow2) arr[i] = v;
    }
    __syncwarp();
    for (u32 k = 64u; k <= pow2; k <<= 1u) {
        for (u32 j = k >> 1u; j >= 32u; j >>= 1u) { for (u32 i = lane; i < pow2; i += 32u) dsi_cas(arr, i, j, k); __syncwarp(); }
        for (u32 base = 0u; base < pow2; base += 32u) {
            u32 i = base + lane; Val v = arr[i]; bool asc = ((i & k) == 0u);
#pragma unroll
            for (u32 j = 16u; j > 0u; j >>= 1u) dsi_shfl_cas(v, lane, j, asc);
            arr[i] = v;
        }
        __syncwarp();
    }
}

template <typename Fn>
TESSERA_FN void dsi_warp_visit(const u64* a, u32 na, const u64* b, u32 nb, u32 lane, Fn&& fn) {
    for (u32 s = 0u; s < (nb > 0u ? 2u : 1u); s++) {
        const u64* p = s ? b : a; u32 n = s ? nb : na;
        for (u32 i0 = 0u; i0 < n; i0 += 32u) {
            u32 i = i0 + lane; bool ok = i < n; u64 kv = ok ? p[i] : 0xFFFFFFFFFFFFFFFFull;
            fn(s, ok, kv, ok && kv != 0xFFFFFFFFFFFFFFFFull);
        }
    }
}

TESSERA_FN void dsi_warp_rx_find(const u32 hist[256], u32 lane, u32 rem, u32& out_tb, u32& out_gt, u32& out_cnt) {
    u32 vals[8], sum = 0u, base = lane << 3u;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) { vals[i] = hist[255u - (base + i)]; sum += vals[i]; }
    u32 wsum = sum;
#pragma unroll
    for (u32 o = 1u; o < 32u; o <<= 1u) { u32 t = __shfl_up_sync(0xFFFFFFFFu, wsum, o); if (lane >= o) wsum += t; }
    u32 excl = wsum - sum, tb = 0u, gt = 0u, cnt = 0u;
    bool hit = (excl < rem) && (rem <= wsum);
    u32 lead = __ffs(__ballot_sync(0xFFFFFFFFu, hit)) - 1u;
    if (hit) {
        u32 acc = excl;
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) { if (acc + vals[i] >= rem) { tb = 255u - (base + i); gt = acc; cnt = vals[i]; break; } acc += vals[i]; }
    }
    out_tb = __shfl_sync(0xFFFFFFFFu, tb, lead); out_gt = __shfl_sync(0xFFFFFFFFu, gt, lead); out_cnt = __shfl_sync(0xFFFFFFFFu, cnt, lead);
}

TESSERA_FN u64 dsi_warp_find_thr(const u64* state, u32 k, const u64* B, u32 nB, u32 lane, u32 hist[256], u64 hint = 0xFFFFFFFFFFFFFFFFull) {
    u32 lm = (1u << lane) - 1u, my_sent = 0u, lo_o = (hint != 0xFFFFFFFFFFFFFFFFull) ? ((~u32(hint >> 32u)) & ~0xFFFFu) : 0u;
    bool use_win = (lo_o >= 0xB8000000u) && (lo_o <= 0xFF000000u);
    for (u32 i = lane; i < 256u; i += 32u) hist[i] = 0u; __syncwarp();
    dsi_warp_visit(state, k, B, nB, lane, [&](u32 s, bool ok, u64 kv, bool v_ok) {
        if (s == 0u && ok && !v_ok) my_sent++;
        u32 bin = v_ok ? u32((~kv) >> 56u) : 0u;
        if (use_win && v_ok) { u32 o = u32((~kv) >> 32u); bin = (o >= lo_o) ? min(1u + ((o - lo_o) >> 16u), 255u) : 0u; }
        dsi_hist_add(hist, bin, v_ok, lane);
    });
    __syncwarp();
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) my_sent += __shfl_xor_sync(0xFFFFFFFFu, my_sent, o);
    if (nB <= my_sent) return 0xFFFFFFFFFFFFFFFEull;
    u32 tb, gt, cnt_tb, cur_sh = 56u; dsi_warp_rx_find(hist, lane, k, tb, gt, cnt_tb); u64 pref = u64(tb) << 56u;
    if (use_win && tb >= 1u && tb <= 254u) { cur_sh = 48u; pref = u64(lo_o + ((tb - 1u) << 16u)) << 32u; }
    else if (use_win) {
        __syncwarp(); for (u32 i = lane; i < 256u; i += 32u) hist[i] = 0u; __syncwarp();
        dsi_warp_visit(state, k, B, nB, lane, [&](u32, bool, u64 kv, bool v_ok) { dsi_hist_add(hist, v_ok ? u32((~kv) >> 56u) : 0u, v_ok, lane); });
        __syncwarp(); dsi_warp_rx_find(hist, lane, k, tb, gt, cnt_tb); cur_sh = 56u; pref = u64(tb) << 56u;
    }
    while (gt + cnt_tb > k && cur_sh > 0u) {
        u64 pmask = ~((1ull << cur_sh) - 1ull);
        if (cnt_tb <= 128u) {
            __syncwarp(); u64* tbuf = reinterpret_cast<u64*>(hist); u32 nt = 0u;
            dsi_warp_visit(state, k, B, nB, lane, [&](u32, bool, u64 kv, bool v_ok) {
                bool hit = v_ok && (((~kv) & pmask) == pref); u32 m = __ballot_sync(0xFFFFFFFFu, hit);
                if (hit) { u32 pos = nt + __popc(m & lm); if (pos < 128u) tbuf[pos] = kv; } nt += __popc(m);
            });
            __syncwarp(); dsi_warp_bitonic<u64>(tbuf, min(nt, 128u), lane, 0xFFFFFFFFFFFFFFFFull); return tbuf[k - gt - 1u];
        }
        u32 sh = (cur_sh > 8u) ? (cur_sh - 8u) : 0u, l_tb, l_gt, l_cnt; u64 m_or = 0ull, m_and = 0xFFFFFFFFFFFFFFFFull;
        __syncwarp(); for (u32 i = lane; i < 256u; i += 32u) hist[i] = 0u; __syncwarp();
        dsi_warp_visit(state, k, B, nB, lane, [&](u32, bool, u64 kv, bool v_ok) {
            u64 desc = ~kv; bool m = v_ok && ((desc & pmask) == pref); if (m) { m_or |= desc; m_and &= desc; }
            dsi_hist_add(hist, m ? u32((desc >> sh) & 0xFFu) : 0u, m, lane);
        });
        __syncwarp(); dsi_warp_rx_find(hist, lane, k - gt, l_tb, l_gt, l_cnt); pref |= u64(l_tb) << sh; gt += l_gt; cnt_tb = l_cnt; cur_sh = sh;
        if (gt + cnt_tb > k && cnt_tb > 128u && cur_sh > 8u) {
#pragma unroll
            for (u32 o = 16u; o > 0u; o >>= 1u) { m_or |= __shfl_xor_sync(0xFFFFFFFFu, m_or, o); m_and &= __shfl_xor_sync(0xFFFFFFFFu, m_and, o); }
            u64 vary = m_or ^ m_and; if (vary == 0ull) return ~m_and;
            u32 nsh = (63u - u32(__clzll(static_cast<long long>(vary))) + 8u) & ~7u; if (nsh < cur_sh) { cur_sh = nsh; pref = m_and & ~((1ull << cur_sh) - 1ull); }
        }
    }
    return ~pref;
}

TESSERA_FN u64 dsi_warp_rx_rep(u64* state, u32 k, u64* B, u32 nB, u32 lane, u32 hist[256], u64 hint = 0xFFFFFFFFFFFFFFFFull) {
    u64 thr = dsi_warp_find_thr(state, k, B, nB, lane, hist, hint), my_max = 0ull;
    u32 lm = (1u << lane) - 1u, n_in = 0u, r_pos = 0u;
    for (u32 j0 = 0u; j0 < nB; j0 += 32u) {
        u32 j = j0 + lane; u64 kv = (j < nB) ? B[j] : 0xFFFFFFFFFFFFFFFFull;
        bool take = (j < nB) && (kv <= thr); u32 m = __ballot_sync(0xFFFFFFFFu, take);
        __syncwarp();
        if (take) B[n_in + __popc(m & lm)] = kv;
        n_in += __popc(m);
    }
    __syncwarp();
    for (u32 i0 = 0u; i0 < k; i0 += 32u) {
        u32 i = i0 + lane; bool ok = i < k; u64 kv = ok ? state[i] : 0ull;
        bool rep = ok && (kv > thr); u32 m = __ballot_sync(0xFFFFFFFFu, rep);
        if (rep) { u32 r = r_pos + __popc(m & lm); if (r < n_in) { kv = B[r]; state[i] = kv; } }
        r_pos += __popc(m);
        if (ok && kv > my_max) my_max = kv;
    }
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) my_max = max(my_max, __shfl_xor_sync(0xFFFFFFFFu, my_max, o));
    if (lane == 0u) state[k] = my_max;
    return my_max;
}

struct DsiKPrefAl8 { uint2 v, vt; };
TESSERA_FN uint2 dsi_ld_u2_256(const uint2* p) { uint2 v; asm("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }

TESSERA_FN DsiKPrefAl8 dsi_pref_k_al8(
    const u8* k_base, u32 c, u32 lane, u32 tok0, u32 lim, const DsIdxFusedSmem& sm, u32 ratio, u32 kd, u32 pshift) {
    u32 lo = 0u, hi = 0u;
    if (lane == 0u && tok0 < lim) {
        u32 pos = tok0 * ratio, row_bytes = (kd >> 4u) * 9u;
        u64 prow = (pshift == 0u) ? (sm.dense_base + u64(pos))
            : ((u64(__ldg(&sm.pt_slot[pos >> pshift]) & 0x3FFFFFFFu) << pshift) | u64(pos & ((1u << pshift) - 1u)));
        u64 addr = reinterpret_cast<u64>(k_base + prow * u64(row_bytes));
        lo = u32(addr); hi = u32(addr >> 32u);
    }
    u64 addr0 = u64(__shfl_sync(0xFFFFFFFFu, lo, 0u)) | (u64(__shfl_sync(0xFFFFFFFFu, hi, 0u)) << 32u);
    u32 k_loc = lane >> 3u; uint2 v = make_uint2(0u, 0u), vt = make_uint2(0u, 0u);
    if (tok0 + k_loc < lim) {
        const uint2* rp = reinterpret_cast<const uint2*>(addr0 + u64(k_loc * 72u));
        v = dsi_ld_u2_256(rp + c); if (c == 7u) vt = dsi_ld_u2_256(rp + 8u);
    }
    return {v, vt};
}

TESSERA_FN void dsi_commit_k_al8(const DsiKPrefAl8& pf, bool ok, DsIdxNvf4Stage& st, u32 kr, u32 c) {
    u32 nl = (c < 7u) ? ((threadIdx.x & 24u) + c + 1u) : (threadIdx.x & 31u);
    u32 nx = __shfl_sync(0xFFFFFFFFu, pf.v.x, nl), ny = __shfl_sync(0xFFFFFFFFu, pf.v.y, nl);
    if (c == 7u) { nx = pf.vt.x; ny = pf.vt.y; }
    u32 w0 = (c < 4u) ? pf.v.x : pf.v.y, w1 = (c < 4u) ? pf.v.y : nx, w2 = (c < 4u) ? nx : ny;
    u32 sh = (c & 3u) << 3u, sb = (w0 >> sh) & 0xFFu;
    *reinterpret_cast<uint2*>(&st.k[kr][(c ^ (kr & 6u)) << 1u]) =
        make_uint2(__funnelshift_rc(w0, w1, sh + 8u), __funnelshift_rc(w1, w2, sh + 8u));
    st.ksc[kr][c] = u8((ok && sb < 0x7Fu) ? sb : 0u);
}

TESSERA_FN void dsi_nvf4_pair_s(u32 k_s, u32 ksc_s, const DsiNvf4QReg& qr, u32 rg, float& w0, float& w1) {
    u32 ba[4], bb[4];
    dsi_ldm_x4_s(ba, k_s); dsi_ldm_x4_s(bb, k_s + 512u);
    uint2 ka = dsi_lds_u2_s(ksc_s), kb = dsi_lds_u2_s(ksc_s + 64u);
    float q00 = 0.0f, q01 = 0.0f, prev0 = 0.0f, prev1 = 0.0f;
#pragma unroll 1
    for (u32 q = 0u; q < 4u; q++) {
        float s0[4] = {}, s1[4] = {}, s2[4] = {}, s3[4] = {}, a[2], b[2];
        dsi_mma_nvf4_v(s0, qr.qa0[0][0], ba,      qr.qs[0][0][0], ka.x); dsi_mma_nvf4_v(s1, qr.qa0[1][0], ba,      qr.qs[0][1][0], ka.x);
        dsi_mma_nvf4_v(s2, qr.qa0[0][0], bb,      qr.qs[0][0][0], kb.x); dsi_mma_nvf4_v(s3, qr.qa0[1][0], bb,      qr.qs[0][1][0], kb.x);
        dsi_mma_nvf4_v(s0, qr.qa0[0][1], ba + 2u, qr.qs[0][0][1], ka.y); dsi_mma_nvf4_v(s1, qr.qa0[1][1], ba + 2u, qr.qs[0][1][1], ka.y);
        dsi_mma_nvf4_v(s2, qr.qa0[0][1], bb + 2u, qr.qs[0][0][1], kb.y); dsi_mma_nvf4_v(s3, qr.qa0[1][1], bb + 2u, qr.qs[0][1][1], kb.y);
        dsi_mma_nvf4_v(s0, qr.qa1[0][0], ba,      qr.qs[1][0][0], ka.x); dsi_mma_nvf4_v(s1, qr.qa1[1][0], ba,      qr.qs[1][1][0], ka.x);
        dsi_mma_nvf4_v(s2, qr.qa1[0][0], bb,      qr.qs[1][0][0], kb.x); dsi_mma_nvf4_v(s3, qr.qa1[1][0], bb,      qr.qs[1][1][0], kb.x);
        dsi_mma_nvf4_v(s0, qr.qa1[0][1], ba + 2u, qr.qs[1][0][1], ka.y); dsi_mma_nvf4_v(s1, qr.qa1[1][1], ba + 2u, qr.qs[1][1][1], ka.y);
        u32 qn = min(q + 1u, 3u);
        dsi_ldm_x4_s(ba, k_s + (qn << 10u)); ka = dsi_lds_u2_s(ksc_s + (qn << 7u));
        dsi_mma_nvf4_v(s2, qr.qa1[0][1], bb + 2u, qr.qs[1][0][1], kb.y); dsi_mma_nvf4_v(s3, qr.qa1[1][1], bb + 2u, qr.qs[1][1][1], kb.y);
        dsi_ldm_x4_s(bb, k_s + (qn << 10u) + 512u); kb = dsi_lds_u2_s(ksc_s + (qn << 7u) + 64u);
        dsi_nvf4_finish(s0, s1, qr, a); dsi_nvf4_finish(s2, s3, qr, b);
        bool hi1 = (rg & 1u) != 0u;
        float p0 = (hi1 ? b[0] : a[0]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? a[0] : b[0], 4u);
        float p1 = (hi1 ? b[1] : a[1]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? a[1] : b[1], 4u);
        if ((q & 1u) == 0u) { prev0 = p0; prev1 = p1; }
        else {
            bool hi2 = (rg & 2u) != 0u;
            float t0 = (hi2 ? p0 : prev0) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? prev0 : p0, 8u);
            float t1 = (hi2 ? p1 : prev1) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? prev1 : p1, 8u);
            if (q == 1u) { q00 = t0; q01 = t1; }
            else { bool hi4 = (rg & 4u) != 0u; w0 = (hi4 ? t0 : q00) + __shfl_xor_sync(0xFFFFFFFFu, hi4 ? q00 : t0, 16u); w1 = (hi4 ? t1 : q01) + __shfl_xor_sync(0xFFFFFFFFu, hi4 ? q01 : t1, 16u); }
        }
    }
}

TESSERA_FN void dsi_nvf4_pair_stage(
    const DsIdxNvf4Stage& st, const DsiNvf4QReg& qr, u32 lane, float& w0, float& w1) {
    u32 rg = lane >> 2u;
    u32 r_ld = lane & 7u;
    u32 c_ld = ((lane >> 3u) << 2u) ^ ((lane & 6u) << 1u);
    u32 k_s = u32(__cvta_generic_to_shared(&st.k[r_ld][c_ld]));
    u32 ksc_s = u32(__cvta_generic_to_shared(&st.ksc[rg]));
    dsi_nvf4_pair_s(k_s, ksc_s, qr, rg, w0, w1);
}

TESSERA_FN void dsi_warp_push2(bool h0, bool h1, u32 o0, u32 o1, u32 kc0, u32 lane, u64* f_sv, u32& fc_cnt) {
    if (!__any_sync(0xFFFFFFFFu, h0 || h1)) return;
    u32 m0 = __ballot_sync(0xFFFFFFFFu, h0), m1 = __ballot_sync(0xFFFFFFFFu, h1);
    u32 f_cnt = fc_cnt & 0xFFFFu, lm = (1u << lane) - 1u;
    if (h0) f_sv[f_cnt + __popc(m0 & lm)] = (u64(~o0) << 32u) | u64(kc0);
    if (h1) f_sv[f_cnt + __popc(m0) + __popc(m1 & lm)] = (u64(~o1) << 32u) | u64(kc0 + 1u);
    fc_cnt += __popc(m0) + __popc(m1);
}

TESSERA_FN void dsi_warp_push1(bool ch, u32 bmx, u32 b, u32 lane, u64* c_sv, u32& fc_cnt) {
    if (!__any_sync(0xFFFFFFFFu, ch)) return;
    u32 cm = __ballot_sync(0xFFFFFFFFu, ch);
    if (ch) c_sv[(fc_cnt >> 16u) + __popc(cm & ((1u << lane) - 1u))] = (u64(~bmx) << 32u) | u64(b);
    fc_cnt += __popc(cm) << 16u;
}

TESSERA_FN void dsi_fused_fine(
    float w0, float w1, u32 lj0, u32 kc0, u32 my_klen, u32 my_end, u32 topk, u32 lane,
    u64* row_p, u32& f_cut, u32& fc_cnt, u32& o0_o, u32& o1_o, bool& ok0_o, bool& ok1_o) {
    u32 o0, o1;
    bool ok0 = dsi_fused_ord(w0, kc0 < my_end, o0), ok1 = dsi_fused_ord(w1, kc0 + 1u < my_end, o1);
    o0_o = o0; o1_o = o1; ok0_o = ok0; ok1_o = ok1;
    if (my_klen <= topk) return;
    u32 lkc0 = lj0 + (lane << 1u), lkc1 = lkc0 + 1u;
    if (lj0 < topk) {
        u32 mn = 0xFFFFFFFFu;
        if (lkc0 < topk) { row_p[lkc0] = ok0 ? ((u64(~o0) << 32u) | u64(kc0)) : 0xFFFFFFFFFFFFFFFFull; mn = min(mn, ok0 ? o0 : 0u); }
        if (lkc1 < topk) { row_p[lkc1] = ok1 ? ((u64(~o1) << 32u) | u64(kc0 + 1u)) : 0xFFFFFFFFFFFFFFFFull; mn = min(mn, ok1 ? o1 : 0u); }
#pragma unroll
        for (u32 o = 16u; o > 0u; o >>= 1u) mn = min(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, o));
        f_cut = min(f_cut, mn);
        if (lj0 + 64u <= topk) return;
    }
    dsi_warp_push2(ok0 && lkc0 >= topk && o0 > f_cut, ok1 && lkc1 >= topk && o1 > f_cut, o0, o1, kc0, lane, row_p + u64(topk + 1u), fc_cnt);
}

TESSERA_FN void dsi_fused_blk(
    u32 o0, u32 o1, bool ok0, bool ok1, u32 j0, u32 lj0, u32 my_klen, u32 my_end, u32 topk,
    u32 ctopk, u32 lane, u64* row_p, u32& c_cut, u32& fc_cnt) {
    u32 my_nblk = (my_klen + 7u) >> 3u;
    if (my_nblk <= ctopk) return;
    u32 bmx = max(ok0 ? o0 : 0u, ok1 ? o1 : 0u);
    bmx = max(bmx, __shfl_xor_sync(0xFFFFFFFFu, bmx, 1u));
    bmx = max(bmx, __shfl_xor_sync(0xFFFFFFFFu, bmx, 2u));
    u32 b = (j0 >> 3u) + (lane >> 2u), lb_base = lj0 >> 3u, lb = lb_base + (lane >> 2u), c_off = topk + 1u + DSI_FUSED_FCAP;
    bool own = (lane & 3u) == 0u;
    if (own && b + 1u == my_nblk) bmx = 0xFF800000u;
    bool b_ok = own && (b < ((my_end + 7u) >> 3u)) && (bmx > 0u);
    if (lb_base < ctopk) {
        u64* c_st = row_p + u64(c_off); u32 mn = 0xFFFFFFFFu;
        if (own && lb < ctopk) { c_st[lb] = b_ok ? ((u64(~bmx) << 32u) | u64(b)) : 0xFFFFFFFFFFFFFFFFull; mn = b_ok ? bmx : 0u; }
#pragma unroll
        for (u32 o = 16u; o > 0u; o >>= 1u) mn = min(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, o));
        c_cut = min(c_cut, mn);
        if (lb_base + 8u <= ctopk) return;
    }
    dsi_warp_push1(b_ok && lb >= ctopk && bmx > c_cut, bmx, b, lane, row_p + u64(c_off + ctopk + 1u), fc_cnt);
}

TESSERA_FN void dsi_fused_flush(
    u32* hist_base, u64* my_row, u32 topk, u32 ctopk, u32 warp, u32 lane,
    bool active, u32 min_pend, u32 split_f, u32 split_c, u32& f_cut, u32& c_cut, u32& fc_cnt) {
    u32* hist = hist_base + (warp << 8u);
#pragma unroll 1
    for (u32 kind = 0u; kind < (ctopk > 0u ? 2u : 1u); kind++) {
        u32 cnt = (kind == 0u) ? (fc_cnt & 0xFFFFu) : (fc_cnt >> 16u);
        if (!active || cnt < min_pend) continue;
        u32 k = (kind == 0u) ? topk : ctopk;
        u64* st = my_row + (kind ? u64(topk + 1u + DSI_FUSED_FCAP) : 0ull);
        u64 ck = dsi_warp_rx_rep(st, k, st + u64(k + 1u), cnt, lane, hist);
        u32 cut = (ck == 0xFFFFFFFFFFFFFFFFull) ? 0u : ~u32(ck >> 32u);
        if (cut > 0u && u32(ck) >= (kind == 0u ? split_f : split_c)) cut -= 1u;
        if (kind == 0u) { f_cut = cut; fc_cnt &= 0xFFFF0000u; } else { c_cut = cut; fc_cnt &= 0x0000FFFFu; }
    }
    prim::block_sync();
}

TESSERA_FN void dsi_emit_sort_big(
    DsIdxFusedSmem& sm, u32* out, u32 live_rows, u32 topk, u32 ctopk, u32 kind, u32 tid) {
    u32 r0 = sm.r0, nr = sm.nr, out_w = topk + ctopk, k = (kind == 0u) ? topk : ctopk, row_u64 = sm.row_u64;
    u64* cta_buf = sm.cta_buf;
    u32 c_off = topk + 1u + DSI_FUSED_FCAP, grp4 = tid >> 7u, stid = tid & 127u, lane = stid & 31u, pow2 = 1u;
    while (pow2 < k) pow2 <<= 1u;
    u32 chunk = pow2 >> 2u, w_base = (stid >> 5u) * chunk;
    for (u32 b0 = 0u; b0 < nr; b0 += 4u) {
        u32 w = b0 + grp4, m = r0 + w; bool valid = (w < nr) && (m < live_rows);
        u32 kl = valid ? sm.my_klen[w] : 0u; bool do_sort = valid && ((kind == 0u ? kl : ((kl + 7u) >> 3u)) > k);
        u32* arr = sm.u.pick_c[grp4];
        if (do_sort) {
            u64* st = cta_buf + u64(w) * u64(row_u64) + (kind ? u64(c_off) : 0ull);
            for (u32 o = 0u; o < chunk; o += 32u) {
                u32 i = w_base + o + lane; u64 kv = (i < k) ? st[i] : 0xFFFFFFFFFFFFFFFFull;
                u32 v = (kv != 0xFFFFFFFFFFFFFFFFull) ? u32(kv) : 0xFFFFFFFFu;
#pragma unroll
                for (u32 ks = 2u; ks <= 32u; ks <<= 1u) {
                    bool asc = ((i & ks) == 0u);
#pragma unroll
                    for (u32 j = ks >> 1u; j > 0u; j >>= 1u) dsi_shfl_cas(v, lane, j, asc);
                }
                arr[i] = v;
            }
        }
        __syncwarp();
        auto grp_sync = [&]() { asm volatile("bar.sync %0, 128;" :: "r"(grp4 + 1u) : "memory"); };
        for (u32 ks = 64u; ks <= pow2; ks <<= 1u) {
            if (ks > chunk) grp_sync();
            u32 half_p = pow2 >> 1u, half_c = chunk >> 1u;
            for (u32 j = ks >> 1u; j >= 32u; j >>= 1u) {
                u32 jm1 = j - 1u;
                if (j >= chunk) { if (do_sort) for (u32 p = stid; p < half_p; p += 128u) { u32 i = ((p & ~jm1) << 1u) | (p & jm1), ixj = i | j, a = arr[i], b = arr[ixj]; if (((i & ks) == 0u) ? (a > b) : (a < b)) { arr[i] = b; arr[ixj] = a; } } grp_sync(); }
                else { if (do_sort) for (u32 p = lane; p < half_c; p += 32u) { u32 i = w_base + (((p & ~jm1) << 1u) | (p & jm1)), ixj = i | j, a = arr[i], b = arr[ixj]; if (((i & ks) == 0u) ? (a > b) : (a < b)) { arr[i] = b; arr[ixj] = a; } } __syncwarp(); }
            }
            if (do_sort) {
                u32* dst = out + u64(m) * u64(out_w) + (kind ? topk : 0u); bool is_last = (ks == pow2);
                for (u32 o = 0u; o < chunk; o += 32u) {
                    u32 i = w_base + o + lane; u32 v = arr[i]; bool asc = ((i & ks) == 0u);
#pragma unroll
                    for (u32 j = 16u; j > 0u; j >>= 1u) dsi_shfl_cas(v, lane, j, asc);
                    if (is_last) { if (i < k) dst[i] = v; } else arr[i] = v;
                }
            }
            __syncwarp();
        }
        grp_sync();
    }
}

TESSERA_FN void dsi_emit_small(u64* st, u32 k, u32 pend, u32* dst, u32* pf, u32 lane) {
    u64* B = st + u64(k + 1u);
    u64 thr = (pend > 0u) ? dsi_warp_find_thr(st, k, B, pend, lane, pf, st[k]) : 0xFFFFFFFFFFFFFFFEull;
    if (pend > 0u) __syncwarp();
    u32 lm = (1u << lane) - 1u, cnt = 0u;
    dsi_warp_visit(st, k, B, pend, lane, [&](u32, bool ok, u64 kv, bool) {
        bool hit = ok && (kv <= thr); u32 bm = __ballot_sync(0xFFFFFFFFu, hit);
        if (hit) { u32 pos = cnt + __popc(bm & lm); if (pos < k) pf[pos] = u32(kv); }
        cnt += __popc(bm);
    });
    u32 n = min(cnt, k); __syncwarp();
    dsi_warp_bitonic<u32>(pf, n, lane, 0xFFFFFFFFu);
    for (u32 i = lane; i < k; i += 32u) dst[i] = (i < n) ? pf[i] : 0xFFFFFFFFu;
}

TESSERA_FN void dsi_fused_emit(
    DsIdxFusedSmem& sm, u32* out, u32 live_rows,
    u32 topk, u32 ctopk, u32 tid, u32 warp, u32 lane, u32 fc_cnt) {
    u32 m = sm.r0 + warp, out_w = topk + ctopk, c_off = topk + 1u + DSI_FUSED_FCAP;
    if (warp < sm.nr && m < live_rows) {
        u32 klen = sm.my_klen[warp]; u32* base_dst = out + u64(m) * u64(out_w);
        u64* wp = sm.cta_buf + u64(warp) * u64(sm.row_u64); u32* pf = sm.u.pick_f[warp];
        if (klen == 0u) for (u32 i = lane; i < out_w; i += 32u) base_dst[i] = 0xFFFFFFFFu;
        else for (u32 kind = 0u; kind < (ctopk > 0u ? 2u : 1u); kind++) {
            u32 k = (kind == 0u) ? topk : ctopk, n_avail = (kind == 0u) ? klen : ((klen + 7u) >> 3u);
            u32* dst = base_dst + (kind ? topk : 0u); u64* st = wp + (kind ? u64(c_off) : 0ull);
            u32 pend = (kind == 0u) ? (fc_cnt & 0xFFFFu) : (fc_cnt >> 16u);
            if (n_avail <= k) for (u32 i = lane; i < k; i += 32u) dst[i] = (i < n_avail) ? i : 0xFFFFFFFFu;
            else if (k <= 512u) dsi_emit_small(st, k, pend, dst, pf, lane);
            else if (pend > 0u) dsi_warp_rx_rep(st, k, st + u64(k + 1u), pend, lane, pf, st[k]);
        }
    }
    if (topk > 512u || ctopk > 512u) {
        prim::block_sync();
        if (topk > 512u) dsi_emit_sort_big(sm, out, live_rows, topk, ctopk, 0u, tid);
        if (ctopk > 512u) dsi_emit_sort_big(sm, out, live_rows, topk, ctopk, 1u, tid);
    }
}

template <bool FULL_SCAN = false>
TESSERA_FN void dsi_fused_save_part(
    DsIdxFusedSmem& sm, u32 topk, u32 ctopk, u32 warp, u32 lane, u32 fc_cnt) {
    if (warp >= sm.nr) return;
    u32 k_start = sm.k_start, k_end = sm.k_end, klen = sm.my_klen[warp];
    u32 my_end = min(klen, k_end), slen = (my_end > k_start) ? (my_end - k_start) : 0u;
    u32 nblk = (klen + 7u) >> 3u, snblk = (slen > 0u) ? (((my_end + 7u) >> 3u) - (k_start >> 3u)) : 0u;
    u64* wp = sm.cta_buf + u64(warp) * u64(sm.row_u64);
    u64* prow = sm.part_out + u64(warp) * u64(sm.part_row_u64);
    u32 c_off = topk + 1u + DSI_FUSED_FCAP, lm = (1u << lane) - 1u;
    u32* hist = reinterpret_cast<u32*>(&sm.u.st[0][0]) + (warp << 8u);
    for (u32 kind = 0u; kind < (ctopk > 0u ? 2u : 1u); kind++) {
        u32 k = (kind == 0u) ? topk : ctopk, n_avail = (kind == 0u) ? klen : nblk, s_avail = (kind == 0u) ? slen : snblk;
        u64* pdst = prow + (kind ? u64(topk + 1u) : 0ull);
        if (n_avail <= k || s_avail == 0u) { if (lane == 0u) pdst[k] = 0ull; continue; }
        u64* st = wp + (kind ? u64(c_off) : 0ull);
        u32 pend = (kind == 0u) ? (fc_cnt & 0xFFFFu) : (fc_cnt >> 16u);
        u32 init_n = FULL_SCAN ? k : min(s_avail, k);
        u32 cnt = 0u;
        if (pend > 0u) dsi_warp_rx_rep(st, k, st + u64(k + 1u), pend, lane, hist);
        for (u32 i0 = 0u; i0 < init_n; i0 += 32u) {
            u32 i = i0 + lane; bool ok = i < init_n; u64 kv = ok ? st[i] : 0xFFFFFFFFFFFFFFFFull;
            bool hit = ok && (kv != 0xFFFFFFFFFFFFFFFFull); u32 bm = __ballot_sync(0xFFFFFFFFu, hit);
            if (hit) { u32 pos = cnt + __popc(bm & lm); if (pos < k) pdst[pos] = kv; }
            cnt += __popc(bm);
        }
        if (lane == 0u) pdst[k] = u64(min(cnt, k));
    }
}

template <bool HAS_C, bool FAST_AL8>
TESSERA_FN void dsi_fused_scan_loop(
    const void* k_buf, const u32* pt, const DsiNvf4QReg& qr,
    u32 my_end, u32 topk, u32 ctopk, u32 ratio, u32 kd, u32 ragged, u32 ctx_param, u32 pshift,
    u32 tid, u32 warp, u32 lane, bool active, DsIdxFusedSmem& sm, u32& f_cut, u32& c_cut, u32& fc_cnt) {
    const u8* k_base = static_cast<const u8*>(k_buf);
    bool has_c = HAS_C && (ctopk > 0u);
    u32 k_req = max(topk, has_c ? (ctopk << 3u) : 0u), l_off = 0u;
    if (tid == 0u) {
        if constexpr (FAST_AL8) { u64 db = u64(sm.cur_slot) * u64(ctx_param); sm.dense_base = db; sm.pt_slot = pt + db; }
        u32 seed_len = has_c ? ((k_req + (k_req >> 1u) + 63u) & ~63u) : max(((topk << 3u) + 63u) & ~63u, 4096u);
        bool dt = (sm.c_lim >= sm.k_start + (seed_len << 1u) + 64u);
        sm.do_tail = dt ? 1u : 0u;
        sm.split = dt ? ((sm.c_lim - seed_len) & ~63u) : sm.k_start;
    }
    prim::block_sync();
    auto do_pref = [&](u32 j0, u32 lim) {
        u32 kr = tid >> 3u, c = tid & 7u;
        if constexpr (FAST_AL8) return dsi_pref_k_al8(k_base, c, lane, j0 + (warp << 2u), lim, sm, ratio, kd, pshift);
        else return dsi_pref_k_nvf4(k_buf, c, lane, j0 + kr, j0 + kr < lim, ragged, pt, sm.cur_slot, ratio, ctx_param, pshift, kd);
    };
    using PrefT = decltype(do_pref(0u, 0u));
    auto do_commit = [&](const PrefT& pf, bool ok, DsIdxNvf4Stage& dst) {
        u32 kr = tid >> 3u, c = tid & 7u;
        if constexpr (FAST_AL8) dsi_commit_k_al8(pf, ok, dst, kr, c); else { (void)ok; dsi_commit_k_nvf4(pf, dst, kr, c); }
    };
    auto calc_any_f = [&]() -> float {
        u32 mk = sm.my_klen[warp];
        return dsi_ord_f32_thr(min((mk > topk) ? f_cut : 0xFFFFFFFFu, (HAS_C && ctopk > 0u && ((mk + 7u) >> 3u) > ctopk) ? c_cut : 0xFFFFFFFFu));
    };
    auto warp_row = [&]() -> u64* { return sm.cta_buf + u64(warp) * u64(sm.row_u64); };
    float any_cut_f = calc_any_f();
#pragma unroll 1
    for (u32 ph = 0u; ph < (sm.do_tail ? 2u : 1u); ph++) {
        u32 p_beg = (sm.do_tail && ph == 0u) ? sm.split : sm.k_start;
        u32 p_end = (sm.do_tail && ph == 1u) ? sm.split : sm.c_lim;
        if (tid == 0u) sm.p_beg = p_beg;
#pragma unroll 1
        for (u32 h = 0u; h < 4u; h++) {
            u32 jh = p_beg + (h << 6u); if (jh >= p_end) break;
            do_commit(do_pref(jh, p_end), jh + (tid >> 3u) < p_end, sm.u.st[0][h]);
        }
        prim::block_sync();
        for (u32 j0 = p_beg; j0 < p_end; j0 += 256u) {
            u32 cur = ((j0 - sm.p_beg) >> 8u) & 1u, nxt = cur ^ 1u; bool has_n0 = (j0 + 256u) < p_end;
#pragma unroll 1
            for (u32 h = 0u; h < 4u; h++) {
                u32 jh = j0 + (h << 6u); if (jh >= p_end) break;
                bool has_nh = (jh + 256u) < p_end;
                PrefT p0 = has_nh ? do_pref(jh + 256u, p_end) : PrefT{};
                if (active && jh < my_end) {
                    float w0 = 0.0f, w1 = 0.0f;
                    dsi_nvf4_pair_stage(sm.u.st[cur][h], qr, lane, w0, w1);
                    if (l_off >= k_req && (jh + 64u) < my_end) {
                        if (__any_sync(0xFFFFFFFFu, fmaxf(w0, w1) > any_cut_f)) {
                            u64* my_row = warp_row();
                            u32 o0, o1; dsi_fused_ord(w0, true, o0); dsi_fused_ord(w1, true, o1);
                            dsi_warp_push2(o0 > f_cut, o1 > f_cut, o0, o1, jh + (lane << 1u), lane, my_row + u64(topk + 1u), fc_cnt);
                            if constexpr (HAS_C) if (ctopk > 0u) {
                                u32 bmx = max(o0, o1);
                                if (__any_sync(0xFFFFFFFFu, bmx > c_cut)) {
                                    bmx = max(bmx, __shfl_xor_sync(0xFFFFFFFFu, bmx, 1u));
                                    bmx = max(bmx, __shfl_xor_sync(0xFFFFFFFFu, bmx, 2u));
                                    dsi_warp_push1(((lane & 3u) == 0u) && bmx > c_cut, bmx, (jh >> 3u) + (lane >> 2u), lane,
                                                   my_row + u64(topk + 1u + DSI_FUSED_FCAP + ctopk + 1u), fc_cnt);
                                }
                            }
                        }
                    } else {
                        u64* my_row = warp_row();
                        u32 o0, o1, mk = sm.my_klen[warp]; bool ok0, ok1;
                        dsi_fused_fine(w0, w1, l_off, jh + (lane << 1u), mk, my_end, topk, lane, my_row, f_cut, fc_cnt, o0, o1, ok0, ok1);
                        if constexpr (HAS_C) if (ctopk > 0u) dsi_fused_blk(o0, o1, ok0, ok1, jh, l_off, mk, my_end, topk, ctopk, lane, my_row, c_cut, fc_cnt);
                        any_cut_f = calc_any_f();
                    }
                    l_off += 64u;
                }
                if (has_nh) do_commit(p0, jh + 256u + (tid >> 3u) < p_end, sm.u.st[nxt][h]);
            }
            bool end_ph0 = !has_n0 && (sm.do_tail != 0u) && (ph == 0u);
            if (has_n0 || end_ph0) {
                bool had_f = active && ((fc_cnt & 0xFFFFu) > 0u), had_c = active && HAS_C && ((fc_cnt >> 16u) > 0u);
                bool trig = end_ph0 ? (had_f || had_c) : (active && ((fc_cnt & 0xFFFFu) >= DSI_FUSED_FFLUSH || (HAS_C && (fc_cnt >> 16u) >= DSI_FUSED_CFLUSH)));
                if (__syncthreads_or(trig)) {
                    u32 cur_f = ((j0 - sm.p_beg) >> 8u) & 1u;
                    dsi_fused_flush(reinterpret_cast<u32*>(&sm.u.st[cur_f][0]), warp_row(), topk, ctopk, warp, lane, active,
                                    end_ph0 ? 1u : DSI_FUSED_PIGGY, sm.do_tail ? sm.split : 0xFFFFFFFFu, sm.do_tail ? (sm.split >> 3u) : 0xFFFFFFFFu, f_cut, c_cut, fc_cnt);
                    any_cut_f = calc_any_f();
                }
                if (end_ph0 && active && l_off > 0u) {
                    u32 mk = sm.my_klen[warp];
                    if (!had_f && mk > topk && f_cut > 0u && f_cut != 0xFFFFFFFFu) f_cut -= 1u;
                    if (HAS_C && ctopk > 0u && !had_c && ((mk + 7u) >> 3u) > ctopk && c_cut > 0u && c_cut != 0xFFFFFFFFu) c_cut -= 1u;
                    any_cut_f = calc_any_f();
                }
            }
        }
    }
}

TESSERA_FN void dsi_fused_group(
    const void* q, const void* w, const void* k_buf, const u32* slots, const u32* positions,
    u32* out, const u32* pt, u32 live_rows, u32 seqs, u32 live_ctx, u32 max_cols,
    u32 ratio, u32 kd, u32 topk, u32 ctopk, u32 ragged, u32 ctx_param, u32 pshift, u32 q_fmt, u32 w_fmt, DsIdxFusedSmem& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, r0 = sm.r0, nr = sm.nr;
    dsi_init_8row<DSI_FUSED_ROWS>(sm, slots, positions, 0u, r0, nr, live_rows, seqs, live_ctx, ratio, ragged, tid, max_cols);
    u32 my_klen = (warp < nr) ? sm.my_klen[warp] : 0u, my_end = min(my_klen, sm.k_end);
    bool need_any = (warp < nr) && (my_end > sm.k_start) && ((my_klen > topk) || (ctopk > 0u && ((my_klen + 7u) >> 3u) > ctopk));
    u32 f_cut = 0xFFFFFFFFu, c_cut = 0xFFFFFFFFu, fc_cnt = 0u;
    if (sm.max_klen > sm.k_start && __syncthreads_or(need_any)) {
        DsiNvf4QReg qr;
        if (need_any) dsi_load_q_nvf4(q, w, r0 + warp, lane >> 2u, lane & 3u, q_fmt, w_fmt, qr);
        if (tid == 0u) sm.pass = 0u;
        prim::block_sync();
        while (sm.pass < (sm.same_slot ? 1u : sm.nr)) {
            u32 pass = sm.pass;
            dsi_pick_pass(sm, pass, sm.nr, sm.k_end, tid);
            if (sm.c_lim > sm.k_start && (sm.same_slot || sm.my_klen[pass] > topk || (ctopk > 0u && ((sm.my_klen[pass] + 7u) >> 3u) > ctopk))) {
                bool active = sm.same_slot ? need_any : (warp == pass && need_any);
                bool fast_al8 = (ragged != 0u) && ((kd & 15u) == 0u) && (u64(ratio) * u64(kd) == 128ull) && ((reinterpret_cast<u64>(k_buf) & 7ull) == 0ull)
                    && ((pshift == 0u) ? (((u64(sm.cur_slot) * u64(ctx_param) * u64(kd)) & 127ull) == 0ull) : (pshift < 32u && (1u << pshift) >= (ratio << 2u)));
                if (fast_al8 && ctopk > 0u) dsi_fused_scan_loop<true, true>(k_buf, pt, qr, my_end, topk, ctopk, ratio, kd, ragged, ctx_param, pshift, tid, warp, lane, active, sm, f_cut, c_cut, fc_cnt);
                else if (fast_al8) dsi_fused_scan_loop<false, true>(k_buf, pt, qr, my_end, topk, ctopk, ratio, kd, ragged, ctx_param, pshift, tid, warp, lane, active, sm, f_cut, c_cut, fc_cnt);
                else dsi_fused_scan_loop<true, false>(k_buf, pt, qr, my_end, topk, ctopk, ratio, kd, ragged, ctx_param, pshift, tid, warp, lane, active, sm, f_cut, c_cut, fc_cnt);
            }
            if (tid == 0u) sm.pass++;
            prim::block_sync();
        }
    }
    if (sm.part_out == nullptr) dsi_fused_emit(sm, out, live_rows, topk, ctopk, tid, warp, lane, fc_cnt);
    else dsi_fused_save_part(sm, topk, ctopk, warp, lane, fc_cnt);
    prim::block_sync();
}

TESSERA_FN void dsi_fused_merge(
    const u32* slots, const u32* positions, u32* out, float* scores, u32 nm, u32 live_rows,
    u32 seqs, u32 live_ctx, u32 max_cols, u32 w_ctas, u32 ratio, u32 topk, u32 ctopk, u32 ragged, DsIdxFusedSmem& sm) {
    u32 rows = min(nm, live_rows), m = blockIdx.x; if (m >= rows) return;
    u32 n_groups = (rows + DSI_FUSED_ROWS - 1u) / DSI_FUSED_ROWS, full_groups = (n_groups / w_ctas) * w_ctas;
    u32 g = m / DSI_FUSED_ROWS, w = m % DSI_FUSED_ROWS; if (g < full_groups) return;
    u32 tg = g - full_groups, k_blks = (max_cols + 63u) >> 6u;
    u64 total_work = u64(n_groups - full_groups) * u64(k_blks), g_lo = u64(tg) * u64(k_blks), g_hi = g_lo + u64(k_blks);
    u32 w_eff = u32(min(u64(w_ctas), total_work));
    u32 b0 = u32(((g_lo + 1ull) * u64(w_eff) - 1ull) / total_work), b1 = u32((g_hi * u64(w_eff) - 1ull) / total_work);
    if (b0 == b1) return;
    u32 tid = threadIdx.x, lane = tid & 31u, out_w = topk + ctopk;
    u32* base_dst = out + u64(m) * u64(out_w);
    u32 s = ragged ? slots[m] : (m / live_ctx), p = ragged ? positions[m] : (m % live_ctx);
    u32 klen = (s < seqs && p < live_ctx) ? min((p + 1u) / ratio, max_cols) : 0u;
    if (klen == 0u) { for (u32 i = tid; i < out_w; i += DSI_FUSED_THREADS) base_dst[i] = 0xFFFFFFFFu; return; }
    u32 row_u64 = dsi_fused_stride(topk, ctopk), part_row_u64 = dsi_fused_part_stride(topk, ctopk), c_off = topk + 1u + DSI_FUSED_FCAP;
    u64* base_u64 = reinterpret_cast<u64*>(scores);
    u64* work_row = base_u64 + u64(tg * DSI_FUSED_ROWS + w) * u64(row_u64);
    u64* part_base = base_u64 + u64(w_ctas) * u64(DSI_FUSED_ROWS) * u64(row_u64);
    auto part_ptr = [&](u32 b, u32 kind) -> const u64* {
        u32 slot = (tg == u32(((u64(b) * total_work) / u64(w_eff)) / u64(k_blks))) ? b : (w_eff + tg - 1u);
        return part_base + (u64(slot) * u64(DSI_FUSED_ROWS) + u64(w)) * u64(part_row_u64) + (kind ? u64(topk + 1u) : 0ull);
    };
    for (u32 kind = 0u; kind < (ctopk > 0u ? 2u : 1u); kind++) {
        u32 k = (kind == 0u) ? topk : ctopk, n_avail = (kind == 0u) ? klen : ((klen + 7u) >> 3u);
        u32* dst = base_dst + (kind ? topk : 0u);
        if (n_avail <= k) { for (u32 i = tid; i < k; i += DSI_FUSED_THREADS) dst[i] = (i < n_avail) ? i : 0xFFFFFFFFu; prim::block_sync(); continue; }
        u64* st = work_row + (kind ? u64(c_off) : 0ull);
        const u64* p_init = part_ptr(b1, kind); u32 n_init = u32(p_init[k]); u64 my_max = 0ull;
        for (u32 i = tid; i < k; i += DSI_FUSED_THREADS) { u64 kv = (i < n_init) ? p_init[i] : 0xFFFFFFFFFFFFFFFFull; st[i] = kv; if (kv > my_max) my_max = kv; }
        prim::block_sync();
        if (b1 == b0 + 1u) {
            const u64* p0 = part_ptr(b0, kind); u32 n0 = u32(p0[k]);
            if (n0 > 0u) dsi_radix_replace<1u, DSI_FUSED_THREADS>(st, k, p0, n0, true, dst, tid, sm.u.m, sm.u.m.pick, DS_IDX_MAX_PICK);
            else dsi_state_emit_final<DSI_FUSED_THREADS>(st, k, dst, tid, sm.u.m);
            continue;
        }
        u64 cut_key = dsi_block_max_u64<DSI_FUSED_THREADS>(my_max, sm.u.m.pick, tid);
        u64* sv = st + u64(k + 1u); u32 sv_cap = (kind == 0u) ? DSI_FUSED_FCAP : DSI_FUSED_CCAP, sv_cnt = 0u;
        for (u32 b = b1; b-- > b0; ) {
            const u64* pb = part_ptr(b, kind); u32 nb = u32(pb[k]); if (nb == 0u) continue;
            if (sv_cnt + nb > sv_cap) {
                dsi_radix_replace<1u, DSI_FUSED_THREADS>(st, k, sv, sv_cnt, false, nullptr, tid, sm.u.m, sm.u.m.pick, DS_IDX_MAX_PICK);
                cut_key = st[k]; sv_cnt = 0u; prim::block_sync();
            }
            if (tid == 0u) sm.u.m.cnt_gt = sv_cnt;
            prim::block_sync();
            for (u32 i0 = 0u; i0 < nb; i0 += DSI_FUSED_THREADS) {
                u32 i = i0 + tid; bool ok = i < nb; u64 kv = ok ? pb[i] : 0xFFFFFFFFFFFFFFFFull;
                dsi_tile_push_u64(ok && (kv < cut_key), kv, sm.u.m.cnt_gt, sv, sv_cap, lane);
            }
            prim::block_sync(); sv_cnt = sm.u.m.cnt_gt; prim::block_sync();
        }
        if (sv_cnt > 0u) dsi_radix_replace<1u, DSI_FUSED_THREADS>(st, k, sv, sv_cnt, true, dst, tid, sm.u.m, sm.u.m.pick, DS_IDX_MAX_PICK);
        else dsi_state_emit_final<DSI_FUSED_THREADS>(st, k, dst, tid, sm.u.m);
    }
}

template <bool DYN_GRP = false, typename Fn>
TESSERA_FN void dsi_fused_dispatch(
    float* scores, u32 rows, u32 max_cols, u32 w_ctas, u32 topk, u32 ctopk, DsIdxFusedSmem& sm,
    Fn&& run_group, u32* grp_ctr = nullptr) {
    if (rows == 0u) return;
    if (threadIdx.x == 0u) {
        u32 row_u64 = dsi_fused_stride(topk, ctopk);
        u32 n_groups = (rows + DSI_FUSED_ROWS - 1u) / DSI_FUSED_ROWS, full_groups = (n_groups / w_ctas) * w_ctas;
        u64* base_u64 = reinterpret_cast<u64*>(scores);
        sm.cta_buf = base_u64 + u64(blockIdx.x) * u64(DSI_FUSED_ROWS) * u64(row_u64);
        sm.row_u64 = row_u64;
        sm.grp = DYN_GRP ? 0u : blockIdx.x; sm.tg = 0u; sm.full_groups = full_groups; sm.tail_groups = n_groups - full_groups;
        sm.part_row_u64 = dsi_fused_part_stride(topk, ctopk);
        sm.part_base = base_u64 + u64(w_ctas) * u64(DSI_FUSED_ROWS) * u64(row_u64);
    }
    prim::block_sync();
    for (;;) {
        if (threadIdx.x == 0u) {
            u32 full_groups = sm.full_groups;
            u32 g = DYN_GRP ? ((sm.grp == 0u && full_groups > 0u) ? atomicAdd(grp_ctr, 1u) : full_groups) : sm.grp;
            if (g < full_groups) {
                u32 grp = DYN_GRP ? ((full_groups - 1u) - g) : g, r0 = grp * DSI_FUSED_ROWS;
                sm.r0 = r0; sm.nr = min(rows - r0, DSI_FUSED_ROWS);
                sm.k_start = 0u; sm.k_end = max_cols; sm.part_out = nullptr;
                if constexpr (!DYN_GRP) sm.grp = grp + w_ctas;
            } else {
                if constexpr (DYN_GRP) sm.grp = 1u;
                u32 tail_groups = sm.tail_groups, k_blks = (max_cols + 63u) >> 6u;
                u64 total_work = u64(tail_groups) * u64(k_blks);
                u32 w_eff = (tail_groups > 0u) ? u32(min(u64(w_ctas), total_work)) : 0u, b = blockIdx.x;
                if (b >= w_eff) { sm.nr = 0u; }
                else {
                    u64 lo_b = (u64(b) * total_work) / u64(w_eff), hi_b = (u64(b + 1u) * total_work) / u64(w_eff);
                    u32 tg_first = u32(lo_b / u64(k_blks)), tg_last = u32((hi_b - 1ull) / u64(k_blks));
                    u32 tg = (sm.tg == 0u) ? tg_first : (sm.tg - 1u);
                    if (tg > tg_last) { sm.nr = 0u; }
                    else {
                        sm.tg = tg + 2u;
                        u64 g_lo = u64(tg) * u64(k_blks), g_hi = g_lo + u64(k_blks);
                        u32 kb0 = u32(max(lo_b, g_lo) - g_lo), kb1 = u32(min(hi_b, g_hi) - g_lo), r0 = (full_groups + tg) * DSI_FUSED_ROWS;
                        sm.r0 = r0; sm.nr = min(rows - r0, DSI_FUSED_ROWS); sm.k_start = kb0 << 6u; sm.k_end = min(kb1 << 6u, max_cols);
                        sm.part_out = (kb0 == 0u && kb1 == k_blks) ? nullptr
                            : (sm.part_base + u64((tg == tg_first) ? b : (w_eff + tg - 1u)) * u64(DSI_FUSED_ROWS) * u64(sm.part_row_u64));
                    }
                }
            }
        }
        prim::block_sync();
        if (sm.nr == 0u) break;
        run_group();
    }
}

TESSERA_FN void dsi_fused_nvf4(
    const void* q, const void* w, const void* k_buf, const u32* slots, const u32* positions,
    u32* out, float* scores, const u32* pt, u32 nm, u32 live_rows, u32 seqs, u32 live_ctx,
    u32 max_cols, u32 ratio, u32 kd, u32 topk, u32 ctopk, u32 ragged, u32 ctx_param, u32 pshift, u32 q_fmt, u32 w_fmt, DsIdxFusedSmem& sm) {
    u32 rows = min(nm, live_rows);
    dsi_fused_dispatch(scores, rows, max_cols, gridDim.x, topk, ctopk, sm, [&]() {
        dsi_fused_group(q, w, k_buf, slots, positions, out, pt, rows, seqs, live_ctx,
                        max_cols, ratio, kd, topk, ctopk, ragged, ctx_param, pshift, q_fmt, w_fmt, sm);
    });
}

constexpr u32 DSI_FCAND_THREADS = 256u;
constexpr u32 DSI_FCAND_SMEM = 46592u;
constexpr u32 DSI_FCAND_SVCAP = 1280u;
constexpr u32 DSI_FCAND_SVFLUSH = 1024u;

struct alignas(16) DsIdxCandMergeSmem {
    u32 pick[1024];
    u32 scan[8];
    u32 tb, gt, cnt_gt, ok_f;
};

struct alignas(16) DsIdxCandFusedSmem {
    u32 raw[2][16][144];
    DsIdxNvf4Stage st[2];
    u64 state[513];
    u64 surv[DSI_FCAND_SVCAP];
    DsIdxCandMergeSmem m;
    u32 sv_cnt;
    u64 cut_key;
};
static_assert(sizeof(DsIdxCandFusedSmem) <= DSI_FCAND_SMEM, "fcand smem");

TESSERA_FN void dsi_cp_async16_ca(void* dst, const void* src, u32 bytes) {
    u32 a = u32(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(src), "r"(bytes) : "memory");
}
TESSERA_FN void dsi_cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }

TESSERA_FN void dsi_nvf4_dot16_2st(
    const DsIdxNvf4Stage& sta, const DsIdxNvf4Stage& stb, const DsiNvf4QReg& qr,
    u32 kb, u32 lane, float a2[2], float b2[2]) {
    u32 ba[4], bb[4], r0 = (kb & ~7u) + (lane & 7u), c = ((lane >> 3u) << 2u) ^ ((lane & 6u) << 1u);
    mma::ldmatrix_x4(ba, &sta.k[r0][c]);
    mma::ldmatrix_x4(bb, &stb.k[r0][c]);
    uint2 ka = *reinterpret_cast<const uint2*>(sta.ksc[kb]);
    uint2 kb_s = *reinterpret_cast<const uint2*>(stb.ksc[kb]);
    float s0[4] = {}, s1[4] = {}, s2[4] = {}, s3[4] = {};
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        const auto& qa = (p == 0u) ? qr.qa0 : qr.qa1;
        const auto& qs = (p == 0u) ? qr.qs[0] : qr.qs[1];
#pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            u32 sa_k = (h == 0u) ? ka.x : ka.y, sb_k = (h == 0u) ? kb_s.x : kb_s.y;
            dsi_mma_nvf4(s0, qa[0][h], ba + (h << 1u), qs[0][h], sa_k);
            dsi_mma_nvf4(s1, qa[1][h], ba + (h << 1u), qs[1][h], sa_k);
            dsi_mma_nvf4(s2, qa[0][h], bb + (h << 1u), qs[0][h], sb_k);
            dsi_mma_nvf4(s3, qa[1][h], bb + (h << 1u), qs[1][h], sb_k);
        }
    }
    dsi_nvf4_finish(s0, s1, qr, a2);
    dsi_nvf4_finish(s2, s3, qr, b2);
}

TESSERA_FN void dsi_fcand_push2(
    float v0, float v1, u32 b, u32 o_base, u32 klen, u32 rg, u32 lane, u32 cut_ord, u64 cut_k,
    DsIdxCandFusedSmem& sm) {
    bool in0 = (b != 0xFFFFFFFFu) && (u64(b) * 8ull + u64(o_base) < u64(klen));
    bool in1 = (b != 0xFFFFFFFFu) && (u64(b) * 8ull + u64(o_base + 1u) < u64(klen));
    u32 o0, o1;
    bool may0 = (rg == 0u) && dsi_fused_ord(v0, in0, o0) && (o0 >= cut_ord);
    bool may1 = (rg == 0u) && dsi_fused_ord(v1, in1, o1) && (o1 >= cut_ord);
    if (__any_sync(0xFFFFFFFFu, may0 || may1)) {
        u32 tok0 = (b << 3u) + o_base;
        u64 kv0 = (u64(~o0) << 32u) | u64(tok0), kv1 = (u64(~o1) << 32u) | u64(tok0 + 1u);
        bool h0 = may0 && (kv0 < cut_k), h1 = may1 && (kv1 < cut_k);
        u32 m0 = __ballot_sync(0xFFFFFFFFu, h0), m1 = __ballot_sync(0xFFFFFFFFu, h1);
        u32 nh = __popc(m0) + __popc(m1);
        if (nh > 0u) {
            u32 base = __shfl_sync(0xFFFFFFFFu, (lane == 0u) ? atomicAdd(&sm.sv_cnt, nh) : 0u, 0u);
            u32 lm = (1u << lane) - 1u;
            if (h0) sm.surv[base + __popc(m0 & lm)] = kv0;
            if (h1) sm.surv[base + __popc(m0) + __popc(m1 & lm)] = kv1;
        }
    }
}

TESSERA_FN void dsi_fcand_flush(u32 topk, u32 tid, u64& cut_k, u32& cut_ord, DsIdxCandFusedSmem& sm) {
    u32 cnt = sm.sv_cnt;
    prim::block_sync();
    if (cnt < DSI_FCAND_SVFLUSH) return;
    dsi_radix_replace<2u, DSI_FCAND_THREADS>(sm.state, topk, sm.surv, cnt, false, nullptr, tid, sm.m, sm.m.pick, 1024u);
    if (tid == 0u) { sm.cut_key = sm.state[topk]; sm.sv_cnt = 0u; }
    prim::block_sync();
    cut_k = sm.cut_key;
    cut_ord = (cut_k == 0xFFFFFFFFFFFFFFFFull) ? 0u : ~u32(cut_k >> 32u);
}

TESSERA_FN void dsi_fcand_unpack_blk(
    const u32* bp, u32 b, u32 klen, u32 warp, u32 r4, u32 c, DsIdxNvf4Stage& st) {
    u32 sh = (c & 3u) << 3u;
#pragma unroll
    for (u32 h = 0u; h < 2u; h++) {
        u32 k = r4 + (h << 2u);
        u32 wi = k * 18u + (c << 1u) + (c >> 2u);
        u32 w0 = bp[wi], w1 = bp[wi + 1u], w2 = bp[wi + 2u];
        u32 sb = (w0 >> sh) & 0xFFu;
        u32 blo = (sh == 24u) ? w1 : __funnelshift_r(w0, w1, sh + 8u);
        u32 bhi = (sh == 24u) ? w2 : __funnelshift_r(w1, w2, sh + 8u);
        u32 kr = (warp << 3u) + k;
        u32 cw = (c ^ (kr & 6u)) << 1u;
        bool ok = (b != 0xFFFFFFFFu) && (u64(b) * 8ull + u64(k) < u64(klen));
        *reinterpret_cast<uint2*>(&st.k[kr][cw]) = make_uint2(blo, bhi);
        st.ksc[kr][c] = u8((ok && sb < 0x7Fu) ? sb : 0u);
    }
}

TESSERA_FN void dsi_fcand_scan_cp16(
    const void* k_buf, const u32* cand, const u32* pt, const DsiNvf4QReg& qr,
    u64 c_row, u32 cand_len, u32 klen, u32 slot, u32 topk,
    u32 ctx_param, u32 pshift, u32 tid, u32 warp, u32 lane,
    DsIdxCandFusedSmem& sm) {
    u32 rg = lane >> 2u, t = lane & 3u, r4 = lane >> 3u, c = lane & 7u;
    u32 n_keys = cand_len << 3u;
    const u8* k_base = static_cast<const u8*>(k_buf);
    const u32* pt_slot = pt + u64(slot) * u64(ctx_param);
    u64 dense_base = u64(slot) * u64(ctx_param);
    u32 pmask = (pshift > 0u && pshift < 32u) ? ((1u << pshift) - 1u) : 0u;
    auto resolve_cp = [&](u32 cb_base, u32 buf, u32& ba_o, u32& bb_o) {
        u32 b_l = 0xFFFFFFFFu, vb_l = 0u;
        u64 a_l = 0ull;
        if (lane < 2u) {
            u32 cb = cb_base + warp + (lane << 3u);
            u32 b = (cb < cand_len) ? __ldg(&cand[c_row + cb]) : 0xFFFFFFFFu;
            if (b != 0xFFFFFFFFu && u64(b) * 8ull < u64(klen)) {
                b_l = b;
                vb_l = u32(min(8ull, u64(klen) - u64(b) * 8ull)) * 72u;
                u32 pos = b << 3u;
                u64 prow = (pshift == 0u)
                    ? (dense_base + u64(pos))
                    : ((u64(__ldg(&pt_slot[pos >> pshift]) & 0x3FFFFFFFu) << pshift)
                       | u64(pos & pmask));
                a_l = reinterpret_cast<u64>(k_base + prow * 72ull);
            }
        }
        ba_o = __shfl_sync(0xFFFFFFFFu, b_l, 0u); bb_o = __shfl_sync(0xFFFFFFFFu, b_l, 1u);
        u32 va = __shfl_sync(0xFFFFFFFFu, vb_l, 0u), vb = __shfl_sync(0xFFFFFFFFu, vb_l, 1u);
        u64 aa = u64(__shfl_sync(0xFFFFFFFFu, u32(a_l), 0u)) | (u64(__shfl_sync(0xFFFFFFFFu, u32(a_l >> 32u), 0u)) << 32u);
        u64 ab = u64(__shfl_sync(0xFFFFFFFFu, u32(a_l), 1u)) | (u64(__shfl_sync(0xFFFFFFFFu, u32(a_l >> 32u), 1u)) << 32u);
        u32 off = lane << 4u, ra = (off < va) ? min(16u, va - off) : 0u, rb = (off < vb) ? min(16u, vb - off) : 0u;
        dsi_cp_async16_ca(&sm.raw[buf][warp][lane << 2u], ra ? reinterpret_cast<const u8*>(aa + off) : k_base, ra);
        dsi_cp_async16_ca(&sm.raw[buf][8u + warp][lane << 2u], rb ? reinterpret_cast<const u8*>(ab + off) : k_base, rb);
        if (lane < 8u) {
            bool sec = (lane >= 4u);
            u32 ch = 32u + (lane & 3u), toff = ch << 4u, vv = sec ? vb : va;
            u64 ad = sec ? ab : aa;
            u32 rt = (toff < vv) ? min(16u, vv - toff) : 0u;
            dsi_cp_async16_ca(&sm.raw[buf][(sec ? 8u : 0u) + warp][ch << 2u], rt ? reinterpret_cast<const u8*>(ad + toff) : k_base, rt);
        }
        attn_cp_commit();
    };

    u32 ba_c = 0xFFFFFFFFu, bb_c = 0xFFFFFFFFu, ba_n = 0xFFFFFFFFu, bb_n = 0xFFFFFFFFu;
    resolve_cp(0u, 0u, ba_c, bb_c);
    if (128u < n_keys) resolve_cp(16u, 1u, ba_n, bb_n);

    u64 cut_k = sm.cut_key;
    u32 cut_ord = 0u;
    u32 kb = (warp << 3u) + rg;
    u32 step = 0u;
    for (u32 j0 = 0u; j0 < n_keys; j0 += 128u, step++) {
        u32 cur = step & 1u;
        if ((j0 + 128u) < n_keys) dsi_cp_wait1();
        else attn_cp_wait0();
        __syncwarp();
        dsi_fcand_unpack_blk(sm.raw[cur][warp], ba_c, klen, warp, r4, c, sm.st[0]);
        dsi_fcand_unpack_blk(sm.raw[cur][8u + warp], bb_c, klen, warp, r4, c, sm.st[1]);
        __syncwarp();
        u32 ba_nn = 0xFFFFFFFFu, bb_nn = 0xFFFFFFFFu;
        if ((j0 + 256u) < n_keys) resolve_cp((j0 + 256u) >> 3u, cur, ba_nn, bb_nn);
        float a2[2], b2[2];
        dsi_nvf4_dot16_2st(sm.st[0], sm.st[1], qr, kb, lane, a2, b2);
#pragma unroll
        for (u32 o = 4u; o < 32u; o <<= 1u) {
            a2[0] += __shfl_xor_sync(0xFFFFFFFFu, a2[0], o);
            a2[1] += __shfl_xor_sync(0xFFFFFFFFu, a2[1], o);
            b2[0] += __shfl_xor_sync(0xFFFFFFFFu, b2[0], o);
            b2[1] += __shfl_xor_sync(0xFFFFFFFFu, b2[1], o);
        }
        dsi_fcand_push2(a2[0], a2[1], ba_c, t << 1u, klen, rg, lane, cut_ord, cut_k, sm);
        dsi_fcand_push2(b2[0], b2[1], bb_c, t << 1u, klen, rg, lane, cut_ord, cut_k, sm);
        ba_c = ba_n; bb_c = bb_n; ba_n = ba_nn; bb_n = bb_nn;
        if ((step & 1u) == 1u) {
            prim::block_sync();
            dsi_fcand_flush(topk, tid, cut_k, cut_ord, sm);
        }
    }
    prim::block_sync();
}

TESSERA_FN void dsi_fcand_scan_gen(
    const void* k_buf, const u32* cand, const u32* pt, const DsiNvf4QReg& qr,
    u64 c_row, u32 cand_len, u32 klen, u32 slot, u32 topk, u32 ratio, u32 kd,
    u32 ragged, u32 ctx_param, u32 pshift, u32 tid, u32 warp, u32 lane,
    DsIdxCandFusedSmem& sm) {
    u32 rg = lane >> 2u, t = lane & 3u, r4 = lane >> 3u, c = lane & 7u;
    u32 n_keys = cand_len << 3u;
    u64 cut_k = sm.cut_key;
    u32 cut_ord = 0u;
    u32 kb = (warp << 3u) + rg;
    for (u32 j0 = 0u; j0 < n_keys; j0 += 64u) {
        u32 cb = (j0 >> 3u) + warp;
        u32 b = (cb < cand_len) ? __ldg(&cand[c_row + cb]) : 0xFFFFFFFFu;
#pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            u32 o = r4 + (h << 2u);
            bool ok = (b != 0xFFFFFFFFu) && (u64(b) * 8ull + u64(o) < u64(klen));
            u32 tok = ok ? ((b << 3u) + o) : 0u;
            DsiKPref pf = dsi_pref_k_nvf4(
                k_buf, c, lane, tok, ok, ragged, pt, slot, ratio, ctx_param, pshift, kd);
            dsi_commit_k_nvf4(pf, sm.st[0], (warp << 3u) + o, c);
        }
        __syncwarp();
        float a2[2];
        dsi_nvf4_dot8(sm.st[0], qr, kb, lane, a2);
#pragma unroll
        for (u32 o = 4u; o < 32u; o <<= 1u) {
            a2[0] += __shfl_xor_sync(0xFFFFFFFFu, a2[0], o);
            a2[1] += __shfl_xor_sync(0xFFFFFFFFu, a2[1], o);
        }
        dsi_fcand_push2(a2[0], a2[1], b, t << 1u, klen, rg, lane, cut_ord, cut_k, sm);
        prim::block_sync();
        dsi_fcand_flush(topk, tid, cut_k, cut_ord, sm);
    }
}

TESSERA_FN void dsi_fused_cand_nvf4(
    const void* q, const void* w, const void* k_buf, const u32* cand,
    const u32* slots, const u32* positions, u32* out, const u32* pt,
    u32 nm, u32 live_rows, u32 seqs, u32 live_ctx, u32 ratio, u32 kd, u32 topk,
    u32 cand_stride, u32 cand_off, u32 cand_len, u32 ragged, u32 ctx_param, u32 pshift,
    u32 q_fmt, u32 w_fmt, DsIdxCandFusedSmem& sm) {
    u32 m = blockIdx.x;
    if (m >= nm || m >= live_rows) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32* dst = out + u64(m) * u64(topk);
    u32 s = ragged ? slots[m] : (m / live_ctx);
    u32 p = ragged ? positions[m] : (m % live_ctx);
    u32 klen = (s < seqs && p < live_ctx) ? ((p + 1u) / ratio) : 0u;
    if (klen == 0u || cand_len == 0u) {
        for (u32 i = tid; i < topk; i += DSI_FCAND_THREADS) dst[i] = 0xFFFFFFFFu;
        return;
    }
    for (u32 i = tid; i <= topk; i += DSI_FCAND_THREADS) sm.state[i] = 0xFFFFFFFFFFFFFFFFull;
    if (tid == 0u) { sm.sv_cnt = 0u; sm.cut_key = 0xFFFFFFFFFFFFFFFFull; }
    prim::block_sync();
    DsiNvf4QReg qr;
    dsi_load_q_nvf4(q, w, m, lane >> 2u, lane & 3u, q_fmt, w_fmt, qr);
    u64 c_row = u64(m) * u64(cand_stride) + u64(cand_off);
    bool fast_cp16 = (ragged != 0u) && (ratio == 1u) && (kd == 128u)
        && (pshift == 0u || (pshift >= 3u && pshift < 32u))
        && ((reinterpret_cast<u64>(k_buf) & 15ull) == 0ull)
        && (pshift != 0u || (((u64(s) * u64(ctx_param)) & 1ull) == 0ull));
    if (fast_cp16) {
        dsi_fcand_scan_cp16(k_buf, cand, pt, qr, c_row, cand_len, klen, s, topk, ctx_param, pshift, tid, warp, lane, sm);
    } else {
        dsi_fcand_scan_gen(k_buf, cand, pt, qr, c_row, cand_len, klen, s, topk, ratio, kd, ragged, ctx_param, pshift, tid, warp, lane, sm);
    }
    if (sm.sv_cnt > 0u) {
        dsi_radix_replace<2u, DSI_FCAND_THREADS>(sm.state, topk, sm.surv, sm.sv_cnt, true, dst, tid, sm.m, sm.m.pick, 1024u);
    } else {
        dsi_state_emit_final<DSI_FCAND_THREADS>(sm.state, topk, dst, tid, sm.m);
    }
}

#endif

}  // namespace

#endif
