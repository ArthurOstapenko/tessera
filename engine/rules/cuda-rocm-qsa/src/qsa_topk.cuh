// Atomic-free top-k over one row of block scores.

#if defined(TESSERA_CUDA)
constexpr u32 QSA_SCORE_AHEAD = 4u, QSA_RUN_CAP = 1024u, QSA_CUT_TRIPS = 60u, QSA_MAX_TRIPS = 511u;

static __device__ __forceinline__ float4 qsa_score4(const float* sc, u32 g4, u32 complete) {
    float4 v = make_float4(-1.0f, -1.0f, -1.0f, -1.0f);
    u32 at = g4 << 2u;
    if (at < complete) {
        asm("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(sc + at));
        if (at + 3u >= complete) {
            v.w = -1.0f;
            if (at + 2u >= complete) v.z = -1.0f;
            if (at + 1u >= complete) v.y = -1.0f;
        }
    }
    return v;
}

// Loads QSA_SCORE_AHEAD vectors together, so their latencies overlap.
static __device__ __forceinline__ void qsa_score_rows(
    const float* sc, u32 g4, u32 left, u32 complete, float4 v[QSA_SCORE_AHEAD]) {
#pragma unroll
    for (u32 i = 0u; i < QSA_SCORE_AHEAD; i++)
        v[i] = qsa_score4(sc, (i < left) ? g4 + (i << 5u) : 0x3FFFFFFFu, complete);
}

// Each lane owns a bank column, so nothing needs atomics.
static __device__ __forceinline__ void qsa_tally(u8* cell, float v, int base, u32 shift, int& top) {
    int b = (__float_as_int(fmaxf(v, 0.0f)) >> shift) - base;
    top = max(top, b);
    // Bin 0 also holds all lower scores.
    b = min(max(b, 0), 63);
    u8* p = cell + ((b >> 2) << 7) + (b & 3);
    *p = u8(*p + 1u);
}

struct qsa_cut {
    u32 bin, cnt, before;
    int top;
};

// The highest bin where the count from above reaches `want`.
static __device__ __forceinline__ qsa_cut qsa_window_cut(
    const float* sc, u32 complete, u32 want, int base, u32 shift, u32 warp, u32 lane,
    u32* buf, u32* hist, u32* tops) {
    constexpr u32 EVEN = 0x00FF00FFu;
    u8* cell = reinterpret_cast<u8*>(buf) + (warp << 11u) + (lane << 2u);
    uint4* cells = reinterpret_cast<uint4*>(buf) + (warp << 7u);
    const uint4* mine = cells + ((lane & 30u) << 2u) + ((lane & 1u) << 2u);
    u32 trips = (complete + 1023u) >> 10u, g4 = warp * (trips << 5u) + lane;
    u32 odd = lane & 1u, lo = 0u, hi = 0u;
    int top = 0;
    for (u32 t = 0u; t < trips;) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) cells[(i << 5u) + lane] = make_uint4(0u, 0u, 0u, 0u);
        __syncwarp();
        for (u32 end = min(trips, t + QSA_CUT_TRIPS); t < end; t += QSA_SCORE_AHEAD, g4 += 32u * QSA_SCORE_AHEAD) {
            float4 v[QSA_SCORE_AHEAD];
            qsa_score_rows(sc, g4, trips - t, complete, v);
#pragma unroll
            for (u32 i = 0u; i < QSA_SCORE_AHEAD; i++) {
                qsa_tally(cell, v[i].x, base, shift, top);
                qsa_tally(cell, v[i].y, base, shift, top);
                qsa_tally(cell, v[i].z, base, shift, top);
                qsa_tally(cell, v[i].w, base, shift, top);
            }
        }
        __syncwarp();
        u32 a = 0u, b = 0u;
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            uint4 c = mine[i];
            a += (c.x & EVEN) + (c.y & EVEN) + (c.z & EVEN) + (c.w & EVEN);
            b += ((c.x >> 8u) & EVEN) + ((c.y >> 8u) & EVEN) + ((c.z >> 8u) & EVEN) + ((c.w >> 8u) & EVEN);
        }
        u32 sum = (odd ? b : a) + qsa_shfl_xor(odd ? a : b, 1u);
        lo += sum & 0xFFFFu;
        hi += sum >> 16u;
    }
    u32 swap = qsa_shfl_xor(odd ? lo : hi, 1u);
    u32 first = odd ? swap : lo, suffix = first + (odd ? hi : swap);
#pragma unroll
    for (u32 off = 1u; off < 32u; off <<= 1u) {
        u32 up = qsa_shfl_down(suffix, off);
        if (lane + off < 32u) suffix += up;
        top = max(top, qsa_shfl_xor(top, off));
    }
    hist[(warp << 5u) + lane] = suffix | ((suffix - first) << 16u);
    if (lane == 0u) tops[warp] = u32(top);
    prim::block_sync();
    u32 s0 = 0u, s1 = 0u;
#pragma unroll
    for (u32 w = 0u; w < 8u; w++) {
        u32 v = hist[(w << 5u) + lane];
        s0 += v & 0xFFFFu;
        s1 += v >> 16u;
        top = max(top, int(tops[w]));
    }
    u32 m0 = qsa_ballot(s0 >= want), m1 = qsa_ballot(s1 >= want);
    u32 even_bin = (m0 != 0u) ? (31u - __clz(m0)) << 1u : 0u;
    u32 odd_bin = (m1 != 0u) ? ((31u - __clz(m1)) << 1u) + 1u : 0u;
    qsa_cut cut;
    cut.top = top;
    cut.bin = max(even_bin, odd_bin);
    u32 at = cut.bin >> 1u, sh = (cut.bin & 1u) << 4u;
    cut.cnt = qsa_shfl((cut.bin & 1u) ? s1 : s0, at);
    cut.before = 0u;
#pragma unroll
    for (u32 w = 0u; w < 7u; w++)
        if (w < warp) cut.before += (hist[(w << 5u) + at] >> sh) & 0xFFFFu;
    return cut;
}

static __device__ __forceinline__ void qsa_run_step(u32& x0, u32& x1, u32 lane, u32 flip, u32 bit) {
    u32 y0 = qsa_shfl_xor(x0, flip), y1 = qsa_shfl_xor(x1, flip);
    bool low = (lane & bit) == 0u;
    x0 = low ? max(x0, y0) : min(x0, y0);
    x1 = low ? max(x1, y1) : min(x1, y1);
}

// Sorts 64 distinct words, largest first, two per lane.
static __device__ __forceinline__ void qsa_run_sort64(u32& x0, u32& x1, u32 lane) {
#pragma unroll
    for (u32 k = 2u; k <= 32u; k <<= 1u) {
        qsa_run_step(x0, x1, lane, k - 1u, k >> 1u);
#pragma unroll
        for (u32 j = k >> 2u; j > 0u; j >>= 1u) qsa_run_step(x0, x1, lane, j, j);
    }
    u32 y0 = qsa_shfl_xor(x0, 31u), y1 = qsa_shfl_xor(x1, 31u);
    x0 = max(x0, y1);
    x1 = min(x1, y0);
#pragma unroll
    for (u32 j = 16u; j > 0u; j >>= 1u) qsa_run_step(x0, x1, lane, j, j);
}

// One stable merge-path level, where the left run wins ties.
static __device__ __forceinline__ void qsa_run_merge(
    const u32* keys, const u32* idxs, u32* out_keys, u32* out_idxs, u32 cnt, u32 len, u32 want,
    u32 each, u32 tid) {
    u32 o = tid * each;
    if (o >= want) return;
    u32 pair = o & ~((len << 1u) - 1u), d = o - pair;
    u32 na = min(len, cnt - pair), nb = min(len, cnt - pair - na);
    const u32 *a = keys + pair, *b = a + len;
    u32 i = (d > nb) ? d - nb : 0u, end = min(d, na);
    while (i < end) {
        u32 mid = (i + end) >> 1u;
        if (a[mid] >= b[d - 1u - mid]) i = mid + 1u;
        else end = mid;
    }
    u32 j = d - i, ka = (i < na) ? a[i] : 0u, kb = (j < nb) ? b[j] : 0u;
    for (u32 z = o; z < min(o + each, want); z++) {
        bool left = (j >= nb) || (i < na && ka >= kb);
        out_keys[z] = left ? ka : kb;
        out_idxs[z] = idxs[pair + (left ? i : len + j)];
        if (left) { i++; ka = (i < na) ? a[i] : 0u; }
        else { j++; kb = (j < nb) ? b[j] : 0u; }
    }
}

// Ranked indices of the `want` best scores, or null.
static __device__ __forceinline__ const u32* qsa_run_topk(
    const float* sc, u32 complete, u32 want, u32 tid, u32 warp, u32 lane,
    u32* buf, u32* hist, u32* tops, u32* peaks) {
    if (complete > QSA_MAX_TRIPS << 10u) return nullptr;
    float4 s = qsa_score4(sc, (tid * (complete >> 2u)) >> 8u, complete);
    float peak = fmaxf(fmaxf(s.x, s.y), fmaxf(fmaxf(s.z, s.w), 0.0f));
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) peak = fmaxf(peak, qsa_shfl_xor(peak, off));
    if (lane == 0u) peaks[warp] = __float_as_uint(peak);
    prim::block_sync();
#pragma unroll
    for (u32 w = 0u; w < 8u; w++) peak = fmaxf(peak, __uint_as_float(peaks[w]));
    int expo = __float_as_int(peak) >> 23;
    if (expo < 7) return nullptr;
    // Four octaves around the peak, or eight if too narrow.
    u32 shift = 19u;
    int base = (expo - 2) << 4;
    qsa_cut cut = qsa_window_cut(sc, complete, want, base, shift, warp, lane, buf, hist, tops);
    if (cut.bin == 0u) {
        shift = 20u;
        base = (expo - 6) << 3;
        prim::block_sync();
        cut = qsa_window_cut(sc, complete, want, base, shift, warp, lane, buf, hist, tops);
    }
    int above = ((base + cut.top + 1) << shift) - ((base + int(cut.bin)) << shift);
    while (cut.bin != 0u && cut.cnt > QSA_RUN_CAP && shift != 0u) {
        u32 step = min(shift, 5u);
        base = ((base + int(cut.bin)) << step) - 1;
        shift -= step;
        prim::block_sync();
        cut = qsa_window_cut(sc, complete, want, base, shift, warp, lane, buf, hist, tops);
    }
    if (cut.bin == 0u || cut.cnt > QSA_RUN_CAP || above > (1 << 26)) return nullptr;
    u32 low = u32(base + int(cut.bin)) << shift, cnt = cut.cnt;
    float thr = __uint_as_float(low);
    u32 *k0 = buf, *i0 = buf + QSA_RUN_CAP, *k1 = i0 + QSA_RUN_CAP, *i1 = k1 + QSA_RUN_CAP;
    u32 at = cut.before, below = (1u << lane) - 1u, trips = (complete + 1023u) >> 10u;
    u32 g4 = warp * (trips << 5u) + lane;
    for (u32 t = 0u; t < trips; t += QSA_SCORE_AHEAD, g4 += 32u * QSA_SCORE_AHEAD) {
        float4 rows[QSA_SCORE_AHEAD];
        qsa_score_rows(sc, g4, trips - t, complete, rows);
#pragma unroll
        for (u32 i = 0u; i < QSA_SCORE_AHEAD; i++) {
            float4 v = rows[i];
            u32 b = (g4 + (i << 5u)) << 2u;
            bool h0 = v.x >= thr, h1 = v.y >= thr, h2 = v.z >= thr, h3 = v.w >= thr;
            u32 m0 = qsa_ballot(h0), m1 = qsa_ballot(h1), m2 = qsa_ballot(h2), m3 = qsa_ballot(h3);
            if ((m0 | m1 | m2 | m3) == 0u) continue;
            u32 p = at + __popc(m0 & below) + __popc(m1 & below) + __popc(m2 & below) + __popc(m3 & below);
            if (h0) { k0[p] = __float_as_uint(v.x) - low; i0[p++] = b; }
            if (h1) { k0[p] = __float_as_uint(v.y) - low; i0[p++] = b + 1u; }
            if (h2) { k0[p] = __float_as_uint(v.z) - low; i0[p++] = b + 2u; }
            if (h3) { k0[p] = __float_as_uint(v.w) - low; i0[p] = b + 3u; }
            at += __popc(m0) + __popc(m1) + __popc(m2) + __popc(m3);
        }
    }
    prim::block_sync();
    for (u32 r = warp << 6u; r < cnt; r += 512u) {
        u32 p0 = r + lane, p1 = p0 + 32u;
        u32 x0 = (p0 < cnt) ? ((k0[p0] << 6u) | (63u - lane)) : 0u;
        u32 x1 = (p1 < cnt) ? ((k0[p1] << 6u) | (31u - lane)) : 0u;
        qsa_run_sort64(x0, x1, lane);
        if (p0 < cnt) { k1[p0] = x0 >> 6u; i1[p0] = i0[r + 63u - (x0 & 63u)]; }
        if (p1 < cnt) { k1[p1] = x1 >> 6u; i1[p1] = i0[r + 63u - (x1 & 63u)]; }
    }
    prim::block_sync();
    for (u32 len = 64u; len < cnt; len <<= 1u) {
        bool last = (len << 1u) >= cnt;
        qsa_run_merge(k1, i1, k0, i0, cnt, len, last ? want : cnt, last ? (want + 255u) >> 8u : 4u, tid);
        prim::block_sync();
        u32 *tk = k0, *ti = i0;
        k0 = k1; i0 = i1; k1 = tk; i1 = ti;
    }
    return i1;
}
#endif
