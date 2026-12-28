// One-pass WY GDN prefill: prep warps feed the apply warps.

#include "delta_tree_wy_common.cuh"

#if defined(TESSERA_CUDA)

// Two bits per tensor: 0 f32, 1 bf16, 2 f16.
#ifndef TWY_IO
#define TWY_IO 0x555
#endif

namespace {

TESSERA_FN constexpr u32 sp_fmt(u32 i) { return (u32(TWY_IO) >> (i << 1u)) & 3u; }
constexpr bool SP_QK16 = sp_fmt(0u) == 1u && sp_fmt(1u) == 1u, SP_V16 = sp_fmt(2u) == 1u, SP_OUT16 = sp_fmt(5u) == 1u;
// Each apply warp holds SP_NV panels of eight state columns.
constexpr u32 SP_AW = TWY_WIDE ? 8u : 4u, SP_NV = TWY_WIDE ? 2u : 1u, SP_COLS = SP_AW * SP_NV * 8u;
constexpr u32 SP_APPLY = SP_AW * 32u, SP_PREP = 128u, SP_THREADS = SP_APPLY + SP_PREP, SP_GROUPS = 1u;
constexpr u32 SP_TRI = 80u, SP_WIN = 128u, SP_SEGS = SP_COLS >> 3u, SP_LIVE = 1u, SP_FAST = 2u;

// One chunk's inputs and operators.
struct alignas(256) SpChunk {
    u32 k[TWY_CHUNK][TWY_STRIDE_K], q[TWY_CHUNK][TWY_STRIDE_K], v[TWY_CHUNK][SP_COLS >> 1u];
    u32 tri[3][(SP_TRI + 8u) * 4u];  // L' hi, L' lo, CQ: ten 8x8 blocks, then zeros.
    float eg[TWY_CHUNK], cd[TWY_CHUNK];  // Raw decay and rate words until `sp_ops` replaces them.
};
struct SpSeq { float q[TWY_DK], k[TWY_DK]; u32 slot[TWY_CHUNK], pos[TWY_CHUNK]; };
// Three chunks in flight, operator workspace and one scan window.
struct alignas(256) SpSmem {
    SpChunk buf[3];
    float nl[TWY_CHUNK][TWY_CHUNK], gc[TWY_CHUNK], beta[TWY_CHUNK];  // nl[c][r] = -L[r][c]
    uint4 head[SP_WIN];  // First position, last position, SP_LIVE | SP_FAST, next live chunk.
    u32 live[4], bad[3][4];
};
static_assert(sizeof(SpSmem) == (TWY_WIDE ? 94208u : 75776u), "SpSmem size");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

struct SpIo {
    const void *q, *k, *v, *decay, *rate; void* out; float scale;
    u32 heads, kv_heads, width, h, kh, vt; bool aligned;
    TESSERA_FN u64 at(u32 row, u32 col) const { return (u64(row) * u64(heads) + u64(h)) * u64(width) + u64(col); }
};
TESSERA_FN u32 sp_movm(u32 x) { u32 y; asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x)); return y; }
TESSERA_FN void sp_ldm4t(u32 (&r)[4], u32 addr) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr)); }
TESSERA_FN void sp_cp16(u32 dst, const void* src, bool on) { u32 n = on ? 16u : 0u; asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory"); }
TESSERA_FN void sp_cp4(u32 dst, u64 src, bool on) { u32 n = on ? 4u : 0u; asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory"); }
TESSERA_FN void sp_put(u64 dst, u32 v, bool on) { u32 n = on ? 1u : 0u; asm volatile("{.reg .pred p; setp.ne.u32 p, %2, 0; @p st.global.u32 [%0], %1;}" :: "l"(dst), "r"(v), "r"(n) : "memory"); }
TESSERA_FN float sp_exp(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.44269504f)); return y; }
// Address of one decay or rate value.
TESSERA_FN u64 sp_gate_at(const void* p, u64 i, u32 fmt) { return reinterpret_cast<u64>(p) + (i << (fmt == 0u ? 2u : 1u)); }
// That value, read from the aligned word around it.
TESSERA_FN float sp_gate(float word, u64 at, u32 fmt) {
    u32 w = __float_as_uint(word); u16 half = u16(w >> (u32(at & 2ull) << 3u));
    return fmt == 0u ? word : (fmt == 1u ? prim::from_bf16(half) : twy_f16_f32(half));
}
// Four rows per vector, no bank conflicts within a tile.
TESSERA_FN u32 sp_nl(u32 c, u32 r) { return r ^ ((c & 7u) << 2u); }
// Turns an m16n8 sum into k16n8 hi and lo operands.
TESSERA_FN void sp_to_b(const float c[4], u32 hi[2], u32 lo[2]) {
    u32 h0, l0, h1, l1; twy_pack_hilo(c[0], c[1], h0, l0); twy_pack_hilo(c[2], c[3], h1, l1);
    hi[0] = sp_movm(h0); hi[1] = sp_movm(h1); lo[0] = sp_movm(l0); lo[1] = sp_movm(l1);
}
struct SpPrepBar { TESSERA_FN void operator()() const { asm volatile("bar.sync %0, %1;" :: "r"(1u), "r"(SP_PREP) : "memory"); } };
TESSERA_FN void sp_apply_bar() { asm volatile("bar.sync %0, %1;" :: "r"(2u), "r"(SP_APPLY) : "memory"); }
TESSERA_FN u32 sp_vseg(u32 r, u32 c8) { return c8 ^ (TWY_WIDE ? (r & 7u) : ((r >> 1u) & 3u)); }

// Starts copying one chunk's inputs, zero filling rows past `cnt`.
TESSERA_FN void sp_fetch(SpChunk& b, const SpIo& io, u32 r_base, u32 cnt, u32 tid) {
    u32 warp = tid >> 5u, lane = tid & 31u;
    if constexpr (SP_QK16) {
        if ((warp & 1u) == 0u) {  // Warp 1 is still inverting L.
            u32 r0 = lane >> 4u, d8 = lane & 15u, dst = twy_smem_addr(warp == 0u ? &b.k[0][0] : &b.q[0][0]) + (r0 << 8u) + ((d8 ^ r0) << 4u);
            const uint4* src = static_cast<const uint4*>(warp == 0u ? io.k : io.q) + (u64(r_base + r0) * u64(io.kv_heads) + u64(io.kh)) * 16ull + u64(d8);
#pragma unroll
            for (u32 i = 0u; i < 16u; i++) sp_cp16((dst ^ ((i & 3u) << 5u)) + (i << 9u), src + u64(i) * u64(io.kv_heads) * 32ull, r0 + (i << 1u) < cnt);
        }
    } else twy_load_qk_rows<false, true, false>(b.k, b.q, TwyDirectRow{r_base}, io.q, io.k, io.kv_heads, io.kh, cnt, sp_fmt(0u), sp_fmt(1u), false, false, tid, 0x4280u, 64.0f);
    if (warp != 3u) return;
    if constexpr (SP_V16) {
#pragma unroll
        for (u32 i = 0u; i < SP_SEGS; i++) {
            u32 lin = lane + (i << 5u), r = lin / SP_SEGS, c8 = lin % SP_SEGS, col = io.vt + (c8 << 3u);
            sp_cp16(twy_smem_addr(&b.v[r][sp_vseg(r, c8) << 2u]), static_cast<const uint4*>(io.v) + (io.at(r_base + r, col) >> 3u), r < cnt && col < io.width);
        }
    }
    u64 rh = u64(r_base + lane) * u64(io.heads) + u64(io.h);
    sp_cp4(twy_smem_addr(&b.eg[lane]), sp_gate_at(io.decay, rh, sp_fmt(3u)) & ~3ull, lane < cnt);
    sp_cp4(twy_smem_addr(&b.cd[lane]), sp_gate_at(io.rate, rh, sp_fmt(4u)) & ~3ull, lane < cnt);
}
TESSERA_FN u32 sp_next(const u32 mask[4], u32 from) {
#pragma unroll 1
    for (u32 w = from >> 5u; w < 4u; w++) { u32 m = mask[w]; if (w == (from >> 5u)) m &= 0xFFFFFFFFu << (from & 31u); if (m != 0u) return (w << 5u) + u32(__ffs(int(m))) - 1u; }
    return 128u;
}
// One window's headers. Fast chunks are consecutive rows of `s`.
TESSERA_FN void sp_scan(SpSmem& sm, const u32* slots, const u32* positions, u32 s, u32 rows, u32 nch, u32 win, bool aligned, u32 tid) {
    u32 warp = tid >> 5u, lane = tid & 31u;
#pragma unroll 1
    for (u32 j = warp; j < SP_WIN && win + j < nch; j += 64u) {
        u32 sl[16], po[16];
#pragma unroll
        for (u32 i = 0u; i < 16u; i++) { u32 r = ((win + j + (i << 2u)) << 5u) + lane; bool in = r < rows; sl[i] = in ? slots[r] : 0xFFFFFFFFu; po[i] = in ? positions[r] : 0u; }
#pragma unroll
        for (u32 i = 0u; i < 16u; i++) {
            u32 c = j + (i << 2u), r = (win + c) << 5u;
            if (r >= rows) break;
            u32 cnt = (rows - r < TWY_CHUNK) ? rows - r : TWY_CHUNK, up = __shfl_up_sync(0xFFFFFFFFu, po[i], 1); bool mine = sl[i] == s;
            bool any = __any_sync(0xFFFFFFFFu, mine), ok = __all_sync(0xFFFFFFFFu, lane >= cnt || (mine && (lane == 0u || (po[i] != 0u && po[i] != up))));
            u32 p0 = __shfl_sync(0xFFFFFFFFu, po[i], 0), p1 = __shfl_sync(0xFFFFFFFFu, po[i], cnt - 1u);
            if (lane == 0u) sm.head[c] = make_uint4(p0, p1, (any ? SP_LIVE : 0u) | (ok && aligned && cnt > 3u ? SP_FAST : 0u), SP_WIN);
        }
    }
    SpPrepBar{}();
    u32 live = __ballot_sync(0xFFFFFFFFu, win + tid < nch && (sm.head[tid].z & SP_LIVE) != 0u);
    if (lane == 0u) sm.live[warp] = live;
    SpPrepBar{}();
    sm.head[tid].w = sp_next(sm.live, tid + 1u);
}
// Builds one chunk's operators, true when it needs exact rows.
TESSERA_FN bool sp_ops(SpSmem& sm, SpChunk& b, const SpIo& io, u32 r_base, u32 cnt, u32 tid) {
    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u, wm = warp >> 1u, wn = warp & 1u; bool bad = false; float rate = 0.0f;
    SpPrepBar{}();  // Publishes copied data, private to its thread until now.
    if (warp == 1u) {  // Sums the decays, and inverts L below.
        u64 rh = u64(r_base + lane) * u64(io.heads) + u64(io.h);
        float decay = sp_gate(b.eg[lane], sp_gate_at(io.decay, rh, sp_fmt(3u)), sp_fmt(3u)), sc = fmaxf(decay, -88.0f);
        rate = sp_gate(b.cd[lane], sp_gate_at(io.rate, rh, sp_fmt(4u)), sp_fmt(4u)); bad = !(decay <= 0.0f) || !(fabsf(rate) <= 16.0f);
#pragma unroll
        for (u32 off = 1u; off < TWY_CHUNK; off <<= 1u) { float up = __shfl_up_sync(0xFFFFFFFFu, sc, off); if (lane >= off) sc += up; }
        // Padding rows are zero, so lane 31 has the total.
        sm.gc[lane] = sc; sm.beta[lane] = rate; b.eg[lane] = sp_exp(sc); b.cd[lane] = sp_exp(__shfl_sync(0xFFFFFFFFu, sc, 31) - sc);
        SpPrepBar{}();
    } else {  // The others form K K' and Q K' lower tiles.
        float kk[2][4] = {}, qk[2][4] = {}; u32 l7 = lane & 7u, base = twy_smem_addr(&b.k[0][0]);
        u32 a0 = base + (((wm << 4u) + (lane & 15u)) << 8u) + (((lane >> 4u) ^ l7) << 4u), b0 = base + (((wn << 4u) + ((lane >> 4u) << 3u) + l7) << 8u) + ((((lane >> 3u) & 1u) ^ l7) << 4u);
#pragma unroll
        for (u32 f = 0u; f < 8u; f++) {
            u32 ka[4], qa[4], kb[4], a = a0 ^ (f << 5u); twy_ldm4(kb, b0 ^ (f << 5u)); twy_ldm4(ka, a); twy_ldm4(qa, a + 8192u);
            twy_mma(kk[0], ka, kb); twy_mma(kk[1], ka, kb + 2u); twy_mma(qk[0], qa, kb); twy_mma(qk[1], qa, kb + 2u);
        }
        SpPrepBar{}();
        float gr[2], br[2], e[2][2][2]; float2 gl[2]; u32 r0 = (wm << 4u) + g, c0 = (wn << 4u) + (t << 1u);
#pragma unroll
        for (u32 i = 0u; i < 2u; i++) { gr[i] = sm.gc[r0 + (i << 3u)]; br[i] = sm.beta[r0 + (i << 3u)]; gl[i] = *reinterpret_cast<const float2*>(&sm.gc[c0 + (i << 3u)]); }
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) { u32 m = i >> 1u, n = i & 1u; e[m][n][0] = sp_exp(gr[m] - gl[n].x); e[m][n][1] = sp_exp(gr[m] - gl[n].y); }
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            u32 m = i >> 1u, n = i & 1u, r = r0 + (m << 3u), rb = (wm << 1u) + m, cb = (wn << 1u) + n; float pair[2];
#pragma unroll
            for (u32 j = 0u; j < 2u; j++) {
                u32 c = c0 + (n << 3u) + j; float x = kk[n][(m << 1u) + j], l = (c < r) ? br[m] * e[m][n][j] * x : 0.0f, bx = br[m] * x;
                bad |= !(fabsf(l) <= 4.0f) || (c == r && !(x <= 4096.0f && bx >= -1.0f && bx <= 2.0f));
                sm.nl[c][sp_nl(c, r)] = -l; pair[j] = (c <= r) ? e[m][n][j] * qk[n][(m << 1u) + j] : 0.0f;
            }
            if (cb <= rb) b.tri[2][((((rb * (rb + 1u)) >> 1u) + cb) << 5u) + lane] = twy_pack_bf16(pair[0], pair[1]);
        }
    }
    SpPrepBar{}();
    if (warp != 1u) return bad;
    // Forward substitution on diag(rate), one column of L' per lane.
    float x[TWY_CHUNK];
#pragma unroll
    for (u32 i = 0u; i < TWY_CHUNK; i++) x[i] = (lane == i) ? rate : 0.0f;
#pragma unroll
    for (u32 c = 0u; c < TWY_CHUNK - 1u; c++) {
#pragma unroll
        for (u32 r4 = (c + 1u) & ~3u; r4 < TWY_CHUNK; r4 += 4u) {
            float4 n = *reinterpret_cast<const float4*>(&sm.nl[c][sp_nl(c, r4)]);
            if (r4 > c) x[r4] = fmaf(n.x, x[c], x[r4]);
            if (r4 + 1u > c) x[r4 + 1u] = fmaf(n.y, x[c], x[r4 + 1u]);
            if (r4 + 2u > c) x[r4 + 2u] = fmaf(n.z, x[c], x[r4 + 2u]);
            x[r4 + 3u] = fmaf(n.w, x[c], x[r4 + 3u]);
        }
    }
    u32 cb = lane >> 3u, at = ((cb << 3u) + (lane & 7u)) << 2u;
#pragma unroll
    for (u32 rb = 0u; rb < 4u; rb++) {
        uint4 hi, lo; const float* y = x + (rb << 3u); twy_pack_hilo(y[0], y[1], hi.x, lo.x); twy_pack_hilo(y[2], y[3], hi.y, lo.y); twy_pack_hilo(y[4], y[5], hi.z, lo.z); twy_pack_hilo(y[6], y[7], hi.w, lo.w);
        if (cb <= rb) { *reinterpret_cast<uint4*>(&b.tri[0][at + ((rb * (rb + 1u)) << 4u)]) = hi; *reinterpret_cast<uint4*>(&b.tri[1][at + ((rb * (rb + 1u)) << 4u)]) = lo; }
    }
    return bad;
}
// One chunk for this warp's panels, `np` inside the width.
TESSERA_FN void sp_apply(SpChunk& b, const SpIo& io, float s[SP_NV][8][4], u32 np, u32 r_base, u32 cnt, u32 warp, u32 lane, u32 g, u32 t) {
    u32 l7 = lane & 7u, mb = (lane >> 3u) & 1u, kb = lane >> 4u, j4 = (mb | (kb << 1u)) << 2u, base = twy_smem_addr(&b.k[0][0]);
    u32 a0 = base + (((mb << 3u) + l7) << 8u) + ((kb ^ l7) << 4u), at0 = base + (((kb << 3u) + l7) << 8u) + ((mb ^ l7) << 4u), tr = twy_smem_addr(&b.tri[0][0]) + (l7 << 4u);
    u32 t00 = tr + (((0x2A10u >> j4) & 15u) << 7u), t10 = tr + (((0x7463u >> j4) & 15u) << 7u), t11 = tr + (((0x9A85u >> j4) & 15u) << 7u);
    float pk[SP_NV][2][4] = {}, pq[SP_NV][2][4] = {}, u[SP_NV][2][4] = {};
#pragma unroll
    for (u32 f = 0u; f < 8u; f++) {
        u32 k0[4], k1[4], q0[4], q1[4], a = a0 ^ (f << 5u);
        twy_ldm4(k0, a); twy_ldm4(k1, a + 4096u); twy_ldm4(q0, a + 8192u); twy_ldm4(q1, a + 12288u);
#pragma unroll
        for (u32 p = 0u; p < SP_NV; p++) {
            u32 hi[2], lo[2]; sp_to_b(s[p][f], hi, lo);
            twy_mma(pk[p][0], k0, hi); twy_mma(pk[p][1], k1, hi); twy_mma(pq[p][0], q0, hi); twy_mma(pq[p][1], q1, hi);
            twy_mma(pk[p][0], k0, lo); twy_mma(pk[p][1], k1, lo); twy_mma(pq[p][0], q0, lo); twy_mma(pq[p][1], q1, lo);
        }
    }
    u32 rh[SP_NV][2][2], rl[SP_NV][2][2], uh[SP_NV][2][2], ul[SP_NV][2][2], a[4], c8 = warp * SP_NV;
#pragma unroll
    for (u32 p = 0u; p < SP_NV; p++) {
        u32 vb = io.vt + ((c8 + p) << 3u) + (t << 1u);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            u32 r = g + (i << 3u), m = i >> 1u, x = (i & 1u) << 1u; float e = b.eg[r]; float2 vv = make_float2(0.0f, 0.0f);
            if constexpr (SP_V16) { u32 w = b.v[r][(sp_vseg(r, c8 + p) << 2u) | t]; vv = make_float2(prim::from_bf16(u16(w)), prim::from_bf16(u16(w >> 16u))); }
            else if (r < cnt && p < np) vv = twy_load_pair(io.v, io.at(r_base + r, vb) >> 1u, sp_fmt(2u));
            pq[p][m][x] *= e; pq[p][m][x + 1u] *= e;
            pk[p][m][x] = vv.x - e * pk[p][m][x]; pk[p][m][x + 1u] = vv.y - e * pk[p][m][x + 1u];
        }
        sp_to_b(pk[p][0], rh[p][0], rl[p][0]); sp_to_b(pk[p][1], rh[p][1], rl[p][1]);
    }
#define SP_EACH _Pragma("unroll") for (u32 p = 0u; p < SP_NV; p++)
    sp_ldm4t(a, t00); SP_EACH { twy_mma(u[p][0], a, rh[p][0]); twy_mma(u[p][0], a, rl[p][0]); }
    sp_ldm4t(a, t10); SP_EACH { twy_mma(u[p][1], a, rh[p][0]); twy_mma(u[p][1], a, rl[p][0]); }
    sp_ldm4t(a, t00 + 1408u); SP_EACH twy_mma(u[p][0], a, rh[p][0]);
    sp_ldm4t(a, t11); SP_EACH { twy_mma(u[p][1], a, rh[p][1]); twy_mma(u[p][1], a, rl[p][1]); }
    sp_ldm4t(a, t10 + 1408u); SP_EACH twy_mma(u[p][1], a, rh[p][0]);
    sp_ldm4t(a, t11 + 1408u); SP_EACH twy_mma(u[p][1], a, rh[p][1]);
    SP_EACH { sp_to_b(u[p][0], uh[p][0], ul[p][0]); sp_to_b(u[p][1], uh[p][1], ul[p][1]); }
    twy_ldm4(a, t00 + 2816u); SP_EACH { twy_mma(pq[p][0], a, uh[p][0]); twy_mma(pq[p][0], a, ul[p][0]); }
    twy_ldm4(a, t10 + 2816u); SP_EACH { twy_mma(pq[p][1], a, uh[p][0]); twy_mma(pq[p][1], a, ul[p][0]); }
    twy_ldm4(a, t11 + 2816u); SP_EACH { twy_mma(pq[p][1], a, uh[p][1]); twy_mma(pq[p][1], a, ul[p][1]); }
    SP_EACH {
        u64 at0 = io.at(r_base + g, io.vt + ((c8 + p) << 3u) + (t << 1u)), rows8 = u64(io.heads * 8u) * u64(io.width);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            u32 r = g + (i << 3u), m = i >> 1u, x = (i & 1u) << 1u; float c = b.cd[r], o0 = pq[p][m][x] * io.scale, o1 = pq[p][m][x + 1u] * io.scale;
            u64 at = at0 + u64(i) * rows8; bool on = r < cnt && p < np;
            if constexpr (SP_OUT16) sp_put(reinterpret_cast<u64>(io.out) + (at << 1u), twy_pack_bf16(o0, o1), on); else if (on) twy_store_pair(io.out, at, o0, o1, sp_fmt(5u), true);
            u[p][m][x] *= c; u[p][m][x + 1u] *= c;
        }
    }
    SP_EACH { sp_to_b(u[p][0], uh[p][0], ul[p][0]); sp_to_b(u[p][1], uh[p][1], ul[p][1]); }
    float dec = b.eg[cnt - 1u];
#pragma unroll
    for (u32 f0 = 0u; f0 < 8u; f0 += 4u) {
        u32 k0[4][4], k1[4][4];
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) { u32 y = at0 ^ ((f0 + i) << 5u); SP_EACH { float* x = s[p][f0 + i]; x[0] *= dec; x[1] *= dec; x[2] *= dec; x[3] *= dec; } sp_ldm4t(k0[i], y); sp_ldm4t(k1[i], y + 4096u); }
        SP_EACH {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) twy_mma(s[p][f0 + i], k0[i], uh[p][0]);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) twy_mma(s[p][f0 + i], k0[i], ul[p][0]);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) twy_mma(s[p][f0 + i], k1[i], uh[p][1]);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) twy_mma(s[p][f0 + i], k1[i], ul[p][1]);
        }
    }
}
// Loads this warp's state columns, zeros when `st` is null.
TESSERA_FN void sp_init_s(float s[SP_NV][8][4], const float* st, u32 np, u32 width, u32 g) {
    SP_EACH {
#pragma unroll
        for (u32 f = 0u; f < 8u; f++) {
            float2 x = make_float2(0.0f, 0.0f), y = x; u64 d = u64((f << 4u) + g) * u64(width) + u64(p << 3u);
            if (st && p < np) { x = *reinterpret_cast<const float2*>(st + d); y = *reinterpret_cast<const float2*>(st + d + u64(width) * 8ull); }
            s[p][f][0] = x.x; s[p][f][1] = x.y; s[p][f][2] = y.x; s[p][f][3] = y.y;
        }
    }
}
// Exact single-row recurrence for ragged, repeated or out-of-range chunks.
TESSERA_FN void sp_seq_row(SpSeq& sq, const SpIo& io, float s[SP_NV][8][4], u32 np, u32 row, u32 tid, u32 warp, u32 g, u32 t) {
    u64 rh = u64(row) * u64(io.heads) + u64(io.h), kq = (u64(row) * u64(io.kv_heads) + u64(io.kh)) * u64(TWY_DK) + u64(tid);
    if (tid < TWY_DK) { sq.q[tid] = twy_load_io(io.q, kq, sp_fmt(0u)); sq.k[tid] = twy_load_io(io.k, kq, sp_fmt(1u)); }
    sp_apply_bar();
    if (np != 0u) {
        float fade = expf(twy_load_io(io.decay, rh, sp_fmt(3u))), bv = twy_load_io(io.rate, rh, sp_fmt(4u));
        SP_EACH {
            float p0 = 0.0f, p1 = 0.0f, o0 = 0.0f, o1 = 0.0f; u32 vb = io.vt + ((warp * SP_NV + p) << 3u) + (t << 1u); bool in = p < np;
            float2 vv = in ? twy_load_pair(io.v, io.at(row, vb) >> 1u, sp_fmt(2u)) : make_float2(0.0f, 0.0f);
#pragma unroll
            for (u32 f = 0u; f < 8u; f++) {
                float* x = s[p][f]; u32 d = (f << 4u) + g; float k0 = sq.k[d], k1 = sq.k[d + 8u]; x[0] *= fade; x[1] *= fade; x[2] *= fade; x[3] *= fade;
                p0 = fmaf(x[0], k0, fmaf(x[2], k1, p0)); p1 = fmaf(x[1], k0, fmaf(x[3], k1, p1));
            }
            float d0 = bv * (vv.x - twy_reduce_g(p0)), d1 = bv * (vv.y - twy_reduce_g(p1));
#pragma unroll
            for (u32 f = 0u; f < 8u; f++) {
                float* x = s[p][f]; u32 d = (f << 4u) + g; float k0 = sq.k[d], k1 = sq.k[d + 8u], q0 = sq.q[d], q1 = sq.q[d + 8u];
                x[0] = fmaf(k0, d0, x[0]); x[1] = fmaf(k0, d1, x[1]); x[2] = fmaf(k1, d0, x[2]); x[3] = fmaf(k1, d1, x[3]);
                o0 = fmaf(x[0], q0, fmaf(x[2], q1, o0)); o1 = fmaf(x[1], q0, fmaf(x[3], q1, o1));
            }
            o0 = twy_reduce_g(o0); o1 = twy_reduce_g(o1);
            if (g == 0u && in) twy_store_pair(io.out, io.at(row, vb), o0 * io.scale, o1 * io.scale, sp_fmt(5u), true);
        }
    }
    sp_apply_bar();
}
TESSERA_FN void sp_run(SpSmem& sm, const void* q, const void* k, const void* v, const void* decay, const void* rate, const u32* slots, const u32* positions, const float* state, void* out, float* keep, float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    u32 tiles = (width + SP_COLS - 1u) / SP_COLS, sh = blockIdx.x / tiles, s = sh / heads, h = sh % heads, tid = threadIdx.x;
    if (s >= seqs || rows == 0u) return;
    bool hit = false;
    if ((reinterpret_cast<u64>(slots) & 15ull) == 0ull) { u32 vn = rows & ~3u; for (u32 i = tid << 2u; i < vn; i += SP_THREADS << 2u) { uint4 sv = *reinterpret_cast<const uint4*>(slots + i); if (sv.x == s || sv.y == s || sv.z == s || sv.w == s) { hit = true; break; } } if (!hit && vn + tid < rows && slots[vn + tid] == s) hit = true; }
    else { for (u32 i = tid; i < rows; i += SP_THREADS) if (slots[i] == s) { hit = true; break; } }
    if (!__syncthreads_or(hit ? 1 : 0)) return;
    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u, nch = (rows + TWY_CHUNK - 1u) / TWY_CHUNK, pt = tid - SP_APPLY; bool prep = tid >= SP_APPLY;
    // Wide copies need aligned tensors, others take exact rows.
    u64 odd = (SP_QK16 ? (reinterpret_cast<u64>(q) | reinterpret_cast<u64>(k)) & 15ull : 0ull) | (SP_V16 ? reinterpret_cast<u64>(v) & 15ull : 0ull) | (SP_OUT16 ? reinterpret_cast<u64>(out) & 3ull : 0ull);
    SpIo io{q, k, v, decay, rate, out, scale, heads, kv_heads, width, h, h / (heads / kv_heads), (blockIdx.x % tiles) * SP_COLS, odd == 0ull};
    u32 vb = io.vt + ((warp * SP_NV) << 3u), np = (prep || vb >= width) ? 0u : (((width - vb) >> 3u) < SP_NV ? (width - vb) >> 3u : SP_NV);
    u64 st_at = u64(sh) * u64(TWY_DK) * u64(width) + u64(vb + (t << 1u));
    if (pt < 24u) for (u32 m = 0u; m < 3u; m++) *reinterpret_cast<uint4*>(&sm.buf[pt >> 3u].tri[m][(SP_TRI + (pt & 7u)) * 4u]) = make_uint4(0u, 0u, 0u, 0u);
    float s_reg[SP_NV][8][4]; sp_init_s(s_reg, nullptr, 0u, width, g);
    u32 loaded = 0u, prev_pos = 0u, prev_row = 0u, b = 0u;
    auto count = [&](u32 r) { return (rows - r < TWY_CHUNK) ? rows - r : TWY_CHUNK; };
    for (u32 win = 0u; win < nch; win += SP_WIN) {
        if (win != 0u) __syncthreads();  // Apply warps may still read the old headers.
        if (prep) sp_scan(sm, slots, positions, s, rows, nch, win, io.aligned, pt);
        __syncthreads();
        // Each phase fetches chunk `n2`, builds `n1` and applies `cur`.
        u32 cur = SP_WIN, n1 = SP_WIN, n2 = sp_next(sm.live, 0u); uint4 now = make_uint4(0u, 0u, 0u, 0u);
        while ((cur & n1 & n2 & SP_WIN) == 0u) {
            uint4 h1 = sm.head[n1 & (SP_WIN - 1u)], h2 = sm.head[n2 & (SP_WIN - 1u)]; u32 r_base = (win + cur) * TWY_CHUNK;
            if (prep) {
                u32 b1 = (b == 2u) ? 0u : b + 1u, b2 = (b1 == 2u) ? 0u : b1 + 1u, r1 = (win + n1) * TWY_CHUNK, r2 = (win + n2) * TWY_CHUNK;
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                if (n2 < SP_WIN && (h2.z & SP_FAST) != 0u) sp_fetch(sm.buf[b2], io, r2, count(r2), pt);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                if (n1 < SP_WIN) { bool bad = __any_sync(0xFFFFFFFFu, (h1.z & SP_FAST) == 0u || sp_ops(sm, sm.buf[b1], io, r1, count(r1), pt)); if (lane == 0u) sm.bad[b1][pt >> 5u] = bad; }
            } else if (cur < SP_WIN) {
                uint4 e = *reinterpret_cast<const uint4*>(&sm.bad[b][0]); u32 cnt = count(r_base);
                bool fast = (loaded == 0u || now.x != prev_pos) && (e.x | e.y | e.z | e.w) == 0u;
                if (fast && np != 0u) {
                    if (loaded == 0u && now.x != 0u) sp_init_s(s_reg, state + st_at, np, width, g); else if (now.x == 0u) sp_init_s(s_reg, nullptr, 0u, width, g);
                    sp_apply(sm.buf[b], io, s_reg, np, r_base, cnt, warp, lane, g, t);
                }
                if (fast) {
                    loaded = 1u; prev_pos = now.y; prev_row = r_base + cnt - 1u;
                } else {
                    SpSeq& sq = *reinterpret_cast<SpSeq*>(&sm.buf[b].k[0][0]);
                    if (tid < TWY_CHUNK) { sq.slot[tid] = (tid < cnt) ? slots[r_base + tid] : 0xFFFFFFFFu; sq.pos[tid] = (tid < cnt) ? positions[r_base + tid] : 0u; }
                    sp_apply_bar();
#pragma unroll 1
                    for (u32 i = 0u; i < cnt; i++) {
                        if (sq.slot[i] != s) continue;
                        u32 po = sq.pos[i], row = r_base + i;
                        if (loaded != 0u && po == prev_pos) {
                            sp_apply_bar();
                            if (tid < SP_COLS && io.vt + tid < width) twy_copy_io(out, io.at(row, io.vt + tid), io.at(prev_row, io.vt + tid), true, sp_fmt(5u));
                            continue;
                        }
                        if (loaded == 0u && po != 0u) sp_init_s(s_reg, state + st_at, np, width, g); else if (po == 0u) sp_init_s(s_reg, nullptr, 0u, width, g);
                        sp_seq_row(sq, io, s_reg, np, row, tid, warp, g, t);
                        loaded = 1u; prev_pos = po; prev_row = row;
                    }
                }
            }
            __syncthreads();
            cur = n1; n1 = n2; n2 = (n2 < SP_WIN) ? h2.w : SP_WIN; now = h1; b = (b == 2u) ? 0u : b + 1u;
        }
    }
    if (store == 0u || loaded == 0u) return;
    SP_EACH {
        if (p >= np) break;
#pragma unroll
        for (u32 f = 0u; f < 8u; f++) {
            u64 d = st_at + u64((f << 4u) + g) * u64(width) + u64(p << 3u); const float* x = s_reg[p][f];
            *reinterpret_cast<float2*>(keep + d) = make_float2(x[0], x[1]); *reinterpret_cast<float2*>(keep + d + u64(width) * 8ull) = make_float2(x[2], x[3]);
        }
    }
}
#undef SP_EACH

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

}  // namespace

extern "C" __global__ __launch_bounds__(SP_THREADS, SP_GROUPS) void cuda_delta_tree_wy_128_stream(
    const void* q, const void* k, const void* v, const void* decay, const void* rate,
    const u32* slots, const u32* positions, const float* state, void* out, float* keep, float scale,
    u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    TESSERA_PDL(); extern __shared__ char sp_raw[];
    sp_run(*reinterpret_cast<SpSmem*>(sp_raw), q, k, v, decay, rate, slots, positions, state, out, keep, scale, seqs, heads, kv_heads, width, rows, store);
#endif
}

#endif  // defined(TESSERA_CUDA)
