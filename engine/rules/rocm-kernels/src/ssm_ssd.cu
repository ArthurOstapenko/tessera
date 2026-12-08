// RDNA 3/3.5/4 BF16 WMMA chunkwise Mamba-2 SSD prefill kernel.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

constexpr u32 SSD_THREADS = 256u;

#if RSM_SSD_WAVES > 0
#define RSM_SSD_BOUNDS \
    __launch_bounds__(SSD_THREADS) __attribute__((amdgpu_waves_per_eu(RSM_SSD_WAVES, 16)))
#else
#define RSM_SSD_BOUNDS __launch_bounds__(SSD_THREADS)
#endif

namespace {

struct SsdTrack {
    u32 cursor;
    u32 next_cursor;
    u32 prev_pos;
    u32 last_row;
    u32 loaded;
    u32 count;
    u32 init_mode;
    u32 dup_row;
};

// 32-row, 64-V-col, 8-warp BF16 WMMA SSD shared memory.
struct alignas(16) SsdSmem {
    u32 rows[32];
    SsdTrack tr;
    u32 vote[8];
    float g[32];
    float dt[32];
    float exp_g[32];
    float exp_last[32];
    u16 b_tile[32][128];
    u16 cb[32][32];
    u16 u_t[64][32];
    union {
        struct {
            u16 c_tile[32][128];
            u16 s0_t[64][64];
        } a;
        struct {
            u16 b_dec[128][32];
        } b;
        struct {
            float c[128];
            float b[128];
            float x[64];
            float out[4][64];
        } seq;
    } w;
};

static_assert(sizeof(SsdSmem) == 31424u, "SsdSmem size");

// Prevents AMDGPU LICM from hoisting thread-id derivations across phases.
TESSERA_FN u32 ssd_fresh(u32 v) {
    asm volatile("" : "+v"(v));
    return v;
}

// Branchless RNE f32 pair to packed bf16 for finite values.
TESSERA_FN u32 ssd_pk_bf16(float lo, float hi) {
    u32 a = __float_as_uint(lo);
    u32 b = __float_as_uint(hi);
    a += 0x7fffu + ((a >> 16u) & 1u);
    b += 0x7fffu + ((b >> 16u) & 1u);
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
}

TESSERA_FN float ssd_xor1(float v) {
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_bit_cast(
        float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true));
#else
    return prim::wave_xor_f32(v, 1u);
#endif
}

TESSERA_FN float ssd_xor16(float v) {
#if defined(__GFX11__) || defined(__GFX12__)
    int x = __builtin_bit_cast(int, v);
    return __builtin_bit_cast(
        float, __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
#else
    return prim::wave_xor_f32(v, 16u);
#endif
}

TESSERA_FN bool ssd_any(bool cond, u32 tid, u32 vote[8]) {
    u32 mask = (__builtin_amdgcn_ballot_w32(cond) != 0u) ? 1u : 0u;
    if ((tid & 31u) == 0u) vote[tid >> 5u] = mask;
    prim::lds_barrier();
    u32 acc = (vote[0] | vote[1] | vote[2] | vote[3]) | (vote[4] | vote[5] | vote[6] | vote[7]);
    prim::lds_barrier();
    return acc != 0u;
}

template <u32 K>
TESSERA_FN u32 ssd_swiz(u32 r) {
    if constexpr (K >= 64u) return (r & 7u) << 3u;
    else return ((r >> 1u) & 3u) << 3u;
}

#if defined(__GFX11__) || defined(__GFX12__)

using ssd_f32 = prim::wmma_f32;
using ssd_bf16 = prim::wmma_bf16;

template <u32 K>
TESSERA_FN ssd_bf16 ssd_ld_frag(const u16 row_p[K], u32 sw, u32 kk, u32 lane) {
#if defined(__GFX12__)
    uint4 v = *reinterpret_cast<const uint4*>(&row_p[(kk + prim::wmma_koff(lane)) ^ sw]);
    return __builtin_bit_cast(ssd_bf16, v);
#else
    (void)lane;
    uint4 lo = *reinterpret_cast<const uint4*>(&row_p[kk ^ sw]);
    uint4 hi = *reinterpret_cast<const uint4*>(&row_p[(kk + 8u) ^ sw]);
    u32 v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(ssd_bf16, v);
#endif
}

// Loads or zeroes the block F32 state tiles.
TESSERA_FN void ssd_load_state(
    ssd_f32 s_reg[2][2], const float* state, u64 st_base, u32 head_dim, u32 v_base,
    bool zero, u32 raw_tid) {
    u32 t = ssd_fresh(raw_tid);
    u32 w = t >> 5u, l = t & 31u;
    u32 wm = w >> 1u, wn = w & 1u, half = l >> 4u, l16 = l & 15u;
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        u32 d0 = (wm << 5u) + (mi << 4u);
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            u32 p = (wn << 5u) + (ni << 4u) + l16;
            bool ok = !zero && (v_base + p < head_dim);
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                u32 d = d0 + prim::wmma_row(half, e);
                s_reg[mi][ni][e] = ok ? state[st_base + u64(d) * u64(head_dim) + u64(p)] : 0.0f;
            }
        }
    }
}

// Stores the block F32 state tiles to kept storage.
TESSERA_FN void ssd_store_state(
    const ssd_f32 s_reg[2][2], float* keep, u64 st_base, u32 head_dim, u32 v_base, u32 raw_tid) {
    u32 t = ssd_fresh(raw_tid);
    u32 w = t >> 5u, l = t & 31u;
    u32 wm = w >> 1u, wn = w & 1u, half = l >> 4u, l16 = l & 15u;
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        u32 d0 = (wm << 5u) + (mi << 4u);
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            u32 p = (wn << 5u) + (ni << 4u) + l16;
            if (v_base + p < head_dim) {
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 d = d0 + prim::wmma_row(half, e);
                    keep[st_base + u64(d) * u64(head_dim) + u64(p)] = s_reg[mi][ni][e];
                }
            }
        }
    }
}

// Packs one 64-row N-half of S0 transposed into LDS.
TESSERA_FN void ssd_pack_s0_half(
    u16 dst[64][64], const ssd_f32 s_reg[2][2], u32 dh, u32 raw_tid) {
    u32 t = ssd_fresh(raw_tid);
    u32 w = t >> 5u, l = t & 31u;
    u32 wm = w >> 1u, wn = w & 1u, half = l >> 4u, l16 = l & 15u;
    if ((wm >> 1u) != dh) return;
    u32 w_lo = (wm & 1u) << 5u;
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 p = (wn << 5u) + (ni << 4u) + l16;
        u32 sw = ssd_swiz<64u>(p);
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 d_base = w_lo + (mi << 4u);
#if defined(__GFX12__)
#pragma unroll
            for (u32 e = 0u; e < 8u; e += 2u) {
                u32 dc = d_base + half * 8u + e;
                *reinterpret_cast<u32*>(&dst[p][dc ^ sw]) =
                    ssd_pk_bf16(s_reg[mi][ni][e], s_reg[mi][ni][e + 1u]);
            }
#else
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                float v0 = s_reg[mi][ni][e];
                float v1 = ssd_xor16(v0);
                if (half == 0u) {
                    u32 dc = d_base + (e << 1u);
                    *reinterpret_cast<u32*>(&dst[p][dc ^ sw]) = ssd_pk_bf16(v0, v1);
                }
            }
#endif
        }
    }
}

// Exact F32 sequential fallback for short tails or non-finite/positive decays.
TESSERA_FN void ssd_seq_chunk(
    SsdSmem& sm, ssd_f32 s_reg[2][2], const float* x, const float* b, const float* c,
    const float* decay, const float* dt, float* out, u32 heads, u32 groups, u32 head_dim,
    u32 h, u32 grp, u32 v_base, u32 cnt, u32 raw_tid) {
    u32 t = ssd_fresh(raw_tid);
    u32 w = t >> 5u, l = t & 31u;
    u32 wm = w >> 1u, wn = w & 1u, half = l >> 4u, l16 = l & 15u;
#pragma unroll 1
    for (u32 step = 0u; step < cnt; step++) {
        u32 row = sm.rows[step];
        u64 rh = u64(row) * u64(heads) + u64(h);
        float fade = expf(decay[rh]);
        float step_dt = dt[rh];
        if (t < 128u) {
            u64 bc = (u64(row) * u64(groups) + u64(grp)) * 128ull + u64(t);
            sm.w.seq.b[t] = b[bc];
            sm.w.seq.c[t] = c[bc];
        }
        if (t < 64u) {
            sm.w.seq.x[t] = (v_base + t < head_dim)
                ? x[rh * u64(head_dim) + u64(v_base + t)] * step_dt
                : 0.0f;
        }
        prim::lds_barrier();

#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++) {
            u32 p = (wn << 5u) + (ni << 4u) + l16;
            float dx = sm.w.seq.x[p];
            float o = 0.0f;
#pragma unroll
            for (u32 mi = 0u; mi < 2u; mi++) {
                u32 d0 = (wm << 5u) + (mi << 4u);
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 d = d0 + prim::wmma_row(half, e);
                    float nv = fmaf(sm.w.seq.b[d], dx, s_reg[mi][ni][e] * fade);
                    s_reg[mi][ni][e] = nv;
                    o = fmaf(nv, sm.w.seq.c[d], o);
                }
            }
            o += ssd_xor16(o);
            if (half == 0u) sm.w.seq.out[wm][p] = o;
        }
        prim::lds_barrier();

        if (t < 64u && v_base + t < head_dim) {
            float ov = (sm.w.seq.out[0][t] + sm.w.seq.out[1][t]) +
                       (sm.w.seq.out[2][t] + sm.w.seq.out[3][t]);
            out[rh * u64(head_dim) + u64(v_base + t)] = ov;
        }
        prim::lds_barrier();
    }
}

// Wave-0 fast path with exact fallback for ragged chunks.
TESSERA_FN void ssd_next_chunk(
    SsdSmem& sm, const u32* slots, const u32* positions, u32 s, u32 rows, u32 raw_tid) {
    u32 t = ssd_fresh(raw_tid);
    if (t < 32u) {
        u32 cur = sm.tr.cursor;
        bool ok = false;
        if (cur + 32u <= rows) {
            u32 r = cur + t;
            u32 po = positions[r];
            u32 pprev = (t == 0u) ? sm.tr.prev_pos : positions[r - 1u];
            bool reset_mid = (po == 0u) && (sm.tr.loaded != 0u || t > 0u);
            ok = (slots[r] == s) && (po != pprev) && !reset_mid;
        }
        if (__builtin_amdgcn_ballot_w32(ok) == 0xFFFFFFFFu) {
            sm.rows[t] = cur + t;
            if (t == 0u) {
                sm.tr.count = 32u;
                sm.tr.dup_row = 0xFFFFFFFFu;
                sm.tr.init_mode = (sm.tr.loaded == 0u) ? ((positions[cur] == 0u) ? 2u : 1u) : 0u;
                sm.tr.loaded = 1u;
                sm.tr.prev_pos = positions[cur + 31u];
                sm.tr.last_row = cur + 31u;
                sm.tr.next_cursor = cur + 32u;
            }
        } else if (t == 0u) {
            u32 n = 0u, init_m = 0u, dup = 0xFFFFFFFFu;
            u32 loaded = sm.tr.loaded, pprev = sm.tr.prev_pos;
            while (cur < rows && n < 32u) {
                if (slots[cur] != s) {
                    cur++;
                    continue;
                }
                u32 po = positions[cur];
                if (loaded == 0u) {
                    loaded = 1u;
                    init_m = (po == 0u) ? 2u : 1u;
                } else if (po == 0u && pprev != 0u) {
                    if (n > 0u) break;
                    init_m = 2u;
                }
                if (po == pprev) {
                    if (n > 0u) break;
                    dup = cur;
                    cur++;
                    break;
                }
                sm.rows[n++] = cur;
                pprev = po;
                cur++;
            }
            sm.tr.count = n;
            sm.tr.next_cursor = cur;
            sm.tr.init_mode = init_m;
            sm.tr.dup_row = dup;
            if (n > 0u) {
                sm.tr.loaded = 1u;
                sm.tr.prev_pos = positions[sm.rows[n - 1u]];
                sm.tr.last_row = sm.rows[n - 1u];
            }
        }
    }
    prim::lds_barrier();
}

TESSERA_FN void ssd_run_body(
    const float* __restrict__ x, const float* __restrict__ b, const float* __restrict__ c,
    const float* __restrict__ decay, const float* __restrict__ dt,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* __restrict__ state, float* __restrict__ out, float* __restrict__ keep,
    u32 seqs, u32 heads, u32 groups, u32 head_dim, u32 rows, u32 store) {
    u32 v_tiles = (head_dim + 63u) >> 6u;
    u32 sh = blockIdx.x / v_tiles;
    u32 s = sh / heads;
    u32 h = sh % heads;
    u32 v_base = (blockIdx.x % v_tiles) << 6u;
    if (s >= seqs || rows == 0u) return;

    u32 grp = h / (heads / groups);
    u32 tid = threadIdx.x;
    u64 st_base = (u64(s * heads + h) * 128ull) * u64(head_dim) + u64(v_base);

    alignas(16) __shared__ SsdSmem sm;
    bool hit = false;
    for (u32 r = tid; r < rows; r += SSD_THREADS) {
        if (slots[r] == s) {
            hit = true;
            break;
        }
    }
    if (!ssd_any(hit, tid, sm.vote)) return;

    if (tid == 0u) {
        sm.tr = {0u, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u, 0u, 0xFFFFFFFFu};
    }
    prim::lds_barrier();

    ssd_f32 s_reg[2][2];
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        s_reg[mi][0] = (ssd_f32){0, 0, 0, 0, 0, 0, 0, 0};
        s_reg[mi][1] = (ssd_f32){0, 0, 0, 0, 0, 0, 0, 0};
    }

    while (sm.tr.cursor < rows) {
        ssd_next_chunk(sm, slots, positions, s, rows, tid);
        u32 cnt = sm.tr.count;
        u32 init_m = sm.tr.init_mode;
        u32 dup_r = sm.tr.dup_row;
        u32 next_cur = sm.tr.next_cursor;
        if (tid == 0u) sm.tr.cursor = next_cur;

        if (dup_r != 0xFFFFFFFFu) {
            u32 dtid = ssd_fresh(tid);
            if (dtid < 64u && v_base + dtid < head_dim) {
                u64 dst = (u64(dup_r) * u64(heads) + u64(h)) * u64(head_dim) + u64(v_base + dtid);
                u32 pr = sm.tr.last_row;
                out[dst] = (pr != 0xFFFFFFFFu)
                    ? out[(u64(pr) * u64(heads) + u64(h)) * u64(head_dim) + u64(v_base + dtid)]
                    : 0.0f;
            }
            prim::lds_barrier();
            continue;
        }
        if (cnt == 0u) break;

        if (init_m != 0u) {
            ssd_load_state(s_reg, state, st_base, head_dim, v_base, init_m == 2u, tid);
        }

        bool use_seq = (cnt <= 3u);
        if (!use_seq) {
            u32 t1 = ssd_fresh(tid);
            u32 w1 = t1 >> 5u, l1 = t1 & 31u;
            bool bad = false;
            if (w1 == 0u) {
                float gv = 0.0f, dtv = 0.0f;
                if (l1 < cnt) {
                    u64 rh = u64(sm.rows[l1]) * u64(heads) + u64(h);
                    float raw_g = decay[rh];
                    dtv = dt[rh];
                    if (!(raw_g <= 0.0f && raw_g > -1e30f) || !(fabsf(dtv) <= 1e10f)) bad = true;
                    gv = fmaxf(fminf(raw_g, 0.0f), -88.0f);
                }
                sm.dt[l1] = dtv;
                float sc = gv;
#pragma unroll
                for (u32 off = 1u; off < 32u; off <<= 1u) {
                    int src = (l1 >= off) ? int(l1 - off) : int(l1);
                    float up = __builtin_bit_cast(
                        float, __builtin_amdgcn_ds_bpermute(src << 2, __builtin_bit_cast(int, sc)));
                    if (l1 >= off) sc += up;
                }
                float glast = __builtin_bit_cast(
                    float, __builtin_amdgcn_ds_bpermute(31 << 2, __builtin_bit_cast(int, sc)));
                sm.g[l1] = (l1 < cnt) ? sc : 0.0f;
                sm.exp_g[l1] = (l1 < cnt) ? expf(sc) : 0.0f;
                sm.exp_last[l1] = (l1 < cnt) ? expf(glast - sc) : 0.0f;
            }
#pragma unroll 1
            for (u32 it = 0u; it < 4u; it++) {
                u32 lin = t1 + (it << 8u);
                u32 r = lin >> 5u, d4 = (lin & 31u) << 2u;
                u32 sw = ssd_swiz<128u>(r);
                uint2 bp = {0u, 0u}, cp = {0u, 0u};
                if (r < cnt) {
                    u64 off = (u64(sm.rows[r]) * u64(groups) + u64(grp)) * 128ull + u64(d4);
                    float4 bv = *reinterpret_cast<const float4*>(b + off);
                    float4 cv = *reinterpret_cast<const float4*>(c + off);
                    float mb = fmaxf(fmaxf(fabsf(bv.x), fabsf(bv.y)), fmaxf(fabsf(bv.z), fabsf(bv.w)));
                    float mc = fmaxf(fmaxf(fabsf(cv.x), fabsf(cv.y)), fmaxf(fabsf(cv.z), fabsf(cv.w)));
                    if (!(mb <= 1e10f && mc <= 1e10f)) bad = true;
                    bp = make_uint2(ssd_pk_bf16(bv.x, bv.y), ssd_pk_bf16(bv.z, bv.w));
                    cp = make_uint2(ssd_pk_bf16(cv.x, cv.y), ssd_pk_bf16(cv.z, cv.w));
                }
                *reinterpret_cast<uint2*>(&sm.b_tile[r][d4 ^ sw]) = bp;
                *reinterpret_cast<uint2*>(&sm.w.a.c_tile[r][d4 ^ sw]) = cp;
            }
            if (l1 == 0u) sm.vote[w1] = (__builtin_amdgcn_ballot_w32(bad) != 0u) ? 1u : 0u;
            ssd_pack_s0_half(sm.w.a.s0_t, s_reg, 0u, tid);
            prim::lds_barrier();
            u32 any_bad = (sm.vote[0] | sm.vote[1] | sm.vote[2] | sm.vote[3]) |
                          (sm.vote[4] | sm.vote[5] | sm.vote[6] | sm.vote[7]);
            use_seq = (any_bad != 0u);
        }

        if (use_seq) {
            prim::lds_barrier();
            ssd_seq_chunk(sm, s_reg, x, b, c, decay, dt, out, heads, groups, head_dim, h, grp,
                          v_base, cnt, tid);
            if (store == 0u && next_cur >= rows) break;
            continue;
        }

        // Phase 1: CB and overlapped U load.
        ssd_f32 y_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        {
            u32 t1 = ssd_fresh(tid);
            u32 w1 = t1 >> 5u, l1 = t1 & 31u;
            if (w1 < 4u && w1 != 1u) {
                u32 half = l1 >> 4u, l16 = l1 & 15u;
                u32 rm = (w1 >> 1u) << 4u, rn = (w1 & 1u) << 4u;
                u32 ar = rm + l16, br = rn + l16;
                u32 swa = ssd_swiz<128u>(ar), swb = ssd_swiz<128u>(br);
                ssd_f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma nounroll
                for (u32 kk = 0u; kk < 128u; kk += 16u) {
                    ssd_bf16 af = ssd_ld_frag<128u>(sm.w.a.c_tile[ar], swa, kk, l1);
                    ssd_bf16 bf = ssd_ld_frag<128u>(sm.b_tile[br], swb, kk, l1);
                    acc = prim::mma_bf16(acc, af, bf);
                    asm volatile("" ::: "memory");
                }
                u32 col = rn + l16;
                bool even = (l16 & 1u) == 0u;
                float gc = sm.g[col];
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 rr = rm + prim::wmma_row(half, e);
                    float v0 = (rr < cnt && col <= rr) ? (acc[e] * expf(sm.g[rr] - gc)) : 0.0f;
                    float v1 = ssd_xor1(v0);
                    if (even) {
                        *reinterpret_cast<u32*>(&sm.cb[rr][col ^ ssd_swiz<32u>(rr)]) =
                            ssd_pk_bf16(v0, v1);
                    }
                }
            } else if (w1 >= 4u) {
                u32 lt = t1 - 128u;
#pragma unroll 1
                for (u32 it = 0u; it < 2u; it++) {
                    u32 lin = lt + (it << 7u);
                    u32 rp = lin >> 4u, p4 = (lin & 15u) << 2u;
                    u32 r0 = rp << 1u, r1 = r0 + 1u;
                    float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (v_base + p4 < head_dim) {
                        if (r0 < cnt) {
                            u64 o0 = (u64(sm.rows[r0]) * u64(heads) + u64(h)) * u64(head_dim) +
                                     u64(v_base + p4);
                            float d0 = sm.dt[r0];
                            float4 raw0 = *reinterpret_cast<const float4*>(x + o0);
                            x0 = make_float4(raw0.x * d0, raw0.y * d0, raw0.z * d0, raw0.w * d0);
                        }
                        if (r1 < cnt) {
                            u64 o1 = (u64(sm.rows[r1]) * u64(heads) + u64(h)) * u64(head_dim) +
                                     u64(v_base + p4);
                            float d1 = sm.dt[r1];
                            float4 raw1 = *reinterpret_cast<const float4*>(x + o1);
                            x1 = make_float4(raw1.x * d1, raw1.y * d1, raw1.z * d1, raw1.w * d1);
                        }
                    }
                    *reinterpret_cast<u32*>(&sm.u_t[p4][r0 ^ ssd_swiz<32u>(p4)]) =
                        ssd_pk_bf16(x0.x, x1.x);
                    *reinterpret_cast<u32*>(&sm.u_t[p4 + 1u][r0 ^ ssd_swiz<32u>(p4 + 1u)]) =
                        ssd_pk_bf16(x0.y, x1.y);
                    *reinterpret_cast<u32*>(&sm.u_t[p4 + 2u][r0 ^ ssd_swiz<32u>(p4 + 2u)]) =
                        ssd_pk_bf16(x0.z, x1.z);
                    *reinterpret_cast<u32*>(&sm.u_t[p4 + 3u][r0 ^ ssd_swiz<32u>(p4 + 3u)]) =
                        ssd_pk_bf16(x0.w, x1.w);
                }
            }
        }

        // Phase 2a (half 0): Y_inter += C[:, 0:64] @ S0[0:64, :].
        {
            u32 t2 = ssd_fresh(tid);
            u32 w2 = t2 >> 5u, l2 = t2 & 31u, l16 = l2 & 15u;
            u32 yar = ((w2 >> 2u) << 4u) + l16, ybr = ((w2 & 3u) << 4u) + l16;
            u32 yswa = ssd_swiz<128u>(yar), yswb = ssd_swiz<64u>(ybr);
#pragma nounroll
            for (u32 kk = 0u; kk < 64u; kk += 16u) {
                ssd_bf16 cf = ssd_ld_frag<128u>(sm.w.a.c_tile[yar], yswa, kk, l2);
                ssd_bf16 sf = ssd_ld_frag<64u>(sm.w.a.s0_t[ybr], yswb, kk, l2);
                y_acc = prim::mma_bf16(y_acc, cf, sf);
                asm volatile("" ::: "memory");
            }
        }
        prim::lds_barrier();

        ssd_pack_s0_half(sm.w.a.s0_t, s_reg, 1u, tid);
        prim::lds_barrier();

        // Phase 2a upper half, Phase 2b, output store.
        {
            u32 t2 = ssd_fresh(tid);
            u32 w2 = t2 >> 5u, l2 = t2 & 31u, half = l2 >> 4u, l16 = l2 & 15u;
            u32 ym = (w2 >> 2u) << 4u, yn = (w2 & 3u) << 4u;
            u32 yar = ym + l16, ybr = yn + l16;
            u32 yswa = ssd_swiz<128u>(yar), yswb = ssd_swiz<64u>(ybr);
#pragma nounroll
            for (u32 kk = 0u; kk < 64u; kk += 16u) {
                ssd_bf16 cf = ssd_ld_frag<128u>(sm.w.a.c_tile[yar], yswa, 64u + kk, l2);
                ssd_bf16 sf = ssd_ld_frag<64u>(sm.w.a.s0_t[ybr], yswb, kk, l2);
                y_acc = prim::mma_bf16(y_acc, cf, sf);
                asm volatile("" ::: "memory");
            }
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) y_acc[e] *= sm.exp_g[ym + prim::wmma_row(half, e)];

            u32 cb_sw = ssd_swiz<32u>(yar), u_sw = ssd_swiz<32u>(ybr);
#pragma nounroll
            for (u32 kk = 0u; kk <= ym; kk += 16u) {
                ssd_bf16 cbf = ssd_ld_frag<32u>(sm.cb[yar], cb_sw, kk, l2);
                ssd_bf16 uf = ssd_ld_frag<32u>(sm.u_t[ybr], u_sw, kk, l2);
                y_acc = prim::mma_bf16(y_acc, cbf, uf);
                asm volatile("" ::: "memory");
            }
            u32 p_out = yn + l16;
            if (v_base + p_out < head_dim) {
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    u32 rr = ym + prim::wmma_row(half, e);
                    if (rr < cnt) {
                        u64 ooff = (u64(sm.rows[rr]) * u64(heads) + u64(h)) * u64(head_dim) +
                                   u64(v_base + p_out);
                        out[ooff] = y_acc[e];
                    }
                }
            }
        }
        if (store == 0u && next_cur >= rows) break;
        prim::lds_barrier();

        // Phase 3: decay state and accumulate B_dec^T @ U.
        float dec_last = sm.exp_g[cnt - 1u];
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) s_reg[mi][ni][e] *= dec_last;
            }
        }
        {
            u32 t3 = ssd_fresh(tid);
#pragma unroll 1
            for (u32 it = 0u; it < 2u; it++) {
                u32 lin = t3 + (it << 8u);
                u32 d4 = (lin >> 4u) << 2u, r0 = (lin & 15u) << 1u, r1 = r0 + 1u;
                uint2 pk0 = *reinterpret_cast<const uint2*>(&sm.b_tile[r0][d4 ^ ssd_swiz<128u>(r0)]);
                uint2 pk1 = *reinterpret_cast<const uint2*>(&sm.b_tile[r1][d4 ^ ssd_swiz<128u>(r1)]);
                float s0 = sm.exp_last[r0], s1 = sm.exp_last[r1];
                *reinterpret_cast<u32*>(&sm.w.b.b_dec[d4][r0 ^ ssd_swiz<32u>(d4)]) =
                    ssd_pk_bf16(prim::from_bf16(u16(pk0.x)) * s0, prim::from_bf16(u16(pk1.x)) * s1);
                *reinterpret_cast<u32*>(&sm.w.b.b_dec[d4 + 1u][r0 ^ ssd_swiz<32u>(d4 + 1u)]) =
                    ssd_pk_bf16(prim::from_bf16(u16(pk0.x >> 16u)) * s0,
                                prim::from_bf16(u16(pk1.x >> 16u)) * s1);
                *reinterpret_cast<u32*>(&sm.w.b.b_dec[d4 + 2u][r0 ^ ssd_swiz<32u>(d4 + 2u)]) =
                    ssd_pk_bf16(prim::from_bf16(u16(pk0.y)) * s0, prim::from_bf16(u16(pk1.y)) * s1);
                *reinterpret_cast<u32*>(&sm.w.b.b_dec[d4 + 3u][r0 ^ ssd_swiz<32u>(d4 + 3u)]) =
                    ssd_pk_bf16(prim::from_bf16(u16(pk0.y >> 16u)) * s0,
                                prim::from_bf16(u16(pk1.y >> 16u)) * s1);
            }
        }
        prim::lds_barrier();

        u32 k_steps = (cnt <= 16u) ? 16u : 32u;
        {
            u32 t3 = ssd_fresh(tid);
            u32 w3 = t3 >> 5u, l3 = t3 & 31u, l16 = l3 & 15u;
            u32 wm = w3 >> 1u, wn = w3 & 1u;
            u32 bd0 = (wm << 5u) + l16, bd1 = bd0 + 16u;
            u32 up0 = (wn << 5u) + l16, up1 = up0 + 16u;
            u32 sw_b0 = ssd_swiz<32u>(bd0), sw_b1 = ssd_swiz<32u>(bd1);
            u32 sw_u0 = ssd_swiz<32u>(up0), sw_u1 = ssd_swiz<32u>(up1);
#pragma nounroll
            for (u32 kk = 0u; kk < k_steps; kk += 16u) {
                ssd_bf16 uf0 = ssd_ld_frag<32u>(sm.u_t[up0], sw_u0, kk, l3);
                ssd_bf16 uf1 = ssd_ld_frag<32u>(sm.u_t[up1], sw_u1, kk, l3);
                ssd_bf16 bf0 = ssd_ld_frag<32u>(sm.w.b.b_dec[bd0], sw_b0, kk, l3);
                s_reg[0][0] = prim::mma_bf16(s_reg[0][0], bf0, uf0);
                s_reg[0][1] = prim::mma_bf16(s_reg[0][1], bf0, uf1);
                ssd_bf16 bf1 = ssd_ld_frag<32u>(sm.w.b.b_dec[bd1], sw_b1, kk, l3);
                s_reg[1][0] = prim::mma_bf16(s_reg[1][0], bf1, uf0);
                s_reg[1][1] = prim::mma_bf16(s_reg[1][1], bf1, uf1);
                asm volatile("" ::: "memory");
            }
        }
        prim::lds_barrier();
    }

    if (store != 0u && sm.tr.loaded != 0u) {
        ssd_store_state(s_reg, keep, st_base, head_dim, v_base, tid);
    }
}

#endif  // defined(__GFX11__) || defined(__GFX12__)

}  // namespace

extern "C" __global__ RSM_SSD_BOUNDS void rocm_ssm_ssd_128(
    const float* __restrict__ x, const float* __restrict__ b, const float* __restrict__ c,
    const float* __restrict__ decay, const float* __restrict__ dt,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* __restrict__ state, float* __restrict__ out, float* __restrict__ keep,
    u32 seqs, u32 heads, u32 groups, u32 head_dim, u32 rows, u32 store) {
#if defined(__GFX11__) || defined(__GFX12__)
    ssd_run_body(x, b, c, decay, dt, slots, positions, state, out, keep, seqs, heads, groups,
                 head_dim, rows, store);
#else
    (void)x; (void)b; (void)c; (void)decay; (void)dt; (void)slots; (void)positions;
    (void)state; (void)out; (void)keep; (void)seqs; (void)heads; (void)groups;
    (void)head_dim; (void)rows; (void)store;
#endif
}

#undef RSM_SSD_BOUNDS

#endif  // defined(TESSERA_HIP)
