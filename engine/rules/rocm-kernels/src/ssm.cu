// Wave32 HIP Mamba-2 selective state-space decode and scan kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

constexpr u32 RSM_ONE_THREADS = 32u;

#if RSM_ONE_WAVES > 0
#define RSM_ONE_BOUNDS                                                              \
    __launch_bounds__(RSM_ONE_THREADS)                                              \
        __attribute__((amdgpu_waves_per_eu(RSM_ONE_WAVES, 16)))
#else
#define RSM_ONE_BOUNDS __launch_bounds__(RSM_ONE_THREADS)
#endif

#if RSM_DEC_WAVES > 0
#define RSM_DEC_BOUNDS \
    __launch_bounds__(RSM_THREADS) __attribute__((amdgpu_waves_per_eu(RSM_DEC_WAVES, 16)))
#else
#define RSM_DEC_BOUNDS __launch_bounds__(RSM_THREADS)
#endif

#if RSM_CHUNK_WAVES > 0
#define RSM_CHUNK_BOUNDS \
    __launch_bounds__(RSM_THREADS) __attribute__((amdgpu_waves_per_eu(RSM_CHUNK_WAVES, 16)))
#else
#define RSM_CHUNK_BOUNDS __launch_bounds__(RSM_THREADS)
#endif

#if RSM_GN_WAVES > 0
#define RSM_GN_BOUNDS(NT) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(RSM_GN_WAVES, 16)))
#else
#define RSM_GN_BOUNDS(NT) __launch_bounds__(NT)
#endif

namespace {

// Aligned vector of N head-dim columns per state row.
template <u32 N>
struct alignas(4 * N) RsmVec {
    float v[N];
};

template <u32 J_LANES>
TESSERA_FN float rsm_part_sum(float x) {
    if constexpr (J_LANES <= 4u) x += prim::wave_xor_f32(x, 4u);
    if constexpr (J_LANES <= 8u) x += prim::wave_xor_f32(x, 8u);
    if constexpr (J_LANES <= 16u) x += prim::wave_xor_f32(x, 16u);
    return x;
}

// Shared staging buffer for multi-row SSM scans.
template <u32 DK, u32 CHUNK>
struct alignas(16) RsmSmem {
    u32 first_sg[4];
    u32 r[CHUNK];
    u32 pos[CHUNK];
    float fade[CHUNK];
    float step_dt[CHUNK];
    float b[CHUNK][DK];
    float c[CHUNK][DK];
    u32 cnt;
    u32 next;
};

static_assert(sizeof(RsmSmem<128u, 16u>) == 16672u, "ssm128 lds");
static_assert(sizeof(RsmSmem<64u, 16u>) == 8480u, "ssm64 lds");

template <u32 I_PER, typename V>
TESSERA_FN void rsm_zero(V st[I_PER]) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) st[u] = V{};
}

template <u32 I_PER, typename V>
TESSERA_FN void rsm_load(V st[I_PER], const float* base, u32 head_dim) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) {
        st[u] = *reinterpret_cast<const V*>(base + u64(u) * u64(head_dim));
    }
}

template <u32 I_PER, typename V>
TESSERA_FN void rsm_store(const V st[I_PER], float* base, u32 head_dim) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) {
        *reinterpret_cast<V*>(base + u64(u) * u64(head_dim)) = st[u];
    }
}

// Advances one SSM step over I_PER state rows.
template <u32 I_PER, u32 N>
TESSERA_FN RsmVec<N> rsm_step(
    RsmVec<N> st[I_PER], const float* br, const float* cr,
    RsmVec<N> xin, float fade, float step_dt) {
    RsmVec<N> dx;
#pragma unroll
    for (u32 n = 0u; n < N; n++) dx.v[n] = xin.v[n] * step_dt;
    RsmVec<N> o0 = {}, o1 = {};
#pragma unroll
    for (u32 g = 0u; g < I_PER; g += 4u) {
        float4 bv = *reinterpret_cast<const float4*>(br + g);
        float4 cv = *reinterpret_cast<const float4*>(cr + g);
#pragma unroll
        for (u32 n = 0u; n < N; n++) {
            st[g].v[n] = fmaf(bv.x, dx.v[n], st[g].v[n] * fade);
            st[g + 1u].v[n] = fmaf(bv.y, dx.v[n], st[g + 1u].v[n] * fade);
            st[g + 2u].v[n] = fmaf(bv.z, dx.v[n], st[g + 2u].v[n] * fade);
            st[g + 3u].v[n] = fmaf(bv.w, dx.v[n], st[g + 3u].v[n] * fade);
            o0.v[n] = fmaf(st[g].v[n], cv.x, fmaf(st[g + 1u].v[n], cv.y, o0.v[n]));
            o1.v[n] = fmaf(st[g + 2u].v[n], cv.z, fmaf(st[g + 3u].v[n], cv.w, o1.v[n]));
        }
    }
#pragma unroll
    for (u32 n = 0u; n < N; n++) o0.v[n] = rsm_part_sum<4u>(o0.v[n] + o1.v[n]);
    return o0;
}

// Streaming single-row SSM decode with zero LDS or barriers.
TESSERA_FN void rsm_one128_body(
    const float* __restrict__ x, const float* __restrict__ b, const float* __restrict__ c,
    const float* __restrict__ decay, const float* __restrict__ dt,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* __restrict__ state, float* __restrict__ out, float* __restrict__ keep,
    u32 seqs, u32 heads, u32 groups, u32 head_dim, u32 rows, u32 store) {
    if (rows == 0u) return;
    constexpr u32 I_PARTS = 1u << RSM_ONE_SHIFT;
    constexpr u32 J_LANES = 32u / I_PARTS;
    constexpr u32 TILE_W = J_LANES * 4u;
    constexpr u32 I_PER = 128u / I_PARTS;

    u32 j_tiles = (head_dim + TILE_W - 1u) / TILE_W;
    u32 j_tile = blockIdx.x % j_tiles;
    u32 h = blockIdx.x / j_tiles;
    u32 s = slots[0];
    if (h >= heads || s >= seqs) return;

    u32 lane = threadIdx.x & 31u;
    u32 j_sub = lane & (J_LANES - 1u);
    u32 i_part = lane / J_LANES;
    u32 i_base = i_part * I_PER;
    u32 j_col = j_tile * TILE_W + j_sub * 4u;
    if (j_col >= head_dim) return;

    u32 grp = h / (heads / groups);
    u64 vo = u64(h) * u64(head_dim) + u64(j_col);
    u64 bc_off = u64(grp) * 128ull + u64(i_base);
    u64 st_off = (u64(s * heads + h) * 128ull + u64(i_base)) * u64(head_dim) + u64(j_col);
    u64 stride = u64(head_dim);

    float fade = expf(decay[h]);
    float step_dt = dt[h];
    RsmVec<4> xin = *reinterpret_cast<const RsmVec<4>*>(x + vo);
    RsmVec<4> dx;
#pragma unroll
    for (u32 n = 0u; n < 4u; n++) dx.v[n] = xin.v[n] * step_dt;

    bool fresh = (positions[0] == 0u);
    RsmVec<4> o0 = {}, o1 = {};
#pragma unroll 1
    for (u32 g = 0u; g < I_PER; g += 4u) {
        float4 bv = *reinterpret_cast<const float4*>(b + bc_off + g);
        float4 cv = *reinterpret_cast<const float4*>(c + bc_off + g);
        const float* sp = state + st_off + u64(g) * stride;
        RsmVec<4> s0 = fresh ? RsmVec<4>{} : *reinterpret_cast<const RsmVec<4>*>(sp);
        RsmVec<4> s1 = fresh ? RsmVec<4>{} : *reinterpret_cast<const RsmVec<4>*>(sp + stride);
        RsmVec<4> s2 = fresh ? RsmVec<4>{} : *reinterpret_cast<const RsmVec<4>*>(sp + 2ull * stride);
        RsmVec<4> s3 = fresh ? RsmVec<4>{} : *reinterpret_cast<const RsmVec<4>*>(sp + 3ull * stride);
#pragma unroll
        for (u32 n = 0u; n < 4u; n++) {
            s0.v[n] = fmaf(bv.x, dx.v[n], s0.v[n] * fade);
            s1.v[n] = fmaf(bv.y, dx.v[n], s1.v[n] * fade);
            s2.v[n] = fmaf(bv.z, dx.v[n], s2.v[n] * fade);
            s3.v[n] = fmaf(bv.w, dx.v[n], s3.v[n] * fade);
            o0.v[n] = fmaf(s0.v[n], cv.x, fmaf(s1.v[n], cv.y, o0.v[n]));
            o1.v[n] = fmaf(s2.v[n], cv.z, fmaf(s3.v[n], cv.w, o1.v[n]));
        }
        if (store != 0u) {
            float* kp = keep + st_off + u64(g) * stride;
            *reinterpret_cast<RsmVec<4>*>(kp) = s0;
            *reinterpret_cast<RsmVec<4>*>(kp + stride) = s1;
            *reinterpret_cast<RsmVec<4>*>(kp + 2ull * stride) = s2;
            *reinterpret_cast<RsmVec<4>*>(kp + 3ull * stride) = s3;
        }
    }
#pragma unroll
    for (u32 n = 0u; n < 4u; n++) o0.v[n] = rsm_part_sum<J_LANES>(o0.v[n] + o1.v[n]);
    if (i_part == 0u) *reinterpret_cast<RsmVec<4>*>(out + vo) = o0;
}

// Multi-row coalesced SSM scan for decode batches and prefill.
template <u32 DK, u32 CHUNK, u32 VEC, bool SINGLE_PASS>
TESSERA_FN void rsm_scan_body(
    const float* __restrict__ x, const float* __restrict__ b, const float* __restrict__ c,
    const float* __restrict__ decay, const float* __restrict__ dt,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* __restrict__ state, float* __restrict__ out, float* __restrict__ keep,
    u32 seqs, u32 heads, u32 groups, u32 head_dim, u32 rows, u32 store) {
    if (rows == 0u) return;
    constexpr u32 I_PER = DK / 8u;
    constexpr u32 TILE_W = VEC * 16u;
    constexpr u32 DK4 = DK / 4u;
    __shared__ RsmSmem<DK, CHUNK> sm;

    u32 j_tiles = (head_dim + TILE_W - 1u) / TILE_W;
    u32 j_tile = blockIdx.x % j_tiles;
    u32 sh = blockIdx.x / j_tiles;
    u32 s = sh / heads;
    u32 h = sh % heads;
    if (s >= seqs) return;

    u32 tid = threadIdx.x;
    u32 sg = tid >> 5u;
    u32 lane = tid & 31u;
    u32 cursor = 0u;
    if constexpr (!SINGLE_PASS) {
        u32 hit = rows;
        for (u32 r = tid; r < rows; r += RSM_THREADS) {
            if (slots[r] == s) {
                hit = r;
                break;
            }
        }
        u32 wmin = prim::wave_min_u32(hit);
        if (lane == 0u) sm.first_sg[sg] = wmin;
        prim::block_sync();
        u32 m0 = (sm.first_sg[0] < sm.first_sg[1]) ? sm.first_sg[0] : sm.first_sg[1];
        u32 m1 = (sm.first_sg[2] < sm.first_sg[3]) ? sm.first_sg[2] : sm.first_sg[3];
        cursor = (m0 < m1) ? m0 : m1;
        if (cursor >= rows) return;
    }

    u32 grp = h / (heads / groups);
    u32 j_sub = lane & 3u;
    u32 i_part = lane >> 2u;
    u32 i_base = i_part * I_PER;
    u32 j_col = j_tile * TILE_W + sg * (VEC * 4u) + j_sub * VEC;
    bool active = (j_col < head_dim);
    u64 st_off = (u64(sh) * u64(DK) + u64(i_base)) * u64(head_dim) + u64(j_col);

    using V = RsmVec<VEC>;
    V st[I_PER];
    bool loaded = false;
    u32 prev = 0xFFFFFFFFu;
    V last = {};

    while (cursor < rows) {
        if (tid == 0u) {
            u32 cnt = 0u;
            u32 r = cursor;
            while (r < rows && cnt < CHUNK) {
                if (slots[r] == s) {
                    sm.r[cnt] = r;
                    sm.pos[cnt] = positions[r];
                    cnt++;
                }
                r++;
            }
            sm.cnt = cnt;
            sm.next = SINGLE_PASS ? rows : r;
        }
        prim::block_sync();

        u32 cnt = sm.cnt;
        cursor = sm.next;
        if (cnt == 0u) break;

        if (tid < cnt) {
            u64 rh = u64(sm.r[tid]) * u64(heads) + u64(h);
            sm.fade[tid] = expf(decay[rh]);
            sm.step_dt[tid] = dt[rh];
        }
        if (lane < DK4) {
            u32 col = lane << 2u;
            for (u32 k = sg; k < cnt; k += 4u) {
                u64 bc_off = u64(sm.r[k] * groups + grp) * u64(DK) + u64(col);
                *reinterpret_cast<float4*>(&sm.b[k][col]) =
                    *reinterpret_cast<const float4*>(b + bc_off);
                *reinterpret_cast<float4*>(&sm.c[k][col]) =
                    *reinterpret_cast<const float4*>(c + bc_off);
            }
        }
        if (!loaded) {
            loaded = true;
            if (active) {
                if (sm.pos[0] == 0u) rsm_zero<I_PER>(st);
                else rsm_load<I_PER>(st, state + st_off, head_dim);
            }
        }
        prim::block_sync();

        if (active) {
            for (u32 k = 0u; k < cnt; k++) {
                u32 pos = sm.pos[k];
                if (pos == 0u && prev != 0xFFFFFFFFu && prev != 0u) rsm_zero<I_PER>(st);
                u64 vo = u64(sm.r[k] * heads + h) * u64(head_dim) + u64(j_col);
                if (pos != prev) {
                    V xin = *reinterpret_cast<const V*>(x + vo);
                    last = rsm_step<I_PER, VEC>(
                        st, &sm.b[k][i_base], &sm.c[k][i_base],
                        xin, sm.fade[k], sm.step_dt[k]);
                    prev = pos;
                }
                if (i_part == 0u) *reinterpret_cast<V*>(out + vo) = last;
            }
        }
        if constexpr (!SINGLE_PASS) {
            if (cursor < rows) prim::block_sync();
        }
    }

    if (store != 0u && loaded && active) rsm_store<I_PER>(st, keep + st_off, head_dim);
}

TESSERA_FN float rsm_gn_maxf(float a, float b) {
    return (a != a || b != b) ? (a + b) : fmaxf(a, b);
}

TESSERA_FN float rsm_gn_wave_max(float v) {
#pragma unroll
    for (u32 d = 16u; d > 0u; d >>= 1u) {
        v = rsm_gn_maxf(v, prim::wave_xor_f32(v, d));
    }
    return v;
}

TESSERA_FN float rsm_gn_max4(float cur, float4 v) {
    float a = rsm_gn_maxf(fabsf(v.x), fabsf(v.y));
    float b = rsm_gn_maxf(fabsf(v.z), fabsf(v.w));
    return rsm_gn_maxf(cur, rsm_gn_maxf(a, b));
}

TESSERA_FN float rsm_gn_sum4(float cur, float4 v) {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, cur))));
}

TESSERA_FN float4 rsm_gn_w4(const u8* w, u32 off, bool bf16) {
    if (bf16) {
        uint2 p = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(w) + off);
        return make_float4(
            prim::from_bf16(u16(p.x)), prim::from_bf16(u16(p.x >> 16u)),
            prim::from_bf16(u16(p.y)), prim::from_bf16(u16(p.y >> 16u)));
    }
    return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(w) + off);
}

TESSERA_FN float rsm_gn_act(float z, bool silu) {
    float sig = 1.0f / (1.0f + expf(-z));
    return silu ? (z * sig) : sig;
}

TESSERA_FN float4 rsm_gn_eval4(
    const float* scan, const float* x, const u8* d_raw, const float* gate,
    u64 base, u32 g_off, u32 col, u32 head_dim, u32 hd_shift, u32 flags) {
    float4 sv = *reinterpret_cast<const float4*>(scan + base + col);
    if ((flags & 4u) != 0u) {
        u32 idx = g_off + col;
        u32 h = (hd_shift != 0xFFFFFFFFu) ? (idx >> hd_shift) : (idx / head_dim);
        float dv = ((flags & 8u) != 0u)
            ? prim::from_bf16(reinterpret_cast<const u16*>(d_raw)[h])
            : reinterpret_cast<const float*>(d_raw)[h];
        float4 xv = *reinterpret_cast<const float4*>(x + base + col);
        sv = make_float4(
            fmaf(xv.x, dv, sv.x), fmaf(xv.y, dv, sv.y),
            fmaf(xv.z, dv, sv.z), fmaf(xv.w, dv, sv.w));
    }
    float4 zv = *reinterpret_cast<const float4*>(gate + base + col);
    bool silu = (flags & 1u) != 0u;
    return make_float4(
        sv.x * rsm_gn_act(zv.x, silu), sv.y * rsm_gn_act(zv.y, silu),
        sv.z * rsm_gn_act(zv.z, silu), sv.w * rsm_gn_act(zv.w, silu));
}

// Zero-SMEM wave32 fused grouped norm-after-gate with optional per-head D skip.
template <u32 WARPS>
TESSERA_FN void rsm_gate_norm_body(
    const float* __restrict__ scan, const float* __restrict__ x, const u8* __restrict__ d_raw,
    const float* __restrict__ gate, const u8* __restrict__ w_raw, float* __restrict__ out,
    float eps, u32 rows, u32 groups, u32 width, u32 head_dim, u32 flags) {
    u32 wg = blockIdx.x * WARPS + (threadIdx.x >> 5u);
    if (wg >= rows * groups) return;
    u32 lane = threadIdx.x & 31u;
    u32 row = wg / groups;
    u32 grp = wg - row * groups;
    u32 g_off = grp * width;
    u64 base = u64(row) * u64(groups * width) + u64(g_off);
    float inv_w = 1.0f / static_cast<float>(width);
    bool w_bf16 = (flags & 2u) != 0u;
    u32 hd_shift = ((head_dim & (head_dim - 1u)) == 0u)
                       ? static_cast<u32>(__builtin_ctz(head_dim))
                       : 0xFFFFFFFFu;

    if (width <= 512u) {
        float4 buf[4];
        float ss = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < 4u; t++) {
            u32 col = (t << 7u) + (lane << 2u);
            if (col < width) {
                buf[t] = rsm_gn_eval4(scan, x, d_raw, gate, base, g_off, col, head_dim, hd_shift,
                                      flags);
                ss = rsm_gn_sum4(ss, buf[t]);
            }
        }
        float mean_sq = prim::wave_sum_f32(ss) * inv_w + eps;
        float inv = rsqrtf(mean_sq);
        if (!isfinite(mean_sq) || mean_sq <= 1e-30f) {
            float amax = 0.0f;
#pragma unroll
            for (u32 t = 0u; t < 4u; t++) {
                if (((t << 7u) + (lane << 2u)) < width) amax = rsm_gn_max4(amax, buf[t]);
            }
            amax = rsm_gn_wave_max(amax);
            if (amax > 0.0f && isfinite(amax)) {
                float inv_a = 1.0f / amax;
                float ss2 = 0.0f;
#pragma unroll
                for (u32 t = 0u; t < 4u; t++) {
                    if (((t << 7u) + (lane << 2u)) < width) {
                        buf[t] = make_float4(buf[t].x * inv_a, buf[t].y * inv_a,
                                             buf[t].z * inv_a, buf[t].w * inv_a);
                        ss2 = rsm_gn_sum4(ss2, buf[t]);
                    }
                }
                inv = rsqrtf(prim::wave_sum_f32(ss2) * inv_w + (eps * inv_a) * inv_a);
            }
        }
#pragma unroll
        for (u32 t = 0u; t < 4u; t++) {
            u32 col = (t << 7u) + (lane << 2u);
            if (col < width) {
                float4 wv = rsm_gn_w4(w_raw, g_off + col, w_bf16);
                *reinterpret_cast<float4*>(out + base + col) = make_float4(
                    (buf[t].x * inv) * wv.x, (buf[t].y * inv) * wv.y,
                    (buf[t].z * inv) * wv.z, (buf[t].w * inv) * wv.w);
            }
        }
        return;
    }

    float ss = 0.0f;
    float amax = 0.0f;
    for (u32 col = lane << 2u; col < width; col += 128u) {
        float4 v = rsm_gn_eval4(scan, x, d_raw, gate, base, g_off, col, head_dim, hd_shift, flags);
        ss = rsm_gn_sum4(ss, v);
        amax = rsm_gn_max4(amax, v);
    }
    float mean_sq = prim::wave_sum_f32(ss) * inv_w + eps;
    float inv = rsqrtf(mean_sq);
    float pre = 1.0f;
    if (!isfinite(mean_sq) || mean_sq <= 1e-30f) {
        amax = rsm_gn_wave_max(amax);
        if (amax > 0.0f && isfinite(amax)) {
            pre = 1.0f / amax;
            float ss2 = 0.0f;
            for (u32 col = lane << 2u; col < width; col += 128u) {
                float4 v = rsm_gn_eval4(scan, x, d_raw, gate, base, g_off, col, head_dim, hd_shift,
                                        flags);
                v = make_float4(v.x * pre, v.y * pre, v.z * pre, v.w * pre);
                ss2 = rsm_gn_sum4(ss2, v);
            }
            inv = rsqrtf(prim::wave_sum_f32(ss2) * inv_w + (eps * pre) * pre);
        }
    }
    for (u32 col = lane << 2u; col < width; col += 128u) {
        float4 v = rsm_gn_eval4(scan, x, d_raw, gate, base, g_off, col, head_dim, hd_shift, flags);
        float4 wv = rsm_gn_w4(w_raw, g_off + col, w_bf16);
        *reinterpret_cast<float4*>(out + base + col) = make_float4(
            ((v.x * pre) * inv) * wv.x, ((v.y * pre) * inv) * wv.y,
            ((v.z * pre) * inv) * wv.z, ((v.w * pre) * inv) * wv.w);
    }
}

}  // namespace

#define RSM_PARAMS                                                                                 \
    const float* __restrict__ x, const float* __restrict__ b, const float* __restrict__ c,         \
        const float* __restrict__ decay, const float* __restrict__ dt,                             \
        const u32* __restrict__ slots, const u32* __restrict__ positions,                          \
        const float* __restrict__ state, float* __restrict__ out, float* __restrict__ keep,        \
        u32 seqs, u32 heads, u32 groups, u32 head_dim, u32 rows, u32 store

#define RSM_ARGS \
    x, b, c, decay, dt, slots, positions, state, out, keep, seqs, heads, groups, head_dim, rows, store

extern "C" __global__ RSM_ONE_BOUNDS void rocm_ssm_one128(RSM_PARAMS) {
    rsm_one128_body(RSM_ARGS);
}

extern "C" __global__ RSM_DEC_BOUNDS void rocm_ssm_dec128(RSM_PARAMS) {
    rsm_scan_body<128u, 16u, 4u, true>(RSM_ARGS);
}

extern "C" __global__ RSM_CHUNK_BOUNDS void rocm_ssm_128(RSM_PARAMS) {
    rsm_scan_body<128u, 16u, 2u, false>(RSM_ARGS);
}

extern "C" __global__ RSM_CHUNK_BOUNDS void rocm_ssm_64(RSM_PARAMS) {
    rsm_scan_body<64u, 16u, 2u, false>(RSM_ARGS);
}

#define RSM_GN_PARAMS                                                                              \
    const float* __restrict__ scan, const float* __restrict__ x, const u8* __restrict__ d_raw,     \
        const float* __restrict__ gate, const u8* __restrict__ w_raw, float* __restrict__ out,     \
        float eps, u32 rows, u32 groups, u32 width, u32 head_dim, u32 flags

extern "C" __global__ RSM_GN_BOUNDS(RSM_ONE_THREADS) void rocm_ssm_gn_w1(RSM_GN_PARAMS) {
    rsm_gate_norm_body<1u>(scan, x, d_raw, gate, w_raw, out, eps, rows, groups, width, head_dim,
                           flags);
}

extern "C" __global__ RSM_GN_BOUNDS(RSM_THREADS) void rocm_ssm_gn_w4(RSM_GN_PARAMS) {
    rsm_gate_norm_body<4u>(scan, x, d_raw, gate, w_raw, out, eps, rows, groups, width, head_dim,
                           flags);
}

#undef RSM_GN_PARAMS
#undef RSM_GN_BOUNDS
#undef RSM_ARGS
#undef RSM_PARAMS

#endif  // defined(TESSERA_HIP)
