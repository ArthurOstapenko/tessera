// RDNA 3/3.5 HIP Gated DeltaNet ragged recurrence kernels.

#include <tessera/1/core>
#include "delta_wy.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 RDL_THREADS = 128u;
constexpr u32 RDL_NG_THREADS = 256u;
constexpr u32 RDL_CHUNK = 8u;
constexpr u32 RDL_DEC_MAX = 16u;

TESSERA_FN u32 rdl_warp_min(u32 v) {
    return prim::wave_min_u32(v);
}

TESSERA_FN float rdl_group_sum1(float x) {
    x += prim::wave_xor_f32(x, 4u);
    x += prim::wave_xor_f32(x, 8u);
    x += prim::wave_xor_f32(x, 16u);
    return x;
}

// N value columns of one key row as one vector.
template <u32 N>
struct alignas(4 * N) RdlVec {
    float v[N];
};

template <u32 N>
TESSERA_FN RdlVec<N> rdl_group_sum(RdlVec<N> a) {
#pragma unroll
    for (u32 n = 0u; n < N; n++) a.v[n] = rdl_group_sum1(a.v[n]);
    return a;
}

// One row: decay, write the value, answer the query.
template <u32 I_PER, u32 N>
TESSERA_FN RdlVec<N> rdl_step(
    RdlVec<N> S[I_PER], const float* k_row, const float* q_row,
    RdlVec<N> v_in, float fade, float beta, float scale) {
    RdlVec<N> p0 = {}, p1 = {};
#pragma unroll
    for (u32 g = 0u; g < I_PER / 4u; g++) {
        float4 k4 = *reinterpret_cast<const float4*>(k_row + g * 4u);
        u32 b = g * 4u;
#pragma unroll
        for (u32 n = 0u; n < N; n++) {
            S[b].v[n] *= fade;
            S[b + 1u].v[n] *= fade;
            S[b + 2u].v[n] *= fade;
            S[b + 3u].v[n] *= fade;
            p0.v[n] = fmaf(S[b].v[n], k4.x, fmaf(S[b + 1u].v[n], k4.y, p0.v[n]));
            p1.v[n] = fmaf(S[b + 2u].v[n], k4.z, fmaf(S[b + 3u].v[n], k4.w, p1.v[n]));
        }
    }
    RdlVec<N> chg;
#pragma unroll
    for (u32 n = 0u; n < N; n++) chg.v[n] = p0.v[n] + p1.v[n];
    chg = rdl_group_sum(chg);
#pragma unroll
    for (u32 n = 0u; n < N; n++) chg.v[n] = (v_in.v[n] - chg.v[n]) * beta;
    RdlVec<N> r0 = {}, r1 = {};
#pragma unroll
    for (u32 g = 0u; g < I_PER / 4u; g++) {
        float4 k4 = *reinterpret_cast<const float4*>(k_row + g * 4u);
        float4 q4 = *reinterpret_cast<const float4*>(q_row + g * 4u);
        u32 b = g * 4u;
#pragma unroll
        for (u32 n = 0u; n < N; n++) {
            S[b].v[n] = fmaf(k4.x, chg.v[n], S[b].v[n]);
            S[b + 1u].v[n] = fmaf(k4.y, chg.v[n], S[b + 1u].v[n]);
            S[b + 2u].v[n] = fmaf(k4.z, chg.v[n], S[b + 2u].v[n]);
            S[b + 3u].v[n] = fmaf(k4.w, chg.v[n], S[b + 3u].v[n]);
            r0.v[n] = fmaf(S[b].v[n], q4.x, fmaf(S[b + 1u].v[n], q4.y, r0.v[n]));
            r1.v[n] = fmaf(S[b + 2u].v[n], q4.z, fmaf(S[b + 3u].v[n], q4.w, r1.v[n]));
        }
    }
#pragma unroll
    for (u32 n = 0u; n < N; n++) r0.v[n] += r1.v[n];
    r0 = rdl_group_sum(r0);
#pragma unroll
    for (u32 n = 0u; n < N; n++) r0.v[n] *= scale;
    return r0;
}

template <u32 DK>
struct RdlSmem {
    u32 first_sg[4];
    u32 r[RDL_CHUNK];
    u32 pos[RDL_CHUNK];
    float fade[RDL_CHUNK];
    float rate[RDL_CHUNK];
    float k[RDL_CHUNK][DK];
    float q[RDL_CHUNK][DK];
    u32 cnt;
    u32 next;
};

template <u32 DK>
TESSERA_FN void rdl_chunk_body(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    constexpr u32 I_PER = DK / 8u;
    constexpr u32 DK4 = DK / 4u;
    alignas(16) __shared__ RdlSmem<DK> sm;

    u32 j_tiles = (width + 31u) >> 5u;
    u32 j_tile = blockIdx.x % j_tiles;
    u32 sh = blockIdx.x / j_tiles;
    u32 s = sh / heads;
    u32 h = sh % heads;
    if (s >= seqs || rows == 0u) return;

    u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u;
    u32 my_first = rows;
    for (u32 r = tid; r < rows; r += RDL_THREADS) {
        if (slots[r] == s) { my_first = r; break; }
    }
    u32 sg_first = rdl_warp_min(my_first);
    if (lane == 0u) sm.first_sg[sg] = sg_first;
    prim::block_sync();
    u32 f01 = (sm.first_sg[0] < sm.first_sg[1]) ? sm.first_sg[0] : sm.first_sg[1];
    u32 f23 = (sm.first_sg[2] < sm.first_sg[3]) ? sm.first_sg[2] : sm.first_sg[3];
    u32 cursor = (f01 < f23) ? f01 : f23;
    if (cursor >= rows) return;

    u32 kh = h / (heads / kv_heads);
    u32 j_sub = lane & 3u, i_part = lane >> 2u, i_base = i_part * I_PER;
    u32 j_col = j_tile * 32u + sg * 8u + j_sub * 2u;
    bool active_j = (j_col < width);
    u64 state_base = u64(sh) * u64(DK) * u64(width);

    using V2 = RdlVec<2>;
    V2 S[I_PER];
    bool loaded = false;
    u32 prev = 0xFFFFFFFFu;
    V2 last2 = {};

    while (cursor < rows) {
        if (tid == 0u) {
            u32 cnt = 0u, r = cursor;
            while (r < rows && cnt < RDL_CHUNK) {
                if (slots[r] == s) {
                    sm.r[cnt] = r;
                    sm.pos[cnt] = positions[r];
                    cnt++;
                }
                r++;
            }
            sm.cnt = cnt;
            sm.next = r;
        }
        prim::block_sync();

        u32 cnt = sm.cnt;
        cursor = sm.next;
        if (cnt == 0u) break;

        if (tid < cnt) {
            u64 rh = u64(sm.r[tid]) * u64(heads) + u64(h);
            sm.fade[tid] = expf(decay[rh]);
            sm.rate[tid] = rate[rh];
        }
        if (lane < DK4) {
            for (u32 c = sg; c < cnt; c += 4u) {
                u64 kq_off = u64(sm.r[c] * kv_heads + kh) * u64(DK) + u64(lane * 4u);
                *reinterpret_cast<float4*>(&sm.k[c][lane * 4u]) =
                    *reinterpret_cast<const float4*>(k + kq_off);
                *reinterpret_cast<float4*>(&sm.q[c][lane * 4u]) =
                    *reinterpret_cast<const float4*>(q + kq_off);
            }
        }
        if (!loaded) {
            loaded = true;
            if (active_j) {
                if (sm.pos[0] == 0u) {
#pragma unroll
                    for (u32 u = 0u; u < I_PER; u++) S[u] = V2{};
                } else {
#pragma unroll
                    for (u32 u = 0u; u < I_PER; u++) {
                        S[u] = *reinterpret_cast<const V2*>(
                            state + state_base + u64(i_base + u) * u64(width) + u64(j_col));
                    }
                }
            }
        }
        prim::block_sync();

        if (active_j) {
            for (u32 c = 0u; c < cnt; c++) {
                u32 r = sm.r[c], pos = sm.pos[c];
                if ((c > 0u || prev != 0xFFFFFFFFu) && pos == 0u && prev != 0u) {
#pragma unroll
                    for (u32 u = 0u; u < I_PER; u++) S[u] = V2{};
                }
                u64 vo = u64(r * heads + h) * u64(width) + u64(j_col);
                if (pos == prev) {
                    if (i_part == 0u) *reinterpret_cast<V2*>(out + vo) = last2;
                } else {
                    V2 v2 = *reinterpret_cast<const V2*>(v + vo);
                    last2 = rdl_step<I_PER, 2u>(
                        S, &sm.k[c][i_base], &sm.q[c][i_base], v2, sm.fade[c], sm.rate[c], scale);
                    prev = pos;
                    if (i_part == 0u) *reinterpret_cast<V2*>(out + vo) = last2;
                }
            }
        }
        if (cursor < rows) prim::block_sync();
    }

    if (store && loaded && active_j) {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) {
            *reinterpret_cast<V2*>(
                keep + state_base + u64(i_base + u) * u64(width) + u64(j_col)) = S[u];
        }
    }
}

}  // namespace

#ifdef ROCM_DELTA_WAVES
#define RDL_BOUNDS_MIN(MINW) \
    __launch_bounds__(RDL_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_DELTA_WAVES, 16)))
#define RDL_BOUNDS \
    __launch_bounds__(RDL_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_DELTA_WAVES, 16)))
#define RDL_NG_BOUNDS \
    __launch_bounds__(RDL_NG_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_DELTA_WAVES, 16)))
#else
#define RDL_BOUNDS_MIN(MINW) \
    __launch_bounds__(RDL_THREADS) __attribute__((amdgpu_waves_per_eu(MINW, 16)))
#define RDL_BOUNDS __launch_bounds__(RDL_THREADS)
#define RDL_NG_BOUNDS __launch_bounds__(RDL_NG_THREADS)
#endif

TESSERA_FN float rdl_scalar(const void* p, u32 idx, bool bf16) {
    if (bf16) return __uint_as_float(u32(static_cast<const u16*>(p)[idx]) << 16u);
    return static_cast<const float*>(p)[idx];
}

// Coalesced float4 decode body for 128-wide keys with optional norm+gate.
template <bool FUSE_NG>
TESSERA_FN void rdl_dec128_body(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, const void* w_norm,
    const float* z_gate, const void* dt_bias, const void* a_log, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store, float eps,
    float decay_scale, u32 ng_flags) {
    constexpr u32 NW = FUSE_NG ? 8u : 4u;
    __shared__ u32 sm_r[RDL_DEC_MAX];
    __shared__ u32 sm_pos[RDL_DEC_MAX];
    __shared__ float sm_fade[RDL_DEC_MAX];
    __shared__ float sm_rate[RDL_DEC_MAX];
    alignas(16) __shared__ float sm_k[RDL_DEC_MAX][128];
    alignas(16) __shared__ float sm_q[RDL_DEC_MAX][128];
    __shared__ float sm_ss[FUSE_NG ? 8u : 1u];
    __shared__ u32 sm_cnt;

    u32 j_tiles = FUSE_NG ? 1u : ((width + 63u) >> 6u);
    u32 j_tile = FUSE_NG ? 0u : (blockIdx.x % j_tiles);
    u32 sh = FUSE_NG ? blockIdx.x : (blockIdx.x / j_tiles);
    u32 s = sh / heads;
    u32 h = sh % heads;
    if (s >= seqs || rows == 0u) return;

    u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u;
    if (tid == 0u) {
        u32 cnt = 0u;
        for (u32 r = 0u; r < rows && cnt < RDL_DEC_MAX; r++) {
            if (slots[r] == s) {
                sm_r[cnt] = r;
                sm_pos[cnt] = positions[r];
                cnt++;
            }
        }
        sm_cnt = cnt;
    }
    prim::block_sync();
    u32 cnt = sm_cnt;
    if (cnt == 0u) return;

    u32 kh = h / (heads / kv_heads);
    if (tid < cnt) {
        u64 rh = u64(sm_r[tid]) * u64(heads) + u64(h);
        if constexpr (FUSE_NG) {
            if ((ng_flags & 4u) != 0u) {
                float av = decay[rh] + rdl_scalar(dt_bias, h, (ng_flags & 8u) != 0u);
                float sp = (av > 20.0f) ? av : log1pf(expf(av));
                float al = rdl_scalar(a_log, h, (ng_flags & 16u) != 0u);
                sm_fade[tid] = expf(decay_scale * expf(al) * sp);
                sm_rate[tid] = 1.0f / (1.0f + expf(-rate[rh]));
            } else {
                sm_fade[tid] = expf(decay[rh]);
                sm_rate[tid] = rate[rh];
            }
        } else {
            sm_fade[tid] = expf(decay[rh]);
            sm_rate[tid] = rate[rh];
        }
    }
    for (u32 c = sg; c < cnt; c += NW) {
        u64 kq_off = u64(sm_r[c] * kv_heads + kh) * 128ull + u64(lane * 4u);
        *reinterpret_cast<float4*>(&sm_k[c][lane * 4u]) =
            *reinterpret_cast<const float4*>(k + kq_off);
        *reinterpret_cast<float4*>(&sm_q[c][lane * 4u]) =
            *reinterpret_cast<const float4*>(q + kq_off);
    }

    u32 j_sub = lane & 3u, i_part = lane >> 2u, i_base = i_part * 16u;
    u32 j_col = j_tile * 64u + sg * 16u + j_sub * 4u;
    bool active_j = (j_col < width);
    u64 state_base = u64(sh) * 128ull * u64(width);

    using V4 = RdlVec<4>;
    V4 S[16];
    if (active_j) {
        if (sm_pos[0] == 0u) {
#pragma unroll
            for (u32 u = 0u; u < 16u; u++) S[u] = V4{};
        } else {
#pragma unroll
            for (u32 u = 0u; u < 16u; u++) {
                S[u] = *reinterpret_cast<const V4*>(
                    state + state_base + u64(i_base + u) * u64(width) + u64(j_col));
            }
        }
    }
    float4 w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    bool silu = false;
    if constexpr (FUSE_NG) {
        silu = (ng_flags & 1u) != 0u;
        bool w_bf16 = (ng_flags & 2u) != 0u;
        if (i_part == 0u) {
            if (w_bf16) {
                uint2 wb = *reinterpret_cast<const uint2*>(static_cast<const u16*>(w_norm) + j_col);
                w4 = make_float4(__uint_as_float(wb.x << 16u), __uint_as_float(wb.x & 0xFFFF0000u),
                                 __uint_as_float(wb.y << 16u),
                                 __uint_as_float(wb.y & 0xFFFF0000u));
            } else {
                w4 = *reinterpret_cast<const float4*>(static_cast<const float*>(w_norm) + j_col);
            }
        }
    }
    prim::block_sync();

    if (!active_j) return;

    u32 prev = 0xFFFFFFFFu;
    V4 last4 = {};
    for (u32 c = 0u; c < cnt; c++) {
        u32 r = sm_r[c], pos = sm_pos[c];
        if (c > 0u && pos == 0u && prev != 0u) {
#pragma unroll
            for (u32 u = 0u; u < 16u; u++) S[u] = V4{};
        }
        u64 vo = u64(r * heads + h) * u64(width) + u64(j_col);
        if (pos != prev) {
            V4 v4 = *reinterpret_cast<const V4*>(v + vo);
            last4 = rdl_step<16u, 4u>(
                S, &sm_k[c][i_base], &sm_q[c][i_base], v4, sm_fade[c], sm_rate[c], scale);
            prev = pos;
        }
        if constexpr (FUSE_NG) {
            if (i_part == 0u) {
                float ss = last4.v[0] * last4.v[0] + last4.v[1] * last4.v[1] +
                           last4.v[2] * last4.v[2] + last4.v[3] * last4.v[3];
                ss += prim::wave_xor_f32(ss, 1u);
                ss += prim::wave_xor_f32(ss, 2u);
                if (lane == 0u) sm_ss[sg] = ss;
            }
            prim::block_sync();
            if (i_part == 0u) {
                float tot = (sm_ss[0] + sm_ss[1]) + (sm_ss[2] + sm_ss[3]) +
                            (sm_ss[4] + sm_ss[5]) + (sm_ss[6] + sm_ss[7]);
                float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
                float4 z4 = *reinterpret_cast<const float4*>(z_gate + vo);
                auto gate = [&](float zv) {
                    float sgv = 1.0f / (1.0f + expf(-zv));
                    return silu ? (zv * sgv) : sgv;
                };
                V4 o4;
                o4.v[0] = last4.v[0] * inv * w4.x * gate(z4.x);
                o4.v[1] = last4.v[1] * inv * w4.y * gate(z4.y);
                o4.v[2] = last4.v[2] * inv * w4.z * gate(z4.z);
                o4.v[3] = last4.v[3] * inv * w4.w * gate(z4.w);
                *reinterpret_cast<V4*>(out + vo) = o4;
            }
            if (c + 1u < cnt) prim::block_sync();
        } else {
            if (i_part == 0u) *reinterpret_cast<V4*>(out + vo) = last4;
        }
    }
    if (!store) return;

#pragma unroll
    for (u32 u = 0u; u < 16u; u++) {
        *reinterpret_cast<V4*>(
            keep + state_base + u64(i_base + u) * u64(width) + u64(j_col)) = S[u];
    }
}

// Coalesced float4 decode kernel for 128-wide keys (rows <= 16).
extern "C" __global__ RDL_BOUNDS_MIN(2) void rocm_delta_dec_128(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    rdl_dec128_body<false>(
        q, k, v, decay, rate, slots, positions, state, nullptr, nullptr, nullptr, nullptr, out,
        keep, scale, seqs, heads, kv_heads, width, rows, store, 0.0f, 0.0f, 0u);
}

// Fused 128-wide decode delta recurrence with RMSNorm and gate.
extern "C" __global__ RDL_NG_BOUNDS void rocm_delta_ng128(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, const void* w_norm,
    const float* z_gate, const void* dt_bias, const void* a_log, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store, float eps,
    float decay_scale, u32 ng_flags) {
    rdl_dec128_body<true>(
        q, k, v, decay, rate, slots, positions, state, w_norm, z_gate, dt_bias, a_log, out, keep,
        scale, seqs, heads, kv_heads, width, rows, store, eps, decay_scale, ng_flags);
}

extern "C" __global__ RDL_BOUNDS_MIN(3) void rocm_delta_128(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    rdl_chunk_body<128u>(
        q, k, v, decay, rate, slots, positions, state, out, keep,
        scale, seqs, heads, kv_heads, width, rows, store);
}

extern "C" __global__ RDL_BOUNDS void rocm_delta_64(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    rdl_chunk_body<64u>(
        q, k, v, decay, rate, slots, positions, state, out, keep,
        scale, seqs, heads, kv_heads, width, rows, store);
}

#endif  // defined(TESSERA_HIP)
