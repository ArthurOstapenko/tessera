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

#undef RSM_ARGS
#undef RSM_PARAMS

#endif  // defined(TESSERA_HIP)
