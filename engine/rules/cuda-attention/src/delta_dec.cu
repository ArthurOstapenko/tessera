// Coalesced 2-warp CUDA Gated DeltaNet decode kernel.

#include <tessera/1/core>

using namespace tessera;

#ifndef DDEC_THREADS
#define DDEC_THREADS 64
#endif
#ifndef DDEC_GROUPS
#define DDEC_GROUPS 8
#endif

#if defined(TESSERA_CUDA)

static_assert(DDEC_THREADS == 64, "DDEC_THREADS must be 64");

namespace {

TESSERA_FN float ddec_from_bf16(u16 b) { return __uint_as_float(u32(b) << 16u); }

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
TESSERA_FN u16 ddec_to_bf16(float x) {
    u32 u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return u16((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return u16(u >> 16u);
}
#endif

TESSERA_FN u32 ddec_pack_bf16(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    return u32(ddec_to_bf16(a)) | (u32(ddec_to_bf16(b)) << 16u);
#endif
}

TESSERA_FN float ddec_ld1(const float* p, u64 idx, bool bf16) {
    return bf16 ? ddec_from_bf16(reinterpret_cast<const u16*>(p)[idx]) : p[idx];
}

TESSERA_FN float2 ddec_ld2(const float* p, u64 idx, bool bf16) {
    if (bf16) {
        u32 raw = *reinterpret_cast<const u32*>(reinterpret_cast<const u16*>(p) + idx);
        return make_float2(__uint_as_float(raw << 16u), __uint_as_float(raw & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float2*>(p + idx);
}

TESSERA_FN void ddec_st2(float* p, u64 idx, float2 v, bool bf16) {
    if (!bf16) {
        *reinterpret_cast<float2*>(p + idx) = v;
        return;
    }
    *reinterpret_cast<u32*>(reinterpret_cast<u16*>(p) + idx) = ddec_pack_bf16(v.x, v.y);
}

// Warp-level unique slot compaction for active rows <= 32.
TESSERA_FN bool ddec_find_slot(
    const u32* slots, const u32* positions, u32 rows, u32 seqs, u32 slot_rank,
    u32 lane, u32& out_slot, u32& out_row_mask, u32& out_pos_lane) {
    u32 sl = (lane < rows) ? slots[lane] : 0xFFFFFFFFu;
    out_pos_lane = (lane < rows) ? positions[lane] : 0u;
    u32 same = __match_any_sync(0xFFFFFFFFu, sl);
    bool is_first = (lane < rows) && (sl < seqs) && (u32(__ffs(same) - 1) == lane);
    u32 uniq_mask = __ballot_sync(0xFFFFFFFFu, is_first);
    if (slot_rank >= u32(__popc(uniq_mask))) return false;
    u32 m = uniq_mask;
    for (u32 k = 0u; k < slot_rank; k++) m &= (m - 1u);
    u32 first_lane = u32(__ffs(m) - 1);
    out_slot = __shfl_sync(0xFFFFFFFFu, sl, first_lane);
    out_row_mask = __shfl_sync(0xFFFFFFFFu, same, first_lane);
    return true;
}

// Race-free shared workspace for 2-warp DK=128 decode.
struct alignas(16) DdecSmem {
    float2 red_a[2][8];
    float2 red_o[2][8];
    float k[128];
    float q[128];
};

static_assert(sizeof(DdecSmem) == 1280u, "DdecSmem size");

template <bool HAS_BF16>
TESSERA_FN void ddec_run(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ rate,
    const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, float* __restrict__ out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store_flags) {
    constexpr u32 DK = 128u;
    constexpr u32 I_PER = 16u;
    if (rows == 0u || rows > 32u) return;

    u32 j_tiles = width >> 4u;
    if (j_tiles == 0u) return;
    u32 tmp = blockIdx.x;
    u32 j_tile = tmp % j_tiles;
    tmp /= j_tiles;
    u32 h = tmp % heads;
    u32 slot_rank = tmp / heads;

    u32 tid = threadIdx.x;
    u32 sg = tid >> 5u;
    u32 lane = tid & 31u;
    u32 s = 0u;
    u32 row_mask = 0u;
    u32 pos_lane = 0u;
    if (!ddec_find_slot(slots, positions, rows, seqs, slot_rank, lane, s, row_mask, pos_lane)) {
        return;
    }

    __shared__ DdecSmem sm;

    const bool bf_q = HAS_BF16 && ((store_flags & (1u << 8u)) != 0u);
    const bool bf_k = HAS_BF16 && ((store_flags & (1u << 9u)) != 0u);
    const bool bf_v = HAS_BF16 && ((store_flags & (1u << 10u)) != 0u);
    const bool bf_d = HAS_BF16 && ((store_flags & (1u << 11u)) != 0u);
    const bool bf_r = HAS_BF16 && ((store_flags & (1u << 12u)) != 0u);
    const bool bf_o = HAS_BF16 && ((store_flags & (1u << 13u)) != 0u);
    u32 store = store_flags & 1u;

    u32 j_sub = lane & 7u;
    u32 i_sub = lane >> 3u;
    u32 i_part = (sg << 2u) | i_sub;
    u32 i_base = i_part * I_PER;
    u32 j_col = (j_tile << 4u) + (j_sub << 1u);
    u32 kh = h / (heads / kv_heads);
    u64 sh = u64(s) * u64(heads) + u64(h);
    u64 tile_off = (sh * u64(DK) + u64(i_base)) * u64(width) + u64(j_col);

    u32 r0 = u32(__ffs(row_mask) - 1);
    u32 pos0 = __shfl_sync(0xFFFFFFFFu, pos_lane, r0);
    float2 st[I_PER];
    if (pos0 == 0u) {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) st[u] = make_float2(0.0f, 0.0f);
    } else {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) {
            st[u] = *reinterpret_cast<const float2*>(state + tile_off + u64(u) * u64(width));
        }
    }

    bool seen = false;
    u32 prev = 0u;
    float2 last = make_float2(0.0f, 0.0f);
    u32 m = row_mask;
    while (m != 0u) {
        u32 r = u32(__ffs(m) - 1);
        m &= (m - 1u);
        u32 pos = __shfl_sync(0xFFFFFFFFu, pos_lane, r);
        if (seen && pos == 0u && prev != 0u) {
#pragma unroll
            for (u32 u = 0u; u < I_PER; u++) st[u] = make_float2(0.0f, 0.0f);
        }
        u64 vo = (u64(r) * u64(heads) + u64(h)) * u64(width) + u64(j_col);
        if (!seen || pos != prev) {
            u64 qk_base = (u64(r) * u64(kv_heads) + u64(kh)) * u64(DK) + u64(tid << 1u);
            *reinterpret_cast<float2*>(&sm.k[tid << 1u]) = ddec_ld2(k, qk_base, bf_k);
            float2 q2 = ddec_ld2(q, qk_base, bf_q);
            *reinterpret_cast<float2*>(&sm.q[tid << 1u]) = make_float2(q2.x * scale, q2.y * scale);
            __syncthreads();

            u64 idx = u64(r) * u64(heads) + u64(h);
            float fade = expf(ddec_ld1(decay, idx, bf_d));
            float beta = ddec_ld1(rate, idx, bf_r);

            float ax = 0.0f;
            float ay = 0.0f;
#pragma unroll
            for (u32 u = 0u; u < I_PER; u++) {
                float kv = sm.k[i_base + u];
                st[u].x *= fade;
                st[u].y *= fade;
                ax = fmaf(st[u].x, kv, ax);
                ay = fmaf(st[u].y, kv, ay);
            }
            ax += __shfl_xor_sync(0xFFFFFFFFu, ax, 8);
            ax += __shfl_xor_sync(0xFFFFFFFFu, ax, 16);
            ay += __shfl_xor_sync(0xFFFFFFFFu, ay, 8);
            ay += __shfl_xor_sync(0xFFFFFFFFu, ay, 16);
            if (i_sub == 0u) sm.red_a[sg][j_sub] = make_float2(ax, ay);
            __syncthreads();

            float2 vin = ddec_ld2(v, vo, bf_v);
            float cx = (vin.x - (sm.red_a[0][j_sub].x + sm.red_a[1][j_sub].x)) * beta;
            float cy = (vin.y - (sm.red_a[0][j_sub].y + sm.red_a[1][j_sub].y)) * beta;
            float ox = 0.0f;
            float oy = 0.0f;
#pragma unroll
            for (u32 u = 0u; u < I_PER; u++) {
                float kv = sm.k[i_base + u];
                float qv = sm.q[i_base + u];
                st[u].x = fmaf(kv, cx, st[u].x);
                st[u].y = fmaf(kv, cy, st[u].y);
                ox = fmaf(st[u].x, qv, ox);
                oy = fmaf(st[u].y, qv, oy);
            }
            ox += __shfl_xor_sync(0xFFFFFFFFu, ox, 8);
            ox += __shfl_xor_sync(0xFFFFFFFFu, ox, 16);
            oy += __shfl_xor_sync(0xFFFFFFFFu, oy, 8);
            oy += __shfl_xor_sync(0xFFFFFFFFu, oy, 16);
            if (i_sub == 0u) sm.red_o[sg][j_sub] = make_float2(ox, oy);
            __syncthreads();

            if (i_part == 0u) {
                last = make_float2(
                    sm.red_o[0][j_sub].x + sm.red_o[1][j_sub].x,
                    sm.red_o[0][j_sub].y + sm.red_o[1][j_sub].y);
            }
            prev = pos;
            seen = true;
        }
        if (i_part == 0u) ddec_st2(out, vo, last, bf_o);
    }

    if (store) {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) {
            *reinterpret_cast<float2*>(keep + tile_off + u64(u) * u64(width)) = st[u];
        }
    }
}

}  // namespace

#define DDEC_ENTRY(NAME, HAS_BF16)                                                              \
extern "C" __global__ __launch_bounds__(DDEC_THREADS, DDEC_GROUPS) void NAME(                   \
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,      \
    const float* __restrict__ decay, const float* __restrict__ rate,                            \
    const u32* __restrict__ slots, const u32* __restrict__ positions,                           \
    const float* state, float* __restrict__ out, float* keep,                                   \
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store_flags) {     \
    ddec_run<HAS_BF16>(                                                                         \
        q, k, v, decay, rate, slots, positions, state, out, keep,                               \
        scale, seqs, heads, kv_heads, width, rows, store_flags);                                \
}

DDEC_ENTRY(cuda_delta_dec128_fast, false)
DDEC_ENTRY(cuda_delta_dec128_fast_bf16, true)

#endif  // defined(TESSERA_CUDA)
