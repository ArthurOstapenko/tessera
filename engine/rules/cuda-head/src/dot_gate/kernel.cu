// CUDA fused dot-mean gate multiply and optional grouped RMSNorm.
#include <tessera/1/core>

#if defined(TESSERA_CUDA)

#define DGM_THREADS 256u
#define DGM_MIN_BLOCKS 4u

namespace dgm {
using namespace tessera;

constexpr u32 THREADS = DGM_THREADS;
constexpr u32 WARPS = THREADS / 32u;

TESSERA_FN float ld_elem(const void* p, u64 idx, u32 bf16) {
    if (bf16 != 0u) return prim::from_bf16(static_cast<const u16*>(p)[idx]);
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN void st_elem(void* p, u64 idx, float v, u32 bf16) {
    if (bf16 != 0u) static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

TESSERA_FN void unpack2(u32 w, float& a, float& b) {
    a = __uint_as_float((w & 0xFFFFu) << 16u);
    b = __uint_as_float(w & 0xFFFF0000u);
}

TESSERA_FN u32 pack2(float a, float b) {
    return u32(prim::to_bf16(a)) | (u32(prim::to_bf16(b)) << 16u);
}

TESSERA_FN void ld8_bf16(const u16* p, float out[8]) {
    uint4 q = __ldg(reinterpret_cast<const uint4*>(p));
    unpack2(q.x, out[0], out[1]);
    unpack2(q.y, out[2], out[3]);
    unpack2(q.z, out[4], out[5]);
    unpack2(q.w, out[6], out[7]);
}

TESSERA_FN void st8_bf16(u16* p, const float v[8]) {
    uint4 q = make_uint4(pack2(v[0], v[1]), pack2(v[2], v[3]),
                         pack2(v[4], v[5]), pack2(v[6], v[7]));
    *reinterpret_cast<uint4*>(p) = q;
}

TESSERA_FN float warp_sum(float v) {
#pragma unroll
    for (u32 m = 16u; m > 0u; m >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

TESSERA_FN float block_sum(float sm[2][WARPS], float v, u32 warp, u32 lane, u32& slot) {
    v = warp_sum(v);
    if (lane == 0u) sm[slot][warp] = v;
    prim::block_sync();
    float tot = warp_sum((lane < WARPS) ? sm[slot][lane] : 0.0f);
    slot ^= 1u;
    return tot;
}

TESSERA_FN float gate_from_dot(float dot_sum, u32 hidden, float scale) {
    float val = (dot_sum / static_cast<float>(hidden)) * scale;
    float mag = fmaxf(fabsf(val), 1e-6f);
    float sg = (val > 0.0f) ? sqrtf(mag) : ((val < 0.0f) ? -sqrtf(mag) : 0.0f);
    return 1.0f / (1.0f + expf(-sg));
}

TESSERA_FN float scale_round8(const u16* vp, float gate, float gvr[8]) {
    float vv[8];
    ld8_bf16(vp, vv);
    float ss = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        gvr[i] = prim::from_bf16(prim::to_bf16(vv[i] * gate));
        ss = fmaf(gvr[i], gvr[i], ss);
    }
    return ss;
}

template <bool FAST_BF16, bool HAS_NORM, bool SAVE_GV>
TESSERA_FN void run(const void* __restrict__ k_raw, const void* __restrict__ q_raw,
                    const void* __restrict__ v_raw, const void* __restrict__ gain_raw,
                    void* __restrict__ out_raw, void* __restrict__ gv_raw, float scale, float eps,
                    u32 rows, u32 hc, u32 hidden, u32 flags) {
    TESSERA_PDL_WAIT();
    u32 bid = blockIdx.x;
    u32 row = bid / hc;
    u32 c = bid % hc;
    if (row >= rows) return;
    __shared__ float sm[2][WARPS];
    u32 slot = 0u;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u64 slice_off = (u64(row) * u64(hc) + u64(c)) * u64(hidden);
    u64 v_off = u64(row) * u64(hidden);
    u64 g_off = u64(c) * u64(hidden);

    if constexpr (FAST_BF16) {
        const u16* kp = static_cast<const u16*>(k_raw) + slice_off;
        const u16* qp = static_cast<const u16*>(q_raw) + slice_off;
        const u16* vp = static_cast<const u16*>(v_raw) + v_off;
        u32 c0 = tid << 3u;
        float dot = 0.0f;
        for (u32 d = c0; d < hidden; d += THREADS * 8u) {
            float kv[8], qv[8];
            ld8_bf16(kp + d, kv);
            ld8_bf16(qp + d, qv);
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) dot = fmaf(kv[i], qv[i], dot);
        }
        float gate = gate_from_dot(block_sum(sm, dot, warp, lane, slot), hidden, scale);
        if constexpr (!HAS_NORM) {
            TESSERA_PDL_GO();
            u16* dst = static_cast<u16*>(out_raw) + slice_off;
            for (u32 d = c0; d < hidden; d += THREADS * 8u) {
                float vv[8], gvr[8];
                ld8_bf16(vp + d, vv);
#pragma unroll
                for (u32 i = 0u; i < 8u; i++) gvr[i] = vv[i] * gate;
                st8_bf16(dst + d, gvr);
            }
            return;
        }
        const u16* gp = static_cast<const u16*>(gain_raw) + g_off;
        u16* dst_n = static_cast<u16*>(out_raw) + slice_off;
        u16* dst_g = SAVE_GV ? (static_cast<u16*>(gv_raw) + slice_off) : nullptr;
        if (hidden <= THREADS * 8u) {
            float gvr[8];
            float ss = 0.0f;
            if (c0 < hidden) {
                ss = scale_round8(vp + c0, gate, gvr);
                if constexpr (SAVE_GV) st8_bf16(dst_g + c0, gvr);
            }
            float inv_rms = rsqrtf(block_sum(sm, ss, warp, lane, slot) / static_cast<float>(hidden) + eps);
            TESSERA_PDL_GO();
            if (c0 < hidden) {
                float gw[8], nr[8];
                ld8_bf16(gp + c0, gw);
#pragma unroll
                for (u32 i = 0u; i < 8u; i++) {
                    float r = gvr[i] * inv_rms;
                    nr[i] = fmaf(r, gw[i], r);
                }
                st8_bf16(dst_n + c0, nr);
            }
        } else {
            float ss = 0.0f;
            for (u32 d = c0; d < hidden; d += THREADS * 8u) {
                float gvr[8];
                ss += scale_round8(vp + d, gate, gvr);
                if constexpr (SAVE_GV) st8_bf16(dst_g + d, gvr);
            }
            float inv_rms = rsqrtf(block_sum(sm, ss, warp, lane, slot) / static_cast<float>(hidden) + eps);
            TESSERA_PDL_GO();
            for (u32 d = c0; d < hidden; d += THREADS * 8u) {
                float vv[8], gw[8], nr[8];
                ld8_bf16(vp + d, vv);
                ld8_bf16(gp + d, gw);
#pragma unroll
                for (u32 i = 0u; i < 8u; i++) {
                    float gv = prim::from_bf16(prim::to_bf16(vv[i] * gate));
                    float r = gv * inv_rms;
                    nr[i] = fmaf(r, gw[i], r);
                }
                st8_bf16(dst_n + d, nr);
            }
        }
        return;
    }

    u32 k_bf = flags & 1u;
    u32 q_bf = (flags >> 1u) & 1u;
    u32 v_bf = (flags >> 2u) & 1u;
    u32 g_bf = (flags >> 3u) & 1u;
    u32 gv_bf = (flags >> 4u) & 1u;
    u32 out_bf = (flags >> 5u) & 1u;
    float dot = 0.0f;
    for (u32 d = tid; d < hidden; d += THREADS) {
        dot = fmaf(ld_elem(k_raw, slice_off + d, k_bf), ld_elem(q_raw, slice_off + d, q_bf), dot);
    }
    float gate = gate_from_dot(block_sum(sm, dot, warp, lane, slot), hidden, scale);
    if constexpr (!HAS_NORM) {
        TESSERA_PDL_GO();
        for (u32 d = tid; d < hidden; d += THREADS) {
            st_elem(out_raw, slice_off + d, ld_elem(v_raw, v_off + d, v_bf) * gate, gv_bf);
        }
        return;
    }
    float ss = 0.0f;
    for (u32 d = tid; d < hidden; d += THREADS) {
        float v = ld_elem(v_raw, v_off + d, v_bf) * gate;
        float gv = (gv_bf != 0u) ? prim::from_bf16(prim::to_bf16(v)) : v;
        if constexpr (SAVE_GV) st_elem(gv_raw, slice_off + d, gv, gv_bf);
        ss = fmaf(gv, gv, ss);
    }
    float inv_rms = rsqrtf(block_sum(sm, ss, warp, lane, slot) / static_cast<float>(hidden) + eps);
    TESSERA_PDL_GO();
    for (u32 d = tid; d < hidden; d += THREADS) {
        float v = ld_elem(v_raw, v_off + d, v_bf) * gate;
        float gv = (gv_bf != 0u) ? prim::from_bf16(prim::to_bf16(v)) : v;
        float r = gv * inv_rms;
        float gw = ld_elem(gain_raw, g_off + d, g_bf);
        st_elem(out_raw, slice_off + d, fmaf(r, gw, r), out_bf);
    }
}

}  // namespace dgm

using tessera::u32;

#define DGM_ARGS \
    const void* __restrict__ k, const void* __restrict__ q, const void* __restrict__ v, \
    const void* __restrict__ gain, void* __restrict__ out, void* __restrict__ gv, \
    float scale, float eps, u32 rows, u32 hc, u32 hidden, u32 flags

#define DGM_DEF(NAME, FAST, NORM, SAVE)                                                \
    extern "C" __global__ __launch_bounds__(DGM_THREADS, DGM_MIN_BLOCKS) void NAME(    \
        DGM_ARGS) {                                                                    \
        dgm::run<FAST, NORM, SAVE>(k, q, v, gain, out, gv, scale, eps, rows, hc,       \
                                   hidden, flags);                                     \
    }

DGM_DEF(cuda_dot_gate_mul_bf16, true, false, false)
DGM_DEF(cuda_dot_gate_mul_gen, false, false, false)
DGM_DEF(cuda_dot_gate_norm_bf16, true, true, false)
DGM_DEF(cuda_dot_gate_norm_gen, false, true, false)
DGM_DEF(cuda_dot_gate_norm_save_bf16, true, true, true)
DGM_DEF(cuda_dot_gate_norm_save_gen, false, true, true)

#undef DGM_DEF
#undef DGM_ARGS

#endif
