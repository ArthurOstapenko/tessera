// CUDA fused DeepSeek-V4.1 Engram gating and residual injection.
#include <tessera/1/core>
#include "engram_common.cuh"

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN void eng_acc4(
    u32 h_lo, u32 h_hi, u32 k_lo, u32 k_hi, const void* qw, const void* kw, u64 w_off,
    u32 qw_bf16, u32 kw_bf16, float& sh, float& sk, float& dt) {
    float qv[4], kv[4];
    eng_ld_w4(qw, w_off, qw_bf16, qv);
    eng_ld_w4(kw, w_off, kw_bf16, kv);
    u32 hs[2] = {h_lo, h_hi}, ks[2] = {k_lo, k_hi};
#pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        float h0, h1, k0, k1;
        eng_unpack2(hs[i], h0, h1);
        eng_unpack2(ks[i], k0, k1);
        sh += h0 * h0 + h1 * h1;
        sk += k0 * k0 + k1 * k1;
        dt += (h0 * k0) * (qv[i * 2u] * kv[i * 2u]) + (h1 * k1) * (qv[i * 2u + 1u] * kv[i * 2u + 1u]);
    }
}

TESSERA_FN void eng_acc8(
    uint4 hq, uint4 kq, const void* qw, const void* kw, u64 w_off,
    u32 qw_bf16, u32 kw_bf16, float& sh, float& sk, float& dt) {
    eng_acc4(hq.x, hq.y, kq.x, kq.y, qw, kw, w_off, qw_bf16, kw_bf16, sh, sk, dt);
    eng_acc4(hq.z, hq.w, kq.z, kq.w, qw, kw, w_off + 4ull, qw_bf16, kw_bf16, sh, sk, dt);
}

TESSERA_FN void eng_store8(u16* dst, uint4 hq, uint4 vq, float gate, bool stream) {
    u32 hs[4] = {hq.x, hq.y, hq.z, hq.w};
    u32 vs[4] = {vq.x, vq.y, vq.z, vq.w};
    u32 os[4];
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        float h0, h1, v0, v1;
        eng_unpack2(hs[i], h0, h1);
        eng_unpack2(vs[i], v0, v1);
        os[i] = eng_pack2(h0 + v0 * gate, h1 + v1 * gate);
    }
    eng_st8_bf16(dst, os, stream);
}

template <bool FAST>
TESSERA_FN void eng_run(
    const void* __restrict__ h_raw, const void* __restrict__ kv_raw,
    const void* __restrict__ qw, const void* __restrict__ kw,
    const void* __restrict__ mask, void* __restrict__ out_raw,
    float eps_q, float eps_k, float scale, u32 rows, u32 hc, u32 hidden, u32 flags) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    constexpr u32 NW = FAST ? 10u : 8u;
    __shared__ float sm[3][NW];
    __shared__ float sm_gate;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 qw_bf16 = (flags >> 2u) & 1u, kw_bf16 = (flags >> 3u) & 1u;
    float mask_v = (((flags >> 4u) & 1u) != 0u) ? eng_ld(mask, u64(row), (flags >> 5u) & 1u) : 1.0f;
    u64 kv_row = u64(row) * u64(hc + 1u) * u64(hidden);

    if constexpr (FAST) {
        const u16* h = static_cast<const u16*>(h_raw);
        const u16* kv = static_cast<const u16*>(kv_raw);
        u16* out = static_cast<u16*>(out_raw);
        u32 c0 = tid << 3u, c1 = (tid + 320u) << 3u;
        bool ok0 = c0 < hidden, ok1 = c1 < hidden, stream_out = rows > 64u;
        const u16* vp = kv + kv_row + u64(hc) * u64(hidden);
        uint4 v0 = ok0 ? __ldcs(reinterpret_cast<const uint4*>(vp + c0)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 v1 = ok1 ? __ldcs(reinterpret_cast<const uint4*>(vp + c1)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (u32 c = 0u; c < hc; c++) {
            u64 h_off = (u64(row) * u64(hc) + u64(c)) * u64(hidden);
            u64 k_off = kv_row + u64(c) * u64(hidden), w_off = u64(c) * u64(hidden);
            uint4 h0 = ok0 ? __ldcs(reinterpret_cast<const uint4*>(h + h_off + c0)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 h1 = ok1 ? __ldcs(reinterpret_cast<const uint4*>(h + h_off + c1)) : make_uint4(0u, 0u, 0u, 0u);
            float sh = 0.0f, sk = 0.0f, dt = 0.0f;
            if (ok0) {
                uint4 k0 = __ldcs(reinterpret_cast<const uint4*>(kv + k_off + c0));
                eng_acc8(h0, k0, qw, kw, w_off + c0, qw_bf16, kw_bf16, sh, sk, dt);
            }
            if (ok1) {
                uint4 k1 = __ldcs(reinterpret_cast<const uint4*>(kv + k_off + c1));
                eng_acc8(h1, k1, qw, kw, w_off + c1, qw_bf16, kw_bf16, sh, sk, dt);
            }
            float gate = eng_block_gate<NW>(sm, sm_gate, sh, sk, dt, warp, lane, hidden, eps_q, eps_k, scale, mask_v);
            if (ok0) eng_store8(out + h_off + c0, h0, v0, gate, stream_out);
            if (ok1) eng_store8(out + h_off + c1, h1, v1, gate, stream_out);
        }
    } else {
        u32 h_bf16 = flags & 1u, kv_bf16 = (flags >> 1u) & 1u, out_bf16 = (flags >> 6u) & 1u;
        u64 v_off = kv_row + u64(hc) * u64(hidden);
        for (u32 c = 0u; c < hc; c++) {
            u64 h_off = (u64(row) * u64(hc) + u64(c)) * u64(hidden);
            u64 k_off = kv_row + u64(c) * u64(hidden), w_off = u64(c) * u64(hidden);
            float sh = 0.0f, sk = 0.0f, dt = 0.0f;
            for (u32 d = tid; d < hidden; d += 256u) {
                float hv = eng_ld(h_raw, h_off + u64(d), h_bf16);
                float kv_v = eng_ld(kv_raw, k_off + u64(d), kv_bf16);
                float qv = eng_ld(qw, w_off + u64(d), qw_bf16);
                float kwv = eng_ld(kw, w_off + u64(d), kw_bf16);
                sh += hv * hv; sk += kv_v * kv_v; dt += (hv * kv_v) * (qv * kwv);
            }
            float gate = eng_block_gate<NW>(sm, sm_gate, sh, sk, dt, warp, lane, hidden, eps_q, eps_k, scale, mask_v);
            for (u32 d = tid; d < hidden; d += 256u) {
                float hv = eng_ld(h_raw, h_off + u64(d), h_bf16);
                float vv = eng_ld(kv_raw, v_off + u64(d), kv_bf16);
                eng_st(out_raw, h_off + u64(d), hv + vv * gate, out_bf16);
            }
        }
    }
}

}  // namespace

#define ENG_ARGS \
    const void* __restrict__ h, const void* __restrict__ kv, const void* __restrict__ qw, \
    const void* __restrict__ kw, const void* __restrict__ mask, void* __restrict__ out, \
    float eps_q, float eps_k, float scale, u32 rows, u32 hc, u32 hidden, u32 flags

#define ENG_FAST_THREADS 320
#define ENG_FAST_MIN_BLK 3
#define ENG_GEN_THREADS 256
#define ENG_GEN_MIN_BLK 4

extern "C" __global__ __launch_bounds__(ENG_FAST_THREADS, ENG_FAST_MIN_BLK) void tessera_ds41_engram_bf16_s2(ENG_ARGS) {
    TESSERA_PDL();
    eng_run<true>(h, kv, qw, kw, mask, out, eps_q, eps_k, scale, rows, hc, hidden, flags);
}

extern "C" __global__ __launch_bounds__(ENG_GEN_THREADS, ENG_GEN_MIN_BLK) void tessera_ds41_engram_generic(ENG_ARGS) {
    TESSERA_PDL();
    eng_run<false>(h, kv, qw, kw, mask, out, eps_q, eps_k, scale, rows, hc, hidden, flags);
}

#undef ENG_ARGS
#endif
