// CUDA fused Hy4 Engram gating and injection.
#include <tessera/1/core>
#include "engram_common.cuh"

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN void hy4_acc4(
    u32 h_lo, u32 h_hi, u32 k_lo, u32 k_hi, const void* kb, const void* nq, const void* nk,
    u64 w_off, bool has_kb, u32 kb_bf16, u32 nq_bf16, u32 nk_bf16,
    float& sh, float& sk, float& dt) {
    float qv[4], kv[4], bv[4] = {};
    eng_ld_w4(nq, w_off, nq_bf16, qv);
    eng_ld_w4(nk, w_off, nk_bf16, kv);
    if (has_kb) eng_ld_w4(kb, w_off, kb_bf16, bv);
    u32 hs[2] = {h_lo, h_hi}, ks[2] = {k_lo, k_hi};
#pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        float h0, h1, k0, k1;
        eng_unpack2(hs[i], h0, h1);
        eng_unpack2(ks[i], k0, k1);
        if (has_kb) {
            k0 += bv[i * 2u];
            k1 += bv[i * 2u + 1u];
        }
        sh += h0 * h0 + h1 * h1;
        sk += k0 * k0 + k1 * k1;
        dt += (h0 * k0) * (qv[i * 2u] * kv[i * 2u])
            + (h1 * k1) * (qv[i * 2u + 1u] * kv[i * 2u + 1u]);
    }
}

TESSERA_FN void hy4_acc8(
    uint4 hq, uint4 kq, const void* kb, const void* nq, const void* nk, u64 w_off,
    bool has_kb, u32 kb_bf16, u32 nq_bf16, u32 nk_bf16, float& sh, float& sk, float& dt) {
    hy4_acc4(hq.x, hq.y, kq.x, kq.y, kb, nq, nk, w_off, has_kb, kb_bf16, nq_bf16, nk_bf16, sh, sk, dt);
    hy4_acc4(hq.z, hq.w, kq.z, kq.w, kb, nq, nk, w_off + 4ull, has_kb, kb_bf16, nq_bf16, nk_bf16, sh, sk, dt);
}

TESSERA_FN void hy4_store8(
    u16* dst, uint4 hq, const float ms[8], const float hc_s[8], float gate, bool stream) {
    u32 hs[4] = {hq.x, hq.y, hq.z, hq.w};
    u32 os[4];
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        float h0, h1;
        eng_unpack2(hs[i], h0, h1);
        float m0 = ms[i * 2u], m1 = ms[i * 2u + 1u];
        float d0 = fmaf(m0, gate, m0 * hc_s[i * 2u]);
        float d1 = fmaf(m1, gate, m1 * hc_s[i * 2u + 1u]);
        os[i] = eng_pack2(h0 + d0, h1 + d1);
    }
    eng_st8_bf16(dst, os, stream);
}

template <bool FAST>
TESSERA_FN void hy4_run(
    const void* __restrict__ h_raw, const void* __restrict__ v_raw,
    const void* __restrict__ k_raw, const void* __restrict__ pg_raw,
    const void* __restrict__ nk_raw, const void* __restrict__ nq_raw,
    const void* __restrict__ hs_raw, const void* __restrict__ vb_raw,
    const void* __restrict__ kb_raw, const void* __restrict__ mask_raw,
    void* __restrict__ out_raw, float eps_v, float eps_q, float eps_k, float scale,
    u32 rows, u32 hc, u32 hidden, u32 flags, u32 out_cs) {
    TESSERA_PDL();
    u32 row = blockIdx.x;
    if (row >= rows) return;
    constexpr u32 NW = FAST ? 12u : 8u;
    __shared__ float sm[3][NW];
    __shared__ float sm_scalar;

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 pg_bf16 = (flags >> 3u) & 1u, nk_bf16 = (flags >> 4u) & 1u;
    u32 nq_bf16 = (flags >> 5u) & 1u, hs_bf16 = (flags >> 6u) & 1u;
    bool has_vb = ((flags >> 8u) & 1u) != 0u;
    u32 vb_bf16 = (flags >> 9u) & 1u;
    bool has_kb = ((flags >> 10u) & 1u) != 0u;
    u32 kb_bf16 = (flags >> 11u) & 1u;
    bool has_mask = ((flags >> 12u) & 1u) != 0u;
    u32 mask_bf16 = (flags >> 13u) & 1u;
    bool mask_row = ((flags >> 14u) & 1u) != 0u;
    float mask_s = (has_mask && mask_row) ? eng_ld(mask_raw, u64(row), mask_bf16) : 1.0f;
    u64 v_row = u64(row) * u64(hidden);

    if constexpr (FAST) {
        const u16* h = static_cast<const u16*>(h_raw);
        const u16* v = static_cast<const u16*>(v_raw);
        const u16* k = static_cast<const u16*>(k_raw);
        u16* out = static_cast<u16*>(out_raw);
        u32 c0 = tid << 3u;
        bool ok = c0 < hidden, stream_out = rows > out_cs;

        float ms[8];
        float sv = 0.0f;
        if (ok) {
            uint4 vq = __ldcs(reinterpret_cast<const uint4*>(v + v_row + c0));
            u32 vs[4] = {vq.x, vq.y, vq.z, vq.w};
            float vb[8] = {};
            if (has_vb) eng_ld_w8(vb_raw, u64(c0), vb_bf16, vb);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                float v0, v1;
                eng_unpack2(vs[i], v0, v1);
                if (has_vb) {
                    v0 += vb[i * 2u];
                    v1 += vb[i * 2u + 1u];
                }
                ms[i * 2u] = v0;
                ms[i * 2u + 1u] = v1;
                sv += v0 * v0 + v1 * v1;
            }
        }
        float rv = eng_block_rsqrt<NW>(sm, sm_scalar, sv, warp, lane, hidden, eps_v);
        if (ok) {
            float pg[8];
            eng_ld_w8(pg_raw, u64(c0), pg_bf16, pg);
            if (has_mask && !mask_row) {
                float mv[8];
                eng_ld_w8(mask_raw, v_row + c0, mask_bf16, mv);
#pragma unroll
                for (u32 i = 0u; i < 8u; i++) ms[i] = ((ms[i] * rv) * pg[i]) * mv[i];
            } else {
                float m = has_mask ? mask_s : 1.0f;
#pragma unroll
                for (u32 i = 0u; i < 8u; i++) ms[i] = ((ms[i] * rv) * pg[i]) * m;
            }
        }

#pragma unroll 1
        for (u32 c = 0u; c < hc; c++) {
            u64 h_off = (u64(row) * u64(hc) + u64(c)) * u64(hidden);
            u64 w_off = u64(c) * u64(hidden);
            uint4 hq = ok ? __ldcs(reinterpret_cast<const uint4*>(h + h_off + c0))
                          : make_uint4(0u, 0u, 0u, 0u);
            float sh = 0.0f, sk = 0.0f, dt = 0.0f;
            if (ok) {
                uint4 kq = __ldcs(reinterpret_cast<const uint4*>(k + h_off + c0));
                hy4_acc8(hq, kq, kb_raw, nq_raw, nk_raw, w_off + c0,
                         has_kb, kb_bf16, nq_bf16, nk_bf16, sh, sk, dt);
            }
            float gate = eng_block_gate<NW>(
                sm, sm_scalar, sh, sk, dt, warp, lane, hidden, eps_q, eps_k, scale, 1.0f);
            if (ok) {
                float hc_s[8];
                eng_ld_w8(hs_raw, w_off + c0, hs_bf16, hc_s);
                hy4_store8(out + h_off + c0, hq, ms, hc_s, gate, stream_out);
            }
        }
    } else {
        (void)out_cs;
        u32 h_bf16 = flags & 1u, v_bf16 = (flags >> 1u) & 1u;
        u32 k_bf16 = (flags >> 2u) & 1u, out_bf16 = (flags >> 7u) & 1u;
        float sv = 0.0f;
        for (u32 d = tid; d < hidden; d += 256u) {
            float vv = eng_ld(v_raw, v_row + u64(d), v_bf16);
            if (has_vb) vv += eng_ld(vb_raw, u64(d), vb_bf16);
            sv += vv * vv;
        }
        float rv = eng_block_rsqrt<NW>(sm, sm_scalar, sv, warp, lane, hidden, eps_v);

        for (u32 c = 0u; c < hc; c++) {
            u64 h_off = (u64(row) * u64(hc) + u64(c)) * u64(hidden);
            u64 w_off = u64(c) * u64(hidden);
            float sh = 0.0f, sk = 0.0f, dt = 0.0f;
            for (u32 d = tid; d < hidden; d += 256u) {
                float hv = eng_ld(h_raw, h_off + u64(d), h_bf16);
                float kv = eng_ld(k_raw, h_off + u64(d), k_bf16);
                if (has_kb) kv += eng_ld(kb_raw, w_off + u64(d), kb_bf16);
                float qv = eng_ld(nq_raw, w_off + u64(d), nq_bf16);
                float kwv = eng_ld(nk_raw, w_off + u64(d), nk_bf16);
                sh += hv * hv;
                sk += kv * kv;
                dt += (hv * kv) * (qv * kwv);
            }
            float gate = eng_block_gate<NW>(
                sm, sm_scalar, sh, sk, dt, warp, lane, hidden, eps_q, eps_k, scale, 1.0f);
            for (u32 d = tid; d < hidden; d += 256u) {
                float hv = eng_ld(h_raw, h_off + u64(d), h_bf16);
                float vv = eng_ld(v_raw, v_row + u64(d), v_bf16);
                if (has_vb) vv += eng_ld(vb_raw, u64(d), vb_bf16);
                float ms = (vv * rv) * eng_ld(pg_raw, u64(d), pg_bf16);
                float hc_s = eng_ld(hs_raw, w_off + u64(d), hs_bf16);
                float mv = has_mask
                    ? (mask_row ? mask_s : eng_ld(mask_raw, v_row + u64(d), mask_bf16))
                    : 1.0f;
                float delta = fmaf(ms, gate, ms * hc_s) * mv;
                eng_st(out_raw, h_off + u64(d), hv + delta, out_bf16);
            }
        }
    }
}

}  // namespace

#define HY4_ARGS \
    const void* __restrict__ h, const void* __restrict__ v, const void* __restrict__ k, \
    const void* __restrict__ pg, const void* __restrict__ nk, const void* __restrict__ nq, \
    const void* __restrict__ hs, const void* __restrict__ vb, const void* __restrict__ kb, \
    const void* __restrict__ mask, void* __restrict__ out, \
    float eps_v, float eps_q, float eps_k, float scale, \
    u32 rows, u32 hc, u32 hidden, u32 flags, u32 out_cs

#define HY4_FAST_THREADS 384
#define HY4_FAST_MIN_BLK 2
#define HY4_GEN_THREADS 256
#define HY4_GEN_MIN_BLK 3

extern "C" __global__ __launch_bounds__(HY4_FAST_THREADS, HY4_FAST_MIN_BLK)
void tessera_hy4_engram_bf16(HY4_ARGS) {
    hy4_run<true>(h, v, k, pg, nk, nq, hs, vb, kb, mask, out,
                  eps_v, eps_q, eps_k, scale, rows, hc, hidden, flags, out_cs);
}

extern "C" __global__ __launch_bounds__(HY4_GEN_THREADS, HY4_GEN_MIN_BLK)
void tessera_hy4_engram_generic(HY4_ARGS) {
    hy4_run<false>(h, v, k, pg, nk, nq, hs, vb, kb, mask, out,
                   eps_v, eps_q, eps_k, scale, rows, hc, hidden, flags, out_cs);
}

#undef HY4_ARGS
#endif
