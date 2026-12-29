// Shared CUDA helpers for Engram gating kernels.
#pragma once

#if defined(TESSERA_CUDA)

namespace {

using namespace tessera;

TESSERA_FN float eng_ld(const void* p, u64 idx, u32 bf16) {
    if (bf16 != 0u) return prim::from_bf16(static_cast<const u16*>(p)[idx]);
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN void eng_st(void* p, u64 idx, float v, u32 bf16) {
    if (bf16 != 0u) static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

TESSERA_FN float eng_warp_sum(float v) {
#pragma unroll
    for (u32 m = 16u; m > 0u; m >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

TESSERA_FN float eng_gate_val(
    float sh, float sk, float dt, u32 hidden, float eps_q, float eps_k, float scale, float mask_v) {
    float inv_d = 1.0f / static_cast<float>(hidden);
    float rh = rsqrtf(sh * inv_d + eps_q);
    float rk = rsqrtf(sk * inv_d + eps_k);
    float val = ((dt * inv_d) * rh) * rk * scale;
    float mag = fmaxf(fabsf(val), 1e-6f);
    float sg = (val > 0.0f) ? sqrtf(mag) : ((val < 0.0f) ? -sqrtf(mag) : 0.0f);
    return (1.0f / (1.0f + expf(-sg))) * mask_v;
}

template <u32 NW>
TESSERA_FN float eng_block_rsqrt(
    float sm[3][NW], float& sm_out, float sv, u32 warp, u32 lane, u32 hidden, float eps) {
    sv = eng_warp_sum(sv);
    if (lane == 0u) sm[0][warp] = sv;
    prim::block_sync();
    if (warp == 0u) {
        float bsv = eng_warp_sum((lane < NW) ? sm[0][lane] : 0.0f);
        if (lane == 0u) sm_out = rsqrtf(bsv / static_cast<float>(hidden) + eps);
    }
    prim::block_sync();
    return sm_out;
}

template <u32 NW>
TESSERA_FN float eng_block_gate(
    float sm[3][NW], float& sm_gate, float sh, float sk, float dt, u32 warp, u32 lane,
    u32 hidden, float eps_q, float eps_k, float scale, float mask_v) {
    sh = eng_warp_sum(sh);
    sk = eng_warp_sum(sk);
    dt = eng_warp_sum(dt);
    if (lane == 0u) {
        sm[0][warp] = sh;
        sm[1][warp] = sk;
        sm[2][warp] = dt;
    }
    prim::block_sync();
    if (warp == 0u) {
        float bsh = eng_warp_sum((lane < NW) ? sm[0][lane] : 0.0f);
        float bsk = eng_warp_sum((lane < NW) ? sm[1][lane] : 0.0f);
        float bdt = eng_warp_sum((lane < NW) ? sm[2][lane] : 0.0f);
        if (lane == 0u) sm_gate = eng_gate_val(bsh, bsk, bdt, hidden, eps_q, eps_k, scale, mask_v);
    }
    prim::block_sync();
    return sm_gate;
}

TESSERA_FN void eng_unpack2(u32 p, float& a, float& b) {
    a = __uint_as_float((p & 0xFFFFu) << 16u);
    b = __uint_as_float(p & 0xFFFF0000u);
}

TESSERA_FN u32 eng_pack2(float a, float b) {
    return u32(prim::to_bf16(a)) | (u32(prim::to_bf16(b)) << 16u);
}

TESSERA_FN void eng_ld_w4(const void* p, u64 off, u32 bf16, float w[4]) {
    if (bf16 != 0u) {
        uint2 q = __ldg(reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + off));
        eng_unpack2(q.x, w[0], w[1]);
        eng_unpack2(q.y, w[2], w[3]);
    } else {
        float4 a = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(p) + off));
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
    }
}

TESSERA_FN void eng_ld_w8(const void* p, u64 off, u32 bf16, float w[8]) {
    eng_ld_w4(p, off, bf16, w);
    eng_ld_w4(p, off + 4ull, bf16, w + 4);
}

TESSERA_FN void eng_st8_bf16(u16* dst, const u32 os[4], bool stream) {
    if (stream) {
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst), "r"(os[0]), "r"(os[1]), "r"(os[2]), "r"(os[3])
                     : "memory");
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(os[0], os[1], os[2], os[3]);
    }
}

}  // namespace
#endif
