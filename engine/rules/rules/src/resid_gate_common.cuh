// Shared CUDA helpers for fused RMSNorm and residual gate.

#pragma once

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

constexpr u32 F_HAS_INNER = 1u << 0;
constexpr u32 F_INNER_W   = 1u << 1;
constexpr u32 F_HAS_ADD   = 1u << 2;
constexpr u32 F_HAS_POST  = 1u << 3;
constexpr u32 F_POST_W    = 1u << 4;
constexpr u32 F_HAS_NEXT  = 1u << 5;
constexpr u32 F_NEXT_W    = 1u << 6;
constexpr u32 F_SAVE_X    = 1u << 7;

constexpr u32 B_A    = 1u << 8;
constexpr u32 B_B    = 1u << 9;
constexpr u32 B_R    = 1u << 10;
constexpr u32 B_WI   = 1u << 11;
constexpr u32 B_WP   = 1u << 12;
constexpr u32 B_G    = 1u << 13;
constexpr u32 B_WN   = 1u << 14;
constexpr u32 B_OUT  = 1u << 15;
constexpr u32 B_OUTX = 1u << 16;

TESSERA_FN float rgn_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

#if !defined(RGN_FAST_MATH)
#define RGN_FAST_MATH 1
#endif

// Single-exp branchless residual gate blend for four channels.
TESSERA_FN float4 rgn_blend4(float4 br, float4 rv, float4 gv) {
    auto blend = [](float branch, float resid, float w) {
#if RGN_FAST_MATH
        float e = __expf(-0.5f * fabsf(w));
        float e2 = e * e;
        float d = __frcp_rn(1.0f + e2);
        bool pos = w >= 0.0f;
        float b = pos ? d : (e2 * d);
        float t = d * (1.0f + b);
        float r = (pos ? e : 1.0f) * (t * rsqrtf(t));
#else
        float e = expf(-0.5f * fabsf(w));
        float e2 = e * e;
        float d = 1.0f / (1.0f + e2);
        bool pos = w >= 0.0f;
        float b = pos ? d : (e2 * d);
        float r = (pos ? e : 1.0f) * sqrtf(d * (1.0f + b));
#endif
        return fmaf(branch, b, resid * r);
    };
    return make_float4(
        blend(br.x, rv.x, gv.x), blend(br.y, rv.y, gv.y),
        blend(br.z, rv.z, gv.z), blend(br.w, rv.w, gv.w));
}

TESSERA_FN float rgn_sq4(float4 v) {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

TESSERA_FN float4 rgn_scale4(float4 v, float inv, bool weighted, float4 g) {
    float4 o = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    if (weighted) {
        o.x *= g.x;
        o.y *= g.y;
        o.z *= g.z;
        o.w *= g.w;
    }
    return o;
}

TESSERA_FN uint4 rgn_ldg_u4(const void* p) {
    uint4 r;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p));
    return r;
}

TESSERA_FN float4 rgn_ldg_f4(const void* p) {
    float4 r;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(p));
    return r;
}

TESSERA_FN float4 rgn_unpack4(u32 w0, u32 w1) {
    return make_float4(
        __uint_as_float(w0 << 16u), __uint_as_float(w0 & 0xFFFF0000u),
        __uint_as_float(w1 << 16u), __uint_as_float(w1 & 0xFFFF0000u));
}

#ifndef RGN_STREAM
#define RGN_STREAM 0
#endif

template <bool MIX>
TESSERA_FN void rgn_ld8(const u8* p, u64 elem_off, bool bf16, float4& a, float4& b) {
    if constexpr (MIX) {
        if (bf16) {
            const uint4* qp = reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(p) + elem_off);
            uint4 pk = RGN_STREAM ? __ldcs(qp) : *qp;
            a = rgn_unpack4(pk.x, pk.y);
            b = rgn_unpack4(pk.z, pk.w);
            return;
        }
    }
    (void)bf16;
    const float4* fp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + elem_off);
    a = RGN_STREAM ? __ldcs(fp) : fp[0];
    b = RGN_STREAM ? __ldcs(fp + 1u) : fp[1];
}

template <bool MIX>
TESSERA_FN void rgn_ldg8(const u8* p, u64 elem_off, bool bf16, float4& a, float4& b) {
    if constexpr (MIX) {
        if (bf16) {
            uint4 pk = rgn_ldg_u4(reinterpret_cast<const u16*>(p) + elem_off);
            a = rgn_unpack4(pk.x, pk.y);
            b = rgn_unpack4(pk.z, pk.w);
            return;
        }
    }
    (void)bf16;
    const float* fp = reinterpret_cast<const float*>(p) + elem_off;
    a = rgn_ldg_f4(fp);
    b = rgn_ldg_f4(fp + 4u);
}

template <bool MIX>
TESSERA_FN void rgn_st8(u8* p, u64 elem_off, float4 a, float4 b, bool bf16) {
    if constexpr (MIX) {
        if (bf16) {
            uint4 pk = make_uint4(
                prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
                prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
            *reinterpret_cast<uint4*>(reinterpret_cast<u16*>(p) + elem_off) = pk;
            return;
        }
    }
    (void)bf16;
    float4* fp = reinterpret_cast<float4*>(reinterpret_cast<float*>(p) + elem_off);
    fp[0] = a;
    fp[1] = b;
}

// IO_MODE: 0 F32, 1 BF16/F32, 2 dynamic.
template <u32 IO_MODE>
TESSERA_FN void rgn_ld8_act(const u8* p, u64 elem_off, u32 flags, u32 bit, float4& a, float4& b) {
    if constexpr (IO_MODE == 1u) {
        (void)flags; (void)bit;
        const uint4* qp = reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(p) + elem_off);
        uint4 pk = RGN_STREAM ? __ldcs(qp) : *qp;
        a = rgn_unpack4(pk.x, pk.y);
        b = rgn_unpack4(pk.z, pk.w);
    } else if constexpr (IO_MODE == 0u) {
        (void)flags; (void)bit;
        const float4* fp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + elem_off);
        a = RGN_STREAM ? __ldcs(fp) : fp[0];
        b = RGN_STREAM ? __ldcs(fp + 1u) : fp[1];
    } else {
        rgn_ld8<true>(p, elem_off, (flags & bit) != 0u, a, b);
    }
}

template <u32 IO_MODE>
TESSERA_FN void rgn_ldg8_wt(const u8* p, u64 elem_off, u32 flags, u32 bit, float4& a, float4& b) {
    if constexpr (IO_MODE == 0u || IO_MODE == 1u) {
        (void)flags; (void)bit;
        const float* fp = reinterpret_cast<const float*>(p) + elem_off;
        a = rgn_ldg_f4(fp);
        b = rgn_ldg_f4(fp + 4u);
    } else {
        rgn_ldg8<true>(p, elem_off, (flags & bit) != 0u, a, b);
    }
}

template <u32 IO_MODE>
TESSERA_FN void rgn_st8_act(u8* p, u64 elem_off, float4 a, float4 b, u32 flags, u32 bit) {
    if constexpr (IO_MODE == 1u) {
        (void)flags; (void)bit;
        uint4 pk = make_uint4(
            prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
            prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
        *reinterpret_cast<uint4*>(reinterpret_cast<u16*>(p) + elem_off) = pk;
    } else if constexpr (IO_MODE == 0u) {
        (void)flags; (void)bit;
        float4* fp = reinterpret_cast<float4*>(reinterpret_cast<float*>(p) + elem_off);
        fp[0] = a;
        fp[1] = b;
    } else {
        rgn_st8<true>(p, elem_off, a, b, (flags & bit) != 0u);
    }
}

}  // namespace

#endif  // TESSERA_CUDA
