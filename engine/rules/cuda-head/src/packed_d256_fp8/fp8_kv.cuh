// MXFP8 codes and the K and V pack tiles.
#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
using namespace tessera;
namespace {

TESSERA_FN u32 fp8_e4m3x2(float lo, float hi) {
    u16 out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
}

TESSERA_FN u32 fp8_pack4(float a, float b, float c, float d) {
    return fp8_e4m3x2(a, b) | (fp8_e4m3x2(c, d) << 16u);
}

TESSERA_FN float fp8_warp_max(float v) {
#pragma unroll
    for (u32 sh = 16u; sh > 0u; sh >>= 1u) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, sh));
    }
    return v;
}

TESSERA_FN u32 fp8_pack_warp_bytes(float v, float inv, u32 lane) {
    u32 b = fp8_e4m3x2(v * inv, 0.0f) & 0xffu;
    b |= (__shfl_down_sync(0xffffffffu, b, 1) & 0xffu) << 8u;
    b |= (__shfl_down_sync(0xffffffffu, b, 8) & 0xffffu) << 16u;
    u32 wi = lane & 7u;
    u32 src = ((wi >> 2u) << 4u) | ((wi & 3u) << 1u);
    return __shfl_sync(0xffffffffu, b, src);
}

// One K and V tile in the pack.
struct Fp8KvTile {
    u32 n_tiles, m_pad, k0;
    // Bytes before Q: K, V and their scales.
    u64 kv_bytes;
    u8* k;
    u8* v;
    uint2* ksc;
    u32* vsc;
};

TESSERA_FN Fp8KvTile fp8_kv_tile(u8* out, u32 m, u32 kv_heads, u32 hkv, u32 tile) {
    Fp8KvTile t;
    t.n_tiles = (m + 63u) >> 6u;
    t.m_pad = t.n_tiles << 6u;
    t.k0 = tile << 6u;
    u64 plane = u64(kv_heads) * u64(t.m_pad) * 256ull;
    u64 ksc_bytes = u64(kv_heads) * u64(t.m_pad) * 8ull;
    t.kv_bytes = 2ull * plane + ksc_bytes + u64(kv_heads) * u64(t.n_tiles) * 512ull;
    u64 vt = u64(hkv) * u64(t.n_tiles) + u64(tile);
    t.k = out + (u64(hkv) * u64(t.m_pad) + u64(t.k0)) * 256ull;
    t.v = out + plane + vt * 16384ull;
    t.ksc = reinterpret_cast<uint2*>(out + 2ull * plane) + u64(hkv) * u64(t.m_pad) + u64(t.k0);
    t.vsc = reinterpret_cast<u32*>(out + 2ull * plane + ksc_bytes) + vt * 128ull;
    return t;
}

// Stores eight bf16 V values of row `r`, swizzled.
TESSERA_FN void fp8_stage_v(u32 (&v2)[64][128], u32 r, uint4 h, u32 lane) {
    u32 c2 = lane << 2u;
    u32 sw = r & 31u;
    v2[r][c2 ^ sw] = h.x;
    v2[r][(c2 + 1u) ^ sw] = h.y;
    v2[r][(c2 + 2u) ^ sw] = h.z;
    v2[r][(c2 + 3u) ^ sw] = h.w;
}

// Transposed MXFP8 codes and scales of the staged V tile.
TESSERA_FN void fp8_pack_v(const u32 (&v2)[64][128], const Fp8KvTile& t, u32 warp, u32 lane) {
    u32 c2_base = warp * 32u;
#pragma unroll 2
    for (u32 step = 0u; step < 32u; step++) {
        u32 c2 = c2_base + step;
        u32 p0 = v2[lane][c2 ^ lane];
        u32 p1 = v2[lane + 32u][c2 ^ lane];
        float v0_lo = __uint_as_float(p0 << 16u);
        float v0_hi = __uint_as_float(p0 & 0xffff0000u);
        float v1_lo = __uint_as_float(p1 << 16u);
        float v1_hi = __uint_as_float(p1 & 0xffff0000u);

        float inv0_lo = 1.0f, inv1_lo = 1.0f, inv0_hi = 1.0f, inv1_hi = 1.0f;
        u32 sc0_lo = mma::mx_scale(fp8_warp_max(fabsf(v0_lo)), inv0_lo);
        u32 sc1_lo = mma::mx_scale(fp8_warp_max(fabsf(v1_lo)), inv1_lo);
        u32 sc0_hi = mma::mx_scale(fp8_warp_max(fabsf(v0_hi)), inv0_hi);
        u32 sc1_hi = mma::mx_scale(fp8_warp_max(fabsf(v1_hi)), inv1_hi);

        u32 w0_lo = fp8_pack_warp_bytes(v0_lo, inv0_lo, lane);
        u32 w1_lo = fp8_pack_warp_bytes(v1_lo, inv1_lo, lane);
        u32 w0_hi = fp8_pack_warp_bytes(v0_hi, inv0_hi, lane);
        u32 w1_hi = fp8_pack_warp_bytes(v1_hi, inv1_hi, lane);

        u32 quad = lane >> 3u;
        u32 out_w = (quad == 0u) ? w0_lo : ((quad == 1u) ? w1_lo : ((quad == 2u) ? w0_hi : w1_hi));
        *reinterpret_cast<u32*>(t.v + u64(c2) * 128ull + u64(lane << 2u)) = out_w;
        if (lane == 0u) {
            t.vsc[c2] = sc0_lo | (sc1_lo << 8u) | (sc0_hi << 16u) | (sc1_hi << 24u);
        }
    }
}

}  // namespace
#endif
