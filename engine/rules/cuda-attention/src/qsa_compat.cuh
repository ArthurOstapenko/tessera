// Portable CUDA/HIP helpers for QSA kernels.

#if defined(TESSERA_HIP)
using namespace tessera;

static __device__ __forceinline__ u64 kv_row_tier(
    const u32* pt, u32 slot, u32 pos, u32 ctx, u32 sh, bool& is_host) {
    if (sh == 0u || sh == 32u) {
        is_host = false;
        return (sh == 0u) ? (u64(slot) * ctx + pos) : (u64(slot) * ctx + (pos % ctx));
    }
    u32 e = pt[u64(slot) * ctx + (pos >> sh)];
    is_host = (e >> 30) != 0u;
    return (u64(e & 0x3FFFFFFFu) << sh) | u64(pos & ((1u << sh) - 1u));
}

#define qsa_fshl(lo, hi, sh) (((hi) << (sh)) | ((lo) >> (32u - (sh))))
#define qsa_shfl(v, l) __shfl((v), int(l))
#define qsa_shfl_xor(v, o) __shfl_xor((v), int(o))
#define qsa_shfl_down(v, o) __shfl_down((v), int(o))
#define qsa_ballot(p) u32(__ballot(p))
#else
#define qsa_fshl(lo, hi, sh) __funnelshift_l((lo), (hi), (sh))
#define qsa_shfl(v, l) __shfl_sync(0xFFFFFFFFu, (v), (l))
#define qsa_shfl_xor(v, o) __shfl_xor_sync(0xFFFFFFFFu, (v), (o))
#define qsa_shfl_down(v, o) __shfl_down_sync(0xFFFFFFFFu, (v), (o))
#define qsa_ballot(p) __ballot_sync(0xFFFFFFFFu, (p))
#endif
