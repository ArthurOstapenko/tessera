// Direct local-rank copies overlapped with RDMA wait.

namespace arx {

using namespace tessera;

enum class Wire { F32, Bf16, Fp8 };

template <bool LOCAL_BF16>
struct Local {
    using type = float;
    static constexpr u64 BYTES = 4ull;
};

template <>
struct Local<true> {
    using type = u16;
    static constexpr u64 BYTES = 2ull;
};

constexpr u64 SEND_BYTES = 64ull << 20;
constexpr u64 FAULT_BIT = 1ull << 63;
constexpr u64 ONE_PIECE_SLICE = 256ull << 10;
constexpr u64 FLAG_STRIDE = 32;
constexpr u32 RING_CAP = 64;

constexpr u64 MODE_FULL = 0;
constexpr u64 MODE_GATHER = 2;
constexpr u64 MODE_SCATTER_PIECE = 3;
constexpr u64 MODE_GATHER_PIECE = 4;
constexpr u64 MODE_FULL_SINGLE = 5;
constexpr u64 MODE_RS_RING_HOP1 = 6;
constexpr u64 MODE_RS_RING_HOP2 = 7;
constexpr u64 MODE_DIRECT_FULL = 8;
constexpr u32 LANES_SINGLE_BIT = 1u << 16;
constexpr u64 TAIL_TAG = 0x7FF5D1A900000000ull;

constexpr u64 DIRECT_OFF = 2ull * SEND_BYTES;
constexpr u64 DIRECT_SLOTS = 3ull;
constexpr u64 DIRECT_SLOT_BYTES = 256ull << 10;

// State slots: 0..4=core, 4..9=Timing, 9=direct_seq, 10=fault.
constexpr u32 ST_SEQ = 0;
constexpr u32 ST_GO = 1;
constexpr u32 ST_PUB = 2;
constexpr u32 ST_WORK = 3;
constexpr u32 ST_TIMING = 4;
constexpr u32 ST_DIRECT_SEQ = 9;
constexpr u32 ST_FAULT = 10;

// Block counters: RS stage (0..16), AG publish (16..32), one-shot, finish.
constexpr u32 BLK_ONE = 32;
constexpr u32 BLK_DONE = 33;
constexpr u32 BLK_HOP2 = 34;

struct work {
    u64 op;
    u64 seq;
    u64 piece;
    u64 slice;
    u64 lo;
    u64 hi;
    u64 tag;
};

struct ctl {
    u64 seq;
    u64 bytes[2];
    u64 mode[2];
    u64 stop;
    u64 done;
    u64 err;
    u64 gpu_err;
    u64 direct_ack;
    u64 pad0;
    u64 quiesced;
    u64 pad[4];
    work ring[RING_CAP];
};

TESSERA_FN u64 flag_of(u64 seq, u32 piece) {
    return seq * FLAG_STRIDE + u64(piece) + 1ull;
}

// True for aligned direct-stage slots matching wire form.
template <Wire W, bool LOCAL_BF16>
TESSERA_FN bool is_direct_send(u64 send_p, u64 from_p, u64 bytes) {
    u64 db = send_p + DIRECT_OFF;
    return ((LOCAL_BF16 && W == Wire::Bf16) || (!LOCAL_BF16 && W == Wire::F32)) && from_p >= db &&
           from_p < db + DIRECT_SLOTS * DIRECT_SLOT_BYTES &&
           ((from_p - db) & (DIRECT_SLOT_BYTES - 1ull)) == 0ull &&
           bytes <= DIRECT_SLOT_BYTES;
}

// True when two byte ranges have no overlap.
TESSERA_FN bool ranges_disjoint(u64 a, u64 a_len, u64 b, u64 b_len) {
    return (a <= b && a_len <= b - a) || (b <= a && b_len <= a - b);
}

TESSERA_FN uint4 pack_bf16x8(float4 a, float4 b);
TESSERA_FN uint2 pack_bf16x4(float4 v);
TESSERA_FN void unpack_bf16x8(uint4 pk, float4& a, float4& b);
TESSERA_FN void load_f32x16(const float* src, u64 blk, bool aligned, float4& v0, float4& v1,
                            float4& v2, float4& v3);
TESSERA_FN void store_f32x16(float* dst, u64 blk, bool aligned, float4 v0, float4 v1, float4 v2,
                             float4 v3);
TESSERA_FN void load_bf16x16(const u16* src, u64 blk, bool aligned, float4& v0, float4& v1,
                             float4& v2, float4& v3);
TESSERA_FN void store_bf16x16(u16* dst, u64 blk, bool aligned, float4 v0, float4 v1, float4 v2,
                              float4 v3);
TESSERA_FN prim::Fp8Blk pack_fp8_16(float4 v0, float4 v1, float4 v2, float4 v3);

template <bool LOCAL_BF16>
TESSERA_FN void load_local16(const typename Local<LOCAL_BF16>::type* src, u64 blk, bool aligned,
                             float4& v0, float4& v1, float4& v2, float4& v3) {
    if constexpr (LOCAL_BF16) {
        load_bf16x16(src, blk, aligned, v0, v1, v2, v3);
    } else {
        load_f32x16(src, blk, aligned, v0, v1, v2, v3);
    }
}

template <bool LOCAL_BF16>
TESSERA_FN void store_local16(typename Local<LOCAL_BF16>::type* dst, u64 blk, bool aligned,
                              float4 v0, float4 v1, float4 v2, float4 v3) {
    if constexpr (LOCAL_BF16) {
        store_bf16x16(dst, blk, aligned, v0, v1, v2, v3);
    } else {
        store_f32x16(dst, blk, aligned, v0, v1, v2, v3);
    }
}

template <bool LOCAL_BF16>
TESSERA_FN void store_bf16_vec(typename Local<LOCAL_BF16>::type* dst_r, u32 j, uint4 pk, bool al) {
    if constexpr (LOCAL_BF16) {
        if (al) {
            reinterpret_cast<uint4*>(dst_r)[j] = pk;
        } else {
            u32 w[4] = {pk.x, pk.y, pk.z, pk.w};
            u16* d = dst_r + u64(j) * 8ull;
            for (int k = 0; k < 4; k++) { d[k * 2] = u16(w[k]); d[k * 2 + 1] = u16(w[k] >> 16); }
        }
    } else {
        float4 a, b;
        unpack_bf16x8(pk, a, b);
        if (al) {
            reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull] = a;
            reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull + 1ull] = b;
        } else {
            float* d = dst_r + u64(j) * 8ull;
            d[0] = a.x; d[1] = a.y; d[2] = a.z; d[3] = a.w;
            d[4] = b.x; d[5] = b.y; d[6] = b.z; d[7] = b.w;
        }
    }
}

template <bool LOCAL_BF16>
TESSERA_FN void store_f32_vec(typename Local<LOCAL_BF16>::type* dst_r, u32 j, float4 v, bool al) {
    if constexpr (LOCAL_BF16) {
        uint2 pk = pack_bf16x4(v);
        if (al) {
            reinterpret_cast<uint2*>(dst_r)[j] = pk;
        } else {
            u16* d = dst_r + u64(j) * 4ull;
            d[0] = u16(pk.x); d[1] = u16(pk.x >> 16); d[2] = u16(pk.y); d[3] = u16(pk.y >> 16);
        }
    } else if (al) {
        reinterpret_cast<float4*>(dst_r)[j] = v;
    } else {
        float* d = dst_r + u64(j) * 4ull;
        d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
    }
}

// Copies local rank data directly with wire rounding.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void copy_self_one(const typename Local<LOCAL_BF16>::type* src_r,
                              typename Local<LOCAL_BF16>::type* dst_r, u32 n, bool src_aligned,
                              bool dst_aligned) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    if constexpr (W == Wire::Fp8) {
        u32 n_chunks = n >> 10;
        u32 n_blks = n_chunks << 6;
        for (u32 j = tid; j < n_blks; j += stride) {
            float4 v0, v1, v2, v3;
            load_local16<LOCAL_BF16>(src_r, j, src_aligned, v0, v1, v2, v3);
            prim::unpack_fp8_blk(pack_fp8_16(v0, v1, v2, v3), v0, v1, v2, v3);
            store_local16<LOCAL_BF16>(dst_r, j, dst_aligned, v0, v1, v2, v3);
        }
        u32 base = n_chunks << 10;
        for (u32 i = tid; i < n - base; i += stride) dst_r[base + i] = src_r[base + i];
    } else if constexpr (LOCAL_BF16) {
        u32 v8 = (src_aligned && dst_aligned) ? (n >> 3) : 0u;
        for (u32 j = tid; j < v8; j += stride) {
            reinterpret_cast<uint4*>(dst_r)[j] = reinterpret_cast<const uint4*>(src_r)[j];
        }
        for (u32 i = (v8 << 3) + tid; i < n; i += stride) dst_r[i] = src_r[i];
    } else if constexpr (W == Wire::Bf16) {
        u32 v8 = (src_aligned && dst_aligned) ? (n >> 3) : 0u;
        for (u32 j = tid; j < v8; j += stride) {
            float4 a = reinterpret_cast<const float4*>(src_r)[u64(j) * 2ull];
            float4 b = reinterpret_cast<const float4*>(src_r)[u64(j) * 2ull + 1ull];
            unpack_bf16x8(pack_bf16x8(a, b), a, b);
            reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull] = a;
            reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull + 1ull] = b;
        }
        for (u32 i = (v8 << 3) + tid; i < n; i += stride) {
            dst_r[i] = prim::from_bits(u32(prim::to_bf16(src_r[i])) << 16);
        }
    } else {
        u32 v4 = (src_aligned && dst_aligned) ? (n >> 2) : 0u;
        for (u32 j = tid; j < v4; j += stride) {
            reinterpret_cast<float4*>(dst_r)[j] = reinterpret_cast<const float4*>(src_r)[j];
        }
        for (u32 i = (v4 << 2) + tid; i < n; i += stride) dst_r[i] = src_r[i];
    }
}

// Copies local rank columns directly for row-major all-gather.
template <bool LOCAL_BF16 = false>
TESSERA_FN void copy_self_rows(const typename Local<LOCAL_BF16>::type* src,
                               typename Local<LOCAL_BF16>::type* out, u32 rows, u32 width, u32 me,
                               u32 nr) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u32 cols = width * nr;
    u32 mask = LOCAL_BF16 ? 7u : 3u;
    bool aligned = (width & mask) == 0u && (reinterpret_cast<u64>(src) & 15ull) == 0ull &&
                   (reinterpret_cast<u64>(out) & 15ull) == 0ull;
    if (aligned) {
        u32 shift = LOCAL_BF16 ? 3u : 2u;
        u32 wv = width >> shift;
        u32 totv = rows * wv;
        for (u32 q = tid; q < totv; q += stride) {
            u32 row = q / wv;
            u32 cv = q - row * wv;
            u64 s_off = u64(row) * width + (u64(cv) << shift);
            u64 d_off = u64(row) * cols + u64(me) * width + (u64(cv) << shift);
            if constexpr (LOCAL_BF16) {
                *reinterpret_cast<uint4*>(out + d_off) =
                    *reinterpret_cast<const uint4*>(src + s_off);
            } else {
                *reinterpret_cast<float4*>(out + d_off) =
                    *reinterpret_cast<const float4*>(src + s_off);
            }
        }
    } else {
        u32 tot = rows * width;
        for (u32 i = tid; i < tot; i += stride) {
            u32 row = i / width;
            u32 j = i - row * width;
            out[u64(row) * cols + u64(me) * width + j] = src[i];
        }
    }
}

}  // namespace arx
