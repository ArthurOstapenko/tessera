// Boot-time EXLR8 trellis to FP4 shadow unpacker kernels.

#define FP4S_THREADS 256u
#define FP4S_MCG 0xCBAC1FEDu
#define FP4S_PMCG2 0xBCA14C51u
#define FP4S_MUL1 0x83DCD12Du
#define FP4S_PMUL1X_1 0x13755EC1u
#define FP4S_PMUL1X_2 0xF8D9B559u
#define FP4S_INV_SQRT128 0.08838834764831844f

namespace {

static __device__ __forceinline__ float fp4s_from_f16(unsigned short h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

static __device__ __forceinline__ float fp4s_round_f16(float x) {
    unsigned short h;
    float r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

static __device__ __forceinline__ unsigned char fp4s_to_e4m3(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned int sign = (bits >> 24u) & 0x80u;
    unsigned int ab = bits & 0x7FFFFFFFu;
    if (ab > 0x7F800000u) return static_cast<unsigned char>(sign | 0x7Fu);
    if (ab >= 0x43E00000u) return static_cast<unsigned char>(sign | 0x7Eu);
    if (ab >= 0x3C800000u) {
        unsigned int rem = ab & 0xFFFFFu;
        unsigned int man = (ab >> 20u) & 7u;
        unsigned int rne = (rem > 0x80000u || (rem == 0x80000u && (man & 1u) != 0u)) ? 1u : 0u;
        unsigned int code = (((ab >> 23u) - 120u) << 3u) + man + rne;
        if (code > 0x7Eu) code = 0x7Eu;
        return static_cast<unsigned char>(sign | code);
    }
    unsigned int sub = __float2uint_rn(fabsf(x) * 512.0f);
    return static_cast<unsigned char>(sign | sub);
}

static __device__ __forceinline__ float fp4s_from_e4m3(unsigned char c) {
    unsigned int u = static_cast<unsigned int>(c);
    unsigned int sign = (u & 0x80u) << 24u;
    unsigned int mag = u & 0x7Fu;
    if (mag == 0u) return __uint_as_float(sign);
    if (mag < 8u) {
        float v = static_cast<float>(mag) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    unsigned int bits = sign | (((mag >> 3u) + 120u) << 23u) | ((mag & 7u) << 20u);
    return __uint_as_float(bits);
}

static __device__ __forceinline__ float fp4s_round_e4m3(float x) {
    return fp4s_from_e4m3(fp4s_to_e4m3(x));
}

static __device__ __forceinline__ unsigned char fp4s_to_e8m0(float x) {
    unsigned int ab = __float_as_uint(x) & 0x7FFFFFFFu;
    if (ab > 0x7F800000u) return 0xFFu;
    int exp = static_cast<int>(ab >> 23u);
    int up = exp + ((ab & 0x7FFFFFu) != 0u ? 1 : 0);
    if (up < 0) up = 0;
    if (up > 254) up = 254;
    return static_cast<unsigned char>(up);
}

static __device__ __forceinline__ unsigned int fp4s_to_e2m1(float x) {
    unsigned int s = (__float_as_uint(x) >> 28u) & 8u;
    float a = fabsf(x);
    unsigned int m;
    if (a <= 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a <= 2.5f) m = 4u;
    else if (a < 3.5f) m = 5u;
    else if (a <= 5.0f) m = 6u;
    else m = 7u;
    return s | m;
}

static __device__ __forceinline__ float fp4s_code_weight(
    unsigned int book, unsigned int state, unsigned int sub) {
    float mul1_sc = fp4s_from_f16(0x1EEEu);
    float mul1_off = fp4s_from_f16(0xC931u);
    if (book == 3u) {
        unsigned int w = state & 0xFFFFFu;
        unsigned int x = w * FP4S_PMUL1X_1;
        unsigned int y = w * FP4S_PMUL1X_2;
        unsigned int a = sub ? (x >> 16u) : x;
        unsigned int b = sub ? y : (y >> 16u);
        unsigned int s = (a & 0xFFu) + ((a >> 8u) & 0xFFu) + (b & 0xFFu) + ((b >> 8u) & 0xFFu);
        return (static_cast<float>(s) - 510.0f) * mul1_sc;
    }
    if (book == 5u) {
        unsigned int z = (state & 0xFFFFu) * FP4S_MUL1;
        unsigned int s = (z & 0xFFu) + ((z >> 8u) & 0xFFu) + ((z >> 16u) & 0xFFu) + (z >> 24u);
        return (static_cast<float>(s) - 510.0f) * mul1_sc;
    }
    if (book == 4u) {
        unsigned int w = state & 0xFFFFFu;
        unsigned int x = w * FP4S_PMUL1X_1;
        unsigned int y = w * FP4S_PMUL1X_2;
        unsigned int lo = sub ? y : x;
        unsigned int hi = sub ? (x >> 16u) : (y >> 16u);
        unsigned int s = (lo & 0xFFu) + ((lo >> 8u) & 0xFFu) + (hi & 0xFFu) + ((hi >> 8u) & 0xFFu);
        return fp4s_round_e4m3(fp4s_round_f16(static_cast<float>(1024u + s) * mul1_sc + mul1_off));
    }
    if (book == 2u) {
        unsigned int w = state & 0xFFFFFu;
        unsigned int x = ((w * FP4S_MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        unsigned int y = ((w * FP4S_PMCG2) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        float lo = fp4s_from_f16(static_cast<unsigned short>(sub ? (x >> 16u) : x));
        float hi = fp4s_from_f16(static_cast<unsigned short>(sub ? y : (y >> 16u)));
        return fp4s_round_e4m3(fp4s_round_f16(lo + hi));
    }
    if (book == 1u) {
        unsigned int z = (state & 0xFFFFu) * FP4S_MUL1;
        unsigned int s = (z & 0xFFu) + ((z >> 8u) & 0xFFu) + ((z >> 16u) & 0xFFu) + (z >> 24u);
        return fp4s_round_e4m3(fp4s_round_f16(static_cast<float>(1024u + s) * mul1_sc + mul1_off));
    }
    if (book == 6u) {
        unsigned long long x = static_cast<unsigned long long>(state & 0xFFFFFu) << 12u;
        unsigned int m = (sub >= 2u) ? FP4S_PMUL1X_2 : FP4S_PMUL1X_1;
        unsigned int w = static_cast<unsigned int>((x * static_cast<unsigned long long>(m)) >> 32u);
        unsigned int b = (sub & 1u) ? ((w >> 8u) & 0x3Fu) : (w & 0x3Fu);
        unsigned int s = (b & 0x09u) + ((b >> 1u) & 0x09u) + ((b >> 2u) & 0x09u);
        unsigned int c = (s + (s >> 3u)) & 0x07u;
        return static_cast<float>(c) - 3.0f;
    }
    unsigned int x = (((state & 0xFFFFu) * FP4S_MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    float lo = fp4s_from_f16(static_cast<unsigned short>(x));
    float hi = fp4s_from_f16(static_cast<unsigned short>(x >> 16u));
    return fp4s_round_e4m3(fp4s_round_f16(lo + hi));
}

static __device__ __forceinline__ unsigned int fp4s_slot(unsigned int r, unsigned int c) {
    return 8u * (4u * (c & 7u) + ((r & 7u) >> 1u)) + ((c >= 8u) ? 4u : 0u)
        + ((r >= 8u) ? 2u : 0u) + (r & 1u);
}

static __device__ __forceinline__ unsigned long long fp4s_local(
    unsigned int inp, unsigned int out, unsigned int side, unsigned int row, unsigned int col) {
    unsigned long long c = static_cast<unsigned long long>((col & 127u) >> 4u);
    if ((side & 0xFFFFu) == 2u) {
        return static_cast<unsigned long long>(row >> 7u) * static_cast<unsigned long long>(out >> 1u)
            + 64ull * static_cast<unsigned long long>(col >> 7u)
            + 8ull * static_cast<unsigned long long>((row & 127u) >> 4u) + c;
    }
    return static_cast<unsigned long long>(col >> 7u) * static_cast<unsigned long long>(inp >> 1u)
        + 8ull * static_cast<unsigned long long>(row >> 4u) + c;
}

static __device__ __forceinline__ unsigned int fp4s_sm_idx(unsigned int r, unsigned int c) {
    return (r << 7u) | (c ^ (r & 31u));
}

static __device__ __forceinline__ float fp4s_load_scale(
    const unsigned char* p, unsigned long long off, unsigned int mode) {
    if (mode == 2u) {
        return fp4s_from_f16(reinterpret_cast<const unsigned short*>(p)[off >> 7u]);
    }
    if (mode == 1u) {
        return fp4s_from_f16(reinterpret_cast<const unsigned short*>(p)[off]);
    }
    return reinterpret_cast<const float*>(p)[off];
}

static __device__ __forceinline__ float fp4s_load_sign(
    const unsigned char* p, unsigned int idx, unsigned int bf16) {
    if (bf16) {
        unsigned int h = reinterpret_cast<const unsigned short*>(p)[idx];
        return __uint_as_float(h << 16u);
    }
    return reinterpret_cast<const float*>(p)[idx];
}

static __device__ __forceinline__ void fp4s_wht128(float v[4], unsigned int lane) {
#pragma unroll
    for (unsigned int off = 1u; off < 32u; off <<= 1u) {
        bool hi = (lane & off) != 0u;
#pragma unroll
        for (unsigned int i = 0u; i < 4u; i++) {
            float o = __shfl_xor_sync(0xFFFFFFFFu, v[i], off);
            v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
    }
    float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
    v[0] = a0 + b0;
    v[1] = a0 - b0;
    v[2] = a1 + b1;
    v[3] = a1 - b1;
    a0 = v[0]; b0 = v[2]; a1 = v[1]; b1 = v[3];
    v[0] = (a0 + b0) * FP4S_INV_SQRT128;
    v[2] = (a0 - b0) * FP4S_INV_SQRT128;
    v[1] = (a1 + b1) * FP4S_INV_SQRT128;
    v[3] = (a1 - b1) * FP4S_INV_SQRT128;
}

// Decodes one 128x128 tile into swizzled FP32 shared memory.
static __device__ __forceinline__ void fp4s_decode_tile(
    float* sm, const unsigned char* w_ptr, const unsigned char* su_ptr,
    const unsigned char* sv_ptr, const unsigned char* sg_ptr, unsigned int e,
    unsigned int n0, unsigned int k0, unsigned int n, unsigned int k,
    unsigned int k4, unsigned int book, unsigned int flags) {
    const unsigned int* hdr = reinterpret_cast<const unsigned int*>(w_ptr);
    unsigned int inp = hdr[0];
    unsigned int out = hdr[1];
    unsigned int side = hdr[2];
    unsigned int k4_e = k4;
    unsigned long long exp_base;
    if (k4 != 0u) {
        exp_base = 16ull
            + static_cast<unsigned long long>(e)
                * ((static_cast<unsigned long long>(n) * k * k4_e) >> 5u);
    } else {
        unsigned int row_w = 6u + (e << 2u);
        exp_base = static_cast<unsigned long long>(hdr[row_w])
            | (static_cast<unsigned long long>(hdr[row_w + 1u]) << 32u);
        k4_e = hdr[row_w + 2u] << 2u;
    }
    unsigned int bits = (book == 2u || book == 3u || book == 4u || book == 6u) ? 20u : 16u;
    unsigned int grp = (book == 6u) ? 4u : ((book == 2u || book == 3u || book == 4u) ? 2u : 1u);
    unsigned int step = (k4_e * grp) >> 2u;
    unsigned int ring = k4_e << 6u;
    unsigned int nwords = k4_e << 1u;
    unsigned long long tile_bytes = static_cast<unsigned long long>(k4_e) << 3u;
    unsigned int tid = threadIdx.x;
    unsigned int rn = tid >> 4u;
    unsigned int rk = tid & 15u;
    unsigned int j = fp4s_slot(rk, rn);
    unsigned int s_bit = (step * (j / grp + 1u) + ring - bits) % ring;
    unsigned int q0 = (s_bit >> 5u) % nwords;
    unsigned int q1 = (q0 + 1u == nwords) ? 0u : (q0 + 1u);
    unsigned int sh = s_bit & 31u;
    unsigned int sub = (grp > 1u) ? (j % grp) : 0u;

    for (unsigned int t = 0u; t < 64u; t++) {
        unsigned int sn = t >> 3u;
        unsigned int sk = t & 7u;
        unsigned long long tidx =
            fp4s_local(inp, out, side, k0 + (sk << 4u), n0 + (sn << 4u));
        const unsigned int* tw =
            reinterpret_cast<const unsigned int*>(w_ptr + exp_base + tidx * tile_bytes);
        unsigned long long pair = (static_cast<unsigned long long>(tw[q0]) << 32u)
            | static_cast<unsigned long long>(tw[q1]);
        unsigned int state = static_cast<unsigned int>((pair << sh) >> 32u) >> (32u - bits);
        sm[fp4s_sm_idx((sn << 4u) + rn, (sk << 4u) + rk)] = fp4s_code_weight(book, state, sub);
    }
    __syncthreads();

    unsigned int has_rot = flags & 1u;
    unsigned int su_mode = (flags >> 1u) & 3u;
    unsigned int sv_mode = (flags >> 3u) & 3u;
    unsigned int sg_side = (flags >> 5u) & 3u;
    unsigned int sg_bf16 = (flags >> 7u) & 1u;
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;

    if (has_rot) {
        unsigned long long su_base = static_cast<unsigned long long>(e) * k + k0;
        float su_v[4];
#pragma unroll
        for (unsigned int i = 0u; i < 4u; i++) {
            unsigned int lk = lane + (i << 5u);
            float sc = fp4s_load_scale(su_ptr, su_base + lk, su_mode);
            if (sg_side == 1u) sc *= fp4s_load_sign(sg_ptr, k0 + lk, sg_bf16);
            su_v[i] = sc;
        }
        for (unsigned int r = warp; r < 128u; r += 8u) {
            float v[4];
#pragma unroll
            for (unsigned int i = 0u; i < 4u; i++) v[i] = sm[fp4s_sm_idx(r, lane + (i << 5u))];
            fp4s_wht128(v, lane);
#pragma unroll
            for (unsigned int i = 0u; i < 4u; i++) {
                sm[fp4s_sm_idx(r, lane + (i << 5u))] = v[i] * su_v[i];
            }
        }
        __syncthreads();

        unsigned long long sv_base = static_cast<unsigned long long>(e) * n + n0;
        float sv_v[4];
#pragma unroll
        for (unsigned int i = 0u; i < 4u; i++) {
            unsigned int ln = lane + (i << 5u);
            float sc = fp4s_load_scale(sv_ptr, sv_base + ln, sv_mode);
            if (sg_side == 2u) sc *= fp4s_load_sign(sg_ptr, n0 + ln, sg_bf16);
            sv_v[i] = sc;
        }
        for (unsigned int c = warp; c < 128u; c += 8u) {
            float v[4];
#pragma unroll
            for (unsigned int i = 0u; i < 4u; i++) v[i] = sm[fp4s_sm_idx(lane + (i << 5u), c)];
            fp4s_wht128(v, lane);
#pragma unroll
            for (unsigned int i = 0u; i < 4u; i++) {
                sm[fp4s_sm_idx(lane + (i << 5u), c)] = v[i] * sv_v[i];
            }
        }
        __syncthreads();
    } else if (sg_side != 0u) {
        for (unsigned int r = warp; r < 128u; r += 8u) {
            float rs = (sg_side == 2u) ? fp4s_load_sign(sg_ptr, n0 + r, sg_bf16) : 1.0f;
#pragma unroll
            for (unsigned int i = 0u; i < 4u; i++) {
                unsigned int lk = lane + (i << 5u);
                float cs = (sg_side == 1u) ? fp4s_load_sign(sg_ptr, k0 + lk, sg_bf16) : 1.0f;
                sm[fp4s_sm_idx(r, lk)] *= rs * cs;
            }
        }
        __syncthreads();
    }
}

}  // namespace

// Unpacks EXLR8 trellis experts into per-expert planar mxfp4p.
extern "C" __global__ __launch_bounds__(FP4S_THREADS, 1) void tessera_fp4_shadow_mx4(
    const unsigned char* __restrict__ w_ptr, const unsigned char* __restrict__ su_ptr,
    const unsigned char* __restrict__ sv_ptr, const unsigned char* __restrict__ sg_ptr,
    unsigned char* __restrict__ dst, unsigned int n, unsigned int k, unsigned int k4,
    unsigned int book, unsigned int flags) {
    extern __shared__ float sm[];
    unsigned int k_blks = k >> 7u;
    unsigned int nb = blockIdx.x / k_blks;
    unsigned int kb = blockIdx.x - nb * k_blks;
    unsigned int e = blockIdx.y;
    unsigned int n0 = nb << 7u;
    unsigned int k0 = kb << 7u;

    fp4s_decode_tile(sm, w_ptr, su_ptr, sv_ptr, sg_ptr, e, n0, k0, n, k, k4, book, flags);

    unsigned int warp = threadIdx.x >> 5u;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long q_exp = static_cast<unsigned long long>(n) * (k >> 1u);
    unsigned long long s_exp = static_cast<unsigned long long>(n) * (k >> 5u);
    unsigned char* dst_e = dst + static_cast<unsigned long long>(e) * (q_exp + s_exp);

    for (unsigned int r = warp; r < 128u; r += 8u) {
        unsigned long long gn = static_cast<unsigned long long>(n0 + r);
        unsigned char* q_row = dst_e + gn * (k >> 1u) + (k0 >> 1u);
        unsigned char* s_row = dst_e + q_exp + gn * (k >> 5u) + (k0 >> 5u);
#pragma unroll
        for (unsigned int blk = 0u; blk < 4u; blk++) {
            float val = sm[fp4s_sm_idx(r, (blk << 5u) + lane)];
            float mx = fabsf(val);
#pragma unroll
            for (unsigned int off = 16u; off > 0u; off >>= 1u) {
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            }
            unsigned char sc = fp4s_to_e8m0(mx * (1.0f / 6.0f));
            float stored = __uint_as_float(static_cast<unsigned int>(sc) << 23u);
            unsigned int q = fp4s_to_e2m1((stored == 0.0f) ? 0.0f : (val / stored));
            unsigned int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1u);
            if ((lane & 1u) == 0u) {
                q_row[(blk << 4u) + (lane >> 1u)] = static_cast<unsigned char>(q | (q_hi << 4u));
            }
            if (lane == 0u) s_row[blk] = sc;
        }
    }
}

// Pass 1 for dense nvfp4: computes global max abs.
extern "C" __global__ __launch_bounds__(FP4S_THREADS, 1) void tessera_fp4_shadow_nv4_max(
    const unsigned char* __restrict__ w_ptr, const unsigned char* __restrict__ su_ptr,
    const unsigned char* __restrict__ sv_ptr, const unsigned char* __restrict__ sg_ptr,
    unsigned int* __restrict__ max_out, unsigned int n, unsigned int k, unsigned int k4,
    unsigned int book, unsigned int flags) {
    extern __shared__ float sm[];
    unsigned int k_blks = k >> 7u;
    unsigned int nb = blockIdx.x / k_blks;
    unsigned int kb = blockIdx.x - nb * k_blks;
    unsigned int n0 = nb << 7u;
    unsigned int k0 = kb << 7u;

    fp4s_decode_tile(sm, w_ptr, su_ptr, sv_ptr, sg_ptr, 0u, n0, k0, n, k, k4, book, flags);

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5u;
    unsigned int lane = tid & 31u;
    float mx = 0.0f;
    for (unsigned int i = tid; i < 16384u; i += FP4S_THREADS) {
        mx = fmaxf(mx, fabsf(sm[i]));
    }
#pragma unroll
    for (unsigned int off = 16u; off > 0u; off >>= 1u) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    __syncthreads();
    if (lane == 0u) sm[warp] = mx;
    __syncthreads();
    if (tid == 0u) {
        float all = 0.0f;
#pragma unroll
        for (unsigned int w = 0u; w < 8u; w++) all = fmaxf(all, sm[w]);
        atomicMax(max_out, __float_as_uint(all));
    }
}

// Pass 2 for dense nvfp4: quantizes blocks using global head.
extern "C" __global__ __launch_bounds__(FP4S_THREADS, 1) void tessera_fp4_shadow_nv4_pack(
    const unsigned char* __restrict__ w_ptr, const unsigned char* __restrict__ su_ptr,
    const unsigned char* __restrict__ sv_ptr, const unsigned char* __restrict__ sg_ptr,
    unsigned char* __restrict__ dst, unsigned int n, unsigned int k, unsigned int k4,
    unsigned int book, unsigned int flags, float head) {
    extern __shared__ float sm[];
    unsigned int k_blks = k >> 7u;
    unsigned int nb = blockIdx.x / k_blks;
    unsigned int kb = blockIdx.x - nb * k_blks;
    unsigned int n0 = nb << 7u;
    unsigned int k0 = kb << 7u;

    fp4s_decode_tile(sm, w_ptr, su_ptr, sv_ptr, sg_ptr, 0u, n0, k0, n, k, k4, book, flags);

    unsigned int warp = threadIdx.x >> 5u;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int hw = lane >> 4u;
    unsigned int j = lane & 15u;
    unsigned long long row_blks = static_cast<unsigned long long>(k >> 4u);

    for (unsigned int r = warp; r < 128u; r += 8u) {
        unsigned long long gn = static_cast<unsigned long long>(n0 + r);
        unsigned long long row_base = gn * row_blks + static_cast<unsigned long long>(k0 >> 4u);
#pragma unroll
        for (unsigned int b2 = 0u; b2 < 4u; b2++) {
            unsigned int blk = (b2 << 1u) + hw;
            float val = sm[fp4s_sm_idx(r, (blk << 4u) + j)];
            float mx = fabsf(val);
#pragma unroll
            for (unsigned int off = 8u; off > 0u; off >>= 1u) {
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            }
            unsigned char sc = fp4s_to_e4m3((mx * (1.0f / 6.0f)) / head);
            float stored = fp4s_from_e4m3(sc) * head;
            unsigned int q = fp4s_to_e2m1((stored == 0.0f) ? 0.0f : (val / stored));
            unsigned int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1u);
            unsigned char* bp = dst + 4ull + (row_base + blk) * 9ull;
            if (j == 0u) bp[0] = sc;
            if ((j & 1u) == 0u) {
                bp[1u + (j >> 1u)] = static_cast<unsigned char>(q | (q_hi << 4u));
            }
        }
    }
}
