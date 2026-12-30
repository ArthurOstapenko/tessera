// Sums keep the printed order, as in generated kernels.
#pragma clang fp reassociate(off)

// Few rows times BF16 weights, F32 sums, depth split.
template <uint MT, uint NB, uint S, uint KC, bool HAS_POST>
kernel void fewrow_metal(
    device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
    device const float *other [[buffer(2)]], device float *out [[buffer(3)]],
    constant uint &m [[buffer(4)]], constant uint &n [[buffer(5)]],
    constant uint &k [[buffer(6)]], constant uint &post [[buffer(7)]],
    constant float &s0 [[buffer(8)]], constant float &s1 [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shm[S * NB * KC];
    threadgroup float *tile = shm + sg * (NB * KC);
    constexpr uint E = NB * KC / 32u;
    constexpr uint L = KC / E;
    const uint ccol = lane / L, coff = (lane % L) * E;
    const uint col0 = tg.x * NB;
    const uint nblk = k / KC, chunk = (nblk + ntg.y - 1u) / ntg.y;
    const uint c0 = tg.y * chunk, c1 = min(nblk, c0 + chunk);
    device const ushort *wrow = w + ulong(min(col0 + ccol, n - 1u)) * ulong(k) + coff;
    // The last row block starts inside `x`.
    uint base[MT / 8];
    #pragma unroll
    for (uint i = 0; i < MT / 8; i++) base[i] = min(i * 8u, m - 8u);
    simdgroup_float8x8 acc[MT / 8][NB / 8];
    #pragma unroll
    for (uint i = 0; i < MT / 8; i++)
        #pragma unroll
        for (uint j = 0; j < NB / 8; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint c = c0 + sg; c < c1; c += S) {
        const uint kc = c * KC;
        #pragma unroll
        for (uint e = 0; e < E; e += 8u) {
            uint4 v = *(device const uint4 *)(wrow + kc + e);
            uint at = ccol * KC + coff + e;
            tile[at] = as_type<float>(v.x << 16);
            tile[at + 1u] = as_type<float>(v.x & 0xffff0000u);
            tile[at + 2u] = as_type<float>(v.y << 16);
            tile[at + 3u] = as_type<float>(v.y & 0xffff0000u);
            tile[at + 4u] = as_type<float>(v.z << 16);
            tile[at + 5u] = as_type<float>(v.z & 0xffff0000u);
            tile[at + 6u] = as_type<float>(v.w << 16);
            tile[at + 7u] = as_type<float>(v.w & 0xffff0000u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < KC; kk += 8u) {
            simdgroup_float8x8 a[MT / 8], b[NB / 8];
            #pragma unroll
            for (uint i = 0; i < MT / 8; i++) simdgroup_load(a[i], x + ulong(base[i]) * k + kc + kk, k);
            #pragma unroll
            for (uint j = 0; j < NB / 8; j++) simdgroup_load(b[j], tile + (j * 8u) * KC + kk, KC, ulong2(0, 0), true);
            #pragma unroll
            for (uint i = 0; i < MT / 8; i++)
                #pragma unroll
                for (uint j = 0; j < NB / 8; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Each SIMD group parks partial sums in its tile.
    #pragma unroll
    for (uint i = 0; i < MT / 8; i++)
        #pragma unroll
        for (uint j = 0; j < NB / 8; j++) simdgroup_store(acc[i][j], tile + (i * 8u) * NB + j * 8u, NB);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *dst = out + ulong(tg.y) * ulong(m) * ulong(n);
    for (uint e = tid; e < MT * NB; e += S * 32u) {
        uint i = e / (8u * NB), r = base[i] + (e / NB) % 8u, c = e % NB;
        if (r < i * 8u || col0 + c >= n) continue;
        float t = 0.0f;
        for (uint q = 0; q < S; q++) t += shm[q * (NB * KC) + (e / NB) * NB + c];
        ulong off = ulong(r) * n + col0 + c;
        if constexpr (HAS_POST) {
            float ov = ml_has_other(post) ? other[off] : 0.0f;
            t = ml_post(t, post, s0, s1, ov);
        }
        dst[off] = t;
    }
}

// Deterministic split-K reduction with optional dense post-op.
kernel void fewrow_metal_reduce(
    device const float *partials [[buffer(0)]], device const float *other [[buffer(1)]],
    device float *out [[buffer(2)]], constant uint &total [[buffer(3)]],
    constant uint &ks [[buffer(4)]], constant uint &post [[buffer(5)]],
    constant float &s0 [[buffer(6)]], constant float &s1 [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= total) return;
    ulong stride = total;
    device const float *p = partials + gid;
    float sum = 0.0f;
    uint s = 0u;
    for (; s + 4u <= ks; s += 4u, p += 4ul * stride) {
        float v0 = p[0], v1 = p[stride], v2 = p[2ul * stride], v3 = p[3ul * stride];
        sum = (((sum + v0) + v1) + v2) + v3;
    }
    for (; s < ks; s++, p += stride) sum += *p;
    if (post != 0u) {
        float ov = ml_has_other(post) ? other[gid] : 0.0f;
        sum = ml_post(sum, post, s0, s1, ov);
    }
    out[gid] = sum;
}

#define FEWROW(MT, NB, S)                                                                          \
    template [[host_name("fewrow_metal_" #MT "_" #NB "_" #S)]] [[kernel]]                         \
    decltype(fewrow_metal<MT, NB, S, 32, false>) fewrow_metal<MT, NB, S, 32, false>;              \
    template [[host_name("fewrow_metal_" #MT "_" #NB "_" #S "_p")]] [[kernel]]                    \
    decltype(fewrow_metal<MT, NB, S, 32, true>) fewrow_metal<MT, NB, S, 32, true>;
#define FEWROW_TILES(MT) FEWROW(MT, 16, 4) FEWROW(MT, 16, 8) FEWROW(MT, 32, 4) FEWROW(MT, 32, 8)
FEWROW_TILES(8)
FEWROW_TILES(16)
FEWROW_TILES(24)
FEWROW_TILES(32)
