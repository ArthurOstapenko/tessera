// Shared WY GDN CUDA device helpers.

#include <tessera/1/core>

#ifndef TESSERA_DELTA_TREE_WY_COMMON_CUH
#define TESSERA_DELTA_TREE_WY_COMMON_CUH

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef TWY_THREADS
#define TWY_THREADS 128
#endif
#ifndef TWY_GROUPS
#define TWY_GROUPS 3
#endif
#ifndef TWY_COMMIT_GROUPS
#define TWY_COMMIT_GROUPS 4
#endif
#ifndef TWY_FAST_GROUPS
#define TWY_FAST_GROUPS 8
#endif
#ifndef TWY_WIDE
#define TWY_WIDE 0
#endif

namespace {

constexpr u32 TWY_DK = 128u, TWY_CHUNK = 32u, TWY_VH = TWY_WIDE ? 2u : 1u, TWY_VTILE = 16u * TWY_VH, TWY_NT = 2u * TWY_VH;
constexpr u32 TWY_STRIDE_K = 64u, TWY_STRIDE_U = 16u, TWY_FAST_MAX = 16u, TWY_FAST_VTILE = 16u;

TESSERA_FN float twy_f16_f32(u16 bits) { float out; asm("{.reg .b16 tmp; mov.b16 tmp, %1; cvt.f32.f16 %0, tmp;}" : "=f"(out) : "h"(bits)); return out; }
TESSERA_FN u16 twy_f32_f16(float v) { u16 out; asm("{.reg .b16 tmp; cvt.rn.f16.f32 tmp, %1; mov.b16 %0, tmp;}" : "=h"(out) : "f"(v)); return out; }
TESSERA_FN float twy_load_io(const void* p, u64 idx, u32 fmt) { return (fmt == 1u) ? prim::from_bf16(static_cast<const u16*>(p)[idx]) : (fmt == 2u ? twy_f16_f32(static_cast<const u16*>(p)[idx]) : static_cast<const float*>(p)[idx]); }
TESSERA_FN float2 twy_load_pair(const void* p, u64 pair_idx, u32 fmt) {
    u64 addr = reinterpret_cast<u64>(p);
    if (fmt == 1u && ((addr & 3ull) == 0ull)) { u32 bits = static_cast<const u32*>(p)[pair_idx]; return make_float2(prim::from_bf16(u16(bits)), prim::from_bf16(u16(bits >> 16u))); }
    if (fmt == 2u && ((addr & 3ull) == 0ull)) { u32 bits = static_cast<const u32*>(p)[pair_idx]; return make_float2(twy_f16_f32(u16(bits)), twy_f16_f32(u16(bits >> 16u))); }
    if (fmt == 0u && ((addr & 7ull) == 0ull)) return static_cast<const float2*>(p)[pair_idx];
    u64 off = pair_idx << 1u; return make_float2(twy_load_io(p, off, fmt), twy_load_io(p, off + 1ull, fmt));
}
TESSERA_FN void twy_store_io(void* p, u64 idx, float v, u32 fmt) {
    if (fmt == 1u) static_cast<u16*>(p)[idx] = prim::to_bf16(v); else if (fmt == 2u) static_cast<u16*>(p)[idx] = twy_f32_f16(v); else static_cast<float*>(p)[idx] = v;
}
TESSERA_FN void twy_copy_io(void* p, u64 dst, u64 src, bool has_src, u32 fmt) {
    if (fmt == 0u) { float* fp = static_cast<float*>(p); fp[dst] = has_src ? fp[src] : 0.0f; } else { u16* hp = static_cast<u16*>(p); hp[dst] = has_src ? hp[src] : u16(0u); }
}
TESSERA_FN u32 twy_sw64(u32 r, u32 cu) { return cu ^ ((r & 7u) << 2u); }
TESSERA_FN u32 twy_sw16(u32 r, u32 cu) { return cu ^ (((r >> 1u) & 3u) << 2u); }
TESSERA_FN u32 twy_sw8(u32 r, u32 cu) { return cu ^ (((r >> 2u) & 1u) << 2u); }
TESSERA_FN u32 twy_sw32(u32 r, u32 c) { return c ^ r; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

TESSERA_FN u32 twy_pack_bf16(float a, float b) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b)); return r; }
TESSERA_FN void twy_pack_hilo(float a, float b, u32& hi, u32& lo) { hi = twy_pack_bf16(a, b); lo = twy_pack_bf16(a - prim::from_bf16(u16(hi)), b - prim::from_bf16(u16(hi >> 16u))); }
TESSERA_FN void twy_store_pair(void* p, u64 off, float v0, float v1, u32 fmt, bool both) {
    if (both && fmt == 1u && ((off & 1ull) == 0ull) && ((reinterpret_cast<u64>(p) & 3ull) == 0ull)) { static_cast<u32*>(p)[off >> 1u] = twy_pack_bf16(v0, v1); return; }
    twy_store_io(p, off, v0, fmt); if (both) twy_store_io(p, off + 1ull, v1, fmt);
}
TESSERA_FN bool twy_bf16x2_bad(u32 w, u32 lim) { return ((w & 0x7FFFu) > lim) || (((w >> 16u) & 0x7FFFu) > lim); }
TESSERA_FN u32 twy_smem_addr(const void* ptr) { return static_cast<u32>(__cvta_generic_to_shared(ptr)); }
TESSERA_FN void twy_ldm4(u32 (&r)[4], u32 addr) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr)); }
TESSERA_FN void twy_ldm4t(u32 (&r)[4], u32 addr) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr)); }
TESSERA_FN void twy_ldm2(u32 (&r)[2], u32 addr) { asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(addr)); }
TESSERA_FN void twy_mma(float d[4], const u32 a[4], const u32 b[2]) { asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])); }
TESSERA_FN float twy_reduce_g(float x) { x += __shfl_xor_sync(0xFFFFFFFFu, x, 4); x += __shfl_xor_sync(0xFFFFFFFFu, x, 8); return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16); }
TESSERA_FN float twy_wred(float x) { x += __shfl_xor_sync(0xFFFFFFFFu, x, 8); return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16); }
TESSERA_FN u32 twy_nth_bit(u32 mask, u32 n) { for (u32 i = 0u; i < n; i++) mask &= (mask - 1u); return u32(__ffs(mask) - 1); }
TESSERA_FN bool twy_find_slot(const u32* slots, const u32* positions, u32 rows, u32 seqs, u32 rank, u32 lane, u32& out_s, u32& out_mask, u32& out_pos) {
    u32 sl = (lane < rows) ? slots[lane] : 0xFFFFFFFFu;
    u32 same = __match_any_sync(0xFFFFFFFFu, sl);
    bool first = (lane < rows) && (sl < seqs) && (u32(__ffs(same) - 1) == lane);
    u32 um = __ballot_sync(0xFFFFFFFFu, first);
    if (rank >= u32(__popc(um))) return false;
    u32 fl = twy_nth_bit(um, rank);
    out_s = __shfl_sync(0xFFFFFFFFu, sl, fl); out_mask = __shfl_sync(0xFFFFFFFFu, same, fl);
    out_pos = (lane < rows) ? positions[lane] : 0u;
    return true;
}
TESSERA_FN bool twy_slot_wide(const u32* slots, u32 rows, u32 seqs, u32 rank, u32 lane, u32& out_s) {
    if (seqs <= rows) { if (rank >= seqs) return false; out_s = rank; return true; }
    u32 seen = 0u;
    for (u32 base = 0u; base < rows; base += 32u) {
        u32 r = base + lane, sl = (r < rows) ? slots[r] : 0xFFFFFFFFu; bool dup = (sl >= seqs);
        for (u32 p = 0u; p < base; p += 32u) { u32 psl = slots[p + lane]; for (u32 k = 0u; k < 32u; k++) if (__shfl_sync(0xFFFFFFFFu, psl, k) == sl) dup = true; }
        u32 same = __match_any_sync(0xFFFFFFFFu, sl);
        u32 um = __ballot_sync(0xFFFFFFFFu, !dup && (u32(__ffs(same) - 1) == lane)), cnt = u32(__popc(um));
        if (rank < seen + cnt) { out_s = __shfl_sync(0xFFFFFFFFu, sl, twy_nth_bit(um, rank - seen)); return true; }
        seen += cnt;
    }
    return false;
}
TESSERA_FN u64 twy_evict_pol() { u64 p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
#if __CUDA_ARCH__ >= 900
TESSERA_FN float4 twy_ld_f4(const float* p, u64 pol) { float4 v; asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "l"(pol)); return v; }
TESSERA_FN float2 twy_ld_f2(const float* p, u64 pol) { float2 v; asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v2.f32 {%0,%1}, [%2], %3;" : "=f"(v.x), "=f"(v.y) : "l"(p), "l"(pol)); return v; }
#else
TESSERA_FN float4 twy_ld_f4(const float* p, u64 pol) { float4 v; asm("ld.global.L1::no_allocate.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "l"(pol)); return v; }
TESSERA_FN float2 twy_ld_f2(const float* p, u64 pol) { float2 v; asm("ld.global.L1::no_allocate.L2::cache_hint.v2.f32 {%0,%1}, [%2], %3;" : "=f"(v.x), "=f"(v.y) : "l"(p), "l"(pol)); return v; }
#endif
TESSERA_FN void twy_st_f2(float* p, float2 v, u64 pol) { asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;" :: "l"(p), "f"(v.x), "f"(v.y), "l"(pol) : "memory"); }
TESSERA_FN void twy_st_f4(float* p, float4 v, u64 pol) { asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory"); }
TESSERA_FN bool twy_slot_128(const u32* slots, const u32* positions, u32 rows, u32 s, u32 lane, uint4& m, u32& first_row, u32& end_row, u32& cnt, u32& row_base, u32& row_mask, u32& pos_lane) {
    u32 chunks = (rows + 31u) >> 5u;
    u32 r0 = lane, r1 = 32u + lane, r2 = 64u + lane, r3 = 96u + lane;
    u32 m0 = __ballot_sync(0xFFFFFFFFu, r0 < rows && slots[r0] == s);
    u32 m1 = (1u < chunks) ? __ballot_sync(0xFFFFFFFFu, r1 < rows && slots[r1] == s) : 0u;
    u32 m2 = (2u < chunks) ? __ballot_sync(0xFFFFFFFFu, r2 < rows && slots[r2] == s) : 0u;
    u32 m3 = (3u < chunks) ? __ballot_sync(0xFFFFFFFFu, r3 < rows && slots[r3] == s) : 0u;
    m = make_uint4(m0, m1, m2, m3);
    if ((m0 | m1 | m2 | m3) == 0u) return false;
    u32 lo = (m0 != 0u) ? u32(__ffs(m0) - 1) : ((m1 != 0u) ? (32u + u32(__ffs(m1) - 1)) : ((m2 != 0u) ? (64u + u32(__ffs(m2) - 1)) : (96u + u32(__ffs(m3) - 1))));
    u32 hi = (m3 != 0u) ? (128u - u32(__clz(m3))) : ((m2 != 0u) ? (96u - u32(__clz(m2))) : ((m1 != 0u) ? (64u - u32(__clz(m1))) : (32u - u32(__clz(m0)))));
    first_row = lo; end_row = hi; cnt = u32(__popc(m0) + __popc(m1) + __popc(m2) + __popc(m3));
    if (hi - lo <= 32u) {
        u32 w = lo >> 5u, sh = lo & 31u;
        u32 mw = (w == 0u) ? m0 : ((w == 1u) ? m1 : ((w == 2u) ? m2 : m3));
        u32 mn = (w == 0u) ? m1 : ((w == 1u) ? m2 : ((w == 2u) ? m3 : 0u));
        row_base = lo; row_mask = (mw >> sh) | ((sh != 0u) ? (mn << (32u - sh)) : 0u);
        pos_lane = ((row_mask >> lane) & 1u) ? positions[lo + lane] : 0u;
    }
    return true;
}
TESSERA_FN void twy_unpack_m4(uint4 m, u32* dst, u32 lane) {
    u32 off = 0u, below = (1u << lane) - 1u;
    auto emit = [&](u32 mk, u32 base) {
        if (mk != 0u) { if ((mk >> lane) & 1u) dst[off + u32(__popc(mk & below))] = base + lane; off += u32(__popc(mk)); }
    };
    emit(m.x, 0u); emit(m.y, 32u); emit(m.z, 64u); emit(m.w, 96u);
}
TESSERA_FN bool twy_slot_bounds(const u32* slots, u32 rows, u32 s, u32 tid, u32& first_row, u32& end_row) {
    u32 lane = tid & 31u, lo = 0xFFFFFFFFu, hi = 0u;
    if ((reinterpret_cast<u64>(slots) & 15ull) == 0ull) {
        u32 vn = rows & ~3u;
        for (u32 r = lane << 2u; r < vn; r += 128u) {
            uint4 v = *reinterpret_cast<const uint4*>(slots + r);
            if (v.x == s || v.y == s || v.z == s || v.w == s) {
                if (v.x == s) { lo = min(lo, r); hi = r + 1u; }
                if (v.y == s) { lo = min(lo, r + 1u); hi = r + 2u; }
                if (v.z == s) { lo = min(lo, r + 2u); hi = r + 3u; }
                if (v.w == s) { lo = min(lo, r + 3u); hi = r + 4u; }
            }
        }
        if (vn + lane < rows && slots[vn + lane] == s) { u32 r = vn + lane; lo = min(lo, r); hi = r + 1u; }
    } else for (u32 r = lane; r < rows; r += 32u) if (slots[r] == s) { lo = min(lo, r); hi = r + 1u; }
    if (!__any_sync(0xFFFFFFFFu, hi != 0u)) return false;
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) { lo = min(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, off)); hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, off)); }
    first_row = lo; end_row = hi; return true;
}
TESSERA_FN void twy_slot_mask(
    const u32* slots, const u32* positions, u32 s, u32 cursor, u32 end_row, u32 lane,
    u32& row_base, u32& row_mask, u32& pos_lane) {
    if (end_row - cursor <= 32u) {
        u32 r = cursor + lane;
        bool hit = (r < end_row) && (slots[r] == s);
        row_base = cursor;
        row_mask = __ballot_sync(0xFFFFFFFFu, hit);
        pos_lane = hit ? positions[r] : 0u;
    }
}

struct TwyDirectRow {
    u32 base;
    TESSERA_FN u32 operator()(u32 r) const { return base + r; }
};
template <bool CHECK_Q, bool LOAD_Q = true, bool CHECK_K = true, bool HALF_SHORT = !LOAD_Q, typename RowFn>
TESSERA_FN bool twy_load_qk_rows(u32 buf_k[TWY_CHUNK][TWY_STRIDE_K], u32 buf_q[TWY_CHUNK][TWY_STRIDE_K], RowFn row_of, const void* q, const void* k, u32 kv_heads, u32 kh, u32 cnt, u32 q_fmt, u32 k_fmt, bool bf16_u4, bool f32_f4, u32 tid, u32 klim, float flim) {
    bool bad = false, half = (HALF_SHORT && cnt <= 16u);
    if (bf16_u4) {
        const uint4* kp4 = reinterpret_cast<const uint4*>(k), *qp4 = reinterpret_cast<const uint4*>(q);
#pragma unroll 1
        for (u32 it = 0u, nit = half ? 2u : 4u; it < nit; it++) {
            u32 lin = tid + (it << 7u), r = lin >> 4u, c4 = lin & 15u;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u), qv = make_uint4(0u, 0u, 0u, 0u);
            if (r < cnt) {
                u64 idx4 = (u64(row_of(r)) * u64(kv_heads) + u64(kh)) * 16ull + u64(c4);
                kv = kp4[idx4]; if constexpr (LOAD_Q) qv = qp4[idx4];
                if constexpr (CHECK_K) if (twy_bf16x2_bad(kv.x, klim) || twy_bf16x2_bad(kv.y, klim) || twy_bf16x2_bad(kv.z, klim) || twy_bf16x2_bad(kv.w, klim)) bad = true;
                if constexpr (LOAD_Q && CHECK_Q) if (twy_bf16x2_bad(qv.x, klim) || twy_bf16x2_bad(qv.y, klim) || twy_bf16x2_bad(qv.z, klim) || twy_bf16x2_bad(qv.w, klim)) bad = true;
            }
            u32 sw = (c4 ^ (r & 7u)) << 2u;
            *reinterpret_cast<uint4*>(&buf_k[r][sw]) = kv;
            if constexpr (LOAD_Q) *reinterpret_cast<uint4*>(&buf_q[r][sw]) = qv;
        }
    } else if (f32_f4) {
        const float* kf = static_cast<const float*>(k), *qf = static_cast<const float*>(q);
#pragma unroll 1
        for (u32 it = 0u, nit = half ? 4u : 8u; it < nit; it++) {
            u32 lin = tid + (it << 7u), r = lin >> 5u, c4 = lin & 31u, sw0 = (c4 << 1u) ^ ((r & 7u) << 2u);
            if (r < cnt) {
                u64 off = (u64(row_of(r)) * u64(kv_heads) + u64(kh)) * 128ull + u64(c4 << 2u);
                float4 kv4 = *reinterpret_cast<const float4*>(kf + off);
                if constexpr (CHECK_K) if (!(fabsf(kv4.x) <= flim && fabsf(kv4.y) <= flim && fabsf(kv4.z) <= flim && fabsf(kv4.w) <= flim)) bad = true;
                buf_k[r][sw0] = twy_pack_bf16(kv4.x, kv4.y); buf_k[r][sw0 + 1u] = twy_pack_bf16(kv4.z, kv4.w);
                if constexpr (LOAD_Q) {
                    float4 qv4 = *reinterpret_cast<const float4*>(qf + off);
                    if constexpr (CHECK_Q) if (!(fabsf(qv4.x) <= flim && fabsf(qv4.y) <= flim && fabsf(qv4.z) <= flim && fabsf(qv4.w) <= flim)) bad = true;
                    buf_q[r][sw0] = twy_pack_bf16(qv4.x, qv4.y); buf_q[r][sw0 + 1u] = twy_pack_bf16(qv4.z, qv4.w);
                }
            } else { buf_k[r][sw0] = buf_k[r][sw0 + 1u] = 0u; if constexpr (LOAD_Q) buf_q[r][sw0] = buf_q[r][sw0 + 1u] = 0u; }
        }
    } else {
#pragma unroll 1
        for (u32 it = 0u, nit = half ? 8u : 16u; it < nit; it++) {
            u32 lin = tid + (it << 7u), r = lin >> 6u, cu = lin & 63u;
            float2 kv = make_float2(0.0f, 0.0f), qv = make_float2(0.0f, 0.0f);
            if (r < cnt) {
                u64 p_idx = (u64(row_of(r)) * u64(kv_heads) + u64(kh)) * 64ull + u64(cu);
                kv = twy_load_pair(k, p_idx, k_fmt); if constexpr (LOAD_Q) qv = twy_load_pair(q, p_idx, q_fmt);
                if constexpr (CHECK_K) if (!(fabsf(kv.x) <= flim && fabsf(kv.y) <= flim)) bad = true;
                if constexpr (LOAD_Q && CHECK_Q) if (!(fabsf(qv.x) <= flim && fabsf(qv.y) <= flim)) bad = true;
            }
            u32 sw = twy_sw64(r, cu);
            buf_k[r][sw] = twy_pack_bf16(kv.x, kv.y); if constexpr (LOAD_Q) buf_q[r][sw] = twy_pack_bf16(qv.x, qv.y);
        }
    }
    return bad;
}

template <u32 NT> TESSERA_FN void twy_zero_s(float s_reg[2][NT][4]) {
    for (u32 mi = 0u; mi < 2u; mi++) for (u32 ni = 0u; ni < NT; ni++) s_reg[mi][ni][0] = s_reg[mi][ni][1] = s_reg[mi][ni][2] = s_reg[mi][ni][3] = 0.0f;
}
template <u32 NT> TESSERA_FN void twy_scale_s(float s_reg[2][NT][4], float factor) {
    for (u32 mi = 0u; mi < 2u; mi++) for (u32 ni = 0u; ni < NT; ni++) { s_reg[mi][ni][0] *= factor; s_reg[mi][ni][1] *= factor; s_reg[mi][ni][2] *= factor; s_reg[mi][ni][3] *= factor; }
}
template <u32 NT> TESSERA_FN void twy_load_s(float s_reg[2][NT][4], const float* state, u64 state_base, u32 width, u32 v_base, u32 warp, u32 g, u32 t, float* stage0, float* stage1) {
    if (v_base + (NT << 3u) <= width && (width & 3u) == 0u && (reinterpret_cast<u64>(state + state_base) & 15ull) == 0ull) {
        constexpr u32 CS = (NT == 4u) ? 3u : 2u, CM = (NT << 1u) - 1u, RS = 5u - CS;
        u32 lane = (g << 2u) | t, swg = (NT == 4u) ? ((g & 3u) << 1u) : (g & 2u);
        float* ws[2] = {stage0 + (warp << 9u), stage1 + (warp << 9u)}; u64 pol = twy_evict_pol();
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            float4* ws4 = reinterpret_cast<float4*>(ws[mi]); u32 db = (warp << 5u) + (mi << 4u);
            for (u32 it = 0u; it < NT; it++) { u32 r = (it << RS) | (lane >> CS), c4 = lane & CM, sw = (NT == 4u) ? ((r & 3u) << 1u) : (r & 2u); ws4[(r << CS) | (c4 ^ sw)] = twy_ld_f4(state + state_base + u64(db + r) * u64(width) + u64(c4 << 2u), pol); }
        }
        __syncwarp();
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) for (u32 ni = 0u; ni < NT; ni++) { u32 c4 = (ni << 1u) | (t >> 1u), sub = (t & 1u) << 1u; float2 f0 = *reinterpret_cast<const float2*>(ws[mi] + ((((g << CS) | (c4 ^ swg)) << 2u) | sub)), f1 = *reinterpret_cast<const float2*>(ws[mi] + (((((g + 8u) << CS) | (c4 ^ swg)) << 2u) | sub)); s_reg[mi][ni][0] = f0.x; s_reg[mi][ni][1] = f0.y; s_reg[mi][ni][2] = f1.x; s_reg[mi][ni][3] = f1.y; }
        __syncthreads(); return;
    }
    for (u32 mi = 0u; mi < 2u; mi++) for (u32 ni = 0u; ni < NT; ni++) { u32 d0 = (warp << 5u) + (mi << 4u) + g, d1 = d0 + 8u, vl = (ni << 3u) + (t << 1u); if (v_base + vl < width) { float2 f0 = *reinterpret_cast<const float2*>(state + state_base + u64(d0) * u64(width) + u64(vl)), f1 = *reinterpret_cast<const float2*>(state + state_base + u64(d1) * u64(width) + u64(vl)); s_reg[mi][ni][0] = f0.x; s_reg[mi][ni][1] = f0.y; s_reg[mi][ni][2] = f1.x; s_reg[mi][ni][3] = f1.y; } else { s_reg[mi][ni][0] = s_reg[mi][ni][1] = s_reg[mi][ni][2] = s_reg[mi][ni][3] = 0.0f; } }
}
template <u32 NT> TESSERA_FN void twy_store_s(const float s_reg[2][NT][4], float* keep, u64 state_base, u32 width, u32 v_base, u32 warp, u32 g, u32 t, float* stage0, float* stage1) {
    if (v_base + (NT << 3u) <= width && (width & 3u) == 0u && (reinterpret_cast<u64>(keep + state_base) & 15ull) == 0ull) {
        constexpr u32 CS = (NT == 4u) ? 3u : 2u, CM = (NT << 1u) - 1u, RS = 5u - CS;
        u32 lane = (g << 2u) | t, swg = (NT == 4u) ? ((g & 3u) << 1u) : (g & 2u);
        float* ws[2] = {stage0 + (warp << 9u), stage1 + (warp << 9u)}; u64 pol = twy_evict_pol();
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) for (u32 ni = 0u; ni < NT; ni++) { u32 c4 = (ni << 1u) | (t >> 1u), sub = (t & 1u) << 1u; *reinterpret_cast<float2*>(ws[mi] + ((((g << CS) | (c4 ^ swg)) << 2u) | sub)) = make_float2(s_reg[mi][ni][0], s_reg[mi][ni][1]); *reinterpret_cast<float2*>(ws[mi] + (((((g + 8u) << CS) | (c4 ^ swg)) << 2u) | sub)) = make_float2(s_reg[mi][ni][2], s_reg[mi][ni][3]); }
        __syncwarp();
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            float4* ws4 = reinterpret_cast<float4*>(ws[mi]); u32 db = (warp << 5u) + (mi << 4u);
            for (u32 it = 0u; it < NT; it++) { u32 r = (it << RS) | (lane >> CS), c4 = lane & CM, sw = (NT == 4u) ? ((r & 3u) << 1u) : (r & 2u); twy_st_f4(keep + state_base + u64(db + r) * u64(width) + u64(c4 << 2u), ws4[(r << CS) | (c4 ^ sw)], pol); }
        }
        return;
    }
    for (u32 mi = 0u; mi < 2u; mi++) for (u32 ni = 0u; ni < NT; ni++) { u32 d0 = (warp << 5u) + (mi << 4u) + g, d1 = d0 + 8u, vl = (ni << 3u) + (t << 1u); if (v_base + vl < width) { *reinterpret_cast<float2*>(keep + state_base + u64(d0) * u64(width) + u64(vl)) = make_float2(s_reg[mi][ni][0], s_reg[mi][ni][1]); *reinterpret_cast<float2*>(keep + state_base + u64(d1) * u64(width) + u64(vl)) = make_float2(s_reg[mi][ni][2], s_reg[mi][ni][3]); } }
}
TESSERA_FN void twy_pack_s0_hilo(u32 dst[2][16][TWY_STRIDE_K], const float s_reg[2][TWY_NT][4], u32 n_off, u32 warp, u32 g, u32 t) {
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) for (u32 mi = 0u; mi < 2u; mi++) for (u32 half = 0u; half < 2u; half++) {
        u32 col0 = (ni << 3u) + (t << 1u), col1 = col0 + 1u, base_cu = ((warp << 5u) + (mi << 4u) + g) >> 1u;
        float a = s_reg[mi][n_off + ni][half << 1u], b = s_reg[mi][n_off + ni][(half << 1u) + 1u];
        float pa = __shfl_xor_sync(0xFFFFFFFFu, a, 4), pb = __shfl_xor_sync(0xFFFFFFFFu, b, 4);
        if ((g & 1u) == 0u) {
            u32 cu = base_cu + (half << 2u), hi0, lo0, hi1, lo1, sw0 = twy_sw64(col0, cu), sw1 = twy_sw64(col1, cu);
            twy_pack_hilo(a, pa, hi0, lo0); twy_pack_hilo(b, pb, hi1, lo1);
            dst[0][col0][sw0] = hi0; dst[1][col0][sw0] = lo0; dst[0][col1][sw1] = hi1; dst[1][col1][sw1] = lo1;
        }
    }
}
template <u32 N> TESSERA_FN void twy_shfl_pack4(u32 dst[2][N][TWY_STRIDE_U], u32 row_off, u32 ap0, u32 c0, u32 c1, u32 g, float v00, float v01, float v10, float v11) {
    float p00 = __shfl_xor_sync(0xFFFFFFFFu, v00, 4), p01 = __shfl_xor_sync(0xFFFFFFFFu, v01, 4), p10 = __shfl_xor_sync(0xFFFFFFFFu, v10, 4), p11 = __shfl_xor_sync(0xFFFFFFFFu, v11, 4);
    if ((g & 1u) == 0u) {
        u32 ap1 = ap0 + 4u, r0 = row_off + c0, r1 = row_off + c1, hi, lo, sw;
        sw = twy_sw16(r0, ap0); twy_pack_hilo(v00, p00, hi, lo); dst[0][r0][sw] = hi; dst[1][r0][sw] = lo;
        sw = twy_sw16(r1, ap0); twy_pack_hilo(v01, p01, hi, lo); dst[0][r1][sw] = hi; dst[1][r1][sw] = lo;
        sw = twy_sw16(r0, ap1); twy_pack_hilo(v10, p10, hi, lo); dst[0][r0][sw] = hi; dst[1][r0][sw] = lo;
        sw = twy_sw16(r1, ap1); twy_pack_hilo(v11, p11, hi, lo); dst[0][r1][sw] = hi; dst[1][r1][sw] = lo;
    }
}
template <bool DUAL = true, bool S0_ONLY = false, bool ACC_L1 = false> TESSERA_FN void twy_gemm_kq_s_k64(float pk[4], float pq[4], u32 a_k, u32 a_q, u32 a_s0, u32 a_s1, u32 mb, u32 nb, float pka[4] = nullptr, float pqa[4] = nullptr) {
    u32 lane = threadIdx.x & 31u, ar = mb + (lane & 15u), br = nb + (lane & 7u);
    u32 ak_row = a_k + (ar << 8u), aq_row = a_q + (ar << 8u), bs0_row = a_s0 + (br << 8u), bs1_row = a_s1 + (br << 8u);
    u32 a_sw = ar & 7u, b_sw = br & 7u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
#pragma unroll 1
    for (u32 step = 0u; step < 8u; step++) {
        u32 b0[2], b1[2], ka[4], ab0[2], a_off = (((step << 1u) | a_c0) ^ a_sw) << 4u, b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        twy_ldm2(b0, bs0_row + b_off); if constexpr (!S0_ONLY) twy_ldm2(b1, bs1_row + b_off);
        twy_ldm4(ka, ak_row + a_off); twy_mma(pk, ka, b0); if constexpr (!S0_ONLY) twy_mma(pk, ka, b1);
        if constexpr (ACC_L1) { ab0[0] = b0[0] & 0x7FFF7FFFu; ab0[1] = b0[1] & 0x7FFF7FFFu; u32 aka[4] = {ka[0] & 0x7FFF7FFFu, ka[1] & 0x7FFF7FFFu, ka[2] & 0x7FFF7FFFu, ka[3] & 0x7FFF7FFFu}; twy_mma(pka, aka, ab0); }
        if constexpr (DUAL) { u32 qa[4]; twy_ldm4(qa, aq_row + a_off); twy_mma(pq, qa, b0); if constexpr (!S0_ONLY) twy_mma(pq, qa, b1); if constexpr (ACC_L1) { u32 aqa[4] = {qa[0] & 0x7FFF7FFFu, qa[1] & 0x7FFF7FFFu, qa[2] & 0x7FFF7FFFu, qa[3] & 0x7FFF7FFFu}; twy_mma(pqa, aqa, ab0); } }
    }
}
template <bool HILO_A> TESSERA_FN void twy_gemm_32x16_tc(float acc[4], u32 a0, u32 a1, u32 b0, u32 b1, u32 wm, u32 wn, u32 lane, u32 k_steps, u32 b_st0 = 0u) {
    u32 ar = (wm << 4u) + (lane & 15u), br = (wn << 3u) + (lane & 7u), a_sw = (ar >> 1u) & 3u, b_sw = (br >> 1u) & 3u;
    u32 ac = lane >> 4u, bc = (lane >> 3u) & 1u, ra0 = a0 + (ar << 6u), ra1 = a1 + (ar << 6u), rb0 = b0 + (br << 6u), rb1 = b1 + (br << 6u);
#pragma unroll 1
    for (u32 st = 0u; st < k_steps; st++) {
        u32 a_off = (((st << 1u) | ac) ^ a_sw) << 4u, b_off = ((((st + b_st0) << 1u) | bc) ^ b_sw) << 4u, fa0[4], fb0[2], fb1[2];
        twy_ldm4(fa0, ra0 + a_off); twy_ldm2(fb0, rb0 + b_off); twy_ldm2(fb1, rb1 + b_off);
        twy_mma(acc, fa0, fb0); twy_mma(acc, fa0, fb1);
        if constexpr (HILO_A) { u32 fa1[4]; twy_ldm4(fa1, ra1 + a_off); twy_mma(acc, fa1, fb0); }
    }
}
template <bool HALF_KD = false, bool ACC_L1 = false> TESSERA_FN void twy_gemm_state_update(float s_reg[2][TWY_NT][4], u32 a_kd0, u32 a_kd1, u32 a_u0, u32 a_u1, u32 warp, u32 s0, u32 s1, float s_l1[2][TWY_NT][4] = nullptr) {
    u32 lane = threadIdx.x & 31u, br = ((lane >> 4u) << 3u) | (lane & 7u), b_sw = (br >> 1u) & 3u, a_c0 = lane >> 4u, b_c0 = (lane >> 3u) & 1u;
    u32 ar0 = (warp << 5u) + (lane & 15u), a_sw = HALF_KD ? ((ar0 >> 2u) & 1u) : ((ar0 >> 1u) & 3u);
#pragma unroll 1
    for (u32 step = s0; step < s1; step++) {
        u32 a_off = (HALF_KD ? (a_c0 ^ a_sw) : (((step << 1u) | a_c0) ^ a_sw)) << 4u, b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u;
        u32 u0[TWY_VH][4], u1[TWY_VH][4];
#pragma unroll
        for (u32 vh = 0u; vh < TWY_VH; vh++) { u32 row_b = (vh << 4u) + br; twy_ldm4(u0[vh], a_u0 + (row_b << 6u) + b_off); twy_ldm4(u1[vh], a_u1 + (row_b << 6u) + b_off); }
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 ar = ar0 + (mi << 4u), kd0[4], kd1[4], r_off = HALF_KD ? (ar << 5u) : (ar << 6u);
            twy_ldm4(kd0, a_kd0 + r_off + a_off);
#pragma unroll
            for (u32 vh = 0u; vh < TWY_VH; vh++) {
                u32 ni = vh << 1u; twy_mma(s_reg[mi][ni], kd0, u0[vh]); twy_mma(s_reg[mi][ni + 1u], kd0, u0[vh] + 2u); twy_mma(s_reg[mi][ni], kd0, u1[vh]); twy_mma(s_reg[mi][ni + 1u], kd0, u1[vh] + 2u);
                if constexpr (ACC_L1) { u32 ak[4] = {kd0[0] & 0x7FFF7FFFu, kd0[1] & 0x7FFF7FFFu, kd0[2] & 0x7FFF7FFFu, kd0[3] & 0x7FFF7FFFu}, au[4] = {u0[vh][0] & 0x7FFF7FFFu, u0[vh][1] & 0x7FFF7FFFu, u0[vh][2] & 0x7FFF7FFFu, u0[vh][3] & 0x7FFF7FFFu}; twy_mma(s_l1[mi][ni], ak, au); twy_mma(s_l1[mi][ni + 1u], ak, au + 2u); }
            }
            twy_ldm4(kd1, a_kd1 + r_off + a_off);
#pragma unroll
            for (u32 vh = 0u; vh < TWY_VH; vh++) { u32 ni = vh << 1u; twy_mma(s_reg[mi][ni], kd1, u0[vh]); twy_mma(s_reg[mi][ni + 1u], kd1, u0[vh] + 2u); }
        }
    }
}

TESSERA_FN void twy_state_kbf(float s_reg[2][TWY_NT][4], u32 a_k, u32 a_u0, u32 a_u1, u32 warp, u32 ks) {
    u32 lane = threadIdx.x & 31u, l7 = lane & 7u, mb = (lane >> 3u) & 1u, kb = lane >> 4u;
    u32 br = ((lane >> 4u) << 3u) | l7, b_sw = (br >> 1u) & 3u, b_c0 = (lane >> 3u) & 1u;
#pragma unroll 1
    for (u32 step = 0u; step < ks; step++) {
        u32 b_off = (((step << 1u) | b_c0) ^ b_sw) << 4u, kr = a_k + ((((step << 4u) | (kb << 3u) | l7)) << 8u);
        u32 u0[TWY_VH][4], u1[TWY_VH][4];
#pragma unroll
        for (u32 vh = 0u; vh < TWY_VH; vh++) { u32 row_b = (vh << 4u) + br; twy_ldm4(u0[vh], a_u0 + (row_b << 6u) + b_off); twy_ldm4(u1[vh], a_u1 + (row_b << 6u) + b_off); }
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 f = (warp << 1u) + mi, k0[4];
            twy_ldm4t(k0, kr + ((((f << 1u) | mb) ^ l7) << 4u));
#pragma unroll
            for (u32 vh = 0u; vh < TWY_VH; vh++) { u32 ni = vh << 1u; twy_mma(s_reg[mi][ni], k0, u0[vh]); twy_mma(s_reg[mi][ni + 1u], k0, u0[vh] + 2u); twy_mma(s_reg[mi][ni], k0, u1[vh]); twy_mma(s_reg[mi][ni + 1u], k0, u1[vh] + 2u); }
        }
    }
}

TESSERA_FN void twy_pack_vbf(u32 v_bf[][16], u32 r0, u32 r1, u32 col4, u32 t, const float p[4], float scale) {
    v_bf[r0][((col4 ^ (r0 & 3u)) << 2u) | t] = twy_pack_bf16(p[0] * scale, p[1] * scale);
    v_bf[r1][((col4 ^ (r1 & 3u)) << 2u) | t] = twy_pack_bf16(p[2] * scale, p[3] * scale);
}

template <typename RowFn>
TESSERA_FN void twy_flush_vbf(void* out, const u32 v_bf[][16], RowFn row_of, u32 heads, u32 h, u32 width, u32 v_base, u32 cnt, u32 tid) {
    u32 orow = (TWY_VH == 2u) ? (tid >> 2u) : (tid >> 1u), oc4 = (TWY_VH == 2u) ? (tid & 3u) : (tid & 1u), oc8 = oc4 << 3u;
    u32 orow_id = (orow < cnt) ? row_of(orow) : 0u;
    __syncthreads();
    if (orow < cnt && v_base + oc8 < width)
        reinterpret_cast<uint4*>(out)[((u64(orow_id) * u64(heads) + u64(h)) * u64(width) + u64(v_base + oc8)) >> 3u] =
            *reinterpret_cast<const uint4*>(&v_bf[orow][(oc4 ^ (orow & 3u)) << 2u]);
}

TESSERA_FN void twy_read_v2(float2& v0, float2& v1, const u32 v_bf[][16], const void* v, u32 heads, u32 h, u32 width, u32 v_fmt, bool v_bf16_u4, u32 row0, u32 row1, u32 vb, u32 col4, u32 r0, u32 r1, u32 c0, u32 c1, u32 cnt, u32 t) {
    v0 = make_float2(0.0f, 0.0f); v1 = make_float2(0.0f, 0.0f);
    if (v_bf16_u4) {
        u32 w0 = v_bf[r0][((col4 ^ (r0 & 3u)) << 2u) | t], w1 = v_bf[r1][((col4 ^ (r1 & 3u)) << 2u) | t];
        v0 = make_float2(prim::from_bf16(u16(w0)), prim::from_bf16(u16(w0 >> 16u)));
        v1 = make_float2(prim::from_bf16(u16(w1)), prim::from_bf16(u16(w1 >> 16u)));
    } else {
        if (r0 < cnt && vb + c0 < width) { u64 off = (u64(row0) * u64(heads) + u64(h)) * u64(width) + u64(vb + c0); v0 = (vb + c1 < width && (off & 1ull) == 0ull) ? twy_load_pair(v, off >> 1u, v_fmt) : make_float2(twy_load_io(v, off, v_fmt), (vb + c1 < width) ? twy_load_io(v, off + 1ull, v_fmt) : 0.0f); }
        if (r1 < cnt && vb + c0 < width) { u64 off = (u64(row1) * u64(heads) + u64(h)) * u64(width) + u64(vb + c0); v1 = (vb + c1 < width && (off & 1ull) == 0ull) ? twy_load_pair(v, off >> 1u, v_fmt) : make_float2(twy_load_io(v, off, v_fmt), (vb + c1 < width) ? twy_load_io(v, off + 1ull, v_fmt) : 0.0f); }
    }
}

template <typename TcS>
TESSERA_FN void twy_solve_vtile(
    TcS& tc, const u32 v_bf[TWY_CHUNK][16], u32 u_hilo[2][32][TWY_STRIDE_U],
    float pq[4], const float pk[4], const void* v,
    u32 heads, u32 h, u32 width, u32 v_fmt, bool v_bf16_u4,
    u32 row0, u32 row1, float eg0, float eg1, float br0, float br1,
    float cd0, float cd1, bool need_state,
    u32 vh, u32 v_base, u32 r0, u32 r1, u32 c0, u32 c1, u32 cnt,
    u32 ap0, u32 g, u32 t, u32 wm, u32 wn, u32 lane, u32 ks) {
    u32 vb = v_base + (vh << 4u), col4 = (vh << 1u) | wn;
    pq[0] *= eg0; pq[1] *= eg0; pq[2] *= eg1; pq[3] *= eg1;
    float2 v0, v1;
    twy_read_v2(v0, v1, v_bf, v, heads, h, width, v_fmt, v_bf16_u4, row0, row1, vb, col4, r0, r1, c0, c1, cnt, t);
    bool ok0 = (r0 < cnt && vb + c0 < width), ok1 = (r1 < cnt && vb + c0 < width), okc1 = (vb + c1 < width);
    twy_shfl_pack4(tc.rhs_hilo, 0u, ap0, c0, c1, g,
        ok0 ? (br0 * (v0.x - eg0 * pk[0])) : 0.0f, (ok0 && okc1) ? (br0 * (v0.y - eg0 * pk[1])) : 0.0f,
        ok1 ? (br1 * (v1.x - eg1 * pk[2])) : 0.0f, (ok1 && okc1) ? (br1 * (v1.y - eg1 * pk[3])) : 0.0f);
    __syncthreads();
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    twy_gemm_32x16_tc<true>(u_acc, twy_smem_addr(&tc.l_hi[0][0]), twy_smem_addr(&tc.l_lo[0][0]),
        twy_smem_addr(&tc.rhs_hilo[0][0][0]), twy_smem_addr(&tc.rhs_hilo[1][0][0]), wm, wn, lane, (wm == 0u) ? 1u : ks);
    twy_shfl_pack4(u_hilo, vh << 4u, ap0, c0, c1, g,
        (r0 < cnt) ? u_acc[0] : 0.0f, (r0 < cnt) ? u_acc[1] : 0.0f,
        (r1 < cnt) ? u_acc[2] : 0.0f, (r1 < cnt) ? u_acc[3] : 0.0f);
    __syncthreads();
    twy_gemm_32x16_tc<false>(pq, twy_smem_addr(&tc.cq_bf[0][0]), 0u,
        twy_smem_addr(&u_hilo[0][vh << 4u][0]), twy_smem_addr(&u_hilo[1][vh << 4u][0]), wm, wn, lane, (wm == 0u) ? 1u : ks);
    if (need_state) {
        __syncthreads();
        twy_shfl_pack4(u_hilo, vh << 4u, ap0, c0, c1, g,
            (r0 < cnt) ? (u_acc[0] * cd0) : 0.0f, (r0 < cnt) ? (u_acc[1] * cd0) : 0.0f,
            (r1 < cnt) ? (u_acc[2] * cd1) : 0.0f, (r1 < cnt) ? (u_acc[3] * cd1) : 0.0f);
    }
}

template <u32 N> struct TwyVec;
template <> struct TwyVec<4u> {
    using T = float4;
    static TESSERA_FN T zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
    static TESSERA_FN T ld(const float* p, u64 pol) { return twy_ld_f4(p, pol); }
    static TESSERA_FN void st(float* p, T v, u64 pol) { twy_st_f4(p, v, pol); }
    static TESSERA_FN T ld_sc(const float* p, u32 j, u32 w) { return make_float4(p[0], (j + 1u < w) ? p[1] : 0.0f, (j + 2u < w) ? p[2] : 0.0f, (j + 3u < w) ? p[3] : 0.0f); }
    static TESSERA_FN void st_sc(float* p, T v, u32 j, u32 w) { p[0] = v.x; if (j + 1u < w) p[1] = v.y; if (j + 2u < w) p[2] = v.z; if (j + 3u < w) p[3] = v.w; }
    static TESSERA_FN void sc_acc(T& s, float f, float k, T& a) { s.x *= f; s.y *= f; s.z *= f; s.w *= f; a.x = fmaf(s.x, k, a.x); a.y = fmaf(s.y, k, a.y); a.z = fmaf(s.z, k, a.z); a.w = fmaf(s.w, k, a.w); }
    static TESSERA_FN void upd(T& s, float k, T c) { s.x = fmaf(k, c.x, s.x); s.y = fmaf(k, c.y, s.y); s.z = fmaf(k, c.z, s.z); s.w = fmaf(k, c.w, s.w); }
    static TESSERA_FN void acc_q(const T& s, float q, T& o) { o.x = fmaf(s.x, q, o.x); o.y = fmaf(s.y, q, o.y); o.z = fmaf(s.z, q, o.z); o.w = fmaf(s.w, q, o.w); }
    static TESSERA_FN void upd_q(T& s, float k, float q, T c, T& o) { upd(s, k, c); acc_q(s, q, o); }
    static TESSERA_FN void wred(T& v) { v.x = twy_wred(v.x); v.y = twy_wred(v.y); v.z = twy_wred(v.z); v.w = twy_wred(v.w); }
    static TESSERA_FN T sum4(const T r[4][8], u32 j) { T s = r[0][j]; for (u32 w = 1u; w < 4u; w++) { T t = r[w][j]; s.x += t.x; s.y += t.y; s.z += t.z; s.w += t.w; } return s; }
    static TESSERA_FN T sub_sc(T v, T a, float b) { return make_float4((v.x - a.x) * b, (v.y - a.y) * b, (v.z - a.z) * b, (v.w - a.w) * b); }
    static TESSERA_FN T mul(T v, float sc) { return make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc); }
    static TESSERA_FN void emit(void* out, u64 ob, T v, u32 j, u32 w, u32 fmt, bool bf_u4) {
        if (bf_u4 && j + 4u <= w) reinterpret_cast<uint2*>(out)[ob >> 2u] = make_uint2(twy_pack_bf16(v.x, v.y), twy_pack_bf16(v.z, v.w));
        else { twy_store_pair(out, ob, v.x, v.y, fmt, j + 1u < w); if (j + 2u < w) twy_store_pair(out, ob + 2ull, v.z, v.w, fmt, j + 3u < w); }
    }
};
template <> struct TwyVec<2u> {
    using T = float2;
    static TESSERA_FN T zero() { return make_float2(0.0f, 0.0f); }
    static TESSERA_FN T ld(const float* p, u64 pol) { return twy_ld_f2(p, pol); }
    static TESSERA_FN void st(float* p, T v, u64 pol) { twy_st_f2(p, v, pol); }
    static TESSERA_FN T ld_sc(const float* p, u32 j, u32 w) { return make_float2(p[0], (j + 1u < w) ? p[1] : 0.0f); }
    static TESSERA_FN void st_sc(float* p, T v, u32 j, u32 w) { p[0] = v.x; if (j + 1u < w) p[1] = v.y; }
    static TESSERA_FN void sc_acc(T& s, float f, float k, T& a) { s.x *= f; s.y *= f; a.x = fmaf(s.x, k, a.x); a.y = fmaf(s.y, k, a.y); }
    static TESSERA_FN void upd(T& s, float k, T c) { s.x = fmaf(k, c.x, s.x); s.y = fmaf(k, c.y, s.y); }
    static TESSERA_FN void acc_q(const T& s, float q, T& o) { o.x = fmaf(s.x, q, o.x); o.y = fmaf(s.y, q, o.y); }
    static TESSERA_FN void upd_q(T& s, float k, float q, T c, T& o) { upd(s, k, c); acc_q(s, q, o); }
    static TESSERA_FN void wred(T& v) { v.x = twy_wred(v.x); v.y = twy_wred(v.y); }
    static TESSERA_FN T sum4(const T r[4][8], u32 j) { T s = r[0][j]; for (u32 w = 1u; w < 4u; w++) { T t = r[w][j]; s.x += t.x; s.y += t.y; } return s; }
    static TESSERA_FN T sub_sc(T v, T a, float b) { return make_float2((v.x - a.x) * b, (v.y - a.y) * b); }
    static TESSERA_FN T mul(T v, float sc) { return make_float2(v.x * sc, v.y * sc); }
    static TESSERA_FN void emit(void* out, u64 ob, T v, u32 j, u32 w, u32 fmt, bool) { twy_store_pair(out, ob, v.x, v.y, fmt, j + 1u < w); }
};
TESSERA_FN u32 twy_fast_row(u32 base, u32 mask, const u32* dst, u32 r) {
    if (mask == 0u) return dst[r];
    u32 f = u32(__ffs(mask) - 1), ms = mask >> f;
    return base + (((ms & (ms + 1u)) == 0u) ? (f + r) : twy_nth_bit(mask, r));
}

// Compact shared workspaces for dedicated short-chunk fast kernels.
template <bool COMMIT> struct alignas(16) TwyFastSmem;
template <> struct alignas(16) TwyFastSmem<false> {
    float sk[8][TWY_DK], sq[8][TWY_DK], sv[384];
    float fade[8], rate[8], last_o[16];
    u32 pos[8], row_dst[8], meta[4];
};
template <> struct alignas(16) TwyFastSmem<true> {
    float sk[TWY_FAST_MAX][TWY_DK], sv[384];
    float fade[TWY_FAST_MAX], rate[TWY_FAST_MAX];
    u32 pos[TWY_FAST_MAX], row_dst[TWY_FAST_MAX], meta[4];
};
static_assert(sizeof(TwyFastSmem<false>) == 9936u && sizeof(TwyFastSmem<true>) == 10000u, "TwyFastSmem");
TESSERA_FN float* twy_fast_sq(TwyFastSmem<false>& sm) { return &sm.sq[0][0]; }
TESSERA_FN float* twy_fast_sq(TwyFastSmem<true>&) { return nullptr; }
TESSERA_FN float* twy_fast_lo(TwyFastSmem<false>& sm) { return sm.last_o; }
TESSERA_FN float* twy_fast_lo(TwyFastSmem<true>&) { return nullptr; }

template <bool COMMIT, u32 VTILE>
TESSERA_FN void twy_fast_load(
    float* sk, float* sq, float* sv, float* s_fade, float* s_rate, u32* s_pos, u32* row_dst,
    u32 row_base, u32 row_mask, u32 pos_lane, bool have_pl, const void* q, const void* k, const void* v,
    const void* decay, const void* rate, const u32* positions,
    u32 heads, u32 kv_heads, u32 width, u32 h, u32 kh, u32 v_base,
    u32 cnt, u32 io_mask, bool bf16_u4, bool v_bf16_u4, u32 tid, u32 warp, u32 lane) {
    u32 q_fmt = io_mask & 3u, k_fmt = (io_mask >> 2u) & 3u, v_fmt = (io_mask >> 4u) & 3u;
    u32 g_fmt = (io_mask >> 6u) & 3u, r_fmt = (io_mask >> 8u) & 3u;
    if (warp == 0u) {
        u32 f = (row_mask != 0u) ? u32(__ffs(row_mask) - 1) : 0u;
        u32 ms = (row_mask != 0u) ? (row_mask >> f) : 0u;
        u32 rel = (lane < cnt && row_mask != 0u) ? (((ms & (ms + 1u)) == 0u) ? (f + lane) : twy_nth_bit(row_mask, lane)) : 0u;
        u32 rr = (lane < cnt) ? ((row_mask != 0u) ? (row_base + rel) : row_dst[lane]) : 0u;
        u32 pv = have_pl ? __shfl_sync(0xFFFFFFFFu, pos_lane, rel) : ((lane < cnt) ? positions[rr] : 0u);
        if (lane < cnt) {
            if (row_mask != 0u) row_dst[lane] = rr;
            s_pos[lane] = pv;
            u64 rh = u64(rr) * u64(heads) + u64(h);
            s_fade[lane] = expf(twy_load_io(decay, rh, g_fmt));
            s_rate[lane] = twy_load_io(rate, rh, r_fmt);
        }
    }
    if (bf16_u4) {
        u32 r = tid >> 4u, c4 = tid & 15u;
        auto load_kq8 = [&](u32 rr) {
            u64 idx4 = (u64(twy_fast_row(row_base, row_mask, row_dst, rr)) * u64(kv_heads) + u64(kh)) * 16ull + u64(c4);
            u32 bo = (rr << 7u) + (c4 << 3u);
            uint4 kv = reinterpret_cast<const uint4*>(k)[idx4];
            *reinterpret_cast<float4*>(sk + bo) = make_float4(prim::from_bf16(u16(kv.x)), prim::from_bf16(u16(kv.x >> 16u)), prim::from_bf16(u16(kv.y)), prim::from_bf16(u16(kv.y >> 16u)));
            *reinterpret_cast<float4*>(sk + bo + 4u) = make_float4(prim::from_bf16(u16(kv.z)), prim::from_bf16(u16(kv.z >> 16u)), prim::from_bf16(u16(kv.w)), prim::from_bf16(u16(kv.w >> 16u)));
            if constexpr (!COMMIT) {
                uint4 qv = reinterpret_cast<const uint4*>(q)[idx4];
                *reinterpret_cast<float4*>(sq + bo) = make_float4(prim::from_bf16(u16(qv.x)), prim::from_bf16(u16(qv.x >> 16u)), prim::from_bf16(u16(qv.y)), prim::from_bf16(u16(qv.y >> 16u)));
                *reinterpret_cast<float4*>(sq + bo + 4u) = make_float4(prim::from_bf16(u16(qv.z)), prim::from_bf16(u16(qv.z >> 16u)), prim::from_bf16(u16(qv.w)), prim::from_bf16(u16(qv.w >> 16u)));
            }
        };
        if (r < cnt) load_kq8(r);
        if constexpr (COMMIT) if (cnt > 8u && r + 8u < cnt) load_kq8(r + 8u);
    } else {
        for (u32 r = 0u; r < cnt; r++) {
            u64 kq = (u64(twy_fast_row(row_base, row_mask, row_dst, r)) * u64(kv_heads) + u64(kh)) * 128ull + u64(tid);
            sk[(r << 7u) + tid] = twy_load_io(k, kq, k_fmt);
            if constexpr (!COMMIT) sq[(r << 7u) + tid] = twy_load_io(q, kq, q_fmt);
        }
    }
    if (v_bf16_u4) {
        u32 vr = (VTILE == 32u) ? (tid >> 2u) : (tid >> 1u), vc4 = (VTILE == 32u) ? (tid & 3u) : (tid & 1u), vc8 = vc4 << 3u;
        if (vr < cnt) {
            uint4 vv = (v_base + vc8 < width) ? reinterpret_cast<const uint4*>(v)[((u64(twy_fast_row(row_base, row_mask, row_dst, vr)) * u64(heads) + u64(h)) * u64(width) + u64(v_base + vc8)) >> 3u] : make_uint4(0u, 0u, 0u, 0u);
            u32 vo = vr * VTILE + vc8;
            *reinterpret_cast<float4*>(sv + vo) = make_float4(prim::from_bf16(u16(vv.x)), prim::from_bf16(u16(vv.x >> 16u)), prim::from_bf16(u16(vv.y)), prim::from_bf16(u16(vv.y >> 16u)));
            *reinterpret_cast<float4*>(sv + vo + 4u) = make_float4(prim::from_bf16(u16(vv.z)), prim::from_bf16(u16(vv.z >> 16u)), prim::from_bf16(u16(vv.w)), prim::from_bf16(u16(vv.w >> 16u)));
        }
    } else if (tid < VTILE) {
        for (u32 r = 0u; r < cnt; r++) sv[r * VTILE + tid] = (v_base + tid < width) ? twy_load_io(v, (u64(twy_fast_row(row_base, row_mask, row_dst, r)) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid), v_fmt) : 0.0f;
    }
}

template <bool COMMIT, u32 F_VEC, u32 VTILE>
TESSERA_FN void twy_fast_step(
    typename TwyVec<F_VEC>::T st[8], bool& seen, u32& prev_pos, float* last_o_sm,
    const float* sk, const float* sq, float* sv, const float* s_fade, const float* s_rate,
    const u32* s_pos, u32 cnt) {
    using V = TwyVec<F_VEC>; using T = typename V::T;
    constexpr u32 RED_OFF = (COMMIT ? TWY_FAST_MAX : 8u) * VTILE, RED_STRIDE = 64u * F_VEC;
    auto (*red_a)[4][8] = reinterpret_cast<T (*)[4][8]>(sv + RED_OFF);
    auto (*red_o)[4][8] = reinterpret_cast<T (*)[4][8]>(sv + RED_OFF + RED_STRIDE);
    u32 tid = threadIdx.x, warp = tid >> 5u, j_sub = tid & 7u, i_sub = (tid >> 3u) & 3u, i_part = tid >> 3u;
    u32 i_base = i_part << 3u, j_off = j_sub * F_VEC;
    u32 buf = 0u, o_step = 0u, o_buf = 0u;
    bool has_o = false;
#pragma unroll 1
    for (u32 step = 0u; step < cnt; step++) {
        u32 pos = s_pos[step];
        if (seen && pos == prev_pos) {
            if constexpr (!COMMIT) {
                if (has_o) {
                    __syncthreads();
                    if (i_part == 0u) {
                        T lv = V::sum4(red_o[o_buf], j_sub);
                        *reinterpret_cast<T*>(last_o_sm + j_off) = lv;
                        *reinterpret_cast<T*>(sv + o_step * VTILE + j_off) = lv;
                    }
                    has_o = false;
                }
                if (i_part == 0u) *reinterpret_cast<T*>(sv + step * VTILE + j_off) = *reinterpret_cast<const T*>(last_o_sm + j_off);
            }
            continue;
        }
        if (seen && pos == 0u && prev_pos != 0u) {
#pragma unroll
            for (u32 u = 0u; u < 8u; u++) st[u] = V::zero();
        }
        float fade = s_fade[step];
        const float* ks_p = sk + (step << 7u) + i_base;
        T acc = V::zero();
        float4 k0 = *reinterpret_cast<const float4*>(ks_p), k1 = *reinterpret_cast<const float4*>(ks_p + 4u);
        V::sc_acc(st[0], fade, k0.x, acc); V::sc_acc(st[1], fade, k0.y, acc); V::sc_acc(st[2], fade, k0.z, acc); V::sc_acc(st[3], fade, k0.w, acc);
        V::sc_acc(st[4], fade, k1.x, acc); V::sc_acc(st[5], fade, k1.y, acc); V::sc_acc(st[6], fade, k1.z, acc); V::sc_acc(st[7], fade, k1.w, acc);
        V::wred(acc);
        if (i_sub == 0u) red_a[buf][warp][j_sub] = acc;
        __syncthreads();
        if constexpr (!COMMIT) {
            if (has_o && i_part == 0u) {
                T lv = V::sum4(red_o[o_buf], j_sub);
                *reinterpret_cast<T*>(last_o_sm + j_off) = lv; *reinterpret_cast<T*>(sv + o_step * VTILE + j_off) = lv;
            }
            has_o = false;
        }
        T dv = V::sub_sc(*reinterpret_cast<const T*>(sv + step * VTILE + j_off), V::sum4(red_a[buf], j_sub), s_rate[step]);
        const float* ks2 = sk + (step << 7u) + i_base;
        float4 u0 = *reinterpret_cast<const float4*>(ks2), u1 = *reinterpret_cast<const float4*>(ks2 + 4u);
        V::upd(st[0], u0.x, dv); V::upd(st[1], u0.y, dv); V::upd(st[2], u0.z, dv); V::upd(st[3], u0.w, dv);
        V::upd(st[4], u1.x, dv); V::upd(st[5], u1.y, dv); V::upd(st[6], u1.z, dv); V::upd(st[7], u1.w, dv);
        if constexpr (!COMMIT) {
            const float* qs_p = sq + (step << 7u) + i_base;
            T o = V::zero();
            float4 q0 = *reinterpret_cast<const float4*>(qs_p), q1 = *reinterpret_cast<const float4*>(qs_p + 4u);
            V::acc_q(st[0], q0.x, o); V::acc_q(st[1], q0.y, o); V::acc_q(st[2], q0.z, o); V::acc_q(st[3], q0.w, o);
            V::acc_q(st[4], q1.x, o); V::acc_q(st[5], q1.y, o); V::acc_q(st[6], q1.z, o); V::acc_q(st[7], q1.w, o);
            V::wred(o);
            if (i_sub == 0u) red_o[buf][warp][j_sub] = o;
            has_o = true; o_step = step; o_buf = buf;
        }
        prev_pos = pos; seen = true; buf ^= 1u;
    }
    if constexpr (!COMMIT) {
        if (has_o) {
            __syncthreads();
            if (i_part == 0u) {
                T lv = V::sum4(red_o[o_buf], j_sub);
                *reinterpret_cast<T*>(last_o_sm + j_off) = lv;
                *reinterpret_cast<T*>(sv + o_step * VTILE + j_off) = lv;
            }
        }
    }
}

template <u32 VTILE>
TESSERA_FN void twy_fast_flush_out(
    const float* sv, const u32* row_dst, void* out, float scale,
    u32 heads, u32 width, u32 h, u32 v_base, u32 cnt, u32 io_mask) {
    u32 tid = threadIdx.x, o_fmt = (io_mask >> 10u) & 3u;
    bool bf_u4 = (o_fmt == 1u && (width & 7u) == 0u && (reinterpret_cast<u64>(out) & 15ull) == 0ull);
    __syncthreads();
    if (bf_u4) {
        u32 r = (VTILE == 32u) ? (tid >> 2u) : (tid >> 1u), c4 = (VTILE == 32u) ? (tid & 3u) : (tid & 1u), c8 = c4 << 3u;
        if (r < cnt && v_base + c8 < width) {
            const float* sp = sv + r * VTILE + c8;
            float4 a = *reinterpret_cast<const float4*>(sp), b = *reinterpret_cast<const float4*>(sp + 4u);
            reinterpret_cast<uint4*>(out)[((u64(row_dst[r]) * u64(heads) + u64(h)) * u64(width) + u64(v_base + c8)) >> 3u] =
                make_uint4(twy_pack_bf16(a.x * scale, a.y * scale), twy_pack_bf16(a.z * scale, a.w * scale),
                    twy_pack_bf16(b.x * scale, b.y * scale), twy_pack_bf16(b.z * scale, b.w * scale));
        }
    } else {
        constexpr u32 PAIRS = VTILE >> 1u, PSHIFT = (VTILE == 32u) ? 4u : 3u;
        u32 r = tid >> PSHIFT, c2 = (tid & (PAIRS - 1u)) << 1u;
        if (r < cnt && v_base + c2 < width) {
            const float* sp = sv + r * VTILE + c2;
            twy_store_pair(out, (u64(row_dst[r]) * u64(heads) + u64(h)) * u64(width) + u64(v_base + c2),
                sp[0] * scale, sp[1] * scale, o_fmt, v_base + c2 + 1u < width);
        }
    }
}

template <u32 F_VEC>
TESSERA_FN void twy_fast_ld_s(typename TwyVec<F_VEC>::T st[8], const float* state, u64 state_base, u32 width, u32 i_base, u32 j_off, u32 j_col, bool zero_init) {
    using V = TwyVec<F_VEC>;
    bool active = (j_col < width);
    bool aligned = ((width & (F_VEC - 1u)) == 0u) && (j_col + F_VEC <= width);
    if (zero_init || !active) {
#pragma unroll
        for (u32 u = 0u; u < 8u; u++) st[u] = V::zero();
    } else if (aligned && ((reinterpret_cast<u64>(state + state_base) & (F_VEC * 4ull - 1ull)) == 0ull)) {
        u64 pol = twy_evict_pol();
        const float* sb = state + state_base + u64(i_base) * u64(width) + u64(j_off);
#pragma unroll
        for (u32 u = 0u; u < 8u; u++) st[u] = V::ld(sb + u64(u) * u64(width), pol);
    } else {
        const float* sb = state + state_base + u64(i_base) * u64(width) + u64(j_off);
#pragma unroll
        for (u32 u = 0u; u < 8u; u++) st[u] = V::ld_sc(sb + u64(u) * u64(width), j_col, width);
    }
}

template <u32 F_VEC>
TESSERA_FN void twy_fast_st_s(const typename TwyVec<F_VEC>::T st[8], float* keep, u64 state_base, u32 width, u32 i_base, u32 j_off, u32 j_col) {
    using V = TwyVec<F_VEC>;
    bool aligned = ((width & (F_VEC - 1u)) == 0u) && (j_col + F_VEC <= width);
    float* kb = keep + state_base + u64(i_base) * u64(width) + u64(j_off);
    if (aligned && ((reinterpret_cast<u64>(keep + state_base) & (F_VEC * 4ull - 1ull)) == 0ull)) {
        u64 pol = twy_evict_pol();
#pragma unroll
        for (u32 u = 0u; u < 8u; u++) V::st(kb + u64(u) * u64(width), st[u], pol);
    } else {
#pragma unroll
        for (u32 u = 0u; u < 8u; u++) V::st_sc(kb + u64(u) * u64(width), st[u], j_col, width);
    }
}

// Coalesced short-chunk recurrence with pipelined warp reductions.
template <bool COMMIT>
TESSERA_FN void twy_fast_seq(
    float* sk, float* sq, float* sv, float* s_fade, float* s_rate, u32* s_pos, u32* row_dst,
    u32 row_base, u32 row_mask, u32 pos_lane, const void* q, const void* k, const void* v,
    const void* decay, const void* rate, const u32* positions,
    const float* state, void* out, float* keep, float scale,
    u32 heads, u32 kv_heads, u32 width, u32 h, u32 kh, u32 v_base, u64 state_base,
    u32 store, u32 cnt, bool zero_init, u32 io_mask,
    bool bf16_u4, bool v_bf16_u4, bool, u32 tid, u32 warp, u32 lane) {
    constexpr u32 F_VEC = (TWY_VH == 2u) ? 4u : 2u;
    using T = typename TwyVec<F_VEC>::T;
    twy_fast_load<COMMIT, TWY_VTILE>(sk, sq, sv, s_fade, s_rate, s_pos, row_dst, row_base, row_mask, pos_lane,
        row_mask != 0u, q, k, v, decay, rate, positions, heads, kv_heads, width, h, kh, v_base,
        cnt, io_mask, bf16_u4, v_bf16_u4, tid, warp, lane);
    u32 i_base = (tid >> 3u) << 3u, j_off = (tid & 7u) * F_VEC, j_col = v_base + j_off;
    T st[8];
    bool seen = false; u32 prev_pos = 0xFFFFFFFFu;
    twy_fast_ld_s<F_VEC>(st, state, state_base, width, i_base, j_off, j_col, zero_init);
    __syncthreads();
    twy_fast_step<COMMIT, F_VEC, TWY_VTILE>(st, seen, prev_pos, COMMIT ? nullptr : (sv + 768u),
        sk, sq, sv, s_fade, s_rate, s_pos, cnt);
    if ((COMMIT || store != 0u) && j_col < width && seen)
        twy_fast_st_s<F_VEC>(st, keep, state_base, width, i_base, j_off, j_col);
    if constexpr (!COMMIT)
        twy_fast_flush_out<TWY_VTILE>(sv, row_dst, out, scale, heads, width, h, v_base, cnt, io_mask);
}

TESSERA_FN u32 twy_fast_scan(
    const u32* slots, const u32* positions, u32 s, u32& cursor, u32 end_row,
    u32 tile_lim, u32* row_dst, u32* meta, u32 warp, u32 lane, bool& zero_first) {
    if (warp == 0u) {
        u32 c = 0u, cur = cursor;
        while (cur < end_row && c < tile_lim) {
            u32 base = cur, idx = base + lane;
            bool hit = (idx < end_row) && (slots[idx] == s);
            u32 mk = __ballot_sync(0xFFFFFFFFu, hit);
            if (mk == 0u) { cur = (base + 32u < end_row) ? (base + 32u) : end_row; continue; }
            while (mk != 0u && c < tile_lim) {
                u32 bit = u32(__ffs(int(mk)) - 1); mk &= mk - 1u;
                if (lane == 0u) row_dst[c] = base + bit;
                c++; cur = base + bit + 1u;
            }
            if (mk == 0u && c < tile_lim) cur = (base + 32u < end_row) ? (base + 32u) : end_row;
        }
        if (lane == 0u) {
            meta[0] = c; meta[1] = cur;
            meta[2] = (c > 0u && positions[row_dst[0]] == 0u) ? 1u : 0u;
        }
    }
    __syncthreads();
    cursor = meta[1];
    zero_first = (meta[2] != 0u);
    return meta[0];
}

template <bool COMMIT>
TESSERA_FN void twy_fast_slot(
    TwyFastSmem<COMMIT>& sm, u32 s, u32 row_base, u32 row_mask, u32 pos_lane, u32 cursor, u32 end_row,
    const void* q, const void* k, const void* v, const void* decay, const void* rate,
    const u32* slots, const u32* positions, const float* state, void* out, float* keep, float scale,
    u32 heads, u32 kv_heads, u32 width, u32 h, u32 v_base, u32 store, u32 io_mask) {
    constexpr u32 TILE = COMMIT ? TWY_FAST_MAX : 8u, F_VEC = 2u;
    using T = typename TwyVec<F_VEC>::T;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 i_base = (tid >> 3u) << 3u, j_off = (tid & 7u) * F_VEC, j_col = v_base + j_off;
    u32 kh = h / (heads / kv_heads), q_fmt = io_mask & 3u, k_fmt = (io_mask >> 2u) & 3u, v_fmt = (io_mask >> 4u) & 3u;
    u64 qk_bits = COMMIT ? reinterpret_cast<u64>(k) : (reinterpret_cast<u64>(k) | reinterpret_cast<u64>(q));
    bool bf16_u4 = (k_fmt == 1u && (COMMIT || q_fmt == 1u) && (qk_bits & 15ull) == 0ull);
    bool v_bf16_u4 = (v_fmt == 1u && (width & 7u) == 0u && (reinterpret_cast<u64>(v) & 15ull) == 0ull);
    u64 sb = (u64(s) * u64(heads) + u64(h)) * u64(TWY_DK) * u64(width) + u64(v_base);
    bool seen = false;
    u32 prev_pos = 0xFFFFFFFFu, rem_mask = row_mask;
    if constexpr (COMMIT) {
        T st[8];
        bool first_tile = true;
        for (;;) {
            u32 t_mask = 0u, cnt = 0u; bool zero0 = false;
            if (row_mask != 0u) {
                if (rem_mask == 0u) break;
                u32 pc = u32(__popc(rem_mask));
                if (pc <= TILE) { t_mask = rem_mask; rem_mask = 0u; cnt = pc; }
                else { u32 cut = twy_nth_bit(rem_mask, TILE); t_mask = rem_mask & ((1u << cut) - 1u); rem_mask &= ~t_mask; cnt = TILE; }
                if (first_tile) zero0 = (__shfl_sync(0xFFFFFFFFu, pos_lane, u32(__ffs(t_mask) - 1)) == 0u);
                if (!first_tile) __syncthreads();
            } else {
                if (cursor >= end_row) break;
                if (!first_tile) __syncthreads();
                cnt = twy_fast_scan(slots, positions, s, cursor, end_row, TILE, sm.row_dst, sm.meta, warp, lane, zero0);
                if (cnt == 0u) break;
            }
            twy_fast_load<true, TWY_FAST_VTILE>(&sm.sk[0][0], nullptr, sm.sv, sm.fade, sm.rate, sm.pos, sm.row_dst,
                row_base, t_mask, pos_lane, first_tile && t_mask != 0u, q, k, v, decay, rate, positions,
                heads, kv_heads, width, h, kh, v_base, cnt, io_mask, bf16_u4, v_bf16_u4, tid, warp, lane);
            if (first_tile) {
                twy_fast_ld_s<F_VEC>(st, state, sb, width, i_base, j_off, j_col, zero0);
                first_tile = false;
            }
            __syncthreads();
            twy_fast_step<true, F_VEC, TWY_FAST_VTILE>(st, seen, prev_pos, nullptr,
                &sm.sk[0][0], nullptr, sm.sv, sm.fade, sm.rate, sm.pos, cnt);
        }
        if (j_col < width && seen) twy_fast_st_s<F_VEC>(st, keep, sb, width, i_base, j_off, j_col);
    } else {
        u32 t_mask = 0u, cnt = 0u; bool zero0 = false;
        if (row_mask != 0u) {
            u32 pc = u32(__popc(rem_mask));
            if (pc <= TILE) { t_mask = rem_mask; rem_mask = 0u; cnt = pc; }
            else { u32 cut = twy_nth_bit(rem_mask, TILE); t_mask = rem_mask & ((1u << cut) - 1u); rem_mask &= ~t_mask; cnt = TILE; }
            zero0 = (__shfl_sync(0xFFFFFFFFu, pos_lane, u32(__ffs(t_mask) - 1)) == 0u);
        } else {
            cnt = twy_fast_scan(slots, positions, s, cursor, end_row, TILE, sm.row_dst, sm.meta, warp, lane, zero0);
            if (cnt == 0u) return;
        }
        twy_fast_load<false, TWY_FAST_VTILE>(&sm.sk[0][0], twy_fast_sq(sm), sm.sv, sm.fade, sm.rate, sm.pos, sm.row_dst,
            row_base, t_mask, pos_lane, t_mask != 0u, q, k, v, decay, rate, positions,
            heads, kv_heads, width, h, kh, v_base, cnt, io_mask, bf16_u4, v_bf16_u4, tid, warp, lane);
        T st[8];
        twy_fast_ld_s<F_VEC>(st, state, sb, width, i_base, j_off, j_col, zero0);
        __syncthreads();
        twy_fast_step<false, F_VEC, TWY_FAST_VTILE>(st, seen, prev_pos, twy_fast_lo(sm),
            &sm.sk[0][0], twy_fast_sq(sm), sm.sv, sm.fade, sm.rate, sm.pos, cnt);
        bool more = (row_mask != 0u) ? (rem_mask != 0u) : (cursor < end_row);
        if (!more) {
            if (store != 0u && j_col < width && seen) twy_fast_st_s<F_VEC>(st, keep, sb, width, i_base, j_off, j_col);
            twy_fast_flush_out<TWY_FAST_VTILE>(sm.sv, sm.row_dst, out, scale, heads, width, h, v_base, cnt, io_mask);
            return;
        }
        // Skewed rollover tail when one slot owns >8 verify rows.
        twy_fast_flush_out<TWY_FAST_VTILE>(sm.sv, sm.row_dst, out, scale, heads, width, h, v_base, cnt, io_mask);
        u32 g_fmt = (io_mask >> 6u) & 3u, r_fmt = (io_mask >> 8u) & 3u, o_fmt = (io_mask >> 10u) & 3u;
        for (;;) {
            u32 rr = 0xFFFFFFFFu;
            if (row_mask != 0u) {
                if (rem_mask == 0u) break;
                u32 bit = u32(__ffs(rem_mask) - 1); rem_mask &= rem_mask - 1u; rr = row_base + bit;
            } else {
                while (cursor < end_row && slots[cursor] != s) cursor++;
                if (cursor >= end_row) break;
                rr = cursor++;
            }
            __syncthreads();
            if (tid == 0u) {
                sm.row_dst[0] = rr; sm.pos[0] = positions[rr]; u64 rh = u64(rr) * u64(heads) + u64(h);
                sm.fade[0] = expf(twy_load_io(decay, rh, g_fmt)); sm.rate[0] = twy_load_io(rate, rh, r_fmt);
            }
            u64 kq = (u64(rr) * u64(kv_heads) + u64(kh)) * 128ull + u64(tid);
            sm.sk[0][tid] = twy_load_io(k, kq, k_fmt); sm.sq[0][tid] = twy_load_io(q, kq, q_fmt);
            if (tid < TWY_FAST_VTILE) sm.sv[tid] = (v_base + tid < width) ? twy_load_io(v, (u64(rr) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid), v_fmt) : 0.0f;
            __syncthreads();
            twy_fast_step<false, F_VEC, TWY_FAST_VTILE>(st, seen, prev_pos, twy_fast_lo(sm), &sm.sk[0][0], twy_fast_sq(sm), sm.sv, sm.fade, sm.rate, sm.pos, 1u);
            __syncthreads();
            if (tid < TWY_FAST_VTILE && v_base + tid < width) twy_store_io(out, (u64(rr) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid), sm.sv[tid] * scale, o_fmt);
        }
        if (store != 0u && j_col < width && seen) twy_fast_st_s<F_VEC>(st, keep, sb, width, i_base, j_off, j_col);
    }
}

// Low-SMEM persistent-slot driver for short-chunk verify and commit.
template <bool COMMIT>
TESSERA_FN void twy_fast_run(
    const void* q, const void* k, const void* v, const void* decay, const void* rate,
    const u32* slots, const u32* positions, const float* state, void* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store, u32 io_mask) {
    if (rows == 0u) return;
    __shared__ TwyFastSmem<COMMIT> sm;
    u32 v_tiles = (width + TWY_FAST_VTILE - 1u) / TWY_FAST_VTILE;
    u32 v_tile = blockIdx.x % v_tiles, tmp = blockIdx.x / v_tiles;
    u32 h = tmp % heads, v_base = v_tile * TWY_FAST_VTILE, tid = threadIdx.x, lane = tid & 31u;
    u32 slot_stride = gridDim.x / (heads * v_tiles);
    for (u32 rank = tmp / heads;; rank += slot_stride) {
        u32 s = 0u, row_base = 0u, row_mask = 0u, pl = 0u, cursor = 0u, end_row = rows;
        if (rows <= 32u) {
            u32 sl = (lane < rows) ? slots[lane] : 0xFFFFFFFFu;
            u32 same = __match_any_sync(0xFFFFFFFFu, sl);
            bool is_first = (lane < rows) && (sl < seqs) && (u32(__ffs(same) - 1) == lane);
            u32 um = __ballot_sync(0xFFFFFFFFu, is_first);
            if (rank >= u32(__popc(um))) break;
            u32 fl = twy_nth_bit(um, rank);
            s = __shfl_sync(0xFFFFFFFFu, sl, fl);
            row_mask = __shfl_sync(0xFFFFFFFFu, same, fl);
            pl = (lane < rows) ? positions[lane] : 0u;
        } else {
            if (seqs <= 32u) {
                u32 am = 0u;
                for (u32 b = 0u; b < rows; b += 32u) {
                    u32 r = b + lane, s0 = (r < rows) ? slots[r] : 0xFFFFFFFFu, bit = (s0 < seqs) ? (1u << s0) : 0u, m;
                    asm("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(m) : "r"(bit));
                    am |= m;
                }
                if (rank >= u32(__popc(am))) break;
                s = twy_nth_bit(am, rank);
            } else if (seqs <= rows) {
                if (rank >= seqs) break;
                s = rank;
            } else if (!twy_slot_wide(slots, rows, seqs, rank, lane, s)) {
                break;
            }
            u32 fcnt = 0u; uint4 m;
            if (rows <= 128u) {
                if (!twy_slot_128(slots, positions, rows, s, lane, m, cursor, end_row, fcnt, row_base, row_mask, pl)) continue;
            } else {
                if (!twy_slot_bounds(slots, rows, s, tid, cursor, end_row)) continue;
                twy_slot_mask(slots, positions, s, cursor, end_row, lane, row_base, row_mask, pl);
            }
        }
        twy_fast_slot<COMMIT>(sm, s, row_base, row_mask, pl, cursor, end_row,
            q, k, v, decay, rate, slots, positions, state, out, keep, scale,
            heads, kv_heads, width, h, v_base, store, io_mask);
        __syncthreads();
    }
}

TESSERA_FN void twy_inv16_2w(float (&L)[TWY_CHUNK][TWY_CHUNK], u32 cnt, u32 w, u32 lane) {
    if (lane < 8u && (w << 3u) < cnt) {
        u32 o = w << 3u; float tr[8]; tr[0] = (lane == 0u) ? 1.0f : 0.0f;
#pragma unroll
        for (u32 i = 1u; i < 8u; i++) { float v = (lane == i) ? 1.0f : 0.0f; u32 row = o + i; for (u32 m = 0u; m < i; m++) v = fmaf(-L[row][twy_sw32(row, o + m)], tr[m], v); tr[i] = v; }
        __syncwarp(0xFFu);
#pragma unroll
        for (u32 i = 0u; i < 8u; i++) if (lane <= i) L[o + i][twy_sw32(o + i, o + lane)] = tr[i];
    }
    asm volatile("bar.sync 1, 64;" ::: "memory");
    if (cnt <= 8u) return;
    u32 loc = (w << 5u) | lane, lr = loc >> 3u, lc = loc & 7u, base8 = lane & ~7u;
    float z = 0.0f, tv = 0.0f;
#pragma unroll
    for (u32 kk = 0u; kk < 8u; kk++) if (kk <= lr) z = fmaf(L[8u + lr][twy_sw32(8u + lr, 8u + kk)], L[8u + kk][twy_sw32(8u + kk, lc)], z);
    z = -z;
#pragma unroll
    for (u32 kk = 0u; kk < 8u; kk++) { float zk = __shfl_sync(0xFFFFFFFFu, z, base8 + kk); if (kk >= lc) tv = fmaf(zk, L[kk][twy_sw32(kk, lc)], tv); }
    asm volatile("bar.sync 1, 64;" ::: "memory");
    L[8u + lr][twy_sw32(8u + lr, lc)] = tv;
}

TESSERA_FN bool twy_vd_can(float v, float l1) { return !isfinite(v) || !isfinite(l1) || (l1 > 0.0f && fabsf(v) < 1e-2f * l1); }
TESSERA_FN bool twy_vd_inv_can(float v, float l1) { return twy_vd_can(v, l1) || !(fabsf(v) <= 1e12f); }
TESSERA_FN bool twy_vd_inv_acc(float a, float b, float& s, float& sa) { float p = a * b; s = fmaf(a, b, s); sa += fabsf(p); return (a != 0.0f && b != 0.0f && !(fabsf(p) >= 1e-37f)); }
template <bool CHECK_CAN = false> TESSERA_FN bool twy_invert_32x32(float (&L)[TWY_CHUNK][TWY_CHUNK], u32 cnt, u32 tid, u32 warp, u32 lane) {
    if constexpr (!CHECK_CAN) {
        if (lane < 8u && (warp << 3u) < cnt) {
            u32 o = warp << 3u; float tr[8]; tr[0] = (lane == 0u) ? 1.0f : 0.0f;
#pragma unroll
            for (u32 i = 1u; i < 8u; i++) { float v = (lane == i) ? 1.0f : 0.0f; u32 row = o + i; for (u32 m = 0u; m < i; m++) v = fmaf(-L[row][twy_sw32(row, o + m)], tr[m], v); tr[i] = v; }
            __syncwarp(0xFFu);
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) if (lane <= i) L[o + i][twy_sw32(o + i, o + lane)] = tr[i];
        }
        __syncthreads();
        if (cnt <= 8u) return false;
        u32 p = tid >> 6u, loc = tid & 63u, lr = loc >> 3u, lc = loc & 7u, rb = (p == 0u) ? 8u : 24u, cb = (p == 0u) ? 0u : 16u;
        float tv = 0.0f;
        if (p == 0u || cnt > 16u) {
            float z = 0.0f; u32 base8 = lane & ~7u;
#pragma unroll
            for (u32 kk = 0u; kk < 8u; kk++) if (kk <= lr) z = fmaf(L[rb + lr][twy_sw32(rb + lr, rb + kk)], L[rb + kk][twy_sw32(rb + kk, cb + lc)], z);
            z = -z;
#pragma unroll
            for (u32 kk = 0u; kk < 8u; kk++) { float zk = __shfl_sync(0xFFFFFFFFu, z, base8 + kk); if (kk >= lc) tv = fmaf(zk, L[cb + kk][twy_sw32(cb + kk, cb + lc)], tv); }
        }
        __syncthreads();
        if (p == 0u || cnt > 16u) L[rb + lr][twy_sw32(rb + lr, cb + lc)] = tv;
        __syncthreads();
        if (cnt <= 16u) return false;
        u32 h = lane >> 4u, c3 = lane & 15u, r0 = (warp << 2u) + (h << 1u), r1 = r0 + 1u, base16 = lane & ~15u;
        float z0 = 0.0f, z1 = 0.0f, t0 = 0.0f, t1 = 0.0f;
#pragma unroll
        for (u32 kk = 0u; kk < 16u; kk++) if (kk <= r1) { float b = L[16u + kk][twy_sw32(16u + kk, c3)]; if (kk <= r0) z0 = fmaf(L[16u + r0][twy_sw32(16u + r0, 16u + kk)], b, z0); z1 = fmaf(L[16u + r1][twy_sw32(16u + r1, 16u + kk)], b, z1); }
        z0 = -z0; z1 = -z1;
#pragma unroll
        for (u32 kk = 0u; kk < 16u; kk++) { float z0k = __shfl_sync(0xFFFFFFFFu, z0, base16 + kk), z1k = __shfl_sync(0xFFFFFFFFu, z1, base16 + kk); if (kk >= c3) { float b = L[kk][twy_sw32(kk, c3)]; t0 = fmaf(z0k, b, t0); t1 = fmaf(z1k, b, t1); } }
        __syncthreads();
        L[16u + r0][twy_sw32(16u + r0, c3)] = t0; L[16u + r1][twy_sw32(16u + r1, c3)] = t1;
        __syncthreads();
        return false;
    }
    bool can = false;
    if (lane < 8u && (warp << 3u) < cnt) {
        u32 o = warp << 3u; if (lane == 0u) L[o][twy_sw32(o, o)] = 1.0f; __syncwarp(0xFFu);
#pragma unroll 1
        for (u32 r = 1u; r < 8u; r++) {
            float val = 0.0f;
            if (lane < r) { float sum = L[o + r][twy_sw32(o + r, o + lane)], asum = fabsf(sum); for (u32 kk = lane + 1u; kk < r; kk++) can |= twy_vd_inv_acc(L[o + r][twy_sw32(o + r, o + kk)], L[o + kk][twy_sw32(o + kk, o + lane)], sum, asum); val = -sum; if (o + r < cnt) can |= twy_vd_inv_can(val, asum); }
            __syncwarp(0xFFu); if (lane < r) L[o + r][twy_sw32(o + r, o + lane)] = val; else if (lane == r) L[o + r][twy_sw32(o + r, o + r)] = 1.0f; __syncwarp(0xFFu);
        }
    }
    __syncthreads();
    if (cnt <= 8u) return can;
    u32 p = tid >> 6u, loc = tid & 63u, lr = loc >> 3u, lc = loc & 7u, rb = (p == 0u) ? 8u : 24u, cb = (p == 0u) ? 0u : 16u;
    if (p == 0u || cnt > 16u) { float z = 0.0f, za = 0.0f; for (u32 kk = 0u; kk <= lr; kk++) can |= twy_vd_inv_acc(L[rb + lr][twy_sw32(rb + lr, rb + kk)], L[rb + kk][twy_sw32(rb + kk, cb + lc)], z, za); if (rb + lr < cnt) can |= twy_vd_inv_can(z, za); L[cb + lr][twy_sw32(cb + lr, rb + lc)] = -z; }
    __syncthreads();
    if (p == 0u || cnt > 16u) { float tv = 0.0f, tva = 0.0f; for (u32 kk = lc; kk < 8u; kk++) can |= twy_vd_inv_acc(L[cb + lr][twy_sw32(cb + lr, rb + kk)], L[cb + kk][twy_sw32(cb + kk, cb + lc)], tv, tva); if (rb + lr < cnt) can |= twy_vd_inv_can(tv, tva); L[rb + lr][twy_sw32(rb + lr, cb + lc)] = tv; }
    __syncthreads();
    if (cnt <= 16u) return can;
    u32 r3 = tid >> 3u, lc0 = (tid & 7u) << 1u; float z0 = 0.0f, z1 = 0.0f, za0 = 0.0f, za1 = 0.0f;
    for (u32 kk = 0u; kk <= r3; kk++) { float a = L[16u + r3][twy_sw32(16u + r3, 16u + kk)]; can |= twy_vd_inv_acc(a, L[16u + kk][twy_sw32(16u + kk, lc0)], z0, za0) | twy_vd_inv_acc(a, L[16u + kk][twy_sw32(16u + kk, lc0 + 1u)], z1, za1); }
    if (16u + r3 < cnt) can |= twy_vd_inv_can(z0, za0) || twy_vd_inv_can(z1, za1);
    L[r3][twy_sw32(r3, 16u + lc0)] = -z0; L[r3][twy_sw32(r3, 16u + lc0 + 1u)] = -z1;
    __syncthreads();
    u32 c3 = tid & 15u, lr0 = (tid >> 4u) << 1u; float t0 = 0.0f, t1 = 0.0f, ta0 = 0.0f, ta1 = 0.0f;
    for (u32 kk = c3; kk < 16u; kk++) { float b = L[kk][twy_sw32(kk, c3)]; can |= twy_vd_inv_acc(L[lr0][twy_sw32(lr0, 16u + kk)], b, t0, ta0) | twy_vd_inv_acc(L[lr0 + 1u][twy_sw32(lr0 + 1u, 16u + kk)], b, t1, ta1); }
    if (16u + lr0 < cnt) can |= twy_vd_inv_can(t0, ta0); if (16u + lr0 + 1u < cnt) can |= twy_vd_inv_can(t1, ta1);
    L[16u + lr0][twy_sw32(16u + lr0, c3)] = t0; L[16u + lr0 + 1u][twy_sw32(16u + lr0 + 1u, c3)] = t1;
    __syncthreads();
    return can;
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

}  // namespace

#endif  // defined(TESSERA_CUDA)
#endif  // TESSERA_DELTA_TREE_WY_COMMON_CUH
