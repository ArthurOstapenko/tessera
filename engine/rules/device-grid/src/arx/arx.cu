#include <tessera/1/core>
#include "fp4_codec.kernel"
#include "self_copy.cuh"
#include "arx_wire.cuh"
#include "split.cuh"

using namespace tessera;

namespace arx {

// 2-hop 4-rank ring reduce-scatter (3x TX/RX).
template <Wire W, bool GATHER, bool LOCAL_BF16 = false>
TESSERA_FN bool scatter_round_ring(ctl* c, const u64* flag, u64* state, u32* blocks, u8* send0,
                                   u8* send1, const u8* recv,
                                   const typename Local<LOCAL_BF16>::type* src,
                                   typename Local<LOCAL_BF16>::type* dst, u64 seq0, u64 seq1,
                                   u32 part_stride, u32 chunk, u32 me, u32 nr, u32 lanes,
                                   u64 timeout, bool direct_self, bool src_al = true) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u64 par0 = seq0 & 1ull;
    u64 slice_chunks = u64(chunk >> 10);
    u64 slice = (W == Wire::Fp8) ? (slice_chunks * FP8_CHUNK_BYTES)
                                 : (u64(chunk) * (W == Wire::Bf16 ? 2ull : 4ull));
    bool single_piece = slice <= ONE_PIECE_SLICE;
    u32 n_pieces = single_piece ? 1u : PIECES;
    u32 pair = me ^ 1u;
    u32 opp = (me + 2u) & 3u;
    u32 cross = ((me & 1u) == 0u) ? ((me + 3u) & 3u) : ((me + 1u) & 3u);

    const auto* src_opp = src + u64(opp) * part_stride;
    const auto* src_pair = src + u64(pair) * part_stride;
    u8* send_opp = send0 + u64(opp) * slice;
    u8* send_pair = send0 + u64(pair) * slice;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        u64 lo, hi, p_lo, p_hi;
        piece_span<W>(slice, slice_chunks, p, single_piece, lo, hi, p_lo, p_hi);
        pack_slice_piece<W, LOCAL_BF16>(src_opp, send_opp, lo, hi, p_lo, p_hi, tid, stride, src_al);
        if (!direct_self) {
            pack_slice_piece<W, LOCAL_BF16>(src + u64(me) * part_stride, send0 + u64(me) * slice,
                                            lo, hi, p_lo, p_hi, tid, stride, src_al);
        }
        publish_piece(c, blocks, state, p, MODE_RS_RING_HOP1, seq0, p, slice, lo, hi);
    }
    const u8* recv_me = recv + recv_off(par0, me, nr);
    const auto* src_cross = src + u64(cross) * part_stride;
    u8* send_cross = send0 + u64(cross) * slice;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        u64 lo, hi, p_lo, p_hi;
        piece_span<W>(slice, slice_chunks, p, single_piece, lo, hi, p_lo, p_hi);
        pack_slice_piece<W, LOCAL_BF16>(src_pair, send_pair, lo, hi, p_lo, p_hi, tid, stride,
                                        src_al);
        if (!wait_flags(c, flag, state, flag_of(seq0, p), me, nr, lanes, timeout, false, nullptr,
                        0ull, 0ull, 1u << me))
            return false;
        reduce_pack_pair<W, LOCAL_BF16>(src_cross, recv_me, send_cross, lo, hi, p_lo, p_hi, tid,
                                        stride, src_al);
        publish_piece(c, blocks, state, BLK_HOP2 + p, MODE_RS_RING_HOP2, seq0, PIECES + p, slice,
                      lo, hi);
    }

    const u8* own_rs = send0 + u64(me) * slice;
    const auto* own_ptr = src + u64(me) * part_stride;
    const u8* recv_pair = recv + recv_off(par0, pair, nr);
    const u8* recv_cross = recv + recv_off(par0, cross, nr);
    u32 hop2_mask = (1u << pair) | (1u << cross);
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        u64 lo, hi, p_lo, p_hi;
        piece_span<W>(slice, slice_chunks, p, single_piece, lo, hi, p_lo, p_hi);
        if (!wait_flags(c, flag, state, flag_of(seq0, PIECES + p), me, nr, lanes, timeout, false,
                        nullptr, 0ull, 0ull, hop2_mask))
            return false;
        reduce_ring3_store<W, GATHER, LOCAL_BF16>(own_rs, own_ptr, recv_pair, recv_cross, send1,
                                                  dst, lo, hi, p_lo, p_hi, tid, stride,
                                                  direct_self);
        if constexpr (GATHER) {
            publish_piece(c, blocks, state, PIECES + p, MODE_GATHER_PIECE, seq1, p, slice, lo, hi);
        }
    }
    return true;
}

// Pipelined two-shot all-reduce followed by all-gather.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void two_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks,
                         u64 from_p, u64 to_p, u32 n, u32 me, u32 nr, u32 lanes, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    u32 chunk = n / nr;
    u64 seq0 = state[ST_SEQ] + 1ull, seq1 = seq0 + 1ull;
    u64 par0 = seq0 & 1ull, par1 = seq1 & 1ull;
    u8* send0 = reinterpret_cast<u8*>(send_p) + par0 * SEND_BYTES;
    u8* send1 = reinterpret_cast<u8*>(send_p) + par1 * SEND_BYTES;
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    const u64* flag = reinterpret_cast<const u64*>(flag_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    const Elem* src = reinterpret_cast<const Elem*>(from_p);
    Elem* dst = reinterpret_cast<Elem*>(to_p);
    u64 slice_chunks = u64(chunk >> 10);
    u64 slice = (W == Wire::Fp8) ? (slice_chunks * FP8_CHUNK_BYTES)
                                 : (u64(chunk) * (W == Wire::Bf16 ? 2ull : 4ull));
    bool single_piece = slice <= ONE_PIECE_SLICE;
    u64 n_bytes = u64(n) * Local<LOCAL_BF16>::BYTES;
    bool src_al = (from_p & 15ull) == 0ull, dst_al = (to_p & 15ull) == 0ull;
    bool safe_dst = (to_p == from_p) || ranges_disjoint(to_p, n_bytes, from_p, n_bytes);
#if defined(ARX_RING_RS)
    if (!scatter_round_ring<W, true, LOCAL_BF16>(c, flag, state, blocks, send0, send1, recv, src,
                                                 dst, seq0, seq1, chunk, chunk, me, nr, lanes,
                                                 timeout, src_al, src_al))
        return;
#else
    if (!scatter_round<W, true, LOCAL_BF16>(c, flag, state, blocks, send0, send1, recv, src, dst,
                                            seq0, seq1, chunk, chunk, me, nr, lanes, timeout,
                                            src_al, src_al))
        return;
#endif
    two_finish_gather<W, LOCAL_BF16>(c, flag, state, blocks, send1, recv, dst, seq1, par1, slice,
                                     slice_chunks, chunk, me, nr, lanes, timeout, single_piece,
                                     safe_dst, dst_al);
}

// Pipelined two-shot all-reduce fused with residual add and RMS norm.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void two_add_norm_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                                  u32* blocks, u64 from_p, u64 resid_p, u64 weight_p, u64 out_p,
                                  u64 save_p, u32 rows, u32 width, u32 eps_bits, u32 norm_flags,
                                  u32 me, u32 nr, u32 lanes, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    u32 chunk_rows = rows / nr;
    u32 chunk = chunk_rows * width;
    u64 seq0 = state[ST_SEQ] + 1ull, seq1 = seq0 + 1ull;
    u64 par0 = seq0 & 1ull, par1 = seq1 & 1ull;
    u8* send0 = reinterpret_cast<u8*>(send_p) + par0 * SEND_BYTES;
    u8* send1 = reinterpret_cast<u8*>(send_p) + par1 * SEND_BYTES;
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    const u64* flag = reinterpret_cast<const u64*>(flag_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    const Elem* src = reinterpret_cast<const Elem*>(from_p);
    u64 slice_chunks = u64(chunk >> 10);
    u64 slice = (W == Wire::Fp8) ? (slice_chunks * FP8_CHUNK_BYTES)
                                 : (u64(chunk) * (W == Wire::Bf16 ? 2ull : 4ull));
    bool single_piece = slice <= ONE_PIECE_SLICE;
    bool src_al = (from_p & 15ull) == 0ull;
    bool mixed = (norm_flags & NORM_MIXED) != 0u;
    u64 o_eb = (mixed ? ((norm_flags & NORM_OUT_BF16) != 0u) : LOCAL_BF16) ? 2ull : 4ull;
    u64 s_eb = (mixed ? ((norm_flags & NORM_SAVE_BF16) != 0u) : LOCAL_BF16) ? 2ull : 4ull;
    u64 n_elems = u64(rows) * width;
    u64 n_bytes = n_elems * Local<LOCAL_BF16>::BYTES;
    bool safe_dst = ranges_disjoint(out_p, n_elems * o_eb, from_p, n_bytes) &&
                    (save_p == 0ull || ranges_disjoint(save_p, n_elems * s_eb, from_p, n_bytes));
#if defined(ARX_RING_RS)
    if (!scatter_round_ring<W, true, LOCAL_BF16>(c, flag, state, blocks, send0, send1, recv, src,
                                                 nullptr, seq0, seq1, chunk, chunk, me, nr, lanes,
                                                 timeout, src_al, src_al))
        return;
#else
    if (!scatter_round<W, true, LOCAL_BF16>(c, flag, state, blocks, send0, send1, recv, src,
                                            nullptr, seq0, seq1, chunk, chunk, me, nr, lanes,
                                            timeout, src_al, src_al))
        return;
#endif
    if (!single_piece && !safe_dst && prim::blocks() > 1u &&
        !wait_all_published(c, state, seq1, timeout))
        return;
    finish_gather_add_norm<W, LOCAL_BF16>(c, flag, state, blocks, send1, recv, resid_p, weight_p,
                                          out_p, save_p, seq1, par1, chunk_rows, width, eps_bits,
                                          norm_flags, me, nr, lanes, timeout, single_piece);
}

// Stages one scatter piece with streaming stores when direct.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void stage_rs_piece(ctl* c, u32* blocks, u64* state, u8* send0,
                               const typename Local<LOCAL_BF16>::type* src, u64 seq0, u64 slice,
                               u64 slice_chunks, u32 part_stride, u32 me, u32 nr, u32 p,
                               bool single_piece, bool direct_self, u32 blk_base) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u64 lo, hi, p_lo, p_hi;
    piece_span<W>(slice, slice_chunks, p, single_piece, lo, hi, p_lo, p_hi);
    bool stream = direct_self && !single_piece;
    for (u32 r = 0u; r < nr; r++) {
        if (direct_self && r == me) continue;
        pack_slice_piece<W, LOCAL_BF16>(src + u64(r) * part_stride, send0 + u64(r) * slice, lo, hi,
                                        p_lo, p_hi, tid, stride, true, stream);
    }
    publish_piece(c, blocks, state, blk_base + p, MODE_SCATTER_PIECE, seq0, p, slice, lo, hi);
}

// Waits on and reduces one reduce-scatter piece into `dst`.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN bool reduce_rs_piece(ctl* c, const u64* flag, u64* state, const u8* own_rs,
                                const void* own_ptr, const u8* recv,
                                typename Local<LOCAL_BF16>::type* dst, u64 seq0, u64 par0,
                                u64 slice, u64 slice_chunks, u32 p, bool single_piece, u32 me,
                                u32 nr, u32 lanes, u64 timeout, bool direct_self) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u64 lo, hi, p_lo, p_hi;
    piece_span<W>(slice, slice_chunks, p, single_piece, lo, hi, p_lo, p_hi);
    if (!wait_flags(c, flag, state, flag_of(seq0, p), me, nr, lanes, timeout)) return false;
    if constexpr (W == Wire::Fp8) {
        u32 b_lo = u32(p_lo << 6), b_hi = u32(p_hi << 6);
        for (u32 j = b_lo + tid; j < b_hi; j += stride) {
            float4 a0, a1, a2, a3;
            if (direct_self) {
                sum_fp8_blk<true, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, a0, a1, a2, a3,
                                              own_ptr);
            } else {
                sum_fp8_blk<false, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, a0, a1, a2, a3);
            }
            store_local16<LOCAL_BF16>(dst, j, true, a0, a1, a2, a3);
        }
    } else {
        u32 v_lo = u32(lo >> 4), v_hi = u32(hi >> 4);
        for (u32 j = v_lo + tid; j < v_hi; j += stride) {
            if constexpr (W == Wire::Bf16) {
                float acc[8];
                if (direct_self) {
                    sum_bf16x8<true, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, acc, own_ptr);
                } else {
                    sum_bf16x8<false, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, acc);
                }
                store_scatter_bf16<false, LOCAL_BF16>(
                    nullptr, dst, j, make_float4(acc[0], acc[1], acc[2], acc[3]),
                    make_float4(acc[4], acc[5], acc[6], acc[7]));
            } else {
                float4 acc =
                    direct_self
                        ? sum_f32x4<true, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, own_ptr)
                        : sum_f32x4<false, LOCAL_BF16>(own_rs, recv, par0, j, me, nr);
                store_scatter_f32<false, LOCAL_BF16>(nullptr, dst, j, acc);
            }
        }
    }
    return true;
}

// Multi-chunk pipelined reduce-scatter with direct local reduction.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void rs_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks,
                        u64 from_p, u64 to_p, u32 len, u32 max_part, u32 me, u32 nr, u32 lanes,
                        u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    u64 seq = state[ST_SEQ];
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    const u64* flag = reinterpret_cast<const u64*>(flag_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    u64 own_p = from_p + u64(me) * u64(len) * Local<LOCAL_BF16>::BYTES;
    u64 len_bytes = u64(len) * Local<LOCAL_BF16>::BYTES;
    bool direct_self = (to_p == own_p) || ranges_disjoint(to_p, len_bytes, own_p, len_bytes);
#if defined(ARX_RING_RS)
    for (u64 off = 0ull; off < u64(len);) {
        seq += 1ull;
        u64 par = seq & 1ull;
        u32 chunk = static_cast<u32>(min(u64(len) - off, u64(max_part)));
        u8* send0 = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
        const Elem* src = reinterpret_cast<const Elem*>(from_p) + off;
        Elem* dst = reinterpret_cast<Elem*>(to_p) + off;
        if (!scatter_round_ring<W, false, LOCAL_BF16>(c, flag, state, blocks, send0, nullptr, recv,
                                                      src, dst, seq, 0ull, len, chunk, me, nr,
                                                      lanes, timeout, direct_self))
            return;
        off += u64(chunk);
    }
#else
    bool safe_pipe = ranges_disjoint(to_p, len_bytes, from_p, u64(nr) * len_bytes) ||
                     (to_p >= from_p && ((to_p - from_p) % len_bytes) == 0ull);
    bool prev_pre = false;
    for (u64 off = 0ull; off < u64(len);) {
        seq += 1ull;
        u64 par = seq & 1ull;
        u32 chunk = static_cast<u32>(min(u64(len) - off, u64(max_part)));
        u64 sc = u64(chunk >> 10);
        u64 slice = (W == Wire::Fp8) ? (sc * FP8_CHUNK_BYTES)
                                     : (u64(chunk) * (W == Wire::Bf16 ? 2ull : 4ull));
        bool single = slice <= ONE_PIECE_SLICE;
        u32 n_pieces = single ? 1u : PIECES;
        u64 next_off = off + u64(chunk);
        u32 next_chunk = next_off < u64(len)
                             ? static_cast<u32>(min(u64(len) - next_off, u64(max_part)))
                             : 0u;
        u64 next_sc = u64(next_chunk >> 10);
        u64 next_slice = (W == Wire::Fp8) ? (next_sc * FP8_CHUNK_BYTES)
                                          : (u64(next_chunk) * (W == Wire::Bf16 ? 2ull : 4ull));
        u8* send0 = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
        const Elem* src = reinterpret_cast<const Elem*>(from_p) + off;
        Elem* dst = reinterpret_cast<Elem*>(to_p) + off;
        bool pre_ok =
            safe_pipe && next_chunk > 0u && !single && next_slice > ONE_PIECE_SLICE;

        u32 stage_from = prev_pre ? PRE_PIECES : 0u;
        for (u32 pi = stage_from; pi < n_pieces; pi++) {
            u32 p = single ? (PIECES - 1u) : pi;
            stage_rs_piece<W, LOCAL_BF16>(c, blocks, state, send0, src, seq, slice, sc, len, me, nr,
                                          p, single, direct_self, u32(par) * PIECES);
        }

        const u8* own_rs = send0 + u64(me) * slice;
        const void* own_ptr = src + u64(me) * len;
        u32 gate = prev_pre ? PRE_PIECES : 0u;
        u64 next_seq = seq + 1ull;
        u64 next_par = next_seq & 1ull;
        u8* next_send = reinterpret_cast<u8*>(send_p) + next_par * SEND_BYTES;
        const Elem* next_src = reinterpret_cast<const Elem*>(from_p) + next_off;

        for (u32 pi = 0u; pi < n_pieces; pi++) {
            u32 p = single ? (PIECES - 1u) : pi;
            if (!reduce_rs_piece<W, LOCAL_BF16>(c, flag, state, own_rs, own_ptr, recv, dst, seq,
                                                par, slice, sc, p, single, me, nr, lanes, timeout,
                                                direct_self))
                return;
            if (pre_ok && pi >= gate && pi < gate + PRE_PIECES) {
                stage_rs_piece<W, LOCAL_BF16>(c, blocks, state, next_send, next_src, next_seq,
                                              next_slice, next_sc, len, me, nr, pi - gate, false,
                                              direct_self, u32(next_par) * PIECES);
            }
        }
        prev_pre = pre_ok;
        off += u64(chunk);
    }
#endif
    finish_seq(blocks, state, seq);
}

// Pipelined 8-piece contiguous row gather over any wire dtype.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void gather_rows_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                                 u32* blocks, u64 from_p, u64 to_p, u32 part_stride, u32 n,
                                 u32 me, u32 nr, u32 lanes, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    u64 seq = state[ST_SEQ] + 1ull;
    u64 par = seq & 1ull;
    u8* send = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    const u64* flag = reinterpret_cast<const u64*>(flag_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    const Elem* src = reinterpret_cast<const Elem*>(from_p);
    Elem* dst = reinterpret_cast<Elem*>(to_p);
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u64 slice_chunks = u64(n >> 10);
    u64 slice = (W == Wire::Fp8) ? (slice_chunks * FP8_CHUNK_BYTES)
                                 : (u64(n) * (W == Wire::Bf16 ? 2ull : 4ull));

    u64 dst_bytes = u64(nr) * u64(part_stride) * Local<LOCAL_BF16>::BYTES;
    u64 src_bytes = u64(n) * Local<LOCAL_BF16>::BYTES;
    bool direct_self = ranges_disjoint(to_p, dst_bytes, from_p, src_bytes);
    Elem* dst_me = dst + u64(me) * part_stride;

    for (u32 p = 0u; p < PIECES; p++) {
        u64 lo = 0ull, hi = 0ull;
        if constexpr (W == Wire::Fp8) {
            u64 p_lo, p_hi;
            piece_bounds_fp8(slice_chunks, p, p_lo, p_hi);
            lo = p_lo * FP8_CHUNK_BYTES;
            hi = p_hi * FP8_CHUNK_BYTES;
            u32 b_lo = u32(p_lo << 6);
            u32 b_hi = u32(p_hi << 6);
            for (u32 j = b_lo + tid; j < b_hi; j += stride) {
                float4 v0, v1, v2, v3;
                load_local16<LOCAL_BF16>(src, j, true, v0, v1, v2, v3);
                WireBlk blk = pack_fp8_16(v0, v1, v2, v3);
                store_fp8_blk(send, j, blk, direct_self);
                if (direct_self) {
                    unpack_fp8_16(blk, v0, v1, v2, v3);
                    store_local16<LOCAL_BF16>(dst_me, j, true, v0, v1, v2, v3);
                }
            }
        } else {
            piece_bounds(slice, p, lo, hi);
            u32 v_lo = u32(lo >> 4);
            u32 v_hi = u32(hi >> 4);
            for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                if constexpr (W == Wire::Bf16) {
                    if constexpr (LOCAL_BF16) {
                        *reinterpret_cast<uint4*>(send + u64(j) * 16ull) =
                            reinterpret_cast<const uint4*>(src)[j];
                    } else {
                        float4 a = reinterpret_cast<const float4*>(src)[u64(j) * 2ull];
                        float4 b = reinterpret_cast<const float4*>(src)[u64(j) * 2ull + 1ull];
                        *reinterpret_cast<uint4*>(send + u64(j) * 16ull) = pack_bf16x8(a, b);
                    }
                } else {
                    if constexpr (LOCAL_BF16) {
                        uint2 pk = reinterpret_cast<const uint2*>(src)[j];
                        *reinterpret_cast<float4*>(send + u64(j) * 16ull) = unpack_bf16x4(pk);
                    } else {
                        *reinterpret_cast<float4*>(send + u64(j) * 16ull) =
                            reinterpret_cast<const float4*>(src)[j];
                    }
                }
            }
        }
        publish_piece(c, blocks, state, p, MODE_GATHER_PIECE, seq, p, slice, lo, hi);
    }

    if constexpr (W != Wire::Fp8) {
        if (direct_self) {
            unpack_self_pieces<W, LOCAL_BF16>(send, dst_me, slice, slice_chunks, false, true);
        }
    }

    finish_gather<W, LOCAL_BF16>(c, flag, state, blocks, send, recv, dst, seq, par, slice,
                                 slice_chunks, part_stride, me, nr, lanes, timeout, direct_self);
}

// One-shot contiguous row gather over any wire dtype.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void gather_rows_one_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                                     u32* blocks, u64 from_p, u64 to_p, u32 part_stride, u32 n,
                                     u32 me, u32 nr, u32 lanes_arg, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    bool single_lane = (lanes_arg & LANES_SINGLE_BIT) != 0u;
    u32 lanes = lanes_arg & 0xFFFFu;
    u64 seq = state[ST_SEQ] + 1ull;
    u64 par = seq & 1ull;
    u8* mine_b = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    const Elem* src = reinterpret_cast<const Elem*>(from_p);
    Elem* out = reinterpret_cast<Elem*>(to_p);
    u64 bytes = stage_in<W, LOCAL_BF16>(src, mine_b, n);
    u64 tail_off = (bytes + 7ull) & ~7ull;
    u64 op = single_lane ? MODE_FULL_SINGLE : MODE_GATHER;
    publish_piece(c, blocks, state, BLK_ONE, op, seq, PIECES - 1u, 0ull, 0ull, bytes);
    u32 align_mask = LOCAL_BF16 ? 7u : 3u;
    bool aligned = (part_stride & align_mask) == 0u && (to_p & 15ull) == 0ull;
    u64 dst_bytes = u64(nr) * u64(part_stride) * Local<LOCAL_BF16>::BYTES;
    u64 src_bytes = u64(n) * Local<LOCAL_BF16>::BYTES;
    bool direct_self = ranges_disjoint(to_p, dst_bytes, from_p, src_bytes);
    if (direct_self) {
        copy_self_one<W, LOCAL_BF16>(src, out + u64(me) * part_stride, n, (from_p & 15ull) == 0ull,
                                     aligned);
    }
    if (!wait_flags(c, reinterpret_cast<const u64*>(flag_p), state, flag_of(seq, PIECES - 1u), me,
                    nr, lanes, timeout, single_lane, recv, par, tail_off))
        return;
    for (u32 r = 0u; r < nr; r++) {
        if (r == me && direct_self) continue;
        bool is_me = (r == me);
        const u8* rp = is_me ? mine_b : recv + recv_off(par, r, nr);
        unpack_one_rank<W, LOCAL_BF16>(rp, out + u64(r) * part_stride, n, is_me, aligned);
    }
    finish_seq(blocks, state, seq);
}

}  // namespace arx

#define ARX_DEF(NAME, BODY, WIRE, LOCAL_BF16)                                                   \
    extern "C" __global__ ARX_BOUNDS void NAME(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p,  \
                                               u64* state, u32* blocks, u64 from_p, u64 to_p,  \
                                               u32 n, u32 me, u32 nr, u32 lanes, u64 timeout) { \
        TESSERA_PDL_WAIT(); arx::BODY<arx::Wire::WIRE, LOCAL_BF16>(send_p, recv_p, flag_p,      \
                                               ctl_p, state, blocks, from_p, to_p, n, me, nr,   \
                                               lanes, timeout);                                 \
    }

ARX_DEF(tessera_arx_one_bf16, one_body, Bf16, false)
ARX_DEF(tessera_arx_one_f32, one_body, F32, false)
ARX_DEF(tessera_arx_one_fp8, one_body, Fp8, false)
ARX_DEF(tessera_arx_one_bf16io_bf16, one_body, Bf16, true)
ARX_DEF(tessera_arx_one_bf16io_f32, one_body, F32, true)
ARX_DEF(tessera_arx_one_bf16io_fp8, one_body, Fp8, true)

ARX_DEF(tessera_arx_two_bf16, two_body, Bf16, false)
ARX_DEF(tessera_arx_two_f32, two_body, F32, false)
ARX_DEF(tessera_arx_two_fp8, two_body, Fp8, false)
ARX_DEF(tessera_arx_two_bf16io_bf16, two_body, Bf16, true)
ARX_DEF(tessera_arx_two_bf16io_f32, two_body, F32, true)
ARX_DEF(tessera_arx_two_bf16io_fp8, two_body, Fp8, true)

#define ARX_GR_DEF(NAME, BODY, WIRE, LOCAL_BF16)                                                \
    extern "C" __global__ ARX_BOUNDS void NAME(                                                 \
        u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks, u64 from_p,     \
        u64 to_p, u32 part_stride, u32 n, u32 me, u32 nr, u32 lanes, u64 timeout) {             \
        TESSERA_PDL_WAIT(); arx::BODY<arx::Wire::WIRE, LOCAL_BF16>(send_p, recv_p, flag_p,      \
                                               ctl_p, state, blocks, from_p, to_p, part_stride, \
                                               n, me, nr, lanes, timeout);                      \
    }

ARX_GR_DEF(tessera_arx_rs_bf16, rs_body, Bf16, false)
ARX_GR_DEF(tessera_arx_rs_f32, rs_body, F32, false)
ARX_GR_DEF(tessera_arx_rs_fp8, rs_body, Fp8, false)
ARX_GR_DEF(tessera_arx_rs_bf16io_bf16, rs_body, Bf16, true)
ARX_GR_DEF(tessera_arx_rs_bf16io_f32, rs_body, F32, true)
ARX_GR_DEF(tessera_arx_rs_bf16io_fp8, rs_body, Fp8, true)
ARX_GR_DEF(tessera_arx_gr_bf16, gather_rows_body, Bf16, false)
ARX_GR_DEF(tessera_arx_gr_f32, gather_rows_body, F32, false)
ARX_GR_DEF(tessera_arx_gr_fp8, gather_rows_body, Fp8, false)
ARX_GR_DEF(tessera_arx_gr_bf16io_bf16, gather_rows_body, Bf16, true)
ARX_GR_DEF(tessera_arx_gr_bf16io_f32, gather_rows_body, F32, true)
ARX_GR_DEF(tessera_arx_gr_bf16io_fp8, gather_rows_body, Fp8, true)
ARX_GR_DEF(tessera_arx_gr1_bf16, gather_rows_one_body, Bf16, false)
ARX_GR_DEF(tessera_arx_gr1_f32, gather_rows_one_body, F32, false)
ARX_GR_DEF(tessera_arx_gr1_fp8, gather_rows_one_body, Fp8, false)
ARX_GR_DEF(tessera_arx_gr1_bf16io_bf16, gather_rows_one_body, Bf16, true)
ARX_GR_DEF(tessera_arx_gr1_bf16io_f32, gather_rows_one_body, F32, true)
ARX_GR_DEF(tessera_arx_gr1_bf16io_fp8, gather_rows_one_body, Fp8, true)

// Uneven-width row-major all-gather over 4-byte or 2-byte elements.
template <bool LOCAL_BF16>
TESSERA_FN void allgather_uneven_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                                      u32* blocks, u64 from_p, u64 to_p, u32 rows, u64 p01, u64 p23,
                                      u64 p45, u64 p67, u32 me, u32 nr, u32 lanes_arg,
                                      u64 timeout) {
    using Elem = typename arx::Local<LOCAL_BF16>::type;
    constexpr arx::Wire AG_WIRE = LOCAL_BF16 ? arx::Wire::Bf16 : arx::Wire::F32;
    constexpr u64 EB = arx::Local<LOCAL_BF16>::BYTES;
    if (prim::leader()) prim::timing_begin(arx::timing_of(state));
    __shared__ u32 w[arx::MAX_RANKS], off[arx::MAX_RANKS];
    if (prim::leader_thread()) {
        w[0] = u32(p01); w[1] = u32(p01 >> 32); w[2] = u32(p23); w[3] = u32(p23 >> 32);
        w[4] = u32(p45); w[5] = u32(p45 >> 32); w[6] = u32(p67); w[7] = u32(p67 >> 32);
        u32 c_off = 0u;
        for (u32 r = 0u; r < nr; r++) { off[r] = c_off; c_off += w[r]; }
    }
    prim::block_sync();
    u32 cols = 0u, max_w = 0u, min_w = 0xFFFFFFFFu, mask = LOCAL_BF16 ? 7u : 3u;
    bool all_w_al = true;
    for (u32 r = 0u; r < nr; r++) {
        u32 wr = w[r]; cols += wr;
        if (wr > max_w) max_w = wr;
        if (wr < min_w) min_w = wr;
        if ((wr & mask) != 0u) all_w_al = false;
    }
    bool single_lane = (lanes_arg & arx::LANES_SINGLE_BIT) != 0u;
    bool is_ring = (lanes_arg & arx::LANES_RING_BIT) != 0u;
    u32 lanes = lanes_arg & 0xFFFFu;
    u64 seq = state[arx::ST_SEQ] + 1ull, par = seq & 1ull;
    u8* mine_b = reinterpret_cast<u8*>(send_p) + par * arx::SEND_BYTES;
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    arx::ctl* c = reinterpret_cast<arx::ctl*>(ctl_p);
    const Elem* src_e = reinterpret_cast<const Elem*>(from_p);
    Elem* out = reinterpret_cast<Elem*>(to_p);
    u32 my_w = w[me], my_off = off[me], n = rows * my_w;
    u64 my_bytes = u64(n) * EB, max_bytes = u64(rows) * u64(max_w) * EB;
    bool direct_self = arx::ranges_disjoint(to_p, u64(rows) * cols * EB, from_p, my_bytes);
    bool to_al = all_w_al && (to_p & 15ull) == 0ull;
    if (!is_ring && !single_lane && u64(rows) * u64(min_w) * EB > arx::ONE_PIECE_SLICE && all_w_al) {
        bool from_al = (from_p & 15ull) == 0ull;
        for (u32 p = 0u; p < arx::PIECES; p++) {
            u64 lo, hi; arx::piece_bounds(my_bytes, p, lo, hi);
            arx::stage_piece_bytes<LOCAL_BF16>(src_e, mine_b, lo, hi, from_al);
            arx::publish_piece(c, blocks, state, p, arx::MODE_GATHER_PIECE, seq, p, my_bytes, lo, hi);
        }
        if (!direct_self && prim::blocks() > 1u) {
            if (prim::leader_thread()) {
                u64 dp = arx::flag_of(seq, arx::PIECES - 1u);
                for (u32 sp = 1u; prim::load_acquire_gpu64(state + arx::ST_PUB) < dp; sp++)
                    if (sp >= 4096u) prim::pause();
            }
            prim::block_sync();
        }
        const Elem* self_src = direct_self ? src_e : reinterpret_cast<const Elem*>(mine_b);
        arx::copy_self_rows_at<LOCAL_BF16>(self_src, out, rows, my_w, my_off, cols);
        for (u32 p = 0u; p < arx::PIECES; p++) {
            if (!arx::wait_flags(c, reinterpret_cast<const u64*>(flag_p), state,
                                 arx::flag_of(seq, p), me, nr, lanes, timeout))
                return;
            arx::unpack_uneven_piece<LOCAL_BF16>(recv, par, out, rows, w, off, cols, me, nr, p, to_al);
        }
        arx::finish_seq(blocks, state, seq);
        return;
    }
    arx::stage_in<AG_WIRE, LOCAL_BF16>(src_e, mine_b, n);
    if (is_ring && max_bytes > my_bytes) {
        u32 tid = blockIdx.x * blockDim.x + threadIdx.x, st = gridDim.x * blockDim.x;
        for (u64 i = my_bytes + tid; i < max_bytes; i += st) mine_b[i] = 0u;
    }
    u32 pt = threadIdx.x < nr ? w[threadIdx.x] : 0u;
    u64 tail_off = (u64(rows) * u64(pt) * EB + 7ull) & ~7ull;
    u64 op = single_lane ? arx::MODE_FULL_SINGLE : arx::MODE_GATHER;
    arx::publish_piece(c, blocks, state, arx::BLK_ONE, op, seq, arx::PIECES - 1u, 0ull, 0ull,
                       is_ring ? max_bytes : my_bytes);
    if (direct_self) arx::copy_self_rows_at<LOCAL_BF16>(src_e, out, rows, my_w, my_off, cols);
    if (!arx::wait_flags(c, reinterpret_cast<const u64*>(flag_p), state,
                         arx::flag_of(seq, arx::PIECES - 1u), me, nr, lanes, timeout, single_lane,
                         recv, par, tail_off))
        return;
    arx::unpack_uneven_all<LOCAL_BF16>(mine_b, recv, par, out, rows, w, off, cols, me, nr,
                                       direct_self, to_al);
    arx::finish_seq(blocks, state, seq);
}

// Even-width row-major all-gather over 4-byte or 2-byte elements.
template <bool LOCAL_BF16>
TESSERA_FN void allgather_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                               u32* blocks, u64 from_p, u64 to_p, u32 rows, u32 width, u32 me,
                               u32 nr, u32 lanes_arg, u64 timeout) {
    u64 pw = u64(width) | (u64(width) << 32);
    allgather_uneven_body<LOCAL_BF16>(send_p, recv_p, flag_p, ctl_p, state, blocks, from_p, to_p,
                                      rows, pw, pw, pw, pw, me, nr, lanes_arg, timeout);
}

#define ARX_AG_DEF(NAME, LOCAL_BF16) \
    extern "C" __global__ ARX_BOUNDS void NAME(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, \
        u64* state, u32* blocks, u64 from_p, u64 to_p, u32 rows, u32 width, u32 me, u32 nr, \
        u32 lanes, u64 timeout) { TESSERA_PDL_WAIT(); allgather_body<LOCAL_BF16>(send_p, recv_p, \
        flag_p, ctl_p, state, blocks, from_p, to_p, rows, width, me, nr, lanes, timeout); }

#define ARX_AGU_DEF(NAME, LOCAL_BF16) \
    extern "C" __global__ ARX_BOUNDS void NAME(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, \
        u64* state, u32* blocks, u64 from_p, u64 to_p, u32 rows, u64 p01, u64 p23, u64 p45, \
        u64 p67, u32 me, u32 nr, u32 lanes, u64 timeout) { TESSERA_PDL_WAIT(); \
        allgather_uneven_body<LOCAL_BF16>(send_p, recv_p, flag_p, ctl_p, state, blocks, from_p, \
        to_p, rows, p01, p23, p45, p67, me, nr, lanes, timeout); }

ARX_AG_DEF(tessera_arx_allgather, false)
ARX_AG_DEF(tessera_arx_allgather_bf16io, true)
ARX_AGU_DEF(tessera_arx_allgather_uneven, false)
ARX_AGU_DEF(tessera_arx_allgather_uneven_bf16io, true)



ARX_NORM_DEF(tessera_arx_one_norm_bf16, one_add_norm_body, Bf16, false)
ARX_NORM_DEF(tessera_arx_one_norm_f32, one_add_norm_body, F32, false)
ARX_NORM_DEF(tessera_arx_one_norm_fp8, one_add_norm_body, Fp8, false)
ARX_NORM_DEF(tessera_arx_one_norm_bf16io_bf16, one_add_norm_body, Bf16, true)
ARX_NORM_DEF(tessera_arx_one_norm_bf16io_f32, one_add_norm_body, F32, true)
ARX_NORM_DEF(tessera_arx_one_norm_bf16io_fp8, one_add_norm_body, Fp8, true)
ARX_NORM_DEF(tessera_arx_two_norm_bf16, two_add_norm_body, Bf16, false)
ARX_NORM_DEF(tessera_arx_two_norm_f32, two_add_norm_body, F32, false)
ARX_NORM_DEF(tessera_arx_two_norm_fp8, two_add_norm_body, Fp8, false)
ARX_NORM_DEF(tessera_arx_two_norm_bf16io_bf16, two_add_norm_body, Bf16, true)
ARX_NORM_DEF(tessera_arx_two_norm_bf16io_f32, two_add_norm_body, F32, true)
ARX_NORM_DEF(tessera_arx_two_norm_bf16io_fp8, two_add_norm_body, Fp8, true)
ARX_NORM_SET(tessera_arx_rs_norm, rs_add_norm_body)

extern "C" __global__ ARX_BOUNDS void tessera_arx_move_fwd(u64 src_p, u64 dst_p, u64 bytes) {
    TESSERA_PDL(); constexpr u64 TILE = 8192ull;
    __shared__ u8 tile[TILE];
    const u8* src = reinterpret_cast<const u8*>(src_p);
    u8* dst = reinterpret_cast<u8*>(dst_p);
    for (u64 end = bytes; end > 0ull;) {
        u64 w = end < TILE ? end : TILE;
        u64 lo = end - w;
        for (u64 i = threadIdx.x; i < w; i += blockDim.x) tile[i] = src[lo + i];
        prim::block_sync();
        for (u64 i = threadIdx.x; i < w; i += blockDim.x) dst[lo + i] = tile[i];
        prim::block_sync();
        end = lo;
    }
}
