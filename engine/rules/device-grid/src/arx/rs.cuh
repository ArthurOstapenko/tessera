// Shared 4-rank ring and multi-chunk reduce-scatter device loops.

namespace arx {

using namespace tessera;

// Stages and publishes 4-rank ring reduce-scatter hop 1.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void stage_ring_hop1(ctl* c, u32* blocks, u64* state, u8* send0,
                                const typename Local<LOCAL_BF16>::type* src, u64 seq, u64 slice,
                                u64 sc, u32 part_stride, u32 me, u32 opp, bool single,
                                bool direct_self, bool src_al = true, bool finish_send = false) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    u32 n_pieces = single ? 1u : PIECES;
    const auto* src_opp = src + u64(opp) * part_stride;
    u8* send_opp = send0 + u64(opp) * slice;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single ? (PIECES - 1u) : pi;
        u64 lo, hi, p_lo, p_hi;
        piece_span<W>(slice, sc, p, single, lo, hi, p_lo, p_hi);
        pack_slice_piece<W, LOCAL_BF16>(src_opp, send_opp, lo, hi, p_lo, p_hi, tid, stride, src_al);
        if (!direct_self) {
            pack_slice_piece<W, LOCAL_BF16>(src + u64(me) * part_stride, send0 + u64(me) * slice,
                                            lo, hi, p_lo, p_hi, tid, stride, src_al);
        }
        publish_piece(c, blocks, state, p, MODE_RS_RING_HOP1, seq, p, slice, lo, hi,
                      finish_send && pi == n_pieces - 1u);
    }
}

// 2-hop 4-rank ring reduce-scatter (3x TX/RX).
template <Wire W, bool GATHER, bool LOCAL_BF16 = false>
TESSERA_FN bool scatter_round_ring(ctl* c, const u64* flag, u64* state, u32* blocks, u8* send0,
                                   u8* send1, const u8* recv,
                                   const typename Local<LOCAL_BF16>::type* src,
                                   typename Local<LOCAL_BF16>::type* dst, u64 seq0, u64 seq1,
                                   u32 part_stride, u32 chunk, u32 me, u32 nr, u32 lanes,
                                   u64 timeout, bool direct_self, bool src_al = true,
                                   bool skip_hop1 = false) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    u64 par0 = seq0 & 1ull, slice_chunks = u64(chunk >> 10);
    u64 slice = (W == Wire::Fp8) ? (slice_chunks * FP8_CHUNK_BYTES)
                                 : (u64(chunk) * (W == Wire::Bf16 ? 2ull : 4ull));
    bool single_piece = slice <= ONE_PIECE_SLICE;
    u32 n_pieces = single_piece ? 1u : PIECES;
    u32 pair = me ^ 1u, opp = (me + 2u) & 3u;
    u32 cross = ((me & 1u) == 0u) ? ((me + 3u) & 3u) : ((me + 1u) & 3u);
    if (!skip_hop1) {
        stage_ring_hop1<W, LOCAL_BF16>(c, blocks, state, send0, src, seq0, slice, slice_chunks,
                                       part_stride, me, opp, single_piece, direct_self, src_al);
    }
    const u8* recv_me = recv + recv_off(par0, me, nr);
    const auto* src_pair = src + u64(pair) * part_stride;
    const auto* src_cross = src + u64(cross) * part_stride;
    u8* send_pair = send0 + u64(pair) * slice;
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

// Multi-chunk pipelined reduce-scatter (full or split wait).
template <Wire W, bool LOCAL_BF16, bool SKIP_FIRST>
TESSERA_FN void rs_body_impl(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                             u32* blocks, u64 from_p, u64 to_p, u32 len, u32 max_part, u32 me,
                             u32 nr, u32 lanes, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    u64 seq = state[ST_SEQ];
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    const u64* flag = reinterpret_cast<const u64*>(flag_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    u64 len_bytes = u64(len) * Local<LOCAL_BF16>::BYTES, own_p = from_p + u64(me) * len_bytes;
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
                                                      lanes, timeout, direct_self, true,
                                                      SKIP_FIRST && off == 0ull))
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
        bool pre_ok = safe_pipe && next_chunk > 0u && !single && next_slice > ONE_PIECE_SLICE;
        if (!SKIP_FIRST || off > 0ull) {
            for (u32 pi = prev_pre ? PRE_PIECES : 0u; pi < n_pieces; pi++) {
                u32 p = single ? (PIECES - 1u) : pi;
                stage_rs_piece<W, LOCAL_BF16>(c, blocks, state, send0, src, seq, slice, sc, len, me,
                                              nr, p, single, direct_self, u32(par) * PIECES);
            }
        }
        const u8* own_rs = send0 + u64(me) * slice;
        const void* own_ptr = src + u64(me) * len;
        u32 gate = prev_pre ? PRE_PIECES : 0u;
        u64 next_seq = seq + 1ull, next_par = next_seq & 1ull;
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

}  // namespace arx
