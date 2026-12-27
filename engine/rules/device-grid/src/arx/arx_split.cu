#include <tessera/1/core>
#include "fp4_codec.kernel"
#include "self_copy.cuh"
#include "arx_wire.cuh"
#include "split.cuh"
#include "rs.cuh"

using namespace tessera;

#define ARX_DEF(NAME, BODY, WIRE, LOCAL_BF16) \
    extern "C" __global__ ARX_BOUNDS void NAME(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, \
        u64* state, u32* blocks, u64 from_p, u64 to_p, u32 n, u32 me, u32 nr, u32 lanes, \
        u64 timeout) { TESSERA_PDL_WAIT(); arx::BODY<arx::Wire::WIRE, LOCAL_BF16>(send_p, recv_p, \
        flag_p, ctl_p, state, blocks, from_p, to_p, n, me, nr, lanes, timeout); }

#define ARX_SEND1_DEF(NAME, WIRE, LOCAL_BF16) \
    extern "C" __global__ ARX_BOUNDS void NAME(u64 send_p, u64 ctl_p, u64* state, u32* blocks, \
        u64 from_p, u32 n, u32 lanes) { TESSERA_PDL_WAIT(); \
        arx::one_send_body<arx::Wire::WIRE, LOCAL_BF16>(send_p, ctl_p, state, blocks, from_p, n, \
        lanes); }

ARX_SEND1_DEF(tessera_arx_one_send_bf16, Bf16, false)
ARX_SEND1_DEF(tessera_arx_one_send_f32, F32, false)
ARX_SEND1_DEF(tessera_arx_one_send_fp8, Fp8, false)
ARX_SEND1_DEF(tessera_arx_one_send_bf16io_bf16, Bf16, true)
ARX_SEND1_DEF(tessera_arx_one_send_bf16io_f32, F32, true)
ARX_SEND1_DEF(tessera_arx_one_send_bf16io_fp8, Fp8, true)

ARX_DEF(tessera_arx_one_wait_bf16, one_wait_body, Bf16, false)
ARX_DEF(tessera_arx_one_wait_f32, one_wait_body, F32, false)
ARX_DEF(tessera_arx_one_wait_fp8, one_wait_body, Fp8, false)
ARX_DEF(tessera_arx_one_wait_bf16io_bf16, one_wait_body, Bf16, true)
ARX_DEF(tessera_arx_one_wait_bf16io_f32, one_wait_body, F32, true)
ARX_DEF(tessera_arx_one_wait_bf16io_fp8, one_wait_body, Fp8, true)

ARX_NORM_DEF(tessera_arx_one_wait_norm_bf16, one_wait_norm_body, Bf16, false)
ARX_NORM_DEF(tessera_arx_one_wait_norm_f32, one_wait_norm_body, F32, false)
ARX_NORM_DEF(tessera_arx_one_wait_norm_fp8, one_wait_norm_body, Fp8, false)
ARX_NORM_DEF(tessera_arx_one_wait_norm_bf16io_bf16, one_wait_norm_body, Bf16, true)
ARX_NORM_DEF(tessera_arx_one_wait_norm_bf16io_f32, one_wait_norm_body, F32, true)
ARX_NORM_DEF(tessera_arx_one_wait_norm_bf16io_fp8, one_wait_norm_body, Fp8, true)

namespace arx {

// Stages and publishes one pipelined gather_rows piece.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void stage_gr_piece(ctl* c, u32* blocks, u64* state, u8* send,
                               const typename Local<LOCAL_BF16>::type* src, u64 seq, u64 slice,
                               u64 slice_chunks, u32 p, u32 blk_base, bool finish_send = false) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u64 lo, hi, p_lo, p_hi;
    piece_span<W>(slice, slice_chunks, p, false, lo, hi, p_lo, p_hi);
    pack_slice_piece<W, LOCAL_BF16>(src, send, lo, hi, p_lo, p_hi, tid, stride, true, true);
    publish_piece(c, blocks, state, blk_base + p, MODE_GATHER_PIECE, seq, p, slice, lo, hi,
                  finish_send);
}

// Split gather_rows send: publishes one-shot or chunk 0.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void gr_send_body(u64 send_p, u64 ctl_p, u64* state, u32* blocks, u64 from_p, u32 n,
                             u32 max_part, u32 lanes_arg) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    const Elem* src = reinterpret_cast<const Elem*>(from_p);
    u64 seq = state[ST_SEQ] + 1ull;
    u64 par = seq & 1ull;
    u8* send = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
    if (max_part == 0u) {
        bool single_lane = (lanes_arg & LANES_SINGLE_BIT) != 0u;
        u64 bytes = stage_in<W, LOCAL_BF16>(src, send, n);
        u64 op = single_lane ? MODE_FULL_SINGLE : MODE_GATHER;
        publish_piece(c, blocks, state, BLK_ONE, op, seq, PIECES - 1u, 0ull, 0ull, bytes, true);
        return;
    }
    u32 cn = n < max_part ? n : max_part;
    u64 slice_chunks = u64(cn >> 10);
    u64 slice = (W == Wire::Fp8) ? (slice_chunks * FP8_CHUNK_BYTES)
                                 : (u64(cn) * (W == Wire::Bf16 ? 2ull : 4ull));
    u32 blk_base = u32(par) * PIECES;
    for (u32 p = 0u; p < PIECES; p++) {
        stage_gr_piece<W, LOCAL_BF16>(c, blocks, state, send, src, seq, slice, slice_chunks, p,
                                      blk_base, p == PIECES - 1u);
    }
}

// Split gather_rows wait: finishes chunk 0 and pipelines remaining chunks.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void gr_wait_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                             u32* blocks, u64 from_p, u64 to_p, u32 part_stride, u32 n,
                             u32 max_part, u32 me, u32 nr, u32 lanes_arg, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    const u64* flag = reinterpret_cast<const u64*>(flag_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    const Elem* src = reinterpret_cast<const Elem*>(from_p);
    Elem* out = reinterpret_cast<Elem*>(to_p);
    u64 dst_bytes = u64(nr) * u64(part_stride) * Local<LOCAL_BF16>::BYTES;
    u64 src_bytes = u64(n) * Local<LOCAL_BF16>::BYTES;
    bool direct_self = ranges_disjoint(to_p, dst_bytes, from_p, src_bytes);
    if (max_part == 0u) {
        bool single_lane = (lanes_arg & LANES_SINGLE_BIT) != 0u;
        u32 lanes = lanes_arg & 0xFFFFu;
        u64 seq = state[ST_SEQ] + 1ull;
        u64 par = seq & 1ull;
        const u8* mine_b = reinterpret_cast<const u8*>(send_p) + par * SEND_BYTES;
        u64 bytes = wire_bytes_dev<W>(n);
        u64 tail_off = (bytes + 7ull) & ~7ull;
        u32 align_mask = LOCAL_BF16 ? 7u : 3u;
        bool aligned = (part_stride & align_mask) == 0u && (to_p & 15ull) == 0ull;
        if (direct_self) {
            copy_self_one<W, LOCAL_BF16>(src, out + u64(me) * part_stride, n,
                                         (from_p & 15ull) == 0ull, aligned);
        }
        if (!wait_flags(c, flag, state, flag_of(seq, PIECES - 1u), me, nr, lanes, timeout,
                        single_lane, recv, par, tail_off))
            return;
        for (u32 r = 0u; r < nr; r++) {
            if (r == me && direct_self) continue;
            bool is_me = (r == me);
            const u8* rp = is_me ? mine_b : recv + recv_off(par, r, nr);
            unpack_one_rank<W, LOCAL_BF16>(rp, out + u64(r) * part_stride, n, is_me, aligned);
        }
        finish_seq(blocks, state, seq);
        return;
    }
    u32 lanes = lanes_arg & 0xFFFFu;
    u64 seq = state[ST_SEQ];
    bool prev_pre = false;
    for (u32 off = 0u; off < n;) {
        u32 cn = (n - off) < max_part ? (n - off) : max_part;
        seq += 1ull;
        u64 par = seq & 1ull;
        u8* send = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
        u64 sc = u64(cn >> 10);
        u64 slice = (W == Wire::Fp8) ? (sc * FP8_CHUNK_BYTES)
                                     : (u64(cn) * (W == Wire::Bf16 ? 2ull : 4ull));
        u32 next_off = off + cn;
        u32 next_cn = next_off < n ? ((n - next_off) < max_part ? (n - next_off) : max_part) : 0u;
        bool pre_ok = direct_self && next_cn > 0u;
        if (off > 0u) {
            u32 stage_from = prev_pre ? PRE_PIECES : 0u;
            for (u32 p = stage_from; p < PIECES; p++) {
                stage_gr_piece<W, LOCAL_BF16>(c, blocks, state, send, src + off, seq, slice, sc, p,
                                              u32(par) * PIECES);
            }
        }
        if (direct_self) {
            copy_self_one<W, LOCAL_BF16>(src + off, out + u64(me) * part_stride + off, cn, true,
                                         true);
        }
        u32 gate = prev_pre ? PRE_PIECES : 0u;
        u64 next_seq = seq + 1ull;
        u64 next_par = next_seq & 1ull;
        u8* next_send = reinterpret_cast<u8*>(send_p) + next_par * SEND_BYTES;
        u64 next_sc = u64(next_cn >> 10);
        u64 next_slice = (W == Wire::Fp8) ? (next_sc * FP8_CHUNK_BYTES)
                                          : (u64(next_cn) * (W == Wire::Bf16 ? 2ull : 4ull));
        for (u32 p = 0u; p < PIECES; p++) {
            if (!finish_gather_piece<W, LOCAL_BF16>(c, flag, state, send, recv, out + off, seq, par,
                                                    slice, sc, part_stride, p, me, nr, lanes,
                                                    timeout, direct_self, false, true))
                return;
            if (pre_ok && p >= gate && p < gate + PRE_PIECES) {
                stage_gr_piece<W, LOCAL_BF16>(c, blocks, state, next_send, src + next_off, next_seq,
                                              next_slice, next_sc, p - gate,
                                              u32(next_par) * PIECES);
            }
        }
        prev_pre = pre_ok;
        off = next_off;
    }
    finish_seq(blocks, state, seq);
}

// Split reduce-scatter send: stages and publishes chunk 0.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void rs_send_body(u64 send_p, u64 ctl_p, u64* state, u32* blocks, u64 from_p, u64 to_p,
                             u32 len, u32 max_part, u32 me, u32 nr) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    const Elem* src = reinterpret_cast<const Elem*>(from_p);
    u64 seq = state[ST_SEQ] + 1ull, par = seq & 1ull;
    u8* send0 = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
    u64 len_bytes = u64(len) * Local<LOCAL_BF16>::BYTES, own_p = from_p + u64(me) * len_bytes;
    bool direct_self = (to_p == own_p) || ranges_disjoint(to_p, len_bytes, own_p, len_bytes);
    u32 chunk = len < max_part ? len : max_part;
    u64 sc = u64(chunk >> 10);
    u64 slice = (W == Wire::Fp8) ? (sc * FP8_CHUNK_BYTES)
                                 : (u64(chunk) * (W == Wire::Bf16 ? 2ull : 4ull));
    bool single = slice <= ONE_PIECE_SLICE;
#if defined(ARX_RING_RS)
    stage_ring_hop1<W, LOCAL_BF16>(c, blocks, state, send0, src, seq, slice, sc, len, me,
                                   (me + 2u) & 3u, single, direct_self, true, true);
#else
    u32 n_pieces = single ? 1u : PIECES, blk_base = u32(par) * PIECES;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single ? (PIECES - 1u) : pi;
        stage_rs_piece<W, LOCAL_BF16>(c, blocks, state, send0, src, seq, slice, sc, len, me, nr, p,
                                      single, direct_self, blk_base, pi == n_pieces - 1u);
    }
#endif
}

// Split reduce-scatter wait: finishes chunk 0 and pipelines remaining chunks.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void rs_wait_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                             u32* blocks, u64 from_p, u64 to_p, u32 len, u32 max_part, u32 me,
                             u32 nr, u32 lanes, u64 timeout) {
    rs_body_impl<W, LOCAL_BF16, true>(send_p, recv_p, flag_p, ctl_p, state, blocks, from_p, to_p,
                                      len, max_part, me, nr, lanes, timeout);
}

// Unpacks per-rank widths and column offsets into shared memory.
TESSERA_FN void decode_ag_widths(u64 p01, u64 p23, u64 p45, u64 p67, u32 nr, u32 mask, u32* w,
                                 u32* off, u32& cols, u32& max_w, u32& min_w, bool& all_w_al) {
    if (prim::leader_thread()) {
        w[0] = u32(p01); w[1] = u32(p01 >> 32); w[2] = u32(p23); w[3] = u32(p23 >> 32);
        w[4] = u32(p45); w[5] = u32(p45 >> 32); w[6] = u32(p67); w[7] = u32(p67 >> 32);
        u32 c_off = 0u;
        for (u32 r = 0u; r < nr; r++) { off[r] = c_off; c_off += w[r]; }
    }
    prim::block_sync();
    cols = 0u; max_w = 0u; min_w = 0xFFFFFFFFu; all_w_al = true;
    for (u32 r = 0u; r < nr; r++) {
        u32 wr = w[r]; cols += wr;
        if (wr > max_w) max_w = wr;
        if (wr < min_w) min_w = wr;
        if ((wr & mask) != 0u) all_w_al = false;
    }
}

// Stages and publishes one all-gather chunk.
template <bool LOCAL_BF16>
TESSERA_FN void stage_ag_chunk(ctl* c, u32* blocks, u64* state, u8* mine_b,
                               const typename Local<LOCAL_BF16>::type* src_e, u64 seq, u64 par,
                               u32 r_cnt, u32 my_w, u64 my_bytes, u64 max_bytes, bool pipelined,
                               bool is_ring, bool single_lane, u32 stage_from, bool finish_send) {
    constexpr Wire AG_WIRE = LOCAL_BF16 ? Wire::Bf16 : Wire::F32;
    if (pipelined) {
        bool from_al = (reinterpret_cast<u64>(src_e) & 15ull) == 0ull;
        for (u32 p = stage_from; p < PIECES; p++) {
            u64 lo, hi; piece_bounds(my_bytes, p, lo, hi);
            stage_piece_bytes<LOCAL_BF16>(src_e, mine_b, lo, hi, from_al);
            publish_piece(c, blocks, state, u32(par) * PIECES + p, MODE_GATHER_PIECE, seq, p,
                          my_bytes, lo, hi, finish_send && p == PIECES - 1u);
        }
        return;
    }
    stage_in<AG_WIRE, LOCAL_BF16>(src_e, mine_b, r_cnt * my_w);
    if (is_ring && max_bytes > my_bytes) {
        u32 tid = blockIdx.x * blockDim.x + threadIdx.x, st = gridDim.x * blockDim.x;
        for (u64 i = my_bytes + tid; i < max_bytes; i += st) mine_b[i] = 0u;
    }
    u64 op = single_lane ? MODE_FULL_SINGLE : MODE_GATHER;
    publish_piece(c, blocks, state, BLK_ONE, op, seq, PIECES - 1u, 0ull, 0ull,
                  is_ring ? max_bytes : my_bytes, finish_send);
}

// Split all-gather send: stages and publishes chunk 0.
template <bool LOCAL_BF16>
TESSERA_FN void ag_send_body(u64 send_p, u64 ctl_p, u64* state, u32* blocks, u64 from_p, u32 rows,
                             u32 step_rows, u64 p01, u64 p23, u64 p45, u64 p67, u32 me, u32 nr,
                             u32 lanes_arg) {
    using Elem = typename Local<LOCAL_BF16>::type;
    constexpr u64 EB = Local<LOCAL_BF16>::BYTES;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    __shared__ u32 w[MAX_RANKS], off[MAX_RANKS];
    u32 cols, max_w, min_w; bool all_w_al;
    decode_ag_widths(p01, p23, p45, p67, nr, LOCAL_BF16 ? 7u : 3u, w, off, cols, max_w, min_w,
                     all_w_al);
    bool single_lane = (lanes_arg & LANES_SINGLE_BIT) != 0u;
    bool is_ring = (lanes_arg & LANES_RING_BIT) != 0u;
    u32 r_cnt = rows < step_rows ? rows : step_rows, my_w = w[me];
    u64 seq = state[ST_SEQ] + 1ull, par = seq & 1ull;
    u64 my_bytes = u64(r_cnt) * u64(my_w) * EB, max_bytes = u64(r_cnt) * u64(max_w) * EB;
    bool pipelined =
        !is_ring && !single_lane && u64(r_cnt) * u64(min_w) * EB > ONE_PIECE_SLICE && all_w_al;
    stage_ag_chunk<LOCAL_BF16>(reinterpret_cast<ctl*>(ctl_p), blocks, state,
                               reinterpret_cast<u8*>(send_p) + par * SEND_BYTES,
                               reinterpret_cast<const Elem*>(from_p), seq, par, r_cnt, my_w,
                               my_bytes, max_bytes, pipelined, is_ring, single_lane, 0u, true);
}

// Split all-gather wait: finishes chunk 0 and pipelines rest.
template <bool LOCAL_BF16>
TESSERA_FN void ag_wait_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                             u32* blocks, u64 from_p, u64 to_p, u32 rows, u32 step_rows, u64 p01,
                             u64 p23, u64 p45, u64 p67, u32 me, u32 nr, u32 lanes_arg,
                             u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    constexpr u64 EB = Local<LOCAL_BF16>::BYTES;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    __shared__ u32 w[MAX_RANKS], off[MAX_RANKS];
    u32 cols, max_w, min_w; bool all_w_al;
    decode_ag_widths(p01, p23, p45, p67, nr, LOCAL_BF16 ? 7u : 3u, w, off, cols, max_w, min_w,
                     all_w_al);
    bool single_lane = (lanes_arg & LANES_SINGLE_BIT) != 0u;
    bool is_ring = (lanes_arg & LANES_RING_BIT) != 0u;
    u32 lanes = lanes_arg & 0xFFFFu, my_w = w[me], my_off = off[me];
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    const u64* flag = reinterpret_cast<const u64*>(flag_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    const Elem* src_e = reinterpret_cast<const Elem*>(from_p);
    Elem* out = reinterpret_cast<Elem*>(to_p);
    bool direct_self = ranges_disjoint(to_p, u64(rows) * u64(cols) * EB, from_p,
                                       u64(rows) * u64(my_w) * EB);
    u64 seq = state[ST_SEQ];
    bool prev_pre = false;
    for (u32 r0 = 0u; r0 < rows;) {
        u32 r_cnt = (rows - r0) < step_rows ? (rows - r0) : step_rows;
        seq += 1ull;
        u64 par = seq & 1ull;
        u8* mine_b = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
        const Elem* src_c = src_e + u64(r0) * my_w;
        Elem* out_c = out + u64(r0) * cols;
        u64 my_bytes = u64(r_cnt) * u64(my_w) * EB, max_bytes = u64(r_cnt) * u64(max_w) * EB;
        bool pipelined = !is_ring && !single_lane &&
                         u64(r_cnt) * u64(min_w) * EB > ONE_PIECE_SLICE && all_w_al;
        bool to_al = all_w_al && (reinterpret_cast<u64>(out_c) & 15ull) == 0ull;
        u32 next_r0 = r0 + r_cnt;
        u32 next_cnt = next_r0 < rows
                           ? ((rows - next_r0) < step_rows ? (rows - next_r0) : step_rows)
                           : 0u;
        bool next_pipe = !is_ring && !single_lane && next_cnt > 0u &&
                         u64(next_cnt) * u64(min_w) * EB > ONE_PIECE_SLICE && all_w_al;
        bool pre_ok = direct_self && pipelined && next_pipe;
        if (r0 > 0u) {
            stage_ag_chunk<LOCAL_BF16>(c, blocks, state, mine_b, src_c, seq, par, r_cnt, my_w,
                                       my_bytes, max_bytes, pipelined, is_ring, single_lane,
                                       prev_pre ? PRE_PIECES : 0u, false);
        }
        if (pipelined) {
            if (!direct_self && r0 > 0u && prim::blocks() > 1u &&
                !wait_all_published(c, state, seq, timeout))
                return;
            const Elem* self_src = direct_self ? src_c : reinterpret_cast<const Elem*>(mine_b);
            copy_self_rows_at<LOCAL_BF16>(self_src, out_c, r_cnt, my_w, my_off, cols);
            u32 gate = prev_pre ? PRE_PIECES : 0u;
            u64 next_seq = seq + 1ull, next_par = next_seq & 1ull;
            u8* next_mine = reinterpret_cast<u8*>(send_p) + next_par * SEND_BYTES;
            const Elem* next_src = src_e + u64(next_r0) * my_w;
            u64 next_bytes = u64(next_cnt) * u64(my_w) * EB;
            bool next_from_al = (reinterpret_cast<u64>(next_src) & 15ull) == 0ull;
            for (u32 p = 0u; p < PIECES; p++) {
                if (!wait_flags(c, flag, state, flag_of(seq, p), me, nr, lanes, timeout)) return;
                unpack_uneven_piece<LOCAL_BF16>(recv, par, out_c, r_cnt, w, off, cols, me, nr, p,
                                                to_al);
                if (pre_ok && p >= gate && p < gate + PRE_PIECES) {
                    u32 np = p - gate; u64 nlo, nhi; piece_bounds(next_bytes, np, nlo, nhi);
                    stage_piece_bytes<LOCAL_BF16>(next_src, next_mine, nlo, nhi, next_from_al);
                    publish_piece(c, blocks, state, u32(next_par) * PIECES + np, MODE_GATHER_PIECE,
                                  next_seq, np, next_bytes, nlo, nhi);
                }
            }
        } else {
            if (direct_self) copy_self_rows_at<LOCAL_BF16>(src_c, out_c, r_cnt, my_w, my_off, cols);
            u32 pt = threadIdx.x < nr ? w[threadIdx.x] : 0u;
            u64 tail_off = (u64(r_cnt) * u64(pt) * EB + 7ull) & ~7ull;
            if (!wait_flags(c, flag, state, flag_of(seq, PIECES - 1u), me, nr, lanes, timeout,
                            single_lane, recv, par, tail_off))
                return;
            unpack_uneven_all<LOCAL_BF16>(mine_b, recv, par, out_c, r_cnt, w, off, cols, me, nr,
                                          direct_self, to_al);
        }
        prev_pre = pre_ok;
        r0 = next_r0;
    }
    finish_seq(blocks, state, seq);
}

}  // namespace arx

#define ARX_SEND_P u64 send_p, u64 ctl_p, u64* state, u32* blocks
#define ARX_SEND_A send_p, ctl_p, state, blocks

#define ARX_GR_SPLIT(SUF, WIRE, LOCAL_BF16) \
    extern "C" __global__ ARX_BOUNDS void tessera_arx_gr_send_##SUF(ARX_SEND_P, u64 from_p, \
        u32 n, u32 max_part, u32 lanes) { TESSERA_PDL_WAIT(); \
        arx::gr_send_body<arx::Wire::WIRE, LOCAL_BF16>(ARX_SEND_A, from_p, n, max_part, lanes); } \
    extern "C" __global__ ARX_BOUNDS void tessera_arx_gr_wait_##SUF(ARX_ARENA_P, u64 from_p, \
        u64 to_p, u32 part_stride, u32 n, u32 max_part, u32 me, u32 nr, u32 lanes, u64 timeout) { \
        TESSERA_PDL_WAIT(); arx::gr_wait_body<arx::Wire::WIRE, LOCAL_BF16>(ARX_ARENA_A, from_p, \
        to_p, part_stride, n, max_part, me, nr, lanes, timeout); }

#define ARX_RS_SPLIT(SUF, WIRE, LOCAL_BF16) \
    extern "C" __global__ ARX_BOUNDS void tessera_arx_rs_send_##SUF(ARX_SEND_P, u64 from_p, \
        u64 to_p, u32 len, u32 max_part, u32 me, u32 nr) { TESSERA_PDL_WAIT(); \
        arx::rs_send_body<arx::Wire::WIRE, LOCAL_BF16>(ARX_SEND_A, from_p, to_p, len, max_part, \
        me, nr); } \
    extern "C" __global__ ARX_BOUNDS void tessera_arx_rs_wait_##SUF(ARX_ARENA_P, u64 from_p, \
        u64 to_p, u32 len, u32 max_part, u32 me, u32 nr, u32 lanes, u64 timeout) { \
        TESSERA_PDL_WAIT(); arx::rs_wait_body<arx::Wire::WIRE, LOCAL_BF16>(ARX_ARENA_A, from_p, \
        to_p, len, max_part, me, nr, lanes, timeout); }

#define ARX_AG_SPLIT(SUF, LOCAL_BF16) \
    extern "C" __global__ ARX_BOUNDS void tessera_arx_ag_send##SUF(ARX_SEND_P, u64 from_p, \
        u32 rows, u32 step_rows, u64 p01, u64 p23, u64 p45, u64 p67, u32 me, u32 nr, u32 lanes) { \
        TESSERA_PDL_WAIT(); arx::ag_send_body<LOCAL_BF16>(ARX_SEND_A, from_p, rows, step_rows, \
        p01, p23, p45, p67, me, nr, lanes); } \
    extern "C" __global__ ARX_BOUNDS void tessera_arx_ag_wait##SUF(ARX_ARENA_P, u64 from_p, \
        u64 to_p, u32 rows, u32 step_rows, u64 p01, u64 p23, u64 p45, u64 p67, u32 me, u32 nr, \
        u32 lanes, u64 timeout) { TESSERA_PDL_WAIT(); arx::ag_wait_body<LOCAL_BF16>(ARX_ARENA_A, \
        from_p, to_p, rows, step_rows, p01, p23, p45, p67, me, nr, lanes, timeout); }

ARX_GR_SPLIT(bf16, Bf16, false)
ARX_GR_SPLIT(f32, F32, false)
ARX_GR_SPLIT(fp8, Fp8, false)
ARX_GR_SPLIT(bf16io_bf16, Bf16, true)
ARX_GR_SPLIT(bf16io_f32, F32, true)
ARX_GR_SPLIT(bf16io_fp8, Fp8, true)
ARX_RS_SPLIT(bf16, Bf16, false)
ARX_RS_SPLIT(f32, F32, false)
ARX_RS_SPLIT(fp8, Fp8, false)
ARX_RS_SPLIT(bf16io_bf16, Bf16, true)
ARX_RS_SPLIT(bf16io_f32, F32, true)
ARX_RS_SPLIT(bf16io_fp8, Fp8, true)
ARX_AG_SPLIT(, false)
ARX_AG_SPLIT(_bf16io, true)
