#include <tessera/1/core>
#include "self_copy.cuh"
#include "arx_wire.cuh"

using namespace tessera;

namespace arx {

TESSERA_FN prim::Timing* timing_of(u64* state) {
    return reinterpret_cast<prim::Timing*>(state + ST_TIMING);
}

TESSERA_FN bool check_abort(ctl* c, u64 deadline, u32 spin) {
    if ((spin & 1023u) != 0u) return false;
    if (prim::load_acquire_sys(&c->err) != 0ull) {
        prim::store_release_sys(&c->gpu_err, 1ull);
        return true;
    }
    if (prim::load_acquire_sys(&c->gpu_err) != 0ull) return true;
    if (deadline != 0ull && prim::clock_ticks() > deadline) {
        prim::store_release_sys(&c->gpu_err, 2ull);
        return true;
    }
    return false;
}

TESSERA_FN bool poll_wait(ctl* c, const u64* flag, const u8* recv, u64 par, u64 tail_off, u64 want,
                          u32 me, u32 nr, u32 lanes, bool single_lane, u64 deadline,
                          u32 peer_mask = 0u, u64 direct_prev = 0ull) {
    if (single_lane) {
        u32 peer = threadIdx.x;
        if (peer >= nr || peer == me) return true;
        const u64* tail = reinterpret_cast<const u64*>(recv + recv_off(par, peer, nr) + tail_off);
        for (u32 spin = 1; prim::load_acquire_sys(tail) != (want ^ TAIL_TAG); spin++) {
            if (check_abort(c, deadline, spin)) return false;
            if (spin >= 4096u) prim::pause();
        }
        return true;
    }
    u32 idx = threadIdx.x;
    if (direct_prev != 0ull && idx == nr * lanes) {
        for (u32 spin = 1; prim::load_acquire_sys(&c->direct_ack) < direct_prev; spin++) {
            if (check_abort(c, deadline, spin)) return false;
            if (spin >= 4096u) prim::pause();
        }
        return true;
    }
    if (idx >= nr * lanes) return true;
    u32 peer = idx / lanes;
    bool ok = (peer_mask == 0u) ? (peer != me) : (((peer_mask >> peer) & 1u) != 0u);
    if (!ok) return true;
    for (u32 spin = 1; prim::load_acquire_sys(flag + idx) < want; spin++) {
        if (check_abort(c, deadline, spin)) return false;
        if (spin >= 4096u) prim::pause();
    }
    return true;
}

// Block 0 polls flags or tails, then releases peers.
TESSERA_FN bool wait_flags(ctl* c, const u64* flag, u64* state, u64 want, u32 me, u32 nr,
                           u32 lanes, u64 timeout, bool single_lane = false,
                           const u8* recv = nullptr, u64 par = 0ull, u64 tail_off = 0ull,
                           u32 peer_mask = 0u, u64 direct_prev = 0ull) {
    __shared__ int bad;
    if (prim::leader_thread()) bad = 0;
    prim::block_sync();
    u64 deadline = timeout != 0ull ? prim::clock_ticks() + timeout : 0ull;
    if (prim::blocks() == 1u) {
        if (!poll_wait(c, flag, recv, par, tail_off, want, me, nr, lanes, single_lane, deadline,
                       peer_mask, direct_prev))
            atomicExch(&bad, 1);
        prim::block_sync();
        if (prim::leader_thread()) prim::timing_mark(timing_of(state));
        return bad == 0;
    }
    if (prim::leader_block()) {
        if (!poll_wait(c, flag, recv, par, tail_off, want, me, nr, lanes, single_lane, deadline,
                       peer_mask, direct_prev))
            atomicExch(&bad, 1);
        if (prim::leader_thread()) {
            for (u32 spin = 1; prim::load_acquire_gpu64(state + ST_PUB) < want; spin++) {
                if (check_abort(c, deadline, spin)) { atomicExch(&bad, 1); break; }
                if (spin >= 4096u) prim::pause();
            }
        }
        prim::block_sync();
        if (prim::leader_thread()) {
            prim::timing_mark(timing_of(state));
            prim::store_release_gpu64(state + ST_GO, bad != 0 ? (want | FAULT_BIT) : want);
        }
        return bad == 0;
    }
    if (prim::leader_thread()) {
        for (u32 spin = 1;; spin++) {
            u64 g = prim::load_acquire_gpu64(state + ST_GO);
            if ((g & ~FAULT_BIT) >= want) { if ((g & FAULT_BIT) != 0ull) bad = 1; break; }
            if (check_abort(c, deadline, spin)) { bad = 1; break; }
            if (spin >= 4096u) prim::pause();
        }
    }
    prim::block_sync();
    return bad == 0;
}

TESSERA_FN void publish_work(ctl* c, u64* state, u64 op, u64 seq, u32 p, u64 slice, u64 lo,
                             u64 hi) {
    auto idx = atomicAdd(reinterpret_cast<unsigned long long*>(state + ST_WORK), 1ull);
    work& w = c->ring[idx % RING_CAP];
    w.op = op; w.seq = seq; w.piece = p; w.slice = slice; w.lo = lo; w.hi = hi;
    prim::store_release_sys(&w.tag, u64(idx) + 1ull);
    if (prim::blocks() > 1u) prim::store_release_gpu64(state + ST_PUB, flag_of(seq, p));
}

TESSERA_FN void publish_piece(ctl* c, u32* blocks, u64* state, u32 slot, u64 op, u64 seq, u32 p,
                              u64 slice, u64 lo, u64 hi) {
    prim::block_sync();
    if (!prim::leader_thread()) return;
    prim::fence_sys();
    if (prim::blocks() == 1u || prim::fetch_add_gpu(blocks + slot, 1u) == prim::blocks() - 1u) {
        if (prim::blocks() > 1u) prim::store_relaxed_gpu(blocks + slot, 0u);
        publish_work(c, state, op, seq, p, slice, lo, hi);
    }
}

TESSERA_FN void finish_seq(u32* blocks, u64* state, u64 seq) {
    prim::block_sync();
    if (prim::leader_thread() && (prim::blocks() == 1u ||
        prim::fetch_add_gpu(blocks + BLK_DONE, 1u) == prim::blocks() - 1u)) {
        if (prim::blocks() > 1u) prim::store_relaxed_gpu(blocks + BLK_DONE, 0u);
        prim::timing_end(timing_of(state));
        state[ST_SEQ] = seq;
        TESSERA_PDL_GO();
    }
}

TESSERA_FN void wait_direct_ack(ctl* c, u64 prev) {
    for (u32 spin = 1; prim::load_acquire_sys(&c->direct_ack) < prev &&
                       prim::load_acquire_sys(&c->quiesced) == 0ull; spin++) {
        if (spin >= 4096u) prim::pause();
    }
}

template <Wire W, bool LOCAL_BF16>
TESSERA_FN bool stage_publish_one(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                                  u32* blocks, u64 from_p, u32 n, u32 me, u32 nr, u32 lanes_arg,
                                  u64 timeout, u64& seq, u64& par, u8*& mine) {
    using Elem = typename Local<LOCAL_BF16>::type;
    constexpr bool CAN_DIRECT = (LOCAL_BF16 && W == Wire::Bf16) || (!LOCAL_BF16 && W == Wire::F32);
    if (prim::leader()) prim::timing_begin(timing_of(state));
    seq = state[ST_SEQ] + 1ull; par = seq & 1ull;
    u64 lbytes = u64(n) * Local<LOCAL_BF16>::BYTES;
    bool single = (lanes_arg & LANES_SINGLE_BIT) != 0u;
    bool direct = CAN_DIRECT && !single && is_direct_send<W, LOCAL_BF16>(send_p, from_p, lbytes);
    mine = direct ? reinterpret_cast<u8*>(from_p)
                  : (reinterpret_cast<u8*>(send_p) + par * SEND_BYTES);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    u64 bytes = direct ? lbytes
                       : stage_in<W, LOCAL_BF16>(reinterpret_cast<const Elem*>(from_p), mine, n);
    u64 op = direct ? MODE_DIRECT_FULL : (single ? MODE_FULL_SINGLE : MODE_FULL);
    u64 want_ack = 0ull, prev_direct = 0ull;
    __shared__ u64 sm_prev;
    if constexpr (CAN_DIRECT) {
        if (direct) {
            if (prim::leader()) {
                u64 prev = state[ST_DIRECT_SEQ];
                sm_prev = prev;
                if (state[ST_FAULT] == 0ull) {
                    state[ST_DIRECT_SEQ] = seq;
                    want_ack = seq;
                    prim::fence_sys();
                    publish_work(c, state, op, seq, PIECES - 1u, from_p - send_p, 0ull, bytes);
                } else if (prev != 0ull) {
                    wait_direct_ack(c, prev);
                }
            }
            if (prim::leader_block()) {
                prim::block_sync();
                prev_direct = sm_prev;
            }
        } else {
            publish_piece(c, blocks, state, BLK_ONE, op, seq, PIECES - 1u, 0ull, 0ull, bytes);
        }
    } else {
        publish_piece(c, blocks, state, BLK_ONE, op, seq, PIECES - 1u, 0ull, 0ull, bytes);
    }
    bool ok = wait_flags(c, reinterpret_cast<const u64*>(flag_p), state,
                         flag_of(seq, PIECES - 1u), me, nr, lanes_arg & 0xFFFFu, timeout, single,
                         reinterpret_cast<const u8*>(recv_p), par, (bytes + 7ull) & ~7ull, 0u,
                         prev_direct);
    if constexpr (CAN_DIRECT) {
        if (!ok && direct && prim::leader()) {
            state[ST_FAULT] = 1ull;
            u64 need = want_ack != 0ull ? want_ack : prev_direct;
            if (need != 0ull) wait_direct_ack(c, need);
        }
    }
    return ok;
}

template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void one_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks,
                         u64 from_p, u64 to_p, u32 n, u32 me, u32 nr, u32 lanes_arg, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    u64 seq, par; u8* mine;
    if (!stage_publish_one<W, LOCAL_BF16>(send_p, recv_p, flag_p, ctl_p, state, blocks, from_p, n,
                                          me, nr, lanes_arg, timeout, seq, par, mine))
        return;
    reduce_range<W, LOCAL_BF16>(mine, reinterpret_cast<const u8*>(recv_p), par,
                                reinterpret_cast<Elem*>(to_p), n, me, nr,
                                reinterpret_cast<const Elem*>(from_p));
    finish_seq(blocks, state, seq);
}

// One-shot all-reduce fused with residual add and RMS norm.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void one_add_norm_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                                  u32* blocks, u64 from_p, u64 resid_p, u64 weight_p, u64 out_p,
                                  u64 save_p, u32 rows, u32 width, u32 eps_bits, u32 w_bf16_u,
                                  u32 me, u32 nr, u32 lanes_arg, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    u32 n = rows * width; u64 seq, par; u8* mine;
    if (!stage_publish_one<W, LOCAL_BF16>(send_p, recv_p, flag_p, ctl_p, state, blocks, from_p, n,
                                          me, nr, lanes_arg, timeout, seq, par, mine))
        return;
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    const u8* weight = reinterpret_cast<const u8*>(weight_p);
    bool w_bf16 = w_bf16_u != 0u;
    bool w_al = (reinterpret_cast<u64>(weight) & 15ull) == 0ull;
    float eps = prim::from_bits(eps_bits);
    constexpr u32 STEP = 256u * 16u;
    __shared__ float sm_red[8];
    for (u32 row = blockIdx.x; row < rows; row += gridDim.x) {
        const Elem* resid =
            resid_p != 0ull ? reinterpret_cast<const Elem*>(resid_p) + u64(row) * width : nullptr;
        Elem* out = reinterpret_cast<Elem*>(out_p) + u64(row) * width;
        Elem* save =
            save_p != 0ull ? reinterpret_cast<Elem*>(save_p) + u64(row) * width : nullptr;
        bool r_al = resid != nullptr && (reinterpret_cast<u64>(resid) & 15ull) == 0ull;
        bool o_al = (reinterpret_cast<u64>(out) & 15ull) == 0ull;
        bool s_al = save != nullptr && (reinterpret_cast<u64>(save) & 15ull) == 0ull;
        float sq = 0.0f;
        u32 row_base = row * width;
        if (width <= 2u * STEP) {
            float4 cache[2][4];
#pragma unroll
            for (u32 iter = 0u; iter < 2u; iter++) {
                u32 col = (iter * 256u + threadIdx.x) << 4;
                if (col < width) {
                    add_resid_16<W, LOCAL_BF16>(mine, recv, par, resid, r_al, row_base, col, n, me,
                                                nr, cache[iter]);
                    if (save != nullptr) {
                        store_local16<LOCAL_BF16>(save, col >> 4, s_al, cache[iter][0],
                                                  cache[iter][1], cache[iter][2], cache[iter][3]);
                    }
                    sq += dot4_sq(cache[iter][0]) + dot4_sq(cache[iter][1]) +
                          dot4_sq(cache[iter][2]) + dot4_sq(cache[iter][3]);
                }
            }
            float inv = rsqrtf(block_sum_f32(sq, sm_red) / static_cast<float>(width) + eps);
#pragma unroll
            for (u32 iter = 0u; iter < 2u; iter++) {
                u32 col = (iter * 256u + threadIdx.x) << 4;
                if (col < width) {
                    write_norm_16<LOCAL_BF16>(cache[iter], weight, w_bf16, w_al, inv, out, o_al,
                                              col);
                }
            }
        } else {
            for (u32 col = threadIdx.x << 4; col < width; col += STEP) {
                float4 s[4];
                add_resid_16<W, LOCAL_BF16>(mine, recv, par, resid, r_al, row_base, col, n, me, nr,
                                            s);
                if (save != nullptr)
                    store_local16<LOCAL_BF16>(save, col >> 4, s_al, s[0], s[1], s[2], s[3]);
                sq += dot4_sq(s[0]) + dot4_sq(s[1]) + dot4_sq(s[2]) + dot4_sq(s[3]);
            }
            float inv = rsqrtf(block_sum_f32(sq, sm_red) / static_cast<float>(width) + eps);
            for (u32 col = threadIdx.x << 4; col < width; col += STEP) {
                float4 s[4];
                if (!LOCAL_BF16 && save != nullptr) {
                    load_local16<LOCAL_BF16>(save, col >> 4, s_al, s[0], s[1], s[2], s[3]);
                } else {
                    add_resid_16<W, LOCAL_BF16>(mine, recv, par, resid, r_al, row_base, col, n, me,
                                                nr, s);
                }
                write_norm_16<LOCAL_BF16>(s, weight, w_bf16, w_al, inv, out, o_al, col);
            }
        }
    }
    finish_seq(blocks, state, seq);
}

// Stages scatter pieces to send0 and publishes RS work.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void stage_scatter(ctl* c, u32* blocks, u64* state, u8* send0,
                              const typename Local<LOCAL_BF16>::type* src, u64 seq0, u64 slice,
                              u64 slice_chunks, u32 part_stride, u32 me, u32 nr, bool single_piece,
                              bool skip_me = false, bool src_al = true) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u32 n_pieces = single_piece ? 1u : PIECES;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        u64 lo, hi, p_lo, p_hi;
        piece_span<W>(slice, slice_chunks, p, single_piece, lo, hi, p_lo, p_hi);
        for (u32 r = 0u; r < nr; r++) {
            if (skip_me && r == me) continue;
            pack_slice_piece<W, LOCAL_BF16>(src + u64(r) * part_stride, send0 + u64(r) * slice, lo,
                                            hi, p_lo, p_hi, tid, stride, src_al);
        }
        publish_piece(c, blocks, state, p, MODE_SCATTER_PIECE, seq0, p, slice, lo, hi);
    }
}

// Unpacks arrived gather slices and records completion.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void finish_gather(ctl* c, const u64* flag, u64* state, u32* blocks, const u8* send,
                              const u8* recv, typename Local<LOCAL_BF16>::type* dst, u64 seq,
                              u64 par, u64 slice, u64 slice_chunks, u32 part_stride, u32 me, u32 nr,
                              u32 lanes, u64 timeout, bool skip_me = false,
                              bool single_piece = false, bool dst_al = true) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u32 n_pieces = single_piece ? 1u : PIECES;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        u64 lo, hi;
        if constexpr (W == Wire::Fp8) {
            u64 p_lo = 0ull, p_hi = slice_chunks;
            if (!single_piece) piece_bounds_fp8(slice_chunks, p, p_lo, p_hi);
            if (!wait_flags(c, flag, state, flag_of(seq, p), me, nr, lanes, timeout)) return;
            u32 b_lo = u32(p_lo << 6), b_hi = u32(p_hi << 6);
            for (u32 r = 0u; r < nr; r++) {
                if (skip_me && r == me) continue;
                bool is_me = (r == me);
                const u8* rp = is_me ? send : recv + recv_off(par, r, nr);
                auto* dst_r = dst + u64(r) * part_stride;
                for (u32 j = b_lo + tid; j < b_hi; j += stride) {
                    float4 v0, v1, v2, v3;
                    prim::unpack_fp8_blk(load_fp8_blk(rp, j, is_me), v0, v1, v2, v3);
                    store_local16<LOCAL_BF16>(dst_r, j, dst_al, v0, v1, v2, v3);
                }
            }
        } else {
            lo = 0ull;
            hi = slice;
            if (!single_piece) piece_bounds(slice, p, lo, hi);
            if (!wait_flags(c, flag, state, flag_of(seq, p), me, nr, lanes, timeout)) return;
            u32 v_lo = u32(lo >> 4), v_hi = u32(hi >> 4);
            for (u32 r = 0u; r < nr; r++) {
                if (skip_me && r == me) continue;
                bool is_me = (r == me);
                const u8* rp = is_me ? send : recv + recv_off(par, r, nr);
                auto* dst_r = dst + u64(r) * part_stride;
                if constexpr (W == Wire::Bf16) {
                    for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                        uint4 pk = is_me ? reinterpret_cast<const uint4*>(rp)[j]
                                         : load_cv4(rp + u64(j) * 16ull);
                        store_bf16_vec<LOCAL_BF16>(dst_r, j, pk, dst_al);
                    }
                } else {
                    const float* fp = reinterpret_cast<const float*>(rp);
                    for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                        float4 v = is_me ? reinterpret_cast<const float4*>(fp)[j]
                                         : prim::load_fresh4(fp + u64(j) * 4ull);
                        store_f32_vec<LOCAL_BF16>(dst_r, j, v, dst_al);
                    }
                }
            }
        }
    }
    finish_seq(blocks, state, seq);
}

// Executes one pipelined scatter-reduce round.
template <Wire W, bool GATHER, bool LOCAL_BF16 = false>
TESSERA_FN bool scatter_round(ctl* c, const u64* flag, u64* state, u32* blocks, u8* send0,
                              u8* send1, const u8* recv,
                              const typename Local<LOCAL_BF16>::type* src,
                              typename Local<LOCAL_BF16>::type* dst, u64 seq0, u64 seq1,
                              u32 part_stride, u32 chunk, u32 me, u32 nr, u32 lanes, u64 timeout,
                              bool direct_self, bool direct_dst = false, bool src_al = true) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u64 par0 = seq0 & 1ull;
    u64 slice_chunks = u64(chunk >> 10);
    u64 slice = (W == Wire::Fp8) ? (slice_chunks * FP8_CHUNK_BYTES)
                                 : (u64(chunk) * (W == Wire::Bf16 ? 2ull : 4ull));
    bool single_piece = slice <= ONE_PIECE_SLICE;
    stage_scatter<W, LOCAL_BF16>(c, blocks, state, send0, src, seq0, slice, slice_chunks,
                                 part_stride, me, nr, single_piece, direct_self, src_al);

    const u8* own_rs = send0 + u64(me) * slice;
    const void* own_ptr = src + u64(me) * part_stride;
    auto* dst_me = dst + u64(me) * part_stride;
    u32 n_pieces = single_piece ? 1u : PIECES;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        u64 lo = 0ull, hi = 0ull;
        if constexpr (W == Wire::Fp8) {
            u64 p_lo = 0ull, p_hi = slice_chunks;
            if (!single_piece) piece_bounds_fp8(slice_chunks, p, p_lo, p_hi);
            lo = p_lo * FP8_CHUNK_BYTES;
            hi = p_hi * FP8_CHUNK_BYTES;
            if (!wait_flags(c, flag, state, flag_of(seq0, p), me, nr, lanes, timeout))
                return false;
            u32 b_lo = u32(p_lo << 6);
            u32 b_hi = u32(p_hi << 6);
            for (u32 j = b_lo + tid; j < b_hi; j += stride) {
                float4 a0, a1, a2, a3;
                if (direct_self) {
                    sum_fp8_blk<true, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, a0, a1, a2, a3,
                                                  own_ptr);
                } else {
                    sum_fp8_blk<false, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, a0, a1, a2, a3);
                }
                if constexpr (GATHER) {
                    prim::Fp8Blk blk = pack_fp8_16(a0, a1, a2, a3);
                    store_fp8_blk(send1, j, blk);
                    if (direct_dst) {
                        prim::unpack_fp8_blk(blk, a0, a1, a2, a3);
                        store_local16<LOCAL_BF16>(dst_me, j, true, a0, a1, a2, a3);
                    }
                } else {
                    store_local16<LOCAL_BF16>(dst, j, true, a0, a1, a2, a3);
                }
            }
        } else {
            lo = 0ull;
            hi = slice;
            if (!single_piece) piece_bounds(slice, p, lo, hi);
            if (!wait_flags(c, flag, state, flag_of(seq0, p), me, nr, lanes, timeout))
                return false;
            u32 v_lo = u32(lo >> 4);
            u32 v_hi = u32(hi >> 4);
            for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                if constexpr (W == Wire::Bf16) {
                    float acc[8];
                    if (direct_self) {
                        sum_bf16x8<true, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, acc, own_ptr);
                    } else {
                        sum_bf16x8<false, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, acc);
                    }
                    float4 lo4 = make_float4(acc[0], acc[1], acc[2], acc[3]);
                    float4 hi4 = make_float4(acc[4], acc[5], acc[6], acc[7]);
                    if constexpr (GATHER) {
                        uint4 pk = pack_bf16x8(lo4, hi4);
                        *reinterpret_cast<uint4*>(send1 + u64(j) * 16ull) = pk;
                        if (direct_dst) {
                            if constexpr (LOCAL_BF16) {
                                reinterpret_cast<uint4*>(dst_me)[j] = pk;
                            } else {
                                unpack_bf16x8(pk, lo4, hi4);
                                reinterpret_cast<float4*>(dst_me)[u64(j) * 2ull] = lo4;
                                reinterpret_cast<float4*>(dst_me)[u64(j) * 2ull + 1ull] = hi4;
                            }
                        }
                    } else if constexpr (LOCAL_BF16) {
                        reinterpret_cast<uint4*>(dst)[j] = pack_bf16x8(lo4, hi4);
                    } else {
                        reinterpret_cast<float4*>(dst)[j * 2] = lo4;
                        reinterpret_cast<float4*>(dst)[j * 2 + 1] = hi4;
                    }
                } else {
                    float4 acc =
                        direct_self
                            ? sum_f32x4<true, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, own_ptr)
                            : sum_f32x4<false, LOCAL_BF16>(own_rs, recv, par0, j, me, nr);
                    if constexpr (GATHER) {
                        *reinterpret_cast<float4*>(send1 + u64(j) * 16ull) = acc;
                        if (direct_dst) {
                            if constexpr (LOCAL_BF16) {
                                reinterpret_cast<uint2*>(dst_me)[j] = pack_bf16x4(acc);
                            } else {
                                reinterpret_cast<float4*>(dst_me)[j] = acc;
                            }
                        }
                    } else if constexpr (LOCAL_BF16) {
                        reinterpret_cast<uint2*>(dst)[j] = pack_bf16x4(acc);
                    } else {
                        reinterpret_cast<float4*>(dst)[j] = acc;
                    }
                }
            }
        }
        if constexpr (GATHER) {
            publish_piece(c, blocks, state, PIECES + p, MODE_GATHER_PIECE, seq1, p, slice, lo, hi);
        }
    }
    return true;
}

// 2-hop 4-rank ring reduce-scatter (3x TX/RX).
template <Wire W, bool GATHER, bool LOCAL_BF16 = false>
TESSERA_FN bool scatter_round_ring(ctl* c, const u64* flag, u64* state, u32* blocks, u8* send0,
                                   u8* send1, const u8* recv,
                                   const typename Local<LOCAL_BF16>::type* src,
                                   typename Local<LOCAL_BF16>::type* dst, u64 seq0, u64 seq1,
                                   u32 part_stride, u32 chunk, u32 me, u32 nr, u32 lanes,
                                   u64 timeout, bool direct_self, bool direct_dst = false,
                                   bool src_al = true) {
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
        if (!wait_flags(c, flag, state, flag_of(seq0, p), me, nr, lanes, timeout, false, nullptr,
                        0ull, 0ull, 1u << me))
            return false;
        reduce_pack_pair<W, LOCAL_BF16>(src_cross, recv_me, send_cross, lo, hi, p_lo, p_hi, tid,
                                        stride, src_al);
        pack_slice_piece<W, LOCAL_BF16>(src_pair, send_pair, lo, hi, p_lo, p_hi, tid, stride,
                                        src_al);
        publish_piece(c, blocks, state, BLK_HOP2 + p, MODE_RS_RING_HOP2, seq0, PIECES + p, slice,
                      lo, hi);
    }

    const u8* own_rs = send0 + u64(me) * slice;
    const auto* own_ptr = src + u64(me) * part_stride;
    auto* dst_me = dst + u64(me) * part_stride;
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
                                                  dst, dst_me, lo, hi, p_lo, p_hi, tid, stride,
                                                  direct_self, direct_dst);
        if constexpr (GATHER) {
            publish_piece(c, blocks, state, PIECES + p, MODE_GATHER_PIECE, seq1, p, slice, lo, hi);
        }
    }
    return true;
}

// Pipelined two-shot reduce-scatter followed by all-gather.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void two_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks,
                         u64 from_p, u64 to_p, u32 n, u32 me, u32 nr, u32 lanes, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    u32 chunk = n / nr;
    u64 seq0 = state[ST_SEQ] + 1ull;
    u64 seq1 = seq0 + 1ull;
    u64 par0 = seq0 & 1ull;
    u64 par1 = seq1 & 1ull;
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
    bool src_al = (from_p & 15ull) == 0ull;
    bool dst_al = (to_p & 15ull) == 0ull;
    bool safe_dst = (to_p == from_p) || ranges_disjoint(to_p, n_bytes, from_p, n_bytes);
    bool direct_dst = single_piece && dst_al && safe_dst;
#if defined(ARX_RING_RS)
    if (!scatter_round_ring<W, true, LOCAL_BF16>(c, flag, state, blocks, send0, send1, recv, src,
                                                 dst, seq0, seq1, chunk, chunk, me, nr, lanes,
                                                 timeout, src_al, direct_dst, src_al))
        return;
#else
    if (!scatter_round<W, true, LOCAL_BF16>(c, flag, state, blocks, send0, send1, recv, src, dst,
                                            seq0, seq1, chunk, chunk, me, nr, lanes, timeout,
                                            src_al, direct_dst, src_al))
        return;
#endif
    if (!single_piece && !safe_dst && prim::blocks() > 1u) {
        __shared__ int bad;
        if (prim::leader_thread()) {
            bad = 0;
            u64 deadline = timeout != 0ull ? prim::clock_ticks() + timeout : 0ull;
            u64 done_pub = flag_of(seq1, PIECES - 1u);
            for (u32 sp = 1u; prim::load_acquire_gpu64(state + ST_PUB) < done_pub; sp++) {
                if (check_abort(c, deadline, sp)) { bad = 1; break; }
                if (sp >= 4096u) prim::pause();
            }
        }
        prim::block_sync();
        if (bad != 0) return;
    }
    finish_gather<W, LOCAL_BF16>(c, flag, state, blocks, send1, recv, dst, seq1, par1, slice,
                                 slice_chunks, chunk, me, nr, lanes, timeout, direct_dst,
                                 single_piece, dst_al);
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

    for (u64 off = 0ull; off < u64(len);) {
        seq += 1ull;
        u64 par = seq & 1ull;
        u32 chunk = static_cast<u32>(min(u64(len) - off, u64(max_part)));
        u8* send0 = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
        const Elem* src = reinterpret_cast<const Elem*>(from_p) + off;
        Elem* dst = reinterpret_cast<Elem*>(to_p) + off;
#if defined(ARX_RING_RS)
        if (!scatter_round_ring<W, false, LOCAL_BF16>(c, flag, state, blocks, send0, nullptr, recv,
                                                      src, dst, seq, 0ull, len, chunk, me, nr,
                                                      lanes, timeout, direct_self))
            return;
#else
        if (!scatter_round<W, false, LOCAL_BF16>(c, flag, state, blocks, send0, nullptr, recv, src,
                                                 dst, seq, 0ull, len, chunk, me, nr, lanes,
                                                 timeout, direct_self))
            return;
#endif
        off += u64(chunk);
    }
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
                prim::Fp8Blk blk = pack_fp8_16(v0, v1, v2, v3);
                store_fp8_blk(send, j, blk);
                if (direct_self) {
                    prim::unpack_fp8_blk(blk, v0, v1, v2, v3);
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
                        uint4 pk = reinterpret_cast<const uint4*>(src)[j];
                        *reinterpret_cast<uint4*>(send + u64(j) * 16ull) = pk;
                        if (direct_self) reinterpret_cast<uint4*>(dst_me)[j] = pk;
                    } else {
                        float4 a = reinterpret_cast<const float4*>(src)[u64(j) * 2ull];
                        float4 b = reinterpret_cast<const float4*>(src)[u64(j) * 2ull + 1ull];
                        uint4 pk = pack_bf16x8(a, b);
                        *reinterpret_cast<uint4*>(send + u64(j) * 16ull) = pk;
                        if (direct_self) {
                            unpack_bf16x8(pk, a, b);
                            reinterpret_cast<float4*>(dst_me)[u64(j) * 2ull] = a;
                            reinterpret_cast<float4*>(dst_me)[u64(j) * 2ull + 1ull] = b;
                        }
                    }
                } else {
                    if constexpr (LOCAL_BF16) {
                        uint2 pk = reinterpret_cast<const uint2*>(src)[j];
                        *reinterpret_cast<float4*>(send + u64(j) * 16ull) = unpack_bf16x4(pk);
                        if (direct_self) reinterpret_cast<uint2*>(dst_me)[j] = pk;
                    } else {
                        float4 v = reinterpret_cast<const float4*>(src)[j];
                        *reinterpret_cast<float4*>(send + u64(j) * 16ull) = v;
                        if (direct_self) reinterpret_cast<float4*>(dst_me)[j] = v;
                    }
                }
            }
        }
        publish_piece(c, blocks, state, p, MODE_GATHER_PIECE, seq, p, slice, lo, hi);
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

#define ARX_THREADS 256
#ifdef ARX_MIN_BLOCKS
#define ARX_BOUNDS __launch_bounds__(ARX_THREADS, ARX_MIN_BLOCKS)
#else
#define ARX_BOUNDS
#endif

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

#define ARX_NORM_DEF(NAME, WIRE, LOCAL_BF16)                                                       \
    extern "C" __global__ ARX_BOUNDS void NAME(                                                    \
        u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks, u64 from_p,        \
        u64 resid_p, u64 weight_p, u64 out_p, u64 save_p, u32 rows, u32 width, u32 eps_bits,       \
        u32 w_bf16_u, u32 me, u32 nr, u32 lanes, u64 timeout) {                                    \
        TESSERA_PDL_WAIT(); arx::one_add_norm_body<arx::Wire::WIRE, LOCAL_BF16>(                   \
            send_p, recv_p, flag_p, ctl_p, state, blocks, from_p, resid_p, weight_p, out_p,        \
            save_p, rows, width, eps_bits, w_bf16_u, me, nr, lanes, timeout);                      \
    }

ARX_NORM_DEF(tessera_arx_one_norm_bf16, Bf16, false)
ARX_NORM_DEF(tessera_arx_one_norm_f32, F32, false)
ARX_NORM_DEF(tessera_arx_one_norm_fp8, Fp8, false)
ARX_NORM_DEF(tessera_arx_one_norm_bf16io_bf16, Bf16, true)
ARX_NORM_DEF(tessera_arx_one_norm_bf16io_f32, F32, true)
ARX_NORM_DEF(tessera_arx_one_norm_bf16io_fp8, Fp8, true)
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

#define ARX_AG_DEF(NAME, LOCAL_BF16)                                                              \
    extern "C" __global__ ARX_BOUNDS void NAME(                                                   \
        u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks, u64 from_p,       \
        u64 to_p, u32 rows, u32 width, u32 me, u32 nr, u32 lanes, u64 timeout) {                  \
        TESSERA_PDL_WAIT(); allgather_body<LOCAL_BF16>(send_p, recv_p, flag_p, ctl_p, state,      \
                                   blocks, from_p, to_p, rows, width, me, nr, lanes, timeout);    \
    }

#define ARX_AGU_DEF(NAME, LOCAL_BF16)                                                             \
    extern "C" __global__ ARX_BOUNDS void NAME(                                                   \
        u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks, u64 from_p,       \
        u64 to_p, u32 rows, u64 p01, u64 p23, u64 p45, u64 p67, u32 me, u32 nr, u32 lanes,        \
        u64 timeout) {                                                                            \
        TESSERA_PDL_WAIT(); allgather_uneven_body<LOCAL_BF16>(                                    \
            send_p, recv_p, flag_p, ctl_p, state, blocks, from_p, to_p, rows, p01, p23, p45, p67, \
            me, nr, lanes, timeout);                                                              \
    }

ARX_AG_DEF(tessera_arx_allgather, false)
ARX_AG_DEF(tessera_arx_allgather_bf16io, true)
ARX_AGU_DEF(tessera_arx_allgather_uneven, false)
ARX_AGU_DEF(tessera_arx_allgather_uneven_bf16io, true)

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
