//! Byte thresholds, wire sizes and chunk choices for ARX sums.

use tessera_engine_comm::ArxLink;
use tessera_mem::DType;

pub(super) const THREADS: u32 = 256;
/// Maximum ranks supported by arx kernels.
pub(super) const MAX_RANKS: usize = 8;
/// Flag bit in `lanes` arg selecting single-lane small-message send.
pub(super) const LANES_SINGLE_BIT: u32 = 1 << 16;
/// Flag bit padding uneven gather sends for ring relay.
pub(super) const LANES_RING_BIT: u32 = 1 << 17;
/// Byte threshold switching from one-shot to two-shot RS/AG.
pub(crate) const TWO_SHOT_BYTES: usize = 512 << 10;
/// Single-lane inline-tail threshold for small one-shot collectives.
pub(crate) const SINGLE_LANE_BYTES: usize = 128 << 10;
/// Multi-rail single-lane threshold when peers do not divide lanes evenly.
pub(crate) const MULTI_LANE_BYTES: usize = 16 << 10;
/// Two-rank multi-rail single-lane threshold.
pub(crate) const TWO_RANK_BYTES: usize = 32 << 10;
/// Single-CTA threshold for tiny one-shot sums.
pub(crate) const SINGLE_CTA_BYTES: usize = 32 << 10;
/// Wire-byte threshold switching gather_rows to 8-piece pipelining.
pub(crate) const PIPE_GATHER_BYTES: usize = 1 << 20;

/// Default two-shot threshold scaled by cross-rank bandwidth savings.
pub(crate) fn default_two_shot(ranks: usize) -> usize {
    if ranks <= 4 {
        return TWO_SHOT_BYTES;
    }
    let num = TWO_SHOT_BYTES * 3 * ranks;
    let den = 2 * (ranks - 1) * (ranks - 2);
    (num / den) & !((64 << 10) - 1)
}

/// Default single-lane threshold accounting for multi-rail peer balance.
pub(crate) fn default_single_lane(
    ranks: usize,
    lanes: usize,
    (multi, two): (usize, usize),
) -> usize {
    if lanes <= 1 || ranks < 2 || (ranks - 1).is_multiple_of(lanes) {
        return SINGLE_LANE_BYTES;
    }
    if ranks == 2 { two } else { multi }
}

/// Index of `wire` in a bf16, f32, fp8 kernel array.
pub(super) fn slot(wire: DType) -> usize {
    match wire {
        DType::Bf16 => 0,
        DType::Fp8 => 2,
        _ => 1,
    }
}

/// Elements one pipelined block moves on `wire`.
pub(super) fn pipe_step(wire: DType) -> u32 {
    if wire == DType::Fp8 {
        THREADS * 16
    } else {
        THREADS * 8
    }
}

/// Element alignment a pipelined part needs on `wire`.
pub(super) fn pipe_align(wire: DType) -> usize {
    if wire == DType::Fp8 { 1024 } else { 8 }
}

/// Bytes `elems` floats take on `wire`.
pub(super) fn wire_bytes(wire: DType, elems: usize) -> usize {
    match wire {
        DType::Fp8 => (elems / 1024) * 1152 + (elems % 1024) * 4,
        DType::Bf16 => elems * 2,
        _ => elems * 4,
    }
}

/// Whole floats that `bytes` hold on `wire`.
pub(super) fn wire_elems(wire: DType, bytes: usize) -> usize {
    match wire {
        DType::Fp8 => (bytes / 1152) * 1024,
        DType::Bf16 => bytes / 2,
        _ => bytes / 4,
    }
}

/// Floats one one-shot slot holds on `wire`.
pub(super) fn one_shot_elems(wire: DType) -> usize {
    match wire {
        DType::Fp8 => wire_elems(wire, ArxLink::SLOT_BYTES - 4096),
        _ => wire_elems(wire, ArxLink::SLOT_BYTES),
    }
}

/// Floats that fit one send buffer and `ranks` slots.
pub(super) fn send_fit(wire: DType, ranks: usize) -> usize {
    wire_elems(wire, ArxLink::SEND_BYTES).min(wire_elems(wire, ArxLink::SLOT_BYTES) * ranks)
}

/// Bytes per 1024-element chunk for low-bit wire `mode`.
pub(crate) const fn fp4_chunk_bytes(mode: u8) -> usize {
    if mode == 4 { 896 } else { 640 }
}

/// Bytes `elems` floats take on low-bit wire `mode`.
pub(crate) fn fp4_bytes(elems: usize, mode: u8) -> usize {
    (elems / 1024) * fp4_chunk_bytes(mode) + (elems % 1024) * 4
}

/// Whole floats that `bytes` hold on low-bit wire `mode`.
pub(crate) fn fp4_elems(bytes: usize, mode: u8) -> usize {
    (bytes / fp4_chunk_bytes(mode)) * 1024
}

/// Floats fitting send buffer and `ranks` slots on low-bit wire.
pub(crate) fn fp4_send_fit(ranks: usize, mode: u8) -> usize {
    fp4_elems(ArxLink::SEND_BYTES, mode).min(fp4_elems(ArxLink::SLOT_BYTES, mode) * ranks)
}

/// Whether `rem` elements prefer two-shot over one-shot.
pub(crate) fn prefers_two_shot(
    rem: usize,
    wire: DType,
    ranks: usize,
    two_shot_bytes: usize,
) -> bool {
    let align = match wire {
        DType::Fp8 => ranks * 1024,
        _ => ranks * 8,
    };
    let one_max = one_shot_elems(wire);
    let body = (rem / align) * align;
    if body == 0 {
        return false;
    }
    if rem > one_max {
        return true;
    }
    let cutoff = if rem.is_multiple_of(align) {
        two_shot_bytes
    } else {
        two_shot_bytes.saturating_mul(2)
    };
    wire_bytes(wire, body) > cutoff
}

/// Computes `(step_elems, use_two_shot)` for the next `launch_sum` chunk.
pub(crate) fn sum_chunk(
    rem: usize,
    wire: DType,
    ranks: usize,
    two_shot: bool,
    two_shot_bytes: usize,
) -> (usize, bool) {
    sum_chunk_fit(rem, wire, ranks, two_shot, two_shot_bytes, 0)
}

/// Computes `(step_elems, use_two_shot)` with optional low-bit two-shot sizing.
pub(crate) fn sum_chunk_fit(
    rem: usize,
    wire: DType,
    ranks: usize,
    two_shot: bool,
    two_shot_bytes: usize,
    fp4_mode: u8,
) -> (usize, bool) {
    let align = match wire {
        DType::Fp8 => ranks * 1024,
        _ => ranks * 8,
    };
    let one_max = one_shot_elems(wire);
    if !two_shot {
        return (rem.min(one_max), false);
    }
    let fit = if fp4_mode > 0 && wire == DType::Fp8 {
        fp4_send_fit(ranks, fp4_mode)
    } else {
        send_fit(wire, ranks)
    };
    let two_max = (fit / align) * align;
    let span = rem.min(two_max);
    let body = (span / align) * align;
    let use_two = body > 0 && prefers_two_shot(span, wire, ranks, two_shot_bytes);
    let step = if use_two { body } else { rem.min(one_max) };
    (step, use_two)
}

/// Whether one-shot traffic uses the single-lane inline-tail path.
pub(crate) fn use_single_lane(bytes: usize, single_lane_bytes: usize) -> bool {
    let fits = bytes
        .checked_next_multiple_of(8)
        .and_then(|tail| tail.checked_add(8))
        .is_some_and(|total| total <= ArxLink::SLOT_BYTES);
    fits && bytes <= single_lane_bytes
}

/// Whether one-shot traffic fits in a single CTA.
pub(super) fn use_single_cta(bytes: usize, single_cta_bytes: usize) -> bool {
    bytes <= single_cta_bytes
}

/// Whether `gather_rows` switches to 8-piece pipelining for `elems` on `wire`.
pub(crate) fn use_pipe_gather(wire: DType, elems: usize, pipe_gather_bytes: usize) -> bool {
    wire_bytes(wire, elems) > pipe_gather_bytes
}
