//! Prefill matmul drafts for rules that make the tiles.

use super::{CudaMxfp8Mm, PrefillKnobs, check_bounds, pick_split_k, split_red_draft};
use tessera_linear::{Epi, MatmulBase};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Read};

/// The weight read of an MXFP8 prefill matmul.
pub struct MmWeight {
    pub read: Read,
    pub f32: bool,
    pub form: &'static dyn Stored,
}

/// Split-K count of a 128-row MXFP8 prefill matmul.
pub fn split_k(b: &MatmulBase, knobs: &PrefillKnobs) -> usize {
    let base = b.m.div_ceil(128) * b.n.div_ceil(128);
    pick_split_k(
        base,
        knobs.min_groups_128,
        knobs.target_sk_groups,
        b.k / 128,
        4,
        8,
        b.m,
        b.n,
    )
}

/// Pushes the matmul of the last draft's tiles.
pub fn push_prefill_mm(
    drafts: &mut Vec<Draft>,
    b: &MatmulBase,
    epi: &Epi,
    [ks, min_rows]: [usize; 2],
    big: bool,
    knobs: &PrefillKnobs,
    w: MmWeight,
) {
    let x = drafts.len() - 1;
    let strip = [min_rows.max(256), (b.k / 512).min(8).max(ks)];
    let fused = if ks == 1 { *epi } else { Epi::default() };
    let kernel = CudaMxfp8Mm {
        big,
        m: b.m,
        n: b.n,
        k: b.k,
        ks,
        strip,
        mode: fused.mode,
        y_bf16: fused.y_bf16,
        o_bf16: fused.o_bf16,
        w_f32: w.f32,
        inline_x: false,
        x_bf16: false,
        evict: None,
        form: w.form,
        min_blocks: (!big).then_some(knobs.mm_blk).flatten(),
    };
    drafts.push(Draft::new(
        kernel,
        mm_reads(x, w.read, &fused),
        ks * b.m * b.n,
    ));
    if ks > 1 {
        let red = split_red_draft(true, b.m, b.n, [ks, strip[1]], epi, x + 1, knobs.red_blk);
        drafts.push(red);
    }
}

/// Tile draft `x`, the weight, then the epilogue operands.
pub fn mm_reads(x: usize, w: Read, epi: &Epi) -> impl Iterator<Item = Read> {
    [Read::Draft(x), w]
        .into_iter()
        .chain(epi.other.map(Read::Node))
        .chain(epi.bias2.map(Read::Node))
}

/// Matmul drafts after `drafts` when `b` fills the tiles.
pub fn staged_mm(
    mut drafts: Vec<Draft>,
    b: &MatmulBase,
    epi: &Epi,
    (big, min_rows): (bool, usize),
    knobs: &PrefillKnobs,
    w: MmWeight,
) -> Option<Vec<Draft>> {
    if b.m < min_rows || (big && b.m.div_ceil(256) * b.n.div_ceil(128) < knobs.min_groups_128) {
        return None;
    }
    let ks = if big { 1 } else { split_k(b, knobs) };
    check_bounds(b.m, b.n, b.k, ks)?;
    push_prefill_mm(&mut drafts, b, epi, [ks, min_rows], big, knobs, w);
    Some(drafts)
}
