//! Shared helpers, constants, and bounds checks for DFlash CUDA rules.

use tessera_graph::{Op, View};
use tessera_lower::form::Load as Stored;
pub(crate) use tessera_lower::plan_target;
use tessera_lower::{Extent, T, Term, Tree};

pub(crate) fn max_width(threads: usize) -> usize {
    (u32::MAX as usize) - threads * 4
}

pub(crate) fn max_grid_x(threads: usize) -> usize {
    (u32::MAX as usize) / threads
}

pub const ENTRIES: [&str; 9] = [
    "cuda_dflash_codes",
    "cuda_dflash_rms",
    "cuda_dflash_gate",
    "cuda_dflash_refine_gate",
    "cuda_dflash_out",
    "cuda_dflash_gather_pred",
    "cuda_dflash_refine_norm",
    "cuda_dflash_dot",
    "cuda_dflash_gather_dot",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Codes,
    Rms,
    Gate,
    RefineGate,
    Out,
    GatherPred,
    RefineNorm,
    Dot,
    GatherDot,
}

impl Kind {
    pub(crate) fn entry(self) -> &'static str {
        ENTRIES[self as usize]
    }

    pub(crate) fn smem_bytes(self, warps: usize) -> usize {
        match self {
            Self::Codes | Self::Rms | Self::RefineNorm => warps * 4,
            _ => 0,
        }
    }
}

/// Whether a plain float form is BF16.
pub(crate) fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

pub(crate) fn flag_bf16(flags: u8, bit: u8) -> bool {
    (flags & (1 << bit)) != 0
}

pub(crate) fn flag_bytes(flags: u8, bit: u8, elems: usize) -> f64 {
    (if flag_bf16(flags, bit) { 2 } else { 4 } * elems) as f64
}

/// Validates loop-wrap and launch-grid bounds for `dflash_bridge` kernels.
pub(crate) fn check_bridge_bounds(
    grid_x: usize,
    width: usize,
    threads: usize,
    counts: &[usize],
) -> bool {
    threads > 0
        && threads <= 1024
        && threads.is_multiple_of(32)
        && width > 0
        && width <= max_width(threads)
        && width.is_multiple_of(4)
        && (1..=max_grid_x(threads)).contains(&grid_x)
        && grid_x
            .checked_mul(threads)
            .and_then(|t| u32::try_from(t).ok())
            .is_some()
        && counts.iter().all(|&v| u32::try_from(v).is_ok())
}

pub(crate) fn pack_flags(bits: &[bool]) -> u8 {
    bits.iter()
        .enumerate()
        .fold(0u8, |acc, (i, &b)| acc | (u8::from(b) << i))
}

pub(crate) fn all_fixed(tree: &Tree, t: T) -> bool {
    tree.node(t)
        .extents
        .iter()
        .all(|e| matches!(e, Extent::Fixed(_)))
}

pub(crate) fn peel_reshapes(tree: &Tree, mut t: T) -> T {
    let want = tree.node(t).form.name();
    while !tree.root(t)
        && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_))))
        && tree.node(tree.node(t).args[0]).form.name() == want
    {
        t = tree.node(t).args[0];
    }
    t
}
