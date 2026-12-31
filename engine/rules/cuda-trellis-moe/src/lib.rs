//! CUDA fused trellis MoE rules. Linking registers them.

#![recursion_limit = "256"]

mod fp4_shadow;
#[cfg(test)]
mod knobs_test;
mod moe_decode;
mod moe_decode_pick;
mod moe_decode_plain;
mod moe_prefill;

pub use moe_decode::relu2_defers;

use tessera_cuda_rocm_trellis::{
    CodedChain, MixSite, any_knob_set, cast_kernel, coded_compute, down_two_phase, dtr_needs,
    group_draft, match_mix, one_launch, parse_trellis, pre_len, pre_needs, prefill_min_rows,
    walk_chain, wide_k2_def,
};
use tessera_device::io::BLOCK;
use tessera_device::trellis_form::{elem, is_k2_form, is_q7x, max_tiles, meta_len, mx8_codes};
use tessera_device::{cuda_rule, f32_only, sm_arch};
use tessera_lower::plan_target;

/// The largest u32 kernel row or count argument.
const U32_MOST: u64 = u32::MAX as u64;

/// Zero-spill mixed PMUL1X F16 gate and up widths.
macro_rules! mixed_f16_pairs {
    ($table:ident) => {
        $table![
            (3, 4, "k1p5_k2"),
            (4, 3, "k2_k1p5"),
            (3, 5, "k1p5_k2p5"),
            (5, 3, "k2p5_k1p5"),
            (3, 6, "k1p5_k3"),
            (6, 3, "k3_k1p5"),
            (4, 5, "k2_k2p5"),
            (5, 4, "k2p5_k2"),
            (4, 6, "k2_k3"),
            (6, 4, "k3_k2"),
            (4, 8, "k2_k4"),
            (8, 4, "k4_k2"),
            (5, 6, "k2p5_k3"),
            (6, 5, "k3_k2p5"),
            (5, 8, "k2p5_k4"),
            (8, 5, "k4_k2p5"),
            (6, 8, "k3_k4"),
            (8, 6, "k4_k3")
        ]
    };
}
use mixed_f16_pairs;

/// A picked hand entry and the facts its defines need.
#[derive(Clone, Copy)]
pub(crate) struct Pick {
    pub(crate) entry: &'static str,
    pub(crate) k2_gen: bool,
    pub(crate) smem: usize,
    /// The one book the entry runs, or 0 for all.
    pub(crate) book: usize,
    /// The width of a hand entry for one code.
    pub(crate) k2: Option<usize>,
    /// Up width when it differs from the gate width.
    pub(crate) uk2: Option<usize>,
}

impl Pick {
    /// A hand entry for `book`, and width `k2` if given.
    pub(crate) fn new(entry: &'static str, smem: usize, book: u32, k2: Option<u32>) -> Self {
        let (book, k2) = (book as usize, k2.map(|k| k as usize));
        Pick {
            entry,
            k2_gen: false,
            smem,
            book,
            k2,
            uk2: None,
        }
    }
    /// A generic entry for half-bit forms.
    pub(crate) fn k2_gen(entry: &'static str, smem: usize) -> Self {
        Pick {
            k2_gen: true,
            ..Pick::new(entry, smem, 0, None)
        }
    }
}

/// Packed scale mode: 0 f32, 1 f16, 2 b128_f16.
pub(crate) fn scale_mode(name: &str) -> u32 {
    match name {
        "f16" => 1,
        "b128_f16" => 2,
        _ => 0,
    }
}

pub(crate) fn scale_accepts(flags: u32, shift: u32, form: &dyn tessera_lower::form::Load) -> bool {
    let want = match (flags >> shift) & 3 {
        1 => "f16",
        2 => "b128_f16",
        _ => "f32",
    };
    form.name() == want
}

pub(crate) fn scale_elem_bytes(flags: u32, shift: u32) -> f64 {
    match (flags >> shift) & 3 {
        1 => 2.0,
        2 => 2.0 / 128.0,
        _ => 4.0,
    }
}
