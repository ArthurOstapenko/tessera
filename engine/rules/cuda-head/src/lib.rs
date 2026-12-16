//! CUDA LM head picks, screened by an INT4 copy.

/// An off-by-default rule: `<kernel>:enable=1` turns it on.
macro_rules! opt_in {
    ($kernel:literal) => {
        tessera_kernel_registry::knob_table! {
            kernel $kernel as OptIn;
            enable = 0, knob 0..=1;
        }

        /// Whether the recipe turned this rule on.
        fn opted_in(tree: &tessera_lower::Tree) -> bool {
            OptIn::of(&tree.knobs).enable() == 1
        }
    };
}

mod adaln_norm;
mod dual_swiglu_mxfp8;
mod dualhead;
mod ec_mxfp8;
mod flash_d512;
mod fp8_g128_mma;
mod gated_add_norm;
mod group_norm;
mod near_narrow;
mod packed_d256_fp8;
mod qkv_norm_rope;
mod situ_act;
mod swiglu_mxfp8;
mod trellis_multi;
mod ws_mm;

pub use dualhead::SCREEN_KERNEL;
pub use packed_d256_fp8::{QkvRope, match_qkv_rope, xpre_o_drafts};
pub use qkv_norm_rope::MropeHead;

use tessera_cuda_linear::mxfp8_prefill as pf;
use tessera_device::module_text as kernel_text;
use tessera_linear::{Epi, MatmulBase};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Read, Tree};

pub(crate) fn pack_flags(bits: &[(bool, u32)]) -> u32 {
    bits.iter()
        .fold(0u32, |acc, &(on, b)| if on { acc | b } else { acc })
}

/// The weight read of an MXFP8 prefill matmul.
pub(crate) struct MmWeight {
    pub read: Read,
    pub f32: bool,
    pub form: &'static dyn Stored,
}

/// Split-K count of a 128-row MXFP8 prefill matmul.
fn split_k(b: &MatmulBase, knobs: &pf::PrefillKnobs) -> usize {
    let base = b.m.div_ceil(128) * b.n.div_ceil(128);
    pf::pick_split_k(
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
fn push_prefill_mm(
    drafts: &mut Vec<Draft>,
    b: &MatmulBase,
    epi: &Epi,
    [ks, min_rows]: [usize; 2],
    big: bool,
    knobs: &pf::PrefillKnobs,
    w: MmWeight,
) {
    let x = drafts.len() - 1;
    let strip = [min_rows.max(256), (b.k / 512).min(8).max(ks)];
    let fused = if ks == 1 { *epi } else { Epi::default() };
    let kernel = pf::CudaMxfp8Mm {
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
        let red = pf::split_red_draft(true, b.m, b.n, [ks, strip[1]], epi, x + 1, knobs.red_blk);
        drafts.push(red);
    }
}

/// Tile draft `x`, the weight, then the epilogue operands.
fn mm_reads(x: usize, w: Read, epi: &Epi) -> impl Iterator<Item = Read> {
    [Read::Draft(x), w]
        .into_iter()
        .chain(epi.other.map(Read::Node))
        .chain(epi.bias2.map(Read::Node))
}

/// Matmul drafts after `drafts` when `b` fills the tiles.
pub(crate) fn staged_mm(
    mut drafts: Vec<Draft>,
    b: &MatmulBase,
    epi: &Epi,
    (big, min_rows): (bool, usize),
    knobs: &pf::PrefillKnobs,
    w: MmWeight,
) -> Option<Vec<Draft>> {
    if b.m < min_rows || (big && b.m.div_ceil(256) * b.n.div_ceil(128) < knobs.min_groups_128) {
        return None;
    }
    let ks = if big { 1 } else { split_k(b, knobs) };
    pf::check_bounds(b.m, b.n, b.k, ks)?;
    push_prefill_mm(&mut drafts, b, epi, [ks, min_rows], big, knobs, w);
    Some(drafts)
}

/// Prefill matmul drafts on the last draft's MXFP8 tiles.
pub(crate) fn push_mxfp8_mm_drafts(
    tree: &Tree,
    drafts: &mut Vec<Draft>,
    b: &MatmulBase,
    epi: &Epi,
    knobs: &pf::PrefillKnobs,
) -> Option<()> {
    // Tiled weights are for the warp-specialized GEMM.
    let tile = tessera_linear::io::tile_weight(b.form);
    let ks = if tile { 1 } else { split_k(b, knobs) };
    pf::check_bounds(b.m, b.n, b.k, ks)?;
    if let Some(cfg) = ws_mm::pick(tree, b.m, b.n, b.k, b.form, false).filter(|_| ks == 1) {
        let mm = ws_mm::CudaWsMm {
            m: b.m,
            n: b.n,
            k: b.k,
            mode: epi.mode,
            y_bf16: epi.y_bf16,
            o_bf16: epi.o_bf16,
            form: b.form,
            cfg,
        };
        let reads = mm_reads(drafts.len() - 1, Read::Node(b.w), epi);
        drafts.push(Draft::new(mm, reads, b.m * b.n));
        return Some(());
    }
    if tile {
        return None;
    }
    let w = MmWeight {
        read: Read::Node(b.w),
        f32: false,
        form: b.form,
    };
    push_prefill_mm(drafts, b, epi, [ks, knobs.min_rows_128], false, knobs, w);
    Some(())
}

pub(crate) fn bf16_defs(
    x_key: &'static str,
    x_bf16: bool,
    y_key: &'static str,
    y_bf16: bool,
) -> Vec<(&'static str, usize)> {
    [(x_bf16, x_key), (y_bf16, y_key)]
        .into_iter()
        .filter_map(|(on, k)| on.then_some((k, 1)))
        .collect()
}
