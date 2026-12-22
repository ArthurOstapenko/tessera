//! CUDA kernels for diffusion transformers and their VAE decoders.

/// An off-by-default rule: `<kernel>:enable=1` turns it on.
macro_rules! opt_in {
    ($kernel:literal) => {
        tessera_lower::knob_table! {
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
mod attn_o;
mod dual_swiglu_mxfp8;
mod flash_d512;
mod group_norm;
mod near_narrow;
mod qkv_norm_rope;
mod swiglu_mxfp8;
mod ws_mm;

pub use attn_o::{QkvRope, match_qkv_rope, xpre_o_drafts};
pub use qkv_norm_rope::MropeHead;
pub use tessera_cuda_rocm_attention::ATTN_XPRE;

use tessera_cuda_linear::mxfp8_prefill as pf;
use tessera_linear::{Epi, MatmulBase};
use tessera_lower::{Draft, Read, Tree};

pub(crate) fn pack_flags(bits: &[(bool, u32)]) -> u32 {
    bits.iter()
        .fold(0u32, |acc, &(on, b)| if on { acc | b } else { acc })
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
    let ks = if tile { 1 } else { pf::split_k(b, knobs) };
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
        let reads = pf::mm_reads(drafts.len() - 1, Read::Node(b.w), epi);
        drafts.push(Draft::new(mm, reads, b.m * b.n));
        return Some(());
    }
    if tile {
        return None;
    }
    let w = pf::MmWeight {
        read: Read::Node(b.w),
        f32: false,
        form: b.form,
    };
    pf::push_prefill_mm(drafts, b, epi, [ks, knobs.min_rows_128], false, knobs, w);
    Some(())
}
