//! CUDA LM head picks, screened by an INT4 copy.

/// An off-by-default rule: `<kernel>:enable=1` turns it on.
macro_rules! opt_in {
    ($kernel:literal) => {
        tessera_registry::knob_table! {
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
use tessera_graph::{Op, View};
use tessera_linear::{Epi, MatmulBase};
use tessera_lower::{Draft, Read, T, Term, Tree};

pub(crate) fn pack_flags(bits: &[(bool, u32)]) -> u32 {
    bits.iter()
        .fold(0u32, |acc, &(on, b)| if on { acc | b } else { acc })
}

pub(crate) fn push_mxfp8_mm_drafts(
    tree: &Tree,
    drafts: &mut Vec<Draft>,
    x_draft: usize,
    b: &MatmulBase,
    epi: &Epi,
    knobs: &pf::PrefillKnobs,
) -> Option<()> {
    let base = b.m.div_ceil(128) * b.n.div_ceil(128);
    let ks = pf::pick_split_k(
        base,
        knobs.min_groups_128,
        knobs.target_sk_groups,
        b.k / 128,
        4,
        8,
        b.m,
        b.n,
    );
    // Only the warp-specialized GEMM reads tiled weights.
    let tile = tessera_linear::io::tile_weight(b.form);
    let ks = if tile { 1 } else { ks };
    pf::check_bounds(b.m, b.n, b.k, ks)?;
    let reads = [Read::Draft(x_draft), Read::Node(b.w)]
        .into_iter()
        .chain(epi.other.map(Read::Node))
        .chain(epi.bias2.map(Read::Node));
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
        drafts.push(Draft::new(mm, reads, b.m * b.n));
        return Some(());
    }
    if tile {
        return None;
    }
    let strip = [knobs.min_rows_128.max(256), (b.k / 512).min(8).max(ks)];
    let mk_mm = |ks, e: Option<&Epi>| pf::CudaMxfp8Mm {
        big: false,
        m: b.m,
        n: b.n,
        k: b.k,
        ks,
        strip,
        mode: e.map_or(0, |x| x.mode),
        y_bf16: e.is_some_and(|x| x.y_bf16),
        o_bf16: e.is_some_and(|x| x.o_bf16),
        w_f32: false,
        inline_x: false,
        x_bf16: false,
        evict: None,
        form: b.form,
        min_blocks: knobs.mm_blk,
    };
    if ks > 1 {
        let mm = Draft::new(
            mk_mm(ks, None),
            [Read::Draft(x_draft), Read::Node(b.w)],
            ks * b.m * b.n,
        );
        let red = pf::split_red_draft(
            true,
            b.m,
            b.n,
            [ks, strip[1]],
            epi,
            x_draft + 1,
            knobs.red_blk,
        );
        drafts.push(mm);
        drafts.push(red);
        return Some(());
    }
    drafts.push(Draft::new(mk_mm(1, Some(epi)), reads, b.m * b.n));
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

/// The source, row width and start of a row slice.
pub fn peel_row_slice(
    tree: &Tree,
    orig: T,
    rows: usize,
    row_w: usize,
    align: usize,
) -> Option<(T, usize, usize)> {
    let form = tree.node(orig).form.name();
    let mut cur = orig;
    while !tree.root(cur) && matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_)))) {
        cur = tree.node(cur).args[0];
    }
    if !tree.root(cur)
        && let Term::Op(Op::View(View::Slice { axis, start, len })) = &tree.node(cur).term
    {
        let src = tree.node(cur).args[0];
        let sh = &tree.node(src).shape;
        let last = sh.last().copied().unwrap_or(0);
        if (*axis as usize) + 1 == sh.len()
            && tree.node(src).form.name() == form
            && tree.elements(src) == rows * last
            && last.is_multiple_of(align)
            && let Some(st) = tree.eval(start).and_then(|v| usize::try_from(v).ok())
            && let Some(ln) = tree.eval(len).and_then(|v| usize::try_from(v).ok())
            && ln == row_w
            && st.is_multiple_of(align)
            && st + row_w <= last
        {
            return Some((src, last, st));
        }
    }
    None
}
