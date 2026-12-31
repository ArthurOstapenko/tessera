//! Metal 4 tensor-op stacked and linear rules. Linking registers them.

mod moe_mxfp4;
mod stacked_i8;
mod stacked_metal;
mod stacked_mx;

pub(crate) use stacked_metal::Entry as StackedEntry;
use stacked_metal::{StackedRaw, match_stacked_raw};
use std::sync::OnceLock;
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{T, Tree};

pub(crate) fn act_fmt(form: &dyn Stored) -> Option<usize> {
    tessera_lower::form::metal_code(form, false)
}

pub(crate) const fn tx_entry(
    name: &'static str,
    threads: usize,
    smem: usize,
    tile_m: usize,
    tile_n: usize,
) -> StackedEntry {
    StackedEntry {
        name,
        threads,
        smem,
        tile_m,
        tile_n,
        tile: false,
    }
}

/// Matched stacked matmul site with peeled views and forms.
pub(crate) struct StackedSite {
    pub(crate) mm_t: T,
    pub(crate) x: T,
    pub(crate) b_leaf: T,
    pub(crate) b_rows: usize,
    pub(crate) b_first: usize,
    pub(crate) b_width: usize,
    pub(crate) swapped: bool,
    pub(crate) batches: usize,
    pub(crate) rows: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) x_stride: [usize; 2],
    pub(crate) o_stride: [usize; 2],
    pub(crate) x_form: &'static dyn Stored,
    pub(crate) leaf_form: &'static dyn Stored,
    pub(crate) w_form: &'static dyn Stored,
    pub(crate) out_form: &'static dyn Stored,
    pub(crate) x_fmt: usize,
    pub(crate) out_fmt: usize,
    pub(crate) out_len: usize,
    pub(crate) mx: bool,
}

/// Matches a stacked matmul with optional output swap permute.
pub(crate) fn match_stacked(tree: &Tree, at: T) -> Option<StackedSite> {
    let ([mm_t, x, b_leaf], dims, swapped, (x_stride, o_stride)): StackedRaw =
        match_stacked_raw(tree, at)?;
    let [batches, rows, n, k, b_rows, b_first, b_width] = dims;
    let x_form = plain(tree.node(x).form);
    let leaf_form = tree.node(b_leaf).form;
    let out_form = writable(tree.node(at).form);
    let mx = leaf_form.name() == "mxfp8";
    let w_form = if mx { leaf_form } else { plain(leaf_form) };
    let (x_fmt, out_fmt) = (act_fmt(x_form)?, act_fmt(out_form)?);
    Some(StackedSite {
        mm_t,
        x,
        b_leaf,
        b_rows,
        b_first,
        b_width,
        swapped,
        batches,
        rows,
        n,
        k,
        x_stride,
        o_stride,
        x_form,
        leaf_form,
        w_form,
        out_form,
        x_fmt,
        out_fmt,
        out_len: tree.elements(at),
        mx,
    })
}

pub(crate) fn leak_source(cell: &'static OnceLock<&'static str>, parts: &[&str]) -> &'static str {
    cell.get_or_init(|| {
        let mut out = String::new();
        for part in parts {
            out.push_str(part);
            out.push('\n');
        }
        Box::leak(out.into_boxed_str())
    })
}
