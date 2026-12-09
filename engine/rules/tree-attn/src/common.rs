//! Shared pattern matchers and kept-layout helpers for tree-attention rules.

use tessera_codegen::kept::{DENSE, Layout};
use tessera_graph::{DType, Mask, Op, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Extent, T, Term, Tree};

pub(crate) const LOCAL: &[(&str, &str)] = &[("tree_common.cuh", include_str!("tree_common.cuh"))];
pub(crate) const RING_SHIFT: usize = 32;
pub(crate) const MAX_COMPACT_ROWS: usize = 64;

/// Shared descriptor for KV compaction kernels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CompactSpec {
    pub rows: usize,
    pub seqs: usize,
    pub context: usize,
    pub row_bytes: usize,
    pub kept: &'static dyn Layout,
    pub sparse: bool,
    pub kept_form: &'static dyn Stored,
}

/// Extracted ragged tree-attention site (with optional trailing MLA slice).
pub(crate) struct TreeAttendSite {
    pub q: T,
    pub k: T,
    pub v: T,
    pub slots: T,
    pub positions: T,
    pub ids: Option<T>,
    pub sinks: Option<T>,
    pub tree_meta: T,
    pub scale: f32,
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub out_dim: usize,
    pub seqs: usize,
    pub keys: Extent,
    pub picks: usize,
    pub back_win: u32,
    pub sink_mode: usize,
    pub context: usize,
    pub kept: &'static dyn Layout,
    pub sparse: bool,
    pub k_form: &'static dyn Stored,
    pub v_form: &'static dyn Stored,
    pub q_form: &'static dyn Stored,
    pub sink_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

/// Maps `f32`/`bf16` form to `Some(is_bf16)`.
pub(crate) fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

/// Checks if `form` matches the chosen `f32`/`bf16` mode.
pub(crate) fn io_match(is_bf16: bool, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(is_bf16)
}

/// Returns `(stride_context, layout)` for dense, ring, or paged kept caches.
pub(crate) fn kept_stride(
    layout: &'static dyn Layout,
    context: usize,
) -> Option<(usize, &'static dyn Layout)> {
    match layout.page() {
        Some(page) if page.is_power_of_two() && page >= 2 => Some((context.div_ceil(page), layout)),
        None if layout.name() == "dense" || layout.name() == "ring" => Some((context, layout)),
        _ => None,
    }
}

/// Encodes layout shift: `0` dense, `32` ring, else `log2(page)`.
pub(crate) fn page_shift(layout: &'static dyn Layout) -> usize {
    match layout.page() {
        Some(page) => page.trailing_zeros() as usize,
        None if layout.name() == "ring" => RING_SHIFT,
        None => 0,
    }
}

/// Heuristic split-K count balancing parallelism and reduction overhead.
pub(crate) fn split_count(rows: usize, heads: usize, keys_hint: usize, head_tile: usize) -> usize {
    if keys_hint <= 128 {
        return 1;
    }
    let blocks = rows * heads.div_ceil(head_tile);
    let target = 64usize;
    let raw = target.div_ceil(blocks.max(1));
    let max_splits = (keys_hint / 128).clamp(1, 32);
    raw.clamp(1, max_splits)
}

/// Matches tree `Op::Attend`, optionally fused with MLA slice.
pub(crate) fn match_tree_attend(tree: &Tree, at: T, allow_slice: bool) -> Option<TreeAttendSite> {
    let outer = tree.node(at);
    let (attend_t, out_dim_opt) = match (&outer.term, allow_slice) {
        (Term::Op(Op::View(View::Slice { axis: 2, start, .. })), true)
            if !tree.root(outer.args[0])
                && matches!(start, tessera_graph::DimExpr::Const(0))
                && matches!(tree.node(outer.args[0]).term, Term::Op(Op::Attend(_))) =>
        {
            let inner = outer.args[0];
            let sliced = *outer.shape.last()?;
            (inner, Some(sliced))
        }
        _ => (at, None),
    };
    let node = tree.node(attend_t);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if !a.tree || !a.ragged || !a.mask.causal() || a.rel_bias {
        return None;
    }
    let (q, k, v, slots, positions) = (
        node.args[0],
        node.args[1],
        node.args[2],
        node.args[3],
        node.args[4],
    );
    let ids = a.ids_arg().map(|i| node.args[i]);
    let sinks = a.sinks_arg().map(|i| node.args[i]);
    let tree_meta = node.args[a.tree_meta_arg()?];

    let &[rows, heads, k_dim] = &tree.node(q).shape[..] else {
        return None;
    };
    let &[seqs, _most, kv_heads, kw] = &tree.node(k).shape[..] else {
        return None;
    };
    let &[v_seqs, _, v_kv_heads, v_dim] = &tree.node(v).shape[..] else {
        return None;
    };
    if rows == 0
        || heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || kw != k_dim
        || v_seqs != seqs
        || v_kv_heads != kv_heads
    {
        return None;
    }
    let out_dim = out_dim_opt.unwrap_or(v_dim);
    if out_dim == 0 || out_dim > v_dim {
        return None;
    }
    let (layout, context, sparse) = match (&tree.node(k).term, &tree.node(v).term) {
        (Term::Op(Op::Append(ki)), Term::Op(Op::Append(vi))) => {
            let (_, layout, context) = tree.kept_layout(*ki)?;
            let (_, vlayout, vctx) = tree.kept_layout(*vi)?;
            if layout.name() != vlayout.name() || context != vctx {
                return None;
            }
            let sparse = tree.is_sparse_kept(*ki);
            if sparse != tree.is_sparse_kept(*vi) {
                return None;
            }
            (layout, context, sparse)
        }
        (Term::Op(Op::Append(_)), _) | (_, Term::Op(Op::Append(_))) => return None,
        _ => (DENSE, _most, false),
    };
    let picks = ids.map_or(0, |id| tree.elements(id) / rows.max(1));
    let back_win = match a.mask {
        Mask::Back(w) => w.min(u32::MAX as u64 - 1) as u32,
        _ => u32::MAX,
    };
    let sink_mode = match sinks {
        None => 0,
        Some(s) if tree.node(s).shape.len() > 1 => 2,
        Some(_) => 1,
    };
    let sink_form = sinks.map_or(tree.node(q).form, |s| tree.node(s).form);
    if tree.node(slots).form.dtype() != DType::U32
        || tree.node(positions).form.dtype() != DType::U32
        || tree.node(tree_meta).form.dtype() != DType::U32
    {
        return None;
    }
    Some(TreeAttendSite {
        q,
        k,
        v,
        slots,
        positions,
        ids,
        sinks,
        tree_meta,
        scale: a.scale,
        rows,
        heads,
        kv_heads,
        k_dim,
        v_dim,
        out_dim,
        seqs,
        keys: tree.node(k).extents[1],
        picks,
        back_win,
        sink_mode,
        context,
        kept: layout,
        sparse,
        k_form: tree.node(k).form,
        v_form: tree.node(v).form,
        q_form: tree.node(q).form,
        sink_form,
        out_form: outer.form,
    })
}
