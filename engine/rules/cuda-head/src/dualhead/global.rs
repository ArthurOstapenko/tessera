//! Multi-rank `shard_topk` / `shard_argmax` global top-1 matcher for `dualhead`.

use super::{NARROW, Share, Stage, base, bounds_u32, screened, target};
use tessera_graph::{DType, Op, Select, Stage as GStage, View};
use tessera_lower::kernels::AllGather;
use tessera_lower::{Draft, Read, T, Term, Tree, sites};

/// Peels reshapes toward their source node (`absorbs` checks leaks).
fn peel_reshapes(tree: &Tree, mut t: T) -> T {
    while matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
    }
    t
}

/// Matches a unit slice along axis 1 at `at_col`.
fn slice_col(tree: &Tree, t: T, at_col: u64) -> Option<T> {
    let n = tree.node(t);
    let Term::Op(Op::View(View::Slice {
        axis: 1,
        start,
        len,
    })) = &n.term
    else {
        return None;
    };
    (tree.eval(start)? == at_col && tree.eval(len)? == 1).then_some(n.args[0])
}

/// Verifies invalid-index `-inf` mask chain from sharded argmax/topk.
fn match_pad_mask(tree: &Tree, t: T, idx_f: T, whole: usize) -> bool {
    let mut cur = t;
    for stage in [GStage::Scale(1e10), GStage::Scale(-1e30)] {
        if tree.node(cur).term != Term::Stage(stage) {
            return false;
        }
        cur = tree.node(cur).args[0];
    }
    if tree.node(cur).term == Term::Stage(GStage::Min(1.0)) {
        cur = tree.node(cur).args[0];
    }
    for stage in [
        GStage::Max(0.0),
        GStage::Shift(-((whole.saturating_sub(1)) as f32)),
    ] {
        if tree.node(cur).term != Term::Stage(stage) {
            return false;
        }
        cur = tree.node(cur).args[0];
    }
    cur == idx_f
}

/// Extracts `(all_idx_f, pad_id)` from `idx_ext` of `shard_topk_from`.
fn match_idx_ext(tree: &Tree, t: T, rows: usize, ranks: usize) -> Option<(T, usize)> {
    let n = tree.node(t);
    if n.term != Term::Op(Op::View(View::Concat))
        || n.args.len() != 2
        || n.shape != [rows, ranks + 1]
    {
        return None;
    }
    let (all_idx_f, pad_col) = (n.args[0], n.args[1]);
    if tree.node(all_idx_f).shape != [rows, ranks] || tree.node(pad_col).shape != [rows, 1] {
        return None;
    }
    let Term::Stage(GStage::Shift(pad_id)) = tree.node(pad_col).term else {
        return None;
    };
    let scaled = tree.node(pad_col).args[0];
    if tree.node(scaled).term != Term::Stage(GStage::Scale(0.0)) {
        return None;
    }
    let first_idx = tree.node(scaled).args[0];
    if slice_col(tree, first_idx, 0) != Some(all_idx_f) {
        return None;
    }
    if !pad_id.is_finite() || pad_id < 0.0 || pad_id > u32::MAX as f32 {
        return None;
    }
    let pad = pad_id as usize;
    if (pad as u32 as f32) != pad_id {
        return None;
    }
    Some((all_idx_f, pad))
}

/// Matches a `shard_topk` global top-1 reduction over a screened head.
pub(super) fn propose_global(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    let n = tree.node(at);
    if n.term != Term::Op(Op::Cast(DType::U32)) || n.form.name() != "u32" {
        return None;
    }
    let tk_t = peel_reshapes(tree, n.args[0]);
    let tk = tree.node(tk_t);
    if tk.term != Term::Op(Op::Select(Select::Take)) {
        return None;
    }
    let [idx_ext, pick_t] = tk.args[..] else {
        return None;
    };
    let sites::Top {
        x: all_val,
        rows,
        width: ranks,
        k: 1,
        first: 0,
        whole: pick_whole,
    } = tree.site(pick_t)?
    else {
        return None;
    };
    if ranks < 2 || ranks != tree.ranks() || pick_whole != ranks || tree.elements(at) != rows {
        return None;
    }
    let (all_idx_f, pad, padded) = match match_idx_ext(tree, idx_ext, rows, ranks) {
        Some((all_idx_f, pad)) => (all_idx_f, pad, true),
        None if tree.node(idx_ext).shape == [rows, ranks] => (idx_ext, 0, false),
        None => return None,
    };
    let gathered = slice_col(tree, peel_reshapes(tree, all_val), 0)?;
    if slice_col(tree, peel_reshapes(tree, all_idx_f), 1) != Some(gathered) {
        return None;
    }
    let g_node = tree.node(gathered);
    if g_node.term != Term::Stage(GStage::AllGather) || g_node.shape != [rows, 2, ranks] {
        return None;
    }
    let both = tree.node(g_node.args[0]);
    if both.term != Term::Op(Op::View(View::Permute(vec![0, 2, 1]))) {
        return None;
    }
    let cat = tree.node(both.args[0]);
    if cat.term != Term::Op(Op::View(View::Concat))
        || cat.args.len() != 2
        || cat.shape != [rows, 1, 2]
    {
        return None;
    }
    let local_idx_f = peel_reshapes(tree, cat.args[1]);
    if tree.node(local_idx_f).term != Term::Op(Op::Cast(DType::F32)) {
        return None;
    }
    let local_idx = tree.node(local_idx_f).args[0];
    let sites::Top {
        x: mat,
        rows: mrows,
        width,
        k: 1,
        first,
        whole,
    } = tree.site(local_idx)?
    else {
        return None;
    };
    let even_ranks = width < whole && tree.even_parts() && whole == width * ranks;
    if mrows != rows
        || !even_ranks
        || whole > (1usize << 24)
        || (padded && pad < whole)
        || tree.node(mat).term != Term::Op(Op::Matmul)
        || tree.node(mat).form.name() != "f32"
    {
        return None;
    }
    let val_src = peel_reshapes(tree, cat.args[0]);
    let is_take = |t: T| {
        let tn = tree.node(t);
        tn.term == Term::Op(Op::Select(Select::Take)) && tn.args == [mat, local_idx]
    };
    let val_node = tree.node(val_src);
    let val_ok = val_node.term == Term::Stage(GStage::Add)
        && val_node.args.len() == 2
        && ((is_take(val_node.args[0])
            && match_pad_mask(tree, val_node.args[1], local_idx_f, whole))
            || (is_take(val_node.args[1])
                && match_pad_mask(tree, val_node.args[0], local_idx_f, whole)));
    if !val_ok {
        return None;
    }
    let ([x, w, records], mut h) = screened(tree, mat, port)?;
    if !h.exact
        || h.rows != rows
        || h.n != width
        || h.n <= NARROW
        || first.checked_add(width).is_none_or(|end| end > whole)
        || u32::try_from(first).is_err()
        || u32::try_from(whole).is_err()
        || u32::try_from(pad).is_err()
    {
        return None;
    }
    let global_floor = Share::at(&tree.knobs, target(tree, rows)).global_floor() != 0;
    h.first = first;
    h.whole = whole;
    h.ranks = ranks;
    h.pad = pad;
    h.floor_ranks = if global_floor { ranks } else { 1 };
    let (rtiles, stiles) = (h.rescore_tiles(), h.screen_tiles());
    let screen = Draft::new(h, [x, records], bounds_u32(rows, h.n) + 2 * rows * stiles);
    let seed = Draft::new(
        h.at(Stage::Seed),
        [Read::Node(x), Read::Node(w), Read::Draft(0)],
        rows,
    );
    let pairs_ag = AllGather {
        len: 2 * rows * ranks,
        rows,
        wire: DType::F32,
        bf16: false,
        widths: Vec::new(),
    };
    if global_floor {
        let floors_ag = AllGather {
            len: rows * ranks,
            rows,
            wire: DType::F32,
            bf16: false,
            widths: Vec::new(),
        };
        return Some(Ok(vec![
            screen,
            seed,
            Draft::new(floors_ag, [Read::Draft(1)], rows * ranks),
            Draft::new(
                h.at(Stage::Rescore),
                [Read::Node(x), Read::Node(w), Read::Draft(0), Read::Draft(2)],
                2 * rows * rtiles,
            ),
            Draft::new(h.at(Stage::Fold(false, 2)), [Read::Draft(3)], 2 * rows),
            Draft::new(pairs_ag, [Read::Draft(4)], 2 * rows * ranks),
            Draft::new(h.at(Stage::FoldGlobal), [Read::Draft(5)], rows),
        ]));
    }
    Some(Ok(vec![
        screen,
        seed,
        Draft::new(
            h.at(Stage::Rescore),
            [Read::Node(x), Read::Node(w), Read::Draft(0), Read::Draft(1)],
            2 * rows * rtiles,
        ),
        Draft::new(h.at(Stage::Fold(false, 2)), [Read::Draft(2)], 2 * rows),
        Draft::new(pairs_ag, [Read::Draft(3)], 2 * rows * ranks),
        Draft::new(h.at(Stage::FoldGlobal), [Read::Draft(4)], rows),
    ]))
}
