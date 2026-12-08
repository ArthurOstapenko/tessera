use super::Pattern;
use crate::tree::{T, Term, Tree};
use tessera_graph::{DimExpr, Op, Select, View};

/// A matmul input of each pixel's neighbours, gathered by id.
#[derive(Clone, Copy, Debug)]
pub struct Near {
    /// The activations, `[.., in_pixels, cin]`.
    pub src: T,
    /// Neighbour ids, `[pixels, taps]`. Past `in_pixels` reads zero.
    pub ids: T,
    pub in_pixels: usize,
    pub pixels: usize,
    pub cin: usize,
    pub taps: usize,
}

/// `t`'s one argument, if `t` is the view `want`.
fn view(tree: &Tree, t: T, want: &View) -> Option<T> {
    let n = tree.node(t);
    (n.term == Term::Op(Op::View(want.clone()))).then(|| n.args[0])
}

impl Pattern for Near {
    /// `reshape(permute(gather(permute(src), ids)))`, the shape models trace.
    fn find(tree: &Tree, at: T) -> Option<Self> {
        let Term::Op(Op::View(View::Reshape(_))) = &tree.node(at).term else {
            return None;
        };
        let near = view(
            tree,
            tree.node(at).args[0],
            &View::Permute(vec![2, 0, 1, 3]),
        )?;
        let g = tree.node(near);
        if g.term != Term::Op(Op::Select(Select::Gather)) {
            return None;
        }
        let (src, mut ids) = (
            view(tree, g.args[0], &View::Permute(vec![1, 0, 2]))?,
            g.args[1],
        );
        let [_, in_pixels, cin] = tree.node(src).shape[..] else {
            return None;
        };
        let [pixels, taps] = tree.node(ids).shape[..] else {
            return None;
        };
        if !tree.root(ids)
            && matches!(
                &tree.node(ids).term,
                Term::Op(Op::View(View::Slice { axis: 0, start, .. })) if *start == DimExpr::Const(0)
            )
            && let base = tree.node(ids).args[0]
            && let [cap, bt] = tree.node(base).shape[..]
            && bt == taps
            && cap >= pixels
        {
            ids = base;
        }
        let form = tree.node(src).form;
        let ok =
            pixels > 0 && in_pixels > 0 && taps > 0 && form.dtype().is_float() && form.block() == 1;
        ok.then_some(Self {
            src,
            ids,
            in_pixels,
            pixels,
            cin,
            taps,
        })
    }
}
