//! Verifies shared `Expand` view roots and rank slices.

use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, DimExpr, EntryKind, Graph, Op, Parts, Placement, Role, Stage, View};
use tessera_lower::testing::{
    MockOp, by_name, expand, f32t, inp, made as r, mock, mock_fallback, mock_view, push_entry,
    reshape_one, stage,
};
use tessera_lower::{Device, Draft, T, Term, Tree, Wants, lower};
use tessera_testkit::graphs::push_node;

fn propose_mock_fuse_root(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !matches!(tree.node(at).term, Term::Stage(Stage::Add)) {
        return None;
    }
    let mut cur = at;
    while !tree.leaf(cur) {
        cur = tree.node(cur).args[0];
    }
    mock(tree, at, MockOp("mock_fuse", 1e-12), vec![cur])
}

#[test]
fn keeps_view_roots() {
    let dev = Device::default()
        .adding(r("mock_view", mock_view))
        .adding(r("mock_fallback", mock_fallback))
        .adding(r("mock_fuse", propose_mock_fuse_root));
    for (non_view_root, want_fused) in [(false, 1), (true, 0)] {
        let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
        let x_ty = f32t(vec![Rows.into(), 128u64.into()]);
        let x = inp(&mut g, 0, x_ty.clone());
        let base = if non_view_root {
            stage(&mut g, Stage::Scale(2.0), &[x], x_ty.clone())
        } else {
            x
        };
        let rsh = reshape_one(&mut g, base, 128);
        let exp_ty = f32t(vec![Rows.into(), 4u64.into(), 128u64.into()]);
        let a = expand(&mut g, rsh, 4u64, exp_ty.clone());
        let b = expand(&mut g, rsh, 4u64, exp_ty.clone());
        let sum = stage(&mut g, Stage::Add, &[a, b], exp_ty.clone());
        let out = stage(&mut g, Stage::Scale(3.0), &[a], exp_ty);
        let ins = [(Role::Tokens, &x_ty)];
        push_entry(&mut g, EntryKind::Forward, &ins, &[sum, out]);
        let plan = lower(&g, 0, &[(Rows, 8)], &dev).unwrap();
        assert_eq!(by_name(&plan, "mock_fuse").count(), want_fused);
    }
}

#[test]
fn map_peels_expand() {
    let steps = |seqs: u64| {
        let mut g = Graph::new(vec![Dim::bounded(Rows, 16)]);
        let full = f32t(vec![seqs.into(), Rows.into(), 8u64.into()]);
        let one = f32t(vec![seqs.into(), 1u64.into(), 8u64.into()]);
        let (x, s) = (inp(&mut g, 0, full.clone()), inp(&mut g, 1, one.clone()));
        let exp = expand(&mut g, s, Rows, full.clone());
        let out = stage(&mut g, Stage::Mul, &[x, exp], full.clone());
        let ins = [(Role::Tokens, &full), (Role::Tokens, &one)];
        push_entry(&mut g, EntryKind::Forward, &ins, &[out]);
        let dev = Device::default().adding(r("mock_view", mock_view));
        lower(&g, 0, &[(Rows, 8)], &dev).unwrap().steps.len()
    };
    assert_eq!((steps(1), steps(2)), (1, 2));
}

#[test]
fn sp_slice_axis0_expand() {
    use View::{Expand, Reshape, Slice};
    let mut g = Graph::new(vec![Dim::fixed(Rows, 8)]);
    let f = |a: DimExpr, b: u64, c: u64| f32t(vec![a, b.into(), c.into()]);
    let (r3d, r31) = (f(Rows.into(), 3, 4), f(Rows.into(), 3, 1));
    let (r131, r14) = (f(1u64.into(), 3, 1), f(Rows.into(), 1, 4));
    let (r3, mut own) = (f32t(vec![3u64.into()]), r3d.clone());
    own.placement = Placement::Owned { axis: 0 };
    let (xo, a) = (inp(&mut g, 0, own.clone()), inp(&mut g, 1, r3d.clone()));
    let (b, s) = (inp(&mut g, 2, r3d.clone()), inp(&mut g, 3, r3.clone()));
    let u = inp(&mut g, 4, r14.clone());
    let vw = |g: &mut Graph, v, x, ty| push_node(g, Op::View(v), vec![x], ty);
    let exp = |g: &mut Graph, x, axis, to, ty| vw(g, Expand { axis, to }, x, ty);
    let bc = |g: &mut Graph| {
        let s1 = vw(g, Reshape(r131.shape.clone()), s, r131.clone());
        let e0 = exp(g, s1, 0, Rows.into(), r31.clone());
        exp(g, e0, 2, 4u64.into(), r3d.clone())
    };
    let (e2a, e2b, u3) = (bc(&mut g), bc(&mut g), expand(&mut g, u, 3u64, r3d.clone()));
    let me = stage(&mut g, Stage::Mul, &[a, e2b], r3d.clone());
    let mr = stage(&mut g, Stage::Mul, &[a, b], r3d.clone());
    let x2 = stage(&mut g, Stage::Add, &[xo, xo], own.clone());
    let outs = [(xo, e2a), (xo, u3), (me, xo), (x2, mr)]
        .map(|(l, r)| stage(&mut g, Stage::Add, &[l, r], own.clone()));
    let ins = [&own, &r3d, &r3d, &r3, &r14].map(|t| (Role::Tokens, t));
    push_entry(&mut g, EntryKind::Forward, &ins, &outs);
    let (dev, pt) = (Device::default(), Parts::even(2));
    for rank in 0..2 {
        let tr = Tree::upto(&g, 0, Wants::ALL, &[], &[], &dev.pins, dev.kept, &pt, rank).unwrap();
        let ex = |axis, to: u64| {
            let to = to.into();
            Term::Op(Op::View(Expand { axis, to }))
        };
        let (start, len) = ((u64::from(rank) * 4).into(), 4u64.into());
        let want = Term::Op(Op::View(Slice {
            axis: 0,
            start,
            len,
        }));
        let sl = |t: T| tr.node(t).term == want;
        let chk_bc = |e2: T| {
            let e0 = tr.node(e2).args[0];
            let sh = tr.node(e0).args[0];
            assert!(tr.node(e2).term == ex(2, 4) && tr.node(e0).term == ex(0, 4));
            assert!(!tr.root(e0) && !tr.root(sh) && tr.readers_of(sh) == [e0]);
        };
        let [t0, t1, t2, t3] = [0, 1, 2, 3].map(|i| tr.outputs[i].0);
        chk_bc(tr.node(t0).args[1]);
        let n1 = tr.node(tr.node(t1).args[1]);
        assert!(n1.term == ex(1, 3) && sl(n1.args[0]));
        let n2 = tr.node(tr.node(t2).args[0]);
        assert!(n2.term == Term::Stage(Stage::Mul) && sl(n2.args[0]));
        chk_bc(n2.args[1]);
        let r3n = tr.node(t3).args[1];
        assert!(sl(r3n) && tr.node(tr.node(r3n).args[0]).term == Term::Stage(Stage::Mul));
        assert_eq!(tr.covered(t3, &[]), [mr, x2, outs[3]]);
    }
}
