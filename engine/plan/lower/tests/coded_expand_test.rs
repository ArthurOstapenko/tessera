//! Verifies `Coded` peels shared `Expand(Reshape(x))` views without strided copies.

use common::{MockOp, add_w, f32t, made as r, mock, push_entry};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, EntryKind, Graph, NodeId, Op, Parts, Placement, Port, Role, Row,
    Select, Shape, Stage, TensorType, View,
};
use tessera_lower::form::{Pins, named};
use tessera_lower::sites::Coded;
use tessera_lower::{
    ByBackend, Device, Draft, Kernel, Needs, Plan, Source, Step, T, Term, Tree, Wants, lower,
};
use tessera_testkit::graphs::push_node;

mod common;

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "mock_coded", sizes = [self.0.rows, self.0.n, self.0.k, self.0.repeat],
    source = Source::Fixed { text: ByBackend::default(), entry: "mock_coded" },
    launches = Vec::new(), needs = Needs::text(), guess = 1e-9,
    accepts = self.0.accepts(input, form), emits = self.0.emits(form),
    load = Some(self.0.load(128, 128)),
)]
struct MockCoded(Coded);
fn inp(g: &mut Graph, port: u32, ty: TensorType) -> NodeId {
    push_node(g, Op::Input { entry: 0, port }, vec![], ty)
}
fn stage(g: &mut Graph, st: Stage, args: &[NodeId], ty: TensorType) -> NodeId {
    push_node(g, Op::Row(Row(vec![st])), args.to_vec(), ty)
}
fn expand(g: &mut Graph, x: NodeId, to: impl Into<DimExpr>, ty: TensorType) -> NodeId {
    let op = Op::View(View::Expand {
        axis: 1,
        to: to.into(),
    });
    push_node(g, op, vec![x], ty)
}
fn reshape_one(g: &mut Graph, x: NodeId, k: u64) -> NodeId {
    let sh = vec![Rows.into(), 1u64.into(), k.into()];
    let op = Op::View(View::Reshape(Shape(sh.clone())));
    push_node(g, op, vec![x], f32t(sh))
}
fn gather(g: &mut Graph, w: NodeId, ids: NodeId, ty: TensorType) -> NodeId {
    push_node(g, Op::Select(Select::Gather), vec![w, ids], ty)
}
fn mm(g: &mut Graph, a: NodeId, b: NodeId, ty: TensorType) -> NodeId {
    push_node(g, Op::Matmul, vec![a, b], ty)
}
fn propose_mock_view(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let expand = matches!(node.term, Term::Op(Op::View(View::Expand { .. })));
    let op = MockOp("mock_strided", 0.0);
    mock(tree, at, op, node.args.clone()).filter(|_| expand)
}
fn propose_mock_coded(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find(tree, at, 128)?;
    Some(vec![Draft::new(MockCoded(site), reads, site.rows * site.n)])
}
fn propose_mock_capped(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find_capped(tree, at, 128)?;
    Some(vec![Draft::new(MockCoded(site), reads, site.rows * site.n)])
}
fn propose_mock_fallback(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let name = match &node.term {
        Term::Op(Op::Matmul) => "mock_matmul",
        Term::Op(Op::Select(Select::Gather)) => "mock_gather",
        Term::Stage(Stage::Add) => "mock_add",
        Term::Op(Op::View(View::Reshape(_))) => "mock_reshape",
        _ => return None,
    };
    mock(tree, at, MockOp(name, 1.0), node.args.clone())
}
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
/// `Coded` must reject one id per row (`narrow_ids`).
fn build_graph(extra_reader: bool, output_expand: bool, narrow_ids: bool) -> Graph {
    let (experts, top_k, k, n) = (8u64, 4u64, 128u64, 128u64);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let picks = if narrow_ids { 1 } else { top_k };
    let ids_dims = [Rows.into(), top_k.into()][..2 - usize::from(narrow_ids)].to_vec();
    let w_ty = f32t(vec![experts.into(), n.into(), k.into()]);
    let x_ty = f32t(vec![Rows.into(), k.into()]);
    let ids_ty = TensorType::new(ids_dims, DType::U32);
    let (x, ids) = (inp(&mut g, 0, x_ty.clone()), inp(&mut g, 1, ids_ty.clone()));
    let (w0, w1) = (add_w(&mut g, "w0", w_ty.clone()), add_w(&mut g, "w1", w_ty));
    let rsh = reshape_one(&mut g, x, k);
    let e_ty = f32t(vec![Rows.into(), top_k.into(), k.into()]);
    let exp = expand(&mut g, rsh, top_k, e_ty.clone());
    let p_ty = f32t(vec![Rows.into(), picks.into(), n.into(), k.into()]);
    let pick0 = gather(&mut g, w0, ids, p_ty.clone());
    let pick1 = gather(&mut g, w1, ids, p_ty);
    let o_ty = f32t(vec![Rows.into(), top_k.into(), n.into()]);
    let mut outs = vec![
        mm(&mut g, exp, pick0, o_ty.clone()),
        mm(&mut g, exp, pick1, o_ty),
    ];
    if extra_reader {
        outs.push(stage(&mut g, Stage::Scale(2.0), &[exp], e_ty));
    }
    if output_expand {
        outs.push(exp);
    }
    let ins = [(Role::Tokens, &x_ty), (Role::Positions, &ids_ty)];
    push_entry(&mut g, EntryKind::Forward, &ins, &outs);
    g
}
fn mock_device(capped: bool) -> Device {
    let f = named("trellis_k4_pmcgx").unwrap();
    let rule = if capped {
        propose_mock_capped
    } else {
        propose_mock_coded
    };
    Device::default()
        .adding(r("mock_coded", rule))
        .adding(r("mock_view", propose_mock_view))
        .pinned(Pins::default().pin("w0", f).pin("w1", f))
}
fn by_name<'a>(plan: &'a Plan, name: &'a str) -> impl Iterator<Item = &'a Step> {
    plan.steps.iter().filter(move |s| s.kernel.name() == name)
}

#[test]
fn peels_shared_expand() {
    let dev = mock_device(false);
    let cases = [
        (false, false, 0, 4),
        (true, false, 1, 4),
        (false, true, 1, 1),
    ];
    for (extra, out_exp, views, repeat) in cases {
        let plan = lower(&build_graph(extra, out_exp, false), 0, &[(Rows, 8)], &dev).unwrap();
        assert_eq!(by_name(&plan, "mock_strided").count(), views);
        let sizes: Vec<_> = by_name(&plan, "mock_coded")
            .map(|s| s.kernel.sizes())
            .collect();
        assert_eq!(sizes, vec![vec![32, 128, 128, repeat]; 2]);
    }
}

#[test]
fn rejects_smaller_ids_rows() {
    let dev = mock_device(false).adding(r("mock_fallback", propose_mock_fallback));
    let plan = lower(&build_graph(false, false, true), 0, &[(Rows, 8)], &dev).unwrap();
    assert_eq!(by_name(&plan, "mock_coded").count(), 0);
}

#[test]
fn keeps_view_roots() {
    let dev = Device::default()
        .adding(r("mock_view", propose_mock_view))
        .adding(r("mock_fallback", propose_mock_fallback))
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

fn coded_leg(g: &mut Graph, tag: &str, w: NodeId) -> NodeId {
    let (x, ids, h) = (NodeId(5), NodeId(1), Stage::Hadamard { block: 128 });
    let [kt, ot, pt] = [5, 8, 6].map(|i| g.nodes[i].ty.clone());
    let w1d = f32t(vec![8u64.into(), 128u64.into()]);
    let su = add_w(g, &format!("su{tag}"), w1d.clone());
    let sv = add_w(g, &format!("sv{tag}"), w1d);
    let sp = gather(g, su, ids, kt.clone());
    let wp = gather(g, w, ids, pt);
    let vp = gather(g, sv, ids, ot.clone());
    let xs = stage(g, Stage::Mul, &[x, sp], kt.clone());
    let xr = stage(g, h.clone(), &[xs], kt);
    let m = mm(g, xr, wp, ot.clone());
    let yr = stage(g, h, &[m], ot.clone());
    stage(g, Stage::Mul, &[yr, vp], ot)
}
fn chain(g: &mut Graph, mut x: NodeId, stages: &[Stage], ty: &TensorType) -> NodeId {
    for s in stages {
        x = stage(g, s.clone(), &[x], ty.clone());
    }
    x
}

#[test]
fn clamp_swiglu_posts() {
    use Stage::{Act as SAct, Max, Min, Mul, Scale};
    let dev = mock_device(true);
    for post_want in [6u32, 7, 8, 9] {
        let mut g = build_graph(false, false, false);
        let ot = g.nodes[8].ty.clone();
        let c = coded_leg(&mut g, "_g", NodeId(2));
        let out = match post_want {
            8 => {
                let s = [
                    Scale(1.0 / 16.0),
                    SAct(Act::Tanh),
                    Scale(16.0),
                    SAct(Act::Relu),
                ];
                let r = chain(&mut g, c, &s, &ot);
                stage(&mut g, Mul, &[r, r], ot)
            }
            9 => {
                let u = coded_leg(&mut g, "_u", NodeId(3));
                let gm = chain(&mut g, c, &[SAct(Act::Silu), Min(10.0)], &ot);
                let um = chain(&mut g, u, &[Min(10.0), Max(-10.0)], &ot);
                stage(&mut g, Mul, &[gm, um], ot)
            }
            6 => chain(&mut g, c, &[Min(7.0), Max(-7.0)], &ot),
            _ => {
                let (role, ty) = (Role::Logits, ot.clone());
                g.entries[0].inputs.push(Port { role, ty });
                let ext = inp(&mut g, 2, ot.clone());
                let hs = chain(&mut g, c, &[Min(7.0), SAct(Act::Silu)], &ot);
                stage(&mut g, Mul, &[hs, ext], ot)
            }
        };
        g.entries[0].outputs.truncate(1);
        g.entries[0].outputs[0].node = out;
        if post_want == 9 {
            let (pt, rs) = (Parts::even(1), [(Rows, 8)]);
            let tr = Tree::upto(&g, 0, Wants::ALL, &rs, &[], &dev.pins, dev.kept, &pt, 0).unwrap();
            let (gate, reads) = Coded::find_capped(&tr, tr.outputs[0].0, 128).expect("post==9");
            assert_eq!((gate.post, gate.cap, gate.has_extra()), (9, 10.0, true));
            let (up, _) = Coded::find_capped(&tr, reads[5], 128).expect("post==6");
            assert_eq!((up.post, up.cap), (6, 10.0));
        } else {
            assert_eq!(lower(&g, 0, &[(Rows, 8)], &dev).unwrap().steps.len(), 1);
        }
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
        let dev = Device::default().adding(r("mock_view", propose_mock_view));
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
