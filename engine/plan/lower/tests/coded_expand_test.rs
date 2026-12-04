//! Verifies `Coded` peels shared `Expand(Reshape(x))` views without strided copies.

use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Placement, Port, Role, Row,
    Select, Shape, Stage, TensorType, View, Weight,
};
use tessera_lower::form::{Load as Stored, Pins, named};
use tessera_lower::rule::ProposeFn;
use tessera_lower::sites::Coded;
use tessera_lower::{
    ByBackend, Device, Draft, Kernel, Launch, Load, Needs, Rule, Source, Step, T, Term, Tree, lower,
};

#[derive(Clone, Copy, Debug)]
struct MockCoded(Coded);

impl Kernel for MockCoded {
    fn name(&self) -> &'static str {
        "mock_coded"
    }
    fn sizes(&self) -> Vec<usize> {
        vec![self.0.rows, self.0.n, self.0.k, self.0.repeat]
    }
    fn source(&self) -> Source {
        Source::Fixed {
            text: ByBackend::default(),
            entry: "mock_coded",
        }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
    fn needs(&self) -> Needs {
        Needs::text()
    }
    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        self.0.accepts(input, form)
    }
    fn emits(&self, form: &dyn Stored) -> bool {
        self.0.emits(form)
    }
    fn load(&self, _: usize) -> Option<Load> {
        Some(self.0.load(128, 128))
    }
    fn guess(&self) -> f64 {
        1e-9
    }
}

#[derive(Clone, Copy, Debug)]
struct MockOp(&'static str, f64);

impl Kernel for MockOp {
    fn name(&self) -> &'static str {
        self.0
    }
    fn source(&self) -> Source {
        Source::Fixed {
            text: ByBackend::default(),
            entry: self.0,
        }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
    fn needs(&self) -> Needs {
        Needs::text()
    }
    fn guess(&self) -> f64 {
        self.1
    }
}

fn r(name: &'static str, f: ProposeFn) -> &'static Rule {
    Rule::made(name, "coded_expand_test", f)
}
fn ty_of(dtype: DType, shape: Vec<tessera_graph::DimExpr>) -> TensorType {
    TensorType {
        dtype,
        shape: Shape(shape),
        placement: Placement::Replicated,
    }
}
fn f32t(shape: Vec<tessera_graph::DimExpr>) -> TensorType {
    ty_of(DType::F32, shape)
}

fn push_node(g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics: None,
    });
    id
}

fn push_entry(g: &mut Graph, inputs: &[(Role, TensorType)], outs: &[NodeId]) {
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: inputs
            .iter()
            .cloned()
            .map(|(role, ty)| Port { role, ty })
            .collect(),
        outputs: outs
            .iter()
            .map(|&node| Output {
                role: Role::Logits,
                node,
            })
            .collect(),
    });
}

fn add_w(g: &mut Graph, name: &str, ty: TensorType) -> NodeId {
    let idx = g.weights.len() as u32;
    g.weights.push(Weight {
        path: vec![tessera_graph::PathSeg::Field(name.into())],
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(idx), vec![], ty)
}

fn expand_pair(g: &mut Graph, x: NodeId, k: u64, top_k: u64) -> NodeId {
    let rsh = push_node(
        g,
        Op::View(View::Reshape(Shape(vec![
            Rows.into(),
            1u64.into(),
            k.into(),
        ]))),
        vec![x],
        f32t(vec![Rows.into(), 1u64.into(), k.into()]),
    );
    push_node(
        g,
        Op::View(View::Expand {
            axis: 1,
            to: top_k.into(),
        }),
        vec![rsh],
        f32t(vec![Rows.into(), top_k.into(), k.into()]),
    )
}

fn gather(g: &mut Graph, w: NodeId, ids: NodeId, ty: TensorType) -> NodeId {
    push_node(g, Op::Select(Select::Gather), vec![w, ids], ty)
}
fn mm(g: &mut Graph, a: NodeId, b: NodeId, ty: TensorType) -> NodeId {
    push_node(g, Op::Matmul, vec![a, b], ty)
}

fn propose_mock_view(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    matches!(node.term, Term::Op(Op::View(View::Expand { .. }))).then(|| {
        vec![Draft::new(
            MockOp("mock_strided", 0.0),
            node.args.clone(),
            tree.elements(at),
        )]
    })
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
    Some(vec![Draft::new(
        MockOp(name, 1.0),
        node.args.clone(),
        tree.elements(at),
    )])
}

fn propose_mock_fuse_root(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !matches!(tree.node(at).term, Term::Stage(Stage::Add)) {
        return None;
    }
    let mut cur = at;
    while !tree.leaf(cur) {
        cur = tree.node(cur).args[0];
    }
    Some(vec![Draft::new(
        MockOp("mock_fuse", 1e-12),
        vec![cur],
        tree.elements(at),
    )])
}

fn build_graph(extra_reader: bool, output_expand: bool) -> Graph {
    let (experts, top_k, k, n) = (8u64, 4u64, 128u64, 128u64);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let (w_ty, x_ty, ids_ty) = (
        f32t(vec![experts.into(), n.into(), k.into()]),
        f32t(vec![Rows.into(), k.into()]),
        ty_of(DType::U32, vec![Rows.into(), top_k.into()]),
    );
    let x = push_node(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        x_ty.clone(),
    );
    let ids = push_node(
        &mut g,
        Op::Input { entry: 0, port: 1 },
        vec![],
        ids_ty.clone(),
    );
    let (w0, w1) = (add_w(&mut g, "w0", w_ty.clone()), add_w(&mut g, "w1", w_ty));
    let exp = expand_pair(&mut g, x, k, top_k);
    let p_ty = f32t(vec![Rows.into(), top_k.into(), n.into(), k.into()]);
    let (pick0, pick1) = (
        gather(&mut g, w0, ids, p_ty.clone()),
        gather(&mut g, w1, ids, p_ty),
    );
    let o_ty = f32t(vec![Rows.into(), top_k.into(), n.into()]);
    let mut outs = vec![
        mm(&mut g, exp, pick0, o_ty.clone()),
        mm(&mut g, exp, pick1, o_ty),
    ];
    if extra_reader {
        outs.push(push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Scale(2.0)])),
            vec![exp],
            f32t(vec![Rows.into(), top_k.into(), k.into()]),
        ));
    }
    if output_expand {
        outs.push(exp);
    }
    push_entry(
        &mut g,
        &[(Role::Tokens, x_ty), (Role::Positions, ids_ty)],
        &outs,
    );
    g
}

fn mock_device() -> Device {
    let f = named("trellis_k4_pmcgx").expect("trellis_k4_pmcgx form");
    Device::default()
        .adding(r("mock_coded", propose_mock_coded))
        .adding(r("mock_view", propose_mock_view))
        .pinned(Pins::default().pin("w0", f).pin("w1", f))
}

fn check_plan(extra_reader: bool, output_expand: bool, want_views: usize, want_repeat: usize) {
    let plan = lower(
        &build_graph(extra_reader, output_expand),
        0,
        &[(Rows, 8)],
        &mock_device(),
    )
    .unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert_eq!(
        names.iter().filter(|&&n| n == "mock_strided").count(),
        want_views,
        "steps={names:?}"
    );
    let sizes: Vec<Vec<usize>> = plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "mock_coded")
        .map(|s| s.kernel.sizes())
        .collect();
    assert_eq!(
        sizes,
        vec![vec![32, 128, 128, want_repeat]; 2],
        "steps={names:?}"
    );
}

#[test]
fn peels_shared_expand() {
    check_plan(false, false, 0, 4);
}
#[test]
fn keeps_outside_expand() {
    check_plan(true, false, 1, 4);
}
#[test]
fn keeps_output_expand() {
    check_plan(false, true, 1, 1);
}

#[test]
fn rejects_smaller_ids_rows() {
    let (experts, top_k, k, n) = (8u64, 4u64, 128u64, 128u64);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let (w_ty, x_ty, ids_ty) = (
        f32t(vec![experts.into(), n.into(), k.into()]),
        f32t(vec![Rows.into(), k.into()]),
        ty_of(DType::U32, vec![Rows.into()]),
    );
    let x = push_node(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        x_ty.clone(),
    );
    let ids = push_node(
        &mut g,
        Op::Input { entry: 0, port: 1 },
        vec![],
        ids_ty.clone(),
    );
    let exp = expand_pair(&mut g, x, k, top_k);
    let w0 = add_w(&mut g, "w0", w_ty);
    let pick = gather(
        &mut g,
        w0,
        ids,
        f32t(vec![Rows.into(), 1u64.into(), n.into(), k.into()]),
    );
    let m_out = mm(
        &mut g,
        exp,
        pick,
        f32t(vec![Rows.into(), top_k.into(), n.into()]),
    );
    push_entry(
        &mut g,
        &[(Role::Tokens, x_ty), (Role::Positions, ids_ty)],
        &[m_out],
    );
    let dev = mock_device().adding(r("mock_fallback", propose_mock_fallback));
    let plan = lower(&g, 0, &[(Rows, 8)], &dev).unwrap();
    assert!(!plan.steps.iter().any(|s| s.kernel.name() == "mock_coded"));
}

fn check_kept_view_ancestor(non_view_root: bool, want_fused: usize) {
    let (top_k, k) = (4u64, 128u64);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let x_ty = f32t(vec![Rows.into(), k.into()]);
    let x = push_node(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        x_ty.clone(),
    );
    let base = if non_view_root {
        push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Scale(2.0)])),
            vec![x],
            x_ty.clone(),
        )
    } else {
        x
    };
    let rsh = push_node(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            Rows.into(),
            1u64.into(),
            k.into(),
        ]))),
        vec![base],
        f32t(vec![Rows.into(), 1u64.into(), k.into()]),
    );
    let exp_ty = f32t(vec![Rows.into(), top_k.into(), k.into()]);
    let exp_shared = push_node(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: top_k.into(),
        }),
        vec![rsh],
        exp_ty.clone(),
    );
    let exp_inner = push_node(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: top_k.into(),
        }),
        vec![rsh],
        exp_ty.clone(),
    );
    let sum = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Add])),
        vec![exp_shared, exp_inner],
        exp_ty.clone(),
    );
    let out = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Scale(3.0)])),
        vec![exp_shared],
        exp_ty,
    );
    push_entry(&mut g, &[(Role::Tokens, x_ty)], &[sum, out]);
    let dev = Device::default()
        .adding(r("mock_view", propose_mock_view))
        .adding(r("mock_fallback", propose_mock_fallback))
        .adding(r("mock_fuse", propose_mock_fuse_root));
    let plan = lower(&g, 0, &[(Rows, 8)], &dev).unwrap();
    assert_eq!(
        plan.steps
            .iter()
            .filter(|s| s.kernel.name() == "mock_fuse")
            .count(),
        want_fused
    );
}

#[test]
fn keeps_kept_view_roots() {
    check_kept_view_ancestor(false, 1);
    check_kept_view_ancestor(true, 0);
}

#[test]
fn clamp_swiglu_posts() {
    for post_want in [6u32, 7] {
        let mut g = build_graph(false, false);
        let (x_exp, ids, w0) = (NodeId(5), NodeId(1), NodeId(2));
        let (k_ty, o_ty, p_ty) = (
            g.nodes[5].ty.clone(),
            g.nodes[8].ty.clone(),
            g.nodes[6].ty.clone(),
        );
        let w1d = f32t(vec![8u64.into(), 128u64.into()]);
        let rot = |g: &mut Graph, n, ty: TensorType| {
            push_node(
                g,
                Op::Row(Row(vec![Stage::Hadamard { block: 128 }])),
                vec![n],
                ty,
            )
        };
        let row = |g: &mut Graph, st, a: &[NodeId], ty: TensorType| {
            push_node(g, Op::Row(Row(vec![st])), a.to_vec(), ty)
        };
        let (su, sv) = (add_w(&mut g, "su", w1d.clone()), add_w(&mut g, "sv", w1d));
        let su_p = gather(&mut g, su, ids, k_ty.clone());
        let xs = row(&mut g, Stage::Mul, &[x_exp, su_p], k_ty.clone());
        let xr = rot(&mut g, xs, k_ty);
        let wp = gather(&mut g, w0, ids, p_ty);
        let m_out = mm(&mut g, xr, wp, o_ty.clone());
        let (yr, sv_p) = (
            rot(&mut g, m_out, o_ty.clone()),
            gather(&mut g, sv, ids, o_ty.clone()),
        );
        let c = row(&mut g, Stage::Mul, &[yr, sv_p], o_ty.clone());
        let mut hi = row(&mut g, Stage::Min(7.0), &[c], o_ty.clone());
        let out = if post_want == 6 {
            row(&mut g, Stage::Max(-7.0), &[hi], o_ty)
        } else {
            g.entries[0].inputs.push(Port {
                role: Role::Logits,
                ty: o_ty.clone(),
            });
            let ext = push_node(
                &mut g,
                Op::Input { entry: 0, port: 2 },
                vec![],
                o_ty.clone(),
            );
            hi = row(&mut g, Stage::Act(Act::Silu), &[hi], o_ty.clone());
            row(&mut g, Stage::Mul, &[hi, ext], o_ty)
        };
        g.entries[0].outputs = vec![Output {
            role: Role::Logits,
            node: out,
        }];
        let f = named("trellis_k4_pmcgx").unwrap();
        let dev = Device::default()
            .pinned(Pins::default().pin("w0", f))
            .adding(r("mock_coded", propose_mock_capped))
            .adding(r("mock_view", propose_mock_view));
        assert_eq!(lower(&g, 0, &[(Rows, 8)], &dev).unwrap().steps.len(), 1);
    }
}
