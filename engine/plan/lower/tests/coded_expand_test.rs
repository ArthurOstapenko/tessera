//! Verifies `Coded` peels shared `Expand(Reshape(x))` views without strided copies.

use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Placement, Port, Role, Row,
    Select, Shape, Stage, TensorType, View, Weight,
};
use tessera_lower::form::{Load as Stored, Pins, named};
use tessera_lower::rule::ProposeFn;
use tessera_lower::sites::Coded;
use tessera_lower::{
    ByBackend, Device, Draft, Kernel, Launch, Load, Needs, Rule, Source, Step, T, Term, Tree, lower,
};

#[derive(Clone, Copy, Debug)]
struct MockCoded {
    site: Coded,
}

impl Kernel for MockCoded {
    fn name(&self) -> &'static str {
        "mock_coded"
    }

    fn sizes(&self) -> Vec<usize> {
        vec![self.site.rows, self.site.n, self.site.k, self.site.repeat]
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
        self.site.accepts(input, form)
    }

    fn emits(&self, form: &dyn Stored) -> bool {
        self.site.emits(form)
    }

    fn load(&self, _: usize) -> Option<Load> {
        Some(self.site.load(128, 128))
    }

    fn guess(&self) -> f64 {
        1e-9
    }
}

#[derive(Clone, Copy, Debug)]
struct MockView;

impl Kernel for MockView {
    fn name(&self) -> &'static str {
        "mock_strided"
    }

    fn source(&self) -> Source {
        Source::Fixed {
            text: ByBackend::default(),
            entry: "mock_strided",
        }
    }

    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }

    fn needs(&self) -> Needs {
        Needs::text()
    }
}

fn propose_mock_view(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    matches!(node.term, Term::Op(Op::View(View::Expand { .. })))
        .then(|| vec![Draft::new(MockView, node.args.clone(), tree.elements(at))])
}

fn propose_mock_coded(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find(tree, at, 128)?;
    Some(vec![Draft::new(
        MockCoded { site },
        reads,
        site.rows * site.n,
    )])
}

fn tensor_ty(dtype: DType, shape: Vec<tessera_graph::DimExpr>) -> TensorType {
    TensorType {
        dtype,
        shape: Shape(shape),
        placement: Placement::Replicated,
    }
}

fn build_graph(extra_reader: bool, output_expand: bool) -> Graph {
    let (experts, top_k, k, n) = (8u64, 4u64, 128u64, 128u64);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let f32_ty = |s| tensor_ty(DType::F32, s);
    let u32_ty = |s| tensor_ty(DType::U32, s);
    let w_ty = f32_ty(vec![experts.into(), n.into(), k.into()]);
    g.weights.push(Weight {
        path: vec![tessera_graph::PathSeg::Field("w0".into())],
        ty: w_ty.clone(),
    });
    g.weights.push(Weight {
        path: vec![tessera_graph::PathSeg::Field("w1".into())],
        ty: w_ty.clone(),
    });

    let x_ty = f32_ty(vec![Rows.into(), k.into()]);
    let ids_ty = u32_ty(vec![Rows.into(), top_k.into()]);
    let x = NodeId(0);
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 0 },
        args: vec![],
        ty: x_ty.clone(),
        numerics: None,
    });
    let ids = NodeId(1);
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 1 },
        args: vec![],
        ty: ids_ty.clone(),
        numerics: None,
    });
    let w0 = NodeId(2);
    g.nodes.push(Node {
        op: Op::Weight(0),
        args: vec![],
        ty: w_ty.clone(),
        numerics: None,
    });
    let w1 = NodeId(3);
    g.nodes.push(Node {
        op: Op::Weight(1),
        args: vec![],
        ty: w_ty,
        numerics: None,
    });
    let reshaped = NodeId(4);
    g.nodes.push(Node {
        op: Op::View(View::Reshape(Shape(vec![
            Rows.into(),
            1u64.into(),
            k.into(),
        ]))),
        args: vec![x],
        ty: f32_ty(vec![Rows.into(), 1u64.into(), k.into()]),
        numerics: None,
    });
    let expanded = NodeId(5);
    g.nodes.push(Node {
        op: Op::View(View::Expand {
            axis: 1,
            to: top_k.into(),
        }),
        args: vec![reshaped],
        ty: f32_ty(vec![Rows.into(), top_k.into(), k.into()]),
        numerics: None,
    });
    let pick_ty = f32_ty(vec![Rows.into(), top_k.into(), n.into(), k.into()]);
    let pick0 = NodeId(6);
    g.nodes.push(Node {
        op: Op::Select(Select::Gather),
        args: vec![w0, ids],
        ty: pick_ty.clone(),
        numerics: None,
    });
    let pick1 = NodeId(7);
    g.nodes.push(Node {
        op: Op::Select(Select::Gather),
        args: vec![w1, ids],
        ty: pick_ty,
        numerics: None,
    });
    let out_ty = f32_ty(vec![Rows.into(), top_k.into(), n.into()]);
    let mm0 = NodeId(8);
    g.nodes.push(Node {
        op: Op::Matmul,
        args: vec![expanded, pick0],
        ty: out_ty.clone(),
        numerics: None,
    });
    let mm1 = NodeId(9);
    g.nodes.push(Node {
        op: Op::Matmul,
        args: vec![expanded, pick1],
        ty: out_ty.clone(),
        numerics: None,
    });
    let mut outputs = vec![
        Output {
            role: Role::Logits,
            node: mm0,
        },
        Output {
            role: Role::Logits,
            node: mm1,
        },
    ];
    if extra_reader {
        let scaled = NodeId(10);
        g.nodes.push(Node {
            op: Op::Row(Row(vec![Stage::Scale(2.0)])),
            args: vec![expanded],
            ty: f32_ty(vec![Rows.into(), top_k.into(), k.into()]),
            numerics: None,
        });
        outputs.push(Output {
            role: Role::Logits,
            node: scaled,
        });
    }
    if output_expand {
        outputs.push(Output {
            role: Role::Logits,
            node: expanded,
        });
    }
    let inputs = [(Role::Tokens, x_ty), (Role::Positions, ids_ty)]
        .into_iter()
        .map(|(role, ty)| Port { role, ty })
        .collect();
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    g
}

fn mock_device() -> Device {
    let f = named("trellis_k4_pmcgx").expect("trellis_k4_pmcgx form");
    let pins = Pins::default().pin("w0", f).pin("w1", f);
    let coded = Rule::made(
        "mock_coded",
        "coded_expand_test",
        propose_mock_coded as ProposeFn,
    );
    let view = Rule::made(
        "mock_view",
        "coded_expand_test",
        propose_mock_view as ProposeFn,
    );
    Device::default().adding(coded).adding(view).pinned(pins)
}

fn check_plan(extra_reader: bool, output_expand: bool, want_views: usize, want_repeat: usize) {
    let g = build_graph(extra_reader, output_expand);
    let plan = lower(&g, 0, &[(Rows, 8)], &mock_device()).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let views = names.iter().filter(|&&n| n == "mock_strided").count();
    assert_eq!(views, want_views, "unexpected view steps in {names:?}");
    let sizes: Vec<Vec<usize>> = plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "mock_coded")
        .map(|s| s.kernel.sizes())
        .collect();
    assert_eq!(
        sizes,
        vec![
            vec![32, 128, 128, want_repeat],
            vec![32, 128, 128, want_repeat],
        ],
        "unexpected coded sizes in {names:?}"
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

#[test]
fn keeps_output_expand() {
    check_plan(false, true, 1, 1);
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

#[test]
fn rejects_smaller_ids_rows() {
    let (experts, top_k, k, n) = (8u64, 4u64, 128u64, 128u64);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let f32_ty = |s| tensor_ty(DType::F32, s);
    let u32_ty = |s| tensor_ty(DType::U32, s);
    let w_ty = f32_ty(vec![experts.into(), n.into(), k.into()]);
    g.weights.push(Weight {
        path: vec![tessera_graph::PathSeg::Field("w0".into())],
        ty: w_ty.clone(),
    });
    let x_ty = f32_ty(vec![Rows.into(), k.into()]);
    let ids_ty = u32_ty(vec![Rows.into()]);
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
    let w0 = push_node(&mut g, Op::Weight(0), vec![], w_ty);
    let reshaped = push_node(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            Rows.into(),
            1u64.into(),
            k.into(),
        ]))),
        vec![x],
        f32_ty(vec![Rows.into(), 1u64.into(), k.into()]),
    );
    let expanded = push_node(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: top_k.into(),
        }),
        vec![reshaped],
        f32_ty(vec![Rows.into(), top_k.into(), k.into()]),
    );
    let pick = push_node(
        &mut g,
        Op::Select(Select::Gather),
        vec![w0, ids],
        f32_ty(vec![Rows.into(), 1u64.into(), n.into(), k.into()]),
    );
    let mm = push_node(
        &mut g,
        Op::Matmul,
        vec![expanded, pick],
        f32_ty(vec![Rows.into(), top_k.into(), n.into()]),
    );
    push_entry(
        &mut g,
        &[(Role::Tokens, x_ty), (Role::Positions, ids_ty)],
        &[mm],
    );
    let dev = mock_device().adding(Rule::made(
        "mock_fallback",
        "coded_expand_test",
        propose_mock_fallback as ProposeFn,
    ));
    let plan = lower(&g, 0, &[(Rows, 8)], &dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        !names.contains(&"mock_coded"),
        "expected Coded to reject orig_x_rows > rows, got {names:?}"
    );
}

fn check_kept_view_ancestor(non_view_root: bool, want_fused: usize) {
    let (top_k, k) = (4u64, 128u64);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let f32_ty = |s| tensor_ty(DType::F32, s);
    let x_ty = f32_ty(vec![Rows.into(), k.into()]);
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
    let reshaped = push_node(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            Rows.into(),
            1u64.into(),
            k.into(),
        ]))),
        vec![base],
        f32_ty(vec![Rows.into(), 1u64.into(), k.into()]),
    );
    let exp_ty = f32_ty(vec![Rows.into(), top_k.into(), k.into()]);
    let exp_shared = push_node(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: top_k.into(),
        }),
        vec![reshaped],
        exp_ty.clone(),
    );
    let exp_inner = push_node(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: top_k.into(),
        }),
        vec![reshaped],
        exp_ty.clone(),
    );
    let sum = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Add])),
        vec![exp_shared, exp_inner],
        exp_ty.clone(),
    );
    let outside = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Scale(3.0)])),
        vec![exp_shared],
        exp_ty,
    );
    push_entry(&mut g, &[(Role::Tokens, x_ty)], &[sum, outside]);
    let dev = Device::default()
        .adding(Rule::made(
            "mock_view",
            "coded_expand_test",
            propose_mock_view as ProposeFn,
        ))
        .adding(Rule::made(
            "mock_fallback",
            "coded_expand_test",
            propose_mock_fallback as ProposeFn,
        ))
        .adding(Rule::made(
            "mock_fuse",
            "coded_expand_test",
            propose_mock_fuse_root as ProposeFn,
        ));
    let plan = lower(&g, 0, &[(Rows, 8)], &dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let fused = names.iter().filter(|&&n| n == "mock_fuse").count();
    assert_eq!(fused, want_fused, "unexpected fuse count in {names:?}");
}

#[test]
fn keeps_kept_view_roots() {
    // Shared Reshape root beneath kept Expand stays live.
    check_kept_view_ancestor(false, 1);
    // Non-view root beneath kept Expand rejects the cover.
    check_kept_view_ancestor(true, 0);
}
