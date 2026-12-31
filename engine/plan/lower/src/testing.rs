//! Graph and mock rule helpers for lowering tests.

use crate as tessera_lower;
use crate::rule::ProposeFn;
use crate::{ByBackend, Draft, Kernel, Needs, Plan, Rule, Source, Step, T, Term, Tree};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, PathSeg, Port, Role, Row, Select,
    Shape, Stage, TensorType, View, Weight,
};
use tessera_testkit::graphs::push_node;

/// An f32 tensor of `shape`.
pub fn f32t(shape: Vec<DimExpr>) -> TensorType {
    TensorType::new(shape, DType::F32)
}
/// Pushes an entry reading `ins` and returning `outs` as logits.
pub fn push_entry(g: &mut Graph, kind: EntryKind, ins: &[(Role, &TensorType)], outs: &[NodeId]) {
    let port = |&(role, ty): &(Role, &TensorType)| Port {
        role,
        ty: ty.clone(),
    };
    let output = |&node: &NodeId| Output {
        role: Role::Logits,
        node,
    };
    let inputs = ins.iter().map(port).collect();
    let outputs = outs.iter().map(output).collect();
    g.entries.push(Entry {
        kind,
        inputs,
        outputs,
    });
}
/// Pushes weight `name` of type `ty` and its node.
pub fn add_w(g: &mut Graph, name: &str, ty: TensorType) -> NodeId {
    let idx = g.weights.len() as u32;
    g.weights.push(Weight {
        path: vec![PathSeg::Field(name.into())],
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(idx), vec![], ty)
}
/// Pushes entry-0 input `port` of type `ty`.
pub fn inp(g: &mut Graph, port: u32, ty: TensorType) -> NodeId {
    push_node(g, Op::Input { entry: 0, port }, vec![], ty)
}
/// Pushes a one-stage row node.
pub fn stage(g: &mut Graph, st: Stage, args: &[NodeId], ty: TensorType) -> NodeId {
    push_node(g, Op::Row(Row(vec![st])), args.to_vec(), ty)
}
/// Pushes `x` expanded on axis 1 to `to`.
pub fn expand(g: &mut Graph, x: NodeId, to: impl Into<DimExpr>, ty: TensorType) -> NodeId {
    let op = Op::View(View::Expand {
        axis: 1,
        to: to.into(),
    });
    push_node(g, op, vec![x], ty)
}
/// Pushes `x` reshaped to `[rows, 1, k]`.
pub fn reshape_one(g: &mut Graph, x: NodeId, k: u64) -> NodeId {
    let sh = vec![Rows.into(), 1u64.into(), k.into()];
    let op = Op::View(View::Reshape(Shape(sh.clone())));
    push_node(g, op, vec![x], f32t(sh))
}
/// A test rule, made at run time outside this crate.
pub fn made(name: &'static str, f: ProposeFn) -> &'static Rule {
    Rule::made(name, "test_rules", f)
}
/// A text kernel named `.0` with guess `.1`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0, source = Source::Fixed { text: ByBackend::default(), entry: self.0 },
    launches = Vec::new(), needs = Needs::text(), guess = self.1,
)]
pub struct MockOp(pub &'static str, pub f64);
/// One `MockOp` draft at `at` reading `args`.
pub fn mock(tree: &Tree, at: T, op: MockOp, args: Vec<T>) -> Option<Vec<Draft>> {
    Some(vec![Draft::new(op, args, tree.elements(at))])
}
/// A free `mock_strided` copy at each `Expand` view.
pub fn mock_view(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let expand = matches!(node.term, Term::Op(Op::View(View::Expand { .. })));
    let op = MockOp("mock_strided", 0.0);
    mock(tree, at, op, node.args.clone()).filter(|_| expand)
}
/// One mock kernel per matmul, gather, add and reshape.
pub fn mock_fallback(tree: &Tree, at: T) -> Option<Vec<Draft>> {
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
/// The steps of `plan` whose kernel is `name`.
pub fn by_name<'a>(plan: &'a Plan, name: &'a str) -> impl Iterator<Item = &'a Step> {
    plan.steps.iter().filter(move |s| s.kernel.name() == name)
}
