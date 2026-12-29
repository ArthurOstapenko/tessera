//! Graph and rule helpers shared by the lowering tests.
#![allow(dead_code)]

use tessera_graph::{
    DType, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, PathSeg, Port, Role, TensorType,
    Weight,
};
use tessera_lower::rule::ProposeFn;
use tessera_lower::{ByBackend, Draft, Kernel, Needs, Rule, Source, T, Tree};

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
    tessera_testkit::graphs::push_node(g, Op::Weight(idx), vec![], ty)
}
/// A rule made at run time by a test.
pub fn made(name: &'static str, f: ProposeFn) -> &'static Rule {
    Rule::made(name, module_path!(), f)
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
