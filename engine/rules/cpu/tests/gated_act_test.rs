//! Parity tests for native SIMD `cpu_gated_act`.

#[allow(dead_code)]
mod common;

use tessera_cpu as _;

use common::{both, cpu, lowered};
use tessera_graph::{DimName::*, EntryKind::Forward, Role::Logits, *};
use tessera_interp::Tensor;
use tessera_lower::Device;

#[test]
fn gated_act_parity() {
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let v0: Vec<f32> = (0..1387).map(|i| i as f32 * 0.01 - 6.0).collect();
    let v1: Vec<f32> = (0..1387).map(|i| (i % 17) as f32 * 0.1 - 0.8).collect();
    let ins = [Tensor::f32(vec![19, 73], v0), Tensor::f32(vec![19, 73], v1)];
    let mut g = Graph::new(vec![Dim::bounded(Rows, 32), Dim::fixed(Hidden, 73)]);
    let (numerics, a, b, h, node) = (None, NodeId(0), NodeId(1), NodeId(2), NodeId(3));
    let mk = |op, args| Node {
        op,
        args,
        ty: ty.clone(),
        numerics,
    };
    g.nodes.extend([
        mk(Op::Input { entry: 0, port: 0 }, vec![]),
        mk(Op::Input { entry: 0, port: 1 }, vec![]),
        mk(Op::Row(Row(vec![Stage::Act(Act::GeluTanh)])), vec![a]),
        mk(Op::Row(Row(vec![Stage::Mul])), vec![h, b]),
    ]);
    let p = Port { role: Logits, ty };
    let out = Output { role: Logits, node };
    g.entries.push(Entry {
        kind: Forward,
        inputs: vec![p.clone(), p],
        outputs: vec![out],
    });
    for act in [Act::GeluTanh, Act::Silu] {
        g.nodes[2].op = Op::Row(Row(vec![Stage::Act(act)]));
        let want = tessera_interp::run(&g, &[], 0, &ins).unwrap();
        let plan = lowered(&g, &[(Rows, 19)], &Device::guess(&cpu()), "cpu_gated_act");
        both(plan, &[], &ins, &want, 1e-4, "cpu_gated_act");
    }
}
