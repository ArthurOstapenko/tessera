//! CPU SIMD Hadamard and scaled Hadamard parity tests.

#[allow(dead_code)]
mod common;

use tessera_cpu as _;

use common::{cpu, parity};
use tessera_graph::{
    DType, Dim, DimExpr, DimName::Rows, Entry, EntryKind, Graph, Op, Output, PathSeg, Role, Row,
    Stage, TensorType, Weight,
};
use tessera_lower::Device;
use tessera_rule_cases::testing::logits;
use tessera_testkit::graphs::push_node;

fn make_graph(mode: u32, width: u64) -> Graph {
    let ty = TensorType::new(vec![DimExpr::from(Rows), DimExpr::Const(width)], DType::F32);
    let st = TensorType::new(vec![DimExpr::Const(width)], DType::F32);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 8)]);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("s".into())],
        ty: st.clone(),
    });
    let x = push_node(&mut g, Op::Input { entry: 0, port: 0 }, vec![], ty.clone());
    let s = push_node(&mut g, Op::Weight(0), vec![], st);
    let had = |g: &mut Graph, n| {
        push_node(
            g,
            Op::Row(Row(vec![Stage::Hadamard { block: 128 }])),
            vec![n],
            ty.clone(),
        )
    };
    let mul =
        |g: &mut Graph, a, b| push_node(g, Op::Row(Row(vec![Stage::Mul])), vec![a, b], ty.clone());
    let out = match mode {
        0 => had(&mut g, x),
        1 => {
            let scaled = mul(&mut g, x, s);
            had(&mut g, scaled)
        }
        _ => {
            let h = had(&mut g, x);
            mul(&mut g, h, s)
        }
    };
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![logits(ty.clone())],
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

#[test]
fn cpu_hadamard_parity() {
    let dev = Device::guess(&cpu());
    for (mode, rule) in [
        (0, "cpu_hadamard"),
        (1, "cpu_hadamard_scale"),
        (2, "cpu_hadamard_scale"),
    ] {
        let g = make_graph(mode, 256);
        parity(&g, &[(Rows, 5)], &dev, rule, 41 + u64::from(mode), 1e-5);
    }
}
