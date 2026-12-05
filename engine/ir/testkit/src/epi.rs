//! Fused matmul epilogues over a graph's first output.

use crate::graphs::{push_node, with_stage};
use tessera_graph::{Act, DType, Graph, Op, PathSeg, Row, Stage, TensorType, Weight};

/// Adds a bias weight to the first output.
fn with_bias_weight(mut g: Graph, bias_ty: TensorType) -> Graph {
    let mat = g.entries[0].outputs[0].node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let idx = g.weights.len() as u32;
    g.weights.push(Weight {
        path: vec![PathSeg::Field("bias".into())],
        ty: bias_ty.clone(),
    });
    let bias = push_node(&mut g, Op::Weight(idx), Vec::new(), bias_ty);
    let out = push_node(&mut g, Op::Row(Row(vec![Stage::Add])), vec![mat, bias], ty);
    g.entries[0].outputs[0].node = out;
    g
}

/// Adds epilogue `mode`. Bit 16 makes bias a weight.
pub fn with_epi(base: Graph, mode: u8) -> Graph {
    let out_ty = base.nodes[base.entries[0].outputs[0].node.0 as usize]
        .ty
        .clone();
    let bias_ty = TensorType::new(vec![out_ty.shape.0[1].clone()], DType::F32);
    let add_bias = |g: Graph| {
        if (mode & 16) != 0 {
            with_bias_weight(g, bias_ty.clone())
        } else {
            with_stage(g, Stage::Add, Some(bias_ty.clone()))
        }
    };
    let gate = |g, act| {
        let g = with_stage(g, Stage::Act(act), None);
        with_stage(g, Stage::Mul, Some(out_ty.clone()))
    };
    match mode & 15 {
        0 => base,
        1 => with_stage(base, Stage::Add, Some(out_ty)),
        2 => add_bias(base),
        3 => gate(base, Act::Silu),
        6 => with_stage(add_bias(base), Stage::Act(Act::GeluTanh), None),
        7 => with_stage(add_bias(base), Stage::Act(Act::Gelu), None),
        8 => with_stage(add_bias(base), Stage::Add, Some(out_ty)),
        9 => gate(base, Act::Sigmoid),
        _ => panic!("unsupported epilogue mode {mode}"),
    }
}
