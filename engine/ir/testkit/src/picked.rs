//! Picked expert graphs with explicit ids.

use crate::graphs::push_node;
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
use tessera_graph::{
    Act, DType, Dim, Entry, EntryKind, Graph, Op, Output, PathSeg, Port, Role, Row, Select, Stage,
    TensorType, Weight,
};

/// Picked expert matmuls over explicit ids, optionally SiLU gated.
pub fn picked_ffn(max_rows: u64, [experts, top_k, hidden, ffn]: [u64; 4], gated: bool) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Experts, experts),
        Dim::fixed(TopK, top_k),
        Dim::fixed(Hidden, hidden),
        Dim::fixed(Ffn, ffn),
    ]);
    let w_ty = TensorType::new([Experts, Ffn, Hidden], DType::F32);
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let ids_ty = TensorType::new([Rows, TopK], DType::U32);
    let pick_ty = TensorType::new([Rows, TopK, Ffn, Hidden], DType::F32);
    let out_ty = TensorType::new([Rows, TopK, Ffn], DType::F32);
    let input = |port| Op::Input { entry: 0, port };
    let x_in = push_node(&mut g, input(0), vec![], x_ty.clone());
    let scale = Op::Row(Row(vec![Stage::Scale(1.0)]));
    let x = push_node(&mut g, scale, vec![x_in], x_ty.clone());
    let ids = push_node(&mut g, input(1), vec![], ids_ty.clone());
    let project = |g: &mut Graph, name: &str| {
        let idx = g.weights.len() as u32;
        let path = vec![PathSeg::Field(name.into())];
        let ty = w_ty.clone();
        g.weights.push(Weight { path, ty });
        let w = push_node(g, Op::Weight(idx), vec![], w_ty.clone());
        let gather = Op::Select(Select::Gather);
        let pick = push_node(g, gather, vec![w, ids], pick_ty.clone());
        push_node(g, Op::Matmul, vec![x, pick], out_ty.clone())
    };
    let mut out = project(&mut g, "gate");
    if gated {
        let up = project(&mut g, "up");
        let silu = Op::Row(Row(vec![Stage::Act(Act::Silu)]));
        let act = push_node(&mut g, silu, vec![out], out_ty.clone());
        out = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![act, up],
            out_ty,
        );
    }
    let (role, ty) = (Role::Tokens, x_ty);
    let inputs = vec![
        Port { role, ty },
        Port {
            role: Role::Picks,
            ty: ids_ty,
        },
    ];
    let outputs = vec![Output {
        role: Role::Logits,
        node: out,
    }];
    let kind = EntryKind::Forward;
    g.entries.push(Entry {
        kind,
        inputs,
        outputs,
    });
    g
}
