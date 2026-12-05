//! Depth attention over earlier layer outputs and the newest one.

use crate::graphs::push_node;
use serde::Deserialize;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, PathSeg, Port, Role, Row,
    Stage, TensorType, View, Weight,
};

/// One depth attention residual graph.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttnRes {
    /// Earlier layer outputs, joined in one input row.
    pub prev: u64,
    pub width: u64,
    /// Query rows: one, or three with an output each.
    pub queries: u64,
    /// The newest output passes through RMS first.
    pub rms_last: bool,
    pub max_rows: u64,
}

/// An f32 type of rows by `tail`.
fn row_ty(tail: &[u64]) -> TensorType {
    let mut dims = vec![DimExpr::from(Rows)];
    dims.extend(tail.iter().map(|&d| DimExpr::from(d)));
    TensorType::new(dims, DType::F32)
}

fn reshape(g: &mut Graph, arg: NodeId, tail: &[u64]) -> NodeId {
    let ty = row_ty(tail);
    let op = Op::View(View::Reshape(ty.shape.clone()));
    push_node(g, op, vec![arg], ty)
}

fn row(g: &mut Graph, stage: Stage, arg: NodeId, tail: &[u64]) -> NodeId {
    push_node(g, Op::Row(Row(vec![stage])), vec![arg], row_ty(tail))
}

/// The graph `spec` names.
pub fn attn_res(spec: &AttnRes) -> Graph {
    let (prev, width, queries) = (spec.prev, spec.width, spec.queries);
    assert!(queries == 1 || queries == 3, "one or three queries");
    let depth = prev + 1;
    let mut g = Graph::new(vec![Dim::bounded(Rows, spec.max_rows)]);
    let (j_ty, p_ty) = (row_ty(&[prev * width]), row_ty(&[width]));
    let q_ty = TensorType::new(vec![queries.into(), width.into()], DType::F32);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("q".into())],
        ty: q_ty.clone(),
    });
    let input = |port| Op::Input { entry: 0, port };
    let joined = push_node(&mut g, input(0), Vec::new(), j_ty.clone());
    let partial = push_node(&mut g, input(1), Vec::new(), p_ty.clone());
    let q = push_node(&mut g, Op::Weight(0), Vec::new(), q_ty);
    let last = match spec.rms_last {
        true => row(&mut g, Stage::Rms { eps: 1e-6 }, partial, &[width]),
        false => partial,
    };
    let u_prev = reshape(&mut g, joined, &[prev, width]);
    let concat = Op::View(View::Concat);
    let u_flat = push_node(
        &mut g,
        concat.clone(),
        vec![joined, last],
        row_ty(&[depth * width]),
    );
    let u = reshape(&mut g, u_flat, &[depth, width]);
    let s_prev = push_node(
        &mut g,
        Op::Matmul,
        vec![u_prev, q],
        row_ty(&[prev, queries]),
    );
    let s_prev_f = reshape(&mut g, s_prev, &[prev * queries]);
    let s_last = push_node(&mut g, Op::Matmul, vec![last, q], row_ty(&[queries]));
    let s_cat = push_node(
        &mut g,
        concat,
        vec![s_prev_f, s_last],
        row_ty(&[depth * queries]),
    );
    let s_3d = reshape(&mut g, s_cat, &[depth, queries]);
    let turn = Op::View(View::Permute(vec![0, 2, 1]));
    let s_t = push_node(&mut g, turn, vec![s_3d], row_ty(&[queries, depth]));
    let scale = (width as f32).sqrt().recip();
    let s_sc = row(&mut g, Stage::Scale(scale), s_t, &[queries, depth]);
    let wt = row(&mut g, Stage::Softmax, s_sc, &[queries, depth]);
    let out = if queries == 3 {
        let u4 = reshape(&mut g, u, &[1, depth, width]);
        let expand = Op::View(View::Expand {
            axis: 1,
            to: queries.into(),
        });
        let ue = push_node(&mut g, expand, vec![u4], row_ty(&[queries, depth, width]));
        push_node(&mut g, Op::Mix(2), vec![ue, wt], row_ty(&[queries, width]))
    } else {
        let w1 = reshape(&mut g, wt, &[depth]);
        push_node(&mut g, Op::Mix(1), vec![u, w1], p_ty.clone())
    };
    let port = |ty| Port {
        role: Role::Logits,
        ty,
    };
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![port(j_ty), port(p_ty)],
        outputs: vec![Output {
            node: out,
            role: Role::Logits,
        }],
    });
    g
}
