//! Shared graph builders for device-linear integration tests.

use tessera_graph::{Dim, Graph, Node, NodeId, Op, PathSeg, Row, Stage};
use tessera_testkit::graphs::linear;

/// Builds a graph with `count` sibling projections sharing one input.
pub fn multi_linear_graph(rows: &[Dim], k: u64, n: u64, count: u32) -> Graph {
    let mut g = linear(rows, k, n);
    let mat0_id = g.entries[0].outputs[0].node;
    let mat0 = g.nodes[mat0_id.0 as usize].clone();
    let x_in = mat0.args[0];
    let w0_ty = g.nodes[mat0.args[1].0 as usize].ty.clone();
    let mut mats = vec![mat0_id];
    for idx in 1..count {
        let mut w_spec = g.weights[0].clone();
        w_spec.path.push(PathSeg::Index(idx));
        g.weights.push(w_spec);
        let w_id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op: Op::Weight(idx),
            args: vec![],
            ty: w0_ty.clone(),
            numerics: None,
        });
        let m_id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            args: vec![x_in, w_id],
            ..mat0.clone()
        });
        mats.push(m_id);
    }
    let out_tmpl = g.entries[0].outputs[0].clone();
    g.entries[0].outputs.clear();
    for m_id in mats {
        let s_id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op: Op::Row(Row(vec![Stage::Scale(1.0)])),
            args: vec![m_id],
            ty: mat0.ty.clone(),
            numerics: None,
        });
        let mut out = out_tmpl.clone();
        out.node = s_id;
        g.entries[0].outputs.push(out);
    }
    g
}
