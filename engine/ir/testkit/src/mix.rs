//! RMS norm, a gathered expert scale, then a weighted mix.

use serde::Deserialize;
use tessera_graph::DimName::{Experts, Hidden, Rows, TopK};
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_trace::{EntryKind, Model, Port, Role};

/// One RMS mix graph over picked rows.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RmsMix {
    pub top_k: u64,
    pub experts: u64,
    pub width: u64,
    pub max_rows: u64,
    /// The expert scale table is a weight, not an input.
    pub table_weight: bool,
}

/// The graph `spec` names.
pub fn rms_mix(spec: &RmsMix) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(TopK, spec.top_k),
        Dim::fixed(Experts, spec.experts),
        Dim::fixed(Hidden, spec.width),
    ]);
    let port = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    let table = TensorType::new([Experts, Hidden], DType::F32);
    let mut ports = vec![
        port(TensorType::new([Rows, TopK, Hidden], DType::F32)),
        port(TensorType::new([Rows, TopK], DType::U32)),
        port(TensorType::new([Rows, TopK], DType::F32)),
    ];
    if !spec.table_weight {
        ports.push(port(table.clone()));
    }
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let tbl = match ins.get(3) {
        Some(t) => t.clone(),
        None => m.weight(&[PathSeg::Field("expert_norm".into())], table),
    };
    let out = ins[0].rms(1e-6).mul(&tbl.gather(&ins[1])).mix(1, &ins[2]);
    m.finish([(Role::Logits, &out)])
}
