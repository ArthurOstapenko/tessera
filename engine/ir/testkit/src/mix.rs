//! RMS norm, a gathered expert scale, then a weighted mix.

use serde::Deserialize;
use tessera_graph::DimName::{Experts, Hidden, Rows, Seqs, TopK};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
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
    /// Leading sequences. Zero leaves that axis out.
    #[serde(default)]
    pub seqs: u64,
}

/// The graph `spec` names.
pub fn rms_mix(spec: &RmsMix) -> Graph {
    let mut dims = vec![
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(TopK, spec.top_k),
        Dim::fixed(Experts, spec.experts),
        Dim::fixed(Hidden, spec.width),
    ];
    let mut lead: Vec<DimExpr> = Vec::new();
    if spec.seqs > 0 {
        dims.push(Dim::fixed(Seqs, spec.seqs));
        lead.push(Seqs.into());
    }
    let m = Model::new(dims);
    let rows = |tail: &[DimExpr], dtype| {
        let shape: Vec<DimExpr> = lead.iter().chain(tail).cloned().collect();
        TensorType::new(shape, dtype)
    };
    let picks = [Rows.into(), TopK.into()];
    let port = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    let table = TensorType::new([Experts, Hidden], DType::F32);
    let mut ports = vec![
        port(rows(&[Rows.into(), TopK.into(), Hidden.into()], DType::F32)),
        port(rows(&picks, DType::U32)),
        port(rows(&picks, DType::F32)),
    ];
    if !spec.table_weight {
        ports.push(port(table.clone()));
    }
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let tbl = match ins.get(3) {
        Some(t) => t.clone(),
        None => m.weight(&[PathSeg::Field("expert_norm".into())], table),
    };
    let ports = [
        ("x", &ins[0]),
        ("table", &tbl),
        ("ids", &ins[1]),
        ("gates", &ins[2]),
    ];
    let [out] = m.named("rms_gather_mix", &ports, ["mix"], || {
        let normed = ins[0].rms(1e-6);
        let scaled = normed.mul(&tbl.gather(&ins[1]));
        let mixed = scaled.mix(lead.len() as u32 + 1, &ins[2]);
        ([mixed], vec![("eps", normed)])
    });
    m.finish([(Role::Logits, &out)])
}
