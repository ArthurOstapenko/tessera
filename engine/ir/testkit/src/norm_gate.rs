//! A weighted RMS norm per head, times an activated gate.

use serde::Deserialize;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_trace::{Act, EntryKind, Model, Norm, Port, Role};

/// One norm gate graph.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NormGate {
    pub heads: u64,
    pub width: u64,
    pub act: Act,
    pub eps: f32,
    /// Inputs and the norm weight are bf16.
    pub bf16: bool,
    /// The product takes the gate first.
    pub swap_mul: bool,
    /// The gate arrives flat and is reshaped to heads.
    pub flat_gate: bool,
    /// The normed rows are an extra output.
    pub expose_norm: bool,
    pub max_rows: u64,
}

/// The graph `spec` names.
pub fn norm_gate(spec: &NormGate) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, spec.max_rows)]);
    let r = DimExpr::from(Rows);
    let dt = if spec.bf16 { DType::Bf16 } else { DType::F32 };
    let x_sh = vec![r.clone(), spec.heads.into(), spec.width.into()];
    let z_sh = match spec.flat_gate {
        true => vec![r.clone(), (spec.heads * spec.width).into()],
        false => x_sh.clone(),
    };
    let w_ty = TensorType::new(vec![spec.width.into()], dt);
    let w = Norm::of(m.weight(&[PathSeg::Field("norm".into())], w_ty));
    let port = |sh| Port {
        role: Role::Logits,
        ty: TensorType::new(sh, dt),
    };
    let [x, z] = m.entry(EntryKind::Forward, [port(x_sh.clone()), port(z_sh)]);
    let normed = x.rms_norm(&w, spec.eps);
    let z = if spec.flat_gate { z.reshape(x_sh) } else { z };
    let gate = z.act(spec.act);
    let out = if spec.swap_mul {
        gate.mul(&normed)
    } else {
        normed.mul(&gate)
    };
    if spec.expose_norm {
        m.finish([(Role::Logits, &out), (Role::Logits, &normed)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}
