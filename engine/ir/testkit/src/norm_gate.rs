//! A weighted RMS norm per head, times an activated gate.

use serde::Deserialize;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_trace::{Act, EntryKind, Model, Norm, Port, Role, Vector};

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
    /// Leaves the site unnamed and outputs the normed rows.
    pub expose_norm: bool,
    pub max_rows: u64,
}

/// The graph `spec` names.
pub fn norm_gate(spec: &NormGate) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, spec.max_rows)]);
    let r = DimExpr::from(Rows);
    let dt = if spec.bf16 { DType::Bf16 } else { DType::F32 };
    let x_sh = vec![r.clone(), spec.heads.into(), spec.width.into()];
    let z_sh = vec![r.clone(), (spec.heads * spec.width).into()];
    let w_ty = TensorType::new(vec![spec.width.into()], dt);
    let w = Norm::of(m.weight(&[PathSeg::Field("norm".into())], w_ty));
    let port = |sh| Port {
        role: Role::Logits,
        ty: TensorType::new(sh, dt),
    };
    let [x, z] = m.entry(EntryKind::Forward, [port(x_sh.clone()), port(z_sh)]);
    let body = || {
        let normed = x.rms_norm(&w, spec.eps);
        let gate = z.reshape(x_sh).act(spec.act);
        let taps = vec![("norm", normed.clone()), ("gate", gate.clone())];
        (
            [normed.mul(&gate)],
            vec![("eps", normed.clone())],
            taps,
            normed,
        )
    };
    if spec.expose_norm {
        let ([out], _, _, normed) = body();
        return m.finish([(Role::Logits, &out), (Role::Logits, &normed)]);
    }
    let name = match spec.act {
        Act::Silu => "norm_silu_gate",
        _ => "norm_sigmoid_gate",
    };
    let ports = [("x", &x), ("w", w.stored()), ("z", &z)];
    let [out] = m.tapped(name, &ports, ["y"], || {
        let (outs, values, taps, _) = body();
        (outs, values, taps)
    });
    m.finish([(Role::Logits, &out)])
}

/// One grouped norm-after-gate graph with optional D skip.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PostGateNorm {
    pub heads: u64,
    pub head_dim: u64,
    pub groups: u64,
    pub act: Act,
    pub eps: f32,
    pub has_d: bool,
    pub bf16: bool,
    pub max_rows: u64,
}

/// The grouped post-gate-norm graph `spec` names.
pub fn post_gate_norm(spec: &PostGateNorm) -> Graph {
    let dim = spec.heads * spec.head_dim;
    let width = dim / spec.groups;
    let dt = if spec.bf16 { DType::Bf16 } else { DType::F32 };
    let m = Model::new(vec![Dim::bounded(Rows, spec.max_rows)]);
    let wt = |name: &str, n: u64| {
        let ty = TensorType::new(vec![DimExpr::from(n)], dt);
        Vector::of(m.weight(&[PathSeg::Field(name.into())], ty))
    };
    let port = |rest: &[u64]| Port {
        role: Role::Tokens,
        ty: TensorType::new(
            std::iter::once(DimExpr::from(Rows))
                .chain(rest.iter().copied().map(DimExpr::from))
                .collect::<Vec<_>>(),
            dt,
        ),
    };
    let norm = wt("norm", dim);
    let y = if spec.has_d {
        let d = wt("d", spec.heads)
            .stored()
            .reshape(vec![spec.heads.into(), 1u64.into()])
            .expand(1, spec.head_dim);
        let [s, x, g] = m.entry(
            EntryKind::Step,
            [
                port(&[spec.heads, spec.head_dim]),
                port(&[spec.heads, spec.head_dim]),
                port(&[dim]),
            ],
        );
        s.add(&x.mul(&d))
            .reshape(vec![Rows.into(), dim.into()])
            .mul(&g.act(spec.act))
    } else {
        let [s, g] = m.entry(EntryKind::Step, [port(&[dim]), port(&[dim])]);
        s.mul(&g.act(spec.act))
    };
    let out = y
        .reshape(vec![Rows.into(), spec.groups.into(), width.into()])
        .rms(spec.eps)
        .reshape(vec![Rows.into(), dim.into()])
        .mul_vector(&norm);
    m.finish([(Role::Logits, &out)])
}
