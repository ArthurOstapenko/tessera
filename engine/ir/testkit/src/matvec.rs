//! Decode projections of one input row.

use serde::Deserialize;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Port, Role, TensorType};
use tessera_trace::{EntryKind, Linear, Model, PathSeg, Tensor, Vector, Weights};

/// The work after one projection.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Epi {
    Plain,
    /// Scale, then SiLU.
    Silu(f32),
    /// Scale, sigmoid, then scale.
    Sig([f32; 2]),
}

/// One projection: output width and epilogue.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Proj {
    pub n: u64,
    pub epi: Epi,
}

/// Several projections of one row, each output doubled.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Multi {
    pub k: u64,
    pub max_rows: u64,
    pub outputs: Vec<Proj>,
}

/// SiLU of one projection times another.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Swiglu {
    pub k: u64,
    pub n: u64,
    pub max_rows: u64,
    /// The product takes its operands swapped.
    pub flip: bool,
}

/// GDN decay and rate projections of one row.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GdnAb {
    pub k: u64,
    pub n: u64,
    pub max_rows: u64,
}

/// A model with `k`-wide rows, and its scaled input.
fn row_model(k: u64, max_rows: u64) -> (Model, Tensor) {
    let m = Model::new(vec![Dim::bounded(Rows, max_rows)]);
    let ports = [Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![DimExpr::from(Rows), DimExpr::from(k)], DType::F32),
    }];
    let x = m.entry_many(EntryKind::Forward, &ports)[0].scale(1.0);
    (m, x)
}

fn linear(m: &Model, name: &str, k: u64, n: u64) -> Linear {
    let mut path = vec![PathSeg::Field(name.into())];
    Linear::declare(m, &mut path, &[k.into(), n.into()])
}

/// The graph `spec` names.
pub fn multi(spec: &Multi) -> Graph {
    let (m, x) = row_model(spec.k, spec.max_rows);
    let mut outs = Vec::new();
    for (idx, p) in spec.outputs.iter().enumerate() {
        let t = x.matmul(&linear(&m, &format!("w{idx}"), spec.k, p.n));
        let t = match p.epi {
            Epi::Plain => t,
            Epi::Silu(a) => t.scale(a).act(Act::Silu),
            Epi::Sig([a, b]) => t.scale(a).act(Act::Sigmoid).scale(b),
        };
        outs.push(t);
    }
    // Doubles follow every projection, so the projections fuse.
    let doubled: Vec<Tensor> = outs.iter().map(|t| t.add(t)).collect();
    let roles: Vec<_> = doubled.iter().map(|t| (Role::Logits, t)).collect();
    m.finish_many(&roles)
}

/// The graph `spec` names.
pub fn swiglu(spec: &Swiglu) -> Graph {
    let (m, x) = row_model(spec.k, spec.max_rows);
    let g = x.matmul(&linear(&m, "wg", spec.k, spec.n)).act(Act::Silu);
    let u = x.matmul(&linear(&m, "wu", spec.k, spec.n));
    let y = if spec.flip { u.mul(&g) } else { g.mul(&u) };
    m.finish([(Role::Logits, &y)])
}

/// `x` through weight `name`, plus the low-rank branch an overlay adds.
fn with_branch(m: &Model, x: &Tensor, name: &str, [k, n, rank]: [u64; 3]) -> Tensor {
    let base = x.matmul(&linear(m, name, k, n));
    let part = |field: &str, k: u64, n: u64| {
        let mut path = vec![
            PathSeg::Field(name.into()),
            PathSeg::Field("overlay".into()),
            PathSeg::Index(0),
            PathSeg::Field(field.into()),
        ];
        Linear::declare(m, &mut path, &[k.into(), n.into()])
    };
    let (a, b) = (part("a", k, rank), part("b", rank, n));
    x.matmul(&a).matmul(&b).scale(1.0).add(&base)
}

/// One adapted projection `w`: `k` inputs, `n` outputs, then the rank.
pub fn low_rank(max_rows: u64, dims: [u64; 3]) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, max_rows)]);
    let ty = TensorType::new(
        vec![DimExpr::from(Rows), DimExpr::from(dims[0])],
        DType::F32,
    );
    let role = Role::Logits;
    let [x] = m.entry(EntryKind::Forward, [Port { role, ty }]);
    m.finish([(Role::Logits, &with_branch(&m, &x, "w", dims))])
}

/// `spec`'s graph with an adapted gate projection.
pub fn low_rank_swiglu(spec: &Swiglu, rank: u64) -> Graph {
    let (m, x) = row_model(spec.k, spec.max_rows);
    let g = with_branch(&m, &x, "wg", [spec.k, spec.n, rank]).act(Act::Silu);
    let u = x.matmul(&linear(&m, "wu", spec.k, spec.n));
    let y = if spec.flip { u.mul(&g) } else { g.mul(&u) };
    m.finish([(Role::Logits, &y)])
}

/// The graph `spec` names.
pub fn gdn_ab(spec: &GdnAb) -> Graph {
    let (m, x) = row_model(spec.k, spec.max_rows);
    let (wa, wb) = (
        linear(&m, "a", spec.k, spec.n),
        linear(&m, "b", spec.k, spec.n),
    );
    let vector = |name: &str| {
        let mut path = vec![PathSeg::Field(name.into())];
        Vector::declare(&m, &mut path, &[spec.n.into()])
    };
    let (dt_bias, a_log) = (vector("dt_bias"), vector("a_log"));
    let decay = x
        .matmul(&wa)
        .add_vector(&dt_bias)
        .act(Act::Softplus)
        .mul(&a_log.stored().act(Act::Exp))
        .scale(-1.0);
    let rate = x.matmul(&wb).act(Act::Sigmoid);
    m.finish([
        (Role::Logits, &decay.add(&decay)),
        (Role::Logits, &rate.add(&rate)),
    ])
}
