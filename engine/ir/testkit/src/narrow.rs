//! One matmul to a few outputs, then an epilogue.

use serde::Deserialize;
use tessera_graph::DimName::{self, Hidden, Rows};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_trace::{Act, EntryKind, Linear, Model, Port, Role, Tensor, Weights};

const OUT: DimName = DimName::named("Out");
const FACTOR: DimName = DimName::named("Factor");

/// The work after the matmul.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NarrowEpi {
    Plain,
    Scale(f32),
    /// Scale by a half, then SiLU.
    Silu,
    Sigmoid,
    /// Scale by a quarter, sigmoid, scale by two.
    HcInject,
    Tanh,
    Relu,
    /// Plus a bias input row.
    Bias,
    /// Plus a residual input.
    Residual,
}

/// One narrow matmul graph.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Narrow {
    pub k: u64,
    pub n: u64,
    pub epi: NarrowEpi,
    /// Inputs pass a scale by one. A residual passes RMS.
    pub prep: bool,
    /// A leading batch dim. Zero adds none.
    pub batch: u64,
    /// The plain product is a second output.
    pub keep_product: bool,
    pub max_rows: u64,
}

fn port(shape: Vec<DimExpr>) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(shape, DType::F32),
    }
}

fn prep(t: Tensor, on: bool) -> Tensor {
    if on { t.scale(1.0) } else { t }
}

/// The graph `spec` names.
pub fn narrow(spec: &Narrow) -> Graph {
    let mut dims = vec![
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(Hidden, spec.k),
        Dim::fixed(OUT, spec.n),
    ];
    let mut lead: Vec<DimExpr> = Vec::new();
    if spec.batch > 0 {
        dims.push(Dim::fixed(FACTOR, spec.batch));
        lead.push(FACTOR.into());
    }
    lead.push(Rows.into());
    let with = |last: DimName| {
        let mut shape = lead.clone();
        shape.push(last.into());
        shape
    };
    let m = Model::new(dims);
    let mut path = vec![PathSeg::Field("w".into())];
    let w = Linear::declare(&m, &mut path, &[Hidden.into(), OUT.into()]);
    let x_port = port(with(Hidden));
    let (product, out) = match spec.epi {
        NarrowEpi::Bias => {
            let [x, b] = m.entry(EntryKind::Step, [x_port, port(vec![OUT.into()])]);
            let mm = prep(x, spec.prep).matmul(&w);
            (mm.clone(), mm.add(&prep(b, spec.prep)))
        }
        NarrowEpi::Residual => {
            let [x, r] = m.entry(EntryKind::Step, [x_port, port(with(OUT))]);
            let r = if spec.prep { r.rms(1e-6) } else { r };
            let mm = prep(x, spec.prep).matmul(&w);
            (mm.clone(), mm.add(&r))
        }
        epi => {
            let [x] = m.entry(EntryKind::Step, [x_port]);
            let mm = prep(x, spec.prep).matmul(&w);
            let out = match epi {
                NarrowEpi::Scale(s) => mm.scale(s),
                NarrowEpi::Silu => mm.scale(0.5).act(Act::Silu),
                NarrowEpi::Sigmoid => mm.act(Act::Sigmoid),
                NarrowEpi::HcInject => mm.scale(0.25).act(Act::Sigmoid).scale(2.0),
                NarrowEpi::Tanh => mm.act(Act::Tanh),
                NarrowEpi::Relu => mm.act(Act::Relu),
                _ => mm.clone(),
            };
            (mm, out)
        }
    };
    if spec.keep_product {
        m.finish([(Role::Logits, &product), (Role::Logits, &out)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}
