//! Plain and routed products, by spec.

use crate::graphs::{Finish, linear_then, routed};
use serde::Deserialize;
use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::{Dim, Graph};
use tessera_trace::Act;

/// The work after a plain product.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Then {
    Plain,
    /// The input plus the product.
    Residual,
    /// Softplus, SiLU, sigmoid and exp, times the input.
    Bounded,
}

/// A `linear_then` graph over `Rows`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Matmul {
    /// The `Seqs` bound ahead of `Rows`, if any.
    #[serde(deserialize_with = "Option::deserialize")]
    pub max_seqs: Option<u64>,
    pub k: u64,
    pub n: u64,
    pub max_rows: u64,
    pub then: Then,
}

/// The graph `spec` names.
pub fn matmul(spec: &Matmul) -> Graph {
    let finish: Finish = match spec.then {
        Then::Plain => |_, product| product,
        Then::Residual => |x, product| x.add(&product),
        Then::Bounded => |x, product| {
            let bounded = product.act(Act::Softplus).act(Act::Silu).act(Act::Sigmoid);
            bounded.act(Act::Exp).mul(x)
        },
    };
    let mut dims = Vec::new();
    if let Some(seqs) = spec.max_seqs {
        dims.push(Dim::bounded(Seqs, seqs));
    }
    dims.push(Dim::bounded(Rows, spec.max_rows));
    linear_then(&dims, [spec.k, spec.n], finish)
}

/// A `routed` graph over `Seqs` and `Rows`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Routed {
    pub max_seqs: u64,
    pub max_rows: u64,
    pub experts: u64,
    pub width: u64,
    pub out: u64,
}

/// The graph `spec` names.
pub fn routed_spec(spec: &Routed) -> Graph {
    let dims = [
        Dim::bounded(Seqs, spec.max_seqs),
        Dim::bounded(Rows, spec.max_rows),
    ];
    routed(&dims, [spec.experts, spec.width, spec.out])
}
