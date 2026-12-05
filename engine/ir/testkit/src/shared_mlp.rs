//! One-row shared MLP pieces: SwiGLU up, and a scaled down.

use serde::Deserialize;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_trace::{Act, EntryKind, Linear, Model, Port, Role};

/// The piece of the MLP in the graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MlpPart {
    /// `silu(x @ gate) * (x @ up)`.
    Swiglu,
    /// `(x @ down) * scale`, then an optional residual add.
    Down,
}

/// One shared MLP graph.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SharedMlp {
    pub part: MlpPart,
    pub k: u64,
    pub n: u64,
    /// The product takes its operands swapped.
    pub swap_mul: bool,
    /// A residual add follows the `down` product.
    pub residual: bool,
    /// The residual add takes its operands swapped.
    pub swap_add: bool,
    /// The up or scaled product is an extra output.
    pub expose: bool,
    pub max_rows: u64,
}

fn port(dims: Vec<DimExpr>) -> Port {
    Port {
        role: Role::Logits,
        ty: TensorType::new(dims, DType::F32),
    }
}

/// The graph `spec` names.
pub fn shared_mlp(spec: &SharedMlp) -> Graph {
    assert!(spec.residual || !spec.swap_add, "swap_add needs a residual");
    let m = Model::new(vec![Dim::bounded(Rows, spec.max_rows)]);
    let r = DimExpr::from(Rows);
    let w_ty = TensorType::new(vec![spec.n.into(), spec.k.into()], DType::F32);
    let weight = |name: &str| Linear::of(m.weight(&[PathSeg::Field(name.into())], w_ty.clone()));
    let x_port = port(vec![r.clone(), spec.k.into()]);
    let (out, extra) = match spec.part {
        MlpPart::Swiglu => {
            assert!(!spec.residual, "swiglu has no residual");
            let (wg, wu) = (weight("w_gate"), weight("w_up"));
            let [x] = m.entry(EntryKind::Forward, [x_port]);
            let silu = x.matmul(&wg).act(Act::Silu);
            let up = x.matmul(&wu);
            let out = if spec.swap_mul {
                up.mul(&silu)
            } else {
                silu.mul(&up)
            };
            (out, up)
        }
        MlpPart::Down => {
            let w = weight("w_down");
            let mut ports = vec![x_port, port(vec![r.clone(), 1u64.into()])];
            if spec.residual {
                ports.push(port(vec![r, spec.n.into()]));
            }
            let ins = m.entry_many(EntryKind::Forward, &ports);
            let mat = ins[0].matmul(&w);
            let gate = ins[1].expand(1, spec.n);
            let scaled = if spec.swap_mul {
                gate.mul(&mat)
            } else {
                mat.mul(&gate)
            };
            let out = match (spec.residual, spec.swap_add) {
                (true, true) => scaled.add(&ins[2]),
                (true, false) => ins[2].add(&scaled),
                _ => scaled.clone(),
            };
            (out, scaled)
        }
    };
    if spec.expose {
        m.finish([(Role::Logits, &out), (Role::Logits, &extra)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}
