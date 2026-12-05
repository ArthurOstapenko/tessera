//! Residual gate chains: branch, norm, gated residual add, norm.

use serde::Deserialize;
use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_trace::{Act, EntryKind, Model, Norm, Port, Role, Tensor, Vector};

/// The rows that sum into the gated branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Branch {
    /// One input row.
    One,
    /// Two input rows, added.
    Add,
    /// A routed row plus a normed shared row.
    Moe,
}

/// How one RMS norm scales its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rms {
    /// RMS norm times a weight vector.
    Weighted,
    /// RMS norm with no weight.
    Bare,
    /// No norm.
    Off,
}

/// A value the graph returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Out {
    /// The gated sum after the out norm.
    Out,
    /// The gated sum.
    X,
    /// The branch after the post norm.
    Post,
    /// The normed shared row of a `moe` branch.
    Shared,
    /// The out norm plus the gated sum.
    Sum,
}

/// One residual gate graph.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gate {
    pub branch: Branch,
    /// Vectors are weights, not inputs.
    pub weights: bool,
    /// Input rows pass through a scale by one.
    pub scaled: bool,
    pub width: u64,
    pub max_rows: u64,
    pub eps: f32,
    pub post_norm: Rms,
    pub out_norm: Rms,
    /// The `moe` or `add` sum takes its operands swapped.
    pub swap_add: bool,
    pub outputs: Vec<Out>,
}

/// The vectors a `Gate` reads, in input order.
struct Vectors {
    shared: Option<Tensor>,
    post: Option<Tensor>,
    gate: Tensor,
    out: Option<Tensor>,
}

impl Gate {
    fn vector_count(&self) -> usize {
        let moe = usize::from(self.branch == Branch::Moe);
        let post = usize::from(self.post_norm == Rms::Weighted);
        let out = usize::from(self.out_norm == Rms::Weighted);
        moe + post + 1 + out
    }

    fn vectors(&self, m: &Model, inputs: Vec<Tensor>) -> Vectors {
        let mut all = inputs.into_iter();
        if self.weights {
            let ty = TensorType::new([Hidden], DType::F32);
            let count = self.vector_count() as u32;
            let made: Vec<Tensor> = (0..count)
                .map(|i| m.weight(&[PathSeg::Index(i)], ty.clone()))
                .collect();
            all = made.into_iter();
        }
        let shared = (self.branch == Branch::Moe).then(|| all.next().expect("shared norm"));
        let post = (self.post_norm == Rms::Weighted).then(|| all.next().expect("post norm"));
        let gate = all.next().expect("gate vector");
        let out = (self.out_norm == Rms::Weighted).then(|| all.next().expect("out norm"));
        assert!(all.next().is_none(), "unused gate vector");
        Vectors {
            shared,
            post,
            gate,
            out,
        }
    }

    fn norm(&self, x: &Tensor, scale: Rms, w: Option<Tensor>) -> Tensor {
        match (scale, w) {
            (Rms::Weighted, Some(w)) => x.rms_norm(&Norm::of(w), self.eps),
            (Rms::Bare, None) => x.rms(self.eps),
            (Rms::Off, None) => x.clone(),
            (scale, w) => panic!("norm {scale:?} with weight {}", w.is_some()),
        }
    }

    fn sum(&self, a: &Tensor, b: &Tensor) -> Tensor {
        if self.swap_add { b.add(a) } else { a.add(b) }
    }
}

/// Branch times `sigmoid(w)` plus residual times its partner.
pub fn trace_gate(branch: &Tensor, resid: &Tensor, w: &Tensor) -> Tensor {
    let b = w.act(Act::Sigmoid);
    let r = b
        .shift(1.0)
        .act(Act::SignedSqrt)
        .mul(&w.act(Act::Softplus).scale(-0.5).act(Act::Exp));
    branch
        .mul_vector(&Vector::of(b))
        .add(&resid.mul_vector(&Vector::of(r)))
}

/// The graph `spec` names.
pub fn resid_gate(spec: &Gate) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(Hidden, spec.width),
    ]);
    let row_count = match spec.branch {
        Branch::One => 2,
        Branch::Add | Branch::Moe => 3,
    };
    let mut ports = vec![port(TensorType::new([Rows, Hidden], DType::F32)); row_count];
    if !spec.weights {
        let vec = port(TensorType::new([Hidden], DType::F32));
        ports.extend(std::iter::repeat_n(vec, spec.vector_count()));
    }
    let mut inputs = m.entry_many(EntryKind::Forward, &ports);
    let vectors = spec.vectors(&m, inputs.split_off(row_count));
    if spec.scaled {
        inputs = inputs.iter().map(|t| t.scale(1.0)).collect();
    }
    let resid = inputs.pop().expect("residual row");
    let mut shared = None;
    let pre = match spec.branch {
        Branch::One => inputs[0].clone(),
        Branch::Add => spec.sum(&inputs[0], &inputs[1]),
        Branch::Moe => {
            let normed = spec.norm(&inputs[0], Rms::Weighted, vectors.shared);
            let sum = spec.sum(&inputs[1], &normed);
            shared = Some(normed);
            sum
        }
    };
    let post = spec.norm(&pre, spec.post_norm, vectors.post);
    let x = trace_gate(&post, &resid, &vectors.gate);
    let out = spec.norm(&x, spec.out_norm, vectors.out);
    let sum = spec.outputs.contains(&Out::Sum).then(|| out.add(&x));
    let mut outs = Vec::new();
    for o in &spec.outputs {
        let t = match o {
            Out::Out => &out,
            Out::X => &x,
            Out::Post => &post,
            Out::Shared => shared.as_ref().expect("shared needs a moe branch"),
            Out::Sum => sum.as_ref().expect("sum set above"),
        };
        outs.push((Role::Logits, t));
    }
    m.finish_many(&outs)
}

fn port(ty: TensorType) -> Port {
    Port {
        role: Role::Tokens,
        ty,
    }
}
