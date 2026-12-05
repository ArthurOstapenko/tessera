//! MoE router graphs: scores, top-k ids and gates.

use serde::Deserialize;
use tessera_graph::DimName::{self, Context, Rows, TopK};
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_trace::{EntryKind, Model, Port, Role, Tensor, Vector, Weights};

const WIDTH: DimName = DimName::named("Width");

/// Where the bias the ids pick by comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Bias {
    None,
    /// A weight vector.
    Weight,
    /// A second input row of the score type.
    Input,
}

/// How the gates come from the scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gates {
    /// Top-k ids only.
    None,
    /// Picked scores summed to one.
    Sum,
    /// Softmax, top-k, then picked probabilities summed to one.
    Softmax,
    /// As `softmax`, and the probabilities as a third output.
    SoftmaxProbs,
    /// Softmax over the picked scores.
    Picked,
}

/// One router graph.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Route {
    pub width: u64,
    pub top_k: u64,
    pub max_rows: u64,
    /// Scores arrive as bf16.
    pub bf16: bool,
    pub bias: Bias,
    pub gates: Gates,
    /// Gate scale. A scale of one skips the scale node.
    pub scale: f32,
}

fn port(ty: TensorType) -> Port {
    Port {
        role: Role::Tokens,
        ty,
    }
}

/// The graph `spec` names.
pub fn route(spec: &Route) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(WIDTH, spec.width),
        Dim::fixed(TopK, spec.top_k),
    ]);
    let dt = if spec.bf16 { DType::Bf16 } else { DType::F32 };
    let rows = port(TensorType::new([Rows, WIDTH], dt));
    let (scores, picked) = match spec.bias {
        Bias::Input => {
            let [s, b] = m.entry(EntryKind::Step, [rows, port(TensorType::new([WIDTH], dt))]);
            let p = s.add(&b);
            (s, p)
        }
        Bias::Weight => {
            let [s] = m.entry(EntryKind::Step, [rows]);
            let mut path = vec![PathSeg::Field("router_bias".into())];
            let bias = Vector::declare(&m, &mut path, &[WIDTH.into()]);
            let p = s.add_vector(&bias);
            (s, p)
        }
        Bias::None => {
            let [s] = m.entry(EntryKind::Step, [rows]);
            (s.clone(), s)
        }
    };
    let softmax = matches!(spec.gates, Gates::Softmax | Gates::SoftmaxProbs);
    assert!(
        !softmax || spec.bias == Bias::None,
        "softmax gates pick by probabilities, not a bias"
    );
    let (ids, gates, probs) = match spec.gates {
        Gates::None => {
            assert!(spec.bias == Bias::None && spec.scale == 1.0, "ids only");
            let ids = picked.top_k(TopK);
            return m.finish([(Role::Positions, &ids)]);
        }
        Gates::Sum => {
            let ids = picked.top_k(TopK);
            let gates = scores.take(&ids).unit_sum();
            (ids, gates, None)
        }
        Gates::Picked => {
            let ids = picked.top_k(TopK);
            let gates = scores.take(&ids).softmax();
            (ids, gates, None)
        }
        Gates::Softmax | Gates::SoftmaxProbs => {
            let probs = scores.softmax();
            let ids = probs.top_k(TopK);
            let gates = probs.take(&ids).unit_sum();
            let kept = (spec.gates == Gates::SoftmaxProbs).then_some(probs);
            (ids, gates, kept)
        }
    };
    let gates = scaled(gates, spec.scale);
    match probs {
        Some(p) => m.finish([
            (Role::Logits, &gates),
            (Role::Positions, &ids),
            (Role::Logits, &p),
        ]),
        None => m.finish([(Role::Logits, &gates), (Role::Positions, &ids)]),
    }
}

fn scaled(t: Tensor, scale: f32) -> Tensor {
    if scale == 1.0 { t } else { t.scale(scale) }
}

/// Top-k ids of rows over a bounded context.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WideTopK {
    pub max_rows: u64,
    pub max_width: u64,
    pub top_k: u64,
}

/// The graph `spec` names.
pub fn wide_top_k(spec: &WideTopK) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, spec.max_rows),
        Dim::bounded(Context, spec.max_width),
        Dim::fixed(TopK, spec.top_k),
    ]);
    let [x] = m.entry(
        EntryKind::Forward,
        [port(TensorType::new([Rows, Context], DType::F32))],
    );
    m.finish([(Role::Logits, &x.top_k(TopK))])
}
