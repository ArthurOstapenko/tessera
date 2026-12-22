//! The nanogpt's recorded logits.

use tessera_interp::Tensor;
use tessera_parity::{Case, Reference, turn};
use tessera_testkit::{Noise, weights_with};
use tessera_trace::Graph;

/// Two sequences of five tokens.
const TOKENS: [u32; 10] = [1, 5, 2, 7, 0, 3, 3, 6, 4, 1];

/// Outputs from a separately written forward pass.
fn want() -> Vec<f32> {
    serde_json::from_str(include_str!("want.json")).unwrap()
}

/// The weights `want` was recorded with, in graph order.
fn weights(g: &Graph) -> Vec<Tensor> {
    // Norm weights sit near one. The rest sit near zero.
    weights_with(g, &mut Noise(1337), |w| match w.ty.shape.0.len() {
        1 => (1.0, 0.1),
        _ => (0.0, 0.3),
    })
}

/// The weights above and the record.
pub fn read(g: &Graph) -> Reference {
    let case = Case {
        name: "record".into(),
        seqs: 2,
        tokens: TOKENS.to_vec(),
        outputs: [("logits".into(), want())].into(),
    };
    Reference {
        weights: weights(g),
        cases: vec![case],
        checkpoint: None,
        turn: turn(),
    }
}
