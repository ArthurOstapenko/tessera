//! SmolLM2-360M: a Llama decoder with tied embeddings.

use tessera_models::decoder::{Config, program, stepper};
use tessera_models::shared::Swiglu;
use tessera_parity::{LOGITS, Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model};
use tessera_trace::Graph;

mod tools_test;

stepped!(
    program::<(), Swiglu>,
    stepper::<(), Swiglu>,
    Config::smollm2_small(),
    Config::smollm2,
    (8, 40_960),
    1024,
    DRIFT
);

const SPEC: Spec = Spec {
    name: "smollm2",
    regions: &[(Attention, 32), (Mlp, 32), (Layer, 32), (Model, 1)],
    small: Some(small),
    stepper: Some(STEPPER),
    files: &[(include_str!("manifests/hf.json"), release)],
    golden: Some(LOGITS),
    ..Spec::new(release, 361_821_120)
};

suite!("smollm2", SPEC);
