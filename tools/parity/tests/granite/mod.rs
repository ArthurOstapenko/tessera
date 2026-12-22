//! Granite 3.1 1B-A400M: a Llama decoder with routed experts.

mod shard_test;

use tessera_models::decoder::{Config, Moe, program, stepper};
use tessera_parity::{LOGITS, Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Model, Moe as Routed};
use tessera_trace::Graph;

stepped!(
    program::<(), Moe>,
    stepper::<(), Moe>,
    Config::granite_small(),
    Config::granite,
    (8, 40_960),
    1024,
    DRIFT
);

const SPEC: Spec = Spec {
    name: "granite",
    regions: &[(Attention, 24), (Routed, 24), (Layer, 24), (Model, 1)],
    small: Some(small),
    stepper: Some(STEPPER),
    files: &[(include_str!("manifests/hf.json"), release)],
    golden: Some(LOGITS),
    ..Spec::new(release, 1_334_628_352)
};

suite!("granite", SPEC);
