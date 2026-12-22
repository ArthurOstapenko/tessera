//! Qwen3-0.6B.

#[cfg(test)]
mod config_test;
mod graph;
#[cfg(test)]
mod graph_test;
#[cfg(test)]
mod resident_test;
#[cfg(test)]
mod shard_test;

use tessera_models::decoder::{Config, program, stepper};
use tessera_models::shared::Swiglu;
use tessera_parity::{LOGITS, Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model};
use tessera_trace::{Graph, Norm};

stepped!(
    program::<Norm, Swiglu>,
    stepper::<Norm, Swiglu>,
    Config::qwen3_small(),
    Config::qwen3,
    (8, 40_960),
    1024,
    DRIFT
);

const SPEC: Spec = Spec {
    name: "qwen3",
    regions: &[(Attention, 28), (Mlp, 28), (Layer, 28), (Model, 1)],
    small: Some(small),
    stepper: Some(STEPPER),
    files: &[
        (include_str!("manifests/hf.json"), release),
        (include_str!("manifests/gguf.json"), release),
    ],
    golden: Some(LOGITS),
    ..Spec::new(release, 596_049_920)
};

suite!("qwen3", SPEC);
