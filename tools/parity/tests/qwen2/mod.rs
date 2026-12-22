//! Qwen2-14B: a decoder with Q, K, and V projection biases.

use tessera_models::decoder::{Config, program_with, stepper_with};
use tessera_models::shared::Swiglu;
use tessera_parity::{Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model};
use tessera_trace::{Graph, Vector};

stepped!(
    program_with::<(), Swiglu, Vector>,
    stepper_with::<(), Swiglu, Vector>,
    Config::qwen2_small(),
    Config::qwen2,
    (8, 32_768),
    1024,
    DRIFT
);

const SPEC: Spec = Spec {
    name: "qwen2",
    regions: &[(Attention, 48), (Mlp, 48), (Layer, 48), (Model, 1)],
    small: Some(small),
    stepper: Some(STEPPER),
    files: &[
        (include_str!("manifests/hf.json"), release),
        (include_str!("manifests/gguf.json"), release),
    ],
    ..Spec::new(release, 14_770_033_664)
};

suite!("qwen2", SPEC);
