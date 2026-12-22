//! Qwen4 dense with hyper-connections, GDN, and QSA.

use tessera_models::qwen4_exp::{Config, DenseMlp, program, stepper};
use tessera_parity::{Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Named};
use tessera_trace::Graph;

stepped!(
    program::<DenseMlp>,
    stepper::<DenseMlp>,
    Config::dense_tiny(),
    Config::qwen4_27b,
    (1, 1024),
    1024,
    DRIFT
);

const SPEC: Spec = Spec {
    name: "qwen4_dense",
    regions: &[
        (Attention, 64),
        (Layer, 64),
        (Mlp, 64),
        (Model, 1),
        (Named, 305),
    ],
    small: Some(small),
    stepper: Some(STEPPER),
    ..Spec::new(release, 30_342_556_160)
};

suite!("qwen4_dense", SPEC);
