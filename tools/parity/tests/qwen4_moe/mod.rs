//! Qwen4-35B-A3B MoE with HC, GDN, QSA, and PLE.

mod composite_test;
mod extra_test;
mod step;
mod step_test;

use tessera_models::qwen4_exp::{Config, Moe as Experts, program, stepper};
use tessera_parity::{Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Model, Moe, Named};
use tessera_trace::Graph;

stepped!(
    program::<Experts>,
    stepper::<Experts>,
    Config::moe_tiny(),
    Config::qwen4_35b_a3b,
    (1, 1024),
    1024,
    DRIFT
);

const SPEC: Spec = Spec {
    name: "qwen4_moe",
    regions: &[
        (Attention, 40),
        (Layer, 40),
        (Moe, 40),
        (Model, 1),
        (Named, 191),
    ],
    small: Some(small),
    stepper: Some(STEPPER),
    ..Spec::new(release, 35_037_607_040)
};

suite!("qwen4_moe", SPEC);
