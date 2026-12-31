//! Mistral 5 (NemoChonk) parity suite.

mod cuda_plan_test;
mod vision_test;

use tessera_models::mistral5::{Config, Moe, program, stepper};
use tessera_parity::{Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe as MoeRegion};
use tessera_trace::Graph;

stepped!(
    program::<Moe>,
    stepper::<Moe>,
    Config::mistral5_small(),
    Config::nano,
    (1, 1024),
    1024,
    MLA_DRIFT
);

const SPEC: Spec = Spec {
    name: "mistral5",
    regions: &[
        (Attention, 40),
        (Mlp, 4),
        (MoeRegion, 28),
        (Layer, 40),
        (Model, 1),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    ..Spec::new(release, 95_192_439_007)
};

suite!("mistral5", SPEC);
