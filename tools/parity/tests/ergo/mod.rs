//! Amazon Ergo 1.1T (55B active).

use tessera_models::ergo::{Config, program, stepper};
use tessera_parity::{Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe, Named};
use tessera_trace::Graph;

stepped!(
    program,
    stepper,
    Config::ergo_small(),
    Config::ergo,
    (1, 1024),
    1024,
    DRIFT
);

const SPEC: Spec = Spec {
    name: "ergo",
    regions: &[
        (Attention, 64),
        (Mlp, 1),
        (Moe, 63),
        (Named, 63),
        (Layer, 64),
        (Model, 1),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    ..Spec::new(release, 1_105_550_933_760)
};

suite!("ergo", SPEC);

mod composite_test;
mod dspark_test;
