//! Tencent Hy4-flash.

mod engram_test;

use tessera_models::hy4::{Config, PlainLatent, program, stepper};
use tessera_parity::{Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe};
use tessera_trace::Graph;

stepped!(
    program::<PlainLatent>,
    stepper::<PlainLatent>,
    Config::hy4_small(),
    Config::hy4_flash,
    (1, 1024),
    1024,
    MLA_DRIFT
);

const SPEC: Spec = Spec {
    name: "hy4",
    regions: &[
        (Attention, 42),
        (Mlp, 1),
        (Moe, 41),
        (Layer, 42),
        (Model, 1),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    ..Spec::new(release, 155_577_786_957)
};

suite!("hy4", SPEC);
