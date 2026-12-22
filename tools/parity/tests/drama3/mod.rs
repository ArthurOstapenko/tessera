//! Fish Audio Drama-3 (`fish_omni`) 40-layer hybrid GDN/GQA MoE backbone.

mod runner_test;

use tessera_models::drama3::{Config, program, stepper};
use tessera_models::shared::PlainExperts;
use tessera_parity::{Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Model, Moe, Named};
use tessera_trace::Graph;

stepped!(
    program::<PlainExperts>,
    stepper::<PlainExperts>,
    Config::small(),
    Config::drama3,
    (1, 1024),
    1024,
    DRIFT
);

const SPEC: Spec = Spec {
    name: "drama3",
    regions: &[
        (Attention, 10),
        (Moe, 40),
        (Layer, 40),
        (Model, 1),
        (Named, 30),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    ..Spec::new(release, 34_676_863_616)
};

suite!("drama3", SPEC);
