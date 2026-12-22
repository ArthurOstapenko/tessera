//! Ling (`bailing_hybrid`) parity suite.

use tessera_models::bailing::{Config, Moe, program, stepper};
use tessera_parity::{Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe as MoeRegion, Named};
use tessera_trace::Graph;

stepped!(
    program::<Moe>,
    stepper::<Moe>,
    Config::small(),
    Config::ling32_flash,
    (4, 262_144),
    1024,
    MLA_DRIFT
);

const SPEC: Spec = Spec {
    name: "bailing",
    regions: &[
        (Attention, 72),
        (Mlp, 4),
        (MoeRegion, 68),
        (Layer, 72),
        (Model, 1),
        (Named, 126),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    ..Spec::new(release, 563_946_483_520)
};

suite!("bailing", SPEC);
