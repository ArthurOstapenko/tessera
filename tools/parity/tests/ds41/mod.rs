//! DeepSeek-V4.1-Flash parity suite.

mod dspark_test;
mod guard_test;
mod vision_test;
mod yoco_test;

use tessera_models::ds41::{Config, Moe, program, stepper};
use tessera_parity::{Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Model, Moe as MoeRegion};
use tessera_trace::Graph;

stepped!(
    program::<Moe>,
    stepper::<Moe>,
    Config::ds41_small(),
    Config::ds41_flash,
    (1, 256),
    256,
    MLA_DRIFT
);

const SPEC: Spec = Spec {
    name: "ds41",
    regions: &[(Attention, 40), (MoeRegion, 40), (Model, 1)],
    stepper: Some(STEPPER),
    small: Some(small),
    ..Spec::new(release, 551_880_868_976)
};

suite!("ds41", SPEC);
