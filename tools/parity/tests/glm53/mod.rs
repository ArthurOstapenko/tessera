//! GLM-5.3.

mod module_test;
mod regions_test;
mod shard_test;
mod whole_test;

use tessera_models::mla::{Config, RotatedMoe, program, stepper};
use tessera_parity::{Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe};
use tessera_trace::Graph;

stepped!(
    program::<RotatedMoe>,
    stepper::<RotatedMoe>,
    Config::glm53_small(),
    Config::glm53,
    (8, 425_984),
    1024,
    MLA_DRIFT
);

const SPEC: Spec = Spec {
    name: "glm53",
    regions: &[
        (Attention, 78),
        (Mlp, 3),
        (Moe, 75),
        (Layer, 78),
        (Model, 1),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    ..Spec::new(release, 743_849_800_704)
};

suite!("glm53", SPEC);
