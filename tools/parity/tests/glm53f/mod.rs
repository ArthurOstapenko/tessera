//! GLM-5.3-Flash parity suite.

mod composite_test;

use tessera_models::glm53f::{Config, Plain, program, stepper};
use tessera_parity::{Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe, Named};
use tessera_trace::Graph;

stepped!(
    program::<Plain>,
    stepper::<Plain>,
    Config::glm53f_small(),
    Config::glm53f,
    (4, 262_144),
    1024,
    MLA_DRIFT
);

const SPEC: Spec = Spec {
    name: "glm53f",
    regions: &[
        (Attention, 45),
        (Mlp, 3),
        (Moe, 42),
        (Layer, 45),
        (Model, 1),
        (Named, 102),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    ..Spec::new(release, 313_326_811_966)
};

suite!("glm53f", SPEC);
