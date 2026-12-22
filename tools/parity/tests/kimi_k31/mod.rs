//! Kimi-K3.1-Pro parity suite.

mod composite_test;
mod extra_test;

use tessera_models::kimi_k31::{Config, RotatedMoe, program, stepper};
use tessera_parity::{Spec, Stepper, source, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe, Named};
use tessera_trace::Graph;

stepped!(
    program::<RotatedMoe>,
    stepper::<RotatedMoe>,
    Config::kimi_k31_small(),
    Config::kimi_k31,
    (4, 1024),
    1024,
    MLA_DRIFT
);

/// The small step graph with an uncapped SiTU up.
fn plain() -> Graph {
    let mut c = Config::kimi_k31_small();
    c.situ_linear_beta = 0.0;
    stepper::<RotatedMoe>(&c)
}

source!("kimi_k31_plain", plain);

const SPEC: Spec = Spec {
    name: "kimi_k31",
    regions: &[
        (Attention, 93),
        (Mlp, 1),
        (Moe, 92),
        (Named, 300),
        (Layer, 93),
        (Model, 1),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    ..Spec::new(release, 2_781_309_663_840)
};

suite!("kimi_k31", SPEC);
