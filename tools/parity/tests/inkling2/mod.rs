//! Inkling-2-Mini: a looped decoder with routed experts.

mod looped_test;

use tessera_models::Stack;
use tessera_models::inkling2::{Config, Plain, program, stepper};
use tessera_parity::{Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Model, Moe};
use tessera_trace::Graph;

/// Two unlooped layers, local and global, for fast rule sweeps.
fn compact() -> Config {
    Config {
        stack: Stack::sized([64, 16, 2, 4, 4, 16], 2, 16),
        global: vec![false, true],
        n_experts: 2,
        top_k: 2,
        loop_passes: 1,
        ..Config::small()
    }
}

stepped!(
    program::<Plain>,
    stepper::<Plain>,
    compact(),
    Config::mini,
    (1, 1024),
    1024,
    MLA_DRIFT
);

const SPEC: Spec = Spec {
    name: "inkling2",
    regions: &[(Attention, 48), (Moe, 48), (Model, 1)],
    stepper: Some(STEPPER),
    small: Some(small),
    ..Spec::new(release, 26_070_385_152)
};

suite!("inkling2", SPEC);
