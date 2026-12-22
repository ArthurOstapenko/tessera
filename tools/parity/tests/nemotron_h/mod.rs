//! Nemotron-3.5-Transcribe 30B-A4B (Nemotron-H 52-layer hybrid backbone).

use tessera_models::nemotron_h::{Config, program, stepper};
use tessera_parity::{Spec, Stepper, stepped, suite};
use tessera_trace::Composite::{Attention, Layer, Model, Moe};
use tessera_trace::Graph;

stepped!(
    program,
    stepper,
    Config::small(),
    Config::nemotron3_5_transcribe,
    (1, 1024),
    1024,
    DRIFT
);

const SPEC: Spec = Spec {
    name: "nemotron_h",
    regions: &[(Attention, 6), (Moe, 23), (Layer, 52), (Model, 1)],
    stepper: Some(STEPPER),
    small: Some(small),
    ..Spec::new(release, 31_577_940_288)
};

suite!("nemotron_h", SPEC);
