//! Silero VAD v5 graph parity specification.

mod runner_test;

use tessera_models::silero_vad::{Config, program};
use tessera_parity::{Spec, suite};
use tessera_trace::Graph;

fn release() -> Graph {
    program(&Config::release())
}

const SPEC: Spec = Spec {
    name: "silero_vad",
    ..Spec::new(release, 309_633)
};

suite!("silero_vad", SPEC);
