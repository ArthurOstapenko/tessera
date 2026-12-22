//! Standalone Nemotron-3-Diarization parity spec.

use tessera_models::nemotron_diar::{StandaloneConfig, program};
use tessera_parity::{Spec, suite};
use tessera_trace::Composite::{Attention, Mlp};
use tessera_trace::{Graph, Linear};

fn release() -> Graph {
    program::<Linear>(&StandaloneConfig::release(684))
}

const SPEC: Spec = Spec {
    name: "nemotron3_diarization",
    regions: &[(Attention, 31), (Mlp, 31)],
    ..Spec::new(release, 98_701_704)
};

suite!("nemotron3_diarization", SPEC);
