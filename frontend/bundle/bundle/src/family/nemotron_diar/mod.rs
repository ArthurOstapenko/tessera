//! Standalone Nemotron-3-Diarization (`Nemotron3DiarizationForAudioFrameClassification`).

mod offer;
mod runner;
#[cfg(test)]
mod runner_test;

pub use runner::{DiarError, DiarOutput, DiarStep, NemotronDiarRunner, NemotronDiarSession};
pub use tessera_engine::nemotron_diar::DiarStreamMode;

use offer::{DiarOffer, diar_rules};
use std::error::Error;
use tessera_bundle_core::arch::{Arch, Spot, parse_keys};
use tessera_bundle_core::parts::{Cut, Part};
use tessera_bundle_core::pull;
use tessera_engine::Linear;
use tessera_engine::nemotron_diar::{StandaloneConfig, program};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let [_, max_frames] = cut.sized(684);
    let cfg = parse_keys(cut.json, |k| StandaloneConfig::read(k, max_frames))?;
    let dir = cut.dir.clone();
    let manifest = cut.manifest.map(str::to_string);
    let layers = cfg.diar.encoder.layers;
    let rules = diar_rules(layers);
    Ok(Part::new(program::<Linear>(&cfg), move |g| {
        let base = tessera_bundle_core::offer(&dir, manifest.as_deref())?;
        let offer = DiarOffer::wrap(base.as_ref());
        pull(g, &offer, layers, &[&rules])
    }))
}

tessera_bundle_core::arch!(
    "nemotron3_diarization",
    [
        Spot::Class("Nemotron3DiarizationForAudioFrameClassification"),
        Spot::Type("nemotron3_diarization"),
    ],
    part: part,
);
