//! A Gemma 4 Hugging Face directory as a step graph.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Arch, Ask, Built, Spot};
use tessera_bundle_core::family::host_embed_named;
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::parts::{Cut, Part, from_offer};
use tessera_bundle_core::{Overrides, Weights, held};
use tessera_engine::gemma4::{Config, stepper, stepper_host_ple};
use tessera_engine::{Linear, PleConfig};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const PLE_STEMS: &[&str] = &[
    "model.language_model.embed_tokens_per_layer",
    "model.embed_tokens_per_layer",
    "embed_tokens_per_layer",
];

fn host_ple(
    dir: &Path,
    manifest: Option<&str>,
    user: &[Rule],
    overrides: &Overrides,
    c: &Config,
) -> Result<Option<PleConfig>> {
    if c.per_layer == 0 || overrides.uses_device_embed() {
        return Ok(None);
    }
    let want = [
        c.stack.vocab as usize,
        (c.stack.layers * c.per_layer) as usize,
    ];
    host_embed_named(dir, manifest, user, PLE_STEMS, Some(want))
}

fn step(arch: &Arch, ask: &Ask) -> Result<Built> {
    if !ask.taps.is_empty() {
        return Err("gemma4 does not support step taps yet".into());
    }
    let [slots, context] = ask.sizes;
    let mut c = (ask.overrides).config(ask.dir, |k| Config::read(k, slots, context))?;
    c.stack.steps = ask.steps;
    let graph = match host_ple(ask.dir, ask.manifest, ask.user, ask.overrides, &c)? {
        Some(_) => stepper_host_ple::<Linear>(&c),
        None => stepper::<Linear>(&c),
    };
    held(ask, graph, c.stack.layers, &arch.rules())
}

fn ple(ask: &Ask, _: &Weights) -> Result<Option<PleConfig>> {
    let [slots, context] = ask.sizes;
    let c = (ask.overrides).config(ask.dir, |k| Config::read(k, slots, context))?;
    host_ple(ask.dir, ask.manifest, ask.user, ask.overrides, &c)
}

fn part(arch: &Arch, cut: &Cut) -> Result<Part> {
    let [slots, context] = cut.sized(256);
    let c = (cut.overrides).config(&cut.dir, |k| Config::read(k, slots, context))?;
    let graph = match host_ple(&cut.dir, cut.manifest, &[], cut.overrides, &c)? {
        Some(_) => stepper_host_ple::<Linear>(&c),
        None => stepper::<Linear>(&c),
    };
    from_offer(
        graph,
        cut.dir.clone(),
        cut.manifest,
        c.stack.layers,
        arch.rules(),
        cut.user.to_vec(),
        cut.json.to_string(),
    )
}

const GEMMA4_REFS: &[&str] = &[include_str!("../../templates/gemma4.txt")];

tessera_bundle_core::arch!(
    "gemma4",
    [Spot::Type("gemma4"), Spot::Type("gemma4_unified")],
    rules: include_str!("../../names/gemma4.json"),
    templates: GEMMA4_REFS,
    step: step,
    part: part,
    ple: ple,
);
