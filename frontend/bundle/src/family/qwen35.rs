//! A Qwen3.5 Hugging Face directory: its text model and weights.

use crate::arch::{Arch, Ask, Built, Spot, arch};
use crate::names::{Rule, repo};
use crate::parts::{Cut, Part, from_offer};
use crate::{Overrides, Stream, Weights, numbered, pins};
use std::error::Error;
use std::path::Path;
use tessera_checkpoint::Offer;
use tessera_engine::qwen35::{Config, program, stepper};
use tessera_engine::{Graph, Pins, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// The Hugging Face class of a Qwen3.5 directory.
const CLASS: &str = "Qwen3_5ForConditionalGeneration";

fn rules() -> Vec<Rule> {
    repo("qwen35").expect("the repository has Qwen3.5 rules")
}

fn step(_: &Arch, ask: &Ask) -> Result<Built> {
    if !ask.taps.is_empty() {
        return Err("qwen35 does not support step taps yet".into());
    }
    let mut c = config(ask.dir, ask.sizes, ask.overrides)?;
    c.stack.steps = ask.steps;
    let graph = stepper(&c);
    let (offer, rules) = (crate::offer(ask.dir, ask.manifest)?, rules());
    let pins = pins(&graph, &*offer, c.stack.layers, &[&rules])?;
    let text = Text {
        graph: graph.clone(),
        pins: pins.clone(),
        offer,
        rules,
    };
    Ok((graph, Weights::Streamed(Box::new(text)), pins))
}

fn forward(_: &Arch, ask: &Ask) -> Result<Built> {
    let text = open(ask.dir, ask.sizes, ask.overrides)?;
    let (graph, pins) = (text.graph.clone(), text.pins.clone());
    Ok((graph, Weights::Streamed(Box::new(text)), pins))
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let c = config(&cut.dir, cut.sized(256), cut.overrides)?;
    from_offer(
        stepper(&c),
        cut.dir.clone(),
        cut.manifest,
        c.stack.layers,
        rules(),
        cut.user.to_vec(),
        cut.json.to_string(),
    )
}

arch!(
    "qwen35",
    [Spot::Class(CLASS), Spot::Type("qwen3_5"), Spot::Type("qwen3_5_text")],
    rules: include_str!("../../names/qwen35.json"),
    step: step,
    forward: forward,
    part: part,
);

/// The text model's logits graph, its forms and its files.
pub struct Text {
    pub graph: Graph,
    pub pins: Pins,
    offer: Box<dyn Offer>,
    rules: Vec<Rule>,
}

impl Text {
    /// Each weight in graph order, one read at a time.
    pub fn each(&self, mut take: impl FnMut(u32, Weight) -> Result<()>) -> Result<()> {
        self.stream(&|_| None, &mut take)
    }
}

impl Stream for Text {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<()>,
    ) -> Result<()> {
        numbered(&self.graph, &*self.offer, &[&self.rules], shares, take)
    }
}

/// The text model in `dir`: `seqs` sequences of `context` rows.
pub fn open(dir: &Path, sizes: [u64; 2], overrides: &Overrides) -> Result<Text> {
    let c = config(dir, sizes, overrides)?;
    let graph = program(&c);
    let (offer, rules) = (crate::offer(dir, None)?, rules());
    let pins = pins(&graph, &*offer, c.stack.layers, &[&rules])?;
    Ok(Text {
        graph,
        pins,
        offer,
        rules,
    })
}

/// The text model `dir/config.json` describes.
pub fn config(dir: &Path, [seqs, context]: [u64; 2], overrides: &Overrides) -> Result<Config> {
    overrides.config(dir, |k| Config::read(k, seqs, context))
}
