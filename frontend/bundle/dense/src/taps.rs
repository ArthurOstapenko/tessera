//! A decoder's residual rows after chosen layers, as text features.

use crate::family::decoder::family;
use std::error::Error;
use std::path::Path;
use tessera_bundle_core::{Overrides, Stream, Weights, config, numbered, pins};
use tessera_checkpoint::Offer;
use tessera_engine::{Graph, Pins, Weight};
use tessera_tokenize::hf::Hf;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

struct TappedStream {
    graph: Graph,
    offer: Box<dyn Offer>,
}

impl Stream for TappedStream {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<()>,
    ) -> Result<()> {
        numbered(&self.graph, &*self.offer, &[], shares, take)
    }
}

pub struct Tapped {
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
    pub tokenizer: Hf,
    /// The id prompts are padded with.
    pub pad: u32,
}

/// The tokenizer config's pad token, as an id.
fn pad(dir: &Path, tokenizer: &Hf, overrides: &Overrides) -> Result<u32> {
    let text = overrides.merged("tokenizer_config.json", &dir.join("tokenizer_config.json"))?;
    let config: serde_json::Value = serde_json::from_str(&text)?;
    let token = config["pad_token"].as_str().ok_or("no pad token")?;
    Ok(tokenizer.id(token).ok_or("the pad token has no id")?)
}

/// The model in `dir`, cut after its deepest tap.
pub fn tapped(
    [dir, words]: [&Path; 2],
    [seqs, context]: [u64; 2],
    layers: &[u64],
    overrides: &Overrides,
) -> Result<Tapped> {
    let (arch, mut config) = config(dir, [seqs, context], overrides)?;
    let deepest = layers.iter().copied().max().ok_or("no layers to tap")?;
    if deepest > config.stack.layers {
        return Err(format!("layer {deepest} of {}", config.stack.layers).into());
    }
    config.stack.layers = deepest;
    let graph = (family(&arch)?.taps)(&config, layers);
    let offer = tessera_bundle_core::offer(dir, None)?;
    let pins = pins(&graph, &*offer, deepest, &[])?;
    let weights = Weights::Streamed(Box::new(TappedStream {
        graph: graph.clone(),
        offer,
    }));
    let tokenizer = Hf::open(&words.join("tokenizer.json"))?;
    Ok(Tapped {
        graph,
        weights,
        pins,
        pad: pad(words, &tokenizer, overrides)?,
        tokenizer,
    })
}
