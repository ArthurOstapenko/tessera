//! Host embedding lookup and weight streaming for DFlash.

use crate::dflash::Overlay;
use std::error::Error;
use tessera_bundle_core::names::{Rule, embed_slice};
use tessera_bundle_core::repack;
use tessera_bundle_core::{Overrides, Stream};
use tessera_checkpoint::{Offer, Slice, Stored};
use tessera_engine::dflash::Config;
use tessera_engine::{Graph, PathSeg, Pins, PleConfig, PleRowFormat, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Streamed drafter weights, cut per rank on load.
pub(crate) struct DraftWeights {
    pub(crate) graph: Graph,
    pub(crate) draft: Box<dyn Offer>,
    pub(crate) target: Box<dyn Offer>,
    pub(crate) rules: Vec<Rule>,
    pub(crate) pins: Pins,
    pub(crate) map: Option<fn(&[PathSeg], Weight) -> Weight>,
}

impl Stream for DraftWeights {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<()>,
    ) -> Result<()> {
        let combined = Overlay::new(self.draft.as_ref(), self.target.as_ref());
        repack::stream(
            &self.graph,
            &combined,
            &self.rules,
            &self.pins,
            shares,
            &mut |at, w| {
                let w = match self.map {
                    Some(f) => f(&self.graph.weights[at as usize].path, w),
                    None => w,
                };
                take(at, w)
            },
        )
    }
}

/// Host cache capacity in rows for DFlash token embeddings.
const DRAFT_EMBED_CACHE_ROWS: usize = 2048;

/// Resolves a direct `PleConfig` for `embed`, if eligible.
pub(crate) fn host_embed(
    config: &Config,
    overrides: &Overrides,
    user: &[Rule],
    offer: &dyn Offer,
    rules: &[Rule],
) -> Result<Option<PleConfig>> {
    if overrides.uses_device_embed()
        || !user.is_empty()
        || config.tied
        || (config.tiered_head.is_some() && config.bridge.is_some())
    {
        return Ok(None);
    }
    let want = [config.stack.vocab as usize, config.stack.hidden as usize];
    let slices = offer.slices();
    let Some(slice) = embed_slice(&slices, &[rules], want) else {
        return Ok(None);
    };
    let (want_dt, fmt, elem) = if slice.stored == Stored::BF16 {
        ("BF16", PleRowFormat::Bf16, 2u64)
    } else if slice.stored == Stored::F32 {
        ("F32", PleRowFormat::F32, 4u64)
    } else {
        return Ok(None);
    };
    let Some(sp) = offer.raw_span(&slice.name)? else {
        return Ok(None);
    };
    let need = (want[0] as u64)
        .checked_mul(want[1] as u64)
        .and_then(|n| n.checked_mul(elem));
    if sp.dtype != want_dt || sp.shape != want || need != Some(sp.bytes) {
        return Ok(None);
    }
    let mut cfg = PleConfig::direct(
        sp.path,
        sp.offset,
        fmt,
        want[0],
        want[1],
        DRAFT_EMBED_CACHE_ROWS,
    );
    cfg.tables[0].shards[0].file = sp.file;
    Ok(Some(cfg))
}

pub(crate) fn is_stacked_bridge(s: &Slice) -> bool {
    s.shape.len() == 3
        && (s.name.ends_with("early_read_weights") || s.name.ends_with("feature_write_weights"))
}

pub(crate) fn take_part<T: Copy>(data: &[T], index: usize, count: usize) -> Vec<T> {
    let chunk = data.len() / count;
    data[index * chunk..(index + 1) * chunk].to_vec()
}

fn has_index(name: &str) -> bool {
    name.split(['.', '_', '-'])
        .any(|p| p.parse::<usize>().is_ok())
}

pub(crate) fn is_embed_norm(name: &str) -> bool {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    (stem == "embed_norm" || stem.ends_with(".embed_norm")) && !has_index(name)
}

pub(crate) fn is_head(name: &str) -> bool {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    (name.contains("lm_head")
        || name.starts_with("output.")
        || stem == "unembed"
        || stem.ends_with(".unembed"))
        && !has_index(name)
}

pub(crate) fn is_embed(name: &str) -> bool {
    !is_head(name)
        && !is_embed_norm(name)
        && !name.contains("visual")
        && !name.contains("vision")
        && (name.contains("embed") || name.contains("embd") || name.contains("wte"))
        && !has_index(name)
}

/// Verifies a drafter's `target_vocab` override against `target_dir` and `draft_dir`.
pub(crate) fn resolve_target_vocab(
    target_dir: &std::path::Path,
    draft_dir: &std::path::Path,
    tv: &tessera_engine::dflash::TargetVocab,
) -> Result<std::path::PathBuf> {
    let hint = "refusing to load drafter against mismatched target vocab (drop --draft to serve the target model alone)";
    let Some((rel, base_path)) = tessera_checkpoint::exlr8::vocab_file(target_dir) else {
        return Err(format!(
            "target_vocab: target {} has no exlr8 vocabulary shard ({hint})",
            target_dir.display()
        )
        .into());
    };
    let sidecar = target_dir.join("hashes").join(format!("{rel}.sha256"));
    tessera_checkpoint::exlr8::verify_sha256(&base_path, &tv.base_sha256, Some(&sidecar))
        .map_err(|e| format!("target_vocab base check failed: {e} ({hint})"))?;
    let override_path = draft_dir.join(&tv.file);
    tessera_checkpoint::exlr8::verify_sha256(&override_path, &tv.sha256, None)
        .map_err(|e| format!("target_vocab override check failed: {e} ({hint})"))?;
    Ok(override_path)
}
