//! Model families, each registered with `arch!`.

pub(crate) mod decoder;
pub mod encoder;
pub mod ergo;
pub mod ernie55;
#[cfg(test)]
mod ernie55_test;
pub mod flux2;
pub(crate) mod gemma4;
pub mod glm53f;
pub mod hy4;
pub(crate) mod inkling2;
pub mod kimi_k31;
#[cfg(test)]
mod kimi_k31_test;
pub mod mla;
#[cfg(test)]
mod mla_test;
pub mod nemotron_parse;
pub mod qwen35;
pub(crate) mod qwen3_asr;
pub(crate) mod qwen3_vl;
pub mod qwen4_exp;
pub mod tagger;
pub mod vae;

use crate::Overrides;
use std::error::Error;
use std::path::{Path, PathBuf};
use tessera_checkpoint::Offer;

pub(crate) type VisionOffer = (Option<PathBuf>, Box<dyn Offer>);

/// Locates vision weights from `--vision-path`, `sidecars`, or `dir`.
pub(crate) fn vision_offer(
    dir: &Path,
    manifest: Option<&str>,
    overrides: &Overrides,
    sidecars: &[&str],
    sentinel: &str,
) -> Result<Option<VisionOffer>, Box<dyn Error + Send + Sync>> {
    let has = |o: &dyn Offer| o.slices().iter().any(|s| s.name == sentinel);
    if let Some(path) = overrides.vision_path() {
        let offer = tessera_checkpoint::open(path, None)?;
        if !has(offer.as_ref()) {
            return Err(format!("{}: missing {sentinel}", path.display()).into());
        }
        return Ok(Some((Some(path.to_path_buf()), offer)));
    }
    for rel in sidecars {
        let sidecar = dir.join(rel);
        if sidecar.is_file()
            && let Ok(offer) = tessera_checkpoint::open(&sidecar, None)
            && has(offer.as_ref())
        {
            return Ok(Some((Some(sidecar), offer)));
        }
    }
    if let Ok(offer) = tessera_checkpoint::open(dir, manifest)
        && has(offer.as_ref())
    {
        return Ok(Some((None, offer)));
    }
    Ok(None)
}

/// Loads vision tower weights and pins from a `DecoderVision` descriptor.
pub(crate) fn pull_vision(
    vis: &crate::DecoderVision,
    sidecars: &[&str],
    sentinel: &str,
    graph: tessera_engine::Graph,
    depth: u64,
    rules: &[crate::names::Rule],
) -> Result<(crate::LoadedVision, Box<dyn Offer>), Box<dyn Error + Send + Sync>> {
    let mut ov = Overrides::default();
    if let Some(p) = &vis.vision_path {
        ov.set_vision_path(p.clone());
    }
    let m = vis.manifest.as_deref();
    let (_, offer) = vision_offer(&vis.dir, m, &ov, sidecars, sentinel)?
        .ok_or("missing vision weights in checkpoint")?;
    let (raw, pins) = crate::pull_raw(&graph, offer.as_ref(), depth, &[rules], &|_| None)?;
    let weights = raw.into_iter().map(crate::Loaded::into_weight).collect();
    let loaded = crate::LoadedVision {
        graph,
        weights,
        pins,
        newline: None,
        pos_embed: None,
    };
    Ok((loaded, offer))
}

/// Where a decoder's vision tower lives and its prompt defaults.
pub(crate) struct Tower<'a> {
    pub kind: &'static str,
    pub sidecars: &'a [&'a str],
    pub sentinel: &'a str,
    pub pixels: (usize, usize),
    pub image_token: u32,
}

/// Describes a vision tower with `factor`-pixel merged blocks, if present.
pub(crate) fn vision_desc(
    ask: &crate::arch::Ask,
    t: &Tower,
    factor: usize,
    pos_grid: usize,
) -> Result<Option<crate::DecoderVision>, Box<dyn Error + Send + Sync>> {
    let (min_pixels, max_pixels) = qwen3_vl::pixel_bounds(ask.dir, t.pixels);
    let found = vision_offer(ask.dir, ask.manifest, ask.overrides, t.sidecars, t.sentinel)?;
    let Some((vision_path, _)) = found else {
        return Ok(None);
    };
    Ok(Some(crate::DecoderVision {
        kind: t.kind,
        dir: ask.dir.to_path_buf(),
        vision_path,
        manifest: ask.manifest.map(str::to_string),
        json: ask.json.to_string(),
        pos_grid,
        min_pixels,
        max_pixels,
        image_token: qwen3_vl::image_token_id_from(ask.json, t.image_token),
        max_merged: (max_pixels / (factor * factor).max(1)).max(1),
    }))
}

const KFLY_MELD_SIDECARS: [&str; 2] = ["dense/kfly-meld.safetensors", "kfly-meld.safetensors"];

pub(crate) type KflySidecar = (String, Vec<u64>, bool, Box<dyn tessera_checkpoint::Offer>);

pub(crate) fn read_kfly_sidecar(
    dir: &Path,
    default_taps: &str,
) -> Result<Option<KflySidecar>, Box<dyn Error + Send + Sync>> {
    use std::io::Read;
    for rel in KFLY_MELD_SIDECARS {
        let p = dir.join(rel);
        if !p.is_file() {
            continue;
        }
        let mut f = std::fs::File::open(&p)?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let mut hdr = vec![0u8; u64::from_le_bytes(len_buf) as usize];
        f.read_exact(&mut hdr)?;
        let v: serde_json::Value = serde_json::from_slice(&hdr)?;
        let meta = v
            .get("__metadata__")
            .ok_or("kfly-meld missing __metadata__")?;
        let mode = meta
            .get("mode")
            .and_then(|x| x.as_str())
            .ok_or("kfly-meld missing mode")?
            .to_string();
        let taps = meta
            .get("tap_layers")
            .and_then(|x| x.as_str())
            .unwrap_or(default_taps)
            .split(",")
            .filter_map(|s| s.trim().parse::<u64>().ok())
            .collect();
        let head_lock = meta.get("head_lock").and_then(|x| x.as_str()) == Some("true");
        return Ok(Some((
            mode,
            taps,
            head_lock,
            tessera_checkpoint::open(&p, None)?,
        )));
    }
    Ok(None)
}
