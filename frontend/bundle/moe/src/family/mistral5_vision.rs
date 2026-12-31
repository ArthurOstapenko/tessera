//! Mistral 5 Pixtral vision tower detection, rules, and weight loading.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Ask, parse_keys, push_rules};
use tessera_bundle_core::family::{host_embed_named, pull_vision, vision_offer};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::{DecoderVision, LoadedVision, Overrides};
use tessera_checkpoint::Offer;
use tessera_engine::mistral5::vision::{VisionConfig, vision_program};
use tessera_engine::{Linear, PleStore};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub(crate) const VISION_SENTINEL: &str = "vision_encoder.patch_conv.weight";
pub(crate) const VISION_SIDECARS: [&str; 2] = [
    "dense/exlr8-extra-vision.safetensors",
    "exlr8-extra-vision.safetensors",
];
const EMBED_STEMS: [&str; 2] = ["mm_embeddings.tok_embeddings", "tok_embeddings"];

/// Whether `dir` has a Mistral 5 `vision_encoder` config and weights.
pub(crate) fn has_vision(
    dir: &Path,
    json: &str,
    manifest: Option<&str>,
    overrides: &Overrides,
) -> Result<bool> {
    Ok(parse_keys(json, |k| VisionConfig::read(k, 0))?.is_some()
        && vision_offer(dir, manifest, overrides, &VISION_SIDECARS, VISION_SENTINEL)?.is_some())
}

/// Describes the Mistral 5 vision tower when present.
pub(crate) fn vision(ask: &Ask) -> Result<Option<DecoderVision>> {
    let Some(vcfg) = parse_keys(ask.json, |k| VisionConfig::read(k, 0))? else {
        return Ok(None);
    };
    let found = vision_offer(
        ask.dir,
        ask.manifest,
        ask.overrides,
        &VISION_SIDECARS,
        VISION_SENTINEL,
    )?;
    let Some((vision_path, _)) = found else {
        return Ok(None);
    };
    let default_max = vcfg.default_max_merged() as usize;
    let max_merged = match ask.overrides.vision_max_tokens() {
        Some(0) => return Err("--vision-max-tokens must be >= 1".into()),
        Some(cap) => cap,
        None => default_max,
    };
    let factor = (vcfg.patch_size * vcfg.merge_size) as usize;
    let max_side = vcfg.max_image_size as usize;
    Ok(Some(DecoderVision {
        kind: "mistral5",
        dir: ask.dir.to_path_buf(),
        vision_path,
        manifest: ask.manifest.map(str::to_string),
        json: ask.json.to_string(),
        pos_grid: 0,
        min_pixels: factor * factor,
        max_pixels: max_merged * factor * factor,
        image_token: vcfg.image_token,
        max_merged,
        max_hw: Some([max_side, max_side]),
    }))
}

/// Maps traced Pixtral vision weights to checkpoint tensor names.
pub(crate) fn vision_rules(c: &VisionConfig) -> Vec<Rule> {
    let mut rules = vec![
        ("patch_conv".into(), "vision_encoder.patch_conv".into()),
        ("ln_pre".into(), "vision_encoder.ln_pre".into()),
    ];
    const BLK: &str = concat!(
        "attn_norm=attention_norm ",
        "wq=attention.wq wk=attention.wk wv=attention.wv wo=attention.wo ",
        "ffn_norm=ffn_norm ",
        "w1=feed_forward.w1 w2=feed_forward.w2 w3=feed_forward.w3",
    );
    for l in 0..c.depth {
        push_rules(
            &mut rules,
            &format!("layers.{l}"),
            &format!("vision_encoder.transformer.layers.{l}"),
            BLK,
        );
    }
    if c.pre_projector_norm {
        rules.push(("pre_projector_norm".into(), "pre_mm_projector_norm".into()));
    }
    if c.merge_size > 1 {
        rules.push(("patch_merger".into(), "patch_merger.merging_layer".into()));
    }
    rules.push(("adapter_in".into(), "vision_language_adapter.w_in".into()));
    if c.adapter_bias {
        rules.push((
            "adapter_in_bias".into(),
            "vision_language_adapter.w_in.bias".into(),
        ));
    }
    rules.push(("adapter_out".into(), "vision_language_adapter.w_out".into()));
    if c.adapter_bias {
        rules.push((
            "adapter_out_bias".into(),
            "vision_language_adapter.w_out.bias".into(),
        ));
    }
    rules
}

fn try_embed_rows(
    offer: &dyn Offer,
    break_id: usize,
    end_id: usize,
    want: usize,
) -> Option<[Vec<f32>; 2]> {
    for stem in EMBED_STEMS {
        let name = format!("{stem}.weight");
        let Ok(brk) = offer.float_rows(&name, (break_id, 1)) else {
            continue;
        };
        let Ok(end) = offer.float_rows(&name, (end_id, 1)) else {
            continue;
        };
        if brk.len() == want && end.len() == want {
            return Some([brk, end]);
        }
    }
    None
}

/// Reads `[IMG_BREAK]` and `[IMG_END]` rows from the token embedding table.
fn read_delimiters(
    vis: &DecoderVision,
    offer: &dyn Offer,
    break_id: u32,
    end_id: u32,
    want: usize,
) -> Result<[Vec<f32>; 2]> {
    let (bi, ei) = (break_id as usize, end_id as usize);
    if let Some(pair) = try_embed_rows(offer, bi, ei, want) {
        return Ok(pair);
    }
    if let Ok(main) = tessera_bundle_core::offer(&vis.dir, vis.manifest.as_deref())
        && let Some(pair) = try_embed_rows(main.as_ref(), bi, ei, want)
    {
        return Ok(pair);
    }
    if let Some(ple_cfg) =
        host_embed_named(&vis.dir, vis.manifest.as_deref(), &[], &EMBED_STEMS, None)?
    {
        let mut store = PleStore::open(ple_cfg)?;
        let rows = store.fill_tokens(&[break_id, end_id], 2)?;
        let floats = rows.floats()?;
        if floats.len() == 2 * want {
            return Ok([floats[..want].to_vec(), floats[want..].to_vec()]);
        }
    }
    Err(format!(
        "missing tok_embeddings rows ({break_id}, {end_id}) of width {want} for mistral5 vision"
    )
    .into())
}

tessera_bundle_core::vision!("mistral5", load_vision);

/// Loads Mistral 5 Pixtral vision weights and `[IMG_BREAK]`/`[IMG_END]` embeddings.
pub(crate) fn load_vision(vis: &DecoderVision) -> Result<LoadedVision> {
    let vcfg = parse_keys(&vis.json, |k| VisionConfig::read(k, vis.max_merged as u64))?
        .ok_or("missing vision_encoder in params.json")?;
    let rules = vision_rules(&vcfg);
    let (mut loaded, offer) = pull_vision(
        vis,
        &VISION_SIDECARS,
        VISION_SENTINEL,
        vision_program::<Linear>(&vcfg),
        vcfg.depth,
        &rules,
    )?;
    let [brk, end] = read_delimiters(
        vis,
        offer.as_ref(),
        vcfg.image_break_token,
        vcfg.image_end_token,
        vcfg.out_hidden as usize,
    )?;
    (loaded.newline, loaded.pos_embed) = (Some(brk), Some(end));
    Ok(loaded)
}
