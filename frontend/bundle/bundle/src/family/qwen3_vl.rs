//! Qwen3-VL bundle loader: embedder, taps, stepper, and Magic Prompt.

use std::collections::HashSet;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_bundle_core::arch::{
    Arch, Ask, Built, Embeds, Encoder, Shape, Spot, Vision, parse_keys,
};
use tessera_bundle_core::family::{pixel_bounds, vision_offer};
use tessera_bundle_core::names::{Rule, repo};
use tessera_bundle_core::repack::{self, Repack};
use tessera_bundle_core::{
    Bundle, DecoderVision, Loaded, LoadedVision, Overrides, Weights, dressed, prepare_bundle,
    pull_raw, streamed,
};
use tessera_bundle_dense::family::qwen35::{VISION_PATCH, VISION_SIDECARS};
use tessera_checkpoint::{Error as CpError, Offer, Slice};
use tessera_engine::qwen3_vl::{
    Config, VisionConfig, text_program, text_stepper, text_taps_program, vision_program,
    vision_stacked_program,
};
use tessera_engine::{Filed, Graph, Linear, MoeShard, Parts, PathSeg, Pins, Steps};
use tessera_overlay::{OverlayOffer, OverlaySpec};
use tessera_tokenize::hf::Hf;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const DEFAULT_MIN_PIXELS: usize = 4_096;
const DEFAULT_MAX_PIXELS: usize = 1_310_720;
pub const CHAT_MIN_PIXELS: usize = 65_536;
const CHAT_MAX_PIXELS: usize = 16_777_216;
const MAX_MERGED: u64 = 4_096;
const BARE_VISION_PATCH: &str = "visual.patch_embed.proj.weight";

/// Combines a primary checkpoint offer with an extra tensor file.
struct CombinedOffer {
    primary: Box<dyn Offer>,
    extra: Box<dyn Offer>,
    extra_names: HashSet<String>,
    slices: Vec<Slice>,
}

impl CombinedOffer {
    fn new(primary: Box<dyn Offer>, extra: Box<dyn Offer>) -> Self {
        let extra_slices = extra.slices();
        let extra_names: HashSet<String> = extra_slices.iter().map(|s| s.name.clone()).collect();
        let mut slices: Vec<Slice> = primary
            .slices()
            .into_iter()
            .filter(|s| !extra_names.contains(&s.name))
            .collect();
        slices.extend(extra_slices);
        Self {
            primary,
            extra,
            extra_names,
            slices,
        }
    }

    fn pick(&self, name: &str) -> &dyn Offer {
        if self.extra_names.contains(name) {
            self.extra.as_ref()
        } else {
            self.primary.as_ref()
        }
    }
}

impl Offer for CombinedOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.pick(name).mixed_widths(name)
    }

    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, CpError> {
        self.pick(name).floats(name)
    }

    fn float_rows(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<f32>, CpError> {
        self.pick(name).float_rows(name, rows)
    }

    fn packed(&self, name: &str) -> std::result::Result<Vec<u8>, CpError> {
        self.pick(name).packed(name)
    }

    fn i64s(&self, name: &str) -> std::result::Result<Vec<i64>, CpError> {
        self.pick(name).i64s(name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        self.pick(name).filed(name)
    }

    fn packed_rows(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CpError> {
        self.pick(name).packed_rows(name, rows)
    }

    fn packed_share(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CpError> {
        self.pick(name).packed_share(name, rows)
    }

    fn packed_axis(
        &self,
        name: &str,
        axis: u32,
        range: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CpError> {
        self.pick(name).packed_axis(name, axis, range)
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> std::result::Result<Vec<u8>, CpError> {
        self.pick(name).packed_axes(name, axis0, inner)
    }

    fn max_readers(&self) -> usize {
        self.primary.max_readers()
    }
    fn notes(&self) -> Vec<String> {
        self.primary.notes()
    }
    fn origin(&self) -> Option<String> {
        self.primary.origin()
    }
}

/// Adapts Qwen3-VL rules for checkpoints stored without `model.` prefix.
pub fn rules_for(slices: &[Slice]) -> Vec<Rule> {
    let base = repo("qwen3_vl").unwrap_or_default();
    let has_prefixed = slices.iter().any(|s| {
        s.name.starts_with("model.language_model.") || s.name.starts_with("model.visual.")
    });
    let has_bare = slices
        .iter()
        .any(|s| s.name.starts_with("language_model.") || s.name.starts_with("visual."));
    if has_prefixed || !has_bare {
        return base;
    }
    base.into_iter()
        .map(|(k, v)| (k, v.strip_prefix("model.").unwrap_or(&v).to_string()))
        .collect()
}

fn find_vision(ask: &Ask) -> Result<Option<DecoderVision>> {
    let Some(vcfg) = parse_keys(ask.json, |k| VisionConfig::read(k, MAX_MERGED))? else {
        return Ok(None);
    };
    let found = vision_offer(
        ask.dir,
        ask.manifest,
        ask.overrides,
        &VISION_SIDECARS,
        VISION_PATCH,
    )?
    .or(vision_offer(
        ask.dir,
        ask.manifest,
        ask.overrides,
        &VISION_SIDECARS,
        BARE_VISION_PATCH,
    )?);
    let Some((vision_path, _)) = found else {
        return Ok(None);
    };
    let factor = (vcfg.patch_size * vcfg.merge_size) as usize;
    let (min_pixels, max_pixels, max_merged) = chat_pixels(ask.dir, factor);
    Ok(Some(DecoderVision {
        kind: "qwen3_vl",
        dir: ask.dir.to_path_buf(),
        vision_path,
        manifest: ask.manifest.map(str::to_string),
        json: ask.json.to_string(),
        pos_grid: vcfg.pos_grid() as usize,
        min_pixels,
        max_pixels,
        image_token: vcfg.image_token,
        max_merged,
        max_hw: None,
    }))
}

/// Chat pixel bounds and merged tokens for `factor`-pixel merged patches.
pub(crate) fn chat_pixels(dir: &Path, factor: usize) -> (usize, usize, usize) {
    let (min_pixels, max_pixels) = pixel_bounds(dir, (CHAT_MIN_PIXELS, CHAT_MAX_PIXELS));
    let area = (factor * factor).max(1);
    let max_merged = (max_pixels / area).clamp(1, MAX_MERGED as usize);
    // Big photos shrink to the merged cap, as `magic_vlm` does.
    (min_pixels, max_pixels.min(max_merged * area), max_merged)
}

tessera_bundle_core::vision!("qwen3_vl", load_vision);

/// Loads stacked Qwen3-VL vision weights with DeepStack for chat.
fn load_vision(vis: &DecoderVision) -> Result<LoadedVision> {
    let vcfg = parse_keys(&vis.json, |k| VisionConfig::read(k, vis.max_merged as u64))?
        .ok_or("missing vision_config in config.json")?;
    let graph = vision_stacked_program::<Linear>(&vcfg);
    let mut ov = Overrides::default();
    if let Some(p) = &vis.vision_path {
        ov.set_vision_path(p.clone());
    }
    let m = vis.manifest.as_deref();
    let (_, offer) = vision_offer(&vis.dir, m, &ov, &VISION_SIDECARS, VISION_PATCH)?
        .or(vision_offer(
            &vis.dir,
            m,
            &ov,
            &VISION_SIDECARS,
            BARE_VISION_PATCH,
        )?)
        .ok_or("missing Qwen3-VL vision weights in checkpoint")?;
    let rules = rules_for(&offer.slices());
    let (raw, pins) = pull_raw(&graph, offer.as_ref(), vcfg.depth, &[&rules], &|_| None)?;
    let weights = raw.into_iter().map(Loaded::into_weight).collect();
    Ok(LoadedVision {
        graph,
        weights,
        pins,
        newline: None,
        pos_embed: None,
    })
}

fn step(_: &Arch, ask: &Ask) -> Result<Built> {
    let cfg = parse_keys(ask.json, |k| {
        Config::read(k, ask.sizes[0], ask.sizes[1], MAX_MERGED)
    })?;
    let multimodal = find_vision(ask)?.is_some();
    let masked = ask.steps == Steps::Masked;
    let graph = text_stepper::<Linear>(&cfg.text, ask.sizes, masked, multimodal);
    let offer = tessera_bundle_core::offer(ask.dir, ask.manifest)?;
    let mut rules = rules_for(&offer.slices());
    rules.extend_from_slice(ask.user);
    streamed(graph, offer, cfg.text.layers, rules)
}

tessera_bundle_core::arch!(
    "qwen3_vl",
    [Spot::Type("qwen3_vl"), Spot::Class("Qwen3VLForConditionalGeneration")],
    rules: include_str!("../../names/qwen3_vl.json"),
    step: step,
    vision: find_vision,
    embed: Embeds {
        shape: Shape {
            max_tokens: 32_768,
            seqs: 256,
            rows: 16_384,
        },
        open: encoder,
    },
);

/// Loads the Qwen3-VL text backbone and vision tower from `dir`.
fn encoder(
    dir: &Path,
    [seqs, max_tokens]: [u64; 2],
    _: bool,
    manifest: Option<&str>,
    overrides: &Overrides,
) -> Result<Encoder> {
    let max_rows = match overrides.embed_shape() {
        Some(s) => s.rows.max(s.max_tokens) as u64,
        None => max_tokens.max(16_384),
    };
    let cfg = overrides.config(dir, |k| Config::read(k, seqs, max_rows, MAX_MERGED))?;
    let (min_pixels, max_pixels) = pixel_bounds(dir, (DEFAULT_MIN_PIXELS, DEFAULT_MAX_PIXELS));
    let text_graph = text_program::<Linear>(&cfg.text);
    let vis_graph = vision_program::<Linear>(&cfg.vision);
    let offer = tessera_bundle_core::offer(dir, manifest)?;
    let rules = rules_for(&offer.slices());
    let tok_path = dir.join("tokenizer.json");
    let scopes = tessera_engine::sizer::Scopes::current();
    let (text_res, vis_res, tok_res) = std::thread::scope(|scope| {
        let t_tok = scope.spawn(|| Hf::open(&tok_path));
        let t_vis = scope.spawn(|| {
            scopes.clone().run(|| {
                pull_raw(
                    &vis_graph,
                    offer.as_ref(),
                    cfg.vision.depth,
                    &[&rules],
                    &|_| None,
                )
            })
        });
        let text_res = pull_raw(
            &text_graph,
            offer.as_ref(),
            cfg.text.layers,
            &[&rules],
            &|_| None,
        );
        let vis_res = t_vis.join().expect("vision weights");
        let tok_res = t_tok.join().expect("tokenizer");
        (text_res, vis_res, tok_res)
    });
    let (raw_text, pins) = text_res?;
    let (raw_vis, vis_pins) = vis_res?;
    let weights = raw_text.into_iter().map(Loaded::into_weight).collect();
    let vis_weights = raw_vis.into_iter().map(Loaded::into_weight).collect();
    let tokenizer = tok_res?;
    Ok(Encoder {
        graph: text_graph,
        weights,
        pins,
        tokenizer,
        vision: Some(Vision {
            graph: vis_graph,
            weights: vis_weights,
            pins: vis_pins,
            pos_grid: cfg.vision.pos_grid() as usize,
            min_pixels,
            max_pixels,
            image_token: cfg.vision.image_token,
            deepstack: cfg.vision.deepstack_indexes.len(),
            max_merged: MAX_MERGED as usize,
        }),
        hidden: cfg.text.hidden as usize,
    })
}

/// Multi-layer text-only tap encoder graph and weights.
pub struct TextTaps {
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
    pub hidden: usize,
}

fn pick_taps_repack(form: Option<&str>) -> Result<Option<Repack>> {
    match form {
        None | Some("bf16") => Ok(None),
        Some("mxint8") => Ok(Some(
            Repack::body("mxint8").ok_or("mxint8 weight form unavailable")?,
        )),
        Some("mxfp8") => Ok(Some(
            Repack::body("mxfp8").ok_or("mxfp8 weight form unavailable")?,
        )),
        Some("int4_g32") => Ok(Some(
            Repack::int4_g32().ok_or("int4_g32 weight form unavailable")?,
        )),
        Some(other) => Err(format!("unsupported text encoder dtype `{other}`").into()),
    }
}

/// Loads text-only Qwen3-VL tapping 0-indexed `taps` layers.
pub(crate) fn text_taps(
    dir: &Path,
    max_rows: u64,
    taps: &[u64],
    weight_dtype: Option<&str>,
    overrides: &Overrides,
) -> Result<TextTaps> {
    let cfg = overrides.config(dir, |k| Config::read(k, 1, max_rows, 1))?;
    let Some(last) = taps.iter().copied().max() else {
        return Err("Qwen3-VL text encoder requires at least one tap".into());
    };
    if last >= cfg.text.layers {
        return Err(format!(
            "Qwen3-VL tap {last} outside {} text layers",
            cfg.text.layers
        )
        .into());
    }
    let graph = text_taps_program::<Linear>(&cfg.text, taps);
    let offer = tessera_bundle_core::offer(dir, None)?;
    let rules = rules_for(&offer.slices());
    let layers = last + 1;
    let Some(target) = pick_taps_repack(weight_dtype)? else {
        let (graph, weights, pins) = streamed(graph, offer, layers, rules)?;
        return Ok(TextTaps {
            graph,
            weights,
            pins,
            hidden: cfg.text.hidden as usize,
        });
    };
    let pins = repack::pins(&graph, offer.as_ref(), layers, &[&rules], |path, _| {
        let is_embed = matches!(path, [PathSeg::Field(f)] if f == "embed");
        (!is_embed).then_some(target)
    })?;
    let stream = repack::Streamed::new(graph.clone(), offer, rules, pins.clone());
    Ok(TextTaps {
        graph,
        weights: Weights::Streamed(Box::new(stream)),
        pins,
        hidden: cfg.text.hidden as usize,
    })
}

/// LoRA-merged Qwen3-VL multimodal bundle for Magic Prompt.
pub struct MagicVlm {
    pub bundle: Bundle,
    pub vision_desc: DecoderVision,
}

/// Loads LoRA-merged Qwen3-VL vision weights in BF16.
pub fn load_magic_vision(vis: &DecoderVision, lora_dir: &Path) -> Result<LoadedVision> {
    let vcfg = parse_keys(&vis.json, |k| VisionConfig::read(k, vis.max_merged as u64))?
        .ok_or("missing vision_config in config.json")?;
    let graph = vision_stacked_program::<Linear>(&vcfg);
    let base = tessera_bundle_core::offer(&vis.dir, None)?;
    let spec = OverlaySpec::new(lora_dir, 1.0);
    let merged: Box<dyn Offer> = Box::new(OverlayOffer::open(base, &[spec])?);
    let rules = rules_for(&merged.slices());
    let (raw, pins) = pull_raw(&graph, merged.as_ref(), vcfg.depth, &[&rules], &|_| None)?;
    let weights = raw.into_iter().map(Loaded::into_weight).collect();
    Ok(LoadedVision {
        graph,
        weights,
        pins,
        newline: None,
        pos_embed: None,
    })
}

/// Repack forms for the body and `lm_head`. None keeps BF16.
pub(crate) fn magic_forms<'a>(
    weight: Option<&'a str>,
    head: Option<&'a str>,
) -> (Option<&'a str>, Option<&'a str>) {
    let body = weight.filter(|d| *d != "bf16");
    // Without a head form, the head takes the body form.
    let head = head.filter(|d| body.is_some() || *d != "bf16");
    (body, head)
}

/// Refuses forms `magic_vlm` cannot use. Errors name `flags`.
pub fn check_magic_forms(weight: &str, head: &str, flags: [&str; 2]) -> Result<()> {
    let (body, head) = magic_forms(Some(weight), Some(head));
    repack::check_forms(body, head, flags)
}

/// Loads Qwen3-VL with merged `lora_dir` (text and `lm_head`).
pub fn magic_vlm(
    text_dir: &Path,
    lora_dir: &Path,
    sizes: [u64; 2],
    weight_dtype: Option<&str>,
    head_dtype: Option<&str>,
    masked: bool,
    overrides: &Overrides,
) -> Result<MagicVlm> {
    let json = overrides.merged("config.json", &text_dir.join("config.json"))?;
    let cfg = parse_keys(&json, |k| Config::read(k, sizes[0], sizes[1], MAX_MERGED))?;
    let base = tessera_bundle_core::offer(text_dir, None)?;
    let lm_head_path = lora_dir.join("lm_head.safetensors");
    let combined: Box<dyn Offer> = if lm_head_path.is_file() {
        let extra = tessera_checkpoint::open(&lm_head_path, None)?;
        Box::new(CombinedOffer::new(base, extra))
    } else {
        base
    };
    let spec = OverlaySpec::new(lora_dir, 1.0);
    let merged: Box<dyn Offer> = Box::new(OverlayOffer::open(combined, &[spec])?);
    let rules = rules_for(&merged.slices());

    let text_graph = text_stepper::<Linear>(&cfg.text, sizes, masked, true);
    let built = streamed(text_graph, merged, cfg.text.layers, rules)?;
    let factor = (cfg.vision.patch_size * cfg.vision.merge_size) as usize;
    let max_pixels = (MAX_MERGED as usize) * factor * factor;
    let vision_desc = DecoderVision {
        kind: "qwen3_vl",
        dir: text_dir.to_path_buf(),
        vision_path: None,
        manifest: None,
        json: json.clone(),
        pos_grid: cfg.vision.pos_grid() as usize,
        min_pixels: CHAT_MIN_PIXELS,
        max_pixels,
        image_token: cfg.vision.image_token,
        max_merged: MAX_MERGED as usize,
        max_hw: None,
    };
    let raw_bundle = dressed(
        lora_dir,
        built,
        Some(json),
        None,
        Some(vision_desc.clone()),
        None,
        overrides,
    )?;
    let (w_dt, h_dt) = magic_forms(weight_dtype, head_dtype);
    let bundle = prepare_bundle(
        raw_bundle,
        Vec::new(),
        w_dt,
        h_dt,
        &Parts::even(1),
        MoeShard::Ep,
    )?;
    Ok(MagicVlm {
        bundle,
        vision_desc,
    })
}
