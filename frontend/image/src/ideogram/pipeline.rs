//! End-to-end Ideogram 4.6 dev text-to-image and image-to-image pipeline.

use crate::ideogram::magic::mode::{LORA_SUBFOLDER, has_adapter, open_engine};
use crate::ideogram::magic::{Expansion, MagicEngine, lowest_terms_aspect};
use crate::ideogram::overlap::pipelined;
use crate::ideogram::safety::{HiveKeys, screen_image, screen_prompt};
use crate::ideogram::schedule::{
    AE_SCALE_FACTOR, LogitNormalSchedule, MAX_REF_TOKENS, MAX_TEXT_TOKENS, PIXELS_PER_OUTPUT_TOKEN,
    QWEN3_VL_TAPS, TURBO_ALPHA, TURBO_MU, TURBO_STD, TURBO_STEPS, check_references, resolve_sizes,
    snap_reference_size,
};
use crate::ideogram::step::{
    StepConds, compute_adaln_mods, decode_gray_mask, pack_step_meta, project_cond,
    rgb_image_to_rgba, run_step,
};
use crate::ideogram::vae::{Lru, VaeDecoder, VaeEncoder};
use crate::ideogram::verifier::CaptionVerifier;
use crate::snapback::GrayMask;
use crate::snapback::{SnapbackParams, diff_snapback};
use std::path::{Path, PathBuf};
use tessera_bundle::Overrides;
use tessera_bundle::family::ideogram46::transformer;
use tessera_bundle::family::qwen3_vl::text_taps;
use tessera_engine::form::BF16_FORM;
use tessera_engine::ideogram46::{IN_CHANNELS, MAX_ADALN_STEPS, REF_ROWS, STEP_ROWS, TEXT_ROWS};
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::{Compute, Knobs, Model, Recipe, Settings, Site, Tensor};
use tessera_overlay::OverlaySpec;
use tessera_tasks::api::{
    GenerateImage, Image, ImageRequest, InvalidRequest, Painted, Sizes, Tokens,
};
use tessera_tasks::flow::{Hook, Scripted, Step};
use tessera_tasks::klein::noise;
use tessera_tasks::vision::{RgbImage, decode_image, resize_bicubic};
use tessera_tasks::{Error, Worker};
use tessera_tokenize::hf::Hf;

type RefEncoded = (Vec<f32>, Vec<(usize, usize)>);

pub use crate::ideogram::magic::mode::MagicMode;

/// Configuration for opening an [`Ideogram46`] pipeline.
#[derive(Clone, Debug)]
pub struct IdeogramOptions {
    pub largest: usize,
    pub steps: usize,
    pub mu: f64,
    pub std: f64,
    pub alpha: f64,
    pub guidance: f32,
    pub transformer_dtype: String,
    pub text_encoder_dtype: String,
    pub magic_mode: MagicMode,
    pub magic_dtype: String,
    pub magic_head_dtype: String,
    pub magic_grammar: bool,
    /// Keeps system prompt rows between calls. Changes sampled text.
    pub magic_prefix_cache: bool,
    /// FP8 attention in the DiT: faster, with more drift.
    pub fp8_attention: bool,
    /// INT8 QK and FP8 PV attention in the DiT.
    pub sage_attention: bool,
    pub snapback: bool,
    pub verify_caption: bool,
    pub hive: HiveKeys,
    pub loras: Vec<OverlaySpec>,
    pub script: Option<PathBuf>,
    /// Kernel knobs from `--shape` for every Ideogram engine.
    pub shape: Knobs,
}

impl Default for IdeogramOptions {
    fn default() -> Self {
        Self {
            largest: 1024,
            steps: TURBO_STEPS,
            mu: TURBO_MU,
            std: TURBO_STD,
            alpha: TURBO_ALPHA,
            guidance: 1.0,
            transformer_dtype: "auto".into(),
            text_encoder_dtype: "auto".into(),
            magic_mode: MagicMode::Auto,
            magic_dtype: "int4_g32".into(),
            magic_head_dtype: "mxfp8".into(),
            magic_grammar: true,
            magic_prefix_cache: false,
            fp8_attention: false,
            sage_attention: false,
            snapback: true,
            verify_caption: true,
            hive: HiveKeys::default(),
            loras: Vec::new(),
            script: None,
            shape: Knobs::default(),
        }
    }
}

fn weight_bytes(dir: &Path) -> u64 {
    ["text_encoder", "transformer", "vae"]
        .into_iter()
        .filter_map(|sub| std::fs::read_dir(dir.join(sub)).ok())
        .flatten()
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
        .filter_map(|e| e.metadata().ok().map(|m| m.len()))
        .fold(0u64, u64::saturating_add)
}

/// Complete Ideogram 4.6 dev inference pipeline.
pub struct Ideogram46 {
    dir: PathBuf,
    settings: Settings,
    overrides: Overrides,
    opts: IdeogramOptions,
    tokenizer: Hf,
    verifier: CaptionVerifier,
    text_encoder: Option<Model>,
    cond_model: Option<Model>,
    adaln_model: Option<Model>,
    step_model: Option<Model>,
    hidden: usize,
    layers: usize,
    max_cond: usize,
    max_img: usize,
    vae_decoders: Lru<VaeDecoder>,
    vae_encoders: Lru<VaeEncoder>,
    /// Device bytes cached VAE models may hold together.
    vae_budget: u64,
    magic: Option<MagicEngine>,
    offload: bool,
    pub hook: Option<Box<dyn Hook>>,
}

impl Ideogram46 {
    fn open_text_encoder(&self, progress: &Progress) -> Result<Model, Error> {
        let step = progress.step("text encoder", Unit::Items, None);
        let t = text_taps(
            &self.dir.join("text_encoder"),
            MAX_TEXT_TOKENS as u64,
            &QWEN3_VL_TAPS,
            Some(&self.opts.text_encoder_dtype),
            &self.overrides.under("text_encoder"),
        )?;
        let pins = t.pins.native_activations().site(Site::Residual, BF16_FORM);
        let recipe = Recipe {
            pins,
            compute: Compute::Bf16,
            shape: self.opts.shape.clone(),
            ..Recipe::default()
        };
        let count = t.graph.weights.len() as u32;
        let mut model = Model::open(t.graph, &recipe, &self.settings)?;
        if !tessera_engine::check::active() && !tessera_engine::sizer::counting() {
            t.weights.each_counted(
                &step.progress(),
                count,
                |_| None,
                |at, w| model.load_one(at, w),
            )?;
        }
        step.finish();
        Ok(model)
    }

    fn open_transformer(
        &self,
        progress: &Progress,
    ) -> Result<(Model, Model, Model, usize, usize), Error> {
        let step = progress.step("transformer", Unit::Items, None);
        let max_ref = self.max_cond.min(MAX_REF_TOKENS) as u64;
        let t = transformer(
            &self.dir,
            [
                MAX_TEXT_TOKENS as u64,
                max_ref,
                self.max_cond as u64,
                self.max_img as u64,
            ],
            Some(&self.opts.transformer_dtype),
            &self.overrides,
            &self.opts.loras,
        )?;
        let hidden = t.config.hidden as usize;
        let layers = t.config.layers as usize;
        let c_recipe = Recipe {
            pins: t
                .cond
                .pins
                .native_activations()
                .site(Site::Residual, BF16_FORM),
            compute: Compute::Bf16,
            shape: self.opts.shape.clone(),
            ..Recipe::default()
        };
        let dry = tessera_engine::check::active() || tessera_engine::sizer::counting();
        let c_cnt = t.cond.graph.weights.len() as u32;
        let mut cond =
            Model::open(t.cond.graph, &c_recipe, &self.settings)?.bucketed(&[TEXT_ROWS, REF_ROWS]);
        if !dry {
            t.cond.weights.each_counted(
                &step.progress(),
                c_cnt,
                |_| None,
                |at, w| cond.load_one(at, w),
            )?;
        }

        let a_recipe = Recipe {
            pins: t
                .adaln
                .pins
                .native_activations()
                .site(Site::Residual, BF16_FORM),
            compute: Compute::Bf16,
            shape: self.opts.shape.clone(),
            ..Recipe::default()
        };
        let a_cnt = t.adaln.graph.weights.len() as u32;
        let mut adaln =
            Model::open(t.adaln.graph, &a_recipe, &self.settings)?.bucketed(&[STEP_ROWS]);
        if !dry {
            t.adaln.weights.each_counted(
                &step.progress(),
                a_cnt,
                |_| None,
                |at, w| adaln.load_one(at, w),
            )?;
        }

        let mut s_recipe = Recipe {
            pins: t
                .step
                .pins
                .native_activations()
                .site(Site::Residual, BF16_FORM),
            compute: Compute::Bf16,
            shape: self.opts.shape.clone(),
            ..Recipe::default()
        };
        if self.opts.fp8_attention {
            s_recipe.shape.set("flash_packed_d256_fp8:enable", 1)?;
        } else {
            // BF16 attention output takes the plain prep for `o`.
            s_recipe.favor = Some("cuda_mm_mxfp8_ws_o".into());
        }
        if self.opts.sage_attention {
            s_recipe.shape.set("flash_sage_d256:enable", 1)?;
        }
        let s_cnt = t.step.graph.weights.len() as u32;
        let mut step_m = Model::open(t.step.graph, &s_recipe, &self.settings)?;
        if !dry {
            t.step.weights.each_counted(
                &step.progress(),
                s_cnt,
                |_| None,
                |at, w| step_m.load_one(at, w),
            )?;
        }
        step.finish();
        Ok((cond, adaln, step_m, hidden, layers))
    }

    fn open_magic(&self, progress: &Progress) -> Result<Option<MagicEngine>, Error> {
        open_engine(
            &self.dir,
            &self.opts,
            &self.overrides,
            &self.settings,
            progress,
        )
    }

    /// Opens an Ideogram 4.6 repository from `dir`.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        overrides: Overrides,
        opts: IdeogramOptions,
        progress: &Progress,
    ) -> Result<Self, Error> {
        let tokenizer = Hf::open(&dir.join("tokenizer/tokenizer.json"))?;
        let side_tokens = opts.largest / PIXELS_PER_OUTPUT_TOKEN;
        if side_tokens == 0 {
            return Err(format!(
                "--image-size {} is below one {PIXELS_PER_OUTPUT_TOKEN} px token",
                opts.largest
            )
            .into());
        }
        let max_img = side_tokens * side_tokens;
        let max_cond = MAX_TEXT_TOKENS + MAX_REF_TOKENS;

        let platform = tessera_engine::sizer::platform(&settings);
        let mut opts = opts;
        if opts.transformer_dtype == "auto" {
            opts.transformer_dtype = if platform.mxfp8_tile().is_some() {
                "mxfp8".into()
            } else {
                "bf16".into()
            };
        }
        if opts.text_encoder_dtype == "auto" {
            opts.text_encoder_dtype = "bf16".into();
        }
        let mut bytes = weight_bytes(&dir);
        if matches!(opts.magic_mode, MagicMode::Local | MagicMode::Auto) && has_adapter(&dir) {
            bytes = bytes.saturating_add(9 * 1024 * 1024 * 1024);
        }
        let offload = platform.integrated && bytes > 0 && platform.memory < bytes.saturating_mul(2);
        if offload && !settings.weight_streaming {
            return Err(format!(
                "ideogram-4.6 exceeds resident RAM ({} bytes available); pass --allow-weight-streaming",
                platform.memory
            )
            .into());
        }
        let hook = opts
            .script
            .as_deref()
            .map(Scripted::open)
            .transpose()?
            .map(|s| Box::new(s) as Box<dyn Hook>);

        let mut pipe = Self {
            dir,
            settings,
            overrides,
            opts,
            tokenizer,
            verifier: CaptionVerifier,
            text_encoder: None,
            cond_model: None,
            adaln_model: None,
            step_model: None,
            hidden: 4608,
            layers: 34,
            max_cond,
            max_img,
            vae_decoders: Lru::default(),
            vae_encoders: Lru::default(),
            // Memory past twice the weights, the room `offload` keeps.
            vae_budget: platform.memory.saturating_sub(bytes.saturating_mul(2)),
            magic: None,
            offload,
            hook,
        };
        let will_magic = matches!(pipe.opts.magic_mode, MagicMode::Local | MagicMode::Auto)
            && has_adapter(&pipe.dir);
        let dry = tessera_engine::check::active() || tessera_engine::sizer::counting();
        if !offload {
            // Keep page cache warm across shared text_encoder and magic shards.
            let keep = (will_magic && !dry).then(tessera_checkpoint::keep_page_cache);
            pipe.text_encoder = Some(pipe.open_text_encoder(progress)?);
            pipe.magic = pipe.open_magic(progress)?;
            drop(keep);
            let (cond, adaln, step_m, hidden, layers) = pipe.open_transformer(progress)?;
            pipe.cond_model = Some(cond);
            pipe.adaln_model = Some(adaln);
            pipe.step_model = Some(step_m);
            pipe.hidden = hidden;
            pipe.layers = layers;
        }
        Ok(pipe)
    }

    pub fn tokenizer(&self) -> &Hf {
        &self.tokenizer
    }

    fn tokenize_prompt(&self, prompt: &str, has_refs: bool) -> Result<Vec<u32>, Error> {
        let mut text = format!("<|im_start|>user\n{prompt}<|im_end|>\n");
        if !has_refs {
            text.push_str("<|im_start|>assistant\n");
        }
        let ids = self.tokenizer.encode_special(&text)?;
        if ids.len() > MAX_TEXT_TOKENS {
            let msg = format!("prompt has {} tokens, above {MAX_TEXT_TOKENS}", ids.len());
            return Err(InvalidRequest(msg).into());
        }
        Ok(ids)
    }

    fn encode_text_pair(
        &mut self,
        cond_ids: &[u32],
        uncond_ids: Option<&[u32]>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), Error> {
        let quiet = Progress::default();
        if self.offload {
            self.cond_model = None;
            self.adaln_model = None;
            self.step_model = None;
            self.vae_decoders.clear();
            self.vae_encoders.clear();
        }
        let run_one = |m: &mut Model, ids: &[u32]| -> Result<Vec<f32>, Error> {
            let n = ids.len();
            let b = n.next_power_of_two().clamp(64, MAX_TEXT_TOKENS);
            let mut pad_ids = vec![0u32; b];
            pad_ids[..n].copy_from_slice(ids);
            let mut positions = vec![0u32; b * 3];
            let mut bounds = vec![0u32; b * 2];
            for i in 0..n {
                let p = i as u32;
                positions[i * 3..i * 3 + 3].copy_from_slice(&[p, p, p]);
                bounds[i * 2..i * 2 + 2].copy_from_slice(&[0, n as u32]);
            }
            for i in n..b {
                bounds[i * 2..i * 2 + 2].copy_from_slice(&[n as u32, b as u32]);
            }
            let inputs = vec![
                Tensor::u32(vec![b], pad_ids),
                Tensor::u32(vec![b, 3], positions),
                Tensor::u32(vec![b, 2], bounds),
            ];
            let out = m.run(&inputs)?;
            let vals = out[0].floats()?;
            let width = vals.len() / b.max(1);
            Ok(vals[..n * width].to_vec())
        };
        if self.text_encoder.is_none() {
            self.text_encoder = Some(self.open_text_encoder(&quiet)?);
        }
        let m = self.text_encoder.as_mut().expect("text encoder");
        let cond = run_one(m, cond_ids)?;
        let uncond = match uncond_ids {
            Some(ids) => Some(run_one(m, ids)?),
            None => None,
        };
        if self.offload {
            self.text_encoder = None;
        }
        Ok((cond, uncond))
    }

    fn encode_references(&mut self, refs: &[RgbImage]) -> Result<RefEncoded, Error> {
        if refs.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut all = Vec::new();
        let mut grids = Vec::with_capacity(refs.len());
        for r in refs {
            let (sw, sh) = snap_reference_size(r.width, r.height);
            let snapped = if (sw, sh) == (r.width, r.height) {
                r.clone()
            } else {
                RgbImage {
                    width: sw,
                    height: sh,
                    pixels: resize_bicubic(&r.pixels, r.width, r.height, sw, sh),
                }
            };
            let lat_h = sh / AE_SCALE_FACTOR;
            let lat_w = sw / AE_SCALE_FACTOR;
            let budget = self.vae_budget.saturating_sub(self.vae_decoders.bytes());
            let (dir, settings, overrides) = (&self.dir, &self.settings, &self.overrides);
            let open = || VaeEncoder::open(dir, [lat_h, lat_w], settings, overrides);
            let enc = self.vae_encoders.get((lat_h, lat_w), budget, open)?;
            let (packed, gh, gw) = enc.encode(&snapped)?;
            all.extend_from_slice(&packed);
            grids.push((gh, gw));
        }
        if self.offload {
            self.vae_encoders.clear();
        }
        Ok((all, grids))
    }

    /// Whether a request without `magic_prompt` expands its prompt.
    fn magic_by_default(&self) -> bool {
        match &self.opts.magic_mode {
            MagicMode::Off => false,
            MagicMode::Local | MagicMode::Remote { .. } | MagicMode::Hosted { .. } => true,
            MagicMode::Auto => has_adapter(&self.dir),
        }
    }

    /// Checks a request before any model runs.
    fn plan_request<'a>(&self, req: &'a ImageRequest) -> Result<Planned<'a>, Error> {
        let invalid = |msg: String| -> Error { InvalidRequest(msg).into() };
        let first = (req.prompt.as_str(), req.references.as_slice());
        let rest = (req.batch.iter()).map(|(p, refs)| (p.as_str(), refs.as_slice()));
        let mut pieces = Vec::with_capacity(1 + req.batch.len());
        for (prompt, raw) in std::iter::once(first).chain(rest) {
            let mut refs = Vec::with_capacity(raw.len());
            for (i, b) in raw.iter().enumerate() {
                let im =
                    decode_image(b).map_err(|e| invalid(format!("reference image {i}: {e}")))?;
                refs.push(im);
            }
            let restores = false;
            pieces.push(Piece {
                prompt,
                raw,
                refs,
                restores,
            });
        }
        let firsts: Vec<_> = (pieces.iter())
            .map(|p| p.refs.first().map(|r| (r.width, r.height)))
            .collect();
        let default_side = self.opts.largest.min(1024);
        let ((gen_w, gen_h), exact_out) =
            resolve_sizes(req.size, &firsts, (default_side, default_side))
                .map_err(|e| invalid(e.to_string()))?;
        for piece in &pieces {
            let sizes: Vec<_> = piece.refs.iter().map(|r| (r.width, r.height)).collect();
            check_references(&sizes).map_err(|e| invalid(e.to_string()))?;
        }
        let img_rows = (gen_h / PIXELS_PER_OUTPUT_TOKEN) * (gen_w / PIXELS_PER_OUTPUT_TOKEN);
        if img_rows > self.max_img {
            return Err(invalid(format!(
                "{gen_w}x{gen_h} needs {img_rows} image tokens, above the {} this server plans for (raise --image-size)",
                self.max_img
            )));
        }
        let steps = req.steps.unwrap_or(self.opts.steps);
        if steps == 0 {
            return Err(invalid("steps must be at least 1".into()));
        }
        let mu = req.mu.unwrap_or(self.opts.mu);
        let std = req.std.unwrap_or(self.opts.std);
        let alpha = req.alpha.unwrap_or(self.opts.alpha);
        if !mu.is_finite() || !alpha.is_finite() || !std.is_finite() || std <= 0.0 {
            return Err(invalid(format!(
                "schedule needs finite mu and alpha and std > 0, got mu={mu} std={std} alpha={alpha}"
            )));
        }
        let guidance = req.guidance.unwrap_or(self.opts.guidance);
        if !guidance.is_finite() || guidance < 0.0 {
            return Err(invalid(format!(
                "guidance must be finite and >= 0, got {guidance}"
            )));
        }
        let use_magic = req.magic_prompt.unwrap_or_else(|| self.magic_by_default());
        if use_magic && !self.magic_by_default() {
            return Err(invalid(match self.opts.magic_mode {
                MagicMode::Off => "magic prompt is off on this server".into(),
                _ => format!("no {LORA_SUBFOLDER} adapter under {}", self.dir.display()),
            }));
        }
        let snapback = req.snapback.unwrap_or(self.opts.snapback);
        let out_size = exact_out.unwrap_or((gen_w, gen_h));
        for piece in &mut pieces {
            let first = piece.refs.first().map(|r| (r.width, r.height));
            piece.restores = snapback && first == Some(out_size);
        }
        let mask = req.mask.as_deref().map(decode_gray_mask).transpose()?;
        let change_ref = req
            .change_reference
            .as_deref()
            .map(|b| decode_image(b).map_err(|e| invalid(format!("change_reference: {e}"))))
            .transpose()?;
        if (mask.is_some() || change_ref.is_some()) && pieces.len() > 1 {
            return Err(invalid("mask and change_reference take one prompt".into()));
        }
        if (mask.is_some() || change_ref.is_some()) && !pieces[0].restores {
            return Err(invalid(
                "mask and change_reference need snapback on and the output at the first reference image size"
                    .into(),
            ));
        }
        Ok(Planned {
            pieces,
            size: (gen_w, gen_h),
            exact_out,
            steps,
            sched: LogitNormalSchedule::for_resolution(gen_h, gen_w, mu, std, alpha),
            guidance,
            use_magic,
            verify: req.verify_caption.unwrap_or(self.opts.verify_caption),
            mask,
            change_ref,
        })
    }

    /// Loads the Magic Prompt engine on first use.
    fn magic_engine(&mut self) -> Result<&MagicEngine, Error> {
        if self.magic.is_none() {
            let quiet = Progress::default();
            self.magic = self.open_magic(&quiet)?;
        }
        Ok(self.magic.as_ref().ok_or("magic prompt unavailable")?)
    }

    /// The Magic Prompt rewrite of one prompt, if planned.
    fn expand(
        &mut self,
        plan: &Planned,
        piece: &Piece,
        seed: u32,
    ) -> Result<Option<Expansion>, Error> {
        if !plan.use_magic {
            return Ok(None);
        }
        let ar = lowest_terms_aspect(plan.size.0, plan.size.1)?;
        let seed = Some(u64::from(seed));
        let engine = self.magic_engine()?;
        Ok(Some(engine.expand(
            piece.prompt,
            &ar,
            piece.raw,
            &piece.refs,
            seed,
        )?))
    }

    /// Runs each JSON caption through the verifier, as `_verify_prompts` does.
    fn verify_captions(&self, captions: &[&str], strict: bool) -> Result<(), Error> {
        let mut messages = Vec::new();
        for (i, caption) in captions.iter().enumerate() {
            if !caption.trim_start().starts_with('{') {
                continue;
            }
            let issues = self.verifier.verify_raw(caption);
            if !issues.is_empty() {
                let issues = issues.join("\n");
                messages.push(format!("caption verifier flagged prompt[{i}]:\n{issues}"));
            }
        }
        if messages.is_empty() {
            return Ok(());
        }
        let text = messages.join("\n");
        if strict {
            return Err(InvalidRequest(text).into());
        }
        Progress::default().note(&text);
        Ok(())
    }

    /// Generates `req.n` images for each prompt of `req`.
    pub fn run_request(&mut self, req: &ImageRequest) -> Result<Vec<Painted>, Error> {
        let plan = self.plan_request(req)?;
        for piece in &plan.pieces {
            screen_prompt(&self.opts.hive, piece.prompt)?;
            for (i, r) in piece.refs.iter().enumerate() {
                screen_image(&self.opts.hive, &format!("reference image {i}"), r)?;
            }
        }
        let mut expansions = Vec::with_capacity(plan.pieces.len());
        for piece in &plan.pieces {
            expansions.push(self.expand(&plan, piece, req.seed)?);
        }
        if self.offload {
            self.magic = None;
        }
        let mut captions = Vec::with_capacity(plan.pieces.len());
        for (piece, exp) in plan.pieces.iter().zip(&expansions) {
            captions.push(exp.as_ref().map_or(piece.prompt, |e| e.caption.as_str()));
        }
        self.verify_captions(&captions, plan.verify)?;
        let n = req.n.max(1);
        let mut painted = Vec::with_capacity(n * plan.pieces.len());
        for (k, (piece, exp)) in plan.pieces.iter().zip(&expansions).enumerate() {
            let seed = u64::from(req.seed).wrapping_add((k * n) as u64);
            for image in self.paint(&plan, piece, captions[k], seed, n)? {
                painted.push(Painted {
                    image,
                    caption: exp.as_ref().map(|e| e.caption.clone()),
                    brief: exp.as_ref().and_then(|e| e.brief.clone()),
                });
            }
        }
        Ok(painted)
    }

    /// Samples `n` images for one prompt, from noise seeds `seed..`.
    fn paint(
        &mut self,
        plan: &Planned,
        piece: &Piece,
        caption: &str,
        seed: u64,
        n: usize,
    ) -> Result<Vec<Image>, Error> {
        let (gen_w, gen_h) = plan.size;
        let grid_h = gen_h / PIXELS_PER_OUTPUT_TOKEN;
        let grid_w = gen_w / PIXELS_PER_OUTPUT_TOKEN;
        let has_refs = !piece.refs.is_empty();
        let token_ids = self.tokenize_prompt(caption, has_refs)?;
        let num_text = token_ids.len();
        let use_cfg = (plan.guidance - 1.0).abs() > 1e-6;
        let empty_ids = match use_cfg {
            true => Some(self.tokenize_prompt("", has_refs)?),
            false => None,
        };
        let (llm_features, uncond_feat) =
            self.encode_text_pair(&token_ids, empty_ids.as_deref())?;
        let uncond_llm = empty_ids.zip(uncond_feat).map(|(ids, f)| (ids.len(), f));
        let (ref_latents, ref_grids) = self.encode_references(&piece.refs)?;
        let num_ref: usize = ref_grids.iter().map(|&(h, w)| h * w).sum();

        if self.cond_model.is_none() || self.adaln_model.is_none() || self.step_model.is_none() {
            let (c, a, s, h, l) = self.open_transformer(&Progress::default())?;
            self.cond_model = Some(c);
            self.adaln_model = Some(a);
            self.step_model = Some(s);
            self.hidden = h;
            self.layers = l;
        }
        let cond_m = self.cond_model.as_mut().expect("cond model");
        let (cond_bucket, pad_len, cond_h, img_ind) = project_cond(
            cond_m,
            &llm_features,
            num_text,
            &ref_latents,
            num_ref,
            self.hidden,
        )?;
        let meta = pack_step_meta(pad_len, num_text, &ref_grids, cond_bucket, grid_h, grid_w);
        let cond = StepConds::new(cond_h, img_ind, meta);
        let uncond = match &uncond_llm {
            Some((un_len, un_feat)) => {
                let (ub, up, uch, uind) =
                    project_cond(cond_m, un_feat, *un_len, &ref_latents, num_ref, self.hidden)?;
                let meta = pack_step_meta(up, *un_len, &ref_grids, ub, grid_h, grid_w);
                Some(StepConds::new(uch, uind, meta))
            }
            None => None,
        };

        let denoise = Denoise {
            cond,
            uncond,
            sched: plan.sched,
            steps: plan.steps,
            guidance: plan.guidance,
            seed,
            grid: (grid_h, grid_w),
        };
        let mut mods = Mods::default();
        let hive = self.opts.hive.clone();
        let finish = |rgb| plan.finish(piece, rgb, &hive);
        let images = if self.offload {
            let mut latents = Vec::with_capacity(n);
            for sample_i in 0..n {
                latents.push(self.denoise(&denoise, &mut mods, sample_i)?);
            }
            self.cond_model = None;
            self.adaln_model = None;
            self.step_model = None;
            let decode = |z: Vec<f32>| self.vae_decoder(grid_h, grid_w)?.decode(&z);
            pipelined(latents, decode, finish)?
        } else {
            let make = |sample_i| {
                let z = self.denoise(&denoise, &mut mods, sample_i)?;
                self.vae_decoder(grid_h, grid_w)?.decode(&z)
            };
            pipelined(0..n, make, finish)?
        };
        if self.offload {
            self.vae_decoders.clear();
        }
        Ok(images)
    }

    /// Denoises sample `sample_i` of one prompt from its seeded noise.
    fn denoise(
        &mut self,
        d: &Denoise,
        mods: &mut Mods,
        sample_i: usize,
    ) -> Result<Vec<f32>, Error> {
        let (grid_h, grid_w) = d.grid;
        let img_rows = grid_h * grid_w;
        let (steps, sched) = (d.steps, d.sched);
        let chunk = MAX_ADALN_STEPS as usize;
        let (hidden, layers) = (self.hidden, self.layers);
        let mut z = noise(
            d.seed.wrapping_add(sample_i as u64),
            img_rows * IN_CHANNELS as usize,
        );
        let mut moved: Option<f32> = None;
        for idx in 0..steps {
            let t_curr = moved.take().unwrap_or_else(|| sched.at(idx, steps));
            let mut step_ctx = Step {
                index: idx,
                steps,
                sigma: t_curr,
                next: sched.at(idx + 1, steps),
                side: grid_w.max(grid_h),
                channels: IN_CHANNELS as usize,
            };
            if let Some(h) = self.hook.as_deref_mut() {
                h.before(&step_ctx, &mut z)?;
            }
            let adaln_m = self.adaln_model.as_mut().expect("adaln model");
            let single;
            let mod_all = match self.hook.is_none() {
                true => {
                    let first = idx / chunk * chunk;
                    if mods.from != first {
                        let ts: Vec<f32> = (first..(first + chunk).min(steps))
                            .map(|i| sched.at(i, steps))
                            .collect();
                        mods.all = compute_adaln_mods(adaln_m, &ts, hidden, layers)?;
                        mods.from = first;
                    }
                    &mods.all[idx - first]
                }
                false => {
                    single = compute_adaln_mods(adaln_m, &[t_curr], hidden, layers)?;
                    &single[0]
                }
            };
            let step_m = self.step_model.as_mut().expect("step model");
            let pos_v = run_step(step_m, &d.cond, &z, img_rows, mod_all)?;
            let mut v = match &d.uncond {
                Some(uncond) => {
                    let mut base = run_step(step_m, uncond, &z, img_rows, mod_all)?;
                    for (b, p) in base.iter_mut().zip(&pos_v) {
                        *b += d.guidance * (p - *b);
                    }
                    base
                }
                None => pos_v,
            };
            if let Some(h) = self.hook.as_deref_mut() {
                h.after(&mut step_ctx, &mut z, &mut v)?;
                moved = Some(step_ctx.next);
            }
            let dt = step_ctx.next - t_curr;
            for (zi, vi) in z.iter_mut().zip(&v) {
                *zi += dt * vi;
            }
        }
        Ok(z)
    }

    /// The cached VAE decoder for one token grid.
    fn vae_decoder(&mut self, grid_h: usize, grid_w: usize) -> Result<&mut VaeDecoder, Error> {
        let budget = self.vae_budget.saturating_sub(self.vae_encoders.bytes());
        let (dir, settings, overrides) = (&self.dir, &self.settings, &self.overrides);
        let open = || VaeDecoder::open(dir, [grid_h, grid_w], settings, overrides);
        self.vae_decoders.get((grid_h, grid_w), budget, open)
    }
}

/// One prompt of a request, with its decoded references.
struct Piece<'a> {
    prompt: &'a str,
    raw: &'a [Vec<u8>],
    refs: Vec<RgbImage>,
    /// Snapback restores the first reference's unchanged pixels.
    restores: bool,
}

/// A checked request, resolved before any model runs.
struct Planned<'a> {
    pieces: Vec<Piece<'a>>,
    size: (usize, usize),
    exact_out: Option<(usize, usize)>,
    steps: usize,
    sched: LogitNormalSchedule,
    guidance: f32,
    use_magic: bool,
    verify: bool,
    mask: Option<GrayMask>,
    change_ref: Option<RgbImage>,
}

impl Planned<'_> {
    /// Resizes, restores and screens one decoded image of `piece`.
    fn finish(&self, piece: &Piece, rgb: RgbImage, hive: &HiveKeys) -> Result<Image, Error> {
        let mut rgb = rgb;
        if let Some((ow, oh)) = self.exact_out {
            rgb = RgbImage {
                width: ow,
                height: oh,
                pixels: resize_bicubic(&rgb.pixels, rgb.width, rgb.height, ow, oh),
            };
        }
        if piece.restores {
            rgb = diff_snapback(
                &rgb,
                &piece.refs[0],
                self.mask.as_ref(),
                self.change_ref.as_ref(),
                SnapbackParams::default(),
            );
        }
        screen_image(hive, "output image", &rgb)?;
        Ok(rgb_image_to_rgba(&rgb))
    }
}

/// What every sample of one prompt shares while denoising.
struct Denoise {
    cond: StepConds,
    uncond: Option<StepConds>,
    sched: LogitNormalSchedule,
    steps: usize,
    guidance: f32,
    seed: u64,
    grid: (usize, usize),
}

/// AdaLN modulations for one chunk of steps, from step `from`.
struct Mods {
    all: Vec<Tensor>,
    from: usize,
}

impl Default for Mods {
    fn default() -> Self {
        Self {
            all: Vec::new(),
            from: usize::MAX,
        }
    }
}

/// Handle to an [`Ideogram46`] worker thread.
pub struct Ideogram46Worker(pub Worker<Ideogram46>);

/// Spawns [`Ideogram46`] on a dedicated worker thread.
pub fn spawn(
    dir: PathBuf,
    settings: Settings,
    overrides: Overrides,
    opts: IdeogramOptions,
    progress: Progress,
) -> Result<Ideogram46Worker, Error> {
    let worker = Worker::spawn(move || {
        let pipe = Ideogram46::open(dir, settings, overrides, opts, &progress)?;
        progress.note("ideogram-4.6 loaded");
        Ok(pipe)
    })?;
    Ok(Ideogram46Worker(worker))
}

impl GenerateImage for Ideogram46Worker {
    fn sizes(&self) -> Sizes {
        let largest = self.0.run(|p| p.opts.largest).unwrap_or(1024);
        Sizes {
            step: PIXELS_PER_OUTPUT_TOKEN,
            largest,
            default: largest.min(1024),
        }
    }

    fn supports_rect(&self) -> bool {
        true
    }

    fn supports_edits(&self) -> bool {
        true
    }

    fn generate(
        &self,
        prompt: &str,
        n: usize,
        seed: u32,
        size: usize,
    ) -> Result<Vec<Image>, Error> {
        let req = ImageRequest {
            prompt: prompt.to_string(),
            n,
            seed,
            size: Some((size, size)),
            ..ImageRequest::default()
        };
        self.generate_request(&req)
    }

    fn generate_request(&self, req: &ImageRequest) -> Result<Vec<Image>, Error> {
        let painted = self.generate_painted(req)?;
        Ok(painted.into_iter().map(|p| p.image).collect())
    }

    fn generate_painted(&self, req: &ImageRequest) -> Result<Vec<Painted>, Error> {
        let req = req.clone();
        self.0.run(move |p| p.run_request(&req))?
    }
}

impl Tokens for Ideogram46Worker {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        let text = text.to_string();
        self.0.run(move |p| p.tokenizer().encode_special(&text))?
    }

    fn decode(&self, ids: &[u32]) -> String {
        let ids = ids.to_vec();
        self.0
            .run(move |p| p.tokenizer().decode(&ids))
            .unwrap_or_default()
    }
}
