//! End-to-end Ideogram 4.6 dev text-to-image and image-to-image pipeline.

use crate::http::Refused;
use crate::ideogram::intake::{Finish, Job, Piece};
use crate::ideogram::magic::mode::{fetch_adapter, has_adapter, open_engine, planned_bytes};
use crate::ideogram::magic::{Ask, Expansion, Fault, MagicEngine, lowest_terms_aspect};
use crate::ideogram::overlap::pipelined;
use crate::ideogram::queue::Queue;
use crate::ideogram::request::{Plan, Rules, caption_ids, check, drawable, prompt_ids};
use crate::ideogram::safety::HiveKeys;
use crate::ideogram::schedule::{
    AE_SCALE_FACTOR, LogitNormalSchedule, MAX_REF_TOKENS, MAX_TEXT_TOKENS, PIXELS_PER_OUTPUT_TOKEN,
    QWEN3_VL_TAPS, TURBO_ALPHA, TURBO_MU, TURBO_STD, TURBO_STEPS, plan_tokens,
};
use crate::ideogram::step::{
    Mods, Projected, StepConds, compute_adaln_mods, pack_step_meta, project_cond, run_step,
    text_inputs,
};
use crate::ideogram::vae::{Half, Lru, Vae, VaeDecoder, VaeEncoder};
use crate::ideogram::verifier::CaptionVerifier;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tessera_bundle::Overrides;
use tessera_bundle::family::ideogram46::{fp8_rows, stage_bytes, transformer};
use tessera_bundle::family::qwen3_vl::text_taps;
use tessera_engine::form::BF16_FORM;
use tessera_engine::ideogram46::{IN_CHANNELS, MAX_ADALN_STEPS, REF_ROWS, STEP_ROWS, TEXT_ROWS};
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::{Compute, Input, Knobs, Model, Recipe, Settings, Site, Tensor, sizer};
use tessera_http::{Drain, Peer};
use tessera_overlay::OverlaySpec;
use tessera_tasks::api::{
    GenerateImage, Image, ImageRequest, InvalidRequest, Painted, Sizes, Tokens,
};
use tessera_tasks::flow::{Hook, Scripted, Step};
use tessera_tasks::klein::noise;
use tessera_tasks::vision::{RgbImage, decode_image};
use tessera_tasks::{Error, Worker};
use tessera_tokenize::hf::Hf;

mod warm;

type RefEncoded = (Vec<f32>, Vec<(usize, usize)>);

/// Why an Auto mode server stopped running Magic Prompt.
const MAGIC_FAILED: &str = "magic prompt could not open on this server";

pub use crate::ideogram::magic::mode::MagicMode;

/// Default K: INT8 QK, BF16 PV held the PSNR gate.
const LATE_ATTENTION_STEPS: usize = 5;
/// The VAE cache leaves memory over this divisor free.
const VAE_MARGIN: u64 = 10;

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
    /// INT8 QK and FP8 PV attention in the DiT.
    pub fp8_attention: bool,
    /// INT8 QK, BF16 PV attention for the last K/12 steps.
    pub fp8_attention_steps: usize,
    pub snapback: bool,
    pub verify_caption: bool,
    pub hive: HiveKeys,
    pub loras: Vec<OverlaySpec>,
    pub script: Option<PathBuf>,
    /// Kernel knobs from `--shape` for every Ideogram engine.
    pub shape: Knobs,
    /// Runs one default-size step at load, for servers.
    pub warm: bool,
    /// Longest planned queue wait before 429. Zero: no bound.
    pub wait: Duration,
}

impl Default for IdeogramOptions {
    fn default() -> Self {
        Self {
            // Plans OpenAI's 1536x1024 and 1024x1536 sizes.
            largest: 1536,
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
            fp8_attention_steps: LATE_ATTENTION_STEPS,
            snapback: true,
            verify_caption: true,
            hive: HiveKeys::default(),
            loras: Vec::new(),
            script: None,
            shape: Knobs::default(),
            warm: false,
            // openai-python waits 600 s for an answer by default.
            wait: Duration::from_secs(600),
        }
    }
}

/// Complete Ideogram 4.6 dev inference pipeline.
pub struct Ideogram46 {
    dir: PathBuf,
    settings: Settings,
    overrides: Overrides,
    opts: IdeogramOptions,
    rules: Rules,
    verifier: CaptionVerifier,
    text_encoder: Option<Model>,
    cond_model: Option<Model>,
    adaln_model: Option<Model>,
    step_model: Option<Model>,
    hidden: usize,
    layers: usize,
    max_cond: usize,
    max_img: usize,
    vae: Lru<Vae>,
    /// Free bytes the VAE cache leaves for other growth.
    vae_reserve: u64,
    mods: Mods,
    magic: Option<MagicEngine>,
    offload: bool,
    /// Whether offload leaves Magic Prompt open between requests.
    keep_magic: bool,
    pub hook: Option<Box<dyn Hook>>,
    /// The running job's client: the job stops once it leaves.
    client: Option<Peer>,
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

        let (early, late) = super::step_knobs(&self.opts.shape, self.opts.fp8_attention)?;
        let s_recipe = Recipe {
            pins: t
                .step
                .pins
                .native_activations()
                .site(Site::Residual, BF16_FORM),
            compute: Compute::Bf16,
            shape: early,
            ..Recipe::default()
        };
        let s_cnt = t.step.graph.weights.len() as u32;
        let mut step_m = Model::open(t.step.graph, &s_recipe, &self.settings)?;
        if self.late_steps() > 0 {
            step_m.add_variant(&late);
        }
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

    /// Late-plan steps, none when all steps run sage.
    fn late_steps(&self) -> usize {
        if self.opts.fp8_attention {
            0
        } else {
            self.opts.fp8_attention_steps
        }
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
        let max_img = plan_tokens(opts.largest)?;
        fetch_adapter(&dir, &opts.magic_mode, &settings, progress)?;
        let tokenizer = Arc::new(Hf::open(&dir.join("tokenizer/tokenizer.json"))?);
        let max_cond = MAX_TEXT_TOKENS + MAX_REF_TOKENS;

        let platform = tessera_engine::sizer::platform(&settings);
        let mut opts = opts;
        opts.shape = super::fused_knobs(&opts.shape)?;
        if opts.transformer_dtype == "auto" {
            // FP8 checkpoints keep their codes, others take MXFP8.
            opts.transformer_dtype = match platform.mxfp8_tile() {
                Some(_) if fp8_rows(&dir)? => "fp8".into(),
                Some(_) if super::tiled_blocks(&opts.shape, &platform.arch) => "mxfp8_tile".into(),
                Some(_) => "mxfp8".into(),
                None => "bf16".into(),
            };
        }
        if opts.transformer_dtype.starts_with("nvfp4") && platform.mxfp8_tile().is_none() {
            let msg = "--transformer-dtype nvfp4 needs FP4 block-scaled MMA: CUDA sm_120 or sm_121";
            return Err(msg.into());
        }
        // Only Blackwell MXFP8 tiles read per-row FP8 codes.
        if opts.transformer_dtype == "fp8" && platform.mxfp8_tile().is_none() {
            let msg = "--transformer-dtype fp8 needs FP8 block-scaled MMA: CUDA sm_120 or sm_121 \
                       (pass mxfp8 or auto on this GPU)";
            return Err(msg.into());
        }
        if opts.text_encoder_dtype == "auto" {
            opts.text_encoder_dtype = "bf16".into();
        }
        let (dit, te) = (&opts.transformer_dtype, &opts.text_encoder_dtype);
        let stages = stage_bytes(&dir, dit, te)?;
        let mut magic = 0;
        if matches!(opts.magic_mode, MagicMode::Local | MagicMode::Auto) && has_adapter(&dir) {
            magic = planned_bytes(&dir, &tokenizer, &opts, &overrides.under("text_encoder"))?;
        }
        let bytes = stages.iter().sum::<u64>().saturating_add(magic);
        let offload = platform.integrated && bytes > 0 && platform.memory < bytes.saturating_mul(2);
        // Offload keeps Magic Prompt open beside the largest stage.
        let largest = stages.iter().max().copied().unwrap_or(0);
        let keep_magic = platform.memory >= magic.saturating_add(largest).saturating_mul(2);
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

        let magic = match opts.magic_mode {
            MagicMode::Off => Err("magic prompt is off on this server"),
            MagicMode::Auto if !has_adapter(&dir) => Err("this server has no Magic Prompt adapter"),
            _ => Ok(()),
        };
        let rules = Rules::new(opts.clone(), max_img, magic, tokenizer);
        let mut pipe = Self {
            dir,
            settings,
            overrides,
            opts,
            rules,
            verifier: CaptionVerifier,
            text_encoder: None,
            cond_model: None,
            adaln_model: None,
            step_model: None,
            hidden: 4608,
            layers: 34,
            max_cond,
            max_img,
            vae: Lru::default(),
            vae_reserve: platform.memory / VAE_MARGIN,
            mods: Mods::default(),
            magic: None,
            offload,
            keep_magic,
            hook,
            client: None,
        };
        let will_magic = matches!(pipe.opts.magic_mode, MagicMode::Local | MagicMode::Auto)
            && has_adapter(&pipe.dir);
        let dry = tessera_engine::check::active() || tessera_engine::sizer::counting();
        if !offload {
            // Keep page cache warm across shared text_encoder and magic shards.
            let keep = (will_magic && !dry).then(|| tessera_checkpoint::keep_page_cache(&pipe.dir));
            pipe.text_encoder = Some(pipe.open_text_encoder(progress)?);
            pipe.magic = pipe.open_magic(progress)?;
            if will_magic && pipe.magic.is_none() {
                pipe.rules.magic = Err(MAGIC_FAILED);
            }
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
        &self.rules.tokenizer
    }

    /// Host text features for `ids` and `uncond_ids`, for offload.
    fn encode_text_pair(
        &mut self,
        cond_ids: &[u32],
        uncond_ids: Option<&[u32]>,
    ) -> Result<(Tensor, Option<Tensor>), Error> {
        self.cond_model = None;
        self.adaln_model = None;
        self.step_model = None;
        self.vae.clear();
        let run_one = |m: &mut Model, ids: &[u32]| -> Result<Tensor, Error> {
            let inputs = text_inputs(ids);
            m.launch(&inputs.each_ref().map(Input::Host))?;
            Ok(m.handoff(0, ids.len())?.to_host()?)
        };
        let mut m = self.open_text_encoder(&Progress::default())?;
        let cond = run_one(&mut m, cond_ids)?;
        let uncond = match uncond_ids {
            Some(ids) => Some(run_one(&mut m, ids)?),
            None => None,
        };
        Ok((cond, uncond))
    }

    /// Conditioning rows for `ids`, text features kept on the device.
    fn condition(&mut self, ids: &[u32], refs: (&[f32], usize)) -> Result<Projected, Error> {
        let te = self
            .text_encoder
            .as_mut()
            .ok_or("ideogram: no text encoder")?;
        let inputs = text_inputs(ids);
        te.launch(&inputs.each_ref().map(Input::Host))?;
        let text = te.handoff(0, ids.len())?;
        let cond_m = self.cond_model.as_mut().ok_or("ideogram: no transformer")?;
        project_cond(cond_m, Input::Handoff(&text), refs, self.hidden)
    }

    /// Conditioning rows for the prompt and the guidance prompt.
    fn condition_pair(
        &mut self,
        ids: &[u32],
        uncond_ids: Option<&[u32]>,
        refs: (&[f32], usize),
    ) -> Result<(Projected, Option<Projected>), Error> {
        if !self.offload {
            let cond = self.condition(ids, refs)?;
            let uncond = uncond_ids.map(|u| self.condition(u, refs)).transpose()?;
            return Ok((cond, uncond));
        }
        let (cond, uncond) = self.encode_text_pair(ids, uncond_ids)?;
        self.open_dit()?;
        let cond_m = self.cond_model.as_mut().expect("cond model");
        let cond = project_cond(cond_m, Input::Host(&cond), refs, self.hidden)?;
        let uncond = match uncond {
            Some(u) => Some(project_cond(cond_m, Input::Host(&u), refs, self.hidden)?),
            None => None,
        };
        Ok((cond, uncond))
    }

    /// Opens the transformer's models if offload dropped them.
    fn open_dit(&mut self) -> Result<(), Error> {
        if self.cond_model.is_none() || self.adaln_model.is_none() || self.step_model.is_none() {
            let (c, a, s, h, l) = self.open_transformer(&Progress::default())?;
            self.cond_model = Some(c);
            self.adaln_model = Some(a);
            self.step_model = Some(s);
            self.hidden = h;
            self.layers = l;
        }
        Ok(())
    }

    fn encode_references(&mut self, refs: &[Arc<RgbImage>]) -> Result<RefEncoded, Error> {
        if refs.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut all = Vec::new();
        let mut grids = Vec::with_capacity(refs.len());
        for snapped in refs {
            let lat_h = snapped.height / AE_SCALE_FACTOR;
            let lat_w = snapped.width / AE_SCALE_FACTOR;
            let (dir, settings, overrides) = (&self.dir, &self.settings, &self.overrides);
            let shape = &self.opts.shape;
            let open = || {
                VaeEncoder::open(dir, [lat_h, lat_w], settings, overrides, shape).map(Vae::Encoder)
            };
            let key = (Half::Encoder, lat_h, lat_w);
            let budget = self.vae_budget();
            let Vae::Encoder(enc) = self.vae.get(key, budget, open)? else {
                return Err("VAE cache holds a decoder under an encoder key".into());
            };
            let encoded = enc.encode(snapped);
            if encoded.is_err() {
                self.vae.remove(key);
            }
            let (packed, gh, gw) = encoded?;
            all.extend_from_slice(&packed);
            grids.push((gh, gw));
        }
        if self.offload {
            self.vae.clear_half(Half::Encoder);
        }
        Ok((all, grids))
    }

    /// The Magic Prompt rewrite of one prompt, if planned.
    fn expand(
        &mut self,
        plan: &Plan,
        (prompt, raw): (&str, &[Vec<u8>]),
        refs: &[RgbImage],
        seed: u32,
    ) -> Result<Option<Expansion>, Error> {
        // An Auto mode server whose engine failed draws raw prompts.
        if !plan.use_magic || self.rules.magic.is_err() {
            return Ok(None);
        }
        let ar = lowest_terms_aspect(plan.size.0, plan.size.1)?;
        let ask = Ask {
            prompt,
            aspect_ratio: &ar,
            references: raw,
            decoded: refs,
            seed: Some(u64::from(seed)),
        };
        // A stopped worker reopens, once for this prompt.
        for again in [false, true] {
            if self.magic.as_ref().is_some_and(|m| !m.alive()) {
                Progress::default().note("magic prompt worker stopped; reopening it");
                self.magic = None;
            }
            if self.magic.is_none() {
                self.magic = self.open_magic(&Progress::default())?;
            }
            let Some(engine) = self.magic.as_ref() else {
                self.rules.magic = Err(MAGIC_FAILED);
                return Ok(None);
            };
            let tokenizer = &self.rules.tokenizer;
            let accept = |caption: &str| {
                let fits = caption_ids(tokenizer, &[(caption, !raw.is_empty(), true)]);
                fits.map_err(|e| Fault::Long(e.to_string()))?;
                drawable(tokenizer, &self.verifier, caption, plan.verify).map_err(Fault::Answer)
            };
            match engine.expand(&ask, &accept) {
                Err(_) if !again && !engine.alive() => continue,
                got => return got.map(Some),
            }
        }
        unreachable!("the second pass returns")
    }

    /// Verifies JSON captions, each with whether Magic Prompt wrote it.
    fn verify_captions(&self, captions: &[(&str, bool)], strict: bool) -> Result<(), Error> {
        let mut messages = Vec::new();
        let mut client = false;
        for (i, &(caption, magic)) in captions.iter().enumerate() {
            if !caption.trim_start().starts_with('{') {
                continue;
            }
            let issues = self.verifier.verify_raw(caption);
            if !issues.is_empty() {
                let issues = issues.join("\n");
                messages.push(format!("caption verifier flagged prompt[{i}]:\n{issues}"));
                client |= !magic;
            }
        }
        if messages.is_empty() {
            return Ok(());
        }
        let text = messages.join("\n");
        match (strict, client) {
            (true, true) => Err(InvalidRequest(text).into()),
            (true, false) => Err(format!("Magic Prompt wrote an invalid caption: {text}").into()),
            (false, _) => {
                Progress::default().note(&text);
                Ok(())
            }
        }
    }

    /// Runs `job` for `client`, unless the server stops first.
    fn serve(&mut self, mut job: Job, client: Option<Peer>) -> Result<Vec<Painted>, Error> {
        if Drain::stopped() {
            let stopping = "the server is stopping: retry on another one";
            return Err(Refused::new(503, "server_shutting_down", stopping).into());
        }
        self.client = client;
        let painted = self.run_job(&mut job);
        self.client = None;
        painted
    }

    /// Fails once the client left: nobody reads the answer.
    fn wanted(&self) -> Result<(), Error> {
        match self.client.as_ref().is_some_and(Peer::left) {
            true => Err(Refused::new(499, "client_closed_request", "the client left").into()),
            false => Ok(()),
        }
    }

    /// Makes `job.n` images for each prompt, as its plan checked.
    fn run_job(&mut self, job: &mut Job) -> Result<Vec<Painted>, Error> {
        let plan = &job.plan;
        let mut expansions = Vec::with_capacity(job.pieces.len());
        for (piece, raw) in job.pieces.iter().zip(std::mem::take(&mut job.magic)) {
            self.wanted()?;
            // Magic Prompt reads a prompt's full references together.
            let full: Result<Vec<_>, _> = raw.iter().map(|b| decode_image(b)).collect();
            expansions.push(self.expand(plan, (&piece.prompt, &raw), &full?, job.seed)?);
        }
        self.wanted()?;
        if self.offload && !self.keep_magic {
            self.magic = None;
        }
        let mut captions = Vec::with_capacity(job.pieces.len());
        for (piece, exp) in job.pieces.iter().zip(&expansions) {
            let caption = exp
                .as_ref()
                .map_or(piece.prompt.as_str(), |e| e.caption.as_str());
            captions.push((caption, !piece.refs.is_empty(), exp.is_some()));
        }
        let written: Vec<_> = captions.iter().map(|&(c, _, magic)| (c, magic)).collect();
        self.verify_captions(&written, plan.verify)?;
        let ids = caption_ids(&self.rules.tokenizer, &captions)?;
        let n = job.n;
        let mut painted = Vec::with_capacity(n * job.pieces.len());
        for (k, (piece, exp)) in job.pieces.iter().zip(&expansions).enumerate() {
            let seed = u64::from(job.seed).wrapping_add((k * n) as u64);
            for image in self.paint(plan, piece, &ids[k], (seed, n), &job.finish)? {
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
        plan: &Plan,
        piece: &Piece,
        token_ids: &[u32],
        (seed, n): (u64, usize),
        finish: &Finish,
    ) -> Result<Vec<Image>, Error> {
        let (gen_w, gen_h) = plan.size;
        let grid_h = gen_h / PIXELS_PER_OUTPUT_TOKEN;
        let grid_w = gen_w / PIXELS_PER_OUTPUT_TOKEN;
        let has_refs = !piece.refs.is_empty();
        let num_text = token_ids.len();
        let use_cfg = (plan.guidance - 1.0).abs() > 1e-6;
        let empty_ids = match use_cfg {
            true => Some(prompt_ids(&self.rules.tokenizer, "", has_refs)?),
            false => None,
        };
        let (ref_latents, ref_grids) = self.encode_references(&piece.refs)?;
        let num_ref: usize = ref_grids.iter().map(|&(h, w)| h * w).sum();
        let refs = (ref_latents.as_slice(), num_ref);
        let (c, u) = self.condition_pair(token_ids, empty_ids.as_deref(), refs)?;
        let conds = |(bucket, pad, cond_h, img_ind): Projected, text: usize| {
            let meta = pack_step_meta(pad, text, &ref_grids, bucket, grid_h, grid_w);
            StepConds::new(cond_h, img_ind, meta)
        };
        let cond = conds(c, num_text);
        let uncond = empty_ids.zip(u).map(|(ids, u)| conds(u, ids.len()));

        let denoise = Denoise {
            cond,
            uncond,
            sched: plan.sched,
            steps: plan.steps,
            guidance: plan.guidance,
            seed,
            grid: (grid_h, grid_w),
        };
        let finish = |rgb| finish.finish(piece, rgb);
        let images = if self.offload {
            let mut latents = Vec::with_capacity(n);
            for sample_i in 0..n {
                latents.push(self.denoise(&denoise, sample_i)?);
            }
            self.cond_model = None;
            self.adaln_model = None;
            self.step_model = None;
            let decode = |z: Vec<f32>| {
                self.wanted()?;
                self.vae_decode((grid_h, grid_w), &z)
            };
            pipelined(latents, decode, finish)?
        } else {
            let make = |sample_i| {
                let z = self.denoise(&denoise, sample_i)?;
                self.wanted()?;
                self.vae_decode((grid_h, grid_w), &z)
            };
            pipelined(0..n, make, finish)?
        };
        if self.offload {
            self.vae.clear_half(Half::Decoder);
        }
        Ok(images)
    }

    /// Denoises sample `sample_i` of one prompt from its seeded noise.
    fn denoise(&mut self, d: &Denoise, sample_i: usize) -> Result<Vec<f32>, Error> {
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
            self.wanted()?;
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
            let (single, cached);
            let mod_all = match self.hook.is_none() {
                true => {
                    let first = idx / chunk * chunk;
                    let ts: Vec<f32> = (first..(first + chunk).min(steps))
                        .map(|i| sched.at(i, steps))
                        .collect();
                    cached = self.mods.get(adaln_m, &ts, hidden, layers)?;
                    Input::Resident(&cached[idx - first])
                }
                false => {
                    single = compute_adaln_mods(adaln_m, &[t_curr], hidden, layers)?;
                    Input::Host(&single[0])
                }
            };
            let early = TURBO_STEPS.saturating_sub(self.late_steps());
            let late = early < TURBO_STEPS && idx * TURBO_STEPS >= early * steps;
            let step_m = self.step_model.as_mut().expect("step model");
            step_m.use_variant(usize::from(late));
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

    /// VAE cache bytes allowed now: held plus free, less margin.
    fn vae_budget(&self) -> u64 {
        let free = sizer::free(&self.settings).unwrap_or_else(sizer::host_headroom);
        (self.vae.bytes() + free).saturating_sub(self.vae_reserve)
    }

    /// Decodes latents `z` with the cached decoder for a grid.
    fn vae_decode(
        &mut self,
        (grid_h, grid_w): (usize, usize),
        z: &[f32],
    ) -> Result<RgbImage, Error> {
        let (dir, settings, overrides) = (&self.dir, &self.settings, &self.overrides);
        let shape = &self.opts.shape;
        let open = || {
            VaeDecoder::open(dir, [grid_h, grid_w], settings, overrides, shape).map(Vae::Decoder)
        };
        let key = (Half::Decoder, grid_h, grid_w);
        let budget = self.vae_budget();
        let Vae::Decoder(dec) = self.vae.get(key, budget, open)? else {
            return Err("VAE cache holds an encoder under a decoder key".into());
        };
        let decoded = dec.decode(z);
        if decoded.is_err() {
            self.vae.remove(key);
        }
        decoded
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

/// Handle to an [`Ideogram46`] worker thread.
pub struct Ideogram46Worker {
    worker: Worker<Ideogram46>,
    /// Checks requests before they wait for the worker.
    rules: Rules,
    queue: Arc<Queue>,
}

/// Spawns [`Ideogram46`] on a dedicated worker thread.
pub fn spawn(
    dir: PathBuf,
    settings: Settings,
    overrides: Overrides,
    opts: IdeogramOptions,
    progress: Progress,
) -> Result<Ideogram46Worker, Error> {
    opts.hive.warn_missing(&progress);
    let worker = Worker::spawn(move || {
        let mut pipe = Ideogram46::open(dir, settings, overrides, opts, &progress)?;
        if pipe.opts.warm {
            pipe.warm()?;
        }
        progress.note("ideogram-4.6 loaded");
        Ok(pipe)
    })?;
    let rules = worker.run(|p| p.rules.clone())?;
    let queue = Queue::new(rules.opts.wait);
    Ok(Ideogram46Worker {
        worker,
        rules,
        queue,
    })
}

impl GenerateImage for Ideogram46Worker {
    fn sizes(&self) -> Sizes {
        let largest = self.rules.opts.largest;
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
        let plan = check(req, &self.rules)?;
        let ticket = self.queue.admit(plan.units)?;
        // Decoding and Hive run here, not on the worker.
        let job = Job::prepare(req, plan, &self.rules.opts.hive)?;
        let client = Peer::current();
        self.worker.run(move |p| {
            let started = Instant::now();
            let painted = p.serve(job, client);
            if painted.is_ok() {
                ticket.ran(started.elapsed());
            }
            painted
        })?
    }
}

impl Tokens for Ideogram46Worker {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.rules.tokenizer.encode_special(text)
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.rules.tokenizer.decode(ids)
    }
}
