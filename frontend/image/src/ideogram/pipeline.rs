//! End-to-end Ideogram 4.6 dev text-to-image and image-to-image pipeline.

use crate::http::Refused;
use crate::ideogram::intake::{Job, Piece};
use crate::ideogram::magic::mode::{fetch_adapter, has_adapter, open_engine, planned_bytes};
use crate::ideogram::magic::{Ask, Expansion, Fault, MagicEngine, lowest_terms_aspect};
use crate::ideogram::overlap::pipelined;
use crate::ideogram::queue::{Queue, Ticket, Work};
use crate::ideogram::request::{Plan, Rules, caption_ids, check, drawable};
use crate::ideogram::safety::HiveKeys;
use crate::ideogram::schedule::{
    AE_SCALE_FACTOR, LogitNormalSchedule, MAX_REF_TOKENS, MAX_TEXT_TOKENS, PIXELS_PER_OUTPUT_TOKEN,
    TURBO_ALPHA, TURBO_MU, TURBO_STD, TURBO_STEPS, plan_tokens,
};
use crate::ideogram::step::{
    Mods, Projected, StepConds, compute_adaln_mods, pack_step_meta, project_cond, run_step,
    text_inputs,
};
use crate::ideogram::vae::{Half, Lru, Vae, VaeDecoder, VaeEncoder};
use crate::ideogram::verifier::CaptionVerifier;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tessera_bundle::Overrides;
use tessera_bundle::family::ideogram46::{Layout, WeightPlan};
use tessera_engine::form::BF16_FORM;
use tessera_engine::ideogram46::{IN_CHANNELS, MAX_ADALN_STEPS, REF_ROWS, STEP_ROWS, TEXT_ROWS};
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::{Compute, Input, Knobs, Model, Recipe, Settings, Site, Tensor, sizer};
use tessera_http::{Drain, Peer};
use tessera_overlay::OverlaySpec;
use tessera_tasks::api::{
    GenerateImage, Image, ImageRequest, InvalidRequest, Painted, RenderInfo, Revision, Sizes,
    Tokens,
};
use tessera_tasks::flow::{Hook, Scripted, Step};
use tessera_tasks::klein::noise;
use tessera_tasks::vision::RgbImage;
use tessera_tasks::{Error, Worker};
use tessera_tokenize::hf::Hf;

mod expand;
mod refs;
mod sample;
mod warm;

type RefEncoded = (Vec<f32>, Vec<(usize, usize)>);

/// Why an Auto mode server stopped running Magic Prompt.
pub(super) const MAGIC_FAILED: &str = "magic prompt could not open on this server";

pub use crate::ideogram::magic::mode::MagicMode;

/// Default K: INT8 QK, BF16 PV held the PSNR gate.
const LATE_ATTENTION_STEPS: usize = 5;
/// The VAE cache leaves memory over this divisor free.
const VAE_MARGIN: u64 = 10;

/// Configuration for opening an [`Ideogram46`] pipeline.
#[derive(Clone, Debug)]
pub struct IdeogramOptions {
    pub largest: usize,
    /// Returned pixel limit. Zero permits the source dimensions.
    pub output_pixels: usize,
    /// Packed reference latents kept per model, in bytes.
    pub ref_cache_bytes: usize,
    pub text_cache_bytes: usize,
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
    /// Concurrent local Magic Prompt generations.
    pub magic_slots: usize,
    /// Shares local slots across HTTP requests. Batching may change captions.
    pub magic_cross_batch: bool,
    /// Target-verified suffix tokens for single-slot Magic Prompt.
    pub magic_lookahead: usize,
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
            output_pixels: 0,
            text_cache_bytes: 2 * MAX_TEXT_TOKENS * 4608 * size_of::<f32>(),
            ref_cache_bytes: MAX_REF_TOKENS
                * tessera_engine::ideogram46::REF_CHANNELS as usize
                * size_of::<f32>(),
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
            magic_slots: 1,
            magic_cross_batch: false,
            magic_lookahead: 0,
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
    weights: WeightPlan,
    vae: Lru<Vae>,
    encoded_refs: refs::RefCache,
    text_cache: sample::TextCache,
    /// Free bytes the VAE cache leaves for other growth.
    vae_reserve: u64,
    mods: Mods,
    magic: expand::MagicSlot,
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
        let t = &self.weights.text;
        let pins = t
            .pins
            .clone()
            .native_activations()
            .site(Site::Residual, BF16_FORM);
        let recipe = Recipe {
            pins,
            compute: Compute::Bf16,
            shape: self.opts.shape.clone(),
            ..Recipe::default()
        };
        let count = t.graph.weights.len() as u32;
        let mut model = Model::open(t.graph.clone(), &recipe, &self.settings)?;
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
        let t = &self.weights.dit;
        let hidden = t.config.hidden as usize;
        let layers = t.config.layers as usize;
        let c_recipe = Recipe {
            pins: t
                .cond
                .pins
                .clone()
                .native_activations()
                .site(Site::Residual, BF16_FORM),
            compute: Compute::Bf16,
            shape: self.opts.shape.clone(),
            ..Recipe::default()
        };
        let dry = tessera_engine::check::active() || tessera_engine::sizer::counting();
        let c_cnt = t.cond.graph.weights.len() as u32;
        let mut cond = Model::open(t.cond.graph.clone(), &c_recipe, &self.settings)?
            .bucketed(&[TEXT_ROWS, REF_ROWS]);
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
                .clone()
                .native_activations()
                .site(Site::Residual, BF16_FORM),
            compute: Compute::Bf16,
            shape: self.opts.shape.clone(),
            ..Recipe::default()
        };
        let a_cnt = t.adaln.graph.weights.len() as u32;
        let mut adaln =
            Model::open(t.adaln.graph.clone(), &a_recipe, &self.settings)?.bucketed(&[STEP_ROWS]);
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
                .clone()
                .native_activations()
                .site(Site::Residual, BF16_FORM),
            compute: Compute::Bf16,
            shape: early,
            ..Recipe::default()
        };
        let s_cnt = t.step.graph.weights.len() as u32;
        let mut step_m = Model::open(t.step.graph.clone(), &s_recipe, &self.settings)?;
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
            self.rules.local.clone(),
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
        if opts.magic_cross_batch && opts.magic_slots < 2 {
            return Err("--magic-prompt-cross-batch needs at least two local slots".into());
        }
        if opts.magic_lookahead > 0 && (opts.magic_slots != 1 || opts.magic_prefix_cache) {
            return Err("Magic Prompt lookup needs one slot and a private KV cache".into());
        }
        let max_img = plan_tokens(opts.largest)?;
        if opts.magic_slots == 0 || u32::try_from(opts.magic_slots).is_err() {
            return Err("--magic-prompt-slots needs a nonzero u32 slot count".into());
        }
        fetch_adapter(&dir, &opts.magic_mode, &settings, progress)?;
        let tokenizer = Arc::new(Hf::open(&dir.join("tokenizer/tokenizer.json"))?);
        let max_cond = MAX_TEXT_TOKENS + MAX_REF_TOKENS;

        let platform = tessera_engine::sizer::platform(&settings);
        let mut opts = opts;
        opts.shape = super::fused_knobs(&opts.shape)?;
        let layout = match platform.mxfp8_tile() {
            None => Layout::Portable,
            Some(_) if super::tiled_blocks(&opts.shape, &platform.arch) => Layout::Tiled,
            Some(_) => Layout::Flat,
        };
        let will_magic =
            matches!(opts.magic_mode, MagicMode::Local | MagicMode::Auto) && has_adapter(&dir);
        let dry = tessera_engine::check::active() || tessera_engine::sizer::counting();
        // Keep shared text shards warm until Magic Prompt loads.
        let keep = (will_magic && !dry)
            .then(|| tessera_checkpoint::keep_page_cache(&dir.join("text_encoder")));
        let weights = WeightPlan::open(
            &dir,
            [
                MAX_TEXT_TOKENS as u64,
                MAX_REF_TOKENS as u64,
                max_cond as u64,
                max_img as u64,
            ],
            [&opts.transformer_dtype, &opts.text_encoder_dtype],
            layout,
            &overrides,
            &opts.loras,
        )?;
        let stages = weights.stages;
        opts.transformer_dtype.clone_from(&weights.dit_dtype);
        opts.text_encoder_dtype.clone_from(&weights.text_dtype);
        progress.note(&weights.summary());
        let attention = match (opts.fp8_attention, opts.fp8_attention_steps) {
            (true, _) => "INT8 QK / FP8 PV".into(),
            (false, 0) => "BF16".into(),
            (false, k) => format!("BF16, late INT8 QK / BF16 PV ({k}/{TURBO_STEPS})"),
        };
        progress.note(&format!("Ideogram attention policy: {attention}"));
        let mut magic = 0;
        let mut local = None;
        let mut magic_planned = true;
        if matches!(opts.magic_mode, MagicMode::Local | MagicMode::Auto) && has_adapter(&dir) {
            match planned_bytes(
                &dir,
                (platform.memory, platform.integrated, &stages),
                &opts,
                &overrides.under("text_encoder"),
            ) {
                Ok((bytes, context)) => {
                    magic = bytes;
                    local = Some(Arc::new(context));
                }
                Err(e) if opts.magic_mode == MagicMode::Auto => {
                    progress.note(&format!("magic prompt off: {e}"));
                    magic_planned = false;
                }
                Err(e) => return Err(e),
            }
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
            _ if !magic_planned => Err(MAGIC_FAILED),
            MagicMode::Off => Err("magic prompt is off on this server"),
            MagicMode::Auto if !has_adapter(&dir) => Err("this server has no Magic Prompt adapter"),
            _ => Ok(()),
        };
        let mut rules = Rules::new(opts.clone(), max_img, magic, tokenizer);
        rules.local = local;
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
            hidden: weights.dit.config.hidden as usize,
            layers: weights.dit.config.layers as usize,
            weights,
            vae: Lru::default(),
            encoded_refs: refs::RefCache::default(),
            text_cache: Default::default(),
            vae_reserve: platform.memory / VAE_MARGIN,
            mods: Mods::default(),
            magic: Default::default(),
            offload,
            keep_magic,
            hook,
            client: None,
        };
        if !offload {
            pipe.text_encoder = Some(pipe.open_text_encoder(progress)?);
            if pipe.rules.magic().is_ok() {
                pipe.magic.set(pipe.open_magic(progress)?);
            }
            if will_magic && pipe.magic.get().is_none() {
                pipe.rules.disable_magic(MAGIC_FAILED);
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

    /// Installs a native step hook, returning its predecessor.
    pub fn replace_hook(&mut self, hook: Option<Box<dyn Hook>>) -> Option<Box<dyn Hook>> {
        std::mem::replace(&mut self.hook, hook)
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
    fn condition(&mut self, ids: &[u32], refs: (Vec<f32>, usize)) -> Result<Projected, Error> {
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
        refs: (Vec<f32>, usize),
    ) -> Result<(Projected, Option<Projected>), Error> {
        let (cond, uncond) = self.encode_text_pair(ids, uncond_ids)?;
        self.open_dit()?;
        let cond_m = self.cond_model.as_mut().expect("cond model");
        let cond = project_cond(cond_m, Input::Host(&cond), refs, self.hidden)?;
        let uncond = match uncond {
            Some(u) => Some(project_cond(
                cond_m,
                Input::Host(&u),
                (Vec::new(), 0),
                self.hidden,
            )?),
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
    fn serve(
        &mut self,
        mut job: Job,
        client: Option<Peer>,
        ticket: &Ticket,
    ) -> Result<Vec<Painted>, Error> {
        if Drain::stopped() {
            let stopping = "the server is stopping: retry on another one";
            return Err(Refused::new(503, "server_shutting_down", stopping).into());
        }
        self.client = client;
        let painted = self.run_job(&mut job, None, None, Some(ticket));
        self.client = None;
        painted
    }

    /// Fails once the client left: nobody reads the answer.
    fn wanted(&self) -> Result<(), Error> {
        super::wanted(self.client.as_ref())
    }

    /// Denoises sample `sample_i` of one prompt from its seeded noise.
    fn denoise(
        &mut self,
        d: &Denoise,
        sample_i: usize,
        initial: Option<&[f32]>,
        ticket: Option<&Ticket>,
    ) -> Result<Tensor, Error> {
        let (grid_h, grid_w) = d.grid;
        let img_rows = grid_h * grid_w;
        let (steps, sched) = (d.steps, &d.sched);
        let chunk = MAX_ADALN_STEPS as usize;
        let (hidden, layers) = (self.hidden, self.layers);
        let width = img_rows * IN_CHANNELS as usize;
        let values = match initial {
            Some(batch) => batch[sample_i * width..(sample_i + 1) * width].to_vec(),
            None => noise(u64::from(d.seed.wrapping_add(sample_i as u32)), width),
        };
        let mut z = Tensor::f32(vec![img_rows, IN_CHANNELS as usize], values);
        let mut moved: Option<f32> = None;
        let mut mods = None;
        for idx in 0..steps {
            self.wanted()?;
            let first = idx / chunk * chunk;
            if first == idx {
                let ts: Vec<_> = (first..first.saturating_add(chunk).min(steps))
                    .map(|k| sched.at(k, steps))
                    .collect();
                let model = self.adaln_model.as_mut().expect("adaln model");
                let cache = self.mods.get(model, &ts, hidden, layers)?;
                mods = Some((ts, cache));
            }
            let (times, cache) = mods.as_ref().expect("the current chunk");
            let scheduled = times[idx - first];
            let t_curr = moved.take().unwrap_or(scheduled);
            let mut step_ctx = Step {
                index: idx,
                steps,
                sigma: t_curr,
                next: sched.at(idx + 1, steps),
                side: grid_w.max(grid_h),
                grid_width: grid_w,
                grid_height: grid_h,
                channels: IN_CHANNELS as usize,
            };
            if let Some(h) = self.hook.as_deref_mut() {
                h.before(&step_ctx, z.view_mut().as_f32_mut()?)?;
                finite(z.floats()?, "before hook")?;
            }
            let single;
            let mod_all = if t_curr.to_bits() == scheduled.to_bits() {
                Input::Resident(&cache[idx - first])
            } else {
                let model = self.adaln_model.as_mut().expect("adaln model");
                single = compute_adaln_mods(model, &[t_curr], hidden, layers)?;
                Input::Host(&single[0])
            };
            let early = TURBO_STEPS.saturating_sub(self.late_steps());
            let late = early < TURBO_STEPS
                && (idx as u128) * TURBO_STEPS as u128 >= early as u128 * steps as u128;
            let step_m = self.step_model.as_mut().expect("step model");
            step_m.use_variant(usize::from(late));
            let pos_v = run_step(step_m, &d.cond, &z, mod_all)?;
            let mut v = match &d.uncond {
                Some(uncond) => {
                    let mut base = run_step(step_m, uncond, &z, mod_all)?;
                    for (b, p) in base
                        .view_mut()
                        .as_f32_mut()?
                        .iter_mut()
                        .zip(pos_v.floats()?)
                    {
                        *b += d.guidance * (p - *b);
                    }
                    base
                }
                None => pos_v,
            };
            if let Some(h) = self.hook.as_deref_mut() {
                h.after(
                    &mut step_ctx,
                    z.view_mut().as_f32_mut()?,
                    v.view_mut().as_f32_mut()?,
                )?;
                moved = Some(step_ctx.checked_next()?);
                finite(v.floats()?, "velocity hook")?;
                finite(z.floats()?, "after hook")?;
            }
            let dt = step_ctx.next - t_curr;
            for (zi, vi) in z.view_mut().as_f32_mut()?.iter_mut().zip(v.floats()?) {
                *zi += dt * vi;
            }
            if let Some(h) = self.hook.as_deref_mut() {
                h.integrated(&step_ctx, z.view_mut().as_f32_mut()?)?;
            }
            if self.hook.is_some() || idx + 1 == steps || d.uncond.is_some() {
                finite(z.floats()?, "Euler integration")?;
            }
            if let Some(t) = ticket {
                t.completed(d.work);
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

pub(super) fn finite(x: &[f32], stage: &str) -> Result<(), Error> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err(format!("non-finite output from {stage}").into());
    }
    Ok(())
}

/// What every sample of one prompt shares while denoising.
struct Denoise {
    cond: Rc<StepConds>,
    uncond: Option<Rc<StepConds>>,
    sched: LogitNormalSchedule,
    steps: usize,
    guidance: f32,
    seed: u32,
    work: f64,
    grid: (usize, usize),
}

/// Handle to an [`Ideogram46`] worker thread.
pub struct Ideogram46Worker {
    worker: Worker<Ideogram46>,
    /// Checks requests before they wait for the worker.
    rules: Rules,
    queue: Arc<Queue>,
    shared: Option<expand::Shared>,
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
    let (rules, shared, reserve) = worker.run(|p| {
        let local = matches!(p.magic.get().as_deref(), Some(MagicEngine::Local(_)));
        let remote = matches!(
            p.opts.magic_mode,
            MagicMode::Remote { .. } | MagicMode::Hosted { .. }
        );
        if remote && p.magic.get().is_none() {
            p.magic.set(p.open_magic(&Progress::default())?);
        }
        let shared = (remote || (!p.offload && local && p.opts.magic_cross_batch))
            .then(|| expand::Shared::new(p.magic.clone(), p.opts.magic_slots));
        Ok::<_, Error>((p.rules.clone(), shared, p.vae_reserve))
    })??;
    let queue = Queue::new(rules.opts.wait, reserve);
    Ok(Ideogram46Worker {
        worker,
        shared,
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
        let queued = self.prepare(req, false)?;
        queued.run(&self.worker, |p, job, client, ticket| {
            p.serve(job, client, ticket)
        })
    }

    fn expand(&self, req: &ImageRequest) -> Result<Vec<Revision>, Error> {
        if req.magic_prompt == Some(false) || req.n > 1 {
            return Err(InvalidRequest("expand_only requires Magic Prompt and n=1".into()).into());
        }
        let mut queued = self.prepare(req, true)?;
        let seed = req.seed;
        if let Some((expanded, _)) = queued.job.expanded.take() {
            return revisions(expanded, seed);
        }
        queued.run(&self.worker, move |p, mut job, client, ticket| {
            p.client = client;
            let start = Instant::now();
            let result = p.expand_job(&mut job);
            p.client = None;
            let elapsed = start.elapsed();
            ticket.ran(elapsed, elapsed);
            revisions(result?, seed)
        })
    }
}

fn revisions(expanded: Vec<Option<Expansion>>, seed: u32) -> Result<Vec<Revision>, Error> {
    expanded
        .into_iter()
        .enumerate()
        .map(|(i, e)| {
            let e = e.ok_or_else(|| Refused::new(503, "service_unavailable", MAGIC_FAILED))?;
            Ok(Revision {
                seed: seed.wrapping_add(i as u32),
                revised_prompt: e.caption,
                brief: e.brief,
            })
        })
        .collect()
}

struct Queued {
    job: Job,
    ticket: Ticket,
    client: Option<Peer>,
    waited: Duration,
    wait: Duration,
}

impl Queued {
    fn run<R: Send + 'static>(
        self,
        worker: &Worker<Ideogram46>,
        f: impl FnOnce(&mut Ideogram46, Job, Option<Peer>, &Ticket) -> Result<R, Error> + Send + 'static,
    ) -> Result<R, Error> {
        let Self {
            job,
            ticket,
            client,
            waited,
            wait,
        } = self;
        let peer = client.clone();
        let ready = Instant::now();
        worker.run_while(
            || {
                super::wanted(peer.as_ref())?;
                if Drain::stopped() {
                    return Err(Refused::new(
                        503,
                        "server_shutting_down",
                        "the server is stopping",
                    )
                    .into());
                }
                crate::ideogram::queue::deadline(wait, waited + ready.elapsed())
            },
            move |p| f(p, job, client, &ticket),
        )?
    }
}

impl Ideogram46Worker {
    fn prepare(&self, req: &ImageRequest, only: bool) -> Result<Queued, Error> {
        let mut plan = check(req, &self.rules)?;
        if only {
            if !plan.use_magic {
                return Err(Refused::new(503, "service_unavailable", MAGIC_FAILED).into());
            }
            plan.require_magic = true;
            plan.restores.fill(false);
        }
        let ticket = self.queue.admit(Work {
            dit: if only { 0.0 } else { plan.units },
            bytes: plan.bytes,
            // Shared expansions enforce their own FIFO wait deadline.
            prompts: if plan.use_magic && self.shared.is_none() {
                req.batch.len() + 1
            } else {
                0
            },
        })?;
        // Decoding and Hive run here, not on the worker.
        let mut job = Job::prepare(
            req,
            plan,
            &self.rules.opts.hive,
            &self.rules.opts.magic_mode,
        )?;
        let client = Peer::current();
        let mut waited = Duration::ZERO;
        if job.plan.use_magic
            && let Some(shared) = &self.shared
        {
            waited = shared.prepare(&self.rules, &mut job, client.as_ref(), &ticket)?;
        }
        Ok(Queued {
            job,
            ticket,
            client,
            waited,
            wait: self.rules.opts.wait,
        })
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
