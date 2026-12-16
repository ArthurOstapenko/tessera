//! End-to-end Ideogram 4.6 dev text-to-image and image-to-image pipeline.

use crate::http::Refused;
use crate::ideogram::intake::{Job, Piece};
use crate::ideogram::magic::mode::{has_adapter, open_engine, plan_local, ready_adapter};
use crate::ideogram::magic::{Ask, Fault, MagicEngine, Rewrite, lowest_terms_aspect};
use crate::ideogram::overlap::pipelined;
use crate::ideogram::queue::{Queue, Ticket, Work};
use crate::ideogram::request::Request;
use crate::ideogram::request::{MOST_GUIDANCE, Plan, Rules, caption_ids, check, drawable};
use crate::ideogram::safety::HiveKeys;
use crate::ideogram::schedule::{
    AE_SCALE_FACTOR, LogitNormalSchedule, MAX_REF_TOKENS, MAX_TEXT_TOKENS, PIXELS_PER_OUTPUT_TOKEN,
    TURBO_ALPHA, TURBO_MU, TURBO_STD, TURBO_STEPS, plan_tokens,
};
use crate::ideogram::step::{
    Mods, Projected, StepConds, compute_adaln_mods, pack_step_meta, project_cond, run_step,
    text_inputs,
};
use crate::ideogram::vae::{Half, Key, Lru, Vae};
use crate::ideogram::verifier::CaptionVerifier;
use crate::ideogram::{RenderInfo, Revision};
use std::mem::take;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tessera_bundle::Overrides;
use tessera_bundle::family::ideogram46::{Layout, WeightPlan};
use tessera_bundle::family::qwen3_vl::check_magic_forms;
use tessera_engine::codec::RgbImage;
use tessera_engine::form::BF16_FORM;
use tessera_engine::ideogram46::{IN_CHANNELS, MAX_ADALN_STEPS, REF_ROWS, STEP_ROWS, TEXT_ROWS};
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::{Compute, Input, Knobs, Model, Recipe, Settings, Site, Tensor, sizer};
use tessera_http::{Drain, Peer};
use tessera_overlay::OverlaySpec;
use tessera_tasks::api::{
    self, GenerateImage, Image, ImageRequest, Painted, ReservedImages, Shown, Sizes, Started,
    Tokens,
};
use tessera_tasks::flow::{Hook, Scripted, Step};
use tessera_tasks::klein::noise;
use tessera_tasks::{Error, Worker};
use tessera_tokenize::hf::Hf;

mod adapters;
mod expand;
use expand::update_work;
mod refs;
pub(super) mod room;
mod sample;
pub(crate) use sample::Show;
use sample::{Partials, Streamed, reserve};
pub(super) mod warm;
#[cfg(test)]
mod warm_test;

type RefEncoded = (Vec<f32>, Vec<(usize, usize)>);

/// Why an Auto mode server stopped running Magic Prompt.
pub(super) const MAGIC_FAILED: &str = "magic prompt could not open on this server";

pub use crate::ideogram::magic::mode::MagicMode;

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
    pub device_euler: bool,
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
    /// Last K/12 steps on INT8 QK attention, `None` by chip.
    pub fp8_attention_steps: Option<usize>,
    pub snapback: bool,
    pub verify_caption: bool,
    pub hive: HiveKeys,
    pub loras: Vec<OverlaySpec>,
    pub adapters: tessera_overlay::adapters::Options,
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
            device_euler: false,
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
            magic_dtype: "mxfp8".into(),
            magic_head_dtype: "mxfp8".into(),
            magic_grammar: cfg!(feature = "guided"),
            magic_slots: 1,
            magic_cross_batch: false,
            magic_lookahead: 0,
            magic_prefix_cache: false,
            fp8_attention: false,
            fp8_attention_steps: None,
            snapback: true,
            verify_caption: true,
            hive: HiveKeys::default(),
            loras: Vec::new(),
            adapters: Default::default(),
            script: None,
            shape: Knobs::default(),
            warm: false,
            // openai-python waits 600 s for an answer by default.
            wait: Duration::from_secs(600),
        }
    }
}

impl IdeogramOptions {
    /// Refuses settings that no host or request can use.
    pub(crate) fn check(&self) -> Result<(), Error> {
        if !(0.0..=MOST_GUIDANCE).contains(&self.guidance) {
            let got = self.guidance;
            return Err(format!("--guidance must be 0 to {MOST_GUIDANCE}, got {got}").into());
        }
        let preset = self.adapters.defaults.as_ref().and_then(|d| d.guidance);
        if let Some(got) = preset.filter(|g| *g > MOST_GUIDANCE) {
            return Err(format!(
                "--image-lora-defaults guidance must be 0 to {MOST_GUIDANCE}, got {got}"
            )
            .into());
        }
        if self.magic_cross_batch && self.magic_slots < 2 {
            return Err("--magic-prompt-cross-batch needs at least two local slots".into());
        }
        if self.magic_lookahead > 0 && (self.magic_slots != 1 || self.magic_prefix_cache) {
            return Err("Magic Prompt lookup needs one slot and a private KV cache".into());
        }
        let remote = !self.magic_mode.local() && self.magic_mode != MagicMode::Off;
        if self.magic_lookahead > 0 && remote {
            return Err("--magic-prompt-lookahead needs the local Magic Prompt".into());
        }
        if self.fp8_attention && self.fp8_attention_steps.is_some() {
            return Err("--fp8-attention-steps conflicts with --fp8-attention".into());
        }
        if self.device_euler && super::Rounding::of(&self.shape).bf16_velocity() == 1 {
            return Err(
                "--device-euler keeps the velocity in f32: unset ideogram:bf16_velocity".into(),
            );
        }
        if self.magic_slots == 0 || u32::try_from(self.magic_slots).is_err() {
            return Err("--magic-prompt-slots needs a nonzero u32 slot count".into());
        }
        // Bad flags stop Auto too: it turns off for memory.
        let flags = ["--magic-prompt-dtype", "--magic-prompt-head-dtype"];
        for (flag, form) in flags
            .into_iter()
            .zip([&self.magic_dtype, &self.magic_head_dtype])
        {
            if tessera_engine::form::named(form).is_none() {
                return Err(format!("unknown {flag} `{form}`").into());
            }
        }
        check_magic_forms(&self.magic_dtype, &self.magic_head_dtype, flags)?;
        if self.magic_mode.local() && self.magic_grammar && !cfg!(feature = "guided") {
            return Err("magic_grammar needs tessera-image built with the `guided` feature".into());
        }
        Ok(())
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
    /// Steps of 12 on the late attention plan.
    late: usize,
    weights: WeightPlan,
    variants: tessera_overlay::adapters::Pool<adapters::Variant>,
    dynamic: Option<adapters::Branches>,
    disk_key: Option<(String, tessera_overlay::adapters::Selection)>,
    disk_hit: std::cell::Cell<bool>,
    vae: Lru<Vae>,
    encoded_refs: refs::RefCache,
    text_cache: sample::TextCache,
    /// Free bytes the VAE cache leaves for other growth.
    vae_reserve: u64,
    host_reserve: u64,
    queue: Arc<Queue>,
    board: Arc<adapters::Board>,
    mods: Mods,
    integration: Option<[Model; 3]>,
    magic: expand::MagicSlot,
    offload: bool,
    /// Whether offload leaves Magic Prompt open between requests.
    keep_magic: bool,
    /// Resident plans kept for other models in the same load.
    probes: Option<Box<warm::Probes>>,
    pub hook: Option<Box<dyn Hook>>,
    /// The running job's client: the job stops once it leaves.
    client: Option<Peer>,
    /// The device check's growth and free bytes.
    planned: Option<[u64; 2]>,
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

        let adaln = self.open_adaln(&step.progress(), dry)?;
        let step_m = self.open_step(&step.progress(), dry)?;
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
            self.rules.local.clone(),
        )
    }

    /// Opens an Ideogram 4.6 repository from `dir`.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        overrides: Overrides,
        mut opts: IdeogramOptions,
        progress: &Progress,
    ) -> Result<Self, Error> {
        opts.check()?;
        let max_img = plan_tokens(opts.largest)?;
        ready_adapter(&dir, &opts, &settings, progress)?;
        let tokenizer = Arc::new(Hf::open(&dir.join("tokenizer/tokenizer.json"))?);
        let max_cond = MAX_TEXT_TOKENS + MAX_REF_TOKENS;

        let platform = tessera_engine::sizer::platform(&settings);
        super::widen_carveout(&settings, &platform.arch)?;
        opts.shape = super::fused_knobs(&opts.shape)?;
        let layout = match platform.mxfp8_tile() {
            None => Layout::Portable,
            Some(_) if super::tiled_blocks(&opts.shape, &platform.arch) => Layout::Tiled,
            Some(_) => Layout::Flat,
        };
        let will_magic = opts.magic_mode.local() && has_adapter(&dir);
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
        let mut magic = 0;
        let mut local = None;
        let mut magic_planned = true;
        // Discrete cards plan Magic Prompt once the stages are sized.
        if will_magic && platform.integrated {
            let budget = (platform.memory, true, &stages[..], 0);
            match plan_local(&dir, budget, &opts, &overrides, progress)? {
                Some((bytes, context)) => (magic, local) = (bytes, Some(Arc::new(context))),
                None => magic_planned = false,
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
        rules.dimensions(&weights.dit.config, offload);
        rules.vae_host = weights.vae_host;
        rules.local = local;
        rules.catalog = opts
            .adapters
            .directory
            .as_deref()
            .map(tessera_overlay::adapters::Catalog::open)
            .transpose()?
            .map(|c| c.named(Arc::clone(&weights.dit.modules)));
        let limit = opts.adapters.resident.unwrap_or(platform.memory / 4);
        let host_reserve = if platform.integrated {
            platform.memory.min(sizer::host_headroom())
        } else {
            sizer::host_headroom()
        } / VAE_MARGIN;
        let queue = Queue::new(opts.wait, host_reserve);
        let late = super::late_steps(opts.fp8_attention_steps, opts.fp8_attention, &platform.arch);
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
            late,
            weights,
            variants: tessera_overlay::adapters::Pool::new(limit),
            dynamic: None,
            disk_key: None,
            disk_hit: std::cell::Cell::new(false),
            vae: Lru::new(platform.integrated),
            encoded_refs: refs::RefCache::default(),
            text_cache: Default::default(),
            vae_reserve: platform.memory / VAE_MARGIN,
            host_reserve,
            queue,
            board: Default::default(),
            mods: Mods::default(),
            integration: None,
            magic: Default::default(),
            offload,
            keep_magic,
            probes: None,
            hook,
            client: None,
            planned: None,
        };
        let o = &pipe.opts;
        let late = o.fp8_attention_steps;
        let attention = super::attention_policy(&o.shape, o.fp8_attention, late, &platform)?;
        progress.note(&format!("Ideogram attention policy: {attention}"));
        if will_magic && !platform.integrated {
            pipe.plan_beside(platform.memory, progress)?;
        }
        if dry {
            pipe.probes = Some(pipe.plan_stages(progress)?);
        } else if !offload {
            pipe.text_encoder = Some(pipe.open_text_encoder(progress)?);
            if pipe.rules.magic().is_ok() {
                match pipe.open_magic(progress) {
                    Ok(engine) => pipe.magic.set(engine),
                    Err(e) if pipe.opts.magic_mode == MagicMode::Auto => {
                        progress.note(&format!("magic prompt off: {e}"));
                    }
                    Err(e) => return Err(e),
                }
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
            (true, true) => Err(api::Refused(text, "prompt").into()),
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
        (self.client, self.planned) = (client, None);
        let painted = self.run_job(&mut job, None, None, Some(ticket));
        self.client = None;
        painted.map_err(|e| self.spent(e))
    }

    /// Fails once the client left: nobody reads the answer.
    fn wanted(&self) -> Result<(), Error> {
        super::wanted(self.client.as_ref())
    }

    /// Whether caches on the device hold host memory.
    fn unified(&self) -> bool {
        self.vae.shared() || sizer::free(&self.settings).is_none()
    }

    /// Host bytes caches may fill beside the reserve and queue.
    fn spare(&self) -> u64 {
        let kept = self.host_reserve.saturating_add(self.queue.queued());
        sizer::host_headroom().saturating_sub(kept)
    }

    /// Host bytes held by caches that `make_room` can drop.
    fn evictable(&self) -> u64 {
        let small = self
            .text_cache
            .bytes
            .saturating_add(self.encoded_refs.bytes);
        let mut bytes = self.vae.packed_bytes().saturating_add(small as u64);
        if self.unified() {
            bytes = bytes.saturating_add(self.vae.bytes() + self.variants.held());
        }
        bytes
    }

    /// Drops cached memory, cheapest first, until admitted work fits.
    fn make_room(&mut self) {
        let mut short = self.queue.need().saturating_sub(sizer::host_headroom());
        if short > 0 {
            let small = take(&mut self.text_cache).bytes + take(&mut self.encoded_refs).bytes;
            short = short.saturating_sub(small as u64);
        }
        let unified = self.unified();
        short = short.saturating_sub(self.vae.shed(short, unified));
        if unified && short > 0 {
            self.variants
                .trim(self.variants.held().saturating_sub(short));
        }
    }

    /// Tells admission what the caches and variant pool hold.
    fn publish(&self) {
        self.queue.cache(self.evictable());
        self.post();
    }

    fn open_vae(&mut self, key: Key) -> Result<&mut Vae, Error> {
        let kept = self.host_reserve.saturating_add(self.queue.queued());
        let budget = self.vae.budget(
            (sizer::free(&self.settings), self.vae_reserve),
            (sizer::host_headroom(), kept),
        );
        self.vae.open(
            key,
            budget,
            &self.dir,
            &self.settings,
            &self.overrides,
            &self.opts.shape,
        )
    }

    /// Decodes latents `z` with the cached decoder for a grid.
    fn vae_decode(
        &mut self,
        (grid_h, grid_w): (usize, usize),
        z: &[f32],
    ) -> Result<RgbImage, Error> {
        let key = (Half::Decoder, grid_h, grid_w);
        let Vae::Decoder(dec) = self.open_vae(key)? else {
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

/// State that every sample of one prompt shares while denoising.
struct Denoise {
    cond: Rc<StepConds>,
    uncond: Option<Rc<StepConds>>,
    sched: LogitNormalSchedule,
    steps: usize,
    guidance: f32,
    seed: u64,
    work: f64,
    grid: (usize, usize),
    partial: Option<Partials>,
}

/// Handle to an [`Ideogram46`] worker thread.
pub struct Ideogram46Worker {
    worker: Arc<Worker<Ideogram46>>,
    /// Checks requests before they wait for the worker.
    rules: Rules,
    queue: Arc<Queue>,
    board: Arc<adapters::Board>,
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
    adapters::probe_disk(&opts)?;
    let worker = Worker::spawn(move || {
        let mut pipe = Ideogram46::open(dir, settings, overrides, opts, &progress)?;
        if pipe.opts.warm && !sizer::counting() {
            pipe.warm()?;
        }
        pipe.size_device(&progress)?;
        pipe.check_adapters(&progress)?;
        pipe.note_euler(&progress);
        pipe.publish();
        progress.note("ideogram-4.6 loaded");
        Ok(pipe)
    })?;
    let (rules, shared, queue, board) = worker.run(|p| {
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
        let rules = p.rules.clone();
        Ok::<_, Error>((rules, shared, p.queue.clone(), p.board.clone()))
    })??;
    Ok(Ideogram46Worker {
        worker: Arc::new(worker),
        shared,
        rules,
        queue,
        board,
    })
}

impl GenerateImage for Ideogram46Worker {
    fn any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn available(&self) -> bool {
        self.worker.alive()
    }

    fn sizes(&self) -> Sizes {
        let largest = self.rules.opts.largest;
        Sizes {
            step: PIXELS_PER_OUTPUT_TOKEN,
            largest,
            default: largest.min(1024),
            rectangular: true,
        }
    }

    fn takes_requests(&self) -> bool {
        true
    }

    fn supports_edits(&self) -> bool {
        true
    }

    fn generate(
        &self,
        prompt: &str,
        n: usize,
        seed: u64,
        [width, height]: [usize; 2],
    ) -> Result<Vec<Image>, Error> {
        let req = ImageRequest {
            prompt: prompt.to_string(),
            n,
            seed,
            size: Some((width, height)),
            ..ImageRequest::default()
        };
        self.generate_request(&req)
    }

    fn generate_request(&self, req: &ImageRequest) -> Result<Vec<Image>, Error> {
        let painted = self.generate_painted(req)?;
        Ok(painted.into_iter().map(|p| p.image).collect())
    }

    fn generate_painted(&self, req: &ImageRequest) -> Result<Vec<Painted>, Error> {
        Ok(self.reserved_images(req)?.0)
    }

    fn reserved_images(&self, req: &ImageRequest) -> Result<ReservedImages, Error> {
        self.prepare(req, false)?.run(&self.worker, reserve)
    }

    fn start(&self, req: &ImageRequest) -> Result<Box<dyn Started>, Error> {
        let queued = self.prepare(req, false)?;
        let worker = self.worker.clone();
        Ok(Box::new(Streamed { worker, queued }))
    }
}

impl Ideogram46Worker {
    /// Rewrites prompts without sampling pictures.
    pub fn expand(&self, req: &ImageRequest) -> Result<Vec<Revision>, Error> {
        if Request::read(req)?.knobs.magic_prompt == Some(false) || req.n > 1 {
            let why = "expand_only requires Magic Prompt and n=1";
            return Err(api::Refused(why.into(), "expand_only").into());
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

fn revisions(expanded: Vec<Rewrite>, seed: u64) -> Result<Vec<Revision>, Error> {
    expanded
        .into_iter()
        .enumerate()
        .map(|(i, e)| {
            let Rewrite::Expanded(e) = e else {
                return Err(Refused::new(503, "service_unavailable", MAGIC_FAILED).into());
            };
            Ok(Revision {
                seed: seed.wrapping_add(i as u64),
                revised_prompt: e.caption,
                brief: e.brief,
            })
        })
        .collect()
}

struct Queued<J = Job> {
    job: J,
    ticket: Ticket,
    client: Option<Peer>,
    waited: Duration,
}

impl<J: Send + 'static> Queued<J> {
    fn run<R: Send + 'static>(
        self,
        worker: &Worker<Ideogram46>,
        f: impl FnOnce(&mut Ideogram46, J, Option<Peer>, Ticket) -> Result<R, Error> + Send + 'static,
    ) -> Result<R, Error> {
        let Self {
            job,
            ticket,
            client,
            waited,
        } = self;
        let (peer, late) = (client.clone(), ticket.clock());
        let ready = Instant::now();
        worker.run_while(
            || {
                super::awaited(peer.as_ref())?;
                late(waited + ready.elapsed())
            },
            move |p| {
                ticket.started();
                p.make_room();
                p.publish();
                let out = f(p, job, client, ticket);
                p.publish();
                out
            },
        )?
    }
}

impl Ideogram46Worker {
    fn prepare(&self, req: &ImageRequest, only: bool) -> Result<Queued, Error> {
        if !self.available() {
            return Err(tessera_tasks::worker::Stopped("the image worker stopped").into());
        }
        let client = Peer::current();
        super::wanted(client.as_ref())?;
        let plan = if only {
            super::request::server_plan(req, &self.rules, true)?
        } else {
            check(req, &self.rules)?
        };
        let mut bytes = plan.bytes;
        if let Some(s) = &plan.selection {
            // A cold variant opens a second DiT.
            let dit = self.board.cold(s)?;
            bytes.worker = bytes.worker.saturating_add(dit);
        }
        let work = Work {
            dit: plan.units,
            bytes,
            // Shared expansions enforce their own FIFO wait deadline.
            prompts: if plan.use_magic && self.shared.is_none() {
                req.batch.len() + 1
            } else {
                0
            },
        };
        let ticket = self.queue.admit(work)?;
        // Decoding and Hive run here, not on the worker.
        let mut job = Job::prepare(
            req,
            plan,
            &self.rules.opts.hive,
            &self.rules.opts.magic_mode,
        )?;
        ticket.prepared();
        let mut waited = Duration::ZERO;
        if job.plan.use_magic
            && let Some(shared) = &self.shared
        {
            waited = shared.prepare(
                &self.rules,
                &mut job,
                client.as_ref(),
                &ticket,
                &self.worker,
            )?;
        }
        Ok(Queued {
            job,
            ticket,
            client,
            waited,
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
