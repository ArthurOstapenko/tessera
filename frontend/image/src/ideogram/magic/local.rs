//! The local LoRA-merged Qwen3-VL Magic Prompt engine and its worker.

use super::mode::{LORA_SUBFOLDER, planned_bytes, ready_adapter};
use super::schema::{CallKind, GuideCache};
use super::{
    Accept, Allowance, Ask, BRIEF_TOKENS, Completion, Expansion, Fault, GenDefaults, IMAGE_TOKENS,
    LocalContext, RAW_TOKENS, REFERENCE_MAX_SIDE_PX, Unavailable, control_token, encode_jpeg,
    expand_as_trained, i2i_user_text, parse_brief, t2i_user_turn,
};
use crate::ideogram::pipeline::IdeogramOptions;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

mod decode;
use tessera_bundle::family::qwen3_vl::{load_magic_vision, magic_vlm};
use tessera_bundle::{DecoderVision, Overrides};
use tessera_engine::codec::synthetic_rgb;
use tessera_engine::form::BF16_FORM;
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::{
    Batch, Compute, Engine, Event, Fair, Knobs, Reason, Recipe, Request, Sampling, Settings, Site,
};
use tessera_tasks::guided::guides;
use tessera_tasks::{Error, VisionTower};
use tessera_tokenize::hf::Hf;

type Reply = mpsc::Sender<Result<Completion, Error>>;

struct LocalCall {
    kind: CallKind,
    ids: Vec<u32>,
    rows: usize,
    images: Vec<Vec<u8>>,
    seed: Option<u64>,
    limit: Allowance,
    reply: Reply,
    peer: Option<tessera_http::Peer>,
}

impl LocalCall {
    fn wanted(&self) -> Result<(), Error> {
        crate::ideogram::wanted(self.peer.as_ref())
    }
}

/// Builds the LoRA-merged text engine for a given context.
struct Opener {
    text_dir: PathBuf,
    lora_dir: PathBuf,
    plan: Arc<LocalContext>,
    slots: usize,
    lookahead: usize,
    shape: Knobs,
    weight_dtype: String,
    head_dtype: String,
    masked: bool,
    overrides: Overrides,
    settings: Settings,
}

struct Opened {
    engine: Engine,
    tokenizer: Hf,
    stop: Vec<u32>,
    vision: DecoderVision,
}

impl Opener {
    fn new(
        [text_dir, lora_dir]: [&Path; 2],
        opts: &IdeogramOptions,
        overrides: &Overrides,
        settings: &Settings,
        plan: Arc<LocalContext>,
    ) -> Self {
        Self {
            text_dir: text_dir.to_path_buf(),
            lora_dir: lora_dir.to_path_buf(),
            slots: opts.magic_slots,
            lookahead: opts.magic_lookahead,
            plan,
            shape: opts.shape.clone(),
            weight_dtype: opts.magic_dtype.clone(),
            head_dtype: opts.magic_head_dtype.clone(),
            masked: opts.magic_grammar,
            overrides: overrides.clone(),
            settings: settings.clone(),
        }
    }

    /// Opens the text engine with room for `context` rows.
    fn open(&self, context: usize, progress: &Progress) -> Result<Opened, String> {
        let dry = tessera_engine::sizer::counting();
        let loaded = magic_vlm(
            &self.text_dir,
            &self.lora_dir,
            [self.slots as u64, context as u64],
            Some(&self.weight_dtype),
            Some(&self.head_dtype),
            self.masked,
            &self.overrides,
        )
        .map_err(|e| e.to_string())?;
        let bundle = loaded.bundle;
        let pins = bundle.pins.unwrap_or_default();
        let mut recipe = Recipe {
            pins: pins.native_activations().site(Site::Residual, BF16_FORM),
            compute: Compute::Bf16,
            shape: self.shape.clone(),
            kept: Engine::paged_layout(),
            config: bundle.config.clone(),
            ..Recipe::default()
        };
        tessera_engine::keep_bf16_kept(&mut recipe);
        // Spare rows let a new answer share kept prompt rows.
        if self.plan.spare > 0 {
            recipe.share_kept(context + self.plan.spare);
        }
        let count = bundle.graph.weights.len() as u32;
        let mut engine = Engine::open(bundle.graph, context, &recipe, &self.settings)
            .map_err(|e| e.to_string())?;
        if dry {
            let rows = engine.chunk(None).min(context);
            engine
                .warm_at(rows, true, context)
                .map_err(|e| e.to_string())?;
            engine
                .warm_at(self.slots, false, context)
                .map_err(|e| e.to_string())?;
        } else {
            bundle
                .weights
                .each_counted(progress, count, |_| None, |at, w| engine.load_weight(at, w))
                .map_err(|e| e.to_string())?;
        }
        Ok(Opened {
            engine,
            tokenizer: bundle.tokenizer,
            stop: bundle.stop,
            vision: loaded.vision_desc,
        })
    }
}

/// Plans both local runners from checkpoint headers.
pub(crate) fn plan(
    dir: &Path,
    opts: &IdeogramOptions,
    overrides: &Overrides,
    settings: &Settings,
    progress: &Progress,
    context: Arc<LocalContext>,
) -> Result<(Engine, tessera_engine::Model), Error> {
    use tessera_bundle::family::qwen3_vl::rules_for;
    use tessera_engine::qwen3_vl::{VisionConfig, vision_stacked_program};
    use tessera_engine::{Dtype, Linear, Model};
    let text = dir.join("text_encoder");
    let lora = dir.join(super::mode::LORA_SUBFOLDER);
    let opener = Opener::new([&text, &lora], opts, overrides, settings, context);
    let opened = opener.open(opener.plan.initial, progress)?;
    let config = overrides
        .config(&text, |k| VisionConfig::read(k, IMAGE_TOKENS as u64))?
        .ok_or("missing Magic Prompt vision_config")?;
    let graph = vision_stacked_program::<Linear>(&config);
    let offer = tessera_checkpoint::open(&text, None)?;
    let rules = rules_for(&offer.slices());
    let pins = tessera_bundle::pins(&graph, &*offer, config.depth, &[&rules])?;
    let mut recipe = Recipe {
        pins,
        ..Recipe::default()
    };
    if recipe.pins.is_native() {
        recipe.dtype.push(Dtype::new(":operand", "f32")?);
        recipe.settle();
    }
    let mut tower = Model::open(graph.clone(), &recipe, settings)?;
    crate::ideogram::pipeline::warm::plan_max(&mut tower, &graph)?;
    Ok((opened.engine, tower))
}

/// The Magic Prompt worker thread's state.
struct Worker {
    stopped: Arc<AtomicBool>,
    opener: Opener,
    tokenizer: Hf,
    stop: Vec<u32>,
    vision: VisionTower,
    guides: Option<GuideCache>,
    defaults: GenDefaults,
    context: usize,
}

/// The adapter's sampling defaults, if local runs apply them.
fn local_defaults(lora_dir: &Path) -> Result<GenDefaults, Error> {
    let defaults = GenDefaults::load(lora_dir)?;
    if defaults.repetition_penalty != 1.0 {
        return Err(format!(
            "local magic prompt cannot apply repetition_penalty={}",
            defaults.repetition_penalty
        )
        .into());
    }
    Ok(defaults)
}

pub(crate) fn vision_failure(e: Error, stopped: &AtomicBool) -> Unavailable {
    if e.is::<tessera_tasks::worker::Stopped>() {
        stopped.store(true, Ordering::Release);
    }
    Unavailable(format!("magic prompt vision failed: {e}"))
}

impl Worker {
    /// Opens the engine, vision tower and grammars on this thread.
    fn start(
        opener: Opener,
        context: usize,
        defaults: GenDefaults,
        progress: &Progress,
    ) -> Result<(Self, Engine), String> {
        let step = progress.step("magic prompt", Unit::Items, None);
        let opened = opener.open(context, &step.progress())?;
        let vision = {
            // References shrink to 1024 px, so plan no larger.
            let mut desc = opened.vision.clone();
            desc.max_pixels = desc.max_pixels.min(REFERENCE_MAX_SIDE_PX.pow(2));
            desc.max_merged = desc.max_merged.min(IMAGE_TOKENS);
            let lora = opener.lora_dir.clone();
            let tower = VisionTower::open_with(desc.clone(), opener.settings.clone(), move || {
                load_magic_vision(&desc, &lora).map_err(|e| e.to_string())
            });
            tower.map_err(|e| e.to_string())?
        };
        let guides = if opener.masked {
            let words = opened
                .engine
                .words()
                .ok_or("the magic graph does not take masks")?;
            let vocab =
                guides(&opened.tokenizer, &opened.stop, words).map_err(|e| e.to_string())?;
            Some(GuideCache::build(vocab).map_err(|e| e.to_string())?)
        } else {
            None
        };
        step.finish();
        let worker = Self {
            stopped: Arc::default(),
            opener,
            tokenizer: opened.tokenizer,
            stop: opened.stop,
            vision,
            guides,
            defaults,
            context,
        };
        Ok((worker, opened.engine))
    }

    fn prepare(&self, call: &mut LocalCall) -> Result<Request, Error> {
        call.wanted()?;
        let ids = std::mem::take(&mut call.ids);
        let (tokens, visual) = if call.images.is_empty() {
            (ids, None)
        } else {
            let (exp, vis) = self
                .vision
                .encode(ids, &call.images)
                .map_err(|e| vision_failure(e, &self.stopped))?;
            call.wanted()?;
            (exp, Some(vis))
        };
        if tokens.len() + call.limit.tokens != call.rows {
            return Err("magic prompt vision rows changed after planning".into());
        }
        let guide = match &self.guides {
            Some(g) => Some(g.guide(call.kind)?),
            None => None,
        };
        Ok(Request {
            tokens,
            max_tokens: call.limit.tokens,
            min_tokens: 0,
            stop: self.stop.clone(),
            guide,
            reads: Vec::new(),
            sampling: Sampling {
                temperature: self.defaults.temperature,
                think_temperature: None,
                top_p: self.defaults.top_p,
                top_k: self.defaults.top_k,
                min_p: 0.0,
                seed: call.seed,
            },
            logprobs: None,
            prompt_logprobs: None,
            visual,
            think: None,
            think_phase: None,
        })
    }

    /// Grow before vision. Restore the previous engine on failure.
    fn serve(mut self, mut engine: Engine, rx: mpsc::Receiver<LocalCall>) {
        let mut pending = None;
        loop {
            let grow = {
                let mut batch = Batch::new(&mut engine, Box::new(Fair));
                if self.opener.lookahead > 0 {
                    batch.prompt_lookup(self.opener.lookahead);
                } else if self.opener.plan.spare > 0 {
                    batch.reuse();
                }
                self.answer(&mut batch, &rx, pending.take())
            };
            let Some(call) = grow else {
                return;
            };
            let plan = &self.opener.plan;
            let free = tessera_engine::sizer::free(&self.opener.settings);
            let next = match plan.capacity(self.context, call.rows, free) {
                Ok(next) => next,
                Err(e) => {
                    let _ = call.reply.send(Err(e.into()));
                    continue;
                }
            };
            drop(engine);
            let progress = Progress::default();
            let open = |rows| self.opener.open(rows, &progress).map(|o| o.engine);
            match reopen(self.context, next, open, &self.stopped) {
                Ok(grown) => {
                    engine = grown;
                    self.context = next;
                    progress.note(&format!("magic prompt grew to {next} rows"));
                    pending = Some(call);
                }
                Err((why, restored)) => {
                    let _ = call.reply.send(Err(why.into()));
                    let Some(old) = restored else { return };
                    engine = old;
                }
            }
        }
    }
}

pub(crate) fn reopen<T>(
    now: usize,
    next: usize,
    open: impl Fn(usize) -> Result<T, String>,
    stopped: &AtomicBool,
) -> Result<T, (Unavailable, Option<T>)> {
    open(next).map_err(|e| {
        let why = format!("magic prompt cannot grow to {next} rows: {e}");
        match open(now) {
            Ok(old) => (Unavailable(why), Some(old)),
            Err(e) => {
                stopped.store(true, Ordering::Release);
                (
                    Unavailable(format!("{why}, cannot restore {now} rows: {e}")),
                    None,
                )
            }
        }
    })
}

/// Local LoRA-merged Qwen3-VL Magic Prompt with persistent Prefix KV Cache.
pub(crate) struct LocalMagicPrompt {
    plan: Arc<LocalContext>,
    stopped: Arc<AtomicBool>,
    tx: Option<mpsc::Sender<LocalCall>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for LocalMagicPrompt {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl LocalMagicPrompt {
    /// Opens the LoRA-merged Qwen3-VL engine and vision tower.
    pub fn open(
        [text_dir, lora_dir]: [&Path; 2],
        opts: &IdeogramOptions,
        overrides: &Overrides,
        settings: &Settings,
        progress: &Progress,
        plan: Arc<LocalContext>,
    ) -> Result<Self, Error> {
        let defaults = local_defaults(lora_dir)?;
        let context = plan.initial;
        let opener = Opener::new(
            [text_dir, lora_dir],
            opts,
            overrides,
            settings,
            plan.clone(),
        );
        let progress = progress.clone();
        let (tx, rx) = mpsc::channel::<LocalCall>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let stopped = Arc::new(AtomicBool::new(false));
        let status = stopped.clone();
        let handle = std::thread::Builder::new()
            .name("tessera-magic-prompt".into())
            .spawn(move || {
                let (mut worker, engine) = match Worker::start(opener, context, defaults, &progress)
                {
                    Ok(v) => {
                        let _ = ready_tx.send(Ok(()));
                        v
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                worker.stopped = status;
                worker.serve(engine, rx);
            })?;
        ready_rx
            .recv()
            .map_err(|_| Error::from("magic prompt thread exited during startup"))?
            .map_err(Error::from)?;
        Ok(Self {
            plan,
            stopped,
            tx: Some(tx),
            worker: Some(handle),
        })
    }

    fn generate(
        &self,
        kind: CallKind,
        text: [&str; 2],
        ask: &Ask,
        (seed, limit): (Option<u64>, Allowance),
    ) -> Result<Completion, Error> {
        if ask.sizes.len() != ask.references.len() {
            return Err("magic prompt reference sizes do not match the images".into());
        }
        let (ids, rows) = self.plan.turn(text, ask.sizes, limit.tokens)?;
        let (tx, rx) = mpsc::channel();
        let stopped = || {
            self.stopped.store(true, Ordering::Release);
            Unavailable("magic prompt worker stopped".into())
        };
        let call = LocalCall {
            kind,
            ids,
            rows,
            images: ask.references.to_vec(),
            seed,
            limit,
            reply: tx,
            peer: ask.peer.clone(),
        };
        self.tx
            .as_ref()
            .ok_or_else(stopped)?
            .send(call)
            .map_err(|_| stopped())?;
        // The call ends with its tokens, client or worker.
        rx.recv().unwrap_or_else(|_| Err(stopped().into()))
    }

    /// Runs two-token brief and edit calls, to warm both.
    pub fn warm(&self) -> Result<(), Error> {
        let image = encode_jpeg(&synthetic_rgb(256, 256, 0))?;
        let edit = Ask {
            references: &[image],
            sizes: &[(256, 256)],
            ..Ask::default()
        };
        let prompts = &self.plan.prompts;
        for (kind, system, ask) in [
            (
                CallKind::Brief,
                &prompts.text_to_image_brief,
                Ask::default(),
            ),
            (CallKind::Edit, &prompts.image_to_image, edit),
        ] {
            let limit = Allowance { tokens: 2 };
            self.generate(kind, [system, "a cat"], &ask, (Some(0), limit))?;
        }
        Ok(())
    }

    /// Whether the worker thread still runs.
    pub fn alive(&self) -> bool {
        !self.stopped.load(Ordering::Acquire)
            && self.worker.as_ref().is_some_and(|w| !w.is_finished())
    }

    /// Expands a T2I or I2I prompt into Ideogram 4.6 JSON.
    pub fn expand(&self, ask: &Ask, accept: &Accept) -> Result<Expansion, Error> {
        let call =
            |kind, text: [&str; 2], seed, limit| self.generate(kind, text, ask, (seed, limit));
        expand_as_trained(&call, &self.plan.prompts, ask, accept)
    }
}

/// The local engine on the calling thread, for checks.
#[doc(hidden)]
pub struct MagicBench {
    worker: Worker,
    engine: Engine,
}

impl MagicBench {
    /// Opens the engine as the pipeline does, for any call.
    pub fn open(dir: &Path, opts: &IdeogramOptions, settings: &Settings) -> Result<Self, Error> {
        let progress = Progress::default();
        let platform = tessera_engine::sizer::platform(settings);
        crate::ideogram::widen_carveout(settings, &platform.arch)?;
        let mut opts = opts.clone();
        opts.check()?;
        opts.shape = crate::ideogram::fused_knobs(&opts.shape)?;
        ready_adapter(dir, &opts, settings, &progress)?;
        let overrides = Overrides::default();
        let budget = (platform.memory, platform.integrated, &[][..], 0);
        let (_, plan) = planned_bytes(dir, budget, &opts, &overrides)?;
        // The caption call reads the longest brief.
        let turn = t2i_user_turn("1:1", "");
        let caption = [plan.prompts.text_to_image_caption.as_str(), &turn];
        let (_, most) = plan.turn(caption, &[], BRIEF_TOKENS + RAW_TOKENS)?;
        let rows = most.next_multiple_of(IMAGE_TOKENS).min(plan.limit);
        let lora = dir.join(LORA_SUBFOLDER);
        let defaults = local_defaults(&lora)?;
        let text = dir.join("text_encoder");
        let plan = Arc::new(plan);
        let opener = Opener::new([&text, &lora], &opts, &overrides, settings, plan);
        let (worker, engine) = Worker::start(opener, rows, defaults, &progress)?;
        Ok(Self { worker, engine })
    }

    /// The pipeline's request for `kind`. A caption reads the brief.
    pub fn request(&self, kind: CallKind, ask: &Ask) -> Result<Request, Error> {
        let plan = &self.worker.opener.plan;
        let prompts = &plan.prompts;
        let (system, user, tokens) = match kind {
            CallKind::Brief => (
                &prompts.text_to_image_brief,
                t2i_user_turn(ask.aspect_ratio, ask.prompt),
                BRIEF_TOKENS,
            ),
            CallKind::Caption => (
                &prompts.text_to_image_caption,
                t2i_user_turn(ask.aspect_ratio, ask.prompt),
                RAW_TOKENS,
            ),
            CallKind::Edit => (
                &prompts.image_to_image,
                i2i_user_text(ask.prompt, ask.sizes, true)?,
                RAW_TOKENS,
            ),
        };
        let (ids, rows) = plan.turn([system, &user], ask.sizes, tokens)?;
        let context = self.worker.context;
        if rows > context {
            return Err(format!("the call needs {rows} rows, above the {context} opened").into());
        }
        let mut call = LocalCall {
            kind,
            ids,
            rows,
            images: ask.references.to_vec(),
            seed: ask.seed,
            limit: Allowance { tokens },
            reply: mpsc::channel().0,
            peer: None,
        };
        self.worker.prepare(&mut call)
    }

    pub fn engine(&mut self) -> &mut Engine {
        &mut self.engine
    }

    pub fn tokenizer(&self) -> &Hf {
        &self.worker.tokenizer
    }

    /// The brief inside a brief call's answer.
    pub fn brief(answer: &str) -> Result<String, Error> {
        parse_brief(answer)
    }
}
