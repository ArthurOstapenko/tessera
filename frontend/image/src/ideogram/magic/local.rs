//! The local LoRA-merged Qwen3-VL Magic Prompt engine and its worker.

use super::schema::{CallKind, GuideCache};
use super::{
    Accept, Ask, Expansion, Fault, GenDefaults, IMAGE_TOKENS, SystemPrompts, chat_text,
    control_token, encode_jpeg, expand_as_trained, planned_context,
};
use crate::ideogram::pipeline::IdeogramOptions;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, mpsc};
use std::time::Instant;
use tessera_bundle::family::qwen3_vl::{load_magic_vision, magic_vlm};
use tessera_bundle::{DecoderVision, Overrides};
use tessera_engine::form::BF16_FORM;
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::{
    Batch, Compute, Engine, Event, Fair, Knobs, Reason, Recipe, Request, Sampling, Settings, Site,
};
use tessera_tasks::guided::guides;
use tessera_tasks::vision::synthetic_rgb;
use tessera_tasks::{Error, VisionTower};
use tessera_tokenize::hf::Hf;

type Reply = mpsc::Sender<Result<(String, usize), Fault>>;

struct LocalCall {
    kind: CallKind,
    system_prompt: String,
    user_text: String,
    images: Vec<Vec<u8>>,
    seed: Option<u64>,
    most: usize,
    reply: Reply,
}

/// The text model's `max_position_embeddings`.
fn max_positions(text_dir: &Path, overrides: &Overrides) -> Result<usize, Error> {
    let raw = overrides.merged("config.json", &text_dir.join("config.json"))?;
    let cfg: Value = serde_json::from_str(&raw)?;
    cfg.pointer("/text_config/max_position_embeddings")
        .or_else(|| cfg.get("max_position_embeddings"))
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .ok_or_else(|| "text encoder config has no max_position_embeddings".into())
}

/// Rows of the longest system prompt turn.
fn system_rows(tokenizer: &Hf, prompts: &SystemPrompts) -> Result<usize, Error> {
    let mut longest = 0;
    for system in prompts.all() {
        longest = longest.max(tokenizer.encode_special(&chat_text(system, "", 0))?.len());
    }
    Ok(longest)
}

/// Builds the LoRA-merged text engine for a given context.
struct Opener {
    text_dir: PathBuf,
    lora_dir: PathBuf,
    /// Kept rows past one answer's context, for finished prompts.
    spare: usize,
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
    /// Opens the text engine with room for `context` rows.
    fn open(&self, context: usize, progress: &Progress) -> Result<Opened, String> {
        let checking = tessera_engine::check::active();
        let dry = checking || tessera_engine::sizer::counting();
        let loaded = magic_vlm(
            &self.text_dir,
            &self.lora_dir,
            [1, context as u64],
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
        if self.spare > 0 {
            recipe.share_kept(context + self.spare);
        }
        let count = bundle.graph.weights.len() as u32;
        let mut engine = Engine::open(bundle.graph, context, &recipe, &self.settings)
            .map_err(|e| e.to_string())?;
        if checking {
            engine.warm_at(64, true, 64).map_err(|e| e.to_string())?;
            engine.warm_at(1, false, 64).map_err(|e| e.to_string())?;
        }
        if !dry {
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

/// The Magic Prompt worker thread's state.
struct Worker {
    opener: Opener,
    tokenizer: Hf,
    stop: Vec<u32>,
    vision: VisionTower,
    guides: Option<GuideCache>,
    defaults: GenDefaults,
    /// Rows the engine holds now, and the most calls need.
    context: [usize; 2],
}

impl Worker {
    fn prepare(&self, call: &LocalCall) -> Result<Request, Error> {
        let text = chat_text(&call.system_prompt, &call.user_text, call.images.len());
        let ids = self.tokenizer.encode_special(&text)?;
        let (tokens, visual) = if call.images.is_empty() {
            (ids, None)
        } else {
            let (exp, vis) = self.vision.encode(ids, &call.images)?;
            (exp, Some(vis))
        };
        let guide = match &self.guides {
            Some(g) => Some(g.guide(call.kind)?),
            None => None,
        };
        Ok(Request {
            tokens,
            max_tokens: call.most,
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
            visual,
            think: None,
            think_phase: None,
        })
    }

    fn decode(
        &self,
        batch: &mut Batch<'_>,
        (request, kind): (Request, CallKind),
    ) -> Result<(String, usize), Fault> {
        let (rows, most) = (request.tokens.len(), request.max_tokens);
        let (ev_tx, ev_rx) = mpsc::channel();
        batch.submit(request, Box::new(move |e| ev_tx.send(e).is_ok()));
        let mut ids = Vec::new();
        let (mut end, mut kept, mut first) = (None, 0, None);
        let start = Instant::now();
        loop {
            let more = batch
                .step()
                .map_err(|e| Fault::Service(e.to_string().into()))?;
            for ev in ev_rx.try_iter() {
                match ev {
                    Event::Kept(n) => kept = n,
                    Event::Token(id) => {
                        first.get_or_insert_with(|| start.elapsed());
                        ids.push(id);
                    }
                    Event::Done(reason) => end = Some(reason),
                    _ => {}
                }
            }
            if !more {
                break;
            }
        }
        let first = first.unwrap_or_default().as_secs_f64();
        let rest = start.elapsed().as_secs_f64() - first;
        Progress::default().note(&format!(
            "magic prompt {}: {rows} prompt rows, {kept} kept, {} tokens, first {first:.3} s, \
             then {:.2} ms/token",
            kind.name(),
            ids.len(),
            1e3 * rest / ids.len().saturating_sub(1).max(1) as f64
        ));
        let stopped = ids.last().is_some_and(|id| self.stop.contains(id));
        let fault = match end {
            Some(Reason::Guide) => "the grammar rejected the answer".into(),
            Some(Reason::Context | Reason::Length) if !stopped => {
                return Err(Fault::Long(format!("the answer passed {most} tokens")));
            }
            _ => {
                let text = self.tokenizer.decode(&ids);
                match control_token(&self.tokenizer, &text) {
                    Some(token) => format!("the answer holds the control token {token}"),
                    None => return Ok((text, ids.len())),
                }
            }
        };
        Err(Fault::Answer(fault))
    }

    /// Answers calls. The engine grows once, for an edit.
    fn serve(mut self, mut engine: Engine, rx: mpsc::Receiver<LocalCall>) {
        let mut held = None;
        loop {
            let grow = {
                let mut batch = Batch::new(&mut engine, Box::new(Fair));
                batch.reuse();
                self.answer(&mut batch, &rx, held.take())
            };
            let Some((call, request)) = grow else {
                return;
            };
            drop(engine);
            let [_, full] = self.context;
            engine = match self.opener.open(full, &Progress::default()) {
                Ok(opened) => opened.engine,
                Err(e) => {
                    let why = format!("magic prompt cannot grow to {full} rows: {e}");
                    let _ = call.reply.send(Err(Fault::Service(why.into())));
                    return;
                }
            };
            Progress::default().note(&format!("magic prompt grew to {full} rows for edits"));
            self.context[0] = full;
            held = Some((call, request));
        }
    }

    /// Answers calls until one needs a larger engine.
    fn answer(
        &self,
        batch: &mut Batch<'_>,
        rx: &mpsc::Receiver<LocalCall>,
        mut held: Option<(LocalCall, Request)>,
    ) -> Option<(LocalCall, Request)> {
        loop {
            let (call, request) = match held.take() {
                Some(h) => h,
                None => {
                    let call = rx.recv().ok()?;
                    match self.prepare(&call) {
                        Ok(request) => (call, request),
                        Err(e) => {
                            let _ = call.reply.send(Err(Fault::Service(e)));
                            continue;
                        }
                    }
                }
            };
            let need = request.tokens.len() + request.max_tokens;
            let [now, full] = self.context;
            let reply = match need {
                n if n <= now => self.decode(batch, (request, call.kind)),
                n if n <= full => return Some((call, request)),
                n => Err(Fault::Service(
                    format!("magic prompt needs {n} rows, above {full}").into(),
                )),
            };
            let _ = call.reply.send(reply);
        }
    }
}

/// Local LoRA-merged Qwen3-VL Magic Prompt with persistent Prefix KV Cache.
pub struct LocalMagicPrompt {
    prompts: SystemPrompts,
    tx: Mutex<Option<mpsc::Sender<LocalCall>>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for LocalMagicPrompt {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.tx.lock() {
            guard.take();
        }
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
    ) -> Result<Self, Error> {
        let prompts = SystemPrompts::load(lora_dir)?;
        let defaults = GenDefaults::load(lora_dir)?;
        if defaults.repetition_penalty != 1.0 {
            return Err(format!(
                "local magic prompt cannot apply repetition_penalty={}",
                defaults.repetition_penalty
            )
            .into());
        }
        let max_rows = max_positions(text_dir, overrides)?;
        let tokenizer = Hf::open_dir(lora_dir)?;
        let system = system_rows(&tokenizer, &prompts)?;
        let context = planned_context(&tokenizer, &prompts)?;
        let [t2i, full] = context;
        if full > max_rows {
            return Err(format!(
                "magic prompt plans {full} rows, above max_position_embeddings {max_rows}"
            )
            .into());
        }
        let opener = Opener {
            text_dir: text_dir.to_path_buf(),
            lora_dir: lora_dir.to_path_buf(),
            spare: if opts.magic_prefix_cache { system } else { 0 },
            shape: opts.shape.clone(),
            weight_dtype: opts.magic_dtype.clone(),
            head_dtype: opts.magic_head_dtype.clone(),
            masked: opts.magic_grammar && cfg!(feature = "guided"),
            overrides: overrides.clone(),
            settings: settings.clone(),
        };
        let progress = progress.clone();
        let check_scope = tessera_engine::check::current_scope();
        let sizer_scope = tessera_engine::sizer::current_scope();
        let (tx, rx) = mpsc::channel::<LocalCall>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let handle = std::thread::Builder::new()
            .name("tessera-magic-prompt".into())
            .spawn(move || {
                let run_scoped = move |f: Box<dyn FnOnce() -> Result<_, String>>| {
                    let f = || match sizer_scope {
                        Some(scope) => scope.run(f),
                        None => f(),
                    };
                    match check_scope {
                        Some(scope) => scope.run(f),
                        None => f(),
                    }
                };
                let init = move || -> Result<_, String> {
                    let dry = tessera_engine::check::active() || tessera_engine::sizer::counting();
                    let step = progress.step("magic prompt", Unit::Items, None);
                    let opened = opener.open(t2i, &step.progress())?;
                    let vision = if dry {
                        None
                    } else {
                        // References shrink to 1024 px, so plan no larger.
                        let mut desc = opened.vision.clone();
                        desc.max_pixels = desc.max_pixels.min(IMAGE_TOKENS * 32 * 32);
                        desc.max_merged = desc.max_merged.min(IMAGE_TOKENS);
                        let lora = opener.lora_dir.clone();
                        let tower = VisionTower::open_with(
                            desc.clone(),
                            opener.settings.clone(),
                            move || load_magic_vision(&desc, &lora).map_err(|e| e.to_string()),
                        );
                        Some(tower.map_err(|e| e.to_string())?)
                    };
                    let cache = if opener.masked && !dry {
                        let words = opened.engine.words().ok_or("magic graph takes no masks")?;
                        let vocab = guides(&opened.tokenizer, &opened.stop, words)
                            .map_err(|e| e.to_string())?;
                        Some(GuideCache::build(vocab).map_err(|e| e.to_string())?)
                    } else {
                        None
                    };
                    step.finish();
                    Ok((opener, opened, vision, cache))
                };
                let (opener, opened, vision, cache) = match run_scoped(Box::new(init)) {
                    Ok(v) => {
                        let _ = ready_tx.send(Ok(()));
                        v
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let Some(vision) = vision else {
                    return;
                };
                let worker = Worker {
                    opener,
                    tokenizer: opened.tokenizer,
                    stop: opened.stop,
                    vision,
                    guides: cache,
                    defaults,
                    context,
                };
                worker.serve(opened.engine, rx);
            })?;
        ready_rx
            .recv()
            .map_err(|_| Error::from("magic prompt thread exited during startup"))?
            .map_err(Error::from)?;
        Ok(Self {
            prompts,
            tx: Mutex::new(Some(tx)),
            worker: Some(handle),
        })
    }

    fn generate(
        &self,
        kind: CallKind,
        [system_prompt, user_text]: [&str; 2],
        images: &[Vec<u8>],
        (seed, most): (Option<u64>, usize),
    ) -> Result<(String, usize), Fault> {
        let (tx, rx) = mpsc::channel();
        let stopped = || Fault::Service("magic prompt worker stopped".into());
        let sender = self.tx.lock().map_err(|_| stopped())?;
        let call = LocalCall {
            kind,
            system_prompt: system_prompt.to_string(),
            user_text: user_text.to_string(),
            images: images.to_vec(),
            seed,
            most,
            reply: tx,
        };
        sender
            .as_ref()
            .ok_or_else(stopped)?
            .send(call)
            .map_err(|_| stopped())?;
        drop(sender);
        rx.recv().map_err(|_| stopped())?
    }

    /// Runs two-token brief and edit calls, to warm both.
    pub fn warm(&self) -> Result<(), Error> {
        let image = encode_jpeg(&synthetic_rgb(256, 256, 0))?;
        let edit = (CallKind::Edit, &self.prompts.image_to_image, vec![image]);
        let brief = (
            CallKind::Brief,
            &self.prompts.text_to_image_brief,
            Vec::new(),
        );
        for (kind, system, images) in [brief, edit] {
            match self.generate(kind, [system, "a cat"], &images, (Some(0), 2)) {
                Err(Fault::Service(e)) => return Err(e),
                _ => continue,
            }
        }
        Ok(())
    }

    /// Whether the worker thread still runs.
    pub fn alive(&self) -> bool {
        self.worker.as_ref().is_some_and(|w| !w.is_finished())
    }

    /// Expands a T2I or I2I prompt into Ideogram 4.6 JSON.
    pub fn expand(&self, ask: &Ask, accept: &Accept) -> Result<Expansion, Error> {
        let call = |kind, text: [&str; 2], images: &[Vec<u8>], seed, most| {
            self.generate(kind, text, images, (seed, most))
        };
        expand_as_trained(&call, &self.prompts, ask, accept)
    }
}
