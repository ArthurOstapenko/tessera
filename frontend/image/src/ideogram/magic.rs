//! Ideogram 4.6 Magic Prompt: local Qwen3-VL and remote clients.

mod schema;
pub(super) mod thumb;

use image::ImageEncoder;
use image::codecs::png::PngEncoder;
use jpeg_encoder::{ChromaSubsamplingMethod, ColorType, Encoder, SamplingFactor};
use schema::{CallKind, GuideCache};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, mpsc};
use std::time::Duration;
use tessera_bundle::family::qwen3_vl::{load_magic_vision, magic_vlm};
use tessera_bundle::{DecoderVision, Overrides};
use tessera_engine::form::BF16_FORM;
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::{
    Batch, Compute, Engine, Event, Fair, Reason, Recipe, Request, Sampling, Settings, Site,
};
use tessera_http::base64;
use tessera_tasks::guided::guides;
use tessera_tasks::vision::{RgbImage, decode_image};
use tessera_tasks::{Error, VisionTower};
use tessera_tokenize::hf::Hf;
use thumb::thumbnail;

const DEFAULT_MAX_NEW_TOKENS: usize = 4096;
const REFERENCE_MAX_SIDE_PX: usize = 1024;
const REFERENCE_JPEG_QUALITY: u8 = 90;
const MAX_ASPECT_QUOTIENT: usize = 6;
const REMOTE_TIMEOUT: Duration = Duration::from_secs(600);

const ELEM_KEY_ORDER_TEXT: &[&str] = &["type", "bbox", "text", "desc", "color_palette"];
const ELEM_KEY_ORDER_OBJ: &[&str] = &["type", "bbox", "desc", "color_palette"];
const INSTR_KEY_ORDER: &[&str] = &[
    "high_level_instruction",
    "content_change_instructions",
    "content_that_stay_the_same",
    "style_change_instructions",
    "style_that_stay_the_same",
];
const INSTR_ENTRY_ORDER: &[&str] = &["type", "desc"];

/// Expanded prompt result carrying final Ideogram 4.6 caption.
#[derive(Clone, Debug)]
pub struct Expansion {
    pub caption: String,
}

/// System prompts loaded verbatim from `magic_prompt_lora/system_prompts.json`.
#[derive(Clone, Debug)]
pub struct SystemPrompts {
    pub text_to_image_brief: String,
    pub text_to_image_caption: String,
    pub image_to_image: String,
}

impl SystemPrompts {
    /// Reads the three training system prompts from `lora_dir/system_prompts.json`.
    pub fn load(lora_dir: &Path) -> Result<Self, Error> {
        let path = lora_dir.join("system_prompts.json");
        let raw = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let val: Value = serde_json::from_str(&raw)?;
        let get = |k: &str| -> Result<String, Error> {
            val.get(k)
                .and_then(|v| v.get("text"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("system_prompts.json missing `{k}.text`").into())
        };
        Ok(Self {
            text_to_image_brief: get("text_to_image_brief")?,
            text_to_image_caption: get("text_to_image_caption")?,
            image_to_image: get("image_to_image")?,
        })
    }

    fn all(&self) -> [&str; 3] {
        [
            &self.text_to_image_brief,
            &self.text_to_image_caption,
            &self.image_to_image,
        ]
    }
}

/// Sampling parameters read from `magic_prompt_lora/generation_config.json`.
#[derive(Clone, Copy, Debug)]
pub struct GenDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
}

impl GenDefaults {
    /// Reads the file as `GenerationConfig.from_pretrained` does.
    pub fn load(lora_dir: &Path) -> Result<Self, Error> {
        let path = lora_dir.join("generation_config.json");
        let raw = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let v: Value =
            serde_json::from_str(&raw).map_err(|e| format!("{}: {e}", path.display()))?;
        // Absent keys take `transformers` class defaults.
        let num = |k: &str, absent: f64| -> Result<f64, Error> {
            match v.get(k) {
                None => Ok(absent),
                Some(x) => x
                    .as_f64()
                    .ok_or_else(|| format!("{}: `{k}` is not a number", path.display()).into()),
            }
        };
        let sample = match v.get("do_sample") {
            None => false,
            Some(x) => x
                .as_bool()
                .ok_or_else(|| format!("{}: `do_sample` is not a bool", path.display()))?,
        };
        Ok(Self {
            temperature: if sample {
                num("temperature", 1.0)? as f32
            } else {
                0.0
            },
            top_p: num("top_p", 1.0)? as f32,
            top_k: num("top_k", 50.0)? as usize,
            repetition_penalty: num("repetition_penalty", 1.0)? as f32,
        })
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

/// `width:height` reduced by gcd and clamped to `1:6..6:1`.
pub(crate) fn lowest_terms_aspect(width: usize, height: usize) -> Result<String, Error> {
    if width == 0 || height == 0 {
        return Err(format!("image size must be positive, got {width}x{height}").into());
    }
    if width > MAX_ASPECT_QUOTIENT * height {
        return Ok(format!("{MAX_ASPECT_QUOTIENT}:1"));
    }
    if height > MAX_ASPECT_QUOTIENT * width {
        return Ok(format!("1:{MAX_ASPECT_QUOTIENT}"));
    }
    let d = gcd(width, height);
    Ok(format!("{}:{}", width / d, height / d))
}

fn t2i_user_turn(aspect_ratio: &str, text: &str) -> String {
    format!("Aspect ratio: {aspect_ratio}\nPrompt: {text}")
}

fn i2i_user_text(prompt: &str, sizes: &[(usize, usize)]) -> Result<String, Error> {
    let mut lines = Vec::with_capacity(sizes.len());
    for (i, &(w, h)) in sizes.iter().enumerate() {
        lines.push(format!("  image {}: {}", i + 1, lowest_terms_aspect(w, h)?));
    }
    Ok(format!(
        "REFERENCE IMAGE ASPECT RATIOS:\n{}\n\nUSER PROMPT:\n{prompt}",
        lines.join("\n")
    ))
}

/// Qwen chat text with one placeholder per image.
fn chat_text(system_prompt: &str, user_text: &str, images: usize) -> String {
    let mut out = String::with_capacity(system_prompt.len() + user_text.len() + 128);
    out.push_str("<|im_start|>system\n");
    out.push_str(system_prompt);
    out.push_str("<|im_end|>\n<|im_start|>user\n");
    for _ in 0..images {
        out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
    }
    out.push_str(user_text);
    out.push_str("<|im_end|>\n<|im_start|>assistant\n");
    out
}

/// A reference as training shrank it, and its original size.
fn shrink_reference(
    raw: &[u8],
    decoded: Option<&RgbImage>,
) -> Result<(Vec<u8>, (usize, usize)), Error> {
    let owned;
    let im = match decoded {
        Some(im) => im,
        None => {
            owned = decode_image(raw)?;
            &owned
        }
    };
    let size = (im.width, im.height);
    if im.width.max(im.height) <= REFERENCE_MAX_SIDE_PX {
        return Ok((raw.to_vec(), size));
    }
    let small = thumbnail(im, REFERENCE_MAX_SIDE_PX);
    Ok((encode_jpeg(&small)?, size))
}

type Shrunk = (Vec<Vec<u8>>, Vec<(usize, usize)>);

fn shrink_all(references: &[Vec<u8>], decoded: Option<&[RgbImage]>) -> Result<Shrunk, Error> {
    let mut shrunk = Vec::with_capacity(references.len());
    let mut sizes = Vec::with_capacity(references.len());
    for (i, raw) in references.iter().enumerate() {
        let (bytes, size) = shrink_reference(raw, decoded.and_then(|d| d.get(i)))?;
        shrunk.push(bytes);
        sizes.push(size);
    }
    Ok((shrunk, sizes))
}

/// Pillow `save(format="JPEG", quality=90)`: baseline, 4:2:0 averaged chroma.
pub(crate) fn encode_jpeg(im: &RgbImage) -> Result<Vec<u8>, Error> {
    let (width, height) = (u16::try_from(im.width)?, u16::try_from(im.height)?);
    let mut out = Vec::new();
    let mut enc = Encoder::new(&mut out, REFERENCE_JPEG_QUALITY);
    enc.set_sampling_factor(SamplingFactor::R_4_2_0);
    enc.set_chroma_subsampling_method(ChromaSubsamplingMethod::Average);
    enc.encode(&im.pixels, width, height, ColorType::Rgb)
        .map_err(|e| format!("jpeg encode failed: {e}"))?;
    Ok(out)
}

/// `data:image/png` URL of `bytes` decoded to RGB.
fn png_data_url(bytes: &[u8]) -> Result<String, Error> {
    let im = decode_image(bytes)?;
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(
            &im.pixels,
            im.width as u32,
            im.height as u32,
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|e| format!("png encode failed: {e}"))?;
    Ok(format!("data:image/png;base64,{}", base64(&png)))
}

/// Drops surrounding markdown ``` fences if present.
fn strip_code_fences(text: &str) -> String {
    let trimmed = text.trim();
    if !trimmed.starts_with("```") {
        return trimmed.to_string();
    }
    let mut lines: Vec<&str> = trimmed.lines().collect();
    if !lines.is_empty() && lines[0].starts_with("```") {
        lines.remove(0);
    }
    if lines.last().is_some_and(|l| l.trim() == "```") {
        lines.pop();
    }
    lines.join("\n").trim().to_string()
}

fn preview_utf8(s: &str) -> &str {
    &s[..s.floor_char_boundary(s.len().min(500))]
}

/// Extracts `"prompt"` from a brief JSON response.
pub(super) fn parse_brief(response: &str) -> Result<String, Error> {
    let clean = strip_code_fences(response);
    let val: Value = serde_json::from_str(&clean).map_err(|_| {
        format!(
            "qwen3-vl-lora returned invalid brief JSON: {}",
            preview_utf8(&clean)
        )
    })?;
    match val.get("prompt").and_then(Value::as_str) {
        Some(brief) if !brief.trim().is_empty() => Ok(brief.to_string()),
        _ => Err(format!("qwen3-vl-lora returned no brief: {}", preview_utf8(&clean)).into()),
    }
}

/// Removes `aspect_ratio` and element `bbox` keys and reorders element keys.
pub(super) fn parse_t2i_caption(response: &str, strip_bboxes: bool) -> Result<String, Error> {
    let clean = strip_code_fences(response);
    let mut val: Value = serde_json::from_str(&clean).map_err(|_| {
        format!(
            "magic prompt did not return JSON caption: {}",
            preview_utf8(&clean)
        )
    })?;
    let Some(root) = val.as_object_mut() else {
        return Err("magic prompt did not return a JSON object".into());
    };
    root.shift_remove("aspect_ratio");
    if let Some(comp) = root
        .get_mut("compositional_deconstruction")
        .and_then(Value::as_object_mut)
        && let Some(elems) = comp.get_mut("elements").and_then(Value::as_array_mut)
    {
        for elem in elems.iter_mut() {
            let Some(obj) = elem.as_object_mut() else {
                continue;
            };
            if strip_bboxes {
                obj.shift_remove("bbox");
            }
            let mut reordered = Map::new();
            for &k in ELEM_KEY_ORDER_TEXT.iter().chain(ELEM_KEY_ORDER_OBJ.iter()) {
                if !reordered.contains_key(k)
                    && let Some(v) = obj.shift_remove(k)
                {
                    reordered.insert(k.to_string(), v);
                }
            }
            for (k, v) in std::mem::take(obj) {
                reordered.insert(k, v);
            }
            *obj = reordered;
        }
    }
    Ok(serde_json::to_string(&val)?)
}

/// Extracts and orders `{"instruction_caption": {...}}` from an I2I expansion.
fn extract_instruction_caption(response: &str) -> Result<String, Error> {
    let clean = strip_code_fences(response);
    let mut val: Value = serde_json::from_str(&clean).map_err(|_| {
        format!(
            "magic prompt returned invalid I2I JSON: {}",
            preview_utf8(&clean)
        )
    })?;
    let Some(mut ic) = val
        .as_object_mut()
        .and_then(|o| o.shift_remove("instruction_caption"))
        .and_then(|v| match v {
            Value::Object(m) => Some(m),
            _ => None,
        })
    else {
        return Err(format!(
            "magic prompt returned no instruction_caption object: {}",
            preview_utf8(&clean)
        )
        .into());
    };
    let mut ordered = Map::new();
    for &key in INSTR_KEY_ORDER {
        let Some(mut v) = ic.shift_remove(key) else {
            continue;
        };
        if let Some(arr) = v.as_array_mut() {
            for entry in arr.iter_mut() {
                if let Some(eobj) = entry.as_object_mut() {
                    let mut next = Map::new();
                    for &ek in INSTR_ENTRY_ORDER {
                        if let Some(ev) = eobj.shift_remove(ek) {
                            next.insert(ek.to_string(), ev);
                        }
                    }
                    *eobj = next;
                }
            }
        }
        ordered.insert(key.to_string(), v);
    }
    let mut wrapped = Map::new();
    wrapped.insert("instruction_caption".into(), Value::Object(ordered));
    Ok(serde_json::to_string(&Value::Object(wrapped))?)
}

type Reply = mpsc::Sender<Result<String, String>>;

struct LocalCall {
    kind: CallKind,
    system_prompt: String,
    user_text: String,
    images: Vec<Vec<u8>>,
    seed: Option<u64>,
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

/// Caption call rows: prompt, a full brief and answer.
fn base_context(tokenizer: &Hf, prompts: &SystemPrompts) -> Result<usize, Error> {
    let mut longest = 0;
    for system in prompts.all() {
        longest = longest.max(tokenizer.encode_special(&chat_text(system, "", 0))?.len());
    }
    Ok(longest + 2 * DEFAULT_MAX_NEW_TOKENS)
}

/// Builds the LoRA-merged text engine for a given context.
struct Opener {
    text_dir: PathBuf,
    lora_dir: PathBuf,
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
            kept: Engine::paged_layout(),
            config: bundle.config.clone(),
            ..Recipe::default()
        };
        tessera_engine::keep_bf16_kept(&mut recipe);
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

/// Worker state that outlives engine reopens.
struct Worker {
    opener: Opener,
    tokenizer: Hf,
    stop: Vec<u32>,
    vision: VisionTower,
    guides: Option<GuideCache>,
    defaults: GenDefaults,
    max_rows: usize,
}

impl Worker {
    fn prepare(&self, call: &LocalCall) -> Result<Request, String> {
        let text = chat_text(&call.system_prompt, &call.user_text, call.images.len());
        let ids = self
            .tokenizer
            .encode_special(&text)
            .map_err(|e| e.to_string())?;
        let (tokens, visual) = if call.images.is_empty() {
            (ids, None)
        } else {
            let (exp, vis) = self
                .vision
                .encode(ids, &call.images)
                .map_err(|e| e.to_string())?;
            (exp, Some(vis))
        };
        let guide = match &self.guides {
            Some(g) => Some(g.guide(call.kind).map_err(|e| e.to_string())?),
            None => None,
        };
        Ok(Request {
            tokens,
            max_tokens: DEFAULT_MAX_NEW_TOKENS,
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
        request: Request,
        context: usize,
    ) -> Result<String, String> {
        let (ev_tx, ev_rx) = mpsc::channel();
        batch.submit(request, Box::new(move |e| ev_tx.send(e).is_ok()));
        let mut ids = Vec::new();
        let mut end = None;
        loop {
            let more = batch.step().map_err(|e| e.to_string())?;
            for ev in ev_rx.try_iter() {
                match ev {
                    Event::Token(id) => ids.push(id),
                    Event::Done(reason) => end = Some(reason),
                    _ => {}
                }
            }
            if !more {
                break;
            }
        }
        let stopped = ids.last().is_some_and(|id| self.stop.contains(id));
        match end {
            Some(Reason::Guide) => Err("magic prompt grammar rejected the answer".into()),
            Some(Reason::Context) if !stopped => Err(format!(
                "qwen3-vl-lora filled its {context}-row context; response cut off"
            )),
            Some(Reason::Length) if !stopped => Err(format!(
                "qwen3-vl-lora hit max_new_tokens={DEFAULT_MAX_NEW_TOKENS}; response cut off"
            )),
            _ => Ok(self.tokenizer.decode(&ids)),
        }
    }

    /// Answers calls, reopening the engine for longer requests.
    fn serve(self, mut engine: Engine, mut context: usize, rx: mpsc::Receiver<LocalCall>) {
        let mut held: Option<(Request, Reply)> = None;
        loop {
            // Keep one persistent Batch so Prefix KV Cache stays warm.
            let (request, reply) = {
                let mut batch = Batch::new(&mut engine, Box::new(Fair));
                batch.reuse();
                loop {
                    let (request, reply) = match held.take() {
                        Some(h) => h,
                        None => {
                            let Ok(call) = rx.recv() else {
                                return;
                            };
                            match self.prepare(&call) {
                                Ok(r) => (r, call.reply),
                                Err(e) => {
                                    let _ = call.reply.send(Err(e));
                                    continue;
                                }
                            }
                        }
                    };
                    let need = request.tokens.len() + request.max_tokens;
                    if need > self.max_rows {
                        let _ = reply.send(Err(format!(
                            "magic prompt needs {need} rows, over max_position_embeddings {}",
                            self.max_rows
                        )));
                    } else if need > context {
                        break (request, reply);
                    } else {
                        let _ = reply.send(self.decode(&mut batch, request, context));
                    }
                }
            };
            let need = request.tokens.len() + request.max_tokens;
            drop(engine);
            engine = match self.opener.open(need, &Progress::default()) {
                Ok(opened) => {
                    context = need;
                    held = Some((request, reply));
                    opened.engine
                }
                Err(e) => {
                    let _ = reply.send(Err(format!("magic prompt cannot open {need} rows: {e}")));
                    match self.opener.open(context, &Progress::default()) {
                        Ok(opened) => opened.engine,
                        Err(_) => return,
                    }
                }
            };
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
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        text_dir: &Path,
        lora_dir: &Path,
        weight_dtype: &str,
        head_dtype: &str,
        use_grammar: bool,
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
        let base = base_context(&Hf::open_dir(lora_dir)?, &prompts)?.min(max_rows);
        let opener = Opener {
            text_dir: text_dir.to_path_buf(),
            lora_dir: lora_dir.to_path_buf(),
            weight_dtype: weight_dtype.to_string(),
            head_dtype: head_dtype.to_string(),
            masked: use_grammar && cfg!(feature = "guided"),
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
                    let opened = opener.open(base, &step.progress())?;
                    let vision = if dry {
                        None
                    } else {
                        let desc = opened.vision.clone();
                        let lora = opener.lora_dir.clone();
                        let tower = VisionTower::open_with(
                            opened.vision.clone(),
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
                    max_rows,
                };
                worker.serve(opened.engine, base, rx);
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
        system_prompt: &str,
        user_text: &str,
        images: Vec<Vec<u8>>,
        seed: Option<u64>,
    ) -> Result<String, Error> {
        let (tx, rx) = mpsc::channel();
        self.tx
            .lock()
            .map_err(|_| "magic prompt worker poisoned")?
            .as_ref()
            .ok_or("magic prompt worker stopped")?
            .send(LocalCall {
                kind,
                system_prompt: system_prompt.to_string(),
                user_text: user_text.to_string(),
                images,
                seed,
                reply: tx,
            })
            .map_err(|_| "magic prompt worker stopped")?;
        rx.recv()
            .map_err(|_| "magic prompt worker dropped reply")?
            .map_err(Error::from)
    }

    /// Expands a T2I or I2I prompt into Ideogram 4.6 JSON.
    pub fn expand(
        &self,
        prompt: &str,
        aspect_ratio: &str,
        references: &[Vec<u8>],
        decoded_refs: Option<&[RgbImage]>,
        seed: Option<u64>,
    ) -> Result<Expansion, Error> {
        if !references.is_empty() {
            let (shrunk, sizes) = shrink_all(references, decoded_refs)?;
            let user_text = i2i_user_text(prompt, &sizes)?;
            let resp = self.generate(
                CallKind::Edit,
                &self.prompts.image_to_image,
                &user_text,
                shrunk,
                seed,
            )?;
            return Ok(Expansion {
                caption: extract_instruction_caption(&resp)?,
            });
        }
        let user1 = t2i_user_turn(aspect_ratio, prompt);
        let brief_raw = self.generate(
            CallKind::Brief,
            &self.prompts.text_to_image_brief,
            &user1,
            Vec::new(),
            seed,
        )?;
        let brief = parse_brief(&brief_raw)?;
        let user2 = t2i_user_turn(aspect_ratio, &brief);
        let cap_raw = self.generate(
            CallKind::Caption,
            &self.prompts.text_to_image_caption,
            &user2,
            Vec::new(),
            seed,
        )?;
        Ok(Expansion {
            caption: parse_t2i_caption(&cap_raw, true)?,
        })
    }
}

/// External OpenAI-compatible Magic Prompt server (`--magic-prompt-url`).
pub struct RemoteMagicPrompt {
    base_url: String,
    model: String,
    api_key: Option<String>,
    prompts: SystemPrompts,
    defaults: GenDefaults,
}

impl RemoteMagicPrompt {
    pub fn open(
        base_url: String,
        model: String,
        api_key: Option<String>,
        lora_dir: &Path,
    ) -> Result<Self, Error> {
        let prompts = SystemPrompts::load(lora_dir)?;
        let defaults = GenDefaults::load(lora_dir)?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            model,
            api_key,
            prompts,
            defaults,
        })
    }

    fn call(
        &self,
        system_prompt: &str,
        user_content: Value,
        seed: Option<u64>,
    ) -> Result<String, Error> {
        let mut body = json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": DEFAULT_MAX_NEW_TOKENS,
            "temperature": self.defaults.temperature,
            "top_p": self.defaults.top_p,
            "top_k": self.defaults.top_k,
            "repetition_penalty": self.defaults.repetition_penalty,
        });
        if let Some(s) = seed {
            body["seed"] = json!(s);
        }
        let url = format!("{}/chat/completions", self.base_url);
        let mut req = tessera_http::client::AGENT
            .post(&url)
            .timeout(REMOTE_TIMEOUT)
            .set("Content-Type", "application/json");
        if let Some(key) = &self.api_key {
            req = req.set("Authorization", &format!("Bearer {key}"));
        }
        let resp = match req.send_string(&serde_json::to_string(&body)?) {
            Ok(resp) => resp,
            Err(ureq::Error::Status(code, resp)) => {
                let text = resp.into_string()?;
                let msg = format!(
                    "magic-prompt server returned {code}: {}",
                    preview_utf8(&text)
                );
                return Err(msg.into());
            }
            Err(e) => return Err(e.into()),
        };
        let data: Value = serde_json::from_reader(resp.into_reader())?;
        let choice = data
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .ok_or("magic-prompt server returned no choices")?;
        if choice.get("finish_reason").and_then(Value::as_str) == Some("length") {
            return Err("magic-prompt server hit max_tokens; response cut off".into());
        }
        let content = choice
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or("magic-prompt server returned an empty message")?;
        Ok(content.to_string())
    }

    pub fn expand(
        &self,
        prompt: &str,
        aspect_ratio: &str,
        references: &[Vec<u8>],
        decoded_refs: Option<&[RgbImage]>,
        seed: Option<u64>,
    ) -> Result<Expansion, Error> {
        if !references.is_empty() {
            let (shrunk, sizes) = shrink_all(references, decoded_refs)?;
            let mut parts = Vec::with_capacity(shrunk.len() + 1);
            for bytes in &shrunk {
                let url = png_data_url(bytes)?;
                parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
            }
            parts.push(json!({"type": "text", "text": i2i_user_text(prompt, &sizes)?}));
            let resp = self.call(&self.prompts.image_to_image, Value::Array(parts), seed)?;
            return Ok(Expansion {
                caption: extract_instruction_caption(&resp)?,
            });
        }
        let user1 = json!([{"type": "text", "text": t2i_user_turn(aspect_ratio, prompt)}]);
        let brief = parse_brief(&self.call(&self.prompts.text_to_image_brief, user1, seed)?)?;
        let user2 = json!([{"type": "text", "text": t2i_user_turn(aspect_ratio, &brief)}]);
        let resp = self.call(&self.prompts.text_to_image_caption, user2, seed)?;
        Ok(Expansion {
            caption: parse_t2i_caption(&resp, true)?,
        })
    }
}

/// Active Magic Prompt backend (local Qwen3-VL or HTTP server).
pub enum MagicEngine {
    Local(LocalMagicPrompt),
    Remote(RemoteMagicPrompt),
}

impl MagicEngine {
    pub fn expand(
        &self,
        prompt: &str,
        aspect_ratio: &str,
        references: &[Vec<u8>],
        decoded_refs: Option<&[RgbImage]>,
        seed: Option<u64>,
    ) -> Result<Expansion, Error> {
        match self {
            Self::Local(l) => l.expand(prompt, aspect_ratio, references, decoded_refs, seed),
            Self::Remote(r) => r.expand(prompt, aspect_ratio, references, decoded_refs, seed),
        }
    }
}
