//! Ideogram 4.6 Magic Prompt: local Qwen3-VL and remote clients.

pub(super) mod mode;
pub(super) mod remote;
pub(crate) mod schema;
pub(super) mod thumb;

use super::pipeline::IdeogramOptions;
use super::request::MOST_REFERENCES;
use super::schedule::MAX_TEXT_TOKENS;
use image::ImageEncoder;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
pub use remote::{HostedMagicPrompt, PRESETS, Preset, RemoteMagicPrompt};
use schema::{CallKind, GuideCache};
use serde_json::{Map, Value};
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
use tessera_http::base64;
use tessera_tasks::guided::guides;
use tessera_tasks::vision::{RgbImage, decode_image};
use tessera_tasks::{Error, VisionTower};
use tessera_tokenize::hf::Hf;
use thumb::thumbnail;

const DEFAULT_MAX_NEW_TOKENS: usize = 4096;
const REFERENCE_MAX_SIDE_PX: usize = 1024;
/// Pixels a side of one merged Qwen3-VL vision token.
const VISION_TOKEN_PX: usize = 32;
/// Rows around each image: vision start and end.
const IMAGE_MARK_ROWS: usize = 2;
const REFERENCE_JPEG_QUALITY: u8 = 90;
const MAX_ASPECT_QUOTIENT: usize = 6;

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

/// One expansion: the caption, and the brief it came from.
#[derive(Clone, Debug)]
pub struct Expansion {
    pub caption: String,
    /// The text-to-image brief. `None` for edits and hosted presets.
    pub brief: Option<String>,
}

/// System prompts loaded verbatim from `magic_prompt_lora/system_prompts.json`.
#[derive(Clone, Debug, Default)]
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

/// `width:height` reduced by their gcd.
fn reduced(width: usize, height: usize) -> String {
    let d = gcd(width, height);
    format!("{}:{}", width / d, height / d)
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
    Ok(reduced(width, height))
}

pub(crate) fn t2i_user_turn(aspect_ratio: &str, text: &str) -> String {
    format!("Aspect ratio: {aspect_ratio}\nPrompt: {text}")
}

/// The edit request text. LoRA calls `clamp` the ratios.
pub(crate) fn i2i_user_text(
    prompt: &str,
    sizes: &[(usize, usize)],
    clamp: bool,
) -> Result<String, Error> {
    let mut lines = Vec::with_capacity(sizes.len());
    for (i, &(w, h)) in sizes.iter().enumerate() {
        let ratio = match clamp {
            true => lowest_terms_aspect(w, h)?,
            false => reduced(w, h),
        };
        lines.push(format!("  image {}: {ratio}", i + 1));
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

type Shrunk = (Vec<Vec<u8>>, Vec<(usize, usize)>);

/// References as training shrank them, and their original sizes.
fn shrink_all(references: &[Vec<u8>], decoded: &[RgbImage]) -> Result<Shrunk, Error> {
    if references.len() != decoded.len() {
        return Err("magic prompt needs every reference decoded".into());
    }
    let mut shrunk = Vec::with_capacity(references.len());
    let mut sizes = Vec::with_capacity(references.len());
    for (raw, im) in references.iter().zip(decoded) {
        sizes.push((im.width, im.height));
        shrunk.push(match im.width.max(im.height) <= REFERENCE_MAX_SIDE_PX {
            true => raw.clone(),
            false => encode_jpeg(&thumbnail(im, REFERENCE_MAX_SIDE_PX))?,
        });
    }
    Ok((shrunk, sizes))
}

/// Quality 90 like Pillow, but with 4:4:4 chroma, not 4:2:0.
pub(crate) fn encode_jpeg(im: &RgbImage) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    JpegEncoder::new_with_quality(&mut out, REFERENCE_JPEG_QUALITY)
        .write_image(
            &im.pixels,
            im.width as u32,
            im.height as u32,
            image::ExtendedColorType::Rgb8,
        )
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

/// The caption's element objects.
fn elements(val: &mut Value) -> impl Iterator<Item = &mut Map<String, Value>> {
    let comp = val.get_mut("compositional_deconstruction");
    let elems = comp.and_then(|c| c.get_mut("elements"));
    let elems = elems.and_then(Value::as_array_mut).into_iter().flatten();
    elems.filter_map(Value::as_object_mut)
}

/// The caption object without `aspect_ratio` and, if asked, element bboxes.
fn stripped(response: &str, strip_bboxes: bool) -> Result<Value, Error> {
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
    if strip_bboxes {
        for elem in elements(&mut val) {
            elem.shift_remove("bbox");
        }
    }
    Ok(val)
}

/// Hosted T2I caption: `strip_aspect_ratio_and_bboxes`, keys kept in order.
pub(super) fn strip_caption(response: &str, strip_bboxes: bool) -> Result<String, Error> {
    Ok(serde_json::to_string(&stripped(response, strip_bboxes)?)?)
}

/// LoRA T2I caption: stripped, element keys in verifier order.
pub(super) fn parse_t2i_caption(response: &str) -> Result<String, Error> {
    let mut val = stripped(response, true)?;
    for obj in elements(&mut val) {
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

/// Most tokens a call may answer.
pub(crate) fn answer_rows(kind: CallKind) -> usize {
    match kind {
        // The reference cap. The brief feeds the caption call.
        CallKind::Brief => DEFAULT_MAX_NEW_TOKENS,
        // Longer captions or edits overflow the DiT text rows.
        CallKind::Caption | CallKind::Edit => MAX_TEXT_TOKENS,
    }
}

/// Rows the largest call needs, from the request limits.
pub(crate) fn planned_context(tokenizer: &Hf, prompts: &SystemPrompts) -> Result<usize, Error> {
    let rows = |system: &str| -> Result<usize, Error> {
        Ok(tokenizer.encode_special(&chat_text(system, "", 0))?.len())
    };
    // Each reference shrinks to 32 by 32 tokens, plus marks.
    let side = REFERENCE_MAX_SIDE_PX / VISION_TOKEN_PX;
    let images = MOST_REFERENCES * (side * side + IMAGE_MARK_ROWS);
    let brief = rows(&prompts.text_to_image_brief)? + MAX_TEXT_TOKENS;
    let caption = rows(&prompts.text_to_image_caption)? + DEFAULT_MAX_NEW_TOKENS;
    let edit = rows(&prompts.image_to_image)? + MAX_TEXT_TOKENS + images;
    Ok((brief + answer_rows(CallKind::Brief))
        .max(caption + answer_rows(CallKind::Caption))
        .max(edit + answer_rows(CallKind::Edit)))
}

/// A chat control token in `text`, such as `<|im_end|>`.
pub(crate) fn control_token(tokenizer: &Hf, text: &str) -> Option<String> {
    let specials = tokenizer.specials();
    specials.into_iter().find(|t| text.contains(t.as_str()))
}

/// Extra attempts after bad answers, each with a new seed.
const RETRIES: u64 = 2;

/// Why one Magic Prompt call failed.
pub(crate) enum Fault {
    /// An unusable answer. A new seed may help.
    Answer(String),
    /// A failed model or service. New seeds do not help.
    Service(Error),
}

impl From<Error> for Fault {
    fn from(e: Error) -> Self {
        Self::Service(e)
    }
}

/// Why the pipeline cannot draw a caption, if so.
pub type Accept<'a> = dyn Fn(&str) -> Result<(), String> + 'a;

/// One call: kind, system prompt, user text, images and seed.
pub(crate) type Call<'a> =
    dyn Fn(CallKind, &str, &str, &[Vec<u8>], Option<u64>) -> Result<String, Fault> + 'a;

/// One prompt to expand.
#[derive(Default)]
pub struct Ask<'a> {
    pub prompt: &'a str,
    pub aspect_ratio: &'a str,
    pub references: &'a [Vec<u8>],
    pub decoded: &'a [RgbImage],
    pub seed: Option<u64>,
}

/// The seed of attempt `k`: the request seed first.
fn seed_of(seed: Option<u64>, k: u64) -> Option<u64> {
    seed.map(|s| s ^ (k << 32))
}

/// `call` with the request seed, then new seeds on failure.
fn retried<T>(
    what: &str,
    seed: Option<u64>,
    call: impl Fn(Option<u64>) -> Result<T, Fault>,
) -> Result<T, Error> {
    let mut k = 0;
    loop {
        match call(seed_of(seed, k)) {
            Ok(v) => return Ok(v),
            Err(Fault::Service(e)) => return Err(e),
            Err(Fault::Answer(why)) if k == RETRIES => {
                let tries = k + 1;
                return Err(format!("magic prompt {what} failed {tries} times: {why}").into());
            }
            Err(Fault::Answer(why)) => {
                k += 1;
                let next = seed_of(seed, k);
                Progress::default().note(&format!(
                    "magic prompt {what}: {why}; retry {k} with seed {next:?}"
                ));
            }
        }
    }
}

/// A parsed caption the pipeline accepts, else an answer fault.
pub(crate) fn accepted(parsed: Result<String, Error>, accept: &Accept) -> Result<String, Fault> {
    let caption = parsed.map_err(|e| Fault::Answer(e.to_string()))?;
    accept(&caption).map_err(Fault::Answer)?;
    Ok(caption)
}

/// `expand_as_trained`: brief then caption, or one edit call.
pub(crate) fn expand_as_trained(
    call: &Call,
    prompts: &SystemPrompts,
    ask: &Ask,
    accept: &Accept,
) -> Result<Expansion, Error> {
    if !ask.references.is_empty() {
        let (shrunk, sizes) = shrink_all(ask.references, ask.decoded)?;
        let user = i2i_user_text(ask.prompt, &sizes, true)?;
        let caption = retried("edit", ask.seed, |seed| {
            let resp = call(
                CallKind::Edit,
                &prompts.image_to_image,
                &user,
                &shrunk,
                seed,
            )?;
            accepted(extract_instruction_caption(&resp), accept)
        })?;
        return Ok(Expansion {
            caption,
            brief: None,
        });
    }
    let user = t2i_user_turn(ask.aspect_ratio, ask.prompt);
    let brief = retried("brief", ask.seed, |seed| {
        let resp = call(
            CallKind::Brief,
            &prompts.text_to_image_brief,
            &user,
            &[],
            seed,
        )?;
        parse_brief(&resp).map_err(|e| Fault::Answer(e.to_string()))
    })?;
    let user = t2i_user_turn(ask.aspect_ratio, &brief);
    let caption = retried("caption", ask.seed, |seed| {
        let resp = call(
            CallKind::Caption,
            &prompts.text_to_image_caption,
            &user,
            &[],
            seed,
        )?;
        accepted(parse_t2i_caption(&resp), accept)
    })?;
    Ok(Expansion {
        caption,
        brief: Some(brief),
    })
}

type Reply = mpsc::Sender<Result<String, Fault>>;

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
    tokenizer: Hf,
    stop: Vec<u32>,
    vision: VisionTower,
    guides: Option<GuideCache>,
    defaults: GenDefaults,
    context: usize,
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
            max_tokens: answer_rows(call.kind),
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
    ) -> Result<String, Fault> {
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
                format!("the answer passed {most} tokens")
            }
            _ => {
                let text = self.tokenizer.decode(&ids);
                match control_token(&self.tokenizer, &text) {
                    Some(token) => format!("the answer holds the control token {token}"),
                    None => return Ok(text),
                }
            }
        };
        Err(Fault::Answer(fault))
    }

    /// Answers calls in one persistent batch, for the prefix cache.
    fn serve(self, mut engine: Engine, rx: mpsc::Receiver<LocalCall>) {
        let mut batch = Batch::new(&mut engine, Box::new(Fair));
        batch.reuse();
        while let Ok(call) = rx.recv() {
            let reply = match self.prepare(&call) {
                Err(e) => Err(Fault::Service(e)),
                Ok(request) if request.tokens.len() + request.max_tokens > self.context => {
                    let need = request.tokens.len() + request.max_tokens;
                    let msg = format!("magic prompt needs {need} rows, above {}", self.context);
                    Err(Fault::Service(msg.into()))
                }
                Ok(request) => self.decode(&mut batch, (request, call.kind)),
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
        if context > max_rows {
            return Err(format!(
                "magic prompt plans {context} rows, above max_position_embeddings {max_rows}"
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
                    let opened = opener.open(context, &step.progress())?;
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
                    Ok((opened, vision, cache))
                };
                let (opened, vision, cache) = match run_scoped(Box::new(init)) {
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
        seed: Option<u64>,
    ) -> Result<String, Fault> {
        let (tx, rx) = mpsc::channel();
        let stopped = || Fault::Service("magic prompt worker stopped".into());
        let sender = self.tx.lock().map_err(|_| stopped())?;
        let call = LocalCall {
            kind,
            system_prompt: system_prompt.to_string(),
            user_text: user_text.to_string(),
            images: images.to_vec(),
            seed,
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

    /// Expands a T2I or I2I prompt into Ideogram 4.6 JSON.
    pub fn expand(&self, ask: &Ask, accept: &Accept) -> Result<Expansion, Error> {
        let call = |kind, system: &str, user: &str, images: &[Vec<u8>], seed| {
            self.generate(kind, [system, user], images, seed)
        };
        expand_as_trained(&call, &self.prompts, ask, accept)
    }
}

/// Active Magic Prompt backend: local Qwen3-VL, LoRA server or hosted.
pub enum MagicEngine {
    Local(LocalMagicPrompt),
    Remote(RemoteMagicPrompt),
    Hosted(HostedMagicPrompt),
}

impl MagicEngine {
    /// `expand_with_brief`: a caption `accept` takes, and any T2I brief.
    pub fn expand(&self, ask: &Ask, accept: &Accept) -> Result<Expansion, Error> {
        match self {
            Self::Local(l) => l.expand(ask, accept),
            Self::Remote(r) => r.expand(ask, accept),
            Self::Hosted(h) => h.expand(ask, accept),
        }
    }
}
