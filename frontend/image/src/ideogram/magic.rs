//! Ideogram 4.6 Magic Prompt: local Qwen3-VL and remote clients.

use image::codecs::jpeg::JpegEncoder;
use serde_json::{Map, Value, json};
use std::io::Cursor;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};
use tessera_bundle::Overrides;
use tessera_bundle::family::qwen3_vl::{load_magic_vision, magic_vlm};
use tessera_engine::form::BF16_FORM;
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::{
    Batch, Compute, Engine, Event, Fair, Guide, Reason, Recipe, Request, Sampling, Settings, Site,
};
use tessera_http::base64;
use tessera_tasks::api::Format;
use tessera_tasks::guided::{Guides, guides};
use tessera_tasks::vision::{RgbImage, decode_image, resize_bicubic};
use tessera_tasks::{Error, VisionTower};
use tessera_tokenize::hf::Hf;

const DEFAULT_MAX_NEW_TOKENS: usize = 4096;
const REFERENCE_MAX_SIDE_PX: usize = 1024;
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
}

/// Sampling parameters read from `magic_prompt_lora/generation_config.json`.
#[derive(Clone, Copy, Debug)]
pub struct GenDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
}

impl Default for GenDefaults {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            repetition_penalty: 1.0,
        }
    }
}

impl GenDefaults {
    pub fn load(lora_dir: &Path) -> Self {
        let Ok(raw) = std::fs::read_to_string(lora_dir.join("generation_config.json")) else {
            return Self::default();
        };
        let Ok(v) = serde_json::from_str::<Value>(&raw) else {
            return Self::default();
        };
        let do_sample = v.get("do_sample").and_then(Value::as_bool).unwrap_or(true);
        let temp = if do_sample {
            v.get("temperature").and_then(Value::as_f64).unwrap_or(0.7) as f32
        } else {
            0.0
        };
        Self {
            temperature: temp,
            top_p: v.get("top_p").and_then(Value::as_f64).unwrap_or(0.8) as f32,
            top_k: v.get("top_k").and_then(Value::as_u64).unwrap_or(20) as usize,
            repetition_penalty: v
                .get("repetition_penalty")
                .and_then(Value::as_f64)
                .unwrap_or(1.0) as f32,
        }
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

/// Downscales reference to <= 1024px longest side and JPEG-encodes it.
fn shrink_reference_bytes(raw: &[u8]) -> Result<(Vec<u8>, (usize, usize)), Error> {
    let im = decode_image(raw)?;
    shrink_decoded_reference(raw, &im)
}

/// Downscales an already-decoded reference to <= 1024px longest side.
fn shrink_decoded_reference(raw: &[u8], im: &RgbImage) -> Result<(Vec<u8>, (usize, usize)), Error> {
    let orig = (im.width, im.height);
    let max_side = im.width.max(im.height);
    if max_side <= REFERENCE_MAX_SIDE_PX {
        return Ok((raw.to_vec(), orig));
    }
    let scale = REFERENCE_MAX_SIDE_PX as f64 / max_side as f64;
    let nw = ((im.width as f64 * scale).round() as usize).max(1);
    let nh = ((im.height as f64 * scale).round() as usize).max(1);
    let resized = resize_bicubic(&im.pixels, im.width, im.height, nw, nh);
    let jpeg = encode_jpeg(&RgbImage {
        width: nw,
        height: nh,
        pixels: resized,
    })?;
    Ok((jpeg, orig))
}

fn encode_jpeg(im: &RgbImage) -> Result<Vec<u8>, Error> {
    let mut out = Cursor::new(Vec::new());
    let mut enc = JpegEncoder::new_with_quality(&mut out, REFERENCE_JPEG_QUALITY);
    enc.encode(
        &im.pixels,
        im.width as u32,
        im.height as u32,
        image::ExtendedColorType::Rgb8,
    )
    .map_err(|e| format!("jpeg encode failed: {e}"))?;
    Ok(out.into_inner())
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
fn parse_brief(response: &str) -> Result<String, Error> {
    let clean = strip_code_fences(response);
    let val: Value = serde_json::from_str(&clean).map_err(|_| {
        format!(
            "qwen3-vl-lora returned invalid brief JSON: {}",
            preview_utf8(&clean)
        )
    })?;
    let brief = val
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("qwen3-vl-lora returned no brief: {}", preview_utf8(&clean)))?;
    Ok(brief.to_string())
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

#[derive(Clone, Copy)]
enum CallKind {
    Brief,
    Caption,
    Edit,
}

impl CallKind {
    fn format(self) -> Format {
        match self {
            Self::Brief => brief_schema(),
            Self::Caption => caption_schema(),
            Self::Edit => i2i_schema(),
        }
    }
}

struct GuideCache {
    brief: Box<dyn Guide>,
    caption: Box<dyn Guide>,
    edit: Box<dyn Guide>,
}

impl GuideCache {
    fn build(g: &dyn Guides) -> Result<Self, Error> {
        Ok(Self {
            brief: g.guide(&brief_schema())?,
            caption: g.guide(&caption_schema())?,
            edit: g.guide(&i2i_schema())?,
        })
    }

    fn fork(&self, kind: CallKind) -> Option<Box<dyn Guide>> {
        match kind {
            CallKind::Brief => self.brief.fork(),
            CallKind::Caption => self.caption.fork(),
            CallKind::Edit => self.edit.fork(),
        }
    }
}

struct LocalCall {
    kind: CallKind,
    system_prompt: String,
    user_text: String,
    images: Vec<Vec<u8>>,
    seed: Option<u64>,
    reply: mpsc::Sender<Result<String, String>>,
}

fn brief_schema() -> Format {
    Format::Schema(json!({
        "type": "object",
        "properties": {
            "aspect_ratio": { "type": "string" },
            "prompt": { "type": "string" }
        },
        "required": ["aspect_ratio", "prompt"],
        "additionalProperties": false
    }))
}

pub(super) fn caption_schema() -> Format {
    let obj_elem = json!({
        "type": "object",
        "properties": {
            "type": { "enum": ["obj"] },
            "desc": { "type": "string" }
        },
        "required": ["type", "desc"],
        "additionalProperties": false
    });
    let text_elem = json!({
        "type": "object",
        "properties": {
            "type": { "enum": ["text"] },
            "text": { "type": "string" },
            "desc": { "type": "string" }
        },
        "required": ["type", "text", "desc"],
        "additionalProperties": false
    });
    Format::Schema(json!({
        "type": "object",
        "properties": {
            "aspect_ratio": { "type": "string" },
            "high_level_description": { "type": "string" },
            "compositional_deconstruction": {
                "type": "object",
                "properties": {
                    "background": { "type": "string" },
                    "elements": {
                        "type": "array",
                        "items": { "anyOf": [obj_elem, text_elem] }
                    }
                },
                "required": ["background", "elements"],
                "additionalProperties": false
            }
        },
        "required": [
            "aspect_ratio",
            "high_level_description",
            "compositional_deconstruction"
        ],
        "additionalProperties": false
    }))
}

fn i2i_schema() -> Format {
    let entry = json!({
        "type": "object",
        "properties": {
            "type": { "type": "string" },
            "desc": { "type": "string" }
        },
        "required": ["type", "desc"],
        "additionalProperties": false
    });
    Format::Schema(json!({
        "type": "object",
        "properties": {
            "target_canvas": { "type": "string" },
            "instruction_caption": {
                "type": "object",
                "properties": {
                    "high_level_instruction": { "type": "string" },
                    "content_change_instructions": { "type": "array", "items": entry },
                    "content_that_stay_the_same": { "type": "array", "items": entry },
                    "style_change_instructions": { "type": "array", "items": entry },
                    "style_that_stay_the_same": { "type": "array", "items": entry }
                },
                "required": [
                    "high_level_instruction",
                    "content_change_instructions",
                    "content_that_stay_the_same",
                    "style_change_instructions",
                    "style_that_stay_the_same"
                ],
                "additionalProperties": false
            }
        },
        "required": ["target_canvas", "instruction_caption"],
        "additionalProperties": false
    }))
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
        let defaults = GenDefaults::load(lora_dir);
        let masked = use_grammar && cfg!(feature = "guided");
        let text_owned = text_dir.to_path_buf();
        let lora_owned = lora_dir.to_path_buf();
        let w_dt = weight_dtype.to_string();
        let h_dt = head_dtype.to_string();
        let overrides = overrides.clone();
        let settings = settings.clone();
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
                    let checking = tessera_engine::check::active();
                    let dry = checking || tessera_engine::sizer::counting();
                    let step = progress.step("magic prompt", Unit::Items, None);
                    let loaded = magic_vlm(
                        &text_owned,
                        &lora_owned,
                        [1, 12_288],
                        Some(&w_dt),
                        Some(&h_dt),
                        masked,
                        &overrides,
                    )
                    .map_err(|e| e.to_string())?;
                    let mut pins = loaded.bundle.pins.unwrap_or_default();
                    pins = pins.native_activations().site(Site::Residual, BF16_FORM);
                    let mut recipe = Recipe {
                        pins,
                        compute: Compute::Bf16,
                        kept: Engine::paged_layout(),
                        config: loaded.bundle.config.clone(),
                        ..Recipe::default()
                    };
                    tessera_engine::keep_bf16_kept(&mut recipe);
                    let count = loaded.bundle.graph.weights.len() as u32;
                    let mut engine = Engine::open(loaded.bundle.graph, 12_288, &recipe, &settings)
                        .map_err(|e| e.to_string())?;
                    if checking {
                        engine.warm_at(64, true, 64).map_err(|e| e.to_string())?;
                        engine.warm_at(1, false, 64).map_err(|e| e.to_string())?;
                    }
                    if !dry {
                        loaded
                            .bundle
                            .weights
                            .each_counted(
                                &step.progress(),
                                count,
                                |_| None,
                                |at, w| engine.load_weight(at, w),
                            )
                            .map_err(|e| e.to_string())?;
                    }
                    let vision = if dry {
                        None
                    } else {
                        let desc = loaded.vision_desc;
                        let desc_for_load = desc.clone();
                        let lora_for_vis = lora_owned.clone();
                        Some(
                            VisionTower::open_with(desc, settings.clone(), move || {
                                load_magic_vision(&desc_for_load, &lora_for_vis)
                                    .map_err(|e| e.to_string())
                            })
                            .map_err(|e| e.to_string())?,
                        )
                    };
                    let guide_vocab: Option<Arc<dyn Guides>> = if masked && !dry {
                        engine.words().and_then(|w| {
                            guides(&loaded.bundle.tokenizer, &loaded.bundle.stop, w).ok()
                        })
                    } else {
                        None
                    };
                    let guide_cache = guide_vocab
                        .as_deref()
                        .and_then(|g| GuideCache::build(g).ok());
                    step.finish();
                    Ok((
                        engine,
                        vision,
                        guide_vocab,
                        guide_cache,
                        loaded.bundle.tokenizer,
                        loaded.bundle.stop,
                    ))
                };
                let (mut engine, vision, guide_vocab, guide_cache, tokenizer, stop) =
                    match run_scoped(Box::new(init)) {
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
                // Keep one persistent Batch so Prefix KV Cache stays warm.
                let mut batch = Batch::new(&mut engine, Box::new(Fair));
                batch.reuse();
                while let Ok(call) = rx.recv() {
                    let res = run_local_call(
                        &mut batch,
                        &tokenizer,
                        &vision,
                        guide_vocab.as_deref(),
                        guide_cache.as_ref(),
                        &stop,
                        defaults,
                        call.kind,
                        &call.system_prompt,
                        &call.user_text,
                        &call.images,
                        call.seed,
                    );
                    let _ = call.reply.send(res);
                }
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
            let mut shrunk = Vec::with_capacity(references.len());
            let mut orig_sizes = Vec::with_capacity(references.len());
            for (i, r) in references.iter().enumerate() {
                let (bytes, sz) = match decoded_refs.and_then(|d| d.get(i)) {
                    Some(im) => shrink_decoded_reference(r, im)?,
                    None => shrink_reference_bytes(r)?,
                };
                shrunk.push(bytes);
                orig_sizes.push(sz);
            }
            let user_text = i2i_user_text(prompt, &orig_sizes)?;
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
            seed.map(|s| s.wrapping_add(1)),
        )?;
        Ok(Expansion {
            caption: parse_t2i_caption(&cap_raw, true)?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_local_call(
    batch: &mut Batch<'_>,
    tokenizer: &Hf,
    vision: &VisionTower,
    guides: Option<&dyn Guides>,
    cache: Option<&GuideCache>,
    stop: &[u32],
    defaults: GenDefaults,
    kind: CallKind,
    system_prompt: &str,
    user_text: &str,
    images: &[Vec<u8>],
    seed: Option<u64>,
) -> Result<String, String> {
    let mut formatted = String::with_capacity(system_prompt.len() + user_text.len() + 128);
    formatted.push_str("<|im_start|>system\n");
    formatted.push_str(system_prompt);
    formatted.push_str("<|im_end|>\n<|im_start|>user\n");
    for _ in images {
        formatted.push_str("<|vision_start|><|image_pad|><|vision_end|>");
    }
    formatted.push_str(user_text);
    formatted.push_str("<|im_end|>\n<|im_start|>assistant\n");

    let raw_ids = tokenizer
        .encode_special(&formatted)
        .map_err(|e| e.to_string())?;
    let (tokens, visual) = if images.is_empty() {
        (raw_ids, None)
    } else {
        let (exp, vis) = vision.encode(raw_ids, images).map_err(|e| e.to_string())?;
        (exp, Some(vis))
    };
    let guide = match cache.and_then(|c| c.fork(kind)) {
        Some(g) => Some(g),
        None => match guides {
            Some(g) => Some(g.guide(&kind.format()).map_err(|e| e.to_string())?),
            None => None,
        },
    };
    let req = Request {
        tokens,
        max_tokens: DEFAULT_MAX_NEW_TOKENS,
        min_tokens: 0,
        stop: stop.to_vec(),
        guide,
        reads: Vec::new(),
        sampling: Sampling {
            temperature: defaults.temperature,
            think_temperature: None,
            top_p: defaults.top_p,
            top_k: defaults.top_k,
            min_p: 0.0,
            seed,
        },
        logprobs: None,
        visual,
        think: None,
        think_phase: None,
    };
    let (ev_tx, ev_rx) = mpsc::channel();
    batch.submit(req, Box::new(move |e| ev_tx.send(e).is_ok()));
    let mut out_ids = Vec::new();
    let mut hit_length = false;
    while batch.step().map_err(|e| e.to_string())? {
        for ev in ev_rx.try_iter() {
            match ev {
                Event::Token(id) => out_ids.push(id),
                Event::Done(Reason::Length | Reason::Context) => hit_length = true,
                _ => {}
            }
        }
    }
    for ev in ev_rx.try_iter() {
        match ev {
            Event::Token(id) => out_ids.push(id),
            Event::Done(Reason::Length | Reason::Context) => hit_length = true,
            _ => {}
        }
    }
    if hit_length && out_ids.last().is_none_or(|id| !stop.contains(id)) {
        return Err(format!(
            "qwen3-vl-lora hit max_new_tokens={DEFAULT_MAX_NEW_TOKENS}; response cut off"
        ));
    }
    Ok(tokenizer.decode(&out_ids))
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
        let defaults = GenDefaults::load(lora_dir);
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
            .set("Content-Type", "application/json");
        if let Some(key) = &self.api_key {
            req = req.set("Authorization", &format!("Bearer {key}"));
        }
        let resp = req.send_string(&serde_json::to_string(&body)?)?;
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
            let mut parts = Vec::with_capacity(references.len() + 1);
            let mut sizes = Vec::with_capacity(references.len());
            for (i, r) in references.iter().enumerate() {
                let (bytes, sz) = match decoded_refs.and_then(|d| d.get(i)) {
                    Some(im) => shrink_decoded_reference(r, im)?,
                    None => shrink_reference_bytes(r)?,
                };
                sizes.push(sz);
                let mime = if bytes.starts_with(&[0xFF, 0xD8]) {
                    "image/jpeg"
                } else {
                    "image/png"
                };
                parts.push(json!({
                    "type": "image_url",
                    "image_url": {"url": format!("data:{mime};base64,{}", base64(&bytes))},
                }));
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
        let resp = self.call(
            &self.prompts.text_to_image_caption,
            user2,
            seed.map(|s| s.wrapping_add(1)),
        )?;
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
