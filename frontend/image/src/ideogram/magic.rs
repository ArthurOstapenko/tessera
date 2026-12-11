//! Ideogram 4.6 Magic Prompt: local Qwen3-VL and remote clients.

pub(super) mod local;
pub(super) mod mode;
pub(super) mod remote;
#[cfg(test)]
mod remote_test;
pub(crate) mod schema;
pub(super) mod thumb;

use super::request::MOST_REFERENCES;
use super::schedule::MAX_TEXT_TOKENS;
use image::ImageEncoder;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
pub use local::LocalMagicPrompt;
pub use remote::{HostedMagicPrompt, PRESETS, Preset, RemoteMagicPrompt};
use schema::CallKind;
use serde_json::{Map, Value};
use std::path::Path;
use tessera_engine::progress::Progress;
use tessera_http::base64;
use tessera_tasks::Error;
use tessera_tasks::vision::{RgbImage, decode_image};
use tessera_tokenize::hf::Hf;
use thumb::thumbnail;

const REFERENCE_MAX_SIDE_PX: usize = 1024;
/// Pixels a side of one merged Qwen3-VL vision token.
const VISION_TOKEN_PX: usize = 32;
/// Rows around each image: vision start and end.
const IMAGE_MARK_ROWS: usize = 2;
const REFERENCE_JPEG_QUALITY: u8 = 90;
/// User text rows of a T2I call. Captions outgrow briefs.
pub(crate) const T2I_USER_ROWS: usize = MAX_TEXT_TOKENS / 2;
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

/// Rows the largest call needs, from the request limits.
pub(crate) fn planned_context(tokenizer: &Hf, prompts: &SystemPrompts) -> Result<usize, Error> {
    let rows = |system: &str, user: &str| -> Result<usize, Error> {
        Ok(tokenizer.encode_special(&chat_text(system, user, 0))?.len())
    };
    let turn = t2i_user_turn(&format!("{MAX_ASPECT_QUOTIENT}:1"), "");
    // Each reference shrinks to 32 by 32 tokens, plus marks.
    let side = REFERENCE_MAX_SIDE_PX / VISION_TOKEN_PX;
    let images = MOST_REFERENCES * (side * side + IMAGE_MARK_ROWS);
    // Each call takes its user text, then one answer.
    let brief = rows(&prompts.text_to_image_brief, "")? + T2I_USER_ROWS;
    let caption = rows(&prompts.text_to_image_caption, &turn)? + MAX_TEXT_TOKENS;
    let edit = rows(&prompts.image_to_image, "")? + MAX_TEXT_TOKENS + images;
    Ok(brief.max(caption).max(edit) + MAX_TEXT_TOKENS)
}

/// A chat control token in `text`, such as `<|im_end|>`.
pub(crate) fn control_token(tokenizer: &Hf, text: &str) -> Option<String> {
    let specials = tokenizer.specials();
    specials.into_iter().find(|t| text.contains(t.as_str()))
}

/// Extra attempts after bad answers, each with a new seed.
const RETRIES: u64 = 2;
/// Answer tokens one prompt may decode, all attempts together.
const PROMPT_BUDGET: usize = (RETRIES as usize + 1) * MAX_TEXT_TOKENS;

/// Why one Magic Prompt call failed.
pub enum Fault {
    /// An unusable answer. A new seed may help.
    Answer(String),
    /// An answer too long to draw. Needs a new brief.
    Long(String),
    /// A failed model or service. New seeds do not help.
    Service(Error),
}

impl From<Error> for Fault {
    fn from(e: Error) -> Self {
        Self::Service(e)
    }
}

/// Why the pipeline cannot draw a caption, if so.
pub type Accept<'a> = dyn Fn(&str) -> Result<(), Fault> + 'a;

/// One call. Gives the answer and the tokens it took.
pub(crate) type Call<'a> = dyn Fn(CallKind, [&str; 2], &[Vec<u8>], Option<u64>, usize) -> Result<(String, usize), Fault>
    + 'a;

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

/// A parsed caption the pipeline accepts, else an answer fault.
pub(crate) fn accepted(parsed: Result<String, Error>, accept: &Accept) -> Result<String, Fault> {
    let caption = parsed.map_err(|e| Fault::Answer(e.to_string()))?;
    accept(&caption)?;
    Ok(caption)
}

/// The calls of one prompt, within its token budget.
struct Budgeted<'a> {
    call: &'a Call<'a>,
    left: usize,
}

impl Budgeted<'_> {
    fn ask(
        &mut self,
        kind: CallKind,
        text: [&str; 2],
        images: &[Vec<u8>],
        seed: Option<u64>,
    ) -> Result<String, Fault> {
        if self.left == 0 {
            let spent = format!("magic prompt spent its {PROMPT_BUDGET}-token budget");
            return Err(Fault::Service(spent.into()));
        }
        let most = self.left.min(MAX_TEXT_TOKENS);
        let got = (self.call)(kind, text, images, seed, most);
        let used = got.as_ref().map_or(most, |(_, n)| *n);
        self.left = self.left.saturating_sub(used);
        got.map(|(answer, _)| answer)
    }
}

/// `expand_as_trained`: brief then caption, or one edit call.
pub(crate) fn expand_as_trained(
    call: &Call,
    prompts: &SystemPrompts,
    ask: &Ask,
    accept: &Accept,
) -> Result<Expansion, Error> {
    let shrunk = shrink_all(ask.references, ask.decoded)?;
    let edit = match ask.references.is_empty() {
        true => None,
        false => Some(i2i_user_text(ask.prompt, &shrunk.1, true)?),
    };
    let first = t2i_user_turn(ask.aspect_ratio, ask.prompt);
    let mut calls = Budgeted {
        call,
        left: PROMPT_BUDGET,
    };
    // A caption too long to draw needs a new brief.
    let mut brief: Option<String> = None;
    let mut k = 0;
    loop {
        let seed = seed_of(ask.seed, k);
        let tried = match (&edit, &brief) {
            (Some(user), _) => {
                let text = [prompts.image_to_image.as_str(), user];
                let resp = calls.ask(CallKind::Edit, text, &shrunk.0, seed);
                resp.and_then(|r| accepted(extract_instruction_caption(&r), accept))
            }
            (None, None) => {
                let text = [prompts.text_to_image_brief.as_str(), &first];
                let resp = calls.ask(CallKind::Brief, text, &[], seed);
                match resp.and_then(|r| parse_brief(&r).map_err(|e| Fault::Answer(e.to_string()))) {
                    Ok(b) => {
                        brief = Some(b);
                        continue;
                    }
                    Err(f) => Err(f),
                }
            }
            (None, Some(b)) => {
                let user = t2i_user_turn(ask.aspect_ratio, b);
                let text = [prompts.text_to_image_caption.as_str(), &user];
                let resp = calls.ask(CallKind::Caption, text, &[], seed);
                resp.and_then(|r| accepted(parse_t2i_caption(&r), accept))
            }
        };
        let why = match tried {
            Ok(caption) => return Ok(Expansion { caption, brief }),
            Err(Fault::Service(e)) => return Err(e),
            Err(Fault::Long(why)) => {
                brief = None;
                why
            }
            Err(Fault::Answer(why)) => why,
        };
        if k == RETRIES {
            return Err(format!("magic prompt failed {} times: {why}", k + 1).into());
        }
        k += 1;
        let next = seed_of(ask.seed, k);
        Progress::default().note(&format!(
            "magic prompt: {why}; retry {k} with seed {next:?}"
        ));
    }
}

/// Active Magic Prompt backend: local Qwen3-VL, LoRA server or hosted.
pub enum MagicEngine {
    Local(LocalMagicPrompt),
    Remote(RemoteMagicPrompt),
    Hosted(HostedMagicPrompt),
}

impl MagicEngine {
    /// Whether the backend still answers. A local worker can stop.
    pub fn alive(&self) -> bool {
        match self {
            Self::Local(l) => l.alive(),
            Self::Remote(_) | Self::Hosted(_) => true,
        }
    }

    /// `expand_with_brief`: a caption `accept` takes, and any T2I brief.
    pub fn expand(&self, ask: &Ask, accept: &Accept) -> Result<Expansion, Error> {
        match self {
            Self::Local(l) => l.expand(ask, accept),
            Self::Remote(r) => r.expand(ask, accept),
            Self::Hosted(h) => h.expand(ask, accept),
        }
    }
}
