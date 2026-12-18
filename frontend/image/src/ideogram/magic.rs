//! Ideogram 4.6 Magic Prompt: local Qwen3-VL and remote clients.

pub(super) mod local;
pub(super) mod mode;
#[cfg(test)]
mod mode_test;
pub(super) mod remote;
#[cfg(test)]
pub(crate) mod remote_test;
pub(crate) mod schema;
pub(super) mod thumb;

use image::ImageEncoder;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
pub(crate) use local::LocalMagicPrompt;
pub(crate) use remote::{HostedMagicPrompt, RemoteMagicPrompt};
pub use remote::{PRESETS, Preset};
use schema::CallKind;
use serde_json::{Map, Value};
use std::path::Path;
use tessera_bundle::family::qwen3_vl::CHAT_MIN_PIXELS;
use tessera_engine::codec::{RgbImage, decode_image, smart_resize};
use tessera_engine::progress::Progress;
use tessera_engine::qwen35_codec::fit;
use tessera_http::base64;
use tessera_tasks::Error;
use tessera_tokenize::hf::Hf;
use thumb::thumbnail;

pub(super) const REFERENCE_MAX_SIDE_PX: usize = 1024;
const MERGED_PATCH: usize = 32;
/// Merged vision tokens of a reference shrunk to 1024 px.
pub(crate) const IMAGE_TOKENS: usize = (REFERENCE_MAX_SIDE_PX / MERGED_PATCH).pow(2);
const REFERENCE_JPEG_QUALITY: u8 = 90;
const MAX_ASPECT_QUOTIENT: usize = 6;

/// Adapter generation limits before parsing and stripping.
const BRIEF_TOKENS: usize = 4096;
const RAW_TOKENS: usize = 4096;
/// Cumulative answer tokens, including rejected attempts.
const PROMPT_BUDGET: usize = 12_288;
const RETRIES: u64 = 2;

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
pub(crate) struct Expansion {
    pub caption: String,
    /// The text-to-image brief. `None` for edits and hosted presets.
    pub brief: Option<String>,
}

/// One prompt after the Magic Prompt stage.
#[derive(Clone, Debug)]
pub(crate) enum Rewrite {
    /// Magic Prompt was not asked for this prompt.
    Raw,
    /// Drawn as written, for this reason.
    Skipped(String),
    Expanded(Expansion),
}

impl Rewrite {
    pub(crate) fn expansion(&self) -> Option<&Expansion> {
        match self {
            Self::Expanded(e) => Some(e),
            Self::Raw | Self::Skipped(_) => None,
        }
    }

    /// The status a response reports, when Magic Prompt was asked.
    pub(crate) fn status(&self) -> Option<super::MagicStatus> {
        use super::MagicStatus;
        match self {
            Self::Raw => None,
            Self::Skipped(reason) => Some(MagicStatus::Skipped {
                reason: reason.clone(),
            }),
            Self::Expanded(_) => Some(MagicStatus::Expanded),
        }
    }
}

/// System prompts loaded verbatim from `magic_prompt_lora/system_prompts.json`.
#[derive(Clone, Debug, Default)]
pub(crate) struct SystemPrompts {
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
pub(crate) struct GenDefaults {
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

/// Encoded references and their original sizes.
#[derive(Default)]
pub(super) struct MagicImages {
    pub images: Vec<Vec<u8>>,
    pub sizes: Vec<(usize, usize)>,
}

impl MagicImages {
    /// Hosted presets take JPEGs. The local adapter keeps small uploads.
    pub fn push(&mut self, raw: &[u8], im: &RgbImage, hosted: bool) -> Result<(), Error> {
        let bytes = if hosted || im.width.max(im.height) > REFERENCE_MAX_SIDE_PX {
            encode_jpeg(&thumbnail(im, REFERENCE_MAX_SIDE_PX))?
        } else {
            raw.to_vec()
        };
        self.images.push(bytes);
        self.sizes.push((im.width, im.height));
        Ok(())
    }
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
        _ => Err(format!("qwen3-vl-lora brief missing: {}", preview_utf8(&clean)).into()),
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

/// Keep provider order unless the verifier rejects it.
fn hosted_caption(response: &str, strip_bboxes: bool, accept: &Accept) -> Result<String, Fault> {
    let mut val = stripped(response, strip_bboxes).map_err(|e| Fault::Answer(e.to_string()))?;
    let raw = val.to_string();
    match accept(&raw) {
        Ok(()) => Ok(raw),
        Err(Fault::Answer(why)) => {
            super::verifier::order_caption(&mut val);
            let ordered = val.to_string();
            if raw == ordered {
                return Err(Fault::Answer(why));
            }
            accept(&ordered)?;
            Ok(ordered)
        }
        Err(e) => Err(e),
    }
}

/// LoRA T2I caption: stripped, element keys in verifier order.
pub(super) fn parse_t2i_caption(response: &str) -> Result<String, Error> {
    let mut val = stripped(response, true)?;
    for obj in elements(&mut val) {
        super::verifier::order_element(obj);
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
            "magic prompt instruction_caption object missing: {}",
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

/// Magic Prompt cannot rewrite this request.
#[derive(Debug)]
pub(crate) struct Unavailable(pub String);

impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unavailable {}

/// The LoRA rewriter's tokenizer, system prompts and context rows.
pub(crate) struct Rewriter {
    pub(crate) tokenizer: Hf,
    pub(crate) prompts: SystemPrompts,
    pub(crate) limit: usize,
}

/// The local rewriter and its per-sequence KV capacity.
pub(crate) struct LocalContext {
    pub(crate) rewriter: Rewriter,
    pub(crate) initial: usize,
    pub(crate) spare: usize,
    pub(crate) row_bytes: u64,
    pub(crate) visual_width: u64,
}

impl Rewriter {
    /// Merged tokens replacing each image placeholder.
    fn image_rows((w, h): (usize, usize)) -> Result<usize, Error> {
        let side = REFERENCE_MAX_SIDE_PX;
        let (w, h) = thumb::thumbnail_size(w, h, side).unwrap_or((w, h));
        let (h, w) = smart_resize(h, w, &fit(CHAT_MIN_PIXELS, side * side))?;
        let merged = (h / MERGED_PATCH) * (w / MERGED_PATCH);
        if merged > IMAGE_TOKENS {
            return Err(format!("image needs {merged} merged tokens, above {IMAGE_TOKENS}").into());
        }
        Ok(merged)
    }

    fn turn(
        &self,
        [system, user]: [&str; 2],
        refs: &[(usize, usize)],
        most: usize,
    ) -> Result<(Vec<u32>, usize), Error> {
        let text = chat_text(system, user, refs.len());
        let ids = self.tokenizer.encode_special(&text)?;
        let mut rows = ids.len() + most;
        for &size in refs {
            rows += Self::image_rows(size)? - 1;
        }
        if rows > self.limit {
            return Err(Unavailable(format!(
                "Magic Prompt needs {rows} rows including {most} written tokens, above {} available",
                self.limit
            )).into());
        }
        Ok((ids, rows))
    }

    /// Check the first call before decoding references.
    pub(crate) fn check(
        &self,
        prompt: &str,
        aspect_ratio: &str,
        refs: &[(usize, usize)],
    ) -> Result<usize, Error> {
        let (system, user, most) = if refs.is_empty() {
            // The caption call reads a brief of up to `BRIEF_TOKENS`.
            let caption = &self.prompts.text_to_image_caption;
            let turn = t2i_user_turn(aspect_ratio, "");
            self.turn([caption, &turn], &[], BRIEF_TOKENS + RAW_TOKENS)?;
            (
                &self.prompts.text_to_image_brief,
                t2i_user_turn(aspect_ratio, prompt),
                BRIEF_TOKENS,
            )
        } else {
            (
                &self.prompts.image_to_image,
                i2i_user_text(prompt, refs, true)?,
                RAW_TOKENS,
            )
        };
        Ok(self.turn([system, &user], refs, most)?.1)
    }
}

impl LocalContext {
    /// Two F32 embedding copies, including deepstack features.
    pub(super) fn visual_bytes(&self, refs: &[(usize, usize)]) -> Result<u64, Error> {
        let mut rows = 0u64;
        for &size in refs {
            rows = rows
                .checked_add(Rewriter::image_rows(size)? as u64)
                .ok_or("Magic Prompt vision row overflow")?;
        }
        rows.checked_mul(self.visual_width)
            .and_then(|n| n.checked_mul(2 * size_of::<f32>() as u64))
            .ok_or_else(|| "Magic Prompt embedding size overflow".into())
    }

    /// Round growth to one image when memory allows.
    pub(super) fn capacity(
        &self,
        now: usize,
        need: usize,
        free: Option<u64>,
    ) -> Result<usize, Unavailable> {
        if need <= now {
            return Ok(now);
        }
        let limit = match free {
            Some(bytes) => {
                let rows = now.saturating_add((bytes / self.row_bytes) as usize);
                self.rewriter.limit.min(rows)
            }
            None => self.rewriter.limit,
        };
        if need > limit {
            return Err(Unavailable(format!(
                "magic prompt needs {need} KV rows, only {limit} available"
            )));
        }
        Ok(need.next_multiple_of(IMAGE_TOKENS).min(limit))
    }
}

/// A chat control token in `text`, such as `<|im_end|>`.
pub(crate) fn control_token(tokenizer: &Hf, text: &str) -> Option<String> {
    let specials = tokenizer.specials();
    specials.into_iter().find(|t| text.contains(t.as_str()))
}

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

/// The most tokens one call may write.
#[derive(Clone, Copy)]
pub(crate) struct Allowance {
    pub(super) tokens: usize,
}

/// Rejected answers still count towards the budget.
pub(crate) struct Completion {
    pub(super) text: Result<String, Fault>,
    pub(super) used: usize,
}

pub(crate) type Call<'a> =
    dyn Fn(CallKind, [&str; 2], Option<u64>, Allowance) -> Result<Completion, Error> + 'a;

/// One prompt to expand.
#[derive(Default)]
pub(crate) struct Ask<'a> {
    pub prompt: &'a str,
    pub aspect_ratio: &'a str,
    pub references: &'a [Vec<u8>],
    pub sizes: &'a [(usize, usize)],
    pub peer: Option<tessera_http::Peer>,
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

/// The fault of a spent answer budget.
fn spent() -> Fault {
    let why = format!("magic prompt spent its {PROMPT_BUDGET}-token budget");
    Fault::Service(Unavailable(why).into())
}

/// The calls of one prompt, within its token budget.
struct Budgeted<'a> {
    call: &'a Call<'a>,
    left: usize,
}

impl Budgeted<'_> {
    fn ask(&mut self, kind: CallKind, text: [&str; 2], seed: Option<u64>) -> Result<String, Fault> {
        if self.left == 0 {
            return Err(spent());
        }
        let cap = match kind {
            CallKind::Brief => BRIEF_TOKENS,
            CallKind::Caption | CallKind::Edit => RAW_TOKENS,
        };
        let limit = Allowance {
            tokens: self.left.min(cap),
        };
        let got = (self.call)(kind, text, seed, limit)?;
        if got.used > limit.tokens {
            return Err(Fault::Service(
                "magic prompt exceeded its token allowance".into(),
            ));
        }
        self.left -= got.used;
        match got.text {
            // The budget, not the cap, cut this answer.
            Err(Fault::Long(_)) if limit.tokens < cap => Err(spent()),
            answer => answer,
        }
    }
}

/// `expand_as_trained`: brief then caption, or one edit call.
pub(crate) fn expand_as_trained(
    call: &Call,
    prompts: &SystemPrompts,
    ask: &Ask,
    accept: &Accept,
) -> Result<Expansion, Error> {
    let edit = match ask.references.is_empty() {
        true => None,
        false => Some(i2i_user_text(ask.prompt, ask.sizes, true)?),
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
        super::wanted(ask.peer.as_ref())?;
        let seed = seed_of(ask.seed, k);
        let tried = match (&edit, &brief) {
            (Some(user), _) => {
                let text = [prompts.image_to_image.as_str(), user];
                let resp = calls.ask(CallKind::Edit, text, seed);
                resp.and_then(|r| accepted(extract_instruction_caption(&r), accept))
            }
            (None, None) => {
                let text = [prompts.text_to_image_brief.as_str(), &first];
                let resp = calls.ask(CallKind::Brief, text, seed);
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
                let resp = calls.ask(CallKind::Caption, text, seed);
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
            let failed = format!("magic prompt failed {} times: {why}", k + 1);
            return Err(Unavailable(failed).into());
        }
        k += 1;
        let next = seed_of(ask.seed, k);
        Progress::default().note(&format!(
            "magic prompt: {why}; retry {k} with seed {next:?}"
        ));
    }
}

/// Active Magic Prompt backend: local Qwen3-VL, LoRA server or hosted.
pub(crate) enum MagicEngine {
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
