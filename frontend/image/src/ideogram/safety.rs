//! Optional Hive v3 text and visual moderation hooks.

use crate::http::Refused;
use crate::ideogram::magic::remote::{gateway, timed_out};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};
use serde_json::{Value, json};
use std::fmt;
use std::hash::BuildHasher;
use std::time::Duration;
use tessera_engine::codec::RgbImage;
use tessera_engine::progress::Progress;
use tessera_tasks::Error;

const HIVE_TEXT_URL: &str = "https://api.thehive.ai/api/v3/hive/text-moderation";
const HIVE_VISUAL_URL: &str = "https://api.thehive.ai/api/v3/hive/visual-moderation";
const HIVE_TEXT_THRESHOLD: f64 = 1.0;
const HIVE_VISUAL_THRESHOLD: f64 = 0.9;
const TEXT_TIMEOUT: Duration = Duration::from_secs(30);
/// UTF-16 units Hive text moderation reads at most.
const HIVE_TEXT_UNITS: usize = 1024;
/// Units windows share: phrases this long sit whole in one.
const HIVE_TEXT_OVERLAP: usize = 256;
const VISUAL_TIMEOUT: Duration = Duration::from_secs(60);

pub(crate) const TEXT_CLASSES: &[&str] = &[
    "bullying",
    "child_exploitation",
    "child_safety",
    "drugs",
    "hate",
    "self_harm",
    "self_harm_intent",
    "sexual",
    "sexual_description",
    "violence",
    "violent_description",
];

pub(crate) const VISUAL_CLASSES: &[&str] = &[
    "general_nsfw",
    "general_suggestive",
    "yes_sexual_activity",
    "yes_sexual_intent",
    "yes_realistic_nsfw",
    "very_bloody",
    "yes_animal_abuse",
    "yes_self_harm",
    "yes_confederate",
    "yes_kkk",
    "yes_nazi",
];

/// Flagged classes, by `class_name` (Hive v3) or `class`.
pub(crate) fn parse_flags(
    payload: &Value,
    allowed: &[&str],
    threshold: f64,
) -> Result<Vec<(String, f64)>, Error> {
    let unusable = |why: &str| -> Error { format!("Hive moderation reply {why}").into() };
    let outputs = (payload.get("output").and_then(Value::as_array))
        .ok_or_else(|| unusable("has no `output` list"))?;
    let (mut flags, mut seen) = (Vec::new(), 0usize);
    for entry in outputs {
        let classes = (entry.get("classes").and_then(Value::as_array))
            .ok_or_else(|| unusable("has an output without `classes`"))?;
        for cls in classes {
            let name = (cls.get("class_name").or_else(|| cls.get("class"))).and_then(Value::as_str);
            let value = cls.get("value").and_then(Value::as_f64);
            let (Some(name), Some(value)) = (name, value) else {
                return Err(unusable("has a class without a name or value"));
            };
            if !allowed.contains(&name) {
                continue;
            }
            seen += 1;
            // Hive scores unrunnable heads -1: a pass, as reference does.
            if value >= threshold {
                flags.push((name.to_string(), value));
            }
        }
    }
    // No screened class at all means the reply format changed.
    match seen {
        0 => Err(unusable("names none of the screened classes")),
        _ => Ok(flags),
    }
}

/// Hive keys: text moderation for prompts, visual moderation for images.
#[derive(Clone, Default)]
pub struct HiveKeys {
    pub text: Option<String>,
    pub visual: Option<String>,
    /// A test server in place of Hive text moderation.
    pub(crate) text_url: Option<String>,
}

/// Shows whether each key is set, never the key.
impl fmt::Debug for HiveKeys {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let set = |key: &Option<String>| if key.is_some() { "<set>" } else { "<unset>" };
        f.debug_struct("HiveKeys")
            .field("text", &set(&self.text))
            .field("visual", &set(&self.visual))
            .finish()
    }
}

impl HiveKeys {
    /// Warns for each missing key, as the reference does.
    pub fn warn_missing(&self, progress: &Progress) {
        let keys = [
            (&self.text, "text", "prompt"),
            (&self.visual, "visual", "image"),
        ];
        for (key, kind, what) in keys {
            if key.is_none() {
                let var = format!("HIVE_{}_MODERATION_KEY", kind.to_ascii_uppercase());
                progress.note(&format!(
                    "WARNING: no Hive {kind} moderation key configured -- {what} safety \
                     screening is DISABLED. Set {var} or pass --hive-{kind}-key to enable."
                ));
            }
        }
    }
}

/// Hive flagged a request input or an output image.
#[derive(Debug)]
pub(crate) struct Moderated {
    pub(crate) what: String,
    /// `input` or `output`, as OpenAI's `moderation_stage`.
    pub(crate) stage: &'static str,
    pub(crate) flags: Vec<(String, f64)>,
}

impl fmt::Display for Moderated {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (what, flags) = (&self.what, &self.flags);
        write!(f, "{what} flagged by Hive moderation: {flags:?}")
    }
}

impl std::error::Error for Moderated {}

/// Flags from one Hive call. Failures are gateway errors.
fn hive_flags(
    sent: Result<ureq::Response, ureq::Error>,
    classes: &[&str],
    threshold: f64,
) -> Result<Vec<(String, f64)>, Error> {
    let down = |status, why: String| {
        Refused::new(status, "upstream_error", format!("Hive moderation: {why}"))
    };
    let resp = sent.map_err(|e| match &e {
        ureq::Error::Status(code, _) => down(gateway(*code), e.to_string()),
        ureq::Error::Transport(t) if timed_out(t) => down(504, e.to_string()),
        ureq::Error::Transport(_) => down(502, e.to_string()),
    })?;
    let val: Value = serde_json::from_reader(resp.into_reader())
        .map_err(|e| down(502, format!("reply is not JSON: {e}")))?;
    parse_flags(&val, classes, threshold).map_err(|e| down(502, e.to_string()).into())
}

/// Fails when `flags` is not empty.
pub(crate) fn verdict(
    what: &str,
    stage: &'static str,
    flags: Vec<(String, f64)>,
) -> Result<(), Error> {
    if flags.is_empty() {
        return Ok(());
    }
    let what = what.to_string();
    Err(Moderated { what, stage, flags }.into())
}

/// `text` in overlapping windows of at most 1024 UTF-16 units.
pub(crate) fn text_windows(text: &str) -> Vec<&str> {
    // Each char boundary, with the UTF-16 units before it.
    let mut marks = Vec::with_capacity(text.len() + 1);
    let mut units = 0;
    for (at, c) in text.char_indices() {
        marks.push((at, units));
        units += c.len_utf16();
    }
    marks.push((text.len(), units));
    let (mut windows, mut first) = (Vec::new(), 0);
    loop {
        let most = marks[first].1 + HIVE_TEXT_UNITS;
        let last = marks.partition_point(|&(_, u)| u <= most) - 1;
        windows.push(&text[marks[first].0..marks[last].0]);
        if last + 1 == marks.len() {
            return windows;
        }
        let back = marks[last].1 - HIVE_TEXT_OVERLAP;
        first = marks.partition_point(|&(_, u)| u < back).max(first + 1);
    }
}

/// Rejects `text` if Hive flags one of its windows.
pub(crate) fn screen_text(
    keys: &HiveKeys,
    (what, stage): (&str, &'static str),
    text: &str,
) -> Result<(), Error> {
    let Some(key) = keys.text.as_deref() else {
        return Ok(());
    };
    // Hive reads 1024 units, so longer prompts go in windows.
    let peer = tessera_http::Peer::current();
    let url = keys.text_url.as_deref().unwrap_or(HIVE_TEXT_URL);
    for window in text_windows(text).into_iter().filter(|w| !w.is_empty()) {
        super::wanted(peer.as_ref())?;
        let body = serde_json::to_string(&json!({"input": [{"text": window}]}))?;
        let sent = tessera_http::client::AGENT
            .post(url)
            .timeout(TEXT_TIMEOUT)
            .set("Authorization", &format!("Bearer {key}"))
            .set("Content-Type", "application/json")
            .send_string(&body);
        let flags = hive_flags(sent, TEXT_CLASSES, HIVE_TEXT_THRESHOLD)?;
        verdict(what, stage, flags)?;
    }
    Ok(())
}

/// A fresh multipart boundary with 128 unpredictable bits.
pub(crate) fn boundary() -> String {
    let random =
        || std::collections::hash_map::RandomState::new().hash_one(std::time::Instant::now());
    format!("----TesseraHive{:016x}{:016x}", random(), random())
}

/// One `media` form part around `png_bytes`, and its content type.
pub(crate) fn media_form(png_bytes: &[u8]) -> (Vec<u8>, String) {
    let boundary = boundary();
    let mut payload = Vec::with_capacity(png_bytes.len() + 256);
    payload.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"media\"; filename=\"image.png\"\r\nContent-Type: image/png\r\n\r\n"
        )
        .as_bytes(),
    );
    payload.extend_from_slice(png_bytes);
    payload.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (payload, format!("multipart/form-data; boundary={boundary}"))
}

/// Rejects `image` when Hive visual moderation flags it.
pub(crate) fn screen_image(
    keys: &HiveKeys,
    (what, stage): (&str, &'static str),
    image: &RgbImage,
) -> Result<(), Error> {
    let Some(key) = keys.visual.as_deref() else {
        return Ok(());
    };
    let mut png = Vec::new();
    // fdeflate on RGB, as `png::encode` writes opaque images.
    let fast = PngEncoder::new_with_quality(&mut png, CompressionType::Fast, FilterType::Adaptive);
    let (w, h) = (image.width as u32, image.height as u32);
    fast.write_image(&image.pixels, w, h, ExtendedColorType::Rgb8)
        .map_err(|e| format!("png encode failed: {e}"))?;
    let (payload, content_type) = media_form(&png);
    let sent = tessera_http::client::AGENT
        .post(HIVE_VISUAL_URL)
        .timeout(VISUAL_TIMEOUT)
        .set("Authorization", &format!("Bearer {key}"))
        .set("Content-Type", &content_type)
        .send_bytes(&payload);
    let flags = hive_flags(sent, VISUAL_CLASSES, HIVE_VISUAL_THRESHOLD)?;
    verdict(what, stage, flags)
}
