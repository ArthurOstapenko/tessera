//! Image fields past the prompt: sizes, files, streams, unread ones.

use crate::http::{bad, parse_size, picture};
use crate::ideogram::schedule::aspect_size;
use serde_json::{Map, Value, json};
use tessera_http::Response;
use tessera_tasks::Error;
use tessera_tasks::api::{Image, Painted, Sizes};
use tessera_tasks::png::Format;

/// A 400 that names the request field to change.
#[derive(Debug)]
pub(crate) struct Wrong(pub &'static str, pub String);

impl std::fmt::Display for Wrong {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.1)
    }
}

impl std::error::Error for Wrong {}

/// `size`, else the size of `aspect_ratio` at the default pixels.
pub(crate) fn sized(
    (size, ratio): (Option<&str>, Option<&str>),
    s: Sizes,
    allow_none: bool,
) -> Result<Option<(usize, usize)>, Response> {
    let Some(ratio) = ratio else {
        return parse_size(size, s, allow_none);
    };
    let terms = aspect_terms(size, ratio, s).map_err(|e| bad(e, "aspect_ratio"))?;
    let size = aspect_size(terms, s.default * s.default).map_err(|e| bad(e, "aspect_ratio"))?;
    Ok(Some(size))
}

/// The terms of `aspect_ratio`, as 16:9 or 16x9.
pub fn aspect_terms(size: Option<&str>, ratio: &str, s: Sizes) -> Result<(u64, u64), String> {
    if size.is_some_and(|v| v != "auto") {
        return Err("send `size` or `aspect_ratio`, not both".into());
    }
    if !s.rectangular {
        return Err("this model makes square pictures: send `size`".into());
    }
    let terms = ratio.split_once(':').or_else(|| ratio.split_once('x'));
    let terms = terms.and_then(|(w, h)| Some((w.parse::<u64>().ok()?, h.parse::<u64>().ok()?)));
    let wrong = "`aspect_ratio` must be two positive integers, as 16:9 or 16x9";
    terms.filter(|&(w, h)| w > 0 && h > 0).ok_or(wrong.into())
}

/// Aspect `w:h` within `pixels`, floored to multiples of `step`.
pub fn aspect_within((w, h): (u64, u64), pixels: usize, step: usize) -> (usize, usize) {
    // Exact integer square roots, floored to the step.
    let side = |a: u64, b: u64| {
        let root = (pixels as u128 * u128::from(a) / u128::from(b)).isqrt() as usize;
        (root / step * step).max(step)
    };
    (side(w, h), side(h, w))
}

/// `stream` and `partial_images`, in OpenAI's range of 0 to 3.
pub(crate) fn streamed(
    stream: Option<bool>,
    partials: Option<&Value>,
) -> Result<(bool, usize), Response> {
    let partials = match partials {
        None | Some(Value::Null) => 0,
        Some(v) => v.as_u64().filter(|&p| p <= 3).ok_or_else(|| {
            bad(
                "`partial_images` must be an integer from 0 to 3",
                "partial_images",
            )
        })?,
    };
    let stream = stream.unwrap_or(false);
    if partials > 0 && !stream {
        return Err(bad(
            "`partial_images` needs `stream: true`",
            "partial_images",
        ));
    }
    Ok((stream, partials as usize))
}

/// The policy for image fields the routes do not read.
pub(crate) enum Unread {
    /// The value changes nothing, as `stream: false`.
    Neutral,
    /// Accepted, also when strict: the picture stays the same.
    Harmless,
    /// Refused when strict: the picture could differ.
    Unhonoured,
    Refused(String),
    /// Not an OpenAI image field.
    Unknown,
}

pub(crate) fn unread(key: &str, value: &Value) -> Unread {
    let is = |neutral: &[Value]| value.is_null() || neutral.contains(value);
    let (neutral, needs) = match key {
        "user" | "safety_identifier" | "moderation" if !value.is_null() => return Unread::Harmless,
        "quality" => (is(&[json!("auto")]), ""),
        "style" | "input_fidelity" | "user" | "safety_identifier" | "moderation" => (is(&[]), ""),
        "stream" => (is(&[json!(false)]), "false: answers are one JSON body"),
        "partial_images" => (is(&[json!(0)]), "0: answers are one JSON body"),
        "background" => (is(&[json!("auto"), json!("opaque")]), "auto or opaque"),
        _ => return Unread::Unknown,
    };
    match (neutral, needs) {
        (true, _) => Unread::Neutral,
        (false, "") => Unread::Unhonoured,
        (false, needs) => Unread::Refused(format!("`{key}` must be {needs}, not {value}")),
    }
}

/// The body and its format, less neutral and strict-harmless fields.
pub fn drop_ignored(body: &[u8], strict: bool) -> Result<(Vec<u8>, Format), (String, String)> {
    let Ok(Value::Object(mut map)) = serde_json::from_slice(body) else {
        return Ok((body.to_vec(), Format::Png));
    };
    let (name, level) = (
        map.shift_remove("output_format"),
        map.shift_remove("output_compression"),
    );
    let format = file_format(name.as_ref(), level.as_ref()).map_err(|(e, key)| (e, key.into()))?;
    let mut kept = Map::new();
    for (key, value) in map {
        // The route logs or refuses what stays, in one place.
        match unread(&key, &value) {
            Unread::Refused(message) => return Err((message, key)),
            Unread::Neutral => {}
            Unread::Harmless if strict => {}
            _ => drop(kept.insert(key, value)),
        }
    }
    Ok((Value::Object(kept).to_string().into_bytes(), format))
}

/// The picture format of `output_format` and `output_compression`.
pub(crate) fn file_format(
    name: Option<&Value>,
    level: Option<&Value>,
) -> Result<Format, (String, &'static str)> {
    let name = match name {
        None | Some(Value::Null) => "png",
        Some(v) => v
            .as_str()
            .ok_or(("`output_format` must be a string".into(), "output_format"))?,
    };
    let level = match level {
        None | Some(Value::Null) => 100,
        Some(v) => v.as_u64().unwrap_or(u64::MAX),
    };
    Format::named(name, level)
}

/// OpenAI's `background` of `image`: transparent if any pixel is.
pub(crate) fn background(image: &Image) -> &'static str {
    match image.rgba.as_chunks::<4>().0.iter().any(|px| px[3] < 255) {
        true => "transparent",
        false => "opaque",
    }
}

/// The images body: `data` and its format, size and background.
pub fn reply(created: u64, data: Vec<Value>, painted: &[Painted], format: Format) -> Value {
    let size = (painted.first()).map(|p| format!("{}x{}", p.image.width, p.image.height));
    let clear = |p: &Painted| background(&p.image) == "transparent";
    let background = match painted.iter().any(clear) {
        true => "transparent",
        false => "opaque",
    };
    let format = format.name();
    json!({"created": created, "data": data, "output_format": format, "size": size,
        "background": background})
}

/// The images body of a square painter's `images`.
pub fn pictures(created: u64, images: Vec<Image>, format: Format) -> Result<Value, Error> {
    let painted: Vec<Painted> = images.into_iter().map(Painted::from).collect();
    let data: Result<_, _> = painted.iter().map(|p| picture(p, format)).collect();
    Ok(reply(created, data?, &painted, format))
}
