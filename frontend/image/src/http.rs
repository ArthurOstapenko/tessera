//! HTTP helpers for `/v1/images/generations` (rectangular) and `/v1/images/edits`.

use crate::ideogram::request::{named, prompts};
use crate::ideogram::safety::Moderated;
use crate::ideogram::schedule::{MAX_IMAGE_PIXELS, aspect_size};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::time::Duration;
use tessera_http::{Request, Response, base64, openai_error};
use tessera_overlay::adapters::{Choice, Command, Policy};
use tessera_tasks::Error;
use tessera_tasks::api::{
    GenerateImage, ImageRequest, Painted, Prompts, Sizes, error_status, seed, seed_text,
};
use tessera_tasks::audio::multipart_parts;
use tessera_tasks::png::{self, Format};
use tessera_tasks::vision::decode_uri;

/// The largest PNG of `pixels` at `channels`: stored deflate blocks.
const fn png_bound(pixels: usize, channels: usize) -> usize {
    let side = pixels.isqrt();
    // One filter byte a row.
    let raw = side * (1 + side * channels);
    // 5 bytes per stored block of 65,535, zlib header, checksum.
    let zlib = raw + raw.div_ceil(65_535) * 5 + 6;
    // Per-8 KiB IDAT overhead, as libpng, plus header chunks.
    zlib + zlib.div_ceil(8192) * 12 + 45
}

/// Images one request makes: OpenAI's most for `n`.
pub const MOST_IMAGES: usize = 10;
/// Images one prompt reads, as OpenAI edits allow.
const MOST_REFERENCES: usize = 16;
/// Characters in one prompt, as OpenAI image prompts allow.
const MOST_PROMPT_CHARS: usize = 32_000;

/// Default upload bytes: a 4096^2 RGBA image and mask, base64.
const EDIT_BODY: usize = 2 * png_bound(MAX_IMAGE_PIXELS, 4).div_ceil(3) * 4
    // Each prompt character as a six-byte JSON escape.
    + MOST_PROMPT_CHARS * 6;

/// The routes that take upload bytes: images to edit.
pub const UPLOADS: &[&str] = &["/v1/images/edits"];

/// Upload bytes for `--image-upload-mib`, else `EDIT_BODY`.
pub fn upload_bytes(mib: Option<&str>) -> Result<usize, String> {
    let Some(mib) = mib else {
        return Ok(EDIT_BODY);
    };
    let bytes = (mib.parse::<usize>().ok()).and_then(|m| m.checked_mul(1 << 20));
    bytes.ok_or_else(|| format!("--image-upload-mib {mib} is not a size in MiB"))
}

/// A refusal with its HTTP status and OpenAI error `code`.
#[derive(Debug)]
pub struct Refused {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
    /// The expected wait, sent as `Retry-After`.
    pub retry: Option<Duration>,
}

impl Refused {
    pub fn new(status: u16, code: &'static str, message: impl Into<String>) -> Self {
        let message = message.into();
        Self {
            status,
            code,
            message,
            retry: None,
        }
    }

    /// This refusal, with `wait` as `Retry-After` unless zero.
    pub fn after(self, wait: Duration) -> Self {
        let retry = (!wait.is_zero()).then_some(wait);
        Self { retry, ..self }
    }
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Refused {}

/// A 400 that names the request field to change.
#[derive(Debug)]
pub(crate) struct Wrong(pub &'static str, pub String);

impl std::fmt::Display for Wrong {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.1)
    }
}

impl std::error::Error for Wrong {}

fn fail(status: u16, message: impl Into<String>, param: Option<&str>) -> Response {
    openai_error(status, message, param, None)
}

/// The OpenAI error answer for a failed image request.
pub fn failure(e: &Error) -> Response {
    let message = e.to_string();
    if e.is::<tessera_tasks::worker::Stopped>() {
        return openai_error(503, message, None, Some("service_unavailable"));
    }
    if let Some(Wrong(param, _)) = e.downcast_ref::<Wrong>() {
        return bad(message, param);
    }
    if let Some(r) = e.downcast_ref::<Refused>() {
        let mut refused = openai_error(r.status, message, None, Some(r.code));
        // Whole seconds, rounded up, however long.
        let seconds = r.retry.map(|w| (w.as_secs_f64().ceil() as u64).to_string());
        refused.headers.extend(seconds.map(|s| ("Retry-After", s)));
        return refused;
    }
    if let Some(m) = e.downcast_ref::<Moderated>() {
        let categories: Vec<&str> = m.flags.iter().map(|(c, _)| c.as_str()).collect();
        let details = json!({"moderation_stage": m.stage, "categories": categories});
        let error = json!({"message": message, "type": "image_generation_user_error",
            "param": null, "code": "moderation_blocked", "moderation_details": details});
        return Response::json(400, &json!({ "error": error }));
    }
    let status = error_status(e);
    let code = (502..=504).contains(&status).then_some("upstream_error");
    openai_error(status, message, None, code)
}

fn bad(message: impl Into<String>, param: &str) -> Response {
    fail(400, message, Some(param))
}

/// Parses `"WxH"` size strings, allowing rectangular dimensions when supported.
pub fn parse_size(
    size: Option<&str>,
    s: Sizes,
    allow_rect: bool,
    allow_none: bool,
) -> Result<Option<(usize, usize)>, Response> {
    let Some(size) = size.filter(|v| *v != "auto") else {
        return Ok((!allow_none).then_some((s.default, s.default)));
    };
    let wrong = || {
        let shape = if allow_rect { "WxH" } else { "square WxH" };
        bad(
            format!(
                "`size` must be {shape}, multiples of {} up to {}",
                s.step, s.largest
            ),
            "size",
        )
    };
    let (w, h) = size.split_once('x').ok_or_else(wrong)?;
    let (w, h): (usize, usize) = (
        w.parse().map_err(|_| wrong())?,
        h.parse().map_err(|_| wrong())?,
    );
    if !allow_rect {
        if w != h {
            return Err(wrong());
        }
        s.square(w).map_err(|_| wrong())?;
    } else if w == 0 || h == 0 || !w.is_multiple_of(s.step) || !h.is_multiple_of(s.step) {
        return Err(wrong());
    }
    Ok(Some((w, h)))
}

/// `size`, else the size of `aspect_ratio` at the default pixels.
fn sized(
    (size, ratio): (Option<&str>, Option<&str>),
    s: Sizes,
    allow_rect: bool,
    allow_none: bool,
) -> Result<Option<(usize, usize)>, Response> {
    let Some(ratio) = ratio else {
        return parse_size(size, s, allow_rect, allow_none);
    };
    let wrong = |e: &str| bad(e, "aspect_ratio");
    if size.is_some_and(|v| v != "auto") {
        return Err(wrong("send `size` or `aspect_ratio`, not both"));
    }
    if !allow_rect {
        return Err(wrong("this model makes square pictures: send `size`"));
    }
    let terms = ratio.split_once(':').or_else(|| ratio.split_once('x'));
    let terms = terms.and_then(|(w, h)| Some((w.parse::<u64>().ok()?, h.parse::<u64>().ok()?)));
    let Some(terms) = terms.filter(|&(w, h)| w > 0 && h > 0) else {
        return Err(wrong(
            "`aspect_ratio` must be two positive integers, as 16:9 or 16x9",
        ));
    };
    let size = aspect_size(terms, s.default * s.default).map_err(|e| wrong(&e))?;
    Ok(Some(size))
}

fn parse_bool_field(s: &str, name: &str) -> Result<bool, Response> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(bad(format!("invalid boolean for `{name}`"), name)),
    }
}

/// The policy for image fields the routes do not read.
enum Unread {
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

fn unread(key: &str, value: &Value) -> Unread {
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
fn file_format(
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

/// The served model name and its field policy, for edits.
pub struct Served<'a> {
    pub name: &'a str,
    /// Unknown fields refuse the request. Else they warn.
    pub strict: bool,
    pub created: u64,
}

/// An edit body: the request, `model`, and other fields.
type Edit = (ImageRequest, Option<String>, Map<String, Value>);

/// Refuses another model's name and fields this server cannot honour.
fn check_fields(
    model: Option<&str>,
    extra: Map<String, Value>,
    served: &Served,
) -> Result<(), Response> {
    if let Some(model) = model.filter(|m| *m != served.name) {
        let message = format!("The model `{model}` does not exist.");
        let code = Some("model_not_found");
        return Err(openai_error(404, message, Some("model"), code));
    }
    let mut dropped = Vec::new();
    for (key, value) in &extra {
        let strict = served.strict;
        match unread(key, value) {
            Unread::Neutral => {}
            Unread::Refused(message) => return Err(bad(message, key)),
            Unread::Unhonoured if strict => {
                return Err(bad(format!("{key} is not available on this model"), key));
            }
            Unread::Unknown if strict => return Err(bad(format!("`{key}` is not supported"), key)),
            Unread::Harmless | Unread::Unhonoured | Unread::Unknown => dropped.push(key.as_str()),
        }
    }
    if !dropped.is_empty() {
        let names = tessera_http::log_names(dropped);
        eprintln!("tessera-serve: ignored fields: {names}");
    }
    Ok(())
}

/// The JSON `/v1/images/generations` body for rectangle painters.
#[derive(Deserialize)]
struct JsonGeneration {
    prompt: Prompts,
    n: Option<usize>,
    size: Option<String>,
    aspect_ratio: Option<String>,
    seed: Option<Value>,
    response_format: Option<String>,
    output_format: Option<Value>,
    output_compression: Option<Value>,
    #[serde(flatten)]
    knobs: Knobs,
    model: Option<String>,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

/// Handles `POST /v1/images/generations` for rectangle painters.
pub fn generations(paint: &dyn GenerateImage, body: &[u8], served: &Served) -> Response {
    let parsed = parse_generation(body, paint.sizes());
    match parsed {
        Ok(edit) => respond(paint, edit, served),
        Err(resp) => resp,
    }
}

fn parse_generation(body: &[u8], sizes: Sizes) -> Result<Edit, Response> {
    let r: JsonGeneration =
        serde_json::from_slice(body).map_err(|e| fail(400, e.to_string(), None))?;
    let n = count(r.n, r.response_format.as_deref())?;
    let mut prompts = r.prompt.list().map_err(|e| bad(e, "prompt"))?.into_iter();
    let prompt = prompts.next().expect("a prompt list is not empty");
    let req = ImageRequest {
        prompt,
        batch: prompts.map(|p| (p, Vec::new())).collect(),
        n,
        seed: seed(r.seed.as_ref()).map_err(|e| bad(e, "seed"))?,
        format: file_format(r.output_format.as_ref(), r.output_compression.as_ref())
            .map_err(|(e, key)| bad(e, key))?,
        size: sized(
            (r.size.as_deref(), r.aspect_ratio.as_deref()),
            sizes,
            true,
            false,
        )?,
        ..ImageRequest::default()
    };
    Ok((r.knobs.apply(req)?, r.model, r.extra))
}

/// `n`, checked, and only base64 answers.
fn count(n: Option<usize>, format: Option<&str>) -> Result<usize, Response> {
    let n = n.unwrap_or(1);
    if n == 0 || n > MOST_IMAGES {
        return Err(bad(format!("`n` must be 1 to {MOST_IMAGES}"), "n"));
    }
    if format.is_some_and(|f| f != "b64_json") {
        return Err(bad("`b64_json` is the supported format", "response_format"));
    }
    Ok(n)
}

/// Ideogram sampler and pipeline fields, past OpenAI's.
#[derive(Deserialize)]
struct Knobs {
    #[serde(default)]
    loras: Vec<Choice>,
    #[serde(default)]
    lora_mode: Policy,
    times: Option<Vec<f32>>,
    exact_grid: Option<bool>,
    mask_mode: Option<tessera_tasks::api::MaskMode>,
    magic_prompt: Option<bool>,
    snapback: Option<bool>,
    steps: Option<usize>,
    mu: Option<f64>,
    std: Option<f64>,
    alpha: Option<f64>,
    #[serde(alias = "guidance_scale")]
    guidance: Option<f32>,
    negative_prompt: Option<String>,
    verify_caption: Option<bool>,
}

impl Knobs {
    /// `req` with these fields. They must be finite.
    fn apply(self, req: ImageRequest) -> Result<ImageRequest, Response> {
        let floats = [("mu", self.mu), ("std", self.std), ("alpha", self.alpha)];
        let mut infinite = floats
            .iter()
            .filter(|(_, v)| v.is_some_and(|v| !v.is_finite()));
        if let Some((name, _)) = infinite.next() {
            return Err(bad(format!("`{name}` must be a finite number"), name));
        }
        Ok(ImageRequest {
            times: self.times,
            loras: self.loras,
            lora_mode: self.lora_mode,
            exact_grid: self.exact_grid.unwrap_or(false),
            mask_mode: self.mask_mode.unwrap_or_default(),
            magic_prompt: self.magic_prompt,
            snapback: self.snapback,
            steps: self.steps,
            mu: self.mu,
            std: self.std,
            alpha: self.alpha,
            guidance: self.guidance,
            negative_prompt: self.negative_prompt,
            verify_caption: self.verify_caption,
            ..req
        })
    }
}

fn respond(
    paint: &dyn GenerateImage,
    (mut req, model, mut extra): Edit,
    served: &Served,
) -> Response {
    let expand = match extra.shift_remove("expand_only") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(v)) => v,
        _ => return bad("expected a boolean", "expand_only"),
    };
    req.opaque = extra.get("background").is_some_and(|v| v == "opaque");
    let checked = check_fields(model.as_deref(), extra, served);
    if let Err(resp) = checked.and_then(|()| openai_limits(&req)) {
        return resp;
    }
    if !expand {
        return answer(paint, &req, served);
    }
    if req.magic_prompt == Some(false) || req.n != 1 {
        return bad("expand_only requires Magic Prompt and n=1", "expand_only");
    }
    req.magic_prompt = Some(true);
    match paint.expand(&req) {
        Ok(data) => Response::json(200, &json!({"created":served.created,"data":data})),
        Err(e) => failure(&e),
    }
}

/// Refuses requests past OpenAI's own image API limits.
fn openai_limits(req: &ImageRequest) -> Result<(), Response> {
    let all = prompts(req);
    let (n, count) = (req.n, all.len());
    let made = n.saturating_mul(count);
    if made > MOST_IMAGES {
        let message = format!("{count} prompts at `n` {n} make {made} images, above {MOST_IMAGES}");
        return Err(bad(message, "n"));
    }
    let long = |text: &str| text.chars().count() > MOST_PROMPT_CHARS;
    let most = format!("above {MOST_PROMPT_CHARS} characters");
    if req.negative_prompt.as_deref().is_some_and(long) {
        let message = format!("`negative_prompt` is {most}");
        return Err(bad(message, "negative_prompt"));
    }
    for (k, (prompt, refs)) in all.into_iter().enumerate() {
        let at = named(k, count);
        if long(prompt) {
            return Err(bad(format!("{at} is {most}"), "prompt"));
        }
        if refs.len() > MOST_REFERENCES {
            let message = format!("{at} takes {} images, above {MOST_REFERENCES}", refs.len());
            return Err(bad(message, "image"));
        }
    }
    Ok(())
}

/// Paints `req`: the images JSON, or an OpenAI error.
fn answer(paint: &dyn GenerateImage, req: &ImageRequest, served: &Served) -> Response {
    match paint.reserved_images(req) {
        Ok((painted, _guard)) => {
            let mut body = reply(served.created, Vec::new(), &painted, req.format);
            let mut data = Vec::with_capacity(painted.len());
            let peer = tessera_http::Peer::current();
            // Each picture frees once encoded.
            for item in painted {
                let wanted = crate::ideogram::wanted(peer.as_ref());
                match wanted.and_then(|()| picture(&item, req.format)) {
                    Ok(item) => data.push(item),
                    Err(e) => return failure(&e),
                }
            }
            body["data"] = Value::Array(data);
            Response::json(200, &body)
        }
        Err(e) => failure(&e),
    }
}

/// Handles `POST /v1/images/edits` (multipart/form-data or JSON body).
pub fn edits(paint: &dyn GenerateImage, req: &Request, served: &Served) -> Response {
    if !paint.supports_edits() {
        return fail(
            404,
            "the loaded image model does not support /v1/images/edits",
            None,
        );
    }
    let content_type = req.header("content-type").unwrap_or("");
    let parsed = if content_type
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
    {
        parse_multipart_edit(
            content_type,
            &req.body,
            paint.sizes(),
            paint.supports_rect(),
        )
    } else {
        parse_json_edit(&req.body, paint.sizes(), paint.supports_rect())
    };
    match parsed {
        Ok(edit) => respond(paint, edit, served),
        Err(resp) => resp,
    }
}

/// One images response entry, with any Magic Prompt rewrite.
pub fn picture(painted: &Painted, format: Format) -> Result<Value, Error> {
    let mut item = json!({"b64_json": base64(&png::encode_as(&painted.image, format)?)});
    if let Some(info) = &painted.render {
        item["seed"] = json!(info.seed);
        item["render"] = json!(info);
    }
    if let Some(caption) = &painted.caption {
        item["revised_prompt"] = json!(caption);
    }
    if let Some(brief) = &painted.brief {
        item["brief"] = json!(brief);
    }
    Ok(item)
}

/// The images body: `data` and its format, size and background.
pub fn reply(created: u64, data: Vec<Value>, painted: &[Painted], format: Format) -> Value {
    let size = (painted.first()).map(|p| format!("{}x{}", p.image.width, p.image.height));
    let clear = |p: &Painted| p.image.rgba.as_chunks::<4>().0.iter().any(|px| px[3] < 255);
    let background = match painted.iter().any(clear) {
        true => "transparent",
        false => "opaque",
    };
    let format = format.name();
    json!({"created": created, "data": data, "output_format": format, "size": size,
        "background": background})
}

fn parse_multipart_edit(
    content_type: &str,
    body: &[u8],
    sizes: Sizes,
    allow_rect: bool,
) -> Result<Edit, Response> {
    let parts = multipart_parts(content_type, body).map_err(|e| bad(e, "image"))?;
    let mut model = None;
    let mut extra = Map::new();
    let mut prompt: Option<String> = None;
    let mut n = 1usize;
    let mut seed_given = None;
    let mut output = [None, None];
    let mut size_str: Option<String> = None;
    let mut aspect_ratio: Option<String> = None;
    let mut references = Vec::new();
    let mut mask = None;
    let mut change_reference = None;
    let mut magic_prompt = None;
    let mut snapback = None;
    let mut steps = None;
    let mut mu = None;
    let mut std = None;
    let mut alpha = None;
    let mut guidance = None;
    let mut negative_prompt = None;
    let mut verify_caption = None;
    let mut times = None;
    let mut loras = None;
    let mut lora_mode = None;
    let mut exact_grid = false;
    let mut mask_mode = Default::default();
    let mut seen = std::collections::HashSet::new();

    for part in parts {
        let raw = || {
            std::str::from_utf8(part.data)
                .map_err(|_| bad(format!("non-UTF-8 field `{}`", part.name), part.name))
        };
        let text = || raw().map(str::trim);
        let file = || match part.data.is_empty() {
            true => Err(bad(format!("`{}` is empty", part.name), part.name)),
            false => Ok(part.data.to_vec()),
        };
        let field = match part.name {
            "guidance_scale" => "guidance",
            name => name,
        };
        if !matches!(field, "image" | "image[]" | "images") && !seen.insert(field) {
            return Err(bad(format!("duplicate `{field}`"), part.name));
        }
        match part.name {
            "image" | "image[]" | "images" => {
                if !part.data.is_empty() {
                    references.push(part.data.to_vec());
                }
            }
            name if indexed(name) => {
                let hint = format!("send each image as `image[]` or `image`, not `{name}`");
                return Err(bad(hint, name));
            }
            "mask" => mask = Some(file()?),
            "change_reference" => change_reference = Some(file()?),
            "loras" => {
                loras = Some(
                    serde_json::from_str::<Vec<Choice>>(text()?)
                        .map_err(|e| bad(e.to_string(), "loras"))?,
                );
            }
            "lora_mode" => {
                lora_mode = Some(
                    serde_json::from_value::<Policy>(Value::from(text()?))
                        .map_err(|e| bad(e.to_string(), "lora_mode"))?,
                );
            }
            "times" => {
                times = Some(
                    serde_json::from_str(text()?)
                        .map_err(|_| bad("expected a list of times", "times"))?,
                )
            }
            "mask_mode" => {
                mask_mode = serde_json::from_value(Value::from(text()?))
                    .map_err(|_| bad("expected auto, luma or strict", "mask_mode"))?
            }
            "exact_grid" => exact_grid = parse_bool_field(text()?, "exact_grid")?,
            "expand_only" => {
                extra.insert(
                    part.name.into(),
                    Value::Bool(parse_bool_field(text()?, "expand_only")?),
                );
            }
            "prompt" => prompt = Some(raw()?.to_string()),
            "output_format" => output[0] = Some(Value::from(text()?)),
            // Text that is not a number fails as `false` does.
            "output_compression" => {
                output[1] = Some(serde_json::from_str(text()?).unwrap_or(Value::Bool(false)));
            }
            "size" => size_str = Some(text()?.to_string()),
            "aspect_ratio" => aspect_ratio = Some(text()?.to_string()),
            "n" => {
                n = text()?.parse().map_err(|_| bad("invalid `n`", "n"))?;
            }
            "seed" => seed_given = Some(seed_text(text()?).map_err(|e| bad(e, "seed"))?),
            "response_format" => {
                let fmt = text()?;
                if fmt != "b64_json" {
                    return Err(bad("`b64_json` is the supported format", "response_format"));
                }
            }
            "magic_prompt" => magic_prompt = Some(parse_bool_field(text()?, "magic_prompt")?),
            "snapback" => snapback = Some(parse_bool_field(text()?, "snapback")?),
            "verify_caption" => verify_caption = Some(parse_bool_field(text()?, "verify_caption")?),
            "steps" => {
                steps = Some(
                    text()?
                        .parse()
                        .map_err(|_| bad("invalid `steps`", "steps"))?,
                )
            }
            "mu" => mu = Some(finite(text()?, "mu")?),
            "std" => std = Some(finite(text()?, "std")?),
            "alpha" => alpha = Some(finite(text()?, "alpha")?),
            "negative_prompt" => negative_prompt = Some(raw()?.to_owned()),
            "guidance" | "guidance_scale" => guidance = Some(finite(text()?, part.name)? as f32),
            "model" => model = Some(text()?.to_string()),
            name => {
                // Form values read as JSON where they parse, as `false`.
                let value = text().map_or(Value::Null, |t| {
                    serde_json::from_str(t).unwrap_or_else(|_| Value::from(t))
                });
                extra.insert(name.to_string(), value);
            }
        }
    }
    let prompt = prompt.ok_or_else(|| bad("missing `prompt`", "prompt"))?;
    if references.is_empty() {
        return Err(bad("at least one `image` is required", "image"));
    }
    count(Some(n), None)?;
    let size = sized(
        (size_str.as_deref(), aspect_ratio.as_deref()),
        sizes,
        allow_rect,
        true,
    )?;
    let req = ImageRequest {
        prompt,
        n,
        seed: seed_given
            .map_or_else(|| seed(None), Ok)
            .map_err(|e| bad(e, "seed"))?,
        format: file_format(output[0].as_ref(), output[1].as_ref()).map_err(|(e, k)| bad(e, k))?,
        size,
        references,
        mask,
        change_reference,
        magic_prompt,
        snapback,
        steps,
        mu,
        std,
        alpha,
        guidance,
        negative_prompt,
        verify_caption,
        batch: Vec::new(),
        times,
        loras: loras.unwrap_or_default(),
        lora_mode: lora_mode.unwrap_or_default(),
        mask_mode,
        opaque: false,
        exact_grid,
    };
    Ok((req, model, extra))
}

/// Whether `name` is an indexed image part, as `image[0]`.
fn indexed(name: &str) -> bool {
    match name.strip_prefix("image[").map(str::as_bytes) {
        Some([digits @ .., b']']) => !digits.is_empty() && digits.iter().all(u8::is_ascii_digit),
        _ => false,
    }
}

/// A finite float form field.
fn finite(text: &str, name: &str) -> Result<f64, Response> {
    match text.parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(bad(format!("`{name}` must be a finite number"), name)),
    }
}

/// A data URI, base64 string, or `image_url` or `file_id` object.
#[derive(Deserialize)]
#[serde(untagged)]
enum JsonImage {
    Uri(String),
    Ref {
        image_url: Option<String>,
        file_id: Option<String>,
    },
}

impl JsonImage {
    fn bytes(&self, name: &str) -> Result<Vec<u8>, Response> {
        let uri = match self {
            Self::Uri(s) => s,
            Self::Ref {
                image_url: Some(s),
                file_id: None,
            } => s,
            Self::Ref {
                image_url: None,
                file_id: Some(_),
            } => {
                let msg = "`file_id` needs the Files API, which this server does not have; send `image_url`";
                return Err(bad(msg, name));
            }
            Self::Ref { .. } => {
                let msg = "an image object takes exactly one of `image_url` or `file_id`";
                return Err(bad(msg, name));
            }
        };
        decode_uri(uri).map_err(|e| bad(e.to_string(), name))
    }
}

/// One image, a list, or one list per batch prompt.
#[derive(Deserialize)]
#[serde(untagged)]
enum JsonImages {
    One(JsonImage),
    Many(Vec<JsonImage>),
    Each(Vec<Vec<JsonImage>>),
}

impl JsonImages {
    /// One list of reference bytes per prompt, for `prompts` prompts.
    fn lists(&self, prompts: usize) -> Result<Vec<Vec<Vec<u8>>>, Response> {
        let decode = |list: &[JsonImage]| -> Result<Vec<Vec<u8>>, Response> {
            list.iter().map(|i| i.bytes("image")).collect()
        };
        let lists = match self {
            Self::One(one) if prompts == 1 => vec![vec![one.bytes("image")?]],
            Self::Many(many) if prompts == 1 => vec![decode(many)?],
            Self::Each(each) if each.len() == prompts => {
                each.iter().map(|l| decode(l)).collect::<Result<_, _>>()?
            }
            _ => {
                return Err(bad(
                    "a `prompt` list takes one image list per prompt",
                    "image",
                ));
            }
        };
        if lists.iter().all(Vec::is_empty) {
            return Err(bad("at least one `image` is required", "image"));
        }
        Ok(lists)
    }
}

/// The JSON `/v1/images/edits` body.
#[derive(Deserialize)]
struct JsonEdit {
    prompt: Prompts,
    #[serde(alias = "images")]
    image: JsonImages,
    /// Snapback only: transparent (OpenAI), else bright, pixels mark changes.
    mask: Option<JsonImage>,
    change_reference: Option<JsonImage>,
    n: Option<usize>,
    size: Option<String>,
    aspect_ratio: Option<String>,
    seed: Option<Value>,
    response_format: Option<String>,
    output_format: Option<Value>,
    output_compression: Option<Value>,
    #[serde(flatten)]
    knobs: Knobs,
    model: Option<String>,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

pub(crate) fn parse_json_edit(
    body: &[u8],
    sizes: Sizes,
    allow_rect: bool,
) -> Result<Edit, Response> {
    let r: JsonEdit = serde_json::from_slice(body).map_err(|e| fail(400, e.to_string(), None))?;
    let n = count(r.n, r.response_format.as_deref())?;
    let prompts = r.prompt.list().map_err(|e| bad(e, "prompt"))?;
    let lists = r.image.lists(prompts.len())?;
    let mut batch = prompts.into_iter().zip(lists);
    let (prompt, references) = batch.next().expect("a prompt list is not empty");
    let req = ImageRequest {
        prompt,
        n,
        seed: seed(r.seed.as_ref()).map_err(|e| bad(e, "seed"))?,
        format: file_format(r.output_format.as_ref(), r.output_compression.as_ref())
            .map_err(|(e, key)| bad(e, key))?,
        size: sized(
            (r.size.as_deref(), r.aspect_ratio.as_deref()),
            sizes,
            allow_rect,
            true,
        )?,
        references,
        batch: batch.collect(),
        mask: r.mask.as_ref().map(|m| m.bytes("mask")).transpose()?,
        change_reference: (r.change_reference.as_ref())
            .map(|m| m.bytes("change_reference"))
            .transpose()?,
        ..ImageRequest::default()
    };
    Ok((r.knobs.apply(req)?, r.model, r.extra))
}

/// Catalog discovery and model-cache management.
pub fn adapters(paint: &dyn GenerateImage, body: Option<&[u8]>) -> Response {
    let cmd = match body {
        None => Command::List,
        Some(body) => match serde_json::from_slice(body) {
            Ok(cmd) => cmd,
            Err(e) => return fail(400, e.to_string(), None),
        },
    };
    match paint.adapters(cmd) {
        Ok(value) => Response::json(200, &value),
        Err(e) => failure(&e),
    }
}
