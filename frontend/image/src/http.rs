//! HTTP helpers for `/v1/images/generations` (rectangular) and `/v1/images/edits`.

use serde::Deserialize;
use serde_json::{Map, Value, json};
use tessera_http::{Request, Response, base64};
use tessera_tasks::api::{
    GenerateImage, ImageRequest, Painted, Prompts, Sizes, error_status, fresh,
};
use tessera_tasks::audio::multipart_parts;
use tessera_tasks::png;
use tessera_tasks::vision::decode_uri;

const MOST_IMAGES: usize = 10;

fn fail(status: u16, message: impl Into<String>, param: Option<&str>) -> Response {
    let kind = match status {
        404 => "NotFoundError",
        500 => "InternalServerError",
        _ => "BadRequestError",
    };
    Response::json(
        status,
        &json!({"error": {
            "message": message.into(),
            "type": kind,
            "param": param,
            "code": status,
        }}),
    )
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

fn parse_bool_field(s: &str, name: &str) -> Result<bool, Response> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(bad(format!("invalid boolean for `{name}`"), name)),
    }
}

/// An ignored OpenAI field: `Ok(false)` if unknown, `Err` if unhonoured.
fn openai_field(key: &str, value: &Value) -> Result<bool, String> {
    let is = |neutral: &[Value]| value.is_null() || neutral.contains(value);
    let (honoured, needs) = match key {
        "user" | "safety_identifier" | "moderation" | "quality" | "style" => (true, ""),
        "input_fidelity" | "output_compression" => (true, ""),
        "stream" => (is(&[json!(false)]), "false: answers are one JSON body"),
        "partial_images" => (is(&[json!(0)]), "0: answers are one JSON body"),
        "background" => (is(&[json!("auto"), json!("opaque")]), "auto or opaque"),
        "output_format" => (is(&[json!("png")]), "png"),
        _ => return Ok(false),
    };
    match honoured {
        true => Ok(true),
        false => Err(format!("`{key}` must be {needs}, not {value}")),
    }
}

/// Removes the fields `openai_field` ignores, refusing the others.
fn take_ignored(body: &mut Map<String, Value>) -> Result<(), (String, String)> {
    let mut ignored = Vec::new();
    for (key, value) in body.iter() {
        match openai_field(key, value) {
            Ok(true) => ignored.push(key.clone()),
            Ok(false) => {}
            Err(message) => return Err((message, key.clone())),
        }
    }
    for key in ignored {
        body.remove(&key);
    }
    Ok(())
}

/// A JSON object body without the fields `openai_field` ignores.
pub fn drop_ignored(body: &[u8]) -> Result<Vec<u8>, (String, String)> {
    let Ok(Value::Object(mut map)) = serde_json::from_slice(body) else {
        return Ok(body.to_vec());
    };
    take_ignored(&mut map)?;
    Ok(Value::Object(map).to_string().into_bytes())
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
    mut extra: Map<String, Value>,
    served: &Served,
) -> Result<(), Response> {
    if let Some(model) = model.filter(|m| *m != served.name) {
        let message = format!("The model `{model}` does not exist.");
        return Err(fail(404, message, Some("model")));
    }
    take_ignored(&mut extra).map_err(|(message, key)| bad(message, &key))?;
    let unknown: Vec<&str> = extra.keys().map(String::as_str).collect();
    match (unknown.first(), served.strict) {
        (None, _) => Ok(()),
        (Some(first), true) => Err(bad(format!("`{first}` is not supported"), first)),
        (Some(_), false) => {
            eprintln!("tessera-serve: ignored fields: {}", unknown.join(", "));
            Ok(())
        }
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
    let img_req = match parsed {
        Ok((r, model, extra)) => match check_fields(model.as_deref(), extra, served) {
            Ok(()) => r,
            Err(resp) => return resp,
        },
        Err(resp) => return resp,
    };
    let painted = match paint.generate_painted(&img_req) {
        Ok(painted) => painted,
        Err(e) => return fail(error_status(&e), e.to_string(), None),
    };
    let data: Vec<Value> = painted.iter().map(picture).collect();
    Response::json(200, &json!({"created": served.created, "data": data}))
}

/// One images response entry, with any Magic Prompt rewrite.
pub fn picture(painted: &Painted) -> Value {
    let mut item = json!({"b64_json": base64(&png::encode(&painted.image))});
    if let Some(caption) = &painted.caption {
        item["revised_prompt"] = json!(caption);
    }
    if let Some(brief) = &painted.brief {
        item["brief"] = json!(brief);
    }
    item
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
    let mut seed: Option<u32> = None;
    let mut size_str: Option<String> = None;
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
    let mut verify_caption = None;

    for part in parts {
        let text = || {
            std::str::from_utf8(part.data)
                .map(str::trim)
                .map_err(|_| bad(format!("non-UTF-8 field `{}`", part.name), part.name))
        };
        match part.name {
            "image" | "image[]" | "images" => {
                if !part.data.is_empty() {
                    references.push(part.data.to_vec());
                }
            }
            "mask" => {
                if !part.data.is_empty() {
                    mask = Some(part.data.to_vec());
                }
            }
            "change_reference" => {
                if !part.data.is_empty() {
                    change_reference = Some(part.data.to_vec());
                }
            }
            "prompt" => prompt = Some(text()?.to_string()),
            "size" => size_str = Some(text()?.to_string()),
            "n" => {
                n = text()?.parse().map_err(|_| bad("invalid `n`", "n"))?;
            }
            "seed" => {
                seed = Some(text()?.parse().map_err(|_| bad("invalid `seed`", "seed"))?);
            }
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
            "guidance" => guidance = Some(finite(text()?, "guidance")? as f32),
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
    if n == 0 || n > MOST_IMAGES {
        return Err(bad(format!("`n` must be 1 to {MOST_IMAGES}"), "n"));
    }
    let size = parse_size(size_str.as_deref(), sizes, allow_rect, true)?;
    let req = ImageRequest {
        prompt,
        n,
        seed: seed.unwrap_or_else(fresh),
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
        verify_caption,
        batch: Vec::new(),
    };
    Ok((req, model, extra))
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
    seed: Option<u32>,
    response_format: Option<String>,
    magic_prompt: Option<bool>,
    snapback: Option<bool>,
    steps: Option<usize>,
    mu: Option<f64>,
    std: Option<f64>,
    alpha: Option<f64>,
    guidance: Option<f32>,
    verify_caption: Option<bool>,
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
    let n = r.n.unwrap_or(1);
    if n == 0 || n > MOST_IMAGES {
        return Err(bad(format!("`n` must be 1 to {MOST_IMAGES}"), "n"));
    }
    if r.response_format
        .as_deref()
        .is_some_and(|f| f != "b64_json")
    {
        return Err(bad("`b64_json` is the supported format", "response_format"));
    }
    let prompts = r.prompt.list().map_err(|e| bad(e, "prompt"))?;
    let lists = r.image.lists(prompts.len())?;
    let mut batch = prompts.into_iter().zip(lists);
    let (prompt, references) = batch.next().expect("a prompt list is not empty");
    let floats = [("mu", r.mu), ("std", r.std), ("alpha", r.alpha)];
    if let Some((name, _)) = floats
        .iter()
        .find(|(_, v)| v.is_some_and(|v| !v.is_finite()))
    {
        return Err(bad(format!("`{name}` must be a finite number"), name));
    }
    let req = ImageRequest {
        prompt,
        n,
        seed: r.seed.unwrap_or_else(fresh),
        size: parse_size(r.size.as_deref(), sizes, allow_rect, true)?,
        references,
        batch: batch.collect(),
        mask: r.mask.as_ref().map(|m| m.bytes("mask")).transpose()?,
        change_reference: (r.change_reference.as_ref())
            .map(|m| m.bytes("change_reference"))
            .transpose()?,
        magic_prompt: r.magic_prompt,
        snapback: r.snapback,
        steps: r.steps,
        mu: r.mu,
        std: r.std,
        alpha: r.alpha,
        guidance: r.guidance,
        verify_caption: r.verify_caption,
    };
    Ok((req, r.model, r.extra))
}
