//! `/v1/images/generations` over `GenerateImage`, as base64 PNGs.

use crate::Slot;
use crate::http::{Response, openai_error};
use crate::wire::{self, Bag, Bagged, Refusal, bad};
use serde::Deserialize;
use serde_json::Value;
use tessera_image::fields::{Prompts, aspect_terms, aspect_within, drop_ignored, pictures, seed};
use tessera_image::http::MOST_IMAGES;
use tessera_tasks::api::{GenerateImage, Sizes};

/// A simple painter's pictures, or its failure.
type Painting = Result<Value, tessera_tasks::Error>;

/// The `/v1/images/generations` body for simple painters.
#[derive(Deserialize)]
struct Images {
    prompt: Prompts,
    n: Option<usize>,
    size: Option<String>,
    aspect_ratio: Option<String>,
    response_format: Option<String>,
    seed: Option<Value>,
    #[serde(flatten)]
    extra: Bag,
}

impl Bagged for Images {
    fn bags(&self) -> (&Bag, Vec<String>) {
        (&self.extra, Vec::new())
    }
}

pub use crate::http::base64;

/// `[width, height]` that `size` ("WxH") or `aspect_ratio` asks for.
fn dimensions(size: Option<&str>, ratio: Option<&str>, s: Sizes) -> Result<[usize; 2], Refusal> {
    if let Some(ratio) = ratio {
        let terms = aspect_terms(size, ratio, s).map_err(|e| bad(e, "aspect_ratio"))?;
        let (w, h) = aspect_within(terms, s.default * s.default, s.step);
        return s.check(w, h).map_err(|why| bad(why, "aspect_ratio"));
    }
    let Some(size) = size else {
        return Ok([s.default, s.default]);
    };
    let parse = || bad("`size` must be `WxH` positive integers", "size");
    let (w, h) = size.split_once('x').ok_or_else(parse)?;
    let (w, h): (usize, usize) = (
        w.parse().map_err(|_| parse())?,
        h.parse().map_err(|_| parse())?,
    );
    s.check(w, h).map_err(|why| bad(why, "size"))
}

crate::endpoint!("POST", "/v1/images/generations", workload = "image", "tessera:image_requests_total", "Requests to /v1/images/generations." => |ctx| generations(ctx.slot, &ctx.request.body));
crate::endpoint!("POST", "/v1/videos", workload = "video", "tessera:video_requests_total", "Requests to /v1/videos." => |ctx| video(ctx.slot, ctx.request));

crate::endpoint!("POST", "/v1/images/edits", workload = "image", "tessera:image_edit_requests_total", "Requests to /v1/images/edits." => |ctx| painter(ctx.slot).map_or_else(|r| r, |(m, p)| tessera_image::http::edits(p, ctx.request, &served(m))));

crate::endpoint!("GET", "/v1/images/loras", workload = "image", "tessera:image_lora_list_total", "List image adapters." => |ctx| adapters(ctx.slot, None));
crate::endpoint!("POST", "/v1/images/loras", workload = "image", "tessera:image_lora_total", "Manage image adapters." => |ctx| adapters(ctx.slot, Some(&ctx.request.body)));

/// The loaded model and its painter, else the refusal.
fn painter(slot: &Slot) -> Result<(&crate::Model, &dyn GenerateImage), Response> {
    let m = (slot.get()).ok_or_else(|| openai_error(503, "the model is loading", None, None))?;
    let none = || openai_error(404, "the model does not paint pictures", None, None);
    Ok((m, m.image.as_deref().ok_or_else(none)?))
}

fn adapters(slot: &Slot, body: Option<&[u8]>) -> Response {
    painter(slot).map_or_else(|r| r, |(_, p)| tessera_image::http::adapters(p, body))
}

/// The model name and field policy image routes answer with.
fn served(m: &crate::Model) -> tessera_image::http::Served<'_> {
    let (name, strict, created) = (&m.info.name, m.strict, wire::now());
    tessera_image::http::Served {
        name,
        strict,
        created,
    }
}

crate::endpoint!("POST", "/v1/detect", workload = "detect", "tessera:detect_requests_total", "Requests to /v1/detect." => |ctx| detect(ctx.slot, ctx.request));

fn video(slot: &Slot, req: &crate::http::Request) -> Response {
    crate::with_model(slot, |m| Ok(tessera_video::route(m, req))).unwrap_or_else(Into::into)
}

fn detect(slot: &Slot, req: &crate::http::Request) -> Response {
    crate::with_model(slot, |m| {
        let ct = req.header("content-type");
        let out = crate::detect::handle_detect(m, ct, &req.query, &req.body)?;
        Ok(crate::full("application/json", out))
    })
    .unwrap_or_else(Into::into)
}

pub(crate) fn generations(slot: &Slot, body: &[u8]) -> Response {
    match painter(slot) {
        Ok((m, p)) if p.takes_requests() => tessera_image::http::generations(p, body, &served(m)),
        Ok((m, p)) => match simple(m, p, body) {
            Ok(Ok(v)) => Response::json(200, &v),
            Ok(Err(e)) => tessera_image::http::failure(&e),
            Err(r) => openai_error(r.status, r.message, r.param.as_deref(), None),
        },
        Err(refused) => refused,
    }
}

/// Pictures from a painter of prompt, count, seed and size.
fn simple(m: &crate::Model, paint: &dyn GenerateImage, body: &[u8]) -> Result<Painting, Refusal> {
    let body = drop_ignored(body, m.strict);
    let (body, format) = body.map_err(|(e, key)| bad(e, &key))?;
    let r: Images = wire::parse(m, &body)?;
    if r.extra.contains_key("loras") || r.extra.contains_key("lora_mode") {
        return Err(bad("this model does not support adapters", "loras"));
    }
    let n = r.n.unwrap_or(1);
    if n == 0 || n > MOST_IMAGES {
        return Err(bad(format!("`n` must be 1 to {MOST_IMAGES}"), "n"));
    }
    if r.response_format.is_some_and(|f| f != "b64_json") {
        return Err(bad("`b64_json` is the supported format", "response_format"));
    }
    let seed = seed(r.seed.as_ref()).map_err(|e| bad(e, "seed"))?;
    let prompt = match r.prompt.list().map_err(|e| bad(e, "prompt"))?.as_slice() {
        [one] => one.clone(),
        _ => return Err(bad("the model takes one prompt", "prompt")),
    };
    let ratio = r.aspect_ratio.as_deref();
    let size = dimensions(r.size.as_deref(), ratio, paint.sizes())?;
    let images = paint.generate(&prompt, n, seed, size);
    Ok(images.and_then(|all| pictures(wire::now(), all, format)))
}

/// One OpenAI `image_url` object inside a chat content array.
#[derive(serde::Deserialize)]
pub(crate) struct ChatImageUrl {
    pub(crate) url: String,
    #[serde(flatten)]
    pub(crate) extra: std::collections::BTreeMap<String, serde_json::Value>,
}

/// One typed part inside an OpenAI chat message `content` array.
#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum ChatPart {
    Text {
        text: String,
        #[serde(flatten)]
        extra: std::collections::BTreeMap<String, serde_json::Value>,
    },
    ImageUrl {
        image_url: ChatImageUrl,
        #[serde(flatten)]
        extra: std::collections::BTreeMap<String, serde_json::Value>,
    },
}

pub(crate) type DecodedParts = (
    Option<String>,
    Option<Vec<tessera_chat::MessagePart>>,
    Vec<Vec<u8>>,
);

/// Decodes OpenAI chat `content` parts into template message parts.
pub(crate) fn decode_chat_parts(parts: Vec<ChatPart>) -> Result<DecodedParts, crate::Refusal> {
    let mut out_parts = Vec::with_capacity(parts.len());
    let mut images = Vec::new();
    for part in parts {
        match part {
            ChatPart::Text { text, .. } => {
                out_parts.push(tessera_chat::MessagePart::Text { text });
            }
            ChatPart::ImageUrl { image_url, .. } => {
                let bytes = tessera_tasks::vision::decode_uri(&image_url.url)
                    .map_err(|e| crate::bad(e.to_string(), "messages"))?;
                images.push(bytes);
                out_parts.push(tessera_chat::MessagePart::ImageUrl {});
            }
        }
    }
    Ok((None, Some(out_parts), images))
}

/// Encodes `images` into `prompt` when present.
pub(crate) fn prepare_visual(
    generator: &dyn tessera_tasks::api::Generator,
    prompt: Vec<u32>,
    images: &[Vec<u8>],
) -> Result<(Vec<u32>, Option<tessera_engine::VisualPrompt>), tessera_tasks::Error> {
    if images.is_empty() {
        return Ok((prompt, None));
    }
    let (expanded, vis) = generator.prepare_visual(prompt, images)?;
    Ok((expanded, Some(vis)))
}

impl ChatPart {
    pub(crate) fn extra_paths(&self, base: &str, out: &mut Vec<String>) {
        let push = |prefix: &str,
                    bag: &std::collections::BTreeMap<String, serde_json::Value>,
                    out: &mut Vec<String>| {
            for k in bag.keys() {
                out.push(format!("{prefix}.{k}"));
            }
        };
        match self {
            Self::Text { extra, .. } => push(base, extra, out),
            Self::ImageUrl { image_url, extra } => {
                push(base, extra, out);
                push(&format!("{base}.image_url"), &image_url.extra, out);
            }
        }
    }
}

/// Whether every slot holds its model. A stopped painter refuses.
fn loaded<'a>(slots: impl Iterator<Item = &'a Slot>) -> Result<bool, Response> {
    let mut ready = true;
    for slot in slots {
        let Some(model) = slot.get() else {
            ready = false;
            continue;
        };
        if model.image.as_ref().is_some_and(|p| !p.available()) {
            let message = format!("image worker for {} stopped", model.info.name);
            return Err(crate::refuse(503, message, None).into());
        }
    }
    Ok(ready)
}

/// The health of `slots`, a stopped painter included.
pub(crate) fn checked<'a>(
    slots: impl Iterator<Item = &'a Slot>,
    fault: Option<&str>,
    open: Option<&tessera_engine::progress::Open>,
) -> Response {
    match loaded(slots) {
        Err(stopped) if fault.is_none() => stopped,
        ready => crate::health(ready.unwrap_or(false), fault, open),
    }
}
