//! `/v1/images/generations` over `GenerateImage`, as base64 PNGs.

use crate::http::Response;
use crate::wire::{self, Bag, Bagged, Refusal, bad, refuse};
use crate::{Slot, reply};
use serde::Deserialize;
use serde_json::{Value, json};
use tessera_tasks::api::{ImageRequest, Painted, Prompts, Sizes, error_status, fresh};

/// The `/v1/images/generations` body with optional Ideogram knobs.
#[derive(Deserialize)]
struct Images {
    prompt: Prompts,
    n: Option<usize>,
    size: Option<String>,
    response_format: Option<String>,
    seed: Option<u32>,
    magic_prompt: Option<bool>,
    snapback: Option<bool>,
    steps: Option<usize>,
    mu: Option<f64>,
    std: Option<f64>,
    alpha: Option<f64>,
    guidance: Option<f32>,
    verify_caption: Option<bool>,
    #[serde(flatten)]
    extra: Bag,
}

impl Bagged for Images {
    fn bags(&self) -> (&Bag, Vec<String>) {
        (&self.extra, Vec::new())
    }
}

/// The most pictures one request may ask for.
const MOST: usize = 10;

pub use crate::http::base64;

/// The side a square `size` ("WxH") asks for.
fn side(size: Option<&str>, s: Sizes) -> Result<usize, Refusal> {
    let Some(size) = size else {
        return Ok(s.default);
    };
    let wrong = || {
        bad(
            format!(
                "`size` must be square, a multiple of {} up to {}",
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
    match w == h {
        true => s.square(w).map_err(|_| wrong()),
        false => Err(wrong()),
    }
}

crate::endpoint!("POST", "/v1/images/generations", "tessera:image_requests_total", "Requests to /v1/images/generations." => |ctx| generations(ctx.slot, &ctx.request.body));
crate::endpoint!("POST", "/v1/images/edits", "tessera:image_edit_requests_total", "Requests to /v1/images/edits." => |ctx| edits(ctx.slot, ctx.request));

pub(crate) fn edits(slot: &Slot, request: &crate::http::Request) -> Response {
    let Some(m) = slot.get() else {
        return refuse(503, "the model is loading", None).into();
    };
    let Some(paint) = m.image.as_ref() else {
        return refuse(404, "the model does not paint pictures", None).into();
    };
    let name = &m.info.name;
    let served = tessera_image::http::Served {
        name,
        strict: m.strict,
        created: wire::now(),
    };
    tessera_image::http::edits(paint.as_ref(), request, &served)
}

pub(crate) fn generations(slot: &Slot, body: &[u8]) -> Response {
    reply(slot, |m| {
        let paint = m
            .image
            .as_ref()
            .ok_or_else(|| refuse(404, "the model does not paint pictures", None))?;
        let body = tessera_image::http::drop_ignored(body).map_err(|(e, key)| bad(e, &key))?;
        let r: Images = wire::parse(m, &body)?;
        let n = r.n.unwrap_or(1);
        if n == 0 || n > MOST {
            return Err(bad(format!("`n` must be 1 to {MOST}"), "n"));
        }
        if r.response_format
            .as_deref()
            .is_some_and(|f| f != "b64_json")
        {
            return Err(bad("`b64_json` is the supported format", "response_format"));
        }
        let seed = r.seed.unwrap_or_else(fresh);
        let mut prompts = r.prompt.list().map_err(|e| bad(e, "prompt"))?.into_iter();
        let prompt = prompts.next().expect("a prompt list is not empty");
        let batch: Vec<_> = prompts.map(|p| (p, Vec::new())).collect();
        let painted = if paint.supports_rect() {
            let size = rect_size(r.size.as_deref(), paint.sizes())?;
            let req = ImageRequest {
                prompt,
                batch,
                n,
                seed,
                size: Some(size),
                magic_prompt: r.magic_prompt,
                snapback: r.snapback,
                steps: r.steps,
                mu: r.mu,
                std: r.std,
                alpha: r.alpha,
                guidance: r.guidance,
                verify_caption: r.verify_caption,
                ..ImageRequest::default()
            };
            paint
                .generate_painted(&req)
                .map_err(|e| refuse(error_status(&e), e.to_string(), None))?
        } else if !batch.is_empty() {
            return Err(bad("the model takes one prompt", "prompt"));
        } else {
            let size = side(r.size.as_deref(), paint.sizes())?;
            let images = (paint.generate(&prompt, n, seed, size))
                .map_err(|e| refuse(error_status(&e), e.to_string(), None))?;
            images.into_iter().map(Painted::from).collect()
        };
        let data: Vec<Value> = painted.iter().map(tessera_image::http::picture).collect();
        Ok(json!({"created": wire::now(), "data": data}))
    })
}

fn rect_size(size: Option<&str>, s: Sizes) -> Result<(usize, usize), Refusal> {
    let Some(size) = size.filter(|v| *v != "auto") else {
        return Ok((s.default, s.default));
    };
    let wrong = || {
        bad(
            format!("`size` must be WxH, multiples of {}", s.step),
            "size",
        )
    };
    let (w, h) = size.split_once('x').ok_or_else(wrong)?;
    let (w, h): (usize, usize) = (
        w.parse().map_err(|_| wrong())?,
        h.parse().map_err(|_| wrong())?,
    );
    if w == 0 || h == 0 || !w.is_multiple_of(s.step) || !h.is_multiple_of(s.step) {
        return Err(wrong());
    }
    Ok((w, h))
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

/// Decodes OpenAI chat `content` parts into text or multimodal parts.
pub(crate) fn decode_chat_parts(parts: Vec<ChatPart>) -> Result<DecodedParts, crate::Refusal> {
    let has_img = parts.iter().any(|p| matches!(p, ChatPart::ImageUrl { .. }));
    if !has_img {
        let text: String = parts
            .into_iter()
            .map(|p| match p {
                ChatPart::Text { text, .. } => text,
                ChatPart::ImageUrl { .. } => String::new(),
            })
            .collect();
        return Ok((Some(text), None, Vec::new()));
    }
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
