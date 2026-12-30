//! `/v1/images/generations` over `GenerateImage`, as base64 PNGs.

use crate::http::Response;
use crate::wire::{self, EditImageItem, EditImages, ImageEdits, Images, Refusal, bad, refuse};
use crate::{Slot, reply};
use serde_json::json;
use tessera_tasks::api::{EditRef, EditRequest, Image, Sizes, fresh};

/// The most pictures one request may ask for.
const MOST: usize = 10;

pub use crate::http::base64;

/// `[width, height]` a `size` ("WxH") asks for.
fn dimensions(size: Option<&str>, s: Sizes) -> Result<[usize; 2], Refusal> {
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
crate::endpoint!("POST", "/v1/images/edits", workload = "image", "tessera:image_edits_total", "Requests to /v1/images/edits." => |ctx| edits(ctx.slot, &ctx.request.body));
crate::endpoint!("POST", "/v1/videos", workload = "video", "tessera:video_requests_total", "Requests to /v1/videos." => |ctx| video(ctx.slot, ctx.request));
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

fn check_common(
    n: Option<usize>,
    response_format: Option<&str>,
    size: Option<&str>,
    sizes: Sizes,
) -> Result<(usize, [usize; 2]), Refusal> {
    let n = n.unwrap_or(1);
    if n == 0 || n > MOST {
        return Err(bad(format!("`n` must be 1 to {MOST}"), "n"));
    }
    if response_format.is_some_and(|f| f != "b64_json") {
        return Err(bad("`b64_json` is the supported format", "response_format"));
    }
    Ok((n, dimensions(size, sizes)?))
}

fn encode_reply(images: &[Image]) -> Result<serde_json::Value, Refusal> {
    let mut data = Vec::with_capacity(images.len());
    for image in images {
        let png = image.png().map_err(|e| refuse(500, e.to_string(), None))?;
        data.push(json!({"b64_json": base64(&png)}));
    }
    Ok(json!({"created": wire::now(), "data": data}))
}

fn map_paint_err(e: tessera_tasks::Error) -> Refusal {
    match e.downcast_ref::<tessera_tasks::api::Refused>() {
        Some(why) => bad(why.0.clone(), why.1),
        None => refuse(500, e.to_string(), None),
    }
}

pub(crate) fn generations(slot: &Slot, body: &[u8]) -> Response {
    reply(slot, |m| {
        let paint = m
            .image
            .as_ref()
            .ok_or_else(|| refuse(404, "the model does not paint pictures", None))?;
        let r: Images = wire::parse(m, body)?;
        let (n, size) = check_common(
            r.n,
            r.response_format.as_deref(),
            r.size.as_deref(),
            paint.sizes(),
        )?;
        let seed = r.seed.unwrap_or_else(fresh);
        let images = paint
            .generate(&r.prompt, n, seed, size)
            .map_err(map_paint_err)?;
        encode_reply(&images)
    })
}

fn decode_edit_ref(item: EditImageItem) -> Result<EditRef, Refusal> {
    let (uri, strength, origin, crop, stride) = match item {
        EditImageItem::Uri(uri) => (uri, 1.0, [0, 0], None, [1, 1]),
        EditImageItem::Spec {
            image,
            strength,
            origin,
            crop,
            stride,
        } => (
            image,
            strength.unwrap_or(1.0),
            origin.unwrap_or([0, 0]),
            crop,
            stride.unwrap_or([1, 1]),
        ),
    };
    if !(0.0..=1.0).contains(&strength) {
        return Err(bad("`strength` must be in [0, 1]", "image"));
    }
    let bytes = tessera_tasks::vision::decode_uri(&uri).map_err(|e| bad(e.to_string(), "image"))?;
    let image = Image::from_bytes(&bytes).map_err(|e| bad(e.to_string(), "image"))?;
    Ok(EditRef {
        image,
        strength,
        origin,
        crop,
        stride,
    })
}

pub(crate) fn edits(slot: &Slot, body: &[u8]) -> Response {
    reply(slot, |m| {
        let paint = m
            .image
            .as_ref()
            .ok_or_else(|| refuse(404, "the model does not paint pictures", None))?;
        let r: ImageEdits = wire::parse(m, body)?;
        let (n, size) = check_common(
            r.n,
            r.response_format.as_deref(),
            r.size.as_deref(),
            paint.sizes(),
        )?;
        let noise_strength = r.noise_strength.unwrap_or(1.0);
        if !(0.0..=1.0).contains(&noise_strength) {
            return Err(bad("`noise_strength` must be in [0, 1]", "noise_strength"));
        }
        if let Some(t) = r.schedule_truncation
            && !(0.0..=1.0).contains(&t)
        {
            return Err(bad(
                "`schedule_truncation` must be in [0, 1]",
                "schedule_truncation",
            ));
        }
        let items = match r.image {
            EditImages::One(one) => vec![one],
            EditImages::Many(many) => many,
        };
        if items.is_empty() {
            return Err(bad("`image` must not be empty", "image"));
        }
        let mut refs = Vec::with_capacity(items.len());
        for item in items {
            refs.push(decode_edit_ref(item)?);
        }
        let req = EditRequest {
            prompt: r.prompt,
            refs,
            n,
            seed: r.seed.unwrap_or_else(fresh),
            size,
            noise_strength,
            schedule_truncation: r.schedule_truncation,
        };
        let images = paint.edit(req).map_err(map_paint_err)?;
        encode_reply(&images)
    })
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

/// Encodes `images` into `prompt` within the `context` left by text.
pub(crate) fn prepare_visual(
    generator: &dyn tessera_tasks::api::Generator,
    prompt: Vec<u32>,
    images: &[Vec<u8>],
    context: usize,
) -> Result<(Vec<u32>, Option<tessera_engine::VisualPrompt>), tessera_tasks::Error> {
    if images.is_empty() {
        return Ok((prompt, None));
    }
    // Each image has one placeholder token in `prompt`.
    let text = prompt.len().saturating_sub(images.len());
    let room = context.saturating_sub(text);
    let (expanded, vis) = generator.prepare_visual(prompt, images, room)?;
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
