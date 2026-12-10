//! HTTP helpers for `/v1/images/generations` (rectangular) and `/v1/images/edits`.

use serde_json::{Value, json};
use tessera_http::{Request, Response, base64};
use tessera_tasks::api::{GenerateImage, ImageRequest, Sizes, fresh};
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
    let Some(size) = size else {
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

/// Handles `POST /v1/images/edits` (multipart/form-data or JSON body).
pub fn edits(paint: &dyn GenerateImage, req: &Request, created: u64) -> Response {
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
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let images = match paint.generate_request(&img_req) {
        Ok(imgs) => imgs,
        Err(e) => return fail(500, e.to_string(), None),
    };
    let data: Vec<Value> = images
        .iter()
        .map(|i| json!({"b64_json": base64(&png::encode(i))}))
        .collect();
    Response::json(200, &json!({"created": created, "data": data}))
}

fn parse_multipart_edit(
    content_type: &str,
    body: &[u8],
    sizes: Sizes,
    allow_rect: bool,
) -> Result<ImageRequest, Response> {
    let parts = multipart_parts(content_type, body).map_err(|e| bad(e, "image"))?;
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
            "mu" => mu = Some(text()?.parse().map_err(|_| bad("invalid `mu`", "mu"))?),
            "std" => std = Some(text()?.parse().map_err(|_| bad("invalid `std`", "std"))?),
            "alpha" => {
                alpha = Some(
                    text()?
                        .parse()
                        .map_err(|_| bad("invalid `alpha`", "alpha"))?,
                )
            }
            "guidance" => {
                guidance = Some(
                    text()?
                        .parse()
                        .map_err(|_| bad("invalid `guidance`", "guidance"))?,
                );
            }
            "model" | "user" => {}
            _ => {}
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
    Ok(ImageRequest {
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
    })
}

fn parse_json_edit(body: &[u8], sizes: Sizes, allow_rect: bool) -> Result<ImageRequest, Response> {
    let val: Value = serde_json::from_slice(body).map_err(|e| fail(400, e.to_string(), None))?;
    let obj = val
        .as_object()
        .ok_or_else(|| fail(400, "expected a JSON object", None))?;
    let prompt = obj
        .get("prompt")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("missing `prompt`", "prompt"))?
        .to_string();
    let n = obj.get("n").and_then(Value::as_u64).unwrap_or(1) as usize;
    if n == 0 || n > MOST_IMAGES {
        return Err(bad(format!("`n` must be 1 to {MOST_IMAGES}"), "n"));
    }
    if obj
        .get("response_format")
        .and_then(Value::as_str)
        .is_some_and(|f| f != "b64_json")
    {
        return Err(bad("`b64_json` is the supported format", "response_format"));
    }
    let mut references = Vec::new();
    if let Some(arr) = obj
        .get("images")
        .or_else(|| obj.get("image"))
        .and_then(Value::as_array)
    {
        for item in arr {
            let s = item
                .as_str()
                .ok_or_else(|| bad("image entries must be base64/data URI strings", "image"))?;
            references.push(decode_uri(s).map_err(|e| bad(e.to_string(), "image"))?);
        }
    } else if let Some(s) = obj.get("image").and_then(Value::as_str) {
        references.push(decode_uri(s).map_err(|e| bad(e.to_string(), "image"))?);
    }
    if references.is_empty() {
        return Err(bad("at least one `image` is required", "image"));
    }
    let mask = obj
        .get("mask")
        .and_then(Value::as_str)
        .map(|s| decode_uri(s).map_err(|e| bad(e.to_string(), "mask")))
        .transpose()?;
    let change_reference = obj
        .get("change_reference")
        .and_then(Value::as_str)
        .map(|s| decode_uri(s).map_err(|e| bad(e.to_string(), "change_reference")))
        .transpose()?;
    let size = parse_size(
        obj.get("size").and_then(Value::as_str),
        sizes,
        allow_rect,
        true,
    )?;
    Ok(ImageRequest {
        prompt,
        n,
        seed: obj
            .get("seed")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or_else(fresh),
        size,
        references,
        mask,
        change_reference,
        magic_prompt: obj.get("magic_prompt").and_then(Value::as_bool),
        snapback: obj.get("snapback").and_then(Value::as_bool),
        steps: obj.get("steps").and_then(Value::as_u64).map(|v| v as usize),
        mu: obj.get("mu").and_then(Value::as_f64),
        std: obj.get("std").and_then(Value::as_f64),
        alpha: obj.get("alpha").and_then(Value::as_f64),
        guidance: obj
            .get("guidance")
            .and_then(Value::as_f64)
            .map(|v| v as f32),
        verify_caption: obj.get("verify_caption").and_then(Value::as_bool),
    })
}
