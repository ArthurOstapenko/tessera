//! OpenAI-compatible `/v1/audio/transcriptions` endpoint.

use crate::http::{Body, Request, Response};
use crate::wire::{bad, refuse};
use crate::{Slot, with_model};
use serde_json::json;
use tessera_tasks::audio::{parse_multipart, transcribe_audio};

crate::endpoint!("POST", "/v1/audio/transcriptions", "tessera:audio_requests_total", "Requests to /v1/audio/transcriptions." => |ctx| transcriptions(ctx.slot, ctx.request));

/// Handles `POST /v1/audio/transcriptions`.
pub(crate) fn transcriptions(slot: &Slot, req: &Request) -> Response {
    with_model(slot, |model| {
        let ct = req.header("content-type").ok_or_else(|| bad("missing Content-Type", "file"))?;
        let form = parse_multipart(ct, &req.body).map_err(|e| bad(e, "file"))?;
        let out = transcribe_audio(model, &form).map_err(|e| refuse(e.status, e.message, e.field))?;
        let lang = out.language.unwrap_or_default();
        match form.response_format.as_str() {
            "text" => {
                let bytes = out.text.into_bytes();
                let body = Body::Full { content_type: "text/plain; charset=utf-8", bytes };
                Ok(Response { status: 200, body })
            }
            "verbose_json" => {
                let v = json!({"task": "transcribe", "language": lang, "duration": out.duration, "text": out.text});
                Ok(Response::json(200, &v))
            }
            "json" => Ok(Response::json(200, &json!({ "text": out.text }))),
            other => Err(bad(format!("unsupported response_format: {other}"), "response_format")),
        }
    })
    .unwrap_or_else(Into::into)
}
