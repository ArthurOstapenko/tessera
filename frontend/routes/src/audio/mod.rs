//! Audio transcription, speaker diarization, and text-to-speech endpoints.

use crate::http::{Request, Response};
use crate::wire::refuse;
use crate::{Slot, with_model};
use tessera_engine::Cancel;
use tessera_tasks::audio::{AudioBody, TranscribeError, handle_diarize, handle_transcribe};

/// Default request body limit for audio upload routes (256 MiB).
const AUDIO_MAX_BODY: usize = 256 << 20;

/// Per-route request body limits for audio uploads.
pub fn body_limits() -> Vec<(&'static str, usize)> {
    vec![
        ("/v1/audio/transcriptions", AUDIO_MAX_BODY),
        ("/v1/diarize", AUDIO_MAX_BODY),
    ]
}

crate::endpoint!("POST", "/v1/audio/transcriptions", workload = "transcribe", "tessera:audio_requests_total", "Requests to /v1/audio/transcriptions." => |ctx| audio(ctx.slot, ctx.request, handle_transcribe, true));
crate::endpoint!("POST", "/v1/diarize", workload = "diarize", "tessera:diarize_requests_total", "Requests to /v1/diarize." => |ctx| audio(ctx.slot, ctx.request, handle_diarize, false));
crate::endpoint!("POST", "/v1/audio/speech", workload = "speech", "tessera:speech_requests_total", "Requests to /v1/audio/speech." => |ctx| speech(ctx.slot, ctx.request));
crate::endpoint!("GET", "/v1/audio/voices", workload = "speech" => |ctx| speech(ctx.slot, ctx.request));
crate::endpoint!("POST", "/v1/audio/voices", workload = "speech" => |ctx| speech(ctx.slot, ctx.request));
crate::endpoint!(prefix "/v1/audio/voices/", workload = "speech" => |ctx| Some(speech(ctx.slot, ctx.request)));
crate::endpoint!("GET", "/v1/realtime", workload = "live", "tessera:realtime_requests_total", "Requests to /v1/realtime." => |ctx| realtime(ctx.slot, ctx.request));
crate::endpoint!("POST", "/v1/live/sessions", workload = "live", "tessera:live_requests_total", "Requests to /v1/live/sessions." => |ctx| live(ctx.slot, ctx.request));
crate::endpoint!(prefix "/v1/live/sessions/", workload = "live" => |ctx| Some(tessera_realtime::close_live(ctx.request)));

type Run =
    fn(&crate::Model, Option<&str>, &[u8], Option<Cancel>) -> Result<AudioBody, TranscribeError>;

/// Extracts trimmed `model` fields from a multipart request body.
pub(crate) fn multipart_models(req: &Request) -> Vec<String> {
    let Some(ct) = req.header("content-type") else {
        return Vec::new();
    };
    let Ok(parts) = crate::http::form::multipart_parts(ct, &req.body) else {
        return Vec::new();
    };
    parts
        .into_iter()
        .filter(|p| p.name == "model")
        .map(|p| String::from_utf8_lossy(p.data).trim().to_string())
        .collect()
}

fn check_stt_name(model: &crate::Model, asked: &str) -> Result<(), crate::Refusal> {
    if !model.accepts_stt(asked) {
        return Err(refuse(
            404,
            format!("The model `{asked}` does not exist."),
            Some("model"),
        ));
    }
    Ok(())
}

fn check_stt(model: &crate::Model, req: &Request) -> Result<(), crate::Refusal> {
    if !model.is_live() {
        return Ok(());
    }
    let query = req
        .unique_query_param("model")
        .map_err(|e| crate::bad(e, "model"))?
        .filter(|s| !s.is_empty());
    if let Some(ref asked) = query {
        check_stt_name(model, asked)?;
    }
    let form = multipart_models(req);
    let field = if let Some(first) = form.first() {
        if form[1..].iter().any(|v| v != first) {
            return Err(crate::bad("conflicting `model` form fields", "model"));
        }
        (!first.is_empty()).then_some(first.as_str())
    } else {
        None
    };
    if let Some(asked) = field {
        check_stt_name(model, asked)?;
        if query.as_deref().is_some_and(|q| q != asked) {
            return Err(crate::bad("conflicting `model` parameters", "model"));
        }
    }
    Ok(())
}

fn audio(slot: &Slot, req: &Request, f: Run, stt: bool) -> Response {
    with_model(slot, |m| {
        if stt {
            check_stt(m, req)?;
        }
        let (ct, cancel) = (req.header("content-type"), req.peer.cancel());
        let ran = req.peer.watch(|| f(m, ct, &req.body, Some(cancel)));
        let ran = ran.map_err(|e| refuse(500, format!("spawn disconnect watch: {e}"), None))?;
        let out = ran.map_err(|e| refuse(e.status, e.message, e.field))?;
        Ok(crate::full(out.content_type, out.bytes))
    })
    .unwrap_or_else(Into::into)
}

fn speech(slot: &Slot, req: &Request) -> Response {
    with_model(slot, |m| Ok(tessera_speech::route(m, req))).unwrap_or_else(Into::into)
}

fn live(slot: &Slot, req: &Request) -> Response {
    with_model(slot, |m| Ok(tessera_realtime::create_live(m, req))).unwrap_or_else(Into::into)
}

fn realtime(slot: &Slot, req: &Request) -> Response {
    with_model(slot, |m| Ok(tessera_realtime::route(m, req))).unwrap_or_else(Into::into)
}
