//! OpenAI Realtime WebSocket sessions for streaming transcription and speech.

mod audio;
mod delegate;
#[cfg(test)]
mod delegate_test;
mod dialog;
mod items;
mod live;
#[cfg(test)]
mod live_test;
mod metrics;
mod nemotron;
mod output;
mod peer;
mod playout;
mod prefill;
#[cfg(test)]
mod prefill_test;
mod protocol;
#[cfg(test)]
mod realtime_test;
mod responses;
mod session;
mod vad;
#[cfg(test)]
mod vad_test;
mod voice;
#[cfg(test)]
mod voice_test;
mod wire;

pub use live::{close as close_live, create as create_live};
pub use nemotron::{Extras, Opened, OpenedDiarize, open, open_diarize};

use dialog::Dialog;
use protocol::SessionIntent;
use serde_json::json;
use session::RealtimeSession;
use std::io;
use std::sync::Arc;
use tessera_http::{Body, Request, Response};
use tessera_tasks::api::{Model, Refused, StreamAsr, StreamAsrConfig};
use tessera_ws::WebSocket;

/// Largest client message, on a WebSocket or data channel.
const MAX_CLIENT_MSG: u32 = 32 << 20;

fn error_response(status: u16, kind: &str, message: &str, param: Option<&str>) -> Response {
    Response::json(
        status,
        &json!({
            "error": {
                "message": message,
                "type": kind,
                "param": param,
                "code": status,
            }
        }),
    )
}

/// Starts a prepared conversation with its client.
type Start = Box<dyn FnOnce(wire::Tx) -> io::Result<Dialog> + Send>;

/// Opens a session, and the start of its conversation.
fn open_session(
    model: &Model,
    asr: &Arc<dyn StreamAsr>,
    name: String,
    intent: SessionIntent,
    config: StreamAsrConfig,
    speaker_diarization: bool,
    pin_live: bool,
) -> Result<(RealtimeSession, Option<Start>), Response> {
    let opened = RealtimeSession::open(asr.clone(), name, intent, config, speaker_diarization);
    let session = opened.map_err(|e| match e.downcast_ref::<Refused>() {
        Some(r) => error_response(400, "InvalidRequestError", &r.0, Some(r.1)),
        None => error_response(500, "ServerError", &e.to_string(), None),
    })?;
    if intent != SessionIntent::Conversation || model.generator.is_none() {
        return Ok((session, None));
    }
    let start = Dialog::prepare(model, session.id().to_owned(), pin_live).map_err(|e| {
        let msg = e.to_string();
        let (status, kind) = if msg.contains("no free slot") {
            (503, "ServiceUnavailableError")
        } else {
            (400, "InvalidRequestError")
        };
        error_response(status, kind, &msg, None)
    })?;
    Ok((session, Some(Box::new(start))))
}

/// Routes `GET /v1/realtime` WebSocket upgrade requests for `model`.
pub fn route(model: &Model, req: &Request) -> Response {
    let Some(asr) = model.stream_asr.as_ref() else {
        return error_response(
            404,
            "NotFoundError",
            "the model does not support realtime streaming transcription",
            None,
        );
    };
    let intent = match req.unique_query_param("intent") {
        Ok(None) if model.generator.is_some() => SessionIntent::Conversation,
        Ok(None) => SessionIntent::Transcription,
        Ok(Some(s)) if s == "transcription" => SessionIntent::Transcription,
        Ok(Some(s)) if s == "conversation" => SessionIntent::Conversation,
        Ok(Some(other)) => {
            return error_response(
                400,
                "InvalidRequestError",
                &format!("unsupported realtime intent `{other}`"),
                Some("intent"),
            );
        }
        Err(msg) => return error_response(400, "InvalidRequestError", &msg, Some("intent")),
    };
    let session_model = if model.is_live() {
        let asked = match req.unique_query_param("model") {
            Ok(v) => v.filter(|s| !s.is_empty()),
            Err(msg) => return error_response(400, "InvalidRequestError", &msg, Some("model")),
        };
        match asked {
            Some(asked) => {
                let ok = match intent {
                    SessionIntent::Conversation => asked == model.info.name,
                    SessionIntent::Transcription => model.accepts_stt(&asked),
                };
                if !ok {
                    return error_response(
                        404,
                        "NotFoundError",
                        &format!("The model `{asked}` does not exist."),
                        Some("model"),
                    );
                }
                asked
            }
            None => model.info.name.clone(),
        }
    } else {
        model.info.name.clone()
    };
    let headers = match tessera_ws::accept(req, &["realtime"]) {
        Ok(headers) => headers,
        Err(why) => return error_response(426, "UpgradeRequired", why, None),
    };
    let lookahead = match req.query_param("lookahead") {
        None => None,
        Some(raw) => match raw.parse::<usize>() {
            Ok(n) => Some(n),
            Err(_) => {
                return error_response(
                    400,
                    "InvalidRequestError",
                    "lookahead must be a non-negative integer",
                    Some("lookahead"),
                );
            }
        },
    };
    let config = StreamAsrConfig {
        language: req.query_param("language").filter(|s| !s.is_empty()),
        prompt: req.query_param("prompt").filter(|s| !s.is_empty()),
        lookahead,
        cancel: None,
    };
    let speaker_diarization = match req.query_param("speaker_diarization").as_deref() {
        None | Some("false") | Some("0") => false,
        Some("true") | Some("1") => true,
        Some(_) => {
            return error_response(
                400,
                "InvalidRequestError",
                "speaker_diarization must be true or false",
                Some("speaker_diarization"),
            );
        }
    };
    let opened = open_session(
        model,
        asr,
        session_model,
        intent,
        config,
        speaker_diarization,
        true,
    );
    let (mut sess, start) = match opened {
        Ok(opened) => opened,
        Err(refusal) => return refusal,
    };
    Response {
        status: 101,
        body: Body::Upgrade {
            headers,
            run: Box::new(move |stream, buf| {
                if let Ok(socket) = WebSocket::server(stream, buf, MAX_CLIENT_MSG as usize) {
                    if let Some(start) = start {
                        match start(Arc::new(socket.sender())) {
                            Ok(dialog) => sess.dialog = Some(dialog),
                            Err(_) => {
                                let _ = socket.sender().close(1011, "failed to start conversation");
                                return;
                            }
                        }
                    }
                    sess.serve(socket);
                }
            }),
        },
    }
}
