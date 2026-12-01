//! OpenAI-shaped HTTP routes over the `tasks::api` traits.

mod answer;
#[cfg(test)]
mod answer_test;
mod decide;
#[cfg(test)]
mod decide_test;
pub mod http;
#[cfg(test)]
mod http_test;
mod images;
#[cfg(test)]
mod images_test;
#[cfg(test)]
mod lib_test;
mod messages;
mod metrics;
#[cfg(test)]
mod mocks;
pub mod ranks;
#[cfg(test)]
mod ranks_test;
mod recover;
pub mod responses;
pub mod start;
#[cfg(test)]
mod start_test;
pub mod task;

#[cfg(test)]
mod vision_test;
mod wire;
#[cfg(test)]
mod wire_test;

use http::{Body, Request, Response};
pub use images::base64;
use responses::{MemoryStore, ResponseStore};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock};
use tessera_chat::RenderOptions;
use tessera_engine::progress::{Event, Open, Unit};
use tessera_engine::turns::Turns;
pub use tessera_tasks::api::Model;
use wire::{Detokenize, Messages, Refusal, Tokenize, bad, refuse};

/// The model once it loads. Until then routes answer 503.
pub type Slot = Arc<OnceLock<Model>>;

/// Worker error or panic reason, once stopped.
pub(crate) type Fault = Arc<OnceLock<String>>;

/// Each served model by name. The first is the default.
pub(crate) struct Models {
    pub(crate) named: Vec<(String, Slot)>,
    pub(crate) fault: Fault,
    pub(crate) turns: Arc<Turns>,
    pub(crate) responses: Arc<dyn ResponseStore>,
}

/// The one field of a request that picks its model.
#[derive(Deserialize)]
struct Named {
    model: Option<String>,
}

impl Models {
    /// The slot the body's `model` names, else the first.
    fn pick(&self, body: &[u8]) -> &Slot {
        let first = &self.named[0].1;
        if self.named.len() == 1 {
            return first;
        }
        let asked = serde_json::from_slice::<Named>(body).ok();
        let asked = asked.and_then(|n| n.model);
        let found = asked.and_then(|m| self.named.iter().find(|(name, _)| *name == m));
        found.map_or(first, |(_, slot)| slot)
    }

    /// Answers one request. Health lists `open`'s load steps.
    pub(crate) fn route(&self, open: Option<&Open>, request: &Request) -> Response {
        let mut slots = self.named.iter().map(|(_, slot)| slot);
        let fault = self.fault.get().map(String::as_str);
        match (request.method.as_str(), request.path.as_str()) {
            ("GET", path) if HEALTH.contains(&path) => {
                health(slots.all(|s| s.get().is_some()), fault, open)
            }
            ("GET", "/version" | "/metrics") => route(self.pick(&request.body), request),
            ("POST", "/v1/messages") if fault.is_some() => {
                messages::failed(fault.unwrap_or_default())
            }
            _ if fault.is_some() => refuse(500, fault.unwrap_or_default(), None).into(),
            ("GET", "/v1/models") => cards(slots, Some(&self.turns)),
            ("GET", path) if path.starts_with("/v1/models/") => {
                model_card(slots, &path["/v1/models/".len()..], Some(&self.turns))
            }
            _ => {
                let slot = self.pick(&request.body);
                if let Some(resp) = route_responses(slot, self.responses.clone(), request) {
                    return resp;
                }
                route(slot, request)
            }
        }
    }
}

/// Runs `f` on the model, or refuses while it loads.
fn with_model<T>(slot: &Slot, f: impl FnOnce(&Model) -> Result<T, Refusal>) -> Result<T, Refusal> {
    let loading = || refuse(503, "the model is loading", None);
    f(slot.get().ok_or_else(loading)?)
}

/// Reorders decoded request images to match rendered placeholder order.
pub(crate) fn reorder_images(
    images: Vec<Vec<u8>>,
    order: &[usize],
) -> Result<Vec<Vec<u8>>, &'static str> {
    if order.len() == images.len() && order.iter().enumerate().all(|(i, &o)| i == o) {
        return Ok(images);
    }
    let mut out = Vec::with_capacity(order.len());
    for &idx in order {
        let Some(img) = images.get(idx) else {
            return Err("rendered image order out of bounds");
        };
        out.push(img.clone());
    }
    Ok(out)
}

/// The messages as one prompt, by the model's template.
fn render(
    model: &Model,
    m: Messages,
    allow_tools: bool,
) -> Result<(String, Vec<Vec<u8>>, bool), Refusal> {
    let chat = model
        .chat
        .as_ref()
        .ok_or_else(|| bad("the model has no chat template", "messages"))?;
    let mut messages = Vec::with_capacity(m.messages.len());
    let mut images = Vec::new();
    for said in m.messages {
        let (msg, imgs) = said.into_message()?;
        messages.push(msg);
        images.extend(imgs);
    }
    let mut tools = Vec::new();
    if allow_tools && let Some(given) = m.tools {
        for tool in given {
            tools.push(tool.to_value()?);
        }
    }
    let effort = m
        .reasoning_effort
        .as_deref()
        .or(m.chat_template_kwargs.reasoning_effort.as_deref());
    let think = m
        .chat_template_kwargs
        .enable_thinking
        .or_else(|| (effort == Some("none")).then_some(false));
    let options = RenderOptions {
        think,
        clear_thinking: m.chat_template_kwargs.clear_thinking,
        reasoning_effort: effort,
        tools: &tools,
    };
    let (prompt, order) = chat
        .render_multimodal(&messages, &options)
        .map_err(|e| bad(e.to_string(), "messages"))?;
    let images = reorder_images(images, &order).map_err(|e| bad(e, "messages"))?;
    Ok((prompt, images, !tools.is_empty()))
}

/// A JSON answer, or the refusal.
fn reply(slot: &Slot, f: impl FnOnce(&Model) -> Result<Value, Refusal>) -> Response {
    match with_model(slot, f) {
        Ok(v) => Response::json(200, &v),
        Err(refused) => refused.into(),
    }
}

/// Paths that answer `health`.
const HEALTH: [&str; 4] = ["/health", "/v1/health", "/v1/health/ready", "/ping"];

/// Ready, loading, or failed, with open load steps.
fn health(ready: bool, fault: Option<&str>, open: Option<&Open>) -> Response {
    if let Some(message) = fault {
        let error = json!({"code": 500, "message": message, "type": "server_error"});
        return Response::json(500, &json!({"error": error}));
    }
    if ready {
        return Response::json(200, &json!({"status": "ok"}));
    }
    let error =
        json!({"code": 503, "message": "the model is loading", "type": "unavailable_error"});
    let mut body = json!({"error": error});
    if let Some(open) = open {
        body["progress"] = open.steps().iter().map(step).collect();
    }
    Response::json(503, &body)
}

/// One open load step as JSON.
pub fn step(event: &Event) -> Value {
    let unit = match event.unit {
        Unit::Bytes => "bytes",
        Unit::Items => "items",
    };
    json!({
        "id": event.id,
        "parent": event.parent,
        "name": &*event.name,
        "unit": unit,
        "done": event.done,
        "total": event.total,
    })
}

/// One loaded model's OpenAI card, with its seat's numbers.
fn card(m: &Model, turns: Option<&Turns>) -> Value {
    let mut out = json!({
        "id": m.info.name,
        "object": "model",
        "created": wire::now(),
        "owned_by": "tessera",
        "root": m.info.name,
        "max_model_len": m.info.context,
    });
    if let Some(vm) = m.generator.as_deref().and_then(|g| g.vision_model()) {
        out["vision"] = true.into();
        out["vision_model"] = vm.into();
    }
    if let Some(seat) = turns.and_then(|t| t.status(&m.info.name)) {
        out["resident"] = seat.resident.into();
        out["bytes"] = seat.bytes.into();
        out["load_seconds"] = seat.seconds.into();
        out["loads"] = seat.loads.into();
    }
    out
}

/// Decodes `%XX` escapes in a URL path segment.
fn decode_id(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(b) = u8::from_str_radix(hex, 16)
        {
            out.push(b);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| raw.to_string())
}

/// A card for each loaded model, with its seat's numbers.
fn cards<'a>(slots: impl Iterator<Item = &'a Slot>, turns: Option<&Turns>) -> Response {
    let data: Vec<Value> = slots
        .filter_map(|slot| slot.get())
        .map(|m| card(m, turns))
        .collect();
    match data.is_empty() {
        true => refuse(503, "the model is loading", None).into(),
        false => Response::json(200, &json!({"object": "list", "data": data})),
    }
}

/// One model card by id, or 404 when absent.
fn model_card<'a>(
    slots: impl Iterator<Item = &'a Slot>,
    raw_id: &str,
    turns: Option<&Turns>,
) -> Response {
    let loaded: Vec<&Model> = slots.filter_map(|slot| slot.get()).collect();
    if loaded.is_empty() {
        return refuse(503, "the model is loading", None).into();
    }
    let id = decode_id(raw_id);
    if id.is_empty() {
        return refuse(404, "no such route", None).into();
    }
    match loaded.into_iter().find(|m| m.info.name == id) {
        Some(m) => Response::json(200, &card(m, turns)),
        None => refuse(
            404,
            format!("The model `{id}` does not exist."),
            Some("model"),
        )
        .into(),
    }
}

fn tokenize(slot: &Slot, body: &[u8]) -> Response {
    reply(slot, |m| {
        let text = match wire::parse(m, body)? {
            Tokenize::Prompt { prompt, .. } => prompt,
            Tokenize::Chat { messages, .. } => render(m, messages, true)?.0,
        };
        let tokens = m
            .tokens
            .encode(&text)
            .map_err(|e| bad(e.to_string(), "prompt"))?;
        Ok(json!({"count": tokens.len(), "max_model_len": m.info.context, "tokens": tokens}))
    })
}

fn detokenize(slot: &Slot, body: &[u8]) -> Response {
    reply(slot, |m| {
        let d: Detokenize = wire::parse(m, body)?;
        Ok(json!({"prompt": m.tokens.decode(&d.tokens)}))
    })
}

#[derive(Serialize)]
#[serde(untagged)]
enum EmbedVec {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Serialize)]
struct EmbedRow {
    object: &'static str,
    index: usize,
    embedding: EmbedVec,
}

#[derive(Serialize)]
struct EmbedUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct EmbedBody<'a> {
    object: &'static str,
    data: Vec<EmbedRow>,
    model: &'a str,
    usage: EmbedUsage,
}

fn embeddings(slot: &Slot, body: &[u8]) -> Response {
    let built = with_model(slot, |m| {
        let embed = m
            .embed
            .as_ref()
            .ok_or_else(|| refuse(404, "the model does not embed text", None))?;
        let (inputs, options, as_base64) = wire::parse_embeddings(m, body)?;
        let got = embed.embed_inputs(&inputs, options).map_err(|err| {
            let msg = err.to_string();
            let param = if msg.contains("dimensions") {
                "dimensions"
            } else {
                "input"
            };
            bad(msg, param)
        })?;
        let mut data = Vec::with_capacity(got.vectors.len());
        for (index, v) in got.vectors.into_iter().enumerate() {
            let embedding = if as_base64 {
                let mut bytes = Vec::with_capacity(v.len() * 4);
                for x in v {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                EmbedVec::Base64(base64(&bytes))
            } else {
                EmbedVec::Float(v)
            };
            data.push(EmbedRow {
                object: "embedding",
                index,
                embedding,
            });
        }
        let reply = EmbedBody {
            object: "list",
            data,
            model: &m.info.name,
            usage: EmbedUsage {
                prompt_tokens: got.tokens,
                total_tokens: got.tokens,
            },
        };
        let bytes = serde_json::to_vec(&reply)
            .map_err(|err| refuse(500, format!("encode embeddings: {err}"), None))?;
        Ok(Response {
            status: 200,
            body: Body::Full {
                content_type: "application/json",
                bytes,
            },
        })
    });
    match built {
        Ok(resp) => resp,
        Err(refused) => refused.into(),
    }
}

tessera_engine::metric_registry!(API = "api");
tessera_engine::metric!(COMPLETIONS in API = Counter "tessera:completion_requests_total", "Requests to /v1/completions.");
tessera_engine::metric!(CHATS in API = Counter "tessera:chat_requests_total", "Requests to /v1/chat/completions.");
tessera_engine::metric!(RESPONSES in API = Counter "tessera:response_requests_total", "Requests to /v1/responses.");
tessera_engine::metric!(MESSAGES in API = Counter "tessera:messages_requests_total", "Requests to /v1/messages.");
tessera_engine::metric!(EMBEDS in API = Counter "tessera:embedding_requests_total", "Requests to /v1/embeddings.");
tessera_engine::metric!(DECISIONS in API = Counter "tessera:systemone_requests_total", "Requests to /v1/systemone.");
tessera_engine::metric!(IMAGES in API = Counter "tessera:image_requests_total", "Requests to /v1/images/generations.");

/// Shared default in-memory store for `route`.
fn default_store() -> Arc<dyn ResponseStore> {
    static STORE: OnceLock<Arc<dyn ResponseStore>> = OnceLock::new();
    STORE
        .get_or_init(|| Arc::new(MemoryStore::default()))
        .clone()
}

/// Routes stored `/v1/responses/{id}` read and delete requests.
fn route_stored(store: &Arc<dyn ResponseStore>, method: &str, path: &str) -> Option<Response> {
    let rest = path.strip_prefix("/v1/responses/")?;
    match method {
        "GET" => {
            if let Some(raw) = rest.strip_suffix("/input_items") {
                let id = decode_id(raw);
                if id.is_empty() || raw.contains('/') {
                    return Some(refuse(404, "no such route", None).into());
                }
                return Some(responses::input_items(&**store, &id));
            }
            let id = decode_id(rest);
            if id.is_empty() || rest.contains('/') {
                return Some(refuse(404, "no such route", None).into());
            }
            Some(responses::get(&**store, &id))
        }
        "DELETE" => {
            let id = decode_id(rest);
            if id.is_empty() || rest.contains('/') {
                return Some(refuse(404, "no such route", None).into());
            }
            Some(responses::delete(&**store, &id))
        }
        _ => None,
    }
}

/// Routes `/v1/responses` requests against `store`.
pub(crate) fn route_responses(
    slot: &Slot,
    store: Arc<dyn ResponseStore>,
    request: &Request,
) -> Option<Response> {
    match (request.method.as_str(), request.path.as_str()) {
        ("POST", "/v1/responses") => {
            RESPONSES.add(1);
            Some(responses::create(slot, store, request))
        }
        (method, path) => route_stored(&store, method, path),
    }
}

/// Answers one request.
pub fn route(slot: &Slot, request: &Request) -> Response {
    let body = request.body.as_slice();
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", path) if HEALTH.contains(&path) => health(slot.get().is_some(), None, None),
        ("GET", "/version") => Response::json(200, &json!({"version": env!("CARGO_PKG_VERSION")})),
        ("GET", "/v1/models") => cards(std::iter::once(slot), None),
        ("GET", path) if path.starts_with("/v1/models/") => {
            model_card(std::iter::once(slot), &path["/v1/models/".len()..], None)
        }
        ("GET", "/metrics") => metrics::metrics(),
        (method, path) if path.starts_with("/tune/") => task::tune_route(slot, method, path, body),
        ("POST", "/tokenize") => tokenize(slot, body),
        ("POST", "/detokenize") => detokenize(slot, body),
        ("POST", "/v1/embeddings") => {
            EMBEDS.add(1);
            embeddings(slot, body)
        }
        ("POST", "/v1/images/generations") => {
            IMAGES.add(1);
            images::generations(slot, body)
        }
        ("POST", "/v1/completions") => {
            COMPLETIONS.add(1);
            answer::completions(slot, request)
        }
        ("POST", "/v1/chat/completions") => {
            CHATS.add(1);
            answer::chat_completions(slot, request)
        }
        ("POST", "/v1/responses") => {
            RESPONSES.add(1);
            responses::create(slot, default_store(), request)
        }
        ("POST", "/v1/messages") => {
            MESSAGES.add(1);
            messages::messages(slot, request)
        }
        ("POST", "/v1/systemone") => {
            DECISIONS.add(1);
            decide::systemone(slot, body)
        }
        (method, path) => route_stored(&default_store(), method, path)
            .unwrap_or_else(|| refuse(404, "no such route", None).into()),
    }
}
