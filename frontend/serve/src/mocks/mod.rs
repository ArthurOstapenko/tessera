//! Mocks of each trait, and a client for the routes.

mod chat;
mod embed;
mod generator;
mod image;
mod tokens;

use crate::http::{Body, Request, Response};
use crate::{Model, Slot, route};
pub(crate) use chat::{MockChat, TemplateChat};
use embed::MockEmbed;
pub use generator::MockGenerator;
use image::MockImage;
use serde_json::Value;
use std::sync::{Arc, OnceLock};
use tessera_chat::ResponseParser;
use tessera_tasks::api::{Chat, Generator, Info};
pub(crate) use tokens::MockTokens;

/// The mocks as model `m`, 16 tokens of context.
pub fn loaded(generator: &Arc<MockGenerator>, strict: bool) -> Slot {
    loaded_with(generator, strict, None)
}

/// Like `loaded`, with an optional response parser.
pub(crate) fn loaded_with(
    generator: &Arc<MockGenerator>,
    strict: bool,
    response: Option<ResponseParser>,
) -> Slot {
    Arc::new(OnceLock::from(model(generator, strict, response)))
}

/// Like `loaded`, with `change` made to the model.
pub(crate) fn loaded_as(generator: &Arc<MockGenerator>, change: impl FnOnce(&mut Model)) -> Slot {
    let mut m = model(generator, true, None);
    change(&mut m);
    Arc::new(OnceLock::from(m))
}

/// The mocks as one model.
fn model(generator: &Arc<MockGenerator>, strict: bool, response: Option<ResponseParser>) -> Model {
    let mut m = on_chat(Arc::new(MockChat { response }), generator.clone());
    m.info.context = 16;
    m.embed = Some(Arc::new(MockEmbed));
    m.image = Some(Arc::new(MockImage));
    m.score = Some(generator.clone());
    m.strict = strict;
    m
}

/// Model `m` on `chat` alone, 256 tokens of context.
pub(crate) fn on_chat(chat: Arc<dyn Chat>, generator: Arc<dyn Generator>) -> Model {
    Model {
        info: Info {
            name: "m".into(),
            context: 256,
        },
        tokens: Arc::new(MockTokens),
        chat: Some(chat),
        default_effort: None,
        default_thinking_budget: None,
        default_sampling: Default::default(),
        generator: Some(generator),
        embed: None,
        image: None,
        score: None,
        diarize: None,
        speech: None,
        stream_asr: None,
        strict: true,
        asks: None,
        tune: None,
    }
}

/// Inkling-2's layout, served with default effort and thinking budget.
pub(crate) fn inkling(generator: &Arc<MockGenerator>, effort: &str, budget: Option<u32>) -> Slot {
    let mut model = on_chat(Arc::new(TemplateChat::inkling2()), generator.clone());
    model.default_effort = Some(effort.into());
    model.default_thinking_budget = budget;
    Arc::new(OnceLock::from(model))
}

/// Model `m` with the GLM-5.3 template and sentinel fallback.
pub(crate) fn loaded_glm53(generator: &Arc<MockGenerator>) -> Slot {
    let chat = Arc::new(TemplateChat::glm53());
    Arc::new(OnceLock::from(on_chat(chat, generator.clone())))
}

/// The status and body of `method` on `path`, through `route`.
pub(crate) fn exchange(
    method: &str,
    path: &str,
    body: Option<Value>,
    route: impl FnOnce(&Request) -> Response,
) -> (u16, String) {
    let request = Request {
        method: method.into(),
        path: path.into(),
        query: String::new(),
        headers: Vec::new(),
        body: body.map_or_else(Vec::new, |b| b.to_string().into_bytes()),
    };
    let response = route(&request);
    let text = match response.body {
        Body::Full { bytes, .. } => String::from_utf8(bytes).unwrap(),
        Body::Events(events) => events
            .iter()
            .map(|e| match e.starts_with("event: ") {
                true => format!("{e}\n\n"),
                false => format!("data: {e}\n\n"),
            })
            .collect(),
        Body::Stream { chunks, .. } => {
            let bytes: Vec<u8> = chunks.into_iter().flatten().collect();
            String::from_utf8_lossy(&bytes).into_owned()
        }
        Body::Upgrade { .. } => String::new(),
    };
    (response.status, text)
}

/// The status and body of a call. No body: GET.
pub fn call(slot: &Slot, path: &str, body: Option<Value>) -> (u16, String) {
    let method = if body.is_some() { "POST" } else { "GET" };
    exchange(method, path, body, |r| route(slot, r))
}

/// The same, with the body as JSON.
pub fn json(slot: &Slot, path: &str, body: Option<Value>) -> (u16, Value) {
    let (status, text) = call(slot, path, body);
    (status, serde_json::from_str(&text).unwrap())
}

/// The JSON data of each `sse` event, apart from `[DONE]`.
pub(crate) fn events(sse: &str) -> Vec<Value> {
    let data = sse.lines().filter_map(|l| l.strip_prefix("data: "));
    let data = data.filter(|d| *d != "[DONE]");
    data.map(|d| serde_json::from_str(d).unwrap()).collect()
}
