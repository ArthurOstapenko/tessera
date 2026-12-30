//! OpenAI Live sessions over WebRTC, on the Realtime conversation.

use crate::delegate::{self, Backend, Delegator, Reject, ResponsesConfig};
use crate::dialog::Action;
use crate::error_response;
use crate::output::{Detection, Output, Report};
use crate::peer::Peer;
use crate::playout::{FRAME, Playout, RATE};
use crate::protocol::SessionIntent;
use crate::responses;
use crate::session::RealtimeSession;
use crate::wire::{Tx, Wire};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::io;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::Instant;
use tessera_chat::{Message, ToolCall};
use tessera_http::{Request, Response, base64_decode};
use tessera_tasks::api::{Model, StreamAsrConfig};

/// A message from a peer to its session.
pub(crate) enum Input {
    Connected,
    /// Decoded 16 kHz mono audio.
    Pcm(Vec<f32>),
    Event(String),
    Delegated {
        id: String,
        offset_ms: u64,
        messages: Vec<Message>,
    },
    BackendEvent {
        run_id: u64,
        event: Value,
        call: Option<ToolCall>,
    },
    BackendDone {
        run_id: u64,
        event: Value,
        outcome: delegate::Outcome,
    },
    /// Ends the session for this reason.
    End(&'static str),
}

struct Open {
    inbox: Sender<Input>,
    responses: bool,
    pinned: bool,
}

/// Open sessions by id, for close and slot checks.
static OPEN: LazyLock<Mutex<HashMap<String, Open>>> = LazyLock::new(Mutex::default);

pub(crate) fn hold<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Default)]
struct Outbox {
    started: Option<Instant>,
    events: VecDeque<String>,
    sent: u64,
    playout: Playout,
    /// End of the last input transcript fragment.
    heard_ms: u64,
    /// The next fragment of each side starts a turn.
    turn: [bool; 2],
    done: bool,
}

impl Outbox {
    fn now(&self) -> u64 {
        self.started.map_or(0, |t| t.elapsed().as_millis() as u64)
    }

    fn push(&mut self, mut event: Value) {
        self.sent += 1;
        event["event_id"] = json!(format!("event_{}", self.sent));
        self.events.push_back(event.to_string());
    }

    /// Clients join fragments as is, so turns need a space.
    fn fragment(&mut self, side: usize, text: &str) -> String {
        let turn = std::mem::take(&mut self.turn[side]);
        let gap = turn && !text.starts_with(char::is_whitespace);
        [if gap { " " } else { "" }, text].concat()
    }
}

/// Turns Realtime events into Live events and played audio.
pub(crate) struct LiveWire {
    id: String,
    /// Audio span behind one transcript fragment.
    chunk_ms: u64,
    responses: bool,
    inbox: Sender<Input>,
    out: Mutex<Outbox>,
}

impl LiveWire {
    pub fn new(id: String, chunk_ms: u64, inbox: Sender<Input>) -> Self {
        Self {
            id,
            chunk_ms,
            responses: false,
            inbox,
            out: Mutex::default(),
        }
    }

    fn with_responses(id: String, chunk_ms: u64, inbox: Sender<Input>, responses: bool) -> Self {
        Self {
            responses,
            ..Self::new(id, chunk_ms, inbox)
        }
    }

    pub fn emit(&self, event: Value) {
        hold(&self.out).push(event);
    }

    /// Plays the next 20 ms. Sends its captions as events.
    pub fn frame(&self, pcm: &mut [i16; FRAME]) {
        let mut out = hold(&self.out);
        for caption in out.playout.frame(pcm) {
            let start = out.now();
            let delta = out.fragment(1, &caption.text);
            out.push(json!({"type":"session.output_transcript.delta","delta":delta,"start_ms":start,"end_ms":start + caption.ms}));
        }
    }

    /// Sends events until `write` refuses one.
    pub fn flush(&self, mut write: impl FnMut(&str) -> bool) {
        let mut out = hold(&self.out);
        while out.events.front().is_some_and(|event| write(event)) {
            out.events.pop_front();
        }
    }

    /// Whether the session ended.
    pub fn ended(&self) -> bool {
        hold(&self.out).done
    }
}

impl Wire for LiveWire {
    fn send(&self, event: Value) -> io::Result<()> {
        let text = |key: &str| event[key].as_str().unwrap_or_default();
        let mut out = hold(&self.out);
        match text("type") {
            "conversation.item.input_audio_transcription.delta" => {
                let end = out.now();
                let start = end.saturating_sub(self.chunk_ms).max(out.heard_ms);
                out.heard_ms = end;
                let delta = out.fragment(0, text("delta"));
                out.push(json!({"type":"session.input_transcript.delta","delta":delta,"start_ms":start,"end_ms":end}));
            }
            "conversation.item.input_audio_transcription.completed" => out.turn[0] = true,
            "response.created" => {
                let id = event["response"]["id"].as_str().unwrap_or_default();
                out.playout.reply(id);
                out.turn[1] = true;
            }
            "response.done" => {
                let id = event["response"]["id"].as_str().unwrap_or_default();
                out.playout.done(id);
            }
            "response.output_audio_transcript.delta" => {
                out.playout.text(text("response_id"), text("delta"));
            }
            "response.output_audio.delta" => {
                let pcm = base64_decode(text("delta")).map_err(io::Error::other)?;
                let pcm = pcm.as_chunks::<2>().0.iter();
                let pcm = pcm.map(|&b| i16::from_le_bytes(b)).collect();
                let (reply, item) = (text("response_id"), text("item_id"));
                out.playout.audio(reply, item, pcm);
            }
            "response.delegated" => {
                let now = out.now();
                if self.responses {
                    let id = event["call_id"].as_str().unwrap_or_default().to_owned();
                    let messages: Vec<Message> =
                        serde_json::from_value(event["messages"].clone()).unwrap_or_default();
                    let _ = self.inbox.send(Input::Delegated {
                        id,
                        offset_ms: now,
                        messages,
                    });
                } else {
                    out.push(json!({"type":"session.delegation.created","offset_ms":now,"delegation":{"id":event["call_id"],"type":"delegation","target":"client"}}));
                }
            }
            // The server itself makes the truncation reports.
            "error" if event["error"]["code"] != "invalid_truncation" => {
                let mut error = event["error"].clone();
                if let Some(fields) = error.as_object_mut() {
                    fields.remove("event_id");
                    fields.retain(|_, v| !v.is_null());
                }
                out.push(json!({"type":"error","error":error}));
            }
            _ => (),
        }
        Ok(())
    }

    fn shutdown(&self) -> io::Result<()> {
        let gone = |_| io::ErrorKind::BrokenPipe.into();
        self.inbox.send(Input::End("connection_lost")).map_err(gone)
    }

    fn cut(&self) -> Vec<Report> {
        hold(&self.out).playout.cut()
    }
}

/// One Live session on its own thread.
struct Live {
    session: RealtimeSession,
    wire: Arc<LiveWire>,
    tx: Tx,
    inbox: Sender<Input>,
    resource: Value,
    muted: bool,
    backend: Option<Backend>,
    delegator: Option<Delegator>,
}

impl Live {
    fn run(mut self, rx: Receiver<Input>) {
        let reason = self.serve(rx).unwrap_or("connection_lost");
        if let Some(d) = &self.delegator {
            d.cancel();
        }
        hold(&OPEN).remove(&self.wire.id);
        // Ends the reply thread, so the close event is last.
        self.session.dialog = None;
        self.wire.cut();
        let seconds = hold(&self.wire.out).now().div_ceil(1000);
        self.wire.emit(json!({"type":"session.closed","reason":reason,"session":self.resource,"usage":{"seconds":seconds}}));
        hold(&self.wire.out).done = true;
    }

    fn apply_effects(&mut self, effects: delegate::Effects) -> io::Result<()> {
        for event in effects.emit {
            self.wire.emit(event);
        }
        if let Some(text) = effects.speak {
            self.act(Action::Say(text))?;
        }
        if let Some(spec) = effects.run
            && let Some(backend) = self.backend.clone()
        {
            responses::spawn(backend, spec, self.inbox.clone())?;
        }
        Ok(())
    }

    /// Returns why the session closed.
    fn serve(&mut self, rx: Receiver<Input>) -> io::Result<&'static str> {
        self.session.begin()?;
        for input in rx {
            match input {
                Input::Connected => {
                    hold(&self.wire.out).started = Some(Instant::now());
                    self.wire
                        .emit(json!({"type":"session.started","session":self.resource}));
                }
                Input::Pcm(mut pcm) => {
                    // Silence still ends a turn that mute cut short.
                    if self.muted {
                        pcm.fill(0.0);
                    }
                    self.session.hear(&pcm, &self.tx)?;
                }
                Input::Event(text) => {
                    if self.command(&text)? {
                        return Ok("close_requested");
                    }
                }
                Input::Delegated {
                    id,
                    offset_ms,
                    messages,
                } => {
                    if let Some(d) = &mut self.delegator {
                        let effects = d.delegated(id, offset_ms, messages);
                        self.apply_effects(effects)?;
                    }
                }
                Input::BackendEvent {
                    run_id,
                    event,
                    call,
                } => {
                    if let Some(d) = &mut self.delegator
                        && let Some(envelope) = d.backend_event(run_id, event, call)
                    {
                        self.wire.emit(envelope);
                    }
                }
                Input::BackendDone {
                    run_id,
                    event,
                    outcome,
                } => {
                    if let Some(d) = &mut self.delegator {
                        let effects = d.backend_done(run_id, event, outcome);
                        self.apply_effects(effects)?;
                    }
                }
                Input::End(reason) => return Ok(reason),
            }
        }
        Ok("connection_lost")
    }

    fn act(&self, action: Action) -> io::Result<()> {
        let dialog = self.session.dialog.as_ref();
        dialog.ok_or(io::ErrorKind::NotConnected)?.send(action)
    }

    fn emit_reject(&self, event: &Value, reject: Reject) {
        let id = &event["event_id"];
        let mut err = json!({"type":"invalid_request_error","code":reject.code,"message":reject.message,"client_event_id":id});
        if let Some(param) = reject.param {
            err["param"] = json!(param);
        }
        let mut reply = json!({"type":"error","error":err});
        if id.is_string() {
            reply["client_event_id"] = id.clone();
        }
        self.wire.emit(reply);
    }

    /// Handles one client event. Returns true for a close.
    fn command(&mut self, text: &str) -> io::Result<bool> {
        let event: Value = serde_json::from_str(text).unwrap_or_default();
        let kind = event["type"].as_str().unwrap_or_default();
        match kind {
            "session.close" => return Ok(true),
            "session.update" => {
                let current = self.delegator.as_ref().map(Delegator::config);
                let accepts = |m: &str| self.backend.as_ref().is_some_and(|b| b.accepts_llm(m));
                match delegate::parse_update(&event["session"], current, accepts) {
                    Ok(updated) => {
                        if let (Some(cfg), Some(d)) = (updated, &mut self.delegator) {
                            self.resource["delegation"] = cfg.to_json();
                            d.set_config(cfg);
                        }
                        let mut reply = json!({"type":"session.updated","session":self.resource});
                        if event["event_id"].is_string() {
                            reply["client_event_id"] = event["event_id"].clone();
                        }
                        self.wire.emit(reply);
                    }
                    Err(reject) => self.emit_reject(&event, reject),
                }
                return Ok(false);
            }
            "response.item.create" if self.delegator.is_some() => {
                let sees = |b: &Backend| b.generator.vision_model().is_some();
                let vision = self.backend.as_ref().is_some_and(sees);
                let delegator = self.delegator.as_mut().unwrap();
                if let Err(reject) = delegator.item_create(&event["item"], vision) {
                    self.emit_reject(&event, reject);
                }
                return Ok(false);
            }
            "response.create" if self.delegator.is_some() => {
                let cid = event["event_id"].as_str().map(str::to_owned);
                match self.delegator.as_mut().unwrap().response_create(cid) {
                    Ok(Some(spec)) => {
                        let backend = self.backend.clone().unwrap();
                        responses::spawn(backend, spec, self.inbox.clone())?;
                    }
                    Ok(None) => {}
                    Err(reject) => self.emit_reject(&event, reject),
                }
                return Ok(false);
            }
            _ => {}
        }
        let content = event["content"].as_str().map(str::trim);
        let refusal = match (kind, content) {
            ("session.input_audio.mute" | "session.input_audio.unmute", _) => {
                self.muted = kind.ends_with(".mute");
                None
            }
            ("session.commentary.append", Some(text)) if !text.is_empty() => {
                self.act(Action::Say(text.into()))?;
                None
            }
            ("session.instructions.append", Some(text)) => {
                self.act(Action::Instruct(text.into()))?;
                None
            }
            // Chat templates refuse a system message after the first.
            ("session.thinking.append", Some(text)) => {
                let note = format!("[Status note from the agent, not from the user: {text}]");
                self.act(Action::text_item(Message::text("user", note)))?;
                None
            }
            (
                "session.commentary.append"
                | "session.instructions.append"
                | "session.thinking.append",
                _,
            ) => Some(("invalid_value", "expected string `content`")),
            _ => Some(("unsupported_event", "unsupported client event")),
        };
        let mut reply = match refusal {
            Some((code, message)) => {
                let kind = "invalid_request_error";
                let id = &event["event_id"];
                json!({"type":"error","error":{"type":kind,"code":code,"message":message,"client_event_id":id}})
            }
            None if content.is_some() => {
                let now = hold(&self.wire.out).now();
                json!({"type":format!("{kind}ed"),"start_ms":now,"end_ms":now})
            }
            None => json!({"type":format!("{kind}d")}),
        };
        if event["event_id"].is_string() {
            reply["client_event_id"] = event["event_id"].clone();
        }
        self.wire.emit(reply);
        Ok(false)
    }
}

enum Delegation {
    None,
    Client,
    Responses(Box<ResponsesConfig>),
}

/// The settings of a new session.
struct Setup {
    /// Applied in order before the client connects.
    actions: Vec<Action>,
    voice: Option<String>,
    delegation: Delegation,
}

type Bad = (&'static str, &'static str);

fn refuse((why, param): Bad) -> Response {
    error_response(400, "InvalidRequestError", why, Some(param))
}

fn reject_http(r: Reject) -> Response {
    let kind = if r.status == 404 {
        "NotFoundError"
    } else {
        "InvalidRequestError"
    };
    error_response(r.status, kind, &r.message, r.param)
}

impl Setup {
    fn parse(session: &Value, model: &Model) -> Result<Self, Response> {
        let text = |v: &Value, param| match v {
            Value::Null => Ok(None),
            Value::String(s) => Ok(Some(s.clone())),
            _ => Err(refuse(("expected a string", param))),
        };
        let mut actions = Vec::new();
        let given = text(&session["instructions"], "session.instructions")?;
        actions.extend(given.map(Action::Instruct));
        let input = match &session["input"] {
            Value::Null => &[][..],
            Value::Array(items) => items,
            _ => return Err(refuse(("expected an array of messages", "session.input"))),
        };
        for item in input {
            let developer = item["role"] == "developer";
            let mut item = item.clone();
            if developer {
                item["role"] = json!("system");
            }
            let parsed = Action::parse("conversation.item.create", &json!({"item":item}), None);
            actions.push(
                match parsed.map_err(|why| refuse((why, "session.input")))? {
                    // Chat templates take one system message, the first.
                    Action::Item { msg, .. } if msg.role == "system" => {
                        Action::Instruct(msg.content.unwrap_or_default())
                    }
                    // The Live model takes text only. The backend takes images.
                    Action::Item { images, .. } if !images.is_empty() => {
                        return Err(refuse(("expected a text part", "session.input")));
                    }
                    action => action,
                },
            );
        }
        let voice = &session["audio"]["output"]["voice"];
        let voice = voice.get("id").unwrap_or(voice);
        let delegation = &session["delegation"];
        let delegation = match delegation["type"].as_str() {
            Some("client") => Delegation::Client,
            Some("responses") => {
                let cfg =
                    ResponsesConfig::parse(&delegation["responses"], |m| model.accepts_llm(m))
                        .map_err(reject_http)?;
                Delegation::Responses(Box::new(cfg))
            }
            None if delegation.is_null() => Delegation::None,
            _ => {
                return Err(refuse((
                    "expected client or responses delegation",
                    "session.delegation",
                )));
            }
        };
        Ok(Self {
            actions,
            voice: text(voice, "session.audio.output.voice")?,
            delegation,
        })
    }
}

/// Answers `POST /v1/live/sessions` for `model`.
pub fn create(model: &Model, req: &Request) -> Response {
    match open(model, &req.body) {
        Ok(created) => Response::json(201, &created),
        Err(refusal) => refusal,
    }
}

fn pin_slot(model: &Model, is_responses: bool) -> Result<bool, Response> {
    let Some(slots) = model.slots else {
        return Ok(true);
    };
    let open = hold(&OPEN);
    let pinned = open.values().filter(|e| e.pinned).count();
    let any_responses = open.values().any(|e| e.responses);
    if is_responses && pinned >= slots {
        return Err(error_response(
            503,
            "ServiceUnavailableError",
            "no free slot",
            None,
        ));
    }
    Ok(!(is_responses || any_responses) || pinned + 1 < slots)
}

fn open(model: &Model, body: &[u8]) -> Result<Value, Response> {
    let (Some(asr), Some(chat), Some(speech), Some(generator)) = (
        &model.stream_asr,
        &model.chat,
        &model.speech,
        &model.generator,
    ) else {
        let why = "live sessions need speech recognition, chat and speech models";
        return Err(error_response(404, "NotFoundError", why, None));
    };
    let body: Value = serde_json::from_slice(body)
        .map_err(|e| error_response(400, "InvalidRequestError", &e.to_string(), None))?;
    let (session, transport) = (&body["session"], &body["transport"]);
    if !session.is_object() {
        return Err(refuse(("expected an object", "session")));
    }
    let name = &model.info.name;
    if let Some(asked) = session["model"].as_str().filter(|s| !s.is_empty())
        && asked != name
    {
        let why = format!("The model `{asked}` does not exist.");
        let param = Some("session.model");
        return Err(error_response(404, "NotFoundError", &why, param));
    }
    if transport["type"] != "webrtc" {
        return Err(refuse(("expected webrtc", "transport.type")));
    }
    let Some(offer) = transport["sdp"].as_str() else {
        return Err(refuse(("expected an SDP offer", "transport.sdp")));
    };
    let mut setup = Setup::parse(session, model)?;
    // Clients send OpenAI voice names. Unknown ones use the default.
    setup.voice = setup.voice.filter(|name| speech.has_voice(name));
    let supports_tools = chat.response().is_some_and(|p| p.supports_tools());
    match &setup.delegation {
        Delegation::Responses(_) if !supports_tools => {
            return Err(refuse((
                "this model does not support tool calling",
                "session.delegation",
            )));
        }
        Delegation::Client if !supports_tools => setup.delegation = Delegation::None,
        _ => {}
    }
    let is_responses = matches!(setup.delegation, Delegation::Responses(_));
    let pin_live = pin_slot(model, is_responses)?;

    let intent = SessionIntent::Conversation;
    let config = StreamAsrConfig::default();
    let (mut live, start) =
        crate::open_session(model, asr, name.clone(), intent, config, false, pin_live)?;
    let (peer, answer) = Peer::answer(offer)
        .map_err(|e| error_response(400, "InvalidRequestError", &e, Some("transport.sdp")))?;
    let failed = |e: io::Error| error_response(500, "ServerError", &e.to_string(), None);
    let id = live.id().to_owned();
    let (inbox, rx) = channel();
    let info = asr.info();
    let lookahead = intent.lookahead(&info.supported_lookaheads).unwrap_or(0);
    let chunk_ms = info.frame_ms as u64 * (lookahead as u64 + 1);
    let wire = Arc::new(LiveWire::with_responses(
        id.clone(),
        chunk_ms,
        inbox.clone(),
        is_responses,
    ));
    let tx: Tx = wire.clone();
    let start = start.ok_or_else(|| failed(io::ErrorKind::Unsupported.into()))?;
    let dialog = start(tx.clone()).map_err(failed)?;
    let (delegation_json, delegates, backend, delegator) = match setup.delegation {
        Delegation::None => (Value::Null, false, None, None),
        Delegation::Client => (json!({"type":"client"}), true, None, None),
        Delegation::Responses(cfg) => (
            cfg.to_json(),
            true,
            Some(Backend::from_model(model, chat.clone(), generator.clone())),
            Some(Delegator::new(id.clone(), *cfg)),
        ),
    };
    let resource = json!({
        "id": id,
        "model": name,
        "instructions": session["instructions"],
        "audio": {"output": {"voice": setup.voice.as_deref().unwrap_or("default")}},
        "delegation": delegation_json,
    });
    let configure = Action::Configure {
        instructions: None,
        tools: None,
        output: Output {
            audio: Some(true),
            voice: setup.voice,
            rate: Some(RATE),
        },
        detection: Detection::default(),
    };
    let delegate = delegates.then_some(Action::Delegate);
    for action in [configure].into_iter().chain(delegate).chain(setup.actions) {
        dialog.send(action).map_err(failed)?;
    }
    let pinned = dialog.pinned;
    live.dialog = Some(dialog);
    let live = Live {
        session: live,
        wire: wire.clone(),
        tx,
        inbox: inbox.clone(),
        resource: resource.clone(),
        muted: false,
        backend,
        delegator,
    };
    hold(&OPEN).insert(
        id.clone(),
        Open {
            inbox: inbox.clone(),
            responses: is_responses,
            pinned,
        },
    );
    let thread = |name: &str| std::thread::Builder::new().name(name.into());
    if let Err(e) = thread("live-session").spawn(move || live.run(rx)) {
        hold(&OPEN).remove(&id);
        return Err(failed(e));
    }
    let hangup = inbox.clone();
    if let Err(e) = thread("live-peer").spawn(move || peer.run(&wire, &inbox)) {
        let _ = hangup.send(Input::End("connection_lost"));
        return Err(failed(e));
    }
    Ok(json!({"session":resource,"transport":{"type":"webrtc","sdp":answer}}))
}

/// Answers `POST /v1/live/sessions/{id}/close`.
pub fn close(req: &Request) -> Response {
    let id = req
        .path
        .strip_prefix("/v1/live/sessions/")
        .and_then(|rest| rest.strip_suffix("/close"))
        .filter(|_| req.method == "POST");
    let ended = id.is_some_and(|id| {
        let open = hold(&OPEN);
        open.get(id)
            .is_some_and(|entry| entry.inbox.send(Input::End("close_requested")).is_ok())
    });
    if !ended {
        return error_response(404, "NotFoundError", "no such live session", None);
    }
    Response::json(200, &json!({"session":{"id":id}}))
}
