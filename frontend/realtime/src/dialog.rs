//! Serial conversation history, independent of microphone reads.

use crate::items::{self, Images, string};
use crate::metrics::Spans;
use crate::output::{Detection, Output, Report, Spoken};
use crate::prefill::Prompt;
use crate::protocol::{ProtoError, error_event};
use crate::vad::{self, TurnMarks};
use crate::voice::{Event as Audio, Voice};
use crate::wire::Tx;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io;
use std::mem;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Instant;
use tessera_chat::{Message, RenderOptions, ResponseEvent, ResponseParser, ToolCall};
use tessera_engine::VisualPrompt;
use tessera_tasks::Error;
use tessera_tasks::api::{Chat, Finish, Generator, Model, Params, Step, Tokens};
use tessera_tasks::api::{LiveSequence, Sink, Speech};

/// The function that hands a request to the client.
const DELEGATE: &str = "delegate";

pub(crate) enum Action {
    Configure {
        instructions: Option<String>,
        tools: Option<Vec<Value>>,
        output: Output,
        detection: Detection,
    },
    Feedback(Arc<AtomicU64>),
    Partial(String, Option<u32>),
    Resume,
    Interrupt,
    Truncate(Report),
    Transcript {
        text: String,
        respond: bool,
        marks: Option<TurnMarks>,
        transcribed: Instant,
    },
    Item {
        msg: Message,
        images: Vec<Vec<u8>>,
        event_id: Option<String>,
    },
    Ask(Option<String>),
    /// Speaks this text as the assistant.
    Say(String),
    /// Adds to the instructions.
    Instruct(String),
    /// Lets the model hand requests to the client.
    Delegate,
    Cancel(Option<String>),
}

/// Where the text of a reply comes from.
enum Source {
    /// The model, with instructions for this reply.
    Model(Option<String>),
    Given(String),
}

/// A rendered prompt, and how to read its answer.
#[derive(Default)]
struct Plan {
    prompt: String,
    ids: Vec<u32>,
    visual: Option<Arc<VisualPrompt>>,
    params: Params,
    parser: Option<ResponseParser>,
}

impl Action {
    pub fn update(v: &Value) -> Result<Self, &'static str> {
        let instructions = v
            .get("instructions")
            .filter(|x| !x.is_null())
            .map(|_| string(v, "instructions"))
            .transpose()?;
        let tools = v
            .get("tools")
            .filter(|x| !x.is_null())
            .map(|tools| {
                tools
                    .as_array()
                    .ok_or("expected a tools array")?
                    .iter()
                    .map(|tool| {
                        if tool["type"] != "function" || !tool["name"].is_string() {
                            return Err("expected a named function");
                        }
                        let mut function = tool.clone();
                        function.as_object_mut().unwrap().remove("type");
                        Ok(json!({"type":"function", "function":function}))
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        Ok(Self::Configure {
            instructions,
            tools,
            output: Output::parse(v)?,
            detection: Detection::parse(v)?,
        })
    }

    pub fn text_item(msg: Message) -> Self {
        Self::Item {
            msg,
            images: Vec::new(),
            event_id: None,
        }
    }

    pub fn parse(kind: &str, v: &Value, event_id: Option<String>) -> Result<Self, &'static str> {
        match kind {
            "conversation.item.truncate" => Ok(Self::Truncate(Report::parse(v)?)),
            "response.cancel" => Ok(Self::Cancel(
                v.get("response_id")
                    .filter(|x| !x.is_null())
                    .map(|_| string(v, "response_id"))
                    .transpose()?,
            )),
            "response.create" => {
                let r = &v["response"];
                Ok(Self::Ask(
                    r.get("instructions")
                        .filter(|x| !x.is_null())
                        .map(|_| string(r, "instructions"))
                        .transpose()?,
                ))
            }
            "conversation.item.create" => {
                let (msg, images) = items::parse(&v["item"])?;
                Ok(Self::Item {
                    msg,
                    images,
                    event_id,
                })
            }
            _ => Err("unsupported conversation event"),
        }
    }
}

type Held = (Value, usize);

enum Event {
    Input(Action),
    Step(u64, Step),
    Audio(u64, Audio),
    Lost(u64),
    Closed,
}

struct Reply {
    inbox: mpsc::Sender<Event>,
    serial: u64,
    active: Arc<AtomicBool>,
}

impl Drop for Reply {
    fn drop(&mut self) {
        if self.active.swap(false, Ordering::AcqRel) {
            let _ = self.inbox.send(Event::Lost(self.serial));
        }
    }
}

impl Reply {
    fn push(&self, step: Step) -> bool {
        if !self.active.load(Ordering::Acquire) {
            return false;
        }
        if matches!(step, Step::Done { .. } | Step::Error { .. }) {
            self.active.store(false, Ordering::Release);
        }
        self.inbox.send(Event::Step(self.serial, step)).is_ok()
    }
}

pub(crate) struct Dialog {
    pub semantic: bool,
    pub pinned: bool,
    inbox: mpsc::Sender<Event>,
    tx: Tx,
    handle: Option<std::thread::JoinHandle<()>>,
    capacity: Arc<AtomicUsize>,
    closed: Arc<AtomicBool>,
}

impl Drop for Dialog {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        let _ = self.inbox.send(Event::Closed);
        let _ = self.tx.shutdown();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Dialog {
    pub fn prepare(
        model: &Model,
        session: String,
        pin_live: bool,
    ) -> Result<impl FnOnce(Tx) -> io::Result<Self> + Send + 'static, Error> {
        let chat = model
            .chat
            .clone()
            .ok_or("a conversation needs a chat template")?;
        let generator = model
            .generator
            .clone()
            .ok_or("a conversation needs a generator")?;
        let tokens = model.tokens.clone();
        let live = if pin_live {
            generator.open_live()?
        } else {
            None
        };
        let pinned = live.is_some();
        let semantic = pinned && chat.marks_data();
        let speech = model.speech.clone();
        let context = model.info.context;
        Ok(move |tx: Tx| {
            let (inbox, rx) = mpsc::channel();
            let closed = Arc::new(AtomicBool::new(false));
            let capacity = Arc::new(AtomicUsize::new(context));
            let worker = Worker {
                live,
                speech,
                output: Output::default(),
                spoken: Vec::new(),
                spans: Spans::default(),
                feedback: Arc::default(),
                chat,
                generator,
                tokens,
                context,
                history: Vec::new(),
                images: Images::default(),
                instructions: None,
                tools: Vec::new(),
                delegates: false,
                tx: tx.clone(),
                session,
                serial: 0,
                sent: 0,
                pending: VecDeque::new(),
                inbox: inbox.clone(),
                rx,
                capacity: capacity.clone(),
                closed: closed.clone(),
            };
            let handle = std::thread::Builder::new()
                .name("realtime-reply".into())
                .spawn(move || worker.run())?;
            Ok(Self {
                semantic,
                pinned,
                inbox,
                tx,
                handle: Some(handle),
                capacity,
                closed,
            })
        })
    }

    pub fn send(&self, action: Action) -> io::Result<()> {
        self.capacity
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .map_err(|_| io::Error::other("conversation queue exceeds model context"))?;
        self.inbox
            .send(Event::Input(action))
            .map_err(|_| io::ErrorKind::BrokenPipe.into())
    }
}

struct Worker {
    live: Option<Box<dyn LiveSequence>>,
    speech: Option<Arc<dyn Speech>>,
    output: Output,
    feedback: Arc<AtomicU64>,
    spoken: Vec<Spoken>,
    spans: Spans,
    chat: Arc<dyn Chat>,
    generator: Arc<dyn Generator>,
    tokens: Arc<dyn Tokens>,
    context: usize,
    history: Vec<Message>,
    images: Images,
    instructions: Option<String>,
    tools: Vec<Value>,
    delegates: bool,
    tx: Tx,
    session: String,
    serial: u64,
    sent: u64,
    pending: VecDeque<Action>,
    inbox: mpsc::Sender<Event>,
    rx: mpsc::Receiver<Event>,
    capacity: Arc<AtomicUsize>,
    closed: Arc<AtomicBool>,
}

impl Worker {
    fn emit(&mut self, mut v: Value) -> Result<(), Error> {
        self.sent += 1;
        v["event_id"] = json!(format!("evt_{}_reply_{}", self.session, self.sent));
        self.tx.send(v)?;
        Ok(())
    }

    fn run(mut self) {
        while !self.closed.load(Ordering::Acquire) {
            let action = match self.pending.pop_front() {
                Some(a) => a,
                None => match self.rx.recv() {
                    Ok(Event::Input(a)) => a,
                    Ok(Event::Step(..) | Event::Audio(..) | Event::Lost(_)) => continue,
                    _ => break,
                },
            };
            self.capacity.fetch_add(1, Ordering::Relaxed);
            if let Err(error) = self.handle(action) {
                let err = ProtoError::server(error.to_string(), None);
                if self.emit(error_event("", &err)).is_err() {
                    let _ = self.tx.shutdown();
                    break;
                }
            }
        }
    }

    fn handle(&mut self, action: Action) -> Result<(), Error> {
        match action {
            Action::Feedback(feedback) => self.feedback = feedback,
            Action::Resume | Action::Interrupt | Action::Cancel(_) => (),
            Action::Truncate(report) => {
                self.truncate(report)?;
            }
            Action::Partial(text, epoch) => {
                let Some(live) = &mut self.live else {
                    return Ok(());
                };
                let mut prompt = Prompt {
                    chat: self.chat.as_ref(),
                    tokens: self.tokens.as_ref(),
                    history: &mut self.history,
                    images: &mut self.images,
                    instructions: self.instructions.as_deref(),
                    tools: &self.tools,
                    context: self.context,
                };
                let Some(epoch) = epoch else {
                    return prompt.stable(live.as_mut(), &text);
                };
                vad::revert(&self.feedback, epoch);
                if let Some(p) = prompt.score(live.as_mut(), &text)? {
                    vad::decide(&self.feedback, epoch, p);
                    self.history.push(Message::text("user", text));
                    self.respond(Source::Model(None), true)?;
                }
            }
            Action::Transcript {
                text,
                respond,
                marks,
                transcribed,
            } => {
                if !text.trim().is_empty() {
                    self.handle(Action::text_item(Message::text("user", text)))?;
                    if respond {
                        self.spans.commit(marks, transcribed);
                        self.respond(Source::Model(None), false)?;
                    }
                }
            }
            Action::Configure {
                instructions,
                tools,
                output,
                ..
            } => {
                self.output.apply(output);
                if instructions.is_some() {
                    self.instructions = instructions;
                }
                if let Some(tools) = tools {
                    self.tools = tools;
                }
            }
            Action::Item {
                msg,
                images,
                event_id,
            } => {
                if self.history.len() >= self.context {
                    return Err("conversation exceeds model context".into());
                }
                let tower = self.generator.as_ref();
                if let Err(e) = self.images.encode(tower, &images, self.context) {
                    let why = e.to_string();
                    let err = ProtoError::invalid("invalid_value", why, Some("item"), event_id);
                    return self.emit(error_event("", &err));
                }
                self.history.push(msg);
            }
            Action::Ask(instructions) => self.respond(Source::Model(instructions), false)?,
            Action::Say(text) => self.respond(Source::Given(text), false)?,
            Action::Instruct(text) => {
                let all = self.instructions.get_or_insert_default();
                if !all.is_empty() {
                    all.push_str("\n\n");
                }
                all.push_str(&text);
            }
            Action::Delegate => {
                self.delegates = true;
                self.tools.push(json!({"type":"function","function":{
                    "name": DELEGATE,
                    "description": "Hands the user's request to the agent that does the work. Say one short sentence in the same turn. The result comes later.",
                    "parameters": {"type":"object","properties":{}},
                }}));
            }
        }
        Ok(())
    }

    fn truncate(&mut self, report: Report) -> Result<Option<String>, Error> {
        let valid = self.spoken.iter_mut().rev().find(|s| s.item == report.item);
        let played = valid.and_then(|s| {
            s.playback
                .truncate(report.end)
                .ok()
                .map(|text| (s.history, format!("{text} [interrupted]")))
        });
        let Some((index, text)) = played else {
            let err = ProtoError::invalid(
                "invalid_truncation",
                "unknown, stale or out-of-range playback report",
                Some("audio_end_ms"),
                report.event,
            );
            self.emit(error_event("", &err))?;
            return Ok(None);
        };
        if let Some(msg) = self.history.get_mut(index) {
            msg.content = Some(text.clone());
        }
        self.emit(json!({"type":"conversation.item.truncated","item_id":report.item,"content_index":0,"audio_end_ms":report.end}))?;
        Ok(Some(text))
    }

    fn created(&mut self, id: &str) -> Result<(), Error> {
        self.emit(json!({"type":"response.created","response":{"id":id,"object":"realtime.response","status":"in_progress","output":[]}}))
    }

    fn respond(&mut self, source: Source, mut tentative: bool) -> Result<(), Error> {
        self.serial += 1;
        let id = format!("resp_{}_{}", self.session, self.serial);
        if tentative {
            self.spans.speculative();
        } else {
            self.created(&id)?;
        }
        self.spans.start();
        let result = self.answer(&id, source, &mut tentative);
        if self.closed.load(Ordering::Acquire) {
            return Ok(());
        }
        if tentative {
            self.history.pop();
            self.spans.reopened();
            self.live.as_mut().unwrap().rewind()?;
            return Ok(());
        }
        let status = match result {
            Ok(s) => s,
            Err(error) => {
                if let Some(live) = &mut self.live {
                    live.cancel()?;
                }
                self.emit(error_event(
                    "",
                    &ProtoError::server(error.to_string(), None),
                ))?;
                "failed"
            }
        };
        let metadata = self.spans.metadata(&id, status);
        self.spans = Spans::default();
        self.emit(json!({"type":"response.done","response":{"id":id,"object":"realtime.response","status":status,"metadata":metadata}}))
    }

    /// A matching final transcript commits the held reply.
    fn vote(&mut self, event: Event) -> bool {
        match event {
            Event::Input(Action::Transcript {
                text,
                respond: true,
                marks,
                transcribed,
            }) if self.history.last().and_then(|m| m.content.as_deref()) == Some(&text) => {
                self.capacity.fetch_add(1, Ordering::Relaxed);
                self.spans.commit(marks, transcribed);
                true
            }
            Event::Input(action) => {
                self.pending.push_back(action);
                false
            }
            _ => false,
        }
    }

    /// Waits for the commit of a finished held reply.
    fn settle(&mut self) -> Result<bool, Error> {
        loop {
            let event = self.rx.recv()?;
            if matches!(event, Event::Input(_) | Event::Closed) {
                return Ok(self.vote(event));
            }
        }
    }

    /// Buffers speculative events until commit.
    fn put(
        &mut self,
        held: &mut Vec<Held>,
        hold: bool,
        event: Value,
        pcm: usize,
        rate: u32,
    ) -> Result<(), Error> {
        if hold {
            held.push((event, pcm));
            return Ok(());
        }
        self.emit(event)?;
        self.spans.sent(pcm, rate);
        Ok(())
    }

    /// Starts playback and sends buffered events in order.
    fn commit(
        &mut self,
        id: &str,
        held: &mut Vec<Held>,
        staged: &mut Option<Spoken>,
        voice: Option<&Voice>,
    ) -> Result<(), Error> {
        let rate = staged.as_ref().map_or(0, |s| s.rate);
        if let Some(spoken) = staged.take() {
            self.spoken.push(spoken);
        }
        if let Some(voice) = voice {
            voice.release();
        }
        self.created(id)?;
        for (event, pcm) in held.drain(..) {
            self.emit(event)?;
            self.spans.sent(pcm, rate);
        }
        Ok(())
    }

    fn open_voice(&self, item: &str, serial: u64, hold: bool) -> Result<(Voice, Spoken), Error> {
        let speech = self.speech.as_ref().ok_or("audio needs a speech model")?;
        let cfg = self
            .output
            .config(self.generator.speech_lead_ms(), speech.default_params());
        let spoken = Spoken::new(item, self.history.len(), cfg.rate);
        let inbox = self.inbox.clone();
        let voice = Voice::open(speech.as_ref(), self.generator.clone(), cfg, move |ev| {
            inbox.send(Event::Audio(serial, ev)).is_ok()
        })?;
        if hold {
            voice.hold()?;
        }
        Ok((voice, spoken))
    }

    fn plan(&mut self, instructions: Option<String>) -> Result<Plan, Error> {
        let options = RenderOptions {
            think: Some(false),
            tools: &self.tools,
            ..Default::default()
        };
        let system = instructions.as_ref().or(self.instructions.as_ref());
        if let Some(text) = system {
            self.history.insert(0, Message::text("system", text));
        }
        let rendered = self.chat.render_multimodal(&self.history, &options);
        if system.is_some() {
            self.history.remove(0);
        }
        let (mut prompt, order) = rendered?;
        let tools = !self.tools.is_empty();
        let parser = self
            .chat
            .response()
            .cloned()
            .map(|p| p.with_tools(&self.tools));
        if tools && !parser.as_ref().is_some_and(|p| p.supports_tools()) {
            return Err("the chat model does not support tools".into());
        }
        let skip = parser.as_ref().and_then(|p| p.thinking_off(tools));
        if let Some((end, _)) = skip {
            prompt.push_str(end);
        }
        let raw = self.tokens.encode_chat(&prompt)?;
        let (ids, visual) = self.images.expand(raw, &order)?;
        if ids.len() >= self.context {
            return Err("conversation exceeds model context".into());
        }
        let params = Params {
            max_tokens: self.context - ids.len(),
            raw: parser.is_some(),
            starts_thinking: parser.as_ref().is_some_and(|p| p.starts_thinking(&prompt)),
            starts_content: parser.as_ref().is_some_and(|p| p.starts_content(&prompt)),
            thinking_budget: skip.and_then(|(_, b)| b),
            ..Default::default()
        };
        Ok(Plan {
            prompt,
            ids,
            visual,
            params,
            parser,
        })
    }

    /// Function calls of a whole answer, with ids.
    fn calls(&self, id: &str, raw: &str, plan: &Plan) -> Result<Vec<ToolCall>, Error> {
        let Some(p) = &plan.parser else {
            return Ok(Vec::new());
        };
        let starts = (
            p.starts_thinking(&plan.prompt),
            p.starts_content(&plan.prompt),
        );
        let mut calls = p.parse_in(raw, true, starts.0, starts.1, true).tool_calls;
        for (index, call) in calls.iter_mut().enumerate() {
            let name = &call.function.name;
            if !self.tools.iter().any(|t| t["function"]["name"] == *name) {
                return Err("undeclared function call".into());
            }
            call.id = Some(format!("call_{id}_{index}"));
        }
        Ok(calls)
    }

    /// Conversation context without internal Live delegation tool turns.
    fn context(&self) -> Vec<Message> {
        let mut out: Vec<Message> = Vec::new();
        for msg in &self.history {
            if msg.role == "tool" {
                continue;
            }
            if msg.role == "assistant" {
                if let Some(text) = msg.content.as_deref().filter(|t| !t.is_empty()) {
                    if let Some(prev) = out.last_mut().filter(|m| m.role == "assistant") {
                        let buf = prev.content.get_or_insert_default();
                        buf.push(' ');
                        buf.push_str(text);
                    } else {
                        out.push(Message::text("assistant", text));
                    }
                }
                continue;
            }
            out.push(msg.clone());
        }
        out
    }

    /// The event that tells the client about `call`.
    fn called(&self, id: &str, index: usize, call: &ToolCall) -> Value {
        let (name, call_id) = (&call.function.name, &call.id);
        if self.delegates && name == DELEGATE {
            return json!({"type":"response.delegated","call_id":call_id,"messages":self.context()});
        }
        json!({"type":"response.function_call_arguments.done","response_id":id,"item_id":call_id,"output_index":index,"call_id":call_id,"name":name,"arguments":call.function.arguments.to_string()})
    }

    /// Records a reply. A delegated call gets its answer now.
    fn record(&mut self, msg: Message) {
        let calls = msg.tool_calls.iter().flatten();
        let handed: Vec<_> = calls
            .filter(|c| self.delegates && c.function.name == DELEGATE)
            .map(|c| c.id.clone())
            .collect();
        self.history.push(msg);
        for id in handed {
            let mut note = Message::text("tool", "The agent has started. Its result comes later.");
            note.tool_call_id = id;
            self.history.push(note);
        }
    }

    fn answer(
        &mut self,
        id: &str,
        source: Source,
        tentative: &mut bool,
    ) -> Result<&'static str, Error> {
        let (mut plan, given) = match source {
            Source::Model(instructions) => (self.plan(instructions)?, None),
            Source::Given(text) => (Plan::default(), Some(text)),
        };
        let tools = given.is_none() && !self.tools.is_empty();
        let mut calls = Vec::new();
        let mut stream = plan.parser.as_ref().map(|p| {
            p.stream_with(
                tools,
                plan.params.starts_thinking,
                plan.params.starts_content,
            )
        });
        let serial = self.serial;
        let running = Arc::new(AtomicBool::new(true));
        let reply = Reply {
            inbox: self.inbox.clone(),
            serial,
            active: running.clone(),
        };
        let closed = self.closed.clone();
        let mut sink: Sink =
            Box::new(move |step| !closed.load(Ordering::Acquire) && reply.push(step));
        let is_given = given.is_some();
        let (ids, params) = (mem::take(&mut plan.ids), mem::take(&mut plan.params));
        let visual = plan.visual.take();
        if let Some(text) = given {
            sink(Step::Done {
                text,
                finish: Finish::Stop,
                tokens: 0,
                cached: 0,
            });
        } else if let Some(live) = &mut self.live {
            live.set_visual(ids, visual)?;
            live.generate(params, sink)?;
        } else {
            let visual = visual.as_deref().cloned();
            self.generator.generate_visual(ids, visual, params, sink)?;
        }
        let item = crate::output::reply_item(id);
        let mut voice: Option<Voice> = None;
        let mut held = Vec::new();
        let mut staged = None;
        let mut failure: Option<Error> = None;
        let mut spoken_text = String::new();
        let mut finish_status = None;
        let audio = self.output.audio.unwrap_or(self.speech.is_some());
        let mut text = String::new();
        let mut raw = String::new();
        let mut events = Vec::new();
        let status = 'turn: loop {
            let next = self.rx.recv()?;
            if *tentative && matches!(next, Event::Input(_) | Event::Closed) {
                if !self.vote(next) {
                    running.store(false, Ordering::Release);
                    if let Some(v) = voice {
                        v.cancel();
                    }
                    return Ok("cancelled");
                }
                *tentative = false;
                self.commit(id, &mut held, &mut staged, voice.as_ref())?;
                continue;
            }
            let (piece, done) = match next {
                Event::Closed => {
                    running.store(false, Ordering::Release);
                    if let Some(v) = voice {
                        v.cancel();
                    }
                    return Ok("cancelled");
                }
                Event::Input(
                    action @ (Action::Cancel(_) | Action::Interrupt | Action::Truncate(_)),
                ) => {
                    self.capacity.fetch_add(1, Ordering::Relaxed);
                    match action {
                        Action::Cancel(Some(target)) if target != id => continue,
                        Action::Truncate(report) => {
                            let current = report.item == item;
                            let Some(played) = self.truncate(report)? else {
                                continue;
                            };
                            if !current {
                                continue;
                            }
                            self.spans.interrupted();
                            spoken_text = played
                                .strip_suffix(" [interrupted]")
                                .unwrap_or(&played)
                                .to_owned();
                            text = played;
                        }
                        Action::Interrupt => {
                            self.spans.interrupted();
                            if !text.is_empty() {
                                text.push_str(" [interrupted]");
                            }
                        }
                        _ => (),
                    }
                    running.store(false, Ordering::Release);
                    if let Some(v) = &voice {
                        v.cancel();
                    }
                    if let Some(live) = &mut self.live {
                        live.cancel()?;
                    }
                    if is_given {
                        let queued = self.pending.len();
                        self.pending.retain(|a| !matches!(a, Action::Say(_)));
                        let dropped = queued - self.pending.len();
                        self.capacity.fetch_add(dropped, Ordering::Relaxed);
                    }
                    break 'turn "cancelled";
                }
                Event::Audio(n, event) if n == serial => {
                    let spoken = match staged.as_mut() {
                        Some(spoken) => spoken,
                        None => self.spoken.last_mut().unwrap(),
                    };
                    spoken.playback.observe(&event);
                    let rate = spoken.rate;
                    match event {
                        Audio::Queued => self.spans.clause(),
                        Audio::Start { text: delta, .. } => {
                            spoken_text.push_str(&delta);
                            let event = json!({"type":"response.output_audio_transcript.delta","response_id":id,"item_id":item,"output_index":0,"content_index":0,"delta":delta});
                            self.put(&mut held, *tentative, event, 0, rate)?;
                        }
                        Audio::Audio { pcm, .. } => {
                            self.spans.pcm();
                            let event = json!({"type":"response.output_audio.delta","response_id":id,"item_id":item,"output_index":0,"content_index":0,"delta":tessera_http::base64(&pcm)});
                            self.put(&mut held, *tentative, event, pcm.len(), rate)?;
                        }
                        Audio::End { .. } => self.spans.clause_done(),
                        Audio::Failed(e) => {
                            failure = Some(e.into());
                            break 'turn "failed";
                        }
                        Audio::Finished { tail } => {
                            spoken_text.push_str(&tail);
                            let Some(status) = finish_status else {
                                failure = Some("audio finished before the answer".into());
                                break 'turn "failed";
                            };
                            break 'turn status;
                        }
                    }
                    continue;
                }
                Event::Audio(..) => continue,
                Event::Input(a) => {
                    self.pending.push_back(a);
                    continue;
                }
                Event::Lost(n) if n == serial => {
                    failure = Some("generation stopped without completion".into());
                    break 'turn "failed";
                }
                Event::Lost(_) => continue,
                Event::Step(n, _) if n != serial => continue,
                Event::Step(_, Step::Token { text, .. } | Step::Text { text, .. }) => (text, None),
                Event::Step(_, Step::Done { text, finish, .. }) => (text, Some(finish)),
                Event::Step(_, Step::Error { message, .. }) => {
                    failure = Some(message.into());
                    break 'turn "failed";
                }
                Event::Step(..) => continue,
            };
            if done.is_none() {
                self.spans.token();
            }
            if tools {
                raw.push_str(&piece);
            }
            if let Some(s) = &mut stream {
                s.push(&piece, &mut events);
                if done.is_some() {
                    s.finish(&mut events);
                }
            } else {
                events.push(ResponseEvent::Content(piece));
            }
            for event in events.drain(..) {
                if let ResponseEvent::Content(delta) = event
                    && !delta.is_empty()
                {
                    text.push_str(&delta);
                    if audio {
                        if voice.is_none() {
                            match self.open_voice(&item, serial, *tentative) {
                                Ok((opened, spoken)) => {
                                    if *tentative {
                                        staged = Some(spoken);
                                    } else {
                                        self.spoken.push(spoken);
                                    }
                                    voice = Some(opened);
                                }
                                Err(e) => {
                                    failure = Some(e);
                                    break 'turn "failed";
                                }
                            }
                        }
                        if let Err(e) = voice.as_mut().unwrap().text(&delta) {
                            failure = Some(e);
                            break 'turn "failed";
                        }
                    } else {
                        let event = json!({"type":"response.output_text.delta","response_id":id,"item_id":item,"output_index":0,"content_index":0,"delta":delta});
                        self.put(&mut held, *tentative, event, 0, 0)?;
                    }
                }
            }
            if let Some(finish) = done {
                self.spans.generated();
                let status = if finish == Finish::Stop {
                    "completed"
                } else {
                    "incomplete"
                };
                if tools && finish == Finish::Stop {
                    match self.calls(id, &raw, &plan) {
                        Ok(found) => calls = found,
                        Err(e) => {
                            failure = Some(e);
                            break 'turn "failed";
                        }
                    }
                    for (index, call) in calls.iter().enumerate() {
                        let event = self.called(id, index, call);
                        self.put(&mut held, *tentative, event, 0, 0)?;
                    }
                }
                if let Some(v) = voice.as_mut() {
                    if let Err(e) = v.finish() {
                        failure = Some(e);
                        break 'turn "failed";
                    }
                    finish_status = Some(status);
                } else {
                    break 'turn status;
                }
            }
        };
        if let Some(e) = failure {
            running.store(false, Ordering::Release);
            if let Some(v) = voice {
                v.cancel();
            }
            return Err(e);
        }
        if *tentative {
            if !self.settle()? {
                running.store(false, Ordering::Release);
                if let Some(v) = voice {
                    v.cancel();
                }
                return Ok("cancelled");
            }
            *tentative = false;
            self.commit(id, &mut held, &mut staged, voice.as_ref())?;
        }
        if let Some(v) = voice {
            v.cancel();
            self.emit(json!({"type":"response.output_audio_transcript.done","response_id":id,"item_id":item,"output_index":0,"content_index":0,"transcript":spoken_text}))?;
            self.emit(json!({"type":"response.output_audio.done","response_id":id,"item_id":item,"output_index":0,"content_index":0}))?;
        } else if !text.is_empty() {
            self.emit(json!({"type":"response.output_text.done","response_id":id,"item_id":item,"output_index":0,"content_index":0,"text":text}))?;
        }
        let mut msg = Message::text("assistant", text);
        if !calls.is_empty() {
            msg.tool_calls = Some(calls);
        }
        if msg.tool_calls.is_some() || msg.content.as_ref().is_some_and(|t| !t.is_empty()) {
            self.record(msg);
        }
        Ok(status)
    }
}
