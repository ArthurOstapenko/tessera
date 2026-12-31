//! Worker execution and event streaming for delegated Live Responses.

use crate::delegate::{Backend, Outcome, RunSpec};
use crate::live::{Input, hold};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::mpsc::{self, Sender};
use std::time::{SystemTime, UNIX_EPOCH};
use tessera_chat::{FunctionCall, Message, RenderOptions, ResponseEvent, ResponseParser, ToolCall};
use tessera_engine::VisualPrompt;
use tessera_tasks::api::{Chat, Finish, Params, Step, ToolChoice};

/// Spawns one backend Responses run on a worker thread.
pub(crate) fn spawn(backend: Backend, spec: RunSpec, inbox: Sender<Input>) -> std::io::Result<()> {
    std::thread::Builder::new()
        .name("live-responses".into())
        .spawn(move || execute(backend, spec, inbox))
        .map(drop)
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn format_args(args: &Value) -> String {
    match args {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
    }
}

fn parse_args(raw: &str) -> Value {
    if raw.trim().is_empty() {
        return json!({});
    }
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Object(m)) => Value::Object(m),
        _ if raw.trim_start().starts_with('{') => tessera_chat::repair_tool_args(raw),
        _ => json!({}),
    }
}

fn snapshot(
    spec: &RunSpec,
    created_at: u64,
    status: &str,
    usage: Option<Value>,
    incomplete: Option<&str>,
    error: Option<Value>,
) -> Value {
    let mut body = json!({
        "id": spec.response_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": error,
        "incomplete_details": incomplete.map(|r| json!({"reason": r})),
        "instructions": Value::Null,
        "model": spec.config.model,
        "output": [],
        "parallel_tool_calls": spec.config.parallel_tool_calls,
        "previous_response_id": spec.previous_response_id,
        "tool_choice": spec.config.tool_choice_wire,
        "tools": [],
        "usage": usage,
    });
    if let Some(limit) = spec.config.max_output_tokens {
        body["max_output_tokens"] = json!(limit);
    }
    body
}

enum OpenPart {
    Text {
        reasoning: bool,
        id: String,
        index: usize,
        text: String,
    },
    Call {
        id: String,
        call_id: String,
        name: String,
        index: usize,
        args: String,
    },
}

struct Streamer<'a> {
    spec: &'a RunSpec,
    inbox: &'a Sender<Input>,
    seq: u64,
    items: usize,
    open: Option<OpenPart>,
    calls: Vec<ToolCall>,
    text: String,
    reasoning: String,
    suppress_call: bool,
    held_text: Vec<String>,
}

impl<'a> Streamer<'a> {
    fn new(spec: &'a RunSpec, inbox: &'a Sender<Input>) -> Self {
        Self {
            spec,
            inbox,
            seq: 0,
            items: 0,
            open: None,
            calls: Vec::new(),
            text: String::new(),
            reasoning: String::new(),
            suppress_call: false,
            held_text: Vec::new(),
        }
    }

    fn stamp(&mut self, kind: &str, mut body: Value) -> Value {
        if let Some(m) = body.as_object_mut() {
            m.insert("type".into(), json!(kind));
            m.insert("sequence_number".into(), json!(self.seq));
        }
        self.seq += 1;
        body
    }

    fn send(&mut self, kind: &str, body: Value, call: Option<ToolCall>) -> bool {
        let event = self.stamp(kind, body);
        self.inbox
            .send(Input::BackendEvent {
                run_id: self.spec.run_id,
                event,
                call,
            })
            .is_ok()
    }

    fn finish_done(&mut self, kind: &str, response: Value, outcome: Outcome) {
        let event = self.stamp(kind, json!({"response": response}));
        let _ = self.inbox.send(Input::BackendDone {
            run_id: self.spec.run_id,
            event,
            outcome,
        });
    }

    fn close_open(&mut self) -> bool {
        let Some(open) = self.open.take() else {
            return true;
        };
        match open {
            OpenPart::Text {
                reasoning,
                id,
                index,
                text,
            } => {
                let (ev_done, part) = if reasoning {
                    self.reasoning.push_str(&text);
                    (
                        "response.reasoning_text.done",
                        json!({"type": "reasoning_text", "text": text}),
                    )
                } else {
                    self.text.push_str(&text);
                    (
                        "response.output_text.done",
                        json!({"type": "output_text", "text": text, "annotations": []}),
                    )
                };
                let mut done =
                    json!({"item_id": id, "output_index": index, "content_index": 0, "text": text});
                if !reasoning {
                    done["logprobs"] = json!([]);
                }
                if !self.send(ev_done, done, None) {
                    return false;
                }
                let pd =
                    json!({"item_id": id, "output_index": index, "content_index": 0, "part": part});
                if !self.send("response.content_part.done", pd, None) {
                    return false;
                }
                let item = if reasoning {
                    json!({"id": id, "type": "reasoning", "status": "completed", "summary": [], "content": [part]})
                } else {
                    json!({"id": id, "type": "message", "status": "completed", "role": "assistant", "content": [part]})
                };
                self.items += 1;
                self.send(
                    "response.output_item.done",
                    json!({"output_index": index, "item": item}),
                    None,
                )
            }
            OpenPart::Call {
                id,
                call_id,
                name,
                index,
                args,
            } => {
                let done = json!({"item_id": id, "output_index": index, "arguments": args});
                if !self.send("response.function_call_arguments.done", done, None) {
                    return false;
                }
                let item = json!({
                    "id": id, "type": "function_call", "status": "completed",
                    "call_id": call_id, "name": name, "arguments": args,
                });
                let tc = ToolCall {
                    id: Some(call_id),
                    kind: "function".into(),
                    function: FunctionCall {
                        name,
                        arguments: parse_args(&args),
                    },
                };
                self.calls.push(tc.clone());
                self.items += 1;
                self.send(
                    "response.output_item.done",
                    json!({"output_index": index, "item": item}),
                    Some(tc),
                )
            }
        }
    }

    fn push_text(&mut self, reasoning: bool, delta: &str) -> bool {
        if delta.is_empty() {
            return true;
        }
        let same =
            matches!(&self.open, Some(OpenPart::Text { reasoning: r, .. }) if *r == reasoning);
        if !same {
            if !self.close_open() {
                return false;
            }
            let index = self.items;
            let prefix = if reasoning { "rs" } else { "msg" };
            let id = format!("{prefix}_{}_{}", self.spec.response_id, index);
            let (item, part) = if reasoning {
                (
                    json!({"id": id, "type": "reasoning", "status": "in_progress", "summary": [], "content": []}),
                    json!({"type": "reasoning_text", "text": ""}),
                )
            } else {
                (
                    json!({"id": id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}),
                    json!({"type": "output_text", "text": "", "annotations": []}),
                )
            };
            if !self.send(
                "response.output_item.added",
                json!({"output_index": index, "item": item}),
                None,
            ) || !self.send(
                "response.content_part.added",
                json!({"item_id": id, "output_index": index, "content_index": 0, "part": part}),
                None,
            ) {
                return false;
            }
            self.open = Some(OpenPart::Text {
                reasoning,
                id,
                index,
                text: String::new(),
            });
        }
        let Some(OpenPart::Text {
            id, index, text, ..
        }) = self.open.as_mut()
        else {
            return true;
        };
        text.push_str(delta);
        let (id, index) = (id.clone(), *index);
        let ev = if reasoning {
            "response.reasoning_text.delta"
        } else {
            "response.output_text.delta"
        };
        let mut chunk =
            json!({"item_id": id, "output_index": index, "content_index": 0, "delta": delta});
        if !reasoning {
            chunk["logprobs"] = json!([]);
        }
        self.send(ev, chunk, None)
    }

    fn open_call(&mut self, call_id: String, name: String) -> bool {
        if !self.close_open() {
            return false;
        }
        let index = self.items;
        let id = format!("fc_{}_{}", self.spec.response_id, index);
        let item = json!({
            "id": id, "type": "function_call", "status": "in_progress",
            "call_id": call_id, "name": name, "arguments": "",
        });
        if !self.send(
            "response.output_item.added",
            json!({"output_index": index, "item": item}),
            None,
        ) {
            return false;
        }
        self.open = Some(OpenPart::Call {
            id,
            call_id,
            name,
            index,
            args: String::new(),
        });
        true
    }

    fn push_args(&mut self, delta: &str) -> bool {
        if delta.is_empty() {
            return true;
        }
        let Some(OpenPart::Call {
            id, index, args, ..
        }) = self.open.as_mut()
        else {
            return true;
        };
        args.push_str(delta);
        let (id, index) = (id.clone(), *index);
        self.send(
            "response.function_call_arguments.delta",
            json!({"item_id": id, "output_index": index, "delta": delta}),
            None,
        )
    }

    fn check_name(&self, name: &str) -> Result<(), String> {
        let cfg = &self.spec.config;
        if !cfg.tool_names.iter().any(|t| t == name) {
            return Err(format!("model called undeclared tool `{name}`"));
        }
        if let ToolChoice::Function(want) = &cfg.tool_choice
            && want != name
        {
            return Err(format!("model called `{name}` instead of `{want}`"));
        }
        Ok(())
    }

    /// True to drop a refused call after the forced one.
    fn drop_call(&self, forced: bool, seen: usize, name: &str) -> Result<bool, String> {
        match self.check_name(name) {
            Ok(()) => Ok(false),
            Err(_) if forced && seen > 0 => Ok(true),
            Err(e) => Err(e),
        }
    }

    fn flush_held(&mut self) -> bool {
        for chunk in std::mem::take(&mut self.held_text) {
            if !self.push_text(false, &chunk) {
                return false;
            }
        }
        true
    }

    fn handle(&mut self, ev: ResponseEvent) -> Result<bool, String> {
        let cfg = &self.spec.config;
        let forced = cfg.tool_choice != ToolChoice::Auto;
        let seen = self.calls.len() + usize::from(matches!(self.open, Some(OpenPart::Call { .. })));
        match ev {
            ResponseEvent::Reasoning(s) => Ok(self.push_text(true, &s)),
            ResponseEvent::Content(s) | ResponseEvent::Commentary(s) => {
                if forced && seen == 0 {
                    self.held_text.push(s);
                    return Ok(true);
                }
                Ok(self.push_text(false, &s))
            }
            ResponseEvent::ToolCall(tc) => {
                if (!cfg.parallel_tool_calls && seen > 0)
                    || self.drop_call(forced, seen, &tc.function.name)?
                {
                    return Ok(true);
                }
                if seen == 0 && !self.flush_held() {
                    return Ok(false);
                }
                let cid = tc
                    .id
                    .unwrap_or_else(|| format!("call_{}_{seen}", self.spec.response_id));
                let args = format_args(&tc.function.arguments);
                if !self.open_call(cid, tc.function.name) || !self.push_args(&args) {
                    return Ok(false);
                }
                Ok(self.close_open())
            }
            ResponseEvent::ToolCallStart { id, name, .. } => {
                if (!cfg.parallel_tool_calls && seen > 0) || self.drop_call(forced, seen, &name)? {
                    self.suppress_call = true;
                    return Ok(true);
                }
                if seen == 0 && !self.flush_held() {
                    return Ok(false);
                }
                self.suppress_call = false;
                let cid = id.unwrap_or_else(|| format!("call_{}_{seen}", self.spec.response_id));
                Ok(self.open_call(cid, name))
            }
            ResponseEvent::ToolCallArgs(raw) => Ok(self.suppress_call || self.push_args(&raw)),
            ResponseEvent::ToolCallEnd => {
                Ok(std::mem::replace(&mut self.suppress_call, false) || self.close_open())
            }
        }
    }
}

fn build_messages(instructions: Option<&str>, messages: &[Message]) -> Vec<Message> {
    let mut sys = Vec::new();
    if let Some(text) = instructions.filter(|s| !s.is_empty()) {
        sys.push(text);
    }
    let mut rest = Vec::with_capacity(messages.len());
    for msg in messages {
        if msg.role == "system" {
            if let Some(text) = msg.content.as_deref().filter(|s| !s.is_empty()) {
                sys.push(text);
            }
        } else {
            rest.push(msg.clone());
        }
    }
    if !sys.is_empty() {
        rest.insert(0, Message::text("system", sys.join("\n\n")));
    }
    rest
}

fn prefix_for(
    chat: &dyn Chat,
    parser: Option<&ResponseParser>,
    prompt: &mut String,
    choice: &ToolChoice,
    guides: bool,
) -> Result<(bool, bool, String, ToolChoice), String> {
    let mut thinking = parser.is_some_and(|p| p.starts_thinking(prompt));
    let content = !thinking && parser.is_some_and(|p| p.starts_content(prompt));
    if *choice == ToolChoice::Auto || guides {
        return Ok((thinking, content, String::new(), choice.clone()));
    }
    let name = match choice {
        ToolChoice::Function(n) => Some(n.as_str()),
        ToolChoice::Required | ToolChoice::Auto => None,
    };
    let cannot = || "this model cannot force a tool call".to_owned();
    let open = parser
        .and_then(|p| p.call_prefix_for(name, thinking, content))
        .ok_or_else(cannot)?;
    let shown = match (name, parser) {
        (Some(n), Some(p)) => {
            let data = chat.data(n).map_err(|e| e.to_string())?;
            p.call_prefix_for(Some(&data), thinking, content)
                .ok_or_else(cannot)?
        }
        _ => open.clone(),
    };
    if thinking {
        let close = parser
            .and_then(|p| p.markers().think_close.into_iter().next())
            .ok_or_else(cannot)?;
        if parser.is_some_and(ResponseParser::has_framed_content) {
            prompt.push_str(close);
        } else {
            prompt.push_str(&format!("\n{close}\n\n"));
        }
        thinking = false;
    }
    prompt.push_str(&shown);
    Ok((thinking, content, open, ToolChoice::Auto))
}

struct Prepared {
    ids: Vec<u32>,
    visual: Option<Arc<VisualPrompt>>,
    params: Params,
    parser: Option<ResponseParser>,
    tools_on: bool,
    thinking: bool,
    content: bool,
    forced_prefix: String,
}

fn prepare(backend: &Backend, spec: &RunSpec) -> Result<Prepared, String> {
    let cfg = &spec.config;
    let active_tools: &[Value] = if cfg.allow_tools {
        &cfg.tools_template
    } else {
        &[]
    };
    let parser = backend.chat.response().cloned();
    if !active_tools.is_empty() && parser.as_ref().is_none_or(|p| !p.supports_tools()) {
        return Err("this model does not support tool calling".into());
    }
    let parser = parser.map(|p| p.with_tools(active_tools));
    let (think, effort) =
        tessera_chat::choose_effort(None, None, backend.default_effort.as_deref());
    let mut msgs = build_messages(cfg.instructions.as_deref(), &spec.context.messages);
    if let Some(recall) = &backend.recall {
        recall.augment_messages(&mut msgs);
    }
    let options = RenderOptions {
        think,
        clear_thinking: None,
        reasoning_effort: effort,
        tools: active_tools,
    };
    let (mut rendered, order) = backend
        .chat
        .render_multimodal(&msgs, &options)
        .map_err(|e| e.to_string())?;
    let tools_on = !active_tools.is_empty();
    let mut thinking_budget = backend.default_thinking_budget;
    if think == Some(false)
        && cfg.tool_choice == ToolChoice::Auto
        && let Some((end, budget)) = parser.as_ref().and_then(|p| p.thinking_off(tools_on))
    {
        rendered.push_str(end);
        thinking_budget = budget;
    }
    let guides = backend.generator.supports_guides();
    let (thinking, content, forced_prefix, guide_choice) = prefix_for(
        backend.chat.as_ref(),
        parser.as_ref(),
        &mut rendered,
        &cfg.tool_choice,
        guides,
    )?;
    let ids = backend
        .tokens
        .encode_chat(&rendered)
        .map_err(|e| e.to_string())?;
    let mut images = hold(&spec.context.images);
    let (ids, visual) = images
        .encode(
            backend.generator.as_ref(),
            &spec.context.fresh,
            backend.context,
        )
        .and_then(|()| images.expand(ids, &order))
        .map_err(|e| e.to_string())?;
    if ids.is_empty() {
        return Err("the prompt is empty".into());
    }
    if ids.len() >= backend.context {
        return Err("delegated conversation exceeds model context".into());
    }
    let room = backend.context - ids.len();
    let max_tokens = cfg.max_output_tokens.map_or(room, |n| n.min(room));
    let sampling = backend
        .default_sampling
        .resolve(None, None, None, None, None, None)
        .unwrap_or_default();
    let params = Params {
        max_tokens,
        raw: parser.is_some(),
        sampling,
        starts_thinking: thinking,
        starts_content: content,
        tool_choice: guide_choice,
        tools: if cfg.allow_tools {
            cfg.tool_specs.clone()
        } else {
            Vec::new()
        },
        parallel_tool_calls: cfg.parallel_tool_calls,
        thinking_budget,
        cancel: Some(spec.cancel.clone()),
        ..Params::default()
    };
    Ok(Prepared {
        ids,
        visual,
        params,
        parser,
        tools_on,
        thinking,
        content,
        forced_prefix,
    })
}

fn execute(backend: Backend, spec: RunSpec, inbox: Sender<Input>) {
    let created_at = unix_secs();
    let mut streamer = Streamer::new(&spec, &inbox);
    let fail = |s: &mut Streamer<'_>, msg: String| {
        let err = Some(json!({"code": "server_error", "message": msg}));
        let body = snapshot(&spec, created_at, "failed", None, None, err);
        s.finish_done("response.failed", body, Outcome::Failed);
    };
    let initial = snapshot(&spec, created_at, "in_progress", None, None, None);
    if !streamer.send("response.created", json!({"response": initial}), None)
        || !streamer.send("response.in_progress", json!({"response": initial}), None)
    {
        return;
    }
    let prep = match prepare(&backend, &spec) {
        Ok(p) => p,
        Err(msg) => {
            fail(&mut streamer, msg);
            return;
        }
    };
    let input_tokens = prep.ids.len();
    let (tx, rx) = mpsc::channel();
    let cancel = spec.cancel.clone();
    let sink = Box::new(move |step: Step| !cancel.is_set() && tx.send(step).is_ok());
    let visual = prep.visual.map(Arc::unwrap_or_clone);
    let (ids, params) = (prep.ids, prep.params);
    if let Err(e) = backend.generator.generate_visual(ids, visual, params, sink) {
        fail(&mut streamer, e.to_string());
        return;
    }
    let mut stream = prep
        .parser
        .as_ref()
        .map(|p| p.stream_with(prep.tools_on, prep.thinking, prep.content));
    let mut events = Vec::new();
    if !prep.forced_prefix.is_empty()
        && let Some(s) = &mut stream
    {
        s.push(&prep.forced_prefix, &mut events);
    }
    for step in rx {
        if spec.cancel.is_set() {
            return;
        }
        let (piece, done) = match step {
            Step::Token { text, .. } | Step::Text { text, .. } => (text, None),
            Step::Done {
                text,
                finish,
                tokens,
                cached,
            } => (text, Some((finish, tokens, cached))),
            Step::Error { message, .. } => {
                fail(&mut streamer, message);
                return;
            }
            Step::Logprob(_) | Step::PromptLogprobs(_) | Step::Spec(_) | Step::Stopped(_) => {
                continue;
            }
        };
        if let Some(s) = &mut stream {
            s.push(&piece, &mut events);
            if let Some((finish, ..)) = done {
                s.finish_with(finish == Finish::Stop, &mut events);
            }
        } else if !piece.is_empty() {
            events.push(ResponseEvent::Content(piece));
        }
        for ev in events.drain(..) {
            match streamer.handle(ev) {
                Ok(true) => {}
                Ok(false) => return,
                Err(msg) => {
                    fail(&mut streamer, msg);
                    return;
                }
            }
        }
        if let Some((finish, tokens, cached)) = done {
            if !streamer.close_open() {
                return;
            }
            // A cut answer may lack the forced call.
            let cut = finish == Finish::Length;
            if spec.config.tool_choice != ToolChoice::Auto && streamer.calls.is_empty() && !cut {
                let msg = match &spec.config.tool_choice {
                    ToolChoice::Function(n) => format!("model did not call required tool `{n}`"),
                    _ => "model did not produce the required tool call".into(),
                };
                fail(&mut streamer, msg);
                return;
            }
            let (status, incomplete, done_ev) = match finish {
                Finish::Stop => ("completed", None, "response.completed"),
                Finish::Length => (
                    "incomplete",
                    Some("max_output_tokens"),
                    "response.incomplete",
                ),
            };
            let usage = Some(json!({
                "input_tokens": input_tokens,
                "input_tokens_details": {"cached_tokens": cached},
                "output_tokens": tokens,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": input_tokens + tokens,
            }));
            let body = snapshot(&spec, created_at, status, usage, incomplete, None);
            let outcome = Outcome::Finished {
                text: std::mem::take(&mut streamer.text),
                reasoning: std::mem::take(&mut streamer.reasoning),
                calls: std::mem::take(&mut streamer.calls),
            };
            streamer.finish_done(done_ev, body, outcome);
            return;
        }
    }
    if !spec.cancel.is_set() {
        fail(
            &mut streamer,
            "generation stopped without completion".into(),
        );
    }
}
