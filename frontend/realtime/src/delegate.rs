//! Responses delegation config and state machine for Live sessions.

use crate::items::{self, Images, Item};
use crate::live::hold;
use serde_json::{Map, Value, json};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tessera_chat::{Message, ToolCall};
use tessera_engine::Cancel;
use tessera_tasks::api::{
    Chat, Generator, Model, Recall, SamplingDefaults, Tokens, ToolChoice, ToolSpec,
};

/// Rejection from parsing or handling a Responses command.
#[derive(Debug)]
pub(crate) struct Reject {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
    pub param: Option<&'static str>,
}

impl Reject {
    fn bad(code: &'static str, message: impl Into<String>, param: Option<&'static str>) -> Self {
        Self {
            status: 400,
            code,
            message: message.into(),
            param,
        }
    }

    fn not_found(model: &str, param: &'static str) -> Self {
        Self {
            status: 404,
            code: "model_not_found",
            message: format!("The model `{model}` does not exist."),
            param: Some(param),
        }
    }

    fn immutable(message: impl Into<String>, param: Option<&'static str>) -> Self {
        Self::bad("immutable_field_update", message, param)
    }
}

/// Model handles captured for delegated Responses work.
#[derive(Clone)]
pub(crate) struct Backend {
    info_name: String,
    llm_companion: Option<String>,
    pub context: usize,
    pub tokens: Arc<dyn Tokens>,
    pub chat: Arc<dyn Chat>,
    pub generator: Arc<dyn Generator>,
    pub default_sampling: SamplingDefaults,
    pub default_effort: Option<String>,
    pub default_thinking_budget: Option<u32>,
    pub recall: Option<Arc<dyn Recall>>,
}

impl Backend {
    pub fn from_model(model: &Model, chat: Arc<dyn Chat>, generator: Arc<dyn Generator>) -> Self {
        Self {
            info_name: model.info.name.clone(),
            llm_companion: model.llm_companion(),
            context: model.info.context,
            tokens: model.tokens.clone(),
            chat,
            generator,
            default_sampling: model.default_sampling,
            default_effort: model.default_effort.clone(),
            default_thinking_budget: model.default_thinking_budget,
            recall: model.recall.clone(),
        }
    }

    pub fn accepts_llm(&self, id: &str) -> bool {
        id == self.info_name || self.llm_companion.as_deref() == Some(id)
    }
}

/// Validated `delegation.responses` settings.
#[derive(Clone, Debug)]
pub(crate) struct ResponsesConfig {
    pub model: String,
    pub instructions: Option<String>,
    pub tools_wire: Vec<Value>,
    pub tools_template: Vec<Value>,
    pub tool_specs: Vec<ToolSpec>,
    pub tool_names: Vec<String>,
    pub allow_tools: bool,
    pub tool_choice: ToolChoice,
    pub tool_choice_wire: Value,
    pub parallel_tool_calls: bool,
    pub max_output_tokens: Option<usize>,
}

const P_RESP: &str = "session.delegation.responses";
const P_MODEL: &str = "session.delegation.responses.model";
const P_INSTR: &str = "session.delegation.responses.instructions";
const P_TOOLS: &str = "session.delegation.responses.tools";
const P_CHOICE: &str = "session.delegation.responses.tool_choice";
const P_PARALLEL: &str = "session.delegation.responses.parallel_tool_calls";
const P_MAX: &str = "session.delegation.responses.max_output_tokens";
const P_AUDIO: &str = "session.delegation.responses.include_input_audio";

#[derive(Default)]
struct ParsedTools {
    wire: Vec<Value>,
    template: Vec<Value>,
    specs: Vec<ToolSpec>,
    names: Vec<String>,
}

fn parse_tools(raw: &Value) -> Result<ParsedTools, Reject> {
    let mut out = ParsedTools::default();
    if raw.is_null() {
        return Ok(out);
    }
    let Some(items) = raw.as_array() else {
        return Err(Reject::bad(
            "invalid_value",
            "expected a tools array",
            Some(P_TOOLS),
        ));
    };
    for item in items {
        let Some(obj) = item.as_object() else {
            return Err(Reject::bad(
                "invalid_value",
                "tool must be an object",
                Some(P_TOOLS),
            ));
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if kind != "function" {
            let msg = format!("unsupported tool type `{kind}`: only function tools are supported");
            return Err(Reject::bad("invalid_value", msg, Some(P_TOOLS)));
        }
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                Reject::bad(
                    "invalid_value",
                    "function tool requires non-empty `name`",
                    Some(P_TOOLS),
                )
            })?;
        let mut func = Map::from_iter([("name".into(), Value::String(name.to_owned()))]);
        let mut wire = Map::from_iter([
            ("type".into(), json!("function")),
            ("name".into(), Value::String(name.to_owned())),
        ]);
        if let Some(desc) = obj.get("description").filter(|v| !v.is_null()) {
            let s = desc.as_str().ok_or_else(|| {
                Reject::bad(
                    "invalid_value",
                    "tool description must be a string",
                    Some(P_TOOLS),
                )
            })?;
            func.insert("description".into(), Value::String(s.to_owned()));
            wire.insert("description".into(), Value::String(s.to_owned()));
        }
        let parameters = match obj.get("parameters") {
            None | Some(Value::Null) => None,
            Some(v) if v.is_object() => {
                func.insert("parameters".into(), v.clone());
                wire.insert("parameters".into(), v.clone());
                Some(v.clone())
            }
            Some(_) => {
                return Err(Reject::bad(
                    "invalid_value",
                    "tool parameters must be an object",
                    Some(P_TOOLS),
                ));
            }
        };
        let strict = match obj.get("strict") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => {
                wire.insert("strict".into(), Value::Bool(*b));
                *b
            }
            Some(_) => {
                return Err(Reject::bad(
                    "invalid_value",
                    "tool strict must be a boolean",
                    Some(P_TOOLS),
                ));
            }
        };
        out.specs.push(ToolSpec {
            name: name.to_owned(),
            parameters,
            strict,
        });
        out.template
            .push(json!({"type": "function", "function": Value::Object(func)}));
        out.wire.push(Value::Object(wire));
        out.names.push(name.to_owned());
    }
    Ok(out)
}

fn parse_choice(raw: &Value, names: &[String]) -> Result<(bool, ToolChoice, Value), Reject> {
    if raw.is_null() {
        return Ok((true, ToolChoice::Auto, json!("auto")));
    }
    if let Some(mode) = raw.as_str() {
        return match mode {
            "auto" => Ok((true, ToolChoice::Auto, json!("auto"))),
            "none" => Ok((false, ToolChoice::Auto, json!("none"))),
            "required" if names.is_empty() => Err(Reject::bad(
                "invalid_value",
                "`tool_choice` \"required\" needs at least one tool",
                Some(P_CHOICE),
            )),
            "required" => Ok((true, ToolChoice::Required, json!("required"))),
            _ => Err(Reject::bad(
                "invalid_value",
                "only \"auto\", \"none\", \"required\", or a function tool_choice is supported",
                Some(P_CHOICE),
            )),
        };
    }
    let Some(obj) = raw.as_object() else {
        return Err(Reject::bad(
            "invalid_value",
            "`tool_choice` must be a string or function object",
            Some(P_CHOICE),
        ));
    };
    let kind = obj.get("type").and_then(Value::as_str);
    let name = obj.get("name").and_then(Value::as_str);
    let extra = obj.keys().any(|k| k != "type" && k != "name");
    if kind != Some("function") || name.is_none_or(|n| n.trim().is_empty()) || extra {
        return Err(Reject::bad(
            "invalid_value",
            "only \"auto\", \"none\", \"required\", or `{\"type\":\"function\",\"name\":...}` is supported",
            Some(P_CHOICE),
        ));
    }
    let name = name.unwrap();
    if !names.iter().any(|t| t == name) {
        return Err(Reject::bad(
            "invalid_value",
            format!("tool `{name}` is not in `tools`"),
            Some(P_CHOICE),
        ));
    }
    Ok((true, ToolChoice::Function(name.to_owned()), raw.clone()))
}

fn opt_text(v: &Value, param: &'static str) -> Result<Option<String>, Reject> {
    match v {
        Value::Null => Ok(None),
        Value::String(s) => Ok(Some(s.clone())),
        _ => Err(Reject::bad(
            "invalid_value",
            "expected a string",
            Some(param),
        )),
    }
}

fn opt_bool(v: &Value, default: bool, param: &'static str) -> Result<bool, Reject> {
    match v {
        Value::Null => Ok(default),
        Value::Bool(b) => Ok(*b),
        _ => Err(Reject::bad(
            "invalid_value",
            "expected a boolean",
            Some(param),
        )),
    }
}

fn opt_limit(v: &Value) -> Result<Option<usize>, Reject> {
    match v {
        Value::Null => Ok(None),
        Value::Number(n) => {
            let n = n
                .as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .filter(|&x| x >= 16)
                .ok_or_else(|| {
                    Reject::bad(
                        "invalid_value",
                        "max_output_tokens must be at least 16",
                        Some(P_MAX),
                    )
                })?;
            Ok(Some(n))
        }
        _ => Err(Reject::bad(
            "invalid_value",
            "max_output_tokens must be an integer",
            Some(P_MAX),
        )),
    }
}

impl ResponsesConfig {
    pub fn parse(raw: &Value, accepts: impl Fn(&str) -> bool) -> Result<Self, Reject> {
        let Some(obj) = raw.as_object() else {
            return Err(Reject::bad(
                "invalid_value",
                "expected a responses configuration object",
                Some(P_RESP),
            ));
        };
        if let Some(v) = obj.get("include_input_audio")
            && opt_bool(v, false, P_AUDIO)?
        {
            return Err(Reject::bad(
                "invalid_value",
                "include_input_audio is not supported",
                Some(P_AUDIO),
            ));
        }
        let model = obj
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| Reject::bad("invalid_value", "expected a model name", Some(P_MODEL)))?;
        if !accepts(model) {
            return Err(Reject::not_found(model, P_MODEL));
        }
        let instructions = match obj.get("instructions") {
            Some(v) => opt_text(v, P_INSTR)?,
            None => None,
        };
        let tools = match obj.get("tools") {
            Some(v) => parse_tools(v)?,
            None => ParsedTools::default(),
        };
        let choice_raw = obj.get("tool_choice").unwrap_or(&Value::Null);
        let (allow_tools, tool_choice, tool_choice_wire) = parse_choice(choice_raw, &tools.names)?;
        let parallel_tool_calls = match obj.get("parallel_tool_calls") {
            Some(v) => opt_bool(v, true, P_PARALLEL)?,
            None => true,
        };
        let max_output_tokens = match obj.get("max_output_tokens") {
            Some(v) => opt_limit(v)?,
            None => None,
        };
        Ok(Self {
            model: model.to_owned(),
            instructions,
            tools_wire: tools.wire,
            tools_template: tools.template,
            tool_specs: tools.specs,
            tool_names: tools.names,
            allow_tools,
            tool_choice,
            tool_choice_wire,
            parallel_tool_calls,
            max_output_tokens,
        })
    }

    pub fn apply_update(
        &self,
        patch: &Value,
        accepts: impl Fn(&str) -> bool,
    ) -> Result<Self, Reject> {
        let Some(obj) = patch.as_object() else {
            return Err(Reject::bad(
                "invalid_value",
                "expected a responses configuration object",
                Some(P_RESP),
            ));
        };
        if obj.contains_key("include_input_audio") {
            return Err(Reject::immutable(
                "include_input_audio cannot be changed after startup",
                Some(P_AUDIO),
            ));
        }
        let mut next = self.clone();
        if let Some(v) = obj.get("model") {
            let model = v.as_str().filter(|s| !s.trim().is_empty()).ok_or_else(|| {
                Reject::bad("invalid_value", "expected a model name", Some(P_MODEL))
            })?;
            if !accepts(model) {
                return Err(Reject::not_found(model, P_MODEL));
            }
            next.model = model.to_owned();
        }
        if let Some(v) = obj.get("instructions") {
            next.instructions = opt_text(v, P_INSTR)?;
        }
        let tools_changed = obj.contains_key("tools");
        if let Some(v) = obj.get("tools") {
            let tools = parse_tools(v)?;
            next.tools_wire = tools.wire;
            next.tools_template = tools.template;
            next.tool_specs = tools.specs;
            next.tool_names = tools.names;
        }
        if let Some(v) = obj.get("tool_choice") {
            (next.allow_tools, next.tool_choice, next.tool_choice_wire) =
                parse_choice(v, &next.tool_names)?;
        } else if tools_changed {
            let raw = next.tool_choice_wire.clone();
            (next.allow_tools, next.tool_choice, next.tool_choice_wire) =
                parse_choice(&raw, &next.tool_names)?;
        }
        if let Some(v) = obj.get("parallel_tool_calls") {
            next.parallel_tool_calls = opt_bool(v, true, P_PARALLEL)?;
        }
        if let Some(v) = obj.get("max_output_tokens") {
            next.max_output_tokens = opt_limit(v)?;
        }
        Ok(next)
    }

    pub fn to_json(&self) -> Value {
        let mut inner = Map::from_iter([
            ("model".into(), json!(self.model)),
            ("instructions".into(), json!(self.instructions)),
            ("tools".into(), json!(self.tools_wire)),
            ("tool_choice".into(), self.tool_choice_wire.clone()),
            (
                "parallel_tool_calls".into(),
                json!(self.parallel_tool_calls),
            ),
        ]);
        if let Some(limit) = self.max_output_tokens {
            inner.insert("max_output_tokens".into(), json!(limit));
        }
        json!({"type": "responses", "responses": Value::Object(inner)})
    }
}

/// Validates `session.update` against current delegation settings.
pub(crate) fn parse_update(
    session: &Value,
    current: Option<&ResponsesConfig>,
    accepts: impl Fn(&str) -> bool,
) -> Result<Option<ResponsesConfig>, Reject> {
    let Some(obj) = session.as_object() else {
        return Err(Reject::bad(
            "invalid_value",
            "expected a session object",
            Some("session"),
        ));
    };
    if let Some(key) = obj.keys().find(|k| k.as_str() != "delegation") {
        return Err(Reject::immutable(
            format!("`session.{key}` cannot be updated"),
            Some("session"),
        ));
    }
    let Some(current) = current else {
        return Err(Reject::immutable(
            "start a new session to change its configuration",
            None,
        ));
    };
    let Some(delegation) = obj.get("delegation") else {
        return Ok(None);
    };
    if delegation.is_null() {
        return Err(Reject::immutable(
            "cannot change delegation mode after startup",
            Some("session.delegation"),
        ));
    }
    let Some(del_obj) = delegation.as_object() else {
        return Err(Reject::bad(
            "invalid_value",
            "expected a delegation object",
            Some("session.delegation"),
        ));
    };
    if let Some(key) = del_obj
        .keys()
        .find(|k| k.as_str() != "type" && k.as_str() != "responses")
    {
        return Err(Reject::immutable(
            format!("`session.delegation.{key}` cannot be updated"),
            Some("session.delegation"),
        ));
    }
    if let Some(kind) = del_obj.get("type")
        && kind.as_str() != Some("responses")
    {
        return Err(Reject::immutable(
            "cannot change delegation mode after startup",
            Some("session.delegation.type"),
        ));
    }
    match del_obj.get("responses") {
        None => Ok(None),
        Some(patch) => Ok(Some(current.apply_update(patch, accepts)?)),
    }
}

/// Terminal result of one backend Responses run.
pub(crate) enum Outcome {
    Finished {
        text: String,
        reasoning: String,
        calls: Vec<ToolCall>,
    },
    Failed,
}

/// Messages for the backend, and their images in order.
#[derive(Default)]
pub(crate) struct Context {
    pub messages: Vec<Message>,
    /// Images the next run encodes.
    pub fresh: Vec<Vec<u8>>,
    pub images: Arc<Mutex<Images>>,
}

impl Context {
    fn add(&mut self, items: impl Iterator<Item = Item>) {
        for (msg, mut images) in items {
            self.messages.push(msg);
            self.fresh.append(&mut images);
        }
    }

    /// Takes the fresh images into the context of one run.
    fn hand(&mut self) -> Self {
        Self {
            messages: self.messages.clone(),
            fresh: std::mem::take(&mut self.fresh),
            images: self.images.clone(),
        }
    }
}

/// Spec for one backend Responses worker thread.
pub(crate) struct RunSpec {
    pub run_id: u64,
    pub response_id: String,
    pub previous_response_id: Option<String>,
    pub config: ResponsesConfig,
    pub context: Context,
    pub cancel: Cancel,
}

/// Actions the state machine asks `Live` to execute.
#[derive(Default)]
pub(crate) struct Effects {
    pub emit: Vec<Value>,
    pub run: Option<RunSpec>,
    pub speak: Option<String>,
}

struct PendingCall {
    call_id: String,
    output: Option<Item>,
}

struct Active {
    delegation_id: Option<String>,
    run_id: u64,
    response_id: String,
    context: Context,
    in_flight: bool,
    cancel: Cancel,
    calls: Vec<PendingCall>,
    extra: Vec<Item>,
    continue_after: Option<Option<String>>,
}

struct Queued {
    delegation_id: String,
    offset_ms: u64,
    messages: Vec<Message>,
}

/// Explicit state machine for one Live session's Responses backend.
pub(crate) struct Delegator {
    config: ResponsesConfig,
    session_id: String,
    seq: u64,
    active: Option<Active>,
    queued: VecDeque<Queued>,
    staged: Vec<Item>,
    /// The latest delegation, or the latest finished conversation.
    last_context: Context,
    last_response: Option<String>,
}

fn wrap_event(delegation_id: Option<&str>, event: Value) -> Value {
    let mut env = json!({"type": "response.event", "event": event});
    if let Some(id) = delegation_id {
        env["delegation_id"] = json!(id);
    }
    env
}

fn error_envelope(
    code: &'static str,
    message: String,
    param: Option<&'static str>,
    client_event_id: Option<String>,
) -> Value {
    let mut err = json!({"type": "invalid_request_error", "code": code, "message": message});
    if let Some(p) = param {
        err["param"] = json!(p);
    }
    if let Some(id) = &client_event_id {
        err["client_event_id"] = json!(id);
    }
    let mut out = json!({"type": "error", "error": err});
    if let Some(id) = client_event_id {
        out["client_event_id"] = json!(id);
    }
    out
}

/// Reads string or part content as a message from `role`.
fn read_content(
    role: &str,
    raw: &Value,
    vision: bool,
    param: &'static str,
) -> Result<Item, Reject> {
    let item = match raw {
        Value::String(text) => Ok((Message::text(role, text.as_str()), Vec::new())),
        Value::Array(parts) => items::read_parts(role, parts),
        _ => Err("expected a string or content parts"),
    };
    let refuse = |why| Reject::bad("invalid_value", why, Some(param));
    let (msg, images) = item.map_err(refuse)?;
    if !images.is_empty() && !vision {
        return Err(refuse("this model has no vision tower"));
    }
    Ok((msg, images))
}

impl Delegator {
    pub fn new(session_id: String, config: ResponsesConfig) -> Self {
        Self {
            config,
            session_id,
            seq: 0,
            active: None,
            queued: VecDeque::new(),
            staged: Vec::new(),
            last_context: Context::default(),
            last_response: None,
        }
    }

    pub fn config(&self) -> &ResponsesConfig {
        &self.config
    }

    pub fn set_config(&mut self, config: ResponsesConfig) {
        self.config = config;
    }

    pub fn cancel(&self) {
        if let Some(active) = &self.active {
            active.cancel.set();
        }
    }

    fn next_ids(&mut self) -> (u64, String) {
        self.seq += 1;
        (self.seq, format!("resp_{}_b{}", self.session_id, self.seq))
    }

    /// Starts a run on the last context, then staged items.
    fn start(&mut self, delegation_id: Option<String>) -> RunSpec {
        let (run_id, response_id) = self.next_ids();
        // A failed run must leave the last context's images unchanged.
        let images = hold(&self.last_context.images).clone();
        let mut context = Context {
            messages: self.last_context.messages.clone(),
            fresh: Vec::new(),
            images: Arc::new(Mutex::new(images)),
        };
        context.add(self.staged.drain(..));
        let run = RunSpec {
            run_id,
            response_id: response_id.clone(),
            previous_response_id: self.last_response.clone(),
            config: self.config.clone(),
            context: context.hand(),
            cancel: Cancel::default(),
        };
        self.active = Some(Active {
            delegation_id,
            run_id,
            response_id,
            context,
            in_flight: true,
            cancel: run.cancel.clone(),
            calls: Vec::new(),
            extra: Vec::new(),
            continue_after: None,
        });
        run
    }

    fn start_delegation(&mut self, q: Queued) -> Effects {
        self.last_context = Context::default();
        self.last_context.messages = q.messages;
        self.last_response = None;
        let run = self.start(Some(q.delegation_id.clone()));
        let created = json!({
            "type": "session.delegation.created",
            "offset_ms": q.offset_ms,
            "delegation": {
                "id": q.delegation_id,
                "type": "delegation",
                "target": "responses",
                "response_id": run.response_id,
            }
        });
        Effects {
            emit: vec![created],
            run: Some(run),
            speak: None,
        }
    }

    fn start_next(&mut self, out: &mut Effects) {
        if self.active.is_none()
            && let Some(next) = self.queued.pop_front()
        {
            let started = self.start_delegation(next);
            out.emit.extend(started.emit);
            out.run = started.run;
        }
    }

    /// Handles a Live model delegation.
    pub fn delegated(
        &mut self,
        delegation_id: String,
        offset_ms: u64,
        messages: Vec<Message>,
    ) -> Effects {
        let queued = Queued {
            delegation_id,
            offset_ms,
            messages,
        };
        if self.active.is_some() {
            self.queued.push_back(queued);
            return Effects::default();
        }
        self.start_delegation(queued)
    }

    /// Handles one streamed Responses event from the worker.
    pub fn backend_event(
        &mut self,
        run_id: u64,
        event: Value,
        call: Option<ToolCall>,
    ) -> Option<Value> {
        let active = self.active.as_mut().filter(|a| a.run_id == run_id)?;
        if let Some(tc) = call
            && let Some(call_id) = tc.id
        {
            active.calls.push(PendingCall {
                call_id,
                output: None,
            });
        }
        Some(wrap_event(active.delegation_id.as_deref(), event))
    }

    /// Handles completion of the active backend worker run.
    pub fn backend_done(&mut self, run_id: u64, event: Value, outcome: Outcome) -> Effects {
        let mut out = Effects::default();
        let Some(active) = self.active.as_mut().filter(|a| a.run_id == run_id) else {
            return out;
        };
        out.emit
            .push(wrap_event(active.delegation_id.as_deref(), event));
        active.in_flight = false;
        let parked = match outcome {
            Outcome::Failed => self.end_active(&mut out),
            Outcome::Finished {
                text,
                reasoning,
                calls,
            } => {
                let msg = Message {
                    role: "assistant".into(),
                    content: (!text.is_empty() || calls.is_empty()).then_some(text.clone()),
                    reasoning: (!reasoning.is_empty()).then_some(reasoning),
                    tool_calls: (!calls.is_empty()).then_some(calls),
                    ..Message::default()
                };
                active.context.messages.push(msg);
                if active.calls.is_empty() {
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        out.speak = Some(trimmed.to_owned());
                    }
                    self.last_context = std::mem::take(&mut active.context);
                    self.last_response = Some(active.response_id.clone());
                    self.end_active(&mut out)
                } else {
                    active.continue_after.take()
                }
            }
        };
        if let Some(client_event_id) = parked {
            match self.response_create(client_event_id.clone()) {
                Ok(run) => out.run = out.run.take().or(run),
                Err(r) => {
                    let error = error_envelope(r.code, r.message, r.param, client_event_id);
                    out.emit.push(error);
                }
            }
        }
        out
    }

    /// Ends the active run and returns its queued `response.create`.
    fn end_active(&mut self, out: &mut Effects) -> Option<Option<String>> {
        let ended = self.active.take()?;
        self.staged.extend(ended.extra);
        self.start_next(out);
        ended.continue_after
    }

    /// Handles `response.item.create`. `vision` allows images.
    pub fn item_create(&mut self, item: &Value, vision: bool) -> Result<(), Reject> {
        let Some(obj) = item.as_object() else {
            return Err(Reject::bad(
                "invalid_value",
                "expected an item object",
                Some("item"),
            ));
        };
        match obj.get("type").and_then(Value::as_str).unwrap_or("") {
            "function_call_output" => {
                let call_id = obj
                    .get("call_id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        Reject::bad(
                            "invalid_value",
                            "function_call_output missing `call_id`",
                            Some("item.call_id"),
                        )
                    })?;
                let raw_out = obj.get("output").ok_or_else(|| {
                    Reject::bad(
                        "invalid_value",
                        "function_call_output missing `output`",
                        Some("item.output"),
                    )
                })?;
                let mut output = read_content("tool", raw_out, vision, "item.output")?;
                output.0.tool_call_id = Some(call_id.to_owned());
                let found = self
                    .active
                    .as_mut()
                    .and_then(|a| a.calls.iter_mut().find(|c| c.call_id == call_id))
                    .ok_or_else(|| {
                        Reject::bad(
                            "invalid_value",
                            format!("unknown call_id `{call_id}`"),
                            Some("item.call_id"),
                        )
                    })?;
                if found.output.is_some() {
                    return Err(Reject::bad(
                        "invalid_value",
                        format!("duplicate function_call_output for `{call_id}`"),
                        Some("item.call_id"),
                    ));
                }
                found.output = Some(output);
                Ok(())
            }
            "message" => {
                let role = obj
                    .get("role")
                    .and_then(Value::as_str)
                    .filter(|r| matches!(*r, "user" | "assistant" | "system" | "developer"))
                    .ok_or_else(|| {
                        Reject::bad(
                            "invalid_value",
                            "message item requires valid `role`",
                            Some("item.role"),
                        )
                    })?;
                let content = obj.get("content").ok_or_else(|| {
                    Reject::bad(
                        "invalid_value",
                        "message item missing `content`",
                        Some("item.content"),
                    )
                })?;
                let role = if role == "developer" { "system" } else { role };
                let item = read_content(role, content, vision, "item.content")?;
                match &mut self.active {
                    Some(active) => active.extra.push(item),
                    None => self.staged.push(item),
                }
                Ok(())
            }
            _ => Err(Reject::bad(
                "invalid_value",
                "only function_call_output and message items are supported",
                Some("item.type"),
            )),
        }
    }

    fn continue_active(
        &mut self,
        client_event_id: Option<String>,
    ) -> Result<Option<RunSpec>, Reject> {
        let Some(active) = self.active.as_ref() else {
            return Ok(None);
        };
        let missing: Vec<&str> = active
            .calls
            .iter()
            .filter(|c| c.output.is_none())
            .map(|c| c.call_id.as_str())
            .collect();
        if !missing.is_empty() {
            return Err(Reject::bad(
                "function_call_outputs_required",
                format!("missing function_call_output for: {}", missing.join(", ")),
                None,
            ));
        }
        if active.in_flight {
            let active = self.active.as_mut().unwrap();
            if active.continue_after.is_some() {
                return Err(Reject::bad(
                    "invalid_value",
                    "a continuation is already queued",
                    None,
                ));
            }
            active.continue_after = Some(client_event_id);
            return Ok(None);
        }
        let (run_id, response_id) = self.next_ids();
        let active = self.active.as_mut().unwrap();
        let outputs = active.calls.drain(..).filter_map(|c| c.output);
        active.context.add(outputs.chain(active.extra.drain(..)));
        let prev = std::mem::replace(&mut active.response_id, response_id.clone());
        let cancel = Cancel::default();
        active.run_id = run_id;
        active.in_flight = true;
        active.cancel = cancel.clone();
        Ok(Some(RunSpec {
            run_id,
            response_id,
            previous_response_id: Some(prev),
            config: self.config.clone(),
            context: active.context.hand(),
            cancel,
        }))
    }

    /// Handles `response.create`.
    pub fn response_create(
        &mut self,
        client_event_id: Option<String>,
    ) -> Result<Option<RunSpec>, Reject> {
        if self.active.is_some() {
            return self.continue_active(client_event_id);
        }
        if self.last_context.messages.is_empty() && self.staged.is_empty() {
            return Err(Reject::bad(
                "invalid_value",
                "no pending calls or input items",
                None,
            ));
        }
        Ok(Some(self.start(None)))
    }
}
