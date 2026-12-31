//! Anthropic content blocks, whole or as SSE events.

use crate::wire::next_id;
use serde_json::{Value, json};
use tessera_chat::{ResponseEvent, ToolCall};

/// Formats one Anthropic SSE event line pair.
pub(super) fn sse(event: &str, data: &Value) -> String {
    format!("event: {event}\ndata: {data}")
}

/// Formats a parsed tool call as an Anthropic `tool_use` block.
pub(super) fn tool_block(tc: &ToolCall) -> Value {
    let id = tc.id.clone().unwrap_or_else(|| next_id("toolu"));
    let input = match &tc.function.arguments {
        Value::Object(m) => Value::Object(m.clone()),
        Value::String(s) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
        _ => json!({}),
    };
    json!({"type": "tool_use", "id": id, "name": tc.function.name, "input": input})
}

/// Anthropic SSE content block state.
#[derive(Default)]
pub(super) struct Blocks {
    open: Option<(&'static str, usize)>,
    next: usize,
    pub(super) called: bool,
    single: bool,
}

impl Blocks {
    /// Block state that streams only the first call when `single`.
    pub(super) fn new(single: bool) -> Self {
        Self {
            single,
            ..Self::default()
        }
    }

    /// Closes any open content block.
    pub(super) fn close(&mut self, send: &impl Fn(&str, Value) -> bool) -> bool {
        self.open.take().is_none_or(|(_, idx)| {
            send(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": idx}),
            )
        })
    }

    /// Opens a new `kind` block at the next index.
    fn start(
        &mut self,
        kind: &'static str,
        block: Value,
        send: &impl Fn(&str, Value) -> bool,
    ) -> bool {
        if !self.close(send) {
            return false;
        }
        let idx = self.next;
        self.next += 1;
        self.open = Some((kind, idx));
        send(
            "content_block_start",
            json!({"type": "content_block_start", "index": idx, "content_block": block}),
        )
    }

    /// Emits one parsed response event as Anthropic SSE blocks.
    pub(super) fn emit(
        &mut self,
        event: ResponseEvent,
        send: &impl Fn(&str, Value) -> bool,
    ) -> bool {
        match event {
            ResponseEvent::Reasoning(ref s)
            | ResponseEvent::Content(ref s)
            | ResponseEvent::Commentary(ref s) => {
                let (kind, dk, fk) = match &event {
                    ResponseEvent::Reasoning(_) => ("thinking", "thinking_delta", "thinking"),
                    _ => ("text", "text_delta", "text"),
                };
                let same = self.open.is_some_and(|(k, _)| k == kind);
                let mut block = json!({"type": kind, fk: ""});
                if kind == "thinking" {
                    block["signature"] = json!("");
                }
                if !same && !self.start(kind, block, send) {
                    return false;
                }
                let Some((_, idx)) = self.open else {
                    return false;
                };
                send(
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": idx, "delta": {"type": dk, fk: s}}),
                )
            }
            ResponseEvent::ToolCallStart { id, name, .. } => {
                // Closing keeps the dropped call's args out of earlier blocks.
                if self.single && self.called {
                    return self.close(send);
                }
                self.called = true;
                let id = id.unwrap_or_else(|| next_id("toolu"));
                let block = json!({"type": "tool_use", "id": id, "name": name, "input": {}});
                self.start("tool_use", block, send)
            }
            ResponseEvent::ToolCallArgs(raw) => {
                let Some(("tool_use", idx)) = self.open else {
                    return true;
                };
                raw.is_empty()
                    || send(
                        "content_block_delta",
                        json!({"type": "content_block_delta", "index": idx, "delta": {"type": "input_json_delta", "partial_json": raw}}),
                    )
            }
            ResponseEvent::ToolCallEnd => match self.open {
                Some(("tool_use", _)) => self.close(send),
                _ => true,
            },
            ResponseEvent::ToolCall(tc) => {
                let raw = crate::answer::format_args(&tc.function.arguments);
                let start = ResponseEvent::ToolCallStart {
                    kind: tc.kind,
                    id: tc.id,
                    name: tc.function.name,
                };
                self.emit(start, send)
                    && self.emit(ResponseEvent::ToolCallArgs(raw), send)
                    && self.emit(ResponseEvent::ToolCallEnd, send)
            }
        }
    }
}
