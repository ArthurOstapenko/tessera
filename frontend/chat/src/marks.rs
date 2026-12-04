//! Marks that keep message data apart from control tokens.

use crate::template::{FunctionCall, Message, MessagePart, RenderOptions, Template, ToolCall};
use serde_json::{Value, json};

/// Breaks control-token text in data. A normalizer removes this mark.
pub const PLAIN_MARK: char = '\u{FDD0}';
/// Edge of message data. Tokenizers split the text there.
pub const EDGE_MARK: char = '\u{FDD1}';

/// Tokenizer classes whose chat encoders keep message data apart.
const KEEPS_DATA: &[&str] = &["Qwen4Tokenizer"];

/// Whether the tokenizer class `class` keeps message data apart.
pub(crate) fn keeps_data(class: Option<&str>) -> bool {
    class.is_some_and(|c| KEEPS_DATA.contains(&c))
}

/// Whether `c` is one of the marks.
pub(crate) fn is_mark(c: char) -> bool {
    c == PLAIN_MARK || c == EDGE_MARK
}

/// The control-token strings to break in message data.
pub(crate) struct Marks {
    controls: Vec<String>,
    firsts: Vec<char>,
    /// Whether message text gets edge marks.
    edges: bool,
}

impl Marks {
    fn new(controls: impl IntoIterator<Item = String>, edges: bool) -> Self {
        let controls: Vec<String> = controls.into_iter().filter(|c| !c.is_empty()).collect();
        let mut firsts: Vec<char> = controls.iter().filter_map(|c| c.chars().next()).collect();
        firsts.sort_unstable();
        firsts.dedup();
        Self {
            controls,
            firsts,
            edges,
        }
    }

    /// `messages` and the tools in `options` with their data marked.
    pub(crate) fn apply(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> (Vec<Message>, Vec<Value>) {
        let mut out = messages.to_vec();
        for m in &mut out {
            // Assistant text sits between control tokens once trimmed.
            let edges = self.edges && m.role != "assistant";
            let mut texts: Vec<&mut String> = m.content.iter_mut().collect();
            for part in m.parts.iter_mut().flatten() {
                if let MessagePart::Text { text } = part {
                    texts.push(text);
                }
            }
            self.escape(&mut texts, edges);
            if let Some(reasoning) = &mut m.reasoning {
                self.escape(&mut [reasoning], false);
            }
            for call in m.tool_calls.iter_mut().flatten() {
                self.escape(&mut [&mut call.function.name], false);
                self.json(&mut call.function.arguments);
            }
        }
        let mut tools = options.tools.to_vec();
        for tool in &mut tools {
            self.json(tool);
        }
        (out, tools)
    }

    /// Breaks each control in `texts`, read as one run.
    fn escape(&self, texts: &mut [&mut String], edges: bool) {
        let clean: Vec<String> = texts.iter().map(|t| t.replace(is_mark, "")).collect();
        let run = clean.concat();
        let mut at = 0;
        for (text, part) in texts.iter_mut().zip(&clean) {
            let mut out = String::with_capacity(part.len() + 2);
            for (i, c) in part.char_indices() {
                out.push(c);
                if self.firsts.contains(&c) && self.starts(&run[at + i..]) {
                    out.push(PLAIN_MARK);
                }
            }
            at += part.len();
            // Empty text still splits the format's text on both sides.
            if edges {
                out.insert(0, EDGE_MARK);
            }
            if edges && !part.is_empty() {
                out.push(EDGE_MARK);
            }
            **text = out;
        }
    }

    /// Whether `rest` starts with a control.
    fn starts(&self, rest: &str) -> bool {
        self.controls.iter().any(|c| rest.starts_with(c.as_str()))
    }

    /// Breaks controls in every key and string of `value`.
    fn json(&self, value: &mut Value) {
        match value {
            Value::String(text) => self.escape(&mut [text], false),
            Value::Array(items) => {
                for item in items {
                    self.json(item);
                }
            }
            Value::Object(map) => {
                for (mut key, mut item) in std::mem::take(map) {
                    self.escape(&mut [&mut key], false);
                    self.json(&mut item);
                    map.insert(key, item);
                }
            }
            _ => {}
        }
    }
}

/// A tool chat with spaced and empty message data.
fn probe() -> (Vec<Message>, Vec<Value>) {
    let call = ToolCall {
        id: Some("c".into()),
        function: FunctionCall {
            name: "f".into(),
            arguments: json!({"k": " v "}),
        },
        ..ToolCall::default()
    };
    let mut said = Message::text("assistant", " a ");
    said.reasoning = Some(" r ".into());
    let mut empty = call.clone();
    empty.id = Some("d".into());
    said.tool_calls = Some(vec![call, empty]);
    let mut messages = vec![
        Message::text("system", "\n s \n"),
        Message::text("user", "\n u \n"),
        said,
    ];
    for (id, text) in [("c", "\n t \n"), ("d", "")] {
        let mut result = Message::text("tool", text);
        result.tool_call_id = Some(id.into());
        messages.push(result);
    }
    let tools = vec![json!({"type": "function", "function": {"name": "f", "parameters": {}}})];
    (messages, tools)
}

impl Template {
    pub(crate) fn keeping(mut self, keeps_data: bool) -> Self {
        self.keeps_data = keeps_data;
        self
    }

    /// Whether the model's encoder keeps message data apart.
    pub fn keeps_data(&self) -> bool {
        // Inlined calls would be marked as data.
        self.keeps_data && self.mentions("tool_calls")
    }

    /// Marks message data, breaking the `controls` strings.
    pub fn mark_data(&mut self, controls: impl IntoIterator<Item = String>) {
        // Edge marks only if the template keeps data edges.
        let (messages, tools) = probe();
        let options = RenderOptions {
            tools: &tools,
            ..RenderOptions::default()
        };
        self.marks = None;
        let plain = self.render_options(&messages, &options).ok();
        self.marks = Some(Marks::new([], true));
        let marked = self.render_options(&messages, &options).ok();
        let edges = plain.is_some() && marked.map(|m| m.replace(is_mark, "")) == plain;
        self.marks = Some(Marks::new(controls, edges));
    }
}
