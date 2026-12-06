//! Marks that keep message data apart from control tokens.

use crate::template::{FunctionCall, Message, MessagePart, RenderOptions, Template, ToolCall};
use minijinja::{Error, ErrorKind};
use serde_json::{Value, json};
use std::borrow::Cow;

/// Breaks control-token text in data. A normalizer removes this mark.
pub const PLAIN_MARK: char = '\u{FDD0}';
/// Edge of message data. Tokenizers split the text there.
pub const EDGE_MARK: char = '\u{FDD1}';

/// Tokenizer classes whose chat encoders keep message data apart.
const KEEPS_DATA: &[&str] = &["Qwen4Tokenizer"];
/// Model types whose chat encoders keep message data apart.
const TYPES: &[&str] = &[
    "qwen4",
    "qwen4_text",
    "qwen4_moe",
    "qwen4_moe_text",
    "qwen4_exp",
    "qwen4_exp_text",
];
/// Model classes whose chat encoders keep message data apart.
const CLASSES: &[&str] = &[
    "Qwen4ForConditionalGeneration",
    "Qwen4ForCausalLM",
    "Qwen4MoeForConditionalGeneration",
    "Qwen4MoeForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpForCausalLM",
];

/// Messages and tool schemas with their data marked.
type Marked = (Vec<Message>, Vec<Value>);

/// Whether `c` is one of the marks.
fn is_mark(c: char) -> bool {
    c == PLAIN_MARK || c == EDGE_MARK
}

/// The control-token strings to break in message data.
pub(crate) struct Marks {
    controls: Vec<String>,
    firsts: Vec<char>,
    /// Whether message text gets edge marks.
    pub(crate) edges: bool,
}

impl Marks {
    fn new(controls: &[String], edges: bool) -> Self {
        let controls: Vec<String> = controls.iter().filter(|c| !c.is_empty()).cloned().collect();
        let mut firsts: Vec<char> = controls.iter().filter_map(|c| c.chars().next()).collect();
        firsts.sort_unstable();
        firsts.dedup();
        Self {
            controls,
            firsts,
            edges,
        }
    }

    /// Rejects roles or call kinds that carry control-token text.
    pub(crate) fn check_ident(&self, name: &str) -> Result<(), Error> {
        if self.count(name) > 0 || self.opens(name) || self.closes(name) {
            let msg = "roles and call types must not hold control-token text";
            return Err(Error::new(ErrorKind::InvalidOperation, msg));
        }
        Ok(())
    }

    /// `messages` and the tools in `options` with their data marked.
    fn apply(&self, messages: &[Message], options: &RenderOptions<'_>) -> Result<Marked, Error> {
        let mut out = messages.to_vec();
        for m in &mut out {
            let kinds = m.tool_calls.iter().flatten().map(|c| c.kind.as_str());
            for name in std::iter::once(m.role.as_str()).chain(kinds) {
                self.check_ident(name)?;
            }
            // Assistant text sits between control tokens once trimmed.
            let edges = self.edges && m.role != "assistant";
            // Missing text still splits the surrounding format text.
            let text = |p: &MessagePart| matches!(p, MessagePart::Text { .. });
            match &mut m.parts {
                Some(parts) if edges && !parts.iter().any(text) => {
                    parts.push(MessagePart::Text {
                        text: String::new(),
                    });
                }
                None if edges && m.content.is_none() => m.content = Some(String::new()),
                _ => {}
            }
            let mut texts: Vec<&mut String> = m.content.iter_mut().collect();
            for part in m.parts.iter_mut().flatten() {
                if let MessagePart::Text { text } = part {
                    texts.push(text);
                }
            }
            self.escape(&mut texts, edges)?;
            if let Some(reasoning) = &mut m.reasoning {
                self.escape(&mut [reasoning], false)?;
            }
            for field in [&mut m.tool_call_id, &mut m.name].into_iter().flatten() {
                self.escape(&mut [field], false)?;
            }
            for call in m.tool_calls.iter_mut().flatten() {
                if let Some(id) = &mut call.id {
                    self.escape(&mut [id], false)?;
                }
                self.escape(&mut [&mut call.function.name], false)?;
                self.json(&mut call.function.arguments)?;
            }
        }
        let mut tools = options.tools.to_vec();
        for tool in &mut tools {
            self.json(tool)?;
        }
        Ok((out, tools))
    }

    /// Breaks each control in `texts`, read as one run.
    pub(crate) fn escape(&self, texts: &mut [&mut String], edges: bool) -> Result<(), Error> {
        if texts.iter().any(|t| t.contains(is_mark)) {
            let msg = "message data must not contain U+FDD0 or U+FDD1";
            return Err(Error::new(ErrorKind::InvalidOperation, msg));
        }
        let joined: String;
        let run = match &*texts {
            [one] => one.as_str(),
            many => {
                joined = many.iter().map(|t| t.as_str()).collect();
                joined.as_str()
            }
        };
        let mut outs = Vec::with_capacity(texts.len());
        let mut at = 0;
        for text in texts.iter() {
            let mut out = String::with_capacity(text.len() + 2 * EDGE_MARK.len_utf8());
            // Stops template text completing a control at data edges.
            if edges {
                out.push(EDGE_MARK);
            } else if at == 0 && self.closes(text) {
                out.push(PLAIN_MARK);
            }
            let mut copied = 0;
            for (i, c) in text.char_indices() {
                if self.firsts.contains(&c) && self.starts(&run[at + i..]) {
                    let cut = i + c.len_utf8();
                    out.push_str(&text[copied..cut]);
                    out.push(PLAIN_MARK);
                    copied = cut;
                }
            }
            out.push_str(&text[copied..]);
            at += text.len();
            if edges && !text.is_empty() {
                out.push(EDGE_MARK);
            } else if !edges && at == run.len() && !text.is_empty() && self.opens(text) {
                out.push(PLAIN_MARK);
            }
            outs.push(out);
        }
        for (text, out) in texts.iter_mut().zip(outs) {
            **text = out;
        }
        Ok(())
    }

    /// How many controls start in `text`.
    fn count(&self, text: &str) -> usize {
        let at = |(i, c): &(usize, char)| self.firsts.contains(c) && self.starts(&text[*i..]);
        text.char_indices().filter(at).count()
    }

    /// Whether `rest` starts with a control.
    pub(crate) fn starts(&self, rest: &str) -> bool {
        self.controls.iter().any(|c| rest.starts_with(c.as_str()))
    }

    /// Whether `text` ends with the head of a control.
    fn opens(&self, text: &str) -> bool {
        let head = |c: &String| {
            c.char_indices()
                .skip(1)
                .any(|(k, _)| text.ends_with(&c[..k]))
        };
        self.controls.iter().any(head)
    }

    /// Whether `text` starts with the tail of a control.
    fn closes(&self, text: &str) -> bool {
        let tail = |c: &String| {
            c.char_indices()
                .skip(1)
                .any(|(k, _)| text.starts_with(&c[k..]))
        };
        self.controls.iter().any(tail)
    }

    /// Breaks controls in every key and string of `value`.
    pub(crate) fn json(&self, value: &mut Value) -> Result<(), Error> {
        match value {
            Value::String(text) => self.escape(&mut [text], false)?,
            Value::Array(items) => {
                for item in items {
                    self.json(item)?;
                }
            }
            Value::Object(map) => {
                for (mut key, mut item) in std::mem::take(map) {
                    self.escape(&mut [&mut key], false)?;
                    self.json(&mut item)?;
                    map.insert(key, item);
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// A tool chat with spaced, empty and control-token data.
fn probe(control: &str) -> (Vec<Message>, Vec<Value>) {
    let control = &format!("{control} {}", control.to_uppercase());
    let id = |n: &str| Some(format!("{n}{control}"));
    let mut arguments = json!({"k": format!(" v0 {control}"), "n": {"m": control}});
    arguments[control] = json!(control);
    let call = ToolCall {
        id: id("c"),
        function: FunctionCall {
            name: format!("f{control}"),
            arguments,
        },
        ..ToolCall::default()
    };
    let mut said = Message::text("assistant", format!(" a {control} "));
    said.reasoning = Some(format!(" r {control} "));
    let mut empty = call.clone();
    empty.id = id("d");
    said.tool_calls = Some(vec![call, empty]);
    let mut user = Message::text("user", format!("\n u {control} \n"));
    user.name = Some(control.into());
    let system = Message::text("system", format!("\n s {control} \n"));
    let mut messages = vec![system, user, said];
    let tool = format!("\n t {control} \n");
    for (n, text) in [("c", Some(tool)), ("d", None)] {
        let mut result = Message::text("tool", "");
        result.content = text;
        result.tool_call_id = id(n);
        messages.push(result);
    }
    let mut parameters = json!({"properties": {}});
    parameters["properties"][control] = json!({"description": control});
    let function = json!({"name": "f", "description": control, "parameters": parameters});
    let tools = vec![json!({"type": "function", "function": function})];
    (messages, tools)
}

impl Template {
    /// Notes whether the tokenizer's encoder keeps message data apart.
    pub(crate) fn marking(mut self, class: Option<&str>) -> Self {
        self.keeps_data = class.is_some_and(|c| KEEPS_DATA.contains(&c));
        self
    }

    /// Whether the model in `config.json` text keeps data apart.
    pub fn can_mark(&self, config: Option<&str>) -> bool {
        let config: Option<Value> = config.and_then(|c| serde_json::from_str(c).ok());
        let Some(c) = config else {
            return self.keeps_data;
        };
        // The model loader spots the family by these fields.
        let kind = c["model_type"].as_str().is_some_and(|t| TYPES.contains(&t));
        let class = [&c["_class_name"], &c["architectures"][0]];
        let class = class
            .iter()
            .any(|v| v.as_str().is_some_and(|n| CLASSES.contains(&n)));
        self.keeps_data || kind || class
    }

    /// Whether marks are on.
    pub fn marks_data(&self) -> bool {
        self.marks.is_some()
    }

    /// Marks message data if the template keeps probe bytes.
    pub fn mark_data(&mut self, controls: &[String]) -> bool {
        // Inlined calls would be marked as data.
        if !self.mentions("tool_calls") {
            return false;
        }
        let control = controls.first().map_or("", String::as_str);
        let mut render = |marks: Option<Marks>, data: &str| {
            let (messages, tools) = probe(data);
            let options = RenderOptions {
                tools: &tools,
                ..RenderOptions::default()
            };
            self.marks = marks;
            self.render_options(&messages, &options).ok()
        };
        let plain = render(None, control).filter(|p| p.contains("v0"));
        let check = Marks::new(controls, false);
        // Marks must survive rendering and then come off cleanly.
        let mut keeps = |edges: bool| {
            let marked = render(Some(Marks::new(controls, edges)), control);
            let clean = render(Some(Marks::new(controls, edges)), "");
            match (marked, clean, &plain) {
                (Some(m), Some(c), Some(p)) => {
                    m.replace(is_mark, "") == *p && check.count(&m) == check.count(&c)
                }
                _ => false,
            }
        };
        let edges = keeps(true);
        let marked = edges || keeps(false);
        self.marks = marked.then(|| Marks::new(controls, edges));
        marked
    }

    /// `messages` and tools with data marked, when marks apply.
    pub(crate) fn apply_marks(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<Option<Marked>, Error> {
        let marks = self.marks.as_ref();
        marks.map(|m| m.apply(messages, options)).transpose()
    }

    /// `text` marked as message data, if marks are on.
    pub fn mark<'a>(&self, text: &'a str) -> Result<Cow<'a, str>, Error> {
        let Some(marks) = &self.marks else {
            return Ok(Cow::Borrowed(text));
        };
        let mut text = text.to_string();
        let edges = matches!(self.kind, crate::template::Kind::KimiK3) && marks.edges;
        marks.escape(&mut [&mut text], edges)?;
        Ok(Cow::Owned(text))
    }
}
