//! Kimi K3 XTML chat renderer, matching `encoding_k3.py`.

use crate::EffortStyle;
use crate::marks::{EDGE_MARK, Marks};
use crate::template::{
    Flags, Kind, Message, MessagePart, RenderOptions, Template, ToolCall, compact, spaced,
};
use minijinja::{Error, ErrorKind};
use serde_json::Value;
use std::collections::HashMap;

impl Template {
    /// Native Kimi K3 XTML template.
    pub fn kimi_k3() -> Self {
        let mut flags = Flags::default();
        flags.effort = EffortStyle::Off {
            medium: false,
            max: None,
        };
        Self {
            kind: Kind::KimiK3,
            bos_token: None,
            eos_token: None,
            flags,
            keeps_data: true,
            marks: None,
        }
    }
}

const OPEN: &str = "<|open|>";
const CLOSE: &str = "<|close|>";
const SEP: &str = "<|sep|>";
pub(crate) const END_OF_MSG: &str = "<|end_of_msg|>";
const IMAGE_PLACEHOLDER: &str = "<|kimi_image_placeholder|>";

/// Added tokens that identify Kimi K3 XTML tokenizers.
pub(crate) const TOKENS: [&str; 4] = [OPEN, CLOSE, SEP, END_OF_MSG];

/// Markers exposed to `Template::mentions` for built-in parser matching.
pub(crate) const MARKERS: &str = concat!(
    "tools tool_calls ",
    "<|open|>think<|sep|> <|close|>think<|sep|> ",
    "<|open|>response<|sep|> <|close|>response<|sep|> ",
    "<|open|>tools<|sep|> <|close|>tools<|sep|> ",
    "<|open|>call tool=\" <|open|>argument key=\" ",
    "<|close|>argument<|sep|> <|close|>call<|sep|> ",
    "<|close|>message<|sep|> <|end_of_msg|>",
);

fn bad(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidOperation, msg.into())
}

/// Escapes `&` and `"` for XTML attribute values.
pub(crate) fn escape_attr(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

fn push_marked(
    out: &mut String,
    text: &str,
    marks: Option<&Marks>,
    edges: bool,
) -> Result<(), Error> {
    let Some(m) = marks else {
        out.push_str(text);
        return Ok(());
    };
    let mut buf = text.to_string();
    m.escape(&mut [&mut buf], edges && m.edges)?;
    out.push_str(&buf);
    Ok(())
}

fn push_attr(out: &mut String, key: &str, value: &str, marks: Option<&Marks>) -> Result<(), Error> {
    out.push(' ');
    out.push_str(key);
    out.push_str("=\"");
    let escaped = escape_attr(value);
    push_marked(out, &escaped, marks, true)?;
    out.push('"');
    Ok(())
}

fn open_tag(
    out: &mut String,
    tag: &str,
    attrs: &[(&str, &str, bool)],
    marks: Option<&Marks>,
) -> Result<(), Error> {
    out.push_str(OPEN);
    out.push_str(tag);
    for &(k, v, mark) in attrs {
        push_attr(out, k, v, mark.then_some(marks).flatten())?;
    }
    out.push_str(SEP);
    Ok(())
}

fn close_tag(out: &mut String, tag: &str) {
    out.push_str(CLOSE);
    out.push_str(tag);
    out.push_str(SEP);
}

fn internal_system(out: &mut String, kind: &str, body: &str) -> Result<(), Error> {
    open_tag(
        out,
        "message",
        &[("role", "system", false), ("type", kind, false)],
        None,
    )?;
    out.push_str(body.trim());
    close_tag(out, "message");
    out.push_str(END_OF_MSG);
    Ok(())
}

fn xtml_type(value: &Value) -> &'static str {
    match value {
        Value::Bool(_) => "boolean",
        Value::Null => "null",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Object(_) => "object",
        Value::Array(_) => "array",
    }
}

/// Permissive or strict single-level JSON scanner.
struct Scanner<'a> {
    src: &'a str,
    bytes: &'a [u8],
    i: usize,
    strict: bool,
}

impl<'a> Scanner<'a> {
    fn new(src: &'a str, strict: bool) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            i: 0,
            strict,
        }
    }

    fn skip_ws(&mut self) {
        while self.i < self.bytes.len()
            && matches!(self.bytes[self.i], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.i += 1;
        }
    }

    fn eat(&mut self, ch: u8) -> bool {
        if self.bytes.get(self.i) == Some(&ch) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn hex4(&mut self) -> Option<u16> {
        let slice = self.src.get(self.i..self.i + 4)?;
        if !slice.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let val = u16::from_str_radix(slice, 16).ok()?;
        self.i += 4;
        Some(val)
    }

    fn skip_string(&mut self) -> Option<()> {
        if !self.eat(b'"') {
            return None;
        }
        while self.i < self.bytes.len() {
            let b = self.bytes[self.i];
            if b == b'"' {
                self.i += 1;
                return Some(());
            }
            if b == b'\\' {
                self.i += 1;
                let esc = *self.bytes.get(self.i)?;
                self.i += 1;
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                    b'u' => {
                        self.hex4()?;
                    }
                    _ => return None,
                }
                continue;
            }
            if self.strict && b < 0x20 {
                return None;
            }
            let ch = self.src[self.i..].chars().next()?;
            self.i += ch.len_utf8();
        }
        None
    }

    fn string(&mut self) -> Option<String> {
        if !self.eat(b'"') {
            return None;
        }
        let mut out = String::new();
        while self.i < self.bytes.len() {
            let b = self.bytes[self.i];
            if b == b'"' {
                self.i += 1;
                return Some(out);
            }
            if b == b'\\' {
                self.i += 1;
                let esc = *self.bytes.get(self.i)?;
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.hex4()?;
                        if (0xD800..=0xDBFF).contains(&code)
                            && self.bytes.get(self.i..self.i + 2) == Some(b"\\u")
                        {
                            self.i += 2;
                            let lo = self.hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return None;
                            }
                            let cp =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                            out.push(char::from_u32(cp)?);
                        } else {
                            out.push(char::from_u32(code as u32)?);
                        }
                    }
                    _ => return None,
                }
                continue;
            }
            let ch = self.src[self.i..].chars().next()?;
            out.push(ch);
            self.i += ch.len_utf8();
        }
        None
    }

    fn number(&mut self) -> Option<()> {
        self.eat(b'-');
        match *self.bytes.get(self.i)? {
            b'0' => self.i += 1,
            b'1'..=b'9' => {
                self.i += 1;
                while self.i < self.bytes.len() && self.bytes[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            }
            _ => return None,
        }
        if self.eat(b'.') {
            let start = self.i;
            while self.i < self.bytes.len() && self.bytes[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == start {
                return None;
            }
        }
        if matches!(self.bytes.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.bytes.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            let start = self.i;
            while self.i < self.bytes.len() && self.bytes[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == start {
                return None;
            }
        }
        Some(())
    }

    fn literal(&mut self, word: &[u8]) -> Option<()> {
        if self.bytes.get(self.i..self.i + word.len()) == Some(word) {
            self.i += word.len();
            Some(())
        } else {
            None
        }
    }

    fn skip_value(&mut self) -> Option<&'static str> {
        enum Frame {
            Obj,
            Arr,
        }
        let mut stack = Vec::new();
        let mut top_kind = None;
        loop {
            self.skip_ws();
            let kind = match *self.bytes.get(self.i)? {
                b'"' => {
                    self.skip_string()?;
                    "string"
                }
                b't' => {
                    self.literal(b"true")?;
                    "boolean"
                }
                b'f' => {
                    self.literal(b"false")?;
                    "boolean"
                }
                b'n' => {
                    self.literal(b"null")?;
                    "null"
                }
                b'-' | b'0'..=b'9' => {
                    self.number()?;
                    "number"
                }
                b'{' => {
                    self.i += 1;
                    self.skip_ws();
                    if self.eat(b'}') {
                        "object"
                    } else {
                        if top_kind.is_none() {
                            top_kind = Some("object");
                        }
                        self.skip_string()?;
                        self.skip_ws();
                        if !self.eat(b':') {
                            return None;
                        }
                        stack.push(Frame::Obj);
                        continue;
                    }
                }
                b'[' => {
                    self.i += 1;
                    self.skip_ws();
                    if self.eat(b']') {
                        "array"
                    } else {
                        if top_kind.is_none() {
                            top_kind = Some("array");
                        }
                        stack.push(Frame::Arr);
                        continue;
                    }
                }
                _ => return None,
            };
            if top_kind.is_none() {
                top_kind = Some(kind);
            }
            loop {
                let Some(frame) = stack.last() else {
                    return top_kind;
                };
                self.skip_ws();
                match frame {
                    Frame::Obj => {
                        if self.eat(b'}') {
                            stack.pop();
                            continue;
                        }
                        if !self.eat(b',') {
                            return None;
                        }
                        self.skip_ws();
                        self.skip_string()?;
                        self.skip_ws();
                        if !self.eat(b':') {
                            return None;
                        }
                        break;
                    }
                    Frame::Arr => {
                        if self.eat(b']') {
                            stack.pop();
                            continue;
                        }
                        if !self.eat(b',') {
                            return None;
                        }
                        break;
                    }
                }
            }
        }
    }
}

/// Parses one JSON object level, keeping raw non-string slices.
fn parse_args_object(s: &str) -> Option<Vec<(String, &'static str, String)>> {
    let mut sc = Scanner::new(s, false);
    sc.skip_ws();
    if !sc.eat(b'{') {
        return None;
    }
    sc.skip_ws();
    let mut out = Vec::new();
    if sc.eat(b'}') {
        return Some(out);
    }
    loop {
        sc.skip_ws();
        let key = sc.string()?;
        sc.skip_ws();
        if !sc.eat(b':') {
            return None;
        }
        sc.skip_ws();
        let start = sc.i;
        let (kind, text) = if sc.bytes.get(start) == Some(&b'"') {
            ("string", sc.string()?)
        } else {
            let kind = sc.skip_value()?;
            (kind, s[start..sc.i].to_string())
        };
        out.push((key, kind, text));
        sc.skip_ws();
        if sc.eat(b'}') {
            return Some(out);
        }
        if !sc.eat(b',') {
            return None;
        }
    }
}

fn render_content(
    out: &mut String,
    msg: &Message,
    marks: Option<&Marks>,
    edges: bool,
) -> Result<(), Error> {
    if let Some(parts) = &msg.parts {
        let has_reasoning = msg.reasoning.as_deref().is_some_and(|r| !r.is_empty());
        let all_text = parts.iter().all(|p| matches!(p, MessagePart::Text { .. }));
        if !has_reasoning && all_text {
            let joined: String = parts
                .iter()
                .filter_map(|p| match p {
                    MessagePart::Text { text } => Some(text.as_str()),
                    MessagePart::ImageUrl {} => None,
                })
                .collect();
            return push_marked(out, &joined, marks, edges);
        }
        let split_text = !edges && marks.is_some_and(|m| m.edges);
        let mut prev_text = false;
        for part in parts {
            match part {
                MessagePart::Text { text } => {
                    if split_text && prev_text {
                        out.push(EDGE_MARK);
                    }
                    push_marked(out, text, marks, edges)?;
                    prev_text = true;
                }
                MessagePart::ImageUrl {} => {
                    out.push_str(IMAGE_PLACEHOLDER);
                    prev_text = false;
                }
            }
        }
        return Ok(());
    }
    if let Some(text) = &msg.content {
        push_marked(out, text, marks, edges)?;
    } else if edges && marks.is_some_and(|m| m.edges) {
        push_marked(out, "", marks, true)?;
    }
    Ok(())
}

fn render_call_args(out: &mut String, args: &Value, marks: Option<&Marks>) -> Result<(), Error> {
    match args {
        Value::Null => {}
        Value::Object(map) => {
            for (key, val) in map {
                open_tag(
                    out,
                    "argument",
                    &[("key", key, true), ("type", xtml_type(val), false)],
                    marks,
                )?;
                match val {
                    Value::String(s) => push_marked(out, s, marks, false)?,
                    other => {
                        let mut v = other.clone();
                        if let Some(m) = marks {
                            m.json(&mut v)?;
                        }
                        out.push_str(&spaced(&v));
                    }
                }
                close_tag(out, "argument");
            }
        }
        Value::String(s) if s.is_empty() => {}
        Value::String(s) => match parse_args_object(s) {
            Some(triples) => {
                for (key, kind, text) in triples {
                    open_tag(
                        out,
                        "argument",
                        &[("key", &key, true), ("type", kind, false)],
                        marks,
                    )?;
                    push_marked(out, &text, marks, false)?;
                    close_tag(out, "argument");
                }
            }
            None => {
                open_tag(out, "json", &[("type", "object", false)], None)?;
                push_marked(out, s, marks, false)?;
                close_tag(out, "json");
            }
        },
        _ => {
            return Err(bad(
                "Kimi K3 tool call arguments must be a dict or a JSON object string.",
            ));
        }
    }
    Ok(())
}

fn render_assistant(
    out: &mut String,
    msg: &Message,
    thinking: bool,
    marks: Option<&Marks>,
) -> Result<(), Error> {
    if thinking {
        open_tag(out, "think", &[], None)?;
        if let Some(r) = msg.reasoning.as_deref().filter(|s| !s.is_empty()) {
            push_marked(out, r, marks, false)?;
        }
        close_tag(out, "think");
    }
    open_tag(out, "response", &[], None)?;
    render_content(out, msg, marks, false)?;
    close_tag(out, "response");
    if let Some(calls) = msg.tool_calls.as_deref().filter(|c| !c.is_empty()) {
        open_tag(out, "tools", &[], None)?;
        for (i, call) in calls.iter().enumerate() {
            if let Some(m) = marks {
                m.check_ident(&call.kind)?;
            }
            let idx = (i + 1).to_string();
            open_tag(
                out,
                "call",
                &[("tool", &call.function.name, true), ("index", &idx, false)],
                marks,
            )?;
            render_call_args(out, &call.function.arguments, marks)?;
            close_tag(out, "call");
        }
        close_tag(out, "tools");
    }
    Ok(())
}

fn call_id_index(calls: &[ToolCall]) -> HashMap<&str, (usize, &str)> {
    let mut index = HashMap::new();
    for (i, call) in calls.iter().enumerate() {
        if let Some(id) = call.id.as_deref() {
            index
                .entry(id)
                .or_insert((i + 1, call.function.name.as_str()));
        }
    }
    index
}

/// Re-sorts consecutive tool results into assistant `tool_calls` order.
fn ordered_messages(messages: &[Message]) -> Vec<(usize, &Message, Option<&str>)> {
    let mut out = Vec::with_capacity(messages.len());
    let mut index: HashMap<&str, (usize, &str)> = HashMap::new();
    let mut i = 0;
    while i < messages.len() {
        let msg = &messages[i];
        if msg.role == "assistant" {
            index = msg
                .tool_calls
                .as_deref()
                .filter(|c| !c.is_empty())
                .map_or_else(HashMap::new, call_id_index);
            out.push((i, msg, None));
            i += 1;
            continue;
        }
        if msg.role != "tool" {
            out.push((i, msg, None));
            i += 1;
            continue;
        }
        let mut run = Vec::new();
        let mut unresolved = false;
        let mut offset = 0;
        while i < messages.len() && messages[i].role == "tool" {
            let tm = &messages[i];
            match tm.tool_call_id.as_deref().and_then(|id| index.get(id)) {
                Some(&(pos, name)) => run.push((pos, offset, i, tm, Some(name))),
                None => {
                    unresolved = true;
                    run.push((usize::MAX, offset, i, tm, None));
                }
            }
            offset += 1;
            i += 1;
        }
        if unresolved {
            out.extend(run.into_iter().map(|(_, _, idx, m, _)| (idx, m, None)));
        } else {
            run.sort_by_key(|&(pos, off, _, _, _)| (pos, off));
            out.extend(run.into_iter().map(|(_, _, idx, m, name)| (idx, m, name)));
        }
    }
    out
}

/// Original image indices in the order `render` emits them.
pub(crate) fn image_order(messages: &[Message]) -> Vec<usize> {
    let mut starts = Vec::with_capacity(messages.len());
    let mut next = 0usize;
    for msg in messages {
        let count = msg
            .parts
            .iter()
            .flatten()
            .filter(|p| matches!(p, MessagePart::ImageUrl {}))
            .count();
        starts.push((next, count));
        next += count;
    }
    let mut order = Vec::with_capacity(next);
    for (idx, _, _) in ordered_messages(messages) {
        let (start, count) = starts[idx];
        order.extend(start..start + count);
    }
    order
}

fn render_tools(out: &mut String, tools: &[Value], marks: Option<&Marks>) -> Result<(), Error> {
    let mut sorted = Value::Array(tools.to_vec());
    crate::template::sort_json(&mut sorted);
    if let Some(m) = marks {
        m.json(&mut sorted)?;
    }
    open_tag(
        out,
        "message",
        &[("role", "system", false), ("type", "tool-declare", false)],
        None,
    )?;
    out.push_str("# Tools\nHere are the available tools, described in JSONSchema.\n\n```json\n");
    out.push_str(&compact(&sorted));
    out.push_str("\n```");
    close_tag(out, "message");
    out.push_str(END_OF_MSG);
    Ok(())
}

/// Renders `messages` in Kimi K3 XTML format.
pub(crate) fn render(
    messages: &[Message],
    options: &RenderOptions<'_>,
    style: EffortStyle,
    marks: Option<&Marks>,
) -> Result<String, Error> {
    let (_, effort) = style.resolve(options.think, options.reasoning_effort);
    let thinking = effort != Some("off");
    let thinking_effort = match (thinking, effort) {
        (true, None) => Some("max"),
        (true, Some(e @ ("low" | "high" | "max"))) => Some(e),
        (true, Some(other)) => {
            return Err(bad(format!(
                "Unsupported thinking_effort={other:?}; supported values are [\"high\", \"low\", \"max\"]."
            )));
        }
        _ => None,
    };

    let mut out = String::new();
    if !options.tools.is_empty() {
        render_tools(&mut out, options.tools, marks)?;
    }
    if let Some(level) = thinking_effort {
        let body = format!(
            "`thinking_effort` guides on how much to think in your \
             thinking channel (not including the response channel), \
             supported values include `low`, `medium`, `high`, and `max`.\n\
             Now the system is invoked with `thinking_effort={level}`."
        );
        internal_system(&mut out, "thinking-effort", &body)?;
    }

    let ordered = ordered_messages(messages);
    let mut tool_calls: Option<&[ToolCall]> = None;
    let mut tool_index = 0usize;
    for (msg_idx, (_, msg, matched_tool)) in ordered.into_iter().enumerate() {
        if let Some(m) = marks {
            m.check_ident(&msg.role)?;
        }
        let role = msg.role.as_str();
        let name = msg.name.as_deref().filter(|s| !s.is_empty());
        match role {
            "user" | "system" => {
                let mut attrs = vec![("role", role, false)];
                if let Some(n) = name {
                    attrs.push(("name", n, true));
                }
                open_tag(&mut out, "message", &attrs, marks)?;
                render_content(&mut out, msg, marks, true)?;
                close_tag(&mut out, "message");
                out.push_str(END_OF_MSG);
            }
            "tool" => {
                tool_index += 1;
                let tool_name = matched_tool
                    .or(msg.name.as_deref())
                    .or_else(|| {
                        tool_calls
                            .and_then(|cs| cs.get(tool_index - 1))
                            .map(|c| c.function.name.as_str())
                    })
                    .ok_or_else(|| {
                        bad("Kimi K3 tool messages need a resolvable tool name: carry `tool`/`name`, or match a preceding assistant tool_call by order.")
                    })?;
                let idx = tool_index.to_string();
                open_tag(
                    &mut out,
                    "message",
                    &[
                        ("role", "tool", false),
                        ("tool", tool_name, true),
                        ("index", &idx, false),
                    ],
                    marks,
                )?;
                render_content(&mut out, msg, marks, true)?;
                close_tag(&mut out, "message");
                out.push_str(END_OF_MSG);
            }
            "assistant" => {
                tool_calls = msg.tool_calls.as_deref().filter(|c| !c.is_empty());
                tool_index = 0;
                let mut attrs = vec![("role", "assistant", false)];
                if let Some(n) = name {
                    attrs.push(("name", n, true));
                }
                open_tag(&mut out, "message", &attrs, marks)?;
                render_assistant(&mut out, msg, thinking, marks)?;
                close_tag(&mut out, "message");
                out.push_str(END_OF_MSG);
            }
            other => {
                return Err(bad(format!(
                    "Unknown message role {other:?} at index {msg_idx}."
                )));
            }
        }
    }

    open_tag(&mut out, "message", &[("role", "assistant", false)], None)?;
    open_tag(
        &mut out,
        if thinking { "think" } else { "response" },
        &[],
        None,
    )?;
    Ok(out)
}
