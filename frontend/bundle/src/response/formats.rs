//! Built-in `response_template`s, and the block markers of any.

use super::close::{literal_prefix, matching_paren};
use super::{BlockSpec, Body, Opener, ResponseParser};
use crate::template::{FunctionCall, Template, ToolCall};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::error::Error;

struct Format {
    name: &'static str,
    json: &'static str,
    /// Text the chat template must hold besides the opener.
    also: &'static [&'static str],
}

macro_rules! formats {
    ($($name:literal $(also $($also:literal),+)?;)*) => {
        &[$(Format {
            name: $name,
            json: include_str!(concat!($name, ".json")),
            also: &[$($($also),+)?],
        }),*]
    };
}

/// Most specific first: a longer marker set wins.
const FORMATS: &[Format] = formats! {
    "inkling2";
    "gemma4";
    "deepseek";
    "granite";
    "qwen35" also "<function=";
    "glm53" also "<arg_key>";
    "smollm2" also "<tool_call>[";
    "qwen3";
};

/// The first format `chat` writes, and its name.
pub(super) fn pick(
    chat: &Template,
) -> Result<Option<(&'static str, ResponseParser)>, Box<dyn Error + Send + Sync>> {
    for format in FORMATS {
        let parser = ResponseParser::compile(serde_json::from_str(format.json)?)?;
        let opener = parser
            .tool_calls
            .as_ref()
            .and_then(|t| t.open.triggers().first().copied());
        let Some(opener) = opener else { continue };
        if chat.mentions(opener.trim()) && format.also.iter().all(|s| chat.mentions(s)) {
            return Ok(Some((format.name, parser)));
        }
    }
    Ok(None)
}

/// Something for each marker that opens or closes a block.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Markers<T> {
    pub think_open: T,
    pub think_close: T,
    pub call_open: T,
    pub call_close: T,
}

impl ResponseParser {
    /// Each marker's texts. Pattern openers give their fixed start.
    pub fn markers(&self) -> Markers<Vec<&str>> {
        fn open(b: &Option<BlockSpec>) -> Vec<&str> {
            b.as_ref().map_or(Vec::new(), |b| b.open.triggers())
        }
        fn close(b: &Option<BlockSpec>) -> Vec<&str> {
            b.as_ref().map_or(Vec::new(), |b| b.close.consuming())
        }
        Markers {
            think_open: open(&self.thinking),
            think_close: close(&self.thinking),
            call_open: open(&self.tool_calls),
            call_close: close(&self.tool_calls),
        }
    }

    /// Prefix text that opens a tool call, optionally naming `name`.
    pub fn call_prefix(&self, name: Option<&str>) -> Option<String> {
        let block = self.tool_calls.as_ref()?;
        let outer = block.outer.as_ref().map_or("", |[o, _]| o.as_str());
        let Some(name) = name else {
            let trigger = block.open.triggers().into_iter().next()?;
            return Some(format!("{outer}{trigger}"));
        };
        if let Some(tmpl) = &block.call_prefix {
            return Some(format!("{outer}{}", tmpl.replace("{name}", name)));
        }
        match &block.open {
            Opener::Pattern {
                opt_prefix,
                prefix,
                regex,
            } if !prefix.is_empty() => {
                if let Some((name_key, args_key)) = json_wrapper_keys(block.transform.as_ref())
                    && matches!(block.body, Body::Json(_))
                {
                    let open = opt_prefix
                        .as_deref()
                        .map(|opt| format!("{opt}{name}{prefix}"))
                        .filter(|c| matches!(block.open.strip(c), Some((_, r)) if r.is_empty()))
                        .or_else(|| {
                            matches!(block.open.strip(prefix), Some((_, r)) if r.is_empty())
                                .then(|| prefix.clone())
                        });
                    if let Some(open) = open {
                        let nk = serde_json::to_string(name_key).ok()?;
                        let ak = serde_json::to_string(args_key).ok()?;
                        let quoted = serde_json::to_string(name).ok()?;
                        return Some(format!("{outer}{open}{{{nk}:{quoted},{ak}:"));
                    }
                }
                let cand = if prefix.ends_with("<function=") {
                    format!("{prefix}{name}>")
                } else if regex.as_str().contains("<function=(?P<name>") {
                    format!("{prefix}\n<function={name}>\n")
                } else {
                    format!("{prefix}{name}")
                };
                let (caps, rest) = block.open.strip(&cand)?;
                if caps.get("name").map(String::as_str) != Some(name) || !rest.trim().is_empty() {
                    return None;
                }
                Some(format!("{outer}{cand}"))
            }
            Opener::Literal(opens) if matches!(block.body, Body::Json(_)) => {
                let open = opens.first()?;
                let (name_key, args_key) = json_wrapper_keys(block.transform.as_ref())?;
                let nk = serde_json::to_string(name_key).ok()?;
                let ak = serde_json::to_string(args_key).ok()?;
                let quoted = serde_json::to_string(name).ok()?;
                Some(format!("{outer}{open}{{{nk}: {quoted}, {ak}: "))
            }
            _ => None,
        }
    }
}

/// Splits an optional leading `(?:...)?` prefix from `pat`.
pub(super) fn split_opt_prefix(pat: &str) -> (Option<String>, String) {
    let prefix = literal_prefix(pat);
    if !prefix.is_empty() {
        return (None, prefix);
    }
    if pat.starts_with("(?:")
        && let Some(end) = matching_paren(pat, 0)
        && pat.as_bytes().get(end + 1) == Some(&b'?')
    {
        let opt = literal_prefix(&pat[3..end]);
        let req = literal_prefix(&pat[end + 2..]);
        return ((!opt.is_empty()).then_some(opt), req);
    }
    (None, String::new())
}

/// Field names `(name, arguments)` for a JSON-wrapped tool call.
pub(super) fn json_wrapper_keys(tmpl: Option<&Value>) -> Option<(&str, &str)> {
    let Some(tmpl) = tmpl else {
        return Some(("name", "arguments"));
    };
    let obj = tmpl.as_object()?;
    let func = match obj.get("function") {
        Some(Value::Object(inner)) => inner,
        None => obj,
        _ => return None,
    };
    if obj.get("id").is_some() {
        return None;
    }
    if obj
        .get("type")
        .is_some_and(|v| v.as_str() != Some("function"))
    {
        return None;
    }
    let name_key = content_field(func.get("name")?.as_str()?)?;
    let args_key = content_field(func.get("arguments")?.as_str()?)?;
    Some((name_key, args_key))
}

fn content_field(s: &str) -> Option<&str> {
    let field = s.strip_prefix("{content.")?.strip_suffix('}')?;
    (!field.is_empty() && !field.contains('.')).then_some(field)
}

pub(super) fn parse_tool(spec: &BlockSpec, text: &str, body_end: usize) -> Option<Vec<ToolCall>> {
    let (captures, rest) = spec.open.strip(&text[..body_end])?;
    let open_len = body_end - rest.len();
    let parsed = spec.body.parse(&text[open_len..], rest.len())?;
    let shaped = match &spec.transform {
        Some(tmpl) => apply_transform(tmpl, &captures, &parsed),
        None => parsed,
    };
    match shaped {
        Value::Array(items) => items.into_iter().map(to_call).collect(),
        one => to_call(one).map(|call| vec![call]),
    }
}

fn resolve_path(root: &Value, path: &str) -> Option<Value> {
    let mut cur = root;
    for seg in path.split('.') {
        cur = cur.get(seg)?;
    }
    Some(cur.clone())
}

fn apply_transform(tmpl: &Value, captures: &BTreeMap<String, String>, content: &Value) -> Value {
    match tmpl {
        Value::String(s) if s == "{content}" => content.clone(),
        Value::String(s) => {
            if let Some(key) = s.strip_prefix('{').and_then(|v| v.strip_suffix('}')) {
                if let Some(path) = key.strip_prefix("content.") {
                    return resolve_path(content, path).unwrap_or(Value::Null);
                }
                if let Some(val) = captures.get(key) {
                    return Value::String(val.clone());
                }
            }
            Value::String(s.clone())
        }
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(apply_transform(item, captures, content));
            }
            Value::Array(out)
        }
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                out.insert(k.clone(), apply_transform(v, captures, content));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn to_call(value: Value) -> Option<ToolCall> {
    let Value::Object(mut obj) = value else {
        return None;
    };
    let id = obj.remove("id").and_then(|v| match v {
        Value::String(s) => Some(s),
        _ => None,
    });
    let kind = obj
        .remove("type")
        .and_then(|v| match v {
            Value::String(s) => Some(s),
            _ => None,
        })
        .unwrap_or_else(|| "function".into());
    let func = match obj.remove("function") {
        Some(Value::Object(inner)) => inner,
        None => obj,
        _ => return None,
    };
    let name = func.get("name")?.as_str()?.to_string();
    let arguments = match func.get("arguments") {
        Some(Value::String(s)) => {
            serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone()))
        }
        Some(Value::Null) | None => Value::Object(Map::new()),
        Some(other) => other.clone(),
    };
    Some(ToolCall {
        id,
        kind,
        function: FunctionCall { name, arguments },
    })
}

pub(super) fn find_literal(text: &str, literals: &[String]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for s in literals {
        if let Some(at) = text.find(s.as_str())
            && best.is_none_or(|(b, _)| at < b)
        {
            best = Some((at, s.len()));
        }
    }
    best
}

/// Longest suffix of `buf` that prefixes any trigger.
pub(super) fn tail_hold(buf: &str, needles: &[&str]) -> usize {
    let mut hold = 0;
    for needle in needles {
        let limit = buf.len().min(needle.len().saturating_sub(1));
        for len in (1..=limit).rev() {
            let start = buf.len() - len;
            if buf.is_char_boundary(start) && needle.starts_with(&buf[start..]) {
                hold = hold.max(len);
                break;
            }
        }
    }
    hold
}
