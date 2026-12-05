//! The `response_template` schema and its compiled blocks.

use super::ResponseParser;
use super::call::json_wrapper_keys;
use super::closer::{Closers, find_literals_for, tail_hold};
use super::json::parse_json;
use super::pattern::{TagDelims, split_opt_prefix};
use fancy_regex::Regex;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum Strings {
    One(String),
    Many(Vec<String>),
}

impl Strings {
    fn list(self) -> Vec<String> {
        match self {
            Strings::One(s) => vec![s],
            Strings::Many(v) => v,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub(super) struct ContentArgs {
    #[serde(default)]
    pub(super) string_delims: Vec<[String; 2]>,
    #[serde(default)]
    pub(super) unquoted_keys: bool,
    /// `tags` content: a regex with `key` and `value` groups.
    #[serde(alias = "tag_pattern")]
    pub(super) pattern: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct FieldSpec {
    open: Option<Strings>,
    open_pattern: Option<String>,
    close: Option<Strings>,
    close_pattern: Option<String>,
    content: Option<String>,
    #[serde(default)]
    content_args: ContentArgs,
    transform: Option<Value>,
    /// Wraps a run of calls. Text between calls is dropped.
    outer: Option<[String; 2]>,
    /// Template with `{name}` for forced calls.
    call_prefix: Option<String>,
    /// Ends of text-block openers whose blocks may hold a call.
    in_text: Option<Vec<String>>,
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct ResponseTemplate {
    #[serde(default)]
    fields: BTreeMap<String, FieldSpec>,
    /// Jinja that lists `tools` when the chat template does not.
    tool_prompt: Option<String>,
    /// Prompt ends that skip thinking: without tools, then with.
    thinking_off: Option<[String; 2]>,
    /// Thinking tokens a reply may spend after the tools end.
    thinking_off_budget: Option<u32>,
}

#[derive(Deserialize)]
pub(super) struct ConfigFile {
    pub(super) response_template: Option<ResponseTemplate>,
}

#[derive(Clone)]
pub(super) enum Opener {
    /// Any one of these strings.
    Literal(Vec<String>),
    Pattern {
        opt_prefix: Option<String>,
        prefix: String,
        regex: Regex,
    },
}

impl Opener {
    pub(super) fn compile(
        open: Option<Strings>,
        pattern: Option<String>,
    ) -> Result<Option<Self>, Box<dyn Error + Send + Sync>> {
        if let Some(pat) = pattern {
            let (opt_prefix, prefix) = split_opt_prefix(&pat);
            let regex = Regex::new(&pat)?;
            return Ok(Some(Opener::Pattern {
                opt_prefix,
                prefix,
                regex,
            }));
        }
        let mut opens = open.map(Strings::list).unwrap_or_default();
        opens.retain(|s| !s.is_empty());
        Ok((!opens.is_empty()).then_some(Opener::Literal(opens)))
    }

    /// The literals, or the pattern's source.
    pub(super) fn source(&self) -> Vec<&str> {
        match self {
            Opener::Literal(opens) => opens.iter().map(String::as_str).collect(),
            Opener::Pattern { regex, .. } => vec![regex.as_str()],
        }
    }

    pub(super) fn triggers(&self) -> Vec<&str> {
        match self {
            Opener::Literal(opens) => opens.iter().map(String::as_str).collect(),
            Opener::Pattern { prefix, .. } if !prefix.is_empty() => vec![prefix.as_str()],
            Opener::Pattern { .. } => Vec::new(),
        }
    }

    pub(super) fn find_for(&self, text: &str, eof: bool) -> Option<(usize, usize)> {
        match self {
            Opener::Literal(opens) => find_literals_for(text, opens, eof),
            Opener::Pattern {
                opt_prefix: None,
                prefix,
                ..
            } if !prefix.is_empty() => text.find(prefix.as_str()).map(|at| (at, 0)),
            Opener::Pattern { regex, .. } => {
                regex.find(text).ok().flatten().map(|m| (m.start(), 0))
            }
        }
    }

    /// Trailing bytes held to match this opener across chunks.
    pub(super) fn hold(&self, buf: &str) -> usize {
        match self {
            Opener::Literal(opens) => {
                let needles: Vec<&str> = opens.iter().map(String::as_str).collect();
                tail_hold(buf, &needles)
            }
            Opener::Pattern {
                opt_prefix, prefix, ..
            } => {
                let mut needles = Vec::new();
                if !prefix.is_empty() {
                    needles.push(prefix.as_str());
                }
                if let Some(opt) = opt_prefix {
                    needles.push(opt.as_str());
                }
                let mut keep = tail_hold(buf, &needles);
                if let Some(opt) = opt_prefix {
                    if let Some(at) = buf.rfind(opt.as_str()) {
                        keep = keep.max(buf.len() - at);
                    }
                    if !prefix.is_empty()
                        && let Some(at) = buf.rfind(prefix.as_str())
                    {
                        keep = keep.max(buf.len() - at);
                    }
                }
                keep
            }
        }
    }

    /// Earliest byte offset where a block closer can match.
    pub(super) fn min_close_offset(&self, text: &str) -> usize {
        let floor = text.chars().next().map_or(0, char::len_utf8);
        match self {
            Opener::Literal(opens) => opens
                .iter()
                .find(|s| text.starts_with(s.as_str()))
                .map_or(floor, String::len),
            Opener::Pattern {
                opt_prefix: None,
                prefix,
                ..
            } if !prefix.is_empty() && text.starts_with(prefix) => prefix.len(),
            Opener::Pattern { .. } => floor,
        }
    }

    /// Strips the opener at byte zero and returns captures.
    pub(super) fn strip<'a>(&self, block: &'a str) -> Option<(BTreeMap<String, String>, &'a str)> {
        match self {
            Opener::Literal(opens) => {
                let rest = opens.iter().find_map(|s| block.strip_prefix(s.as_str()))?;
                Some((BTreeMap::new(), rest))
            }
            Opener::Pattern { regex, .. } => {
                let caps = regex.captures(block).ok()??;
                let whole = caps.get(0)?;
                if whole.start() != 0 {
                    return None;
                }
                let mut map = BTreeMap::new();
                for name in regex.capture_names().flatten() {
                    if let Some(m) = caps.name(name) {
                        map.insert(name.to_string(), m.as_str().to_string());
                    }
                }
                Some((map, &block[whole.end()..]))
            }
        }
    }
}

pub(super) type StringArgs = BTreeMap<String, BTreeSet<String>>;

fn is_str_prop(prop: &Value) -> bool {
    match prop.get("type") {
        Some(Value::String(t)) => t == "string",
        Some(Value::Array(ts)) => !ts.is_empty() && ts.iter().all(|v| v.as_str() == Some("string")),
        _ => false,
    }
}

pub(super) fn string_args(tools: &[Value]) -> StringArgs {
    let mut out = StringArgs::new();
    for tool in tools {
        let func = tool.get("function").unwrap_or(tool);
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            continue;
        };
        let Some(props) = func
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object)
        else {
            continue;
        };
        for (key, prop) in props {
            if is_str_prop(prop) {
                out.entry(name.to_string()).or_default().insert(key.clone());
            }
        }
    }
    out
}

/// How a block's body becomes a value.
#[derive(Clone)]
pub(super) enum Body {
    Text,
    Json(ContentArgs),
    /// One object entry per `key`/`value` match.
    Tags {
        regex: Regex,
        delims: Option<TagDelims>,
    },
}

impl Body {
    pub(super) fn compile(
        kind: Option<&str>,
        args: ContentArgs,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        Ok(match kind {
            Some("json") => Body::Json(args),
            Some("tags" | "xml-inline" | "xml_params") => {
                let raw = args
                    .pattern
                    .ok_or("tags content needs content_args.pattern")?;
                let pat = if raw.starts_with("(?") {
                    raw
                } else {
                    format!("(?s){raw}")
                };
                let delims = TagDelims::from_pattern(&pat);
                Body::Tags {
                    regex: Regex::new(&pat)?,
                    delims,
                }
            }
            _ => Body::Text,
        })
    }

    pub(super) fn parse(
        &self,
        full: &str,
        body_len: usize,
        keep: Option<&BTreeSet<String>>,
    ) -> Option<Value> {
        let body = &full[..body_len];
        match self {
            Body::Text => Some(Value::String(body.to_string())),
            Body::Json(args) => parse_json(body.trim(), args),
            Body::Tags { regex, .. } => {
                let mut map = Map::new();
                let mut pos = 0;
                while pos < body_len {
                    let from_full = if full.len() > body_len {
                        next_tag(regex, full, pos, body_len)?
                    } else {
                        None
                    };
                    let from_body = next_tag(regex, body, pos, body_len)?;
                    let Some((_, end, key, raw)) = (match (from_full, from_body) {
                        (Some(f), Some(b)) if b.0 < f.0 => Some(b),
                        (Some(f), _) => Some(f),
                        (None, b) => b,
                    }) else {
                        break;
                    };
                    // Keep schema-typed strings unparsed.
                    let val = if keep.is_some_and(|keys| keys.contains(key)) {
                        Value::String(raw.to_string())
                    } else {
                        serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
                    };
                    map.insert(key.to_string(), val);
                    pos = end.max(pos + body[pos..].chars().next().map_or(1, char::len_utf8));
                }
                Some(Value::Object(map))
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct BlockSpec {
    pub(super) open: Opener,
    pub(super) close: Closers,
    pub(super) body: Body,
    pub(super) transform: Option<Value>,
    pub(super) outer: Option<[String; 2]>,
    pub(super) call_prefix: Option<String>,
    pub(super) in_text: Option<Vec<String>>,
}

impl ResponseParser {
    pub(super) fn compile(
        template: ResponseTemplate,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let mut thinking = None;
        let mut content = None;
        let mut tool_calls = None;
        let mut content_close = Closers::empty();
        for (name, spec) in template.fields {
            let raw_close: Vec<String> = spec
                .close
                .map(Strings::list)
                .unwrap_or_default()
                .into_iter()
                .filter(|s| !s.is_empty())
                .collect();
            let close = Closers::compile(raw_close, spec.close_pattern)?;
            if name != "tool_calls" && spec.in_text.is_some() {
                return Err(format!("{name}: in_text belongs to tool_calls").into());
            }
            if name == "content" {
                match Opener::compile(spec.open, spec.open_pattern)? {
                    Some(open) => {
                        content = Some(BlockSpec {
                            open,
                            close,
                            body: Body::Text,
                            transform: None,
                            outer: None,
                            call_prefix: None,
                            in_text: None,
                        });
                    }
                    None => content_close = close,
                }
                continue;
            }
            let Some(open) = Opener::compile(spec.open, spec.open_pattern)? else {
                if spec.in_text.is_some_and(|ends| !ends.is_empty()) {
                    return Err(format!("{name}: in_text needs an opener").into());
                }
                continue;
            };
            let block = BlockSpec {
                open,
                close,
                body: Body::compile(spec.content.as_deref(), spec.content_args)?,
                transform: spec.transform,
                outer: spec.outer.filter(|[o, c]| !o.is_empty() && !c.is_empty()),
                call_prefix: spec.call_prefix.filter(|s| !s.is_empty()),
                in_text: spec.in_text,
            };
            match name.as_str() {
                "thinking" | "reasoning_content" => thinking = Some(block),
                "tool_calls" => tool_calls = Some(block),
                _ => {}
            }
        }
        let parser = Self {
            thinking,
            content,
            tool_calls,
            content_close,
            string_args: std::sync::Arc::default(),
            tool_prompt: template.tool_prompt,
            thinking_off: template.thinking_off,
            thinking_off_budget: template.thinking_off_budget,
        };
        let in_text = parser.tool_calls.as_ref().and_then(|t| t.in_text.as_ref());
        if in_text.is_some_and(|ends| ends.iter().any(String::is_empty)) {
            return Err("in_text entries must not be empty".into());
        }
        if in_text.is_some_and(|ends| !ends.is_empty()) && !parser.hosts_fit() {
            let shape = "a literal or (?:HEAD[^<]*)?TRIGGER call opener";
            return Err(format!("in_text needs {shape}, shared closers, call objects").into());
        }
        Ok(parser)
    }

    /// Whether text blocks here can hold calls, for `in_text`.
    pub(super) fn hosts_fit(&self) -> bool {
        let (Some(text), Some(calls)) = (&self.content, &self.tool_calls) else {
            return false;
        };
        let closers = text.close.literals().filter(|c| !c.is_empty());
        let plain =
            matches!(&calls.body, Body::Json(a) if a.string_delims.is_empty() && !a.unquoted_keys);
        let objects = calls
            .transform
            .as_ref()
            .and_then(|t| json_wrapper_keys(Some(t)));
        // Each text opener must differ from the start of others.
        let distinct = match &text.open {
            Opener::Literal(opens) => !opens
                .iter()
                .any(|a| opens.iter().any(|b| a != b && b.starts_with(a.as_str()))),
            Opener::Pattern { .. } => true,
        };
        closers.is_some()
            && closers == calls.close.literals()
            && plain
            && plain_opener(&calls.open)
            && objects.is_some()
            && calls.outer.is_none()
            && distinct
    }
}

/// Whether `open` is one literal or `(?:HEAD[^<]*)?TRIGGER`.
fn plain_opener(open: &Opener) -> bool {
    match open {
        Opener::Literal(opens) => opens.len() == 1,
        Opener::Pattern {
            opt_prefix: Some(head),
            prefix,
            regex,
        } => {
            let shape = format!("(?:{}[^<]*)?{}", escaped(head), escaped(prefix));
            let lone = |s: &str| s.starts_with('<') && !s[1..].contains('<');
            let apart = !prefix.starts_with(head.as_str()) && !head.starts_with(prefix.as_str());
            lone(head) && lone(prefix) && apart && regex.as_str() == shape
        }
        Opener::Pattern { .. } => false,
    }
}

/// `text` with regex metacharacters escaped.
fn escaped(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if "\\()[]{}.*+?|^$".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Next tag capture bounded inside `body_len`.
fn next_tag<'a>(
    regex: &Regex,
    text: &'a str,
    pos: usize,
    body_len: usize,
) -> Option<Option<(usize, usize, &'a str, &'a str)>> {
    let Some(caps) = regex.captures_from_pos(text, pos).ok()? else {
        return Some(None);
    };
    let whole = caps.get(0)?;
    if whole.start() >= body_len {
        return Some(None);
    }
    let (key, value) = (caps.name("key")?, caps.name("value")?);
    if key.end() > body_len || value.end() > body_len {
        return Some(None);
    }
    Some(Some((
        whole.start(),
        whole.end(),
        key.as_str(),
        value.as_str(),
    )))
}
