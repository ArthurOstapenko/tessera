//! The `response_template` schema and its compiled blocks.

use super::ResponseParser;
use super::closer::{Closers, tail_hold};
use super::json::parse_json;
use super::pattern::{TagDelims, split_opt_prefix};
use fancy_regex::Regex;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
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
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct ResponseTemplate {
    #[serde(default)]
    fields: BTreeMap<String, FieldSpec>,
    /// Jinja that lists `tools` when the chat template does not.
    tool_prompt: Option<String>,
    /// Prompt ends that skip thinking: without tools, then with.
    thinking_off: Option<[String; 2]>,
    /// Tokens a reply may not hold after the tools end.
    #[serde(default)]
    thinking_ban: Vec<String>,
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

    pub(super) fn triggers(&self) -> Vec<&str> {
        match self {
            Opener::Literal(opens) => opens.iter().map(String::as_str).collect(),
            Opener::Pattern { prefix, .. } if !prefix.is_empty() => vec![prefix.as_str()],
            Opener::Pattern { .. } => Vec::new(),
        }
    }

    pub(super) fn find(&self, text: &str) -> Option<(usize, usize)> {
        match self {
            Opener::Literal(opens) => find_literal(text, opens),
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

    pub(super) fn parse(&self, full: &str, body_len: usize) -> Option<Value> {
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
                    // A value that parses as JSON keeps its type.
                    let val = serde_json::from_str(raw)
                        .unwrap_or_else(|_| Value::String(raw.to_string()));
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
                        });
                    }
                    None => content_close = close,
                }
                continue;
            }
            let Some(open) = Opener::compile(spec.open, spec.open_pattern)? else {
                continue;
            };
            let block = BlockSpec {
                open,
                close,
                body: Body::compile(spec.content.as_deref(), spec.content_args)?,
                transform: spec.transform,
                outer: spec.outer.filter(|[o, c]| !o.is_empty() && !c.is_empty()),
                call_prefix: spec.call_prefix.filter(|s| !s.is_empty()),
            };
            match name.as_str() {
                "thinking" | "reasoning_content" => thinking = Some(block),
                "tool_calls" => tool_calls = Some(block),
                _ => {}
            }
        }
        Ok(Self {
            thinking,
            content,
            tool_calls,
            content_close,
            tool_prompt: template.tool_prompt,
            thinking_off: template.thinking_off,
            thinking_ban: template.thinking_ban,
        })
    }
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
