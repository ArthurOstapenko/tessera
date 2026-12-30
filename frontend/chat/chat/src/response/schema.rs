//! Tool parameter schema hints for typed XML tag arguments.

use serde_json::Value;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::ptr;

/// Schema type hint for a tool argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ArgType {
    String,
    /// A string, or `null` for the bare word.
    StringOrNull,
    Boolean,
}

pub(super) type ArgTypes = BTreeMap<String, BTreeMap<String, ArgType>>;

/// Hints by schema node address, `None` while still open.
type Seen = HashMap<*const Value, Option<ArgType>>;

fn is_null_prop(prop: &Value) -> bool {
    prop.get("type").and_then(Value::as_str) == Some("null")
}

/// The local `$ref` target of `prop` in `root`.
fn ref_target<'a>(root: &'a Value, prop: &Value) -> Option<&'a Value> {
    root.pointer(prop.get("$ref")?.as_str()?.strip_prefix('#')?)
}

/// The `$ref` target and `anyOf`, `oneOf`, `allOf` branches.
fn parts<'a>(root: &'a Value, prop: &'a Value) -> impl Iterator<Item = &'a Value> {
    let lists = ["anyOf", "oneOf", "allOf"].into_iter();
    let lists = lists.filter_map(move |key| prop.get(key)?.as_array());
    ref_target(root, prop).into_iter().chain(lists.flatten())
}

/// Types each node once, with an explicit stack.
fn prop_type<'a>(root: &'a Value, prop: &'a Value, seen: &mut Seen) -> Option<ArgType> {
    let mut stack = vec![(prop, false)];
    while let Some((node, ready)) = stack.pop() {
        let key = ptr::from_ref(node);
        if ready {
            let kind = node_type(root, node, seen);
            seen.insert(key, kind);
        } else if let Entry::Vacant(slot) = seen.entry(key) {
            slot.insert(None);
            stack.push((node, true));
            stack.extend(parts(root, node).map(|part| (part, false)));
        }
    }
    seen[&ptr::from_ref(prop)]
}

/// Hint of `prop` from its keywords and typed parts.
fn node_type(root: &Value, prop: &Value, seen: &Seen) -> Option<ArgType> {
    if let Some(t) = prop.get("type") {
        return match t {
            Value::String(s) if s == "string" => Some(ArgType::String),
            Value::String(s) if s == "boolean" => Some(ArgType::Boolean),
            Value::Array(ts) if !ts.is_empty() => {
                let non_null: Vec<_> = ts.iter().filter(|v| v.as_str() != Some("null")).collect();
                let all = |name| non_null.iter().all(|v| v.as_str() == Some(name));
                let nullable = non_null.len() < ts.len();
                match (non_null.is_empty(), all("string"), all("boolean")) {
                    (false, true, _) => Some(string_hint(nullable)),
                    (false, _, true) => Some(ArgType::Boolean),
                    _ => None,
                }
            }
            _ => None,
        };
    }
    let hint = |part: &Value| seen.get(&ptr::from_ref(part)).copied().flatten();
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = prop.get(key).and_then(Value::as_array) {
            let non_null: Vec<_> = branches.iter().filter(|b| !is_null_prop(b)).collect();
            let all = |kind| non_null.iter().all(|&b| hint(b) == Some(kind));
            let nullable = non_null.len() < branches.len();
            if !non_null.is_empty() && all(ArgType::Boolean) {
                return Some(ArgType::Boolean);
            }
            if !non_null.is_empty() && all(ArgType::String) {
                return Some(string_hint(nullable));
            }
        }
    }
    // Values match the `$ref` target and every `allOf` branch.
    if let Some(kind) = ref_target(root, prop).and_then(hint) {
        return Some(kind);
    }
    let all_of = prop.get("allOf").and_then(Value::as_array);
    if let Some(kind) = all_of.into_iter().flatten().find_map(hint) {
        return Some(kind);
    }
    // A string enum takes strings, and `null` if listed.
    let values = prop.get("enum").and_then(Value::as_array)?;
    let strings = values.iter().filter(|v| v.is_string()).count();
    let nulls = values.iter().filter(|v| v.is_null()).count();
    (strings > 0 && strings + nulls == values.len()).then(|| string_hint(nulls > 0))
}

fn string_hint(nullable: bool) -> ArgType {
    match nullable {
        true => ArgType::StringOrNull,
        false => ArgType::String,
    }
}

/// Collects string and boolean parameter hints from OpenAI `tools`.
pub(super) fn arg_types(tools: &[Value]) -> ArgTypes {
    let mut out = ArgTypes::new();
    for tool in tools {
        let func = tool.get("function").unwrap_or(tool);
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            continue;
        };
        let hints = out.entry(name.to_string()).or_default();
        let root = &func["parameters"];
        let Some(props) = root.get("properties").and_then(Value::as_object) else {
            continue;
        };
        let mut seen = Seen::new();
        for (key, prop) in props {
            if let Some(kind) = prop_type(root, prop, &mut seen) {
                hints.insert(key.clone(), kind);
            }
        }
    }
    out
}

/// Whether `raw` is the word `null` between blanks.
pub(super) fn is_null_word(raw: &str) -> bool {
    raw.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r')) == "null"
}

/// Parses a JSON boolean literal, accepting ASCII case variants.
pub(super) fn parse_bool_literal(raw: &str) -> Option<bool> {
    let trimmed = raw.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r'));
    if trimmed.eq_ignore_ascii_case("true") {
        Some(true)
    } else if trimmed.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}
