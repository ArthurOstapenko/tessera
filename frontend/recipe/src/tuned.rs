//! Tuned fields as a TOML recipe or an overlay entry.

use crate::{Error, Recipe};
use serde_json::{Map, Value, json};
use std::path::Path;
use toml_edit::{Array, DocumentMut, InlineTable, Item, Table};

/// Merges tuned fields onto `base`, keeping its order and comments.
pub fn tuned_toml(base: Option<&str>, patch: &Value) -> Result<String, Error> {
    let path = Path::new("recipe.toml");
    let mut doc: DocumentMut = base
        .unwrap_or("")
        .parse()
        .map_err(|e| Error::Tuned(format!("base recipe: {e}")))?;
    let Value::Object(parts) = patch else {
        return Err(Error::Tuned("the patch must be a table".into()));
    };
    for (key, part) in parts {
        let fields = match part {
            Value::Null => continue,
            Value::Object(map) if map.is_empty() => continue,
            Value::Object(map) => map,
            _ => return Err(Error::Tuned(format!("`{key}` must be a table"))),
        };
        let entry = doc.entry(key).or_insert(Item::Table(Table::new()));
        let table = entry
            .as_table_like_mut()
            .ok_or_else(|| Error::Tuned(format!("`{key}` in the base is not a table")))?;
        for (name, val) in fields {
            set_field(table, name, val);
        }
    }
    let text = doc.to_string();
    if base.is_some() {
        Recipe::parse(&text, path)?;
    }
    Ok(text)
}

/// Where a tuned overlay entry applies.
pub struct TunedScope<'a> {
    /// The recipe name. Its slug is the model id.
    pub model: &'a str,
    pub backend: &'a str,
    /// Ranks the tune ran on.
    pub nodes: u32,
    pub arch: &'a str,
    /// Absent when the recipe has no variants.
    pub variant: Option<&'a str>,
    /// Serve fields the recipe states itself.
    pub stated: &'a Map<String, Value>,
}

/// Serve fields the engine needs together.
const KV_FIELDS: [&str; 4] = ["kv_cache_tokens", "slots", "max_model_len", "kv_dtype"];

/// Adds `patch` to the overlay `existing`, replacing the same scope.
pub fn tuned_overlay(
    existing: Option<&str>,
    at: &TunedScope,
    patch: &Value,
    note: &str,
) -> Result<String, Error> {
    let bad = |what: &str| Error::Tuned(format!("overlay: {what}"));
    let id = model_id(at.model);
    let mut doc = match existing.filter(|t| !t.trim().is_empty()) {
        Some(text) => serde_json::from_str::<Value>(text).map_err(|e| bad(&e.to_string()))?,
        None => json!({"schema": "2.0.1", "kind": "overlays", "model_id": id, "overlays": {}}),
    };
    if doc["kind"] != "overlays" || doc["model_id"] != id {
        return Err(bad(&format!(
            "the file is not an overlay document for `{id}`"
        )));
    }
    let Value::Object(parts) = patch else {
        return Err(Error::Tuned("the patch must be a table".into()));
    };
    let mut scope = json!({"nodes": at.nodes});
    if let Some(variant) = at.variant {
        scope["variant"] = json!(variant);
    }
    let mut entry = json!({"for": scope, "note": note});
    for key in ["lower", "serve", "draft"] {
        match parts.get(key) {
            None | Some(Value::Null) => {}
            Some(Value::Object(map)) if map.is_empty() => {}
            Some(table @ Value::Object(_)) => entry[key] = table.clone(),
            Some(_) => return Err(Error::Tuned(format!("`{key}` must be a table"))),
        }
    }
    let mut serve = entry["serve"].as_object().cloned().unwrap_or_default();
    let known = |serve: &Map<String, Value>, key: &str| {
        serve
            .get(key)
            .or_else(|| at.stated.get(key))
            .filter(|v| !v.is_null())
            .cloned()
    };
    if known(&serve, "kv_cache_tokens").is_some() {
        for key in KV_FIELDS {
            if let Some(value) = known(&serve, key) {
                serve.insert(key.into(), value);
            }
        }
        entry["serve"] = Value::Object(serve);
    }
    let mut slot = &mut doc;
    for key in ["overlays", at.backend, "overlays", at.arch, "scoped"] {
        let fresh = || {
            if key == "scoped" {
                json!([])
            } else {
                json!({})
            }
        };
        let map = slot
            .as_object_mut()
            .ok_or_else(|| bad("a node is not a table"))?;
        slot = map.entry(key).or_insert_with(fresh);
    }
    let scoped = slot
        .as_array_mut()
        .ok_or_else(|| bad("`scoped` is not a list"))?;
    scoped.retain(|old| old["for"] != entry["for"]);
    scoped.push(entry);
    let text = serde_json::to_string_pretty(&doc).map_err(|e| bad(&e.to_string()))?;
    Ok(text + "\n")
}

/// `name` within the schema's `^[a-z0-9][a-z0-9.-]*$`.
fn model_id(name: &str) -> String {
    let slug: String = name
        .to_ascii_lowercase()
        .chars()
        .map(|c| match c {
            'a'..='z' | '0'..='9' | '.' | '-' => c,
            _ => '-',
        })
        .collect();
    match slug.trim_start_matches(['.', '-']) {
        "" => "recipe".into(),
        id => id.into(),
    }
}

fn set_field(table: &mut dyn toml_edit::TableLike, name: &str, val: &Value) {
    match val {
        Value::Null => {
            table.remove(name);
        }
        Value::Object(map) => {
            if table.get(name).is_none_or(|i| !i.is_table_like()) {
                let mut sub = Table::new();
                sub.set_implicit(false);
                table.insert(name, Item::Table(sub));
            }
            if let Some(sub) = table.get_mut(name).and_then(Item::as_table_like_mut) {
                for (k, v) in map {
                    set_field(sub, k, v);
                }
            }
        }
        Value::Array(items) if items.iter().all(Value::is_array) => {
            let mut rows = Array::new();
            for row in items {
                let mut one = to_edit(row);
                one.decor_mut().set_prefix("\n  ");
                rows.push_formatted(one);
            }
            rows.set_trailing("\n");
            rows.set_trailing_comma(true);
            table.insert(name, Item::Value(rows.into()));
        }
        _ => {
            table.insert(name, Item::Value(to_edit(val)));
        }
    }
}

fn to_edit(v: &Value) -> toml_edit::Value {
    match v {
        Value::Bool(b) => (*b).into(),
        Value::Number(n) => match n.as_i64() {
            Some(i) => i.into(),
            None => n.as_f64().unwrap_or(0.0).into(),
        },
        Value::String(s) => s.as_str().into(),
        Value::Array(items) => items
            .iter()
            .filter(|x| !x.is_null())
            .map(to_edit)
            .collect::<Array>()
            .into(),
        Value::Object(map) => {
            let mut t = InlineTable::new();
            for (k, x) in map.iter().filter(|(_, x)| !x.is_null()) {
                t.insert(k, to_edit(x));
            }
            t.into()
        }
        Value::Null => "".into(),
    }
}
