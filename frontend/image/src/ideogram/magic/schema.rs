//! Grammars of the trained answers, keys in verifier order.

use super::{INSTR_ENTRY_ORDER, INSTR_KEY_ORDER};
use crate::ideogram::verifier::{ELEM_PALETTE_MAX, STYLE_PALETTE_MAX};
use serde_json::{Map, Value, json};
use std::sync::Arc;
use tessera_engine::Guide;
use tessera_tasks::Error;
use tessera_tasks::api::Format;
use tessera_tasks::guided::Guides;

/// The three Magic Prompt calls.
#[derive(Clone, Copy)]
pub(crate) enum CallKind {
    Brief,
    Caption,
    Edit,
}

/// An object of `props` in this order, `required` among them.
fn object(props: Vec<(&str, Value)>, required: &[&str]) -> Value {
    let mut map = Map::new();
    for (key, schema) in props {
        map.insert(key.to_string(), schema);
    }
    json!({ "type": "object", "properties": map, "required": required,
        "additionalProperties": false })
}

fn string() -> Value {
    json!({ "type": "string" })
}

fn palette(most: usize) -> Value {
    let color = json!({ "type": "string", "pattern": "^#[0-9A-F]{6}$" });
    json!({ "type": "array", "maxItems": most, "items": color })
}

/// Verifier key order, then an optional `color_palette`.
fn style(order: [&str; 4]) -> Value {
    let mut props: Vec<_> = order.iter().map(|&k| (k, json!({}))).collect();
    props.push(("color_palette", palette(STYLE_PALETTE_MAX)));
    object(props, &order)
}

/// One element kind. The `text` field belongs to `text` elements.
fn element(kind: &str) -> Value {
    let coord = json!({ "type": "integer", "minimum": 0, "maximum": 1000 });
    let bbox = json!({ "type": "array", "items": coord, "minItems": 4, "maxItems": 4 });
    let mut props = vec![("type", json!({ "const": kind })), ("bbox", bbox)];
    let required: &[&str] = match kind {
        "text" => &["type", "text", "desc"],
        _ => &["type", "desc"],
    };
    if kind == "text" {
        props.push(("text", string()));
    }
    props.push(("desc", string()));
    props.push(("color_palette", palette(ELEM_PALETTE_MAX)));
    object(props, required)
}

fn caption_schema() -> Value {
    let style = json!({ "anyOf": [
        style(["aesthetics", "lighting", "photo", "medium"]),
        style(["aesthetics", "lighting", "medium", "art_style"]),
    ] });
    let items = json!({ "anyOf": [element("obj"), element("text")] });
    let elements = json!({ "type": "array", "items": items });
    let comp = object(
        vec![("background", string()), ("elements", elements)],
        &["background", "elements"],
    );
    let props = vec![
        ("aspect_ratio", string()),
        ("high_level_description", string()),
        ("style_description", style),
        ("compositional_deconstruction", comp),
    ];
    object(props, &["compositional_deconstruction"])
}

fn edit_schema() -> Value {
    let entry = INSTR_ENTRY_ORDER.iter().map(|&k| (k, string())).collect();
    let list = json!({ "type": "array", "items": object(entry, INSTR_ENTRY_ORDER) });
    let mut fields = vec![(INSTR_KEY_ORDER[0], string())];
    for &key in &INSTR_KEY_ORDER[1..] {
        fields.push((key, list.clone()));
    }
    let caption = object(fields, INSTR_KEY_ORDER);
    // The adapter writes an object, unlike its prompt's string.
    let ratio = object(vec![("aspect_ratio", string())], &["aspect_ratio"]);
    let canvas = json!({ "anyOf": [ratio, string()] });
    let props = vec![("target_canvas", canvas), ("instruction_caption", caption)];
    object(props, &["instruction_caption"])
}

/// Minified JSON in the adapter's format.
fn compact(mut schema: Value) -> Value {
    schema["x-guidance"] = json!({ "whitespace_flexible": false });
    schema
}

impl CallKind {
    /// The call's name in logs.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Brief => "brief",
            Self::Caption => "caption",
            Self::Edit => "edit",
        }
    }

    fn format(self) -> Format {
        Format::Schema(compact(match self {
            Self::Brief => object(
                vec![("aspect_ratio", string()), ("prompt", string())],
                &["prompt"],
            ),
            Self::Caption => caption_schema(),
            Self::Edit => edit_schema(),
        }))
    }
}

/// Compiled grammars, forked for each call.
pub(crate) struct GuideCache {
    vocab: Arc<dyn Guides>,
    compiled: [Box<dyn Guide>; 3],
}

impl GuideCache {
    pub(crate) fn build(vocab: Arc<dyn Guides>) -> Result<Self, Error> {
        let compiled = [
            vocab.guide(&CallKind::Brief.format())?,
            vocab.guide(&CallKind::Caption.format())?,
            vocab.guide(&CallKind::Edit.format())?,
        ];
        Ok(Self { vocab, compiled })
    }

    /// A fresh guide for `kind`.
    pub(crate) fn guide(&self, kind: CallKind) -> Result<Box<dyn Guide>, Error> {
        match self.compiled[kind as usize].fork() {
            Some(g) => Ok(g),
            None => self.vocab.guide(&kind.format()),
        }
    }
}
