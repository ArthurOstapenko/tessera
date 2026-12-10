//! Grammars that admit every answer the parsers and verifier admit.

use serde_json::{Map, Value, json};
use std::sync::Arc;
use tessera_engine::Guide;
use tessera_tasks::Error;
use tessera_tasks::api::Format;
use tessera_tasks::guided::Guides;

/// The three Magic Prompt calls.
#[derive(Clone, Copy)]
pub(super) enum CallKind {
    Brief,
    Caption,
    Edit,
}

/// Object with `keys` in any order, `rest` for others.
fn any_order(keys: &[(&str, Value)], rest: Value) -> Value {
    let mut patterns = Map::new();
    for (key, schema) in keys {
        patterns.insert(format!("^{key}$"), schema.clone());
    }
    json!({ "type": "object", "patternProperties": patterns, "additionalProperties": rest })
}

fn palette(most: usize) -> Value {
    let color = json!({ "type": "string", "pattern": "^#[0-9A-F]{6}$" });
    json!({ "type": "array", "maxItems": most, "items": color })
}

/// Verifier key order, then an optional `color_palette`.
fn style(order: [&str; 4]) -> Value {
    let mut props = Map::new();
    for key in order {
        props.insert(key.to_string(), json!({}));
    }
    props.insert("color_palette".into(), palette(16));
    json!({ "type": "object", "properties": props, "required": order,
        "additionalProperties": false })
}

fn caption_schema() -> Value {
    let any = json!({});
    let style = json!({ "anyOf": [
        style(["aesthetics", "lighting", "photo", "medium"]),
        style(["aesthetics", "lighting", "medium", "art_style"]),
    ] });
    let element = any_order(
        &[
            ("type", json!({ "enum": ["obj", "text"] })),
            ("bbox", any.clone()),
            ("text", any.clone()),
            ("desc", any.clone()),
            ("color_palette", palette(5)),
        ],
        json!(false),
    );
    let comp = json!({
        "type": "object",
        "properties": {
            "background": { "type": "string" },
            "elements": { "type": "array", "items": element }
        },
        "required": ["background", "elements"],
        "additionalProperties": false
    });
    any_order(
        &[
            ("aspect_ratio", any),
            ("high_level_description", json!({ "type": "string" })),
            ("style_description", style),
            ("compositional_deconstruction", comp),
        ],
        json!(false),
    )
}

fn edit_schema() -> Value {
    let text = json!({ "type": "string" });
    let entry = any_order(&[("type", text.clone()), ("desc", text.clone())], json!({}));
    let list = json!({ "type": "array", "items": entry });
    let caption = any_order(
        &[
            ("high_level_instruction", text),
            ("content_change_instructions", list.clone()),
            ("content_that_stay_the_same", list.clone()),
            ("style_change_instructions", list.clone()),
            ("style_that_stay_the_same", list),
        ],
        json!({}),
    );
    any_order(&[("instruction_caption", caption)], json!({}))
}

impl CallKind {
    /// The call's name in logs.
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Brief => "brief",
            Self::Caption => "caption",
            Self::Edit => "edit",
        }
    }

    fn format(self) -> Format {
        Format::Schema(match self {
            Self::Brief => any_order(&[("prompt", json!({ "type": "string" }))], json!({})),
            Self::Caption => caption_schema(),
            Self::Edit => edit_schema(),
        })
    }
}

/// Compiled grammars, forked for each call.
pub(super) struct GuideCache {
    vocab: Arc<dyn Guides>,
    compiled: [Box<dyn Guide>; 3],
}

impl GuideCache {
    pub(super) fn build(vocab: Arc<dyn Guides>) -> Result<Self, Error> {
        let compiled = [
            vocab.guide(&CallKind::Brief.format())?,
            vocab.guide(&CallKind::Caption.format())?,
            vocab.guide(&CallKind::Edit.format())?,
        ];
        Ok(Self { vocab, compiled })
    }

    /// A fresh guide for `kind`.
    pub(super) fn guide(&self, kind: CallKind) -> Result<Box<dyn Guide>, Error> {
        match self.compiled[kind as usize].fork() {
            Some(g) => Ok(g),
            None => self.vocab.guide(&kind.format()),
        }
    }
}
