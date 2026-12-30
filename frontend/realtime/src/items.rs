//! Conversation items from clients, and their encoded images.

use serde_json::Value;
use std::sync::Arc;
use tessera_chat::{Message, MessagePart};
use tessera_engine::VisualPrompt;
use tessera_tasks::Error;
use tessera_tasks::api::{EncodedImage, Generator};
use tessera_tasks::vision::{build_visual, decode_uri, expand_spans};

pub(crate) fn string(v: &Value, field: &str) -> Result<String, &'static str> {
    v[field]
        .as_str()
        .map(str::to_owned)
        .ok_or("expected a string")
}

/// A message, and the bytes of its images in order.
pub(crate) type Item = (Message, Vec<Vec<u8>>);

/// Reads a `conversation.item.create` item.
pub(crate) fn parse(item: &Value) -> Result<Item, &'static str> {
    if item["type"] == "function_call_output" {
        let mut msg = Message::text("tool", string(item, "output")?);
        msg.tool_call_id = Some(string(item, "call_id")?);
        return Ok((msg, Vec::new()));
    }
    let role = string(item, "role")?;
    if item["type"] != "message" || !matches!(role.as_str(), "system" | "user" | "assistant") {
        return Err("expected a user, assistant or system message");
    }
    let content = item["content"].as_array();
    read_parts(&role, content.ok_or("expected message content")?)
}

/// Reads content parts as a message from `role`.
pub(crate) fn read_parts(role: &str, content: &[Value]) -> Result<Item, &'static str> {
    let mut images = Vec::new();
    let mut parts = Vec::with_capacity(content.len());
    for part in content {
        match part["type"].as_str() {
            Some("text" | "input_text" | "output_text") => {
                let text = part["text"].as_str().ok_or("expected text")?.to_owned();
                parts.push(MessagePart::Text { text });
            }
            Some("input_image") => {
                if !matches!(role, "user" | "tool") {
                    return Err("input_image needs a user message or a tool output");
                }
                if !matches!(part["detail"], Value::Null | Value::String(_)) {
                    return Err("input_image detail must be a string");
                }
                let bytes = part["image_url"].as_str().and_then(|u| decode_uri(u).ok());
                let bytes = bytes.filter(|b| !b.is_empty());
                images.push(bytes.ok_or("input_image needs image_url as a base64 data URI")?);
                parts.push(MessagePart::ImageUrl {});
            }
            _ => return Err("expected a text or input_image part"),
        }
    }
    if !images.is_empty() {
        return Ok((Message::parts(role, parts), images));
    }
    let mut text = String::new();
    for part in &parts {
        if let MessagePart::Text { text: piece } = part {
            text.push_str(piece);
        }
    }
    Ok((Message::text(role, text), images))
}

/// The conversation's images, encoded once each.
#[derive(Clone, Default)]
pub(crate) struct Images {
    encoded: Vec<EncodedImage>,
    /// The last visual prompt, and the image order it has.
    last: Option<(Vec<usize>, Arc<VisualPrompt>)>,
}

impl Images {
    /// Encodes and keeps all of `images` within `context`, or none.
    pub fn encode(
        &mut self,
        tower: &dyn Generator,
        images: &[Vec<u8>],
        context: usize,
    ) -> Result<(), Error> {
        let kept: usize = self.encoded.iter().map(|e| e.len as usize).sum();
        let mut left = context.saturating_sub(kept);
        let mut encoded = Vec::with_capacity(images.len());
        for image in images {
            let image = tower.encode_image(image, left)?;
            left = left.saturating_sub(image.len as usize);
            encoded.push(image);
        }
        self.encoded.append(&mut encoded);
        Ok(())
    }

    /// Expands image tokens. Equal spans share one visual prompt.
    pub fn expand(
        &mut self,
        ids: Vec<u32>,
        order: &[usize],
    ) -> Result<(Vec<u32>, Option<Arc<VisualPrompt>>), Error> {
        if order.is_empty() {
            return Ok((ids, None));
        }
        let mut images = Vec::with_capacity(order.len());
        for &at in order {
            let image = self.encoded.get(at);
            images.push(image.ok_or("the chat template rendered an unknown image")?);
        }
        let (ids, spans) = expand_spans(ids, &images)?;
        if let Some((last, visual)) = &self.last
            && last == order
            && visual.spans == spans
        {
            return Ok((ids, Some(visual.clone())));
        }
        let visual = Arc::new(build_visual(&images, spans)?);
        self.last = Some((order.to_vec(), visual.clone()));
        Ok((ids, Some(visual)))
    }
}
