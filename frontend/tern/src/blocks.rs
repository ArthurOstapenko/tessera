//! The views of the transcript's blocks.

use crate::Msg;
use crate::state::Block;
use serde_json::Value;
use std::path::Path;
use std::time::Duration;
use tern_sdk::ui::{self, AskAlways, Bound, Extent, MessageSide, Token, Tone};
use tern_sdk::{Node, spans};

/// The node for one block.
pub(crate) fn view(block: &Block, now: Duration) -> Node<Msg> {
    match block {
        Block::Steps(steps) => steps.view(now),
        Block::Answer { text, live } => ui::md(text.as_str()).stream(*live).into(),
        Block::Records(records) => records_view(records),
        Block::File { path, blob } => file_view(path, blob.as_ref()).into(),
        Block::Note(text) => note_view(text).into(),
        Block::Ask { command, answer } => ask_view(command, *answer),
        Block::Shown(node) => node.clone(),
        Block::User(text) => ui::message()
            .side(MessageSide::End)
            .child(ui::md(text.as_str()))
            .into(),
    }
}

/// The node for one chat block. Answers are messages.
pub(crate) fn chat(block: &Block, now: Duration) -> Node<Msg> {
    match block {
        Block::Answer { text, live } => {
            let md = ui::md(text.as_str()).stream(*live);
            ui::message().child(md).into()
        }
        other => view(other, now),
    }
}

/// One flat object as facts, anything else as JSON.
fn records_view(records: &[Value]) -> Node<Msg> {
    if let [Value::Object(record)] = records
        && record.values().all(|v| !v.is_array() && !v.is_object())
    {
        let mut kv = ui::kv();
        for (k, v) in record {
            let value = match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            kv = kv.item(k.as_str(), ui::span(value).style(Token::Mono));
        }
        return kv.into();
    }
    ui::json(Value::Array(records.to_vec())).into()
}

/// The preview, when read, then the path.
fn file_view(path: &Path, blob: Option<&Result<String, ()>>) -> ui::Col<Msg> {
    let shown = path.display().to_string();
    let mut col = ui::col();
    if let Some(Ok(id)) = blob {
        let name = path.file_name().expect("a written file has a name");
        let image = ui::image()
            .blob(id.clone())
            .path(shown.clone())
            .alt(name.to_string_lossy().into_owned())
            .max(Bound::w(Extent::Ch(48.0)));
        col = col.child(image);
    }
    col.child(ui::text(spans![ui::span(shown).style(Token::Path)]))
}

/// A note: `warning` in its tone, anything else muted.
fn note_view(text: &str) -> ui::TextNode<Msg> {
    match text.strip_prefix("warning") {
        Some(rest) => ui::text(spans![
            ui::span("warning").style(Token::Warning),
            ui::span(rest.to_owned()),
        ]),
        None => ui::text(text.to_owned()).tone(Tone::Muted),
    }
}

fn ask_view(command: &str, answer: Option<bool>) -> Node<Msg> {
    let mut tool = ui::tool("bash")
        .title("Run")
        .target(command.to_owned())
        .target_kind(ui::TargetKind::Command);
    match answer {
        None => {
            tool = tool
                .status(ui::Status::Ask)
                .confirm(ui::ToolConfirm::Card)
                .ask(ui::Ask::new("Run this command?").always(AskAlways::Hidden))
                .on_action("allow", Msg::Allow)
                .on_action("deny", Msg::Deny);
        }
        Some(true) => {
            tool = tool.approved(ui::Approved::Once).status(ui::Status::Done);
        }
        Some(false) => {
            tool = tool
                .approved(ui::Approved::Denied)
                .status(ui::Status::Cancelled);
        }
    }
    tool.into()
}
