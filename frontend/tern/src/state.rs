//! The views' state: the transcript and the flags.

use crate::steps::Steps;
use crate::{Msg, blocks};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tern_sdk::{Input, Node, View};
use tessera_engine::progress::Event;
use tessera_tasks::task::Value;

/// One part of the transcript.
pub(crate) enum Block {
    Steps(Steps),
    Answer(String),
    Records(Vec<Value>),
    /// A file the task wrote. `blob` holds its preview.
    File {
        path: PathBuf,
        blob: Option<Result<String, ()>>,
    },
    Note(String),
    /// A command waiting for a yes or no.
    Ask {
        command: String,
        answer: Option<bool>,
    },
    /// A result with its own view.
    Shown(Node<Msg>),
}

/// A block and its last built node.
struct Entry {
    block: Block,
    /// `None` when a reducer changed the block.
    built: Option<Node<Msg>>,
}

/// The transcript, and the flags the UI loop reads.
#[derive(Default)]
pub(crate) struct State {
    entries: Vec<Entry>,
    /// The index of the last `Ask` block.
    ask: Option<usize>,
    /// The command returned.
    pub(crate) done: bool,
    /// The person asked to stop.
    pub(crate) quit: bool,
    /// The command asked to close the views.
    pub(crate) leave: bool,
    /// The views closed after `leave`.
    pub(crate) closed: bool,
    /// The connection failed.
    pub(crate) dead: bool,
}

impl State {
    /// The last block, marked changed.
    fn last(&mut self) -> Option<&mut Block> {
        let entry = self.entries.last_mut()?;
        entry.built = None;
        Some(&mut entry.block)
    }

    /// Pushes a `Shown` result.
    pub(crate) fn show(&mut self, node: Node<Msg>, now: Duration) {
        self.push(Block::Shown(node), now);
    }

    /// Pushes `block`, settling a `Steps` group before it.
    fn push(&mut self, block: Block, now: Duration) {
        if let Some(Block::Steps(steps)) = self.last() {
            steps.settle(now);
        }
        self.entries.push(Entry { block, built: None });
    }

    /// One progress event. A known step updates its own group.
    pub(crate) fn report(&mut self, event: &Event, now: Duration) {
        for entry in self.entries.iter_mut().rev() {
            if let Block::Steps(steps) = &mut entry.block
                && steps.owns(event)
            {
                entry.built = None;
                return steps.apply(event, now);
            }
        }
        if let Some(Block::Steps(steps)) = self.last() {
            return steps.apply(event, now);
        }
        let mut steps = Steps::default();
        steps.apply(event, now);
        self.push(Block::Steps(steps), now);
    }

    /// Answer text, as it comes.
    pub(crate) fn text(&mut self, piece: &str, now: Duration) {
        if let Some(Block::Answer(text)) = self.last() {
            return text.push_str(piece);
        }
        self.push(Block::Answer(piece.into()), now);
    }

    pub(crate) fn record(&mut self, record: Value, now: Duration) {
        if let Some(Block::Records(records)) = self.last() {
            return records.push(record);
        }
        self.push(Block::Records(vec![record]), now);
    }

    pub(crate) fn file(&mut self, path: &Path, now: Duration) {
        let path = path.to_owned();
        self.push(Block::File { path, blob: None }, now);
    }

    /// A warning stands alone. Other notes join a `Steps` group.
    pub(crate) fn note(&mut self, text: &str, now: Duration) {
        if text.starts_with("warning") {
            return self.push(Block::Note(text.into()), now);
        }
        let tail = self
            .entries
            .iter_mut()
            .rev()
            .find(|e| !matches!(e.block, Block::Note(_)));
        if let Some(entry) = tail
            && let Block::Steps(steps) = &mut entry.block
        {
            entry.built = None;
            return steps.fact(text);
        }
        // The steps that follow join this note's group.
        let mut steps = Steps::default();
        steps.fact(text);
        self.push(Block::Steps(steps), now);
    }

    /// Pushes an `Ask` for `command`.
    pub(crate) fn ask(&mut self, command: &str, now: Duration) {
        let command = command.into();
        self.push(
            Block::Ask {
                command,
                answer: None,
            },
            now,
        );
        self.ask = Some(self.entries.len() - 1);
    }

    /// The answer to the last `Ask`, once given.
    pub(crate) fn answer(&self) -> Option<bool> {
        match self.entries[self.ask?].block {
            Block::Ask { answer, .. } => answer,
            _ => unreachable!("`ask` indexes an `Ask` block"),
        }
    }

    /// One key or control event.
    pub(crate) fn input(&mut self, input: Input<Msg>) {
        let allow = match &input {
            Input::Key(k) if k.is("ctrl+c") => return self.quit = true,
            Input::Key(k) if k.is("enter") || k.is("y") => true,
            Input::Key(k) if k.is("escape") || k.is("n") => false,
            Input::Msg(Msg::Allow, _) => true,
            Input::Msg(Msg::Deny, _) => false,
            _ => return,
        };
        let Some(index) = self.ask else { return };
        let entry = &mut self.entries[index];
        if let Block::Ask {
            answer: answer @ None,
            ..
        } = &mut entry.block
        {
            *answer = Some(allow);
            entry.built = None;
        }
    }

    /// The command returned: settles the steps.
    pub(crate) fn finish(&mut self, now: Duration) {
        if let Some(Block::Steps(steps)) = self.last() {
            steps.settle(now);
        }
        self.done = true;
    }

    /// Image files without a preview yet: index, path, mime.
    pub(crate) fn previews(&self) -> Vec<(usize, PathBuf, &'static str)> {
        let mut out = Vec::new();
        for (index, entry) in self.entries.iter().enumerate() {
            if let Block::File { path, blob: None } = &entry.block
                && let Some(mime) = mime(path)
            {
                out.push((index, path.clone(), mime));
            }
        }
        out
    }

    /// Stores the preview of the `File` block at `index`.
    pub(crate) fn preview(&mut self, index: usize, blob: Result<String, ()>) {
        let entry = &mut self.entries[index];
        let Block::File { blob: slot, .. } = &mut entry.block else {
            unreachable!("`previews` gives only `File` blocks");
        };
        *slot = Some(blob);
        entry.built = None;
    }

    /// Whether the transcript has no blocks.
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The flow view. Rebuilds only changed blocks and open steps.
    pub(crate) fn view(&mut self, now: Duration) -> View<Msg> {
        let mut nodes = Vec::with_capacity(self.entries.len());
        for (i, entry) in self.entries.iter_mut().enumerate() {
            let ticking = matches!(&entry.block, Block::Steps(s) if !s.is_settled());
            let node = match &entry.built {
                Some(node) if !ticking => node.clone(),
                _ => {
                    let node = blocks::view(&entry.block, now).key(format!("b{i}"));
                    entry.built = Some(node.clone());
                    node
                }
            };
            nodes.push(node);
        }
        View::new().main(nodes)
    }
}

/// The mime of a file Tern can preview.
fn mime(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        _ => None,
    }
}
