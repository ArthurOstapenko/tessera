//! The chat editor: its draft, its caret and its keys.

use tern_sdk::Key;

/// The draft line. `waiting` is true while a turn waits.
#[derive(Default)]
pub(crate) struct Compose {
    draft: String,
    cursor: usize,
    pub(crate) waiting: bool,
}

/// A key that sends a line or ends the chat.
pub(crate) enum Typed {
    Line(String),
    End,
}

impl Compose {
    fn byte(&self, chars: usize) -> usize {
        self.draft
            .char_indices()
            .nth(chars)
            .map_or(self.draft.len(), |(i, _)| i)
    }

    fn insert(&mut self, text: &str) {
        let at = self.byte(self.cursor);
        self.draft.insert_str(at, text);
        self.cursor += text.chars().count();
    }

    pub(crate) fn key(&mut self, key: &Key) -> Option<Typed> {
        if key.is("shift+enter") || key.is("alt+enter") {
            self.insert("\n");
            return None;
        }
        if key.is("enter") {
            if self.waiting && !self.draft.trim().is_empty() {
                let line = std::mem::take(&mut self.draft);
                self.cursor = 0;
                return Some(Typed::Line(line));
            }
            return None;
        }
        if key.is("escape") || key.is("ctrl+d") {
            if self.waiting {
                return Some(Typed::End);
            }
            return None;
        }
        if key.is("backspace") {
            if self.cursor > 0 {
                let at = self.byte(self.cursor - 1);
                self.draft.remove(at);
                self.cursor -= 1;
            }
            return None;
        }
        if key.is("delete") {
            if self.cursor < self.draft.chars().count() {
                let at = self.byte(self.cursor);
                self.draft.remove(at);
            }
            return None;
        }
        if key.is("left") {
            self.cursor = self.cursor.saturating_sub(1);
            return None;
        }
        if key.is("right") {
            self.cursor = (self.cursor + 1).min(self.draft.chars().count());
            return None;
        }
        if key.is("home") {
            self.cursor = 0;
            return None;
        }
        if key.is("end") {
            self.cursor = self.draft.chars().count();
            return None;
        }
        if key.name == "paste" {
            if let Some(text) = &key.text {
                self.insert(text);
            }
            return None;
        }
        if let Some(text) = key.typed() {
            self.insert(text);
        }
        None
    }

    pub(crate) fn draft(&self) -> &str {
        &self.draft
    }

    pub(crate) fn cursor_utf16(&self) -> usize {
        self.draft
            .chars()
            .take(self.cursor)
            .map(char::len_utf16)
            .sum()
    }
}
