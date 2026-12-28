//! Prefill of an open user turn, and the end-of-turn score.

use crate::items::Images;
use serde_json::Value;
use std::sync::Arc;
use tessera_chat::{Message, RenderOptions};
use tessera_engine::VisualPrompt;
use tessera_tasks::Error;
use tessera_tasks::api::{Chat, LiveSequence, Tokens};

/// Stands for the user text in the probe render.
pub(crate) const SENTINEL: &str = "PREFILLSLOT";

/// Chat state around one open user turn.
pub(crate) struct Prompt<'a> {
    pub chat: &'a dyn Chat,
    pub tokens: &'a dyn Tokens,
    pub history: &'a mut Vec<Message>,
    pub images: &'a mut Images,
    /// Becomes the first, system message of each render.
    pub instructions: Option<&'a str>,
    pub tools: &'a [Value],
    pub context: usize,
}

/// The rendered prompt before and after the user text.
struct Frame {
    before: String,
    after: String,
    order: Vec<usize>,
}

struct Cut {
    frame: Frame,
    /// Rows through all but the held word.
    stable: Vec<u32>,
    stable_vis: Option<Arc<VisualPrompt>>,
    /// Rows through the held word, before the turn close.
    through: Vec<u32>,
    visual: Option<Arc<VisualPrompt>>,
}

impl Prompt<'_> {
    /// Rows become the prompt through all but the last word.
    pub fn stable(&mut self, live: &mut dyn LiveSequence, text: &str) -> Result<(), Error> {
        let cut = self.cut(text.trim())?;
        live.set_visual(cut.stable, cut.stable_vis)?;
        Ok(())
    }

    /// The chance of the turn close after all of `text`.
    pub fn score(&mut self, live: &mut dyn LiveSequence, text: &str) -> Result<Option<f32>, Error> {
        let text = text.trim();
        if text.is_empty() || !self.chat.marks_data() {
            return Ok(None);
        }
        let cut = self.cut(text)?;
        let (whole, _) = self.encode(&cut.frame, text, &cut.frame.after)?;
        self.fit(whole.len())?;
        let Some(close) = whole
            .strip_prefix(cut.through.as_slice())
            .and_then(|r| r.first())
        else {
            return Ok(None);
        };
        live.set_visual(cut.stable, cut.stable_vis)?;
        live.mark()?;
        match peek_close(live, cut.through, cut.visual, *close) {
            Ok(chance) => Ok(Some(chance)),
            Err(e) => Err(match live.rewind() {
                Ok(()) => e,
                Err(r) => format!("{e}; rewind failed: {r}").into(),
            }),
        }
    }

    fn cut(&mut self, text: &str) -> Result<Cut, Error> {
        let frame = self.frame()?;
        let held = text.rfind(char::is_whitespace);
        let head = held.map_or("", |at| text[..at].trim_end());
        let (through, visual) = self.encode(&frame, text, "")?;
        self.fit(through.len())?;
        let (mut stable, stable_vis) = self.encode(&frame, head, "")?;
        let same = stable
            .iter()
            .zip(&through)
            .take_while(|(a, b)| a == b)
            .count();
        stable.truncate(same);
        if let Some(v) = &stable_vis
            && v.spans
                .iter()
                .any(|s| (s.pos + s.len) as usize > stable.len())
        {
            return Err("prompt prefix diverged inside a visual span".into());
        }
        Ok(Cut {
            frame,
            stable,
            stable_vis,
            through,
            visual,
        })
    }

    /// Splits a render at the user text's place.
    fn frame(&mut self) -> Result<Frame, Error> {
        let seen = serde_json::to_string(&(&*self.history, self.instructions, self.tools))?;
        // Longer than each sentinel plus its `X` run.
        let mut slot = String::from(SENTINEL);
        // `contains` scans faster than `split`.
        if seen.contains(SENTINEL) {
            for after in seen.split(SENTINEL).skip(1) {
                let run = after.bytes().take_while(|&b| b == b'X').count();
                while slot.len() <= SENTINEL.len() + run {
                    slot.push('X');
                }
            }
        }
        let data = self.chat.data(&slot)?;
        let (rendered, order) = self.render(&slot)?;
        let mut found = rendered.match_indices(&data);
        let (Some((at, _)), None) = (found.next(), found.next()) else {
            return Err("the chat template must render the user text once".into());
        };
        Ok(Frame {
            before: rendered[..at].into(),
            after: rendered[at + data.len()..].into(),
            order,
        })
    }

    fn render(&mut self, text: &str) -> Result<(String, Vec<usize>), Error> {
        if let Some(instructions) = self.instructions {
            self.history
                .insert(0, Message::text("system", instructions));
        }
        self.history.push(Message::text("user", text));
        let options = RenderOptions {
            think: Some(false),
            tools: self.tools,
            ..RenderOptions::default()
        };
        let out = self
            .chat
            .render_multimodal(self.history.as_slice(), &options);
        self.history.pop();
        if self.instructions.is_some() {
            self.history.remove(0);
        }
        out
    }

    /// Ids of the prompt through `text`, then `after`.
    fn encode(
        &mut self,
        frame: &Frame,
        text: &str,
        after: &str,
    ) -> Result<(Vec<u32>, Option<Arc<VisualPrompt>>), Error> {
        let data = self.chat.data(text)?;
        let raw = self
            .tokens
            .encode_chat(&[frame.before.as_str(), &data, after].concat())?;
        self.images.expand(raw, &frame.order)
    }

    fn fit(&self, rows: usize) -> Result<(), Error> {
        if rows >= self.context {
            let context = self.context;
            return Err(
                format!("the prompt takes {rows} tokens, past the context of {context}").into(),
            );
        }
        Ok(())
    }
}

fn peek_close(
    live: &mut dyn LiveSequence,
    through: Vec<u32>,
    visual: Option<Arc<VisualPrompt>>,
    close: u32,
) -> Result<f32, Error> {
    live.set_visual(through, visual)?;
    let chances = live.peek(vec![close])?;
    match chances[..] {
        [chance] if chance.is_finite() => Ok(chance),
        _ => Err(format!("peek gave {chances:?} for one token").into()),
    }
}
