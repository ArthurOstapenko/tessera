use crate::items::Images;
use crate::prefill::Prompt;
use crate::realtime_test::Prompted;
use std::sync::{Arc, Mutex};
use tessera_chat::{Message, MessagePart, RenderOptions};
use tessera_engine::VisualPrompt;
use tessera_tasks::Error;
use tessera_tasks::api::{Chat, LiveSequence, Params, Sink};

pub(crate) type VisLog = Arc<Mutex<(usize, Vec<Arc<VisualPrompt>>)>>;
/// The text of `m`, with `I` for an image.
pub(crate) fn shown(m: &Message) -> String {
    let Some(parts) = &m.parts else {
        return m.content.clone().unwrap_or_default();
    };
    let part = |p: &MessagePart| match p {
        MessagePart::Text { text } => text.clone(),
        MessagePart::ImageUrl {} => "I".into(),
    };
    parts.iter().map(part).collect()
}
/// Bytes as tokens. Lines are `role:text`.
pub(crate) struct Bytes;
impl Chat for Bytes {
    fn render_options(&self, messages: &[Message], _: &RenderOptions) -> Result<String, Error> {
        let line = |m: &Message| format!("{}:{}\n", m.role, shown(m));
        Ok(messages.iter().map(line).collect())
    }
    fn marks_data(&self) -> bool {
        true
    }
}
#[derive(Default)]
pub(crate) struct Live(
    pub(crate) Vec<String>,
    pub(crate) bool,
    pub(crate) Option<std::sync::mpsc::Sender<Prompted>>,
    pub(crate) Vec<u32>,
    pub(crate) VisLog,
);
impl LiveSequence for Live {
    fn set(&mut self, ids: Vec<u32>) -> Result<usize, Error> {
        self.0.push(ids.iter().map(|&i| i as u8 as char).collect());
        self.3 = ids;
        Ok(self.3.len())
    }
    fn set_visual(&mut self, ids: Vec<u32>, v: Option<Arc<VisualPrompt>>) -> Result<usize, Error> {
        self.4.lock().unwrap().1.extend(v);
        self.set(ids)
    }
    fn peek(&mut self, ids: Vec<u32>) -> Result<Vec<f32>, Error> {
        self.0.push(format!("peek {ids:?}"));
        (!self.1).then(|| vec![0.5]).ok_or("peek failed".into())
    }
    fn mark(&mut self) -> Result<(), Error> {
        self.0.push("mark".into());
        Ok(())
    }
    fn rewind(&mut self) -> Result<(), Error> {
        self.0.push("rewind".into());
        Ok(())
    }
    fn generate(&mut self, _: Params, sink: Sink) -> Result<(), Error> {
        let tx = self.2.as_ref().ok_or("unused")?;
        tx.send((self.3.clone(), sink))
            .map_err(|_| "stopped".into())
    }
    fn cancel(&mut self) -> Result<(), Error> {
        Ok(())
    }
}
#[test]
fn score_marks_stable() {
    let (mut hist, mut imgs, mut live) = (Vec::new(), Images::default(), Live::default());
    let mut prompt = Prompt {
        chat: &Bytes,
        tokens: &crate::realtime_test::Mock(false),
        history: &mut hist,
        images: &mut imgs,
        instructions: None,
        tools: &[],
        context: 1000,
    };
    assert_eq!(prompt.score(&mut live, " ab cd ").unwrap(), Some(0.5));
    assert_eq!(live.0, ["user:ab", "mark", "user:ab cd", "peek [10]"]);
    live.1 = true;
    assert!(prompt.score(&mut live, " ab cd ").is_err() && live.0.last().unwrap() == "rewind");
}
