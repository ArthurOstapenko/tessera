//! Answers read from a step channel.

use super::{Finish, Sink, Step};
use crate::Error;
use std::sync::mpsc::{self, Receiver};

/// A sink, and the receiver of its steps.
pub(crate) fn channel() -> (Sink, Receiver<Step>) {
    let (tx, rx) = mpsc::channel();
    (Box::new(move |s| tx.send(s).is_ok()), rx)
}

/// Token ids, text and finish of `steps`, read to `Done`.
pub(crate) fn collect(
    steps: Receiver<Step>,
    each: &mut dyn FnMut(&str),
) -> Result<(Vec<u32>, String, Finish), Error> {
    let (mut ids, mut all) = (Vec::new(), String::new());
    for step in steps {
        let (text, done) = match step {
            Step::Logprob(_) | Step::PromptLogprobs(_) | Step::Spec(_) | Step::Stopped(_) => {
                continue;
            }
            Step::Token { id, text } => {
                ids.push(id);
                (text, None)
            }
            Step::Text { text, .. } => (text, None),
            Step::Done { text, finish, .. } => (text, Some(finish)),
            Step::Error { message, .. } => return Err(message.into()),
        };
        each(&text);
        all += &text;
        if let Some(finish) = done {
            return Ok((ids, all, finish));
        }
    }
    Err("the engine stopped".into())
}
