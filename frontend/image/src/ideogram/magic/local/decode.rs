//! Local caption calls sharing one decode batch.

use super::*;
use std::time::Instant;

/// A control token in `answer`, raw or JSON-unescaped.
fn answer_token(tokenizer: &Hf, answer: &str) -> Option<String> {
    let bare = crate::ideogram::magic::strip_code_fences(answer);
    let parsed = serde_json::from_str::<serde_json::Value>(&bare).ok();
    let plain = parsed.map(|v| v.to_string());
    let raw = control_token(tokenizer, answer);
    raw.or_else(|| control_token(tokenizer, plain.as_deref()?))
}

struct Answer {
    events: mpsc::Receiver<Event>,
    call: LocalCall,
    ids: Vec<u32>,
    rows: usize,
    kept: usize,
    first: Option<Instant>,
    start: Instant,
    end: Option<Reason>,
}

impl Answer {
    fn submit(batch: &mut Batch<'_>, (mut call, request): (LocalCall, Request)) -> Self {
        let (tx, events) = mpsc::channel();
        let peer = call.peer.clone();
        let rows = request.tokens.len();
        call.images.clear();
        batch.submit(
            request,
            Box::new(move |e| {
                !peer.as_ref().is_some_and(tessera_http::Peer::disconnected) && tx.send(e).is_ok()
            }),
        );
        Self {
            events,
            call,
            rows,
            ids: Vec::new(),
            kept: 0,
            first: None,
            start: Instant::now(),
            end: None,
        }
    }

    fn poll(&mut self) -> bool {
        loop {
            match self.events.try_recv() {
                Ok(Event::Kept(n)) => self.kept = n,
                Ok(Event::Token(id)) => {
                    self.first.get_or_insert_with(Instant::now);
                    self.ids.push(id);
                }
                Ok(Event::Done(reason)) => {
                    self.end = Some(reason);
                    return true;
                }
                Ok(_) => {}
                Err(mpsc::TryRecvError::Disconnected) => return true,
                Err(mpsc::TryRecvError::Empty) => return false,
            }
        }
    }

    fn finish(&self, worker: &Worker) -> Result<Completion, Error> {
        self.call.wanted()?;
        let first = self.first.unwrap_or(self.start);
        let count = self.ids.len();
        let per = 1000.0 * first.elapsed().as_secs_f64() / count.saturating_sub(1).max(1) as f64;
        let ttft = (first - self.start).as_secs_f64();
        Progress::default().note(&format!(
            "magic prompt {}: {} prompt rows, {} kept, {count} tokens, first {ttft:.3} s, then {per:.2} ms/token",
            self.call.kind.name(), self.rows, self.kept
        ));
        let text = match self.end {
            Some(Reason::Guide) => Err(Fault::Answer("the grammar rejected the answer".into())),
            Some(Reason::Context | Reason::Length) => Err(Fault::Long(format!(
                "the answer ran out of room at {count} tokens"
            ))),
            Some(Reason::Stop) => {
                let text = worker.tokenizer.decode(&self.ids);
                match answer_token(&worker.tokenizer, &text) {
                    Some(token) => Err(Fault::Answer(format!(
                        "the answer holds the control token {token}"
                    ))),
                    None => Ok(text),
                }
            }
            None => return Err(Unavailable("magic prompt ended without a reason".into()).into()),
        };
        Ok(Completion { text, used: count })
    }
}

impl Worker {
    /// Drain the batch before growing for a pending call.
    pub(super) fn answer(
        &self,
        batch: &mut Batch<'_>,
        rx: &mpsc::Receiver<LocalCall>,
        mut pending: Option<LocalCall>,
    ) -> Option<LocalCall> {
        let mut before = batch.lookup_stats();
        let mut active = Vec::new();
        loop {
            while active.len() < self.opener.slots {
                let mut call = if active.is_empty() {
                    pending.take().or_else(|| rx.recv().ok())?
                } else if pending.is_some() {
                    break;
                } else {
                    let Ok(call) = rx.try_recv() else { break };
                    call
                };
                if call.rows > self.context {
                    if let Err(e) = call.wanted() {
                        let _ = call.reply.send(Err(e));
                        continue;
                    }
                    if active.is_empty() {
                        return Some(call);
                    }
                    pending = Some(call);
                    break;
                }
                match self.prepare(&mut call) {
                    Ok(req) => active.push(Answer::submit(batch, (call, req))),
                    Err(e) => {
                        let _ = call.reply.send(Err(e));
                        if self.stopped.load(Ordering::Acquire) {
                            return None;
                        }
                    }
                }
            }
            let more = batch
                .step()
                .map_err(|e| {
                    self.stopped.store(true, Ordering::Release);
                    for a in &active {
                        let _ = a.call.reply.send(Err(Unavailable(e.to_string()).into()));
                    }
                })
                .ok()?;
            active.retain_mut(|a| {
                if !a.poll() && more {
                    return true;
                }
                if self.opener.lookahead > 0 {
                    let kind = a.call.kind.name();
                    let after = batch.lookup_stats();
                    let [passes, proposed, reused] = std::array::from_fn(|i| after[i] - before[i]);
                    before = after;
                    Progress::default().note(&format!("magic prompt {kind}: lookup passes={passes} proposed={proposed} reused={reused}"));
                }
                let _ = a.call.reply.send(a.finish(self));
                false
            });
        }
    }
}
