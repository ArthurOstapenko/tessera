//! Local caption calls sharing one decode batch.

use super::*;
use std::time::Instant;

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
                !peer.as_ref().is_some_and(tessera_http::Peer::left) && tx.send(e).is_ok()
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

    fn finish(&self, worker: &Worker) -> Result<(String, usize), Fault> {
        crate::ideogram::wanted(self.call.peer.as_ref()).map_err(Fault::Service)?;
        let first = self.first.unwrap_or(self.start);
        let count = self.ids.len();
        let per = 1000.0 * first.elapsed().as_secs_f64() / count.saturating_sub(1).max(1) as f64;
        let ttft = (first - self.start).as_secs_f64();
        Progress::default().note(&format!(
            "magic prompt {}: {} prompt rows, {} kept, {count} tokens, first {ttft:.3} s, then {per:.2} ms/token",
            self.call.kind.name(), self.rows, self.kept
        ));
        let stopped = self.ids.last().is_some_and(|id| worker.stop.contains(id));
        match self.end {
            Some(Reason::Guide) => {
                return Err(Fault::Answer("the grammar rejected the answer".into()));
            }
            Some(Reason::Context | Reason::Length) if !stopped => {
                return Err(Fault::Long(format!(
                    "the answer passed {} tokens",
                    self.call.most
                )));
            }
            None => return Err(Fault::Service("magic prompt ended without a reason".into())),
            _ => {}
        }
        let text = worker.tokenizer.decode(&self.ids);
        if let Some(token) = control_token(&worker.tokenizer, &text) {
            return Err(Fault::Answer(format!(
                "the answer holds the control token {token}"
            )));
        }
        Ok((text, count))
    }
}

impl Worker {
    pub(super) fn decode(
        &self,
        batch: &mut Batch<'_>,
        first: (LocalCall, Request),
        rx: &mpsc::Receiver<LocalCall>,
        pending: &mut VecDeque<LocalCall>,
    ) -> Result<(), ()> {
        let kind = first.0.kind;
        let before = batch.lookup_stats();
        let mut active = vec![Answer::submit(batch, first)];
        loop {
            while active.len() < self.opener.slots && pending.is_empty() {
                let Ok(call) = rx.try_recv() else { break };
                match self.prepare(&call) {
                    Ok(req) if req.tokens.len() + req.max_tokens <= self.context[0] => {
                        active.push(Answer::submit(batch, (call, req)));
                    }
                    Ok(_) => pending.push_back(call),
                    Err(e) => {
                        let _ = call.reply.send(Err(Fault::Service(e)));
                    }
                }
            }
            let more = batch.step().map_err(|e| {
                for a in &active {
                    let _ = a.call.reply.send(Err(Fault::Service(e.to_string().into())));
                }
            })?;
            active.retain_mut(|a| {
                if a.poll() || !more {
                    let _ = a.call.reply.send(a.finish(self));
                    return false;
                }
                true
            });
            if !more {
                if self.opener.lookahead > 0 {
                    let after = batch.lookup_stats();
                    let [passes, proposed, reused] = std::array::from_fn(|i| after[i] - before[i]);
                    Progress::default().note(&format!("magic prompt {}: lookup passes={passes} proposed={proposed} reused={reused}", kind.name()));
                }
                return Ok(());
            }
        }
    }
}
