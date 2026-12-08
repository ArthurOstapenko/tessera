//! Token commit to a request sink.

use super::take;
use crate::{Event, Reason, Request, Sink, TokenLogprob};

/// Emits tokens with `lps`. Returns stop reason and delivered count.
pub fn commit_tokens(
    request: &Request,
    emitted: &mut usize,
    cancelled: &mut bool,
    sink: &mut Option<Sink>,
    tokens: &[u32],
    lps: &[Option<TokenLogprob>],
    (start, max_ctx): (usize, usize),
) -> (Option<Reason>, usize) {
    let (mut done, mut sent) = (None, 0);
    for (i, &tok) in tokens.iter().enumerate() {
        let lp = lps.get(i).and_then(Clone::clone);
        done = emit_token(request, emitted, (cancelled, sink), &mut sent, tok, lp);
        if done.is_some() {
            break;
        }
    }
    if done.is_none() && start >= max_ctx {
        done = Some(Reason::Context);
    }
    send_done(done, *cancelled, sink);
    (done, sent)
}

/// Emits one token without `Event::Done`. Adds delivered tokens to `sent`.
#[inline]
pub fn emit_token(
    request: &Request,
    emitted: &mut usize,
    (cancelled, sink): (&mut bool, &mut Option<Sink>),
    sent: &mut usize,
    id: u32,
    lp: Option<TokenLogprob>,
) -> Option<Reason> {
    take(request, emitted, id, || {
        if *cancelled {
            return true;
        }
        let Some(cb) = sink else {
            *sent += 1;
            return true;
        };
        tessera_engine_settings::metrics::MADE.add(1);
        let lp_ok = lp.is_none_or(|e| cb(Event::Logprob(e)));
        *sent += usize::from(lp_ok);
        if !(lp_ok && cb(Event::Token(id))) {
            *cancelled = true;
            let _ = cb(Event::Done(Reason::Stop));
        }
        true
    })
}

/// Sends `Event::Done(reason)` when a sink is set and not cancelled.
pub fn send_done(done: Option<Reason>, cancelled: bool, sink: &mut Option<Sink>) {
    if let Some(reason) = done
        && !cancelled
        && let Some(cb) = sink
    {
        let _ = cb(Event::Done(reason));
    }
}
