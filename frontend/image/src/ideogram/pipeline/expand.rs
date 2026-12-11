//! Local prompt expansion shared by resident HTTP jobs.

use super::*;
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, PoisonError};

#[derive(Clone, Default)]
pub(super) struct MagicSlot(Arc<Mutex<Option<Arc<MagicEngine>>>>);

impl MagicSlot {
    pub(super) fn get(&self) -> Option<Arc<MagicEngine>> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
    pub(super) fn set(&self, engine: Option<MagicEngine>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = engine.map(Arc::new);
    }
}

/// A bounded expansion stage before the serial image worker.
pub(super) struct Shared {
    engine: MagicSlot,
    gate: Mutex<Gate>,
    ready: Condvar,
    slots: usize,
}

struct Gate {
    free: usize,
    next: u64,
    waiting: VecDeque<u64>,
}

struct Permit<'a>(&'a Shared, usize);

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        self.0
            .gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .free += self.1;
        self.0.ready.notify_all();
    }
}

impl Shared {
    pub(super) fn new(engine: MagicSlot, slots: usize) -> Self {
        Self {
            engine,
            gate: Mutex::new(Gate {
                free: slots,
                next: 0,
                waiting: VecDeque::new(),
            }),
            ready: Condvar::new(),
            slots,
        }
    }

    fn acquire(
        &self,
        count: usize,
        since: Instant,
        waited: Duration,
        peer: Option<&Peer>,
        ticket: &Ticket,
    ) -> Result<Permit<'_>, Error> {
        let mut gate = self.gate.lock().unwrap_or_else(PoisonError::into_inner);
        let id = gate.next;
        gate.next = id.wrapping_add(1);
        gate.waiting.push_back(id);
        loop {
            let check = || -> Result<(), Error> {
                crate::ideogram::wanted(peer)?;
                if Drain::stopped() {
                    return Err(Refused::new(
                        503,
                        "server_shutting_down",
                        "the server is stopping",
                    )
                    .into());
                }
                ticket.waited(waited + since.elapsed())
            };
            if let Err(e) = check() {
                gate.waiting.retain(|&w| w != id);
                self.ready.notify_all();
                return Err(e);
            }
            if gate.waiting.front() == Some(&id) && gate.free >= count {
                gate.waiting.pop_front();
                gate.free -= count;
                self.ready.notify_all();
                return Ok(Permit(self, count));
            }
            (gate, _) = self
                .ready
                .wait_timeout(gate, Duration::from_millis(100))
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    pub(super) fn prepare(
        &self,
        rules: &Rules,
        job: &mut Job,
        peer: Option<&Peer>,
        ticket: &Ticket,
    ) -> Result<Duration, Error> {
        let mut done = Vec::with_capacity(job.pieces.len());
        let mut waited = Duration::ZERO;
        let mut ran = Duration::ZERO;
        for (index, pieces) in job.pieces.chunks(self.slots).enumerate() {
            let since = Instant::now();
            let _permit = self.acquire(pieces.len(), since, waited, peer, ticket)?;
            waited += since.elapsed();
            let Some(engine) = self.engine.get().filter(|e| e.alive()) else {
                return Ok(waited);
            };
            let start = Instant::now();
            let seeds = (
                job.seed.wrapping_add((index * self.slots * job.n) as u32),
                job.n,
            );
            match group(&engine, rules, &job.plan, pieces, seeds, peer) {
                Err(e) if e.is::<crate::ideogram::magic::Unavailable>() && !engine.alive() => {
                    return Ok(waited);
                }
                result => done.extend(result?),
            }
            ran += start.elapsed();
        }
        for piece in &mut job.pieces {
            piece.magic = Default::default();
        }
        job.expanded = Some((done, ran));
        Ok(waited)
    }
}

fn group(
    engine: &MagicEngine,
    rules: &Rules,
    plan: &Plan,
    pieces: &[Piece],
    (seed, stride): (u32, usize),
    peer: Option<&Peer>,
) -> Result<Vec<Option<Expansion>>, Error> {
    let ar = lowest_terms_aspect(plan.size.0, plan.size.1)?;
    let tokenizer = &rules.tokenizer;
    let verifier = &CaptionVerifier;

    let one = |index: usize, piece: &Piece| {
        crate::ideogram::wanted(peer)?;
        let ask = Ask {
            prompt: &piece.prompt,
            aspect_ratio: &ar,
            references: &piece.magic.images,
            sizes: &piece.magic.sizes,
            peer: peer.cloned(),
            seed: Some(u64::from(seed.wrapping_add((index * stride) as u32))),
        };
        let accept = |caption: &str| {
            caption_ids(tokenizer, &[(caption, !piece.magic.sizes.is_empty(), true)])
                .map_err(|e| Fault::Long(e.to_string()))?;
            drawable(tokenizer, verifier, caption, plan.verify).map_err(Fault::Answer)
        };
        match engine.expand(&ask, &accept) {
            Err(e) if e.is::<crate::ideogram::magic::Unavailable>() && engine.alive() => {
                if plan.require_magic || rules.opts.magic_mode != MagicMode::Auto {
                    return Err(Refused::new(503, "service_unavailable", e.to_string()).into());
                }
                crate::ideogram::wanted(peer)?;
                let prompt = &piece.prompt;
                let strict = plan.verify && prompt.trim_start().starts_with('{');
                drawable(tokenizer, verifier, prompt, strict).map_err(InvalidRequest)?;
                caption_ids(tokenizer, &[(prompt, !piece.magic.sizes.is_empty(), false)])?;
                Ok(None)
            }
            result => result.map(Some),
        }
    };
    if pieces.len() == 1 {
        one(0, &pieces[0]).map(|e| vec![e])
    } else {
        std::thread::scope(|s| {
            let jobs: Vec<_> = pieces
                .iter()
                .enumerate()
                .map(|(i, p)| s.spawn(move || one(i, p)))
                .collect();
            jobs.into_iter()
                .map(|j| j.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        })
    }
}

impl Ideogram46 {
    /// Rewrites a group of prompts, reopening a stopped worker once.
    pub(super) fn expand(
        &mut self,
        plan: &Plan,
        pieces: &[Piece],
        seeds: (u32, usize),
    ) -> Result<Vec<Option<Expansion>>, Error> {
        let unavailable = || {
            if plan.require_magic || (plan.use_magic && self.opts.magic_mode != MagicMode::Auto) {
                return Err(Refused::new(503, "service_unavailable", MAGIC_FAILED).into());
            }
            Ok((0..pieces.len()).map(|_| None).collect())
        };
        if !plan.use_magic || self.rules.magic().is_err() {
            return unavailable();
        }
        for again in [false, true] {
            if self.magic.get().is_some_and(|m| !m.alive()) {
                self.magic.set(None);
            }
            if self.magic.get().is_none() {
                self.magic.set(self.open_magic(&Progress::default())?);
            }
            let Some(engine) = self.magic.get() else {
                self.rules.disable_magic(MAGIC_FAILED);
                return unavailable();
            };
            let result = group(
                &engine,
                &self.rules,
                plan,
                pieces,
                seeds,
                self.client.as_ref(),
            );
            match result {
                Err(e) if e.is::<crate::ideogram::magic::Unavailable>() && !engine.alive() => {
                    if again {
                        return unavailable();
                    }
                    continue;
                }
                got => return got,
            }
        }
        unreachable!("the second pass returns")
    }
}
