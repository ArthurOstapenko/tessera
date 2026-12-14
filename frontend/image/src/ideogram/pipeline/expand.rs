//! Local prompt expansion shared by resident HTTP jobs.

use super::*;
use crate::ideogram::safety::screen_text;
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, PoisonError};

/// Why a prompt draws as written after a failed restart.
const RESTART_FAILED: &str = "magic prompt could not restart for this request";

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
        worker: &Worker<Ideogram46>,
    ) -> Result<Duration, Error> {
        let mut done = Vec::with_capacity(job.pieces.len());
        let mut waited = Duration::ZERO;
        let mut ran = Duration::ZERO;
        for (index, pieces) in job.pieces.chunks(self.slots).enumerate() {
            let since = Instant::now();
            let _permit = self.acquire(pieces.len(), since, waited, peer, ticket)?;
            waited += since.elapsed();
            let start = Instant::now();
            let seeds = (
                job.seed.wrapping_add((index * self.slots * job.n) as u32),
                job.n,
            );
            let mut answer = None;
            for attempt in 0..=1 {
                let engine = match self.engine.get().filter(|e| e.alive()) {
                    Some(e) => e,
                    None => {
                        let ready = Instant::now();
                        let queue_time = worker.run_while(
                            || {
                                crate::ideogram::wanted(peer)?;
                                ticket.waited(waited + ready.elapsed())
                            },
                            move |p| {
                                let queue_time = ready.elapsed();
                                p.restore_magic();
                                queue_time
                            },
                        )?;
                        waited += queue_time;
                        ticket.waited(waited)?;
                        let Some(e) = self.engine.get().filter(|e| e.alive()) else {
                            break;
                        };
                        e
                    }
                };
                match group(&engine, rules, &job.plan, pieces, seeds, peer) {
                    Err(e) if e.is::<crate::ideogram::magic::Unavailable>() && !engine.alive() => {
                        if attempt == 1 {
                            break;
                        }
                    }
                    result => {
                        answer = Some(result?);
                        break;
                    }
                }
            }
            match answer {
                Some(got) => done.extend(got),
                None => done.extend(unavailable(rules, &job.plan, pieces, RESTART_FAILED)?),
            }
            ran += start.elapsed();
        }
        for piece in &mut job.pieces {
            piece.magic = Default::default();
        }
        ticket.expanded();
        if !job.plan.only {
            let captions: Vec<_> = job
                .pieces
                .iter()
                .zip(&done)
                .map(|(piece, exp)| {
                    let text = exp
                        .expansion()
                        .map_or(piece.prompt.as_str(), |e| e.caption.as_str());
                    (text, !piece.refs.is_empty(), exp.expansion().is_some())
                })
                .collect();
            let ids = caption_ids(&rules.tokenizer, &captions)?;
            update_work(ticket, job, &ids);
            job.tokens = Some(ids);
        }
        job.expanded = Some((done, ran));
        Ok(waited)
    }
}

pub(super) fn group(
    engine: &MagicEngine,
    rules: &Rules,
    plan: &Plan,
    pieces: &[Piece],
    (seed, stride): (u32, usize),
    peer: Option<&Peer>,
) -> Result<Vec<Rewrite>, Error> {
    let ar = lowest_terms_aspect(plan.size.0, plan.size.1)?;
    let tokenizer = &rules.tokenizer;
    let verifier = &CaptionVerifier;

    let one = |index: usize, piece: &Piece| {
        crate::ideogram::wanted(peer)?;
        if let Some(why) = &piece.skip {
            return Ok(Rewrite::Skipped(why.clone()));
        }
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
                Ok(Rewrite::Skipped(e.to_string()))
            }
            result => {
                // Responses carry the caption and brief: Hive screens both.
                let written = result?;
                let hive = &rules.opts.hive;
                screen_text(hive, ("revised prompt", "output"), &written.caption)?;
                if let Some(brief) = &written.brief {
                    screen_text(hive, ("brief", "output"), brief)?;
                }
                Ok(Rewrite::Expanded(written))
            }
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

/// Auto draws each piece as written, for `why`. Others refuse.
fn unavailable(
    rules: &Rules,
    plan: &Plan,
    pieces: &[Piece],
    why: &str,
) -> Result<Vec<Rewrite>, Error> {
    if plan.require_magic || (plan.use_magic && rules.opts.magic_mode != MagicMode::Auto) {
        return Err(Refused::new(503, "service_unavailable", why).into());
    }
    let each = |piece: &Piece| match (&piece.skip, plan.use_magic) {
        (Some(skip), _) => Rewrite::Skipped(skip.clone()),
        (None, true) => Rewrite::Skipped(why.into()),
        (None, false) => Rewrite::Raw,
    };
    Ok(pieces.iter().map(each).collect())
}

impl Ideogram46 {
    /// Reopens a stopped engine. A failure skips one job.
    fn restore_magic(&mut self) {
        if self.magic.get().is_some_and(|m| m.alive()) || self.rules.magic().is_err() {
            return;
        }
        self.magic.set(None);
        match self.open_magic(&Progress::default()) {
            Ok(opened) => self.magic.set(opened),
            Err(e) => Progress::default().note(&format!("Magic Prompt restart failed: {e}")),
        }
    }

    /// Rewrites a group of prompts, reopening a stopped worker once.
    pub(super) fn expand(
        &mut self,
        plan: &Plan,
        pieces: &[Piece],
        seeds: (u32, usize),
    ) -> Result<Vec<Rewrite>, Error> {
        if !plan.use_magic || self.rules.magic().is_err() {
            return unavailable(&self.rules, plan, pieces, MAGIC_FAILED);
        }
        for again in [false, true] {
            self.restore_magic();
            let Some(engine) = self.magic.get() else {
                return unavailable(&self.rules, plan, pieces, RESTART_FAILED);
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
                        return unavailable(&self.rules, plan, pieces, RESTART_FAILED);
                    }
                    continue;
                }
                got => return got,
            }
        }
        unreachable!("the second pass returns")
    }
}

/// Account for caption lengths before entering the image queue.
pub(super) fn update_work(ticket: &Ticket, job: &Job, ids: &[Vec<u32>]) {
    let patch = crate::ideogram::schedule::PIXELS_PER_REF_TOKEN;
    let per_image: f64 = ids
        .iter()
        .zip(&job.plan.grids)
        .map(|(text, grids)| {
            let refs = grids.iter().map(|(x, y)| x * y / patch.pow(2)).sum();
            job.plan.work(text.len(), refs)
        })
        .sum();
    ticket.projected(per_image * job.n as f64);
}
