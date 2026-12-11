//! Planned work waiting for the worker, refused past a wait.

use crate::http::Refused;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;
use tessera_tasks::Error;

/// Rows where attention FLOPs match the linears': 6 x hidden.
const EVEN_ROWS: f64 = 6.0 * 4608.0;

/// Cost units of one image: `steps` passes over `rows` rows.
pub(crate) fn units(rows: usize, steps: usize, passes: usize) -> f64 {
    let rows = rows as f64;
    (steps * passes) as f64 * rows * (1.0 + rows / EVEN_ROWS)
}

/// Denoiser work and prompt expansions ahead of a request.
#[derive(Clone, Copy, Default)]
pub(super) struct Work {
    pub dit: f64,
    pub prompts: usize,
}

/// Queued work and measured stage rates.
pub(crate) struct Queue {
    wait: Duration,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    held: Work,
    dit: Rate,
    magic: Rate,
}

#[derive(Default)]
struct Rate {
    seconds: f64,
    units: f64,
}

impl Rate {
    fn record(&mut self, took: Duration, units: f64) {
        if units > 0.0 {
            self.seconds += took.as_secs_f64();
            self.units += units;
        }
    }

    fn seconds(&self, units: f64) -> f64 {
        if self.units > 0.0 {
            units * self.seconds / self.units
        } else {
            0.0
        }
    }
}

impl Queue {
    pub(crate) fn new(wait: Duration) -> Arc<Self> {
        Arc::new(Self {
            wait,
            state: Mutex::default(),
        })
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn admit(self: &Arc<Self>, work: Work) -> Result<Ticket, Error> {
        let mut state = self.state();
        let ahead =
            state.dit.seconds(state.held.dit) + state.magic.seconds(state.held.prompts as f64);
        self.check(ahead)?;
        state.held.dit += work.dit;
        state.held.prompts += work.prompts;
        Ok(Ticket {
            queue: self.clone(),
            work,
        })
    }

    fn check(&self, seconds: f64) -> Result<(), Error> {
        let most = self.wait.as_secs_f64();
        if most > 0.0 && seconds > most {
            let msg =
                format!("image queue wait is about {seconds:.0} s, above --image-wait {most:.0}");
            return Err(Refused::new(429, "rate_limit_exceeded", msg).into());
        }
        Ok(())
    }
}

/// A job's place in the queue, given back on drop.
pub(super) struct Ticket {
    queue: Arc<Queue>,
    work: Work,
}

impl Ticket {
    pub(super) fn waited(&self, wait: Duration) -> Result<(), Error> {
        self.queue.check(wait.as_secs_f64())
    }

    pub(super) fn ran(&self, total: Duration, magic: Duration) {
        let mut state = self.queue.state();
        state.dit.record(total.saturating_sub(magic), self.work.dit);
        state.magic.record(magic, self.work.prompts as f64);
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut state = self.queue.state();
        state.held.dit -= self.work.dit;
        state.held.prompts -= self.work.prompts;
    }
}
