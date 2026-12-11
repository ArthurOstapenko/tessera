//! Planned work waiting for the worker, refused past a wait.

use crate::http::Refused;
use std::cell::Cell;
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
    pub bytes: u64,
}

/// Queued work and measured stage rates.
pub(crate) struct Queue {
    wait: Duration,
    reserve: u64,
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
    pub(crate) fn new(wait: Duration, reserve: u64) -> Arc<Self> {
        Arc::new(Self {
            wait,
            reserve,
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
        let bytes = state.held.bytes.saturating_add(work.bytes);
        let free = tessera_engine::sizer::host_headroom();
        if bytes > free.saturating_sub(self.reserve) {
            return Err(Refused::new(
                429,
                "rate_limit_exceeded",
                "insufficient memory for queued images",
            )
            .into());
        }
        state.held.bytes = bytes;
        state.held.dit += work.dit;
        state.held.prompts += work.prompts;
        Ok(Ticket {
            queue: self.clone(),
            total: Cell::new(work),
            left: Cell::new(work),
        })
    }

    fn check(&self, seconds: f64) -> Result<(), Error> {
        deadline(
            self.wait,
            Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX),
        )
    }
}

pub(super) fn deadline(wait: Duration, elapsed: Duration) -> Result<(), Error> {
    if !wait.is_zero() && elapsed > wait {
        let seconds = elapsed.as_secs_f64();
        let most = wait.as_secs_f64();
        let msg = format!("image queue wait is about {seconds:.0} s, above --image-wait {most:.0}");
        return Err(Refused::new(429, "rate_limit_exceeded", msg).into());
    }
    Ok(())
}

/// A job's place in the queue, given back on drop.
pub(super) struct Ticket {
    queue: Arc<Queue>,
    total: Cell<Work>,
    left: Cell<Work>,
}

impl Ticket {
    pub(super) fn waited(&self, wait: Duration) -> Result<(), Error> {
        self.queue.check(wait.as_secs_f64())
    }

    /// Replaces estimates once captions and exact grids are known.
    pub(super) fn projected(&self, dit: f64) {
        let mut state = self.queue.state();
        let mut left = self.left.get();
        let mut total = self.total.get();
        state.held.dit = (state.held.dit - left.dit).max(0.0) + dit;
        state.held.prompts -= left.prompts;
        left.prompts = 0;
        left.dit = dit;
        total.dit = dit;
        self.total.set(total);
        self.left.set(left);
    }

    pub(super) fn completed(&self, units: f64) {
        let mut left = self.left.get();
        let mut state = self.queue.state();
        state.held.dit = (state.held.dit - units.min(left.dit)).max(0.0);
        left.dit = (left.dit - units).max(0.0);
        self.left.set(left);
    }

    pub(super) fn ran(&self, total: Duration, magic: Duration) {
        let mut state = self.queue.state();
        state
            .dit
            .record(total.saturating_sub(magic), self.total.get().dit);
        state.magic.record(magic, self.total.get().prompts as f64);
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut state = self.queue.state();
        let left = self.left.get();
        state.held.dit = (state.held.dit - left.dit).max(0.0);
        state.held.prompts -= left.prompts;
        state.held.bytes -= left.bytes;
    }
}
