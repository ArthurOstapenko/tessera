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

/// Jobs waiting or running, and the seconds a unit took.
pub(crate) struct Queue {
    /// Longest planned wait for a new job. Zero: no bound.
    wait: Duration,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    /// Units waiting or running.
    held: f64,
    /// Seconds and units of finished jobs.
    ran: (f64, f64),
}

impl Queue {
    pub(crate) fn new(wait: Duration) -> Arc<Self> {
        let state = Mutex::default();
        Arc::new(Self { wait, state })
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A place for `units` of work, else 429 past `wait`.
    pub(crate) fn admit(self: &Arc<Self>, units: f64) -> Result<Ticket, Error> {
        let mut state = self.state();
        let (secs, done) = state.ran;
        let ahead = state.held * secs / done;
        let most = self.wait.as_secs_f64();
        if most > 0.0 && done > 0.0 && ahead > most {
            let message = format!(
                "the image queue holds about {ahead:.0} s of work, above --image-wait {most:.0}"
            );
            return Err(Refused::new(429, "rate_limit_exceeded", message).into());
        }
        state.held += units;
        let queue = self.clone();
        Ok(Ticket { queue, units })
    }
}

/// A job's place in the queue, given back on drop.
pub(crate) struct Ticket {
    queue: Arc<Queue>,
    units: f64,
}

impl Ticket {
    /// Counts a finished run of `took` toward the rate.
    pub(crate) fn ran(&self, took: Duration) {
        let mut state = self.queue.state();
        state.ran.0 += took.as_secs_f64();
        state.ran.1 += self.units;
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        self.queue.state().held -= self.units;
    }
}
