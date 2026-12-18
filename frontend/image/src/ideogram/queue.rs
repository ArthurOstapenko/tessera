//! Planned work waiting for the worker, refused past a wait.

use crate::http::Refused;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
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
    pub bytes: Memory,
}

/// Future host allocations until a ticket finishes.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Memory {
    pub inputs: u64,
    pub decode: u64,
    pub screen: u64,
    pub magic: u64,
    pub worker: u64,
    /// Device growth on unified memory, refused past capacity elsewhere.
    pub device: u64,
    pub rgba: u64,
    pub wire: u64,
}

impl Memory {
    /// One decoder and one worker can run on separate jobs.
    pub(super) fn peak(jobs: impl Iterator<Item = Self>) -> u64 {
        let (mut decode, mut worker, mut peak) = (0u64, 0u64, 0u64);
        let mut sum = 0u64;
        for job in jobs {
            // A job expands, paints and serializes in order.
            let other = job.other();
            let cpu = job.decode.saturating_sub(other);
            let gpu = job.worker.saturating_add(job.device);
            let gpu = gpu.saturating_add(job.rgba).saturating_sub(other);
            peak = peak
                .max(decode.saturating_add(gpu))
                .max(worker.saturating_add(cpu));
            decode = decode.max(cpu);
            worker = worker.max(gpu);
            sum = sum.saturating_add(job.inputs).saturating_add(other);
        }
        sum.saturating_add(peak)
    }

    /// The largest of the reply, expansion and screening parts.
    fn other(&self) -> u64 {
        let reply = self.rgba.saturating_add(self.wire);
        reply.max(self.magic).max(self.screen)
    }
}

/// Queued work and measured stage rates.
pub(crate) struct Queue {
    wait: Duration,
    reserve: u64,
    /// Cache bytes the worker frees for admitted work.
    cached: AtomicU64,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    held: Work,
    next: u64,
    memory: BTreeMap<u64, Memory>,
    /// Sum of each live ticket's admitted peak.
    taken: u64,
    running: Option<u64>,
    dit: Rate,
    magic: Rate,
}

#[derive(Default)]
struct Rate {
    seconds: f64,
    units: f64,
}

impl State {
    /// Planned time of the admitted work but `own`.
    fn ahead(&self, own: Work) -> Duration {
        let dit = self.dit.seconds((self.held.dit - own.dit).max(0.0));
        let prompts = self.held.prompts.saturating_sub(own.prompts) as f64;
        let ahead = dit + self.magic.seconds(prompts);
        Duration::try_from_secs_f64(ahead).unwrap_or(Duration::MAX)
    }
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
            cached: AtomicU64::new(0),
            state: Mutex::default(),
        })
    }

    /// Records the cache bytes the worker can drop.
    pub(super) fn cache(&self, bytes: u64) {
        self.cached.store(bytes, Ordering::Relaxed);
    }

    /// Free bytes for the reserve and every live ticket.
    pub(super) fn need(&self) -> u64 {
        let state = self.state();
        Memory::peak(state.memory.values().copied()).saturating_add(self.reserve)
    }

    /// Bytes promised to every ticket but the running job.
    pub(super) fn queued(&self) -> u64 {
        let state = self.state();
        let waiting = state
            .memory
            .iter()
            .filter(|(id, _)| state.running != Some(**id));
        Memory::peak(waiting.map(|(_, m)| *m))
    }

    /// Bytes that tickets other than the running job hold now.
    pub(super) fn held(&self) -> u64 {
        let state = self.state();
        let mut held = 0u64;
        for (id, m) in &state.memory {
            if state.running != Some(*id) {
                held = held.saturating_add(m.inputs).saturating_add(m.other());
            }
        }
        held
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn admit(self: &Arc<Self>, work: Work) -> Result<Ticket, Error> {
        self.admit_with(work, tessera_engine::sizer::host_headroom)
    }

    /// Admits `work` if it fits in `free` plus worker caches.
    pub(super) fn admit_with(
        self: &Arc<Self>,
        work: Work,
        free: impl Fn() -> u64,
    ) -> Result<Ticket, Error> {
        let mut state = self.state();
        let mut memory = work.bytes;
        if work.prompts > 0 {
            memory.worker = memory.worker.max(memory.magic);
            memory.magic = 0;
        }
        let cached = self.cached.load(Ordering::Relaxed);
        let available = free().saturating_add(cached).saturating_sub(self.reserve);
        // Live tickets give back at most what they took.
        let mut host = memory;
        host.device = 0;
        let alone = Memory::peak([host].into_iter());
        let most = available.saturating_add(state.taken);
        if alone > most {
            let (need, most) = (gib(alone), gib(most));
            let msg = format!("the request needs {need} of memory, but at most {most} is free");
            return Err(never_fits(msg));
        }
        let ahead = state.ahead(Work::default());
        if (work.dit > 0.0 || work.prompts > 0)
            && let Some(busy) = late(self.wait, ahead)
        {
            return Err(busy.after(self.retry(ahead)).into());
        }
        let bytes = Memory::peak(state.memory.values().copied().chain([memory]));
        if bytes > available && state.memory.is_empty() {
            let (need, free) = (gib(bytes), gib(available));
            let msg = format!("the request needs {need} of memory, and {free} is free now");
            return Err(Refused::new(507, "insufficient_memory", msg).into());
        }
        if bytes > available {
            let msg = "insufficient memory for queued images";
            let busy = Refused::new(429, "rate_limit_exceeded", msg).after(ahead);
            return Err(busy.into());
        }
        let id = state.next;
        state.next = id.wrapping_add(1);
        state.memory.insert(id, memory);
        state.taken += alone;
        state.held.dit += work.dit;
        state.held.prompts += work.prompts;
        Ok(Ticket {
            id,
            queue: self.clone(),
            bytes: alone,
            total: Cell::new(work),
            left: Cell::new(work),
        })
    }

    /// Planned time of the admitted work.
    pub(super) fn ahead(&self) -> Duration {
        self.state().ahead(Work::default())
    }

    /// The time until work `ahead` is within the wait.
    fn retry(&self, ahead: Duration) -> Duration {
        ahead.saturating_sub(self.wait).max(Duration::from_secs(1))
    }

    /// A 429 past the wait, retried once `own` would fit.
    fn late(&self, waited: Duration, own: Work) -> Result<(), Error> {
        match late(self.wait, waited) {
            Some(busy) => Err(busy.after(self.retry(self.state().ahead(own))).into()),
            None => Ok(()),
        }
    }

    /// Seeds the denoiser rate with the warm-up step.
    pub(super) fn warmed(&self, took: Duration, units: f64) {
        self.state().dit.record(took, units);
    }
}

/// Bytes as GiB, to one decimal place.
pub(super) fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// A refusal clients must not retry: the job never fits.
pub(super) fn never_fits(msg: String) -> Error {
    Refused::new(400, "memory_limit_exceeded", msg).into()
}

/// The 429 for a wait of `elapsed`, if past `wait`.
fn late(wait: Duration, elapsed: Duration) -> Option<Refused> {
    let over = !wait.is_zero() && elapsed > wait;
    over.then(|| {
        let (seconds, most) = (elapsed.as_secs_f64(), wait.as_secs_f64());
        let msg = format!("image queue wait is about {seconds:.0} s, above --image-wait {most:.0}");
        Refused::new(429, "rate_limit_exceeded", msg)
    })
}

/// A job's place in the queue, given back on drop.
pub(super) struct Ticket {
    id: u64,
    queue: Arc<Queue>,
    bytes: u64,
    total: Cell<Work>,
    left: Cell<Work>,
}

impl Ticket {
    /// Marks the job the worker runs, which cache budgets skip.
    pub(super) fn started(&self) {
        self.queue.state().running = Some(self.id);
    }

    /// Allocated inputs are already reflected in live headroom.
    pub(super) fn prepared(&self) {
        let mut state = self.queue.state();
        let memory = state.memory.get_mut(&self.id).expect("live ticket");
        memory.inputs = 0;
        memory.decode = 0;
        memory.screen = 0;
    }

    pub(super) fn expanded(&self) {
        let mut state = self.queue.state();
        state.memory.get_mut(&self.id).expect("live ticket").magic = 0;
    }

    pub(super) fn waited(&self, wait: Duration) -> Result<(), Error> {
        self.queue.late(wait, self.left.get())
    }

    /// [`Self::waited`], for a thread without the ticket.
    pub(super) fn clock(&self) -> impl Fn(Duration) -> Result<(), Error> + use<> {
        let (queue, own) = (self.queue.clone(), self.left.get());
        move |waited| queue.late(waited, own)
    }

    /// Replaces estimates once captions and exact grids are known.
    pub(super) fn projected(&self, dit: f64) {
        let mut state = self.queue.state();
        let mut left = self.left.get();
        let mut total = self.total.get();
        if left.prompts > 0 {
            state.memory.get_mut(&self.id).expect("live ticket").worker = total.bytes.worker;
        }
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
        let memory = state.memory.get_mut(&self.id).expect("live ticket");
        *memory = Memory {
            wire: memory.wire,
            ..Memory::default()
        };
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
        state.memory.remove(&self.id);
        state.taken -= self.bytes;
        if state.running == Some(self.id) {
            state.running = None;
        }
    }
}
