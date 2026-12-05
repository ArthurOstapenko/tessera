//! Draft depth from measured round times.

use super::{MAX_K, SpecLen};
use std::collections::HashMap;

/// Weight of a new round time in the running mean.
const ALPHA: f64 = 0.1;

/// Mean ms, samples, and the last round of one key.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Timed {
    ms: f64,
    samples: u32,
    round: u64,
}

/// Round milliseconds by active streams and MTP draft depth.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadDepth {
    /// Rounds after which an unused depth is timed again.
    probe: u64,
    rounds: u64,
    ms: HashMap<(usize, usize), Timed>,
    pending: Option<(u32, f64)>,
}

impl LoadDepth {
    /// Rounds between times of an unused depth, by default.
    pub const DEFAULT_PROBE: usize = 64;

    /// Times an unused depth again after `probe` rounds.
    pub fn new(probe: usize) -> Self {
        Self {
            probe: probe as u64,
            rounds: 0,
            ms: HashMap::new(),
            pending: None,
        }
    }

    /// The probe interval. Zero keeps the fixed depth.
    pub fn probe(&self) -> usize {
        self.probe as usize
    }

    /// Sets the probe interval and keeps the times.
    pub fn set_probe(&mut self, probe: usize) {
        self.probe = probe as u64;
    }

    /// Whether this picks depths.
    pub fn on(&self) -> bool {
        self.probe > 0
    }

    /// Counts one round and picks its depth up to `cap`.
    pub fn pick<'s>(
        &mut self,
        specs: impl Iterator<Item = &'s SpecLen> + Clone,
        cap: usize,
    ) -> usize {
        self.rounds += 1;
        if !self.on() || cap > MAX_K {
            return cap;
        }
        let streams = specs.clone().count();
        let mut best = (cap, 0.0);
        for depth in (1..=cap).rev() {
            let Some(t) = self.ms.get(&(streams, depth)) else {
                return depth;
            };
            if t.samples < 2 || self.rounds - t.round > self.probe {
                return depth;
            }
            let tokens: f64 = specs.clone().map(|s| s.ratio(depth, None, depth).0).sum();
            if tokens / t.ms > best.1 {
                best = (depth, tokens / t.ms);
            }
        }
        best.0
    }

    /// Keeps the time of one steady round for `take`.
    pub fn time(&mut self, streams: usize, depth: usize, ms: f64) {
        let key = streams * (MAX_K + 1) + depth;
        self.pending = u32::try_from(key).ok().map(|key| (key, ms));
    }

    /// The round time that rank 0 sends to all ranks.
    pub fn take(&mut self) -> Option<(u32, f64)> {
        self.pending.take()
    }

    /// Adds a round time from `take` on each rank.
    pub fn observe(&mut self, (key, ms): (u32, f64)) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let key = key as usize;
        let at = (key / (MAX_K + 1), key % (MAX_K + 1));
        let t = self.ms.entry(at).or_insert(Timed {
            ms,
            samples: 0,
            round: 0,
        });
        // The first round of a shape can include warm-up.
        let weight = if t.samples < 2 { 1.0 } else { ALPHA };
        t.ms += weight * (ms - t.ms);
        t.samples += 1;
        t.round = self.rounds;
    }
}
