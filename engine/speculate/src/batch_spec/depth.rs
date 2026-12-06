//! Load-aware MTP draft depth for batched rounds.

use super::{BatchMtp, DraftJob, SpecLen, admit};
use std::time::Instant;

/// A round's start and its paused sequence count.
pub(crate) type Mark = (Instant, usize);

impl BatchMtp<'_> {
    /// Hash of anchors, drafts, and accept counts so far.
    pub fn digest(&self) -> u32 {
        self.core.hash
    }

    /// Sets spare KV rows kept before admitting another request.
    pub fn with_admit_headroom(mut self, rows: usize) -> Self {
        self.core.admit = Box::new(admit::Headroom { rows });
        self
    }

    /// Configures adaptive or fixed draft length selection.
    pub fn with_spec_len(mut self, spec_len: SpecLen) -> Self {
        self.load = self.load.take().filter(|_| !spec_len.is_adaptive());
        self.spec_len = spec_len;
        self
    }

    /// Whether the policy picks depths and keeps unused position rates.
    pub(crate) fn load_on(&self) -> bool {
        self.load.as_ref().is_some_and(|l| l.on())
    }

    /// Marks the start of a verify round.
    pub(crate) fn mark(&self) -> Mark {
        let paused = self.paused_active.len() + self.paused_prefill.len();
        (Instant::now(), paused)
    }

    /// Drafts to chain for `jobs`, capped by their room.
    pub(crate) fn chain_for(&mut self, jobs: &[DraftJob]) -> usize {
        let avail = jobs.iter().map(|j| j.avail).min().unwrap_or(0);
        let Some(load) = &mut self.load else {
            return avail;
        };
        let specs = jobs.iter().map(|j| &self.active[j.active_idx].spec);
        load.pick(specs, avail)
    }

    /// Times a round that verified and drafted `chain` drafts.
    pub(crate) fn time_round(
        &mut self,
        (start, paused): Mark,
        spans: &[(usize, usize)],
        chain: usize,
        jobs: &[DraftJob],
    ) {
        let drafted = jobs
            .iter()
            .all(|j| self.active[j.active_idx].drafts.len() == chain);
        let steady = jobs.len() == spans.len()
            && spans.iter().all(|&(_, k)| k == chain)
            && drafted
            && self.mark().1 == paused;
        if let Some(load) = self.load.as_mut().filter(|l| steady && l.on()) {
            load.time(jobs.len(), chain, start.elapsed().as_secs_f64() * 1e3);
        }
    }

    /// The round time rank 0 sends, DFlash first.
    pub(crate) fn take_round_ms(&mut self) -> Option<(u32, f64)> {
        let dual = self.dual.as_mut().and_then(|p| p.pending_timing.take());
        dual.or_else(|| self.load.as_mut()?.take())
    }

    /// Adds a sent round time to DFlash or depth costs.
    pub(crate) fn fold_round_ms(&mut self, timing: Option<(u32, f64)>) {
        if let (Some(peer), Some((rows, ms))) = (self.dual.as_mut(), timing) {
            peer.adaptive.observe_step(rows as usize, ms);
        }
        if let (Some(load), Some(sent)) = (self.load.as_mut(), timing) {
            load.observe(sent);
        }
    }
}
