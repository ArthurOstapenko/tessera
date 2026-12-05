//! Whether a batch takes one more request.

use super::{Admitted, BatchMtp};
use tessera_engine_hooks::{CoalesceCfg, CoalesceLeader, pick_waiting};
use tessera_kv::Stats;

/// The pool's room and the next request's need.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ask {
    /// The batch has other requests.
    pub busy: bool,
    /// Rows outside the pages of live answers.
    pub free: usize,
    /// Rows the prompt adds.
    pub prompt: usize,
}

impl Ask {
    pub(crate) fn of(pool: Stats, busy: bool, prompt: usize) -> Self {
        Self {
            busy,
            free: pool.size.saturating_sub(pool.worst.max(pool.active)),
            prompt,
        }
    }
}

/// Chooses on rank 0. Other ranks replay the result.
pub trait Admit: Send {
    fn admit(&mut self, ask: Ask) -> bool;
}

/// A busy batch keeps spare rows for its answers.
pub(crate) struct Headroom {
    pub rows: usize,
}

impl Headroom {
    pub(crate) const DEFAULT_ROWS: usize = 2048;
}

impl Default for Headroom {
    fn default() -> Self {
        Self {
            rows: Self::DEFAULT_ROWS,
        }
    }
}

impl Admit for Headroom {
    fn admit(&mut self, ask: Ask) -> bool {
        !ask.busy || ask.free >= ask.prompt + self.rows
    }
}

impl BatchMtp<'_> {
    /// Admits waiting requests, coalescing shared cold prefixes.
    pub(crate) fn admit_coalesced(&mut self) -> Vec<Admitted> {
        if self.active.iter().any(|s| s.cancelled) || self.has_paused() {
            return Vec::new();
        }
        let mut out: Vec<Admitted> = Vec::new();
        let (reuse, exact) = (self.can_reuse(), self.exact());
        let t = &*self.core.target;
        let (paged, st) = (t.lanes().is_some(), t.stateful());
        let on = reuse && paged && self.dual.is_none() && t.rank().is_none() && (!st || exact);
        let (mut start, mut pregrow) = (0, true);
        while start < self.core.waiting.len() {
            let busy = !self.active.is_empty() || !self.prefilling.is_empty() || !out.is_empty();
            let mut ls = Vec::new();
            let tgt = &self.core.target;
            for s in &self.prefilling {
                if on && s.resumed.is_none() && !s.solo_mode && !tgt.has_slot_visual(s.slot) {
                    let (t, sn) = (&s.request.tokens, Some(self.snaps.track(s.slot)));
                    let d = (t.len(), s.pos, s.mtp_valid);
                    ls.push(CoalesceLeader::of(s.slot, t, d, sn));
                }
            }
            for a in &out {
                if on && a.request.visual.is_none() {
                    let (t, k) = (&a.request.tokens, a.adopt.skip);
                    ls.push(CoalesceLeader::of(a.slot, t, (t.len(), k, k), None));
                }
            }
            for a in &self.active {
                if on && a.solo.is_none() && !tgt.has_slot_visual(a.slot) {
                    let d = (a.request.tokens.len(), a.start, a.mtp_valid);
                    let sn = Some(self.snaps.track(a.slot));
                    ls.push(CoalesceLeader::of(a.slot, &a.history, d, sn).fixed());
                }
            }
            let cfg = CoalesceCfg::mtp(on, exact, st).with_pregrow(pregrow);
            let (c, cuts) = (&mut self.core, &mut self.coalesce_cuts);
            let q = (c.kept.as_mut(), &mut c.free, &c.waiting, start);
            let mut ok = |pool, ex| !paged || c.admit.admit(Ask::of(pool, busy, ex));
            let (picked, need) = pick_waiting(q, &ls, cuts, cfg, reuse, &mut ok);
            let Some((idx, ad, _)) = picked else {
                if need > 0 && pregrow {
                    let _ = self.grow_kv_pool(need);
                    pregrow = false;
                    continue;
                }
                break;
            };
            self.coalesce_cuts[ad.slot as usize].clear();
            out.push(self.core.pop_admitted(idx, ad.slot, ad));
            (start, pregrow) = (idx, true);
        }
        out
    }
}
