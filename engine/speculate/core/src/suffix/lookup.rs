//! Prompt lookup drafts that the target checks in its batch.

use super::{SuffixCfg, SuffixState};
use crate::guided::walk_ff;
use tessera_engine_hooks::sample::plan::WalkPlan;
use tessera_engine_hooks::{Allowed, Guide};

/// Suffix matches over the tokens of one sequence.
pub struct PromptLookup(SuffixState);

impl PromptLookup {
    /// Indexes `history` for drafts of at most `depth` tokens.
    pub fn new(depth: usize, history: &[u32]) -> Self {
        let cfg = SuffixCfg {
            max_k: depth,
            ..SuffixCfg::default()
        };
        Self(SuffixState::new(cfg, history))
    }

    /// At most `limit` drafts after `pending`, through `guide` from `next`.
    pub fn plan(
        &mut self,
        (history, pending): (&[u32], &[u32]),
        limit: usize,
        guide: Option<(&dyn Guide, Allowed, &[u32])>,
    ) -> Option<WalkPlan> {
        let drafts = self.0.after(history, pending, limit)?;
        Some(match guide {
            Some((guide, next, stop)) => {
                let first = (next, Vec::new());
                let fits = |r: &(Allowed, Vec<_>)| r.1.is_empty();
                walk_ff(guide, first, &drafts, limit, stop, 0, None, fits)
            }
            None => WalkPlan::unguided(drafts),
        })
    }
}

impl SuffixState {
    /// Finds a continuation after the accepted pending rows.
    pub fn after(&mut self, history: &[u32], tail: &[u32], limit: usize) -> Option<Vec<u32>> {
        self.sync(history);
        let max_out = limit.min(self.cfg.max_k);
        if max_out == 0 {
            return None;
        }
        let (_, best_pos) = self.find_pos(history, tail, self.cfg.min_len)?;
        Some(Self::take_cont(history, tail, best_pos, max_out))
    }
}
