//! Prompt lookup drafts that the target checks in its batch.

use tessera_engine_hooks::sample::plan::WalkPlan;
use tessera_engine_hooks::{Allowed, Guide};
use tessera_speculate_core::guided::walk_ff;
use tessera_speculate_core::suffix::{SuffixCfg, SuffixState};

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
