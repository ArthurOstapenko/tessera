//! Target-verified prompt continuations for a private causal KV slot.

#[cfg(test)]
mod lookup_test;

use super::*;
use tessera_engine_hooks::sample::plan::WalkPlan;
use tessera_speculate_core::guided::walk_ff;
use tessera_speculate_core::suffix::{SuffixCfg, SuffixState};

#[derive(Default)]
pub(super) struct Lookup {
    pub(super) depth: usize,
    suffix: Option<SuffixState>,
    stats: [u64; 3],
}

impl Lookup {
    pub(super) fn reset(&mut self) {
        self.suffix = None;
    }
}

impl Batch<'_> {
    /// Enables target verification for one stateless, unshared slot.
    pub fn prompt_lookup(&mut self, depth: usize) {
        self.lookup = Lookup {
            depth,
            suffix: None,
            stats: [0; 3],
        };
    }

    /// Verify passes, proposed rows, and reused draft rows.
    pub fn lookup_stats(&self) -> [u64; 3] {
        self.lookup.stats
    }

    pub(super) fn lookup_turn(&mut self) -> Result<bool, Error> {
        if self.active.len() != 1
            || self.engine.slots != 1
            || self.engine.stateful()
            || self.kept.is_some()
            || self.engine.rank().is_some()
            || self.engine.has_ple()
            || !self.engine.can_sample_rows()
        {
            return Ok(false);
        }
        let budget = self.rows().0;
        let seq = &mut self.active[0];
        let req = &seq.request;
        if seq.fed < seq.prompt_len
            || req.min_tokens != 0
            || req.think.is_some()
            || req.think_phase.is_some()
            || req.logprobs.is_some()
            || req.sampling.greedy()
            || !seq.edits.is_empty()
            || (req.guide.is_some() && !self.engine.device_masks())
        {
            return Ok(false);
        }
        let fixed = seq.pending();
        let limit = self
            .lookup
            .depth
            .min(budget.saturating_sub(fixed))
            .min(self.engine.context.saturating_sub(seq.fed + fixed))
            .min(req.max_tokens.saturating_sub(seq.made + 1));
        if limit == 0 || fixed == 0 {
            return Ok(false);
        }
        let suffix = self.lookup.suffix.get_or_insert_with(|| {
            SuffixState::new(
                SuffixCfg {
                    max_k: self.lookup.depth,
                    ..SuffixCfg::default()
                },
                &seq.history,
            )
        });
        let Some(drafts) = suffix.after(&seq.history, seq.pending.make_contiguous(), limit) else {
            return Ok(false);
        };
        let plan = match &req.guide {
            Some(guide) => walk_ff(
                &**guide,
                (seq.next.clone(), Vec::new()),
                &drafts,
                limit,
                &req.stop,
                0,
                None,
                |r| r.1.is_empty(),
            ),
            None => WalkPlan::unguided(drafts),
        };
        if !plan.has_spec() {
            return Ok(false);
        }
        let base = seq.fed;
        let rows: Vec<_> = seq
            .pending
            .iter()
            .chain(&plan.tokens)
            .enumerate()
            .map(|(i, &token)| Row {
                slot: seq.slot,
                position: (base + i) as u32,
                token,
            })
            .collect();
        let (picks, rules) = plan.pick_rows(fixed - 1);
        let (sizes, _) = launch_of(
            &rows,
            &picks,
            1,
            self.engine.context,
            self.engine.row_bucket_ctx(),
        );
        if sizes.iter().any(|(name, n)| {
            self.engine
                .graph
                .dims
                .iter()
                .any(|d| d.name == *name && d.size.max() < *n)
        }) {
            return Ok(false);
        }
        let allowed: Vec<_> = rules.into_iter().map(|r| r.0).collect();
        let params: Vec<_> = (0..picks.len()).map(|i| seq.sampler.ahead_row(i)).collect();
        let masks = req.guide.as_ref().map(|_| allowed.as_slice());
        let ids = self.engine.sample_picks(&rows, &picks, &params, masks)?;
        self.lookup.stats[0] += 1;
        self.lookup.stats[1] += plan.spec_count() as u64;
        self.launched(&[(0, true)], rows.len());
        let seq = &mut self.active[0];
        for (row, id) in picks.into_iter().zip(&ids) {
            let at = seq.fed - base;
            let end = row as usize + 1;
            if end != at + seq.pending()
                || !seq
                    .pending
                    .iter()
                    .eq(rows[at..end].iter().map(|r| &r.token))
            {
                break;
            }
            if at > 0 {
                self.lookup.stats[2] += 1;
            }
            seq.sampler.unit();
            if let Some(reason) = seq.advance(end - at, Target::Ids(std::slice::from_ref(id)), None)
            {
                (seq.sink)(Event::Done(reason));
                self.finish(0);
                break;
            }
        }
        Ok(true)
    }
}
