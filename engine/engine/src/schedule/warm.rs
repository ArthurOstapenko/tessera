//! Builds the kernels of every warm plan at once.

use crate::{Engine, Error, launch_of};
use std::ops::Range;
use std::sync::Arc;
use tessera_engine_forward::probe::{sample_at, sample_segmented};
use tessera_engine_forward::recipe;
use tessera_engine_hooks::{EXACT_TAIL_SPLIT, context_bucket, entries::conf_k, row_bucket};
use tessera_graph::DimName::{self, Context, Rows, Segments};
use tessera_graph::Role;
use tessera_lower::{Plan, Wants};
use tessera_run::{PlanSpec, wanting_batch};

/// One plan request collected for parallel warm lowering.
pub(super) struct WarmEntry {
    pub sizes: Vec<(DimName, u64)>,
    pub filled: usize,
    pub wants: Wants,
    pub peek: bool,
}

/// Deferred prefill head-vs-headless step count check.
pub(super) struct HeadCheck {
    pub wants_idx: usize,
    pub headless_idx: usize,
    pub key: (usize, usize, usize, Wants, Wants, u64),
}

/// Maximum plans lowered per parallel prebuild chunk.
const PREBUILD_BATCH: usize = 32;

tessera_lower::knob_table! {
    kernel "warm" as WarmKnobs;
    // Max decode rows per slot warmed for suffix buckets.
    per_slot_cap, knob 1..=usize::MAX as u64, unset;
}

impl Engine {
    /// Whether prompt rows use 128-row fine buckets above 256.
    pub fn fine_prompt_rows(&self) -> bool {
        self.row_bucket_ctx().fine
    }

    /// Uncapped single-slot decode verify rows warmed for suffix flushes.
    pub(crate) fn warm_solo_per_slot(&self) -> usize {
        let knob = self.knob_reader();
        let raw = if knob("spec", "suffix_min").unwrap_or(4) > 0 {
            knob("spec", "suffix_max")
                .unwrap_or(15)
                .max(15)
                .saturating_add(1)
        } else {
            1
        };
        raw.min(self.context.max(16))
    }

    /// Max decode verify rows per slot warmed for sub-slot batches.
    pub(crate) fn warm_per_slot(&self) -> usize {
        let raw = self.warm_solo_per_slot();
        self.knob_reader()("warm", "per_slot_cap").map_or(raw, |cap| raw.min(cap.max(1)))
    }

    /// Context checkpoints to warm for a `(rows, prefill, context)` bucket.
    pub(crate) fn warm_contexts(&self, rows: usize, prefill: bool, context: usize) -> Vec<usize> {
        let period = usize::from(self.recurrent) * self.zigzag_ratio;
        let tail = self
            .knob("kv", "exact_tail_split", 0)
            .unwrap_or(EXACT_TAIL_SPLIT);
        let stateful_tail =
            prefill && self.stateful && tail > 0 && rows == self.launch_bucket(tail);
        let wide = (prefill && rows == self.chunk(self.prefill_chunk))
            || (self.yoco_tail > 0 && rows == self.launch_bucket(self.yoco_tail))
            || stateful_tail;
        let spec_cap = self.knob_reader()("warm", "per_slot_cap").unwrap_or(32);
        let period_b = !prefill
            && ((period > 1 && rows == period) || (self.taps.is_some() && rows <= spec_cap));
        let max = self.context;
        recipe::warm_contexts(rows, prefill, context, max, (wide, period_b))
    }

    /// Builds the kernels of every `(rows, prefill, context)` at once.
    pub fn prebuild(
        &mut self,
        warms: impl IntoIterator<Item = (usize, bool, usize)>,
    ) -> Result<(), Error> {
        if let Some(steps) = self.runner.sync_cache_budget()? {
            let floor = if self.runner.platform().integrated {
                tessera_run::lowered_unified_floor()
            } else {
                0
            };
            self.plans.set_max_steps(steps.max(floor));
        }
        let _trim = tessera_run::TrimGuard;
        let mut jobs = Vec::new();
        let (mut entries, mut checks, mut buckets) = (Vec::new(), Vec::new(), Vec::new());
        let mut flush = |this: &mut Self,
                         entries: &mut Vec<WarmEntry>,
                         checks: &mut Vec<HeadCheck>,
                         buckets: &mut Vec<Range<usize>>| {
            if entries.is_empty() {
                return;
            }
            let results = this.lower_warm_entries(entries);
            let mut by_headless = vec![None; entries.len()];
            for (ci, c) in checks.iter().enumerate() {
                by_headless[c.headless_idx] = Some(ci);
            }
            for range in buckets.drain(..) {
                for i in range {
                    let Ok(plan) = &results[i] else {
                        // `warm_at` reports the plans that fail to lower.
                        break;
                    };
                    if let Some(ci) = by_headless[i] {
                        let c = &checks[ci];
                        let Ok(wp) = &results[c.wants_idx] else {
                            break;
                        };
                        let pref = plan.steps.len() > wp.steps.len();
                        this.head_pref.insert(c.key, pref);
                        if pref {
                            continue;
                        }
                    }
                    this.runner.gather(plan, &mut jobs);
                }
            }
            entries.clear();
            checks.clear();
        };
        let mut has_decode = false;
        for (rows, prefill, context) in warms {
            has_decode |= !prefill;
            for ctx in self.warm_contexts(rows, prefill, context) {
                if !entries.is_empty() && entries.len() >= PREBUILD_BATCH {
                    flush(self, &mut entries, &mut checks, &mut buckets);
                }
                let start = entries.len();
                self.warm_specs(rows, prefill, ctx, &mut entries, &mut checks);
                if prefill && rows > 1 {
                    self.warm_multi_prefill(rows, ctx, &mut entries);
                }
                buckets.push(start..entries.len());
            }
        }
        flush(self, &mut entries, &mut checks, &mut buckets);
        if has_decode {
            for plan in self.prebuild_unembed() {
                self.runner.gather(&plan, &mut jobs);
            }
        }
        let res = self.runner.build(jobs);
        crate::trim_heap();
        Ok(res?)
    }

    /// Lowers shared unembed plans across decode buckets up to `slots`.
    fn prebuild_unembed(&mut self) -> Vec<Arc<Plan>> {
        let Some(entry) = self.unembed else {
            return Vec::new();
        };
        let mut wants = vec![Wants::roles(&self.graph, entry, &[Role::Tokens])];
        if conf_k(&self.graph, entry).is_some_and(|k| self.draft_vocab_cap.is_none_or(|v| v >= k)) {
            wants.push(Wants::roles(
                &self.graph,
                entry,
                &[Role::Candidates, Role::Picks],
            ));
        }
        let (mut specs, cap, mut r) = (Vec::new(), row_bucket(self.slots.max(1)), 1usize);
        while r <= cap {
            let filled = row_bucket(r);
            let mut sizes = vec![(Rows, filled as u64)];
            if let Some(v) = self.draft_vocab_cap {
                sizes.push((DimName::named("DraftVocab"), v as u64));
            }
            for &w in &wants {
                specs.push(PlanSpec {
                    graph: &self.graph,
                    entry,
                    wants: w,
                    sizes: sizes.clone(),
                    upto: &[],
                });
            }
            r = filled.saturating_add(1);
        }
        wanting_batch(&mut self.plans, &specs, &self.device)
            .into_iter()
            .flatten()
            .collect()
    }

    /// Pre-binds max unembed scratch and restores the kept plan.
    pub fn warm_unembed(&mut self) -> Result<(), Error> {
        let Some(entry) = self.unembed else {
            return Ok(());
        };
        let mut wants = vec![Wants::roles(&self.graph, entry, &[Role::Tokens])];
        if conf_k(&self.graph, entry).is_some_and(|k| self.draft_vocab_cap.is_none_or(|v| v >= k)) {
            wants.push(Wants::roles(
                &self.graph,
                entry,
                &[Role::Candidates, Role::Picks],
            ));
        }
        let filled = row_bucket(self.slots.max(1));
        let mut sizes = vec![(Rows, filled as u64)];
        if let Some(v) = self.draft_vocab_cap {
            sizes.push((DimName::named("DraftVocab"), v as u64));
        }
        let cur = self.runner.plan();
        if !cur.kept.is_empty() {
            self.kept_plan = Some(cur.clone());
        }
        self.invalidate_bias_upload();
        let mut res = Ok(());
        for w in wants {
            let step = self
                .plans
                .wanting_shared(&self.graph, entry, w, &sizes, &[], &self.device)
                .map_err(Error::from)
                .and_then(|(plan, _)| self.runner.replan_shared(plan).map_err(Error::from));
            if let Err(e) = step {
                res = Err(e);
                break;
            }
        }
        self.ensure_kept_plan()?;
        res
    }

    /// Reclaims oversized scratch buffers on unified memory after warming.
    pub fn trim_scratch(&mut self) -> Result<(), Error> {
        self.runner.trim_scratch().map_err(Error::from)
    }

    /// Lowers and compiles plans for `rows` rows.
    pub fn warm(&mut self, rows: usize, prefill: bool) -> Result<(), Error> {
        let at = if prefill { rows } else { 1 };
        self.warm_at(rows, prefill, at)
    }

    /// Validates one minimal plan at `rows`, without context expansion.
    pub fn warm_minimal(&mut self, rows: usize, prefill: bool) -> Result<(), Error> {
        let _trim = tessera_run::TrimGuard;
        let context = if prefill { rows } else { 1 };
        let res = (|| {
            let b = self.row_bucket_ctx();
            let (sample, picks) = sample_at(rows, prefill, self.slots, self.context, context);
            let (sizes, [filled, _]) = launch_of(&sample, &picks, self.slots, self.context, b);
            let entries = [WarmEntry {
                sizes,
                filled,
                wants: self.wants_full(),
                peek: false,
            }];
            let plan = self
                .lower_warm_entries(&entries)
                .into_iter()
                .next()
                .expect("one minimal warm entry")?;
            self.runner.replan_shared(plan)?;
            Ok(())
        })();
        crate::trim_heap();
        res
    }

    /// Lowers and compiles plans for `rows` rows at `context`.
    pub fn warm_at(&mut self, rows: usize, prefill: bool, context: usize) -> Result<(), Error> {
        if let Some(steps) = self.runner.sync_cache_budget()? {
            let floor = if self.runner.platform().integrated {
                tessera_run::lowered_unified_floor()
            } else {
                0
            };
            self.plans.set_max_steps(steps.max(floor));
        }
        let _trim = tessera_run::TrimGuard;
        let res = (|| {
            let (mut entries, mut checks) = (Vec::new(), Vec::new());
            for ctx in self.warm_contexts(rows, prefill, context) {
                self.warm_specs(rows, prefill, ctx, &mut entries, &mut checks);
                if prefill && rows > 1 {
                    self.warm_multi_prefill(rows, ctx, &mut entries);
                }
            }
            let results = self.lower_warm_entries(&entries);
            let mut by_headless = vec![None; entries.len()];
            for (ci, c) in checks.iter().enumerate() {
                by_headless[c.headless_idx] = Some(ci);
            }
            let mut steps_by = vec![0usize; entries.len()];
            for (i, res) in results.into_iter().enumerate() {
                let plan = res?;
                steps_by[i] = plan.steps.len();
                if let Some(ci) = by_headless[i] {
                    let c = &checks[ci];
                    let pref = plan.steps.len() > steps_by[c.wants_idx];
                    if !pref {
                        self.runner.replan_shared(plan)?;
                    }
                    self.head_pref.insert(c.key, pref);
                    continue;
                }
                self.runner.replan_shared(plan)?;
            }
            Ok(())
        })();
        crate::trim_heap();
        res
    }

    /// Collects headed and headless multi-slot prefill entries.
    fn warm_multi_prefill(&self, rows: usize, context: usize, entries: &mut Vec<WarmEntry>) {
        self.push_multi_prefill(rows, context, self.wants_full(), true, entries);
        let fill = self.fill_wants();
        self.push_multi_prefill(rows, context, fill, false, entries);
        if self.taps.is_some() {
            let taps = Wants::role(&self.graph, self.full, Role::Taps);
            if taps != fill {
                self.push_multi_prefill(rows, context, taps, false, entries);
            }
        }
    }

    /// Collects multi-slot batched prefill entries for `(Segments, Picks)`.
    fn push_multi_prefill(
        &self,
        rows: usize,
        context: usize,
        wants: Wants,
        headed: bool,
        entries: &mut Vec<WarmEntry>,
    ) {
        let fold = self.fold_cap();
        let floor = EXACT_TAIL_SPLIT / 4;
        if self.slots <= 1 || rows < floor * 2 || rows > fold {
            return;
        }
        let b = self.row_bucket_ctx();
        let ctx_bucket = context_bucket(context.min(self.context), self.context);
        let max_segs = self.slots.min(rows / floor);
        let mut segs = 2usize;
        while segs <= max_segs {
            let (sample, seg_ends) = sample_segmented(rows, segs, self.context);
            let picks: &[u32] = if headed { &seg_ends } else { &[] };
            let (mut sizes, [filled, _]) = launch_of(&sample, picks, self.slots, self.context, b);
            if let Some((_, c)) = sizes.iter_mut().find(|(d, _)| *d == Context) {
                *c = (*c).max(ctx_bucket);
            }
            entries.push(WarmEntry {
                sizes,
                filled,
                wants,
                peek: false,
            });
            segs = segs.saturating_mul(2);
        }
    }

    /// Collects `(filled, segs, picks)` warmed for multi-slot prefill.
    #[cfg(test)]
    pub(crate) fn multi_prefill_dims(&self, rows: usize, context: usize) -> Vec<(usize, u64, u64)> {
        let mut entries = Vec::new();
        self.push_multi_prefill(rows, context, self.wants_full(), true, &mut entries);
        Self::entry_dims(&entries)
    }

    /// Collects headed and headless `(filled, segs, picks)` multi-slot prefill entries.
    #[cfg(test)]
    pub(crate) fn multi_prefill_all(&self, rows: usize, context: usize) -> Vec<(usize, u64, u64)> {
        let mut entries = Vec::new();
        self.warm_multi_prefill(rows, context, &mut entries);
        Self::entry_dims(&entries)
    }

    #[cfg(test)]
    fn entry_dims(entries: &[WarmEntry]) -> Vec<(usize, u64, u64)> {
        entries
            .iter()
            .map(|e| {
                let dim = |d| {
                    e.sizes
                        .iter()
                        .find(|&&(k, _)| k == d)
                        .map_or(0, |&(_, v)| v)
                };
                (e.filled, dim(Segments), dim(DimName::Picks))
            })
            .collect()
    }

    fn lower_warm_entries(
        &mut self,
        entries: &[WarmEntry],
    ) -> Vec<Result<Arc<Plan>, tessera_lower::Error>> {
        let upto = &[Context, Segments];
        let graphs = (&self.graph, &self.owned, &self.split, &self.split_owned);
        let specs: Vec<PlanSpec<'_>> = entries
            .iter()
            .map(|e| {
                let mut sizes = e.sizes.clone();
                crate::bounded::add_frame_dim(&self.graph, &mut sizes);
                let graph =
                    crate::ranks::pick_graph(graphs, &self.device, !e.peek, e.filled, &mut sizes);
                PlanSpec {
                    graph,
                    entry: self.full,
                    wants: e.wants,
                    sizes,
                    upto,
                }
            })
            .collect();
        wanting_batch(&mut self.plans, &specs, &self.device)
    }
}
