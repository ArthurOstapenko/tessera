//! Single-active-slot tree-mask verification inside `BatchDFlash`.

use super::{DFlash, DFlashJob, DFlashRound, DFlashTaps, GuidedRound};
use crate::spec_len::{BatchSkip, SpecStats};
use std::time::Instant;
use tessera_engine_hooks::{Error, Pick, TapsBuf, VerifyOut};
use tessera_speculate::round::{KeepRule, Round, RoundEnd, commit_of, observe_verified};
use tessera_speculate_core::follow::span;
use tessera_speculate_draft::ChunkTaps;
use tessera_speculate_tree::{
    LogitsDraft, TreeConfig, align_tree_budget, build_lattice_tree_at, build_logits_at,
    verify_greedy, verify_sampled,
};

/// Tree DFlash steps on the shared round.
pub(crate) trait TreeRound {
    fn clear_pending_trees(&mut self);
    fn try_draft_tree(
        &mut self,
        jobs: &[DFlashJob],
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        finished: Option<&[bool]>,
    ) -> Result<Option<f64>, Error>;
    fn can_tree_draft(&self, jobs: &[DFlashJob], live: usize) -> Option<TreeConfig>;
    fn draft_tree_solo(
        &mut self,
        job: &DFlashJob,
        tcfg: TreeConfig,
        raw_taps: &TapsBuf,
        cached_host: Option<Vec<f32>>,
        finished: Option<&[bool]>,
    ) -> Result<f64, Error>;
    fn prep_tree_overlap(
        &mut self,
        slot: u32,
        start: usize,
        backbone_len: usize,
    ) -> Result<bool, Error>;
    fn verify_tree_solo(&mut self) -> Result<(), Error>;
}

impl<'a> TreeRound for Round<'a, DFlash<'a>> {
    /// Clears pending speculative trees across active slots.
    fn clear_pending_trees(&mut self) {
        for s in &mut self.active {
            s.d.pending_tree = None;
        }
    }

    /// Runs solo tree drafting when eligible, else clears pending trees.
    fn try_draft_tree(
        &mut self,
        jobs: &[DFlashJob],
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        finished: Option<&[bool]>,
    ) -> Result<Option<f64>, Error> {
        let dead = finished.map_or(0, |f| f.iter().filter(|&&b| b).count());
        let live = self.active.len().saturating_sub(dead);
        if let Some(tcfg) = self.can_tree_draft(jobs, live) {
            return Ok(Some(self.draft_tree_solo(
                &jobs[0],
                tcfg,
                raw_taps,
                cached_host.take(),
                finished,
            )?));
        }
        for job in jobs {
            self.active[job.active_idx].d.pending_tree = None;
        }
        Ok(None)
    }

    /// Returns tree config when one unguided slot can tree-draft.
    fn can_tree_draft(&self, jobs: &[DFlashJob], live: usize) -> Option<TreeConfig> {
        let tcfg = self.draft.tree?;
        if tcfg.budget < 2
            || live != 1
            || jobs.len() != 1
            || !self.core.target.has_tree_verify()
            || !(self.draft.drafter.has_lattice() || self.draft.drafter.has_logits())
        {
            return None;
        }
        let item = &self.active[jobs[0].active_idx];
        if item.seq.guided.is_some() || item.seq.request.min_tokens != 0 || item.seq.live.is_some()
        {
            return None;
        }
        Some(tcfg)
    }

    /// Runs one lattice or logits draft and attaches a `SpecTree`.
    fn draft_tree_solo(
        &mut self,
        job: &DFlashJob,
        tcfg: TreeConfig,
        raw_taps: &TapsBuf,
        cached_host: Option<Vec<f32>>,
        finished: Option<&[bool]>,
    ) -> Result<f64, Error> {
        let t0 = Instant::now();
        let (tap_w, drafter) = (self.cfg.tap_width, &mut *self.draft.drafter);
        let outs = if job.d_old == job.d_new {
            let wants = drafter.draft_wants_for_entry(1, true, job.gumbel.is_none());
            drafter.run_cached_batch_wide(
                &[(job.slot, job.anchor, job.d_new)],
                &[job.gumbel],
                wants,
                false,
            )?
        } else {
            let raw_dev = matches!(raw_taps, TapsBuf::Device { .. });
            let all_dev = if job.use_pending {
                self.active[job.active_idx].d.skip.staged.is_device()
            } else {
                raw_dev
            };
            if !all_dev && job.use_pending {
                let it = &mut self.active[job.active_idx];
                if it.d.skip.staged.is_device() {
                    it.d.skip.staged.drain_host(drafter.runner_mut(), tap_w)?;
                    drafter.note_stage(it.d.skip.take_stats());
                }
            }
            let need_host = !all_dev && !job.use_pending;
            let host =
                BatchSkip::host_taps(need_host, raw_taps, cached_host, self.core.target.runner())?;
            let mut taps = DFlashTaps {
                host,
                active: &mut self.active,
                raw: raw_taps,
                tap_w,
                target: self.core.target,
            };
            let wants = drafter.draft_wants_for_entry(0, true, job.gumbel.is_none());
            loop {
                let tj = taps.tap_job(job);
                match drafter.run_taps_batch(&[tj], wants) {
                    Ok(o) => break o,
                    Err(e) => {
                        if !taps.retry(drafter, std::slice::from_ref(job))? {
                            return Err(e);
                        }
                    }
                }
            }
        };
        let has_lattice = drafter.has_lattice();
        let lattice = if has_lattice {
            drafter.read_draft_lattice(&outs)?
        } else {
            None
        };
        let raw_logits = if !has_lattice {
            drafter.read_draft_logits(&outs)?
        } else {
            None
        };
        let has_markov = drafter.has_markov();
        let linear = if let Some((k, ref cands, ref scores)) = lattice
            && !drafter.ttt_enabled()
            && k > 0
            && cands.len().is_multiple_of(k)
        {
            tessera_engine_hooks::gumbel::decode_lattice(
                cands,
                scores,
                cands.len() / k,
                k,
                &[job.gumbel],
            )
        } else {
            drafter.read_draft_coupled(&outs, &[job.gumbel])?
        };
        let draft_k = drafter.draft_k();
        self.active[job.active_idx]
            .d
            .skip
            .finish_flush(drafter.runner_mut(), job.d_new);
        self.assign_drafts(std::slice::from_ref(job), linear, finished);
        let max_tree = if self.core.target.stateful() { 32 } else { 64 };
        let cap = self
            .core
            .max_ctx
            .saturating_sub(self.active[job.active_idx].seq.start)
            .min(self.core.prefill_chunk)
            .min(max_tree);
        let mut built = None;
        if cap >= 2 {
            let budget = align_tree_budget(tcfg.budget, cap);
            let depth_n = job.avail.min(draft_k).min(tcfg.max_depth);
            if budget >= 2 && depth_n > 0 {
                let cfg = TreeConfig {
                    budget,
                    max_depth: depth_n,
                    ..tcfg
                };
                let spec = &self.active[job.active_idx].spec;
                let draft_ms = spec.draft_ms(depth_n);
                let cost = |m| spec.verify_ms(m) + draft_ms;
                let cost_fn: Option<&dyn Fn(usize) -> f64> = cfg.cost_prune.then_some(&cost);
                built = if let Some((k, cands, scores)) = lattice {
                    Some(
                        build_lattice_tree_at(
                            job.anchor,
                            (k, depth_n),
                            (&cands, &scores),
                            job.gumbel,
                            &cfg,
                            cost_fn,
                        )
                        .map_err(|_| Error::Rows)?,
                    )
                } else if let Some((vocab, logits, conf, backbone)) = raw_logits {
                    let draft = LogitsDraft {
                        logits: &logits,
                        vocab,
                        conf: conf.as_deref(),
                        backbone: backbone.as_deref(),
                        d2t: self.draft.drafter.d2t_table(),
                        backbone_only: has_markov,
                    };
                    Some(build_logits_at(
                        job.anchor, &draft, job.gumbel, &cfg, cost_fn,
                    ))
                } else {
                    None
                };
            }
        }
        if let Some(tree) = built
            && tree.len() > 1
        {
            let tree = if !self.core.target.stateful()
                || self.core.target.exact_tail_slack() < usize::MAX
            {
                tree.heavy_first_dfs()
            } else {
                tree
            };
            let it = &mut self.active[job.active_idx];
            it.d.pending_tree = Some(tree);
            it.d.last_lp = None;
            it.seq.suffix.reset_round();
            self.draft.drafter.ttt.clear_cached([job.slot]);
        } else {
            self.active[job.active_idx].d.pending_tree = None;
        }
        if let Some(tree) = &self.active[job.active_idx].d.pending_tree
            && self.core.target.has_ple()
        {
            let s = &self.active[job.active_idx].seq;
            let mut rows = Vec::with_capacity(tree.len());
            span(&mut rows, s.slot, s.start, tree.tokens().iter().copied());
            self.core.target.warm_ple(rows);
        } else {
            self.warm_ple(finished);
        }
        let draft_ms = t0.elapsed().as_secs_f64() * 1e3;
        if crate::is_lead(&*self.core.target) {
            SpecStats::record_draft_ms(draft_ms);
        }
        Ok(draft_ms)
    }

    /// Prepares overlapped `ctx_pre` on contiguous heavy backbone rows.
    fn prep_tree_overlap(
        &mut self,
        slot: u32,
        start: usize,
        backbone_len: usize,
    ) -> Result<bool, Error> {
        if !self.core.target.runner().supports_overlap()
            || !self.draft.overlap
            || self.core.draft_off
            || !self.draft.drafter.supports_overlap()
            || backbone_len == 0
        {
            return Ok(false);
        }
        let item = &self.active[0];
        let Some(d_start) = start.checked_sub(item.d.d_base) else {
            return Ok(false);
        };
        if item.d.skip.d_ctx_pos != d_start
            || !item.d.skip.staged.is_empty()
            || d_start + backbone_len + self.draft.block > self.draft.draft_ctx
        {
            return Ok(false);
        }
        self.draft
            .drafter
            .prepare_ctx_pre_batch(&[(slot, d_start, backbone_len)])
    }

    /// Runs tree-mask verification for the single active unguided slot.
    fn verify_tree_solo(&mut self) -> Result<(), Error> {
        let Some(tree) = self.active[0].d.pending_tree.take() else {
            return self.verify_round();
        };
        let n_nodes = tree.len();
        let (slot, start, room, sampling) = {
            let s = &self.active[0].seq;
            (
                s.slot,
                s.start,
                s.room(self.core.max_ctx),
                !s.request.fast_greedy(),
            )
        };
        let max_nodes = if self.core.target.stateful() { 32 } else { 64 };
        let cap = self
            .core
            .prefill_chunk
            .min(self.core.max_ctx)
            .min(max_nodes);
        let mut tree_rows = Vec::with_capacity(n_nodes);
        let mut local_err = None;
        let vote =
            if n_nodes <= 1 || room == 0 || start + n_nodes > self.core.max_ctx || n_nodes > cap {
                1usize
            } else {
                span(&mut tree_rows, slot, start, tree.tokens().iter().copied());
                // Reserve locally without nested pool-growth collectives before the vote.
                let res = match &mut self.core.kept {
                    Some(kept) => self.core.target.grow_kept_local(kept, &tree_rows),
                    None => Ok(()),
                };
                match res {
                    Ok(()) => 2,
                    Err(Error::Kept(
                        tessera_kv::Error::NoRoom(_) | tessera_kv::Error::TierFull,
                    )) => 1,
                    Err(e) => {
                        local_err = Some(e);
                        0
                    }
                }
            };
        match self.core.target.sync_min(vote)? {
            0 => return Err(local_err.unwrap_or(Error::RowPlace)),
            1 => return self.verify_round(),
            _ => {}
        }
        let rope_pos: Vec<u32> = tree
            .depths()
            .iter()
            .map(|&d| (start + usize::from(d)) as u32)
            .collect();
        let meta = tree.meta_u32(start as u32);
        let pick = if sampling { Pick::Host } else { Pick::Top };
        let picks = vec![pick; n_nodes];
        let backbone_len = (0..n_nodes)
            .take_while(|&i| i == 0 || tree.parents()[i] == (i - 1) as i32)
            .count();
        let armed = self.prep_tree_overlap(slot, start, backbone_len)?;
        let started = Instant::now();
        let cold0 = (
            self.core.target.runner().cold_events(),
            self.draft.drafter.cold_events(),
        );
        let step = if armed {
            let draft = &mut self.draft;
            let mut cb = |addr, elem| draft.drafter.queue_ctx_pre(addr, elem);
            self.core.target.tree_verify_on_taps(
                &tree_rows,
                &rope_pos,
                &meta,
                &picks,
                Some(&mut cb),
            )
        } else {
            self.core
                .target
                .step_tree_verify(&tree_rows, &rope_pos, &meta, &picks)
        };
        let overlapped = self.draft.drafter.take_overlap_launched();
        let (vout, raw_taps) = match step {
            Ok(pair) => pair,
            Err(e) => {
                let _ = self.draft.drafter.drain_overlap();
                return Err(e);
            }
        };
        let verify_cold = (
            self.core.target.runner().cold_events(),
            self.draft.drafter.cold_events(),
        ) != cold0;
        let (tv, step_lps) = if sampling {
            let VerifyOut::Logits(mut logits, vocab) = vout else {
                return Err(Error::Scores);
            };
            let item = &mut self.active[0];
            let sv = verify_sampled(
                &tree,
                &mut logits,
                vocab,
                &mut item.seq.sampler,
                &[],
                0,
                item.seq.request.logprobs,
            )
            .map_err(|_| Error::Rows)?;
            (sv.verify, sv.logprobs)
        } else {
            let VerifyOut::Ids(ids) = vout else {
                return Err(Error::Scores);
            };
            let tv = verify_greedy(&tree, &ids, 0).map_err(|_| Error::Rows)?;
            (tv, Vec::new())
        };
        let on_backbone = overlapped
            && tv.accepted_indices.len() <= backbone_len
            && tv
                .accepted_indices
                .iter()
                .enumerate()
                .all(|(i, &idx)| i == idx);
        let use_overlap = on_backbone
            && start
                .checked_sub(self.active[0].d.d_base)
                .is_some_and(|d0| {
                    d0 + tv.accepted_indices.len() + self.draft.block <= self.draft.draft_ctx
                });
        let mut sel_taps = if use_overlap {
            raw_taps
        } else {
            if overlapped {
                self.draft.drafter.drain_overlap()?;
            }
            raw_taps.select_rows(
                self.core.target.runner(),
                &tv.accepted_indices,
                self.cfg.tap_width,
            )?
        };
        let spec_n = tree.max_depth();
        let spec_acc = tv.accepted_tokens.len();
        let ranked = self.core.target.rank().is_some();
        let exact = self.exact_reuse();
        let committed = commit_of(
            &tv.accepted_tokens,
            (spec_acc, tv.bonus),
            &mut self.core.hash,
        );
        let item = &mut self.active[0];
        let v = item.seq.settle(
            (0, spec_n),
            ((spec_acc, tv.bonus, step_lps), committed),
            ((spec_n, spec_acc), None),
            (self.core.max_ctx, KeepRule::block(ranked, exact)),
        );
        item.d.peak_rows = item.d.peak_rows.max(v.old_start + n_nodes);
        // Only the rows that settle keeps enter the state.
        let path = &tv.accepted_indices[..v.keep_n];
        let mut keep = vec![false; n_nodes];
        for &i in path {
            keep[i] = true;
        }
        self.core.target.commit_rows(&keep)?;
        let moves = tree.compact_moves(path, start).map_err(|_| Error::Rows)?;
        if !moves.is_empty() {
            let slots = vec![slot; moves.len()];
            let src: Vec<u32> = moves.iter().map(|&(s, _)| s as u32).collect();
            let dst: Vec<u32> = moves.iter().map(|&(_, d)| d as u32).collect();
            self.core.target.compact_kv(&slots, &src, &dst)?;
        }
        let verify_ms = started.elapsed().as_secs_f64() * 1e3;
        if crate::is_lead(&*self.core.target) {
            SpecStats::record_verify_ms(verify_ms);
            SpecStats::record_tree_nodes(n_nodes.saturating_sub(1));
        }
        let trackers = (&mut item.seq, &mut item.rates, &mut item.spec);
        observe_verified(
            &mut self.cfg.adaptive,
            trackers,
            (spec_n, spec_acc),
            (false, None),
            &v.committed,
        );
        let finished = [v.fin];
        let mut host = None;
        let mut jobs = Vec::with_capacity(1);
        if !v.fin {
            let at = if use_overlap && self.active[0].seq.start == start + tv.accepted_indices.len()
            {
                let d_new = self.active[0].seq.start - self.active[0].d.d_base;
                self.active[0].d.skip.d_ctx_pos = d_new;
                (self.active[0].seq.start, 0, 0)
            } else {
                if use_overlap {
                    self.draft.drafter.drain_overlap()?;
                    sel_taps = sel_taps.select_rows(
                        self.core.target.runner(),
                        &tv.accepted_indices,
                        self.cfg.tap_width,
                    )?;
                }
                (v.old_start, 0, 1 + v.accepted)
            };
            jobs.extend(self.queue_draft_job(0, at, (spec_n, spec_acc), &sel_taps, &mut host)?);
        }
        self.end_round(RoundEnd {
            rows: n_nodes,
            verify_ms,
            verify_cold,
            jobs,
            taps: &mut sel_taps,
            host,
            finished: &finished,
        })
    }
}
