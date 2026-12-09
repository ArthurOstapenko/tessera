//! Guided prefill, fast-forwarding verify, and DFlash tap sync.

use super::{BatchDFlash, DFlashJob, DFlashPrefill};
use crate::batch_spec::ActiveSeq;
use crate::batch_spec::guided::{
    emit_guided_verify, guided_slots, long_queue_rows, run_guided_target, settle_guided_anchor,
};
use crate::spec_len::DraftAction;
use crate::spec_loop::span;
use std::time::Instant;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Allowed, Error, TapsBuf, TokenLogprob};
use tessera_speculate_core::guided::pack_guided_batch;

pub(super) use crate::batch_spec::guided::settle_admitted;

impl BatchDFlash<'_> {
    /// Finishes final-row prefills for sampled or guided requests.
    pub(super) fn prefill_sampled_finals(&mut self) -> Result<usize, Error> {
        let (mut ready, rest): (Vec<_>, Vec<_>) = self
            .prefilling
            .drain(..)
            .partition(DFlashPrefill::is_sampled_final);
        self.prefilling = rest.into();
        ready.sort_by_key(|s| s.slot);
        let mut rows = Vec::with_capacity(ready.len());
        ready
            .iter()
            .for_each(|s| span(&mut rows, s.slot, s.pos, [s.request.tokens[s.pos]]));
        let picks: Vec<u32> = (0..rows.len() as u32).collect();
        self.ensure_pages(&rows)?;
        let words = self.core.target.words();
        let rules: Vec<_> = ready
            .iter()
            .map(|s| {
                s.guided
                    .as_ref()
                    .map_or_else(|| (Allowed::Any, Vec::new()), |g| g.greedy_next(words))
            })
            .collect();
        let dev_greedy = ready.iter().all(|s| s.request.fast_greedy())
            && rules.iter().all(|r| self.core.target.on_device(r));
        let (ids, mut logits, vocab, raw_taps) = if dev_greedy {
            let head = self.core.target.head_of(&rules)?;
            let (ids, t) = self
                .core
                .target
                .launch_local(&rows, &picks, head, true, false)?;
            (ids, Vec::new(), 0, t.expect("taps"))
        } else {
            let (l, v, t) = self.core.target.logits_local(&rows, &picks, true, false)?;
            (Vec::new(), l, v, t.expect("taps"))
        };
        let (mut jobs, mut cached_host) = (Vec::with_capacity(ready.len()), None);
        for (i, mut seq) in ready.into_iter().enumerate() {
            let (pos0, tap_start) = (seq.pos, seq.pos.max(seq.d_base));
            let commit = usize::from(tap_start == pos0);
            let mut sampler = seq
                .sampler
                .take()
                .unwrap_or_else(|| Sampler::of(&seq.request).with_gumbel(self.core.gumbel_coupled));
            let anchor = if dev_greedy {
                (ids[i], None)
            } else if let Some(g) = &seq.guided {
                let next = g.next();
                sampler.draw_lp_held(
                    &mut logits[i * vocab..(i + 1) * vocab],
                    Some(&next.0),
                    &next.1,
                    (&seq.request.stop, g.min_left()),
                    seq.request.logprobs,
                )
            } else {
                sampler.draw_lp(
                    &mut logits[i * vocab..(i + 1) * vocab],
                    None,
                    &[],
                    seq.request.logprobs,
                )
            };
            let job = if seq.guided.is_some() {
                self.accept_guided_prefill(
                    seq,
                    (tap_start, i, commit),
                    sampler,
                    anchor,
                    (&raw_taps, &mut cached_host),
                )?
            } else {
                self.accept_dflash_prefill(
                    seq,
                    (tap_start, i, commit),
                    sampler,
                    anchor,
                    &raw_taps,
                    &mut cached_host,
                )?
            };
            jobs.extend(job);
        }
        self.run_draft_jobs(jobs, &raw_taps, cached_host, None)?;
        Ok(rows.len())
    }

    fn accept_guided_prefill(
        &mut self,
        mut seq: DFlashPrefill,
        taps_at: (usize, usize, usize),
        mut sampler: Sampler,
        anchor_lp: (u32, Option<TokenLogprob>),
        (raw_taps, cached_host): (&TapsBuf, &mut Option<Vec<f32>>),
    ) -> Result<Option<DFlashJob>, Error> {
        let mut guided = seq.guided.take().expect("guided prefill");
        let (anchor, n) = (anchor_lp.0, seq.request.tokens.len());
        let (mut emitted, mut cancelled) = (seq.emitted, seq.cancelled);
        let done = settle_guided_anchor(
            &mut guided,
            &seq.request,
            (&mut seq.sink, &mut sampler),
            anchor_lp,
            (&mut emitted, &mut cancelled),
            (n, self.core.max_ctx, &mut self.core.hash),
        );
        let ended = done.is_some() || (self.core.target.rank().is_none() && cancelled);
        let history = seq.request.tokens.clone();
        let mut act = ActiveSeq::fresh(
            seq.slot,
            seq.request,
            seq.sink,
            history,
            (n, anchor, 0),
            sampler,
        );
        (act.emitted, act.cancelled, act.guided) = (emitted, cancelled, Some(guided));
        if ended {
            let len = act.history.len();
            self.free_slot(act.slot, act.history, len);
            return Ok(None);
        }
        self.activate_prefill(act, seq.d_base, taps_at, raw_taps, cached_host)
    }

    fn sync_d_base(&mut self, idx: usize, old_start: usize) -> (usize, bool) {
        let item = &mut self.active[idx];
        let synced = old_start >= item.d_base
            && item.skip.d_ctx_pos + item.skip.staged.rows(self.tap_width)
                == old_start - item.d_base;
        if !synced || item.seq.start - item.d_base + self.block > self.draft_ctx {
            item.d_base = old_start;
            item.skip.rebase(self.drafter.runner_mut());
        }
        let d_new = item.seq.start - item.d_base;
        (d_new, d_new + self.block <= self.draft_ctx)
    }

    pub(super) fn queue_draft_job(
        &mut self,
        idx: usize,
        (old_start, off, commit): (usize, usize, usize),
        (spec_n, spec_acc): (usize, usize),
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
    ) -> Result<Option<DFlashJob>, Error> {
        let avail = self.active[idx].seq.room(self.core.max_ctx);
        let item = &mut self.active[idx];
        item.skip.on_step(&item.spec, avail, spec_n, spec_acc);
        let (d_new, fits) = self.sync_d_base(idx, old_start);
        let slim = self
            .core
            .suffix_room(&self.active[idx].seq, self.active.len());
        if self.try_bypass(idx, (slim, fits), raw_taps, cached_host, (off, commit))? {
            return Ok(None);
        }
        let item = &mut self.active[idx];
        let staged = item.skip.stage_next(
            &item.spec,
            avail,
            (old_start - item.d_base, fits),
            raw_taps,
            cached_host,
            self.drafter.runner_mut(),
            self.core.target.runner(),
            (off, commit, self.tap_width),
        )?;
        self.drafter.note_stage(item.skip.take_stats());
        let Some((d_old, use_pending)) = staged else {
            item.seq.drafts.clear();
            item.last_lp = None;
            return Ok(None);
        };
        Ok(Some(DFlashJob {
            active_idx: idx,
            slot: item.seq.slot,
            d_old,
            d_new,
            anchor: item.seq.anchor,
            tap_row_off: off,
            commit,
            avail,
            use_pending,
            gumbel: item.seq.sampler.gumbel_key(0),
        }))
    }

    fn stage_skipped_taps(
        &mut self,
        idx: usize,
        old_start: usize,
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        (off, commit): (usize, usize),
    ) -> Result<(), Error> {
        let (_, fits) = self.sync_d_base(idx, old_start);
        let item = &mut self.active[idx];
        item.skip.last_action = DraftAction::Skip;
        if fits && commit > 0 {
            item.skip.staged.push_slice(
                self.drafter.runner_mut(),
                self.core.target.runner(),
                raw_taps,
                cached_host,
                (off, commit, self.tap_width),
            )?;
            self.drafter.note_stage(item.skip.take_stats());
        } else {
            item.skip.staged.release(self.drafter.runner_mut());
        }
        item.seq.drafts.clear();
        item.last_lp = None;
        Ok(())
    }

    fn drain_long_queue(&mut self, q_cap: usize) -> Result<bool, Error> {
        let Some((i, rows, take_n)) = self
            .active
            .iter()
            .enumerate()
            .find_map(|(i, s)| long_queue_rows(&s.seq, q_cap).map(|(r, n)| (i, r, n)))
        else {
            return Ok(false);
        };
        let s = &self.active[i].seq;
        let (slot, old_start, old_anchor) = (s.slot, s.start, s.anchor);
        self.ensure_pages(&rows)?;
        let taps = self.core.target.step_taps_only(&rows)?;
        let item = &mut self.active[i];
        let chunk = item.seq.guided.as_mut().expect("queue").drain_front(take_n);
        (item.seq.start, item.seq.anchor) = (old_start + take_n, chunk[take_n - 1]);
        item.seq.history.push(old_anchor);
        item.seq.history.extend_from_slice(&chunk[..take_n - 1]);
        item.peak_rows = item.peak_rows.max(item.seq.start);
        item.rates.scan(self.adaptive.tokens(), &chunk);
        let end = item.seq.start;
        self.save_prefill_snap(slot, end, end)?;
        self.drafter.ttt.clear_cached([slot]);
        self.stage_skipped_taps(i, old_start, &taps, &mut None, (0, take_n))?;
        Ok(true)
    }

    /// Runs verify and draft for batches with guided slots.
    pub(super) fn verify_and_draft_guided(&mut self) -> Result<(), Error> {
        let max_ctx = self.core.max_ctx;
        let cap = self
            .core
            .prefill_chunk
            .min(tessera_lower::RING_CHUNK)
            .min(max_ctx);
        let q_cap = (cap / self.active.len().max(1)).saturating_sub(1).max(1);
        if self.drain_long_queue(q_cap)? || self.active.is_empty() {
            return Ok(());
        }
        let batch = pack_guided_batch(
            self.core.target,
            &guided_slots(&self.active, max_ctx, |s| &s.seq),
        );
        self.ensure_pages(&batch.rows)?;
        let (s_count, any_spec) = (
            self.active.len(),
            batch.plans.iter().any(|p| p.plan.has_spec()),
        );
        let peek = self.exact_reuse() || (self.core.target.stateful() && any_spec);
        let all_greedy = self.active.iter().all(|s| s.seq.request.fast_greedy());
        let t0 = Instant::now();
        let mut run = run_guided_target(self.core.target, &batch, all_greedy, peek)?;
        let (ranked, rank) = (self.core.target.rank().is_some(), self.core.target.rank());
        let (mut jobs, mut finished) = (Vec::with_capacity(s_count), vec![false; s_count]);
        let (mut keep, mut cached_host, mut p_off) = (vec![false; batch.rows.len()], None, 0usize);
        for (i, ((&(off, k), gv), &p_cnt)) in batch
            .spans
            .iter()
            .zip(&batch.plans)
            .zip(&batch.pick_counts)
            .enumerate()
        {
            let s = &self.active[i].seq;
            let (old_start, old_anchor, prev_emitted) = (s.start, s.anchor, s.emitted);
            let dec = run.decode(&mut self.active[i].seq, gv, (off, k), (p_off, p_cnt));
            p_off += p_cnt;
            let (accepted, commit) = (dec.0, 1 + dec.0);
            let (committed, done, _) = emit_guided_verify(
                &mut self.active[i].seq,
                gv,
                dec,
                (max_ctx, true),
                &mut self.core.hash,
            );
            let (spec_n, spec_acc) = (gv.plan.spec_count(), gv.plan.spec_accepted(accepted));
            let (fin, slot, df_k, df_acc) = {
                let item = &mut self.active[i];
                let (df_k, df_acc) = if spec_n > 0 {
                    item.seq.suffix.observe(spec_n, spec_acc)
                } else {
                    item.seq.suffix.reset_round();
                    (0, 0)
                };
                if df_k > 0 {
                    let lp = item.last_lp.as_deref();
                    self.adaptive.observe(&mut item.rates, df_k, df_acc);
                    if lp.is_some() || item.spec.allow_zero() {
                        item.spec.observe(df_k, df_acc, lp);
                    }
                }
                item.rates.scan(self.adaptive.tokens(), &committed);
                let fin = done.is_some() || (!ranked && item.seq.cancelled);
                let keep_n = 1 + if fin {
                    (gv.fixed + (item.seq.emitted - prev_emitted)).min(accepted)
                } else {
                    accepted
                };
                keep[off..off + keep_n].fill(true);
                item.seq.history.push(old_anchor);
                item.seq.history.extend_from_slice(&committed[..keep_n - 1]);
                item.peak_rows = item.peak_rows.max(old_start + 1 + k);
                (fin, item.seq.slot, df_k, df_acc)
            };
            if fin {
                finished[i] = true;
                continue;
            }
            if self.drafter.ttt.active() {
                if df_k > 0 && !gv.plan.forced.iter().any(|&f| f) {
                    self.drafter
                        .ttt
                        .observe_batch(slot, old_anchor, &committed, df_k, None, rank);
                } else {
                    self.drafter.ttt.clear_cached([slot]);
                }
            }
            let seq = &self.active[i].seq;
            let can_spec = seq
                .guided
                .as_ref()
                .is_none_or(|g| g.can_speculate(self.core.target, !seq.request.fast_greedy()));
            if !can_spec {
                self.stage_skipped_taps(
                    i,
                    old_start,
                    &run.raw_taps,
                    &mut cached_host,
                    (off, commit),
                )?;
            } else {
                jobs.extend(self.queue_draft_job(
                    i,
                    (old_start, off, commit),
                    (df_k, df_acc),
                    &run.raw_taps,
                    &mut cached_host,
                )?);
            }
        }
        if peek {
            self.core.target.commit_rows(&keep)?;
        }
        let verify_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.finish_draft_round(
            batch.rows.len(),
            verify_ms,
            jobs,
            &run.raw_taps,
            cached_host,
            &finished,
        )
    }
}
