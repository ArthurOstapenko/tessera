//! Guided prefill, fast-forwarding verify, and MTP KV sync for `BatchMtp`.

use super::{ActiveSeq, BatchMtp, DraftJob, PrefillSeq, retire_finished};
use crate::batch_dual::taps_slice;
use crate::draft_vocab::DraftVocabState;
use crate::mtp_draft::MtpSpan;
use crate::spec_loop::{fnv_u32, span};
use tessera_engine_hooks::guide::spec::{
    EmitCtx, GuidedBatch, GuidedSlot, chunk_ranges, finish_guided_step, pack_guided_batch,
};
use tessera_engine_hooks::sample::{Sampler, Target, accept};
use tessera_engine_hooks::{Error, Reason, Row, TapsBuf};
use tessera_lower::Wants;

pub(super) use tessera_engine_hooks::guide::spec::settle_admitted;

impl BatchMtp<'_> {
    /// Finishes final prefill chunk for a guided sequence.
    pub(super) fn finish_guided_prefill(
        &mut self,
        mut seq: PrefillSeq,
        rows: &[Row],
        pos0: usize,
        n: usize,
    ) -> Result<(), Error> {
        let mut guided = seq.guided.take().expect("guided prefill");
        let mut sampler = seq
            .sampler
            .take()
            .unwrap_or_else(|| Sampler::of(&seq.request));
        let (anchor, anchor_lp, taps) = if seq.request.fast_greedy() {
            let next = guided.greedy_next(self.core.target.words());
            let (id, taps) = self.core.target.pick_last(rows, &next, true)?;
            (id, None, taps.expect("taps requested"))
        } else {
            let (mut logits, _, taps) =
                self.core
                    .target
                    .logits_local(rows, &[rows.len() as u32 - 1], true, false)?;
            let next = guided.next();
            let (id, lp) = sampler.draw_lp_held(
                &mut logits,
                Some(&next.0),
                &next.1,
                (&seq.request.stop, guided.min_left()),
                seq.request.logprobs,
            );
            (id, lp, taps.expect("taps requested"))
        };
        fnv_u32(&mut self.core.hash, anchor);
        let (mut emitted, mut cancelled, mut sent) = (seq.emitted, seq.cancelled, 0usize);
        let mut ctx = EmitCtx {
            request: &seq.request,
            emitted: &mut emitted,
            cancelled: &mut cancelled,
            sink: &mut seq.sink,
            sampler: &mut sampler,
        };
        let done = guided
            .take_one(anchor, anchor_lp, seq.request.logprobs, |id, lp| {
                ctx.emit_one(&mut sent, id, lp)
            })
            .or_else(|| (n + guided.queue().len() >= self.core.max_ctx).then_some(Reason::Context));
        ctx.finish(done);
        let mut history = seq.request.tokens.clone();
        history.push(anchor);
        let mut shifted = seq.request.tokens[pos0 + 1..].to_vec();
        shifted.push(anchor);
        let ended = done.is_some() || (self.core.target.rank().is_none() && cancelled);
        let mut act = ActiveSeq::fresh(
            seq.slot,
            seq.request,
            seq.sink,
            history,
            (n, anchor, seq.mtp_valid),
            sampler,
        );
        act.spec = self.spec_len.fresh();
        act.draft_vocab = DraftVocabState::new(&act.history, self.core.target.draft_vocab_cap());
        (act.emitted, act.cancelled, act.d_tail, act.guided) =
            (emitted, cancelled, seq.d_buf, Some(guided));
        if ended {
            self.write_final(&mut act, pos0, &shifted, &taps)?;
            self.retire_slot(act.slot, act.history, act.mtp_valid);
            return Ok(());
        }
        self.snaps
            .save(self.exact(), self.core.target, act.slot, (n, n))?;
        let can_spec = act
            .guided
            .as_ref()
            .is_none_or(|g| g.can_speculate(self.core.target));
        if can_spec {
            self.draft_prefill_final(&mut act, pos0, n, shifted, taps)?;
        } else {
            let tgt = &mut *self.core.target;
            self.drafter.run_taps(
                tgt,
                (act.slot, pos0 as u32),
                &shifted,
                taps.as_in(),
                Wants::NONE,
                true,
            )?;
            act.mtp_valid = n;
        }
        self.active.push(act);
        Ok(())
    }

    /// Writes committed MTP KV rows for active non-drafting guided slots.
    fn flush_mtp_active(
        &mut self,
        items: &[(usize, usize, u32, Vec<u32>)],
        taps: &TapsBuf,
    ) -> Result<(), Error> {
        let (width, cap) = (self.drafter.hidden(), self.drafter.context());
        for range in chunk_ranges(items.iter().map(|it| it.3.len()), cap) {
            let spans: Vec<MtpSpan<'_>> = items[range]
                .iter()
                .map(|(i, off, old, toks)| MtpSpan {
                    slot: self.active[*i].slot,
                    start_pos: *old,
                    tokens: toks,
                    hidden: taps_slice(taps, *off, toks.len(), width),
                })
                .collect();
            self.drafter
                .run_batch(self.core.target, &spans, Wants::NONE, true)?;
        }
        for (i, _, old, toks) in items {
            let seq = &mut self.active[*i];
            if seq.mtp_valid >= *old as usize {
                seq.mtp_valid = *old as usize + toks.len();
            }
        }
        Ok(())
    }

    /// Feeds one bounded chunk of an oversized forced queue.
    fn drain_long_queue(&mut self, q_cap: usize) -> Result<bool, Error> {
        while let Some(idx) = self
            .active
            .iter()
            .position(|s| s.guided.as_ref().is_some_and(|g| g.queue().len() > q_cap))
        {
            let slot = self.active[idx].slot;
            while let Some(i) = self.active.iter().position(|s| s.slot == slot) {
                let s = &self.active[i];
                let q = s.guided.as_ref().expect("long queue").queue();
                let take_n = q_cap.min(q.len().saturating_sub(1)).max(1);
                let mut rows = Vec::with_capacity(take_n);
                let feed = [s.anchor]
                    .into_iter()
                    .chain(q[..take_n - 1].iter().copied());
                span(&mut rows, slot, s.start, feed);
                match self.ensure_pages(&rows) {
                    Ok(()) => {
                        let taps = self.core.target.step_taps_only(&rows)?;
                        let seq = &mut self.active[i];
                        let start = seq.start;
                        let chunk = seq.guided.as_mut().expect("long queue").drain_front(take_n);
                        let tgt = &mut *self.core.target;
                        self.drafter.run_taps(
                            tgt,
                            (slot, start as u32),
                            &chunk,
                            taps.as_in(),
                            Wants::NONE,
                            true,
                        )?;
                        (seq.start, seq.anchor) = (start + take_n, chunk[take_n - 1]);
                        seq.history.extend_from_slice(&chunk);
                        seq.draft_vocab.observe(&chunk);
                        if seq.mtp_valid >= start {
                            seq.mtp_valid = seq.start;
                        }
                        let end = seq.start;
                        self.snaps
                            .save(self.exact(), self.core.target, slot, (end, end))?;
                        return Ok(true);
                    }
                    Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(false)
    }

    /// Runs verify and draft for batches with guided slots.
    pub(super) fn verify_and_draft_guided(&mut self) -> Result<(), Error> {
        let (mark, max_ctx) = (self.mark(), self.core.max_ctx);
        let cap = self
            .core
            .prefill_chunk
            .min(tessera_lower::RING_CHUNK)
            .min(max_ctx);
        let q_cap = (cap / self.active.len().max(1)).saturating_sub(1).max(1);
        if self.drain_long_queue(q_cap)? || self.active.is_empty() {
            return Ok(());
        }
        let GuidedBatch {
            plans,
            rows,
            spans,
            pick_rows,
            pick_rules,
            pick_counts,
        } = loop {
            let slots: Vec<GuidedSlot<'_>> = self
                .active
                .iter()
                .map(|s| GuidedSlot {
                    slot: s.slot,
                    start: s.start,
                    anchor: s.anchor,
                    drafts: &s.drafts,
                    room: s.room(max_ctx),
                    stop: &s.request.stop,
                    min_left: s.request.min_tokens.saturating_sub(s.emitted),
                    ban_stop: s.request.think.is_none(),
                    guided: s.guided.as_ref(),
                })
                .collect();
            let built = pack_guided_batch(self.core.target, &slots);
            match self.ensure_pages(&built.rows) {
                Ok(()) => break built,
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {
                    continue;
                }
                Err(e) => return Err(e),
            }
        };
        let (s_count, held) = (self.active.len(), self.load_on());
        let any_spec = plans.iter().any(|p| p.plan.has_spec());
        let peek = self.exact() || (self.core.target.stateful() && any_spec);
        let dev_greedy = self.active.iter().all(|s| s.request.fast_greedy())
            && pick_rules.iter().all(|r| self.core.target.on_device(r));
        let full_diag = dev_greedy && any_spec;
        let (picked_ids, mut picked_logits, vocab, raw_taps) = if dev_greedy {
            let all_picks: Vec<u32>;
            let all_rules;
            let (picks, rules) = if full_diag {
                all_picks = (0..rows.len() as u32).collect();
                all_rules = plans
                    .iter()
                    .flat_map(|p| p.plan.rules.clone())
                    .collect::<Vec<_>>();
                (&all_picks[..], &all_rules[..])
            } else {
                (&pick_rows[..], &pick_rules[..])
            };
            let head = self.core.target.head_of(rules)?;
            let (ids, taps) = self
                .core
                .target
                .launch_local(&rows, picks, head, true, peek)?;
            (ids, Vec::new(), 0, taps.expect("taps requested"))
        } else {
            let (logits, vocab, taps) = self
                .core
                .target
                .logits_local(&rows, &pick_rows, true, peek)?;
            (Vec::new(), logits, vocab, taps.expect("taps requested"))
        };
        let ranked = self.core.target.rank().is_some();
        let mut jobs: Vec<DraftJob> = Vec::with_capacity(s_count);
        let mut finished = vec![false; s_count];
        let mut keep = vec![false; rows.len()];
        let (mut ends, mut mtp_flush, mut p_off) = (Vec::new(), Vec::new(), 0usize);
        for (i, ((&(off, k), gv), &p_cnt)) in spans.iter().zip(&plans).zip(&pick_counts).enumerate()
        {
            let seq = &mut self.active[i];
            let (old_start, prev_emitted) = (seq.start as u32, seq.emitted);
            let (accepted, bonus, lps) = if full_diag {
                let mut post = picked_ids[off..off + k + 1].to_vec();
                gv.plan.apply_forced(&mut post);
                let (a, b) = accept(&gv.plan.tokens, Target::Ids(&post));
                (a, b, Vec::new())
            } else if dev_greedy {
                let post = gv.plan.expand_ids(&picked_ids[p_off..p_off + p_cnt]);
                let (a, b) = accept(&gv.plan.tokens, Target::Ids(&post));
                (a, b, Vec::new())
            } else {
                let slice = &mut picked_logits[p_off * vocab..(p_off + p_cnt) * vocab];
                if seq.guided.is_some() {
                    let min_left = seq.request.min_tokens.saturating_sub(seq.emitted);
                    let hold = (&seq.request.stop[..], min_left);
                    seq.sampler.verify_plan_lps(
                        &gv.plan,
                        gv.fixed,
                        hold,
                        slice,
                        vocab,
                        seq.request.logprobs,
                    )
                } else {
                    seq.sampler.verify_lps(
                        &gv.plan.tokens,
                        slice,
                        vocab,
                        &[],
                        0,
                        seq.request.logprobs,
                    )
                }
            };
            p_off += p_cnt;
            for &d in &gv.plan.tokens {
                fnv_u32(&mut self.core.hash, d);
            }
            fnv_u32(&mut self.core.hash, accepted as u32);
            fnv_u32(&mut self.core.hash, bonus);
            let commit = 1 + accepted;
            let mut committed = Vec::with_capacity(commit);
            committed.extend_from_slice(&gv.plan.tokens[..accepted]);
            committed.push(bonus);
            (seq.start, seq.anchor) = (seq.start + commit, bonus);
            seq.drafts.clear();
            let (done, sent) = if let Some(mut g) = seq.guided.take() {
                let mut ctx = EmitCtx {
                    request: &seq.request,
                    emitted: &mut seq.emitted,
                    cancelled: &mut seq.cancelled,
                    sink: &mut seq.sink,
                    sampler: &mut seq.sampler,
                };
                let res = finish_guided_step(
                    &mut g, gv, accepted, bonus, lps, seq.start, max_ctx, &mut ctx,
                );
                seq.guided = Some(g);
                res
            } else {
                seq.commit_lps(&committed, &lps, max_ctx)
            };
            let spec_n = gv.plan.spec_count();
            if spec_n > 0 {
                let lp = (!seq.draft_lps.is_empty()).then_some(seq.draft_lps.as_slice());
                seq.spec
                    .observe_held(spec_n, gv.plan.spec_accepted(accepted), lp, held);
            }
            seq.draft_lps.clear();
            seq.draft_vocab.observe(&committed);
            let fin = done.is_some() || (!ranked && seq.cancelled);
            let floor = usize::from(!peek).max(usize::from(ranked) * (seq.emitted - prev_emitted));
            let keep_n = if fin {
                (gv.fixed + sent).min(commit).max(floor)
            } else {
                commit
            };
            keep[off..off + keep_n].fill(true);
            seq.history.extend_from_slice(&committed);
            if fin {
                finished[i] = true;
                seq.history.truncate(old_start as usize + keep_n + 1);
                committed.truncate(keep_n);
                ends.push((i, off, old_start, committed));
                continue;
            }
            let can_spec = seq
                .guided
                .as_ref()
                .is_none_or(|g| g.can_speculate(self.core.target));
            let avail = self.depth.min(seq.room(max_ctx));
            if can_spec && avail > 0 {
                jobs.push(DraftJob {
                    active_idx: i,
                    slot: seq.slot,
                    old_start,
                    new_start: seq.start,
                    committed,
                    tap_row_off: off,
                    avail,
                });
            } else {
                mtp_flush.push((i, off, old_start, committed));
            }
        }
        if peek {
            self.core.target.commit_rows(&keep)?;
        }
        let verify_ms = mark.0.elapsed().as_secs_f64() * 1e3;
        self.write_ends(ends, &raw_taps)?;
        self.flush_mtp_active(&mtp_flush, &raw_taps)?;
        let survivors = finished.iter().filter(|&&f| !f).count();
        let (depths, hold) = self.depths_for(&jobs);
        let (mut draft_ms, mut drafted_depths, mut kept_any) = (None, depths.clone(), false);
        if !jobs.is_empty() {
            let (dms, exec_d, kept) =
                self.draft_surviving(&jobs, &raw_taps, rows.len(), survivors, &depths, hold)?;
            (draft_ms, drafted_depths, kept_any) = (Some(dms), exec_d, kept);
        }
        self.time_split_round(
            mark,
            (verify_ms, rows.len(), spans.len(), peek),
            &drafted_depths,
            kept_any,
            draft_ms,
        );
        for seq in retire_finished(&mut self.active, &finished) {
            self.retire_slot(seq.slot, seq.history, seq.mtp_valid);
        }
        Ok(())
    }
}
