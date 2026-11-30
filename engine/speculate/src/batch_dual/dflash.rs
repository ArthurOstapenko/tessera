//! Multi-slot continuous-batching DFlash decoder.

use super::interleave::{Cooldown, Interleave, Work};
use crate::batch_spec::{
    ActiveSeq, Admitted, BatchCore, RoundHost, batch_methods, drive_follow, drive_step,
    notify_kept, prefill_len, queue_request, retire_finished, retire_from, verify_rows,
};
use crate::spec_len::{CostModel, SpecLen};
use crate::spec_loop::span;
use crate::speculate::{Drafter, TapJob};
use std::collections::VecDeque;
use std::time::Instant;
use tessera_engine_hooks::Sink;
use tessera_engine_hooks::adaptive::{BatchAdaptive, ModeTokens, SlotAsk, SlotRates};
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Error, Head, Hooks, Request, Row, TapsBuf, TapsIn};

fn taps_slice(buf: &TapsBuf, row_off: usize, rows: usize, width: usize) -> TapsIn<'_> {
    match buf {
        TapsBuf::Device { addr, .. } => TapsIn::Device {
            addr: *addr + (row_off * width * 4) as u64,
            rows,
            stride: 0,
        },
        TapsBuf::Host(v) => {
            let lo = row_off * width;
            TapsIn::Host(&v[lo..lo + rows * width])
        }
    }
}

struct DFlashPrefill {
    slot: u32,
    request: Request,
    sink: Option<Sink>,
    pos: usize,
    d_base: usize,
}

impl DFlashPrefill {
    fn rem(&self) -> usize {
        self.request.tokens.len() - self.pos
    }

    fn is_sampled_final(&self) -> bool {
        !self.request.sampling.greedy() && self.rem() == 1
    }
}

struct PrefillSlice {
    seq: DFlashPrefill,
    pos0: usize,
    off: usize,
    len: usize,
}

struct DFlashSeq {
    seq: ActiveSeq,
    spec: SpecLen,
    rates: SlotRates,
    last_lp: Option<Vec<f32>>,
    d_base: usize,
}

struct DFlashJob {
    active_idx: usize,
    slot: u32,
    d_old: usize,
    d_new: usize,
    anchor: u32,
    tap_row_off: usize,
    commit: usize,
    avail: usize,
}

/// Multi-slot continuous-batching DFlash decoder.
pub struct BatchDFlash<'a> {
    core: BatchCore<'a>,
    drafter: &'a mut Drafter,
    spec_len: SpecLen,
    adaptive: BatchAdaptive,
    moe: Option<(usize, usize)>,
    pending_timing: Option<(u32, f64)>,
    draft_ctx: usize,
    block: usize,
    tap_width: usize,
    reuse: bool,
    admitted_skips: VecDeque<usize>,
    prefilling: VecDeque<DFlashPrefill>,
    interleave: Box<dyn Interleave>,
    active: Vec<DFlashSeq>,
}

impl<'a> BatchDFlash<'a> {
    /// Pairs a multi-slot tapped target engine with its DFlash drafter.
    pub fn new(target: &'a mut dyn Hooks, drafter: &'a mut Drafter) -> Result<Self, Error> {
        let width = target.tap_width().ok_or(Error::Taps)?;
        if width != drafter.tap_width() {
            return Err(Error::Rows);
        }
        let slots = target.slots().min(drafter.slots());
        let max_ctx = target.context();
        let draft_ctx = drafter.context();
        let block = drafter.block();
        let moe = target.moe_shape();
        let spec_len = SpecLen::fixed(block - 1).with_cost(CostModel::dflash());
        let seed = (
            spec_len.cost.base_ms,
            spec_len.cost.per_row_ms,
            spec_len.cost.draft_round_ms,
        );
        let adaptive = BatchAdaptive::new(spec_len.max_k(), seed, moe);
        Ok(Self {
            core: BatchCore::new(target, slots, max_ctx, true),
            drafter,
            spec_len,
            adaptive,
            moe,
            pending_timing: None,
            draft_ctx,
            block,
            tap_width: width,
            reuse: false,
            admitted_skips: VecDeque::new(),
            prefilling: VecDeque::new(),
            interleave: Box::new(Cooldown::default()),
            active: Vec::new(),
        })
    }

    /// Configures adaptive or truncated draft length selection.
    pub fn with_spec_len(mut self, spec_len: SpecLen) -> Self {
        let tokens = self.adaptive.tokens().clone();
        let seed = (
            spec_len.cost.base_ms,
            spec_len.cost.per_row_ms,
            spec_len.cost.draft_round_ms,
        );
        self.adaptive = BatchAdaptive::new(spec_len.max_k(), seed, self.moe);
        self.adaptive.set_tokens(tokens);
        self.spec_len = spec_len;
        self
    }

    /// Configures tokenizer markers for code and tool mode tracking.
    pub fn with_mode_tokens(mut self, tokens: ModeTokens) -> Self {
        self.adaptive.set_tokens(tokens);
        self
    }

    fn exact_reuse(&self) -> bool {
        self.reuse && self.core.target.exact_tail_reusable()
    }

    fn admit_kept(&mut self, tokens: &[u32], limit: usize) -> Option<(u32, usize)> {
        let exact = self.exact_reuse();
        let kept = self.core.kept.as_mut()?;
        match exact {
            true => kept.admit_exact(tokens, limit),
            false => kept.admit(tokens, limit),
        }
    }

    fn initial_d_base(&self, prompt_len: usize) -> usize {
        if prompt_len + self.block <= self.draft_ctx {
            return 0;
        }
        let chunk = self.core.prefill_chunk;
        let keep = self
            .draft_ctx
            .saturating_sub(self.block + chunk)
            .min(self.draft_ctx / 2);
        (prompt_len.saturating_sub(keep) / chunk) * chunk
    }

    fn free_slot(&mut self, slot: u32, history: Vec<u32>) {
        let exact = self.exact_reuse();
        self.core
            .retire(slot, if self.reuse { history } else { Vec::new() }, exact);
    }

    fn ensure_pages(&mut self, rows: &[Row]) -> Result<(), Error> {
        let Some(kept) = &mut self.core.kept else {
            return Ok(());
        };
        self.core.target.grow_kept(kept, rows)
    }

    fn exec_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        for mut item in admitted {
            let limit = if self.core.target.has_slot_visual(item.slot) {
                0
            } else {
                usize::from(self.reuse) * item.request.tokens.len().saturating_sub(1)
            };
            let skip = if follower && self.core.kept.is_some() {
                let (slot, skip) = self
                    .admit_kept(&item.request.tokens, limit)
                    .ok_or(Error::RowPlace)?;
                debug_assert_eq!(slot, item.slot);
                skip
            } else if follower {
                0
            } else {
                self.admitted_skips.pop_front().unwrap_or(0)
            };
            let skip = self
                .core
                .restore_store(item.slot, &item.request.tokens[..limit], skip)?;
            notify_kept(&mut item.sink, skip);
            let d_base = skip + self.initial_d_base(item.request.tokens.len() - skip);
            self.prefilling.push_back(DFlashPrefill {
                slot: item.slot,
                request: item.request,
                sink: item.sink,
                pos: skip,
                d_base,
            });
        }
        if self.interleave.prefill(self.work()) {
            let rows = self.prefill_step()?;
            self.interleave.fed(rows, self.work());
        }
        self.active.sort_by_key(|s| s.seq.slot);
        if !self.active.is_empty() {
            self.verify_and_draft()?;
        }
        if let Some(kept) = &self.core.kept {
            kept.publish();
        }
        Ok(())
    }

    fn work(&self) -> Work {
        let least = self.prefilling.iter().map(|s| s.rem()).min();
        Work {
            prefilling: self.prefilling.len(),
            active: self.active.len(),
            least: least.unwrap_or(usize::MAX),
        }
    }

    fn accept_dflash_prefill(
        &mut self,
        seq: DFlashPrefill,
        pos0: usize,
        sampler: Sampler,
        anchor: u32,
        tap_row_off: usize,
        commit: usize,
    ) -> Option<DFlashJob> {
        let (act, ended) =
            self.core
                .accept_prefill(seq.slot, seq.request, seq.sink, sampler, anchor);
        if ended {
            self.free_slot(act.slot, act.history);
            return None;
        }
        let n = act.start;
        let avail = act.room(self.core.max_ctx);
        let mut d_base = seq.d_base.min(pos0);
        if n - d_base + self.block > self.draft_ctx {
            d_base = pos0;
        }
        let active_idx = self.active.len();
        let (slot, anchor) = (act.slot, act.anchor);
        let mut rates = self.adaptive.new_slot();
        rates.scan(self.adaptive.tokens(), &[anchor]);
        self.active.push(DFlashSeq {
            seq: act,
            spec: self.spec_len.fresh(),
            rates,
            last_lp: None,
            d_base,
        });
        (n - d_base + self.block <= self.draft_ctx && avail > 0).then_some(DFlashJob {
            active_idx,
            slot,
            d_old: pos0 - d_base,
            d_new: n - d_base,
            anchor,
            tap_row_off,
            commit,
            avail,
        })
    }

    fn run_draft_jobs(
        &mut self,
        jobs: Vec<DFlashJob>,
        raw_taps: &TapsBuf,
        finished: Option<&[bool]>,
    ) -> Result<(), Error> {
        if jobs.is_empty() {
            return Ok(());
        }
        let wants = self.drafter.draft_wants();
        let max_rows = self.draft_ctx.max(self.drafter.slots() * self.block);
        let mut raw = Vec::with_capacity(jobs.len());
        let mut i = 0;
        while i < jobs.len() {
            let mut end = i;
            let mut rows = 0usize;
            while end < jobs.len() {
                let n = jobs[end].d_new - jobs[end].d_old;
                if end > i && rows + n > max_rows {
                    break;
                }
                rows += n;
                end += 1;
            }
            let chunk = &jobs[i..end];
            let tap_jobs: Vec<TapJob<'_>> = chunk
                .iter()
                .map(|job| TapJob {
                    slot: job.slot,
                    anchor: job.anchor,
                    start: job.d_new,
                    ctx_pos: job.d_old,
                    taps: taps_slice(raw_taps, job.tap_row_off, job.commit, self.tap_width),
                })
                .collect();
            let outs = self.drafter.run_taps_batch(&tap_jobs, wants)?;
            raw.extend(self.drafter.read_draft_batch(&outs, chunk.len())?);
            i = end;
        }
        self.assign_drafts(&jobs, raw, finished);
        Ok(())
    }

    fn assign_drafts(
        &mut self,
        jobs: &[DFlashJob],
        raw: Vec<(Vec<u32>, Option<Vec<f32>>)>,
        finished: Option<&[bool]>,
    ) {
        if !self.spec_len.is_adaptive() {
            for (job, (mut drafts, lp)) in jobs.iter().zip(raw) {
                let avail = drafts.len().min(job.avail);
                let item = &mut self.active[job.active_idx];
                let k = item.spec.choose(lp.as_deref(), avail, drafts.len());
                drafts.truncate(k);
                item.seq.drafts = drafts;
                item.last_lp = lp;
            }
            return;
        }
        let mut in_jobs = vec![false; self.active.len()];
        for job in jobs {
            in_jobs[job.active_idx] = true;
        }
        let (mut fixed_rows, mut fixed_exp) = (0usize, 0.0f64);
        for (idx, item) in self.active.iter().enumerate() {
            if in_jobs[idx] || finished.is_some_and(|f| f[idx]) {
                continue;
            }
            let k = item.seq.drafts.len().min(item.seq.room(self.core.max_ctx));
            fixed_rows += 1 + k;
            fixed_exp += self.adaptive.expected_slot(&item.rates, k);
        }
        let conds: Vec<Option<Vec<f64>>> = jobs
            .iter()
            .zip(&raw)
            .map(|(job, (drafts, lp))| {
                let lps = lp.as_deref()?;
                let avail = drafts.len().min(job.avail);
                let spec = &self.active[job.active_idx].spec;
                Some(
                    (1..=avail)
                        .map(|j| spec.cond(j, lps.get(j - 1).copied()))
                        .collect(),
                )
            })
            .collect();
        let asks: Vec<SlotAsk<'_>> = jobs
            .iter()
            .zip(&raw)
            .zip(&conds)
            .map(|((job, (drafts, _)), cond)| SlotAsk {
                rates: &self.active[job.active_idx].rates,
                avail: drafts.len().min(job.avail),
                cond: cond.as_deref(),
            })
            .collect();
        let ks = self.adaptive.alloc_drafts((fixed_rows, fixed_exp), &asks);
        for ((job, (mut drafts, lp)), k) in jobs.iter().zip(raw).zip(ks) {
            drafts.truncate(k);
            let item = &mut self.active[job.active_idx];
            item.seq.drafts = drafts;
            item.last_lp = lp;
        }
    }

    fn prefill_sampled_finals(&mut self) -> Result<usize, Error> {
        let mut ready = Vec::new();
        let mut rest = VecDeque::with_capacity(self.prefilling.len());
        while let Some(seq) = self.prefilling.pop_front() {
            if seq.is_sampled_final() {
                ready.push(seq);
            } else {
                rest.push_back(seq);
            }
        }
        self.prefilling = rest;
        ready.sort_by_key(|s| s.slot);
        let mut rows = Vec::with_capacity(ready.len());
        for seq in &ready {
            span(&mut rows, seq.slot, seq.pos, [seq.request.tokens[seq.pos]]);
        }
        let picks: Vec<u32> = (0..rows.len() as u32).collect();
        self.ensure_pages(&rows)?;
        let (mut logits, vocab, raw_taps) =
            self.core.target.logits_local(&rows, &picks, true, false)?;
        let raw_taps = raw_taps.expect("taps were asked for");
        let mut jobs = Vec::with_capacity(ready.len());
        for (i, seq) in ready.into_iter().enumerate() {
            let pos0 = seq.pos;
            let mut sampler = Sampler::new(seq.request.sampling);
            let anchor = sampler.draw_row(&mut logits[i * vocab..(i + 1) * vocab], None, &[]);
            if let Some(job) = self.accept_dflash_prefill(seq, pos0, sampler, anchor, i, 1) {
                jobs.push(job);
            }
        }
        self.run_draft_jobs(jobs, &raw_taps, None)?;
        Ok(rows.len())
    }

    fn prefill_step(&mut self) -> Result<usize, Error> {
        if self.prefilling.iter().any(DFlashPrefill::is_sampled_final) {
            return self.prefill_sampled_finals();
        }
        let mut ordered: Vec<DFlashPrefill> = self.prefilling.drain(..).collect();
        ordered.sort_by_key(|s| (s.rem(), s.slot));
        let mut queue: VecDeque<DFlashPrefill> = ordered.into();
        let mut budget = self.core.prefill_chunk;
        let mut rows = Vec::new();
        let mut packed = Vec::new();
        while budget > 0 {
            let Some(seq) = queue.pop_front() else {
                break;
            };
            let n = seq.request.tokens.len();
            let pos0 = seq.pos;
            let len = prefill_len(n, pos0, budget, seq.request.sampling.greedy());
            let off = rows.len();
            span(
                &mut rows,
                seq.slot,
                pos0,
                seq.request.tokens[pos0..pos0 + len].iter().copied(),
            );
            budget -= len;
            packed.push(PrefillSlice {
                seq,
                pos0,
                off,
                len,
            });
        }
        self.prefilling = queue;
        self.ensure_pages(&rows)?;
        let need_taps = packed.iter().any(|s| {
            let end = s.pos0 + s.len;
            end == s.seq.request.tokens.len()
                || (end > s.seq.d_base && end - s.seq.d_base + self.block <= self.draft_ctx)
        });
        if !need_taps {
            self.core.target.fill_local(&rows)?;
            for mut s in packed {
                s.seq.pos = s.pos0 + s.len;
                self.prefilling.push_back(s.seq);
            }
            return Ok(rows.len());
        }
        let picks: Vec<u32> = packed
            .iter()
            .filter(|s| s.pos0 + s.len == s.seq.request.tokens.len())
            .map(|s| (s.off + s.len - 1) as u32)
            .collect();
        let (ids, raw_taps) = if picks.is_empty() {
            (Vec::new(), self.core.target.step_taps_only(&rows)?)
        } else {
            let (ids, taps) =
                self.core
                    .target
                    .launch_local(&rows, &picks, Head::Full(None), true, false)?;
            (ids, taps.expect("taps were asked for"))
        };
        let wants = self.drafter.draft_wants();
        let mut pick_i = 0usize;
        let mut jobs = Vec::new();
        for mut s in packed {
            let n = s.seq.request.tokens.len();
            let end = s.pos0 + s.len;
            if end < n {
                if end > s.seq.d_base && end - s.seq.d_base + self.block <= self.draft_ctx {
                    let start = s.pos0.max(s.seq.d_base);
                    let skip = start - s.pos0;
                    let taps_in = taps_slice(&raw_taps, s.off + skip, end - start, self.tap_width);
                    self.drafter.run_taps(
                        s.seq.slot,
                        s.seq.request.tokens[end],
                        end - s.seq.d_base,
                        start - s.seq.d_base,
                        taps_in,
                        wants,
                    )?;
                }
                s.seq.pos = end;
                self.prefilling.push_back(s.seq);
            } else {
                let anchor = ids[pick_i];
                pick_i += 1;
                let sampler = Sampler::new(s.seq.request.sampling);
                if let Some(job) =
                    self.accept_dflash_prefill(s.seq, s.pos0, sampler, anchor, s.off, s.len)
                {
                    jobs.push(job);
                }
            }
        }
        self.run_draft_jobs(jobs, &raw_taps, None)?;
        Ok(rows.len())
    }

    fn verify_and_draft(&mut self) -> Result<(), Error> {
        let s_count = self.active.len();
        let (rows, spans, sampling) = verify_rows(&self.active, self.core.max_ctx, |s| &s.seq);
        self.ensure_pages(&rows)?;
        let t0 = Instant::now();
        let (mut out, raw_taps) = self.core.target.step_verify_local(&rows, sampling)?;
        let ranked = self.core.target.rank().is_some();
        let mut jobs: Vec<DFlashJob> = Vec::with_capacity(s_count);
        let mut finished: Vec<bool> = vec![false; s_count];
        let mut keep = vec![false; rows.len()];
        for (i, &(off, k)) in spans.iter().enumerate() {
            let old_start = self.active[i].seq.start;
            let old_anchor = self.active[i].seq.anchor;
            let prev_emitted = self.active[i].seq.emitted;
            let (accepted, committed, done) = self.active[i].seq.apply_verify(
                k,
                off,
                &mut out,
                self.core.max_ctx,
                &mut self.core.hash,
            );
            let item = &mut self.active[i];
            let fin = done.is_some() || (!ranked && item.seq.cancelled);
            let keep_n = if fin {
                1 + (item.seq.emitted - prev_emitted).min(accepted)
            } else {
                1 + accepted
            };
            keep[off..off + keep_n].fill(true);
            item.seq.history.push(old_anchor);
            item.seq.history.extend_from_slice(&committed[..keep_n - 1]);
            if k > 0 {
                self.adaptive.observe(&mut item.rates, k, accepted);
                if item.last_lp.is_some() {
                    item.spec.observe(k, accepted, item.last_lp.as_deref());
                }
            }
            item.rates.scan(self.adaptive.tokens(), &committed);
            if fin {
                finished[i] = true;
                continue;
            }
            let avail = item.seq.room(self.core.max_ctx);
            if item.seq.start - item.d_base + self.block > self.draft_ctx {
                item.d_base = old_start;
            }
            let d_old = old_start - item.d_base;
            let d_new = item.seq.start - item.d_base;
            if d_new + self.block <= self.draft_ctx && avail > 0 {
                jobs.push(DFlashJob {
                    active_idx: i,
                    slot: item.seq.slot,
                    d_old,
                    d_new,
                    anchor: item.seq.anchor,
                    tap_row_off: off,
                    commit: 1 + accepted,
                    avail,
                });
            }
        }
        self.core.target.commit_rows(&keep)?;
        let steady =
            self.spec_len.is_adaptive() && jobs.len() == s_count && !finished.iter().any(|&f| f);
        self.run_draft_jobs(jobs, &raw_taps, Some(&finished))?;
        if steady && self.core.target.rank().is_none_or(|r| r == 0) {
            self.pending_timing = Some((rows.len() as u32, t0.elapsed().as_secs_f64() * 1e3));
        }
        for item in retire_finished(&mut self.active, &finished) {
            self.free_slot(item.seq.slot, item.seq.history);
        }
        Ok(())
    }
}

batch_methods!(BatchDFlash, reuse);

impl<'a> RoundHost<'a> for BatchDFlash<'a> {
    fn core(&mut self) -> &mut BatchCore<'a> {
        &mut self.core
    }
    fn is_busy(&self) -> bool {
        self.busy()
    }
    fn collect_cancelled(&self) -> Vec<u32> {
        self.active
            .iter()
            .filter(|s| s.seq.cancelled)
            .map(|s| s.seq.slot)
            .collect()
    }
    fn admit_local(&mut self) -> Vec<Admitted> {
        // Retire cancelled slots before admitting so ranks match.
        if self.active.iter().any(|s| s.seq.cancelled) {
            return Vec::new();
        }
        let mut out = Vec::new();
        let (reuse, exact) = (self.reuse, self.exact_reuse());
        while let Some(front_len) = self.core.waiting.front().map(|(r, _)| r.tokens.len()) {
            self.core.grow_target_kv(front_len);
            let busy = !self.active.is_empty() || !self.prefilling.is_empty() || !out.is_empty();
            let gated = self.core.target.lanes().is_some();
            let Some((slot, skip)) = self.core.admit_front((gated, busy, true), |kept, req| {
                let limit = if reuse && req.visual.is_none() {
                    req.tokens.len().saturating_sub(1)
                } else {
                    0
                };
                match exact {
                    true => kept.admit_exact(&req.tokens, limit),
                    false => kept.admit(&req.tokens, limit),
                }
            }) else {
                break;
            };
            self.admitted_skips.push_back(skip);
            out.push(self.core.pop_admitted(slot, 0));
        }
        out
    }
    fn retire_slots(&mut self, slots: &[u32]) {
        for s in retire_from(&mut self.active, slots, |s| s.seq.slot) {
            self.free_slot(s.seq.slot, s.seq.history);
        }
    }
    fn take_timing(&mut self) -> Option<(u32, f64)> {
        self.pending_timing.take()
    }
    fn apply_timing(&mut self, timing: Option<(u32, f64)>) {
        if let Some((rows, ms)) = timing {
            self.adaptive.observe_step(rows as usize, ms);
        }
    }
    fn run_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        self.exec_round(admitted, follower)
    }
}
