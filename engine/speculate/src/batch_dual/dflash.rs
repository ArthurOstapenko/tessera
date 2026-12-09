//! Multi-slot continuous-batching DFlash decoder.

use super::interleave::{Cooldown, Interleave, Work};
use super::{
    admit_dual_queue, alloc_batch_drafts, dual_round_basics, initial_dflash_base, open_dual_core,
    pack_prefill, run_prefill_taps, set_spec_len, step_verified_seq, taps_slice,
};
use crate::batch_spec::{
    ActiveSeq, Admitted, BatchCore, RoundHost, batch_methods, notify_kept, retire_finished,
    retire_from, verify_rows,
};
use crate::spec_len::{BatchSkip, CostModel, DraftAction, SpecLen, StepTiming};
use crate::spec_loop::span;
use crate::speculate::{Drafter, TapJob};
use crate::suffix::SuffixState;
use std::collections::VecDeque;
use std::time::Instant;
use tessera_engine_hooks::Sink;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{
    EXACT_TAIL_SPLIT, Error, ExactAdopt, GumbelKey, Hooks, Request, Row, SlotSnaps, TapsBuf,
    TapsIn, TokenLogprob, VerifyRows,
};
use tessera_speculate_core::adaptive::{BatchAdaptive, ModeTokens, SlotRates};
use tessera_speculate_core::guided::GuidedSeq;

mod guided;
#[cfg(test)]
mod guided_test;

struct DFlashPrefill {
    slot: u32,
    request: Request,
    sink: Option<Sink>,
    pos: usize,
    d_base: usize,
    sampler: Option<Sampler>,
    guided: Option<GuidedSeq>,
    emitted: usize,
    cancelled: bool,
}

impl DFlashPrefill {
    fn rem(&self) -> usize {
        self.request.tokens.len() - self.pos
    }

    fn is_sampled_final(&self) -> bool {
        (!self.request.fast_greedy() || self.guided.is_some()) && self.rem() == 1
    }
}

struct DFlashSeq {
    seq: ActiveSeq,
    spec: SpecLen,
    rates: SlotRates,
    last_lp: Option<Vec<f32>>,
    d_base: usize,
    skip: BatchSkip,
    peak_rows: usize,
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
    use_pending: bool,
    gumbel: Option<GumbelKey>,
}

/// Multi-slot continuous-batching DFlash decoder.
pub struct BatchDFlash<'a> {
    core: BatchCore<'a>,
    drafter: &'a mut Drafter,
    spec_len: SpecLen,
    adaptive: BatchAdaptive,
    moe: Option<(usize, usize)>,
    pending_timing: Option<(u32, f64)>,
    timing: StepTiming,
    draft_ctx: usize,
    block: usize,
    tap_width: usize,
    reuse: bool,
    snaps: SlotSnaps,
    admitted_skips: VecDeque<ExactAdopt>,
    prefilling: VecDeque<DFlashPrefill>,
    interleave: Box<dyn Interleave>,
    active: Vec<DFlashSeq>,
}

impl<'a> BatchDFlash<'a> {
    /// Pairs a multi-slot tapped target engine with its DFlash drafter.
    pub fn new(target: &'a mut dyn Hooks, drafter: &'a mut Drafter) -> Result<Self, Error> {
        drafter.ttt.reset_all();
        let (draft_ctx, block, slots) = (drafter.context(), drafter.block(), drafter.slots());
        let (core, spec_len, adaptive, moe, tap_width) = open_dual_core(
            target,
            drafter.tap_width(),
            slots,
            None,
            drafter.draft_k(),
            CostModel::dflash(),
        )?;
        crate::spec_loop::drop_all_stages(drafter);
        Ok(Self {
            core,
            drafter,
            spec_len: spec_len.with_block_draft(),
            adaptive,
            moe,
            pending_timing: None,
            timing: StepTiming::default(),
            draft_ctx,
            block,
            tap_width,
            reuse: false,
            snaps: SlotSnaps::new(slots),
            admitted_skips: VecDeque::new(),
            prefilling: VecDeque::new(),
            interleave: Box::new(Cooldown::default()),
            active: Vec::new(),
        })
    }

    /// Takes runtime knobs. `--max-batch-rows` goes after.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        self.core.tune(&knob);
        self
    }

    /// Configures adaptive or truncated draft length selection.
    pub fn with_spec_len(mut self, spec_len: SpecLen) -> Self {
        let spec_len = spec_len.with_block_draft();
        self.timing = *spec_len.timing();
        set_spec_len(&mut self.adaptive, &mut self.spec_len, spec_len, self.moe);
        self
    }

    fn sync_spec_timing(&mut self) {
        self.spec_len.sync_timing(&self.timing);
        for item in &mut self.active {
            item.spec.sync_timing(&self.timing);
        }
    }

    /// Configures tokenizer markers for code and tool mode tracking.
    pub fn with_mode_tokens(mut self, tokens: ModeTokens) -> Self {
        self.adaptive.set_tokens(tokens);
        self
    }

    fn exact_reuse(&self) -> bool {
        self.reuse && self.core.target.exact_tail_reusable()
    }

    fn admit_kept(&mut self, tokens: &[u32], limit: usize) -> Option<ExactAdopt> {
        let exact = self.exact_reuse();
        self.core
            .kept
            .as_mut()?
            .admit_any(tokens, limit, (exact, 0))
    }

    fn save_prefill_snap(&mut self, slot: u32, end: usize, n: usize) -> Result<(), Error> {
        self.snaps
            .save(self.exact_reuse(), self.core.target, slot, (end, n))
    }

    fn initial_d_base(&self, prompt_len: usize) -> usize {
        initial_dflash_base(
            prompt_len,
            self.block,
            self.draft_ctx,
            self.core.prefill_chunk,
            self.drafter.sliding_window(),
        )
    }

    fn free_slot(&mut self, slot: u32, history: Vec<u32>, peak: usize) {
        self.drafter.drop_stage(slot);
        self.drafter.ttt.reset_slot(slot);
        let snaps = self.snaps.take(slot);
        let exact = self.exact_reuse().then_some((snaps, 0, peak));
        self.core
            .retire(slot, if self.reuse { history } else { Vec::new() }, exact);
    }

    fn spill_stages(&mut self) -> Result<bool, Error> {
        let mut spilled = false;
        let tap_w = self.tap_width;
        for item in &mut self.active {
            if item.skip.staged.is_device() {
                item.skip
                    .staged
                    .drain_host(self.drafter.runner_mut(), tap_w)?;
                self.drafter.note_stage(item.skip.take_stats());
                spilled = true;
            }
            item.skip.staged.drop_device(self.drafter.runner_mut())?;
        }
        Ok(spilled)
    }

    fn trim_suffix_drafts(&mut self) -> bool {
        self.active
            .iter_mut()
            .fold(false, |t, s| t | s.seq.suffix.trim(&mut s.seq.drafts))
    }

    fn try_bypass(
        &mut self,
        idx: usize,
        (slim, fits): (usize, bool),
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        (off, commit): (usize, usize),
    ) -> Result<bool, Error> {
        let it = &mut self.active[idx];
        let args = (&it.seq.history[..], it.seq.anchor, slim, fits);
        let span = (off, commit, self.tap_width);
        let byp = it.seq.suffix.try_batch_bypass(
            &mut it.skip,
            &it.spec,
            args,
            raw_taps,
            cached_host,
            self.drafter.runner_mut(),
            self.core.target.runner(),
            span,
        )?;
        self.drafter.note_stage(it.skip.take_stats());
        let hit = byp.is_some();
        if let Some(d) = byp {
            (it.seq.drafts, it.last_lp) = (d, None);
            self.drafter.ttt.clear_cached([it.seq.slot]);
        }
        Ok(hit)
    }

    fn ensure_pages(&mut self, rows: &[Row]) -> Result<(), Error> {
        let Some(kept) = &mut self.core.kept else {
            return Ok(());
        };
        self.core.target.grow_kept(kept, rows)
    }

    fn drop_stages(&mut self) {
        for item in &self.active {
            self.drafter.drop_stage(item.seq.slot);
        }
    }

    fn exec_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        let res = self.exec_round_inner(admitted, follower);
        if res.is_err() {
            self.drop_stages();
        }
        res
    }

    fn exec_round_inner(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        for Admitted {
            slot,
            mut request,
            mut sink,
            ..
        } in admitted
        {
            let limit = if self.core.target.has_slot_visual(slot) {
                0
            } else {
                usize::from(self.reuse) * request.tokens.len().saturating_sub(1)
            };
            let adopt = if follower && self.core.kept.is_some() {
                let adopt = self
                    .admit_kept(&request.tokens, limit)
                    .ok_or(Error::RowPlace)?;
                debug_assert_eq!(adopt.slot, slot);
                adopt
            } else if follower {
                ExactAdopt::plain(slot, 0)
            } else {
                self.admitted_skips
                    .pop_front()
                    .unwrap_or_else(|| ExactAdopt::plain(slot, 0))
            };
            let tokens = &request.tokens;
            let skip = self
                .core
                .restore_store(slot, &tokens[..limit], adopt.skip)?;
            let target = &mut *self.core.target;
            self.snaps.adopt(target, slot, adopt, &tokens[..skip])?;
            notify_kept(&mut sink, skip);
            let (guided, sampler, emitted, cancelled, early) =
                guided::settle_admitted(&mut request, &mut sink, self.core.max_ctx);
            if early.is_some() || (self.core.target.rank().is_none() && cancelled) {
                self.free_slot(slot, Vec::new(), 0);
                continue;
            }
            let sampler = sampler.with_gumbel(self.core.gumbel_coupled);
            let d_base = skip + self.initial_d_base(request.tokens.len() - skip);
            self.prefilling.push_back(DFlashPrefill {
                d_base,
                pos: skip,
                slot,
                sink,
                request,
                sampler: guided.is_some().then_some(sampler),
                guided,
                emitted,
                cancelled,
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

    fn activate_prefill(
        &mut self,
        mut act: ActiveSeq,
        seq_d_base: usize,
        (tap_start, tap_row_off, commit): (usize, usize, usize),
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
    ) -> Result<Option<DFlashJob>, Error> {
        let n = act.start;
        self.save_prefill_snap(act.slot, n, n)?;
        let avail = act.room(self.core.max_ctx);
        let mut d_base = seq_d_base.min(tap_start);
        if n - d_base + self.block > self.draft_ctx {
            d_base = tap_start;
        }
        let can_spec = act
            .guided
            .as_ref()
            .is_none_or(|g| g.can_speculate(self.core.target, !act.request.fast_greedy()));
        let active_idx = self.active.len();
        let (slot, anchor, gumbel) = (act.slot, act.anchor, act.sampler.gumbel_key(0));
        self.drafter.ttt.reset_slot(slot);
        let suf_cfg = self
            .core
            .suffix
            .when(act.guided.is_none() && act.request.min_tokens == 0);
        act.suffix = SuffixState::new(suf_cfg, &act.history);
        let mut rates = self.adaptive.new_slot();
        rates.scan(self.adaptive.tokens(), &[anchor]);
        let mut skip = BatchSkip::new(slot, tap_start - d_base, self.drafter.stage_cap());
        let fits = tap_start < n && n - d_base + self.block <= self.draft_ctx;
        if !can_spec {
            skip.last_action = DraftAction::Skip;
            if fits && commit > 0 {
                skip.buffer_taps(
                    self.drafter.runner_mut(),
                    self.core.target.runner(),
                    raw_taps,
                    cached_host,
                    (tap_row_off, commit, self.tap_width),
                )?;
                self.drafter.note_stage(skip.take_stats());
            }
        }
        self.active.push(DFlashSeq {
            seq: act,
            spec: self.spec_len.fresh(),
            rates,
            last_lp: None,
            d_base,
            skip,
            peak_rows: n,
        });
        if !can_spec {
            return Ok(None);
        }
        let fits_all = fits && avail > 0;
        let slim = self
            .core
            .suffix_room(&self.active[active_idx].seq, self.active.len());
        if self.try_bypass(
            active_idx,
            (slim, fits_all),
            raw_taps,
            cached_host,
            (tap_row_off, commit),
        )? {
            return Ok(None);
        }
        Ok(fits_all.then_some(DFlashJob {
            active_idx,
            slot,
            d_old: tap_start - d_base,
            d_new: n - d_base,
            anchor,
            tap_row_off,
            commit,
            avail,
            use_pending: false,
            gumbel,
        }))
    }

    fn accept_dflash_prefill(
        &mut self,
        seq: DFlashPrefill,
        (tap_start, tap_row_off, commit): (usize, usize, usize),
        sampler: Sampler,
        anchor: (u32, Option<TokenLogprob>),
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
    ) -> Result<Option<DFlashJob>, Error> {
        let (act, ended) =
            self.core
                .accept_prefill(seq.slot, seq.request, seq.sink, sampler, anchor);
        if ended {
            let len = act.history.len();
            self.free_slot(act.slot, act.history, len);
            return Ok(None);
        }
        self.activate_prefill(
            act,
            seq.d_base,
            (tap_start, tap_row_off, commit),
            raw_taps,
            cached_host,
        )
    }

    fn make_tap_job<'b>(
        active: &'b [DFlashSeq],
        tap_w: usize,
        j: &DFlashJob,
        hr: Option<&'b [f32]>,
        raw_taps: &'b TapsBuf,
    ) -> TapJob<'b> {
        let taps = if j.use_pending {
            active[j.active_idx]
                .skip
                .staged
                .as_in()
                .expect("staged taps")
        } else if let Some(buf) = hr {
            let lo = j.tap_row_off * tap_w;
            TapsIn::Host(&buf[lo..lo + j.commit * tap_w])
        } else {
            taps_slice(raw_taps, j.tap_row_off, j.commit, tap_w)
        };
        TapJob {
            slot: j.slot,
            anchor: j.anchor,
            start: j.d_new,
            ctx_pos: j.d_old,
            taps,
            gumbel: j.gumbel,
        }
    }

    fn run_draft_jobs(
        &mut self,
        jobs: Vec<DFlashJob>,
        raw_taps: &TapsBuf,
        cached_host: Option<Vec<f32>>,
        finished: Option<&[bool]>,
    ) -> Result<f64, Error> {
        if jobs.is_empty() {
            return Ok(0.0);
        }
        let t0 = Instant::now();
        let tap_w = self.tap_width;
        let raw_dev = matches!(raw_taps, TapsBuf::Device { .. });
        let all_dev = jobs.iter().all(|j| {
            if j.use_pending {
                self.active[j.active_idx].skip.staged.is_device()
            } else {
                raw_dev
            }
        });
        if !all_dev {
            for job in &jobs {
                let it = &mut self.active[job.active_idx];
                if job.use_pending && it.skip.staged.is_device() {
                    it.skip
                        .staged
                        .drain_host(self.drafter.runner_mut(), tap_w)?;
                    self.drafter.note_stage(it.skip.take_stats());
                }
            }
        }
        let need_host = !all_dev && jobs.iter().any(|j| !j.use_pending);
        let mut host_raw =
            BatchSkip::host_taps(need_host, raw_taps, cached_host, self.core.target.runner())?;
        let max_rows = self.draft_ctx.max(self.drafter.slots() * self.block);
        let (mut raw, mut i) = (Vec::with_capacity(jobs.len()), 0usize);
        while i < jobs.len() {
            let (mut end, mut rows) = (i, 0usize);
            while end < jobs.len() {
                let n = jobs[end].d_new - jobs[end].d_old;
                if end > i && rows + n > max_rows {
                    break;
                }
                rows += n;
                end += 1;
            }
            let keys: Vec<_> = jobs[i..end].iter().map(|j| j.gumbel).collect();
            let wants = self.drafter.draft_wants_for(
                keys.iter().any(Option::is_some),
                keys.iter().any(Option::is_none),
            );
            let outs = loop {
                let tap_jobs: Vec<_> = jobs[i..end]
                    .iter()
                    .map(|j| {
                        Self::make_tap_job(&self.active, tap_w, j, host_raw.as_deref(), raw_taps)
                    })
                    .collect();
                match self.drafter.run_taps_batch(&tap_jobs, wants) {
                    Ok(outs) => break outs,
                    Err(e @ Error::Run(tessera_run::Error::OverBudget { .. })) => {
                        drop(tap_jobs);
                        if !self.spill_stages()? {
                            return Err(e);
                        }
                        if host_raw.is_none() && jobs[i..].iter().any(|j| !j.use_pending) {
                            let r = self.core.target.runner();
                            host_raw = BatchSkip::host_taps(true, raw_taps, None, r)?;
                        }
                    }
                    Err(e) => return Err(e),
                }
            };
            raw.extend(self.drafter.read_draft_coupled(&outs, &keys)?);
            i = end;
        }
        for job in &jobs {
            self.active[job.active_idx]
                .skip
                .finish_flush(self.drafter.runner_mut(), job.d_new);
        }
        self.assign_drafts(&jobs, raw, finished);
        let draft_ms = t0.elapsed().as_secs_f64() * 1e3;
        let dead = finished.map_or(0, |f| f.iter().filter(|&&b| b).count());
        let live = self.active.len().saturating_sub(dead);
        for job in &jobs {
            let slim = self
                .core
                .suffix_room(&self.active[job.active_idx].seq, live);
            let it = &mut self.active[job.active_idx];
            let s = &mut it.seq;
            s.suffix.stitch(
                (&s.history, &[s.anchor]),
                &mut s.drafts,
                (&it.spec, it.last_lp.as_deref(), slim),
            );
        }
        Ok(draft_ms)
    }

    fn assign_drafts(
        &mut self,
        jobs: &[DFlashJob],
        raw: Vec<(Vec<u32>, Option<Vec<f32>>)>,
        finished: Option<&[bool]>,
    ) {
        if !self.spec_len.is_adaptive() {
            for (job, (mut drafts, lp)) in jobs.iter().zip(raw) {
                let item = &mut self.active[job.active_idx];
                let k = item
                    .spec
                    .choose(lp.as_deref(), drafts.len().min(job.avail), drafts.len());
                drafts.truncate(k);
                (item.seq.drafts, item.last_lp) = (drafts, lp);
            }
            return;
        }
        let mut in_jobs = vec![false; self.active.len()];
        jobs.iter().for_each(|j| in_jobs[j.active_idx] = true);
        let (mut fixed_rows, mut fixed_slots, mut fixed_inv) = (0usize, 0usize, 0.0f64);
        for (idx, item) in self.active.iter().enumerate() {
            if in_jobs[idx] || finished.is_some_and(|f| f[idx]) {
                continue;
            }
            let k = item.seq.drafts.len().min(item.seq.room(self.core.max_ctx));
            (fixed_rows, fixed_slots) = (fixed_rows + 1 + k, fixed_slots + 1);
            fixed_inv += 1.0 / self.adaptive.expected_slot(&item.rates, k).max(1.0);
        }
        if jobs.len() == 1 && fixed_slots == 0 {
            let (job, (mut drafts, lp)) = jobs.iter().zip(raw).next().unwrap();
            let item = &mut self.active[job.active_idx];
            item.skip.batch_throttled = false;
            let k = item.spec.choose_for(
                item.skip.last_action,
                lp.as_deref(),
                drafts.len().min(job.avail),
                drafts.len(),
            );
            drafts.truncate(k);
            (item.seq.drafts, item.last_lp) = (drafts, lp);
            return;
        }
        let items: Vec<_> = jobs
            .iter()
            .zip(&raw)
            .map(|(job, (d, lp))| {
                let it = &self.active[job.active_idx];
                (&it.rates, &it.spec, d.len().min(job.avail), lp.as_deref())
            })
            .collect();
        let ks = alloc_batch_drafts(
            &mut self.adaptive,
            (fixed_rows, fixed_slots, fixed_inv),
            &items,
        );
        for ((job, (mut drafts, lp)), mut k) in jobs.iter().zip(raw).zip(ks) {
            let item = &mut self.active[job.active_idx];
            if item.skip.last_action == DraftAction::Probe && k == 0 {
                k = item.spec.probe_floor(drafts.len().min(job.avail));
            }
            item.skip.batch_throttled = k == 0;
            drafts.truncate(k);
            (item.seq.drafts, item.last_lp) = (drafts, lp);
        }
    }

    fn prefill_step(&mut self) -> Result<usize, Error> {
        if self.prefilling.iter().any(DFlashPrefill::is_sampled_final) {
            return self.prefill_sampled_finals();
        }
        let tail_split = usize::from(self.exact_reuse()) * EXACT_TAIL_SPLIT;
        let (rows, packed) = pack_prefill(
            &mut self.prefilling,
            self.core.prefill_chunk,
            tail_split,
            |s| {
                (
                    s.slot,
                    s.pos,
                    s.request.tokens.len(),
                    s.request.fast_greedy() && s.guided.is_none(),
                )
            },
            |s| &s.request.tokens,
        );
        self.ensure_pages(&rows)?;
        if self.core.target.has_ple() && packed.len() == 1 && self.prefilling.is_empty() {
            let s = &packed[0];
            let end = s.pos0 + s.len;
            let rem = s.seq.request.tokens.len().saturating_sub(end);
            if rem > 0 {
                let take = rem.min(self.core.prefill_chunk);
                let mut next = Vec::with_capacity(take);
                span(
                    &mut next,
                    s.seq.slot,
                    end,
                    s.seq.request.tokens[end..end + take].iter().copied(),
                );
                self.core.target.hint_next_ple(next);
            }
        }
        let need_taps = packed.iter().any(|s| {
            let end = s.pos0 + s.len;
            end == s.seq.request.tokens.len()
                || (s.seq.request.max_tokens > 1
                    && end > s.seq.d_base
                    && end - s.seq.d_base + self.block <= self.draft_ctx)
        });
        if !need_taps {
            self.core.target.fill_local(&rows)?;
            for mut s in packed {
                let (n, end) = (s.seq.request.tokens.len(), s.pos0 + s.len);
                self.save_prefill_snap(s.seq.slot, end, n)?;
                s.seq.pos = end;
                self.prefilling.push_back(s.seq);
            }
            return Ok(rows.len());
        }
        let (ids, raw_taps) =
            run_prefill_taps(self.core.target, &rows, &packed, |s| s.request.tokens.len())?;
        let (mut pick_i, mut jobs, mut cached_host) = (0usize, Vec::new(), None);
        for mut s in packed {
            let (n, end) = (s.seq.request.tokens.len(), s.pos0 + s.len);
            if end < n {
                self.save_prefill_snap(s.seq.slot, end, n)?;
                if s.seq.request.max_tokens > 1
                    && end > s.seq.d_base
                    && end - s.seq.d_base + self.block <= self.draft_ctx
                {
                    let start = s.pos0.max(s.seq.d_base);
                    let skip = start - s.pos0;
                    let taps_in = taps_slice(&raw_taps, s.off + skip, end - start, self.tap_width);
                    let tok = s.seq.request.tokens[end];
                    loop {
                        let r = self.drafter.ingest_prefill_taps(
                            s.seq.slot,
                            tok,
                            end - s.seq.d_base,
                            start - s.seq.d_base,
                            taps_in,
                        );
                        match r {
                            Ok(()) => break,
                            Err(Error::Run(tessera_run::Error::OverBudget { .. }))
                                if self.spill_stages()? => {}
                            Err(e) => return Err(e),
                        }
                    }
                }
                s.seq.pos = end;
                self.prefilling.push_back(s.seq);
            } else {
                let (anchor, sampler, tap_start) = (
                    ids[pick_i],
                    Sampler::of(&s.seq.request).with_gumbel(self.core.gumbel_coupled),
                    s.pos0.max(s.seq.d_base),
                );
                pick_i += 1;
                if let Some(job) = self.accept_dflash_prefill(
                    s.seq,
                    (
                        tap_start,
                        s.off + tap_start - s.pos0,
                        end.saturating_sub(tap_start),
                    ),
                    sampler,
                    (anchor, None),
                    &raw_taps,
                    &mut cached_host,
                )? {
                    jobs.push(job);
                }
            }
        }
        self.run_draft_jobs(jobs, &raw_taps, cached_host, None)?;
        Ok(rows.len())
    }

    fn verify_and_draft(&mut self) -> Result<(), Error> {
        if self.active.iter().any(|s| s.seq.guided.is_some()) {
            return self.verify_and_draft_guided();
        }
        let s_count = self.active.len();
        let cap = self.core.prefill_chunk.min(self.core.max_ctx);
        let total_rows: usize = self
            .active
            .iter()
            .map(|s| 1 + s.seq.drafts.len().min(s.seq.room(self.core.max_ctx)))
            .sum();
        if total_rows > cap {
            self.trim_suffix_drafts();
        }
        let (rows, spans, picks) = loop {
            let (rows, spans, picks) = verify_rows(&self.active, self.core.max_ctx, |s| &s.seq);
            match self.ensure_pages(&rows) {
                Ok(()) => break (rows, spans, picks),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_) | tessera_kv::Error::TierFull))
                    if self.trim_suffix_drafts() => {}
                Err(e) => return Err(e),
            }
        };
        let t0 = Instant::now();
        let (mut out, raw_taps) = self.core.target.step_verify_rows(&rows, &picks)?;
        let ranked = self.core.target.rank().is_some();
        let mut jobs: Vec<DFlashJob> = Vec::with_capacity(s_count);
        let mut finished: Vec<bool> = vec![false; s_count];
        let mut keep = vec![false; rows.len()];
        let rank = self.core.target.rank();
        let mut verified: Vec<(usize, usize, usize, u32, usize, usize)> =
            Vec::with_capacity(s_count);
        for (i, &(off, k)) in spans.iter().enumerate() {
            let item = &mut self.active[i];
            let old_anchor = item.seq.anchor;
            let (lp, df_k) = (item.last_lp.as_deref(), item.seq.suffix.draft_k(k));
            let observe_spec = lp.is_some() || item.spec.allow_zero();
            let (old_start, accepted, fin) = step_verified_seq(
                &mut self.core,
                &mut self.adaptive,
                (&mut item.seq, &mut item.rates, &mut item.spec),
                (off, k),
                &mut out,
                &mut keep,
                (ranked, observe_spec, lp),
            );
            item.peak_rows = item.peak_rows.max(old_start + 1 + k);
            if fin {
                finished[i] = true;
            } else {
                verified.push((i, off, old_start, old_anchor, accepted, df_k));
            }
        }
        self.core.target.commit_rows(&keep)?;
        let verify_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut cached_host: Option<Vec<f32>> = None;
        for (i, off, old_start, old_anchor, accepted, df_k) in verified {
            let item = &mut self.active[i];
            if self.drafter.ttt.active() && df_k > 0 {
                let (h, ttt) = (&item.seq.history, &mut self.drafter.ttt);
                let mut post = h[h.len() - accepted..].to_vec();
                post.push(item.seq.anchor);
                let vl = match out.rows(off, !item.seq.request.fast_greedy()) {
                    VerifyRows::Logits(l, v) => Some((&*l, v)),
                    _ => None,
                };
                ttt.observe_batch(item.seq.slot, old_anchor, &post, df_k, vl, rank);
            } else if self.drafter.ttt.active() {
                self.drafter.ttt.clear_cached([item.seq.slot]);
            }
            if let Some(job) = self.queue_draft_job(
                i,
                (old_start, off, 1 + accepted),
                (df_k, accepted.min(df_k)),
                &raw_taps,
                &mut cached_host,
            )? {
                jobs.push(job);
            }
        }
        self.finish_draft_round(
            rows.len(),
            verify_ms,
            jobs,
            &raw_taps,
            cached_host,
            &finished,
        )
    }

    /// Runs draft jobs, records adaptive timing, and retires slots.
    fn finish_draft_round(
        &mut self,
        rows_len: usize,
        verify_ms: f64,
        jobs: Vec<DFlashJob>,
        raw_taps: &TapsBuf,
        cached_host: Option<Vec<f32>>,
        finished: &[bool],
    ) -> Result<(), Error> {
        let s_count = self.active.len();
        let (adaptive, any_fin) = (self.spec_len.is_adaptive(), finished.iter().any(|&f| f));
        let (any_draft, max_f) = (
            !jobs.is_empty(),
            jobs.iter().map(|j| j.d_new - j.d_old).max().unwrap_or(0),
        );
        let steady_all = jobs.len() == s_count && !any_fin && max_f <= self.block;
        let draft_ms = self.run_draft_jobs(jobs, raw_taps, cached_host, Some(finished))?;
        if adaptive && !any_fin && self.core.target.rank().is_none_or(|r| r == 0) {
            self.pending_timing = if s_count == 1 {
                Some(StepTiming::pack_single(
                    any_draft, rows_len, max_f, self.block, verify_ms, draft_ms,
                ))
            } else {
                steady_all.then_some((rows_len as u32, verify_ms + draft_ms))
            };
        }
        for item in retire_finished(&mut self.active, finished) {
            self.free_slot(item.seq.slot, item.seq.history, item.peak_rows);
        }
        Ok(())
    }
}

batch_methods!(BatchDFlash, reuse);

impl<'a> RoundHost<'a> for BatchDFlash<'a> {
    dual_round_basics!();
    fn admit_local(&mut self) -> Vec<Admitted> {
        if self.active.iter().any(|s| s.seq.cancelled) {
            return Vec::new();
        }
        let busy = !self.active.is_empty() || !self.prefilling.is_empty();
        let (reuse, exact) = (self.reuse, self.exact_reuse());
        let rows = admit_dual_queue(&mut self.core, busy, reuse, |kept, tokens, limit| {
            kept.admit_any(tokens, limit, (exact, 0))
                .map(|a| (a.slot, a))
        });
        let mut out = Vec::with_capacity(rows.len());
        for (item, skip) in rows {
            self.admitted_skips.push_back(skip);
            out.push(item);
        }
        out
    }
    fn retire_slots(&mut self, slots: &[u32]) {
        for s in retire_from(&mut self.active, slots, |s| s.seq.slot) {
            self.free_slot(s.seq.slot, s.seq.history, s.peak_rows);
        }
    }
    fn take_timing(&mut self) -> Option<(u32, f64)> {
        self.pending_timing.take()
    }
    fn apply_timing(&mut self, timing: Option<(u32, f64)>) {
        if let Some((tag, ms)) = timing {
            let (changed, step) = self.timing.apply_tagged(tag, ms);
            if changed {
                self.sync_spec_timing();
            }
            if let Some((rows, step_ms)) = step {
                self.adaptive.observe_step(rows, step_ms);
            }
        }
    }
    fn take_ttt(&mut self) -> Vec<u8> {
        self.drafter.ttt.take_wire()
    }
    fn apply_ttt(&mut self, bytes: &[u8]) {
        self.drafter.ttt.apply_wire(bytes);
    }
    fn run_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        self.exec_round(admitted, follower)
    }
}
