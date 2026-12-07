//! Multi-slot continuous-batching Hy4 DFly2 speculative decoder.

use std::collections::VecDeque;
use std::time::Instant;
use tessera_engine_hooks::Sink;
use tessera_engine_hooks::sample::{Sampler, argmax};
use tessera_engine_hooks::{Error, Hooks, Request, Row};
use tessera_lower::Wants;
use tessera_speculate::dfly_host::{
    ActiveSeq, Admitted, BatchCore, DualCfg, RoundHost, Work, admit_dual_queue, dual_ensure_pages,
    dual_ensure_slot_pages, notify_kept, pack_prefill, record_round_timing, retire_finished,
    retire_from, run_prefill_taps, step_verified_seq, taps_slice, verify_rows,
};
use tessera_speculate::{CostModel, DflyDrafter, SpecLen};
use tessera_speculate_core::adaptive::{ModeTokens, SlotRates};
use tessera_speculate_core::dfly::DflySeq;

crate::metric_registry!(DFLY_METRICS = "dfly");
crate::metric!(DFLY_ROUNDS in DFLY_METRICS = Counter "tessera:dfly_rounds_total", "DFly2 verify rounds.");
crate::metric!(DFLY_DRAFTED in DFLY_METRICS = Counter "tessera:dfly_drafted_total", "DFly2 draft tokens proposed.");
crate::metric!(DFLY_ACCEPTED in DFLY_METRICS = Counter "tessera:dfly_accepted_total", "DFly2 draft tokens accepted.");
crate::metric!(DFLY_EMITTED in DFLY_METRICS = Counter "tessera:dfly_emitted_total", "DFly2 tokens emitted (accepted + bonus).");

fn mrope_delta(req: &Request) -> i32 {
    let p_len = req.tokens.len() as u32;
    req.visual
        .as_ref()
        .map_or(0, |v| v.mrope_at(p_len)[0] as i32 - p_len as i32)
}

struct DflyPrefill {
    slot: u32,
    request: Request,
    sink: Option<Sink>,
    pos: usize,
    mrope_delta: i32,
}

impl DflyPrefill {
    fn rem(&self) -> usize {
        self.request.tokens.len() - self.pos
    }
}

struct DflyActive {
    seq: ActiveSeq,
    spec: SpecLen,
    rates: SlotRates,
    mrope_delta: i32,
}

struct DflyJob {
    active_idx: usize,
    slot: u32,
    ctx_start: u32,
    ctx_len: usize,
    tap_row_off: usize,
    anchor_row: usize,
    anchor_pos: u32,
    mrope_delta: i32,
    bonus_tok: u32,
    avail: usize,
}

/// Batched multi-slot Hy4 DFly2 speculative decoder.
pub struct BatchDfly<'a> {
    core: BatchCore<'a>,
    drafter: &'a mut DflyDrafter,
    cfg: DualCfg,
    reuse: bool,
    prefilling: VecDeque<DflyPrefill>,
    active: Vec<DflyActive>,
}

impl<'a> BatchDfly<'a> {
    /// Pairs a Hy4 target with its DFly2 drafter.
    pub fn new(target: &'a mut dyn Hooks, drafter: &'a mut DflyDrafter) -> Result<Self, Error> {
        if drafter.draft_k() > target.exact_tail_slack() {
            return Err(Error::Stateful);
        }
        let (core, cfg) = DualCfg::open(
            target,
            drafter.tap_width(),
            drafter.slots(),
            Some(drafter.context()),
            drafter.draft_k(),
            CostModel::mtp(),
        )?;
        Ok(Self {
            core,
            drafter,
            cfg,
            reuse: false,
            prefilling: VecDeque::new(),
            active: Vec::new(),
        })
    }

    /// Configures adaptive or fixed draft length selection.
    pub fn with_spec_len(mut self, spec_len: SpecLen) -> Self {
        self.cfg.set_spec_len(spec_len);
        self
    }

    /// Configures tokenizer markers for code and tool mode tracking.
    pub fn with_mode_tokens(mut self, tokens: ModeTokens) -> Self {
        self.cfg.adaptive.set_tokens(tokens);
        self
    }

    fn ensure_pages(&mut self, rows: &[Row]) -> Result<(), Error> {
        dual_ensure_pages(&mut self.core, self.drafter, rows)
    }

    fn ensure_slot_pages(&mut self, slot: u32, need: usize) -> Result<(), Error> {
        dual_ensure_slot_pages(&mut self.core, self.drafter, slot, need)
    }

    fn free_slot(&mut self, slot: u32) {
        self.core.retire(slot, Vec::new(), None);
    }

    fn work(&self) -> Work {
        let least = self.prefilling.iter().map(DflyPrefill::rem).min();
        Work {
            prefilling: self.prefilling.len(),
            active: self.active.len(),
            least: least.unwrap_or(usize::MAX),
        }
    }

    fn exec_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        for mut item in admitted {
            if follower && let Some(kept) = &mut self.core.kept {
                let Some((slot, _)) = kept.admit(&item.request.tokens, 0) else {
                    return Err(Error::RowPlace);
                };
                debug_assert_eq!(slot, item.slot);
            }
            let skip = self
                .core
                .restore_store(item.slot, &item.request.tokens[..0], 0)?;
            notify_kept(&mut item.sink, skip);
            let mrope_delta = mrope_delta(&item.request);
            self.prefilling.push_back(DflyPrefill {
                slot: item.slot,
                request: item.request,
                sink: item.sink,
                pos: skip,
                mrope_delta,
            });
        }
        if self.cfg.interleave.prefill(self.work()) {
            let rows = self.prefill_step()?;
            self.cfg.interleave.fed(rows, self.work());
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

    fn prefill_step(&mut self) -> Result<usize, Error> {
        let (rows, packed) = pack_prefill(
            &mut self.prefilling,
            self.core.prefill_chunk,
            0,
            |s| {
                (
                    s.slot,
                    s.pos,
                    s.request.tokens.len(),
                    s.request.sampling.greedy(),
                )
            },
            |s| &s.request.tokens,
        );
        self.ensure_pages(&rows)?;
        if self.drafter.lanes().is_some() {
            let block = self.drafter.draft_k() + 1;
            for s in &packed {
                let need = (s.pos0 + s.len + block).min(self.core.max_ctx);
                self.ensure_slot_pages(s.seq.slot, need)?;
            }
        }
        if self.core.target.has_ple() && packed.len() == 1 && self.prefilling.is_empty() {
            let s = &packed[0];
            let end = s.pos0 + s.len;
            let rem = s.seq.request.tokens.len().saturating_sub(end);
            if rem > 0 {
                let take = rem.min(self.core.prefill_chunk);
                let next_rows: Vec<Row> = (end..end + take)
                    .map(|pos| Row {
                        slot: s.seq.slot,
                        position: pos as u32,
                        token: s.seq.request.tokens[pos],
                    })
                    .collect();
                self.core.target.hint_next_ple(next_rows);
            }
        }
        let finals = packed
            .iter()
            .filter(|s| s.pos0 + s.len == s.seq.request.tokens.len());
        // Finals the thinking limit binds pick on the host.
        let host = finals.clone().any(|s| {
            let think = s.seq.request.think;
            think.is_some_and(|l| l.binds(l.start()))
        });
        let (ids, raw_taps, mut logits) = match host {
            true => {
                let picks: Vec<u32> = finals.map(|s| (s.off + s.len - 1) as u32).collect();
                let (logits, vocab, taps) =
                    self.core.target.logits_local(&rows, &picks, true, false)?;
                let taps = taps.expect("taps were asked for");
                (Vec::new(), taps, Some((logits, vocab)))
            }
            false => {
                let (ids, taps) =
                    run_prefill_taps(self.core.target, &rows, &packed, |s| s.request.tokens.len())?;
                (ids, taps, None)
            }
        };
        let wants = self.drafter.draft_wants();
        let mask_tok = self.drafter.mask_token();
        let draft_k = self.drafter.draft_k();
        let mut pick_i = 0usize;
        for mut s in packed {
            let n = s.seq.request.tokens.len();
            let end = s.pos0 + s.len;
            let mdelta = s.seq.mrope_delta;
            if end < n {
                if n <= self.core.max_ctx && s.len > 0 {
                    let taps_in = taps_slice(&raw_taps, s.off, s.len, self.cfg.tap_width);
                    let seq = DflySeq {
                        slot: s.seq.slot,
                        ctx_start: s.pos0 as u32,
                        ctx_len: s.len,
                        taps: taps_in,
                        anchor_row: s.len - 1,
                        anchor_pos: (end - 1) as u32,
                        mrope_delta: mdelta,
                        bonus_tok: mask_tok,
                    };
                    self.drafter.step_batch(&[seq], Wants::NONE, true)?;
                }
                s.seq.pos = end;
                self.prefilling.push_back(s.seq);
            } else {
                let mut sampler = Sampler::of(&s.seq.request);
                let anchor = match &mut logits {
                    Some((all, vocab)) => {
                        let row = &mut all[pick_i * *vocab..(pick_i + 1) * *vocab];
                        match sampler.bound() {
                            true => sampler.draw_row(row, None, &[]),
                            false => argmax(row, None),
                        }
                    }
                    None => ids[pick_i],
                };
                pick_i += 1;
                let (mut act, ended) = self.core.accept_prefill(
                    s.seq.slot,
                    s.seq.request,
                    s.seq.sink,
                    sampler,
                    (anchor, None),
                );
                if ended {
                    self.free_slot(act.slot);
                    continue;
                }
                let avail = act.room(self.core.max_ctx).min(draft_k);
                let spec = self.cfg.spec_len.fresh();
                let mut rates = self.cfg.adaptive.new_slot();
                rates.scan(self.cfg.adaptive.tokens(), &[act.anchor]);
                if avail > 0 && act.start + draft_k < self.core.max_ctx {
                    let taps_in = taps_slice(&raw_taps, s.off, s.len, self.cfg.tap_width);
                    let seq = DflySeq {
                        slot: act.slot,
                        ctx_start: s.pos0 as u32,
                        ctx_len: s.len,
                        taps: taps_in,
                        anchor_row: s.len - 1,
                        anchor_pos: act.start as u32,
                        mrope_delta: mdelta,
                        bonus_tok: act.anchor,
                    };
                    let mut drafts = self
                        .drafter
                        .step_batch(&[seq], wants, true)?
                        .pop()
                        .unwrap_or_default();
                    let k = spec.choose(None, avail, drafts.len());
                    drafts.truncate(k);
                    act.drafts = drafts;
                }
                self.active.push(DflyActive {
                    seq: act,
                    spec,
                    rates,
                    mrope_delta: mdelta,
                });
            }
        }
        Ok(rows.len())
    }

    fn verify_and_draft(&mut self) -> Result<(), Error> {
        let s_count = self.active.len();
        let (rows, spans, picks) = verify_rows(&self.active, self.core.max_ctx, |s| &s.seq);
        self.ensure_pages(&rows)?;
        if self.drafter.lanes().is_some() {
            let block = self.drafter.draft_k() + 1;
            for i in 0..self.active.len() {
                let (slot, start) = (self.active[i].seq.slot, self.active[i].seq.start);
                let need = (start + block).min(self.core.max_ctx);
                self.ensure_slot_pages(slot, need)?;
            }
        }
        let t0 = Instant::now();
        let (mut out, raw_taps) = self.core.target.step_verify_rows(&rows, &picks)?;
        let ranked = self.core.target.rank().is_some();
        let draft_k = self.drafter.draft_k();
        let mut jobs: Vec<DflyJob> = Vec::with_capacity(s_count);
        let mut finished: Vec<bool> = vec![false; s_count];
        let mut keep = vec![false; rows.len()];
        for (i, &(off, k)) in spans.iter().enumerate() {
            let item = &mut self.active[i];
            let (old_start, accepted, fin) = step_verified_seq(
                &mut self.core,
                &mut self.cfg.adaptive,
                (&mut item.seq, &mut item.rates, &mut item.spec),
                (off, k),
                &mut out,
                &mut keep,
                (ranked, true, None),
            );
            DFLY_ROUNDS.add(1);
            DFLY_DRAFTED.add(k as u64);
            DFLY_ACCEPTED.add(accepted as u64);
            DFLY_EMITTED.add((accepted + 1) as u64);
            if fin {
                finished[i] = true;
                continue;
            }
            let avail = item.seq.room(self.core.max_ctx).min(draft_k);
            if avail > 0 && item.seq.start + draft_k < self.core.max_ctx {
                jobs.push(DflyJob {
                    active_idx: i,
                    slot: item.seq.slot,
                    ctx_start: old_start as u32,
                    ctx_len: 1 + accepted,
                    tap_row_off: off,
                    anchor_row: accepted,
                    anchor_pos: item.seq.start as u32,
                    mrope_delta: item.mrope_delta,
                    bonus_tok: item.seq.anchor,
                    avail,
                });
            }
        }
        self.core.target.commit_rows(&keep)?;
        if !jobs.is_empty() {
            let wants = self.drafter.draft_wants();
            let seqs: Vec<DflySeq<'_>> = jobs
                .iter()
                .map(|job| DflySeq {
                    slot: job.slot,
                    ctx_start: job.ctx_start,
                    ctx_len: job.ctx_len,
                    taps: taps_slice(&raw_taps, job.tap_row_off, job.ctx_len, self.cfg.tap_width),
                    anchor_row: job.anchor_row,
                    anchor_pos: job.anchor_pos,
                    mrope_delta: job.mrope_delta,
                    bonus_tok: job.bonus_tok,
                })
                .collect();
            let batched = self.drafter.step_batch(&seqs, wants, true)?;
            for (job, mut drafts) in jobs.iter().zip(batched) {
                let item = &mut self.active[job.active_idx];
                let k = item.spec.choose(None, job.avail, drafts.len());
                drafts.truncate(k);
                item.seq.drafts = drafts;
            }
        }
        let steady = jobs.len() == s_count && !finished.iter().any(|&f| f);
        record_round_timing(
            &mut self.cfg.pending_timing,
            self.cfg.spec_len.is_adaptive(),
            steady,
            self.core.target,
            rows.len(),
            t0,
        );
        for item in retire_finished(&mut self.active, &finished) {
            self.free_slot(item.seq.slot);
        }
        Ok(())
    }
}

tessera_speculate::batch_methods!(BatchDfly, reuse);

impl<'a> RoundHost<'a> for BatchDfly<'a> {
    fn core(&mut self) -> &mut BatchCore<'a> {
        &mut self.core
    }
    /// Returns active and waiting request counts.
    fn counts(&self) -> (usize, usize) {
        let running = self.active.len() + self.prefilling.len();
        let waiting = self.core.waiting.len();
        (running, waiting)
    }
    fn collect_cancelled(&self) -> Vec<u32> {
        self.active
            .iter()
            .filter(|s| s.seq.cancelled)
            .map(|s| s.seq.slot)
            .collect()
    }
    fn admit_local(&mut self) -> Vec<Admitted> {
        if self.active.iter().any(|s| s.seq.cancelled) {
            return Vec::new();
        }
        let busy = !self.active.is_empty() || !self.prefilling.is_empty();
        admit_dual_queue(&mut self.core, busy, false, |kept, tokens, _| {
            kept.admit(tokens, 0)
        })
        .into_iter()
        .map(|(item, _)| item)
        .collect()
    }
    fn retire_slots(&mut self, slots: &[u32]) {
        for s in retire_from(&mut self.active, slots, |s| s.seq.slot) {
            self.free_slot(s.seq.slot);
        }
    }
    fn take_timing(&mut self) -> Option<(u32, f64)> {
        self.cfg.pending_timing.take()
    }
    fn apply_timing(&mut self, timing: Option<(u32, f64)>) {
        if let Some((rows, ms)) = timing {
            self.cfg.adaptive.observe_step(rows as usize, ms);
        }
    }
    fn run_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        self.exec_round(admitted, follower)
    }
}
