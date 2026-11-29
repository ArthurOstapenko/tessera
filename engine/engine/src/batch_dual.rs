//! Multi-slot DFlash decoding and solo DFlash/MTP promotion.

use crate::batch_spec::{
    ActiveSeq, Admitted, BatchCore, BatchMtp, DraftJob, RoundHost, batch_methods, drive_follow,
    drive_step, notify_kept, prefill_len, queue_request, retire_finished, retire_from, verify_rows,
};
use crate::dual::{DualSelector, DualState, DualStep, split_taps};
use crate::mtp_draft::{MtpDrafter, flush_mtp, take_cols};
use crate::spec_len::{CostModel, SpecLen};
use crate::spec_loop::span;
use crate::speculate::{Drafter, TapJob};
use interleave::{Cooldown, Interleave, Work};
use std::collections::VecDeque;
use tessera_engine_hooks::Kept;
use tessera_engine_hooks::Sink;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Error, Head, Hooks, Request, Row, TapsBuf, TapsIn};

mod interleave;
#[cfg(test)]
mod interleave_test;

/// Context rows retained per slot for DFlash tail promotion.
pub(crate) const DFLASH_TAIL_WIN: usize = 128;

/// Optional DFlash peer for solo and tail acceleration.
pub(crate) struct DualPeer<'a> {
    pub(crate) dflash: &'a mut Drafter,
    pub(crate) selector: DualSelector,
    pub(crate) d_width: usize,
    pub(crate) m_width: usize,
    pub(crate) block: usize,
}

impl DualPeer<'_> {
    /// Appends `count` rows of `d_all` from `first`.
    pub(crate) fn push_rows(&self, buf: &mut Vec<f32>, d_all: &[f32], first: usize, count: usize) {
        let w = self.d_width;
        push_tail(buf, &d_all[first * w..(first + count) * w], w);
    }
}

/// Appends `src` rows to `buf`, keeping at most `DFLASH_TAIL_WIN` rows.
pub(crate) fn push_tail(buf: &mut Vec<f32>, src: &[f32], width: usize) {
    if src.is_empty() || width == 0 {
        return;
    }
    let cap = DFLASH_TAIL_WIN * width;
    if src.len() >= cap {
        buf.clear();
        buf.extend_from_slice(&src[src.len() - cap..]);
        return;
    }
    buf.extend_from_slice(src);
    if buf.len() > cap {
        let drop_n = buf.len() - cap;
        buf.drain(..drop_n);
    }
}

impl<'a> BatchMtp<'a> {
    pub(crate) fn max_pool_pages(&self) -> usize {
        if self.drafter.lanes().is_some() {
            self.core
                .target
                .max_pool_pages()
                .min(self.drafter.max_pool_pages())
        } else {
            self.core.target.max_pool_pages()
        }
    }

    pub(crate) fn grow_kv_pool(&mut self, min_pages: usize) -> Result<bool, Error> {
        let Some(kept) = &self.core.kept else {
            return Ok(false);
        };
        let cur = kept.pool_pages();
        let max = self.max_pool_pages();
        if cur >= max || min_pages <= cur {
            return Ok(false);
        }
        let target = (cur * 2).max(min_pages).min(max);
        let got = self.core.target.resize_kv_pool(target)?;
        if self.drafter.lanes().is_some()
            && let Err(e) = self.drafter.resize_kv_pool(got)
        {
            let _ = self.core.target.resize_kv_pool(cur);
            return Err(e);
        }
        if let Some(kept) = &mut self.core.kept {
            kept.expand(got);
        }
        Ok(got > cur)
    }

    pub(crate) fn maybe_shrink_kv_pool(&mut self) {
        if !self.active.is_empty() || !self.prefilling.is_empty() || !self.core.waiting.is_empty() {
            return;
        }
        let Some(kept) = &self.core.kept else {
            return;
        };
        let min = self.core.target.min_pool_pages();
        if min == 0 || kept.pool_pages() <= min * 2 || !kept.is_idle() {
            return;
        }
        if self.core.target.resize_kv_pool(min).is_ok() {
            if self.drafter.lanes().is_some() {
                let _ = self.drafter.resize_kv_pool(min);
            }
            if let Some(kept) = &mut self.core.kept {
                kept.shrink(min);
            }
        }
    }

    fn with_page_growth(
        &mut self,
        mut grow: impl FnMut(&mut Self) -> Result<(), Error>,
    ) -> Result<(), Error> {
        loop {
            match grow(self) {
                Ok(()) => return Ok(()),
                Err(Error::Kept(tessera_kv::Error::NoRoom(extra))) => {
                    let cur = self.core.kept.as_ref().map_or(0, Kept::pool_pages);
                    let max = self.max_pool_pages();
                    if cur >= max {
                        return Err(Error::Kept(tessera_kv::Error::NoRoom(extra)));
                    }
                    let target = (cur * 2).max(cur + extra).min(max);
                    if !self.grow_kv_pool(target)? {
                        return Err(Error::Kept(tessera_kv::Error::NoRoom(extra)));
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    pub(crate) fn ensure_pages(&mut self, rows: &[Row]) -> Result<(), Error> {
        self.with_page_growth(|this| {
            let Some(kept) = &mut this.core.kept else {
                return Ok(());
            };
            let Some(page) = this.core.target.lanes().map(|l| l.page) else {
                return Ok(());
            };
            let copies = {
                let t_lanes = this.core.target.lanes_mut().expect("target lanes");
                let mut d_lanes = this.drafter.lanes_mut();
                kept.grow_rows_with(rows, |slot, pages| {
                    t_lanes.set(slot, pages);
                    if let Some(dl) = d_lanes.as_deref_mut() {
                        dl.set(slot, pages);
                    }
                })?
            };
            if !copies.is_empty() {
                this.core.target.copy_kept_pages(page, &copies, None)?;
                this.drafter.copy_kept_pages(page, &copies)?;
            }
            Ok(())
        })
    }

    pub(crate) fn ensure_slot_pages(&mut self, slot: u32, need: usize) -> Result<(), Error> {
        self.with_page_growth(|this| {
            let Some(kept) = &mut this.core.kept else {
                return Ok(());
            };
            let Some(page) = this.core.target.lanes().map(|l| l.page) else {
                return Ok(());
            };
            let copies = {
                let (changed, copies) = kept.grow(slot, need)?;
                if let Some(pages) = changed {
                    let t_lanes = this.core.target.lanes_mut().expect("target lanes");
                    t_lanes.set(slot, pages);
                    if let Some(dl) = this.drafter.lanes_mut() {
                        dl.set(slot, pages);
                    }
                }
                copies
            };
            if !copies.is_empty() {
                this.core.target.copy_kept_pages(page, &copies, None)?;
                this.drafter.copy_kept_pages(page, &copies)?;
            }
            Ok(())
        })
    }

    /// Pairs a dual-tapped target with DFlash and MTP drafters.
    pub fn new_dual(
        target: &'a mut dyn Hooks,
        dflash: &'a mut Drafter,
        drafter: &'a mut MtpDrafter,
        depth: usize,
        selector: DualSelector,
    ) -> Result<Self, Error> {
        if depth == 0 {
            return Err(Error::Rows);
        }
        let width = target.draft_taps()?;
        let d_width = dflash.tap_width();
        let m_width = drafter.hidden();
        if width != d_width + m_width {
            return Err(Error::Rows);
        }
        let max_ctx = target.context().min(drafter.context());
        let block = dflash.block();
        let peer = DualPeer {
            dflash,
            selector,
            d_width,
            m_width,
            block,
        };
        Self::init(target, drafter, Some(peer), depth, max_ctx)
    }

    /// Flushes deferred MTP rows and switches to shared MTP.
    pub(crate) fn demote_solo(&mut self) -> Result<(), Error> {
        let Some(solo) = self.active[0].solo.take() else {
            return Ok(());
        };
        let slot = self.active[0].slot;
        if self.drafter.lanes().is_some() && !solo.m_tokens.is_empty() {
            self.ensure_slot_pages(slot, solo.m_start as usize + solo.m_tokens.len())?;
        }
        flush_mtp(
            self.drafter,
            slot,
            solo.m_start,
            &solo.m_tokens,
            &solo.m_taps,
            self.core.prefill_chunk,
        )?;
        self.active[0].mtp_valid = solo.m_start as usize + solo.m_tokens.len();
        self.active[0].drafts.truncate(self.depth);
        if let Some(peer) = &self.dual {
            push_tail(&mut self.active[0].d_tail, &solo.d_pending, peer.d_width);
        }
        Ok(())
    }

    /// Flushes deferred MTP prefill rows when another request joins.
    pub(crate) fn demote_prefill(&mut self) -> Result<(), Error> {
        let Some(p) = self.prefilling.front_mut() else {
            return Ok(());
        };
        if !p.solo_mode {
            return Ok(());
        }
        p.solo_mode = false;
        let (slot, m_start) = (p.slot, p.m_start_init);
        let m_toks = std::mem::take(&mut p.m_tok_buf);
        let m_taps = std::mem::take(&mut p.m_tap_buf);
        if let Some(peer) = &self.dual {
            let raw = std::mem::take(&mut p.d_buf);
            push_tail(&mut p.d_buf, &raw, peer.d_width);
        }
        if self.drafter.lanes().is_some() && !m_toks.is_empty() {
            self.ensure_slot_pages(slot, m_start as usize + m_toks.len())?;
        }
        flush_mtp(
            self.drafter,
            slot,
            m_start,
            &m_toks,
            &m_taps,
            self.core.prefill_chunk,
        )?;
        if let Some(p) = self.prefilling.front_mut() {
            p.mtp_valid = m_start as usize + m_toks.len();
        }
        Ok(())
    }

    /// Splits target taps into `(d_taps, m_taps)` for dual mode.
    pub(crate) fn split_dual_taps(
        &self,
        taps: TapsBuf,
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), Error> {
        let peer = self.dual.as_ref().expect("dual peer");
        let total = peer.d_width + peer.m_width;
        let raw = taps.into_host(self.core.target.runner(), total)?;
        Ok(split_taps(&raw, rows, peer.d_width, peer.m_width))
    }

    /// Reads DFlash taps for `rows` without consuming device `taps`.
    pub(crate) fn read_dual_d_taps(&self, taps: &TapsBuf, rows: usize) -> Result<Vec<f32>, Error> {
        let peer = self.dual.as_ref().expect("dual peer");
        let total = peer.d_width + peer.m_width;
        match taps {
            TapsBuf::Host(v) => Ok(take_cols(v, rows, total, 0, peer.d_width)),
            TapsBuf::Device { slot, .. } => {
                let raw = self.core.target.runner().read(*slot)?;
                let floats = raw.floats().map_err(tessera_run::Error::from)?;
                Ok(take_cols(floats, rows, total, 0, peer.d_width))
            }
        }
    }

    /// Promotes a lone surviving stream into solo DFlash mode.
    pub(crate) fn promote_solo(&mut self, job: DraftJob, m_all: &[f32]) -> Result<(), Error> {
        let m_width = self.drafter.hidden();
        let (d_w, selector) = {
            let peer = self.dual.as_ref().expect("dual peer");
            (peer.d_width, peer.selector.fresh())
        };
        let commit = job.committed.len();
        let m_lo = job.tap_row_off * m_width;
        let m_taps = m_all[m_lo..m_lo + commit * m_width].to_vec();
        let seq = &mut self.active[job.active_idx];
        let d_pending = std::mem::take(&mut seq.d_tail);
        let w_rows = d_pending.len() / d_w;
        seq.solo = Some(DualState::new(
            selector,
            (seq.start - w_rows, 0, d_pending),
            (job.old_start, job.committed, m_taps),
        ));
        self.solo_draft(job.active_idx)
    }

    /// Verifies and re-drafts one solo sequence using DFlash or MTP.
    pub(crate) fn verify_solo(&mut self) -> Result<(), Error> {
        let seq = &self.active[0];
        let k = seq.drafts.len().min(seq.room(self.core.max_ctx));
        let mut rows = Vec::with_capacity(1 + k);
        seq.verify(&mut rows, k);
        self.ensure_pages(&rows)?;
        let sampling = !self.active[0].sampler.greedy();
        let (mut out, taps) = self.core.target.step_verify_local(&rows, sampling)?;
        let (d_all, m_all) = self.split_dual_taps(taps, rows.len())?;
        let d_width = self.dual.as_ref().expect("dual peer").d_width;
        let m_width = self.drafter.hidden();
        let ranked = self.core.target.rank().is_some();
        let (accepted, committed, done) =
            self.active[0].apply_verify(k, 0, &mut out, self.core.max_ctx, &mut self.core.hash);
        self.active[0].history.extend_from_slice(&committed);
        let commit = committed.len();
        if done.is_some() || (!ranked && self.active[0].cancelled) {
            let mut seq = self.active.remove(0);
            if self.core.kept.is_some()
                && let Some(solo) = seq.solo.take()
            {
                flush_mtp(
                    self.drafter,
                    seq.slot,
                    solo.m_start,
                    &solo.m_tokens,
                    &solo.m_taps,
                    self.core.prefill_chunk,
                )?;
                seq.mtp_valid = solo.m_start as usize + solo.m_tokens.len();
            }
            self.retire_slot(seq.slot, seq.history, seq.mtp_valid);
            return Ok(());
        }
        let seq = &mut self.active[0];
        let solo = seq.solo.as_mut().expect("solo state");
        solo.observe(
            k,
            accepted,
            &committed,
            &d_all[..commit * d_width],
            &m_all[..commit * m_width],
            None,
        );
        self.solo_draft(0)
    }

    /// Proposes next drafts for solo sequence `idx` via `DualSelector`.
    pub(crate) fn solo_draft(&mut self, idx: usize) -> Result<(), Error> {
        let room = self.active[idx].room(self.core.max_ctx);
        if room == 0 {
            self.active[idx].drafts.clear();
            return Ok(());
        }
        if self.drafter.lanes().is_some() {
            let (slot, need) = (self.active[idx].slot, self.active[idx].start + self.depth);
            self.ensure_slot_pages(slot, need)?;
        }
        let seq = &mut self.active[idx];
        let solo = seq.solo.as_mut().expect("solo");
        let peer = self.dual.as_mut().expect("dual peer");
        let step = DualStep {
            slot: seq.slot,
            start: seq.start,
            anchor: seq.anchor,
            room,
            depth: self.depth,
            max_ctx: self.core.max_ctx,
            chunk: self.core.prefill_chunk,
        };
        let (drafts, mtp_valid) = solo.draft(self.core.target, peer.dflash, self.drafter, step)?;
        seq.drafts = drafts;
        if let Some(valid) = mtp_valid {
            seq.mtp_valid = valid;
        }
        Ok(())
    }
}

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
        let width = target.draft_taps()?;
        if width != drafter.tap_width() {
            return Err(Error::Rows);
        }
        let slots = target.slots().min(drafter.slots());
        let max_ctx = target.context();
        let draft_ctx = drafter.context();
        let block = drafter.block();
        let spec_len = SpecLen::fixed(block - 1).with_cost(CostModel::dflash());
        Ok(Self {
            core: BatchCore::new(target, slots, max_ctx, true),
            drafter,
            spec_len,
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
        self.spec_len = spec_len;
        self
    }

    fn admit_limit(&self, len: usize) -> usize {
        if self.reuse { len.saturating_sub(1) } else { 0 }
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
        self.core
            .retire(slot, if self.reuse { history } else { Vec::new() });
    }

    fn ensure_pages(&mut self, rows: &[Row]) -> Result<(), Error> {
        let Some(kept) = &mut self.core.kept else {
            return Ok(());
        };
        self.core.target.grow_kept(kept, rows)
    }

    fn exec_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        let mut skips = Vec::with_capacity(admitted.len());
        for item in &admitted {
            let limit = self.admit_limit(item.request.tokens.len());
            let skip = if follower {
                if let Some(kept) = &mut self.core.kept {
                    let Some((slot, skip)) = kept.admit(&item.request.tokens, limit) else {
                        return Err(Error::RowPlace);
                    };
                    debug_assert_eq!(slot, item.slot);
                    skip
                } else {
                    0
                }
            } else {
                self.admitted_skips.pop_front().unwrap_or(0)
            };
            skips.push((limit, skip));
        }
        for (mut item, (limit, skip)) in admitted.into_iter().zip(skips) {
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
        self.active.push(DFlashSeq {
            seq: act,
            spec: self.spec_len.fresh(),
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

    fn run_draft_jobs(&mut self, jobs: Vec<DFlashJob>, raw_taps: &TapsBuf) -> Result<(), Error> {
        if jobs.is_empty() {
            return Ok(());
        }
        let wants = self.drafter.draft_wants();
        let max_rows = self.draft_ctx.max(self.drafter.slots() * self.block);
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
            let results = self.drafter.read_draft_batch(&outs, chunk.len())?;
            for (job, (mut drafts, lp)) in chunk.iter().zip(results) {
                let avail = drafts.len().min(job.avail);
                let item = &mut self.active[job.active_idx];
                let k = item.spec.choose(lp.as_deref(), avail, drafts.len());
                drafts.truncate(k);
                item.seq.drafts = drafts;
                item.last_lp = lp;
            }
            i = end;
        }
        Ok(())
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
        self.run_draft_jobs(jobs, &raw_taps)?;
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
        self.run_draft_jobs(jobs, &raw_taps)?;
        Ok(rows.len())
    }

    fn verify_and_draft(&mut self) -> Result<(), Error> {
        let s_count = self.active.len();
        let (rows, spans, sampling) = verify_rows(&self.active, self.core.max_ctx, |s| &s.seq);
        self.ensure_pages(&rows)?;
        let (mut out, raw_taps) = self.core.target.step_verify_local(&rows, sampling)?;
        let ranked = self.core.target.rank().is_some();
        let mut jobs: Vec<DFlashJob> = Vec::with_capacity(s_count);
        let mut finished: Vec<bool> = vec![false; s_count];
        for (i, &(off, k)) in spans.iter().enumerate() {
            let old_start = self.active[i].seq.start;
            let old_anchor = self.active[i].seq.anchor;
            let (accepted, committed, done) = self.active[i].seq.apply_verify(
                k,
                off,
                &mut out,
                self.core.max_ctx,
                &mut self.core.hash,
            );
            let item = &mut self.active[i];
            item.seq.history.push(old_anchor);
            item.seq.history.extend_from_slice(&committed[..accepted]);
            if k > 0 {
                item.spec.observe(k, accepted, item.last_lp.as_deref());
            }
            if done.is_some() || (!ranked && item.seq.cancelled) {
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
        self.run_draft_jobs(jobs, &raw_taps)?;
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
        let reuse = self.reuse;
        while !self.core.waiting.is_empty() {
            let busy = !self.active.is_empty() || !self.prefilling.is_empty() || !out.is_empty();
            let gated = self.core.target.lanes().is_some();
            let Some((slot, skip)) = self.core.admit_front((gated, busy, true), |kept, toks| {
                kept.admit(
                    toks,
                    if reuse {
                        toks.len().saturating_sub(1)
                    } else {
                        0
                    },
                )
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
    fn run_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        self.exec_round(admitted, follower)
    }
}

/// Admits `tokens` into `kept`, shifting when `can_reuse` is set.
pub(crate) fn admit_one(kept: &mut Kept, tokens: &[u32], can_reuse: bool) -> Option<(u32, usize)> {
    if can_reuse {
        let limit = tokens.len().saturating_sub(1);
        kept.admit_shifted(tokens, limit)
    } else {
        kept.admit(tokens, 0)
    }
}
