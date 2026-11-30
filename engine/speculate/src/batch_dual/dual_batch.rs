//! Batched multi-slot DFlash drafting inside dual-drafter `BatchMtp`.

use super::{
    alloc_batch_drafts, initial_dflash_base, pack_prefill, run_dflash_chunks, run_prefill_taps,
};
use crate::batch_spec::{BatchMtp, PrefillSeq, retire_finished, verify_rows};
use crate::dual::{DualState, read_dev_cols, run_dflash};
use crate::mtp_draft::{flush_mtp, take_cols};
use crate::spec_len::SpecLen;
use crate::spec_loop::span;
use crate::speculate::TapJob;
use std::collections::VecDeque;
use std::time::Instant;
use tessera_engine_hooks::adaptive::SlotRates;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Error, TapsBuf, TapsIn};

/// Per-sequence DFlash + deferred MTP state during multi-slot dual decoding.
pub(crate) struct BatchDfSeq {
    pub(crate) spec: SpecLen,
    pub(crate) rates: SlotRates,
    pub(crate) last_lp: Option<Vec<f32>>,
    pub(crate) d_base: usize,
    pub(crate) d_ctx_pos: usize,
    pub(crate) m_start: u32,
    pub(crate) m_tokens: Vec<u32>,
    pub(crate) m_taps: Vec<f32>,
}

struct DualDfJob {
    active_idx: usize,
    slot: u32,
    d_old: usize,
    d_new: usize,
    anchor: u32,
    tap_row_off: usize,
    commit: usize,
    avail: usize,
    committed: Vec<u32>,
}

fn is_sampled_final(seq: &PrefillSeq) -> bool {
    !seq.request.sampling.greedy() && seq.request.tokens.len() - seq.pos == 1
}

fn read_cols_at(
    runner: &dyn tessera_run::Run,
    buf: &TapsBuf,
    row_off: usize,
    rows: usize,
    stride: usize,
    col_off: usize,
    width: usize,
) -> Result<Vec<f32>, Error> {
    if rows == 0 {
        return Ok(Vec::new());
    }
    match buf {
        TapsBuf::Device { slot, .. } => {
            let shifted = tessera_lower::Slot {
                offset: slot.offset + (row_off * stride) * 4,
                ..*slot
            };
            read_dev_cols(runner, shifted, rows, stride, col_off, width)
        }
        TapsBuf::Host(v) => {
            let lo = row_off * stride;
            let hi = lo + rows * stride;
            Ok(take_cols(&v[lo..hi], rows, stride, col_off, width))
        }
    }
}

fn host_d_taps(buf: &TapsBuf, rows: usize, d_w: usize, total: usize) -> Option<Vec<f32>> {
    match buf {
        TapsBuf::Host(v) => Some(take_cols(v, rows, total, 0, d_w)),
        TapsBuf::Device { .. } => None,
    }
}

fn dual_d_taps<'a>(
    buf: &'a TapsBuf,
    host_buf: Option<&'a [f32]>,
    row_off: usize,
    rows: usize,
    d_w: usize,
    total: usize,
) -> TapsIn<'a> {
    match buf {
        TapsBuf::Device { addr, .. } => TapsIn::Device {
            addr: *addr + (row_off * total * 4) as u64,
            rows,
            stride: total,
        },
        TapsBuf::Host(_) => {
            let h = host_buf.expect("host d_taps");
            TapsIn::Host(&h[row_off * d_w..(row_off + rows) * d_w])
        }
    }
}

impl BatchMtp<'_> {
    pub(crate) fn initial_df_base(&self, rem: usize) -> usize {
        let Some(peer) = &self.dual else {
            return 0;
        };
        initial_dflash_base(rem, peer.block, peer.draft_ctx, self.core.prefill_chunk)
    }

    /// Moves solo `DualState` into multi-slot `BatchDfSeq` without losing DFlash KV.
    pub(crate) fn demote_solo_df(&mut self) -> Result<(), Error> {
        let Some(mut solo) = self.active[0].solo.take() else {
            return Ok(());
        };
        let (slot, start, anchor) = (
            self.active[0].slot,
            self.active[0].start,
            self.active[0].anchor,
        );
        let (d_base, d_ctx_pos, rates) = {
            let peer = self.dual.as_mut().expect("dual peer");
            let d_start = start.saturating_sub(solo.d_base);
            let (d_base, d_ctx_pos) = if d_start + peer.block <= peer.draft_ctx {
                if !solo.d_pending.is_empty() {
                    let _ = run_dflash(
                        peer.dflash,
                        slot,
                        anchor,
                        d_start,
                        solo.d_ctx_pos,
                        &solo.d_pending,
                    )?;
                }
                (solo.d_base, d_start)
            } else {
                (start, 0)
            };
            let mut rates = peer.adaptive.new_slot();
            rates.scan(peer.adaptive.tokens(), &self.active[0].history);
            (d_base, d_ctx_pos, rates)
        };
        self.active[0].batch_df = Some(BatchDfSeq {
            spec: solo.selector.dflash,
            rates,
            last_lp: solo.last_lp.take(),
            d_base,
            d_ctx_pos,
            m_start: solo.m_start,
            m_tokens: solo.m_tokens,
            m_taps: solo.m_taps,
        });
        Ok(())
    }

    /// Packed multi-slot prefill when `dflash.slots() > 1`.
    pub(crate) fn dual_prefill_step(&mut self) -> Result<(), Error> {
        if self.prefilling.iter().any(is_sampled_final) {
            return self.dual_prefill_sampled_finals();
        }
        let (rows, packed) = pack_prefill(
            &mut self.prefilling,
            self.core.prefill_chunk,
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
        let (ids, raw_taps) =
            run_prefill_taps(self.core.target, &rows, &packed, |s| s.request.tokens.len())?;
        let (d_w, m_w, block, draft_ctx) = {
            let p = self.dual.as_ref().expect("dual peer");
            (p.d_width, p.m_width, p.block, p.draft_ctx)
        };
        let total = d_w + m_w;
        let host_d = host_d_taps(&raw_taps, rows.len(), d_w, total);
        let mut pick_i = 0usize;
        let mut jobs = Vec::new();
        for mut s in packed {
            let n = s.seq.request.tokens.len();
            let end = s.pos0 + s.len;
            if end < n {
                let shifted = &s.seq.request.tokens[s.pos0 + 1..end + 1];
                self.run_mtp_prefill_chunk(
                    s.seq.slot,
                    s.pos0 as u32,
                    shifted,
                    &raw_taps,
                    s.off,
                    (d_w, m_w),
                )?;
                s.seq.mtp_valid = end;
                if end > s.seq.drop_before && end - s.seq.drop_before + block <= draft_ctx {
                    let start = s.pos0.max(s.seq.drop_before);
                    let skip = start - s.pos0;
                    let taps_in = dual_d_taps(
                        &raw_taps,
                        host_d.as_deref(),
                        s.off + skip,
                        end - start,
                        d_w,
                        total,
                    );
                    let peer = self.dual.as_mut().expect("dual peer");
                    let wants = peer.dflash.draft_wants();
                    peer.dflash.run_taps(
                        s.seq.slot,
                        s.seq.request.tokens[end],
                        end - s.seq.drop_before,
                        start - s.seq.drop_before,
                        taps_in,
                        wants,
                    )?;
                    s.seq.d_ctx_pos = end - s.seq.drop_before;
                }
                s.seq.pos = end;
                self.prefilling.push_back(s.seq);
            } else {
                let anchor = ids[pick_i];
                pick_i += 1;
                if s.len > 1 {
                    let shifted = &s.seq.request.tokens[s.pos0 + 1..n];
                    self.run_mtp_prefill_chunk(
                        s.seq.slot,
                        s.pos0 as u32,
                        shifted,
                        &raw_taps,
                        s.off,
                        (d_w, m_w),
                    )?;
                    s.seq.mtp_valid = n - 1;
                }
                let last_m = read_cols_at(
                    self.core.target.runner(),
                    &raw_taps,
                    s.off + s.len - 1,
                    1,
                    total,
                    d_w,
                    m_w,
                )?;
                let sampler = Sampler::new(s.seq.request.sampling);
                if let Some(job) =
                    self.accept_dual_prefill(s.seq, s.pos0, sampler, anchor, s.off, s.len, last_m)
                {
                    jobs.push(job);
                }
            }
        }
        self.run_dual_df_jobs(&jobs, &raw_taps, host_d.as_deref(), None)?;
        if !self.prefilling.is_empty() && self.prefilling.iter().all(is_sampled_final) {
            self.dual_prefill_sampled_finals()?;
        }
        Ok(())
    }

    fn dual_prefill_sampled_finals(&mut self) -> Result<(), Error> {
        let mut ready = Vec::new();
        let mut rest = VecDeque::with_capacity(self.prefilling.len());
        while let Some(seq) = self.prefilling.pop_front() {
            if is_sampled_final(&seq) {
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
        let (d_w, m_w) = {
            let p = self.dual.as_ref().expect("dual peer");
            (p.d_width, p.m_width)
        };
        let total = d_w + m_w;
        let host_d = host_d_taps(&raw_taps, rows.len(), d_w, total);
        let mut jobs = Vec::with_capacity(ready.len());
        for (i, seq) in ready.into_iter().enumerate() {
            let pos0 = seq.pos;
            let mut sampler = Sampler::new(seq.request.sampling);
            let anchor = sampler.draw_row(&mut logits[i * vocab..(i + 1) * vocab], None, &[]);
            let last_m = read_cols_at(self.core.target.runner(), &raw_taps, i, 1, total, d_w, m_w)?;
            if let Some(job) = self.accept_dual_prefill(seq, pos0, sampler, anchor, i, 1, last_m) {
                jobs.push(job);
            }
        }
        self.run_dual_df_jobs(&jobs, &raw_taps, host_d.as_deref(), None)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn accept_dual_prefill(
        &mut self,
        seq: PrefillSeq,
        pos0: usize,
        sampler: Sampler,
        anchor: u32,
        off: usize,
        len: usize,
        last_m: Vec<f32>,
    ) -> Option<DualDfJob> {
        let mtp_valid = seq.mtp_valid;
        let drop_before = seq.drop_before;
        let (mut act, ended) =
            self.core
                .accept_prefill(seq.slot, seq.request, seq.sink, sampler, anchor);
        act.mtp_valid = mtp_valid;
        act.history.push(anchor);
        if ended {
            self.retire_slot(act.slot, act.history, act.mtp_valid);
            return None;
        }
        let n = act.start;
        let avail = act.room(self.core.max_ctx);
        let (block, draft_ctx, spec, mut rates) = {
            let peer = self.dual.as_ref().expect("dual peer");
            (
                peer.block,
                peer.draft_ctx,
                peer.selector.dflash.fresh(),
                peer.adaptive.new_slot(),
            )
        };
        let mut d_base = drop_before;
        if n.saturating_sub(d_base) + block > draft_ctx {
            d_base = pos0;
        }
        let start = pos0.max(d_base);
        let skip = start - pos0;
        let can_df = n.saturating_sub(d_base) + block <= draft_ctx && avail > 0 && n > start;
        let d_ctx_pos = if can_df { n - d_base } else { 0 };
        if !can_df {
            d_base = n;
        }
        let tokens_ref = self.dual.as_ref().expect("dual peer").adaptive.tokens();
        rates.scan(tokens_ref, &[anchor]);
        let (slot, anchor) = (act.slot, act.anchor);
        act.batch_df = Some(BatchDfSeq {
            spec,
            rates,
            last_lp: None,
            d_base,
            d_ctx_pos,
            m_start: (n - 1) as u32,
            m_tokens: vec![anchor],
            m_taps: last_m,
        });
        let active_idx = self.active.len();
        self.active.push(act);
        can_df.then(|| DualDfJob {
            active_idx,
            slot,
            d_old: start - d_base,
            d_new: n - d_base,
            anchor,
            tap_row_off: off + skip,
            commit: len - skip,
            avail,
            committed: Vec::new(),
        })
    }

    /// Multi-slot verify and batched DFlash drafting with adaptive allocation.
    pub(crate) fn dual_verify_and_draft(&mut self) -> Result<(), Error> {
        let s_count = self.active.len();
        let (rows, spans, sampling) = verify_rows(&self.active, self.core.max_ctx, |s| s);
        self.ensure_pages(&rows)?;
        let t0 = Instant::now();
        let (mut out, raw_taps) = self.core.target.step_verify_local(&rows, sampling)?;
        let (d_w, m_w, block, draft_ctx) = {
            let p = self.dual.as_ref().expect("dual peer");
            (p.d_width, p.m_width, p.block, p.draft_ctx)
        };
        let total = d_w + m_w;
        let ranked = self.core.target.rank().is_some();
        let mut jobs: Vec<DualDfJob> = Vec::with_capacity(s_count);
        let mut finished = vec![false; s_count];
        for (i, &(off, k)) in spans.iter().enumerate() {
            let old_start = self.active[i].start;
            let (accepted, committed, done) = self.active[i].apply_verify(
                k,
                off,
                &mut out,
                self.core.max_ctx,
                &mut self.core.hash,
            );
            let seq = &mut self.active[i];
            seq.history.extend_from_slice(&committed);
            {
                let df = seq.batch_df.as_mut().expect("batch_df state");
                let peer = self.dual.as_mut().expect("dual peer");
                if k > 0 {
                    peer.adaptive.observe(&mut df.rates, k, accepted);
                    if df.last_lp.is_some() {
                        df.spec.observe(k, accepted, df.last_lp.as_deref());
                    }
                }
                df.rates.scan(peer.adaptive.tokens(), &committed);
            }
            if done.is_some() || (!ranked && seq.cancelled) {
                finished[i] = true;
                continue;
            }
            let avail = seq.room(self.core.max_ctx);
            let df = seq.batch_df.as_mut().expect("batch_df state");
            if seq.start - df.d_base + block > draft_ctx {
                df.d_base = old_start;
                df.d_ctx_pos = 0;
            }
            let d_old = old_start - df.d_base;
            let d_new = seq.start - df.d_base;
            if d_new + block <= draft_ctx && avail > 0 {
                jobs.push(DualDfJob {
                    active_idx: i,
                    slot: seq.slot,
                    d_old,
                    d_new,
                    anchor: seq.anchor,
                    tap_row_off: off,
                    commit: 1 + accepted,
                    avail,
                    committed,
                });
            }
        }
        let survivors = finished.iter().filter(|&&f| !f).count();
        let flight = crate::batch_spec::mode::Flight {
            active: survivors,
            prefilling: self.prefilling.len(),
        };
        let promote = jobs.len() == 1 && {
            let seq = &self.active[jobs[0].active_idx];
            let left = seq.request.max_tokens.saturating_sub(seq.emitted);
            seq.start + block <= self.core.max_ctx && self.mode.promote(flight, left)
        };
        if promote {
            let job = jobs.remove(0);
            let d_taps = read_cols_at(
                self.core.target.runner(),
                &raw_taps,
                job.tap_row_off,
                job.commit,
                total,
                0,
                d_w,
            )?;
            let m_taps = read_cols_at(
                self.core.target.runner(),
                &raw_taps,
                job.tap_row_off,
                job.commit,
                total,
                d_w,
                m_w,
            )?;
            let mut selector = self.dual.as_ref().expect("dual peer").selector.fresh();
            let seq = &mut self.active[job.active_idx];
            let mut df = seq.batch_df.take().expect("batch_df");
            selector.dflash = df.spec;
            selector.skip_dwell();
            df.m_tokens.extend_from_slice(&job.committed);
            df.m_taps.extend_from_slice(&m_taps);
            seq.solo = Some(DualState::new(
                selector,
                (df.d_base, job.d_old, d_taps),
                (df.m_start, df.m_tokens, df.m_taps),
            ));
            self.solo_draft(job.active_idx)?;
        } else {
            let host_d = host_d_taps(&raw_taps, rows.len(), d_w, total);
            let adaptive_on = self
                .dual
                .as_ref()
                .expect("dual peer")
                .selector
                .dflash
                .is_adaptive();
            let steady = adaptive_on && jobs.len() == s_count && !finished.iter().any(|&f| f);
            self.run_dual_df_jobs(&jobs, &raw_taps, host_d.as_deref(), Some(&finished))?;
            if steady && self.core.target.rank().is_none_or(|r| r == 0) {
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                self.dual.as_mut().expect("dual peer").pending_timing =
                    Some((rows.len() as u32, ms));
            }
            let all_m = if let Some(max_end) = jobs.iter().map(|j| j.tap_row_off + j.commit).max() {
                read_cols_at(
                    self.core.target.runner(),
                    &raw_taps,
                    0,
                    max_end,
                    total,
                    d_w,
                    m_w,
                )?
            } else {
                Vec::new()
            };
            for job in &jobs {
                let lo = job.tap_row_off * m_w;
                let hi = (job.tap_row_off + job.commit) * m_w;
                let m_taps = &all_m[lo..hi];
                let need_flush = {
                    let df = self.active[job.active_idx]
                        .batch_df
                        .as_mut()
                        .expect("batch_df");
                    df.d_ctx_pos = job.d_new;
                    df.m_tokens.extend_from_slice(&job.committed);
                    df.m_taps.extend_from_slice(m_taps);
                    let cap = (self.core.prefill_chunk * 16).max(1024);
                    df.m_tokens.len() >= cap
                };
                if need_flush {
                    self.flush_df_mtp(job.active_idx)?;
                }
            }
        }
        for seq in retire_finished(&mut self.active, &finished) {
            self.retire_slot(seq.slot, seq.history, seq.mtp_valid);
        }
        Ok(())
    }

    fn flush_df_mtp(&mut self, idx: usize) -> Result<(), Error> {
        let (slot, start) = (self.active[idx].slot, self.active[idx].start);
        let (ms, toks, taps) = {
            let df = self.active[idx].batch_df.as_mut().expect("batch_df");
            let ms = df.m_start;
            df.m_start = start as u32;
            (
                ms,
                std::mem::take(&mut df.m_tokens),
                std::mem::take(&mut df.m_taps),
            )
        };
        if toks.is_empty() {
            return Ok(());
        }
        if self.drafter.lanes().is_some() {
            self.ensure_slot_pages(slot, ms as usize + toks.len())?;
        }
        flush_mtp(
            self.core.target,
            self.drafter,
            slot,
            ms,
            &toks,
            &taps,
            self.core.prefill_chunk,
        )?;
        self.active[idx].mtp_valid = ms as usize + toks.len();
        Ok(())
    }

    fn run_dual_df_jobs(
        &mut self,
        jobs: &[DualDfJob],
        raw_taps: &TapsBuf,
        host_d: Option<&[f32]>,
        finished: Option<&[bool]>,
    ) -> Result<(), Error> {
        if jobs.is_empty() {
            return Ok(());
        }
        let raw = {
            let p = self.dual.as_mut().expect("dual peer");
            let (d_w, total) = (p.d_width, p.d_width + p.m_width);
            run_dflash_chunks(p.dflash, p.draft_ctx, p.block, jobs, |job| TapJob {
                slot: job.slot,
                anchor: job.anchor,
                start: job.d_new,
                ctx_pos: job.d_old,
                taps: dual_d_taps(raw_taps, host_d, job.tap_row_off, job.commit, d_w, total),
            })?
        };
        self.assign_dual_df_drafts(jobs, raw, finished);
        Ok(())
    }

    fn assign_dual_df_drafts(
        &mut self,
        jobs: &[DualDfJob],
        raw: Vec<(Vec<u32>, Option<Vec<f32>>)>,
        finished: Option<&[bool]>,
    ) {
        let adaptive_on = self
            .dual
            .as_ref()
            .expect("dual peer")
            .selector
            .dflash
            .is_adaptive();
        if !adaptive_on {
            for (job, (mut drafts, lp)) in jobs.iter().zip(raw) {
                let avail = drafts.len().min(job.avail);
                let seq = &mut self.active[job.active_idx];
                let df = seq.batch_df.as_mut().expect("batch_df");
                let k = df.spec.choose(lp.as_deref(), avail, drafts.len());
                drafts.truncate(k);
                seq.drafts = drafts;
                df.last_lp = lp;
            }
            return;
        }
        let mut in_jobs = vec![false; self.active.len()];
        for job in jobs {
            in_jobs[job.active_idx] = true;
        }
        let (mut fixed_rows, mut fixed_exp) = (0usize, 0.0f64);
        {
            let peer = self.dual.as_ref().expect("dual peer");
            for (idx, seq) in self.active.iter().enumerate() {
                if in_jobs[idx] || finished.is_some_and(|f| f[idx]) {
                    continue;
                }
                let k = seq.drafts.len().min(seq.room(self.core.max_ctx));
                fixed_rows += 1 + k;
                if let Some(df) = &seq.batch_df {
                    fixed_exp += peer.adaptive.expected_slot(&df.rates, k);
                }
            }
        }
        let items: Vec<_> = jobs
            .iter()
            .zip(&raw)
            .map(|(job, (drafts, lp))| {
                let df = self.active[job.active_idx]
                    .batch_df
                    .as_ref()
                    .expect("batch_df");
                (
                    &df.rates,
                    &df.spec,
                    drafts.len().min(job.avail),
                    lp.as_deref(),
                )
            })
            .collect();
        let ks = alloc_batch_drafts(
            &mut self.dual.as_mut().expect("dual peer").adaptive,
            (fixed_rows, fixed_exp),
            &items,
        );
        for ((job, (mut drafts, lp)), k) in jobs.iter().zip(raw).zip(ks) {
            drafts.truncate(k);
            let seq = &mut self.active[job.active_idx];
            seq.drafts = drafts;
            seq.batch_df.as_mut().expect("batch_df").last_lp = lp;
        }
    }
}
