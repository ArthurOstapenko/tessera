//! Several prompts prefilled in one launch of the target.

use super::mode::Mode;
use super::{BatchMtp, DraftJob, Mtp, PrefillPhase, PrefillSeq};
use crate::batch_dual::round::{PromptLpHost, run_prompt_lp};
use crate::batch_dual::{
    LiveDraft, PackedSlice, pack_prefill_ordered, run_prefill_taps, taps_slice,
};
use crate::spec_len::take_cols;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Error, Row, TapsBuf, TapsIn, exact_tail_split, prompt_tail_split};
use tessera_lower::Wants;
use tessera_speculate_core::follow::{agree_sums_u32s, agree_taps, sync_adopt};
use tessera_speculate_core::guided::chunk_ranges;
use tessera_speculate_core::spec_len::ProbeHold;
use tessera_speculate_draft::{MtpJob, MtpSpan};

type PackedBatch = (Vec<Row>, Vec<PackedSlice<PrefillSeq>>);

/// Slot, fed rows, length and greedy flag for `pack_prefill_ordered`.
fn info(s: &PrefillSeq) -> (u32, usize, usize, bool) {
    (
        s.slot,
        s.pos,
        s.request.tokens.len(),
        s.request.fast_greedy(),
    )
}

/// The prompt of `s`.
fn tokens(s: &PrefillSeq) -> &[u32] {
    &s.request.tokens
}

/// Whether a packed chunk ends its prompt.
fn ends(s: &PackedSlice<PrefillSeq>) -> bool {
    s.pos0 + s.len == s.seq.request.tokens.len()
}

impl DraftJob {
    /// The drafter job over this answer's committed rows.
    pub(super) fn job(&self) -> MtpJob<'_> {
        let (slot, old_start, new_start) = (self.slot, self.old_start, self.new_start);
        let (tokens, tap_row_off) = (&self.committed[..], self.tap_row_off);
        MtpJob {
            slot,
            old_start,
            new_start,
            tokens,
            tap_row_off,
        }
    }
}

impl BatchMtp<'_> {
    /// Whether to pack this round's prompts into one launch.
    pub(super) fn packs(&self) -> bool {
        let target = &self.core.target;
        let alone = !self.can_batch_dflash();
        // Every slot's verify rows must fit one drafter launch.
        let rows = (self.draft.depth.checked_add(1)).and_then(|d| target.slots().checked_mul(d));
        let fits = rows.is_some_and(|r| r <= self.draft.drafter.context());
        // Resumed, guided, sliced or cut prompts take the one-prompt path.
        let cuts = &self.draft.coalesce_cuts;
        let fresh = (self.prefilling.iter()).all(|s| {
            let plain = matches!(s.d.phase, PrefillPhase::Fresh | PrefillPhase::SoloDual)
                && s.d.guided.is_none();
            plain && cuts[s.slot as usize].is_empty() && s.d.marks.is_empty()
        });
        self.core.pack && alone && fits && fresh && self.prefilling.len() > 1
    }

    /// Prefills ready prompts together under `batch:prefill_order`.
    pub(super) fn packed_step(&mut self) -> Result<(), Error> {
        let res = self.pack_round();
        self.prefilling.make_contiguous().sort_by_key(|s| {
            let arr = self.slot_arrival.get(s.slot as usize).copied().unwrap_or(0);
            (arr, s.slot)
        });
        res
    }

    /// Packs prefill rows and ensures KV pages.
    pub(crate) fn pack_and_ensure(
        &mut self,
        mut pack: impl FnMut(&mut Self) -> PackedBatch,
    ) -> Result<Option<PackedBatch>, Error> {
        loop {
            let (rows, mut packed) = pack(self);
            match self.ensure_pages(&rows) {
                Ok(()) => return Ok(Some((rows, packed))),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) => {
                    if !self.prefilling.is_empty() && self.preempt_other(false) {
                        for s in packed.into_iter().rev() {
                            self.prefilling.push_front(s.seq);
                        }
                        continue;
                    }
                    let victim = packed
                        .iter()
                        .rposition(|s| !self.core.target.has_slot_visual(s.seq.slot))
                        .or_else(|| (!packed.is_empty()).then(|| packed.len() - 1));
                    if let Some(idx) = victim
                        && (packed.len() > 1 || !self.active.is_empty())
                    {
                        let seq = packed.remove(idx).seq;
                        for s in packed.into_iter().rev() {
                            self.prefilling.push_front(s.seq);
                        }
                        self.pause_prefill_seq(seq);
                        if self.prefilling.is_empty() {
                            return Ok(None);
                        }
                        continue;
                    }
                    for s in packed.into_iter().rev() {
                        self.prefilling.push_front(s.seq);
                    }
                    return Err(Error::Kept(tessera_kv::Error::NoRoom(1)));
                }
                Err(e) => {
                    let retryable = matches!(e, Error::Kept(tessera_kv::Error::TierFull));
                    for s in packed.into_iter().rev() {
                        if retryable {
                            self.prefilling.push_front(s.seq);
                        } else {
                            self.drop_prefill_slot(s.seq.slot);
                        }
                    }
                    return Err(e);
                }
            }
        }
    }

    /// Packs prompt rows and ensures target and drafter KV pages.
    fn pack_rows(
        &mut self,
        budget: usize,
        tail_split: usize,
    ) -> Result<Option<PackedBatch>, Error> {
        let order = self.cfg.prefill_order;
        self.pack_and_ensure(|this| {
            let target = &*this.core.target;
            let kv_page = (target.stateful() && target.has_kv_store())
                .then(|| target.lanes().map(|l| l.page))
                .flatten()
                .unwrap_or(0);
            let split = |s: &PrefillSeq| {
                let n = s.request.tokens.len();
                let base = prompt_tail_split(n, s.start_pos, tail_split);
                if kv_page > 0 && n > kv_page {
                    let last_page = (n.saturating_sub(1) / kv_page) * kv_page;
                    let aligned = n - last_page;
                    if s.pos < last_page && (base == 0 || aligned < base) {
                        return aligned;
                    }
                }
                base
            };
            pack_prefill_ordered(
                &mut this.prefilling,
                (budget, order, &this.slot_arrival),
                |slot| target.bounded_chunk_cap(slot).unwrap_or(usize::MAX),
                split,
                info,
                tokens,
            )
        })
    }

    /// Feeds non-final packed prompt rows to the MTP drafter.
    fn feed_packed(
        &mut self,
        packed: &[PackedSlice<PrefillSeq>],
        taps: &TapsBuf,
    ) -> Result<(), Error> {
        if self.core.draft_off {
            return Ok(());
        }
        let width = self.draft.drafter.hidden();
        let dual = self.draft.dual.as_ref().map(|p| (p.d_width, p.m_width));
        let active: Vec<_> = packed
            .iter()
            .filter_map(|s| {
                let n = s.seq.request.tokens.len();
                let fed = s.len - usize::from(s.pos0 + s.len == n);
                (fed > 0).then_some((s, fed))
            })
            .collect();
        if active.is_empty() {
            return Ok(());
        }
        let host_slices: Vec<Vec<f32>> = match (taps, dual) {
            (TapsBuf::Host(v), Some((d_w, m_w))) => {
                let total = d_w + m_w;
                active
                    .iter()
                    .map(|&(s, fed)| {
                        let lo = s.off * total;
                        take_cols(&v[lo..lo + fed * total], fed, total, d_w, m_w)
                    })
                    .collect()
            }
            _ => Vec::new(),
        };
        let spans: Vec<MtpSpan<'_>> = active
            .iter()
            .enumerate()
            .map(|(i, &(s, fed))| {
                let hidden = match (taps, dual) {
                    (TapsBuf::Device { addr, .. }, Some((d_w, m_w))) => {
                        let total = d_w + m_w;
                        TapsIn::Device {
                            addr: *addr + ((s.off * total + d_w) * 4) as u64,
                            rows: fed,
                            stride: total,
                        }
                    }
                    (TapsBuf::Host(_), Some(_)) => TapsIn::Host(&host_slices[i]),
                    _ => taps_slice(taps, s.off, fed, width),
                };
                MtpSpan {
                    slot: s.seq.slot,
                    start_pos: s.pos0 as u32,
                    tokens: &s.seq.request.tokens[s.pos0 + 1..s.pos0 + fed + 1],
                    hidden,
                }
            })
            .collect();
        let cap = self.draft.drafter.context();
        let ran = (|| -> Result<(), Error> {
            for r in chunk_ranges(spans.iter().map(|s| s.tokens.len()), cap) {
                let tgt = &mut *self.core.target;
                self.draft
                    .drafter
                    .run_batch(tgt, &spans[r], Wants::NONE, true)?;
            }
            Ok(())
        })();
        sync_adopt(self.core.target, ran)
    }

    /// One packed launch, its drafter writes and its checkpoints.
    fn pack_round(&mut self) -> Result<(), Error> {
        let (exact, width) = (self.exact(), self.draft.tap_width());
        let tail_split = usize::from(exact) * exact_tail_split(self.core.target);
        let budget = self.core.prefill_cap(!self.active.is_empty());
        let Some((rows, mut packed)) = self.pack_rows(budget, tail_split)? else {
            return Ok(());
        };
        let n_of = |s: &PrefillSeq| s.request.tokens.len();
        // Sampled or logprob answers pick their anchor on the host.
        let launched = if packed
            .iter()
            .any(|s| ends(s) && !s.seq.request.fast_greedy())
        {
            let at = |s: &PackedSlice<PrefillSeq>| (s.off + s.len - 1) as u32;
            let picks: Vec<u32> = packed.iter().filter(|s| ends(s)).map(at).collect();
            self.core
                .target
                .logits_local(&rows, &picks, true, false)
                .map(|(logits, vocab, taps)| {
                    (
                        Vec::new(),
                        taps.expect("taps were asked for"),
                        Some((logits, vocab)),
                    )
                })
        } else {
            run_prefill_taps(self.core.target, &rows, &packed, n_of)
                .map(|(ids, taps)| (ids, taps, None))
        };
        let (ids, mut taps, logits) = match sync_adopt(self.core.target, launched) {
            Ok(out) => out,
            Err(e) => {
                for s in packed {
                    self.drop_prefill_slot(s.seq.slot);
                }
                return Err(e);
            }
        };
        if let Err(e) = agree_taps(self.core.target, &mut taps, width) {
            for s in packed {
                self.drop_prefill_slot(s.seq.slot);
            }
            return Err(e);
        }
        if self.draft.dual.is_some()
            && self
                .draft
                .mode
                .tail(self.active.len() + self.prefilling.len() + packed.len())
        {
            let read = self.read_dual_d_taps(&taps, rows.len());
            let d_all = match sync_adopt(self.core.target, read) {
                Ok(v) => v,
                Err(e) => {
                    for s in packed {
                        self.drop_prefill_slot(s.seq.slot);
                    }
                    return Err(e);
                }
            };
            let peer = self.draft.peer();
            for s in &mut packed {
                peer.push_rows(&mut s.seq.d.d_buf, &d_all, s.off, s.len);
            }
        }
        if let Err(e) = self.feed_packed(&packed, &taps) {
            for s in packed {
                self.drop_prefill_slot(s.seq.slot);
            }
            return Err(e);
        }
        let (mut finals, mut unfinished) = (Vec::new(), Vec::new());
        for s in packed {
            let (mut seq, pos0) = (s.seq, s.pos0);
            let (n, end) = (seq.request.tokens.len(), pos0 + s.len);
            // A last chunk's final row waits for its anchor.
            let fed = s.len - usize::from(end == n);
            if fed > 0 && !self.core.draft_off && seq.d.mtp_valid >= pos0 {
                seq.d.mtp_valid = pos0 + fed;
            }
            if end == n {
                finals.push((seq, s.off + fed, finals.len()));
                continue;
            }
            seq.pos = end;
            unfinished.push((seq, end, n));
        }
        let mut iter = unfinished.into_iter();
        while let Some((seq, end, n)) = iter.next() {
            let saved = (self.draft.snaps).save(exact, self.core.target, seq.slot, (end, n));
            if let Err(e) = sync_adopt(self.core.target, saved) {
                self.drop_prefill_slot(seq.slot);
                for (rem, _, _) in iter {
                    self.drop_prefill_slot(rem.slot);
                }
                for (f, _, _) in finals {
                    self.drop_prefill_slot(f.slot);
                }
                return Err(e);
            }
            self.prefilling.push_back(seq);
        }
        self.accept_packed(finals, &ids, logits, &mut taps)
    }

    /// Starts packed answers and drafts for all in one batch.
    fn accept_packed(
        &mut self,
        finals: Vec<(PrefillSeq, usize, usize)>,
        ids: &[u32],
        mut logits: Option<(Vec<f32>, usize)>,
        taps: &mut TapsBuf,
    ) -> Result<(), Error> {
        let (exact, width) = (self.exact(), self.draft.tap_width());
        let start = self.active.len();
        let mut jobs = Vec::new();
        let mut iter = finals.into_iter();
        let res: Result<(), Error> = (|| {
            for (seq, off, i) in iter.by_ref() {
                let n = seq.request.tokens.len();
                let sampler = Sampler::of(&seq.request).with_residual(self.core.residual_verify);
                let (slot, mut sampler) = (seq.slot, sampler);
                let (anchor, lp) = match &mut logits {
                    Some((l, v)) => {
                        let row = &mut l[i * *v..(i + 1) * *v];
                        sampler.draw_lp(row, None, &[], seq.request.logprobs)
                    }
                    None => (ids[i], None),
                };
                if let Err(e) = agree_sums_u32s(self.core.target, &[anchor]) {
                    self.drop_prefill_slot(slot);
                    return Err(e);
                }
                let (mut act, pre, done) = self.accept_mtp(seq, sampler, (anchor, lp));
                act.d.d_tail = pre.d_buf;
                let avail = if self.core.draft_off {
                    0
                } else {
                    self.draft.depth.min(act.seq.room(self.core.max_ctx))
                };
                if done || avail == 0 {
                    let last = sub_taps(taps, off, width);
                    let wf = self.write_final(&mut act, n - 1, &[anchor], &last);
                    if let Err(e) = sync_adopt(self.core.target, wf) {
                        self.drop_prefill_slot(slot);
                        return Err(e);
                    }
                }
                if done {
                    self.retire_slot(slot, act.seq.history, act.d.mtp_valid);
                    continue;
                }
                let saved = (self.draft.snaps).save(exact, self.core.target, slot, (n, n));
                if let Err(e) = sync_adopt(self.core.target, saved) {
                    self.drop_prefill_slot(slot);
                    return Err(e);
                }
                self.fresh_drafts(&mut act);
                if avail > 0 {
                    let (old_start, new_start) = ((n - 1) as u32, n);
                    let (active_idx, committed) = (self.active.len(), vec![anchor]);
                    let tap_row_off = off;
                    jobs.push(DraftJob {
                        active_idx,
                        slot,
                        old_start,
                        new_start,
                        committed,
                        tap_row_off,
                        avail,
                    });
                }
                self.active.push(act);
            }
            if !jobs.is_empty() {
                let depths: Vec<usize> = jobs.iter().map(|j| j.avail).collect();
                let hold = ProbeHold::None;
                let drafted = self.apply_batch_mtp(
                    &jobs,
                    taps,
                    &depths,
                    hold,
                    (false, self.active.len()),
                    |j| (j.active_idx, j.job()),
                );
                sync_adopt(self.core.target, drafted)?;
            }
            Ok(())
        })();
        if res.is_err() {
            for (rem, _, _) in iter {
                self.drop_prefill_slot(rem.slot);
            }
            let started: Vec<u32> = self.active.drain(start..).map(|a| a.seq.slot).collect();
            for slot in started {
                self.drop_prefill_slot(slot);
            }
        }
        res
    }

    /// Runs one bounded prompt-logprobs chunk for an MTP prefill.
    pub(super) fn prefill_prompt_lp(&mut self) -> Result<usize, Error> {
        run_prompt_lp::<Mtp<'_>, MtpHost>(self)
    }
}

struct MtpHost;

impl<'a> PromptLpHost<'a, Mtp<'a>> for MtpHost {
    fn tail_split(r: &BatchMtp<'a>) -> usize {
        usize::from(r.exact()) * exact_tail_split(r.core.target)
    }
    fn need_taps(_r: &BatchMtp<'a>, _seq: &PrefillSeq, _end: usize) -> bool {
        true
    }
    fn grow(
        r: &mut BatchMtp<'a>,
        seq: PrefillSeq,
        rows: &[Row],
        _end: usize,
    ) -> Result<Option<PrefillSeq>, Error> {
        loop {
            match r.ensure_pages(rows) {
                Ok(()) => return Ok(Some(seq)),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if r.preempt_other(false) => {}
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if !r.active.is_empty() => {
                    r.pause_prefill_seq(seq);
                    return Ok(None);
                }
                Err(e) => return Err(e),
            }
        }
    }
    fn retire(r: &mut BatchMtp<'a>, seq: PrefillSeq, _end: usize) {
        r.retire_slot(seq.slot, seq.request.tokens, seq.d.mtp_valid);
    }
    fn feed(
        r: &mut BatchMtp<'a>,
        mut seq: PrefillSeq,
        (pos0, len): (usize, usize),
        taps: Option<TapsBuf>,
    ) -> Result<PrefillSeq, Error> {
        r.finish_chunk(&mut seq, pos0, len, taps.expect("taps requested"))?;
        Ok(seq)
    }
    fn finish(
        r: &mut BatchMtp<'a>,
        seq: PrefillSeq,
        (_pos0, len): (usize, usize),
        last_logits: &mut [f32],
        taps: Option<TapsBuf>,
    ) -> Result<(), Error> {
        let mut taps = taps.expect("taps requested");
        let vocab = last_logits.len();
        r.accept_packed(
            vec![(seq, len - 1, 0)],
            &[],
            Some((last_logits.to_vec(), vocab)),
            &mut taps,
        )
    }
}

/// Tap row `off` as a device view or host copy.
fn sub_taps(taps: &TapsBuf, off: usize, width: usize) -> TapsBuf {
    match taps {
        TapsBuf::Device { slot, addr, .. } => TapsBuf::Device {
            slot: *slot,
            addr: addr + (off * width * 4) as u64,
            rows: 1,
        },
        TapsBuf::Host(v) => TapsBuf::Host(v[off * width..(off + 1) * width].to_vec()),
    }
}
