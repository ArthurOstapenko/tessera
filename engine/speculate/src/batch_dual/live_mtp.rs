//! Live sequence hooks for `BatchMtp` and dual DFlash+MTP.

use super::dual_batch::{BatchDfSeq, DualDfJob};
use super::live::{LiveDraft, align_df, ingest_df_slice, slide_df, sync_lanes};
use super::round::{Res, Slot};
use super::taps_slice;
use crate::batch_spec::mode::SeqMode;
use crate::batch_spec::{ActiveSeq, BatchMtp, Mtp, MtpSlot};
use crate::spec_len::SpecLen;
use tessera_engine_hooks::{Error, LiveDf, Row, TapsBuf, TapsIn, VisualPrompt, read_cols_at};
use tessera_lower::Wants;
use tessera_speculate_draft::flush_mtp;

impl BatchMtp<'_> {
    /// Captures tap and queues final MTP rows for dual slots.
    pub(crate) fn finish_dual_live(
        &mut self,
        idx: usize,
        v: &crate::batch_spec::Verified,
        raw_taps: &TapsBuf,
    ) -> Result<(), Error> {
        if self.active[idx].seq.live.is_none() {
            return Ok(());
        }
        let (d_w, m_w) = (self.draft.peer().d_width, self.draft.peer().m_width);
        let total = d_w + m_w;
        let slot = self.active[idx].seq.slot;
        let tap = (v.keep_n > 0).then_some((raw_taps, v.off + v.keep_n - 1, total));
        self.core
            .note_live_verify(slot, v.old_start + 1 + v.k, tap)?;
        if v.fin && v.keep_n > 0 && !self.core.draft_off {
            let mt = read_cols_at(
                self.core.target.runner(),
                raw_taps,
                v.off,
                v.keep_n,
                total,
                d_w,
                m_w,
            )?;
            match &mut self.active[idx].d.mode {
                SeqMode::BatchDf(df) => {
                    df.m_tokens.extend_from_slice(&v.committed[..v.keep_n]);
                    df.m_taps.extend_from_slice(&mt);
                }
                SeqMode::Solo(solo) => {
                    solo.m_tokens.extend_from_slice(&v.committed[..v.keep_n]);
                    solo.m_taps.extend_from_slice(&mt);
                }
                SeqMode::Shared => {}
            }
        }
        Ok(())
    }

    /// Appends verified solo MTP tokens and taps when contiguous.
    pub(crate) fn queue_solo_mtp(
        &mut self,
        v: &crate::batch_spec::Verified,
        raw_taps: &TapsBuf,
    ) -> Result<(), Error> {
        if v.keep_n == 0 || self.core.draft_off {
            return Ok(());
        }
        let contiguous = matches!(
            &self.active[0].d.mode,
            SeqMode::Solo(solo) if solo.m_start as usize + solo.m_tokens.len() == v.old_start
        );
        if !contiguous {
            return Ok(());
        }
        let (d_w, m_w) = (self.draft.peer().d_width, self.draft.peer().m_width);
        let mt = read_cols_at(
            self.core.target.runner(),
            raw_taps,
            v.off,
            v.keep_n,
            d_w + m_w,
            d_w,
            m_w,
        );
        let mt = tessera_speculate_core::follow::sync_adopt(self.core.target, mt)?;
        if let SeqMode::Solo(solo) = &mut self.active[0].d.mode {
            solo.m_tokens.extend_from_slice(&v.committed[..v.keep_n]);
            solo.m_taps.extend_from_slice(&mt);
        }
        Ok(())
    }

    fn activate_dual_live(&mut self, mut s: Slot<MtpSlot>, tap: Vec<f32>) -> Result<(), Error> {
        let (slot, n, anchor) = (s.seq.slot, s.seq.start, s.seq.anchor);
        let avail = s.seq.room(self.core.max_ctx);
        let (d_w, block, draft_ctx) = {
            let p = self.draft.peer();
            (p.d_width, p.block, p.draft_ctx)
        };
        let (d_tap, m_tap) = (tap[..d_w].to_vec(), tap[d_w..].to_vec());
        let d_base = align_df(&mut self.draft.live_df[slot as usize], n, block, draft_ctx);
        let can_df = !self.core.draft_off && n - d_base + block <= draft_ctx && avail > 0;
        let peer = self.draft.peer();
        let (mut selector, mut rates) = (peer.selector.fresh(), peer.adaptive.new_slot());
        selector.scan_tokens(&[anchor]);
        rates.scan(peer.adaptive.tokens(), &[anchor]);
        s.d.mode = SeqMode::BatchDf(Box::new(BatchDfSeq {
            selector,
            rates,
            last_lp: None,
            d_base,
            d_ctx_pos: if can_df {
                n - d_base
            } else {
                self.draft.live_df[slot as usize].d_ctx_pos
            },
            m_start: (n - 1) as u32,
            m_tokens: vec![anchor],
            m_taps: m_tap,
        }));
        let active_idx = self.active.len();
        self.active.push(s);
        if can_df {
            let job = DualDfJob {
                active_idx,
                slot,
                old_start: n - 1,
                new_start: n,
                d_old: (n - 1) - d_base,
                d_new: n - d_base,
                anchor,
                tap_row_off: 0,
                commit: 1,
                avail,
                committed: Vec::new(),
            };
            let raw = TapsBuf::Host(tap);
            self.run_dual_df_jobs(&[job], &raw, Some(&d_tap), None)?;
        }
        Ok(())
    }

    fn flush_live_buf(&mut self, slot: u32, buf: (u32, Vec<u32>, Vec<f32>)) -> Option<usize> {
        let (ms, toks, taps) = buf;
        if toks.is_empty() || self.core.draft_off {
            return None;
        }
        if self.draft.drafter.lanes().is_some()
            && self
                .ensure_slot_pages(slot, ms as usize + toks.len(), None)
                .is_err()
        {
            return None;
        }
        flush_mtp(
            self.core.target,
            self.draft.drafter,
            (slot, ms),
            (&toks, &taps),
            self.core.prefill_chunk,
            false,
        )
        .ok()
        .map(|_| ms as usize + toks.len())
    }
}

impl<'a> LiveDraft<'a> for Mtp<'a> {
    fn tap_width(&self) -> usize {
        self.dual
            .as_ref()
            .map_or_else(|| self.drafter.hidden(), |p| p.d_width + p.m_width)
    }
    fn live_shifted(&self) -> bool {
        true
    }
    fn live_guided(&self) -> bool {
        self.dual.is_none()
    }
    fn live_grow(r: &mut BatchMtp<'a>, rows: &[Row]) -> Res<()> {
        loop {
            match r.ensure_pages(rows) {
                Ok(()) => return Ok(()),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if r.preempt_other(true) => {}
                Err(e) => return Err(e),
            }
        }
    }
    fn live_reset(r: &mut BatchMtp<'a>, slot: u32) {
        let idx = slot as usize;
        (r.draft.live_mtp[idx], r.draft.peak[idx]) = (0, 0);
        r.draft.live_df[idx] = LiveDf::default();
        r.draft.coalesce_cuts[idx].clear();
        let solo_on = r
            .active
            .iter()
            .any(|s| matches!(s.d.mode, SeqMode::Solo(_)));
        if let Some(p) = &mut r.draft.dual {
            let d = if p.dflash.slots() > 1 { slot } else { 0 };
            if p.dflash.slots() > 1 || !solo_on {
                p.dflash.drop_stage(d);
                p.dflash.ttt.reset_slot(d);
            }
        }
    }
    fn live_cut(r: &mut BatchMtp<'a>, slot: u32, keep: usize, has_tap: bool) {
        sync_lanes(r.core.kept.as_ref(), r.draft.drafter.lanes_mut(), slot);
        let idx = slot as usize;
        r.draft.live_mtp[idx] = if has_tap {
            keep.saturating_sub(1)
        } else {
            keep
        };
        if keep == 0 {
            r.draft.peak[idx] = 0;
        }
        let solo_on = r
            .active
            .iter()
            .any(|s| matches!(s.d.mode, SeqMode::Solo(_)));
        if let Some(p) = &mut r.draft.dual {
            let sw = p.dflash.sliding_window();
            r.draft.live_df[idx].cut(keep, has_tap, sw);
            let d = if p.dflash.slots() > 1 { slot } else { 0 };
            if p.dflash.slots() > 1 || !solo_on {
                p.dflash.drop_stage(d);
                p.dflash.ttt.reset_slot(d);
            }
        }
    }
    fn live_prepare(
        r: &mut BatchMtp<'a>,
        slot: u32,
        (cur, n): (usize, usize),
        tokens: &[u32],
        prev_tap: Option<Vec<f32>>,
        _visual: Option<&VisualPrompt>,
    ) -> Res<()> {
        if r.core.draft_off {
            return Ok(());
        }
        let batch_df = r.can_batch_dflash();
        if batch_df {
            let p = r.draft.peer();
            let cfg = (
                p.block,
                p.draft_ctx,
                r.core.prefill_chunk,
                p.dflash.sliding_window(),
            );
            slide_df(
                &mut r.draft.live_df[slot as usize],
                (cur, n, prev_tap.is_some()),
                cfg,
            );
        }
        let Some(pt) = prev_tap else {
            return Ok(());
        };
        let mt = if let Some(p) = &mut r.draft.dual {
            let (d_w, block, draft_ctx) = (p.d_width, p.block, p.draft_ctx);
            if batch_df {
                ingest_df_slice(
                    r.core.target,
                    p.dflash,
                    &mut r.draft.live_df[slot as usize],
                    (slot, tokens[cur], cur - 1, cur),
                    (block, draft_ctx),
                    TapsIn::Host(&pt[..d_w]),
                )?;
            }
            &pt[d_w..]
        } else {
            &pt[..]
        };
        r.draft.drafter.run_taps(
            r.core.target,
            (slot, (cur - 1) as u32),
            &tokens[cur..cur + 1],
            TapsIn::Host(mt),
            Wants::NONE,
            true,
        )?;
        r.draft.live_mtp[slot as usize] = cur;
        Ok(())
    }
    fn live_taps(r: &BatchMtp<'a>, _slot: u32, _at: (usize, usize, usize)) -> bool {
        !r.core.draft_off
    }
    fn live_ingest(
        r: &mut BatchMtp<'a>,
        slot: u32,
        (pos0, end): (usize, usize),
        tokens: &[u32],
        taps: &mut TapsBuf,
        _visual: Option<&VisualPrompt>,
    ) -> Res<()> {
        if r.core.draft_off || end <= pos0 {
            return Ok(());
        }
        let shifted = &tokens[pos0 + 1..end + 1];
        if let Some((d_w, m_w, block, draft_ctx)) = r
            .draft
            .dual
            .as_ref()
            .map(|p| (p.d_width, p.m_width, p.block, p.draft_ctx))
        {
            if r.can_batch_dflash() {
                let df = &mut r.draft.live_df[slot as usize];
                if end > df.d_base && end - df.d_base + block <= draft_ctx {
                    let start = pos0.max(df.d_base);
                    if df.d_ctx_pos == start - df.d_base {
                        let total = d_w + m_w;
                        let host_d = match &*taps {
                            TapsBuf::Host(v) => {
                                Some(crate::spec_len::take_cols(v, end - pos0, total, 0, d_w))
                            }
                            TapsBuf::Device { .. } => None,
                        };
                        let tin = match &*taps {
                            TapsBuf::Device { addr, .. } => TapsIn::Device {
                                addr: *addr + ((start - pos0) * total * 4) as u64,
                                rows: end - start,
                                stride: total,
                            },
                            TapsBuf::Host(_) => {
                                let h = host_d.as_deref().expect("host d_taps");
                                TapsIn::Host(&h[(start - pos0) * d_w..(end - pos0) * d_w])
                            }
                        };
                        let p = r.draft.dual.as_mut().expect("dual peer");
                        ingest_df_slice(
                            r.core.target,
                            p.dflash,
                            df,
                            (slot, tokens[end], pos0, end),
                            (block, draft_ctx),
                            tin,
                        )?;
                    }
                }
            }
            r.run_mtp_prefill_chunk(slot, pos0 as u32, shifted, taps, 0, (d_w, m_w))?;
        } else {
            let hidden = taps_slice(taps, 0, end - pos0, r.draft.drafter.hidden());
            r.draft.drafter.run_taps(
                r.core.target,
                (slot, pos0 as u32),
                shifted,
                hidden,
                Wants::NONE,
                true,
            )?;
        }
        r.draft.live_mtp[slot as usize] = end;
        Ok(())
    }
    fn live_activate(
        r: &mut BatchMtp<'a>,
        mut act: ActiveSeq,
        tap: Option<Vec<f32>>,
        _visual: Option<&VisualPrompt>,
    ) -> Res<()> {
        r.join()?;
        let (slot, n, anchor) = (act.slot, act.start, act.anchor);
        act.history.push(anchor);
        let mtp_valid = r.draft.live_mtp[slot as usize];
        let mut s = r.seat(act, SpecLen::fixed(1), MtpSlot::new(mtp_valid));
        r.fresh_drafts(&mut s);
        let tap = tap.ok_or(Error::Live("missing live tap"))?;
        if r.can_batch_dflash() {
            return r.activate_dual_live(s, tap);
        }
        if let Some(p) = &r.draft.dual {
            p.push_rows(&mut s.d.d_tail, &tap[..p.d_width], 0, 1);
        }
        let can_spec = s
            .seq
            .guided
            .as_ref()
            .is_none_or(|g| g.can_speculate(r.core.target, !s.seq.request.fast_greedy()));
        if can_spec {
            r.draft_prefill_final(&mut s, n - 1, n, vec![anchor], TapsBuf::Host(tap))?;
        } else if !r.core.draft_off {
            r.draft.drafter.run_taps(
                r.core.target,
                (slot, (n - 1) as u32),
                &[anchor],
                TapsIn::Host(&tap),
                Wants::NONE,
                true,
            )?;
            s.d.mtp_valid = n;
        }
        r.active.push(s);
        Ok(())
    }
    fn live_pre_cancel(r: &mut BatchMtp<'a>, at: usize) -> Res<()> {
        match &r.active[at].d.mode {
            SeqMode::Solo(_) => r.demote_solo(),
            SeqMode::BatchDf(_) => r.flush_df_mtp(at, None),
            SeqMode::Shared => Ok(()),
        }
    }
    fn live_back(r: &mut BatchMtp<'a>, mut s: Slot<MtpSlot>) {
        let (slot, idx) = (s.seq.slot, s.seq.slot as usize);
        let mut mtp_valid = s.d.mtp_valid;
        let pending = match &mut s.d.mode {
            SeqMode::Solo(solo) if !solo.m_tokens.is_empty() => Some((
                solo.m_start,
                std::mem::take(&mut solo.m_tokens),
                std::mem::take(&mut solo.m_taps),
            )),
            SeqMode::BatchDf(df) if !df.m_tokens.is_empty() => Some((
                df.m_start,
                std::mem::take(&mut df.m_tokens),
                std::mem::take(&mut df.m_taps),
            )),
            _ => None,
        };
        if let Some(buf) = pending
            && let Some(valid) = r.flush_live_buf(slot, buf)
        {
            mtp_valid = valid;
        }
        let target_len = s.seq.history.len().saturating_sub(1);
        r.draft.live_mtp[idx] = mtp_valid.min(target_len.saturating_sub(1));
        let solo_on = r
            .active
            .iter()
            .any(|a| matches!(a.d.mode, SeqMode::Solo(_)));
        if let Some(p) = &mut r.draft.dual {
            match &s.d.mode {
                SeqMode::BatchDf(df) => {
                    let pk = df.d_ctx_pos + p.block;
                    r.draft.live_df[idx].finish(target_len, df.d_base, df.d_ctx_pos, pk);
                }
                _ => {
                    r.draft.live_df[idx] = LiveDf {
                        d_base: target_len.saturating_sub(1),
                        d_ctx_pos: 0,
                        d_peak: 0,
                    };
                }
            }
            let d = if p.dflash.slots() > 1 { slot } else { 0 };
            if p.dflash.slots() > 1 || !solo_on {
                p.dflash.drop_stage(d);
                p.dflash.ttt.reset_slot(d);
            }
        }
        let peak = std::mem::take(&mut r.draft.peak[idx]);
        let live = r.core.live[idx].as_mut().expect("live sequence");
        live.end_tapped(s.seq.history[..target_len].to_vec(), peak);
    }
}
