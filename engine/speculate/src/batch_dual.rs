//! Solo DFlash/MTP promotion and paged KV growth for `BatchMtp`.

use crate::batch_spec::{BatchMtp, DraftJob};
use crate::dual::{DualSelector, DualState, DualStep, split_taps};
use crate::mtp_draft::{MtpDrafter, flush_mtp, take_cols};
use crate::speculate::Drafter;
use tessera_engine_hooks::Kept;
use tessera_engine_hooks::{Error, Hooks, Row, TapsBuf, TapsIn};
use tessera_lower::Wants;

mod dflash;
mod interleave;
#[cfg(test)]
mod interleave_test;

pub use dflash::BatchDFlash;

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

    /// Clears solo prefill mode when another request joins.
    pub(crate) fn demote_prefill(&mut self) {
        if let Some(p) = self.prefilling.front_mut() {
            p.solo_mode = false;
        }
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
        let ranked = self.core.target.rank().is_some();
        let prev_emitted = self.active[0].emitted;
        let (accepted, committed, done) =
            self.active[0].apply_verify(k, 0, &mut out, self.core.max_ctx, &mut self.core.hash);
        let fin = done.is_some() || (!ranked && self.active[0].cancelled);
        let keep_n = if fin {
            1 + (self.active[0].emitted - prev_emitted).min(accepted)
        } else {
            1 + accepted
        };
        self.core.target.commit(keep_n)?;
        self.active[0].history.extend_from_slice(&committed);
        let commit = committed.len();
        if fin {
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
        if seq.room(self.core.max_ctx) == 0 {
            seq.drafts.clear();
            return Ok(());
        }
        let solo = seq.solo.as_mut().expect("solo state");
        solo.observe_tokens(k, accepted, &committed, None);
        self.solo_draft_live(0, Some((taps, commit)))
    }

    /// Feeds one non-final dual prefill chunk directly into `MtpDrafter`.
    pub(crate) fn run_mtp_prefill_chunk(
        &mut self,
        slot: u32,
        pos0: u32,
        tokens: &[u32],
        taps: &TapsBuf,
        d_w: usize,
        m_w: usize,
    ) -> Result<(), Error> {
        let stride = d_w + m_w;
        match taps {
            TapsBuf::Device { addr, .. } => {
                let h = TapsIn::Device {
                    addr: *addr + (d_w * 4) as u64,
                    rows: tokens.len(),
                    stride,
                };
                self.drafter
                    .run_taps(slot, pos0, tokens, h, Wants::NONE, true)?;
            }
            TapsBuf::Host(v) => {
                let mt = take_cols(v, tokens.len(), stride, d_w, m_w);
                self.drafter
                    .run_taps(slot, pos0, tokens, TapsIn::Host(&mt), Wants::NONE, true)?;
            }
        }
        Ok(())
    }

    /// Proposes next drafts for solo sequence `idx` via `DualSelector`.
    pub(crate) fn solo_draft(&mut self, idx: usize) -> Result<(), Error> {
        self.solo_draft_live(idx, None)
    }

    fn solo_draft_live(&mut self, idx: usize, live: Option<(TapsBuf, usize)>) -> Result<(), Error> {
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
        let (drafts, mtp_valid) =
            solo.draft_live(self.core.target, peer.dflash, self.drafter, step, live)?;
        seq.drafts = drafts;
        if let Some(valid) = mtp_valid {
            seq.mtp_valid = valid;
        }
        Ok(())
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
