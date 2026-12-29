//! Live sequences on speculative batches: feed, score, rewind, answer.

use super::round::{Res, Round, RoundDraft, Slot, SlotDraft};
use super::{dual_ensure_pages, initial_dflash_base, taps_slice};
use crate::batch_dfly::{Dfly, DflySlot};
use crate::batch_dual::dflash::{DFlash, DFlashSlot};
use crate::batch_spec::{ActiveSeq, BatchCore};
use crate::spec_loop::span;
use std::sync::Arc;
use tessera_engine_hooks::sample::{Sampler, send_done};
use tessera_engine_hooks::{
    Error, Event, ExactAdopt, Live, LiveDf, LiveId, LiveMark, Reason, Request, Row, Sink, TapsBuf,
    TapsIn, VisualPrompt, check_live_input, read_tap_row,
};
use tessera_lower::Wants;
use tessera_speculate_core::dfly::DflySeq;
use tessera_speculate_core::follow::bad_markers;
use tessera_speculate_core::guided_wire::{settle_guided_anchor, sync_admit};
use tessera_speculate_draft::Drafter;

/// Drafter hooks for pinned live sequences in a `Round`.
pub trait LiveDraft<'a>: SlotDraft<'a> {
    fn tap_width(&self) -> usize;
    fn live_shifted(&self) -> bool {
        false
    }
    fn live_guided(&self) -> bool {
        true
    }
    fn live_sampler(r: &Round<'a, Self>, request: &Request) -> Sampler {
        Sampler::of(request).with_residual(r.core.residual_verify)
    }
    fn live_grow(r: &mut Round<'a, Self>, rows: &[Row]) -> Res<()>;
    fn live_reset(r: &mut Round<'a, Self>, slot: u32);
    fn live_cut(r: &mut Round<'a, Self>, slot: u32, keep: usize, has_tap: bool);
    fn live_prepare(
        r: &mut Round<'a, Self>,
        slot: u32,
        at: (usize, usize),
        tokens: &[u32],
        prev_tap: Option<Vec<f32>>,
        visual: Option<&VisualPrompt>,
    ) -> Res<()>;
    fn live_taps(r: &Round<'a, Self>, slot: u32, at: (usize, usize, usize)) -> bool;
    fn live_ingest(
        r: &mut Round<'a, Self>,
        slot: u32,
        at: (usize, usize),
        tokens: &[u32],
        taps: &mut TapsBuf,
        visual: Option<&VisualPrompt>,
    ) -> Res<()>;
    fn live_activate(
        r: &mut Round<'a, Self>,
        act: ActiveSeq,
        tap: Option<Vec<f32>>,
        visual: Option<&VisualPrompt>,
    ) -> Res<()>;
    fn live_pre_cancel(_r: &mut Round<'a, Self>, _at: usize) -> Res<()> {
        Ok(())
    }
    fn live_back(r: &mut Round<'a, Self>, s: Slot<Self::Slot>);
}

impl BatchCore<'_> {
    pub(crate) fn live_ref(&self, id: LiveId) -> Result<&Live, Error> {
        let live = self.live.get(id.slot() as usize).and_then(Option::as_ref);
        live.filter(|l| l.epoch() == id.epoch())
            .ok_or(Error::Live("no such live sequence"))
    }

    /// Captures the last tap row and peak for a slot.
    pub(crate) fn note_live_verify(
        &mut self,
        slot: u32,
        peak: usize,
        tap: Option<(&TapsBuf, usize, usize)>,
    ) -> Result<(), Error> {
        let Some(live) = self.live.get_mut(slot as usize).and_then(Option::as_mut) else {
            return Ok(());
        };
        live.bump_peak(peak);
        if let Some((taps, row, width)) = tap {
            live.capture_tap(self.target.runner(), taps, row, width)?;
        }
        Ok(())
    }

    pub(crate) fn any_live(&self) -> bool {
        self.live.iter().any(Option::is_some)
    }
}

/// Computes M-RoPE position delta at `len` for `visual`.
fn visual_delta_of(len: usize, visual: Option<&VisualPrompt>) -> i32 {
    let p_len = len as u32;
    visual.map_or(0, |v| v.mrope_at(p_len)[0] as i32 - p_len as i32)
}

/// Syncs `lanes` to `kept`'s pages for `slot`, if paged.
pub(super) fn sync_lanes(
    kept: Option<&tessera_engine_hooks::Kept>,
    lanes: Option<&mut tessera_engine_hooks::Lanes>,
    slot: u32,
) {
    if let (Some(kept), Some(lanes)) = (kept, lanes)
        && let Some(pages) = kept.pages(slot)
    {
        lanes.set(slot, pages);
    }
}

/// Slides `df`'s window forward if `n` would pass `draft_ctx`.
pub(super) fn slide_df(
    df: &mut LiveDf,
    (cur, n, has_prev): (usize, usize, bool),
    (block, draft_ctx, chunk, sw): (usize, usize, usize, Option<usize>),
) {
    if n.saturating_sub(df.d_base) + block > draft_ctx {
        let origin = cur.saturating_sub(usize::from(has_prev));
        let base = origin + initial_dflash_base(n - origin, block, draft_ctx, chunk, sw);
        *df = LiveDf {
            d_base: base,
            d_ctx_pos: 0,
            d_peak: 0,
        };
    }
}

/// Resets `df` to `n - 1` when misaligned.
pub(super) fn align_df(df: &mut LiveDf, n: usize, block: usize, draft_ctx: usize) -> usize {
    if n - 1 < df.d_base || n - df.d_base + block > draft_ctx || df.d_ctx_pos != (n - 1) - df.d_base
    {
        *df = LiveDf {
            d_base: n - 1,
            d_ctx_pos: 0,
            d_peak: 0,
        };
    }
    df.d_base
}

/// Ingests `[start..end)` of `taps` into `dflash` when aligned.
#[allow(clippy::too_many_arguments)]
pub(super) fn ingest_df_slice(
    target: &mut dyn tessera_engine_hooks::Hooks,
    dflash: &mut Drafter,
    df: &mut LiveDf,
    (slot, anchor, pos0, end): (u32, u32, usize, usize),
    (block, draft_ctx): (usize, usize),
    taps: TapsIn<'_>,
) -> Result<(), Error> {
    if end <= pos0 || end <= df.d_base || end - df.d_base + block > draft_ctx {
        return Ok(());
    }
    let start = pos0.max(df.d_base);
    if df.d_ctx_pos != start - df.d_base {
        return Ok(());
    }
    dflash.ingest_prefill_taps_synced(
        target,
        slot,
        anchor,
        end - df.d_base,
        start - df.d_base,
        taps,
    )?;
    df.d_ctx_pos = end - df.d_base;
    df.d_peak = df.d_peak.max(df.d_ctx_pos);
    Ok(())
}

impl<'a, D: LiveDraft<'a>> Round<'a, D> {
    fn with_live<T>(
        &mut self,
        id: LiveId,
        f: impl FnOnce(&mut Self, &mut Live) -> Result<T, Error>,
    ) -> Result<T, Error> {
        self.core.live_ref(id)?;
        let mut live = self.core.live[id.slot() as usize]
            .take()
            .expect("an open sequence");
        let out = f(self, &mut live);
        self.core.live[id.slot() as usize] = Some(live);
        out
    }

    /// Takes a slot that stays until `live_close`.
    pub fn live_open(&mut self) -> Result<LiveId, Error> {
        if self.core.target.rank().is_some() {
            return Err(Error::Live("ranks do not keep live sequences"));
        }
        if self.core.target.bounded_c_max().is_some() {
            return Err(Error::Live("live rewind requires uncompressed KV"));
        }
        if let Some(need) = self
            .core
            .kept
            .as_ref()
            .and_then(|k| k.grow_needed_for_admit(1))
        {
            D::grow_pool(self, need, false)?;
        }
        let exact = self.exact_reuse();
        let placed = match &mut self.core.kept {
            Some(kept) if exact => kept.admit_exact_snap(&[], 0),
            Some(kept) => kept.admit(&[], 0).map(|(s, k)| ExactAdopt::plain(s, k)),
            None => self.core.free.pop().map(|s| ExactAdopt::plain(s, 0)),
        };
        let ad = placed.ok_or(Error::Live("no free slot"))?;
        // Else a later admit marks live state as the tail.
        if let Some(kept) = self.core.kept.as_mut() {
            kept.take_evicted();
        }
        self.core.target.clear_state_snaps_local(ad.slot, &[]);
        self.core.target.clear_slot_visual_local(ad.slot);
        self.core.target.set_steering(ad.slot, Default::default());
        D::live_reset(self, ad.slot);
        let live = Live::default();
        let id = LiveId::new(ad.slot, live.epoch());
        self.core.live[ad.slot as usize] = Some(live);
        Ok(id)
    }

    /// Token rows in the pinned slot.
    pub fn live_tokens(&self, id: LiveId) -> Option<&[u32]> {
        self.core.live_ref(id).ok().map(Live::tokens)
    }

    fn live_feed(&mut self, live: &mut Live, slot: u32, tokens: &[u32]) -> Result<(), Error> {
        let (cur, n) = (live.tokens().len(), tokens.len());
        if cur == n {
            return Ok(());
        }
        let prev_tap = live.take_tap();
        D::live_prepare(self, slot, (cur, n), tokens, prev_tap, live.visual())?;
        let chunk = self.core.prefill_cap(false);
        let mut pos0 = cur;
        while pos0 < n {
            let end = (pos0 + chunk).min(n);
            let part = &tokens[pos0..end];
            let mut rows = Vec::with_capacity(part.len());
            span(&mut rows, slot, pos0, part.iter().copied());
            D::live_grow(self, &rows)?;
            if end < n {
                if D::live_taps(self, slot, (pos0, end, n)) {
                    let mut taps = self.core.target.step_taps_only(&rows)?;
                    D::live_ingest(self, slot, (pos0, end), tokens, &mut taps, live.visual())?;
                } else {
                    self.core.target.fill_local(&rows)?;
                }
                live.fed(part, None);
            } else {
                let last = [(rows.len() - 1) as u32];
                let (logits, _, taps) = self.core.target.logits_local(&rows, &last, true, false)?;
                let mut taps = taps.expect("taps requested");
                let tap_w = self.draft.tap_width();
                let last_tap =
                    read_tap_row(self.core.target.runner(), &taps, rows.len() - 1, tap_w)?;
                if rows.len() > 1 {
                    D::live_ingest(self, slot, (pos0, n - 1), tokens, &mut taps, live.visual())?;
                }
                live.fed_tap(part, Some(logits), Some(last_tap));
            }
            pos0 = end;
        }
        Ok(())
    }

    /// Makes the held rows `tokens`. Returns the rows kept.
    pub fn live_set(&mut self, id: LiveId, tokens: &[u32]) -> Result<usize, Error> {
        self.live_set_visual(id, tokens, None)
    }

    /// Makes held rows `(tokens, visual)`. Returns rows kept.
    pub fn live_set_visual(
        &mut self,
        id: LiveId,
        tokens: &[u32],
        visual: Option<Arc<VisualPrompt>>,
    ) -> Result<usize, Error> {
        let visual = check_live_input(tokens, visual)?;
        let slot = id.slot();
        self.with_live(id, |r, live| {
            live.idle()?;
            if tokens.len() > r.core.max_ctx {
                return Err(Error::Live("the rows pass the context"));
            }
            let stateful = r.core.target.stateful();
            let (mut keep, mut from) = live.plan(tokens, visual.as_deref(), stateful)?;
            let held = live.tokens().len();
            let drop_one = keep < held || (keep < tokens.len() && live.tap().is_none());
            if r.draft.live_shifted() && keep > 0 && from.is_none() && drop_one {
                keep -= 1;
            }
            // A cut past the sliding window feeds every row again.
            if !live.reach(keep, r.core.slack) {
                (keep, from) = (0, None);
            }
            if keep < held {
                let slack = r.core.slack;
                let kept = r.core.kept.as_mut();
                live.cut_with_slack(&mut *r.core.target, kept, slot, (keep, from), slack)?;
                D::live_cut(r, slot, keep, live.tap().is_some());
            }
            if !live.same_visual(visual.as_deref()) {
                r.core
                    .target
                    .set_slot_visual(slot, visual.as_deref().cloned());
                live.set_visual(visual);
            }
            r.live_feed(live, slot, tokens)?;
            Ok(keep)
        })
    }

    /// The chance of each of `ids` as the next token.
    pub fn live_peek(&self, id: LiveId, ids: &[u32]) -> Result<Vec<f32>, Error> {
        self.core.live_ref(id)?.peek(ids)
    }

    /// Saves the rows held, and on stateful models their state.
    pub fn live_mark(&mut self, id: LiveId) -> Result<LiveMark, Error> {
        self.with_live(id, |r, live| live.mark(&mut *r.core.target, id.slot()))
    }

    /// Frees a mark and its snapshot.
    pub fn live_release(&mut self, id: LiveId, mark: LiveMark) -> Result<(), Error> {
        self.with_live(id, |r, live| {
            live.release(&mut *r.core.target, id.slot(), mark)
        })
    }

    /// Returns to a mark, ending any running answer first.
    pub fn live_rewind(&mut self, id: LiveId, mark: LiveMark) -> Result<(), Error> {
        self.live_cancel(id)?;
        let slot = id.slot();
        self.with_live(id, |r, live| {
            let slack = r.core.slack;
            live.rewind_with_slack(&mut *r.core.target, r.core.kept.as_mut(), slot, mark, slack)?;
            let len = live.tokens().len();
            D::live_cut(r, slot, len, live.tap().is_some());
            Ok(())
        })
    }

    /// Answers from the held rows. `request.tokens` must be empty.
    pub fn live_generate(
        &mut self,
        id: LiveId,
        mut request: Request,
        mut sink: Sink,
    ) -> Result<(), Error> {
        if request.steering != Default::default() {
            return Err(Error::Live("cannot steer a stock live sequence"));
        }
        if !(request.tokens.is_empty() && request.reads.is_empty() && request.visual.is_none()) {
            return Err(Error::Live("the request brings rows of its own"));
        }
        if bad_markers(&request) || (request.is_guided() && !self.draft.live_guided()) {
            let _ = sink(Event::Done(Reason::Guide));
            return Ok(());
        }
        request.sampling = request.sampling.seeded();
        let slot = id.slot();
        self.with_live(id, |r, live| {
            let mut logits = live.begin()?;
            let mut request = request;
            let orig = live.tokens().len();
            request.tokens = live.tokens().to_vec();
            let mut sink = Some(sink);
            if request.max_tokens == 0 {
                send_done(Some(Reason::Length), false, &mut sink);
                return Ok(());
            }
            let mut act = if request.is_guided() {
                let (guided, mut sampler, mut emitted, mut cancelled, early) =
                    sync_admit(r.core.target, true, &mut request, &mut sink, r.core.max_ctx)?;
                if early.is_some() || cancelled {
                    return Ok(());
                }
                if request.tokens.len() > orig {
                    r.live_feed(live, slot, &request.tokens)?;
                    logits = live.begin()?;
                }
                let mut guided = guided.expect("guided seq");
                let (allowed, edits) = guided.next();
                let (anchor, lp) = sampler.draw_lp_held(
                    &mut logits,
                    Some(allowed),
                    edits,
                    (&request.stop, guided.min_left()),
                    request.logprobs,
                );
                let n = request.tokens.len();
                let done = settle_guided_anchor(
                    &mut guided,
                    &request,
                    (&mut sink, &mut sampler),
                    (anchor, lp),
                    (&mut emitted, &mut cancelled),
                    (n, r.core.max_ctx, &mut r.core.hash),
                );
                if done.is_some() || cancelled {
                    return Ok(());
                }
                let hist = request.tokens.clone();
                let mut act = ActiveSeq::fresh(slot, request, sink, hist, (n, anchor), sampler);
                (act.emitted, act.cancelled, act.guided) = (emitted, cancelled, Some(guided));
                act
            } else {
                let mut sampler = D::live_sampler(r, &request);
                let (anchor, lp) = sampler.draw_lp(&mut logits, None, &[], request.logprobs);
                let (act, ended) =
                    r.core
                        .accept_prefill(slot, request, sink, sampler, (anchor, lp));
                if ended {
                    return Ok(());
                }
                act
            };
            act.live = Some(id);
            let tap = live.tap().map(<[f32]>::to_vec);
            D::live_activate(r, act, tap, live.visual())?;
            live.run();
            let counts = r.counts();
            r.core.load.set(counts, 0);
            Ok(())
        })
    }

    /// Ends a running answer now. Its `Done` goes out first.
    pub fn live_cancel(&mut self, id: LiveId) -> Result<(), Error> {
        let Some(at) = self.active.iter().position(|s| s.seq.live == Some(id)) else {
            return self.core.live_ref(id).map(drop);
        };
        D::live_pre_cancel(self, at)?;
        let mut s = self.active.swap_remove(at);
        if !s.seq.cancelled
            && let Some(cb) = &mut s.seq.sink
        {
            let _ = cb(Event::Done(Reason::Stop));
        }
        D::live_back(self, s);
        let counts = self.counts();
        self.core.load.set(counts, 0);
        Ok(())
    }

    /// Ends the sequence and frees its slot.
    pub fn live_close(&mut self, id: LiveId) {
        if self.live_cancel(id).is_err() {
            return;
        }
        let slot = id.slot();
        if self.core.live[slot as usize].take().is_some() {
            D::live_reset(self, slot);
            self.core.retire(slot, Vec::new(), None);
            let _ = self.shrink_idle();
        }
    }
}

tessera_engine_hooks::impl_live_batch!(['a, D] Round<'a, D> where D: LiveDraft<'a>);

impl<'a> LiveDraft<'a> for DFlash<'a> {
    fn tap_width(&self) -> usize {
        self.drafter.tap_width()
    }
    fn live_sampler(r: &Round<'a, Self>, request: &Request) -> Sampler {
        DFlash::sampler(r, request)
    }
    fn live_grow(r: &mut Round<'a, Self>, rows: &[Row]) -> Res<()> {
        r.ensure_pages(rows)
    }
    fn live_reset(r: &mut Round<'a, Self>, slot: u32) {
        r.draft.drafter.drop_stage(slot);
        r.draft.drafter.ttt.reset_slot(slot);
        r.draft.live_df[slot as usize] = LiveDf::default();
        r.draft.slot_floor[slot as usize] = 0;
    }
    fn live_cut(r: &mut Round<'a, Self>, slot: u32, keep: usize, has_tap: bool) {
        r.draft.drafter.drop_stage(slot);
        r.draft.drafter.ttt.reset_slot(slot);
        r.draft.slot_floor[slot as usize] = 0;
        let sw = r.draft.drafter.sliding_window();
        r.draft.live_df[slot as usize].cut(keep, has_tap, sw);
    }
    fn live_prepare(
        r: &mut Round<'a, Self>,
        slot: u32,
        (cur, n): (usize, usize),
        tokens: &[u32],
        prev_tap: Option<Vec<f32>>,
        _visual: Option<&VisualPrompt>,
    ) -> Res<()> {
        let sw = r.draft.drafter.sliding_window();
        let cfg = (r.draft.block, r.draft.draft_ctx, r.core.prefill_chunk, sw);
        let df = &mut r.draft.live_df[slot as usize];
        slide_df(df, (cur, n, prev_tap.is_some()), cfg);
        let Some(pt) = prev_tap.filter(|_| !r.core.draft_off) else {
            return Ok(());
        };
        ingest_df_slice(
            r.core.target,
            r.draft.drafter,
            df,
            (slot, tokens[cur], cur - 1, cur),
            (r.draft.block, r.draft.draft_ctx),
            TapsIn::Host(&pt),
        )
    }
    fn live_taps(r: &Round<'a, Self>, slot: u32, (_, end, _): (usize, usize, usize)) -> bool {
        let df = r.draft.live_df[slot as usize];
        !r.core.draft_off && end > df.d_base && end - df.d_base + r.draft.block <= r.draft.draft_ctx
    }
    fn live_ingest(
        r: &mut Round<'a, Self>,
        slot: u32,
        (pos0, end): (usize, usize),
        tokens: &[u32],
        taps: &mut TapsBuf,
        _visual: Option<&VisualPrompt>,
    ) -> Res<()> {
        if r.core.draft_off {
            return Ok(());
        }
        let df = &mut r.draft.live_df[slot as usize];
        let start = pos0.max(df.d_base);
        let tin = taps_slice(taps, start - pos0, end - start, r.cfg.tap_width);
        ingest_df_slice(
            r.core.target,
            r.draft.drafter,
            df,
            (slot, tokens[end], pos0, end),
            (r.draft.block, r.draft.draft_ctx),
            tin,
        )
    }
    fn live_activate(
        r: &mut Round<'a, Self>,
        act: ActiveSeq,
        tap: Option<Vec<f32>>,
        _visual: Option<&VisualPrompt>,
    ) -> Res<()> {
        let (slot, n) = (act.slot, act.start);
        let tap = tap.ok_or(Error::Live("missing live tap"))?;
        let d_base = align_df(
            &mut r.draft.live_df[slot as usize],
            n,
            r.draft.block,
            r.draft.draft_ctx,
        );
        let (taps, mut host) = (TapsBuf::Host(tap), None);
        let job = r.activate_prefill(act, d_base, (n - 1, 0, 1), &taps, &mut host)?;
        if let Some(job) = job {
            r.run_draft_jobs(vec![job], &taps, host, None)?;
        }
        Ok(())
    }
    fn live_back(r: &mut Round<'a, Self>, s: Slot<DFlashSlot>) {
        let slot = s.seq.slot;
        r.draft.drafter.drop_stage(slot);
        r.draft.drafter.ttt.reset_slot(slot);
        let pk = s.d.skip.d_ctx_pos + r.draft.block;
        r.draft.live_df[slot as usize].finish(
            s.seq.history.len(),
            s.d.d_base,
            s.d.skip.d_ctx_pos,
            pk,
        );
        let live = r.core.live[slot as usize].as_mut().expect("live sequence");
        live.end_tapped(s.seq.history, s.d.peak_rows);
    }
}

impl<'a> LiveDraft<'a> for Dfly<'a> {
    fn tap_width(&self) -> usize {
        self.drafter.tap_width()
    }
    fn live_guided(&self) -> bool {
        false
    }
    fn live_grow(r: &mut Round<'a, Self>, rows: &[Row]) -> Res<()> {
        dual_ensure_pages(&mut r.core, r.draft.drafter, rows)
    }
    fn live_reset(r: &mut Round<'a, Self>, slot: u32) {
        (r.draft.fed[slot as usize], r.draft.peak[slot as usize]) = (0, 0);
    }
    fn live_cut(r: &mut Round<'a, Self>, slot: u32, keep: usize, has_tap: bool) {
        sync_lanes(r.core.kept.as_ref(), r.draft.drafter.lanes_mut(), slot);
        let want = if has_tap {
            keep.saturating_sub(1)
        } else {
            keep
        };
        r.draft.fed[slot as usize] = r.draft.fed[slot as usize].min(want);
        if keep == 0 {
            r.draft.peak[slot as usize] = 0;
        }
    }
    fn live_prepare(
        r: &mut Round<'a, Self>,
        slot: u32,
        (cur, n): (usize, usize),
        _tokens: &[u32],
        prev_tap: Option<Vec<f32>>,
        visual: Option<&VisualPrompt>,
    ) -> Res<()> {
        let Some(pt) = prev_tap else {
            return Ok(());
        };
        if r.draft.fed[slot as usize] != cur - 1 || n > r.core.max_ctx {
            return Ok(());
        }
        if Dfly::try_slot_pages(r, slot, cur, None)? {
            let seq = DflySeq {
                slot,
                ctx_start: (cur - 1) as u32,
                ctx_len: 1,
                taps: TapsIn::Host(&pt),
                anchor_row: 0,
                anchor_pos: cur as u32,
                mrope_delta: visual_delta_of(cur, visual),
                bonus_tok: r.draft.drafter.mask_token(),
            };
            r.draft.step(r.core.target, &[seq], Wants::NONE)?;
        }
        Ok(())
    }
    fn live_taps(r: &Round<'a, Self>, slot: u32, (pos0, _, n): (usize, usize, usize)) -> bool {
        r.draft.fed[slot as usize] == pos0 && n <= r.core.max_ctx
    }
    fn live_ingest(
        r: &mut Round<'a, Self>,
        slot: u32,
        (pos0, end): (usize, usize),
        _tokens: &[u32],
        taps: &mut TapsBuf,
        visual: Option<&VisualPrompt>,
    ) -> Res<()> {
        if end <= pos0 || r.draft.fed[slot as usize] != pos0 {
            return Ok(());
        }
        let tap_w = r.cfg.tap_width;
        if Dfly::try_slot_pages(r, slot, end, Some((taps, tap_w)))? {
            let len = end - pos0;
            let seq = DflySeq {
                slot,
                ctx_start: pos0 as u32,
                ctx_len: len,
                taps: taps_slice(taps, 0, len, tap_w),
                anchor_row: len - 1,
                anchor_pos: end as u32,
                mrope_delta: visual_delta_of(end, visual),
                bonus_tok: r.draft.drafter.mask_token(),
            };
            r.draft.step(r.core.target, &[seq], Wants::NONE)?;
        }
        Ok(())
    }
    fn live_activate(
        r: &mut Round<'a, Self>,
        act: ActiveSeq,
        tap: Option<Vec<f32>>,
        visual: Option<&VisualPrompt>,
    ) -> Res<()> {
        let n = act.start;
        let (mut taps, mut host) = (
            TapsBuf::Host(tap.ok_or(Error::Live("missing live tap"))?),
            None,
        );
        let delta = visual_delta_of(n, visual);
        let job = Dfly::activate(r, act, delta, (n - 1, 0, 1), &taps, &mut host)?;
        if let Some(job) = job {
            Dfly::draft(r, vec![job], &mut taps, host)?;
        }
        Ok(())
    }
    fn live_back(r: &mut Round<'a, Self>, s: Slot<DflySlot>) {
        let slot = s.seq.slot;
        let peak = r.draft.peak[slot as usize];
        let live = r.core.live[slot as usize].as_mut().expect("live sequence");
        live.end_tapped(s.seq.history, peak);
    }
}
