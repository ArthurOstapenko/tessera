//! Live sequence hooks for the DFlash and DFly batches.

use crate::dflash::{DFlash, DFlashRound, DFlashSlot};
use crate::dfly::{Dfly, DflySlot};
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Error, LiveDf, Request, Row, TapsBuf, TapsIn, VisualPrompt};
use tessera_lower::Wants;
use tessera_speculate::LiveDraft;
use tessera_speculate::round::{
    ActiveSeq, Res, Round, RoundDraft, Slot, align_df, dual_ensure_pages, ingest_df_slice,
    slide_df, sync_lanes,
};
use tessera_speculate_core::adaptive::taps_slice;
use tessera_speculate_core::dfly::DflySeq;

/// Computes M-RoPE position delta at `len` for `visual`.
fn visual_delta_of(len: usize, visual: Option<&VisualPrompt>) -> i32 {
    let p_len = len as u32;
    visual.map_or(0, |v| v.mrope_at(p_len)[0] as i32 - p_len as i32)
}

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
    fn live_plain_fill(r: &Round<'a, Self>) -> bool {
        r.draft.drafter.sliding_window().is_some()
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
