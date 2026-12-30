//! Hy4-flash DFly2 speculative decoding over a tapped target.

use crate::SpecStats;
use crate::solo::{Prefilled, SoloDraft, SpecReq, run_solo};
use crate::spec_len::{CostModel, SpecLen};
use crate::spec_loop::{check_solo_init, spec_entry};
use crate::suffix::MtpPolicy;
use std::time::Instant;
use tessera_engine_hooks::{Error, Event, GumbelKey, Hooks, TapsBuf};
use tessera_lower::Wants;
use tessera_speculate_core::dfly::DflySeq;
use tessera_speculate_core::follow::{check_solo_pair, solo_max_ctx, solo_target_unmanaged};
use tessera_speculate_draft::{DflyDrafter, PagedPool, SoloPool, warm_solo_ple};

/// Built-in Hy4-flash DFly2 speculative decoding over a tapped target.
pub struct DflySpeculate<'a> {
    target: &'a mut dyn Hooks,
    drafter: &'a mut DflyDrafter,
    boot_spec: SpecLen,
    policy: MtpPolicy,
    prefill_chunk: Option<usize>,
}

impl<'a> DflySpeculate<'a> {
    /// Pairs a tapped Hy4-flash target with its built-in DFly2 drafter.
    pub fn new(target: &'a mut dyn Hooks, drafter: &'a mut DflyDrafter) -> Result<Self, Error> {
        check_solo_init(
            target,
            drafter.tap_width(),
            (None, Some(drafter.draft_k()), false),
            drafter.solo_unmanaged(),
        )?;
        let cost = if drafter.has_conf() {
            CostModel::dflash()
        } else {
            CostModel::mtp()
        };
        let spec = SpecLen::fixed(drafter.draft_k())
            .with_cost(cost)
            .with_block_draft();
        Ok(Self {
            target,
            drafter,
            boot_spec: spec.clone(),
            policy: MtpPolicy::new(spec),
            prefill_chunk: None,
        })
    }
}

/// Max tokens past a boundary before the drafter ring wraps.
pub fn dfly_ring_slack(drafter: &DflyDrafter) -> usize {
    let core = &drafter.core;
    tessera_lower::sliding_ring_slack_with(&core.graph, &core.device.knobs)
}

spec_entry!(
    DflySpeculate<'a>,
    MtpPolicy,
    policy,
    boot = boot_spec,
    |s, target, req, pol, emit| run_dfly(target, s.drafter, req, pol, emit)
);

struct DflyState {
    pending_start: u32,
    pending_len: usize,
    pending_taps: TapsBuf,
    mrope_delta: i32,
    spec: SpecLen,
    last_lp: Option<Vec<f32>>,
}

struct DflySolo<'a> {
    d: &'a mut DflyDrafter,
    max_ctx: usize,
    mrope_delta: i32,
    wants: Wants,
    spec: Option<SpecLen>,
    draft_off: bool,
    ring_window: Option<usize>,
    pool: Option<SoloPool>,
}

impl DflySolo<'_> {
    fn ensure_draft(&mut self, target: &mut dyn Hooks, need: usize) -> Result<bool, Error> {
        SoloPool::ensure_capped(&mut self.pool, target, self.d, &mut self.max_ctx, need)
    }
}

fn run_dfly(
    target: &mut dyn Hooks,
    drafter: &mut DflyDrafter,
    mut req: SpecReq,
    pol: MtpPolicy,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    req.residual = pol.residual;
    let (lim, bad) = (solo_max_ctx(target), solo_target_unmanaged(target));
    let max_ctx = drafter.map_solo_cap(target, lim, bad)?;
    check_solo_pair(
        target,
        drafter.tap_width(),
        None,
        Some(drafter.draft_k()),
        false,
    )?;
    let p_len = req.request.tokens.len() as u32;
    let visual = target.take_slot_visual_local(0);
    let mrope_delta = visual
        .as_ref()
        .map_or(0, |v| v.mrope_at(p_len)[0] as i32 - p_len as i32);
    target.set_slot_visual_local(0, visual);
    let wants = drafter.draft_wants();
    let ring_window = drafter.ring_window();
    let mut solo = DflySolo {
        d: drafter,
        max_ctx,
        mrope_delta,
        wants,
        spec: Some(pol.spec),
        draft_off: pol.draft_off,
        ring_window,
        pool: None,
    };
    run_solo(target, &mut solo, req, emit)
}

impl SoloDraft for DflySolo<'_> {
    type State = DflyState;

    fn needs_chunk_taps(&self, pos: usize, len: usize, prompt_len: usize) -> bool {
        if self.draft_off || prompt_len > self.max_ctx || pos + len + self.d.block() > self.max_ctx
        {
            return false;
        }
        self.ring_window
            .is_none_or(|w| pos + len > prompt_len.saturating_sub(w))
    }

    fn yoco_tail(&self, target: &dyn Hooks, prompt_len: usize, need_taps: bool) -> usize {
        let tail = target.yoco_tail();
        if tail == 0 {
            return 0;
        }
        if !need_taps || self.draft_off || prompt_len > self.max_ctx {
            return tail;
        }
        let Some(w) = self.ring_window else {
            return 0;
        };
        tail.max(w.min(prompt_len).saturating_add(target.yoco_tap_back()))
    }

    fn solo_pool(&mut self) -> Option<(&mut dyn PagedPool, &mut Option<SoloPool>, &mut usize)> {
        Some((self.d, &mut self.pool, &mut self.max_ctx))
    }

    fn on_chunk(
        &mut self,
        t: &mut dyn Hooks,
        pos: usize,
        prompt: &[u32],
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        let end = pos + len;
        let need = end + self.d.block();
        if prompt.len() <= self.max_ctx
            && len > 0
            && need <= self.max_ctx
            && self.ensure_draft(t, need)?
        {
            let d = &mut *self.d;
            let seq = DflySeq {
                slot: 0,
                ctx_start: pos as u32,
                ctx_len: len,
                taps: taps.as_in(),
                anchor_row: len - 1,
                anchor_pos: end as u32,
                mrope_delta: self.mrope_delta,
                bonus_tok: d.mask_token,
            };
            d.step_batch_synced(t, &[seq], Wants::NONE, true)?;
        }
        Ok(())
    }

    fn init(&mut self, _: &mut dyn Hooks, at: Prefilled<'_>) -> Result<DflyState, Error> {
        Ok(DflyState {
            pending_start: at.pos as u32,
            pending_len: at.prompt.len() - at.pos,
            pending_taps: at.taps,
            mrope_delta: self.mrope_delta,
            spec: self.spec.take().expect("init runs once per request"),
            last_lp: None,
        })
    }

    fn draft(
        &mut self,
        t: &mut dyn Hooks,
        st: &mut DflyState,
        (start, bonus_tok, rem): (usize, u32, usize),
        _: Option<GumbelKey>,
    ) -> Result<Option<Vec<u32>>, Error> {
        if self.draft_off {
            st.last_lp = None;
            return Ok(None);
        }
        let need = start + self.d.block();
        if rem == 0 {
            let end = (st.pending_start as usize + st.pending_len).max(need);
            if st.pending_len > 0 && end <= self.max_ctx && self.ensure_draft(t, end)? {
                let d = &mut *self.d;
                let seq = DflySeq {
                    slot: 0,
                    ctx_start: st.pending_start,
                    ctx_len: st.pending_len,
                    taps: st.pending_taps.as_in(),
                    anchor_row: st.pending_len - 1,
                    anchor_pos: start as u32,
                    mrope_delta: st.mrope_delta,
                    bonus_tok: d.mask_token,
                };
                d.step_batch_synced(t, &[seq], Wants::NONE, true)?;
            }
            st.last_lp = None;
            return Ok(None);
        }
        let max_ctx = self.max_ctx;
        let avail = self
            .d
            .draft_k()
            .min(st.spec.max_k())
            .min(rem.saturating_sub(1))
            .min(max_ctx.saturating_sub(start + 1));
        if avail == 0 || need > max_ctx || !self.ensure_draft(t, need)? {
            st.last_lp = None;
            return Ok(None);
        }
        let d = &mut *self.d;
        let seq = DflySeq {
            slot: 0,
            ctx_start: st.pending_start,
            ctx_len: st.pending_len,
            taps: st.pending_taps.as_in(),
            anchor_row: st.pending_len - 1,
            anchor_pos: start as u32,
            mrope_delta: st.mrope_delta,
            bonus_tok,
        };
        let t0 = Instant::now();
        let (mut ids, lps) = d
            .step_batch_synced(t, &[seq], self.wants, true)?
            .pop()
            .unwrap_or_default();
        let draft_ms = t0.elapsed().as_secs_f64() * 1e3;
        if crate::is_lead(t) {
            SpecStats::record_draft_ms(draft_ms);
        }
        if t.rank().is_none() {
            st.spec.observe_draft(draft_ms);
        }
        let k = st.spec.choose(lps.as_deref(), avail, ids.len());
        st.last_lp = lps;
        ids.truncate(k);
        warm_solo_ple(t, 0, start, bonus_tok, &ids);
        Ok(Some(ids))
    }

    fn advance(
        &mut self,
        t: &mut dyn Hooks,
        st: &mut DflyState,
        (start, (spec_n, spec_acc), commit, verify_ms): (usize, (usize, usize), usize, f64),
        (_, taps): (&[u32], TapsBuf),
        _: &mut SpecStats,
        _: Option<(&[f32], usize)>,
    ) -> Result<(), Error> {
        if t.rank().is_none() && verify_ms > 0.0 {
            st.spec.observe_verify(spec_n + 1, verify_ms);
        }
        if spec_n > 0 {
            st.spec.observe(spec_n, spec_acc, st.last_lp.as_deref());
        }
        st.last_lp = None;
        st.pending_start = start as u32;
        st.pending_len = commit;
        st.pending_taps = taps;
        Ok(())
    }
}
