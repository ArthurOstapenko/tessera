//! Shared SPMD speculative entry macro and re-exports.

pub(crate) use crate::solo::{FNV_SEED, fnv_u32, span};
use crate::solo::{Prefilled, SoloDraft, SoloKept, SpecReq, run_solo, solo_max_ctx};
use crate::spec_len::SpecStats;
use crate::spec_len::{DFlashState, DFlashTiming, SkipEvent, SpecLen};
use crate::suffix::{DFlashSuffix, MtpPolicy};
use std::time::Instant;
use tessera_engine_hooks::{Error, Event, GumbelKey, Hooks, Request, TapsBuf};
use tessera_lower::Slot;
use tessera_run::Error as RunError;
use tessera_speculate_draft::Drafter;

macro_rules! spec_entry {
    (
        $ty:ty,
        $policy:ty,
        $field:ident $(=> $setter:ident)? $(, gumbel = $gumbel:ident)?,
        |$this:ident, $target:ident, $req:ident, $p:ident, $emit:ident| $body:expr
    ) => {
        impl<'a> $ty {
            $(
                /// Configures adaptive or truncated draft length selection.
                pub fn $setter(mut self, $field: $policy) -> Self {
                    self.$field = $field;
                    self
                }
            )?

            /// Sets the maximum prompt rows per prefill step.
            pub fn with_prefill_chunk(mut self, rows: usize) -> Self {
                self.prefill_chunk = Some(rows.max(1));
                self
            }

            /// Starts or flushes dynamic profiling on the target engine.
            pub fn settle(&mut self) -> Result<(), tessera_engine_hooks::Error> {
                self.target.settle()
            }

            /// Follows rank 0's speculative requests until dismissed.
            pub fn follow(&mut self) -> Result<(), tessera_engine_hooks::Error> {
                let $this = self;
                $crate::solo::follow_loop(
                    $this.target,
                    <$policy>::decode,
                    |$target, $req, $p| {
                        let $emit: &mut dyn FnMut(tessera_engine_hooks::Event) -> bool =
                            &mut |_| true;
                        $body?;
                        Ok(())
                    },
                )
            }

            /// Greedy speculative decoding matching target output token-for-token.
            pub fn generate(
                &mut self,
                request: tessera_engine_hooks::Request,
                emit: &mut dyn FnMut(tessera_engine_hooks::Event) -> bool,
            ) -> Result<$crate::SpecStats, tessera_engine_hooks::Error> {
                let $this = self;
                let $p = $this.$field.fresh();
                #[allow(unused_mut, unused_assignments)]
                let mut gumbel = false;
                $(gumbel = $this.$gumbel;)?
                let mut $req = $crate::solo::SpecReq {
                    request,
                    chunk: $this.prefill_chunk,
                    gumbel,
                };
                $this.target.settle()?;
                if !$crate::solo::start_req($this.target, &mut $req, emit, |w| $p.encode(w))? {
                    $this.target.settle()?;
                    return Ok($crate::SpecStats::default());
                }
                let _guard = tessera_engine_settings::metrics::enter_request(
                    $req.request.tokens.len(),
                    $this.target.rank().is_none_or(|r| r == 0),
                );
                let ($target, $emit) = (&mut *$this.target, emit);
                let stats = $body;
                $target.clear_slot_visual_local(0);
                $target.settle()?;
                stats
            }
        }
    };
}
pub(crate) use spec_entry;

/// Request context for DFlash skip-drafting, suffix matching, and timing.
struct DFlashCtx<'a> {
    dr: &'a mut Drafter,
    pol: Option<MtpPolicy>,
    dims: [usize; 6],
    overlap: bool,
    timing: DFlashTiming,
    last_anchor: Option<u32>,
    kept: Option<&'a mut SoloKept>,
}

impl<'a> DFlashCtx<'a> {
    fn new(
        t: &dyn Hooks,
        dr: &'a mut Drafter,
        policy: &SpecLen,
        req: &Request,
        chunk: Option<usize>,
        (pol, overlap): (MtpPolicy, bool),
        kept: Option<&'a mut SoloKept>,
    ) -> Self {
        let skip = kept.as_ref().map_or(0, |k| k.skip);
        let drop = dr
            .sliding_window()
            .map_or(skip, |w| req.tokens.len().saturating_sub(w).max(skip));
        let mapped = solo_max_ctx(t);
        let max_rows = chunk
            .unwrap_or(tessera_engine_settings::FAST_MAX_ROWS)
            .min(mapped);
        let dims = [
            dr.block(),
            dr.tap_width(),
            mapped,
            dr.context(),
            drop,
            max_rows,
        ];
        Self {
            dr,
            pol: Some(pol),
            dims,
            overlap,
            timing: DFlashTiming::new(t.rank(), req.guide.is_some(), policy),
            last_anchor: None,
            kept,
        }
    }

    fn flush_once(
        t: &dyn Hooks,
        dr: &mut Drafter,
        st: &mut DFlashState,
        tap_w: usize,
        (anchor, d_start): (u32, usize),
        w: tessera_lower::Wants,
    ) -> Result<(Vec<Slot>, usize), Error> {
        let ctx_pos = st.taps.ctx_pos();
        let flushed = st
            .taps
            .prepare_flush(dr.runner_mut(), t.runner(), tap_w, d_start)?;
        dr.note_stage(st.taps.take_stats());
        let taps_in = st.taps.flush_in(tap_w)?;
        let out = match dr.run_taps(0, anchor, d_start, ctx_pos, taps_in, w) {
            Ok(out) => out,
            Err(Error::Run(RunError::OverBudget { .. })) if st.taps.is_device_staged() => {
                st.taps.spill_host(dr.runner_mut(), tap_w)?;
                dr.note_stage(st.taps.take_stats());
                let host_in = st.taps.flush_in(tap_w)?;
                dr.run_taps(0, anchor, d_start, ctx_pos, host_in, w)?
            }
            Err(e) => return Err(e),
        };
        st.taps.finish_flush(dr.runner_mut(), d_start);
        Ok((out, flushed))
    }
}

impl SoloDraft for DFlashCtx<'_> {
    type State = DFlashSuffix;

    fn prep_overlap(
        &mut self,
        st: &DFlashSuffix,
        start: usize,
        n_rows: usize,
    ) -> Result<bool, Error> {
        if !self.overlap {
            return Ok(false);
        }
        let [block, _, _, d_ctx, drop, _] = self.dims;
        let Some(d_start) = start.checked_sub(drop) else {
            return Ok(false);
        };
        if st.state.taps.ctx_pos() != d_start
            || n_rows == 0
            || n_rows > block
            || d_start + block > d_ctx
        {
            return Ok(false);
        }
        self.dr.prepare_ctx_pre(0, d_start, n_rows)
    }

    fn on_taps(&mut self, addr: u64) -> Result<(), Error> {
        self.dr.queue_ctx_pre(addr)
    }

    fn kept(&mut self) -> Option<&mut SoloKept> {
        self.kept.as_deref_mut()
    }

    fn on_chunk(
        &mut self,
        _: &mut dyn Hooks,
        pos: usize,
        p: &[u32],
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        let [block, tap_w, _, d_ctx, drop, _] = self.dims;
        let end = pos + len;
        if end > drop && (p.len() - drop) + block <= d_ctx {
            let skip = drop.saturating_sub(pos);
            self.dr.ingest_prefill_taps(
                0,
                p[end],
                end - drop,
                pos + skip - drop,
                taps.as_in_from(skip, tap_w),
            )?;
        }
        Ok(())
    }

    fn init(&mut self, _: &mut dyn Hooks, at: Prefilled<'_>) -> Result<DFlashSuffix, Error> {
        let pos = at.pos;
        let pol = self.pol.take().expect("init runs once per request");
        let skip = self.dims[4].saturating_sub(pos);
        Ok(DFlashSuffix::new(
            pos + skip - self.dims[4],
            skip,
            at.taps,
            pol,
            at.prompt,
            at.anchor,
            self.dr.stage_cap(),
        ))
    }

    fn draft(
        &mut self,
        t: &mut dyn Hooks,
        st: &mut DFlashSuffix,
        (start, anchor, rem): (usize, u32, usize),
        gkey: Option<GumbelKey>,
    ) -> Result<Option<Vec<u32>>, Error> {
        let dr = &mut *self.dr;
        let [block, tap_w, max_ctx, d_ctx, drop, max_rows] = self.dims;
        let (d_start, w) = (start - drop, dr.draft_wants_beam(gkey.is_none()));
        let fits = start + block <= max_ctx && d_start + block <= d_ctx;
        if rem == 0 {
            if d_start > st.state.taps.ctx_pos() && fits {
                let w0 = dr.draft_wants();
                let _ = Self::flush_once(t, dr, &mut st.state, tap_w, (anchor, d_start), w0)?;
            } else {
                dr.drain_overlap()?;
                if !fits {
                    st.state.taps.clear(dr.runner_mut());
                }
            }
            st.state.last_lp = None;
            st.state.skip.step(SkipEvent::Hold);
            dr.ttt.clear_cached([0]);
            self.last_anchor = None;
            return Ok(None);
        }
        let room = rem.saturating_sub(1).min(max_ctx.saturating_sub(start + 1));
        let slim = room
            .min(t.exact_tail_slack())
            .min(max_rows.saturating_sub(1));
        let bypassed = st.try_bypass(dr.runner_mut(), t.runner(), tap_w, fits, rem, slim)?;
        dr.note_stage(st.state.taps.take_stats());
        if bypassed.is_some() {
            dr.drain_overlap()?;
            dr.ttt.clear_cached([0]);
            self.last_anchor = None;
            return Ok(bypassed);
        }
        let max_k = if gkey.is_none() {
            dr.max_draft_k(false).min(st.state.spec.max_k())
        } else {
            dr.draft_k()
        };
        let avail = max_k.min(room);
        let ready = st
            .state
            .prepare_draft(dr.runner_mut(), t.runner(), tap_w, fits, rem, avail)?;
        dr.note_stage(st.state.taps.take_stats());
        if ready.is_none() {
            dr.drain_overlap()?;
            dr.ttt.clear_cached([0]);
            self.last_anchor = None;
            return Ok(None);
        }
        let t0 = Instant::now();
        let (out, flushed) = if d_start == st.state.taps.ctx_pos() {
            (dr.run_cached_query(0, anchor, d_start, w)?, 0)
        } else {
            Self::flush_once(t, dr, &mut st.state, tap_w, (anchor, d_start), w)?
        };
        let (mut drafts, mut lp) = dr
            .read_draft_coupled(&out, &[gkey])?
            .pop()
            .expect("one draft");
        if dr.beam_enabled() && gkey.is_none() {
            let top1 = dr.read_beam_top1(&out)?;
            let tree = dr.beam_expand(0, d_start, anchor, &drafts, lp.as_deref(), &top1, avail)?;
            (drafts, lp) = (tree.best_linear, tree.best_lps);
        }
        if flushed <= block {
            self.timing
                .observe_draft(&mut st.state.spec, t0.elapsed().as_secs_f64() * 1e3);
        }
        let picked = st.finish_draft(drafts, lp, avail, slim);
        if picked.is_none() {
            dr.ttt.clear_cached([0]);
            self.last_anchor = None;
        } else {
            self.last_anchor = Some(anchor);
        }
        Ok(picked)
    }

    fn advance(
        &mut self,
        t: &mut dyn Hooks,
        st: &mut DFlashSuffix,
        (start, (sn, sa), commit, v_ms): (usize, (usize, usize), usize, f64),
        (post, taps): (&[u32], TapsBuf),
        stats: &mut SpecStats,
        vl: Option<(&[f32], usize)>,
    ) -> Result<(), Error> {
        let dr = &mut *self.dr;
        let [block, tap_w, max_ctx, d_ctx, drop, _] = self.dims;
        let (anchor, df_k) = (self.last_anchor.take(), st.suffix.draft_k(sn));
        let slice = &post[..commit.min(post.len())];
        ttt_observe_solo(&mut dr.ttt, t, 0, anchor, slice, df_k, vl)?;
        let next = start + commit;
        let max_k = dr.max_draft_k(false).min(st.state.spec.max_k());
        let avail = max_k.min(max_ctx.saturating_sub(next + 1));
        let fits = next + block <= max_ctx && next.saturating_sub(drop) + block <= d_ctx;
        let block_taps = if dr.take_overlap_launched() {
            let d_end = next.saturating_sub(drop);
            dr.tap_rows += commit as u64;
            dr.max_tap_end = dr.max_tap_end.max(d_end);
            Err(d_end)
        } else {
            Ok(taps)
        };
        st.advance(
            t,
            dr.runner_mut(),
            &self.timing,
            (tap_w, avail, fits),
            (sn, sa, commit, v_ms),
            post,
            block_taps,
            stats,
        )?;
        dr.note_stage(st.state.taps.take_stats());
        Ok(())
    }
}

pub(crate) fn drop_all_stages(dr: &mut Drafter) {
    for slot in 0..dr.slots() as u32 {
        dr.drop_stage(slot);
    }
}

pub(crate) fn run_dflash_req(
    target: &mut dyn Hooks,
    drafter: &mut Drafter,
    policy: &mut SpecLen,
    req: SpecReq,
    (mut pol, overlap): (MtpPolicy, bool),
    mut kept: Option<&mut SoloKept>,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    pol.suffix = pol
        .suffix
        .when(req.request.guide.is_none() && req.request.min_tokens == 0);
    drop_all_stages(drafter);
    let _ = drafter.drain_overlap();
    drafter.ttt.reset_slot(0);
    if let Some(k) = kept.as_deref_mut()
        && k.admit(target, &req.request)? > 0
    {
        let _ = emit(Event::Kept(k.skip));
    }
    let mut ctx = DFlashCtx::new(
        target,
        drafter,
        policy,
        &req.request,
        req.chunk,
        (pol, overlap),
        kept,
    );
    let res = run_solo(target, &mut ctx, req, emit);
    if let Some(k) = ctx.kept.take() {
        k.retire(target, res.is_ok());
    }
    let timing = ctx.timing;
    let _ = drafter.drain_overlap();
    drop_all_stages(drafter);
    drafter.ttt.reset_slot(0);
    let stats = res?;
    timing.finish(policy);
    Ok(stats)
}

/// Observes one solo verify round and broadcasts rank-0 delta.
pub(crate) fn ttt_observe_solo(
    ttt: &mut tessera_models::dflash_ttt::TttState,
    t: &mut dyn Hooks,
    slot: u32,
    anchor: Option<u32>,
    post: &[u32],
    draft_k: usize,
    vl: Option<(&[f32], usize)>,
) -> Result<(), Error> {
    if !ttt.active() || draft_k == 0 || !ttt.observe(slot, anchor, post, draft_k, vl) {
        return Ok(());
    }
    match t.rank() {
        None => ttt.flush_local(slot),
        Some(0) => {
            let wire = ttt.flush_lead(slot);
            let _ = t.told(&wire)?;
        }
        Some(_) => {
            let mine = t.take_held().map_or_else(Vec::new, |p| p.to_bytes());
            let Some(told) = t.told(&mine)? else {
                return Err(RunError::OutputsDisagree.into());
            };
            if !ttt.apply_solo(&told) {
                return Err(RunError::OutputsDisagree.into());
            }
        }
    }
    Ok(())
}
