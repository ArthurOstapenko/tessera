//! Shared SPMD speculative entry macro and re-exports.

use crate::spec_len::{DFlashState, DFlashTiming, DraftAction, SpecLen};
use crate::speculate::{Drafter, SpecStats};
use std::time::Instant;
use tessera_engine_comm::Transport;
use tessera_engine_hooks::{
    Error, Event, GumbelKey, Hooks, PleRowFormat, PleStore, Request, TapsBuf,
};
use tessera_graph::{Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::{Device, Slot};
use tessera_run::{Error as RunError, Run};
pub(crate) use tessera_speculate_core::dfly::DflyCopy as D2dCopy;
pub(crate) use tessera_speculate_core::spec_wire::{
    FNV_SEED, PleRound, SharedSum, SharedTransport, SpecReq, fill_d2d, fnv_u32, follow_loop,
    ple_all_cached, ple_mark_cached, ple_round, ple_shape, round_ple, run_speculate_overlap, span,
    start_req, validate_ple,
};

/// Shared SPMD speculative decode loop for drafters without tap overlap.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_speculate<D, S>(
    target: &mut dyn Hooks,
    drafter: &mut D,
    spec_req: SpecReq,
    emit: &mut dyn FnMut(Event) -> bool,
    on_chunk: impl FnMut(&mut dyn Hooks, &mut D, usize, &[u32], usize, TapsBuf) -> Result<(), Error>,
    init: impl FnOnce(&mut dyn Hooks, &mut D, usize, &[u32], u32, TapsBuf) -> Result<S, Error>,
    mut draft: impl FnMut(
        &mut dyn Hooks,
        &mut D,
        &mut S,
        usize,
        u32,
        usize,
    ) -> Result<Option<Vec<u32>>, Error>,
    mut advance: impl FnMut(
        &mut dyn Hooks,
        &mut D,
        &mut S,
        usize,
        (usize, usize),
        usize,
        &[u32],
        TapsBuf,
        &mut SpecStats,
    ) -> Result<(), Error>,
) -> Result<SpecStats, Error> {
    run_speculate_overlap(
        target,
        drafter,
        spec_req,
        emit,
        (
            on_chunk,
            init,
            |t, d, s, (st, a, r), _| draft(t, d, s, st, a, r),
            |t, d, s, (st, acc, c, _), p, tp, ss, _| advance(t, d, s, st, acc, c, p, tp, ss),
        ),
        (|_, _, _, _, _| Ok(false), |_, _| Ok(())),
    )
}

/// Verifies TP ranks agree on PLE, TTT, and beam modes.
pub(crate) fn agree_ple_mode(
    comm: Option<&mut Box<dyn Transport>>,
    has_ple: bool,
    ttt_tag: [u8; 8],
    beam_tag: [u8; 8],
) -> Result<(), Error> {
    let Some(comm) = comm else {
        return Ok(());
    };
    let mut mine = [0u8; 17];
    mine[0] = u8::from(has_ple);
    mine[1..9].copy_from_slice(&ttt_tag);
    mine[9..17].copy_from_slice(&beam_tag);
    let votes = comm.exchange(&mine).map_err(RunError::from)?;
    votes
        .iter()
        .all(|v| v.as_slice() == mine)
        .then_some(())
        .ok_or_else(|| RunError::OutputsDisagree.into())
}

/// Coordinates host PLE lookup success and cache size on misses.
fn agree_ple(
    comm: Option<&mut Box<dyn Transport>>,
    cache_len: usize,
    res: Result<Tensor, Error>,
) -> Result<Tensor, Error> {
    let Some(comm) = comm else {
        return res;
    };
    let mut msg = [0u8; 9];
    msg[0] = u8::from(res.is_ok());
    msg[1..].copy_from_slice(&(cache_len as u64).to_le_bytes());
    let votes = comm.exchange(&msg).map_err(RunError::from)?;
    let same = votes
        .iter()
        .all(|v| v.len() == 9 && v[0] == 1 && v[1..] == msg[1..]);
    if same && cache_len > 0 {
        res
    } else {
        Err(res
            .err()
            .unwrap_or_else(|| RunError::OutputsDisagree.into()))
    }
}

/// Host `Role::Ple` state attached to a `Drafter`.
pub(crate) struct PleState {
    shape: Option<(usize, usize)>,
    round: PleRound,
    store: Option<PleStore>,
    tags: Vec<u64>,
    seen: Vec<u32>,
    epoch: u32,
}

impl PleState {
    pub(crate) fn new(graph: &Graph, device: &Device) -> Result<Self, Error> {
        Ok(Self {
            shape: ple_shape(graph)?,
            round: ple_round(device),
            store: None,
            tags: Vec::new(),
            seen: Vec::new(),
            epoch: 0,
        })
    }

    pub(crate) fn active(&self) -> bool {
        self.shape.is_some()
    }

    pub(crate) fn attach(&mut self, mut store: PleStore, ranked: bool) -> Result<(), Error> {
        validate_ple(self.shape, ranked && self.store.is_some(), &mut store)?;
        self.tags.clear();
        self.seen.clear();
        self.epoch = 0;
        self.store = Some(store);
        Ok(())
    }

    pub(crate) fn fill(
        &mut self,
        comm: Option<&mut Box<dyn Transport>>,
        tokens: &[u32],
        filled: usize,
    ) -> Result<Option<Tensor>, Error> {
        let Some((vocab, _)) = self.shape else {
            return Ok(None);
        };
        let warm = comm.is_some() && ple_all_cached(&self.tags, vocab, tokens);
        let (cache_len, res) = match self.store.as_mut() {
            Some(store) => {
                let fmt = store.direct_spec().map_or(PleRowFormat::F32, |(_, _, f)| f);
                let len = store.cache_len();
                let out = store
                    .fill_tokens(tokens, filled)
                    .map(|t| round_ple(t, fmt, self.round))
                    .map_err(Error::from);
                (len, out)
            }
            None => (
                0,
                Err(Error::Port {
                    entry: 0,
                    role: Role::Ple,
                }),
            ),
        };
        if warm {
            return res.map(Some);
        }
        let has_comm = comm.is_some();
        let out = match agree_ple(comm, cache_len, res) {
            Ok(t) => t,
            Err(e) => {
                self.tags.clear();
                return Err(e);
            }
        };
        if has_comm {
            ple_mark_cached(
                &mut self.tags,
                &mut self.seen,
                &mut self.epoch,
                cache_len,
                vocab,
                tokens,
            );
        }
        Ok(Some(out))
    }
}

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
                $crate::spec_loop::follow_loop(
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
                let mut $req = $crate::spec_loop::SpecReq {
                    request,
                    chunk: $this.prefill_chunk,
                    gumbel,
                };
                $this.target.settle()?;
                if !$crate::spec_loop::start_req($this.target, &mut $req, emit, |w| $p.encode(w))? {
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

/// Request context for DFlash skip-drafting and split timing.
pub(crate) struct DFlashCtx {
    dims: [usize; 5],
    overlap: bool,
    pub(crate) timing: DFlashTiming,
    last_anchor: std::cell::Cell<Option<u32>>,
}

impl DFlashCtx {
    pub(crate) fn new(
        t: &dyn Hooks,
        dr: &Drafter,
        policy: &SpecLen,
        req: &Request,
        overlap: bool,
    ) -> Self {
        let drop = dr
            .sliding_window()
            .map_or(0, |w| req.tokens.len().saturating_sub(w));
        let dims = [dr.block(), dr.tap_width(), t.context(), dr.context(), drop];
        Self {
            dims,
            overlap,
            timing: DFlashTiming::new(t.rank(), req.guide.is_some(), policy),
            last_anchor: std::cell::Cell::new(None),
        }
    }

    fn prep_overlap(
        &self,
        dr: &mut Drafter,
        st: &DFlashState,
        start: usize,
        n_rows: usize,
    ) -> Result<bool, Error> {
        if !self.overlap {
            return Ok(false);
        }
        let [block, _, _, d_ctx, drop] = self.dims;
        let Some(d_start) = start.checked_sub(drop) else {
            return Ok(false);
        };
        if st.taps.ctx_pos() != d_start || n_rows == 0 || n_rows > block || d_start + block > d_ctx
        {
            return Ok(false);
        }
        dr.prepare_ctx_pre(0, d_start, n_rows)
    }

    fn on_chunk(
        &self,
        dr: &mut Drafter,
        (pos, len): (usize, usize),
        p: &[u32],
        taps: TapsBuf,
    ) -> Result<(), Error> {
        let [block, tap_w, _, d_ctx, drop] = self.dims;
        let end = pos + len;
        if end > drop && (p.len() - drop) + block <= d_ctx {
            let skip = drop.saturating_sub(pos);
            dr.ingest_prefill_taps(
                0,
                p[end],
                end - drop,
                pos + skip - drop,
                taps.as_in_from(skip, tap_w),
            )?;
        }
        Ok(())
    }

    fn init(&self, pos: usize, taps: TapsBuf, spec: SpecLen, cap: usize) -> DFlashState {
        let skip = self.dims[4].saturating_sub(pos);
        DFlashState::new(pos + skip - self.dims[4], skip, taps, spec, cap)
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

    pub(crate) fn draft(
        &self,
        t: &dyn Hooks,
        dr: &mut Drafter,
        st: &mut DFlashState,
        (start, anchor, rem): (usize, u32, usize),
        gkey: Option<GumbelKey>,
    ) -> Result<Option<Vec<u32>>, Error> {
        let [block, tap_w, max_ctx, d_ctx, drop] = self.dims;
        let (d_start, w) = (start - drop, dr.draft_wants_beam(gkey.is_none()));
        let fits = start + block <= max_ctx && d_start + block <= d_ctx;
        if rem == 0 {
            if d_start > st.taps.ctx_pos() && fits {
                let _ = Self::flush_once(t, dr, st, tap_w, (anchor, d_start), dr.draft_wants())?;
            } else {
                dr.drain_overlap()?;
                if !fits {
                    st.taps.clear(dr.runner_mut());
                }
            }
            (st.last_lp, st.last_action) = (None, DraftAction::Skip);
            dr.ttt.clear_cached([0]);
            self.last_anchor.set(None);
            return Ok(None);
        }
        let max_k = if gkey.is_none() {
            dr.max_draft_k(false).min(st.spec.max_k())
        } else {
            dr.draft_k()
        };
        let avail = max_k
            .min(rem.saturating_sub(1))
            .min(max_ctx.saturating_sub(start + 1));
        let ready = st.prepare_draft(dr.runner_mut(), t.runner(), tap_w, fits, rem, avail)?;
        dr.note_stage(st.taps.take_stats());
        if ready.is_none() {
            dr.drain_overlap()?;
            dr.ttt.clear_cached([0]);
            self.last_anchor.set(None);
            return Ok(None);
        }
        let t0 = Instant::now();
        let (out, flushed) = if d_start == st.taps.ctx_pos() {
            (dr.run_cached_query(0, anchor, d_start, w)?, 0)
        } else {
            Self::flush_once(t, dr, st, tap_w, (anchor, d_start), w)?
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
                .observe_draft(&mut st.spec, t0.elapsed().as_secs_f64() * 1e3);
        }
        let picked = st.pick_draft(drafts, lp, avail);
        if picked.is_none() {
            dr.ttt.clear_cached([0]);
            self.last_anchor.set(None);
        } else {
            self.last_anchor.set(Some(anchor));
        }
        Ok(picked)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance(
        &self,
        t: &mut dyn Hooks,
        dr: &mut Drafter,
        st: &mut DFlashState,
        (start, acc, commit, v_ms): (usize, (usize, usize), usize, f64),
        post: &[u32],
        vl: Option<(&[f32], usize)>,
        taps: TapsBuf,
        stats: &mut SpecStats,
    ) -> Result<(), Error> {
        let [block, tap_w, max_ctx, d_ctx, drop] = self.dims;
        let anchor = self.last_anchor.take();
        ttt_observe_solo(
            &mut dr.ttt,
            t,
            0,
            anchor,
            &post[..commit.min(post.len())],
            acc.0,
            vl,
        )?;
        let next = start + commit;
        let max_k = dr.max_draft_k(false).min(st.spec.max_k());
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
            tap_w,
            acc,
            commit,
            v_ms,
            avail,
            fits,
            block_taps,
            stats,
        )?;
        dr.note_stage(st.taps.take_stats());
        Ok(())
    }
}

pub(crate) fn pack_tap_jobs(
    jobs: &[crate::speculate::TapJob<'_>],
    filled: usize,
    tap_width: usize,
) -> Result<(Option<Tensor>, Vec<D2dCopy>), Error> {
    pack_tap_jobs_at(jobs, filled, tap_width, 4)
}

pub(crate) fn pack_tap_jobs_at(
    jobs: &[crate::speculate::TapJob<'_>],
    filled: usize,
    tap_width: usize,
    tap_input: usize,
) -> Result<(Option<Tensor>, Vec<D2dCopy>), Error> {
    let (mut host, mut d2d, mut dst_row) = (Vec::new(), Vec::new(), 0usize);
    let is_dev = matches!(jobs[0].taps, tessera_engine_hooks::TapsIn::Device { .. });
    if !is_dev {
        host.reserve(filled * tap_width);
    }
    for (idx, job) in jobs.iter().enumerate() {
        let n_new = job.start - job.ctx_pos;
        match job.taps {
            tessera_engine_hooks::TapsIn::Host(h) if !is_dev && h.len() == n_new * tap_width => {
                host.extend_from_slice(h);
            }
            tessera_engine_hooks::TapsIn::Device { addr, rows, stride }
                if is_dev && rows == n_new =>
            {
                let last = idx + 1 == jobs.len();
                let mut add = |src, dst, r, pad| {
                    d2d.push(D2dCopy {
                        input: tap_input,
                        src,
                        dst_row: dst,
                        rows: r,
                        pad_to: pad,
                        width: tap_width,
                    });
                };
                if stride > tap_width {
                    for r in 0..rows {
                        let pad = if last && r + 1 == rows { filled } else { 0 };
                        add(addr + (r * stride * 4) as u64, dst_row + r, 1, pad);
                    }
                } else {
                    add(addr, dst_row, rows, if last { filled } else { 0 });
                }
            }
            _ => return Err(Error::Rows),
        }
        dst_row += n_new;
    }
    if is_dev {
        return Ok((None, d2d));
    }
    let last = host[host.len() - tap_width..].to_vec();
    for _ in dst_row..filled {
        host.extend_from_slice(&last);
    }
    Ok((Some(Tensor::f32(vec![filled, tap_width], host)), d2d))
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
    spec: SpecLen,
    overlap: bool,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    drop_all_stages(drafter);
    let _ = drafter.drain_overlap();
    drafter.ttt.reset_slot(0);
    let ctx = DFlashCtx::new(target, drafter, policy, &req.request, overlap);
    let res = run_speculate_overlap(
        target,
        drafter,
        req,
        emit,
        (
            |_: &mut dyn Hooks, d: &mut Drafter, p, k: &[u32], l, t| ctx.on_chunk(d, (p, l), k, t),
            |_: &mut dyn Hooks, d: &mut Drafter, p, _: &[u32], _, t| {
                Ok(ctx.init(p, t, spec, d.stage_cap()))
            },
            |t: &mut dyn Hooks, d: &mut Drafter, s: &mut _, args, g| ctx.draft(t, d, s, args, g),
            |t: &mut dyn Hooks,
             d: &mut Drafter,
             s: &mut _,
             meta,
             post: &[u32],
             tp,
             ss: &mut _,
             vl| { ctx.advance(t, d, s, meta, post, vl, tp, ss) },
        ),
        (
            |_: &dyn Hooks, d: &mut Drafter, s: &_, p, n| ctx.prep_overlap(d, s, p, n),
            |d: &mut Drafter, addr| d.queue_ctx_pre(addr),
        ),
    );
    let _ = drafter.drain_overlap();
    drop_all_stages(drafter);
    drafter.ttt.reset_slot(0);
    let stats = res?;
    ctx.timing.finish(policy);
    Ok(stats)
}

/// Records or clears TTT jobs for the launched output mask.
pub(crate) fn ttt_note_launch(
    ttt: &mut tessera_models::dflash_ttt::TttState,
    graph: &Graph,
    wants: tessera_lower::Wants,
    jobs: &[(u32, u32)],
) {
    let has_logits = graph
        .entries
        .first()
        .and_then(|e| e.outputs.iter().position(|o| o.role == Role::Logits))
        .is_some_and(|i| wants.has(i));
    if ttt.wants_bits().is_some_and(|b| (wants.0 & b) == b) || (ttt.active() && has_logits) {
        ttt.record_jobs(jobs.iter().copied());
    } else {
        ttt.clear_cached(jobs.iter().map(|&(s, _)| s));
    }
}

/// Reads top-K outputs and reranks via `ttt`.
pub(crate) fn ttt_read_batch(
    ttt: &mut tessera_models::dflash_ttt::TttState,
    runner: &mut dyn Run,
    outputs: &[Slot],
    n: usize,
    count: usize,
) -> Result<Option<Vec<crate::speculate::DraftOut>>, Error> {
    let Some(o) = ttt.output_order() else {
        return Ok(None);
    };
    let base = o.base.map(|b| runner.ids(outputs[b])).transpose()?;
    let (ids, raw) = (runner.ids(outputs[o.ids])?, runner.read(outputs[o.vals])?);
    let vals = raw.floats().map_err(RunError::from)?;
    let conf = o
        .conf
        .map(|c| {
            Ok::<_, Error>(
                runner
                    .read(outputs[c])?
                    .floats()
                    .map_err(RunError::from)?
                    .to_vec(),
            )
        })
        .transpose()?;
    Ok(Some(ttt.rerank_batch(
        (n, o.k),
        (&ids, vals),
        base.as_deref(),
        conf.as_deref(),
        count,
    )))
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
