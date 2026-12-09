use super::interleave::{Cooldown, Interleave};
use crate::batch_spec::{ActiveSeq, Admitted, BatchCore, KeepRule, Verified};
use crate::mtp_draft::MtpDrafter;
use crate::spec_len::{CostModel, SpecLen};
use tessera_engine_hooks::{
    Error, ExactAdopt, Hooks, Kept, Lanes, Row, TapsBuf, TapsIn, VerifyOut,
};
use tessera_speculate_core::adaptive::{BatchAdaptive, SlotRates};

/// Paged drafter peer synchronized with target kept KV growth.
pub trait KeptPeer {
    fn peer_lanes(&self) -> Option<&Lanes>;
    fn peer_lanes_mut(&mut self) -> Option<&mut Lanes>;
    fn peer_max_pages(&self) -> usize;
    fn peer_resize(&mut self, target: usize) -> Result<usize, Error>;
    fn peer_copy_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
    ) -> Result<(), Error>;
}

macro_rules! impl_kept_peer {
    ($ty:ty) => {
        impl crate::batch_dual::KeptPeer for $ty {
            fn peer_lanes(&self) -> Option<&Lanes> {
                self.lanes()
            }
            fn peer_lanes_mut(&mut self) -> Option<&mut Lanes> {
                self.lanes_mut()
            }
            fn peer_max_pages(&self) -> usize {
                self.max_pool_pages()
            }
            fn peer_resize(&mut self, target: usize) -> Result<usize, Error> {
                self.resize_kv_pool(target)
            }
            fn peer_copy_pages(
                &mut self,
                page: usize,
                copies: &[tessera_kv::PageCopy],
            ) -> Result<(), Error> {
                self.copy_kept_pages(page, copies).map(|_| ())
            }
        }
    };
}
pub(crate) use impl_kept_peer;

impl_kept_peer!(MtpDrafter);

pub(crate) fn dual_max_pool_pages(core: &BatchCore<'_>, peer: &impl KeptPeer) -> usize {
    let base = core.target.max_pool_pages();
    peer.peer_lanes()
        .map_or(base, |_| base.min(peer.peer_max_pages()))
}

pub(crate) fn dual_grow_kv_pool(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    min_pages: usize,
) -> Result<bool, Error> {
    let (max, pct) = (dual_max_pool_pages(core, peer), core.pool[0]);
    let Some((cur, target)) = core
        .kept
        .as_ref()
        .and_then(|k| k.grow_target(min_pages, max, pct))
    else {
        return Ok(false);
    };
    let got = core.target.resize_kv_pool(target)?;
    if peer.peer_lanes().is_some() && peer.peer_resize(got).is_err() {
        let _ = core.target.resize_kv_pool(cur);
        return peer.peer_resize(got).map(|_| false);
    }
    if let Some(kept) = &mut core.kept {
        kept.expand(got);
    }
    Ok(got > cur)
}

fn dual_with_growth<P: KeptPeer>(
    core: &mut BatchCore<'_>,
    peer: &mut P,
    mut grow: impl FnMut(&mut BatchCore<'_>, &mut P) -> Result<(), Error>,
) -> Result<(), Error> {
    loop {
        match grow(core, peer) {
            Ok(()) => return Ok(()),
            Err(Error::Kept(tessera_kv::Error::NoRoom(extra))) => {
                let cur = core.kept.as_ref().map_or(0, Kept::pool_pages);
                let max = dual_max_pool_pages(core, peer);
                let target = core.grown(cur).max(cur + extra).min(max);
                if cur >= max || !dual_grow_kv_pool(core, peer, target)? {
                    return Err(Error::Kept(tessera_kv::Error::NoRoom(extra)));
                }
            }
            Err(e) => return Err(e),
        }
    }
}

fn sync_kept_copies(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    mut grow: impl FnMut(
        &mut Kept,
        &mut Lanes,
        Option<&mut Lanes>,
    ) -> Result<Vec<tessera_kv::PageCopy>, Error>,
) -> Result<(), Error> {
    dual_with_growth(core, peer, |core, peer| {
        let (Some(kept), Some(page)) = (&mut core.kept, core.target.lanes().map(|l| l.page)) else {
            return Ok(());
        };
        let copies = grow(
            kept,
            core.target.lanes_mut().expect("target lanes"),
            peer.peer_lanes_mut(),
        )?;
        if !copies.is_empty() {
            core.target.copy_kept_pages(page, &copies, None)?;
            if peer.peer_lanes().is_some() {
                peer.peer_copy_pages(page, &copies)?;
            }
        }
        Ok(())
    })
}

pub fn dual_ensure_pages(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    rows: &[Row],
) -> Result<(), Error> {
    sync_kept_copies(core, peer, |kept, tl, mut dl| {
        kept.grow_rows_with(rows, |s, p| {
            tl.set(s, p);
            if let Some(d) = dl.as_deref_mut() {
                d.set(s, p);
            }
        })
    })
}

pub fn dual_ensure_slot_pages(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    slot: u32,
    need: usize,
) -> Result<(), Error> {
    sync_kept_copies(core, peer, |kept, tl, dl| {
        let (changed, copies) = kept.grow(slot, need)?;
        if let Some(p) = changed {
            tl.set(slot, p);
            if let Some(d) = dl {
                d.set(slot, p);
            }
        }
        Ok(copies)
    })
}

pub fn taps_slice(buf: &TapsBuf, row_off: usize, rows: usize, width: usize) -> TapsIn<'_> {
    match buf {
        TapsBuf::Device { addr, .. } => TapsIn::Device {
            addr: *addr + (row_off * width * 4) as u64,
            rows,
            stride: 0,
        },
        TapsBuf::Host(v) => TapsIn::Host(&v[row_off * width..(row_off + rows) * width]),
    }
}

type DualInit<'a> = (
    BatchCore<'a>,
    SpecLen,
    BatchAdaptive,
    Option<(usize, usize)>,
    usize,
);
pub(crate) fn open_dual_core<'a>(
    target: &'a mut dyn Hooks,
    peer_width: usize,
    peer_slots: usize,
    peer_ctx: Option<usize>,
    draft_k: usize,
    cost: CostModel,
) -> Result<DualInit<'a>, Error> {
    let tap_width = target.tap_width().ok_or(Error::Taps)?;
    if tap_width != peer_width {
        return Err(Error::Rows);
    }
    let slots = target.slots().min(peer_slots);
    let max_ctx = peer_ctx.map_or(target.context(), |c| target.context().min(c));
    let moe = target.moe_shape();
    let spec_len = SpecLen::fixed(draft_k).with_cost(cost);
    let adaptive = init_adaptive(&spec_len, moe);
    Ok((
        BatchCore::new(target, slots, max_ctx, true),
        spec_len,
        adaptive,
        moe,
        tap_width,
    ))
}

pub(crate) fn init_adaptive(sl: &SpecLen, moe: Option<(usize, usize)>) -> BatchAdaptive {
    let c = &sl.cost;
    BatchAdaptive::new(sl.max_k(), (c.base_ms, c.per_row_ms, c.draft_round_ms), moe)
}

pub fn set_spec_len(
    adaptive: &mut BatchAdaptive,
    spec_ref: &mut SpecLen,
    spec_len: SpecLen,
    moe: Option<(usize, usize)>,
) {
    let tokens = adaptive.tokens().clone();
    *adaptive = init_adaptive(&spec_len, moe);
    adaptive.set_tokens(tokens);
    *spec_ref = spec_len;
}

pub fn admit_dual_queue<T: Default>(
    core: &mut BatchCore<'_>,
    already_busy: bool,
    reuse: bool,
    mut try_admit: impl FnMut(&mut Kept, &[u32], usize) -> Option<(u32, T)>,
) -> Vec<(Admitted, T)> {
    let mut out = Vec::new();
    while let Some(front_len) = core.waiting.front().map(|(r, _)| r.tokens.len()) {
        core.grow_target_kv(front_len);
        let (busy, gated) = (
            already_busy || !out.is_empty(),
            core.target.lanes().is_some(),
        );
        let limit_of = |r: &tessera_engine_hooks::Request| {
            usize::from(reuse && r.visual.is_none()) * r.tokens.len().saturating_sub(1)
        };
        let extra = match (&mut core.kept, core.waiting.front()) {
            (Some(k), Some((req, _))) => k.admit_need(&req.tokens, limit_of(req), 0),
            _ => front_len,
        };
        let Some((slot, meta)) = core.admit_front((gated, busy, extra), |kept, req| {
            try_admit(kept, &req.tokens, limit_of(req))
        }) else {
            break;
        };
        out.push((core.pop_admitted(0, slot, ExactAdopt::plain(slot, 0)), meta));
    }
    out
}

/// Verifies one DFlash or DFly slot and marks kept rows.
pub fn step_verified_seq(
    core: &mut BatchCore<'_>,
    adaptive: &mut BatchAdaptive,
    (seq, rates, spec): (&mut ActiveSeq, &mut SlotRates, &mut SpecLen),
    span: (usize, usize),
    out: &mut VerifyOut,
    keep: &mut [bool],
    (ranked, observe_spec, last_lp): (bool, bool, Option<&[f32]>),
) -> Verified {
    let rule = KeepRule::taken(ranked);
    let v = seq.verified(span, out, (core.max_ctx, &mut core.hash), rule);
    v.mark(keep);
    let tally = (span.1, v.accepted);
    observe_verified(
        adaptive,
        (seq, rates, spec),
        tally,
        (observe_spec, last_lp),
        &v.committed,
    );
    v
}

/// Feeds one verified round to the draft trackers.
pub(crate) fn observe_verified(
    adaptive: &mut BatchAdaptive,
    (seq, rates, spec): (&mut ActiveSeq, &mut SlotRates, &mut SpecLen),
    (n, acc): (usize, usize),
    (observe_spec, last_lp): (bool, Option<&[f32]>),
    committed: &[u32],
) -> (usize, usize) {
    let (dk, da) = if n > 0 {
        seq.suffix.observe(n, acc)
    } else {
        seq.suffix.reset_round();
        (0, 0)
    };
    if dk > 0 {
        adaptive.observe(rates, dk, da);
        if observe_spec {
            spec.observe(dk, da, last_lp);
        }
    }
    rates.scan(adaptive.tokens(), committed);
    (dk, da)
}

pub struct DualCfg {
    pub spec_len: SpecLen,
    pub adaptive: BatchAdaptive,
    pub(crate) moe: Option<(usize, usize)>,
    pub pending_timing: Option<(u32, f64)>,
    pub tap_width: usize,
    pub interleave: Box<dyn Interleave>,
}

impl DualCfg {
    pub fn open(
        target: &mut dyn Hooks,
        drafter_taps: usize,
        drafter_slots: usize,
        drafter_ctx: Option<usize>,
        max_k: usize,
        cost: CostModel,
    ) -> Result<(BatchCore<'_>, Self), Error> {
        let (core, spec_len, adaptive, moe, tap_width) = open_dual_core(
            target,
            drafter_taps,
            drafter_slots,
            drafter_ctx,
            max_k,
            cost,
        )?;
        let interleave = Box::new(Cooldown::default());
        Ok((
            core,
            Self {
                spec_len,
                adaptive,
                moe,
                pending_timing: None,
                tap_width,
                interleave,
            },
        ))
    }

    pub fn set_spec_len(&mut self, spec_len: SpecLen) {
        set_spec_len(&mut self.adaptive, &mut self.spec_len, spec_len, self.moe);
    }
}

pub fn record_round_timing(
    pending: &mut Option<(u32, f64)>,
    adaptive: bool,
    steady: bool,
    target: &dyn Hooks,
    rows: usize,
    started: std::time::Instant,
) {
    if adaptive && steady && target.rank().is_none_or(|r| r == 0) {
        *pending = Some((rows as u32, started.elapsed().as_secs_f64() * 1e3));
    }
}

/// `RoundHost` basics for hosts with `core`, `active` and `prefilling`.
#[macro_export]
macro_rules! dual_round_basics {
    () => {
        fn core(&mut self) -> &mut $crate::dfly_host::BatchCore<'a> {
            &mut self.core
        }
        fn counts(&self) -> (usize, usize) {
            let running = self.active.len() + self.prefilling.len();
            (running, self.core.waiting.len())
        }
        fn collect_cancelled(&self) -> Vec<u32> {
            let mut out = Vec::new();
            for s in &self.active {
                if s.seq.cancelled {
                    out.push(s.seq.slot);
                }
            }
            out
        }
    };
}
