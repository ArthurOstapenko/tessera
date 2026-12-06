//! Generic continuous-batching MTP and dual speculative decoding.

use crate::batch_dual::{BatchDfSeq, DualPeer};
use crate::draft_vocab::DraftVocabState;
use crate::dual::DualState;
use crate::mtp_draft::{MtpDrafter, MtpJob};
use crate::spec_len::{CostModel, SpecLen, SpecStats};
use crate::spec_loop::{FNV_SEED, fnv_u32, span};
use crate::suffix::{SuffixCfg, SuffixState};
use std::collections::VecDeque;
use tessera_engine_hooks::guide::spec::GuidedSeq;
use tessera_engine_hooks::sample::{Sampler, Target, accept, commit_tokens};
use tessera_engine_hooks::{
    EXACT_TAIL_SPLIT, Error, Event, ExactAdopt, Hooks, Kept, Pick, Reason, Request, Row, Sink,
    SlotSnaps, TapsBuf, TapsIn, TokenLogprob, VerifyOut, VerifyRows, VisualPrompt, coalesce_len,
    release_snaps, replay_mtp_admit, spec_len::LoadDepth, split_len,
};
use tessera_lower::Wants;

pub(crate) mod admit;
#[cfg(test)]
mod admit_test;
mod depth;
mod guided;

/// Default maximum rows per prefill chunk.
pub(crate) const DEFAULT_CHUNK: usize = tessera_engine_settings::FAST_MAX_ROWS;

pub mod mode;
use mode::Mode;
#[cfg(test)]
mod mode_test;
mod preempt;
pub(crate) mod tuned;
#[cfg(test)]
mod tuned_test;
mod wire;
use preempt::{PausedActive, PausedPrefill, ResumeState};
pub use tessera_engine_hooks::{notify_kept, queue_request};
pub use wire::{RoundHost, drive_follow, drive_step};

/// Boundary checkpoints and peak rows of a kept tail.
pub(crate) type Snap = (Vec<(usize, u32)>, usize, usize);

/// Shared target, slot pool, and prefix state for batched decoders.
pub struct BatchCore<'a> {
    pub target: &'a mut dyn Hooks,
    pub prefill_chunk: usize,
    pub max_ctx: usize,
    pub waiting: VecDeque<(Request, Sink)>,
    pub(crate) free: Vec<u32>,
    pub kept: Option<Kept>,
    pub(crate) admit: Box<dyn admit::Admit>,
    /// KV pool growth, then idle pool size, as percents.
    pub(crate) pool: [usize; 2],
    pub(crate) suffix: SuffixCfg,
    pub hash: u32,
}

impl<'a> BatchCore<'a> {
    pub(crate) fn new(
        target: &'a mut dyn Hooks,
        slots: usize,
        max_ctx: usize,
        paged: bool,
    ) -> Self {
        if paged && let Some(lanes) = target.lanes_mut() {
            lanes.reset();
        }
        let slack = target.exact_tail_slack();
        let kept = paged
            .then(|| {
                target
                    .lanes()
                    .map(|l| Kept::paged(slots, max_ctx, l.pages(), l.page).with_slack(slack))
            })
            .flatten();
        let free = if kept.is_some() {
            Vec::new()
        } else {
            (0..slots as u32).rev().collect()
        };
        Self {
            target,
            prefill_chunk: DEFAULT_CHUNK,
            max_ctx,
            waiting: VecDeque::new(),
            free,
            kept,
            admit: Box::new(admit::Headroom::default()),
            pool: [200, 200],
            suffix: SuffixCfg::default(),
            hash: FNV_SEED,
        }
    }

    pub fn reuse(&mut self, slots: usize) -> bool {
        if self.target.stateful() && !self.target.exact_tail_reusable() {
            return false;
        }
        if self.kept.is_none() {
            let slack = self.target.exact_tail_slack();
            self.kept = Some(Kept::new(slots, self.max_ctx).with_slack(slack));
            self.free.clear();
        }
        true
    }

    /// Restores extra prefix pages from the KV store past `skip`.
    pub fn restore_store(
        &mut self,
        slot: u32,
        tokens: &[u32],
        skip: usize,
    ) -> Result<usize, Error> {
        if self.target.stateful() {
            return Ok(skip);
        }
        self.target
            .restore_kv(self.kept.as_mut(), slot, tokens, skip, false)
    }

    /// Frees `slot`, or keeps its tail when `exact` is set.
    pub fn retire(
        &mut self,
        slot: u32,
        mut history: Vec<u32>,
        exact: Option<Snap>,
    ) -> Option<VisualPrompt> {
        let cut = self.target.slot_visual_cut(slot, history.len());
        if exact.is_some() && cut < history.len() {
            history.clear();
        } else {
            history.truncate(cut);
        }
        let visual = self.target.take_slot_visual_local(slot);
        if exact.is_none() && !self.target.stateful() {
            self.target
                .spill_kv(self.kept.as_ref(), slot, &history, false);
        }
        match (&mut self.kept, exact) {
            (Some(kept), Some((snaps, drop, peak))) => {
                kept.finish_exact_drop(slot, history, snaps, (drop, peak))
            }
            (Some(kept), None) => kept.finish(slot, history),
            (None, _) => self.free.push(slot),
        }
        release_snaps(self.target, self.kept.as_mut(), slot);
        visual
    }

    /// Expands the target paged KV pool when `front_len` needs headroom.
    pub(crate) fn grow_target_kv(&mut self, front_len: usize) {
        let Some(kept) = &self.kept else {
            return;
        };
        let Some(need) = kept.grow_needed_for_admit(front_len) else {
            return;
        };
        let cur = kept.pool_pages();
        let max = self.target.max_pool_pages();
        if cur >= max || need <= cur {
            return;
        }
        let target = self.grown(cur).max(need).min(max);
        if let Ok(got) = self.target.resize_kv_pool(target)
            && let Some(kept) = &mut self.kept
        {
            kept.expand(got);
        }
    }

    /// Picks a slot for the front waiting request.
    pub(crate) fn admit_front<T: Default>(
        &mut self,
        (gated, busy, extra): (bool, bool, usize),
        pick: impl FnOnce(&mut Kept, &Request) -> Option<(u32, T)>,
    ) -> Option<(u32, T)> {
        let Some(kept) = &mut self.kept else {
            return self.free.pop().map(|slot| (slot, T::default()));
        };
        let (front, _) = self.waiting.front()?;
        if gated
            && !self
                .admit
                .admit(admit::Ask::of(kept.totals().pool, busy, extra))
        {
            return None;
        }
        pick(kept, front)
    }

    pub(crate) fn pop_admitted(&mut self, idx: usize, slot: u32, adopt: ExactAdopt) -> Admitted {
        let (mut request, sink) = self.waiting.remove(idx).expect("waiting request");
        request.sampling = request.sampling.seeded();
        Admitted {
            slot,
            adopt,
            request,
            sink: Some(sink),
        }
    }

    /// Builds `ActiveSeq` after picking `anchor` for a finished prompt.
    pub fn accept_prefill(
        &mut self,
        slot: u32,
        request: Request,
        sink: Option<Sink>,
        sampler: Sampler,
        (anchor, anchor_lp): (u32, Option<TokenLogprob>),
    ) -> (ActiveSeq, bool) {
        let (n, history) = (request.tokens.len(), request.tokens.clone());
        fnv_u32(&mut self.hash, anchor);
        let mut act = ActiveSeq::fresh(slot, request, sink, history, (n, anchor, 0), sampler);
        let (done, _) = act.commit_lps(&[anchor], &[anchor_lp], self.max_ctx);
        let ended = done.is_some() || (self.target.rank().is_none() && act.cancelled);
        (act, ended)
    }

    /// Runs the final prefill chunk and builds `ActiveSeq`.
    pub(crate) fn finish_prefill(
        &mut self,
        slot: u32,
        request: Request,
        sink: Option<Sink>,
        rows: &[Row],
        mtp_valid: usize,
        push_anchor: bool,
    ) -> Result<(ActiveSeq, TapsBuf, bool), Error> {
        let mut sampler = Sampler::of(&request);
        let (anchor, lp, taps) = self
            .target
            .pick_anchor(rows, &mut sampler, request.logprobs)?;
        let (mut act, ended) = self.accept_prefill(slot, request, sink, sampler, (anchor, lp));
        act.mtp_valid = mtp_valid;
        if push_anchor {
            act.history.push(anchor);
        }
        Ok((act, taps, ended))
    }
}

/// Builds verify rows, spans, and how each row picks.
pub fn verify_rows<T>(
    active: &[T],
    max_ctx: usize,
    seq_of: impl Fn(&T) -> &ActiveSeq,
) -> (Vec<Row>, Vec<(usize, usize)>, Vec<Pick>) {
    let mut rows = Vec::new();
    let mut spans = Vec::with_capacity(active.len());
    let mut picks = Vec::new();
    for item in active {
        let seq = seq_of(item);
        let k = seq.drafts.len().min(seq.room(max_ctx));
        spans.push((rows.len(), k));
        let drafts = &seq.drafts[..k];
        picks.extend(Pick::of(&seq.request, &seq.sampler, drafts, rows.len()));
        seq.verify(&mut rows, k);
    }
    (rows, spans, picks)
}

pub(crate) use tessera_engine_hooks::prefill_len;
pub use tessera_engine_hooks::{retire_finished, retire_from};

/// One active request decoded inside a shared speculative batch.
pub struct ActiveSeq {
    pub slot: u32,
    pub request: Request,
    pub sink: Option<Sink>,
    /// Next target position (prompt length plus emitted tokens).
    pub start: usize,
    /// Last committed token, verified at row 0 next round.
    pub anchor: u32,
    /// Current round's proposed draft tokens.
    pub drafts: Vec<u32>,
    /// Per-sequence adaptive draft length estimator.
    pub(crate) spec: SpecLen,
    /// Draft softmax log-probabilities for the current round.
    pub(crate) draft_lps: Vec<f32>,
    /// Adaptive draft vocab prefix tracker.
    pub(crate) draft_vocab: DraftVocabState,
    pub(crate) suffix: SuffixState,
    pub(crate) emitted: usize,
    /// Set on rank 0 when client drops the stream.
    pub cancelled: bool,
    /// Active solo DFlash/MTP state when decoding alone.
    pub(crate) solo: Option<DualState>,
    /// Multi-slot DFlash + deferred MTP state when `dflash.slots() > 1`.
    pub(crate) batch_df: Option<BatchDfSeq>,
    /// Rolling recent DFlash taps for tail promotion.
    pub(crate) d_tail: Vec<f32>,
    /// Prompt plus emitted tokens for prefix reuse.
    pub(crate) history: Vec<u32>,
    /// Rows written into the MTP drafter KV cache.
    pub(crate) mtp_valid: usize,
    pub(crate) sampler: Sampler,
    pub(crate) guided: Option<GuidedSeq>,
}

impl ActiveSeq {
    /// Applies target verify outputs, emitting tokens and returning finish status.
    pub fn apply_verify(
        &mut self,
        k: usize,
        off: usize,
        out: &mut VerifyOut,
        max_ctx: usize,
        hash: &mut u32,
    ) -> (usize, Vec<u32>, Option<Reason>, usize) {
        let (accepted, bonus, lps) = match out.rows(off, !self.request.fast_greedy()) {
            VerifyRows::Ids(ids) => {
                let (a, b) = accept(&self.drafts[..k], Target::Ids(&ids[..1 + k]));
                (a, b, Vec::new())
            }
            VerifyRows::Drawn(drawn) => {
                // The same uniforms the host verify draws.
                let units: Vec<f32> = (0..=k).map(|_| self.sampler.unit()).collect();
                let drawn: Option<Vec<_>> = drawn[..=k].iter().copied().collect();
                let rows = drawn.expect("each verify row draws");
                let (a, b) = accept(&self.drafts[..k], Target::Held(&rows, &units));
                (a, b, Vec::new())
            }
            VerifyRows::Logits(logits, vocab) => self.sampler.verify_lps(
                &self.drafts[..k],
                &mut logits[..(1 + k) * vocab],
                vocab,
                &[],
                0,
                self.request.logprobs,
            ),
        };
        self.drafts[..k].iter().for_each(|&d| fnv_u32(hash, d));
        fnv_u32(hash, accepted as u32);
        fnv_u32(hash, bonus);
        let commit = 1 + accepted;
        let mut committed = Vec::with_capacity(commit);
        committed.extend_from_slice(&self.drafts[..accepted]);
        committed.push(bonus);
        self.start += commit;
        self.anchor = bonus;
        self.drafts.clear();
        if k > 0
            && !self.cancelled
            && let Some(cb) = &mut self.sink
            && !SpecStats::emit(k, accepted, cb)
        {
            self.cancelled = true;
            let _ = cb(Event::Done(Reason::Stop));
        }
        let (done, sent) = self.commit_lps(&committed, &lps, max_ctx);
        (accepted, committed, done, sent)
    }

    /// Sends tokens and logprobs, returning any stop and delivered count.
    pub(crate) fn commit_lps(
        &mut self,
        tokens: &[u32],
        lps: &[Option<TokenLogprob>],
        max_ctx: usize,
    ) -> (Option<Reason>, usize) {
        self.sampler.saw(tokens);
        commit_tokens(
            &self.request,
            &mut self.emitted,
            &mut self.cancelled,
            &mut self.sink,
            tokens,
            lps,
            (self.start, max_ctx),
        )
    }
    /// The room for drafts in the next verify.
    pub fn room(&self, max_ctx: usize) -> usize {
        let rem = self.request.max_tokens.saturating_sub(self.emitted);
        let ctx_rem = max_ctx.saturating_sub(self.start);
        rem.saturating_sub(1).min(ctx_rem.saturating_sub(1))
    }

    /// Appends the anchor's row and `k` draft rows.
    pub fn verify(&self, rows: &mut Vec<Row>, k: usize) {
        let block = self.drafts[..k].iter().copied();
        span(
            rows,
            self.slot,
            self.start,
            [self.anchor].into_iter().chain(block),
        );
    }
}

/// Surviving session state handed from verify to batched MTP draft.
pub(crate) struct DraftJob {
    pub(crate) active_idx: usize,
    pub slot: u32,
    pub(crate) old_start: u32,
    pub(crate) new_start: usize,
    pub(crate) committed: Vec<u32>,
    pub(crate) tap_row_off: usize,
    pub(crate) avail: usize,
}

/// Newly admitted session synchronized across ranks.
pub struct Admitted {
    pub slot: u32,
    pub(crate) adopt: ExactAdopt,
    pub request: Request,
    pub sink: Option<Sink>,
}

/// Admitted sequence advancing through chunked prompt prefill.
pub(crate) struct PrefillSeq {
    pub slot: u32,
    pub request: Request,
    pub sink: Option<Sink>,
    pub(crate) pos: usize,
    pub(crate) mtp_valid: usize,
    pub(crate) solo_mode: bool,
    pub(crate) drop_before: usize,
    pub(crate) d_ctx_pos: usize,
    pub(crate) d_buf: Vec<f32>,
    pub(crate) resumed: Option<ResumeState>,
    pub(crate) guided: Option<GuidedSeq>,
    pub(crate) sampler: Option<Sampler>,
    pub(crate) emitted: usize,
    pub(crate) cancelled: bool,
}

/// Multi-slot continuous-batching MTP and optional DFlash decoder.
pub struct BatchMtp<'a> {
    pub(crate) core: BatchCore<'a>,
    pub(crate) drafter: &'a mut MtpDrafter,
    pub(crate) dual: Option<DualPeer<'a>>,
    pub(crate) depth: usize,
    pub(crate) spec_len: SpecLen,
    pub(crate) prefilling: VecDeque<PrefillSeq>,
    pub(crate) active: Vec<ActiveSeq>,
    pub(crate) paused_active: VecDeque<PausedActive>,
    pub(crate) paused_prefill: VecDeque<PausedPrefill>,
    pub(crate) reuse: bool,
    pub(crate) mode: mode::Lone,
    /// Recurrent state checkpoints per slot for exact reuse.
    pub(crate) snaps: SlotSnaps,
    pub(crate) coalesce_cuts: tessera_engine_hooks::CoalesceCuts,
    /// Highest row written per slot for exact-tail retirement.
    pub(crate) peak: Vec<usize>,
    pub(crate) load: Option<LoadDepth>,
}

impl<'a> BatchMtp<'a> {
    pub(crate) fn init(
        target: &'a mut dyn Hooks,
        drafter: &'a mut MtpDrafter,
        dual: Option<DualPeer<'a>>,
        depth: usize,
        max_ctx: usize,
    ) -> Result<Self, Error> {
        if let Some(lanes) = drafter.lanes_mut() {
            lanes.reset();
        }
        if let (Some(tl), Some(dl)) = (target.lanes(), drafter.lanes())
            && (tl.page != dl.page || tl.pages() != dl.pages())
        {
            return Err(Error::Rows);
        }
        let slots = target.slots().min(drafter.slots());
        let spec_len = SpecLen::fixed(depth)
            .with_cost(CostModel::mtp())
            .with_mtp_seeds();
        Ok(Self {
            core: BatchCore::new(target, slots, max_ctx, true),
            drafter,
            load: dual
                .is_none()
                .then(|| LoadDepth::new(LoadDepth::DEFAULT_PROBE)),
            dual,
            depth,
            spec_len,
            prefilling: VecDeque::new(),
            active: Vec::new(),
            paused_active: VecDeque::new(),
            paused_prefill: VecDeque::new(),
            reuse: false,
            mode: mode::Lone::default(),
            snaps: SlotSnaps::new(slots),
            coalesce_cuts: tessera_engine_hooks::CoalesceCuts::new(slots, |_, _| None),
            peak: vec![0; slots],
        })
    }

    /// Pairs a multi-slot tapped target engine with its MTP drafter.
    pub fn new(
        target: &'a mut dyn Hooks,
        drafter: &'a mut MtpDrafter,
        depth: usize,
    ) -> Result<Self, Error> {
        if depth == 0 {
            return Err(Error::Rows);
        }
        let width = target.tap_width().ok_or(Error::Taps)?;
        if width != drafter.hidden() {
            return Err(Error::Rows);
        }
        let max_ctx = target.context().min(drafter.context());
        Self::init(target, drafter, None, depth, max_ctx)
    }
}

/// Public driver methods shared by the batched speculative decoders.
#[macro_export]
macro_rules! batch_methods {
    ($ty:ident $(, $flag:ident)?) => {
        impl $ty<'_> {
            /// Retains finished slots for prefix reuse.
            pub fn reuse(&mut self) {
                let slots = self.core.target.slots().min(self.drafter.slots());
                let _on = self.core.reuse(slots);
                $(self.$flag = _on;)?
            }

            /// Sets the maximum prompt rows per prefill step.
            pub fn with_prefill_chunk(mut self, rows: usize) -> Self {
                self.core.prefill_chunk = rows.max(1);
                self
            }

            /// Queues an answer. Unfit requests finish at once.
            pub fn submit(&mut self, request: Request, sink: Sink) {
                $crate::dfly_host::queue_request(&mut self.core.waiting, self.core.max_ctx, request, sink);
            }

            /// Whether any answer is waiting, prefilling, decoding, or paused.
            pub fn busy(&self) -> bool {
                !self.core.waiting.is_empty()
                    || !self.prefilling.is_empty()
                    || !self.active.is_empty()
                    || self.has_paused()
            }

            /// Runs one round: admit, prefill, verify, and draft.
            pub fn step(&mut self) -> Result<bool, Error> {
                $crate::dfly_host::drive_step(self)
            }

            /// Follower rank loop executing rank 0's batched rounds.
            pub fn follow(&mut self) -> Result<(), Error> {
                $crate::dfly_host::drive_follow(self)
            }
        }
    };
}

pub use crate::batch_methods;
batch_methods!(BatchMtp, reuse);

impl BatchMtp<'_> {
    pub(super) fn exec_round(
        &mut self,
        admitted: Vec<Admitted>,
        follower: bool,
    ) -> Result<(), Error> {
        if !admitted.is_empty() {
            if self.active.len() == 1 && self.active[0].solo.is_some() {
                self.demote_solo()?;
            }
            if self.prefilling.len() == 1 && self.prefilling[0].solo_mode {
                self.demote_prefill();
            }
            let solo_admit = self.dual.is_some()
                && !self.can_batch_dflash()
                && self.mode.solo(self.flight(), admitted.len());
            let (can_reuse, exact) = (self.can_reuse(), self.exact());
            let mut pending = admitted.into_iter();
            while let Some(mut item) = pending.next() {
                let reuse = can_reuse && !self.core.target.has_slot_visual(item.slot);
                let mut owned = !follower;
                let res = if (item.request.guide.is_some() || item.request.min_tokens > 0)
                    && (self.core.target.rank().is_some() || self.dual.is_some())
                {
                    Err(Error::Guided)
                } else {
                    replay_mtp_admit(
                        self.core.kept.as_mut(),
                        self.core.target,
                        (item.slot, &item.request.tokens, item.adopt.skip),
                        (follower, reuse, exact),
                    )
                    .and_then(|r| {
                        if let Some(r) = r {
                            item.adopt = r;
                        }
                        owned = true;
                        let (t, ad) = (&item.request.tokens, std::mem::take(&mut item.adopt));
                        let s = self.restore_store_mtp(item.slot, t, ad.skip, reuse)?;
                        self.snaps.adopt(self.core.target, item.slot, ad, &t[..s])?;
                        Ok(s)
                    })
                };
                let skip = match res {
                    Ok(s) => s,
                    Err(e) => {
                        if owned {
                            self.core.retire(item.slot, Vec::new(), None);
                        }
                        for r in pending.filter(|_| !follower) {
                            self.core.retire(r.slot, Vec::new(), None);
                        }
                        return Err(e);
                    }
                };
                notify_kept(&mut item.sink, skip);
                let (guided, sampler, emitted, cancelled, early) =
                    guided::settle_admitted(&mut item.request, &mut item.sink, self.core.max_ctx);
                if early.is_some() || (self.core.target.rank().is_none() && cancelled) {
                    self.retire_slot(item.slot, Vec::new(), 0);
                    continue;
                }
                let n = item.request.tokens.len();
                let item_solo = solo_admit && guided.is_none();
                let win = item_solo
                    .then(|| self.dual.as_ref()?.dflash.sliding_window())
                    .flatten();
                let drop_before = if item_solo {
                    win.map_or(skip, |w| n.saturating_sub(w).max(skip))
                } else if self.can_batch_dflash() {
                    skip + self.initial_df_base(n.saturating_sub(skip))
                } else {
                    skip
                };
                let mut seq = PrefillSeq::fresh(
                    item.slot,
                    item.request,
                    item.sink,
                    (skip, drop_before, item_solo),
                    None,
                );
                seq.sampler = guided.is_some().then_some(sampler);
                seq.guided = guided;
                seq.emitted = emitted;
                seq.cancelled = cancelled;
                self.prefilling.push_back(seq);
            }
        }
        self.resume_paused()?;
        if !self.prefilling.is_empty() {
            if !self.prefilling[0].solo_mode
                && self.prefilling[0].resumed.is_none()
                && self.can_batch_dflash()
            {
                self.dual_prefill_step()?;
            } else {
                self.prefill_step()?;
            }
        }
        self.active.sort_by_key(|s| s.slot);
        let res = if self.active.is_empty() {
            Ok(())
        } else if self.active.len() == 1 && self.active[0].solo.is_some() {
            self.verify_solo()
        } else if self.can_batch_dflash() {
            self.dual_verify_and_draft()
        } else {
            self.verify_and_draft()
        };
        if let Some(kept) = &self.core.kept {
            kept.publish();
        }
        res
    }

    /// Advances the head prefilling sequence by one chunk.
    fn prefill_step(&mut self) -> Result<(), Error> {
        let mut seq = self.prefilling.pop_front().expect("prefill seq");
        if seq.resumed.is_some() {
            return self.prefill_resumed_step(seq);
        }
        let n = seq.request.tokens.len();
        let pos0 = seq.pos;
        let split = usize::from(self.exact()) * EXACT_TAIL_SPLIT;
        let fast = seq.request.fast_greedy() && seq.guided.is_none();
        let len = prefill_len(n, pos0, self.core.prefill_chunk, fast);
        let len = split_len(n, pos0, len, split);
        let len = coalesce_len(&self.coalesce_cuts[seq.slot as usize], pos0, len);
        let dual_widths = self.dual.as_ref().map(|p| (p.d_width, p.m_width));
        let mut rows = Vec::with_capacity(len);
        let chunk = &seq.request.tokens[pos0..pos0 + len];
        span(&mut rows, seq.slot, pos0, chunk.iter().copied());
        loop {
            match self.ensure_pages(&rows) {
                Ok(()) => break,
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {
                    continue;
                }
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if !self.active.is_empty() => {
                    self.pause_prefill_seq(seq);
                    return Ok(());
                }
                Err(e) => return Err(e),
            }
        }
        if pos0 + len < n {
            let taps = self.core.target.step_taps_only(&rows)?;
            let shifted = &seq.request.tokens[pos0 + 1..pos0 + len + 1];
            if let Some((d_w, m_w)) = dual_widths {
                let end = pos0 + len;
                if seq.solo_mode && end > seq.drop_before {
                    let (dt, mt) = self.split_dual_taps(taps, len)?;
                    if let Some(peer) = self.dual.as_mut() {
                        if (n - seq.drop_before) + peer.block <= peer.dflash.context() {
                            let skip = seq.drop_before.saturating_sub(pos0);
                            let (d_end, d_pos) =
                                (end - seq.drop_before, pos0 + skip - seq.drop_before);
                            let wants = peer.dflash.draft_wants();
                            let d_slot = if peer.dflash.slots() > 1 { seq.slot } else { 0 };
                            peer.dflash.run_taps(
                                d_slot,
                                seq.request.tokens[end],
                                d_end,
                                d_pos,
                                TapsIn::Host(&dt[skip * d_w..]),
                                wants,
                            )?;
                            seq.d_ctx_pos = d_end;
                        }
                        peer.push_rows(&mut seq.d_buf, &dt, 0, len);
                    }
                    self.drafter.run_taps(
                        self.core.target,
                        (seq.slot, pos0 as u32),
                        shifted,
                        TapsIn::Host(&mt),
                        Wants::NONE,
                        true,
                    )?;
                } else {
                    self.prefill_tail(&mut seq.d_buf, &taps, len)?;
                    self.run_mtp_prefill_chunk(
                        seq.slot,
                        pos0 as u32,
                        shifted,
                        &taps,
                        0,
                        (d_w, m_w),
                    )?;
                }
                seq.mtp_valid = end;
            } else {
                self.drafter.run_taps(
                    self.core.target,
                    (seq.slot, pos0 as u32),
                    shifted,
                    taps.as_in(),
                    Wants::NONE,
                    true,
                )?;
                seq.mtp_valid = pos0 + len;
            }
            let (slot, end, on) = (seq.slot, pos0 + len, self.exact());
            seq.pos = end;
            self.prefilling.push_front(seq);
            if dual_widths.is_none() {
                let c = &mut self.coalesce_cuts[slot as usize];
                self.snaps.save_cut(
                    on,
                    self.core.target,
                    slot,
                    (end, n),
                    c,
                    !self.core.waiting.is_empty(),
                )?;
            }
            return Ok(());
        }
        if seq.guided.is_some() {
            return self.finish_guided_prefill(seq, &rows, pos0, n);
        }
        let (mut act, taps, ended) = self.core.finish_prefill(
            seq.slot,
            seq.request,
            seq.sink,
            &rows,
            seq.mtp_valid,
            true,
        )?;
        let mut shifted = act.request.tokens[pos0 + 1..].to_vec();
        shifted.push(act.anchor);
        if ended {
            self.write_final(&mut act, pos0, &shifted, &taps)?;
            self.retire_slot(act.slot, act.history, act.mtp_valid);
            return Ok(());
        }
        if let Err(e) = self
            .snaps
            .save(self.exact(), self.core.target, act.slot, (n, n))
        {
            self.retire_slot(act.slot, Vec::new(), 0);
            return Err(e);
        }
        act.spec = self.spec_len.fresh();
        act.draft_vocab = DraftVocabState::new(&act.history, self.core.target.draft_vocab_cap());
        act.suffix = SuffixState::new(self.core.suffix.when(self.dual.is_none()), &act.history);
        if seq.solo_mode {
            let (dt, mt) = self.split_dual_taps(taps, len)?;
            let skip = seq.drop_before.saturating_sub(pos0);
            let d_pending = dt[skip * dual_widths.expect("dual widths").0..].to_vec();
            let selector = self.dual.as_ref().expect("dual peer").selector.fresh();
            act.solo = Some(DualState::new(
                selector,
                (seq.drop_before, seq.d_ctx_pos, d_pending),
                (pos0 as u32, shifted, mt),
            ));
            self.active.push(act);
            let idx = self.active.len() - 1;
            self.solo_draft(idx)?;
            return Ok(());
        }
        self.prefill_tail(&mut seq.d_buf, &taps, len)?;
        self.draft_prefill_final(&mut act, pos0, n, shifted, taps)?;
        act.d_tail = seq.d_buf;
        self.active.push(act);
        Ok(())
    }

    fn verify_and_draft(&mut self) -> Result<(), Error> {
        if self.active.iter().any(|s| s.guided.is_some()) {
            return self.verify_and_draft_guided();
        }
        let mark = self.mark();
        self.fit_suffix_rows();
        let (rows, spans, picks) = loop {
            let (rows, spans, picks) = verify_rows(&self.active, self.core.max_ctx, |s| s);
            match self.ensure_pages(&rows) {
                Ok(()) => break (rows, spans, picks),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.trim_suffix_drafts() => {
                    continue;
                }
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {
                    continue;
                }
                Err(e) => return Err(e),
            }
        };
        let (s_count, held) = (self.active.len(), self.load_on());
        let drafted = spans.iter().any(|&(_, k)| k > 0);
        let peek = self.exact() || (self.core.target.stateful() && drafted);
        let (mut out, raw_taps) = self.step_verify_batch(&rows, &picks, peek)?;
        let dual_info = self.dual.as_ref().map(|p| (p.d_width, p.block));
        let ranked = self.core.target.rank().is_some();
        let mut jobs: Vec<DraftJob> = Vec::with_capacity(s_count);
        let mut finished: Vec<bool> = vec![false; s_count];
        let mut keep = vec![false; rows.len()];
        let mut ends = Vec::new();
        for (i, &(off, k)) in spans.iter().enumerate() {
            let (old_start, prev_emitted) = (self.active[i].start as u32, self.active[i].emitted);
            let (accepted, mut committed, done, sent) = self.active[i].apply_verify(
                k,
                off,
                &mut out,
                self.core.max_ctx,
                &mut self.core.hash,
            );
            let seq = &mut self.active[i];
            if k > 0 {
                let (mk, ma) = seq.suffix.observe(k, accepted);
                let lp = (mk > 0 && !seq.draft_lps.is_empty()).then_some(seq.draft_lps.as_slice());
                seq.spec.observe_held(mk, ma, lp, held);
                seq.draft_lps.clear();
            }
            seq.draft_vocab.observe(&committed);
            let fin = done.is_some() || (!ranked && seq.cancelled);
            let floor = usize::from(!peek).max(usize::from(ranked) * (seq.emitted - prev_emitted));
            let keep_n = if fin { sent.max(floor) } else { 1 + accepted };
            keep[off..off + keep_n].fill(true);
            seq.history.extend_from_slice(&committed);
            if fin {
                finished[i] = true;
                seq.history.truncate(old_start as usize + keep_n + 1);
                committed.truncate(keep_n);
                ends.push((i, off, old_start, committed));
                continue;
            }
            let avail = self.depth.min(seq.room(self.core.max_ctx));
            if avail > 0 {
                jobs.push(DraftJob {
                    active_idx: i,
                    slot: seq.slot,
                    old_start,
                    new_start: seq.start,
                    committed,
                    tap_row_off: off,
                    avail,
                });
            } else {
                ends.push((i, off, old_start, committed));
            }
        }
        if peek {
            self.core.target.commit_rows(&keep)?;
        }
        self.write_ends(ends, &raw_taps)?;
        let survivors = finished.iter().filter(|&&f| !f).count();
        let flight = mode::Flight {
            active: survivors,
            prefilling: self.prefilling.len(),
        };
        let chain_n = self.chain_for(&jobs);
        let promote = jobs.len() == 1
            && dual_info.is_some_and(|(_, block)| {
                let seq = &self.active[jobs[0].active_idx];
                let left = seq.request.max_tokens.saturating_sub(seq.emitted);
                seq.start + block <= self.core.max_ctx && self.mode.promote(flight, left)
            });
        if promote {
            let job = jobs.remove(0);
            let (d_all, m_all) = self.split_dual_taps(raw_taps, rows.len())?;
            let peer = self.dual.as_ref().expect("dual peer");
            let seq = &mut self.active[job.active_idx];
            peer.push_rows(
                &mut seq.d_tail,
                &d_all,
                job.tap_row_off,
                job.committed.len(),
            );
            self.promote_solo(job, &m_all)?;
        } else if !jobs.is_empty() {
            if let Some(peer) = &self.dual
                && self.mode.tail(survivors + self.prefilling.len())
            {
                let d_all = self.read_dual_d_taps(&raw_taps, rows.len())?;
                for job in &jobs {
                    let seq = &mut self.active[job.active_idx];
                    peer.push_rows(
                        &mut seq.d_tail,
                        &d_all,
                        job.tap_row_off,
                        job.committed.len(),
                    );
                }
            }
            self.run_step_jobs(&jobs, &raw_taps, chain_n)?;
        }
        self.time_round(mark, &spans, chain_n, &jobs);
        for seq in retire_finished(&mut self.active, &finished) {
            self.retire_slot(seq.slot, seq.history, seq.mtp_valid);
        }
        Ok(())
    }

    pub(super) fn run_step_jobs(
        &mut self,
        jobs: &[DraftJob],
        raw_taps: &TapsBuf,
        chain_n: usize,
    ) -> Result<(), Error> {
        let cap = self.drafter.context();
        for r in tessera_engine_hooks::guide::spec::chunk_ranges(
            jobs.iter().map(|j| j.committed.len()),
            cap,
        ) {
            self.apply_batch_mtp(&jobs[r], raw_taps, chain_n, false, |j| {
                (
                    j.active_idx,
                    MtpJob {
                        slot: j.slot,
                        old_start: j.old_start,
                        new_start: j.new_start,
                        tokens: &j.committed,
                        tap_row_off: j.tap_row_off,
                    },
                )
            })?;
        }
        Ok(())
    }
}
