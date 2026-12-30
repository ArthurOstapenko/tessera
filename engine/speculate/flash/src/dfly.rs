//! Multi-slot continuous-batching Hy4 DFly2 speculative decoder.

use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{
    Error, Hooks, Request, Row, SlotSnaps, TapsBuf, VerifyOut, exact_tail_split,
};
use tessera_lower::Wants;
use tessera_speculate_core::dfly::DflySeq;
use tessera_speculate_core::follow::{replay_admit_any, sync_adopt};
use tessera_speculate_draft::DraftBatch;

use crate::spec_len::StepTiming;
use crate::suffix::SuffixState;
use std::time::Instant;
use tessera_engine_hooks::notify_kept;
use tessera_speculate::round::{
    ActiveSeq, At, DualCfg, Host, Launched, Packed, Prefill, Res, Round, RoundDraft, RoundEnd,
    Slot, SlotDraft, Verified, admit_kept_queue, apply_round_timing, dual_ensure_pages,
    dual_ensure_slot_pages, fixed_batch_stats, pack_round_timing, run_prefill_taps,
    sync_round_spec,
};
use tessera_speculate::{
    BatchCore, CostModel, DflyDrafter, LiveDraft, SpecLen, SpecStats, dfly_ring_slack,
    dual_shrink_pool, finish_admit_grow,
};
use tessera_speculate_core::adaptive::{alloc_batch_drafts, taps_slice};
use tessera_speculate_core::pool::Admitted;

tessera_engine_settings::declare_registry!(DFLY_METRICS = "dfly");
tessera_engine_settings::declare_metric!(DFLY_ROUNDS in DFLY_METRICS = Counter "tessera:dfly_rounds_total", "DFly2 verify rounds.");
tessera_engine_settings::declare_metric!(DFLY_DRAFTED in DFLY_METRICS = Counter "tessera:dfly_drafted_total", "DFly2 draft tokens proposed.");
tessera_engine_settings::declare_metric!(DFLY_ACCEPTED in DFLY_METRICS = Counter "tessera:dfly_accepted_total", "DFly2 draft tokens accepted.");
tessera_engine_settings::declare_metric!(DFLY_EMITTED in DFLY_METRICS = Counter "tessera:dfly_emitted_total", "DFly2 tokens emitted (accepted + bonus).");

/// Per-slot state carried across DFly verify rounds.
pub struct DflySlot {
    pub delta: i32,
    pub draft_lps: Vec<f32>,
}

pub struct DflyJob {
    active_idx: usize,
    slot: u32,
    ctx_start: u32,
    ctx_len: usize,
    tap_row_off: usize,
    anchor_row: usize,
    anchor_pos: u32,
    mrope_delta: i32,
    bonus_tok: u32,
    avail: usize,
}

/// Hy4 DFly2 drafter of a batch.
pub struct Dfly<'a> {
    pub(crate) drafter: &'a mut DflyDrafter,
    snaps: SlotSnaps,
    slot_floor: Vec<usize>,
    pub(crate) fed: Vec<usize>,
    valid_from: Vec<usize>,
    pub(crate) peak: Vec<usize>,
    ring_cap: Option<usize>,
    ring_window: Option<usize>,
    follows: bool,
    timing: StepTiming,
}

/// Batched multi-slot Hy4 DFly2 speculative decoder.
pub type BatchDfly<'a> = Round<'a, Dfly<'a>>;

impl Dfly<'_> {
    pub(crate) fn step(
        &mut self,
        target: &mut dyn Hooks,
        seqs: &[DflySeq<'_>],
        wants: Wants,
    ) -> Res<DraftBatch> {
        let out = self.drafter.step_batch_synced(target, seqs, wants, true)?;
        let (block, context) = (self.drafter.block(), self.drafter.context());
        for s in seqs {
            let slot = s.slot as usize;
            self.fed[slot] = s.ctx_start as usize + s.ctx_len;
            let end = (s.anchor_pos as usize + block).min(context);
            self.peak[slot] = self.peak[slot].max(end);
        }
        Ok(out)
    }

    fn save_snap(r: &mut BatchDfly<'_>, slot: u32, (end, n): (usize, usize)) -> Res<()> {
        if end < r.draft.slot_floor[slot as usize] {
            return Ok(());
        }
        let on = r.exact_reuse();
        let res = r.draft.snaps.save(on, r.core.target, slot, (end, n));
        sync_adopt(r.core.target, res)
    }

    /// Feeds the kept verify rows. Drafts at most `avail` tokens.
    fn job(r: &BatchDfly<'_>, (i, v): (usize, &Verified), avail: usize) -> Option<DflyJob> {
        let item = &r.active[i];
        let anchor_pos = v.old_start + v.keep_n;
        if r.draft.fed[item.seq.slot as usize] != v.old_start
            || anchor_pos + r.draft.drafter.block() > r.core.max_ctx
        {
            return None;
        }
        Some(DflyJob {
            active_idx: i,
            slot: item.seq.slot,
            ctx_start: v.old_start as u32,
            ctx_len: v.keep_n,
            tap_row_off: v.off,
            anchor_row: v.keep_n - 1,
            anchor_pos: anchor_pos as u32,
            mrope_delta: item.d.delta,
            bonus_tok: item.seq.anchor,
            avail,
        })
    }

    fn keep_window(r: &BatchDfly<'_>) -> Option<usize> {
        if r.exact_reuse() {
            r.draft.ring_cap
        } else {
            r.draft.ring_window
        }
    }

    fn yoco_tail_for(r: &BatchDfly<'_>, s: &Prefill<i32>) -> usize {
        let tail = r.core.target.yoco_tail();
        if tail == 0 {
            return 0;
        }
        let n = s.request.tokens.len();
        if r.core.draft_off || s.request.max_tokens <= 1 || n > r.core.max_ctx {
            return tail;
        }
        let Some(keep) = Self::keep_window(r) else {
            return 0;
        };
        tail.max(keep.min(n).saturating_add(r.core.target.yoco_tap_back()))
    }

    fn ingests(r: &BatchDfly<'_>, s: &Prefill<i32>, end: usize) -> bool {
        let n = s.request.tokens.len();
        !r.core.draft_off
            && s.request.max_tokens > 1
            && n <= r.core.max_ctx
            && Self::keep_window(r).is_none_or(|keep| end > n.saturating_sub(keep))
    }

    /// Keeps rows and snaps up to the drafter's fed end.
    fn free_slot(r: &mut BatchDfly<'_>, slot: u32, mut history: Vec<u32>) {
        let (len, fed) = (history.len(), r.draft.fed[slot as usize]);
        assert!(fed <= len, "drafter fed {fed} rows past history {len}");
        let floor = std::mem::take(&mut r.draft.slot_floor[slot as usize]);
        let valid_from = r.draft.valid_from[slot as usize];
        let need_from = Self::keep_window(r).map_or(0, |keep| len.saturating_sub(keep));
        let ring_ok = fed == len && valid_from <= need_from;
        let written = r.draft.peak[slot as usize].max(len);
        // Exact state sits at the tail. Lag keeps none.
        let keep = match r.exact_reuse() {
            true if ring_ok => len,
            true => 0,
            false if valid_from == 0 && floor == 0 => fed,
            false => 0,
        };
        history.truncate(keep);
        let mut snaps = r.draft.snaps.take(slot);
        snaps.retain(|&(p, _)| p <= keep);
        let exact = r.exact_reuse().then_some((snaps, 0, written));
        let history = if r.reuse { history } else { Vec::new() };
        r.core.retire(slot, history, exact);
        if let Some(kept) = r.core.kept.as_mut() {
            kept.set_exact_floor(slot, floor);
        }
    }

    pub(crate) fn try_slot_pages(
        r: &mut BatchDfly<'_>,
        slot: u32,
        anchor_pos: usize,
        live_taps: Option<(&mut TapsBuf, usize)>,
    ) -> Result<bool, Error> {
        let need = anchor_pos + r.draft.drafter.block();
        if need > r.core.max_ctx {
            return Ok(false);
        }
        if r.draft.drafter.lanes().is_none() {
            return Ok(true);
        }
        match dual_ensure_slot_pages(&mut r.core, r.draft.drafter, slot, need, live_taps) {
            Ok(()) => Ok(true),
            Err(Error::Kept(tessera_kv::Error::NoRoom(_) | tessera_kv::Error::TierFull)) => {
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }
}

impl<'a> SlotDraft<'a> for Dfly<'a> {
    /// M-RoPE position delta of the prompt.
    type Pre = i32;
    type Slot = DflySlot;

    fn slots(&self) -> usize {
        self.drafter.slots()
    }
    fn reuses(&self) -> bool {
        self.follows
    }
    fn fast(p: &Prefill<i32>) -> bool {
        p.request.fast_greedy()
    }

    fn grow_pool(r: &mut BatchDfly<'a>, min_pages: usize, required: bool) -> Res<bool> {
        finish_admit_grow(&mut r.core, r.draft.drafter, min_pages, required)
    }

    fn shrink_pool(r: &mut BatchDfly<'a>) -> Res<()> {
        dual_shrink_pool(&mut r.core, r.draft.drafter)
    }

    fn admit_local(r: &mut BatchDfly<'a>, busy: bool) -> Res<Vec<Admitted>> {
        admit_kept_queue(&mut r.core, r.draft.drafter, busy, r.reuse)
    }

    fn admit(r: &mut BatchDfly<'a>, admitted: Vec<Admitted>, follower: bool) -> Res<()> {
        r.admit_each(admitted, follower)
    }

    fn verify(r: &mut BatchDfly<'a>) -> Res<()> {
        r.verify_round()
    }

    fn prefill(r: &mut BatchDfly<'a>) -> Res<usize> {
        if r.prefilling
            .iter()
            .any(|s| s.request.prompt_logprobs.is_some())
        {
            return r.prefill_prompt_lp();
        }
        r.prefill_round()
    }

    fn retire(r: &mut BatchDfly<'a>, s: Slot<DflySlot>) {
        if s.seq.live.is_some() {
            Self::live_back(r, s);
        } else {
            Self::free_slot(r, s.seq.slot, s.seq.history);
        }
    }

    fn retire_prefill(r: &mut BatchDfly<'a>, p: Prefill<i32>) {
        r.retire_cancelled(p);
    }

    fn sync_spec(r: &mut BatchDfly<'a>, spec: SpecLen) {
        sync_round_spec(&mut r.cfg, &mut r.active, &mut r.draft.timing, spec);
    }

    fn timing(r: &mut BatchDfly<'a>, timing: Option<(u32, f64)>) {
        apply_round_timing(&mut r.cfg, &mut r.active, &mut r.draft.timing, timing);
    }
}

impl<'a> RoundDraft<'a> for Dfly<'a> {
    type Drafter = &'a mut DflyDrafter;
    type Job = DflyJob;

    fn open(
        target: &'a mut dyn Hooks,
        drafter: &'a mut DflyDrafter,
    ) -> Res<(BatchCore<'a>, DualCfg, Self)> {
        let local = if drafter.draft_k() > target.exact_tail_slack() {
            Err(Error::Stateful)
        } else {
            let tap_ok = match target.tap_width() {
                None => Err(Error::Taps),
                Some(w) if w != drafter.tap_width() => Err(Error::Rows),
                Some(_) => Ok(()),
            };
            tap_ok.and_then(|()| {
                let no_tier = target.lanes().is_none_or(|l| !l.tiered())
                    && drafter.lanes().is_none_or(|l| !l.tiered());
                let ok = no_tier
                    && match (target.lanes(), drafter.lanes()) {
                        (Some(tl), Some(dl)) => tl.page == dl.page && dl.pages() >= tl.pages(),
                        (None, Some(dl)) => !dl.shared(),
                        _ => true,
                    };
                ok.then_some(()).ok_or(Error::Rows)
            })
        };
        let ring = dfly_ring_slack(drafter);
        let slack = target.exact_tail_slack().min(ring);
        let peer = [
            drafter.slots(),
            drafter.context(),
            drafter.draft_k(),
            ring,
            drafter.mask_token() as usize,
            drafter.kv_width(),
            drafter.tap_width(),
        ];
        let mut extra = [0; 11];
        extra[0] = drafter.block();
        extra[1] = usize::from(drafter.has_conf());
        let shape = tessera_speculate_core::follow::pool_shape(peer, extra);
        tessera_speculate::check_ranked_pool(target, drafter, shape, local)?;
        // Exact reuse needs slack for one block past the tail.
        let tail = match target.exact_tail_reusable() {
            true => drafter.draft_k() < slack,
            false => ring == usize::MAX,
        };
        // In-place ring reuse keeps each slot fixed.
        let in_place = target.exact_tail_reusable() && slack < usize::MAX;
        let follows = (target.lanes().is_none() || drafter.lanes().is_some() || in_place) && tail;
        let cost = if drafter.has_conf() {
            CostModel::dflash()
        } else {
            CostModel::mtp()
        };
        let (mut core, mut cfg) = DualCfg::open(
            target,
            drafter.tap_width(),
            drafter.slots(),
            Some(drafter.context()),
            drafter.draft_k(),
            cost,
        )?;
        cfg.adaptive.set_sunk_draft(true);
        core.cap_slack(slack);
        let slots = drafter.slots();
        let (ring_cap, ring_window) = (drafter.ring_cap(), drafter.ring_window());
        let draft = Self {
            drafter,
            snaps: SlotSnaps::new(slots),
            slot_floor: vec![0; slots],
            fed: vec![0; slots],
            valid_from: vec![0; slots],
            peak: vec![0; slots],
            ring_cap,
            ring_window,
            follows,
            timing: StepTiming::default(),
        };
        Ok((core, cfg, draft))
    }

    fn take_knobs(r: &mut BatchDfly<'a>, knob: &dyn Fn(&str, &str) -> Option<usize>) {
        r.cfg.tune_spec_len(knob);
        r.draft.timing = *r.cfg.spec_len.timing();
    }

    fn swap_knobs(r: &mut BatchDfly<'a>) {
        let timing = r.draft.timing;
        r.retune_spec_len(&timing);
    }

    fn tail_split(r: &BatchDfly<'a>) -> usize {
        usize::from(r.exact_reuse()) * exact_tail_split(r.core.target)
    }

    fn yoco_tail(r: &BatchDfly<'a>, s: &Prefill<i32>) -> usize {
        Self::yoco_tail_for(r, s)
    }

    fn grow(r: &mut BatchDfly<'a>, rows: &[Row]) -> Res<()> {
        dual_ensure_pages(&mut r.core, r.draft.drafter, rows)
    }

    fn taps_at(r: &BatchDfly<'a>, s: &Prefill<i32>, end: usize) -> bool {
        end == s.request.tokens.len() || Self::ingests(r, s, end)
    }

    fn launch(
        r: &mut BatchDfly<'a>,
        rows: &[Row],
        packed: &[Packed<i32>],
    ) -> Res<Option<Launched>> {
        if r.fill_if_no_taps(rows, packed, |d| &mut d.slot_floor)? {
            return Ok(None);
        }
        let finals = packed
            .iter()
            .filter(|s| s.pos0 + s.len == s.seq.request.tokens.len());
        // Sampled, logprob, or thinking-limited finals pick on the host.
        let host = finals.clone().any(|s| !s.seq.request.fast_greedy());
        if host {
            let picks: Vec<u32> = finals.map(|s| (s.off + s.len - 1) as u32).collect();
            let (logits, vocab, taps) = r.core.target.logits_local(rows, &picks, true, false)?;
            let taps = taps.expect("taps were asked for");
            return Ok(Some((Vec::new(), taps, Some((logits, vocab)))));
        }
        let (ids, taps) =
            run_prefill_taps(r.core.target, rows, packed, |s| s.request.tokens.len())?;
        Ok(Some((ids, taps, None)))
    }

    fn sampler(r: &BatchDfly<'a>, request: &Request) -> Sampler {
        Sampler::of(request).with_residual(r.core.residual_verify)
    }

    fn feed(r: &mut BatchDfly<'a>, s: &Packed<i32>, taps: Option<&mut TapsBuf>) -> Res<()> {
        let n = s.seq.request.tokens.len();
        let end = s.pos0 + s.len;
        Self::save_snap(r, s.seq.slot, (end, n))?;
        let slot = s.seq.slot as usize;
        if !Self::ingests(r, &s.seq, end) {
            if r.draft.fed[slot] == s.pos0 {
                r.draft.fed[slot] = end;
                r.draft.valid_from[slot] = end;
            }
            return Ok(());
        }
        let Some(taps) = taps else {
            return Ok(());
        };
        if r.draft.fed[slot] == s.pos0 && n <= r.core.max_ctx && s.len > 0 {
            let tap_w = r.cfg.tap_width;
            if Self::try_slot_pages(r, s.seq.slot, end, Some((taps, tap_w)))? {
                let seq = DflySeq {
                    slot: s.seq.slot,
                    ctx_start: s.pos0 as u32,
                    ctx_len: s.len,
                    taps: taps_slice(taps, s.off, s.len, tap_w),
                    anchor_row: s.len - 1,
                    anchor_pos: end as u32,
                    mrope_delta: s.seq.d,
                    bonus_tok: r.draft.drafter.mask_token(),
                };
                r.draft.step(r.core.target, &[seq], Wants::NONE)?;
            }
        }
        Ok(())
    }

    fn activate(
        r: &mut BatchDfly<'a>,
        mut act: ActiveSeq,
        mdelta: i32,
        (pos0, off, len): At,
        _taps: &TapsBuf,
        _host: &mut Host,
    ) -> Res<Option<DflyJob>> {
        if act.live.is_none() {
            Self::save_snap(r, act.slot, (act.start, act.start))?;
        }
        let suf_cfg = r
            .core
            .suffix
            .when(act.guided.is_none() && act.request.min_tokens == 0);
        act.suffix = SuffixState::new(suf_cfg, &act.history);
        let draft_k = r.draft.drafter.draft_k();
        let avail = if r.core.draft_off {
            0
        } else {
            act.room(r.core.max_ctx)
                .min(draft_k)
                .min(r.cfg.spec_len.max_k())
        };
        let spec = r.cfg.spec_len.fresh();
        let mut rates = r.cfg.adaptive.new_slot();
        rates.scan(r.cfg.adaptive.tokens(), &[act.anchor]);
        let active_idx = r.active.len();
        let job = (!r.core.draft_off
            && avail > 0
            && r.draft.fed[act.slot as usize] == pos0
            && act.start + r.draft.drafter.block() <= r.core.max_ctx)
            .then_some(DflyJob {
                active_idx,
                slot: act.slot,
                ctx_start: pos0 as u32,
                ctx_len: len,
                tap_row_off: off,
                anchor_row: len - 1,
                anchor_pos: act.start as u32,
                mrope_delta: mdelta,
                bonus_tok: act.anchor,
                avail,
            });
        r.active.push(Slot {
            seq: act,
            spec,
            rates,
            d: DflySlot {
                delta: mdelta,
                draft_lps: Vec::new(),
            },
        });
        Ok(job)
    }

    fn trim(r: &mut BatchDfly<'a>) -> bool {
        r.active
            .iter_mut()
            .fold(false, |t, s| t | s.seq.suffix.trim(&mut s.seq.drafts))
    }

    fn draft(
        r: &mut BatchDfly<'a>,
        jobs: Vec<DflyJob>,
        taps: &mut TapsBuf,
        _host: Host,
    ) -> Res<()> {
        Self::run_draft(r, jobs, taps, None).map(|_| ())
    }
    fn free(r: &mut BatchDfly<'a>, slot: u32, history: Vec<u32>, _peak: usize) {
        Self::free_slot(r, slot, history);
    }

    fn drop_slot(r: &mut BatchDfly<'a>, slot: u32) {
        r.draft.slot_floor[slot as usize] = 0;
        r.draft.fed[slot as usize] = 0;
        r.draft.valid_from[slot as usize] = 0;
        r.draft.peak[slot as usize] = 0;
        let _ = r.draft.snaps.take(slot);
        r.core.retire(slot, Vec::new(), None);
    }

    fn admit_one(
        r: &mut BatchDfly<'a>,
        mut item: Admitted,
        follower: bool,
    ) -> Res<Option<Prefill<i32>>> {
        let tokens = &item.request.tokens;
        let adopt = std::mem::take(&mut item.adopt);
        let exact = r.exact_reuse();
        let ok = r.reuse
            && !r.core.target.has_slot_visual(item.slot)
            && item.request.prompt_logprobs.is_none();
        let limit = usize::from(ok) * tokens.len().saturating_sub(1);
        let adopt = replay_admit_any(
            r.core.kept.as_mut(),
            &mut *r.core.target,
            (item.slot, &item.request, limit, adopt),
            (follower, exact),
        )?;
        // The store keeps target rows only.
        let skip = match (r.core).restore_store(item.slot, &tokens[..adopt.skip], adopt.skip) {
            Ok(s) => s,
            Err(err) => {
                if follower {
                    r.core.drop_follower(item.slot);
                }
                return Err(err);
            }
        };
        let adopted = (r.draft.snaps).adopt(r.core.target, item.slot, adopt, &tokens[..skip]);
        if let Err(err) = sync_adopt(&mut *r.core.target, adopted) {
            let _ = r.draft.snaps.take(item.slot);
            if follower {
                r.core.drop_follower(item.slot);
            }
            return Err(err);
        }
        r.draft.slot_floor[item.slot as usize] = 0;
        r.draft.fed[item.slot as usize] = skip;
        r.draft.valid_from[item.slot as usize] = if skip == 0 {
            0
        } else {
            Self::keep_window(r).map_or(0, |keep| skip.saturating_sub(keep))
        };
        r.draft.peak[item.slot as usize] = skip;
        notify_kept(&mut item.sink, skip);
        let d = item.mrope_delta;
        Ok(Some(Prefill {
            slot: item.slot,
            request: item.request,
            sink: item.sink,
            pos: skip,
            start_pos: skip,
            prompt_lp_sent: 0,
            d,
        }))
    }

    fn observe<'s>(d: &'s DflySlot, _spec: &SpecLen) -> (bool, Option<&'s [f32]>) {
        (
            true,
            (!d.draft_lps.is_empty()).then_some(d.draft_lps.as_slice()),
        )
    }

    fn verified(s: &mut Slot<DflySlot>, v: &Verified) {
        s.d.draft_lps.clear();
        DFLY_ROUNDS.add(1);
        DFLY_DRAFTED.add(v.k as u64);
        DFLY_ACCEPTED.add(v.accepted as u64);
        DFLY_EMITTED.add((v.accepted + 1) as u64);
    }

    fn after_verify(
        r: &mut BatchDfly<'a>,
        (i, v, _): (usize, &Verified, usize),
        _out: &mut VerifyOut,
        _taps: &TapsBuf,
        _host: &mut Host,
    ) -> Res<Option<DflyJob>> {
        if r.core.draft_off {
            return Ok(None);
        }
        let (draft_k, item) = (r.draft.drafter.draft_k(), &r.active[i]);
        let avail = item
            .seq
            .room(r.core.max_ctx)
            .min(draft_k)
            .min(r.cfg.spec_len.max_k());
        if avail == 0 && !(r.reuse || item.seq.live.is_some()) {
            return Ok(None);
        }
        Ok(Self::job(r, (i, v), avail))
    }

    fn ended(r: &BatchDfly<'a>, v: (usize, &Verified)) -> Res<Option<DflyJob>> {
        if r.core.draft_off {
            return Ok(None);
        }
        Ok(Self::job(r, v, 0).filter(|_| r.reuse || r.active[v.0].seq.live.is_some()))
    }

    fn finish(r: &mut BatchDfly<'a>, end: RoundEnd<'_, DflyJob>) -> Res<()> {
        let RoundEnd {
            rows,
            verify_ms,
            verify_cold,
            jobs,
            taps,
            finished,
            ..
        } = end;
        let (s_count, block) = (r.active.len(), r.draft.drafter.block());
        let (adaptive, any_fin) = (r.cfg.spec_len.is_adaptive(), finished.iter().any(|&f| f));
        let (any_draft, steady_all) = (!jobs.is_empty(), jobs.len() == s_count && !any_fin);
        let cold0 = (
            r.draft.drafter.core.runner.cold_events(),
            r.core.target.runner().cold_events(),
        );
        let draft_ms = Self::run_draft(r, jobs, taps, Some(finished))?;
        let draft_cold = (
            r.draft.drafter.core.runner.cold_events(),
            r.core.target.runner().cold_events(),
        ) != cold0;
        if adaptive && !any_fin && crate::is_lead(&*r.core.target) {
            r.cfg.pending_timing = pack_round_timing(
                (s_count, rows, block, block),
                (adaptive, any_draft, steady_all, verify_cold, draft_cold),
                (verify_ms, draft_ms),
            );
        }
        Ok(())
    }
}

impl<'a> Dfly<'a> {
    fn run_draft(
        r: &mut BatchDfly<'a>,
        jobs: Vec<DflyJob>,
        taps: &mut TapsBuf,
        finished: Option<&[bool]>,
    ) -> Res<f64> {
        let tap_w = r.cfg.tap_width;
        let mut run = Vec::with_capacity(jobs.len());
        for job in jobs {
            if Self::try_slot_pages(r, job.slot, job.anchor_pos as usize, Some((taps, tap_w)))? {
                run.push(job);
            }
        }
        if run.is_empty() {
            r.warm_ple(finished);
            return Ok(0.0);
        }
        r.warm_ple_rows(finished, false);
        let (wants, cap, mut at) = (r.draft.drafter.draft_wants(), r.draft.drafter.context(), 0);
        let mut raw = Vec::with_capacity(run.len());
        let mut draft_ms = 0.0;
        while at < run.len() {
            let (mut end, mut sum) = (at, 0usize);
            while end < run.len() && (end == at || sum + run[end].ctx_len <= cap) {
                sum += run[end].ctx_len;
                end += 1;
            }
            let slice = &run[at..end];
            let seqs: Vec<DflySeq<'_>> = slice
                .iter()
                .map(|job| DflySeq {
                    slot: job.slot,
                    ctx_start: job.ctx_start,
                    ctx_len: job.ctx_len,
                    taps: taps_slice(taps, job.tap_row_off, job.ctx_len, tap_w),
                    anchor_row: job.anchor_row,
                    anchor_pos: job.anchor_pos,
                    mrope_delta: job.mrope_delta,
                    bonus_tok: job.bonus_tok,
                })
                .collect();
            let any = slice.iter().any(|j| j.avail > 0);
            let slice_wants = if any { wants } else { Wants::NONE };
            let t0 = Instant::now();
            let res = r.draft.step(r.core.target, &seqs, slice_wants);
            let batched = sync_adopt(r.core.target, res)?;
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            draft_ms += ms;
            if crate::is_lead(&*r.core.target) {
                SpecStats::record_draft_ms(ms);
            }
            raw.extend(batched);
            at = end;
        }
        Self::assign_drafts(r, &run, raw, finished);
        let dead = finished.map_or(0, |f| f.iter().filter(|&&b| b).count());
        let (live, cap) = (
            r.active.len().saturating_sub(dead),
            r.core
                .slack
                .min(r.draft.drafter.context())
                .saturating_sub(1),
        );
        let batch_cost = live > 1 && r.cfg.spec_len.is_adaptive();
        let (mut batch_rows, mut batch_exp) = (0usize, 0.0f64);
        for (idx, it) in r.active.iter().enumerate() {
            if !batch_cost || finished.is_some_and(|f| f[idx]) {
                continue;
            }
            let k = it.seq.drafts.len();
            batch_rows += 1 + k;
            batch_exp +=
                r.cfg
                    .adaptive
                    .expected_slot_seeded(&it.rates, &it.spec, &it.d.draft_lps, k);
        }
        for job in run.iter().filter(|j| j.avail > 0) {
            let slim = r
                .core
                .suffix_room(&r.active[job.active_idx].seq, live)
                .min(cap);
            let it = &mut r.active[job.active_idx];
            let lp = (!it.d.draft_lps.is_empty()).then_some(it.d.draft_lps.as_slice());
            let s = &mut it.seq;
            if batch_cost {
                if let Some((ext, add_exp)) = s.suffix.stitch_batch(
                    (&s.history, &[s.anchor]),
                    &mut s.drafts,
                    (&it.spec, lp, slim),
                    (&r.cfg.adaptive, batch_rows, batch_exp),
                ) {
                    batch_rows += ext;
                    batch_exp += add_exp;
                }
            } else {
                s.suffix.stitch(
                    (&s.history, &[s.anchor]),
                    &mut s.drafts,
                    (&it.spec, lp, slim),
                );
            }
        }
        r.warm_ple(finished);
        Ok(draft_ms)
    }

    fn assign_drafts(
        r: &mut BatchDfly<'a>,
        jobs: &[DflyJob],
        raw: DraftBatch,
        finished: Option<&[bool]>,
    ) {
        if !r.cfg.spec_len.is_adaptive() || (jobs.len() == 1 && r.active.len() == 1) {
            for (job, (mut drafts, lps)) in jobs.iter().zip(raw) {
                let item = &mut r.active[job.active_idx];
                item.d.draft_lps = lps.unwrap_or_default();
                let lp = (!item.d.draft_lps.is_empty()).then_some(item.d.draft_lps.as_slice());
                let k = item.spec.choose(lp, job.avail, drafts.len());
                drafts.truncate(k);
                item.seq.drafts = drafts;
            }
            return;
        }
        let mut in_jobs = vec![false; r.active.len()];
        jobs.iter().for_each(|j| in_jobs[j.active_idx] = true);
        let fixed = fixed_batch_stats(&r.cfg, &r.active, r.core.max_ctx, &in_jobs, finished);
        let items: Vec<_> = jobs
            .iter()
            .zip(&raw)
            .map(|(job, (d, lp))| {
                let it = &r.active[job.active_idx];
                let avail = d.len().min(job.avail).min(it.spec.max_k());
                (&it.rates, &it.spec, avail, lp.as_deref())
            })
            .collect();
        let ks = alloc_batch_drafts(&mut r.cfg.adaptive, fixed, &items);
        for ((job, (mut drafts, lps)), k) in jobs.iter().zip(raw).zip(ks) {
            let item = &mut r.active[job.active_idx];
            item.d.draft_lps = lps.unwrap_or_default();
            drafts.truncate(k);
            item.seq.drafts = drafts;
        }
    }
}
