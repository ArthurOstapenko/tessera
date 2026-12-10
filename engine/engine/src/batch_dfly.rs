//! Multi-slot continuous-batching Hy4 DFly2 speculative decoder.

use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Error, Hooks, Request, Row, TapsBuf, VerifyOut};
use tessera_lower::Wants;
use tessera_speculate::dfly_host::{
    ActiveSeq, Admitted, At, BatchCore, DualCfg, Host, Launched, Packed, Prefill, Res, Round,
    RoundDraft, RoundEnd, Slot, SlotDraft, Verified, admit_dual_queue, dual_ensure_pages,
    dual_ensure_slot_pages, notify_kept, run_prefill_taps, taps_slice,
};
use tessera_speculate::{CostModel, DflyDrafter, SpecLen};
use tessera_speculate_core::dfly::DflySeq;

crate::metric_registry!(DFLY_METRICS = "dfly");
crate::metric!(DFLY_ROUNDS in DFLY_METRICS = Counter "tessera:dfly_rounds_total", "DFly2 verify rounds.");
crate::metric!(DFLY_DRAFTED in DFLY_METRICS = Counter "tessera:dfly_drafted_total", "DFly2 draft tokens proposed.");
crate::metric!(DFLY_ACCEPTED in DFLY_METRICS = Counter "tessera:dfly_accepted_total", "DFly2 draft tokens accepted.");
crate::metric!(DFLY_EMITTED in DFLY_METRICS = Counter "tessera:dfly_emitted_total", "DFly2 tokens emitted (accepted + bonus).");

fn mrope_delta(req: &Request) -> i32 {
    let p_len = req.tokens.len() as u32;
    req.visual
        .as_ref()
        .map_or(0, |v| v.mrope_at(p_len)[0] as i32 - p_len as i32)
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
    drafter: &'a mut DflyDrafter,
}

/// Batched multi-slot Hy4 DFly2 speculative decoder.
pub type BatchDfly<'a> = Round<'a, Dfly<'a>>;

impl Dfly<'_> {
    fn ensure_slot_pages(
        r: &mut BatchDfly<'_>,
        ends: impl Iterator<Item = (u32, usize)>,
    ) -> Result<(), Error> {
        if r.draft.drafter.lanes().is_none() {
            return Ok(());
        }
        let block = r.draft.drafter.draft_k() + 1;
        for (slot, end) in ends {
            let need = (end + block).min(r.core.max_ctx);
            dual_ensure_slot_pages(&mut r.core, r.draft.drafter, slot, need)?;
        }
        Ok(())
    }
}

impl<'a> SlotDraft<'a> for Dfly<'a> {
    /// M-RoPE position delta of the prompt.
    type Pre = i32;
    type Slot = i32;
    const REUSE: bool = false;

    fn slots(&self) -> usize {
        self.drafter.slots()
    }
    fn fast(p: &Prefill<i32>) -> bool {
        p.request.sampling.greedy()
    }

    fn admit_local(r: &mut BatchDfly<'a>, busy: bool) -> Vec<Admitted> {
        admit_dual_queue(&mut r.core, busy, false, |kept, tokens, _| {
            kept.admit(tokens, 0)
        })
        .into_iter()
        .map(|(item, _)| item)
        .collect()
    }

    fn admit(r: &mut BatchDfly<'a>, admitted: Vec<Admitted>, follower: bool) -> Res<()> {
        r.admit_each(admitted, follower)
    }

    fn verify(r: &mut BatchDfly<'a>) -> Res<()> {
        r.verify_round()
    }

    fn prefill(r: &mut BatchDfly<'a>) -> Res<usize> {
        r.prefill_round()
    }

    fn retire(r: &mut BatchDfly<'a>, s: Slot<i32>) {
        r.core.retire(s.seq.slot, Vec::new(), None);
    }
}

impl<'a> RoundDraft<'a> for Dfly<'a> {
    type Drafter = &'a mut DflyDrafter;
    type Job = DflyJob;

    fn open(
        target: &'a mut dyn Hooks,
        drafter: &'a mut DflyDrafter,
    ) -> Res<(BatchCore<'a>, DualCfg, Self)> {
        if drafter.draft_k() > target.exact_tail_slack() {
            return Err(Error::Stateful);
        }
        let (core, cfg) = DualCfg::open(
            target,
            drafter.tap_width(),
            drafter.slots(),
            Some(drafter.context()),
            drafter.draft_k(),
            CostModel::mtp(),
        )?;
        Ok((core, cfg, Self { drafter }))
    }

    fn grow(r: &mut BatchDfly<'a>, rows: &[Row], ends: &[(u32, usize)]) -> Res<()> {
        dual_ensure_pages(&mut r.core, r.draft.drafter, rows)?;
        Self::ensure_slot_pages(r, ends.iter().copied())
    }

    fn launch(
        r: &mut BatchDfly<'a>,
        rows: &[Row],
        packed: &[Packed<i32>],
    ) -> Res<Option<Launched>> {
        let finals = packed
            .iter()
            .filter(|s| s.pos0 + s.len == s.seq.request.tokens.len());
        // Finals the thinking limit binds pick on the host.
        let host = finals.clone().any(|s| {
            let think = s.seq.request.think;
            think.is_some_and(|l| l.binds(l.start()))
        });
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

    fn sampler(_r: &BatchDfly<'a>, request: &Request) -> Sampler {
        Sampler::of(request)
    }

    fn feed(r: &mut BatchDfly<'a>, s: &Packed<i32>, taps: Option<&TapsBuf>) -> Res<()> {
        let taps = taps.expect("DFly prefill always has taps");
        let end = s.pos0 + s.len;
        if s.seq.request.tokens.len() <= r.core.max_ctx && s.len > 0 {
            let seq = DflySeq {
                slot: s.seq.slot,
                ctx_start: s.pos0 as u32,
                ctx_len: s.len,
                taps: taps_slice(taps, s.off, s.len, r.cfg.tap_width),
                anchor_row: s.len - 1,
                anchor_pos: (end - 1) as u32,
                mrope_delta: s.seq.d,
                bonus_tok: r.draft.drafter.mask_token(),
            };
            r.draft.drafter.step_batch(&[seq], Wants::NONE, true)?;
        }
        Ok(())
    }

    fn activate(
        r: &mut BatchDfly<'a>,
        mut act: ActiveSeq,
        mdelta: i32,
        (pos0, off, len): At,
        taps: &TapsBuf,
        _host: &mut Host,
    ) -> Res<Option<DflyJob>> {
        let draft_k = r.draft.drafter.draft_k();
        let avail = act.room(r.core.max_ctx).min(draft_k);
        let spec = r.cfg.spec_len.fresh();
        let mut rates = r.cfg.adaptive.new_slot();
        rates.scan(r.cfg.adaptive.tokens(), &[act.anchor]);
        if avail > 0 && act.start + draft_k < r.core.max_ctx {
            let seq = DflySeq {
                slot: act.slot,
                ctx_start: pos0 as u32,
                ctx_len: len,
                taps: taps_slice(taps, off, len, r.cfg.tap_width),
                anchor_row: len - 1,
                anchor_pos: act.start as u32,
                mrope_delta: mdelta,
                bonus_tok: act.anchor,
            };
            let wants = r.draft.drafter.draft_wants();
            let mut drafts = r
                .draft
                .drafter
                .step_batch(&[seq], wants, true)?
                .pop()
                .unwrap_or_default();
            let k = spec.choose(None, avail, drafts.len());
            drafts.truncate(k);
            act.drafts = drafts;
        }
        r.active.push(Slot {
            seq: act,
            spec,
            rates,
            d: mdelta,
        });
        Ok(None)
    }

    fn draft(r: &mut BatchDfly<'a>, jobs: Vec<DflyJob>, taps: &TapsBuf, _host: Host) -> Res<()> {
        let wants = r.draft.drafter.draft_wants();
        let tap_w = r.cfg.tap_width;
        let seqs: Vec<DflySeq<'_>> = jobs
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
        let batched = r.draft.drafter.step_batch(&seqs, wants, true)?;
        for (job, mut drafts) in jobs.iter().zip(batched) {
            let item = &mut r.active[job.active_idx];
            let k = item.spec.choose(None, job.avail, drafts.len());
            drafts.truncate(k);
            item.seq.drafts = drafts;
        }
        Ok(())
    }
    fn free(r: &mut BatchDfly<'a>, slot: u32, _history: Vec<u32>, _peak: usize) {
        r.core.retire(slot, Vec::new(), None);
    }

    fn admit_one(
        r: &mut BatchDfly<'a>,
        mut item: Admitted,
        follower: bool,
    ) -> Res<Option<Prefill<i32>>> {
        if follower && let Some(kept) = &mut r.core.kept {
            let Some((slot, _)) = kept.admit(&item.request.tokens, 0) else {
                return Err(Error::RowPlace);
            };
            if slot != item.slot {
                kept.finish(slot, Vec::new());
                return Err(Error::RowPlace);
            }
        }
        let skip = r
            .core
            .restore_store(item.slot, &item.request.tokens[..0], 0)?;
        notify_kept(&mut item.sink, skip);
        let d = mrope_delta(&item.request);
        Ok(Some(Prefill {
            slot: item.slot,
            request: item.request,
            sink: item.sink,
            pos: skip,
            start_pos: skip,
            d,
        }))
    }

    fn observe<'s>(_d: &'s i32, _spec: &SpecLen) -> (bool, Option<&'s [f32]>) {
        (true, None)
    }

    fn verified(_s: &mut Slot<i32>, v: &Verified) {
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
        let (draft_k, max_ctx, item) = (r.draft.drafter.draft_k(), r.core.max_ctx, &r.active[i]);
        let avail = item.seq.room(max_ctx).min(draft_k);
        if avail == 0 || item.seq.start + draft_k >= max_ctx {
            return Ok(None);
        }
        Ok(Some(DflyJob {
            active_idx: i,
            slot: item.seq.slot,
            ctx_start: v.old_start as u32,
            ctx_len: 1 + v.accepted,
            tap_row_off: v.off,
            anchor_row: v.accepted,
            anchor_pos: item.seq.start as u32,
            mrope_delta: item.d,
            bonus_tok: item.seq.anchor,
            avail,
        }))
    }

    fn finish(r: &mut BatchDfly<'a>, end: RoundEnd<'_, DflyJob>) -> Res<()> {
        let steady = end.jobs.len() == r.active.len() && !end.finished.iter().any(|&f| f);
        if !end.jobs.is_empty() {
            Self::draft(r, end.jobs, end.taps, end.host)?;
        }
        if r.cfg.spec_len.is_adaptive() && steady && r.core.target.rank().is_none_or(|k| k == 0) {
            let ms = end.started.elapsed().as_secs_f64() * 1e3;
            r.cfg.pending_timing = Some((end.rows as u32, ms));
        }
        Ok(())
    }
}
