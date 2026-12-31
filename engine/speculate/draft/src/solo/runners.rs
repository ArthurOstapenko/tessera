//! Solo MTP, dual DFlash+MTP, and DFly speculative runners.

use super::{Prefilled, SoloDraft, SpecReq, run_solo};
use crate::dual_state::{DualState, DualStep};
use crate::{
    Drafter, MtpDrafter, PagedPool, SoloPool, draft_mtp, split_tail_prefill, warm_solo_ple,
};
use std::sync::Arc;
use std::time::Instant;
use tessera_engine_hooks::{
    Error, Event, GumbelKey, Hooks, TapsBuf, TapsIn, pad_cut, prefill_len, split_len, split_taps,
    yoco_tail_split,
};
use tessera_lower::Wants;
use tessera_speculate_core::draft_vocab::DraftVocabState;
use tessera_speculate_core::dual_selector::DualSelector;
use tessera_speculate_core::follow::{
    check_solo_pair, solo_max_ctx, solo_target_unmanaged, sync_adopt, ttt_observe_solo,
};
use tessera_speculate_core::is_lead;
use tessera_speculate_core::spec_len::{DFlashTiming, SpecLen, SpecStats};
use tessera_speculate_core::suffix::{MtpPolicy, ProgVocab, SuffixCfg, SuffixState};

/// Runs one solo MTP request over `target` and `drafter`.
pub fn run_mtp_req(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    depth: usize,
    policy_spec: &mut SpecLen,
    mut req: SpecReq,
    policy: MtpPolicy,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    let scfg = policy
        .suffix
        .when(!req.guided && req.request.min_tokens == 0);
    let (lim, bad) = (solo_max_ctx(target), solo_target_unmanaged(target));
    let max_ctx = drafter.map_solo_cap(target, lim, bad, depth)?;
    check_solo_pair(target, drafter.hidden(), Some(depth), None, false)?;
    let timing = DFlashTiming::new(target.rank(), req.guided, policy_spec);
    let mut solo = MtpSolo {
        hidden: drafter.hidden(),
        max_ctx,
        drafter,
        depth,
        spec: Some(policy.spec),
        scfg,
        prog_vocab: policy.prog_vocab,
        draft_off: policy.draft_off,
        timing,
        target_cold: target.runner().cold_events(),
        pool: None,
    };
    req.residual = policy.residual;
    let stats = run_solo(target, &mut solo, req, emit)?;
    solo.timing.finish(policy_spec);
    Ok(stats)
}

struct MtpSolo<'a> {
    drafter: &'a mut MtpDrafter,
    depth: usize,
    hidden: usize,
    max_ctx: usize,
    spec: Option<SpecLen>,
    scfg: SuffixCfg,
    prog_vocab: Option<Arc<ProgVocab>>,
    draft_off: bool,
    timing: DFlashTiming,
    target_cold: u64,
    pool: Option<SoloPool>,
}

impl MtpSolo<'_> {
    fn ensure_draft(&mut self, target: &mut dyn Hooks, need: usize) -> Result<bool, Error> {
        SoloPool::ensure_capped(
            &mut self.pool,
            target,
            self.drafter,
            &mut self.max_ctx,
            need,
        )
    }

    fn draft_step(
        &mut self,
        target: &mut dyn Hooks,
        st: &mut MtpState,
        (start, anchor, remaining): (usize, u32, usize),
    ) -> Result<Option<Vec<u32>>, Error> {
        let depth = self.depth;
        let MtpState {
            pstart,
            ptoks,
            ptaps,
            spec,
            last_lp,
            vocab,
            hist,
            suffix,
            ..
        } = st;
        let flush = |d: &mut MtpDrafter, t: &mut dyn Hooks| {
            d.run_taps(t, (0, *pstart), ptoks, ptaps.as_in(), Wants::NONE, true)
        };
        if self.draft_off {
            *last_lp = None;
            let room = remaining
                .saturating_sub(1)
                .min(self.max_ctx.saturating_sub(start + 1));
            let slim = room.min(target.exact_tail_slack());
            if remaining > 0
                && let Some(drafts) = suffix.peek_direct(hist, slim)
            {
                suffix.set_direct(drafts.len());
                warm_solo_ple(target, 0, start, anchor, &drafts);
                return Ok(Some(drafts));
            }
            return Ok(None);
        }
        if remaining == 0 {
            let end = *pstart as usize + ptoks.len();
            if !ptoks.is_empty() && end <= self.max_ctx && self.ensure_draft(target, end)? {
                flush(&mut *self.drafter, target)?;
            }
            *last_lp = None;
            return Ok(None);
        }
        let room = remaining
            .saturating_sub(1)
            .min(self.max_ctx.saturating_sub(start + 1));
        let mut avail = depth.min(spec.max_k()).min(room);
        if avail == 0 {
            return Ok(None);
        }
        let slim = room.min(target.exact_tail_slack());
        if let Some(drafts) = suffix.peek_direct(hist, slim) {
            let end = *pstart as usize + ptoks.len();
            if !ptoks.is_empty() && end <= self.max_ctx && self.ensure_draft(target, end)? {
                flush(&mut *self.drafter, target)?;
            }
            suffix.set_direct(drafts.len());
            *last_lp = None;
            warm_solo_ple(target, 0, start, anchor, &drafts);
            return Ok(Some(drafts));
        }
        let need = (*pstart as usize + ptoks.len()).max(start + avail);
        if !self.ensure_draft(target, need)? {
            let room = remaining
                .saturating_sub(1)
                .min(self.max_ctx.saturating_sub(start + 1));
            avail = depth.min(spec.max_k()).min(room);
            let retry = (*pstart as usize + ptoks.len()).max(start + avail);
            if avail == 0 || !self.ensure_draft(target, retry)? {
                return Ok(None);
            }
        }
        let d_cold0 = (self.drafter.cold_events(), target.runner().cold_events());
        let t0 = Instant::now();
        let (mut drafts, lp) = draft_mtp(
            target,
            &mut *self.drafter,
            spec,
            0,
            *pstart,
            ptoks,
            ptaps,
            None,
            start,
            avail,
            vocab.limit(),
        )?;
        let draft_ms = t0.elapsed().as_secs_f64() * 1e3;
        let d_cold = (self.drafter.cold_events(), target.runner().cold_events()) != d_cold0;
        if is_lead(target) {
            SpecStats::record_draft_ms(draft_ms);
        }
        let mtp_n = drafts.len();
        if !d_cold {
            self.timing.observe_draft_steps(spec, mtp_n, draft_ms);
        }
        if suffix.extend(hist, &mut drafts, slim) {
            warm_solo_ple(target, 0, start, anchor, &drafts);
        }
        *last_lp = lp;
        Ok(Some(drafts))
    }
}

struct MtpState {
    pstart: u32,
    ptoks: Vec<u32>,
    ptaps: TapsBuf,
    spec: SpecLen,
    last_lp: Option<Vec<f32>>,
    vocab: DraftVocabState,
    hist: Vec<u32>,
    suffix: SuffixState,
    rounds: usize,
}

impl SoloDraft for MtpSolo<'_> {
    type State = MtpState;

    fn needs_chunk_taps(&self, _pos: usize, _len: usize, prompt_len: usize) -> bool {
        !self.draft_off && prompt_len <= self.max_ctx
    }

    fn yoco_tail(&self, target: &dyn Hooks, prompt_len: usize, need_taps: bool) -> usize {
        let tail = target.yoco_tail();
        if tail == 0 {
            return 0;
        }
        if !need_taps || self.draft_off || prompt_len > self.max_ctx {
            tail
        } else {
            0
        }
    }

    fn split_spec(
        &self,
        st: &MtpState,
        spec_n: usize,
        spec_acc: usize,
    ) -> ((usize, usize), (usize, usize)) {
        st.suffix.split_counts(spec_n, spec_acc)
    }

    fn solo_pool(&mut self) -> Option<(&mut dyn PagedPool, &mut Option<SoloPool>, &mut usize)> {
        Some((self.drafter, &mut self.pool, &mut self.max_ctx))
    }

    fn on_chunk(
        &mut self,
        target: &mut dyn Hooks,
        pos: usize,
        prompt: &[u32],
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        if !self.draft_off
            && prompt.len() <= self.max_ctx
            && self.ensure_draft(target, prompt.len())?
        {
            let t = &prompt[pos + 1..pos + len + 1];
            let d = &mut *self.drafter;
            d.run_taps(target, (0, pos as u32), t, taps.as_in(), Wants::NONE, true)?;
        }
        Ok(())
    }

    fn init(&mut self, target: &mut dyn Hooks, at: Prefilled<'_>) -> Result<MtpState, Error> {
        let (pos, prompt, anchor) = (at.pos, at.prompt, at.anchor);
        let hidden = self.hidden;
        let spec = self.spec.take().expect("init runs once per request");
        let mut hist = prompt.to_vec();
        hist.push(anchor);
        let suffix = SuffixState::new(self.scfg, &hist).with_prog_vocab(self.prog_vocab.clone());
        let mut vocab = DraftVocabState::new(prompt, target.draft_vocab_cap());
        vocab.observe(&[anchor]);
        let can_init = !self.draft_off
            && prompt.len() <= self.max_ctx
            && self.ensure_draft(target, prompt.len())?;
        let (pstart, ptoks, ptaps) = if !can_init {
            (pos as u32, Vec::new(), TapsBuf::Host(Vec::new()))
        } else {
            let pend: Vec<u32> = prompt[pos + 1..].iter().copied().chain([anchor]).collect();
            split_tail_prefill(target, &mut *self.drafter, 0, pos, pend, at.taps, hidden)?
        };
        self.target_cold = target.runner().cold_events();
        Ok(MtpState {
            pstart,
            ptoks,
            ptaps,
            spec,
            last_lp: None,
            vocab,
            hist,
            suffix,
            rounds: 0,
        })
    }

    fn draft(
        &mut self,
        target: &mut dyn Hooks,
        st: &mut MtpState,
        meta: (usize, u32, usize),
        _: Option<GumbelKey>,
    ) -> Result<Option<Vec<u32>>, Error> {
        let out = self.draft_step(target, st, meta)?;
        self.target_cold = target.runner().cold_events();
        Ok(out)
    }

    fn advance(
        &mut self,
        target: &mut dyn Hooks,
        st: &mut MtpState,
        (start, (spec_n, spec_acc), commit, verify_ms): (usize, (usize, usize), usize, f64),
        (posterior, mut taps): (&[u32], TapsBuf),
        stats: &mut SpecStats,
        _: Option<(&[f32], usize)>,
    ) -> Result<(), Error> {
        let t_cold = target.runner().cold_events();
        let verify_cold = t_cold != self.target_cold;
        self.target_cold = t_cold;
        st.rounds += 1;
        if spec_n > 0 {
            let (mk, ma) = st.suffix.observe(spec_n, spec_acc);
            let lp = (mk > 0).then_some(st.last_lp.as_deref()).flatten();
            st.spec.observe(mk, ma, lp);
            stats.mtp_steps += usize::from(mk > 0);
        }
        if !verify_cold {
            self.timing
                .observe_verify(&mut st.spec, 1 + spec_n, verify_ms);
        }
        self.timing.sync_rank(target, &mut st.spec, st.rounds)?;
        st.hist.extend_from_slice(&posterior[..commit]);
        st.vocab.observe(&posterior[..commit]);
        if self.draft_off {
            return Ok(());
        }
        st.pstart = start as u32;
        st.ptoks = posterior[..commit].to_vec();
        taps.keep_rows(commit, self.hidden);
        st.ptaps = taps;
        Ok(())
    }
}

/// Runs one solo dual DFlash+MTP request over `target`.
pub fn run_dual_req(
    target: &mut dyn Hooks,
    dflash: &mut Drafter,
    mtp: &mut MtpDrafter,
    depth: usize,
    req: SpecReq,
    selector: DualSelector,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    let (d_width, m_width) = (dflash.tap_width(), mtp.hidden());
    let win = dflash.sliding_window();
    let (lim, bad_t) = (solo_max_ctx(target), solo_target_unmanaged(target));
    let mapped = dflash.agree_solo_cfg(target, lim, bad_t)?;
    let m_max_ctx = mtp.map_solo_cap(target, mapped, bad_t, depth)?;
    let need = depth.max(dflash.draft_k());
    check_solo_pair(target, d_width + m_width, Some(depth), Some(need), true)?;
    let mut solo = DualSolo {
        block: dflash.block(),
        d_width,
        m_width,
        total: d_width + m_width,
        max_ctx: mapped,
        m_max_ctx,
        d_ctx: dflash.context(),
        drop_before: win.map_or(0, |w| req.request.tokens.len().saturating_sub(w)),
        depth,
        selector: Some(selector),
        dflash,
        mtp,
        d_pool: None,
        m_pool: None,
    };
    solo.dflash.ttt.reset_slot(0);
    let res = run_solo(target, &mut solo, req, emit);
    solo.dflash.ttt.reset_slot(0);
    res
}

struct DualSolo<'a> {
    dflash: &'a mut Drafter,
    mtp: &'a mut MtpDrafter,
    selector: Option<DualSelector>,
    block: usize,
    d_width: usize,
    m_width: usize,
    total: usize,
    max_ctx: usize,
    m_max_ctx: usize,
    d_ctx: usize,
    drop_before: usize,
    depth: usize,
    d_pool: Option<SoloPool>,
    m_pool: Option<SoloPool>,
}

impl DualSolo<'_> {
    fn ensure_dflash(&mut self, target: &mut dyn Hooks, need: usize) -> Result<bool, Error> {
        SoloPool::ensure_capped(&mut self.d_pool, target, self.dflash, &mut self.d_ctx, need)
    }

    fn ensure_mtp(&mut self, target: &mut dyn Hooks, need: usize) -> Result<bool, Error> {
        SoloPool::ensure_capped(
            &mut self.m_pool,
            target,
            self.mtp,
            &mut self.m_max_ctx,
            need,
        )
    }
}

impl SoloDraft for DualSolo<'_> {
    type State = DualState;

    fn needs_chunk_taps(&self, pos: usize, len: usize, prompt_len: usize) -> bool {
        if prompt_len <= self.m_max_ctx {
            return true;
        }
        pos + len > self.drop_before
            && prompt_len.saturating_sub(self.drop_before) + self.block <= self.d_ctx
    }

    fn yoco_tail(&self, target: &dyn Hooks, prompt_len: usize, need_taps: bool) -> usize {
        let tail = target.yoco_tail();
        if tail == 0 {
            return 0;
        }
        if !need_taps {
            return tail;
        }
        if prompt_len <= self.m_max_ctx {
            return 0;
        }
        let keep = prompt_len.saturating_sub(self.drop_before);
        if keep + self.block > self.d_ctx {
            return tail;
        }
        tail.max(keep.saturating_add(target.yoco_tap_back()))
    }

    fn set_max_ctx(&mut self, max_ctx: usize) {
        self.max_ctx = self.max_ctx.min(max_ctx);
        self.m_max_ctx = self.m_max_ctx.min(max_ctx);
    }

    fn init_pool(&mut self, _target: &mut dyn Hooks, target_max_ctx: usize) -> Result<(), Error> {
        self.set_max_ctx(target_max_ctx);
        let d_pool = SoloPool::bind_drafter(self.dflash);
        let m_pool = SoloPool::bind_drafter(self.mtp);
        self.d_ctx = self.d_ctx.min(d_pool.max_ctx);
        self.m_max_ctx = self.m_max_ctx.min(m_pool.max_ctx);
        self.d_pool = Some(d_pool);
        self.m_pool = Some(m_pool);
        Ok(())
    }

    fn set_managed_pool(&mut self, managed: bool) {
        self.dflash.set_managed_pool(managed);
        self.mtp.set_managed_pool(managed);
    }

    fn on_chunk(
        &mut self,
        target: &mut dyn Hooks,
        pos: usize,
        prompt: &[u32],
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        let (block, d_width, m_width, total) = (self.block, self.d_width, self.m_width, self.total);
        let drop_before = self.drop_before;
        let raw = taps.into_host(target.runner(), total);
        let raw = sync_adopt(target, raw)?;
        let (d_taps, m_taps) = split_taps(&raw, len, d_width, m_width);
        let end = pos + len;
        let d_need = (prompt.len() - drop_before) + block;
        if end > drop_before && d_need <= self.d_ctx && self.ensure_dflash(target, d_need)? {
            let skip = drop_before.saturating_sub(pos);
            let (d_end, d_pos) = (end - drop_before, pos + skip - drop_before);
            let (in_t, w) = (
                TapsIn::Host(&d_taps[skip * d_width..]),
                self.dflash.draft_wants(),
            );
            self.dflash
                .run_taps_synced(target, 0, prompt[end], d_end, d_pos, in_t, w)?;
        }
        if prompt.len() <= self.m_max_ctx && self.ensure_mtp(target, prompt.len())? {
            let shifted = &prompt[pos + 1..end + 1];
            let wants = self.mtp.wants();
            self.mtp.run_taps(
                target,
                (0, pos as u32),
                shifted,
                TapsIn::Host(&m_taps),
                wants,
                true,
            )?;
        }
        Ok(())
    }

    fn init(&mut self, target: &mut dyn Hooks, at: Prefilled<'_>) -> Result<DualState, Error> {
        let (pos, prompt, anchor) = (at.pos, at.prompt, at.anchor);
        let (d_width, m_width, total) = (self.d_width, self.m_width, self.total);
        let drop_before = self.drop_before;
        let selector = self.selector.take().expect("init runs once per request");
        let len = prompt.len() - pos;
        let raw = at.taps.into_host(target.runner(), total);
        let raw = sync_adopt(target, raw)?;
        let (d_all, m_taps) = split_taps(&raw, len, d_width, m_width);
        let skip = drop_before.saturating_sub(pos);
        let (d_pending, d_ctx_pos) = (d_all[skip * d_width..].to_vec(), pos + skip - drop_before);
        let m_tokens: Vec<u32> = prompt[pos + 1..].iter().copied().chain([anchor]).collect();
        Ok(DualState::new(
            selector,
            (drop_before, d_ctx_pos, d_pending),
            (pos as u32, m_tokens, m_taps),
        ))
    }

    fn draft(
        &mut self,
        target: &mut dyn Hooks,
        st: &mut DualState,
        (start, anchor, remaining): (usize, u32, usize),
        _: Option<GumbelKey>,
    ) -> Result<Option<Vec<u32>>, Error> {
        let room = remaining
            .saturating_sub(1)
            .min(self.max_ctx.saturating_sub(start + 1));
        if room == 0 {
            return Ok(None);
        }
        let d_need = (start - self.drop_before) + self.block;
        let can_dflash = start + self.block <= self.max_ctx
            && d_need <= self.d_ctx
            && self.ensure_dflash(target, d_need)?;
        let mut m_room = room.min(self.m_max_ctx.saturating_sub(start + 1));
        let mut can_mtp = m_room > 0;
        if can_mtp && !self.ensure_mtp(target, start + self.depth.min(m_room))? {
            m_room = room.min(self.m_max_ctx.saturating_sub(start + 1));
            can_mtp = m_room > 0 && self.ensure_mtp(target, start + self.depth.min(m_room))?;
        }
        if !can_dflash && !can_mtp {
            return Ok(None);
        }
        let step = DualStep {
            slot: 0,
            start,
            anchor,
            room,
            depth: self.depth.min(m_room),
            max_ctx: self.max_ctx,
            d_ctx: self.d_ctx,
            can_mtp,
            chunk: usize::MAX,
        };
        let (drafts, _) = st.draft(target, &mut *self.dflash, &mut *self.mtp, step)?;
        Ok(Some(drafts))
    }

    fn advance(
        &mut self,
        target: &mut dyn Hooks,
        st: &mut DualState,
        (_, (spec_n, spec_acc), commit, _): (usize, (usize, usize), usize, f64),
        (posterior, block_taps): (&[u32], TapsBuf),
        stats: &mut SpecStats,
        _: Option<(&[f32], usize)>,
    ) -> Result<(), Error> {
        let (dflash, d_width, m_width) = (&mut *self.dflash, self.d_width, self.m_width);
        let total = self.total;
        let raw = block_taps.into_host(target.runner(), total);
        let raw = sync_adopt(target, raw)?;
        let (d_taps, m_taps) = split_taps(&raw, commit, d_width, m_width);
        if !st.selector.use_mtp() {
            ttt_observe_solo(
                &mut dflash.ttt,
                target,
                0,
                None,
                &posterior[..commit],
                spec_n,
                None,
            )?;
        } else {
            dflash.ttt.clear_cached([0]);
        }
        st.observe(
            spec_n,
            spec_acc,
            &posterior[..commit],
            &d_taps,
            &m_taps,
            Some(stats),
        );
        Ok(())
    }
}

/// Hints the next solo prompt-logprobs chunk for background PLE prefetch.
pub(super) fn hint_solo_lp_next(
    target: &mut dyn Hooks,
    prompt: &[u32],
    (pos, len, step, split): (usize, usize, usize, usize),
) {
    let n = prompt.len();
    let next_pos = pos + len;
    if next_pos >= n {
        return;
    }
    let next_len = split_len(n, next_pos, step.min(n - next_pos), split);
    if next_len == 0 {
        return;
    }
    let mut next_rows = Vec::with_capacity(next_len);
    tessera_speculate_core::follow::span(
        &mut next_rows,
        0,
        next_pos,
        prompt[next_pos..next_pos + next_len].iter().copied(),
    );
    target.hint_ple_linear(next_rows);
}

/// Hints the next solo prefill chunk for background PLE prefetch.
pub(super) fn hint_solo_prefill_next<D: SoloDraft>(
    target: &mut dyn Hooks,
    drafter: &D,
    prompt: &[u32],
    next_pos: usize,
    (start_pos, step, yoco_pad, exact): (usize, usize, usize, usize),
    (greedy, pad_cut_on, need_taps): (bool, bool, bool),
) {
    let n = prompt.len();
    if next_pos >= n {
        return;
    }
    let next_take = prefill_len(n, next_pos, step, greedy);
    let next_split = yoco_tail_split(n, start_pos, next_pos, (step, yoco_pad, exact));
    let next_len = split_len(n, next_pos, next_take, next_split);
    let next_len = if pad_cut_on {
        pad_cut(next_len)
    } else {
        next_len
    };
    if next_len == 0 {
        return;
    }
    let mut next_rows = Vec::with_capacity(next_len);
    tessera_speculate_core::follow::span(
        &mut next_rows,
        0,
        next_pos,
        prompt[next_pos..next_pos + next_len].iter().copied(),
    );
    let next_linear =
        next_pos + next_len == n || (need_taps && drafter.needs_chunk_taps(next_pos, next_len, n));
    if next_linear {
        target.hint_ple_linear(next_rows);
    } else {
        target.hint_ple_discard(next_rows);
    }
}
