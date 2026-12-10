//! Solo SPMD speculative loop and its request wire.

use crate::spec_len::SpecStats;
use std::time::Instant;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::lanes::{Lanes, decode_patches, encode_patches};
use tessera_engine_hooks::sample::plan::WalkPlan;
use tessera_engine_hooks::sample::{Sampler, Target, accept, take_lp};
use tessera_engine_hooks::{
    EXACT_TAIL_SPLIT, Error, Event, GumbelKey, Head, Hooks, Kept, Reason, Request, Row, SlotSnaps,
    TapsBuf, TokenLogprob, match_key, prefill_len, prompt_tail_split, release_snaps, split_len,
};
use tessera_speculate_core::guided::{GuidedSeq, MAX_FF_BLOCK};

/// Wire tag identifying an SPMD speculative request header.
const SPEC_REQ_TAG: u32 = 1;
/// Wire tag identifying an SPMD Gumbel-coupled request header.
const SPEC_REQ_GUMBEL_TAG: u32 = 2;

/// Rounds between cross-rank FNV-1a determinism and stop checks.
const SYNC_EVERY: usize = 64;

/// Initial FNV-1a seed for cross-rank determinism digests.
pub(crate) const FNV_SEED: u32 = 2166136261;

/// Mixes `v` into an FNV-1a digest `h`.
pub(crate) fn fnv_u32(h: &mut u32, v: u32) {
    for b in v.to_le_bytes() {
        *h = (*h ^ b as u32).wrapping_mul(16777619);
    }
}

/// Appends rows for `tokens` at positions from `start`.
pub(crate) fn span(
    rows: &mut Vec<Row>,
    slot: u32,
    start: usize,
    tokens: impl IntoIterator<Item = u32>,
) {
    for (i, token) in tokens.into_iter().enumerate() {
        rows.push(Row {
            slot,
            token,
            position: (start + i) as u32,
        });
    }
}

/// Speculative request paired with chunk limit and coupling mode.
pub(crate) struct SpecReq {
    pub(crate) request: Request,
    pub(crate) chunk: Option<usize>,
    pub(crate) gumbel: bool,
}

/// Mapped context limit for slot zero on fixed-pool paged targets.
pub(crate) fn solo_max_ctx(target: &dyn Hooks) -> usize {
    let ctx = target.context();
    target
        .lanes()
        .filter(|l| (target.slots() > 1 && l.shared()) || l.split() || l.tiered())
        .map_or(ctx, |l| ctx.min(l.kv_pages() * l.page))
}

/// Maps slot zero for a shared paged pool.
fn solo_cap(target: &mut dyn Hooks) -> usize {
    let ctx = target.context();
    match target.lanes_mut() {
        Some(lanes) if lanes.shared() => ctx.min(lanes.map_solo()),
        Some(lanes) => ctx.min(lanes.pages() * lanes.page),
        None => ctx,
    }
}

/// Validates a request and broadcasts its header once to followers.
pub(crate) fn start_req(
    target: &mut dyn Hooks,
    spec_req: &mut SpecReq,
    emit: &mut dyn FnMut(Event) -> bool,
    extra: impl FnOnce(&mut Writer),
) -> Result<bool, Error> {
    spec_req.request.sampling = spec_req.request.sampling.seeded();
    let request = &spec_req.request;
    if (request.guide.is_some() || request.min_tokens > 0) && target.rank().is_some() {
        return Err(Error::Guided);
    }
    let cap = solo_cap(target);
    if request.tokens.is_empty() || request.tokens.len() > cap {
        let _ = emit(Event::Done(Reason::Context));
        return Ok(false);
    }
    if request.max_tokens == 0 {
        let _ = emit(Event::Done(Reason::Length));
        return Ok(false);
    }
    target.set_slot_visual(0, request.visual.clone());
    if target.rank() == Some(0) {
        let patches = target.lanes().map(Lanes::pending).unwrap_or_default();
        let mut w = Writer(Vec::new());
        let tag = if spec_req.gumbel {
            SPEC_REQ_GUMBEL_TAG
        } else {
            SPEC_REQ_TAG
        };
        w.u32(tag).u32(spec_req.chunk.unwrap_or(0) as u32);
        request.encode(&mut w);
        encode_patches(&mut w, &patches);
        extra(&mut w);
        target.told(&w.0)?;
    }
    Ok(true)
}

type DecodedReq<T> = (SpecReq, Vec<(u32, Vec<u32>)>, T);

fn decode_req<T>(
    bytes: &[u8],
    extra: impl FnOnce(&mut Reader) -> Option<T>,
) -> Option<DecodedReq<T>> {
    let mut r = Reader(bytes);
    let tag = r.u32()?;
    let gumbel = match tag {
        SPEC_REQ_TAG => false,
        SPEC_REQ_GUMBEL_TAG => true,
        _ => return None,
    };
    let chunk = r.u32()? as usize;
    let request = Request::decode(&mut r)?;
    let patches = decode_patches(&mut r)?;
    let policy = extra(&mut r)?;
    let req = SpecReq {
        request,
        chunk: (chunk > 0).then_some(chunk),
        gumbel,
    };
    r.is_empty().then_some((req, patches, policy))
}

/// Decodes rank 0's bytes. Empty bytes dismiss and give None.
pub(crate) fn decode_told<T>(
    told: &[u8],
    decode: impl FnOnce(&[u8]) -> Option<T>,
) -> Result<Option<T>, Error> {
    if told.is_empty() {
        return Ok(None);
    }
    decode(told).ok_or(Error::Wire).map(Some)
}

/// Shared follower outer loop receiving SPMD speculative requests.
pub(crate) fn follow_loop<T>(
    target: &mut dyn Hooks,
    mut decode: impl FnMut(&mut Reader) -> Option<T>,
    mut run: impl FnMut(&mut dyn Hooks, SpecReq, T) -> Result<(), Error>,
) -> Result<(), Error> {
    loop {
        let mine = target.take_held().map_or_else(Vec::new, |p| p.to_bytes());
        let Some(told) = target.told(&mine)? else {
            return Ok(());
        };
        let decoded = decode_told(&told, |b| decode_req(b, &mut decode))?;
        let Some((req, patches, policy)) = decoded else {
            return Ok(());
        };
        if let Some(lanes) = target.lanes_mut()
            && !patches.is_empty()
        {
            lanes.apply(&patches);
        }
        let res = run(target, req, policy);
        target.clear_slot_visual_local(0);
        res?;
    }
}

struct LoopState {
    stats: SpecStats,
    sim_emitted: usize,
    stopped: bool,
    hash: u32,
    sampler: Sampler,
}

impl LoopState {
    /// Takes `id`, and moves the thinking limit past it.
    fn take(
        &mut self,
        request: &Request,
        (id, lp): (u32, Option<TokenLogprob>),
        lead: bool,
        emit: &mut dyn FnMut(Event) -> bool,
    ) -> Option<Reason> {
        self.sampler.saw(&[id]);
        let counts = (&mut self.stats.emitted, &mut self.stopped);
        take_lp(request, &mut self.sim_emitted, counts, id, lp, lead, emit)
    }
}

/// Draft start, anchor and remaining tokens.
type DraftMeta = (usize, u32, usize);
/// Verify start, spec counts, commit rows and verify ms.
type AdvMeta = (usize, (usize, usize), usize, f64);

/// Prompt tail and first anchor after prefill.
pub(crate) struct Prefilled<'p> {
    /// Start row of the last prefill step.
    pub(crate) pos: usize,
    pub(crate) prompt: &'p [u32],
    pub(crate) anchor: u32,
    pub(crate) taps: TapsBuf,
}

/// Drafter driven by the solo speculative loop.
pub(crate) trait SoloDraft {
    /// Draft state for one request.
    type State;

    /// Takes one prefill chunk and its taps.
    fn on_chunk(
        &mut self,
        target: &mut dyn Hooks,
        pos: usize,
        prompt: &[u32],
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error>;

    /// Makes the draft state after the first anchor.
    fn init(&mut self, target: &mut dyn Hooks, at: Prefilled<'_>) -> Result<Self::State, Error>;

    /// Drafts tokens after the anchor, or `None` for no draft.
    fn draft(
        &mut self,
        target: &mut dyn Hooks,
        state: &mut Self::State,
        meta: DraftMeta,
        gkey: Option<GumbelKey>,
    ) -> Result<Option<Vec<u32>>, Error>;

    /// Takes the verified tokens and their taps.
    fn advance(
        &mut self,
        target: &mut dyn Hooks,
        state: &mut Self::State,
        meta: AdvMeta,
        verified: (&[u32], TapsBuf),
        stats: &mut SpecStats,
        logits: Option<(&[f32], usize)>,
    ) -> Result<(), Error>;

    /// Arms tap overlap for the next verify step.
    fn prep_overlap(
        &mut self,
        _state: &Self::State,
        _start: usize,
        _rows: usize,
    ) -> Result<bool, Error> {
        Ok(false)
    }

    /// Takes the tap address when verify taps are ready.
    fn on_taps(&mut self, _addr: u64) -> Result<(), Error> {
        Ok(())
    }

    /// Slot zero's kept rows, when prefix reuse is on.
    fn kept(&mut self) -> Option<&mut SoloKept> {
        None
    }
}

/// Slot zero's finished rows and checkpoints for the next prompt.
pub(crate) struct SoloKept {
    kept: Kept,
    snaps: SlotSnaps,
    exact: bool,
    /// Rows the answer starts on.
    pub(crate) skip: usize,
    /// Tokens of slot zero's rows.
    fed: Vec<u32>,
    /// One past the furthest written row.
    peak: usize,
}

impl SoloKept {
    pub(crate) fn new(target: &dyn Hooks) -> Self {
        let slack = target.exact_tail_slack();
        Self {
            kept: Kept::new(1, target.context()).with_slack(slack),
            snaps: SlotSnaps::new(1),
            exact: target.exact_tail_reusable(),
            skip: 0,
            fed: Vec::new(),
            peak: 0,
        }
    }

    /// Adopts the kept rows `request` starts with. Gives their count.
    pub(crate) fn admit(
        &mut self,
        target: &mut dyn Hooks,
        request: &Request,
    ) -> Result<usize, Error> {
        let tokens = &request.tokens;
        let limit = usize::from(request.visual.is_none()) * tokens.len().saturating_sub(1);
        let adopt = self.kept.admit_any(tokens, limit, (self.exact, 0));
        let adopt = adopt.ok_or(Error::RowPlace)?;
        (self.skip, self.peak) = (adopt.skip, 0);
        self.fed.clear();
        let adopted = self.snaps.adopt(target, 0, adopt, &tokens[..self.skip]);
        if adopted.is_err() {
            self.retire(target, false);
        }
        adopted.map(|_| self.skip)
    }

    /// Stateful split offset for `n` prompt rows.
    fn split(&self, n: usize) -> usize {
        prompt_tail_split(n, self.skip, usize::from(self.exact) * EXACT_TAIL_SPLIT)
    }

    /// Checkpoints slot zero after `end` of `n` prompt rows.
    fn save(&mut self, target: &mut dyn Hooks, end: usize, n: usize) -> Result<(), Error> {
        self.snaps.save(self.exact, target, 0, (end, n))
    }

    /// Notes fed tokens and the furthest written row.
    fn feed(&mut self, tokens: impl IntoIterator<Item = u32>, peak: usize) {
        self.fed.extend(tokens);
        self.peak = self.peak.max(peak);
    }

    /// Keeps the fed rows, or none after a failed answer.
    pub(crate) fn retire(&mut self, target: &mut dyn Hooks, ok: bool) {
        let mut history = std::mem::take(&mut self.fed);
        history.truncate(usize::from(ok) * history.len());
        let cut = target.slot_visual_cut(0, history.len());
        let snaps = self.snaps.take(0);
        if self.exact {
            history.truncate(usize::from(cut >= history.len()) * cut);
            let key = match_key(&history, None).expect("text key");
            self.kept.finish_exact_key(0, key, snaps, (0, self.peak));
        } else {
            history.truncate(cut);
            self.kept.finish(0, history);
        }
        release_snaps(target, Some(&mut self.kept), 0);
    }
}

/// Shared SPMD speculative decode loop for one sequence.
pub(crate) fn run_solo<D: SoloDraft>(
    target: &mut dyn Hooks,
    drafter: &mut D,
    spec_req: SpecReq,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    let ranked = target.rank().is_some();
    let lead = target.rank().is_none_or(|r| r == 0);
    let mut request = spec_req.request;
    let mut st = LoopState {
        stats: SpecStats::default(),
        sim_emitted: 0,
        stopped: false,
        hash: FNV_SEED,
        sampler: Sampler::of(&request).with_gumbel(spec_req.gumbel),
    };
    let sampling = !request.fast_greedy();
    let mut prompt = std::mem::take(&mut request.tokens);
    let mut guided = GuidedSeq::of(&mut request);
    let done = 'run: {
        if let Some(g) = &mut guided {
            if let Some(reason) = g.settle(request.logprobs, |id, lp| {
                st.take(&request, (id, lp), lead, emit)
            }) {
                break 'run Some(reason);
            }
            prompt.append(&mut g.take_queue());
        }
        let cap = target.lanes().map_or(target.context(), |l| {
            target.context().min(l.pages() * l.page)
        });
        if prompt.len() > cap {
            break 'run Some(Reason::Context);
        }
        let n = prompt.len();
        let step = spec_req
            .chunk
            .unwrap_or(tessera_engine_settings::FAST_MAX_ROWS)
            .min(n)
            .max(1);
        let need_taps = request.max_tokens - st.sim_emitted > 1;
        let greedy = guided.is_none() && !sampling;
        let (mut pos, split) = drafter.kept().map_or((0, 0), |k| (k.skip, k.split(n)));
        loop {
            let len = split_len(n, pos, prefill_len(n, pos, step, greedy), split);
            if pos + len == n {
                break;
            }
            let mut rows = Vec::with_capacity(len);
            span(&mut rows, 0, pos, prompt[pos..pos + len].iter().copied());
            if need_taps {
                let taps = target.step_taps_only(&rows)?;
                drafter.on_chunk(target, pos, &prompt, len, taps)?;
            } else {
                target.fill_local(&rows)?;
            }
            pos += len;
            if let Some(k) = drafter.kept() {
                k.save(target, pos, n)?;
            }
        }
        let mut last_rows = Vec::with_capacity(n - pos);
        span(&mut last_rows, 0, pos, prompt[pos..].iter().copied());
        let (mut anchor, anchor_lp, taps) = if sampling {
            let (mut logits, _, taps) = target.logits_local(&last_rows, &[0], need_taps, false)?;
            let (allowed, edits, min_left) = match &guided {
                Some(g) => (Some(&g.next().0), &g.next().1[..], g.min_left()),
                None => (
                    None,
                    &[][..],
                    request.min_tokens.saturating_sub(st.sim_emitted),
                ),
            };
            let (id, lp) = st.sampler.draw_lp_held(
                &mut logits,
                allowed,
                edits,
                (&request.stop, min_left),
                request.logprobs,
            );
            (id, lp, taps)
        } else {
            let (id, taps) = match &guided {
                Some(g) => {
                    target.pick_last(&last_rows, &g.greedy_next(target.words()), need_taps)?
                }
                None => {
                    let last = [last_rows.len() as u32 - 1];
                    let (ids, taps) = target.launch_local(
                        &last_rows,
                        &last,
                        Head::Full(None),
                        need_taps,
                        false,
                    )?;
                    (ids[0], taps)
                }
            };
            (id, None, taps)
        };
        if let Some(k) = drafter.kept() {
            k.feed(prompt.iter().copied(), n);
        }
        fnv_u32(&mut st.hash, anchor);
        if let Some(reason) = take_one(
            &mut guided,
            &request,
            &mut st,
            (anchor, anchor_lp),
            lead,
            emit,
        ) {
            break 'run Some(reason);
        }
        if !ranked && st.stopped {
            return Ok(st.stats);
        }
        let max_ctx = solo_max_ctx(target);
        let fixed = guided.as_ref().map_or(0, |g| g.queue().len());
        if let Some(k) = drafter.kept().filter(|_| n + fixed < max_ctx) {
            k.save(target, n, n)?;
        }
        let taps = taps.expect("taps when more tokens follow");
        let at = Prefilled {
            pos,
            prompt: &prompt,
            anchor,
            taps,
        };
        let mut state = drafter.init(target, at)?;
        let mut start = n;
        let mut round = 0usize;
        let q_cap = spec_req
            .chunk
            .unwrap_or(tessera_engine_settings::FAST_MAX_ROWS)
            .min(tessera_lower::RING_CHUNK)
            .min(max_ctx)
            .saturating_sub(1)
            .max(1);
        while st.sim_emitted < request.max_tokens {
            let fixed = guided.as_ref().map_or(0, |g| g.queue().len());
            if start + fixed >= max_ctx {
                break 'run Some(Reason::Context);
            }
            let remaining = request.max_tokens - st.sim_emitted;
            if let Some(g) = &mut guided
                && g.queue().len() > q_cap
            {
                if remaining > 1 {
                    let _ = drafter.draft(target, &mut state, (start, anchor, 0), None)?;
                }
                let take_n = q_cap.min(g.queue().len() - 1).max(1);
                let chunk = g.drain_front(take_n);
                let mut rows = Vec::with_capacity(take_n);
                span(
                    &mut rows,
                    0,
                    start,
                    [anchor]
                        .into_iter()
                        .chain(chunk[..take_n - 1].iter().copied()),
                );
                if remaining > 1 {
                    let taps = target.step_taps_only(&rows)?;
                    let mut discard = SpecStats::default();
                    let meta = (start, (0, 0), take_n, 0.0);
                    let verified = (&chunk[..], taps);
                    drafter.advance(target, &mut state, meta, verified, &mut discard, None)?;
                } else {
                    target.fill_local(&rows)?;
                }
                if let Some(k) = drafter.kept() {
                    k.feed(rows.iter().map(|r| r.token), start + take_n);
                }
                start += take_n;
                anchor = chunk[take_n - 1];
                continue;
            }
            let speculate = guided
                .as_ref()
                .is_none_or(|g| g.can_speculate(target, sampling));
            let draft_rem = if speculate {
                remaining
            } else if remaining > 1 {
                0
            } else {
                1
            };
            let gkey = st.sampler.gumbel_key(0);
            let drafts = drafter.draft(target, &mut state, (start, anchor, draft_rem), gkey)?;
            let unguided_cap = remaining
                .saturating_sub(1)
                .min(max_ctx.saturating_sub(start + 1));
            let max_block = unguided_cap.min(MAX_FF_BLOCK);
            let min_left = request.min_tokens.saturating_sub(st.sim_emitted);
            let ban_stop = request.think.is_none();
            let plan = match &guided {
                Some(g) => g.plan(
                    &*target,
                    drafts.as_deref(),
                    max_block,
                    &request.stop,
                    min_left,
                    ban_stop,
                    sampling,
                ),
                None => {
                    let mut d = drafts.unwrap_or_default();
                    d.truncate(unguided_cap);
                    WalkPlan::unguided(d)
                }
            };
            let block = &plan.tokens;
            let has_spec = plan.has_spec();
            let need_taps = remaining > 1;
            let mut verify = Vec::with_capacity(block.len() + 1);
            span(
                &mut verify,
                0,
                start,
                [anchor].into_iter().chain(block.iter().copied()),
            );
            let (pick_rows, pick_rules) = plan.pick_rows(0);
            let armed = need_taps
                && target.runner().supports_overlap()
                && (sampling || has_spec || guided.is_none())
                && drafter.prep_overlap(&state, start, verify.len())?;
            let mut cb = |addr| drafter.on_taps(addr);
            let tcb = armed.then_some(&mut cb as tessera_engine_hooks::TapCb<'_>);
            let verify_t0 = Instant::now();
            let (v, pr, nt) = (&verify, &pick_rows, need_taps);
            let (accepted, bonus, posterior, block_taps, mut step_lps, v_logits) = if sampling {
                let (mut logits, vocab, taps) =
                    target.logits_local_on_taps(v, pr, (nt, has_spec), tcb)?;
                let (acc, bonus, lps) = match guided.is_some() {
                    true => st.sampler.verify_plan_lps(
                        &plan,
                        fixed,
                        (&request.stop, min_left),
                        &mut logits,
                        vocab,
                        request.logprobs,
                    ),
                    false => {
                        let lp = request.logprobs;
                        st.sampler.verify_lps(block, &mut logits, vocab, &[], 0, lp)
                    }
                };
                let post = block[..acc].iter().copied().chain([bonus]).collect();
                (acc, bonus, post, taps, lps, Some((logits, vocab)))
            } else if !has_spec {
                let (id, taps) = match &guided {
                    Some(_) => target.pick_last(v, &pick_rules[0], nt)?,
                    None => {
                        let (ids, taps) = target.launch_local_on_taps(
                            v,
                            pr,
                            Head::Full(None),
                            (nt, false),
                            tcb,
                        )?;
                        (ids[0], taps)
                    }
                };
                let post = block.iter().copied().chain([id]).collect();
                (block.len(), id, post, taps, Vec::new(), None)
            } else {
                let all: Vec<u32> = (0..v.len() as u32).collect();
                let head = target.head_of(&plan.rules)?;
                let (mut post, taps) =
                    target.launch_local_on_taps(v, &all, head, (nt, true), tcb)?;
                plan.apply_forced(&mut post);
                let (acc, bonus) = accept(block, Target::Ids(&post));
                (acc, bonus, post, taps, Vec::new(), None)
            };
            if has_spec {
                target.commit(accepted + 1)?;
            }
            if let Some(k) = drafter.kept() {
                let fed = verify[..=accepted].iter().map(|r| r.token);
                k.feed(fed, start + verify.len());
            }
            let verify_ms = verify_t0.elapsed().as_secs_f64() * 1e3;
            let (spec_n, spec_acc) = (plan.spec_count(), plan.spec_accepted(accepted));
            if spec_n > 0 && lead && !st.stopped {
                st.stopped = !st.stats.record_emit(spec_n, spec_acc, emit);
            }
            for v in [start as u32, block.len() as u32] {
                fnv_u32(&mut st.hash, v);
            }
            for &d in block {
                fnv_u32(&mut st.hash, d);
            }
            for v in [accepted as u32, bonus] {
                fnv_u32(&mut st.hash, v);
            }
            let ended = match &mut guided {
                Some(g) => g.apply_accepted(
                    &plan,
                    fixed,
                    accepted,
                    bonus,
                    step_lps,
                    request.logprobs,
                    |id, lp| st.take(&request, (id, lp), lead, emit),
                ),
                None => {
                    let mut ended = None;
                    for (idx, id) in block[..accepted].iter().copied().chain([bonus]).enumerate() {
                        let lp = step_lps.get_mut(idx).and_then(Option::take);
                        ended = st.take(&request, (id, lp), lead, emit);
                        if ended.is_some() {
                            break;
                        }
                    }
                    ended
                }
            };
            fnv_u32(&mut st.hash, st.sim_emitted as u32);
            round += 1;
            if ended.is_some() {
                break 'run ended;
            }
            if !ranked && st.stopped {
                return Ok(st.stats);
            }
            if ranked && round.is_multiple_of(SYNC_EVERY) && target.sync(st.stopped, st.hash)? {
                return Ok(st.stats);
            }
            let mut discard = SpecStats::default();
            if let Some(taps) = block_taps {
                let s = if lead && !st.stopped {
                    &mut st.stats
                } else {
                    &mut discard
                };
                let vl = v_logits.as_ref().map(|(l, v)| (l.as_slice(), *v));
                let meta = (start, (spec_n, spec_acc), 1 + accepted, verify_ms);
                drafter.advance(target, &mut state, meta, (&posterior, taps), s, vl)?;
            }
            start += 1 + accepted;
            anchor = bonus;
        }
        None
    };
    if lead && !st.stopped {
        let _ = emit(Event::Done(done.unwrap_or(Reason::Length)));
    }
    target.sync(st.stopped, st.hash)?;
    Ok(st.stats)
}

/// Takes answer token `id`, and moves the guide past it.
fn take_one(
    guided: &mut Option<GuidedSeq>,
    request: &Request,
    st: &mut LoopState,
    (id, lp): (u32, Option<TokenLogprob>),
    lead: bool,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Option<Reason> {
    let Some(g) = guided else {
        return st.take(request, (id, lp), lead, emit);
    };
    g.take_one(id, lp, request.logprobs, |tok, tlp| {
        st.take(request, (tok, tlp), lead, emit)
    })
}
