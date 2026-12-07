//! Shared speculative wire helpers, device copies, and rank transport wrappers.

use crate::dfly::DflyCopy;
use crate::guided::{GuidedSeq, MAX_FF_BLOCK};
use crate::spec_len::SpecStats;
use std::time::Instant;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::gumbel::GumbelKey;
use tessera_engine_hooks::lanes::{Lanes, decode_patches, encode_patches};
use tessera_engine_hooks::sample::plan::WalkPlan;
use tessera_engine_hooks::sample::{Sampler, Target, accept, take_lp};
use tessera_engine_hooks::{
    Error, Event, Head, Hooks, PleRowFormat, PleStore, Reason, Request, Row, TapsBuf, TokenLogprob,
};
use tessera_graph::DimName::Vocab;
use tessera_graph::{Bf16, E4M3, Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::form::writable;
use tessera_lower::{Device, Slot};
use tessera_run::{Error as RunError, Run};

/// Copies `rows` at `dst_row` and pads tail to `pad_to`.
pub fn fill_d2d(runner: &mut dyn Run, dst: Slot, copy: DflyCopy) -> Result<(), Error> {
    let row_bytes = copy.width * 4;
    runner.copy_from(
        dst,
        copy.dst_row * row_bytes,
        copy.src,
        copy.rows * row_bytes,
    )?;
    let end = copy.dst_row + copy.rows;
    if copy.pad_to > end {
        let base = runner.address(dst).ok_or(RunError::Unaddressed(0))?;
        let (tail, mut have) = (end - 1, 1usize);
        let tail_addr = base + (tail * row_bytes) as u64;
        while tail + have < copy.pad_to {
            let chunk = have.min(copy.pad_to - (tail + have));
            runner.copy_from(dst, (tail + have) * row_bytes, tail_addr, chunk * row_bytes)?;
            have += chunk;
        }
    }
    Ok(())
}

/// Wire tag identifying an SPMD speculative request header.
const SPEC_REQ_TAG: u32 = 1;
/// Wire tag identifying an SPMD Gumbel-coupled request header.
const SPEC_REQ_GUMBEL_TAG: u32 = 2;

/// Rounds between cross-rank FNV-1a determinism and stop checks.
const SYNC_EVERY: usize = 64;

/// Initial FNV-1a seed for cross-rank determinism digests.
pub const FNV_SEED: u32 = 2166136261;

/// Mixes `v` into an FNV-1a digest `h`.
pub fn fnv_u32(h: &mut u32, v: u32) {
    for b in v.to_le_bytes() {
        *h = (*h ^ b as u32).wrapping_mul(16777619);
    }
}

/// Appends rows for `tokens` at positions from `start`.
pub fn span(rows: &mut Vec<Row>, slot: u32, start: usize, tokens: impl IntoIterator<Item = u32>) {
    for (i, token) in tokens.into_iter().enumerate() {
        rows.push(Row {
            slot,
            token,
            position: (start + i) as u32,
        });
    }
}

/// Speculative request paired with chunk limit and coupling mode.
pub struct SpecReq {
    pub request: Request,
    pub chunk: Option<usize>,
    pub gumbel: bool,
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
pub fn start_req(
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
    Some((req, patches, policy))
}

/// Shared follower outer loop receiving SPMD speculative requests.
pub fn follow_loop<T>(
    target: &mut dyn Hooks,
    mut decode: impl FnMut(&mut Reader) -> Option<T>,
    mut run: impl FnMut(&mut dyn Hooks, SpecReq, T) -> Result<(), Error>,
) -> Result<(), Error> {
    loop {
        let mine = target.take_held().map_or_else(Vec::new, |p| p.to_bytes());
        let Some(told) = target.told(&mine)? else {
            return Ok(());
        };
        let Some((req, patches, policy)) = decode_req(&told, &mut decode) else {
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

/// Shared SPMD speculative decode loop for all drafters.
#[allow(clippy::too_many_arguments)]
pub fn run_speculate<D, S>(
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
    run_speculate_timed(
        target,
        drafter,
        spec_req,
        emit,
        (
            on_chunk,
            init,
            |t, d, s, st, a, r, _| draft(t, d, s, st, a, r),
            |t: &mut dyn Hooks,
             d: &mut D,
             s: &mut S,
             st: usize,
             acc: (usize, usize),
             c: usize,
             post: &[u32],
             taps: TapsBuf,
             stats: &mut SpecStats,
             _: f64,
             _: Option<(&[f32], usize)>| {
                advance(t, d, s, st, acc, c, post, taps, stats)
            },
        ),
    )
}

/// Shared SPMD speculative decode loop reporting verify duration.
pub fn run_speculate_timed<D, S, C, I, F, A>(
    target: &mut dyn Hooks,
    drafter: &mut D,
    spec_req: SpecReq,
    emit: &mut dyn FnMut(Event) -> bool,
    (mut on_chunk, init, mut draft, mut advance): (C, I, F, A),
) -> Result<SpecStats, Error>
where
    C: FnMut(&mut dyn Hooks, &mut D, usize, &[u32], usize, TapsBuf) -> Result<(), Error>,
    I: FnOnce(&mut dyn Hooks, &mut D, usize, &[u32], u32, TapsBuf) -> Result<S, Error>,
    F: FnMut(
        &mut dyn Hooks,
        &mut D,
        &mut S,
        usize,
        u32,
        usize,
        Option<GumbelKey>,
    ) -> Result<Option<Vec<u32>>, Error>,
    A: FnMut(
        &mut dyn Hooks,
        &mut D,
        &mut S,
        usize,
        (usize, usize),
        usize,
        &[u32],
        TapsBuf,
        &mut SpecStats,
        f64,
        Option<(&[f32], usize)>,
    ) -> Result<(), Error>,
{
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
        let end = match guided.is_some() || sampling {
            true => n - 1,
            false => (n - 1) / step * step,
        };
        let mut pos = 0usize;
        while pos < end {
            let len = step.min(end - pos);
            let mut rows = Vec::with_capacity(len);
            span(&mut rows, 0, pos, prompt[pos..pos + len].iter().copied());
            if need_taps {
                let taps = target.step_taps_only(&rows)?;
                on_chunk(target, drafter, pos, &prompt, len, taps)?;
            } else {
                target.fill_local(&rows)?;
            }
            pos += len;
        }
        let mut last_rows = Vec::with_capacity(n - pos);
        span(&mut last_rows, 0, pos, prompt[pos..].iter().copied());
        let (mut anchor, anchor_lp, taps) = if sampling {
            let (mut logits, _, taps) = target.logits_local(&last_rows, &[0], need_taps, false)?;
            let (allowed, edits, min_left) = guided.as_ref().map_or(
                (
                    None,
                    &[][..],
                    request.min_tokens.saturating_sub(st.sim_emitted),
                ),
                |g| (Some(&g.next().0), &g.next().1[..], g.min_left()),
            );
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
        let taps = taps.expect("taps when more tokens follow");
        let mut state = init(target, drafter, pos, &prompt, anchor, taps)?;
        let mut start = n;
        let mut round = 0usize;
        let q_cap = spec_req
            .chunk
            .unwrap_or(tessera_engine_settings::FAST_MAX_ROWS)
            .min(tessera_lower::RING_CHUNK)
            .min(target.context())
            .saturating_sub(1)
            .max(1);
        while st.sim_emitted < request.max_tokens {
            let fixed = guided.as_ref().map_or(0, |g| g.queue().len());
            if start + fixed >= target.context() {
                break 'run Some(Reason::Context);
            }
            let remaining = request.max_tokens - st.sim_emitted;
            if let Some(g) = &mut guided
                && g.queue().len() > q_cap
            {
                if remaining > 1 {
                    let _ = draft(target, drafter, &mut state, start, anchor, 0, None)?;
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
                    advance(
                        target,
                        drafter,
                        &mut state,
                        start,
                        (0, 0),
                        take_n,
                        &chunk,
                        taps,
                        &mut discard,
                        0.0,
                        None,
                    )?;
                } else {
                    target.fill_local(&rows)?;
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
            let drafts = draft(target, drafter, &mut state, start, anchor, draft_rem, gkey)?;
            let max_block = remaining
                .saturating_sub(1)
                .min(target.context().saturating_sub(start + 1))
                .min(MAX_FF_BLOCK);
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
                None => WalkPlan::unguided(drafts.unwrap_or_default()),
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
            let verify_t0 = Instant::now();
            let (accepted, bonus, posterior, block_taps, mut step_lps, v_logits) = if sampling {
                let (mut logits, vocab, taps) =
                    target.logits_local(&verify, &pick_rows, need_taps, has_spec)?;
                let (acc, bonus, lps) = if guided.is_some() {
                    st.sampler.verify_plan_lps(
                        &plan,
                        fixed,
                        (&request.stop, min_left),
                        &mut logits,
                        vocab,
                        request.logprobs,
                    )
                } else {
                    st.sampler
                        .verify_lps(block, &mut logits, vocab, &[], 0, request.logprobs)
                };
                let post = block[..acc].iter().copied().chain([bonus]).collect();
                (acc, bonus, post, taps, lps, Some((logits, vocab)))
            } else if !has_spec {
                let (id, taps) = match &guided {
                    Some(_) => target.pick_last(&verify, &pick_rules[0], need_taps)?,
                    None => {
                        let (ids, taps) = target.launch_local(
                            &verify,
                            &pick_rows,
                            Head::Full(None),
                            need_taps,
                            false,
                        )?;
                        (ids[0], taps)
                    }
                };
                let post = block.iter().copied().chain([id]).collect();
                (block.len(), id, post, taps, Vec::new(), None)
            } else {
                let all: Vec<u32> = (0..verify.len() as u32).collect();
                let head = target.head_of(&plan.rules)?;
                let (mut post, taps) = target.launch_local(&verify, &all, head, need_taps, true)?;
                plan.apply_forced(&mut post);
                let (acc, bonus) = accept(block, Target::Ids(&post));
                (acc, bonus, post, taps, Vec::new(), None)
            };
            if has_spec {
                target.commit(accepted + 1)?;
            }
            let verify_ms = verify_t0.elapsed().as_secs_f64() * 1e3;
            let spec_n = plan.spec_count();
            let spec_acc = plan.spec_accepted(accepted);
            if spec_n > 0 && lead && !st.stopped {
                st.stopped = !st.stats.record_emit(spec_n, spec_acc, emit);
            }
            fnv_u32(&mut st.hash, start as u32);
            fnv_u32(&mut st.hash, block.len() as u32);
            for &d in block {
                fnv_u32(&mut st.hash, d);
            }
            fnv_u32(&mut st.hash, accepted as u32);
            fnv_u32(&mut st.hash, bonus);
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
            if let Some(block_taps) = block_taps {
                let mut discard = SpecStats::default();
                let stat_ref = if lead && !st.stopped {
                    &mut st.stats
                } else {
                    &mut discard
                };
                let vl = v_logits.as_ref().map(|(l, v)| (l.as_slice(), *v));
                advance(
                    target,
                    drafter,
                    &mut state,
                    start,
                    (spec_n, spec_acc),
                    1 + accepted,
                    &posterior,
                    block_taps,
                    stat_ref,
                    verify_ms,
                    vl,
                )?;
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

/// Expected `(vocab, hidden)` for a graph with a `Role::Ple` input.
pub fn ple_shape(graph: &Graph) -> Result<Option<(usize, usize)>, Error> {
    let Some(port) = graph.entries[0].inputs.iter().find(|p| p.role == Role::Ple) else {
        return Ok(None);
    };
    let hidden = port
        .ty
        .shape
        .0
        .last()
        .and_then(|d| d.value(&graph.dims, &|_| None))
        .map(|n| n as usize)
        .ok_or(Error::Taps)?;
    let vocab = graph
        .dims
        .iter()
        .find(|d| d.name == Vocab)
        .map(|d| d.size.max() as usize)
        .ok_or(Error::Taps)?;
    Ok(Some((vocab, hidden)))
}

/// Validates a direct `PleStore` against `want = (vocab, hidden)`.
pub fn validate_ple(
    want: Option<(usize, usize)>,
    tp_attached: bool,
    store: &mut PleStore,
) -> Result<(), Error> {
    let bad = |msg: String| Error::Ple(std::io::Error::new(std::io::ErrorKind::InvalidInput, msg));
    if tp_attached {
        return Err(bad("dflash TP PLE store cannot be replaced".into()));
    }
    let Some((want_vocab, want_hidden)) = want else {
        return Err(Error::Port {
            entry: 0,
            role: Role::Ple,
        });
    };
    let Some((vocab, hidden, _)) = store.direct_spec() else {
        return Err(bad(
            "dflash requires an unmapped single direct PLE table".into()
        ));
    };
    if vocab != want_vocab || hidden != want_hidden {
        return Err(bad(format!(
            "dflash PLE shape [{vocab}, {hidden}] does not match [{want_vocab}, {want_hidden}]"
        )));
    }
    store.check_extent()?;
    Ok(())
}

/// Host `Role::Ple` activation rounding mode matching device `Gather`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleRound {
    None,
    Bf16Hw,
    Bf16Cuda,
    Bf16Soft,
    Fp8Hw,
    Fp8Soft,
}

/// Resolves the `head`-scope gather output rounding mode once on open.
pub fn ple_round(device: &Device) -> PleRound {
    let act = writable(device.pins.at("head").activations).name();
    let backend = device.platform.backend.as_str();
    let sm = device
        .platform
        .arch
        .strip_prefix("sm_")
        .and_then(|s| s.parse::<u32>().ok());
    match act {
        "bf16" => match backend {
            "host" => PleRound::Bf16Hw,
            "metal" if device.platform.limits.msl_bfloat => PleRound::Bf16Hw,
            "cuda" if sm.is_some_and(|v| v >= 80) => PleRound::Bf16Cuda,
            _ => PleRound::Bf16Soft,
        },
        "fp8" => match backend {
            "host" => PleRound::Fp8Hw,
            "cuda" if sm.is_some_and(|v| v >= 89) => PleRound::Fp8Hw,
            _ => PleRound::Fp8Soft,
        },
        _ => PleRound::None,
    }
}

/// Rounds host `Role::Ple` floats to match device gather output form.
pub fn round_ple(ple: Tensor, fmt: PleRowFormat, mode: PleRound) -> Tensor {
    if mode == PleRound::None || (mode == PleRound::Bf16Soft && fmt == PleRowFormat::Bf16) {
        return ple;
    }
    let Ok(src) = ple.floats() else {
        return ple;
    };
    if fmt == PleRowFormat::Bf16
        && matches!(mode, PleRound::Bf16Hw | PleRound::Bf16Cuda)
        && !src.iter().any(|v| v.is_nan())
    {
        return ple;
    }
    let out: Vec<f32> = match mode {
        PleRound::Bf16Hw => src.iter().map(|&v| f32::from(Bf16::from(v))).collect(),
        PleRound::Bf16Cuda => src
            .iter()
            .map(|&v| {
                if v.is_nan() {
                    f32::from(Bf16(0x7fff))
                } else {
                    f32::from(Bf16::from(v))
                }
            })
            .collect(),
        PleRound::Bf16Soft => src
            .iter()
            .map(|&v| {
                let b = v.to_bits();
                let h = (b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1) >> 16) as u16;
                f32::from(Bf16(h))
            })
            .collect(),
        PleRound::Fp8Hw => src.iter().map(|&v| f32::from(E4M3::from(v))).collect(),
        PleRound::Fp8Soft => src
            .iter()
            .map(|&v| {
                let b = E4M3::from(v).0;
                if (b & 0x7f) == 0x7f {
                    if b & 0x80 != 0 { -480.0 } else { 480.0 }
                } else {
                    f32::from(E4M3(b))
                }
            })
            .collect(),
        PleRound::None => return ple,
    };
    Tensor::f32(ple.shape, out)
}

pub use tessera_run::{SharedSum, SharedTransport};

const PLE_HASH: u64 = 0x9E37_79B9_7F4A_7C15;

fn ple_slot(row: u64, mask: usize) -> usize {
    (row.wrapping_mul(PLE_HASH) as usize) & mask
}

/// Whether every in-vocab token in `tokens` is cached in `tags`.
pub fn ple_all_cached(tags: &[u64], vocab: usize, tokens: &[u32]) -> bool {
    if tags.is_empty() {
        return false;
    }
    let mask = tags.len() - 1;
    tokens.iter().all(|&t| {
        let id = u64::from(t);
        id >= vocab as u64 || tags[ple_slot(id, mask)] == id
    })
}

/// Records `tokens` into the direct-mapped PLE cache tag table.
pub fn ple_mark_cached(
    tags: &mut Vec<u64>,
    seen: &mut Vec<u32>,
    epoch: &mut u32,
    cache_len: usize,
    vocab: usize,
    tokens: &[u32],
) {
    if tags.len() != cache_len {
        tags.clear();
        tags.resize(cache_len, u64::MAX);
        seen.clear();
        seen.resize(cache_len, 0);
        *epoch = 0;
    }
    *epoch = epoch.wrapping_add(1);
    if *epoch == 0 {
        seen.fill(0);
        *epoch = 1;
    }
    let mask = cache_len - 1;
    for &t in tokens {
        let id = u64::from(t);
        if id >= vocab as u64 {
            continue;
        }
        let slot = ple_slot(id, mask);
        if seen[slot] != *epoch {
            seen[slot] = *epoch;
            tags[slot] = id;
        } else if tags[slot] != id {
            tags[slot] = u64::MAX;
        }
    }
}
