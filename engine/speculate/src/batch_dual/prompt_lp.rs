//! Bounded prompt-logprobs chunk prefill for speculative batches.

use super::PackedSlice;
use super::round::{Prefill, Res, Round, RoundDraft, SlotDraft};
use tessera_engine_hooks::sample::{
    DEFAULT_PROMPT_LP_MIB, PromptLpPlan, emit_prompt_lps, prompt_lp_chunk, send_done,
};
use tessera_engine_hooks::{
    Error, Reason, Row, TapsBuf, prefill_len, prompt_tail_split, split_len,
};

/// Hooks customizing `run_prompt_lp` for `RoundDraft` and `BatchMtp`.
pub(crate) trait PromptLpHost<'a, D: SlotDraft<'a>> {
    fn tail_split(r: &Round<'a, D>) -> usize;
    fn need_taps(r: &Round<'a, D>, seq: &Prefill<D::Pre>, end: usize) -> bool;
    fn plain_fill(_r: &Round<'a, D>) -> bool {
        false
    }
    /// Grows KV pages or pauses `seq` on `NoRoom` (returns `None`).
    fn grow(
        r: &mut Round<'a, D>,
        seq: Prefill<D::Pre>,
        rows: &[Row],
        end: usize,
    ) -> Res<Option<Prefill<D::Pre>>>;
    fn retire(r: &mut Round<'a, D>, seq: Prefill<D::Pre>, end: usize);
    fn feed(
        r: &mut Round<'a, D>,
        seq: Prefill<D::Pre>,
        at: (usize, usize),
        taps: Option<TapsBuf>,
    ) -> Res<Prefill<D::Pre>>;
    fn finish(
        r: &mut Round<'a, D>,
        seq: Prefill<D::Pre>,
        at: (usize, usize),
        logits: &mut [f32],
        taps: Option<TapsBuf>,
    ) -> Res<()>;
}

/// Runs one bounded prompt-logprobs chunk for any speculative batch.
pub(crate) fn run_prompt_lp<'a, D: SlotDraft<'a>, H: PromptLpHost<'a, D>>(
    r: &mut Round<'a, D>,
) -> Res<usize> {
    let idx = r
        .prefilling
        .iter()
        .position(D::lp_due)
        .expect("prompt logprobs seq");
    let seq = r.prefilling.remove(idx).expect("prompt logprobs seq");
    let top_n = seq.request.prompt_logprobs.unwrap_or(0);
    let (n, pos0) = (seq.request.tokens.len(), seq.pos);
    let vocab = r.core.target.vocab().ok_or(Error::Scores)?;
    let mib = r
        .core
        .target
        .knob("batch", "prompt_lp_mib")
        .unwrap_or(DEFAULT_PROMPT_LP_MIB);
    let cap = prompt_lp_chunk(vocab, r.core.prefill_cap(false), mib);
    let bcap = r
        .core
        .target
        .bounded_chunk_cap(seq.slot)
        .unwrap_or(usize::MAX);
    let tail = prompt_tail_split(n, seq.start_pos, H::tail_split(r));
    // The guided final step takes a guided prompt's last row.
    let len = prefill_len(n, pos0, cap.min(bcap), !D::guided(&seq));
    let len = split_len(n, pos0, len, tail);
    let mut rows = Vec::with_capacity(len);
    crate::spec_loop::span(
        &mut rows,
        seq.slot,
        pos0,
        seq.request.tokens[pos0..pos0 + len].iter().copied(),
    );
    let Some(mut seq) = H::grow(r, seq, &rows, pos0 + len)? else {
        return Ok(0);
    };
    let plan = PromptLpPlan::of(pos0, len, n, seq.request.max_tokens, seq.prompt_lp_sent);
    if plan.pick_n == 0 {
        send_done(Some(Reason::Length), false, &mut seq.sink);
        H::retire(r, seq, pos0);
        return Ok(0);
    }
    let need_taps = H::need_taps(r, &seq, pos0 + len);
    let picks = plan.picks();
    let (mut logits, taps) = if picks.is_empty() {
        let taps = match need_taps {
            true => Some(r.core.target.step_taps_only(&rows)?),
            false => {
                if H::plain_fill(r) {
                    r.core.target.fill_no_taps_local(&rows)?;
                } else {
                    r.core.target.fill_local(&rows)?;
                }
                None
            }
        };
        (Vec::new(), taps)
    } else {
        let (l, _, t) = r
            .core
            .target
            .logits_local(&rows, &picks, need_taps, false)?;
        (l, t)
    };
    let scored_n = plan.scored();
    let ok = if scored_n > 0 {
        let targets = &seq.request.tokens[pos0 + 1 + plan.skip..pos0 + 1 + plan.score_n];
        let emitted = emit_prompt_lps(
            targets,
            &logits[..scored_n * vocab],
            vocab,
            top_n,
            &mut seq.sink,
        );
        seq.prompt_lp_sent = seq.prompt_lp_sent.max(pos0 + plan.score_n);
        emitted
    } else {
        true
    };
    if !ok {
        seq.sink = None;
    }
    if (!ok && r.core.target.rank().is_none()) || (plan.is_last && !plan.need_gen) {
        send_done(
            Some(if ok { Reason::Length } else { Reason::Stop }),
            !ok,
            &mut seq.sink,
        );
        H::retire(r, seq, pos0 + len);
        return Ok(len);
    }
    if !plan.is_last {
        let seq = H::feed(r, seq, (pos0, len), taps)?;
        r.prefilling.push_front(seq);
        return Ok(len);
    }
    let last = &mut logits[scored_n * vocab..(scored_n + 1) * vocab];
    H::finish(r, seq, (pos0, len), last, taps)?;
    Ok(len)
}

pub(crate) struct RoundHost;

impl<'a, D: RoundDraft<'a>> PromptLpHost<'a, D> for RoundHost {
    fn tail_split(r: &Round<'a, D>) -> usize {
        D::tail_split(r)
    }
    fn need_taps(r: &Round<'a, D>, seq: &Prefill<D::Pre>, end: usize) -> bool {
        seq.request.max_tokens > 1 && D::taps_at(r, seq, end)
    }
    fn plain_fill(r: &Round<'a, D>) -> bool {
        D::plain_fill(r)
    }
    fn grow(
        r: &mut Round<'a, D>,
        seq: Prefill<D::Pre>,
        rows: &[Row],
        _end: usize,
    ) -> Res<Option<Prefill<D::Pre>>> {
        D::grow(r, rows)?;
        Ok(Some(seq))
    }
    fn retire(r: &mut Round<'a, D>, seq: Prefill<D::Pre>, end: usize) {
        // Only rows before `end` hold this prompt's KV.
        let mut tokens = seq.request.tokens;
        tokens.truncate(end);
        D::free(r, seq.slot, tokens, end);
    }
    fn feed(
        r: &mut Round<'a, D>,
        seq: Prefill<D::Pre>,
        (pos0, len): (usize, usize),
        mut taps: Option<TapsBuf>,
    ) -> Res<Prefill<D::Pre>> {
        let mut slice = PackedSlice {
            seq,
            pos0,
            off: 0,
            len,
        };
        D::feed(r, &slice, taps.as_mut())?;
        slice.seq.pos = pos0 + len;
        Ok(slice.seq)
    }
    fn finish(
        r: &mut Round<'a, D>,
        seq: Prefill<D::Pre>,
        (pos0, len): (usize, usize),
        logits: &mut [f32],
        taps: Option<TapsBuf>,
    ) -> Res<()> {
        let mut sampler = D::sampler(r, &seq.request);
        let (anchor, lp) = sampler.draw_lp(logits, None, &[], seq.request.logprobs);
        let mut host = None;
        if let Some((act, pre)) = r.accept(seq, sampler, (anchor, lp)) {
            let mut taps = taps.expect("taps requested");
            if let Some(job) = D::activate(r, act, pre, (pos0, 0, len), &taps, &mut host)? {
                D::draft(r, vec![job], &mut taps, host)?;
            }
        }
        Ok(())
    }
}
