//! Native MTP speculative decoding over a target and MTP drafter.

use crate::SpecStats;
use crate::draft_vocab::DraftVocabState;
use crate::spec_len::{CostModel, SpecLen};
use crate::spec_loop::{SpecReq, run_speculate, spec_entry};
use crate::suffix::{MtpPolicy, SuffixCfg, SuffixState};
use tessera_engine_hooks::{Error, Event, Hooks};
use tessera_lower::Wants;
use tessera_speculate_draft::{MtpDrafter, draft_mtp, split_tail_prefill, warm_solo_ple};

/// Native MTP speculative decoding over a target and MTP pair.
pub struct MtpSpeculate<'a> {
    target: &'a mut dyn Hooks,
    drafter: &'a mut MtpDrafter,
    depth: usize,
    policy: MtpPolicy,
    prefill_chunk: Option<usize>,
}

impl<'a> MtpSpeculate<'a> {
    /// Pairs a tapped target engine with its MTP drafter.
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
        let spec = SpecLen::fixed(depth)
            .with_cost(CostModel::mtp())
            .with_mtp_seeds();
        Ok(Self {
            target,
            drafter,
            depth,
            policy: MtpPolicy {
                spec,
                suffix: SuffixCfg::default(),
            },
            prefill_chunk: None,
        })
    }

    /// Configures adaptive or truncated draft length selection.
    pub fn with_spec_len(mut self, spec_len: SpecLen) -> Self {
        self.policy.spec = spec_len;
        self
    }

    /// Takes runtime speculation knobs.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        self.policy.suffix = SuffixCfg::from_knob(knob);
        self
    }
}

spec_entry!(
    MtpSpeculate<'a>,
    MtpPolicy,
    policy,
    |s, target, req, pol, emit| run_mtp_req(target, s.drafter, s.depth, req, pol, emit)
);

fn run_mtp_req(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    depth: usize,
    req: SpecReq,
    policy: MtpPolicy,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    let (spec, scfg) = (
        policy.spec,
        policy
            .suffix
            .when(req.request.guide.is_none() && req.request.min_tokens == 0),
    );
    let hidden = drafter.hidden();
    let max_ctx = target.context().min(drafter.context());
    run_speculate(
        target,
        drafter,
        req,
        emit,
        |target, drafter, pos, prompt, len, taps| {
            if prompt.len() <= max_ctx {
                let t = &prompt[pos + 1..pos + len + 1];
                drafter.run_taps(target, (0, pos as u32), t, taps.as_in(), Wants::NONE, true)?;
            }
            Ok(())
        },
        |target, drafter, pos, prompt, anchor, taps| {
            let mut hist = prompt.to_vec();
            hist.push(anchor);
            let suffix = SuffixState::new(scfg, &hist);
            let mut vocab = DraftVocabState::new(prompt, target.draft_vocab_cap());
            vocab.observe(&[anchor]);
            let pend: Vec<u32> = prompt[pos + 1..].iter().copied().chain([anchor]).collect();
            let (s, p, t) = split_tail_prefill(target, drafter, 0, pos, pend, taps, hidden)?;
            Ok((s, p, t, spec, None::<Vec<f32>>, vocab, hist, suffix))
        },
        |target,
         drafter,
         (pstart, ptoks, ptaps, spec, last_lp, vocab, hist, suffix),
         start,
         anchor,
         remaining| {
            let flush = |d: &mut MtpDrafter, t: &mut dyn Hooks| {
                d.run_taps(t, (0, *pstart), ptoks, ptaps.as_in(), Wants::NONE, true)
            };
            if remaining == 0 {
                if !ptoks.is_empty() && (*pstart as usize + ptoks.len()) <= max_ctx {
                    flush(drafter, target)?;
                }
                *last_lp = None;
                return Ok(None);
            }
            let room = remaining
                .saturating_sub(1)
                .min(max_ctx.saturating_sub(start + 1));
            let avail = depth.min(spec.max_k()).min(room);
            if avail == 0 {
                return Ok(None);
            }
            let slim = room.min(target.exact_tail_slack());
            if let Some(drafts) = suffix.peek_direct(hist, slim) {
                flush(drafter, target)?;
                suffix.set_direct(drafts.len());
                *last_lp = None;
                warm_solo_ple(target, 0, start, anchor, &drafts);
                return Ok(Some(drafts));
            }
            let (mut drafts, lp) = draft_mtp(
                target,
                drafter,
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
            if suffix.extend(hist, &mut drafts, slim) {
                warm_solo_ple(target, 0, start, anchor, &drafts);
            }
            *last_lp = lp;
            Ok(Some(drafts))
        },
        |_,
         _,
         (pending_start, pending_tokens, pending_taps, spec, last_lp, vocab, hist, suffix),
         start,
         (spec_n, spec_acc),
         commit,
         posterior,
         mut taps,
         stats| {
            if spec_n > 0 {
                let (mk, ma) = suffix.observe(spec_n, spec_acc);
                spec.observe(mk, ma, (mk > 0).then_some(last_lp.as_deref()).flatten());
                stats.mtp_steps += usize::from(mk > 0);
            }
            hist.extend_from_slice(&posterior[..commit]);
            vocab.observe(&posterior[..commit]);
            *pending_start = start as u32;
            *pending_tokens = posterior[..commit].to_vec();
            taps.keep_rows(commit, hidden);
            *pending_taps = taps;
            Ok(())
        },
    )
}
