//! Tapped states on device or host.

use crate::sample::Sampler;
use crate::spec_len::{DraftAction, SkipCooldown, SpecLen};
use crate::{Error, Request};
use std::ops::Range;
use tessera_run::{Drawn, NO_DRAFT, Run, VerifyRow};

pub use tessera_run::{StagedTaps, TapsBuf, TapsIn};

/// A verify row's pick: device top 1, logits or draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pick {
    Top,
    Host,
    Draw(VerifyRow),
}

impl Pick {
    /// The picks of a request's `drafts` rows from row `at`.
    pub fn of(request: &Request, sampler: &Sampler, drafts: &[u32], at: usize) -> Vec<Pick> {
        let n = drafts.len() + 1;
        if request.fast_greedy() {
            return vec![Pick::Top; n];
        }
        let finite = request.sampling.temperature.is_finite();
        // The device draws plain sampling. The rest reads logits.
        if !finite || request.logprobs.is_some() || request.think.is_some() || sampler.is_gumbel() {
            return vec![Pick::Host; n];
        }
        // Every row redraws with the last of the request's uniforms.
        let sample = sampler.ahead_row(drafts.len());
        let draft = |r: usize| drafts.get(r).copied().unwrap_or(NO_DRAFT);
        let row = |r| Pick::Draw(VerifyRow::new(sample, draft(r), (at + r) as u32));
        (0..n).map(row).collect()
    }

    /// Whether the row reads logits, once device draws are `drew`.
    pub fn host(&self, drew: bool) -> bool {
        matches!(self, Pick::Host) || (!drew && matches!(self, Pick::Draw(_)))
    }

    /// The device draws of `picks`, in row order.
    pub fn draws(picks: &[Pick]) -> Vec<VerifyRow> {
        let draw = |p: &Pick| match p {
            Pick::Draw(row) => Some(*row),
            _ => None,
        };
        picks.iter().filter_map(draw).collect()
    }

    /// The rows from the first to the last host row.
    pub fn span(picks: &[Pick], drew: bool) -> Range<usize> {
        let lo = picks.iter().position(|p| p.host(drew)).unwrap_or(0);
        lo..picks
            .iter()
            .rposition(|p| p.host(drew))
            .map_or(lo, |hi| hi + 1)
    }
}

/// Batched verify outputs: device ids, host logits, or both.
pub enum VerifyOut {
    Ids(Vec<u32>),
    Logits(Vec<f32>, usize),
    /// All ids, logits of rows from `lo` on, and draws.
    Mixed {
        ids: Vec<u32>,
        logits: Vec<f32>,
        vocab: usize,
        lo: usize,
        drawn: Vec<Option<Drawn>>,
    },
}

/// One request's verify rows: ids, logits and width, or draws.
pub enum VerifyRows<'a> {
    Ids(&'a [u32]),
    Logits(&'a mut [f32], usize),
    Drawn(&'a [Option<Drawn>]),
}

impl VerifyOut {
    /// Mixed outputs, with `drawn` at the draw rows of `picks`.
    pub fn mixed(
        (ids, logits): (Vec<u32>, Vec<f32>),
        (vocab, lo): (usize, usize),
        picks: &[Pick],
        drawn: Option<Vec<Drawn>>,
    ) -> Self {
        let mut each = drawn.into_iter().flatten();
        let at = |p: &Pick| matches!(p, Pick::Draw(_)).then(|| each.next()).flatten();
        let drawn = picks.iter().map(at).collect();
        Self::Mixed {
            ids,
            logits,
            vocab,
            lo,
            drawn,
        }
    }

    /// The rows from `off`. Host rows take read logits.
    pub fn rows(&mut self, off: usize, host: bool) -> VerifyRows<'_> {
        match self {
            Self::Logits(logits, vocab) => VerifyRows::Logits(&mut logits[off * *vocab..], *vocab),
            Self::Mixed { drawn, .. } if drawn[off].is_some() => VerifyRows::Drawn(&drawn[off..]),
            Self::Mixed {
                logits, vocab, lo, ..
            } if host => VerifyRows::Logits(&mut logits[(off - *lo) * *vocab..], *vocab),
            Self::Ids(ids) | Self::Mixed { ids, .. } => VerifyRows::Ids(&ids[off..]),
        }
    }
}

/// Per-slot tap-staging and skip cooldown state for `BatchDFlash`.
pub struct BatchSkip {
    pub d_ctx_pos: usize,
    pub staged: StagedTaps,
    pub cooldown: SkipCooldown,
    pub last_action: DraftAction,
    pub batch_throttled: bool,
}

impl BatchSkip {
    /// Starts batch skip state for `slot` at `d_ctx_pos`.
    pub fn new(slot: u32, d_ctx_pos: usize, max_stage_rows: usize) -> Self {
        Self {
            d_ctx_pos,
            staged: StagedTaps::new(slot, max_stage_rows),
            cooldown: SkipCooldown::default(),
            last_action: DraftAction::Run,
            batch_throttled: false,
        }
    }

    /// Resets buffered taps after rebasing `d_base`.
    pub fn rebase(&mut self, stage: &mut dyn Run) {
        self.d_ctx_pos = 0;
        self.staged.release(stage);
    }

    /// Advances `d_ctx_pos` and clears buffered taps after launch.
    pub fn finish_flush(&mut self, stage: &mut dyn Run, d_new: usize) {
        self.d_ctx_pos = d_new;
        self.staged.release(stage);
    }

    /// Reads device `raw_taps` onto host when host jobs need it.
    pub fn host_taps(
        need_host: bool,
        raw_taps: &TapsBuf,
        cached_host: Option<Vec<f32>>,
        runner: &dyn Run,
    ) -> Result<Option<Vec<f32>>, Error> {
        if !need_host {
            return Ok(None);
        }
        let TapsBuf::Device { slot, .. } = raw_taps else {
            return Ok(None);
        };
        match cached_host {
            Some(buf) => Ok(Some(buf)),
            None => {
                let data = runner.read(*slot)?;
                Ok(Some(
                    data.floats().map_err(tessera_run::Error::from)?.to_vec(),
                ))
            }
        }
    }

    /// Updates cooldown and stages taps, returning `Some((d_old, use_pending))`.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_next(
        &mut self,
        spec: &SpecLen,
        (avail, k, accepted): (usize, usize, usize),
        (old_d_pos, fits): (usize, bool),
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        stage: &mut dyn Run,
        target: &dyn Run,
        (off, commit, width): (usize, usize, usize),
    ) -> Result<Option<(usize, bool)>, Error> {
        let throttled = std::mem::take(&mut self.batch_throttled);
        if throttled && k == 0 && self.last_action == DraftAction::Run {
            self.cooldown.clear_zero_streak();
        } else {
            self.cooldown
                .on_step_result(spec, avail, self.last_action, k, accepted);
        }
        if !fits || avail == 0 {
            self.staged.release(stage);
            return Ok(None);
        }
        let action = self.cooldown.decide(spec, avail);
        self.last_action = action;
        if action == DraftAction::Skip {
            self.staged
                .push_slice(stage, target, raw_taps, cached_host, (off, commit, width))?;
            return Ok(None);
        }
        let use_pending = !self.staged.is_empty();
        if use_pending {
            self.staged
                .push_slice(stage, target, raw_taps, cached_host, (off, commit, width))?;
        }
        let d_old = if use_pending {
            self.d_ctx_pos
        } else {
            old_d_pos
        };
        Ok(Some((d_old, use_pending)))
    }

    /// Returns and resets `(d2d_copies, host_fallbacks)` counters.
    pub fn take_stats(&mut self) -> (u64, u64) {
        self.staged.take_stats()
    }
}
