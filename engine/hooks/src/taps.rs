//! Tapped states on device or host.

use crate::sample::Sampler;
use crate::{Error, Request};
use std::ops::Range;
use tessera_lower::Slot;
use tessera_run::{Drawn, Error as RunError, NO_DRAFT, Run, VerifyRow};

/// Tapped states on device or host, row-major f32.
pub enum TapsBuf {
    Device { slot: Slot, addr: u64, rows: usize },
    Host(Vec<f32>),
}

/// Borrowed tap rows on device or host.
#[derive(Clone, Copy)]
pub enum TapsIn<'a> {
    Device {
        addr: u64,
        rows: usize,
        stride: usize,
    },
    Host(&'a [f32]),
}

impl TapsBuf {
    pub fn as_in(&self) -> TapsIn<'_> {
        self.as_in_from(0, 0)
    }

    pub fn as_in_from(&self, skip: usize, width: usize) -> TapsIn<'_> {
        match self {
            TapsBuf::Device { addr, rows, .. } => {
                let (s, off) = (skip.min(*rows), (skip.min(*rows) * width * 4) as u64);
                TapsIn::Device {
                    addr: *addr + off,
                    rows: *rows - s,
                    stride: 0,
                }
            }
            TapsBuf::Host(v) => TapsIn::Host(&v[(skip * width).min(v.len())..]),
        }
    }

    pub fn keep_rows(&mut self, keep: usize, width: usize) {
        match self {
            TapsBuf::Device { rows, .. } => *rows = keep,
            TapsBuf::Host(v) => v.truncate(keep * width),
        }
    }

    pub fn into_host(self, runner: &dyn Run, width: usize) -> Result<Vec<f32>, Error> {
        match self {
            TapsBuf::Host(v) => Ok(v),
            TapsBuf::Device { slot, rows, .. } => {
                let raw = runner.read(slot)?;
                let floats = raw.floats().map_err(RunError::from)?;
                Ok(floats[..rows * width].to_vec())
            }
        }
    }
}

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
