//! Rows a live sequence holds, and its rewind marks.

use crate::taps::TapsBuf;
use crate::{Error, Hooks, Kept, Request, Sink, VisualPrompt, match_key};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Mark snapshots take host ids above every landmark id.
const MARK_SNAPS: u32 = 1 << 16;

/// Tells apart the sequences that held one slot in turn.
static EPOCH: AtomicU32 = AtomicU32::new(0);

/// A live sequence: its slot, and which one held it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveId(u32, u32);

impl LiveId {
    pub fn new(slot: u32, epoch: u32) -> Self {
        Self(slot, epoch)
    }

    pub fn slot(self) -> u32 {
        self.0
    }

    pub fn epoch(self) -> u32 {
        self.1
    }
}

/// A row count a live sequence can rewind to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveMark(u32);

/// Engine batches that keep pinned live sequences.
pub trait LiveBatch {
    fn live_open(&mut self) -> Result<LiveId, Error>;
    fn live_set_visual(
        &mut self,
        id: LiveId,
        tokens: &[u32],
        visual: Option<Arc<VisualPrompt>>,
    ) -> Result<usize, Error>;
    fn live_peek(&self, id: LiveId, ids: &[u32]) -> Result<Vec<f32>, Error>;
    fn live_mark(&mut self, id: LiveId) -> Result<LiveMark, Error>;
    fn live_release(&mut self, id: LiveId, mark: LiveMark) -> Result<(), Error>;
    fn live_rewind(&mut self, id: LiveId, mark: LiveMark) -> Result<(), Error>;
    fn live_generate(&mut self, id: LiveId, request: Request, sink: Sink) -> Result<(), Error>;
    fn live_cancel(&mut self, id: LiveId) -> Result<(), Error>;
    fn live_close(&mut self, id: LiveId);
}

/// Delegates `LiveBatch` methods to inherent methods on `$ty`.
#[macro_export]
macro_rules! impl_live_batch {
    ([$($generics:tt)*] $ty:ty $(where $($bound:tt)*)?) => {
        impl<$($generics)*> $crate::LiveBatch for $ty $(where $($bound)*)? {
            fn live_open(&mut self) -> Result<$crate::LiveId, $crate::Error> {
                Self::live_open(self)
            }
            fn live_set_visual(
                &mut self,
                id: $crate::LiveId,
                tokens: &[u32],
                visual: Option<std::sync::Arc<$crate::VisualPrompt>>,
            ) -> Result<usize, $crate::Error> {
                Self::live_set_visual(self, id, tokens, visual)
            }
            fn live_peek(&self, id: $crate::LiveId, ids: &[u32]) -> Result<Vec<f32>, $crate::Error> {
                Self::live_peek(self, id, ids)
            }
            fn live_mark(&mut self, id: $crate::LiveId) -> Result<$crate::LiveMark, $crate::Error> {
                Self::live_mark(self, id)
            }
            fn live_release(
                &mut self,
                id: $crate::LiveId,
                mark: $crate::LiveMark,
            ) -> Result<(), $crate::Error> {
                Self::live_release(self, id, mark)
            }
            fn live_rewind(
                &mut self,
                id: $crate::LiveId,
                mark: $crate::LiveMark,
            ) -> Result<(), $crate::Error> {
                Self::live_rewind(self, id, mark)
            }
            fn live_generate(
                &mut self,
                id: $crate::LiveId,
                request: $crate::Request,
                sink: $crate::Sink,
            ) -> Result<(), $crate::Error> {
                Self::live_generate(self, id, request, sink)
            }
            fn live_cancel(&mut self, id: $crate::LiveId) -> Result<(), $crate::Error> {
                Self::live_cancel(self, id)
            }
            fn live_close(&mut self, id: $crate::LiveId) {
                Self::live_close(self, id)
            }
        }
    };
}

/// Validates live `tokens` and visual span bounds.
pub fn check_live_input(
    tokens: &[u32],
    visual: Option<Arc<VisualPrompt>>,
) -> Result<Option<Arc<VisualPrompt>>, Error> {
    if tokens.is_empty() {
        return Err(Error::Live("no tokens"));
    }
    let visual = visual.filter(|v| !v.spans.is_empty());
    if let Some(v) = &visual
        && v.spans.iter().any(|s| {
            s.pos
                .checked_add(s.len)
                .is_none_or(|e| e as usize > tokens.len())
        })
    {
        return Err(Error::Live("visual span passes the prompt"));
    }
    Ok(visual)
}

/// Tracks one live slot's DFlash context window.
#[derive(Clone, Copy, Debug, Default)]
pub struct LiveDf {
    pub d_base: usize,
    pub d_ctx_pos: usize,
    pub d_peak: usize,
}

impl LiveDf {
    /// Adjusts the window after target truncates to `keep`.
    pub fn cut(&mut self, keep: usize, has_tap: bool, sw: Option<usize>) {
        if keep == 0 {
            *self = Self::default();
            return;
        }
        let want = if has_tap { keep - 1 } else { keep };
        let in_range = want >= self.d_base && self.d_base + self.d_ctx_pos >= want;
        let next = want.saturating_sub(self.d_base);
        let sw_ok = sw.is_none_or(|w| self.d_peak.saturating_sub(next) <= w);
        if in_range && sw_ok {
            self.d_ctx_pos = next;
        } else {
            *self = Self {
                d_base: want,
                d_ctx_pos: 0,
                d_peak: 0,
            };
        }
    }

    /// Updates window state when a live answer returns.
    pub fn finish(&mut self, len: usize, d_base: usize, d_ctx_pos: usize, peak: usize) {
        let end = d_base + d_ctx_pos;
        if len > 0 && (end == len || end + 1 == len) {
            *self = Self {
                d_base,
                d_ctx_pos,
                d_peak: self.d_peak.max(d_ctx_pos).max(peak),
            };
        } else {
            *self = Self {
                d_base: len.saturating_sub(1),
                d_ctx_pos: 0,
                d_peak: 0,
            };
        }
    }
}

struct Saved {
    id: u32,
    len: usize,
    /// Whether recurrent state was saved under this mark.
    snap: bool,
    logits: Option<Vec<f32>>,
    visual: Option<Arc<VisualPrompt>>,
    tap: Option<Vec<f32>>,
}

/// The rows a slot holds, and what rewinds them.
pub struct Live {
    epoch: u32,
    tokens: Vec<u32>,
    visual: Option<Arc<VisualPrompt>>,
    /// Most rows held. Sliding rings wrap past it.
    peak: usize,
    /// Logits after the last row between answers.
    logits: Option<Vec<f32>>,
    /// Tap row after the last held token.
    tap: Option<Vec<f32>>,
    marks: Vec<Saved>,
    next: u32,
    generating: bool,
}

impl Default for Live {
    fn default() -> Self {
        Self {
            epoch: EPOCH.fetch_add(1, Relaxed),
            tokens: Vec::new(),
            visual: None,
            peak: 0,
            logits: None,
            tap: None,
            marks: Vec::new(),
            next: 0,
            generating: false,
        }
    }
}

impl Live {
    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn visual(&self) -> Option<&VisualPrompt> {
        self.visual.as_deref()
    }

    pub fn tap(&self) -> Option<&[f32]> {
        self.tap.as_deref()
    }

    pub fn take_tap(&mut self) -> Option<Vec<f32>> {
        self.tap.take()
    }

    pub fn bump_peak(&mut self, peak: usize) {
        self.peak = self.peak.max(peak);
    }

    /// Whether `visual` is identical to the held visual prompt.
    pub fn same_visual(&self, visual: Option<&VisualPrompt>) -> bool {
        match (self.visual.as_deref(), visual) {
            (None, None) => true,
            (Some(a), Some(b)) => std::ptr::eq(a, b),
            _ => false,
        }
    }

    pub fn set_visual(&mut self, visual: Option<Arc<VisualPrompt>>) {
        self.visual = visual;
    }

    /// Fails while an answer runs.
    pub fn idle(&self) -> Result<(), Error> {
        match self.generating {
            true => Err(Error::Live("an answer is running")),
            false => Ok(()),
        }
    }

    /// Records rows fed after the held ones.
    pub fn fed(&mut self, rows: &[u32], logits: Option<Vec<f32>>) {
        self.fed_tap(rows, logits, None);
    }

    /// Records fed rows with optional logits and last tap.
    pub fn fed_tap(&mut self, rows: &[u32], logits: Option<Vec<f32>>, tap: Option<Vec<f32>>) {
        self.tokens.extend_from_slice(rows);
        self.peak = self.peak.max(self.tokens.len());
        self.logits = logits;
        self.tap = tap;
    }

    /// The logits an answer starts from.
    pub fn begin(&mut self) -> Result<Vec<f32>, Error> {
        self.idle()?;
        let held = self.logits.clone();
        held.ok_or(Error::Live("no logits: feed rows first"))
    }

    /// An answer is running now.
    pub fn run(&mut self) {
        (self.logits, self.generating) = (None, true);
    }

    /// Takes the rows an ended answer fed.
    pub fn end(&mut self, history: Vec<u32>) {
        self.peak = self.peak.max(history.len());
        (self.tokens, self.logits, self.tap, self.generating) = (history, None, None, false);
    }

    /// Takes ended answer rows, keeping the last tap.
    pub fn end_tapped(&mut self, history: Vec<u32>, peak: usize) {
        self.peak = self.peak.max(history.len()).max(peak);
        (self.tokens, self.logits, self.generating) = (history, None, false);
    }

    /// Captures row `row` of `taps` as the held tap.
    pub fn capture_tap(
        &mut self,
        runner: &dyn tessera_run::Run,
        taps: &TapsBuf,
        row: usize,
        width: usize,
    ) -> Result<(), Error> {
        self.tap = Some(crate::taps::read_tap_row(runner, taps, row, width)?);
        Ok(())
    }

    /// Host snapshot ids for the active marks.
    fn keep(&self) -> Vec<u32> {
        let snaps = self.marks.iter().filter(|m| m.snap);
        snaps.map(|m| MARK_SNAPS + m.id).collect()
    }

    fn find(&self, mark: LiveMark) -> Result<usize, Error> {
        let at = self.marks.iter().position(|m| m.id == mark.0);
        at.ok_or(Error::Live("the mark is gone"))
    }

    /// Rows kept for `tokens` and `visual`, and the mark.
    pub fn plan(
        &self,
        tokens: &[u32],
        visual: Option<&VisualPrompt>,
        stateful: bool,
    ) -> Result<(usize, Option<usize>), Error> {
        let held = self.tokens.len();
        let same = if self.same_visual(visual) {
            let same = self.tokens.iter().zip(tokens);
            same.take_while(|(a, b)| a == b).count()
        } else {
            let new = match_key(tokens, visual).ok_or(Error::Live("invalid visual prompt"))?;
            let old = match_key(&self.tokens, self.visual.as_deref()).unwrap_or_default();
            old.iter().zip(&new).take_while(|(a, b)| a == b).count()
        };
        if same == held && (same < tokens.len() || self.logits.is_some()) {
            return Ok((held, None));
        }
        if !stateful {
            let keep = same.min(tokens.len() - 1);
            let at = self.marks.iter().rposition(|m| m.len == keep);
            return Ok((keep, at));
        }
        // Recurrent state returns only to a mark.
        let at = self.marks.iter().rposition(|m| m.len <= same);
        Ok((at.map_or(0, |at| self.marks[at].len), at))
    }

    /// Whether a cut to `keep` rows stays within ring `slack`.
    pub fn reach(&self, keep: usize, slack: usize) -> bool {
        keep == 0 || self.peak.saturating_sub(keep) <= slack
    }

    /// Cuts the rows to `len`, restoring mark `from`.
    pub fn cut(
        &mut self,
        target: &mut dyn Hooks,
        kept: Option<&mut Kept>,
        slot: u32,
        cut: (usize, Option<usize>),
    ) -> Result<(), Error> {
        let slack = target.exact_tail_slack();
        self.cut_with_slack(target, kept, slot, cut, slack)
    }

    /// Cuts rows to `len` with explicit ring `slack`.
    pub fn cut_with_slack(
        &mut self,
        target: &mut dyn Hooks,
        kept: Option<&mut Kept>,
        slot: u32,
        (len, from): (usize, Option<usize>),
        slack: usize,
    ) -> Result<(), Error> {
        if len > 0 && self.peak - len > slack {
            return Err(Error::Live("the rewind passes the sliding window"));
        }
        let (mut logits, mut tap) = (None, None);
        let next_visual = match from.map(|at| &self.marks[at]) {
            Some(m) => {
                let state = MARK_SNAPS + m.id;
                if m.snap && !target.restore_state_local(slot, slot, state)? {
                    return Err(Error::Live("the state snapshot is gone"));
                }
                logits = m.logits.clone();
                tap = m.tap.clone();
                m.visual.clone()
            }
            None if target.stateful() && len > 0 => {
                return Err(Error::Live("the state returns only to a mark"));
            }
            None if len == 0 => None,
            None => self.visual.clone(),
        };
        if let Some(kept) = kept {
            kept.truncate(slot, len)?;
            if let (Some(pages), Some(lanes)) = (kept.pages(slot), target.lanes_mut()) {
                lanes.set(slot, pages);
            }
        }
        self.tokens.truncate(len);
        if len == 0 {
            self.peak = 0;
        }
        (self.logits, self.tap) = (logits, tap);
        if !self.same_visual(next_visual.as_deref()) {
            target.set_slot_visual(slot, next_visual.as_deref().cloned());
            self.visual = next_visual;
        }
        self.marks.retain(|m| m.len <= len);
        target.clear_state_snaps_local(slot, &self.keep());
        target.seed_ple_local(slot, &self.tokens);
        Ok(())
    }

    /// Saves the rows held, and on stateful models their state.
    pub fn mark(&mut self, target: &mut dyn Hooks, slot: u32) -> Result<LiveMark, Error> {
        self.idle()?;
        let len = self.tokens.len();
        let snap = target.stateful() && len > 0;
        if snap && !target.copy_state_local(slot, MARK_SNAPS + self.next, true)? {
            return Err(Error::Live("no room for the state snapshot"));
        }
        let id = self.next;
        self.marks.push(Saved {
            id,
            len,
            snap,
            logits: self.logits.clone(),
            visual: self.visual.clone(),
            tap: self.tap.clone(),
        });
        self.next += 1;
        Ok(LiveMark(id))
    }

    /// Frees a mark and its snapshot.
    pub fn release(
        &mut self,
        target: &mut dyn Hooks,
        slot: u32,
        mark: LiveMark,
    ) -> Result<(), Error> {
        let at = self.find(mark)?;
        self.marks.remove(at);
        target.clear_state_snaps_local(slot, &self.keep());
        Ok(())
    }

    /// Returns to a mark. Later marks go.
    pub fn rewind(
        &mut self,
        (target, kept): (&mut dyn Hooks, Option<&mut Kept>),
        slot: u32,
        mark: LiveMark,
    ) -> Result<(), Error> {
        let slack = target.exact_tail_slack();
        self.rewind_with_slack(target, kept, slot, mark, slack)
    }

    /// Returns to a mark with explicit ring `slack`.
    pub fn rewind_with_slack(
        &mut self,
        target: &mut dyn Hooks,
        kept: Option<&mut Kept>,
        slot: u32,
        mark: LiveMark,
        slack: usize,
    ) -> Result<(), Error> {
        let at = self.find(mark)?;
        self.cut_with_slack(target, kept, slot, (self.marks[at].len, Some(at)), slack)
    }

    /// The chance of each of `ids` as the next token.
    pub fn peek(&self, ids: &[u32]) -> Result<Vec<f32>, Error> {
        let logits = self.logits.as_ref();
        let logits = logits.ok_or(Error::Live("no logits: feed rows first"))?;
        let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weight = |l: f32| (f64::from(l) - f64::from(top)).exp();
        let total: f64 = logits.iter().map(|&l| weight(l)).sum();
        let mut out = Vec::with_capacity(ids.len());
        for &i in ids {
            let l = logits.get(i as usize);
            let l = l.ok_or(Error::Live("the id is past the vocabulary"))?;
            out.push((weight(*l) / total) as f32);
        }
        Ok(out)
    }
}
