//! Rows a live sequence holds, and its rewind marks.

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

struct Saved {
    id: u32,
    len: usize,
    /// Whether recurrent state was saved under this mark.
    snap: bool,
    logits: Option<Vec<f32>>,
    visual: Option<Arc<VisualPrompt>>,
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
        self.tokens.extend_from_slice(rows);
        self.peak = self.peak.max(self.tokens.len());
        self.logits = logits;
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
        (self.tokens, self.logits, self.generating) = (history, None, false);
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

    /// Cuts the rows to `len`, restoring mark `from`.
    pub fn cut(
        &mut self,
        target: &mut dyn Hooks,
        kept: Option<&mut Kept>,
        slot: u32,
        (len, from): (usize, Option<usize>),
    ) -> Result<(), Error> {
        if len > 0 && self.peak - len > target.exact_tail_slack() {
            return Err(Error::Live("the rewind passes the sliding window"));
        }
        let mut logits = None;
        let next_visual = match from.map(|at| &self.marks[at]) {
            Some(m) => {
                let state = MARK_SNAPS + m.id;
                if m.snap && !target.restore_state(slot, slot, state)? {
                    return Err(Error::Live("the state snapshot is gone"));
                }
                logits = m.logits.clone();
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
        self.logits = logits;
        if !self.same_visual(next_visual.as_deref()) {
            target.set_slot_visual(slot, next_visual.as_deref().cloned());
            self.visual = next_visual;
        }
        self.marks.retain(|m| m.len <= len);
        target.clear_state_snaps(slot, &self.keep());
        target.seed_ple(slot, &self.tokens);
        Ok(())
    }

    /// Saves the rows held, and on stateful models their state.
    pub fn mark(&mut self, target: &mut dyn Hooks, slot: u32) -> Result<LiveMark, Error> {
        self.idle()?;
        let len = self.tokens.len();
        let snap = target.stateful() && len > 0;
        if snap && !target.copy_state(slot, MARK_SNAPS + self.next, true)? {
            return Err(Error::Live("no room for the state snapshot"));
        }
        let id = self.next;
        self.marks.push(Saved {
            id,
            len,
            snap,
            logits: self.logits.clone(),
            visual: self.visual.clone(),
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
        target.clear_state_snaps(slot, &self.keep());
        Ok(())
    }

    /// Returns to a mark. Later marks go.
    pub fn rewind(
        &mut self,
        (target, kept): (&mut dyn Hooks, Option<&mut Kept>),
        slot: u32,
        mark: LiveMark,
    ) -> Result<(), Error> {
        let at = self.find(mark)?;
        self.cut(target, kept, slot, (self.marks[at].len, Some(at)))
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
