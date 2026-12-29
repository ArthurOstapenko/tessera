//! Interval and per-lane hazard index structures for step scheduling.

use crate::hazard::writes;
use crate::plan::{Slot, Step};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Direct-indexed buffer cap before map fallback.
const INLINE_BUFS: usize = 512;
/// Disjoint interval count before `BTreeMap` promotion.
const PROMOTE_AT: usize = 32;
/// Wave size below which linear scan beats indexing.
pub(crate) const WAVE_INDEX_THRESHOLD: usize = 4;

/// Non-empty half-open byte range `[lo, hi)` of `slot`.
#[inline]
pub(crate) fn slot_range(slot: Slot) -> (usize, usize) {
    let lo = slot.offset;
    (lo, lo + slot.bytes().max(1))
}

/// Coalesced `[lo, hi)` byte intervals in one buffer.
#[derive(Default)]
struct WaveIntervals {
    epoch: u32,
    small: Vec<(usize, usize)>,
    large: BTreeMap<usize, usize>,
}

impl WaveIntervals {
    fn reset_if_stale(&mut self, epoch: u32) {
        if self.epoch != epoch {
            self.epoch = epoch;
            self.small.clear();
            if !self.large.is_empty() {
                self.large.clear();
            }
        }
    }

    fn insert(&mut self, epoch: u32, mut lo: usize, mut hi: usize) {
        self.reset_if_stale(epoch);
        if !self.large.is_empty() {
            self.insert_large(lo, hi);
            return;
        }
        if let Some(last) = self.small.last_mut() {
            if lo > last.1 {
                self.small.push((lo, hi));
            } else if lo >= last.0 {
                if hi > last.1 {
                    last.1 = hi;
                }
                return;
            } else {
                let start = self.small.partition_point(|&(_, b)| b < lo);
                let end = start + self.small[start..].partition_point(|&(a, _)| a <= hi);
                if start < end {
                    lo = lo.min(self.small[start].0);
                    hi = hi.max(self.small[end - 1].1);
                    self.small[start] = (lo, hi);
                    if end > start + 1 {
                        self.small.drain(start + 1..end);
                    }
                } else {
                    self.small.insert(start, (lo, hi));
                }
            }
        } else {
            self.small.push((lo, hi));
        }
        if self.small.len() > PROMOTE_AT {
            for (a, b) in self.small.drain(..) {
                self.large.insert(a, b);
            }
        }
    }

    fn insert_large(&mut self, mut lo: usize, mut hi: usize) {
        if let Some((&p_lo, &p_hi)) = self.large.range(..=lo).next_back()
            && p_hi >= lo
        {
            if p_hi >= hi {
                return;
            }
            lo = p_lo;
            hi = hi.max(p_hi);
        }
        let mut remove = Vec::new();
        for (&s_lo, &s_hi) in self.large.range(lo..=hi) {
            if s_lo != lo {
                remove.push(s_lo);
            }
            if s_hi > hi {
                hi = s_hi;
            }
        }
        for k in remove {
            self.large.remove(&k);
        }
        self.large.insert(lo, hi);
    }

    fn overlaps(&self, epoch: u32, lo: usize, hi: usize) -> bool {
        if self.epoch != epoch {
            return false;
        }
        if !self.large.is_empty() {
            return self
                .large
                .range(..hi)
                .next_back()
                .is_some_and(|(_, &b)| b > lo);
        }
        let idx = self.small.partition_point(|&(a, _)| a < hi);
        idx > 0 && self.small[idx - 1].1 > lo
    }
}

/// Active-wave byte intervals per buffer, with O(1) generation resets.
pub(crate) struct BufSpans {
    epoch: u32,
    inline: Vec<WaveIntervals>,
    overflow: HashMap<u32, WaveIntervals>,
}

impl Default for BufSpans {
    fn default() -> Self {
        Self::new()
    }
}

impl BufSpans {
    pub(crate) fn new() -> Self {
        Self {
            epoch: 1,
            inline: Vec::new(),
            overflow: HashMap::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            for entry in &mut self.inline {
                entry.epoch = 0;
            }
            for entry in self.overflow.values_mut() {
                entry.epoch = 0;
            }
        }
    }

    pub(crate) fn insert_slot(&mut self, slot: Slot) {
        let (lo, hi) = slot_range(slot);
        let buf = slot.buffer;
        let idx = buf as usize;
        if idx < INLINE_BUFS {
            if idx >= self.inline.len() {
                self.inline.resize_with(idx + 1, WaveIntervals::default);
            }
            self.inline[idx].insert(self.epoch, lo, hi);
        } else {
            self.overflow
                .entry(buf)
                .or_default()
                .insert(self.epoch, lo, hi);
        }
    }

    pub(crate) fn overlaps_slot(&self, slot: Slot) -> bool {
        let (lo, hi) = slot_range(slot);
        let buf = slot.buffer;
        let idx = buf as usize;
        if idx < INLINE_BUFS {
            self.inline
                .get(idx)
                .is_some_and(|w| w.overlaps(self.epoch, lo, hi))
        } else {
            self.overflow
                .get(&buf)
                .is_some_and(|w| w.overlaps(self.epoch, lo, hi))
        }
    }
}

/// Disjoint `[lo, hi) -> latest_step` partition for one `(lane, buffer)`.
#[derive(Default)]
struct IntervalMaxMap {
    max_step: Option<usize>,
    map: BTreeMap<usize, (usize, usize)>,
}

impl IntervalMaxMap {
    fn insert(&mut self, lo: usize, hi: usize, step: usize, scratch: &mut Vec<usize>) {
        debug_assert!(lo < hi);
        self.max_step = Some(self.max_step.map_or(step, |m| m.max(step)));
        if let Some(entry) = self.map.get_mut(&lo)
            && entry.0 == hi
        {
            entry.1 = step;
            return;
        }
        if let Some((&p_lo, &(p_hi, p_step))) = self.map.range(..lo).next_back()
            && p_hi > lo
        {
            if p_hi > hi {
                if p_step == step {
                    return;
                }
                self.map.insert(p_lo, (lo, p_step));
                self.map.insert(lo, (hi, step));
                self.map.insert(hi, (p_hi, p_step));
                return;
            }
            self.map.insert(p_lo, (lo, p_step));
        }
        scratch.clear();
        let mut tail: Option<(usize, usize)> = None;
        for (&s_lo, &(s_hi, s_step)) in self.map.range(lo..hi) {
            scratch.push(s_lo);
            if s_hi > hi {
                tail = Some((s_hi, s_step));
            }
        }
        for &k in scratch.iter() {
            self.map.remove(&k);
        }
        self.map.insert(lo, (hi, step));
        if let Some((t_hi, t_step)) = tail {
            self.map.insert(hi, (t_hi, t_step));
        }
    }

    fn max_overlap(&self, lo: usize, hi: usize, floor: Option<usize>) -> Option<usize> {
        let cap = self.max_step?;
        if floor.is_some_and(|f| cap <= f) {
            return None;
        }
        if let Some(&(s_hi, s_step)) = self.map.get(&lo)
            && s_hi >= hi
        {
            return floor.is_none_or(|f| s_step > f).then_some(s_step);
        }
        let mut best = floor;
        let mut found = None;
        if let Some((_, &(p_hi, p_step))) = self.map.range(..lo).next_back()
            && p_hi > lo
        {
            if best.is_none_or(|b| p_step > b) {
                best = Some(p_step);
                found = Some(p_step);
                if p_step == cap {
                    return found;
                }
            }
            if p_hi >= hi {
                return found;
            }
        }
        for (_, &(_, s_step)) in self.map.range(lo..hi) {
            if best.is_none_or(|b| s_step > b) {
                best = Some(s_step);
                found = Some(s_step);
                if s_step == cap {
                    break;
                }
            }
        }
        found
    }
}

/// Dense index of written buffers and staged slots.
pub(crate) struct StepIndex {
    written_inline: Vec<u16>,
    written_overflow: HashMap<u32, usize>,
    pub(crate) written_count: usize,
    staged_bufs_inline: Vec<bool>,
    staged_bufs_overflow: HashSet<u32>,
    staged_slots: HashMap<(u32, usize), usize>,
}

impl StepIndex {
    pub(crate) fn build(steps: &[&Step]) -> Self {
        let mut out = Self {
            written_inline: Vec::new(),
            written_overflow: HashMap::new(),
            written_count: 0,
            staged_bufs_inline: Vec::new(),
            staged_bufs_overflow: HashSet::new(),
            staged_slots: HashMap::new(),
        };
        for step in steps {
            if step.kernel.staged().is_some() {
                for w in writes(step) {
                    out.intern_staged(w.buffer, w.offset);
                }
            } else {
                for w in writes(step) {
                    out.intern_written(w.buffer);
                }
            }
        }
        out
    }

    pub(crate) fn staged_count(&self) -> usize {
        self.staged_slots.len()
    }

    fn intern_written(&mut self, buf: u32) {
        let idx = buf as usize;
        if idx < INLINE_BUFS {
            if idx >= self.written_inline.len() {
                self.written_inline.resize(idx + 1, u16::MAX);
            }
            if self.written_inline[idx] == u16::MAX {
                self.written_inline[idx] = self.written_count as u16;
                self.written_count += 1;
            }
        } else {
            let next = self.written_count;
            let _ = self.written_overflow.entry(buf).or_insert_with(|| {
                self.written_count += 1;
                next
            });
        }
    }

    fn intern_staged(&mut self, buf: u32, off: usize) {
        let idx = buf as usize;
        if idx < INLINE_BUFS {
            if idx >= self.staged_bufs_inline.len() {
                self.staged_bufs_inline.resize(idx + 1, false);
            }
            self.staged_bufs_inline[idx] = true;
        } else {
            self.staged_bufs_overflow.insert(buf);
        }
        let next = self.staged_slots.len();
        self.staged_slots.entry((buf, off)).or_insert(next);
    }

    #[inline]
    fn written_buf(&self, buf: u32) -> Option<usize> {
        let idx = buf as usize;
        if idx < INLINE_BUFS {
            let dense = *self.written_inline.get(idx)?;
            (dense != u16::MAX).then_some(dense as usize)
        } else {
            self.written_overflow.get(&buf).copied()
        }
    }

    #[inline]
    fn staged_slot(&self, buf: u32, off: usize) -> Option<usize> {
        let idx = buf as usize;
        let has_buf = if idx < INLINE_BUFS {
            self.staged_bufs_inline.get(idx).copied().unwrap_or(false)
        } else {
            self.staged_bufs_overflow.contains(&buf)
        };
        if !has_buf {
            return None;
        }
        self.staged_slots.get(&(buf, off)).copied()
    }
}

/// Pre-decoded per-step metadata to avoid repeated virtual dispatch.
#[derive(Default)]
pub(crate) struct DecodedStep {
    crosses: bool,
    staged: bool,
    /// `(dense_buf, lo, hi)` for non-staged reads targeting written buffers.
    reads: Vec<(usize, usize, usize)>,
    /// `(dense_buf, lo, hi)` for non-staged writes.
    writes: Vec<(usize, usize, usize)>,
    /// Dense staged-slot IDs touched by reads or writes.
    staged_touched: Vec<usize>,
    /// Dense staged-slot IDs written (populated only when `staged`).
    staged_writes: Vec<usize>,
}

impl DecodedStep {
    pub(crate) fn decode(&mut self, step: &Step, index: &StepIndex) {
        self.crosses = step.kernel.crosses();
        self.staged = step.kernel.staged().is_some();
        self.reads.clear();
        self.writes.clear();
        self.staged_touched.clear();
        self.staged_writes.clear();
        if !index.staged_slots.is_empty() {
            for &r in &step.reads {
                if let Some(sid) = index.staged_slot(r.buffer, r.offset) {
                    self.staged_touched.push(sid);
                }
            }
            for w in writes(step) {
                if let Some(sid) = index.staged_slot(w.buffer, w.offset) {
                    self.staged_touched.push(sid);
                    if self.staged {
                        self.staged_writes.push(sid);
                    }
                }
            }
        }
        if !self.staged {
            for &r in &step.reads {
                if let Some(dbuf) = index.written_buf(r.buffer) {
                    let (lo, hi) = slot_range(r);
                    self.reads.push((dbuf, lo, hi));
                }
            }
            for w in writes(step) {
                if let Some(dbuf) = index.written_buf(w.buffer) {
                    let (lo, hi) = slot_range(w);
                    self.writes.push((dbuf, lo, hi));
                }
            }
        }
    }
}

/// Per-lane hazard history used by [`crate::hazard::LaneSync::plan_with`].
#[derive(Default)]
pub(crate) struct LaneHistory {
    last_cross: Option<usize>,
    last_staged: Option<usize>,
    last_nonstaged_cross: Option<usize>,
    writes: Vec<IntervalMaxMap>,
    reads: Vec<IntervalMaxMap>,
    staged_writes: Vec<Option<usize>>,
    nonstaged_touched: Vec<Option<usize>>,
}

impl LaneHistory {
    pub(crate) fn with_counts(num_bufs: usize, num_staged: usize) -> Self {
        Self {
            writes: (0..num_bufs).map(|_| IntervalMaxMap::default()).collect(),
            reads: (0..num_bufs).map(|_| IntervalMaxMap::default()).collect(),
            staged_writes: vec![None; num_staged],
            nonstaged_touched: vec![None; num_staged],
            ..Self::default()
        }
    }

    pub(crate) fn record(&mut self, step_idx: usize, dec: &DecodedStep, scratch: &mut Vec<usize>) {
        if dec.crosses {
            self.last_cross = Some(step_idx);
        }
        if dec.staged {
            self.last_staged = Some(step_idx);
            for &sid in &dec.staged_writes {
                self.staged_writes[sid] = Some(step_idx);
            }
            return;
        }
        if dec.crosses {
            self.last_nonstaged_cross = Some(step_idx);
        }
        for &sid in &dec.staged_touched {
            self.nonstaged_touched[sid] = Some(step_idx);
        }
        for &(dbuf, lo, hi) in &dec.reads {
            self.reads[dbuf].insert(lo, hi, step_idx, scratch);
        }
        for &(dbuf, lo, hi) in &dec.writes {
            self.writes[dbuf].insert(lo, hi, step_idx, scratch);
        }
    }

    pub(crate) fn latest_hazard(
        &self,
        dec: &DecodedStep,
        turns: bool,
        floor: Option<usize>,
        cap: usize,
    ) -> Option<usize> {
        fn bump(
            best: &mut Option<usize>,
            found: &mut Option<usize>,
            cand: Option<usize>,
            cap: usize,
        ) -> bool {
            if let Some(j) = cand
                && best.is_none_or(|b| j > b)
            {
                *best = Some(j);
                *found = Some(j);
                return j == cap;
            }
            false
        }

        let mut best = floor;
        let mut found = None;
        if dec.crosses {
            if bump(&mut best, &mut found, self.last_cross, cap) {
                return found;
            }
            if turns && bump(&mut best, &mut found, self.last_staged, cap) {
                return found;
            }
        }
        if let Some(ls) = self.last_staged
            && best.is_none_or(|b| ls > b)
        {
            for &sid in &dec.staged_touched {
                if bump(&mut best, &mut found, self.staged_writes[sid], cap) {
                    return found;
                }
            }
        }
        if dec.staged {
            if turns && bump(&mut best, &mut found, self.last_nonstaged_cross, cap) {
                return found;
            }
            for &sid in &dec.staged_writes {
                if bump(&mut best, &mut found, self.nonstaged_touched[sid], cap) {
                    return found;
                }
            }
            return found;
        }
        for &(dbuf, lo, hi) in &dec.reads {
            let cand = self.writes[dbuf].max_overlap(lo, hi, best);
            if bump(&mut best, &mut found, cand, cap) {
                return found;
            }
        }
        for &(dbuf, lo, hi) in &dec.writes {
            let r_cand = self.reads[dbuf].max_overlap(lo, hi, best);
            if bump(&mut best, &mut found, r_cand, cap) {
                return found;
            }
            let w_cand = self.writes[dbuf].max_overlap(lo, hi, best);
            if bump(&mut best, &mut found, w_cand, cap) {
                return found;
            }
        }
        found
    }
}
