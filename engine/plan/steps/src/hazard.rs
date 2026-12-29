//! Which steps must keep their order, on any lane.

use crate::hazard_index::{
    BufSpans, DecodedStep, LaneHistory, StepIndex, WAVE_INDEX_THRESHOLD, slot_range,
};
use crate::plan::{Plan, Slot, Step};
use std::collections::HashSet;

/// The lane cross-rank steps run on beside compute.
pub const COMM_LANE: u8 = 1;
/// The lane host copies run on beside compute.
pub const COPY_LANE: u8 = 2;

/// True when `a` and `b` overlap in one buffer.
pub fn overlaps(a: Slot, b: Slot) -> bool {
    if a.buffer != b.buffer {
        return false;
    }
    let (a_lo, a_hi) = slot_range(a);
    let (b_lo, b_hi) = slot_range(b);
    a_lo < b_hi && b_lo < a_hi
}

pub(crate) fn writes(step: &Step) -> impl Iterator<Item = Slot> + '_ {
    std::iter::once(step.write).chain(step.also.iter().copied())
}

/// Whether `copy` names a weight `other` touches.
fn stages(copy: &Step, other: &Step) -> bool {
    let same = |a: Slot, b: Slot| a.buffer == b.buffer && a.offset == b.offset;
    let touched = || other.reads.iter().copied().chain(writes(other));
    writes(copy).any(|w| touched().any(|t| same(w, t)))
}

/// Whether `later` waits for `earlier`. `turns`: copies wait for sums.
pub fn hazards(earlier: &Step, later: &Step, turns: bool) -> bool {
    if earlier.kernel.crosses() && later.kernel.crosses() {
        return true;
    }
    if earlier.kernel.staged().is_some() {
        return (turns && later.kernel.crosses()) || stages(earlier, later);
    }
    if later.kernel.staged().is_some() {
        return (turns && earlier.kernel.crosses()) || stages(later, earlier);
    }
    let raw = writes(earlier).any(|w| later.reads.iter().any(|&r| overlaps(w, r)));
    let war = earlier
        .reads
        .iter()
        .any(|&r| writes(later).any(|w| overlaps(r, w)));
    let waw = writes(earlier).any(|w1| writes(later).any(|w2| overlaps(w1, w2)));
    raw || war || waw
}

/// The earliest place up to `at` for `step`.
pub fn earliest(steps: &[Step], step: &Step, at: usize, turns: bool) -> usize {
    let mut place = at;
    // Steps on one lane keep their order.
    let step_crosses = step.kernel.crosses();
    let step_staged = step.kernel.staged().is_some();
    let step_writes: Vec<(u32, usize, usize)> = writes(step)
        .map(|s| {
            let (lo, hi) = slot_range(s);
            (s.buffer, lo, hi)
        })
        .collect();
    let step_reads: Vec<(u32, usize, usize)> = step
        .reads
        .iter()
        .map(|&s| {
            let (lo, hi) = slot_range(s);
            (s.buffer, lo, hi)
        })
        .collect();
    while place > 0 && steps[place - 1].lane != step.lane {
        let prev = &steps[place - 1];
        let prev_crosses = prev.kernel.crosses();
        let hit = if prev_crosses && step_crosses {
            true
        } else if prev.kernel.staged().is_some() {
            (turns && step_crosses)
                || writes(prev).any(|w| {
                    step_reads
                        .iter()
                        .chain(&step_writes)
                        .any(|&(b, lo, _)| w.buffer == b && w.offset == lo)
                })
        } else if step_staged {
            (turns && prev_crosses)
                || prev.reads.iter().copied().chain(writes(prev)).any(|t| {
                    step_writes
                        .iter()
                        .any(|&(b, lo, _)| t.buffer == b && t.offset == lo)
                })
        } else {
            let hits_any = |s: Slot, spans: &[(u32, usize, usize)]| {
                let (lo, hi) = slot_range(s);
                spans
                    .iter()
                    .any(|&(b, s_lo, s_hi)| s.buffer == b && lo < s_hi && s_lo < hi)
            };
            writes(prev).any(|w| hits_any(w, &step_reads) || hits_any(w, &step_writes))
                || prev.reads.iter().any(|&r| hits_any(r, &step_writes))
        };
        if hit {
            break;
        }
        place -= 1;
    }
    place
}

/// Tracks concurrent compute waves and when a barrier is required.
pub struct Waves {
    active: bool,
    kept: Vec<bool>,
    start: usize,
    indexed: usize,
    has_cross: bool,
    writes: BufSpans,
    reads: BufSpans,
    kept_reads: BufSpans,
    staged_writes: HashSet<(u32, usize)>,
}

impl Waves {
    pub fn new(plan: &Plan, active: bool) -> Self {
        let mut kept = vec![false; if active { plan.buffers.len() } else { 0 }];
        for (_, slot) in &plan.kept {
            if let Some(flag) = kept.get_mut(slot.buffer as usize) {
                *flag = true;
            }
        }
        Self {
            active,
            kept,
            start: 0,
            indexed: 0,
            has_cross: false,
            writes: BufSpans::new(),
            reads: BufSpans::new(),
            kept_reads: BufSpans::new(),
            staged_writes: HashSet::new(),
        }
    }

    pub fn active(&self) -> bool {
        self.active
    }

    fn is_kept(&self, buf: u32) -> bool {
        self.kept.get(buf as usize).copied().unwrap_or(false)
    }

    fn clear_wave(&mut self, next: usize) {
        if self.indexed > self.start {
            self.has_cross = false;
            self.writes.clear();
            self.reads.clear();
            self.kept_reads.clear();
            if !self.staged_writes.is_empty() {
                self.staged_writes.clear();
            }
        }
        self.start = next;
        self.indexed = next;
    }

    fn record(&mut self, prev: &Step) {
        if prev.kernel.crosses() {
            self.has_cross = true;
        }
        for &r in &prev.reads {
            if self.is_kept(r.buffer) {
                self.kept_reads.insert_slot(r);
            }
        }
        if prev.kernel.staged().is_some() {
            for w in writes(prev) {
                self.staged_writes.insert((w.buffer, w.offset));
            }
        } else {
            for &r in &prev.reads {
                self.reads.insert_slot(r);
            }
            for w in writes(prev) {
                self.writes.insert_slot(w);
            }
        }
    }

    fn conflicts(&self, steps: &[&Step], at: usize) -> bool {
        let step = steps[at];
        if self.has_cross && step.kernel.crosses() {
            return true;
        }
        if step
            .reads
            .iter()
            .any(|&b| self.is_kept(b.buffer) && self.kept_reads.overlaps_slot(b))
        {
            return true;
        }
        if !self.staged_writes.is_empty()
            && step
                .reads
                .iter()
                .copied()
                .chain(writes(step))
                .any(|t| self.staged_writes.contains(&(t.buffer, t.offset)))
        {
            return true;
        }
        if step.kernel.staged().is_some() {
            let may_hit =
                writes(step).any(|w| self.writes.overlaps_slot(w) || self.reads.overlaps_slot(w));
            if may_hit {
                return (self.start..at).any(|j| {
                    let prev = steps[j];
                    prev.kernel.staged().is_none() && stages(step, prev)
                });
            }
            return false;
        }
        step.reads.iter().any(|&r| self.writes.overlaps_slot(r))
            || writes(step).any(|w| self.reads.overlaps_slot(w) || self.writes.overlaps_slot(w))
    }

    /// True when `steps[at]` needs a barrier before running.
    pub fn before(&mut self, steps: &[&Step], at: usize, special: bool) -> bool {
        if !self.active || at <= self.start {
            return false;
        }
        if special {
            self.clear_wave(at);
            return true;
        }
        if self.indexed == self.start && at - self.start < WAVE_INDEX_THRESHOLD {
            let step = steps[at];
            let hit = (self.start..at).any(|j| {
                let prev = steps[j];
                hazards(prev, step, false)
                    || prev.reads.iter().any(|&a| {
                        self.is_kept(a.buffer) && step.reads.iter().any(|&b| overlaps(a, b))
                    })
            });
            if hit {
                self.start = at;
                self.indexed = at;
            }
            return hit;
        }
        if at < self.indexed {
            self.clear_wave(self.start);
        }
        for &prev in &steps[self.indexed..at] {
            self.record(prev);
        }
        self.indexed = at;
        let hit = self.conflicts(steps, at);
        if hit {
            self.clear_wave(at);
        }
        hit
    }

    /// Starts a new wave at `next` when active.
    pub fn reset(&mut self, next: usize) -> bool {
        if self.active {
            self.clear_wave(next);
        }
        self.active
    }
}

/// Maximum distinct execution lanes tracked per plan.
const MAX_LANES: usize = 4;

/// Event records and waits keeping cross-lane buffer hazards ordered.
#[derive(Debug, Default)]
pub struct LaneSync {
    pub active: bool,
    /// Initial `(lane, event)` forks for unsynced secondary lanes.
    pub forks: Vec<(u8, usize)>,
    /// Event slots `step.lane` must wait on before running.
    pub waits: Vec<Vec<usize>>,
    /// Event slot `step.lane` records after running, if any.
    pub records: Vec<Option<usize>>,
    /// Event slots lane `0` waits on after the final step.
    pub joins: Vec<usize>,
}

impl LaneSync {
    /// Derives minimal cross-lane event records and waits for `steps`.
    pub fn plan<'a>(steps: impl IntoIterator<Item = &'a Step>, turns: bool) -> Self {
        let steps: Vec<&Step> = steps.into_iter().collect();
        let lanes: Vec<u8> = steps.iter().map(|s| s.lane).collect();
        let wait_of = vec![None; steps.len()];
        Self::plan_with(&steps, &lanes, &wait_of, turns)
    }

    /// Derives minimal cross-lane event records and waits from `lanes`.
    pub fn plan_with(
        steps: &[&Step],
        lanes: &[u8],
        wait_of: &[Option<usize>],
        turns: bool,
    ) -> Self {
        if !lanes.iter().any(|&l| l != 0) {
            return Self::default();
        }
        let n = steps.len();
        let index = StepIndex::build(steps);
        let mut waits = vec![Vec::new(); n];
        let mut records: Vec<Option<usize>> = vec![None; n];
        // Slots 0..2 are reserved for cross-runner overlap events.
        let mut next_event = 2usize;
        let mut new_event = || {
            next_event += 1;
            next_event - 1
        };
        let mut forks = Vec::new();
        let mut forked = [false; MAX_LANES];
        forked[0] = true;
        let mut last_on: [Option<usize>; MAX_LANES] = [None; MAX_LANES];
        // Latest step on `src` that `dst` ordered after.
        let mut synced = [[None::<usize>; MAX_LANES]; MAX_LANES];
        let mut synced_at = vec![[None::<usize>; MAX_LANES]; n];
        let mut history: [LaneHistory; MAX_LANES] = std::array::from_fn(|_| {
            LaneHistory::with_counts(index.written_count, index.staged_count())
        });
        let (mut dec_main, mut dec_wait) = (DecodedStep::default(), DecodedStep::default());
        let mut scratch = Vec::new();

        for i in 0..n {
            let dst = lanes[i] as usize;
            assert!(dst < MAX_LANES, "lane {dst} exceeds {MAX_LANES}");
            dec_main.decode(steps[i], &index);
            let has_wait = if let Some(si) = wait_of[i] {
                dec_wait.decode(steps[si], &index);
                true
            } else {
                false
            };

            let mut need = [None::<usize>; MAX_LANES];
            for src in 0..MAX_LANES {
                if src == dst {
                    continue;
                }
                let Some(cap) = last_on[src] else {
                    continue;
                };
                let floor = synced[dst][src];
                if floor.is_some_and(|s| cap <= s) {
                    continue;
                }
                let mut best = history[src].latest_hazard(&dec_main, turns, floor, cap);
                if has_wait && best != Some(cap) {
                    let next_floor = best.or(floor);
                    if let Some(j) = history[src].latest_hazard(&dec_wait, turns, next_floor, cap) {
                        best = Some(j);
                    }
                }
                need[src] = best;
            }
            for src in 0..MAX_LANES {
                let Some(j) = need[src] else {
                    continue;
                };
                if synced[dst][src].is_some_and(|s| s >= j) {
                    continue;
                }
                let ev = *records[j].get_or_insert_with(&mut new_event);
                waits[i].push(ev);
                if src == 0 || forked[src] {
                    forked[dst] = true;
                }
                synced[dst][src] = Some(j);
                for k in 0..MAX_LANES {
                    if let Some(t) = synced_at[j][k] {
                        synced[dst][k] = Some(synced[dst][k].map_or(t, |cur| cur.max(t)));
                    }
                }
            }
            if !forked[dst] {
                forks.push((dst as u8, new_event()));
                forked[dst] = true;
            }
            synced[dst][dst] = Some(i);
            synced_at[i] = synced[dst];
            last_on[dst] = Some(i);
            history[dst].record(i, &dec_main, &mut scratch);
            if has_wait {
                history[dst].record(i, &dec_wait, &mut scratch);
            }
        }

        let mut joins = Vec::new();
        for lane in 1..MAX_LANES {
            let Some(last) = last_on[lane] else {
                continue;
            };
            if synced[0][lane].is_none_or(|s| s < last) {
                joins.push(*records[last].get_or_insert_with(&mut new_event));
            }
        }
        Self {
            active: true,
            forks,
            waits,
            records,
            joins,
        }
    }

    pub fn has_wait(&self, rel: usize) -> bool {
        self.active && self.waits.get(rel).is_some_and(|w| !w.is_empty())
    }
}
