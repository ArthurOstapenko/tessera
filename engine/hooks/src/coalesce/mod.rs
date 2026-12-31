//! Shared live prefix coalescing planner and active-slot fork helpers.

#[cfg(test)]
mod test;

use crate::kept::{ExactAdopt, FIRST_BUCKET, Kept, PROMPT_END, Prompt, SnapTrack};
use crate::{Request, Row};
use std::collections::VecDeque;
use std::ops::{Index, IndexMut};
use tessera_kv::SteerNamespace;

const MIN_PREFIX: usize = 1024;
const MOST_CUTS: usize = 2;

tessera_lower::knob_table! {
    kernel "coalesce" as CoalesceKnobs;
    // Shared prompt tokens a follower needs to join a leader.
    min_prefix = MIN_PREFIX, knob 1..=usize::MAX as u64;
    // Forced host landmark snapshots per active leader. Zero disables waiting.
    cuts = MOST_CUTS, knob 0..=usize::MAX as u64;
}

/// Coalesced prefix cut targets per slot, ascending, and their knobs.
#[derive(Clone, Debug)]
pub struct CoalesceCuts {
    slots: Vec<Vec<usize>>,
    min: usize,
    most: usize,
}

impl CoalesceCuts {
    /// No cuts for `slots`, with `coalesce:*` knobs from `knob`.
    pub fn new(slots: usize, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        let mut cuts = Self {
            slots: vec![Vec::new(); slots],
            min: MIN_PREFIX,
            most: MOST_CUTS,
        };
        cuts.tune(knob);
        cuts
    }

    /// Takes `coalesce:min_prefix` and `coalesce:cuts` when set.
    pub fn tune(&mut self, knob: impl Fn(&str, &str) -> Option<usize>) {
        if let Some(min) = knob("coalesce", "min_prefix") {
            self.min = min;
        }
        if let Some(most) = knob("coalesce", "cuts") {
            self.most = most;
        }
    }
}

impl Index<usize> for CoalesceCuts {
    type Output = Vec<usize>;
    fn index(&self, slot: usize) -> &Vec<usize> {
        &self.slots[slot]
    }
}

impl IndexMut<usize> for CoalesceCuts {
    fn index_mut(&mut self, slot: usize) -> &mut Vec<usize> {
        &mut self.slots[slot]
    }
}

/// Active sequence eligible to share its prefix with waiting followers.
#[derive(Clone, Copy)]
pub struct CoalesceLeader<'a> {
    pub steer_ns: SteerNamespace,
    pub slot: u32,
    pub tokens: &'a [u32],
    pub prompt_len: usize,
    pub fed: usize,
    pub mtp_valid: usize,
    pub can_grow: bool,
    pub snaps: Option<&'a SnapTrack>,
}

impl<'a> CoalesceLeader<'a> {
    /// Builds one active leader descriptor.
    pub fn of(
        slot: u32,
        tokens: &'a [u32],
        (prompt_len, fed, mtp_valid): (usize, usize, usize),
        snaps: Option<&'a SnapTrack>,
        steer_ns: SteerNamespace,
    ) -> Self {
        Self {
            steer_ns,
            slot,
            tokens,
            prompt_len,
            fed,
            mtp_valid,
            can_grow: true,
            snaps,
        }
    }

    /// Marks this leader as done prefilling (`can_grow = false`).
    pub fn fixed(mut self) -> Self {
        self.can_grow = false;
        self
    }
}

/// Coalescing decision for one waiting request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoalescePlan {
    /// Admit normally without coalescing onto an active leader.
    None,
    /// Hold until `leaders[leader_idx]` reaches `target` rows.
    Hold { leader_idx: usize, target: usize },
    /// Fork `skip` live rows from `src_slot` immediately.
    ForkLive {
        src_slot: u32,
        skip: usize,
        snap: Option<u32>,
    },
}

/// Configuration for scanning a waiting queue with live coalescing.
#[derive(Clone, Copy)]
pub struct CoalesceCfg {
    pub can_coalesce: bool,
    pub drop: usize,
    pub exact: bool,
    pub stateful: bool,
    pub pregrow: bool,
    pub headroom: usize,
    visual_reuse: bool,
}

impl CoalesceCfg {
    /// Standard batch configuration (`drop = 0`).
    pub fn batch(can_coalesce: bool, exact: bool, stateful: bool) -> Self {
        Self {
            can_coalesce,
            drop: 0,
            exact,
            stateful,
            pregrow: true,
            headroom: 0,
            visual_reuse: false,
        }
    }

    /// Shifted MTP batch configuration (`drop = 1`).
    pub fn mtp(can_coalesce: bool, exact: bool, stateful: bool) -> Self {
        let batch = Self::batch(can_coalesce, exact, stateful);
        Self { drop: 1, ..batch }
    }

    /// Enables visual matches on drivers that retain visual keys.
    pub fn with_visual_reuse(mut self, enabled: bool) -> Self {
        self.visual_reuse = enabled;
        self
    }

    /// Sets whether `pick_waiting` yields before destructive adoption to grow.
    pub fn with_pregrow(mut self, pregrow: bool) -> Self {
        self.pregrow = pregrow;
        self
    }

    /// Sets spare rows required when requesting pre-admission pool growth.
    pub fn with_headroom(mut self, headroom: usize) -> Self {
        self.headroom = headroom;
        self
    }
}

/// Queue state passed into `pick_waiting`.
pub type WaitQueue<'a, S> = (
    Option<&'a mut Kept>,
    &'a mut Vec<u32>,
    &'a VecDeque<(Request, S)>,
    usize,
);

/// Result of `pick_waiting`: optional adoption and `(soft, hard)` grow pages.
pub type WaitPick = (Option<(usize, ExactAdopt, usize)>, (usize, usize));

/// Scans `waiting` from `start`, recording cuts into `cuts` on hold.
pub fn pick_waiting<S>(
    (mut kept, free, waiting, start): WaitQueue<'_, S>,
    leaders: &[CoalesceLeader<'_>],
    cuts: &mut CoalesceCuts,
    cfg: CoalesceCfg,
    allow_reuse: bool,
    mut allow: impl FnMut(tessera_kv::Stats, usize) -> bool,
) -> WaitPick {
    for (idx, (req, _)) in waiting.iter().enumerate().skip(start) {
        let plen = req.tokens.len();
        let vis = req.visual.is_some();
        let prompt_lp = req.prompt_logprobs.is_some();
        let plain = !vis && req.reads.is_empty() && !prompt_lp;
        let key = crate::match_key(
            &req.tokens,
            req.visual.as_ref().filter(|_| cfg.visual_reuse),
        );
        let reuse = allow_reuse && !prompt_lp && (!vis || (cfg.visual_reuse && key.is_some()));
        let key = key.unwrap_or_else(|| req.tokens.iter().copied().map(u128::from).collect());
        let limit = if !reuse {
            0
        } else if cfg.drop > 0 {
            plen.saturating_sub(1)
        } else {
            req.reads
                .first()
                .map_or(plen.saturating_sub(1), |x| x.row as usize)
        };
        let Some(k) = kept.as_deref_mut() else {
            return (
                free.pop()
                    .map(|slot| (idx, ExactAdopt::plain(slot, 0), limit)),
                (0, 0),
            );
        };
        let can = cfg.can_coalesce && plain;
        let pool = k.totals().pool;
        match place_coalesce(
            k,
            leaders,
            cuts,
            (req, &key),
            limit,
            (cfg, can, reuse),
            |extra| allow(pool, extra),
        ) {
            PlaceResult::Hold(slot, target) => {
                let most = cuts.most;
                add_cut(&mut cuts[slot as usize], target, most);
            }
            PlaceResult::Adopt(ad) => return (Some((idx, ad, limit)), (0, 0)),
            PlaceResult::Grow(soft, hard) => return (None, (soft, hard)),
            PlaceResult::Full => return (None, (0, 0)),
        }
    }
    (None, (0, 0))
}

/// Outcome of trying live coalescing or standard slot placement.
enum PlaceResult {
    /// Hold follower until `slot` reaches `target` rows.
    Hold(u32, usize),
    /// Adopted or live-forked slot ready to run.
    Adopt(ExactAdopt),
    /// Caller should grow pool (`soft`, `hard`) pages and retry.
    Grow(usize, usize),
    /// No slot or headroom currently available.
    Full,
}

/// Places `req` into `kept`, coalescing onto `leaders` when beneficial.
fn place_coalesce(
    kept: &mut Kept,
    leaders: &[CoalesceLeader<'_>],
    cuts: &CoalesceCuts,
    (req, key): (&Request, &[u128]),
    limit: usize,
    (cfg, can_coalesce, reuse): (CoalesceCfg, bool, bool),
    mut allow: impl FnMut(usize) -> bool,
) -> PlaceResult {
    let page = kept.page;
    let ns = req.steering.namespace;
    let key = (key, ns);
    let drop = usize::from(reuse) * cfg.drop;
    let plan = if can_coalesce
        && !leaders.is_empty()
        && page > 0
        && kept.ring_slack == usize::MAX
        && !kept.free.is_empty()
        && limit >= cuts.min + drop
    {
        let fb = kept.best_exact_len(key, limit, drop, cfg.exact);
        plan_coalesce(
            leaders,
            cuts,
            (&req.tokens, ns),
            limit,
            (page, drop, fb, cfg.stateful),
        )
    } else {
        CoalescePlan::None
    };
    if let CoalescePlan::Hold { leader_idx, target } = plan {
        return PlaceResult::Hold(leaders[leader_idx].slot, target);
    }
    if let CoalescePlan::ForkLive {
        src_slot,
        skip,
        snap,
    } = plan
    {
        if kept.namespace(src_slot) != Some(ns) {
            return PlaceResult::Full;
        }
        if cfg.pregrow
            && let Some((soft, hard)) = kept.fork_live_grow(src_slot, skip, req.tokens.len())
        {
            return PlaceResult::Grow(soft, hard);
        }
        let tail = req.tokens.len().saturating_sub(skip);
        if allow(tail)
            && let Some(ad) = kept.fork_live_exact(src_slot, skip, snap, req.tokens.len())
        {
            return PlaceResult::Adopt(ad);
        }
        if cfg.pregrow
            && let Some(need) = kept.admit_grow_pages(tail.max(1), tail, cfg.headroom)
        {
            return PlaceResult::Grow(need, 0);
        }
        return PlaceResult::Full;
    }
    let extra = kept.admit_key_need(key, limit, drop);
    if cfg.pregrow {
        let base = kept.admit_grow_key(key, limit, (cfg.exact, drop));
        let hr = kept.admit_grow_pages(req.tokens.len(), extra, cfg.headroom);
        let grow = match (base, hr) {
            (Some((s, h)), Some(n)) => Some((s.max(n), h)),
            (b, Some(n)) => b.or(Some((n, 0))),
            (b, None) => b,
        };
        if let Some((soft, hard)) = grow {
            return PlaceResult::Grow(soft, hard);
        }
    }
    if !allow(extra) {
        return PlaceResult::Full;
    }
    let adopted = kept.admit_key(key, limit, (cfg.exact, drop));
    match adopted {
        Some(ad) => PlaceResult::Adopt(ad),
        None => PlaceResult::Full,
    }
}

/// Drops trailing `rows` for `slot` past exact or coalesce cuts.
pub fn trim_slot_rows(
    rows: &mut Vec<Row>,
    slot: u32,
    fed: usize,
    exact_target: Option<usize>,
    cuts: &[usize],
) {
    let target = match (exact_target.filter(|&a| a > fed), next_cut(cuts, fed)) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => return,
    };
    if fed >= target {
        return;
    }
    let mine = rows.iter().filter(|r| r.slot == slot).count();
    let mut drop = (fed + mine).saturating_sub(target);
    let mut i = rows.len();
    while i > 0 && drop > 0 {
        i -= 1;
        if rows[i].slot == slot {
            rows.remove(i);
            drop -= 1;
        }
    }
}

fn lcp_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn align_page(len: usize, page: usize) -> usize {
    len.checked_div(page).map_or(len, |q| q * page)
}

/// Smallest cut strictly above `fed`, if any.
fn next_cut(cuts: &[usize], fed: usize) -> Option<usize> {
    cuts.iter().copied().find(|&b| b > fed)
}

/// Trims a prefill chunk to land on a coalesce cut.
pub fn coalesce_len(cuts: &[usize], pos0: usize, len: usize) -> usize {
    match next_cut(cuts, pos0) {
        Some(target) if pos0 + len > target => target - pos0,
        _ => len,
    }
}

/// Inserts a deduplicated ascending cut boundary up to `most` cuts.
fn add_cut(cuts: &mut Vec<usize>, target: usize, most: usize) {
    if !cuts.contains(&target) && cuts.len() < most {
        cuts.push(target);
        cuts.sort_unstable();
    }
}

/// Removes `pos` from `cuts`, returning whether it was present.
pub fn take_cut(cuts: &mut Vec<usize>, pos: usize) -> bool {
    let had = cuts.contains(&pos);
    if had {
        cuts.retain(|&b| b != pos);
    }
    had
}

impl CoalesceCuts {
    /// Caps distinct cuts per leader, reusing an existing cut.
    fn bounded(&self, slot: u32, forced: usize, target: usize, free_best: usize) -> Option<usize> {
        let cuts = self.slots.get(slot as usize).map_or(&[][..], Vec::as_slice);
        if cuts.contains(&target) || forced + cuts.len() < self.most {
            return Some(target);
        }
        cuts.iter()
            .copied()
            .filter(|&c| c <= target && c >= self.min && c > free_best)
            .max()
    }
}

/// Decides whether `req_tokens` should hold or live-fork from `leaders`.
fn plan_coalesce(
    leaders: &[CoalesceLeader<'_>],
    cuts: &CoalesceCuts,
    (req_tokens, ns): (&[u32], SteerNamespace),
    limit: usize,
    (page, drop, free_best, stateful): (usize, usize, usize, bool),
) -> CoalescePlan {
    let min = cuts.min;
    if limit < min || page == 0 {
        return CoalescePlan::None;
    }
    let mut best_fork: Option<(usize, u32, Option<u32>)> = None;
    let mut best_wait: Option<(usize, usize)> = None;

    for (idx, leader) in leaders.iter().enumerate() {
        if leader.steer_ns != ns {
            continue;
        }
        let cap = leader
            .prompt_len
            .saturating_sub(1)
            .min(limit)
            .min(leader.tokens.len());
        if cap < min + drop {
            continue;
        }
        // Compare through `cap + drop` for shifted MTP tokens.
        let cmp_cap = (cap + drop).min(leader.tokens.len()).min(req_tokens.len());
        let raw = lcp_len(&leader.tokens[..cmp_cap], &req_tokens[..cmp_cap]);
        let eff = raw.saturating_sub(drop).min(cap);
        let raw_target = align_page(eff, page);
        if raw_target < min || raw_target <= free_best {
            continue;
        }

        let forced = leader.snaps.map_or(0, SnapTrack::extra_landmarks);
        let target = cuts.bounded(leader.slot, forced, raw_target, free_best);
        let can_wait = leader.can_grow && target.is_some_and(|t| leader.fed < t);

        let ready = if stateful {
            leader
                .snaps
                .and_then(|s| s.best_host_snap(eff))
                .filter(|&(p, _)| {
                    p >= min
                        && p > free_best
                        && p <= leader.fed
                        && p <= leader.mtp_valid
                        && (p % page == 0)
                        && (!can_wait || target.is_none_or(|t| p >= t))
                })
                .map(|(p, id)| (p, Some(id)))
        } else {
            let pos = align_page(eff.min(leader.fed).min(leader.mtp_valid), page);
            (pos >= min && pos > free_best && (!can_wait || target.is_none_or(|t| pos >= t)))
                .then_some((pos, None))
        };

        if let Some((skip, snap)) = ready {
            if best_fork.is_none_or(|(bp, _, _)| skip > bp) {
                best_fork = Some((skip, leader.slot, snap));
            }
        } else if can_wait
            && let Some(t) = target
            && best_wait.is_none_or(|(bt, _)| t > bt)
        {
            best_wait = Some((t, idx));
        }
    }

    if let Some((target, leader_idx)) = best_wait
        && best_fork.is_none_or(|(bp, _, _)| target > bp)
    {
        return CoalescePlan::Hold { leader_idx, target };
    }
    match best_fork {
        Some((skip, src_slot, snap)) => CoalescePlan::ForkLive {
            src_slot,
            skip,
            snap,
        },
        None => CoalescePlan::None,
    }
}

impl SnapTrack {
    /// Best host landmark checkpoint at or before `max_pos`.
    pub fn best_host_snap(&self, max_pos: usize) -> Option<(usize, u32)> {
        self.snaps
            .iter()
            .copied()
            .filter(|&(p, id)| id >= PROMPT_END && p <= max_pos)
            .max_by_key(|&(p, _)| p)
    }

    /// Extra host landmarks beyond one per nonzero periodic bucket.
    pub fn extra_landmarks(&self) -> usize {
        let mut total = 0usize;
        let mut buckets: Vec<usize> = Vec::new();
        for &(pos, id) in &self.snaps {
            if id < FIRST_BUCKET {
                continue;
            }
            total += 1;
            let b = Self::landmark_bucket(pos);
            if b > 0 && !buckets.contains(&b) {
                buckets.push(b);
            }
        }
        total.saturating_sub(buckets.len())
    }

    pub(crate) fn evict_landmark(&self, incoming: Option<usize>) -> Option<u32> {
        let mut bs: Vec<(usize, u32)> = self
            .snaps
            .iter()
            .copied()
            .filter(|&(_, id)| id >= FIRST_BUCKET)
            .collect();
        if bs.len() < 4 {
            return None;
        }
        bs.sort_unstable_by_key(|&(p, id)| (p, id));
        let len = bs.len();
        let last_gap = incoming
            .filter(|&pos| pos > bs[len - 1].0)
            .map(|pos| pos - bs[len - 2].0);
        let best = (1..len)
            .filter(|&i| i + 1 < len || last_gap.is_some())
            .filter(|&i| self.pinned() != Some(bs[i].1))
            .min_by_key(|&i| {
                let gap = if i + 1 < len {
                    bs[i + 1].0 - bs[i - 1].0
                } else {
                    last_gap.expect("checked")
                };
                (gap, bs[i].0, bs[i].1)
            });
        if let Some(i) = best {
            return Some(bs[i].1);
        }
        bs.iter()
            .filter(|&&(_, id)| self.pinned() != Some(id))
            .min_by_key(|&&(p, id)| (p, id))
            .map(|&(_, id)| id)
    }

    /// Picks a checkpoint ID, forcing a host landmark when `forced`.
    pub fn pick_or_force(&mut self, end: usize, prompt_len: usize, forced: bool) -> u32 {
        self.pick_or_force_with(end, prompt_len, crate::EXACT_TAIL_SPLIT, forced)
    }

    /// Picks a checkpoint ID with `split` or forced landmark.
    pub fn pick_or_force_with(
        &mut self,
        end: usize,
        prompt_len: usize,
        split: usize,
        forced: bool,
    ) -> u32 {
        if forced {
            self.next_landmark_at(Some(end))
        } else {
            self.pick_id_with(end, prompt_len, split)
        }
    }
}

impl Kept {
    /// Hard minimum pool pages required to admit `prompt_len`.
    pub fn admit_hard_grow(&self, prompt_len: usize) -> Option<usize> {
        if self.laned.is_none() || self.free.is_empty() {
            return None;
        }
        let page = self.pool.page_size();
        let need = self.need(prompt_len).div_ceil(page);
        let short = (self.pool.promised() + need).saturating_sub(self.pool.spare());
        (short > 0).then(|| self.pool.pages_total() + short)
    }

    /// Best-effort and required pool sizes to admit `prompt`.
    pub fn admit_grow(
        &mut self,
        prompt: &[u32],
        limit: usize,
        mode: (bool, usize),
        ns: SteerNamespace,
    ) -> Option<(usize, usize)> {
        self.admit_grow_key((&crate::kept::text_key(prompt), ns), limit, mode)
    }

    pub(crate) fn admit_grow_key(
        &mut self,
        key @ (prompt, _): Prompt<'_>,
        limit: usize,
        (exact, drop): (bool, usize),
    ) -> Option<(usize, usize)> {
        if self.laned.is_none() || self.free.is_empty() {
            return None;
        }
        let page = self.pool.page_size();
        let need = self.need(prompt.len()).div_ceil(page);
        let promised = self.pool.promised();
        let total = self.pool.pages_total();
        let hard_short = (promised + need).saturating_sub(self.pool.spare());
        let shared = if limit > 0 {
            self.best_exact_len(key, limit, drop, exact)
        } else {
            0
        };
        let evicted = if exact && shared == 0 {
            let slot = self.free[self.pick_miss_slot()];
            self.exact[slot as usize]
                .as_ref()
                .map_or(0, |e| self.pool.sole_pages(e.run))
        } else {
            0
        };
        let extra = need.saturating_sub(shared / page);
        let soft_short = (promised + extra).saturating_sub(self.pool.free_pages() + evicted);
        let hard = if hard_short > 0 {
            total + hard_short
        } else {
            0
        };
        let soft = if soft_short > 0 {
            total + soft_short
        } else {
            0
        }
        .max(hard);
        (soft > 0).then_some((soft, hard))
    }

    /// Batch `(batch_soft, first_soft, first_hard)` grow pages for queued prompts.
    pub fn admit_batch_grow<'a>(
        &mut self,
        items: impl IntoIterator<Item = (&'a [u32], usize, SteerNamespace)>,
        (exact, already_busy, max_pages): (bool, bool, usize),
        mut allow: impl FnMut(tessera_kv::Stats, bool, usize) -> bool,
    ) -> Option<(usize, usize, usize)> {
        if self.laned.is_none() || self.free.is_empty() {
            return None;
        }
        let (page, total) = (self.pool.page_size(), self.pool.pages_total());
        let (promised, free_pages) = (self.pool.promised(), self.pool.free_pages());
        let slots = self.free.len();
        let mut sim = self.pool.stats();
        let (mut cum_extra, mut evicted_0) = (0usize, 0usize);
        let (mut first, mut batch_soft) = ((0usize, 0usize), 0usize);
        for (idx, (prompt, limit, ns)) in items.into_iter().take(slots).enumerate() {
            let key = crate::kept::text_key(prompt);
            let extra_rows = self.admit_key_need((&key, ns), limit, 0);
            if idx > 0 && !allow(sim, true, extra_rows) {
                break;
            }
            let need = self.need(prompt.len()).div_ceil(page);
            let shared = if limit > 0 {
                self.best_exact_len((&key, ns), limit, 0, exact)
            } else {
                0
            };
            let extra = need.saturating_sub(shared / page);
            if idx == 0 {
                if exact && shared == 0 {
                    let slot = self.free[self.pick_miss_slot()];
                    evicted_0 = self.exact[slot as usize]
                        .as_ref()
                        .map_or(0, |e| self.pool.sole_pages(e.run));
                }
                let hard_short = (promised + need).saturating_sub(self.pool.spare());
                let soft_short = (promised + extra).saturating_sub(free_pages + evicted_0);
                let hard = if hard_short > 0 {
                    total + hard_short
                } else {
                    0
                };
                let soft = if soft_short > 0 {
                    total + soft_short
                } else {
                    0
                }
                .max(hard);
                first = (soft, hard);
                batch_soft = soft;
                sim.size = sim.size.max(batch_soft.min(max_pages) * page);
                if already_busy && !allow(sim, true, extra_rows) {
                    break;
                }
            }
            cum_extra += extra;
            let soft_short = (promised + cum_extra).saturating_sub(free_pages + evicted_0);
            if soft_short > 0 {
                batch_soft = batch_soft.max(total + soft_short);
            }
            sim.worst += need * page;
            sim.size = sim.size.max(batch_soft.min(max_pages) * page);
        }
        (batch_soft > 0).then_some((batch_soft, first.0, first.1))
    }

    /// Best-effort and required pool sizes to live-fork `skip` rows.
    pub(crate) fn fork_live_grow(
        &self,
        src: u32,
        skip: usize,
        prompt_len: usize,
    ) -> Option<(usize, usize)> {
        if self.laned.is_none()
            || self.ring_slack != usize::MAX
            || self.free.is_empty()
            || skip == 0
        {
            return None;
        }
        let src_run = self.runs.get(src as usize).copied().flatten()?;
        let (fork_need, lost) = self
            .pool
            .fork_need(src_run, skip, self.need(prompt_len))
            .ok()?;
        let dst = self.free[self.pick_miss_slot()];
        let evicted = self.exact[dst as usize]
            .as_ref()
            .map_or(0, |e| self.pool.sole_pages(e.run));
        let (promised, total) = (self.pool.promised(), self.pool.pages_total());
        let hard_short = (promised + fork_need + lost).saturating_sub(self.pool.spare());
        let soft_short = (promised + fork_need).saturating_sub(self.pool.free_pages() + evicted);
        let hard = if hard_short > 0 {
            total + hard_short
        } else {
            0
        };
        let soft = if soft_short > 0 {
            total + soft_short
        } else {
            0
        }
        .max(hard);
        (soft > 0).then_some((soft, hard))
    }

    /// Pages needed to admit `prompt_len` with `headroom` spare rows.
    pub fn admit_grow_pages(
        &self,
        prompt_len: usize,
        extra: usize,
        headroom: usize,
    ) -> Option<usize> {
        let fit = self.admit_hard_grow(prompt_len);
        if headroom == 0 || self.laned.is_none() || self.free.is_empty() {
            return fit;
        }
        let s = self.pool.stats();
        let need = s
            .worst
            .max(s.active)
            .saturating_add(extra)
            .saturating_add(headroom)
            .div_ceil(self.pool.page_size());
        let hr = (need > self.pool.pages_total()).then_some(need);
        match (fit, hr) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    }

    /// Longest cached prefix currently available on free or indexed runs.
    fn best_exact_len(&mut self, key: Prompt<'_>, limit: usize, drop: usize, exact: bool) -> usize {
        if !exact {
            let (prompt, ns) = key;
            return self
                .index
                .find(&self.pool, ns, prompt, limit)
                .map_or(0, |(_, n)| n.saturating_sub(drop));
        }
        self.best_exact(key, limit, drop)
            .map_or(0, |(_, len, _)| len)
    }

    /// Forks the first `skip` rows from an active `src` slot.
    pub fn fork_live_exact(
        &mut self,
        src: u32,
        skip: usize,
        snap: Option<u32>,
        prompt_len: usize,
    ) -> Option<ExactAdopt> {
        if self.laned.is_none()
            || self.ring_slack != usize::MAX
            || self.free.is_empty()
            || skip == 0
        {
            return None;
        }
        let src_run = self.runs.get(src as usize).copied().flatten()?;
        let need = self.need(prompt_len);
        let forked = self.pool.fork(src_run, skip, need).ok()?;
        let dst_idx = self.pick_miss_slot();
        let dst = self.free[dst_idx];
        self.evict(dst);
        self.free.remove(dst_idx);
        self.bind(dst, forked, skip);
        self.carry[dst as usize] = self.carry[src as usize].min(skip);
        Some(ExactAdopt::new((dst, src), skip, snap, Vec::new()))
    }

    /// Admits for MTP. Shifted KV drops one row on `reuse`.
    pub fn admit_mtp(&mut self, prompt: &[u32], reuse: bool, exact: bool) -> Option<ExactAdopt> {
        let limit = usize::from(reuse) * prompt.len().saturating_sub(1);
        self.admit_any(prompt, limit, (exact, usize::from(reuse)))
    }

    /// Keeps a slot's exact tail and boundary state checkpoints.
    pub fn finish_exact_snaps(
        &mut self,
        slot: u32,
        history: Vec<u32>,
        snaps: Vec<(usize, u32)>,
        written: usize,
    ) {
        let key = crate::kept::text_key(&history);
        self.finish_exact_key(slot, key, snaps, (0, written));
    }
}
