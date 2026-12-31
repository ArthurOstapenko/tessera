//! Cached plans and bounded least-recently-used map for recorded graphs.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::Hash;
use std::ops::Range;
use std::sync::Arc;
use tessera_gpukit::device::KernelAttrs;
use tessera_graph::DimName;
use tessera_lower::Plan;

/// Most `(plan, bound)` graph sets kept alive at once.
pub(crate) const MAX_GRAPHS: usize = 256;
/// Expanded graph cap on discrete devices with >= 64 GiB memory.
pub(crate) const LARGE_MAX_GRAPHS: usize = 512;
/// Graph cap on unified-memory devices sharing host RAM.
pub(crate) const UNIFIED_MAX_GRAPHS: usize = 128;
/// Step budget for live graphs (~512 MiB at ~2 KiB/step).
pub(crate) const MAX_GRAPH_STEPS: usize = (512 * 1024 * 1024) / 2048;
/// Expanded live graph step budget (~2 GiB at ~2 KiB/step).
pub(crate) const LARGE_GRAPH_STEPS: usize = (2 * 1024 * 1024 * 1024) / 2048;
/// Unified-memory live graph step budget (~256 MiB at ~2 KiB/step).
pub(crate) const UNIFIED_GRAPH_STEPS: usize = (256 * 1024 * 1024) / 2048;
/// Device memory floor for expanded graph budgets (64 GiB).
pub(crate) const LARGE_MEM_BYTES: u64 = 64 * 1024 * 1024 * 1024;
/// Step budget for prepared plans (~512 MiB at ~2 KiB/step).
pub(crate) const MAX_PREPARED_STEPS: usize = (512 * 1024 * 1024) / 2048;
/// Tighter prepared-plan budget on unified-memory devices (~256 MiB).
pub(crate) const UNIFIED_PREPARED_STEPS: usize = (256 * 1024 * 1024) / 2048;
/// Upper headroom-scaled plan step budget when host RAM permits.
pub(crate) const MAX_UNIFIED_PLAN_STEPS: usize = 4 * 1024 * 1024;
/// Max host headroom floor triggering unified-memory cache eviction (4 GiB).
pub(crate) const PRESSURE_FLOOR_MAX: u64 = 4 << 30;
/// Critical host headroom floor for full cache wipe (2 GiB).
pub(crate) const CRITICAL_FLOOR_MAX: u64 = 2 << 30;
/// Max host reserve for discrete-GPU plan caches (2 GiB).
pub(crate) const DISCRETE_FLOOR_MAX: u64 = 2 << 30;

/// Scales unified graph `(cap, max_steps)` proportionally from a byte budget.
fn unified_graph_budget(bytes: u64) -> (usize, usize) {
    let graph_steps =
        (bytes / 2048).clamp(UNIFIED_GRAPH_STEPS as u64, LARGE_GRAPH_STEPS as u64) as usize;
    let per_graph = UNIFIED_GRAPH_STEPS / UNIFIED_MAX_GRAPHS;
    let graphs = (graph_steps / per_graph).clamp(UNIFIED_MAX_GRAPHS, LARGE_MAX_GRAPHS);
    (graphs, graph_steps)
}

/// Graph cache `(cap, max_steps)` scaled for device memory.
pub fn graph_budget(memory: u64, unified: bool) -> (usize, usize) {
    if unified {
        unified_graph_budget(memory / 128)
    } else if memory >= LARGE_MEM_BYTES {
        (LARGE_MAX_GRAPHS, LARGE_GRAPH_STEPS)
    } else {
        (MAX_GRAPHS, MAX_GRAPH_STEPS)
    }
}

/// Prepared-plan step budget scaled for discrete or unified memory.
pub fn prepared_budget(unified: bool) -> usize {
    if unified {
        UNIFIED_PREPARED_STEPS
    } else {
        MAX_PREPARED_STEPS
    }
}

/// Host headroom reserve for discrete-GPU plan caches (`min(total/64, 2 GiB)`).
pub(crate) fn discrete_floor(total: u64) -> u64 {
    (total / 64).min(DISCRETE_FLOOR_MAX)
}

/// Host headroom floor triggering unified-memory cache eviction.
pub(crate) fn pressure_floor(total: u64) -> u64 {
    let div = if total >= LARGE_MEM_BYTES { 32 } else { 64 };
    (total / div).min(PRESSURE_FLOOR_MAX)
}

/// Unified host headroom above the pressure floor.
pub(crate) fn unified_excess(total: u64, avail: Option<u64>) -> u64 {
    if total == 0 {
        return 0;
    }
    avail.unwrap_or(0).saturating_sub(pressure_floor(total))
}

/// Host headroom above the floor, `None` when discrete telemetry misses.
pub fn host_excess(total: u64, avail: Option<u64>, unified: bool) -> Option<u64> {
    if unified {
        Some(unified_excess(total, avail))
    } else if total == 0 {
        None
    } else {
        avail.map(|a| a.saturating_sub(discrete_floor(total)))
    }
}

/// Discrete plan-step budget scaled from host headroom above the floor.
pub fn discrete_plan_budget(excess: u64) -> usize {
    ((excess / 4) / 2048).clamp(MAX_PREPARED_STEPS as u64, MAX_UNIFIED_PLAN_STEPS as u64) as usize
}

/// Unified `(max_graphs, graph_steps, plan_steps)` split across caches.
pub fn unified_budget(excess: u64) -> (usize, usize, usize) {
    let plan_steps = ((excess / 8).saturating_mul(3) / 2048)
        .clamp(UNIFIED_PREPARED_STEPS as u64, MAX_UNIFIED_PLAN_STEPS as u64)
        as usize;
    let (graphs, graph_steps) = unified_graph_budget(excess / 8);
    (graphs, graph_steps, plan_steps)
}

/// Host headroom floor triggering full unified-memory cache wipe.
pub(crate) fn critical_floor(total: u64) -> u64 {
    (pressure_floor(total) / 2).min(CRITICAL_FLOOR_MAX)
}

/// Cache eviction scope agreed across ranks under pressure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum CacheTrim {
    #[default]
    None = 0,
    Partial = 1,
    Full = 2,
}

impl CacheTrim {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::None,
            1 => Self::Partial,
            _ => Self::Full,
        }
    }

    /// Unified-memory trim level from current host headroom.
    pub fn unified(total: u64, avail: Option<u64>) -> Self {
        let Some(avail) = avail else {
            return Self::None;
        };
        if total == 0 || avail >= pressure_floor(total) {
            Self::None
        } else if avail < critical_floor(total) {
            Self::Full
        } else {
            Self::Partial
        }
    }
}

/// Plan id and bound dims sharing one graph set.
pub type GraphKey = (u64, Vec<(DimName, u32)>);

/// Recorded step range plus L2 window policy.
pub type GraphRange = (usize, usize, bool, usize, usize);

/// Per-range `(buffer_indices, bound_ptrs, l2_ptr)` snapshot.
type RangeMeta = (Vec<u32>, Vec<u64>, u64);

/// Recorded step ranges for one binding and its addresses.
pub struct GraphSet<G> {
    pub ptrs: Vec<u64>,
    pub ranges: HashMap<GraphRange, G>,
    pub(crate) meta: HashMap<GraphRange, RangeMeta>,
    pub(crate) order: VecDeque<GraphRange>,
    pub steps: usize,
}

impl<G> GraphSet<G> {
    /// True when `range` matches current `ptrs` and `l2_ptr`.
    pub fn range_hits(&self, range: &GraphRange, ptrs: &[u64], l2_ptr: u64) -> bool {
        if !self.ranges.contains_key(range) {
            return false;
        }
        match self.meta.get(range) {
            Some((bufs, saved, l2)) => {
                *l2 == l2_ptr
                    && bufs.len() == saved.len()
                    && bufs
                        .iter()
                        .zip(saved)
                        .all(|(&b, &p)| ptrs.get(b as usize) == Some(&p))
            }
            None => self.ptrs == ptrs,
        }
    }

    pub(crate) fn insert_entry(
        &mut self,
        range: GraphRange,
        graph: G,
        max_weight: usize,
    ) -> Vec<G> {
        let range_steps = range.1.saturating_sub(range.0);
        let mut evicted = Vec::new();
        if let Some(old) = self.ranges.insert(range, graph) {
            evicted.push(old);
            if let Some(pos) = self.order.iter().position(|r| *r == range) {
                self.order.remove(pos);
            }
        } else {
            self.steps = self.steps.saturating_add(range_steps);
        }
        self.order.push_back(range);
        while self.ranges.len() > 1 && self.steps > max_weight {
            let Some(old_range) = self.order.pop_front() else {
                break;
            };
            if old_range == range {
                self.order.push_back(old_range);
                break;
            }
            if let Some(old) = self.ranges.remove(&old_range) {
                self.meta.remove(&old_range);
                self.steps = self
                    .steps
                    .saturating_sub(old_range.1.saturating_sub(old_range.0));
                evicted.push(old);
            }
        }
        evicted
    }
}

/// Inserts one range-scoped `graph` without evicting unaffected sibling ranges.
pub fn store_range<G>(
    graphs: &mut Lru<GraphKey, GraphSet<G>>,
    key: GraphKey,
    range: GraphRange,
    bufs: Vec<u32>,
    ptrs: &[u64],
    l2_ptr: u64,
    graph: G,
) -> Vec<G> {
    let saved: Vec<u64> = bufs.iter().map(|&b| ptrs[b as usize]).collect();
    let range_steps = range.1.saturating_sub(range.0);
    let max_weight = graphs.max_weight();
    if let Some(set) = graphs.get_mut(&key) {
        set.ptrs = ptrs.to_vec();
        set.meta.insert(range, (bufs, saved, l2_ptr));
        let mut evicted = set.insert_entry(range, graph, max_weight);
        let new_steps = set.steps;
        for old_set in graphs.set_weight(&key, new_steps) {
            evicted.extend(old_set.ranges.into_values());
        }
        return evicted;
    }
    let set = GraphSet {
        ptrs: ptrs.to_vec(),
        ranges: HashMap::from([(range, graph)]),
        meta: HashMap::from([(range, (bufs, saved, l2_ptr))]),
        order: VecDeque::from([range]),
        steps: range_steps,
    };
    let mut evicted = Vec::new();
    for old_set in graphs.insert_weighted(key, set, range_steps) {
        evicted.extend(old_set.ranges.into_values());
    }
    evicted
}

fn remap_hit(ptr: u64, remaps: &[(u64, u64, u64, usize)]) -> Option<(u64, u64)> {
    remaps
        .iter()
        .find(|&&(lo, hi, _, _)| ptr >= lo && ptr < hi)
        .map(|&(lo, _, dst, _)| (lo, dst))
}

/// Evicts only ranges touching `dead` for which `keep` returns false.
pub fn drain_dead_ranges<G>(
    graphs: &mut Lru<GraphKey, GraphSet<G>>,
    dead: &HashSet<u64>,
    mut keep: impl FnMut(&G) -> bool,
) -> Vec<G> {
    let mut dropped = Vec::new();
    let mut kept_keys = VecDeque::with_capacity(graphs.order.len());
    for key in std::mem::take(&mut graphs.order) {
        let Some((mut set, old_w)) = graphs.entries.remove(&key) else {
            continue;
        };
        graphs.total_weight = graphs.total_weight.saturating_sub(old_w);
        let mut kept_order = VecDeque::with_capacity(set.order.len());
        for r in std::mem::take(&mut set.order) {
            let touches = match set.meta.get(&r) {
                Some((_, saved, l2)) => {
                    saved.iter().any(|p| dead.contains(p)) || (*l2 != 0 && dead.contains(l2))
                }
                None => set.ptrs.iter().any(|p| dead.contains(p)),
            };
            if touches && set.ranges.get(&r).is_some_and(|g| !keep(g)) {
                if let Some(g) = set.ranges.remove(&r) {
                    set.meta.remove(&r);
                    set.steps = set.steps.saturating_sub(r.1.saturating_sub(r.0));
                    dropped.push(g);
                }
            } else {
                kept_order.push_back(r);
            }
        }
        set.order = kept_order;
        if !set.ranges.is_empty() {
            let w = set.steps;
            graphs.total_weight = graphs.total_weight.saturating_add(w);
            graphs.entries.insert(key.clone(), (set, w));
            kept_keys.push_back(key);
        }
    }
    graphs.order = kept_keys;
    dropped
}

/// Rebinds cached ranges touching `remaps`, evicting any range that fails.
pub fn rebind_ranges<G>(
    graphs: &mut Lru<GraphKey, GraphSet<G>>,
    remaps: &[(u64, u64, u64, usize)],
    mut rebind: impl FnMut(&mut G) -> bool,
) -> Vec<G> {
    let mut dropped = Vec::new();
    let mut kept_keys = VecDeque::with_capacity(graphs.order.len());
    for key in std::mem::take(&mut graphs.order) {
        let Some((mut set, old_w)) = graphs.entries.remove(&key) else {
            continue;
        };
        graphs.total_weight = graphs.total_weight.saturating_sub(old_w);
        let mut kept_order = VecDeque::with_capacity(set.order.len());
        for r in std::mem::take(&mut set.order) {
            let (touches, bad_l2) = match set.meta.get(&r) {
                Some((_, saved, l2)) => (
                    saved.iter().any(|&p| remap_hit(p, remaps).is_some()),
                    *l2 != 0 && remap_hit(*l2, remaps).is_some(),
                ),
                None => (
                    set.ptrs.iter().any(|&p| remap_hit(p, remaps).is_some()),
                    false,
                ),
            };
            if !touches && !bad_l2 {
                kept_order.push_back(r);
                continue;
            }
            let ok = !bad_l2 && set.ranges.get_mut(&r).is_some_and(&mut rebind);
            if ok {
                if let Some((_, saved, _)) = set.meta.get_mut(&r) {
                    for p in saved {
                        if let Some((lo, dst)) = remap_hit(*p, remaps) {
                            *p = dst + (*p - lo);
                        }
                    }
                }
                kept_order.push_back(r);
            } else if let Some(g) = set.ranges.remove(&r) {
                set.meta.remove(&r);
                set.steps = set.steps.saturating_sub(r.1.saturating_sub(r.0));
                dropped.push(g);
            }
        }
        for p in &mut set.ptrs {
            if let Some((lo, dst)) = remap_hit(*p, remaps) {
                *p = dst + (*p - lo);
            }
        }
        set.order = kept_order;
        if !set.ranges.is_empty() {
            let w = set.steps;
            graphs.total_weight = graphs.total_weight.saturating_add(w);
            graphs.entries.insert(key.clone(), (set, w));
            kept_keys.push_back(key);
        }
    }
    graphs.order = kept_keys;
    dropped
}

/// Moves cached graph sets from `old_id` to `new_id`.
pub fn rekey_graphs<G>(
    graphs: &mut Lru<GraphKey, GraphSet<G>>,
    old_id: u64,
    new_id: u64,
) -> Vec<G> {
    if old_id == new_id {
        return Vec::new();
    }
    let mut evicted = Vec::new();
    let mut moved = Vec::new();
    let mut kept = VecDeque::with_capacity(graphs.order.len());
    for key in std::mem::take(&mut graphs.order) {
        if key.0 == old_id {
            if let Some((set, w)) = graphs.entries.remove(&key) {
                graphs.total_weight = graphs.total_weight.saturating_sub(w);
                moved.push(((new_id, key.1), set, w));
            }
        } else {
            kept.push_back(key);
        }
    }
    graphs.order = kept;
    for (new_key, set, w) in moved {
        if let Some(prev) = graphs.remove(&new_key) {
            evicted.extend(prev.ranges.into_values());
        }
        for old_set in graphs.insert_weighted(new_key, set, w) {
            evicted.extend(old_set.ranges.into_values());
        }
    }
    evicted
}

/// Sorted unique buffer indices touched by `steps` in `plan`.
pub fn range_bufs(plan: &Plan, steps: Range<usize>) -> Vec<u32> {
    let mut bufs = Vec::new();
    for (_, step) in plan.sequence(steps) {
        bufs.extend(step.reads.iter().map(|s| s.buffer));
        bufs.push(step.write.buffer);
        bufs.extend(step.also.iter().map(|s| s.buffer));
        if let Some(s) = step.table {
            bufs.push(s.buffer);
        }
        if let Some(s) = step.index_table {
            bufs.push(s.buffer);
        }
    }
    bufs.sort_unstable();
    bufs.dedup();
    bufs
}

/// True when `b` matches `a` modulo grown dedicated kept buffers.
pub fn same_kept_layout(a: &Plan, b: &Plan) -> bool {
    if a.buffers.len() != b.buffers.len()
        || a.pool_pages > b.pool_pages
        || a.zones != b.zones
        || a.ranks != b.ranks
        || a.rank != b.rank
        || a.commits != b.commits
        || a.promotes != b.promotes
        || a.batch_rows != b.batch_rows
        || a.table != b.table
        || a.index_table != b.index_table
        || a.index_pool_pages != b.index_pool_pages
        || a.counters != b.counters
        || a.weights != b.weights
        || a.kept != b.kept
        || a.kept_info != b.kept_info
        || a.inputs != b.inputs
        || a.outputs != b.outputs
    {
        return false;
    }
    let mut any_grew = false;
    for (i, (&old_b, &new_b)) in a.buffers.iter().zip(&b.buffers).enumerate() {
        if old_b == new_b {
            continue;
        }
        if new_b < old_b {
            return false;
        }
        let u = i as u32;
        let lone_kept = a.kept.iter().filter(|(_, s)| s.buffer == u).count() == 1
            && a.kept.iter().any(|(_, s)| s.buffer == u && s.offset == 0);
        let shared = a.weights.iter().any(|w| w.slot.buffer == u)
            || a.table.is_some_and(|s| s.buffer == u)
            || a.index_table.is_some_and(|s| s.buffer == u)
            || a.counters.is_some_and(|s| s.buffer == u)
            || a.inputs.iter().any(|s| s.buffer == u)
            || a.outputs.iter().any(|o| o.slot.buffer == u);
        if !lone_kept || shared {
            return false;
        }
        any_grew = true;
    }
    any_grew && a.staged == b.staged && a.steps == b.steps
}

/// Removes a cached plan matching `target` modulo grown kept buffers.
pub fn take_matching_plan<K>(
    plans: &mut Lru<u64, Prepared<K>>,
    target: &Plan,
) -> Option<(u64, Prepared<K>)> {
    let found = plans.order.iter().rev().copied().find(|id| {
        plans
            .get(id)
            .is_some_and(|c| same_kept_layout(&c.plan, target))
    })?;
    plans.remove(&found).map(|c| (found, c))
}

/// Compiled kernel and dispatch tables for one inactive plan.
pub struct Prepared<K> {
    pub plan: Arc<Plan>,
    pub kernels: Vec<K>,
    pub planned: Vec<K>,
    pub entries: Vec<(String, usize)>,
    pub uses: Vec<usize>,
    pub planned_waits: Vec<bool>,
    pub waits: Vec<bool>,
    pub resident: Vec<bool>,
    pub planned_marked: Vec<bool>,
    pub step_marked: Vec<bool>,
    /// The runner's `swaps` when `kernels` and `attrs` were current.
    pub swaps: u64,
    pub attrs: Vec<Option<KernelAttrs>>,
    pub range_dims: HashMap<(usize, usize), Vec<DimName>>,
    pub bound: Vec<usize>,
    pub ptrs: Vec<u64>,
    pub raw_buffers: Vec<usize>,
    pub bound_gen: Option<u64>,
    pub beside: u64,
}

/// Bounded map evicting least recently used entries by weight.
pub struct Lru<K, V> {
    cap: usize,
    max_weight: usize,
    total_weight: usize,
    entries: HashMap<K, (V, usize)>,
    order: VecDeque<K>,
}

impl<K: Eq + Hash + Clone, V> Lru<K, V> {
    pub fn new(cap: usize) -> Self {
        Self::bounded(cap, usize::MAX)
    }

    pub fn bounded(cap: usize, max_weight: usize) -> Self {
        Self {
            cap,
            max_weight,
            total_weight: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn max_weight(&self) -> usize {
        self.max_weight
    }

    pub fn total_weight(&self) -> usize {
        self.total_weight
    }

    pub fn set_budget(&mut self, cap: usize, max_weight: usize) {
        self.cap = cap;
        self.max_weight = max_weight;
    }

    pub fn get(&self, key: &K) -> Option<&V> {
        self.entries.get(key).map(|(v, _)| v)
    }

    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        if self.entries.contains_key(key) {
            self.touch(key);
        }
        self.entries.get_mut(key).map(|(v, _)| v)
    }

    pub fn remove(&mut self, key: &K) -> Option<V> {
        let (value, weight) = self.entries.remove(key)?;
        self.total_weight = self.total_weight.saturating_sub(weight);
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        Some(value)
    }

    /// Inserts `value` with `weight`, returning evicted entries.
    pub fn insert_weighted(&mut self, key: K, value: V, weight: usize) -> Vec<V> {
        if let Some((_, old_w)) = self.entries.insert(key.clone(), (value, weight)) {
            self.total_weight = self.total_weight.saturating_sub(old_w);
        }
        self.total_weight = self.total_weight.saturating_add(weight);
        self.touch(&key);
        self.evict_preserving(&key)
    }

    /// Updates `key`'s weight and returns evicted entries.
    pub(crate) fn set_weight(&mut self, key: &K, weight: usize) -> Vec<V> {
        if let Some((_, w)) = self.entries.get_mut(key) {
            self.total_weight = self.total_weight.saturating_sub(*w).saturating_add(weight);
            *w = weight;
            self.touch(key);
        }
        self.evict_preserving(key)
    }

    fn evict_preserving(&mut self, keep: &K) -> Vec<V> {
        let mut evicted = Vec::new();
        while self.entries.len() > 1
            && (self.entries.len() > self.cap || self.total_weight > self.max_weight)
        {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if &old == keep {
                self.order.push_back(old);
                break;
            }
            if let Some((value, weight)) = self.entries.remove(&old) {
                self.total_weight = self.total_weight.saturating_sub(weight);
                evicted.push(value);
            }
        }
        evicted
    }

    /// Evicts oldest entries until at most `max_len` and `max_weight` remain.
    pub fn trim_to(&mut self, max_len: usize, max_weight: usize) -> Vec<V> {
        let mut evicted = Vec::new();
        let keep_min = usize::from(max_len > 0 && max_weight > 0);
        while self.entries.len() > keep_min
            && (self.entries.len() > max_len || self.total_weight > max_weight)
        {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if let Some((value, weight)) = self.entries.remove(&old) {
                self.total_weight = self.total_weight.saturating_sub(weight);
                evicted.push(value);
            }
        }
        evicted
    }

    /// Removes entries whose key matches `drop_when` and returns them.
    pub fn drain_if_key(&mut self, mut drop_when: impl FnMut(&K) -> bool) -> Vec<V> {
        let mut dropped = Vec::new();
        let mut kept = VecDeque::with_capacity(self.order.len());
        for key in std::mem::take(&mut self.order) {
            if drop_when(&key) {
                if let Some((value, weight)) = self.entries.remove(&key) {
                    self.total_weight = self.total_weight.saturating_sub(weight);
                    dropped.push(value);
                }
            } else {
                kept.push_back(key);
            }
        }
        self.order = kept;
        dropped
    }

    /// Removes entries matching `drop_when` and returns them.
    pub fn drain_if(&mut self, mut drop_when: impl FnMut(&V) -> bool) -> Vec<V> {
        let mut dropped = Vec::new();
        let mut kept = VecDeque::with_capacity(self.order.len());
        for key in std::mem::take(&mut self.order) {
            if self.entries.get(&key).is_some_and(|(v, _)| drop_when(v)) {
                if let Some((value, weight)) = self.entries.remove(&key) {
                    self.total_weight = self.total_weight.saturating_sub(weight);
                    dropped.push(value);
                }
            } else {
                kept.push_back(key);
            }
        }
        self.order = kept;
        dropped
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_weight = 0;
    }

    fn touch(&mut self, key: &K) {
        if self.order.back() == Some(key) {
            return;
        }
        if let Some(pos) = self.order.iter().position(|k| k == key)
            && let Some(moved) = self.order.remove(pos)
        {
            self.order.push_back(moved);
            return;
        }
        self.order.push_back(key.clone());
    }
}
