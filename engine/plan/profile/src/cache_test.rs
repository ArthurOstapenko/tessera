use crate::cache::{
    CRITICAL_FLOOR_MAX, CacheTrim, GraphKey, GraphRange, GraphSet, LARGE_GRAPH_STEPS,
    LARGE_MAX_GRAPHS, LARGE_MEM_BYTES, Lru, MAX_GRAPH_STEPS, MAX_GRAPHS, MAX_PREPARED_STEPS,
    MAX_UNIFIED_PLAN_STEPS, PRESSURE_FLOOR_MAX, UNIFIED_GRAPH_STEPS, UNIFIED_MAX_GRAPHS,
    UNIFIED_PREPARED_STEPS, discrete_plan_budget, drain_dead_ranges, graph_budget, host_excess,
    prepared_budget, rebind_ranges, rekey_graphs, same_kept_layout, store_range, unified_budget,
    unified_excess,
};
use std::collections::{HashMap, HashSet, VecDeque};
use tessera_graph::DimName;
use tessera_lower::{Plan, Slot};

fn store_graph<G>(
    graphs: &mut Lru<GraphKey, GraphSet<G>>,
    key: GraphKey,
    range: GraphRange,
    ptrs: &[u64],
    graph: G,
) -> Vec<G> {
    let (steps, max) = (range.1.saturating_sub(range.0), graphs.max_weight());
    let mut evicted = Vec::new();
    if let Some(set) = graphs.get_mut(&key) {
        if set.ptrs != ptrs {
            set.ptrs = ptrs.to_vec();
            evicted.extend(std::mem::take(&mut set.ranges).into_values());
            set.meta.clear();
            set.order.clear();
            set.steps = 0;
        }
        evicted.extend(set.insert_entry(range, graph, max));
        let next = set.steps;
        for old in graphs.set_weight(&key, next) {
            evicted.extend(old.ranges.into_values());
        }
        return evicted;
    }
    let set = GraphSet {
        ptrs: ptrs.to_vec(),
        ranges: HashMap::from([(range, graph)]),
        meta: HashMap::new(),
        order: VecDeque::from([range]),
        steps,
    };
    for old in graphs.insert_weighted(key, set, steps) {
        evicted.extend(old.ranges.into_values());
    }
    evicted
}

#[test]
fn graph_budget_memory() {
    let (ug, us) = (UNIFIED_MAX_GRAPHS, UNIFIED_GRAPH_STEPS);
    let (mg, ms) = (MAX_GRAPHS, MAX_GRAPH_STEPS);
    let (lg, ls) = (LARGE_MAX_GRAPHS, LARGE_GRAPH_STEPS);
    let (up, mp) = (UNIFIED_PREPARED_STEPS, MAX_UNIFIED_PLAN_STEPS);
    let (pf, g8, d0) = (PRESSURE_FLOOR_MAX, 8 << 30, MAX_PREPARED_STEPS);
    let (k, s5, t) = (1024u64, 524_288, 128 << 30);
    assert_eq!(graph_budget(0, false), (mg, ms));
    assert_eq!(graph_budget(LARGE_MEM_BYTES - 1, false), (mg, ms));
    assert_eq!(graph_budget(LARGE_MEM_BYTES, false), (lg, ls));
    assert_eq!(prepared_budget(false), d0);
    const { assert!(UNIFIED_PREPARED_STEPS < MAX_PREPARED_STEPS) };
    // GB10 is integrated without pinned-memory support.
    let gb10 = tessera_gpukit::Platform::preset("cuda", "sm_121").unwrap();
    assert!(gb10.integrated && !gb10.row.as_ref().unwrap().pinned);
    assert_eq!(graph_budget(t, gb10.integrated), (lg, s5));
    assert_eq!(prepared_budget(gb10.integrated), up);
    // Proportional unified budgets and OOM floors across 16..256 GiB.
    let ub = |tot, av| unified_budget(unified_excess(tot, Some(av)));
    for (gib, init, crit, pres, avail, ample) in [
        (16u64, (ug, us), 128u64, 256u64, k, (ug, us, 147_456)),
        (32, (ug, us), 256, 512, 2560, (ug, us, 393_216)),
        (64, (mg, ms), k, 2 * k, 10 * k, (lg, s5, 1_572_864)),
        (128, (lg, s5), 2 * k, 4 * k, 20 * k, (lg, ls, 3_145_728)),
        (256, (lg, ls), 2 * k, 4 * k, 68 * k, (lg, ls, mp)),
    ] {
        let (tot, c, p, a) = (gib << 30, (crit << 20) - 1, (pres << 20) - 1, avail << 20);
        assert_eq!(graph_budget(tot, true), init);
        assert_eq!(CacheTrim::unified(tot, Some(c)), CacheTrim::Full);
        assert_eq!(CacheTrim::unified(tot, Some(p)), CacheTrim::Partial);
        assert_eq!(CacheTrim::unified(tot, Some(a)), CacheTrim::None);
        assert_eq!((ub(tot, p), ub(tot, a)), ((ug, us, up), ample));
    }
    assert!(graph_budget(0, true) == (ug, us) && graph_budget(512 << 30, true) == (lg, ls));
    assert_eq!(graph_budget(u64::MAX, true), (lg, ls));
    // Headroom-scaled unified budget preserves tight floors and caps growth.
    let (ue, he) = (unified_excess, host_excess);
    assert!(ue(0, Some(64 << 30)) == 0 && ue(t, None) == 0 && ue(t, Some(pf)) == 0);
    assert_eq!(ue(t, Some(pf + g8)), g8);
    for (ex, want, disc) in [
        (0, (ug, us, up), d0),
        (256 << 20, (ug, us, up), d0),
        (2 << 30, (ug, us, 393_216), d0),
        (4 << 30, (mg, ms, 786_432), s5),
        (g8, (lg, s5, 1_572_864), 1_048_576),
        (16 << 30, (lg, ls, 3_145_728), 2_097_152),
        (32 << 30, (lg, ls, mp), mp),
        (64 << 30, (lg, ls, mp), mp),
        (u64::MAX, (lg, ls, mp), mp),
    ] {
        assert_eq!((unified_budget(ex), discrete_plan_budget(ex)), (want, disc));
        assert!(ex < (4 << 30) || ex == u64::MAX || (2 * want.2 + want.1) as u64 <= ex / 2048);
    }
    let db = |g: u64, a: u64| discrete_plan_budget(he(g << 30, Some(a << 30), false).unwrap());
    assert!(he(0, Some(64 << 30), false).is_none() && he(t, None, false).is_none());
    assert!(he(t, None, true) == Some(0) && he(t, Some(pf), true) == Some(0));
    assert!(he(t, Some(6 << 30), true) == Some(2 << 30) && he(t, Some(pf + g8), true) == Some(g8));
    // Discrete hosts keep min(total/64, 2 GiB) at >= 64 GiB.
    assert!(db(32, 6) == 720_896 && db(64, 4) == 393_216);
    assert!(db(128, 6) == 524_288 && db(256, 10) == 1_048_576);
    assert!(he(t, Some(2 << 30), false) == Some(0) && he(t, Some(4 << 30), false) == Some(2 << 30));
}

#[test]
fn graph_step_eviction() {
    let mut graphs: Lru<GraphKey, GraphSet<u32>> = Lru::bounded(16, 100);
    let [k1, k2, k3]: [GraphKey; 3] = [1, 2, 3].map(|id| (id, vec![(DimName::Context, 256)]));
    assert!(store_graph(&mut graphs, k1.clone(), (0, 60, false, 0, 0), &[10], 101).is_empty());
    // Stale ptrs replace the old graph and reset weight.
    let stale = store_graph(&mut graphs, k1.clone(), (0, 40, false, 0, 0), &[20], 102);
    assert_eq!(stale, vec![101]);
    // Total weight is now 40 + 40 = 80 <= 100.
    assert!(store_graph(&mut graphs, k2.clone(), (0, 40, false, 0, 0), &[20], 201).is_empty());
    // Adding k3 (50 steps) exceeds 100 and evicts k1.
    let evicted = store_graph(&mut graphs, k3.clone(), (0, 50, false, 0, 0), &[20], 301);
    assert_eq!(evicted, vec![102]);
    assert!(graphs.get(&k1).is_none());
    assert!(graphs.get(&k2).is_some());

    // One graph set trims older ranges to stay bounded.
    let single_ev = store_graph(&mut graphs, k3.clone(), (50, 120, false, 0, 0), &[20], 302);
    assert_eq!(single_ev, vec![301, 201]);
    let set = graphs.get(&k3).expect("k3 resident");
    assert_eq!(set.steps, 70);
    assert!(set.ranges.contains_key(&(50, 120, false, 0, 0)));
    assert!(!set.ranges.contains_key(&(0, 50, false, 0, 0)));
    // Draining all entries returns every key and resets total weight.
    let mut plans: Lru<u64, u64> = Lru::bounded(usize::MAX, 100);
    assert!(plans.insert_weighted(1, 10, 60).is_empty());
    assert!(plans.insert_weighted(2, 20, 40).is_empty());
    let mut drained = plans.drain_if(|_| true);
    drained.sort_unstable();
    assert_eq!(drained, vec![10, 20]);
    assert!(plans.is_empty());
    assert!(plans.insert_weighted(3, 30, 90).is_empty());
    // Partial LRU trim preserves hottest keys and exact weight accounting.
    let mut hot: Lru<u64, u64> = Lru::bounded(16, 1000);
    for i in 1..=4 {
        assert!(hot.insert_weighted(i, i * 10, 40).is_empty());
    }
    assert_eq!(hot.get_mut(&1), Some(&mut 10)); // touch 1 so {4, 1} are MRU
    assert_eq!(hot.trim_to(2, 80), vec![20, 30]);
    assert_eq!((hot.len(), hot.total_weight()), (2, 80));
    assert_eq!((hot.get(&1), hot.get(&4)), (Some(&10), Some(&40)));
    assert_eq!(hot.drain_if_key(|k| *k == 4), vec![40]);
    assert_eq!((hot.len(), hot.total_weight()), (1, 40));
}

#[test]
fn pressure_levels() {
    // Moderate pressure trims, critical headroom wipes caches.
    for (tot, avail, want) in [
        (0, Some(0), CacheTrim::None),
        (128 << 30, None, CacheTrim::None),
        (128 << 30, Some(PRESSURE_FLOOR_MAX), CacheTrim::None),
        (128 << 30, Some(PRESSURE_FLOOR_MAX - 1), CacheTrim::Partial),
        (128 << 30, Some(CRITICAL_FLOOR_MAX), CacheTrim::Partial),
        (128 << 30, Some(CRITICAL_FLOOR_MAX - 1), CacheTrim::Full),
        (64 << 30, Some(2 << 30), CacheTrim::None),
        (64 << 30, Some(1 << 30), CacheTrim::Partial),
        (64 << 30, Some((1 << 30) - 1), CacheTrim::Full),
        ((64 << 30) - 1, Some((1 << 30) - 1), CacheTrim::None),
        ((64 << 30) - 1, Some((1 << 30) - 2), CacheTrim::Partial),
    ] {
        assert_eq!(CacheTrim::unified(tot, avail), want);
    }
}

#[test]
fn range_rebind_and_rekey() {
    let mut g: Lru<GraphKey, GraphSet<(u32, bool)>> = Lru::bounded(16, 200);
    let k1: GraphKey = (10, vec![(DimName::Context, 256)]);
    let (r_kv, r_post) = ((0, 20, false, 0, 0), (20, 30, false, 0, 0));
    let ptrs = [0x1000u64, 0x2000, 0x3000];
    assert!(store_range(&mut g, k1.clone(), r_kv, vec![0, 1, 2], &ptrs, 0, (1, true)).is_empty());
    assert!(store_range(&mut g, k1.clone(), r_post, vec![2], &ptrs, 0, (2, false)).is_empty());
    // Non-KV range survives dead KV eviction while un-rebindable ranges drop.
    let dead = HashSet::from([0x1000u64, 0x2000]);
    assert!(drain_dead_ranges(&mut g, &dead, |&(_, ok)| ok).is_empty());
    assert_eq!(g.total_weight(), 30);
    // ABA swap relocates 0x1000 <-> 0x2000 cleanly without chaining corruption.
    let swap = [
        (0x1000, 0x1100, 0x2000, 0x200),
        (0x2000, 0x2100, 0x1000, 0x200),
    ];
    assert!(rebind_ranges(&mut g, &swap, |(_, ok)| *ok).is_empty());
    let next_ptrs = [0x2000u64, 0x1000, 0x3000];
    let set = g.get(&k1).unwrap();
    assert!(set.range_hits(&r_kv, &next_ptrs, 0) && set.range_hits(&r_post, &next_ptrs, 0));
    // Re-keying moves surviving graphs to a fresh plan id.
    let k2: GraphKey = (20, vec![(DimName::Context, 256)]);
    assert!(rekey_graphs(&mut g, 10, 20).is_empty());
    assert!(g.get(&k1).is_none() && g.get(&k2).unwrap().range_hits(&r_kv, &next_ptrs, 0));
    // Failed rebind evicts the KV range, keeping non-KV alive.
    let grow = [(0x2000, 0x2200, 0x4000, 0x400)];
    let dropped = rebind_ranges(&mut g, &grow, |_| false);
    assert_eq!(dropped, vec![(1, true)]);
    let after = [0x4000u64, 0x1000, 0x3000];
    assert_eq!(g.total_weight(), 10);
    assert!(!g.get(&k2).unwrap().range_hits(&r_kv, &after, 0));
    assert!(g.get(&k2).unwrap().range_hits(&r_post, &after, 0));
    // Structural kept layout matches growth only, rejecting equal or shrink.
    let base = Plan {
        id: 1,
        buffers: vec![1024, 256],
        kept: vec![(0, Slot::floats(0, 64))],
        pool_pages: 4,
        ..Plan::default()
    };
    let with = |id, buffers, pool_pages| Plan {
        id,
        buffers,
        pool_pages,
        ..base.clone()
    };
    assert!(same_kept_layout(&base, &with(2, vec![4096, 256], 16)));
    assert!(!same_kept_layout(&base, &base));
    assert!(!same_kept_layout(&base, &with(3, vec![512, 256], 2)));
    assert!(!same_kept_layout(&base, &with(4, vec![1024, 512], 4)));
}
