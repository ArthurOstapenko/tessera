use crate::cache::{GraphKey, GraphSet, Lru, store_graph};
use tessera_graph::DimName;

#[test]
fn lru_evicts_by_weight() {
    let mut lru: Lru<u64, &'static str> = Lru::bounded(8, 100);
    assert!(lru.insert_weighted(1, "a", 40).is_empty());
    assert!(lru.insert_weighted(2, "b", 40).is_empty());
    // Touch 1 so 2 becomes oldest.
    assert_eq!(lru.get_mut(&1), Some(&mut "a"));
    // Inserting 3 (weight 50) exceeds 100 and evicts 2.
    let evicted = lru.insert_weighted(3, "c", 50);
    assert_eq!(evicted, vec!["b"]);
    assert_eq!(lru.get(&1), Some(&"a"));
    assert_eq!(lru.get(&2), None);
    assert_eq!(lru.get(&3), Some(&"c"));

    // A single entry larger than max_weight is never self-evicted.
    let evicted = lru.insert_weighted(4, "huge", 250);
    assert_eq!(evicted, vec!["a", "c"]);
    assert_eq!(lru.get(&4), Some(&"huge"));
    assert_eq!(lru.remove(&4), Some("huge"));
    assert!(lru.is_empty());
}

#[test]
fn graph_step_eviction() {
    let mut graphs: Lru<GraphKey, GraphSet<u32>> = Lru::bounded(16, 100);
    let k1: GraphKey = (1, vec![(DimName::Context, 256)]);
    let k2: GraphKey = (2, vec![(DimName::Context, 256)]);
    let k3: GraphKey = (3, vec![(DimName::Context, 256)]);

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
    assert!(graphs.get(&k3).is_some());

    // One graph set trims older ranges to stay bounded.
    let single_ev = store_graph(&mut graphs, k3.clone(), (50, 120, false, 0, 0), &[20], 302);
    assert_eq!(single_ev, vec![301, 201]);
    let set = graphs.get(&k3).expect("k3 resident");
    assert_eq!(set.steps, 70);
    assert!(set.ranges.contains_key(&(50, 120, false, 0, 0)));
    assert!(!set.ranges.contains_key(&(0, 50, false, 0, 0)));
}
