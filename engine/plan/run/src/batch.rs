//! Parallel batch plan lowering over a shared `tessera_lower::Cache`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tessera_graph::{DimName, Graph};
use tessera_lower::{Cache, CacheKey, Device, Error, Plan, Wants, lower_upto};

/// One plan request for `wanting_batch`.
pub struct PlanSpec<'a> {
    pub graph: &'a Graph,
    pub entry: usize,
    pub wants: Wants,
    pub sizes: Vec<(DimName, u64)>,
    pub upto: &'a [DimName],
}

impl<'a> PlanSpec<'a> {
    pub fn new(
        graph: &'a Graph,
        entry: usize,
        wants: Wants,
        sizes: Vec<(DimName, u64)>,
        upto: &'a [DimName],
    ) -> Self {
        Self {
            graph,
            entry,
            wants,
            sizes,
            upto,
        }
    }
}

/// Lowers missing specs in parallel and caches each plan.
pub fn wanting_batch(
    cache: &mut Cache,
    specs: &[PlanSpec<'_>],
    device: &Device,
) -> Vec<Result<Arc<Plan>, Error>> {
    let mut plan_slots = Vec::with_capacity(specs.len());
    let mut misses: Vec<(usize, CacheKey)> = Vec::new();
    let mut pending: HashMap<CacheKey, usize> = HashMap::new();
    for (i, s) in specs.iter().enumerate() {
        let key = cache.plan_key(s.graph, s.entry, s.wants, &s.sizes, s.upto, device);
        if let Some(plan) = cache.peek_plan(&key) {
            plan_slots.push(Ok((key, plan)));
        } else if let Some(&m) = pending.get(&key) {
            plan_slots.push(Err((m, key)));
        } else {
            let m = misses.len();
            pending.insert(key.clone(), m);
            misses.push((i, key.clone()));
            plan_slots.push(Err((m, key)));
        }
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(misses.len());
    let mut lowered: Vec<Option<Result<Plan, Error>>> = if workers <= 1 {
        misses
            .iter()
            .map(|(i, key)| {
                let s = &specs[*i];
                Some(lower_upto(
                    s.graph, s.entry, s.wants, &key.3, s.upto, device,
                ))
            })
            .collect()
    } else {
        let devices: Vec<Device> = (0..workers).map(|_| device.clone()).collect();
        let slots: Vec<_> = (0..misses.len()).map(|_| Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for dev in devices {
                let (misses, slots, next) = (&misses, &slots, &next);
                scope.spawn(move || {
                    loop {
                        let m = next.fetch_add(1, Ordering::Relaxed);
                        if m >= misses.len() {
                            break;
                        }
                        let (i, ref key) = misses[m];
                        let s = &specs[i];
                        *slots[m].lock().expect("lower slot") =
                            Some(lower_upto(s.graph, s.entry, s.wants, &key.3, s.upto, &dev));
                    }
                });
            }
        });
        slots
            .into_iter()
            .map(|s| s.into_inner().expect("lower slot"))
            .collect()
    };
    let mut inserted: Vec<Option<Arc<Plan>>> = vec![None; misses.len()];
    plan_slots
        .into_iter()
        .enumerate()
        .map(|(i, slot)| match slot {
            Ok((key, plan)) => Ok(cache.touch_cached(key, plan)),
            Err((m, key)) => {
                if let Some(plan) = &inserted[m] {
                    Ok(cache.touch_cached(key, Arc::clone(plan)))
                } else if let Some(res) = lowered[m].take() {
                    res.map(|p| {
                        let arc = cache.commit_plan(key, p);
                        inserted[m] = Some(Arc::clone(&arc));
                        arc
                    })
                } else {
                    let s = &specs[i];
                    lower_upto(s.graph, s.entry, s.wants, &key.3, s.upto, device)
                        .map(|p| cache.commit_plan(key, p))
                }
            }
        })
        .collect()
}
