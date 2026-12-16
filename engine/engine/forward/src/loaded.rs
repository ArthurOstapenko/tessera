//! Weight places a runner holds since its first plan.

use std::collections::HashMap;
use tessera_lower::{Plan, Share};

#[derive(Clone, Debug, PartialEq, Eq)]
struct WeightSpec {
    arena: u32,
    start: usize,
    form: &'static str,
    len: usize,
    bytes: usize,
    share: Option<Share>,
    zone: u32,
}

/// Weight layouts held by the runner since initial open.
#[derive(Clone, Debug, Default)]
pub struct Loaded {
    arenas: HashMap<u32, usize>,
    weights: HashMap<(u32, Option<u8>), Vec<WeightSpec>>,
}

impl Loaded {
    /// Records every weight slot of `plan`.
    pub fn from_plan(plan: &Plan) -> Self {
        let mut arenas = HashMap::new();
        let mut weights: HashMap<(u32, Option<u8>), Vec<WeightSpec>> = HashMap::new();
        for l in &plan.weights {
            let arena = l.slot.buffer;
            arenas
                .entry(arena)
                .or_insert_with(|| plan.buffers[arena as usize]);
            let spec = WeightSpec {
                arena,
                start: l.slot.start(),
                form: l.slot.form.name(),
                len: l.slot.len,
                bytes: l.bytes(),
                share: l.share,
                zone: plan.zone(arena),
            };
            let list = weights.entry((l.weight, l.part)).or_default();
            if !list.contains(&spec) {
                list.push(spec);
            }
        }
        Self { arenas, weights }
    }

    /// Whether every weight arena of `plan` fits a loaded arena.
    pub fn covers(&self, plan: &Plan) -> bool {
        let mut by_buf: HashMap<u32, Vec<&tessera_lower::Loaded>> = HashMap::new();
        for l in &plan.weights {
            by_buf.entry(l.slot.buffer).or_default().push(l);
        }
        by_buf.into_iter().all(|(buf, entries)| {
            let zone = plan.zone(buf);
            let need = plan.buffers[buf as usize];
            let first = entries[0];
            let Some(places) = self.weights.get(&(first.weight, first.part)) else {
                return false;
            };
            places.iter().any(|p| {
                self.arenas.get(&p.arena).is_some_and(|&held| need <= held)
                    && entries.iter().all(|l| {
                        let want = WeightSpec {
                            arena: p.arena,
                            start: l.slot.start(),
                            form: l.slot.form.name(),
                            len: l.slot.len,
                            bytes: l.bytes(),
                            share: l.share,
                            zone,
                        };
                        self.weights
                            .get(&(l.weight, l.part))
                            .is_some_and(|list| list.contains(&want))
                    })
            })
        })
    }
}
