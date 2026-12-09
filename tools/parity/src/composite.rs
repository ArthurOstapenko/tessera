//! Named composites of a trace, lowered with one favored rule.

use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Pins, Platform, Recipe, Settings, explain, lower};
use tessera_trace::{DimName, Graph};

/// A GB10 preset at BF16 that favors `rule`.
fn favoring(rule: &str) -> Device {
    let platform = Platform::preset("cuda", "sm_121").expect("a GB10 preset");
    let recipe = Recipe {
        pins: Pins::all(BF16_FORM),
        compute: Compute::Bf16,
        favor: Some(rule.into()),
        ..Recipe::default()
    };
    let dev = Device::guess(&Settings::default());
    dev.on(platform).with(&recipe)
}

/// Steps of `rule` in `g`'s plan, and declined bodies.
pub fn fused(g: &Graph, sizes: &[(DimName, u64)], rule: &str) -> (usize, Vec<String>) {
    let device = favoring(rule);
    let plan = lower(g, 0, sizes, &device).unwrap();
    let report = explain(g, 0, sizes, &device).unwrap();
    let printed = report.format(0);
    for line in &report.declined {
        assert!(printed.contains(line), "{printed}");
    }
    let steps = plan.steps.iter().filter(|s| s.rule == rule);
    (steps.count(), report.declined)
}

/// Counts small step graphs whose `names` regions all fuse.
pub fn steppers_fuse(names: &[&str], rule: &str, sizes: &[Vec<(DimName, u64)>]) -> usize {
    let mut models = 0;
    for spec in crate::SPECS.iter() {
        let Some(stepper) = &spec.stepper else {
            continue;
        };
        let g = (stepper.small)();
        let held = |r: &&tessera_graph::Region| {
            let named = r.named.as_ref();
            named.is_some_and(|n| names.iter().any(|name| n.name == *name))
        };
        let sites = g.regions.iter().filter(held).count();
        if sites == 0 {
            continue;
        }
        models += 1;
        for at in sizes {
            assert_eq!(fused(&g, at, rule), (sites, vec![]), "{}", spec.name);
        }
    }
    models
}

/// Swaps each `name` region's first output op. `stamp` rehashes.
pub fn swapped(
    mut g: Graph,
    name: &str,
    [from, to]: [&tessera_graph::Op; 2],
    stamp: bool,
) -> Graph {
    for i in 0..g.regions.len() {
        if g.regions[i].named.as_ref().is_none_or(|n| n.name != name) {
            continue;
        }
        let at = g.regions[i].outputs[0].0 as usize;
        assert_eq!(&g.nodes[at].op, from);
        g.nodes[at].op = to.clone();
        if stamp {
            let body = tessera_graph::body_hash(&g, &g.regions[i]);
            g.regions[i].named.as_mut().expect("a named region").body = body;
        }
    }
    g
}
