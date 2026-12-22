//! Plan checks from JSON tables. Nothing runs.

use crate::testing::case::{Graph, PinSet};
use crate::testing::{fixed_src, test_platform};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::LazyLock;
use tessera_graph::DimName;
use tessera_lower::{Backend, Compute, Device, Plan, Platform, Settings, Step, kept, lower};

/// One file: graphs by name, and rows sorted by name.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Table {
    graphs: BTreeMap<String, Graph>,
    /// Knob settings that must not parse.
    #[serde(default)]
    bad_knobs: Vec<String>,
    plans: Vec<Row>,
}

/// Checks `want` on each graph, chip and size.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    name: String,
    graphs: Vec<String>,
    /// Names in `chips.json`.
    chips: Vec<String>,
    /// Dim name to one size or a list.
    sizes: BTreeMap<String, Sizes>,
    /// Null keeps the device pins.
    pins: Option<PinSet>,
    #[serde(default)]
    compute: Compute,
    #[serde(default)]
    knobs: Vec<String>,
    layout: Option<String>,
    want: Vec<Want>,
    /// The point of the row, for failure messages.
    #[serde(default)]
    note: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Sizes {
    One(u64),
    Each(Vec<u64>),
}

/// Picks a step. `*` is the backend name.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Pick {
    Rule(String),
    Kernel(String),
    Step {
        rule: String,
        kernel: String,
    },
    /// The start of a rule name or a kernel name.
    Prefix(String),
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Want {
    /// The kernel names of all steps, in order.
    Kernels(Vec<String>),
    First(Pick),
    Has(Pick),
    Lacks(Pick),
    /// The entry of the first step that `Pick` matches.
    Entry(Pick, String),
    /// Some step has this entry.
    Uses(String),
    /// A launch size of the first step that `Pick` matches.
    Size {
        of: Pick,
        at: usize,
        is: usize,
    },
    /// The backend source of the first step that `Pick` matches.
    Source {
        of: Pick,
        starts: Option<String>,
        not_starts: Option<String>,
        #[serde(default)]
        has: Vec<String>,
        #[serde(default)]
        lacks: Vec<String>,
    },
    /// Whether the cost key equals the key with knobs `against`.
    LoadKey {
        of: Pick,
        #[serde(default)]
        against: Vec<String>,
        same: bool,
    },
}

/// A test GPU. The arch sets its matrix tiles.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Chip {
    backend: String,
    arch: String,
    /// KiB of group memory.
    kib: usize,
    units: Option<usize>,
    bandwidth: Option<f64>,
    integrated: Option<bool>,
    memory_gib: Option<u64>,
}

static CHIPS: LazyLock<BTreeMap<String, Chip>> =
    LazyLock::new(|| serde_json::from_str(include_str!("chips.json")).expect("chips.json parses"));

impl Chip {
    fn backend(&self) -> Result<Backend, String> {
        Backend::named(&self.backend).ok_or_else(|| format!("no backend named {}", self.backend))
    }

    fn platform(&self) -> Result<Platform, String> {
        let mut p = test_platform(self.backend()?.name(), &self.arch, self.kib << 10);
        if let Some(units) = self.units {
            p.units = units;
        }
        if let Some(bandwidth) = self.bandwidth {
            p.bandwidth = bandwidth;
        }
        if let Some(integrated) = self.integrated {
            p.integrated = integrated;
        }
        if let Some(gib) = self.memory_gib {
            p.memory = gib << 30;
        }
        Ok(p)
    }
}

impl Pick {
    fn hits(&self, step: &Step, backend: &str) -> bool {
        let full = |name: &str| name.replace('*', backend);
        match self {
            Pick::Rule(rule) => step.rule == full(rule),
            Pick::Kernel(name) => step.kernel.name() == full(name),
            Pick::Step { rule, kernel } => {
                step.rule == full(rule) && step.kernel.name() == full(kernel)
            }
            Pick::Prefix(start) => {
                let start = full(start);
                step.rule.starts_with(&start) || step.kernel.name().starts_with(&start)
            }
        }
    }
}

impl Want {
    /// Checks `plan`. `with` lowers the same site with other knobs.
    fn holds(
        &self,
        plan: &Plan,
        backend: Backend,
        with: &dyn Fn(&[String]) -> Result<Plan, String>,
    ) -> Result<bool, String> {
        let be = backend.name();
        let find = |pick: &Pick| plan.steps.iter().find(|s| pick.hits(s, be));
        Ok(match self {
            Want::Kernels(names) => {
                let got = plan.steps.iter().map(|s| s.kernel.name().to_string());
                got.eq(names.iter().map(|n| n.replace('*', be)))
            }
            Want::First(pick) => plan.steps.first().is_some_and(|s| pick.hits(s, be)),
            Want::Has(pick) => find(pick).is_some(),
            Want::Lacks(pick) => find(pick).is_none(),
            Want::Entry(pick, entry) => find(pick).is_some_and(|s| *s.kernel.entry() == **entry),
            Want::Uses(entry) => plan.steps.iter().any(|s| *s.kernel.entry() == **entry),
            Want::Size { of, at, is } => {
                find(of).is_some_and(|s| s.kernel.sizes().get(*at) == Some(is))
            }
            Want::Source {
                of,
                starts,
                not_starts,
                has,
                lacks,
            } => {
                let step = find(of).ok_or("no such step")?;
                let text = fixed_src(step.kernel.source(), backend);
                if text.is_empty() {
                    return Err(format!("{} has no fixed source", step.kernel.name()));
                }
                starts.as_ref().is_none_or(|t| text.starts_with(t))
                    && not_starts.as_ref().is_none_or(|t| !text.starts_with(t))
                    && has.iter().all(|t| text.contains(t))
                    && !lacks.iter().any(|t| text.contains(t))
            }
            Want::LoadKey { of, against, same } => {
                let other = with(against)?;
                let there = other.steps.iter().find(|s| of.hits(s, be));
                let key = |step: Option<&Step>| {
                    let step = step.ok_or("no such step")?;
                    let key = step.kernel.load_key();
                    key.ok_or_else(|| format!("{} has no cost key", step.kernel.name()))
                };
                (key(find(of))? == key(there)?) == *same
            }
        })
    }
}

impl Row {
    /// Every combination of the listed sizes.
    fn grid(&self) -> Result<Vec<Vec<(DimName, u64)>>, String> {
        let mut grid = vec![Vec::new()];
        for (name, sizes) in &self.sizes {
            let dim = DimName::parse(name);
            if matches!(dim, DimName::Named(_)) {
                return Err(format!("no built-in dim named {name}"));
            }
            let sizes = match sizes {
                Sizes::One(size) => std::slice::from_ref(size),
                Sizes::Each(sizes) => sizes.as_slice(),
            };
            let mut next = Vec::new();
            for at in &grid {
                for &size in sizes {
                    let mut at = at.clone();
                    at.push((dim, size));
                    next.push(at);
                }
            }
            grid = next;
        }
        Ok(grid)
    }

    fn device(&self, platform: Platform, knobs: &[String]) -> Result<Device, String> {
        let base = Device::guess(&Settings::default()).on(platform);
        let mut dev = base.with_compute(self.compute);
        if let Some(pins) = &self.pins {
            dev = dev.pinned(pins.pins()?);
        }
        if let Some(layout) = &self.layout {
            dev.kept = kept::named(layout).ok_or_else(|| format!("no layout {layout}"))?;
        }
        for knob in knobs {
            dev.knobs.parse(knob)?;
        }
        Ok(dev)
    }

    /// Adds each want that does not hold to `failed`.
    fn check(&self, table: &Table, failed: &mut Vec<String>) -> Result<(), String> {
        let grid = self.grid()?;
        let empty = self.graphs.is_empty() || self.chips.is_empty() || self.want.is_empty();
        if empty || grid.is_empty() {
            return Err("graphs, chips, sizes and want must not be empty".into());
        }
        for name in &self.graphs {
            let graph = table.graphs.get(name);
            let graph = graph
                .ok_or_else(|| format!("no graph named {name}"))?
                .build();
            for chip in &self.chips {
                let mock = CHIPS.get(chip);
                let mock = mock.ok_or_else(|| format!("no chip named {chip} in chips.json"))?;
                let platform = mock.platform()?;
                let backend = mock.backend()?;
                for sizes in &grid {
                    let at = format!("{} {}: {name} on {chip} at {sizes:?}", self.name, self.note);
                    let with = |knobs: &[String]| {
                        let dev = self.device(platform.clone(), knobs)?;
                        lower(&graph, 0, sizes, &dev).map_err(|e| format!("{at}: {e}"))
                    };
                    let plan = with(&self.knobs)?;
                    let mut got = Vec::new();
                    for s in &plan.steps {
                        got.push(format!("{}:{}", s.kernel.name(), s.kernel.entry()));
                    }
                    for want in &self.want {
                        match want.holds(&plan, backend, &with) {
                            Ok(true) => {}
                            Ok(false) => {
                                failed.push(format!("{at}: wants {want:?}, got {got:?}"));
                            }
                            Err(e) => failed.push(format!("{at}: {want:?}: {e}, got {got:?}")),
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Checks each JSON table in `dir`.
pub fn check(dir: &Path) {
    let mut failed: Vec<String> = tessera_lower::knob_faults();
    let listing = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let mut files = 0;
    for item in listing {
        let path = item.expect("a directory entry").path();
        if path.extension().is_none_or(|x| x != "json") {
            continue;
        }
        files += 1;
        let file = path.display();
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{file}: {e}"));
        let table: Table = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
        for pair in table.plans.windows(2) {
            let (a, b) = (&pair[0].name, &pair[1].name);
            assert!(a < b, "{file}: plan {b} must sort after {a}");
        }
        for name in table.graphs.keys() {
            let used = table.plans.iter().any(|row| row.graphs.contains(name));
            assert!(used, "{file}: graph {name} is not used");
        }
        for knob in &table.bad_knobs {
            if Device::default().knobs.parse(knob).is_ok() {
                failed.push(format!("{file}: {knob} must not parse"));
            }
        }
        for row in &table.plans {
            if let Err(e) = row.check(&table, &mut failed) {
                failed.push(format!("{}: {e}", row.name));
            }
        }
    }
    assert!(files > 0, "{} has no JSON tables", dir.display());
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
