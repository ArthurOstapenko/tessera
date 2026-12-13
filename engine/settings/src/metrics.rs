//! Counters and gauges, declared at their call sites, gathered here.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub use scattered_collect::declarative::{gather, scatter};
pub use scattered_collect::{ScatteredSortedReferencedSlice, ScatteredSortedSlice};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Counter,
    Gauge,
}

/// One value, read without a lock. Metrics may tear.
pub struct Metric {
    pub name: &'static str,
    pub help: &'static str,
    pub kind: Kind,
    value: AtomicU64,
}

impl Metric {
    pub const fn new(kind: Kind, name: &'static str, help: &'static str) -> Self {
        let value = AtomicU64::new(0);
        Self {
            name,
            help,
            kind,
            value,
        }
    }

    pub fn add(&self, n: u64) {
        self.value.fetch_add(n, Relaxed);
    }

    pub fn sub(&self, n: u64) {
        self.value.fetch_sub(n, Relaxed);
    }

    pub fn set(&self, n: u64) {
        self.value.store(n, Relaxed);
    }

    pub fn get(&self) -> u64 {
        self.value.load(Relaxed)
    }
}

/// A group of metrics. `text` prints every group.
pub struct Registry {
    pub name: &'static str,
    pub metrics: &'static ScatteredSortedReferencedSlice<Metric>,
}

macro_rules! by_name {
    ($($ty:ty),*) => {$(
        impl PartialEq for $ty {
            fn eq(&self, other: &Self) -> bool {
                self.name == other.name
            }
        }

        impl Eq for $ty {}

        impl PartialOrd for $ty {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }

        impl Ord for $ty {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.name.cmp(other.name)
            }
        }
    )*};
}

by_name!(Metric, Registry);

gather! {
    #[gather]
    pub static REGISTRIES: ScatteredSortedSlice<Registry>;
}

/// Every registry's metrics as Prometheus text.
pub fn text() -> String {
    let mut out = String::new();
    for registry in REGISTRIES.iter() {
        for m in registry.metrics.iter() {
            let kind = match m.kind {
                Kind::Counter => "counter",
                Kind::Gauge => "gauge",
            };
            let (name, help, value) = (m.name, m.help, m.get());
            let _ = writeln!(
                out,
                "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}"
            );
        }
    }
    out
}

/// Process-global snapshot of one registry's counters for delta reporting.
pub struct CounterWindow {
    metrics: &'static ScatteredSortedReferencedSlice<Metric>,
    start: Vec<(&'static str, u64)>,
}

impl CounterWindow {
    /// Captures every `Kind::Counter` registered in `metrics`.
    pub fn start(metrics: &'static ScatteredSortedReferencedSlice<Metric>) -> Self {
        Self {
            metrics,
            start: Self::read(metrics),
        }
    }

    /// Per-counter deltas since `start`, keyed by metric name.
    pub fn finish(self) -> BTreeMap<&'static str, u64> {
        Self::read(self.metrics)
            .into_iter()
            .zip(self.start)
            .map(|((name, end), (_, begin))| (name, end.saturating_sub(begin)))
            .collect()
    }

    fn read(metrics: &'static ScatteredSortedReferencedSlice<Metric>) -> Vec<(&'static str, u64)> {
        metrics
            .iter()
            .filter(|m| m.kind == Kind::Counter)
            .map(|m| (m.name, m.get()))
            .collect()
    }
}

/// Declares a registry: `declare_registry!(NAME = "name")`.
#[macro_export]
macro_rules! declare_registry {
    ($(#[$doc:meta])* $vis:vis $name:ident = $label:literal) => {
        $crate::metrics::gather! {
            #[gather]
            $(#[$doc])*
            $vis static $name:
                $crate::metrics::ScatteredSortedReferencedSlice<$crate::metrics::Metric>;
        }

        const _: () = {
            $crate::metrics::scatter! {
                #[scatter($crate::metrics::REGISTRIES)]
                const REGISTRY: $crate::metrics::Registry = $crate::metrics::Registry {
                    name: $label,
                    metrics: &$name,
                };
            }
        };
    };
}

/// Adds a metric: `declare_metric!(NAME in REGISTRY = Gauge "name", "Help.")`.
#[macro_export]
macro_rules! declare_metric {
    ($(#[$doc:meta])* $vis:vis $name:ident in $registry:ident = $kind:ident $metric:literal, $help:literal) => {
        $crate::metrics::scatter! {
            #[scatter($registry)]
            $(#[$doc])*
            $vis static $name: $crate::metrics::Metric =
                $crate::metrics::Metric::new($crate::metrics::Kind::$kind, $metric, $help);
        }
    };
}

crate::declare_registry!(pub REQUESTS = "requests");
crate::declare_metric!(
    pub WAITING in REQUESTS = Gauge "tessera:requests_waiting",
    "Answers waiting for a slot."
);
crate::declare_metric!(
    pub RUNNING in REQUESTS = Gauge "tessera:requests_running",
    "Answers that hold a slot."
);
crate::declare_metric!(
    pub PROMPT in REQUESTS = Counter "tessera:prompt_tokens_total",
    "Prompt tokens of admitted answers."
);
crate::declare_metric!(
    pub MADE in REQUESTS = Counter "tessera:generation_tokens_total",
    "Tokens the answers made."
);

/// Applies an atomic delta from `prev` to `next`.
fn delta(metric: &Metric, prev: &mut usize, next: usize) {
    if next > *prev {
        metric.add((next - *prev) as u64);
    } else if *prev > next {
        metric.sub((*prev - next) as u64);
    }
    *prev = next;
}

/// Per-scheduler contribution to `RUNNING` and `WAITING`.
#[derive(Default)]
pub struct LoadGauge {
    running: usize,
    waiting: usize,
}

impl LoadGauge {
    /// Updates this scheduler's `RUNNING` and `WAITING` contributions.
    pub fn set(&mut self, (running, waiting): (usize, usize), admitted: usize) {
        delta(&RUNNING, &mut self.running, running + admitted);
        delta(&WAITING, &mut self.waiting, waiting);
    }
}

impl Drop for LoadGauge {
    fn drop(&mut self) {
        self.set((0, 0), 0);
    }
}

/// Decrements `RUNNING` when a single-slot request finishes.
pub struct RunningGuard(bool);

/// Counts an accepted prompt and marks one request running.
pub fn enter_request(prompt_tokens: usize, active: bool) -> RunningGuard {
    if active {
        PROMPT.add(prompt_tokens as u64);
        RUNNING.add(1);
    }
    RunningGuard(active)
}

impl Drop for RunningGuard {
    fn drop(&mut self) {
        if self.0 {
            RUNNING.sub(1);
        }
    }
}

/// Keeps one queued job counted in `WAITING` until dropped.
pub struct QueuedGuard(());

impl QueuedGuard {
    /// Marks one job waiting in a queue.
    pub fn enter() -> Self {
        WAITING.add(1);
        Self(())
    }
}

impl Drop for QueuedGuard {
    fn drop(&mut self) {
        WAITING.sub(1);
    }
}
