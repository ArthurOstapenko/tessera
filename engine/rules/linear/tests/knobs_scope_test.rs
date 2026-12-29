//! Scoped knob resolution tests across generated linear rules.

use tessera_kernels as _;
use tessera_linear as _;

use tessera_graph::DimName::{self, Rows, Seqs};
use tessera_graph::{Dim, Graph};
use tessera_lower::{Device, Shape, lower};
use tessera_run_device::testing::host;
use tessera_testkit::graphs;

type Sizes = [(DimName, u64)];

fn dev(arch: &str, rule: &str, spec: &str) -> Device {
    let mut d = Device::guess(&host()).favoring(rule);
    d.platform.arch = arch.into();
    if !spec.is_empty() {
        d.knobs.parse(spec).unwrap();
    }
    d
}

fn step_sig(g: &Graph, sz: &Sizes, arch: &str, rule: &str, spec: &str) -> Option<(u64, Shape)> {
    let p = lower(g, 0, sz, &dev(arch, rule, spec)).unwrap();
    p.steps
        .iter()
        .find(|s| s.kernel.name().starts_with(rule))
        .map(|s| (s.kernel.identity().1, s.launches()[0].shape))
}

/// `knob`, scoped to `hit` on sm_120, acts there only.
fn scoped(g: &Graph, hit: &Sizes, miss: &Sizes, knob: &str, drops: bool) {
    let rule = knob.split(':').next().unwrap();
    let spec = &format!("{knob},rows=4..4,chip=sm_120");
    let acts = |sz: &Sizes, arch: &str| {
        let tuned = step_sig(g, sz, arch, rule, spec);
        // A row cap drops the step.
        if drops {
            return tuned.is_none();
        }
        step_sig(g, sz, arch, rule, "").unwrap() != tuned.unwrap()
    };
    assert!(acts(hit, "sm_120"), "{spec}: in scope");
    assert!(!acts(hit, "sm_121"), "{spec}: other chip");
    assert!(!acts(miss, "sm_120"), "{spec}: other rows");
}

#[test]
fn linear_rows_scope() {
    // Same m with distinct plan Rows.
    let g = graphs::linear(&[Dim::bounded(Seqs, 4), Dim::bounded(Rows, 64)], 64, 64);
    let (hit, miss) = ([(Seqs, 2), (Rows, 4)], [(Seqs, 1), (Rows, 8)]);
    scoped(&g, &hit, &miss, "lanes:ahead=2", false);
    scoped(&g, &hit, &miss, "thin:max_rows=4", true);
    scoped(&g, &hit, &miss, "tiled:band=4", false);
}

#[test]
fn stacked_and_turned_scope() {
    let sb = graphs::blocks(&[Dim::bounded(Rows, 32)], [4, 32, 64]);
    scoped(&sb, &[(Rows, 4)], &[(Rows, 8)], "stacked:ahead=2", false);
    let tg = graphs::turned(&[Dim::bounded(Rows, 32)]);
    scoped(&tg, &[(Rows, 4)], &[(Rows, 3)], "turned:max_rows=2", true);
}
