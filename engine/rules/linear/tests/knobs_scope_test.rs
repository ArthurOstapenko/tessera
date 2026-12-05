//! Scoped knob resolution tests across generated linear rules.

use tessera_kernels as _;
use tessera_linear as _;

use tessera_graph::DimName::{self, Rows, Seqs};
use tessera_graph::{Dim, Graph};
use tessera_lower::{Device, Shape, lower};
use tessera_run_device::testing::host;
use tessera_testkit::graphs;

fn dev(arch: &str, rule: &str, spec: &str) -> Device {
    let mut d = Device::guess(&host()).favoring(rule);
    d.platform.arch = arch.into();
    if !spec.is_empty() {
        d.knobs.parse(spec).unwrap();
    }
    d
}

fn step_sig(
    g: &Graph,
    sz: &[(DimName, u64)],
    arch: &str,
    rule: &str,
    prefix: &str,
    spec: &str,
) -> Option<(u64, Shape)> {
    let p = lower(g, 0, sz, &dev(arch, rule, spec)).unwrap();
    p.steps
        .iter()
        .find(|s| s.kernel.name().starts_with(prefix))
        .map(|s| (s.kernel.identity().1, s.launches()[0].shape))
}

#[test]
fn linear_rows_scope() {
    // Same m with distinct plan Rows.
    let g = graphs::linear(&[Dim::bounded(Seqs, 4), Dim::bounded(Rows, 64)], 64, 64);
    let hit = [(Seqs, 2), (Rows, 4)];
    let miss = [(Seqs, 1), (Rows, 8)];

    let la = "lanes:ahead=2,rows=4..4,chip=sm_120";
    assert_ne!(
        step_sig(&g, &hit, "sm_120", "lanes", "lanes", "").unwrap(),
        step_sig(&g, &hit, "sm_120", "lanes", "lanes", la).unwrap()
    );
    assert_eq!(
        step_sig(&g, &hit, "sm_121", "lanes", "lanes", "").unwrap(),
        step_sig(&g, &hit, "sm_121", "lanes", "lanes", la).unwrap()
    );
    assert_eq!(
        step_sig(&g, &miss, "sm_120", "lanes", "lanes", "").unwrap(),
        step_sig(&g, &miss, "sm_120", "lanes", "lanes", la).unwrap()
    );

    let lg = "lanes:max_rows=4,rows=4..4,chip=sm_120";
    assert!(step_sig(&g, &hit, "sm_120", "lanes", "lanes", lg).is_none());
    assert!(step_sig(&g, &hit, "sm_121", "lanes", "lanes", lg).is_some());
    assert!(step_sig(&g, &miss, "sm_120", "lanes", "lanes", lg).is_some());

    let tg = "thin:max_rows=4,rows=4..4,chip=sm_120";
    assert!(step_sig(&g, &hit, "sm_120", "thin", "thin", tg).is_none());
    assert!(step_sig(&g, &hit, "sm_121", "thin", "thin", tg).is_some());
    assert!(step_sig(&g, &miss, "sm_120", "thin", "thin", tg).is_some());

    let tb = "tiled:band=4,rows=4..4,chip=sm_120";
    assert_ne!(
        step_sig(&g, &hit, "sm_120", "tiled", "tiled", "").unwrap(),
        step_sig(&g, &hit, "sm_120", "tiled", "tiled", tb).unwrap()
    );
    assert_eq!(
        step_sig(&g, &hit, "sm_121", "tiled", "tiled", "").unwrap(),
        step_sig(&g, &hit, "sm_121", "tiled", "tiled", tb).unwrap()
    );
    assert_eq!(
        step_sig(&g, &miss, "sm_120", "tiled", "tiled", "").unwrap(),
        step_sig(&g, &miss, "sm_120", "tiled", "tiled", tb).unwrap()
    );
}

#[test]
fn stacked_and_turned_scope() {
    let sb = graphs::blocks(&[Dim::bounded(Rows, 32)], [4, 32, 64]);
    let sp = "stacked:ahead=2,rows=4..4,chip=sm_120";
    assert_ne!(
        step_sig(&sb, &[(Rows, 4)], "sm_120", "stacked", "stacked", "").unwrap(),
        step_sig(&sb, &[(Rows, 4)], "sm_120", "stacked", "stacked", sp).unwrap()
    );
    assert_eq!(
        step_sig(&sb, &[(Rows, 4)], "sm_121", "stacked", "stacked", "").unwrap(),
        step_sig(&sb, &[(Rows, 4)], "sm_121", "stacked", "stacked", sp).unwrap()
    );
    assert_eq!(
        step_sig(&sb, &[(Rows, 8)], "sm_120", "stacked", "stacked", "").unwrap(),
        step_sig(&sb, &[(Rows, 8)], "sm_120", "stacked", "stacked", sp).unwrap()
    );

    let tg = graphs::turned(&[Dim::bounded(Rows, 32)]);
    let tp = "turned:max_rows=2,rows=4..4,chip=sm_120";
    assert!(step_sig(&tg, &[(Rows, 4)], "sm_120", "turned", "turned", tp).is_none());
    assert!(step_sig(&tg, &[(Rows, 4)], "sm_121", "turned", "turned", tp).is_some());
    assert!(step_sig(&tg, &[(Rows, 3)], "sm_120", "turned", "turned", tp).is_some());
}
