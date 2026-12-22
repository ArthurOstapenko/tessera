//! Helpers the kernel tests share.
#![allow(dead_code)]

use tessera_graph::{Dim, DimName, Graph};
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, Plan, Settings, lower};
use tessera_rule_cases::testing::gap;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::floats;
use tessera_testkit::{Noise, fill};
use tessera_trace::{EntryKind, Model, Role, Tensor as Traced};

/// `f` applied to one input of `shape` over `dims`.
pub fn unary<const N: usize>(
    dims: Vec<Dim>,
    shape: [DimName; N],
    f: impl FnOnce(&Traced) -> Traced,
) -> Graph {
    let m = Model::new(dims);
    let [x] = m.entry(EntryKind::Forward, [floats(shape)]);
    m.finish([(Role::Logits, &f(&x))])
}

/// Noise for each input of the first entry of `g`.
pub fn inputs(g: &Graph, sizes: &[(DimName, u64)], noise: &mut Noise) -> Vec<Tensor> {
    let ports = &g.entries[0].inputs;
    ports
        .iter()
        .map(|p| fill(g, &p.ty, sizes, noise).unwrap())
        .collect()
}

/// `g` at `sizes` on the guessed device of `settings`.
pub fn guessed(g: &Graph, sizes: &[(DimName, u64)], settings: &Settings) -> Plan {
    lower(g, 0, sizes, &Device::guess(settings)).unwrap()
}

/// The plan of each run matches the interpreter within `tol`.
pub fn parity(
    g: &Graph,
    ws: &[Tensor],
    ins: &[Tensor],
    tol: f32,
    label: &str,
    plan: impl Fn(&Settings) -> Plan,
) {
    let want = run(g, ws, 0, ins).unwrap();
    for settings in runs() {
        let diff = gap(plan(&settings), &settings, ws, ins, &want);
        assert!(
            diff <= tol,
            "{label} {:?}: off by {diff:e}",
            settings.backend
        );
    }
}
