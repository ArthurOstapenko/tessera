//! Launch masks on entries past 32 outputs.

use tessera_rules as _;

use tessera_graph::DimName::{Context, Rows};
use tessera_graph::{Dim, Graph};
use tessera_lower::{Cache, Device, Error, Unsupported, Wants};
use tessera_run_device::testing::host;
use tessera_testkit::graphs::floats;
use tessera_trace::{EntryKind, Model, Role};

/// 32 token outputs, then one with role `last`.
fn wide(last: Role) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 4), Dim::bounded(Context, 8)]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Context])]);
    let outs: Vec<_> = (0..33).map(|k| x.scale(k as f32 + 1.0)).collect();
    let role = |i| if i < 32 { Role::Tokens } else { last };
    let roles: Vec<_> = outs.iter().enumerate().map(|(i, t)| (role(i), t)).collect();
    m.finish_many(&roles)
}

#[test]
fn wide_entry_wants() {
    let (dev, sizes) = (Device::guess(&host()), [(Rows, 4), (Context, 8)]);
    let lower = |g: &Graph, w| {
        Cache::default()
            .wanting(g, 0, w, &sizes, &[], &dev)
            .map(|(plan, _)| plan.outputs.len())
    };
    let g = wide(Role::Tokens);
    assert_eq!(Wants::role(&g, 0, Role::Tokens), Wants::ALL);
    assert_eq!(Wants::role(&g, 0, Role::Logits), Wants::NONE);
    assert_eq!(lower(&g, Wants::ALL).unwrap(), 33);
    assert_eq!(lower(&g, Wants::NONE).unwrap(), 0);
    // Tokens only, from an entry with one logits output.
    let g = wide(Role::Logits);
    let some = Wants::role(&g, 0, Role::Tokens);
    assert!(some != Wants::ALL && some != Wants::NONE);
    let err = lower(&g, some).unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(Unsupported::Wants(0))),
        "{err}"
    );
}
