//! Argmax peaks on grids near the u32 thread id limit.

use tessera_rules as _;

use tessera_graph::Dim;
use tessera_graph::DimName::{Context, Rows};
use tessera_lower::{Device, lower};
use tessera_run_device::testing::host;
use tessera_testkit::graphs::floats;
use tessera_trace::{EntryKind, Model, Role};

#[test]
fn wide_grid_peaks() {
    let width = 65_520u64;
    let m = Model::new(vec![
        Dim::bounded(Rows, 32_769),
        Dim::bounded(Context, width),
    ]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Context])]);
    let g = m.finish([(Role::Tokens, &x.top_k(1u64))]);
    let mut dev = Device::guess(&host());
    dev.knobs.parse("argmax:parts=4095").unwrap();
    // Each row takes 1024 groups of 128 threads.
    for (rows, want) in [(32_768, "peaks_chunk"), (32_769, "peaks")] {
        let plan = lower(&g, 0, &[(Rows, rows), (Context, width)], &dev).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), want, "rows={rows}");
    }
}
