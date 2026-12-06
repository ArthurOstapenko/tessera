//! A mixed-width expert set loads into a widened slot.

use tessera_graph::DimName::Rows;
use tessera_graph::PathSeg;
use tessera_linear as _;
use tessera_lower::form::{F32_FORM, named};
use tessera_lower::{Device, Pins, Weight, lower};
use tessera_mem::trellis::alloc_mixed;
use tessera_run::open;
use tessera_run::testing::host;
use tessera_testkit::graphs::picked_trellis;

#[test]
fn widened_mixed_loads() {
    let [experts, top_k, inp, out] = [4, 2, 256, 128];
    let g = picked_trellis([experts, top_k, inp, out], false, false, 0);
    let mix = named("trellis_mix").unwrap();
    let widths = vec![2, 3, 2, 4];
    let mut pins = Pins::all(F32_FORM).pin("w", mix);
    pins.mixed.insert("w".into(), widths.clone());
    let plan = lower(&g, 0, &[(Rows, 1)], &Device::guess(&host()).pinned(pins)).unwrap();
    let w = (g.weights.iter())
        .position(|w| PathSeg::dotted(&w.path) == "w")
        .unwrap() as u32;
    let slot = plan.weights.iter().find(|l| l.weight == w).unwrap().slot;
    assert_ne!(slot.form.name(), mix.name(), "the host widens the set");
    let (bytes, _) = alloc_mixed(inp as usize, out as usize, 1, &widths);
    let mut runner = open(plan, &host()).unwrap();
    runner.load_weight(w, &Weight::Packed(mix, bytes)).unwrap();
}
