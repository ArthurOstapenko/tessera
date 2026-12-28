//! JSON lowering cases under `tests/cases` for `tessera-metal-kernels`.

use tessera_kernels as _;
use tessera_metal_kernels as _;
use tessera_metal_mhc as _;

#[test]
fn metal_kernels_cases_match() {
    let dir = tessera_rule_cases::testing::cases_dir(env!("CARGO_MANIFEST_DIR"));
    tessera_rule_cases::testing::check_dir(&dir, &["argmax_metal", "attn_res_metal"]);
}

/// Metal wide route keeps its streaming shared-memory and trip budget.
#[test]
fn metal_route_budget() {
    use tessera_graph::DimName::Rows;
    use tessera_lower::{Device, Platform, lower};
    use tessera_testkit::graphs::{Bias, Gates, Route, route};

    let dev = Device::default().on(Platform::preset("metal", "applegpu_g15s").unwrap());
    let g = route(&Route {
        width: 896,
        top_k: 16,
        max_rows: 2048,
        bf16: false,
        bias: Bias::None,
        gates: Gates::Sum,
        scale: 1.0,
    });
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    let st = &plan.steps[0];
    assert_eq!(
        (st.rule, st.kernel.needs().group_bytes),
        ("metal_route", 2336)
    );
    assert_eq!(st.kernel.load(0).unwrap().trips, 20.0);
}
