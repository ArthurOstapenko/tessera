//! Only the adapted projection may pack the shared input.
use tessera_cuda_head as _;
use tessera_graph::{DimName::Rows, GraphOverlay, apply_overlays};
use tessera_lower::{
    Compute, Device, Pins, Platform,
    form::{BF16_FORM, named},
    lower,
};
use tessera_rules as _;
use tessera_testkit::graphs::{Swiglu, swiglu};

#[test]
fn shared_activation_packing() {
    let op = GraphOverlay::LowRank {
        weight: 0,
        rank: 32,
        scale: 1.,
    };
    let pair = swiglu(&Swiglu {
        k: 768,
        n: 1536,
        max_rows: 512,
        flip: false,
    });
    let g = apply_overlays(&pair, &[op]).unwrap();
    let tile = named("mxfp8_tile").unwrap();
    let pins = Pins::all(BF16_FORM).pin("wg", tile).pin("wu", tile);
    let mut dev = Device::default()
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .pinned(pins)
        .with_compute(Compute::Bf16);
    let count = |d: &Device| {
        let p = lower(&g, 0, &[(Rows, 384)], d).unwrap();
        p.steps
            .iter()
            .filter(|s| s.kernel.name() == "cuda_mm_mxfp8_ws")
            .count()
    };
    assert_eq!(count(&dev), 0);
    dev.knobs.parse("cuda_lora:projection=2").unwrap();
    assert_eq!(count(&dev), 1);
    assert_eq!(count(&dev.with_compute(Compute::Exact)), 0);
}
