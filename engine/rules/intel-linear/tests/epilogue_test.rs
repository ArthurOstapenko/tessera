//! relu^2 semantics in the CPU reference and Intel kernels.

use tessera_intel_linear::testutil::{
    Device, Pins, b70_platform, check_relu2_cpu, check_relu2_fuses, named,
};
use tessera_lower::Compute;

#[test]
fn relu2_epilogue() {
    check_relu2_cpu();
    let dev = Device::default()
        .on(b70_platform())
        .pinned(Pins::all(named("bf16").unwrap()));
    check_relu2_fuses(&dev.clone().with_compute(Compute::Bf16), 64, "intel_mm_");
    check_relu2_fuses(&dev, 4, "intel_gemv_");
}
