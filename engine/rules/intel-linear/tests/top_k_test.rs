//! The SIMD32 top-k on `0xe223`.

use tessera_gpukit::testing;
use tessera_intel_linear::testutil::top_k::{compile_gate, device_parity, host_parity, plan_gate};
use tessera_kernels as _;

#[test]
fn top_k_plan() {
    plan_gate();
}

#[test]
fn top_k_host() {
    host_parity();
}

#[test]
fn top_k_compile() {
    compile_gate();
}

#[test]
fn top_k_hardware() {
    if testing::intel_requested() {
        testing::require_gpu();
        device_parity();
    }
}
