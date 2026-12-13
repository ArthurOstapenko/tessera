//! Intel Xe2 `intel_mm` Split-K grids, strips and reduce tests.

use tessera_gpukit::testing;
use tessera_intel_linear::testutil as harness;

/// Low-M tiles fill the device with splits.
#[test]
fn splitk_fills_low_m() {
    // The grid check counts work groups.
    harness::splitk_fills_low_m();
}

/// Starved tiles gain Split-K groups.
#[test]
fn splitk_covers_narrow_tiles() {
    // These widths come from the c = 32 profile.
    harness::splitk_covers_narrow_tiles();
}

/// Split args cover every K strip.
#[test]
fn splitk_strips() {
    // A strip rounds up to a K block.
    harness::splitk_strips();
}

/// Split-K matches the unsplit result.
#[test]
fn splitk_hardware_parity() {
    if testing::intel_requested() {
        testing::require_gpu();
        harness::splitk_hardware_parity();
    }
}

/// Prefill grids keep one group per tile.
#[test]
fn splitk_leaves_prefill_alone() {
    // Rows past the cap stay one-pass.
    harness::splitk_leaves_prefill_alone();
}

/// The reduce sums partials like f64.
#[test]
fn reduce_matches_cpu() {
    // pthreads stand in for the OpenCL runtime.
    harness::reduce_matches_cpu();
}

/// Split kernels fit the B70 budgets.
#[test]
fn splitk_compile_gate() {
    // ocloc reads GRF, SLM and spills.
    harness::splitk_compile_gate();
}
