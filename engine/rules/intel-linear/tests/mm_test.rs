//! Intel Xe2 DPAS matmul lowering and parity tests.

use tessera_gpukit::testing;
use tessera_intel_linear::testutil as harness;

/// Every form reaches the XMX tile above its floor.
#[test]
fn xe2_selection() {
    harness::xe2_selection();
}

/// Knob scopes bind to their own rows.
#[test]
fn xe2_plan_rows_scope() {
    harness::xe2_plan_rows_scope();
}

/// DPAS tiles match the CPU reference.
#[test]
fn dpas_hardware_parity() {
    if testing::intel_requested() {
        testing::require_gpu();
        harness::dpas_hardware_parity();
    }
}

/// GEMV tiles match the CPU reference.
#[test]
fn gemv_hardware_parity() {
    if testing::intel_requested() {
        testing::require_gpu();
        harness::gemv_hardware_parity();
    }
}

/// n=24 prefill picks the narrow XMX tiles.
#[test]
fn n24_picks_narrow_tiles() {
    harness::n24_picks_narrow_tiles();
}

/// Narrow tiles match the CPU reference.
#[test]
fn n24_tile_parity() {
    if testing::intel_requested() {
        testing::require_gpu();
        harness::n24_tile_parity();
    }
}

/// Static sb bounds hold for each tile.
#[test]
fn mm_smem_bounds_hold() {
    harness::mm_smem_bounds_hold();
}

/// The E8M0 fold keeps every staged bit.
#[test]
fn mxfp8_scale_fold_exact() {
    harness::mxfp8_scale_fold_exact();
}

/// Large-M MXFP8 rides the dense tile.
#[test]
fn mxfp8_prefill_dense_tile() {
    harness::mxfp8_prefill_dense_tile();
}

/// Each tile fits the 0xe223 budgets.
#[test]
fn narrow_tiles_compile_gate() {
    harness::narrow_tiles_compile_gate();
}

/// The bf16 floor closes the gap between rules.
#[test]
fn bf16_floor_gap() {
    harness::bf16_floor_gap();
}
