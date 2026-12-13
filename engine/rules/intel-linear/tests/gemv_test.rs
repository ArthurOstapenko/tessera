//! Intel Xe2 GEMV and narrow-N BF16 checks.

use tessera_gpukit::testing;
use tessera_intel_linear::testutil::{
    gemv_epi_accepts, gemv_rowchunk_gate, mxfp4_off, narrow_bf16_checks, parity, xe2_gemv_dispatch,
};

#[test]
fn intel_xe2_gemv() {
    xe2_gemv_dispatch();
    mxfp4_off();
    gemv_epi_accepts();
    if testing::intel_requested() {
        testing::require_gpu();
        parity();
    }
}

#[test]
fn gemv_rowchunk_parity() {
    gemv_rowchunk_gate();
}

#[test]
fn narrow_bf16_suite() {
    narrow_bf16_checks();
}
