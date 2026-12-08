//! Intel Xe2 GEMV checks (bodies live in `testutil`).

use tessera_gpukit::testing;
use tessera_intel_linear::testutil::{mxfp4_off, parity, xe2_gemv_dispatch};

#[test]
fn intel_xe2_gemv() {
    xe2_gemv_dispatch();
    mxfp4_off();
    if testing::intel_requested() {
        testing::require_gpu();
        parity();
    }
}
