//! CUDA parity and prefill fallback tests for `clamp_join` (`post == 9`).

use tessera_cuda_rocm_trellis as _;
use tessera_cuda_trellis_moe as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_rule_cases::testing::trellis_graphs::check_clamp_post9;

#[test]
fn clamp_post9() {
    check_clamp_post9();
}
