//! Offline lowering and live parity for `PreRotated` trellis.

use tessera_cpu as _;
use tessera_cuda_gqa256 as _;
use tessera_cuda_head as _;
use tessera_cuda_matmul as _;
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_rule_cases::testing::prerotated::{
    check_pr_a8, check_pr_gpu, check_pr_guards, check_pr_lowering, check_pr_turned,
};

#[test]
fn prerotated_gpu_lowering() {
    check_pr_lowering();
}

#[test]
fn prerotated_negative_guards() {
    check_pr_guards();
}

#[test]
fn prerotated_a8_parity() {
    check_pr_a8();
}

#[test]
fn prerotated_turned_parity() {
    check_pr_turned();
}

#[test]
fn prerotated_gpu_parity() {
    check_pr_gpu();
}
