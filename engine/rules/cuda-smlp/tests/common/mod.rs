//! Helpers the SharedMlp tests share.
use tessera_cuda_kernels as _;
use tessera_graph::Graph;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_rocm_kernels as _;
pub use tessera_rule_cases::testing::live::*;
pub use tessera_rule_cases::testing::*;
use tessera_testkit::graphs::{MlpPart, SharedMlp, shared_mlp};
/// A plain shared MLP `part` of 64 rows.
pub fn smlp(part: MlpPart, k: u64, n: u64, residual: bool) -> Graph {
    shared_mlp(&SharedMlp {
        part,
        k,
        n,
        swap_mul: false,
        residual,
        swap_add: false,
        expose: false,
        max_rows: 64,
    })
}
