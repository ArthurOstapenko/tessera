//! Plan tables under `tests/plans` for `tessera-cuda-rocm-attention`.

use tessera_attention as _;
use tessera_cuda_rocm_attention as _;
use tessera_kernels as _;

tessera_rule_cases::plans_test!(attention_plans_match);
