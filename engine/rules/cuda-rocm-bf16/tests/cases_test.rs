//! The JSON lowering cases in `tests/cases`.

use tessera_cuda_rocm_bf16 as _;
use tessera_rules as _;

tessera_rule_cases::cases_shards!(
    picked_bf16_cases_match: "picked_bf16.json" => ["cuda_picked_bf16"];
);
