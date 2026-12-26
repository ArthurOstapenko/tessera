//! JSON lowering cases under `tests/cases` for `tessera-metal-attention`.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;

tessera_rule_cases::cases_test!(
    metal_attention_cases_match,
    ["attn_metal", "flash_sunk_metal", "mla_metal", "qsa_metal"]
);
