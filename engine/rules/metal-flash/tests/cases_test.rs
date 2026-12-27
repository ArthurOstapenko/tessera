//! JSON lowering cases under `tests/cases` for `tessera-metal-flash`.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;
use tessera_metal_flash as _;

tessera_rule_cases::cases_test!(metal_flash_cases_match, ["attn_metal", "flash_sunk_metal"]);
