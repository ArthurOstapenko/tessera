//! JSON lowering cases under `tests/cases` for `tessera-metal-attention`.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;

#[test]
fn metal_attention_cases_match() {
    let dir = tessera_rule_cases::testing::cases_dir(env!("CARGO_MANIFEST_DIR"));
    tessera_rule_cases::testing::check_dir(
        &dir,
        &["attn_metal", "flash_sunk_metal", "mla_metal", "qsa_metal"],
    );
}
