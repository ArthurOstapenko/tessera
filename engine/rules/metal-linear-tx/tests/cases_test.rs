//! JSON lowering cases under `tests/cases` for `tessera-metal-linear-tx`.

use tessera_kernels as _;
use tessera_metal_linear as _;
use tessera_metal_linear_tx as _;

#[test]
fn tx_cases_match() {
    let dir = tessera_rule_cases::testing::cases_dir(env!("CARGO_MANIFEST_DIR"));
    tessera_rule_cases::testing::check_dir(&dir, &["stacked_metal"]);
}
