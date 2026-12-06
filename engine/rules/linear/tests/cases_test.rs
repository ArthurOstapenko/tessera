//! The JSON lowering cases in `tests/cases`.

use tessera_kernels as _;
use tessera_linear as _;

#[test]
fn cases_match() {
    let dir = tessera_rule_cases::testing::cases_dir(env!("CARGO_MANIFEST_DIR"));
    tessera_rule_cases::testing::check_dir(&dir, &["lanes", "picked", "thin", "tiled"]);
}
