//! The JSON lowering cases in `tests/cases`.

use tessera_kernels as _;
use tessera_linear as _;

use std::path::Path;

#[test]
fn cases_match() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/cases");
    tessera_rule_cases::testing::check_dir(&dir, &["lanes", "picked", "thin", "tiled"]);
}
