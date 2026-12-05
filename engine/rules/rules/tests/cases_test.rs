//! The JSON lowering cases in `tests/cases`.

use tessera_rules as _;

use std::path::Path;

#[test]
fn cases_match() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/cases");
    tessera_rule_cases::testing::check_dir(
        &dir,
        &["cuda_resid_gate_norm", "cuda_resid_gate_small"],
    );
}
