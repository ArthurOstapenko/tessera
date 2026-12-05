//! The JSON lowering cases in `tests/cases`.

use tessera_rules as _;

use std::path::Path;

#[test]
fn cases_match() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/cases");
    tessera_rule_cases::testing::check_dir(
        &dir,
        &[
            "cuda_bf16_multi",
            "cuda_gdn_ab",
            "cuda_picked_bf16",
            "fast_mm_near",
            "hc_mix",
            "hc_post",
            "cuda_resid_gate_norm",
            "cuda_resid_gate_small",
            "resid_gate",
            "rms_gather_mix",
        ],
    );
}
