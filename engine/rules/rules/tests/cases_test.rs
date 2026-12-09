//! The JSON lowering cases in `tests/cases`.

use tessera_rules as _;

#[test]
fn cases_match() {
    let dir = tessera_rule_cases::testing::cases_dir(env!("CARGO_MANIFEST_DIR"));
    tessera_rule_cases::testing::check_dir(
        &dir,
        &[
            "cuda_bf16_multi",
            "cuda_fp8_g128",
            "cuda_fp8_g128_mma",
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
