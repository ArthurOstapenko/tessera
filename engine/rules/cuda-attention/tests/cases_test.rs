//! The JSON lowering cases in `tests/cases`.

use tessera_attention as _;
use tessera_cuda_attention as _;

#[test]
fn cases_match() {
    let dir = tessera_rule_cases::testing::cases_dir(env!("CARGO_MANIFEST_DIR"));
    tessera_rule_cases::testing::check_dir(
        &dir,
        &[
            "fast_gqa256_attend",
            "fast_gqa256_f32_attend",
            "fast_mla_attend",
            "fast_qsa",
        ],
    );
}
