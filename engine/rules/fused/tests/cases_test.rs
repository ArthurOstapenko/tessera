//! JSON lowering cases under `tests/cases` for `tessera-fused`.

use tessera_fused as _;
use tessera_rules as _;

tessera_rule_cases::cases_test!(
    fused_cases_match,
    ["hc_mix", "hc_post", "resid_gate", "rms_gather_mix"]
);
