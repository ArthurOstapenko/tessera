//! The JSON lowering cases in `tests/cases`.

use tessera_attention as _;
use tessera_cuda_attention as _;

tessera_rule_cases::cases_test!(cases_match, ["fast_mla_attend"]);
