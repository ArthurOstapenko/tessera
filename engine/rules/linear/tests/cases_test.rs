//! The JSON lowering cases in `tests/cases`.

use tessera_kernels as _;
use tessera_linear as _;

tessera_rule_cases::cases_test!(cases_match, ["lanes", "picked", "thin", "tiled"]);
