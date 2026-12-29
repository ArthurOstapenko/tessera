use super::{check_csa, check_tp4_split};
use tessera_rules as _;

#[test]
fn csa_reference_lengths() {
    for n in [16, 2055, 2056, 4096] {
        check_csa(n);
    }
}

#[test]
fn ling33_tp4_split_weights() {
    check_tp4_split();
}
