//! Integration property and adversarial tests for Track 8 moonshots.

use tessera_ling32_moonshots::split_trunk::{
    audit_split_eps, audit_split_sched, audit_split_trunk, check_malformed_state, check_zero_state,
};

#[test]
fn split_trunk_invariant() {
    // Malformed TrunkState checks return infinity without panicking.
    let (dm1, dk2, dc2, dm2) = check_malformed_state();
    assert!(dm1.is_infinite() && dk2.is_infinite() && dc2.is_infinite() && dm2.is_infinite());
    // Signed-zero difference is zero numerically but fails `to_bits()`.
    let (z_diff, z_bit_eq) = check_zero_state();
    assert_eq!(z_diff, 0.0);
    assert!(!z_bit_eq);

    // Zero-token edge case with zero flush_batch does not panic.
    let empty = audit_split_trunk(0x5eed_0500, 0, 0, true);
    assert_eq!(empty.total_tokens, 0);
    assert_eq!(empty.top_flushes, 0);

    // Single-pass M=20 oracle flush executes exactly ONE top-trunk pass.
    let oracle = audit_split_trunk(0x5eed_0505, 20, 20, true);
    assert!(oracle.schedule_matches_bailing);
    assert_eq!(oracle.top_flushes, 1);
    assert_eq!(oracle.rollbacks, 0);
    assert_eq!(oracle.token_mismatches, 0);
    assert!(oracle.max_kda_state_diff.is_finite() && oracle.max_kda_state_diff < 1e-6);
    assert!(oracle.max_conv_hist_diff.is_finite() && oracle.max_conv_hist_diff < 1e-6);
    assert!(oracle.max_mla_kv_diff.is_finite() && oracle.max_mla_kv_diff < 1e-6);
    assert!(oracle.max_logit_diff.is_finite() && oracle.max_logit_diff < 1e-6);

    let probe = audit_split_trunk(0x5eed_0506, 18, 9, false);
    assert_eq!(probe.token_mismatches, 0);
    assert!(probe.rollbacks > 0);
    assert!(probe.max_kda_state_diff.is_finite() && probe.max_kda_state_diff < 1e-6);
    assert!(probe.max_conv_hist_diff.is_finite() && probe.max_conv_hist_diff < 1e-6);
    assert!(probe.max_mla_kv_diff.is_finite() && probe.max_mla_kv_diff < 1e-6);
    assert!(probe.max_logit_diff.is_finite() && probe.max_logit_diff < 1e-6);

    // Fallback from token 0 matches baseline with `to_bits()`.
    let tie = audit_split_eps(0x5eed_0507, 12, 6, false, 10.0);
    assert!(tie.near_tie_fallbacks > 0);
    assert_eq!(tie.token_mismatches, 0);
    assert_eq!(tie.max_kda_state_diff, 0.0);
    assert_eq!(tie.max_fallback_local_diff, 0.0);
    assert!(tie.fallback_local_bit_eq);
    assert!(tie.baseline_bit_eq);

    // Mixed Chunk 1 (approximate) then Chunk 2 (sequential fallback).
    let mixed = audit_split_sched(0x7805_0005, 22, 20, true, &[1e-4, 10.0]);
    assert_eq!(mixed.top_flushes, 2);
    assert_eq!(mixed.near_tie_fallbacks, 1);
    assert_eq!(mixed.token_mismatches, 0);
    assert_eq!(mixed.max_fallback_local_diff, 0.0);
    assert!(mixed.fallback_local_bit_eq);
    assert!(!mixed.baseline_bit_eq);
    assert!(
        mixed.max_kda_state_diff > 0.0
            && mixed.max_kda_state_diff < 1e-6
            && mixed.max_logit_diff > 0.0
            && mixed.max_logit_diff < 1e-6,
        "expected nonzero bounded prior drift, got kda={} logit={}",
        mixed.max_kda_state_diff,
        mixed.max_logit_diff
    );
}
