use super::plan::*;

#[test]
fn loop_projection() {
    let passes = effective_passes(24, 6, 18, 3);
    assert_eq!(passes, 48);
    let (ms, tok_s) = project_token_rate(216.83, passes);
    assert!((ms - 10.40784).abs() < 1e-3);
    assert!(tok_s > 96.0 && tok_s < 96.2);
}
