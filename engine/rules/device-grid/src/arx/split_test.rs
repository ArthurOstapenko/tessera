use super::split::can_split_sum;
use crate::arx::{TWO_SHOT_BYTES, default_two_shot, resolve_knobs};
use tessera_lower::Knobs;
use tessera_mem::DType;

#[test]
fn split_phase_eligibility() {
    let mut off = Knobs::default();
    off.parse("arx_sum:split_phase=0").unwrap();
    let mut chip_off = Knobs::default();
    chip_off.parse("arx_sum:split_phase=0,chip=sm_121").unwrap();
    assert!(resolve_knobs(&Knobs::default(), "sm_121a", 48, 6, 2).split_phase);
    assert!(!resolve_knobs(&off, "sm_121a", 48, 6, 2).split_phase);
    assert!(resolve_knobs(&chip_off, "sm_121a", 48, 6, 2).split_phase);
    let ok = |sp, br, m, nr, ts, n| can_split_sum(sp, br, m, nr, ts, n, DType::Bf16);
    let ts6 = default_two_shot(6);
    assert!(ok(true, false, true, 6, ts6, 4 * 3584));
    assert!(!ok(true, false, true, 6, ts6, 1024 * 3584));
    assert!(!ok(false, false, true, 6, ts6, 4 * 3584));
    assert!(!ok(true, true, true, 6, ts6, 4 * 3584));
    assert!(ok(true, false, false, 4, TWO_SHOT_BYTES, 4 * 3584));
    assert!(!ok(true, false, false, 4, TWO_SHOT_BYTES, 1024 * 3584));
}
