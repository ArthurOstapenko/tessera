//! Tests lowered IR plan retention caps under unified-memory pressure.

use tessera_run::{
    PRESSURE_FULL_LOWERED_PLANS, PRESSURE_FULL_LOWERED_STEPS, PRESSURE_KEEP_LOWERED_PLANS,
    PRESSURE_KEEP_LOWERED_STEPS, PRESSURE_KEEP_PLANS, PRESSURE_KEEP_STEPS, PRESSURE_WIPE_FLOOR,
    lowered_trim_caps_for,
};

#[test]
fn lowered_caps_scale() {
    let small = 32u64 << 30;
    assert_eq!(
        lowered_trim_caps_for(small, Some(512 << 20), false),
        (PRESSURE_KEEP_PLANS, PRESSURE_KEEP_STEPS)
    );
    assert_eq!(lowered_trim_caps_for(small, Some(512 << 20), true), (0, 0));

    let spark = 128u64 << 30;
    assert_eq!(
        lowered_trim_caps_for(spark, Some(1500 << 20), false),
        (PRESSURE_KEEP_LOWERED_PLANS, PRESSURE_KEEP_LOWERED_STEPS)
    );
    assert_eq!(
        lowered_trim_caps_for(spark, Some(874 << 20), true),
        (PRESSURE_FULL_LOWERED_PLANS, PRESSURE_FULL_LOWERED_STEPS)
    );
    assert_eq!(
        lowered_trim_caps_for(spark, Some(PRESSURE_WIPE_FLOOR), true),
        (PRESSURE_FULL_LOWERED_PLANS, PRESSURE_FULL_LOWERED_STEPS)
    );
    assert_eq!(
        lowered_trim_caps_for(spark, Some(PRESSURE_WIPE_FLOOR - 1), true),
        (0, 0)
    );
}
