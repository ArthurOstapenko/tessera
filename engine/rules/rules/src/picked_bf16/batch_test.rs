//! Verifies row-batching and grouped MXFP8 eligibility for CUDA picked decode.

use super::grouped::{GRP_BM, grp_eligible, tile_layout};
use super::{PickKind, PickedBf16Tune, batch_rm};
use tessera_lower::Knobs;
use tessera_lower::module::Target;

#[test]
fn grouped_mx8_bounds() {
    let knobs = Knobs::default();
    let tune = PickedBf16Tune::at(
        &knobs,
        Target {
            rows: 8,
            chip: "sm_121",
        },
    );
    assert!(!grp_eligible(8, 256, &tune));
    assert!(!grp_eligible(48, 256, &tune));
    assert!(grp_eligible(64, 256, &tune));
    assert!(grp_eligible(1024, 256, &tune));
    assert!(grp_eligible(1536, 256, &tune));
    assert!(!grp_eligible(2048, 256, &tune));
    assert_eq!(tile_layout(64, 256, GRP_BM), Some((64, 1 + 3 * 64 + 64)));
    assert_eq!(
        tile_layout(512, 256, GRP_BM),
        Some((385, 1 + 3 * 385 + 512))
    );

    let at = |chip| PickedBf16Tune::at(&knobs, Target { rows: 8, chip });
    assert!(grp_eligible(64, 256, &at("sm_120")) && !grp_eligible(2048, 256, &at("sm_120")));
    assert!(!grp_eligible(64, 256, &at("sm_90")));

    let mut off = Knobs::default();
    off.parse("cuda_picked_bf16:grp_max_rpe=0").unwrap();
    let tune_off = PickedBf16Tune::at(
        &off,
        Target {
            rows: 8,
            chip: "sm_121",
        },
    );
    assert!(!grp_eligible(64, 256, &tune_off));
}

#[test]
fn batch_rm_schedule() {
    let cases = [
        (false, PickKind::Plain, 1, 2, 1024, 2),
        (false, PickKind::Plain, 1, 4, 1024, 4),
        (false, PickKind::Plain, 1, 8, 2048, 8),
        (false, PickKind::Plain, 1, 16, 1024, 8),
        (false, PickKind::Plain, 1, 8, 512, 1),
        (false, PickKind::Plain, 1, 1, 1024, 1),
        (false, PickKind::Plain, 1, 17, 1024, 1),
        (false, PickKind::Plain, 4, 8, 1024, 1),
        (true, PickKind::Plain, 1, 8, 1024, 1),
        (false, PickKind::Swiglu, 1, 8, 1024, 1),
    ];
    for (mx, kind, rep, rows, n, want) in cases {
        assert_eq!(batch_rm(mx, kind, rep, rows, n), want);
    }
}
