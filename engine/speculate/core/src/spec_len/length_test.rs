use super::{CostModel, DraftAction, SkipEvent, SkipState, SpecLen};

#[test]
fn skip_state_steps() {
    let spec = SpecLen::adaptive(4, CostModel::mtp_metal()).with_allow_zero();
    let (z, r) = (
        SkipEvent::Verified(&spec, 4, 0, 0),
        SkipEvent::Ready(&spec, 4),
    );
    let (h, t) = (SkipEvent::Hold, SkipEvent::Throttle(true));
    let rows: [(&[SkipEvent], DraftAction); 5] = [
        (&[], DraftAction::Run),
        (&[h], DraftAction::Skip),
        (&[z, z, z, z, z, r], DraftAction::Skip),
        (&[t, z, z, z, z, z, r], DraftAction::Run),
        (&[h, z, z, z, z, z, r], DraftAction::Run),
    ];
    for (i, (events, want)) in rows.into_iter().enumerate() {
        let mut state = SkipState::default();
        let got = events.iter().fold(DraftAction::Run, |_, &e| state.step(e));
        assert_eq!(got, want, "row {i}");
    }
}

#[test]
fn stale_regime() {
    let mut spec = SpecLen::adaptive(7, CostModel::dflash());
    for _ in 0..4 {
        for r in 1..=8 {
            spec.observe_verify(r, 2.0 * (90.0 + 10.0 * r as f64));
        }
    }
    for _ in 0..60 {
        spec.observe_verify(8, 170.0);
    }
    let (v4, v8) = (spec.verify_ms(4), spec.verify_ms(8));
    assert!(v4 < v8, "v4={v4} v8={v8}");
}
