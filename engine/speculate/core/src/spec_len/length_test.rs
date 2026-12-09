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
