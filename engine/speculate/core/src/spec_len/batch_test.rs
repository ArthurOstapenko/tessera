use super::{BatchSkip, CostModel, DraftAction, SkipEvent, SpecLen};
use tessera_engine_hooks::TapsBuf;
use tessera_lower::Plan;
use tessera_run::testing::{host, lockstep};

#[test]
fn unstaged_keeps_probe_cooldown() {
    let spec = SpecLen::adaptive(4, CostModel::mtp_metal()).with_allow_zero();
    let mut skip = BatchSkip::new(0, 0, 0);
    for _ in 0..5 {
        skip.state.step(SkipEvent::Verified(&spec, 4, 0, 0));
    }
    let probe = |s: &mut BatchSkip| s.state.step(SkipEvent::Ready(&spec, 4)) == DraftAction::Probe;
    assert!((0..5).any(|_| probe(&mut skip)));
    let mut stage = lockstep(Plan::default(), &host()).expect("stage");
    let target = lockstep(Plan::default(), &host()).expect("target");
    let taps = TapsBuf::Host(Vec::new());
    for (avail, fits) in [(4, false), (0, true)] {
        let staged = skip.stage_next(
            &spec,
            avail,
            (0, fits),
            &taps,
            &mut None,
            stage.as_mut(),
            target.as_ref(),
            (0, 0, 0),
        );
        assert_eq!(staged.expect("stage_next"), None);
        skip.state.step(SkipEvent::Verified(&spec, 4, 0, 0));
        assert!(probe(&mut skip));
    }
}
