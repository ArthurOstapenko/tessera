use super::admit::{Admit, Ask, Headroom};
use super::mode::{Flight, Lone, Mode, SeqEvent, SeqStep, next};

#[test]
fn lone_runs_solo() {
    let mode = Lone::default();
    let flight = |active, prefilling| Flight { active, prefilling };
    assert!(mode.solo(flight(0, 0), 1));
    assert!(!mode.solo(flight(0, 0), 2) && !mode.solo(flight(1, 0), 1));
    assert!(mode.promote(flight(1, 0), 8));
    assert!(!mode.promote(flight(1, 0), 7) && !mode.promote(flight(1, 1), 8));
    assert!(mode.tail(2) && !mode.tail(3));
}

#[test]
fn headroom_holds_rows() {
    let mut policy = Headroom::default();
    let ask = |busy, free| Ask {
        busy,
        free,
        prompt: 100,
    };
    assert!(policy.admit(ask(false, 0)));
    assert!(!policy.admit(ask(true, 2147)));
    assert!(policy.admit(ask(true, 2148)));
}

#[test]
fn seq_steps() {
    use {SeqEvent as E, SeqStep as S};
    let rows = [
        (S::Fresh, E::Slice, S::Sliced),
        (S::Sliced, E::Unslice, S::Fresh),
        (S::SoloDual, E::Join, S::Fresh),
        (S::Solo, E::Join, S::Shared),
        (S::Shared, E::Promote, S::Solo),
        (S::Solo, E::Promote, S::Solo),
        (S::SoloDual, E::Decode(false), S::Solo),
        (S::Fresh, E::Decode(false), S::Shared),
        (S::Resumed, E::Decode(true), S::BatchDf),
    ];
    for (step, event, want) in rows {
        assert_eq!(next(step, event), want, "{step:?} on {event:?}");
    }
    let bad = [
        (S::BatchDf, E::Promote),
        (S::Shared, E::Join),
        (S::Sliced, E::Decode(false)),
    ];
    for (step, event) in bad {
        assert!(std::panic::catch_unwind(|| next(step, event)).is_err());
    }
}
