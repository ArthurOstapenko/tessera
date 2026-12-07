use super::admit::{Admit, Ask, Headroom};
use super::mode::{Flight, Lone, Mode};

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
