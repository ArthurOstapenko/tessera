use crate::steps::Steps;
use std::time::Duration;
use tern_sdk::{View, plain};
use tessera_engine::progress::{Event, State, Unit};

fn event(id: u64, parent: Option<u64>, name: &str, state: State) -> Event {
    let (unit, done, total) = (Unit::Bytes, 5, Some(10));
    let name = name.into();
    Event {
        id,
        parent,
        name,
        unit,
        done,
        total,
        state,
    }
}

fn text(steps: &Steps) -> String {
    plain(
        View::new().main(steps.view::<()>(Duration::from_secs(2))),
        80,
    )
}

#[test]
fn children_fold() {
    let mut steps = Steps::default();
    let at = Duration::from_millis;
    steps.apply(&event(1, None, "download repo", State::Start), at(0));
    for (id, name) in [(2, "a.bin"), (3, "b.bin")] {
        steps.apply(&event(id, Some(1), name, State::Start), at(10));
        steps.apply(&event(id, Some(1), name, State::Done), at(20));
    }
    let shown = text(&steps);
    assert!(shown.contains("2 files done"), "{shown}");
    assert!(!shown.contains("a.bin"), "{shown}");
}

#[test]
fn stopped_stays_open() {
    let mut steps = Steps::default();
    steps.apply(&event(1, None, "load", State::Stopped), Duration::ZERO);
    steps.settle(Duration::from_secs(1));
    let card = steps.view::<()>(Duration::from_secs(1)).to_json();
    assert_eq!(card["p"]["status"], "error", "{card}");
    assert_eq!(card["p"]["collapsed"], false, "{card}");
}

#[test]
fn settled_reads_ready() {
    let mut steps = Steps::default();
    for id in 1..=3 {
        steps.apply(&event(id, None, "step", State::Done), Duration::ZERO);
    }
    steps.settle(Duration::from_secs(1));
    let shown = text(&steps);
    assert!(
        shown.contains("Ready") && shown.contains("3 steps"),
        "{shown}"
    );
}
