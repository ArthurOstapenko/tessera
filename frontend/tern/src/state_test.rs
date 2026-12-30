use crate::state::State;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tern_sdk::{Input, keys::Decoder};
use tessera_engine::progress::{Event, State as Step, Unit};

const NOW: Duration = Duration::ZERO;

fn start(id: u64) -> Event {
    let (name, unit, done, total) = ("step".into(), Unit::Items, 0, None);
    Event {
        id,
        parent: None,
        name,
        unit,
        done,
        total,
        state: Step::Start,
    }
}

/// The kinds of the flow view's blocks.
fn kinds(state: &mut State) -> Vec<Value> {
    let main = state.view(NOW).regions()[0]
        .expect("a main region")
        .to_json();
    let blocks = main["c"].as_array().expect("blocks");
    blocks.iter().map(|b| b["k"].clone()).collect()
}

#[test]
fn text_splits_steps() {
    let mut state = State::default();
    state.report(&start(1), NOW);
    state.text("hi", NOW);
    state.report(&start(2), NOW);
    assert_eq!(
        kinds(&mut state),
        [json!("card"), json!("md"), json!("card")]
    );
}

#[test]
fn warning_joins_card() {
    let mut state = State::default();
    state.report(&start(1), NOW);
    state.note("cache: warm", NOW);
    state.note("warning: slow", NOW);
    // The step's end still lands in its own card.
    let done = Event {
        state: Step::Done,
        ..start(1)
    };
    state.report(&done, NOW);
    state.note("ready: in 1 s", NOW);
    assert_eq!(kinds(&mut state), [json!("card")]);
}

#[test]
fn flat_record_kv() {
    let mut state = State::default();
    state.record(json!({"k": "v", "n": 1}), NOW);
    assert_eq!(kinds(&mut state), [json!("kv")]);
}

#[test]
fn note_opens_group() {
    let mut state = State::default();
    state.note("backend: metal", NOW);
    state.report(&start(1), NOW);
    assert_eq!(kinds(&mut state), [json!("card")]);
}

#[test]
fn interrupt_stops_first() {
    let mut state = State::default();
    let stop = Arc::new(AtomicBool::new(false));
    state.stop = Some(stop.clone());
    let keys = Decoder::new().feed(b"\x03\x03");
    state.input(Input::Key(keys[0].clone()), NOW);
    assert!(stop.load(Ordering::Acquire) && !state.quit);
    state.input(Input::Key(keys[1].clone()), NOW);
    assert!(state.quit);
}
