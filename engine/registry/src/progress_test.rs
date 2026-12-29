use crate::progress::{Open, Progress, Scope, State, Unit};
use std::sync::Arc;

#[test]
fn open_keeps_running_steps() {
    let open = Arc::new(Open::default());
    let progress = Progress::new(open.clone());
    let outer = progress.step("load", Unit::Items, Some(2));
    let inner = outer.progress().step("weights.bin", Unit::Bytes, None);
    inner.set_total(4000);
    let steps = open.steps();
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[1].parent, Some(steps[0].id));
    assert_eq!(steps[0].state, State::Start);
    outer.advance(1);
    assert_eq!(open.steps()[0].done, 1);
    assert_eq!(open.steps()[0].state, State::Move);
    inner.finish();
    assert_eq!(open.steps().len(), 1);
    drop(outer);
    assert!(open.steps().is_empty());
}

#[test]
fn amount_reads_as_words() {
    let open = Arc::new(Open::default());
    let step = Progress::new(open.clone()).step("get", Unit::Bytes, Some(4_000_000_000));
    std::thread::sleep(std::time::Duration::from_millis(120));
    step.add(1_200_000_000);
    let event = &open.steps()[0];
    assert_eq!(event.amount(), "1.2 GB/4.0 GB");
    assert_eq!(event.fraction(), Some(0.3));
}

#[test]
fn scope_nests_root_steps() {
    let open = Arc::new(Open::default());
    let scope = Arc::new(Scope::default());
    let progress = Progress::new(open.clone()).within(scope.clone());
    let pick = progress.step("pick", Unit::Items, None);
    scope.enter(&pick);
    let build = progress.root().step("build", Unit::Items, None);
    let phase = progress.step("phase", Unit::Items, None);
    let deep = phase.progress().root().step("deep", Unit::Items, None);
    scope.clear();
    let after = progress.root().step("after", Unit::Items, None);
    let steps = open.steps();
    assert_eq!(steps[1].parent, Some(steps[0].id));
    assert_eq!(steps[3].parent, Some(steps[0].id));
    assert_eq!(steps[4].parent, None);
    drop((build, phase, deep, after));
}

#[cfg(unix)]
#[test]
fn note_survives_epipe() {
    if std::env::args().any(|a| a == "note_child") {
        return Progress::new(Arc::new(crate::progress::Log)).note("x");
    }
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "progress_test::note_survives_epipe"])
        .args(["--nocapture", "--skip", "note_child"])
        .stderr(writer)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(0));
}
