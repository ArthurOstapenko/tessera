use crate::page::{Filter, Page, Tab};
use std::sync::Arc;
use std::time::Duration;
use tern_sdk::Key;
use tessera_tasks::api::watch::Run;

fn press(page: &mut Page, chords: &[&str]) {
    for chord in chords {
        let (shift, name) = match chord.strip_prefix("shift+") {
            Some(name) => (true, name),
            None => (false, *chord),
        };
        page.key(&Key {
            shift,
            ..Key::named(name)
        });
    }
}

#[test]
fn samples_give_rate() {
    let mut page = Page::default();
    page.sample(Duration::from_secs(1), 0);
    page.sample(Duration::from_secs(2), 50);
    assert_eq!(page.rate(), 50.0);
}

#[test]
fn keys_move_views() {
    let mut page = Page::default();
    press(&mut page, &["f", "f", "tab", "tab", "shift+tab"]);
    assert_eq!((page.filter, page.tab), (Filter::Failed, Tab::Load));
    assert!(page.key(&Key::named("q")));
}

#[test]
fn cancel_needs_confirm() {
    let run = Arc::new(Run::new("r1", "/v1/completions", "m", 1));
    let mut page = Page {
        runs: vec![run],
        connections: 1,
        ..Page::default()
    };
    press(&mut page, &["down", "x"]);
    assert_eq!(page.confirm.as_deref(), Some("r1"));
    press(&mut page, &["escape"]);
    assert_eq!(page.confirm, None);
    page.prune();
    assert_eq!(page.runs.len(), 1, "a run in flight stays");
}
