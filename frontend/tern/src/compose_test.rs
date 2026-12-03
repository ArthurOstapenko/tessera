use crate::compose::{Compose, Typed};
use tern_sdk::Key;

fn char_key(ch: char) -> Key {
    Key {
        name: ch.to_string(),
        text: Some(ch.to_string()),
        ..Key::default()
    }
}

fn insert_all(c: &mut Compose, text: &str) {
    for ch in text.chars() {
        c.key(&char_key(ch));
    }
}

#[test]
fn compose_utf16_cursor() {
    let mut c = Compose::default();
    insert_all(&mut c, "a😀é");
    assert_eq!(c.cursor_utf16(), 4);
    c.key(&Key::named("backspace"));
    assert_eq!(c.draft(), "a😀");
    assert_eq!(c.cursor_utf16(), 3);
}

#[test]
fn compose_enter_waits() {
    let mut c = Compose::default();
    insert_all(&mut c, "hi");
    assert!(c.key(&Key::named("enter")).is_none());
    c.waiting = true;
    match c.key(&Key::named("enter")) {
        Some(Typed::Line(line)) => assert_eq!(line, "hi"),
        _ => panic!("expected line"),
    }
    assert_eq!(c.draft(), "");
    c.waiting = true;
    assert!(c.key(&Key::named("enter")).is_none());
}
