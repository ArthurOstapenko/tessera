use crate::serve::Lines;
use std::sync::{Arc, Mutex};
use tessera_tasks::api::watch;
use tessera_tasks::api::{Finish, Step};

static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn print(line: &str) {
    SEEN.lock().expect("the seen lock").push(line.to_string());
}

#[test]
fn prints_one_line() {
    watch::set(Arc::new(Lines {
        runs: Mutex::default(),
        print: Box::new(print),
    }));
    let mut each = watch::watched("chatcmpl-1", "/v1/chat/completions", "m", 3, |_step| true);
    each(Step::Token {
        id: 1,
        text: "a".into(),
    });
    each(Step::Done {
        finish: Finish::Length,
        tokens: 2,
        cached: 1,
        text: "a".into(),
    });
    let seen = SEEN.lock().expect("the seen lock");
    assert_eq!(seen.len(), 1);
    let line = &seen[0];
    assert!(line.contains("chatcmpl-1"));
    assert!(line.contains("3→2"));
    assert!(line.contains("1 cached"));
    assert!(line.contains("length"));
}
