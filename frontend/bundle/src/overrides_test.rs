//! Config reads: file, recipe table, or a named failure.

use crate::{ChatConfig, Overrides};
use std::path::Path;

#[test]
fn reads_or_fails() {
    let absent = Path::new("/tessera-absent/config.json");
    let read = |o: &Overrides| {
        o.read("config.json", Some(absent), |k| {
            k.or(&["hidden_size"], 0u64)
        })
    };
    let err = read(&Overrides::new(serde_json::Map::new()))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains(absent.to_str().unwrap()) && err.contains("[config.\""),
        "{err}"
    );
    let mut files = serde_json::Map::new();
    files.insert(
        "config.json".into(),
        serde_json::json!({ "hidden_size": 2560 }),
    );
    let merged = Overrides::new(files.clone()).merged("config.json", absent);
    assert_eq!(merged.unwrap(), r#"{"hidden_size":2560}"#);
    assert_eq!(read(&Overrides::new(files)).unwrap(), 2560);
    let none = Overrides::default().merged("config.json", absent);
    assert!(none.unwrap_err().to_string().contains("[config.\""));
}

#[test]
fn compat_eos_token() {
    let dir = tessera_testkit::scratch(&format!("chat-compat-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let file = dir.join("tokenizer-compat/chat_template.jinja");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    let text = r#"{"eos_token": "<|im_end|>"}"#.into();
    let cfg = ChatConfig { dir, text };
    assert_eq!(cfg.eos_token().unwrap(), None);
    std::fs::write(&file, "{{ eos_token }}").unwrap();
    assert_eq!(cfg.eos_token().unwrap().as_deref(), Some("<|im_end|>"));
    let _ = std::fs::remove_dir_all(&cfg.dir);
}
