//! Config reads: file, recipe table, or a named failure.

use crate::Overrides;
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
    assert_eq!(read(&Overrides::new(files)).unwrap(), 2560);
}
