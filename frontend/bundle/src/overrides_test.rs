//! Config reads: file, recipe table, or a named failure.

use crate::Overrides;
use std::path::Path;

/// A path no release ships, so the file branch misses.
const ABSENT: &str = "/tessera-absent/config.json";

fn absent() -> std::path::PathBuf {
    Path::new(ABSENT).into()
}

#[test]
fn named_missing_path() {
    let over = Overrides::new(serde_json::Map::new());
    let error = over
        .read("config.json", Some(&absent()), |k| {
            k.or(&["hidden_size"], 0u64)
        })
        .expect_err("neither file nor table offers a key");
    let text = error.to_string();
    assert!(text.contains(ABSENT), "path missing from: {text}");
    assert!(text.contains("[config.\""), "table hint missing: {text}");
}

#[test]
fn table_alone_serves() {
    let mut files = serde_json::Map::new();
    files.insert(
        "config.json".into(),
        serde_json::json!({ "hidden_size": 2560 }),
    );
    let over = Overrides::new(files);
    let hidden = over
        .read("config.json", Some(&absent()), |k| {
            k.or(&["hidden_size"], 0u64)
        })
        .expect("the recipe table carries the config");
    assert_eq!(hidden, 2560);
}
