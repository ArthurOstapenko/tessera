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
    let merged = Overrides::new(files.clone()).merged("config.json", absent);
    assert_eq!(merged.unwrap(), r#"{"hidden_size":2560}"#);
    assert_eq!(read(&Overrides::new(files)).unwrap(), 2560);
    let none = Overrides::default().merged("config.json", absent);
    assert!(none.unwrap_err().to_string().contains("[config.\""));
}

#[test]
fn generation_stops_overridden() {
    let dir = tessera_testkit::Scratch::new("gen-stops");
    std::fs::write(dir.join("generation_config.json"), r#"{"eos_token_id": 1}"#).unwrap();
    let mut files = serde_json::Map::new();
    let table = serde_json::json!({ "eos_token_id": [7, 8] });
    files.insert("generation_config.json".into(), table);
    let stops = crate::generation_stops(&dir, &Overrides::new(files)).unwrap();
    assert_eq!(stops, [7, 8]);
}
