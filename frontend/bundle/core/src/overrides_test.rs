//! Config reads: file, recipe table, or a named failure.

use crate::Overrides;
use crate::testing::St;
use serde_json::json;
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
    let mut tv = Overrides::default();
    assert!(!tv.uses_tree_verify());
    tv.enable_tree_verify();
    assert!(tv.uses_tree_verify() && tv.under("draft").uses_tree_verify());
    tv.set_embed_shape(crate::arch::Shape {
        max_tokens: 16,
        seqs: 1,
        rows: 16,
    });
    assert_eq!(tv.embed_shape().map(|s| s.rows), Some(16));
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

#[test]
fn module_picks_manifest() {
    let dir = tessera_testkit::Scratch::new("module-manifest");
    std::fs::create_dir_all(dir.join("manifests")).unwrap();
    let meta = |m, to: &str| St::default().meta(m).write(&dir.join(to));
    meta(json!({"format": "pt"}), "dense/exlr8-vocab.safetensors");
    std::fs::write(dir.join("manifests/exlr8-manifest-a.json"), "{}").unwrap();
    std::fs::write(dir.join("manifests/exlr8-manifest-b.json"), "{}").unwrap();
    let overrides = Overrides::default();
    let none = crate::module_ask(&dir, [1, 16], &[], &overrides, "{}", None);
    let err = crate::offer(none.dir, none.manifest).err().unwrap();
    assert!(err.to_string().contains("pick one"), "got: {err}");
    let picked = crate::module_ask(&dir, [1, 16], &[], &overrides, "{}", Some("a"));
    assert!(crate::offer(picked.dir, picked.manifest).is_ok());
    let ov = json!({"format": "exlr8-v4-manifest", "manifest": "{}"});
    meta(ov, "manifests/exlr8-manifest-ov.safetensors");
    let safe = crate::module_ask(&dir, [1, 16], &[], &overrides, "{}", Some("ov"));
    assert!(crate::offer(safe.dir, safe.manifest).is_ok());
    std::fs::write(dir.join("manifests/exlr8-manifest-ov.json"), "{}").unwrap();
    let dup = crate::module_ask(&dir, [1, 16], &[], &overrides, "{}", Some("ov"));
    let err = crate::offer(dup.dir, dup.manifest).err().unwrap();
    assert!(err.to_string().contains("ambiguous manifest"), "got: {err}");
}

/// JSON resolvers write `12.0` as `12`.
#[test]
fn reads_whole_floats() {
    let mut files = serde_json::Map::new();
    files.insert("pipeline".into(), json!({"shift": 12, "seconds": 5}));
    let read = Overrides::new(files).read("pipeline", None, |k| {
        (k.or(&["shift"], 1.5f32), k.or(&["seconds"], 1.5f64))
    });
    assert_eq!(read.unwrap(), (12.0, 5.0));
}
