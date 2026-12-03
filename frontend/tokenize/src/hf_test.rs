use super::hf::Hf;
use serde_json::{Value, json};
use std::fs;

fn bpe_json(vocab: Value, ignore_merges: bool) -> String {
    json!({
        "version": "1.0",
        "added_tokens": [],
        "pre_tokenizer": { "type": "Whitespace" },
        "model": {
            "type": "BPE",
            "ignore_merges": ignore_merges,
            "vocab": vocab,
            "merges": [],
        },
    })
    .to_string()
}

#[test]
fn compat_fallback() {
    let dir = tessera_testkit::scratch(&format!("tok-compat-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let compat = dir.join("tokenizer-compat");
    fs::create_dir_all(&compat).unwrap();
    fs::write(dir.join("vocab.json"), r#"{"a":0,"b":1}"#).unwrap();
    fs::write(dir.join("merges.txt"), "").unwrap();
    fs::write(
        compat.join("tokenizer.json"),
        bpe_json(json!({ "a": 0, "b": 1, "ab": 2 }), true),
    )
    .unwrap();

    let from_compat = Hf::open_dir(&dir).unwrap();
    assert_eq!(from_compat.encode("ab").unwrap(), vec![2]);

    fs::write(
        dir.join("tokenizer.json"),
        bpe_json(json!({ "ab": 0, "a": 1, "b": 2 }), false),
    )
    .unwrap();

    let from_root = Hf::open_dir(&dir).unwrap();
    assert_eq!(from_root.encode("ab").unwrap(), vec![1, 2]);
    let _ = fs::remove_dir_all(&dir);
}
